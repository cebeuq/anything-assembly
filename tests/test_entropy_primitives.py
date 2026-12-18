"""Comprehensive unit tests for lossless entropy analysis and SM 8.6 PTX codecs."""

from __future__ import annotations

from array import array
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from anything_assembly.primitives import entropy as E


# ---------------------------------------------------------------------------
# Minimal 32-lane PTX VM covering the exact instructions emitted by entropy.py
# (verifies operand order, 32-bit clamping shifts, shf.{l,r}.clamp.b32, and
# zero OOB global/shared memory accesses without needing a GPU or ptxas).
# ---------------------------------------------------------------------------

_MEM_OP_RE = re.compile(r"^\[\s*([^\]+\s]+)(?:\s*\+\s*(\d+))?\s*\]$")
_PARAM_OP_RE = re.compile(r"^\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]$")


def _u32(v: int) -> int:
    return v & 0xFFFFFFFF


def _u64(v: int) -> int:
    return v & 0xFFFFFFFFFFFFFFFF


def _shf_clamp(direction: str, a: int, b: int, c: int) -> int:
    shift = min(_u32(c), 32)
    combined = ((_u32(b) << 32) | _u32(a)) & 0xFFFFFFFFFFFFFFFF
    if direction == "l":
        return ((combined << shift) >> 32) & 0xFFFFFFFF
    return (combined >> shift) & 0xFFFFFFFF


def _run_ptx_snippet(snippet: str, regs: dict[str, int]) -> dict[str, int]:
    """Execute a branchless PTX snippet (shf.r.clamp.b32 / shr.u32 / and.b32 / add.u32)."""
    state = {k: _u32(v) for k, v in regs.items()}

    def val(tok: str) -> int:
        tok = tok.strip()
        return state[tok] if tok.startswith("%") else _u32(int(tok, 0))

    for raw in snippet.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        for stmt in line.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            op, rest = stmt.split(None, 1)
            args = [a.strip() for a in rest.split(",")]
            if op == "shf.r.clamp.b32":
                state[args[0]] = _shf_clamp("r", val(args[1]), val(args[2]), val(args[3]))
            elif op == "shr.u32":
                sh = min(val(args[2]), 32)
                state[args[0]] = 0 if sh >= 32 else (val(args[1]) >> sh)
            elif op == "and.b32":
                state[args[0]] = _u32(val(args[1]) & val(args[2]))
            elif op == "add.u32":
                state[args[0]] = _u32(val(args[1]) + val(args[2]))
            else:
                raise AssertionError(f"Unexpected opcode in E4M3 snippet: {stmt}")
    return state


def _run_ptx_kernel_warp(ptx: str, params: dict[str, int], buffers: dict[int, bytearray]) -> None:
    """Execute a single-warp (.reqntid 32, 1, 1) emitted PTX kernel with strict bounds checks."""
    body = ptx.split("{", 1)[1].rsplit("}", 1)[0]
    insns: list[tuple[str | None, str, list[str]]] = []
    labels: dict[str, int] = {}
    smem_size = 0
    for raw in body.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line or line.startswith(".reg "):
            continue
        m_sm = re.match(r"^\.shared\s+\.align\s+\d+\s+\.u8\s+sm_lut\[(\d+)\];$", line)
        if m_sm:
            smem_size = int(m_sm.group(1))
            continue
        m_lbl = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
        if m_lbl:
            labels[m_lbl.group(1)] = len(insns)
            line = m_lbl.group(2).strip()
            if not line:
                continue
        for stmt in line.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            pred: str | None = None
            if stmt.startswith("@"):
                pred, stmt = stmt.split(None, 1)
            parts = stmt.split(None, 1)
            op = parts[0]
            args = [a.strip() for a in parts[1].split(",")] if len(parts) > 1 else []
            insns.append((pred, op, args))

    smem = bytearray(smem_size)
    sm_base_addr = 0x1000

    def locate(addr: int, width: int) -> tuple[bytearray, int]:
        for base, buf in buffers.items():
            if base <= addr and addr + width <= base + len(buf):
                return buf, addr - base
        raise AssertionError(f"Out-of-bounds global access: addr={addr:#x} width={width}")

    # Run all 32 lanes with lockstep barrier support (bar.sync 0).
    lane_regs = [{"%tid.x": lane} for lane in range(32)]
    lane_pcs = [0] * 32
    lane_done = [False] * 32

    while not all(lane_done):
        waiting_bar = [False] * 32
        for lane in range(32):
            regs = lane_regs[lane]

            def eval_op(tok: str) -> int:
                if tok == "sm_lut":
                    return sm_base_addr
                if tok.startswith("%"):
                    return regs[tok]
                return int(tok, 0)

            while not lane_done[lane] and not waiting_bar[lane]:
                pred, op, args = insns[lane_pcs[lane]]
                lane_pcs[lane] += 1
                if pred is not None:
                    neg = pred.startswith("@!")
                    pname = pred[2:] if neg else pred[1:]
                    cond = bool(regs[pname])
                    if (not cond) if not neg else cond:
                        continue
                if op == "ret":
                    lane_done[lane] = True
                elif op == "bar.sync":
                    waiting_bar[lane] = True
                elif op == "bra":
                    lane_pcs[lane] = labels[args[0]]
                elif op in ("ld.param.u32", "ld.param.u64"):
                    pname = _PARAM_OP_RE.fullmatch(args[1]).group(1)  # type: ignore[union-attr]
                    regs[args[0]] = _u32(params[pname]) if op.endswith("32") else _u64(params[pname])
                elif op in ("mov.u32", "mov.b32"):
                    regs[args[0]] = _u32(eval_op(args[1]))
                elif op == "cvt.u64.u32":
                    regs[args[0]] = _u32(eval_op(args[1]))
                elif op == "add.u32":
                    regs[args[0]] = _u32(eval_op(args[1]) + eval_op(args[2]))
                elif op == "sub.u32":
                    regs[args[0]] = _u32(eval_op(args[1]) - eval_op(args[2]))
                elif op == "add.u64":
                    regs[args[0]] = _u64(eval_op(args[1]) + eval_op(args[2]))
                elif op == "mul.wide.u32":
                    regs[args[0]] = _u64(_u32(eval_op(args[1])) * _u32(eval_op(args[2])))
                elif op == "and.b32":
                    regs[args[0]] = _u32(eval_op(args[1]) & eval_op(args[2]))
                elif op == "or.b32":
                    regs[args[0]] = _u32(eval_op(args[1]) | eval_op(args[2]))
                elif op == "shl.b32":
                    sh = _u32(eval_op(args[2]))
                    regs[args[0]] = 0 if sh >= 32 else _u32(eval_op(args[1]) << sh)
                elif op == "shr.u32":
                    sh = _u32(eval_op(args[2]))
                    regs[args[0]] = 0 if sh >= 32 else (_u32(eval_op(args[1])) >> sh)
                elif op == "shf.l.clamp.b32":
                    regs[args[0]] = _shf_clamp("l", eval_op(args[1]), eval_op(args[2]), eval_op(args[3]))
                elif op == "shf.r.clamp.b32":
                    regs[args[0]] = _shf_clamp("r", eval_op(args[1]), eval_op(args[2]), eval_op(args[3]))
                elif op == "setp.eq.u32":
                    regs[args[0]] = int(_u32(eval_op(args[1])) == _u32(eval_op(args[2])))
                elif op == "setp.lt.u32":
                    regs[args[0]] = int(_u32(eval_op(args[1])) < _u32(eval_op(args[2])))
                elif op in ("ld.global.u32", "ld.global.cs.u32", "ld.global.u8"):
                    m = _MEM_OP_RE.fullmatch(args[1])
                    assert m is not None, args[1]
                    addr = _u64(eval_op(m.group(1)) + int(m.group(2) or "0"))
                    width = 1 if op.endswith(".u8") else 4
                    assert addr % width == 0, f"Unaligned {op} at {addr:#x}"
                    buf, off = locate(addr, width)
                    regs[args[0]] = buf[off] if width == 1 else struct.unpack_from("<I", buf, off)[0]
                elif op == "st.global.u8":
                    m = _MEM_OP_RE.fullmatch(args[0])
                    assert m is not None, args[0]
                    addr = _u64(eval_op(m.group(1)) + int(m.group(2) or "0"))
                    buf, off = locate(addr, 1)
                    buf[off] = eval_op(args[1]) & 0xFF
                elif op == "ld.shared.u8":
                    m = _MEM_OP_RE.fullmatch(args[1])
                    assert m is not None, args[1]
                    off = _u32(eval_op(m.group(1)) + int(m.group(2) or "0")) - sm_base_addr
                    assert 0 <= off < smem_size, f"OOB ld.shared.u8 off={off}"
                    regs[args[0]] = smem[off]
                elif op == "st.shared.u8":
                    m = _MEM_OP_RE.fullmatch(args[0])
                    assert m is not None, args[0]
                    off = _u32(eval_op(m.group(1)) + int(m.group(2) or "0")) - sm_base_addr
                    assert 0 <= off < smem_size, f"OOB st.shared.u8 off={off}"
                    smem[off] = eval_op(args[1]) & 0xFF
                else:
                    raise AssertionError(f"Unsupported opcode in PTX VM: {op} {args}")
        if any(waiting_bar) and not all(waiting_bar):
            raise AssertionError("Divergent bar.sync across warp lanes!")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestEntropyAnalyzer(unittest.TestCase):
    def test_stdlib_only_import(self) -> None:
        code = (
            "import sys; "
            "sys.modules['numpy'] = None; sys.modules['torch'] = None; "
            "import anything_assembly.primitives.entropy as m; "
            "assert m.verify_entropy_primitives()['ok'] is True"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_shannon_entropy_edge_cases(self) -> None:
        self.assertEqual(E.shannon_entropy_bits([]), 0.0)
        self.assertEqual(E.shannon_entropy_bits({}), 0.0)
        self.assertEqual(E.shannon_entropy_bits([0, 0, 0]), 0.0)
        self.assertEqual(E.shannon_entropy_bits([42]), 0.0)
        self.assertEqual(E.shannon_entropy_bits({7: 1000, 3: 0}), 0.0)
        self.assertAlmostEqual(E.shannon_entropy_bits([50, 50]), 1.0, places=12)
        self.assertAlmostEqual(E.shannon_entropy_bits([1] * 256), 8.0, places=12)
        self.assertAlmostEqual(E.shannon_entropy_bits({0: 1, 1: 2, 2: 1, 3: 4}), 1.75, places=12)
        # Very large counts must not overflow or return negative entropy.
        self.assertEqual(E.shannon_entropy_bits([10**18]), 0.0)
        with self.assertRaises(ValueError):
            E.shannon_entropy_bits([1, -1])
        with self.assertRaises(TypeError):
            E.shannon_entropy_bits([True])  # type: ignore[list-item]

    def test_analyze_all_formats_and_input_types(self) -> None:
        # nvfp4_e2m1: bytes (packed nibbles) vs list histogram vs dict histogram.
        raw_nv = bytes([0x07, 0x77, 0x70, 0x87])
        r_bytes = E.analyze_tensor_entropy(raw_nv, "nvfp4_e2m1")
        r_ba = E.analyze_tensor_entropy(bytearray(raw_nv), "nvfp4_e2m1")
        r_mv = E.analyze_tensor_entropy(memoryview(raw_nv), "nvfp4_e2m1")
        r_dict = E.analyze_tensor_entropy({0: 2, 7: 5, 8: 1}, "nvfp4_e2m1")
        for r in (r_ba, r_mv, r_dict):
            self.assertEqual(r, r_bytes)
        self.assertEqual(r_bytes["raw_bpw"], 4.0)
        self.assertEqual(r_bytes["total_symbols"], 8)
        self.assertEqual((r_bytes["min_symbol"], r_bytes["max_symbol"], r_bytes["span"]), (0, 8, 8))
        self.assertEqual(r_bytes["recommended_codec"], "HUFF8")

        # w4_u4 uniform -> raw (4.0 bpw).
        r_w4 = E.analyze_tensor_entropy([5] * 16, "w4_u4")
        self.assertAlmostEqual(r_w4["shannon_bpw"], 4.0, places=12)
        self.assertAlmostEqual(r_w4["savings_pct"], 0.0, places=12)
        self.assertEqual(r_w4["recommended_codec"], "raw")

        # e4m3_scale sign bit tracking + group_size amortization.
        scales = bytes([10, 20, 30, 128])  # 3 positive (bit 7 == 0), 1 negative; span=118 -> 7 bits
        r_e4 = E.analyze_tensor_entropy(scales, "e4m3_scale", group_size=16)
        self.assertAlmostEqual(r_e4["sign_bit_zero_frac"], 0.75, places=12)
        self.assertEqual(r_e4["bits_per_scale"], 7)
        self.assertEqual(r_e4["recommended_codec"], "E4M3_NBIT")
        self.assertEqual(r_e4["estimated_codec_bpw"], 7.0)
        self.assertAlmostEqual(r_e4["amortized_scale_raw_bpw"], 0.5, places=12)
        self.assertAlmostEqual(r_e4["amortized_scale_codec_bpw"], 7.0 / 16.0, places=12)
        # Span >= 128 -> raw 8-bit fallback.
        r_e4_wide = E.analyze_tensor_entropy(bytes([0, 200]), "e4m3_scale")
        self.assertEqual(r_e4_wide["bits_per_scale"], 8)
        self.assertEqual(r_e4_wide["recommended_codec"], "raw")

        # w8_u8 hi4 vs lo4 split entropy (constant hi4=8, uniform lo4=0..15).
        r_w8 = E.analyze_tensor_entropy(bytes([0x80 | i for i in range(16)]), "w8_u8")
        self.assertAlmostEqual(r_w8["hi4_shannon_bpw"], 0.0, places=12)
        self.assertAlmostEqual(r_w8["lo4_shannon_bpw"], 4.0, places=12)
        self.assertAlmostEqual(r_w8["hi4_huff8_bpw"], 1.0, places=12)
        self.assertEqual(r_w8["recommended_codec"], "W8_HI4_HUFF_LO4_RAW")
        self.assertAlmostEqual(r_w8["estimated_codec_bpw"], 5.0, places=12)

        # bf16_u16 bytes vs array('H'), in-range + zero vs out-of-range escapes.
        in_rng = [(1 << 15) | (110 << 7) | 5, 0x0000, 0x8000, (0 << 15) | (123 << 7) | 127]
        arr_h = array("H", in_rng)
        raw_bf = struct.pack(f"<{len(in_rng)}H", *in_rng)
        self.assertEqual(E.analyze_tensor_entropy(raw_bf, "bf16_u16"), E.analyze_tensor_entropy(arr_h, "bf16_u16"))
        r_bf = E.analyze_tensor_entropy(raw_bf, "bf16_u16")
        self.assertEqual(r_bf["bf16_in_range_frac"], 1.0)
        self.assertEqual(r_bf["recommended_codec"], "BF16_12BIT_LOSSLESS")
        self.assertAlmostEqual(r_bf["estimated_codec_bpw"], 12.0, places=12)

        # Large buffer (>4096 bytes) matches small-path Counter exactly.
        big = bytes((i * 73 + 19) & 0xFF for i in range(5000))
        r_big = E.analyze_tensor_entropy(big, "w8_u8")
        r_big_dict = E.analyze_tensor_entropy({b: big.count(b) for b in range(256)}, "w8_u8")
        self.assertEqual(r_big, r_big_dict)

        # Empty input & error validation.
        r_empty = E.analyze_tensor_entropy(b"", "e4m3_scale", group_size=16)
        self.assertEqual(r_empty["total_symbols"], 0)
        self.assertIsNone(r_empty["min_symbol"])
        self.assertIsNone(r_empty["sign_bit_zero_frac"])
        with self.assertRaises(ValueError):
            E.analyze_tensor_entropy(b"\x00\x01", "unknown_fmt")
        with self.assertRaises(ValueError):
            E.analyze_tensor_entropy(b"\x00\x01\x02", "bf16_u16")
        with self.assertRaises(ValueError):
            E.analyze_tensor_entropy({16: 1}, "nvfp4_e2m1")
        with self.assertRaises(ValueError):
            E.analyze_tensor_entropy([1] * 17, "w4_u4")
        with self.assertRaises(ValueError):
            E.analyze_tensor_entropy(b"\x00", "w8_u8", group_size=0)


class TestE4M3Nbit(unittest.TestCase):
    def test_roundtrip_all_bit_widths_and_lengths(self) -> None:
        rng = random.Random(123)
        self.assertEqual(E.pack_e4m3_nbit(b""), (b"", 0, 1))
        self.assertEqual(E.unpack_e4m3_nbit(b"", 0, 0, 1), b"")

        for bps in range(1, 9):
            max_span = (1 << bps) - 1
            min_span = 0 if bps == 1 else (1 << (bps - 1))
            for n in (1, 2, 3, 4, 7, 8, 9, 15, 31, 32, 33, 63, 64, 100):
                base = rng.randint(0, 255 - max_span)
                if n == 1 and bps > 1:
                    continue
                if bps == 1:
                    span = 1 if (n >= 2 and n % 2 == 0) else 0
                else:
                    span = rng.randint(min_span, max_span)
                vals = bytearray([base])
                if n >= 2:
                    vals.append(base + span)
                while len(vals) < n:
                    vals.append(rng.randint(base, base + span))
                rng.shuffle(vals)
                src = bytes(vals)
                packed, got_base, got_bps = E.pack_e4m3_nbit(src)
                self.assertEqual(got_base, base)
                self.assertEqual(got_bps, bps)
                self.assertEqual(len(packed), ((n * bps + 31) // 32) * 4)
                self.assertEqual(E.unpack_e4m3_nbit(packed, n, got_base, got_bps), src)

        # Validation errors.
        with self.assertRaises(ValueError):
            E.unpack_e4m3_nbit(b"\x00\x00\x00", 1, 0, 4)
        with self.assertRaises(ValueError):
            E.unpack_e4m3_nbit(b"\x00\x00\x00\x00", 10, 0, 4)
        with self.assertRaises(ValueError):
            E.unpack_e4m3_nbit(b"\xff\x00\x00\x00", 1, 250, 4)

    def test_ptx_snippet_simulation_bit_exact(self) -> None:
        rng = random.Random(77)
        for bps in (4, 5, 6, 7):
            span = (1 << bps) - 1
            for _ in range(25):
                base = rng.randint(0, 255 - span)
                vals = bytes([base, base + span] + [rng.randint(base, base + span) for _ in range(6)])
                packed, got_base, got_bps = E.pack_e4m3_nbit(vals)
                self.assertEqual((got_base, got_bps), (base, bps))
                w0 = struct.unpack_from("<I", packed, 0)[0]
                w1 = struct.unpack_from("<I", packed, 4)[0] if len(packed) >= 8 else 0

                # 8-scale static snippet (branchless).
                snip8 = E.emit_e4m3_nbit_decode_ptx(bps, 8)
                self.assertIsNone(re.search(r"\bbra\b", snip8))
                out = _run_ptx_snippet(snip8, {"%r_w0": w0, "%r_w1": w1, "%r_base": base})
                decoded = bytes(out[f"%r_s{i}"] for i in range(8))
                self.assertEqual(decoded, vals)

                # 1-scale dynamic bit_offset_reg snippet for every lane crossing bit 32 boundary.
                snip1 = E.emit_e4m3_nbit_decode_ptx(bps, 1, bit_offset_reg="%r_off")
                self.assertIsNone(re.search(r"\bbra\b", snip1))
                for i in range(8):
                    bit_pos = i * bps
                    if bit_pos < 32:
                        st = _run_ptx_snippet(
                            snip1, {"%r_w0": w0, "%r_w1": w1, "%r_base": base, "%r_off": bit_pos}
                        )
                        self.assertEqual(st["%r_s0"], vals[i])

        for bad_bps in (0, 1, 2, 3, 8, 9):
            with self.assertRaises(ValueError):
                E.emit_e4m3_nbit_decode_ptx(bad_bps)
        with self.assertRaises(ValueError):
            E.emit_e4m3_nbit_decode_ptx(6, 4)
        with self.assertRaises(ValueError):
            E.emit_e4m3_nbit_decode_ptx(6, 8, bit_offset_reg="%r_off")


class TestHuff8(unittest.TestCase):
    def _assert_valid_codebook(self, hist16: list[int], max_len: int = 8) -> dict:
        cb = E.build_canonical_huff8(hist16, max_len=max_len)
        lengths = cb["lengths"]
        codes = cb["codes"]
        lut = cb["lut256"]
        self.assertEqual(len(lengths), 16)
        self.assertEqual(len(codes), 16)
        self.assertEqual(len(lut), 256)
        active = [s for s in range(16) if hist16[s] > 0]
        if not active:
            self.assertEqual(cb["max_len"], 0)
            self.assertEqual(sum(lut), 0)
            return cb
        for s in range(16):
            if hist16[s] > 0:
                self.assertTrue(1 <= lengths[s] <= max_len)
                self.assertTrue(0 <= codes[s] < (1 << lengths[s]))
            else:
                self.assertEqual(lengths[s], 0)
                self.assertEqual(codes[s], 0)
        if len(active) == 16:
            self.assertGreaterEqual(cb["max_len"], 4)
        kraft = sum(1 << (max_len - lengths[s]) for s in active)
        self.assertLessEqual(kraft, 1 << max_len)
        if len(active) >= 2:
            self.assertEqual(kraft, 1 << max_len)
        # Verify prefix-free property directly and LUT consistency.
        bitstrings = [f"{codes[s]:0{lengths[s]}b}" for s in active]
        for i, a in enumerate(bitstrings):
            for j, b in enumerate(bitstrings):
                if i != j:
                    self.assertFalse(b.startswith(a), f"Prefix collision: {a} vs {b}")
        for s in active:
            clen = lengths[s]
            shift = 8 - clen
            for suffix in range(1 << shift):
                entry = lut[(codes[s] << shift) | suffix]
                self.assertEqual(entry >> 4, s)
                self.assertEqual(entry & 0xF, clen)
        # Canonical optimality: avg_bits >= Shannon entropy.
        ent = E.shannon_entropy_bits(hist16)
        self.assertGreaterEqual(cb["avg_bits"] + 1e-12, ent)
        return cb

    def test_adversarial_histograms(self) -> None:
        adversarial = [
            [0] * 16,
            [1] + [0] * 15,
            [0] * 15 + [10**9],
            [1, 10**12] + [0] * 14,
            [1, 1, 10**12] + [0] * 13,
            [1] * 16,
            [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987],
            [987, 610, 377, 233, 144, 89, 55, 34, 21, 13, 8, 5, 3, 2, 1, 1],
            [1 << i for i in range(16)],
            [10**18] + [1] * 15,
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1000, 10**9],
        ]
        rng = random.Random(2026)
        for hist in adversarial:
            cb = self._assert_valid_codebook(hist, max_len=8)
            active = [s for s in range(16) if hist[s] > 0]
            if not active:
                continue
            for n_per_lane in (0, 1, 2, 7, 16, 33, 64):
                lanes = [[rng.choice(active) for _ in range(n_per_lane)] for _ in range(32)]
                stream, offsets = E.pack_huff8_lane_interleaved(lanes, cb)
                self.assertEqual(len(offsets), 32)
                self.assertEqual(offsets[0], 0)
                self.assertEqual(len(stream) % 4, 0)
                rec = E.unpack_huff8_lane_interleaved(stream, offsets, n_per_lane, cb["lut256"])
                self.assertEqual(rec, lanes)

        # Tight max_len bounds (4..8) on all-16 Fibonacci histogram.
        fib = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]
        prev_avg = float("inf")
        for ml in (4, 5, 6, 7, 8):
            cb = self._assert_valid_codebook(fib, max_len=ml)
            self.assertLessEqual(cb["avg_bits"], prev_avg + 1e-12)
            prev_avg = cb["avg_bits"]
        with self.assertRaises(ValueError):
            E.build_canonical_huff8(fib, max_len=3)
        with self.assertRaises(ValueError):
            E.build_canonical_huff8([1] * 15)
        with self.assertRaises(ValueError):
            E.build_canonical_huff8([1] * 16, max_len=9)

    def test_randomized_histograms_and_exact_word_boundaries(self) -> None:
        rng = random.Random(999)
        for _ in range(50):
            k = rng.randint(1, 16)
            syms = rng.sample(range(16), k)
            hist = [0] * 16
            for s in syms:
                hist[s] = int(10 ** rng.uniform(0, 6))
            cb = self._assert_valid_codebook(hist, max_len=8)
            lanes = [[rng.choice(syms) for _ in range(rng.randint(0, 48))] for _ in range(32)]
            # Equal-length decode check.
            n = 47
            eq_lanes = [[rng.choice(syms) for _ in range(n)] for _ in range(32)]
            stream, offsets = E.pack_huff8_lane_interleaved(eq_lanes, cb)
            self.assertEqual(E.unpack_huff8_lane_interleaved(stream, offsets, n, cb["lut256"]), eq_lanes)
            # Unequal-length packing also produces valid monotonic offsets and >= 32 zero pad bits.
            stream_u, offsets_u = E.pack_huff8_lane_interleaved(lanes, cb)
            total_words = len(stream_u) // 4
            for l in range(32):
                end_w = offsets_u[l + 1] if l + 1 < 32 else total_words
                self.assertGreaterEqual(end_w - offsets_u[l], 2)
                last_word = struct.unpack_from("<I", stream_u, (end_w - 1) * 4)[0]
                self.assertEqual(last_word, 0)

        # Force exact 32-bit and 64-bit lane payloads (4 bits/sym x 8 or 16 = 32 or 64 bits).
        cb4 = E.build_canonical_huff8([1] * 16)
        for n in (8, 16, 24, 32):
            lanes = [[(l + i) & 0xF for i in range(n)] for l in range(32)]
            stream, offsets = E.pack_huff8_lane_interleaved(lanes, cb4)
            self.assertEqual(E.unpack_huff8_lane_interleaved(stream, offsets, n, cb4["lut256"]), lanes)

    def test_huff8_ptx_vm_matches_unpack(self) -> None:
        rng = random.Random(314)
        ptx = E.emit_huff8_decode_helper_ptx("aasm_huff8_smoke_decode")
        fib = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]
        for hist in (fib, [1] * 16, [0] * 5 + [10] + [0] * 10):
            cb = E.build_canonical_huff8(hist)
            active = [s for s in range(16) if hist[s] > 0]
            for n in (0, 1, 8, 17, 65):
                lanes = [[rng.choice(active) for _ in range(n)] for _ in range(32)]
                stream, offsets = E.pack_huff8_lane_interleaved(lanes, cb)
                off_buf = bytearray(struct.pack("<32I", *offsets))
                lut_buf = bytearray(cb["lut256"])
                out_buf = bytearray(n * 32)
                buffers = {
                    0x10000: bytearray(stream),
                    0x20000: off_buf,
                    0x30000: lut_buf,
                    0x40000: out_buf,
                }
                _run_ptx_kernel_warp(
                    ptx,
                    {
                        "p_stream": 0x10000,
                        "p_lane_off": 0x20000,
                        "p_lut": 0x30000,
                        "p_out": 0x40000,
                        "p_n_per_lane": n,
                    },
                    buffers,
                )
                expected = bytearray(n * 32)
                for i in range(n):
                    for lane in range(32):
                        expected[i * 32 + lane] = lanes[lane][i]
                self.assertEqual(out_buf, expected)


class TestW8Hi4Huff(unittest.TestCase):
    def test_roundtrip_arbitrary_sizes_and_compression(self) -> None:
        rng = random.Random(555)
        self.assertEqual(E.pack_w8_hi4_huff(b"", E.build_canonical_huff8([1] * 16)), (b"", b"", [0] * 32))
        self.assertEqual(E.unpack_w8_hi4_huff(b"", b"", [0] * 32, 0, [0] * 256), b"")

        for count in (1, 2, 17, 31, 32, 33, 128, 255, 256, 257, 1024, 1500):
            data = bytes(rng.randint(0, 255) for _ in range(count))
            hist = [0] * 16
            for b in data:
                hist[b >> 4] += 1
            cb = E.build_canonical_huff8(hist)
            hi_s, lo_p, loffs = E.pack_w8_hi4_huff(data, cb)
            self.assertEqual(E.unpack_w8_hi4_huff(hi_s, lo_p, loffs, count, cb["lut256"]), data)

        # Single active hi4 nibble (forces pad_hi4 to match the only active symbol) with non-multiple of 32.
        narrow = bytes(0x70 | (i & 0xF) for i in range(37))
        cb_single = E.build_canonical_huff8([1 if i == 7 else 0 for i in range(16)])
        hi_s, lo_p, loffs = E.pack_w8_hi4_huff(narrow, cb_single)
        self.assertEqual(E.unpack_w8_hi4_huff(hi_s, lo_p, loffs, len(narrow), cb_single["lut256"]), narrow)

        # Compression on Gaussian sigma=18 (< 6.5 bpw) and sigma=30 (within 0.3 bpw of Shannon bound ~6.956).
        for sigma, ceiling in ((18.0, 6.5), (30.0, 7.25)):
            n = 32 * 1024
            data = bytes(max(0, min(255, int(round(128.0 + rng.gauss(0.0, sigma))))) for _ in range(n))
            hist = [0] * 16
            for b in data:
                hist[b >> 4] += 1
            cb = E.build_canonical_huff8(hist)
            hi_s, lo_p, loffs = E.pack_w8_hi4_huff(data, cb)
            self.assertEqual(E.unpack_w8_hi4_huff(hi_s, lo_p, loffs, n, cb["lut256"]), data)
            bpw = (len(hi_s) + len(lo_p)) * 8.0 / n
            self.assertLess(bpw, ceiling, f"sigma={sigma}: bpw={bpw:.4f} >= {ceiling}")

    def test_w8_ptx_vm_matches_unpack(self) -> None:
        rng = random.Random(808)
        ptx = E.emit_w8_hi4_huff_smoke_ptx()
        for count in (0, 1, 31, 32, 33, 256, 300, 600):
            data = bytes(max(0, min(255, int(round(128.0 + rng.gauss(0.0, 22.0))))) for _ in range(count))
            hist = [0] * 16
            for b in data:
                hist[b >> 4] += 1
            if sum(hist) == 0:
                hist[8] = 1
            cb = E.build_canonical_huff8(hist)
            hi_s, lo_p, loffs = E.pack_w8_hi4_huff(data, cb)
            out_buf = bytearray(count)
            buffers = {
                0x10000: bytearray(hi_s),
                0x20000: bytearray(lo_p),
                0x30000: bytearray(struct.pack("<32I", *loffs)),
                0x40000: bytearray(cb["lut256"]),
                0x50000: out_buf,
            }
            _run_ptx_kernel_warp(
                ptx,
                {
                    "p_hi4_stream": 0x10000,
                    "p_lo4_packed": 0x20000,
                    "p_lane_off": 0x30000,
                    "p_lut": 0x40000,
                    "p_out": 0x50000,
                    "p_count": count,
                },
                buffers,
            )
            self.assertEqual(bytes(out_buf), data)


class TestSelfVerifyAndPtxas(unittest.TestCase):
    def test_verify_entropy_primitives(self) -> None:
        res = E.verify_entropy_primitives()
        self.assertTrue(res["ok"], res)
        self.assertLessEqual(res["huff8_fibonacci_max_len"], 8)
        self.assertGreaterEqual(res["huff8_fibonacci_max_len"], 4)
        self.assertLess(res["w8_sigma18_bpw"], 6.5)
        self.assertGreaterEqual(res["w8_sigma30_bpw"], res["w8_sigma30_shannon_bpw"])

    def test_ptxas_compile_if_available(self) -> None:
        compiler = shutil.which("ptxas")
        if not compiler:
            if os.getenv("AASM_REQUIRE_PTXAS") == "1":
                self.fail("AASM_REQUIRE_PTXAS=1 but ptxas was not found")
            self.skipTest("ptxas not found")
        e4_wrapper = (
            ".version 8.0\n.target sm_86\n.address_size 64\n"
            ".visible .entry aasm_e4m3_wrap(.param .u64 p_out, .param .u32 p_w0, .param .u32 p_w1, .param .u32 p_base)\n{\n"
            "    .reg .u32 %r_w0, %r_w1, %r_base, %r_off, %r_s<8>;\n"
            "    .reg .u64 %rd_out;\n"
            "    ld.param.u64 %rd_out, [p_out]; ld.param.u32 %r_w0, [p_w0];\n"
            "    ld.param.u32 %r_w1, [p_w1]; ld.param.u32 %r_base, [p_base];\n"
            "    mov.u32 %r_off, 13;\n"
            + "".join(E.emit_e4m3_nbit_decode_ptx(b, 8) for b in (4, 5, 6, 7))
            + E.emit_e4m3_nbit_decode_ptx(7, 1, bit_offset_reg="%r_off")
            + "    st.global.u32 [%rd_out], %r_s0;\n    ret;\n}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name, src in (
                ("huff8", E.emit_huff8_decode_helper_ptx()),
                ("w8_hi4", E.emit_w8_hi4_huff_smoke_ptx()),
                ("e4m3_wrap", e4_wrapper),
            ):
                with self.subTest(name=name):
                    p = Path(tmp) / f"{name}.ptx"
                    out = Path(tmp) / f"{name}.cubin"
                    p.write_text(src, encoding="ascii")
                    res = subprocess.run(
                        [compiler, "-arch=sm_86", "-O3", str(p), "-o", str(out)],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(res.returncode, 0, res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
