"""GPU-free tests for the SASS control-word tuner and the calibrated Lattice-DDTree kernel (OPT-9).

The lattice kernels are executed by a small warp-lockstep PTX interpreter (min-PC reconvergence, real bar.sync,
shfl.sync and vote.sync semantics, IEEE f32 rounding), so df_lattice_build_m16 and df_lattice_build_m16_cal are compared
on actual emitted PTX, and the pure-Python simulator is checked against that PTX.
"""

from __future__ import annotations

import math
import random
import re
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest import mock

from anything_assembly.primitives import sass_hmma
from anything_assembly.primitives import sass_tune as st

REPO_ROOT = Path(__file__).resolve().parent.parent
QWEN_DIR = REPO_ROOT / "examples" / "qwen4-35b-a3b"
OPT9_PATH = QWEN_DIR / "gen_ptx_tree_opt9.py"
if str(QWEN_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN_DIR))
import gen_ptx_tree_opt9 as opt9  # noqa: E402

FAMS_A = ["HMMA", "HMMA", "FFMA", "LDGSTS", "HMMA", "IMMA", "HFMA2", "LDG", "MOV", "HMMA"]
FAMS_B = ["HMMA", "FFMA", "HMMA"]
SA, SB = ".text.gemm_k", ".text.attn_k"


def _fixture(seed=5, sm=86, abi=7):
    rng = random.Random(seed)
    spec = {"HMMA": (4, 1, 3), "IMMA": (2, 1, 0), "FFMA": (2, 1, 1), "HFMA2": (1, 1, 0), "LDGSTS": (1, 0, 0),
            "LDG": (3, 0, 0), "MOV": (5, 1, 0)}

    def words(fams):
        out = []
        for i, f in enumerate(fams):
            stall, yld, reuse = spec[f]
            wait = 0x21 if (f == "HMMA" and i == 4) else 0
            out.append((rng.getrandbits(64), st.make_ctrl_hi(rng, stall=stall, yld=yld, wr_bar=(i * 3) % 8,
                                                             rd_bar=(i * 5) % 8, wait=wait, reuse=reuse)))
        return out

    cubin = st.build_synthetic_cubin({"gemm_k": words(FAMS_A), "attn_k": words(FAMS_B)}, sm=sm, abi=abi)
    return cubin, st.synthetic_disasm_fn({SA: FAMS_A, SB: FAMS_B})


def _words(blob, sec):
    off, sz = sass_hmma.parse_cubin_text_sections(blob)[sec]
    return [(int.from_bytes(blob[k:k + 8], "little"), int.from_bytes(blob[k + 8:k + 16], "little"))
            for k in range(off, off + sz, 16)]


def _ctrl(blob, sec, i):
    return sass_hmma.decode_ampere_ctrl(_words(blob, sec)[i][1])


class _Scripted:
    """bench_fn returning scripted (ms, ok) per cubin identity: 'base' for the original, else by first match."""

    def __init__(self, orig, base, cand):
        self.orig, self.base, self.cand, self.calls = orig, list(base), list(cand), 0

    def __call__(self, blob):
        self.calls += 1
        return (self.base if blob == self.orig else self.cand).pop(0)


class TestSassTune(unittest.TestCase):
    def test_self_check(self):
        res = st.verify_sass_tune()
        self.assertTrue(res["ok"], res["checks"])

    def test_yield1_skips_unsafe_stalls(self):
        rng = random.Random(99)
        fams = ["HMMA"] * 16
        words = [(rng.getrandbits(64), st.make_ctrl_hi(rng, stall=s, yld=0, wr_bar=7, rd_bar=7, wait=0, reuse=0))
                 for s in range(16)]
        cubin = st.build_synthetic_cubin({"k": words}, sm=86, abi=7)
        insns = st.synthetic_disasm_fn({".text.k": fams})(cubin)[".text.k"]
        patched, n = st.patch_kernel_ctrl_words(cubin, ".text.k", insns, policy="hmma_yield1")
        self.assertEqual(n, 11)
        st.verify_sched_only_diff(cubin, patched)
        for s in range(16):
            expected_y = 1 if 1 <= s <= 11 else 0
            self.assertEqual(_ctrl(patched, ".text.k", s)["yield"], expected_y, f"stall={s}")

    def test_synthetic_elf_roundtrip(self):
        cubin, disasm = _fixture()
        arch = sass_hmma.detect_cubin_arch(cubin)
        self.assertEqual((arch["sm_num"], arch["abi_version"], arch["ctrl_word_patchable"]), (86, 7, True))
        secs = sass_hmma.parse_cubin_text_sections(cubin)
        self.assertEqual(set(secs), {SA, SB})
        self.assertEqual(secs[SA][1], 16 * len(FAMS_A))
        insns = disasm(cubin)
        self.assertEqual([(i["lo"], i["hi"]) for i in insns[SA]], _words(cubin, SA))
        self.assertEqual(st.verify_sched_only_diff(cubin, cubin), 0)

    def test_policies_change_only_sched_bits(self):
        cubin, disasm = _fixture()
        insns = disasm(cubin)[SA]
        before = _words(cubin, SA)
        for pol in st.POLICIES:
            with self.subTest(pol=pol):
                patched, n = st.patch_kernel_ctrl_words(cubin, SA, insns, policy=pol)
                self.assertEqual(st.verify_sched_only_diff(cubin, patched), n)
                self.assertEqual(_words(patched, SB), _words(cubin, SB))
                fams, _ = st._POLICY_TABLE[pol]
                for i, ((lo0, hi0), (lo1, hi1)) in enumerate(zip(before, _words(patched, SA))):
                    c0, c1 = sass_hmma.decode_ampere_ctrl(hi0), sass_hmma.decode_ampere_ctrl(hi1)
                    self.assertEqual(lo0, lo1)
                    self.assertEqual(hi0 & ~st.SCHED_HI_MASK, hi1 & ~st.SCHED_HI_MASK)
                    self.assertEqual([c0[k] for k in ("wait", "wr_bar", "rd_bar")], [c1[k] for k in ("wait", "wr_bar", "rd_bar")])
                    if FAMS_A[i] not in fams:
                        self.assertEqual(hi0, hi1)
                again, n2 = st.patch_kernel_ctrl_words(patched, SA, insns, policy=pol)
                if pol != "hmma_stall_dec1":  # the only non-idempotent policy: it steps down to stall 1
                    self.assertEqual((again, n2), (patched, 0))

    def test_policy_semantics(self):
        cubin, disasm = _fixture()
        insns = disasm(cubin)[SA]
        p, n = st.patch_kernel_ctrl_words(cubin, SA, insns, policy="hmma_stall_dec1")
        self.assertEqual(n, 3)  # 4 HMMA, the one with a nonzero wait mask is skipped
        self.assertEqual([_ctrl(p, SA, i)["stall"] for i in (0, 1, 4, 9)], [3, 3, 4, 3])
        p, n = st.patch_kernel_ctrl_words(cubin, SA, insns, policy="hmma_reuse_clear")
        self.assertEqual((n, [_ctrl(p, SA, i)["reuse"] for i in (0, 2)]), (4, [0, 1]))  # FFMA reuse untouched
        p, n = st.patch_kernel_ctrl_words(cubin, SA, insns, policy="ldgsts_yield1")
        self.assertEqual((n, _ctrl(p, SA, 3)["yield"], _ctrl(p, SA, 7)["yield"]), (2, 1, 1))
        p, n = st.patch_kernel_ctrl_words(cubin, SA, insns, policy="all_yield0")
        self.assertEqual(n, 7)
        self.assertEqual(_ctrl(p, SA, 8)["yield"], 1)  # MOV is not in any policy

    def test_refuses_bad_inputs(self):
        cubin, disasm = _fixture()
        insns = disasm(cubin)[SA]
        for sm, abi in ((100, 8), (120, 8), (90, 7), (70, 7)):
            bad, _ = _fixture(sm=sm, abi=abi)
            with self.subTest(sm=sm):
                with self.assertRaisesRegex(ValueError, "refusing"):
                    st.patch_kernel_ctrl_words(bad, SA, insns, policy="hmma_yield0")
                with self.assertRaisesRegex(ValueError, "refusing"):
                    st.tune_cubin_abab(bad, ["gemm_k"], lambda b: (1.0, True), disasm_fn=disasm)
        unknown = bytearray(cubin)
        unknown[48:52] = b"\x00\x00\x00\x00"
        self.assertRaises(ValueError, st.patch_kernel_ctrl_words, bytes(unknown), SA, insns, policy="hmma_yield0")
        self.assertRaises(ValueError, st.patch_kernel_ctrl_words, cubin, SA, insns, policy="hmma_yield2")
        self.assertRaises(ValueError, st.patch_kernel_ctrl_words, cubin, ".text.nope", insns, policy="hmma_yield0")
        stale = [dict(i) for i in insns]
        stale[0]["lo"] ^= 1
        self.assertRaisesRegex(ValueError, "lo", st.patch_kernel_ctrl_words, cubin, SA, stale, policy="hmma_yield0")
        stale = [dict(i) for i in insns]
        stale[1]["hi"] ^= 1 << 52  # wait bit differs: disassembly is not of these bytes
        self.assertRaisesRegex(ValueError, "hi", st.patch_kernel_ctrl_words, cubin, SA, stale, policy="hmma_yield0")
        oob = [dict(insns[0], idx=len(FAMS_A))]
        self.assertRaisesRegex(ValueError, "outside", st.patch_kernel_ctrl_words, cubin, SA, oob, policy="hmma_yield0")
        self.assertRaises(ValueError, st.tune_cubin_abab, cubin, ["missing_k"], lambda b: (1.0, True), disasm_fn=disasm)
        self.assertRaises(ValueError, st.tune_cubin_abab, cubin, ["gemm_k"], lambda b: (1.0, True), disasm_fn=disasm, rounds=0)
        self.assertRaises(ValueError, st.tune_cubin_abab, cubin, ["gemm_k"], lambda b: (1.0, True), disasm_fn=disasm,
                          policies=["nope"])

    def test_sched_only_diff_catches_every_frozen_bit(self):
        cubin, _ = _fixture()
        off = sass_hmma.parse_cubin_text_sections(cubin)[SA][0]
        allowed = 0
        for bit in range(64):
            for word, base in (("lo", off), ("hi", off + 8)):
                blob = bytearray(cubin)
                blob[base + bit // 8] ^= 1 << (bit % 8)
                ok = word == "hi" and (st.SCHED_HI_MASK >> bit) & 1
                if ok:
                    self.assertEqual(st.verify_sched_only_diff(cubin, bytes(blob)), 1)
                    allowed += 1
                else:
                    self.assertRaises(ValueError, st.verify_sched_only_diff, cubin, bytes(blob))
        self.assertEqual(allowed, 9)  # 4 stall + 1 yield + 4 reuse
        for pos in (10, len(cubin) - 3):  # ELF header and section table
            blob = bytearray(cubin)
            blob[pos] ^= 0x10
            self.assertRaises(ValueError, st.verify_sched_only_diff, cubin, bytes(blob))
        self.assertRaises(ValueError, st.verify_sched_only_diff, cubin, cubin + b"\x00")

    def test_abab_rejects_flaky_correctness(self):
        cubin, disasm = _fixture()
        bench = _Scripted(cubin, [(10.0, True)] * 20, [(5.0, True), (5.0, True), (5.0, True), (5.0, False)])
        res = st.tune_cubin_abab(cubin, ["gemm_k"], bench, disasm_fn=disasm, policies=["hmma_yield0"])
        self.assertTrue(res["ok"])
        self.assertEqual(res["applied"], [])
        self.assertIs(res["patched_cubin"], cubin)
        trial = res["trials"][0]
        self.assertEqual((trial["reason"], trial["failed_round"]), ("candidate_incorrect", 1))
        self.assertEqual(bench.calls, 3 + 4 + 3)  # baseline x3, round 0 (b c c b), round 1 (b c c-fail)

    def test_abab_rejects_noise_and_minority_wins(self):
        cubin, disasm = _fixture()
        bench = _Scripted(cubin, [(10.0, True)] * 20, [(9.99, True)] * 20)  # 0.1% < 0.25% floor
        res = st.tune_cubin_abab(cubin, ["gemm_k"], bench, disasm_fn=disasm, policies=["hmma_yield0"])
        self.assertEqual(res["trials"][0]["reason"], "below_noise_floor")
        # Median 9.9 beats 10 by 1%, but only the first paired round is a win.
        cand = [(1.0, True), (1.0, True), (9.9, True), (10.2, True), (9.9, True), (10.2, True)]
        bench = _Scripted(cubin, [(10.0, True)] * 20, cand)
        res = st.tune_cubin_abab(cubin, ["gemm_k"], bench, disasm_fn=disasm, policies=["hmma_yield0"])
        t = res["trials"][0]
        self.assertLess(t["cand_median_ms"], t["base_median_ms"] * 0.9975)
        self.assertEqual((t["wins"], t["reason"], res["applied"]), (1, "lost_paired_rounds", []))

    def test_nonfinite_latency_is_failure_and_baseline_failure(self):
        cubin, disasm = _fixture()
        bench = _Scripted(cubin, [(10.0, True)] * 20, [(float("nan"), True)] * 4)
        res = st.tune_cubin_abab(cubin, ["gemm_k"], bench, disasm_fn=disasm, policies=["hmma_yield0"])
        self.assertEqual(res["trials"][0]["reason"], "candidate_incorrect")
        res = st.tune_cubin_abab(cubin, ["gemm_k"], lambda b: (1.0, False), disasm_fn=disasm)
        self.assertFalse(res["ok"])
        self.assertIs(res["patched_cubin"], cubin)

    def test_flaky_base_reverts_everything(self):
        cubin, disasm = _fixture()
        state = {"n": 0}
        y0, _ = st.patch_kernel_ctrl_words(cubin, SA, disasm(cubin)[SA], policy="hmma_yield0")

        def bench(blob):
            if blob == cubin:
                return 10.0, True
            if blob == y0:  # accepted first, then fails as the base of the next trial
                state["n"] += 1
                return 9.0, state["n"] <= 6
            return 9.5, True

        res = st.tune_cubin_abab(cubin, ["gemm_k"], bench, disasm_fn=disasm, policies=["hmma_yield0", "fma_yield0"])
        self.assertFalse(res["ok"])
        self.assertIn("flaky", res["error"])
        self.assertIs(res["patched_cubin"], cubin)

    def test_greedy_multi_kernel_multi_policy(self):
        cubin, disasm = _fixture()
        noise = random.Random(3)

        def bench(blob):
            ms = 20.0
            if all(_ctrl(blob, SA, i)["yield"] == 0 for i in (0, 1, 4, 9)):
                ms -= 1.0
            if _ctrl(blob, SB, 1)["yield"] == 0:  # FFMA in attn_k
                ms -= 0.5
            if _ctrl(blob, SA, 3)["yield"] == 1:  # LDGSTS yield hurts
                ms += 0.3
            ok = all(_ctrl(blob, s, i)["stall"] == _ctrl(cubin, s, i)["stall"] for s in (SA, SB) for i in range(3))
            return ms * (1 + noise.uniform(-1e-4, 1e-4)), ok

        pols = ["hmma_yield0", "hmma_yield1", "ldgsts_yield1", "fma_yield0", "hmma_stall_dec1", "all_yield0"]
        res = st.tune_cubin_abab(cubin, ["gemm_k", SB], bench, disasm_fn=disasm, policies=pols, max_passes=2)
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual([(a["kernel"], a["policy"]) for a in res["applied"]], [(SA, "hmma_yield0"), (SB, "fma_yield0")])
        self.assertAlmostEqual(res["total_gain_pct"], 7.5, delta=0.1)
        reasons = {(t["kernel"], t["policy"]): t["reason"] for t in res["trials"] if t["pass"] == 0}
        self.assertEqual(reasons[(SA, "hmma_yield1")], "duplicate")  # would restore the original bytes
        self.assertEqual(reasons[(SA, "ldgsts_yield1")], "below_noise_floor")
        self.assertEqual(reasons[(SA, "hmma_stall_dec1")], "candidate_incorrect")
        self.assertEqual(reasons[(SB, "hmma_yield0")], "below_noise_floor")
        out = res["patched_cubin"]
        self.assertEqual(st.verify_sched_only_diff(cubin, out), res["n_words_modified"])
        self.assertEqual(res["n_words_modified"], 5 + 1)  # 4 HMMA + IMMA in gemm_k, FFMA in attn_k
        for s, fams in ((SA, FAMS_A), (SB, FAMS_B)):
            for i in range(len(fams)):
                a, b = _ctrl(cubin, s, i), _ctrl(out, s, i)
                self.assertEqual((a["stall"], a["wait"], a["wr_bar"], a["rd_bar"], a["reuse"]),
                                 (b["stall"], b["wait"], b["wr_bar"], b["rd_bar"], b["reuse"]))

    def test_default_disasm_goes_through_nvdisasm_parser(self):
        cubin, _ = _fixture()
        lines = []
        for sec, fams in ((SA, FAMS_A), (SB, FAMS_B)):
            lines.append(f'\t.section\t{sec},"ax",@progbits')
            for i, ((lo, hi), fam) in enumerate(zip(_words(cubin, sec), fams)):
                op = {"HMMA": "HMMA.16816.F32 R8, R12, R16, R8", "LDGSTS": "LDGSTS.E.BYPASS.128 [R2], [R4.64]"}.get(fam, f"{fam} R1, R2, R3")
                lines.append(f"        /*{i * 16:04x}*/                   {op} ;   /* 0x{lo:016x} */")
                lines.append(f"                                                         /* 0x{hi:016x} */")
        seen = []

        def fake_run(cmd, **kw):
            seen.append(Path(cmd[-1]).read_bytes() == cubin)
            return mock.Mock(stdout="\n".join(lines) + "\n")

        with mock.patch.object(sass_hmma.subprocess, "run", side_effect=fake_run):
            res = st.tune_cubin_abab(cubin, ["gemm_k"], lambda b: (9.0 if b != cubin else 10.0, True),
                                     policies=["hmma_yield0"])
        self.assertEqual(seen, [True])
        self.assertEqual([a["policy"] for a in res["applied"]], ["hmma_yield0"])
        self.assertEqual(res["n_words_modified"], 5)

    def test_stdlib_only(self):
        code = ("import sys; from anything_assembly.primitives import sass_tune as s; "
                "assert s.verify_sass_tune()['ok']; bad = {'numpy', 'torch'} & set(sys.modules); "
                "assert not bad, bad")
        subprocess.run([sys.executable, "-c", code], check=True)


# -------------------------------------------------------------------------------------------------------------------
# Warp-lockstep PTX interpreter for the lattice kernels.

M32, M64 = 0xFFFFFFFF, (1 << 64) - 1
_FA = array("f", [0.0])
NAN = float("nan")


def _f32(x):
    _FA[0] = x
    return _FA[0]


def _b2f(u):
    return struct.unpack("<f", (u & M32).to_bytes(4, "little"))[0]


def _f2b(f):
    return int.from_bytes(struct.pack("<f", f), "little")


def _s32(u):
    return u - (1 << 32) if u & 0x80000000 else u


def _fdiv(a, b):
    try:
        return _f32(a / b)
    except ZeroDivisionError:
        return NAN if (a == 0.0 or a != a) else math.copysign(float("inf"), a) * math.copysign(1.0, b)


def _split_args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


_MEM_FMT = {"u32": ("<I", 4), "b32": ("<I", 4), "s32": ("<i", 4), "f32": ("<f", 4), "u16": ("<H", 2),
            "u64": ("<Q", 8), "b64": ("<Q", 8)}
_MASK = {"u32": M32, "b32": M32, "s32": M32, "u64": M64, "b64": M64, "s64": M64}
_CMP = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "lt": lambda a, b: a < b,
        "le": lambda a, b: a <= b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b}


class _Mem:
    def __init__(self):
        self.regions, self.next = [], 0x10000000

    def add(self, size, read=None, buf=None):
        base = self.next
        self.next += (size + 0xFFFF) & ~0xFFFF
        self.regions.append((base, size, read, buf))
        return base

    def alloc(self, data):
        buf = bytearray(data)
        return self.add(len(buf), buf=buf), buf

    def _find(self, addr, n):
        for base, size, read, buf in self.regions:
            if base <= addr and addr + n <= base + size:
                return addr - base, read, buf
        raise IndexError(f"global access 0x{addr:x}+{n} out of bounds")

    def read(self, addr, n):
        off, read, buf = self._find(addr, n)
        return read(off, n) if read else bytes(buf[off:off + n])

    def write(self, addr, data):
        off, read, buf = self._find(addr, len(data))
        if buf is None:
            raise IndexError("write to read-only table")
        buf[off:off + len(data)] = data


class PtxKernel:
    def __init__(self, ptx, name):
        start = ptx.index(f".visible .entry {name}(")
        text = ptx[start:ptx.index("\n}\n", start)]
        header, body = text.split("\n{\n", 1)
        self.params = re.findall(r"\.param \.(\w+) (\w+)", header)
        self.ntid = int(re.search(r"\.reqntid (\d+), 1, 1", header).group(1))
        self.smem, raw, labels = 0, [], {}
        for line in body.split("\n"):
            line = line.strip()
            if line.startswith(".shared"):
                self.smem = int(re.search(r"smem\[(\d+)\]", line).group(1))
            elif line.startswith(".reg") or not line:
                continue
            elif line.startswith("$") and line.endswith(":"):
                labels[line[:-1]] = len(raw)
            else:
                raw.extend(s.strip() for s in line.split(";") if s.strip())
        self.labels = labels
        self.code = [self._compile(s) for s in raw]

    # -- operand access ---------------------------------------------------------------------------------------------
    @staticmethod
    def _get(tok, ty):
        isf = ty == "f32"
        if tok == "%tid.x":
            return lambda R: R["%tid.x"]
        if tok == "smem":
            return lambda R: 0
        if tok.startswith("%f_"):
            return (lambda R: R[tok]) if isf else (lambda R: _f2b(R[tok]))
        if tok.startswith("%"):
            return (lambda R: _b2f(R[tok])) if isf else (lambda R: R[tok])
        if tok.startswith("0f"):
            c = _b2f(int(tok[2:], 16)) if isf else int(tok[2:], 16)
        elif tok.startswith("0x"):
            c = int(tok, 16)
        else:
            c = float(tok) if isf else int(tok) & _MASK.get(ty, M64)
        return lambda R: c

    @staticmethod
    def _put(tok):
        if tok.startswith("%f_"):
            def put(R, v):
                R[tok] = _b2f(v) if type(v) is int else v
        else:
            def put(R, v):
                R[tok] = _f2b(v) if type(v) is float else v
        return put

    def _addr(self, tok):
        m = re.fullmatch(r"\[(%?\w+)(?:\+(-?\d+))?\]", tok)
        g, off = self._get(m.group(1), "u64"), int(m.group(2) or 0)
        return lambda R: (g(R) + off) & M64

    # -- compile ---------------------------------------------------------------------------------------------------
    def _compile(self, s):
        guard, neg = None, False
        if s.startswith("@"):
            g, s = s.split(None, 1)
            neg = g.startswith("@!")
            guard = g[2:] if neg else g[1:]
        op, _, rest = s.partition(" ")
        args = _split_args(rest)
        parts = op.split(".")
        base = parts[0]
        if base == "bra":
            return ("bra", guard, neg, self.labels[args[0]])
        if base in ("ret", "bar"):
            return (base, guard, neg, None)
        if base == "shfl":
            return ("shfl", guard, neg, (parts[2], args[0], args[1], self._get(args[2], "u32")))
        if base == "vote":
            return ("vote", guard, neg, (args[0], args[1]))
        return ("alu", guard, neg, self._alu(parts, args))

    def _alu(self, parts, args):
        base, ty = parts[0], parts[-1]
        if base in ("ld", "st"):
            space, fmt = parts[1], _MEM_FMT[ty]
            if base == "ld" and space == "param":
                name, put = args[1].strip("[]"), self._put(args[0])
                return lambda R: put(R, self.param_values[name])
            regs = args[0 if base == "ld" else 1].strip("{}").split(",")
            n = len(regs)
            addr = self._addr(args[1 if base == "ld" else 0])
            shared = space == "shared"
            if base == "ld":
                puts = [self._put(r.strip()) for r in regs]
                full = f"<{n}{fmt[0][1]}"

                def ld(R):
                    a = addr(R)
                    raw = bytes(self.shared[a:a + n * fmt[1]]) if shared else self.gmem.read(a, n * fmt[1])
                    if len(raw) != n * fmt[1]:
                        raise IndexError("shared load out of bounds")
                    for p, v in zip(puts, struct.unpack(full, raw)):
                        p(R, v)
                return ld
            gets = [self._get(r.strip(), ty) for r in regs]

            def stx(R):
                a = addr(R)
                raw = b"".join(struct.pack(fmt[0], g(R)) for g in gets)
                if shared:
                    if a + len(raw) > len(self.shared):
                        raise IndexError("shared store out of bounds")
                    self.shared[a:a + len(raw)] = raw
                else:
                    self.gmem.write(a, raw)
            return stx
        put = self._put(args[0])
        if base == "setp":
            cmp, comb = _CMP[parts[1]], (parts[2] if len(parts) == 4 else None)
            ga, gb = self._get(args[1], ty), self._get(args[2], ty)
            gc = self._get(args[3], "pred") if comb else None
            isf, sgn = ty == "f32", ty == "s32"

            def setp(R):
                a, b = ga(R), gb(R)
                if sgn:
                    a, b = _s32(a), _s32(b)
                r = False if (isf and (a != a or b != b)) else cmp(a, b)
                if comb == "and":
                    r = r and gc(R)
                elif comb == "or":
                    r = r or gc(R)
                put(R, bool(r))
            return setp
        if base == "selp":
            ga, gb, gc = self._get(args[1], ty), self._get(args[2], ty), self._get(args[3], "pred")
            return lambda R: put(R, ga(R) if gc(R) else gb(R))
        if base == "cvt":
            ga = self._get(args[1], parts[-1])
            mask = _MASK[parts[-2]]
            return lambda R: put(R, ga(R) & mask)
        srcty = "u32" if ("wide" in parts and ty == "u32") else ty
        gs = [self._get(a, srcty) for a in args[1:]]
        if base in ("shl", "shr"):
            gs[1] = self._get(args[2], "u32")
        mask = _MASK.get(ty, M32)
        isf = ty == "f32"
        f = self._binop(base, parts, ty, mask, isf)
        if len(gs) == 1:
            g0 = gs[0]
            return lambda R: put(R, f(g0(R)))
        g0, g1 = gs
        return lambda R: put(R, f(g0(R), g1(R)))

    @staticmethod
    def _binop(base, parts, ty, mask, isf):
        if isf:
            return {"add": lambda a, b: _f32(a + b), "sub": lambda a, b: _f32(a - b), "mul": lambda a, b: _f32(a * b),
                    "div": _fdiv, "max": opt9._fmax, "min": lambda a, b: -opt9._fmax(-a, -b),
                    "neg": lambda a: -a, "mov": lambda a: a, "ex2": opt9.ex2_approx_ftz,
                    "rcp": opt9.rcp_approx_ftz}[base]
        if base == "mul":
            if "wide" in parts:
                return (lambda a, b: (_s32(a) * _s32(b)) & M64) if ty == "s32" else (lambda a, b: a * b)
            return lambda a, b: (a * b) & mask
        if ty == "pred":
            return {"and": lambda a, b: a and b, "or": lambda a, b: a or b, "not": lambda a: not a}[base]
        width = 64 if mask == M64 else 32
        return {
            "add": lambda a, b: (a + b) & mask, "sub": lambda a, b: (a - b) & mask,
            "and": lambda a, b: a & b, "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b,
            "not": lambda a: ~a & mask, "mov": lambda a: a & mask, "neg": lambda a: -a & mask,
            "shl": lambda a, b: (a << b) & mask if b < width else 0,
            "shr": (lambda a, b: (_s32(a) >> min(b, 31)) & mask) if ty == "s32" else (lambda a, b: a >> b if b < width else 0),
            "min": (lambda a, b: min(_s32(a), _s32(b)) & mask) if ty == "s32" else min,
            "max": (lambda a, b: max(_s32(a), _s32(b)) & mask) if ty == "s32" else max,
            "brev": lambda a: int(f"{a:032b}"[::-1], 2), "clz": lambda a: 32 - a.bit_length(),
            "popc": lambda a: bin(a).count("1"),
        }[base]

    # -- execute ---------------------------------------------------------------------------------------------------
    def run(self, params, gmem):
        names = [p for _, p in self.params]
        missing = set(names) ^ set(params)
        if missing:
            raise ValueError(f"param mismatch: {sorted(missing)}")
        self.param_values = {}
        for ty, name in self.params:
            v = params[name]
            self.param_values[name] = _f32(v) if ty == "f32" else int(v) & _MASK[ty]
        self.gmem, self.shared = gmem, bytearray(self.smem)
        nt = self.ntid
        regs = [{"%tid.x": t} for t in range(nt)]
        pcs, state = [0] * nt, [0] * nt  # 0 run, 1 at barrier, 2 exited
        steps = 0
        while True:
            for w in range(nt // 32):
                steps += self._run_warp(range(32 * w, 32 * w + 32), regs, pcs, state)
            if all(s == 2 for s in state):
                return steps
            for t in range(nt):
                if state[t] == 1:
                    state[t] = 0

    def _run_warp(self, lanes, regs, pcs, state):
        code, steps = self.code, 0
        while True:
            act = [t for t in lanes if state[t] == 0]
            if not act:
                return steps
            pc = min(pcs[t] for t in act)
            grp = [t for t in act if pcs[t] == pc]
            kind, guard, neg, arg = code[pc]
            on = grp if guard is None else [t for t in grp if regs[t][guard] != neg]
            nxt = pc + 1
            steps += 1
            if kind == "alu":
                for t in on:
                    arg(regs[t])
                for t in grp:
                    pcs[t] = nxt
            elif kind == "bra":
                for t in grp:
                    pcs[t] = nxt
                for t in on:
                    pcs[t] = arg
            elif kind == "ret":
                for t in grp:
                    pcs[t] = nxt
                for t in on:
                    state[t] = 2
            elif kind == "bar":
                if len(grp) != len(act):
                    raise RuntimeError(f"divergent bar.sync at {pc}")
                for t in grp:
                    pcs[t], state[t] = nxt, 1
            elif kind == "shfl":
                if len(grp) != 32 or guard is not None:
                    raise RuntimeError(f"shfl.sync with {len(grp)} lanes at {pc}")
                mode, dst, src, gb = arg
                vals = [regs[t][src] for t in grp]
                for t in grp:
                    lane, b = t & 31, gb(regs[t])
                    j = (lane ^ b) if mode == "bfly" else (b & 31)
                    regs[t][dst] = vals[j if j < 32 else lane]
                    pcs[t] = nxt
            elif kind == "vote":
                if len(grp) != 32:
                    raise RuntimeError(f"vote.sync with {len(grp)} lanes at {pc}")
                dst, p = arg
                bal = 0
                for t in grp:
                    if regs[t][p]:
                        bal |= 1 << (t & 31)
                for t in grp:
                    regs[t][dst] = bal
                    pcs[t] = nxt
            else:
                raise RuntimeError(kind)


EOS = opt9.EOS_IDS[0]


def _problem(seed, *, invalid=True, eos=True, boost=1.5):
    rng = random.Random(seed)
    pool = [t for t in rng.sample(range(1000, opt9.VOCAB), 48) if t not in opt9.EOS_IDS]
    anchor = pool[0]
    table = lambda: {t: [opt9.bf16_round(rng.gauss(0, 0.25)) for _ in range(256)] for t in pool + [EOS]}
    pred, succ = table(), table()
    hp = [[_f32(rng.gauss(0, 1.0)) for _ in range(256)] for _ in range(7)]
    ids, vals = [], []
    for s in range(7):
        row = rng.sample(pool, 16)
        v = sorted((_f32(rng.gauss(0, 1.2)) for _ in range(16)), reverse=True)
        v[0] = _f32(v[0] + boost)  # a confident top-1 lets the tree reach depth 7
        if eos and s == 2:
            row[3] = EOS
        if invalid and s == 1:
            row[15] = 0xFFFFFFFF
        ids.append(row)
        vals.append(v)
    return dict(anchor=anchor, pred=pred, succ=succ, hp=hp, ids=ids, vals=vals)


def _run_lattice(kern, prob, *, m_max, max_br, c_base, c_tok, cal=None, null_tail=False):
    mem = _Mem()
    def row_read(tbl):
        packed = {t: struct.pack("<256H", *[_f2b(v) >> 16 for v in row]) for t, row in tbl.items()}
        zero = bytes(512)
        return lambda off, n: packed.get(off // 512, zero)[off % 512:off % 512 + n]
    p_pred = mem.add(opt9.VOCAB * 512, read=row_read(prob["pred"]))
    p_succ = mem.add(opt9.VOCAB * 512, read=row_read(prob["succ"]))
    p_hp, _ = mem.alloc(struct.pack("<1792f", *[v for row in prob["hp"] for v in row]))
    p_cv, _ = mem.alloc(struct.pack("<112f", *[v for row in prob["vals"] for v in row]))
    p_ci, _ = mem.alloc(struct.pack("<112I", *[v for row in prob["ids"] for v in row]))
    p_anc, _ = mem.alloc(struct.pack("<I", prob["anchor"]))
    p_meta, meta = mem.alloc(b"\xa5" * (opt9.META_WORDS * 4))
    params = dict(p_hp=p_hp, p_sel_pred=p_pred, p_sel_succ=p_succ, p_cand_vals=p_cv, p_cand_ids=p_ci, p_anchor_ptr=p_anc,
                  p_tree_toks=p_meta, p_tree_parent=p_meta + 64, p_tree_depth=p_meta + 128, p_tree_ancmask=p_meta + 192,
                  p_tree_save_slot=p_meta + 256, p_tree_load_slot=p_meta + 320, p_spine_out=p_meta + 384,
                  p_out_m=p_meta + 412, p_m_max=m_max, p_max_branches=max_br, p_c_base=c_base, p_c_tok=c_tok)
    out = {}
    if cal is not None:
        p_tail, tail = mem.alloc(b"\xa5" * 4)
        p_gain, gain = mem.alloc(b"\xa5" * 4)
        params.update(p_beta_log=cal[0], p_beta_bilin=cal[1], p_c_tok_branch=cal[2],
                      p_p_tail_out=0 if null_tail else p_tail, p_exp_gain_out=0 if null_tail else p_gain)
    kern.run(params, mem)
    out["meta"] = list(struct.unpack("<104I", bytes(meta)))
    if cal is not None and not null_tail:
        out["tail_bits"], out["gain_bits"] = bytes(tail), bytes(gain)
    return out


def _sim(prob, **kw):
    bil = opt9.make_bilinear_fn(prob["hp"], prob["pred"], prob["succ"], prob["ids"])
    return opt9.simulate_lattice_m16_cal(prob["anchor"], prob["vals"], prob["ids"], bilin=bil, **kw)


def _check_tree(test, res, m_max):
    """Structural invariants of the DFS-preorder tree the engine consumes."""
    m = res["out_m"]
    test.assertTrue(1 <= m <= m_max)
    par, dep, anc = res["parent"], res["depth"], res["ancmask"]
    test.assertEqual((par[0], dep[0], anc[0]), (0xFFFFFFFF, 0, 1))
    for i in range(1, m):
        test.assertLess(par[i], i)
        test.assertEqual(dep[i], dep[par[i]] + 1)
        test.assertEqual(anc[i], anc[par[i]] | (1 << i))
        test.assertLessEqual(dep[i], opt9.TREE_MAX_DEPTH)
    for i in range(m, 16):
        test.assertEqual((par[i], dep[i], anc[i]), (0, 1, 1))
    test.assertAlmostEqual(res["exp_gain"], 1.0 + sum(res["node_prob"][1:]), delta=1e-5)


class TestTreeOpt9(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ptx = opt9.build_tree_opt9_ptx(include_base=True)
        cls.base = PtxKernel(cls.ptx, "df_lattice_build_m16")
        cls.cal = PtxKernel(cls.ptx, "df_lattice_build_m16_cal")

    def _body(self, name):
        start = self.ptx.index(f".visible .entry {name}(")
        return self.ptx[start:self.ptx.index("\n}\n", start)]

    def test_abi_and_static_resources(self):
        base = [(ty, p) for ty, p in self.base.params]
        cal = [(ty, p) for ty, p in self.cal.params]
        self.assertEqual(len(base), 18)
        self.assertEqual(cal[:18], base)
        self.assertEqual(cal[18:], [("f32", "p_beta_log"), ("f32", "p_beta_bilin"), ("f32", "p_c_tok_branch"),
                                    ("u64", "p_p_tail_out"), ("u64", "p_exp_gain_out")])
        self.assertEqual([tuple(x) for x in opt9.LATTICE_CAL_PARAMS], cal)
        body = self._body("df_lattice_build_m16_cal")
        self.assertIn(".reqntid 256, 1, 1", body)
        self.assertEqual([int(x) for x in re.findall(r"\.shared[^\n]*smem\[(\d+)\]", body)], [opt9.LATTICE_SMEM])
        self.assertLessEqual(opt9.LATTICE_SMEM, 4096)
        self.assertIsNone(re.search(r"(^|[;\s])(atom|red)\.", body))  # no atomics at all, float or integer
        for bad in (".extern", ".local", "ld.local", "st.local"):
            self.assertNotIn(bad, body)
        labels = set(re.findall(r"^(\$\w+):", body, flags=re.M))
        self.assertTrue(set(re.findall(r"bra (\$\w+);", body)) <= labels)
        self.assertEqual(body.count("bar.sync 0"), self._body("df_lattice_build_m16").count("bar.sync 0"))

    def test_runpy_and_mixin_import(self):
        ns = runpy.run_path(str(OPT9_PATH))
        self.assertIn("TreeOpt9Mixin", ns)
        ptx = ns["build_tree_opt9_ptx"]()
        self.assertEqual(re.findall(r"\.visible \.entry (\w+)", ptx), ["df_lattice_build_m16_cal"])
        self.assertTrue(callable(getattr(ns["TreeOpt9Mixin"], "emit_all_tree_opt9")))
        code = (f"import sys; sys.path.insert(0, {str(QWEN_DIR)!r}); import gen_ptx_tree_opt9 as m; "
                "bad = {'numpy', 'torch', 'gen_ptx_batch_sm86'} & set(sys.modules); assert not bad, bad")
        subprocess.run([sys.executable, "-c", code], check=True)

    @unittest.skipUnless(shutil.which("ptxas"), "ptxas not on PATH")
    def test_ptxas_zero_spills(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "opt9.ptx"
            p.write_text(opt9.build_tree_opt9_ptx())
            r = subprocess.run(["ptxas", "-O3", "-arch=sm_86", "-v", str(p), "-o", str(Path(tmp) / "o.cubin")],
                               capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("0 bytes spill stores, 0 bytes spill loads", r.stderr)
        self.assertNotRegex(r.stderr, r"[1-9]\d* bytes spill")

    def test_defaults_bit_identical_to_base_and_simulator(self):
        # (seed, boost, c_tok): a stopped tree with a branch and a depth-7 tail; a full M=16 tree with 3 branch nodes.
        for seed, boost, c_tok in ((11, 3.0, 0.1), (23, 1.5, 0.1)):
            with self.subTest(seed=seed):
                prob = _problem(seed, boost=boost)
                kw = dict(m_max=16, max_br=4, c_base=6.8, c_tok=c_tok)
                base = _run_lattice(self.base, prob, **kw)
                cal = _run_lattice(self.cal, prob, cal=(1.0, 1.0, c_tok), **kw)
                self.assertEqual(cal["meta"], base["meta"])
                sim = _sim(prob, m_max=16, max_branches=4, c_base=6.8, c_tok=c_tok)
                self.assertEqual(sim["meta"], base["meta"])
                self.assertEqual(cal["tail_bits"], struct.pack("<f", sim["p_tail"]))
                self.assertEqual(cal["gain_bits"], struct.pack("<f", sim["exp_gain"]))
                _check_tree(self, sim, 16)
                if seed == 11:
                    self.assertTrue(10 <= sim["out_m"] < 16 and sim["n_branch_nodes"] >= 1 and sim["p_tail"] > 0.0)
                else:
                    self.assertTrue(sim["out_m"] == 16 and sim["n_branch_nodes"] >= 3)

    def test_calibrated_params_match_simulator(self):
        prob = _problem(23)
        for cal, kw in (((0.6, 1.7, 1.6), dict(m_max=16, max_br=4, c_base=6.8, c_tok=0.5)),
                        ((1.8, 0.4, 0.2), dict(m_max=12, max_br=2, c_base=3.0, c_tok=0.9))):
            with self.subTest(cal=cal):
                got = _run_lattice(self.cal, prob, cal=cal, **kw)
                sim = _sim(prob, m_max=kw["m_max"], max_branches=kw["max_br"], c_base=kw["c_base"], c_tok=kw["c_tok"],
                           beta_log=cal[0], beta_bilin=cal[1], c_tok_branch=cal[2])
                ref = _sim(prob, m_max=kw["m_max"], max_branches=kw["max_br"], c_base=kw["c_base"], c_tok=kw["c_tok"])
                self.assertEqual(got["meta"], sim["meta"])
                self.assertEqual(got["tail_bits"], struct.pack("<f", sim["p_tail"]))
                self.assertEqual(got["gain_bits"], struct.pack("<f", sim["exp_gain"]))
                self.assertNotEqual(sim["meta"], ref["meta"])  # the knobs do change the tree
                _check_tree(self, sim, kw["m_max"])

    def test_null_telemetry_pointers_and_chain_mode(self):
        prob = _problem(5, invalid=False, eos=False)
        got = _run_lattice(self.cal, prob, m_max=8, max_br=0, c_base=6.8, c_tok=0.5, cal=(1.0, 1.0, 0.5), null_tail=True)
        sim = _sim(prob, m_max=8, max_branches=0)
        self.assertEqual(got["meta"], sim["meta"])
        self.assertEqual(sim["n_branch_nodes"], 0)
        self.assertEqual(sim["depth"][:sim["out_m"]], list(range(sim["out_m"])))

    def test_simulator_knobs(self):
        prob = _problem(31)
        bil = opt9.make_bilinear_fn(prob["hp"], prob["pred"], prob["succ"], prob["ids"], cache={})
        run = lambda **kw: opt9.simulate_lattice_m16_cal(prob["anchor"], prob["vals"], prob["ids"], bilin=bil, **kw)
        free = run(m_max=16, max_branches=4, c_tok=0.0)
        self.assertEqual(free["out_m"], 16)  # c_tok <= 0 disables stopping
        _check_tree(self, free, 16)
        no_branch = run(m_max=16, max_branches=4, c_tok=0.05, c_tok_branch=1e6)
        self.assertEqual(no_branch["n_branch_nodes"], 0)  # siblings priced out
        cheap = run(m_max=16, max_branches=4, c_tok=0.5, c_tok_branch=0.05)
        dear = run(m_max=16, max_branches=4, c_tok=0.5, c_tok_branch=3.0)
        self.assertGreaterEqual(cheap["n_branch_nodes"], dear["n_branch_nodes"])
        self.assertGreater(cheap["out_m"], dear["out_m"])
        sharp = run(m_max=16, max_branches=4, beta_log=4.0, beta_bilin=0.0)
        flat = run(m_max=16, max_branches=4, beta_log=0.25, beta_bilin=0.0)
        self.assertGreater(sharp["node_prob"][1], flat["node_prob"][1])
        self.assertEqual(run(m_max=1)["out_m"], 1)
        eos_root = opt9.simulate_lattice_m16_cal(EOS, prob["vals"], prob["ids"], bilin=bil)
        self.assertEqual((eos_root["out_m"], eos_root["exp_gain"], eos_root["p_tail"]), (1, 1.0, 0.0))
        for r in (free, no_branch, cheap, dear, sharp, flat):
            self.assertEqual(r["p_tail"], max([p for p, d in zip(r["node_prob"], r["depth"]) if d == 7], default=0.0))

    def test_bilinear_order_is_close_to_exact_sum(self):
        rng = random.Random(2)
        hp = [_f32(rng.gauss(0, 1)) for _ in range(256)]
        pred = [opt9.bf16_round(rng.gauss(0, 0.3)) for _ in range(256)]
        succ = [[opt9.bf16_round(rng.gauss(0, 0.3)) for _ in range(256)] for _ in range(16)]
        got = opt9.lattice_bilinear_f32(hp, pred, succ)
        import math
        for c in range(16):
            exact = math.fsum(pred[r] * hp[r] * succ[c][r] for r in range(256))
            self.assertAlmostEqual(got[c], exact, delta=1e-4 * (1 + abs(exact)))


if __name__ == "__main__":
    unittest.main()
