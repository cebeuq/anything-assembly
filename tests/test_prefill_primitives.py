"""GPU-free coordinates, bit identities, launch ABI and independent numerical checks."""

import hashlib
import itertools
import math
import os
import random
import re
import struct
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from anything_assembly.contracts import Contract, scalar_value
from anything_assembly.primitives import prefill as pf
from anything_assembly.primitives import sass_hmma as sass
from anything_assembly.primitives.prefill.dense import _compressed_b


TILE = pf.Tile(32, 32, 32, 2, 2, 2)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def half(x):
    return struct.unpack("<e", struct.pack("<H", x))[0]


class BitOps:
    """Execute the integer and half2 subset used by the actual PTX dequant builders."""

    def __init__(self):
        self.trace = []

    def op(self, op, *args):
        self.trace.append(op)
        a, *rest = [int(x, 0) if isinstance(x, str) else x for x in args]
        if op == "mov.b32":
            return a
        b = rest[0]
        if op == "prmt.b32":
            raw = (b << 32) | a
            result = 0
            for j in range(4):
                sel = (rest[1] >> (4*j)) & 15
                x = (raw >> (8*(sel & 7))) & 255
                if sel & 8:
                    x = 255 if x >= 128 else 0
                result |= x << (8*j)
            return result
        if op == "lop3.b32":
            c, lut = rest[1:]
            def bit(i):
                idx = ((a >> i & 1) << 2) | ((b >> i & 1) << 1) | (c >> i & 1)
                return (lut >> idx) & 1
            return sum(bit(i) << i for i in range(32))
        if op.endswith(".f16x2"):
            sign = -1 if op == "sub.f16x2" else 1
            vals = [half(a >> i & 65535) + sign * half(b >> i & 65535) for i in (0, 16)]
            return int.from_bytes(struct.pack("<ee", *vals), "little")
        return {"and.b32": lambda: a & b, "xor.b32": lambda: a ^ b,
                "shl.b32": lambda: (a << b) & 0xffffffff, "shr.u32": lambda: a >> b,
                "or.b32": lambda: a | b}[op]()

    def mul(self, a, b):
        return (a * b) & 0xffffffff

    def add(self, a, b):
        return (a + b) & 0xffffffff


class SharedOps(BitOps):
    """Feed the generated fragment loader an independently laid-out shared tile."""

    def __init__(self, data, lane):
        super().__init__()
        self.data = data
        self.lane = lane
        self.t = lane % 4

    def op(self, opcode, *args):
        if opcode.startswith("ld.shared."):
            addr = sum(map(int, args[0].strip("[]").split("+")))
            size = int(opcode.rsplit(".", 1)[1][1:]) // 8
            return int.from_bytes(self.data[addr:addr+size], "little")
        return super().op(opcode, *args)

    def swizzle(self, row, vec, pitch, base):
        return base + pf.offset(row, vec, pitch)

    def mad(self, a, b, c):
        return a*b+c


class PrefillTests(unittest.TestCase):
    def test_layout_bank_bijection(self):
        for p in (1, 2, 4, 8, 16, 32):
            offsets = [pf.offset(r, j, p) for r in range(128) for j in range(p)]
            self.assertEqual(sorted(offsets), list(range(0, 128*p*16, 16)))
            banks = [x // 16 % 8 for x in offsets]
            for start in range(0, len(banks), 8):
                self.assertEqual(len(set(banks[start:start+8])), 8)
            for r in range(0, 128, 8):
                for j in range(p):
                    self.assertEqual(len(set(banks[r*p+j:(r+8)*p:p])), 8)
        self.assertEqual([pf.offset(i, 0, 4) // 16 % 8 for i in range(8)], [0, 4, 1, 5, 2, 6, 3, 7])
        self.assertEqual(len({(4*i + (i & 3)) % 8 for i in range(8)}), 4)
        for bad in ((-1, 0, 1), (1, 2, 2), (1, 0, 3)):
            self.assertRaises(ValueError, pf.offset, *bad)

    def test_fragments(self):
        for u in (2, 4):
            for fn, regs, height in ((pf.fragment_a, 4, 16), (pf.fragment_b, 2, 8), (pf.fragment_b, 4, 16)):
                starts = [fn(l, r, u) for l in range(32) for r in range(regs)]
                got = [(i, j+c) for i, j in starts for c in range(u)]
                self.assertEqual(sorted(got), list(itertools.product(range(height), range(8*u))))
        d = [pf.fragment_d(l, r) for l in range(32) for r in range(4)]
        self.assertEqual(sorted(d), list(itertools.product(range(16), range(8))))
        for which in ("a", "v", "kt", "b4"):
            self.assertEqual({pf.matrix_coords(l, which) for l in range(32)}, set(itertools.product(range(16), range(2))))
        for l in range(32):
            self.assertEqual(pf.matrix_coords(l, "b"), pf.matrix_coords(l % 16, "b"))
            for r in range(4):
                row, col = pf.fragment_d(l, 2*(r % 2))
                self.assertEqual(pf.fragment_a(l, r), (row, col + 8*(r//2)))

    def test_ring_and_tail(self):
        class Recorder:
            def emit(self, line):
                trace.append(line)
        for stages, count in itertools.product((2, 3), range(1, 20)):
            trace, live, ready, queue, seen = [], {}, set(), [], []
            pf.emit_stage_loop(Recorder(), stages, count, lambda i, j: trace.append(("put", i, j)),
                               lambda i, j: trace.append(("read", i, j)))
            for op in trace:
                if isinstance(op, tuple):
                    kind, i, slot = op
                    if kind == "put":
                        self.assertNotIn(slot, live)
                        live[slot] = i
                        queued = i
                    else:
                        self.assertIn(i, ready)
                        self.assertEqual(live.pop(slot), i)
                        seen.append(i)
                elif op == "cp.async.commit_group;":
                    queue.append(queued)
                elif op.startswith("cp.async.wait"):
                    n = int(op.split()[-1][:-1])
                    self.assertEqual(n, min(stages - 2, count - 1 - len(seen)))
                    while len(queue) > n:
                        ready.add(queue.pop(0))
            self.assertFalse(queue or live)
            self.assertEqual(seen, list(range(count)))
        trace = []
        for tail in (0, 1, 15, 16):
            pf.emit_copy(Recorder(), "%dst", "%ptr", tail)
        self.assertIn("16, 0;", trace[0])
        self.assertNotIn("16, 16", trace[-1])
        self.assertRaises(ValueError, pf.emit_copy, Recorder(), "%d", "%s", 17)
        pf.emit_copy(Recorder(), "%dst", "%src", None, "L2::128B")
        self.assertIn("shared.global.L2::128B", trace[-1])
        pf.emit_mma(Recorder(), "m16n8k16.row.col.f16.f16.f16.f16", ["%d"]*2, ["%a"]*4, ["%b"]*2, ["%c"]*2)
        self.assertIn(pf.MMA_OPS["f16_promote"], trace[-1])
        for k in (1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128, 129):
            text = pf.emit_gemm(pf.Gemm(33, 35, k, replace(TILE, stages=3))).ptx[0]
            self.assertIn("st.shared.u8" if k % 8 else "cp.async.cg.shared.global.L2::128B", text)
            self.assertIn("cp.async.wait_group 1;", text)
            self.assertIn("cp.async.wait_group 0;", text)

    def test_raster(self):
        for mt, nt, group in itertools.product(range(1, 20), (1, 3, 17), (1, 2, 4, 8, 16)):
            tiles = [pf.raster(i, mt, nt, group) for i in range(mt*nt)]
            self.assertEqual(sorted(tiles), list(itertools.product(range(mt), range(nt))))

    def test_launch_contract(self):
        s = pf.Gemm(65537, 32768, 32, TILE, out="f32")
        b = pf.emit_gemm(s)
        self.assertGreater(b.buffers[0].slice_bytes, 2**32)
        self.assertEqual(b.launches[0].grid, (2049*1024, 1, 1))
        self.assertEqual(b.launches[0].smem, 8192)
        self.assertEqual(scalar_value(b.launches[0].args[-1]), 4*s.n)
        self.assertIn("mad.lo.u64", b.ptx[0])
        contract = Contract("oracle", "policy", 1, b.buffers)
        dup = replace(b, ptx=b.ptx*3, launches=tuple(replace(b.launches[0], image=i) for i in range(3)),
                      reg_limits=(192,)*3)
        plan = pf.make_plan(dup, (b"x", b"y", b"x"), contract)
        self.assertEqual(plan.images, tuple(hashlib.sha256(x).hexdigest() for x in (b"x", b"y")))
        self.assertEqual([x.image for x in plan.launches], [0, 1, 0])
        self.assertRaises(ValueError, pf.make_plan, b, (b"x",), replace(contract, steps=2))
        stronger = replace(contract, buffers=tuple(replace(buf, alignment=256) for buf in b.buffers))
        self.assertEqual(pf.make_plan(b, (b"x",), stronger).launches, b.launches)
        weaker = replace(contract, buffers=tuple(replace(buf, alignment=8) for buf in b.buffers))
        self.assertRaises(ValueError, pf.make_plan, b, (b"x",), weaker)
        self.assertRaises(ValueError, replace, b, scratch=(("bad", 2**32),))
        self.assertRaises(ValueError, replace, TILE, stages=4)
        self.assertRaises(ValueError, replace, TILE, bm=24)
        self.assertRaises(ValueError, replace, s, k=-1)
        self.assertRaises(ValueError, replace, s, acc="s32")
        self.assertRaises(ValueError, pf.Quant, tensor_scale=math.nan)
        self.assertRaises(ValueError, pf.emit_gemm, replace(s, tile=replace(TILE, bk=2048)))
        for target in pf.CAPABILITIES:
            self.assertEqual(pf.select_backend(target), "warp")
            self.assertIn(".target " + target, pf.emit_gemm(s, target=target).ptx[0])
        self.assertEqual(pf.select_backend("sm_90a", enabled={"wgmma"}), "wgmma")
        self.assertEqual(pf.select_backend("sm_100a", enabled={"wgmma"}), "warp")
        self.assertEqual(pf.select_backend("sm_100a", enabled={"tcgen05": False}), "warp")
        self.assertEqual(pf.select_backend("sm_100a", enabled={"tcgen05": True}), "tcgen05")
        self.assertEqual(pf.select_backend("sm_120a", policy="a4b4_f32", enabled={"mxf4nvf4"}), "mxf4nvf4")
        self.assertRaises(ValueError, pf.select_backend, "sm_86", device_limits={"threads": 31})
        self.assertRaises(ValueError, pf.select_backend, "sm_86", enabled={"tcgen05": 0})
        self.assertRaises(ValueError, pf.select_backend, "sm_86", "gemm", "fp8_f32")
        self.assertRaises(ValueError, pf.select_backend, "sm_0")

    def test_promotion(self):
        s = pf.Gemm(17, 9, 145, TILE, acc="f16_promote", k_promote=4, bounds=(2, 3))
        for vals in ([1.]*145, [-1., 1.]*72+[1.], [0.]*145):
            acc = 0
            for i in range(0, len(vals), 64):
                acc = f32(acc + struct.unpack("<e", struct.pack("<e", sum(vals[i:i+64])))[0])
            self.assertEqual(acc, sum(vals))
        self.assertRaises(ValueError, replace, s, bounds=(300, 300))
        self.assertRaises(ValueError, replace, s, bounds=None)
        self.assertRaises(ValueError, replace, s, k_promote=0)
        code = pf.emit_gemm(s).ptx[0]
        self.assertIn("f16.f16.f16.f16", code)
        self.assertIn("cvt.f32.f16", code)
        q = pf.Quant("nvfp4_e2m1", w_group=16, weight_layout="lane16")
        code = pf.emit_gemm(replace(s, bounds=None, quant=q)).ptx[0]
        for op in ("fma.rn.f16x2", "0x3E3C3800", "0x46444240", "0x80808080", "trap;", "0f43800000"):
            self.assertIn(op, code)
        self.assertLess(64 * 64 * 6 * 1.75, 65504)

    def test_int_scales(self):
        for g in (0, 32, 128):
            b = pf.emit_dynamic_quant_s8(3, 145, group=g)
            self.assertEqual(b.buffers[1].shape, (3, 160))
            self.assertIn("cvt.rni.s32.f32", b.ptx[0])
            self.assertIn("div.rn.f32", b.ptx[0])
        def quantize(row):
            scale = max(map(abs, row))/127 or 1
            return scale, [round(x/scale) for x in row]
        self.assertEqual(quantize([0, 0]), (1, [0, 0]))
        self.assertEqual(quantize([127, .5, 1.5, -2.5]), (1, [127, 0, 2, -2]))
        q = pf.Quant("s4", 32, 128, "lane32", affine=True)
        code = pf.emit_gemm(pf.Gemm(37, 17, 145, TILE, acc="s32", quant=q)).ptx[0]
        self.assertIn("m16n8k32.row.col.s32.s8.s8.s32", code)
        self.assertIn("131040", code)
        self.assertLess(131040 * 128**2, 2**31)
        self.assertGreaterEqual(131072 * 128**2, 2**31)
        q = pf.Quant("nvfp4_e2m1", 32, 16, "lane32")
        code = pf.emit_gemm(pf.Gemm(3, 8, 17, pf.Tile(16, 8, 32, 1, 1, 2),
                                    dtype="i8", acc="s32", quant=q)).ptx[0]
        self.assertEqual(code.count("mma.sync.aligned.m16n8k32"), 2)
        self.assertNotEqual(16*1 + 16*7, 32*7)

    def test_pack(self):
        for weight, layout, biased in itertools.product(("s8", "s4"), ("row", "lane16", "lane32"), (False, True)):
            q = pf.Quant(weight, weight_layout=layout, biased=biased)
            acc = "s32" if layout == "lane32" else "f32"
            vals = tuple((i % (1 << q.bits)) - (1 << (q.bits-1)) for i in range(9*37))
            packed = pf.pack_linear(vals, 9, 37, q, acc=acc)
            self.assertEqual(pf.unpack_linear(packed, 9, 37, q, acc=acc), vals)
            if layout != "row":
                for lane in range(32):
                    word = int.from_bytes(packed[4*lane:4*lane+4], "little")
                    row, t = divmod(lane, 4)
                    def code(k):
                        return (vals[row*37+k] + (2**(q.bits-1) if biased else 0)) % (1 << q.bits)
                    if layout == "lane16":
                        if q.bits == 8:
                            expected = sum(code(2*t+i) << (8*j) for j, i in enumerate((0, 1, 8, 9)))
                        else:
                            expected = sum(code(2*t+8*p+u) << (4*p+16*u) for p in range(4) for u in range(2))
                    else:
                        expected = sum(code(4*t+i+16*p) << (8*i+4*p) for i in range(4) for p in range(8//q.bits))
                    self.assertEqual(word, expected)
        for u in range(256):
            self.assertEqual(half(0x4800 | u) + half(0xC880), (u-128)/128)
            self.assertEqual(half(0x6400 | u) - half(0x6480), u-128)
        for u in range(16):
            self.assertEqual(half(0x5800 | u) + half(0xD808), (u-8)/8)
            self.assertEqual(half(0x6400 | u) - half(0x6408), u-8)
        for code in range(127):
            scale = pf.decode_e4m3fn(code)
            self.assertEqual(half(code << 7), scale/256)
            self.assertEqual(pf.encode_e4m3fn(scale), code)
        self.assertEqual([pf.decode_e4m3fn(i) for i in (1, 56, 126)], [2**-9, 1, 448])
        for code in (127, 128, 255, -1):
            self.assertRaises(ValueError, pf.decode_e4m3fn, code)
        self.assertEqual(pf.encode_e2m1(-0.), 8)
        self.assertEqual(pf.encode_e2m1(-0., canonical_zero=True), 0)
        self.assertEqual(pf.pack_e2m1(pf.unpack_e2m1(bytes(range(256)))), bytes(range(256)))
        self.assertRaises(ValueError, pf.pack_linear, [-9], 1, 1, pf.Quant("s4"), acc="f32")

    def test_quant_instructions(self):
        for i in range(256):
            x = (i * 0x01010101) ^ 0x12488421
            e = BitOps()
            words = pf.emit_e2m1_to_f16_lut(e, x)
            self.assertEqual(len(e.trace), 7)
            vals = [pf.decode_e2m1((x >> (4*j)) & 15) for j in range(4)]
            self.assertEqual(struct.pack("<II", *words), struct.pack("<eeee", *vals))
            for canonical in (False, True):
                if canonical and any((x >> (4*j) & 15) == 8 for j in range(4)):
                    continue
                ints = pf.emit_e2m1_to_s8_doubled(e, x, canonical_zero=canonical)
                self.assertEqual(ints.to_bytes(4, "little"), bytes(int(v*2) & 255 for v in vals))
            for fn, div in ((pf.emit_w8_to_f16_exact, 1), (pf.emit_w8_to_f16_div128, 128)):
                result = fn(e, x, biased=True)
                self.assertEqual(struct.pack("<II", *result),
                                 struct.pack("<eeee", *((b-128)/div for b in x.to_bytes(4, "little"))))
            for fn, div in ((pf.emit_w4_to_f16_exact, 1), (pf.emit_w4_to_f16_div8, 8)):
                result = fn(e, x, biased=True)
                expected = [((x >> j & 15)-8)/div for j in (0, 16, 4, 20)]
                self.assertEqual(struct.pack("<II", *result), struct.pack("<eeee", *expected))
        pairs = pf.emit_e4m3_to_f16x2_div256(BitOps(), 0x017e3800, 0x0001387e, high=True)
        self.assertEqual(struct.unpack("<eeee", struct.pack("<II", *pairs)), (1.75, 2**-17, 2**-17, 0))

    def test_packed_fragment_decode(self):
        rng = random.Random(719)
        for weight, byte, packed in itertools.product(("s8", "s4", "nvfp4_e2m1"), (True, False), (True, False)):
            layout = ("lane32" if byte else "lane16") if packed else "row"
            acc = "s32" if byte else "f32"
            nv = weight == "nvfp4_e2m1"
            q = pf.Quant(weight, 0, 16 if nv else 0, layout)
            spec = pf.Gemm(16, 8, 64, pf.Tile(16, 8, 64, 1, 1, 2), acc=acc, quant=q)
            x = [rng.randrange(1 << q.bits) - (0 if nv else 1 << (q.bits - 1)) for _ in range(512)]
            buf = pf.pack_linear(x, 8, 64, q, acc=acc)
            if not packed:
                shared = bytearray(len(buf))
                p = q.bits // 2
                for i in range(8*p):
                    dst = pf.offset(i//p, i%p, p)
                    shared[dst:dst+16] = buf[i*16:i*16+16]
                buf = shared
            u = 4 if byte else 2
            for lane, k in itertools.product(range(32), range(0, 64, 8*u)):
                words = _compressed_b(SharedOps(buf, lane), spec, 0, lane//4, k, bool(k % 32))
                expected = [x[(lane//4)*64+k+u*(lane%4)+i+4*u*j] for j in range(2) for i in range(u)]
                if nv:
                    expected = [pf.decode_e2m1(v) for v in expected]
                    if byte:
                        expected = [int(2*v) for v in expected]
                self.assertEqual(struct.pack("<II", *words), struct.pack("<8b" if byte else "<4e", *expected),
                                 (weight, layout, lane, k))

    def test_split(self):
        def ordered(parts):
            total = 0.
            for x in parts:
                total = f32(total + f32(x))
            return total
        self.assertEqual(ordered([1e20, -1e20, 1]), 1)
        self.assertEqual(ordered([1e20, 1, -1e20]), 0)
        s = pf.Gemm(7, 15, 129, TILE, epilogue="silu_mul", split_k=3)
        self.assertEqual(pf.split_ranges(s), ((0, 32), (32, 96), (96, 129)))
        b = pf.emit_gemm(s)
        self.assertEqual(dict(b.scratch)["partials"], 3*2*7*15*4)
        self.assertEqual(len(b.launches), 2)
        producer, merge = b.ptx[0].split(".visible .entry pf_split_reduce")
        self.assertNotIn("ex2.approx", producer)
        self.assertIn("add.rn.f32", merge)
        self.assertIn("ex2.approx", merge)
        self.assertNotRegex(b.ptx[0], r"(red|atom)\.global")
        self.assertRaises(ValueError, replace, s, split_k=6)
        s = replace(s, epilogue="bias_residual", n=16)
        b = pf.emit_gemm(s)
        self.assertNotIn("residual", str(b.launches[0].args))
        self.assertIn("residual", str(b.launches[1].args))
        self.assertIn("ld.global.v4.f32", b.ptx[0])

    def test_moe_stable(self):
        rng = random.Random(41)
        for length, bm in itertools.product((255, 256, 257, 514), (16, 32, 64)):
            for ids in ([3]*length, [rng.choice([1, 1, 4, 17, 128]) for _ in range(length)]):
                order, inverse, tiles = pf.route_table(ids, 129, bm)
                self.assertEqual(order, sorted(range(length), key=lambda i: (ids[i], i)))
                self.assertEqual([inverse[r] for r in order], list(range(length)))
                covered = []
                rng.shuffle(tiles)
                for e, first, count, local in tiles:
                    self.assertEqual(local % bm, 0)
                    self.assertTrue(0 < count <= bm)
                    for r in order[first:first+count]:
                        self.assertEqual(ids[r], e)
                        covered.append(r)
                self.assertEqual(sorted(covered), list(range(length)))
                self.assertLessEqual(len(tiles), (length + bm - 1)//bm + 128)
        self.assertRaises(ValueError, pf.route_table, [1, -1], 2, 16)
        a = pf.Gemm(514, 32, 64, TILE, quant=pf.Quant("nvfp4_e2m1", w_group=16))
        b = pf.Gemm(514, 64, 32, replace(TILE, bm=64))
        bundle = pf.emit_moe(pf.Moe(257, 64, 32, 17, 2, a, b, shared_inter=64, shared_mode="serial"))
        code = bundle.ptx[0]
        for insn in ("match.any.sync.b32", "shfl.sync.up.b32", "popc.b32", "pf_moe_gate_up",
                     "pf_moe_down", "pf_moe_combine", "pf_moe_make_tiles64", "pf_moe_make_tiles32"):
            self.assertIn(insn, code)
        self.assertNotRegex(code, r"(red|atom)\.global\.add")
        self.assertEqual(bundle.launches[-1].entry, "pf_moe_combine")
        self.assertEqual(dict(bundle.scratch)["partial"], 514*64*4)

    def test_fa_online(self):
        rng = random.Random(27)
        for length, width in itertools.product((1, 31, 32, 63, 64, 65, 2048, 2049), (32, 64)):
            scores = [rng.uniform(-20, 20) for _ in range(length)]
            values = [rng.uniform(-1, 1) for _ in scores]
            scores[-1] = 1e5
            for stop in (0, length-1, length):
                m, l, acc = -math.inf, 0., 0.
                for start in range(0, length, width):
                    block = [scores[i] if i < stop else -math.inf for i in range(start, min(length, start+width))]
                    new = max(m, max(block))
                    anchor = new if math.isfinite(new) else 0.
                    alpha = math.exp(m - anchor)
                    p = [math.exp(x-anchor) for x in block]
                    acc = acc*alpha + sum(x*y for x, y in zip(p, values[start:start+width]))
                    l, m = l*alpha + sum(p), new
                if stop == 0:
                    self.assertEqual((m, l, acc), (-math.inf, 0., 0.))
                else:
                    mx = max(scores[:stop])
                    p = [math.exp(x-mx) for x in scores[:stop]]
                    self.assertAlmostEqual(acc/l, sum(x*y for x, y in zip(p, values))/sum(p), places=11)
                    self.assertAlmostEqual(m+math.log(l), mx+math.log(sum(p)), places=11)
        for d, hq, hk in ((64, 1, 1), (128, 8, 2), (256, 8, 1)):
            s = pf.Attention(2, 65, 71, hq, hk, d, ragged=True, return_lse=True, pack_gqa=d == 256)
            b = pf.emit_attention(s)
            self.assertEqual(b.launches[0].smem, 98304 if d == 256 else 32768)
            self.assertIn("x4.trans.shared.b16", b.ptx[0])
            self.assertIn("0fFF800000", b.ptx[0])
            self.assertIn("ex2.approx.ftz.f32", b.ptx[0])
            self.assertIn("lg2.approx.f32", b.ptx[0])
        sparse = pf.emit_attention(replace(s, sparse=True, nnz_capacity=128))
        self.assertEqual(sparse.launches[0].grid, (9, 1, 2))
        self.assertIn("arg_row_ptr", sparse.ptx[0])
        pf.validate_csr([0, 0, 2], [0, 2], 2, 3)
        for cols in ([0, 0], [2, 0], [1, 3], [0]):
            self.assertRaises(ValueError, pf.validate_csr, [0, 2], cols, 1, 3)

    def test_gdn_wy(self):
        rng = random.Random(8292)
        def dot(x, y):
            return sum(a*b for a, b in zip(x, y))

        def vec():
            return [rng.uniform(-.25, .25) for _ in range(5)]

        for chunk in (32, 64):
            for length in (1, chunk-1, chunk, chunk+1, 2*chunk+9):
                init = vec()
                data = [(vec(), vec(), rng.uniform(-1, 1), -120. if i % 17 == 0 else -rng.random(),
                         (0., 1., rng.random())[i % 3]) for i in range(length)]
                serial, state = [], init
                for q, k, v, a, beta in data:
                    decayed = [math.exp(a)*x for x in state]
                    err = beta*(v-dot(k, decayed))
                    state = [x+y*err for x, y in zip(decayed, k)]
                    serial.append(dot(q, state))
                solved, carry = [], init
                for start in range(0, length, chunk):
                    rows = data[start:start+chunk]
                    g = list(itertools.accumulate(r[3] for r in rows))
                    w, u, err = [], [], []
                    for i, (q, k, v, _, beta) in enumerate(rows):
                        lower = [beta*math.exp(g[i]-g[j])*dot(k, rows[j][1]) for j in range(i)]
                        w.append([beta*math.exp(g[i])*x - sum(l*r[t] for l, r in zip(lower, w))
                                  for t, x in enumerate(k)])
                        u.append(beta*v-dot(lower, u))
                        err.append(u[-1]-dot(w[-1], carry))
                        a = [math.exp(g[i]-g[j])*dot(q, rows[j][1]) for j in range(i+1)]
                        solved.append(math.exp(g[i])*dot(q, carry)+dot(a, err))
                    carry = [math.exp(g[-1])*x + sum(math.exp(g[-1]-g[j])*rows[j][1][t]*v
                                                     for j, v in enumerate(err)) for t, x in enumerate(carry)]
                self.assertLess(max(abs(x-y) for x, y in zip(solved+carry, serial+state)), 1e-10)
        for mode in ("fp32", "tc", "tc_split"):
            s = pf.Gdn(2, 65, 1, 2, 4, 33, 19, 32 if mode == "tc" else 64, math_mode=mode,
                       conv_width=4, gate_mode="raw", post_gate=True)
            b = pf.emit_gdn(s)
            # Evaluate the emitted reverse-scan source and destination indices on a ramp.
            gates = b.ptx[0].split(".visible .entry pf_gdn_gates")[1].split(".visible .entry")[0]
            source = int(re.search(r"sub.s32 %\w+, (\d+), %\w+;", gates)[1])
            dest = int(re.search(r"sub.u32 %\w+, (\d+), %\w+;", gates)[1])
            raw = [-i/128 for i in range(s.chunk)]
            total = 0.
            for tid in range(s.chunk):
                if 0 <= source - tid < s.chunk:
                    total += raw[source - tid]
                self.assertEqual(total, sum(raw[dest - tid + 1:]))
            self.assertEqual(b.launches[-2].grid, (8, 3, 1))
            self.assertEqual(b.launches[-2].entry, "pf_gdn_carry")
            self.assertEqual(b.launches[-1].entry, "pf_gdn_post_gate")
            solve, carry = b.ptx[0].split(".visible .entry pf_gdn_solve")[1].split(".visible .entry pf_gdn_carry")
            self.assertNotIn("mma.sync", solve)
            self.assertEqual(carry.count("mma.sync"), (3 + math.ceil(s.dk / s.chunk)) * {"fp32": 0, "tc": 1, "tc_split": 4}[mode])
            self.assertNotIn("atom.", b.ptx[0])

    def test_quant_store_loop_covers_k_padding(self):
        for k in (33, 63, 127, 129, 145, 257):
            code = pf.emit_dynamic_quant_s8(1, k, dtype="f16", group=0).ptx[0]
            bounds = re.findall(r"setp.lt.u32 %\w+, %\w+, (\d+);\s+@%\w+ bra pass_", code)
            self.assertEqual(list(map(int, bounds)), [k, math.ceil(k / 32) * 32])

    def test_sass_reuse_keeps_register_positions_and_rejects_hazards(self):
        data = bytearray(96)
        data[:6], data[48] = b"\x7fELF\x02\x01", 86
        sec = ".text.pf_test"
        for prefix, a, b, expected in (("", "R12", "R16", 3), ("", "RZ", "R16", 0), ("", "R12", "UR4", 0),
                                       ("@!P0 ", "R12", "R16", 0), ("", "R5", "R16", 0), ("", "R12", "R8", 0)):
            text = (f".section {sec},x\n/*0000*/ {prefix}HMMA.16816 R8, {a}, {b}, RZ; /* 0x0 */\n"
                    f"/*0010*/ HMMA.16816 R20, {a}, {b}, RZ; /* 0x0 */\n")
            with mock.patch.object(sass.subprocess, "run", return_value=mock.Mock(stdout=text)):
                kernels = sass.disassemble_cubin_kernels(Path("fixture"))
            self.assertEqual(len(kernels[sec][0]["regs"]), 4)
            patched, count = sass.patch_cubin_hmma_schedule(data, {sec: (64, 32)}, kernels, "hmma_reuse_rb")
            self.assertEqual(count, int(bool(expected)))
            self.assertEqual(sass.decode_ampere_ctrl(int.from_bytes(patched[72:80], "little"))["reuse"], expected)

    def test_sass_imma_and_arch0(self):
        data = bytearray(96)
        data[:6] = b"\x7fELF\x02\x01"
        sec = ".text.pf_moe_down"
        sections = {sec: (64, 32)}
        inst = {"fam": "IMMA", "idx": 0, "regs": [8, 12, 16], "ctrl": sass.decode_ampere_ctrl(0)}
        kernels = {sec: [inst, dict(inst, idx=1, regs=[20, 12, 16])]}
        self.assertFalse(sass.detect_cubin_arch(data)["ctrl_word_patchable"])
        self.assertRaises(ValueError, sass.patch_cubin_hmma_schedule, data, sections, kernels,
                          "hmma_noyield", force_unverified_arch=True)
        data[48] = 86
        patched, count = sass.patch_cubin_hmma_schedule(data, sections, kernels, "hmma_noyield")
        self.assertEqual(count, 2)
        self.assertNotEqual(patched, data)
        kernels[sec].extend({"fam": fam} for fam in ("HGMMA", "UTCHMMA", "UTCQMMA"))
        summary = sass.summarize_hmma_sass(kernels)[sec]
        self.assertEqual([summary[k] for k in ("hmma", "imma", "hgmma", "utchmma", "utcqmma")], [0, 2, 1, 1, 1])

    def test_stdlib_only(self):
        script = """
import sys
from anything_assembly.primitives import prefill
if not prefill.verify_prefill_primitives()['ok'] or {'numpy', 'torch'} & sys.modules.keys():
    sys.exit(1)
"""
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        subprocess.run([sys.executable, "-BS", "-c", script], check=True, env=env)


if __name__ == "__main__":
    unittest.main()
