"""Tests for the lossless hierarchical W8_G128 LM-head split and the step roofline analyzer."""

from __future__ import annotations

import ast
import math
import random
import struct
import sys
import unittest
from fractions import Fraction
from pathlib import Path

from anything_assembly import roofline
from anything_assembly.primitives import lm_head_hier as lh
from anything_assembly.roofline import analyze_step_roofline, format_roofline_table, verify_roofline

SRC = Path(__file__).resolve().parent.parent / "src" / "anything_assembly"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _exact_logit(u_row, s_row, h_row) -> Fraction:
    return sum(Fraction(h) * (u - 128) * Fraction(s_row[k // 128]) for k, (u, h) in enumerate(zip(u_row, h_row)))


def _brute_argmax(rows_u, rows_s, h) -> tuple[int, Fraction]:
    z = [_exact_logit(u, s, h) for u, s in zip(rows_u, rows_s)]
    best = max(range(len(z)), key=lambda n: (z[n], -n))
    return best, z[best]


class TestStdlibOnly(unittest.TestCase):
    def test_module_level_imports_are_stdlib(self) -> None:
        allowed = set(sys.stdlib_module_names) | {"__future__"}
        for path in (SRC / "primitives" / "lm_head_hier.py", SRC / "roofline.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    roots = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    roots = [(node.module or "").split(".")[0]]
                else:
                    continue
                for root in roots:
                    self.assertIn(root, allowed, f"{path.name} imports non-stdlib {root!r} at module level")


class TestOutwardF32(unittest.TestCase):
    def test_exact_values_unchanged(self) -> None:
        for x in (0.0, 1.0, -1.0, 0.5, 95.5, -96.5, 3.0517578125e-05, lh.FLT_MAX, -lh.FLT_MAX):
            self.assertEqual(lh.outward_f32(x), x)
        self.assertEqual(lh.outward_f32_hex(1.0), "0f3F800000")
        self.assertEqual(lh.outward_f32_hex(-2.0), "0fC0000000")

    def test_rounds_up_when_round_to_nearest_would_go_down(self) -> None:
        # RN_f32(1.002) and RN_f32(1e-4) are both below the FP64 value: naive packing under-bounds.
        for x, want in ((1.002, "0f3F80418A"), (1e-4, "0f38D1B718")):
            self.assertLess(_f32(x), x)
            self.assertEqual(lh.outward_f32_hex(x), want)
            self.assertGreaterEqual(lh.outward_f32(x), x)
        # Just above 1.0 in FP64 -> next FP32 after 1.0.
        self.assertEqual(lh.outward_f32_hex(math.nextafter(1.0, math.inf)), "0f3F800001")
        # Just above -1.0 rounds toward +inf, i.e. smaller magnitude.
        self.assertEqual(lh.outward_f32(math.nextafter(-1.0, math.inf)), _f32(-1.0 + 2.0**-24))

    def test_is_tight_ceiling_randomized(self) -> None:
        rng = random.Random(7)
        for _ in range(3000):
            x = rng.choice((1.0, -1.0)) * math.ldexp(rng.random(), rng.randint(-140, 120))
            c = lh.outward_f32(x)
            self.assertGreaterEqual(c, x)
            self.assertEqual(_f32(c), c)
            b = _bits(c)
            if c > 0:
                prev = struct.unpack("<f", struct.pack("<I", b - 1))[0]
            elif c < 0:
                prev = struct.unpack("<f", struct.pack("<I", b + 1))[0]
            else:
                prev = -struct.unpack("<f", struct.pack("<I", 1))[0]
            self.assertLess(prev, x, f"{x!r}: {c!r} is not the smallest FP32 >= x")

    def test_edges(self) -> None:
        self.assertEqual(lh.outward_f32(1e39), math.inf)
        self.assertEqual(lh.outward_f32(-1e39), -lh.FLT_MAX)
        self.assertEqual(lh.outward_f32(math.inf), math.inf)
        self.assertEqual(lh.outward_f32(1e-50), struct.unpack("<f", struct.pack("<I", 1))[0])
        self.assertEqual(lh.outward_f32_hex(math.inf), "0f7F800000")
        with self.assertRaises(ValueError):
            lh.outward_f32(math.nan)

    def test_ptx_constants(self) -> None:
        c = lh.ptx_bound_constants()
        self.assertGreaterEqual(c["factor"], 1.002)
        self.assertGreaterEqual(c["margin"], 1e-4)
        self.assertIn(f"fma.rp.f32 %f_ub, %f_t, {c['factor_hex']}, %f_approx;", c["ptx"])
        self.assertIn(f"add.rp.f32 %f_ub, %f_ub, {c['margin_hex']};", c["ptx"])
        self.assertEqual(c["hi2_centers_q"], [-96.5, -32.5, 31.5, 95.5])
        self.assertEqual(c["hi2_centers_q_hex"], [lh.outward_f32_hex(v) for v in (-96.5, -32.5, 31.5, 95.5)])
        with self.assertRaises(ValueError):
            lh.ptx_bound_constants(eps_factor=0.999)
        with self.assertRaises(ValueError):
            lh.ptx_bound_constants(eps_abs=-1e-6)


class TestSplits(unittest.TestCase):
    def test_2_2_4_reconstructs_every_u(self) -> None:
        u = list(range(256))
        hi2, mid2, lo4, r6, r4 = lh.split_w8_row_2_2_4(u, [1.0, 1.0])
        for x, a, b, c in zip(u, hi2, mid2, lo4):
            self.assertEqual((a << 6) + (b << 4) + c, x)
            self.assertEqual((a << 2) | b, x >> 4)
            self.assertTrue(0 <= a <= 3 and 0 <= b <= 3 and 0 <= c <= 15)
        self.assertGreater(r6, 0.0)
        self.assertGreater(r4, 0.0)

    def test_3_5_reconstructs_every_u(self) -> None:
        u = list(range(256))
        hi3, lo5, r5 = lh.split_w8_row_3_5(u, [0.5, 0.25])
        for x, a, b in zip(u, hi3, lo5):
            self.assertEqual((a << 5) + b, x)
        self.assertGreater(r5, 0.0)

    def test_residual_norms_are_tight_upper_bounds(self) -> None:
        rng = random.Random(11)
        for trial in range(40):
            k = rng.choice((128, 256, 384))
            u = [rng.randint(1, 255) for _ in range(k)]
            s = [rng.uniform(1e-4, 0.05) for _ in range(k // 128)]
            if trial % 2:
                s = [_f32(x) for x in s]
            _, _, lo4, r6, r4 = lh.split_w8_row_2_2_4(u, s)
            _, lo5, r5 = lh.split_w8_row_3_5(u, s)
            hi2 = [(x >> 6) & 3 for x in u]
            exact6 = sum((Fraction(x) - (a * 64 + Fraction(63, 2))) ** 2 * Fraction(s[i // 128]) ** 2 for i, (x, a) in enumerate(zip(u, hi2)))
            exact4 = sum((c - Fraction(15, 2)) ** 2 * Fraction(s[i // 128]) ** 2 for i, c in enumerate(lo4))
            exact5 = sum((c - Fraction(31, 2)) ** 2 * Fraction(s[i // 128]) ** 2 for i, c in enumerate(lo5))
            for r, ex in ((r6, exact6), (r4, exact4), (r5, exact5)):
                self.assertGreaterEqual(Fraction(r) ** 2, ex)
                self.assertLessEqual(r, math.sqrt(float(ex)) * (1 + 1e-14))

    def test_known_residual_norm(self) -> None:
        # u & 63 in {31, 32} -> |r6| = 0.5; lo4 in {7, 8} -> |lo4 - 7.5| = 0.5. 128 elems, s = 2: sqrt(128) * 1.
        u = [31, 32, 223, 224] * 32
        _, _, _, r6, r4 = lh.split_w8_row_2_2_4(u, [2.0])
        self.assertAlmostEqual(r6, math.sqrt(128.0), places=12)
        self.assertGreaterEqual(r6, math.sqrt(128.0))
        u8 = [7, 8, 135, 136] * 32
        _, _, _, _, r4b = lh.split_w8_row_2_2_4(u8, [2.0])
        self.assertAlmostEqual(r4b, math.sqrt(128.0), places=12)

    def test_partial_last_group_and_zero_scales(self) -> None:
        hi2, mid2, lo4, r6, r4 = lh.split_w8_row_2_2_4([1] * 130, [0.0, 0.0])
        self.assertEqual(len(hi2), 130)
        self.assertEqual((r6, r4), (0.0, 0.0))

    def test_validation(self) -> None:
        for u, s in (([256], [1.0]), ([-1], [1.0]), ([], []), ([1] * 128, []), ([1] * 129, [1.0]), ([1], [math.nan])):
            with self.assertRaises(ValueError, msg=f"{u[:2]} {s}"):
                lh.split_w8_row_2_2_4(u, s)
        with self.assertRaises(ValueError):
            lh.split_w8_row_3_5([300], [1.0])
        with self.assertRaises(TypeError):
            lh.split_w8_row_2_2_4([1.5], [1.0])


class TestExactDot(unittest.TestCase):
    def test_correctly_rounded(self) -> None:
        rng = random.Random(3)
        for _ in range(30):
            k = rng.choice((128, 256))
            u = [rng.randint(1, 255) for _ in range(k)]
            s = [rng.uniform(-0.1, 0.1) for _ in range(k // 128)]
            h = [rng.gauss(0.0, 3.0) for _ in range(k)]
            self.assertEqual(lh.exact_dot_w8_row(u, s, h), float(_exact_logit(u, s, h)))

    def test_cancellation_is_exact(self) -> None:
        # 1e16 * 1 + 1 * 1 - 1e16 * 1 = 1 exactly; naive FP64 summation gives 0.
        u = [129, 129, 127] + [128] * 125
        h = [1e16, 1.0, 1e16] + [0.0] * 125
        self.assertEqual(lh.exact_dot_w8_row(u, [1.0], h), 1.0)

    def test_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            lh.exact_dot_w8_row([128] * 128, [1.0], [1.0] * 127)
        with self.assertRaises(ValueError):
            lh.exact_dot_w8_row([128] * 128, [1.0], [math.inf] + [0.0] * 127)


class TestHierArgmax(unittest.TestCase):
    def _random_head(self, rng: random.Random, n: int, k: int):
        h = [rng.gauss(0.0, 1.0) for _ in range(k)]
        rows_u = [[min(255, max(1, round(128 + rng.gauss(0, 30)))) for _ in range(k)] for _ in range(n)]
        rows_s = [[rng.uniform(1e-3, 2e-2) for _ in range(k // 128)] for _ in range(n)]
        j = rng.randrange(n)
        rows_u[j] = [200 if x >= 0 else 56 for x in h]
        return rows_u, rows_s, h, j

    def test_matches_brute_force_all_seed_modes(self) -> None:
        rng = random.Random(5)
        for trial in range(24):
            rows_u, rows_s, h, _ = self._random_head(rng, rng.randint(3, 16), rng.choice((128, 256)))
            ref, zref = _brute_argmax(rows_u, rows_s, h)
            for seed_tok in (None, ref, 0, len(rows_u) - 1):
                for eps in ((1.002, 1e-4), (1.0, 0.0)):
                    res = lh.hier_argmax_2_2_4(rows_u, rows_s, h, seed_tok=seed_tok, eps_factor=eps[0], eps_abs=eps[1])
                    self.assertEqual(res["argmax"], ref, f"trial {trial} seed {seed_tok} eps {eps}")
                    self.assertEqual(res["score"], float(zref))
                    self.assertIn(res["seed_tok"], res["stage2_ids"])
                    self.assertLessEqual(res["surv_stage2"], res["surv_stage1"])
                    self.assertLessEqual(res["surv_stage1"], len(rows_u))
                    self.assertEqual(res["seeded"], seed_tok is not None)

    def test_prunes_with_a_clear_winner(self) -> None:
        rng = random.Random(9)
        k, n = 256, 64
        h = [rng.gauss(0.0, 1.0) for _ in range(k)]
        rows_u = [[min(255, max(1, round(128 + rng.gauss(0, 10)))) for _ in range(k)] for _ in range(n)]
        rows_s = [[0.01, 0.01] for _ in range(n)]
        rows_u[17] = [250 if x >= 0 else 6 for x in h]
        res = lh.hier_argmax_2_2_4(rows_u, rows_s, h, seed_tok=17)
        self.assertEqual(res["argmax"], 17)
        self.assertEqual(res["surv_stage1"], 1)
        self.assertEqual(res["surv_stage2"], 1)
        self.assertLess(res["bytes_read_equiv"], res["bytes_dense_w8"] * 0.4)

    def test_ties_pick_smallest_index(self) -> None:
        rng = random.Random(13)
        rows_u, rows_s, h, j = self._random_head(rng, 6, 128)
        rows_u = [list(rows_u[j])] + rows_u + [list(rows_u[j])]
        rows_s = [list(rows_s[j])] + rows_s + [list(rows_s[j])]
        ref, _ = _brute_argmax(rows_u, rows_s, h)
        self.assertEqual(ref, 0)
        for seed_tok in (None, 0, j + 1, len(rows_u) - 1):
            self.assertEqual(lh.hier_argmax_2_2_4(rows_u, rows_s, h, seed_tok=seed_tok)["argmax"], 0)

    def test_zero_h_and_boundary_rows(self) -> None:
        k = 128
        rows_u = [[255] * k, [1] * k, [128] * k]
        rows_s = [[0.01]] * 3
        res = lh.hier_argmax_2_2_4(rows_u, rows_s, [0.0] * k)
        self.assertEqual((res["argmax"], res["score"], res["surv_stage1"]), (0, 0.0, 3))
        h = [1.0] * k
        res = lh.hier_argmax_2_2_4(rows_u, rows_s, h, seed_tok=1)
        self.assertEqual(res["argmax"], 0)
        self.assertEqual(res["score"], 127 * 0.01 * k)
        res = lh.hier_argmax_2_2_4(rows_u, rows_s, [-1.0] * k, seed_tok=0)
        self.assertEqual(res["argmax"], 1)

    def test_bytes_accounting(self) -> None:
        k, n = 256, 4
        rows_u = [[128] * k for _ in range(n)]
        rows_s = [[1.0, 1.0] for _ in range(n)]
        res = lh.hier_argmax_2_2_4(rows_u, rows_s, [0.0] * k, seed_tok=2)
        s1, s2 = res["surv_stage1"], res["surv_stage2"]
        plane2, plane4, sb = 64, 128, 4
        want = n * (plane2 + sb + 4) + s1 * (plane2 + sb + 4) + s2 * (plane4 + sb) + (2 * plane2 + plane4 + sb)
        self.assertEqual(res["bytes_read_equiv"], want)
        self.assertEqual(res["bytes_dense_w8"], n * (k + sb))
        # The full-size head: hi2 plane = 248,320 rows x 512 B.
        self.assertEqual(248_320 * ((2048 + 3) // 4), 127_139_840)

    def test_validation(self) -> None:
        rows_u, rows_s, h = [[128] * 128], [[1.0]], [1.0] * 128
        with self.assertRaises(ValueError):
            lh.hier_argmax_2_2_4(rows_u, rows_s, h, seed_tok=1)
        with self.assertRaises(ValueError):
            lh.hier_argmax_2_2_4(rows_u, rows_s, h, eps_factor=0.99)
        with self.assertRaises(ValueError):
            lh.hier_argmax_2_2_4(rows_u, rows_s, h, eps_abs=-1.0)
        with self.assertRaises(ValueError):
            lh.hier_argmax_2_2_4(rows_u, [], h)
        with self.assertRaises(ValueError):
            lh.hier_argmax_2_2_4(rows_u, rows_s, [1.0] * 64)


class TestVocabShortlist(unittest.TestCase):
    def test_order_alignment_and_forced(self) -> None:
        scores = [float(i % 97) for i in range(1000)]
        out = lh.build_vocab_shortlist(scores, k=100, force_include=[3, 3, 999], align=32)
        self.assertEqual(len(out), 128)
        self.assertEqual(len(set(out)), 128)
        self.assertIn(3, out)
        self.assertIn(999, out)
        keys = [(-scores[i], i) for i in out]
        self.assertEqual(keys, sorted(keys))
        free = [i for i in out if i not in (3, 999)]
        cutoff = min(scores[i] for i in free)
        self.assertTrue(all(scores[i] <= cutoff or i in out for i in range(1000)))

    def test_default_k_and_caps(self) -> None:
        rng = random.Random(1)
        scores = [rng.random() for _ in range(60000)]
        out = lh.build_vocab_shortlist(scores)
        self.assertEqual(len(out), 49152)
        self.assertEqual(out[0], max(range(60000), key=lambda i: scores[i]))
        self.assertEqual(len(lh.build_vocab_shortlist([1.0] * 10, k=64)), 10)
        self.assertEqual(len(lh.build_vocab_shortlist([1.0] * 100, k=1, force_include=list(range(40)), align=32)), 64)

    def test_nan_and_ties(self) -> None:
        out = lh.build_vocab_shortlist([math.nan, 5.0, 5.0, 1.0], k=3, align=1)
        self.assertEqual(out, [1, 2, 3])
        out = lh.build_vocab_shortlist([math.nan, 5.0, 5.0, 1.0], k=3, align=1, force_include=[0])
        self.assertEqual(out, [1, 2, 0])

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            lh.build_vocab_shortlist([], k=1)
        with self.assertRaises(ValueError):
            lh.build_vocab_shortlist([1.0], k=0)
        with self.assertRaises(ValueError):
            lh.build_vocab_shortlist([1.0], k=1, align=0)
        with self.assertRaises(ValueError):
            lh.build_vocab_shortlist([1.0, 2.0], k=1, force_include=[2])


class TestTheoremSelfCheck(unittest.TestCase):
    def test_verify_lm_head_hier_theorem(self) -> None:
        r = lh.verify_lm_head_hier_theorem()
        self.assertTrue(r["ok"], r["failures"])
        self.assertEqual(r["trials"], 500)
        self.assertEqual(r["exhaustive_u_values"], 256)
        self.assertEqual(r["argmax_mismatches"], 0)
        self.assertEqual(r["score_mismatches"], 0)
        self.assertEqual(r["seed_pruned"], 0)
        self.assertEqual(r["bound_violations"], {"hi2": 0, "hi4": 0, "hi3": 0})
        for key in ("seeded_trials", "unseeded_trials", "tie_trials", "boundary_trials",
                    "trials_with_u1_and_u255", "near_rival_trials", "zero_h_trials",
                    "mixed_sign_scale_trials", "tight_eps_trials"):
            self.assertGreater(r[key], 0, key)
        self.assertEqual(r["seeded_trials"] + r["unseeded_trials"], 500)
        self.assertGreater(r["bound_checks"], 3 * 500 * 4)


class TestRoofline(unittest.TestCase):
    def test_verify_roofline(self) -> None:
        r = verify_roofline()
        self.assertTrue(r["ok"], r["failures"])
        self.assertGreater(r["checks"], 20)

    def test_floors_and_totals(self) -> None:
        ops = [
            {"name": "lm_head_hi2", "measured_ms": 0.2, "weight_bytes": 127_139_840},
            {"name": "attn", "measured_ms": 0.05, "launches": 3, "state_bytes": 4_000_000, "act_bytes": 16_384},
            {"name": "moe_mma", "measured_ms": 0.3, "flops": 3e10, "precision": "f16", "weight_bytes": 10_000_000},
        ]
        rep = analyze_step_roofline(ops, dram_bw_gb_s=936.0, tensor_tf_f16=142.0, launch_overhead_us=2.0)
        o = rep["ops"]
        self.assertAlmostEqual(o[0]["dram_floor_ms"], 127_139_840 / 936e6, places=15)
        self.assertEqual(o[0]["bottleneck"], "dram")
        self.assertAlmostEqual(o[0]["dram_sol_pct"], 100 * (127_139_840 / 936e6) / 0.2, places=10)
        self.assertEqual(o[1]["dram_bytes"], 4_016_384)
        self.assertAlmostEqual(o[1]["launch_floor_ms"], 0.006, places=15)
        self.assertAlmostEqual(o[2]["compute_floor_ms"], 3e10 / 142e9, places=15)
        self.assertEqual(o[2]["bottleneck"], "compute")
        self.assertEqual(rep["total_launches"], 5)
        self.assertEqual(rep["total_dram_bytes"], 127_139_840 + 4_016_384 + 10_000_000)
        self.assertAlmostEqual(rep["total_gap_ms"], sum(r["gap_ms"] for r in o), places=12)
        self.assertAlmostEqual(rep["total_dram_floor_ms"], sum(r["dram_floor_ms"] for r in o), places=15)
        self.assertAlmostEqual(rep["overall_dram_sol_pct"], 100 * rep["total_dram_floor_ms"] / 0.55, places=10)
        gaps = [e["gap_ms"] for e in rep["ranked_by_gap"]]
        self.assertEqual(gaps, sorted(gaps, reverse=True))
        self.assertEqual(rep["warnings"], [])

    def test_missing_peak_and_below_floor_warn(self) -> None:
        rep = analyze_step_roofline(
            [{"name": "mma", "measured_ms": 0.1, "flops": 1e9}, {"name": "fast", "measured_ms": 0.001, "weight_bytes": 1e9}],
            dram_bw_gb_s=1000.0,
        )
        self.assertEqual(rep["ops"][0]["compute_floor_ms"], 0.0)
        self.assertEqual(len(rep["warnings"]), 2)
        self.assertLess(rep["ops"][1]["gap_ms"], 0)

    def test_empty_and_zero_measured(self) -> None:
        rep = analyze_step_roofline([], dram_bw_gb_s=1.0)
        self.assertEqual(rep["total_measured_ms"], 0)
        self.assertIsNone(rep["overall_dram_sol_pct"])
        rep = analyze_step_roofline([{"name": "z", "measured_ms": 0.0, "launches": 0}], dram_bw_gb_s=1.0)
        self.assertIsNone(rep["ops"][0]["dram_sol_pct"])
        self.assertIn("TOTAL 1 ops", format_roofline_table(rep))

    def test_table(self) -> None:
        ops = [{"name": f"op{i}", "measured_ms": 0.1 * (i + 1), "weight_bytes": 1_000_000} for i in range(6)]
        ops.append({"name": "x" * 40, "measured_ms": 0.01})
        rep = analyze_step_roofline(ops, dram_bw_gb_s=500.0)
        full = format_roofline_table(rep)
        self.assertEqual(len(full.splitlines()), 1 + 7 + 1)
        self.assertIn("x" * 27 + "~", full)
        top = format_roofline_table(rep, top_k=2).splitlines()
        self.assertIn("op5", top[1])
        self.assertIn("op4", top[2])
        self.assertIn("5 more ops", top[3])
        with self.assertRaises(ValueError):
            format_roofline_table(rep, top_k=-1)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            analyze_step_roofline([{"name": "a", "measured_ms": 1.0, "act_byte": 5}], dram_bw_gb_s=1.0)
        with self.assertRaises(ValueError):
            analyze_step_roofline([{"name": "a", "measured_ms": 1.0, "launches": True}], dram_bw_gb_s=1.0)
        with self.assertRaises(ValueError):
            analyze_step_roofline([{"name": "", "measured_ms": 1.0}], dram_bw_gb_s=1.0)
        with self.assertRaises(ValueError):
            analyze_step_roofline([], dram_bw_gb_s=-5.0)
        with self.assertRaises(ValueError):
            analyze_step_roofline([], dram_bw_gb_s=1.0, launch_overhead_us=-1.0)
        with self.assertRaises(TypeError):
            analyze_step_roofline(["op"], dram_bw_gb_s=1.0)
        self.assertTrue(callable(roofline.verify_roofline))


if __name__ == "__main__":
    unittest.main()
