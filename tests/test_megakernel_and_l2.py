"""GPU-free checks for cooperative PTX and Driver API access policy helpers."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

from anything_assembly.primitives import l2_pin as l2
from anything_assembly.primitives import megakernel as mk

MIB = 1 << 20


class MegakernelTests(unittest.TestCase):
    def setUp(self):
        self.lines = []
        self.grid = dict(
            sense_reg="%target", flag_ptr_reg="%rd", n_ctas_reg="%n", tid_reg="%tid0",
            tmp_u32=("%old", "%seen"), pred="%p", label="grid",
        )
        self.split = dict(cnt_ptr_reg="%count", tid_reg="%t", pred_last="%winner", label="split")
        self.loop = dict(
            tile_reg="%tile", total_tiles_reg="%total", ctaid_reg="%cta", nctaid_reg="%n",
            pred="%p", label="work", body_fn=lambda: self.lines.append("    add.u32 %x, %tile, 1;"),
        )

    def test_grid_single_arrival_and_late_acquire(self):
        mk.emit_grid_barrier_acq_rel(self.lines.append, **self.grid)
        ops = [s.strip() for s in self.lines]
        self.assertEqual(ops[0], "bar.sync 0;")
        self.assertEqual(ops[-1], "bar.sync 0;")
        self.assertEqual(sum("atom." in s for s in ops), 1)
        self.assertEqual(ops[1:5], [
            "setp.ne.u32 %p, %tid0, 0;", "@%p bra grid_done;",
            "add.u32 %target, %target, %n;", "atom.global.release.gpu.add.u32 %old, [%rd], 1;",
        ])
        self.assertEqual(ops[5:-1], [
            "grid_spin:", "ld.global.acquire.gpu.u32 %seen, [%rd];",
            "setp.lt.u32 %p, %seen, %target;", "@%p bra grid_spin;", "grid_done:",
        ])

    def test_splitk_winner_broadcast_then_reset(self):
        mk.emit_ordered_splitk_arrive(self.lines.append, sk_reg="%k", tmp_u32="%tmp", **self.split)
        self.lines.append("    @%winner st.global.u32 [%out], %sum;")
        mk.emit_ordered_splitk_reset(self.lines.append, **self.split)
        ops = [s.strip() for s in self.lines]
        self.assertEqual(ops[:8], [
            "bar.sync 0;", "setp.eq.u32 %winner, %t, 0;", "@!%winner bra split_vote;",
            "atom.global.acq_rel.gpu.add.u32 %tmp, [%count], 1;", "add.u32 %tmp, %tmp, 1;",
            "setp.eq.u32 %winner, %tmp, %k;", "split_vote:", "bar.red.or.pred %winner, 0, %winner;",
        ])
        self.assertEqual(ops[9:], [
            "@!%winner bra split_reset_done;", "bar.sync 0;", "setp.eq.u32 %winner, %t, 0;",
            "@%winner st.global.release.gpu.u32 [%count], 0;", "bar.sync 0;", "split_reset_done:",
        ])

    def test_static_stride_prechecks_empty_tiles_and_stops_on_wrap(self):
        mk.emit_persistent_tile_loop(self.lines.append, **self.loop)
        ops = [s.strip() for s in self.lines]
        self.assertEqual(ops, [
            "mov.u32 %tile, %cta;", "work_loop:", "setp.ge.u32 %p, %tile, %total;",
            "@%p bra work_done;", "add.u32 %x, %tile, 1;", "add.u32 %tile, %tile, %n;",
            "setp.lt.u32 %p, %tile, %n;", "@!%p bra work_loop;", "work_done:",
        ])

    def test_dynamic_ticket_survives_slow_warps(self):
        for addr in ("scratch", "%sm", "scratch+4", "0"):
            with self.subTest(addr=addr):
                self.lines.clear()
                mk.emit_persistent_tile_loop(
                    self.lines.append, dynamic=True, work_ctr_ptr_reg="%work",
                    smem_u32_addr=addr, **self.loop,
                )
                ops = [s.strip() for s in self.lines]
                self.assertEqual(ops[1:8], [
                    "mov.u32 %tile, %tid.x;", "setp.eq.u32 %p, %tile, 0;",
                    "@%p atom.global.relaxed.gpu.add.u32 %tile, [%work], 1;",
                    f"@%p st.shared.u32 [{addr}], %tile;", "bar.sync 0;",
                    f"ld.shared.u32 %tile, [{addr}];", "bar.sync 0;",
                ])
                self.assertEqual(ops[8:], [
                    "setp.ge.u32 %p, %tile, %total;", "@%p bra work_done;",
                    "add.u32 %x, %tile, 1;", "bra work_loop;", "work_done:",
                ])

    def test_invalid_operands_do_not_emit_partial_code(self):
        for bad in (dict(label="x:\nret;"), dict(pred=""), dict(tmp_u32=("%old",)),
                    dict(tmp_u32=("%old", "%old")), dict(sense_reg="%n")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mk.emit_grid_barrier_acq_rel(self.lines.append, **(self.grid | bad))
        with self.assertRaises(ValueError):
            mk.emit_ordered_splitk_arrive(self.lines.append, sk_reg="%k", tmp_u32="%k", **self.split)
        with self.assertRaises(ValueError):
            mk.emit_ordered_splitk_reset(self.lines.append, **(self.split | dict(label="")))
        for bad in (dict(body_fn=None), dict(dynamic=1), dict(dynamic=True),
                    dict(dynamic=True, work_ctr_ptr_reg="%work"),
                    dict(dynamic=True, smem_u32_addr="%sm"),
                    dict(dynamic=True, work_ctr_ptr_reg="%work", smem_u32_addr="sm+3"),
                    dict(dynamic=True, work_ctr_ptr_reg="%work", smem_u32_addr="1"),
                    dict(dynamic=True, work_ctr_ptr_reg="%work", smem_u32_addr="%tile"),
                    dict(dynamic=True, work_ctr_ptr_reg="%work", smem_u32_addr="[bad]")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mk.emit_persistent_tile_loop(self.lines.append, **(self.loop | bad))
        self.assertEqual(self.lines, [])

    def test_cache_suffixes_and_widths(self):
        for policy in ("cs", "cg", "ca", "cv", "lu", "wb", "wt", "L2_128B", "L2_256B"):
            for bits in (8, 16, 32, 64, 128):
                with self.subTest(policy=policy, bits=bits):
                    self.assertEqual(mk.emit_evict_load_ptx(policy, bits), "." + policy.replace("_", "::"))
        for bad in ("", ".ca", "CS", "L2_64B", None):
            with self.assertRaises(ValueError):
                mk.emit_evict_load_ptx(bad)
        for bad in (0, -1, 24, 256, True, 128.0):
            with self.assertRaises(ValueError):
                mk.emit_evict_load_ptx("cg", bad)

    def test_smoke_targets_and_counter_bounds(self):
        self.assertEqual(mk.emit_megakernel_smoke_ptx(), mk.emit_megakernel_smoke_ptx(86, 82))
        for sm in (80, 86, 87, 89, 90):
            for n in (1, 7, 82, 0x7fffffff):
                with self.subTest(sm=sm, n=n):
                    ptx = mk.emit_megakernel_smoke_ptx(sm, n)
                    self.assertIn(f".target sm_{sm}\n", ptx)
                    self.assertIn(f"setp.ne.u32 %p, %n, {n};", ptx)
                    self.assertIn(".reqntid 128, 1, 1", ptx)
                    self.assertIn(".shared .align 4 .u32 ticket;", ptx)
                    self.assertEqual(ptx.count("atom.global.release.gpu.add.u32"), 2)
                    self.assertEqual(ptx.count("mov.u32 %target, 0;"), 1)
                    self.assertLess(ptx.index("st.global.u32 [%addr+4]"), ptx.index("st.global.release"))
                    self.assertNotRegex(ptx, r"\b(?:atom|red)\.[\w.]*add\.f32")
                    labels = re.findall(r"(?m)^(\w+):", ptx)
                    self.assertCountEqual(set(labels), labels)
                    self.assertTrue(set(re.findall(r"bra (\w+);", ptx)) <= set(labels))
        for sm in (75, 81, 91, "sm_86", 86.0):
            with self.assertRaises(ValueError):
                mk.emit_megakernel_smoke_ptx(sm)
        for n in (0, -1, True, 1.5, 1 << 31):
            with self.assertRaises(ValueError):
                mk.emit_megakernel_smoke_ptx(n_ctas=n)

    def test_self_check_permutations_and_fault_detection(self):
        result = mk.verify_megakernel_primitives()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["rounds"], 1 + 2 + 6 + 24 + 120)
        self.assertEqual(set(result["targets"]), {"sm_80", "sm_86", "sm_89"})
        emit = mk.emit_megakernel_smoke_ptx
        for fault in ("}", "ready_spin:", "bra missing;", "atom.global.add.f32", "red.global.add.f32"):
            with self.subTest(fault=fault), patch.object(
                mk, "emit_megakernel_smoke_ptx", side_effect=lambda sm: emit(sm) + fault
            ):
                self.assertFalse(mk.verify_megakernel_primitives()["ok"])


class L2PinTests(unittest.TestCase):
    def test_driver_abi(self):
        self.assertEqual(l2.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 6)
        self.assertEqual(l2.CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, 1)
        self.assertEqual(l2.CU_ACCESS_PROPERTY_NORMAL, 0)
        self.assertEqual(l2.CU_ACCESS_PROPERTY_STREAMING, 1)
        self.assertEqual(l2.CU_ACCESS_PROPERTY_PERSISTING, 2)
        cls = l2.CUaccessPolicyWindow
        self.assertEqual(ctypes.sizeof(cls), 32)
        self.assertEqual(ctypes.alignment(cls), 8)
        self.assertEqual([getattr(cls, name).offset for name in
                          ("base_ptr", "num_bytes", "hitRatio", "hitProp", "missProp")], [0, 8, 16, 20, 24])
        w = cls(0x123456789, 1 << 34, 0.375, 2, 0)
        self.assertEqual((w.base_ptr, w.num_bytes, w.hitRatio), (0x123456789, 1 << 34, 0.375))

    def test_device_budgets(self):
        for gpu, mib in (("3090", 6), ("4090", 72), ("A100", 40), ("H100", 50)):
            with self.subTest(gpu=gpu):
                working = mib * MIB + 1
                plan = l2.compute_l2_pin_plan(working, mib * MIB)
                budget = mib * MIB * 65 // 100 // 128 * 128
                self.assertEqual(plan["persist_limit_bytes"], budget)
                self.assertEqual(plan["window_bytes"], working)
                self.assertEqual(plan["hit_ratio"], budget / working)
                self.assertTrue(plan["eviction_note"])

    def test_alignment_tiny_windows_and_caps(self):
        for size, capacity, frac, align, limit, window in (
            (0, 4096, 0.65, 128, 0, 0), (1, 0, 1, 128, 0, 0),
            (512, 4096, 0, 128, 0, 0), (1, 127, 1, 128, 0, 0),
            (1, 4096, 1, 128, 128, 1), (129, 4096, 1, 128, 256, 129),
            (100, 100, 0.29, 1, 29, 100), (1025, 1025, 1, 256, 1024, 1025),
            (256 * MIB, 40 * MIB, 0.5, 128, 20 * MIB, 128 * MIB),
            ((1 << 64) - 1, 4096, 1, 128, 4096, 128 * MIB),
        ):
            with self.subTest(size=size, capacity=capacity):
                plan = l2.compute_l2_pin_plan(size, capacity, max_persist_frac=frac, alignment=align)
                self.assertEqual(plan["persist_limit_bytes"], limit)
                self.assertEqual(plan["window_bytes"], window)
                self.assertEqual(plan["hit_ratio"], min(1.0, limit / size) if size else 0.0)
                self.assertTrue(plan["eviction_note"])

    def test_invalid_plans(self):
        for size in (-1, 1.5, False, 1 << 64, None):
            with self.assertRaises(ValueError):
                l2.compute_l2_pin_plan(size, 128)
            with self.assertRaises(ValueError):
                l2.compute_l2_pin_plan(128, size)
        for frac in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5"):
            with self.assertRaises(ValueError):
                l2.compute_l2_pin_plan(128, 128, max_persist_frac=frac)
        for align in (-1, 0, 3, 128.0, True):
            with self.assertRaises(ValueError):
                l2.compute_l2_pin_plan(128, 128, alignment=align)

    def test_cpp_helper(self):
        self.assertIn("bool aasm_pin_l2_window(", l2.emit_cpp_l2_pin_snippet())
        cpp = l2.emit_cpp_l2_pin_snippet("pin_weights")
        for token in ("bool pin_weights(", "version < 11000", "cuCtxSetLimit(limit, previous)",
                      "cuStreamSetAttribute(", "CUstreamAttrValue", "CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW",
                      "w.hitProp = CU_ACCESS_PROPERTY_PERSISTING", "w.missProp = CU_ACCESS_PROPERTY_NORMAL"):
            self.assertIn(token, cpp)
        self.assertNotRegex(cpp, r"\b(?:abort|exit|assert)\(")
        for name in ("", "9pin", "pin-l2", "pin();", None):
            with self.assertRaises(ValueError):
                l2.emit_cpp_l2_pin_snippet(name)

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler unavailable")
    def test_cpp17_syntax_with_legacy_and_modern_driver_declarations(self):
        legacy = "using CUstream = void*; using CUdeviceptr = unsigned long long;"
        modern = legacy + """
            #include <cstddef>
            using CUdevice = int;
            enum { CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                   CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                   CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, CU_ACCESS_PROPERTY_PERSISTING,
                   CU_ACCESS_PROPERTY_NORMAL };
            union CUstreamAttrValue {
                struct { void* base_ptr; std::size_t num_bytes; float hitRatio; int hitProp, missProp; }
                    accessPolicyWindow;
                char pad[64];
            };
            int cuDriverGetVersion(int*);
            int cuCtxGetDevice(CUdevice*);
            int cuDeviceGetAttribute(int*, int, CUdevice);
            int cuCtxGetLimit(std::size_t*, int);
            int cuCtxSetLimit(int, std::size_t);
            int cuStreamSetAttribute(CUstream, int, const CUstreamAttrValue*);
        """
        for version, header in ((10020, legacy), (11000, modern), (12000, modern)):
            with self.subTest(version=version):
                cpp = l2.emit_cpp_l2_pin_snippet().replace("#include <cuda.h>", header)
                proc = subprocess.run(
                    ["c++", "-std=c++17", "-fsyntax-only", "-x", "c++", f"-DCUDA_VERSION={version}", "-"],
                    input=cpp, capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_self_check(self):
        result = l2.verify_l2_pin_primitives()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["abi_bytes"], 32)
        with patch.object(l2, "emit_cpp_l2_pin_snippet", return_value=""):
            self.assertFalse(l2.verify_l2_pin_primitives()["ok"])


if __name__ == "__main__":
    unittest.main()
