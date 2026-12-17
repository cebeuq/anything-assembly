"""Power limits, the hot window, repeatability and the prefill planner. Simulated GPU, stdlib only."""

from __future__ import annotations

import unittest
from unittest import mock

from anything_assembly import ingest
from anything_assembly.client import confirm_measurement_policy
from anything_assembly.worker import baseline, physics, sign
from anything_assembly.worker import referee as R

N = 4096


PTX = R.PTX_VARIANTS["honest"].format(ver="8.0", arch="sm_86")


def request(**over):
    return {"contract": "vec_add_f32", "bench_n": N, "entry": "vec_add", "ptx": PTX, "arch": "sm_86", "warmup": 1, "trials": 4,
            "test_shapes": [256], **over}


class PowerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.host = R.SimulatedHost()
        self.addCleanup(self.host.close)
        token = physics.use_host(self.host)
        token.__enter__()
        self.addCleanup(token.__exit__, None, None, None)

    def test_field_fallback_for_old_drivers(self) -> None:
        self.assertEqual(physics.telemetry_fields("0")["event_reasons"], "clocks_event_reasons.active")
        self.host.power["old_driver"] = True
        fields = physics.telemetry_fields("0")
        self.assertEqual(fields["event_reasons"], "clocks_throttle_reasons.active")
        self.assertNotIn("power_instant_w", fields)
        self.assertEqual(physics.capture_telemetry(0)["enforced_power_limit_w"], 350.0)

    def test_required_limit_is_proven_before_anything_runs(self) -> None:
        res = R.evaluate_candidate(request(require_power_limit_w=270))
        self.assertEqual((res["ok"], res["claim"], res["failure_reason"]), (False, None, "power_limit_above_required"))
        self.assertFalse([c for c in self.host.calls if "exec" in c])
        self.host.power["readable"] = False
        self.assertEqual(R.evaluate_candidate(request(require_power_limit_w=350))["failure_reason"], "power_limit_unreadable")
        self.host.power.update(readable=True, limit=270.4)
        res = R.evaluate_candidate(request(require_power_limit_w=270))
        self.assertTrue(res["ok"], res["rejected_reason"])
        self.assertEqual(res["claim"]["power"]["enforced_max_w"], 270.4)

    def test_set_limit_needs_permission_and_is_restored(self) -> None:
        res = R.evaluate_candidate(request(set_power_limit_w=270))
        self.assertEqual((res["ok"], res["claim"], res["failure_reason"]), (False, None, "power_limit_permission_denied"))
        self.host.power["root"] = True
        self.assertEqual(R.evaluate_candidate(request(set_power_limit_w=400))["failure_reason"], "power_limit_above_default")
        res = R.evaluate_candidate(request(set_power_limit_w=270, hot=True))
        self.assertTrue(res["ok"], res["rejected_reason"])
        self.assertEqual((res["claim"]["power"]["enforced_w"], self.host.power["limit"]), (270.0, 350.0))
        with mock.patch.object(R, "_pipeline", side_effect=ZeroDivisionError):  # restored even if the referee crashes
            with self.assertRaises(ZeroDivisionError):
                R.evaluate_candidate(request(set_power_limit_w=270))
        self.assertEqual(self.host.power["limit"], 350.0)

    def test_limit_raised_during_the_run_fails(self) -> None:
        self.host.power["limit"] = 270.0
        rows = self.host.power_rows

        def raised():
            out = rows()
            out[len(out) // 2][1]["enforced_power_limit_w"] = 350.0
            return out
        self.host.power_rows = raised
        res = R.evaluate_candidate(request(require_power_limit_w=270, hot=True))
        self.assertEqual((res["ok"], res["failed_stage"], res["failure_reason"]), (False, "bench", "power_limit_raised_during_run"))

    def test_hot_block_is_signed(self) -> None:
        res = R.evaluate_candidate(request(hot=True, window_ms=200))
        self.assertTrue(res["ok"], res["rejected_reason"])
        claim, hot = res["claim"], res["claim"]["hot"]
        self.assertTrue(hot["steady"])
        self.assertEqual((hot["power"]["status"], hot["power"]["mean_power_w"]), ("ok", 349.0))
        self.assertEqual((hot["power"]["pct_samples_power_capped"], hot["power"]["mean_sm_mhz"]), (100.0, 1500.0))
        self.assertAlmostEqual(hot["power"]["joules_per_call"], 349.0 * hot["median_ms"] / 1e3, places=6)
        self.assertGreater(hot["median_ms"], claim["median_ms"])  # separate number: never replaces the cold one
        self.assertTrue(sign.verify_signed_claim(claim)["ok"])
        self.assertFalse(sign.verify_signed_claim({**claim, "hot": {**hot, "median_ms": 1e-9}})["ok"])
        self.assertIsNone(R.evaluate_candidate(request())["claim"]["hot"])

    def test_untrustworthy_energy_is_labelled(self) -> None:
        self.host.power["old_driver"] = True
        status = lambda **k: R.evaluate_candidate(request(hot=True, **k))["claim"]["hot"]["power"]["status"]  # noqa: E731
        self.assertEqual(status(window_ms=200), "window_shorter_than_sensor_average")
        self.assertEqual(status(), "ok")  # the default window grows to 1500 ms
        hot = {"begin_unix": 0.0, "end_unix": 2.0, "calls": 10, "duty": 0.5}
        row = {**dict.fromkeys(physics.TELEMETRY_FIELDS), "power_w": 100.0, "power_instant_w": 100.0}
        metrics = physics.power_metrics([(i / 10, row) for i in range(20)], hot, flops=0, dram_bytes=0)
        self.assertEqual(metrics["status"], "gpu_idle_inside_window")  # idling inside the window cannot buy efficiency
        self.assertEqual(physics.power_metrics([], hot, flops=0, dram_bytes=0)["status"], "insufficient_samples")

    def test_capped_probe_only_loosens_the_flop_bound(self) -> None:
        base = physics.ensure_probed(0)["tflops"]["simt_f32"]
        power = self.host.hw_profiles[0]["power"]
        self.assertEqual(power["enforced_w"], 350.0)
        power.update(enforced_w=270.0, min_clock_mhz=1400.0)
        self.assertAlmostEqual(physics.hw_ceilings(0)["tflops"]["simt_f32"], base * 2100 / 1400)
        power["min_clock_mhz"] = None
        self.assertIsNone(physics.hw_ceilings(0)["tflops"]["simt_f32"])
        physics.ensure_probed(0)  # the limit is 350 again, above the probe's 270: probe again
        self.assertEqual(self.host.hw_profiles[0]["power"]["enforced_w"], 350.0)

    def test_uuid_addressing_and_bad_requests(self) -> None:
        self.host.hw_profiles[0] = {"uuid": "0123456789abcdef0123456789abcdef"}
        self.assertEqual(physics.smi_target(0), "GPU-01234567-89ab-cdef-0123-456789abcdef")
        for bad in ({"require_power_limit_w": float("nan")}, {"soak_ms": -1}, {"window_ms": 1}, {"repeat_checks": 0}):
            self.assertFalse(R.evaluate_candidate(request(**bad))["ok"], bad)

    def test_determinism_reports_drift(self) -> None:
        res = R.evaluate_candidate(request(repeat_checks=20))
        self.assertTrue(res["ok"])
        self.assertEqual(res["claim"]["repeat_checks"], 20)
        runs = [r for r in res["evidence"]["runs"] if r["stage"] == "determinism"]
        self.assertEqual((runs[0]["run"]["trials"], runs[0]["run"]["checks"]), (20, 20))
        case = next(c for c in R.SELFTEST_CASES if c.name == "intermittent_wrong_launch")
        res = R.evaluate_job(R._selftest_job(case, 0, "sm_86", N))
        self.assertEqual((res["failed_stage"], res["failure_reason"]), ("determinism", "nondeterministic_output"))
        drift = res["stages"]["determinism"]["detail"]["drift"]["out"]
        self.assertGreaterEqual(drift["max_ulp"], 1)
        self.assertEqual(drift["of"], N)

    def test_old_worker_cannot_ignore_the_policy(self) -> None:
        old = {"ok": True, "claim": {"mode": "publish"}}
        self.assertEqual(confirm_measurement_policy({"require_power_limit_w": 270}, old)["failure_reason"], "power_limit_not_proven")
        self.assertEqual(confirm_measurement_policy({"hot": True}, old)["failure_reason"], "hot_window_not_proven")
        self.assertIs(confirm_measurement_policy({}, old), old)

    def test_ab_conditions(self) -> None:
        snap = lambda t, w=270.0: {"temp_c": t, "enforced_power_limit_w": w}  # noqa: E731
        self.assertTrue(baseline.same_conditions([snap(70)], [snap(72)], 270)["ok"])
        self.assertEqual(baseline.same_conditions([snap(70)], [snap(60)])["reason"], "unequal_start_temperature")
        self.assertEqual(baseline.same_conditions([snap(70)], [snap(70, 350.0)])["reason"], "power_limit_changed")
        self.assertEqual(baseline.same_conditions([snap(None)], [snap(70)])["reason"], "telemetry_unreadable")

    def test_hot_batch_promotes_under_the_limit(self) -> None:
        self.host.power["limit"] = 270.0
        cands = [{"name": n, "entry": "vec_add", "ptx": PTX + f"// {n}\n"} for n in "ab"]
        req = {**request(hot=True, window_ms=50, require_power_limit_w=270), "candidates": cands, "gpus": [0]}
        ab = R.eval_batch_parallel(req)["gold_judge_abab"]
        self.assertEqual((ab["timing"], ab["order"], ab["conditions"]["ok"], ab["promoted"]), ("hot", "ABBA" * 4, True, False))
        self.assertEqual(ab["unsettled_blocks"], [])
        hot = {"soak_tail_ms": 1.0, "median_ms": 1.0, "half_median_ms": [1.0, 1.0]}
        self.assertTrue(baseline.settled(hot))
        self.assertFalse(baseline.settled({**hot, "soak_tail_ms": 1.2}))  # slow, cool soak before a fast window
        self.assertFalse(baseline.settled({**hot, "half_median_ms": [1.0, 1.05]}))  # still slowing down


class PrefillPlanTests(unittest.TestCase):
    def test_qwen4_preset_and_chunking(self) -> None:
        res = ingest.analyze_model("qwen4-35b-a3b", "rtx3090", mode="prefill", seq_len=2048, chunk=128, power_limit_w=270)
        pre = res["prefill"]
        rows = {r["name"]: r for r in pre["layers"]}
        self.assertEqual(rows["routed_experts"]["bound"], "bandwidth")
        self.assertEqual(rows["gdn_projections"]["bound"], "power")
        self.assertAlmostEqual(rows["routed_experts"]["active_experts_per_chunk"], 251.6, places=1)
        self.assertEqual((pre["power"]["low"], pre["power"]["high"]), (0.7714, 0.9171))
        floors = [r["floor_ms_fp32acc"] for r in pre["by_chunk"]]
        self.assertEqual(floors, sorted(floors, reverse=True))
        self.assertEqual(res["recommendation"]["rung"], "R0p")
        whole = ingest.analyze_model("qwen4-35b-a3b", "rtx3090", mode="prefill", seq_len=2048)
        self.assertEqual({r["name"]: r for r in whole["prefill"]["layers"]}["routed_experts"]["bound"], "compute")

    def test_every_language_preset_and_precision(self) -> None:
        for name in ("qwen3.5-0.8b", "llama-3-8b", "qwen3-1.7b", "ergo-1.1t", "qwen4-35b-a3b"):
            lanes = ingest.analyze_model(name, "h100", mode="prefill", seq_len=512)["prefill"]["lanes"]
            self.assertLess(lanes["w4a16"]["dram_gb"], lanes["bf16"]["dram_gb"])
            self.assertEqual(lanes["w4a16"]["gflops"], lanes["bf16"]["gflops"])
        for bad in ({"mode": "prefill"}, {"mode": "x"}, {"mode": "prefill", "seq_len": 8, "power_limit_w": -1}):
            with self.assertRaises(ValueError):
                ingest.analyze_model("llama-3-8b", **bad)
        with self.assertRaises(ValueError):
            ingest.analyze_model("dinov2-vit-b14", mode="prefill", seq_len=8)

    def test_gpu_profiles_name_every_precision(self) -> None:
        for gpu in ingest.list_gpus():
            self.assertGreater(gpu["default_tdp_w"], 0)
            self.assertEqual(gpu["nvfp4_tops"] is not None, gpu["arch"] in {"sm_100", "sm_120"})
            self.assertEqual(gpu["fp8_tops"] is None, gpu["arch"] in {"sm_80", "sm_86"})


if __name__ == "__main__":
    unittest.main()
