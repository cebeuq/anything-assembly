"""Power limits, the hot window, repeatability and the prefill planner. Simulated GPU, stdlib only."""

from __future__ import annotations

import base64
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from anything_assembly import contracts as C, ingest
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
            if self.host._hot:
                out[len(out) // 2][1]["enforced_power_limit_w"] = 270.51
            return out
        self.host.power_rows = raised
        res = R.evaluate_candidate(request(require_power_limit_w=270, hot=True))
        self.assertEqual((res["ok"], res["failed_stage"], res["failure_reason"]), (False, "bench", "power_limit_raised_during_run"))

    def test_all_cap_readings_must_be_positive_finite_and_covered(self) -> None:
        good = {"enforced_power_limit_w": 270.5}
        rows = [(1.0, good), (1.05, good), (1.1, good)]
        proof = lambda a, b, samples: physics.cap_evidence(a, b, samples, 270, 1.01, 1.09)
        self.assertTrue(proof(good, good, rows)["coverage_verified"])
        for value in (None, "270", True, 0, -1, float("nan"), float("inf"), 270.51):
            bad = {"enforced_power_limit_w": value}
            for a, b, samples in ((bad, good, rows), (good, bad, rows), (good, good, [rows[0], (1.05, bad), rows[2]])):
                self.assertFalse(proof(a, b, samples)["coverage_verified"], value)
        for samples in ([], rows[1:], rows[:-1], [(1., good), (1.2, good)], rows[::-1]):
            self.assertFalse(proof(good, good, samples)["coverage_verified"])

    def test_missing_live_coverage_blocks_verify_bench_and_publish(self) -> None:
        self.host.power["limit"] = 270
        original = self.host.power_rows
        for mode in ("verify", "bench", "publish"):
            self.host.power_rows = lambda: []
            result = R.evaluate_candidate(request(mode=mode, require_power_limit_w=270))
            self.assertFalse(result["ok"] or result["publishable"])
            self.assertEqual(result["failure_reason"], "power_limit_coverage_missing")
        for missing in ("empty", "none", "gap", "late"):
            def damaged():
                rows = original()
                if not self.host._hot:
                    return rows
                if missing == "empty":
                    return []
                if missing == "late":
                    return rows[-2:]
                if missing == "gap":
                    return [rows[0], rows[-1]]
                rows[len(rows) // 2][1]["enforced_power_limit_w"] = None
                return rows
            self.host.power_rows = damaged
            res = R.evaluate_candidate(request(mode="publish", require_power_limit_w=270, window_ms=250))
            self.assertEqual((res["ok"], res["publishable"], res["failed_stage"]), (False, False, "bench"))
        with mock.patch.object(physics.PowerSampler, "wait_ready", return_value=False):
            self.host.calls.clear()
            res = R.evaluate_candidate(request(mode="verify", require_power_limit_w=270))
            self.assertFalse(res["ok"])
            self.assertFalse(any("exec" in c for c in self.host.calls))

    def test_cap_is_independent_of_draw_and_nonpositive_draw_is_unavailable(self) -> None:
        self.host.power["limit"] = 270
        original = self.host.power_rows
        for draw in (None, 0, float("nan"), float("inf")):
            self.host.power_rows = lambda: [(t, dict(s, power_instant_w=draw, power_w=draw)) for t, s in original()]
            req = request(require_power_limit_w=270, window_ms=200)
            res = R.evaluate_candidate(req)
            self.assertTrue(confirm_measurement_policy(req, res)["ok"])
            self.assertTrue(res["power"]["coverage_verified"])
            self.assertNotIn("joules_per_call", res["hot"]["power"])

    def test_temporary_above_default_restoration_and_readback_failure(self) -> None:
        self.host.power.update(root=True, limit=400.)
        req = request(set_power_limit_w=270)
        res = R.evaluate_candidate(req)
        self.assertTrue(res["ok"])
        self.assertEqual(self.host.power["limit"], 400.)
        self.assertEqual(res["stages"]["physics"]["detail"]["probe"]["probed_at_power_limit_w"], 270.)
        self.assertLess(next(i for i, c in enumerate(self.host.calls) if "-pl" in c),
                        next(i for i, c in enumerate(self.host.calls) if "probe" in c))
        write = physics._write_limit
        with mock.patch.object(physics, "QUARANTINED_GPUS", set()), mock.patch.object(
                physics, "_write_limit", side_effect=lambda d, t, w: None if w == 400 else write(d, t, w)):
            res = R.evaluate_candidate(req)
            self.assertEqual(res["failure_reason"], "power_limit_restore_failed")
            self.assertIsNone(res["claim"])
            self.assertEqual(R.evaluate_candidate(req)["failure_reason"], "gpu_quarantined")

    def test_batch_cannot_hide_judge_restore_failure(self) -> None:
        self.host.power.update(root=True, limit=400.)
        candidates = [{"name": name, "ptx": PTX, "entry": "vec_add"} for name in ("a", "b")]
        req = request(set_power_limit_w=270, candidates=candidates, gpus=[0], ab_rounds=1)
        with mock.patch.object(physics, "QUARANTINED_GPUS", set()), mock.patch.object(
                physics, "_restore_power_limit", side_effect=[None, None, "readback failed"]):
            result = R.eval_batch_parallel(req)
            self.assertFalse(result["ok"] or result["publishable"])
            self.assertEqual(result["failure_reason"], "power_limit_restore_failed")
            self.assertFalse(result["gold_judge_abab"]["promoted"])

    def test_hot_block_is_signed(self) -> None:
        res = R.evaluate_candidate(request(hot=True, window_ms=200))
        self.assertTrue(res["ok"], res["rejected_reason"])
        claim, hot = res["claim"], res["claim"]["hot"]
        self.assertTrue(hot["steady"])
        self.assertEqual(hot["cache"], "displaced")
        self.assertGreater(hot["physics"]["implied_bw_gb_s"], 0)
        dep = R.evaluate_candidate(request(hot=True, window_ms=200, cache="deployment"))["hot"]
        self.assertEqual(dep["physics"]["implied_bw_gb_s"], 0)
        self.assertEqual(dep["power"]["gbps_per_watt"], 0)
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

    def test_missing_or_low_clock_never_drops_or_inflates_compute_ceiling(self) -> None:
        self.host.power["limit"] = 270.
        base = physics.ensure_probed(0, 350)["tflops"]["simt_f32"]
        profile = self.host.hw_profiles[physics.smi_target(0)]
        for low in (1., None):
            profile["power"].update(min_clock_mhz=low)
            ceilings = physics.hw_ceilings(0)
            self.assertEqual(ceilings["tflops"]["simt_f32"], base)
            sol = physics.speed_of_light(read_bytes=1, write_bytes=1, flops=1e12, flop_class="simt_f32", ceilings=ceilings)
            self.assertEqual(physics.judge_physics(1., sol)["reason"], "exceeds_compute_sol")
        profile["measured"].pop("simt_f32_tflops")
        res = R.evaluate_candidate(request(require_power_limit_w=270))
        self.assertEqual((res["publishable"], res["stage_verdicts"]["physics"]), (False, "INCONCLUSIVE"))

    def test_probe_invalidation_by_limit_uuid_soak_and_digest(self) -> None:
        target = physics.smi_target(0)
        self.host.power["limit"] = 270
        physics.ensure_probed(0)
        self.host.power["limit"] = 270.1
        self.assertEqual(physics.ensure_probed(0)["probed_at_power_limit_w"], 270.1)
        self.host.hw_profiles[target]["uuid"] = "1" * 32
        physics.ensure_probed(0)
        self.host.probes_cubin.write_bytes(b"changed")
        physics.ensure_probed(0)
        self.assertEqual(sum("probe" in c for c in self.host.calls), 4)
        with mock.patch.object(physics, "parse_last_json", return_value={**R.SIM_PROFILE, "uuid": target, "soak_ms": 100}):
            self.assertEqual(physics.ensure_probed(0, 350)["error"], "probe_soak_insufficient")
        self.assertEqual(physics.hw_ceilings(0)["status"], "unprobed")
        physics.ensure_probed(0, 350)
        self.host.power["readable"] = False
        self.assertEqual(physics.ensure_probed(0)["status"], "unprobed")
        self.assertNotIn(target, self.host.hw_profiles)

    def test_assembly_failure_never_uses_unhashed_prebuilt(self) -> None:
        with tempfile.TemporaryDirectory() as td, physics.use_host(None), mock.patch.dict(physics.os.environ, {"AASM_PROBES_CUBIN": ""}), \
                mock.patch.object(physics, "detect_device_arch", return_value="sm_86"), \
                mock.patch.object(physics, "find_tool", return_value="ptxas"), \
                mock.patch.object(physics, "_resolve_cache_dir", return_value=Path(td)), \
                mock.patch.object(physics, "run_cmd", return_value=(1, "", "bad PTX", 0.)):
            (Path(td) / "probes.ptx").write_text("bad")
            (Path(td) / "probes_sm86.cubin").write_bytes(b"stale")
            with self.assertRaisesRegex(RuntimeError, "bad PTX"):
                physics._resolve_probes_cubin(Path(td) / "aasm_run", 0)

    def test_swapped_cuda_devices_and_unresolved_mapping(self) -> None:
        first = physics.smi_target(0)
        second = "GPU-01234567-89ab-cdef-0123-456789abcdef"
        dispatch = self.host._dispatch
        def swapped(cmd):
            if any(a.startswith("--query-gpu=index,uuid") for a in cmd):
                tail = "v" if "driver_version" in " ".join(cmd) else "8.6"
                return 0, f"0, {second}, B, {tail}, 8.6\n1, {first}, A, 9.0, 9.0\n", ""
            return dispatch(cmd)
        self.host.power["root"] = True
        with mock.patch.object(self.host, "_dispatch", swapped):
            self.assertEqual(physics.detect_device_arch(0), "sm_90")
            self.assertTrue(R.evaluate_candidate(request(set_power_limit_w=270))["ok"])
            self.assertTrue(all(c[c.index("-i") + 1] == first for c in self.host.calls if "-i" in c))
        for unknown in (None, second):
            self.host.calls.clear()
            with mock.patch.object(self.host, "cuda_uuid", return_value=unknown):
                result = R.evaluate_candidate(request(set_power_limit_w=270))
            self.assertEqual(result["failure_reason"], "power_device_unmapped")
            self.assertFalse(any("-pl" in c for c in self.host.calls))

    def test_uuid_addressing_and_bad_requests(self) -> None:
        with mock.patch.object(self.host, "cuda_uuid", return_value="0123456789abcdef0123456789abcdef"):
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

    def test_drift_scans_past_first_hundred_thousand_mismatches(self) -> None:
        inst = C.instantiate("vec_add_f32", {"n": 100001})
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "out.drift_a.bin").write_bytes(bytes(4 * 100001))
            (Path(td) / "out.drift_b.bin").write_bytes(struct.pack("<I", 1) * 100000 + struct.pack("<I", 99))
            drift = R.Session.drift({"out_dir": Path(td)}, inst)["out"]
            self.assertEqual((drift["elements"], drift["first_index"], drift["max_ulp"]), (100001, 0, 99))

    def test_old_worker_cannot_ignore_the_policy(self) -> None:
        for body in ({}, {"claim": {}}, {"claim": {"mode": "publish"}}, {"evaluations": []},
                     {"evaluations": [{"ok": True}]}, {"evaluations": [{"passed": False}]}):
            for req in ({}, {"hot": True}, {"repeat_checks": 20}, {"require_power_limit_w": 270}):
                res = confirm_measurement_policy(req, {"ok": True, "publishable": True, **body})
                self.assertFalse(res["ok"] or res["passed"] or res["publishable"])

    def test_signed_policy_and_batched_successes(self) -> None:
        self.host.power.update(root=True, limit=270.)
        req = request(set_power_limit_w=270, soak_ms=100, window_ms=100, repeat_checks=12)
        good = R.evaluate_candidate(req)
        claim = good["claim"]
        self.assertIs(confirm_measurement_policy(req, good, [sign.get_signer().public_hex]), good)
        self.assertFalse(confirm_measurement_policy(req, good, ["a" * 64])["ok"])
        self.assertFalse(confirm_measurement_policy({**req, "ptx": PTX + "// changed"}, good)["ok"])
        self.assertFalse(confirm_measurement_policy(req, {**good, "evidence": {}})["ok"])
        with mock.patch.dict(physics.os.environ, {"AASM_WORKER_PUBLIC_KEY": "a" * 64}):
            self.assertFalse(confirm_measurement_policy(req, good)["ok"])
        for fields in ({"mode": "verify"}, {"passed": False}, {"repeat_checks": 11},
                       {"hot": {"soak_ms": 1}}, {"hot": {"window_ms": 99}},
                       {"power": {"enforced_max_w": 271}}, {"power": {"coverage_verified": False}},
                       {"power": {"required_w": 350}}, {"power": {"set_w": None}}, {"power": {"samples": 0}}):
            bad = {k: {**claim[k], **v} if isinstance(v, dict) else v for k, v in fields.items()}
            signed = sign.sign_claim_payload({**claim, **bad})
            res = confirm_measurement_policy(req, {**good, "claim": signed})
            self.assertFalse(res["ok"] or res["publishable"], fields)
        nan = {**claim, "power": {**claim["power"], "enforced_max_w": float("nan")}}
        self.assertFalse(confirm_measurement_policy(req, {**good, "claim": nan})["ok"])
        batch = {"ok": True, "evaluations": [good, {"passed": False}]}
        self.assertIs(confirm_measurement_policy(req, batch), batch)
        batch["evaluations"].append({"ok": True, "claim": {}})
        self.assertFalse(confirm_measurement_policy(req, batch)["ok"])

    def test_nested_hot_options_conflicts_and_jitter_ceiling(self) -> None:
        base = R.evaluate_candidate(request(mode="verify"))
        run = dict(device=0, mode="bench", graph=False, cache="displaced", warmup=1, trials=2, checks=2,
                   soak_ms=60000, window_ms=100)
        spec = {**base["claim"]["program"], "run": run}
        req = {"spec": spec, "params": {"n": N}, "images": [base64.b64encode(Path(base["build"]["cubin_path"]).read_bytes()).decode()]}
        with mock.patch.object(R.secrets, "randbelow", side_effect=lambda n: n - 1):
            res = R.evaluate_exec(req)
            self.assertTrue(res["ok"], res.get("rejected_reason"))
            self.assertEqual(res["hot"]["soak_ms"], 60000)
            self.assertIs(confirm_measurement_policy(req, res), res)
        for wrong in ({"hot": False}, {"soak_ms": 99}, {"window_ms": 99}, {"mode": "verify"}):
            self.assertFalse(R.evaluate_exec({**req, **wrong})["ok"])
            self.assertFalse(confirm_measurement_policy({**req, **wrong}, res)["ok"])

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
        with mock.patch.object(baseline, "same_conditions", wraps=baseline.same_conditions) as conditions:
            batch = R.eval_batch_parallel(req)
            ab = batch["gold_judge_abab"]
            a, b, _ = conditions.call_args.args
            self.assertEqual((len(a), len(b)), (8, 8))
        self.assertTrue(confirm_measurement_policy(req, batch)["ok"])
        self.assertEqual(len([p for p in ab["power"]["intervals"] if p["stage"] == "bench"]), 16)
        self.assertGreater(ab["challenger_sol_pct"], 1.)
        rows = self.host.power_rows
        def faulty():
            result = rows()
            if self.host._hot:
                result[1][1]["enforced_power_limit_w"] = None
            return result
        self.host.power_rows = faulty
        failed = R.promote_on_judge(req, *cands, 0)
        self.assertFalse(failed["promoted"])
        self.assertIn("power_limit_unreadable", failed["error"])
        self.assertEqual((ab["timing"], ab["order"], ab["conditions"]["ok"], ab["promoted"]), ("hot", "ABBA" * 4, True, False))
        self.assertEqual(ab["unsettled_blocks"], [])
        hot = {"soak_tail_ms": 1.0, "median_ms": 1.0, "half_median_ms": [1.0, 1.0]}
        self.assertTrue(baseline.settled(hot))
        self.assertFalse(baseline.settled({**hot, "soak_tail_ms": 1.2}))  # slow, cool soak before a fast window
        self.assertFalse(baseline.settled({**hot, "half_median_ms": [1.0, 1.05]}))  # still slowing down


class PrefillPlanTests(unittest.TestCase):
    def test_qsa_indexer_visible_pairs_final_mix_and_batched_state(self) -> None:
        spec = ingest.MODEL_PRESETS["qwen4-35b-a3b"]
        for length in (2048, 2051, 2052, 8192):
            visible = sum(4 * min(i // 4, 512) + i % 4 for i in range(1, length + 1))
            scores = sum(i // 4 for i in range(1, length + 1) if i // 4 > 512)
            self.assertEqual(ingest._attention_pairs(spec, length), (visible, scores))
        rows = {r["name"]: r for r in ingest.analyze_model("qwen4-35b-a3b", mode="prefill", seq_len=8192)["prefill"]["layers"]}
        self.assertEqual(rows["attention"]["gflops"], 2406.859)
        self.assertEqual(rows["indexer_projection"]["gflops"], 214.748)
        self.assertEqual(rows["indexer_scoring"]["gflops"], 80.499)
        self.assertEqual(rows["final_hyper_connection"]["gflops"], 0.008)
        one, four = (ingest._compute_grouped(spec, batch, 8192)["fixed_dram_bytes"] for batch in (1, 4))
        self.assertEqual(four, 4 * one)
        raw = {"hidden_size": 2048, "num_hidden_layers": 2, "num_attention_heads": 16, "num_experts": 8,
               "layer_types": ["linear_attention", "full_attention"], "indexer_budget": 8, "indexer_compress_ratio": 2}
        config = ingest._normalize_config_json(raw, "qsa")
        self.assertEqual((config["indexer_budget"], config["indexer_compress_ratio"]), (8, 2))
        self.assertEqual(ingest._attention_pairs(config, 10), (53, 5))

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
