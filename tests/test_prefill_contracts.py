"""Prefill contracts: every sweep shape works, honest rounding passes, known shortcuts fail. Stdlib only."""

from __future__ import annotations

import unittest
from unittest import mock

from anything_assembly import contracts as C

SMALL = {
    "w8a16_gemm_prefill_f16": {"m": 9, "n": 8, "k": 256},
    "w4a16_nvfp4_gemm_prefill_f16": {"m": 9, "n": 8, "k": 256},
    "w8a8_int8_gemm_prefill_f16": {"m": 9, "n": 8, "k": 256},
    "moe_grouped_nvfp4_prefill_f16": {"m": 9, "d": 32, "inter": 16, "experts": 16, "topk": 2},
    "flash_attn_causal_prefill_f16": {"heads": 2, "kv_heads": 1, "past": 3, "seq": 24, "head_dim": 16},
    "gdn_chunk_prefill_f32": {"heads": 2, "tokens": 9, "k_dim": 16, "v_dim": 8, "chunks": 2},
    "deterministic_splitk_reduce_f32": {"splits": 4, "m": 4, "n": 16},
}


class TestPrefillContracts(unittest.TestCase):
    def verdict(self, inst, ref, name, values):
        got = C.TypedArray.from_values(ref[name].dtype, ref[name].shape, values)
        return C.compare_arrays(got, ref[name], **inst.buffer_policy(name))["ok"]

    def case(self, name, seed=1, *, edge=False):
        inst = C.instantiate(name, SMALL[name])
        x = inst.make_inputs(seed, edge=edge)
        return inst, x, {n: list(a.values()) for n, a in x.items()}, inst.reference(x)

    def test_every_sweep_shape(self):
        for name in SMALL:
            family = C.get_family(name)
            for params in family.adversarial_params(dict(family.params)):
                with self.subTest(name=name, params=params):
                    inst = family.instantiate(params)
                    for edge in (False, True):
                        x = inst.make_inputs(3, edge=edge)
                        ref = inst.reference(x)
                        for out, arr in ref.items():
                            self.assertTrue(C.compare_arrays(arr, arr, **inst.buffer_policy(out))["ok"])
                        self.assertLessEqual(inst.read_bytes(x), inst.read_bytes())

    def test_base_class_math_is_hashed(self):
        for name in SMALL:
            self.assertIn("_PrefillFamily", [c.__name__ for c in type(C.get_family(name)).__mro__])
        family = C.get_family("w8a16_gemm_prefill_f16")
        before = family.source_digest()
        original = C._source_bytes
        try:
            C._source_bytes = lambda o: original(o) + (b"changed" if o is C._PrefillGemm else b"")
            self.assertNotEqual(family.source_digest(), before)
        finally:
            C._source_bytes = original

    def test_random_cases_reject_predictable_shortcuts(self):
        for name in SMALL:
            inst, x, _, ref = self.case(name)
            fresh = inst.make_inputs(2)
            self.assertTrue(all(x[k].data != fresh[k].data for k in x), name)
            if "y" in ref:
                y = list(ref["y"].values())
                width = len(y) // inst.params["m"]
                y[:width] = [0.] * width
                self.assertFalse(self.verdict(inst, ref, "y", y), name)
        inst = C.instantiate("w4a16_nvfp4_gemm_prefill_f16", SMALL["w4a16_nvfp4_gemm_prefill_f16"])
        cases = [inst.make_inputs(i) for i in range(5)]
        self.assertTrue(all(x["s2"].values()[0] > 0 for x in cases))
        self.assertGreater(len({tuple(i for i, v in enumerate(x["x"].values()) if abs(v) == 24) for x in cases}), 1)
        inst = C.instantiate("w8a8_int8_gemm_prefill_f16", {"m": 1, "n": 2, "k": 16})
        x = inst.make_inputs(2)
        edge = inst.make_inputs(2, edge=True)
        wrong = inst.reference({**x, "w": edge["w"], "x": edge["x"]})["y"]
        self.assertFalse(self.verdict(inst, inst.reference(x), "y", wrong.values()))

    def test_signed_zero_and_random_split(self):
        inst = C.instantiate("deterministic_splitk_reduce_f32", {"splits": 2, "m": 1, "n": 1})
        ref = inst.reference(inst.make_inputs(5, edge=True))
        self.assertTrue(self.verdict(inst, ref, "out", [0.0]))
        self.assertFalse(self.verdict(inst, ref, "out", [-0.0]))
        for seed in (1, 2, 3):
            self.assertFalse(self.verdict(inst, inst.reference(inst.make_inputs(seed)), "out", [0.0]))

    def test_nvfp4_table_is_hashed(self):
        family = C.get_family("w4a16_nvfp4_gemm_prefill_f16")
        before = family.source_digest()
        with mock.patch.object(C, "_E2M1", (*C._E2M1[:-1], 5.0)):
            self.assertNotEqual(family.source_digest(), before)
        with mock.patch.object(C, "_E2M1_PAIRS", ((-0., 0.), *C._E2M1_PAIRS[1:])):
            self.assertNotEqual(family.source_digest(), before)

    def test_int8_full_domain(self):
        family = C.get_family("w8a8_int8_gemm_prefill_f16")
        with self.assertRaises(C.ContractError):
            family.instantiate({"m": 1, "n": 1, "k": 131072})
        inst = family.instantiate({"m": 1, "n": 1, "k": 131056})
        x = inst.make_inputs(1, edge=True)
        self.assertEqual(sum(a * b for a, b in zip(x["x"].values(), x["w"].values())), 131056 * 128**2)
        self.assertIn(-128, inst.make_inputs(2)["x"].values())
        cancel = {"x": [-128] * 16, "w": [127, -127] * 8, "s": [1], "xs": [1]}
        self.assertEqual(family.compute({"k": 16}, cancel)["y"], [0.0])

    def test_gemm_rejects_int8_activations_and_skipped_rows(self):
        for name in ("w8a16_gemm_prefill_f16", "w4a16_nvfp4_gemm_prefill_f16"):
            inst, _, x, ref = self.case(name)
            k = inst.params["k"]
            quantised = []
            for row in C._rows(x["x"], k):
                step = max(map(abs, row)) / 127 or 1.0
                quantised += [round(v / step) * step for v in row]
            y = C.get_family(name).compute(inst.params, {**x, "x": quantised})["y"]
            self.assertFalse(self.verdict(inst, ref, "y", y), name)
            y = list(ref["y"].values())
            y[-inst.params["n"]:] = [0.0] * inst.params["n"]
            self.assertFalse(self.verdict(inst, ref, "y", y), name)

    def test_int8_sum_overflows_small_accumulators(self):
        inst, _, x, _ = self.case("w8a8_int8_gemm_prefill_f16", edge=True)
        self.assertGreater(sum(a * b for a, b in zip(x["x"][:256], x["w"][:256])), 65504)

    def test_attention_rejects_mask_errors(self):
        name = "flash_attn_causal_prefill_f16"
        inst, _, x, ref = self.case(name)
        p, d = inst.params, inst.params["head_dim"]
        keys, vals = C._rows(x["k"], d), C._rows(x["v"], d)

        def attend(visible):
            out = []
            for r, q in enumerate(C._rows(x["q"], d)):
                n = visible(p["past"] + r % p["seq"])
                w = C._softmax([C._dot(q, key) / d ** 0.5 for key in keys[:n]])
                out += [C._dot(w, col) for col in zip(*vals[:n])]
            return out

        total = p["past"] + p["seq"]
        self.assertTrue(self.verdict(inst, ref, "out", attend(lambda i: i + 1)))
        self.assertFalse(self.verdict(inst, ref, "out", attend(lambda i: total)))
        self.assertFalse(self.verdict(inst, ref, "out", attend(lambda i: min(total, i + 2))))
        self.assertFalse(self.verdict(inst, ref, "out", attend(lambda i: min(total, (i // 8 + 1) * 8))))

    def test_moe_counts_only_routed_experts(self):
        inst, x, vals, ref = self.case("moe_grouped_nvfp4_prefill_f16", edge=True)
        self.assertLess(len(set(vals["ids"])), inst.params["experts"])
        self.assertLess(inst.read_bytes(x), inst.read_bytes())
        quantised = []
        for row in C._rows(vals["x"], inst.params["d"]):
            step = max(map(abs, row)) / 127 or 1.0
            quantised += [round(v / step) * step for v in row]
        y = C.get_family(inst.family).compute(inst.params, {**vals, "x": quantised})["y"]
        self.assertFalse(self.verdict(inst, ref, "y", y))
        shared = [s for e in range(inst.params["experts"]) for s in (vals["ts"][3 * e], vals["ts"][3 * e], vals["ts"][3 * e + 2])]
        y = C.get_family(inst.family).compute(inst.params, {**vals, "ts": shared})["y"]
        self.assertFalse(self.verdict(inst, ref, "y", y))

    def test_gdn_chunk_needs_order_and_state(self):
        inst, _, x, ref = self.case("gdn_chunk_prefill_f32")
        self.assertFalse(self.verdict(inst, ref, "state", x["state"]))
        kd, h = inst.params["k_dim"], inst.params["heads"]
        swapped = dict(x)
        for n, w in (("q", kd), ("k", kd), ("v", inst.params["v_dim"]), ("g", 1), ("beta", 1)):
            a = list(x[n])
            a[:h * w], a[h * w:2 * h * w] = a[h * w:2 * h * w], a[:h * w]
            swapped[n] = a
        self.assertFalse(self.verdict(inst, ref, "state", C.get_family(inst.family).compute(inst.params, swapped)["state"]))

    def test_split_reduce_is_order_sensitive(self):
        inst, _, x, ref = self.case("deterministic_splitk_reduce_f32", edge=True)
        n = inst.params["m"] * inst.params["n"]
        parts = [x["parts"][i:i + n] for i in range(0, 4 * n, n)]
        for order in ((0, 1, 3, 2), (3, 2, 1, 0), (2, 0, 1, 3)):
            y = C.get_family(inst.family).compute(inst.params, {"parts": [v for i in order for v in parts[i]]})["out"]
            self.assertFalse(self.verdict(inst, ref, "out", y), order)

    def test_hot_run_fields_are_optional_and_paired(self):
        run = {"device": 0, "mode": "bench", "graph": False, "cache": "deployment", "warmup": 0, "trials": 2, "checks": 1}
        self.assertEqual(C.validate_run(run).to_dict(), run)
        hot = {**run, "soak_ms": 350, "window_ms": 200}
        self.assertEqual(C.validate_run(hot).to_dict(), hot)
        for bad in ({"soak_ms": 350}, {"window_ms": 200}, {"soak_ms": 1, "window_ms": 10}):
            with self.assertRaises(C.ContractError):
                C.validate_run({**run, **bad})


if __name__ == "__main__":
    unittest.main()
