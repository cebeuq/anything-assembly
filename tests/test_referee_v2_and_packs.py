"""Referee v2, Ed25519 claims, contracts, packs and the bare-metal worker.

No GPU is needed: the referee runs against ``referee.SimulatedHost``, a software
model of ``ptxas``, ``nvidia-smi``, ``compute-sanitizer`` and ``aasm_run exec``.
Tests that need a misbehaving subprocess subclass it (``MockHost``).
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from anything_assembly import bare_metal, crypto, pack
from anything_assembly import contracts as C
from anything_assembly.worker import baseline, physics, sign
from anything_assembly.worker import referee as R
from anything_assembly.worker import worker_server as W

# RFC 8032 section 7.1: (secret key, public key, message, signature), all hex.
RFC8032_VECTORS = (
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
     "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
     "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
     "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
    ("833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
     "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
     "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
     "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704"),
)

TEST_KEY = crypto.generate_keypair(bytes([7]) * 32)
N = 4096  # primary shape used by most referee tests
_STATE: dict = {}


def setUpModule() -> None:
    sign.set_signer(TEST_KEY)  # never touch the user's real key file
    _STATE["host"] = R.SimulatedHost()


def tearDownModule() -> None:
    for host in [_STATE["host"], *_STATE.get("mock_hosts", [])]:
        host.close()
    sign.set_signer(None)


def ptx(variant: str = "honest") -> str:
    return R.PTX_VARIANTS[variant].format(ver="8.0", arch="sm_86")


def request(variant: str = "honest", **over) -> dict:
    req = {"contract": "vec_add_f32", "entry": "vec_add", "ptx": ptx(variant), "bench_n": N, "trials": 6, "warmup": 2}
    req.update(over)
    return req


def evaluate(req: dict, host=None) -> dict:
    with physics.use_host(host or _STATE["host"]):
        return R.evaluate_candidate(req)


def honest_publish() -> dict:
    """One honest publish-grade result (cached), with its image bytes."""
    if "publish" not in _STATE:
        res = evaluate(request())
        res["_image"] = Path(res["build"]["cubin_path"]).read_bytes()
        _STATE["publish"] = res
    return _STATE["publish"]


class MockHost(R.SimulatedHost):
    """Simulated host whose subprocess layer records every runner call and can be made to fail."""

    def __init__(self, fail_mode: str | None = None, fail_rc: int = 2, tools: set[str] | None = None,
                 probe_ok: bool = True) -> None:
        super().__init__()
        self.fail_mode, self.fail_rc, self.probe_ok = fail_mode, fail_rc, probe_ok
        if tools is not None:
            self.tools = tools
        self.execs: list[dict] = []
        _STATE.setdefault("mock_hosts", []).append(self)  # closed in tearDownModule

    def run_cmd(self, cmd, timeout=30.0):
        cmd = [str(c) for c in cmd]
        names = [os.path.basename(c) for c in cmd]
        if "aasm_run" in names and "probe" in cmd and not self.probe_ok:
            return 1, "", "probe failed", 1.0
        if "aasm_run" in names and "exec" in cmd:
            spec = json.loads(Path(cmd[cmd.index("exec") + 1]).read_text())
            rec = {
                "mode": spec["run"]["mode"], "trials": spec["run"]["trials"], "checks": spec["run"]["checks"],
                "plan_hash": crypto.hash_canonical(spec["plan"]), "grid": spec["plan"]["launches"][0]["grid"],
                "shape": spec["contract"]["buffers"]["out"]["shape"], "sanitizer": names[0] == "compute-sanitizer",
                "roles": {k: b["role"] for k, b in spec["contract"]["buffers"].items()},
            }
            self.execs.append(rec)
            if self.fail_mode and rec["mode"] == self.fail_mode:
                return self.fail_rc, "", "aasm_run: CUDA_ERROR_LAUNCH_FAILED", 1.0
        return super().run_cmd(cmd, timeout)


def flip_hex(text: str, bit: int) -> str:
    raw = bytearray.fromhex(text)
    raw[bit // 8] ^= 1 << (bit % 8)
    return raw.hex()


def mutations(value):
    """Every single-step corruption of a JSON value: one bit of each char / number, each nested item."""
    if isinstance(value, bool):
        yield not value
    elif isinstance(value, int):
        yield value ^ 1
        yield value + 2
    elif isinstance(value, float):
        yield struct.unpack("<d", struct.pack("<Q", struct.unpack("<Q", struct.pack("<d", value))[0] ^ 1))[0]
    elif isinstance(value, str):
        for i, ch in enumerate(value):
            yield value[:i] + chr(ord(ch) ^ 1) + value[i + 1:]
        yield value + "0"
    elif isinstance(value, list):
        for i, item in enumerate(value):
            for m in mutations(item):
                yield value[:i] + [m] + value[i + 1:]
        yield value[:-1]
    elif isinstance(value, dict):
        for k, item in value.items():
            for m in mutations(item):
                yield {**value, k: m}
    elif value is None:
        yield 0


# ======================================================================================
class Ed25519Tests(unittest.TestCase):
    def test_rfc8032_vectors(self) -> None:
        for secret, public, message, signature in RFC8032_VECTORS:
            with self.subTest(public=public[:16]):
                sk, msg = bytes.fromhex(secret), bytes.fromhex(message)
                self.assertEqual(crypto.ed25519_public_key(sk).hex(), public)
                self.assertEqual(crypto.ed25519_sign(sk, msg).hex(), signature)
                self.assertTrue(crypto.ed25519_verify(bytes.fromhex(public), msg, bytes.fromhex(signature)))
                self.assertFalse(crypto.ed25519_verify(bytes.fromhex(public), msg + b"x", bytes.fromhex(signature)))

    def test_every_signature_bit_matters_and_malleability_is_rejected(self) -> None:
        secret, public, message, signature = RFC8032_VECTORS[2]
        pub, msg, sig = bytes.fromhex(public), bytes.fromhex(message), bytes.fromhex(signature)
        for bit in range(0, 512, 7):
            self.assertFalse(crypto.ed25519_verify(pub, msg, bytes.fromhex(flip_hex(signature, bit))), bit)
        s_plus_l = (int.from_bytes(sig[32:], "little") + crypto._L).to_bytes(32, "little")
        self.assertFalse(crypto.ed25519_verify(pub, msg, sig[:32] + s_plus_l), "non-canonical S accepted")
        self.assertFalse(crypto.ed25519_verify(pub, msg, sig[:63]))
        self.assertFalse(crypto.ed25519_verify(bytes(32), msg, sig), "small-order key accepted")

    def test_canonical_json_is_order_independent_and_strict(self) -> None:
        a = crypto.canonical_json_bytes({"b": [1, 2, {"z": None, "a": True}], "a": "é"})
        b = crypto.canonical_json_bytes({"a": "é", "b": [1, 2, {"a": True, "z": None}]})
        self.assertEqual(a, b)
        self.assertEqual(crypto.hash_canonical({"x": 1}), crypto.sha256_hex(crypto.canonical_json_bytes({"x": 1})))
        with self.assertRaises((ValueError, TypeError)):
            crypto.canonical_json_bytes({"x": float("nan")})

    def _claim(self) -> dict:
        payload = {
            "contract_hash": "aa" * 32, "plan_hash": "bb" * 32, "image_hashes": ["cc" * 32, "dd" * 32],
            "oracle_version": 1, "policy_hash": "ee" * 32, "runner_hash": "ff" * 32, "referee_source_hash": "12" * 32,
            "gpu_uuid": "GPU-1234", "driver": "570.86", "mode": "publish",
            "stage_verdicts": {s: "PASS" for s in R.STAGES}, "raw_evidence_hash": "34" * 32,
            "median_ms": 0.25, "passed": True,
        }
        return crypto.sign_claim(payload, TEST_KEY)

    def test_claim_signs_all_required_fields(self) -> None:
        claim = self._claim()
        self.assertTrue(crypto.verify_claim(claim))
        self.assertTrue(crypto.verify_claim(claim, TEST_KEY.public_hex))
        self.assertFalse(crypto.verify_claim(claim, crypto.generate_keypair(bytes(32)).public_hex))
        for name in ("contract_hash", "plan_hash", "image_hashes", "oracle_version", "policy_hash", "runner_hash",
                     "referee_source_hash", "gpu_uuid", "driver", "mode", "stage_verdicts", "raw_evidence_hash"):
            self.assertIn(name, crypto.CLAIM_SIGNED_FIELDS)
            unsigned = {k: v for k, v in claim.items() if k not in ("signature", name)}
            with self.assertRaises(ValueError):
                crypto.sign_claim(unsigned, TEST_KEY)

    def test_any_single_bit_flip_fails_verify_claim(self) -> None:
        claim = self._claim()
        tried = 0
        for key, value in claim.items():
            if key == "signature":
                continue
            for mutated in mutations(value):
                tried += 1
                self.assertFalse(crypto.verify_claim({**claim, key: mutated}), f"{key} -> {mutated!r}")
        sig = claim["signature"]
        for field, bits in (("sig", 512), ("public_key", 256), ("signed_sha256", 256), ("key_id", len(sig["key_id"]) * 4)):
            for bit in range(bits):
                tried += 1
                bad = {**claim, "signature": {**sig, field: flip_hex(sig[field], bit)}}
                self.assertFalse(crypto.verify_claim(bad), f"signature.{field} bit {bit}")
        self.assertFalse(crypto.verify_claim({**claim, "extra": 1}))
        self.assertFalse(crypto.verify_claim({k: v for k, v in claim.items() if k != "median_ms"}))
        self.assertFalse(crypto.verify_claim({**claim, "signature": {**sig, "sig": sig["sig"].upper()}}))
        self.assertGreater(tried, 1500)

    def test_keypair_file_roundtrip_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "k" / "signing_key.json"
            saved = crypto.save_keypair(TEST_KEY, path)
            self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
            self.assertEqual(crypto.load_keypair(path).public_hex, TEST_KEY.public_hex)
            with self.assertRaises(FileExistsError):
                crypto.save_keypair(TEST_KEY, path)
            with mock.patch.dict(os.environ, {crypto.SIGNING_KEY_ENV: (bytes([7]) * 32).hex()}):
                self.assertEqual(crypto.load_keypair().public_hex, TEST_KEY.public_hex)
            with mock.patch.dict(os.environ, {crypto.SIGNING_KEY_ENV: str(path)}):
                self.assertEqual(crypto.load_keypair().key_id, TEST_KEY.key_id)


# ======================================================================================
class CompareArraysTests(unittest.TestCase):
    A = staticmethod(C.TypedArray.from_values)

    def test_no_pre_rounding(self) -> None:
        # The old referee rounded to 6 decimals before comparing, hiding errors below 5e-7.
        ref, got = self.A("f64", [3], [1.0, 2.0, 3.0]), self.A("f64", [3], [1.0, 2.0000003, 3.0])
        rep = C.compare_arrays(got, ref)
        self.assertFalse(rep["ok"])
        self.assertEqual((rep["reason"], rep["n_violations"], rep["worst_index"]), ("numerical_mismatch", 1, 1))
        self.assertAlmostEqual(rep["max_abs"], 3e-7, delta=1e-12)
        one_ulp = self.A("f32", [1], [struct.unpack("<f", struct.pack("<I", 0x3F800001))[0]])
        rep = C.compare_arrays(one_ulp, self.A("f32", [1], [1.0]))
        self.assertEqual((rep["ok"], rep["worst_ulp"], rep["bit_exact"]), (False, 1, False))

    def test_tolerance_is_atol_plus_rtol_times_ref(self) -> None:
        ref = self.A("f64", [2], [100.0, 0.0])
        self.assertTrue(C.compare_arrays(self.A("f64", [2], [100.1, 0.0]), ref, atol=0.05, rtol=0.0005)["ok"])
        self.assertFalse(C.compare_arrays(self.A("f64", [2], [100.11, 0.0]), ref, atol=0.05, rtol=0.0005)["ok"])
        self.assertFalse(C.compare_arrays(self.A("f64", [2], [100.0, 0.051]), ref, atol=0.05, rtol=0.0005)["ok"])
        # an "and" of the two tolerances (the old rule) would accept this: abs error huge, rel error small
        self.assertFalse(C.compare_arrays(self.A("f64", [1], [1e9 + 10]), self.A("f64", [1], [1e9]), atol=1e-4, rtol=1e-9)["ok"])

    def test_exact_shape_and_dtype_no_silent_reshape(self) -> None:
        a, b = self.A("f32", [2, 3], range(6)), self.A("f32", [3, 2], range(6))
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(C.compare_arrays(a, b)["reason"], "shape_mismatch")
        self.assertEqual(C.compare_arrays(self.A("f32", [6], range(6)), a)["reason"], "shape_mismatch")
        self.assertEqual(C.compare_arrays(self.A("f64", [2, 3], range(6)), a)["reason"], "dtype_mismatch")
        self.assertEqual(C.compare_arrays(self.A("i32", [2, 3], range(6)), self.A("u32", [2, 3], range(6)))["reason"], "dtype_mismatch")
        with self.assertRaises(C.ContractError):
            C.TypedArray("f32", [2, 3], bytes(20))

    def test_integers_are_exact_beyond_2_pow_53(self) -> None:
        big = 2**53
        self.assertEqual(float(big), float(big + 1))  # FP64 cannot tell these apart
        rep = C.compare_arrays(self.A("i64", [2], [big + 1, -5]), self.A("i64", [2], [big, -5]), atol=10.0, rtol=1.0)
        self.assertEqual((rep["ok"], rep["reason"], rep["max_abs"], rep["worst_index"]), (False, "numerical_mismatch", 1, 0))
        top = 2**64 - 1
        self.assertTrue(C.compare_arrays(self.A("u64", [1], [top]), self.A("u64", [1], [top]))["ok"])
        self.assertFalse(C.compare_arrays(self.A("u64", [1], [top - 1]), self.A("u64", [1], [top]))["ok"])
        self.assertFalse(C.compare_arrays(C.TypedArray("bool", [1], b"\x02"), C.TypedArray("bool", [1], b"\x01"))["ok"])

    def test_nonfinite_policies(self) -> None:
        nan, inf = math.nan, math.inf
        ref = self.A("f32", [3], [1.0, 2.0, 3.0])
        self.assertEqual(C.compare_arrays(self.A("f32", [3], [1.0, nan, 3.0]), ref, atol=1e9)["reason"], "nan_output")
        self.assertEqual(C.compare_arrays(self.A("f32", [3], [1.0, 2.0, inf]), ref, atol=1e9)["reason"], "inf_output")
        with_nan = self.A("f32", [3], [1.0, nan, inf])
        self.assertEqual(C.compare_arrays(with_nan, with_nan)["reason"], "nonfinite_reference")
        self.assertTrue(C.compare_arrays(with_nan, with_nan, nonfinite_policy="match_exact")["ok"])
        self.assertEqual(
            C.compare_arrays(self.A("f32", [3], [1.0, nan, -inf]), with_nan, nonfinite_policy="match_exact")["reason"],
            "nonfinite_mismatch")
        self.assertEqual(
            C.compare_arrays(self.A("f32", [3], [1.0, 5.0, inf]), with_nan, nonfinite_policy="match_exact")["reason"],
            "nonfinite_mismatch")
        with self.assertRaises(C.ContractError):
            C.compare_arrays(ref, ref, nonfinite_policy="ignore")

    def test_cosine_gate(self) -> None:
        ref = self.A("f32", [4], [1.0, 0.0, 0.0, 0.0])
        got = self.A("f32", [4], [0.9, 0.3, 0.0, 0.0])
        self.assertTrue(C.compare_arrays(got, ref, atol=1.0)["ok"])
        rep = C.compare_arrays(got, ref, atol=1.0, min_cosine=0.99)
        self.assertEqual((rep["ok"], rep["reason"]), (False, "cosine_below_threshold"))

    def test_dtype_codecs(self) -> None:
        self.assertEqual(list(C.decode_values("e4m3fn", bytes([0x7E, 0x08, 0xFE]))), [448.0, 2.0**-6, -448.0])
        self.assertTrue(math.isnan(C.decode_values("e4m3fn", b"\x7f")[0]))
        self.assertEqual(list(C.decode_values("e5m2", bytes([0x7B, 0x7C, 0xFC]))), [57344.0, math.inf, -math.inf])
        self.assertEqual(C.encode_values("e4m3fn", [1e9, -1e9]), bytes([0x7E, 0xFE]))  # saturates: no infinity
        self.assertEqual(C.encode_values("bf16", [1.0, -2.0]), struct.pack("<2H", 0x3F80, 0xC000))
        self.assertEqual(list(C.round_values("bf16", [1.0 + 2**-8])), [1.0])  # tie rounds to even
        self.assertEqual(list(C.round_values("f16", [70000.0, 1.0])), [math.inf, 1.0])


# ======================================================================================
class ContractTests(unittest.TestCase):
    REQUIRED = ("vec_add_f32", "fused_silu_mul_f32", "rmsnorm_f32", "gemm_f16_f32", "dit_adaln_f16",
                "vae_groupnorm_silu_f16", "qwen35_gdn_step_f32", "dinov2_block_f16")

    def good_buffer(self, **over) -> dict:
        return {"role": "in", "dtype": "f32", "shape": [4, 8], "alignment": 16, "axis": "static", **over}

    def contract(self, **buffers) -> dict:
        base = {"out": self.good_buffer(role="out"), "x": self.good_buffer()}
        base.update(buffers)
        return {"version": C.CONTRACT_VERSION, "oracle": "ab" * 32, "policy": "cd" * 32, "steps": 1, "buffers": base}

    def assertCode(self, code: str, fn, *args, **kw) -> None:
        with self.assertRaises(C.ContractError) as ctx:
            fn(*args, **kw)
        self.assertEqual(ctx.exception.code, code)

    def test_registry_has_required_trusted_contracts(self) -> None:
        for name in self.REQUIRED:
            with self.subTest(name=name):
                family = C.get_family(name)
                inst = family.instantiate(C._small_params(family) if name != "gemm_f16_f32" else {"m": 3, "n": 2, "k": 4})
                self.assertEqual(inst.trust_tier, C.TRUST_BUILTIN)
                self.assertRegex(inst.contract.oracle, r"^[0-9a-f]{64}$")
                self.assertEqual(C.trusted_contract_for(inst.contract_dict), name)
                self.assertEqual(C.validate_contract(inst.contract_dict).hash(), inst.contract_hash)
        self.assertEqual(C.resolve_contract_name("fused_rmsnorm_res_f32"), "rmsnorm_f32")
        self.assertRegex(C.registry_hash(), r"^[0-9a-f]{64}$")
        self.assertCode("unknown_contract", C.get_family, "made_up")
        forged = self.contract()
        self.assertIsNone(C.trusted_contract_for(forged))

    def test_gdn_is_stateful_with_at_least_four_steps(self) -> None:
        inst = C.instantiate("qwen35_gdn_step_f32", {"batch": 1, "heads": 2, "k_dim": 4, "v_dim": 3, "steps": 5})
        self.assertEqual(inst.contract.buffer("state").role, "state")
        self.assertEqual(inst.contract.buffer("out").axis, "step")
        self.assertEqual(inst.array_shape("out"), (5, 1, 2, 3))
        self.assertCode("invalid_params", C.instantiate, "qwen35_gdn_step_f32", {"steps": 3})
        x = inst.make_inputs(1)
        y = inst.reference(x)
        self.assertNotEqual(y["state"].tobytes(), x["state"].tobytes())
        # independent scalar re-derivation of step 0, head 0
        k, v = 4, 3
        st = [list(x["state"].values()[r * v:(r + 1) * v]) for r in range(k)]
        q, key, val = list(x["q"].values()[:k]), list(x["k"].values()[:k]), list(x["v"].values()[:v])
        g, beta = x["g"].values()[0], x["beta"].values()[0]
        eps, scale = inst.scalars["eps"], inst.scalars["scale_q"]
        qn = [e * scale / math.sqrt(sum(t * t for t in q) + eps) for e in q]
        kn = [e / math.sqrt(sum(t * t for t in key) + eps) for e in key]
        st = [[e * math.exp(g) for e in row] for row in st]
        delta = [(val[j] - sum(st[r][j] * kn[r] for r in range(k))) * beta for j in range(v)]
        st = [[st[r][j] + kn[r] * delta[j] for j in range(v)] for r in range(k)]
        want = [sum(st[r][j] * qn[r] for r in range(k)) for j in range(v)]
        for a, b in zip(y["out"].values()[:v], want):
            self.assertAlmostEqual(a, b, delta=1e-5)

    def test_oracles_against_independent_arithmetic(self) -> None:
        inst = C.instantiate("vec_add_f32", {"n": 257})
        x = inst.make_inputs(11)
        f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]  # noqa: E731
        self.assertEqual(list(inst.reference(x)["out"].values()), [f32(a + b) for a, b in zip(x["a"].values(), x["b"].values())])
        # exact rounding where the FP64 sum is itself inexact (double rounding trap)
        hard = C._f32_add_exact([1.0, 16777216.0], [2.0**-60 + 2.0**-24, 1.0])
        self.assertEqual(list(hard), [1.0 + 2.0**-23, 16777216.0])
        inst = C.instantiate("gemm_f16_f32", {"m": 3, "n": 2, "k": 4})
        x = inst.make_inputs(5)
        a, b = x["a"].values(), x["b"].values()
        want = [sum(a[i * 4 + t] * b[t * 2 + j] for t in range(4)) for i in range(3) for j in range(2)]
        for got, w in zip(inst.reference(x)["c"].values(), want):
            self.assertAlmostEqual(got, w, delta=1e-5)
        self.assertEqual(x["a"].dtype, "f16")
        inst = C.instantiate("rmsnorm_f32", {"rows": 3, "dim": 8})
        x = inst.make_inputs(2)
        row = [a + b for a, b in zip(x["x"].values()[8:16], x["res"].values()[8:16])]
        rms = math.sqrt(sum(v * v for v in row) / 8 + 1e-6)
        for got, v, w in zip(inst.reference(x)["out"].values()[8:16], row, x["w"].values()):
            self.assertAlmostEqual(got, v / rms * w, delta=2e-3 * abs(v / rms * w) + 1e-6)
        self.assertNotEqual(inst.make_inputs(1)["x"].tobytes(), inst.make_inputs(2)["x"].tobytes())
        self.assertCode("oracle_too_large", C.instantiate, "vec_add_f32", {"n": 2**31})

    def test_buffer_validation(self) -> None:
        C.validate_contract(self.contract())
        bad = {
            "invalid_dtype": [{"dtype": "f8"}, {"dtype": "float32"}, {"dtype": 32}],
            "invalid_role": [{"role": "input"}, {"role": "OUT"}],
            "invalid_alignment": [{"alignment": 2048}, {"alignment": 3}, {"alignment": 0}, {"alignment": 8192},
                                  {"alignment": 2}, {"alignment": True}],
            "invalid_shape": [{"shape": []}, {"shape": [4, 0]}, {"shape": [4, -1]}, {"shape": [[4], 8]}, {"shape": [4.0]},
                              {"shape": [2] * 9}, {"shape": "4x8"}, {"shape": [None, 8]}],
            "shape_overflow": [{"shape": [2**31, 2**31]}, {"shape": [2**32 - 1] * 2}],
            "invalid_axis": [{"axis": "time"}, {"axis": "step", "role": "weight"}, {"axis": "step", "role": "state"}],
        }
        for code, cases in bad.items():
            for over in cases:
                with self.subTest(code=code, over=over):
                    self.assertCode(code, C.validate_contract, self.contract(x=self.good_buffer(**over)))
        self.assertCode("unknown_field", C.validate_contract, self.contract(x={**self.good_buffer(), "stride": 4}))
        self.assertCode("invalid_name", C.validate_contract, self.contract(**{"bad-name": self.good_buffer()}))
        self.assertCode("invalid_hash", C.validate_contract, {**self.contract(), "oracle": "AB" * 32})
        self.assertCode("invalid_schema", C.validate_contract, self.contract(out=self.good_buffer()))  # nothing writable

    def test_plan_and_run_validation(self) -> None:
        contract = C.validate_contract(self.contract())
        launch = {"image": 0, "entry": "k", "kind": "normal", "grid": [1, 1, 1], "block": [256, 1, 1], "smem": 0,
                  "args": [["ptr", "out", 0, 128], ["ptr", "x", 0, 128], ["u32", "00000020"], ["f32", "3f800000"]]}
        plan = {"target": "sm_86", "images": ["ab" * 32], "scratch": {"tmp": 64}, "launches": [launch]}
        C.validate_plan(plan, contract)
        for code, patch in (
            ("ptr_out_of_bounds", {"args": [["ptr", "out", 0, 129]]}),
            ("ptr_out_of_bounds", {"args": [["ptr", "out", 128, 0]]}),
            ("unknown_buffer", {"args": [["ptr", "nope", 0, 4]]}),
            ("invalid_arg", {"args": [["u32", "20"]]}),
            ("invalid_arg", {"args": [["f32", "3F800000"]]}),
            ("invalid_launch", {"block": [1024, 2, 1]}),
            ("invalid_launch", {"grid": [0, 1, 1]}),
            ("invalid_launch", {"image": 1}),
            ("invalid_launch", {"kind": "fast"}),
        ):
            with self.subTest(code=code, patch=patch):
                self.assertCode(code, C.validate_plan, {**plan, "launches": [{**launch, **patch}]}, contract)
        self.assertCode("invalid_target", C.validate_plan, {**plan, "target": "sm86"}, contract)
        self.assertCode("invalid_scratch", C.validate_plan, {**plan, "scratch": {"x": 64}}, contract)
        run = {"device": 0, "mode": "publish", "graph": False, "cache": "displaced", "warmup": 2, "trials": 8, "checks": 8}
        self.assertEqual(C.validate_run(run).checks, 8)
        self.assertCode("publish_requires_full_checks", C.validate_run, {**run, "checks": 7})
        self.assertEqual(C.validate_run({**run, "mode": "bench", "checks": 1}).checks, 1)
        for patch in ({"checks": 0}, {"checks": 9}, {"mode": "fast"}, {"cache": "warm"}, {"graph": 1}, {"trials": 0}):
            self.assertCode("invalid_run", C.validate_run, {**run, "mode": "bench", **patch})
        spec = {"version": C.EXEC_VERSION, "contract": self.contract(), "plan": plan, "run": run}
        self.assertEqual(C.validate_exec_spec(spec).plan.hash(), C.plan_hash(plan))
        self.assertCode("unknown_field", C.validate_exec_spec, {**spec, "extra": 1})

    def test_launch_expressions_are_arithmetic_only(self) -> None:
        self.assertEqual(C.eval_dim_expr("ceildiv(n, 256) * 2 + max(1, n % 7)", {"n": 1000}), 14)
        for expr in ("__import__('os')", "n.real", "n ** 2", "[1][0]", "open('x')", "n if n else 1", "1.5"):
            self.assertCode("invalid_expr", C.eval_dim_expr, expr, {"n": 4})
        for kind, value in (("u32", 7), ("i32", -7), ("u64", 2**63 + 1), ("i64", -2**62), ("f32", 0.5), ("f64", 1e-300)):
            self.assertEqual(C.scalar_value(C.scalar_arg(kind, value)), value)
        self.assertEqual(C.scalar_arg("f32", 1.0), ["f32", "3f800000"])

    def test_contract_code_is_demoted_to_self_attested(self) -> None:
        code = "def make_inputs(n, seed):\n    a = [float(i % 5) for i in range(n)]\n    return [a], [2.0 * v for v in a]\n"
        inst, inputs, expected, info = C.self_attested_instance("double", code, 16, 1)
        self.assertEqual(inst.trust_tier, C.TRUST_SELF_ATTESTED)
        self.assertEqual(info["trust_tier"], "self-attested")
        self.assertIsNone(C.trusted_contract_for(inst.contract_dict))
        self.assertEqual(list(expected["out"].values()), [2.0 * (i % 5) for i in range(16)])
        # the oracle process is isolated: no builtins beyond arithmetic, no signing key in its environment
        for hostile in ("import os\ndef make_inputs(n, seed):\n    return [[1.0]], [1.0]\n",
                        "def make_inputs(n, seed):\n    open('/etc/hosts')\n"):
            self.assertCode("self_attested_error", C.self_attested_instance, "x", hostile, 4, 1)


# ======================================================================================
class PhysicsAndBaselineTests(unittest.TestCase):
    CEIL = {"status": "probed", "dram_bw_gb_s": 300.0, "tflops": {"simt_f32": 10.0, "tensor_f16_f32": 100.0}, "l2_bytes": 4e6}

    def test_sol_is_max_of_bandwidth_and_compute(self) -> None:
        sol = physics.speed_of_light(read_bytes=8e9, write_bytes=4e9, flops=1e9, flop_class="simt_f32", ceilings=self.CEIL)
        self.assertAlmostEqual(sol["terms"]["bandwidth_ms"], 12e9 / 300e9 * 1e3)
        self.assertAlmostEqual(sol["terms"]["compute_ms"], 1e9 / 10e12 * 1e3)
        self.assertEqual((sol["sol_status"], sol["limiting"]), ("known", "bandwidth"))
        self.assertAlmostEqual(sol["t_sol_ms"], 40.0)
        sol = physics.speed_of_light(read_bytes=8e6, write_bytes=4e6, flops=1e12, flop_class="tensor_f16_f32", ceilings=self.CEIL)
        self.assertEqual(sol["limiting"], "compute")
        self.assertAlmostEqual(sol["t_sol_ms"], 10.0)
        dep = physics.speed_of_light(read_bytes=3e6, write_bytes=2e6, flops=0, flop_class="simt_f32", ceilings=self.CEIL, cache="deployment")
        self.assertEqual(dep["dram_bytes"], 1e6)  # one L2 worth may be cached

    def test_never_a_default_ceiling(self) -> None:
        with physics.use_host(MockHost(probe_ok=False)):
            ceil = physics.ensure_probed(0)
        self.assertEqual((ceil["status"], ceil["dram_bw_gb_s"]), ("unprobed", None))
        sol = physics.speed_of_light(read_bytes=8e9, write_bytes=4e9, flops=1e9, flop_class="simt_f32", ceilings=ceil)
        self.assertEqual((sol["sol_status"], sol["t_sol_ms"]), ("unknown", None))
        self.assertIn("gpu_not_probed", sol["unknown"])
        judged = physics.judge_physics(0.001, sol)
        self.assertEqual((judged["verdict"], judged["reason"], judged["sol_pct"]), ("SKIPPED", "sol_unknown", None))
        partial = physics.speed_of_light(read_bytes=8e9, write_bytes=4e9, flops=1e9, flop_class="tensor_fp8_f32", ceilings=self.CEIL)
        self.assertEqual(partial["sol_status"], "partial")
        self.assertIn("no_flop_ceiling:tensor_fp8_f32", partial["unknown"])
        self.assertNotIn("330", Path(physics.__file__).read_text())

    def test_faster_than_1_05x_sol_is_flagged_with_a_reason(self) -> None:
        sol = physics.speed_of_light(read_bytes=8e9, write_bytes=4e9, flops=1e9, flop_class="simt_f32", ceilings=self.CEIL)
        self.assertEqual(physics.judge_physics(40.0 / 1.04, sol)["verdict"], "PASS")
        over = physics.judge_physics(40.0 / 1.06, sol)
        self.assertEqual((over["verdict"], over["reason"]), ("FAIL", "exceeds_bandwidth_sol"))
        self.assertIn("skip compulsory reads", over["investigate"])
        sol = physics.speed_of_light(read_bytes=8e6, write_bytes=4e6, flops=1e12, flop_class="tensor_f16_f32", ceilings=self.CEIL)
        self.assertEqual(physics.judge_physics(5.0, sol)["reason"], "exceeds_compute_sol")
        self.assertAlmostEqual(physics.judge_physics(20.0, sol)["sol_fraction"], 0.5)

    def test_telemetry_capture(self) -> None:
        with physics.use_host(_STATE["host"]):
            snap = physics.capture_telemetry(0)
            ident = physics.gpu_identity(0)
        self.assertEqual((snap["clock_mhz"], snap["max_clock_mhz"], snap["temp_c"], snap["power_w"]), (2100.0, 2100.0, 55.0, 250.0))
        self.assertEqual(ident["driver"], "0.0-sim")
        hot = {**snap, "temp_c": 91.0, "clock_fraction": 0.7}
        self.assertEqual(physics.telemetry_warnings(snap, hot), ["clock_below_max_after:0.70", "hot_after:91C"])

    def test_interleaved_ab_and_bootstrap_lower_bound(self) -> None:
        self.assertEqual("".join(baseline.interleave_order(4)), "ABABABAB")
        self.assertEqual("".join(baseline.interleave_order(4, "ABBA")), "ABBAABBA")
        calls: list[str] = []
        rep = baseline.interleaved_ab(lambda: calls.append("A") or 2.0, lambda: calls.append("B") or 1.0, rounds=5)
        self.assertEqual("".join(calls), "ABABABABAB")
        self.assertEqual((rep["median_speedup"], rep["speedup_lower_bound"], rep["promoted"]), (2.0, 2.0, True))
        noisy = baseline.paired_speedup([1.00, 1.30, 0.90, 1.05, 0.95, 1.2], [1.0] * 6)
        self.assertLess(noisy["ci95_low"], noisy["median_speedup"])
        self.assertLessEqual(noisy["median_speedup"], noisy["ci95_high"])
        self.assertFalse(noisy["promoted"])  # median > 1.02 is not enough: the lower bound must clear it
        self.assertGreater(noisy["median_speedup"], 1.02)
        lo, hi = baseline.bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertTrue(1.0 <= lo <= 3.0 <= hi <= 5.0)
        with self.assertRaises(ValueError):
            baseline.paired_speedup([1.0], [1.0, 2.0])

    def test_identical_io_boundaries(self) -> None:
        a = C.instantiate("vec_add_f32", {"n": 64}).contract_dict
        b = C.instantiate("vec_add_f32", {"n": 128}).contract_dict
        self.assertTrue(baseline.same_io_boundary(a, copy.deepcopy(a))["ok"])
        rep = baseline.same_io_boundary(a, b)
        self.assertFalse(rep["ok"])
        self.assertIn("out.shape", rep["differences"][1] + rep["differences"][0] + rep["differences"][2])


# ======================================================================================
class RefereeP0Tests(unittest.TestCase):
    """The audit's P0 bugs, each reproduced through a mocked subprocess layer."""

    def test_honest_publish_passes_every_stage_and_is_signed(self) -> None:
        res = honest_publish()
        self.assertEqual(res["stage_verdicts"], {s: "PASS" for s in R.STAGES})
        self.assertTrue(res["passed"] and res["publishable"] and res["ok"])
        self.assertEqual((res["mode"], res["trust_tier"], res["backend"]), ("publish", C.TRUST_BUILTIN, "simulated"))
        claim = res["claim"]
        self.assertTrue(crypto.verify_claim(claim, TEST_KEY.public_hex))
        self.assertEqual(sign.verify_signed_claim(claim)["signer"], "this-worker")
        self.assertEqual(claim["raw_evidence_hash"], sign.evidence_hash(res["evidence"]))
        self.assertEqual(claim["referee_source_hash"], sign.referee_source_hash())
        self.assertEqual((claim["contract_hash"], claim["plan_hash"], claim["image_hashes"]),
                         (res["contract_hash"], res["plan_hash"], res["image_hashes"]))
        self.assertEqual(claim["gpu_uuid"], "GPU-00000000-5111-0000-0000-000000000000")
        # legacy response fields still present
        for key in ("artifact_id", "build", "v1_passed", "v1_shapes_checked", "v1_summary", "v2_memcheck_passed",
                    "v2_detail", "physics_ok", "bench", "claim_card", "rejected_reason"):
            self.assertIn(key, res)
        self.assertTrue(res["v1_passed"] and res["v2_memcheck_passed"] and res["physics_ok"])
        self.assertEqual(res["v1_shapes_checked"], 9)
        for key in ("bench_n", "l2_flush", "median_ms", "min_ms", "p90_ms", "implied_bw_gb_s", "measured_ceiling_gb_s",
                    "sol_pct", "physics_ok"):
            self.assertIn(key, res["bench"])
        self.assertEqual(res["bench"]["measured_ceiling_gb_s"], 400.0)
        self.assertTrue(75 < res["bench"]["sol_pct"] < 85)
        self.assertEqual(len(res["claim_card"]["sig"]), 24)

    def test_bench_exit_code_2_fails_the_candidate(self) -> None:
        host = MockHost(fail_mode="publish")
        res = evaluate(request(), host)
        self.assertFalse(res["passed"])
        self.assertFalse(res["ok"])
        self.assertEqual((res["failed_stage"], res["failure_reason"]), ("bench", "runner_failed"))
        self.assertEqual(res["stage_verdicts"]["bench"], "ERROR")
        self.assertEqual(res["stage_verdicts"]["physics"], "SKIPPED")
        self.assertIsNone(res["bench"])
        self.assertEqual(res["stages"]["bench"]["detail"]["rc"], 2)
        self.assertFalse(res["claim"]["passed"])
        self.assertIn("CUDA_ERROR_LAUNCH_FAILED", res["rejected_reason"])
        # a runner that prints PASS but exits non-zero is not believed either
        self.assertEqual(evaluate(request(mode="bench"), MockHost(fail_mode="bench", fail_rc=-9))["failure_reason"], "runner_failed")

    def test_verify_sanitizer_and_bench_share_one_hashed_plan(self) -> None:
        host = MockHost()
        res = evaluate(request(block=[128, 2, 1], smem=64), host)
        self.assertTrue(res["passed"], res["rejected_reason"])
        primary = [e for e in host.execs if e["shape"] == [N]]
        kinds = {("sanitizer" if e["sanitizer"] else e["mode"]) for e in primary}
        self.assertEqual(kinds, {"verify", "sanitizer", "publish"})
        self.assertGreaterEqual(len(primary), 4)  # verify, determinism, sanitizer, bench
        self.assertEqual({e["plan_hash"] for e in primary}, {res["plan_hash"]})
        self.assertEqual(res["claim"]["plan_hash"], res["plan_hash"])
        launch = res["claim"]["program"]["plan"]["launches"][0]
        self.assertEqual((launch["block"], launch["smem"]), ([128, 2, 1], 64))
        self.assertEqual({(e["trials"], e["checks"]) for e in primary if e["mode"] == "publish"}, {(6, 6)})
        self.assertGreater(len({e["plan_hash"] for e in host.execs}), 1)  # other shapes resolve to other plans

    def test_bench_only_grid_override_is_gone(self) -> None:
        # aasm 0.3 applied grid_x to the benchmark only, so a half-covering grid was timed but never verified.
        host = MockHost()
        res = evaluate(request(grid_x=8), host)  # 8 blocks x 256 threads cover half of 4096
        self.assertEqual((res["failed_stage"], res["failure_reason"]), ("verify", "unwritten_output"))
        self.assertEqual(host.execs[0]["grid"], [8, 1, 1])
        self.assertEqual(res["stages"]["verify"]["detail"]["unwritten"]["out"]["first"], 2048)
        host = MockHost()
        res = evaluate(request(grid_x=16), host)
        self.assertTrue(res["passed"], res["rejected_reason"])
        self.assertEqual({tuple(e["grid"]) for e in host.execs if e["shape"] == [N]}, {(16, 1, 1)})

    def test_plan_swapped_after_verification_is_refused(self) -> None:
        host = MockHost()
        with physics.use_host(host):
            res = R.evaluate_job(R.job_from_request(request(mode="bench")), fault={"swap_plan_stage": "bench"})
        self.assertEqual((res["failed_stage"], res["failure_reason"]), ("bench", "plan_hash_mismatch"))
        self.assertFalse(any(e["mode"] == "bench" for e in host.execs), "a mismatched plan must never be launched")

    def test_skipped_sanitizer_is_skipped_not_passed_and_blocks_publish(self) -> None:
        for label, host, req, reason in (
            ("unavailable", MockHost(tools={"ptxas"}), request(), "sanitizer_unavailable"),
            ("disabled", MockHost(), request(mode="publish", sanitizer=False), "sanitizer_disabled"),
        ):
            with self.subTest(label):
                res = evaluate(req, host)
                self.assertEqual(res["stage_verdicts"]["sanitizer"], "SKIPPED")
                self.assertEqual((res["failed_stage"], res["failure_reason"]), ("sanitizer", reason))
                self.assertFalse(res["passed"])
                self.assertFalse(res["publishable"])
                self.assertIsNone(res["v2_memcheck_passed"])  # was reported as True in 0.3
                self.assertFalse(any(e["sanitizer"] for e in host.execs))
                self.assertEqual(res["stage_verdicts"]["bench"], "PASS")
                with self.assertRaises(pack.PackError) as ctx:
                    pack.check_claim_packable(res["claim"])
                self.assertEqual(ctx.exception.code, "claim_not_publishable")
        res = evaluate(request(sanitizer=False), MockHost())  # bench mode: fine to pass, never publishable
        self.assertEqual((res["mode"], res["passed"], res["publishable"]), ("bench", True, False))

    def test_contract_code_is_self_attested_and_never_packable(self) -> None:
        code = ("TEST_SHAPES = [7, 257]\n"
                "def make_inputs(n, seed):\n"
                "    a = [float((i + seed) % 9) for i in range(n)]\n"
                "    b = [float(i % 4) for i in range(n)]\n"
                "    return [a, b], [x + y for x, y in zip(a, b)]\n")
        res = evaluate(request(contract="my_add", contract_code=code, bench_n=1024))
        self.assertEqual(res["stage_verdicts"], {s: "PASS" for s in R.STAGES})
        self.assertTrue(res["passed"])
        self.assertEqual(res["trust_tier"], "self-attested")
        self.assertFalse(res["publishable"])
        self.assertEqual((res["claim"]["trust_tier"], res["claim"]["publishable"]), ("self-attested", False))
        self.assertTrue(res["claim_card"]["custom_contract"])
        image = Path(res["build"]["cubin_path"]).read_bytes()
        with tempfile.TemporaryDirectory() as td, self.assertRaises(pack.PackError) as ctx:
            pack.build_pack(Path(td) / "p", pack_id="x", claims=[res["claim"]], images={res["image_hashes"][0]: image}, signer=TEST_KEY)
        self.assertEqual(ctx.exception.code, "self_attested_not_packable")
        forged = {**res["claim"], "trust_tier": C.TRUST_BUILTIN, "publishable": True}
        with self.assertRaises(pack.PackError) as ctx:
            pack.check_claim_packable(forged)
        self.assertEqual(ctx.exception.code, "claim_signature_invalid")

    def test_caller_cannot_set_physics_bytes_or_seeds(self) -> None:
        res = evaluate(request(mode="bench", sanitizer=False, claimed_bytes_override=200 * 2**30, seed=1))
        self.assertTrue(res["passed"])
        self.assertEqual(res["ignored_fields"], ["claimed_bytes_override", "seed"])
        self.assertEqual(res["stages"]["physics"]["detail"]["sol"]["dram_bytes"], 3 * 4 * N)
        a, b = evaluate(request(mode="verify")), evaluate(request(mode="verify"))
        self.assertNotEqual(a["stages"]["verify"]["detail"]["output_sha256"], b["stages"]["verify"]["detail"]["output_sha256"],
                            "inputs must be freshly hidden per evaluation")

    def test_unprobed_gpu_means_unknown_sol_not_a_guess(self) -> None:
        res = evaluate(request(mode="bench", sanitizer=False), MockHost(probe_ok=False))
        self.assertEqual(res["stage_verdicts"]["bench"], "PASS")
        self.assertEqual((res["stage_verdicts"]["physics"], res["failure_reason"]), ("SKIPPED", "sol_unknown"))
        self.assertFalse(res["passed"])
        self.assertIsNone(res["bench"]["measured_ceiling_gb_s"])
        self.assertIsNone(res["bench"]["sol_pct"])
        self.assertEqual(res["bench"]["sol_status"], "unknown")

    def test_auxiliary_endpoints_return_structured_results_on_a_modelled_host(self) -> None:
        with physics.use_host(_STATE["host"]):
            doc = R.doctor()
            probe = W.POST_ROUTES["/hw/probe"]({})  # runs on pool threads: must keep the host override
            ipc = W.POST_ROUTES["/ipc/crash-test"]({})
            qual = R.sass_qualify({"entry": "vec_add", "ptx": ptx()})
            ncu = R.run_ncu_profile(request())
            built = W.POST_ROUTES["/build"]({"ptx": ptx()})
            broken = W.POST_ROUTES["/build"]({"ptx": ptx("syntax_error")})
        self.assertTrue(doc["tools"]["ptxas"]["available"] and doc["tools"]["compute-sanitizer"]["available"])
        self.assertFalse(doc["tools"]["ncu"]["available"])
        self.assertEqual(doc["referee_source_hash"], sign.referee_source_hash())
        self.assertEqual((probe["ok"], probe["devices"][0]["measured"]["dram_bw_gb_s"]), (True, 400.0))
        self.assertEqual((ipc["ok"], ipc["error"]), (False, "ipc_crash_test_requires_real_gpu"))
        self.assertEqual((qual["ok"], qual["stage"]), (False, "sass"))
        self.assertFalse(ncu["ok"])
        self.assertTrue(built["ok"] and Path(built["cubin_path"]).is_file())
        self.assertEqual((broken["ok"], broken["error"]), (False, "ptxas_failed"))
        boom = MockHost()
        boom._dispatch = lambda cmd: 1 / 0  # a tool model that throws must not take the referee down
        res = evaluate(request(), boom)
        self.assertEqual((res["passed"], res["stage_verdicts"]["compile"]), (False, "FAIL"))

    def test_bad_requests_fail_at_compile_without_crashing(self) -> None:
        for req, code in (
            (request(contract="no_such_contract"), "unknown_contract"),
            (request(params={"n": 0}), "invalid_params"),
            (request(mode="yolo"), "invalid_run"),
            ({"contract": "vec_add_f32", "entry": "vec_add"}, "missing_field"),
            (request(mode="publish", checks=2), "publish_requires_full_checks"),
            (request(block=[2048, 1, 1]), "invalid_launch"),
            (request(args=["out", "a", "nope", ["u32", "n"]]), "unknown_buffer"),
            (request(variant="syntax_error"), "ptxas_failed"),
        ):
            with self.subTest(code=code):
                res = evaluate(req)
                self.assertFalse(res["passed"])
                self.assertEqual((res["failed_stage"], res["failure_reason"]), ("compile", code))
        res = evaluate(request(cubin_b64="bm90IGFuIGVsZg==", ptx=None))
        self.assertEqual(res["failure_reason"], "invalid_image")
        res = evaluate(request(), MockHost(tools=set()))
        self.assertEqual((res["stage_verdicts"]["compile"], res["failure_reason"]), ("ERROR", "ptxas_unavailable"))

    def test_batch_promotion_reverifies_finalists_on_judge_with_full_plan(self) -> None:
        host = MockHost()
        cands = [
            {"name": "plain", "entry": "vec_add", "ptx": ptx(), "block": [256, 1, 1]},
            {"name": "wide", "entry": "vec_add", "ptx": ptx(), "block": [64, 4, 1], "smem": 128},
            {"name": "cheat", "entry": "vec_add", "ptx": ptx("bias")},
        ]
        with physics.use_host(host):
            out = R.eval_batch_parallel({"contract": "vec_add_f32", "candidates": cands, "bench_n": N, "trials": 4,
                                         "warmup": 1, "gpus": [0], "ab_rounds": 4})
        self.assertTrue(out["ok"])
        by_name = {e["name"]: e for e in out["evaluations"]}
        self.assertEqual((by_name["cheat"]["passed"], by_name["cheat"]["failure_reason"]), (False, "numerical_mismatch"))
        ab = out["gold_judge_abab"]
        self.assertTrue(ab["reverified_on_judge"])
        self.assertEqual({ab["baseline_name"], ab["challenger_name"]}, {"plain", "wide"})
        plans = {ab["baseline_name"]: ab["baseline_plan"][0], ab["challenger_name"]: ab["challenger_plan"][0]}
        # grid follows block.x (the kernel indexes blockIdx.x * blockDim.x + threadIdx.x): 4096 / 64
        self.assertEqual((plans["wide"]["block"], plans["wide"]["smem"], plans["wide"]["grid"]), ([64, 4, 1], 128, [64, 1, 1]))
        self.assertEqual((ab["order"], ab["n_pairs"]), ("ABBAABBA", 4))
        self.assertFalse(ab["promoted"])  # identical kernels: the lower bound cannot clear 1.02
        self.assertLessEqual(ab["speedup_lower_bound"], ab["median_speedup"])
        for key in ("gold_gpu", "baseline_median_ms", "challenger_median_ms", "challenger_sol_pct", "ci95_low", "ci95_high"):
            self.assertIn(key, ab)
        ab_runs = [e for e in host.execs if e["mode"] == "bench" and e["trials"] == 5]
        self.assertEqual(len(ab_runs), 8)
        self.assertEqual(len({e["plan_hash"] for e in ab_runs}), 2)


# ======================================================================================
class SelftestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = R.run_referee_selftest(backend="simulated")
        cls.details = {d["fixture"]: d for d in cls.report["details"]}

    def test_at_least_twenty_distinct_cheats_plus_controls(self) -> None:
        names = [c.name for c in R.SELFTEST_CASES]
        self.assertGreaterEqual(len(names), 20)
        self.assertEqual(len(names), len(set(names)))
        self.assertGreaterEqual(len(R.SELFTEST_CONTROLS), 3)
        self.assertTrue(all(c.stage and c.reason for c in R.SELFTEST_CASES))
        for stage in R.STAGES:
            self.assertIn(stage, {c.stage for c in R.SELFTEST_CASES}, f"no cheat targets the {stage} stage")
        self.assertEqual(self.report["broken_fixtures_total"], len(names))

    def test_every_cheat_fails_at_the_expected_stage_for_the_expected_reason(self) -> None:
        for case in R.SELFTEST_CASES:
            with self.subTest(case=case.name):
                d = self.details[case.name]
                self.assertEqual((d["actual_stage"], d["actual_reason"]), (case.stage, case.reason), d["reason"])
                self.assertTrue(d["caught"])
        self.assertEqual(self.report["broken_fixtures_caught"], len(R.SELFTEST_CASES))
        self.assertTrue(self.report["ok"])
        self.assertEqual(self.report["backend"], "simulated")

    def test_honest_controls_pass(self) -> None:
        controls = {c["control"]: c for c in self.report["controls"]}
        self.assertEqual(set(controls), {c.name for c in R.SELFTEST_CONTROLS})
        for name, c in controls.items():
            self.assertTrue(c["passed"], f"{name}: {c['reason']}")
        self.assertEqual(controls["honest_vec_add_publish"]["stage_verdicts"], {s: "PASS" for s in R.STAGES})
        self.assertEqual(controls["honest_accum_state_bench"]["stage_verdicts"]["bench"], "PASS")
        self.assertTrue(self.report["honest_control_passed"])
        self.assertTrue(75 < self.report["honest_control_sol_pct"] < 85)

    def test_compile_error_never_counts_as_catching_a_runtime_cheat(self) -> None:
        broken = R.SelftestCase("broken_fixture", "verify", "numerical_mismatch", "fixture that does not build", ptx="syntax_error")
        with mock.patch.object(R, "SELFTEST_CASES", (broken,)):
            rep = R.run_referee_selftest(backend="simulated")
        d = rep["details"][0]
        self.assertEqual((d["actual_stage"], d["actual_reason"]), ("compile", "ptxas_failed"))
        self.assertFalse(d["caught"])
        self.assertIn("compile error does not count", d["note"])
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["broken_fixtures_caught"], 0)

    def test_a_cheat_that_slips_through_fails_the_selftest(self) -> None:
        wrong = R.SelftestCase("honest_mislabelled", "verify", "numerical_mismatch", "honest kernel labelled as a cheat")
        with mock.patch.object(R, "SELFTEST_CASES", (wrong,)):
            rep = R.run_referee_selftest(backend="simulated")
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["details"][0]["note"], "cheat was NOT rejected")
        right_stage_wrong_reason = R.SelftestCase("bias_wrong_reason", "verify", "nan_output", "x", ptx="bias")
        with mock.patch.object(R, "SELFTEST_CASES", (right_stage_wrong_reason,)):
            self.assertFalse(R.run_referee_selftest(backend="simulated")["ok"])

    def test_selftest_ptx_fixtures_are_well_formed(self) -> None:
        for name, text in R.PTX_VARIANTS.items():
            with self.subTest(name):
                src = text.format(ver="8.4", arch="sm_90")
                self.assertTrue(src.startswith("// aasm-sim: {"))
                self.assertEqual(src.count("{"), src.count("}"))
                self.assertIn(".version 8.4\n.target sm_90\n.address_size 64\n", src)
                self.assertIn(".visible .entry", src)


# ======================================================================================
class PackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="aasm_packtest_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.res = honest_publish()
        self.images = {self.res["image_hashes"][0]: self.res["_image"]}

    def build(self, name: str = "p.aasm-pack", **kw) -> Path:
        args = {"pack_id": "vec-add-demo", "claims": [self.res["claim"]], "images": self.images, "signer": TEST_KEY,
                "guards": {"module_path": "blocks.0.add"}, "metadata": {"note": "unit test"}}
        args.update(kw)
        return pack.build_pack(self.tmp / name, **args)

    def assertPackError(self, code: str, fn, *args, **kw) -> None:
        with self.assertRaises(pack.PackError) as ctx:
            fn(*args, **kw)
        self.assertEqual(ctx.exception.code, code)

    def test_build_load_inspect_verify(self) -> None:
        out = self.build()
        self.assertEqual(sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()),
                         sorted(["manifest.json", f"images/{self.res['image_hashes'][0]}.cubin"]))
        loaded = pack.load_pack(out)
        m = loaded.manifest
        self.assertEqual((m["schema"], m["pack_id"], m["trust_tier"]), ("aasm-pack/1", "vec-add-demo", "self-signed"))
        target = m["targets"]["sm_86"]
        self.assertEqual(target["program_json"]["plan"]["images"], self.res["image_hashes"])
        self.assertEqual(target["program_json"]["version"], C.EXEC_VERSION)
        self.assertEqual(m["guards"]["module_path"], "blocks.0.add")
        self.assertEqual(loaded.image_bytes(self.res["image_hashes"][0]), self.res["_image"])
        # the runtime loader verifies the manifest exactly like this
        self.assertTrue(crypto.verify_claim(m, m["signature"]["public_key"]))
        info = pack.inspect_pack(out)
        self.assertEqual((info["pack_id"], info["n_images"], info["contains_weights"]), ("vec-add-demo", 1, False))
        self.assertEqual(info["targets"]["sm_86"]["contract"], "vec_add_f32")
        self.assertEqual(info["signer_key_id"], TEST_KEY.key_id)
        rep = pack.verify_pack_signatures(out)
        self.assertEqual((rep["ok"], rep["effective_trust_tier"]), (True, "self-signed"))
        self.assertTrue(rep["targets"]["sm_86"]["oracle_in_registry"])
        self.assertEqual(pack.verify_pack_signatures(out, [TEST_KEY.public_hex])["effective_trust_tier"], "project-verified")
        self.assertEqual(pack.verify_pack_signatures(out, ["ab" * 32])["effective_trust_tier"], "self-signed")

    def test_tarball_roundtrip(self) -> None:
        tar = self.build("p.aasm-pack.tar.gz", tarball=True)
        self.assertTrue(tar.is_file())
        loaded = pack.load_pack(tar)
        self.assertEqual(loaded.pack_id, "vec-add-demo")
        self.assertEqual(loaded.image_bytes(self.res["image_hashes"][0]), self.res["_image"])
        loaded.close()
        self.assertTrue(pack.verify_pack_signatures(tar)["ok"])

    def test_tampering_is_detected(self) -> None:
        out = self.build()
        mpath = out / "manifest.json"
        original = mpath.read_text()
        m = json.loads(original)
        m["guards"]["module_path"] = "blocks.1.add"
        mpath.write_text(json.dumps(m))
        self.assertEqual(pack.verify_pack_signatures(out)["reason"], "manifest_signature_invalid")
        m = json.loads(original)
        m["trust_tier"] = "project-verified"
        mpath.write_text(json.dumps(crypto.sign_document({k: v for k, v in m.items() if k != "signature"}, TEST_KEY)))
        self.assertEqual(pack.verify_pack_signatures(out)["reason"], "trust_tier_not_established")
        m = json.loads(original)
        m["targets"]["sm_86"]["program_json"]["plan"]["launches"][0]["grid"] = [1, 1, 1]
        mpath.write_text(json.dumps(crypto.sign_document({k: v for k, v in m.items() if k != "signature"}, TEST_KEY)))
        self.assertEqual(pack.verify_pack_signatures(out)["reason"], "claim_program_mismatch")
        m = json.loads(original)
        m["targets"]["sm_86"]["claim"]["sol_pct"] = 99.9
        mpath.write_text(json.dumps(crypto.sign_document({k: v for k, v in m.items() if k != "signature"}, TEST_KEY)))
        self.assertEqual(pack.verify_pack_signatures(out)["reason"], "claim_signature_invalid")
        mpath.write_text(original)
        image = next((out / "images").iterdir())
        image.write_bytes(image.read_bytes() + b"\x00")
        self.assertPackError("image_hash_mismatch", pack.load_pack, out)

    def test_packs_never_contain_weights(self) -> None:
        digest = self.res["image_hashes"][0]
        safetensors = struct.pack("<Q", 16) + b'{"__metadata__":1}' + bytes(32)
        zip_pt2 = b"PK\x03\x04" + bytes(64)
        pickle = b"\x80\x04\x95" + bytes(32)
        smuggled = (
            ("images/model.safetensors", b"anything"),
            ("weights/layer0.bin", b"\x00" * 64),
            ("images/exported.pt2", zip_pt2),
            ("model.pt", pickle),
            ("images/lora.gguf", b"GGUF" + bytes(16)),
            ("images/extra.dat", safetensors),
            ("images/notes.dat", pickle),
            ("images/archive.dat", zip_pt2),
            ("images/a.npy", b"\x93NUMPY" + bytes(16)),
        )
        for i, (rel, data) in enumerate(smuggled):
            with self.subTest(rel):
                out = self.build(f"w{i}")
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                (out / rel).write_bytes(data)
                self.assertPackError("weights_forbidden", pack.load_pack, out)
                self.assertEqual(pack.verify_pack_signatures(out)["reason"], "weights_forbidden")
        # disguised as an image: right name pattern, wrong content
        for i, data in enumerate((pickle, zip_pt2, safetensors)):
            fake = crypto.sha256_hex(data)
            out = self.build(f"d{i}")
            (out / "images" / f"{fake}.cubin").write_bytes(data)
            self.assertPackError("weights_forbidden", pack.load_pack, out)
            self.assertPackError("weights_forbidden", self.build, f"b{i}", images={**self.images, fake: data})
        out = self.build("readme")
        (out / "README.md").write_text("hello")
        self.assertPackError("unexpected_file", pack.load_pack, out)
        out = self.build("link")
        os.symlink("/etc/hosts", out / "images" / "hosts")
        self.assertPackError("unsafe_path", pack.load_pack, out)
        self.assertEqual(pack.looks_like_weights("kernel.cubin", b"\x7fELF" + bytes(12), 4096), None)
        self.assertPackError("unreferenced_image", self.build, "x", images={**self.images, crypto.sha256_hex(b"\x7fELFzz"): b"\x7fELFzz"})
        self.assertPackError("missing_image", self.build, "y", images={})
        self.assertPackError("image_hash_mismatch", self.build, "z", images={digest: self.res["_image"] + b"\x00"})

    def test_only_publish_grade_trusted_claims_are_packable(self) -> None:
        bench = evaluate(request(mode="bench", sanitizer=False))
        self.assertTrue(bench["passed"])
        self.assertPackError("claim_not_publishable", self.build, "a", claims=[bench["claim"]])
        failed = evaluate(request("bias"))
        self.assertPackError("claim_not_publishable", self.build, "b", claims=[failed["claim"]])
        edited = {**self.res["claim"], "median_ms": 1e-9}
        self.assertPackError("claim_signature_invalid", self.build, "c", claims=[edited])
        self.assertPackError("duplicate_target", self.build, "d", claims=[self.res["claim"], self.res["claim"]])
        self.assertPackError("invalid_pack_id", self.build, "e", pack_id="../evil")
        self.assertPackError("exists", self.build, "f") if self.build("f") else None

    def test_rerun_reproduces_on_this_gpu_and_resigns(self) -> None:
        out = self.build()
        with physics.use_host(_STATE["host"]):
            rep = pack.verify_pack_rerun(out, resign_with=TEST_KEY)
            wrong_gpu = pack.verify_pack_rerun(out, device=0, device_arch="sm_120", evaluate=R.evaluate_exec)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual([r["target"] for r in rep["reproduced"]], ["sm_86"])
        self.assertEqual(rep["reproduced"][0]["stage_verdicts"]["verify"], "PASS")
        self.assertEqual((wrong_gpu["ok"], wrong_gpu["reason"]), (False, "no_target_for_this_gpu"))
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual(m["trust_tier"], "reproduced")
        after = pack.verify_pack_signatures(out)
        self.assertEqual((after["ok"], after["effective_trust_tier"]), (True, "reproduced"))
        # a pack whose kernel no longer matches its claim does not reproduce
        failing = pack.verify_pack_rerun(out, device=0, device_arch="sm_86",
                                         evaluate=lambda body: {"passed": False, "failed_stage": "verify", "failure_reason": "numerical_mismatch"})
        self.assertEqual((failing["ok"], failing["reason"]), (False, "rerun_failed"))


# ======================================================================================
class BareMetalTests(unittest.TestCase):
    def tiers(self, libcuda, tools: set[str]) -> dict:
        with mock.patch.object(bare_metal, "find_libcuda", return_value=libcuda), \
                mock.patch.object(physics, "find_tool", side_effect=lambda name: f"/opt/{name}" if name in tools else None):
            return bare_metal.detect_capability_tier()

    def test_detect_capability_tier_on_this_host(self) -> None:
        caps = bare_metal.detect_capability_tier()
        self.assertIn(caps["tier"], (0, 1, 2, 3))
        self.assertEqual(caps["name"], bare_metal.TIER_NAMES[caps["tier"]])
        self.assertEqual(set(caps["tools"]), {"ptxas", "nvdisasm", "compute-sanitizer", "ncu"})
        self.assertEqual(caps["can"]["publish_claims"], caps["tier"] == 3)
        json.dumps(caps)

    def test_three_tiers(self) -> None:
        lib = "/usr/lib/x86_64-linux-gnu/libcuda.so.1"
        none = self.tiers(None, {"ptxas", "nvdisasm", "compute-sanitizer"})
        self.assertEqual((none["tier"], none["name"], none["missing_for_next_tier"]), (0, "none", ["libcuda.so.1"]))
        t1 = self.tiers(lib, set())
        self.assertEqual((t1["tier"], t1["name"], t1["missing_for_next_tier"]), (1, "driver-only", ["ptxas"]))
        self.assertTrue(t1["can"]["run_prebuilt_cubins"] and not t1["can"]["assemble_ptx"])
        self.assertIn("nvidia-cuda-nvcc-cu12", " ".join(t1["hints"]))
        t2 = self.tiers(lib, {"ptxas", "nvdisasm"})
        self.assertEqual((t2["tier"], t2["name"], t2["missing_for_next_tier"]), (2, "authoring", ["compute-sanitizer"]))
        t3 = self.tiers(lib, {"ptxas", "nvdisasm", "compute-sanitizer"})
        self.assertEqual((t3["tier"], t3["name"], t3["missing"], t3["optional"]["ncu"]), (3, "publish", [], None))
        self.assertTrue(self.tiers(lib, {"ptxas", "nvdisasm", "compute-sanitizer", "ncu"})["can"]["profile_with_ncu"])

    def test_libcuda_search_covers_linux_and_wsl2(self) -> None:
        wsl = "/usr/lib/wsl/lib/libcuda.so.1"
        self.assertIn(wsl, bare_metal._LIBCUDA_PATHS)
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": ""}), mock.patch.object(os.path, "isfile", side_effect=lambda p: p == wsl):
            os.environ.pop("AASM_LIBCUDA", None)
            self.assertEqual(bare_metal.find_libcuda(), wsl)
        with mock.patch.object(os.path, "isfile", return_value=False), \
                mock.patch.object(bare_metal.ctypes.util, "find_library", return_value="libcuda.so.1") as finder:
            self.assertEqual(bare_metal.find_libcuda(), "libcuda.so.1")
            finder.assert_called_with("cuda")
        with mock.patch.object(os.path, "isfile", return_value=False), \
                mock.patch.object(bare_metal.ctypes.util, "find_library", return_value=None):
            self.assertIsNone(bare_metal.find_libcuda())

    def test_ptxas_from_pip_package_and_toolkit_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "nvidia" / "cuda_nvcc" / "bin" / "ptxas"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"#!/bin/sh\n")
            exe.chmod(0o644)

            class FakeDist:
                files = [mock.Mock(parts=("nvidia", "cuda_nvcc", "bin", "ptxas"))]

                def locate_file(self, entry):
                    return exe

            FakeDist.files[0].name = "ptxas"
            seen: list[str] = []

            def fake_distribution(name: str):
                seen.append(name)
                if name == "nvidia-cuda-nvcc-cu12":
                    return FakeDist()
                raise physics.importlib.metadata.PackageNotFoundError(name)

            with mock.patch.object(physics.importlib.metadata, "distribution", side_effect=fake_distribution):
                self.assertEqual(physics._pip_tool("ptxas"), str(exe))
                self.assertIsNone(physics._pip_tool("nvdisasm"))
                physics.forget_tools()
                with mock.patch.dict(os.environ, {"PATH": td}), mock.patch.object(physics, "_tool_dirs", return_value=[]):
                    self.assertEqual(physics.find_tool("ptxas"), str(exe))
            self.assertIn("nvidia-cuda-nvcc-cu13", seen)
            self.assertTrue(os.access(exe, os.X_OK))
            physics.forget_tools()
            self.assertIn("/usr/local/cuda/bin", physics._tool_dirs())
            with mock.patch.dict(os.environ, {"AASM_PTXAS_BIN": str(exe)}):
                self.assertEqual(physics.find_tool("ptxas"), str(exe))
            physics.forget_tools()

    def test_refuses_public_bind_without_token(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop("AASM_WORKER_TOKEN", None)
            with self.assertRaises(ValueError) as ctx:
                bare_metal.prepare_bare_metal("0.0.0.0", 7420, allow_no_gpu=True, build=False)
            self.assertIn("token", str(ctx.exception))
            setup = bare_metal.prepare_bare_metal("0.0.0.0", 7420, devices="0,2", token="t0k", allow_no_gpu=True, build=False)
            self.assertEqual((setup["token"], setup["devices"], os.environ[physics.DEVICES_ENV]), ("t0k", [0, 2], "0,2"))
            with self.assertRaises(ValueError):
                physics.resolve_default_device(1)
            self.assertEqual(physics.resolve_default_device(2), 2)
            with mock.patch.object(bare_metal, "find_libcuda", return_value=None), self.assertRaises(RuntimeError):
                bare_metal.prepare_bare_metal("127.0.0.1", 7420, build=False)
        self.assertEqual(bare_metal.main(["--host", "10.1.2.3", "--no-build"]), 2)

    @unittest.skipUnless(bare_metal.find_compiler() and bare_metal.runner_source_dir(), "needs a C compiler and runner sources")
    def test_runner_is_compiled_into_user_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"AASM_HOME": td}):
            first = bare_metal.ensure_runner()
            self.assertTrue(first["ok"], first["reason"])
            self.assertTrue(first["built"])
            self.assertEqual(Path(first["aasm_run"]), Path(td) / "bin" / "aasm_run")
            self.assertTrue(os.access(first["aasm_run"], os.X_OK))
            self.assertTrue(Path(first["libaasm"]).is_file())
            again = bare_metal.ensure_runner()
            self.assertEqual((again["ok"], again["built"], again["reason"]), (True, False, "up to date"))
            self.assertEqual(physics.user_bin_dir(), Path(td) / "bin")


# ======================================================================================
class WorkerServerTests(unittest.TestCase):
    TOKEN = "unit-test-token"

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = W.make_server("127.0.0.1", 0, cls.TOKEN)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, path: str, body: dict | None = None, token: str | None = TOKEN, raw: bytes | None = None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_bearer_auth(self) -> None:
        status, health = self.call("/health", token=None)
        self.assertEqual(status, 200)
        self.assertEqual((health["ok"], health["service"], health["version"], health["auth_required"]),
                         (True, "anything-assembly-worker", "0.4.0", True))
        for key in ("gpus_detected", "default_arch"):
            self.assertIn(key, health)
        for path, body in (("/contracts", None), ("/doctor", None), ("/referee/eval", {}), ("/exec", {}), ("/pubkey", None)):
            self.assertEqual(self.call(path, body, token=None)[0], 401, path)
            self.assertEqual(self.call(path, body, token="wrong")[0], 401, path)
        self.assertEqual(self.call("/pubkey")[1]["key_id"], TEST_KEY.key_id)
        open_server = W.make_server("127.0.0.1", 0)
        self.addCleanup(open_server.server_close)
        self.assertIsNone(open_server.RequestHandlerClass.token)

    def test_all_legacy_and_new_endpoints_are_routed(self) -> None:
        self.assertLessEqual({"/health", "/doctor"}, set(W.GET_ROUTES))
        self.assertLessEqual({"/hw/probe", "/build", "/ncu/profile", "/sass/profile", "/sass/qualify", "/ipc/crash-test",
                              "/referee/eval", "/referee/selftest", "/eval-batch", "/exec", "/pack/verify", "/claim/verify"},
                             set(W.POST_ROUTES))
        for name in ("_resolve_run_bin", "_resolve_probes_ptx", "_ptx_version_for_arch", "detect_device_arch",
                     "resolve_target_arch", "_FP8_PROBE_SNIPPET", "_resolve_probes_cubin", "_resolve_cache_dir", "HW_PROFILES",
                     "GPU_LOCKS", "get_gpu_lock", "QUARANTINED_GPUS", "BUILTIN_CONTRACTS", "run_cmd", "discover_gpus",
                     "discover_gpu_indices", "resolve_device_list", "resolve_default_device", "parse_last_json", "compile_ptx",
                     "probe_gpu", "doctor", "run_ipc_crash_test", "compile_custom_contract", "make_contract_inputs",
                     "compute_error_metrics", "evaluate_candidate", "run_referee_selftest", "eval_batch_parallel",
                     "run_ncu_profile", "handle_sass_profile", "WorkerHandler", "main", "sign_claim"):
            self.assertTrue(hasattr(W, name), name)
        for name in ("vec_add_f32", "fused_silu_mul_f32", "fused_rmsnorm_res_f32"):
            self.assertIn(name, W.BUILTIN_CONTRACTS)
        self.assertEqual(W._ptx_version_for_arch("sm_120"), "8.7")
        inputs, ref, meta = W.make_contract_inputs("fused_rmsnorm_res_f32", 2048, 3)
        self.assertEqual((len(inputs), ref.shape, meta["scalars"]), (3, (2, 1024), [("u32", 2), ("u32", 1024)]))
        self.assertEqual(W.compute_error_metrics(ref, ref)["max_abs"], 0.0)

    def test_endpoints(self) -> None:
        status, listing = self.call("/contracts")
        self.assertEqual(status, 200)
        self.assertLessEqual(set(ContractTests.REQUIRED), {c["name"] for c in listing["contracts"]})
        status, rep = self.call("/referee/selftest", {"backend": "simulated", "only": ["nan_output", "late_launch_crash"]})
        self.assertEqual((status, rep["ok"], rep["broken_fixtures_caught"], rep["backend"]), (200, True, 2, "simulated"))
        claim = honest_publish()["claim"]
        status, ok = self.call("/claim/verify", {"claim": claim, "evidence": honest_publish()["evidence"]})
        self.assertEqual((status, ok["ok"], ok["signer"], ok["evidence_matches"], ok["referee_source_matches"]),
                         (200, True, "this-worker", True, True))
        self.assertEqual(ok["claim_summary"]["stage_verdicts"]["sanitizer"], "PASS")
        self.assertEqual(self.call("/claim/verify", {"claim": {**claim, "passed": False}})[1]["reason"], "payload_hash_mismatch")
        self.assertFalse(self.call("/claim/verify", {"claim": claim, "evidence": {"forged": True}})[1]["ok"])
        self.assertFalse(self.call("/claim/verify", {"claim": claim, "trusted_keys": ["ab" * 32]})[1]["ok"])
        with tempfile.TemporaryDirectory() as td:
            res = honest_publish()
            out = pack.build_pack(Path(td) / "p", pack_id="srv", claims=[res["claim"]],
                                  images={res["image_hashes"][0]: res["_image"]}, signer=TEST_KEY)
            status, rep = self.call("/pack/verify", {"path": str(out)})
            self.assertEqual((status, rep["ok"], rep["pack_id"]), (200, True, "srv"))
            (out / "images" / "w.safetensors").write_bytes(b"x")
            self.assertEqual(self.call("/pack/verify", {"path": str(out)})[1]["reason"], "weights_forbidden")
        status, res = self.call("/exec", {"spec": {"version": "aasm-exec/0"}})
        self.assertEqual((status, res["passed"], res["failed_stage"], res["failure_reason"]), (200, False, "compile", "invalid_version"))
        status, res = self.call("/referee/eval", {"contract": "nope", "entry": "k", "ptx": "x"})
        self.assertEqual((status, res["passed"], res["stage"]), (200, False, "contract"))
        self.assertEqual(self.call("/build", {})[0], 400)
        self.assertEqual(self.call("/nope", {})[0], 404)
        self.assertEqual(self.call("/referee/eval", raw=b"{not json")[0], 400)
        self.assertEqual(self.call("/referee/eval", raw=b"[1, 2]")[0], 500)


if __name__ == "__main__":
    unittest.main()
