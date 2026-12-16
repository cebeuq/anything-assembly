"""Zero-dependency unit tests for aasm.trace and aasm.runtime (aasm.patch / unpatch / guards)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anything_assembly import runtime, trace


class _FakeDevice:
    def __init__(self, dev_type: str = "cuda") -> None:
        self.type = dev_type


class _FakeTensor:
    def __init__(
        self,
        shape: list[int],
        dtype: str = "torch.float16",
        *,
        ptr: int = 0x1000,
        contiguous: bool = True,
        device_type: str = "cuda",
        version: int = 1,
        value: str = "ok",
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self._ptr = ptr
        self._contiguous = contiguous
        self.device = _FakeDevice(device_type)
        self._version = version
        self.value = value

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr


class _FakeLayer:
    def __init__(self, name: str = "block0") -> None:
        self.name = name
        self.training = False
        self.weight = _FakeTensor([1024, 1024], "torch.float16", ptr=0x8000, version=1)
        self.orig_calls = 0

    def named_parameters(self, recurse: bool = False):
        yield ("weight", self.weight)

    def __call__(self, x: _FakeTensor) -> str:
        self.orig_calls += 1
        return f"orig:{self.name}:{x.value}"


class _FakeModel:
    def __init__(self) -> None:
        self.layers = SimpleNamespace(adaln=_FakeLayer("adaln"))


class TestTraceAndRuntime(unittest.TestCase):
    def test_analyze_traced_regions_ranks_by_headroom_and_emits_contracts(self) -> None:
        raw_regions = [
            {
                "module_path": "blocks.0.adaln",
                "module_type": "AdaLNZero",
                "measured_ms": 0.870,
                "tensors": [
                    {"name": "in", "role": "in", "dtype": "f16", "shape": [4, 4096, 1024], "alignment": 128},
                    {"name": "w_shift", "role": "weight", "dtype": "f16", "shape": [4, 1024], "alignment": 128},
                    {"name": "out", "role": "out", "dtype": "f16", "shape": [4, 4096, 1024], "alignment": 128},
                ],
                "capture_mode": "export",
            },
            {
                "module_path": "blocks.0.qkv",
                "module_type": "Linear",
                "measured_ms": 0.450,
                "tensors": [
                    {"name": "in", "role": "in", "dtype": "f16", "shape": [8, 1374, 768], "alignment": 128},
                    {"name": "w_weight", "role": "weight", "dtype": "f16", "shape": [2304, 768], "alignment": 128},
                    {"name": "out", "role": "out", "dtype": "f16", "shape": [8, 1374, 2304], "alignment": 128},
                ],
                "capture_mode": "export",
            },
            {
                "module_path": "blocks.0.gdn",
                "module_type": "GatedDeltaNet",
                "measured_ms": 1.520,
                "tensors": [
                    {"name": "in", "role": "in", "dtype": "f32", "shape": [1, 16, 128], "alignment": 64},
                    {"name": "state", "role": "state", "dtype": "f32", "shape": [16, 128, 128], "alignment": 64},
                    {"name": "out", "role": "out", "dtype": "f32", "shape": [1, 16, 128], "alignment": 64},
                ],
                "capture_mode": "hooks",
            },
        ]
        rep = trace.analyze_traced_regions(
            raw_regions,
            gpu="rtx3060",
            total_forward_ms=2.840,
            model_name="SyntheticHybrid",
            capture_mode="export",
        )
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["schema"], "aasm-trace/1")
        self.assertTrue(rep["summary"]["reconciles_within_5pct"])
        self.assertEqual(rep["summary"]["region_count"], 3)
        self.assertEqual(rep["summary"]["matched_builtin_count"], 3)

        # GatedDeltaNet has the largest measured_ms - t_sol_ms headroom and must rank #1
        hotspots = rep["hotspots"]
        self.assertEqual(hotspots[0]["module_path"], "blocks.0.gdn")
        self.assertEqual(hotspots[0]["matched_contract"], "qwen35_gdn_step_f32")
        self.assertFalse(hotspots[0]["structural_certified"])  # hooks-only cannot certify structure

        # Export-captured regions have structural_certified=True and valid aasm-contract/1 drafts
        adaln = next(h for h in hotspots if h["module_path"] == "blocks.0.adaln")
        self.assertTrue(adaln["structural_certified"])
        self.assertEqual(adaln["matched_contract"], "dit_adaln_f16")
        self.assertEqual(adaln["contract_draft"]["version"], "aasm-contract/1")
        self.assertEqual(len(adaln["contract_draft"]["oracle"]), 64)
        self.assertEqual(adaln["contract_draft"]["buffers"]["in"]["dtype"], "f16")

        qkv = next(h for h in hotspots if h["module_path"] == "blocks.0.qkv")
        self.assertEqual(qkv["op_kind"], "linear_gemm")
        self.assertEqual(qkv["bound"], "compute-bound")

    def test_patch_guards_fallback_weight_mutation_and_unpatch(self) -> None:
        model = _FakeModel()
        orig_layer = model.layers.adaln

        pack = {
            "schema": "aasm-pack/1",
            "pack_id": "test-adaln-v1",
            "region_kind": "adaln",
            "trust_tier": "unsigned",
            "guards": {
                "module_path": "layers.adaln",
                "training_allowed": False,
                "allow_non_cuda_executor": True,
                "contiguous_required": True,
                "shapes": {"in": [4, 4096, 1024]},
                "dtypes": {"in": "f16"},
                "alignment": {"in": 128},
            },
            "targets": {"sm_86": {"program_json": {}, "images_meta": []}},
        }

        # Unsigned pack MUST be refused by default
        with self.assertRaises(PermissionError):
            runtime.patch(model, pack)

        # Self-attested packs MUST be refused even with allow_unsigned=True
        bad_self = dict(pack, trust_tier="self-attested")
        with self.assertRaises(PermissionError):
            runtime.patch(model, bad_self, allow_unsigned=True)

        # Install with explicit dev allow_unsigned + custom executor
        exec_calls: list[dict] = []

        def fake_exec(tensors, manifest):
            exec_calls.append(tensors)
            return f"fast:{manifest['pack_id']}:{tensors['in'].value}"

        runtime.patch(model, pack, allow_unsigned=True, custom_executor=fake_exec)

        # 1. Exact matching input -> hits fast path
        x_ok = _FakeTensor([4, 4096, 1024], "torch.float16", ptr=0x2000, value="good")
        self.assertEqual(model.layers.adaln(x_ok), "fast:test-adaln-v1:good")
        self.assertEqual(len(exec_calls), 1)
        self.assertEqual(orig_layer.orig_calls, 0)

        # 2. Shape mismatch -> clean fallback
        x_bad_shape = _FakeTensor([2, 4096, 1024], "torch.float16", ptr=0x2000, value="shape")
        self.assertEqual(model.layers.adaln(x_bad_shape), "orig:adaln:shape")

        # 3. Dtype mismatch -> clean fallback
        x_bad_dtype = _FakeTensor([4, 4096, 1024], "torch.float32", ptr=0x2000, value="dtype")
        self.assertEqual(model.layers.adaln(x_bad_dtype), "orig:adaln:dtype")

        # 4. Non-contiguous -> clean fallback
        x_noncontig = _FakeTensor([4, 4096, 1024], "torch.float16", ptr=0x2000, contiguous=False, value="nc")
        self.assertEqual(model.layers.adaln(x_noncontig), "orig:adaln:nc")

        # 5. Misaligned pointer -> clean fallback
        x_unaligned = _FakeTensor([4, 4096, 1024], "torch.float16", ptr=0x2004, value="align")
        self.assertEqual(model.layers.adaln(x_unaligned), "orig:adaln:align")

        # 6. Training mode -> clean fallback
        orig_layer.training = True
        self.assertEqual(model.layers.adaln(x_ok), "orig:adaln:good")
        orig_layer.training = False

        # 7. Weight version mutation (e.g., LoRA merge / reload) -> clean fallback
        orig_layer.weight._version = 2
        self.assertEqual(model.layers.adaln(x_ok), "orig:adaln:good")

        stats = runtime.patch_stats(model)
        self.assertTrue(stats["patched"])
        reg = stats["regions"]["layers.adaln"]
        self.assertEqual(reg["hits"], 1)
        self.assertEqual(reg["fallbacks"]["training_mode"], 1)
        self.assertEqual(reg["fallbacks"]["weight_mutated_or_moved"], 1)
        self.assertEqual(reg["fallbacks"]["non_contiguous:in"], 1)

        # 8. Reversible unpatch restores exact original module object
        runtime.unpatch(model)
        self.assertIs(model.layers.adaln, orig_layer)
        self.assertFalse(runtime.patch_stats(model)["patched"])

    def test_load_pack_bundle_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "demo.aasm-pack"
            (pdir / "images").mkdir(parents=True)
            blob = b"\x7fELFdemo"
            import hashlib
            digest = hashlib.sha256(blob).hexdigest()
            (pdir / "images" / f"{digest}.cubin").write_bytes(blob)
            manifest = {
                "schema": "aasm-pack/1",
                "pack_id": "demo-pack",
                "trust_tier": "unsigned",
                "guards": {"module_path": "layers.adaln"},
                "targets": {},
            }
            (pdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            loaded_m, loaded_imgs, _ = runtime._load_pack_bundle(pdir)
            self.assertEqual(loaded_m["pack_id"], "demo-pack")
            self.assertEqual(loaded_imgs[digest], blob)


if __name__ == "__main__":
    unittest.main()
