"""Zero-dependency unit tests for aasm.trace and aasm.runtime (aasm.patch / unpatch / guards)."""

from __future__ import annotations

import contextlib
import json
import math
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anything_assembly import runtime, trace


class _FakeDevice:
    def __init__(self, dev_type: str = "cuda") -> None:
        self.type = dev_type

    def __str__(self) -> str:
        return f"{self.type}:0"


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


def _pack(pack_id: str, path: str, **guards) -> dict:
    return {
        "schema": "aasm-pack/1", "pack_id": pack_id, "trust_tier": "unsigned",
        "guards": {"module_path": path, "allow_non_cuda_executor": True, **guards},
        "targets": {"sm_86": {"program_json": {}}},
    }


def _install(model, packs, **kw):
    return runtime.patch(model, packs, allow_unsigned=True, custom_executor=lambda t, m: f"fast:{m['pack_id']}", **kw)


def _x(*shape: int, **kw) -> _FakeTensor:
    return _FakeTensor(list(shape), **{"ptr": 0x2000, **kw})


class _Block:
    """A module tree without PyTorch: attributes are children, ``params`` are its own parameters."""

    def __init__(self, params: dict | None = None, **children) -> None:
        self.training = False
        self._params = params or {}
        self._children = children
        self.__dict__.update(children)

    def __setattr__(self, name, value) -> None:
        super().__setattr__(name, value)
        if name in self.__dict__.get("_children", {}):
            self._children[name] = value

    def named_modules(self, prefix: str = ""):
        yield prefix, self
        for name, child in self._children.items():
            if isinstance(child, _Block):
                yield from child.named_modules(f"{prefix}.{name}" if prefix else name)

    def named_parameters(self, recurse: bool = True):
        yield from self._params.items()
        if recurse:
            for name, child in self._children.items():
                if isinstance(child, _Block):
                    yield from ((f"{name}.{n}", p) for n, p in child.named_parameters())

    def forward(self, x, st=None):
        return "orig"

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class TestGuards(unittest.TestCase):
    def check(self, guards: dict, **tensors) -> str | None:
        return runtime.check_tensor_guards(
            tensors_by_name=tensors, guards={"allow_non_cuda_executor": True, **guards}, training=False, grad_enabled=False,
            device_type="cuda", sm_arch="sm_86", available_targets={"sm_86"}, weight_versions_expected={}, weight_versions_current={},
        )[1]

    def test_shape_ranges(self) -> None:
        guards = {"shapes": {"in": [16, 2048]}, "shape_ranges": {"in": [{"min": 16, "max": 8192, "multiple_of": 16}, 2048]}}
        for rows in (16, 4096, 8192):
            self.assertIsNone(self.check(guards, **{"in": _x(rows, 2048)}), rows)
        for shape in ((8, 2048), (8208, 2048), (24, 2048), (16, 1024), (16,), (1, 16, 2048)):
            self.assertIn("shape_mismatch:in", self.check(guards, **{"in": _x(*shape)}) or "", shape)
        self.assertIn("shape_mismatch", self.check({"shape_ranges": {"in": [{"minimum": 16}]}}, **{"in": _x(16)}) or "")

    def test_contract_alignment_is_enforced(self) -> None:
        program = {"contract": {"buffers": {"in": {"role": "in", "dtype": "f16", "shape": [4], "alignment": 256}}}}
        for given, expected in (({}, 256), ({"alignment": {"in": 512}}, 512)):
            pack = _pack("p", "m", **given)
            pack["targets"]["sm_86"]["program_json"] = program
            guards, _ = runtime._PatchedRegionRunner(_FakeLayer(), "m", pack, {})._effective_guards("sm_86")
            self.assertEqual(guards["alignment"], {"in": expected})
            self.assertIsNone(self.check(guards, **{"in": _x(4, ptr=expected * 3)}))
            self.assertIn("alignment:in", self.check(guards, **{"in": _x(4, ptr=expected * 3 + expected // 2)}) or "")

        for bad in ({"alignment": {"in": 64}}, {"alignments": {"in": 32}}, {"dtypes": {"in": "i32"}},
                    {"shape_ranges": {"in": [{"multiple_of": 0}]}}, {"shape_ranges": {"in": [{"multiple_of": -4}]}}):
            pack = _pack("p", "m", **bad)
            pack["targets"]["sm_86"]["program_json"] = program
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                runtime._PatchedRegionRunner(_FakeLayer(), "m", pack, {})


class TestPatching(unittest.TestCase):
    def tree(self) -> _Block:
        return _Block(layers=_Block(**{str(i): _Block(mlp=_Block(up=_Block()), attn=_Block()) for i in range(3)}))

    def test_one_pack_per_prompt_length(self) -> None:
        model = _Block(mlp=_Block())
        original = model.mlp
        _install(model, [_pack("p16", "mlp", shapes={"x": [16, 8]}), _pack("p32", "mlp", shapes={"x": [32, 8]})])
        self.assertEqual([model.mlp(_x(n, 8)) for n in (16, 32, 64)], ["fast:p16", "fast:p32", "orig"])
        region = runtime.patch_stats(model)["regions"]["mlp"]
        self.assertEqual((region["hits"], sum(region["fallbacks"].values())), (2, 1))
        self.assertEqual([(b["pack_id"], b["hits"]) for b in region["buckets"]], [("p16", 1), ("p32", 1)])

        _install(model, _pack("p64", "mlp", shapes={"x": [64, 8]}))  # a later call adds a bucket
        self.assertEqual([model.mlp(_x(n, 8)) for n in (16, 64)], ["fast:p16", "fast:p64"])
        runtime.unpatch(model)
        self.assertIs(model.mlp, original)

    def test_glob_patches_every_layer(self) -> None:
        model = self.tree()
        originals = {i: getattr(model.layers, i).mlp for i in "012"}
        _install(model, _pack("p", "layers.*.mlp"))
        self.assertEqual(set(runtime.patch_stats(model)["regions"]), {f"layers.{i}.mlp" for i in "012"})
        runtime.unpatch(model)
        for i, mlp in originals.items():
            self.assertIs(getattr(model.layers, i).mlp, mlp)

        _install(model, _pack("p", "layers.*"))  # `*` also matches dots, but modules inside a match are left alone
        self.assertEqual(set(runtime.patch_stats(model)["regions"]), {f"layers.{i}" for i in "012"})

    def test_nothing_is_installed_when_a_pack_is_refused(self) -> None:
        model = self.tree()
        before = model.layers.__dict__["0"].mlp
        with self.assertRaises(ValueError):
            _install(model, [_pack("good", "layers.0.mlp"), _pack("bad", "blocks.*.mlp")])
        self.assertIs(getattr(model.layers, "0").mlp, before)
        self.assertFalse(runtime.patch_stats(model)["patched"])

    def test_overlaps_are_rejected_before_any_installation(self) -> None:
        model = _Block(m=_Block(c=_Block(d=_Block())))
        original = model.m
        with self.assertRaisesRegex(ValueError, "overlapping"):
            _install(model, [_pack("parent", "m"), _pack("child", "m.c.d")])
        self.assertIs(model.m, original)
        self.assertFalse(runtime.patch_stats(model)["patched"])

    def test_setter_failure_rolls_back_new_and_existing_targets(self) -> None:
        class Reject(_Block):
            def __setattr__(self, name, value):
                if name == "b" and getattr(self, "reject", False):
                    raise RuntimeError("setter failure")
                super().__setattr__(name, value)

        for repatch in (False, True):
            model = Reject(a=_Block(), b=_Block())
            if repatch:
                _install(model, _pack("existing", "a"))
            was, before = model.a, runtime.patch_stats(model)
            model.reject = True
            with self.assertRaisesRegex(RuntimeError, "setter failure"):
                _install(model, [_pack("new", "a"), _pack("other", "b")])
            self.assertIs(model.a, was)
            self.assertEqual(runtime.patch_stats(model), before)

    def test_parent_of_an_already_patched_child_is_rejected(self) -> None:
        model = self.tree()
        layer = getattr(model.layers, "0")
        mlp = layer.mlp
        _install(model, _pack("child", "layers.0.mlp"))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            _install(model, _pack("parent", "layers.0"))
        runtime.unpatch(model)
        self.assertIs(getattr(model.layers, "0"), layer)
        self.assertIs(layer.mlp, mlp)

    def test_parameters_of_children_are_bound_and_watched(self) -> None:
        gate, up = _x(8, 8, ptr=0x4000), _x(8, 8, ptr=0x8000)
        model = _Block(mlp=_Block(gate=_Block({"weight": gate}), up=_Block({"weight": up})))
        seen: list[dict] = []
        runtime.patch(model, _pack("p", "mlp"), allow_unsigned=True, custom_executor=lambda t, m: seen.append(t) or "fast")
        self.assertEqual(model.mlp(_x(4, 8)), "fast")
        for name in ("gate.weight", "gate_weight", "w_gate_weight"):
            self.assertIs(seen[0][name], gate)
        up._version += 1
        self.assertEqual(model.mlp(_x(4, 8)), "orig")

    def test_ambiguous_flat_names_are_not_bound(self) -> None:
        block = _Block(a=_Block({"b_c": _x(1)}), a_b=_Block({"c": _x(2)}))
        names = runtime._named_weights(block)
        self.assertNotIn("a_b_c", names)
        self.assertIn("a.b_c", names)


class _CudaTensor(_FakeTensor):
    """A tensor whose content is one number and whose truth value raises, as with real multi-element tensors."""

    memory: dict[int, "_CudaTensor"] = {}

    def __init__(self, shape, dtype="torch.float32", content=0.0) -> None:
        super().__init__(list(shape), dtype, ptr=0x10000 + 0x10000 * len(self.memory))
        self.content = content
        self.memory[self._ptr] = self

    def __bool__(self) -> bool:
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return 4

    def clone(self) -> "_CudaTensor":
        return _CudaTensor(self.shape, self.dtype, self.content)

    def copy_(self, other: "_CudaTensor") -> None:
        self.content = other.content
        self._version += 1


class _FakeLib:
    """`libaasm.so` for one program, ``out = 2 * x; st += x``. Records what is alive."""

    def __init__(self) -> None:
        self.bindings: dict[int, list[int]] = {}
        self.launches: list = []
        self.recording: list | None = None
        self.next = 1

    def aasm_plan_create_v1(self, *_):
        return 0

    def aasm_plan_destroy_v1(self, _handle):
        assert not self.bindings, "plan destroyed before its bindings"

    def aasm_bind_v1(self, _plan, spans, count, out):
        self.bindings[self.next] = [spans[i].device_ptr for i in range(count)]
        out._obj.value = self.next
        self.next += 1
        return 0

    def aasm_binding_destroy_v1(self, handle):
        del self.bindings[handle.value]

    def aasm_enqueue_v1(self, handle, _stream):
        def launch(key=handle.value):
            out, st, x = (_CudaTensor.memory[p] for p in self.bindings[key][:3])  # KeyError if destroyed
            out.content, st.content = 2 * x.content, st.content + x.content

        (self.launches if self.recording is None else self.recording).append(launch)
        if self.recording is None:
            launch()
        return 0


def _fake_torch(lib: _FakeLib, synced: list) -> ModuleType:
    torch = ModuleType("torch")

    class Graph:
        def replay(self) -> None:
            for launch in self.launches:
                launch()

    @contextlib.contextmanager
    def capture(graph, stream=None):
        lib.recording = graph.launches = []
        yield
        lib.recording = None

    stream = SimpleNamespace(cuda_stream=7, wait_stream=lambda other: None)
    torch.is_grad_enabled = torch.is_autocast_enabled = lambda: False
    torch.float32 = "torch.float32"
    torch.uint8 = "torch.uint8"
    torch.empty = lambda shape, dtype=None, device=None: _CudaTensor(shape if isinstance(shape, tuple) else (shape,), dtype)
    torch.nn = SimpleNamespace(Module=type("Module", (), {
        "__init__": lambda self: None, "__call__": lambda self, *a, **k: self.forward(*a, **k)}))
    torch.cuda = SimpleNamespace(
        get_device_capability=lambda d: (8, 6), device=lambda d: contextlib.nullcontext(), stream=lambda s: contextlib.nullcontext(),
        current_stream=lambda d=None: stream, Stream=lambda device=None: stream, CUDAGraph=Graph, graph=capture,
        is_current_stream_capturing=lambda: lib.recording is not None, synchronize=lambda d=None: synced.append(d),
    )
    return torch


class TestNativeExecution(unittest.TestCase):
    """The GPU path, with the library and PyTorch's CUDA calls replaced by fakes."""

    def setUp(self) -> None:
        _CudaTensor.memory = {}
        self.lib, self.synced = _FakeLib(), []
        self.rt = runtime.NativeRuntime.__new__(runtime.NativeRuntime)
        self.rt._lib, self.rt._plans, self.rt._lock = self.lib, {}, threading.RLock()
        for patcher in (mock.patch.dict(sys.modules, {"torch": _fake_torch(self.lib, self.synced)}),
                        mock.patch.object(runtime, "find_libaasm", lambda p=None: "libaasm.so"),
                        mock.patch.object(runtime, "NativeRuntime", lambda lib: self.rt)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def pack(self, rows: int, path: str = "mlp", **guards) -> dict:
        def buf(role: str) -> dict:
            return {"role": role, "dtype": "f32", "shape": [rows, 8], "alignment": 64}

        pack = _pack(f"p{rows}", path, **guards)
        pack["targets"]["sm_86"]["program_json"] = {
            "contract": {"buffers": {"x": buf("in"), "out": buf("out"), "st": buf("state")}}, "plan": {"images": [], "scratch": {}}}
        return pack

    def test_graph_replay_reads_inputs_and_writes_state_back(self) -> None:
        model = _Block(mlp=_Block())
        runtime.patch(model, [self.pack(16), self.pack(32)], allow_unsigned=True, use_cuda_graph=True)
        for rows in (16, 32, 16):
            for value in (3.0, 5.0):
                st = _CudaTensor((rows, 8), content=1.0)
                out = model.mlp(_CudaTensor((rows, 8), content=value), st)
                self.assertEqual((out.content, st.content), (2 * value, 1.0 + value))
        stats = runtime.patch_stats(model)["regions"]["mlp"]
        self.assertEqual((stats["hits"], stats["graph_replays"], stats["fallbacks"]), (6, 6, {}))
        self.assertEqual(len(self.lib.bindings), 2)  # one graph per prompt length
        runtime.unpatch(model)
        self.assertEqual(self.lib.bindings, {})
        self.assertTrue(self.synced)

    def test_graph_writable_parameters_buffers_and_arguments(self) -> None:
        for role in ("state", "inout"):
            for source in ("parameter", "buffer", "argument"):
                with self.subTest(role=role, source=source):
                    st = _CudaTensor((16, 8), content=1)
                    block = _Block({"st": st} if source == "parameter" else {})
                    if source == "buffer":
                        block.named_buffers = lambda recurse=True: [("st", st)]
                    model = _Block(mlp=block)
                    pack = self.pack(16)
                    pack["targets"]["sm_86"]["program_json"]["contract"]["buffers"]["st"]["role"] = role
                    runtime.patch(model, pack, allow_unsigned=True, use_cuda_graph=True)
                    for expected in (4, 7):
                        result = model.mlp(_CudaTensor((16, 8), content=3), *([st] if source == "argument" else []))
                        self.assertEqual((result.content, st.content), (6, expected))
                    runtime.unpatch(model)

    def test_step_buffers_and_bucket_misses(self) -> None:
        model = _Block(mlp=_Block())
        pack = self.pack(16)
        contract = pack["targets"]["sm_86"]["program_json"]["contract"]
        contract["steps"] = 2
        for name in ("x", "out"):
            contract["buffers"][name]["axis"] = "step"
        runtime.patch(model, pack, allow_unsigned=True)
        x, st = _CudaTensor((2, 16, 8)), _CudaTensor((16, 8))
        self.assertEqual(model.mlp(x), "orig")
        self.assertEqual(runtime.patch_stats(model)["regions"]["mlp"]["fallbacks"], {"missing_buffer:st": 1})
        st.device = "cuda:1"
        self.assertEqual(model.mlp(x, st), "orig")
        self.assertFalse(self.lib.bindings)
        st.device = _FakeDevice()
        self.assertEqual(model.mlp(x, st).shape, (2, 16, 8))
        runtime.unpatch(model)

    def test_private_storage_per_stream_and_failed_capture_cleanup(self) -> None:
        model = _Block(mlp=_Block())
        pack = self.pack(16)
        pack["targets"]["sm_86"]["program_json"]["plan"]["scratch"] = {"temp": 64}
        runtime.patch(model, pack, allow_unsigned=True, use_cuda_graph=True)
        cuda = sys.modules["torch"].cuda
        args = _CudaTensor((16, 8), content=1), _CudaTensor((16, 8))
        with mock.patch.object(cuda, "graph", side_effect=RuntimeError("capture error")):
            with self.assertRaisesRegex(RuntimeError, "capture error"):
                model.mlp(*args)
        self.assertFalse(self.lib.bindings)
        self.assertEqual(args[1].content, 0)
        for stream in (7, 9, 7):
            cuda.current_stream().cuda_stream = stream
            model.mlp(*args)
        a, b = self.lib.bindings.values()
        self.assertTrue(set(a).isdisjoint(b))
        self.assertEqual(args[1].content, 3)
        with mock.patch.object(cuda, "is_current_stream_capturing", return_value=True):
            self.assertEqual(model.mlp(*args), "orig")
        runtime.unpatch(model)
        self.assertFalse(self.lib.bindings)

    def test_eviction_cannot_cross_bind_and_enqueue(self) -> None:
        model = _Block(mlp=_Block())
        runtime.patch(model, self.pack(16), allow_unsigned=True)
        entered, release, attempted = threading.Event(), threading.Event(), threading.Event()
        real = runtime.NativeBinding.enqueue
        errors = []

        def delayed(binding, stream):
            entered.set()
            if not release.wait(2):
                raise RuntimeError("blocked enqueue")
            return real(binding, stream)

        def execute():
            try:
                model.mlp(_CudaTensor((16, 8)), _CudaTensor((16, 8)))
            except Exception as exc:
                errors.append(exc)

        def evict():
            attempted.set()
            execute()

        with mock.patch.object(runtime, "MAX_CACHED_BINDINGS", 1), mock.patch.object(runtime.NativeBinding, "enqueue", delayed):
            a, b = threading.Thread(target=execute), threading.Thread(target=evict)
            a.start()
            self.assertTrue(entered.wait(2))
            b.start()
            self.assertTrue(attempted.wait(2))
            self.assertFalse(self.rt._lock.acquire(blocking=False))
            release.set()
            a.join(2)
            b.join(2)
        self.assertFalse(errors)
        self.assertEqual(len(self.lib.launches), 2)
        runtime.unpatch(model)

    def test_a_range_never_runs_a_plan_built_for_another_size(self) -> None:
        wide = [{"min": 1, "max": 64}, 8]
        model = _Block(mlp=_Block())
        runtime.patch(model, self.pack(16, shape_ranges={"x": wide, "st": wide}), allow_unsigned=True)
        out = model.mlp(_CudaTensor((16, 8), content=2.0), _CudaTensor((16, 8)))
        self.assertEqual(runtime.patch_stats(model)["regions"]["mlp"]["fallbacks"], {})
        self.assertEqual(out.content, 4.0)
        self.assertEqual(model.mlp(_CudaTensor((32, 8)), _CudaTensor((32, 8))), "orig")
        self.assertIn("static_plan_shape:x", next(iter(runtime.patch_stats(model)["regions"]["mlp"]["fallbacks"])))

    def test_bindings_in_use_are_never_destroyed(self) -> None:
        plan = self.rt.create_plan({"contract": {"buffers": {"a": {}}}, "plan": {}}, [])
        waits: list[int] = []
        with mock.patch.object(runtime, "MAX_CACHED_BINDINGS", 4):
            pinned = plan.bind([(1, 4)], pin=True)
            recent = plan.bind([(2, 4)], synchronize=lambda: waits.append(1))
            for ptr in (3, 4, 5):
                plan.bind([(ptr, 4)], synchronize=lambda: waits.append(1))
                self.assertIs(plan.bind([(2, 4)]), recent)
            self.assertEqual(waits, [])
            plan.bind([(6, 4)])  # nobody to wait for: keep everything
            self.assertEqual(len(self.lib.bindings), 6)
            plan.bind([(7, 4)], synchronize=lambda: waits.append(len(self.lib.bindings)))
            self.assertEqual(waits, [7])  # waited before destroying anything
            self.assertFalse(pinned.closed or recent.closed)
            self.assertLess(len(self.lib.bindings), 7)
            self.assertIs(plan.bind([(1, 4)]), pinned)
        plan.close()
        self.assertEqual(self.lib.bindings, {})


class TestTraceWork(unittest.TestCase):
    def test_attention_is_causal_in_prefill_or_when_the_module_says_so(self) -> None:
        def flops(mode: str, **extra) -> int:
            region = {"module_path": "attn", "module_type": "SelfAttention", "measured_ms": 1.0, **extra, "tensors": [
                {"name": "in", "role": "in", "dtype": "f16", "shape": [2, 100, 64]},
                {"name": "out", "role": "out", "dtype": "f16", "shape": [2, 100, 64]}]}
            rep = trace.analyze_traced_regions([region], gpu="rtx3060", total_forward_ms=1.0, mode=mode)
            self.assertEqual(rep["mode"], mode)
            return rep["hotspots"][0]["flops"]

        full, causal = 4 * 2 * 64 * 100 * 100, 4 * 2 * 64 * 100 * 101 // 2
        self.assertEqual([flops("auto"), flops("decode"), flops("prefill"), flops("auto", causal=True)], [full, full, causal, causal])
        with self.assertRaises(ValueError):
            trace.analyze_traced_regions([], gpu="rtx3060", total_forward_ms=1.0, mode="train")

    def test_deltanet_counts_every_token_and_state_cell(self) -> None:
        tokens, d, heads, dk, dv = 50, 256, 4, 32, 16
        region = {"module_path": "gdn", "module_type": "GatedDeltaNet", "measured_ms": 1.0, "state_shape": [heads, dk, dv], "tensors": [
            {"name": "in", "role": "in", "dtype": "f16", "shape": [1, tokens, d]},
            {"name": "w", "role": "weight", "dtype": "f16", "shape": [d, d]},
            {"name": "out", "role": "out", "dtype": "f16", "shape": [1, tokens, d]}]}
        rep = trace.analyze_traced_regions([region, {**region, "module_path": "gdn2"}], gpu="rtx3060", total_forward_ms=2.0)
        one = 2 * tokens * d * d + 6 * tokens * heads * dk * dv
        self.assertEqual(rep["hotspots"][0]["flops"], one)
        self.assertEqual([(k["count"], k["flops"], k["measured_ms"]) for k in rep["by_op_kind"]], [(2, 2 * one, 2.0)])


if __name__ == "__main__":
    unittest.main()
