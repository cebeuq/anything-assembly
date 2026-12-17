"""Drop-in PyTorch runtime & `libaasm.so` loader (`aasm.patch(model, pack=...)`).

Zero third-party dependencies at import time (Python 3.11+ stdlib only).
Loads prebuilt `libaasm.so` via `ctypes` (which itself `dlopen`s `libcuda.so.1` with zero
link-time CUDA or PyTorch dependency), verifies `.aasm-pack` Ed25519 signatures and trust
policy before loading any cubin, enforces strict runtime guards (device, SM arch, shape,
dtype, strides, alignment, aliasing, weight version, training/grad mode), enqueues the
entire native launch plan on torch.cuda.current_stream(), and falls back to original
PyTorch on any guard miss or caller-owned graph capture.
"""

from __future__ import annotations

import ctypes
import fnmatch
import functools
import hashlib
import inspect
import json
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


AASM_ABI_VERSION = 1

# A binding is a small host-side argument block, so many are kept before any is destroyed.
MAX_CACHED_BINDINGS = 1024

AASM_ERROR_NAMES: dict[int, str] = {
    0: "AASM_OK",
    -1: "AASM_E_ABI",
    -2: "AASM_E_DRIVER",
    -3: "AASM_E_CONTEXT",
    -4: "AASM_E_SPEC",
    -5: "AASM_E_TARGET",
    -6: "AASM_E_BINDING",
    -7: "AASM_E_CAPTURE",
    -8: "AASM_E_CUDA",
}

TRUST_RANK: dict[str, int] = {
    "unsigned": 0,
    "self-attested": 0,
    "self-signed": 1,
    "reproduced": 2,
    "project-verified": 3,
}

AASM_DTYPE_TO_TORCH_NAME: dict[str, str] = {
    "bool": "bool",
    "u8": "uint8",
    "i8": "int8",
    "e4m3fn": "float8_e4m3fn",
    "e5m2": "float8_e5m2",
    "u16": "uint16",
    "i16": "int16",
    "f16": "float16",
    "bf16": "bfloat16",
    "u32": "uint32",
    "i32": "int32",
    "f32": "float32",
    "u64": "uint64",
    "i64": "int64",
    "f64": "float64",
}

TORCH_DTYPE_STR_TO_AASM: dict[str, str] = {
    f"torch.{v}": k for k, v in AASM_DTYPE_TO_TORCH_NAME.items()
}


class _AasmImageV1(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("size", ctypes.c_uint64),
    ]


class _AasmSpanV1(ctypes.Structure):
    _fields_ = [
        ("device_ptr", ctypes.c_uint64),
        ("capacity_bytes", ctypes.c_uint64),
    ]


class AasmRuntimeError(RuntimeError):
    """Raised when `libaasm.so` fails to load, create a plan, bind, or enqueue."""


def find_libaasm(explicit_path: str | Path | None = None) -> Path | None:
    """Locate `libaasm.so` without requiring CUDA Toolkit or PyTorch at link time."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    env_path = os.environ.get("AASM_LIB_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())

    pkg_dir = Path(__file__).resolve().parent
    candidates.extend([
        pkg_dir / "bin" / "libaasm.so",
        pkg_dir.parent.parent / "runner" / "libaasm.so",
        Path.home() / ".cache" / "aasm" / "bin" / "libaasm.so",
        Path("/opt/aasm/libaasm.so"),
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _serialized(method: Callable[..., Any]) -> Callable[..., Any]:
    """All owners of a runtime share its lock through the last enqueue or teardown."""
    @functools.wraps(method)
    def locked(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


class NativeRuntime:
    """Thread-safe `ctypes` interface to `libaasm.so` (`runner/aasm_abi.h`)."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        resolved = find_libaasm(lib_path)
        if resolved is None:
            raise AasmRuntimeError(
                "Could not locate `libaasm.so`. Run `make -C runner` or `aasm worker start` "
                "(or set AASM_LIB_PATH=/path/to/libaasm.so)."
            )
        self.lib_path = resolved
        self._lib = ctypes.CDLL(str(resolved))
        self._bind_symbols()
        ver = int(self._lib.aasm_abi_version())
        if ver != AASM_ABI_VERSION:
            raise AasmRuntimeError(f"libaasm ABI mismatch: expected {AASM_ABI_VERSION}, got {ver}")
        self._lock = threading.RLock()
        self._plans: dict[str, "NativePlan"] = {}

    def _bind_symbols(self) -> None:
        lib = self._lib
        lib.aasm_abi_version.argtypes = []
        lib.aasm_abi_version.restype = ctypes.c_uint32

        lib.aasm_plan_create_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(_AasmImageV1),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.aasm_plan_create_v1.restype = ctypes.c_int32

        lib.aasm_bind_v1.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_AasmSpanV1),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.aasm_bind_v1.restype = ctypes.c_int32

        lib.aasm_enqueue_v1.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.aasm_enqueue_v1.restype = ctypes.c_int32

        lib.aasm_binding_destroy_v1.argtypes = [ctypes.c_void_p]
        lib.aasm_binding_destroy_v1.restype = None

        lib.aasm_plan_destroy_v1.argtypes = [ctypes.c_void_p]
        lib.aasm_plan_destroy_v1.restype = None

        lib.aasm_last_error_v1.argtypes = []
        lib.aasm_last_error_v1.restype = ctypes.c_char_p

    def last_error(self) -> str:
        raw = self._lib.aasm_last_error_v1()
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _check(self, rc: int, op: str) -> None:
        if rc != 0:
            name = AASM_ERROR_NAMES.get(rc, f"ERR_{rc}")
            detail = self.last_error()
            raise AasmRuntimeError(f"{op} failed: {name} ({rc})" + (f" — {detail}" if detail else ""))

    @_serialized
    def create_plan(self, program_json: dict[str, Any] | bytes | str, images: list[bytes], cache_key: str | None = None) -> "NativePlan":
        if cache_key is not None:
            existing = self._plans.get(cache_key)
            if existing is not None and not existing.closed:
                return existing

        if isinstance(program_json, dict):
            json_bytes = json.dumps(program_json, sort_keys=True, separators=(",", ":")).encode("utf-8")
        elif isinstance(program_json, str):
            json_bytes = program_json.encode("utf-8")
        else:
            json_bytes = bytes(program_json)

        c_bufs = [ctypes.create_string_buffer(img, len(img)) for img in images]
        c_imgs = (_AasmImageV1 * len(c_bufs))()
        for i, buf in enumerate(c_bufs):
            c_imgs[i].data = ctypes.cast(buf, ctypes.c_void_p)
            c_imgs[i].size = len(images[i])

        out_ptr = ctypes.c_void_p(0)
        rc = self._lib.aasm_plan_create_v1(
            ctypes.c_char_p(json_bytes),
            len(json_bytes),
            c_imgs,
            len(c_bufs),
            ctypes.byref(out_ptr),
        )
        self._check(rc, "aasm_plan_create_v1")
        plan = NativePlan(self, out_ptr, program_json if isinstance(program_json, dict) else json.loads(json_bytes))
        if cache_key is not None:
            self._plans[cache_key] = plan
        return plan


class NativePlan:
    """Owns an `aasm_plan_v1*` and its loaded CUDA modules/functions."""

    def __init__(self, rt: NativeRuntime, handle: ctypes.c_void_p, program: dict[str, Any]) -> None:
        self._rt = rt
        self._lock = rt._lock
        self.owners = 0
        self._handle = handle
        self.program = program
        self.closed = False
        # Sorted contract buffers then sorted scratch buffers — exact ABI span ordering!
        contract_bufs = program.get("contract", {}).get("buffers", {})
        scratch_bufs = program.get("plan", {}).get("scratch", {})
        self.contract_buffer_names: list[str] = sorted(contract_bufs.keys())
        self.scratch_buffer_names: list[str] = sorted(scratch_bufs.keys())
        self.span_order: list[str] = self.contract_buffer_names + self.scratch_buffer_names
        self._bindings_cache: dict[tuple[tuple[int, int], ...], "NativeBinding"] = {}  # least recently used first
        self._pinned_bindings: dict[tuple[tuple[int, int], ...], "NativeBinding"] = {}

    @_serialized
    def bind(
        self,
        spans: list[tuple[int, int]],
        *,
        pin: bool = False,
        synchronize: Callable[[], None] | None = None,
    ) -> "NativeBinding":
        """Return the binding for these buffer addresses, creating it if needed.

        A binding must outlive every launch and every CUDA graph that uses it. ``pin`` keeps it until the plan
        is closed: use it for anything captured in a graph. Other bindings are dropped once the cache is full,
        after calling ``synchronize`` to wait for outstanding launches; without ``synchronize`` none is dropped.
        """
        if self.closed:
            raise AasmRuntimeError("Cannot bind a destroyed NativePlan")
        if len(spans) != len(self.span_order):
            raise AasmRuntimeError(
                f"Span count mismatch: expected {len(self.span_order)} ({self.span_order}), got {len(spans)}"
            )
        key = tuple((int(p), int(c)) for p, c in spans)
        binding = self._pinned_bindings.get(key)
        if binding is None:
            binding = self._bindings_cache.pop(key, None)
        if binding is None or binding.closed:
            binding = self._create_binding(spans)
        if pin:
            self._pinned_bindings[key] = binding
        elif key not in self._pinned_bindings:
            self._bindings_cache[key] = binding
            if len(self._bindings_cache) > MAX_CACHED_BINDINGS and synchronize is not None:
                synchronize()
                for old in list(self._bindings_cache)[: len(self._bindings_cache) // 2]:  # half, so waits stay rare
                    self._bindings_cache.pop(old).close()
        return binding

    def _create_binding(self, spans: list[tuple[int, int]]) -> "NativeBinding":
        c_spans = (_AasmSpanV1 * len(spans))()
        for i, (ptr, cap) in enumerate(spans):
            c_spans[i].device_ptr = int(ptr)
            c_spans[i].capacity_bytes = int(cap)
        out_b = ctypes.c_void_p(0)
        rc = self._rt._lib.aasm_bind_v1(self._handle, c_spans, len(spans), ctypes.byref(out_b))
        self._rt._check(rc, "aasm_bind_v1")
        return NativeBinding(self, out_b)

    @_serialized
    def close(self) -> None:
        """Destroy the plan and its bindings. The caller first waits for their launches and drops their graphs."""
        if not self.closed:
            for cache in (self._bindings_cache, self._pinned_bindings):
                for b in cache.values():
                    b.close()
                cache.clear()
            if self._handle:
                self._rt._lib.aasm_plan_destroy_v1(self._handle)
                self._handle = ctypes.c_void_p(0)
            self.closed = True


class NativeBinding:
    """Owns an `aasm_binding_v1*` holding argument tuples and TMA descriptors."""

    def __init__(self, plan: NativePlan, handle: ctypes.c_void_p) -> None:
        self._plan = plan
        self._lock = plan._lock
        self._handle = handle
        self.closed = False

    @_serialized
    def enqueue(self, stream_ptr: int) -> None:
        if self.closed:
            raise AasmRuntimeError("Cannot enqueue a destroyed NativeBinding")
        rc = self._plan._rt._lib.aasm_enqueue_v1(self._handle, int(stream_ptr))
        self._plan._rt._check(rc, "aasm_enqueue_v1")

    @_serialized
    def close(self) -> None:
        if not self.closed and self._handle:
            self._plan._rt._lib.aasm_binding_destroy_v1(self._handle)
            self._handle = ctypes.c_void_p(0)
            self.closed = True


@dataclass
class PatchStats:
    hits: int = 0
    graph_replays: int = 0
    fallbacks: dict[str, int] = field(default_factory=dict)

    def record_fallback(self, reason: str) -> None:
        self.fallbacks[reason] = self.fallbacks.get(reason, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "graph_replays": self.graph_replays,
            "fallbacks": dict(self.fallbacks),
            "total_calls": self.hits + sum(self.fallbacks.values()),
        }


def _alignment_guards(guards: dict[str, Any]) -> dict[str, int]:
    """Required alignments by tensor name. Older packs spell the key ``alignments``."""
    return {**(guards.get("alignments") or {}), **(guards.get("alignment") or {})}


def _physical_shape(contract: dict[str, Any], spec: dict[str, Any]) -> tuple[int, ...]:
    shape = tuple(int(d) for d in spec.get("shape", []))
    return (int(contract.get("steps", 1)), *shape) if spec.get("axis") == "step" else shape


def _dim_matches(got: int, want: Any) -> bool:
    """``want`` is an exact size or a range such as ``{"min": 16, "max": 8192, "multiple_of": 16}``."""
    if not isinstance(want, dict):
        return got == int(want)
    if not want.keys() <= {"min", "max", "multiple_of"}:
        return False  # a limit this version does not know cannot be shown to hold
    multiple = want.get("multiple_of", 1)
    return (type(multiple) is int and multiple > 0 and got % multiple == 0
            and want.get("min", got) <= got <= want.get("max", got))


def _shape_matches(got: list[int], want: Any) -> bool:
    return len(got) == len(want) and all(_dim_matches(g, w) for g, w in zip(got, want))


def check_tensor_guards(
    *,
    tensors_by_name: dict[str, Any],
    guards: dict[str, Any],
    training: bool,
    grad_enabled: bool,
    device_type: str,
    sm_arch: str | None,
    available_targets: set[str],
    weight_versions_expected: dict[str, tuple[int, int]] | None = None,
    weight_versions_current: dict[str, tuple[int, int]] | None = None,
    autocast_enabled: bool = False,
) -> tuple[bool, str | None]:
    """Pure-Python guard checker enforcing zero-silent-corruption fallback before enqueue.

    Works on real `torch.Tensor` objects as well as lightweight duck-typed test tensors
    exposing `.shape`, `.dtype`, `.is_contiguous()`, `.data_ptr()`, `.device.type`.

    `guards["shapes"]` holds exact shapes. An entry in `guards["shape_ranges"]` replaces the exact shape of
    that tensor; each of its dimensions is an integer or a `{"min", "max", "multiple_of"}` range.
    """
    if training and not guards.get("training_allowed", False):
        return False, "training_mode"
    if grad_enabled and not guards.get("grad_allowed", False):
        return False, "grad_enabled"
    if autocast_enabled and not guards.get("autocast_allowed", False):
        return False, "autocast_enabled"
    if device_type != "cuda" and not guards.get("allow_non_cuda_executor", False):
        return False, f"device:{device_type}"
    if sm_arch is not None and available_targets and sm_arch not in available_targets:
        return False, f"arch_missing:{sm_arch}"

    if weight_versions_expected and weight_versions_current is not None:
        if weight_versions_expected != weight_versions_current:
            return False, "weight_mutated_or_moved"

    expected_shapes: dict[str, list[Any]] = {**(guards.get("shapes") or {}), **(guards.get("shape_ranges") or {})}
    expected_dtypes: dict[str, str] = guards.get("dtypes") or {}
    expected_align = _alignment_guards(guards)
    require_contig = bool(guards.get("contiguous_required", True))

    seen_ptrs: dict[int, str] = {}
    for name, exp_shape in expected_shapes.items():
        t = tensors_by_name.get(name)
        if t is None or not hasattr(t, "shape") or not hasattr(t, "dtype"):
            return False, f"missing_buffer:{name}"
        got_shape = [int(d) for d in t.shape]
        if not _shape_matches(got_shape, exp_shape):
            return False, f"shape_mismatch:{name}:{got_shape}!={exp_shape}"
        got_dt = TORCH_DTYPE_STR_TO_AASM.get(str(t.dtype), str(t.dtype))
        exp_dt = expected_dtypes.get(name)
        if exp_dt is not None and got_dt != exp_dt:
            return False, f"dtype_mismatch:{name}:{got_dt}!={exp_dt}"
        if require_contig and hasattr(t, "is_contiguous") and not t.is_contiguous():
            return False, f"non_contiguous:{name}"
        ptr = int(t.data_ptr()) if hasattr(t, "data_ptr") else 0
        align = int(expected_align.get(name, 1))
        if align > 1 and ptr != 0 and (ptr % align) != 0:
            return False, f"alignment:{name}:{ptr}%{align}"
        if ptr != 0:
            if ptr in seen_ptrs and not guards.get("allow_aliasing", False):
                return False, f"aliasing:{name}=={seen_ptrs[ptr]}"
            seen_ptrs[ptr] = name

    return True, None


def _verify_pack_trust(
    manifest: dict[str, Any],
    *,
    require_trust: str,
    allow_unsigned: bool,
    trusted_pubkeys: list[str] | None = None,
    pack_path: Path | None = None,
) -> tuple[bool, str]:
    """Verify `.aasm-pack` trust tier and Ed25519 signature via `pack.py` / `crypto.py`."""
    tier = str(manifest.get("trust_tier", "unsigned"))
    if tier == "self-attested":
        return False, "self-attested contracts cannot be installed into a runtime"

    sig = manifest.get("signature")
    if sig is None:
        if allow_unsigned:
            return True, "unsigned_allowed"
        return False, "pack is unsigned (pass allow_unsigned=True only for local development)"

    if pack_path is not None:
        from . import pack as aasm_pack

        rep = aasm_pack.verify_pack_signatures(pack_path, trusted_keys=trusted_pubkeys)
        if not rep.get("ok"):
            return False, str(rep.get("message") or rep.get("reason") or "pack signature verification failed")
        eff = str(rep.get("effective_trust_tier", "unsigned"))
        if not allow_unsigned and TRUST_RANK.get(eff, 0) < TRUST_RANK.get(require_trust, 1):
            return False, f"effective trust_tier '{eff}' is below required '{require_trust}'"
        return True, "verified"

    from . import crypto as aasm_crypto

    exp = aasm_crypto.explain_verification(manifest, pubkey=trusted_pubkeys)
    if not exp.get("ok"):
        return False, f"Ed25519 signature verification failed: {exp.get('reason')}"
    eff = "project-verified" if trusted_pubkeys else tier
    if not allow_unsigned and TRUST_RANK.get(eff, 0) < TRUST_RANK.get(require_trust, 1):
        return False, f"pack trust_tier '{eff}' is below required '{require_trust}'"
    return True, "verified"


def _load_pack_bundle(pack: str | Path | dict[str, Any]) -> tuple[dict[str, Any], dict[str, bytes], Path | None]:
    """Load an `.aasm-pack` directory, tarball, JSON manifest, or dict into `(manifest, images, path)`."""
    if isinstance(pack, dict):
        manifest = dict(pack)
        raw_imgs = manifest.pop("_images", {})
        return manifest, {str(k): bytes(v) for k, v in raw_imgs.items()}, None

    p = Path(pack).expanduser().resolve()
    if p.is_dir() or p.suffix in {".tgz", ".gz", ".tar"} or p.name.endswith(".aasm-pack"):
        if p.is_dir() and not (p / "manifest.json").is_file():
            raise FileNotFoundError(f"Pack manifest not found: {p / 'manifest.json'}")
        # Use Track B's strict pack loader (rejects weights/pickles/bad paths) when possible
        try:
            from . import pack as aasm_pack

            loaded = aasm_pack.load_pack(p)
            try:
                imgs = {digest: loaded.image_bytes(digest) for digest in loaded.images}
                return dict(loaded.manifest), imgs, p
            finally:
                loaded.close()
        except Exception:
            if not p.is_dir():
                raise
            manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            images: dict[str, bytes] = {}
            img_dir = p / "images"
            if img_dir.is_dir():
                for f in sorted(img_dir.iterdir()):
                    if f.is_file() and f.suffix in {".cubin", ".ptx", ""}:
                        data = f.read_bytes()
                        digest = hashlib.sha256(data).hexdigest()
                        images[digest] = data
                        images[f.stem] = data
            return manifest, images, None
    if p.is_file():
        manifest = json.loads(p.read_text(encoding="utf-8"))
        return manifest, {}, None
    raise FileNotFoundError(f"Pack path not found: {p}")


def _capture_weight_versions(module: Any) -> dict[str, tuple[int, int]]:
    """Address and version counter of every parameter of ``module`` and its children."""
    out: dict[str, tuple[int, int]] = {}
    if hasattr(module, "named_parameters"):
        for name, p in module.named_parameters(recurse=True):
            ver = int(getattr(p, "_version", 0))
            ptr = int(p.data_ptr()) if hasattr(p, "data_ptr") else id(p)
            out[name] = (ptr, ver)
    return out


def _named_weights(module: Any) -> dict[str, Any]:
    """Parameters and buffers of ``module`` and its children, under every name a contract buffer may use.

    ``gate_proj.weight`` is also ``gate_proj_weight``, because contract buffer names cannot contain dots, and
    each name also exists with a ``w_`` prefix. A flat name that two tensors share is left out.
    """
    exact: dict[str, Any] = {}
    for listing in ("named_parameters", "named_buffers"):
        if hasattr(module, listing):
            for name, tensor in getattr(module, listing)(recurse=True):
                exact.setdefault(name, tensor)
    flat: dict[str, Any] = {}
    for name, tensor in exact.items():
        key = name.replace(".", "_")
        flat[key] = None if key in flat else tensor
    out: dict[str, Any] = {}
    for table in (flat, exact):  # later entries win: a module's own name beats a derived one
        for prefix in ("w_", ""):
            out.update({prefix + name: tensor for name, tensor in table.items() if tensor is not None})
    return out


@dataclass
class _Match:
    """Outcome of the guard checks for one call. ``reason`` is None when the pack may run."""

    reason: str | None
    tensors: dict[str, Any]
    torch_mod: Any
    first_tensor: Any
    sm_arch: str | None


@dataclass
class _CapturedGraph:
    graph: Any
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    binding: NativeBinding


def _synchronize(device: str) -> None:
    import torch

    torch.cuda.synchronize(device)


class _PatchedRegionRunner:
    """Wraps one original module with guarded native execution and clean fallback."""

    def __init__(
        self,
        orig_module: Any,
        module_path: str,
        manifest: dict[str, Any],
        images: dict[str, bytes],
        *,
        native_rt: NativeRuntime | None = None,
        custom_executor: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
        use_cuda_graph: bool = False,
        register_custom_op: bool = True,
    ) -> None:
        self.orig_module = orig_module
        self.module_path = module_path
        self.manifest = manifest
        self.images = images
        self.guards: dict[str, Any] = dict(manifest.get("guards", {}))
        self.targets: dict[str, Any] = dict(manifest.get("targets", {}))
        self.native_rt = native_rt
        self._lock = native_rt._lock if native_rt is not None else threading.RLock()
        self.closed = False
        self.custom_executor = custom_executor
        self.use_cuda_graph = use_cuda_graph
        self.stats = PatchStats()
        self._weight_versions = _capture_weight_versions(orig_module)
        self._compiled_guards = {arch: self._effective_guards(arch) for arch in self.targets}
        self._scratch_tensors: dict[str, Any] = {}
        self._plans: dict[tuple[str, str], NativePlan] = {}  # by SM arch and device
        self._graph: dict[tuple[Any, ...], _CapturedGraph] = {}  # by SM arch, device and input shapes
        self._custom_op_name: str | None = None
        if register_custom_op:
            self._maybe_register_custom_op()

    def _maybe_register_custom_op(self) -> None:
        try:
            import torch
            if not hasattr(torch, "library") or not hasattr(torch.library, "custom_op"):
                return
            pack_id = str(self.manifest.get("pack_id", "region"))
            safe = "".join(c if c.isalnum() or c == "_" else "_" for c in f"{pack_id}_{self.module_path}")[:48]
            op_name = f"aasm::{safe}_{abs(hash(id(self))) % 100000}"

            @torch.library.custom_op(op_name, mutates_args=())
            def _aasm_op(x: torch.Tensor) -> torch.Tensor:
                return self._execute_single_tensor_fastpath(x)

            @_aasm_op.register_fake
            def _aasm_op_fake(x: torch.Tensor) -> torch.Tensor:
                out_shapes = self.guards.get("shapes", {})
                out_shape = out_shapes.get("out") or out_shapes.get("out_0") or list(x.shape)
                return x.new_empty(tuple(int(d) for d in out_shape))

            self._custom_op_name = op_name
        except Exception:
            self._custom_op_name = None

    def _execute_single_tensor_fastpath(self, x: Any) -> Any:
        return self.orig_module(x)

    @_serialized
    def _get_or_load_plan(self, sm_arch: str, device: str = "cuda") -> NativePlan:
        """Load the plan into the current CUDA context, which must be the one of ``device``."""
        if (sm_arch, device) in self._plans:
            return self._plans[sm_arch, device]
        if self.native_rt is None:
            raise AasmRuntimeError("NativeRuntime not initialized")
        target_entry = self.targets[sm_arch]
        program = target_entry["program_json"]
        img_hashes: list[str] = list(program.get("plan", {}).get("images", []))
        img_blobs: list[bytes] = []
        for h in img_hashes:
            if h not in self.images:
                raise AasmRuntimeError(f"Pack image missing for digest {h}")
            img_blobs.append(self.images[h])
        # Layers patched with one pack share its plan. The digest keeps packs that share an id apart.
        digest = hashlib.sha256(json.dumps(program, sort_keys=True).encode("utf-8")).hexdigest()
        cache_key = f"{self.manifest.get('pack_id', 'pack')}:{sm_arch}:{device}:{digest}"
        plan = self.native_rt.create_plan(program, img_blobs, cache_key=cache_key)
        plan.owners += 1
        self._plans[sm_arch, device] = plan
        return plan

    def _resolve_inputs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        contract_bufs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tensors: dict[str, Any] = {}
        # 1. Bind positional/keyword args using orig_module.forward signature when available
        try:
            fwd = getattr(self.orig_module, "forward", self.orig_module)
            sig = inspect.signature(fwd)
            bound = sig.bind_partial(*args, **kwargs)
            for pname, val in bound.arguments.items():
                tensors[pname] = val
        except (TypeError, ValueError):
            pass

        # 2. Always populate generic aliases and exact kwarg names
        if len(args) == 1:
            tensors.setdefault("in", args[0])
            tensors.setdefault("in_0", args[0])
        else:
            for i, a in enumerate(args):
                tensors.setdefault(f"in_{i}", a)
        for k, v in kwargs.items():
            tensors[k] = v
            tensors.setdefault(f"in_{k}", v)

        # 3. Parameters and buffers of the module and its children
        for name, tensor in _named_weights(self.orig_module).items():
            tensors.setdefault(name, tensor)

        # 4. Explicit input_names mapping from manifest metadata/guards if provided
        explicit_names = self.guards.get("input_names") or (self.manifest.get("metadata") or {}).get("input_names")
        if isinstance(explicit_names, (list, tuple)):
            for idx, name in enumerate(explicit_names):
                if idx < len(args):
                    tensors[str(name)] = args[idx]

        # 5. Positional fallback for contract `in` buffers not yet bound by name
        if isinstance(contract_bufs, dict) and args:
            in_names = [
                bname
                for bname, bspec in contract_bufs.items()
                if bspec.get("role") in {"in", "state", "inout"} and bname not in tensors
            ]
            assigned = {id(tensors[n]) for n in contract_bufs if n in tensors}
            remaining = [a for a in args if id(a) not in assigned]
            if len(in_names) == len(remaining):
                for bname, a in zip(in_names, remaining):
                    tensors[bname] = a

        return tensors

    def _effective_guards(self, sm_arch: str | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Merge explicit manifest guards with exact buffer shapes/dtypes/alignments from the target contract."""
        target_entry = self.targets.get(sm_arch) if sm_arch else None
        program = target_entry.get("program_json") if isinstance(target_entry, dict) else None
        contract_bufs = (program.get("contract") or {}).get("buffers") if isinstance(program, dict) else None
        if not isinstance(contract_bufs, dict):
            return self.guards, None

        merged = dict(self.guards)
        shapes = dict(merged.get("shapes") or {})
        dtypes = dict(merged.get("dtypes") or {})
        aligns = _alignment_guards(merged)
        ranges = dict(merged.get("shape_ranges") or {})
        for bname, bspec in contract_bufs.items():
            dtype = bspec["dtype"]
            if dtypes.get(bname, dtype) != dtype:
                raise ValueError(f"contract dtype mismatch for {bname}")
            alignment = int(bspec.get("alignment", 1))
            for alias in ("alignment", "alignments"):
                align = (merged.get(alias) or {}).get(bname, alignment)
                if type(align) is not int or align < alignment or align % alignment:
                    raise ValueError(f"contract alignment weakened for {bname}")
                aligns[bname] = math.lcm(aligns.get(bname, alignment), align)
            physical = list(_physical_shape(program["contract"], bspec))
            if bname in shapes and shapes[bname] != physical:
                raise ValueError(f"contract shape mismatch for {bname}")
            if bname in ranges and not _shape_matches(physical, ranges[bname]):
                raise ValueError(f"contract shape outside guard range for {bname}")
            if bspec.get("role") == "out":
                shapes.pop(bname, None)
                ranges.pop(bname, None)
                continue
            shapes[bname] = physical
            dtypes[bname] = dtype
        merged["shape_ranges"] = ranges
        merged["contiguous_required"] = True
        merged["shapes"] = shapes
        merged["dtypes"] = dtypes
        merged["alignment"] = aligns
        return merged, contract_bufs

    def _static_plan_mismatch(self, tensors: dict[str, Any], program: dict[str, Any]) -> str | None:
        """A compiled plan works on fixed sizes, whatever range of shapes the pack's guards allow."""
        contract = program["contract"]
        for name, spec in contract["buffers"].items():
            if spec.get("role") == "out":
                continue
            if name not in tensors:
                return f"missing_buffer:{name}"
            got = [int(d) for d in tensors[name].shape]
            want = list(_physical_shape(contract, spec))
            if got != want:
                return f"static_plan_shape:{name}:{got}!={want}"
        return None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        found = self.match(args, kwargs)
        if found.reason is not None:
            self.stats.record_fallback(found.reason)
            return self.orig_module(*args, **kwargs)
        return self.run(found, args, kwargs)

    def match(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _Match:
        """Check every guard for this call. Nothing is enqueued and no counter changes."""
        training = bool(getattr(self.orig_module, "training", False))
        grad_enabled = False
        autocast_enabled = False
        device_type = "cpu"
        sm_arch: str | None = None
        torch_mod = None

        try:
            import torch
            torch_mod = torch
            grad_enabled = bool(torch.is_grad_enabled())
            autocast_enabled = bool(torch.is_autocast_enabled())
        except ImportError:
            pass

        # Determine device & SM arch from first tensor argument
        first_tensor = next(
            (a for a in (*args, *kwargs.values()) if hasattr(a, "device")),
            None,
        )
        if first_tensor is not None and hasattr(first_tensor, "device"):
            device_type = str(first_tensor.device.type)
            if device_type == "cuda" and torch_mod is not None:
                maj, min_ = torch_mod.cuda.get_device_capability(first_tensor.device)
                sm_arch = f"sm_{maj}{min_}"
                if sm_arch not in self.targets and f"{sm_arch}a" in self.targets:
                    sm_arch = f"{sm_arch}a"

        if self.closed:
            return _Match("closed", {}, torch_mod, first_tensor, sm_arch)
        if self.custom_executor is None and (sm_arch is None or self.native_rt is None):
            return _Match("native_unavailable", {}, torch_mod, first_tensor, sm_arch)
        eff_guards, contract_bufs = self._compiled_guards.get(sm_arch, (self.guards, None))
        tensors_by_name = self._resolve_inputs(args, kwargs, contract_bufs=contract_bufs)

        # Keep only contract-relevant tensors (or all tensors when no contract_bufs) for aliasing checks
        if isinstance(contract_bufs, dict):
            guard_tensors = {
                bname: tensors_by_name[bname]
                for bname, bspec in contract_bufs.items()
                if bspec.get("role") != "out" and bname in tensors_by_name
            }
            for name, spec in contract_bufs.items():
                if spec["role"] == "out":
                    continue
                tensor = guard_tensors.get(name)
                if tensor is None:
                    return _Match(f"missing_buffer:{name}", tensors_by_name, torch_mod, first_tensor, sm_arch)
                if str(getattr(tensor, "device", None)) != str(first_tensor.device):
                    return _Match(f"device_mismatch:{name}", tensors_by_name, torch_mod, first_tensor, sm_arch)
        else:
            # Deduplicate alias keys (e.g. `in` & `in_0` pointing to the same single input arg)
            seen_ids: set[int] = set()
            guard_tensors = {}
            for k, v in tensors_by_name.items():
                if k in (eff_guards.get("shapes") or {}) or k in (eff_guards.get("dtypes") or {}):
                    guard_tensors[k] = v
                    seen_ids.add(id(v))
            for k, v in tensors_by_name.items():
                if id(v) not in seen_ids:
                    guard_tensors[k] = v
                    seen_ids.add(id(v))

        curr_w_ver = _capture_weight_versions(self.orig_module)
        expected = self._weight_versions
        if contract_bufs:
            # State parameters change version on every successful writeback.
            writable = {int(guard_tensors[n].data_ptr()) for n, spec in contract_bufs.items()
                        if spec["role"] in {"state", "inout"}}
            if writable:
                expected = {n: v for n, v in expected.items() if v[0] not in writable}
                curr_w_ver = {n: v for n, v in curr_w_ver.items() if v[0] not in writable}
        ok, reason = check_tensor_guards(
            tensors_by_name=guard_tensors,
            guards=eff_guards,
            training=training,
            grad_enabled=grad_enabled,
            device_type=device_type,
            sm_arch=sm_arch,
            available_targets=set(self.targets.keys()),
            weight_versions_expected=expected,
            weight_versions_current=curr_w_ver,
            autocast_enabled=autocast_enabled,
        )
        if not ok:
            reason = reason or "guard_miss"
        elif contract_bufs is not None and sm_arch is not None:
            reason = self._static_plan_mismatch(tensors_by_name, self.targets[sm_arch]["program_json"])
        return _Match(reason, tensors_by_name, torch_mod, first_tensor, sm_arch)

    @_serialized
    def run(self, found: _Match, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Execute the pack for a call that passed :meth:`match`."""
        if self.closed:
            return self.orig_module(*args, **kwargs)
        tensors_by_name, torch_mod, sm_arch = found.tensors, found.torch_mod, found.sm_arch

        # Custom test/mock executor path (zero-GPU verification of runtime guard & dispatch)
        if self.custom_executor is not None:
            self.stats.hits += 1
            return self.custom_executor(tensors_by_name, self.manifest)

        # Native `libaasm.so` GPU execution path (PyTorch + active CUDA stream)
        assert torch_mod is not None and found.first_tensor is not None and sm_arch is not None
        device = found.first_tensor.device
        with torch_mod.cuda.device(device):
            if torch_mod.cuda.is_current_stream_capturing():
                # No graph owner is exposed here to retain/release a native binding safely.
                self.stats.record_fallback("external_capture")
                return self.orig_module(*args, **kwargs)
            stream = int(torch_mod.cuda.current_stream(device).cuda_stream)
            plan = self._get_or_load_plan(sm_arch, str(device))
            contract_bufs = plan.program["contract"]["buffers"]
            scratch_bufs = plan.program["plan"].get("scratch", {})

            outputs: dict[str, Any] = {}
            for bname, bspec in contract_bufs.items():
                if bspec["role"] == "out":
                    dt = getattr(torch_mod, AASM_DTYPE_TO_TORCH_NAME[bspec["dtype"]])
                    shape = _physical_shape(plan.program["contract"], bspec)
                    outputs[bname] = torch_mod.empty(shape, dtype=dt, device=device)

            # CUDA work remains outstanding after enqueue. Never share scratch across streams.
            scratch: dict[str, Any] = {}
            for sname, sbytes in scratch_bufs.items():
                key = f"{device}:{stream}:{sname}:{sbytes}"
                if key not in self._scratch_tensors:
                    self._scratch_tensors[key] = torch_mod.empty(int(sbytes), dtype=torch_mod.uint8, device=device)
                scratch[sname] = self._scratch_tensors[key]

            if not self.use_cuda_graph:
                spans = self._spans(plan, {**tensors_by_name, **outputs}, scratch)
                binding = plan.bind(spans, synchronize=lambda: _synchronize(str(device)))
                binding.enqueue(stream)
            else:
                self._replay(found, plan, outputs, scratch)
                self.stats.graph_replays += 1
            self.stats.hits += 1

        if len(outputs) == 1:
            return next(iter(outputs.values()))
        return tuple(outputs[k] for k in sorted(outputs.keys()))

    @staticmethod
    def _spans(plan: NativePlan, buffers: dict[str, Any], scratch: dict[str, Any]) -> list[tuple[int, int]]:
        """Address and size of every buffer in ABI order: sorted contract buffers, then sorted scratch buffers."""
        tensors = [buffers[n] for n in plan.contract_buffer_names] + [scratch[n] for n in plan.scratch_buffer_names]
        return [(int(t.data_ptr()), int(t.numel() * t.element_size())) for t in tensors]

    def _replay(self, found: _Match, plan: NativePlan, outputs: dict[str, Any], scratch: dict[str, Any]) -> None:
        """Run the plan from a CUDA graph over private input and output storage, capturing it on first use."""
        torch_mod, device = found.torch_mod, found.first_tensor.device
        roles = {n: spec["role"] for n, spec in plan.program["contract"]["buffers"].items()}
        bound = {n: found.tensors[n] for n in plan.contract_buffer_names if n not in outputs}
        params = getattr(self.orig_module, "named_parameters", None)
        fixed = {id(p) for _, p in params(recurse=True)} if params is not None else set()
        inputs = {n: t for n, t in bound.items() if roles[n] != "weight" or id(t) not in fixed}
        stream = torch_mod.cuda.current_stream(device)
        key = (found.sm_arch, str(device), int(stream.cuda_stream), tuple((n, tuple(t.shape)) for n, t in inputs.items()))
        captured = self._graph.get(key)
        if captured is None:
            static_in = {n: t.clone() for n, t in inputs.items()}
            static_out = {n: t.clone() for n, t in outputs.items()}
            # A private binding belongs to this graph alone, never to the LRU.
            binding = plan._create_binding(self._spans(plan, {**bound, **static_in, **static_out}, scratch))
            try:
                cap_stream = torch_mod.cuda.Stream(device=device)
                cap_stream.wait_stream(stream)
                with torch_mod.cuda.stream(cap_stream):
                    binding.enqueue(int(cap_stream.cuda_stream))
                stream.wait_stream(cap_stream)
                graph = torch_mod.cuda.CUDAGraph()
                with torch_mod.cuda.graph(graph, stream=cap_stream):
                    binding.enqueue(int(cap_stream.cuda_stream))
                captured = self._graph[key] = _CapturedGraph(graph, static_in, static_out, binding)
            except BaseException:
                _synchronize(str(device))
                binding.close()
                raise

        for n, static in captured.inputs.items():
            static.copy_(inputs[n])
        captured.graph.replay()
        for n, out in outputs.items():
            out.copy_(captured.outputs[n])
        for n, tensor in inputs.items():
            if roles[n] in {"inout", "state"}:  # the graph updated its private copy
                tensor.copy_(captured.inputs[n])

    @_serialized
    def drop_graphs(self) -> None:
        for device in {key[1] for key in self._graph}:
            _synchronize(device)
        for captured in self._graph.values():
            captured.graph = None
            captured.binding.close()
        self._graph.clear()

    @_serialized
    def close(self) -> None:
        """Drain each stream before releasing graphs, scratch and shared plan ownership."""
        self.closed = True
        self.drop_graphs()
        for (_, device), plan in self._plans.items():
            _synchronize(device)
            plan.owners -= 1
            if not plan.owners:
                plan.close()
        self._plans.clear()
        self._scratch_tensors.clear()


class _BucketedRegionRunner:
    """Several packs on one module, for example one per prompt length.

    The first pack whose guards match the call runs it. If none matches, the original module does.
    """

    def __init__(self, runners: list[_PatchedRegionRunner]) -> None:
        self.runners = runners
        self.orig_module = runners[0].orig_module
        self._misses = PatchStats()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        reasons: list[str] = []
        for runner in self.runners:
            found = runner.match(args, kwargs)
            if found.reason is None:
                return runner.run(found, args, kwargs)
            reasons.append(found.reason)
        self._misses.record_fallback(reasons[0] if len(set(reasons)) == 1 else "no_bucket_matched")
        return self.orig_module(*args, **kwargs)

    @property
    def stats(self) -> PatchStats:
        total = PatchStats()
        for part in (self._misses, *(r.stats for r in self.runners)):
            total.hits += part.hits
            total.graph_replays += part.graph_replays
            for reason, count in part.fallbacks.items():
                total.fallbacks[reason] = total.fallbacks.get(reason, 0) + count
        return total

    def drop_graphs(self) -> None:
        for runner in self.runners:
            runner.drop_graphs()

    def close(self) -> None:
        self.drop_graphs()
        for runner in self.runners:
            runner.close()


def _make_module_wrapper(runner: _PatchedRegionRunner | _BucketedRegionRunner) -> Any:
    """Wrap a region runner in a `torch.nn.Module` subclass when torch is present."""
    try:
        import torch

        class _AasmPatchedModule(torch.nn.Module):
            def __init__(self, r: _PatchedRegionRunner | _BucketedRegionRunner) -> None:
                super().__init__()
                self.orig_module = r.orig_module
                self._aasm_runner = r

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                return self._aasm_runner(*args, **kwargs)

        return _AasmPatchedModule(runner)
    except ImportError:
        return runner


def _set_submodule(root: Any, dotted_path: str, new_module: Any) -> None:
    parts = dotted_path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _get_submodule(root: Any, dotted_path: str) -> Any:
    cur = root
    for part in dotted_path.split("."):
        cur = getattr(cur, part)
    return cur


def _resolve_module_paths(model: Any, pattern: str, patched: Any) -> list[str]:
    """The path itself, or every module a glob such as ``layers.*.mlp`` matches (``*`` also crosses dots).

    Modules inside an already matched or patched module are skipped, so ``layers.*`` means the layers only.
    """
    if not any(c in pattern for c in "*?["):
        return [pattern]
    if not hasattr(model, "named_modules"):
        raise ValueError(f"module_path pattern '{pattern}' needs a model with named_modules()")
    found: list[str] = []
    for name, _ in model.named_modules():
        if name and fnmatch.fnmatchcase(name, pattern) and not any(name.startswith(f"{p}.") for p in (*patched, *found)):
            found.append(name)
    if not found:
        raise ValueError(f"module_path pattern '{pattern}' matches no module")
    return found


def patch(
    model: Any,
    pack: str | Path | dict[str, Any] | list[str | Path | dict[str, Any]],
    *,
    module_path: str | None = None,
    require_trust: str = "self-signed",
    allow_unsigned: bool = False,
    trusted_pubkeys: list[str] | None = None,
    lib_path: str | Path | None = None,
    use_cuda_graph: bool = False,
    custom_executor: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
) -> Any:
    """Install one or more verified `.aasm-pack` bundles onto matching regions of `model`.

    100% reversible via `unpatch(model)`. Never modifies weights; falls back cleanly to
    the original module on any guard miss (shape, dtype, device, training, weight mutation).

    `module_path` (here or in the pack's guards) may be a glob: `layers.*.mlp` patches that block in every
    layer. Packs that target the same module are tried in list order, and the first whose guards match the
    call runs it, so a list can hold one pack per prompt length. Packs from a later `patch` call go first.
    Nothing is installed unless every pack in the call is accepted.
    """
    packs = pack if isinstance(pack, list) else [pack]
    native_rt: NativeRuntime | None = None
    if custom_executor is None:
        lib = find_libaasm(lib_path)
        if lib is not None:
            native_rt = NativeRuntime(lib)

    previous_state = getattr(model, "_aasm_patch_state", None)
    old = previous_state or {}
    state = {"originals": dict(old.get("originals", {})), "runners": dict(old.get("runners", {})),
             "installed_packs": list(old.get("installed_packs", []))}
    added: dict[str, list[_PatchedRegionRunner]] = {}
    pack_ids: list[str] = []
    for item in packs:
        manifest, images, pack_path = _load_pack_bundle(item)
        if manifest.get("schema") != "aasm-pack/1":
            raise ValueError(f"Unsupported pack schema: {manifest.get('schema')}")
        ok_trust, trust_msg = _verify_pack_trust(
            manifest,
            require_trust=require_trust,
            allow_unsigned=allow_unsigned,
            trusted_pubkeys=trusted_pubkeys,
            pack_path=pack_path,
        )
        if not ok_trust:
            raise PermissionError(f"Refusing to install pack '{manifest.get('pack_id')}': {trust_msg}")

        target_path = module_path or manifest.get("guards", {}).get("module_path") or manifest.get("module_path")
        if not target_path:
            raise ValueError(f"Pack '{manifest.get('pack_id')}' does not declare guards.module_path")

        for path in _resolve_module_paths(model, str(target_path), state["originals"]):
            if any(path.startswith(other + ".") or other.startswith(path + ".") for other in (*added, *state["originals"])):
                raise ValueError(f"overlapping patch targets at {path}")
            added.setdefault(path, []).append(_PatchedRegionRunner(
                state["originals"][path] if path in state["originals"] else _get_submodule(model, path),
                path,
                manifest,
                images,
                native_rt=native_rt,
                custom_executor=custom_executor,
                use_cuda_graph=use_cuda_graph,
                register_custom_op=False,
            ))
        pack_ids.append(manifest.get("pack_id", str(target_path)))

    wrappers = {}
    for path, runners in added.items():
        previous = state["runners"].get(path)
        if previous is not None:
            runners = runners + getattr(previous, "runners", [previous])
        runner = runners[0] if len(runners) == 1 else _BucketedRegionRunner(runners)
        state["originals"].setdefault(path, runner.orig_module)
        state["runners"][path] = runner
        wrappers[path] = _make_module_wrapper(runner)
    state["installed_packs"].extend(pack_ids)
    undo = []
    try:
        for path, wrapper in wrappers.items():
            undo.append((path, _get_submodule(model, path)))
            _set_submodule(model, path, wrapper)
        setattr(model, "_aasm_patch_state", state)
    except BaseException as exc:
        for path, previous in reversed(undo):
            try:
                if _get_submodule(model, path) is not previous:
                    _set_submodule(model, path, previous)
            except BaseException as rollback_error:
                exc.add_note(f"Could not restore {path}: {rollback_error}")
        if getattr(model, "_aasm_patch_state", None) is state:
            if previous_state is None:
                delattr(model, "_aasm_patch_state")
            else:
                setattr(model, "_aasm_patch_state", previous_state)
        raise
    for runners in added.values():
        for runner in runners:
            runner._maybe_register_custom_op()
    return model


def unpatch(model: Any) -> Any:
    """Restore every patched submodule on the model and release its plans."""
    state = getattr(model, "_aasm_patch_state", None)
    if not state:
        return model
    for path, orig in reversed(state["originals"].items()):
        _set_submodule(model, path, orig)
    for runner in state["runners"].values():
        runner.drop_graphs()
    for runner in state["runners"].values():
        runner.close()
    delattr(model, "_aasm_patch_state")
    return model


def patch_stats(model: Any) -> dict[str, Any]:
    """Return live hit/fallback/graph-replay telemetry for every patched region on `model`."""
    state = getattr(model, "_aasm_patch_state", None)
    if not state:
        return {"patched": False, "regions": {}}
    return {
        "patched": True,
        "installed_packs": list(state["installed_packs"]),
        "regions": {
            path: r.stats.to_dict() | (
                {"buckets": [{"pack_id": b.manifest.get("pack_id"), **b.stats.to_dict()} for b in r.runners]}
                if isinstance(r, _BucketedRegionRunner) else {}
            )
            for path, r in state["runners"].items()
        },
    }
