"""Drop-in PyTorch runtime & `libaasm.so` loader (`aasm.patch(model, pack=...)`).

Zero third-party dependencies at import time (Python 3.11+ stdlib only).
Loads prebuilt `libaasm.so` via `ctypes` (which itself `dlopen`s `libcuda.so.1` with zero
link-time CUDA or PyTorch dependency), verifies `.aasm-pack` Ed25519 signatures and trust
policy before loading any cubin, enforces strict runtime guards (device, SM arch, shape,
dtype, strides, alignment, aliasing, weight version, training/grad mode), enqueues the
entire native launch plan on `torch.cuda.current_stream()` (safe inside nested PyTorch or
vLLM CUDA Graph capture), and falls back cleanly to original PyTorch on any guard miss.
"""

from __future__ import annotations

import ctypes
import hashlib
import inspect
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


AASM_ABI_VERSION = 1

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
        self._lock = threading.Lock()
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

    def create_plan(self, program_json: dict[str, Any] | bytes | str, images: list[bytes], cache_key: str | None = None) -> "NativePlan":
        if cache_key is not None:
            with self._lock:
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
            with self._lock:
                self._plans[cache_key] = plan
        return plan


class NativePlan:
    """Owns an `aasm_plan_v1*` and its loaded CUDA modules/functions."""

    def __init__(self, rt: NativeRuntime, handle: ctypes.c_void_p, program: dict[str, Any]) -> None:
        self._rt = rt
        self._handle = handle
        self.program = program
        self.closed = False
        # Sorted contract buffers then sorted scratch buffers — exact ABI span ordering!
        contract_bufs = program.get("contract", {}).get("buffers", {})
        scratch_bufs = program.get("plan", {}).get("scratch", {})
        self.contract_buffer_names: list[str] = sorted(contract_bufs.keys())
        self.scratch_buffer_names: list[str] = sorted(scratch_bufs.keys())
        self.span_order: list[str] = self.contract_buffer_names + self.scratch_buffer_names
        self._bindings_cache: dict[tuple[tuple[int, int], ...], "NativeBinding"] = {}

    def bind(self, spans: list[tuple[int, int]]) -> "NativeBinding":
        if self.closed:
            raise AasmRuntimeError("Cannot bind a destroyed NativePlan")
        if len(spans) != len(self.span_order):
            raise AasmRuntimeError(
                f"Span count mismatch: expected {len(self.span_order)} ({self.span_order}), got {len(spans)}"
            )
        key = tuple((int(p), int(c)) for p, c in spans)
        cached = self._bindings_cache.get(key)
        if cached is not None and not cached.closed:
            return cached
        c_spans = (_AasmSpanV1 * len(spans))()
        for i, (ptr, cap) in enumerate(spans):
            c_spans[i].device_ptr = int(ptr)
            c_spans[i].capacity_bytes = int(cap)
        out_b = ctypes.c_void_p(0)
        rc = self._rt._lib.aasm_bind_v1(self._handle, c_spans, len(spans), ctypes.byref(out_b))
        self._rt._check(rc, "aasm_bind_v1")
        binding = NativeBinding(self, out_b)
        # Bound cache size so dynamic allocators do not leak bindings
        if len(self._bindings_cache) >= 64:
            oldest_k, oldest_b = next(iter(self._bindings_cache.items()))
            oldest_b.close()
            self._bindings_cache.pop(oldest_k, None)
        self._bindings_cache[key] = binding
        return binding

    def close(self) -> None:
        if not self.closed:
            for b in list(self._bindings_cache.values()):
                b.close()
            self._bindings_cache.clear()
            if self._handle:
                self._rt._lib.aasm_plan_destroy_v1(self._handle)
                self._handle = ctypes.c_void_p(0)
            self.closed = True


class NativeBinding:
    """Owns an `aasm_binding_v1*` holding argument tuples and TMA descriptors."""

    def __init__(self, plan: NativePlan, handle: ctypes.c_void_p) -> None:
        self._plan = plan
        self._handle = handle
        self.closed = False

    def enqueue(self, stream_ptr: int) -> None:
        if self.closed:
            raise AasmRuntimeError("Cannot enqueue a destroyed NativeBinding")
        rc = self._plan._rt._lib.aasm_enqueue_v1(self._handle, int(stream_ptr))
        self._plan._rt._check(rc, "aasm_enqueue_v1")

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

    expected_shapes: dict[str, list[int]] = guards.get("shapes", {})
    expected_dtypes: dict[str, str] = guards.get("dtypes", {})
    expected_align: dict[str, int] = guards.get("alignment", {})
    require_contig = bool(guards.get("contiguous_required", True))

    seen_ptrs: dict[int, str] = {}
    for name, exp_shape in expected_shapes.items():
        if name not in tensors_by_name:
            continue
        t = tensors_by_name[name]
        got_shape = [int(d) for d in t.shape]
        if got_shape != [int(d) for d in exp_shape]:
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
    out: dict[str, tuple[int, int]] = {}
    if hasattr(module, "named_parameters"):
        for name, p in module.named_parameters(recurse=False):
            ver = int(getattr(p, "_version", 0))
            ptr = int(p.data_ptr()) if hasattr(p, "data_ptr") else id(p)
            out[name] = (ptr, ver)
    return out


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
        self.custom_executor = custom_executor
        self.use_cuda_graph = use_cuda_graph
        self.stats = PatchStats()
        self._weight_versions = _capture_weight_versions(orig_module)
        self._scratch_tensors: dict[str, Any] = {}
        self._plans: dict[str, NativePlan] = {}
        self._graph: Any = None
        self._graph_static_in: dict[str, Any] = {}
        self._graph_static_out: Any = None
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

    def _get_or_load_plan(self, sm_arch: str) -> NativePlan:
        if sm_arch in self._plans:
            return self._plans[sm_arch]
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
        cache_key = f"{self.manifest.get('pack_id', 'pack')}:{sm_arch}"
        plan = self.native_rt.create_plan(program, img_blobs, cache_key=cache_key)
        self._plans[sm_arch] = plan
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

        # 3. Module parameters and persistent buffers (both exact name and w_<name>)
        if hasattr(self.orig_module, "named_parameters"):
            for pname, param in self.orig_module.named_parameters(recurse=False):
                tensors.setdefault(pname, param)
                tensors.setdefault(f"w_{pname}", param)
        if hasattr(self.orig_module, "named_buffers"):
            for bname, buf in self.orig_module.named_buffers(recurse=False):
                tensors.setdefault(bname, buf)
                tensors.setdefault(f"w_{bname}", buf)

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
                if bspec.get("role") in {"in", "state"} and bname not in tensors
            ]
            if len(in_names) == len(args):
                for bname, a in zip(in_names, args):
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
        aligns = dict(merged.get("alignments") or {})
        for bname, bspec in contract_bufs.items():
            if bspec.get("role") == "out":
                continue
            shapes.setdefault(bname, list(bspec.get("shape", [])))
            dtypes.setdefault(bname, str(bspec.get("dtype", "")))
            if bspec.get("alignment"):
                aligns.setdefault(bname, int(bspec["alignment"]))
        merged["shapes"] = shapes
        merged["dtypes"] = dtypes
        merged["alignments"] = aligns
        return merged, contract_bufs

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # Collect runtime state for strict guard checks BEFORE any enqueue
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

        eff_guards, contract_bufs = self._effective_guards(sm_arch)
        tensors_by_name = self._resolve_inputs(args, kwargs, contract_bufs=contract_bufs)

        # Keep only contract-relevant tensors (or all tensors when no contract_bufs) for aliasing checks
        if isinstance(contract_bufs, dict):
            guard_tensors = {
                bname: tensors_by_name[bname]
                for bname, bspec in contract_bufs.items()
                if bspec.get("role") != "out" and bname in tensors_by_name
            }
            if not guard_tensors:
                guard_tensors = tensors_by_name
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
        ok, reason = check_tensor_guards(
            tensors_by_name=guard_tensors,
            guards=eff_guards,
            training=training,
            grad_enabled=grad_enabled,
            device_type=device_type,
            sm_arch=sm_arch,
            available_targets=set(self.targets.keys()),
            weight_versions_expected=self._weight_versions,
            weight_versions_current=curr_w_ver,
            autocast_enabled=autocast_enabled,
        )
        if not ok:
            self.stats.record_fallback(reason or "guard_miss")
            return self.orig_module(*args, **kwargs)

        # Custom test/mock executor path (zero-GPU verification of runtime guard & dispatch)
        if self.custom_executor is not None:
            self.stats.hits += 1
            return self.custom_executor(tensors_by_name, self.manifest)

        # Native `libaasm.so` GPU execution path (PyTorch + active CUDA stream)
        assert torch_mod is not None and first_tensor is not None and sm_arch is not None
        plan = self._get_or_load_plan(sm_arch)
        contract_bufs = plan.program["contract"]["buffers"]
        scratch_bufs = plan.program["plan"].get("scratch", {})

        # Allocate outputs on the exact same device as input
        outputs: dict[str, Any] = {}
        for bname, bspec in contract_bufs.items():
            if bspec["role"] == "out":
                dt_attr = AASM_DTYPE_TO_TORCH_NAME[bspec["dtype"]]
                dt = getattr(torch_mod, dt_attr)
                outputs[bname] = torch_mod.empty(tuple(bspec["shape"]), dtype=dt, device=first_tensor.device)

        # Allocate private scratch buffers once per device
        for sname, sbytes in scratch_bufs.items():
            key = f"{first_tensor.device}:{sname}:{sbytes}"
            if key not in self._scratch_tensors:
                self._scratch_tensors[key] = torch_mod.empty(int(sbytes), dtype=torch_mod.uint8, device=first_tensor.device)

        # Assemble spans in exact ABI order: sorted contract buffers then sorted scratch buffers
        spans: list[tuple[int, int]] = []
        for bname in plan.contract_buffer_names:
            t = outputs.get(bname)
            if t is None:
                t = tensors_by_name.get(bname)
            if t is None:
                self.stats.record_fallback(f"missing_buffer:{bname}")
                return self.orig_module(*args, **kwargs)
            spans.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
        for sname in plan.scratch_buffer_names:
            sbytes = int(scratch_bufs[sname])
            st = self._scratch_tensors[f"{first_tensor.device}:{sname}:{sbytes}"]
            spans.append((int(st.data_ptr()), sbytes))

        with torch_mod.cuda.device(first_tensor.device):
            stream_ptr = int(torch_mod.cuda.current_stream(first_tensor.device).cuda_stream)
            capturing = bool(torch_mod.cuda.is_current_stream_capturing())

            # Never begin nested capture if caller already owns CUDA Graph capture
            if capturing or not self.use_cuda_graph:
                binding = plan.bind(spans)
                binding.enqueue(stream_ptr)
                self.stats.hits += 1
            else:
                # Standalone CUDA Graph capture on non-default stream with stable static storage
                if self._graph is None:
                    self._graph_static_in = {k: v.clone() for k, v in tensors_by_name.items() if hasattr(v, "clone")}
                    self._graph_static_out = {k: v.clone() for k, v in outputs.items()}
                    static_spans: list[tuple[int, int]] = []
                    for bname in plan.contract_buffer_names:
                        t = self._graph_static_out.get(bname) or self._graph_static_in[bname]
                        static_spans.append((int(t.data_ptr()), int(t.numel() * t.element_size())))
                    for sname in plan.scratch_buffer_names:
                        sbytes = int(scratch_bufs[sname])
                        st = self._scratch_tensors[f"{first_tensor.device}:{sname}:{sbytes}"]
                        static_spans.append((int(st.data_ptr()), sbytes))
                    binding = plan.bind(static_spans)
                    cap_stream = torch_mod.cuda.Stream(device=first_tensor.device)
                    cap_stream.wait_stream(torch_mod.cuda.current_stream(first_tensor.device))
                    with torch_mod.cuda.stream(cap_stream):
                        binding.enqueue(int(cap_stream.cuda_stream))
                    torch_mod.cuda.current_stream(first_tensor.device).wait_stream(cap_stream)
                    g = torch_mod.cuda.CUDAGraph()
                    with torch_mod.cuda.graph(g, stream=cap_stream):
                        binding.enqueue(int(cap_stream.cuda_stream))
                    self._graph = g

                for k, v in self._graph_static_in.items():
                    if k in tensors_by_name and not k.startswith("w_"):
                        v.copy_(tensors_by_name[k])
                self._graph.replay()
                for k, v in outputs.items():
                    v.copy_(self._graph_static_out[k])
                self.stats.hits += 1
                self.stats.graph_replays += 1

        if len(outputs) == 1:
            return next(iter(outputs.values()))
        return tuple(outputs[k] for k in sorted(outputs.keys()))

    def close(self) -> None:
        self._graph = None
        for p in self._plans.values():
            p.close()
        self._plans.clear()


def _make_module_wrapper(runner: _PatchedRegionRunner) -> Any:
    """Wrap `_PatchedRegionRunner` in a `torch.nn.Module` subclass when torch is present."""
    try:
        import torch

        class _AasmPatchedModule(torch.nn.Module):
            def __init__(self, r: _PatchedRegionRunner) -> None:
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
    """
    packs = pack if isinstance(pack, list) else [pack]
    native_rt: NativeRuntime | None = None
    if custom_executor is None:
        lib = find_libaasm(lib_path)
        if lib is not None:
            native_rt = NativeRuntime(lib)

    state = getattr(model, "_aasm_patch_state", None)
    if state is None:
        state = {"originals": {}, "runners": {}, "installed_packs": []}
        setattr(model, "_aasm_patch_state", state)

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

        orig = _get_submodule(model, str(target_path))
        runner = _PatchedRegionRunner(
            orig,
            str(target_path),
            manifest,
            images,
            native_rt=native_rt,
            custom_executor=custom_executor,
            use_cuda_graph=use_cuda_graph,
        )
        wrapper = _make_module_wrapper(runner)
        if target_path not in state["originals"]:
            state["originals"][target_path] = orig
        state["runners"][target_path] = runner
        state["installed_packs"].append(manifest.get("pack_id", str(target_path)))
        _set_submodule(model, str(target_path), wrapper)

    return model


def unpatch(model: Any) -> Any:
    """Restore every patched submodule on `model` back to its exact original module and free plans."""
    state = getattr(model, "_aasm_patch_state", None)
    if not state:
        return model
    for path, orig in state["originals"].items():
        _set_submodule(model, path, orig)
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
        "regions": {path: r.stats.to_dict() for path, r in state["runners"].items()},
    }
