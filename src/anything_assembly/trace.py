"""Universal neural-network tracer, bottleneck ranker, and aasm-contract/1 draft emitter.

Zero third-party runtime dependencies at import time (Python 3.11+ stdlib only).
When PyTorch is available in the active environment, `trace_pytorch_model` runs a
three-tier capture ladder (`torch.export` -> `torch.fx` -> forward hooks), measures
exact per-region latency on GPU (CUDA events) or CPU, computes dtype-matched bandwidth
and compute Speed-of-Light (SOL) ceilings, ranks hotspots by `t_measured - t_sol`, and
emits immutable `aasm-contract/1` region descriptors with guard metadata.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .ingest import resolve_gpu_profile


DTYPE_BYTES: dict[str, int] = {
    "bool": 1,
    "u8": 1,
    "i8": 1,
    "e4m3fn": 1,
    "e5m2": 1,
    "u16": 2,
    "i16": 2,
    "f16": 2,
    "bf16": 2,
    "u32": 4,
    "i32": 4,
    "f32": 4,
    "u64": 8,
    "i64": 8,
    "f64": 8,
}

TORCH_DTYPE_TO_AASM: dict[str, str] = {
    "torch.bool": "bool",
    "torch.uint8": "u8",
    "torch.int8": "i8",
    "torch.float8_e4m3fn": "e4m3fn",
    "torch.float8_e5m2": "e5m2",
    "torch.uint16": "u16",
    "torch.int16": "i16",
    "torch.float16": "f16",
    "torch.bfloat16": "bf16",
    "torch.uint32": "u32",
    "torch.int32": "i32",
    "torch.float32": "f32",
    "torch.uint64": "u64",
    "torch.int64": "i64",
    "torch.float64": "f64",
}

TRACE_MODES: tuple[str, ...] = ("auto", "decode", "prefill")

REGION_TO_BUILTIN_CONTRACT: dict[str, str] = {
    "adaln": "dit_adaln_f16",
    "groupnorm_silu": "vae_groupnorm_silu_f16",
    "deltanet": "qwen35_gdn_step_f32",
    "vit_block": "dinov2_block_f16",
    "rmsnorm": "rmsnorm_f32",
    "swiglu": "fused_silu_mul_f32",
    "linear_gemm": "gemm_f16_f32",
    "linear_gemv": "gemm_f16_f32",
}


@dataclass(frozen=True)
class TracedTensor:
    name: str
    role: str  # "in" | "out" | "inout" | "state" | "weight"
    dtype: str
    shape: list[int]
    strides: list[int] = field(default_factory=list)
    alignment: int = 16
    axis: str = "static"

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= max(1, int(d))
        return n

    @property
    def nbytes(self) -> int:
        return self.numel * DTYPE_BYTES.get(self.dtype, 2)

    def to_contract_buffer(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "dtype": self.dtype,
            "shape": [max(1, int(d)) for d in self.shape],
            "alignment": int(self.alignment),
            "axis": self.axis,
        }


@dataclass
class TracedRegion:
    region_id: str
    module_path: str
    module_type: str
    op_kind: str
    capture_mode: str  # "export" | "fx" | "hooks" | "synthetic"
    structural_certified: bool
    tensors: list[TracedTensor]
    measured_ms: float
    compulsory_bytes: int
    flops: int
    t_mem_sol_ms: float
    t_comp_sol_ms: float
    t_sol_ms: float
    headroom_ms: float
    sol_pct: float
    bound: str  # "memory-bound" | "compute-bound" | "launch-bound"
    matched_contract: str | None = None
    recommended_rung: str = "R3"
    contract_draft: dict[str, Any] = field(default_factory=dict)
    guards: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tensors"] = [asdict(t) for t in self.tensors]
        return d


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _dtype_compute_ceiling_tflops(gpu: dict[str, Any], dtype: str, op_kind: str) -> float:
    """Return dtype- and op-class-matched compute ceiling in TFLOPS."""
    if op_kind in {"linear_gemm", "linear_gemv", "attention", "vit_block", "moe", "conv"}:
        if dtype in {"e4m3fn", "e5m2"}:
            return float(gpu.get("tc_fp8_tflops") or gpu["tc_fp16_fp32acc_tflops"])
        if dtype in {"f16", "bf16"}:
            return float(gpu["tc_fp16_fp32acc_tflops"])
        if dtype in {"i8", "u8"}:
            return float(gpu.get("int8_int32_tops") or 2 * gpu["tc_fp16_fp16acc_tflops"])
        return float(gpu["simt_fp32_tflops"])
    return float(gpu["simt_fp32_tflops"])


def classify_module_kind(module_type: str, module_path: str, input_shapes: list[list[int]], weight_shapes: list[list[int]]) -> str:
    """Classify a PyTorch module or FX region into a canonical neural-net math family."""
    t_low = module_type.lower()
    p_low = module_path.lower()
    combined = f"{t_low} {p_low}"
    # A plain Linear or Conv inside an attention or recurrence block is still a GEMM or a convolution.
    family = t_low if t_low in {"linear", "conv1d", "conv2d", "conv3d"} else combined

    if "adaln" in combined:
        return "adaln"
    if any(key in family for key in ("deltanet", "gdn", "mamba", "ssm", "rwkv")):
        return "deltanet"
    if "moe" in combined or "sparseexpert" in combined:
        return "moe"
    if "groupnorm" in t_low:
        return "groupnorm_silu"
    if "rmsnorm" in combined:
        return "rmsnorm"
    if "layernorm" in t_low:
        return "layernorm"
    if "swiglu" in combined or "geglu" in combined or ("mlp" in t_low and "gate" in combined):
        return "swiglu"
    if "attention" in family or "sdpa" in family or "attn" in t_low:
        return "attention"
    if "conv" in t_low:
        return "conv"
    if "block" in t_low and ("vit" in combined or "dino" in combined or "transformer" in combined):
        return "vit_block"
    if "linear" in t_low or "gemm" in t_low:
        # M = product of leading batch/token dims
        m_dim = 1
        if input_shapes and len(input_shapes[0]) >= 2:
            for d in input_shapes[0][:-1]:
                m_dim *= max(1, int(d))
        return "linear_gemv" if m_dim <= 16 else "linear_gemm"
    return "pointwise_or_misc"


def _deltanet_flops(
    inputs: list[TracedTensor],
    weights: list[TracedTensor],
    outputs: list[TracedTensor],
    state_shape: list[int] | None,
) -> int:
    """Projections (2 per weight and token) plus the recurrence: 6 per token and cell of the H x d_k x d_v state
    (read it, decay it, add one outer product), the same count `aasm ingest` uses."""
    state = next((t for t in inputs if t.role in {"state", "inout"}), None)
    cells_shape = [int(d) for d in state_shape or (state.shape if state else ())][-3:]
    x = next((t.shape for t in inputs if t is not state), None) or outputs[0].shape
    # Head-split inputs end in [H, d_k]; token inputs end in [D].
    split = len(cells_shape) == 3 and len(x) > 2 and list(x[-2:]) == cells_shape[:2]
    tokens = math.prod(max(1, d) for d in x[: -2 if split else -1])
    flops = 2 * tokens * sum(w.numel for w in weights if len(w.shape) == 2)
    if len(cells_shape) >= 2:
        flops += 6 * tokens * math.prod(max(1, d) for d in cells_shape)
    # Neither is known (an opaque SSM block): a 16-wide diagonal state, as a floor.
    return flops or 16 * outputs[0].numel


def estimate_region_work(
    op_kind: str,
    inputs: list[TracedTensor],
    weights: list[TracedTensor],
    outputs: list[TracedTensor],
    *,
    causal: bool = False,
    state_shape: list[int] | None = None,
) -> tuple[int, int]:
    """Derive compulsory DRAM bytes and FLOPs directly from traced shapes/dtypes.

    ``causal`` counts only the keys at or before each query. ``state_shape`` is the ``[heads, d_k, d_v]``
    of a recurrent module whose state is not among its tensors.
    """
    compulsory_bytes = (
        sum(t.nbytes for t in inputs)
        + sum(t.nbytes for t in weights)
        + sum(t.nbytes for t in outputs)
    )
    flops = 0
    if op_kind in {"linear_gemm", "linear_gemv"} and inputs and weights:
        x = inputs[0].shape
        w = weights[0].shape
        if len(x) >= 2 and len(w) >= 2:
            m = math.prod(max(1, d) for d in x[:-1])
            k = max(1, x[-1])
            n = max(1, w[0])
            flops = 2 * m * n * k
    elif op_kind == "conv" and inputs and weights and outputs:
        # Standard Conv2d FLOPs = 2 * N * Cout * Hout * Wout * (Cin/groups) * Kh * Kw
        w = weights[0].shape
        o = outputs[0].shape
        if len(w) == 4 and len(o) == 4:
            flops = 2 * math.prod(max(1, d) for d in o) * max(1, w[1]) * max(1, w[2]) * max(1, w[3])
    elif op_kind == "attention" and inputs:
        # Q*K^T and P*V cost 2 FLOPs each per (query, key) pair and channel. Q is [B, S, D] or [B, H, S, Dh].
        s = inputs[0].shape
        if len(s) in {3, 4}:
            seq = s[-2]
            pairs = seq * (seq + 1) // 2 if causal else seq * seq
            flops = 4 * math.prod(s[:-2]) * pairs * s[-1]
    elif op_kind in {"rmsnorm", "layernorm", "groupnorm_silu", "adaln", "swiglu"} and outputs:
        flops = 8 * outputs[0].numel
    elif op_kind == "deltanet" and outputs:
        flops = _deltanet_flops(inputs, weights, outputs, state_shape)
    elif outputs:
        flops = 2 * outputs[0].numel
    return int(compulsory_bytes), int(flops)


def build_region_contract_draft(
    region_id: str,
    op_kind: str,
    tensors: list[TracedTensor],
    *,
    policy_id: str = "aasm-policy/same-math/v1",
    steps: int = 1,
) -> dict[str, Any]:
    """Emit an immutable `aasm-contract/1` draft derived strictly from traced metadata."""
    buffers = {t.name: t.to_contract_buffer() for t in tensors}
    oracle_desc = {
        "region_id": region_id,
        "op_kind": op_kind,
        "matched_builtin": REGION_TO_BUILTIN_CONTRACT.get(op_kind),
        "buffers": buffers,
    }
    return {
        "version": "aasm-contract/1",
        "oracle": _sha256_json(oracle_desc),
        "policy": _sha256_json({"policy_id": policy_id, "op_kind": op_kind}),
        "steps": int(max(1, steps)),
        "buffers": buffers,
    }


def analyze_traced_regions(
    raw_regions: list[dict[str, Any]],
    *,
    gpu: str = "rtx3060",
    gpu_override: dict[str, Any] | None = None,
    total_forward_ms: float | None = None,
    model_name: str = "custom_model",
    capture_mode: str = "hooks",
    mode: str = "auto",
) -> dict[str, Any]:
    """Compute SOL ceilings, rank bottlenecks by headroom_ms, and emit contract drafts.

    ``mode`` is ``auto``, ``decode`` or ``prefill``. In ``prefill`` all attention is counted as causal;
    otherwise only regions marked ``causal`` (modules with ``is_causal = True``) are.

    This pure-Python function requires zero third-party packages and powers both live
    PyTorch traces and offline unit tests.
    """
    if mode not in TRACE_MODES:
        raise ValueError(f"mode must be one of {', '.join(TRACE_MODES)}, got {mode!r}")
    profile = dict(resolve_gpu_profile(gpu))
    if gpu_override:
        profile.update({k: v for k, v in gpu_override.items() if v is not None})

    bw_gb_s = float(profile["dram_bw_gb_s"])
    regions: list[TracedRegion] = []

    for idx, r in enumerate(raw_regions):
        module_path = str(r.get("module_path") or f"region_{idx}")
        module_type = str(r.get("module_type") or "Unknown")
        tensors = [
            t if isinstance(t, TracedTensor) else TracedTensor(
                name=str(t["name"]),
                role=str(t["role"]),
                dtype=str(t["dtype"]),
                shape=[int(x) for x in t["shape"]],
                strides=[int(x) for x in t.get("strides", [])],
                alignment=int(t.get("alignment", 16)),
                axis=str(t.get("axis", "static")),
            )
            for t in r.get("tensors", [])
        ]
        inputs = [t for t in tensors if t.role in {"in", "inout", "state"}]
        weights = [t for t in tensors if t.role == "weight"]
        outputs = [t for t in tensors if t.role in {"out", "inout"}]

        op_kind = str(
            r.get("op_kind")
            or classify_module_kind(
                module_type,
                module_path,
                [t.shape for t in inputs],
                [t.shape for t in weights],
            )
        )
        comp_bytes = int(r["compulsory_bytes"]) if r.get("compulsory_bytes") is not None else 0
        flops = int(r["flops"]) if r.get("flops") is not None else 0
        if comp_bytes <= 0 and flops <= 0:
            comp_bytes, flops = estimate_region_work(
                op_kind, inputs, weights, outputs,
                causal=mode == "prefill" or bool(r.get("causal")), state_shape=r.get("state_shape"),
            )

        primary_dtype = (inputs[0].dtype if inputs else (outputs[0].dtype if outputs else "f16"))
        tc_tflops = _dtype_compute_ceiling_tflops(profile, primary_dtype, op_kind)
        t_mem_ms = (comp_bytes / (bw_gb_s * 1e6)) if bw_gb_s > 0 else 0.0
        t_comp_ms = (flops / (tc_tflops * 1e9)) if tc_tflops > 0 else 0.0
        t_sol_ms = max(t_mem_ms, t_comp_ms)
        measured_ms = max(0.0, float(r.get("measured_ms", 0.0)))
        headroom_ms = max(0.0, measured_ms - t_sol_ms)
        sol_pct = (100.0 * t_sol_ms / measured_ms) if measured_ms > 0 and t_sol_ms > 0 else 0.0

        if t_sol_ms <= 0.002 and measured_ms > 0.01:
            bound = "launch-bound"
        elif t_comp_ms > t_mem_ms:
            bound = "compute-bound"
        else:
            bound = "memory-bound"

        rec_rung = "R4" if bound == "launch-bound" else ("R3" if bound == "memory-bound" else "R5")
        safe_id = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in module_path).strip("_") or f"region_{idx}"
        if safe_id[0].isdigit():
            safe_id = f"r_{safe_id}"
        safe_id = safe_id[:64]

        c_mode = str(r.get("capture_mode") or capture_mode)
        structural = bool(r.get("structural_certified", c_mode in {"export", "fx"}))
        matched = REGION_TO_BUILTIN_CONTRACT.get(op_kind)
        contract_draft = build_region_contract_draft(safe_id, op_kind, tensors, steps=int(r.get("steps", 1)))
        guards = {
            "module_path": module_path,
            "module_type": module_type,
            "op_kind": op_kind,
            "structural_certified": structural,
            "training_allowed": False,
            "dtypes": {t.name: t.dtype for t in tensors},
            "shapes": {t.name: t.shape for t in tensors},
            "alignment": {t.name: t.alignment for t in tensors},
            "contiguous_required": True,
        }

        regions.append(
            TracedRegion(
                region_id=safe_id,
                module_path=module_path,
                module_type=module_type,
                op_kind=op_kind,
                capture_mode=c_mode,
                structural_certified=structural,
                tensors=tensors,
                measured_ms=round(measured_ms, 5),
                compulsory_bytes=comp_bytes,
                flops=flops,
                t_mem_sol_ms=round(t_mem_ms, 5),
                t_comp_sol_ms=round(t_comp_ms, 5),
                t_sol_ms=round(t_sol_ms, 5),
                headroom_ms=round(headroom_ms, 5),
                sol_pct=round(sol_pct, 2),
                bound=bound,
                matched_contract=matched,
                recommended_rung=rec_rung,
                contract_draft=contract_draft,
                guards=guards,
            )
        )

    regions.sort(key=lambda reg: (-reg.headroom_ms, -reg.measured_ms, reg.region_id))
    sum_region_ms = sum(reg.measured_ms for reg in regions)
    fwd_ms = float(total_forward_ms) if total_forward_ms is not None else sum_region_ms
    coverage_pct = (100.0 * sum_region_ms / fwd_ms) if fwd_ms > 0 else 0.0
    total_headroom_ms = sum(reg.headroom_ms for reg in regions)

    by_kind: dict[str, dict[str, Any]] = {}
    for reg in regions:
        row = by_kind.setdefault(reg.op_kind, {"op_kind": reg.op_kind, "count": 0, "measured_ms": 0.0, "t_sol_ms": 0.0,
                                               "headroom_ms": 0.0, "compulsory_bytes": 0, "flops": 0})
        row["count"] += 1
        for key in ("measured_ms", "t_sol_ms", "headroom_ms", "compulsory_bytes", "flops"):
            row[key] += getattr(reg, key)
    for row in by_kind.values():
        row.update({key: round(row[key], 5) for key in ("measured_ms", "t_sol_ms", "headroom_ms")})

    return {
        "ok": True,
        "schema": "aasm-trace/1",
        "model_name": model_name,
        "mode": mode,
        "capture_mode": capture_mode,
        "gpu": {
            "id": profile["id"],
            "name": profile["name"],
            "arch": profile["arch"],
            "dram_bw_gb_s": bw_gb_s,
            "tc_fp16_fp32acc_tflops": profile["tc_fp16_fp32acc_tflops"],
        },
        "summary": {
            "region_count": len(regions),
            "total_forward_ms": round(fwd_ms, 5),
            "sum_region_ms": round(sum_region_ms, 5),
            "coverage_pct": round(coverage_pct, 2),
            "reconciles_within_5pct": abs(coverage_pct - 100.0) <= 5.0 if fwd_ms > 0 else True,
            "total_headroom_ms": round(total_headroom_ms, 5),
            "top_hotspot": regions[0].region_id if regions else None,
            "matched_builtin_count": sum(1 for reg in regions if reg.matched_contract),
        },
        "by_op_kind": sorted(by_kind.values(), key=lambda row: (-row["headroom_ms"], row["op_kind"])),
        "hotspots": [reg.to_dict() for reg in regions],
    }


def _tensor_alignment(data_ptr: int) -> int:
    for a in (4096, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2):
        if data_ptr % a == 0:
            return a
    return 1


def _extract_torch_tensors(obj: Any, prefix: str, role: str, torch_mod: Any) -> list[TracedTensor]:
    found: list[TracedTensor] = []

    def visit(val: Any, name: str) -> None:
        if isinstance(val, torch_mod.Tensor):
            dt = TORCH_DTYPE_TO_AASM.get(str(val.dtype), "f32")
            align = _tensor_alignment(int(val.data_ptr())) if val.numel() > 0 else 16
            found.append(
                TracedTensor(
                    name=name,
                    role=role,
                    dtype=dt,
                    shape=[int(s) for s in val.shape],
                    strides=[int(s) for s in val.stride()],
                    alignment=min(align, 256),
                    axis="static",
                )
            )
        elif isinstance(val, (tuple, list)):
            for i, item in enumerate(val):
                visit(item, f"{name}_{i}")
        elif isinstance(val, dict):
            for k, item in val.items():
                safe_k = "".join(c if c.isalnum() or c == "_" else "_" for c in str(k))
                visit(item, f"{name}_{safe_k}")

    visit(obj, prefix)
    return found


def _recurrent_state_shape(module: Any) -> list[int] | None:
    """``[heads, d_k, d_v]`` of a Gated DeltaNet module, from the attribute names Hugging Face uses."""
    dims = [getattr(module, name, None) for name in ("num_v_heads", "head_k_dim", "head_v_dim")]
    return dims if all(isinstance(d, int) and d > 0 for d in dims) else None


def trace_pytorch_model(
    model: Any,
    example_inputs: tuple[Any, ...],
    *,
    example_kwargs: dict[str, Any] | None = None,
    gpu: str = "rtx3060",
    gpu_override: dict[str, Any] | None = None,
    warmup: int = 5,
    runs: int = 15,
    model_name: str | None = None,
    export_pt2_path: str | Path | None = None,
    mode: str = "auto",
) -> dict[str, Any]:
    """Trace any live PyTorch `nn.Module` via export -> FX -> forward hooks and rank SOL hotspots.

    Requires `torch` in the caller's environment (never imported at package load time).
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for `trace_pytorch_model` / `aasm trace`. "
            "Run inside the model's Python environment with `torch` installed."
        ) from exc

    kwargs = dict(example_kwargs or {})
    name = model_name or model.__class__.__name__
    is_cuda = any(isinstance(t, torch.Tensor) and t.is_cuda for t in example_inputs) or any(
        p.is_cuda for p in model.parameters()
    )

    # 1. Structural capture ladder: torch.export -> torch.fx -> hooks-only
    capture_mode = "hooks"
    structural_nodes: list[str] = []
    capture_warnings: list[str] = []
    try:
        ep = torch.export.export(model, example_inputs, kwargs=kwargs or None)
        capture_mode = "export"
        structural_nodes = [str(n.target) for n in ep.graph.nodes if n.op == "call_function"][:200]
        if export_pt2_path is not None:
            torch.export.save(ep, str(export_pt2_path))
    except Exception as exc_exp:
        capture_warnings.append(f"torch.export fallback: {type(exc_exp).__name__}: {exc_exp}")
        try:
            gm = torch.fx.symbolic_trace(model)
            capture_mode = "fx"
            structural_nodes = [str(n.target) for n in gm.graph.nodes if n.op in {"call_module", "call_function"}][:200]
        except Exception as exc_fx:
            capture_warnings.append(f"torch.fx fallback: {type(exc_fx).__name__}: {exc_fx}")
            capture_mode = "hooks"

    # 2. Identify leaf / non-container modules so per-region times do not double-count parents
    leaf_modules: list[tuple[str, Any]] = []
    for path, mod in model.named_modules():
        if not path:
            continue
        if len(list(mod.children())) == 0:
            leaf_modules.append((path, mod))
    if not leaf_modules:
        leaf_modules = [("root", model)]

    # 3. Warmup + time total forward()
    with torch.inference_mode():
        for _ in range(max(1, warmup)):
            _ = model(*example_inputs, **kwargs)
        if is_cuda:
            torch.cuda.synchronize()
            fwd_times: list[float] = []
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            for _ in range(max(1, runs)):
                ev0.record()
                _ = model(*example_inputs, **kwargs)
                ev1.record()
                ev1.synchronize()
                fwd_times.append(float(ev0.elapsed_time(ev1)))
            total_forward_ms = statistics.median(fwd_times)
        else:
            fwd_times = []
            for _ in range(max(1, runs)):
                t0 = time.perf_counter()
                _ = model(*example_inputs, **kwargs)
                fwd_times.append((time.perf_counter() - t0) * 1000.0)
            total_forward_ms = statistics.median(fwd_times)

    # 4. Per-leaf timing & tensor metadata capture via hooks
    timings: dict[str, list[float]] = {p: [] for p, _ in leaf_modules}
    captured_meta: dict[str, dict[str, Any]] = {}
    active_starts: dict[str, Any] = {}
    handles = []

    for path, mod in leaf_modules:
        def _make_pre(p_name: str, m_ref: Any):
            def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                if p_name not in captured_meta:
                    ins = _extract_torch_tensors(inp, "in", "in", torch)
                    ws: list[TracedTensor] = []
                    for pname, param in m_ref.named_parameters(recurse=False):
                        ws.extend(_extract_torch_tensors(param, f"w_{pname}", "weight", torch))
                    captured_meta[p_name] = {
                        "module_path": p_name,
                        "module_type": m_ref.__class__.__name__,
                        "inputs": ins,
                        "weights": ws,
                        "outputs": [],
                        "causal": bool(getattr(m_ref, "is_causal", False)),
                        "state_shape": _recurrent_state_shape(m_ref),
                    }
                if is_cuda:
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    active_starts[p_name] = ev
                else:
                    active_starts[p_name] = time.perf_counter()
            return _pre

        def _make_post(p_name: str):
            def _post(_m: Any, _inp: tuple[Any, ...], out: Any) -> None:
                if p_name in active_starts:
                    if is_cuda:
                        ev_end = torch.cuda.Event(enable_timing=True)
                        ev_end.record()
                        timings[p_name].append((active_starts.pop(p_name), ev_end))  # type: ignore[arg-type]
                    else:
                        dt = (time.perf_counter() - float(active_starts.pop(p_name))) * 1000.0
                        timings[p_name].append(dt)
                if p_name in captured_meta and not captured_meta[p_name]["outputs"]:
                    captured_meta[p_name]["outputs"] = _extract_torch_tensors(out, "out", "out", torch)
            return _post

        handles.append(mod.register_forward_pre_hook(_make_pre(path, mod)))
        handles.append(mod.register_forward_hook(_make_post(path)))

    try:
        with torch.inference_mode():
            for _ in range(max(1, runs)):
                _ = model(*example_inputs, **kwargs)
            if is_cuda:
                torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()

    raw_regions: list[dict[str, Any]] = []
    for path, _ in leaf_modules:
        meta = captured_meta.get(path)
        if not meta:
            continue
        samples = timings.get(path, [])
        if is_cuda:
            ms_vals = [float(a.elapsed_time(b)) for (a, b) in samples]  # type: ignore[misc]
        else:
            ms_vals = [float(v) for v in samples]
        med_ms = statistics.median(ms_vals) if ms_vals else 0.0
        raw_regions.append(
            {
                "module_path": meta["module_path"],
                "module_type": meta["module_type"],
                "tensors": meta["inputs"] + meta["weights"] + meta["outputs"],
                "measured_ms": med_ms,
                "capture_mode": capture_mode,
                "structural_certified": capture_mode in {"export", "fx"},
                "causal": meta["causal"],
                "state_shape": meta["state_shape"],
            }
        )

    report = analyze_traced_regions(
        raw_regions,
        gpu=gpu,
        gpu_override=gpu_override,
        total_forward_ms=total_forward_ms,
        model_name=name,
        capture_mode=capture_mode,
        mode=mode,
    )
    report["capture_warnings"] = capture_warnings
    report["structural_node_sample"] = structural_nodes[:40]
    report["device"] = "cuda" if is_cuda else "cpu"
    return report


def _import_target(file_part: str) -> Any:
    path = Path(file_part).expanduser().resolve()
    if path.is_file():
        mod_spec = importlib.util.spec_from_file_location("_aasm_trace_target", str(path))
        if mod_spec is None or mod_spec.loader is None:
            raise RuntimeError(f"Unable to load Python module from {path}")
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_spec.name] = mod  # dataclasses and pickling look the module up by name
        mod_spec.loader.exec_module(mod)
        return mod
    if file_part.endswith(".py") or not all(part.isidentifier() for part in file_part.split(".")):
        raise FileNotFoundError(f"Trace target script not found: {path}")
    if str(Path.cwd()) not in sys.path:  # an installed `aasm` does not search the working directory by itself
        sys.path.append(str(Path.cwd()))
    return importlib.import_module(file_part)


def load_python_entrypoint(spec: str, mode: str = "auto") -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
    """Load `path/to/script.py:factory_fn` or `module.path:factory_fn`, which returns `(model, example_inputs[, example_kwargs])`.

    A factory with a `mode` parameter is called with `mode="decode"` or `mode="prefill"`, so that it can
    build matching inputs. With `mode="auto"` it keeps its own default.
    """
    if ":" not in spec:
        raise ValueError(f"Expected '<file.py>:<factory_fn>' or '<module.path>:<factory_fn>', got: {spec}")
    file_part, fn_name = spec.rsplit(":", 1)
    fn: Callable[..., Any] = getattr(_import_target(file_part), fn_name)
    kwargs: dict[str, Any] = {}
    if mode != "auto":
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            params = ()
        if any(p.kind is p.VAR_KEYWORD or (p.name == "mode" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)) for p in params):
            kwargs["mode"] = mode
    res = fn(**kwargs)
    if isinstance(res, tuple) and len(res) == 2:
        model, ex = res
        return model, (ex if isinstance(ex, tuple) else (ex,)), {}
    if isinstance(res, tuple) and len(res) == 3:
        model, ex, kw = res
        return model, (ex if isinstance(ex, tuple) else (ex,)), dict(kw)
    raise ValueError(f"{spec} must return (model, example_inputs) or (model, example_inputs, example_kwargs)")
