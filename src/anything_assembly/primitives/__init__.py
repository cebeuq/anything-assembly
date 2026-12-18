"""Reusable bare-metal multi-architecture PTX & SASS assembly primitives for anything-assembly (aasm).

Includes:
  - ptx_mma       : Multi-SM mma.sync.aligned.m16n8k16 W4A16 GEMMs, Zero-Tail 4-warp coop Split-K,
                    dynamic Split-K=4/7/14/16 L2 atomics, tree-masked attention, and 248K LM heads.
  - lossless_bf16 : 100.000% bit-exact 12-bit MMA-native BF16 packing (FP16(16*w)/16 theorem + CSR)
                    and 1-instruction IEEE-754 0x6400 Q8_g128 Cauchy-Schwarz exact BF16 argmax.
  - vit_mma       : Multi-arch 128x64/128x32 3-stage cp.async XOR-swizzled ldmatrix+mma.sync GEMMs
                    with fused epilogues + pure-PTX FlashAttention-2.
  - arch_kernels  : Native Ada (sm_89 FP8 m16n8k32), Hopper (sm_90a wgmma + TMA cp.async.bulk),
                    Blackwell Consumer (sm_120a block-scaled FP4), and Blackwell Datacenter
                    (sm_100a tcgen05 + 256 KB TMEM) PTX emitters.
  - sass_hmma     : Direct raw ELF64 .cubin arch detector, 23-bit Ampere/Ada control-code decoder,
                    and dependency-preserving HMMA binary schedule patcher.
  - prefill       : Whole-prompt kernels: dense and grouped-expert GEMMs, causal attention, Gated DeltaNet.
  - megakernel    : Acquire-release grid barriers, persistent tile loops, ordered split-K, and evict-first loads.
  - l2_pin        : CUDA stream L2 persistence window planner (CU_ACCESS_PROPERTY_PERSISTING/STREAMING) and C++ emitter.
  - entropy       : Tensor Shannon entropy analyzer + canonical HUFF8, E4M3 n-bit, and W8 hi4-Huffman codecs + PTX.
  - lm_head_hier  : Exact Fraction-proven 2+2+4 / 3+5 hierarchical Cauchy-Schwarz bounds and vocab shortlist builder.
  - sass_tune     : Dependency-preserving Ampere/Ada .cubin scheduling control-word ABAB autotuner.

``verify_all_primitives()`` self-checks all of them without a GPU.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable

from anything_assembly.primitives.arch_kernels import (
    emit_fp8_mma_probe_ptx,
    emit_sm89_fp8_gemm_ptx,
    emit_sm90a_wgmma_tma_ptx,
    emit_sm100a_tcgen05_tmem_ptx,
    emit_sm120_fp4_mma_probe_ptx,
    ptx_version_for_arch,
    verify_arch_kernels,
)
from anything_assembly.primitives.lossless_bf16 import (
    EXP_BASE,
    pack_bf16_12bit_mma_lossless,
    verify_0x6400_q8_unpack,
    verify_12bit_bf16_theorem_stdlib,
)
from anything_assembly.primitives.ptx_mma import PtxMmaBuilder
from anything_assembly.primitives.sass_hmma import (
    decode_ampere_ctrl,
    detect_cubin_arch,
    encode_ampere_ctrl,
    parse_cubin_text_sections,
    patch_cubin_hmma_schedule,
)
from anything_assembly.primitives.vit_mma import PtxEmitter, generate_dinov2_ptx

# A fault in the optional/extended primitive packages must not take the other primitives down with it:
# this module still imports, and verify_all_primitives() reports the reason.
prefill: Any = None
verify_prefill_primitives: Callable[[], Any] | None = None
_HAS_PREFILL = (Path(__file__).parent / "prefill" / "__init__.py").is_file()
_prefill_error: str | None = None
try:
    from anything_assembly.primitives import prefill
    from anything_assembly.primitives.prefill import verify_prefill_primitives
except Exception as exc:
    _prefill_error = f"{type(exc).__name__}: {exc}"


def _load_optional(mod_name: str, check_name: str) -> tuple[Any, Callable[[], Any] | None, str | None, bool]:
    present = (Path(__file__).parent / f"{mod_name}.py").is_file()
    if not present:
        return None, None, None, False
    try:
        mod = importlib.import_module(f"anything_assembly.primitives.{mod_name}")
        return mod, getattr(mod, check_name), None, True
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}", True


megakernel, verify_megakernel_primitives, _megakernel_error, _HAS_MEGAKERNEL = _load_optional(
    "megakernel", "verify_megakernel_primitives"
)
l2_pin, verify_l2_pin_primitives, _l2_pin_error, _HAS_L2_PIN = _load_optional(
    "l2_pin", "verify_l2_pin_primitives"
)
entropy, verify_entropy_primitives, _entropy_error, _HAS_ENTROPY = _load_optional(
    "entropy", "verify_entropy_primitives"
)
lm_head_hier, verify_lm_head_hier_theorem, _lm_head_hier_error, _HAS_LM_HEAD_HIER = _load_optional(
    "lm_head_hier", "verify_lm_head_hier_theorem"
)
sass_tune, verify_sass_tune, _sass_tune_error, _HAS_SASS_TUNE = _load_optional(
    "sass_tune", "verify_sass_tune"
)

_OPTIONAL_CHECKS: tuple[tuple[str, bool, Callable[[], Any] | None, str | None], ...] = (
    ("prefill", _HAS_PREFILL, verify_prefill_primitives, _prefill_error),
    ("megakernel", _HAS_MEGAKERNEL, verify_megakernel_primitives, _megakernel_error),
    ("l2_pin", _HAS_L2_PIN, verify_l2_pin_primitives, _l2_pin_error),
    ("entropy", _HAS_ENTROPY, verify_entropy_primitives, _entropy_error),
    ("lm_head_hier", _HAS_LM_HEAD_HIER, verify_lm_head_hier_theorem, _lm_head_hier_error),
    ("sass_tune", _HAS_SASS_TUNE, verify_sass_tune, _sass_tune_error),
)

PRIMITIVE_MODULES: tuple[str, ...] = (
    "anything_assembly.primitives.ptx_mma (Multi-SM mma.sync.m16n8k16 W4A16 + dynamic Split-K L2 atomic + Tree Attention)",
    "anything_assembly.primitives.lossless_bf16 (100% bit-exact 12-bit MMA BF16 + 0x6400 Q8 Cauchy-Schwarz)",
    "anything_assembly.primitives.vit_mma (Multi-arch 128x64/128x32 3-stage cp.async XOR-swizzled GEMMs + FlashAttention-2)",
    "anything_assembly.primitives.arch_kernels (Ada sm_89 FP8, Hopper sm_90a wgmma+TMA, Blackwell sm_120a FP4 & sm_100a tcgen05 TMEM)",
    "anything_assembly.primitives.sass_hmma (Direct ELF64 arch detector + 23-bit Ampere/Ada control-code HMMA binary scheduler)",
    *(("anything_assembly.primitives.prefill (Whole-prompt GEMMs, grouped experts, causal attention, chunked Gated DeltaNet)",)
      if _HAS_PREFILL else ()),
    *(("anything_assembly.primitives.megakernel (Acq/rel grid barriers, persistent tile loops, ordered split-K, evict-first loads)",)
      if _HAS_MEGAKERNEL else ()),
    *(("anything_assembly.primitives.l2_pin (CUDA stream L2 persistence window planner and C++ emitter)",)
      if _HAS_L2_PIN else ()),
    *(("anything_assembly.primitives.entropy (Shannon entropy analyzer + HUFF8, E4M3 n-bit, W8 hi4-Huffman codecs & PTX)",)
      if _HAS_ENTROPY else ()),
    *(("anything_assembly.primitives.lm_head_hier (Exact Fraction-proven 2+2+4/3+5 Cauchy-Schwarz bounds & vocab shortlist)",)
      if _HAS_LM_HEAD_HIER else ()),
    *(("anything_assembly.primitives.sass_tune (Ampere/Ada .cubin scheduling-only control-word ABAB autotuner)",)
      if _HAS_SASS_TUNE else ()),
)


def _run_check(check: Callable[[], Any]) -> Any:
    try:
        return check()
    except Exception as exc:  # a broken primitive is a failed check, not a crash of the verifier
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _passed(result: Any) -> bool:
    return bool(result["ok"]) if isinstance(result, dict) else bool(result)


def verify_all_primitives() -> dict[str, Any]:
    """Run every GPU-free self-check; shared by ``aasm primitives --verify`` and ``aasm_primitives_verify``.

    Returns ``{"ok", "primitives", "verified"}``. ``ok`` is false if any check fails or raises.
    """
    def ctrl_roundtrip() -> bool:
        ctrl = decode_ampere_ctrl(encode_ampere_ctrl(0, stall=4, yld=1, reuse=0x2))
        return (ctrl["stall"], ctrl["yield"], ctrl["reuse"]) == (4, 1, 2)

    vit_ptx = _run_check(generate_dinov2_ptx)
    vit_ok = isinstance(vit_ptx, str) and "aasm_vit_flash_attn_f16" in vit_ptx and "mma.sync.aligned.m16n8k16" in vit_ptx
    checks: dict[str, Any] = {
        "lossless_12bit_bf16_bit_exact": _run_check(verify_12bit_bf16_theorem_stdlib),
        "q8_0x6400_exact": _run_check(verify_0x6400_q8_unpack),
        "ampere_ctrl_roundtrip": _run_check(ctrl_roundtrip),
        "vit_mma_ptx_valid": vit_ok,
        "multi_arch_kernels": _run_check(verify_arch_kernels),
    }
    for mod_key, present, fn, err in _OPTIONAL_CHECKS:
        if present:
            checks[mod_key] = _run_check(fn) if fn is not None else {"ok": False, "error": err}
    return {
        "ok": all(_passed(result) for result in checks.values()),
        "primitives": list(PRIMITIVE_MODULES),
        "verified": {
            **checks,
            "bf16_states_proven": 2 * 15 * 128 if _passed(checks["lossless_12bit_bf16_bit_exact"]) else 0,
            "q8_states_proven": 256 if _passed(checks["q8_0x6400_exact"]) else 0,
            "vit_mma_ptx_lines": len(vit_ptx.splitlines()) if vit_ok else 0,
        },
    }


__all__ = [
    "EXP_BASE",
    "PRIMITIVE_MODULES",
    "PtxEmitter",
    "PtxMmaBuilder",
    "decode_ampere_ctrl",
    "detect_cubin_arch",
    "emit_fp8_mma_probe_ptx",
    "emit_sm89_fp8_gemm_ptx",
    "emit_sm90a_wgmma_tma_ptx",
    "emit_sm100a_tcgen05_tmem_ptx",
    "emit_sm120_fp4_mma_probe_ptx",
    "encode_ampere_ctrl",
    "entropy",
    "generate_dinov2_ptx",
    "l2_pin",
    "lm_head_hier",
    "megakernel",
    "pack_bf16_12bit_mma_lossless",
    "parse_cubin_text_sections",
    "patch_cubin_hmma_schedule",
    "prefill",
    "ptx_version_for_arch",
    "sass_tune",
    "verify_0x6400_q8_unpack",
    "verify_12bit_bf16_theorem_stdlib",
    "verify_all_primitives",
    "verify_arch_kernels",
    "verify_entropy_primitives",
    "verify_l2_pin_primitives",
    "verify_lm_head_hier_theorem",
    "verify_megakernel_primitives",
    "verify_prefill_primitives",
    "verify_sass_tune",
]
