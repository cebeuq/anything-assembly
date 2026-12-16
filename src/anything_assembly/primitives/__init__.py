"""Reusable bare-metal multi-architecture PTX & SASS assembly primitives for anything-assembly (aasm) v0.3.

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
"""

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
from anything_assembly.primitives.sass_hmma import (
    decode_ampere_ctrl,
    detect_cubin_arch,
    encode_ampere_ctrl,
    parse_cubin_text_sections,
    patch_cubin_hmma_schedule,
)

__all__ = [
    "EXP_BASE",
    "decode_ampere_ctrl",
    "detect_cubin_arch",
    "emit_fp8_mma_probe_ptx",
    "emit_sm89_fp8_gemm_ptx",
    "emit_sm90a_wgmma_tma_ptx",
    "emit_sm100a_tcgen05_tmem_ptx",
    "emit_sm120_fp4_mma_probe_ptx",
    "encode_ampere_ctrl",
    "pack_bf16_12bit_mma_lossless",
    "parse_cubin_text_sections",
    "patch_cubin_hmma_schedule",
    "ptx_version_for_arch",
    "verify_0x6400_q8_unpack",
    "verify_12bit_bf16_theorem_stdlib",
    "verify_arch_kernels",
]
