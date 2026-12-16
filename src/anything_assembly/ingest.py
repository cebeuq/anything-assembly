"""Zero-dependency (stdlib-only) neural network roofline & assembly planner for anything-assembly."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


# Precision lane bit-widths (bits per linear weight, including metadata overhead)
BF16_BPW = 16.0
BF12_LOSSLESS_BPW = 12.039  # 12-bit MMA-native BF16 + ~0.04% CSR sparse escape table
W4A16_BPW = 4.25  # 4-bit weights + FP16 scale & zero per 128-weight group (Q4_g128)


GPU_PROFILES: dict[str, dict[str, Any]] = {
    "rtx3060": {
        "id": "rtx3060",
        "name": "NVIDIA GeForce RTX 3060 (12 GB)",
        "arch": "sm_86",
        "ptxas_arch": "sm_86",
        "sms": 28,
        "vram_gb": 12.0,
        "l2_mb": 2.25,
        "dram_bw_peak_gb_s": 360.0,
        "dram_bw_gb_s": 329.5,
        "tc_fp16_fp32acc_tflops": 25.5,
        "tc_fp16_fp16acc_tflops": 51.0,
        "simt_fp32_tflops": 12.7,
        "guidance_topic": "arch/sm86",
    },
    "rtx3090": {
        "id": "rtx3090",
        "name": "NVIDIA GeForce RTX 3090 (24 GB)",
        "arch": "sm_86",
        "ptxas_arch": "sm_86",
        "sms": 82,
        "vram_gb": 24.0,
        "l2_mb": 6.0,
        "dram_bw_peak_gb_s": 936.2,
        "dram_bw_gb_s": 850.0,
        "tc_fp16_fp32acc_tflops": 71.0,
        "tc_fp16_fp16acc_tflops": 142.0,
        "simt_fp32_tflops": 35.6,
        "guidance_topic": "arch/sm86",
    },
    "a100-40g": {
        "id": "a100-40g",
        "name": "NVIDIA A100 40GB SXM4",
        "arch": "sm_80",
        "ptxas_arch": "sm_80",
        "sms": 108,
        "vram_gb": 40.0,
        "l2_mb": 40.0,
        "dram_bw_peak_gb_s": 1555.0,
        "dram_bw_gb_s": 1380.0,
        "tc_fp16_fp32acc_tflops": 312.0,
        "tc_fp16_fp16acc_tflops": 312.0,
        "simt_fp32_tflops": 19.5,
        "guidance_topic": "arch/sm80",
    },
    "a100-80g": {
        "id": "a100-80g",
        "name": "NVIDIA A100 80GB SXM4",
        "arch": "sm_80",
        "ptxas_arch": "sm_80",
        "sms": 108,
        "vram_gb": 80.0,
        "l2_mb": 40.0,
        "dram_bw_peak_gb_s": 2039.0,
        "dram_bw_gb_s": 1780.0,
        "tc_fp16_fp32acc_tflops": 312.0,
        "tc_fp16_fp16acc_tflops": 312.0,
        "simt_fp32_tflops": 19.5,
        "guidance_topic": "arch/sm80",
    },
    "cmp170hx": {
        "id": "cmp170hx",
        "name": "NVIDIA CMP 170HX (8 GB HBM2e)",
        "arch": "sm_80",
        "ptxas_arch": "sm_80",
        "sms": 70,
        "vram_gb": 8.0,
        "l2_mb": 40.0,
        "dram_bw_peak_gb_s": 1493.0,
        "dram_bw_gb_s": 1280.0,
        "tc_fp16_fp32acc_tflops": 165.0,
        "tc_fp16_fp16acc_tflops": 165.0,
        "simt_fp32_tflops": 12.6,
        "guidance_topic": "arch/sm80",
    },
    "rtx4090": {
        "id": "rtx4090",
        "name": "NVIDIA GeForce RTX 4090 (24 GB)",
        "arch": "sm_89",
        "ptxas_arch": "sm_89",
        "sms": 128,
        "vram_gb": 24.0,
        "l2_mb": 72.0,
        "dram_bw_peak_gb_s": 1008.0,
        "dram_bw_gb_s": 910.0,
        "tc_fp16_fp32acc_tflops": 165.2,
        "tc_fp16_fp16acc_tflops": 330.3,
        "tc_fp8_tflops": 330.3,
        "simt_fp32_tflops": 82.6,
        "guidance_topic": "arch/sm89",
    },
    "l40s": {
        "id": "l40s",
        "name": "NVIDIA L40S (48 GB)",
        "arch": "sm_89",
        "ptxas_arch": "sm_89",
        "sms": 142,
        "vram_gb": 48.0,
        "l2_mb": 96.0,
        "dram_bw_peak_gb_s": 864.0,
        "dram_bw_gb_s": 780.0,
        "tc_fp16_fp32acc_tflops": 362.0,
        "tc_fp16_fp16acc_tflops": 362.0,
        "tc_fp8_tflops": 733.0,
        "simt_fp32_tflops": 91.6,
        "guidance_topic": "arch/sm89",
    },
    "h100-pcie": {
        "id": "h100-pcie",
        "name": "NVIDIA H100 80GB PCIe",
        "arch": "sm_90",
        "ptxas_arch": "sm_90a",
        "sms": 114,
        "vram_gb": 80.0,
        "l2_mb": 50.0,
        "dram_bw_peak_gb_s": 2039.0,
        "dram_bw_gb_s": 1800.0,
        "tc_fp16_fp32acc_tflops": 756.0,
        "tc_fp16_fp16acc_tflops": 756.0,
        "tc_fp8_tflops": 1513.0,
        "simt_fp32_tflops": 51.0,
        "guidance_topic": "arch/sm90",
    },
    "h100": {
        "id": "h100",
        "name": "NVIDIA H100 80GB SXM5",
        "arch": "sm_90",
        "ptxas_arch": "sm_90a",
        "sms": 132,
        "vram_gb": 80.0,
        "l2_mb": 50.0,
        "dram_bw_peak_gb_s": 3350.0,
        "dram_bw_gb_s": 2950.0,
        "tc_fp16_fp32acc_tflops": 989.0,
        "tc_fp16_fp16acc_tflops": 989.0,
        "tc_fp8_tflops": 1979.0,
        "simt_fp32_tflops": 67.0,
        "guidance_topic": "arch/sm90",
    },
    "h200": {
        "id": "h200",
        "name": "NVIDIA H200 141GB SXM",
        "arch": "sm_90",
        "ptxas_arch": "sm_90a",
        "sms": 132,
        "vram_gb": 141.0,
        "l2_mb": 50.0,
        "dram_bw_peak_gb_s": 4800.0,
        "dram_bw_gb_s": 4300.0,
        "tc_fp16_fp32acc_tflops": 989.0,
        "tc_fp16_fp16acc_tflops": 989.0,
        "tc_fp8_tflops": 1979.0,
        "simt_fp32_tflops": 67.0,
        "guidance_topic": "arch/sm90",
    },
    "rtx5090": {
        "id": "rtx5090",
        "name": "NVIDIA GeForce RTX 5090 (32 GB GDDR7)",
        "arch": "sm_120",
        "ptxas_arch": "sm_120a",
        "sms": 170,
        "vram_gb": 32.0,
        "l2_mb": 96.0,
        "dram_bw_peak_gb_s": 1792.0,
        "dram_bw_gb_s": 1600.0,
        "tc_fp16_fp32acc_tflops": 209.5,
        "tc_fp16_fp16acc_tflops": 419.0,
        "tc_fp8_tflops": 419.0,
        "tc_fp4_tflops": 1676.0,
        "simt_fp32_tflops": 104.8,
        "guidance_topic": "arch/sm120",
    },
    "b200": {
        "id": "b200",
        "name": "NVIDIA B200 180GB SXM (Blackwell)",
        "arch": "sm_100",
        "ptxas_arch": "sm_100a",
        "sms": 148,
        "vram_gb": 180.0,
        "l2_mb": 126.0,
        "dram_bw_peak_gb_s": 8000.0,
        "dram_bw_gb_s": 7200.0,
        "tc_fp16_fp32acc_tflops": 2250.0,
        "tc_fp16_fp16acc_tflops": 2250.0,
        "tc_fp8_tflops": 4500.0,
        "tc_fp4_tflops": 9000.0,
        "simt_fp32_tflops": 80.0,
        "guidance_topic": "arch/sm100",
    },
}

_GPU_ALIASES: dict[str, str] = {
    "3060": "rtx3060",
    "rtx-3060": "rtx3060",
    "rtx_3060": "rtx3060",
    "sm86": "rtx3060",
    "3090": "rtx3090",
    "rtx-3090": "rtx3090",
    "rtx_3090": "rtx3090",
    "4090": "rtx4090",
    "rtx-4090": "rtx4090",
    "rtx_4090": "rtx4090",
    "sm89": "rtx4090",
    "l40": "l40s",
    "a100": "a100-80g",
    "a100-40gb": "a100-40g",
    "a100_40g": "a100-40g",
    "a100-80gb": "a100-80g",
    "a100_80g": "a100-80g",
    "a100_80gb": "a100-80g",
    "sm80": "a100-80g",
    "cmp-170hx": "cmp170hx",
    "cmp_170hx": "cmp170hx",
    "170hx": "cmp170hx",
    "h100-80g": "h100",
    "h100-80gb": "h100",
    "h100-sxm": "h100",
    "h100_sxm": "h100",
    "h100_pcie": "h100-pcie",
    "h200-sxm": "h200",
    "h200-141g": "h200",
    "sm90": "h100",
    "sm90a": "h100",
    "5090": "rtx5090",
    "rtx-5090": "rtx5090",
    "rtx_5090": "rtx5090",
    "sm120": "rtx5090",
    "sm120a": "rtx5090",
    "b200-sxm": "b200",
    "b200-180g": "b200",
    "gb200": "b200",
    "sm100": "b200",
    "sm100a": "b200",
}


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.5-0.8b": {
        "id": "qwen3.5-0.8b",
        "name": "Qwen/Qwen3.5-0.8B",
        "kind": "llm",
        "architecture": "hybrid_deltanet_transformer",
        "summary": "24-layer hybrid LLM (18x Gated DeltaNet + 6x Full Attention, 248K vocab, tied LM head)",
        "hidden_size": 1024,
        "intermediate_size": 3584,
        "vocab_size": 248320,
        "num_layers": 24,
        "num_gdn_layers": 18,
        "num_fa_layers": 6,
        "num_heads": 8,
        "num_kv_heads": 2,
        "head_dim": 256,
        "fa_qkv_rows": 5120,  # gated Q [4096] + K [512] + V [512]
        "fa_out_in": 2048,
        "gdn_heads": 16,
        "gdn_k_dim": 128,
        "gdn_v_dim": 128,
        "gdn_conv_k": 4,
        "gdn_conv_dim": 6144,
        "gdn_qkvzba_rows": 8224,  # qkv[6144] + z[2048] + b[16] + a[16]
        "gdn_out_in": 2048,
        "mlp_matrices": 3,
        "tie_word_embeddings": True,
    },
    "dinov2-vit-b14": {
        "id": "dinov2-vit-b14",
        "name": "Meta DINOv2-ViT-B/14 (518x518, reg4)",
        "kind": "vision",
        "architecture": "vision_transformer",
        "summary": "12-layer ViT-B/14 vision foundation model (518x518 -> 1,374 tokens, 304.2 GFLOPs/img)",
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "head_dim": 64,
        "intermediate_size": 3072,
        "image_size": 518,
        "patch_size": 14,
        "num_register_tokens": 4,
        "in_channels": 3,
        "mlp_matrices": 2,
        "has_layerscale": True,
    },
    "llama-3-8b": {
        "id": "llama-3-8b",
        "name": "Meta Llama-3-8B",
        "kind": "llm",
        "architecture": "dense_transformer_gqa",
        "summary": "32-layer dense GQA-4 Transformer (D=4096, I=14336 SwiGLU, 128K untied vocab)",
        "hidden_size": 4096,
        "num_layers": 32,
        "num_heads": 32,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 14336,
        "vocab_size": 128256,
        "mlp_matrices": 3,
        "tie_word_embeddings": False,
        "qk_norm": False,
    },
    "qwen3-1.7b": {
        "id": "qwen3-1.7b",
        "name": "Qwen/Qwen3-1.7B",
        "kind": "llm",
        "architecture": "dense_transformer_gqa",
        "summary": "28-layer dense GQA-2 Transformer (D=2048, I=6144 SwiGLU, QK-Norm, 152K tied vocab)",
        "hidden_size": 2048,
        "num_layers": 28,
        "num_heads": 16,
        "num_kv_heads": 8,
        "head_dim": 128,
        "intermediate_size": 6144,
        "vocab_size": 151936,
        "mlp_matrices": 3,
        "tie_word_embeddings": True,
        "qk_norm": True,
    },
    "ergo-1.1t": {
        "id": "ergo-1.1t",
        "name": "Ergo-1.1T (Sparse MoE)",
        "kind": "llm",
        "architecture": "sparse_moe_transformer",
        "summary": "64-layer frontier sparse MoE (~1.10T total, ~35.1B active, 384 routed + 1 shared expert, top-8)",
        "hidden_size": 7168,
        "num_layers": 64,
        "num_heads": 64,
        "num_kv_heads": 8,
        "head_dim": 128,
        "vocab_size": 160000,
        "num_experts": 384,
        "num_experts_per_tok": 8,
        "num_shared_experts": 1,
        "moe_intermediate_size": 2048,
        "shared_intermediate_size": 2048,
        "intermediate_size": 18432,
        "first_k_dense_replace": 0,
        "mlp_matrices": 3,
        "tie_word_embeddings": False,
    },
}

PRESET_NAMES: tuple[str, ...] = tuple(MODEL_PRESETS.keys())

_PRESET_ALIASES: dict[str, str] = {
    "qwen3.5-0.8b": "qwen3.5-0.8b",
    "qwen/qwen3.5-0.8b": "qwen3.5-0.8b",
    "qwen35-0.8b": "qwen3.5-0.8b",
    "dinov2-vit-b14": "dinov2-vit-b14",
    "dinov2-vit-b/14": "dinov2-vit-b14",
    "dinov2-base": "dinov2-vit-b14",
    "facebook/dinov2-base": "dinov2-vit-b14",
    "llama-3-8b": "llama-3-8b",
    "llama3-8b": "llama-3-8b",
    "meta-llama/meta-llama-3-8b": "llama-3-8b",
    "llama-3.1-8b": "llama-3-8b",
    "qwen3-1.7b": "qwen3-1.7b",
    "qwen/qwen3-1.7b": "qwen3-1.7b",
    "ergo-1.1t": "ergo-1.1t",
    "ergo-1t": "ergo-1.1t",
}


def resolve_gpu_profile(gpu: str) -> dict[str, Any]:
    """Return a normalized GPU hardware profile with computed ridge points."""
    key = gpu.strip().lower()
    canon = key if key in GPU_PROFILES else _GPU_ALIASES.get(key)
    if canon is None:
        valid = ", ".join(GPU_PROFILES.keys())
        raise ValueError(f"Unknown GPU profile '{gpu}'. Available: {valid}")
    prof = dict(GPU_PROFILES[canon])
    bw = prof["dram_bw_gb_s"]
    prof["ridge_point_fp32acc"] = round((prof["tc_fp16_fp32acc_tflops"] * 1e3) / bw, 2)
    prof["ridge_point_fp16acc"] = round((prof["tc_fp16_fp16acc_tflops"] * 1e3) / bw, 2)
    return prof


def list_gpus() -> list[dict[str, Any]]:
    """Return all built-in GPU roofline profiles."""
    return [resolve_gpu_profile(k) for k in GPU_PROFILES]


def _compute_hybrid_deltanet(spec: dict[str, Any], batch_size: int, seq_len: int) -> dict[str, Any]:
    d = int(spec["hidden_size"])
    inter = int(spec["intermediate_size"])
    v = int(spec["vocab_size"])
    n_gdn = int(spec["num_gdn_layers"])
    n_fa = int(spec["num_fa_layers"])
    mlp_m = int(spec.get("mlp_matrices", 3))
    tie = bool(spec.get("tie_word_embeddings", True))

    gdn_qkvzba = int(spec.get("gdn_qkvzba_rows", 8 * d + 32))
    gdn_out_in = int(spec.get("gdn_out_in", 2 * d))
    gdn_conv_dim = int(spec.get("gdn_conv_dim", 6 * d))
    gdn_conv_k = int(spec.get("gdn_conv_k", 4))
    gdn_heads = int(spec.get("gdn_heads", 16))
    gdn_k_dim = int(spec.get("gdn_k_dim", 128))
    gdn_v_dim = int(spec.get("gdn_v_dim", 128))

    fa_qkv_rows = int(spec.get("fa_qkv_rows", 5 * d))
    fa_out_in = int(spec.get("fa_out_in", 2 * d))
    fa_heads = int(spec.get("num_heads", 8))
    fa_kv_heads = int(spec.get("num_kv_heads", 2))
    fa_head_dim = int(spec.get("head_dim", 256))

    gdn_linear = (gdn_qkvzba + gdn_out_in + mlp_m * inter) * d
    gdn_other = gdn_conv_dim * gdn_conv_k + 2 * d + gdn_v_dim + 2 * gdn_heads

    fa_linear = (fa_qkv_rows + fa_out_in + mlp_m * inter) * d
    fa_other = 2 * d + 2 * fa_head_dim

    body_linear = n_gdn * gdn_linear + n_fa * fa_linear
    body_other = n_gdn * gdn_other + n_fa * fa_other + d
    embed_params = v * d
    lm_head_params = 0 if tie else v * d

    total_params = body_linear + body_other + embed_params + lm_head_params
    active_linear = body_linear + embed_params  # tied or untied lm_head always runs on full V
    active_other = body_other + (0 if tie else d)
    active_params = active_linear + active_other

    # Recurrent DeltaNet state update FLOPs (rank-1 state read/update) + conv + full attention over KV
    gdn_state_flops = n_gdn * (2 * gdn_conv_dim * gdn_conv_k + 4 * gdn_heads * gdn_k_dim * gdn_v_dim)
    fa_attn_flops = n_fa * 4 * fa_heads * fa_head_dim * max(1, seq_len)
    active_flops = batch_size * (2 * active_linear + gdn_state_flops + fa_attn_flops)

    # Recurrent FP32 DeltaNet state read + write + FA KV cache read
    gdn_state_bytes = n_gdn * gdn_heads * gdn_k_dim * gdn_v_dim * 4 * 2
    kv_bytes = n_fa * 2 * fa_kv_heads * fa_head_dim * max(1, seq_len) * 2
    fixed_bytes = body_other * 4 + gdn_state_bytes + kv_bytes

    return {
        "total_params": total_params,
        "active_params": active_params,
        "total_linear_params": body_linear + embed_params + lm_head_params,
        "active_linear_params": active_linear,
        "non_linear_params": body_other,
        "active_flops": active_flops,
        "fixed_dram_bytes": fixed_bytes,
        "effective_seq_len": max(1, seq_len),
    }


def _compute_vision_transformer(spec: dict[str, Any], batch_size: int, seq_len: int | None) -> dict[str, Any]:
    d = int(spec["hidden_size"])
    layers = int(spec["num_layers"])
    inter = int(spec["intermediate_size"])
    img = int(spec.get("image_size", 224))
    patch = int(spec.get("patch_size", 14))
    n_reg = int(spec.get("num_register_tokens", 0))
    in_ch = int(spec.get("in_channels", 3))
    mlp_m = int(spec.get("mlp_matrices", 2))
    has_ls = bool(spec.get("has_layerscale", False))

    n_patches = (img // patch) ** 2
    n_tokens = int(seq_len) if seq_len is not None else (n_patches + 1 + n_reg)

    patch_linear = in_ch * patch * patch * d
    patch_bias = d
    pos_embed = (n_patches + 1 + n_reg) * d

    block_linear = 4 * d * d + mlp_m * d * inter
    block_bias_norm = (
        4 * d  # qkv + o bias
        + (inter + d if mlp_m == 2 else 2 * inter + d)  # mlp bias
        + 4 * d  # 2x LayerNorm (w, b)
        + (2 * d if has_ls else 0)
    )
    final_norm = 2 * d

    total_linear = patch_linear + layers * block_linear
    total_other = patch_bias + pos_embed + layers * block_bias_norm + final_norm
    total_params = total_linear + total_other

    patch_flops = 2 * n_patches * d * (in_ch * patch * patch)
    block_linear_flops = 2 * n_tokens * block_linear
    block_attn_flops = 4 * n_tokens * n_tokens * d
    active_flops = batch_size * (patch_flops + layers * (block_linear_flops + block_attn_flops))

    # Input image + final token activations + non-linear biases/norms (FlashAttention-2 avoids N^2 DRAM)
    io_bytes = batch_size * (in_ch * img * img * 2 + n_tokens * d * 2)
    fixed_bytes = total_other * 2 + io_bytes

    return {
        "total_params": total_params,
        "active_params": total_params,
        "total_linear_params": total_linear,
        "active_linear_params": total_linear,
        "non_linear_params": total_other,
        "active_flops": active_flops,
        "fixed_dram_bytes": fixed_bytes,
        "effective_seq_len": n_tokens,
    }


def _compute_dense_llm(spec: dict[str, Any], batch_size: int, seq_len: int) -> dict[str, Any]:
    d = int(spec["hidden_size"])
    layers = int(spec["num_layers"])
    heads = int(spec["num_heads"])
    kv_heads = int(spec.get("num_kv_heads", heads))
    head_dim = int(spec.get("head_dim", d // max(1, heads)))
    inter = int(spec["intermediate_size"])
    v = int(spec["vocab_size"])
    mlp_m = int(spec.get("mlp_matrices", 3))
    tie = bool(spec.get("tie_word_embeddings", False))
    qk_norm = bool(spec.get("qk_norm", False))

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    attn_linear = d * q_dim + 2 * d * kv_dim + q_dim * d
    mlp_linear = mlp_m * d * inter
    norms_per_layer = 2 * d + (2 * head_dim if qk_norm else 0)

    body_linear = layers * (attn_linear + mlp_linear)
    body_other = layers * norms_per_layer + d
    embed_params = v * d
    lm_head_params = 0 if tie else v * d

    total_params = body_linear + body_other + embed_params + lm_head_params
    active_linear = body_linear + embed_params  # decode streams lm_head [V, D] + all layer linears
    active_params = active_linear + body_other + (0 if tie else d)

    attn_flops = layers * 4 * heads * head_dim * max(1, seq_len)
    active_flops = batch_size * (2 * active_linear + attn_flops)

    kv_bytes = layers * 2 * kv_heads * head_dim * max(1, seq_len) * 2
    fixed_bytes = body_other * 2 + kv_bytes

    return {
        "total_params": total_params,
        "active_params": active_params,
        "total_linear_params": body_linear + embed_params + lm_head_params,
        "active_linear_params": active_linear,
        "non_linear_params": body_other,
        "active_flops": active_flops,
        "fixed_dram_bytes": fixed_bytes,
        "effective_seq_len": max(1, seq_len),
    }


def _compute_sparse_moe(spec: dict[str, Any], batch_size: int, seq_len: int) -> dict[str, Any]:
    d = int(spec["hidden_size"])
    layers = int(spec["num_layers"])
    heads = int(spec["num_heads"])
    kv_heads = int(spec.get("num_kv_heads", heads))
    head_dim = int(spec.get("head_dim", d // max(1, heads)))
    v = int(spec["vocab_size"])
    mlp_m = int(spec.get("mlp_matrices", 3))
    tie = bool(spec.get("tie_word_embeddings", False))

    n_experts = int(spec["num_experts"])
    top_k = int(spec.get("num_experts_per_tok", 2))
    n_shared = int(spec.get("num_shared_experts", 0))
    moe_inter = int(spec.get("moe_intermediate_size", spec.get("intermediate_size", 4 * d)))
    shared_inter = int(spec.get("shared_intermediate_size", moe_inter))
    dense_inter = int(spec.get("intermediate_size", 4 * d))
    n_dense = min(layers, int(spec.get("first_k_dense_replace", 0)))
    n_moe = layers - n_dense

    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    attn_linear = d * q_dim + 2 * d * kv_dim + q_dim * d

    dense_mlp = mlp_m * d * dense_inter
    router_linear = d * n_experts
    shared_mlp = n_shared * mlp_m * d * shared_inter
    one_expert_mlp = mlp_m * d * moe_inter

    total_moe_linear = n_moe * (attn_linear + router_linear + shared_mlp + n_experts * one_expert_mlp)
    # Expected unique experts activated across a batch (upper-bounded by total experts)
    active_experts_loaded = min(n_experts, top_k * max(1, batch_size))
    active_moe_weight_linear = n_moe * (attn_linear + router_linear + shared_mlp + active_experts_loaded * one_expert_mlp)
    active_moe_flop_linear = n_moe * (attn_linear + router_linear + shared_mlp + top_k * one_expert_mlp)

    dense_linear = n_dense * (attn_linear + dense_mlp)
    body_other = layers * (2 * d) + d
    embed_params = v * d
    lm_head_params = 0 if tie else v * d

    total_linear = dense_linear + total_moe_linear + embed_params + lm_head_params
    total_params = total_linear + body_other

    # For B=1, active_params reflects single-token activated parameters
    active_linear_single = dense_linear + active_moe_flop_linear + embed_params
    active_params = active_linear_single + body_other + (0 if tie else d)
    active_weight_linear = dense_linear + active_moe_weight_linear + embed_params

    attn_flops = layers * 4 * heads * head_dim * max(1, seq_len)
    active_flops = batch_size * (2 * active_linear_single + attn_flops)

    kv_bytes = layers * 2 * kv_heads * head_dim * max(1, seq_len) * 2
    fixed_bytes = body_other * 2 + kv_bytes

    return {
        "total_params": total_params,
        "active_params": active_params,
        "total_linear_params": total_linear,
        "active_linear_params": active_weight_linear,
        "non_linear_params": body_other,
        "active_flops": active_flops,
        "fixed_dram_bytes": fixed_bytes,
        "effective_seq_len": max(1, seq_len),
    }


def _compute_model_metrics(spec: dict[str, Any], batch_size: int, seq_len: int | None) -> dict[str, Any]:
    arch = spec["architecture"]
    if arch == "hybrid_deltanet_transformer":
        return _compute_hybrid_deltanet(spec, batch_size, seq_len or 1)
    if arch == "vision_transformer":
        return _compute_vision_transformer(spec, batch_size, seq_len)
    if arch == "sparse_moe_transformer":
        return _compute_sparse_moe(spec, batch_size, seq_len or 1)
    return _compute_dense_llm(spec, batch_size, seq_len or 1)


def _normalize_config_json(raw: dict[str, Any], fallback_name: str) -> dict[str, Any]:
    """Normalize a HuggingFace config.json or custom JSON architecture spec into an internal model spec."""
    # Unwrap multimodal HF configs (e.g., Qwen3.5 / Gemma3) that nest text_config
    cfg = raw
    if isinstance(raw.get("text_config"), dict) and "hidden_size" not in raw:
        cfg = dict(raw["text_config"])
        if "model_type" not in cfg and "model_type" in raw:
            cfg["model_type"] = raw["model_type"]

    model_type = str(cfg.get("model_type", "")).lower()
    explicit_kind = str(cfg.get("kind", "")).lower()

    # Detect vision transformer configs
    is_vision = (
        explicit_kind == "vision"
        or model_type in {"vit", "dinov2", "dinov2_with_registers", "siglip_vision_model", "clip_vision_model", "eva02"}
        or ("patch_size" in cfg and "vocab_size" not in cfg)
    )
    if is_vision:
        d = int(cfg.get("hidden_size") or cfg.get("embed_dim") or 768)
        layers = int(cfg.get("num_hidden_layers") or cfg.get("num_layers") or cfg.get("depth") or 12)
        heads = int(cfg.get("num_attention_heads") or cfg.get("num_heads") or max(1, d // 64))
        mlp_ratio = float(cfg.get("mlp_ratio", 4.0))
        inter = int(cfg.get("intermediate_size") or round(d * mlp_ratio))
        img_raw = cfg.get("image_size", 224)
        img = int(img_raw[0]) if isinstance(img_raw, (list, tuple)) else int(img_raw)
        patch_raw = cfg.get("patch_size", 14)
        patch = int(patch_raw[0]) if isinstance(patch_raw, (list, tuple)) else int(patch_raw)
        act = str(cfg.get("hidden_act", "gelu")).lower()
        mlp_m = int(cfg.get("mlp_matrices", 3 if (cfg.get("use_swiglu_ffn") or "swiglu" in act or "silu" in act) else 2))
        return {
            "id": str(cfg.get("id") or fallback_name),
            "name": str(cfg.get("name") or cfg.get("_name_or_path") or fallback_name),
            "kind": "vision",
            "architecture": "vision_transformer",
            "hidden_size": d,
            "num_layers": layers,
            "num_heads": heads,
            "head_dim": int(cfg.get("head_dim") or (d // max(1, heads))),
            "intermediate_size": inter,
            "image_size": img,
            "patch_size": patch,
            "num_register_tokens": int(cfg.get("num_register_tokens", 0)),
            "in_channels": int(cfg.get("num_channels") or cfg.get("in_channels") or 3),
            "mlp_matrices": mlp_m,
            "has_layerscale": bool(cfg.get("layerscale_value") is not None or cfg.get("has_layerscale", False)),
        }

    # Text / LLM configs
    d = int(cfg.get("hidden_size") or cfg.get("d_model") or cfg.get("n_embd") or 0)
    layers = int(cfg.get("num_hidden_layers") or cfg.get("num_layers") or cfg.get("n_layer") or 0)
    if d <= 0 or layers <= 0:
        raise ValueError(
            "JSON config must specify positive hidden_size (or d_model/embed_dim) "
            "and num_hidden_layers (or num_layers)."
        )
    heads = int(cfg.get("num_attention_heads") or cfg.get("num_heads") or cfg.get("n_head") or max(1, d // 128))
    kv_heads = int(cfg.get("num_key_value_heads") or cfg.get("num_kv_heads") or heads)
    head_dim = int(cfg.get("head_dim") or (d // max(1, heads)))
    inter = int(cfg.get("intermediate_size") or cfg.get("ffn_dim") or cfg.get("n_inner") or (4 * d))
    vocab = int(cfg.get("vocab_size", 32000))
    tie = bool(cfg.get("tie_word_embeddings", False))

    non_gated_types = {"gpt2", "gpt_neox", "opt", "bert", "roberta", "bloom", "falcon"}
    if "mlp_matrices" in cfg:
        mlp_m = int(cfg["mlp_matrices"])
    elif "gated_mlp" in cfg:
        mlp_m = 3 if cfg["gated_mlp"] else 2
    else:
        mlp_m = 2 if model_type in non_gated_types else 3

    # Detect Hybrid DeltaNet / Linear Attention
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and any("linear" in str(t) or "deltanet" in str(t) for t in layer_types):
        n_gdn = sum(1 for t in layer_types if "linear" in str(t) or "deltanet" in str(t))
        n_fa = len(layer_types) - n_gdn
        gdn_v_heads = int(cfg.get("linear_num_value_heads", 16))
        gdn_k_dim = int(cfg.get("linear_key_head_dim", 128))
        gdn_v_dim = int(cfg.get("linear_value_head_dim", 128))
        gdn_k_heads = int(cfg.get("linear_num_key_heads", gdn_v_heads))
        qkv_dim = gdn_k_heads * gdn_k_dim * 2 + gdn_v_heads * gdn_v_dim
        v_total = gdn_v_heads * gdn_v_dim
        return {
            "id": str(cfg.get("id") or fallback_name),
            "name": str(cfg.get("name") or cfg.get("_name_or_path") or fallback_name),
            "kind": "llm",
            "architecture": "hybrid_deltanet_transformer",
            "hidden_size": d,
            "intermediate_size": inter,
            "vocab_size": vocab,
            "num_layers": len(layer_types),
            "num_gdn_layers": n_gdn,
            "num_fa_layers": n_fa,
            "num_heads": heads,
            "num_kv_heads": kv_heads,
            "head_dim": head_dim,
            "fa_qkv_rows": int(cfg.get("fa_qkv_rows", 2 * heads * head_dim + 2 * kv_heads * head_dim)),
            "fa_out_in": int(cfg.get("fa_out_in", heads * head_dim)),
            "gdn_heads": gdn_v_heads,
            "gdn_k_dim": gdn_k_dim,
            "gdn_v_dim": gdn_v_dim,
            "gdn_conv_k": int(cfg.get("linear_conv_kernel_dim", 4)),
            "gdn_conv_dim": int(cfg.get("gdn_conv_dim", qkv_dim)),
            "gdn_qkvzba_rows": int(cfg.get("gdn_qkvzba_rows", qkv_dim + v_total + 2 * gdn_v_heads)),
            "gdn_out_in": int(cfg.get("gdn_out_in", v_total)),
            "mlp_matrices": mlp_m,
            "tie_word_embeddings": tie,
        }

    # Detect Sparse MoE
    n_experts = int(cfg.get("num_local_experts") or cfg.get("n_routed_experts") or cfg.get("num_experts") or 0)
    if n_experts > 1:
        moe_inter = int(cfg.get("moe_intermediate_size") or inter)
        return {
            "id": str(cfg.get("id") or fallback_name),
            "name": str(cfg.get("name") or cfg.get("_name_or_path") or fallback_name),
            "kind": "llm",
            "architecture": "sparse_moe_transformer",
            "hidden_size": d,
            "num_layers": layers,
            "num_heads": heads,
            "num_kv_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "num_experts": n_experts,
            "num_experts_per_tok": int(cfg.get("num_experts_per_tok") or cfg.get("top_k") or 2),
            "num_shared_experts": int(cfg.get("n_shared_experts") or cfg.get("num_shared_experts") or 0),
            "moe_intermediate_size": moe_inter,
            "shared_intermediate_size": int(cfg.get("shared_intermediate_size") or moe_inter),
            "intermediate_size": inter,
            "first_k_dense_replace": int(cfg.get("first_k_dense_replace", 0)),
            "mlp_matrices": mlp_m,
            "tie_word_embeddings": tie,
        }

    # Standard dense Transformer LLM
    return {
        "id": str(cfg.get("id") or fallback_name),
        "name": str(cfg.get("name") or cfg.get("_name_or_path") or fallback_name),
        "kind": "llm",
        "architecture": "dense_transformer_gqa",
        "hidden_size": d,
        "num_layers": layers,
        "num_heads": heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "mlp_matrices": mlp_m,
        "tie_word_embeddings": tie,
        "qk_norm": bool(cfg.get("qk_norm") or model_type == "qwen3"),
    }


def _load_target_spec(target: str) -> tuple[dict[str, Any], str]:
    """Load a model spec from a built-in preset, local config.json / directory, or custom JSON."""
    key = target.strip().lower()
    if key in _PRESET_ALIASES:
        preset_id = _PRESET_ALIASES[key]
        return dict(MODEL_PRESETS[preset_id]), "preset"

    p = Path(target).expanduser()
    if p.is_dir():
        cfg_file = p / "config.json"
        if not cfg_file.exists():
            raise ValueError(f"Directory '{target}' does not contain a config.json file.")
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        return _normalize_config_json(raw, fallback_name=p.name), "config_json"

    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Model spec file '{target}' must contain a JSON object.")
        fallback = p.parent.name if p.name == "config.json" else p.stem
        return _normalize_config_json(raw, fallback_name=fallback), "config_json"

    valid = ", ".join(PRESET_NAMES)
    raise ValueError(
        f"Unknown model preset or missing config path '{target}'. "
        f"Built-in presets: {valid}. Or pass a path to a HuggingFace config.json / custom JSON spec."
    )


def _build_lane(
    label: str,
    bpw: float,
    metrics: dict[str, Any],
    gpu_prof: dict[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    bytes_per_weight = bpw / 8.0
    dram_bytes = int(round(metrics["active_linear_params"] * bytes_per_weight)) + int(metrics["fixed_dram_bytes"])
    total_weight_bytes = int(round(metrics["total_linear_params"] * bytes_per_weight)) + int(metrics["non_linear_params"] * 2)
    total_weight_gb = total_weight_bytes / 1e9

    vram_gb = float(gpu_prof["vram_gb"])
    usable_vram_gb = vram_gb * 0.90  # reserve 10% for activations / KV cache / runtime
    fits_vram = total_weight_gb <= usable_vram_gb
    min_gpus = max(1, int(math.ceil(total_weight_gb / max(usable_vram_gb, 0.5))))

    active_flops = float(metrics["active_flops"])
    ai = active_flops / max(dram_bytes, 1)

    bw_bytes_s = float(gpu_prof["dram_bw_gb_s"]) * 1e9
    tc32_flops_s = float(gpu_prof["tc_fp16_fp32acc_tflops"]) * 1e12
    tc16_flops_s = float(gpu_prof["tc_fp16_fp16acc_tflops"]) * 1e12

    t_bw = dram_bytes / bw_bytes_s
    t_c32 = active_flops / tc32_flops_s
    t_c16 = active_flops / tc16_flops_s

    sol_bw = batch_size / t_bw
    sol_c32 = batch_size / t_c32
    sol_c16 = batch_size / t_c16
    sol_32 = min(sol_bw, sol_c32)
    sol_16 = min(sol_bw, sol_c16)
    sol_ms = max(t_bw, t_c32) * 1000.0

    bound = "compute-bound" if ai >= float(gpu_prof["ridge_point_fp32acc"]) else "memory-bound"

    return {
        "label": label,
        "bits_per_weight": bpw,
        "dram_bytes_per_step": dram_bytes,
        "dram_mb_per_step": round(dram_bytes / 1e6, 2),
        "total_weight_gb": round(total_weight_gb, 3),
        "fits_vram": fits_vram,
        "min_gpus_for_vram": min_gpus,
        "arithmetic_intensity": round(ai, 2),
        "bound": bound,
        "sol_bw_ceiling": round(sol_bw, 2),
        "sol_compute_fp32acc": round(sol_c32, 2),
        "sol_compute_fp16acc": round(sol_c16, 2),
        "sol_ceiling": round(sol_32, 2),
        "sol_ceiling_fp16acc": round(sol_16, 2),
        "sol_ms_per_step": round(sol_ms, 4),
    }


def _recommend_plan(
    spec: dict[str, Any],
    gpu_prof: dict[str, Any],
    lanes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    arch = spec["architecture"]
    kind = spec["kind"]
    bf16 = lanes["bf16"]
    w4 = lanes["w4a16"]
    dominant = bf16["bound"]
    arch_topic = gpu_prof["guidance_topic"]

    if dominant == "compute-bound":
        rung = "R5"
        rung_title = "Custom PTX Tensor-Core GEMMs + Surgical SASS HMMA Scheduling"
        primitives = [
            "anything_assembly.primitives.vit_mma",
            "anything_assembly.primitives.sass_hmma",
        ]
        if gpu_prof["arch"] in {"sm_89", "sm_90", "sm_100", "sm_120"}:
            primitives.append("anything_assembly.primitives.arch_kernels")
        topics = ["ladder", arch_topic, "patterns/vision/image", "referee"]
        why = (
            f"BF16 arithmetic intensity ({bf16['arithmetic_intensity']:.1f} FLOPs/B) exceeds "
            f"{gpu_prof['id']} ridge point ({gpu_prof['ridge_point_fp32acc']:.1f} FLOPs/B). "
            "Throughput is governed by Tensor Core issue efficiency, SMEM swizzling, and warp scheduling."
        )
        if gpu_prof["arch"] == "sm_100":
            maximal = (
                "Blackwell sm_100a tcgen05.mma + 256 KB TMEM accumulator pipeline with 2-CTA TMA multicast "
                "and FP8/NVFP4 contract-fork lanes (up to 4,500–9,000 TFLOPS)."
            )
        elif gpu_prof["arch"] == "sm_90":
            maximal = (
                "Hopper sm_90a warp-specialized TMA (cp.async.bulk) + wgmma.mma_async.m64n64k16/k32 "
                "with setmaxnreg register reallocation and cluster multicast."
            )
        elif gpu_prof["arch"] == "sm_120":
            maximal = (
                "Blackwell sm_120a 128x128 cp.async XOR-swizzled mma.sync GEMMs with fused epilogues, "
                "pure-PTX FlashAttention-2, and optional FP8/NVFP4 m16n8k64 block-scaled contract-fork lanes."
            )
        else:
            maximal = (
                "128x64/128x128 3-stage cp.async XOR-swizzled ldmatrix+mma.sync GEMMs with fused epilogues, "
                "pure-PTX FlashAttention-2, and ABAB-gated ELF .cubin 23-bit HMMA yield/stall patching."
            )
        next_steps = [
            "aasm hw probe  # measure empirical Tensor Core FP32-acc and FP16-acc ceilings",
            f"aasm guidance {arch_topic}  # review SMEM, register cliffs, and HMMA scheduling",
            "aasm primitives --verify  # validate vit_mma PTX codegen and sass_hmma ELF patcher",
        ]
    elif arch == "hybrid_deltanet_transformer":
        rung = "R4"
        rung_title = "Persistent Single-Launch Megakernel + W4A16/BF12 + Speculative Tree MMA"
        primitives = [
            "anything_assembly.primitives.ptx_mma",
            "anything_assembly.primitives.lossless_bf16",
        ]
        topics = ["ladder", arch_topic, "patterns/gated/deltanet", "patterns/w4a16/marlin", "referee"]
        why = (
            f"BF16 decode AI ({bf16['arithmetic_intensity']:.2f} FLOPs/B) is deeply memory-bound vs "
            f"{gpu_prof['id']} ridge ({gpu_prof['ridge_point_fp32acc']:.1f} FLOPs/B). "
            "Eliminate launch/traffic gaps via a single persistent launch, 12-bit lossless BF16 or W4A16 "
            "packing, and mma.sync speculative tree verification to amortize weight reads."
        )
        maximal = (
            "Zero-PCIe single-launch persistent PTX megakernel keeping recurrent DeltaNet states in "
            "static VRAM/SMEM, 12-bit lossless BF16 (or Q4_g128 W4A16) + 0x6400 Q8 exact LM head + "
            "mma.sync.m16n8k16 speculative tree verification."
        )
        next_steps = [
            "aasm hw probe  # confirm sustained DRAM STREAM GB/s ceiling",
            "aasm guidance patterns/gated/deltanet  # review recurrent state fusion",
            "aasm primitives --verify  # verify 12-bit lossless BF16 & 0x6400 Q8 math",
        ]
    elif arch == "sparse_moe_transformer" and not w4["fits_vram"]:
        rung = "R3"
        rung_title = "Custom PTX Fused MoE Expert GEMMs + W4A16/BF12 Dequant + Sharded Collective Overlap"
        primitives = [
            "anything_assembly.primitives.ptx_mma",
            "anything_assembly.primitives.lossless_bf16",
        ]
        topics = ["ladder", arch_topic, "patterns/w4a16/marlin", "referee"]
        why = (
            f"Decode AI ({bf16['arithmetic_intensity']:.2f} FLOPs/B) is memory- and collective-bound, "
            f"and total weights ({w4['total_weight_gb']:.1f} GB in W4A16) require >= {w4['min_gpus_for_vram']}x "
            f"{gpu_prof['id']} GPUs. Skip R5/R6 SASS surgery until DRAM weight traffic and expert dispatch "
            "are compressed and overlapped."
        )
        maximal = (
            "Fused routed-expert W4A16/BF12 PTX GEMMs (lop3 in-register unpack + Split-K L2 reduction) "
            "overlapped with expert-parallel dispatch/combine across GPUs."
        )
        next_steps = [
            "aasm hw probe  # measure per-GPU DRAM bandwidth ceiling",
            "aasm guidance patterns/w4a16/marlin  # review register-only W4A16 dequantization",
            "aasm guidance ladder  # verify why R3/R4 beats premature SASS tuning here",
        ]
    else:
        rung = "R4" if w4["fits_vram"] else "R3"
        rung_title = (
            "Persistent Single-Launch Megakernel + W4A16/BF12 Weight Compression"
            if rung == "R4"
            else "Custom PTX Fused W4A16/BF12 GEMV + Split-K Reduction"
        )
        primitives = [
            "anything_assembly.primitives.ptx_mma",
            "anything_assembly.primitives.lossless_bf16",
        ]
        topics = ["ladder", arch_topic, "patterns/w4a16/marlin", "referee"]
        why = (
            f"BF16 decode AI ({bf16['arithmetic_intensity']:.2f} FLOPs/B) is strongly memory-bound vs "
            f"{gpu_prof['id']} ridge ({gpu_prof['ridge_point_fp32acc']:.1f} FLOPs/B). "
            "Compressing weight DRAM traffic (12-bit lossless BF16 or Q4_g128 W4A16) and fusing "
            "RMSNorm + QKV + RoPE + SwiGLU directly closes the dominant gap."
        )
        maximal = (
            "Single-launch persistent PTX megakernel with offline MMA-native weight repacking "
            "(12-bit lossless BF16 or W4A16 lop3 dequant), Split-K L2 atomic reductions, and "
            "speculative tree verification."
            if kind == "llm"
            else "Fused PTX Tensor Core GEMM + epilogue pipeline."
        )
        next_steps = [
            "aasm hw probe  # establish empirical DRAM bandwidth ceiling",
            "aasm guidance patterns/w4a16/marlin  # review W4A16 & BF12 packing lanes",
            "aasm primitives --verify  # verify lossless BF16 and Q8 unpack primitives",
        ]

    return {
        "rung": rung,
        "rung_title": rung_title,
        "why": why,
        "maximal_design": maximal,
        "primitives": primitives,
        "guidance_topics": topics,
        "next_steps": next_steps,
    }


def list_presets() -> list[dict[str, Any]]:
    """Return metadata for all built-in canonical model presets."""
    out: list[dict[str, Any]] = []
    for preset_id in PRESET_NAMES:
        spec = MODEL_PRESETS[preset_id]
        m = _compute_model_metrics(spec, batch_size=1, seq_len=None)
        out.append({
            "id": spec["id"],
            "name": spec["name"],
            "kind": spec["kind"],
            "architecture": spec["architecture"],
            "total_params": m["total_params"],
            "active_params": m["active_params"],
            "summary": spec["summary"],
        })
    return out


def analyze_model(
    target: str,
    gpu: str = "rtx3060",
    *,
    batch_size: int = 1,
    seq_len: int | None = None,
) -> dict[str, Any]:
    """Compute exact roofline model, DRAM traffic across BF16/BF12/W4A16, SOL ceilings, and aasm rung plan.

    Args:
        target: Built-in preset name (`qwen3.5-0.8b`, `dinov2-vit-b14`, `llama-3-8b`,
            `qwen3-1.7b`, `ergo-1.1t`), path to a HuggingFace `config.json` (or model directory),
            or path to a custom JSON architecture spec.
        gpu: Target GPU profile (`rtx3060`, `rtx3090`, `rtx4090`, `a100-80g`, `cmp170hx`, `h100`).
        batch_size: Tokens per decode step (LLM) or images per batch (Vision). Default 1.
        seq_len: Optional context length (LLM) or token count override (Vision).

    Returns:
        Structured dictionary with model parameters, GPU ceilings, BF16/BF12/W4A16 lane analysis,
        dominant bottleneck diagnosis, and recommended `aasm` optimization rung & primitives.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if seq_len is not None and seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")

    gpu_prof = resolve_gpu_profile(gpu)
    spec, source = _load_target_spec(target)
    metrics = _compute_model_metrics(spec, batch_size=batch_size, seq_len=seq_len)

    lanes = {
        "bf16": _build_lane("BF16", BF16_BPW, metrics, gpu_prof, batch_size),
        "bf12_lossless": _build_lane("BF12 (lossless)", BF12_LOSSLESS_BPW, metrics, gpu_prof, batch_size),
        "w4a16": _build_lane("W4A16", W4A16_BPW, metrics, gpu_prof, batch_size),
    }

    bf16 = lanes["bf16"]
    ridge = float(gpu_prof["ridge_point_fp32acc"])
    ai_bf16 = float(bf16["arithmetic_intensity"])
    ridge_ratio = round(ai_bf16 / max(ridge, 1e-9), 4)
    dominant = bf16["bound"]
    unit = "img/s" if spec["kind"] == "vision" else "tok/s"

    if dominant == "compute-bound":
        diag_summary = (
            f"COMPUTE-BOUND on {gpu_prof['name']}: BF16 AI {ai_bf16:.1f} FLOPs/B >= ridge {ridge:.1f} FLOPs/B "
            f"({ridge_ratio:.2f}x ridge). SOL ceiling: {bf16['sol_ceiling']:.1f} {unit} (FP32-acc) / "
            f"{bf16['sol_ceiling_fp16acc']:.1f} {unit} (FP16-acc)."
        )
    else:
        diag_summary = (
            f"MEMORY-BOUND on {gpu_prof['name']}: BF16 AI {ai_bf16:.2f} FLOPs/B < ridge {ridge:.1f} FLOPs/B "
            f"({ridge_ratio:.4f}x ridge). Single-step SOL ceilings: BF16 {bf16['sol_ceiling']:.1f} {unit}, "
            f"BF12 lossless {lanes['bf12_lossless']['sol_ceiling']:.1f} {unit}, "
            f"W4A16 {lanes['w4a16']['sol_ceiling']:.1f} {unit}."
        )

    recommendation = _recommend_plan(spec, gpu_prof, lanes)

    total_p = int(metrics["total_params"])
    active_p = int(metrics["active_params"])
    config_out = {k: v for k, v in spec.items() if k not in {"id", "name", "kind", "architecture", "summary"}}

    return {
        "ok": True,
        "target": target,
        "source": source,
        "model": {
            "id": spec["id"],
            "name": spec["name"],
            "kind": spec["kind"],
            "architecture": spec["architecture"],
            "batch_size": batch_size,
            "seq_len": int(metrics["effective_seq_len"]),
            "total_params": total_p,
            "active_params": active_p,
            "total_params_b": round(total_p / 1e9, 4),
            "active_params_b": round(active_p / 1e9, 4),
            "active_ratio": round(active_p / max(total_p, 1), 4),
            "config": config_out,
        },
        "gpu": gpu_prof,
        "work": {
            "unit": unit,
            "active_flops": int(metrics["active_flops"]),
            "active_gflops": round(metrics["active_flops"] / 1e9, 3),
        },
        "lanes": lanes,
        "diagnosis": {
            "dominant_bound": dominant,
            "arithmetic_intensity_bf16": ai_bf16,
            "ridge_point_fp32acc": ridge,
            "ridge_ratio": ridge_ratio,
            "summary": diag_summary,
        },
        "recommendation": recommendation,
    }
