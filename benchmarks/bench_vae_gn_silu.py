"""Benchmark 3: Diffusion VAE Decoder (AutoencoderKL) Fused GroupNorm + SiLU (Raw PTX vs Eager & torch.compile).

Tests exact SDXL / Flux AutoencoderKL decoder feature-map dimensions (G=32 groups):
  - [B=2, C=512, H=64, W=64]   (32 groups x 65,536 elems/group)
  - [B=2, C=256, H=128, W=128] (32 groups x 131,072 elems/group)
  - [B=1, C=128, H=256, W=256] (32 groups x 262,144 elems/group)

Raw SM86 PTX kernel:
  - 1 CTA (256 threads) per (batch, group) -> 32..64 CTAs saturating all 28 SMs!
  - Pass 1: vectorized 128-bit `ld.global.ca.v4.f32` (cache-keeping in L2/L1) accumulates (sum, sum_sq)
            via warp-shuffle + 8-warp SMEM reduction.
  - Pass 2 (same CTA, 1 bar.sync, zero kernel relaunch!): streams x, applies affine GroupNorm + fused SiLU
            in registers, writes out once via `st.global.cs.v4.f32`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (
    AasmBridge,
    L2Flusher,
    bench_abab_pair,
    bench_cuda_fn,
    check_numerics,
    compile_ptx_to_cubin,
    probe_gpu_ceiling,
)

VAE_GN_SILU_PTX = """.version 8.0
.target sm_86
.address_size 64

.visible .entry vae_groupnorm_silu_f32(
    .param .u64 out_ptr,       // [B, C, HW]
    .param .u64 x_ptr,         // [B, C, HW]
    .param .u64 w_ptr,         // [C]
    .param .u64 b_ptr,         // [C]
    .param .u32 C,
    .param .u32 G,
    .param .u32 HW,            // H * W (multiple of 4)
    .param .f32 eps
) {
    .shared .align 16 .f32 smem_sum[8];
    .shared .align 16 .f32 smem_sq[8];

    .reg .pred %p<4>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<16>;
    .reg .f32 %v<4>, %t<12>, %w0, %b0;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u64 %rd1, [x_ptr];
    ld.param.u64 %rd2, [w_ptr];
    ld.param.u64 %rd3, [b_ptr];
    ld.param.u32 %r0, [C];
    ld.param.u32 %r1, [G];
    ld.param.u32 %r2, [HW];
    ld.param.f32 %t11, [eps];

    // cta_id = b * G + g
    mov.u32 %r3, %ctaid.x;
    div.u32 %r4, %r3, %r1;        // b
    rem.u32 %r5, %r3, %r1;        // g
    div.u32 %r6, %r0, %r1;        // cpg = C / G
    mul.lo.u32 %r7, %r5, %r6;     // c_start = g * cpg

    // group_elems = cpg * HW; group_vec4 = group_elems / 4
    mul.lo.u32 %r8, %r6, %r2;     // group_elems
    shr.u32 %r9, %r8, 2;          // group_vec4
    shr.u32 %r10, %r2, 2;         // hw_vec4 = HW / 4

    // Base element offset for (b, c_start, 0) = (b * C + c_start) * HW
    mad.lo.u32 %r11, %r4, %r0, %r7;
    mul.wide.u32 %rd4, %r11, %r2; // base_elem (64-bit safe!)
    shl.b64 %rd5, %rd4, 2;        // base_bytes
    add.u64 %rd6, %rd1, %rd5;     // &x[b, c_start, 0]
    add.u64 %rd7, %rd0, %rd5;     // &out[b, c_start, 0]

    mov.u32 %r12, %tid.x;         // 0..255
    shr.u32 %r13, %r12, 5;        // warp_id 0..7
    and.b32 %r14, %r12, 31;       // lane_id 0..31

    // PASS 1: Compute sum and sum_sq over group using 128-bit coalesced loads
    mov.f32 %t0, 0f00000000;      // sum
    mov.f32 %t1, 0f00000000;      // sum_sq
    mov.u32 %r15, %r12;           // idx_vec4 = tid

LOOP_P1:
    setp.ge.u32 %p0, %r15, %r9;
    @%p0 bra DONE_P1;
    mul.wide.u32 %rd8, %r15, 16;
    add.u64 %rd9, %rd6, %rd8;
    ld.global.ca.v4.f32 {%v0, %v1, %v2, %v3}, [%rd9];
    add.f32 %t2, %v0, %v1; add.f32 %t3, %v2, %v3; add.f32 %t2, %t2, %t3;
    add.f32 %t0, %t0, %t2;
    fma.rn.f32 %t1, %v0, %v0, %t1;
    fma.rn.f32 %t1, %v1, %v1, %t1;
    fma.rn.f32 %t1, %v2, %v2, %t1;
    fma.rn.f32 %t1, %v3, %v3, %t1;
    add.u32 %r15, %r15, 256;
    bra LOOP_P1;

DONE_P1:
    // Warp butterfly reduce sum (%t0) and sum_sq (%t1)
    shfl.sync.bfly.b32 %t2, %t0, 16, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t2;
    shfl.sync.bfly.b32 %t2, %t0,  8, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t2;
    shfl.sync.bfly.b32 %t2, %t0,  4, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t2;
    shfl.sync.bfly.b32 %t2, %t0,  2, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t2;
    shfl.sync.bfly.b32 %t2, %t0,  1, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t2;

    shfl.sync.bfly.b32 %t3, %t1, 16, 0x1f, 0xffffffff; add.f32 %t1, %t1, %t3;
    shfl.sync.bfly.b32 %t3, %t1,  8, 0x1f, 0xffffffff; add.f32 %t1, %t1, %t3;
    shfl.sync.bfly.b32 %t3, %t1,  4, 0x1f, 0xffffffff; add.f32 %t1, %t1, %t3;
    shfl.sync.bfly.b32 %t3, %t1,  2, 0x1f, 0xffffffff; add.f32 %t1, %t1, %t3;
    shfl.sync.bfly.b32 %t3, %t1,  1, 0x1f, 0xffffffff; add.f32 %t1, %t1, %t3;

    setp.eq.u32 %p1, %r14, 0;
    @%p1 shl.b32 %r16, %r13, 2;
    @%p1 mov.u32 %r17, smem_sum; @%p1 add.u32 %r17, %r17, %r16; @%p1 st.shared.f32 [%r17], %t0;
    @%p1 mov.u32 %r18, smem_sq;  @%p1 add.u32 %r18, %r18, %r16; @%p1 st.shared.f32 [%r18], %t1;
    bar.sync 0;

    // Reduce 8 warps
    mov.u32 %r17, smem_sum;
    ld.shared.f32 %t0, [%r17+0];  ld.shared.f32 %t2, [%r17+4];  add.f32 %t0, %t0, %t2;
    ld.shared.f32 %t2, [%r17+8];  ld.shared.f32 %t3, [%r17+12]; add.f32 %t2, %t2, %t3; add.f32 %t0, %t0, %t2;
    ld.shared.f32 %t2, [%r17+16]; ld.shared.f32 %t3, [%r17+20]; add.f32 %t2, %t2, %t3; add.f32 %t0, %t0, %t2;
    ld.shared.f32 %t2, [%r17+24]; ld.shared.f32 %t3, [%r17+28]; add.f32 %t2, %t2, %t3; add.f32 %t0, %t0, %t2;

    mov.u32 %r18, smem_sq;
    ld.shared.f32 %t1, [%r18+0];  ld.shared.f32 %t2, [%r18+4];  add.f32 %t1, %t1, %t2;
    ld.shared.f32 %t2, [%r18+8];  ld.shared.f32 %t3, [%r18+12]; add.f32 %t2, %t2, %t3; add.f32 %t1, %t1, %t2;
    ld.shared.f32 %t2, [%r18+16]; ld.shared.f32 %t3, [%r18+20]; add.f32 %t2, %t2, %t3; add.f32 %t1, %t1, %t2;
    ld.shared.f32 %t2, [%r18+24]; ld.shared.f32 %t3, [%r18+28]; add.f32 %t2, %t2, %t3; add.f32 %t1, %t1, %t2;

    cvt.rn.f32.u32 %t4, %r8;       // float(group_elems)
    rcp.rn.f32 %t5, %t4;           // 1 / group_elems
    mul.f32 %t6, %t0, %t5;         // mean
    mul.f32 %t7, %t1, %t5;         // E[x^2]
    mul.f32 %t8, %t6, %t6;
    sub.f32 %t7, %t7, %t8;         // var
    max.f32 %t7, %t7, 0f00000000;
    add.f32 %t7, %t7, %t11;        // var + eps
    rsqrt.approx.f32 %t7, %t7;     // inv_std

    // PASS 2: Loop channel-by-channel inside this group so w[c], b[c] stay in registers!
    mov.u32 %r16, 0;               // local_c = 0..cpg-1
LOOP_C:
    setp.ge.u32 %p2, %r16, %r6;
    @%p2 bra DONE_ALL;

    add.u32 %r19, %r7, %r16;       // c = c_start + local_c
    mul.wide.u32 %rd10, %r19, 4;
    add.u64 %rd11, %rd2, %rd10;
    add.u64 %rd12, %rd3, %rd10;
    ld.global.ca.f32 %w0, [%rd11]; // gamma[c]
    ld.global.ca.f32 %b0, [%rd12]; // beta[c]
    mul.f32 %t8, %w0, %t7;         // scale = gamma[c] * inv_std
    neg.f32 %t9, %t6;
    fma.rn.f32 %t9, %t9, %t8, %b0; // shift = beta[c] - mean * scale  -> y = x * scale + shift!

    // Channel byte offset = local_c * HW * 4
    mul.wide.u32 %rd13, %r16, %r2;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd6, %rd13;    // &x[b, c, 0]
    add.u64 %rd15, %rd7, %rd13;    // &out[b, c, 0]

    mov.u32 %r15, %r12;            // hw_vec4 idx
LOOP_P2:
    setp.ge.u32 %p3, %r15, %r10;
    @%p3 bra NEXT_C;
    mul.wide.u32 %rd8, %r15, 16;
    add.u64 %rd9, %rd14, %rd8;
    ld.global.cs.v4.f32 {%v0, %v1, %v2, %v3}, [%rd9];

    // Affine GroupNorm
    fma.rn.f32 %v0, %v0, %t8, %t9;
    fma.rn.f32 %v1, %v1, %t8, %t9;
    fma.rn.f32 %v2, %v2, %t8, %t9;
    fma.rn.f32 %v3, %v3, %t8, %t9;

    // Fused SiLU: v / (1 + exp(-v))
    mul.f32 %t2, %v0, 0fBFB8AA3B; ex2.approx.ftz.f32 %t2, %t2; add.f32 %t2, %t2, 0f3F800000; rcp.approx.ftz.f32 %t2, %t2; mul.f32 %v0, %v0, %t2;
    mul.f32 %t3, %v1, 0fBFB8AA3B; ex2.approx.ftz.f32 %t3, %t3; add.f32 %t3, %t3, 0f3F800000; rcp.approx.ftz.f32 %t3, %t3; mul.f32 %v1, %v1, %t3;
    mul.f32 %t4, %v2, 0fBFB8AA3B; ex2.approx.ftz.f32 %t4, %t4; add.f32 %t4, %t4, 0f3F800000; rcp.approx.ftz.f32 %t4, %t4; mul.f32 %v2, %v2, %t4;
    mul.f32 %t5, %v3, 0fBFB8AA3B; ex2.approx.ftz.f32 %t5, %t5; add.f32 %t5, %t5, 0f3F800000; rcp.approx.ftz.f32 %t5, %t5; mul.f32 %v3, %v3, %t5;

    add.u64 %rd9, %rd15, %rd8;
    st.global.cs.v4.f32 [%rd9], {%v0, %v1, %v2, %v3};

    add.u32 %r15, %r15, 256;
    bra LOOP_P2;

NEXT_C:
    add.u32 %r16, %r16, 1;
    bra LOOP_C;

DONE_ALL:
    ret;
}
"""


def pytorch_gn_silu(x, w, b, G: int = 32, eps: float = 1e-6):
    return F.silu(F.group_norm(x, G, w, b, eps))


def main() -> None:
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    torch.cuda.set_device(dev_idx)
    device = torch.device(f"cuda:{dev_idx}")

    hw = probe_gpu_ceiling(dev_idx)
    bw_ceiling = hw["measured"]["dram_bw_gb_s"]
    cubin_path, build_info = compile_ptx_to_cubin(VAE_GN_SILU_PTX, "vae_gn_silu")
    bridge = AasmBridge()
    kern = bridge.load(cubin_path, "vae_groupnorm_silu_f32")
    flusher = L2Flusher(device, mb=24)

    results = []
    # Exact SDXL / Flux AutoencoderKL decoder feature map shapes!
    for B, C, H, W, G in [
        (2, 512, 64, 64, 32),
        (2, 256, 128, 128, 32),
        (1, 128, 256, 256, 32),
    ]:
        torch.manual_seed(3000 + C)
        x = torch.randn(B, C, H, W, device=device, dtype=torch.float32)
        w = torch.randn(C, device=device, dtype=torch.float32) * 0.2 + 1.0
        b = torch.randn(C, device=device, dtype=torch.float32) * 0.1
        ref = pytorch_gn_silu(x, w, b, G, 1e-6)
        out = torch.full_like(ref, float("nan"))
        kern.launch((B * G, 1, 1), (256, 1, 1), [out, x, w, b, ("u32", C), ("u32", G), ("u32", H * W), ("f32", 1e-6)])
        torch.cuda.synchronize()
        errs = check_numerics(out, ref)

        comp_fn = torch.compile(pytorch_gn_silu, mode="max-autotune")
        _ = comp_fn(x, w, b, G, 1e-6)
        torch.cuda.synchronize()

        b_e = bench_cuda_fn(lambda: pytorch_gn_silu(x, w, b, G, 1e-6), flusher=flusher, warmup=10, iters=40)
        b_c = bench_cuda_fn(lambda: comp_fn(x, w, b, G, 1e-6), flusher=flusher, warmup=10, iters=40)
        ab = bench_abab_pair(
            lambda: comp_fn(x, w, b, G, 1e-6),
            lambda: kern.launch((B * G, 1, 1), (256, 1, 1), [out, x, w, b, ("u32", C), ("u32", G), ("u32", H * W), ("f32", 1e-6)]),
            flusher=flusher, groups=30, iters_per_group=3,
        )
        # Compulsory bytes = 1 read + 1 write of x (note: 2-pass over x reads 2x if > L2, so compare against strict 2*numel*4 SOL!)
        comp_bytes = (2 * x.numel() + 2 * C) * 4
        ptx_bw = (comp_bytes / (ab["cand_median_ms"] * 1e-3)) / 1e9

        results.append({
            "workload": f"VAE Decoder GroupNorm+SiLU (B={B}, C={C}, {H}x{W}, G={G})",
            "regs_per_thread": kern.regs,
            "local_bytes": kern.local_bytes,
            "errors": errs,
            "eager_ms": b_e["median_ms"],
            "torch_compile_ms": b_c["median_ms"],
            "raw_ptx_ms": ab["cand_median_ms"],
            "speedup_vs_eager": round(b_e["median_ms"] / ab["cand_median_ms"], 2),
            "speedup_vs_torch_compile": ab["median_speedup"],
            "ci95_vs_compile": [ab["ci95_low"], ab["ci95_high"]],
            "effective_bw_gb_s": round(ptx_bw, 2),
            "sol_pct": round(100.0 * ptx_bw / bw_ceiling, 1),
        })

    print(json.dumps({
        "benchmark": "diffusion_vae_gn_silu",
        "device": dev_idx,
        "dram_ceiling_gb_s": bw_ceiling,
        "ptxas_log": build_info["ptxas_log"],
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
