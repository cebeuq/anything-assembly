"""Benchmark 5: Diffusion DiT / Flux AdaLN-Zero (Fused LayerNorm + (1+scale)*y + shift in Raw SM86 PTX).

In DiT-XL/2, Flux, SD3.5, and Sana image diffusion transformers (D=1152 or D=1024):
  Every attention and MLP sub-block begins with AdaLN-Zero:
    y = LayerNorm(x, elementwise_affine=False) * (1 + scale[:, None, :]) + shift[:, None, :]
  PyTorch executes LayerNorm (2 DRAM passes) + broadcast add/mul/add (2 more DRAM passes).

Raw SM86 PTX kernel (`dit_adaln_1024_f32`):
  - 256 threads/CTA x v4.f32 = 1024 elements held 100% in registers!
  - Single DRAM read of x + single cached read of (scale, shift) + single DRAM write of y!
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

DIT_ADALN_1024_PTX = """.version 8.0
.target sm_86
.address_size 64

.visible .entry dit_adaln_1024_f32(
    .param .u64 out_ptr,     // [B, N, 1024]
    .param .u64 x_ptr,       // [B, N, 1024]
    .param .u64 scale_ptr,   // [B, 1024]
    .param .u64 shift_ptr,   // [B, 1024]
    .param .u32 N,
    .param .f32 eps
) {
    .shared .align 16 .f32 smem_sum[8];
    .shared .align 16 .f32 smem_sq[8];

    .reg .pred %p0;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %x<4>, %sc<4>, %sh<4>, %t<8>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u64 %rd1, [x_ptr];
    ld.param.u64 %rd2, [scale_ptr];
    ld.param.u64 %rd3, [shift_ptr];
    ld.param.u32 %r0, [N];
    ld.param.f32 %t7, [eps];

    mov.u32 %r1, %ctaid.x;        // bn = b * N + n
    div.u32 %r2, %r1, %r0;        // b
    mov.u32 %r3, %tid.x;          // 0..255
    shr.u32 %r4, %r3, 5;          // warp_id 0..7
    and.b32 %r5, %r3, 31;         // lane_id 0..31

    // x offset: (bn * 1024 + tid * 4) * 4 bytes
    shl.b32 %r6, %r1, 10;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.cs.v4.f32 {%x0, %x1, %x2, %x3}, [%rd5];

    // Accumulate sum & sum_sq in registers
    add.f32 %t0, %x0, %x1; add.f32 %t1, %x2, %x3; add.f32 %t0, %t0, %t1;
    mul.f32 %t2, %x0, %x0; fma.rn.f32 %t2, %x1, %x1, %t2;
    fma.rn.f32 %t2, %x2, %x2, %t2; fma.rn.f32 %t2, %x3, %x3, %t2;

    shfl.sync.bfly.b32 %t3, %t0, 16, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t3;
    shfl.sync.bfly.b32 %t3, %t0,  8, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t3;
    shfl.sync.bfly.b32 %t3, %t0,  4, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t3;
    shfl.sync.bfly.b32 %t3, %t0,  2, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t3;
    shfl.sync.bfly.b32 %t3, %t0,  1, 0x1f, 0xffffffff; add.f32 %t0, %t0, %t3;

    shfl.sync.bfly.b32 %t4, %t2, 16, 0x1f, 0xffffffff; add.f32 %t2, %t2, %t4;
    shfl.sync.bfly.b32 %t4, %t2,  8, 0x1f, 0xffffffff; add.f32 %t2, %t2, %t4;
    shfl.sync.bfly.b32 %t4, %t2,  4, 0x1f, 0xffffffff; add.f32 %t2, %t2, %t4;
    shfl.sync.bfly.b32 %t4, %t2,  2, 0x1f, 0xffffffff; add.f32 %t2, %t2, %t4;
    shfl.sync.bfly.b32 %t4, %t2,  1, 0x1f, 0xffffffff; add.f32 %t2, %t2, %t4;

    setp.eq.u32 %p0, %r5, 0;
    @%p0 shl.b32 %r9, %r4, 2;
    @%p0 mov.u32 %r10, smem_sum; @%p0 add.u32 %r10, %r10, %r9; @%p0 st.shared.f32 [%r10], %t0;
    @%p0 mov.u32 %r11, smem_sq;  @%p0 add.u32 %r11, %r11, %r9; @%p0 st.shared.f32 [%r11], %t2;
    bar.sync 0;

    mov.u32 %r10, smem_sum;
    ld.shared.f32 %t0, [%r10+0];  ld.shared.f32 %t1, [%r10+4];  add.f32 %t0, %t0, %t1;
    ld.shared.f32 %t1, [%r10+8];  ld.shared.f32 %t3, [%r10+12]; add.f32 %t1, %t1, %t3; add.f32 %t0, %t0, %t1;
    ld.shared.f32 %t1, [%r10+16]; ld.shared.f32 %t3, [%r10+20]; add.f32 %t1, %t1, %t3; add.f32 %t0, %t0, %t1;
    ld.shared.f32 %t1, [%r10+24]; ld.shared.f32 %t3, [%r10+28]; add.f32 %t1, %t1, %t3; add.f32 %t0, %t0, %t1;

    mov.u32 %r11, smem_sq;
    ld.shared.f32 %t2, [%r11+0];  ld.shared.f32 %t1, [%r11+4];  add.f32 %t2, %t2, %t1;
    ld.shared.f32 %t1, [%r11+8];  ld.shared.f32 %t3, [%r11+12]; add.f32 %t1, %t1, %t3; add.f32 %t2, %t2, %t1;
    ld.shared.f32 %t1, [%r11+16]; ld.shared.f32 %t3, [%r11+20]; add.f32 %t1, %t1, %t3; add.f32 %t2, %t2, %t1;
    ld.shared.f32 %t1, [%r11+24]; ld.shared.f32 %t3, [%r11+28]; add.f32 %t1, %t1, %t3; add.f32 %t2, %t2, %t1;

    // inv_D = 1/1024 = 0.0009765625 (0x3A800000)
    mul.f32 %t0, %t0, 0f3A800000;
    mul.f32 %t2, %t2, 0f3A800000;
    mul.f32 %t5, %t0, %t0;
    sub.f32 %t2, %t2, %t5;
    max.f32 %t2, %t2, 0f00000000;
    add.f32 %t2, %t2, %t7;
    rsqrt.approx.f32 %t2, %t2;

    // Load scale[b, tid*4..+3] and shift[b, tid*4..+3] (L2 cached across all N tokens!)
    shl.b32 %r9, %r2, 10;
    add.u32 %r9, %r9, %r7;
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd7, %rd2, %rd6;
    add.u64 %rd8, %rd3, %rd6;
    ld.global.ca.v4.f32 {%sc0, %sc1, %sc2, %sc3}, [%rd7];
    ld.global.ca.v4.f32 {%sh0, %sh1, %sh2, %sh3}, [%rd8];

    // y = ((x - mean) * inv_std) * (1 + scale) + shift
    add.f32 %sc0, %sc0, 0f3F800000; add.f32 %sc1, %sc1, 0f3F800000;
    add.f32 %sc2, %sc2, 0f3F800000; add.f32 %sc3, %sc3, 0f3F800000;

    sub.f32 %x0, %x0, %t0; mul.f32 %x0, %x0, %t2; fma.rn.f32 %x0, %x0, %sc0, %sh0;
    sub.f32 %x1, %x1, %t0; mul.f32 %x1, %x1, %t2; fma.rn.f32 %x1, %x1, %sc1, %sh1;
    sub.f32 %x2, %x2, %t0; mul.f32 %x2, %x2, %t2; fma.rn.f32 %x2, %x2, %sc2, %sh2;
    sub.f32 %x3, %x3, %t0; mul.f32 %x3, %x3, %t2; fma.rn.f32 %x3, %x3, %sc3, %sh3;

    add.u64 %rd9, %rd0, %rd4;
    st.global.cs.v4.f32 [%rd9], {%x0, %x1, %x2, %x3};
    ret;
}
"""


def pytorch_dit_adaln(x, scale, shift, eps: float = 1e-6):
    y = F.layer_norm(x, (x.shape[-1],), None, None, eps)
    return y * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def main() -> None:
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    torch.cuda.set_device(dev_idx)
    device = torch.device(f"cuda:{dev_idx}")

    hw = probe_gpu_ceiling(dev_idx)
    bw_ceiling = hw["measured"]["dram_bw_gb_s"]
    cubin_path, build_info = compile_ptx_to_cubin(DIT_ADALN_1024_PTX, "dit_adaln_1024")
    bridge = AasmBridge()
    kern = bridge.load(cubin_path, "dit_adaln_1024_f32")
    flusher = L2Flusher(device, mb=24)

    results = []
    # Diffusion DiT / Flux 512x512 (1024 tokens) & 1024x1024 (4096 tokens), D=1024
    for B, N in [(4, 1024), (4, 4096)]:
        D = 1024
        torch.manual_seed(5000 + N)
        x = torch.randn(B, N, D, device=device, dtype=torch.float32)
        scale = torch.randn(B, D, device=device, dtype=torch.float32) * 0.1
        shift = torch.randn(B, D, device=device, dtype=torch.float32) * 0.1
        ref = pytorch_dit_adaln(x, scale, shift, 1e-6)
        out = torch.full_like(ref, float("nan"))
        kern.launch((B * N, 1, 1), (256, 1, 1), [out, x, scale, shift, ("u32", N), ("f32", 1e-6)])
        torch.cuda.synchronize()
        errs = check_numerics(out, ref)

        comp_fn = torch.compile(pytorch_dit_adaln, mode="max-autotune")
        _ = comp_fn(x, scale, shift, 1e-6)
        torch.cuda.synchronize()
        b_e = bench_cuda_fn(lambda: pytorch_dit_adaln(x, scale, shift, 1e-6), flusher=flusher, warmup=10, iters=40)
        b_c = bench_cuda_fn(lambda: comp_fn(x, scale, shift, 1e-6), flusher=flusher, warmup=10, iters=40)
        ab = bench_abab_pair(
            lambda: comp_fn(x, scale, shift, 1e-6),
            lambda: kern.launch((B * N, 1, 1), (256, 1, 1), [out, x, scale, shift, ("u32", N), ("f32", 1e-6)]),
            flusher=flusher, groups=30, iters_per_group=3,
        )
        comp_bytes = (2 * x.numel() + 2 * B * D) * 4
        ptx_bw = (comp_bytes / (ab["cand_median_ms"] * 1e-3)) / 1e9
        results.append({
            "workload": f"DiT/Flux AdaLN-Zero (B={B}, N={N}, D={D})",
            "regs_per_thread": kern.regs,
            "local_bytes": kern.local_bytes,
            "errors": errs,
            "eager_ms": b_e["median_ms"],
            "torch_compile_ms": b_c["median_ms"],
            "raw_ptx_ms": ab["cand_median_ms"],
            "speedup_vs_eager": round(b_e["median_ms"] / ab["cand_median_ms"], 2),
            "speedup_vs_torch_compile": ab["median_speedup"],
            "ci95_vs_compile": [ab["ci95_low"], ab["ci95_high"]],
            "implied_bw_gb_s": round(ptx_bw, 2),
            "sol_pct": round(100.0 * ptx_bw / bw_ceiling, 1),
        })

    print(json.dumps({
        "benchmark": "dit_flux_adaln_zero",
        "device": dev_idx,
        "dram_ceiling_gb_s": bw_ceiling,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
