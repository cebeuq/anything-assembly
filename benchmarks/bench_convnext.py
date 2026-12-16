"""Benchmark 4 (v2): ConvNeXt-Small Channel-Coalesced NHWC 7x7 Depthwise Conv2d (Raw SM86 PTX).

Fixes the 18.6% SOL uncoalesced-store bottleneck caught by anything-assembly's referee on v1:
  - Keeps ALL 36 ConvNeXt blocks strictly in NHWC layout (what LayerNorm + Linear MLP natively want!),
    eliminating ALL 72 permute/contiguous copies across the entire network!
  - Repacks depthwise weights once offline from [C, 1, 7, 7] -> [49, C].
  - Warp lanes (tid.x = 0..31) map across 32 CONTIGUOUS channels c..c+31!
  - Every input read, weight read, and output write is a 100% coalesced 128-byte transaction!
  - Each thread computes 4 horizontal output pixels (ox..ox+3) in registers, reusing the 7-tap
    horizontal window (10 input loads -> 4 outputs = 2.5x input reuse!).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/opt/aasm/worker")
from harness import (
    AasmBridge,
    L2Flusher,
    bench_abab_pair,
    bench_cuda_fn,
    check_numerics,
    compile_ptx_to_cubin,
    probe_gpu_ceiling,
)
from sass_tools import disassemble_cubin

# Grid: (ceil(W/4), H, B * (C / 32))  -- or pack (x4, y) into grid.x/y!
# Block: (32, 4, 1) = 128 threads -> 4 rows (ty=0..3) x 32 contiguous channels (tx=0..31)
# Each thread computes 4 horizontal output pixels ox0..ox0+3!
# Total output per CTA: 4 rows x 4 cols x 32 channels!
CONVNEXT_NHWC_COALESCED_PTX = """.version 8.0
.target sm_86
.address_size 64

.visible .entry convnext_dw7x7_nhwc_coalesced_f32(
    .param .u64 out_nhwc_ptr,   // [B, H, W, C]
    .param .u64 in_nhwc_ptr,    // [B, H, W, C]
    .param .u64 w_repack_ptr,   // [49, C] (offline repacked [7, 7, C])
    .param .u64 bias_ptr,       // [C]
    .param .u32 B,
    .param .u32 H,
    .param .u32 W,
    .param .u32 C
) {
    .reg .pred %p<12>;
    .reg .u32 %r<24>;
    .reg .s32 %rs<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %acc<4>;          // 4 horizontal outputs
    .reg .f32 %x<10>;           // 10 horizontal input pixels (ox0-3 .. ox0+6)
    .reg .f32 %w<7>;            // 7 weights for current ky row

    ld.param.u64 %rd0, [out_nhwc_ptr];
    ld.param.u64 %rd1, [in_nhwc_ptr];
    ld.param.u64 %rd2, [w_repack_ptr];
    ld.param.u64 %rd3, [bias_ptr];
    ld.param.u32 %r0, [B];
    ld.param.u32 %r1, [H];
    ld.param.u32 %r2, [W];
    ld.param.u32 %r3, [C];

    // Grid: (ceil(W/4), ceil(H/4), B * ceil(C/32)), Block: (32, 4, 1)
    mov.u32 %r4, %ctaid.x;      // tx_tile
    mov.u32 %r5, %ctaid.y;      // ty_tile
    mov.u32 %r6, %ctaid.z;      // b_cg
    shr.u32 %r7, %r3, 5;        // n_cg = C / 32 (ConvNeXt C=96,192,384,768 all mult of 32!)
    div.u32 %r8, %r6, %r7;      // b
    rem.u32 %r9, %r6, %r7;      // cg

    mov.u32 %r10, %tid.x;       // lane 0..31
    mov.u32 %r11, %tid.y;       // row_in_tile 0..3

    shl.b32 %r12, %r9, 5;
    add.u32 %r12, %r12, %r10;   // c = cg * 32 + lane
    shl.b32 %r13, %r4, 2;       // ox0 = tx_tile * 4
    shl.b32 %r14, %r5, 2;
    add.u32 %r14, %r14, %r11;   // oy = ty_tile * 4 + row_in_tile

    setp.ge.u32 %p0, %r14, %r1; // oy >= H
    setp.ge.u32 %p1, %r12, %r3; // c >= C
    or.pred %p0, %p0, %p1;
    @%p0 bra DONE;

    // Load bias[c] (100% coalesced across 32 lanes!)
    mul.wide.u32 %rd4, %r12, 4;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.ca.f32 %acc0, [%rd5];
    mov.f32 %acc1, %acc0;
    mov.f32 %acc2, %acc0;
    mov.f32 %acc3, %acc0;

    // Precompute batch base offset in elements: b * H * W * C + c
    mul.lo.u32 %r15, %r1, %r2;      // H * W
    mul.wide.u32 %rd6, %r8, %r15;   // b * H * W
    cvt.u64.u32 %rd7, %r3;          // C
    mul.lo.u64 %rd6, %rd6, %rd7;    // b * H * W * C
    cvt.u64.u32 %rd8, %r12;         // c
    add.u64 %rd6, %rd6, %rd8;       // b * H * W * C + c
    shl.b64 %rd6, %rd6, 2;          // bytes
    add.u64 %rd9, %rd1, %rd6;       // &in[b, 0, 0, c]

    // Pixel stride in bytes = C * 4; Row stride in bytes = W * C * 4
    mul.wide.u32 %rd10, %r3, 4;     // stride_x_bytes = C * 4
    mul.wide.u32 %rd11, %r2, %r3;
    shl.b64 %rd11, %rd11, 2;        // stride_y_bytes = W * C * 4

    // Precompute x-valid predicates for the 10 horizontal taps: gx_k = ox0 - 3 + k (k=0..9)
    cvt.s32.u32 %rs0, %r13;
    cvt.s32.u32 %rs1, %r2;          // (int)W
    cvt.s32.u32 %rs2, %r1;          // (int)H
    sub.s32 %rs3, %rs0, 3;          // gx0 = ox0 - 3

    // Loop over ky = 0..6
    mov.s32 %rs4, 0;                // ky
LOOP_KY:
    setp.ge.s32 %p0, %rs4, 7;
    @%p0 bra STORE_OUT;

    // gy = oy + ky - 3
    cvt.s32.u32 %rs5, %r14;
    add.s32 %rs5, %rs5, %rs4;
    sub.s32 %rs5, %rs5, 3;
    setp.lt.s32 %p1, %rs5, 0;
    setp.ge.s32 %p2, %rs5, %rs2;
    or.pred %p1, %p1, %p2;
    @%p1 bra NEXT_KY;               // entire row out of vertical bounds -> skip!

    // Row base pointer: &in[b, gy, 0, c]
    cvt.s64.s32 %rd12, %rs5;
    mul.lo.s64 %rd12, %rd12, %rd11;
    add.u64 %rd12, %rd9, %rd12;

    // Load 7 weights for row ky: w[ky*7 + kx, c] (100% coalesced across 32 lanes!)
    mul.lo.u32 %r16, %rs4, 7;       // ky * 7
    mul.wide.u32 %rd13, %r16, %r3;  // ky * 7 * C
    add.u64 %rd13, %rd13, %rd8;     // + c
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd2, %rd13;     // &w[ky*7 + 0, c]
"""

# Load 7 weights + 10 horizontal inputs + compute 4 output accumulators (28 FMAs per ky row!)
w_and_x_lines = []
for kx in range(7):
    if kx == 0:
        w_and_x_lines.append("    ld.global.ca.f32 %w0, [%rd13];")
    else:
        w_and_x_lines.append(f"    add.u64 %rd13, %rd13, %rd10; ld.global.ca.f32 %w{kx}, [%rd13];")

for k in range(10):
    w_and_x_lines.append(
        f"    add.s32 %rs6, %rs3, {k};"
        f" mov.f32 %x{k}, 0f00000000;"
        f" setp.ge.s32 %p3, %rs6, 0; setp.lt.s32 %p4, %rs6, %rs1; and.pred %p3, %p3, %p4;"
        f" @%p3 cvt.s64.s32 %rd14, %rs6; @%p3 mul.lo.s64 %rd14, %rd14, %rd10;"
        f" @%p3 add.u64 %rd14, %rd12, %rd14; @%p3 ld.global.ca.f32 %x{k}, [%rd14];"
    )

# 4 horizontal pixels x 7 taps = 28 FMAs in registers with ZERO memory access!
for p in range(4):
    for kx in range(7):
        w_and_x_lines.append(f"    fma.rn.f32 %acc{p}, %x{p + kx}, %w{kx}, %acc{p};")

CONVNEXT_NHWC_COALESCED_FOOTER = """
NEXT_KY:
    add.s32 %rs4, %rs4, 1;
    bra LOOP_KY;

STORE_OUT:
    // Base output pointer &out[b, oy, ox0, c] (100% coalesced 128B stores!)
    add.u64 %rd15, %rd0, %rd6;      // &out[b, 0, 0, c]
    cvt.u64.u32 %rd12, %r14;
    mul.lo.u64 %rd12, %rd12, %rd11; // oy * stride_y_bytes
    add.u64 %rd15, %rd15, %rd12;
    cvt.u64.u32 %rd14, %r13;
    mul.lo.u64 %rd14, %rd14, %rd10; // ox0 * stride_x_bytes
    add.u64 %rd15, %rd15, %rd14;

    setp.lt.u32 %p5, %r13, %r2; @%p5 st.global.cs.f32 [%rd15], %acc0;
    add.u32 %r17, %r13, 1; add.u64 %rd15, %rd15, %rd10;
    setp.lt.u32 %p6, %r17, %r2; @%p6 st.global.cs.f32 [%rd15], %acc1;
    add.u32 %r17, %r13, 2; add.u64 %rd15, %rd15, %rd10;
    setp.lt.u32 %p7, %r17, %r2; @%p7 st.global.cs.f32 [%rd15], %acc2;
    add.u32 %r17, %r13, 3; add.u64 %rd15, %rd15, %rd10;
    setp.lt.u32 %p8, %r17, %r2; @%p8 st.global.cs.f32 [%rd15], %acc3;
DONE:
    ret;
}
"""

FULL_COALESCED_PTX = CONVNEXT_NHWC_COALESCED_PTX + "\n".join(w_and_x_lines) + CONVNEXT_NHWC_COALESCED_FOOTER


def pytorch_dw7x7_block_nhwc(x_nhwc, weight_nchw, bias):
    """Standard PyTorch ConvNeXt path starting/ending in NHWC."""
    x_nchw = x_nhwc.permute(0, 3, 1, 2).contiguous()
    y = F.conv2d(x_nchw, weight_nchw, bias, stride=1, padding=3, groups=weight_nchw.shape[0])
    return y.permute(0, 2, 3, 1).contiguous()


def pytorch_dw7x7_nchw_only(x_nchw, weight_nchw, bias):
    """Pure cuDNN NCHW depthwise conv (no permute) for the strictest possible baseline."""
    return F.conv2d(x_nchw, weight_nchw, bias, stride=1, padding=3, groups=weight_nchw.shape[0])


def main() -> None:
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    torch.cuda.set_device(dev_idx)
    device = torch.device(f"cuda:{dev_idx}")

    hw = probe_gpu_ceiling(dev_idx)
    bw_ceiling = hw["measured"]["dram_bw_gb_s"]
    cubin_path, build_info = compile_ptx_to_cubin(FULL_COALESCED_PTX, "convnext_dw7x7_nhwc_coal")
    bridge = AasmBridge()
    kern = bridge.load(cubin_path, "convnext_dw7x7_nhwc_coalesced_f32")
    flusher = L2Flusher(device, mb=24)

    results = []
    for B, C, H, W in [
        (16, 96, 56, 56),
        (16, 192, 28, 28),
        (16, 384, 14, 14),
        (16, 768, 7, 7),
    ]:
        torch.manual_seed(4100 + C)
        x_nhwc = torch.randn(B, H, W, C, device=device, dtype=torch.float32)
        x_nchw = x_nhwc.permute(0, 3, 1, 2).contiguous()
        w_nchw = torch.randn(C, 1, 7, 7, device=device, dtype=torch.float32) * 0.1
        # Offline weight repack: [C, 1, 7, 7] -> [49, C]
        w_repack = w_nchw.reshape(C, 49).transpose(0, 1).contiguous()
        b = torch.randn(C, device=device, dtype=torch.float32) * 0.1

        ref = pytorch_dw7x7_block_nhwc(x_nhwc, w_nchw, b)
        out = torch.full_like(ref, float("nan"))
        gx, gy, gz = (W + 3) // 4, (H + 3) // 4, B * (C // 32)
        kern.launch((gx, gy, gz), (32, 4, 1), [out, x_nhwc, w_repack, b, ("u32", B), ("u32", H), ("u32", W), ("u32", C)])
        torch.cuda.synchronize()
        errs = check_numerics(out, ref)

        comp_nhwc = torch.compile(pytorch_dw7x7_block_nhwc, mode="max-autotune")
        _ = comp_nhwc(x_nhwc, w_nchw, b)
        torch.cuda.synchronize()

        b_cudnn_nchw = bench_cuda_fn(lambda: pytorch_dw7x7_nchw_only(x_nchw, w_nchw, b), flusher=flusher, warmup=10, iters=40)
        b_e = bench_cuda_fn(lambda: pytorch_dw7x7_block_nhwc(x_nhwc, w_nchw, b), flusher=flusher, warmup=10, iters=40)
        b_c = bench_cuda_fn(lambda: comp_nhwc(x_nhwc, w_nchw, b), flusher=flusher, warmup=10, iters=40)
        ab_comp = bench_abab_pair(
            lambda: comp_nhwc(x_nhwc, w_nchw, b),
            lambda: kern.launch((gx, gy, gz), (32, 4, 1), [out, x_nhwc, w_repack, b, ("u32", B), ("u32", H), ("u32", W), ("u32", C)]),
            flusher=flusher, groups=30, iters_per_group=3,
        )
        ab_cudnn = bench_abab_pair(
            lambda: pytorch_dw7x7_nchw_only(x_nchw, w_nchw, b),
            lambda: kern.launch((gx, gy, gz), (32, 4, 1), [out, x_nhwc, w_repack, b, ("u32", B), ("u32", H), ("u32", W), ("u32", C)]),
            flusher=flusher, groups=30, iters_per_group=3,
        )
        comp_bytes = (2 * x_nhwc.numel() + w_repack.numel() + b.numel()) * 4
        ptx_bw = (comp_bytes / (ab_comp["cand_median_ms"] * 1e-3)) / 1e9
        results.append({
            "workload": f"ConvNeXt-Small Coalesced NHWC DW7x7 (B={B}, C={C}, {H}x{W})",
            "regs_per_thread": kern.regs,
            "local_bytes": kern.local_bytes,
            "errors": errs,
            "cudnn_nchw_only_ms": ab_cudnn["base_median_ms"],
            "eager_with_permute_ms": b_e["median_ms"],
            "torch_compile_ms": b_c["median_ms"],
            "raw_ptx_ms": ab_comp["cand_median_ms"],
            "speedup_vs_cudnn_nchw_only": ab_cudnn["median_speedup"],
            "speedup_vs_eager": round(b_e["median_ms"] / ab_comp["cand_median_ms"], 2),
            "speedup_vs_torch_compile": ab_comp["median_speedup"],
            "ci95_vs_compile": [ab_comp["ci95_low"], ab_comp["ci95_high"]],
            "effective_bw_gb_s": round(ptx_bw, 2),
            "sol_pct": round(100.0 * ptx_bw / bw_ceiling, 1),
        })

    # FULL 36-BLOCK REAL timm ConvNeXt-Small kept NHWC inside every stage (ZERO permutes per block!)
    model_ref = timm.create_model("convnext_small", pretrained=False).to(device).eval()
    model_ptx = copy.deepcopy(model_ref).eval()

    def make_nhwc_stage_forward(stage):
        # Pre-repack all block depthwise weights once offline -> [49, C]
        repacked = []
        for blk in stage.blocks:
            C_ = blk.conv_dw.weight.shape[0]
            w_r = blk.conv_dw.weight.detach().reshape(C_, 49).transpose(0, 1).contiguous()
            b_r = blk.conv_dw.bias.detach().contiguous()
            repacked.append((blk, w_r, b_r))

        def fwd(x):
            x = stage.downsample(x)
            # Permute ONCE at stage entry instead of 2x per block (saves 64 full tensor transposes!)
            x_nhwc = x.permute(0, 2, 3, 1).contiguous()
            B_, H_, W_, C_ = x_nhwc.shape
            buf = torch.empty_like(x_nhwc)
            gx_, gy_, gz_ = (W_ + 3) // 4, (H_ + 3) // 4, B_ * (C_ // 32)
            for blk, w_r, b_r in repacked:
                kern.launch((gx_, gy_, gz_), (32, 4, 1), [buf, x_nhwc, w_r, b_r, ("u32", B_), ("u32", H_), ("u32", W_), ("u32", C_)])
                y = blk.norm(buf)
                y = blk.mlp(y)
                if blk.gamma is not None:
                    y = y.mul(blk.gamma)
                x_nhwc = x_nhwc + y
            return x_nhwc.permute(0, 3, 1, 2).contiguous()
        return fwd

    stages_patched = 0
    for st in model_ptx.stages:
        st.forward = make_nhwc_stage_forward(st)
        stages_patched += 1

    img = torch.randn(16, 3, 224, 224, device=device, dtype=torch.float32)
    with torch.inference_mode():
        out_m_ref = model_ref(img)
        out_m_ptx = model_ptx(img)
        err_m = check_numerics(out_m_ptx, out_m_ref)
        model_comp = torch.compile(model_ref, mode="default")
        _ = model_comp(img)
        torch.cuda.synchronize()
        ab_e = bench_abab_pair(lambda: model_ref(img), lambda: model_ptx(img), groups=15, iters_per_group=2)
        ab_c = bench_abab_pair(lambda: model_comp(img), lambda: model_ptx(img), groups=15, iters_per_group=2)

    print(json.dumps({
        "benchmark": "convnext_small_v2_coalesced",
        "device": dev_idx,
        "dram_ceiling_gb_s": bw_ceiling,
        "ptxas_log": build_info["ptxas_log"],
        "ops": results,
        "e2e_convnext_small_36blocks": {
            "stages_patched": stages_patched,
            "errors": err_m,
            "eager_ms": ab_e["base_median_ms"],
            "torch_compile_ms": ab_c["base_median_ms"],
            "ptx_dropin_ms": ab_e["cand_median_ms"],
            "e2e_speedup_vs_eager": ab_e["median_speedup"],
            "e2e_speedup_vs_compile": ab_c["median_speedup"],
            "ci95_vs_eager": [ab_e["ci95_low"], ab_e["ci95_high"]],
            "ci95_vs_compile": [ab_c["ci95_low"], ab_c["ci95_high"]],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
