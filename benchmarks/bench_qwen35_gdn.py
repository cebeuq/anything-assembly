"""Benchmark 1: Qwen3.5-0.8B Gated DeltaNet Recurrent Decode (Raw PTX vs PyTorch Eager & torch.compile).

Exact Qwen3.5 Gated DeltaNet decode recurrence (T=1, K=128, V=128, H=16 heads):
  1. q = q / (||q||_2 + eps) * (1 / sqrt(K))
  2. k = k / (||k||_2 + eps)
  3. S = exp(g) * S
  4. kv_mem = sum_i k[i] * S[i, :]
  5. delta = beta * (v - kv_mem)
  6. S = S + outer(k, delta)
  7. out = sum_i q[i] * S[i, :]

Raw SM86 PTX kernel:
  - 4 CTAs per (batch, head) -> 64 CTAs even at B=1 (saturates all 28 SMs of RTX 3060!)
  - 128 threads/CTA = 4 warps; each warp owns 32 rows of K across 32 contiguous columns of V!
  - Coalesced 128-byte warp reads/writes on S[B, H, K=128, V=128]!
  - Holds entire 32-element slice of S in registers during decay -> kv_mem -> delta update -> readout!
  - Touches state S in GDDR6 strictly ONCE read + ONCE write (minimum physical compulsory traffic!).
"""

from __future__ import annotations

import json
import math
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

# 128 threads/CTA (4 warps), 32 V-columns per CTA (4 CTAs per (B,H) head -> 64 CTAs at B=1, H=16!).
# Warp w (0..3) handles K rows [w*32 .. w*32 + 31], lane (0..31) handles V column v_base + lane!
# Total registers per thread: ~48 -> 3-4 active blocks/SM, 0 spills, 100% coalesced 128B transactions!
GDN_DECODE_PTX = """.version 8.0
.target sm_86
.address_size 64

.visible .entry qwen35_gdn_decode_f32(
    .param .u64 out_ptr,     // [B, H, 128]
    .param .u64 state_ptr,   // [B, H, 128, 128] in-place updated!
    .param .u64 q_ptr,       // [B, H, 128]
    .param .u64 k_ptr,       // [B, H, 128]
    .param .u64 v_ptr,       // [B, H, 128]
    .param .u64 g_ptr,       // [B, H] log-decay
    .param .u64 beta_ptr,    // [B, H]
    .param .f32 scale_q,     // 1 / sqrt(128)
    .param .f32 eps          // 1e-6
) {
    .shared .align 16 .f32 smem_q[128];
    .shared .align 16 .f32 smem_k[128];
    .shared .align 16 .f32 smem_red[128]; // 4 warps x 32 lanes
    .shared .align 16 .f32 smem_norm[8];  // 4 warps q_sq + 4 warps k_sq

    .reg .pred %p<4>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<16>;
    .reg .f32 %s<32>;       // 32 register-resident state elements per thread!

    // Load params
    ld.param.u64 %rd0, [out_ptr];
    ld.param.u64 %rd1, [state_ptr];
    ld.param.u64 %rd2, [q_ptr];
    ld.param.u64 %rd3, [k_ptr];
    ld.param.u64 %rd4, [v_ptr];
    ld.param.u64 %rd5, [g_ptr];
    ld.param.u64 %rd6, [beta_ptr];
    ld.param.f32 %f14, [scale_q];
    ld.param.f32 %f15, [eps];

    // cta_id = bh * 4 + v_tile
    mov.u32 %r0, %ctaid.x;
    shr.u32 %r1, %r0, 2;          // bh = cta_id / 4
    and.b32 %r2, %r0, 3;          // v_tile = cta_id % 4
    shl.b32 %r3, %r2, 5;          // v_base = v_tile * 32

    mov.u32 %r4, %tid.x;          // 0..127
    shr.u32 %r5, %r4, 5;          // warp_id = tid / 32 (0..3)
    and.b32 %r6, %r4, 31;         // lane_id = tid % 32 (0..31)
    shl.b32 %r7, %r5, 5;          // k_base = warp_id * 32

    // 1. Load q[bh, 0..127] and k[bh, 0..127] (1 elem/thread) & compute L2 norms
    shl.b32 %r8, %r1, 7;          // bh * 128
    add.u32 %r9, %r8, %r4;        // bh * 128 + tid
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd8, %rd2, %rd7;
    add.u64 %rd9, %rd3, %rd7;
    ld.global.ca.f32 %f0, [%rd8]; // q_val
    ld.global.ca.f32 %f1, [%rd9]; // k_val

    mul.f32 %f2, %f0, %f0;        // q^2
    mul.f32 %f3, %f1, %f1;        // k^2
    // Warp butterfly reduction for q^2 and k^2
    shfl.sync.bfly.b32 %f4, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f4;

    shfl.sync.bfly.b32 %f5, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;

    setp.eq.u32 %p0, %r6, 0;
    @%p0 mul.lo.u32 %r10, %r5, 4;
    @%p0 mov.u32 %r11, smem_norm;
    @%p0 add.u32 %r12, %r11, %r10;
    @%p0 st.shared.f32 [%r12], %f2;
    @%p0 st.shared.f32 [%r12 + 16], %f3;
    bar.sync 0;

    // Sum 4 warp partial norms & normalize q, k into smem_q, smem_k
    mov.u32 %r11, smem_norm;
    ld.shared.f32 %f2, [%r11 + 0];  ld.shared.f32 %f4, [%r11 + 4];  add.f32 %f2, %f2, %f4;
    ld.shared.f32 %f4, [%r11 + 8];  ld.shared.f32 %f5, [%r11 + 12]; add.f32 %f4, %f4, %f5;
    add.f32 %f2, %f2, %f4;          // ||q||^2
    add.f32 %f2, %f2, %f15;         // + eps
    rsqrt.approx.f32 %f2, %f2;
    mul.f32 %f2, %f2, %f14;         // inv_norm_q * scale_q
    mul.f32 %f0, %f0, %f2;

    ld.shared.f32 %f3, [%r11 + 16]; ld.shared.f32 %f4, [%r11 + 20]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r11 + 24]; ld.shared.f32 %f5, [%r11 + 28]; add.f32 %f4, %f4, %f5;
    add.f32 %f3, %f3, %f4;          // ||k||^2
    add.f32 %f3, %f3, %f15;         // + eps
    rsqrt.approx.f32 %f3, %f3;
    mul.f32 %f1, %f1, %f3;

    shl.b32 %r13, %r4, 2;
    mov.u32 %r14, smem_q; add.u32 %r14, %r14, %r13; st.shared.f32 [%r14], %f0;
    mov.u32 %r15, smem_k; add.u32 %r15, %r15, %r13; st.shared.f32 [%r15], %f1;
    bar.sync 0;

    // Load scalar g[bh] -> decay = exp(g), beta[bh], and v[bh, v_base + lane]
    mul.wide.u32 %rd10, %r1, 4;
    add.u64 %rd11, %rd5, %rd10;
    add.u64 %rd12, %rd6, %rd10;
    ld.global.ca.f32 %f6, [%rd11];     // g
    mul.f32 %f6, %f6, 0f3FB8AA3B;      // g * log2(e)
    ex2.approx.ftz.f32 %f6, %f6;       // decay = exp(g)
    ld.global.ca.f32 %f7, [%rd12];     // beta

    add.u32 %r16, %r3, %r6;            // v_col = v_base + lane
    add.u32 %r17, %r8, %r16;           // bh * 128 + v_col
    mul.wide.u32 %rd13, %r17, 4;
    add.u64 %rd14, %rd4, %rd13;
    ld.global.ca.f32 %f8, [%rd14];     // v_val

    // Base pointer into state S[bh, k_base + 0, v_col]
    // S layout: [B*H, 128, 128], row stride = 128 floats = 512 bytes
    shl.b32 %r18, %r1, 14;             // bh * 16384
    shl.b32 %r19, %r7, 7;              // k_base * 128
    add.u32 %r20, %r18, %r19;
    add.u32 %r20, %r20, %r16;          // bh*16384 + k_base*128 + v_col
    mul.wide.u32 %rd15, %r20, 4;
    add.u64 %rd16, %rd1, %rd15;        // &S[bh, k_base, v_col]

    // SMEM base for this warp's 32 elements of k and q
    shl.b32 %r21, %r7, 2;              // k_base * 4 bytes
    mov.u32 %r15, smem_k; add.u32 %r15, %r15, %r21;
    mov.u32 %r14, smem_q; add.u32 %r14, %r14, %r21;

    // 2. SINGLE READ PASS: Load 32 state rows into registers, apply decay, accumulate kv_part!
    mov.f32 %f9, 0f00000000; // kv_part
"""

# Generate the clean unrolled 32-row register-resident load+decay+dot, update+store+readout blocks!
load_lines = []
for i in range(32):
    off = i * 512
    koff = i * 4
    load_lines.append(
        f"    ld.global.cs.f32 %s{i}, [%rd16 + {off}];"
        f" ld.shared.f32 %f10, [%r15 + {koff}];"
        f" mul.f32 %s{i}, %s{i}, %f6;"
        f" fma.rn.f32 %f9, %f10, %s{i}, %f9;"
    )

mid_block = """
    // 3. Cross-warp reduction of kv_part across 4 warps in smem_red[warp_id*32 + lane]
    shl.b32 %r22, %r4, 2;
    mov.u32 %r23, smem_red; add.u32 %r23, %r23, %r22;
    st.shared.f32 [%r23], %f9;
    bar.sync 0;

    shl.b32 %r22, %r6, 2;              // lane * 4
    mov.u32 %r23, smem_red; add.u32 %r23, %r23, %r22;
    ld.shared.f32 %f9,  [%r23 + 0];
    ld.shared.f32 %f10, [%r23 + 128];
    ld.shared.f32 %f11, [%r23 + 256];
    ld.shared.f32 %f12, [%r23 + 384];
    add.f32 %f9, %f9, %f10;
    add.f32 %f11, %f11, %f12;
    add.f32 %f9, %f9, %f11;            // kv_mem[v_col]

    // delta = beta * (v - kv_mem)
    sub.f32 %f10, %f8, %f9;
    mul.f32 %f10, %f10, %f7;           // delta[v_col]

    // 4. SINGLE WRITE PASS: Update S in registers, store ONCE, and accumulate out_part!
    mov.f32 %f11, 0f00000000;          // out_part
"""

store_lines = []
for i in range(32):
    off = i * 512
    koff = i * 4
    store_lines.append(
        f"    ld.shared.f32 %f12, [%r15 + {koff}];"
        f" ld.shared.f32 %f13, [%r14 + {koff}];"
        f" fma.rn.f32 %s{i}, %f12, %f10, %s{i};"
        f" st.global.cs.f32 [%rd16 + {off}], %s{i};"
        f" fma.rn.f32 %f11, %f13, %s{i}, %f11;"
    )

epilogue = """
    // 5. Cross-warp reduction of out_part and write out[bh, v_col]
    bar.sync 0;
    shl.b32 %r22, %r4, 2;
    mov.u32 %r23, smem_red; add.u32 %r23, %r23, %r22;
    st.shared.f32 [%r23], %f11;
    bar.sync 0;

    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra DONE;
    shl.b32 %r22, %r6, 2;
    mov.u32 %r23, smem_red; add.u32 %r23, %r23, %r22;
    ld.shared.f32 %f11, [%r23 + 0];
    ld.shared.f32 %f12, [%r23 + 128];
    ld.shared.f32 %f13, [%r23 + 256];
    ld.shared.f32 %f0,  [%r23 + 384];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f0;
    add.f32 %f11, %f11, %f13;

    add.u64 %rd17, %rd0, %rd13;        // &out[bh, v_col]
    st.global.f32 [%rd17], %f11;
DONE:
    ret;
}
"""

FULL_GDN_PTX = GDN_DECODE_PTX + "\n".join(load_lines) + mid_block + "\n".join(store_lines) + epilogue


def pytorch_gdn_decode(q, k, v, g, beta, state, scale_q: float, eps: float = 1e-6):
    """Exact Qwen3.5 Gated DeltaNet recurrent decode step in PyTorch."""
    q_n = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + eps) * scale_q
    k_n = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + eps)
    decay = torch.exp(g).unsqueeze(-1).unsqueeze(-1)
    state.mul_(decay)
    # kv_mem: [B, H, V] = sum_k k_n[B, H, K, 1] * state[B, H, K, V]
    kv_mem = (state * k_n.unsqueeze(-1)).sum(dim=-2)
    delta = (v - kv_mem) * beta.unsqueeze(-1)
    state.add_(k_n.unsqueeze(-1) * delta.unsqueeze(-2))
    out = (state * q_n.unsqueeze(-1)).sum(dim=-2)
    return out


def main() -> None:
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    torch.cuda.set_device(dev_idx)
    device = torch.device(f"cuda:{dev_idx}")

    hw = probe_gpu_ceiling(dev_idx)
    bw_ceiling = hw["measured"]["dram_bw_gb_s"]
    cubin_path, build_info = compile_ptx_to_cubin(FULL_GDN_PTX, "qwen35_gdn_decode")
    bridge = AasmBridge()
    kern = bridge.load(cubin_path, "qwen35_gdn_decode_f32")

    flusher = L2Flusher(device, mb=24)
    results = []

    # Qwen3.5-0.8B exact head dims: H=16, K=128, V=128, across B=1 (single-user decode) and B=8 (batched decode)
    for B, H in [(1, 16), (4, 16), (16, 16)]:
        K, V = 128, 128
        scale_q = 1.0 / math.sqrt(K)
        eps = 1e-6
        torch.manual_seed(1234 + B)
        q = torch.randn(B, H, K, device=device, dtype=torch.float32)
        k = torch.randn(B, H, K, device=device, dtype=torch.float32)
        v = torch.randn(B, H, V, device=device, dtype=torch.float32)
        g = -torch.rand(B, H, device=device, dtype=torch.float32) * 2.0
        beta = torch.sigmoid(torch.randn(B, H, device=device, dtype=torch.float32))
        s0 = torch.randn(B, H, K, V, device=device, dtype=torch.float32) * 0.1

        # Correctness vs PyTorch eager (both out AND updated recurrent state!)
        s_ref = s0.clone()
        out_ref = pytorch_gdn_decode(q, k, v, g, beta, s_ref, scale_q, eps)

        s_ptx = s0.clone()
        out_ptx = torch.full((B, H, V), float("nan"), device=device, dtype=torch.float32)
        kern.launch(
            (B * H * 4, 1, 1),
            (128, 1, 1),
            [out_ptx, s_ptx, q, k, v, g, beta, ("f32", scale_q), ("f32", eps)],
        )
        torch.cuda.synchronize()

        err_out = check_numerics(out_ptx, out_ref)
        err_state = check_numerics(s_ptx, s_ref)

        # Compile PyTorch strong baseline (Inductor Triton max-autotune)
        compiled_fn = torch.compile(pytorch_gdn_decode, mode="max-autotune")
        s_chk = s0.clone()
        _ = compiled_fn(q, k, v, g, beta, s_chk, scale_q, eps)
        torch.cuda.synchronize()

        # Re-use clean state buffers for timing (note: state decays cleanly without NaN overflow)
        s_e = s0.clone()
        s_c = s0.clone()
        s_p = s0.clone()

        def run_eager():
            return pytorch_gdn_decode(q, k, v, g, beta, s_e, scale_q, eps)

        def run_compiled():
            return compiled_fn(q, k, v, g, beta, s_c, scale_q, eps)

        def run_ptx():
            kern.launch(
                (B * H * 4, 1, 1),
                (128, 1, 1),
                [out_ptx, s_p, q, k, v, g, beta, ("f32", scale_q), ("f32", eps)],
            )

        # Cold-L2 honest GDDR6 benchmarks + interleaved ABAB vs torch.compile!
        b_eager = bench_cuda_fn(run_eager, flusher=flusher, warmup=10, iters=40)
        b_comp = bench_cuda_fn(run_compiled, flusher=flusher, warmup=10, iters=40)
        b_ptx = bench_cuda_fn(run_ptx, flusher=flusher, warmup=10, iters=40)
        abab = bench_abab_pair(run_compiled, run_ptx, flusher=flusher, groups=30, iters_per_group=3)

        # Compulsory bytes: S read + S write + q,k,v,out,g,beta
        comp_bytes = B * H * (2 * K * V + 4 * K + 2) * 4
        ptx_bw = (comp_bytes / (abab["cand_median_ms"] * 1e-3)) / 1e9
        sol_pct = 100.0 * ptx_bw / bw_ceiling

        results.append({
            "workload": f"Qwen3.5-0.8B GDN decode (B={B}, H={H}, K=128, V=128)",
            "regs_per_thread": kern.regs,
            "local_bytes": kern.local_bytes,
            "err_out": err_out,
            "err_state": err_state,
            "eager_ms": b_eager["median_ms"],
            "torch_compile_ms": b_comp["median_ms"],
            "raw_ptx_ms": abab["cand_median_ms"],
            "speedup_vs_eager": round(b_eager["median_ms"] / abab["cand_median_ms"], 2),
            "speedup_vs_torch_compile": abab["median_speedup"],
            "ci95_vs_compile": [abab["ci95_low"], abab["ci95_high"]],
            "implied_bw_gb_s": round(ptx_bw, 2),
            "sol_pct": round(sol_pct, 1),
            "physics_ok": sol_pct <= 105.0,
        })

    print(json.dumps({
        "benchmark": "qwen35_gdn_decode",
        "device": dev_idx,
        "dram_ceiling_gb_s": bw_ceiling,
        "ptxas_log": build_info["ptxas_log"],
        "cubin_path": build_info["cubin_path"],
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
