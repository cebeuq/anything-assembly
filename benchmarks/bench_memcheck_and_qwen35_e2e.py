"""Benchmark 6: Full 18-Layer Qwen3.5-0.8B Gated DeltaNet Decode Stack + V2 compute-sanitizer Verification.

1. Benchmarks all 18 Qwen3.5-0.8B Gated DeltaNet recurrent layers end-to-end per token decode:
   PyTorch Eager vs torch.compile(max-autotune) vs Raw SM86 PTX vs Raw SM86 PTX + CUDA Graph!
2. Runs `compute-sanitizer --tool memcheck` across ALL 6 production raw SM86 PTX kernels
   (Qwen3.5 GDN, DINOv3 RoPE2D, DINOv3 LS+Res+LN, Diffusion VAE GN+SiLU, DiT AdaLN, ConvNeXt DW7x7)
   to certify 0 out-of-bounds / 0 misaligned accesses!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (
    AasmBridge,
    L2Flusher,
    bench_abab_pair,
    bench_cuda_fn,
    check_numerics,
    compile_ptx_to_cubin,
    probe_gpu_ceiling,
    verify_memcheck_script,
)
from bench_qwen35_gdn import FULL_GDN_PTX, pytorch_gdn_decode


def main() -> None:
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    torch.cuda.set_device(dev_idx)
    device = torch.device(f"cuda:{dev_idx}")

    hw = probe_gpu_ceiling(dev_idx)
    bw_ceiling = hw["measured"]["dram_bw_gb_s"]
    cubin_path, _ = compile_ptx_to_cubin(FULL_GDN_PTX, "qwen35_gdn_18layer")
    bridge = AasmBridge()
    kern = bridge.load(cubin_path, "qwen35_gdn_decode_f32")

    # 18 Gated DeltaNet layers of Qwen3.5-0.8B (H=16, K=128, V=128) at B=1 and B=4!
    e2e_results = []
    for B in [1, 4]:
        L, H, K, V = 18, 16, 128, 128
        scale_q = 1.0 / math.sqrt(K)
        eps = 1e-6
        torch.manual_seed(9000 + B)
        qs = [torch.randn(B, H, K, device=device) for _ in range(L)]
        ks = [torch.randn(B, H, K, device=device) for _ in range(L)]
        vs = [torch.randn(B, H, V, device=device) for _ in range(L)]
        gs = [-torch.rand(B, H, device=device) * 2.0 for _ in range(L)]
        betas = [torch.sigmoid(torch.randn(B, H, device=device)) for _ in range(L)]
        states_init = [torch.randn(B, H, K, V, device=device) * 0.1 for _ in range(L)]

        # Reference 18-layer decode
        s_ref = [s.clone() for s in states_init]
        outs_ref = [pytorch_gdn_decode(qs[i], ks[i], vs[i], gs[i], betas[i], s_ref[i], scale_q, eps) for i in range(L)]

        # Raw PTX 18-layer decode
        s_ptx = [s.clone() for s in states_init]
        outs_ptx = [torch.empty(B, H, V, device=device) for _ in range(L)]
        for i in range(L):
            kern.launch((B * H * 4, 1, 1), (128, 1, 1), [outs_ptx[i], s_ptx[i], qs[i], ks[i], vs[i], gs[i], betas[i], ("f32", scale_q), ("f32", eps)])
        torch.cuda.synchronize()
        err_out = check_numerics(torch.stack(outs_ptx), torch.stack(outs_ref))
        err_st = check_numerics(torch.stack(s_ptx), torch.stack(s_ref))

        # Capture Raw PTX 18-layer decode into a single CUDA Graph!
        s_g = [s.clone() for s in states_init]
        outs_g = [torch.empty(B, H, V, device=device) for _ in range(L)]
        # Warmup on side stream before capture
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(L):
                kern.launch((B * H * 4, 1, 1), (128, 1, 1), [outs_g[i], s_g[i], qs[i], ks[i], vs[i], gs[i], betas[i], ("f32", scale_q), ("f32", eps)])

        comp_step = torch.compile(pytorch_gdn_decode, mode="max-autotune")
        s_tmp = states_init[0].clone()
        _ = comp_step(qs[0], ks[0], vs[0], gs[0], betas[0], s_tmp, scale_q, eps)
        torch.cuda.synchronize()

        s_e = [s.clone() for s in states_init]
        s_c = [s.clone() for s in states_init]
        s_p = [s.clone() for s in states_init]

        def run_18_eager():
            for i in range(L):
                pytorch_gdn_decode(qs[i], ks[i], vs[i], gs[i], betas[i], s_e[i], scale_q, eps)

        def run_18_compile():
            for i in range(L):
                comp_step(qs[i], ks[i], vs[i], gs[i], betas[i], s_c[i], scale_q, eps)

        def run_18_ptx():
            for i in range(L):
                kern.launch((B * H * 4, 1, 1), (128, 1, 1), [outs_ptx[i], s_p[i], qs[i], ks[i], vs[i], gs[i], betas[i], ("f32", scale_q), ("f32", eps)])

        def run_18_ptx_graph():
            g.replay()

        b_e = bench_cuda_fn(run_18_eager, warmup=5, iters=30)
        b_c = bench_cuda_fn(run_18_compile, warmup=5, iters=30)
        b_p = bench_cuda_fn(run_18_ptx, warmup=5, iters=30)
        ab_graph = bench_abab_pair(run_18_compile, run_18_ptx_graph, groups=25, iters_per_group=3)

        comp_bytes = L * B * H * (2 * K * V + 4 * K + 2) * 4
        graph_bw = (comp_bytes / (ab_graph["cand_median_ms"] * 1e-3)) / 1e9
        e2e_results.append({
            "workload": f"Qwen3.5-0.8B ALL 18 GDN Layers Decode (B={B})",
            "err_out": err_out,
            "err_state": err_st,
            "eager_ms": b_e["median_ms"],
            "torch_compile_ms": b_c["median_ms"],
            "raw_ptx_ms": b_p["median_ms"],
            "raw_ptx_cudagraph_ms": ab_graph["cand_median_ms"],
            "speedup_vs_eager": round(b_e["median_ms"] / ab_graph["cand_median_ms"], 2),
            "speedup_vs_torch_compile": ab_graph["median_speedup"],
            "ci95_vs_compile": [ab_graph["ci95_low"], ab_graph["ci95_high"]],
            "implied_bw_gb_s": round(graph_bw, 2),
            "sol_pct": round(100.0 * graph_bw / bw_ceiling, 1),
        })

    # V2 compute-sanitizer --tool memcheck certification on ALL 6 raw SM86 PTX kernels!
    memcheck_script = """
import sys, math, torch
sys.path.insert(0, '/opt/aasm/benchmarks')
from harness import AasmBridge, compile_ptx_to_cubin
from bench_qwen35_gdn import FULL_GDN_PTX
from bench_dinov3 import DINOV3_QKV_ROPE2D_PTX, DINOV3_LS_RES_LN_PTX
from bench_vae_gn_silu import VAE_GN_SILU_PTX
from bench_dit_adaln import DIT_ADALN_1024_PTX
from bench_convnext import FULL_COALESCED_PTX

dev = torch.device('cuda:0')
torch.cuda.init()
_ = torch.empty(1, device=dev)
br = AasmBridge()

# 1. Qwen3.5 GDN
c, _ = compile_ptx_to_cubin(FULL_GDN_PTX, 'mc_gdn')
k = br.load(c, 'qwen35_gdn_decode_f32')
o = torch.empty(1, 16, 128, device=dev); s = torch.randn(1, 16, 128, 128, device=dev)
q = torch.randn(1, 16, 128, device=dev); kk = torch.randn(1, 16, 128, device=dev); v = torch.randn(1, 16, 128, device=dev)
g = torch.randn(1, 16, device=dev); b = torch.rand(1, 16, device=dev)
k.launch((64, 1, 1), (128, 1, 1), [o, s, q, kk, v, g, b, ('f32', 1.0/math.sqrt(128)), ('f32', 1e-6)])

# 2. DINOv3 RoPE2D
c, _ = compile_ptx_to_cubin(DINOV3_QKV_ROPE2D_PTX, 'mc_rope')
k = br.load(c, 'dinov3_qkv_rope2d_f32')
N = 37; qkv = torch.randn(2, N, 3*768, device=dev); sin = torch.randn(32, 64, device=dev); cos = torch.randn(32, 64, device=dev)
qo = torch.empty(2, 12, N, 64, device=dev); ko = torch.empty_like(qo); vo = torch.empty_like(qo)
k.launch((2*N, 12, 1), (32, 1, 1), [qo, ko, vo, qkv, sin, cos, ('u32', N), ('u32', 12), ('u32', 5)])

# 3. DINOv3 LS+Res+LN
c, _ = compile_ptx_to_cubin(DINOV3_LS_RES_LN_PTX, 'mc_lsln')
k = br.load(c, 'dinov3_ls_res_ln_768_f32')
x = torch.randn(17, 768, device=dev); b_t = torch.randn(17, 768, device=dev)
g1 = torch.randn(768, device=dev); w1 = torch.randn(768, device=dev); b1 = torch.randn(768, device=dev)
yo = torch.empty_like(x); xo = torch.empty_like(x)
k.launch((17, 1, 1), (192, 1, 1), [yo, xo, x, b_t, g1, w1, b1, ('f32', 1e-6)])

# 4. Diffusion VAE GroupNorm+SiLU
c, _ = compile_ptx_to_cubin(VAE_GN_SILU_PTX, 'mc_vae')
k = br.load(c, 'vae_groupnorm_silu_f32')
xv = torch.randn(1, 64, 16, 16, device=dev); ov = torch.empty_like(xv); wv = torch.ones(64, device=dev); bv = torch.zeros(64, device=dev)
k.launch((16, 1, 1), (256, 1, 1), [ov, xv, wv, bv, ('u32', 64), ('u32', 16), ('u32', 256), ('f32', 1e-6)])

# 5. DiT AdaLN-Zero
c, _ = compile_ptx_to_cubin(DIT_ADALN_1024_PTX, 'mc_dit')
k = br.load(c, 'dit_adaln_1024_f32')
xd = torch.randn(2, 17, 1024, device=dev); od = torch.empty_like(xd); sc = torch.randn(2, 1024, device=dev); sh = torch.randn(2, 1024, device=dev)
k.launch((34, 1, 1), (256, 1, 1), [od, xd, sc, sh, ('u32', 17), ('f32', 1e-6)])

# 6. ConvNeXt Coalesced NHWC DW7x7 (non-multiple-of-4 H=15, W=17 edge test!)
c, _ = compile_ptx_to_cubin(FULL_COALESCED_PTX, 'mc_cn')
k = br.load(c, 'convnext_dw7x7_nhwc_coalesced_f32')
xc = torch.randn(2, 15, 17, 96, device=dev); oc = torch.empty_like(xc); wc = torch.randn(49, 96, device=dev); bc = torch.randn(96, device=dev)
k.launch(((17+3)//4, (15+3)//4, 2*3), (32, 4, 1), [oc, xc, wc, bc, ('u32', 2), ('u32', 15), ('u32', 17), ('u32', 96)])

torch.cuda.synchronize()
print('ALL_6_KERNELS_LAUNCHED_CLEANLY')
"""
    mc = verify_memcheck_script(memcheck_script, gpu_idx=dev_idx)

    print(json.dumps({
        "benchmark": "qwen35_18layer_e2e_and_v2_memcheck",
        "device": dev_idx,
        "dram_ceiling_gb_s": bw_ceiling,
        "qwen35_18layer_decode": e2e_results,
        "v2_memcheck_all_6_kernels": mc,
    }, indent=2))


if __name__ == "__main__":
    main()
