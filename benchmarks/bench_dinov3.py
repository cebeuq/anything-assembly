"""Benchmark 2: DINOv3 / DINOv2 Vision Transformer (Raw PTX Drop-In vs PyTorch Eager & torch.compile).

Two fused raw SM86 PTX kernels targeting DINOv3 (vit_base_patch16_dinov3, D=768, H=12, Dh=64, 5 prefix tokens):
  1. dinov3_qkv_rope2d_f32: Fuses QKV unpack [B, N, 3*D] -> (Q_rot, K_rot, V [B, H, N, Dh])
     with 2D Axial RoPE on patch tokens while preserving exact identity rotation on CLS + register tokens.
     Replaces ~10 reshape/permute/slice/rotate_half/cat/contiguous PyTorch ops with ONE single DRAM pass!
  2. dinov3_ls_res_ln_f32: Fuses LayerScale + Residual Add + LayerNorm:
     x_out = x + gamma * branch; y_norm = LayerNorm(x_out, w, b)
     Holds entire D=768 token vector in registers (192 threads x 4 floats via v4.f32!) for 1-pass execution!

Evaluates BOTH individual fused kernels AND end-to-end 12-layer DINOv3 ViT-B/16 forward pass!
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import torch
import torch.nn as nn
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

# Kernel 2A: Fused QKV unpack + 2D Axial RoPE (skipping n_prefix = 5 CLS+register tokens)
# Grid: (B * N, H, 1), Block: (32, 1, 1) -> each thread handles pair (d, d+32) for Dh=64!
# Coalesced 32-thread loads from qkv[b, n, 0/1/2, h, d] and coalesced stores to Q/K/V[b, h, n, d]!
DINOV3_QKV_ROPE2D_PTX = """.version 8.0
.target sm_86
.address_size 64

.visible .entry dinov3_qkv_rope2d_f32(
    .param .u64 q_out_ptr,   // [B, H, N, 64]
    .param .u64 k_out_ptr,   // [B, H, N, 64]
    .param .u64 v_out_ptr,   // [B, H, N, 64]
    .param .u64 qkv_ptr,     // [B, N, 3, H, 64] (i.e. [B, N, 3*D])
    .param .u64 sin_ptr,     // [N_patch, 64]
    .param .u64 cos_ptr,     // [N_patch, 64]
    .param .u32 N,
    .param .u32 H,
    .param .u32 n_prefix
) {
    .reg .pred %p0;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [q_out_ptr];
    ld.param.u64 %rd1, [k_out_ptr];
    ld.param.u64 %rd2, [v_out_ptr];
    ld.param.u64 %rd3, [qkv_ptr];
    ld.param.u64 %rd4, [sin_ptr];
    ld.param.u64 %rd5, [cos_ptr];
    ld.param.u32 %r0, [N];
    ld.param.u32 %r1, [H];
    ld.param.u32 %r2, [n_prefix];

    mov.u32 %r3, %ctaid.x;        // bn = b * N + n
    mov.u32 %r4, %ctaid.y;        // h in 0..H-1
    mov.u32 %r5, %tid.x;          // d in 0..31 (pair is d and d+32)

    div.u32 %r6, %r3, %r0;        // b = bn / N
    rem.u32 %r7, %r3, %r0;        // n = bn % N

    // D = H * 64
    shl.b32 %r8, %r1, 6;          // D = H * 64
    mul.lo.u32 %r9, %r3, %r8;
    mul.lo.u32 %r9, %r9, 3;       // bn * 3 * D
    shl.b32 %r10, %r4, 6;         // h * 64
    add.u32 %r11, %r9, %r10;
    add.u32 %r11, %r11, %r5;      // q index in qkv

    // Load Q(d, d+32), K(d, d+32), V(d, d+32)
    mul.wide.u32 %rd6, %r11, 4;
    mul.wide.u32 %rd7, %r8, 4;    // D * 4 bytes stride between Q, K, V
    add.u64 %rd8, %rd3, %rd6;     // &qkv[bn, 0, h, d]
    add.u64 %rd9, %rd8, %rd7;     // &qkv[bn, 1, h, d]
    add.u64 %rd10, %rd9, %rd7;    // &qkv[bn, 2, h, d]

    ld.global.cs.f32 %f0, [%rd8];
    ld.global.cs.f32 %f1, [%rd8 + 128];
    ld.global.cs.f32 %f2, [%rd9];
    ld.global.cs.f32 %f3, [%rd9 + 128];
    ld.global.cs.f32 %f4, [%rd10];
    ld.global.cs.f32 %f5, [%rd10 + 128];

    // Apply 2D axial RoPE only for patch tokens (n >= n_prefix)
    setp.ge.u32 %p0, %r7, %r2;
    @!%p0 bra STORE_OUT;

    sub.u32 %r12, %r7, %r2;       // patch_idx = n - n_prefix
    shl.b32 %r13, %r12, 6;        // patch_idx * 64
    add.u32 %r13, %r13, %r5;
    mul.wide.u32 %rd11, %r13, 4;
    add.u64 %rd12, %rd4, %rd11;   // &sin[patch_idx, d]
    add.u64 %rd13, %rd5, %rd11;   // &cos[patch_idx, d]

    ld.global.ca.f32 %f6, [%rd12];        // sin0 = sin[d]
    ld.global.ca.f32 %f7, [%rd12 + 128];  // sin1 = sin[d+32]
    ld.global.ca.f32 %f8, [%rd13];        // cos0 = cos[d]
    ld.global.ca.f32 %f9, [%rd13 + 128];  // cos1 = cos[d+32]

    // Half-split RoPE: out0 = x0*cos0 - x1*sin0; out1 = x1*cos1 + x0*sin1
    neg.f32 %f14, %f1;
    mul.f32 %f10, %f0, %f8; fma.rn.f32 %f10, %f14, %f6, %f10;  // q0_rot
    mul.f32 %f11, %f1, %f9; fma.rn.f32 %f11, %f0,  %f7, %f11;  // q1_rot
    mov.f32 %f0, %f10; mov.f32 %f1, %f11;

    neg.f32 %f15, %f3;
    mul.f32 %f12, %f2, %f8; fma.rn.f32 %f12, %f15, %f6, %f12;  // k0_rot
    mul.f32 %f13, %f3, %f9; fma.rn.f32 %f13, %f2,  %f7, %f13;  // k1_rot
    mov.f32 %f2, %f12; mov.f32 %f3, %f13;

STORE_OUT:
    // Output index: ((b * H + h) * N + n) * 64 + d
    mad.lo.u32 %r14, %r6, %r1, %r4;   // b*H + h
    mad.lo.u32 %r14, %r14, %r0, %r7;  // (b*H + h)*N + n
    shl.b32 %r14, %r14, 6;
    add.u32 %r14, %r14, %r5;
    mul.wide.u32 %rd14, %r14, 4;

    add.u64 %rd8,  %rd0, %rd14;
    add.u64 %rd9,  %rd1, %rd14;
    add.u64 %rd10, %rd2, %rd14;

    st.global.cs.f32 [%rd8],       %f0;
    st.global.cs.f32 [%rd8 + 128], %f1;
    st.global.cs.f32 [%rd9],       %f2;
    st.global.cs.f32 [%rd9 + 128], %f3;
    st.global.cs.f32 [%rd10],      %f4;
    st.global.cs.f32 [%rd10 + 128], %f5;
    ret;
}
"""

# Kernel 2B: Fused LayerScale + Residual Add + LayerNorm for D=768 (192 threads x v4.f32 = 768!)
# Holds the ENTIRE token hidden state in 4 registers per thread -> 1 DRAM pass instead of 3!
DINOV3_LS_RES_LN_PTX = """.version 8.0
.target sm_86
.address_size 64

.visible .entry dinov3_ls_res_ln_768_f32(
    .param .u64 norm_out_ptr,   // [M, 768] LayerNorm(x + gamma*branch)
    .param .u64 res_out_ptr,    // [M, 768] updated residual x + gamma*branch
    .param .u64 x_ptr,          // [M, 768]
    .param .u64 branch_ptr,     // [M, 768]
    .param .u64 ls_gamma_ptr,   // [768] LayerScale gamma
    .param .u64 ln_w_ptr,       // [768] LayerNorm weight
    .param .u64 ln_b_ptr,       // [768] LayerNorm bias
    .param .f32 eps
) {
    .shared .align 16 .f32 smem_sum[6];  // 6 warps (192 threads)
    .shared .align 16 .f32 smem_sq[6];

    .reg .pred %p0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<16>;
    .reg .f32 %x<4>, %br<4>, %g<4>, %w<4>, %b<4>, %t<8>;

    ld.param.u64 %rd0, [norm_out_ptr];
    ld.param.u64 %rd1, [res_out_ptr];
    ld.param.u64 %rd2, [x_ptr];
    ld.param.u64 %rd3, [branch_ptr];
    ld.param.u64 %rd4, [ls_gamma_ptr];
    ld.param.u64 %rd5, [ln_w_ptr];
    ld.param.u64 %rd6, [ln_b_ptr];
    ld.param.f32 %t7, [eps];

    mov.u32 %r0, %ctaid.x;        // row m
    mov.u32 %r1, %tid.x;          // 0..191
    shr.u32 %r2, %r1, 5;          // warp_id 0..5
    and.b32 %r3, %r1, 31;         // lane_id 0..31

    // Row offset = m * 768 + tid * 4 floats -> * 4 bytes
    mul.lo.u32 %r4, %r0, 768;
    shl.b32 %r5, %r1, 2;          // tid * 4
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd7, %r6, 4;
    mul.wide.u32 %rd8, %r5, 4;

    add.u64 %rd9,  %rd2, %rd7;    // &x[m, tid*4]
    add.u64 %rd10, %rd3, %rd7;    // &branch[m, tid*4]
    add.u64 %rd11, %rd4, %rd8;    // &ls_gamma[tid*4]

    ld.global.cs.v4.f32 {%x0, %x1, %x2, %x3}, [%rd9];
    ld.global.cs.v4.f32 {%br0, %br1, %br2, %br3}, [%rd10];
    ld.global.ca.v4.f32 {%g0, %g1, %g2, %g3}, [%rd11];

    // x_new = x + gamma * branch
    fma.rn.f32 %x0, %br0, %g0, %x0;
    fma.rn.f32 %x1, %br1, %g1, %x1;
    fma.rn.f32 %x2, %br2, %g2, %x2;
    fma.rn.f32 %x3, %br3, %g3, %x3;

    // Store updated residual once
    add.u64 %rd12, %rd1, %rd7;
    st.global.cs.v4.f32 [%rd12], {%x0, %x1, %x2, %x3};

    // Accumulate sum and sum_sq across 4 elements in registers
    add.f32 %t0, %x0, %x1; add.f32 %t1, %x2, %x3; add.f32 %t0, %t0, %t1;
    mul.f32 %t2, %x0, %x0; fma.rn.f32 %t2, %x1, %x1, %t2;
    fma.rn.f32 %t2, %x2, %x2, %t2; fma.rn.f32 %t2, %x3, %x3, %t2;

    // Warp reduction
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

    setp.eq.u32 %p0, %r3, 0;
    @%p0 shl.b32 %r7, %r2, 2;
    @%p0 mov.u32 %r8, smem_sum; @%p0 add.u32 %r8, %r8, %r7; @%p0 st.shared.f32 [%r8], %t0;
    @%p0 mov.u32 %r9, smem_sq;  @%p0 add.u32 %r9, %r9, %r7; @%p0 st.shared.f32 [%r9], %t2;
    bar.sync 0;

    // Sum all 6 warps
    mov.u32 %r8, smem_sum;
    ld.shared.f32 %t0, [%r8+0];  ld.shared.f32 %t1, [%r8+4];  add.f32 %t0, %t0, %t1;
    ld.shared.f32 %t1, [%r8+8];  add.f32 %t0, %t0, %t1;
    ld.shared.f32 %t1, [%r8+12]; add.f32 %t0, %t0, %t1;
    ld.shared.f32 %t1, [%r8+16]; add.f32 %t0, %t0, %t1;
    ld.shared.f32 %t1, [%r8+20]; add.f32 %t0, %t0, %t1;

    mov.u32 %r9, smem_sq;
    ld.shared.f32 %t2, [%r9+0];  ld.shared.f32 %t1, [%r9+4];  add.f32 %t2, %t2, %t1;
    ld.shared.f32 %t1, [%r9+8];  add.f32 %t2, %t2, %t1;
    ld.shared.f32 %t1, [%r9+12]; add.f32 %t2, %t2, %t1;
    ld.shared.f32 %t1, [%r9+16]; add.f32 %t2, %t2, %t1;
    ld.shared.f32 %t1, [%r9+20]; add.f32 %t2, %t2, %t1;

    // inv_D = 1/768 = 0.0013020833333333333 (exact IEEE-754 f32: 0x3AAAAAAB)
    mov.f32 %t5, 0f3AAAAAAB;
    mul.f32 %t0, %t0, %t5;         // mean
    mul.f32 %t2, %t2, %t5;         // E[x^2]
    mul.f32 %t6, %t0, %t0;
    sub.f32 %t2, %t2, %t6;         // var = E[x^2] - mean^2
    max.f32 %t2, %t2, 0f00000000;
    add.f32 %t2, %t2, %t7;         // + eps
    rsqrt.approx.f32 %t2, %t2;     // inv_std

    // Load LayerNorm weight/bias and emit normalized output directly from registers!
    add.u64 %rd13, %rd5, %rd8;
    add.u64 %rd14, %rd6, %rd8;
    ld.global.ca.v4.f32 {%w0, %w1, %w2, %w3}, [%rd13];
    ld.global.ca.v4.f32 {%b0, %b1, %b2, %b3}, [%rd14];

    sub.f32 %x0, %x0, %t0; mul.f32 %x0, %x0, %t2; fma.rn.f32 %x0, %x0, %w0, %b0;
    sub.f32 %x1, %x1, %t0; mul.f32 %x1, %x1, %t2; fma.rn.f32 %x1, %x1, %w1, %b1;
    sub.f32 %x2, %x2, %t0; mul.f32 %x2, %x2, %t2; fma.rn.f32 %x2, %x2, %w2, %b2;
    sub.f32 %x3, %x3, %t0; mul.f32 %x3, %x3, %t2; fma.rn.f32 %x3, %x3, %w3, %b3;

    add.u64 %rd15, %rd0, %rd7;
    st.global.cs.v4.f32 [%rd15], {%x0, %x1, %x2, %x3};
    ret;
}
"""


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def pytorch_qkv_rope2d(qkv: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor, H: int, n_prefix: int = 5):
    B, N, _ = qkv.shape
    Dh = 64
    q, k, v = qkv.reshape(B, N, 3, H, Dh).permute(2, 0, 3, 1, 4).unbind(0)
    q_pre, q_pat = q[:, :, :n_prefix, :], q[:, :, n_prefix:, :]
    k_pre, k_pat = k[:, :, :n_prefix, :], k[:, :, n_prefix:, :]
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    q_pat = q_pat * cos_b + rotate_half(q_pat) * sin_b
    k_pat = k_pat * cos_b + rotate_half(k_pat) * sin_b
    return torch.cat((q_pre, q_pat), dim=2), torch.cat((k_pre, k_pat), dim=2), v.contiguous()


def pytorch_ls_res_ln(x, branch, ls_gamma, ln_w, ln_b, eps: float = 1e-6):
    x_new = x + ls_gamma * branch
    y = F.layer_norm(x_new, (768,), ln_w, ln_b, eps)
    return y, x_new


class DinoV3BlockRef(nn.Module):
    """Exact DINOv3 ViT-B/16 block (D=768, H=12, Dh=64, 2D RoPE + 5 prefix tokens + LayerScale)."""
    def __init__(self, dim: int = 768, heads: int = 12, n_prefix: int = 5):
        super().__init__()
        self.heads = heads
        self.n_prefix = n_prefix
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.ls1 = nn.Parameter(torch.full((dim,), 1e-2))
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)
        self.ls2 = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = pytorch_qkv_rope2d(self.qkv(h), sin, cos, self.heads, self.n_prefix)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        y2, x = pytorch_ls_res_ln(x, self.proj(attn), self.ls1, self.norm2.weight, self.norm2.bias, 1e-6)
        mlp = self.fc2(F.gelu(self.fc1(y2)))
        return x + self.ls2 * mlp


class DinoV3Model(nn.Module):
    def __init__(self, depth: int = 12):
        super().__init__()
        self.blocks = nn.ModuleList([DinoV3BlockRef() for _ in range(depth)])

    def forward(self, x, sin, cos):
        for blk in self.blocks:
            x = blk(x, sin, cos)
        return x


class DinoV3ModelPtx(nn.Module):
    """Same exact weights, swapping QKV+2D-RoPE and LayerScale+Res+LN with our raw SM86 PTX kernels."""
    def __init__(self, ref_model: DinoV3Model, k_rope, k_lsln):
        super().__init__()
        self.blocks = ref_model.blocks
        self.k_rope = k_rope
        self.k_lsln = k_lsln

    def forward(self, x, sin, cos):
        B, N, D = x.shape
        H = 12
        q_buf = torch.empty((B, H, N, 64), device=x.device, dtype=x.dtype)
        k_buf = torch.empty((B, H, N, 64), device=x.device, dtype=x.dtype)
        v_buf = torch.empty((B, H, N, 64), device=x.device, dtype=x.dtype)
        y2_buf = torch.empty_like(x)
        x_buf = torch.empty_like(x)

        for blk in self.blocks:
            h = blk.norm1(x)
            qkv = blk.qkv(h)
            self.k_rope.launch(
                (B * N, H, 1), (32, 1, 1),
                [q_buf, k_buf, v_buf, qkv, sin, cos, ("u32", N), ("u32", H), ("u32", blk.n_prefix)],
            )
            attn = F.scaled_dot_product_attention(q_buf, k_buf, v_buf).transpose(1, 2).reshape(B, N, D)
            branch = blk.proj(attn)
            self.k_lsln.launch(
                (B * N, 1, 1), (192, 1, 1),
                [y2_buf, x_buf, x, branch, blk.ls1, blk.norm2.weight, blk.norm2.bias, ("f32", 1e-6)],
            )
            mlp = blk.fc2(F.gelu(blk.fc1(y2_buf)))
            x = x_buf + blk.ls2 * mlp
        return x


def main() -> None:
    dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    torch.cuda.set_device(dev_idx)
    device = torch.device(f"cuda:{dev_idx}")

    hw = probe_gpu_ceiling(dev_idx)
    bw_ceiling = hw["measured"]["dram_bw_gb_s"]
    c_rope, info_rope = compile_ptx_to_cubin(DINOV3_QKV_ROPE2D_PTX, "dinov3_qkv_rope2d")
    c_lsln, info_lsln = compile_ptx_to_cubin(DINOV3_LS_RES_LN_PTX, "dinov3_ls_res_ln")
    bridge = AasmBridge()
    k_rope = bridge.load(c_rope, "dinov3_qkv_rope2d_f32")
    k_lsln = bridge.load(c_lsln, "dinov3_ls_res_ln_768_f32")
    flusher = L2Flusher(device, mb=24)

    # DINOv3 ViT-B/16 at 512x512 -> 32x32=1024 patches + 5 prefix (CLS + 4 registers) = 1029 tokens!
    B, N_patch, n_prefix, H, D = 8, 1024, 5, 12, 768
    N = N_patch + n_prefix
    torch.manual_seed(2026)
    qkv = torch.randn(B, N, 3 * D, device=device, dtype=torch.float32)
    angles = torch.randn(N_patch, 64, device=device, dtype=torch.float32)
    sin, cos = torch.sin(angles), torch.cos(angles)

    # 1. Op Benchmark: Fused QKV Unpack + 2D Axial RoPE
    q_ref, k_ref, v_ref = pytorch_qkv_rope2d(qkv, sin, cos, H, n_prefix)
    q_p = torch.full_like(q_ref, float("nan"))
    k_p = torch.full_like(k_ref, float("nan"))
    v_p = torch.full_like(v_ref, float("nan"))
    k_rope.launch((B * N, H, 1), (32, 1, 1), [q_p, k_p, v_p, qkv, sin, cos, ("u32", N), ("u32", H), ("u32", n_prefix)])
    torch.cuda.synchronize()
    err_q = check_numerics(q_p, q_ref)
    err_k = check_numerics(k_p, k_ref)

    comp_rope = torch.compile(pytorch_qkv_rope2d, mode="max-autotune")
    _ = comp_rope(qkv, sin, cos, H, n_prefix)
    torch.cuda.synchronize()

    b_rope_e = bench_cuda_fn(lambda: pytorch_qkv_rope2d(qkv, sin, cos, H, n_prefix), flusher=flusher, warmup=10, iters=40)
    b_rope_c = bench_cuda_fn(lambda: comp_rope(qkv, sin, cos, H, n_prefix), flusher=flusher, warmup=10, iters=40)
    ab_rope = bench_abab_pair(
        lambda: comp_rope(qkv, sin, cos, H, n_prefix),
        lambda: k_rope.launch((B * N, H, 1), (32, 1, 1), [q_p, k_p, v_p, qkv, sin, cos, ("u32", N), ("u32", H), ("u32", n_prefix)]),
        flusher=flusher, groups=30, iters_per_group=3,
    )
    rope_bytes = (qkv.numel() * 2 + 2 * N_patch * 64) * 4
    rope_bw = (rope_bytes / (ab_rope["cand_median_ms"] * 1e-3)) / 1e9

    # 2. Op Benchmark: Fused LayerScale + Residual + LayerNorm
    x = torch.randn(B, N, D, device=device, dtype=torch.float32)
    br = torch.randn(B, N, D, device=device, dtype=torch.float32)
    lsg = torch.randn(D, device=device, dtype=torch.float32) * 0.01
    lnw = torch.ones(D, device=device, dtype=torch.float32)
    lnb = torch.zeros(D, device=device, dtype=torch.float32)
    y_ref, xr_ref = pytorch_ls_res_ln(x, br, lsg, lnw, lnb)
    y_p = torch.full_like(y_ref, float("nan"))
    xr_p = torch.full_like(xr_ref, float("nan"))
    k_lsln.launch((B * N, 1, 1), (192, 1, 1), [y_p, xr_p, x, br, lsg, lnw, lnb, ("f32", 1e-6)])
    torch.cuda.synchronize()
    err_ln = check_numerics(y_p, y_ref)

    comp_lsln = torch.compile(pytorch_ls_res_ln, mode="max-autotune")
    _ = comp_lsln(x, br, lsg, lnw, lnb)
    torch.cuda.synchronize()
    b_ln_e = bench_cuda_fn(lambda: pytorch_ls_res_ln(x, br, lsg, lnw, lnb), flusher=flusher, warmup=10, iters=40)
    b_ln_c = bench_cuda_fn(lambda: comp_lsln(x, br, lsg, lnw, lnb), flusher=flusher, warmup=10, iters=40)
    ab_ln = bench_abab_pair(
        lambda: comp_lsln(x, br, lsg, lnw, lnb),
        lambda: k_lsln.launch((B * N, 1, 1), (192, 1, 1), [y_p, xr_p, x, br, lsg, lnw, lnb, ("f32", 1e-6)]),
        flusher=flusher, groups=30, iters_per_group=3,
    )
    ln_bytes = (4 * x.numel() + 3 * D) * 4
    ln_bw = (ln_bytes / (ab_ln["cand_median_ms"] * 1e-3)) / 1e9

    # 3. End-to-End 12-Layer DINOv3 ViT-B/16 Forward Pass (B=4, 512x512 -> 1029 tokens)
    B_e2e = 4
    x_e2e = torch.randn(B_e2e, N, D, device=device, dtype=torch.float32)
    ref_model = DinoV3Model(depth=12).to(device).eval()
    ptx_model = DinoV3ModelPtx(ref_model, k_rope, k_lsln).to(device).eval()
    with torch.inference_mode():
        e2e_ref = ref_model(x_e2e, sin, cos)
        e2e_ptx = ptx_model(x_e2e, sin, cos)
        err_e2e = check_numerics(e2e_ptx, e2e_ref)

        comp_e2e = torch.compile(ref_model, mode="default")
        _ = comp_e2e(x_e2e, sin, cos)
        torch.cuda.synchronize()
        ab_e2e = bench_abab_pair(
            lambda: ref_model(x_e2e, sin, cos),
            lambda: ptx_model(x_e2e, sin, cos),
            groups=15, iters_per_group=2,
        )
        ab_e2e_comp = bench_abab_pair(
            lambda: comp_e2e(x_e2e, sin, cos),
            lambda: ptx_model(x_e2e, sin, cos),
            groups=15, iters_per_group=2,
        )

    print(json.dumps({
        "benchmark": "dinov3_vit_b16",
        "device": dev_idx,
        "dram_ceiling_gb_s": bw_ceiling,
        "ops": [
            {
                "name": "DINOv3 Fused QKV Unpack + 2D Axial RoPE (B=8, N=1029, H=12, Dh=64)",
                "regs": k_rope.regs, "local_bytes": k_rope.local_bytes,
                "err_q": err_q, "err_k": err_k,
                "eager_ms": b_rope_e["median_ms"],
                "torch_compile_ms": b_rope_c["median_ms"],
                "raw_ptx_ms": ab_rope["cand_median_ms"],
                "speedup_vs_eager": round(b_rope_e["median_ms"] / ab_rope["cand_median_ms"], 2),
                "speedup_vs_torch_compile": ab_rope["median_speedup"],
                "ci95_vs_compile": [ab_rope["ci95_low"], ab_rope["ci95_high"]],
                "implied_bw_gb_s": round(rope_bw, 2),
                "sol_pct": round(100.0 * rope_bw / bw_ceiling, 1),
            },
            {
                "name": "DINOv3 Fused LayerScale + Residual + LayerNorm (B=8, N=1029, D=768)",
                "regs": k_lsln.regs, "local_bytes": k_lsln.local_bytes,
                "err_ln": err_ln,
                "eager_ms": b_ln_e["median_ms"],
                "torch_compile_ms": b_ln_c["median_ms"],
                "raw_ptx_ms": ab_ln["cand_median_ms"],
                "speedup_vs_eager": round(b_ln_e["median_ms"] / ab_ln["cand_median_ms"], 2),
                "speedup_vs_torch_compile": ab_ln["median_speedup"],
                "ci95_vs_compile": [ab_ln["ci95_low"], ab_ln["ci95_high"]],
                "implied_bw_gb_s": round(ln_bw, 2),
                "sol_pct": round(100.0 * ln_bw / bw_ceiling, 1),
            },
        ],
        "e2e_12layer_vit_b16": {
            "err": err_e2e,
            "eager_ms": ab_e2e["base_median_ms"],
            "torch_compile_ms": ab_e2e_comp["base_median_ms"],
            "ptx_dropin_ms": ab_e2e["cand_median_ms"],
            "e2e_speedup_vs_eager": ab_e2e["median_speedup"],
            "e2e_speedup_vs_compile": ab_e2e_comp["median_speedup"],
            "ci95_vs_eager": [ab_e2e["ci95_low"], ab_e2e["ci95_high"]],
            "ci95_vs_compile": [ab_e2e_comp["ci95_low"], ab_e2e_comp["ci95_high"]],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
