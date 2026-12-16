#!/usr/bin/env python3
"""Generate 100% pure raw SM86 PTX 8.0 for aasm-vit v1:
Whole-Model Vision Transformer — Meta DINOv2-ViT-B/14 (86.6M params, 12 layers, D=768, 12 heads,
head_dim=64, MLP=3072, 518x518 -> N=1374 tokens, padded to N_pad=1408).

ZERO PyTorch! ZERO CUDA C++! ZERO cuBLAS! ZERO cuDNN! ZERO Triton! ZERO PCIe!
Kernels in one single SM86 .cubin module:
  1. aasm_vit_gemm_plain    : 128x64x32 3-stage cp.async XOR-swizzled ldmatrix+mma.sync + bias
  2. aasm_vit_gemm_qkv      : Same Tensor Core core + fused bias + direct [B, 3, 12, N_pad, 64] QKV scatter (0 transpose!)
  3. aasm_vit_gemm_fc1_gelu : Same Tensor Core core + fused bias + exact FP32 erf GELU (saves 202 MB DRAM/img!)
  4. aasm_vit_gemm_ls_res   : Same Tensor Core core + fused bias + LayerScale * gamma + Residual Add (saves 101 MB DRAM/img!)
  5. aasm_vit_flash_attn_f16: Pure-PTX mma.sync.m16n8k16 FlashAttention-2 (Br=64, Bc=64, D=64, Q in regs,
                              2-stage cp.async K/V, ldmatrix.x4 + ldmatrix.x4.trans, in-register online softmax!)
  6. aasm_vit_layernorm_f16 : 1-pass 32-lane warp-fused LayerNorm(768, eps=1e-6)
  7. aasm_vit_prepend_pos   : Prepend [cls_token, reg_token[0..3]] + pos_embed + zero-pad [1374..1407]
"""

import argparse
import struct


def f32_hex(val: float) -> str:
    return "0f" + struct.pack(">f", float(val)).hex().upper()


class PtxEmitter:
    def __init__(self):
        self.lines: list[str] = []

    def emit(self, s: str = ""):
        self.lines.append(s)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def _emit_exact_gelu_f32(e: PtxEmitter, r_val: str):
    """Exact GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))) in FP32 registers via
    Abramowitz & Stegun 7.1.26 minimax polynomial (|err| < 1.5e-7 everywhere, matching PyTorch erf!)."""
    # z = |x| * 0.7071067811865475
    e.emit(f"    abs.f32 %f_t0, {r_val}; mul.f32 %f_t0, %f_t0, {f32_hex(0.7071067811865475)};")
    # t = 1 / (1 + 0.3275911 * z)
    e.emit(f"    fma.rn.f32 %f_t1, %f_t0, {f32_hex(0.3275911)}, 0f3F800000; rcp.approx.ftz.f32 %f_t1, %f_t1;")
    # Horner polynomial p(t)
    e.emit(f"    fma.rn.f32 %f_t2, %f_t1, {f32_hex(1.061405429)}, {f32_hex(-1.453152027)};")
    e.emit(f"    fma.rn.f32 %f_t2, %f_t2, %f_t1, {f32_hex(1.421413741)};")
    e.emit(f"    fma.rn.f32 %f_t2, %f_t2, %f_t1, {f32_hex(-0.284496736)};")
    e.emit(f"    fma.rn.f32 %f_t2, %f_t2, %f_t1, {f32_hex(0.254829592)};")
    e.emit("    mul.f32 %f_t2, %f_t2, %f_t1;")
    # exp(-z*z) = ex2(-z*z * log2(e))
    e.emit(f"    mul.f32 %f_t3, %f_t0, %f_t0; mul.f32 %f_t3, %f_t3, {f32_hex(-1.4426950408889634)}; ex2.approx.ftz.f32 %f_t3, %f_t3;")
    # half_erfc = 0.5 * p(t) * exp(-z*z)
    e.emit("    mul.f32 %f_t2, %f_t2, %f_t3; mul.f32 %f_t2, %f_t2, 0f3F000000;")
    # if x >= 0: phi = 1.0 - half_erfc; else: phi = half_erfc
    e.emit("    sub.f32 %f_t3, 0f3F800000, %f_t2; setp.ge.f32 %p0, " + r_val + ", 0f00000000; selp.f32 %f_t2, %f_t3, %f_t2, %p0;")
    e.emit(f"    mul.f32 {r_val}, {r_val}, %f_t2;")


def _emit_gemm_compute_stage(e: PtxEmitter, stage_reg: str, acc_f16: bool = False, bn: int = 64):
    """Execute 16 (BN=64) or 32 (BN=128) mma.sync.aligned.m16n8k16 ops for one BK=32 stage!
    For BN=128 (32x64 per warp), A0/A1 stay resident across two halves of B (ni=0..3 and ni=4..7),
    giving 32 HMMA per 12 LDSM + 1 bar.sync -> maximum SM86 Tensor Core saturation!"""
    n_halves = 2 if bn == 128 else 1
    for ks in (0, 1):
        e.emit(f"    add.u32 %r_tmp0, {stage_reg}, %r_sa0_k{ks}; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%r_tmp0];")
        e.emit(f"    add.u32 %r_tmp0, {stage_reg}, %r_sa1_k{ks}; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_a4, %r_a5, %r_a6, %r_a7}}, [%r_tmp0];")
        for h in range(n_halves):
            b_off = h * 2048  # +32 rows of B = 32 * 64 B = 2048 B (exact same r&3 XOR swizzle!)
            if b_off == 0:
                e.emit(f"    add.u32 %r_tmp0, {stage_reg}, %r_sb0_k{ks}; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%r_tmp0];")
                e.emit(f"    add.u32 %r_tmp0, {stage_reg}, %r_sb1_k{ks}; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_b4, %r_b5, %r_b6, %r_b7}}, [%r_tmp0];")
            else:
                e.emit(f"    add.u32 %r_tmp0, {stage_reg}, %r_sb0_k{ks}; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%r_tmp0 + {b_off}];")
                e.emit(f"    add.u32 %r_tmp0, {stage_reg}, %r_sb1_k{ks}; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_b4, %r_b5, %r_b6, %r_b7}}, [%r_tmp0 + {b_off}];")
            for sub_ni in range(4):
                ni = h * 4 + sub_ni
                b0 = f"%r_b{sub_ni*2}"
                b1 = f"%r_b{sub_ni*2+1}"
                if acc_f16:
                    c0 = f"%r_c0_{ni}_0, %r_c0_{ni}_1"
                    c1 = f"%r_c1_{ni}_0, %r_c1_{ni}_1"
                    e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{{c0}}}, {{%r_a0, %r_a1, %r_a2, %r_a3}}, {{{b0}, {b1}}}, {{{c0}}};")
                    e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{{c1}}}, {{%r_a4, %r_a5, %r_a6, %r_a7}}, {{{b0}, {b1}}}, {{{c1}}};")
                else:
                    c0 = f"%f_c0_{ni}_0, %f_c0_{ni}_1, %f_c0_{ni}_2, %f_c0_{ni}_3"
                    c1 = f"%f_c1_{ni}_0, %f_c1_{ni}_1, %f_c1_{ni}_2, %f_c1_{ni}_3"
                    e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{c0}}}, {{%r_a0, %r_a1, %r_a2, %r_a3}}, {{{b0}, {b1}}}, {{{c0}}};")
                    e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{c1}}}, {{%r_a4, %r_a5, %r_a6, %r_a7}}, {{{b0}, {b1}}}, {{{c1}}};")


def emit_vit_gemm_kernel(e: PtxEmitter, name: str, epilogue: str, acc_f16: bool = False, bn: int = 64):
    """Emit 128x64x32 3-stage cp.async SM86 Tensor Core GEMM with fused epilogue:
      epilogue in {'plain', 'qkv', 'fc1_gelu', 'ls_res'}
    A: [M, K] f16 (row-major), B: [N, K] f16 (row-major), bias: [N] f32.
    For 'ls_res': extra params gamma [N] f32, res_io [M, N] f16 (read+write in place!).
    For 'qkv': extra param n_pad (u32), writes directly into [B, 3, 12, n_pad, 64] f16!
    Grid: (N/64, M/128, 1), Block: (256, 1, 1). Requires M%128==0, N%64==0, K%32==0, K>=96."""
    params = [
        ".param .u64 p_A",
        ".param .u64 p_B",
        ".param .u64 p_bias",
        ".param .u64 p_C",
        ".param .u32 p_M",
        ".param .u32 p_N",
        ".param .u32 p_K",
    ]
    if epilogue == "ls_res":
        params.append(".param .u64 p_gamma")
    elif epilogue == "qkv":
        params.append(".param .u32 p_n_pad")

    assert bn in (64, 128)
    n_ni = 8 if bn == 128 else 4
    stage_bytes = 16384 if bn == 128 else 12288
    smem_bytes = stage_bytes * 3  # 49152 B (48 KB, 2 CTAs/SM = 96 KB <= 99 KB!) or 36864 B
    wn_shift = 6 if bn == 128 else 5
    bn_shift = 7 if bn == 128 else 6

    e.emit(f".visible .entry {name}(\n    " + ",\n    ".join(params) + "\n)\n.maxntid 256, 1, 1\n{")
    e.emit(f"    .shared .align 16 .b8 smem[{smem_bytes}];")
    e.emit("    .reg .u32 %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tid4;")
    e.emit("    .reg .u32 %r_bx, %r_by, %r_gx, %r_gy, %r_bm, %r_bn, %r_M, %r_N, %r_K, %r_nk, %r_k, %r_n_pad;")
    e.emit("    .reg .u32 %r_sbase, %r_srd, %r_swr, %r_cp_a0, %r_cp_a1, %r_cp_b, %r_cp_b1;")
    e.emit("    .reg .u32 %r_sa0_k0, %r_sa1_k0, %r_sa0_k1, %r_sa1_k1, %r_sb0_k0, %r_sb1_k0, %r_sb0_k1, %r_sb1_k1;")
    e.emit("    .reg .b32 %r_a0, %r_a1, %r_a2, %r_a3, %r_a4, %r_a5, %r_a6, %r_a7;")
    e.emit("    .reg .b32 %r_b0, %r_b1, %r_b2, %r_b3, %r_b4, %r_b5, %r_b6, %r_b7;")
    e.emit("    .reg .u32 %r_q0, %r_q1, %r_q2, %r_q3;")
    e.emit("    .reg .u32 %r_tmp0, %r_tmp1, %r_tmp2, %r_tmp3, %r_row, %r_col, %r_out_u32;")
    e.emit("    .reg .u64 %rd_A, %rd_B, %rd_bias, %rd_C, %rd_gamma, %rd_ga0, %rd_ga1, %rd_gb, %rd_gb1, %rd_tmp0, %rd_tmp1, %rd_row_stride;")
    e.emit("    .reg .f32 %f_b0, %f_b1, %f_g0, %f_g1, %f_r0, %f_r1, %f_t0, %f_t1, %f_t2, %f_t3;")
    e.emit("    .reg .b16 %h0, %h1;")
    for mi in range(2):
        for ni in range(n_ni):
            if acc_f16:
                e.emit(f"    .reg .b32 %r_c{mi}_{ni}_0, %r_c{mi}_{ni}_1;")
            else:
                e.emit(f"    .reg .f32 %f_c{mi}_{ni}_0, %f_c{mi}_{ni}_1, %f_c{mi}_{ni}_2, %f_c{mi}_{ni}_3;")
    e.emit("    .reg .f32 %f_v0, %f_v1;")
    e.emit("    .reg .pred %p0;")

    e.emit("""
    ld.param.u64 %rd_A, [p_A];
    ld.param.u64 %rd_B, [p_B];
    ld.param.u64 %rd_bias, [p_bias];
    ld.param.u64 %rd_C, [p_C];
    ld.param.u32 %r_M, [p_M];
    ld.param.u32 %r_N, [p_N];
    ld.param.u32 %r_K, [p_K];""")
    if epilogue == "ls_res":
        e.emit("    ld.param.u64 %rd_gamma, [p_gamma];")
    elif epilogue == "qkv":
        e.emit("    ld.param.u32 %r_n_pad, [p_n_pad];")

    # L2-cache friendly 2D CTA swizzle: group 8 M-tiles per N-column sweep!
    e.emit("""
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;  and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;

    // L2 CTA swizzle (group_m = 4): linear_id = by * gx + bx
    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_by, %ctaid.y;
    mov.u32 %r_gx, %nctaid.x; mov.u32 %r_gy, %nctaid.y;
    mul.lo.u32 %r_tmp0, %r_by, %r_gx; add.u32 %r_tmp0, %r_tmp0, %r_bx;
    shl.b32 %r_tmp1, %r_gx, 2;          // tiles per 4-row group = 4 * gx
    div.u32 %r_tmp2, %r_tmp0, %r_tmp1;  // group_id
    shl.b32 %r_tmp3, %r_tmp2, 2;        // first_m_tile = group_id * 4
    sub.u32 %r_bm, %r_gy, %r_tmp3; min.u32 %r_bm, %r_bm, 4; // group_size_m
    rem.u32 %r_tmp0, %r_tmp0, %r_tmp1;  // idx_in_group
    rem.u32 %r_tmp1, %r_tmp0, %r_bm;    // local_m
    add.u32 %r_by, %r_tmp3, %r_tmp1;    // swizzled tile_m
    div.u32 %r_bx, %r_tmp0, %r_bm;      // swizzled tile_n

    shl.b32 %r_bm, %r_by, 7;            // block_m = tile_m * 128
    shl.b32 %r_bn, %r_bx, {bn_shift};   // block_n = tile_n * BN
    shr.u32 %r_nk, %r_K, 5;             // nk = K / 32

    // Shared memory base offset (u32 in .shared state space)
    mov.u32 %r_sbase, smem;

    // Precompute cp.async SMEM offsets (XOR swizzled: (r << 6) | ((c ^ (r & 3)) << 4))
    // A0: r = tid >> 2 (0..63), c = tid & 3
    shr.u32 %r_tmp0, %r_tid, 2; and.b32 %r_tmp1, %r_tid, 3;
    and.b32 %r_tmp2, %r_tmp0, 3; xor.b32 %r_tmp2, %r_tmp1, %r_tmp2;
    shl.b32 %r_tmp3, %r_tmp0, 6; shl.b32 %r_tmp2, %r_tmp2, 4; or.b32 %r_cp_a0, %r_tmp3, %r_tmp2;
    add.u32 %r_cp_a0, %r_sbase, %r_cp_a0;
    add.u32 %r_cp_a1, %r_cp_a0, 4096;
    add.u32 %r_cp_b,  %r_cp_a0, 8192;
    add.u32 %r_cp_b1, %r_cp_a0, 12288;

    // Precompute global pointers for A0, A1, B0, (B1 if BN=128)
    shl.b32 %r_tmp2, %r_K, 1; cvt.u64.u32 %rd_row_stride, %r_tmp2;
    add.u32 %r_row, %r_bm, %r_tmp0;
    mul.wide.u32 %rd_tmp0, %r_row, %r_tmp2;
    shl.b32 %r_tmp3, %r_tmp1, 4; cvt.u64.u32 %rd_tmp1, %r_tmp3;
    add.u64 %rd_ga0, %rd_A, %rd_tmp0; add.u64 %rd_ga0, %rd_ga0, %rd_tmp1;
    shl.b64 %rd_tmp0, %rd_row_stride, 6; // 64 rows
    add.u64 %rd_ga1, %rd_ga0, %rd_tmp0;
    add.u32 %r_row, %r_bn, %r_tmp0;
    mul.wide.u32 %rd_tmp0, %r_row, %r_tmp2;
    add.u64 %rd_gb, %rd_B, %rd_tmp0; add.u64 %rd_gb, %rd_gb, %rd_tmp1;
    shl.b64 %rd_tmp0, %rd_row_stride, 6;
    add.u64 %rd_gb1, %rd_gb, %rd_tmp0;

    // Precompute warp ldmatrix.x4 SMEM offsets (relative to stage base):
    shl.b32 %r_tmp0, %r_wm, 5; and.b32 %r_tmp1, %r_lane, 15; add.u32 %r_tmp0, %r_tmp0, %r_tmp1;
    shr.u32 %r_tmp1, %r_lane, 4;
    and.b32 %r_tmp2, %r_tmp0, 3;
    xor.b32 %r_tmp3, %r_tmp1, %r_tmp2; shl.b32 %r_tmp3, %r_tmp3, 4; shl.b32 %r_sa0_k0, %r_tmp0, 6; or.b32 %r_sa0_k0, %r_sa0_k0, %r_tmp3;
    add.u32 %r_sa0_k0, %r_sbase, %r_sa0_k0;
    add.u32 %r_sa1_k0, %r_sa0_k0, 1024;
    xor.b32 %r_sa0_k1, %r_sa0_k0, 32;
    xor.b32 %r_sa1_k1, %r_sa1_k0, 32;

    // B: r_b = wn*(BN/2) + pair*16 + ((lane >> 4) << 3) + (lane & 7), c_b = ks*2 + ((lane >> 3) & 1)
    shl.b32 %r_tmp0, %r_wn, {wn_shift}; shr.u32 %r_tmp1, %r_lane, 4; shl.b32 %r_tmp1, %r_tmp1, 3;
    and.b32 %r_tmp2, %r_lane, 7; add.u32 %r_tmp0, %r_tmp0, %r_tmp1; add.u32 %r_tmp0, %r_tmp0, %r_tmp2;
    shr.u32 %r_tmp1, %r_lane, 3; and.b32 %r_tmp1, %r_tmp1, 1;
    and.b32 %r_tmp2, %r_tmp0, 3;
    xor.b32 %r_tmp3, %r_tmp1, %r_tmp2; shl.b32 %r_tmp3, %r_tmp3, 4; shl.b32 %r_sb0_k0, %r_tmp0, 6; or.b32 %r_sb0_k0, %r_sb0_k0, %r_tmp3;
    add.u32 %r_sb0_k0, %r_sbase, %r_sb0_k0; add.u32 %r_sb0_k0, %r_sb0_k0, 8192;
    add.u32 %r_sb1_k0, %r_sb0_k0, 1024;
    xor.b32 %r_sb0_k1, %r_sb0_k0, 32;
    xor.b32 %r_sb1_k1, %r_sb1_k0, 32;
""".replace("{bn_shift}", str(bn_shift)).replace("{wn_shift}", str(wn_shift)))
    # Zero accumulators
    for mi in range(2):
        for ni in range(n_ni):
            if acc_f16:
                e.emit(f"    mov.b32 %r_c{mi}_{ni}_0, 0; mov.b32 %r_c{mi}_{ni}_1, 0;")
            else:
                e.emit(f"    mov.f32 %f_c{mi}_{ni}_0, 0f00000000; mov.f32 %f_c{mi}_{ni}_1, 0f00000000; mov.f32 %f_c{mi}_{ni}_2, 0f00000000; mov.f32 %f_c{mi}_{ni}_3, 0f00000000;")

    b1_s0 = "    cp.async.cg.shared.global [%r_cp_b1 + 0], [%rd_gb1], 16;\n" if bn == 128 else ""
    b1_s1 = f"    cp.async.cg.shared.global [%r_cp_b1 + {stage_bytes}], [%rd_gb1], 16;\n" if bn == 128 else ""
    b1_sm = "    add.u32 %r_tmp0, %r_cp_b1, %r_swr; cp.async.cg.shared.global [%r_tmp0], [%rd_gb1], 16;\n" if bn == 128 else ""
    b1_adv = " add.u64 %rd_gb1, %rd_gb1, 64;" if bn == 128 else ""

    # 3-stage cp.async prologue: prefetch k=0 -> stage 0, k=1 -> stage 1
    e.emit(f"""
    // Stage 0 (k=0)
    cp.async.cg.shared.global [%r_cp_a0 + 0], [%rd_ga0], 16;
    cp.async.cg.shared.global [%r_cp_a1 + 0], [%rd_ga1], 16;
    cp.async.cg.shared.global [%r_cp_b  + 0], [%rd_gb],  16;
{b1_s0}    cp.async.commit_group;
    add.u64 %rd_ga0, %rd_ga0, 64; add.u64 %rd_ga1, %rd_ga1, 64; add.u64 %rd_gb, %rd_gb, 64;{b1_adv}

    // Stage 1 (k=1)
    cp.async.cg.shared.global [%r_cp_a0 + {stage_bytes}], [%rd_ga0], 16;
    cp.async.cg.shared.global [%r_cp_a1 + {stage_bytes}], [%rd_ga1], 16;
    cp.async.cg.shared.global [%r_cp_b  + {stage_bytes}], [%rd_gb],  16;
{b1_s1}    cp.async.commit_group;
    add.u64 %rd_ga0, %rd_ga0, 64; add.u64 %rd_ga1, %rd_ga1, 64; add.u64 %rd_gb, %rd_gb, 64;{b1_adv}

    mov.u32 %r_srd, 0;
    mov.u32 %r_swr, {stage_bytes * 2};
    mov.u32 %r_k, 2;
L_MAIN:
    setp.ge.u32 %p0, %r_k, %r_nk; @%p0 bra L_DRAIN;
    cp.async.wait_group 1;
    bar.sync 0;
    add.u32 %r_tmp0, %r_cp_a0, %r_swr; cp.async.cg.shared.global [%r_tmp0], [%rd_ga0], 16;
    add.u32 %r_tmp0, %r_cp_a1, %r_swr; cp.async.cg.shared.global [%r_tmp0], [%rd_ga1], 16;
    add.u32 %r_tmp0, %r_cp_b,  %r_swr; cp.async.cg.shared.global [%r_tmp0], [%rd_gb],  16;
{b1_sm}    cp.async.commit_group;
    add.u64 %rd_ga0, %rd_ga0, 64; add.u64 %rd_ga1, %rd_ga1, 64; add.u64 %rd_gb, %rd_gb, 64;{b1_adv}""")
    _emit_gemm_compute_stage(e, "%r_srd", acc_f16=acc_f16, bn=bn)
    e.emit(f"""    add.u32 %r_srd, %r_srd, {stage_bytes}; setp.ge.u32 %p0, %r_srd, {smem_bytes}; @%p0 mov.u32 %r_srd, 0;
    add.u32 %r_swr, %r_swr, {stage_bytes}; setp.ge.u32 %p0, %r_swr, {smem_bytes}; @%p0 mov.u32 %r_swr, 0;
    add.u32 %r_k, %r_k, 1;
    bra L_MAIN;

L_DRAIN:
    cp.async.wait_group 1;
    bar.sync 0;""")
    _emit_gemm_compute_stage(e, "%r_srd", acc_f16=acc_f16, bn=bn)
    e.emit(f"""    add.u32 %r_srd, %r_srd, {stage_bytes}; setp.ge.u32 %p0, %r_srd, {smem_bytes}; @%p0 mov.u32 %r_srd, 0;
    cp.async.wait_group 0;
    bar.sync 0;""")
    _emit_gemm_compute_stage(e, "%r_srd", acc_f16=acc_f16, bn=bn)

    # FUSED IN-REGISTER EPILOGUE
    e.emit(f"""
    shl.b32 %r_tmp0, %r_wm, 5; add.u32 %r_row, %r_bm, %r_tmp0; add.u32 %r_row, %r_row, %r_gid;
    shl.b32 %r_tmp1, %r_wn, {wn_shift}; add.u32 %r_col, %r_bn, %r_tmp1; shl.b32 %r_tmp2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_tmp2;
    shl.b32 %r_tmp2, %r_N, 1; cvt.u64.u32 %rd_row_stride, %r_tmp2;""")

    for ni in range(n_ni):
        e.emit(f"    add.u32 %r_tmp0, %r_col, {ni * 8}; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp1, %rd_bias, %rd_tmp0; ld.global.nc.v2.f32 {{%f_b0, %f_b1}}, [%rd_tmp1];")
        if epilogue == "ls_res":
            e.emit("    add.u64 %rd_tmp1, %rd_gamma, %rd_tmp0; ld.global.nc.v2.f32 {%f_g0, %f_g1}, [%rd_tmp1];")
        for mi in range(2):
            for half_i, half_r in enumerate((mi * 16, mi * 16 + 8)):
                if acc_f16:
                    c_lo, c_hi = "%f_v0", "%f_v1"
                    e.emit(f"    mov.b32 {{%h0, %h1}}, %r_c{mi}_{ni}_{half_i}; cvt.f32.f16 %f_v0, %h0; cvt.f32.f16 %f_v1, %h1;")
                else:
                    c_lo = f"%f_c{mi}_{ni}_{half_i*2}"
                    c_hi = f"%f_c{mi}_{ni}_{half_i*2+1}"
                e.emit(f"    add.f32 {c_lo}, {c_lo}, %f_b0; add.f32 {c_hi}, {c_hi}, %f_b1;")
                if epilogue == "fc1_gelu":
                    _emit_exact_gelu_f32(e, c_lo)
                    _emit_exact_gelu_f32(e, c_hi)
                if epilogue == "qkv":
                    # Map (row_abs, col_abs) -> [batch, qkv_idx, head, tok, d] FP16!
                    # batch = row_abs / n_pad, tok = row_abs % n_pad
                    # qkv_idx = col_abs / 768 (0..2), rem = col_abs % 768, head = rem >> 6, d = rem & 63
                    # idx = (((batch * 3 + qkv_idx) * 12 + head) * n_pad + tok) * 64 + d
                    e.emit(f"    add.u32 %r_tmp1, %r_row, {half_r};")
                    e.emit("    div.u32 %r_tmp2, %r_tmp1, %r_n_pad; rem.u32 %r_tmp3, %r_tmp1, %r_n_pad;")  # batch, tok
                    e.emit("    div.u32 %r_q0, %r_tmp0, 768; rem.u32 %r_q1, %r_tmp0, 768; shr.u32 %r_q2, %r_q1, 6; and.b32 %r_q3, %r_q1, 63;")  # qkv, rem, head, d
                    e.emit("    mul.lo.u32 %r_tmp2, %r_tmp2, 3; add.u32 %r_tmp2, %r_tmp2, %r_q0; mul.lo.u32 %r_tmp2, %r_tmp2, 12; add.u32 %r_tmp2, %r_tmp2, %r_q2;")
                    e.emit("    mul.lo.u32 %r_tmp2, %r_tmp2, %r_n_pad; add.u32 %r_tmp2, %r_tmp2, %r_tmp3; shl.b32 %r_tmp2, %r_tmp2, 6; add.u32 %r_tmp2, %r_tmp2, %r_q3;")
                    e.emit("    mul.wide.u32 %rd_tmp0, %r_tmp2, 2; add.u64 %rd_tmp0, %rd_C, %rd_tmp0;")
                    e.emit(f"    cvt.rn.f16.f32 %h0, {c_lo}; cvt.rn.f16.f32 %h1, {c_hi}; mov.b32 %r_out_u32, {{%h0, %h1}}; st.global.u32 [%rd_tmp0], %r_out_u32;")
                else:
                    e.emit(f"    add.u32 %r_tmp1, %r_row, {half_r}; cvt.u64.u32 %rd_tmp0, %r_tmp1; mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_row_stride; mul.wide.u32 %rd_tmp1, %r_tmp0, 2; add.u64 %rd_tmp0, %rd_C, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;")
                    if epilogue == "ls_res":
                        e.emit("    ld.global.u32 %r_out_u32, [%rd_tmp0]; mov.b32 {%h0, %h1}, %r_out_u32; cvt.f32.f16 %f_r0, %h0; cvt.f32.f16 %f_r1, %h1;")
                        e.emit(f"    fma.rn.f32 {c_lo}, {c_lo}, %f_g0, %f_r0; fma.rn.f32 {c_hi}, {c_hi}, %f_g1, %f_r1;")
                    e.emit(f"    cvt.rn.f16.f32 %h0, {c_lo}; cvt.rn.f16.f32 %h1, {c_hi}; mov.b32 %r_out_u32, {{%h0, %h1}}; st.global.u32 [%rd_tmp0], %r_out_u32;")

    e.emit("    ret;\n}\n")


def emit_vit_flash_attn_kernel(e: PtxEmitter, acc_f16: bool = False):
    """100% Pure SM86 PTX mma.sync.m16n8k16 FlashAttention-2 for D=64, Br=64, Bc=64, 4 warps (128 threads)!
    - Q[64, 64] stays 100% in registers across the entire N_pad loop!
    - K[64, 64] and V[64, 64] loaded via 2-stage cp.async.cg.shared.global into XOR-swizzled SMEM (32 KB -> 3 CTAs/SM!)
    - Q@K^T: 32 x mma.sync.m16n8k16 with ldmatrix.x4
    - Softmax: 100% in-register online softmax with ex2.approx.ftz.f32 + 2-op butterfly shuffle (0 SMEM!)
    - P@V: 32 x mma.sync.m16n8k16 with ZERO-SMEM P packing + hardware ldmatrix.x4.trans on V!
    - Output written directly into [B, N_pad, 768] FP16 at col = head * 64 (0 transpose!)
    Grid: (N_pad/64, 12, B), Block: (128, 1, 1)."""
    e.emit(""".visible .entry aasm_vit_flash_attn_f16(
    .param .u64 p_QKV,
    .param .u64 p_Out,
    .param .u32 p_n_real,
    .param .u32 p_n_pad
)
.maxntid 128, 1, 1
{
    // 2 stages x (sK[64,64] 8192B + sV[64,64] 8192B) = 32,768 B (also sQ uses offset 0 during prologue!)
    .shared .align 16 .b8 smem[32768];
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_gid, %r_tid4, %r_bm, %r_head, %r_batch, %r_n_real, %r_n_pad, %r_nj, %r_j;
    .reg .u32 %r_sbase, %r_srd, %r_swr, %r_tmp0, %r_tmp1, %r_tmp2, %r_tmp3, %r_col, %r_row, %r_out_u32;
    .reg .u32 %r_cp_s0, %r_cp_s1, %r_cp_s2, %r_cp_s3;
    .reg .u32 %r_lk0, %r_lk1, %r_lk2, %r_lk3;
    .reg .u32 %r_lv0, %r_lv1, %r_lv2, %r_lv3;
    .reg .b32 %r_k0, %r_k1, %r_k2, %r_k3, %r_p0, %r_p1, %r_p2, %r_p3;
    .reg .u64 %rd_QKV, %rd_Out, %rd_q_base, %rd_k_base, %rd_v_base, %rd_gk, %rd_gv, %rd_tmp0, %rd_tmp1;
    .reg .f32 %f_m0, %f_m1, %f_l0, %f_l1, %f_nm0, %f_nm1, %f_a0, %f_a1, %f_s0, %f_s1, %f_t0, %f_t1;
    .reg .b16 %h0, %h1;
    .reg .pred %p0, %p_last;""")
    # Q fragment in registers: 4 x k16 slices x 4 b32 regs = 16 b32 regs!
    for ks in range(4):
        e.emit(f"    .reg .b32 %r_q{ks}_0, %r_q{ks}_1, %r_q{ks}_2, %r_q{ks}_3;")
    # S[16, 64] / P[16, 64]: 8 N-tiles x 4 f32 regs = 32 f32 regs! (+ optional f16 MMA staging regs)
    for ni in range(8):
        e.emit(f"    .reg .f32 %f_s{ni}_0, %f_s{ni}_1, %f_s{ni}_2, %f_s{ni}_3;")
        if acc_f16:
            e.emit(f"    .reg .b32 %r_sh{ni}_0, %r_sh{ni}_1;")
    # O[16, 64]: 8 D-tiles x 4 f32 regs = 32 f32 regs! (+ optional block-wise f16 dO MMA regs)
    for di in range(8):
        e.emit(f"    .reg .f32 %f_o{di}_0, %f_o{di}_1, %f_o{di}_2, %f_o{di}_3;")
        if acc_f16:
            e.emit(f"    .reg .b32 %r_do{di}_0, %r_do{di}_1;")

    e.emit(f"""
    ld.param.u64 %rd_QKV, [p_QKV];
    ld.param.u64 %rd_Out, [p_Out];
    ld.param.u32 %r_n_real, [p_n_real];
    ld.param.u32 %r_n_pad, [p_n_pad];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;
    mov.u32 %r_tmp0, %ctaid.x; shl.b32 %r_bm, %r_tmp0, 6; // q_row_base = ctaid.x * 64
    mov.u32 %r_head, %ctaid.y;                            // 0..11
    mov.u32 %r_batch, %ctaid.z;                           // 0..B-1
    shr.u32 %r_nj, %r_n_pad, 6;                           // N_pad / 64
    mov.u32 %r_sbase, smem;

    // QKV layout: [B, 3, 12, N_pad, 64] f16 -> one (head, N_pad, 64) slice = N_pad * 128 bytes
    // One qkv-plane (12 heads) = 12 * N_pad * 128 bytes = N_pad * 1536 bytes
    mul.lo.u32 %r_tmp0, %r_batch, 3; mul.lo.u32 %r_tmp0, %r_tmp0, 12; add.u32 %r_tmp0, %r_tmp0, %r_head;
    mul.wide.u32 %rd_tmp0, %r_tmp0, %r_n_pad; shl.b64 %rd_tmp0, %rd_tmp0, 7; // * 128 B
    add.u64 %rd_q_base, %rd_QKV, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_n_pad, 1536; // 12 * 128 B = 1536 B * N_pad
    add.u64 %rd_k_base, %rd_q_base, %rd_tmp1;
    add.u64 %rd_v_base, %rd_k_base, %rd_tmp1;

    // Precompute 4 cp.async SMEM offsets for 128 threads loading [64, 64] f16 (= 512 x 16B chunks = 4/thread!)
    // chunk_id = tid + it*128 -> r = chunk_id >> 3 (0..63), c = chunk_id & 7 (0..7)
    // XOR swizzle: (r << 7) | ((c ^ (r & 7)) << 4)
    // Notice adding 128 to chunk_id adds +16 to r (16 % 8 == 0 -> same r&7, offset +2048 B!)
    shr.u32 %r_tmp0, %r_tid, 3; and.b32 %r_tmp1, %r_tid, 7;
    and.b32 %r_tmp2, %r_tmp0, 7; xor.b32 %r_tmp2, %r_tmp1, %r_tmp2;
    shl.b32 %r_tmp3, %r_tmp0, 7; shl.b32 %r_tmp2, %r_tmp2, 4; or.b32 %r_cp_s0, %r_tmp3, %r_tmp2;
    add.u32 %r_cp_s0, %r_sbase, %r_cp_s0;
    add.u32 %r_cp_s1, %r_cp_s0, 2048;
    add.u32 %r_cp_s2, %r_cp_s0, 4096;
    add.u32 %r_cp_s3, %r_cp_s0, 6144;

    // 1. Load Q[bm..bm+63, 0..63] via cp.async -> SMEM[0..8191] -> resident registers %r_q[0..3]_[0..3]!
    add.u32 %r_row, %r_bm, %r_tmp0;
    mul.wide.u32 %rd_tmp0, %r_row, 128; shl.b32 %r_tmp3, %r_tmp1, 4; cvt.u64.u32 %rd_tmp1, %r_tmp3;
    add.u64 %rd_tmp0, %rd_q_base, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;
    cp.async.cg.shared.global [%r_cp_s0], [%rd_tmp0 + 0],    16;
    cp.async.cg.shared.global [%r_cp_s1], [%rd_tmp0 + 2048], 16;
    cp.async.cg.shared.global [%r_cp_s2], [%rd_tmp0 + 4096], 16;
    cp.async.cg.shared.global [%r_cp_s3], [%rd_tmp0 + 6144], 16;
    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;

    // Warp loads its 16 rows of Q into 16 u32 regs via 4 x ldmatrix.x4!
    shl.b32 %r_tmp0, %r_warp, 4; and.b32 %r_tmp1, %r_lane, 15; add.u32 %r_tmp0, %r_tmp0, %r_tmp1; // r_q
    shr.u32 %r_tmp1, %r_lane, 4; // c_base = 0 or 1
    and.b32 %r_tmp2, %r_tmp0, 7;""")
    for ks in range(4):
        e.emit(f"    add.u32 %r_tmp3, %r_tmp1, {ks * 2}; xor.b32 %r_tmp3, %r_tmp3, %r_tmp2; shl.b32 %r_tmp3, %r_tmp3, 4; shl.b32 %r_row, %r_tmp0, 7; or.b32 %r_row, %r_row, %r_tmp3; add.u32 %r_row, %r_sbase, %r_row;")
        e.emit(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_q{ks}_0, %r_q{ks}_1, %r_q{ks}_2, %r_q{ks}_3}}, [%r_row];")

    # Precompute K (ldmatrix.x4 normal) & V (ldmatrix.x4.trans) base SMEM offsets (for 4 pairs of 16 rows/cols)!
    e.emit("""    bar.sync 0;
    // K base addr (for pair 0, ks=0; pair p adds +2048 B since +16 rows has same r&7; ks adds XOR (ks*2)<<4!)
    // r_k = ((lane >> 4) << 3) + (lane & 7) (0..15), c_k = (lane >> 3) & 1 (0..1)
    shr.u32 %r_tmp0, %r_lane, 4; shl.b32 %r_tmp0, %r_tmp0, 3; and.b32 %r_tmp1, %r_lane, 7; add.u32 %r_tmp0, %r_tmp0, %r_tmp1;
    shr.u32 %r_tmp1, %r_lane, 3; and.b32 %r_tmp1, %r_tmp1, 1;
    and.b32 %r_tmp2, %r_tmp0, 7;""")
    for ks in range(4):
        e.emit(f"    add.u32 %r_tmp3, %r_tmp1, {ks * 2}; xor.b32 %r_tmp3, %r_tmp3, %r_tmp2; shl.b32 %r_tmp3, %r_tmp3, 4; shl.b32 %r_row, %r_tmp0, 7; or.b32 %r_row, %r_row, %r_tmp3; add.u32 %r_lk{ks}, %r_sbase, %r_row;")

    # V base addr (inside stage at +8192 B! kb adds +2048 B since +16 rows has same r&7!)
    # r_v = (lane & 15), c_v = d_pair*2 + (lane >> 4)
    e.emit("    and.b32 %r_tmp0, %r_lane, 15; shr.u32 %r_tmp1, %r_lane, 4; and.b32 %r_tmp2, %r_tmp0, 7;")
    for dp in range(4):
        e.emit(f"    add.u32 %r_tmp3, %r_tmp1, {dp * 2}; xor.b32 %r_tmp3, %r_tmp3, %r_tmp2; shl.b32 %r_tmp3, %r_tmp3, 4; shl.b32 %r_row, %r_tmp0, 7; or.b32 %r_row, %r_row, %r_tmp3; add.u32 %r_lv{dp}, %r_sbase, %r_row; add.u32 %r_lv{dp}, %r_lv{dp}, 8192;")

    # Global K, V base pointers for this thread (incremented by 64*128 = 8192 B per Bc=64 block!)
    e.emit("""
    shr.u32 %r_tmp0, %r_tid, 3; and.b32 %r_tmp1, %r_tid, 7;
    mul.wide.u32 %rd_tmp0, %r_tmp0, 128; shl.b32 %r_tmp3, %r_tmp1, 4; cvt.u64.u32 %rd_tmp1, %r_tmp3;
    add.u64 %rd_gk, %rd_k_base, %rd_tmp0; add.u64 %rd_gk, %rd_gk, %rd_tmp1;
    add.u64 %rd_gv, %rd_v_base, %rd_tmp0; add.u64 %rd_gv, %rd_gv, %rd_tmp1;

    // Initialize online softmax state (m = -inf, l = 0) and O accumulators = 0!
    mov.f32 %f_m0, 0fF193E594; mov.f32 %f_m1, 0fF193E594;
    mov.f32 %f_l0, 0f00000000; mov.f32 %f_l1, 0f00000000;""")
    for di in range(8):
        e.emit(f"    mov.f32 %f_o{di}_0, 0f00000000; mov.f32 %f_o{di}_1, 0f00000000; mov.f32 %f_o{di}_2, 0f00000000; mov.f32 %f_o{di}_3, 0f00000000;")

    # 2-stage cp.async pipeline: prefetch j=0 (K0 + V0) into stage 0!
    e.emit("""
    cp.async.cg.shared.global [%r_cp_s0 + 0],    [%rd_gk + 0],    16;
    cp.async.cg.shared.global [%r_cp_s1 + 0],    [%rd_gk + 2048], 16;
    cp.async.cg.shared.global [%r_cp_s2 + 0],    [%rd_gk + 4096], 16;
    cp.async.cg.shared.global [%r_cp_s3 + 0],    [%rd_gk + 6144], 16;
    cp.async.cg.shared.global [%r_cp_s0 + 8192], [%rd_gv + 0],    16;
    cp.async.cg.shared.global [%r_cp_s1 + 8192], [%rd_gv + 2048], 16;
    cp.async.cg.shared.global [%r_cp_s2 + 8192], [%rd_gv + 4096], 16;
    cp.async.cg.shared.global [%r_cp_s3 + 8192], [%rd_gv + 6144], 16;
    cp.async.commit_group;
    add.u64 %rd_gk, %rd_gk, 8192; add.u64 %rd_gv, %rd_gv, 8192;

    mov.u32 %r_srd, 0; mov.u32 %r_swr, 16384; mov.u32 %r_j, 0;
L_FA_LOOP:
    setp.ge.u32 %p0, %r_j, %r_nj; @%p0 bra L_FA_DONE;
    cp.async.wait_group 0;
    bar.sync 0;
    // Prefetch next block (j+1) into %r_swr while computing current block %r_srd!
    add.u32 %r_tmp0, %r_j, 1; setp.ge.u32 %p0, %r_tmp0, %r_nj; @%p0 bra L_FA_NOPF;
    add.u32 %r_tmp0, %r_cp_s0, %r_swr; cp.async.cg.shared.global [%r_tmp0 + 0],    [%rd_gk + 0],    16; cp.async.cg.shared.global [%r_tmp0 + 8192], [%rd_gv + 0],    16;
    add.u32 %r_tmp0, %r_cp_s1, %r_swr; cp.async.cg.shared.global [%r_tmp0 + 0],    [%rd_gk + 2048], 16; cp.async.cg.shared.global [%r_tmp0 + 8192], [%rd_gv + 2048], 16;
    add.u32 %r_tmp0, %r_cp_s2, %r_swr; cp.async.cg.shared.global [%r_tmp0 + 0],    [%rd_gk + 4096], 16; cp.async.cg.shared.global [%r_tmp0 + 8192], [%rd_gv + 4096], 16;
    add.u32 %r_tmp0, %r_cp_s3, %r_swr; cp.async.cg.shared.global [%r_tmp0 + 0],    [%rd_gk + 6144], 16; cp.async.cg.shared.global [%r_tmp0 + 8192], [%rd_gv + 6144], 16;
    cp.async.commit_group;
    add.u64 %rd_gk, %rd_gk, 8192; add.u64 %rd_gv, %rd_gv, 8192;
L_FA_NOPF:""")

    # 1) S[16, 64] = Q_reg @ K_smem^T (32 x mma.sync.m16n8k16)
    if acc_f16:
        for ni in range(8):
            e.emit(f"    mov.b32 %r_sh{ni}_0, 0; mov.b32 %r_sh{ni}_1, 0;")
        for ks in range(4):
            q_frags = f"{{%r_q{ks}_0, %r_q{ks}_1, %r_q{ks}_2, %r_q{ks}_3}}"
            for pair in range(4):
                n0, n1 = pair * 2, pair * 2 + 1
                e.emit(f"    add.u32 %r_tmp0, %r_lk{ks}, %r_srd; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_k0, %r_k1, %r_k2, %r_k3}}, [%r_tmp0 + {pair * 2048}];")
                e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%r_sh{n0}_0, %r_sh{n0}_1}}, {q_frags}, {{%r_k0, %r_k1}}, {{%r_sh{n0}_0, %r_sh{n0}_1}};")
                e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%r_sh{n1}_0, %r_sh{n1}_1}}, {q_frags}, {{%r_k2, %r_k3}}, {{%r_sh{n1}_0, %r_sh{n1}_1}};")
        for ni in range(8):
            e.emit(f"    mov.b32 {{%h0, %h1}}, %r_sh{ni}_0; cvt.f32.f16 %f_s{ni}_0, %h0; cvt.f32.f16 %f_s{ni}_1, %h1;")
            e.emit(f"    mov.b32 {{%h0, %h1}}, %r_sh{ni}_1; cvt.f32.f16 %f_s{ni}_2, %h0; cvt.f32.f16 %f_s{ni}_3, %h1;")
    else:
        for ni in range(8):
            e.emit(f"    mov.f32 %f_s{ni}_0, 0f00000000; mov.f32 %f_s{ni}_1, 0f00000000; mov.f32 %f_s{ni}_2, 0f00000000; mov.f32 %f_s{ni}_3, 0f00000000;")
        for ks in range(4):
            q_frags = f"{{%r_q{ks}_0, %r_q{ks}_1, %r_q{ks}_2, %r_q{ks}_3}}"
            for pair in range(4):
                n0, n1 = pair * 2, pair * 2 + 1
                e.emit(f"    add.u32 %r_tmp0, %r_lk{ks}, %r_srd; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_k0, %r_k1, %r_k2, %r_k3}}, [%r_tmp0 + {pair * 2048}];")
                e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%f_s{n0}_0, %f_s{n0}_1, %f_s{n0}_2, %f_s{n0}_3}}, {q_frags}, {{%r_k0, %r_k1}}, {{%f_s{n0}_0, %f_s{n0}_1, %f_s{n0}_2, %f_s{n0}_3}};")
                e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%f_s{n1}_0, %f_s{n1}_1, %f_s{n1}_2, %f_s{n1}_3}}, {q_frags}, {{%r_k2, %r_k3}}, {{%f_s{n1}_0, %f_s{n1}_1, %f_s{n1}_2, %f_s{n1}_3}};")

    # 2) Scale by log2(e) / sqrt(64) = 1.4426950408889634 / 8.0 = 0.18033688011112042
    #    AND mask out padded columns (j*64 + col >= n_real) on last block!
    scale_log2 = f32_hex(1.4426950408889634 / 8.0)
    e.emit(f"    shl.b32 %r_col, %r_j, 6; add.u32 %r_tmp0, %r_col, 64; setp.gt.u32 %p_last, %r_tmp0, %r_n_real;")
    e.emit("    shl.b32 %r_tmp1, %r_tid4, 1; add.u32 %r_col, %r_col, %r_tmp1;")
    for ni in range(8):
        e.emit(f"    mul.f32 %f_s{ni}_0, %f_s{ni}_0, {scale_log2}; mul.f32 %f_s{ni}_1, %f_s{ni}_1, {scale_log2}; mul.f32 %f_s{ni}_2, %f_s{ni}_2, {scale_log2}; mul.f32 %f_s{ni}_3, %f_s{ni}_3, {scale_log2};")
    e.emit("    @!%p_last bra L_FA_NOMASK;")
    for ni in range(8):
        e.emit(f"    add.u32 %r_tmp0, %r_col, {ni * 8}; setp.ge.u32 %p0, %r_tmp0, %r_n_real; @%p0 mov.f32 %f_s{ni}_0, 0fF193E594; @%p0 mov.f32 %f_s{ni}_2, 0fF193E594;")
        e.emit(f"    add.u32 %r_tmp0, %r_tmp0, 1; setp.ge.u32 %p0, %r_tmp0, %r_n_real; @%p0 mov.f32 %f_s{ni}_1, 0fF193E594; @%p0 mov.f32 %f_s{ni}_3, 0fF193E594;")
    e.emit("L_FA_NOMASK:")

    # 3) In-register Online Softmax (row0 = gid, row1 = gid+8)!
    e.emit("    mov.f32 %f_nm0, %f_m0; mov.f32 %f_nm1, %f_m1;")
    for ni in range(8):
        e.emit(f"    max.f32 %f_nm0, %f_nm0, %f_s{ni}_0; max.f32 %f_nm0, %f_nm0, %f_s{ni}_1; max.f32 %f_nm1, %f_nm1, %f_s{ni}_2; max.f32 %f_nm1, %f_nm1, %f_s{ni}_3;")
    # 4-lane butterfly max across tid4 = 0..3 (ONLY 2 shfl ops!)
    for off in (2, 1):
        e.emit(f"    mov.b32 %r_tmp0, %f_nm0; shfl.sync.bfly.b32 %r_tmp1, %r_tmp0, {off}, 31, 0xffffffff; mov.b32 %f_t0, %r_tmp1; max.f32 %f_nm0, %f_nm0, %f_t0;")
        e.emit(f"    mov.b32 %r_tmp0, %f_nm1; shfl.sync.bfly.b32 %r_tmp1, %r_tmp0, {off}, 31, 0xffffffff; mov.b32 %f_t1, %r_tmp1; max.f32 %f_nm1, %f_nm1, %f_t1;")
    # Rescale factor alpha = exp2(m_old - m_new)
    e.emit("    sub.f32 %f_a0, %f_m0, %f_nm0; ex2.approx.ftz.f32 %f_a0, %f_a0; mov.f32 %f_m0, %f_nm0;")
    e.emit("    sub.f32 %f_a1, %f_m1, %f_nm1; ex2.approx.ftz.f32 %f_a1, %f_a1; mov.f32 %f_m1, %f_nm1;")
    e.emit("    mul.f32 %f_l0, %f_l0, %f_a0; mul.f32 %f_l1, %f_l1, %f_a1;")
    for di in range(8):
        e.emit(f"    mul.f32 %f_o{di}_0, %f_o{di}_0, %f_a0; mul.f32 %f_o{di}_1, %f_o{di}_1, %f_a0; mul.f32 %f_o{di}_2, %f_o{di}_2, %f_a1; mul.f32 %f_o{di}_3, %f_o{di}_3, %f_a1;")
    # Compute P = exp2(S - m_new) and row-sum l_block!
    e.emit("    mov.f32 %f_s0, 0f00000000; mov.f32 %f_s1, 0f00000000;")
    for ni in range(8):
        e.emit(f"    sub.f32 %f_s{ni}_0, %f_s{ni}_0, %f_m0; ex2.approx.ftz.f32 %f_s{ni}_0, %f_s{ni}_0; add.f32 %f_s0, %f_s0, %f_s{ni}_0;")
        e.emit(f"    sub.f32 %f_s{ni}_1, %f_s{ni}_1, %f_m0; ex2.approx.ftz.f32 %f_s{ni}_1, %f_s{ni}_1; add.f32 %f_s0, %f_s0, %f_s{ni}_1;")
        e.emit(f"    sub.f32 %f_s{ni}_2, %f_s{ni}_2, %f_m1; ex2.approx.ftz.f32 %f_s{ni}_2, %f_s{ni}_2; add.f32 %f_s1, %f_s1, %f_s{ni}_2;")
        e.emit(f"    sub.f32 %f_s{ni}_3, %f_s{ni}_3, %f_m1; ex2.approx.ftz.f32 %f_s{ni}_3, %f_s{ni}_3; add.f32 %f_s1, %f_s1, %f_s{ni}_3;")
    for off in (2, 1):
        e.emit(f"    mov.b32 %r_tmp0, %f_s0; shfl.sync.bfly.b32 %r_tmp1, %r_tmp0, {off}, 31, 0xffffffff; mov.b32 %f_t0, %r_tmp1; add.f32 %f_s0, %f_s0, %f_t0;")
        e.emit(f"    mov.b32 %r_tmp0, %f_s1; shfl.sync.bfly.b32 %r_tmp1, %r_tmp0, {off}, 31, 0xffffffff; mov.b32 %f_t1, %r_tmp1; add.f32 %f_s1, %f_s1, %f_t1;")
    e.emit("    add.f32 %f_l0, %f_l0, %f_s0; add.f32 %f_l1, %f_l1, %f_s1;")

    # 4) O[16, 64] += P[16, 64] @ V[64, 64] using ZERO-SMEM P packing + hardware ldmatrix.x4.trans!
    if acc_f16:
        for di in range(8):
            e.emit(f"    mov.b32 %r_do{di}_0, 0; mov.b32 %r_do{di}_1, 0;")
    for kb in range(4):
        n0, n1 = kb * 2, kb * 2 + 1
        e.emit(f"    cvt.rn.f16.f32 %h0, %f_s{n0}_0; cvt.rn.f16.f32 %h1, %f_s{n0}_1; mov.b32 %r_p0, {{%h0, %h1}};")
        e.emit(f"    cvt.rn.f16.f32 %h0, %f_s{n0}_2; cvt.rn.f16.f32 %h1, %f_s{n0}_3; mov.b32 %r_p1, {{%h0, %h1}};")
        e.emit(f"    cvt.rn.f16.f32 %h0, %f_s{n1}_0; cvt.rn.f16.f32 %h1, %f_s{n1}_1; mov.b32 %r_p2, {{%h0, %h1}};")
        e.emit(f"    cvt.rn.f16.f32 %h0, %f_s{n1}_2; cvt.rn.f16.f32 %h1, %f_s{n1}_3; mov.b32 %r_p3, {{%h0, %h1}};")
        for dp in range(4):
            d0, d1 = dp * 2, dp * 2 + 1
            e.emit(f"    add.u32 %r_tmp0, %r_lv{dp}, %r_srd; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%r_k0, %r_k1, %r_k2, %r_k3}}, [%r_tmp0 + {kb * 2048}];")
            if acc_f16:
                e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%r_do{d0}_0, %r_do{d0}_1}}, {{%r_p0, %r_p1, %r_p2, %r_p3}}, {{%r_k0, %r_k1}}, {{%r_do{d0}_0, %r_do{d0}_1}};")
                e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%r_do{d1}_0, %r_do{d1}_1}}, {{%r_p0, %r_p1, %r_p2, %r_p3}}, {{%r_k2, %r_k3}}, {{%r_do{d1}_0, %r_do{d1}_1}};")
            else:
                e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%f_o{d0}_0, %f_o{d0}_1, %f_o{d0}_2, %f_o{d0}_3}}, {{%r_p0, %r_p1, %r_p2, %r_p3}}, {{%r_k0, %r_k1}}, {{%f_o{d0}_0, %f_o{d0}_1, %f_o{d0}_2, %f_o{d0}_3}};")
                e.emit(f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%f_o{d1}_0, %f_o{d1}_1, %f_o{d1}_2, %f_o{d1}_3}}, {{%r_p0, %r_p1, %r_p2, %r_p3}}, {{%r_k2, %r_k3}}, {{%f_o{d1}_0, %f_o{d1}_1, %f_o{d1}_2, %f_o{d1}_3}};")
    if acc_f16:
        for di in range(8):
            e.emit(f"    mov.b32 {{%h0, %h1}}, %r_do{di}_0; cvt.f32.f16 %f_t0, %h0; cvt.f32.f16 %f_t1, %h1; add.f32 %f_o{di}_0, %f_o{di}_0, %f_t0; add.f32 %f_o{di}_1, %f_o{di}_1, %f_t1;")
            e.emit(f"    mov.b32 {{%h0, %h1}}, %r_do{di}_1; cvt.f32.f16 %f_t0, %h0; cvt.f32.f16 %f_t1, %h1; add.f32 %f_o{di}_2, %f_o{di}_2, %f_t0; add.f32 %f_o{di}_3, %f_o{di}_3, %f_t1;")

    e.emit("""    xor.b32 %r_srd, %r_srd, 16384; xor.b32 %r_swr, %r_swr, 16384;
    add.u32 %r_j, %r_j, 1;
    bra L_FA_LOOP;

L_FA_DONE:
    // Normalize O by 1 / l and write directly to Out[batch, row, head*64 + d] FP16 (stride = 768*2 = 1536 B)!
    rcp.approx.ftz.f32 %f_l0, %f_l0; rcp.approx.ftz.f32 %f_l1, %f_l1;
    mul.lo.u32 %r_tmp0, %r_batch, %r_n_pad; add.u32 %r_row, %r_tmp0, %r_bm;
    shl.b32 %r_tmp1, %r_warp, 4; add.u32 %r_row, %r_row, %r_tmp1; add.u32 %r_row, %r_row, %r_gid;
    shl.b32 %r_col, %r_head, 6; shl.b32 %r_tmp1, %r_tid4, 1; add.u32 %r_col, %r_col, %r_tmp1;
    mul.wide.u32 %rd_tmp0, %r_row, 1536; mul.wide.u32 %rd_tmp1, %r_col, 2; add.u64 %rd_tmp0, %rd_Out, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;""")
    for di in range(8):
        e.emit(f"    mul.f32 %f_o{di}_0, %f_o{di}_0, %f_l0; mul.f32 %f_o{di}_1, %f_o{di}_1, %f_l0; cvt.rn.f16.f32 %h0, %f_o{di}_0; cvt.rn.f16.f32 %h1, %f_o{di}_1; mov.b32 %r_out_u32, {{%h0, %h1}}; st.global.u32 [%rd_tmp0 + {di * 16}], %r_out_u32;")
        e.emit(f"    mul.f32 %f_o{di}_2, %f_o{di}_2, %f_l1; mul.f32 %f_o{di}_3, %f_o{di}_3, %f_l1; cvt.rn.f16.f32 %h0, %f_o{di}_2; cvt.rn.f16.f32 %h1, %f_o{di}_3; mov.b32 %r_out_u32, {{%h0, %h1}}; st.global.u32 [%rd_tmp0 + {8 * 1536 + di * 16}], %r_out_u32;")
    e.emit("    ret;\n}\n")


def emit_vit_layernorm_and_prepend(e: PtxEmitter):
    """1-Pass 32-lane Warp-Fused LayerNorm(768, eps=1e-6) + Prepend [cls, reg0..3] + PosEmbed!"""
    # 1. LayerNorm(768, eps=1e-6): 8 warps/CTA (256 thr), 1 warp = 1 row (24 FP16/lane = 3 x v4.u32!)
    e.emit(""".visible .entry aasm_vit_layernorm_f16(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_gamma,
    .param .u64 p_beta,
    .param .u32 p_rows,
    .param .u32 p_out_f32
)
.maxntid 256, 1, 1
{
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_row, %r_rows, %r_out_f32, %r_tmp0;
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3;
    .reg .u64 %rd_in, %rd_out, %rd_g, %rd_b, %rd_p, %rd_q, %rd_tmp0, %rd_tmp1;
    .reg .f32 %f_sum, %f_sq, %f_mean, %f_rstd, %f_t0, %f_g0, %f_g1, %f_b0, %f_b1;
    .reg .b16 %h0, %h1;
    .reg .pred %p0, %p_f32;""")
    for i in range(24):
        e.emit(f"    .reg .f32 %f_x{i};")
    e.emit("""
    ld.param.u64 %rd_in, [p_in]; ld.param.u64 %rd_out, [p_out];
    ld.param.u64 %rd_g, [p_gamma]; ld.param.u64 %rd_b, [p_beta];
    ld.param.u32 %r_rows, [p_rows]; ld.param.u32 %r_out_f32, [p_out_f32];
    mov.u32 %r_tid, %tid.x; shr.u32 %r_warp, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;
    mov.u32 %r_tmp0, %ctaid.x; shl.b32 %r_tmp0, %r_tmp0, 3; add.u32 %r_row, %r_tmp0, %r_warp;
    setp.ge.u32 %p0, %r_row, %r_rows; @%p0 bra L_LN_END;
    setp.ne.u32 %p_f32, %r_out_f32, 0;
    mul.wide.u32 %rd_tmp0, %r_row, 1536; shl.b32 %r_tmp0, %r_lane, 4; cvt.u64.u32 %rd_tmp1, %r_tmp0;
    add.u64 %rd_p, %rd_in, %rd_tmp0; add.u64 %rd_p, %rd_p, %rd_tmp1;
    mov.f32 %f_sum, 0f00000000; mov.f32 %f_sq, 0f00000000;""")
    for g in range(3):
        b0 = g * 8
        e.emit(f"    ld.global.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_p + {g * 512}];")
        for k in range(4):
            e.emit(f"    mov.b32 {{%h0, %h1}}, %r_a{k}; cvt.f32.f16 %f_x{b0+2*k}, %h0; cvt.f32.f16 %f_x{b0+2*k+1}, %h1;")
            e.emit(f"    add.f32 %f_sum, %f_sum, %f_x{b0+2*k}; add.f32 %f_sum, %f_sum, %f_x{b0+2*k+1};")
            e.emit(f"    fma.rn.f32 %f_sq, %f_x{b0+2*k}, %f_x{b0+2*k}, %f_sq; fma.rn.f32 %f_sq, %f_x{b0+2*k+1}, %f_x{b0+2*k+1}, %f_sq;")
    for off in (16, 8, 4, 2, 1):
        e.emit(f"    mov.b32 %r_a0, %f_sum; shfl.sync.bfly.b32 %r_a1, %r_a0, {off}, 31, 0xffffffff; mov.b32 %f_t0, %r_a1; add.f32 %f_sum, %f_sum, %f_t0;")
        e.emit(f"    mov.b32 %r_a0, %f_sq;  shfl.sync.bfly.b32 %r_a1, %r_a0, {off}, 31, 0xffffffff; mov.b32 %f_t0, %r_a1; add.f32 %f_sq,  %f_sq,  %f_t0;")
    inv768 = f32_hex(1.0 / 768.0)
    eps = f32_hex(1e-6)
    e.emit(f"""    mul.f32 %f_mean, %f_sum, {inv768};
    mul.f32 %f_sq, %f_sq, {inv768};
    neg.f32 %f_t0, %f_mean; fma.rn.f32 %f_sq, %f_t0, %f_mean, %f_sq;
    max.f32 %f_sq, %f_sq, 0f00000000; add.f32 %f_sq, %f_sq, {eps}; rsqrt.approx.f32 %f_rstd, %f_sq;
    shl.b32 %r_tmp0, %r_lane, 5; cvt.u64.u32 %rd_tmp1, %r_tmp0;
    add.u64 %rd_g, %rd_g, %rd_tmp1; add.u64 %rd_b, %rd_b, %rd_tmp1;""")
    for g in range(3):
        b0 = g * 8
        for k in range(4):
            off_gb = g * 1024 + k * 8
            e.emit(f"    ld.global.nc.v2.f32 {{%f_g0, %f_g1}}, [%rd_g + {off_gb}]; ld.global.nc.v2.f32 {{%f_b0, %f_b1}}, [%rd_b + {off_gb}];")
            e.emit(f"    sub.f32 %f_x{b0+2*k}, %f_x{b0+2*k}, %f_mean; mul.f32 %f_x{b0+2*k}, %f_x{b0+2*k}, %f_rstd; fma.rn.f32 %f_x{b0+2*k}, %f_x{b0+2*k}, %f_g0, %f_b0;")
            e.emit(f"    sub.f32 %f_x{b0+2*k+1}, %f_x{b0+2*k+1}, %f_mean; mul.f32 %f_x{b0+2*k+1}, %f_x{b0+2*k+1}, %f_rstd; fma.rn.f32 %f_x{b0+2*k+1}, %f_x{b0+2*k+1}, %f_g1, %f_b1;")
    e.emit("    @%p_f32 bra L_LN_F32;")
    e.emit("    mul.wide.u32 %rd_tmp0, %r_row, 1536; shl.b32 %r_tmp0, %r_lane, 4; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_q, %rd_out, %rd_tmp0; add.u64 %rd_q, %rd_q, %rd_tmp1;")
    for g in range(3):
        b0 = g * 8
        for k in range(4):
            e.emit(f"    cvt.rn.f16.f32 %h0, %f_x{b0+2*k}; cvt.rn.f16.f32 %h1, %f_x{b0+2*k+1}; mov.b32 %r_a{k}, {{%h0, %h1}};")
        e.emit(f"    st.global.v4.u32 [%rd_q + {g * 512}], {{%r_a0, %r_a1, %r_a2, %r_a3}};")
    e.emit("    bra L_LN_END;\nL_LN_F32:")
    e.emit("    mul.wide.u32 %rd_tmp0, %r_row, 3072; shl.b32 %r_tmp0, %r_lane, 5; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_q, %rd_out, %rd_tmp0; add.u64 %rd_q, %rd_q, %rd_tmp1;")
    for g in range(3):
        b0 = g * 8
        e.emit(f"    st.global.v4.f32 [%rd_q + {g * 1024 + 0}],  {{%f_x{b0+0}, %f_x{b0+1}, %f_x{b0+2}, %f_x{b0+3}}};")
        e.emit(f"    st.global.v4.f32 [%rd_q + {g * 1024 + 16}], {{%f_x{b0+4}, %f_x{b0+5}, %f_x{b0+6}, %f_x{b0+7}}};")
    e.emit("L_LN_END:\n    ret;\n}\n")

    # 2. Prepend [cls(1), reg(4)] + add pos_embed to patch_out[B, 1408, 768] -> x_res[B, 1408, 768] f16!
    #    Grid: (1408, B, 1), Block: (256, 1, 1) -> each thread handles 3 cols (col = tid, tid+256, tid+512)!
    e.emit(""".visible .entry aasm_vit_prepend_pos(
    .param .u64 p_patch_out,
    .param .u64 p_cls_reg,
    .param .u64 p_pos_emb,
    .param .u64 p_x_res,
    .param .u32 p_n_pad
)
.maxntid 256, 1, 1
{
    .reg .u32 %r_tid, %r_tok, %r_b, %r_n_pad, %r_tmp0, %r_pidx;
    .reg .u64 %rd_po, %rd_cr, %rd_pe, %rd_xr, %rd_src, %rd_dst, %rd_tmp0, %rd_tmp1;
    .reg .f32 %f0, %f1;
    .reg .b16 %h0;
    .reg .pred %p0;
    ld.param.u64 %rd_po, [p_patch_out]; ld.param.u64 %rd_cr, [p_cls_reg];
    ld.param.u64 %rd_pe, [p_pos_emb]; ld.param.u64 %rd_xr, [p_x_res];
    ld.param.u32 %r_n_pad, [p_n_pad];
    mov.u32 %r_tid, %tid.x; mov.u32 %r_tok, %ctaid.x; mov.u32 %r_b, %ctaid.y;
    mul.lo.u32 %r_tmp0, %r_b, %r_n_pad; add.u32 %r_tmp0, %r_tmp0, %r_tok;
    mul.wide.u32 %rd_dst, %r_tmp0, 1536; add.u64 %rd_dst, %rd_xr, %rd_dst;
    setp.ge.u32 %p0, %r_tok, 1374; @%p0 bra L_PP_ZERO;
    setp.lt.u32 %p0, %r_tok, 5; @%p0 bra L_PP_PREF;
    // Patch token: patch_idx = tok - 5 (0..1368)
    sub.u32 %r_pidx, %r_tok, 5;
    mul.lo.u32 %r_tmp0, %r_b, %r_n_pad; add.u32 %r_tmp0, %r_tmp0, %r_pidx;
    mul.wide.u32 %rd_src, %r_tmp0, 1536; add.u64 %rd_src, %rd_po, %rd_src;
    mul.wide.u32 %rd_tmp0, %r_pidx, 3072; add.u64 %rd_pe, %rd_pe, %rd_tmp0;""")
    for c_off in (0, 256, 512):
        e.emit(f"    add.u32 %r_tmp0, %r_tid, {c_off}; mul.wide.u32 %rd_tmp0, %r_tmp0, 2; mul.wide.u32 %rd_tmp1, %r_tmp0, 4;")
        e.emit("    add.u64 %rd_tmp0, %rd_src, %rd_tmp0; ld.global.b16 %h0, [%rd_tmp0]; cvt.f32.f16 %f0, %h0;")
        e.emit("    add.u64 %rd_tmp1, %rd_pe, %rd_tmp1; ld.global.nc.f32 %f1, [%rd_tmp1]; add.f32 %f0, %f0, %f1; cvt.rn.f16.f32 %h0, %f0;")
        e.emit("    mul.wide.u32 %rd_tmp0, %r_tmp0, 2; add.u64 %rd_tmp0, %rd_dst, %rd_tmp0; st.global.b16 [%rd_tmp0], %h0;")
    e.emit("    ret;\nL_PP_PREF:\n    mul.wide.u32 %rd_src, %r_tok, 3072; add.u64 %rd_src, %rd_cr, %rd_src;")
    for c_off in (0, 256, 512):
        e.emit(f"    add.u32 %r_tmp0, %r_tid, {c_off}; mul.wide.u32 %rd_tmp1, %r_tmp0, 4; add.u64 %rd_tmp1, %rd_src, %rd_tmp1; ld.global.nc.f32 %f0, [%rd_tmp1]; cvt.rn.f16.f32 %h0, %f0;")
        e.emit("    mul.wide.u32 %rd_tmp0, %r_tmp0, 2; add.u64 %rd_tmp0, %rd_dst, %rd_tmp0; st.global.b16 [%rd_tmp0], %h0;")
    e.emit("    ret;\nL_PP_ZERO:\n    mov.b16 %h0, 0;")
    for c_off in (0, 256, 512):
        e.emit(f"    add.u32 %r_tmp0, %r_tid, {c_off}; mul.wide.u32 %rd_tmp0, %r_tmp0, 2; add.u64 %rd_tmp0, %rd_dst, %rd_tmp0; st.global.b16 [%rd_tmp0], %h0;")
    e.emit("    ret;\n}\n")


def _ptx_version_for_arch(arch: str) -> str:
    a = arch.lower().strip()
    if a.startswith("sm_120") or a.startswith("sm_100") or a.startswith("sm_101"):
        return "8.7"
    if a.startswith("sm_90"):
        return "8.4"
    return "8.0"


def generate_dinov2_ptx(acc_f16: bool = False, bn: int = 64, arch: str = "sm_86") -> str:
    e = PtxEmitter()
    ptx_ver = _ptx_version_for_arch(arch)
    lane = "HMMA.F16 Peak Tensor-Core Contract-Fork" if acc_f16 else "Strict FP32-Accumulate Parity"
    e.emit(f""".version {ptx_ver}
.target {arch}
.address_size 64

// =============================================================================
// anything-assembly (aasm-vit) -- Whole-Model Vision Transformer DINOv2-ViT-B/14
// Target: {arch} | Lane: {lane} | Tile: 128x{bn}x32 (3-Stage cp.async)
// 100% Pure PTX: XOR-Swizzled ldmatrix+mma.sync + Fused QKV/GELU/LS+Res
// + Pure-PTX mma.sync FlashAttention-2 + 1-Pass Warp LayerNorm!
// =============================================================================
""")
    emit_vit_gemm_kernel(e, "aasm_vit_gemm_plain", "plain", acc_f16=acc_f16, bn=bn)
    emit_vit_gemm_kernel(e, "aasm_vit_gemm_qkv", "qkv", acc_f16=acc_f16, bn=bn)
    emit_vit_gemm_kernel(e, "aasm_vit_gemm_fc1_gelu", "fc1_gelu", acc_f16=acc_f16, bn=bn)
    emit_vit_gemm_kernel(e, "aasm_vit_gemm_ls_res", "ls_res", acc_f16=acc_f16, bn=bn)
    emit_vit_flash_attn_kernel(e, acc_f16=acc_f16)
    emit_vit_layernorm_and_prepend(e)
    return e.text()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", default="f32", choices=["f32", "f16"])
    ap.add_argument("--bn", type=int, default=64, choices=[64, 128])
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("-o", "--out", default="/tmp/aasm_dinov2.ptx")
    args = ap.parse_args()
    ptx = generate_dinov2_ptx(acc_f16=(args.acc == "f16"), bn=args.bn, arch=args.arch)
    with open(args.out, "w") as f:
        f.write(ptx)
    print(f"Generated {args.out} (arch={args.arch}, acc={args.acc}, bn={args.bn}): {len(ptx.splitlines())} lines ({len(ptx)} bytes)")


if __name__ == "__main__":
    main()
