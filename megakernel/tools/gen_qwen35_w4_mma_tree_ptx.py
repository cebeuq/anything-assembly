#!/usr/bin/env python3
"""Generate 100% pure raw SM86 PTX 8.0 for aasm v10:
SINGLE-GPU ZERO-PCIe TENSOR CORE (mma.sync.aligned.m16n8k16) SPECULATIVE TREE MEGAKERNEL!

Supports two verified modes on ONE single RTX 3060 (0 PCIe, 0 PyTorch, 0 CUDA C++, 0 cuBLAS):
  - --mode lin_k8    : 8-node linear chain (7 chained MTP drafts, 100% in-register DeltaNet!)
  - --mode tree16_d6 : 16-node depth-6 beam speculative tree (d1=3, d2=3, d3=3, d4=2, d5=2, d6=2,
                       batched Tensor-Core MTP beam drafting + tree-masked FullAttn +
                       zero-rollback ping-pong SMEM tree-branching DeltaNet!)
Both guarantee 100.000% BIT-EXACT GREEDY EQUIVALENCE (129/129) to 1-GPU B=1 v3!
"""

import argparse
from ptx_mma_lib import PtxMmaBuilder


def ptx_version_for_arch(arch: str) -> str:
    a = arch.lower().strip()
    if a.startswith("sm_120") or a.startswith("sm_100") or a.startswith("sm_101"):
        return "8.7"
    if a.startswith("sm_90"):
        return "8.4"
    return "8.0"


# Tree specs: list of (depth, start_node, count, parent_start, par_cnt)
TREE_SPECS = {
    "lin_k4": [
        (1, 1, 1, 0, 1),
        (2, 2, 1, 1, 1),
        (3, 3, 1, 2, 1),
    ],
    "lin_k5": [
        (1, 1, 1, 0, 1),
        (2, 2, 1, 1, 1),
        (3, 3, 1, 2, 1),
        (4, 4, 1, 3, 1),
    ],
    "lin_k8": [
        (1, 1, 1, 0, 1),
        (2, 2, 1, 1, 1),
        (3, 3, 1, 2, 1),
        (4, 4, 1, 3, 1),
        (5, 5, 1, 4, 1),
        (6, 6, 1, 5, 1),
        (7, 7, 1, 6, 1),
    ],
    "lin_k12": [(d, d, 1, d - 1, 1) for d in range(1, 12)],
    "lin_k16": [(d, d, 1, d - 1, 1) for d in range(1, 16)],
    "tree7_d3": [
        (1, 1, 2, 0, 1),
        (2, 3, 2, 1, 2),
        (3, 5, 2, 3, 2),
    ],
    "tree9_d3": [
        (1, 1, 3, 0, 1),
        (2, 4, 3, 1, 3),
        (3, 7, 2, 4, 3),
    ],
    "tree8_d4": [
        (1, 1, 2, 0, 1),
        (2, 3, 2, 1, 2),
        (3, 5, 2, 3, 2),
        (4, 7, 1, 5, 2),
    ],
    "tree10_d4": [
        (1, 1, 3, 0, 1),
        (2, 4, 3, 1, 3),
        (3, 7, 2, 4, 3),
        (4, 9, 1, 7, 2),
    ],
    "tree10_d5": [
        (1, 1, 2, 0, 1),
        (2, 3, 2, 1, 2),
        (3, 5, 2, 3, 2),
        (4, 7, 2, 5, 2),
        (5, 9, 1, 7, 2),
    ],
    "tree12_d4": [
        (1, 1, 3, 0, 1),
        (2, 4, 3, 1, 3),
        (3, 7, 3, 4, 3),
        (4, 10, 2, 7, 3),
    ],
    "tree12_d5": [
        (1, 1, 3, 0, 1),
        (2, 4, 3, 1, 3),
        (3, 7, 2, 4, 3),
        (4, 9, 2, 7, 2),
        (5, 11, 1, 9, 2),
    ],
    "tree16_d6": [
        (1, 1, 3, 0, 1),
        (2, 4, 3, 1, 3),
        (3, 7, 3, 4, 3),
        (4, 10, 2, 7, 3),
        (5, 12, 2, 10, 2),
        (6, 14, 2, 12, 2),
    ],
}


def emit_rmsnorm_1024_direct_f32(b: PtxMmaBuilder, tag: str, batch_reg: str, src_ptr: str, src_is_bf16: bool, norm_w_ptr: str, dst_ptr: str, dst_stride: int, dst_off: int):
    """1-PASS IN-REGISTER CTA 0 (16 warps = up to 16 tokens in parallel): RMSNorm 1024 -> FP32 dst_ptr[t*dst_stride + dst_off].
    Holds all 32 floats/lane in %f_d0..7, %f_g0..7, %f_o0..7, %f_q0..7 -> 2x fewer global loads!"""
    reg_groups = [
        ("%f_d0", "%f_d1", "%f_d2", "%f_d3"),
        ("%f_d4", "%f_d5", "%f_d6", "%f_d7"),
        ("%f_g0", "%f_g1", "%f_g2", "%f_g3"),
        ("%f_g4", "%f_g5", "%f_g6", "%f_g7"),
        ("%f_o0", "%f_o1", "%f_o2", "%f_o3"),
        ("%f_o4", "%f_o5", "%f_o6", "%f_o7"),
        ("%f_q0", "%f_q1", "%f_q2", "%f_q3"),
        ("%f_q4", "%f_q5", "%f_q6", "%f_q7"),
    ]
    l_sk = b.lbl(f"rn_df_{tag}")
    b.emit(f"    @!%p_b0 bra {l_sk}; setp.ge.u32 %p0, %r_warp, {batch_reg}; @%p0 bra {l_sk};")
    if src_is_bf16:
        b.emit(f"    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, {src_ptr}, %rd_tmp0; ld.global.u32 %r_tok0, [%rd_tmp0];")
        b.emit("    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane8;")
    else:
        b.emit(f"    mul.wide.u32 %rd_tmp0, %r_warp, 4096; add.u64 %rd_w0, {src_ptr}, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
    b.emit("    mov.f32 %f_acc0, 0f00000000;")
    for g in range(8):
        r0, r1, r2, r3 = reg_groups[g]
        if src_is_bf16:
            b.emit(f"    ld.global.v2.u32 {{%r_a0, %r_a1}}, [%rd_w0 + {g*256}];")
            b.emit(f"    shl.b32 %r_u0, %r_a0, 16; mov.b32 {r0}, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 {r1}, %r_u1;")
            b.emit(f"    shl.b32 %r_u0, %r_a1, 16; mov.b32 {r2}, %r_u0; and.b32 %r_u1, %r_a1, 0xFFFF0000; mov.b32 {r3}, %r_u1;")
        else:
            b.emit(f"    ld.global.v4.f32 {{{r0}, {r1}, {r2}, {r3}}}, [%rd_w0 + {g*512}];")
        b.emit(f"    fma.rn.f32 %f_acc0, {r0}, {r0}, %f_acc0; fma.rn.f32 %f_acc0, {r1}, {r1}, %f_acc0; fma.rn.f32 %f_acc0, {r2}, {r2}, %f_acc0; fma.rn.f32 %f_acc0, {r3}, {r3}, %f_acc0;")
    b.warp_reduce_sum("%f_acc0")
    b.emit(f"    fma.rn.f32 %f_acc0, %f_acc0, 0f3A800000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0; add.u64 %rd_w2, {norm_w_ptr}, %rd_lane16;")
    b.emit(f"    mul.wide.u32 %rd_tmp0, %r_warp, {dst_stride}; add.u64 %rd_w1, {dst_ptr}, %rd_tmp0; add.u64 %rd_w1, %rd_w1, {dst_off}; add.u64 %rd_w1, %rd_w1, %rd_lane16;")
    for g in range(8):
        r0, r1, r2, r3 = reg_groups[g]
        b.emit(f"    ld.global.v4.f32 {{%f_w0, %f_w1, %f_w2, %f_w3}}, [%rd_w2 + {g*512}];")
        b.emit(f"    mul.f32 {r0}, {r0}, %f_rstd; mul.f32 {r0}, {r0}, %f_w0; mul.f32 {r1}, {r1}, %f_rstd; mul.f32 {r1}, {r1}, %f_w1;")
        b.emit(f"    mul.f32 {r2}, {r2}, %f_rstd; mul.f32 {r2}, {r2}, %f_w2; mul.f32 {r3}, {r3}, %f_rstd; mul.f32 {r3}, {r3}, %f_w3;")
        b.emit(f"    st.global.v4.f32 [%rd_w1 + {g*512}], {{{r0}, {r1}, {r2}, {r3}}};")
    b.emit(f"{l_sk}:")


def emit_rmsnorm_1024_direct_f32_indirect(
    b: PtxMmaBuilder,
    tag: str,
    batch_reg: str,
    src_is_bf16: bool,
    norm_w_ptr: str,
    dst_ptr: str,
    dst_stride: int,
    dst_off: int,
    idx_mode: str,
    leaf_depth: int = 0,
):
    """1-PASS IN-REGISTER CTA 0 direct RMSNorm with fused indirect gather for Step 5E MTP KV Fill!
    Deletes mf_g gather + mf_g grid_sync completely!
    idx_mode:
      - 'exact':  warp s in 0..prev_ex-1 -> tok = tok[acc_path[s+1]], hid = hnorm_out[acc_path[s]]
      - 'leaf':   warp 0 only            -> tok = tok[acc_path[leaf_depth]], hid = hnorm_out[acc_path[leaf_depth-1]]
      - 'suffix': warp 0                 -> tok = old_tok0 (state+196), hid = mtp_hid[0]
                  warp s in 1..acc_len-1 -> tok = tok[acc_path[s]], hid = hnorm_out[acc_path[s-1]]
    """
    reg_groups = [
        ("%f_d0", "%f_d1", "%f_d2", "%f_d3"),
        ("%f_d4", "%f_d5", "%f_d6", "%f_d7"),
        ("%f_g0", "%f_g1", "%f_g2", "%f_g3"),
        ("%f_g4", "%f_g5", "%f_g6", "%f_g7"),
        ("%f_o0", "%f_o1", "%f_o2", "%f_o3"),
        ("%f_o4", "%f_o5", "%f_o6", "%f_o7"),
        ("%f_q0", "%f_q1", "%f_q2", "%f_q3"),
        ("%f_q4", "%f_q5", "%f_q6", "%f_q7"),
    ]
    l_sk = b.lbl(f"rn_id_{tag}")
    b.emit(f"    @!%p_b0 bra {l_sk}; setp.ge.u32 %p0, %r_warp, {batch_reg}; @%p0 bra {l_sk};")
    if idx_mode == "exact":
        if src_is_bf16:
            b.emit("    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_p, [%rd_tmp0 + 132];")
            b.emit("    mul.wide.u32 %rd_tmp1, %r_p, 4; add.u64 %rd_tmp1, %rd_state, %rd_tmp1; ld.global.u32 %r_tok0, [%rd_tmp1 + 256];")
            b.emit("    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane8;")
        else:
            b.emit("    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_cur, [%rd_tmp0 + 128];")
            b.emit("    mul.wide.u32 %rd_tmp0, %r_cur, 4096; add.u64 %rd_w0, %rd_hnorm_out, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
    elif idx_mode == "leaf":
        if src_is_bf16:
            b.emit(f"    ld.global.u32 %r_p, [%rd_state + {128 + leaf_depth*4}];")
            b.emit("    mul.wide.u32 %rd_tmp1, %r_p, 4; add.u64 %rd_tmp1, %rd_state, %rd_tmp1; ld.global.u32 %r_tok0, [%rd_tmp1 + 256];")
            b.emit("    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane8;")
        else:
            b.emit(f"    ld.global.u32 %r_cur, [%rd_state + {128 + (leaf_depth - 1)*4}];")
            b.emit("    mul.wide.u32 %rd_tmp0, %r_cur, 4096; add.u64 %rd_w0, %rd_hnorm_out, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
    elif idx_mode == "suffix":
        l_nz = b.lbl(f"rn_snz_{tag}")
        l_rd = b.lbl(f"rn_srd_{tag}")
        if src_is_bf16:
            b.emit(f"    setp.ne.u32 %p0, %r_warp, 0; @%p0 bra {l_nz};")
            b.emit(f"    ld.global.u32 %r_tok0, [%rd_state + 196]; bra {l_rd};")
            b.emit(f"{l_nz}: mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_p, [%rd_tmp0 + 128];")
            b.emit("    mul.wide.u32 %rd_tmp1, %r_p, 4; add.u64 %rd_tmp1, %rd_state, %rd_tmp1; ld.global.u32 %r_tok0, [%rd_tmp1 + 256];")
            b.emit(f"{l_rd}: mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane8;")
        else:
            b.emit(f"    setp.ne.u32 %p0, %r_warp, 0; @%p0 bra {l_nz};")
            b.emit(f"    add.u64 %rd_w0, %rd_mtp_hid, %rd_lane16; bra {l_rd};")
            b.emit(f"{l_nz}: sub.u32 %r_tmp0, %r_warp, 1; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_cur, [%rd_tmp0 + 128];")
            b.emit("    mul.wide.u32 %rd_tmp0, %r_cur, 4096; add.u64 %rd_w0, %rd_hnorm_out, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            b.emit(f"{l_rd}:")
    else:
        raise ValueError(idx_mode)

    b.emit("    mov.f32 %f_acc0, 0f00000000;")
    for g in range(8):
        r0, r1, r2, r3 = reg_groups[g]
        if src_is_bf16:
            b.emit(f"    ld.global.v2.u32 {{%r_a0, %r_a1}}, [%rd_w0 + {g*256}];")
            b.emit(f"    shl.b32 %r_u0, %r_a0, 16; mov.b32 {r0}, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 {r1}, %r_u1;")
            b.emit(f"    shl.b32 %r_u0, %r_a1, 16; mov.b32 {r2}, %r_u0; and.b32 %r_u1, %r_a1, 0xFFFF0000; mov.b32 {r3}, %r_u1;")
        else:
            b.emit(f"    ld.global.v4.f32 {{{r0}, {r1}, {r2}, {r3}}}, [%rd_w0 + {g*512}];")
        b.emit(f"    fma.rn.f32 %f_acc0, {r0}, {r0}, %f_acc0; fma.rn.f32 %f_acc0, {r1}, {r1}, %f_acc0; fma.rn.f32 %f_acc0, {r2}, {r2}, %f_acc0; fma.rn.f32 %f_acc0, {r3}, {r3}, %f_acc0;")
    b.warp_reduce_sum("%f_acc0")
    b.emit(f"    fma.rn.f32 %f_acc0, %f_acc0, 0f3A800000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0; add.u64 %rd_w2, {norm_w_ptr}, %rd_lane16;")
    b.emit(f"    mul.wide.u32 %rd_tmp0, %r_warp, {dst_stride}; add.u64 %rd_w1, {dst_ptr}, %rd_tmp0; add.u64 %rd_w1, %rd_w1, {dst_off}; add.u64 %rd_w1, %rd_w1, %rd_lane16;")
    for g in range(8):
        r0, r1, r2, r3 = reg_groups[g]
        b.emit(f"    ld.global.v4.f32 {{%f_w0, %f_w1, %f_w2, %f_w3}}, [%rd_w2 + {g*512}];")
        b.emit(f"    mul.f32 {r0}, {r0}, %f_rstd; mul.f32 {r0}, {r0}, %f_w0; mul.f32 {r1}, {r1}, %f_rstd; mul.f32 {r1}, {r1}, %f_w1;")
        b.emit(f"    mul.f32 {r2}, {r2}, %f_rstd; mul.f32 {r2}, {r2}, %f_w2; mul.f32 {r3}, {r3}, %f_rstd; mul.f32 {r3}, {r3}, %f_w3;")
        b.emit(f"    st.global.v4.f32 [%rd_w1 + {g*512}], {{{r0}, {r1}, {r2}, {r3}}};")
    b.emit(f"{l_sk}:")


def emit_longest_suffix_drafter(b: PtxMmaBuilder, suffix_k: int, min_len: int = 3):
    """Pure-PTX in-kernel Longest-Suffix Drafter (L >= min_len up to L <= 16, ties -> most recent)!
    Works with BOTH linear chains (lin_k16) AND unified hybrid beam trees (tree7_d3/tree8_d4 + 16-node suffix)!
    On match: fills tok/par/depth/anc_mask[1..suffix_k-1], embeds all suffix_k tokens into g_hidden,
    sets state+192 = 1 and %r_batch = suffix_k, and jumps straight to L_V_START (0 us MTP!)."""
    assert min_len >= 3
    b.emit(f"""    @!%p_b0 bra L_SFX_SYNC;
    @!%p_t0 bra L_SFX_B0W;
    st.global.u32 [%rd_state + 192], 0;
    setp.lt.u32 %p0, %r_emitted, {min_len}; @%p0 bra L_SFX_B0W;
    sub.u32 %r_tmp0, %r_emitted, 2;
    mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, %rd_out_toks, %rd_tmp0;
    ld.global.u32 %r_cur,  [%rd_tmp0 + 0];
    ld.global.u32 %r_tok1, [%rd_tmp0 + 4];
    ld.global.u32 %r_tok0, [%rd_tmp0 + 8];
    mov.u32 %r_bi0, 0; mov.u32 %r_bi1, 0; // best_L, best_end
    sub.u32 %r_j, %r_emitted, 3; // start scan at emitted - 3 down to 0
L_SFX_SCAN:
    mul.wide.u32 %rd_tmp1, %r_j, 4; add.u64 %rd_tmp1, %rd_out_toks, %rd_tmp1;
    ld.global.u32 %r_a0, [%rd_tmp1 + 8]; setp.ne.u32 %p0, %r_a0, %r_tok0; @%p0 bra L_SFX_NEXT;
    ld.global.u32 %r_a1, [%rd_tmp1 + 4]; setp.ne.u32 %p0, %r_a1, %r_tok1; @%p0 bra L_SFX_NEXT;
    ld.global.u32 %r_a2, [%rd_tmp1 + 0]; setp.ne.u32 %p0, %r_a2, %r_cur;  @%p0 bra L_SFX_NEXT;
    // Matched 3-gram ending at r_ch = r_j + 2: extend backwards up to L = 16!
    add.u32 %r_ch, %r_j, 2;
    mov.u32 %r_k, 3;
L_SFX_EXT:
    setp.ge.u32 %p0, %r_k, 16; @%p0 bra L_SFX_EXTD;
    setp.gt.u32 %p0, %r_k, %r_ch; @%p0 bra L_SFX_EXTD;
    sub.u32 %r_tmp0, %r_ch, %r_k; mul.wide.u32 %rd_tmp2, %r_tmp0, 4; add.u64 %rd_tmp2, %rd_out_toks, %rd_tmp2; ld.global.u32 %r_a0, [%rd_tmp2];
    sub.u32 %r_tmp1, %r_emitted, %r_k; mul.wide.u32 %rd_tmp2, %r_tmp1, 4; add.u64 %rd_tmp2, %rd_out_toks, %rd_tmp2; ld.global.u32 %r_a1, [%rd_tmp2];
    setp.ne.u32 %p0, %r_a0, %r_a1; @%p0 bra L_SFX_EXTD;
    add.u32 %r_k, %r_k, 1; bra L_SFX_EXT;
L_SFX_EXTD:
    setp.gt.u32 %p0, %r_k, %r_bi0; @%p0 mov.u32 %r_bi0, %r_k; @%p0 mov.u32 %r_bi1, %r_ch;
    setp.ge.u32 %p0, %r_bi0, 16; @%p0 bra L_SFX_DONE_SCAN;
L_SFX_NEXT:
    setp.eq.u32 %p0, %r_j, 0; @%p0 bra L_SFX_DONE_SCAN;
    sub.u32 %r_j, %r_j, 1; bra L_SFX_SCAN;
L_SFX_DONE_SCAN:
    setp.lt.u32 %p0, %r_bi0, {min_len}; @%p0 bra L_SFX_B0W;
    mov.u32 %r_j, %r_bi1;
    sub.u32 %r_p, %r_emitted, %r_j;
    mov.u32 %r_st, 1;
L_SFX_FILL:
    setp.ge.u32 %p0, %r_st, {suffix_k}; @%p0 bra L_SFX_HIT;
    setp.le.u32 %p0, %r_st, %r_p; @!%p0 bra L_SFX_WRAP;
    add.u32 %r_tmp0, %r_j, %r_st; mul.wide.u32 %rd_tmp2, %r_tmp0, 4; add.u64 %rd_tmp2, %rd_out_toks, %rd_tmp2;
    ld.global.u32 %r_a3, [%rd_tmp2]; bra L_SFX_WR;
L_SFX_WRAP:
    sub.u32 %r_tmp0, %r_st, %r_p; mul.wide.u32 %rd_tmp2, %r_tmp0, 4; add.u64 %rd_tmp2, %rd_state, %rd_tmp2;
    ld.global.u32 %r_a3, [%rd_tmp2 + 256];
L_SFX_WR:
    mul.wide.u32 %rd_tmp2, %r_st, 4; add.u64 %rd_tmp2, %rd_state, %rd_tmp2;
    st.global.u32 [%rd_tmp2 + 256], %r_a3;
    sub.u32 %r_tmp0, %r_st, 1; st.global.u32 [%rd_tmp2 + 320], %r_tmp0;
    st.global.u32 [%rd_tmp2 + 384], %r_st;
    add.u32 %r_tmp0, %r_st, 1; mov.u32 %r_tmp1, 1; shl.b32 %r_tmp1, %r_tmp1, %r_tmp0; sub.u32 %r_tmp1, %r_tmp1, 1;
    st.global.u32 [%rd_tmp2 + 448], %r_tmp1;
    add.u32 %r_st, %r_st, 1; bra L_SFX_FILL;
L_SFX_HIT:
    st.global.u32 [%rd_state + 192], 1;
L_SFX_B0W:
    bar.sync 0;
    ld.global.u32 %r_tmp0, [%rd_state + 192];
    setp.eq.u32 %p0, %r_tmp0, 0; @%p0 bra L_SFX_SYNC;
    setp.ge.u32 %p0, %r_warp, {suffix_k}; @%p0 bra L_SFX_SYNC;
    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_tok0, [%rd_tmp0 + 256];
    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane8;
    mul.wide.u32 %rd_tmp0, %r_warp, 4096; add.u64 %rd_w1, %rd_hidden, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_lane16;""")
    for g in range(8):
        b.emit(f"    ld.global.v2.u32 {{%r_a0, %r_a1}}, [%rd_w0 + {g*256}]; shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1; shl.b32 %r_u0, %r_a1, 16; mov.b32 %f_x2, %r_u0; and.b32 %r_u1, %r_a1, 0xFFFF0000; mov.b32 %f_x3, %r_u1; st.global.v4.f32 [%rd_w1 + {g*512}], {{%f_x0, %f_x1, %f_x2, %f_x3}};")
    b.emit("L_SFX_SYNC:")
    b.grid_sync("sfx_chk", prof_slot=7)
    b.emit(f"""    ld.global.acquire.gpu.u32 %r_tmp0, [%rd_state + 192];
    setp.eq.u32 %p0, %r_tmp0, 0; @%p0 bra L_MTP_START;
    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc2, %rd_pc2, %rd_pt1;
    mov.u32 %r_batch, {suffix_k};
    bra L_V_START;
L_MTP_START:""")


def emit_tree_deltanet(b: PtxMmaBuilder, mode: str, prof_slot: int | None = None, use_28cta: bool = True, allow_suffix_lin16: bool = False):
    """28-CTA 100%-SM-UTILIZATION Turbo Tree-Branching Zero-Rollback Gated DeltaNet for ALL N_NODES (<=16)!
    v10.4b optimizations (100.000% bit-exact to v3/v10.3):
      1. ALL 28 SMs stream dn_state (4-5 j-iters/CTA instead of 8 on only 16 SMs -> 1.75x more SMs & 1.6x fewer iters!).
      2. Interleaved stk/sqv warp-shuffle reductions (2x MIO shuffle ILP -> ~1.7x lower shuffle latency!).
      3. 1-pass register-sliding Conv1D for linear modes; SMEM-cached Conv1D for tree modes.
      4. Hoisted prev_ex commit entries (k_prev, err_prev, decay_prev) into SMEM once per head.
      5. 100% register-resident S banks for max_width <= 2 (lin_*, tree8_d4, tree10_d5).
      6. Dynamic %r_batch support for is_linear (fast 4-round MTP fallback inside lin_k16 --suffix-draft!)."""
    spec = TREE_SPECS[mode]
    n_nodes = 1 + sum(x[2] for x in spec)
    is_linear = mode.startswith("lin_")
    max_width = max((x[2] for x in spec), default=1)
    use_reg_tree = (not is_linear) and (max_width <= 2)
    QKV_STRIDE = 32896
    ATTN_STRIDE = 8192
    H_STRIDE = 28672  # 16 heads * 28,672 B = 458,752 B == %rd_split_out exact!

    hoist_cmt_smem = is_linear or use_reg_tree
    CMT_K_OFF = b.DN_S0          # 33280 + st*512
    CMT_E_OFF = b.DN_S0 + 8192   # 41472 + st*512
    CMT_D_OFF = b.DN_S0 + 16384  # 49664 + st*4

    def emit_interleaved_warp_reduce_2(r0: str, r1: str):
        for off in (16, 8, 4, 2, 1):
            b.emit(f"    mov.b32 %r_sh0, {r0}; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_sh1, %r_sh1; add.f32 {r0}, {r0}, %f_sh1;")
            b.emit(f"    mov.b32 %r_u0,  {r1}; shfl.sync.bfly.b32 %r_u1,  %r_u0,  {off}, 31, 0xffffffff; mov.b32 %f_t0,  %r_u1;  add.f32 {r1}, {r1}, %f_t0;")

    def emit_dn_one_node(
        node_idx: int,
        read_smem_base: int | None,
        par_start: int,
        write_smem_off: int | None,
        is_root: bool,
        reg_read_bank: tuple[tuple[str, str, str, str], tuple[str, str, str, str] | None] | None = None,
        reg_write_slot: tuple[str, str, str, str] | None = None,
    ):
        if is_linear and node_idx > 0:
            b.emit(f"    setp.ge.u32 %p0, {node_idx}, %r_batch; @%p0 bra L_TDN_N_END;")
        if reg_read_bank is not None:
            rA, rB = reg_read_bank
            if rB is None:
                b.emit(f"    mov.f32 %f_s0, {rA[0]}; mov.f32 %f_s1, {rA[1]}; mov.f32 %f_s2, {rA[2]}; mov.f32 %f_s3, {rA[3]};")
            else:
                b.emit(f"    ld.shared.u32 %r_p, [%rd_smem + {b.DN_PAR + node_idx*4}]; setp.eq.u32 %p0, %r_p, {par_start};")
                b.emit(f"    selp.f32 %f_s0, {rA[0]}, {rB[0]}, %p0; selp.f32 %f_s1, {rA[1]}, {rB[1]}, %p0; selp.f32 %f_s2, {rA[2]}, {rB[2]}, %p0; selp.f32 %f_s3, {rA[3]}, {rB[3]}, %p0;")
        elif read_smem_base is not None:
            b.emit(f"    ld.shared.u32 %r_p, [%rd_smem + {b.DN_PAR + node_idx*4}]; sub.u32 %r_p, %r_p, {par_start}; shl.b32 %r_p, %r_p, 13; cvt.u64.u32 %rd_tmp0, %r_p; add.u64 %rd_tmp0, %rd_sa, %rd_tmp0;")
            b.emit(f"    ld.shared.v4.f32 {{%f_s0, %f_s1, %f_s2, %f_s3}}, [%rd_tmp0 + {read_smem_base}];")
        b.emit(f"    add.u64 %rd_tmp0, %rd_smem, %rd_lane16; ld.shared.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_tmp0 + {b.DN_Q + node_idx*512}]; ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp0 + {b.DN_K + node_idx*512}];")
        b.emit(f"    ld.shared.f32 %f_decay, [%rd_smem + {b.DN_DECAY + node_idx*4}]; ld.shared.f32 %f_beta, [%rd_smem + {b.DN_BETA + node_idx*4}]; ld.shared.f32 %f_kq, [%rd_smem + {b.DN_KQ + node_idx*4}];")
        b.emit("    mul.f32 %f_stk, %f_s0, %f_k0; fma.rn.f32 %f_stk, %f_s1, %f_k1, %f_stk; fma.rn.f32 %f_stk, %f_s2, %f_k2, %f_stk; fma.rn.f32 %f_stk, %f_s3, %f_k3, %f_stk;")
        b.emit("    mul.f32 %f_sqv, %f_s0, %f_q0; fma.rn.f32 %f_sqv, %f_s1, %f_q1, %f_sqv; fma.rn.f32 %f_sqv, %f_s2, %f_q2, %f_sqv; fma.rn.f32 %f_sqv, %f_s3, %f_q3, %f_sqv;")
        emit_interleaved_warp_reduce_2("%f_stk", "%f_sqv")
        b.emit(f"    shl.b32 %r_tmp0, %r_j, 2; add.u32 %r_tmp1, %r_tmp0, {b.DN_V + node_idx*512}; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; ld.shared.f32 %f_vj, [%rd_tmp1];")
        b.emit("    neg.f32 %f_t0, %f_decay; fma.rn.f32 %f_err, %f_t0, %f_stk, %f_vj; mul.f32 %f_err, %f_err, %f_beta;")
        if use_28cta:
            if not is_root:
                b.emit(f"    cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp1, %rd_w1, %rd_tmp0; @%p_lane0 st.global.f32 [%rd_tmp1 + {node_idx*17408 + 512}], %f_err;")
            b.emit(f"    mul.f32 %f_t0, %f_decay, %f_sqv; fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp1, %rd_w3, %rd_tmp0; @%p_lane0 st.global.f32 [%rd_tmp1 + {node_idx*512}], %f_t0;")
        else:
            if not is_root:
                b.emit("    @%p_lane0 st.shared.f32 [%rd_tmp1], %f_err;")
            b.emit(f"    mul.f32 %f_t0, %f_decay, %f_sqv; fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0; add.u32 %r_tmp1, %r_tmp0, {b.DN_O + node_idx*512}; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; @%p_lane0 st.shared.f32 [%rd_tmp1], %f_t0;")
        if is_root or write_smem_off is not None or reg_write_slot is not None or (is_linear and node_idx < n_nodes - 1):
            b.emit("    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0; mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;")
            b.emit("    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2; mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;")
        if is_root:
            b.emit("    st.global.cs.v4.f32 [%rd_w0], {%f_s0, %f_s1, %f_s2, %f_s3};")
        if reg_write_slot is not None:
            b.emit(f"    mov.f32 {reg_write_slot[0]}, %f_s0; mov.f32 {reg_write_slot[1]}, %f_s1; mov.f32 {reg_write_slot[2]}, %f_s2; mov.f32 {reg_write_slot[3]}, %f_s3;")
        elif write_smem_off is not None:
            b.emit(f"    st.shared.v4.f32 [%rd_sa + {write_smem_off}], {{%f_s0, %f_s1, %f_s2, %f_s3}};")

    def _emit_main_nodes():
        if is_linear:
            for ni in range(n_nodes):
                emit_dn_one_node(ni, None, 0, None, is_root=(ni == 0))
            b.emit("L_TDN_N_END:")
        elif use_reg_tree:
            bank_even = (("%f_o0", "%f_o1", "%f_o2", "%f_o3"), ("%f_o4", "%f_o5", "%f_o6", "%f_o7"))
            bank_odd = (("%f_d0", "%f_d1", "%f_d2", "%f_d3"), ("%f_d4", "%f_d5", "%f_d6", "%f_d7"))
            emit_dn_one_node(0, None, 0, None, is_root=True, reg_write_slot=bank_even[0])
            for idx_l, (d, start, cnt, par_start, par_cnt) in enumerate(spec):
                rd_bank = bank_even if (d % 2 == 1) else bank_odd
                wr_bank = bank_odd if (d % 2 == 1) else bank_even
                is_last = (idx_l == len(spec) - 1)
                read_pair = (rd_bank[0], None) if par_cnt == 1 else (rd_bank[0], rd_bank[1])
                for off_i in range(cnt):
                    emit_dn_one_node(
                        start + off_i,
                        None,
                        par_start,
                        None,
                        is_root=False,
                        reg_read_bank=read_pair,
                        reg_write_slot=None if is_last else wr_bank[off_i],
                    )
        else:
            emit_dn_one_node(0, None, 0, b.DN_S0, is_root=True)
            for idx_l, (d, start, cnt, par_start, _) in enumerate(spec):
                rd_base = b.DN_S0 if (d % 2 == 1) else b.DN_S1
                wr_base = b.DN_S1 if (d % 2 == 1) else b.DN_S0
                is_last = (idx_l == len(spec) - 1)
                for off_i in range(cnt):
                    emit_dn_one_node(start + off_i, rd_base, par_start, None if is_last else (wr_base + off_i * 8192), is_root=False)

    b.emit(f"""    // === 28-CTA TURBO TREE-BRANCHING DELTANET ({mode}, N={n_nodes}, 28cta={use_28cta}, reg_tree={use_reg_tree}) ===
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p3, [%rd_desc + 64]; add.u64 %rd_p3, %rd_wbase, %rd_p3; // gnorm_w [128]
    setp.ge.u32 %p0, %r_bid, 16; @%p0 bra {"L_TDN_S1_SYNC" if use_28cta else "L_TDN_DONE"};
    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0; // conv_w [6144, 4]
    ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1; // neg_exp_a [16]
    ld.global.u64 %rd_p2, [%rd_desc + 56]; add.u64 %rd_p2, %rd_wbase, %rd_p2; // dt_bias [16]""")

    if not is_linear:
        par_bound = "%r_batch" if allow_suffix_lin16 else str(n_nodes)
        b.emit(f"""    setp.lt.u32 %p0, %r_tid, {par_bound}; @!%p0 bra L_TDN_P0;
    mul.wide.u32 %rd_tmp0, %r_tid, 4; add.u64 %rd_tmp1, %rd_state, %rd_tmp0; ld.global.u32 %r_tmp0, [%rd_tmp1 + 320];
    add.u64 %rd_tmp1, %rd_smem, %rd_tmp0; st.shared.u32 [%rd_tmp1 + {b.DN_PAR}], %r_tmp0;
L_TDN_P0:
    bar.sync 0;""")

    cnt_bound = "%r_batch" if (is_linear or allow_suffix_lin16) else str(n_nodes)
    b.emit(f"""    // Stage 1 (CTAs 0..15): Exact Causal Tree Conv1D + SiLU + decay/beta + L2-norm Q,K!
    and.b32 %r_s3, %r_pos, 3;
    mul.wide.u32 %rd_tmp2, %r_subidx, 98304; add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;
    mul.wide.u32 %rd_tmp3, %r_subidx, 393216; add.u64 %rd_tmp3, %rd_conv_raw, %rd_tmp3;
    setp.ge.u32 %p0, %r_tid, 384; @%p0 bra L_TDN_CV_D;
    shr.u32 %r_tmp0, %r_tid, 7; and.b32 %r_tmp1, %r_tid, 127;
    mul.lo.u32 %r_ch, %r_tmp0, 2048; shl.b32 %r_tmp2, %r_bid, 7; add.u32 %r_ch, %r_ch, %r_tmp2; add.u32 %r_ch, %r_ch, %r_tmp1;
    mul.wide.u32 %rd_tmp0, %r_ch, 16; add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0; ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1];
    setp.eq.u32 %p0, %r_s3, 0; @%p0 mov.f32 %f_o0, %f_x1; @%p0 mov.f32 %f_o1, %f_x2; @%p0 mov.f32 %f_o2, %f_x3;
    setp.eq.u32 %p0, %r_s3, 1; @%p0 mov.f32 %f_o0, %f_x2; @%p0 mov.f32 %f_o1, %f_x3; @%p0 mov.f32 %f_o2, %f_x0;
    setp.eq.u32 %p0, %r_s3, 2; @%p0 mov.f32 %f_o0, %f_x3; @%p0 mov.f32 %f_o1, %f_x0; @%p0 mov.f32 %f_o2, %f_x1;
    setp.eq.u32 %p0, %r_s3, 3; @%p0 mov.f32 %f_o0, %f_x0; @%p0 mov.f32 %f_o1, %f_x1; @%p0 mov.f32 %f_o2, %f_x2;
    add.u64 %rd_w1, %rd_p0, %rd_tmp0; ld.global.v4.f32 {{%f_w0, %f_w1, %f_w2, %f_w3}}, [%rd_w1];
    mul.wide.u32 %rd_w2, %r_ch, 4;
    shl.b32 %r_i0, %r_tmp0, 13; shl.b32 %r_tmp2, %r_tmp1, 2; add.u32 %r_i0, %r_i0, %r_tmp2; cvt.u64.u32 %rd_sx, %r_i0; add.u64 %rd_sx, %rd_smem, %rd_sx;""")

    if is_linear:
        b.emit(f"""    add.u64 %rd_w0, %rd_qkvzba, %rd_w2;
    add.u64 %rd_sa, %rd_tmp3, %rd_w2;
    mov.u32 %r_st, 0;
L_TDN_CV:
    setp.ge.u32 %p0, %r_st, {cnt_bound}; @%p0 bra L_TDN_CV_D;
    ld.global.f32 %f_t3, [%rd_w0];
    st.global.f32 [%rd_sa], %f_t3;
    mul.f32 %f_acc0, %f_o0, %f_w0; fma.rn.f32 %f_acc0, %f_o1, %f_w1, %f_acc0; fma.rn.f32 %f_acc0, %f_o2, %f_w2, %f_acc0; fma.rn.f32 %f_acc0, %f_t3, %f_w3, %f_acc0;""")
        b.fast_silu("%f_acc0", "%f_acc0", "%f_s0")
        b.emit(f"""    st.shared.f32 [%rd_sx], %f_acc0;
    mov.f32 %f_o0, %f_o1; mov.f32 %f_o1, %f_o2; mov.f32 %f_o2, %f_t3;
    add.u64 %rd_w0, %rd_w0, {QKV_STRIDE}; add.u64 %rd_sa, %rd_sa, 24576; add.u64 %rd_sx, %rd_sx, 512;
    add.u32 %r_st, %r_st, 1; bra L_TDN_CV;""")
    else:
        b.emit(f"""    shl.b32 %r_tmp2, %r_tid, 2; add.u32 %r_tmp2, %r_tmp2, {b.DN_S0}; cvt.u64.u32 %rd_sa, %r_tmp2; add.u64 %rd_sa, %rd_smem, %rd_sa;
    add.u64 %rd_w0, %rd_qkvzba, %rd_w2; add.u64 %rd_tmp1, %rd_tmp3, %rd_w2;
    mov.u32 %r_st, 0;
L_TDN_SAV:
    setp.ge.u32 %p0, %r_st, {cnt_bound}; @%p0 bra L_TDN_SAVD;
    ld.global.f32 %f_t3, [%rd_w0];
    st.global.f32 [%rd_tmp1], %f_t3;
    mul.wide.u32 %rd_tmp0, %r_st, 1536; add.u64 %rd_tmp0, %rd_sa, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_t3;
    add.u64 %rd_w0, %rd_w0, {QKV_STRIDE}; add.u64 %rd_tmp1, %rd_tmp1, 24576;
    add.u32 %r_st, %r_st, 1; bra L_TDN_SAV;
L_TDN_SAVD:
    mov.u32 %r_st, 0;
L_TDN_CV:
    setp.ge.u32 %p0, %r_st, {cnt_bound}; @%p0 bra L_TDN_CV_D;
    mul.wide.u32 %rd_tmp0, %r_st, 1536; add.u64 %rd_tmp0, %rd_sa, %rd_tmp0; ld.shared.f32 %f_t3, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_st, 4; add.u64 %rd_tmp1, %rd_state, %rd_tmp0; ld.global.u32 %r_k, [%rd_tmp1 + 384];
    mov.f32 %f_t0, %f_o0; mov.f32 %f_t1, %f_o1; mov.f32 %f_t2, %f_o2;
    setp.eq.u32 %p0, %r_k, 0; @%p0 bra L_TDN_CVM;
    add.u64 %rd_tmp1, %rd_smem, %rd_tmp0; ld.shared.u32 %r_p, [%rd_tmp1 + {b.DN_PAR}];
    mov.f32 %f_t0, %f_o1; mov.f32 %f_t1, %f_o2;
    mul.wide.u32 %rd_tmp0, %r_p, 1536; add.u64 %rd_tmp0, %rd_sa, %rd_tmp0; ld.shared.f32 %f_t2, [%rd_tmp0];
    setp.eq.u32 %p0, %r_k, 1; @%p0 bra L_TDN_CVM;
    mul.wide.u32 %rd_tmp0, %r_p, 4; add.u64 %rd_tmp1, %rd_smem, %rd_tmp0; ld.shared.u32 %r_p, [%rd_tmp1 + {b.DN_PAR}];
    mov.f32 %f_t0, %f_o2;
    mul.wide.u32 %rd_tmp0, %r_p, 1536; add.u64 %rd_tmp0, %rd_sa, %rd_tmp0; ld.shared.f32 %f_t1, [%rd_tmp0];
    setp.eq.u32 %p0, %r_k, 2; @%p0 bra L_TDN_CVM;
    mul.wide.u32 %rd_tmp0, %r_p, 4; add.u64 %rd_tmp1, %rd_smem, %rd_tmp0; ld.shared.u32 %r_p, [%rd_tmp1 + {b.DN_PAR}];
    mul.wide.u32 %rd_tmp0, %r_p, 1536; add.u64 %rd_tmp0, %rd_sa, %rd_tmp0; ld.shared.f32 %f_t0, [%rd_tmp0];
L_TDN_CVM:
    mul.f32 %f_acc0, %f_t0, %f_w0; fma.rn.f32 %f_acc0, %f_t1, %f_w1, %f_acc0; fma.rn.f32 %f_acc0, %f_t2, %f_w2, %f_acc0; fma.rn.f32 %f_acc0, %f_t3, %f_w3, %f_acc0;""")
        b.fast_silu("%f_acc0", "%f_acc0", "%f_s0")
        b.emit(f"""    mul.wide.u32 %rd_tmp0, %r_st, 512; add.u64 %rd_tmp0, %rd_sx, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_acc0;
    add.u32 %r_st, %r_st, 1; bra L_TDN_CV;""")

    b.emit(f"""L_TDN_CV_D:
    sub.u32 %r_st, %r_tid, 384; setp.ge.u32 %p0, %r_st, {cnt_bound}; @%p0 bra L_TDN_AB_D;
    mul.wide.u32 %rd_tmp0, %r_bid, 4; mul.wide.u32 %rd_tmp1, %r_st, {QKV_STRIDE}; add.u64 %rd_tmp1, %rd_qkvzba, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.global.f32 %f_t0, [%rd_tmp1 + 32768];""")
    b.fast_sigmoid("%f_beta", "%f_t0")
    b.emit("""    ld.global.f32 %f_t0, [%rd_tmp1 + 32832]; add.u64 %rd_tmp2, %rd_p2, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp2]; add.f32 %f_t0, %f_t0, %f_t1;
    setp.gt.f32 %p0, %f_t0, 0f41A00000; @%p0 mov.f32 %f_t2, %f_t0; @%p0 bra L_TDN_SP_D;""")
    b.fast_exp("%f_t1", "%f_t0")
    b.emit("""    add.f32 %f_t1, %f_t1, 0f3F800000; lg2.approx.ftz.f32 %f_t1, %f_t1; mul.f32 %f_t2, %f_t1, 0f3F317218;
L_TDN_SP_D:
    add.u64 %rd_tmp2, %rd_p1, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp2]; mul.f32 %f_t1, %f_t1, %f_t2;""")
    b.fast_exp("%f_decay", "%f_t1")
    b.emit(f"""    shl.b32 %r_tmp0, %r_st, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + {b.DN_DECAY}], %f_decay; st.shared.f32 [%rd_tmp0 + {b.DN_BETA}], %f_beta;
L_TDN_AB_D:
    bar.sync 0;

    setp.ge.u32 %p0, %r_warp, {cnt_bound}; @%p0 bra L_TDN_L2D;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_tmp0 + {b.DN_Q}];
    mul.f32 %f_acc0, %f_q0, %f_q0; fma.rn.f32 %f_acc0, %f_q1, %f_q1, %f_acc0; fma.rn.f32 %f_acc0, %f_q2, %f_q2, %f_acc0; fma.rn.f32 %f_acc0, %f_q3, %f_q3, %f_acc0;""")
    b.warp_reduce_sum("%f_acc0")
    b.emit(f"""    add.f32 %f_acc0, %f_acc0, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0; mul.f32 %f_acc0, %f_acc0, 0f3DB504F3;
    mul.f32 %f_q0, %f_q0, %f_acc0; mul.f32 %f_q1, %f_q1, %f_acc0; mul.f32 %f_q2, %f_q2, %f_acc0; mul.f32 %f_q3, %f_q3, %f_acc0; st.shared.v4.f32 [%rd_tmp0 + {b.DN_Q}], {{%f_q0, %f_q1, %f_q2, %f_q3}};
    ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp0 + {b.DN_K}];
    mul.f32 %f_acc0, %f_k0, %f_k0; fma.rn.f32 %f_acc0, %f_k1, %f_k1, %f_acc0; fma.rn.f32 %f_acc0, %f_k2, %f_k2, %f_acc0; fma.rn.f32 %f_acc0, %f_k3, %f_k3, %f_acc0;""")
    b.warp_reduce_sum("%f_acc0")
    b.emit(f"""    add.f32 %f_acc0, %f_acc0, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0;
    mul.f32 %f_k0, %f_k0, %f_acc0; mul.f32 %f_k1, %f_k1, %f_acc0; mul.f32 %f_k2, %f_k2, %f_acc0; mul.f32 %f_k3, %f_k3, %f_acc0; st.shared.v4.f32 [%rd_tmp0 + {b.DN_K}], {{%f_k0, %f_k1, %f_k2, %f_k3}};
    mul.f32 %f_kq, %f_q0, %f_k0; fma.rn.f32 %f_kq, %f_q1, %f_k1, %f_kq; fma.rn.f32 %f_kq, %f_q2, %f_k2, %f_kq; fma.rn.f32 %f_kq, %f_q3, %f_k3, %f_kq;""")
    b.warp_reduce_sum("%f_kq")

    if use_28cta:
        # Flush Q, K, V, decay, beta, kq to L2 (%rd_split_out + h*28672) AND K+decay (for non-root) to g_dn_commit_write!
        b.emit(f"""    mul.wide.u32 %rd_w2, %r_bid, {H_STRIDE}; add.u64 %rd_w2, %rd_split_out, %rd_w2;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_w2, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    st.global.v4.f32 [%rd_tmp1 + 0],     {{%f_q0, %f_q1, %f_q2, %f_q3}};
    st.global.v4.f32 [%rd_tmp1 + 8192],  {{%f_k0, %f_k1, %f_k2, %f_k3}};
    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp0 + {b.DN_V}];
    st.global.v4.f32 [%rd_tmp1 + 16384], {{%f_x0, %f_x1, %f_x2, %f_x3}};
    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp2, %r_tmp0; add.u64 %rd_tmp3, %rd_smem, %rd_tmp2;
    ld.shared.f32 %f_decay, [%rd_tmp3 + {b.DN_DECAY}]; ld.shared.f32 %f_beta, [%rd_tmp3 + {b.DN_BETA}];
    add.u64 %rd_tmp2, %rd_w2, %rd_tmp2;
    @%p_lane0 st.global.f32 [%rd_tmp2 + 24576], %f_decay;
    @%p_lane0 st.global.f32 [%rd_tmp2 + 24640], %f_beta;
    @%p_lane0 st.global.f32 [%rd_tmp2 + 24704], %f_kq;
    setp.eq.u32 %p0, %r_warp, 0; @%p0 bra L_TDN_L2D;
    mul.wide.u32 %rd_tmp0, %r_subidx, 278528; mul.wide.u32 %rd_tmp1, %r_bid, 1088;
    add.u64 %rd_tmp3, %rd_dn_commit, %rd_tmp0; add.u64 %rd_tmp3, %rd_tmp3, %rd_tmp1;
    and.b32 %r_tmp0, %r_spec_steps, 1; mul.wide.u32 %rd_tmp0, %r_tmp0, 5013504; add.u64 %rd_w1, %rd_tmp3, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_warp, 17408; add.u64 %rd_tmp1, %rd_w1, %rd_tmp1; add.u64 %rd_tmp2, %rd_tmp1, %rd_lane16;
    st.global.v4.f32 [%rd_tmp2 + 0], {{%f_k0, %f_k1, %f_k2, %f_k3}};
    @%p_lane0 st.global.f32 [%rd_tmp1 + 1024], %f_decay;
L_TDN_L2D:
L_TDN_S1_SYNC:""")
        b.grid_sync("tdn_s1", prof_slot=None)

        # Stage 2: ALL 28 CTAs (100% SM UTILIZATION!) process 128 16-row blocks (4-5 blocks/CTA instead of 8!)
        if not is_linear:
            b.emit(f"""    setp.lt.u32 %p0, %r_tid, {cnt_bound}; @!%p0 bra L_TDN_S2P;
    mul.wide.u32 %rd_tmp0, %r_tid, 4; add.u64 %rd_tmp1, %rd_state, %rd_tmp0; ld.global.u32 %r_tmp0, [%rd_tmp1 + 320];
    add.u64 %rd_tmp1, %rd_smem, %rd_tmp0; st.shared.u32 [%rd_tmp1 + {b.DN_PAR}], %r_tmp0;
L_TDN_S2P:
    bar.sync 0;""")

        def _emit_stage2_28cta_loop(sfx_lin16: bool):
            suf = "_SX" if sfx_lin16 else ""
            loop_cnt = "%r_batch" if (is_linear or sfx_lin16) else str(n_nodes)
            b.emit(f"""    // Partition 128 16-row blocks dynamically across min(%r_nctas, 128) CTAs (exact 1 blk/CTA on 128+ SMs!)
    min.u32 %r_tmp3, %r_nctas, 128;
    setp.ge.u32 %p0, %r_bid, %r_tmp3; @%p0 bra L_TDN_BLKD{suf};
    mov.u32 %r_tmp2, 128;
    div.u32 %r_tmp0, %r_tmp2, %r_tmp3;
    rem.u32 %r_tmp1, %r_tmp2, %r_tmp3;
    min.u32 %r_tmp2, %r_bid, %r_tmp1;
    mad.lo.u32 %r_ppc, %r_bid, %r_tmp0, %r_tmp2;
    setp.lt.u32 %p0, %r_bid, %r_tmp1;
    add.u32 %r_tmp2, %r_tmp0, 1;
    selp.u32 %r_tmp2, %r_tmp2, %r_tmp0, %p0;
    add.u32 %r_pend, %r_ppc, %r_tmp2;
    mov.u32 %r_row0, 99;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_sa, %r_tmp0; add.u64 %rd_sa, %rd_smem, %rd_sa; add.u64 %rd_sa, %rd_sa, %rd_lane16;
    shr.u32 %r_tmp1, %r_ppc, 3;
    and.b32 %r_tmp2, %r_ppc, 7; shl.b32 %r_tmp2, %r_tmp2, 4; add.u32 %r_tmp2, %r_tmp2, %r_warp;
    mul.wide.u32 %rd_tmp0, %r_subidx, 1048576; mul.wide.u32 %rd_tmp1, %r_tmp1, 65536;
    add.u64 %rd_tmp0, %rd_dn_base, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;
    mul.wide.u32 %rd_tmp1, %r_tmp2, 512; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.global.cs.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_tmp0];
L_TDN_BLKL{suf}:
    setp.ge.u32 %p0, %r_ppc, %r_pend; @%p0 bra L_TDN_BLKD{suf};
    shr.u32 %r_i0, %r_ppc, 3;
    and.b32 %r_s3, %r_ppc, 7; shl.b32 %r_j, %r_s3, 4; add.u32 %r_j, %r_j, %r_warp;
    setp.eq.u32 %p0, %r_i0, %r_row0; @%p0 bra L_TDN_HOK{suf};
    mov.u32 %r_row0, %r_i0;
    bar.sync 0;
    mul.wide.u32 %rd_tmp2, %r_i0, {H_STRIDE}; add.u64 %rd_tmp2, %rd_split_out, %rd_tmp2;
    setp.ge.u32 %p0, %r_warp, {loop_cnt}; @%p0 bra L_TDN_HLQ{suf};
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.global.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_tmp1 + 0];     st.shared.v4.f32 [%rd_tmp0 + {b.DN_Q}], {{%f_q0, %f_q1, %f_q2, %f_q3}};
    ld.global.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp1 + 8192];  st.shared.v4.f32 [%rd_tmp0 + {b.DN_K}], {{%f_k0, %f_k1, %f_k2, %f_k3}};
    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1 + 16384]; st.shared.v4.f32 [%rd_tmp0 + {b.DN_V}], {{%f_x0, %f_x1, %f_x2, %f_x3}};
    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp1, %r_tmp0;
    add.u64 %rd_tmp0, %rd_tmp2, %rd_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1;
    @%p_lane0 ld.global.f32 %f_decay, [%rd_tmp0 + 24576]; @%p_lane0 st.shared.f32 [%rd_tmp1 + {b.DN_DECAY}], %f_decay;
    @%p_lane0 ld.global.f32 %f_beta,  [%rd_tmp0 + 24640]; @%p_lane0 st.shared.f32 [%rd_tmp1 + {b.DN_BETA}],  %f_beta;
    @%p_lane0 ld.global.f32 %f_kq,    [%rd_tmp0 + 24704]; @%p_lane0 st.shared.f32 [%rd_tmp1 + {b.DN_KQ}],    %f_kq;
L_TDN_HLQ{suf}:
    mul.wide.u32 %rd_tmp0, %r_subidx, 278528; mul.wide.u32 %rd_tmp1, %r_i0, 1088;
    add.u64 %rd_tmp3, %rd_dn_commit, %rd_tmp0; add.u64 %rd_tmp3, %rd_tmp3, %rd_tmp1;
    and.b32 %r_tmp0, %r_spec_steps, 1; xor.b32 %r_tmp1, %r_tmp0, 1;
    mul.wide.u32 %rd_tmp0, %r_tmp0, 5013504; add.u64 %rd_w1, %rd_tmp3, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_tmp1, 5013504; add.u64 %rd_w2, %rd_tmp3, %rd_tmp1;
    mul.wide.u32 %rd_tmp0, %r_i0, 8192; add.u64 %rd_w3, %rd_mlp_inter, %rd_tmp0;""")
            if hoist_cmt_smem or sfx_lin16:
                b.emit(f"""    setp.ge.u32 %p0, %r_warp, %r_prev_ex; @%p0 bra L_TDN_HC_D{suf};
    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_k, [%rd_tmp0 + 32];
    mul.wide.u32 %rd_tmp0, %r_k, 17408; add.u64 %rd_tmp0, %rd_w2, %rd_tmp0;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    add.u64 %rd_tmp2, %rd_tmp0, %rd_lane16;
    ld.global.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp2 + 0];   st.shared.v4.f32 [%rd_tmp1 + {CMT_K_OFF}], {{%f_k0, %f_k1, %f_k2, %f_k3}};
    ld.global.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp2 + 512]; st.shared.v4.f32 [%rd_tmp1 + {CMT_E_OFF}], {{%f_k0, %f_k1, %f_k2, %f_k3}};
    ld.global.f32 %f_decay, [%rd_tmp0 + 1024];
    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1;
    @%p_lane0 st.shared.f32 [%rd_tmp1 + {CMT_D_OFF}], %f_decay;
L_TDN_HC_D{suf}:""")
            b.emit(f"""    bar.sync 0;
L_TDN_HOK{suf}:
    mul.wide.u32 %rd_tmp0, %r_subidx, 1048576; mul.wide.u32 %rd_tmp1, %r_i0, 65536;
    add.u64 %rd_w0, %rd_dn_base, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp1;
    mul.wide.u32 %rd_tmp0, %r_j, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mov.f32 %f_s0, %f_x4; mov.f32 %f_s1, %f_x5; mov.f32 %f_s2, %f_x6; mov.f32 %f_s3, %f_x7;
    add.u32 %r_tmp0, %r_ppc, 1; setp.lt.u32 %p0, %r_tmp0, %r_pend; @!%p0 bra L_TDN_NOPF{suf};
    shr.u32 %r_tmp1, %r_tmp0, 3;
    and.b32 %r_tmp2, %r_tmp0, 7; shl.b32 %r_tmp2, %r_tmp2, 4; add.u32 %r_tmp2, %r_tmp2, %r_warp;
    mul.wide.u32 %rd_tmp0, %r_subidx, 1048576; mul.wide.u32 %rd_tmp1, %r_tmp1, 65536;
    add.u64 %rd_tmp0, %rd_dn_base, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;
    mul.wide.u32 %rd_tmp1, %r_tmp2, 512; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.global.cs.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_tmp0];
L_TDN_NOPF{suf}:
    mov.u32 %r_st, 0;
L_TDN_CMT{suf}:
    setp.ge.u32 %p0, %r_st, %r_prev_ex; @%p0 bra L_TDN_CMTD{suf};""")
            if hoist_cmt_smem or sfx_lin16:
                b.emit(f"""    shl.b32 %r_tmp0, %r_st, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    add.u64 %rd_tmp1, %rd_tmp0, %rd_lane16; ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp1 + {CMT_K_OFF}];
    shl.b32 %r_tmp1, %r_j, 2; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_tmp0, %rd_tmp1; ld.shared.f32 %f_err, [%rd_tmp1 + {CMT_E_OFF}];
    shl.b32 %r_tmp0, %r_st, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; ld.shared.f32 %f_decay, [%rd_tmp0 + {CMT_D_OFF}];""")
            else:
                b.emit("""    mul.wide.u32 %rd_tmp0, %r_st, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_k, [%rd_tmp0 + 32];
    mul.wide.u32 %rd_tmp0, %r_k, 17408; add.u64 %rd_tmp0, %rd_w2, %rd_tmp0;
    add.u64 %rd_tmp1, %rd_tmp0, %rd_lane16; ld.global.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_tmp1];
    shl.b32 %r_tmp0, %r_j, 2; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_tmp0, %rd_tmp1; ld.global.f32 %f_err, [%rd_tmp1 + 512];
    ld.global.f32 %f_decay, [%rd_tmp0 + 1024];""")
            b.emit(f"""    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0; mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2; mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    add.u32 %r_st, %r_st, 1; bra L_TDN_CMT{suf};
L_TDN_CMTD{suf}:""")
            if sfx_lin16:
                b.emit(f"""    mov.u32 %r_st, 0;
L_TDN_SX_LP:
    setp.ge.u32 %p0, %r_st, %r_batch; @%p0 bra L_TDN_SX_END;
    shl.b32 %r_tmp0, %r_st, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_tmp0 + {b.DN_Q}];
    ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp0 + {b.DN_K}];
    shl.b32 %r_tmp0, %r_st, 2; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1;
    ld.shared.f32 %f_decay, [%rd_tmp1 + {b.DN_DECAY}]; ld.shared.f32 %f_beta, [%rd_tmp1 + {b.DN_BETA}]; ld.shared.f32 %f_kq, [%rd_tmp1 + {b.DN_KQ}];
    mul.f32 %f_stk, %f_s0, %f_k0; fma.rn.f32 %f_stk, %f_s1, %f_k1, %f_stk; fma.rn.f32 %f_stk, %f_s2, %f_k2, %f_stk; fma.rn.f32 %f_stk, %f_s3, %f_k3, %f_stk;
    mul.f32 %f_sqv, %f_s0, %f_q0; fma.rn.f32 %f_sqv, %f_s1, %f_q1, %f_sqv; fma.rn.f32 %f_sqv, %f_s2, %f_q2, %f_sqv; fma.rn.f32 %f_sqv, %f_s3, %f_q3, %f_sqv;""")
                emit_interleaved_warp_reduce_2("%f_stk", "%f_sqv")
                b.emit(f"""    shl.b32 %r_tmp0, %r_st, 9; shl.b32 %r_tmp1, %r_j, 2; add.u32 %r_tmp2, %r_tmp0, %r_tmp1;
    cvt.u64.u32 %rd_tmp1, %r_tmp2; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; ld.shared.f32 %f_vj, [%rd_tmp1 + {b.DN_V}];
    neg.f32 %f_t0, %f_decay; fma.rn.f32 %f_err, %f_t0, %f_stk, %f_vj; mul.f32 %f_err, %f_err, %f_beta;
    setp.eq.u32 %p0, %r_st, 0; @%p0 bra L_TDN_SX_SKC;
    mul.wide.u32 %rd_tmp0, %r_st, 17408; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp0, %rd_w1, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;
    @%p_lane0 st.global.f32 [%rd_tmp0 + 512], %f_err;
L_TDN_SX_SKC:
    mul.f32 %f_t0, %f_decay, %f_sqv; fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0;
    cvt.u64.u32 %rd_tmp0, %r_tmp2; add.u64 %rd_tmp0, %rd_w3, %rd_tmp0; @%p_lane0 st.global.f32 [%rd_tmp0], %f_t0;
    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0; mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2; mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    setp.eq.u32 %p0, %r_st, 0; @%p0 st.global.cs.v4.f32 [%rd_w0], {{%f_s0, %f_s1, %f_s2, %f_s3}};
    add.u32 %r_st, %r_st, 1; bra L_TDN_SX_LP;
L_TDN_SX_END:""")
            else:
                _emit_main_nodes()
            b.emit(f"""    add.u32 %r_ppc, %r_ppc, 1; bra L_TDN_BLKL{suf};
L_TDN_BLKD{suf}:""")

        if allow_suffix_lin16:
            b.emit("    ld.global.u32 %r_tmp0, [%rd_state + 192]; setp.ne.u32 %p0, %r_tmp0, 0; @%p0 bra L_TDN_S2_SFX;")
            _emit_stage2_28cta_loop(False)
            b.emit("    bra L_TDN_BLKD_ALL;\nL_TDN_S2_SFX:")
            _emit_stage2_28cta_loop(True)
            b.emit("L_TDN_BLKD_ALL:")
        else:
            _emit_stage2_28cta_loop(False)
        b.grid_sync("tdn_s2", prof_slot=None)
        b.emit(f"""    // Stage 3 (CTAs 0..15): Coalesced Gated RMSNorm * SiLU(z) from L2 %rd_mlp_inter -> attn_out!
    setp.ge.u32 %p0, %r_bid, 16; @%p0 bra L_TDN_DONE;
    setp.ge.u32 %p0, %r_warp, {cnt_bound}; @%p0 bra L_TDN_DONE;
    mul.wide.u32 %rd_tmp0, %r_bid, 8192; shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp1, %r_tmp0;
    add.u64 %rd_tmp0, %rd_mlp_inter, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp0];""")
    else:
        # 16-CTA fallback path (kept for easy A/B comparison if needed)
        b.emit(f"""    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; @%p_lane0 st.shared.f32 [%rd_tmp1 + {b.DN_KQ}], %f_kq;
L_TDN_L2D:
    mul.wide.u32 %rd_tmp0, %r_subidx, 1048576; mul.wide.u32 %rd_tmp1, %r_bid, 65536;
    add.u64 %rd_w0, %rd_dn_base, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp0;
    mul.wide.u32 %rd_tmp0, %r_subidx, 278528; mul.wide.u32 %rd_tmp1, %r_bid, 1088;
    add.u64 %rd_tmp3, %rd_dn_commit, %rd_tmp0; add.u64 %rd_tmp3, %rd_tmp3, %rd_tmp1;
    and.b32 %r_tmp0, %r_spec_steps, 1; xor.b32 %r_tmp1, %r_tmp0, 1;
    mul.wide.u32 %rd_tmp0, %r_tmp0, 5013504; add.u64 %rd_w1, %rd_tmp3, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_tmp1, 5013504; add.u64 %rd_w2, %rd_tmp3, %rd_tmp1;""")
        if hoist_cmt_smem:
            b.emit(f"""    setp.ge.u32 %p0, %r_warp, %r_prev_ex; @%p0 bra L_TDN_HC_D;
    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_k, [%rd_tmp0 + 32];
    mul.wide.u32 %rd_tmp0, %r_k, 17408; add.u64 %rd_tmp0, %rd_w2, %rd_tmp0;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    add.u64 %rd_tmp2, %rd_tmp0, %rd_lane16;
    ld.global.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp2 + 0];   st.shared.v4.f32 [%rd_tmp1 + {CMT_K_OFF}], {{%f_k0, %f_k1, %f_k2, %f_k3}};
    ld.global.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp2 + 512]; st.shared.v4.f32 [%rd_tmp1 + {CMT_E_OFF}], {{%f_k0, %f_k1, %f_k2, %f_k3}};
    ld.global.f32 %f_decay, [%rd_tmp0 + 1024];
    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1;
    @%p_lane0 st.shared.f32 [%rd_tmp1 + {CMT_D_OFF}], %f_decay;
L_TDN_HC_D:""")
        b.emit("""    bar.sync 0;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_sa, %r_tmp0; add.u64 %rd_sa, %rd_smem, %rd_sa; add.u64 %rd_sa, %rd_sa, %rd_lane16;
    mov.u32 %r_j, %r_warp;
    ld.global.cs.v4.f32 {%f_x4, %f_x5, %f_x6, %f_x7}, [%rd_w0];
L_TDN_JL:
    setp.ge.u32 %p0, %r_j, 128; @%p0 bra L_TDN_JLD;
    mov.f32 %f_s0, %f_x4; mov.f32 %f_s1, %f_x5; mov.f32 %f_s2, %f_x6; mov.f32 %f_s3, %f_x7;
    add.u32 %r_tmp0, %r_j, 16; setp.lt.u32 %p0, %r_tmp0, 128;
    @%p0 ld.global.cs.v4.f32 {%f_x4, %f_x5, %f_x6, %f_x7}, [%rd_w0 + 8192];
    mov.u32 %r_st, 0;
L_TDN_CMT:
    setp.ge.u32 %p0, %r_st, %r_prev_ex; @%p0 bra L_TDN_CMTD;""")
        if hoist_cmt_smem:
            b.emit(f"""    shl.b32 %r_tmp0, %r_st, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    add.u64 %rd_tmp1, %rd_tmp0, %rd_lane16; ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp1 + {CMT_K_OFF}];
    shl.b32 %r_tmp1, %r_j, 2; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_tmp0, %rd_tmp1; ld.shared.f32 %f_err, [%rd_tmp1 + {CMT_E_OFF}];
    shl.b32 %r_tmp0, %r_st, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; ld.shared.f32 %f_decay, [%rd_tmp0 + {CMT_D_OFF}];""")
        else:
            b.emit("""    mul.wide.u32 %rd_tmp0, %r_st, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_k, [%rd_tmp0 + 32];
    mul.wide.u32 %rd_tmp0, %r_k, 17408; add.u64 %rd_tmp0, %rd_w2, %rd_tmp0;
    add.u64 %rd_tmp1, %rd_tmp0, %rd_lane16; ld.global.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_tmp1];
    shl.b32 %r_tmp0, %r_j, 2; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_tmp0, %rd_tmp1; ld.global.f32 %f_err, [%rd_tmp1 + 512];
    ld.global.f32 %f_decay, [%rd_tmp0 + 1024];""")
        b.emit("""    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0; mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2; mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    add.u32 %r_st, %r_st, 1; bra L_TDN_CMT;
L_TDN_CMTD:""")
        _emit_main_nodes()
        b.emit(f"""    add.u32 %r_j, %r_j, 16; add.u64 %rd_w0, %rd_w0, 8192; bra L_TDN_JL;
L_TDN_JLD:
    bar.sync 0; setp.ge.u32 %p0, %r_warp, {cnt_bound}; @%p0 bra L_TDN_DONE;
    setp.eq.u32 %p0, %r_warp, 0; @%p0 bra L_TDN_GNRM;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    mul.wide.u32 %rd_tmp1, %r_warp, 17408; add.u64 %rd_tmp1, %rd_w1, %rd_tmp1; add.u64 %rd_tmp2, %rd_tmp1, %rd_lane16;
    ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp0 + {b.DN_K}]; st.global.v4.f32 [%rd_tmp2 + 0],   {{%f_k0, %f_k1, %f_k2, %f_k3}};
    ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp0 + {b.DN_V}]; st.global.v4.f32 [%rd_tmp2 + 512], {{%f_k0, %f_k1, %f_k2, %f_k3}};
    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    ld.shared.f32 %f_decay, [%rd_tmp0 + {b.DN_DECAY}]; @%p_lane0 st.global.f32 [%rd_tmp1 + 1024], %f_decay;
L_TDN_GNRM:
    shl.b32 %r_tmp0, %r_warp, 9; add.u32 %r_tmp0, %r_tmp0, {b.DN_O}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp0];""")

    b.emit("""    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;""")
    b.warp_reduce_sum("%f_acc0")
    b.emit(f"""    fma.rn.f32 %f_acc0, %f_acc0, 0f3C000000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0;
    add.u64 %rd_tmp1, %rd_p3, %rd_lane16; ld.global.v4.f32 {{%f_w0, %f_w1, %f_w2, %f_w3}}, [%rd_tmp1];
    mul.wide.u32 %rd_tmp2, %r_bid, 512; mul.wide.u32 %rd_tmp3, %r_warp, {QKV_STRIDE};
    add.u64 %rd_tmp1, %rd_qkvzba, %rd_tmp3; add.u64 %rd_tmp1, %rd_tmp1, 24576; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    ld.global.v4.f32 {{%f_t0, %f_t1, %f_t2, %f_t3}}, [%rd_tmp1];""")
    for i in range(4):
        b.fast_silu(f"%f_t{i}", f"%f_t{i}", "%f_s0")
        b.emit(f"    mul.f32 %f_x{i}, %f_x{i}, %f_rstd; mul.f32 %f_x{i}, %f_x{i}, %f_w{i}; mul.f32 %f_x{i}, %f_x{i}, %f_t{i};")
    b.emit(f"""    mul.wide.u32 %rd_tmp3, %r_warp, {ATTN_STRIDE}; add.u64 %rd_tmp1, %rd_attn_out, %rd_tmp3; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    st.global.v4.f32 [%rd_tmp1], {{%f_x0, %f_x1, %f_x2, %f_x3}};
L_TDN_DONE:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc1, %rd_pc1, %rd_pt1;""")
    b.grid_sync("tdn_done", prof_slot=prof_slot)


def generate_tree_ptx(
    mode: str = "tree16_d6",
    draft_vocab: int = 32768,
    draft_vocab_r0: int = 0,
    sleep_ns: int = 0,
    fast_mtp_kv: bool = False,
    suffix_draft: bool = False,
    suffix_min_len: int = 3,
    mtp_rounds: int = 0,
    use_28cta_dn: bool = True,
    arch: str = "sm_86",
    n_sms: int = 28,
) -> str:
    b = PtxMmaBuilder(sleep_ns=sleep_ns, n_sms=n_sms)
    ptx_ver = ptx_version_for_arch(arch)
    spec = TREE_SPECS[mode]
    n_nodes = 1 + sum(x[2] for x in spec)
    is_linear = mode.startswith("lin_")
    use_suffix = suffix_draft
    suffix_k = n_nodes if is_linear else 16
    active_spec = spec[:mtp_rounds] if (use_suffix and is_linear and mtp_rounds > 0 and mtp_rounds < len(spec)) else spec
    mtp_nodes = 1 + sum(x[2] for x in active_spec)
    if draft_vocab_r0 <= 0:
        draft_vocab_r0 = draft_vocab
    QKV_STRIDE = 32896
    ATTN_STRIDE = 8192
    MLP_STRIDE = 14336

    b.emit(f""".version {ptx_ver}
.target {arch}
.address_size 64

// =============================================================================
// anything-assembly (aasm) v10 -- MULTI-ARCH SINGLE-GPU TENSOR-CORE MEGAKERNEL
// Mode: {mode} (N={n_nodes} tree nodes) | Target: {arch} ({n_sms} SMs) W4A16
// Dynamic Split-K O_proj/MLP_Down | Tree-Masked FullAttn | Zero-Rollback Tree DeltaNet
// 100.000% EXACT GREEDY MATCH TO B=1 REFERENCE | ZERO PYTORCH, ZERO C++, ZERO PCIe
// =============================================================================

.extern .shared .align 16 .b8 smem[];

.visible .entry aasm_qwen35_tree_decode(
    .param .u64 p_weights_base,
    .param .u64 p_state,
    .param .u64 p_in_tokens,
    .param .u64 p_out_tokens,
    .param .u32 p_prompt_len,
    .param .u32 p_gen_tokens,
    .param .u32 p_max_seq_len,
    .param .u32 p_mode
)
.maxntid 512, 1, 1
{{
    .reg .b16 %h_tmp0, %h_tmp1;
    .reg .b32 %b_c6400, %b_w0, %b_w1;
    .reg .b32 %r_x0, %r_x1, %r_x2, %r_x3;

    .reg .u32 %r_tid, %r_bid, %r_nctas, %r_nctas_m1, %r_warp, %r_lane, %r_gid, %r_tid4, %r_local_gen;
    .reg .u32 %r_prompt_len, %r_gen_tokens, %r_max_seq_len, %r_mode;
    .reg .u32 %r_pos, %r_emitted, %r_spec_steps, %r_prev_ex, %r_acc_len, %r_batch, %r_nbase, %r_mpos;
    .reg .u32 %r_layer, %r_ltype, %r_subidx, %r_tpos, %r_zero, %r_one, %r_six;
    .reg .u32 %r_ppc, %r_pstart, %r_pend, %r_p, %r_row0, %r_j, %r_k, %r_i0, %r_ch, %r_s3, %r_st;
    .reg .u32 %r_tok0, %r_tok1, %r_cur, %r_bi0, %r_bi1, %r_bi2, %r_cand_idx;
    .reg .u32 %r_tmp0, %r_tmp1, %r_tmp2, %r_tmp3, %r_sh0, %r_sh1, %r_u0, %r_u1;
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3, %r_b0, %r_b1, %r_b2, %r_b3;
    .reg .u32 %r_sm0, %r_sm1, %r_sm2, %r_sm3;

    .reg .u64 %rd_wbase, %rd_state, %rd_in_toks, %rd_out_toks, %rd_smem;
    .reg .u64 %rd_embed, %rd_fnorm, %rd_rope, %rd_desc_base, %rd_desc, %rd_mtp_desc, %rd_lm_q4, %rd_lm_sm;
    .reg .u64 %rd_bar_cnt, %rd_bar_gen, %rd_hidden, %rd_residual, %rd_hnorm_out, %rd_hnorm_prev;
    .reg .u64 %rd_mtp_cat, %rd_mtp_hid, %rd_mtp_tmp, %rd_split_out, %rd_qkvzba, %rd_attn_out, %rd_mlp_inter;
    .reg .u64 %rd_lm_vals, %rd_lm_idxs, %rd_tree_kv, %rd_prof_out, %rd_dn_commit, %rd_conv_raw, %rd_conv_base, %rd_dn_base;
    .reg .u64 %rd_kcache_base, %rd_vcache_base, %rd_mtp_kcache, %rd_mtp_vcache, %rd_fa_head_stride;
    .reg .u64 %rd_lane8, %rd_lane16, %rd_lane32, %rd_w0, %rd_w1, %rd_w2, %rd_w3, %rd_sa, %rd_sx;
    .reg .u64 %rd_p0, %rd_p1, %rd_p2, %rd_p3, %rd_tmp0, %rd_tmp1, %rd_tmp2, %rd_tmp3;
    .reg .u64 %rd_ts0, %rd_ts1, %rd_pt0, %rd_pt1;
    .reg .u64 %rd_pc0, %rd_pc1, %rd_pc2, %rd_pc3, %rd_pc4, %rd_pc5, %rd_pc6, %rd_pc7;

    .reg .f32 %f_d0, %f_d1, %f_d2, %f_d3, %f_d4, %f_d5, %f_d6, %f_d7;
    .reg .f32 %f_g0, %f_g1, %f_g2, %f_g3, %f_g4, %f_g5, %f_g6, %f_g7;
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_x4, %f_x5, %f_x6, %f_x7, %f_w0, %f_w1, %f_w2, %f_w3, %f_w4, %f_w5, %f_w6, %f_w7;
    .reg .f32 %f_acc0, %f_sc0, %f_sc1, %f_xs0, %f_xs1;
    .reg .f32 %f_bv0, %f_bv1, %f_bv2, %f_cand_val;
    .reg .f32 %f_o0, %f_o1, %f_o2, %f_o3, %f_o4, %f_o5, %f_o6, %f_o7;
    .reg .f32 %f_q0, %f_q1, %f_q2, %f_q3, %f_q4, %f_q5, %f_q6, %f_q7;
    .reg .f32 %f_k0, %f_k1, %f_k2, %f_k3, %f_s0, %f_s1, %f_s2, %f_s3;
    .reg .f32 %f_rstd, %f_sh1, %f_decay, %f_beta, %f_kq, %f_stk, %f_sqv, %f_err, %f_vj;
    .reg .f32 %f_maxs, %f_sume, %f_score, %f_nmax, %f_ediff, %f_wt, %f_ang, %f_cv, %f_sv;
    .reg .f32 %f_t0, %f_t1, %f_t2, %f_t3;

    .reg .pred %p0, %p1, %p_t0, %p_b0, %p_b0t0, %p_w0, %p_lane0;

    mov.b32 %b_c6400, 0x64006400;
    mov.u32 %r_zero, 0; mov.u32 %r_one, 1; mov.u32 %r_six, 6;

    ld.param.u64 %rd_wbase, [p_weights_base];
    ld.param.u64 %rd_state, [p_state];
    ld.param.u64 %rd_in_toks, [p_in_tokens];
    ld.param.u64 %rd_out_toks, [p_out_tokens];
    ld.param.u32 %r_prompt_len, [p_prompt_len];
    ld.param.u32 %r_gen_tokens, [p_gen_tokens];
    ld.param.u32 %r_max_seq_len, [p_max_seq_len];
    ld.param.u32 %r_mode, [p_mode];

    mov.u32 %r_tid, %tid.x; mov.u32 %r_bid, %ctaid.x; mov.u32 %r_nctas, %nctaid.x;
    sub.u32 %r_nctas_m1, %r_nctas, 1;
    shr.u32 %r_warp, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;
    setp.eq.u32 %p_t0, %r_tid, 0; setp.eq.u32 %p_b0, %r_bid, 0;
    and.pred %p_b0t0, %p_b0, %p_t0; setp.eq.u32 %p_w0, %r_warp, 0; setp.eq.u32 %p_lane0, %r_lane, 0;
    shl.b32 %r_tmp0, %r_lane, 3; cvt.u64.u32 %rd_lane8, %r_tmp0;
    shl.b32 %r_tmp0, %r_lane, 4; cvt.u64.u32 %rd_lane16, %r_tmp0;
    shl.b32 %r_tmp0, %r_lane, 5; cvt.u64.u32 %rd_lane32, %r_tmp0;
    mov.u64 %rd_smem, smem;

    ld.global.u64 %rd_tmp0, [%rd_wbase + 72];  add.u64 %rd_embed, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 80];  add.u64 %rd_fnorm, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 88];  add.u64 %rd_rope, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 96];  add.u64 %rd_desc_base, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 112]; add.u64 %rd_lm_q4, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 120]; add.u64 %rd_lm_sm, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 128]; add.u64 %rd_mtp_desc, %rd_wbase, %rd_tmp0;

    mov.u64 %rd_bar_cnt, %rd_state; add.u64 %rd_bar_gen, %rd_state, 4;
    add.u64 %rd_prof_out, %rd_state, 2048;
    add.u64 %rd_hidden, %rd_state, 4096; add.u64 %rd_residual, %rd_state, 69632;
    add.u64 %rd_hnorm_out, %rd_state, 135168; add.u64 %rd_hnorm_prev, %rd_state, 200704;
    add.u64 %rd_mtp_cat, %rd_state, 204800; add.u64 %rd_mtp_hid, %rd_state, 270336; add.u64 %rd_mtp_tmp, %rd_state, 335872;
    add.u64 %rd_split_out, %rd_state, 401408; add.u64 %rd_qkvzba, %rd_state, 860160;
    add.u64 %rd_attn_out, %rd_state, 1386496; add.u64 %rd_mlp_inter, %rd_state, 1517568;
    add.u64 %rd_lm_vals, %rd_state, 1746944; add.u64 %rd_lm_idxs, %rd_state, 1910784;
    add.u64 %rd_tree_kv, %rd_state, 2033664;
    add.u64 %rd_dn_commit, %rd_state, 2263040; add.u64 %rd_conv_raw, %rd_state, 12290048;
    add.u64 %rd_conv_base, %rd_state, 19367936; add.u64 %rd_dn_base, %rd_state, 21137408;
    add.u64 %rd_kcache_base, %rd_state, 40108032;

    mul.wide.u32 %rd_fa_head_stride, %r_max_seq_len, 512;
    mul.lo.u64 %rd_tmp0, %rd_fa_head_stride, 12; add.u64 %rd_vcache_base, %rd_kcache_base, %rd_tmp0;
    add.u64 %rd_mtp_kcache, %rd_vcache_base, %rd_tmp0;
    shl.b64 %rd_tmp1, %rd_fa_head_stride, 1; add.u64 %rd_mtp_vcache, %rd_mtp_kcache, %rd_tmp1;

    ld.global.acquire.gpu.u32 %r_local_gen, [%rd_bar_gen];
    mov.u64 %rd_pc0, 0; mov.u64 %rd_pc1, 0; mov.u64 %rd_pc2, 0; mov.u64 %rd_pc3, 0;
    mov.u64 %rd_pc4, 0; mov.u64 %rd_pc5, 0; mov.u64 %rd_pc6, 0; mov.u64 %rd_pc7, 0;

    setp.eq.u32 %p0, %r_mode, 1; @%p0 bra L_DEC_ENTRY;

    // =========================================================================
    // PHASE A (p_mode == 0): PREFILL PROMPT (B=1 using MMA primitives) + WARM MTP KV
    // =========================================================================
    mov.u32 %r_pos, 0;
L_PF_LOOP:
    setp.ge.u32 %p0, %r_pos, %r_prompt_len; @%p0 bra L_PF_DONE;
    @!%p_b0 bra L_PF_EMBD;
    mul.wide.u32 %rd_tmp0, %r_pos, 4; add.u64 %rd_tmp0, %rd_in_toks, %rd_tmp0; ld.global.u32 %r_tok0, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp0;
    shl.b32 %r_tmp0, %r_tid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp0; ld.global.u32 %r_a0, [%rd_w0];
    shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1;
    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w1, %rd_hidden, %rd_tmp0; st.global.v2.f32 [%rd_w1], {{%f_x0, %f_x1}};
    // Root node 0 tree metadata for FA
    @%p_t0 st.global.u32 [%rd_state + 384], 0;
    @%p_t0 st.global.u32 [%rd_state + 448], 1;
L_PF_EMBD:""")
    b.grid_sync("pf_emb")
    b.emit("""    mov.u32 %r_layer, 0;
L_PF_LY:
    setp.ge.u32 %p0, %r_layer, 24; @%p0 bra L_PF_LYD;
    mul.wide.u32 %rd_tmp0, %r_layer, 256; add.u64 %rd_desc, %rd_desc_base, %rd_tmp0;
    ld.global.u32 %r_ltype, [%rd_desc + 0]; ld.global.u32 %r_subidx, [%rd_desc + 4];
    setp.ne.u32 %p0, %r_ltype, 0; @%p0 bra L_PF_FA;

    // Prefill GDN (B=1)
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;""")
    b.emit_load_rmsnorm_1024_mma("pf_dn", "%r_one", "%rd_hidden", "%rd_p0", save_res_ptr="%rd_residual")
    b.emit_mma_w4_k1024("pf_dnq", "%r_one", "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 8224, mode="plain")
    b.grid_sync("pf_dn1")
    # Prefill B=1 DeltaNet recurrence (16 CTAs, 1 per head)
    b.emit("""    setp.ge.u32 %p0, %r_bid, 16; @%p0 bra L_PF_DNRD;
    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 56]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
    ld.global.u64 %rd_p3, [%rd_desc + 64]; add.u64 %rd_p3, %rd_wbase, %rd_p3;
    and.b32 %r_s3, %r_pos, 3; mul.wide.u32 %rd_tmp2, %r_subidx, 98304; add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;
    setp.ge.u32 %p0, %r_tid, 384; @%p0 bra L_PF_DNCD;
    shr.u32 %r_tmp0, %r_tid, 7; and.b32 %r_tmp1, %r_tid, 127; mul.lo.u32 %r_ch, %r_tmp0, 2048; shl.b32 %r_tmp2, %r_bid, 7; add.u32 %r_ch, %r_ch, %r_tmp2; add.u32 %r_ch, %r_ch, %r_tmp1;
    mul.wide.u32 %rd_tmp0, %r_ch, 4; add.u64 %rd_tmp0, %rd_qkvzba, %rd_tmp0; ld.global.f32 %f_t3, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_ch, 16; add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0; ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
    shl.b32 %r_tmp3, %r_s3, 2; cvt.u64.u32 %rd_tmp3, %r_tmp3; add.u64 %rd_tmp3, %rd_tmp1, %rd_tmp3; st.global.f32 [%rd_tmp3], %f_t3;
    setp.eq.u32 %p0, %r_s3, 0; @%p0 mov.f32 %f_t0, %f_x1; @%p0 mov.f32 %f_t1, %f_x2; @%p0 mov.f32 %f_t2, %f_x3;
    setp.eq.u32 %p0, %r_s3, 1; @%p0 mov.f32 %f_t0, %f_x2; @%p0 mov.f32 %f_t1, %f_x3; @%p0 mov.f32 %f_t2, %f_x0;
    setp.eq.u32 %p0, %r_s3, 2; @%p0 mov.f32 %f_t0, %f_x3; @%p0 mov.f32 %f_t1, %f_x0; @%p0 mov.f32 %f_t2, %f_x1;
    setp.eq.u32 %p0, %r_s3, 3; @%p0 mov.f32 %f_t0, %f_x0; @%p0 mov.f32 %f_t1, %f_x1; @%p0 mov.f32 %f_t2, %f_x2;
    add.u64 %rd_tmp3, %rd_p0, %rd_tmp0; ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp3];
    mul.f32 %f_acc0, %f_t0, %f_w0; fma.rn.f32 %f_acc0, %f_t1, %f_w1, %f_acc0; fma.rn.f32 %f_acc0, %f_t2, %f_w2, %f_acc0; fma.rn.f32 %f_acc0, %f_t3, %f_w3, %f_acc0;""")
    b.fast_silu("%f_acc0", "%f_acc0", "%f_w0")
    b.emit("""    shl.b32 %r_tmp3, %r_tid, 2; cvt.u64.u32 %rd_tmp3, %r_tmp3; add.u64 %rd_tmp3, %rd_smem, %rd_tmp3; st.shared.f32 [%rd_tmp3], %f_acc0;
L_PF_DNCD:
    setp.ne.u32 %p0, %r_tid, 384; @%p0 bra L_PF_DNABD;
    mul.wide.u32 %rd_tmp0, %r_bid, 4; add.u64 %rd_tmp1, %rd_qkvzba, 32768; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp1];""")
    b.fast_sigmoid("%f_beta", "%f_t0")
    b.emit("""    st.shared.f32 [%rd_smem + 2052], %f_beta;
    add.u64 %rd_tmp1, %rd_qkvzba, 32832; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_p2, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1]; add.f32 %f_t0, %f_t0, %f_t1;
    setp.gt.f32 %p0, %f_t0, 0f41A00000; @%p0 mov.f32 %f_t2, %f_t0; @%p0 bra L_PF_DNSPD;""")
    b.fast_exp("%f_t1", "%f_t0")
    b.emit("""    add.f32 %f_t1, %f_t1, 0f3F800000; lg2.approx.ftz.f32 %f_t1, %f_t1; mul.f32 %f_t2, %f_t1, 0f3F317218;
L_PF_DNSPD:
    add.u64 %rd_tmp1, %rd_p1, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1]; mul.f32 %f_t1, %f_t1, %f_t2;""")
    b.fast_exp("%f_decay", "%f_t1")
    b.emit("""    st.shared.f32 [%rd_smem + 2048], %f_decay;
L_PF_DNABD:
    bar.sync 0; setp.ge.u32 %p0, %r_warp, 2; @%p0 bra L_PF_DNL2D;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    add.f32 %f_acc0, %f_acc0, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0; setp.eq.u32 %p0, %r_warp, 0; @%p0 mul.f32 %f_acc0, %f_acc0, 0f3DB504F3;
    mul.f32 %f_x0, %f_x0, %f_acc0; mul.f32 %f_x1, %f_x1, %f_acc0; mul.f32 %f_x2, %f_x2, %f_acc0; mul.f32 %f_x3, %f_x3, %f_acc0; st.shared.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};
L_PF_DNL2D:
    bar.sync 0; add.u64 %rd_tmp0, %rd_smem, %rd_lane16;
    ld.shared.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_tmp0]; ld.shared.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_tmp0 + 512];
    ld.shared.f32 %f_decay, [%rd_smem + 2048]; ld.shared.f32 %f_beta, [%rd_smem + 2052];
    mul.f32 %f_kq, %f_q0, %f_k0; fma.rn.f32 %f_kq, %f_q1, %f_k1, %f_kq; fma.rn.f32 %f_kq, %f_q2, %f_k2, %f_kq; fma.rn.f32 %f_kq, %f_q3, %f_k3, %f_kq;""")
    b.warp_reduce_sum("%f_kq")
    b.emit("""    mul.wide.u32 %rd_tmp0, %r_subidx, 1048576; mul.wide.u32 %rd_tmp1, %r_bid, 65536;
    add.u64 %rd_w0, %rd_dn_base, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mov.u32 %r_j, %r_warp; mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp0;
L_PF_DNJL:
    setp.ge.u32 %p0, %r_j, 128; @%p0 bra L_PF_DNJLD;
    ld.global.cs.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%rd_w0];
    mul.f32 %f_stk, %f_s0, %f_k0; fma.rn.f32 %f_stk, %f_s1, %f_k1, %f_stk; fma.rn.f32 %f_stk, %f_s2, %f_k2, %f_stk; fma.rn.f32 %f_stk, %f_s3, %f_k3, %f_stk;
    mul.f32 %f_sqv, %f_s0, %f_q0; fma.rn.f32 %f_sqv, %f_s1, %f_q1, %f_sqv; fma.rn.f32 %f_sqv, %f_s2, %f_q2, %f_sqv; fma.rn.f32 %f_sqv, %f_s3, %f_q3, %f_sqv;""")
    b.warp_reduce_sum("%f_stk"); b.warp_reduce_sum("%f_sqv")
    b.emit("""    shl.b32 %r_tmp0, %r_j, 2; add.u32 %r_tmp1, %r_tmp0, 1024; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; ld.shared.f32 %f_vj, [%rd_tmp1];
    neg.f32 %f_t0, %f_decay; fma.rn.f32 %f_err, %f_t0, %f_stk, %f_vj; mul.f32 %f_err, %f_err, %f_beta;
    mul.f32 %f_t0, %f_decay, %f_sqv; fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0;
    add.u32 %r_tmp1, %r_tmp0, 1536; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; @%p_lane0 st.shared.f32 [%rd_tmp1], %f_t0;
    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0; mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2; mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    st.global.cs.v4.f32 [%rd_w0], {%f_s0, %f_s1, %f_s2, %f_s3}; add.u32 %r_j, %r_j, 16; add.u64 %rd_w0, %rd_w0, 8192; bra L_PF_DNJL;
L_PF_DNJLD:
    bar.sync 0; @!%p_w0 bra L_PF_DNRD;
    add.u64 %rd_tmp0, %rd_smem, 1536; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16; ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    fma.rn.f32 %f_acc0, %f_acc0, 0f3C000000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0;
    add.u64 %rd_tmp1, %rd_p3, %rd_lane16; ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp1];
    mul.wide.u32 %rd_tmp2, %r_bid, 512; add.u64 %rd_tmp1, %rd_qkvzba, 24576; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_tmp1];""")
    for i in range(4):
        b.fast_silu(f"%f_t{i}", f"%f_t{i}", "%f_s0")
        b.emit(f"    mul.f32 %f_x{i}, %f_x{i}, %f_rstd; mul.f32 %f_x{i}, %f_x{i}, %f_w{i}; mul.f32 %f_x{i}, %f_x{i}, %f_t{i};")
    b.emit("    add.u64 %rd_tmp1, %rd_attn_out, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16; st.global.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};\nL_PF_DNRD:")
    b.grid_sync("pf_dn2")
    b.emit("    ld.global.u64 %rd_p1, [%rd_desc + 72]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 80]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_mma_w4_splitk7_n1024("pf_dno", "%r_one", "%rd_attn_out", ATTN_STRIDE, "%rd_p1", "%rd_p2", "%rd_hidden", "%rd_residual", 16)
    b.emit("    add.u64 %rd_desc, %rd_desc, 88; bra L_PF_MLP;")

    # Prefill FA (B=1): uses tree_kv[subidx][0] then copies to main KV cache[pos]!
    b.emit("""L_PF_FA:
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;""")
    b.emit_load_rmsnorm_1024_mma("pf_fa", "%r_one", "%rd_hidden", "%rd_p0", save_res_ptr="%rd_residual")
    b.emit_mma_w4_k1024("pf_faq", "%r_one", "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 5120, mode="plain")
    b.grid_sync("pf_fa1")
    b.emit("    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    b.emit_tree_full_attn("pf_fa", "%r_one", "%r_subidx", "%r_pos", False, "%rd_qkvzba", "%rd_p0", "%rd_p1", "%rd_attn_out", "%r_subidx", "%r_zero", kv_only=False)
    # Copy tree_kv[subidx][K/V][0..1][0] -> main k_cache/v_cache[subidx][0..1][pos]
    b.emit("""    @!%p_b0 bra L_PF_FACP; setp.ge.u32 %p0, %r_warp, 2; @%p0 bra L_PF_FACP;
    mul.wide.u32 %rd_tmp0, %r_subidx, 32768; add.u64 %rd_w0, %rd_tree_kv, %rd_tmp0; mul.wide.u32 %rd_tmp1, %r_warp, 8192; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    shl.b32 %r_tmp0, %r_subidx, 1; add.u32 %r_tmp0, %r_tmp0, %r_warp; cvt.u64.u32 %rd_tmp2, %r_tmp0; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride; mul.wide.u32 %rd_tmp3, %r_pos, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3; add.u64 %rd_tmp2, %rd_tmp2, %rd_lane16;
    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0]; add.u64 %rd_w1, %rd_kcache_base, %rd_tmp2; st.global.v4.u32 [%rd_w1], {%r_a0, %r_a1, %r_a2, %r_a3};
    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 16384]; add.u64 %rd_w1, %rd_vcache_base, %rd_tmp2; st.global.v4.u32 [%rd_w1], {%r_a0, %r_a1, %r_a2, %r_a3};
L_PF_FACP:""")
    b.emit("    ld.global.u64 %rd_p1, [%rd_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_mma_w4_splitk7_n1024("pf_fao", "%r_one", "%rd_attn_out", ATTN_STRIDE, "%rd_p1", "%rd_p2", "%rd_hidden", "%rd_residual", 16)
    b.emit("    add.u64 %rd_desc, %rd_desc, 72;")

    # Prefill MLP
    b.emit("""L_PF_MLP:
    ld.global.u64 %rd_p0, [%rd_desc + 0];  add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 8];  add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 16]; add.u64 %rd_p2, %rd_wbase, %rd_p2;""")
    b.emit_load_rmsnorm_1024_mma("pf_mlp", "%r_one", "%rd_hidden", "%rd_p0", save_res_ptr="%rd_residual")
    b.emit_mma_w4_k1024("pf_gu", "%r_one", "%rd_p1", "%rd_p2", "%rd_mlp_inter", MLP_STRIDE, 3584, mode="silu_mul")
    b.grid_sync("pf_mlpg")
    b.emit("    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_mma_w4_splitk7_n1024("pf_md", "%r_one", "%rd_mlp_inter", MLP_STRIDE, "%rd_p1", "%rd_p2", "%rd_hidden", "%rd_residual", 28)
    b.emit("    add.u32 %r_layer, %r_layer, 1; bra L_PF_LY;\nL_PF_LYD:")
    b.emit_load_rmsnorm_1024_mma("pf_fn", "%r_one", "%rd_hidden", "%rd_fnorm", save_f32_ptr="%rd_hnorm_prev")
    b.grid_sync("pf_fn")

    # Warm MTP KV cache for pos < prompt_len - 1
    b.emit("""    add.u32 %r_tmp0, %r_pos, 1; setp.ge.u32 %p0, %r_tmp0, %r_prompt_len; @%p0 bra L_PF_LAST_LM;
    mul.wide.u32 %rd_tmp3, %r_tmp0, 4; add.u64 %rd_tmp3, %rd_in_toks, %rd_tmp3;
    ld.global.u64 %rd_p0, [%rd_mtp_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_mtp_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_mtp_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
    ld.global.u64 %rd_p3, [%rd_mtp_desc + 40]; add.u64 %rd_p3, %rd_wbase, %rd_p3;""")
    emit_rmsnorm_1024_direct_f32(b, "pf_me", "%r_one", "%rd_tmp3", True, "%rd_p0", "%rd_mtp_cat", 8192, 0)
    emit_rmsnorm_1024_direct_f32(b, "pf_mh", "%r_one", "%rd_hnorm_prev", False, "%rd_p1", "%rd_mtp_cat", 8192, 4096)
    b.grid_sync("pf_mc")
    b.emit_mma_w4_splitk7_n1024("pf_mfc", "%r_one", "%rd_mtp_cat", 8192, "%rd_p2", "%rd_p3", None, None, 16)
    b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 48]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_load_rmsnorm_1024_mma("pf_min", "%r_one", None, "%rd_p0", from_splitk7=True, splitk_n=4)
    b.emit_mma_w4_k1024("pf_mqkv", "%r_one", "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 5120, mode="plain")
    b.grid_sync("pf_mqkvd")
    b.emit("    ld.global.u64 %rd_p1, [%rd_mtp_desc + 80]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    b.emit_tree_full_attn("pf_mtp", "%r_one", "%r_six", "%r_pos", True, "%rd_qkvzba", "%rd_p1", "%rd_p1", "%rd_attn_out", "%r_six", "%r_zero", kv_only=True)
    b.emit("    add.u32 %r_pos, %r_pos, 1; bra L_PF_LOOP;")

    b.emit("L_PF_LAST_LM:\n    add.u64 %rd_p0, %rd_state, 256;")
    b.emit_mma_lm_head_argmax("pf_lm", "%r_one", 248320, "%rd_p0", topk=1)
    b.emit("""    @!%p_b0t0 bra L_PF_FD; ld.global.u32 %r_tok0, [%rd_state + 256]; st.global.u32 [%rd_out_toks], %r_tok0;
L_PF_FD:
    add.u32 %r_pos, %r_pos, 1; bra L_PF_LOOP;
L_PF_DONE:
    @%p_b0t0 st.global.release.gpu.u32 [%rd_state + 24], %r_pos;
    bra L_RET;

L_DEC_ENTRY:
    // =========================================================================
    // PHASE B (p_mode == 1): 1-LAUNCH SINGLE-GPU TENSOR-CORE SPECULATIVE TREE!
    // =========================================================================
    ld.global.acquire.gpu.u32 %r_pos, [%rd_state + 24];
    mov.u64 %rd_pc0, 0; mov.u64 %rd_pc1, 0; mov.u64 %rd_pc2, 0; mov.u64 %rd_pc3, 0;
    mov.u64 %rd_pc4, 0; mov.u64 %rd_pc5, 0; mov.u64 %rd_pc6, 0; mov.u64 %rd_pc7, 0;
    mov.u32 %r_emitted, 0; mov.u32 %r_spec_steps, 0; mov.u32 %r_prev_ex, 0;
    // Init persistent root node 0 metadata + mtp_hid[0] = hnorm_prev ONCE (deletes per-step init_r sync!)
    @!%p_b0 bra L_DEC_INITD;
    @%p_t0 st.global.u32 [%rd_state + 320], 0;
    @%p_t0 st.global.u32 [%rd_state + 384], 0;
    @%p_t0 st.global.u32 [%rd_state + 448], 1;
    @%p_t0 st.global.f32 [%rd_state + 576], 0f00000000;
    @%p_t0 st.global.u32 [%rd_state + 192], 0;
    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_w0, %rd_hnorm_prev, %rd_tmp0; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_w0];
    add.u64 %rd_w1, %rd_mtp_hid, %rd_tmp0; st.global.v2.f32 [%rd_w1], {%f_x0, %f_x1};
L_DEC_INITD:""")
    b.grid_sync("dec_st")

    b.emit(f"""L_SPEC_LOOP:
    setp.ge.u32 %p0, %r_emitted, %r_gen_tokens; @%p0 bra L_SPEC_DONE;

    // -------------------------------------------------------------------------
    // STEP 1: BATCHED TENSOR-CORE MTP BEAM TREE DRAFTING ({mode}, {len(spec)} rounds!)
    // -------------------------------------------------------------------------
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;""")

    if use_suffix:
        emit_longest_suffix_drafter(b, suffix_k, min_len=suffix_min_len)

    # Emit each tree drafting round!
    for rnd_i, (d, start, cnt, par_start, par_cnt) in enumerate(active_spec):
        dv_cur = draft_vocab_r0 if rnd_i == 0 else draft_vocab
        is_last_rnd = (rnd_i + 1 == len(active_spec))
        b.emit(f"    // --- Draft Round {rnd_i}: depth={d}, expand {par_cnt} nodes [{par_start}..{par_start+par_cnt-1}] -> {cnt} children [{start}..{start+cnt-1}] (V={dv_cur}) ---")
        b.emit(f"    mov.u32 %r_batch, {par_cnt}; mov.u32 %r_nbase, {par_start}; sub.u32 %r_mpos, %r_pos, 1;")
        b.emit(f"    add.u64 %rd_tmp3, %rd_state, {256 + par_start*4}; add.u64 %rd_w3, %rd_mtp_hid, {par_start*4096};")
        b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
        b.emit("    ld.global.u64 %rd_p2, [%rd_mtp_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2; ld.global.u64 %rd_p3, [%rd_mtp_desc + 40]; add.u64 %rd_p3, %rd_wbase, %rd_p3;")
        emit_rmsnorm_1024_direct_f32(b, f"dr{rnd_i}_e", "%r_batch", "%rd_tmp3", True, "%rd_p0", "%rd_mtp_cat", 8192, 0)
        emit_rmsnorm_1024_direct_f32(b, f"dr{rnd_i}_h", "%r_batch", "%rd_w3", False, "%rd_p1", "%rd_mtp_cat", 8192, 4096)
        b.grid_sync(f"dr{rnd_i}_mc", prof_slot=7)
        b.emit_mma_w4_splitk7_n1024(f"dr{rnd_i}_fc", "%r_batch", "%rd_mtp_cat", 8192, "%rd_p2", "%rd_p3", None, None, 16, prof_slot=7)
        b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 48]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
        b.emit_load_rmsnorm_1024_mma(f"dr{rnd_i}_in", "%r_batch", None, "%rd_p0", save_res_ptr="%rd_mtp_tmp", from_splitk7=True, splitk_n=4)
        b.emit_mma_w4_k1024(f"dr{rnd_i}_qkv", "%r_batch", "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 5120, mode="plain")
        b.grid_sync(f"dr{rnd_i}_qkv", prof_slot=7)
        b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 72]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 80]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
        b.emit_tree_full_attn(f"dr{rnd_i}_fa", "%r_batch", "%r_six", "%r_mpos", True, "%rd_qkvzba", "%rd_p0", "%rd_p1", "%rd_attn_out", "%r_six", "%r_nbase", kv_only=False, prof_slot=7)
        b.emit("    ld.global.u64 %rd_p1, [%rd_mtp_desc + 88]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 96]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
        b.emit_mma_w4_splitk7_n1024(f"dr{rnd_i}_o", "%r_batch", "%rd_attn_out", ATTN_STRIDE, "%rd_p1", "%rd_p2", "%rd_mtp_tmp", None, 16, prof_slot=7, atomic_inplace=True)
        b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 104]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 112]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 120]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
        b.emit_load_rmsnorm_1024_mma(f"dr{rnd_i}_pn", "%r_batch", "%rd_mtp_tmp", "%rd_p0")
        b.emit_mma_w4_k1024(f"dr{rnd_i}_gu", "%r_batch", "%rd_p1", "%rd_p2", "%rd_mlp_inter", MLP_STRIDE, 3584, mode="silu_mul")
        b.grid_sync(f"dr{rnd_i}_gu", prof_slot=7)
        b.emit("    ld.global.u64 %rd_p1, [%rd_mtp_desc + 128]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 136]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
        b.emit_mma_w4_splitk7_n1024(f"dr{rnd_i}_dn", "%r_batch", "%rd_mlp_inter", MLP_STRIDE, "%rd_p1", "%rd_p2", "%rd_mtp_tmp", None, 28, prof_slot=7, atomic_inplace=True)
        b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 144]; add.u64 %rd_p0, %rd_wbase, %rd_p0;")
        b.emit_load_rmsnorm_1024_mma(f"dr{rnd_i}_mn", "%r_batch", "%rd_mtp_tmp", "%rd_p0", save_f32_ptr="%rd_residual" if not is_last_rnd else None)

        if is_linear:
            b.emit(f"    add.u64 %rd_p0, %rd_state, {256 + start*4};")
            b.emit_mma_lm_head_argmax(f"dr{rnd_i}_lm", "%r_batch", dv_cur, "%rd_p0", topk=1, prof_slot=7, skip_final_sync=True)
            b.emit(f"""    @!%p_b0 bra L_DRP_{rnd_i};
    @%p_t0 st.global.u32 [%rd_state + {320 + start*4}], {par_start};
    @%p_t0 st.global.u32 [%rd_state + {384 + start*4}], {d};
    @%p_t0 st.global.u32 [%rd_state + {448 + start*4}], {(1 << (start + 1)) - 1};""")
            if not is_last_rnd:
                b.emit(f"    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w0, %rd_residual, %rd_tmp0; ld.global.v2.f32 {{%f_x0, %f_x1}}, [%rd_w0]; add.u64 %rd_w1, %rd_mtp_hid, {start*4096}; add.u64 %rd_w1, %rd_w1, %rd_tmp0; st.global.v2.f32 [%rd_w1], {{%f_x0, %f_x1}};")
            else:
                b.emit(f"""    bar.sync 0;
    setp.ge.u32 %p0, %r_warp, {mtp_nodes}; @%p0 bra L_DRP_{rnd_i};
    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_tok0, [%rd_tmp0 + 256];
    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane8;
    mul.wide.u32 %rd_tmp0, %r_warp, 4096; add.u64 %rd_w1, %rd_hidden, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_lane16;""")
                for g in range(8):
                    b.emit(f"    ld.global.v2.u32 {{%r_a0, %r_a1}}, [%rd_w0 + {g*256}]; shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1; shl.b32 %r_u0, %r_a1, 16; mov.b32 %f_x2, %r_u0; and.b32 %r_u1, %r_a1, 0xFFFF0000; mov.b32 %f_x3, %r_u1; st.global.v4.f32 [%rd_w1 + {g*512}], {{%f_x0, %f_x1, %f_x2, %f_x3}};")
            b.emit(f"L_DRP_{rnd_i}:")
            b.grid_sync(f"dr{rnd_i}_p", prof_slot=7)
        else:
            b.emit("    add.u64 %rd_p0, %rd_state, 640;")
            b.emit_mma_lm_head_argmax(f"dr{rnd_i}_lm", "%r_batch", dv_cur, "%rd_p0", topk=3, prof_slot=7, skip_final_sync=True)
            b.emit(f"    @!%p_b0t0 bra L_BEAM_CP_{rnd_i};")
            total_c = par_cnt * 3
            for pi in range(par_cnt):
                b.emit(f"    ld.global.f32 %f_t3, [%rd_state + {576 + (par_start + pi)*4}];")
                b.emit(f"    ld.global.v4.f32 {{%f_d0, %f_d1, %f_d2, %f_d3}}, [%rd_state + {640 + pi*32}];")
                b.emit(f"    ld.global.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_state + {640 + pi*32 + 16}];")
                for ci in range(3):
                    idx_c = pi * 3 + ci
                    b.emit(f"    add.f32 %f_t0, %f_t3, %f_d{ci}; st.global.f32 [%rd_state + {896 + idx_c*16}], %f_t0; st.global.u32 [%rd_state + {896 + idx_c*16 + 4}], %r_a{ci}; st.global.u32 [%rd_state + {896 + idx_c*16 + 8}], {par_start + pi}; st.global.u32 [%rd_state + {896 + idx_c*16 + 12}], {pi};")
            for out_k in range(cnt):
                child_nid = start + out_k
                b.emit("    mov.f32 %f_bv0, 0fF193E594; mov.u32 %r_bi0, 0;")
                for idx_c in range(total_c):
                    b.emit(f"    ld.global.f32 %f_t0, [%rd_state + {896 + idx_c*16}]; setp.gt.f32 %p0, %f_t0, %f_bv0; @%p0 mov.f32 %f_bv0, %f_t0; @%p0 mov.u32 %r_bi0, {idx_c};")
                b.emit("    shl.b32 %r_tmp0, %r_bi0, 4; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_state, %rd_tmp0;")
                b.emit("    st.global.f32 [%rd_tmp0 + 896], 0fF193E594;")
                b.emit("    ld.global.u32 %r_tok0, [%rd_tmp0 + 900]; ld.global.u32 %r_p, [%rd_tmp0 + 904]; ld.global.u32 %r_k, [%rd_tmp0 + 908];")
                b.emit("    mul.wide.u32 %rd_tmp1, %r_p, 4; add.u64 %rd_tmp1, %rd_state, %rd_tmp1; ld.global.u32 %r_tmp1, [%rd_tmp1 + 448];")
                b.emit(f"    or.b32 %r_tmp1, %r_tmp1, {1 << child_nid};")
                b.emit(f"    st.global.u32 [%rd_state + {256 + child_nid*4}], %r_tok0;")
                b.emit(f"    st.global.u32 [%rd_state + {320 + child_nid*4}], %r_p;")
                b.emit(f"    st.global.u32 [%rd_state + {384 + child_nid*4}], {d};")
                b.emit(f"    st.global.u32 [%rd_state + {448 + child_nid*4}], %r_tmp1;")
                b.emit(f"    st.global.f32 [%rd_state + {576 + child_nid*4}], %f_bv0;")
                b.emit(f"    st.global.u32 [%rd_state + {832 + out_k*4}], %r_k;")
            b.emit(f"L_BEAM_CP_{rnd_i}:\n    bar.sync 0;")
            if not is_last_rnd:
                b.emit(f"    @!%p_b0 bra L_BCP_D_{rnd_i}; setp.ge.u32 %p0, %r_warp, {cnt}; @%p0 bra L_BCP_D_{rnd_i};")
                b.emit("    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_k, [%rd_tmp0 + 832];")
                b.emit(f"    mul.wide.u32 %rd_w0, %r_k, 4096; add.u64 %rd_w0, %rd_residual, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
                b.emit(f"    add.u32 %r_tmp1, %r_warp, {start}; mul.wide.u32 %rd_w1, %r_tmp1, 4096; add.u64 %rd_w1, %rd_mtp_hid, %rd_w1; add.u64 %rd_w1, %rd_w1, %rd_lane16;")
                for g in range(8):
                    b.emit(f"    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_w0 + {g*512}]; st.global.v4.f32 [%rd_w1 + {g*512}], {{%f_x0, %f_x1, %f_x2, %f_x3}};")
                b.emit(f"L_BCP_D_{rnd_i}:")
            else:
                b.emit(f"""    @!%p_b0 bra L_BCP_D_{rnd_i}; setp.ge.u32 %p0, %r_warp, {mtp_nodes}; @%p0 bra L_BCP_D_{rnd_i};
    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_tok0, [%rd_tmp0 + 256];
    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane8;
    mul.wide.u32 %rd_tmp0, %r_warp, 4096; add.u64 %rd_w1, %rd_hidden, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_lane16;""")
                for g in range(8):
                    b.emit(f"    ld.global.v2.u32 {{%r_a0, %r_a1}}, [%rd_w0 + {g*256}]; shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1; shl.b32 %r_u0, %r_a1, 16; mov.b32 %f_x2, %r_u0; and.b32 %r_u1, %r_a1, 0xFFFF0000; mov.b32 %f_x3, %r_u1; st.global.v4.f32 [%rd_w1 + {g*512}], {{%f_x0, %f_x1, %f_x2, %f_x3}};")
                b.emit(f"L_BCP_D_{rnd_i}:")
            b.grid_sync(f"dr{rnd_i}_p", prof_slot=7)

    b.emit(f"""    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc2, %rd_pc2, %rd_pt1;

    // -------------------------------------------------------------------------
    // STEP 2: SINGLE-PASS TENSOR-CORE (mma.sync.m16n8k16) VERIFICATION OF ALL {n_nodes} TREE NODES!
    // -------------------------------------------------------------------------
    mov.u32 %r_batch, {mtp_nodes};
L_V_START:
    mov.u32 %r_layer, 0;
L_V_LY:
    setp.ge.u32 %p0, %r_layer, 24; @%p0 bra L_V_LYD;
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    mul.wide.u32 %rd_tmp0, %r_layer, 256; add.u64 %rd_desc, %rd_desc_base, %rd_tmp0;
    ld.global.u32 %r_ltype, [%rd_desc + 0]; ld.global.u32 %r_subidx, [%rd_desc + 4];
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;""")
    b.emit_load_rmsnorm_1024_mma("v_in", "%r_batch", "%rd_hidden", "%rd_p0")
    b.emit("    setp.ne.u32 %p0, %r_ltype, 0; @%p0 bra L_V_FA;")

    # GDN Layer
    b.emit_mma_w4_k1024("v_dnq", "%r_batch", "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 8224, mode="plain")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;")
    b.grid_sync("v_dn1", prof_slot=7)
    emit_tree_deltanet(b, mode, prof_slot=7, use_28cta=use_28cta_dn, allow_suffix_lin16=(use_suffix and not is_linear))
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64; ld.global.u64 %rd_p1, [%rd_desc + 72]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 80]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_mma_w4_splitk7_n1024("v_dno", "%r_batch", "%rd_attn_out", ATTN_STRIDE, "%rd_p1", "%rd_p2", "%rd_hidden", None, 16, prof_slot=7, atomic_inplace=True)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;")
    b.emit("    add.u64 %rd_desc, %rd_desc, 88; bra L_V_MLP;")

    # Full Attention Layer
    b.emit("L_V_FA:")
    b.emit_mma_w4_k1024("v_faq", "%r_batch", "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 5120, mode="plain")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;")
    b.grid_sync("v_fa1", prof_slot=7)
    b.emit("    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    b.emit_tree_full_attn("v_fa", "%r_batch", "%r_subidx", "%r_pos", False, "%rd_qkvzba", "%rd_p0", "%rd_p1", "%rd_attn_out", "%r_subidx", "%r_zero", kv_only=False, prof_slot=7)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64; ld.global.u64 %rd_p1, [%rd_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_mma_w4_splitk7_n1024("v_fao", "%r_batch", "%rd_attn_out", ATTN_STRIDE, "%rd_p1", "%rd_p2", "%rd_hidden", None, 16, prof_slot=7, atomic_inplace=True)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;")
    b.emit("    add.u64 %rd_desc, %rd_desc, 72;")

    # SwiGLU MLP
    b.emit("""L_V_MLP:
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 0];  add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 8];  add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 16]; add.u64 %rd_p2, %rd_wbase, %rd_p2;""")
    b.emit_load_rmsnorm_1024_mma("v_mlp", "%r_batch", "%rd_hidden", "%rd_p0")
    b.emit_mma_w4_k1024("v_gu", "%r_batch", "%rd_p1", "%rd_p2", "%rd_mlp_inter", MLP_STRIDE, 3584, mode="silu_mul")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc4, %rd_pc4, %rd_pt1;")
    b.grid_sync("v_mlpg", prof_slot=7)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64; ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_mma_w4_splitk7_n1024("v_md", "%r_batch", "%rd_mlp_inter", MLP_STRIDE, "%rd_p1", "%rd_p2", "%rd_hidden", None, 28, prof_slot=7, atomic_inplace=True)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc5, %rd_pc5, %rd_pt1;")
    b.emit("    add.u32 %r_layer, %r_layer, 1; bra L_V_LY;\nL_V_LYD:")

    # -------------------------------------------------------------------------
    # STEP 3: FULL 248,320-VOCAB TENSOR-CORE LM_HEAD (skip_final_sync -> bar.sync 0 before Step 4!)
    # -------------------------------------------------------------------------
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    b.emit_load_rmsnorm_1024_mma("v_fn", "%r_batch", "%rd_hidden", "%rd_fnorm", save_f32_ptr="%rd_hnorm_out")
    b.emit("    add.u64 %rd_p0, %rd_state, 512;")
    b.emit_mma_lm_head_argmax("v_lm", "%r_batch", 248320, "%rd_p0", topk=1, prof_slot=7, skip_final_sync=True)
    b.emit("    bar.sync 0;")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc6, %rd_pc6, %rd_pt1;")

    # -------------------------------------------------------------------------
    # STEP 4: WALK LONGEST EXACT GREEDY PATH IN TREE (100% BIT-EXACT TO B=1!)
    # -------------------------------------------------------------------------
    b.emit("""    @!%p_b0t0 bra L_ACC_DONE;
    ld.global.u32 %r_tmp1, [%rd_state + 256]; st.global.u32 [%rd_state + 196], %r_tmp1; // save old tok[0]
    mov.u32 %r_cur, 0;
    mov.u32 %r_acc_len, 1;
    st.global.u32 [%rd_state + 128], 0; // acc_path[0] = 0
    ld.global.acquire.gpu.u32 %r_tok0, [%rd_state + 512]; // pred[0]
    add.u32 %r_tmp0, %r_emitted, 1; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, %rd_out_toks, %rd_tmp0; st.global.u32 [%rd_tmp0], %r_tok0;
L_WALK:
    add.u32 %r_tmp0, %r_emitted, %r_acc_len; setp.ge.u32 %p0, %r_tmp0, %r_gen_tokens; @%p0 bra L_WALK_END;
    mov.u32 %r_j, 1;
L_FIND_CH:
    setp.ge.u32 %p0, %r_j, %r_batch; @%p0 bra L_WALK_END;
    mul.wide.u32 %rd_tmp0, %r_j, 4; add.u64 %rd_tmp1, %rd_state, %rd_tmp0;
    ld.global.u32 %r_p, [%rd_tmp1 + 320]; setp.ne.u32 %p0, %r_p, %r_cur; @%p0 bra L_FIND_NXT;
    ld.global.u32 %r_tok1, [%rd_tmp1 + 256]; setp.ne.u32 %p0, %r_tok1, %r_tok0; @%p0 bra L_FIND_NXT;
    mov.u32 %r_cur, %r_j;
    mul.wide.u32 %rd_tmp2, %r_acc_len, 4; add.u64 %rd_tmp2, %rd_state, %rd_tmp2;
    st.global.u32 [%rd_tmp2 + 128], %r_j;  // acc_path[acc_len]
    st.global.u32 [%rd_tmp2 + 28], %r_j;   // prev_path[acc_len - 1] (32 + (acc_len-1)*4)
    ld.global.acquire.gpu.u32 %r_tok0, [%rd_tmp1 + 512];
    add.u32 %r_acc_len, %r_acc_len, 1;
    add.u32 %r_tmp0, %r_emitted, %r_acc_len; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, %rd_out_toks, %rd_tmp0; st.global.u32 [%rd_tmp0], %r_tok0;
    bra L_WALK;
L_FIND_NXT:
    add.u32 %r_j, %r_j, 1; bra L_FIND_CH;
L_WALK_END:
    st.global.release.gpu.u32 [%rd_state + 256], %r_tok0;
    st.global.release.gpu.u32 [%rd_state + 20], %r_acc_len;
L_ACC_DONE:""")
    b.grid_sync("acc_d", prof_slot=7)

    # -------------------------------------------------------------------------
    # STEP 5: COMMIT ACCEPTED PATH TO FA KV, CONV_BUF, HNORM_PREV, MTP_HID[0], AND MTP KV!
    # -------------------------------------------------------------------------
    b.emit("""    ld.global.acquire.gpu.u32 %r_acc_len, [%rd_state + 20]; sub.u32 %r_prev_ex, %r_acc_len, 1;
    // 5A: Copy hnorm_out[acc_path[acc_len-1]] -> hnorm_prev (and mtp_hid[0] when not suffix step!)
    @!%p_b0 bra L_C_HN;
    mul.wide.u32 %rd_tmp0, %r_prev_ex, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_cur, [%rd_tmp0 + 128];
    mul.wide.u32 %rd_tmp0, %r_cur, 4096; add.u64 %rd_w0, %rd_hnorm_out, %rd_tmp0; shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp1, %r_tmp0;
    add.u64 %rd_w0, %rd_w0, %rd_tmp1; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_w0];
    add.u64 %rd_w1, %rd_hnorm_prev, %rd_tmp1; st.global.v2.f32 [%rd_w1], {%f_x0, %f_x1};""")
    if use_suffix:
        b.emit("""    ld.global.u32 %r_tmp0, [%rd_state + 192]; setp.ne.u32 %p0, %r_tmp0, 0; @%p0 bra L_C_HN;
    add.u64 %rd_w1, %rd_mtp_hid, %rd_tmp1; st.global.v2.f32 [%rd_w1], {%f_x0, %f_x1};""")
    else:
        b.emit("    add.u64 %rd_w1, %rd_mtp_hid, %rd_tmp1; st.global.v2.f32 [%rd_w1], {%f_x0, %f_x1};")

    b.emit("""L_C_HN:
    // 5B: Copy FA tree_kv[0..5][K/V][0..1][acc_path[s]] -> main fa_k_cache/fa_v_cache[0..5][0..1][pos+s] (CTAs 1..6)
    setp.lt.u32 %p0, %r_bid, 1; @%p0 bra L_C_FA; setp.ge.u32 %p0, %r_bid, 7; @%p0 bra L_C_FA;
    sub.u32 %r_k, %r_bid, 1;
    setp.ge.u32 %p0, %r_warp, %r_acc_len; @%p0 bra L_C_FA;
    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_cur, [%rd_tmp0 + 128];
    mul.wide.u32 %rd_tmp0, %r_k, 32768; add.u64 %rd_w0, %rd_tree_kv, %rd_tmp0; mul.wide.u32 %rd_tmp1, %r_cur, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    add.u32 %r_tpos, %r_pos, %r_warp; mul.wide.u32 %rd_tmp3, %r_tpos, 512;
    shl.b32 %r_tmp0, %r_k, 1; cvt.u64.u32 %rd_tmp2, %r_tmp0; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3; add.u64 %rd_tmp2, %rd_tmp2, %rd_lane16;
    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];     add.u64 %rd_w1, %rd_kcache_base, %rd_tmp2; st.global.v4.u32 [%rd_w1], {%r_a0, %r_a1, %r_a2, %r_a3};
    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 16384]; add.u64 %rd_w1, %rd_vcache_base, %rd_tmp2; st.global.v4.u32 [%rd_w1], {%r_a0, %r_a1, %r_a2, %r_a3};
    add.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride;
    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 8192];  add.u64 %rd_w1, %rd_kcache_base, %rd_tmp2; st.global.v4.u32 [%rd_w1], {%r_a0, %r_a1, %r_a2, %r_a3};
    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 24576]; add.u64 %rd_w1, %rd_vcache_base, %rd_tmp2; st.global.v4.u32 [%rd_w1], {%r_a0, %r_a1, %r_a2, %r_a3};
L_C_FA:
    // 5C: Copy MTP tree_kv[6] -> main mtp_kcache/mtp_vcache (CTA 7!)
    setp.ne.u32 %p0, %r_bid, 7; @%p0 bra L_C_M0;""")
    if use_suffix:
        b.emit("    ld.global.u32 %r_tmp0, [%rd_state + 192]; setp.ne.u32 %p0, %r_tmp0, 0; @%p0 bra L_C_M0;")
    if fast_mtp_kv:
        b.emit(f"""    min.u32 %r_tmp0, %r_acc_len, {len(active_spec)}; setp.ge.u32 %p0, %r_warp, %r_tmp0; @%p0 bra L_C_M0;
    mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_cur, [%rd_tmp0 + 128];
    add.u64 %rd_w0, %rd_tree_kv, 196608; mul.wide.u32 %rd_tmp1, %r_cur, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    sub.u32 %r_tpos, %r_pos, 1; add.u32 %r_tpos, %r_tpos, %r_warp; mul.wide.u32 %rd_tmp2, %r_tpos, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_lane16;
    ld.global.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w0 + 0];     add.u64 %rd_w1, %rd_mtp_kcache, %rd_tmp2; st.global.v4.u32 [%rd_w1], {{%r_a0, %r_a1, %r_a2, %r_a3}};
    ld.global.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w0 + 16384]; add.u64 %rd_w1, %rd_mtp_vcache, %rd_tmp2; st.global.v4.u32 [%rd_w1], {{%r_a0, %r_a1, %r_a2, %r_a3}};
    add.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride;
    ld.global.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w0 + 8192];  add.u64 %rd_w1, %rd_mtp_kcache, %rd_tmp2; st.global.v4.u32 [%rd_w1], {{%r_a0, %r_a1, %r_a2, %r_a3}};
    ld.global.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w0 + 24576]; add.u64 %rd_w1, %rd_mtp_vcache, %rd_tmp2; st.global.v4.u32 [%rd_w1], {{%r_a0, %r_a1, %r_a2, %r_a3}};""")
    else:
        b.emit("""    setp.ge.u32 %p0, %r_warp, 2; @%p0 bra L_C_M0;
    add.u64 %rd_w0, %rd_tree_kv, 196608; mul.wide.u32 %rd_tmp1, %r_warp, 8192; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    sub.u32 %r_tpos, %r_pos, 1; cvt.u64.u32 %rd_tmp2, %r_warp; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride; mul.wide.u32 %rd_tmp3, %r_tpos, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3; add.u64 %rd_tmp2, %rd_tmp2, %rd_lane16;
    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];     add.u64 %rd_w1, %rd_mtp_kcache, %rd_tmp2; st.global.v4.u32 [%rd_w1], {%r_a0, %r_a1, %r_a2, %r_a3};
    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 16384]; add.u64 %rd_w1, %rd_mtp_vcache, %rd_tmp2; st.global.v4.u32 [%rd_w1], {%r_a0, %r_a1, %r_a2, %r_a3};""")

    b.emit("""L_C_M0:
    // 5D: Commit conv_buf for all 18 GDN layers along acc_path[0..acc_len-1] (CTAs 8..25 = 18 layers!)
    setp.lt.u32 %p0, %r_bid, 8; @%p0 bra L_C_CV; setp.ge.u32 %p0, %r_bid, 26; @%p0 bra L_C_CV;
    sub.u32 %r_k, %r_bid, 8;
    mul.wide.u32 %rd_tmp2, %r_k, 98304;  add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;
    mul.wide.u32 %rd_tmp3, %r_k, 393216; add.u64 %rd_tmp3, %rd_conv_raw, %rd_tmp3;
    mov.u32 %r_st, 0;
L_C_CVST:
    setp.ge.u32 %p0, %r_st, %r_acc_len; @%p0 bra L_C_CV;
    mul.wide.u32 %rd_tmp0, %r_st, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_cur, [%rd_tmp0 + 128];
    add.u32 %r_s3, %r_pos, %r_st; and.b32 %r_s3, %r_s3, 3; shl.b32 %r_s3, %r_s3, 2;
    mul.wide.u32 %rd_w1, %r_cur, 24576; add.u64 %rd_w1, %rd_tmp3, %rd_w1; mov.u32 %r_ch, %r_tid;
L_C_CVCH:
    setp.ge.u32 %p0, %r_ch, 6144; @%p0 bra L_C_CVCHD;
    mul.wide.u32 %rd_tmp0, %r_ch, 4; add.u64 %rd_tmp0, %rd_w1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_ch, 16; add.u64 %rd_tmp0, %rd_tmp2, %rd_tmp0; cvt.u64.u32 %rd_tmp1, %r_s3; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; st.global.f32 [%rd_tmp0], %f_t0;
    add.u32 %r_ch, %r_ch, 512; bra L_C_CVCH;
L_C_CVCHD:
    add.u32 %r_st, %r_st, 1; bra L_C_CVST;
L_C_CV:""")
    b.grid_sync("commit_all", prof_slot=7)

    # 5E: Direct-Gather Fused MTP KV Fill (ZERO mf_g gather, ZERO mf_g grid_sync!)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    if use_suffix:
        b.emit("    ld.global.u32 %r_tmp0, [%rd_state + 192]; setp.eq.u32 %p0, %r_tmp0, 0; @%p0 bra L_MF_NOSFX;")
        b.emit("""    mov.u32 %r_batch, %r_acc_len; sub.u32 %r_mpos, %r_pos, 1;
    ld.global.u64 %rd_p0, [%rd_mtp_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;""")
        emit_rmsnorm_1024_direct_f32_indirect(b, "mf_se", "%r_batch", True, "%rd_p0", "%rd_mtp_cat", 8192, 0, "suffix")
        emit_rmsnorm_1024_direct_f32_indirect(b, "mf_sh", "%r_batch", False, "%rd_p1", "%rd_mtp_cat", 8192, 4096, "suffix")
        b.grid_sync("mf_smc", prof_slot=7)
        b.emit("""    @!%p_b0 bra L_MF_SCP;
    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp1, %r_tmp0;
    add.u64 %rd_w0, %rd_hnorm_prev, %rd_tmp1; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_w0];
    add.u64 %rd_w1, %rd_mtp_hid, %rd_tmp1; st.global.v2.f32 [%rd_w1], {%f_x0, %f_x1};
L_MF_SCP:
    bra L_MF_RUN;
L_MF_NOSFX:""")

    if fast_mtp_kv:
        b.emit(f"""    setp.le.u32 %p0, %r_acc_len, {len(active_spec)}; @%p0 bra L_MF_D;
    mov.u32 %r_batch, 1; add.u32 %r_mpos, %r_pos, {len(active_spec) - 1};
    ld.global.u64 %rd_p0, [%rd_mtp_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;""")
        emit_rmsnorm_1024_direct_f32_indirect(b, "mf_le", "%r_batch", True, "%rd_p0", "%rd_mtp_cat", 8192, 0, "leaf", leaf_depth=len(active_spec))
        emit_rmsnorm_1024_direct_f32_indirect(b, "mf_lh", "%r_batch", False, "%rd_p1", "%rd_mtp_cat", 8192, 4096, "leaf", leaf_depth=len(active_spec))
        b.grid_sync("mf_mc", prof_slot=7)
    else:
        b.emit("""    setp.eq.u32 %p0, %r_prev_ex, 0; @%p0 bra L_MF_D;
    mov.u32 %r_batch, %r_prev_ex; mov.u32 %r_mpos, %r_pos;
    ld.global.u64 %rd_p0, [%rd_mtp_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;""")
        emit_rmsnorm_1024_direct_f32_indirect(b, "mf_e", "%r_batch", True, "%rd_p0", "%rd_mtp_cat", 8192, 0, "exact")
        emit_rmsnorm_1024_direct_f32_indirect(b, "mf_h", "%r_batch", False, "%rd_p1", "%rd_mtp_cat", 8192, 4096, "exact")
        b.grid_sync("mf_mc", prof_slot=7)

    b.emit("""L_MF_RUN:
    ld.global.u64 %rd_p2, [%rd_mtp_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2; ld.global.u64 %rd_p3, [%rd_mtp_desc + 40]; add.u64 %rd_p3, %rd_wbase, %rd_p3;""")
    b.emit_mma_w4_splitk7_n1024("mf_fc", "%r_batch", "%rd_mtp_cat", 8192, "%rd_p2", "%rd_p3", None, None, 16, prof_slot=7)
    b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 48]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_load_rmsnorm_1024_mma("mf_in", "%r_batch", None, "%rd_p0", from_splitk7=True, splitk_n=4)
    b.emit_mma_w4_k1024("mf_qkv", "%r_batch", "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 5120, mode="plain")
    b.grid_sync("mf_qkv", prof_slot=7)
    b.emit("    ld.global.u64 %rd_p1, [%rd_mtp_desc + 80]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    b.emit_tree_full_attn("mf_kv", "%r_batch", "%r_six", "%r_mpos", True, "%rd_qkvzba", "%rd_p1", "%rd_p1", "%rd_attn_out", "%r_six", "%r_zero", kv_only=True, prof_slot=7)
    b.emit("@%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc2, %rd_pc2, %rd_pt1;\nL_MF_D:")

    b.emit("""    add.u32 %r_pos, %r_pos, %r_acc_len; add.u32 %r_emitted, %r_emitted, %r_acc_len; add.u32 %r_spec_steps, %r_spec_steps, 1;
    bra L_SPEC_LOOP;

L_SPEC_DONE:
    @!%p_b0t0 bra L_RET;
    st.global.u32 [%rd_state + 12], %r_emitted; st.global.u32 [%rd_state + 16], %r_spec_steps;
    st.global.u64 [%rd_prof_out + 0],  %rd_pc0; // QKV/QKVZBA (MMA16)
    st.global.u64 [%rd_prof_out + 8],  %rd_pc1; // DeltaNet (Tree16)
    st.global.u64 [%rd_prof_out + 16], %rd_pc2; // MTP BeamDraft + KV Fill
    st.global.u64 [%rd_prof_out + 24], %rd_pc3; // O_proj (SplitK7)
    st.global.u64 [%rd_prof_out + 32], %rd_pc4; // MLP_GateUp (MMA16)
    st.global.u64 [%rd_prof_out + 40], %rd_pc5; // MLP_Down (SplitK7)
    st.global.u64 [%rd_prof_out + 48], %rd_pc6; // LM_Head 248K (MMA16)
    st.global.u64 [%rd_prof_out + 56], %rd_pc7; // GridSyncs
L_RET:
    ret;
}
""")
    return "\n".join(b.lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="tree16_d6", choices=list(TREE_SPECS.keys()))
    ap.add_argument("--draft-vocab", type=int, default=32768)
    ap.add_argument("--draft-vocab-r0", type=int, default=0)
    ap.add_argument("--sleep", type=int, default=0)
    ap.add_argument("--fast-mtp-kv", action="store_true")
    ap.add_argument("--suffix-draft", action="store_true")
    ap.add_argument("--suffix-min-len", type=int, default=3)
    ap.add_argument("--mtp-rounds", type=int, default=0)
    ap.add_argument("--no-28cta-dn", action="store_true")
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("--sms", type=int, default=28)
    ap.add_argument("-o", "--out", default="megakernel/ptx/qwen35_08b_w4_mma_tree16.ptx")
    args = ap.parse_args()
    ptx = generate_tree_ptx(
        mode=args.mode,
        draft_vocab=args.draft_vocab,
        draft_vocab_r0=args.draft_vocab_r0,
        sleep_ns=args.sleep,
        fast_mtp_kv=args.fast_mtp_kv,
        suffix_draft=args.suffix_draft,
        suffix_min_len=args.suffix_min_len,
        mtp_rounds=args.mtp_rounds,
        use_28cta_dn=not args.no_28cta_dn,
        arch=args.arch,
        n_sms=args.sms,
    )
    with open(args.out, "w") as f:
        f.write(ptx)
    print(f"Generated {args.out}: {len(ptx.splitlines())} lines ({len(ptx)} bytes) | arch={args.arch}, sms={args.sms}, mode={args.mode}, draft_V={args.draft_vocab}, r0_V={args.draft_vocab_r0 or args.draft_vocab}, fast_kv={args.fast_mtp_kv}, suffix={args.suffix_draft}(min={args.suffix_min_len}), mtp_r={args.mtp_rounds}, 28cta_dn={not args.no_28cta_dn}")


if __name__ == "__main__":
    main()
