"""Fast additive SM86 (RTX 3090) PTX kernels for the DFlash2 speculative drafter.

Provides ``DFlashFastMixin`` for composition into ``PtxBuilder`` in
``gen_ptx_dflash_sm86.py`` (uses only raw ``self.emit(...)`` and ``self.lbl(...)``
with explicit ``.reg`` / static ``.shared`` declarations and zero circular
imports; standalone-importable including via ``runpy.run_path``):

  1. ``df_gqa_attn_mma_part`` + ``df_gqa_attn_mma_reduce``:
     Deterministic 2-stage split-KV Tensor-Core GQA-8 attention (16Q/2KV,
     D=128, M=8 bidirectional draft block, sliding window 2048 with
     ``start = max(0, clen - 2040)``). Each CTA in ``part`` covers all 64
     queries of one KV head (4 warps x [2 tokens x 8 Q heads]) via
     ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`` with double-buffered
     ``cp.async.ca.shared.global`` (Bc=16, 1 barrier/tile, 34,816 B static SMEM,
     zero cross-warp reduction of S or O).
  2. ``df_ctx_kv_norm_rope_ptr``:
     Exact clone of ``df_ctx_kv_norm_rope`` reading ``pos0`` from a device pointer.
  3. ``qsa_idx_prepare_compress_ptr``:
     Exact clone of ``qsa_idx_prepare_compress`` reading ``start_pos`` from a
     device pointer (supports both ``Grid=(M, 1, 1)`` and ``Grid=(5, M, 1)``).
  4. ``df_conv_fin_res_norm_fast``:
     Vectorized side-1 causal conv + residual + optional RMSNorm (same ABI as
     ``df_conv_fin_res_norm``; ``Grid=(8, 1, 1)``, ``Block=256``, 8 contiguous
     channels per thread sharing 1 conv group, ``v4.f32`` / ``v2.u32`` I/O).
  5. ``df_conv_prep_f16_fast``:
     Vectorized side-0 causal conv (same ABI as ``df_conv_prep_f16``;
     ``Grid=(4, 8, 1)``, ``Block=128``, 4 contiguous channels per thread
     sharing 1 conv group, ``v2.u32`` I/O).

All kernels use static ``.shared .align 16`` (<= 48,000 B), matching
``.reqntid``, zero ``.extern``, and zero float atomics.
"""

from __future__ import annotations

DF_GQA_MAX_SPLITS = 32
DF_GQA_DEFAULT_SPLITS = 16
DF_CONV_PREP_GRID_X = 4
DF_CONV_PREP_BLOCK = 128

# Static SMEM layout for df_gqa_attn_mma_part (272 B/row = 128 f16 + 16 B pad):
#   0     .. 17407 (17,408 B): sm_Q   [64, 136] f16
#   17408 .. 21759 ( 4,352 B): sm_K0  [16, 136] f16
#   21760 .. 26111 ( 4,352 B): sm_V0  [16, 136] f16
#   26112 .. 30463 ( 4,352 B): sm_K1  [16, 136] f16
#   30464 .. 34815 ( 4,352 B): sm_V1  [16, 136] f16
_DF_GQA_ROW_STRIDE = 272
_DF_GQA_SM_KV = 64 * _DF_GQA_ROW_STRIDE  # 17408
_DF_GQA_TILE_BYTES = 16 * _DF_GQA_ROW_STRIDE  # 4352
_DF_GQA_STAGE_BYTES = 2 * _DF_GQA_TILE_BYTES  # 8704
_DF_GQA_HALF_BYTES = 8 * _DF_GQA_ROW_STRIDE  # 2176
_DF_GQA_SMEM_BYTES = _DF_GQA_SM_KV + 2 * _DF_GQA_STAGE_BYTES  # 34816


class DFlashFastMixin:
    """Mixin adding fast/pointer-parameterized SM86 DFlash2 PTX kernels."""

    def emit_all_dflash_fast(self):
        self.emit_df_gqa_attn_mma_part()
        self.emit_df_gqa_attn_mma_reduce()
        self.emit_df_ctx_kv_norm_rope_ptr()
        self.emit_qsa_idx_prepare_compress_ptr()
        self.emit_df_conv_fin_res_norm_fast()
        self.emit_df_conv_prep_f16_fast()

    # ------------------------------------------------------------------
    # 1a. df_gqa_attn_mma_part
    #     Grid = (2, n_splits, 1), Block = (128, 1, 1), SMEM = 34,816 B
    #     p_q:       [8, 16, 128] f32
    #     p_ctx_k/v: [max_seq, 2, 128] f16
    #     p_blk_k/v: [8, 2, 128] f16
    #     p_ctx_len: u32* (device pointer)
    #     p_part_o:  [n_splits, 8, 16, 128] f32 (unnormalized sum exp(s-m)*v)
    #     p_part_ml: [n_splits, 8, 16, 2] f32   (m, l)
    #     p_n_splits: u32 (1 <= n_splits <= DF_GQA_MAX_SPLITS)
    # ------------------------------------------------------------------
    def emit_df_gqa_attn_mma_part(self):
        l_empty = self.lbl("df_gm_emp")
        l_loop = self.lbl("df_gm_lp")
        l_skip_pf = self.lbl("df_gm_nopf")
        l_ml = self.lbl("df_gm_ml")
        l_ret = self.lbl("df_gm_ret")

        self.emit(f"""
.visible .entry df_gqa_attn_mma_part(
    .param .u64 p_q,
    .param .u64 p_ctx_k,
    .param .u64 p_ctx_v,
    .param .u64 p_blk_k,
    .param .u64 p_blk_v,
    .param .u64 p_ctx_len,
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u32 p_n_splits
)
.reqntid 128, 1, 1
{{
    .shared .align 16 .b8 smem[{_DF_GQA_SMEM_BYTES}];
    .reg .pred %p_oob, %p_sw, %p_emp, %p_more, %p_lp, %p_val, %p_ctx, %p_uctx, %p_t4z;
    .reg .f16 %rh_0, %rh_1;
    .reg .b32 %r_a<4>, %r_b<4>;
    .reg .b32 %r_tid, %r_wid, %r_lane, %r_gid, %r_t4, %r_kvh, %r_sid, %r_ns;
    .reg .b32 %r_clen, %r_start, %r_nctx, %r_total, %r_nt, %r_q, %r_rem;
    .reg .b32 %r_tbeg, %r_tend, %r_kbeg, %r_kend, %r_kpos, %r_knext, %r_stg, %r_nstg;
    .reg .b32 %r_sm, %r_cpr, %r_cpv, %r_cpbase, %r_cpdst, %r_qdst, %r_la, %r_lkvb, %r_lk;
    .reg .b32 %r_idx, %r_bi, %r_li, %r_sz, %r_t0, %r_t1, %r_tok0, %r_qh;
    .reg .b64 %rd_q, %rd_ck, %rd_cv, %rd_bk, %rd_bv, %rd_clen, %rd_po, %rd_pml;
    .reg .b64 %rd_o, %rd_bkc, %rd_bvc, %rd_sk, %rd_sv;
    .reg .f32 %f_o<64>, %f_s<8>;
    .reg .f32 %f_m0, %f_m8, %f_l0, %f_l8, %f_nm0, %f_nm8, %f_al0, %f_al8, %f_t, %f_sh;

    ld.param.u32 %r_ns, [p_n_splits];
    mov.u32 %r_sid, %ctaid.y;
    setp.ge.u32 %p_oob, %r_sid, %r_ns;
    @%p_oob bra {l_ret};

    ld.param.u64 %rd_clen, [p_ctx_len];
    ld.global.ca.u32 %r_clen, [%rd_clen];

    mov.u32 %r_kvh, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_wid, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_t4, %r_lane, 3;

    // Sliding window of 2048: n_ctx = min(clen, 2040), total = n_ctx + 8
    setp.gt.u32 %p_sw, %r_clen, 2040;
    sub.u32 %r_start, %r_clen, 2040;
    selp.u32 %r_start, %r_start, 0, %p_sw;
    sub.u32 %r_nctx, %r_clen, %r_start;
    add.u32 %r_total, %r_nctx, 8;

    // Balanced partition of n_tiles = ceil(total / 16) across n_splits
    add.u32 %r_nt, %r_total, 15;
    shr.u32 %r_nt, %r_nt, 4;
    div.u32 %r_q, %r_nt, %r_ns;
    rem.u32 %r_rem, %r_nt, %r_ns;
    min.u32 %r_t0, %r_sid, %r_rem;
    mad.lo.u32 %r_tbeg, %r_sid, %r_q, %r_t0;
    setp.lt.u32 %p_val, %r_sid, %r_rem;
    selp.u32 %r_t1, 1, 0, %p_val;
    add.u32 %r_tend, %r_tbeg, %r_q;
    add.u32 %r_tend, %r_tend, %r_t1;

    setp.ge.u32 %p_emp, %r_tbeg, %r_tend;
    @%p_emp bra {l_empty};

    shl.b32 %r_kbeg, %r_tbeg, 4;
    shl.b32 %r_kend, %r_tend, 4;
    min.u32 %r_kend, %r_kend, %r_total;

    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_ck, [p_ctx_k];
    ld.param.u64 %rd_cv, [p_ctx_v];
    ld.param.u64 %rd_bk, [p_blk_k];
    ld.param.u64 %rd_bv, [p_blk_v];

    mov.u32 %r_sm, smem;
    shr.u32 %r_cpr, %r_tid, 4;
    and.b32 %r_cpv, %r_tid, 15;

    // Pre-offset KV base pointers to [start, kvh, cpv*8] and [0, kvh, cpv*8]
    mul.wide.u32 %rd_o, %r_start, 512;
    add.u64 %rd_ck, %rd_ck, %rd_o;
    add.u64 %rd_cv, %rd_cv, %rd_o;
    shl.b32 %r_t0, %r_kvh, 8;
    shl.b32 %r_t1, %r_cpv, 4;
    add.u32 %r_t0, %r_t0, %r_t1;
    cvt.u64.u32 %rd_o, %r_t0;
    add.u64 %rd_ck, %rd_ck, %rd_o;
    add.u64 %rd_cv, %rd_cv, %rd_o;
    add.u64 %rd_bk, %rd_bk, %rd_o;
    add.u64 %rd_bv, %rd_bv, %rd_o;

    // Cooperative copy SMEM offset for Q and KV stage 0
    mad.lo.u32 %r_t0, %r_cpr, {_DF_GQA_ROW_STRIDE}, %r_t1;
    add.u32 %r_qdst, %r_sm, %r_t0;
    add.u32 %r_cpbase, %r_qdst, {_DF_GQA_SM_KV};

    mov.u32 %r_kpos, %r_kbeg;
    mov.u32 %r_stg, 0;
""")

        def emit_issue_kv(r_base: str, r_stage: str | None):
            if r_stage is None:
                self.emit("    mov.u32 %r_cpdst, %r_cpbase;")
            else:
                self.emit(f"    add.u32 %r_cpdst, %r_cpbase, {r_stage};")
            for half in (0, 8):
                koff = (half // 8) * _DF_GQA_HALF_BYTES
                voff = koff + _DF_GQA_TILE_BYTES
                k_addr = "%r_cpdst" if koff == 0 else f"%r_cpdst+{koff}"
                v_addr = f"%r_cpdst+{voff}"
                self.emit(f"    add.u32 %r_idx, {r_base}, %r_cpr;")
                if half:
                    self.emit(f"    add.u32 %r_idx, %r_idx, {half};")
                self.emit(
                    "    setp.lt.u32 %p_val, %r_idx, %r_kend;"
                    " setp.lt.u32 %p_ctx, %r_idx, %r_nctx;"
                    " and.pred %p_uctx, %p_val, %p_ctx;"
                )
                self.emit(
                    "    sub.u32 %r_bi, %r_idx, %r_nctx;"
                    " selp.u32 %r_li, %r_idx, %r_bi, %p_ctx;"
                    " selp.u32 %r_li, %r_li, 0, %p_val;"
                )
                self.emit(
                    "    mul.wide.u32 %rd_o, %r_li, 512;"
                    " selp.u64 %rd_bkc, %rd_ck, %rd_bk, %p_uctx;"
                    " selp.u64 %rd_bvc, %rd_cv, %rd_bv, %p_uctx;"
                )
                self.emit(
                    "    add.u64 %rd_sk, %rd_bkc, %rd_o;"
                    " add.u64 %rd_sv, %rd_bvc, %rd_o;"
                    " selp.u32 %r_sz, 16, 0, %p_val;"
                )
                self.emit(f"    cp.async.ca.shared.global [{k_addr}], [%rd_sk], 16, %r_sz;")
                self.emit(f"    cp.async.ca.shared.global [{v_addr}], [%rd_sv], 16, %r_sz;")
            self.emit("    cp.async.commit_group;")

        # Prologue: issue tile 0 (K, V) into stage 0 while loading Q into sm_Q
        emit_issue_kv("%r_kpos", None)

        # Load Q[tok, kvh*8 + qh_local, d] f32 -> scale by 1/sqrt(128) -> f16 -> sm_Q[tok*8 + qh_local, d]
        self.emit("""
    shl.b32 %r_t0, %r_kvh, 3;
    add.u32 %r_t0, %r_t0, %r_cpr;
    mul.wide.u32 %rd_o, %r_t0, 512;
    add.u64 %rd_q, %rd_q, %rd_o;
    mul.wide.u32 %rd_o, %r_cpv, 32;
    add.u64 %rd_q, %rd_q, %rd_o;
""")
        for tok in range(8):
            qo = tok * 8192
            so = tok * _DF_GQA_HALF_BYTES
            qa0 = "%rd_q" if qo == 0 else f"%rd_q+{qo}"
            sa = "%r_qdst" if so == 0 else f"%r_qdst+{so}"
            self.emit(f"    ld.global.ca.v4.f32 {{%f_s0, %f_s1, %f_s2, %f_s3}}, [{qa0}];")
            self.emit(f"    ld.global.ca.v4.f32 {{%f_s4, %f_s5, %f_s6, %f_s7}}, [%rd_q+{qo+16}];")
            for p in range(4):
                i0, i1 = p * 2, p * 2 + 1
                self.emit(
                    f"    mul.f32 %f_s{i0}, %f_s{i0}, 0f3DB504F3;"
                    f" mul.f32 %f_s{i1}, %f_s{i1}, 0f3DB504F3;"
                    f" cvt.rn.f16.f32 %rh_0, %f_s{i0}; cvt.rn.f16.f32 %rh_1, %f_s{i1};"
                    f" mov.b32 %r_a{p}, {{%rh_0, %rh_1}};"
                )
            self.emit(f"    st.shared.v4.u32 [{sa}], {{%r_a0, %r_a1, %r_a2, %r_a3}};")

        # ldmatrix base addresses (row = lane & 15, col_vec = lane >> 4)
        self.emit(f"""
    and.b32 %r_t0, %r_lane, 15;
    shr.u32 %r_t1, %r_lane, 4;
    shl.b32 %r_t1, %r_t1, 4;
    mad.lo.u32 %r_lkvb, %r_t0, {_DF_GQA_ROW_STRIDE}, %r_t1;
    shl.b32 %r_t0, %r_wid, 4;
    mad.lo.u32 %r_la, %r_t0, {_DF_GQA_ROW_STRIDE}, %r_lkvb;
    add.u32 %r_la, %r_sm, %r_la;
    add.u32 %r_lkvb, %r_sm, %r_lkvb;
    add.u32 %r_lkvb, %r_lkvb, {_DF_GQA_SM_KV};
""")
        for i in range(0, 64, 4):
            self.emit(
                f"    mov.f32 %f_o{i}, 0f00000000; mov.f32 %f_o{i+1}, 0f00000000;"
                f" mov.f32 %f_o{i+2}, 0f00000000; mov.f32 %f_o{i+3}, 0f00000000;"
            )
        self.emit("""    mov.f32 %f_m0, 0fFF7FFFFF; mov.f32 %f_m8, 0fFF7FFFFF;
    mov.f32 %f_l0, 0f00000000; mov.f32 %f_l8, 0f00000000;
""")

        # Main loop: 1 barrier/tile, double-buffered K/V via cp.async
        self.emit(f"{l_loop}:")
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self.emit(
            f"    add.u32 %r_knext, %r_kpos, 16; xor.b32 %r_nstg, %r_stg, {_DF_GQA_STAGE_BYTES};"
        )
        self.emit(f"    setp.lt.u32 %p_more, %r_knext, %r_kend; @!%p_more bra {l_skip_pf};")
        emit_issue_kv("%r_knext", "%r_nstg")
        self.emit(f"{l_skip_pf}:")
        self.emit("    add.u32 %r_lk, %r_lkvb, %r_stg;")

        # S = Q @ K^T (16x128 @ 128x16 -> 16x16 in %f_s0..7)
        self.emit(
            "    mov.f32 %f_s0, 0f00000000; mov.f32 %f_s1, 0f00000000;"
            " mov.f32 %f_s2, 0f00000000; mov.f32 %f_s3, 0f00000000;"
        )
        self.emit(
            "    mov.f32 %f_s4, 0f00000000; mov.f32 %f_s5, 0f00000000;"
            " mov.f32 %f_s6, 0f00000000; mov.f32 %f_s7, 0f00000000;"
        )
        for ks in range(8):
            off = ks * 32
            la = "%r_la" if off == 0 else f"%r_la+{off}"
            lk = "%r_lk" if off == 0 else f"%r_lk+{off}"
            # ldmatrix.x4 loads M0=K[0..7,0..7], M1=K[8..15,0..7], M2=K[0..7,8..15], M3=K[8..15,8..15]
            self.emit(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [{la}];")
            self.emit(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [{lk}];")
            self.emit(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                " {%f_s0, %f_s1, %f_s2, %f_s3}, {%r_a0, %r_a1, %r_a2, %r_a3},"
                " {%r_b0, %r_b2}, {%f_s0, %f_s1, %f_s2, %f_s3};"
            )
            self.emit(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                " {%f_s4, %f_s5, %f_s6, %f_s7}, {%r_a0, %r_a1, %r_a2, %r_a3},"
                " {%r_b1, %r_b3}, {%f_s4, %f_s5, %f_s6, %f_s7};"
            )

        # Mask trailing out-of-bounds keys (col >= k_end)
        self.emit("    shl.b32 %r_t0, %r_t4, 1; add.u32 %r_t0, %r_t0, %r_kpos;")
        for off, r_lo, r_hi in (
            (0, "%f_s0", "%f_s2"),
            (1, "%f_s1", "%f_s3"),
            (8, "%f_s4", "%f_s6"),
            (9, "%f_s5", "%f_s7"),
        ):
            self.emit(
                f"    add.u32 %r_t1, %r_t0, {off}; setp.ge.u32 %p_oob, %r_t1, %r_kend;"
                f" selp.f32 {r_lo}, 0fFF7FFFFF, {r_lo}, %p_oob;"
                f" selp.f32 {r_hi}, 0fFF7FFFFF, {r_hi}, %p_oob;"
            )

        # Online softmax update (row-max & sum across 4-lane t4 groups)
        self.emit("""    max.f32 %f_nm0, %f_s0, %f_s1; max.f32 %f_t, %f_s4, %f_s5; max.f32 %f_nm0, %f_nm0, %f_t;
    shfl.sync.bfly.b32 %f_sh, %f_nm0, 1, 31, 0xffffffff; max.f32 %f_nm0, %f_nm0, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_nm0, 2, 31, 0xffffffff; max.f32 %f_nm0, %f_nm0, %f_sh;
    max.f32 %f_nm0, %f_m0, %f_nm0;

    max.f32 %f_nm8, %f_s2, %f_s3; max.f32 %f_t, %f_s6, %f_s7; max.f32 %f_nm8, %f_nm8, %f_t;
    shfl.sync.bfly.b32 %f_sh, %f_nm8, 1, 31, 0xffffffff; max.f32 %f_nm8, %f_nm8, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_nm8, 2, 31, 0xffffffff; max.f32 %f_nm8, %f_nm8, %f_sh;
    max.f32 %f_nm8, %f_m8, %f_nm8;

    sub.f32 %f_t, %f_m0, %f_nm0; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_al0, %f_t;
    sub.f32 %f_t, %f_m8, %f_nm8; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_al8, %f_t;
    mul.f32 %f_l0, %f_l0, %f_al0; mul.f32 %f_l8, %f_l8, %f_al8;
    mov.f32 %f_m0, %f_nm0; mov.f32 %f_m8, %f_nm8;""")
        for nt in range(16):
            self.emit(
                f"    mul.f32 %f_o{nt*4}, %f_o{nt*4}, %f_al0;"
                f" mul.f32 %f_o{nt*4+1}, %f_o{nt*4+1}, %f_al0;"
                f" mul.f32 %f_o{nt*4+2}, %f_o{nt*4+2}, %f_al8;"
                f" mul.f32 %f_o{nt*4+3}, %f_o{nt*4+3}, %f_al8;"
            )
        for idx, mreg in (
            (0, "%f_m0"), (1, "%f_m0"), (4, "%f_m0"), (5, "%f_m0"),
            (2, "%f_m8"), (3, "%f_m8"), (6, "%f_m8"), (7, "%f_m8"),
        ):
            self.emit(
                f"    sub.f32 %f_t, %f_s{idx}, {mreg};"
                f" mul.f32 %f_t, %f_t, 0f3FB8AA3B;"
                f" ex2.approx.ftz.f32 %f_s{idx}, %f_t;"
            )
        self.emit("""    add.f32 %f_t, %f_s0, %f_s1; add.f32 %f_sh, %f_s4, %f_s5; add.f32 %f_t, %f_t, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_t, 1, 31, 0xffffffff; add.f32 %f_t, %f_t, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_t, 2, 31, 0xffffffff; add.f32 %f_t, %f_t, %f_sh;
    add.f32 %f_l0, %f_l0, %f_t;

    add.f32 %f_t, %f_s2, %f_s3; add.f32 %f_sh, %f_s6, %f_s7; add.f32 %f_t, %f_t, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_t, 1, 31, 0xffffffff; add.f32 %f_t, %f_t, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_t, 2, 31, 0xffffffff; add.f32 %f_t, %f_t, %f_sh;
    add.f32 %f_l8, %f_l8, %f_t;

    // Pack P (16x16 f16) into MMA A fragment %r_a0..3
    cvt.rn.f16.f32 %rh_0, %f_s0; cvt.rn.f16.f32 %rh_1, %f_s1; mov.b32 %r_a0, {%rh_0, %rh_1};
    cvt.rn.f16.f32 %rh_0, %f_s2; cvt.rn.f16.f32 %rh_1, %f_s3; mov.b32 %r_a1, {%rh_0, %rh_1};
    cvt.rn.f16.f32 %rh_0, %f_s4; cvt.rn.f16.f32 %rh_1, %f_s5; mov.b32 %r_a2, {%rh_0, %rh_1};
    cvt.rn.f16.f32 %rh_0, %f_s6; cvt.rn.f16.f32 %rh_1, %f_s7; mov.b32 %r_a3, {%rh_0, %rh_1};""")

        # O += P @ V (16x16 @ 16x128 -> 16x128 across 8 ldmatrix.x4.trans steps)
        for nd in range(8):
            vo = _DF_GQA_TILE_BYTES + nd * 32
            nt0 = nd * 2
            nt1 = nt0 + 1
            self.emit(f"    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%r_lk+{vo}];")
            self.emit(
                f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                f" {{%f_o{nt0*4}, %f_o{nt0*4+1}, %f_o{nt0*4+2}, %f_o{nt0*4+3}}},"
                f" {{%r_a0, %r_a1, %r_a2, %r_a3}}, {{%r_b0, %r_b1}},"
                f" {{%f_o{nt0*4}, %f_o{nt0*4+1}, %f_o{nt0*4+2}, %f_o{nt0*4+3}}};"
            )
            self.emit(
                f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                f" {{%f_o{nt1*4}, %f_o{nt1*4+1}, %f_o{nt1*4+2}, %f_o{nt1*4+3}}},"
                f" {{%r_a0, %r_a1, %r_a2, %r_a3}}, {{%r_b2, %r_b3}},"
                f" {{%f_o{nt1*4}, %f_o{nt1*4+1}, %f_o{nt1*4+2}, %f_o{nt1*4+3}}};"
            )

        self.emit(
            f"    add.u32 %r_kpos, %r_kpos, 16; xor.b32 %r_stg, %r_stg, {_DF_GQA_STAGE_BYTES};"
            f" setp.lt.u32 %p_lp, %r_kpos, %r_kend; @%p_lp bra {l_loop};"
        )

        # Store part_o[sid, tok0..tok0+1, qh, 0..127]
        self.emit("""
    ld.param.u64 %rd_po, [p_part_o];
    shl.b32 %r_tok0, %r_wid, 1;
    shl.b32 %r_qh, %r_kvh, 3;
    add.u32 %r_qh, %r_qh, %r_gid;
    mul.wide.u32 %rd_o, %r_sid, 65536; add.u64 %rd_po, %rd_po, %rd_o;
    mul.wide.u32 %rd_o, %r_tok0, 8192; add.u64 %rd_po, %rd_po, %rd_o;
    mul.wide.u32 %rd_o, %r_qh, 512; add.u64 %rd_po, %rd_po, %rd_o;
    mul.wide.u32 %rd_o, %r_t4, 8; add.u64 %rd_po, %rd_po, %rd_o;""")
        for nt in range(16):
            o0 = nt * 32
            a0 = "%rd_po" if o0 == 0 else f"%rd_po+{o0}"
            self.emit(
                f"    st.global.v2.f32 [{a0}], {{%f_o{nt*4}, %f_o{nt*4+1}}};"
                f" st.global.v2.f32 [%rd_po+{8192+o0}], {{%f_o{nt*4+2}, %f_o{nt*4+3}}};"
            )
        self.emit(f"    bra {l_ml};")

        # Empty split: write m = -inf, l = 0.0 and skip writing part_o
        self.emit(f"{l_empty}:")
        self.emit(
            "    shl.b32 %r_tok0, %r_wid, 1; shl.b32 %r_qh, %r_kvh, 3; add.u32 %r_qh, %r_qh, %r_gid;"
        )
        self.emit(
            "    mov.f32 %f_m0, 0fFF800000; mov.f32 %f_l0, 0f00000000;"
            " mov.f32 %f_m8, 0fFF800000; mov.f32 %f_l8, 0f00000000;"
        )

        self.emit(f"{l_ml}:")
        self.emit(f"""    setp.eq.u32 %p_t4z, %r_t4, 0;
    @!%p_t4z bra {l_ret};
    ld.param.u64 %rd_pml, [p_part_ml];
    mul.wide.u32 %rd_o, %r_sid, 1024; add.u64 %rd_pml, %rd_pml, %rd_o;
    mul.wide.u32 %rd_o, %r_tok0, 128; add.u64 %rd_pml, %rd_pml, %rd_o;
    mul.wide.u32 %rd_o, %r_qh, 8; add.u64 %rd_pml, %rd_pml, %rd_o;
    st.global.v2.f32 [%rd_pml], {{%f_m0, %f_l0}};
    st.global.v2.f32 [%rd_pml+128], {{%f_m8, %f_l8}};
{l_ret}:
    ret;
}}
""")

    # ------------------------------------------------------------------
    # 1b. df_gqa_attn_mma_reduce
    #     Grid = (16, 8, 1), Block = (128, 1, 1), SMEM = 0
    #     p_part_o:  [n_splits, 8, 16, 128] f32
    #     p_part_ml: [n_splits, 8, 16, 2] f32
    #     p_out:     [8, 16, 128] f16
    #     p_n_splits: u32
    # ------------------------------------------------------------------
    def emit_df_gqa_attn_mma_reduce(self):
        l_loop = self.lbl("df_gr_lp")
        l_first = self.lbl("df_gr_fst")
        l_next = self.lbl("df_gr_nxt")
        l_done = self.lbl("df_gr_dn")

        self.emit(f"""
.visible .entry df_gqa_attn_mma_reduce(
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u64 p_out,
    .param .u32 p_n_splits
)
.reqntid 128, 1, 1
{{
    .reg .pred %p_lp, %p_pos, %p_has, %p_nz;
    .reg .f16 %rh_o;
    .reg .u32 %r_d, %r_qh, %r_t, %r_ns, %r_s;
    .reg .u64 %rd_po, %rd_ml, %rd_out, %rd_o;
    .reg .f32 %f_gm, %f_gl, %f_go, %f_ms, %f_ls, %f_os, %f_nm, %f_d0, %f_d1, %f_a0, %f_a1, %f_inv;

    ld.param.u64 %rd_po, [p_part_o];
    ld.param.u64 %rd_ml, [p_part_ml];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r_ns, [p_n_splits];

    mov.u32 %r_d, %tid.x;
    mov.u32 %r_qh, %ctaid.x;
    mov.u32 %r_t, %ctaid.y;

    mul.wide.u32 %rd_o, %r_t, 8192; add.u64 %rd_po, %rd_po, %rd_o;
    mul.wide.u32 %rd_o, %r_qh, 512; add.u64 %rd_po, %rd_po, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 4; add.u64 %rd_po, %rd_po, %rd_o;

    mul.wide.u32 %rd_o, %r_t, 128; add.u64 %rd_ml, %rd_ml, %rd_o;
    mul.wide.u32 %rd_o, %r_qh, 8; add.u64 %rd_ml, %rd_ml, %rd_o;

    mov.f32 %f_gm, 0fFF800000;
    mov.f32 %f_gl, 0f00000000;
    mov.f32 %f_go, 0f00000000;
    mov.u32 %r_s, 0;

{l_loop}:
    setp.lt.u32 %p_lp, %r_s, %r_ns;
    @!%p_lp bra {l_done};
    ld.global.ca.v2.f32 {{%f_ms, %f_ls}}, [%rd_ml];
    setp.gt.f32 %p_pos, %f_ls, 0f00000000;
    @!%p_pos bra {l_next};
    ld.global.f32 %f_os, [%rd_po];
    setp.gt.f32 %p_has, %f_gl, 0f00000000;
    @!%p_has bra {l_first};

    max.f32 %f_nm, %f_gm, %f_ms;
    sub.f32 %f_d0, %f_gm, %f_nm; mul.f32 %f_d0, %f_d0, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_a0, %f_d0;
    sub.f32 %f_d1, %f_ms, %f_nm; mul.f32 %f_d1, %f_d1, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_a1, %f_d1;
    mul.f32 %f_gl, %f_gl, %f_a0; fma.rn.f32 %f_gl, %f_ls, %f_a1, %f_gl;
    mul.f32 %f_go, %f_go, %f_a0; fma.rn.f32 %f_go, %f_os, %f_a1, %f_go;
    mov.f32 %f_gm, %f_nm;
    bra {l_next};

{l_first}:
    mov.f32 %f_gm, %f_ms;
    mov.f32 %f_gl, %f_ls;
    mov.f32 %f_go, %f_os;

{l_next}:
    add.u64 %rd_ml, %rd_ml, 1024;
    add.u64 %rd_po, %rd_po, 65536;
    add.u32 %r_s, %r_s, 1;
    bra {l_loop};

{l_done}:
    rcp.approx.ftz.f32 %f_inv, %f_gl;
    setp.gt.f32 %p_nz, %f_gl, 0f00000000;
    selp.f32 %f_inv, %f_inv, 0f00000000, %p_nz;
    mul.f32 %f_go, %f_go, %f_inv;
    cvt.rn.f16.f32 %rh_o, %f_go;
    mul.wide.u32 %rd_o, %r_t, 4096; add.u64 %rd_out, %rd_out, %rd_o;
    mul.wide.u32 %rd_o, %r_qh, 256; add.u64 %rd_out, %rd_out, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 2; add.u64 %rd_out, %rd_out, %rd_o;
    st.global.b16 [%rd_out], %rh_o;
    ret;
}}
""")

    # ------------------------------------------------------------------
    # 2. df_ctx_kv_norm_rope_ptr
    #    Grid = (2, M, 1), Block = (64, 1, 1), SMEM = 8 B
    #    Exact clone of df_ctx_kv_norm_rope with device-pointer p_pos_ptr.
    # ------------------------------------------------------------------
    def emit_df_ctx_kv_norm_rope_ptr(self):
        l_sync = self.lbl("df_ckvp_s")
        self.emit(f"""
.visible .entry df_ctx_kv_norm_rope_ptr(
    .param .u64 p_kv_raw,
    .param .u64 p_kn,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_kv_k,
    .param .u64 p_kv_v,
    .param .u64 p_pos_ptr
)
.reqntid 64, 1, 1
{{
    .shared .align 16 .b8 smem[8];
    .reg .pred %p_l0;
    .reg .u16 %rs_bf;
    .reg .f16 %rh_h;
    .reg .u32 %r_d, %r_lane, %r_wid, %r_h, %r_m, %r_pos, %r_bf;
    .reg .u64 %rd_raw, %rd_kn, %rd_cos, %rd_sin, %rd_kk, %rd_kv, %rd_pos_ptr, %rd_a, %rd_o, %rd_sm;
    .reg .f32 %f_k0, %f_k1, %f_v0, %f_v1, %f_ss, %f_sh, %f_t, %f_inv, %f_w0, %f_w1, %f_cs, %f_sn, %f_r0, %f_r1;

    ld.param.u64 %rd_raw, [p_kv_raw];
    ld.param.u64 %rd_kn, [p_kn];
    ld.param.u64 %rd_cos, [p_cos];
    ld.param.u64 %rd_sin, [p_sin];
    ld.param.u64 %rd_kk, [p_kv_k];
    ld.param.u64 %rd_kv, [p_kv_v];
    ld.param.u64 %rd_pos_ptr, [p_pos_ptr];
    ld.global.ca.u32 %r_pos, [%rd_pos_ptr];

    mov.u32 %r_d, %tid.x;
    and.b32 %r_lane, %r_d, 31;
    shr.u32 %r_wid, %r_d, 5;
    mov.u32 %r_h, %ctaid.x;
    mov.u32 %r_m, %ctaid.y;
    add.u32 %r_pos, %r_pos, %r_m;

    mul.wide.u32 %rd_o, %r_m, 2048; add.u64 %rd_a, %rd_raw, %rd_o;
    mul.wide.u32 %rd_o, %r_h, 512; add.u64 %rd_a, %rd_a, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.f32 %f_k0, [%rd_a];
    ld.global.f32 %f_k1, [%rd_a+256];
    ld.global.f32 %f_v0, [%rd_a+1024];
    ld.global.f32 %f_v1, [%rd_a+1280];

    mul.f32 %f_ss, %f_k0, %f_k0; fma.rn.f32 %f_ss, %f_k1, %f_k1, %f_ss;
    shfl.sync.bfly.b32 %f_sh, %f_ss, 16, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_ss,  8, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_ss,  4, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_ss,  2, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_ss,  1, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {l_sync};
    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;
    st.shared.f32 [%rd_sm], %f_ss;
{l_sync}: bar.sync 0;
    mov.u64 %rd_sm, smem; ld.shared.f32 %f_ss, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_ss, %f_ss, %f_t;
    mul.f32 %f_ss, %f_ss, 0f3C000000;
    add.f32 %f_ss, %f_ss, 0f358637BD;
    rsqrt.approx.ftz.f32 %f_inv, %f_ss;

    mul.wide.u32 %rd_o, %r_d, 2; add.u64 %rd_a, %rd_kn, %rd_o;
    ld.global.u16 %rs_bf, [%rd_a]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_w0, %r_bf;
    ld.global.u16 %rs_bf, [%rd_a+128]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_w1, %r_bf;
    mul.f32 %f_k0, %f_k0, %f_inv; mul.f32 %f_k0, %f_k0, %f_w0;
    mul.f32 %f_k1, %f_k1, %f_inv; mul.f32 %f_k1, %f_k1, %f_w1;

    mul.wide.u32 %rd_o, %r_pos, 256; add.u64 %rd_cos, %rd_cos, %rd_o; add.u64 %rd_sin, %rd_sin, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 4; add.u64 %rd_cos, %rd_cos, %rd_o; add.u64 %rd_sin, %rd_sin, %rd_o;
    ld.global.f32 %f_cs, [%rd_cos]; ld.global.f32 %f_sn, [%rd_sin];
    mul.f32 %f_r0, %f_k0, %f_cs; mul.f32 %f_t, %f_k1, %f_sn; sub.f32 %f_r0, %f_r0, %f_t;
    mul.f32 %f_r1, %f_k1, %f_cs; fma.rn.f32 %f_r1, %f_k0, %f_sn, %f_r1;

    mul.wide.u32 %rd_o, %r_pos, 512; add.u64 %rd_kk, %rd_kk, %rd_o; add.u64 %rd_kv, %rd_kv, %rd_o;
    mul.wide.u32 %rd_o, %r_h, 256; add.u64 %rd_kk, %rd_kk, %rd_o; add.u64 %rd_kv, %rd_kv, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 2; add.u64 %rd_kk, %rd_kk, %rd_o; add.u64 %rd_kv, %rd_kv, %rd_o;
    cvt.rn.f16.f32 %rh_h, %f_r0; st.global.b16 [%rd_kk], %rh_h;
    cvt.rn.f16.f32 %rh_h, %f_r1; st.global.b16 [%rd_kk+128], %rh_h;
    cvt.rn.f16.f32 %rh_h, %f_v0; st.global.b16 [%rd_kv], %rh_h;
    cvt.rn.f16.f32 %rh_h, %f_v1; st.global.b16 [%rd_kv+128], %rh_h;
    ret;
}}
""")

    # ------------------------------------------------------------------
    # 3. qsa_idx_prepare_compress_ptr
    #    Grid = (M, 1, 1) or (5, M, 1), Block = (128, 1, 1), SMEM = 288 B
    #    Exact clone of qsa_idx_prepare_compress with device-pointer
    #    p_StartPosPtr and explicit .reg / .shared declarations.
    # ------------------------------------------------------------------
    def emit_qsa_idx_prepare_compress_ptr(self):
        l_ex = self.lbl("df_qic_ex")
        l_klp = self.lbl("df_qic_kndlp")
        l_knxt = self.lbl("df_qic_kndnxt")
        l_kpath = self.lbl("df_qic_kpath")
        l_ncomp = self.lbl("df_qic_ncomp")

        self.emit(f"""
.visible .entry qsa_idx_prepare_compress_ptr(
    .param .u64 p_IdxRaw, .param .u64 p_IdxQn, .param .u64 p_IdxKn,
    .param .u64 p_Cos, .param .u64 p_Sin, .param .u64 p_IdxQOut,
    .param .u64 p_IdxKRawPartial, .param .u64 p_IdxKCompCache,
    .param .u32 p_M, .param .u64 p_StartPosPtr, .param .u32 p_MaxSeq, .param .u32 p_CommitPartial
)
.reqntid 128, 1, 1
{{
    .shared .align 16 .b8 smem[288];
    .reg .b16 %h_bf, %h_o;
    .reg .b32 %r_M, %r_b, %r_be, %r_bf, %r_bfu, %r_ci, %r_cp, %r_cx, %r_cy, %r_d, %r_do, %r_dp, %r_endp, %r_k1, %r_kend, %r_kind, %r_lane, %r_m, %r_mseq, %r_nc, %r_nx, %r_ny, %r_p0, %r_p3, %r_pe0, %r_po, %r_pos, %r_pp, %r_pt, %r_ri, %r_rm, %r_sbase, %r_sp0, %r_wb, %r_wid, %r_wo;
    .reg .b64 %rd_Cos, %rd_KC, %rd_KN, %rd_KP, %rd_QN, %rd_QO, %rd_Raw, %rd_Sin, %rd_co, %rd_cp, %rd_d2, %rd_d4, %rd_do, %rd_dp, %rd_ho, %rd_o, %rd_p, %rd_sp, %rd_spp;
    .reg .f32 %f_c, %f_kv, %f_rn, %f_s, %f_sh, %f_sq, %f_st, %f_sum, %f_w, %f_x, %f_xp, %f_xpn;
    .reg .pred %p_2d, %p_cm, %p_h, %p_k, %p_kd, %p_l0, %p_lo, %p_m0, %p_o, %p_ok, %p_oob, %p_r64;

    ld.param.u64 %rd_Raw, [p_IdxRaw]; ld.param.u64 %rd_QN, [p_IdxQn]; ld.param.u64 %rd_KN, [p_IdxKn];
    ld.param.u64 %rd_Cos, [p_Cos]; ld.param.u64 %rd_Sin, [p_Sin]; ld.param.u64 %rd_QO, [p_IdxQOut];
    ld.param.u64 %rd_KP, [p_IdxKRawPartial]; ld.param.u64 %rd_KC, [p_IdxKCompCache];
    ld.param.u32 %r_M, [p_M]; ld.param.u64 %rd_spp, [p_StartPosPtr]; ld.global.ca.u32 %r_sp0, [%rd_spp]; ld.param.u32 %r_mseq, [p_MaxSeq]; ld.param.u32 %r_cp, [p_CommitPartial];
    mov.u32 %r_cx, %ctaid.x; mov.u32 %r_nx, %nctaid.x; mov.u32 %r_cy, %ctaid.y; mov.u32 %r_ny, %nctaid.y; mov.u32 %r_d, %tid.x;
    setp.eq.u32 %p_2d, %r_nx, 5; setp.ge.and.u32 %p_2d, %r_ny, %r_M, %p_2d;
    selp.u32 %r_kind, %r_cx, 0, %p_2d; add.u32 %r_k1, %r_cx, 1; selp.u32 %r_kend, %r_k1, 5, %p_2d;
    selp.u32 %r_m, %r_cy, %r_cx, %p_2d;
    setp.ge.u32 %p_oob, %r_m, %r_M; @%p_oob bra {l_ex};
    shr.u32 %r_wid, %r_d, 5; and.b32 %r_lane, %r_d, 31; mov.u32 %r_sbase, smem;
""")

        def emit_norm_rope_128(rd_w: str, r_pos: str):
            l_cs = self.lbl("df_qic_cs4")
            l_nr1 = self.lbl("df_qic_nr1")
            l_nr2 = self.lbl("df_qic_nr2")
            self.emit("    mul.f32 %f_sq, %f_x, %f_x;")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_sq, {off}, 31, 0xffffffff; add.f32 %f_sq, %f_sq, %f_sh;")
            self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {l_cs};")
            self.emit("    shl.b32 %r_wo, %r_wid, 2; add.u32 %r_wo, %r_sbase, %r_wo; st.shared.f32 [%r_wo+0], %f_sq;")
            self.emit(f"{l_cs}: bar.sync 0;")
            self.emit("    ld.shared.f32 %f_sq, [%r_sbase+0];")
            for w in range(1, 4):
                self.emit(f"    ld.shared.f32 %f_st, [%r_sbase+{w*4}]; add.f32 %f_sq, %f_sq, %f_st;")
            self.emit("    bar.sync 0;")
            self.emit("    mul.f32 %f_sq, %f_sq, 0f3C000000; add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq;")
            self.emit(f"    mul.wide.u32 %rd_o, %r_d, 2; add.u64 %rd_p, {rd_w}, %rd_o; ld.global.ca.u16 %r_wb, [%rd_p];")
            self.emit("    shl.b32 %r_wb, %r_wb, 16; mov.b32 %f_w, %r_wb; add.f32 %f_w, %f_w, 0f3F800000;")
            self.emit("    mul.f32 %f_x, %f_x, %f_rn; mul.f32 %f_x, %f_x, %f_w;")
            self.emit(f"    setp.lt.u32 %p_r64, %r_d, 64; @!%p_r64 bra {l_nr1};")
            self.emit("    shl.b32 %r_do, %r_d, 2; add.u32 %r_dp, %r_sbase, %r_do; st.shared.f32 [%r_dp+32], %f_x;")
            self.emit(f"{l_nr1}: bar.sync 0; @!%p_r64 bra {l_nr2};")
            self.emit(f"    and.b32 %r_ri, %r_d, 31; mad.lo.u32 %r_ci, {r_pos}, 32, %r_ri; mul.wide.u32 %rd_co, %r_ci, 4;")
            self.emit("    add.u64 %rd_cp, %rd_Cos, %rd_co; ld.global.ca.f32 %f_c, [%rd_cp];")
            self.emit("    add.u64 %rd_sp, %rd_Sin, %rd_co; ld.global.ca.f32 %f_s, [%rd_sp];")
            self.emit("    xor.b32 %r_pt, %r_d, 32; shl.b32 %r_po, %r_pt, 2; add.u32 %r_pp, %r_sbase, %r_po; ld.shared.f32 %f_xp, [%r_pp+32];")
            self.emit("    setp.lt.u32 %p_lo, %r_d, 32; neg.f32 %f_xpn, %f_xp; selp.f32 %f_xp, %f_xpn, %f_xp, %p_lo;")
            self.emit("    mul.f32 %f_x, %f_x, %f_c; fma.rn.f32 %f_x, %f_xp, %f_s, %f_x;")
            self.emit(f"{l_nr2}: bar.sync 0;")

        self.emit(f"{l_klp}: setp.ge.u32 %p_kd, %r_kind, %r_kend; @%p_kd bra {l_ex};")
        self.emit(f"    setp.eq.u32 %p_k, %r_kind, 4; @%p_k bra {l_kpath};")
        self.emit(f"    add.u32 %r_pos, %r_sp0, %r_m; setp.ge.u32 %p_o, %r_pos, %r_mseq; @%p_o bra {l_knxt};")
        self.emit("    mul.wide.u32 %rd_o, %r_m, 2560; mul.wide.u32 %rd_ho, %r_kind, 512; mul.wide.u32 %rd_do, %r_d, 4;")
        self.emit("    add.u64 %rd_p, %rd_Raw, %rd_o; add.u64 %rd_p, %rd_p, %rd_ho; add.u64 %rd_p, %rd_p, %rd_do; ld.global.ca.f32 %f_x, [%rd_p];")
        emit_norm_rope_128("%rd_QN", "%r_pos")
        self.emit("    cvt.rn.f16.f32 %h_o, %f_x; mul.wide.u32 %rd_o, %r_m, 1024; mul.wide.u32 %rd_ho, %r_kind, 256; mul.wide.u32 %rd_do, %r_d, 2;")
        self.emit("    add.u64 %rd_p, %rd_QO, %rd_o; add.u64 %rd_p, %rd_p, %rd_ho; add.u64 %rd_p, %rd_p, %rd_do; st.global.u16 [%rd_p], %h_o;")
        self.emit(f"{l_knxt}: add.u32 %r_kind, %r_kind, 1; bra {l_klp};")

        self.emit(f"{l_kpath}:")
        self.emit("    add.u32 %r_endp, %r_sp0, %r_M; shr.u32 %r_bf, %r_sp0, 2; shr.u32 %r_be, %r_endp, 2; sub.u32 %r_nc, %r_be, %r_bf;")
        self.emit("    mul.wide.u32 %rd_d4, %r_d, 4;")
        self.emit(f"    setp.ge.u32 %p_o, %r_m, %r_nc; @%p_o bra {l_ncomp};")
        self.emit("    add.u32 %r_b, %r_bf, %r_m; shl.b32 %r_p0, %r_b, 2;")
        self.emit(f"    add.u32 %r_p3, %r_p0, 3; setp.ge.u32 %p_o, %r_p3, %r_mseq; @%p_o bra {l_ncomp};")
        self.emit("    mov.f32 %f_sum, 0f00000000;")
        for j in range(4):
            l_pr = self.lbl(f"df_qic_kpr_{j}")
            l_dn = self.lbl(f"df_qic_kdn_{j}")
            self.emit(f"    add.u32 %r_pos, %r_p0, {j}; setp.lt.u32 %p_h, %r_pos, %r_sp0; @%p_h bra {l_pr};")
            self.emit("    sub.u32 %r_rm, %r_pos, %r_sp0; mul.wide.u32 %rd_o, %r_rm, 2560; add.u64 %rd_p, %rd_Raw, %rd_o; add.u64 %rd_p, %rd_p, %rd_d4;")
            self.emit(f"    ld.global.ca.f32 %f_kv, [%rd_p+2048]; bra {l_dn};")
            self.emit(f"{l_pr}: add.u64 %rd_p, %rd_KP, %rd_d4; ld.global.ca.f32 %f_kv, [%rd_p+{j*512}];")
            self.emit(f"{l_dn}: add.rn.f32 %f_sum, %f_sum, %f_kv;")
        self.emit("    mul.f32 %f_x, %f_sum, 0f3E800000; cvt.rn.bf16.f32 %h_bf, %f_x; mov.b32 %r_bfu, {%h_bf, %h_bf}; and.b32 %r_bfu, %r_bfu, 0xFFFF0000; mov.b32 %f_x, %r_bfu;")
        emit_norm_rope_128("%rd_KN", "%r_p0")
        self.emit("    cvt.rn.f16.f32 %h_o, %f_x; mul.wide.u32 %rd_o, %r_b, 256; mul.wide.u32 %rd_d2, %r_d, 2;")
        self.emit("    add.u64 %rd_p, %rd_KC, %rd_o; add.u64 %rd_p, %rd_p, %rd_d2; st.global.u16 [%rd_p], %h_o;")
        self.emit(f"{l_ncomp}:")

        self.emit("    setp.eq.u32 %p_m0, %r_m, 0; setp.ne.and.u32 %p_cm, %r_cp, 0, %p_m0; setp.ne.and.u64 %p_cm, %rd_KP, 0, %p_cm;")
        self.emit(f"    @!%p_cm bra {l_ex}; bar.sync 0; shl.b32 %r_pe0, %r_be, 2;")
        for j in range(3):
            l_sk = self.lbl(f"df_qic_cpsk_{j}")
            self.emit(f"    add.u32 %r_pos, %r_pe0, {j}; setp.lt.u32 %p_ok, %r_pos, %r_endp; setp.ge.and.u32 %p_ok, %r_pos, %r_sp0, %p_ok; @!%p_ok bra {l_sk};")
            self.emit("    sub.u32 %r_rm, %r_pos, %r_sp0; mul.wide.u32 %rd_o, %r_rm, 2560; add.u64 %rd_p, %rd_Raw, %rd_o; add.u64 %rd_p, %rd_p, %rd_d4;")
            self.emit(f"    ld.global.ca.f32 %f_kv, [%rd_p+2048]; add.u64 %rd_dp, %rd_KP, %rd_d4; st.global.f32 [%rd_dp+{j*512}], %f_kv;")
            self.emit(f"{l_sk}:")
        self.emit(f"{l_ex}: ret;\n}}\n")

    # ------------------------------------------------------------------
    # 4. df_conv_fin_res_norm_fast
    #    Grid = (8, 1, 1), Block = (256, 1, 1), SMEM = 32 B
    #    Same ABI as df_conv_fin_res_norm; 8 contiguous channels/thread
    #    (ch = tid*8 + k, all sharing group g = tid >> 1).
    # ------------------------------------------------------------------
    def emit_df_conv_fin_res_norm_fast(self):
        l_skip_t1 = self.lbl("df_cfrf_t0")
        l_ws = self.lbl("df_cfrf_ws")
        l_ret = self.lbl("df_cfrf_ret")

        self.emit(f"""
.visible .entry df_conv_fin_res_norm_fast(
    .param .u64 p_sub,
    .param .u64 p_base,
    .param .u64 p_coeff,
    .param .u64 p_hid,
    .param .u64 p_nw,
    .param .u64 p_normed,
    .param .u32 p_do_norm
)
.reqntid 256, 1, 1
{{
    .shared .align 16 .b8 smem[32];
    .reg .pred %p_t0, %p_dn, %p_l0;
    .reg .f16 %rh_0, %rh_1;
    .reg .b32 %r_w<4>, %r_y<4>, %r_tid, %r_lane, %r_wid, %r_t, %r_g, %r_bf, %r_dn;
    .reg .u64 %rd_sub, %rd_sub1, %rd_base, %rd_coeff, %rd_hid, %rd_nw, %rd_normed, %rd_o, %rd_sm;
    .reg .f32 %f_a<8>, %f_h<8>, %f_s<8>, %f_b0, %f_b1, %f_d0, %f_d1, %f_c, %f_ss, %f_sh, %f_inv, %f_t;

    ld.param.u64 %rd_sub, [p_sub];
    ld.param.u64 %rd_base, [p_base];
    ld.param.u64 %rd_coeff, [p_coeff];
    ld.param.u64 %rd_hid, [p_hid];
    ld.param.u64 %rd_nw, [p_nw];
    ld.param.u64 %rd_normed, [p_normed];
    ld.param.u32 %r_dn, [p_do_norm];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_t, %ctaid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wid, %r_tid, 5;
    shr.u32 %r_g, %r_tid, 1;

    // base: side=1 (+8192 B), tap 0 at +0, tap 1 at +4096; 8 bf16 = 16 B/thread
    add.u64 %rd_base, %rd_base, 8192;
    mul.wide.u32 %rd_o, %r_tid, 16;
    add.u64 %rd_base, %rd_base, %rd_o;
    add.u64 %rd_nw, %rd_nw, %rd_o;

    // coeff: side=1 (+1024 B), tap 0 at +0, tap 1 at +512
    mul.wide.u32 %rd_o, %r_t, 2048; add.u64 %rd_coeff, %rd_coeff, %rd_o; add.u64 %rd_coeff, %rd_coeff, 1024;
    mul.wide.u32 %rd_o, %r_g, 4; add.u64 %rd_coeff, %rd_coeff, %rd_o;

    // sub & hid: [8, 2048] f32; 8 f32 = 32 B/thread
    mul.wide.u32 %rd_o, %r_t, 8192; add.u64 %rd_sub, %rd_sub, %rd_o; add.u64 %rd_hid, %rd_hid, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 32; add.u64 %rd_sub, %rd_sub, %rd_o; add.u64 %rd_hid, %rd_hid, %rd_o;

    ld.global.ca.v2.u32 {{%r_w0, %r_w1}}, [%rd_base];
    ld.global.ca.v2.u32 {{%r_w2, %r_w3}}, [%rd_base+8];
    ld.global.ca.f32 %f_d0, [%rd_coeff];
    ld.global.ca.v4.f32 {{%f_a0, %f_a1, %f_a2, %f_a3}}, [%rd_sub];
    ld.global.ca.v4.f32 {{%f_a4, %f_a5, %f_a6, %f_a7}}, [%rd_sub+16];
""")
        for p in range(4):
            i0, i1 = p * 2, p * 2 + 1
            self.emit(
                f"    shl.b32 %r_bf, %r_w{p}, 16; mov.b32 %f_b0, %r_bf;"
                f" add.f32 %f_c, %f_b0, %f_d0; mul.f32 %f_a{i0}, %f_c, %f_a{i0};"
            )
            self.emit(
                f"    and.b32 %r_bf, %r_w{p}, 0xFFFF0000; mov.b32 %f_b1, %r_bf;"
                f" add.f32 %f_c, %f_b1, %f_d0; mul.f32 %f_a{i1}, %f_c, %f_a{i1};"
            )

        self.emit(f"""
    setp.eq.u32 %p_t0, %r_t, 0;
    @%p_t0 bra {l_skip_t1};

    sub.u64 %rd_sub1, %rd_sub, 8192;
    ld.global.ca.v2.u32 {{%r_w0, %r_w1}}, [%rd_base+4096];
    ld.global.ca.v2.u32 {{%r_w2, %r_w3}}, [%rd_base+4104];
    ld.global.ca.f32 %f_d1, [%rd_coeff+512];
    ld.global.ca.v4.f32 {{%f_s0, %f_s1, %f_s2, %f_s3}}, [%rd_sub1];
    ld.global.ca.v4.f32 {{%f_s4, %f_s5, %f_s6, %f_s7}}, [%rd_sub1+16];
""")
        for p in range(4):
            i0, i1 = p * 2, p * 2 + 1
            self.emit(
                f"    shl.b32 %r_bf, %r_w{p}, 16; mov.b32 %f_b0, %r_bf;"
                f" add.f32 %f_c, %f_b0, %f_d1; fma.rn.f32 %f_a{i0}, %f_c, %f_s{i0}, %f_a{i0};"
            )
            self.emit(
                f"    and.b32 %r_bf, %r_w{p}, 0xFFFF0000; mov.b32 %f_b1, %r_bf;"
                f" add.f32 %f_c, %f_b1, %f_d1; fma.rn.f32 %f_a{i1}, %f_c, %f_s{i1}, %f_a{i1};"
            )

        self.emit(f"""{l_skip_t1}:
    ld.global.v4.f32 {{%f_h0, %f_h1, %f_h2, %f_h3}}, [%rd_hid];
    ld.global.v4.f32 {{%f_h4, %f_h5, %f_h6, %f_h7}}, [%rd_hid+16];""")
        for k in range(8):
            self.emit(f"    add.f32 %f_h{k}, %f_h{k}, %f_a{k};")
        self.emit("""    st.global.v4.f32 [%rd_hid], {%f_h0, %f_h1, %f_h2, %f_h3};
    st.global.v4.f32 [%rd_hid+16], {%f_h4, %f_h5, %f_h6, %f_h7};

    setp.eq.u32 %p_dn, %r_dn, 0;
    @%p_dn bra """ + l_ret + """;
    mul.f32 %f_ss, %f_h0, %f_h0;""")
        for k in range(1, 8):
            self.emit(f"    fma.rn.f32 %f_ss, %f_h{k}, %f_h{k}, %f_ss;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_ss, {off}, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;")
        self.emit(f"""    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {l_ws};
    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;
    st.shared.f32 [%rd_sm], %f_ss;
{l_ws}: bar.sync 0;
    mov.u64 %rd_sm, smem; ld.shared.f32 %f_ss, [%rd_sm];""")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_ss, %f_ss, %f_t;")
        self.emit("""    mul.f32 %f_ss, %f_ss, 0f3A000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.ftz.f32 %f_inv, %f_ss;

    mul.wide.u32 %rd_o, %r_t, 4096; add.u64 %rd_normed, %rd_normed, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 16; add.u64 %rd_normed, %rd_normed, %rd_o;
    ld.global.ca.v2.u32 {%r_w0, %r_w1}, [%rd_nw];
    ld.global.ca.v2.u32 {%r_w2, %r_w3}, [%rd_nw+8];""")
        for p in range(4):
            i0, i1 = p * 2, p * 2 + 1
            self.emit(
                f"    shl.b32 %r_bf, %r_w{p}, 16; mov.b32 %f_b0, %r_bf;"
                f" mul.f32 %f_t, %f_h{i0}, %f_inv; mul.f32 %f_t, %f_t, %f_b0; cvt.rn.f16.f32 %rh_0, %f_t;"
            )
            self.emit(
                f"    and.b32 %r_bf, %r_w{p}, 0xFFFF0000; mov.b32 %f_b1, %r_bf;"
                f" mul.f32 %f_t, %f_h{i1}, %f_inv; mul.f32 %f_t, %f_t, %f_b1; cvt.rn.f16.f32 %rh_1, %f_t;"
                f" mov.b32 %r_y{p}, {{%rh_0, %rh_1}};"
            )
        self.emit(f"""    st.global.v2.u32 [%rd_normed], {{%r_y0, %r_y1}};
    st.global.v2.u32 [%rd_normed+8], {{%r_y2, %r_y3}};
{l_ret}:
    ret;
}}
""")

    # ------------------------------------------------------------------
    # 5. df_conv_prep_f16_fast
    #    Grid = (4, 8, 1), Block = (128, 1, 1), SMEM = 0
    #    Same ABI as df_conv_prep_f16; 4 contiguous channels/thread
    #    (ch = (ctaid.x*128 + tid.x)*4 + k, sharing group g = gtid >> 2).
    # ------------------------------------------------------------------
    def emit_df_conv_prep_f16_fast(self):
        l_st = self.lbl("df_cpf_st")

        self.emit(f"""
.visible .entry df_conv_prep_f16_fast(
    .param .u64 p_x,
    .param .u64 p_base,
    .param .u64 p_coeff,
    .param .u64 p_y
)
.reqntid {DF_CONV_PREP_BLOCK}, 1, 1
{{
    .reg .pred %p_t0;
    .reg .f16 %rh_0, %rh_1;
    .reg .b32 %r_gtid, %r_t, %r_g, %r_bf, %r_b0, %r_b1, %r_x0, %r_x1, %r_y0, %r_y1;
    .reg .u64 %rd_x, %rd_xm1, %rd_base, %rd_coeff, %rd_y, %rd_o;
    .reg .f32 %f_a<4>, %f_x0, %f_x1, %f_b0, %f_b1, %f_d0, %f_d1, %f_c;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_base, [p_base];
    ld.param.u64 %rd_coeff, [p_coeff];
    ld.param.u64 %rd_y, [p_y];

    mov.u32 %r_gtid, %ctaid.x;
    shl.b32 %r_gtid, %r_gtid, 7;
    mov.u32 %r_bf, %tid.x;
    add.u32 %r_gtid, %r_gtid, %r_bf;
    mov.u32 %r_t, %ctaid.y;
    shr.u32 %r_g, %r_gtid, 2;

    mul.wide.u32 %rd_o, %r_gtid, 8;
    add.u64 %rd_base, %rd_base, %rd_o;
    add.u64 %rd_x, %rd_x, %rd_o;
    add.u64 %rd_y, %rd_y, %rd_o;

    mul.wide.u32 %rd_o, %r_t, 2048; add.u64 %rd_coeff, %rd_coeff, %rd_o;
    mul.wide.u32 %rd_o, %r_g, 4; add.u64 %rd_coeff, %rd_coeff, %rd_o;

    mul.wide.u32 %rd_o, %r_t, 4096;
    add.u64 %rd_x, %rd_x, %rd_o;
    add.u64 %rd_y, %rd_y, %rd_o;

    ld.global.ca.v2.u32 {{%r_b0, %r_b1}}, [%rd_base];
    ld.global.ca.f32 %f_d0, [%rd_coeff];
    ld.global.ca.v2.u32 {{%r_x0, %r_x1}}, [%rd_x];
""")
        for p in range(2):
            i0, i1 = p * 2, p * 2 + 1
            self.emit(
                f"    mov.b32 {{%rh_0, %rh_1}}, %r_x{p};"
                f" cvt.f32.f16 %f_x0, %rh_0; cvt.f32.f16 %f_x1, %rh_1;"
            )
            self.emit(
                f"    shl.b32 %r_bf, %r_b{p}, 16; mov.b32 %f_b0, %r_bf;"
                f" add.f32 %f_c, %f_b0, %f_d0; mul.f32 %f_a{i0}, %f_c, %f_x0;"
            )
            self.emit(
                f"    and.b32 %r_bf, %r_b{p}, 0xFFFF0000; mov.b32 %f_b1, %r_bf;"
                f" add.f32 %f_c, %f_b1, %f_d0; mul.f32 %f_a{i1}, %f_c, %f_x1;"
            )

        self.emit(f"""
    setp.eq.u32 %p_t0, %r_t, 0;
    @%p_t0 bra {l_st};

    sub.u64 %rd_xm1, %rd_x, 4096;
    ld.global.ca.v2.u32 {{%r_b0, %r_b1}}, [%rd_base+4096];
    ld.global.ca.f32 %f_d1, [%rd_coeff+512];
    ld.global.ca.v2.u32 {{%r_x0, %r_x1}}, [%rd_xm1];
""")
        for p in range(2):
            i0, i1 = p * 2, p * 2 + 1
            self.emit(
                f"    mov.b32 {{%rh_0, %rh_1}}, %r_x{p};"
                f" cvt.f32.f16 %f_x0, %rh_0; cvt.f32.f16 %f_x1, %rh_1;"
            )
            self.emit(
                f"    shl.b32 %r_bf, %r_b{p}, 16; mov.b32 %f_b0, %r_bf;"
                f" add.f32 %f_c, %f_b0, %f_d1; fma.rn.f32 %f_a{i0}, %f_c, %f_x0, %f_a{i0};"
            )
            self.emit(
                f"    and.b32 %r_bf, %r_b{p}, 0xFFFF0000; mov.b32 %f_b1, %r_bf;"
                f" add.f32 %f_c, %f_b1, %f_d1; fma.rn.f32 %f_a{i1}, %f_c, %f_x1, %f_a{i1};"
            )

        self.emit(f"""{l_st}:
    cvt.rn.f16.f32 %rh_0, %f_a0; cvt.rn.f16.f32 %rh_1, %f_a1; mov.b32 %r_y0, {{%rh_0, %rh_1}};
    cvt.rn.f16.f32 %rh_0, %f_a2; cvt.rn.f16.f32 %rh_1, %f_a3; mov.b32 %r_y1, {{%rh_0, %rh_1}};
    st.global.v2.u32 [%rd_y], {{%r_y0, %r_y1}};
    ret;
}}
""")
