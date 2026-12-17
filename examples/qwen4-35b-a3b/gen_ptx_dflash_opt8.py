"""Opt-8 deterministic SM86 (RTX 3090) PTX kernels for the DFlash2 drafter.

Provides ``DFlashOpt8Mixin`` for composition into ``PtxBuilder`` in
``gen_ptx_dflash_sm86.py``. Standalone-importable via both
``importlib.util.spec_from_file_location`` and ``runpy.run_path``, emitting
only raw ``self.emit(...)`` / ``self.lbl(...)`` PTX with explicit ``.reg``
declarations, static ``.shared .align 16 .b8 smem[N]`` (``N <= 48000``),
matching ``.reqntid``, zero ``.extern``, and zero ``atom.global`` /
``red.global`` instructions:

  1. ``df_lm_screen_m7_topk16``:
     Fused ``M <= 8`` (target ``M = 7``) 4-bit ``hi4`` LM-head screen + exact
     per-CTA top-16 extraction over the full 248,320 vocabulary (zero vocab
     pruning, eliminates the 7 MB ``db_lm_approx`` round-trip and separate
     ``df_topk16_stage1`` launch). Keeps ``X[8, 2048]`` (transposed, zero bank
     conflicts, 32,768 B) and ``SumX[8, 16]`` (512 B) resident in 33,280 B
     static SMEM (fits 3 CTAs/SM = 246 resident CTAs on SM86), double-buffers
     ``ld.global.cs.v4.u32`` across ``kt = 0..15``, keeps each warp's exact
     running top-16 per token across its 4-lane ``tid4`` quad in registers
     with a ``vote.sync.any.pred`` fast-skip and zero cross-warp barriers
     during the tile loop, then reuses ``smem[0..4095]`` once at exit to merge
     the 4 warps' 64 candidates per token into exact descending top-16 (lowest
     ID breaks ties; unused slots padded with ``(-inf, 0xFFFFFFFF)``).
     Supports any ``1 <= grid.x <= 656`` (default ``DF_LM_TOPK_CTAS = 656``,
     matching ``lm_head_screen_mma_m8_fast`` and avoiding 1-CTA/SM tail waves
     at 3 CTAs/SM while also staying evenly divisible at 1, 2, or 4 CTAs/SM).

  2. ``df_topk16_merge_any``:
     Generalized deterministic stage-2 top-16 merge for arbitrary ``G`` CTAs
     (replaces 64-CTA-hardcoded ``df_topk16_stage2``). Each of 256 threads
     keeps a full sorted top-16 in registers while scanning ``G * 16`` items
     with coalesced stride-256 reads (so even adversarial placement of all 16
     winners on one thread is exact), followed by 16 deterministic CTA argmax
     rounds (highest value, lowest ID breaks ties).

  3. ``df_rescore_topk16_from_vals``:
     Bit-exact clone of ``df_rescore_topk16_exact`` reading the ``approx``
     base directly from ``p_CandVals[m * 16 + c]`` (dropping ``p_Approx``),
     accumulating the identical ``lo4`` dot product, and re-sorting the 16
     candidates descending by value (lowest ID breaks ties) in place.

  4. ``df_requant_w8_to_w4_g32``:
     One-time load-time kernel converting already-packed ``W8_G128``
     (``[NT, KT, 32, 8]`` u32, ``u = q + 128``; ``S8`` ``[NT, KT, 8]`` BF16)
     directly into packed ``W4_GPTQ`` (``g = 32``, ``[NT, KT, 32, 4]`` u32,
     ``u = clamp(round(w / s4_q + 8), 0, 15)``; ``S4`` ``[NT, KT, 8, 4]`` BF16)
     consumed by ``gemm_w4_mma`` / ``gemm_w4_mma_db`` /
     ``gemm_w4_mma_sk_part_db``. One warp per ``(nt, kt)`` ``8 x 128`` tile.
"""

from __future__ import annotations

DF_LM_TOPK_CTAS = 656
DF_LM_TOPK_MAX_CTAS = 656
DF_LM_TOPK_K = 16
DF_LM_TOPK_BLOCK = 128
DF_LM_MERGE_BLOCK = 256
DF_LM_RESCORE_BLOCK = 256
DF_LM_REQUANT_BLOCK = 32
DF_LM_VOCAB = 248320
DF_LM_MAX_NT = DF_LM_VOCAB // 8  # 31040
DF_LM_MAX_M = 8

_DF_LM_SCREEN_SMEM_BYTES = 33280  # 8*2048*2 (X) + 8*16*4 (SumX)
_DF_LM_MERGE_SMEM_BYTES = 96  # 8*(f32 val + u32 id + u32 tid)
_DF_LM_RESCORE_SMEM_BYTES = 4288  # 2048*2 (X) + 16*4 (SumX) + 16*4 (vals) + 16*4 (ids)


class DFlashOpt8Mixin:
    """Mixin adding fused LM-screen top-16 and W8->W4 requant PTX kernels."""

    def emit_all_dflash_opt8(self):
        self.emit_df_lm_screen_m7_topk16()
        self.emit_df_topk16_merge_any()
        self.emit_df_rescore_topk16_from_vals()
        self.emit_df_requant_w8_to_w4_g32()

    # ------------------------------------------------------------------
    # 1. df_lm_screen_m7_topk16
    #    Grid = (G, 1, 1) [1 <= G <= 656], Block = (128, 1, 1), SMEM = 33,280 B
    #    Params: (p_Hi4, p_S, p_X, p_SumX, p_OutVals, p_OutIds, p_M, p_NT)
    # ------------------------------------------------------------------
    def emit_df_lm_screen_m7_topk16(self):
        l_tiles = self.lbl("df_lms_tl")
        l_kloop = self.lbl("df_lms_kl")
        l_kdone = self.lbl("df_lms_kd")
        l_cloop = self.lbl("df_lms_cl")
        l_cskip = self.lbl("df_lms_cs")
        l_ins_done = self.lbl("df_lms_id")
        l_done = self.lbl("df_lms_dn")
        l_mloop = self.lbl("df_lms_ml")
        l_mk = self.lbl("df_lms_mk")
        l_mnext = self.lbl("df_lms_mn")
        l_ret = self.lbl("df_lms_ret")

        self.emit(f"""
.visible .entry df_lm_screen_m7_topk16(
    .param .u64 p_Hi4,
    .param .u64 p_S,
    .param .u64 p_X,
    .param .u64 p_SumX,
    .param .u64 p_OutVals,
    .param .u64 p_OutIds,
    .param .u32 p_M,
    .param .u32 p_NT
)
.reqntid {DF_LM_TOPK_BLOCK}, 1, 1
{{
    .shared .align 16 .b8 smem[{_DF_LM_SCREEN_SMEM_BYTES}];
    .reg .pred %p_m0, %p_valid, %p_row, %p_done, %p_more, %p_gt, %p_eq, %p_ti;
    .reg .pred %p_hit, %p_any, %p_ins, %p_s, %p_k0, %p_cl, %p_kl;
    .reg .b32 %r_w<4>, %r_nw<4>, %r_ti<4>;
    .reg .b32 %r_tid, %r_bx, %r_grid, %r_stride, %r_wid, %r_lane, %r_gid, %r_tid4;
    .reg .b32 %r_M, %r_NT, %r_sm, %r_m, %r_vec, %r_msrc, %r_bytes, %r_idx, %r_v, %r_dst;
    .reg .b32 %r_abase, %r_sbase, %r_ar0, %r_sxp, %r_nt, %r_kt, %r_s0, %r_ns0;
    .reg .b32 %r_msk, %r_c6400, %r_a0, %r_a2, %r_b0, %r_b1, %r_bits, %r_t0, %r_t1;
    .reg .b32 %r_pair, %r_id0, %r_id1, %r_qbase, %r_my0, %r_mini, %r_minpos;
    .reg .b32 %r_cit, %r_sl, %r_src, %r_is, %r_ci, %r_wi, %r_wp, %r_oi, %r_op;
    .reg .b32 %r_bi, %r_outi, %r_k;
    .reg .u64 %rd_Hi4, %rd_S, %rd_X, %rd_SX, %rd_OV, %rd_OI;
    .reg .u64 %rd_o, %rd_src, %rd_p, %rd_wp, %rd_sp;
    .reg .f32 %f_tv<4>, %f_c<4>;
    .reg .f32 %f_sx, %f_bias, %f_sc0, %f_sc1, %f_acc0, %f_acc1;
    .reg .f32 %f_minv, %f_cs, %f_cv, %f_wv, %f_ov, %f_bv, %f_outv;

    ld.param.u32 %r_M, [p_M];
    setp.eq.u32 %p_m0, %r_M, 0;
    @%p_m0 bra {l_ret};
    min.u32 %r_M, %r_M, {DF_LM_MAX_M};

    ld.param.u64 %rd_Hi4, [p_Hi4];
    ld.param.u64 %rd_S, [p_S];
    ld.param.u64 %rd_X, [p_X];
    ld.param.u64 %rd_SX, [p_SumX];
    ld.param.u32 %r_NT, [p_NT];
    min.u32 %r_NT, %r_NT, {DF_LM_MAX_NT};

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_grid, %nctaid.x;
    shl.b32 %r_stride, %r_grid, 2;
    shr.u32 %r_wid, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tid4, %r_lane, 3;
    mov.u32 %r_sm, smem;

    // Stage X[0..M-1, 0..2047] f16 into smem[0..32767] transposed as
    // [kt=0..15, vec=0..15, m=0..7, 16 B] for 32-bank conflict-free A loads.
    // Out-of-range rows alias row 0 as src with src-size=0 (zero-filled).
    shr.u32 %r_m, %r_tid, 4;
    and.b32 %r_vec, %r_tid, 15;
    setp.lt.u32 %p_valid, %r_m, %r_M;
    selp.u32 %r_bytes, 16, 0, %p_valid;
    selp.u32 %r_msrc, %r_m, 0, %p_valid;
    mad.lo.u32 %r_idx, %r_msrc, 256, %r_vec;
    mul.wide.u32 %rd_o, %r_idx, 16;
    add.u64 %rd_src, %rd_X, %rd_o;
    mad.lo.u32 %r_v, %r_vec, 8, %r_m;
    mad.lo.u32 %r_dst, %r_v, 16, %r_sm;
""")
        for k in range(16):
            doff = 2048 * k
            soff = 256 * k
            d_addr = "%r_dst" if doff == 0 else f"%r_dst+{doff}"
            s_addr = "%rd_src" if soff == 0 else f"%rd_src+{soff}"
            self.emit(f"    cp.async.ca.shared.global [{d_addr}], [{s_addr}], 16, %r_bytes;")
            if k % 8 == 7:
                self.emit("    cp.async.commit_group;")

        self.emit(f"""
    // Stage SumX[0..M-1, 0..15] f32 into smem[32768..33279] as [kt=0..15, m=0..7].
    mul.wide.u32 %rd_o, %r_tid, 4;
    add.u64 %rd_p, %rd_SX, %rd_o;
    mov.f32 %f_sx, 0f00000000;
    @%p_valid ld.global.ca.f32 %f_sx, [%rd_p];
    mad.lo.u32 %r_dst, %r_v, 4, %r_sm;
    st.shared.f32 [%r_dst+32768], %f_sx;
    cp.async.wait_group 0;
    bar.sync 0;

    // Initialize each 4-lane quad's 16-slot running top-16 with distinct
    // sentinel IDs 0xFFFFFFF0 + pos (pos = tid4*4 + 0..3) so (val, -id) is a
    // strict total order across all 16 slots even before the buffer fills.
    shl.b32 %r_my0, %r_tid4, 2;
    mov.f32 %f_tv0, 0fFF800000; add.u32 %r_ti0, %r_my0, 0xFFFFFFF0;
    mov.f32 %f_tv1, 0fFF800000; add.u32 %r_ti1, %r_my0, 0xFFFFFFF1;
    mov.f32 %f_tv2, 0fFF800000; add.u32 %r_ti2, %r_my0, 0xFFFFFFF2;
    mov.f32 %f_tv3, 0fFF800000; add.u32 %r_ti3, %r_my0, 0xFFFFFFF3;
    mov.f32 %f_minv, 0fFF800000;
    mov.u32 %r_mini, 0xFFFFFFFF;
    mov.u32 %r_minpos, 15;

    setp.lt.u32 %p_row, %r_gid, %r_M;
    mad.lo.u32 %r_nt, %r_bx, 4, %r_wid;
    mul.wide.u32 %rd_o, %r_lane, 16;
    add.u64 %rd_Hi4, %rd_Hi4, %rd_o;
    mul.wide.u32 %rd_o, %r_tid4, 4;
    add.u64 %rd_S, %rd_S, %rd_o;
    mad.lo.u32 %r_abase, %r_lane, 4, %r_sm;
    mad.lo.u32 %r_sbase, %r_gid, 4, %r_sm;
    mov.b32 %r_msk, 0x000F000F;
    mov.b32 %r_c6400, 0x64006400;

{l_tiles}:
    setp.ge.u32 %p_done, %r_nt, %r_NT;
    @%p_done bra {l_done};

    mul.wide.u32 %rd_o, %r_nt, 8192;
    add.u64 %rd_wp, %rd_Hi4, %rd_o;
    mul.wide.u32 %rd_o, %r_nt, 256;
    add.u64 %rd_sp, %rd_S, %rd_o;
    ld.global.cs.v4.u32 {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_wp];
    ld.global.cs.u32 %r_s0, [%rd_sp];
    mov.u32 %r_kt, 0;
    mov.u32 %r_ar0, %r_abase;
    add.u32 %r_sxp, %r_sbase, 32768;
    mov.f32 %f_acc0, 0f00000000;
    mov.f32 %f_acc1, 0f00000000;

{l_kloop}:
    add.u32 %r_kt, %r_kt, 1;
    setp.lt.u32 %p_more, %r_kt, 16;
    add.u64 %rd_wp, %rd_wp, 512;
    add.u64 %rd_sp, %rd_sp, 16;
    @%p_more ld.global.cs.v4.u32 {{%r_nw0, %r_nw1, %r_nw2, %r_nw3}}, [%rd_wp];
    @%p_more ld.global.cs.u32 %r_ns0, [%rd_sp];

    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000;
    mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;
""")
        for ks in range(8):
            ao = 256 * ks
            a_addr0 = "%r_ar0" if ao == 0 else f"%r_ar0+{ao}"
            wr = f"%r_w{ks // 2}"
            sh = 8 * (ks % 2)
            self.emit(f"    ld.shared.u32 %r_a0, [{a_addr0}];")
            self.emit(f"    ld.shared.u32 %r_a2, [%r_ar0+{ao+128}];")
            if sh == 0:
                self.emit(
                    f"    lop3.b32 %r_b0, {wr}, %r_msk, %r_c6400, 0xEA;"
                    f" sub.f16x2 %r_b0, %r_b0, %r_c6400;"
                )
            else:
                self.emit(
                    f"    shr.u32 %r_bits, {wr}, {sh};"
                    f" lop3.b32 %r_b0, %r_bits, %r_msk, %r_c6400, 0xEA;"
                    f" sub.f16x2 %r_b0, %r_b0, %r_c6400;"
                )
            self.emit(
                f"    shr.u32 %r_bits, {wr}, {sh+4};"
                f" lop3.b32 %r_b1, %r_bits, %r_msk, %r_c6400, 0xEA;"
                f" sub.f16x2 %r_b1, %r_b1, %r_c6400;"
            )
            self.emit(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                " {%f_c0, %f_c1, %f_c2, %f_c3},"
                " {%r_a0, %r_a0, %r_a2, %r_a2},"
                " {%r_b0, %r_b1},"
                " {%f_c0, %f_c1, %f_c2, %f_c3};"
            )

        self.emit(f"""    shl.b32 %r_t0, %r_s0, 16; mov.b32 %f_sc0, %r_t0;
    and.b32 %r_t1, %r_s0, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;
    ld.shared.f32 %f_sx, [%r_sxp];
    mul.rn.f32 %f_bias, %f_sx, 0fC2F10000; // -120.5f * SumX[m, kt]
    fma.rn.f32 %f_c0, %f_c0, 0f41800000, %f_bias;
    fma.rn.f32 %f_c1, %f_c1, 0f41800000, %f_bias;
    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0;
    fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;

    @!%p_more bra {l_kdone};
    mov.b32 %r_w0, %r_nw0; mov.b32 %r_w1, %r_nw1;
    mov.b32 %r_w2, %r_nw2; mov.b32 %r_w3, %r_nw3;
    mov.b32 %r_s0, %r_ns0;
    add.u32 %r_ar0, %r_ar0, 2048;
    add.u32 %r_sxp, %r_sxp, 32;
    bra {l_kloop};

{l_kdone}:
    // Candidate pair for (m = gid, row = nt*8 + 2*tid4 + 0/1); guard row < 248320 and m < M.
    shl.b32 %r_pair, %r_tid4, 1;
    mad.lo.u32 %r_id0, %r_nt, 8, %r_pair;
    add.u32 %r_id1, %r_id0, 1;
    setp.lt.and.u32 %p_s, %r_id0, {DF_LM_VOCAB}, %p_row;
    selp.f32 %f_c0, %f_acc0, 0fFF800000, %p_s;
    selp.u32 %r_id0, %r_id0, 0xFFFFFFFF, %p_s;
    setp.lt.and.u32 %p_s, %r_id1, {DF_LM_VOCAB}, %p_row;
    selp.f32 %f_c1, %f_acc1, 0fFF800000, %p_s;
    selp.u32 %r_id1, %r_id1, 0xFFFFFFFF, %p_s;

    // Fast warp-wide threshold skip against each quad's 16th-best entry.
    setp.gt.f32 %p_gt, %f_c0, %f_minv;
    setp.eq.f32 %p_eq, %f_c0, %f_minv;
    setp.lt.and.u32 %p_ti, %r_id0, %r_mini, %p_eq;
    or.pred %p_hit, %p_gt, %p_ti;
    setp.gt.f32 %p_gt, %f_c1, %f_minv;
    setp.eq.f32 %p_eq, %f_c1, %f_minv;
    setp.lt.and.u32 %p_ti, %r_id1, %r_mini, %p_eq;
    or.pred %p_gt, %p_gt, %p_ti;
    or.pred %p_hit, %p_hit, %p_gt;
    vote.sync.any.pred %p_any, %p_hit, 0xffffffff;
    @!%p_any bra {l_ins_done};

    // Slow path: step through the 8 candidates per quad (4 tid4 lanes x 2 cols).
    shl.b32 %r_qbase, %r_gid, 2;
    shl.b32 %r_my0, %r_tid4, 2;
    mov.u32 %r_cit, 0;
{l_cloop}:
    and.b32 %r_sl, %r_cit, 3;
    setp.lt.u32 %p_k0, %r_cit, 4;
    selp.f32 %f_cs, %f_c0, %f_c1, %p_k0;
    selp.u32 %r_is, %r_id0, %r_id1, %p_k0;
    add.u32 %r_src, %r_qbase, %r_sl;
    shfl.sync.idx.b32 %f_cv, %f_cs, %r_src, 31, 0xffffffff;
    shfl.sync.idx.b32 %r_ci, %r_is, %r_src, 31, 0xffffffff;

    setp.gt.f32 %p_gt, %f_cv, %f_minv;
    setp.eq.f32 %p_eq, %f_cv, %f_minv;
    setp.lt.and.u32 %p_ti, %r_ci, %r_mini, %p_eq;
    or.pred %p_ins, %p_gt, %p_ti;
    vote.sync.any.pred %p_any, %p_ins, 0xffffffff;
    @!%p_any bra {l_cskip};

    setp.eq.and.u32 %p_s, %r_minpos, %r_my0, %p_ins;
    selp.f32 %f_tv0, %f_cv, %f_tv0, %p_s; selp.u32 %r_ti0, %r_ci, %r_ti0, %p_s;
    add.u32 %r_t0, %r_my0, 1;
    setp.eq.and.u32 %p_s, %r_minpos, %r_t0, %p_ins;
    selp.f32 %f_tv1, %f_cv, %f_tv1, %p_s; selp.u32 %r_ti1, %r_ci, %r_ti1, %p_s;
    add.u32 %r_t0, %r_my0, 2;
    setp.eq.and.u32 %p_s, %r_minpos, %r_t0, %p_ins;
    selp.f32 %f_tv2, %f_cv, %f_tv2, %p_s; selp.u32 %r_ti2, %r_ci, %r_ti2, %p_s;
    add.u32 %r_t0, %r_my0, 3;
    setp.eq.and.u32 %p_s, %r_minpos, %r_t0, %p_ins;
    selp.f32 %f_tv3, %f_cv, %f_tv3, %p_s; selp.u32 %r_ti3, %r_ci, %r_ti3, %p_s;

    // Recompute worst (smallest val, largest id tie-break) in each 4-lane quad.
    mov.f32 %f_wv, %f_tv0; mov.u32 %r_wi, %r_ti0; mov.u32 %r_wp, %r_my0;
""")
        for j in (1, 2, 3):
            self.emit(
                f"    add.u32 %r_t0, %r_my0, {j};"
                f" setp.lt.f32 %p_gt, %f_tv{j}, %f_wv;"
                f" setp.eq.f32 %p_eq, %f_tv{j}, %f_wv;"
                f" setp.gt.and.u32 %p_ti, %r_ti{j}, %r_wi, %p_eq;"
                f" or.pred %p_s, %p_gt, %p_ti;"
                f" selp.f32 %f_wv, %f_tv{j}, %f_wv, %p_s;"
                f" selp.u32 %r_wi, %r_ti{j}, %r_wi, %p_s;"
                f" selp.u32 %r_wp, %r_t0, %r_wp, %p_s;"
            )
        for off in (1, 2):
            self.emit(
                f"    shfl.sync.bfly.b32 %f_ov, %f_wv, {off}, 31, 0xffffffff;"
                f" shfl.sync.bfly.b32 %r_oi, %r_wi, {off}, 31, 0xffffffff;"
                f" shfl.sync.bfly.b32 %r_op, %r_wp, {off}, 31, 0xffffffff;"
                f" setp.lt.f32 %p_gt, %f_ov, %f_wv;"
                f" setp.eq.f32 %p_eq, %f_ov, %f_wv;"
                f" setp.gt.and.u32 %p_ti, %r_oi, %r_wi, %p_eq;"
                f" or.pred %p_s, %p_gt, %p_ti;"
                f" selp.f32 %f_wv, %f_ov, %f_wv, %p_s;"
                f" selp.u32 %r_wi, %r_oi, %r_wi, %p_s;"
                f" selp.u32 %r_wp, %r_op, %r_wp, %p_s;"
            )

        self.emit(f"""    mov.f32 %f_minv, %f_wv;
    mov.u32 %r_mini, %r_wi;
    mov.u32 %r_minpos, %r_wp;
{l_cskip}:
    add.u32 %r_cit, %r_cit, 1;
    setp.lt.u32 %p_cl, %r_cit, 8;
    @%p_cl bra {l_cloop};

{l_ins_done}:
    add.u32 %r_nt, %r_nt, %r_stride;
    bra {l_tiles};

{l_done}:
    // One-time CTA merge: reuse smem[0..4095] (vals [8, 4, 16] + ids [8, 4, 16]).
    bar.sync 0;
""")
        for j in range(4):
            self.emit(
                f"    setp.ge.u32 %p_s, %r_ti{j}, {DF_LM_VOCAB};"
                f" selp.u32 %r_ti{j}, 0xFFFFFFFF, %r_ti{j}, %p_s;"
                f" selp.f32 %f_tv{j}, 0fFF800000, %f_tv{j}, %p_s;"
            )

        self.emit(f"""    shl.b32 %r_t0, %r_gid, 8;
    shl.b32 %r_t1, %r_wid, 6;
    add.u32 %r_t0, %r_t0, %r_t1;
    shl.b32 %r_t1, %r_tid4, 4;
    add.u32 %r_t0, %r_t0, %r_t1;
    add.u32 %r_t0, %r_t0, %r_sm;
    st.shared.v4.f32 [%r_t0], {{%f_tv0, %f_tv1, %f_tv2, %f_tv3}};
    st.shared.v4.u32 [%r_t0+2048], {{%r_ti0, %r_ti1, %r_ti2, %r_ti3}};
    bar.sync 0;

    ld.param.u64 %rd_OV, [p_OutVals];
    ld.param.u64 %rd_OI, [p_OutIds];

    // Warp wid merges tokens m = wid, wid + 4 (64 -> 16, 2 items/lane, no sync).
    mov.u32 %r_m, %r_wid;
{l_mloop}:
    setp.ge.u32 %p_done, %r_m, %r_M;
    @%p_done bra {l_ret};
    shl.b32 %r_t0, %r_m, 8;
    shl.b32 %r_t1, %r_lane, 2;
    add.u32 %r_t0, %r_t0, %r_t1;
    add.u32 %r_t0, %r_t0, %r_sm;
    ld.shared.f32 %f_tv0, [%r_t0];      ld.shared.u32 %r_ti0, [%r_t0+2048];
    ld.shared.f32 %f_tv1, [%r_t0+128];  ld.shared.u32 %r_ti1, [%r_t0+2176];
    mov.f32 %f_outv, 0fFF800000;
    mov.u32 %r_outi, 0xFFFFFFFF;
    mov.u32 %r_k, 0;
{l_mk}:
    setp.gt.f32 %p_gt, %f_tv1, %f_tv0;
    setp.eq.f32 %p_eq, %f_tv1, %f_tv0;
    setp.lt.and.u32 %p_ti, %r_ti1, %r_ti0, %p_eq;
    or.pred %p_s, %p_gt, %p_ti;
    selp.f32 %f_bv, %f_tv1, %f_tv0, %p_s;
    selp.u32 %r_bi, %r_ti1, %r_ti0, %p_s;
""")
        for off in (16, 8, 4, 2, 1):
            self.emit(
                f"    shfl.sync.bfly.b32 %f_ov, %f_bv, {off}, 31, 0xffffffff;"
                f" shfl.sync.bfly.b32 %r_oi, %r_bi, {off}, 31, 0xffffffff;"
                f" setp.gt.f32 %p_gt, %f_ov, %f_bv;"
                f" setp.eq.f32 %p_eq, %f_ov, %f_bv;"
                f" setp.lt.and.u32 %p_ti, %r_oi, %r_bi, %p_eq;"
                f" or.pred %p_s, %p_gt, %p_ti;"
                f" selp.f32 %f_bv, %f_ov, %f_bv, %p_s;"
                f" selp.u32 %r_bi, %r_oi, %r_bi, %p_s;"
            )

        self.emit(f"""    setp.eq.u32 %p_eq, %r_lane, %r_k;
    selp.f32 %f_outv, %f_bv, %f_outv, %p_eq;
    selp.u32 %r_outi, %r_bi, %r_outi, %p_eq;
    setp.eq.u32 %p_eq, %r_ti0, %r_bi;
    selp.f32 %f_tv0, 0fFF800000, %f_tv0, %p_eq;
    selp.u32 %r_ti0, 0xFFFFFFFF, %r_ti0, %p_eq;
    setp.eq.u32 %p_eq, %r_ti1, %r_bi;
    selp.f32 %f_tv1, 0fFF800000, %f_tv1, %p_eq;
    selp.u32 %r_ti1, 0xFFFFFFFF, %r_ti1, %p_eq;
    add.u32 %r_k, %r_k, 1;
    setp.lt.u32 %p_kl, %r_k, {DF_LM_TOPK_K};
    @%p_kl bra {l_mk};

    setp.lt.u32 %p_s, %r_lane, {DF_LM_TOPK_K};
    @!%p_s bra {l_mnext};
    mad.lo.u32 %r_t0, %r_m, %r_grid, %r_bx;
    shl.b32 %r_t0, %r_t0, 4;
    add.u32 %r_t0, %r_t0, %r_lane;
    mul.wide.u32 %rd_o, %r_t0, 4;
    add.u64 %rd_p, %rd_OV, %rd_o; st.global.f32 [%rd_p], %f_outv;
    add.u64 %rd_p, %rd_OI, %rd_o; st.global.u32 [%rd_p], %r_outi;
{l_mnext}:
    add.u32 %r_m, %r_m, 4;
    bra {l_mloop};

{l_ret}:
    ret;
}}
""")

    # ------------------------------------------------------------------
    # 2. df_topk16_merge_any
    #    Grid = (M, 1, 1), Block = (256, 1, 1), SMEM = 96 B
    #    Params: (p_InVals, p_InIds, p_OutVals, p_OutIds, p_G)
    # ------------------------------------------------------------------
    def emit_df_topk16_merge_any(self):
        l_scan = self.lbl("df_tm_sc")
        l_next = self.lbl("df_tm_nx")
        l_sdone = self.lbl("df_tm_sd")
        l_kloop = self.lbl("df_tm_kl")
        l_ws = self.lbl("df_tm_ws")
        l_nosh = self.lbl("df_tm_ns")
        l_ret = self.lbl("df_tm_ret")

        def emit_better3(va: str, ia: str, ta: str, vb: str, ib: str, tb: str):
            self.emit(
                f"    setp.gt.f32 %p_gt, {va}, {vb};"
                f" setp.eq.f32 %p_eq, {va}, {vb};"
                f" setp.lt.u32 %p_ti, {ia}, {ib};"
                f" setp.eq.u32 %p_ieq, {ia}, {ib};"
                f" setp.lt.and.u32 %p_ieq, {ta}, {tb}, %p_ieq;"
                f" or.pred %p_ti, %p_ti, %p_ieq;"
                f" and.pred %p_ti, %p_ti, %p_eq;"
                f" or.pred %p_sw, %p_gt, %p_ti;"
                f" selp.f32 {vb}, {va}, {vb}, %p_sw;"
                f" selp.u32 {ib}, {ia}, {ib}, %p_sw;"
                f" selp.u32 {tb}, {ta}, {tb}, %p_sw;"
            )

        self.emit(f"""
.visible .entry df_topk16_merge_any(
    .param .u64 p_InVals,
    .param .u64 p_InIds,
    .param .u64 p_OutVals,
    .param .u64 p_OutIds,
    .param .u32 p_G
)
.reqntid {DF_LM_MERGE_BLOCK}, 1, 1
{{
    .shared .align 16 .b8 smem[{_DF_LM_MERGE_SMEM_BYTES}];
    .reg .pred %p_lp, %p_inv, %p_gt, %p_eq, %p_ti, %p_ieq, %p_sw, %p_l0, %p_eqt, %p_kl;
    .reg .b32 %r_ti<16>;
    .reg .b32 %r_tid, %r_lane, %r_wid, %r_m, %r_G, %r_n, %r_i, %r_id, %r_sm, %r_t0;
    .reg .b32 %r_k, %r_bi, %r_bt, %r_si, %r_st, %r_gi, %r_gt, %r_outi;
    .reg .u64 %rd_iv, %rd_ii, %rd_ov, %rd_oi, %rd_o, %rd_a;
    .reg .f32 %f_tv<16>;
    .reg .f32 %f_v, %f_bv, %f_sv, %f_gv, %f_outv;

    ld.param.u64 %rd_iv, [p_InVals];
    ld.param.u64 %rd_ii, [p_InIds];
    ld.param.u64 %rd_ov, [p_OutVals];
    ld.param.u64 %rd_oi, [p_OutIds];
    ld.param.u32 %r_G, [p_G];

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wid, %r_tid, 5;
    mov.u32 %r_m, %ctaid.x;
    mov.u32 %r_sm, smem;

    shl.b32 %r_n, %r_G, 4;
    mul.wide.u32 %rd_o, %r_m, %r_n;
    shl.b64 %rd_o, %rd_o, 2;
    add.u64 %rd_iv, %rd_iv, %rd_o;
    add.u64 %rd_ii, %rd_ii, %rd_o;
""")
        for j in range(16):
            self.emit(f"    mov.f32 %f_tv{j}, 0fFF800000; mov.u32 %r_ti{j}, 0xFFFFFFFF;")

        self.emit(f"""
    mov.u32 %r_i, %r_tid;
{l_scan}:
    setp.ge.u32 %p_lp, %r_i, %r_n;
    @%p_lp bra {l_sdone};
    mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_a, %rd_iv, %rd_o; ld.global.ca.f32 %f_v, [%rd_a];
    add.u64 %rd_a, %rd_ii, %rd_o; ld.global.ca.u32 %r_id, [%rd_a];
    setp.eq.u32 %p_inv, %r_id, 0xFFFFFFFF;
    selp.f32 %f_v, 0fFF800000, %f_v, %p_inv;

    setp.gt.f32 %p_gt, %f_v, %f_tv15;
    setp.eq.f32 %p_eq, %f_v, %f_tv15;
    setp.lt.and.u32 %p_ti, %r_id, %r_ti15, %p_eq;
    or.pred %p_sw, %p_gt, %p_ti;
    @!%p_sw bra {l_next};
    mov.f32 %f_tv15, %f_v; mov.u32 %r_ti15, %r_id;
""")
        for j in range(15, 0, -1):
            jm = j - 1
            self.emit(
                f"    setp.gt.f32 %p_gt, %f_tv{j}, %f_tv{jm};"
                f" setp.eq.f32 %p_eq, %f_tv{j}, %f_tv{jm};"
                f" setp.lt.and.u32 %p_ti, %r_ti{j}, %r_ti{jm}, %p_eq;"
                f" or.pred %p_sw, %p_gt, %p_ti;"
                f" @!%p_sw bra {l_next};"
                f" mov.f32 %f_bv, %f_tv{jm}; mov.u32 %r_bi, %r_ti{jm};"
                f" mov.f32 %f_tv{jm}, %f_tv{j}; mov.u32 %r_ti{jm}, %r_ti{j};"
                f" mov.f32 %f_tv{j}, %f_bv; mov.u32 %r_ti{j}, %r_bi;"
            )

        self.emit(f"""{l_next}:
    add.u32 %r_i, %r_i, {DF_LM_MERGE_BLOCK};
    bra {l_scan};

{l_sdone}:
    setp.eq.u32 %p_l0, %r_lane, 0;
    mov.f32 %f_outv, 0fFF800000;
    mov.u32 %r_outi, 0xFFFFFFFF;
    mov.u32 %r_k, 0;
{l_kloop}:
    mov.f32 %f_bv, %f_tv0;
    mov.u32 %r_bi, %r_ti0;
    mov.u32 %r_bt, %r_tid;
""")
        for off in (16, 8, 4, 2, 1):
            self.emit(
                f"    shfl.sync.bfly.b32 %f_sv, %f_bv, {off}, 31, 0xffffffff;"
                f" shfl.sync.bfly.b32 %r_si, %r_bi, {off}, 31, 0xffffffff;"
                f" shfl.sync.bfly.b32 %r_st, %r_bt, {off}, 31, 0xffffffff;"
            )
            emit_better3("%f_sv", "%r_si", "%r_st", "%f_bv", "%r_bi", "%r_bt")

        self.emit(f"""    @!%p_l0 bra {l_ws};
    mad.lo.u32 %r_t0, %r_wid, 4, %r_sm;
    st.shared.f32 [%r_t0], %f_bv;
    st.shared.u32 [%r_t0+32], %r_bi;
    st.shared.u32 [%r_t0+64], %r_bt;
{l_ws}:
    bar.sync 0;
    ld.shared.f32 %f_gv, [%r_sm];
    ld.shared.u32 %r_gi, [%r_sm+32];
    ld.shared.u32 %r_gt, [%r_sm+64];
""")
        for w in range(1, 8):
            wo = w * 4
            self.emit(
                f"    ld.shared.f32 %f_sv, [%r_sm+{wo}];"
                f" ld.shared.u32 %r_si, [%r_sm+{32+wo}];"
                f" ld.shared.u32 %r_st, [%r_sm+{64+wo}];"
            )
            emit_better3("%f_sv", "%r_si", "%r_st", "%f_gv", "%r_gi", "%r_gt")

        self.emit(f"""    bar.sync 0;
    setp.eq.u32 %p_eqt, %r_tid, %r_k;
    selp.f32 %f_outv, %f_gv, %f_outv, %p_eqt;
    selp.u32 %r_outi, %r_gi, %r_outi, %p_eqt;

    setp.eq.u32 %p_eqt, %r_tid, %r_gt;
    @!%p_eqt bra {l_nosh};
""")
        for j in range(15):
            self.emit(f"    mov.f32 %f_tv{j}, %f_tv{j+1}; mov.u32 %r_ti{j}, %r_ti{j+1};")
        self.emit(f"""    mov.f32 %f_tv15, 0fFF800000; mov.u32 %r_ti15, 0xFFFFFFFF;
{l_nosh}:
    add.u32 %r_k, %r_k, 1;
    setp.lt.u32 %p_kl, %r_k, {DF_LM_TOPK_K};
    @%p_kl bra {l_kloop};

    setp.lt.u32 %p_kl, %r_tid, {DF_LM_TOPK_K};
    @!%p_kl bra {l_ret};
    mad.lo.u32 %r_t0, %r_m, {DF_LM_TOPK_K}, %r_tid;
    mul.wide.u32 %rd_o, %r_t0, 4;
    add.u64 %rd_a, %rd_ov, %rd_o; st.global.f32 [%rd_a], %f_outv;
    add.u64 %rd_a, %rd_oi, %rd_o; st.global.u32 [%rd_a], %r_outi;
{l_ret}:
    ret;
}}
""")

    # ------------------------------------------------------------------
    # 3. df_rescore_topk16_from_vals
    #    Grid = (M, 1, 1), Block = (256, 1, 1), SMEM = 4,288 B
    #    Params: (p_Lo4, p_S, p_X, p_SumX, p_CandIds, p_CandVals, p_M)
    # ------------------------------------------------------------------
    def emit_df_rescore_topk16_from_vals(self):
        l_lx = self.lbl("df_rsfv_lx")
        l_lsx = self.lbl("df_rsfv_lsx")
        l_sxd = self.lbl("df_rsfv_sxd")
        l_wl = self.lbl("df_rsfv_wl")
        l_kl = self.lbl("df_rsfv_kl")
        l_wn = self.lbl("df_rsfv_wn")
        l_wd = self.lbl("df_rsfv_wd")
        l_so = self.lbl("df_rsfv_so")
        l_si = self.lbl("df_rsfv_si")
        l_sp = self.lbl("df_rsfv_sp")
        l_st = self.lbl("df_rsfv_st")
        l_ret = self.lbl("df_rsfv_ret")

        self.emit(f"""
.visible .entry df_rescore_topk16_from_vals(
    .param .u64 p_Lo4,
    .param .u64 p_S,
    .param .u64 p_X,
    .param .u64 p_SumX,
    .param .u64 p_CandIds,
    .param .u64 p_CandVals,
    .param .u32 p_M
)
.reqntid {DF_LM_RESCORE_BLOCK}, 1, 1
{{
    // smem: X[2048] f16 (4096 B) + SumX[16] f32 (64 B) + vals[16] f32 (64 B) + ids[16] u32 (64 B) = 4288 B
    .shared .align 16 .b8 smem[{_DF_LM_RESCORE_SMEM_BYTES}];
    .reg .pred %p_oob, %p_lp, %p_ok, %p_t4, %p_t0, %p_gt, %p_eq, %p_sw, %p_in;
    .reg .b16 %rh_0, %rh_1;
    .reg .b32 %r_tid, %r_ntid, %r_wid, %r_lane, %r_nw, %r_m, %r_M, %r_i, %r_w, %r_cand, %r_t4, %r_lg;
    .reg .b32 %r_tok, %r_stok, %r_rnt, %r_rg, %r_la, %r_kt, %r_l<4>, %r_rx, %r_rs, %r_c0, %r_c1, %r_tmp;
    .reg .b32 %r_si, %r_sj, %r_ki, %r_idj;
    .reg .u64 %rd_L4, %rd_S, %rd_X, %rd_SX, %rd_CI, %rd_CV, %rd_o, %rd_a, %rd_sm, %rd_lp, %rd_sp, %rd_xp;
    .reg .f32 %f_tot, %f_gs, %f_rs, %f_sx, %f_w0, %f_w1, %f_x0, %f_x1, %f_sh, %f_ap, %f_ex, %f_kv, %f_vj;

    ld.param.u64 %rd_L4, [p_Lo4];
    ld.param.u64 %rd_S, [p_S];
    ld.param.u64 %rd_X, [p_X];
    ld.param.u64 %rd_SX, [p_SumX];
    ld.param.u64 %rd_CI, [p_CandIds];
    ld.param.u64 %rd_CV, [p_CandVals];
    ld.param.u32 %r_M, [p_M];

    mov.u32 %r_m, %ctaid.x;
    setp.ge.u32 %p_oob, %r_m, %r_M;
    @%p_oob bra {l_ret};

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    shr.u32 %r_wid, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_nw, %r_ntid, 5;
    and.b32 %r_t4, %r_lane, 3;
    shr.u32 %r_lg, %r_lane, 2;

    // Stage X[m, 0..2047] f16 (1024 u32s) into smem[0..4095]
    mul.wide.u32 %rd_o, %r_m, 4096; add.u64 %rd_a, %rd_X, %rd_o;
    mov.u64 %rd_sm, smem;
    mov.u32 %r_i, %r_tid;
{l_lx}:
    setp.ge.u32 %p_lp, %r_i, 1024;
    @%p_lp bra {l_lsx};
    mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_lp, %rd_a, %rd_o; ld.global.ca.u32 %r_tmp, [%rd_lp];
    add.u64 %rd_xp, %rd_sm, %rd_o; st.shared.u32 [%rd_xp], %r_tmp;
    add.u32 %r_i, %r_i, %r_ntid;
    bra {l_lx};

{l_lsx}:
    setp.lt.u32 %p_lp, %r_tid, 16;
    @!%p_lp bra {l_sxd};
    mul.wide.u32 %rd_o, %r_m, 64; add.u64 %rd_a, %rd_SX, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.ca.f32 %f_sx, [%rd_a];
    add.u64 %rd_xp, %rd_sm, %rd_o; st.shared.f32 [%rd_xp+4096], %f_sx;
{l_sxd}:
    bar.sync 0;

    // Score 16 candidates: 8 per warp (4 lanes = tid4 0..3 per candidate), warp-uniform loop over w=0..1
    setp.eq.u32 %p_t4, %r_t4, 0;
    mov.u32 %r_w, %r_wid;
{l_wl}:
    setp.ge.u32 %p_lp, %r_w, 2;
    @%p_lp bra {l_wd};
    shl.b32 %r_cand, %r_w, 3; add.u32 %r_cand, %r_cand, %r_lg;
    mad.lo.u32 %r_i, %r_m, 16, %r_cand; mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_a, %rd_CI, %rd_o; ld.global.ca.u32 %r_tok, [%rd_a];
    setp.lt.u32 %p_ok, %r_tok, {DF_LM_VOCAB};
    selp.u32 %r_stok, %r_tok, 0, %p_ok;

    shr.u32 %r_rnt, %r_stok, 3; and.b32 %r_rg, %r_stok, 7;
    shl.b32 %r_la, %r_rg, 2; add.u32 %r_la, %r_la, %r_t4;
    mul.wide.u32 %rd_o, %r_rnt, 8192; add.u64 %rd_lp, %rd_L4, %rd_o;
    mul.wide.u32 %rd_o, %r_la, 16; add.u64 %rd_lp, %rd_lp, %rd_o;
    mul.wide.u32 %rd_o, %r_rnt, 256; add.u64 %rd_sp, %rd_S, %rd_o;
    mul.wide.u32 %rd_o, %r_rg, 2; add.u64 %rd_sp, %rd_sp, %rd_o;
    mul.wide.u32 %rd_o, %r_t4, 4; add.u64 %rd_xp, %rd_sm, %rd_o;

    mov.f32 %f_tot, 0f00000000;
    mov.u32 %r_kt, 0;
{l_kl}:
    ld.global.ca.v4.u32 {{%r_l0, %r_l1, %r_l2, %r_l3}}, [%rd_lp];
    ld.global.ca.u16 %r_rs, [%rd_sp]; shl.b32 %r_rs, %r_rs, 16; mov.b32 %f_rs, %r_rs;
    mov.f32 %f_gs, 0f00000000;
""")
        for p in range(4):
            for q, sh in enumerate((0, 4, 8, 12)):
                xoff = p * 64 + q * 16
                self.emit(f"    ld.shared.u32 %r_rx, [%rd_xp+{xoff}];")
                if sh == 0:
                    self.emit(
                        f"    and.b32 %r_c0, %r_l{p}, 0xF;"
                        f" shr.u32 %r_c1, %r_l{p}, 16; and.b32 %r_c1, %r_c1, 0xF;"
                    )
                else:
                    self.emit(
                        f"    shr.u32 %r_c0, %r_l{p}, {sh}; and.b32 %r_c0, %r_c0, 0xF;"
                        f" shr.u32 %r_c1, %r_l{p}, {sh+16}; and.b32 %r_c1, %r_c1, 0xF;"
                    )
                self.emit("    cvt.rn.f32.u32 %f_w0, %r_c0; cvt.rn.f32.u32 %f_w1, %r_c1;")
                self.emit("    mov.b32 {%rh_0, %rh_1}, %r_rx; cvt.f32.f16 %f_x0, %rh_0; cvt.f32.f16 %f_x1, %rh_1;")
                self.emit("    fma.rn.f32 %f_gs, %f_w0, %f_x0, %f_gs; fma.rn.f32 %f_gs, %f_w1, %f_x1, %f_gs;")

        self.emit(f"""    shfl.sync.bfly.b32 %f_sh, %f_gs, 2, 31, 0xffffffff; add.f32 %f_gs, %f_gs, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_gs, 1, 31, 0xffffffff; add.f32 %f_gs, %f_gs, %f_sh;
    mul.wide.u32 %rd_o, %r_kt, 4; add.u64 %rd_a, %rd_sm, %rd_o; ld.shared.f32 %f_sx, [%rd_a+4096];
    fma.rn.f32 %f_gs, %f_sx, 0fC0F00000, %f_gs; // -7.5f * SumX[m, kt]
    fma.rn.f32 %f_tot, %f_gs, %f_rs, %f_tot;
    add.u64 %rd_lp, %rd_lp, 512; add.u64 %rd_sp, %rd_sp, 16; add.u64 %rd_xp, %rd_xp, 256;
    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_lp, %r_kt, 16; @%p_lp bra {l_kl};

    @!%p_t4 bra {l_wn};
    mad.lo.u32 %r_i, %r_m, 16, %r_cand; mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_a, %rd_CV, %rd_o; ld.global.ca.f32 %f_ap, [%rd_a];
    add.f32 %f_ex, %f_ap, %f_tot;
    selp.f32 %f_ex, %f_ex, 0fFF7FFFFF, %p_ok;
    mul.wide.u32 %rd_o, %r_cand, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    st.shared.f32 [%rd_a+4160], %f_ex;
    st.shared.u32 [%rd_a+4224], %r_tok;
{l_wn}:
    add.u32 %r_w, %r_w, %r_nw;
    bra {l_wl};

{l_wd}:
    bar.sync 0;

    // Insertion sort 16 items descending by val, ties broken by lowest token ID
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra {l_st};
    mov.u32 %r_si, 1;
{l_so}:
    mul.wide.u32 %rd_o, %r_si, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    ld.shared.f32 %f_kv, [%rd_a+4160]; ld.shared.u32 %r_ki, [%rd_a+4224];
    mov.u32 %r_sj, %r_si;
{l_si}:
    setp.eq.u32 %p_in, %r_sj, 0; @%p_in bra {l_sp};
    sub.u32 %r_tmp, %r_sj, 1;
    mul.wide.u32 %rd_o, %r_tmp, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    ld.shared.f32 %f_vj, [%rd_a+4160]; ld.shared.u32 %r_idj, [%rd_a+4224];
    // Move j-1 right if (kv > vj) || (kv == vj && ki < idj)
    setp.gt.f32 %p_gt, %f_kv, %f_vj;
    setp.eq.f32 %p_eq, %f_kv, %f_vj;
    setp.lt.and.u32 %p_eq, %r_ki, %r_idj, %p_eq;
    or.pred %p_sw, %p_gt, %p_eq;
    @!%p_sw bra {l_sp};
    st.shared.f32 [%rd_a+4164], %f_vj; st.shared.u32 [%rd_a+4228], %r_idj;
    mov.u32 %r_sj, %r_tmp;
    bra {l_si};
{l_sp}:
    mul.wide.u32 %rd_o, %r_sj, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    st.shared.f32 [%rd_a+4160], %f_kv; st.shared.u32 [%rd_a+4224], %r_ki;
    add.u32 %r_si, %r_si, 1; setp.lt.u32 %p_lp, %r_si, 16; @%p_lp bra {l_so};

{l_st}:
    bar.sync 0;
    setp.lt.u32 %p_lp, %r_tid, 16;
    @!%p_lp bra {l_ret};
    mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    ld.shared.f32 %f_ex, [%rd_a+4160]; ld.shared.u32 %r_tok, [%rd_a+4224];
    mad.lo.u32 %r_i, %r_m, 16, %r_tid; mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_a, %rd_CV, %rd_o; st.global.f32 [%rd_a], %f_ex;
    add.u64 %rd_a, %rd_CI, %rd_o; st.global.u32 [%rd_a], %r_tok;
{l_ret}:
    ret;
}}
""")

    # ------------------------------------------------------------------
    # 4. df_requant_w8_to_w4_g32
    #    Grid = (NT, KT, 1), Block = (32, 1, 1), SMEM = 0 B
    #    Params: (p_W8, p_S8, p_W4, p_S4, p_NT, p_KT)
    # ------------------------------------------------------------------
    def emit_df_requant_w8_to_w4_g32(self):
        l_ret = self.lbl("df_rq_ret")
        # Nibble bit positions for (s0.c0, s0.c1, s0.c2, s0.c3, s1.c0, s1.c1, s1.c2, s1.c3)
        # matching pack_u4_mma / gemm_w4_mma / gemm_w4_mma_db.
        shifts = (0, 16, 4, 20, 8, 24, 12, 28)

        self.emit(f"""
.visible .entry df_requant_w8_to_w4_g32(
    .param .u64 p_W8,
    .param .u64 p_S8,
    .param .u64 p_W4,
    .param .u64 p_S4,
    .param .u32 p_NT,
    .param .u32 p_KT
)
.reqntid {DF_LM_REQUANT_BLOCK}, 1, 1
{{
    .reg .pred %p_oob, %p_z, %p_t4z;
    .reg .b16 %h_s<4>;
    .reg .b32 %r_w<8>, %r_o<4>;
    .reg .b32 %r_lane, %r_gid, %r_tid4, %r_nt, %r_kt, %r_NT, %r_KT;
    .reg .b32 %r_s8, %r_u, %r_q, %r_t, %r_sp0, %r_sp1;
    .reg .u64 %rd_w8, %rd_s8, %rd_w4, %rd_s4, %rd_tile, %rd_o, %rd_lo;
    .reg .f32 %f_w<8>;
    .reg .f32 %f_s8, %f_am, %f_sh, %f_s4, %f_s4q, %f_den, %f_t;

    ld.param.u32 %r_NT, [p_NT];
    ld.param.u32 %r_KT, [p_KT];
    mov.u32 %r_nt, %ctaid.x;
    mov.u32 %r_kt, %ctaid.y;
    setp.ge.u32 %p_oob, %r_nt, %r_NT;
    setp.ge.or.u32 %p_oob, %r_kt, %r_KT, %p_oob;
    @%p_oob bra {l_ret};

    ld.param.u64 %rd_w8, [p_W8];
    ld.param.u64 %rd_s8, [p_S8];
    ld.param.u64 %rd_w4, [p_W4];
    ld.param.u64 %rd_s4, [p_S4];

    mov.u32 %r_lane, %tid.x;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tid4, %r_lane, 3;

    // tile = nt * KT + kt
    mul.wide.u32 %rd_tile, %r_nt, %r_KT;
    cvt.u64.u32 %rd_o, %r_kt;
    add.u64 %rd_tile, %rd_tile, %rd_o;

    // W8: [NT, KT, 32, 8] u32 (1024 B/tile, 32 B/lane)
    shl.b64 %rd_o, %rd_tile, 10;
    mul.wide.u32 %rd_lo, %r_lane, 32;
    add.u64 %rd_w8, %rd_w8, %rd_o;
    add.u64 %rd_w8, %rd_w8, %rd_lo;
    ld.global.cs.v4.u32 {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_w8];
    ld.global.cs.v4.u32 {{%r_w4, %r_w5, %r_w6, %r_w7}}, [%rd_w8+16];

    // S8: [NT, KT, 8] u16 BF16 (16 B/tile, 2 B/row)
    shl.b64 %rd_o, %rd_tile, 4;
    mul.wide.u32 %rd_lo, %r_gid, 2;
    add.u64 %rd_s8, %rd_s8, %rd_o;
    add.u64 %rd_s8, %rd_s8, %rd_lo;
    ld.global.ca.u16 %r_s8, [%rd_s8];
    shl.b32 %r_s8, %r_s8, 16;
    mov.b32 %f_s8, %r_s8;
""")
        for g in range(4):
            # Decode the 8 W8 weights owned by this lane in K=32 group g
            # (slices s0 = 2*g, s1 = 2*g + 1; 4 bytes each).
            for sub in (0, 1):
                wreg = f"%r_w{2 * g + sub}"
                for b in range(4):
                    idx = sub * 4 + b
                    self.emit(
                        f"    bfe.u32 %r_u, {wreg}, {8 * b}, 8;"
                        f" sub.s32 %r_q, %r_u, 128;"
                        f" cvt.rn.f32.s32 %f_w{idx}, %r_q;"
                        f" mul.rn.f32 %f_w{idx}, %f_w{idx}, %f_s8;"
                    )
            self.emit("    abs.f32 %f_am, %f_w0;")
            for idx in range(1, 8):
                self.emit(f"    abs.f32 %f_t, %f_w{idx}; max.f32 %f_am, %f_am, %f_t;")
            for off in (1, 2):
                self.emit(
                    f"    shfl.sync.bfly.b32 %f_sh, %f_am, {off}, 31, 0xffffffff;"
                    f" max.f32 %f_am, %f_am, %f_sh;"
                )
            # Symmetric W4_GPTQ (zero-point 8 -> signed [-7..7] fits in [1..15]):
            # s4 = absmax / 7.0f, round to BF16, quantize against quantized s4_q.
            self.emit(
                f"    div.rn.f32 %f_s4, %f_am, 0f40E00000;"
                f" cvt.rn.bf16.f32 %h_s{g}, %f_s4;"
                f" mov.b32 %r_t, {{%h_s{g}, %h_s{g}}};"
                f" and.b32 %r_t, %r_t, 0xFFFF0000;"
                f" mov.b32 %f_s4q, %r_t;"
                f" setp.eq.f32 %p_z, %f_s4q, 0f00000000;"
                f" selp.f32 %f_den, 0f3F800000, %f_s4q, %p_z;"
            )
            for idx, sh in enumerate(shifts):
                self.emit(
                    f"    div.rn.f32 %f_t, %f_w{idx}, %f_den;"
                    f" add.rn.f32 %f_t, %f_t, 0f41000000;"
                    f" cvt.rni.s32.f32 %r_q, %f_t;"
                    f" max.s32 %r_q, %r_q, 0; min.s32 %r_q, %r_q, 15;"
                    f" selp.u32 %r_q, 8, %r_q, %p_z;"
                )
                if idx == 0:
                    self.emit(f"    mov.b32 %r_o{g}, %r_q;")
                else:
                    self.emit(f"    shl.b32 %r_q, %r_q, {sh}; or.b32 %r_o{g}, %r_o{g}, %r_q;")

        self.emit(f"""
    // W4: [NT, KT, 32, 4] u32 (512 B/tile, 16 B/lane)
    shl.b64 %rd_o, %rd_tile, 9;
    mul.wide.u32 %rd_lo, %r_lane, 16;
    add.u64 %rd_w4, %rd_w4, %rd_o;
    add.u64 %rd_w4, %rd_w4, %rd_lo;
    st.global.v4.u32 [%rd_w4], {{%r_o0, %r_o1, %r_o2, %r_o3}};

    // S4: [NT, KT, 8, 4] u16 BF16 (64 B/tile, 8 B/row); lane tid4==0 writes row gid.
    setp.eq.u32 %p_t4z, %r_tid4, 0;
    @!%p_t4z bra {l_ret};
    shl.b64 %rd_o, %rd_tile, 6;
    mul.wide.u32 %rd_lo, %r_gid, 8;
    add.u64 %rd_s4, %rd_s4, %rd_o;
    add.u64 %rd_s4, %rd_s4, %rd_lo;
    mov.b32 %r_sp0, {{%h_s0, %h_s1}};
    mov.b32 %r_sp1, {{%h_s2, %h_s3}};
    st.global.v2.u32 [%rd_s4], {{%r_sp0, %r_sp1}};

{l_ret}:
    ret;
}}
""")
