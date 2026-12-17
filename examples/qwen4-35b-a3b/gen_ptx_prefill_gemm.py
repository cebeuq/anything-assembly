"""Optimized SM86 (RTX 3090) prefill GEMM and MoE kernels for PTXBuilder.

Standalone mixin (safe under ``runpy.run_path`` with no import of the driver)
preserving the exact entry names and parameter ABIs of ``gen_ptx_prefill_sm86.py``:
  - ``pf_gemm_w4_{f16,f32}``: vectorized 16 B scale loads (2x ``v4.u32`` vs 16x ``u16``),
    zero-extra-register W+S prefetch at ``p == 3`` (and prologue), and ``s * 8.0``
    ``HFMA2`` K=64 folding (``p in (1, 3)``) on the FP16-acc path.
  - ``pf_gemm_w8_{f16,f32}``: zero-extra-register W+S prefetch overlapping the
    final ``ks == 3`` HMMAs (FP16-acc) and ``cp.async.wait_group`` + ``bar.sync``,
    plus deferred epilogue param loads to stay well under ``.maxnreg 128``.
  - ``pf_hc_up_mix_{f16,f32}``: pipelined W+S prefetch (FP16-acc), row-shift preload
    in static SMEM, batched ``.cs`` loads of ``Xn`` hidden behind ``fast_sigmoid``,
    bank-conflict-free 3-stream reduction cutting ``bar.sync 0`` from 8 to 4 per ``bx``
    (3 on the first ``bx``), and vectorized ``st.global.u32`` output stores.
  - ``pf_moe_w13_bm{64,32,16}_{f16,f32}``: 16 B ``v4.u32`` scale loads, prologue +
    ``p == 3`` W+S prefetch, and epilogue live-range trimming (descriptor stashed in
    unused ``dsmem[meta_off + 1024]``) to keep ``<= 128`` regs (``BM=64``) and
    ``.maxnreg 64`` (``BM=16``) at zero spills.
  - ``pf_moe_w2_bm{64,32,16}_{f16,f32}`` + ``pf_moe_reduce_top8_hc_cn``: matched
    BF16-slots pair (4,096 B/route, 32,768 B/token — 2x smaller bandwidth), with
    ``.cs`` slot stores, batched ``ld.global.cs.v2.u32`` reads, and strict ascending
    FP32 accumulation ``s = 0..7``.
"""

PF_MOE_SLOTS_BF16 = True
PF_MOE_SLOT_STRIDE_BYTES = 4096
PF_MOE_TOK_SLOT_STRIDE_BYTES = 32768
PF_HC_UP_GRID_X = 32
PF_HC_UP_SMEM = 45312

_HC_RED_OFF = 32768
_HC_RSH_OFF = _HC_RED_OFF + 3 * 2 * 2 * 32 * 8 * 4  # 45056
assert _HC_RSH_OFF + 64 * 4 == PF_HC_UP_SMEM <= 49152

_MOE_DESC_REL_OFF = 1024  # Inside the unused meta_off+768..2047 tail of dsmem.


def emit_cp_async_16(b, dst32: str, src64: str, valid_bytes=None, hint: str = "L2::128B"):
    suf = f".{hint}" if hint else ""
    if valid_bytes is None:
        b.emit(f"    cp.async.cg.shared.global{suf} [{dst32}], [{src64}], 16;")
    else:
        b.emit(f"    cp.async.cg.shared.global{suf} [{dst32}], [{src64}], 16, {valid_bytes};")


def emit_ldmatrix(b, regs: list[str], addr: str, trans: bool = False):
    ts = ".trans" if trans else ""
    b.emit(
        f"    ldmatrix.sync.aligned.m8n8.x{len(regs)}{ts}.shared.b16 "
        f"{{{', '.join(regs)}}}, [{addr}];"
    )


def emit_mma(b, op: str, d: list[str], a: list[str], br: list[str], c: list[str]):
    b.emit(
        f"    mma.sync.aligned.{op} "
        f"{{{', '.join(d)}}}, {{{', '.join(a)}}}, {{{', '.join(br)}}}, {{{', '.join(c)}}};"
    )


def emit_e2m1_lut_pair_hi(b, w_reg: str, hiL: str, hiH: str):
    """Decode pack_u4_mma u32 into exact normal IEEE FP16 high bytes.

    Expects preloaded %r_clo=0x3E3C3800, %r_chi=0x46444240, %r_c80=0x80808080.
    """
    b.emit(f"    and.b32 %r_sel, {w_reg}, 0x7777; prmt.b32 %r_mag, %r_clo, %r_chi, %r_sel;")
    b.emit(f"    prmt.b32 %r_sgn, %r_c80, %r_c80, {w_reg}; shl.b32 %r_s7, %r_sgn, 7;")
    b.emit(f"    lop3.b32 {hiL}, %r_mag, %r_s7, %r_c80, 0xF8;")
    b.emit(f"    shr.u32 %r_wh, {w_reg}, 16; and.b32 %r_sel, %r_wh, 0x7777;")
    b.emit(f"    prmt.b32 %r_mag, %r_clo, %r_chi, %r_sel; prmt.b32 %r_sgn, %r_c80, %r_c80, %r_wh;")
    b.emit(f"    shl.b32 %r_s7, %r_sgn, 7; lop3.b32 {hiH}, %r_mag, %r_s7, %r_c80, 0xF8;")


def emit_e2m1_unpack_slice(b, hiL: str, hiH: str, sub: int, b0: str, b1: str):
    """Interleave pre-decoded FP16 high bytes into {b0={c0,c1}, b1={c2,c3}} f16x2."""
    sel = "0x5140" if sub == 0 else "0x7362"
    b.emit(f"    prmt.b32 %r_ep, {hiL}, {hiH}, {sel};")
    b.emit(f"    prmt.b32 {b0}, %r_ep, %r_zero, 0x1404; prmt.b32 {b1}, %r_ep, %r_zero, 0x3424;")


def _emit_nvfp4_load_ws(b, w_off_b1: int, s_off_b1: int):
    """Issue 2x W and 2x S 16-byte loads for both NVFP4 branches at (%rd_wp, %rd_sp)."""
    b.emit("    ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp];")
    b.emit(f"    ld.global.ca.v4.u32 {{%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}}, [%rd_wp+{w_off_b1}];")
    b.emit("    ld.global.ca.v4.u32 {%r_s0a_0,%r_s0b_0,%r_s0a_1,%r_s0b_1}, [%rd_sp];")
    b.emit(
        f"    ld.global.ca.v4.u32 {{%r_s1a_0,%r_s1b_0,%r_s1a_1,%r_s1b_1}}, [%rd_sp+{s_off_b1}];"
    )


class PrefillGemmMixin:
    # =========================================================================
    # 1. pf_gemm_w4_{f16,f32}: W4_GPTQ g=32 (BM=64, BN=128, BK=128, 2 stages)
    # =========================================================================
    def emit_pf_gemm_w4_fast(self, acc_f16: bool):
        # Leave uncapped: ptxas 12.8 spills when given an explicit .maxnreg 128 here.
        name = "pf_gemm_w4_f16" if acc_f16 else "pf_gemm_w4_f32"
        self.begin_kernel(
            [
                f".visible .entry {name}(",
                "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_X, .param .u64 p_Out,",
                "    .param .u64 p_Shift, .param .u32 p_M, .param .u32 p_N, .param .u32 p_K",
                ")",
                ".reqntid 256, 1, 1",
                "{",
            ],
            smem_bytes=32768,
        )
        e = self.emit
        e("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_X, [p_X];")
        e("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_N, [p_N]; ld.param.u32 %r_K, [p_K];")
        e("    add.u32 %r_NT, %r_N, 7; shr.u32 %r_NT, %r_NT, 3; shr.u32 %r_KT, %r_K, 7;")
        self.emit_cta_swizzle_gm4()
        e("    mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e("    and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, smem;")
        e("    shl.b32 %r_m0, %r_by, 6;")
        l_w4ex = self.lbl("w4ex")
        e(f"    setp.ge.u32 %p_moob, %r_m0, %r_M; @%p_moob bra {l_w4ex};")
        e("    shl.b32 %r_nt0, %r_bx, 4; mad.lo.u32 %r_nt0, %r_wid, 2, %r_nt0; add.u32 %r_nt1, %r_nt0, 1;")
        e("    setp.lt.u32 %p_n0, %r_nt0, %r_NT; setp.lt.u32 %p_n1, %r_nt1, %r_NT;")

        # W stride per nt = KT*512 (= sstr << 3), S stride per nt = KT*64.
        # Keep only nt0 base pointers live across kloop; recompute strides from p_K on demand.
        e("    shl.b32 %r_sstr, %r_KT, 6; shl.b32 %r_wstr, %r_sstr, 3;")
        e("    mul.wide.u32 %rd_lw, %r_lane, 16; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        e("    mul.wide.u32 %rd_nw, %r_nt0, %r_wstr; add.u64 %rd_wp0, %rd_W, %rd_nw; add.u64 %rd_wp0, %rd_wp0, %rd_lw;")
        e("    mul.wide.u32 %rd_ns, %r_nt0, %r_sstr; add.u64 %rd_sp0, %rd_S, %rd_ns; add.u64 %rd_sp0, %rd_sp0, %rd_sco;")

        # cp.async.cg setup: 64x128 f16 (P=16, 256 B/row), 4 vecs/thread.
        # Hold only rd_ga0 + p_v0..3 instead of four 64-bit pointers; reload p_X/p_K when staging.
        e("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15;")
        e("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        e("    shl.b32 %r_co0, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs;")
        e("    shl.b32 %r_rb, %r_K, 1;")
        e("    shl.b32 %r_vb, %r_cv, 4; cvt.u64.u32 %rd_vb, %r_vb;")
        e("    add.u32 %r_mg0, %r_m0, %r_cr;")
        e("    mul.wide.u32 %rd_t, %r_mg0, %r_rb; add.u64 %rd_ga0, %rd_X, %rd_t; add.u64 %rd_ga0, %rd_ga0, %rd_vb;")
        for i in range(4):
            e(f"    add.u32 %r_mg, %r_mg0, {i*16}; setp.lt.u32 %p_v{i}, %r_mg, %r_M;")

        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        e("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")

        for mi in range(4):
            for ni in (0, 1):
                for j in range(4):
                    e(f"    mov.f32 %f_acc_{mi}_{ni}_{j}, 0f00000000;")
        e("    mov.b32 %r_zero, 0; mov.b32 %r_msk, 0x000F000F;")
        if acc_f16:
            e("    mov.b32 %r_c58, 0x58005800; mov.b32 %r_cm129, 0xD808D808;")
        else:
            e("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6408, 0x64086408;")

        l_kd = self.lbl("kdone")
        e(f"    setp.eq.u32 %p_kz, %r_KT, 0; @%p_kz bra {l_kd};")

        def emit_x_stage():
            e("    ld.param.u64 %rd_Xb, [p_X]; ld.param.u32 %r_xK, [p_K]; shl.b32 %r_x16, %r_xK, 5;")
            e("    mov.u64 %rd_gt, %rd_ga0; cvt.u64.u32 %rd_s16, %r_x16;")
            for i in range(4):
                if i > 0:
                    e("    add.u64 %rd_gt, %rd_gt, %rd_s16;")
                e(f"    selp.u64 %rd_g, %rd_gt, %rd_Xb, %p_v{i}; selp.u32 %r_sz, 16, 0, %p_v{i};")
                emit_cp_async_16(self, f"%r_dst+{i*4096}" if i else "%r_dst", "%rd_g", "%r_sz")
            e("    add.u64 %rd_ga0, %rd_ga0, 256;")

        def emit_load_ws():
            e("    ld.param.u32 %r_wK, [p_K]; shr.u32 %r_wKT, %r_wK, 7;")
            e("    shl.b32 %r_ws, %r_wKT, 9; cvt.u64.u32 %rd_wo, %r_ws; add.u64 %rd_wp1, %rd_wp0, %rd_wo;")
            e("    shl.b32 %r_ss, %r_wKT, 6; cvt.u64.u32 %rd_so, %r_ss; add.u64 %rd_sp1, %rd_sp0, %rd_so;")
            e("    @%p_n0 ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0];")
            e("    @%p_n1 ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1];")
            e("    @%p_n0 ld.global.ca.v4.u32 {%r_s0_0,%r_s0_1,%r_s0_2,%r_s0_3}, [%rd_sp0];")
            e("    @%p_n1 ld.global.ca.v4.u32 {%r_s1_0,%r_s1_1,%r_s1_2,%r_s1_3}, [%rd_sp1];")

        def emit_w4_deq(wreg, sh0, sh1, b0, b1):
            if acc_f16:
                if sh0 == 0:
                    e(f"    lop3.b32 {b0}, {wreg}, %r_msk, %r_c58, 0xEA; add.f16x2 {b0}, {b0}, %r_cm129;")
                else:
                    e(f"    shr.u32 %r_dt, {wreg}, {sh0}; lop3.b32 {b0}, %r_dt, %r_msk, %r_c58, 0xEA; add.f16x2 {b0}, {b0}, %r_cm129;")
                e(f"    shr.u32 %r_dt, {wreg}, {sh1}; lop3.b32 {b1}, %r_dt, %r_msk, %r_c58, 0xEA; add.f16x2 {b1}, {b1}, %r_cm129;")
            else:
                if sh0 == 0:
                    e(f"    lop3.b32 {b0}, {wreg}, %r_msk, %r_c6400, 0xEA; sub.f16x2 {b0}, {b0}, %r_c6408;")
                else:
                    e(f"    shr.u32 %r_dt, {wreg}, {sh0}; lop3.b32 {b0}, %r_dt, %r_msk, %r_c6400, 0xEA; sub.f16x2 {b0}, {b0}, %r_c6408;")
                e(f"    shr.u32 %r_dt, {wreg}, {sh1}; lop3.b32 {b1}, %r_dt, %r_msk, %r_c6400, 0xEA; sub.f16x2 {b1}, {b1}, %r_c6408;")

        def emit_extract_sf_f16(p: int):
            # S layout per thread (16 B): [s0_0,s0_1 | s0_2,s0_3 | s1_0,s1_1 | s1_2,s1_3] bf16.
            # Scale by 8.0 before packing to f16x2 (cancels /8 in dequant, avoids FP16 underflow).
            ra = p // 2
            rb = ra + 2
            for ni in (0, 1):
                if p % 2 == 0:
                    e(f"    shl.b32 %r_st0, %r_s{ni}_{ra}, 16; mov.b32 %f_sc0, %r_st0; mul.f32 %f_sc0, %f_sc0, 0f41000000;")
                    e(f"    shl.b32 %r_st1, %r_s{ni}_{rb}, 16; mov.b32 %f_sc1, %r_st1; mul.f32 %f_sc1, %f_sc1, 0f41000000;")
                else:
                    e(f"    and.b32 %r_st0, %r_s{ni}_{ra}, 0xFFFF0000; mov.b32 %f_sc0, %r_st0; mul.f32 %f_sc0, %f_sc0, 0f41000000;")
                    e(f"    and.b32 %r_st1, %r_s{ni}_{rb}, 0xFFFF0000; mov.b32 %f_sc1, %r_st1; mul.f32 %f_sc1, %f_sc1, 0f41000000;")
                # cvt puts first f32 source in high half (col = tid4*2 + 1).
                e(f"    cvt.rn.f16x2.f32 %r_sf{ni}, %f_sc1, %f_sc0;")

        def emit_prefetch_next_ws():
            l_nwpf = self.lbl("nwpf")
            e(f"    @!%p_more bra {l_nwpf};")
            e("    add.u64 %rd_wp0, %rd_wp0, 512; add.u64 %rd_sp0, %rd_sp0, 64;")
            emit_load_ws()
            e(f"{l_nwpf}:")

        # Prologue: stage X_0 and overlap W_0 + S_0 before entering the K loop.
        e("    add.u32 %r_dst, %r_sbase, %r_co0;")
        emit_x_stage()
        e("    cp.async.commit_group;")
        # Zero-init once for predicated-off tail N-tiles (preserved across all iterations).
        for ni in (0, 1):
            e(f"    mov.u32 %r_w{ni}_0, 0; mov.u32 %r_w{ni}_1, 0; mov.u32 %r_w{ni}_2, 0; mov.u32 %r_w{ni}_3, 0;")
            e(f"    mov.u32 %r_s{ni}_0, 0; mov.u32 %r_s{ni}_1, 0; mov.u32 %r_s{ni}_2, 0; mov.u32 %r_s{ni}_3, 0;")
        emit_load_ws()
        e("    mov.u32 %r_srd, 0; mov.u32 %r_rem, %r_KT;")

        l_kl = self.lbl("kloop")
        l_npf = self.lbl("npf")
        e(f"{l_kl}:")
        e("    cp.async.wait_group 0; bar.sync 0;")
        e("    sub.u32 %r_rem, %r_rem, 1; setp.ne.u32 %p_more, %r_rem, 0;")
        e(f"    @!%p_more bra {l_npf};")
        e("    xor.b32 %r_swr, %r_srd, 16384; add.u32 %r_dst, %r_sbase, %r_swr; add.u32 %r_dst, %r_dst, %r_co0;")
        emit_x_stage()
        e("    cp.async.commit_group;")
        e(f"{l_npf}: add.u32 %r_srp, %r_sbase, %r_srd;")

        for p in range(4):
            if acc_f16:
                for sub, (sh0, sh1) in enumerate(((0, 4), (8, 12))):
                    for ni in (0, 1):
                        emit_w4_deq(f"%r_w{ni}_{p}", sh0, sh1, f"%r_b{ni}_{sub}_0", f"%r_b{ni}_{sub}_1")
                if p == 3:
                    # Extract last scale pair, then reuse W and S registers in-place for kt+1.
                    emit_extract_sf_f16(3)
                    emit_prefetch_next_ws()
                # Process 2 M-tiles at a time so K=32 partials stay in 8 regs with full ILP.
                for mg in (0, 2):
                    for sub in (0, 1):
                        ks = 2 * p + sub
                        e(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_srp, %r_lk;")
                        for dm, mi in enumerate((mg, mg + 1)):
                            emit_ldmatrix(
                                self,
                                ["%r_a0", "%r_a1", "%r_a2", "%r_a3"],
                                f"%r_lk+{mi*4096}" if mi else "%r_lk",
                            )
                            for ni in (0, 1):
                                ti = dm * 2 + ni
                                d = [f"%r_t{ti}_0", f"%r_t{ti}_1"]
                                c = ["%r_zero", "%r_zero"] if sub == 0 else d
                                emit_mma(
                                    self,
                                    "m16n8k16.row.col.f16.f16.f16.f16",
                                    d,
                                    ["%r_a0", "%r_a1", "%r_a2", "%r_a3"],
                                    [f"%r_b{ni}_{sub}_0", f"%r_b{ni}_{sub}_1"],
                                    c,
                                )
                    if p < 3 and mg == 0:
                        emit_extract_sf_f16(p)
                    for dm, mi in enumerate((mg, mg + 1)):
                        for ni in (0, 1):
                            ti = dm * 2 + ni
                            h0, h1 = f"%r_h_{mi}_{ni}_0", f"%r_h_{mi}_{ni}_1"
                            t0, t1 = f"%r_t{ti}_0", f"%r_t{ti}_1"
                            if p in (0, 2):
                                e(f"    mul.f16x2 {h0}, {t0}, %r_sf{ni}; mul.f16x2 {h1}, {t1}, %r_sf{ni};")
                            else:
                                e(f"    fma.rn.f16x2 {h0}, {t0}, %r_sf{ni}, {h0}; fma.rn.f16x2 {h1}, {t1}, %r_sf{ni}, {h1};")
                                e(f"    mov.b32 {{%h_0, %h_1}}, {h0}; cvt.f32.f16 %f_p0, %h_0; cvt.f32.f16 %f_p1, %h_1;")
                                e(f"    mov.b32 {{%h_0, %h_1}}, {h1}; cvt.f32.f16 %f_p2, %h_0; cvt.f32.f16 %f_p3, %h_1;")
                                e(f"    add.rn.f32 %f_acc_{mi}_{ni}_0, %f_acc_{mi}_{ni}_0, %f_p0; add.rn.f32 %f_acc_{mi}_{ni}_1, %f_acc_{mi}_{ni}_1, %f_p1;")
                                e(f"    add.rn.f32 %f_acc_{mi}_{ni}_2, %f_acc_{mi}_{ni}_2, %f_p2; add.rn.f32 %f_acc_{mi}_{ni}_3, %f_acc_{mi}_{ni}_3, %f_p3;")
            else:
                # Exact FP32 reference path (bit-identical to scalar-scale version).
                ra = p // 2
                rb = ra + 2
                for ni in (0, 1):
                    if p % 2 == 0:
                        e(f"    shl.b32 %r_st0, %r_s{ni}_{ra}, 16; mov.b32 %f_sc0, %r_st0;")
                        e(f"    shl.b32 %r_st1, %r_s{ni}_{rb}, 16; mov.b32 %f_sc1, %r_st1;")
                    else:
                        e(f"    and.b32 %r_st0, %r_s{ni}_{ra}, 0xFFFF0000; mov.b32 %f_sc0, %r_st0;")
                        e(f"    and.b32 %r_st1, %r_s{ni}_{rb}, 0xFFFF0000; mov.b32 %f_sc1, %r_st1;")
                    emit_w4_deq(f"%r_w{ni}_{p}", 0, 4, "%r_b00", "%r_b01")
                    emit_w4_deq(f"%r_w{ni}_{p}", 8, 12, "%r_b10", "%r_b11")
                    if p == 3 and ni == 1:
                        emit_prefetch_next_ws()
                    e(f"    xor.b32 %r_lk0, %r_ldmb, {(2*p)*32}; add.u32 %r_lk0, %r_srp, %r_lk0;")
                    e(f"    xor.b32 %r_lk1, %r_ldmb, {(2*p+1)*32}; add.u32 %r_lk1, %r_srp, %r_lk1;")
                    for mi in range(4):
                        e("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
                        emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk0+{mi*4096}" if mi else "%r_lk0")
                        emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", ["%f_c0", "%f_c1", "%f_c2", "%f_c3"], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b00", "%r_b01"], ["%f_c0", "%f_c1", "%f_c2", "%f_c3"])
                        emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk1+{mi*4096}" if mi else "%r_lk1")
                        emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", ["%f_c0", "%f_c1", "%f_c2", "%f_c3"], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b10", "%r_b11"], ["%f_c0", "%f_c1", "%f_c2", "%f_c3"])
                        e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_c0, %f_sc0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_c1, %f_sc1, %f_acc_{mi}_{ni}_1;")
                        e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_c2, %f_sc0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_c3, %f_sc1, %f_acc_{mi}_{ni}_3;")

        e(f"    xor.b32 %r_srd, %r_srd, 16384; @%p_more bra {l_kl};")
        e(f"{l_kd}:")

        # Epilogue: reload params and lane indices here so they stay dead in kloop.
        e("    ld.param.u64 %rd_O, [p_Out]; ld.param.u64 %rd_Sh, [p_Shift];")
        e("    ld.param.u32 %r_eM, [p_M]; ld.param.u32 %r_eN, [p_N];")
        e("    mov.u32 %r_etid, %tid.x; and.b32 %r_elane, %r_etid, 31;")
        e("    shr.u32 %r_egid, %r_elane, 2; and.b32 %r_et4, %r_elane, 3; shl.b32 %r_t2, %r_et4, 1;")
        e("    add.u32 %r_ent1, %r_nt0, 1;")
        for mi in range(4):
            for ri, r_off in ((0, 0), (1, 8)):
                l_rs = self.lbl("rs")
                e(f"    add.u32 %r_row, %r_m0, %r_egid; add.u32 %r_row, %r_row, {mi*16 + r_off};")
                e(f"    setp.ge.u32 %p_ro, %r_row, %r_eM; @%p_ro bra {l_rs};")
                self.emit_load_row_shift("%rd_Sh", "%r_row", "%f_rsh")
                e("    mul.wide.u32 %rd_rb, %r_row, %r_eN; shl.b64 %rd_rb, %rd_rb, 2; add.u64 %rd_rb, %rd_O, %rd_rb;")
                for ni, nt_reg in ((0, "%r_nt0"), (1, "%r_ent1")):
                    f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                    l_cs = self.lbl("cs")
                    l_c1 = self.lbl("c1")
                    e(f"    shl.b32 %r_col, {nt_reg}, 3; add.u32 %r_col, %r_col, %r_t2;")
                    e(f"    setp.ge.u32 %p_co, %r_col, %r_eN; @%p_co bra {l_cs};")
                    e(f"    mul.rn.f32 %f_v0, {f0}, %f_rsh; mul.rn.f32 %f_v1, {f1}, %f_rsh;")
                    e("    mul.wide.u32 %rd_co, %r_col, 4; add.u64 %rd_op, %rd_rb, %rd_co;")
                    e(f"    add.u32 %r_col1, %r_col, 1; setp.ge.u32 %p_c1, %r_col1, %r_eN; @%p_c1 bra {l_c1};")
                    e(f"    st.global.v2.f32 [%rd_op], {{%f_v0, %f_v1}}; bra {l_cs};")
                    e(f"{l_c1}: st.global.f32 [%rd_op], %f_v0;")
                    e(f"{l_cs}:")
                e(f"{l_rs}:")
        e(f"{l_w4ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 2. pf_gemm_w8_{f16,f32}: W8_G128 (BM=64, BN=128, BK=64, 2 stages)
    # =========================================================================
    def _emit_w8_kloop_and_setup_fast(self, acc_f16: bool, l_exit: str):
        e = self.emit
        e("    mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e("    and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, smem;")
        e("    shl.b32 %r_m0, %r_by, 6;")
        e(f"    setp.ge.u32 %p_moob, %r_m0, %r_M; @%p_moob bra {l_exit};")
        e("    shl.b32 %r_nt0, %r_bx, 4; mad.lo.u32 %r_nt0, %r_wid, 2, %r_nt0; add.u32 %r_nt1, %r_nt0, 1;")
        e("    setp.lt.u32 %p_n0, %r_nt0, %r_NT; setp.lt.u32 %p_n1, %r_nt1, %r_NT;")
        e("    shr.u32 %r_KT, %r_K, 7;")

        # Weight & scale pointers (per nt: KT*1024 B W, KT*16 B S).
        e("    mul.lo.u32 %r_wstr, %r_KT, 1024; shl.b32 %r_sstr, %r_KT, 4;")
        e("    mul.wide.u32 %rd_lw, %r_lane, 32; shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")
        for ni in (0, 1):
            e(f"    mul.wide.u32 %rd_nw, %r_nt{ni}, %r_wstr; add.u64 %rd_wp{ni}, %rd_W, %rd_nw; add.u64 %rd_wp{ni}, %rd_wp{ni}, %rd_lw;")
            e(f"    mul.wide.u32 %rd_ns, %r_nt{ni}, %r_sstr; add.u64 %rd_sp{ni}, %rd_S, %rd_ns; add.u64 %rd_sp{ni}, %rd_sp{ni}, %rd_sco;")

        # cp.async.cg setup: 64x64 f16 = 512 vecs (P=8, 128 B/row), 2 vecs/thread.
        e("    shr.u32 %r_cr, %r_tid, 3; and.b32 %r_cv, %r_tid, 7;")
        e("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        e("    shl.b32 %r_co0, %r_cr, 7; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs;")
        e("    add.u32 %r_cps0, %r_sbase, %r_co0;")
        e("    shl.b32 %r_rb, %r_K, 1; shl.b32 %r_vb, %r_cv, 4; cvt.u64.u32 %rd_vb, %r_vb;")
        e("    add.u32 %r_mg0, %r_m0, %r_cr; setp.lt.u32 %p_v0, %r_mg0, %r_M;")
        e("    mul.wide.u32 %rd_t, %r_mg0, %r_rb; add.u64 %rd_t, %rd_X, %rd_t; add.u64 %rd_t, %rd_t, %rd_vb; selp.u64 %rd_ga0, %rd_t, %rd_X, %p_v0;")
        e("    add.u32 %r_mg1, %r_mg0, 32; setp.lt.u32 %p_v1, %r_mg1, %r_M;")
        e("    mul.wide.u32 %rd_t, %r_mg1, %r_rb; add.u64 %rd_t, %rd_X, %rd_t; add.u64 %rd_t, %rd_t, %rd_vb; selp.u64 %rd_ga1, %rd_t, %rd_X, %p_v1;")

        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        e("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 7; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")

        for mi in range(4):
            for ni in (0, 1):
                for j in range(4):
                    e(f"    mov.f32 %f_acc_{mi}_{ni}_{j}, 0f00000000;")

        e("    mov.b32 %r_zero, 0;")
        if acc_f16:
            e("    mov.b32 %r_c48, 0x00000048; mov.b32 %r_cm9, 0xC880C880;")
        else:
            e("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")

        l_kd = self.lbl("kdone")
        e(f"    setp.eq.u32 %p_kz, %r_KT, 0; @%p_kz bra {l_kd};")

        def emit_w8_x(stage_off: int):
            e("    selp.u32 %r_sz0, 16, 0, %p_v0; selp.u32 %r_sz1, 16, 0, %p_v1;")
            emit_cp_async_16(self, f"%r_cps0+{stage_off}" if stage_off else "%r_cps0", "%rd_ga0", "%r_sz0")
            emit_cp_async_16(self, f"%r_cps0+{stage_off+4096}", "%rd_ga1", "%r_sz1")
            e("    cp.async.commit_group; add.u64 %rd_ga0, %rd_ga0, 128; add.u64 %rd_ga1, %rd_ga1, 128;")

        def emit_load_w_h0():
            e("    @%p_n0 ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0];")
            e("    @%p_n1 ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1];")

        def emit_load_w_h1_and_s():
            e("    @%p_n0 ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0+16];")
            e("    @%p_n1 ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1+16];")
            e("    @%p_n0 ld.global.ca.u32 %r_sc0, [%rd_sp0];")
            e("    @%p_n1 ld.global.ca.u32 %r_sc1, [%rd_sp1];")
            e("    add.u64 %rd_sp0, %rd_sp0, 16; add.u64 %rd_sp1, %rd_sp1, 16;")

        def emit_prefetch_next_w_h0():
            l_nwpf = self.lbl("nwpf")
            e(f"    @!%p_more bra {l_nwpf};")
            e("    add.u64 %rd_wp0, %rd_wp0, 1024; add.u64 %rd_wp1, %rd_wp1, 1024;")
            emit_load_w_h0()
            e(f"{l_nwpf}:")

        def emit_half_mma(half: int):
            sm_off = half * 8192
            for ks in range(4):
                for ni in (0, 1):
                    if acc_f16:
                        e(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{ks}, %r_c48, 0x4140; add.f16x2 %r_b{ni}0, %r_b{ni}0, %r_cm9;")
                        e(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{ks}, %r_c48, 0x4342; add.f16x2 %r_b{ni}1, %r_b{ni}1, %r_cm9;")
                    else:
                        e(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{ks}, %r_c6400, 0x5150; sub.f16x2 %r_b{ni}0, %r_b{ni}0, %r_c6480;")
                        e(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{ks}, %r_c6400, 0x5352; sub.f16x2 %r_b{ni}1, %r_b{ni}1, %r_c6480;")
                if acc_f16 and ks == 3:
                    # All 8 %r_w registers are now dead; reuse them immediately for the next half.
                    if half == 0:
                        emit_load_w_h1_and_s()
                    else:
                        emit_prefetch_next_w_h0()
                e(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_sbase, %r_lk;")
                for mi in range(4):
                    off = sm_off + mi * 2048
                    emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk+{off}" if off else "%r_lk")
                    for ni in (0, 1):
                        if acc_f16:
                            d = [f"%r_h_{mi}_{ni}_0", f"%r_h_{mi}_{ni}_1"]
                            c = ["%r_zero", "%r_zero"] if (half == 0 and ks == 0) else d
                            emit_mma(self, "m16n8k16.row.col.f16.f16.f16.f16", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], c)
                        else:
                            d = [f"%f_c_{mi}_{ni}_{j}" for j in range(4)]
                            if half == 0 and ks == 0:
                                for r in d:
                                    e(f"    mov.f32 {r}, 0f00000000;")
                            emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], d)

        # Prologue: stage X_0 Half 0, zero W/S once for tail N-tiles, and prefetch W_0 Half 0.
        emit_w8_x(0)
        e("    mov.u32 %r_w0_0, 0; mov.u32 %r_w0_1, 0; mov.u32 %r_w0_2, 0; mov.u32 %r_w0_3, 0;")
        e("    mov.u32 %r_w1_0, 0; mov.u32 %r_w1_1, 0; mov.u32 %r_w1_2, 0; mov.u32 %r_w1_3, 0;")
        e("    mov.u32 %r_sc0, 0; mov.u32 %r_sc1, 0;")
        emit_load_w_h0()
        e("    mov.u32 %r_rem, %r_KT;")

        l_kl = self.lbl("kloop")
        l_npf = self.lbl("npf")
        e(f"{l_kl}:")
        # --- Half 0: stage 0 (offset 0) ---
        e("    cp.async.wait_group 0; bar.sync 0;")
        emit_w8_x(8192)
        emit_half_mma(0)
        if not acc_f16:
            emit_load_w_h1_and_s()

        # --- Half 1: stage 1 (offset 8192) ---
        e("    cp.async.wait_group 0; bar.sync 0;")
        e("    sub.u32 %r_rem, %r_rem, 1; setp.ne.u32 %p_more, %r_rem, 0;")
        e(f"    @!%p_more bra {l_npf};")
        emit_w8_x(0)
        e(f"{l_npf}:")
        emit_half_mma(1)

        # Scale & promote K=128 tile to FP32 master accumulators.
        for ni in (0, 1):
            e(f"    shl.b32 %r_st0, %r_sc{ni}, 16; mov.b32 %f_s{ni}0, %r_st0;")
            e(f"    and.b32 %r_st1, %r_sc{ni}, 0xFFFF0000; mov.b32 %f_s{ni}1, %r_st1;")
            if acc_f16:
                e(f"    mul.f32 %f_s{ni}0, %f_s{ni}0, 0f43000000; mul.f32 %f_s{ni}1, %f_s{ni}1, 0f43000000;")
        for mi in range(4):
            for ni in (0, 1):
                if acc_f16:
                    e(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_0; cvt.f32.f16 %f_p0, %h_0; cvt.f32.f16 %f_p1, %h_1;")
                    e(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_1; cvt.f32.f16 %f_p2, %h_0; cvt.f32.f16 %f_p3, %h_1;")
                    e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_p0, %f_s{ni}0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_p1, %f_s{ni}1, %f_acc_{mi}_{ni}_1;")
                    e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_p2, %f_s{ni}0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_p3, %f_s{ni}1, %f_acc_{mi}_{ni}_3;")
                else:
                    e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_c_{mi}_{ni}_0, %f_s{ni}0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_c_{mi}_{ni}_1, %f_s{ni}1, %f_acc_{mi}_{ni}_1;")
                    e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_c_{mi}_{ni}_2, %f_s{ni}0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_c_{mi}_{ni}_3, %f_s{ni}1, %f_acc_{mi}_{ni}_3;")

        if not acc_f16:
            emit_prefetch_next_w_h0()
        e(f"    @%p_more bra {l_kl};")
        e(f"{l_kd}:")

    def emit_pf_gemm_w8_fast(self, acc_f16: bool):
        name = "pf_gemm_w8_f16" if acc_f16 else "pf_gemm_w8_f32"
        self.begin_kernel(
            [
                f".visible .entry {name}(",
                "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_X, .param .u64 p_Out,",
                "    .param .u64 p_Shift, .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_Npad8",
                ")",
                ".reqntid 256, 1, 1",
                ".maxnreg 128",
                "{",
            ],
            smem_bytes=16384,
        )
        e = self.emit
        e("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_X, [p_X];")
        e("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_N, [p_N]; ld.param.u32 %r_K, [p_K]; ld.param.u32 %r_Np, [p_Npad8];")
        e("    setp.eq.u32 %p_npz, %r_Np, 0; add.u32 %r_t0, %r_N, 7; selp.u32 %r_Np, %r_t0, %r_Np, %p_npz; shr.u32 %r_NT, %r_Np, 3;")
        self.emit_cta_swizzle_gm4()
        l_w8ex = self.lbl("w8ex")
        self._emit_w8_kloop_and_setup_fast(acc_f16, l_w8ex)

        # Defer epilogue params & lane indices until after kloop to keep pressure below 128 regs.
        e("    ld.param.u64 %rd_O, [p_Out]; ld.param.u64 %rd_Sh, [p_Shift];")
        e("    ld.param.u32 %r_eM, [p_M]; ld.param.u32 %r_eN, [p_N];")
        e("    mov.u32 %r_etid, %tid.x; and.b32 %r_elane, %r_etid, 31;")
        e("    shr.u32 %r_egid, %r_elane, 2; and.b32 %r_et4, %r_elane, 3; shl.b32 %r_t2, %r_et4, 1;")
        e("    add.u32 %r_ent1, %r_nt0, 1;")
        for mi in range(4):
            for ri, r_off in ((0, 0), (1, 8)):
                l_rs = self.lbl("rs")
                e(f"    add.u32 %r_row, %r_m0, %r_egid; add.u32 %r_row, %r_row, {mi*16 + r_off};")
                e(f"    setp.ge.u32 %p_ro, %r_row, %r_eM; @%p_ro bra {l_rs};")
                self.emit_load_row_shift("%rd_Sh", "%r_row", "%f_rsh")
                e("    mul.wide.u32 %rd_rb, %r_row, %r_eN; shl.b64 %rd_rb, %rd_rb, 2; add.u64 %rd_rb, %rd_O, %rd_rb;")
                for ni, nt_reg in ((0, "%r_nt0"), (1, "%r_ent1")):
                    f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                    l_cs = self.lbl("cs")
                    l_c1 = self.lbl("c1")
                    e(f"    shl.b32 %r_col, {nt_reg}, 3; add.u32 %r_col, %r_col, %r_t2;")
                    e(f"    setp.ge.u32 %p_co, %r_col, %r_eN; @%p_co bra {l_cs};")
                    e(f"    mul.rn.f32 %f_v0, {f0}, %f_rsh; mul.rn.f32 %f_v1, {f1}, %f_rsh;")
                    e("    mul.wide.u32 %rd_co, %r_col, 4; add.u64 %rd_op, %rd_rb, %rd_co;")
                    e(f"    add.u32 %r_col1, %r_col, 1; setp.ge.u32 %p_c1, %r_col1, %r_eN; @%p_c1 bra {l_c1};")
                    e(f"    st.global.v2.f32 [%rd_op], {{%f_v0, %f_v1}}; bra {l_cs};")
                    e(f"{l_c1}: st.global.f32 [%rd_op], %f_v0;")
                    e(f"{l_cs}:")
                e(f"{l_rs}:")
        e(f"{l_w8ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 3. pf_hc_up_mix_{f16,f32}: W [8192, 256], Mixed[m, d] = 0.25 * sum_s sig(up_s) * Xn_s
    #    Accepts any grid.x (e.g. 16, PF_HC_UP_GRID_X=32, or 64) via %nctaid.x.
    #    smem[45312]: Bot[64,256] f16 (0..32767) + red[3,2,2,32,8] f32 (32768..45055)
    #                 + rsh[64] f32 (45056..45311).
    # =========================================================================
    def emit_pf_hc_up_mix_fast(self, acc_f16: bool):
        name = "pf_hc_up_mix_f16" if acc_f16 else "pf_hc_up_mix_f32"
        self.begin_kernel(
            [
                f".visible .entry {name}(",
                "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_Bot,",
                "    .param .u64 p_Xn, .param .u64 p_Mixed, .param .u32 p_M,",
                "    .param .u64 p_Shift",
                ")",
                ".reqntid 256, 1, 1",
                ".maxnreg 128",
                "{",
            ],
            smem_bytes=PF_HC_UP_SMEM,
        )
        e = self.emit
        e("    ld.param.u32 %r_M, [p_M];")
        e("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_gx, %nctaid.x; mov.u32 %r_by, %ctaid.y;")
        e("    shl.b32 %r_m0, %r_by, 6;")
        l_ex = self.lbl("ex")
        e("    setp.ge.u32 %p_moob, %r_m0, %r_M; setp.ge.u32 %p_bxd, %r_bx, 64;")
        e(f"    or.pred %p_ex, %p_moob, %p_bxd; @%p_ex bra {l_ex};")

        e("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        e("    ld.param.u64 %rd_Bot, [p_Bot]; ld.param.u64 %rd_Sh, [p_Shift];")
        e("    mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, smem;")

        # Stage full Bot[m0..m0+63, 0..255] (32,768 B) ONCE into smem[0..32767].
        e("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15;")
        e("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        e("    shl.b32 %r_co, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co, %r_co, %r_cs; add.u32 %r_cps, %r_sbase, %r_co;")
        e("    shl.b32 %r_vb, %r_cv, 4; cvt.u64.u32 %rd_vb, %r_vb;")
        for it in range(4):
            e(f"    add.u32 %r_mg, %r_m0, %r_cr; add.u32 %r_mg, %r_mg, {it*16}; setp.lt.u32 %p_v, %r_mg, %r_M; selp.u32 %r_sz, 16, 0, %p_v;")
            e("    mul.wide.u32 %rd_t, %r_mg, 512; add.u64 %rd_t, %rd_Bot, %rd_t; add.u64 %rd_t, %rd_t, %rd_vb; selp.u64 %rd_g, %rd_t, %rd_Bot, %p_v;")
            emit_cp_async_16(self, f"%r_cps+{it*4096}" if it else "%r_cps", "%rd_g", "%r_sz")
            emit_cp_async_16(self, f"%r_cps+{16384 + it*4096}", "%rd_g+256", "%r_sz")
        e("    cp.async.commit_group;")

        # Overlap row-shift preload (64 floats) and initial W/S pointer setup with Bot copy.
        l_rss = self.lbl("rss")
        l_rsd = self.lbl("rsd")
        e(f"    setp.lt.u32 %p_rs, %r_tid, 64; @!%p_rs bra {l_rsd};")
        e("    add.u32 %r_rmg, %r_m0, %r_tid; mov.f32 %f_rsh, 0f3F800000;")
        e(f"    setp.ge.u32 %p_ro, %r_rmg, %r_M; @%p_ro bra {l_rss};")
        self.emit_load_row_shift("%rd_Sh", "%r_rmg", "%f_rsh")
        e(f"{l_rss}: shl.b32 %r_rso, %r_tid, 2; add.u32 %r_rso, %r_sbase, %r_rso; st.shared.f32 [%r_rso+{_HC_RSH_OFF}], %f_rsh;")
        e(f"{l_rsd}:")

        # Warp mapping: s = wid >> 1 (0..3), sub = wid & 1 (0..1), nt0 = s*256 + bx*4 + sub*2.
        e("    shr.u32 %r_s, %r_wid, 1; and.b32 %r_sub, %r_wid, 1;")
        e("    setp.eq.u32 %p_s0, %r_s, 0;")
        e("    mul.wide.u32 %rd_lw, %r_lane, 32; shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")
        e("    shl.b32 %r_nt0, %r_s, 8; mad.lo.u32 %r_nt0, %r_bx, 4, %r_nt0; mad.lo.u32 %r_nt0, %r_sub, 2, %r_nt0; add.u32 %r_nt1, %r_nt0, 1;")
        for ni in (0, 1):
            e(f"    mul.wide.u32 %rd_nw, %r_nt{ni}, 2048; add.u64 %rd_wp{ni}, %rd_W, %rd_nw; add.u64 %rd_wp{ni}, %rd_wp{ni}, %rd_lw;")
            e(f"    mul.wide.u32 %rd_ns, %r_nt{ni}, 32; add.u64 %rd_sp{ni}, %rd_S, %rd_ns; add.u64 %rd_sp{ni}, %rd_sp{ni}, %rd_sco;")

        if acc_f16:
            # Prefetch W(kt=0, half=0) and S(kt=0) while Bot cp.async is in flight.
            e("    ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0];")
            e("    ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1];")
            e("    ld.global.ca.u32 %r_sc0, [%rd_sp0]; ld.global.ca.u32 %r_sc1, [%rd_sp1];")

        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        e("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")
        e("    mov.b32 %r_zero, 0; setp.ne.u32 %p_nf, %r_zero, 0;")
        if acc_f16:
            e("    mov.b32 %r_c48, 0x00000048; mov.b32 %r_cm9, 0xC880C880;")
        else:
            e("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")

        e("    cp.async.wait_group 0; bar.sync 0;")

        l_bxl = self.lbl("bxl")
        e(f"{l_bxl}:")
        for mi in range(4):
            for ni in (0, 1):
                for j in range(4):
                    e(f"    mov.f32 %f_acc_{mi}_{ni}_{j}, 0f00000000;")

        e("    add.u32 %r_bxn, %r_bx, %r_gx; setp.lt.u32 %p_bn, %r_bxn, 64;")

        for kt_val in (0, 1):
            t_off = kt_val * 16384
            if not acc_f16:
                soff = kt_val * 16
                e(
                    f"    ld.global.ca.u32 %r_sc0, [%rd_sp0{f'+{soff}' if soff else ''}]; "
                    f"ld.global.ca.u32 %r_sc1, [%rd_sp1{f'+{soff}' if soff else ''}];"
                )
            for half in (0, 1):
                if not acc_f16:
                    woff = kt_val * 1024 + half * 16
                    wsuf = f"+{woff}" if woff else ""
                    e(f"    ld.global.ca.v4.u32 {{%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}}, [%rd_wp0{wsuf}];")
                    e(f"    ld.global.ca.v4.u32 {{%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}}, [%rd_wp1{wsuf}];")
                for sub_k in range(4):
                    ks = half * 4 + sub_k
                    for ni in (0, 1):
                        if acc_f16:
                            e(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{sub_k}, %r_c48, 0x4140; add.f16x2 %r_b{ni}0, %r_b{ni}0, %r_cm9;")
                            e(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{sub_k}, %r_c48, 0x4342; add.f16x2 %r_b{ni}1, %r_b{ni}1, %r_cm9;")
                        else:
                            e(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{sub_k}, %r_c6400, 0x5150; sub.f16x2 %r_b{ni}0, %r_b{ni}0, %r_c6480;")
                            e(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{sub_k}, %r_c6400, 0x5352; sub.f16x2 %r_b{ni}1, %r_b{ni}1, %r_c6480;")
                    if acc_f16 and sub_k == 3:
                        # Reuse %r_w in-place for the next (kt_val, half) or next bx iteration.
                        if (kt_val, half) == (0, 0):
                            e("    ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0+16];")
                            e("    ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1+16];")
                        elif (kt_val, half) == (0, 1):
                            e("    ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0+1024];")
                            e("    ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1+1024];")
                        elif (kt_val, half) == (1, 0):
                            e("    ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0+1040];")
                            e("    ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1+1040];")
                        else:
                            l_nwp = self.lbl("nwp")
                            e(f"    @!%p_bn bra {l_nwp};")
                            e("    mul.wide.u32 %rd_gxo, %r_gx, 8192;")
                            e("    add.u64 %rd_wp0, %rd_wp0, %rd_gxo; add.u64 %rd_wp1, %rd_wp1, %rd_gxo;")
                            e("    ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0];")
                            e("    ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1];")
                            e(f"{l_nwp}:")
                    e(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_sbase, %r_lk;")
                    for mi in range(4):
                        off = t_off + mi * 4096
                        emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk+{off}" if off else "%r_lk")
                        for ni in (0, 1):
                            if acc_f16:
                                d = [f"%r_h_{mi}_{ni}_0", f"%r_h_{mi}_{ni}_1"]
                                c = ["%r_zero", "%r_zero"] if ks == 0 else d
                                emit_mma(self, "m16n8k16.row.col.f16.f16.f16.f16", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], c)
                            else:
                                d = [f"%f_c_{mi}_{ni}_{j}" for j in range(4)]
                                if ks == 0:
                                    for r in d:
                                        e(f"    mov.f32 {r}, 0f00000000;")
                                emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], d)

            for ni in (0, 1):
                e(f"    shl.b32 %r_st0, %r_sc{ni}, 16; mov.b32 %f_s{ni}0, %r_st0;")
                e(f"    and.b32 %r_st1, %r_sc{ni}, 0xFFFF0000; mov.b32 %f_s{ni}1, %r_st1;")
                if acc_f16:
                    e(f"    mul.f32 %f_s{ni}0, %f_s{ni}0, 0f43000000; mul.f32 %f_s{ni}1, %f_s{ni}1, 0f43000000;")
            if acc_f16:
                if kt_val == 0:
                    e("    ld.global.ca.u32 %r_sc0, [%rd_sp0+16]; ld.global.ca.u32 %r_sc1, [%rd_sp1+16];")
                else:
                    l_nsp = self.lbl("nsp")
                    e(f"    @!%p_bn bra {l_nsp};")
                    e("    mul.wide.u32 %rd_gso, %r_gx, 128;")
                    e("    add.u64 %rd_sp0, %rd_sp0, %rd_gso; add.u64 %rd_sp1, %rd_sp1, %rd_gso;")
                    e("    ld.global.ca.u32 %r_sc0, [%rd_sp0]; ld.global.ca.u32 %r_sc1, [%rd_sp1];")
                    e(f"{l_nsp}:")

            for mi in range(4):
                for ni in (0, 1):
                    if acc_f16:
                        e(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_0; cvt.f32.f16 %f_p0, %h_0; cvt.f32.f16 %f_p1, %h_1;")
                        e(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_1; cvt.f32.f16 %f_p2, %h_0; cvt.f32.f16 %f_p3, %h_1;")
                        e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_p0, %f_s{ni}0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_p1, %f_s{ni}1, %f_acc_{mi}_{ni}_1;")
                        e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_p2, %f_s{ni}0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_p3, %f_s{ni}1, %f_acc_{mi}_{ni}_3;")
                    else:
                        e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_c_{mi}_{ni}_0, %f_s{ni}0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_c_{mi}_{ni}_1, %f_s{ni}1, %f_acc_{mi}_{ni}_1;")
                        e(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_c_{mi}_{ni}_2, %f_s{ni}0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_c_{mi}_{ni}_3, %f_s{ni}1, %f_acc_{mi}_{ni}_3;")

        if not acc_f16:
            e("    mul.wide.u32 %rd_gxo, %r_gx, 8192; mul.wide.u32 %rd_gso, %r_gx, 128;")
            e("    add.u64 %rd_wp0, %rd_wp0, %rd_gxo; add.u64 %rd_wp1, %rd_wp1, %rd_gxo;")
            e("    add.u64 %rd_sp0, %rd_sp0, %rd_gso; add.u64 %rd_sp1, %rd_sp1, %rd_gso;")

        # Epilogue step 1: batch all 16 streaming Xn loads before running 32 fast_sigmoids.
        e("    ld.param.u64 %rd_Xn, [p_Xn]; ld.param.u32 %r_eM, [p_M];")
        e("    add.u32 %r_emg0, %r_m0, %r_gid;")
        e("    shl.b32 %r_dg0, %r_bx, 5; shl.b32 %r_subc, %r_sub, 4; add.u32 %r_dg0, %r_dg0, %r_subc;")
        e("    mad.lo.u32 %r_dg0, %r_tid4, 2, %r_dg0; mul.wide.u32 %rd_do0, %r_dg0, 2;")
        e("    mul.wide.u32 %rd_xm0, %r_emg0, 16384; mul.wide.u32 %rd_xs, %r_s, 4096;")
        e("    add.u64 %rd_xb0, %rd_Xn, %rd_xm0; add.u64 %rd_xb0, %rd_xb0, %rd_xs; add.u64 %rd_xb0, %rd_xb0, %rd_do0;")
        for mi in range(4):
            for ri in (0, 1):
                row_off = mi * 16 + ri * 8
                boff = row_off * 16384
                e(f"    mov.u32 %r_xn_{mi}_{ri}_0, 0; mov.u32 %r_xn_{mi}_{ri}_1, 0;")
                e(f"    add.u32 %r_emg, %r_emg0, {row_off}; setp.lt.u32 %p_ok, %r_emg, %r_eM;")
                e(f"    @%p_ok ld.global.cs.u32 %r_xn_{mi}_{ri}_0, [%rd_xb0{f'+{boff}' if boff else ''}];")
                e(f"    @%p_ok ld.global.cs.u32 %r_xn_{mi}_{ri}_1, [%rd_xb0+{boff+16}];")

        # Epilogue step 2: compute sigmoid(up * rsh) while Xn DRAM reads are in flight.
        e("    shl.b32 %r_rso, %r_gid, 2; add.u32 %r_rso, %r_sbase, %r_rso;")
        for mi in range(4):
            for ri in (0, 1):
                row_off = mi * 16 + ri * 8
                e(f"    ld.shared.f32 %f_rsh, [%r_rso+{_HC_RSH_OFF + row_off*4}];")
                for ni in (0, 1):
                    for j in (0, 1):
                        fa = f"%f_acc_{mi}_{ni}_{ri*2+j}"
                        e(f"    mul.rn.f32 {fa}, {fa}, %f_rsh;")
                        self.emit_fast_sigmoid(fa, fa)

        # Epilogue step 3: multiply by unpacked Xn.
        for mi in range(4):
            for ri in (0, 1):
                for ni in (0, 1):
                    f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                    e(f"    mov.b32 {{%h_0, %h_1}}, %r_xn_{mi}_{ri}_{ni}; cvt.f32.f16 %f_x0, %h_0; cvt.f32.f16 %f_x1, %h_1;")
                    e(f"    mul.f32 {f0}, {f0}, %f_x0; mul.f32 {f1}, {f1}, %f_x1;")

        # Epilogue step 4: bank-conflict-free reduction over streams 0..3 in red[3,2_sub,2_ni,32_row,8_f32].
        # Two M-tiles per pass (mg = 0, 2); only streams 1..3 spill to SMEM, stream 0 sums in exact order
        # (((s0 + s1) + s2) + s3) * 0.25 and emits coalesced st.global.u32 stores.
        e("    ld.param.u64 %rd_Mix, [p_Mixed];")
        e("    mul.wide.u32 %rd_mm0, %r_emg0, 4096; add.u64 %rd_mb0, %rd_Mix, %rd_mm0; add.u64 %rd_mb0, %rd_mb0, %rd_do0;")
        e(f"    shl.b32 %r_ro0, %r_sub, 11; mad.lo.u32 %r_ro0, %r_lane, 8, %r_ro0; add.u32 %r_red0, %r_sbase, %r_ro0;")
        e("    sub.u32 %r_sm1, %r_s, 1; shl.b32 %r_sm1, %r_sm1, 12; add.u32 %r_redw, %r_red0, %r_sm1;")

        l_skb = self.lbl("skb")
        e(f"    @!%p_nf bra {l_skb};")
        e("    bar.sync 0;")
        e(f"{l_skb}:")

        for mg in (0, 2):
            l_ws = self.lbl(f"ws{mg}")
            l_rs = self.lbl(f"rs{mg}")
            e(f"    @%p_s0 bra {l_ws};")
            for dm, mi in enumerate((mg, mg + 1)):
                for ri in (0, 1):
                    for ni in (0, 1):
                        soff = _HC_RED_OFF + dm * 512 + ri * 256 + ni * 1024
                        f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                        f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                        e(f"    st.shared.v2.f32 [%r_redw+{soff}], {{{f0}, {f1}}};")
            e(f"{l_ws}: bar.sync 0;")
            e(f"    @!%p_s0 bra {l_rs};")
            for dm, mi in enumerate((mg, mg + 1)):
                for ri in (0, 1):
                    row_off = mi * 16 + ri * 8
                    moff = row_off * 4096
                    l_st = self.lbl("mst")
                    e(f"    add.u32 %r_emg, %r_emg0, {row_off}; setp.ge.u32 %p_o, %r_emg, %r_eM; @%p_o bra {l_st};")
                    for ni in (0, 1):
                        soff = _HC_RED_OFF + dm * 512 + ri * 256 + ni * 1024
                        f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                        f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                        for s_off in (0, 4096, 8192):
                            e(f"    ld.shared.v2.f32 {{%f_q0, %f_q1}}, [%r_red0+{soff + s_off}];")
                            e(f"    add.rn.f32 {f0}, {f0}, %f_q0; add.rn.f32 {f1}, {f1}, %f_q1;")
                        e(f"    mul.f32 %f_q0, {f0}, 0f3E800000; mul.f32 %f_q1, {f1}, 0f3E800000;")
                        e("    cvt.rn.f16x2.f32 %r_o01, %f_q1, %f_q0;")
                        msuf = f"+{moff + ni*16}" if (moff + ni * 16) else ""
                        e(f"    st.global.u32 [%rd_mb0{msuf}], %r_o01;")
                    e(f"{l_st}:")
            e(f"{l_rs}:")
            if mg == 0:
                e("    bar.sync 0;")

        e(f"    mov.u32 %r_bx, %r_bxn; setp.eq.u32 %p_nf, %r_zero, 0; @%p_bn bra {l_bxl};")
        e(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 4. Shared NVFP4 2-branch K=128 core + dynamic-BM MoE W13 / W2 (BF16 slots)
    # =========================================================================
    def _emit_nvfp4_2branch_kt128_fast(self, n_m: int, acc_f16: bool, w_off_b1: int, s_off_b1: int, prefetch_ws: bool = True):
        """Run one K=128 tile across 2 N8 branches using preloaded %r_w* and %r_s* (or load at entry if prefetch_ws=False)."""
        e = self.emit
        if not prefetch_ws:
            _emit_nvfp4_load_ws(self, w_off_b1, s_off_b1)
        for p in range(4):
            psel = "0x5140" if (p % 2 == 0) else "0x7362"
            ab = "a" if p < 2 else "b"
            emit_e2m1_lut_pair_hi(self, f"%r_w0_{p}", "%r_hiL0", "%r_hiH0")
            emit_e2m1_lut_pair_hi(self, f"%r_w1_{p}", "%r_hiL1", "%r_hiH1")
            e(f"    prmt.b32 %r_sp0, %r_s0{ab}_0, %r_s0{ab}_1, {psel}; and.b32 %r_sp0, %r_sp0, 0x7F7F7F7F;")
            e(f"    prmt.b32 %r_sp1, %r_s1{ab}_0, %r_s1{ab}_1, {psel}; and.b32 %r_sp1, %r_sp1, 0x7F7F7F7F;")
            if prefetch_ws and p == 3:
                l_nwpf = self.lbl("nwpf")
                e(f"    @!%p_more bra {l_nwpf};")
                e("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64;")
                _emit_nvfp4_load_ws(self, w_off_b1, s_off_b1)
                e(f"{l_nwpf}:")
            for sub in (0, 1):
                ks = 2 * p + sub
                ssel = "0x4140" if sub == 0 else "0x4342"
                e(f"    prmt.b32 %r_sc0, %r_sp0, %r_zero, {ssel}; shl.b32 %r_sc0, %r_sc0, 7;")
                e(f"    prmt.b32 %r_sc1, %r_sp1, %r_zero, {ssel}; shl.b32 %r_sc1, %r_sc1, 7;")
                if not acc_f16:
                    e("    mov.b32 {%h_0, %h_1}, %r_sc0; cvt.f32.f16 %f_sc00, %h_0; cvt.f32.f16 %f_sc01, %h_1;")
                    e("    mov.b32 {%h_0, %h_1}, %r_sc1; cvt.f32.f16 %f_sc10, %h_0; cvt.f32.f16 %f_sc11, %h_1;")
                emit_e2m1_unpack_slice(self, "%r_hiL0", "%r_hiH0", sub, "%r_b00", "%r_b01")
                emit_e2m1_unpack_slice(self, "%r_hiL1", "%r_hiH1", sub, "%r_b10", "%r_b11")
                e(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_srp, %r_lk;")
                is_first_64 = (p in (0, 2)) and (sub == 0)
                for mi in range(n_m):
                    emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk+{mi*4096}" if mi else "%r_lk")
                    for br in (0, 1):
                        if acc_f16:
                            emit_mma(self, "m16n8k16.row.col.f16.f16.f16.f16", ["%r_d0", "%r_d1"], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{br}0", f"%r_b{br}1"], ["%r_zero", "%r_zero"])
                            h0, h1 = f"%r_h_{mi}_{br}_0", f"%r_h_{mi}_{br}_1"
                            if is_first_64:
                                e(f"    mul.f16x2 {h0}, %r_d0, %r_sc{br}; mul.f16x2 {h1}, %r_d1, %r_sc{br};")
                            else:
                                e(f"    fma.rn.f16x2 {h0}, %r_d0, %r_sc{br}, {h0}; fma.rn.f16x2 {h1}, %r_d1, %r_sc{br}, {h1};")
                        else:
                            e("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
                            emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", ["%f_c0", "%f_c1", "%f_c2", "%f_c3"], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{br}0", f"%r_b{br}1"], ["%f_c0", "%f_c1", "%f_c2", "%f_c3"])
                            e(f"    fma.rn.f32 %f_acc_{mi}_{br}_0, %f_c0, %f_sc{br}0, %f_acc_{mi}_{br}_0; fma.rn.f32 %f_acc_{mi}_{br}_1, %f_c1, %f_sc{br}1, %f_acc_{mi}_{br}_1;")
                            e(f"    fma.rn.f32 %f_acc_{mi}_{br}_2, %f_c2, %f_sc{br}0, %f_acc_{mi}_{br}_2; fma.rn.f32 %f_acc_{mi}_{br}_3, %f_c3, %f_sc{br}1, %f_acc_{mi}_{br}_3;")
            if acc_f16 and (p in (1, 3)):
                for mi in range(n_m):
                    for br in (0, 1):
                        e(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{br}_0; cvt.f32.f16 %f_p0, %h_0; cvt.f32.f16 %f_p1, %h_1;")
                        e(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{br}_1; cvt.f32.f16 %f_p2, %h_0; cvt.f32.f16 %f_p3, %h_1;")
                        e(f"    add.rn.f32 %f_acc_{mi}_{br}_0, %f_acc_{mi}_{br}_0, %f_p0; add.rn.f32 %f_acc_{mi}_{br}_1, %f_acc_{mi}_{br}_1, %f_p1;")
                        e(f"    add.rn.f32 %f_acc_{mi}_{br}_2, %f_acc_{mi}_{br}_2, %f_p2; add.rn.f32 %f_acc_{mi}_{br}_3, %f_acc_{mi}_{br}_3, %f_p3;")

        if not prefetch_ws:
            e("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64;")

    def _emit_moe_x_stage_fast(self, n_m: int):
        for i in range(n_m):
            self.emit(f"    mad.wide.u32 %rd_ga, %r_vec{i}, 16, %rd_X; selp.u32 %r_sz, 16, 0, %p_v{i};")
            emit_cp_async_16(self, f"%r_dst+{i*4096}" if i else "%r_dst", "%rd_ga", "%r_sz")
        self.emit("    add.u64 %rd_X, %rd_X, 256;")

    # Uncapped on BM32/64; .maxnreg 64 on BM16 fits 4 CTAs/SM with 0 spills.
    def emit_pf_moe_w13_fast(self, bm: int, acc_f16: bool):
        n_m = bm // 16
        stage_bytes = bm * 256
        meta_off = stage_bytes * 2
        desc_off = meta_off + _MOE_DESC_REL_OFF
        name = f"pf_moe_w13_bm{bm}_{'f16' if acc_f16 else 'f32'}"
        self.begin_kernel(
            [
                f".visible .entry {name}(",
                "    .param .u64 p_W13, .param .u64 p_S13, .param .u64 p_T2pair,",
                "    .param .u64 p_X, .param .u64 p_Shift, .param .u64 p_SortedRoute,",
                "    .param .u64 p_Tiles, .param .u64 p_TileCount, .param .u64 p_Inter,",
                "    .param .u32 p_MaxTiles",
                ")",
                ".reqntid 256, 1, 1",
                *([".maxnreg 64"] if bm == 16 else []),
                "{",
            ],
            smem_bytes=0,
        )
        e = self.emit
        e("    ld.param.u64 %rd_W13, [p_W13]; ld.param.u64 %rd_S13, [p_S13];")
        e("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Sh, [p_Shift]; ld.param.u64 %rd_SR, [p_SortedRoute];")
        e("    ld.param.u64 %rd_Tiles, [p_Tiles]; ld.param.u64 %rd_TC, [p_TileCount]; ld.param.u32 %r_maxt, [p_MaxTiles];")
        e("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_ti, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        e(f"    setp.ge.u32 %p_o, %r_ti, %r_maxt; @%p_o bra {l_ex};")
        e(f"    ld.global.ca.u32 %r_ntiles, [%rd_TC]; setp.ge.u32 %p_o, %r_ti, %r_ntiles; @%p_o bra {l_ex};")
        e("    mul.wide.u32 %rd_o, %r_ti, 8; add.u64 %rd_p, %rd_Tiles, %rd_o; ld.global.ca.u64 %rd_desc, [%rd_p];")
        e("    mov.b64 {%r_dlo, %r_dhi}, %rd_desc; and.b32 %r_eid, %r_dlo, 0xFFFF; shr.u32 %r_ms0, %r_dlo, 16; and.b32 %r_mlen, %r_dhi, 0xFFFF;")
        e(f"    setp.eq.u32 %p_o, %r_mlen, 0; @%p_o bra {l_ex};")
        e("    mov.u32 %r_sbase, dsmem;")

        # Stash descriptor once so eid/ms0/mlen stay dead across kloop; preload tok_id and row shift.
        e(f"    setp.eq.u32 %p_t0, %r_tid, 0; @%p_t0 st.shared.u64 [%r_sbase+{desc_off}], %rd_desc;")
        l_pm = self.lbl("pm")
        e(f"    setp.ge.u32 %p_o, %r_tid, %r_mlen; @%p_o bra {l_pm};")
        e("    add.u32 %r_si, %r_ms0, %r_tid; mul.wide.u32 %rd_o, %r_si, 4; add.u64 %rd_p, %rd_SR, %rd_o; ld.global.ca.u32 %r_rt, [%rd_p];")
        e("    shr.u32 %r_tok, %r_rt, 3; shl.b32 %r_to, %r_tid, 2; add.u32 %r_mp, %r_sbase, %r_to;")
        e(f"    st.shared.u32 [%r_mp+{meta_off}], %r_tok;")
        self.emit_load_row_shift("%rd_Sh", "%r_tok", "%f_rsh")
        e(f"    st.shared.f32 [%r_mp+{meta_off+512}], %f_rsh;")
        e(f"{l_pm}:")

        # Launch W_0 + S_0 before bar.sync 0 so the DRAM fetch overlaps metadata sync and X_0 stage.
        e("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; and.b32 %r_tid4, %r_lane, 3;")
        e("    shl.b32 %r_nt, %r_nb, 3; add.u32 %r_nt, %r_nt, %r_wid;")
        e("    mul.wide.u32 %rd_ew, %r_eid, 1048576; mul.wide.u32 %rd_nw, %r_nt, 8192; mul.wide.u32 %rd_lw, %r_lane, 16;")
        e("    add.u64 %rd_wp, %rd_W13, %rd_ew; add.u64 %rd_wp, %rd_wp, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        e("    mul.wide.u32 %rd_es, %r_eid, 131072; mul.wide.u32 %rd_ns, %r_nt, 1024; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        e("    add.u64 %rd_sp, %rd_S13, %rd_es; add.u64 %rd_sp, %rd_sp, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")
        if bm != 64:
            _emit_nvfp4_load_ws(self, 524288, 65536)
        e("    bar.sync 0;")

        e("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15; and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        e("    shl.b32 %r_co0, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs;")
        for i in range(n_m):
            l_gi = self.lbl(f"gi{i}")
            e(f"    add.u32 %r_ri, %r_cr, {i*16}; setp.lt.u32 %p_v{i}, %r_ri, %r_mlen; mov.u32 %r_vec{i}, 0;")
            e(f"    @!%p_v{i} bra {l_gi};")
            e(f"    shl.b32 %r_mp, %r_ri, 2; add.u32 %r_mp, %r_sbase, %r_mp; ld.shared.u32 %r_tok, [%r_mp+{meta_off}];")
            e(f"    mad.lo.u32 %r_vec{i}, %r_tok, 256, %r_cv;")
            e(f"{l_gi}:")

        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        e("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")

        for mi in range(n_m):
            for br in (0, 1):
                for j in range(4):
                    e(f"    mov.f32 %f_acc_{mi}_{br}_{j}, 0f00000000;")
        e("    mov.b32 %r_clo, 0x3E3C3800; mov.b32 %r_chi, 0x46444240; mov.b32 %r_c80, 0x80808080; mov.b32 %r_zero, 0;")

        e("    add.u32 %r_dst, %r_sbase, %r_co0;")
        self._emit_moe_x_stage_fast(n_m)
        e("    cp.async.commit_group; mov.u32 %r_srd, 0; mov.u32 %r_rem, 16;")

        l_kl = self.lbl("kloop")
        l_npf = self.lbl("npf")
        e(f"{l_kl}: cp.async.wait_group 0; bar.sync 0;")
        e("    sub.u32 %r_rem, %r_rem, 1; setp.ne.u32 %p_more, %r_rem, 0;")
        e(f"    @!%p_more bra {l_npf};")
        e(f"    xor.b32 %r_swr, %r_srd, {stage_bytes}; add.u32 %r_dst, %r_sbase, %r_swr; add.u32 %r_dst, %r_dst, %r_co0;")
        self._emit_moe_x_stage_fast(n_m)
        e("    cp.async.commit_group;")
        e(f"{l_npf}: add.u32 %r_srp, %r_sbase, %r_srd;")
        self._emit_nvfp4_2branch_kt128_fast(n_m, acc_f16, 524288, 65536, prefetch_ws=(bm != 64))
        e(f"    xor.b32 %r_srd, %r_srd, {stage_bytes}; @%p_more bra {l_kl};")

        # Epilogue: reload descriptor, params, and lane indices; write Inter_f16[sorted_row, 0..511].
        e("    ld.param.u64 %rd_T2, [p_T2pair]; ld.param.u64 %rd_Inter, [p_Inter];")
        e(f"    ld.shared.u64 %rd_edesc, [%r_sbase+{desc_off}];")
        e("    mov.b64 {%r_edlo, %r_edhi}, %rd_edesc; and.b32 %r_eeid, %r_edlo, 0xFFFF; shr.u32 %r_ems0, %r_edlo, 16; and.b32 %r_emlen, %r_edhi, 0xFFFF;")
        e("    mov.u32 %r_etid, %tid.x; shr.u32 %r_ewid, %r_etid, 5; and.b32 %r_elane, %r_etid, 31;")
        e("    shr.u32 %r_egid, %r_elane, 2; and.b32 %r_et4, %r_elane, 3;")
        e("    mov.u32 %r_enb, %ctaid.x; shl.b32 %r_ent, %r_enb, 3; add.u32 %r_ent, %r_ent, %r_ewid;")
        e("    mul.wide.u32 %rd_eo, %r_eeid, 4; add.u64 %rd_p, %rd_T2, %rd_eo;")
        e("    ld.global.ca.f32 %f_s2g, [%rd_p]; ld.global.ca.f32 %f_s2u, [%rd_p+1024];")
        e("    mul.f32 %f_s2g, %f_s2g, 0f43800000; mul.f32 %f_s2u, %f_s2u, 0f43800000;")
        e("    shl.b32 %r_col, %r_ent, 3; shl.b32 %r_t2, %r_et4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for mi in range(n_m):
            for ri, r_off in ((0, 0), (1, 8)):
                l_sk = self.lbl("osk")
                e(f"    add.u32 %r_rl, %r_egid, {mi*16 + r_off}; setp.ge.u32 %p_o, %r_rl, %r_emlen; @%p_o bra {l_sk};")
                e(f"    shl.b32 %r_mp, %r_rl, 2; add.u32 %r_mp, %r_sbase, %r_mp; ld.shared.f32 %f_rsh, [%r_mp+{meta_off+512}];")
                e("    mul.f32 %f_eg, %f_s2g, %f_rsh; mul.f32 %f_eu, %f_s2u, %f_rsh;")
                for c_idx, hd in ((0, "%h_0"), (1, "%h_1")):
                    fg = f"%f_acc_{mi}_0_{ri*2+c_idx}"
                    fu = f"%f_acc_{mi}_1_{ri*2+c_idx}"
                    e(f"    mul.f32 %f_gv, {fg}, %f_eg; mul.f32 %f_uv, {fu}, %f_eu;")
                    self.emit_fast_silu("%f_ac", "%f_gv", "%f_st")
                    e(f"    mul.f32 %f_ac, %f_ac, %f_uv; cvt.rn.f16.f32 {hd}, %f_ac;")
                e("    mov.b32 %r_o01, {%h_0, %h_1}; add.u32 %r_sr, %r_ems0, %r_rl;")
                e("    mad.lo.u32 %r_oi, %r_sr, 512, %r_col; mul.wide.u32 %rd_oo, %r_oi, 2;")
                e("    add.u64 %rd_op, %rd_Inter, %rd_oo; st.global.u32 [%rd_op], %r_o01;")
                e(f"{l_sk}:")
        e(f"{l_ex}: ret;")
        self.end_kernel()

    # Writes BF16 Slots[route * 2048 + h] (4,096 B/route) paired with pf_moe_reduce_top8_hc_cn.
    def emit_pf_moe_w2_bf16(self, bm: int, acc_f16: bool):
        n_m = bm // 16
        stage_bytes = bm * 256
        meta_off = stage_bytes * 2
        mlen_off = meta_off + _MOE_DESC_REL_OFF
        name = f"pf_moe_w2_bm{bm}_{'f16' if acc_f16 else 'f32'}"
        self.begin_kernel(
            [
                f".visible .entry {name}(",
                "    .param .u64 p_W2, .param .u64 p_S2, .param .u64 p_T2,",
                "    .param .u64 p_Inter, .param .u64 p_Shift, .param .u64 p_SortedRoute,",
                "    .param .u64 p_TopkW, .param .u64 p_Tiles, .param .u64 p_TileCount,",
                "    .param .u64 p_Slots, .param .u32 p_MaxTiles",
                ")",
                ".reqntid 256, 1, 1",
                *([".maxnreg 64"] if bm == 16 else []),
                "{",
            ],
            smem_bytes=0,
        )
        e = self.emit
        e("    ld.param.u64 %rd_W2, [p_W2]; ld.param.u64 %rd_S2, [p_S2]; ld.param.u64 %rd_T2, [p_T2];")
        e("    ld.param.u64 %rd_X, [p_Inter]; ld.param.u64 %rd_Sh, [p_Shift]; ld.param.u64 %rd_SR, [p_SortedRoute];")
        e("    ld.param.u64 %rd_TW, [p_TopkW]; ld.param.u64 %rd_Tiles, [p_Tiles]; ld.param.u64 %rd_TC, [p_TileCount];")
        e("    ld.param.u32 %r_maxt, [p_MaxTiles];")
        e("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_ti, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        e(f"    setp.ge.u32 %p_o, %r_ti, %r_maxt; @%p_o bra {l_ex};")
        e(f"    ld.global.ca.u32 %r_ntiles, [%rd_TC]; setp.ge.u32 %p_o, %r_ti, %r_ntiles; @%p_o bra {l_ex};")
        e("    mul.wide.u32 %rd_o, %r_ti, 8; add.u64 %rd_p, %rd_Tiles, %rd_o; ld.global.ca.u64 %rd_desc, [%rd_p];")
        e("    mov.b64 {%r_dlo, %r_dhi}, %rd_desc; and.b32 %r_eid, %r_dlo, 0xFFFF; shr.u32 %r_ms0, %r_dlo, 16; and.b32 %r_mlen, %r_dhi, 0xFFFF;")
        e(f"    setp.eq.u32 %p_o, %r_mlen, 0; @%p_o bra {l_ex};")
        e("    mov.u32 %r_sbase, dsmem;")

        # Stash mlen for epilogue; preload route (meta+0) and tw*rsh*s2d*256 (meta+256).
        e(f"    setp.eq.u32 %p_t0, %r_tid, 0; @%p_t0 st.shared.u32 [%r_sbase+{mlen_off}], %r_mlen;")
        e("    mul.wide.u32 %rd_eo, %r_eid, 4; add.u64 %rd_p, %rd_T2, %rd_eo; ld.global.ca.f32 %f_s2d, [%rd_p];")
        e("    mul.f32 %f_s2d, %f_s2d, 0f43800000;")
        l_pm = self.lbl("pm")
        e(f"    setp.ge.u32 %p_o, %r_tid, %r_mlen; @%p_o bra {l_pm};")
        e("    add.u32 %r_sr, %r_ms0, %r_tid; mul.wide.u32 %rd_o, %r_sr, 4; add.u64 %rd_p, %rd_SR, %rd_o; ld.global.ca.u32 %r_rt, [%rd_p];")
        e("    mul.wide.u32 %rd_o, %r_rt, 4; add.u64 %rd_p, %rd_TW, %rd_o; ld.global.ca.f32 %f_tw, [%rd_p];")
        self.emit_load_row_shift("%rd_Sh", "%r_sr", "%f_rsh")
        e("    mul.f32 %f_eff, %f_tw, %f_rsh; mul.f32 %f_eff, %f_eff, %f_s2d;")
        e("    shl.b32 %r_to, %r_tid, 2; add.u32 %r_mp, %r_sbase, %r_to;")
        e(f"    st.shared.u32 [%r_mp+{meta_off}], %r_rt; st.shared.f32 [%r_mp+{meta_off+256}], %f_eff;")
        e(f"{l_pm}:")

        # Launch W_0 + S_0 before bar.sync 0 to overlap with metadata sync and X_0 stage.
        e("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; and.b32 %r_tid4, %r_lane, 3;")
        e("    shl.b32 %r_nt0, %r_nb, 4; mad.lo.u32 %r_nt0, %r_wid, 2, %r_nt0;")
        e("    mul.wide.u32 %rd_ew, %r_eid, 524288; mul.wide.u32 %rd_nw, %r_nt0, 2048; mul.wide.u32 %rd_lw, %r_lane, 16;")
        e("    add.u64 %rd_wp, %rd_W2, %rd_ew; add.u64 %rd_wp, %rd_wp, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        e("    mul.wide.u32 %rd_es, %r_eid, 65536; mul.wide.u32 %rd_ns, %r_nt0, 256; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        e("    add.u64 %rd_sp, %rd_S2, %rd_es; add.u64 %rd_sp, %rd_sp, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")
        if bm != 64:
            _emit_nvfp4_load_ws(self, 2048, 256)
        e("    bar.sync 0;")

        e("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15; and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        e("    shl.b32 %r_co0, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs;")
        for i in range(n_m):
            e(f"    add.u32 %r_ri, %r_cr, {i*16}; setp.lt.u32 %p_v{i}, %r_ri, %r_mlen;")
            e(f"    add.u32 %r_sr, %r_ms0, %r_ri; mad.lo.u32 %r_vec{i}, %r_sr, 64, %r_cv; selp.u32 %r_vec{i}, %r_vec{i}, 0, %p_v{i};")

        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        e("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")

        for mi in range(n_m):
            for br in (0, 1):
                for j in range(4):
                    e(f"    mov.f32 %f_acc_{mi}_{br}_{j}, 0f00000000;")
        e("    mov.b32 %r_clo, 0x3E3C3800; mov.b32 %r_chi, 0x46444240; mov.b32 %r_c80, 0x80808080; mov.b32 %r_zero, 0;")

        e("    add.u32 %r_dst, %r_sbase, %r_co0;")
        self._emit_moe_x_stage_fast(n_m)
        e("    cp.async.commit_group; mov.u32 %r_srd, 0; mov.u32 %r_rem, 4;")

        l_kl = self.lbl("kloop")
        l_npf = self.lbl("npf")
        e(f"{l_kl}: cp.async.wait_group 0; bar.sync 0;")
        e("    sub.u32 %r_rem, %r_rem, 1; setp.ne.u32 %p_more, %r_rem, 0;")
        e(f"    @!%p_more bra {l_npf};")
        e(f"    xor.b32 %r_swr, %r_srd, {stage_bytes}; add.u32 %r_dst, %r_sbase, %r_swr; add.u32 %r_dst, %r_dst, %r_co0;")
        self._emit_moe_x_stage_fast(n_m)
        e("    cp.async.commit_group;")
        e(f"{l_npf}: add.u32 %r_srp, %r_sbase, %r_srd;")
        self._emit_nvfp4_2branch_kt128_fast(n_m, acc_f16, 2048, 256, prefetch_ws=(bm != 64))
        e(f"    xor.b32 %r_srd, %r_srd, {stage_bytes}; @%p_more bra {l_kl};")

        # Epilogue: write BF16x2 slots (4,096 B/route, +16 B for branch 1) with evict-first .cs hint.
        e("    ld.param.u64 %rd_Slots, [p_Slots];")
        e(f"    ld.shared.u32 %r_emlen, [%r_sbase+{mlen_off}];")
        e("    mov.u32 %r_etid, %tid.x; shr.u32 %r_ewid, %r_etid, 5; and.b32 %r_elane, %r_etid, 31;")
        e("    shr.u32 %r_egid, %r_elane, 2; and.b32 %r_et4, %r_elane, 3;")
        e("    mov.u32 %r_enb, %ctaid.x; shl.b32 %r_ent0, %r_enb, 4; mad.lo.u32 %r_ent0, %r_ewid, 2, %r_ent0;")
        e("    shl.b32 %r_col0, %r_ent0, 3; shl.b32 %r_t2, %r_et4, 1; add.u32 %r_col0, %r_col0, %r_t2;")
        e("    mul.wide.u32 %rd_co, %r_col0, 2; add.u64 %rd_sb, %rd_Slots, %rd_co;")
        for mi in range(n_m):
            for ri, r_off in ((0, 0), (1, 8)):
                l_sk = self.lbl("osk")
                e(f"    add.u32 %r_rl, %r_egid, {mi*16 + r_off}; setp.ge.u32 %p_o, %r_rl, %r_emlen; @%p_o bra {l_sk};")
                e("    shl.b32 %r_mp, %r_rl, 2; add.u32 %r_mp, %r_sbase, %r_mp;")
                e(f"    ld.shared.u32 %r_rt, [%r_mp+{meta_off}]; ld.shared.f32 %f_eff, [%r_mp+{meta_off+256}];")
                e(f"    mul.wide.u32 %rd_ro, %r_rt, {PF_MOE_SLOT_STRIDE_BYTES}; add.u64 %rd_op, %rd_sb, %rd_ro;")
                for br in (0, 1):
                    f0 = f"%f_acc_{mi}_{br}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{br}_{ri*2+1}"
                    e(f"    mul.rn.f32 %f_v0, {f0}, %f_eff; mul.rn.f32 %f_v1, {f1}, %f_eff;")
                    e("    cvt.rn.bf16x2.f32 %r_bf, %f_v1, %f_v0;")
                    e(f"    st.global.cs.u32 [%rd_op{f'+{br*16}' if br else ''}], %r_bf;")
                e(f"{l_sk}:")
        e(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 5. pf_moe_reduce_top8_hc_cn: BF16 slots (32,768 B/tok, 4,096 B/slot)
    #    Strict ascending FP32 accumulation s = 0..7 + SharedOut*ShGate + HC add
    #    + optional Gemma RMSNorm. Grid = (M, 1, 1) or (M, 4, 1), Block = (256, 1, 1).
    # =========================================================================
    def emit_pf_moe_reduce_top8_hc_cn_bf16(self):
        self.begin_kernel(
            [
                ".visible .entry pf_moe_reduce_top8_hc_cn(",
                "    .param .u64 p_Slots, .param .u64 p_SharedOut, .param .u64 p_ShGate,",
                "    .param .u64 p_X4, .param .u64 p_Inj, .param .u64 p_NextNorm, .param .u64 p_NextXn,",
                "    .param .u32 p_M, .param .u32 p_HasNextNorm",
                ")",
                ".reqntid 256, 1, 1",
                "{",
            ],
            smem_bytes=32,
        )
        e = self.emit
        e("    ld.param.u32 %r_M, [p_M]; mov.u32 %r_m, %ctaid.x;")
        l_ex = self.lbl("ex")
        e(f"    setp.ge.u32 %p_oob, %r_m, %r_M; @%p_oob bra {l_ex};")
        e("    ld.param.u64 %rd_Sl, [p_Slots]; ld.param.u64 %rd_ShO, [p_SharedOut]; ld.param.u64 %rd_ShG, [p_ShGate];")
        e("    mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mov.u32 %r_sbase, smem;")

        # Issue all 16 BF16 slot loads (8 slots x 2 halves of 4 bf16 = 8 B each) up front.
        e(f"    mul.wide.u32 %rd_sm, %r_m, {PF_MOE_TOK_SLOT_STRIDE_BYTES}; mul.wide.u32 %rd_t8, %r_tid, 8;")
        e("    add.u64 %rd_sp, %rd_Sl, %rd_sm; add.u64 %rd_sp, %rd_sp, %rd_t8;")
        for s in range(8):
            o0 = s * PF_MOE_SLOT_STRIDE_BYTES
            o1 = o0 + 2048
            e(f"    ld.global.cs.v2.u32 {{%r_s{s}_0,%r_s{s}_1}}, [%rd_sp{f'+{o0}' if o0 else ''}];")
            e(f"    ld.global.cs.v2.u32 {{%r_s{s}_2,%r_s{s}_3}}, [%rd_sp+{o1}];")

        # Unpack BF16 -> FP32 (exact) and accumulate strictly in order s = 0..7.
        for w in range(4):
            e(f"    shl.b32 %r_t0, %r_s0_{w}, 16; mov.b32 %f_b{2*w}, %r_t0;")
            e(f"    and.b32 %r_t1, %r_s0_{w}, 0xFFFF0000; mov.b32 %f_b{2*w+1}, %r_t1;")
        for s in range(1, 8):
            for w in range(4):
                e(f"    shl.b32 %r_t0, %r_s{s}_{w}, 16; mov.b32 %f_t0, %r_t0; add.rn.f32 %f_b{2*w}, %f_b{2*w}, %f_t0;")
                e(f"    and.b32 %r_t1, %r_s{s}_{w}, 0xFFFF0000; mov.b32 %f_t1, %r_t1; add.rn.f32 %f_b{2*w+1}, %f_b{2*w+1}, %f_t1;")

        # SharedOut remains FP32 ([M, 2048] f32).
        e("    mul.wide.u32 %rd_t16, %r_tid, 16;")
        l_nsh = self.lbl("nsh")
        e(f"    setp.eq.u64 %p_ns, %rd_ShO, 0; @%p_ns bra {l_nsh};")
        e("    mov.f32 %f_sg, 0f3F800000; setp.ne.u64 %p_sg, %rd_ShG, 0;")
        l_nsg = self.lbl("nsg")
        e(f"    @!%p_sg bra {l_nsg}; mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_p, %rd_ShG, %rd_m4; ld.global.ca.f32 %f_sg, [%rd_p];")
        e(f"{l_nsg}:")
        e("    mul.wide.u32 %rd_bm, %r_m, 8192; add.u64 %rd_p, %rd_ShO, %rd_bm; add.u64 %rd_p, %rd_p, %rd_t16;")
        e("    ld.global.cs.v4.f32 {%f_t0,%f_t1,%f_t2,%f_t3}, [%rd_p];")
        for i in range(4):
            e(f"    fma.rn.f32 %f_b{i}, %f_t{i}, %f_sg, %f_b{i};")
        e("    ld.global.cs.v4.f32 {%f_t0,%f_t1,%f_t2,%f_t3}, [%rd_p+4096];")
        for i in range(4):
            e(f"    fma.rn.f32 %f_b{i+4}, %f_t{i}, %f_sg, %f_b{i+4};")
        e(f"{l_nsh}:")

        # Load HC/norm params after the 32-reg slot load bank dies.
        e("    ld.param.u64 %rd_X4, [p_X4]; ld.param.u64 %rd_Inj, [p_Inj];")
        e("    ld.param.u64 %rd_NW, [p_NextNorm]; ld.param.u64 %rd_NX, [p_NextXn]; ld.param.u32 %r_HN, [p_HasNextNorm];")
        e("    mov.u32 %r_by, %ctaid.y; mov.u32 %r_ny, %nctaid.y;")
        e("    setp.eq.u32 %p_g4, %r_ny, 4; selp.u32 %r_s, %r_by, 0, %p_g4; add.u32 %r_s1, %r_by, 1; selp.u32 %r_send, %r_s1, 4, %p_g4;")
        e("    setp.ne.u32 %p_hn, %r_HN, 0; setp.ne.u64 %p_nwo, %rd_NW, 0; setp.ne.u64 %p_nxo, %rd_NX, 0;")
        e("    and.pred %p_hn, %p_hn, %p_nwo; and.pred %p_hn, %p_hn, %p_nxo;")
        e("    mul.wide.u32 %rd_xm, %r_m, 32768; mul.wide.u32 %rd_om, %r_m, 16384;")

        l_sl = self.lbl("sl")
        l_nn = self.lbl("nn")
        e(f"{l_sl}: setp.ge.u32 %p_d, %r_s, %r_send; @%p_d bra {l_ex};")
        e("    mad.lo.u32 %r_ii, %r_m, 4, %r_s; mul.wide.u32 %rd_io, %r_ii, 4; add.u64 %rd_ip, %rd_Inj, %rd_io; ld.global.ca.f32 %f_ij, [%rd_ip];")
        e("    mul.wide.u32 %rd_xs, %r_s, 8192; add.u64 %rd_xp, %rd_X4, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        e("    ld.global.v4.f32 {%f_x0,%f_x1,%f_x2,%f_x3}, [%rd_xp]; ld.global.v4.f32 {%f_x4,%f_x5,%f_x6,%f_x7}, [%rd_xp+4096];")
        for i in range(8):
            e(f"    fma.rn.f32 %f_x{i}, %f_b{i}, %f_ij, %f_x{i};")
        e("    st.global.v4.f32 [%rd_xp], {%f_x0,%f_x1,%f_x2,%f_x3}; st.global.v4.f32 [%rd_xp+4096], {%f_x4,%f_x5,%f_x6,%f_x7};")
        e(f"    @!%p_hn bra {l_nn};")
        e("    mul.f32 %f_ss, %f_x0, %f_x0;")
        for i in range(1, 8):
            e(f"    fma.rn.f32 %f_ss, %f_x{i}, %f_x{i}, %f_ss;")
        self.emit_cta_sum_256("%f_ss", 0)
        e("    mul.f32 %f_ss, %f_ss, 0f3A000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.f32 %f_rr, %f_ss;")
        e("    mul.wide.u32 %rd_so2, %r_s, 4096; add.u64 %rd_wp, %rd_NW, %rd_so2; add.u64 %rd_wp, %rd_wp, %rd_t8;")
        e("    add.u64 %rd_op, %rd_NX, %rd_om; add.u64 %rd_op, %rd_op, %rd_so2; add.u64 %rd_op, %rd_op, %rd_t8;")
        for hi, boff in ((0, 0), (4, 2048)):
            e(f"    ld.global.ca.v2.u32 {{%r_w0,%r_w1}}, [%rd_wp{f'+{boff}' if boff else ''}];")
            for k in range(4):
                wr = "%r_w0" if k < 2 else "%r_w1"
                e(f"    shl.b32 %r_t, {wr}, 16;" if k % 2 == 0 else f"    and.b32 %r_t, {wr}, 0xFFFF0000;")
                e(f"    mov.b32 %f_w, %r_t; add.f32 %f_w, %f_w, 0f3F800000; mul.f32 %f_v, %f_x{hi+k}, %f_rr; mul.f32 %f_v, %f_v, %f_w; cvt.rn.f16.f32 %h_o{k%2}, %f_v;")
                if k % 2 == 1:
                    e(f"    mov.b32 %r_o{k//2}, {{%h_o0, %h_o1}};")
            e(f"    st.global.v2.u32 [%rd_op{f'+{boff}' if boff else ''}], {{%r_o0, %r_o1}};")
        e(f"{l_nn}: add.u32 %r_s, %r_s, 1; bra {l_sl};")
        e(f"{l_ex}: ret;")
        self.end_kernel()

    def emit_pf_moe_bf16_slots(self):
        """Emit the complete matched BF16-slots MoE W2 + reduce suite (7 entries)."""
        for bm in (64, 32, 16):
            self.emit_pf_moe_w2_bf16(bm, True)
            self.emit_pf_moe_w2_bf16(bm, False)
        self.emit_pf_moe_reduce_top8_hc_cn_bf16()

    # Drop-in override aliases matching PTXBuilder method names in gen_ptx_prefill_sm86.py.
    emit_pf_gemm_w4 = emit_pf_gemm_w4_fast
    emit_pf_gemm_w8 = emit_pf_gemm_w8_fast
    emit_pf_hc_up_mix = emit_pf_hc_up_mix_fast
    emit_pf_moe_w13 = emit_pf_moe_w13_fast
    emit_pf_moe_w2 = emit_pf_moe_w2_bf16
    emit_pf_moe_reduce_top8_hc_cn = emit_pf_moe_reduce_top8_hc_cn_bf16
