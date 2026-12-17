"""Fast SM86 (RTX 3090) PTX kernels for Qwen4-35B-A3B QSA sparse attention & indexer top-512.

Provides ``PrefillQsaMixin`` for composition into ``PTXBuilder`` in
``gen_ptx_prefill_sm86.py`` with zero circular imports (works when imported,
executed as ``__main__``, or loaded via ``runpy.run_path``):

  - ``emit_pf_qsa_fa2_sparse`` (``pf_qsa_fa2_sparse``):
      Exact union-bitmap HMMA.16816.F32 sparse FlashAttention-2 (Br=64 [8 tok x 8 GQA],
      Bc=32 [8 blocks of 4 tok], D=256), supporting mixed dense (nb==0) and sparse tokens
      in the same 8-token CTA, 0..3-token partial tails, arbitrary sequence lengths via
      4,096-block (16,384-token) windows, and 1-barrier bank-conflict-free 2-way D reduction.
      Uses ``PF_QSA_FA2_SPARSE_SMEM`` bytes of opt-in dynamic shared memory (``dsmem``).

  - ``emit_qsa_idx_topk512_fast`` (``qsa_idx_topk512_fast``):
      Bit-identical streaming top-512 indexer block selector (FP32 ReLU-summed 4-head
      dots, -0.0 canonicalized to +0.0, lowest block ID wins ties, ascending block-ID
      output). Replaces the 55-barrier 1024-element SMEM bitonic sort with:
        1. Interleaved 4-head FMA + butterfly-shuffle dot scoring (identical rounding).
        2. 512th-best ``tau`` threshold filtering across 256-block sub-batches into a
           512-slot candidate buffer (flushing only when full or at end of sequence).
        3. Warp-shuffle bitonic sorting (0 barriers for k<=32 and j<=16) fused with a
           single half-width descending Batcher merge (discarding the bottom 512 half).
        4. Warp-shuffle ascending block-ID sort writing directly to global memory.

Zero ``atom.global`` / ``red.global`` instructions anywhere in this module.
"""

from __future__ import annotations

import struct

# Dynamic shared memory layout for pf_qsa_fa2_sparse (<= 98,304 B; SM86 opt-in max = 101,376 B):
#   0     .. 32767 (32,768 B): sm_Q        [64, 256] f16, XOR-swizzled
#   32768 .. 49151 (16,384 B): sm_K        [32, 256] f16, XOR-swizzled
#   49152 .. 65535 (16,384 B): sm_V        [32, 256] f16, XOR-swizzled
#   65536 .. 73727 ( 8,192 B): sm_S0       [4, 8, 32] f32x2, wd=0 partial scores (lane-packed)
#   73728 .. 81919 ( 8,192 B): sm_S1       [4, 8, 32] f32x2, wd=1 partial scores (lane-packed)
#   81920 .. 86015 ( 4,096 B): bmp         [8, 128] u32 (4,096 block bits per query token)
#   86016 .. 94207 ( 8,192 B): union_blks  [4096] u16 (ascending local block IDs in window)
#   94208 .. 94223 (    16 B): warp_pop    [4] u32 (per-warp union popcounts for 128-word scan)
# Total active = 94,224 B; rounded up to a clean 1 KiB boundary = 95,232 B (93 KiB).
_SM_Q = 0
_SM_K = 32768
_SM_V = 49152
_SM_S0 = 65536
_SM_S1 = 73728
_SM_BMP = 81920
_SM_UBLKS = 86016
_SM_WPOP = 94208
PF_QSA_FA2_SPARSE_SMEM = 95232


def _f32_hex(val: float) -> str:
    return "0f" + struct.pack(">f", float(val)).hex().upper()


def _emit_cp_async_16(b, dst32: str, src64: str, valid_bytes=None, hint: str = "L2::128B"):
    suf = f".{hint}" if hint else ""
    if valid_bytes is None:
        b.emit(f"    cp.async.cg.shared.global{suf} [{dst32}], [{src64}], 16;")
    else:
        b.emit(f"    cp.async.cg.shared.global{suf} [{dst32}], [{src64}], 16, {valid_bytes};")


def _emit_ldmatrix(b, regs: list[str], addr: str, trans: bool = False):
    ts = ".trans" if trans else ""
    b.emit(f"    ldmatrix.sync.aligned.m8n8.x{len(regs)}{ts}.shared.b16 {{{', '.join(regs)}}}, [{addr}];")


def _emit_mma(b, op: str, d: list[str], a: list[str], br: list[str], c: list[str]):
    b.emit(
        f"    mma.sync.aligned.{op} "
        f"{{{', '.join(d)}}}, {{{', '.join(a)}}}, {{{', '.join(br)}}}, {{{', '.join(c)}}};"
    )


def _warp_dir_spec(k: int, half: int, descending: bool):
    """Return direction spec for bitonic stage ``k`` in a 512-element array.

    ``half`` is 0 for ``idx = wid*32 + lane`` (0..255) and 1 for
    ``idx = 256 + wid*32 + lane`` (256..511).
    Returns ``True`` (always ascending), ``False`` (always descending), or
    ``(pred_reg, invert)`` meaning ascending iff ``pred_reg != invert``.
    """
    if k == 512:
        return not descending
    if k == 256:
        return (half == 0) ^ descending
    if k == 128:
        return ("%p_w4", not descending)
    if k == 64:
        return ("%p_w2", not descending)
    if k == 32:
        return ("%p_w1", not descending)
    # k in (2, 4, 8, 16): bit k of idx equals bit k of lane
    return (f"%p_hj{k}", not descending)


def _emit_warp_u64_cex(b, r_lo: str, r_hi: str, j: int, asc_spec):
    """One warp-butterfly compare-exchange of a 64-bit unsigned key across distance ``j``."""
    p_hi = f"%p_hj{j}"
    b.emit(f"    shfl.sync.bfly.b32 %r_plo, {r_lo}, {j}, 31, 0xffffffff;")
    b.emit(f"    shfl.sync.bfly.b32 %r_phi, {r_hi}, {j}, 31, 0xffffffff;")
    b.emit(f"    mov.b64 %rd_cv, {{{r_lo}, {r_hi}}}; mov.b64 %rd_cp, {{%r_plo, %r_phi}};")
    b.emit("    setp.lt.u64 %p_clt, %rd_cp, %rd_cv;")
    if asc_spec is True:
        # swap when (peer < val) ^ p_hi
        b.emit(f"    xor.pred %p_sw, %p_clt, {p_hi};")
        b.emit(f"    selp.b32 {r_lo}, %r_plo, {r_lo}, %p_sw; selp.b32 {r_hi}, %r_phi, {r_hi}, %p_sw;")
    elif asc_spec is False:
        # keep when (peer < val) ^ p_hi; swap when false
        b.emit(f"    xor.pred %p_sw, %p_clt, {p_hi};")
        b.emit(f"    selp.b32 {r_lo}, {r_lo}, %r_plo, %p_sw; selp.b32 {r_hi}, {r_hi}, %r_phi, %p_sw;")
    else:
        p_reg, invert = asc_spec
        b.emit(f"    xor.pred %p_sw, {p_reg}, {p_hi}; xor.pred %p_sw, %p_sw, %p_clt;")
        if invert:
            b.emit(f"    selp.b32 {r_lo}, %r_plo, {r_lo}, %p_sw; selp.b32 {r_hi}, %r_phi, {r_hi}, %p_sw;")
        else:
            b.emit(f"    selp.b32 {r_lo}, {r_lo}, %r_plo, %p_sw; selp.b32 {r_hi}, {r_hi}, %r_phi, %p_sw;")


def _emit_warp_u32_cex(b, r_val: str, j: int, asc_spec):
    """One warp-butterfly compare-exchange of a 32-bit unsigned value across distance ``j``."""
    p_hi = f"%p_hj{j}"
    b.emit(f"    shfl.sync.bfly.b32 %r_pv, {r_val}, {j}, 31, 0xffffffff;")
    b.emit(f"    min.u32 %r_mn, {r_val}, %r_pv; max.u32 %r_mx, {r_val}, %r_pv;")
    if asc_spec is True:
        b.emit(f"    selp.u32 {r_val}, %r_mx, %r_mn, {p_hi};")
    elif asc_spec is False:
        b.emit(f"    selp.u32 {r_val}, %r_mn, %r_mx, {p_hi};")
    else:
        p_reg, invert = asc_spec
        b.emit(f"    xor.pred %p_sw, {p_reg}, {p_hi};")
        if invert:
            b.emit(f"    selp.u32 {r_val}, %r_mx, %r_mn, %p_sw;")
        else:
            b.emit(f"    selp.u32 {r_val}, %r_mn, %r_mx, %p_sw;")


def _emit_smem_cex_512(b, base_off: int, k: int, j: int, descending: bool, is_u64: bool):
    """One SMEM bitonic compare-exchange step (j >= 32) over 512 elements (1 pair/thread)."""
    jm1 = j - 1
    shift = 3 if is_u64 else 2
    stride = j << shift
    off0 = f"%r_p0+{base_off}" if base_off else "%r_p0"
    off1 = f"%r_p0+{base_off + stride}"
    b.emit(f"    and.b32 %r_lo, %r_tid, {jm1}; sub.u32 %r_hi, %r_tid, %r_lo;")
    b.emit("    shl.b32 %r_hi, %r_hi, 1; or.b32 %r_i0, %r_hi, %r_lo;")
    b.emit(f"    shl.b32 %r_p0, %r_i0, {shift}; add.u32 %r_p0, %r_sbase, %r_p0;")
    if is_u64:
        b.emit(f"    ld.shared.u64 %rd_a, [{off0}]; ld.shared.u64 %rd_b, [{off1}];")
        b.emit("    min.u64 %rd_mn, %rd_a, %rd_b; max.u64 %rd_mx, %rd_a, %rd_b;")
        if k == 512:
            if descending:
                b.emit(f"    st.shared.u64 [{off0}], %rd_mx; st.shared.u64 [{off1}], %rd_mn;")
            else:
                b.emit(f"    st.shared.u64 [{off0}], %rd_mn; st.shared.u64 [{off1}], %rd_mx;")
        else:
            cmp_op = "ne" if descending else "eq"
            b.emit(f"    and.b32 %r_dir, %r_i0, {k}; setp.{cmp_op}.u32 %p_asc, %r_dir, 0;")
            b.emit("    selp.u64 %rd_oa, %rd_mn, %rd_mx, %p_asc; selp.u64 %rd_ob, %rd_mx, %rd_mn, %p_asc;")
            b.emit(f"    st.shared.u64 [{off0}], %rd_oa; st.shared.u64 [{off1}], %rd_ob;")
    else:
        b.emit(f"    ld.shared.u32 %r_a, [{off0}]; ld.shared.u32 %r_b, [{off1}];")
        b.emit("    min.u32 %r_mn, %r_a, %r_b; max.u32 %r_mx, %r_a, %r_b;")
        if k == 512:
            if descending:
                b.emit(f"    st.shared.u32 [{off0}], %r_mx; st.shared.u32 [{off1}], %r_mn;")
            else:
                b.emit(f"    st.shared.u32 [{off0}], %r_mn; st.shared.u32 [{off1}], %r_mx;")
        else:
            cmp_op = "ne" if descending else "eq"
            b.emit(f"    and.b32 %r_dir, %r_i0, {k}; setp.{cmp_op}.u32 %p_asc, %r_dir, 0;")
            b.emit("    selp.u32 %r_oa, %r_mn, %r_mx, %p_asc; selp.u32 %r_ob, %r_mx, %r_mn, %p_asc;")
            b.emit(f"    st.shared.u32 [{off0}], %r_oa; st.shared.u32 [{off1}], %r_ob;")
    b.emit("    bar.sync 0;")


def _emit_warp_u64_load_pair(b, base_off: int):
    off0 = f"%r_kp0+{base_off}" if base_off else "%r_kp0"
    off1 = f"%r_kp0+{base_off + 2048}"
    b.emit(f"    ld.shared.u64 %rd_a, [{off0}]; ld.shared.u64 %rd_b, [{off1}];")
    b.emit("    mov.b64 {%r_klo0, %r_khi0}, %rd_a; mov.b64 {%r_klo1, %r_khi1}, %rd_b;")


def _emit_warp_u64_store_pair(b, base_off: int):
    off0 = f"%r_kp0+{base_off}" if base_off else "%r_kp0"
    off1 = f"%r_kp0+{base_off + 2048}"
    b.emit("    mov.b64 %rd_a, {%r_klo0, %r_khi0}; mov.b64 %rd_b, {%r_klo1, %r_khi1};")
    b.emit(f"    st.shared.u64 [{off0}], %rd_a; st.shared.u64 [{off1}], %rd_b;")


def _emit_bitonic_sort_512_u64(b, base_off: int, descending: bool, keep_in_regs: bool = False):
    """Sort 512 u64 keys at ``smem[base_off .. base_off+4095]`` using warp-shuffle + SMEM.

    Caller must ensure ``smem[base_off .. base_off+4095]`` is visible via ``bar.sync 0``.
    If ``keep_in_regs`` is False, writes the sorted array back to SMEM and ends with
    ``bar.sync 0``. If True, skips the final SMEM store/barrier and leaves sorted
    elements ``tid`` and ``tid+256`` in ``(%r_klo0, %r_khi0)`` and ``(%r_klo1, %r_khi1)``.
    """
    _emit_warp_u64_load_pair(b, base_off)
    for k in (2, 4, 8, 16, 32):
        d0 = _warp_dir_spec(k, 0, descending)
        d1 = _warp_dir_spec(k, 1, descending)
        j = k // 2
        while j >= 1:
            _emit_warp_u64_cex(b, "%r_klo0", "%r_khi0", j, d0)
            _emit_warp_u64_cex(b, "%r_klo1", "%r_khi1", j, d1)
            j //= 2
    _emit_warp_u64_store_pair(b, base_off)
    b.emit("    bar.sync 0;")

    for k in (64, 128, 256, 512):
        j = k // 2
        while j >= 32:
            _emit_smem_cex_512(b, base_off, k, j, descending, is_u64=True)
            j //= 2
        _emit_warp_u64_load_pair(b, base_off)
        d0 = _warp_dir_spec(k, 0, descending)
        d1 = _warp_dir_spec(k, 1, descending)
        for jw in (16, 8, 4, 2, 1):
            _emit_warp_u64_cex(b, "%r_klo0", "%r_khi0", jw, d0)
            _emit_warp_u64_cex(b, "%r_klo1", "%r_khi1", jw, d1)
        if not (keep_in_regs and k == 512):
            _emit_warp_u64_store_pair(b, base_off)
            b.emit("    bar.sync 0;")


def _emit_idx_score_block(b, r_b: str):
    """Score compressed indexer block ``r_b`` into ``%rd_key = (ordered_score << 32) | ~b``.

    Bit-identical FP32 rounding to ``qsa_idx_topk512``: same ``mul.f32`` + 3 ``fma.rn.f32``
    order per head, same ``(16, 8, 4, 2, 1)`` butterfly order, same ``h=0..3`` ReLU sum,
    and ``-0.0 -> +0.0`` canonicalization. Interleaves the 4 heads to hide FMA/SHFL latency.
    """
    b.emit(f"    mul.wide.u32 %rd_o, {r_b}, 256; add.u64 %rd_p, %rd_K, %rd_o; add.u64 %rd_p, %rd_p, %rd_lo;")
    b.emit("    ld.global.ca.v2.u32 {%r_k0, %r_k1}, [%rd_p];")
    b.emit("    mov.b32 {%h_0, %h_1}, %r_k0; cvt.f32.f16 %f_k0, %h_0; cvt.f32.f16 %f_k1, %h_1;")
    b.emit("    mov.b32 {%h_0, %h_1}, %r_k1; cvt.f32.f16 %f_k2, %h_0; cvt.f32.f16 %f_k3, %h_1;")
    for h in range(4):
        b.emit(f"    mul.f32 %f_d{h}, %f_q_{h}_0, %f_k0;")
    for c in (1, 2, 3):
        for h in range(4):
            b.emit(f"    fma.rn.f32 %f_d{h}, %f_q_{h}_{c}, %f_k{c}, %f_d{h};")
    for off in (16, 8, 4, 2, 1):
        for h in range(4):
            b.emit(f"    shfl.sync.bfly.b32 %f_sh{h}, %f_d{h}, {off}, 31, 0xffffffff;")
        for h in range(4):
            b.emit(f"    add.f32 %f_d{h}, %f_d{h}, %f_sh{h};")
    b.emit("    mov.f32 %f_sc, 0f00000000;")
    for h in range(4):
        b.emit(f"    max.f32 %f_d{h}, %f_d{h}, 0f00000000; add.rn.f32 %f_sc, %f_sc, %f_d{h};")
    b.emit("    add.rn.f32 %f_sc, %f_sc, 0f00000000;")
    b.emit("    mov.b32 %r_fb, %f_sc; shr.s32 %r_sg, %r_fb, 31; or.b32 %r_sg, %r_sg, 0x80000000; xor.b32 %r_ok, %r_fb, %r_sg;")
    b.emit(f"    not.b32 %r_nbid, {r_b}; mov.b64 %rd_key, {{%r_nbid, %r_ok}};")


class PrefillQsaMixin:
    """Mixin adding ``pf_qsa_fa2_sparse`` and ``qsa_idx_topk512_fast`` to ``PTXBuilder``."""

    # =========================================================================
    # pf_qsa_fa2_sparse: Union-bitmap HMMA.16816.F32 sparse FA2 (Br=64, Bc=32, D=256)
    #   Grid = (2, ceil(M/8), 1), Block = (256, 1, 1), dynamic SMEM = PF_QSA_FA2_SPARSE_SMEM.
    #   Exact same 11-param ABI as pf_qsa_fa2.
    #   No .maxnreg cap (256 * 255 = 65,280 <= 65,536 regs/SM -> 0 spills, 1 CTA/SM).
    # =========================================================================
    def emit_pf_qsa_fa2_sparse(self):
        neg_big = _f32_hex(-1e30)
        self.begin_kernel([
            ".visible .entry pf_qsa_fa2_sparse(",
            "    .param .u64 p_Q, .param .u64 p_Kcache, .param .u64 p_Vcache,",
            "    .param .u64 p_Gate, .param .u64 p_Out,",
            "    .param .u64 p_TopkBlocks, .param .u64 p_NumBlocks,",
            "    .param .u32 p_M, .param .u32 p_StartPos, .param .u32 p_MaxSeq, .param .u32 p_SparseEn",
            ")",
            ".reqntid 256, 1, 1",
            ".maxnreg 200",
            "{",
        ], smem_bytes=0)

        self.emit("    ld.param.u64 %rd_Q, [p_Q]; ld.param.u64 %rd_KC, [p_Kcache]; ld.param.u64 %rd_VC, [p_Vcache];")
        self.emit("    ld.param.u64 %rd_TB, [p_TopkBlocks]; ld.param.u64 %rd_NB, [p_NumBlocks];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_sp0, [p_StartPos]; ld.param.u32 %r_mseq, [p_MaxSeq]; ld.param.u32 %r_spen, [p_SparseEn];")
        self.emit("    mov.u32 %r_kvh, %ctaid.x; mov.u32 %r_by, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shl.b32 %r_m0, %r_by, 3;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_m0, %r_M; @%p_oob bra {l_ex};")

        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, dsmem;")
        self.emit("    add.u32 %r_m1, %r_m0, 8; min.u32 %r_m1, %r_m1, %r_M;")
        self.emit("    add.u32 %r_smax, %r_sp0, %r_m1; min.u32 %r_smax, %r_smax, %r_mseq;")
        self.emit("    add.u32 %r_nbtot, %r_smax, 3; shr.u32 %r_nbtot, %r_nbtot, 2;")
        self.emit("    setp.ne.u32 %p_sp, %r_spen, 0; setp.ne.and.u64 %p_sp, %rd_TB, 0, %p_sp;")
        self.emit("    setp.ne.and.u64 %p_sp, %rd_NB, 0, %p_sp; setp.ge.and.u32 %p_sp, %r_smax, 2052, %p_sp;")

        # XOR-swizzled copy geometry (identical to dense pf_qsa_fa2)
        self.emit("    shr.u32 %r_wm, %r_wid, 1; and.b32 %r_wd, %r_wid, 1;")
        self.emit("    shr.u32 %r_cr, %r_tid, 5; and.b32 %r_cv, %r_tid, 31;")
        self.emit("    shr.u32 %r_cr2, %r_cr, 2; and.b32 %r_crs, %r_cr, 3;")
        self.emit("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        self.emit("    shl.b32 %r_co0, %r_cr, 9; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs; add.u32 %r_cps, %r_sbase, %r_co0;")
        self.emit("    shl.b32 %r_vb, %r_cv, 4; cvt.u64.u32 %rd_vb, %r_vb; mul.wide.u32 %rd_kvho, %r_kvh, 512; add.u64 %rd_kvb, %rd_kvho, %rd_vb;")
        self.emit("    shl.b32 %r_qhb0, %r_kvh, 3; add.u32 %r_qhb0, %r_qhb0, %r_cr; mul.wide.u32 %rd_qho, %r_qhb0, 512; add.u64 %rd_qho, %rd_qho, %rd_vb;")

        # Load Q[m0..m0+7, kvh*8..+7, 0..255] -> sm_Q once
        for it in range(8):
            self.emit(f"    add.u32 %r_mt, %r_m0, {it}; setp.lt.u32 %p_v, %r_mt, %r_M; selp.u32 %r_sz, 16, 0, %p_v;")
            self.emit("    mul.wide.u32 %rd_o, %r_mt, 8192; add.u64 %rd_t, %rd_Q, %rd_o; add.u64 %rd_t, %rd_t, %rd_qho; selp.u64 %rd_gq, %rd_t, %rd_Q, %p_v;")
            _emit_cp_async_16(self, f"%r_cps+{_SM_Q + it*4096}" if (_SM_Q + it) else "%r_cps", "%rd_gq", "%r_sz")
        self.emit("    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;")

        # Precompute ldmatrix base offsets (identical to dense pf_qsa_fa2)
        self.emit("    shl.b32 %r_qr, %r_wm, 4; and.b32 %r_t, %r_lane, 15; add.u32 %r_qr, %r_qr, %r_t;")
        self.emit("    shl.b32 %r_wv, %r_wd, 4; shr.u32 %r_l4, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        self.emit("    xor.b32 %r_qv, %r_l4, %r_ld; add.u32 %r_qv, %r_qv, %r_wv; shl.b32 %r_qa, %r_qr, 9; shl.b32 %r_qv, %r_qv, 4; or.b32 %r_ldmq, %r_qa, %r_qv;")
        self.emit("    and.b32 %r_kr, %r_lane, 7; shl.b32 %r_t, %r_l4, 3; add.u32 %r_kr, %r_kr, %r_t;")
        self.emit("    shr.u32 %r_l3, %r_lane, 3; and.b32 %r_l3, %r_l3, 1; xor.b32 %r_kv, %r_l3, %r_ld; add.u32 %r_kv, %r_kv, %r_wv;")
        self.emit("    shl.b32 %r_ka, %r_kr, 9; shl.b32 %r_kv, %r_kv, 4; or.b32 %r_ldmk, %r_ka, %r_kv;")
        self.emit("    and.b32 %r_vr, %r_lane, 15; xor.b32 %r_vv, %r_l4, %r_ld; add.u32 %r_vv, %r_vv, %r_wv;")
        self.emit("    shl.b32 %r_va, %r_vr, 9; shl.b32 %r_vv, %r_vv, 4; or.b32 %r_ldmv, %r_va, %r_vv;")

        # Zero output accumulators & initialize online softmax state
        for di in range(16):
            for j in range(4):
                self.emit(f"    mov.f32 %f_o_{di}_{j}, 0f00000000;")
        self.emit("    mov.f32 %f_m0, 0fFF800000; mov.f32 %f_m1, 0fFF800000; mov.f32 %f_l0, 0f00000000; mov.f32 %f_l1, 0f00000000;")

        # Per-thread query-pair coordinates & bitmap base pointers
        self.emit("    shl.b32 %r_lqt0, %r_wm, 1; add.u32 %r_qt0, %r_m0, %r_lqt0; add.u32 %r_qt1, %r_qt0, 1;")
        self.emit("    setp.lt.u32 %p_q0ok, %r_qt0, %r_M; setp.lt.u32 %p_q1ok, %r_qt1, %r_M;")
        self.emit("    add.u32 %r_tlen0, %r_sp0, %r_qt0; add.u32 %r_tlen0, %r_tlen0, 1; min.u32 %r_tlen0, %r_tlen0, %r_mseq;")
        self.emit("    add.u32 %r_tlen1, %r_sp0, %r_qt1; add.u32 %r_tlen1, %r_tlen1, 1; min.u32 %r_tlen1, %r_tlen1, %r_mseq;")
        self.emit(f"    shl.b32 %r_t, %r_lqt0, 9; add.u32 %r_bmp_q0, %r_sbase, %r_t; add.u32 %r_bmp_q0, %r_bmp_q0, {_SM_BMP};")
        self.emit("    add.u32 %r_bmp_q1, %r_bmp_q0, 512;")
        self.emit("    shl.b32 %r_t2, %r_tid4, 1; shr.u32 %r_bi_base, %r_tid4, 1; and.b32 %r_bs0, %r_tid4, 1; shl.b32 %r_bs0, %r_bs0, 1;")

        # Bank-conflict-free lane-packed 2-way D reduction pointers (1 barrier per tile)
        self.emit("    setp.eq.u32 %p_wd0, %r_wd, 0;")
        self.emit("    shl.b32 %r_sr0, %r_wm, 11; mad.lo.u32 %r_sr0, %r_lane, 8, %r_sr0; add.u32 %r_sr0, %r_sbase, %r_sr0;")
        self.emit(f"    selp.u32 %r_swo, {_SM_S0}, {_SM_S1}, %p_wd0; selp.u32 %r_sdo, {_SM_S1}, {_SM_S0}, %p_wd0;")
        self.emit("    add.u32 %r_sr_wr, %r_sr0, %r_swo; add.u32 %r_sr_rd, %r_sr0, %r_sdo;")

        # Per-warp metadata for bitmap construction (warp wid owns local query token wid)
        self.emit("    add.u32 %r_wmt, %r_m0, %r_wid; setp.lt.u32 %p_w_ok, %r_wmt, %r_m1;")
        self.emit("    add.u32 %r_wtlen, %r_sp0, %r_wmt; add.u32 %r_wtlen, %r_wtlen, 1; min.u32 %r_wtlen, %r_wtlen, %r_mseq;")
        self.emit("    selp.u32 %r_wtlen, %r_wtlen, 0, %p_w_ok;")
        self.emit("    shr.u32 %r_wnfull, %r_wtlen, 2; and.b32 %r_wtcnt, %r_wtlen, 3;")
        self.emit("    mov.u32 %r_wnb, 0; and.pred %p_rnb, %p_sp, %p_w_ok;")
        l_nnb = self.lbl("nnb")
        self.emit(f"    @!%p_rnb bra {l_nnb};")
        self.emit("    mul.wide.u32 %rd_o, %r_wmt, 2; add.u64 %rd_p, %rd_NB, %rd_o;")
        self.emit("    ld.global.ca.u16 %r_wnb, [%rd_p]; min.u32 %r_wnb, %r_wnb, 512;")
        self.emit(f"{l_nnb}: setp.ne.u32 %p_w_sp, %r_wnb, 0;")
        self.emit("    mul.wide.u32 %rd_o, %r_wmt, 1024; add.u64 %rd_wtb, %rd_TB, %rd_o;")
        self.emit(f"    shl.b32 %r_t, %r_wid, 9; add.u32 %r_bmp_w, %r_sbase, %r_t; add.u32 %r_bmp_w, %r_bmp_w, {_SM_BMP};")
        self.emit("    shl.b32 %r_t, %r_lane, 2; add.u32 %r_bw0, %r_bmp_w, %r_t;")
        self.emit(f"    shl.b32 %r_t, %r_tid, 2; add.u32 %r_ubp, %r_sbase, %r_t; setp.lt.u32 %p_u128, %r_tid, 128;")

        l_done = self.lbl("done")
        self.emit(f"    setp.eq.u32 %p_sz, %r_smax, 0; @%p_sz bra {l_done};")

        def emit_load_kv_tile(rd_cache: str, r_ubase: str, sm_off: int):
            for it in range(4):
                self.emit(f"    add.u32 %r_u, {r_ubase}, %r_cr2;" + (f" add.u32 %r_u, %r_u, {it*2};" if it else ""))
                self.emit("    setp.lt.u32 %p_v, %r_u, %r_nu; selp.u32 %r_uc, %r_u, 0, %p_v;")
                self.emit(f"    shl.b32 %r_uo, %r_uc, 1; add.u32 %r_up, %r_sbase, %r_uo; ld.shared.u16 %r_lid, [%r_up+{_SM_UBLKS}];")
                self.emit("    add.u32 %r_gb, %r_bbase, %r_lid; shl.b32 %r_sk, %r_gb, 2; add.u32 %r_sk, %r_sk, %r_crs;")
                self.emit("    setp.lt.and.u32 %p_v, %r_sk, %r_smax, %p_v; selp.u32 %r_sz, 16, 0, %p_v;")
                self.emit(f"    mul.wide.u32 %rd_o, %r_sk, 1024; add.u64 %rd_t, {rd_cache}, %rd_o; add.u64 %rd_t, %rd_t, %rd_kvb; selp.u64 %rd_g, %rd_t, {rd_cache}, %p_v;")
                _emit_cp_async_16(self, f"%r_cps+{sm_off + it*4096}", "%rd_g", "%r_sz")
            self.emit("    cp.async.commit_group;")

        # ==================== Window loop: 4,096 blocks (16,384 tokens) ====================
        self.emit("    mov.u32 %r_bbase, 0;")
        l_wloop = self.lbl("wloop")
        l_wnext = self.lbl("wnext")
        self.emit(f"{l_wloop}:")

        # Zero bmp[0..7][0..127] (4 u32/thread)
        self.emit("    st.shared.u32 [%r_bw0], 0; st.shared.u32 [%r_bw0+128], 0;")
        self.emit("    st.shared.u32 [%r_bw0+256], 0; st.shared.u32 [%r_bw0+384], 0;")
        self.emit("    bar.sync 0;")

        # Warp wid populates bmp[wid][0..127]
        l_wf_sp = self.lbl("wf_sp")
        l_wf_dn = self.lbl("wf_dn")
        self.emit(f"    @!%p_w_ok bra {l_wf_dn};")
        self.emit(f"    @%p_w_sp bra {l_wf_sp};")

        # Dense token (or !SparseEn): set all bits in [0, ceil(wtlen/4)) inside this window
        self.emit("    add.u32 %r_nbw, %r_wtlen, 3; shr.u32 %r_nbw, %r_nbw, 2;")
        self.emit(f"    setp.le.u32 %p_d0, %r_nbw, %r_bbase; @%p_d0 bra {l_wf_dn};")
        self.emit("    sub.u32 %r_dcnt, %r_nbw, %r_bbase; min.u32 %r_dcnt, %r_dcnt, 4096;")
        self.emit("    shl.b32 %r_l32, %r_lane, 5;")
        for k in range(4):
            self.emit(f"    add.u32 %r_ws, %r_l32, {k*1024};" if k else "    mov.u32 %r_ws, %r_l32;")
            self.emit("    setp.lt.u32 %p_wa, %r_ws, %r_dcnt; sub.u32 %r_rem, %r_dcnt, %r_ws;")
            self.emit("    setp.ge.u32 %p_wf, %r_rem, 32; mov.u32 %r_one, 1; shl.b32 %r_pm, %r_one, %r_rem; sub.u32 %r_pm, %r_pm, 1;")
            self.emit("    selp.u32 %r_dval, 0xFFFFFFFF, %r_pm, %p_wf; selp.u32 %r_dval, %r_dval, 0, %p_wa;")
            self.emit(f"    st.shared.u32 [%r_bw0+{k*128}], %r_dval;" if k else "    st.shared.u32 [%r_bw0], %r_dval;")
        self.emit(f"    bra {l_wf_dn};")

        # Sparse token: scatter TopkBlocks[wmt, 0..wnb-1] + optional partial tail block wnfull
        self.emit(f"{l_wf_sp}:")
        self.emit("    mov.u32 %r_ti, %r_lane;")
        l_spl = self.lbl("bspl")
        l_spd = self.lbl("bspd")
        l_sps = self.lbl("bsps")
        self.emit(f"{l_spl}: setp.ge.u32 %p_td, %r_ti, %r_wnb; @%p_td bra {l_spd};")
        self.emit("    mul.wide.u32 %rd_o, %r_ti, 2; add.u64 %rd_p, %rd_wtb, %rd_o; ld.global.ca.u16 %r_bid, [%rd_p];")
        self.emit("    setp.ge.u32 %p_in, %r_bid, %r_bbase; sub.u32 %r_rel, %r_bid, %r_bbase;")
        self.emit("    setp.lt.and.u32 %p_in, %r_rel, 4096, %p_in; setp.lt.and.u32 %p_in, %r_bid, %r_wnfull, %p_in;")
        self.emit(f"    @!%p_in bra {l_sps};")
        self.emit("    shr.u32 %r_ww, %r_rel, 5; and.b32 %r_wb, %r_rel, 31; mov.u32 %r_one, 1; shl.b32 %r_bm, %r_one, %r_wb;")
        self.emit("    mad.lo.u32 %r_ba, %r_ww, 4, %r_bmp_w; atom.shared.or.b32 %r_old, [%r_ba], %r_bm;")
        self.emit(f"{l_sps}: add.u32 %r_ti, %r_ti, 32; bra {l_spl};")
        self.emit(f"{l_spd}:")
        # Partial tail block wnfull when wtcnt in 1..3
        self.emit("    setp.eq.u32 %p_tl, %r_lane, 0; setp.ne.and.u32 %p_tl, %r_wtcnt, 0, %p_tl;")
        self.emit("    setp.ge.and.u32 %p_tl, %r_wnfull, %r_bbase, %p_tl; sub.u32 %r_rel, %r_wnfull, %r_bbase;")
        self.emit("    setp.lt.and.u32 %p_tl, %r_rel, 4096, %p_tl;")
        self.emit(f"    @!%p_tl bra {l_wf_dn};")
        self.emit("    shr.u32 %r_ww, %r_rel, 5; and.b32 %r_wb, %r_rel, 31; mov.u32 %r_one, 1; shl.b32 %r_bm, %r_one, %r_wb;")
        self.emit("    mad.lo.u32 %r_ba, %r_ww, 4, %r_bmp_w; atom.shared.or.b32 %r_old, [%r_ba], %r_bm;")

        self.emit(f"{l_wf_dn}: bar.sync 0;")

        # Union across 8 tokens + 128-word exclusive prefix sum (warps 0..3; warp-uniform branch)
        l_usw = self.lbl("usw")
        self.emit(f"    @!%p_u128 bra {l_usw};")
        self.emit(f"    ld.shared.u32 %r_uw, [%r_ubp+{_SM_BMP}];")
        for q in range(1, 8):
            self.emit(f"    ld.shared.u32 %r_t, [%r_ubp+{_SM_BMP + q*512}]; or.b32 %r_uw, %r_uw, %r_t;")
        self.emit("    popc.b32 %r_ucnt, %r_uw; mov.u32 %r_scan, %r_ucnt;")
        for sh in (1, 2, 4, 8, 16):
            self.emit(f"    shfl.sync.up.b32 %r_sh, %r_scan, {sh}, 0, 0xffffffff;")
            self.emit(f"    setp.ge.u32 %p_su, %r_lane, {sh}; @%p_su add.u32 %r_scan, %r_scan, %r_sh;")
        self.emit("    sub.u32 %r_wexc, %r_scan, %r_ucnt;")
        self.emit(f"    setp.eq.u32 %p_l31, %r_lane, 31; @!%p_l31 bra {l_usw};")
        self.emit(f"    shl.b32 %r_wo, %r_wid, 2; add.u32 %r_wp, %r_sbase, %r_wo; st.shared.u32 [%r_wp+{_SM_WPOP}], %r_scan;")
        self.emit(f"{l_usw}: bar.sync 0;")

        # Broadcast warp totals -> n_union, compact ascending local block IDs into union_blks
        self.emit(f"    ld.shared.u32 %r_wp0, [%r_sbase+{_SM_WPOP}]; ld.shared.u32 %r_wp1, [%r_sbase+{_SM_WPOP+4}];")
        self.emit(f"    ld.shared.u32 %r_wp2, [%r_sbase+{_SM_WPOP+8}]; ld.shared.u32 %r_wp3, [%r_sbase+{_SM_WPOP+12}];")
        self.emit("    add.u32 %r_wp01, %r_wp0, %r_wp1; add.u32 %r_wp012, %r_wp01, %r_wp2; add.u32 %r_nu, %r_wp012, %r_wp3;")

        l_ucw = self.lbl("ucw")
        l_ucl = self.lbl("ucl")
        self.emit(f"    @!%p_u128 bra {l_ucw};")
        self.emit("    mov.u32 %r_base, 0;")
        self.emit("    setp.eq.u32 %p_w, %r_wid, 1; selp.u32 %r_base, %r_wp0, %r_base, %p_w;")
        self.emit("    setp.eq.u32 %p_w, %r_wid, 2; selp.u32 %r_base, %r_wp01, %r_base, %p_w;")
        self.emit("    setp.eq.u32 %p_w, %r_wid, 3; selp.u32 %r_base, %r_wp012, %r_base, %p_w;")
        self.emit("    add.u32 %r_uoff, %r_base, %r_wexc; shl.b32 %r_wbase, %r_tid, 5;")
        self.emit(f"{l_ucl}: setp.eq.u32 %p_uz, %r_uw, 0; @%p_uz bra {l_ucw};")
        self.emit("    brev.b32 %r_rev, %r_uw; clz.b32 %r_bit, %r_rev; add.u32 %r_lid, %r_wbase, %r_bit;")
        self.emit(f"    shl.b32 %r_uo, %r_uoff, 1; add.u32 %r_up, %r_sbase, %r_uo; st.shared.u16 [%r_up+{_SM_UBLKS}], %r_lid;")
        self.emit(f"    add.u32 %r_uoff, %r_uoff, 1; sub.u32 %r_um1, %r_uw, 1; and.b32 %r_uw, %r_uw, %r_um1; bra {l_ucl};")
        self.emit(f"{l_ucw}: bar.sync 0;")

        self.emit(f"    setp.eq.u32 %p_nuz, %r_nu, 0; @%p_nuz bra {l_wnext};")

        # ==================== Tile loop: 8 union blocks = Bc=32 KV tokens ====================
        self.emit("    mov.u32 %r_u0, 0;")
        emit_load_kv_tile("%rd_KC", "%r_u0", _SM_K)

        l_ul = self.lbl("uloop")
        l_npfk = self.lbl("npfk")
        self.emit(f"{l_ul}: cp.async.wait_group 0; bar.sync 0;")
        emit_load_kv_tile("%rd_VC", "%r_u0", _SM_V)

        # Q @ K^T (HMMA.16816.F32, split-2 over D=256)
        for ni in range(4):
            for j in range(4):
                self.emit(f"    mov.f32 %f_s_{ni}_{j}, 0f00000000;")
        for ks in range(8):
            self.emit(f"    xor.b32 %r_qa, %r_ldmq, {ks*32}; add.u32 %r_qa, %r_sbase, %r_qa;")
            _emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_qa")
            self.emit(f"    xor.b32 %r_ka, %r_ldmk, {ks*32}; add.u32 %r_ka, %r_sbase, %r_ka;")
            for np_i in (0, 1):
                _emit_ldmatrix(self, ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], f"%r_ka+{_SM_K + np_i*8192}")
                n0, n1 = 2 * np_i, 2 * np_i + 1
                _emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_s_{n0}_{j}" for j in range(4)], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b0", "%r_b1"], [f"%f_s_{n0}_{j}" for j in range(4)])
                _emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_s_{n1}_{j}" for j in range(4)], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b2", "%r_b3"], [f"%f_s_{n1}_{j}" for j in range(4)])

        # 2-way D reduction in sm_S0/sm_S1 (1 barrier, zero bank conflicts, zero divergence)
        for ni in range(4):
            self.emit(f"    st.shared.v2.f32 [%r_sr_wr+{ni*512}], {{%f_s_{ni}_0, %f_s_{ni}_1}};" if ni else "    st.shared.v2.f32 [%r_sr_wr], {%f_s_0_0, %f_s_0_1};")
            self.emit(f"    st.shared.v2.f32 [%r_sr_wr+{ni*512 + 256}], {{%f_s_{ni}_2, %f_s_{ni}_3}};")
        self.emit("    bar.sync 0;")
        for ni in range(4):
            self.emit(f"    ld.shared.v2.f32 {{%f_t0, %f_t1}}, [%r_sr_rd+{ni*512}];" if ni else "    ld.shared.v2.f32 {%f_t0, %f_t1}, [%r_sr_rd];")
            self.emit(f"    add.f32 %f_s_{ni}_0, %f_s_{ni}_0, %f_t0; add.f32 %f_s_{ni}_1, %f_s_{ni}_1, %f_t1;")
            self.emit(f"    ld.shared.v2.f32 {{%f_t0, %f_t1}}, [%r_sr_rd+{ni*512 + 256}];")
            self.emit(f"    add.f32 %f_s_{ni}_2, %f_s_{ni}_2, %f_t0; add.f32 %f_s_{ni}_3, %f_s_{ni}_3, %f_t1;")

        # Scale by (1/16)*log2(e) and apply exact per-token sparse + causal mask
        self.emit("    mov.f32 %f_nm0, %f_m0; mov.f32 %f_nm1, %f_m1;")
        for ni in range(4):
            self.emit("    add.u32 %r_u, %r_u0, %r_bi_base;" + (f" add.u32 %r_u, %r_u, {ni*2};" if ni else ""))
            self.emit("    setp.lt.u32 %p_uok, %r_u, %r_nu; selp.u32 %r_uc, %r_u, 0, %p_uok;")
            self.emit(f"    shl.b32 %r_uo, %r_uc, 1; add.u32 %r_up, %r_sbase, %r_uo; ld.shared.u16 %r_lid, [%r_up+{_SM_UBLKS}];")
            self.emit("    shr.u32 %r_ww, %r_lid, 5; and.b32 %r_wb, %r_lid, 31; shl.b32 %r_ww4, %r_ww, 2;")
            self.emit("    add.u32 %r_mp, %r_bmp_q0, %r_ww4; ld.shared.u32 %r_mw, [%r_mp]; shr.u32 %r_mw, %r_mw, %r_wb; and.b32 %r_mw, %r_mw, 1; setp.ne.u32 %p_b0, %r_mw, 0;")
            self.emit("    add.u32 %r_mp, %r_bmp_q1, %r_ww4; ld.shared.u32 %r_mw, [%r_mp]; shr.u32 %r_mw, %r_mw, %r_wb; and.b32 %r_mw, %r_mw, 1; setp.ne.u32 %p_b1, %r_mw, 0;")
            self.emit("    and.pred %p_b0, %p_b0, %p_uok; and.pred %p_b0, %p_b0, %p_q0ok;")
            self.emit("    and.pred %p_b1, %p_b1, %p_uok; and.pred %p_b1, %p_b1, %p_q1ok;")
            self.emit("    add.u32 %r_gb, %r_bbase, %r_lid; shl.b32 %r_sc, %r_gb, 2; add.u32 %r_sc, %r_sc, %r_bs0;")
            for ci in (0, 1):
                if ci == 1:
                    self.emit("    add.u32 %r_sc, %r_sc, 1;")
                self.emit("    setp.lt.and.u32 %p_v0, %r_sc, %r_tlen0, %p_b0;")
                self.emit("    setp.lt.and.u32 %p_v1, %r_sc, %r_tlen1, %p_b1;")
                self.emit(f"    mul.f32 %f_s_{ni}_{ci}, %f_s_{ni}_{ci}, 0f3DB8AA3B; selp.f32 %f_s_{ni}_{ci}, %f_s_{ni}_{ci}, 0fFF800000, %p_v0;")
                self.emit(f"    mul.f32 %f_s_{ni}_{2+ci}, %f_s_{ni}_{2+ci}, 0f3DB8AA3B; selp.f32 %f_s_{ni}_{2+ci}, %f_s_{ni}_{2+ci}, 0fFF800000, %p_v1;")
                self.emit(f"    max.f32 %f_nm0, %f_nm0, %f_s_{ni}_{ci}; max.f32 %f_nm1, %f_nm1, %f_s_{ni}_{2+ci};")
        for off in (2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_nm0, {off}, 31, 0xffffffff; max.f32 %f_nm0, %f_nm0, %f_sh;")
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_nm1, {off}, 31, 0xffffffff; max.f32 %f_nm1, %f_nm1, %f_sh;")

        # Safe NaN-free online softmax anchor (handles all-masked tiles cleanly)
        for ri in (0, 1):
            self.emit(f"    setp.gt.f32 %p_fin, %f_nm{ri}, {neg_big}; selp.f32 %f_anc{ri}, %f_nm{ri}, 0f00000000, %p_fin;")
            self.emit(f"    setp.gt.f32 %p_hl, %f_l{ri}, 0f00000000; sub.f32 %f_dm, %f_m{ri}, %f_anc{ri}; ex2.approx.ftz.f32 %f_al{ri}, %f_dm; selp.f32 %f_al{ri}, %f_al{ri}, 0f00000000, %p_hl;")
            self.emit(f"    mul.f32 %f_l{ri}, %f_l{ri}, %f_al{ri}; selp.f32 %f_m{ri}, %f_nm{ri}, 0fFF800000, %p_fin;")
        for di in range(16):
            self.emit(f"    mul.f32 %f_o_{di}_0, %f_o_{di}_0, %f_al0; mul.f32 %f_o_{di}_1, %f_o_{di}_1, %f_al0;")
            self.emit(f"    mul.f32 %f_o_{di}_2, %f_o_{di}_2, %f_al1; mul.f32 %f_o_{di}_3, %f_o_{di}_3, %f_al1;")
        self.emit("    mov.f32 %f_ps0, 0f00000000; mov.f32 %f_ps1, 0f00000000;")
        for ni in range(4):
            for ri in (0, 1):
                for ci in (0, 1):
                    sr = f"%f_s_{ni}_{ri*2+ci}"
                    self.emit(f"    setp.gt.f32 %p_v, {sr}, {neg_big}; sub.f32 %f_t, {sr}, %f_anc{ri}; ex2.approx.ftz.f32 %f_t, %f_t; selp.f32 {sr}, %f_t, 0f00000000, %p_v; add.f32 %f_ps{ri}, %f_ps{ri}, {sr};")
        for off in (2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_ps0, {off}, 31, 0xffffffff; add.f32 %f_ps0, %f_ps0, %f_sh;")
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_ps1, {off}, 31, 0xffffffff; add.f32 %f_ps1, %f_ps1, %f_sh;")
        self.emit("    add.f32 %f_l0, %f_l0, %f_ps0; add.f32 %f_l1, %f_l1, %f_ps1;")

        # Wait V_j (also finishes sm_K & sm_S0/S1 reads), prefetch K_{j+1}, run O += P @ V_j
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self.emit("    add.u32 %r_un, %r_u0, 8; setp.lt.u32 %p_mk, %r_un, %r_nu;")
        self.emit(f"    @!%p_mk bra {l_npfk};")
        emit_load_kv_tile("%rd_KC", "%r_un", _SM_K)
        self.emit(f"{l_npfk}:")
        for kb in (0, 1):
            n0, n1 = 2 * kb, 2 * kb + 1
            self.emit(f"    cvt.rn.f16.f32 %h_0, %f_s_{n0}_0; cvt.rn.f16.f32 %h_1, %f_s_{n0}_1; mov.b32 %r_p0, {{%h_0, %h_1}};")
            self.emit(f"    cvt.rn.f16.f32 %h_0, %f_s_{n0}_2; cvt.rn.f16.f32 %h_1, %f_s_{n0}_3; mov.b32 %r_p1, {{%h_0, %h_1}};")
            self.emit(f"    cvt.rn.f16.f32 %h_0, %f_s_{n1}_0; cvt.rn.f16.f32 %h_1, %f_s_{n1}_1; mov.b32 %r_p2, {{%h_0, %h_1}};")
            self.emit(f"    cvt.rn.f16.f32 %h_0, %f_s_{n1}_2; cvt.rn.f16.f32 %h_1, %f_s_{n1}_3; mov.b32 %r_p3, {{%h_0, %h_1}};")
            for dp in range(8):
                self.emit(f"    xor.b32 %r_va, %r_ldmv, {dp*32}; add.u32 %r_va, %r_sbase, %r_va;")
                _emit_ldmatrix(self, ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], f"%r_va+{_SM_V + kb*8192}", trans=True)
                d0, d1 = 2 * dp, 2 * dp + 1
                _emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_o_{d0}_{j}" for j in range(4)], ["%r_p0", "%r_p1", "%r_p2", "%r_p3"], ["%r_b0", "%r_b1"], [f"%f_o_{d0}_{j}" for j in range(4)])
                _emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_o_{d1}_{j}" for j in range(4)], ["%r_p0", "%r_p1", "%r_p2", "%r_p3"], ["%r_b2", "%r_b3"], [f"%f_o_{d1}_{j}" for j in range(4)])
        self.emit(f"    mov.u32 %r_u0, %r_un; @%p_mk bra {l_ul};")
        # Ensure all warps finish reading sm_V and union_blks before next window overwrites them
        self.emit("    bar.sync 0;")

        self.emit(f"{l_wnext}: add.u32 %r_bbase, %r_bbase, 4096; setp.lt.u32 %p_wl, %r_bbase, %r_nbtot; @%p_wl bra {l_wloop};")

        # Epilogue: (O / l) * sigmoid(Gate) -> Out_f16 (identical to dense pf_qsa_fa2)
        self.emit(f"{l_done}:")
        self.emit("    ld.param.u64 %rd_G, [p_Gate]; ld.param.u64 %rd_O, [p_Out];")
        self.emit("    setp.gt.f32 %p_hl, %f_l0, 0f00000000; rcp.approx.ftz.f32 %f_il0, %f_l0; selp.f32 %f_il0, %f_il0, 0f00000000, %p_hl;")
        self.emit("    setp.gt.f32 %p_hl, %f_l1, 0f00000000; rcp.approx.ftz.f32 %f_il1, %f_l1; selp.f32 %f_il1, %f_il1, 0f00000000, %p_hl;")
        self.emit("    shl.b32 %r_qh, %r_kvh, 3; add.u32 %r_qh, %r_qh, %r_gid; shl.b32 %r_col, %r_wd, 7; add.u32 %r_col, %r_col, %r_t2;")
        for ri, p_ok, r_qt in ((0, "%p_q0ok", "%r_qt0"), (1, "%p_q1ok", "%r_qt1")):
            l_sk = self.lbl(f"spok{ri}")
            self.emit(f"    @!{p_ok} bra {l_sk};")
            self.emit(f"    mad.lo.u32 %r_qhb, {r_qt}, 16, %r_qh;")
            self.emit("    mul.wide.u32 %rd_o, %r_qhb, 1024; add.u64 %rd_gp, %rd_G, %rd_o; mul.wide.u32 %rd_o, %r_col, 4; add.u64 %rd_gp, %rd_gp, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_qhb, 512; add.u64 %rd_op, %rd_O, %rd_o; mul.wide.u32 %rd_o, %r_col, 2; add.u64 %rd_op, %rd_op, %rd_o;")
            for di in range(16):
                for ci, hd in ((0, "%h_0"), (1, "%h_1")):
                    self.emit(f"    ld.global.ca.f32 %f_gv, [%rd_gp+{di*32 + ci*4}];")
                    self.emit_fast_sigmoid("%f_sg", "%f_gv")
                    self.emit(f"    mul.f32 %f_t, %f_o_{di}_{ri*2+ci}, %f_il{ri}; mul.f32 %f_t, %f_t, %f_sg; cvt.rn.f16.f32 {hd}, %f_t;")
                self.emit(f"    mov.b32 %r_o, {{%h_0, %h_1}}; st.global.u32 [%rd_op+{di*16}], %r_o;")
            self.emit(f"{l_sk}:")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # qsa_idx_topk512_fast: Bit-identical warp-shuffle + tau-filtered top-512
    #   Grid = (M, 1, 1), Block = (256, 1, 1), static SMEM = 8320 B (0 dyn SMEM).
    #   SMEM: sm_key[0..511] u64 (0..4095), sm_cand[0..511] u64 (4096..8191),
    #         cand_cnt u32 (8192..8195).
    #   Exact same 6-param ABI as qsa_idx_topk512.
    # =========================================================================
    def emit_qsa_idx_topk512_fast(self):
        sm_cc = 8192
        self.begin_kernel([
            ".visible .entry qsa_idx_topk512_fast(",
            "    .param .u64 p_IdxQ, .param .u64 p_IdxKComp,",
            "    .param .u64 p_TopkBlocks, .param .u64 p_NumBlocks,",
            "    .param .u32 p_M, .param .u32 p_StartPos",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=8320)

        self.emit("    ld.param.u64 %rd_Q, [p_IdxQ]; ld.param.u64 %rd_K, [p_IdxKComp];")
        self.emit("    ld.param.u64 %rd_TB, [p_TopkBlocks]; ld.param.u64 %rd_NB, [p_NumBlocks];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_sp0, [p_StartPos];")
        self.emit("    mov.u32 %r_m, %ctaid.x; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_m, %r_M; @%p_oob bra {l_ex};")
        self.emit("    add.u32 %r_n, %r_sp0, %r_m; add.u32 %r_n, %r_n, 1; shr.u32 %r_nf, %r_n, 2;")
        self.emit("    mul.wide.u32 %rd_m2, %r_m, 2; add.u64 %rd_nbp, %rd_NB, %rd_m2;")
        l_go = self.lbl("go")
        self.emit(f"    setp.gt.u32 %p_sp, %r_nf, 512; @%p_sp bra {l_go};")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0; @%p_t0 st.global.u16 [%rd_nbp], 0;")
        self.emit(f"    bra {l_ex};")

        self.emit(f"{l_go}:")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mov.u32 %r_sbase, smem;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0; setp.eq.u32 %p_l0, %r_lane, 0;")
        self.emit("    shl.b32 %r_to8, %r_tid, 3; add.u32 %r_kp0, %r_sbase, %r_to8;")
        self.emit("    shl.b32 %r_to4, %r_tid, 2; add.u32 %r_ip0, %r_sbase, %r_to4;")
        self.emit("    mov.u64 %rd_z, 0;")

        # Precompute lane/warp bit-mask predicates for warp-shuffle bitonic sorts
        for bit in (1, 2, 4, 8, 16):
            self.emit(f"    and.b32 %r_t, %r_lane, {bit}; setp.ne.u32 %p_hj{bit}, %r_t, 0;")
        for bit in (1, 2, 4):
            self.emit(f"    and.b32 %r_t, %r_wid, {bit}; setp.ne.u32 %p_w{bit}, %r_t, 0;")

        # Load Q[m, 0..3, lane*4..+3] into 16 FP32 regs
        self.emit("    mul.wide.u32 %rd_qm, %r_m, 1024; mul.wide.u32 %rd_lo, %r_lane, 8; add.u64 %rd_qp, %rd_Q, %rd_qm; add.u64 %rd_qp, %rd_qp, %rd_lo;")
        for h in range(4):
            self.emit(f"    ld.global.ca.v2.u32 {{%r_q0, %r_q1}}, [%rd_qp+{h*256}];")
            self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_q0; cvt.f32.f16 %f_q_{h}_0, %h_0; cvt.f32.f16 %f_q_{h}_1, %h_1;")
            self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_q1; cvt.f32.f16 %f_q_{h}_2, %h_0; cvt.f32.f16 %f_q_{h}_3, %h_1;")

        # ---------- Initial batch: score blocks 0..511 (guaranteed < nf since nf > 512) ----------
        self.emit(f"    @%p_t0 st.shared.u32 [%r_sbase+{sm_cc}], 0;")
        self.emit("    mov.u32 %r_bi, 0;")
        l_i0 = self.lbl("i0")
        l_i0d = self.lbl("i0d")
        l_i0s = self.lbl("i0s")
        self.emit(f"{l_i0}: setp.ge.u32 %p_d, %r_bi, 64; @%p_d bra {l_i0d};")
        self.emit("    shl.b32 %r_b, %r_bi, 3; add.u32 %r_b, %r_b, %r_wid;")
        _emit_idx_score_block(self, "%r_b")
        self.emit(f"    @!%p_l0 bra {l_i0s};")
        self.emit("    shl.b32 %r_so, %r_b, 3; add.u32 %r_sp, %r_sbase, %r_so; st.shared.u64 [%r_sp], %rd_key;")
        self.emit(f"{l_i0s}: add.u32 %r_bi, %r_bi, 1; bra {l_i0};")
        self.emit(f"{l_i0d}: bar.sync 0;")

        # Sort sm_key[0..511] DESCENDING in place; load 512th-best threshold tau
        _emit_bitonic_sort_512_u64(self, 0, descending=True, keep_in_regs=False)
        self.emit("    ld.shared.u64 %rd_tau, [%r_sbase+4088];")

        # ---------- Streaming batches: 256 blocks at a time for b in [512, nf) ----------
        # Invariant at loop head: 0 <= cand_cnt <= 256, so +256 stays <= 512.
        self.emit("    mov.u32 %r_b0, 512;")
        l_bl = self.lbl("bl")
        l_bd = self.lbl("bd")
        l_sl = self.lbl("sl")
        l_sd = self.lbl("sd")
        l_sk = self.lbl("sk")
        l_nofl = self.lbl("nofl")
        self.emit(f"{l_bl}: setp.ge.u32 %p_d, %r_b0, %r_nf; @%p_d bra {l_bd};")
        self.emit("    mov.u32 %r_bi, 0;")
        self.emit(f"{l_sl}: setp.ge.u32 %p_d, %r_bi, 32; @%p_d bra {l_sd};")
        self.emit("    shl.b32 %r_loc, %r_bi, 3; add.u32 %r_loc, %r_loc, %r_wid; add.u32 %r_b, %r_b0, %r_loc;")
        # Warp-uniform guard (all 32 lanes share wid) so shfl.sync.bfly stays fully converged
        self.emit(f"    setp.ge.u32 %p_bo, %r_b, %r_nf; @%p_bo bra {l_sd};")
        _emit_idx_score_block(self, "%r_b")
        self.emit(f"    setp.gt.u64 %p_kp, %rd_key, %rd_tau; and.pred %p_kp, %p_kp, %p_l0; @!%p_kp bra {l_sk};")
        self.emit(f"    atom.shared.add.u32 %r_pos, [%r_sbase+{sm_cc}], 1;")
        self.emit("    shl.b32 %r_so, %r_pos, 3; add.u32 %r_sp, %r_sbase, %r_so; st.shared.u64 [%r_sp+4096], %rd_key;")
        self.emit(f"{l_sk}: add.u32 %r_bi, %r_bi, 1; bra {l_sl};")

        # Double barrier ensures all 256 threads observe the identical cand_cnt before any warp mutates it
        self.emit(f"{l_sd}: bar.sync 0; ld.shared.u32 %r_cc, [%r_sbase+{sm_cc}]; bar.sync 0;")
        self.emit("    add.u32 %r_bnext, %r_b0, 256;")
        self.emit("    setp.gt.u32 %p_fl, %r_cc, 256;")
        self.emit("    setp.ge.u32 %p_last, %r_bnext, %r_nf; setp.gt.and.u32 %p_last, %r_cc, 0, %p_last;")
        self.emit(f"    or.pred %p_fl, %p_fl, %p_last; @!%p_fl bra {l_nofl};")

        # Flush: reset cand_cnt, zero-pad sm_cand[cc..511] (all valid keys are >= 0x80000000_00000001)
        self.emit(f"    @%p_t0 st.shared.u32 [%r_sbase+{sm_cc}], 0;")
        self.emit("    setp.ge.u32 %p_z0, %r_tid, %r_cc; @%p_z0 st.shared.u64 [%r_kp0+4096], %rd_z;")
        self.emit("    add.u32 %r_t256, %r_tid, 256; setp.ge.u32 %p_z1, %r_t256, %r_cc; @%p_z1 st.shared.u64 [%r_kp0+6144], %rd_z;")
        self.emit("    bar.sync 0;")

        # Sort sm_cand[0..511] ASCENDING; keep sorted pair in regs to fuse j=512 split step
        _emit_bitonic_sort_512_u64(self, 4096, descending=False, keep_in_regs=True)

        # Fused j=512 descending Batcher split: keep only max half in sm_key[0..511]
        self.emit("    mov.b64 %rd_c0, {%r_klo0, %r_khi0}; mov.b64 %rd_c1, {%r_klo1, %r_khi1};")
        self.emit("    ld.shared.u64 %rd_a, [%r_kp0]; ld.shared.u64 %rd_b, [%r_kp0+2048];")
        self.emit("    max.u64 %rd_a, %rd_a, %rd_c0; max.u64 %rd_b, %rd_b, %rd_c1;")
        self.emit("    st.shared.u64 [%r_kp0], %rd_a; st.shared.u64 [%r_kp0+2048], %rd_b; bar.sync 0;")

        # Finish descending bitonic merge on sm_key[0..511] (j = 256, 128, 64, 32 in SMEM; 16..1 in warp)
        for j in (256, 128, 64, 32):
            _emit_smem_cex_512(self, 0, 512, j, descending=True, is_u64=True)
        _emit_warp_u64_load_pair(self, 0)
        for jw in (16, 8, 4, 2, 1):
            _emit_warp_u64_cex(self, "%r_klo0", "%r_khi0", jw, False)
            _emit_warp_u64_cex(self, "%r_klo1", "%r_khi1", jw, False)
        _emit_warp_u64_store_pair(self, 0)
        self.emit("    bar.sync 0;")
        self.emit("    ld.shared.u64 %rd_tau, [%r_sbase+4088];")

        self.emit(f"{l_nofl}: mov.u32 %r_b0, %r_bnext; bra {l_bl};")
        self.emit(f"{l_bd}:")

        # ---------- Extract 512 winning block IDs & sort ASCENDING (warp-shuffle + SMEM) ----------
        self.emit("    ld.shared.u64 %rd_a, [%r_kp0]; ld.shared.u64 %rd_b, [%r_kp0+2048];")
        self.emit("    cvt.u32.u64 %r_id0, %rd_a; not.b32 %r_id0, %r_id0; cvt.u32.u64 %r_id1, %rd_b; not.b32 %r_id1, %r_id1;")
        self.emit("    bar.sync 0;")

        # Phase 1: k = 2..32 in registers (0 barriers, 0 SMEM)
        for k in (2, 4, 8, 16, 32):
            d0 = _warp_dir_spec(k, 0, descending=False)
            d1 = _warp_dir_spec(k, 1, descending=False)
            j = k // 2
            while j >= 1:
                _emit_warp_u32_cex(self, "%r_id0", j, d0)
                _emit_warp_u32_cex(self, "%r_id1", j, d1)
                j //= 2
        self.emit("    st.shared.u32 [%r_ip0], %r_id0; st.shared.u32 [%r_ip0+1024], %r_id1; bar.sync 0;")

        # Phase 2: k = 64, 128, 256, 512 (skip final SMEM store on k=512; write straight to global)
        for k in (64, 128, 256, 512):
            j = k // 2
            while j >= 32:
                _emit_smem_cex_512(self, 0, k, j, descending=False, is_u64=False)
                j //= 2
            self.emit("    ld.shared.u32 %r_id0, [%r_ip0]; ld.shared.u32 %r_id1, [%r_ip0+1024];")
            d0 = _warp_dir_spec(k, 0, descending=False)
            d1 = _warp_dir_spec(k, 1, descending=False)
            for jw in (16, 8, 4, 2, 1):
                _emit_warp_u32_cex(self, "%r_id0", jw, d0)
                _emit_warp_u32_cex(self, "%r_id1", jw, d1)
            if k < 512:
                self.emit("    st.shared.u32 [%r_ip0], %r_id0; st.shared.u32 [%r_ip0+1024], %r_id1; bar.sync 0;")

        self.emit("    mul.wide.u32 %rd_o, %r_m, 1024; mul.wide.u32 %rd_t2, %r_tid, 2; add.u64 %rd_p, %rd_TB, %rd_o; add.u64 %rd_p, %rd_p, %rd_t2;")
        self.emit("    st.global.u16 [%rd_p], %r_id0; st.global.u16 [%rd_p+512], %r_id1;")
        self.emit("    @%p_t0 st.global.u16 [%rd_nbp], 512;")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()
