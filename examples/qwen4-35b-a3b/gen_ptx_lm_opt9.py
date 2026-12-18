"""Opt-9 deterministic SM86 PTX kernels for the Qwen4-35B-A3B LM head.

Exports ``LmOpt9Mixin`` with ``emit_all_lm_opt9(self)`` (plus optional
``emit_dflash_lm_opt9(self)`` and ``emit_batch_lm_opt9(self)`` subsets) for
composition into ``PTXBuilder`` in ``gen_ptx_batch_sm86.py``. Standalone-
importable via both ``importlib.util.spec_from_file_location`` and
``runpy.run_path`` with zero external or circular imports. Requires only
``begin_kernel``, ``emit``, ``end_kernel``, and ``lbl`` on ``self``.

All kernels target SM 8.6 (PTX 8.0) with:
  * matching ``.reqntid``,
  * static ``.shared .align 16 .b8 smem[N]`` (``N <= 48000``),
  * zero ``.extern``,
  * zero floating-point atomics or reductions (``atom.*add.f32`` / ``red.*``),
  * integer atomics only where the result is order-independent (``SurvList``
    append, monotonic lower-bound ``ord_tau`` raise, and exact ``BestKey``
    unsigned-64 max), guaranteeing 100% deterministic outputs,
  * modest register footprints with no aggressive ``.maxnreg`` caps (zero spills).

Layouts and encodings
---------------------
LM4_SPLIT (existing, from ``pack_weights.py``):
  * ``u = q + 128`` in ``[0..255]``, ``hi4 = (u >> 4) & 15``, ``lo4 = u & 15``.
  * ``Hi4``, ``Lo4``: ``[NT, 16, 32, 4] u32`` (8,192 B/nt, 512 B/kt, 16 B/lane).
  * ``S``: ``[NT, 16, 8] u16`` BF16 (256 B/nt, 16 B/kt, 2 B/row).
  * ``RL2_4``: ``[N] f32`` residual norm ``||((lo4 - 7.5) * s)||_2``.

LM2_SPLIT (lossless 2+2 bit-split of ``Hi4``, exact half per buffer):
  * For each ``hi4`` word pair ``(w_even, w_odd)`` (``(w0, w1)`` and ``(w2, w3)``):
      ``h = ((w_even >> 2) & 0x33333333) | (w_odd & 0xCCCCCCCC)``
      ``m = (w_even & 0x33333333)        | ((w_odd & 0x33333333) << 2)``
  * Exact inverse (2 instructions per word via ``lop3``):
      ``w_even = ((h << 2) & 0xCCCCCCCC) | (m & 0x33333333)``
      ``w_odd  = (h & 0xCCCCCCCC)        | ((m >> 2) & 0x33333333)``
  * ``Hi2``, ``Mid2``: ``[NT, 16, 32, 2] u32`` (4,096 B/nt, 256 B/kt, 8 B/lane;
    127,139,840 B total for ``NT = 31,040``).
  * For MMA slice ``k in 0..7``: word index ``k >> 2``, base shift
    ``2 * ((k >> 1) & 1) + 8 * (k & 1)``, ``b0`` at ``base``, ``b1`` at
    ``base + 4``, masked with ``0x00030003`` (direct 3-instruction unpack, zero
    intermediate expansion).
  * Decomposition: ``u - 128 = (64*hi2 - 96.5) + (16*mid2 - 24.0) + (lo4 - 7.5)``
    with 6-bit residual ``r6 = 16*mid2 + lo4 - 31.5`` (``|r6| >= 0.5``).
  * ``RL2_6``: ``[N] f32`` strictly outward-rounded upward upper bound
    ``>= ||r6 * s||_2`` (exact ``u32`` sum of ``(2*r6)^2`` per K=128 group,
    followed by ``.rp`` accumulation, ``sqrt.rp.f32``, ``* 0.5``, and
    ``* 1.0001f`` rounded up).

BestKey (``[M] u64``, exact scores only):
  * High 32 bits: monotonic IEEE-754 ordered ``u32`` of canonicalized FP32
    score (``score + 0.0f``, ``bits ^ ((i32(bits) >> 31) | 0x80000000)``).
  * Low 32 bits: ``~tok_id`` (lowest token ID wins ties under ``atom.max.u64``).
  * Sentinel ``0`` indicates no finite score yet.

Tau (``[M] u64``, matching the 8-byte stride of ``db_lm_tau``):
  * ``+0`` (``f32``): exact seed logit (or ``-inf`` if seed logit is NaN).
  * ``+4`` (``u32``): monotonic ordered-``u32`` lower bound ``ord_tau``
    (initialized from the seed logit; raised via ``atom.global.max.u32`` only
    from strict outward-rounded-downward ``.rm`` lower bounds ``lb <= exact``).

SurvList (``[Cap] u32``):
  * Entry ``(m << 20) | row_id`` (requires ``m < 4096``, ``row_id < 248320``).

Exactness:
  * ``lm_head_seed_exact_m16``, ``lm_head_hi2_refine_list`` (stage 2), and
    ``lm_head_hi2_fallback_cond_m16`` all evaluate exact ``W8_G128`` logits in
    the identical FP32 bit-reversed pairwise order as ``lm_head_full_logits_f32``
    and ``lm_head_rescore_exact_m1``, and keep ``BestKey`` strictly exact-only.
  * ``lm_head_hi2_screen_scan_m16`` uses ``.rp``-rounded Cauchy-Schwarz upper
    bounds so no true winner (or tie) can ever be pruned. If ``SurvCnt > Cap``,
    each row with a dropped survivor sets ``OvfFlags[m] = 1``, and
    ``lm_head_hi2_fallback_cond_m16`` rescans only those rows across the full
    vocabulary (and exits immediately when ``SurvCnt <= Cap``).
"""

from __future__ import annotations

LM_OPT9_VOCAB = 248320
LM_OPT9_VOCAB_NT = LM_OPT9_VOCAB // 8  # 31040
LM_OPT9_K = 2048
LM_OPT9_KT = 16
LM_OPT9_DF_TOPK_K = 16
LM_OPT9_DF_MAX_M = 8

LM_OPT9_PACK_SHORT_BLOCK = 128
LM_OPT9_DF_SHORT_CTAS = 164
LM_OPT9_DF_SHORT_BLOCK = 128
LM_OPT9_PACK_HI2_CTAS = 656
LM_OPT9_PACK_HI2_BLOCK = 128
LM_OPT9_SEED_BLOCK = 256
LM_OPT9_SCREEN_CTAS = 656
LM_OPT9_SCREEN_BLOCK = 128
LM_OPT9_REFINE_CTAS = 164
LM_OPT9_REFINE_BLOCK = 256
LM_OPT9_FALLBACK_CTAS = 656
LM_OPT9_FALLBACK_BLOCK = 128

LM_OPT9_DF_SHORT_SMEM = 33280   # 8*2048*2 (X) + 8*16*4 (SumX)
LM_OPT9_SEED_SMEM = 4128        # 2048*2 (X) + 8*4 (warp sq)
LM_OPT9_SCREEN_SMEM = 9216      # 2*16*128*2 (swizzled X) + 16*16*4 (SumX)
LM_OPT9_FALLBACK_SMEM = 16464   # 16*4 (act) + 4 (n_act) + 12 (pad) + 4*2048*2 (X)

# IEEE-754 FP32 hex constants (exact unless marked "_UP", which are rounded toward +inf).
_F32_ZERO = "0f00000000"        # 0.0
_F32_HALF = "0f3F000000"        # 0.5
_F32_16 = "0f41800000"          # 16.0
_F32_64 = "0f42800000"          # 64.0
_F32_NEG24 = "0fC1C00000"       # -24.0
_F32_NEG96P5 = "0fC2C10000"     # -96.5
_F32_NEG120P5 = "0fC2F10000"    # -120.5
_F32_NINF = "0fFF800000"        # -inf
_F32_1P0001_UP = "0f3F800347"   # >= 1.0001
_F32_1P004_UP = "0f3F808313"    # >= 1.004
_F32_1P005_UP = "0f3F80A3D8"    # >= 1.005
_F32_0P002_UP = "0f3B03126F"    # >= 0.002
_F32_0P001_UP = "0f3A83126F"    # >= 0.001

_ORD_NINF = "0x007FFFFF"        # ordered-u32 encoding of -inf

LM_OPT9_KERNELS = (
    "pack_lm_shortlist_from_hi4",
    "df_lm_screen_m7_shortlist_topk16",
    "pack_lm_hi2_mid2_from_hi4",
    "lm_head_seed_exact_m16",
    "lm_head_hi2_screen_scan_m16",
    "lm_head_hi2_refine_list",
    "lm_head_hi2_fallback_cond_m16",
)


class LmOpt9Mixin:
    """Mixin adding shortlist DFlash2 screen and exact seeded hi2 LM-head kernels."""

    def emit_dflash_lm_opt9(self):
        self.emit_pack_lm_shortlist_from_hi4()
        self.emit_df_lm_screen_m7_shortlist_topk16()

    def emit_batch_lm_opt9(self):
        self.emit_pack_lm_hi2_mid2_from_hi4()
        self.emit_lm_head_seed_exact_m16()
        self.emit_lm_head_hi2_screen_scan_m16()
        self.emit_lm_head_hi2_refine_list()
        self.emit_lm_head_hi2_fallback_cond_m16()

    def emit_all_lm_opt9(self):
        self.emit_dflash_lm_opt9()
        self.emit_batch_lm_opt9()

    # ------------------------------------------------------------------
    # Shared PTX emitter helpers (isolated register prefixes per helper)
    # ------------------------------------------------------------------
    def _lo9_begin(self, name: str, ptrs: str, ints: str = "", *, threads: int, smem: int = 0):
        args = [(a, "u64") for a in ptrs.split()] + [(a, "u32") for a in ints.split()]
        params = ",\n".join(f"    .param .{ty} p_{a}" for a, ty in args)
        header = [f".visible .entry {name}(", params, ")", f".reqntid {threads}, 1, 1", "{"]
        self.begin_kernel(header, smem_bytes=smem)

    def _lo9_lanes(self):
        e = self.emit
        e("    mov.u32 %r_tid, %tid.x; mov.u32 %r_bx, %ctaid.x;")
        e("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")

    def _lo9_sm(self):
        e = self.emit
        e("    cvta.shared.u64 %rd_smg, smem; cvta.to.shared.u64 %rd_smb, %rd_smg;")
        e("    cvt.u32.u64 %r_sm, %rd_smb;")

    def _lo9_f32_to_ord(self, f_src: str, r_dst: str):
        """Canonicalize -0.0 -> +0.0 and encode numeric FP32 to monotonic u32."""
        e = self.emit
        e(f"    add.rn.f32 %f_fo_c, {f_src}, {_F32_ZERO}; mov.b32 %r_fo_b, %f_fo_c;")
        e("    shr.s32 %r_fo_s, %r_fo_b, 31; or.b32 %r_fo_s, %r_fo_s, 0x80000000;")
        e(f"    xor.b32 {r_dst}, %r_fo_b, %r_fo_s;")

    def _lo9_ord_to_f32(self, r_src: str, f_dst: str):
        """Decode monotonic u32 (clamped to [-inf, +inf]) back to IEEE-754 FP32."""
        e = self.emit
        e(f"    max.u32 %r_of_o, {r_src}, {_ORD_NINF}; min.u32 %r_of_o, %r_of_o, 0xFF800000;")
        e("    shr.u32 %r_of_s, %r_of_o, 31; sub.u32 %r_of_s, %r_of_s, 1;")
        e("    or.b32 %r_of_s, %r_of_s, 0x80000000; xor.b32 %r_of_b, %r_of_o, %r_of_s;")
        e(f"    mov.b32 {f_dst}, %r_of_b;")

    def _lo9_emit_delta(self, f_rl: str, f_hn: str, f_av: str, mul_hex: str, f_del: str):
        """Outward-rounded upward Cauchy-Schwarz + FP rounding slack."""
        e = self.emit
        e(f"    mul.rp.f32 %f_dl_r, {f_rl}, {f_hn};")
        e(f"    abs.f32 %f_dl_a, {f_av};")
        e("    add.rp.f32 %f_dl_m, %f_dl_a, %f_dl_r;")
        e(f"    mul.rp.f32 {f_del}, %f_dl_r, {mul_hex};")
        e(f"    fma.rp.f32 {f_del}, %f_dl_m, {_F32_0P001_UP}, {f_del};")
        e(f"    add.rp.f32 {f_del}, {f_del}, {_F32_0P002_UP};")

    def _lo9_emit_u8_dot_4w(self, x_base: str, x_step_off: int, f_gs: str, smem_x: bool):
        """Accumulate 32 exact (u8 - 128) * x_f16 FMAs for one lane of one K=128 group."""
        e = self.emit
        ld_op = "ld.shared.u32" if smem_x else "ld.global.ca.u32"
        for g in range(4):
            e(f"    shl.b32 %r_ex_t, %r_ex_h{g}, 4;")
            e(f"    lop3.b32 %r_ex_e, %r_ex_t, %r_ex_l{g}, 0x0F0F0F0F, 0xD8;")
            e(f"    shr.u32 %r_ex_t, %r_ex_l{g}, 4;")
            e(f"    lop3.b32 %r_ex_o, %r_ex_h{g}, %r_ex_t, 0x0F0F0F0F, 0xD8;")
            for q in range(4):
                src = "%r_ex_o" if (q & 1) else "%r_ex_e"
                b = q >> 1
                off = x_step_off + g * 64 + q * 16
                addr = x_base if off == 0 else f"{x_base}+{off}"
                e(f"    {ld_op} %r_ex_rx, [{addr}]; mov.b32 {{%h_ex_0, %h_ex_1}}, %r_ex_rx;")
                for byte, hreg in ((b, "%h_ex_0"), (b + 2, "%h_ex_1")):
                    e(f"    prmt.b32 %r_ex_t, {src}, 0x4B000000, 0x{0x7440 | byte:04X};")
                    e("    mov.b32 %f_ex_q, %r_ex_t; sub.rn.f32 %f_ex_q, %f_ex_q, 0f4B000080;")
                    e(f"    cvt.f32.f16 %f_ex_x, {hreg}; fma.rn.f32 {f_gs}, %f_ex_q, %f_ex_x, {f_gs};")

    def _lo9_emit_hi2_mma_slice(self, w0: str, w1: str, k: int, c_pref: str):
        """Unpack two f16x2 B-fragments from LM2_SPLIT pair and run m16n8k16 MMA."""
        e = self.emit
        wr = w0 if k < 4 else w1
        sh0 = 2 * ((k >> 1) & 1) + 8 * (k & 1)
        sh1 = sh0 + 4
        if sh0 == 0:
            e(f"    lop3.b32 %r_b0, {wr}, %r_msk3, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6400;")
        else:
            e(f"    shr.u32 %r_bt, {wr}, {sh0}; lop3.b32 %r_b0, %r_bt, %r_msk3, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6400;")
        e(f"    shr.u32 %r_bt, {wr}, {sh1}; lop3.b32 %r_b1, %r_bt, %r_msk3, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6400;")
        e(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
            f" {{%{c_pref}0, %{c_pref}1, %{c_pref}2, %{c_pref}3}},"
            " {%r_a0, %r_a1, %r_a2, %r_a3},"
            " {%r_b0, %r_b1},"
            f" {{%{c_pref}0, %{c_pref}1, %{c_pref}2, %{c_pref}3}};"
        )

    def _lo9_emit_hi2_scale(self, s_reg: str, c_pref: str, acc_pref: str):
        """Apply (64 * c - 96.5 * sx) * s for one 8-col MMA tile."""
        e = self.emit
        e(f"    shl.b32 %r_bt, {s_reg}, 16; mov.b32 %f_sc0, %r_bt;")
        e(f"    and.b32 %r_bt, {s_reg}, 0xFFFF0000; mov.b32 %f_sc1, %r_bt;")
        for row in (0, 1):
            for j in (0, 1):
                idx = row * 2 + j
                e(f"    fma.rn.f32 %{c_pref}{idx}, %{c_pref}{idx}, {_F32_64}, %f_bias{row};")
                e(f"    fma.rn.f32 %{acc_pref}{idx}, %{c_pref}{idx}, %f_sc{j}, %{acc_pref}{idx};")

    # ------------------------------------------------------------------
    # 1. pack_lm_shortlist_from_hi4
    #    Grid = (ceil(NTShort / 4), 1, 1) [any G >= 1], Block = (128, 1, 1), SMEM = 0 B
    #    Params: (p_Hi4, p_S, p_ShortIds, p_ShortHi4, p_ShortS, p_KShort, p_NTShort)
    # ------------------------------------------------------------------
    def emit_pack_lm_shortlist_from_hi4(self):
        self._lo9_begin(
            "pack_lm_shortlist_from_hi4",
            "Hi4 S ShortIds ShortHi4 ShortS",
            "KShort NTShort",
            threads=LM_OPT9_PACK_SHORT_BLOCK,
        )
        e = self.emit
        self._lo9_lanes()
        e("    ld.param.u32 %r_KS, [p_KShort]; ld.param.u32 %r_NT, [p_NTShort];")
        e(f"    min.u32 %r_KS, %r_KS, {LM_OPT9_VOCAB}; min.u32 %r_NT, %r_NT, {LM_OPT9_VOCAB_NT};")
        e("    setp.eq.u32 %p_empty, %r_NT, 0; @%p_empty ret;")
        e("    ld.param.u64 %rd_Hi4, [p_Hi4]; ld.param.u64 %rd_S, [p_S];")
        e("    ld.param.u64 %rd_Ids, [p_ShortIds]; ld.param.u64 %rd_SHi4, [p_ShortHi4]; ld.param.u64 %rd_SS, [p_ShortS];")
        e("    mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 2;")
        e("    mad.lo.u32 %r_dnt, %r_bx, 4, %r_wid;")
        e("    mul.wide.u32 %rd_dlw, %r_lane, 16; mul.wide.u32 %rd_dgs, %r_gid, 2;")
        e("    setp.eq.u32 %p_t40, %r_tid4, 0;")

        l_tile = self.lbl("ps_tl")
        l_k = self.lbl("ps_kl")
        e(f"{l_tile}:")
        e("    setp.ge.u32 %p_done, %r_dnt, %r_NT; @%p_done ret;")
        e("    mad.lo.u32 %r_cr, %r_dnt, 8, %r_gid;")
        e("    setp.lt.u32 %p_ok, %r_cr, %r_KS;")
        e("    mov.u32 %r_or, 0;")
        e("    mad.wide.u32 %rd_ip, %r_cr, 4, %rd_Ids;")
        e("    @%p_ok ld.global.ca.u32 %r_or, [%rd_ip];")
        e(f"    setp.lt.and.u32 %p_ok, %r_or, {LM_OPT9_VOCAB}, %p_ok;")
        e("    and.pred %p_sok, %p_ok, %p_t40;")
        e("    shr.u32 %r_snt, %r_or, 3; and.b32 %r_sg, %r_or, 7;")
        e("    mad.lo.u32 %r_sl, %r_sg, 4, %r_tid4;")
        e("    mad.wide.u32 %rd_sw, %r_snt, 8192, %rd_Hi4; mad.wide.u32 %rd_sw, %r_sl, 16, %rd_sw;")
        e("    mad.wide.u32 %rd_dw, %r_dnt, 8192, %rd_SHi4; add.u64 %rd_dw, %rd_dw, %rd_dlw;")
        e("    mad.wide.u32 %rd_ss, %r_snt, 256, %rd_S; mad.wide.u32 %rd_ss, %r_sg, 2, %rd_ss;")
        e("    mad.wide.u32 %rd_ds, %r_dnt, 256, %rd_SS; add.u64 %rd_ds, %rd_ds, %rd_dgs;")
        e("    mov.u32 %r_kt, 0;")
        e(f"{l_k}:")
        e("    mov.u32 %r_w0, 0; mov.u32 %r_w1, 0; mov.u32 %r_w2, 0; mov.u32 %r_w3, 0;")
        e("    @%p_ok ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_sw];")
        e("    st.global.cs.v4.u32 [%rd_dw], {%r_w0, %r_w1, %r_w2, %r_w3};")
        e("    mov.u32 %r_sv, 0;")
        e("    @%p_sok ld.global.cs.u16 %r_sv, [%rd_ss];")
        e("    cvt.u16.u32 %h_sv, %r_sv;")
        e("    @%p_t40 st.global.u16 [%rd_ds], %h_sv;")
        e("    add.u64 %rd_sw, %rd_sw, 512; add.u64 %rd_dw, %rd_dw, 512;")
        e("    add.u64 %rd_ss, %rd_ss, 16; add.u64 %rd_ds, %rd_ds, 16;")
        e(f"    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, {LM_OPT9_KT}; @%p_more bra {l_k};")
        e(f"    add.u32 %r_dnt, %r_dnt, %r_stride; bra {l_tile};")
        self.end_kernel()

    # ------------------------------------------------------------------
    # 2. df_lm_screen_m7_shortlist_topk16
    #    Grid = (G, 1, 1) [1 <= G <= 656, default 164], Block = (128, 1, 1), SMEM = 33,280 B
    #    Params: (p_ShortHi4, p_ShortS, p_ShortIds, p_X, p_SumX,
    #             p_OutVals, p_OutIds, p_M, p_KShort, p_NTShort)
    #    Note: p_ShortIds[0..KShort-1] must hold distinct vocab IDs in 0..248319.
    #          Plugs directly into df_topk16_merge_any -> df_rescore_topk16_from_vals.
    # ------------------------------------------------------------------
    def emit_df_lm_screen_m7_shortlist_topk16(self):
        self._lo9_begin(
            "df_lm_screen_m7_shortlist_topk16",
            "ShortHi4 ShortS ShortIds X SumX OutVals OutIds",
            "M KShort NTShort",
            threads=LM_OPT9_DF_SHORT_BLOCK,
            smem=LM_OPT9_DF_SHORT_SMEM,
        )
        e = self.emit
        l_tiles = self.lbl("dfs_tl")
        l_kloop = self.lbl("dfs_kl")
        l_kdone = self.lbl("dfs_kd")
        l_cloop = self.lbl("dfs_cl")
        l_cskip = self.lbl("dfs_cs")
        l_ins_done = self.lbl("dfs_id")
        l_done = self.lbl("dfs_dn")
        l_mloop = self.lbl("dfs_ml")
        l_mk = self.lbl("dfs_mk")
        l_mnext = self.lbl("dfs_mn")

        e("    ld.param.u32 %r_M, [p_M];")
        e("    setp.eq.u32 %p_m0, %r_M, 0; @%p_m0 ret;")
        e(f"    min.u32 %r_M, %r_M, {LM_OPT9_DF_MAX_M};")
        e("    ld.param.u32 %r_KS, [p_KShort]; ld.param.u32 %r_NT, [p_NTShort];")
        e(f"    min.u32 %r_KS, %r_KS, {LM_OPT9_VOCAB}; min.u32 %r_NT, %r_NT, {LM_OPT9_VOCAB_NT};")
        e("    shl.b32 %r_nt_rows, %r_NT, 3; min.u32 %r_KS, %r_KS, %r_nt_rows;")
        e("    add.u32 %r_need_nt, %r_KS, 7; shr.u32 %r_need_nt, %r_need_nt, 3;")
        e("    min.u32 %r_NT, %r_NT, %r_need_nt;")

        e("    ld.param.u64 %rd_Hi4, [p_ShortHi4]; ld.param.u64 %rd_S, [p_ShortS];")
        e("    ld.param.u64 %rd_Ids, [p_ShortIds]; ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_SX, [p_SumX];")
        self._lo9_lanes()
        self._lo9_sm()
        e("    mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 2;")

        # Stage X[0..M-1, 0..2047] f16 into smem[0..32767] as [kt, vec, m, 16 B].
        e("    shr.u32 %r_m, %r_tid, 4; and.b32 %r_vec, %r_tid, 15;")
        e("    setp.lt.u32 %p_valid, %r_m, %r_M;")
        e("    selp.u32 %r_bytes, 16, 0, %p_valid; selp.u32 %r_msrc, %r_m, 0, %p_valid;")
        e("    mad.lo.u32 %r_idx, %r_msrc, 256, %r_vec; mad.wide.u32 %rd_src, %r_idx, 16, %rd_X;")
        e("    mad.lo.u32 %r_v, %r_vec, 8, %r_m; mad.lo.u32 %r_dst, %r_v, 16, %r_sm;")
        for k in range(LM_OPT9_KT):
            doff, soff = 2048 * k, 256 * k
            d_a = "%r_dst" if doff == 0 else f"%r_dst+{doff}"
            s_a = "%rd_src" if soff == 0 else f"%rd_src+{soff}"
            e(f"    cp.async.ca.shared.global [{d_a}], [{s_a}], 16, %r_bytes;")
            if k % 8 == 7:
                e("    cp.async.commit_group;")

        # Stage SumX[0..M-1, 0..15] f32 into smem[32768..33279] as [kt, m].
        e("    mad.wide.u32 %rd_p, %r_tid, 4, %rd_SX;")
        e(f"    mov.f32 %f_sx, {_F32_ZERO}; @%p_valid ld.global.ca.f32 %f_sx, [%rd_p];")
        e("    mad.lo.u32 %r_dst, %r_v, 4, %r_sm; st.shared.f32 [%r_dst+32768], %f_sx;")
        e("    cp.async.wait_group 0; bar.sync 0;")

        # Per-quad 16-slot running top-16 with distinct sentinel IDs 0xFFFFFFF0..0xFFFFFFFF.
        e("    shl.b32 %r_my0, %r_tid4, 2;")
        for j in range(4):
            e(f"    mov.f32 %f_tv{j}, {_F32_NINF}; add.u32 %r_ti{j}, %r_my0, 0xFFFFFFF{j:X};")
        e(f"    mov.f32 %f_minv, {_F32_NINF}; mov.u32 %r_mini, 0xFFFFFFFF; mov.u32 %r_minpos, 15;")

        e("    setp.lt.u32 %p_row, %r_gid, %r_M;")
        e("    mad.lo.u32 %r_nt, %r_bx, 4, %r_wid;")
        e("    mad.wide.u32 %rd_Hi4, %r_lane, 16, %rd_Hi4;")
        e("    mad.wide.u32 %rd_S, %r_tid4, 4, %rd_S;")
        e("    mad.lo.u32 %r_abase, %r_lane, 4, %r_sm; mad.lo.u32 %r_sbase, %r_gid, 4, %r_sm;")
        e("    mov.b32 %r_msk, 0x000F000F; mov.b32 %r_c6400, 0x64006400;")

        e(f"{l_tiles}:")
        e(f"    setp.ge.u32 %p_done, %r_nt, %r_NT; @%p_done bra {l_done};")
        e("    mad.wide.u32 %rd_wp, %r_nt, 8192, %rd_Hi4;")
        e("    mad.wide.u32 %rd_sp, %r_nt, 256, %rd_S;")
        e("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        e("    ld.global.cs.u32 %r_s0, [%rd_sp];")
        e("    mov.u32 %r_kt, 0; mov.u32 %r_ar0, %r_abase; add.u32 %r_sxp, %r_sbase, 32768;")
        e(f"    mov.f32 %f_acc0, {_F32_ZERO}; mov.f32 %f_acc1, {_F32_ZERO};")

        e(f"{l_kloop}:")
        e(f"    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, {LM_OPT9_KT};")
        e("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 16;")
        e("    @%p_more ld.global.cs.v4.u32 {%r_nw0, %r_nw1, %r_nw2, %r_nw3}, [%rd_wp];")
        e("    @%p_more ld.global.cs.u32 %r_ns0, [%rd_sp];")
        e(f"    mov.f32 %f_c0, {_F32_ZERO}; mov.f32 %f_c1, {_F32_ZERO}; mov.f32 %f_c2, {_F32_ZERO}; mov.f32 %f_c3, {_F32_ZERO};")
        for ks in range(8):
            ao = 256 * ks
            a0_a = "%r_ar0" if ao == 0 else f"%r_ar0+{ao}"
            wr = f"%r_w{ks // 2}"
            sh = 8 * (ks % 2)
            e(f"    ld.shared.u32 %r_a0, [{a0_a}]; ld.shared.u32 %r_a2, [%r_ar0+{ao + 128}];")
            if sh == 0:
                e(f"    lop3.b32 %r_b0, {wr}, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6400;")
            else:
                e(f"    shr.u32 %r_bits, {wr}, {sh}; lop3.b32 %r_b0, %r_bits, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6400;")
            e(f"    shr.u32 %r_bits, {wr}, {sh + 4}; lop3.b32 %r_b1, %r_bits, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6400;")
            e(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                " {%f_c0, %f_c1, %f_c2, %f_c3}, {%r_a0, %r_a0, %r_a2, %r_a2},"
                " {%r_b0, %r_b1}, {%f_c0, %f_c1, %f_c2, %f_c3};"
            )
        e("    shl.b32 %r_t0, %r_s0, 16; mov.b32 %f_sc0, %r_t0;")
        e("    and.b32 %r_t1, %r_s0, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
        e(f"    ld.shared.f32 %f_sx, [%r_sxp]; mul.rn.f32 %f_bias, %f_sx, {_F32_NEG120P5};")
        e(f"    fma.rn.f32 %f_c0, %f_c0, {_F32_16}, %f_bias; fma.rn.f32 %f_c1, %f_c1, {_F32_16}, %f_bias;")
        e("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
        e(f"    @!%p_more bra {l_kdone};")
        e("    mov.b32 %r_w0, %r_nw0; mov.b32 %r_w1, %r_nw1; mov.b32 %r_w2, %r_nw2; mov.b32 %r_w3, %r_nw3;")
        e("    mov.b32 %r_s0, %r_ns0; add.u32 %r_ar0, %r_ar0, 2048; add.u32 %r_sxp, %r_sxp, 32;")
        e(f"    bra {l_kloop};")

        e(f"{l_kdone}:")
        # Map compact row index -> original vocab ID (0..248319) so tie-breaks match full screen.
        e("    shl.b32 %r_pair, %r_tid4, 1; mad.lo.u32 %r_cr0, %r_nt, 8, %r_pair;")
        e("    add.u32 %r_cr1, %r_cr0, 1; mad.wide.u32 %rd_idp, %r_cr0, 4, %rd_Ids;")
        for c, cr, acc, fc, rid, off in (
            (0, "%r_cr0", "%f_acc0", "%f_c0", "%r_id0", ""),
            (1, "%r_cr1", "%f_acc1", "%f_c1", "%r_id1", "+4"),
        ):
            e(f"    setp.lt.and.u32 %p_s, {cr}, %r_KS, %p_row; mov.u32 {rid}, 0xFFFFFFFF;")
            e(f"    @%p_s ld.global.ca.u32 {rid}, [%rd_idp{off}];")
            e(f"    setp.lt.and.u32 %p_s, {rid}, {LM_OPT9_VOCAB}, %p_s;")
            e(f"    selp.f32 {fc}, {acc}, {_F32_NINF}, %p_s; selp.u32 {rid}, {rid}, 0xFFFFFFFF, %p_s;")

        # Warp-wide fast threshold skip against each quad's 16th-best entry.
        e("    setp.gt.f32 %p_gt, %f_c0, %f_minv; setp.eq.f32 %p_eq, %f_c0, %f_minv;")
        e("    setp.lt.and.u32 %p_ti, %r_id0, %r_mini, %p_eq; or.pred %p_hit, %p_gt, %p_ti;")
        e("    setp.gt.f32 %p_gt, %f_c1, %f_minv; setp.eq.f32 %p_eq, %f_c1, %f_minv;")
        e("    setp.lt.and.u32 %p_ti, %r_id1, %r_mini, %p_eq; or.pred %p_gt, %p_gt, %p_ti;")
        e("    or.pred %p_hit, %p_hit, %p_gt; vote.sync.any.pred %p_any, %p_hit, 0xffffffff;")
        e(f"    @!%p_any bra {l_ins_done};")

        e("    shl.b32 %r_qbase, %r_gid, 2; mov.u32 %r_cit, 0;")
        e(f"{l_cloop}:")
        e("    and.b32 %r_sl, %r_cit, 3; setp.lt.u32 %p_k0, %r_cit, 4;")
        e("    selp.f32 %f_cs, %f_c0, %f_c1, %p_k0; selp.u32 %r_is, %r_id0, %r_id1, %p_k0;")
        e("    add.u32 %r_src, %r_qbase, %r_sl;")
        e("    shfl.sync.idx.b32 %f_cv, %f_cs, %r_src, 31, 0xffffffff;")
        e("    shfl.sync.idx.b32 %r_ci, %r_is, %r_src, 31, 0xffffffff;")
        e("    setp.gt.f32 %p_gt, %f_cv, %f_minv; setp.eq.f32 %p_eq, %f_cv, %f_minv;")
        e("    setp.lt.and.u32 %p_ti, %r_ci, %r_mini, %p_eq; or.pred %p_ins, %p_gt, %p_ti;")
        e(f"    vote.sync.any.pred %p_any, %p_ins, 0xffffffff; @!%p_any bra {l_cskip};")

        for j in range(4):
            if j == 0:
                e("    setp.eq.and.u32 %p_s, %r_minpos, %r_my0, %p_ins;")
            else:
                e(f"    add.u32 %r_t0, %r_my0, {j}; setp.eq.and.u32 %p_s, %r_minpos, %r_t0, %p_ins;")
            e(f"    selp.f32 %f_tv{j}, %f_cv, %f_tv{j}, %p_s; selp.u32 %r_ti{j}, %r_ci, %r_ti{j}, %p_s;")

        e("    mov.f32 %f_wv, %f_tv0; mov.u32 %r_wi, %r_ti0; mov.u32 %r_wp, %r_my0;")
        for j in (1, 2, 3):
            e(
                f"    add.u32 %r_t0, %r_my0, {j}; setp.lt.f32 %p_gt, %f_tv{j}, %f_wv;"
                f" setp.eq.f32 %p_eq, %f_tv{j}, %f_wv; setp.gt.and.u32 %p_ti, %r_ti{j}, %r_wi, %p_eq;"
                f" or.pred %p_s, %p_gt, %p_ti; selp.f32 %f_wv, %f_tv{j}, %f_wv, %p_s;"
                f" selp.u32 %r_wi, %r_ti{j}, %r_wi, %p_s; selp.u32 %r_wp, %r_t0, %r_wp, %p_s;"
            )
        for off in (1, 2):
            e(
                f"    shfl.sync.bfly.b32 %f_ov, %f_wv, {off}, 31, 0xffffffff;"
                f" shfl.sync.bfly.b32 %r_oi, %r_wi, {off}, 31, 0xffffffff;"
                f" shfl.sync.bfly.b32 %r_op, %r_wp, {off}, 31, 0xffffffff;"
                " setp.lt.f32 %p_gt, %f_ov, %f_wv; setp.eq.f32 %p_eq, %f_ov, %f_wv;"
                " setp.gt.and.u32 %p_ti, %r_oi, %r_wi, %p_eq; or.pred %p_s, %p_gt, %p_ti;"
                " selp.f32 %f_wv, %f_ov, %f_wv, %p_s; selp.u32 %r_wi, %r_oi, %r_wi, %p_s;"
                " selp.u32 %r_wp, %r_op, %r_wp, %p_s;"
            )
        e("    mov.f32 %f_minv, %f_wv; mov.u32 %r_mini, %r_wi; mov.u32 %r_minpos, %r_wp;")
        e(f"{l_cskip}:")
        e(f"    add.u32 %r_cit, %r_cit, 1; setp.lt.u32 %p_cl, %r_cit, 8; @%p_cl bra {l_cloop};")

        e(f"{l_ins_done}:")
        e(f"    add.u32 %r_nt, %r_nt, %r_stride; bra {l_tiles};")

        e(f"{l_done}:")
        e("    bar.sync 0;")
        for j in range(4):
            e(
                f"    setp.ge.u32 %p_s, %r_ti{j}, {LM_OPT9_VOCAB};"
                f" selp.u32 %r_ti{j}, 0xFFFFFFFF, %r_ti{j}, %p_s;"
                f" selp.f32 %f_tv{j}, {_F32_NINF}, %f_tv{j}, %p_s;"
            )
        e("    shl.b32 %r_t0, %r_gid, 8; shl.b32 %r_t1, %r_wid, 6; add.u32 %r_t0, %r_t0, %r_t1;")
        e("    shl.b32 %r_t1, %r_tid4, 4; add.u32 %r_t0, %r_t0, %r_t1; add.u32 %r_t0, %r_t0, %r_sm;")
        e("    st.shared.v4.f32 [%r_t0], {%f_tv0, %f_tv1, %f_tv2, %f_tv3};")
        e("    st.shared.v4.u32 [%r_t0+2048], {%r_ti0, %r_ti1, %r_ti2, %r_ti3};")
        e("    bar.sync 0;")

        e("    ld.param.u64 %rd_OV, [p_OutVals]; ld.param.u64 %rd_OI, [p_OutIds];")
        e("    mov.u32 %r_m, %r_wid;")
        e(f"{l_mloop}:")
        e("    setp.ge.u32 %p_done, %r_m, %r_M; @%p_done ret;")
        e("    shl.b32 %r_t0, %r_m, 8; shl.b32 %r_t1, %r_lane, 2; add.u32 %r_t0, %r_t0, %r_t1;")
        e("    add.u32 %r_t0, %r_t0, %r_sm;")
        e("    ld.shared.f32 %f_tv0, [%r_t0]; ld.shared.u32 %r_ti0, [%r_t0+2048];")
        e("    ld.shared.f32 %f_tv1, [%r_t0+128]; ld.shared.u32 %r_ti1, [%r_t0+2176];")
        e(f"    mov.f32 %f_outv, {_F32_NINF}; mov.u32 %r_outi, 0xFFFFFFFF; mov.u32 %r_k, 0;")
        e(f"{l_mk}:")
        e("    setp.gt.f32 %p_gt, %f_tv1, %f_tv0; setp.eq.f32 %p_eq, %f_tv1, %f_tv0;")
        e("    setp.lt.and.u32 %p_ti, %r_ti1, %r_ti0, %p_eq; or.pred %p_s, %p_gt, %p_ti;")
        e("    selp.f32 %f_bv, %f_tv1, %f_tv0, %p_s; selp.u32 %r_bi, %r_ti1, %r_ti0, %p_s;")
        for off in (16, 8, 4, 2, 1):
            e(
                f"    shfl.sync.bfly.b32 %f_ov, %f_bv, {off}, 31, 0xffffffff;"
                f" shfl.sync.bfly.b32 %r_oi, %r_bi, {off}, 31, 0xffffffff;"
                " setp.gt.f32 %p_gt, %f_ov, %f_bv; setp.eq.f32 %p_eq, %f_ov, %f_bv;"
                " setp.lt.and.u32 %p_ti, %r_oi, %r_bi, %p_eq; or.pred %p_s, %p_gt, %p_ti;"
                " selp.f32 %f_bv, %f_ov, %f_bv, %p_s; selp.u32 %r_bi, %r_oi, %r_bi, %p_s;"
            )
        e("    setp.eq.u32 %p_eq, %r_lane, %r_k; selp.f32 %f_outv, %f_bv, %f_outv, %p_eq; selp.u32 %r_outi, %r_bi, %r_outi, %p_eq;")
        for j in (0, 1):
            e(
                f"    setp.eq.u32 %p_eq, %r_ti{j}, %r_bi;"
                f" selp.f32 %f_tv{j}, {_F32_NINF}, %f_tv{j}, %p_eq;"
                f" selp.u32 %r_ti{j}, 0xFFFFFFFF, %r_ti{j}, %p_eq;"
            )
        e(f"    add.u32 %r_k, %r_k, 1; setp.lt.u32 %p_kl, %r_k, {LM_OPT9_DF_TOPK_K}; @%p_kl bra {l_mk};")

        e(f"    setp.lt.u32 %p_s, %r_lane, {LM_OPT9_DF_TOPK_K}; @!%p_s bra {l_mnext};")
        e("    mad.lo.u32 %r_t0, %r_m, %r_grid, %r_bx; shl.b32 %r_t0, %r_t0, 4; add.u32 %r_t0, %r_t0, %r_lane;")
        e("    mad.wide.u32 %rd_p, %r_t0, 4, %rd_OV; st.global.f32 [%rd_p], %f_outv;")
        e("    mad.wide.u32 %rd_p, %r_t0, 4, %rd_OI; st.global.u32 [%rd_p], %r_outi;")
        e(f"{l_mnext}:")
        e(f"    add.u32 %r_m, %r_m, 4; bra {l_mloop};")
        self.end_kernel()

    # ------------------------------------------------------------------
    # 3. pack_lm_hi2_mid2_from_hi4
    #    Grid = (656, 1, 1) [any G >= 1], Block = (128, 1, 1), SMEM = 0 B
    #    Params: (p_Hi4, p_Lo4, p_S, p_Hi2, p_Mid2, p_RL2_6, p_NT)
    # ------------------------------------------------------------------
    def emit_pack_lm_hi2_mid2_from_hi4(self):
        self._lo9_begin(
            "pack_lm_hi2_mid2_from_hi4",
            "Hi4 Lo4 S Hi2 Mid2 RL2_6",
            "NT",
            threads=LM_OPT9_PACK_HI2_BLOCK,
        )
        e = self.emit
        self._lo9_lanes()
        e("    ld.param.u32 %r_NT, [p_NT]; setp.eq.u32 %p_empty, %r_NT, 0; @%p_empty ret;")
        e("    ld.param.u64 %rd_Hi4, [p_Hi4]; ld.param.u64 %rd_Lo4, [p_Lo4]; ld.param.u64 %rd_S, [p_S];")
        e("    ld.param.u64 %rd_Hi2, [p_Hi2]; ld.param.u64 %rd_Mid2, [p_Mid2]; ld.param.u64 %rd_RL, [p_RL2_6];")
        e("    mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 2;")
        e("    mad.lo.u32 %r_nt, %r_bx, 4, %r_wid;")
        e("    mad.wide.u32 %rd_Hi4, %r_lane, 16, %rd_Hi4; mad.wide.u32 %rd_Lo4, %r_lane, 16, %rd_Lo4;")
        e("    mad.wide.u32 %rd_Hi2, %r_lane, 8, %rd_Hi2; mad.wide.u32 %rd_Mid2, %r_lane, 8, %rd_Mid2;")
        e("    mad.wide.u32 %rd_S, %r_gid, 2, %rd_S;")
        e("    mov.b32 %r_m33, 0x33333333; setp.eq.u32 %p_t40, %r_tid4, 0;")

        l_tile = self.lbl("ph_tl")
        l_k = self.lbl("ph_kl")
        e(f"{l_tile}:")
        e("    setp.ge.u32 %p_done, %r_nt, %r_NT; @%p_done ret;")
        e("    mad.wide.u32 %rd_h4, %r_nt, 8192, %rd_Hi4; mad.wide.u32 %rd_l4, %r_nt, 8192, %rd_Lo4;")
        e("    mad.wide.u32 %rd_h2, %r_nt, 4096, %rd_Hi2; mad.wide.u32 %rd_m2, %r_nt, 4096, %rd_Mid2;")
        e("    mad.wide.u32 %rd_sp, %r_nt, 256, %rd_S;")
        e(f"    mov.f32 %f_sum, {_F32_ZERO}; mov.u32 %r_kt, 0;")

        e(f"{l_k}:")
        e("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_h4];")
        e("    ld.global.cs.v4.u32 {%r_l0, %r_l1, %r_l2, %r_l3}, [%rd_l4];")
        e("    ld.global.cs.u16 %r_sc, [%rd_sp]; shl.b32 %r_sc, %r_sc, 16; mov.b32 %f_sc, %r_sc;")

        # Interleave (w_even, w_odd) nibbles into 2-bit packed words:
        #   h = ((w_even >> 2) & 0x33333333) | (w_odd & 0xCCCCCCCC)
        #   m = (w_even & 0x33333333)        | ((w_odd << 2) & 0xCCCCCCCC)
        for p in (0, 1):
            we, wo = f"%r_w{2 * p}", f"%r_w{2 * p + 1}"
            e(f"    shr.u32 %r_t, {we}, 2; lop3.b32 %r_h{p}, %r_t, {wo}, %r_m33, 0xE4;")
            e(f"    shl.b32 %r_t, {wo}, 2; lop3.b32 %r_m{p}, {we}, %r_t, %r_m33, 0xE4;")
        e("    st.global.cs.v2.u32 [%rd_h2], {%r_h0, %r_h1};")
        e("    st.global.cs.v2.u32 [%rd_m2], {%r_m0, %r_m1};")

        # Exact integer sum of (2 * r6)^2 = (2*(16*mid2 + lo4) - 63)^2 in [128..508032] per group.
        e("    mov.u32 %r_gsq, 0;")
        for p in range(4):
            for nib in range(8):
                sh = 4 * nib
                e(f"    bfe.u32 %r_mv, %r_w{p}, {sh}, 2; bfe.u32 %r_lv, %r_l{p}, {sh}, 4;")
                e("    shl.b32 %r_mv, %r_mv, 4; or.b32 %r_d, %r_mv, %r_lv;")
                e("    shl.b32 %r_d, %r_d, 1; sub.s32 %r_d, %r_d, 63;")
                e("    mad.lo.s32 %r_gsq, %r_d, %r_d, %r_gsq;")
        for off in (2, 1):
            e(f"    shfl.sync.bfly.b32 %r_sh, %r_gsq, {off}, 31, 0xffffffff; add.u32 %r_gsq, %r_gsq, %r_sh;")
        e("    cvt.rn.f32.u32 %f_g, %r_gsq;")
        e("    mul.rp.f32 %f_s2, %f_sc, %f_sc; fma.rp.f32 %f_sum, %f_g, %f_s2, %f_sum;")
        e("    add.u64 %rd_h4, %rd_h4, 512; add.u64 %rd_l4, %rd_l4, 512;")
        e("    add.u64 %rd_h2, %rd_h2, 256; add.u64 %rd_m2, %rd_m2, 256; add.u64 %rd_sp, %rd_sp, 16;")
        e(f"    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, {LM_OPT9_KT}; @%p_more bra {l_k};")

        e("    sqrt.rp.f32 %f_rl, %f_sum;")
        e(f"    mul.rp.f32 %f_rl, %f_rl, {_F32_HALF};")
        e(f"    mul.rp.f32 %f_rl, %f_rl, {_F32_1P0001_UP};")
        e("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid; mad.wide.u32 %rd_rp, %r_row, 4, %rd_RL;")
        e("    @%p_t40 st.global.f32 [%rd_rp], %f_rl;")
        e(f"    add.u32 %r_nt, %r_nt, %r_stride; bra {l_tile};")
        self.end_kernel()

    # ------------------------------------------------------------------
    # 4. lm_head_seed_exact_m16
    #    Grid = (M, 1, 1), Block = (256, 1, 1), SMEM = 4,128 B
    #    Params: (p_Hi4, p_Lo4, p_S, p_X, p_SeedToks, p_SumX, p_HNorm,
    #             p_BestKey, p_Tau, p_SurvCnt, p_OvfFlags)
    # ------------------------------------------------------------------
    def emit_lm_head_seed_exact_m16(self):
        self._lo9_begin(
            "lm_head_seed_exact_m16",
            "Hi4 Lo4 S X SeedToks SumX HNorm BestKey Tau SurvCnt OvfFlags",
            threads=LM_OPT9_SEED_BLOCK,
            smem=LM_OPT9_SEED_SMEM,
        )
        e = self.emit
        self._lo9_lanes()
        self._lo9_sm()
        e("    mov.u32 %r_m, %r_bx;")
        e("    setp.eq.u32 %p_t0, %r_tid, 0; setp.eq.and.u32 %p_m0t0, %r_m, 0, %p_t0;")
        e("    ld.param.u64 %rd_SC, [p_SurvCnt]; @%p_m0t0 st.global.u32 [%rd_SC], 0;")
        e("    ld.param.u64 %rd_OF, [p_OvfFlags]; setp.ne.and.u64 %p_zof, %rd_OF, 0, %p_t0;")
        e("    cvt.u64.u32 %rd_mo1, %r_m; add.u64 %rd_ofp, %rd_OF, %rd_mo1; @%p_zof st.global.u8 [%rd_ofp], 0;")

        # Load X[m, 0..2047] f16 -> smem[0..4095], compute SumX (rn) and HNorm^2 (rp).
        e("    ld.param.u64 %rd_X, [p_X];")
        e("    mad.wide.u32 %rd_xp, %r_m, 4096, %rd_X; mad.wide.u32 %rd_xp, %r_tid, 16, %rd_xp;")
        e("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_xp];")
        e("    mad.lo.u32 %r_xs, %r_tid, 16, %r_sm;")
        e("    st.shared.v4.u32 [%r_xs], {%r_x0, %r_x1, %r_x2, %r_x3};")
        e(f"    mov.f32 %f_s, {_F32_ZERO}; mov.f32 %f_sq, {_F32_ZERO};")
        for k in range(4):
            e(f"    mov.b32 {{%h_a, %h_b}}, %r_x{k}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            e("    add.rn.f32 %f_s, %f_s, %f_a; add.rn.f32 %f_s, %f_s, %f_b;")
            e("    fma.rp.f32 %f_sq, %f_a, %f_a, %f_sq; fma.rp.f32 %f_sq, %f_b, %f_b, %f_sq;")

        for off in (8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_t, %f_s, {off}, 31, 0xffffffff; add.rn.f32 %f_s, %f_s, %f_t;")
        e("    and.b32 %r_h16, %r_tid, 15; setp.eq.u32 %p_h0, %r_h16, 0;")
        e("    shr.u32 %r_grp, %r_tid, 4; mad.lo.u32 %r_gi, %r_m, 16, %r_grp;")
        e("    ld.param.u64 %rd_SX, [p_SumX]; mad.wide.u32 %rd_p, %r_gi, 4, %rd_SX;")
        e("    @%p_h0 st.global.f32 [%rd_p], %f_s;")

        for off in (16, 8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_t, %f_sq, {off}, 31, 0xffffffff; add.rp.f32 %f_sq, %f_sq, %f_t;")
        e("    setp.eq.u32 %p_l0, %r_lane, 0; mad.lo.u32 %r_ws, %r_wid, 4, %r_sm;")
        e("    @%p_l0 st.shared.f32 [%r_ws+4096], %f_sq;")
        e("    bar.sync 0;")

        # Only warp 0 scores SeedToks[m] cooperatively across all 32 lanes (skt = lane >> 2, tid4 = lane & 3).
        e("    setp.ne.u32 %p_nw0, %r_wid, 0; @%p_nw0 ret;")
        e("    ld.param.u64 %rd_ST, [p_SeedToks]; setp.ne.u64 %p_hst, %rd_ST, 0;")
        e("    mov.u32 %r_seed, 0; mad.wide.u32 %rd_stp, %r_m, 4, %rd_ST;")
        e("    @%p_hst ld.global.ca.u32 %r_seed, [%rd_stp];")
        e(f"    setp.ge.u32 %p_soob, %r_seed, {LM_OPT9_VOCAB}; @%p_soob mov.u32 %r_seed, 0;")

        e("    ld.param.u64 %rd_Hi4, [p_Hi4]; ld.param.u64 %rd_Lo4, [p_Lo4]; ld.param.u64 %rd_S, [p_S];")
        e("    shr.u32 %r_snt, %r_seed, 3; and.b32 %r_sg, %r_seed, 7;")
        e("    shr.u32 %r_skt, %r_lane, 2; mad.lo.u32 %r_sl, %r_sg, 4, %r_tid4;")
        e(f"    mov.f32 %f_tau, {_F32_ZERO};")
        for step in (0, 8):
            e(f"    add.u32 %r_ck, %r_skt, {step}; mad.lo.u32 %r_ti, %r_snt, 16, %r_ck;")
            e("    mad.wide.u32 %rd_hp, %r_ti, 512, %rd_Hi4; mad.wide.u32 %rd_hp, %r_sl, 16, %rd_hp;")
            e("    mad.wide.u32 %rd_lp, %r_ti, 512, %rd_Lo4; mad.wide.u32 %rd_lp, %r_sl, 16, %rd_lp;")
            e("    mad.wide.u32 %rd_sp, %r_ti, 16, %rd_S; mad.wide.u32 %rd_sp, %r_sg, 2, %rd_sp;")
            e("    mad.lo.u32 %r_sx, %r_ck, 256, %r_sm; mad.lo.u32 %r_sx, %r_tid4, 4, %r_sx;")
            e("    ld.global.ca.v4.u32 {%r_ex_h0, %r_ex_h1, %r_ex_h2, %r_ex_h3}, [%rd_hp];")
            e("    ld.global.ca.v4.u32 {%r_ex_l0, %r_ex_l1, %r_ex_l2, %r_ex_l3}, [%rd_lp];")
            e("    ld.global.ca.u16 %r_sc, [%rd_sp]; shl.b32 %r_sc, %r_sc, 16; mov.b32 %f_sc, %r_sc;")
            e(f"    mov.f32 %f_gs, {_F32_ZERO};")
            self._lo9_emit_u8_dot_4w("%r_sx", 0, "%f_gs", smem_x=True)
            e("    fma.rn.f32 %f_tau, %f_gs, %f_sc, %f_tau;")
        for off in (16, 8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_t, %f_tau, {off}, 31, 0xffffffff; add.rn.f32 %f_tau, %f_tau, %f_t;")

        e("    @!%p_l0 ret;")
        e("    ld.shared.f32 %f_sq, [%r_sm+4096];")
        for w in range(1, 8):
            e(f"    ld.shared.f32 %f_t, [%r_sm+{4096 + w * 4}]; add.rp.f32 %f_sq, %f_sq, %f_t;")
        e("    sqrt.rp.f32 %f_hn, %f_sq;")
        e("    ld.param.u64 %rd_HN, [p_HNorm]; mad.wide.u32 %rd_p, %r_m, 4, %rd_HN; st.global.f32 [%rd_p], %f_hn;")

        e(f"    add.rn.f32 %f_tau, %f_tau, {_F32_ZERO};")
        self._lo9_f32_to_ord("%f_tau", "%r_ot")
        e("    not.b32 %r_is, %r_seed; mov.b64 %rd_key, {%r_is, %r_ot};")
        e("    setp.nan.f32 %p_nan, %f_tau, %f_tau;")
        e(f"    @%p_nan mov.u64 %rd_key, 0; @%p_nan mov.f32 %f_tau, {_F32_NINF}; @%p_nan mov.u32 %r_ot, {_ORD_NINF};")
        e("    ld.param.u64 %rd_BK, [p_BestKey]; mad.wide.u32 %rd_p, %r_m, 8, %rd_BK; st.global.u64 [%rd_p], %rd_key;")
        e("    ld.param.u64 %rd_Tau, [p_Tau]; mad.wide.u32 %rd_p, %r_m, 8, %rd_Tau;")
        e("    st.global.f32 [%rd_p], %f_tau; st.global.u32 [%rd_p+4], %r_ot;")
        e("    ret;")
        self.end_kernel()

    # ------------------------------------------------------------------
    # 5. lm_head_hi2_screen_scan_m16
    #    Grid = (G, ceil(M/16), 1) [default G = 656], Block = (128, 1, 1), SMEM = 9,216 B
    #    Params: (p_Hi2, p_S, p_X, p_SumX, p_RL2_6, p_HNorm, p_Tau, p_Approx,
    #             p_SurvList, p_SurvCnt, p_OvfFlags, p_M, p_NT, p_Cap)
    #    Notes:
    #      * 2 NT tiles per warp (8 NT tiles = 64 rows per CTA step) to halve X L2 traffic.
    #      * Does NOT write BestKey (BestKey stays strictly exact-only).
    #      * Raises p_Tau[m*8+4] via atom.global.max.u32 using strict .rm lower bounds.
    #      * Pass p_Approx = NULL to skip writing the [M, 248320] f32 approx buffer.
    # ------------------------------------------------------------------
    def emit_lm_head_hi2_screen_scan_m16(self):
        self._lo9_begin(
            "lm_head_hi2_screen_scan_m16",
            "Hi2 S X SumX RL2_6 HNorm Tau Approx SurvList SurvCnt OvfFlags",
            "M NT Cap",
            threads=LM_OPT9_SCREEN_BLOCK,
            smem=LM_OPT9_SCREEN_SMEM,
        )
        e = self.emit
        self._lo9_lanes()
        e("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        e(f"    min.u32 %r_NT, %r_NT, {LM_OPT9_VOCAB_NT};")
        e("    mov.u32 %r_mb, %ctaid.y; shl.b32 %r_m0, %r_mb, 4;")
        e("    shl.b32 %r_nb, %r_bx, 3;")
        e("    setp.ge.u32 %p_out, %r_m0, %r_M; setp.ge.or.u32 %p_out, %r_nb, %r_NT, %p_out;")
        e("    @%p_out ret;")

        self._lo9_sm()
        e("    mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 3;")

        # Transpose SumX[m0..m0+15, 0..15] -> smem[8192 + kt*64 + local_m*4] once.
        e("    shr.u32 %r_mr, %r_tid, 4; and.b32 %r_vec, %r_tid, 15;")
        e("    add.u32 %r_m, %r_m0, %r_mr; mad.lo.u32 %r_i, %r_m, 16, %r_vec;")
        e("    ld.param.u64 %rd_SX, [p_SumX]; mad.wide.u32 %rd_p, %r_i, 4, %rd_SX;")
        e("    mad.lo.u32 %r_dst, %r_vec, 64, %r_sm; mad.lo.u32 %r_dst, %r_mr, 4, %r_dst;")
        for row in (0, 8):
            e(f"    add.u32 %r_mg, %r_m, {row}; setp.lt.u32 %p_lv{row}, %r_mg, %r_M;")
            e(f"    mov.f32 %f_sx, {_F32_ZERO}; @%p_lv{row} ld.global.ca.f32 %f_sx, [%rd_p+{row * 64}];")
            e(f"    st.shared.f32 [%r_dst+{8192 + row * 4}], %f_sx;")

        # Setup double-buffered swizzled X[stage, row, vec ^ (row & 7)] cp.async + ldmatrix.x4.
        e("    ld.param.u64 %rd_X, [p_X];")
        for row in (0, 8):
            e(f"    add.u32 %r_mg, %r_m, {row}; selp.u32 %r_smr, %r_mg, %r_m0, %p_lv{row};")
            e(f"    selp.u32 %r_sz{row}, 16, 0, %p_lv{row};")
            e(f"    mad.lo.u32 %r_i, %r_smr, 256, %r_vec; mad.wide.u32 %rd_x{row}, %r_i, 16, %rd_X;")
        e("    add.u32 %r_m8, %r_m0, 8; setp.lt.u32 %p_hashi, %r_m8, %r_M;")
        e("    xor.b32 %r_sw, %r_vec, %r_mr; mad.lo.u32 %r_xbase, %r_mr, 256, %r_sm;")
        e("    mad.lo.u32 %r_xbase, %r_sw, 16, %r_xbase;")
        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4;")
        e("    and.b32 %r_sw, %r_lane, 7; xor.b32 %r_lv, %r_lv, %r_sw;")
        e("    shl.b32 %r_lv, %r_lv, 4; mad.lo.u32 %r_abase, %r_lr, 256, %r_lv;")
        e("    mad.lo.u32 %r_sbase, %r_gid, 4, %r_sm; add.u32 %r_sbase, %r_sbase, 8192;")

        # Load per-lane row metadata (HNorm and initial Tau).
        e("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        e("    ld.param.u64 %rd_HN, [p_HNorm]; ld.param.u64 %rd_Tau, [p_Tau];")
        for r in (0, 1):
            e(f"    setp.lt.u32 %p_row{r}, %r_row{r}, %r_M;")
            e(f"    mov.f32 %f_hn{r}, {_F32_ZERO}; mad.wide.u32 %rd_p, %r_row{r}, 4, %rd_HN;")
            e(f"    @%p_row{r} ld.global.ca.f32 %f_hn{r}, [%rd_p];")
            e(f"    mov.f32 %f_tf, {_F32_NINF}; mov.u32 %r_to, {_ORD_NINF};")
            e(f"    mad.wide.u32 %rd_p, %r_row{r}, 8, %rd_Tau;")
            e(f"    @%p_row{r} ld.global.ca.f32 %f_tf, [%rd_p];")
            e(f"    @%p_row{r} ld.global.ca.u32 %r_to, [%rd_p+4];")
            self._lo9_f32_to_ord("%f_tf", "%r_tfo")
            e("    setp.nan.f32 %p_nan, %f_tf, %f_tf;")
            e(f"    @%p_nan mov.u32 %r_tfo, {_ORD_NINF};")
            e("    max.u32 %r_to, %r_to, %r_tfo;")
            self._lo9_ord_to_f32("%r_to", f"%f_tau{r}")

        e("    mov.b32 %r_msk3, 0x00030003; mov.b32 %r_c6400, 0x64006400;")

        l_tile = self.lbl("h2s_tl")
        l_k = self.lbl("h2s_kl")
        e(f"{l_tile}:")
        e("    mad.lo.u32 %r_nt0, %r_wid, 2, %r_nb; add.u32 %r_nt1, %r_nt0, 1;")
        e("    setp.lt.u32 %p_t0, %r_nt0, %r_NT; setp.lt.u32 %p_t1, %r_nt1, %r_NT;")
        e("    selp.u32 %r_sf0, %r_nt0, %r_nb, %p_t0; selp.u32 %r_sf1, %r_nt1, %r_nb, %p_t1;")
        e("    ld.param.u64 %rd_H2, [p_Hi2]; ld.param.u64 %rd_S, [p_S];")
        for t in (0, 1):
            e(f"    mad.wide.u32 %rd_wp{t}, %r_sf{t}, 4096, %rd_H2; mad.wide.u32 %rd_wp{t}, %r_lane, 8, %rd_wp{t};")
            e(f"    mad.wide.u32 %rd_sp{t}, %r_sf{t}, 256, %rd_S; mad.wide.u32 %rd_sp{t}, %r_tid4, 4, %rd_sp{t};")

        # Prefetch kt = 0 (X into stage 0, weights/scales into current bank).
        e("    cp.async.ca.shared.global [%r_xbase], [%rd_x0], 16, %r_sz0;")
        e("    @%p_hashi cp.async.ca.shared.global [%r_xbase+2048], [%rd_x8], 16, %r_sz8;")
        e("    cp.async.commit_group;")
        e("    ld.global.cs.v2.u32 {%r_w00, %r_w01}, [%rd_wp0]; ld.global.cs.u32 %r_s0, [%rd_sp0];")
        e("    ld.global.cs.v2.u32 {%r_w10, %r_w11}, [%rd_wp1]; ld.global.cs.u32 %r_s1, [%rd_sp1];")
        for t in (0, 1):
            for i in range(4):
                e(f"    mov.f32 %f_acc{t}_{i}, {_F32_ZERO};")
        e("    mov.u32 %r_stage, 0; mov.u32 %r_sxp, %r_sbase; mov.u32 %r_kt, 0;")

        e(f"{l_k}:")
        e("    add.u32 %r_sb, %r_sm, %r_stage; xor.b32 %r_stage, %r_stage, 4096;")
        e("    add.u32 %r_dst, %r_xbase, %r_stage;")
        e("    add.u64 %rd_x0, %rd_x0, 256; add.u64 %rd_x8, %rd_x8, 256;")
        e("    add.u64 %rd_wp0, %rd_wp0, 256; add.u64 %rd_wp1, %rd_wp1, 256;")
        e("    add.u64 %rd_sp0, %rd_sp0, 16; add.u64 %rd_sp1, %rd_sp1, 16;")
        e(f"    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, {LM_OPT9_KT};")
        e("    and.pred %p_mhi, %p_more, %p_hashi;")
        e("    cp.async.wait_group 0; bar.sync 0;")
        e("    @%p_more cp.async.ca.shared.global [%r_dst], [%rd_x0], 16, %r_sz0;")
        e("    @%p_mhi cp.async.ca.shared.global [%r_dst+2048], [%rd_x8], 16, %r_sz8;")
        e("    cp.async.commit_group;")
        e("    @%p_more ld.global.cs.v2.u32 {%r_nw00, %r_nw01}, [%rd_wp0]; @%p_more ld.global.cs.u32 %r_ns0, [%rd_sp0];")
        e("    @%p_more ld.global.cs.v2.u32 {%r_nw10, %r_nw11}, [%rd_wp1]; @%p_more ld.global.cs.u32 %r_ns1, [%rd_sp1];")

        for t in (0, 1):
            for i in range(4):
                e(f"    mov.f32 %f_c{t}_{i}, {_F32_ZERO};")
        for k in range(8):
            e(f"    xor.b32 %r_ao, %r_abase, {32 * k}; add.u32 %r_ap, %r_ao, %r_sb;")
            e("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ap];")
            self._lo9_emit_hi2_mma_slice("%r_w00", "%r_w01", k, "f_c0_")
            self._lo9_emit_hi2_mma_slice("%r_w10", "%r_w11", k, "f_c1_")
        e("    ld.shared.f32 %f_sx0, [%r_sxp]; ld.shared.f32 %f_sx1, [%r_sxp+32];")
        e(f"    mul.rn.f32 %f_bias0, %f_sx0, {_F32_NEG96P5}; mul.rn.f32 %f_bias1, %f_sx1, {_F32_NEG96P5};")
        self._lo9_emit_hi2_scale("%r_s0", "f_c0_", "f_acc0_")
        self._lo9_emit_hi2_scale("%r_s1", "f_c1_", "f_acc1_")
        e("    mov.b32 %r_w00, %r_nw00; mov.b32 %r_w01, %r_nw01; mov.b32 %r_s0, %r_ns0;")
        e("    mov.b32 %r_w10, %r_nw10; mov.b32 %r_w11, %r_nw11; mov.b32 %r_s1, %r_ns1;")
        e(f"    add.u32 %r_sxp, %r_sxp, 64; @%p_more bra {l_k};")

        # Reset X pointers back to kt = 0 (16 * 256 = 4096 B).
        e("    sub.u64 %rd_x0, %rd_x0, 4096; sub.u64 %rd_x8, %rd_x8, 4096;")

        # Reload epilogue pointers/predicates here so they are not live inside kloop.
        e("    ld.param.u64 %rd_Tau, [p_Tau]; ld.param.u64 %rd_Ap, [p_Approx];")
        e("    ld.param.u64 %rd_OF, [p_OvfFlags]; ld.param.u64 %rd_SL, [p_SurvList]; ld.param.u64 %rd_SC, [p_SurvCnt];")
        e("    setp.ne.u64 %p_store, %rd_Ap, 0; setp.ne.u64 %p_hasof, %rd_OF, 0;")
        e("    setp.eq.u32 %p_l0, %r_lane, 0; setp.eq.u32 %p_t40, %r_tid4, 0;")
        # Refresh monotonic tau from L2 once per 8-tile step.
        for r in (0, 1):
            e(f"    mov.u32 %r_to, {_ORD_NINF}; mad.wide.u32 %rd_p, %r_row{r}, 8, %rd_Tau;")
            e(f"    @%p_row{r} ld.global.cg.u32 %r_to, [%rd_p+4];")
            self._lo9_ord_to_f32("%r_to", "%f_gt")
            e(f"    max.f32 %f_tau{r}, %f_tau{r}, %f_gt;")
        e(f"    mov.f32 %f_mlb0, {_F32_NINF}; mov.f32 %f_mlb1, {_F32_NINF};")
        e("    ld.param.u64 %rd_RL, [p_RL2_6]; ld.param.u32 %r_Cap, [p_Cap];")
        e("    shl.b32 %r_pair, %r_tid4, 1;")

        # Fused Cauchy-Schwarz survivor scan (warp-aggregated ballot append).
        for t in (0, 1):
            l_skt = self.lbl(f"h2s_st{t}")
            e(f"    @!%p_t{t} bra {l_skt};")
            e(f"    mad.lo.u32 %r_col0, %r_nt{t}, 8, %r_pair; add.u32 %r_col1, %r_col0, 1;")
            e("    mad.wide.u32 %rd_p, %r_col0, 4, %rd_RL; ld.global.cs.v2.f32 {%f_rl0, %f_rl1}, [%rd_p];")
            for r in (0, 1):
                a0, a1 = f"%f_acc{t}_{2 * r}", f"%f_acc{t}_{2 * r + 1}"
                e(f"    and.pred %p_st, %p_store, %p_row{r};")
                e(f"    mad.lo.u32 %r_ai, %r_row{r}, {LM_OPT9_VOCAB}, %r_col0;")
                e("    mad.wide.u32 %rd_p, %r_ai, 4, %rd_Ap;")
                e(f"    @%p_st st.global.cs.v2.f32 [%rd_p], {{{a0}, {a1}}};")
                for c, av, rl, col in ((0, a0, "%f_rl0", "%r_col0"), (1, a1, "%f_rl1", "%r_col1")):
                    l_nsv = self.lbl(f"h2s_ns{t}{r}{c}")
                    self._lo9_emit_delta(rl, f"%f_hn{r}", av, _F32_1P004_UP, "%f_del")
                    e(f"    add.rp.f32 %f_ub, {av}, %f_del; sub.rm.f32 %f_lb, {av}, %f_del;")
                    e(f"    @%p_row{r} max.f32 %f_mlb{r}, %f_mlb{r}, %f_lb;")
                    e(f"    setp.ge.and.f32 %p_sv, %f_ub, %f_tau{r}, %p_row{r};")
                    e("    vote.sync.ballot.b32 %r_bm, %p_sv, 0xffffffff;")
                    e(f"    setp.eq.u32 %p_z, %r_bm, 0; @%p_z bra {l_nsv};")
                    e("    popc.b32 %r_bc, %r_bm; mov.u32 %r_lm, %lanemask_lt;")
                    e("    and.b32 %r_lt, %r_bm, %r_lm; popc.b32 %r_rk, %r_lt;")
                    e("    mov.u32 %r_bs, 0;")
                    e("    @%p_l0 atom.global.add.u32 %r_bs, [%rd_SC], %r_bc;")
                    e("    shfl.sync.idx.b32 %r_bs, %r_bs, 0, 31, 0xffffffff;")
                    e("    add.u32 %r_pos, %r_bs, %r_rk; setp.lt.u32 %p_fit, %r_pos, %r_Cap;")
                    e("    and.pred %p_wr, %p_sv, %p_fit;")
                    e(f"    shl.b32 %r_ent, %r_row{r}, 20; or.b32 %r_ent, %r_ent, {col};")
                    e("    mad.wide.u32 %rd_p, %r_pos, 4, %rd_SL; @%p_wr st.global.u32 [%rd_p], %r_ent;")
                    e("    not.pred %p_ov, %p_fit; and.pred %p_ov, %p_sv, %p_ov; and.pred %p_ov, %p_ov, %p_hasof;")
                    e(f"    cvt.u64.u32 %rd_o, %r_row{r}; add.u64 %rd_p, %rd_OF, %rd_o; @%p_ov st.global.u8 [%rd_p], 1;")
                    e(f"{l_nsv}:")
            e(f"{l_skt}:")

        # Publish tightened strict lower bound ord_tau to p_Tau[row*8+4] (1 atomic per quad on raise).
        for r in (0, 1):
            for off in (2, 1):
                e(f"    shfl.sync.bfly.b32 %f_sh, %f_mlb{r}, {off}, 31, 0xffffffff; max.f32 %f_mlb{r}, %f_mlb{r}, %f_sh;")
            e(f"    setp.gt.and.f32 %p_up, %f_mlb{r}, %f_tau{r}, %p_row{r};")
            e(f"    selp.f32 %f_tau{r}, %f_mlb{r}, %f_tau{r}, %p_up;")
            e("    and.pred %p_up0, %p_up, %p_t40;")
            self._lo9_f32_to_ord(f"%f_mlb{r}", "%r_no")
            e(f"    mad.wide.u32 %rd_p, %r_row{r}, 8, %rd_Tau;")
            e("    @%p_up0 atom.global.max.u32 %r_old, [%rd_p+4], %r_no;")

        e(f"    add.u32 %r_nb, %r_nb, %r_stride; setp.lt.u32 %p_ag, %r_nb, %r_NT; @%p_ag bra {l_tile};")
        e("    ret;")
        self.end_kernel()

    # ------------------------------------------------------------------
    # 6. lm_head_hi2_refine_list
    #    Grid = (164, 1, 1) [any G >= 1], Block = (256, 1, 1), SMEM = 0 B
    #    Params: (p_Hi4, p_Mid2, p_Lo4, p_S, p_X, p_RL2_4, p_HNorm, p_Tau,
    #             p_Approx, p_SurvList, p_SurvCnt, p_BestKey, p_M, p_Cap)
    #    Notes:
    #      * Processes min(SurvCnt[0], Cap) entries even on overflow so every
    #        non-overflowing row is fully resolved before fallback_cond_m16.
    #      * Stage 1: if p_Approx != NULL, reads p_Mid2 only (512 B/row) and
    #        checks hi2_approx + mid2_delta + delta_4 >= tau; else reads p_Hi4
    #        directly (1,024 B/row, p_Mid2 may be NULL).
    #      * Stage 2: finalists only; reads p_Lo4 (+ p_Hi4) and scores exact
    #        W8_G128 in the bit-reversed pairwise order of lm_head_full_logits_f32.
    # ------------------------------------------------------------------
    def emit_lm_head_hi2_refine_list(self):
        self._lo9_begin(
            "lm_head_hi2_refine_list",
            "Hi4 Mid2 Lo4 S X RL2_4 HNorm Tau Approx SurvList SurvCnt BestKey",
            "M Cap",
            threads=LM_OPT9_REFINE_BLOCK,
        )
        e = self.emit
        e("    ld.param.u32 %r_M, [p_M]; setp.eq.u32 %p_m0, %r_M, 0; @%p_m0 ret;")
        e("    ld.param.u64 %rd_SC, [p_SurvCnt]; ld.global.ca.u32 %r_cnt, [%rd_SC];")
        e("    ld.param.u32 %r_Cap, [p_Cap]; min.u32 %r_cnt, %r_cnt, %r_Cap;")
        e("    setp.eq.u32 %p_empty, %r_cnt, 0; @%p_empty ret;")

        self._lo9_lanes()
        e("    mad.lo.u32 %r_warp, %r_bx, 8, %r_wid; shl.b32 %r_base, %r_warp, 3;")
        e("    mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 6;")
        e("    ld.param.u64 %rd_Hi4, [p_Hi4]; ld.param.u64 %rd_Mid2, [p_Mid2]; ld.param.u64 %rd_Lo4, [p_Lo4];")
        e("    ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_X, [p_X];")
        e("    ld.param.u64 %rd_RL4, [p_RL2_4]; ld.param.u64 %rd_HN, [p_HNorm];")
        e("    ld.param.u64 %rd_Tau, [p_Tau]; ld.param.u64 %rd_Ap, [p_Approx];")
        e("    ld.param.u64 %rd_SL, [p_SurvList]; ld.param.u64 %rd_BK, [p_BestKey];")
        e("    setp.ne.u64 %p_useap, %rd_Ap, 0; setp.ne.u64 %p_hastau, %rd_Tau, 0;")
        e("    shl.b32 %r_q0, %r_gid, 2; setp.eq.u32 %p_t40, %r_tid4, 0;")

        l_loop = self.lbl("h2r_lp")
        l_hi4_mode = self.lbl("h2r_h4")
        l_k_mid = self.lbl("h2r_km")
        l_k_hi4 = self.lbl("h2r_kh")
        l_check = self.lbl("h2r_ck")
        l_s2_loop = self.lbl("h2r_s2")
        l_s2_red = self.lbl("h2r_sr")
        l_next = self.lbl("h2r_nx")

        e(f"{l_loop}:")
        e("    setp.ge.u32 %p_done, %r_base, %r_cnt; @%p_done ret;")
        e("    add.u32 %r_idx, %r_base, %r_gid; setp.lt.u32 %p_ok, %r_idx, %r_cnt;")
        e("    mov.u32 %r_ent, 0; mad.wide.u32 %rd_p, %r_idx, 4, %rd_SL;")
        e("    @%p_ok ld.global.ca.u32 %r_ent, [%rd_p];")
        e("    shr.u32 %r_m, %r_ent, 20; and.b32 %r_id, %r_ent, 0xFFFFF;")
        e(f"    setp.lt.and.u32 %p_ok, %r_m, %r_M, %p_ok; setp.lt.and.u32 %p_ok, %r_id, {LM_OPT9_VOCAB}, %p_ok;")
        e("    @!%p_ok mov.u32 %r_m, 0; @!%p_ok mov.u32 %r_id, 0;")
        e("    shr.u32 %r_nt, %r_id, 3; and.b32 %r_rg, %r_id, 7; mad.lo.u32 %r_sl, %r_rg, 4, %r_tid4;")

        # Stage 1: compute hi4 approx score (without touching Lo4).
        e("    mad.wide.u32 %rd_sp, %r_nt, 256, %rd_S; mad.wide.u32 %rd_sp, %r_rg, 2, %rd_sp;")
        e("    mad.wide.u32 %rd_xp, %r_m, 4096, %rd_X; mad.wide.u32 %rd_xp, %r_tid4, 4, %rd_xp;")
        e("    mov.u32 %r_kt, 0;")
        e(f"    @!%p_useap bra {l_hi4_mode};")

        # Mode A (p_Approx != NULL): av4 = hi2_approx + sum_kt s * sum_k (16*mid2 - 24) * x.
        e(f"    mad.lo.u32 %r_ai, %r_m, {LM_OPT9_VOCAB}, %r_id; mad.wide.u32 %rd_p, %r_ai, 4, %rd_Ap;")
        e("    ld.global.ca.f32 %f_ap, [%rd_p];")
        e("    mad.wide.u32 %rd_mp, %r_nt, 4096, %rd_Mid2; mad.wide.u32 %rd_mp, %r_sl, 8, %rd_mp;")
        e(f"    mov.f32 %f_tot, {_F32_ZERO};")
        e(f"{l_k_mid}:")
        e("    ld.global.ca.v2.u32 {%r_m0, %r_m1}, [%rd_mp];")
        e(f"    ld.global.ca.u16 %r_sc, [%rd_sp]; shl.b32 %r_sc, %r_sc, 16; mov.b32 %f_sc, %r_sc; mov.f32 %f_gs, {_F32_ZERO};")
        for p in range(4):
            mr = "%r_m0" if p < 2 else "%r_m1"
            sub = 2 * (p & 1)
            for q in range(4):
                xoff = p * 64 + q * 16
                addr = "%rd_xp" if xoff == 0 else f"%rd_xp+{xoff}"
                b0, b1 = 4 * q + sub, 4 * q + 16 + sub
                e(f"    ld.global.ca.u32 %r_rx, [{addr}]; mov.b32 {{%h_0, %h_1}}, %r_rx;")
                e(f"    bfe.u32 %r_mv, {mr}, {b0}, 2; cvt.rn.f32.u32 %f_w, %r_mv; fma.rn.f32 %f_w, %f_w, {_F32_16}, {_F32_NEG24};")
                e("    cvt.f32.f16 %f_x, %h_0; fma.rn.f32 %f_gs, %f_w, %f_x, %f_gs;")
                e(f"    bfe.u32 %r_mv, {mr}, {b1}, 2; cvt.rn.f32.u32 %f_w, %r_mv; fma.rn.f32 %f_w, %f_w, {_F32_16}, {_F32_NEG24};")
                e("    cvt.f32.f16 %f_x, %h_1; fma.rn.f32 %f_gs, %f_w, %f_x, %f_gs;")
        for off in (2, 1):
            e(f"    shfl.sync.bfly.b32 %f_sh, %f_gs, {off}, 31, 0xffffffff; add.rn.f32 %f_gs, %f_gs, %f_sh;")
        e("    fma.rn.f32 %f_tot, %f_gs, %f_sc, %f_tot;")
        e("    add.u64 %rd_mp, %rd_mp, 256; add.u64 %rd_sp, %rd_sp, 16; add.u64 %rd_xp, %rd_xp, 256;")
        e(f"    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, {LM_OPT9_KT}; @%p_more bra {l_k_mid};")
        e(f"    add.rn.f32 %f_av4, %f_ap, %f_tot; bra {l_check};")

        # Mode B (p_Approx == NULL): av4 = sum_kt s * sum_k (16*hi4 - 120.5) * x.
        e(f"{l_hi4_mode}:")
        e("    mad.wide.u32 %rd_hp, %r_nt, 8192, %rd_Hi4; mad.wide.u32 %rd_hp, %r_sl, 16, %rd_hp;")
        e(f"    mov.f32 %f_av4, {_F32_ZERO};")
        e(f"{l_k_hi4}:")
        e("    ld.global.ca.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_hp];")
        e(f"    ld.global.ca.u16 %r_sc, [%rd_sp]; shl.b32 %r_sc, %r_sc, 16; mov.b32 %f_sc, %r_sc; mov.f32 %f_gs, {_F32_ZERO};")
        for p in range(4):
            wr = f"%r_w{p}"
            for q in range(4):
                xoff = p * 64 + q * 16
                addr = "%rd_xp" if xoff == 0 else f"%rd_xp+{xoff}"
                e(f"    ld.global.ca.u32 %r_rx, [{addr}]; mov.b32 {{%h_0, %h_1}}, %r_rx;")
                e(f"    bfe.u32 %r_hv, {wr}, {4 * q}, 4; cvt.rn.f32.u32 %f_w, %r_hv; fma.rn.f32 %f_w, %f_w, {_F32_16}, {_F32_NEG120P5};")
                e("    cvt.f32.f16 %f_x, %h_0; fma.rn.f32 %f_gs, %f_w, %f_x, %f_gs;")
                e(f"    bfe.u32 %r_hv, {wr}, {4 * q + 16}, 4; cvt.rn.f32.u32 %f_w, %r_hv; fma.rn.f32 %f_w, %f_w, {_F32_16}, {_F32_NEG120P5};")
                e("    cvt.f32.f16 %f_x, %h_1; fma.rn.f32 %f_gs, %f_w, %f_x, %f_gs;")
        for off in (2, 1):
            e(f"    shfl.sync.bfly.b32 %f_sh, %f_gs, {off}, 31, 0xffffffff; add.rn.f32 %f_gs, %f_gs, %f_sh;")
        e("    fma.rn.f32 %f_av4, %f_gs, %f_sc, %f_av4;")
        e("    add.u64 %rd_hp, %rd_hp, 512; add.u64 %rd_sp, %rd_sp, 16; add.u64 %rd_xp, %rd_xp, 256;")
        e(f"    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, {LM_OPT9_KT}; @%p_more bra {l_k_hi4};")

        # Outward-rounded hi4 Cauchy-Schwarz check against max(BestKey[m].ord, Tau[m].ord).
        e(f"{l_check}:")
        e("    mad.wide.u32 %rd_p, %r_id, 4, %rd_RL4; ld.global.ca.f32 %f_rl4, [%rd_p];")
        e("    mad.wide.u32 %rd_p, %r_m, 4, %rd_HN; ld.global.ca.f32 %f_hn, [%rd_p];")
        e("    mad.wide.u32 %rd_p, %r_m, 8, %rd_BK; ld.global.cg.u32 %r_ot, [%rd_p+4];")
        e(f"    mov.u32 %r_to, {_ORD_NINF}; mad.wide.u32 %rd_p, %r_m, 8, %rd_Tau;")
        e("    @%p_hastau ld.global.ca.u32 %r_to, [%rd_p+4]; max.u32 %r_ot, %r_ot, %r_to;")
        self._lo9_ord_to_f32("%r_ot", "%f_tau")
        self._lo9_emit_delta("%f_rl4", "%f_hn", "%f_av4", _F32_1P005_UP, "%f_del")
        e("    add.rp.f32 %f_ub4, %f_av4, %f_del;")
        e("    setp.ge.and.f32 %p_fin, %f_ub4, %f_tau, %p_ok;")
        e("    selp.u32 %r_fin, 1, 0, %p_fin;")
        e("    shfl.sync.idx.b32 %r_fin, %r_fin, %r_q0, 31, 0xffffffff;")
        e("    setp.ne.u32 %p_fin, %r_fin, 0;")
        e(f"    vote.sync.any.pred %p_any, %p_fin, 0xffffffff; @!%p_any bra {l_next};")

        # Stage 2: exact W8_G128 bit-reversed pairwise tree (matches lm_head_full_logits_f32).
        e(f"    mov.f32 %f_ex, {_F32_ZERO}; @!%p_fin bra {l_s2_red};")
        e("    mad.wide.u32 %rd_hi4r, %r_nt, 8192, %rd_Hi4; mad.wide.u32 %rd_hi4r, %r_sl, 16, %rd_hi4r;")
        e("    mad.wide.u32 %rd_lo4r, %r_nt, 8192, %rd_Lo4; mad.wide.u32 %rd_lo4r, %r_sl, 16, %rd_lo4r;")
        e("    mad.wide.u32 %rd_sr, %r_nt, 256, %rd_S; mad.wide.u32 %rd_sr, %r_rg, 2, %rd_sr;")
        e("    mad.wide.u32 %rd_xm, %r_m, 4096, %rd_X; mad.wide.u32 %rd_xm, %r_tid4, 4, %rd_xm;")
        e(f"    mov.f32 %f_s0, {_F32_ZERO}; mov.f32 %f_s1, {_F32_ZERO}; mov.f32 %f_s2, {_F32_ZERO}; mov.u32 %r_n, 0;")
        e(f"{l_s2_loop}:")
        e("    brev.b32 %r_skt, %r_n; shr.u32 %r_skt, %r_skt, 29;")
        e("    mad.wide.u32 %rd_hp, %r_skt, 512, %rd_hi4r; mad.wide.u32 %rd_lp, %r_skt, 512, %rd_lo4r;")
        e("    mad.wide.u32 %rd_sp, %r_skt, 16, %rd_sr; mad.wide.u32 %rd_xp, %r_skt, 256, %rd_xm;")
        e(f"    mov.f32 %f_ex, {_F32_ZERO};")
        for step in (0, 8):
            wo, so, xo = step * 512, step * 16, step * 256
            wa = "" if wo == 0 else f"+{wo}"
            sa = "" if so == 0 else f"+{so}"
            e(f"    ld.global.ca.v4.u32 {{%r_ex_h0, %r_ex_h1, %r_ex_h2, %r_ex_h3}}, [%rd_hp{wa}];")
            e(f"    ld.global.ca.v4.u32 {{%r_ex_l0, %r_ex_l1, %r_ex_l2, %r_ex_l3}}, [%rd_lp{wa}];")
            e(f"    ld.global.ca.u16 %r_sc, [%rd_sp{sa}]; shl.b32 %r_sc, %r_sc, 16; mov.b32 %f_sc, %r_sc;")
            e(f"    mov.f32 %f_gs, {_F32_ZERO};")
            self._lo9_emit_u8_dot_4w("%rd_xp", xo, "%f_gs", smem_x=False)
            e("    fma.rn.f32 %f_ex, %f_gs, %f_sc, %f_ex;")
        for lvl, mask in ((0, 1), (1, 3), (2, 7)):
            e(f"    and.b32 %r_t, %r_n, {mask}; setp.eq.u32 %p_fl, %r_t, {mask}; setp.eq.u32 %p_lf, %r_t, {mask >> 1};")
            e(f"    @%p_lf mov.f32 %f_s{lvl}, %f_ex; @%p_fl add.rn.f32 %f_ex, %f_s{lvl}, %f_ex;")
        e(f"    add.u32 %r_n, %r_n, 1; setp.lt.u32 %p_nl, %r_n, 8; @%p_nl bra {l_s2_loop};")

        e(f"{l_s2_red}:")
        e("    bar.warp.sync 0xffffffff;")
        for off in (2, 1):
            e(f"    shfl.sync.bfly.b32 %f_sh, %f_ex, {off}, 31, 0xffffffff; add.rn.f32 %f_ex, %f_ex, %f_sh;")
        e("    and.pred %p_wr, %p_fin, %p_t40; setp.num.and.f32 %p_wr, %f_ex, %f_ex, %p_wr;")
        self._lo9_f32_to_ord("%f_ex", "%r_bk_o")
        e("    not.b32 %r_bk_i, %r_id; mov.b64 %rd_bk_k, {%r_bk_i, %r_bk_o};")
        e("    mad.wide.u32 %rd_bk_p, %r_m, 8, %rd_BK;")
        e("    @%p_wr atom.global.max.u64 %rd_bk_old, [%rd_bk_p], %rd_bk_k;")

        e(f"{l_next}:")
        e(f"    add.u32 %r_base, %r_base, %r_stride; bra {l_loop};")
        self.end_kernel()

    # ------------------------------------------------------------------
    # 7. lm_head_hi2_fallback_cond_m16
    #    Grid = (656, ceil(M/16), 1) [any G >= 1], Block = (128, 1, 1), SMEM = 16,464 B
    #    Params: (p_Hi4, p_Lo4, p_S, p_X, p_SurvCnt, p_OvfFlags, p_BestKey, p_M, p_NT, p_Cap)
    #    Notes:
    #      * Exits immediately when SurvCnt[0] <= Cap (graph-capturable).
    #      * Only scans rows m in [m0..m0+15] with OvfFlags[m] != 0 (or all rows
    #        in [m0..m0+15] when p_OvfFlags == NULL).
    #      * Scores up to 4 overflowing rows per Hi4+Lo4 pass in the exact
    #        bit-reversed pairwise order of lm_head_full_logits_f32.
    # ------------------------------------------------------------------
    def emit_lm_head_hi2_fallback_cond_m16(self):
        self._lo9_begin(
            "lm_head_hi2_fallback_cond_m16",
            "Hi4 Lo4 S X SurvCnt OvfFlags BestKey",
            "M NT Cap",
            threads=LM_OPT9_FALLBACK_BLOCK,
            smem=LM_OPT9_FALLBACK_SMEM,
        )
        e = self.emit
        e("    ld.param.u64 %rd_SC, [p_SurvCnt]; ld.global.ca.u32 %r_cnt, [%rd_SC];")
        e("    ld.param.u32 %r_Cap, [p_Cap]; setp.le.u32 %p_ok, %r_cnt, %r_Cap; @%p_ok ret;")
        e("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        e(f"    min.u32 %r_NT, %r_NT, {LM_OPT9_VOCAB_NT};")
        e("    mov.u32 %r_mb, %ctaid.y; shl.b32 %r_m0, %r_mb, 4;")
        e("    setp.ge.u32 %p_out, %r_m0, %r_M; setp.eq.or.u32 %p_out, %r_NT, 0, %p_out; @%p_out ret;")

        self._lo9_lanes()
        self._lo9_sm()

        # Thread 0 gathers overflowing row indices from [m0..min(m0+15, M)-1] into smem[0..63].
        l_col = self.lbl("h2f_cl")
        l_cskip = self.lbl("h2f_cs")
        l_cdone = self.lbl("h2f_cd")
        e(f"    mov.u32 %r_nact, 0; setp.ne.u32 %p_nt0, %r_tid, 0; @%p_nt0 bra {l_cdone};")
        e("    ld.param.u64 %rd_OF, [p_OvfFlags]; setp.ne.u64 %p_hof, %rd_OF, 0;")
        e("    mov.u32 %r_j, 0;")
        e(f"{l_col}:")
        e("    add.u32 %r_rm, %r_m0, %r_j; setp.ge.u32 %p_end, %r_rm, %r_M;")
        e(f"    setp.ge.or.u32 %p_end, %r_j, 16, %p_end; @%p_end bra {l_cdone};")
        e("    mov.u32 %r_fl, 1; cvt.u64.u32 %rd_o, %r_rm; add.u64 %rd_p, %rd_OF, %rd_o;")
        e("    @%p_hof ld.global.ca.u8 %r_fl, [%rd_p];")
        e(f"    setp.eq.u32 %p_z, %r_fl, 0; @%p_z bra {l_cskip};")
        e("    mad.lo.u32 %r_a, %r_nact, 4, %r_sm; st.shared.u32 [%r_a], %r_rm;")
        e("    add.u32 %r_nact, %r_nact, 1;")
        e(f"{l_cskip}:")
        e(f"    add.u32 %r_j, %r_j, 1; bra {l_col};")
        e(f"{l_cdone}:")
        e("    @!%p_nt0 st.shared.u32 [%r_sm+64], %r_nact;")
        e("    bar.sync 0; ld.shared.u32 %r_nact, [%r_sm+64];")
        e("    setp.eq.u32 %p_none, %r_nact, 0; @%p_none ret;")

        e("    ld.param.u64 %rd_Hi4, [p_Hi4]; ld.param.u64 %rd_Lo4, [p_Lo4];")
        e("    ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_BK, [p_BestKey];")
        e("    mad.wide.u32 %rd_Hi4, %r_lane, 16, %rd_Hi4; mad.wide.u32 %rd_Lo4, %r_lane, 16, %rd_Lo4;")
        e("    mad.wide.u32 %rd_S, %r_gid, 2, %rd_S;")
        e("    mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 2;")
        e("    mad.lo.u32 %r_nt_init, %r_bx, 4, %r_wid;")
        e("    mad.lo.u32 %r_xst, %r_tid, 16, %r_sm; add.u32 %r_xst, %r_xst, 80;")
        e("    mad.lo.u32 %r_xrd0, %r_tid4, 4, %r_sm; add.u32 %r_xrd0, %r_xrd0, 80;")
        e("    setp.eq.u32 %p_l0, %r_lane, 0; mov.u32 %r_cb, 0;")

        l_chk = self.lbl("h2f_ch")
        l_nt = self.lbl("h2f_nt")
        l_ntd = self.lbl("h2f_nd")
        l_nl = self.lbl("h2f_nl")
        e(f"{l_chk}:")
        e("    sub.u32 %r_cc, %r_nact, %r_cb;")
        for c in range(4):
            e(f"    setp.gt.u32 %p_c{c}, %r_cc, {c}; mov.u32 %r_cm{c}, 0;")
            e(f"    add.u32 %r_ci, %r_cb, {c}; mad.lo.u32 %r_a, %r_ci, 4, %r_sm;")
            e(f"    @%p_c{c} ld.shared.u32 %r_cm{c}, [%r_a];")
            e(f"    mad.wide.u32 %rd_xp, %r_cm{c}, 4096, %rd_X; mad.wide.u32 %rd_xp, %r_tid, 16, %rd_xp;")
            for half in (0, 2048):
                hoff = "" if half == 0 else "+2048"
                soff = c * 4096 + half
                e(f"    mov.u32 %r_x0, 0; mov.u32 %r_x1, 0; mov.u32 %r_x2, 0; mov.u32 %r_x3, 0;")
                e(f"    @%p_c{c} ld.global.ca.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_xp{hoff}];")
                e(f"    st.shared.v4.u32 [%r_xst+{soff}], {{%r_x0, %r_x1, %r_x2, %r_x3}};")
            e(f"    mov.f32 %f_bv{c}, {_F32_NINF}; mov.u32 %r_bi{c}, 0xFFFFFFFF;")
        e("    bar.sync 0; mov.u32 %r_nt, %r_nt_init;")

        e(f"{l_nt}:")
        e(f"    setp.ge.u32 %p_done, %r_nt, %r_NT; @%p_done bra {l_ntd};")
        e("    mad.wide.u32 %rd_hn, %r_nt, 8192, %rd_Hi4; mad.wide.u32 %rd_ln, %r_nt, 8192, %rd_Lo4;")
        e("    mad.wide.u32 %rd_sn, %r_nt, 256, %rd_S;")
        for c in range(4):
            e(f"    mov.f32 %f_s{c}_0, {_F32_ZERO}; mov.f32 %f_s{c}_1, {_F32_ZERO}; mov.f32 %f_s{c}_2, {_F32_ZERO};")
        e("    mov.u32 %r_n, 0;")
        e(f"{l_nl}:")
        e("    brev.b32 %r_skt, %r_n; shr.u32 %r_skt, %r_skt, 29;")
        e("    mad.wide.u32 %rd_hp, %r_skt, 512, %rd_hn; mad.wide.u32 %rd_lp, %r_skt, 512, %rd_ln;")
        e("    mad.wide.u32 %rd_sp, %r_skt, 16, %rd_sn; mad.lo.u32 %r_xs, %r_skt, 256, %r_xrd0;")
        for c in range(4):
            e(f"    mov.f32 %f_v{c}, {_F32_ZERO};")
        for step in (0, 8):
            wo, so, xo = step * 512, step * 16, step * 256
            wa = "" if wo == 0 else f"+{wo}"
            sa = "" if so == 0 else f"+{so}"
            e(f"    ld.global.cs.v4.u32 {{%r_ex_h0, %r_ex_h1, %r_ex_h2, %r_ex_h3}}, [%rd_hp{wa}];")
            e(f"    ld.global.cs.v4.u32 {{%r_ex_l0, %r_ex_l1, %r_ex_l2, %r_ex_l3}}, [%rd_lp{wa}];")
            e(f"    ld.global.cs.u16 %r_sc, [%rd_sp{sa}]; shl.b32 %r_sc, %r_sc, 16; mov.b32 %f_sc, %r_sc;")
            for c in range(4):
                e(f"    mov.f32 %f_gs{c}, {_F32_ZERO};")
            for g in range(4):
                e(f"    shl.b32 %r_ex_t, %r_ex_h{g}, 4;")
                e(f"    lop3.b32 %r_ex_e, %r_ex_t, %r_ex_l{g}, 0x0F0F0F0F, 0xD8;")
                e(f"    shr.u32 %r_ex_t, %r_ex_l{g}, 4;")
                e(f"    lop3.b32 %r_ex_o, %r_ex_h{g}, %r_ex_t, 0x0F0F0F0F, 0xD8;")
                for q in range(4):
                    src = "%r_ex_o" if (q & 1) else "%r_ex_e"
                    b = q >> 1
                    e(f"    prmt.b32 %r_ex_t, {src}, 0x4B000000, 0x{0x7440 | b:04X};")
                    e("    mov.b32 %f_q0, %r_ex_t; sub.rn.f32 %f_q0, %f_q0, 0f4B000080;")
                    e(f"    prmt.b32 %r_ex_t, {src}, 0x4B000000, 0x{0x7440 | (b + 2):04X};")
                    e("    mov.b32 %f_q1, %r_ex_t; sub.rn.f32 %f_q1, %f_q1, 0f4B000080;")
                    base_off = xo + g * 64 + q * 16
                    for c in range(4):
                        e(f"    @%p_c{c} ld.shared.u32 %r_rx, [%r_xs+{base_off + c * 4096}];")
                        e(f"    @%p_c{c} mov.b32 {{%h_0, %h_1}}, %r_rx;")
                        e(f"    @%p_c{c} cvt.f32.f16 %f_x0, %h_0; @%p_c{c} cvt.f32.f16 %f_x1, %h_1;")
                        e(f"    @%p_c{c} fma.rn.f32 %f_gs{c}, %f_q0, %f_x0, %f_gs{c};")
                        e(f"    @%p_c{c} fma.rn.f32 %f_gs{c}, %f_q1, %f_x1, %f_gs{c};")
            for c in range(4):
                e(f"    @%p_c{c} fma.rn.f32 %f_v{c}, %f_gs{c}, %f_sc, %f_v{c};")
        for lvl, mask in ((0, 1), (1, 3), (2, 7)):
            e(f"    and.b32 %r_t, %r_n, {mask}; setp.eq.u32 %p_fl, %r_t, {mask}; setp.eq.u32 %p_lf, %r_t, {mask >> 1};")
            for c in range(4):
                e(f"    and.pred %p_lc, %p_lf, %p_c{c}; and.pred %p_fc, %p_fl, %p_c{c};")
                e(f"    @%p_lc mov.f32 %f_s{c}_{lvl}, %f_v{c}; @%p_fc add.rn.f32 %f_v{c}, %f_s{c}_{lvl}, %f_v{c};")
        e(f"    add.u32 %r_n, %r_n, 1; setp.lt.u32 %p_nl, %r_n, 8; @%p_nl bra {l_nl};")

        e("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        for c in range(4):
            for off in (2, 1):
                e(f"    shfl.sync.bfly.b32 %f_sh, %f_v{c}, {off}, 31, 0xffffffff; add.rn.f32 %f_v{c}, %f_v{c}, %f_sh;")
            e(f"    setp.gt.f32 %p_gt, %f_v{c}, %f_bv{c}; setp.eq.f32 %p_eq, %f_v{c}, %f_bv{c};")
            e(f"    setp.lt.and.u32 %p_ti, %r_row, %r_bi{c}, %p_eq; or.pred %p_sw, %p_gt, %p_ti;")
            e(f"    selp.f32 %f_bv{c}, %f_v{c}, %f_bv{c}, %p_sw; selp.u32 %r_bi{c}, %r_row, %r_bi{c}, %p_sw;")
        e(f"    add.u32 %r_nt, %r_nt, %r_stride; bra {l_nt};")

        e(f"{l_ntd}:")
        for c in range(4):
            for off in (16, 8, 4):
                e(f"    shfl.sync.bfly.b32 %f_ov, %f_bv{c}, {off}, 31, 0xffffffff;")
                e(f"    shfl.sync.bfly.b32 %r_oi, %r_bi{c}, {off}, 31, 0xffffffff;")
                e(f"    setp.gt.f32 %p_gt, %f_ov, %f_bv{c}; setp.eq.f32 %p_eq, %f_ov, %f_bv{c};")
                e(f"    setp.lt.and.u32 %p_ti, %r_oi, %r_bi{c}, %p_eq; or.pred %p_sw, %p_gt, %p_ti;")
                e(f"    selp.f32 %f_bv{c}, %f_ov, %f_bv{c}, %p_sw; selp.u32 %r_bi{c}, %r_oi, %r_bi{c}, %p_sw;")
            e(f"    setp.ne.and.u32 %p_wr, %r_bi{c}, 0xFFFFFFFF, %p_l0; and.pred %p_wr, %p_wr, %p_c{c};")
            e(f"    setp.num.and.f32 %p_wr, %f_bv{c}, %f_bv{c}, %p_wr;")
            self._lo9_f32_to_ord(f"%f_bv{c}", "%r_bk_o")
            e(f"    not.b32 %r_bk_i, %r_bi{c}; mov.b64 %rd_bk_k, {{%r_bk_i, %r_bk_o}};")
            e(f"    mad.wide.u32 %rd_bk_p, %r_cm{c}, 8, %rd_BK;")
            e("    @%p_wr atom.global.max.u64 %rd_bk_old, [%rd_bk_p], %rd_bk_k;")

        e("    add.u32 %r_cb, %r_cb, 4; setp.lt.u32 %p_mc, %r_cb, %r_nact;")
        e("    @!%p_mc ret;")
        e(f"    bar.sync 0; bra {l_chk};")
        self.end_kernel()
