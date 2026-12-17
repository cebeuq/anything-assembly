#!/usr/bin/env python3
"""
Bare-Metal SM86 (RTX 3090, 270 W) High-M Prefill PTX Suite for Qwen4-35B-A3B.

Consumes the exact existing 21,365,933,312 B 8x128 lane-packed arena (zero repacking!).
Uses (b2) HMMA.16816.F16 fast kernels plus HMMA.16816.F32 exact reference kernels:
  - W8_G128 : 0x4800/0xC880 (q/128) over K=128, folding 128.0 * s_bf16 * 2^sh
  - W4_GPTQ : 0x5800/0xD808 (q/8) over g=32, folding 8.0 * s_bf16 * 2^sh
  - NVFP4   : prmt.b32 E2M1->FP16 high-byte LUT + mul-free shl-7 E4M3FN + HFMA2 K=64
  - Deterministic zero-atomic routing, grouped MoE, ordered reductions, C=64 WY GDN,
    GQA-packed 8x8 QSA FA2 (dense causal + sparse top-512), and QSA sparse indexer.

Zero red.global.add.f32 / atom.global.add.f32 (or .f16) anywhere in this module.
"""
import os, re, shutil, struct, subprocess, sys

_AASM_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _AASM_SRC not in sys.path:
    sys.path.insert(0, _AASM_SRC)
try:
    from anything_assembly.primitives.prefill import layout as _pf_layout
    from anything_assembly.primitives.prefill import pipeline as _pf_pipeline
    from anything_assembly.primitives.prefill import quant as _pf_quant
except Exception:
    _pf_layout = _pf_pipeline = _pf_quant = None


def f32_hex(val: float) -> str:
    return "0f" + struct.pack(">f", float(val)).hex().upper()


def xor_swizzle_offset(row: int, vec: int, pitch_vec: int) -> int:
    """Corrected XOR swizzle matching anything_assembly.primitives.prefill.layout.offset."""
    if _pf_layout is not None and hasattr(_pf_layout, "offset"):
        return _pf_layout.offset(row, vec, pitch_vec)
    v = min(8, pitch_vec)
    shift = (8 // v).bit_length() - 1
    delta = (row >> shift) & (v - 1)
    return 16 * (row * pitch_vec + (vec ^ delta))


def emit_cp_async_16(b, dst32: str, src64: str, valid_bytes=None, hint: str = "L2::128B"):
    if _pf_pipeline is not None and hasattr(_pf_pipeline, "emit_copy"):
        try:
            _pf_pipeline.emit_copy(b, dst32, src64, valid_bytes, hint)
            return
        except Exception:
            pass
    suf = f".{hint}" if hint else ""
    if valid_bytes is None:
        b.emit(f"    cp.async.cg.shared.global{suf} [{dst32}], [{src64}], 16;")
    else:
        b.emit(f"    cp.async.cg.shared.global{suf} [{dst32}], [{src64}], 16, {valid_bytes};")


def emit_ldmatrix(b, regs: list[str], addr: str, trans: bool = False):
    if _pf_pipeline is not None and hasattr(_pf_pipeline, "emit_ldmatrix"):
        try:
            _pf_pipeline.emit_ldmatrix(b, regs, addr, trans=trans)
            return
        except Exception:
            pass
    ts = ".trans" if trans else ""
    b.emit(f"    ldmatrix.sync.aligned.m8n8.x{len(regs)}{ts}.shared.b16 {{{', '.join(regs)}}}, [{addr}];")


def emit_mma(b, op: str, d: list[str], a: list[str], br: list[str], c: list[str]):
    if _pf_pipeline is not None and hasattr(_pf_pipeline, "emit_mma"):
        try:
            _pf_pipeline.emit_mma(b, op, d, a, br, c)
            return
        except Exception:
            pass
    b.emit(
        f"    mma.sync.aligned.{op} "
        f"{{{', '.join(d)}}}, {{{', '.join(a)}}}, {{{', '.join(br)}}}, {{{', '.join(c)}}};"
    )


def emit_e2m1_lut_pair_hi(b, w_reg: str, hiL: str, hiH: str):
    """Decode pack_u4_mma u32 (8 E2M1 nibbles: lo=[s0.c0,s0.c2,s1.c0,s1.c2], hi=[s0.c1,s0.c3,s1.c1,s1.c3])
    into exact normal IEEE FP16 high bytes (zero mul.f16x2, zero subnormals).
    Expects preloaded %r_clo=0x3E3C3800, %r_chi=0x46444240, %r_c80=0x80808080.
    """
    b.emit(f"    and.b32 %r_sel, {w_reg}, 0x7777; prmt.b32 %r_mag, %r_clo, %r_chi, %r_sel;")
    b.emit(f"    prmt.b32 %r_sgn, %r_c80, %r_c80, {w_reg}; shl.b32 %r_s7, %r_sgn, 7;")
    b.emit(f"    lop3.b32 {hiL}, %r_mag, %r_s7, %r_c80, 0xF8;")
    b.emit(f"    shr.u32 %r_wh, {w_reg}, 16; and.b32 %r_sel, %r_wh, 0x7777;")
    b.emit(f"    prmt.b32 %r_mag, %r_clo, %r_chi, %r_sel; prmt.b32 %r_sgn, %r_c80, %r_c80, %r_wh;")
    b.emit(f"    shl.b32 %r_s7, %r_sgn, 7; lop3.b32 {hiH}, %r_mag, %r_s7, %r_c80, 0xF8;")


def emit_e2m1_unpack_slice(b, hiL: str, hiH: str, sub: int, b0: str, b1: str):
    """Interleave pre-decoded FP16 high bytes into {b0={c0,c1}, b1={c2,c3}} f16x2 for slice sub in {0, 1}."""
    sel = "0x5140" if sub == 0 else "0x7362"
    b.emit(f"    prmt.b32 %r_ep, {hiL}, {hiH}, {sel};")
    b.emit(f"    prmt.b32 {b0}, %r_ep, %r_zero, 0x1404; prmt.b32 {b1}, %r_ep, %r_zero, 0x3424;")


class _BasePTXBuilder:
    def __init__(self):
        self.out = [
            ".version 8.0",
            ".target sm_86",
            ".address_size 64",
            "",
            ".extern .shared .align 128 .b8 dsmem[];",
            "",
        ]
        self._lbl = 0
        self._body: list[str] = []
        self._header: list[str] = []
        self._smem = 0

    def lbl(self, p: str = "L") -> str:
        self._lbl += 1
        return f"${p}_{self._lbl}"

    def emit(self, s: str):
        self._body.append(s)

    def begin_kernel(self, header_lines: list[str], smem_bytes: int = 0):
        self._header = header_lines
        self._smem = smem_bytes
        self._body = []

    def end_kernel(self):
        regs = {"b16": set(), "b32": set(), "b64": set(), "f32": set(), "pred": set()}
        pat = re.compile(r"%(h|r|rd|f|p)_[A-Za-z0-9_]+")
        for line in self._body:
            code = line.split("//", 1)[0]
            for m in pat.finditer(code):
                tok, k = m.group(0), m.group(1)
                if k == "h":
                    regs["b16"].add(tok)
                elif k == "r":
                    regs["b32"].add(tok)
                elif k == "rd":
                    regs["b64"].add(tok)
                elif k == "f":
                    regs["f32"].add(tok)
                elif k == "p":
                    regs["pred"].add(tok)
        self.out.extend(self._header)
        if self._smem > 0:
            self.out.append(f"    .shared .align 128 .b8 smem[{self._smem}];")
        for ty in ("b16", "b32", "b64", "f32", "pred"):
            if regs[ty]:
                self.out.append(f"    .reg .{ty} {', '.join(sorted(regs[ty]))};")
        self.out.extend(self._body)
        self.out.append("}\n")

    def emit_fast_sigmoid(self, dst: str, src: str):
        self.emit(f"    neg.f32 {dst}, {src}; mul.f32 {dst}, {dst}, 0f3FB8AA3B;")
        self.emit(f"    ex2.approx.ftz.f32 {dst}, {dst}; add.f32 {dst}, {dst}, 0f3F800000;")
        self.emit(f"    rcp.approx.ftz.f32 {dst}, {dst};")

    def emit_fast_silu(self, dst: str, src: str, tmp: str):
        self.emit_fast_sigmoid(tmp, src)
        self.emit(f"    mul.f32 {dst}, {src}, {tmp};")

    def emit_load_row_shift(self, rd_shift: str, r_row: str, f_out: str):
        """f_out = (rd_shift != 0) ? ldexpf(1.0f, Shift_i32[r_row]) : 1.0f."""
        l_sk = self.lbl("rsh")
        self.emit(f"    mov.f32 {f_out}, 0f3F800000; setp.eq.u64 %p_nsh, {rd_shift}, 0; @%p_nsh bra {l_sk};")
        self.emit(f"    mul.wide.u32 %rd_sho, {r_row}, 4; add.u64 %rd_shp, {rd_shift}, %rd_sho;")
        self.emit("    ld.global.ca.s32 %r_shv, [%rd_shp]; add.s32 %r_she, %r_shv, 127;")
        self.emit(f"    shl.b32 %r_she, %r_she, 23; mov.b32 {f_out}, %r_she;")
        self.emit(f"{l_sk}:")

    def emit_cta_swizzle_gm4(self):
        """Bijective group_m=4 L2 raster over (%ctaid.x, %ctaid.y) -> (%r_bx, %r_by)."""
        self.emit("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_by, %ctaid.y;")
        self.emit("    mov.u32 %r_gx, %nctaid.x; mov.u32 %r_gy, %nctaid.y;")
        self.emit("    mul.lo.u32 %r_t0, %r_by, %r_gx; add.u32 %r_t0, %r_t0, %r_bx;")
        self.emit("    shl.b32 %r_t1, %r_gx, 2; div.u32 %r_t2, %r_t0, %r_t1; shl.b32 %r_t3, %r_t2, 2;")
        self.emit("    sub.u32 %r_gh, %r_gy, %r_t3; min.u32 %r_gh, %r_gh, 4;")
        self.emit("    rem.u32 %r_t0, %r_t0, %r_t1; rem.u32 %r_t1, %r_t0, %r_gh;")
        self.emit("    add.u32 %r_by, %r_t3, %r_t1; div.u32 %r_bx, %r_t0, %r_gh;")

    def emit_cta_sum_256(self, f_reg: str, smem_off: int = 0):
        """Sum f_reg across 256 threads (8 warps) using smem[smem_off..smem_off+31], broadcast to all."""
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {f_reg}, {off}, 31, 0xffffffff; add.f32 {f_reg}, {f_reg}, %f_sh;")
        lw = self.lbl("cs")
        self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {lw};")
        self.emit(f"    shl.b32 %r_wo, %r_wid, 2; add.u32 %r_wo, %r_sbase, %r_wo; st.shared.f32 [%r_wo+{smem_off}], {f_reg};")
        self.emit(f"{lw}: bar.sync 0;")
        self.emit(f"    ld.shared.f32 {f_reg}, [%r_sbase+{smem_off}];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_st, [%r_sbase+{smem_off + w*4}]; add.f32 {f_reg}, {f_reg}, %f_st;")
        self.emit("    bar.sync 0;")

    def emit_cta_sum_128(self, f_reg: str, smem_off: int = 0):
        """Sum f_reg across 128 threads (4 warps) using smem[smem_off..smem_off+15], broadcast to all."""
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {f_reg}, {off}, 31, 0xffffffff; add.f32 {f_reg}, {f_reg}, %f_sh;")
        lw = self.lbl("cs4")
        self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {lw};")
        self.emit(f"    shl.b32 %r_wo, %r_wid, 2; add.u32 %r_wo, %r_sbase, %r_wo; st.shared.f32 [%r_wo+{smem_off}], {f_reg};")
        self.emit(f"{lw}: bar.sync 0;")
        self.emit(f"    ld.shared.f32 {f_reg}, [%r_sbase+{smem_off}];")
        for w in range(1, 4):
            self.emit(f"    ld.shared.f32 %f_st, [%r_sbase+{smem_off + w*4}]; add.f32 {f_reg}, {f_reg}, %f_st;")
        self.emit("    bar.sync 0;")

    # =========================================================================
    # 1. pf_row_pow2_shift_f16: lossless per-row pow2 downshift when amax > thresh
    #    Grid = (M, 1, 1), Block = (256, 1, 1). In-place safe (X_in == X_out).
    # =========================================================================
    def emit_pf_row_pow2_shift_f16(self):
        self.begin_kernel([
            ".visible .entry pf_row_pow2_shift_f16(",
            "    .param .u64 p_Xin, .param .u64 p_Xout, .param .u64 p_Shift,",
            "    .param .u32 p_M, .param .u32 p_K, .param .f32 p_Thresh",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_Xi, [p_Xin]; ld.param.u64 %rd_Xo, [p_Xout]; ld.param.u64 %rd_Sh, [p_Shift];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_K, [p_K]; ld.param.f32 %f_thr, [p_Thresh];")
        self.emit("    mov.u32 %r_m, %ctaid.x; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_m, %r_M; @%p_oob bra {l_ex};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mov.u32 %r_sbase, smem;")
        self.emit("    shl.b32 %r_rb, %r_K, 1; mul.wide.u32 %rd_mo, %r_m, %r_rb;")
        self.emit("    add.u64 %rd_ri, %rd_Xi, %rd_mo; add.u64 %rd_ro, %rd_Xo, %rd_mo;")

        self.emit("    mov.f32 %f_amx, 0f00000000; setp.eq.u32 %p_t0, %r_tid, 0;")
        self.emit("    cvt.u32.u64 %r_ari, %rd_ri; cvt.u32.u64 %r_aro, %rd_ro;")
        self.emit("    or.b32 %r_am, %r_ari, %r_aro; and.b32 %r_am, %r_am, 3;")
        self.emit("    and.b32 %r_ko, %r_K, 1; or.b32 %r_am, %r_am, %r_ko; setp.eq.u32 %p_al4, %r_am, 0;")
        l_s1 = self.lbl("s1"); l_s1l = self.lbl("s1l"); l_l1 = self.lbl("l1"); l_d1 = self.lbl("d1")
        self.emit(f"    @!%p_al4 bra {l_s1};")
        self.emit("    shl.b32 %r_k, %r_tid, 1;")
        self.emit(f"{l_l1}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_k, %r_K; @%p_d bra {l_d1};")
        self.emit("    mul.wide.u32 %rd_ko, %r_k, 2; add.u64 %rd_p, %rd_ri, %rd_ko; ld.global.ca.u32 %r_v, [%rd_p];")
        self.emit("    mov.b32 {%h_0, %h_1}, %r_v; cvt.f32.f16 %f_0, %h_0; cvt.f32.f16 %f_1, %h_1;")
        self.emit("    abs.f32 %f_0, %f_0; abs.f32 %f_1, %f_1; max.f32 %f_amx, %f_amx, %f_0; max.f32 %f_amx, %f_amx, %f_1;")
        self.emit(f"    add.u32 %r_k, %r_k, 512; bra {l_l1};")
        self.emit(f"{l_s1}: mov.u32 %r_k, %r_tid;")
        self.emit(f"{l_s1l}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_k, %r_K; @%p_d bra {l_d1};")
        self.emit("    mul.wide.u32 %rd_ko, %r_k, 2; add.u64 %rd_p, %rd_ri, %rd_ko; ld.global.ca.b16 %h_0, [%rd_p];")
        self.emit("    cvt.f32.f16 %f_0, %h_0; abs.f32 %f_0, %f_0; max.f32 %f_amx, %f_amx, %f_0;")
        self.emit(f"    add.u32 %r_k, %r_k, 256; bra {l_s1l};")
        self.emit(f"{l_d1}:")

        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_amx, {off}, 31, 0xffffffff; max.f32 %f_amx, %f_amx, %f_sh;")
        l_w = self.lbl("wm")
        self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {l_w};")
        self.emit("    shl.b32 %r_wo, %r_wid, 2; add.u32 %r_wo, %r_sbase, %r_wo; st.shared.f32 [%r_wo], %f_amx;")
        self.emit(f"{l_w}: bar.sync 0; ld.shared.f32 %f_amx, [%r_sbase];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_st, [%r_sbase+{w*4}]; max.f32 %f_amx, %f_amx, %f_st;")

        self.emit("    mov.u32 %r_sh, 0; mov.f32 %f_sc, 0f3F800000;")
        self.emit("    setp.gt.f32 %p_gt, %f_amx, %f_thr; setp.gt.and.f32 %p_gt, %f_thr, 0f00000000, %p_gt;")
        l_sd = self.lbl("shd")
        self.emit(f"    @!%p_gt bra {l_sd};")
        self.emit("    div.rn.f32 %f_rat, %f_amx, %f_thr; mov.b32 %r_rbits, %f_rat;")
        self.emit("    shr.u32 %r_re, %r_rbits, 23; and.b32 %r_re, %r_re, 0xFF; sub.s32 %r_sh, %r_re, 127;")
        self.emit("    and.b32 %r_rm, %r_rbits, 0x007FFFFF; setp.ne.u32 %p_fr, %r_rm, 0; @%p_fr add.s32 %r_sh, %r_sh, 1;")
        self.emit("    max.s32 %r_sh, %r_sh, 1; min.s32 %r_sh, %r_sh, 30;")
        self.emit("    sub.u32 %r_se, 127, %r_sh; shl.b32 %r_se, %r_se, 23; mov.b32 %f_sc, %r_se;")
        self.emit("    mul.rn.f32 %f_chk, %f_amx, %f_sc; setp.gt.f32 %p_bp, %f_chk, %f_thr;")
        self.emit("    @%p_bp add.u32 %r_sh, %r_sh, 1; @%p_bp min.s32 %r_sh, %r_sh, 30;")
        self.emit("    @%p_bp sub.u32 %r_se, 127, %r_sh; @%p_bp shl.b32 %r_se, %r_se, 23; @%p_bp mov.b32 %f_sc, %r_se;")
        self.emit(f"{l_sd}:")

        l_nws = self.lbl("nws")
        self.emit(f"    setp.ne.u64 %p_shok, %rd_Sh, 0; and.pred %p_ws, %p_t0, %p_shok; @!%p_ws bra {l_nws};")
        self.emit("    mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_sp, %rd_Sh, %rd_m4; st.global.u32 [%rd_sp], %r_sh;")
        self.emit(f"{l_nws}:")

        # Fast exit if in-place and sh == 0
        self.emit("    setp.eq.u32 %p_z, %r_sh, 0; setp.eq.u64 %p_ip, %rd_Xi, %rd_Xo; and.pred %p_done, %p_z, %p_ip;")
        self.emit(f"    @%p_done bra {l_ex};")

        l_s2 = self.lbl("s2"); l_s2l = self.lbl("s2l"); l_s2c = self.lbl("s2c")
        l_l2 = self.lbl("l2"); l_cp = self.lbl("cp")
        self.emit(f"    @!%p_al4 bra {l_s2};")
        self.emit("    shl.b32 %r_k, %r_tid, 1;")
        self.emit(f"{l_l2}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_k, %r_K; @%p_d bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_ko, %r_k, 2; add.u64 %rd_pi, %rd_ri, %rd_ko; add.u64 %rd_po, %rd_ro, %rd_ko;")
        self.emit("    ld.global.ca.u32 %r_v, [%rd_pi];")
        self.emit(f"    @%p_z bra {l_cp};")
        self.emit("    mov.b32 {%h_0, %h_1}, %r_v; cvt.f32.f16 %f_0, %h_0; cvt.f32.f16 %f_1, %h_1;")
        self.emit("    mul.rn.f32 %f_0, %f_0, %f_sc; mul.rn.f32 %f_1, %f_1, %f_sc;")
        self.emit("    cvt.rn.f16.f32 %h_0, %f_0; cvt.rn.f16.f32 %h_1, %f_1; mov.b32 %r_v, {%h_0, %h_1};")
        self.emit(f"{l_cp}: st.global.u32 [%rd_po], %r_v; add.u32 %r_k, %r_k, 512; bra {l_l2};")
        self.emit(f"{l_s2}: mov.u32 %r_k, %r_tid;")
        self.emit(f"{l_s2l}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_k, %r_K; @%p_d bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_ko, %r_k, 2; add.u64 %rd_pi, %rd_ri, %rd_ko; add.u64 %rd_po, %rd_ro, %rd_ko;")
        self.emit("    ld.global.ca.b16 %h_0, [%rd_pi];")
        self.emit(f"    @%p_z bra {l_s2c};")
        self.emit("    cvt.f32.f16 %f_0, %h_0; mul.rn.f32 %f_0, %f_0, %f_sc; cvt.rn.f16.f32 %h_0, %f_0;")
        self.emit(f"{l_s2c}: st.global.b16 [%rd_po], %h_0; add.u32 %r_k, %r_k, 256; bra {l_s2l};")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 2. Shared W8_G128 core (BM=64, BN=128, BK=64, 2 stages, 1_M x 8_N)
    #    Used by pf_gemm_w8_{f16,f32} and pf_hc_down_silu_{f16,f32}.
    # =========================================================================
    def _emit_w8_kloop_and_setup(self, acc_f16: bool, l_exit: str):
        self.emit("    mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, smem;")
        self.emit("    shl.b32 %r_m0, %r_by, 6;")
        self.emit(f"    setp.ge.u32 %p_moob, %r_m0, %r_M; @%p_moob bra {l_exit};")
        self.emit("    shl.b32 %r_nt0, %r_bx, 4; mad.lo.u32 %r_nt0, %r_wid, 2, %r_nt0; add.u32 %r_nt1, %r_nt0, 1;")
        self.emit("    setp.lt.u32 %p_n0, %r_nt0, %r_NT; setp.lt.u32 %p_n1, %r_nt1, %r_NT;")
        self.emit("    shr.u32 %r_KT, %r_K, 7;")

        # Weight & scale pointers (per nt: KT*1024 B W, KT*16 B S)
        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 1024; shl.b32 %r_sstr, %r_KT, 4;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 32; shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")
        for ni in (0, 1):
            self.emit(f"    mul.wide.u32 %rd_nw, %r_nt{ni}, %r_wstr; add.u64 %rd_wp{ni}, %rd_W, %rd_nw; add.u64 %rd_wp{ni}, %rd_wp{ni}, %rd_lw;")
            self.emit(f"    mul.wide.u32 %rd_ns, %r_nt{ni}, %r_sstr; add.u64 %rd_sp{ni}, %rd_S, %rd_ns; add.u64 %rd_sp{ni}, %rd_sp{ni}, %rd_sco;")

        # cp.async.cg setup: 64x64 f16 = 512 vecs (P=8, 128 B/row), 2 vecs/thread
        self.emit("    shr.u32 %r_cr, %r_tid, 3; and.b32 %r_cv, %r_tid, 7;")
        self.emit("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        self.emit("    shl.b32 %r_co0, %r_cr, 7; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs;")
        self.emit("    add.u32 %r_cps0, %r_sbase, %r_co0; add.u32 %r_cps1, %r_cps0, 4096;")
        self.emit("    shl.b32 %r_rb, %r_K, 1; shl.b32 %r_vb, %r_cv, 4; cvt.u64.u32 %rd_vb, %r_vb;")
        self.emit("    add.u32 %r_mg0, %r_m0, %r_cr; setp.lt.u32 %p_v0, %r_mg0, %r_M; selp.u32 %r_sz0, 16, 0, %p_v0;")
        self.emit("    mul.wide.u32 %rd_t, %r_mg0, %r_rb; add.u64 %rd_t, %rd_X, %rd_t; add.u64 %rd_t, %rd_t, %rd_vb; selp.u64 %rd_ga0, %rd_t, %rd_X, %p_v0;")
        self.emit("    add.u32 %r_mg1, %r_mg0, 32; setp.lt.u32 %p_v1, %r_mg1, %r_M; selp.u32 %r_sz1, 16, 0, %p_v1;")
        self.emit("    mul.wide.u32 %rd_t, %r_mg1, %r_rb; add.u64 %rd_t, %rd_X, %rd_t; add.u64 %rd_t, %rd_t, %rd_vb; selp.u64 %rd_ga1, %rd_t, %rd_X, %p_v1;")

        # ldmatrix.x4 relative offset (P=8, 128 B/row): 16 * ((lane&15)*8 + ((lane>>4) ^ (lane&7)))
        self.emit("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        self.emit("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 7; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")

        for mi in range(4):
            for ni in (0, 1):
                for j in range(4):
                    self.emit(f"    mov.f32 %f_acc_{mi}_{ni}_{j}, 0f00000000;")

        self.emit("    mov.b32 %r_zero, 0;")
        if acc_f16:
            self.emit("    mov.b32 %r_c48, 0x00000048; mov.b32 %r_cm9, 0xC880C880;")
        else:
            self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")

        l_kd = self.lbl("kdone")
        self.emit(f"    setp.eq.u32 %p_kz, %r_KT, 0; @%p_kz bra {l_kd};")

        # Prologue: issue kb=0 into stage 0
        emit_cp_async_16(self, "%r_cps0", "%rd_ga0", "%r_sz0")
        emit_cp_async_16(self, "%r_cps1", "%rd_ga1", "%r_sz1")
        self.emit("    cp.async.commit_group; add.u64 %rd_ga0, %rd_ga0, 128; add.u64 %rd_ga1, %rd_ga1, 128;")

        self.emit("    mov.u32 %r_kt, 0;")
        l_kl = self.lbl("kloop")
        self.emit(f"{l_kl}:")
        # --- Half 0: stage 0 (offset 0) ---
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self.emit("    add.u32 %r_d0, %r_cps0, 8192; add.u32 %r_d1, %r_cps1, 8192;")
        emit_cp_async_16(self, "%r_d0", "%rd_ga0", "%r_sz0")
        emit_cp_async_16(self, "%r_d1", "%rd_ga1", "%r_sz1")
        self.emit("    cp.async.commit_group; add.u64 %rd_ga0, %rd_ga0, 128; add.u64 %rd_ga1, %rd_ga1, 128;")

        self.emit("    mov.u32 %r_w0_0, 0; mov.u32 %r_w0_1, 0; mov.u32 %r_w0_2, 0; mov.u32 %r_w0_3, 0;")
        self.emit("    mov.u32 %r_w1_0, 0; mov.u32 %r_w1_1, 0; mov.u32 %r_w1_2, 0; mov.u32 %r_w1_3, 0;")
        self.emit("    @%p_n0 ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0];")
        self.emit("    @%p_n1 ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1];")

        for ks in range(4):
            for ni in (0, 1):
                if acc_f16:
                    self.emit(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{ks}, %r_c48, 0x4140; add.f16x2 %r_b{ni}0, %r_b{ni}0, %r_cm9;")
                    self.emit(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{ks}, %r_c48, 0x4342; add.f16x2 %r_b{ni}1, %r_b{ni}1, %r_cm9;")
                else:
                    self.emit(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{ks}, %r_c6400, 0x5150; sub.f16x2 %r_b{ni}0, %r_b{ni}0, %r_c6480;")
                    self.emit(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{ks}, %r_c6400, 0x5352; sub.f16x2 %r_b{ni}1, %r_b{ni}1, %r_c6480;")
            self.emit(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_sbase, %r_lk;")
            for mi in range(4):
                emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk+{mi*2048}" if mi else "%r_lk")
                for ni in (0, 1):
                    if acc_f16:
                        d = [f"%r_h_{mi}_{ni}_0", f"%r_h_{mi}_{ni}_1"]
                        c = ["%r_zero", "%r_zero"] if ks == 0 else d
                        emit_mma(self, "m16n8k16.row.col.f16.f16.f16.f16", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], c)
                    else:
                        d = [f"%f_c_{mi}_{ni}_{j}" for j in range(4)]
                        if ks == 0:
                            for r in d:
                                self.emit(f"    mov.f32 {r}, 0f00000000;")
                        emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], d)

        # --- Half 1: stage 1 (offset 8192) ---
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self.emit("    add.u32 %r_ktn, %r_kt, 1; setp.lt.u32 %p_more, %r_ktn, %r_KT;")
        l_npf = self.lbl("npf")
        self.emit(f"    @!%p_more bra {l_npf};")
        emit_cp_async_16(self, "%r_cps0", "%rd_ga0", "%r_sz0")
        emit_cp_async_16(self, "%r_cps1", "%rd_ga1", "%r_sz1")
        self.emit("    cp.async.commit_group; add.u64 %rd_ga0, %rd_ga0, 128; add.u64 %rd_ga1, %rd_ga1, 128;")
        self.emit(f"{l_npf}:")

        self.emit("    mov.u32 %r_w0_0, 0; mov.u32 %r_w0_1, 0; mov.u32 %r_w0_2, 0; mov.u32 %r_w0_3, 0;")
        self.emit("    mov.u32 %r_w1_0, 0; mov.u32 %r_w1_1, 0; mov.u32 %r_w1_2, 0; mov.u32 %r_w1_3, 0;")
        self.emit("    mov.u32 %r_sc0, 0; mov.u32 %r_sc1, 0;")
        self.emit("    @%p_n0 ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp0+16];")
        self.emit("    @%p_n1 ld.global.ca.v4.u32 {%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}, [%rd_wp1+16];")
        self.emit("    @%p_n0 ld.global.ca.u32 %r_sc0, [%rd_sp0];")
        self.emit("    @%p_n1 ld.global.ca.u32 %r_sc1, [%rd_sp1];")
        self.emit("    add.u64 %rd_wp0, %rd_wp0, 1024; add.u64 %rd_wp1, %rd_wp1, 1024;")
        self.emit("    add.u64 %rd_sp0, %rd_sp0, 16; add.u64 %rd_sp1, %rd_sp1, 16;")

        for ks in range(4):
            for ni in (0, 1):
                if acc_f16:
                    self.emit(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{ks}, %r_c48, 0x4140; add.f16x2 %r_b{ni}0, %r_b{ni}0, %r_cm9;")
                    self.emit(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{ks}, %r_c48, 0x4342; add.f16x2 %r_b{ni}1, %r_b{ni}1, %r_cm9;")
                else:
                    self.emit(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{ks}, %r_c6400, 0x5150; sub.f16x2 %r_b{ni}0, %r_b{ni}0, %r_c6480;")
                    self.emit(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{ks}, %r_c6400, 0x5352; sub.f16x2 %r_b{ni}1, %r_b{ni}1, %r_c6480;")
            self.emit(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_sbase, %r_lk;")
            for mi in range(4):
                emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk+{8192 + mi*2048}")
                for ni in (0, 1):
                    if acc_f16:
                        d = [f"%r_h_{mi}_{ni}_0", f"%r_h_{mi}_{ni}_1"]
                        emit_mma(self, "m16n8k16.row.col.f16.f16.f16.f16", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], d)
                    else:
                        d = [f"%f_c_{mi}_{ni}_{j}" for j in range(4)]
                        emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], d)

        # Scale & promote K=128 tile to FP32 master accumulators
        for ni in (0, 1):
            self.emit(f"    shl.b32 %r_st0, %r_sc{ni}, 16; mov.b32 %f_s{ni}0, %r_st0;")
            self.emit(f"    and.b32 %r_st1, %r_sc{ni}, 0xFFFF0000; mov.b32 %f_s{ni}1, %r_st1;")
            if acc_f16:
                self.emit(f"    mul.f32 %f_s{ni}0, %f_s{ni}0, 0f43000000; mul.f32 %f_s{ni}1, %f_s{ni}1, 0f43000000;")
        for mi in range(4):
            for ni in (0, 1):
                if acc_f16:
                    self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_0; cvt.f32.f16 %f_p0, %h_0; cvt.f32.f16 %f_p1, %h_1;")
                    self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_1; cvt.f32.f16 %f_p2, %h_0; cvt.f32.f16 %f_p3, %h_1;")
                    self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_p0, %f_s{ni}0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_p1, %f_s{ni}1, %f_acc_{mi}_{ni}_1;")
                    self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_p2, %f_s{ni}0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_p3, %f_s{ni}1, %f_acc_{mi}_{ni}_3;")
                else:
                    self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_c_{mi}_{ni}_0, %f_s{ni}0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_c_{mi}_{ni}_1, %f_s{ni}1, %f_acc_{mi}_{ni}_1;")
                    self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_c_{mi}_{ni}_2, %f_s{ni}0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_c_{mi}_{ni}_3, %f_s{ni}1, %f_acc_{mi}_{ni}_3;")

        self.emit(f"    mov.u32 %r_kt, %r_ktn; @%p_more bra {l_kl};")
        self.emit(f"{l_kd}:")

    def emit_pf_gemm_w8(self, acc_f16: bool):
        name = "pf_gemm_w8_f16" if acc_f16 else "pf_gemm_w8_f32"
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_X, .param .u64 p_Out,",
            "    .param .u64 p_Shift, .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_Npad8",
            ")",
            ".reqntid 256, 1, 1",
            ".maxnreg 128",
            "{",
        ], smem_bytes=16384)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_O, [p_Out]; ld.param.u64 %rd_Sh, [p_Shift];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_N, [p_N]; ld.param.u32 %r_K, [p_K]; ld.param.u32 %r_Np, [p_Npad8];")
        self.emit("    setp.eq.u32 %p_npz, %r_Np, 0; add.u32 %r_t0, %r_N, 7; selp.u32 %r_Np, %r_t0, %r_Np, %p_npz; shr.u32 %r_NT, %r_Np, 3;")
        self.emit_cta_swizzle_gm4()
        l_w8ex = self.lbl("w8ex")
        self._emit_w8_kloop_and_setup(acc_f16, l_w8ex)
        self.emit("    shl.b32 %r_t2, %r_tid4, 1;")
        for mi in range(4):
            for ri, r_off in ((0, 0), (1, 8)):
                l_rs = self.lbl("rs")
                self.emit(f"    add.u32 %r_row, %r_m0, %r_gid; add.u32 %r_row, %r_row, {mi*16 + r_off};")
                self.emit(f"    setp.ge.u32 %p_ro, %r_row, %r_M; @%p_ro bra {l_rs};")
                self.emit_load_row_shift("%rd_Sh", "%r_row", "%f_rsh")
                self.emit("    mul.wide.u32 %rd_rb, %r_row, %r_N; shl.b64 %rd_rb, %rd_rb, 2; add.u64 %rd_rb, %rd_O, %rd_rb;")
                for ni in (0, 1):
                    f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                    l_cs = self.lbl("cs"); l_c1 = self.lbl("c1")
                    self.emit(f"    shl.b32 %r_col, %r_nt{ni}, 3; add.u32 %r_col, %r_col, %r_t2;")
                    self.emit(f"    setp.ge.u32 %p_co, %r_col, %r_N; @%p_co bra {l_cs};")
                    self.emit(f"    mul.rn.f32 %f_v0, {f0}, %f_rsh; mul.rn.f32 %f_v1, {f1}, %f_rsh;")
                    self.emit("    mul.wide.u32 %rd_co, %r_col, 4; add.u64 %rd_op, %rd_rb, %rd_co;")
                    self.emit(f"    add.u32 %r_col1, %r_col, 1; setp.ge.u32 %p_c1, %r_col1, %r_N; @%p_c1 bra {l_c1};")
                    self.emit(f"    st.global.v2.f32 [%rd_op], {{%f_v0, %f_v1}}; bra {l_cs};")
                    self.emit(f"{l_c1}: st.global.f32 [%rd_op], %f_v0;")
                    self.emit(f"{l_cs}:")
                self.emit(f"{l_rs}:")
        self.emit(f"{l_w8ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 3. pf_hc_down_silu_{f16,f32}: W [264,8192] (or [256,8192]), K=8192
    #    Cols 0..255 -> silu(val/4.0) f16 Bot_f16[M, 256]
    #    Cols 256..259 -> 2*sigmoid(val/4.0) f32 Inj_f32[M, 4] if has_inj
    #    Grid = (3, ceil(M/64), 1), Block = (256, 1, 1).
    # =========================================================================
    def emit_pf_hc_down_silu(self, acc_f16: bool):
        name = "pf_hc_down_silu_f16" if acc_f16 else "pf_hc_down_silu_f32"
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_Xn,",
            "    .param .u64 p_Bot, .param .u64 p_Inj, .param .u64 p_Shift,",
            "    .param .u32 p_M, .param .u32 p_HasInj",
            ")",
            ".reqntid 256, 1, 1",
            ".maxnreg 128",
            "{",
        ], smem_bytes=16384)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_X, [p_Xn];")
        self.emit("    ld.param.u64 %rd_Bot, [p_Bot]; ld.param.u64 %rd_Inj, [p_Inj]; ld.param.u64 %rd_Sh, [p_Shift];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_HI, [p_HasInj];")
        self.emit("    mov.u32 %r_K, 8192; setp.ne.u32 %p_hi, %r_HI, 0; selp.u32 %r_NT, 33, 32, %p_hi;")
        self.emit("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_by, %ctaid.y;")
        l_ex = self.lbl("ex")
        self.emit(f"    shl.b32 %r_ntb, %r_bx, 4; setp.ge.u32 %p_bxo, %r_ntb, %r_NT; @%p_bxo bra {l_ex};")
        self._emit_w8_kloop_and_setup(acc_f16, l_ex)
        self.emit("    shl.b32 %r_t2, %r_tid4, 1;")
        for mi in range(4):
            for ri, r_off in ((0, 0), (1, 8)):
                l_rs = self.lbl("rs")
                self.emit(f"    add.u32 %r_row, %r_m0, %r_gid; add.u32 %r_row, %r_row, {mi*16 + r_off};")
                self.emit(f"    setp.ge.u32 %p_ro, %r_row, %r_M; @%p_ro bra {l_rs};")
                self.emit_load_row_shift("%rd_Sh", "%r_row", "%f_rsh")
                self.emit("    mul.f32 %f_rsh4, %f_rsh, 0f3E800000;")  # rsh / 4.0
                for ni in (0, 1):
                    f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                    l_cs = self.lbl("cs"); l_ij = self.lbl("ij")
                    self.emit(f"    shl.b32 %r_col, %r_nt{ni}, 3; add.u32 %r_col, %r_col, %r_t2;")
                    self.emit(f"    setp.ge.u32 %p_co, %r_col, 260; @%p_co bra {l_cs};")
                    self.emit(f"    mul.rn.f32 %f_v0, {f0}, %f_rsh4; mul.rn.f32 %f_v1, {f1}, %f_rsh4;")
                    self.emit(f"    setp.ge.u32 %p_gij, %r_col, 256; @%p_gij bra {l_ij};")
                    self.emit_fast_silu("%f_v0", "%f_v0", "%f_st")
                    self.emit_fast_silu("%f_v1", "%f_v1", "%f_st")
                    self.emit("    cvt.rn.f16.f32 %h_0, %f_v0; cvt.rn.f16.f32 %h_1, %f_v1; mov.b32 %r_o, {%h_0, %h_1};")
                    self.emit("    mad.lo.u32 %r_bi, %r_row, 256, %r_col; mul.wide.u32 %rd_bo, %r_bi, 2;")
                    self.emit(f"    add.u64 %rd_bp, %rd_Bot, %rd_bo; st.global.u32 [%rd_bp], %r_o; bra {l_cs};")
                    self.emit(f"{l_ij}:")
                    self.emit(f"    @!%p_hi bra {l_cs}; setp.eq.u64 %p_ijn, %rd_Inj, 0; @%p_ijn bra {l_cs};")
                    self.emit_fast_sigmoid("%f_v0", "%f_v0")
                    self.emit_fast_sigmoid("%f_v1", "%f_v1")
                    self.emit("    mul.f32 %f_v0, %f_v0, 0f40000000; mul.f32 %f_v1, %f_v1, 0f40000000;")
                    self.emit("    sub.u32 %r_ic, %r_col, 256; mad.lo.u32 %r_ii, %r_row, 4, %r_ic; mul.wide.u32 %rd_io, %r_ii, 4;")
                    self.emit("    add.u64 %rd_ip, %rd_Inj, %rd_io; st.global.v2.f32 [%rd_ip], {%f_v0, %f_v1};")
                    self.emit(f"{l_cs}:")
                self.emit(f"{l_rs}:")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 4. pf_hc_up_mix_{f16,f32}: W [8192, 256], Mixed[m, d] = 0.25 * sum_s sigmoid(up_s) * Xn_s
    #    Grid = (16, ceil(M/64), 1) (4 iters of 32 cols reusing staged Bot) or (64, ceil(M/64), 1).
    #    Block = (256, 1, 1) (8 warps = 4 streams x 2 N-tiles of 8 -> 32 d-cols/iter).
    #    smem[40960]: Bot[64, 256] f16 (0..32767) + red[4, 16, 32] f32 (32768..40959).
    # =========================================================================
    def emit_pf_hc_up_mix(self, acc_f16: bool):
        name = "pf_hc_up_mix_f16" if acc_f16 else "pf_hc_up_mix_f32"
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_Bot,",
            "    .param .u64 p_Xn, .param .u64 p_Mixed, .param .u32 p_M,",
            "    .param .u64 p_Shift",
            ")",
            ".reqntid 256, 1, 1",
            ".maxnreg 128",
            "{",
        ], smem_bytes=40960)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_Bot, [p_Bot];")
        self.emit("    ld.param.u64 %rd_Xn, [p_Xn]; ld.param.u64 %rd_Mix, [p_Mixed]; ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_gx, %nctaid.x; mov.u32 %r_by, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, smem;")
        self.emit("    shl.b32 %r_m0, %r_by, 6;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_moob, %r_m0, %r_M; @%p_moob bra {l_ex};")

        # Load full Bot[m0..m0+63, 0..255] (32768 B) ONCE into smem[0..32767] (two 64x128 P=16 XOR-swizzled tiles)
        self.emit("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15;")
        self.emit("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        self.emit("    shl.b32 %r_co, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co, %r_co, %r_cs; add.u32 %r_cps, %r_sbase, %r_co;")
        self.emit("    shl.b32 %r_vb, %r_cv, 4; cvt.u64.u32 %rd_vb, %r_vb;")
        for it in range(4):
            self.emit(f"    add.u32 %r_mg, %r_m0, %r_cr; add.u32 %r_mg, %r_mg, {it*16}; setp.lt.u32 %p_v, %r_mg, %r_M; selp.u32 %r_sz, 16, 0, %p_v;")
            self.emit("    mul.wide.u32 %rd_t, %r_mg, 512; add.u64 %rd_t, %rd_Bot, %rd_t; add.u64 %rd_t, %rd_t, %rd_vb; selp.u64 %rd_g, %rd_t, %rd_Bot, %p_v;")
            emit_cp_async_16(self, f"%r_cps+{it*4096}" if it else "%r_cps", "%rd_g", "%r_sz")
            emit_cp_async_16(self, f"%r_cps+{16384 + it*4096}", "%rd_g+256", "%r_sz")
        self.emit("    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;")

        self.emit("    shr.u32 %r_s, %r_wid, 1; and.b32 %r_sub, %r_wid, 1;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 32; shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")
        self.emit("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        self.emit("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")
        self.emit("    shl.b32 %r_t2, %r_tid4, 1; shl.b32 %r_sb, %r_s, 11; add.u32 %r_sb, %r_sbase, %r_sb;")
        self.emit("    mul.wide.u32 %rd_xs, %r_s, 4096; shr.u32 %r_rl0, %r_tid, 5; and.b32 %r_clt, %r_tid, 31;")
        self.emit("    mov.b32 %r_zero, 0;")
        if acc_f16:
            self.emit("    mov.b32 %r_c48, 0x00000048; mov.b32 %r_cm9, 0xC880C880;")
        else:
            self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")

        l_bxl = self.lbl("bxl")
        self.emit(f"{l_bxl}: setp.ge.u32 %p_bxd, %r_bx, 64; @%p_bxd bra {l_ex};")
        # Warp mapping: s = wid >> 1, sub = wid & 1, nt0 = s*256 + bx*4 + sub*2, nt1 = nt0 + 1
        self.emit("    shl.b32 %r_nt0, %r_s, 8; mad.lo.u32 %r_nt0, %r_bx, 4, %r_nt0; mad.lo.u32 %r_nt0, %r_sub, 2, %r_nt0; add.u32 %r_nt1, %r_nt0, 1;")
        for ni in (0, 1):
            self.emit(f"    mul.wide.u32 %rd_nw, %r_nt{ni}, 2048; add.u64 %rd_wp{ni}, %rd_W, %rd_nw; add.u64 %rd_wp{ni}, %rd_wp{ni}, %rd_lw;")
            self.emit(f"    mul.wide.u32 %rd_ns, %r_nt{ni}, 32; add.u64 %rd_sp{ni}, %rd_S, %rd_ns; add.u64 %rd_sp{ni}, %rd_sp{ni}, %rd_sco;")

        for mi in range(4):
            for ni in (0, 1):
                for j in range(4):
                    self.emit(f"    mov.f32 %f_acc_{mi}_{ni}_{j}, 0f00000000;")

        for kt_val in (0, 1):
            t_off = kt_val * 16384
            self.emit(f"    ld.global.ca.u32 %r_sc0, [%rd_sp0+{kt_val*16}]; ld.global.ca.u32 %r_sc1, [%rd_sp1+{kt_val*16}];")
            for half in (0, 1):
                self.emit(f"    ld.global.ca.v4.u32 {{%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}}, [%rd_wp0+{kt_val*1024 + half*16}];")
                self.emit(f"    ld.global.ca.v4.u32 {{%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}}, [%rd_wp1+{kt_val*1024 + half*16}];")
                for sub_k in range(4):
                    ks = half * 4 + sub_k
                    for ni in (0, 1):
                        if acc_f16:
                            self.emit(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{sub_k}, %r_c48, 0x4140; add.f16x2 %r_b{ni}0, %r_b{ni}0, %r_cm9;")
                            self.emit(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{sub_k}, %r_c48, 0x4342; add.f16x2 %r_b{ni}1, %r_b{ni}1, %r_cm9;")
                        else:
                            self.emit(f"    prmt.b32 %r_b{ni}0, %r_w{ni}_{sub_k}, %r_c6400, 0x5150; sub.f16x2 %r_b{ni}0, %r_b{ni}0, %r_c6480;")
                            self.emit(f"    prmt.b32 %r_b{ni}1, %r_w{ni}_{sub_k}, %r_c6400, 0x5352; sub.f16x2 %r_b{ni}1, %r_b{ni}1, %r_c6480;")
                    self.emit(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_sbase, %r_lk;")
                    for mi in range(4):
                        emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk+{t_off + mi*4096}")
                        for ni in (0, 1):
                            if acc_f16:
                                d = [f"%r_h_{mi}_{ni}_0", f"%r_h_{mi}_{ni}_1"]
                                c = ["%r_zero", "%r_zero"] if ks == 0 else d
                                emit_mma(self, "m16n8k16.row.col.f16.f16.f16.f16", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], c)
                            else:
                                d = [f"%f_c_{mi}_{ni}_{j}" for j in range(4)]
                                if ks == 0:
                                    for r in d:
                                        self.emit(f"    mov.f32 {r}, 0f00000000;")
                                emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], d)
            for ni in (0, 1):
                self.emit(f"    shl.b32 %r_st0, %r_sc{ni}, 16; mov.b32 %f_s{ni}0, %r_st0;")
                self.emit(f"    and.b32 %r_st1, %r_sc{ni}, 0xFFFF0000; mov.b32 %f_s{ni}1, %r_st1;")
                if acc_f16:
                    self.emit(f"    mul.f32 %f_s{ni}0, %f_s{ni}0, 0f43000000; mul.f32 %f_s{ni}1, %f_s{ni}1, 0f43000000;")
            for mi in range(4):
                for ni in (0, 1):
                    if acc_f16:
                        self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_0; cvt.f32.f16 %f_p0, %h_0; cvt.f32.f16 %f_p1, %h_1;")
                        self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_1; cvt.f32.f16 %f_p2, %h_0; cvt.f32.f16 %f_p3, %h_1;")
                        self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_p0, %f_s{ni}0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_p1, %f_s{ni}1, %f_acc_{mi}_{ni}_1;")
                        self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_p2, %f_s{ni}0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_p3, %f_s{ni}1, %f_acc_{mi}_{ni}_3;")
                    else:
                        self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_c_{mi}_{ni}_0, %f_s{ni}0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_c_{mi}_{ni}_1, %f_s{ni}1, %f_acc_{mi}_{ni}_1;")
                        self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_c_{mi}_{ni}_2, %f_s{ni}0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_c_{mi}_{ni}_3, %f_s{ni}1, %f_acc_{mi}_{ni}_3;")

        # Epilogue: reduce 4 streams one mi (16 rows x 32 cols) at a time in smem[32768..40959] (Bot stays intact!)
        self.emit("    shl.b32 %r_d0, %r_bx, 5; add.u32 %r_dgt, %r_d0, %r_clt; mul.wide.u32 %rd_dot, %r_dgt, 2;")
        for mi in range(4):
            self.emit("    bar.sync 0;")
            for ri, r_off in ((0, 0), (1, 8)):
                l_sk = self.lbl("msk")
                self.emit(f"    add.u32 %r_rl, %r_gid, {r_off}; add.u32 %r_mg, %r_m0, %r_rl; add.u32 %r_mg, %r_mg, {mi*16};")
                self.emit(f"    setp.ge.u32 %p_o, %r_mg, %r_M; @%p_o bra {l_sk};")
                self.emit("    ld.param.u64 %rd_Sh, [p_Shift];")
                self.emit_load_row_shift("%rd_Sh", "%r_mg", "%f_rsh")
                self.emit("    mul.wide.u32 %rd_xm, %r_mg, 16384; add.u64 %rd_xb, %rd_Xn, %rd_xm; add.u64 %rd_xb, %rd_xb, %rd_xs;")
                self.emit("    shl.b32 %r_sro, %r_rl, 7; add.u32 %r_sro, %r_sb, %r_sro;")
                for ni in (0, 1):
                    f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                    self.emit(f"    shl.b32 %r_cl, %r_sub, 4; add.u32 %r_cl, %r_cl, %r_t2; add.u32 %r_cl, %r_cl, {ni*8};")
                    self.emit("    add.u32 %r_dg, %r_d0, %r_cl; mul.wide.u32 %rd_do, %r_dg, 2; add.u64 %rd_xp, %rd_xb, %rd_do;")
                    self.emit("    ld.global.ca.u32 %r_x01, [%rd_xp]; mov.b32 {%h_0, %h_1}, %r_x01; cvt.f32.f16 %f_x0, %h_0; cvt.f32.f16 %f_x1, %h_1;")
                    self.emit(f"    mul.rn.f32 %f_u0, {f0}, %f_rsh; mul.rn.f32 %f_u1, {f1}, %f_rsh;")
                    self.emit_fast_sigmoid("%f_sg0", "%f_u0")
                    self.emit_fast_sigmoid("%f_sg1", "%f_u1")
                    self.emit("    mul.f32 %f_p0, %f_sg0, %f_x0; mul.f32 %f_p1, %f_sg1, %f_x1;")
                    self.emit("    shl.b32 %r_clo, %r_cl, 2; add.u32 %r_sp, %r_sro, %r_clo; st.shared.v2.f32 [%r_sp+32768], {%f_p0, %f_p1};")
                self.emit(f"{l_sk}:")
            self.emit("    bar.sync 0;")
            for it in (0, 1):
                l_st = self.lbl("mst")
                self.emit(f"    add.u32 %r_rl, %r_rl0, {it*8}; add.u32 %r_mg, %r_m0, %r_rl; add.u32 %r_mg, %r_mg, {mi*16};")
                self.emit(f"    setp.ge.u32 %p_o, %r_mg, %r_M; @%p_o bra {l_st};")
                self.emit("    shl.b32 %r_sp, %r_rl, 7; mad.lo.u32 %r_sp, %r_clt, 4, %r_sp; add.u32 %r_sp, %r_sbase, %r_sp;")
                self.emit("    ld.shared.f32 %f_m, [%r_sp+32768]; ld.shared.f32 %f_t, [%r_sp+34816]; add.rn.f32 %f_m, %f_m, %f_t;")
                self.emit("    ld.shared.f32 %f_t, [%r_sp+36864]; add.rn.f32 %f_m, %f_m, %f_t; ld.shared.f32 %f_t, [%r_sp+38912]; add.rn.f32 %f_m, %f_m, %f_t;")
                self.emit("    mul.f32 %f_m, %f_m, 0f3E800000; cvt.rn.f16.f32 %h_o, %f_m;")
                self.emit("    mul.wide.u32 %rd_mo, %r_mg, 4096; add.u64 %rd_op, %rd_Mix, %rd_mo; add.u64 %rd_op, %rd_op, %rd_dot; st.global.u16 [%rd_op], %h_o;")
                self.emit(f"{l_st}:")
        self.emit(f"    add.u32 %r_bx, %r_bx, %r_gx; bra {l_bxl};")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 5. pf_gemm_w4_{f16,f32}: W4_GPTQ g=32 (BM=64, BN=128, BK=128, 2 stages)
    #    Grid = (ceil(N/128), ceil(M/64), 1), Block = (256, 1, 1).
    # =========================================================================
    def emit_pf_gemm_w4(self, acc_f16: bool):
        # CUDA 12.8 uses 114/110 registers uncapped and spills both variants at .maxnreg 128.
        name = "pf_gemm_w4_f16" if acc_f16 else "pf_gemm_w4_f32"
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_X, .param .u64 p_Out,",
            "    .param .u64 p_Shift, .param .u32 p_M, .param .u32 p_N, .param .u32 p_K",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=32768)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_O, [p_Out]; ld.param.u64 %rd_Sh, [p_Shift];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_N, [p_N]; ld.param.u32 %r_K, [p_K];")
        self.emit("    add.u32 %r_NT, %r_N, 7; shr.u32 %r_NT, %r_NT, 3; shr.u32 %r_KT, %r_K, 7;")
        self.emit_cta_swizzle_gm4()
        self.emit("    mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, smem;")
        self.emit("    shl.b32 %r_m0, %r_by, 6;")
        l_w4ex = self.lbl("w4ex")
        self.emit(f"    setp.ge.u32 %p_moob, %r_m0, %r_M; @%p_moob bra {l_w4ex};")
        self.emit("    shl.b32 %r_nt0, %r_bx, 4; mad.lo.u32 %r_nt0, %r_wid, 2, %r_nt0; add.u32 %r_nt1, %r_nt0, 1;")
        self.emit("    setp.lt.u32 %p_n0, %r_nt0, %r_NT; setp.lt.u32 %p_n1, %r_nt1, %r_NT;")

        # W stride per nt = KT*512, S stride per nt = KT*64
        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 512; shl.b32 %r_sstr, %r_KT, 6;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 16; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        for ni in (0, 1):
            self.emit(f"    mul.wide.u32 %rd_nw, %r_nt{ni}, %r_wstr; add.u64 %rd_wp{ni}, %rd_W, %rd_nw; add.u64 %rd_wp{ni}, %rd_wp{ni}, %rd_lw;")
            self.emit(f"    mul.wide.u32 %rd_ns, %r_nt{ni}, %r_sstr; add.u64 %rd_sp{ni}, %rd_S, %rd_ns; add.u64 %rd_sp{ni}, %rd_sp{ni}, %rd_sco;")

        # cp.async.cg setup: 64x128 f16 (P=16, 256 B/row), 4 vecs/thread
        self.emit("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15;")
        self.emit("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        self.emit("    shl.b32 %r_co0, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs;")
        self.emit("    shl.b32 %r_rb, %r_K, 1; shl.b32 %r_vb, %r_cv, 4; cvt.u64.u32 %rd_vb, %r_vb;")
        for i in range(4):
            self.emit(f"    add.u32 %r_mg, %r_m0, %r_cr; add.u32 %r_mg, %r_mg, {i*16}; setp.lt.u32 %p_v, %r_mg, %r_M; selp.u32 %r_sz{i}, 16, 0, %p_v;")
            self.emit(f"    mul.wide.u32 %rd_t, %r_mg, %r_rb; add.u64 %rd_t, %rd_X, %rd_t; add.u64 %rd_t, %rd_t, %rd_vb; selp.u64 %rd_ga{i}, %rd_t, %rd_X, %p_v;")

        self.emit("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        self.emit("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")

        for mi in range(4):
            for ni in (0, 1):
                for j in range(4):
                    self.emit(f"    mov.f32 %f_acc_{mi}_{ni}_{j}, 0f00000000;")
        self.emit("    mov.b32 %r_zero, 0; mov.b32 %r_msk, 0x000F000F;")
        if acc_f16:
            self.emit("    mov.b32 %r_c58, 0x58005800; mov.b32 %r_cm129, 0xD808D808;")
        else:
            self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6408, 0x64086408;")

        l_kd = self.lbl("kdone")
        self.emit(f"    setp.eq.u32 %p_kz, %r_KT, 0; @%p_kz bra {l_kd};")
        self.emit("    add.u32 %r_dst, %r_sbase, %r_co0;")
        for i in range(4):
            emit_cp_async_16(self, f"%r_dst+{i*4096}" if i else "%r_dst", f"%rd_ga{i}", f"%r_sz{i}")
            self.emit(f"    add.u64 %rd_ga{i}, %rd_ga{i}, 256;")
        self.emit("    cp.async.commit_group; mov.u32 %r_srd, 0; mov.u32 %r_kt, 0;")

        l_kl = self.lbl("kloop")
        self.emit(f"{l_kl}:")
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self.emit("    add.u32 %r_ktn, %r_kt, 1; setp.lt.u32 %p_more, %r_ktn, %r_KT;")
        l_npf = self.lbl("npf")
        self.emit(f"    @!%p_more bra {l_npf};")
        self.emit("    xor.b32 %r_swr, %r_srd, 16384; add.u32 %r_dst, %r_sbase, %r_swr; add.u32 %r_dst, %r_dst, %r_co0;")
        for i in range(4):
            emit_cp_async_16(self, f"%r_dst+{i*4096}" if i else "%r_dst", f"%rd_ga{i}", f"%r_sz{i}")
            self.emit(f"    add.u64 %rd_ga{i}, %rd_ga{i}, 256;")
        self.emit("    cp.async.commit_group;")
        self.emit(f"{l_npf}:")

        for ni in (0, 1):
            self.emit(f"    mov.u32 %r_w{ni}_0, 0; mov.u32 %r_w{ni}_1, 0; mov.u32 %r_w{ni}_2, 0; mov.u32 %r_w{ni}_3, 0;")
            self.emit(f"    @%p_n{ni} ld.global.ca.v4.u32 {{%r_w{ni}_0,%r_w{ni}_1,%r_w{ni}_2,%r_w{ni}_3}}, [%rd_wp{ni}];")
        self.emit("    add.u32 %r_srp, %r_sbase, %r_srd;")

        def emit_w4_deq(wreg, sh0, sh1, b0, b1):
            if acc_f16:
                if sh0 == 0:
                    self.emit(f"    lop3.b32 {b0}, {wreg}, %r_msk, %r_c58, 0xEA; add.f16x2 {b0}, {b0}, %r_cm129;")
                else:
                    self.emit(f"    shr.u32 %r_t, {wreg}, {sh0}; lop3.b32 {b0}, %r_t, %r_msk, %r_c58, 0xEA; add.f16x2 {b0}, {b0}, %r_cm129;")
                self.emit(f"    shr.u32 %r_t, {wreg}, {sh1}; lop3.b32 {b1}, %r_t, %r_msk, %r_c58, 0xEA; add.f16x2 {b1}, {b1}, %r_cm129;")
            else:
                if sh0 == 0:
                    self.emit(f"    lop3.b32 {b0}, {wreg}, %r_msk, %r_c6400, 0xEA; sub.f16x2 {b0}, {b0}, %r_c6408;")
                else:
                    self.emit(f"    shr.u32 %r_t, {wreg}, {sh0}; lop3.b32 {b0}, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 {b0}, {b0}, %r_c6408;")
                self.emit(f"    shr.u32 %r_t, {wreg}, {sh1}; lop3.b32 {b1}, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 {b1}, {b1}, %r_c6408;")

        for p in range(4):
            if acc_f16:
                for sub, (sh0, sh1) in enumerate(((0, 4), (8, 12))):
                    ks = 2 * p + sub
                    for ni in (0, 1):
                        emit_w4_deq(f"%r_w{ni}_{p}", sh0, sh1, f"%r_b{ni}0", f"%r_b{ni}1")
                    self.emit(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_srp, %r_lk;")
                    for mi in range(4):
                        emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk+{mi*4096}" if mi else "%r_lk")
                        for ni in (0, 1):
                            d = [f"%r_h_{mi}_{ni}_0", f"%r_h_{mi}_{ni}_1"]
                            c = ["%r_zero", "%r_zero"] if sub == 0 else d
                            emit_mma(self, "m16n8k16.row.col.f16.f16.f16.f16", d, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{ni}0", f"%r_b{ni}1"], c)
                for ni in (0, 1):
                    self.emit(f"    mov.u32 %r_sc0, 0; mov.u32 %r_sc1, 0;")
                    self.emit(f"    @%p_n{ni} ld.global.ca.u16 %r_sc0, [%rd_sp{ni}+{p*2}]; @%p_n{ni} ld.global.ca.u16 %r_sc1, [%rd_sp{ni}+{8+p*2}];")
                    self.emit("    shl.b32 %r_sc0, %r_sc0, 16; mov.b32 %f_sc0, %r_sc0; mul.f32 %f_sc0, %f_sc0, 0f41000000;")
                    self.emit("    shl.b32 %r_sc1, %r_sc1, 16; mov.b32 %f_sc1, %r_sc1; mul.f32 %f_sc1, %f_sc1, 0f41000000;")
                    for mi in range(4):
                        self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_0; cvt.f32.f16 %f_p0, %h_0; cvt.f32.f16 %f_p1, %h_1;")
                        self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{ni}_1; cvt.f32.f16 %f_p2, %h_0; cvt.f32.f16 %f_p3, %h_1;")
                        self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_p0, %f_sc0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_p1, %f_sc1, %f_acc_{mi}_{ni}_1;")
                        self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_p2, %f_sc0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_p3, %f_sc1, %f_acc_{mi}_{ni}_3;")
            else:
                # Reference FP32 path: process one N tile at a time.
                for ni in (0, 1):
                    self.emit("    mov.u32 %r_sc0, 0; mov.u32 %r_sc1, 0;")
                    self.emit(f"    @%p_n{ni} ld.global.ca.u16 %r_sc0, [%rd_sp{ni}+{p*2}]; @%p_n{ni} ld.global.ca.u16 %r_sc1, [%rd_sp{ni}+{8+p*2}];")
                    self.emit("    shl.b32 %r_sc0, %r_sc0, 16; mov.b32 %f_sc0, %r_sc0; shl.b32 %r_sc1, %r_sc1, 16; mov.b32 %f_sc1, %r_sc1;")
                    emit_w4_deq(f"%r_w{ni}_{p}", 0, 4, "%r_b00", "%r_b01")
                    emit_w4_deq(f"%r_w{ni}_{p}", 8, 12, "%r_b10", "%r_b11")
                    self.emit(f"    xor.b32 %r_lk0, %r_ldmb, {(2*p)*32}; add.u32 %r_lk0, %r_srp, %r_lk0;")
                    self.emit(f"    xor.b32 %r_lk1, %r_ldmb, {(2*p+1)*32}; add.u32 %r_lk1, %r_srp, %r_lk1;")
                    for mi in range(4):
                        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
                        emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk0+{mi*4096}" if mi else "%r_lk0")
                        emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", ["%f_c0", "%f_c1", "%f_c2", "%f_c3"], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b00", "%r_b01"], ["%f_c0", "%f_c1", "%f_c2", "%f_c3"])
                        emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk1+{mi*4096}" if mi else "%r_lk1")
                        emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", ["%f_c0", "%f_c1", "%f_c2", "%f_c3"], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b10", "%r_b11"], ["%f_c0", "%f_c1", "%f_c2", "%f_c3"])
                        self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_0, %f_c0, %f_sc0, %f_acc_{mi}_{ni}_0; fma.rn.f32 %f_acc_{mi}_{ni}_1, %f_c1, %f_sc1, %f_acc_{mi}_{ni}_1;")
                        self.emit(f"    fma.rn.f32 %f_acc_{mi}_{ni}_2, %f_c2, %f_sc0, %f_acc_{mi}_{ni}_2; fma.rn.f32 %f_acc_{mi}_{ni}_3, %f_c3, %f_sc1, %f_acc_{mi}_{ni}_3;")

        self.emit("    add.u64 %rd_wp0, %rd_wp0, 512; add.u64 %rd_wp1, %rd_wp1, 512;")
        self.emit("    add.u64 %rd_sp0, %rd_sp0, 64; add.u64 %rd_sp1, %rd_sp1, 64;")
        self.emit(f"    xor.b32 %r_srd, %r_srd, 16384; mov.u32 %r_kt, %r_ktn; @%p_more bra {l_kl};")
        self.emit(f"{l_kd}:")

        self.emit("    shl.b32 %r_t2, %r_tid4, 1;")
        for mi in range(4):
            for ri, r_off in ((0, 0), (1, 8)):
                l_rs = self.lbl("rs")
                self.emit(f"    add.u32 %r_row, %r_m0, %r_gid; add.u32 %r_row, %r_row, {mi*16 + r_off};")
                self.emit(f"    setp.ge.u32 %p_ro, %r_row, %r_M; @%p_ro bra {l_rs};")
                self.emit_load_row_shift("%rd_Sh", "%r_row", "%f_rsh")
                self.emit("    mul.wide.u32 %rd_rb, %r_row, %r_N; shl.b64 %rd_rb, %rd_rb, 2; add.u64 %rd_rb, %rd_O, %rd_rb;")
                for ni in (0, 1):
                    f0 = f"%f_acc_{mi}_{ni}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{ni}_{ri*2+1}"
                    l_cs = self.lbl("cs"); l_c1 = self.lbl("c1")
                    self.emit(f"    shl.b32 %r_col, %r_nt{ni}, 3; add.u32 %r_col, %r_col, %r_t2;")
                    self.emit(f"    setp.ge.u32 %p_co, %r_col, %r_N; @%p_co bra {l_cs};")
                    self.emit(f"    mul.rn.f32 %f_v0, {f0}, %f_rsh; mul.rn.f32 %f_v1, {f1}, %f_rsh;")
                    self.emit("    mul.wide.u32 %rd_co, %r_col, 4; add.u64 %rd_op, %rd_rb, %rd_co;")
                    self.emit(f"    add.u32 %r_col1, %r_col, 1; setp.ge.u32 %p_c1, %r_col1, %r_N; @%p_c1 bra {l_c1};")
                    self.emit(f"    st.global.v2.f32 [%rd_op], {{%f_v0, %f_v1}}; bra {l_cs};")
                    self.emit(f"{l_c1}: st.global.f32 [%rd_op], %f_v0;")
                    self.emit(f"{l_cs}:")
                self.emit(f"{l_rs}:")
        self.emit(f"{l_w4ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 6. Deterministic MoE Routing (M <= 4096, L <= 32768, ZERO ATOMICS!)
    #    Counts_u32 layout: [n_chunks256, 256] u32 (coalesced in both kernels!)
    # =========================================================================
    def emit_pf_moe_group_hist(self):
        self.begin_kernel([
            ".visible .entry pf_moe_group_hist(",
            "    .param .u64 p_TopkIds, .param .u64 p_LocalRank, .param .u64 p_Counts,",
            "    .param .u32 p_L, .param .u32 p_NChunks",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=8192)
        self.emit("    ld.param.u64 %rd_Ids, [p_TopkIds]; ld.param.u64 %rd_LR, [p_LocalRank]; ld.param.u64 %rd_Cnt, [p_Counts];")
        self.emit("    ld.param.u32 %r_L, [p_L]; ld.param.u32 %r_NC, [p_NChunks];")
        self.emit("    mov.u32 %r_ch, %ctaid.x; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_ch, %r_NC; @%p_oob bra {l_ex};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; mov.u32 %r_sbase, smem;")

        # Zero warp_cnt[8, 256] u32
        self.emit("    shl.b32 %r_to, %r_tid, 2; add.u32 %r_zp, %r_sbase, %r_to;")
        for w in range(8):
            self.emit(f"    st.shared.u32 [%r_zp+{w*1024}], 0;")
        self.emit("    bar.sync 0;")

        self.emit("    shl.b32 %r_r, %r_ch, 8; add.u32 %r_r, %r_r, %r_tid;")
        self.emit("    setp.lt.u32 %p_ok, %r_r, %r_L; mov.u32 %r_eid, 0xFFFFFFFF;")
        l_nld = self.lbl("nld")
        self.emit(f"    @!%p_ok bra {l_nld};")
        self.emit("    mul.wide.u32 %rd_o, %r_r, 4; add.u64 %rd_p, %rd_Ids, %rd_o; ld.global.ca.u32 %r_eid, [%rd_p];")
        self.emit("    setp.lt.u32 %p_ev, %r_eid, 256; and.pred %p_ok, %p_ok, %p_ev; selp.u32 %r_eid, %r_eid, 0xFFFFFFFF, %p_ok;")
        self.emit(f"{l_nld}:")

        self.emit("    match.any.sync.b32 %r_peers, %r_eid, 0xffffffff;")
        self.emit("    mov.u32 %r_lmlt, %lanemask_lt; and.b32 %r_lt, %r_peers, %r_lmlt; popc.b32 %r_wr, %r_lt;")
        self.emit("    setp.eq.u32 %p_f, %r_wr, 0; and.pred %p_fw, %p_ok, %p_f;")
        l_nwc = self.lbl("nwc")
        self.emit(f"    @!%p_fw bra {l_nwc};")
        self.emit("    popc.b32 %r_wc, %r_peers; shl.b32 %r_wo, %r_wid, 8; add.u32 %r_wo, %r_wo, %r_eid;")
        self.emit("    shl.b32 %r_wo, %r_wo, 2; add.u32 %r_wo, %r_sbase, %r_wo; st.shared.u32 [%r_wo], %r_wc;")
        self.emit(f"{l_nwc}: bar.sync 0;")

        # Thread e = tid scans warps 0..7 in place and stores Counts[chunk * 256 + e]
        self.emit("    mov.u32 %r_sum, 0;")
        for w in range(8):
            self.emit(f"    ld.shared.u32 %r_c, [%r_zp+{w*1024}]; st.shared.u32 [%r_zp+{w*1024}], %r_sum; add.u32 %r_sum, %r_sum, %r_c;")
        self.emit("    mul.wide.u32 %rd_o, %r_r, 4; add.u64 %rd_p, %rd_Cnt, %rd_o; st.global.u32 [%rd_p], %r_sum;")
        self.emit("    bar.sync 0;")

        self.emit(f"    @!%p_ok bra {l_ex};")
        self.emit("    shl.b32 %r_wo, %r_wid, 8; add.u32 %r_wo, %r_wo, %r_eid; shl.b32 %r_wo, %r_wo, 2; add.u32 %r_wo, %r_sbase, %r_wo;")
        self.emit("    ld.shared.u32 %r_wb, [%r_wo]; add.u32 %r_lr, %r_wb, %r_wr;")
        self.emit("    mul.wide.u32 %rd_o, %r_r, 2; add.u64 %rd_p, %rd_LR, %rd_o; st.global.u16 [%rd_p], %r_lr;")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    def emit_pf_moe_group_scan_scatter(self):
        # Single-CTA (Grid=(1,1,1), Block=(256,1,1)) — zero cross-CTA barrier, zero atomics!
        # smem: base[256] (0..1023), coff[256] (1024..2047), warp_tot[4, 8] (2048..2175)
        self.begin_kernel([
            ".visible .entry pf_moe_group_scan_scatter(",
            "    .param .u64 p_TopkIds, .param .u64 p_LocalRank, .param .u64 p_Counts,",
            "    .param .u64 p_SortedRoute, .param .u64 p_Tiles64, .param .u64 p_Tiles32,",
            "    .param .u64 p_Tiles16, .param .u64 p_TileCounts,",
            "    .param .u32 p_L, .param .u32 p_NChunks",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=2304)
        l_sd = self.lbl("sd")
        self.emit("    mov.u32 %r_bx, %ctaid.x; setp.ne.u32 %p_nb0, %r_bx, 0;")
        self.emit(f"    @%p_nb0 bra {l_sd};")
        self.emit("    ld.param.u64 %rd_Ids, [p_TopkIds]; ld.param.u64 %rd_LR, [p_LocalRank]; ld.param.u64 %rd_Cnt, [p_Counts];")
        self.emit("    ld.param.u64 %rd_SR, [p_SortedRoute]; ld.param.u64 %rd_T64, [p_Tiles64]; ld.param.u64 %rd_T32, [p_Tiles32];")
        self.emit("    ld.param.u64 %rd_T16, [p_Tiles16]; ld.param.u64 %rd_TC, [p_TileCounts];")
        self.emit("    ld.param.u32 %r_L, [p_L]; ld.param.u32 %r_NC, [p_NChunks];")
        self.emit("    mov.u32 %r_e, %tid.x; shr.u32 %r_wid, %r_e, 5; and.b32 %r_lane, %r_e, 31; mov.u32 %r_sbase, smem;")

        # 1. Exclusive scan Counts[c * 256 + e] in place across chunks
        self.emit("    mul.wide.u32 %rd_eo, %r_e, 4; add.u64 %rd_cp, %rd_Cnt, %rd_eo;")
        self.emit("    mov.u32 %r_tot, 0; mov.u32 %r_c, 0;")
        l_cl = self.lbl("cl"); l_cd = self.lbl("cd")
        self.emit(f"{l_cl}: setp.ge.u32 %p_d, %r_c, %r_NC; @%p_d bra {l_cd};")
        self.emit("    ld.global.ca.u32 %r_v, [%rd_cp]; st.global.u32 [%rd_cp], %r_tot; add.u32 %r_tot, %r_tot, %r_v;")
        self.emit(f"    add.u64 %rd_cp, %rd_cp, 1024; add.u32 %r_c, %r_c, 1; bra {l_cl};")
        self.emit(f"{l_cd}:")

        # 2. Dynamic BM=64/32/16 tile counts per expert (matches n1-sm86-microarch.md)
        self.emit("    shr.u32 %r_n64, %r_tot, 6; and.b32 %r_rem, %r_tot, 63; mov.u32 %r_n32, 0; mov.u32 %r_n16, 0;")
        self.emit("    setp.gt.u32 %p_g32, %r_rem, 32; @%p_g32 add.u32 %r_n64, %r_n64, 1;")
        self.emit("    setp.gt.u32 %p_g16, %r_rem, 16; setp.le.and.u32 %p_i32, %r_rem, 32, %p_g16; @%p_i32 mov.u32 %r_n32, 1;")
        self.emit("    setp.gt.u32 %p_g0, %r_rem, 0; setp.le.and.u32 %p_i16, %r_rem, 16, %p_g0; @%p_i16 mov.u32 %r_n16, 1;")

        # 3. 8-warp exclusive prefix sum over (tot, n64, n32, n16)
        self.emit("    mov.u32 %r_p0, %r_tot; mov.u32 %r_p1, %r_n64; mov.u32 %r_p2, %r_n32; mov.u32 %r_p3, %r_n16;")
        for sh in (1, 2, 4, 8, 16):
            self.emit(f"    setp.ge.u32 %p_up, %r_lane, {sh};")
            for k in range(4):
                self.emit(f"    shfl.sync.up.b32 %r_t, %r_p{k}, {sh}, 0, 0xffffffff; @%p_up add.u32 %r_p{k}, %r_p{k}, %r_t;")
        l_n31 = self.lbl("n31")
        self.emit(f"    setp.ne.u32 %p_nl, %r_lane, 31; @%p_nl bra {l_n31};")
        self.emit("    shl.b32 %r_wo, %r_wid, 2; add.u32 %r_wo, %r_sbase, %r_wo;")
        for k in range(4):
            self.emit(f"    st.shared.u32 [%r_wo+{2048 + k*32}], %r_p{k};")
        self.emit(f"{l_n31}: bar.sync 0;")
        l_nw0 = self.lbl("nw0"); l_n8 = self.lbl("n8"); l_n8w = self.lbl("n8w")
        self.emit(f"    setp.ne.u32 %p_nw0, %r_wid, 0; @%p_nw0 bra {l_nw0};")
        self.emit("    setp.lt.u32 %p_l8, %r_lane, 8; mov.u32 %r_w0, 0; mov.u32 %r_w1, 0; mov.u32 %r_w2, 0; mov.u32 %r_w3, 0;")
        self.emit(f"    @!%p_l8 bra {l_n8};")
        self.emit("    shl.b32 %r_lo, %r_lane, 2; add.u32 %r_lo, %r_sbase, %r_lo;")
        for k in range(4):
            self.emit(f"    ld.shared.u32 %r_w{k}, [%r_lo+{2048 + k*32}];")
        self.emit(f"{l_n8}:")
        self.emit("    mov.u32 %r_q0, %r_w0; mov.u32 %r_q1, %r_w1; mov.u32 %r_q2, %r_w2; mov.u32 %r_q3, %r_w3;")
        for sh in (1, 2, 4):
            self.emit(f"    setp.ge.u32 %p_up, %r_lane, {sh};")
            for k in range(4):
                self.emit(f"    shfl.sync.up.b32 %r_t, %r_w{k}, {sh}, 0, 0xffffffff; @%p_up add.u32 %r_w{k}, %r_w{k}, %r_t;")
        self.emit(f"    @!%p_l8 bra {l_n8w};")
        for k in range(4):
            self.emit(f"    sub.u32 %r_t, %r_w{k}, %r_q{k}; st.shared.u32 [%r_lo+{2048 + k*32}], %r_t;")
        self.emit("    setp.eq.u32 %p_l7, %r_lane, 7;")
        self.emit("    @%p_l7 st.global.u32 [%rd_TC], %r_w1; @%p_l7 st.global.u32 [%rd_TC+4], %r_w2; @%p_l7 st.global.u32 [%rd_TC+8], %r_w3;")
        self.emit(f"{l_n8w}:")
        self.emit(f"{l_nw0}: bar.sync 0;")
        self.emit("    shl.b32 %r_wo, %r_wid, 2; add.u32 %r_wo, %r_sbase, %r_wo;")
        for k, src, dst in ((0, "%r_tot", "%r_base"), (1, "%r_n64", "%r_o64"), (2, "%r_n32", "%r_o32"), (3, "%r_n16", "%r_o16")):
            self.emit(f"    ld.shared.u32 %r_wb, [%r_wo+{2048 + k*32}]; sub.u32 {dst}, %r_p{k}, {src}; add.u32 {dst}, {dst}, %r_wb;")
        self.emit("    shl.b32 %r_eo, %r_e, 2; add.u32 %r_bp, %r_sbase, %r_eo; st.shared.u32 [%r_bp], %r_base;")

        # 4. Emit expert-major 8-byte descriptors (u16 eid, u16 m_start, u16 m_len, u16 pad=0)
        self.emit("    mov.u32 %r_k, 0; mov.u32 %r_ms, %r_base; add.u32 %r_end, %r_base, %r_tot;")
        l_t6l = self.lbl("t6l"); l_t6d = self.lbl("t6d")
        self.emit(f"{l_t6l}: setp.ge.u32 %p_d, %r_k, %r_n64; @%p_d bra {l_t6d};")
        self.emit("    sub.u32 %r_ml, %r_end, %r_ms; min.u32 %r_ml, %r_ml, 64;")
        self.emit("    shl.b32 %r_dlo, %r_ms, 16; or.b32 %r_dlo, %r_dlo, %r_e; mov.b64 %rd_desc, {%r_dlo, %r_ml};")
        self.emit("    add.u32 %r_idx, %r_o64, %r_k; mul.wide.u32 %rd_o, %r_idx, 8; add.u64 %rd_p, %rd_T64, %rd_o; st.global.u64 [%rd_p], %rd_desc;")
        self.emit(f"    add.u32 %r_ms, %r_ms, %r_ml; add.u32 %r_k, %r_k, 1; bra {l_t6l};")
        self.emit(f"{l_t6d}:")
        l_n32 = self.lbl("nt32")
        self.emit(f"    setp.eq.u32 %p_z, %r_n32, 0; @%p_z bra {l_n32};")
        self.emit("    shl.b32 %r_dlo, %r_ms, 16; or.b32 %r_dlo, %r_dlo, %r_e; mov.b64 %rd_desc, {%r_dlo, %r_rem};")
        self.emit("    mul.wide.u32 %rd_o, %r_o32, 8; add.u64 %rd_p, %rd_T32, %rd_o; st.global.u64 [%rd_p], %rd_desc;")
        self.emit(f"{l_n32}:")
        l_n16 = self.lbl("nt16")
        self.emit(f"    setp.eq.u32 %p_z, %r_n16, 0; @%p_z bra {l_n16};")
        self.emit("    shl.b32 %r_dlo, %r_ms, 16; or.b32 %r_dlo, %r_dlo, %r_e; mov.b64 %rd_desc, {%r_dlo, %r_rem};")
        self.emit("    mul.wide.u32 %rd_o, %r_o16, 8; add.u64 %rd_p, %rd_T16, %rd_o; st.global.u64 [%rd_p], %rd_desc;")
        self.emit(f"{l_n16}: bar.sync 0;")

        # 5. Deterministic scatter SortedRoute[base[e] + Counts[c,e] + LocalRank[r]] = r
        self.emit("    mov.u32 %r_c, 0;")
        l_sl = self.lbl("sl"); l_sk = self.lbl("ssk")
        self.emit(f"{l_sl}: setp.ge.u32 %p_d, %r_c, %r_NC; @%p_d bra {l_sd};")
        self.emit("    shl.b32 %r_r, %r_c, 8; add.u32 %r_r, %r_r, %r_e;")
        self.emit("    mul.wide.u32 %rd_o, %r_r, 4; add.u64 %rd_p, %rd_Cnt, %rd_o; ld.global.ca.u32 %r_cv, [%rd_p];")
        self.emit("    st.shared.u32 [%r_bp+1024], %r_cv; bar.sync 0;")
        self.emit(f"    setp.ge.u32 %p_o, %r_r, %r_L; @%p_o bra {l_sk};")
        self.emit("    add.u64 %rd_p, %rd_Ids, %rd_o; ld.global.ca.u32 %r_eid, [%rd_p];")
        self.emit(f"    setp.ge.u32 %p_ev, %r_eid, 256; @%p_ev bra {l_sk};")
        self.emit("    mul.wide.u32 %rd_lo, %r_r, 2; add.u64 %rd_p, %rd_LR, %rd_lo; ld.global.ca.u16 %r_lr, [%rd_p];")
        self.emit("    shl.b32 %r_ep, %r_eid, 2; add.u32 %r_ep, %r_sbase, %r_ep;")
        self.emit("    ld.shared.u32 %r_b, [%r_ep]; ld.shared.u32 %r_co, [%r_ep+1024];")
        self.emit("    add.u32 %r_dst, %r_b, %r_co; add.u32 %r_dst, %r_dst, %r_lr;")
        self.emit("    mul.wide.u32 %rd_do, %r_dst, 4; add.u64 %rd_p, %rd_SR, %rd_do; st.global.u32 [%rd_p], %r_r;")
        self.emit(f"{l_sk}: bar.sync 0; add.u32 %r_c, %r_c, 1; bra {l_sl};")
        self.emit(f"{l_sd}: ret;")
        self.end_kernel()

    # =========================================================================
    # 7. pf_moe_w13_bm{64,32,16}_{f16,f32} (1_M x 8_N, BN=128, BK=128, 2 stages)
    #    Grid = (8, max_tiles, 1), Block = (256, 1, 1), dynamic SMEM = bm*512 + 2048.
    #    Simultaneous gate+up; Inter_f16[sorted_row, 0..511].
    # =========================================================================
    def _emit_nvfp4_2branch_kt128(self, n_m: int, acc_f16: bool, w_off_b1: int, s_off_b1: int):
        """Run one K=128 tile across 2 N8 branches (branch 0 at wp/sp, branch 1 at wp+w_off_b1/sp+s_off_b1)."""
        self.emit("    ld.global.ca.v4.u32 {%r_w0_0,%r_w0_1,%r_w0_2,%r_w0_3}, [%rd_wp];")
        self.emit(f"    ld.global.ca.v4.u32 {{%r_w1_0,%r_w1_1,%r_w1_2,%r_w1_3}}, [%rd_wp+{w_off_b1}];")
        self.emit("    ld.global.ca.v2.u32 {%r_s0a_0,%r_s0b_0}, [%rd_sp]; ld.global.ca.v2.u32 {%r_s0a_1,%r_s0b_1}, [%rd_sp+8];")
        self.emit(f"    ld.global.ca.v2.u32 {{%r_s1a_0,%r_s1b_0}}, [%rd_sp+{s_off_b1}]; ld.global.ca.v2.u32 {{%r_s1a_1,%r_s1b_1}}, [%rd_sp+{s_off_b1+8}];")

        for p in range(4):
            psel = "0x5140" if (p % 2 == 0) else "0x7362"
            ab = "a" if p < 2 else "b"
            emit_e2m1_lut_pair_hi(self, f"%r_w0_{p}", "%r_hiL0", "%r_hiH0")
            emit_e2m1_lut_pair_hi(self, f"%r_w1_{p}", "%r_hiL1", "%r_hiH1")
            # Pair E4M3FN scales for the 2 slices of p (mask bit 7 so -0.0 cannot bleed on shl 7 -> scale / 256.0)
            self.emit(f"    prmt.b32 %r_sp0, %r_s0{ab}_0, %r_s0{ab}_1, {psel}; and.b32 %r_sp0, %r_sp0, 0x7F7F7F7F;")
            self.emit(f"    prmt.b32 %r_sp1, %r_s1{ab}_0, %r_s1{ab}_1, {psel}; and.b32 %r_sp1, %r_sp1, 0x7F7F7F7F;")
            for sub in (0, 1):
                ks = 2 * p + sub
                ssel = "0x4140" if sub == 0 else "0x4342"
                self.emit(f"    prmt.b32 %r_sc0, %r_sp0, %r_zero, {ssel}; shl.b32 %r_sc0, %r_sc0, 7;")
                self.emit(f"    prmt.b32 %r_sc1, %r_sp1, %r_zero, {ssel}; shl.b32 %r_sc1, %r_sc1, 7;")
                if not acc_f16:
                    self.emit("    mov.b32 {%h_0, %h_1}, %r_sc0; cvt.f32.f16 %f_sc00, %h_0; cvt.f32.f16 %f_sc01, %h_1;")
                    self.emit("    mov.b32 {%h_0, %h_1}, %r_sc1; cvt.f32.f16 %f_sc10, %h_0; cvt.f32.f16 %f_sc11, %h_1;")
                emit_e2m1_unpack_slice(self, "%r_hiL0", "%r_hiH0", sub, "%r_b00", "%r_b01")
                emit_e2m1_unpack_slice(self, "%r_hiL1", "%r_hiH1", sub, "%r_b10", "%r_b11")
                self.emit(f"    xor.b32 %r_lk, %r_ldmb, {ks*32}; add.u32 %r_lk, %r_srp, %r_lk;")
                is_first_64 = (p in (0, 2)) and (sub == 0)
                for mi in range(n_m):
                    emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_lk+{mi*4096}" if mi else "%r_lk")
                    for br in (0, 1):
                        if acc_f16:
                            emit_mma(self, "m16n8k16.row.col.f16.f16.f16.f16", ["%r_d0", "%r_d1"], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{br}0", f"%r_b{br}1"], ["%r_zero", "%r_zero"])
                            h0, h1 = f"%r_h_{mi}_{br}_0", f"%r_h_{mi}_{br}_1"
                            if is_first_64:
                                self.emit(f"    mul.f16x2 {h0}, %r_d0, %r_sc{br}; mul.f16x2 {h1}, %r_d1, %r_sc{br};")
                            else:
                                self.emit(f"    fma.rn.f16x2 {h0}, %r_d0, %r_sc{br}, {h0}; fma.rn.f16x2 {h1}, %r_d1, %r_sc{br}, {h1};")
                        else:
                            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
                            emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", ["%f_c0", "%f_c1", "%f_c2", "%f_c3"], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], [f"%r_b{br}0", f"%r_b{br}1"], ["%f_c0", "%f_c1", "%f_c2", "%f_c3"])
                            self.emit(f"    fma.rn.f32 %f_acc_{mi}_{br}_0, %f_c0, %f_sc{br}0, %f_acc_{mi}_{br}_0; fma.rn.f32 %f_acc_{mi}_{br}_1, %f_c1, %f_sc{br}1, %f_acc_{mi}_{br}_1;")
                            self.emit(f"    fma.rn.f32 %f_acc_{mi}_{br}_2, %f_c2, %f_sc{br}0, %f_acc_{mi}_{br}_2; fma.rn.f32 %f_acc_{mi}_{br}_3, %f_c3, %f_sc{br}1, %f_acc_{mi}_{br}_3;")
            # Promote K=64 HFMA2 accumulator to FP32 (note: 256.0 factor folded into s2 in epilogue for BOTH _f16 and _f32!)
            if acc_f16 and (p in (1, 3)):
                for mi in range(n_m):
                    for br in (0, 1):
                        self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{br}_0; cvt.f32.f16 %f_p0, %h_0; cvt.f32.f16 %f_p1, %h_1;")
                        self.emit(f"    mov.b32 {{%h_0, %h_1}}, %r_h_{mi}_{br}_1; cvt.f32.f16 %f_p2, %h_0; cvt.f32.f16 %f_p3, %h_1;")
                        self.emit(f"    add.rn.f32 %f_acc_{mi}_{br}_0, %f_acc_{mi}_{br}_0, %f_p0; add.rn.f32 %f_acc_{mi}_{br}_1, %f_acc_{mi}_{br}_1, %f_p1;")
                        self.emit(f"    add.rn.f32 %f_acc_{mi}_{br}_2, %f_acc_{mi}_{br}_2, %f_p2; add.rn.f32 %f_acc_{mi}_{br}_3, %f_acc_{mi}_{br}_3, %f_p3;")

    def _emit_moe_x_stage(self, n_m: int):
        # Keep 32-bit indices into 16-byte vectors live across the MMA loop.
        # W13 has 256 vectors/token, W2 has 64/route. Advance one shared K base.
        for i in range(n_m):
            self.emit(f"    mad.wide.u32 %rd_ga, %r_vec{i}, 16, %rd_X;")
            emit_cp_async_16(self, f"%r_dst+{i*4096}" if i else "%r_dst", "%rd_ga", f"%r_sz{i}")
        self.emit("    add.u64 %rd_X, %rd_X, 256;")

    # CUDA 12.8 spills with explicit 96/128 caps on BM32/64. BM16 fits four CTAs at 64.
    def emit_pf_moe_w13(self, bm: int, acc_f16: bool):
        n_m = bm // 16
        stage_bytes = bm * 256
        meta_off = stage_bytes * 2
        name = f"pf_moe_w13_bm{bm}_{'f16' if acc_f16 else 'f32'}"
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W13, .param .u64 p_S13, .param .u64 p_T2pair,",
            "    .param .u64 p_X, .param .u64 p_Shift, .param .u64 p_SortedRoute,",
            "    .param .u64 p_Tiles, .param .u64 p_TileCount, .param .u64 p_Inter,",
            "    .param .u32 p_MaxTiles",
            ")",
            ".reqntid 256, 1, 1",
            *([".maxnreg 64"] if bm == 16 else []),
            "{",
        ], smem_bytes=0)
        self.emit("    ld.param.u64 %rd_W13, [p_W13]; ld.param.u64 %rd_S13, [p_S13]; ld.param.u64 %rd_T2, [p_T2pair];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Sh, [p_Shift]; ld.param.u64 %rd_SR, [p_SortedRoute];")
        self.emit("    ld.param.u64 %rd_Tiles, [p_Tiles]; ld.param.u64 %rd_TC, [p_TileCount]; ld.param.u64 %rd_Inter, [p_Inter];")
        self.emit("    ld.param.u32 %r_maxt, [p_MaxTiles];")
        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_ti, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_o, %r_ti, %r_maxt; @%p_o bra {l_ex};")
        self.emit(f"    ld.global.ca.u32 %r_ntiles, [%rd_TC]; setp.ge.u32 %p_o, %r_ti, %r_ntiles; @%p_o bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_o, %r_ti, 8; add.u64 %rd_p, %rd_Tiles, %rd_o; ld.global.ca.u64 %rd_desc, [%rd_p];")
        self.emit("    mov.b64 {%r_dlo, %r_dhi}, %rd_desc; and.b32 %r_eid, %r_dlo, 0xFFFF; shr.u32 %r_ms0, %r_dlo, 16; and.b32 %r_mlen, %r_dhi, 0xFFFF;")
        self.emit(f"    setp.eq.u32 %p_o, %r_mlen, 0; @%p_o bra {l_ex};")
        self.emit("    mov.u32 %r_sbase, dsmem;")

        # Preload tok_id = route >> 3 into meta_off+0..255 and row shift f32 into meta_off+512..767
        l_pm = self.lbl("pm")
        self.emit(f"    setp.ge.u32 %p_o, %r_tid, %r_mlen; @%p_o bra {l_pm};")
        self.emit("    add.u32 %r_si, %r_ms0, %r_tid; mul.wide.u32 %rd_o, %r_si, 4; add.u64 %rd_p, %rd_SR, %rd_o; ld.global.ca.u32 %r_rt, [%rd_p];")
        self.emit("    shr.u32 %r_tok, %r_rt, 3; shl.b32 %r_to, %r_tid, 2; add.u32 %r_mp, %r_sbase, %r_to;")
        self.emit(f"    st.shared.u32 [%r_mp+{meta_off}], %r_tok;")
        self.emit_load_row_shift("%rd_Sh", "%r_tok", "%f_rsh")
        self.emit(f"    st.shared.f32 [%r_mp+{meta_off+512}], %f_rsh;")
        self.emit(f"{l_pm}: bar.sync 0;")

        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_nt, %r_nb, 3; add.u32 %r_nt, %r_nt, %r_wid;")
        self.emit("    mul.wide.u32 %rd_ew, %r_eid, 1048576; mul.wide.u32 %rd_nw, %r_nt, 8192; mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    add.u64 %rd_wp, %rd_W13, %rd_ew; add.u64 %rd_wp, %rd_wp, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_es, %r_eid, 131072; mul.wide.u32 %rd_ns, %r_nt, 1024; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        self.emit("    add.u64 %rd_sp, %rd_S13, %rd_es; add.u64 %rd_sp, %rd_sp, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15; and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        self.emit("    shl.b32 %r_co0, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs;")
        for i in range(n_m):
            l_gi = self.lbl(f"gi{i}")
            self.emit(f"    add.u32 %r_ri, %r_cr, {i*16}; setp.lt.u32 %p_v, %r_ri, %r_mlen; selp.u32 %r_sz{i}, 16, 0, %p_v; mov.u32 %r_vec{i}, 0;")
            self.emit(f"    @!%p_v bra {l_gi};")
            self.emit(f"    shl.b32 %r_mp, %r_ri, 2; add.u32 %r_mp, %r_sbase, %r_mp; ld.shared.u32 %r_tok, [%r_mp+{meta_off}];")
            self.emit(f"    mad.lo.u32 %r_vec{i}, %r_tok, 256, %r_cv;")
            self.emit(f"{l_gi}:")

        self.emit("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        self.emit("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")

        for mi in range(n_m):
            for br in (0, 1):
                for j in range(4):
                    self.emit(f"    mov.f32 %f_acc_{mi}_{br}_{j}, 0f00000000;")
        self.emit("    mov.b32 %r_clo, 0x3E3C3800; mov.b32 %r_chi, 0x46444240; mov.b32 %r_c80, 0x80808080; mov.b32 %r_zero, 0;")

        # Prologue kt=0 -> stage 0
        self.emit("    add.u32 %r_dst, %r_sbase, %r_co0;")
        self._emit_moe_x_stage(n_m)
        self.emit("    cp.async.commit_group; mov.u32 %r_srd, 0; mov.u32 %r_kt, 0;")

        l_kl = self.lbl("kloop"); l_npf = self.lbl("npf")
        self.emit(f"{l_kl}: cp.async.wait_group 0; bar.sync 0;")
        self.emit("    add.u32 %r_ktn, %r_kt, 1; setp.lt.u32 %p_more, %r_ktn, 16;")
        self.emit(f"    @!%p_more bra {l_npf};")
        self.emit(f"    xor.b32 %r_swr, %r_srd, {stage_bytes}; add.u32 %r_dst, %r_sbase, %r_swr; add.u32 %r_dst, %r_dst, %r_co0;")
        self._emit_moe_x_stage(n_m)
        self.emit("    cp.async.commit_group;")
        self.emit(f"{l_npf}: add.u32 %r_srp, %r_sbase, %r_srd;")
        self._emit_nvfp4_2branch_kt128(n_m, acc_f16, 524288, 65536)
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64;")
        self.emit(f"    xor.b32 %r_srd, %r_srd, {stage_bytes}; mov.u32 %r_kt, %r_ktn; @%p_more bra {l_kl};")

        # Epilogue: s2g/s2u * 256.0 * rsh, silu(g)*u -> Inter_f16[sorted_row, 0..511]
        self.emit("    mul.wide.u32 %rd_eo, %r_eid, 4; add.u64 %rd_p, %rd_T2, %rd_eo;")
        self.emit("    ld.global.ca.f32 %f_s2g, [%rd_p]; ld.global.ca.f32 %f_s2u, [%rd_p+1024];")
        self.emit("    mul.f32 %f_s2g, %f_s2g, 0f43800000; mul.f32 %f_s2u, %f_s2u, 0f43800000;")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for mi in range(n_m):
            for ri, r_off in ((0, 0), (1, 8)):
                l_sk = self.lbl("osk")
                self.emit(f"    add.u32 %r_rl, %r_gid, {mi*16 + r_off}; setp.ge.u32 %p_o, %r_rl, %r_mlen; @%p_o bra {l_sk};")
                self.emit(f"    shl.b32 %r_mp, %r_rl, 2; add.u32 %r_mp, %r_sbase, %r_mp; ld.shared.f32 %f_rsh, [%r_mp+{meta_off+512}];")
                self.emit("    mul.f32 %f_eg, %f_s2g, %f_rsh; mul.f32 %f_eu, %f_s2u, %f_rsh;")
                for c_idx, hd in ((0, "%h_0"), (1, "%h_1")):
                    fg = f"%f_acc_{mi}_0_{ri*2+c_idx}"
                    fu = f"%f_acc_{mi}_1_{ri*2+c_idx}"
                    self.emit(f"    mul.f32 %f_gv, {fg}, %f_eg; mul.f32 %f_uv, {fu}, %f_eu;")
                    self.emit_fast_silu("%f_ac", "%f_gv", "%f_st")
                    self.emit(f"    mul.f32 %f_ac, %f_ac, %f_uv; cvt.rn.f16.f32 {hd}, %f_ac;")
                self.emit("    mov.b32 %r_o01, {%h_0, %h_1}; add.u32 %r_sr, %r_ms0, %r_rl;")
                self.emit("    mad.lo.u32 %r_oi, %r_sr, 512, %r_col; mul.wide.u32 %rd_oo, %r_oi, 2;")
                self.emit("    add.u64 %rd_op, %rd_Inter, %rd_oo; st.global.u32 [%rd_op], %r_o01;")
                self.emit(f"{l_sk}:")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 8. pf_moe_w2_bm{64,32,16}_{f16,f32} (1_M x 8_N, BN=128, BK=128, 2 stages)
    #    Grid = (16, max_tiles, 1), Block = (256, 1, 1), dynamic SMEM = bm*512 + 2048.
    #    Writes Slots_f32[route * 2048 + h] (ZERO ATOMICS!).
    # =========================================================================
    def emit_pf_moe_w2(self, bm: int, acc_f16: bool):
        n_m = bm // 16
        stage_bytes = bm * 256
        meta_off = stage_bytes * 2
        name = f"pf_moe_w2_bm{bm}_{'f16' if acc_f16 else 'f32'}"
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W2, .param .u64 p_S2, .param .u64 p_T2,",
            "    .param .u64 p_Inter, .param .u64 p_Shift, .param .u64 p_SortedRoute,",
            "    .param .u64 p_TopkW, .param .u64 p_Tiles, .param .u64 p_TileCount,",
            "    .param .u64 p_Slots, .param .u32 p_MaxTiles",
            ")",
            ".reqntid 256, 1, 1",
            *([".maxnreg 64"] if bm == 16 else []),
            "{",
        ], smem_bytes=0)
        self.emit("    ld.param.u64 %rd_W2, [p_W2]; ld.param.u64 %rd_S2, [p_S2]; ld.param.u64 %rd_T2, [p_T2];")
        self.emit("    ld.param.u64 %rd_X, [p_Inter]; ld.param.u64 %rd_Sh, [p_Shift]; ld.param.u64 %rd_SR, [p_SortedRoute];")
        self.emit("    ld.param.u64 %rd_TW, [p_TopkW]; ld.param.u64 %rd_Tiles, [p_Tiles]; ld.param.u64 %rd_TC, [p_TileCount];")
        self.emit("    ld.param.u64 %rd_Slots, [p_Slots]; ld.param.u32 %r_maxt, [p_MaxTiles];")
        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_ti, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_o, %r_ti, %r_maxt; @%p_o bra {l_ex};")
        self.emit(f"    ld.global.ca.u32 %r_ntiles, [%rd_TC]; setp.ge.u32 %p_o, %r_ti, %r_ntiles; @%p_o bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_o, %r_ti, 8; add.u64 %rd_p, %rd_Tiles, %rd_o; ld.global.ca.u64 %rd_desc, [%rd_p];")
        self.emit("    mov.b64 {%r_dlo, %r_dhi}, %rd_desc; and.b32 %r_eid, %r_dlo, 0xFFFF; shr.u32 %r_ms0, %r_dlo, 16; and.b32 %r_mlen, %r_dhi, 0xFFFF;")
        self.emit(f"    setp.eq.u32 %p_o, %r_mlen, 0; @%p_o bra {l_ex};")
        self.emit("    mov.u32 %r_sbase, dsmem;")

        # Preload route (meta+0), tw*rsh*s2d*256 (meta+256)
        self.emit("    mul.wide.u32 %rd_eo, %r_eid, 4; add.u64 %rd_p, %rd_T2, %rd_eo; ld.global.ca.f32 %f_s2d, [%rd_p];")
        self.emit("    mul.f32 %f_s2d, %f_s2d, 0f43800000;")
        l_pm = self.lbl("pm")
        self.emit(f"    setp.ge.u32 %p_o, %r_tid, %r_mlen; @%p_o bra {l_pm};")
        self.emit("    add.u32 %r_sr, %r_ms0, %r_tid; mul.wide.u32 %rd_o, %r_sr, 4; add.u64 %rd_p, %rd_SR, %rd_o; ld.global.ca.u32 %r_rt, [%rd_p];")
        self.emit("    mul.wide.u32 %rd_o, %r_rt, 4; add.u64 %rd_p, %rd_TW, %rd_o; ld.global.ca.f32 %f_tw, [%rd_p];")
        self.emit_load_row_shift("%rd_Sh", "%r_sr", "%f_rsh")
        self.emit("    mul.f32 %f_eff, %f_tw, %f_rsh; mul.f32 %f_eff, %f_eff, %f_s2d;")
        self.emit("    shl.b32 %r_to, %r_tid, 2; add.u32 %r_mp, %r_sbase, %r_to;")
        self.emit(f"    st.shared.u32 [%r_mp+{meta_off}], %r_rt; st.shared.f32 [%r_mp+{meta_off+256}], %f_eff;")
        self.emit(f"{l_pm}: bar.sync 0;")

        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_nt0, %r_nb, 4; mad.lo.u32 %r_nt0, %r_wid, 2, %r_nt0;")
        # W2: [256, 256, 4, 32, 4] u32 -> per eid 524288, per nt 2048; S2: per eid 65536, per nt 256
        self.emit("    mul.wide.u32 %rd_ew, %r_eid, 524288; mul.wide.u32 %rd_nw, %r_nt0, 2048; mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    add.u64 %rd_wp, %rd_W2, %rd_ew; add.u64 %rd_wp, %rd_wp, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_es, %r_eid, 65536; mul.wide.u32 %rd_ns, %r_nt0, 256; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        self.emit("    add.u64 %rd_sp, %rd_S2, %rd_es; add.u64 %rd_sp, %rd_sp, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15; and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        self.emit("    shl.b32 %r_co0, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs;")
        for i in range(n_m):
            self.emit(f"    add.u32 %r_ri, %r_cr, {i*16}; setp.lt.u32 %p_v, %r_ri, %r_mlen; selp.u32 %r_sz{i}, 16, 0, %p_v;")
            self.emit(f"    add.u32 %r_sr, %r_ms0, %r_ri; mad.lo.u32 %r_vec{i}, %r_sr, 64, %r_cv; selp.u32 %r_vec{i}, %r_vec{i}, 0, %p_v;")

        self.emit("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        self.emit("    xor.b32 %r_lv, %r_lv, %r_ld; shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldmb, %r_la, %r_lv;")

        for mi in range(n_m):
            for br in (0, 1):
                for j in range(4):
                    self.emit(f"    mov.f32 %f_acc_{mi}_{br}_{j}, 0f00000000;")
        self.emit("    mov.b32 %r_clo, 0x3E3C3800; mov.b32 %r_chi, 0x46444240; mov.b32 %r_c80, 0x80808080; mov.b32 %r_zero, 0;")

        self.emit("    add.u32 %r_dst, %r_sbase, %r_co0;")
        self._emit_moe_x_stage(n_m)
        self.emit("    cp.async.commit_group; mov.u32 %r_srd, 0; mov.u32 %r_kt, 0;")

        l_kl = self.lbl("kloop"); l_npf = self.lbl("npf")
        self.emit(f"{l_kl}: cp.async.wait_group 0; bar.sync 0;")
        self.emit("    add.u32 %r_ktn, %r_kt, 1; setp.lt.u32 %p_more, %r_ktn, 4;")
        self.emit(f"    @!%p_more bra {l_npf};")
        self.emit(f"    xor.b32 %r_swr, %r_srd, {stage_bytes}; add.u32 %r_dst, %r_sbase, %r_swr; add.u32 %r_dst, %r_dst, %r_co0;")
        self._emit_moe_x_stage(n_m)
        self.emit("    cp.async.commit_group;")
        self.emit(f"{l_npf}: add.u32 %r_srp, %r_sbase, %r_srd;")
        self._emit_nvfp4_2branch_kt128(n_m, acc_f16, 2048, 256)
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64;")
        self.emit(f"    xor.b32 %r_srd, %r_srd, {stage_bytes}; mov.u32 %r_kt, %r_ktn; @%p_more bra {l_kl};")

        self.emit("    shl.b32 %r_col0, %r_nt0, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col0, %r_col0, %r_t2;")
        for mi in range(n_m):
            for ri, r_off in ((0, 0), (1, 8)):
                l_sk = self.lbl("osk")
                self.emit(f"    add.u32 %r_rl, %r_gid, {mi*16 + r_off}; setp.ge.u32 %p_o, %r_rl, %r_mlen; @%p_o bra {l_sk};")
                self.emit(f"    shl.b32 %r_mp, %r_rl, 2; add.u32 %r_mp, %r_sbase, %r_mp;")
                self.emit(f"    ld.shared.u32 %r_rt, [%r_mp+{meta_off}]; ld.shared.f32 %f_eff, [%r_mp+{meta_off+256}];")
                self.emit("    mul.wide.u32 %rd_ro, %r_rt, 8192; mul.wide.u32 %rd_co, %r_col0, 4;")
                self.emit("    add.u64 %rd_op, %rd_Slots, %rd_ro; add.u64 %rd_op, %rd_op, %rd_co;")
                for br in (0, 1):
                    f0 = f"%f_acc_{mi}_{br}_{ri*2}"
                    f1 = f"%f_acc_{mi}_{br}_{ri*2+1}"
                    self.emit(f"    mul.rn.f32 %f_v0, {f0}, %f_eff; mul.rn.f32 %f_v1, {f1}, %f_eff;")
                    self.emit(f"    st.global.v2.f32 [%rd_op+{br*32}], {{%f_v0, %f_v1}};")
                self.emit(f"{l_sk}:")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 9. pf_moe_reduce_top8_hc_cn: ordered slot 0..7 + SharedOut*ShGate + HC add + Gemma RMSNorm
    #    Grid = (M, 1, 1) (preferred) or (M, 4, 1), Block = (256, 1, 1).
    # =========================================================================
    def emit_pf_moe_reduce_top8_hc_cn(self):
        self.begin_kernel([
            ".visible .entry pf_moe_reduce_top8_hc_cn(",
            "    .param .u64 p_Slots, .param .u64 p_SharedOut, .param .u64 p_ShGate,",
            "    .param .u64 p_X4, .param .u64 p_Inj, .param .u64 p_NextNorm, .param .u64 p_NextXn,",
            "    .param .u32 p_M, .param .u32 p_HasNextNorm",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_Sl, [p_Slots]; ld.param.u64 %rd_ShO, [p_SharedOut]; ld.param.u64 %rd_ShG, [p_ShGate];")
        self.emit("    ld.param.u64 %rd_X4, [p_X4]; ld.param.u64 %rd_Inj, [p_Inj]; ld.param.u64 %rd_NW, [p_NextNorm]; ld.param.u64 %rd_NX, [p_NextXn];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_HN, [p_HasNextNorm];")
        self.emit("    mov.u32 %r_m, %ctaid.x; mov.u32 %r_by, %ctaid.y; mov.u32 %r_ny, %nctaid.y; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_m, %r_M; @%p_oob bra {l_ex};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mov.u32 %r_sbase, smem;")

        self.emit("    mul.wide.u32 %rd_sm, %r_m, 65536; mul.wide.u32 %rd_t16, %r_tid, 16;")
        self.emit("    add.u64 %rd_sp, %rd_Sl, %rd_sm; add.u64 %rd_sp, %rd_sp, %rd_t16;")
        self.emit("    ld.global.cs.v4.f32 {%f_b0,%f_b1,%f_b2,%f_b3}, [%rd_sp];")
        self.emit("    ld.global.cs.v4.f32 {%f_b4,%f_b5,%f_b6,%f_b7}, [%rd_sp+4096];")
        for s in range(1, 8):
            self.emit(f"    ld.global.cs.v4.f32 {{%f_t0,%f_t1,%f_t2,%f_t3}}, [%rd_sp+{s*8192}];")
            self.emit("    add.rn.f32 %f_b0, %f_b0, %f_t0; add.rn.f32 %f_b1, %f_b1, %f_t1; add.rn.f32 %f_b2, %f_b2, %f_t2; add.rn.f32 %f_b3, %f_b3, %f_t3;")
            self.emit(f"    ld.global.cs.v4.f32 {{%f_t0,%f_t1,%f_t2,%f_t3}}, [%rd_sp+{s*8192+4096}];")
            self.emit("    add.rn.f32 %f_b4, %f_b4, %f_t0; add.rn.f32 %f_b5, %f_b5, %f_t1; add.rn.f32 %f_b6, %f_b6, %f_t2; add.rn.f32 %f_b7, %f_b7, %f_t3;")

        l_nsh = self.lbl("nsh")
        self.emit(f"    setp.eq.u64 %p_ns, %rd_ShO, 0; @%p_ns bra {l_nsh};")
        self.emit("    mov.f32 %f_sg, 0f3F800000; setp.ne.u64 %p_sg, %rd_ShG, 0;")
        l_nsg = self.lbl("nsg")
        self.emit(f"    @!%p_sg bra {l_nsg}; mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_p, %rd_ShG, %rd_m4; ld.global.ca.f32 %f_sg, [%rd_p];")
        self.emit(f"{l_nsg}:")
        self.emit("    mul.wide.u32 %rd_bm, %r_m, 8192; add.u64 %rd_p, %rd_ShO, %rd_bm; add.u64 %rd_p, %rd_p, %rd_t16;")
        self.emit("    ld.global.cs.v4.f32 {%f_t0,%f_t1,%f_t2,%f_t3}, [%rd_p];")
        for i in range(4):
            self.emit(f"    fma.rn.f32 %f_b{i}, %f_t{i}, %f_sg, %f_b{i};")
        self.emit("    ld.global.cs.v4.f32 {%f_t0,%f_t1,%f_t2,%f_t3}, [%rd_p+4096];")
        for i in range(4):
            self.emit(f"    fma.rn.f32 %f_b{i+4}, %f_t{i}, %f_sg, %f_b{i+4};")
        self.emit(f"{l_nsh}:")

        self.emit("    setp.eq.u32 %p_g4, %r_ny, 4; selp.u32 %r_s, %r_by, 0, %p_g4; add.u32 %r_s1, %r_by, 1; selp.u32 %r_send, %r_s1, 4, %p_g4;")
        self.emit("    setp.ne.u32 %p_hn, %r_HN, 0; setp.ne.u64 %p_nwo, %rd_NW, 0; setp.ne.u64 %p_nxo, %rd_NX, 0;")
        self.emit("    and.pred %p_hn, %p_hn, %p_nwo; and.pred %p_hn, %p_hn, %p_nxo;")
        self.emit("    mul.wide.u32 %rd_xm, %r_m, 32768; mul.wide.u32 %rd_om, %r_m, 16384; mul.wide.u32 %rd_t8, %r_tid, 8;")

        l_sl = self.lbl("sl"); l_nn = self.lbl("nn")
        self.emit(f"{l_sl}: setp.ge.u32 %p_d, %r_s, %r_send; @%p_d bra {l_ex};")
        self.emit("    mad.lo.u32 %r_ii, %r_m, 4, %r_s; mul.wide.u32 %rd_io, %r_ii, 4; add.u64 %rd_ip, %rd_Inj, %rd_io; ld.global.ca.f32 %f_ij, [%rd_ip];")
        self.emit("    mul.wide.u32 %rd_xs, %r_s, 8192; add.u64 %rd_xp, %rd_X4, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    ld.global.v4.f32 {%f_x0,%f_x1,%f_x2,%f_x3}, [%rd_xp]; ld.global.v4.f32 {%f_x4,%f_x5,%f_x6,%f_x7}, [%rd_xp+4096];")
        for i in range(8):
            self.emit(f"    fma.rn.f32 %f_x{i}, %f_b{i}, %f_ij, %f_x{i};")
        self.emit("    st.global.v4.f32 [%rd_xp], {%f_x0,%f_x1,%f_x2,%f_x3}; st.global.v4.f32 [%rd_xp+4096], {%f_x4,%f_x5,%f_x6,%f_x7};")
        self.emit(f"    @!%p_hn bra {l_nn};")
        self.emit("    mul.f32 %f_ss, %f_x0, %f_x0;")
        for i in range(1, 8):
            self.emit(f"    fma.rn.f32 %f_ss, %f_x{i}, %f_x{i}, %f_ss;")
        self.emit_cta_sum_256("%f_ss", 0)
        self.emit("    mul.f32 %f_ss, %f_ss, 0f3A000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.f32 %f_rr, %f_ss;")
        self.emit("    mul.wide.u32 %rd_so2, %r_s, 4096; add.u64 %rd_wp, %rd_NW, %rd_so2; add.u64 %rd_wp, %rd_wp, %rd_t8;")
        self.emit("    add.u64 %rd_op, %rd_NX, %rd_om; add.u64 %rd_op, %rd_op, %rd_so2; add.u64 %rd_op, %rd_op, %rd_t8;")
        for hi, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.ca.v2.u32 {{%r_w0,%r_w1}}, [%rd_wp+{boff}];")
            for k in range(4):
                wr = "%r_w0" if k < 2 else "%r_w1"
                self.emit(f"    shl.b32 %r_t, {wr}, 16;" if k % 2 == 0 else f"    and.b32 %r_t, {wr}, 0xFFFF0000;")
                self.emit(f"    mov.b32 %f_w, %r_t; add.f32 %f_w, %f_w, 0f3F800000; mul.f32 %f_v, %f_x{hi+k}, %f_rr; mul.f32 %f_v, %f_v, %f_w; cvt.rn.f16.f32 %h_o{k%2}, %f_v;")
                if k % 2 == 1:
                    self.emit(f"    mov.b32 %r_o{k//2}, {{%h_o0, %h_o1}};")
            self.emit(f"    st.global.v2.u32 [%rd_op+{boff}], {{%r_o0, %r_o1}};")
        self.emit(f"{l_nn}: add.u32 %r_s, %r_s, 1; bra {l_sl};")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 10. pf_ple_gate_conv_add: exact match to ple_gate_conv_batch with 16-row
    #     L2-resident ring buffer in ScratchNorm_f32 (eliminates 9-load/9-store shift!).
    #     Grid = (4, 1, 1), Block = (256, 1, 1).
    # =========================================================================
    def emit_pf_ple_gate_conv_add(self):
        self.begin_kernel([
            ".visible .entry pf_ple_gate_conv_add(",
            "    .param .u64 p_PleKv, .param .u64 p_X4, .param .u64 p_NormK, .param .u64 p_NormQ,",
            "    .param .u64 p_NormC, .param .u64 p_ConvW, .param .u64 p_ConvStIn,",
            "    .param .u64 p_ConvStOut, .param .u64 p_ScratchNorm, .param .u32 p_M",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_KV, [p_PleKv]; ld.param.u64 %rd_X4, [p_X4];")
        self.emit("    ld.param.u64 %rd_NK, [p_NormK]; ld.param.u64 %rd_NQ, [p_NormQ]; ld.param.u64 %rd_NC, [p_NormC];")
        self.emit("    ld.param.u64 %rd_CW, [p_ConvW]; ld.param.u64 %rd_CSI, [p_ConvStIn]; ld.param.u64 %rd_CSO, [p_ConvStOut];")
        self.emit("    ld.param.u64 %rd_SN, [p_ScratchNorm]; ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_s, %ctaid.x; mov.u32 %r_by, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_pex = self.lbl("pex")
        self.emit(f"    setp.ne.u32 %p_po, %r_by, 0; setp.ge.u32 %p_so, %r_s, 4; or.pred %p_po, %p_po, %p_so; @%p_po bra {l_pex};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mov.u32 %r_sbase, smem;")
        self.emit("    shl.b32 %r_sb, %r_s, 11; mul.wide.u32 %rd_xs, %r_s, 8192; mul.wide.u32 %rd_s2, %r_s, 4096;")
        self.emit("    mul.wide.u32 %rd_t16, %r_tid, 16; mul.wide.u32 %rd_t8, %r_tid, 8;")
        self.emit("    add.u64 %rd_nqp, %rd_NQ, %rd_s2; add.u64 %rd_nqp, %rd_nqp, %rd_t8;")
        self.emit("    add.u64 %rd_nkp, %rd_NK, %rd_s2; add.u64 %rd_nkp, %rd_nkp, %rd_t8;")
        self.emit("    add.u64 %rd_ncp, %rd_NC, %rd_s2; add.u64 %rd_ncp, %rd_ncp, %rd_t8;")

        self.emit("    mov.u32 %r_m, 0;")
        l_ml = self.lbl("ml"); l_md = self.lbl("md")
        self.emit(f"{l_ml}: setp.ge.u32 %p_d, %r_m, %r_M; @%p_d bra {l_md};")
        self.emit("    mul.wide.u32 %rd_xm, %r_m, 32768; add.u64 %rd_xp, %rd_X4, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    ld.global.v4.f32 {%f_q0,%f_q1,%f_q2,%f_q3}, [%rd_xp]; ld.global.v4.f32 {%f_q4,%f_q5,%f_q6,%f_q7}, [%rd_xp+4096];")
        self.emit("    mul.wide.u32 %rd_km, %r_m, 40960; add.u64 %rd_kb, %rd_KV, %rd_km;")
        self.emit("    add.u64 %rd_kp, %rd_kb, %rd_xs; add.u64 %rd_kp, %rd_kp, %rd_t16;")
        self.emit("    ld.global.cs.v4.f32 {%f_k0,%f_k1,%f_k2,%f_k3}, [%rd_kp]; ld.global.cs.v4.f32 {%f_k4,%f_k5,%f_k6,%f_k7}, [%rd_kp+4096];")
        self.emit("    add.u64 %rd_vp, %rd_kb, 32768; add.u64 %rd_vp, %rd_vp, %rd_t16;")
        self.emit("    ld.global.cs.v4.f32 {%f_v0,%f_v1,%f_v2,%f_v3}, [%rd_vp]; ld.global.cs.v4.f32 {%f_v4,%f_v5,%f_v6,%f_v7}, [%rd_vp+4096];")

        self.emit("    mov.f32 %f_qs, 0f00000000; mov.f32 %f_ks, 0f00000000;")
        for i in range(8):
            self.emit(f"    fma.rn.f32 %f_qs, %f_q{i}, %f_q{i}, %f_qs; fma.rn.f32 %f_ks, %f_k{i}, %f_k{i}, %f_ks;")
        self.emit_cta_sum_256("%f_qs", 0)
        self.emit_cta_sum_256("%f_ks", 0)
        self.emit("    mul.f32 %f_qs, %f_qs, 0f3A000000; add.f32 %f_qs, %f_qs, 0f358637BD; rsqrt.approx.f32 %f_rq, %f_qs;")
        self.emit("    mul.f32 %f_ks, %f_ks, 0f3A000000; add.f32 %f_ks, %f_ks, 0f358637BD; rsqrt.approx.f32 %f_rk, %f_ks;")

        self.emit("    mov.f32 %f_dot, 0f00000000;")
        for hi, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.ca.v2.u32 {{%r_a0,%r_a1}}, [%rd_nqp+{boff}]; ld.global.ca.v2.u32 {{%r_b0,%r_b1}}, [%rd_nkp+{boff}];")
            for k in range(4):
                ra, rb = ("%r_a0" if k < 2 else "%r_a1"), ("%r_b0" if k < 2 else "%r_b1")
                if k % 2 == 0:
                    self.emit(f"    shl.b32 %r_ta, {ra}, 16; shl.b32 %r_tb, {rb}, 16;")
                else:
                    self.emit(f"    and.b32 %r_ta, {ra}, 0xFFFF0000; and.b32 %r_tb, {rb}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_wa, %r_ta; add.f32 %f_wa, %f_wa, 0f3F800000; mov.b32 %f_wb, %r_tb; add.f32 %f_wb, %f_wb, 0f3F800000;")
                self.emit(f"    mul.f32 %f_qa, %f_q{hi+k}, %f_rq; mul.f32 %f_qa, %f_qa, %f_wa;")
                self.emit(f"    mul.f32 %f_ka, %f_k{hi+k}, %f_rk; mul.f32 %f_ka, %f_ka, %f_wb;")
                self.emit("    fma.rn.f32 %f_dot, %f_qa, %f_ka, %f_dot;")
        self.emit_cta_sum_256("%f_dot", 0)
        self.emit("    mul.f32 %f_g, %f_dot, 0f3CB504F3; abs.f32 %f_ga, %f_g; max.f32 %f_ga, %f_ga, 0f358637BD; sqrt.approx.f32 %f_gsq, %f_ga;")
        self.emit("    setp.eq.f32 %p_gz, %f_g, 0f00000000; setp.lt.f32 %p_gn, %f_g, 0f00000000; neg.f32 %f_gsqn, %f_gsq;")
        self.emit("    selp.f32 %f_g, %f_gsqn, %f_gsq, %p_gn; selp.f32 %f_g, 0f00000000, %f_g, %p_gz;")
        self.emit_fast_sigmoid("%f_gate", "%f_g")

        self.emit("    mov.f32 %f_vs, 0f00000000;")
        for i in range(8):
            self.emit(f"    mul.f32 %f_v{i}, %f_v{i}, %f_gate; fma.rn.f32 %f_vs, %f_v{i}, %f_v{i}, %f_vs;")
        self.emit_cta_sum_256("%f_vs", 0)
        self.emit("    mul.f32 %f_vs, %f_vs, 0f3A000000; add.f32 %f_vs, %f_vs, 0f358637BD; rsqrt.approx.f32 %f_rv, %f_vs;")

        for hi, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.ca.v2.u32 {{%r_c0,%r_c1}}, [%rd_ncp+{boff}];")
            for k in range(4):
                rc = "%r_c0" if k < 2 else "%r_c1"
                self.emit(f"    shl.b32 %r_tc, {rc}, 16;" if k % 2 == 0 else f"    and.b32 %r_tc, {rc}, 0xFFFF0000;")
                self.emit(f"    mov.b32 %f_wc, %r_tc; add.f32 %f_wc, %f_wc, 0f3F800000; mul.f32 %f_n{hi+k}, %f_v{hi+k}, %f_rv; mul.f32 %f_n{hi+k}, %f_n{hi+k}, %f_wc;")

        # Write gvn to ScratchNorm[(m & 15), s, d] (16-row ring stays inside 512 KB L2!)
        self.emit("    and.b32 %r_rs, %r_m, 15; mul.wide.u32 %rd_rm, %r_rs, 32768; add.u64 %rd_snp, %rd_SN, %rd_rm; add.u64 %rd_snp, %rd_snp, %rd_xs; add.u64 %rd_snp, %rd_snp, %rd_t16;")
        self.emit("    st.global.v4.f32 [%rd_snp], {%f_n0,%f_n1,%f_n2,%f_n3}; st.global.v4.f32 [%rd_snp+4096], {%f_n4,%f_n5,%f_n6,%f_n7};")

        # Load dilated taps (m-9, m-6, m-3) from ring or ConvStIn, apply k=4 conv + silu
        for hi, boff in ((0, 0), (4, 4096)):
            for ti, lag in ((0, 9), (1, 6), (2, 3)):
                l_hi = self.lbl(f"plh_{hi}_{lag}"); l_dn = self.lbl(f"pld_{hi}_{lag}")
                self.emit(f"    setp.lt.u32 %p_hi, %r_m, {lag}; @%p_hi bra {l_hi};")
                self.emit(f"    sub.u32 %r_tm, %r_m, {lag}; and.b32 %r_tm, %r_tm, 15; mul.wide.u32 %rd_tm, %r_tm, 32768;")
                self.emit(f"    add.u64 %rd_tp, %rd_SN, %rd_tm; add.u64 %rd_tp, %rd_tp, %rd_xs; add.u64 %rd_tp, %rd_tp, %rd_t16;")
                self.emit(f"    ld.global.ca.v4.f32 {{%f_c{ti}_0,%f_c{ti}_1,%f_c{ti}_2,%f_c{ti}_3}}, [%rd_tp+{boff}]; bra {l_dn};")
                self.emit(f"{l_hi}:")
                self.emit(f"    add.u32 %r_slot, %r_m, {9 - lag};")
                for k in range(4):
                    self.emit(f"    shl.b32 %r_ch, %r_tid, 2; add.u32 %r_ch, %r_ch, {hi*256 + k}; add.u32 %r_ch, %r_ch, %r_sb;")
                    self.emit(f"    mad.lo.u32 %r_ci, %r_ch, 9, %r_slot; mul.wide.u32 %rd_ci, %r_ci, 4; add.u64 %rd_tp, %rd_CSI, %rd_ci; ld.global.ca.f32 %f_c{ti}_{k}, [%rd_tp];")
                self.emit(f"{l_dn}:")
            for k in range(4):
                self.emit(f"    shl.b32 %r_ch, %r_tid, 2; add.u32 %r_ch, %r_ch, {hi*256 + k}; add.u32 %r_ch, %r_ch, %r_sb;")
                self.emit("    mul.wide.u32 %rd_cwo, %r_ch, 8; add.u64 %rd_cwp, %rd_CW, %rd_cwo; ld.global.ca.v2.u32 {%r_w01, %r_w23}, [%rd_cwp];")
                self.emit("    shl.b32 %r_t, %r_w01, 16; mov.b32 %f_w0, %r_t; and.b32 %r_t, %r_w01, 0xFFFF0000; mov.b32 %f_w1, %r_t;")
                self.emit("    shl.b32 %r_t, %r_w23, 16; mov.b32 %f_w2, %r_t; and.b32 %r_t, %r_w23, 0xFFFF0000; mov.b32 %f_w3, %r_t;")
                self.emit(f"    mul.f32 %f_co, %f_c0_{k}, %f_w0; fma.rn.f32 %f_co, %f_c1_{k}, %f_w1, %f_co; fma.rn.f32 %f_co, %f_c2_{k}, %f_w2, %f_co; fma.rn.f32 %f_co, %f_n{hi+k}, %f_w3, %f_co;")
                self.emit_fast_silu("%f_co", "%f_co", "%f_st")
                self.emit(f"    add.f32 %f_q{hi+k}, %f_q{hi+k}, %f_v{hi+k}; add.f32 %f_q{hi+k}, %f_q{hi+k}, %f_co;")
        self.emit("    st.global.v4.f32 [%rd_xp], {%f_q0,%f_q1,%f_q2,%f_q3}; st.global.v4.f32 [%rd_xp+4096], {%f_q4,%f_q5,%f_q6,%f_q7};")
        self.emit(f"    add.u32 %r_m, %r_m, 1; bra {l_ml};")
        self.emit(f"{l_md}:")

        # Write final 9-slot dilated conv state ConvStOut[ch, 0..8]
        for hi in (0, 4):
            for k in range(4):
                self.emit(f"    shl.b32 %r_ch, %r_tid, 2; add.u32 %r_ch, %r_ch, {hi*256 + k}; add.u32 %r_ch, %r_ch, %r_sb;")
                self.emit("    mul.wide.u32 %rd_co, %r_ch, 36; add.u64 %rd_cso, %rd_CSO, %rd_co;")
                for si in range(9):
                    lag = 9 - si
                    l_old = self.lbl(f"po_{hi}_{k}_{si}"); l_wd = self.lbl(f"pwd_{hi}_{k}_{si}")
                    self.emit(f"    setp.lt.u32 %p_ol, %r_M, {lag}; @%p_ol bra {l_old};")
                    self.emit(f"    sub.u32 %r_tm, %r_M, {lag}; and.b32 %r_tm, %r_tm, 15; mul.wide.u32 %rd_tm, %r_tm, 32768;")
                    self.emit(f"    mul.wide.u32 %rd_c4, %r_ch, 4; add.u64 %rd_tp, %rd_SN, %rd_tm; add.u64 %rd_tp, %rd_tp, %rd_c4; ld.global.ca.f32 %f_sv, [%rd_tp]; bra {l_wd};")
                    self.emit(f"{l_old}:")
                    self.emit(f"    add.u32 %r_os, %r_M, {si}; mul.wide.u32 %rd_os, %r_os, 4; add.u64 %rd_tp, %rd_CSI, %rd_co; add.u64 %rd_tp, %rd_tp, %rd_os; ld.global.ca.f32 %f_sv, [%rd_tp];")
                    self.emit(f"{l_wd}: st.global.f32 [%rd_cso+{si*4}], %f_sv;")
        self.emit(f"{l_pex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 11. pf_gdn_conv_gate_pre: parallel over (96, ceil(M/64)), Block=(128,1,1)
    #     Also works if launched (96, 1, 1) via grid-stride loop over chunks!
    # =========================================================================
    def emit_pf_gdn_conv_gate_pre(self):
        self.begin_kernel([
            ".visible .entry pf_gdn_conv_gate_pre(",
            "    .param .u64 p_Mixed, .param .u64 p_Qkvz, .param .u64 p_AbW,",
            "    .param .u64 p_Alog, .param .u64 p_DtBias, .param .u64 p_ConvW,",
            "    .param .u64 p_ConvIn, .param .u64 p_ConvOut,",
            "    .param .u64 p_Qn, .param .u64 p_Kn, .param .u64 p_V,",
            "    .param .u64 p_Gcum, .param .u64 p_Beta, .param .u32 p_M",
            ")",
            ".reqntid 128, 1, 1",
            "{",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_Mix, [p_Mixed]; ld.param.u64 %rd_Qkvz, [p_Qkvz]; ld.param.u64 %rd_ABW, [p_AbW];")
        self.emit("    ld.param.u64 %rd_AL, [p_Alog]; ld.param.u64 %rd_DtB, [p_DtBias]; ld.param.u64 %rd_CW, [p_ConvW];")
        self.emit("    ld.param.u64 %rd_CI, [p_ConvIn]; ld.param.u64 %rd_CO, [p_ConvOut];")
        self.emit("    ld.param.u64 %rd_Qn, [p_Qn]; ld.param.u64 %rd_Kn, [p_Kn]; ld.param.u64 %rd_V, [p_V];")
        self.emit("    ld.param.u64 %rd_Gc, [p_Gcum]; ld.param.u64 %rd_Bt, [p_Beta]; ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_cx, %ctaid.x; mov.u32 %r_nx, %nctaid.x; mov.u32 %r_cy, %ctaid.y; mov.u32 %r_ny0, %nctaid.y; mov.u32 %r_tid, %tid.x;")
        # Support both Grid=(96, ceil(M/64), 1)/(96, 1, 1) and Grid=(ceil(M/32), 256, 1)
        self.emit("    setp.eq.u32 %p_swg, %r_ny0, 256;")
        self.emit("    selp.u32 %r_cta, %r_cy, %r_cx, %p_swg; selp.u32 %r_by, %r_cx, %r_cy, %p_swg; selp.u32 %r_ny, %r_nx, %r_ny0, %p_swg;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mov.u32 %r_sbase, smem;")
        self.emit("    add.u32 %r_nch, %r_M, 63; shr.u32 %r_nch, %r_nch, 6;")
        l_ex = self.lbl("ex"); l_cb = self.lbl("cb")
        self.emit(f"    setp.eq.u32 %p_mz, %r_M, 0; setp.ge.u32 %p_coob, %r_cta, 96; or.pred %p_mz, %p_mz, %p_coob; @%p_mz bra {l_ex};")
        self.emit(f"    setp.ge.u32 %p_cb, %r_cta, 32; @%p_cb bra {l_cb};")

        # CTAs 0..31: a, b, g_cum (reset per C=64 chunk!), beta
        self.emit("    mul.wide.u32 %rd_ar, %r_cta, 4096; mul.wide.u32 %rd_to, %r_tid, 32;")
        self.emit("    add.u64 %rd_ap, %rd_ABW, %rd_ar; add.u64 %rd_ap, %rd_ap, %rd_to; add.u64 %rd_bp, %rd_ap, 131072;")
        self.emit("    ld.global.ca.v4.u32 {%r_a0,%r_a1,%r_a2,%r_a3}, [%rd_ap]; ld.global.ca.v4.u32 {%r_a4,%r_a5,%r_a6,%r_a7}, [%rd_ap+16];")
        self.emit("    ld.global.ca.v4.u32 {%r_b0,%r_b1,%r_b2,%r_b3}, [%rd_bp]; ld.global.ca.v4.u32 {%r_b4,%r_b5,%r_b6,%r_b7}, [%rd_bp+16];")
        self.emit("    mul.wide.u32 %rd_ho, %r_cta, 4; add.u64 %rd_p, %rd_AL, %rd_ho; ld.global.ca.f32 %f_al, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_DtB, %rd_ho; ld.global.ca.f32 %f_dtb, [%rd_p];")
        self.emit("    mul.f32 %f_ea, %f_al, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_ea, %f_ea;")

        self.emit("    mov.u32 %r_c, %r_by;")
        l_acl = self.lbl("acl"); l_aml = self.lbl("aml"); l_amd = self.lbl("amd")
        self.emit(f"{l_acl}: setp.ge.u32 %p_cd, %r_c, %r_nch; @%p_cd bra {l_ex};")
        self.emit("    shl.b32 %r_m0, %r_c, 6; add.u32 %r_me, %r_m0, 64; min.u32 %r_me, %r_me, %r_M;")
        self.emit("    mov.f32 %f_grun, 0f00000000; mov.u32 %r_m, %r_m0;")
        self.emit(f"{l_aml}: setp.ge.u32 %p_md, %r_m, %r_me; @%p_md bra {l_amd};")
        self.emit("    mul.wide.u32 %rd_mo, %r_m, 4096; add.u64 %rd_xp, %rd_Mix, %rd_mo; add.u64 %rd_xp, %rd_xp, %rd_to;")
        self.emit("    mov.f32 %f_da, 0f00000000; mov.f32 %f_db, 0f00000000;")
        for blk, base in ((0, 0), (16, 4)):
            self.emit(f"    ld.global.ca.v4.u32 {{%r_x0,%r_x1,%r_x2,%r_x3}}, [%rd_xp+{blk}];")
            for k in range(4):
                self.emit(f"    mov.b32 {{%h_x0,%h_x1}}, %r_x{k}; cvt.f32.f16 %f_x0, %h_x0; cvt.f32.f16 %f_x1, %h_x1;")
                self.emit(f"    shl.b32 %r_t0, %r_a{base+k}, 16; mov.b32 %f_w0, %r_t0; and.b32 %r_t1, %r_a{base+k}, 0xFFFF0000; mov.b32 %f_w1, %r_t1;")
                self.emit("    fma.rn.f32 %f_da, %f_x0, %f_w0, %f_da; fma.rn.f32 %f_da, %f_x1, %f_w1, %f_da;")
                self.emit(f"    shl.b32 %r_t0, %r_b{base+k}, 16; mov.b32 %f_w0, %r_t0; and.b32 %r_t1, %r_b{base+k}, 0xFFFF0000; mov.b32 %f_w1, %r_t1;")
                self.emit("    fma.rn.f32 %f_db, %f_x0, %f_w0, %f_db; fma.rn.f32 %f_db, %f_x1, %f_w1, %f_db;")
        self.emit_cta_sum_128("%f_da", 0)
        self.emit_cta_sum_128("%f_db", 16)
        l_n0 = self.lbl("abn0")
        self.emit(f"    setp.ne.u32 %p_n0, %r_tid, 0; @%p_n0 bra {l_n0};")
        self.emit_fast_sigmoid("%f_beta", "%f_db")
        self.emit("    add.f32 %f_z, %f_da, %f_dtb; setp.gt.f32 %p_sp, %f_z, 0f41A00000;")
        self.emit("    mul.f32 %f_e, %f_z, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_e, %f_e; add.f32 %f_e, %f_e, 0f3F800000; lg2.approx.ftz.f32 %f_e, %f_e;")
        self.emit("    mul.f32 %f_sp, %f_e, 0f3F317218; selp.f32 %f_sp, %f_z, %f_sp, %p_sp;")
        self.emit(f"    mul.f32 %f_g, %f_ea, %f_sp; neg.f32 %f_g, %f_g; max.f32 %f_g, %f_g, {f32_hex(-1e4)}; min.f32 %f_g, %f_g, 0f00000000;")
        self.emit("    add.rn.f32 %f_grun, %f_grun, %f_g;")
        self.emit("    mad.lo.u32 %r_di, %r_m, 32, %r_cta; mul.wide.u32 %rd_do, %r_di, 4;")
        self.emit("    add.u64 %rd_p, %rd_Gc, %rd_do; st.global.f32 [%rd_p], %f_grun;")
        self.emit("    add.u64 %rd_p, %rd_Bt, %rd_do; st.global.f32 [%rd_p], %f_beta;")
        self.emit(f"{l_n0}: add.u32 %r_m, %r_m, 1; bra {l_aml};")
        self.emit(f"{l_amd}: add.u32 %r_c, %r_c, %r_ny; bra {l_acl};")

        # CTAs 32..95: 64 heads of 128 channels — parallel per chunk with 3-token halo!
        self.emit(f"{l_cb}:")
        self.emit("    sub.u32 %r_chb, %r_cta, 32; mad.lo.u32 %r_ch, %r_chb, 128, %r_tid;")
        self.emit("    mul.wide.u32 %rd_cso, %r_ch, 12; add.u64 %rd_csi, %rd_CI, %rd_cso; add.u64 %rd_cso2, %rd_CO, %rd_cso;")
        self.emit("    mul.wide.u32 %rd_cwo, %r_ch, 8; add.u64 %rd_cwp, %rd_CW, %rd_cwo; ld.global.ca.v2.u32 {%r_w01, %r_w23}, [%rd_cwp];")
        self.emit("    shl.b32 %r_t, %r_w01, 16; mov.b32 %f_w0, %r_t; and.b32 %r_t, %r_w01, 0xFFFF0000; mov.b32 %f_w1, %r_t;")
        self.emit("    shl.b32 %r_t, %r_w23, 16; mov.b32 %f_w2, %r_t; and.b32 %r_t, %r_w23, 0xFFFF0000; mov.b32 %f_w3, %r_t;")
        self.emit("    setp.ge.u32 %p_v, %r_chb, 32; setp.lt.u32 %p_q, %r_chb, 16;")
        self.emit("    sub.u32 %r_lastc, %r_nch, 1; mul.wide.u32 %rd_ch4, %r_ch, 4;")

        self.emit("    mov.u32 %r_c, %r_by;")
        l_ccl = self.lbl("ccl"); l_cml = self.lbl("cml"); l_cmd = self.lbl("cmd")
        self.emit(f"{l_ccl}: setp.ge.u32 %p_cd, %r_c, %r_nch; @%p_cd bra {l_ex};")
        self.emit("    shl.b32 %r_m0, %r_c, 6; add.u32 %r_me, %r_m0, 64; min.u32 %r_me, %r_me, %r_M;")
        # Load 3-token halo (m0-3, m0-2, m0-1) from Qkvz or ConvIn
        for j, lag in ((0, 3), (1, 2), (2, 1)):
            l_hi = self.lbl(f"gh_{j}"); l_hd = self.lbl(f"ghd_{j}")
            self.emit(f"    setp.lt.u32 %p_hi, %r_m0, {lag}; @%p_hi bra {l_hi};")
            self.emit(f"    sub.u32 %r_tm, %r_m0, {lag}; mul.wide.u32 %rd_o, %r_tm, 49152; add.u64 %rd_p, %rd_Qkvz, %rd_o; add.u64 %rd_p, %rd_p, %rd_ch4;")
            self.emit(f"    ld.global.ca.f32 %f_s{j}, [%rd_p]; bra {l_hd};")
            self.emit(f"{l_hi}: ld.global.ca.f32 %f_s{j}, [%rd_csi+{j*4}];")
            self.emit(f"{l_hd}:")

        self.emit("    mov.u32 %r_m, %r_m0;")
        self.emit(f"{l_cml}: setp.ge.u32 %p_md, %r_m, %r_me; @%p_md bra {l_cmd};")
        self.emit("    mul.wide.u32 %rd_o, %r_m, 49152; add.u64 %rd_qp, %rd_Qkvz, %rd_o; add.u64 %rd_qp, %rd_qp, %rd_ch4; ld.global.ca.f32 %f_x, [%rd_qp];")
        self.emit("    mul.f32 %f_co, %f_s0, %f_w0; fma.rn.f32 %f_co, %f_s1, %f_w1, %f_co; fma.rn.f32 %f_co, %f_s2, %f_w2, %f_co; fma.rn.f32 %f_co, %f_x, %f_w3, %f_co;")
        self.emit("    mov.f32 %f_s0, %f_s1; mov.f32 %f_s1, %f_s2; mov.f32 %f_s2, %f_x;")
        self.emit_fast_silu("%f_co", "%f_co", "%f_st")
        l_qk = self.lbl("qk"); l_isk = self.lbl("isk"); l_cn = self.lbl("cn")
        self.emit(f"    @!%p_v bra {l_qk};")
        self.emit("    sub.u32 %r_vc, %r_ch, 4096; mad.lo.u32 %r_vi, %r_m, 4096, %r_vc; mul.wide.u32 %rd_vo, %r_vi, 2;")
        self.emit(f"    cvt.rn.f16.f32 %h_o, %f_co; add.u64 %rd_vp, %rd_V, %rd_vo; st.global.u16 [%rd_vp], %h_o; bra {l_cn};")
        self.emit(f"{l_qk}:")
        self.emit("    mul.f32 %f_sq, %f_co, %f_co;")
        self.emit_cta_sum_128("%f_sq", 0)
        self.emit("    add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq; mul.f32 %f_co, %f_co, %f_rn;")
        self.emit(f"    @!%p_q bra {l_isk};")
        self.emit("    mul.f32 %f_co, %f_co, 0f3DB504F3; cvt.rn.f16.f32 %h_o, %f_co;")
        self.emit("    mad.lo.u32 %r_oi, %r_m, 2048, %r_ch; mul.wide.u32 %rd_oo, %r_oi, 2; add.u64 %rd_op, %rd_Qn, %rd_oo; st.global.u16 [%rd_op], %h_o;")
        self.emit(f"    bra {l_cn};")
        self.emit(f"{l_isk}:")
        self.emit("    cvt.rn.f16.f32 %h_o, %f_co; sub.u32 %r_kc, %r_ch, 2048; mad.lo.u32 %r_oi, %r_m, 2048, %r_kc; mul.wide.u32 %rd_oo, %r_oi, 2;")
        self.emit("    add.u64 %rd_op, %rd_Kn, %rd_oo; st.global.u16 [%rd_op], %h_o;")
        self.emit(f"{l_cn}: add.u32 %r_m, %r_m, 1; bra {l_cml};")
        self.emit(f"{l_cmd}:")
        l_nsc = self.lbl("nsc")
        self.emit(f"    setp.ne.u32 %p_nlc, %r_c, %r_lastc; @%p_nlc bra {l_nsc};")
        self.emit("    st.global.f32 [%rd_cso2], %f_s0; st.global.f32 [%rd_cso2+4], %f_s1; st.global.f32 [%rd_cso2+8], %f_s2;")
        self.emit(f"{l_nsc}: add.u32 %r_c, %r_c, %r_ny; bra {l_ccl};")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 12. pf_gdn_wy_intra_c64: exact FP32 C=64 WY decomposition (A, L, T, W, U)
    #     Grid = (32, ceil(M/64), 1), Block = (128, 1, 1).
    #     smem[33536]: sm_K(16384) + sm_Q/sm_M(16384) + sm_g(256) + sm_b(256) + sm_bd(256)
    # =========================================================================
    def emit_pf_gdn_wy_intra_c64(self):
        self.begin_kernel([
            ".visible .entry pf_gdn_wy_intra_c64(",
            "    .param .u64 p_Qn, .param .u64 p_Kn, .param .u64 p_V,",
            "    .param .u64 p_Gcum, .param .u64 p_Beta,",
            "    .param .u64 p_W, .param .u64 p_U, .param .u64 p_A, .param .u32 p_M",
            ")",
            ".reqntid 128, 1, 1",
            ".maxnreg 128",
            "{",
        ], smem_bytes=45056)  # 33536 B used; padded to 45056 B (<48 KB static) so engine sets dyn_smem=0 (2 CTAs/SM)
        self.emit("    ld.param.u64 %rd_Q, [p_Qn]; ld.param.u64 %rd_K, [p_Kn]; ld.param.u64 %rd_V, [p_V];")
        self.emit("    ld.param.u64 %rd_Gc, [p_Gcum]; ld.param.u64 %rd_Bt, [p_Beta];")
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_U, [p_U]; ld.param.u64 %rd_A, [p_A]; ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_vh, %ctaid.x; mov.u32 %r_c, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_kh, %r_vh, 1; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, smem;")
        self.emit("    shl.b32 %r_m0, %r_c, 6; add.u32 %r_nch, %r_M, 63; shr.u32 %r_nch, %r_nch, 6;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_m0, %r_M; @%p_oob bra {l_ex};")
        self.emit("    sub.u32 %r_rem, %r_M, %r_m0; min.u32 %r_tlen, %r_rem, 64;")

        # Load g_cum[0..63], beta[0..63], bd[0..63] = beta*exp(g_cum)
        l_ng = self.lbl("ng"); l_gpad = self.lbl("gpad"); l_gdn = self.lbl("gdn")
        self.emit("    sub.u32 %r_lm, %r_tlen, 1; add.u32 %r_lm, %r_m0, %r_lm;")
        self.emit("    mad.lo.u32 %r_li, %r_lm, 32, %r_vh; mul.wide.u32 %rd_o, %r_li, 4; add.u64 %rd_p, %rd_Gc, %rd_o; ld.global.ca.f32 %f_glast, [%rd_p];")
        self.emit(f"    setp.ge.u32 %p_o, %r_tid, 64; @%p_o bra {l_ng};")
        self.emit("    mov.f32 %f_gv, %f_glast; mov.f32 %f_bv, 0f00000000; mov.f32 %f_bd, 0f00000000;")
        self.emit(f"    setp.ge.u32 %p_o, %r_tid, %r_tlen; @%p_o bra {l_gpad};")
        self.emit("    add.u32 %r_mg, %r_m0, %r_tid; mad.lo.u32 %r_gi, %r_mg, 32, %r_vh; mul.wide.u32 %rd_o, %r_gi, 4;")
        self.emit("    add.u64 %rd_p, %rd_Gc, %rd_o; ld.global.ca.f32 %f_gv, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_Bt, %rd_o; ld.global.ca.f32 %f_bv, [%rd_p];")
        self.emit("    mul.f32 %f_eg, %f_gv, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_eg, %f_eg; mul.f32 %f_bd, %f_bv, %f_eg;")
        self.emit(f"{l_gpad}: shl.b32 %r_to, %r_tid, 2; add.u32 %r_sp, %r_sbase, %r_to;")
        self.emit("    st.shared.f32 [%r_sp+32768], %f_gv; st.shared.f32 [%r_sp+33024], %f_bv; st.shared.f32 [%r_sp+33280], %f_bd;")
        self.emit(f"{l_ng}:")

        # Stage K -> sm_K (0..16383) and Q -> sm_Q (16384..32767) with P=16 XOR swizzle (128 thr -> 8 vecs/thr for 64x128!)
        self.emit("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15;")  # cr in 0..7, cv in 0..15
        self.emit("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        self.emit("    shl.b32 %r_co0, %r_cr, 8; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs; add.u32 %r_cps, %r_sbase, %r_co0;")
        self.emit("    shl.b32 %r_vb, %r_cv, 4; mul.wide.u32 %rd_kho, %r_kh, 256; cvt.u64.u32 %rd_vb, %r_vb; add.u64 %rd_kho, %rd_kho, %rd_vb;")
        for it in range(8):
            self.emit(f"    add.u32 %r_rl, %r_cr, {it*8}; setp.lt.u32 %p_v, %r_rl, %r_tlen; selp.u32 %r_sz, 16, 0, %p_v;")
            self.emit("    add.u32 %r_mg, %r_m0, %r_rl; mul.wide.u32 %rd_mo, %r_mg, 4096; add.u64 %rd_mo, %rd_mo, %rd_kho;")
            self.emit("    add.u64 %rd_t, %rd_K, %rd_mo; selp.u64 %rd_gk, %rd_t, %rd_K, %p_v;")
            self.emit("    add.u64 %rd_t, %rd_Q, %rd_mo; selp.u64 %rd_gq, %rd_t, %rd_Q, %p_v;")
            emit_cp_async_16(self, f"%r_cps+{it*2048}" if it else "%r_cps", "%rd_gk", "%r_sz")
            emit_cp_async_16(self, f"%r_cps+{16384 + it*2048}", "%rd_gq", "%r_sz")
        self.emit("    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;")

        # ldmatrix offsets (P=16): A uses x4 (16 rows per warp), B uses x4 (16 rows per np in 0..3)
        self.emit("    shl.b32 %r_lr, %r_wid, 4; and.b32 %r_t, %r_lane, 15; add.u32 %r_lr, %r_lr, %r_t;")
        self.emit("    shr.u32 %r_lv, %r_lane, 4; and.b32 %r_ld, %r_lane, 7; xor.b32 %r_lv, %r_lv, %r_ld;")
        self.emit("    shl.b32 %r_la, %r_lr, 8; shl.b32 %r_lv, %r_lv, 4; or.b32 %r_ldma, %r_la, %r_lv;")
        self.emit("    and.b32 %r_br, %r_lane, 7; shr.u32 %r_t, %r_lane, 4; shl.b32 %r_t, %r_t, 3; add.u32 %r_br, %r_br, %r_t;")
        self.emit("    shr.u32 %r_bv, %r_lane, 3; and.b32 %r_bv, %r_bv, 1; xor.b32 %r_bv, %r_bv, %r_ld;")
        self.emit("    shl.b32 %r_ba, %r_br, 8; shl.b32 %r_bv, %r_bv, 4; or.b32 %r_ldmb, %r_ba, %r_bv;")

        def emit_64x64_mma(a_sm_off: int, b_sm_off: int):
            for ni in range(8):
                for j in range(4):
                    self.emit(f"    mov.f32 %f_c_{ni}_{j}, 0f00000000;")
            for ks in range(8):
                self.emit(f"    xor.b32 %r_la, %r_ldma, {ks*32}; add.u32 %r_la, %r_sbase, %r_la;")
                emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], f"%r_la+{a_sm_off}" if a_sm_off else "%r_la")
                self.emit(f"    xor.b32 %r_ba, %r_ldmb, {ks*32}; add.u32 %r_ba, %r_sbase, %r_ba;")
                for np_i in range(4):
                    off_b = b_sm_off + np_i * 4096
                    emit_ldmatrix(self, ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], f"%r_ba+{off_b}" if off_b else "%r_ba")
                    n0, n1 = 2 * np_i, 2 * np_i + 1
                    emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_c_{n0}_{j}" for j in range(4)], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b0", "%r_b1"], [f"%f_c_{n0}_{j}" for j in range(4)])
                    emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_c_{n1}_{j}" for j in range(4)], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b2", "%r_b3"], [f"%f_c_{n1}_{j}" for j in range(4)])

        # Stage 2: A = tril(Q K^T) * exp(g_i - g_j) -> global A_f32[vh, c, 64, 64]
        emit_64x64_mma(16384, 0)
        self.emit("    mad.lo.u32 %r_ai, %r_vh, %r_nch, %r_c; mul.wide.u32 %rd_ab, %r_ai, 16384; add.u64 %rd_ab, %rd_A, %rd_ab;")
        self.emit("    shl.b32 %r_t2, %r_tid4, 1;")
        for ri, r_off in ((0, 0), (1, 8)):
            self.emit(f"    shl.b32 %r_i, %r_wid, 4; add.u32 %r_i, %r_i, %r_gid; add.u32 %r_i, %r_i, {r_off};")
            self.emit("    setp.lt.u32 %p_iv, %r_i, %r_tlen;")
            self.emit("    shl.b32 %r_io, %r_i, 2; add.u32 %r_io, %r_sbase, %r_io; ld.shared.f32 %f_gi, [%r_io+32768];")
            for ni in range(8):
                for ci in (0, 1):
                    fc = f"%f_c_{ni}_{ri*2+ci}"
                    self.emit(f"    add.u32 %r_j, %r_t2, {ni*8 + ci}; setp.le.and.u32 %p_ok, %r_j, %r_i, %p_iv;")
                    self.emit("    shl.b32 %r_jo, %r_j, 2; add.u32 %r_jo, %r_sbase, %r_jo; ld.shared.f32 %f_gj, [%r_jo+32768];")
                    self.emit("    sub.f32 %f_dg, %f_gi, %f_gj; min.f32 %f_dg, %f_dg, 0f00000000; mul.f32 %f_dg, %f_dg, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_dg, %f_dg;")
                    self.emit(f"    mul.f32 %f_v{ci}, {fc}, %f_dg; selp.f32 %f_v{ci}, %f_v{ci}, 0f00000000, %p_ok;")
                self.emit(f"    shl.b32 %r_ao, %r_i, 6; add.u32 %r_ao, %r_ao, %r_t2; add.u32 %r_ao, %r_ao, {ni*8};")
                self.emit("    mul.wide.u32 %rd_ao, %r_ao, 4; add.u64 %rd_ap, %rd_ab, %rd_ao; st.global.v2.f32 [%rd_ap], {%f_v0, %f_v1};")

        # Stage 3: L = tril(K K^T, -1) * exp(g_i - g_j) * beta_i -> sm_M (16384..32767)
        emit_64x64_mma(0, 0)
        self.emit("    bar.sync 0;")
        for ri, r_off in ((0, 0), (1, 8)):
            self.emit(f"    shl.b32 %r_i, %r_wid, 4; add.u32 %r_i, %r_i, %r_gid; add.u32 %r_i, %r_i, {r_off};")
            self.emit("    setp.lt.u32 %p_iv, %r_i, %r_tlen;")
            self.emit("    shl.b32 %r_io, %r_i, 2; add.u32 %r_io, %r_sbase, %r_io; ld.shared.f32 %f_gi, [%r_io+32768]; ld.shared.f32 %f_bi, [%r_io+33024];")
            for ni in range(8):
                for ci in (0, 1):
                    fc = f"%f_c_{ni}_{ri*2+ci}"
                    self.emit(f"    add.u32 %r_j, %r_t2, {ni*8 + ci}; setp.lt.and.u32 %p_ok, %r_j, %r_i, %p_iv;")
                    self.emit("    shl.b32 %r_jo, %r_j, 2; add.u32 %r_jo, %r_sbase, %r_jo; ld.shared.f32 %f_gj, [%r_jo+32768];")
                    self.emit("    sub.f32 %f_dg, %f_gi, %f_gj; min.f32 %f_dg, %f_dg, 0f00000000; mul.f32 %f_dg, %f_dg, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_dg, %f_dg;")
                    self.emit(f"    mul.f32 %f_v{ci}, {fc}, %f_dg; mul.f32 %f_v{ci}, %f_v{ci}, %f_bi; selp.f32 %f_v{ci}, %f_v{ci}, 0f00000000, %p_ok;")
                self.emit(f"    shl.b32 %r_mo, %r_i, 6; add.u32 %r_mo, %r_mo, %r_t2; add.u32 %r_mo, %r_mo, {ni*8}; shl.b32 %r_mo, %r_mo, 2;")
                self.emit("    add.u32 %r_mp, %r_sbase, %r_mo; st.shared.v2.f32 [%r_mp+16384], {%f_v0, %f_v1};")
        self.emit("    bar.sync 0;")

        # Stage 4: In-place forward substitution T = (I + L)^{-1} in sm_M
        l_nd = self.lbl("nd")
        self.emit(f"    setp.ge.u32 %p_o, %r_tid, 64; @%p_o bra {l_nd};")
        self.emit("    mul.lo.u32 %r_do, %r_tid, 260; add.u32 %r_dp, %r_sbase, %r_do; st.shared.f32 [%r_dp+16384], 0f3F800000;")
        self.emit(f"{l_nd}: bar.sync 0;")
        self.emit("    mov.u32 %r_i, 1;")
        l_il = self.lbl("invl"); l_id = self.lbl("invd"); l_is = self.lbl("invs"); l_kl = self.lbl("invk"); l_kd = self.lbl("invkd")
        self.emit(f"{l_il}: setp.ge.u32 %p_d, %r_i, %r_tlen; @%p_d bra {l_id};")
        self.emit(f"    setp.lt.u32 %p_act, %r_tid, %r_i; @!%p_act bra {l_is};")
        self.emit("    shl.b32 %r_irb, %r_i, 8; add.u32 %r_irb, %r_sbase, %r_irb;")
        self.emit("    shl.b32 %r_t4o, %r_tid, 2; add.u32 %r_p, %r_irb, %r_t4o; ld.shared.f32 %f_val, [%r_p+16384]; neg.f32 %f_val, %f_val;")
        self.emit("    add.u32 %r_k, %r_tid, 1;")
        self.emit(f"{l_kl}: setp.ge.u32 %p_kd, %r_k, %r_i; @%p_kd bra {l_kd};")
        self.emit("    shl.b32 %r_k4, %r_k, 2; add.u32 %r_p1, %r_irb, %r_k4; ld.shared.f32 %f_lik, [%r_p1+16384];")
        self.emit("    shl.b32 %r_p2, %r_k, 8; add.u32 %r_p2, %r_p2, %r_t4o; add.u32 %r_p2, %r_sbase, %r_p2; ld.shared.f32 %f_tkj, [%r_p2+16384];")
        self.emit(f"    neg.f32 %f_lik, %f_lik; fma.rn.f32 %f_val, %f_lik, %f_tkj, %f_val; add.u32 %r_k, %r_k, 1; bra {l_kl};")
        self.emit(f"{l_kd}:")
        self.emit(f"{l_is}: bar.sync 0;")
        l_iw = self.lbl("invw")
        self.emit(f"    @!%p_act bra {l_iw}; st.shared.f32 [%r_p+16384], %f_val;")
        self.emit(f"{l_iw}: bar.sync 0; add.u32 %r_i, %r_i, 1; bra {l_il};")
        self.emit(f"{l_id}:")

        # Helper to compute Out[i, d] = sum_{k=0..i} T[i,k] * scale[k] * sm_K[k, d] (sm_K is P=16 XOR-swizzled!)
        self.emit("    shr.u32 %r_dvec, %r_tid, 3; and.b32 %r_delem, %r_tid, 7; shl.b32 %r_delem, %r_delem, 1;")
        self.emit("    mul.wide.u32 %rd_vho, %r_vh, 512; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_vho, %rd_vho, %rd_t4;")

        def emit_t_mul_smk(scale_sm_off: int, rd_out: str):
            self.emit("    mov.u32 %r_i, 0;")
            lo = self.lbl("tmo"); lod = self.lbl("tmod"); li = self.lbl("tmi"); lid = self.lbl("tmid")
            self.emit(f"{lo}: setp.ge.u32 %p_d, %r_i, %r_tlen; @%p_d bra {lod};")
            self.emit("    mov.f32 %f_acc, 0f00000000; shl.b32 %r_irb, %r_i, 8; add.u32 %r_irb, %r_sbase, %r_irb; mov.u32 %r_k, 0;")
            self.emit(f"{li}: setp.gt.u32 %p_kd, %r_k, %r_i; @%p_kd bra {lid};")
            self.emit("    shl.b32 %r_k4, %r_k, 2; add.u32 %r_p1, %r_irb, %r_k4; ld.shared.f32 %f_tik, [%r_p1+16384];")
            self.emit(f"    add.u32 %r_p2, %r_sbase, %r_k4; ld.shared.f32 %f_sk, [%r_p2+{scale_sm_off}]; mul.f32 %f_tik, %f_tik, %f_sk;")
            self.emit("    and.b32 %r_k7, %r_k, 7; xor.b32 %r_sv, %r_dvec, %r_k7; shl.b32 %r_ko, %r_k, 8; shl.b32 %r_sv, %r_sv, 4;")
            self.emit("    add.u32 %r_ko, %r_ko, %r_sv; add.u32 %r_ko, %r_ko, %r_delem; add.u32 %r_ko, %r_sbase, %r_ko;")
            self.emit("    ld.shared.b16 %h_0, [%r_ko]; cvt.f32.f16 %f_kv, %h_0; fma.rn.f32 %f_acc, %f_tik, %f_kv, %f_acc;")
            self.emit(f"    add.u32 %r_k, %r_k, 1; bra {li};")
            self.emit(f"{lid}: add.u32 %r_mg, %r_m0, %r_i; mul.wide.u32 %rd_o, %r_mg, 16384; add.u64 %rd_p, {rd_out}, %rd_o; add.u64 %rd_p, %rd_p, %rd_vho;")
            self.emit(f"    st.global.f32 [%rd_p], %f_acc; add.u32 %r_i, %r_i, 1; bra {lo};")
            self.emit(f"{lod}:")

        # Stage 5: W = T @ diag(beta*exp(g)) K
        emit_t_mul_smk(33280, "%rd_W")
        self.emit("    bar.sync 0;")

        # Stage 6: Load V -> sm_K (0..16383), U = T @ diag(beta) V
        self.emit("    mul.wide.u32 %rd_vbo, %r_vh, 256; add.u64 %rd_vbo, %rd_vbo, %rd_vb;")
        for it in range(8):
            self.emit(f"    add.u32 %r_rl, %r_cr, {it*8}; setp.lt.u32 %p_v, %r_rl, %r_tlen; selp.u32 %r_sz, 16, 0, %p_v;")
            self.emit("    add.u32 %r_mg, %r_m0, %r_rl; mul.wide.u32 %rd_mo, %r_mg, 8192; add.u64 %rd_mo, %rd_mo, %rd_vbo;")
            self.emit("    add.u64 %rd_t, %rd_V, %rd_mo; selp.u64 %rd_gv, %rd_t, %rd_V, %p_v;")
            emit_cp_async_16(self, f"%r_cps+{it*2048}" if it else "%r_cps", "%rd_gv", "%r_sz")
        self.emit("    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;")
        emit_t_mul_smk(33024, "%rd_U")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 13. pf_gdn_carry_out_c64: register-resident FP32 S[128, 32] across all chunks
    #     Grid = (32, 4, 1), Block = (128, 1, 1). Supports state_is_bf16 (0=FP32, 1=BF16).
    #     smem[33024]: sm_X(8192) + sm_red(8192) [=sm_A(16384)] + sm_E(8192) + sm_O(8192) + sm_g(256)
    # =========================================================================
    def emit_pf_gdn_carry_out_c64(self):
        self.begin_kernel([
            ".visible .entry pf_gdn_carry_out_c64(",
            "    .param .u64 p_StateIn, .param .u64 p_StateOut,",
            "    .param .u64 p_Qn, .param .u64 p_Kn, .param .u64 p_W, .param .u64 p_U,",
            "    .param .u64 p_A, .param .u64 p_Gcum, .param .u64 p_Out,",
            "    .param .u32 p_M, .param .u32 p_StateIsBf16",
            ")",
            ".reqntid 128, 1, 1",
            ".maxnreg 128",
            "{",
        ], smem_bytes=33024)
        self.emit("    ld.param.u64 %rd_SI, [p_StateIn]; ld.param.u64 %rd_SO, [p_StateOut];")
        self.emit("    ld.param.u64 %rd_Q, [p_Qn]; ld.param.u64 %rd_K, [p_Kn]; ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_U, [p_U];")
        self.emit("    ld.param.u64 %rd_A, [p_A]; ld.param.u64 %rd_Gc, [p_Gcum]; ld.param.u64 %rd_Out, [p_Out];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_bf, [p_StateIsBf16];")
        self.emit("    mov.u32 %r_vh, %ctaid.x; mov.u32 %r_vb, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_kh, %r_vh, 1; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shl.b32 %r_kb, %r_wid, 5; shl.b32 %r_vc, %r_vb, 5; add.u32 %r_vc, %r_vc, %r_lane; mov.u32 %r_sbase, smem;")
        self.emit("    setp.ne.u32 %p_bf, %r_bf, 0;")

        # Load S[vh, wid*32..+31, vb*32+lane] into %f_s0..31
        l_lbf = self.lbl("lbf"); l_ldn = self.lbl("ldn")
        self.emit(f"    @%p_bf bra {l_lbf};")
        self.emit("    mul.wide.u32 %rd_vho, %r_vh, 65536; mul.wide.u32 %rd_kbo, %r_kb, 512; mul.wide.u32 %rd_vco, %r_vc, 4;")
        self.emit("    add.u64 %rd_spi, %rd_SI, %rd_vho; add.u64 %rd_spi, %rd_spi, %rd_kbo; add.u64 %rd_spi, %rd_spi, %rd_vco;")
        self.emit("    add.u64 %rd_spo, %rd_SO, %rd_vho; add.u64 %rd_spo, %rd_spo, %rd_kbo; add.u64 %rd_spo, %rd_spo, %rd_vco;")
        for ki in range(32):
            self.emit(f"    ld.global.ca.f32 %f_s{ki}, [%rd_spi+{ki*512}];")
        self.emit(f"    bra {l_ldn};")
        self.emit(f"{l_lbf}:")
        self.emit("    mul.wide.u32 %rd_vho, %r_vh, 32768; mul.wide.u32 %rd_kbo, %r_kb, 256; mul.wide.u32 %rd_vco, %r_vc, 2;")
        self.emit("    add.u64 %rd_spi, %rd_SI, %rd_vho; add.u64 %rd_spi, %rd_spi, %rd_kbo; add.u64 %rd_spi, %rd_spi, %rd_vco;")
        self.emit("    add.u64 %rd_spo, %rd_SO, %rd_vho; add.u64 %rd_spo, %rd_spo, %rd_kbo; add.u64 %rd_spo, %rd_spo, %rd_vco;")
        for ki in range(32):
            self.emit(f"    ld.global.ca.u16 %r_sb, [%rd_spi+{ki*256}]; shl.b32 %r_sb, %r_sb, 16; mov.b32 %f_s{ki}, %r_sb;")
        self.emit(f"{l_ldn}:")

        self.emit("    add.u32 %r_nch, %r_M, 63; shr.u32 %r_nch, %r_nch, 6; mov.u32 %r_c, 0;")
        self.emit("    mul.wide.u32 %rd_wk, %r_vh, 512; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_wk, %rd_wk, %rd_t4;")
        self.emit("    mul.wide.u32 %rd_qk, %r_kh, 256; mul.wide.u32 %rd_t2, %r_tid, 2; add.u64 %rd_qk, %rd_qk, %rd_t2;")
        self.emit("    mul.wide.u32 %rd_uv, %r_vh, 512; mul.wide.u32 %rd_v4, %r_vc, 4; add.u64 %rd_uv, %rd_uv, %rd_v4;")
        self.emit("    shl.b32 %r_xkb, %r_kb, 2; add.u32 %r_xkb, %r_sbase, %r_xkb;")
        self.emit("    shl.b32 %r_l4, %r_lane, 2; add.u32 %r_sl4, %r_sbase, %r_l4;")
        self.emit("    shl.b32 %r_wro, %r_wid, 11; add.u32 %r_wro, %r_sl4, %r_wro;")  # wid*16*32*4 = wid*2048

        l_cl = self.lbl("cl"); l_cd = self.lbl("cd")
        self.emit(f"{l_cl}: setp.ge.u32 %p_cd, %r_c, %r_nch; @%p_cd bra {l_cd};")
        self.emit("    shl.b32 %r_m0, %r_c, 6; sub.u32 %r_rem, %r_M, %r_m0; min.u32 %r_tlen, %r_rem, 64;")

        # Load g_cum[0..63] -> sm_g (32768)
        self.emit("    sub.u32 %r_lm, %r_tlen, 1; add.u32 %r_lm, %r_m0, %r_lm; mad.lo.u32 %r_gi, %r_lm, 32, %r_vh;")
        self.emit("    mul.wide.u32 %rd_o, %r_gi, 4; add.u64 %rd_p, %rd_Gc, %rd_o; ld.global.ca.f32 %f_glast, [%rd_p];")
        l_ng = self.lbl("ng"); l_gp = self.lbl("gp")
        self.emit(f"    setp.ge.u32 %p_o, %r_tid, 64; @%p_o bra {l_ng};")
        self.emit(f"    mov.f32 %f_gv, %f_glast; setp.ge.u32 %p_o, %r_tid, %r_tlen; @%p_o bra {l_gp};")
        self.emit("    add.u32 %r_mg, %r_m0, %r_tid; mad.lo.u32 %r_gi, %r_mg, 32, %r_vh; mul.wide.u32 %rd_o, %r_gi, 4; add.u64 %rd_p, %rd_Gc, %rd_o; ld.global.ca.f32 %f_gv, [%rd_p];")
        self.emit(f"{l_gp}: shl.b32 %r_to, %r_tid, 2; add.u32 %r_sp, %r_sbase, %r_to; st.shared.f32 [%r_sp+32768], %f_gv;")
        self.emit(f"{l_ng}: bar.sync 0;")

        def emit_xs0_stripe(is_w: bool):
            self.emit("    mov.u32 %r_tb, 0;")
            ltb = self.lbl("tb"); ltbd = self.lbl("tbd")
            self.emit(f"{ltb}: setp.ge.u32 %p_o, %r_tb, %r_tlen; @%p_o bra {ltbd};")
            self.emit("    shl.b32 %r_to, %r_tid, 2; add.u32 %r_xp, %r_sbase, %r_to;")
            for r in range(16):
                lz = self.lbl(f"xz_{r}")
                self.emit(f"    add.u32 %r_tr, %r_tb, {r}; mov.f32 %f_xv, 0f00000000; setp.ge.u32 %p_o, %r_tr, %r_tlen; @%p_o bra {lz};")
                if is_w:
                    self.emit("    add.u32 %r_mg, %r_m0, %r_tr; mul.wide.u32 %rd_o, %r_mg, 16384; add.u64 %rd_p, %rd_W, %rd_o; add.u64 %rd_p, %rd_p, %rd_wk; ld.global.ca.f32 %f_xv, [%rd_p];")
                else:
                    self.emit("    add.u32 %r_mg, %r_m0, %r_tr; mul.wide.u32 %rd_o, %r_mg, 4096; add.u64 %rd_p, %rd_Q, %rd_o; add.u64 %rd_p, %rd_p, %rd_qk; ld.global.ca.b16 %h_0, [%rd_p]; cvt.f32.f16 %f_xv, %h_0;")
                self.emit(f"{lz}: st.shared.f32 [%r_xp+{r*512}], %f_xv;")
            self.emit("    bar.sync 0;")
            for r in range(16):
                self.emit(f"    mov.f32 %f_p, 0f00000000;")
                for ki in range(32):
                    self.emit(f"    ld.shared.f32 %f_xv, [%r_xkb+{r*512 + ki*4}]; fma.rn.f32 %f_p, %f_xv, %f_s{ki}, %f_p;")
                self.emit(f"    st.shared.f32 [%r_wro+{8192 + r*128}], %f_p;")
            self.emit("    bar.sync 0;")
            for rr in range(4):
                lr = self.lbl(f"rr_{rr}")
                self.emit(f"    shl.b32 %r_r, %r_wid, 2; add.u32 %r_r, %r_r, {rr}; add.u32 %r_tr, %r_tb, %r_r;")
                self.emit("    shl.b32 %r_ro, %r_r, 7; add.u32 %r_rp, %r_sl4, %r_ro;")
                self.emit("    ld.shared.f32 %f_acc, [%r_rp+8192]; ld.shared.f32 %f_t, [%r_rp+10240]; add.rn.f32 %f_acc, %f_acc, %f_t;")
                self.emit("    ld.shared.f32 %f_t, [%r_rp+12288]; add.rn.f32 %f_acc, %f_acc, %f_t; ld.shared.f32 %f_t, [%r_rp+14336]; add.rn.f32 %f_acc, %f_acc, %f_t;")
                self.emit("    mov.f32 %f_res, 0f00000000;")
                self.emit(f"    setp.ge.u32 %p_o, %r_tr, %r_tlen; @%p_o bra {lr};")
                if is_w:
                    self.emit("    add.u32 %r_mg, %r_m0, %r_tr; mul.wide.u32 %rd_o, %r_mg, 16384; add.u64 %rd_p, %rd_U, %rd_o; add.u64 %rd_p, %rd_p, %rd_uv; ld.global.ca.f32 %f_uv, [%rd_p];")
                    self.emit("    sub.rn.f32 %f_res, %f_uv, %f_acc;")
                else:
                    self.emit("    shl.b32 %r_go, %r_tr, 2; add.u32 %r_gp, %r_sbase, %r_go; ld.shared.f32 %f_gt, [%r_gp+32768];")
                    self.emit("    mul.f32 %f_gt, %f_gt, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_gt, %f_gt; mul.f32 %f_res, %f_acc, %f_gt;")
                dst_off = 16384 if is_w else 24576
                self.emit(f"{lr}: shl.b32 %r_do, %r_tr, 7; add.u32 %r_dp, %r_sl4, %r_do; st.shared.f32 [%r_dp+{dst_off}], %f_res;")
            self.emit(f"    bar.sync 0; add.u32 %r_tb, %r_tb, 16; bra {ltb};")
            self.emit(f"{ltbd}:")

        # 1. E = U - W S0 -> sm_E (16384..24575)
        emit_xs0_stripe(True)
        # 2. O_inter = exp(g) Q S0 -> sm_O (24576..32767)
        emit_xs0_stripe(False)

        # 3. S = exp(g_last) S + (K * exp(g_last - g))^T E
        self.emit("    mul.f32 %f_dlast, %f_glast, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_dlast, %f_dlast;")
        for ki in range(32):
            self.emit(f"    mul.f32 %f_s{ki}, %f_s{ki}, %f_dlast;")
        self.emit("    mov.u32 %r_tb, 0;")
        lkb = self.lbl("ktb"); lkbd = self.lbl("ktbd")
        self.emit(f"{lkb}: setp.ge.u32 %p_o, %r_tb, %r_tlen; @%p_o bra {lkbd};")
        self.emit("    shl.b32 %r_to, %r_tid, 2; add.u32 %r_xp, %r_sbase, %r_to;")
        for r in range(16):
            lz = self.lbl(f"kz_{r}")
            self.emit(f"    add.u32 %r_tr, %r_tb, {r}; mov.f32 %f_xv, 0f00000000; setp.ge.u32 %p_o, %r_tr, %r_tlen; @%p_o bra {lz};")
            self.emit("    add.u32 %r_mg, %r_m0, %r_tr; mul.wide.u32 %rd_o, %r_mg, 4096; add.u64 %rd_p, %rd_K, %rd_o; add.u64 %rd_p, %rd_p, %rd_qk; ld.global.ca.b16 %h_0, [%rd_p]; cvt.f32.f16 %f_xv, %h_0;")
            self.emit("    shl.b32 %r_go, %r_tr, 2; add.u32 %r_gp, %r_sbase, %r_go; ld.shared.f32 %f_gt, [%r_gp+32768];")
            self.emit("    sub.f32 %f_dg, %f_glast, %f_gt; min.f32 %f_dg, %f_dg, 0f00000000; mul.f32 %f_dg, %f_dg, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_dg, %f_dg; mul.f32 %f_xv, %f_xv, %f_dg;")
            self.emit(f"{lz}: st.shared.f32 [%r_xp+{r*512}], %f_xv;")
        self.emit("    bar.sync 0;")
        for r in range(16):
            self.emit(f"    add.u32 %r_tr, %r_tb, {r}; shl.b32 %r_eo, %r_tr, 7; add.u32 %r_ep, %r_sl4, %r_eo; ld.shared.f32 %f_ev, [%r_ep+16384];")
            for ki in range(32):
                self.emit(f"    ld.shared.f32 %f_xv, [%r_xkb+{r*512 + ki*4}]; fma.rn.f32 %f_s{ki}, %f_xv, %f_ev, %f_s{ki};")
        self.emit(f"    bar.sync 0; add.u32 %r_tb, %r_tb, 16; bra {lkb};")
        self.emit(f"{lkbd}:")

        # 4. Out = O_inter + A @ E (stage A[64,64] = 16384 B into smem[0..16383])
        self.emit("    mad.lo.u32 %r_ai, %r_vh, %r_nch, %r_c; mul.wide.u32 %rd_ab, %r_ai, 16384; add.u64 %rd_ab, %rd_A, %rd_ab;")
        self.emit("    mul.wide.u32 %rd_t16, %r_tid, 16; add.u64 %rd_ab, %rd_ab, %rd_t16; shl.b32 %r_t16, %r_tid, 4; add.u32 %r_as, %r_sbase, %r_t16;")
        for it in range(8):
            self.emit(f"    ld.global.ca.v4.f32 {{%f_a0,%f_a1,%f_a2,%f_a3}}, [%rd_ab+{it*2048}]; st.shared.v4.f32 [%r_as+{it*2048}], {{%f_a0,%f_a1,%f_a2,%f_a3}};")
        self.emit("    bar.sync 0;")
        self.emit("    shl.b32 %r_r, %r_wid, 4; add.u32 %r_rend, %r_r, 16;")
        l_ol = self.lbl("ol"); l_od = self.lbl("od"); l_jl = self.lbl("jl"); l_jd = self.lbl("jd")
        self.emit(f"{l_ol}: setp.ge.u32 %p_d, %r_r, %r_rend; setp.ge.u32 %p_d2, %r_r, %r_tlen; or.pred %p_d, %p_d, %p_d2; @%p_d bra {l_od};")
        self.emit("    shl.b32 %r_oo, %r_r, 7; add.u32 %r_op, %r_sl4, %r_oo; ld.shared.f32 %f_acc, [%r_op+24576];")
        self.emit("    shl.b32 %r_arb, %r_r, 8; add.u32 %r_arb, %r_sbase, %r_arb; mov.u32 %r_j, 0;")
        self.emit(f"{l_jl}: setp.gt.u32 %p_jd, %r_j, %r_r; @%p_jd bra {l_jd};")
        self.emit("    shl.b32 %r_j4, %r_j, 2; add.u32 %r_p1, %r_arb, %r_j4; ld.shared.f32 %f_av, [%r_p1];")
        self.emit("    shl.b32 %r_eo, %r_j, 7; add.u32 %r_p2, %r_sl4, %r_eo; ld.shared.f32 %f_ev, [%r_p2+16384];")
        self.emit(f"    fma.rn.f32 %f_acc, %f_av, %f_ev, %f_acc; add.u32 %r_j, %r_j, 1; bra {l_jl};")
        self.emit(f"{l_jd}: add.u32 %r_mg, %r_m0, %r_r; mul.wide.u32 %rd_o, %r_mg, 16384; add.u64 %rd_p, %rd_Out, %rd_o; add.u64 %rd_p, %rd_p, %rd_uv;")
        self.emit(f"    st.global.f32 [%rd_p], %f_acc; add.u32 %r_r, %r_r, 1; bra {l_ol};")
        self.emit(f"{l_od}: bar.sync 0; add.u32 %r_c, %r_c, 1; bra {l_cl};")
        self.emit(f"{l_cd}:")

        # Write final S[vh, k, vc]
        l_sbf = self.lbl("sbf"); l_sdn = self.lbl("sdn")
        self.emit(f"    @%p_bf bra {l_sbf};")
        for ki in range(32):
            self.emit(f"    st.global.f32 [%rd_spo+{ki*512}], %f_s{ki};")
        self.emit(f"    bra {l_sdn};")
        self.emit(f"{l_sbf}:")
        for ki in range(32):
            self.emit(f"    cvt.rn.bf16.f32 %h_sb, %f_s{ki}; st.global.u16 [%rd_spo+{ki*256}], %h_sb;")
        self.emit(f"{l_sdn}: ret;")
        self.end_kernel()

    # =========================================================================
    # 14. pf_qsa_fa2: GQA-packed 8x8 (Br=64, Bc=32, D=256), 8 warps, 72 KB dsmem
    #     Grid = (2, ceil(M/8), 1), Block = (256, 1, 1), dynamic SMEM = 73728 B.
    #     Dense causal: 4_M x 2_D HMMA.16816.F32 + cp.async.cg + ldmatrix.x4.trans
    #     Sparse top-512: 8-warp GQA-8 FP32 + 2-stage cp.async.cg Bc=32 (exact + tail!)
    # =========================================================================
    def emit_pf_qsa_fa2(self):
        neg_big = f32_hex(-1e30)
        self.begin_kernel([
            ".visible .entry pf_qsa_fa2(",
            "    .param .u64 p_Q, .param .u64 p_Kcache, .param .u64 p_Vcache,",
            "    .param .u64 p_Gate, .param .u64 p_Out,",
            "    .param .u64 p_TopkBlocks, .param .u64 p_NumBlocks,",
            "    .param .u32 p_M, .param .u32 p_StartPos, .param .u32 p_MaxSeq, .param .u32 p_SparseEn",
            ")",
            ".reqntid 256, 1, 1",
            ".maxnreg 192",
            "{",
        ], smem_bytes=0)
        self.emit("    ld.param.u64 %rd_Q, [p_Q]; ld.param.u64 %rd_KC, [p_Kcache]; ld.param.u64 %rd_VC, [p_Vcache];")
        self.emit("    ld.param.u64 %rd_G, [p_Gate]; ld.param.u64 %rd_O, [p_Out];")
        self.emit("    ld.param.u64 %rd_TB, [p_TopkBlocks]; ld.param.u64 %rd_NB, [p_NumBlocks];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_sp0, [p_StartPos]; ld.param.u32 %r_mseq, [p_MaxSeq]; ld.param.u32 %r_spen, [p_SparseEn];")
        self.emit("    mov.u32 %r_kvh, %ctaid.x; mov.u32 %r_by, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shl.b32 %r_m0, %r_by, 3;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_m0, %r_M; @%p_oob bra {l_ex};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3; mov.u32 %r_sbase, dsmem;")

        # CTA-uniform sparse check: any valid query in [m0..m0+7] has NumBlocks > 0
        self.emit("    add.u32 %r_m1, %r_m0, 8; min.u32 %r_m1, %r_m1, %r_M; add.u32 %r_smax, %r_sp0, %r_m1; min.u32 %r_smax, %r_smax, %r_mseq;")
        self.emit("    setp.ne.u32 %p_sp, %r_spen, 0; setp.ne.and.u64 %p_sp, %rd_TB, 0, %p_sp; setp.ne.and.u64 %p_sp, %rd_NB, 0, %p_sp;")
        self.emit("    setp.ge.and.u32 %p_sp, %r_smax, 2052, %p_sp;")
        l_dense = self.lbl("dense"); l_sparse = self.lbl("sparse")
        self.emit(f"    @!%p_sp bra {l_dense};")
        self.emit("    mov.u32 %r_any, 0; mov.u32 %r_ri, %r_m0;")
        l_scl = self.lbl("scl"); l_scd = self.lbl("scd")
        self.emit(f"{l_scl}: setp.ge.u32 %p_d, %r_ri, %r_m1; @%p_d bra {l_scd};")
        self.emit("    mul.wide.u32 %rd_o, %r_ri, 2; add.u64 %rd_p, %rd_NB, %rd_o; ld.global.ca.u16 %r_nbv, [%rd_p];")
        self.emit(f"    or.b32 %r_any, %r_any, %r_nbv; add.u32 %r_ri, %r_ri, 1; bra {l_scl};")
        self.emit(f"{l_scd}: setp.ne.u32 %p_any, %r_any, 0; @%p_any bra {l_sparse};")

        # ==================== DENSE CAUSAL FA2 (Br=64, Bc=32, D=256) ====================
        self.emit(f"{l_dense}:")
        # dsmem: sm_Q [0..32767], sm_K [32768..49151], sm_V [49152..65535], sm_S [65536..73727]
        self.emit("    shr.u32 %r_wm, %r_wid, 1; and.b32 %r_wd, %r_wid, 1;")
        self.emit("    shr.u32 %r_cr, %r_tid, 5; and.b32 %r_cv, %r_tid, 31;")  # cr in 0..7, cv in 0..31
        self.emit("    and.b32 %r_cd, %r_cr, 7; xor.b32 %r_cs, %r_cv, %r_cd;")
        self.emit("    shl.b32 %r_co0, %r_cr, 9; shl.b32 %r_cs, %r_cs, 4; or.b32 %r_co0, %r_co0, %r_cs; add.u32 %r_cps, %r_sbase, %r_co0;")
        self.emit("    shl.b32 %r_vb, %r_cv, 4; cvt.u64.u32 %rd_vb, %r_vb; mul.wide.u32 %rd_kvho, %r_kvh, 512; add.u64 %rd_kvb, %rd_kvho, %rd_vb;")
        self.emit("    shl.b32 %r_qhb0, %r_kvh, 3; add.u32 %r_qhb0, %r_qhb0, %r_cr; mul.wide.u32 %rd_qho, %r_qhb0, 512; add.u64 %rd_qho, %rd_qho, %rd_vb;")

        # Load Q[m0..m0+7, kvh*8..+7, 0..255] -> sm_Q (0..32767)
        for it in range(8):
            self.emit(f"    add.u32 %r_mt, %r_m0, {it}; setp.lt.u32 %p_v, %r_mt, %r_M; selp.u32 %r_sz, 16, 0, %p_v;")
            self.emit("    mul.wide.u32 %rd_o, %r_mt, 8192; add.u64 %rd_t, %rd_Q, %rd_o; add.u64 %rd_t, %rd_t, %rd_qho; selp.u64 %rd_gq, %rd_t, %rd_Q, %p_v;")
            emit_cp_async_16(self, f"%r_cps+{it*4096}" if it else "%r_cps", "%rd_gq", "%r_sz")
        self.emit("    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;")

        # Precompute ldmatrix base offsets (P=32, 512 B/row)
        self.emit("    shl.b32 %r_qr, %r_wm, 4; and.b32 %r_t, %r_lane, 15; add.u32 %r_qr, %r_qr, %r_t;")
        self.emit("    shl.b32 %r_wv, %r_wd, 4; shr.u32 %r_l4, %r_lane, 4; and.b32 %r_ld, %r_lane, 7;")
        self.emit("    xor.b32 %r_qv, %r_l4, %r_ld; add.u32 %r_qv, %r_qv, %r_wv; shl.b32 %r_qa, %r_qr, 9; shl.b32 %r_qv, %r_qv, 4; or.b32 %r_ldmq, %r_qa, %r_qv;")
        self.emit("    and.b32 %r_kr, %r_lane, 7; shl.b32 %r_t, %r_l4, 3; add.u32 %r_kr, %r_kr, %r_t;")
        self.emit("    shr.u32 %r_l3, %r_lane, 3; and.b32 %r_l3, %r_l3, 1; xor.b32 %r_kv, %r_l3, %r_ld; add.u32 %r_kv, %r_kv, %r_wv;")
        self.emit("    shl.b32 %r_ka, %r_kr, 9; shl.b32 %r_kv, %r_kv, 4; or.b32 %r_ldmk, %r_ka, %r_kv;")
        self.emit("    and.b32 %r_vr, %r_lane, 15; xor.b32 %r_vv, %r_l4, %r_ld; add.u32 %r_vv, %r_vv, %r_wv;")
        self.emit("    shl.b32 %r_va, %r_vr, 9; shl.b32 %r_vv, %r_vv, 4; or.b32 %r_ldmv, %r_va, %r_vv;")

        for di in range(16):
            for j in range(4):
                self.emit(f"    mov.f32 %f_o_{di}_{j}, 0f00000000;")
        self.emit("    mov.f32 %f_m0, 0fFF800000; mov.f32 %f_m1, 0fFF800000; mov.f32 %f_l0, 0f00000000; mov.f32 %f_l1, 0f00000000;")
        self.emit("    shl.b32 %r_qt0, %r_wm, 1; add.u32 %r_qt0, %r_m0, %r_qt0; add.u32 %r_qt1, %r_qt0, 1;")
        self.emit("    setp.lt.u32 %p_q0ok, %r_qt0, %r_M; setp.lt.u32 %p_q1ok, %r_qt1, %r_M;")
        self.emit("    add.u32 %r_lim0, %r_sp0, %r_qt0; add.u32 %r_lim1, %r_sp0, %r_qt1;")
        self.emit("    setp.eq.u32 %p_wd0, %r_wd, 0; shl.b32 %r_t2, %r_tid4, 1;")
        self.emit("    shl.b32 %r_sr0, %r_wm, 4; add.u32 %r_sr0, %r_sr0, %r_gid; shl.b32 %r_sr0, %r_sr0, 7; mad.lo.u32 %r_sr0, %r_tid4, 8, %r_sr0; add.u32 %r_sr0, %r_sbase, %r_sr0;")

        def emit_load_kv_tile(rd_cache: str, r_sbase_tok: str, sm_off: int):
            for it in range(4):
                self.emit(f"    add.u32 %r_sk, {r_sbase_tok}, %r_cr; add.u32 %r_sk, %r_sk, {it*8}; setp.lt.u32 %p_v, %r_sk, %r_smax; selp.u32 %r_sz, 16, 0, %p_v;")
                self.emit(f"    mul.wide.u32 %rd_o, %r_sk, 1024; add.u64 %rd_t, {rd_cache}, %rd_o; add.u64 %rd_t, %rd_t, %rd_kvb; selp.u64 %rd_g, %rd_t, {rd_cache}, %p_v;")
                emit_cp_async_16(self, f"%r_cps+{sm_off + it*4096}", "%rd_g", "%r_sz")
            self.emit("    cp.async.commit_group;")

        l_dd = self.lbl("ddone")
        self.emit(f"    setp.eq.u32 %p_sz, %r_smax, 0; @%p_sz bra {l_dd};")
        self.emit("    mov.u32 %r_s0, 0;")
        emit_load_kv_tile("%rd_KC", "%r_s0", 32768)

        l_dl = self.lbl("dloop"); l_npfk = self.lbl("npfk")
        self.emit(f"{l_dl}: cp.async.wait_group 0; bar.sync 0;")
        emit_load_kv_tile("%rd_VC", "%r_s0", 49152)

        for ni in range(4):
            for j in range(4):
                self.emit(f"    mov.f32 %f_s_{ni}_{j}, 0f00000000;")
        for ks in range(8):
            self.emit(f"    xor.b32 %r_qa, %r_ldmq, {ks*32}; add.u32 %r_qa, %r_sbase, %r_qa;")
            emit_ldmatrix(self, ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_qa")
            self.emit(f"    xor.b32 %r_ka, %r_ldmk, {ks*32}; add.u32 %r_ka, %r_sbase, %r_ka;")
            for np_i in (0, 1):
                emit_ldmatrix(self, ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], f"%r_ka+{32768 + np_i*8192}")
                n0, n1 = 2 * np_i, 2 * np_i + 1
                emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_s_{n0}_{j}" for j in range(4)], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b0", "%r_b1"], [f"%f_s_{n0}_{j}" for j in range(4)])
                emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_s_{n1}_{j}" for j in range(4)], ["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b2", "%r_b3"], [f"%f_s_{n1}_{j}" for j in range(4)])

        # 2-way D reduction in sm_S (65536..73727)
        l_w0s = self.lbl("w0s"); l_w1s = self.lbl("w1s"); l_w0r = self.lbl("w0r")
        self.emit(f"    @!%p_wd0 bra {l_w0s};")
        for ni in range(4):
            self.emit(f"    st.shared.v2.f32 [%r_sr0+{65536 + ni*32}], {{%f_s_{ni}_0, %f_s_{ni}_1}};")
            self.emit(f"    st.shared.v2.f32 [%r_sr0+{66560 + ni*32}], {{%f_s_{ni}_2, %f_s_{ni}_3}};")
        self.emit(f"{l_w0s}: bar.sync 0; @%p_wd0 bra {l_w1s};")
        for ni in range(4):
            self.emit(f"    ld.shared.v2.f32 {{%f_t0, %f_t1}}, [%r_sr0+{65536 + ni*32}]; add.f32 %f_s_{ni}_0, %f_s_{ni}_0, %f_t0; add.f32 %f_s_{ni}_1, %f_s_{ni}_1, %f_t1;")
            self.emit(f"    st.shared.v2.f32 [%r_sr0+{65536 + ni*32}], {{%f_s_{ni}_0, %f_s_{ni}_1}};")
            self.emit(f"    ld.shared.v2.f32 {{%f_t0, %f_t1}}, [%r_sr0+{66560 + ni*32}]; add.f32 %f_s_{ni}_2, %f_s_{ni}_2, %f_t0; add.f32 %f_s_{ni}_3, %f_s_{ni}_3, %f_t1;")
            self.emit(f"    st.shared.v2.f32 [%r_sr0+{66560 + ni*32}], {{%f_s_{ni}_2, %f_s_{ni}_3}};")
        self.emit(f"{l_w1s}: bar.sync 0; @!%p_wd0 bra {l_w0r};")
        for ni in range(4):
            self.emit(f"    ld.shared.v2.f32 {{%f_s_{ni}_0, %f_s_{ni}_1}}, [%r_sr0+{65536 + ni*32}];")
            self.emit(f"    ld.shared.v2.f32 {{%f_s_{ni}_2, %f_s_{ni}_3}}, [%r_sr0+{66560 + ni*32}];")
        self.emit(f"{l_w0r}:")

        # Scale by (1/16)*log2(e) and causal mask
        self.emit("    mov.f32 %f_nm0, %f_m0; mov.f32 %f_nm1, %f_m1;")
        for ni in range(4):
            for ci in (0, 1):
                self.emit(f"    add.u32 %r_sc, %r_s0, %r_t2; add.u32 %r_sc, %r_sc, {ni*8 + ci}; setp.lt.u32 %p_sv, %r_sc, %r_smax;")
                self.emit("    and.pred %p_v0, %p_sv, %p_q0ok; setp.le.and.u32 %p_v0, %r_sc, %r_lim0, %p_v0;")
                self.emit("    and.pred %p_v1, %p_sv, %p_q1ok; setp.le.and.u32 %p_v1, %r_sc, %r_lim1, %p_v1;")
                self.emit(f"    mul.f32 %f_s_{ni}_{ci}, %f_s_{ni}_{ci}, 0f3DB8AA3B; selp.f32 %f_s_{ni}_{ci}, %f_s_{ni}_{ci}, 0fFF800000, %p_v0;")
                self.emit(f"    mul.f32 %f_s_{ni}_{2+ci}, %f_s_{ni}_{2+ci}, 0f3DB8AA3B; selp.f32 %f_s_{ni}_{2+ci}, %f_s_{ni}_{2+ci}, 0fFF800000, %p_v1;")
                self.emit(f"    max.f32 %f_nm0, %f_nm0, %f_s_{ni}_{ci}; max.f32 %f_nm1, %f_nm1, %f_s_{ni}_{2+ci};")
        for off in (2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_nm0, {off}, 31, 0xffffffff; max.f32 %f_nm0, %f_nm0, %f_sh;")
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_nm1, {off}, 31, 0xffffffff; max.f32 %f_nm1, %f_nm1, %f_sh;")

        # Safe NaN-free online softmax anchor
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

        # Wait V_j, prefetch K_{j+1}, run O += P @ V_j using ldmatrix.x4.trans
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self.emit("    add.u32 %r_sn, %r_s0, 32; setp.lt.u32 %p_mk, %r_sn, %r_smax;")
        self.emit(f"    @!%p_mk bra {l_npfk};")
        emit_load_kv_tile("%rd_KC", "%r_sn", 32768)
        self.emit(f"{l_npfk}:")
        for kb in (0, 1):
            n0, n1 = 2 * kb, 2 * kb + 1
            self.emit(f"    cvt.rn.f16.f32 %h_0, %f_s_{n0}_0; cvt.rn.f16.f32 %h_1, %f_s_{n0}_1; mov.b32 %r_p0, {{%h_0, %h_1}};")
            self.emit(f"    cvt.rn.f16.f32 %h_0, %f_s_{n0}_2; cvt.rn.f16.f32 %h_1, %f_s_{n0}_3; mov.b32 %r_p1, {{%h_0, %h_1}};")
            self.emit(f"    cvt.rn.f16.f32 %h_0, %f_s_{n1}_0; cvt.rn.f16.f32 %h_1, %f_s_{n1}_1; mov.b32 %r_p2, {{%h_0, %h_1}};")
            self.emit(f"    cvt.rn.f16.f32 %h_0, %f_s_{n1}_2; cvt.rn.f16.f32 %h_1, %f_s_{n1}_3; mov.b32 %r_p3, {{%h_0, %h_1}};")
            for dp in range(8):
                self.emit(f"    xor.b32 %r_va, %r_ldmv, {dp*32}; add.u32 %r_va, %r_sbase, %r_va;")
                emit_ldmatrix(self, ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], f"%r_va+{49152 + kb*8192}", trans=True)
                d0, d1 = 2 * dp, 2 * dp + 1
                emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_o_{d0}_{j}" for j in range(4)], ["%r_p0", "%r_p1", "%r_p2", "%r_p3"], ["%r_b0", "%r_b1"], [f"%f_o_{d0}_{j}" for j in range(4)])
                emit_mma(self, "m16n8k16.row.col.f32.f16.f16.f32", [f"%f_o_{d1}_{j}" for j in range(4)], ["%r_p0", "%r_p1", "%r_p2", "%r_p3"], ["%r_b2", "%r_b3"], [f"%f_o_{d1}_{j}" for j in range(4)])
        self.emit(f"    mov.u32 %r_s0, %r_sn; @%p_mk bra {l_dl};")

        # Dense epilogue: (O / l) * sigmoid(Gate) -> Out_f16
        self.emit(f"{l_dd}:")
        self.emit("    setp.gt.f32 %p_hl, %f_l0, 0f00000000; rcp.approx.ftz.f32 %f_il0, %f_l0; selp.f32 %f_il0, %f_il0, 0f00000000, %p_hl;")
        self.emit("    setp.gt.f32 %p_hl, %f_l1, 0f00000000; rcp.approx.ftz.f32 %f_il1, %f_l1; selp.f32 %f_il1, %f_il1, 0f00000000, %p_hl;")
        self.emit("    shl.b32 %r_qh, %r_kvh, 3; add.u32 %r_qh, %r_qh, %r_gid; shl.b32 %r_col, %r_wd, 7; add.u32 %r_col, %r_col, %r_t2;")
        for ri, p_ok, r_qt in ((0, "%p_q0ok", "%r_qt0"), (1, "%p_q1ok", "%r_qt1")):
            l_sk = self.lbl(f"dok{ri}")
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
        self.emit(f"    bra {l_ex};")

        # ==================== SPARSE TOP-512 GQA-8 (2-stage cp.async Bc=32) ====================
        self.emit(f"{l_sparse}:")
        # dsmem: K0(0..16383), V0(16384..32767), K1(32768..49151), V1(49152..65535), blk[512] u16 (65536..66559)
        self.emit("    shr.u32 %r_cr, %r_tid, 5; and.b32 %r_cv, %r_tid, 31;")
        self.emit("    shl.b32 %r_co0, %r_cr, 9; shl.b32 %r_vb, %r_cv, 4; add.u32 %r_co0, %r_co0, %r_vb;")
        self.emit("    cvt.u64.u32 %rd_vb, %r_vb; mul.wide.u32 %rd_kvho, %r_kvh, 512; add.u64 %rd_kvb, %rd_kvho, %rd_vb;")
        self.emit("    shl.b32 %r_qh, %r_kvh, 3; add.u32 %r_qh, %r_qh, %r_wid;")
        self.emit("    shl.b32 %r_l16, %r_lane, 4; add.u32 %r_sl16, %r_sbase, %r_l16;")
        self.emit("    mov.u32 %r_qt, 0;")
        l_qtl = self.lbl("qtl"); l_qtn = self.lbl("qtn")
        self.emit(f"{l_qtl}: add.u32 %r_mt, %r_m0, %r_qt; setp.ge.u32 %p_o, %r_mt, %r_m1; @%p_o bra {l_ex};")
        self.emit("    add.u32 %r_tlen, %r_sp0, %r_mt; add.u32 %r_tlen, %r_tlen, 1; min.u32 %r_tlen, %r_tlen, %r_mseq;")
        self.emit("    mul.wide.u32 %rd_o, %r_mt, 2; add.u64 %rd_p, %rd_NB, %rd_o; ld.global.ca.u16 %r_nb, [%rd_p]; min.u32 %r_nb, %r_nb, 512;")
        self.emit("    setp.eq.u32 %p_dn, %r_nb, 0; shl.b32 %r_nexp, %r_nb, 2; and.b32 %r_tst, %r_tlen, 0xFFFFFFFC; sub.u32 %r_tcnt, %r_tlen, %r_tst;")
        self.emit("    add.u32 %r_nkv, %r_nexp, %r_tcnt; selp.u32 %r_nkv, %r_tlen, %r_nkv, %p_dn;")

        l_nlb = self.lbl("nlb")
        self.emit(f"    @%p_dn bra {l_nlb};")
        self.emit("    mul.wide.u32 %rd_o, %r_mt, 1024; add.u64 %rd_p, %rd_TB, %rd_o; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_p, %rd_p, %rd_t4;")
        self.emit("    ld.global.ca.u32 %r_bpair, [%rd_p]; shl.b32 %r_t4, %r_tid, 2; add.u32 %r_bp, %r_sbase, %r_t4; st.shared.u32 [%r_bp+65536], %r_bpair;")
        self.emit(f"{l_nlb}: bar.sync 0;")

        # Load Q[mt, qh, lane*8..+7] f16 -> f32 * (1/16 * log2e)
        self.emit("    mad.lo.u32 %r_qhb, %r_mt, 16, %r_qh; mul.wide.u32 %rd_o, %r_qhb, 512; add.u64 %rd_qp, %rd_Q, %rd_o; mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_qp, %rd_qp, %rd_o;")
        self.emit("    ld.global.ca.v4.u32 {%r_x0,%r_x1,%r_x2,%r_x3}, [%rd_qp];")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_0,%h_1}}, %r_x{k}; cvt.f32.f16 %f_sq{2*k}, %h_0; cvt.f32.f16 %f_sq{2*k+1}, %h_1;")
            self.emit(f"    mul.f32 %f_sq{2*k}, %f_sq{2*k}, 0f3DB8AA3B; mul.f32 %f_sq{2*k+1}, %f_sq{2*k+1}, 0f3DB8AA3B;")
            self.emit(f"    mov.f32 %f_so{2*k}, 0f00000000; mov.f32 %f_so{2*k+1}, 0f00000000;")
        self.emit("    mov.f32 %f_sm, 0fFF800000; mov.f32 %f_sl, 0f00000000;")

        def emit_sp_load_stage(r_tstart: str, r_st_off: str):
            for it in range(4):
                l_ib = self.lbl(f"spib{it}"); l_it = self.lbl(f"spit{it}"); l_id = self.lbl(f"spid{it}")
                self.emit(f"    add.u32 %r_ix, {r_tstart}, %r_cr; add.u32 %r_ix, %r_ix, {it*8}; mov.u32 %r_tok, %r_ix;")
                self.emit(f"    @%p_dn bra {l_id}; setp.lt.u32 %p_ie, %r_ix, %r_nexp; @!%p_ie bra {l_it};")
                self.emit("    shr.u32 %r_bi, %r_ix, 2; and.b32 %r_bs, %r_ix, 3; shl.b32 %r_bo, %r_bi, 1; add.u32 %r_bp, %r_sbase, %r_bo;")
                self.emit(f"    ld.shared.u16 %r_bid, [%r_bp+65536]; shl.b32 %r_tok, %r_bid, 2; add.u32 %r_tok, %r_tok, %r_bs; bra {l_id};")
                self.emit(f"{l_it}: sub.u32 %r_to2, %r_ix, %r_nexp; add.u32 %r_tok, %r_tst, %r_to2;")
                self.emit(f"{l_id}: setp.lt.u32 %p_v, %r_ix, %r_nkv; setp.lt.and.u32 %p_v, %r_tok, %r_mseq, %p_v; selp.u32 %r_sz, 16, 0, %p_v;")
                self.emit("    mul.wide.u32 %rd_o, %r_tok, 1024; add.u64 %rd_o, %rd_o, %rd_kvb;")
                self.emit("    add.u64 %rd_tk, %rd_KC, %rd_o; selp.u64 %rd_tk, %rd_tk, %rd_KC, %p_v;")
                self.emit("    add.u64 %rd_tv, %rd_VC, %rd_o; selp.u64 %rd_tv, %rd_tv, %rd_VC, %p_v;")
                self.emit(f"    add.u32 %r_dp, {r_st_off}, %r_co0; add.u32 %r_dp, %r_sbase, %r_dp;")
                emit_cp_async_16(self, f"%r_dp+{it*4096}" if it else "%r_dp", "%rd_tk", "%r_sz")
                emit_cp_async_16(self, f"%r_dp+{16384 + it*4096}", "%rd_tv", "%r_sz")
            self.emit("    cp.async.commit_group;")

        l_spdn = self.lbl("spdn")
        self.emit(f"    setp.eq.u32 %p_z, %r_nkv, 0; @%p_z bra {l_spdn};")
        self.emit("    mov.u32 %r_ts, 0; mov.u32 %r_srd, 0;")
        emit_sp_load_stage("%r_ts", "%r_srd")
        l_spl = self.lbl("spl"); l_spnp = self.lbl("spnp"); l_spr = self.lbl("spr"); l_sprd = self.lbl("sprd")
        self.emit(f"{l_spl}: cp.async.wait_group 0; bar.sync 0;")
        self.emit("    add.u32 %r_tsn, %r_ts, 32; setp.lt.u32 %p_mk, %r_tsn, %r_nkv;")
        self.emit(f"    @!%p_mk bra {l_spnp}; xor.b32 %r_swr, %r_srd, 32768;")
        emit_sp_load_stage("%r_tsn", "%r_swr")
        self.emit(f"{l_spnp}: sub.u32 %r_rc, %r_nkv, %r_ts; min.u32 %r_rc, %r_rc, 32; mov.u32 %r_r, 0; add.u32 %r_kp, %r_sl16, %r_srd;")
        self.emit(f"{l_spr}: setp.ge.u32 %p_d, %r_r, %r_rc; @%p_d bra {l_sprd};")
        self.emit("    ld.shared.v4.u32 {%r_x0,%r_x1,%r_x2,%r_x3}, [%r_kp]; ld.shared.v4.u32 {%r_v0,%r_v1,%r_v2,%r_v3}, [%r_kp+16384];")
        self.emit("    mov.f32 %f_dot, 0f00000000;")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_0,%h_1}}, %r_x{k}; cvt.f32.f16 %f_a, %h_0; cvt.f32.f16 %f_b, %h_1;")
            self.emit(f"    fma.rn.f32 %f_dot, %f_sq{2*k}, %f_a, %f_dot; fma.rn.f32 %f_dot, %f_sq{2*k+1}, %f_b, %f_dot;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_dot, {off}, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;")
        self.emit("    max.f32 %f_mn, %f_sm, %f_dot; setp.gt.f32 %p_hl, %f_sl, 0f00000000;")
        self.emit(f"    setp.gt.f32 %p_fin, %f_mn, {neg_big}; selp.f32 %f_anc, %f_mn, 0f00000000, %p_fin;")
        self.emit("    sub.f32 %f_dm, %f_sm, %f_anc; ex2.approx.ftz.f32 %f_al, %f_dm; selp.f32 %f_al, %f_al, 0f00000000, %p_hl;")
        self.emit(f"    setp.gt.f32 %p_dv, %f_dot, {neg_big}; sub.f32 %f_dp, %f_dot, %f_anc; ex2.approx.ftz.f32 %f_p, %f_dp; selp.f32 %f_p, %f_p, 0f00000000, %p_dv;")
        self.emit("    fma.rn.f32 %f_sl, %f_sl, %f_al, %f_p; mov.f32 %f_sm, %f_mn;")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_0,%h_1}}, %r_v{k}; cvt.f32.f16 %f_a, %h_0; cvt.f32.f16 %f_b, %h_1;")
            self.emit(f"    mul.f32 %f_so{2*k}, %f_so{2*k}, %f_al; fma.rn.f32 %f_so{2*k}, %f_p, %f_a, %f_so{2*k};")
            self.emit(f"    mul.f32 %f_so{2*k+1}, %f_so{2*k+1}, %f_al; fma.rn.f32 %f_so{2*k+1}, %f_p, %f_b, %f_so{2*k+1};")
        self.emit(f"    add.u32 %r_kp, %r_kp, 512; add.u32 %r_r, %r_r, 1; bra {l_spr};")
        self.emit(f"{l_sprd}: xor.b32 %r_srd, %r_srd, 32768; mov.u32 %r_ts, %r_tsn; @%p_mk bra {l_spl};")

        self.emit(f"{l_spdn}:")
        self.emit("    setp.gt.f32 %p_hl, %f_sl, 0f00000000; rcp.approx.ftz.f32 %f_il, %f_sl; selp.f32 %f_il, %f_il, 0f00000000, %p_hl;")
        self.emit("    mul.wide.u32 %rd_o, %r_qhb, 1024; add.u64 %rd_gp, %rd_G, %rd_o; mul.wide.u32 %rd_o, %r_lane, 32; add.u64 %rd_gp, %rd_gp, %rd_o;")
        self.emit("    ld.global.ca.v4.f32 {%f_g0,%f_g1,%f_g2,%f_g3}, [%rd_gp]; ld.global.ca.v4.f32 {%f_g4,%f_g5,%f_g6,%f_g7}, [%rd_gp+16];")
        for k in range(4):
            for j, hd in ((0, "%h_0"), (1, "%h_1")):
                idx = 2 * k + j
                self.emit_fast_sigmoid("%f_sg", f"%f_g{idx}")
                self.emit(f"    mul.f32 %f_t, %f_so{idx}, %f_il; mul.f32 %f_t, %f_t, %f_sg; cvt.rn.f16.f32 {hd}, %f_t;")
            self.emit(f"    mov.b32 %r_x{k}, {{%h_0, %h_1}};")
        self.emit("    mul.wide.u32 %rd_o, %r_qhb, 512; add.u64 %rd_op, %rd_O, %rd_o; mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_op, %rd_op, %rd_o;")
        self.emit("    st.global.v4.u32 [%rd_op], {%r_x0,%r_x1,%r_x2,%r_x3};")
        self.emit(f"{l_qtn}: bar.sync 0; add.u32 %r_qt, %r_qt, 1; setp.lt.u32 %p_ql, %r_qt, 8; @%p_ql bra {l_qtl};")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 15. qsa_idx_prepare_compress: exact match to qsa_prepare.py
    #     Grid = (5, M, 1), Block = (128, 1, 1).
    #     ctaid.x in 0..3: Q head h at start_pos+m -> Gemma RMSNorm + NeoX RoPE (64 dims)
    #     ctaid.x == 4: completed 4-tok K groups (BF16-rounded FP32 mean, norm, RoPE at 4b)
    #                   + ctaid.y == 0 commits partial suffix (pos & 3 in 0..2) if commit_partial
    # =========================================================================
    def emit_qsa_idx_prepare_compress(self):
        self.begin_kernel([
            ".visible .entry qsa_idx_prepare_compress(",
            "    .param .u64 p_IdxRaw, .param .u64 p_IdxQn, .param .u64 p_IdxKn,",
            "    .param .u64 p_Cos, .param .u64 p_Sin, .param .u64 p_IdxQOut,",
            "    .param .u64 p_IdxKRawPartial, .param .u64 p_IdxKCompCache,",
            "    .param .u32 p_M, .param .u32 p_StartPos, .param .u32 p_MaxSeq, .param .u32 p_CommitPartial",
            ")",
            ".reqntid 128, 1, 1",
            "{",
        ], smem_bytes=288)
        self.emit("    ld.param.u64 %rd_Raw, [p_IdxRaw]; ld.param.u64 %rd_QN, [p_IdxQn]; ld.param.u64 %rd_KN, [p_IdxKn];")
        self.emit("    ld.param.u64 %rd_Cos, [p_Cos]; ld.param.u64 %rd_Sin, [p_Sin]; ld.param.u64 %rd_QO, [p_IdxQOut];")
        self.emit("    ld.param.u64 %rd_KP, [p_IdxKRawPartial]; ld.param.u64 %rd_KC, [p_IdxKCompCache];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_sp0, [p_StartPos]; ld.param.u32 %r_mseq, [p_MaxSeq]; ld.param.u32 %r_cp, [p_CommitPartial];")
        self.emit("    mov.u32 %r_cx, %ctaid.x; mov.u32 %r_nx, %nctaid.x; mov.u32 %r_cy, %ctaid.y; mov.u32 %r_ny, %nctaid.y; mov.u32 %r_d, %tid.x;")
        # Support both Grid=(5, M, 1) and Grid=(M, 1, 1) (disjoint for all M >= 1, incl. M=1 and M=5)
        self.emit("    setp.eq.u32 %p_2d, %r_nx, 5; setp.ge.and.u32 %p_2d, %r_ny, %r_M, %p_2d;")
        self.emit("    selp.u32 %r_kind, %r_cx, 0, %p_2d; add.u32 %r_k1, %r_cx, 1; selp.u32 %r_kend, %r_k1, 5, %p_2d;")
        self.emit("    selp.u32 %r_m, %r_cy, %r_cx, %p_2d;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_m, %r_M; @%p_oob bra {l_ex};")
        self.emit("    shr.u32 %r_wid, %r_d, 5; and.b32 %r_lane, %r_d, 31; mov.u32 %r_sbase, smem;")

        def emit_norm_rope_128(rd_w: str, r_pos: str):
            self.emit("    mul.f32 %f_sq, %f_x, %f_x;")
            self.emit_cta_sum_128("%f_sq", 0)
            self.emit("    mul.f32 %f_sq, %f_sq, 0f3C000000; add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq;")
            self.emit(f"    mul.wide.u32 %rd_o, %r_d, 2; add.u64 %rd_p, {rd_w}, %rd_o; ld.global.ca.u16 %r_wb, [%rd_p];")
            self.emit("    shl.b32 %r_wb, %r_wb, 16; mov.b32 %f_w, %r_wb; add.f32 %f_w, %f_w, 0f3F800000;")
            self.emit("    mul.f32 %f_x, %f_x, %f_rn; mul.f32 %f_x, %f_x, %f_w;")
            ln1 = self.lbl("nr1"); ln2 = self.lbl("nr2")
            self.emit(f"    setp.lt.u32 %p_r64, %r_d, 64; @!%p_r64 bra {ln1};")
            self.emit("    shl.b32 %r_do, %r_d, 2; add.u32 %r_dp, %r_sbase, %r_do; st.shared.f32 [%r_dp+32], %f_x;")
            self.emit(f"{ln1}: bar.sync 0; @!%p_r64 bra {ln2};")
            self.emit(f"    and.b32 %r_ri, %r_d, 31; mad.lo.u32 %r_ci, {r_pos}, 32, %r_ri; mul.wide.u32 %rd_co, %r_ci, 4;")
            self.emit("    add.u64 %rd_cp, %rd_Cos, %rd_co; ld.global.ca.f32 %f_c, [%rd_cp];")
            self.emit("    add.u64 %rd_sp, %rd_Sin, %rd_co; ld.global.ca.f32 %f_s, [%rd_sp];")
            self.emit("    xor.b32 %r_pt, %r_d, 32; shl.b32 %r_po, %r_pt, 2; add.u32 %r_pp, %r_sbase, %r_po; ld.shared.f32 %f_xp, [%r_pp+32];")
            self.emit("    setp.lt.u32 %p_lo, %r_d, 32; neg.f32 %f_xpn, %f_xp; selp.f32 %f_xp, %f_xpn, %f_xp, %p_lo;")
            self.emit("    mul.f32 %f_x, %f_x, %f_c; fma.rn.f32 %f_x, %f_xp, %f_s, %f_x;")
            self.emit(f"{ln2}: bar.sync 0;")

        l_klp = self.lbl("kndlp"); l_knxt = self.lbl("kndnxt"); l_kpath = self.lbl("kpath")
        self.emit(f"{l_klp}: setp.ge.u32 %p_kd, %r_kind, %r_kend; @%p_kd bra {l_ex};")
        self.emit(f"    setp.eq.u32 %p_k, %r_kind, 4; @%p_k bra {l_kpath};")
        self.emit(f"    add.u32 %r_pos, %r_sp0, %r_m; setp.ge.u32 %p_o, %r_pos, %r_mseq; @%p_o bra {l_knxt};")
        self.emit("    mul.wide.u32 %rd_o, %r_m, 2560; mul.wide.u32 %rd_ho, %r_kind, 512; mul.wide.u32 %rd_do, %r_d, 4;")
        self.emit("    add.u64 %rd_p, %rd_Raw, %rd_o; add.u64 %rd_p, %rd_p, %rd_ho; add.u64 %rd_p, %rd_p, %rd_do; ld.global.ca.f32 %f_x, [%rd_p];")
        emit_norm_rope_128("%rd_QN", "%r_pos")
        self.emit("    cvt.rn.f16.f32 %h_o, %f_x; mul.wide.u32 %rd_o, %r_m, 1024; mul.wide.u32 %rd_ho, %r_kind, 256; mul.wide.u32 %rd_do, %r_d, 2;")
        self.emit("    add.u64 %rd_p, %rd_QO, %rd_o; add.u64 %rd_p, %rd_p, %rd_ho; add.u64 %rd_p, %rd_p, %rd_do; st.global.u16 [%rd_p], %h_o;")
        self.emit(f"{l_knxt}: add.u32 %r_kind, %r_kind, 1; bra {l_klp};")

        # K compress path + partial suffix commit
        self.emit(f"{l_kpath}:")
        self.emit("    add.u32 %r_endp, %r_sp0, %r_M; shr.u32 %r_bf, %r_sp0, 2; shr.u32 %r_be, %r_endp, 2; sub.u32 %r_nc, %r_be, %r_bf;")
        self.emit("    mul.wide.u32 %rd_d4, %r_d, 4;")
        l_ncomp = self.lbl("ncomp")
        self.emit(f"    setp.ge.u32 %p_o, %r_m, %r_nc; @%p_o bra {l_ncomp};")
        self.emit("    add.u32 %r_b, %r_bf, %r_m; shl.b32 %r_p0, %r_b, 2;")
        self.emit(f"    add.u32 %r_p3, %r_p0, 3; setp.ge.u32 %p_o, %r_p3, %r_mseq; @%p_o bra {l_ncomp};")
        self.emit("    mov.f32 %f_sum, 0f00000000;")
        for j in range(4):
            l_pr = self.lbl(f"kpr_{j}"); l_dn = self.lbl(f"kdn_{j}")
            self.emit(f"    add.u32 %r_pos, %r_p0, {j}; setp.lt.u32 %p_h, %r_pos, %r_sp0; @%p_h bra {l_pr};")
            self.emit("    sub.u32 %r_rm, %r_pos, %r_sp0; mul.wide.u32 %rd_o, %r_rm, 2560; add.u64 %rd_p, %rd_Raw, %rd_o; add.u64 %rd_p, %rd_p, %rd_d4;")
            self.emit(f"    ld.global.ca.f32 %f_kv, [%rd_p+2048]; bra {l_dn};")
            self.emit(f"{l_pr}: add.u64 %rd_p, %rd_KP, %rd_d4; ld.global.ca.f32 %f_kv, [%rd_p+{j*512}];")
            self.emit(f"{l_dn}: add.rn.f32 %f_sum, %f_sum, %f_kv;")
        # Match qsa_prepare.py:400 BF16-rounded FP32 mean before RMSNorm
        self.emit("    mul.f32 %f_x, %f_sum, 0f3E800000; cvt.rn.bf16.f32 %h_bf, %f_x; mov.b32 %r_bfu, {%h_bf, %h_bf}; and.b32 %r_bfu, %r_bfu, 0xFFFF0000; mov.b32 %f_x, %r_bfu;")
        emit_norm_rope_128("%rd_KN", "%r_p0")
        self.emit("    cvt.rn.f16.f32 %h_o, %f_x; mul.wide.u32 %rd_o, %r_b, 256; mul.wide.u32 %rd_d2, %r_d, 2;")
        self.emit("    add.u64 %rd_p, %rd_KC, %rd_o; add.u64 %rd_p, %rd_p, %rd_d2; st.global.u16 [%rd_p], %h_o;")
        self.emit(f"{l_ncomp}:")

        # Only m == 0 commits partial suffix [4*b_end .. start_pos+M-1] after its own reads finished
        self.emit("    setp.eq.u32 %p_m0, %r_m, 0; setp.ne.and.u32 %p_cm, %r_cp, 0, %p_m0; setp.ne.and.u64 %p_cm, %rd_KP, 0, %p_cm;")
        self.emit(f"    @!%p_cm bra {l_ex}; bar.sync 0; shl.b32 %r_pe0, %r_be, 2;")
        for j in range(3):
            l_sk = self.lbl(f"cpsk_{j}")
            self.emit(f"    add.u32 %r_pos, %r_pe0, {j}; setp.lt.u32 %p_ok, %r_pos, %r_endp; setp.ge.and.u32 %p_ok, %r_pos, %r_sp0, %p_ok; @!%p_ok bra {l_sk};")
            self.emit("    sub.u32 %r_rm, %r_pos, %r_sp0; mul.wide.u32 %rd_o, %r_rm, 2560; add.u64 %rd_p, %rd_Raw, %rd_o; add.u64 %rd_p, %rd_p, %rd_d4;")
            self.emit(f"    ld.global.ca.f32 %f_kv, [%rd_p+2048]; add.u64 %rd_dp, %rd_KP, %rd_d4; st.global.f32 [%rd_dp+{j*512}], %f_kv;")
            self.emit(f"{l_sk}:")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 16. qsa_idx_topk512: sum_{h=0..3} relu(dot(Q[m,h], K_comp[b])) in FP32,
    #     streaming bounded-SMEM bitonic top-512 (lowest block ID wins ties),
    #     emitted sorted in ascending block-ID order.
    #     Grid = (M, 1, 1), Block = (256, 1, 1), static SMEM = 8192 B.
    # =========================================================================
    def emit_qsa_idx_topk512(self):
        self.begin_kernel([
            ".visible .entry qsa_idx_topk512(",
            "    .param .u64 p_IdxQ, .param .u64 p_IdxKComp,",
            "    .param .u64 p_TopkBlocks, .param .u64 p_NumBlocks,",
            "    .param .u32 p_M, .param .u32 p_StartPos",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=8192)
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
        # Load Q[m, 0..3, lane*4..+3] into 16 FP32 regs
        self.emit("    mul.wide.u32 %rd_qm, %r_m, 1024; mul.wide.u32 %rd_lo, %r_lane, 8; add.u64 %rd_qp, %rd_Q, %rd_qm; add.u64 %rd_qp, %rd_qp, %rd_lo;")
        for h in range(4):
            self.emit(f"    ld.global.ca.v2.u32 {{%r_q0, %r_q1}}, [%rd_qp+{h*256}];")
            self.emit(f"    mov.b32 {{%h_0,%h_1}}, %r_q0; cvt.f32.f16 %f_q_{h}_0, %h_0; cvt.f32.f16 %f_q_{h}_1, %h_1;")
            self.emit(f"    mov.b32 {{%h_0,%h_1}}, %r_q1; cvt.f32.f16 %f_q_{h}_2, %h_0; cvt.f32.f16 %f_q_{h}_3, %h_1;")

        # Zero first 512 slots of sm_key[1024] u64
        self.emit("    shl.b32 %r_to8, %r_tid, 3; add.u32 %r_kp0, %r_sbase, %r_to8;")
        self.emit("    mov.u64 %rd_z, 0; st.shared.u64 [%r_kp0], %rd_z; st.shared.u64 [%r_kp0+2048], %rd_z;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0; mov.u32 %r_b0, 0;")

        l_bl = self.lbl("bl"); l_bd = self.lbl("bd"); l_sl = self.lbl("sl"); l_sd = self.lbl("sd"); l_zkey = self.lbl("zkey"); l_sk = self.lbl("sk")
        self.emit(f"{l_bl}: setp.ge.u32 %p_d, %r_b0, %r_nf; @%p_d bra {l_bd};")
        self.emit("    mov.u32 %r_bi, 0;")
        self.emit(f"{l_sl}: setp.ge.u32 %p_d, %r_bi, 64; @%p_d bra {l_sd};")
        self.emit("    shl.b32 %r_loc, %r_bi, 3; add.u32 %r_loc, %r_loc, %r_wid; add.u32 %r_b, %r_b0, %r_loc;")
        self.emit(f"    mov.u64 %rd_key, 0; setp.ge.u32 %p_bo, %r_b, %r_nf; @%p_bo bra {l_zkey};")
        self.emit("    mul.wide.u32 %rd_o, %r_b, 256; add.u64 %rd_p, %rd_K, %rd_o; add.u64 %rd_p, %rd_p, %rd_lo;")
        self.emit("    ld.global.ca.v2.u32 {%r_k0, %r_k1}, [%rd_p];")
        self.emit("    mov.b32 {%h_0,%h_1}, %r_k0; cvt.f32.f16 %f_k0, %h_0; cvt.f32.f16 %f_k1, %h_1;")
        self.emit("    mov.b32 {%h_0,%h_1}, %r_k1; cvt.f32.f16 %f_k2, %h_0; cvt.f32.f16 %f_k3, %h_1;")
        self.emit("    mov.f32 %f_sc, 0f00000000;")
        for h in range(4):
            self.emit(f"    mul.f32 %f_d, %f_q_{h}_0, %f_k0; fma.rn.f32 %f_d, %f_q_{h}_1, %f_k1, %f_d; fma.rn.f32 %f_d, %f_q_{h}_2, %f_k2, %f_d; fma.rn.f32 %f_d, %f_q_{h}_3, %f_k3, %f_d;")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_d, {off}, 31, 0xffffffff; add.f32 %f_d, %f_d, %f_sh;")
            self.emit("    max.f32 %f_d, %f_d, 0f00000000; add.rn.f32 %f_sc, %f_sc, %f_d;")
        self.emit("    add.rn.f32 %f_sc, %f_sc, 0f00000000;")  # canonicalize -0.0 -> +0.0
        self.emit("    mov.b32 %r_fb, %f_sc; shr.s32 %r_sg, %r_fb, 31; or.b32 %r_sg, %r_sg, 0x80000000; xor.b32 %r_ok, %r_fb, %r_sg;")
        self.emit("    not.b32 %r_nbid, %r_b; mov.b64 %rd_key, {%r_nbid, %r_ok};")
        self.emit(f"{l_zkey}: @!%p_l0 bra {l_sk};")
        self.emit("    shl.b32 %r_so, %r_loc, 3; add.u32 %r_sp, %r_sbase, %r_so; st.shared.u64 [%r_sp+4096], %rd_key;")
        self.emit(f"{l_sk}: add.u32 %r_bi, %r_bi, 1; bra {l_sl};")
        self.emit(f"{l_sd}: bar.sync 0;")

        # Bitonic sort 1024 u64 keys DESCENDING in place (runtime k, j loops -> compact PTX!)
        self.emit("    mov.u32 %r_k, 2;")
        l_bk = self.lbl("bk"); l_bkd = self.lbl("bkd"); l_bj = self.lbl("bj"); l_bjd = self.lbl("bjd")
        self.emit(f"{l_bk}: setp.gt.u32 %p_d, %r_k, 1024; @%p_d bra {l_bkd};")
        self.emit("    shr.u32 %r_j, %r_k, 1;")
        self.emit(f"{l_bj}: setp.eq.u32 %p_d, %r_j, 0; @%p_d bra {l_bjd};")
        self.emit("    sub.u32 %r_jm1, %r_j, 1;")
        for p in (0, 256):
            self.emit(f"    add.u32 %r_ix, %r_tid, {p}; and.b32 %r_lo, %r_ix, %r_jm1; sub.u32 %r_hi, %r_ix, %r_lo;")
            self.emit("    shl.b32 %r_hi, %r_hi, 1; or.b32 %r_i0, %r_hi, %r_lo; add.u32 %r_i1, %r_i0, %r_j;")
            self.emit("    shl.b32 %r_p0, %r_i0, 3; add.u32 %r_p0, %r_sbase, %r_p0; shl.b32 %r_p1, %r_i1, 3; add.u32 %r_p1, %r_sbase, %r_p1;")
            self.emit("    ld.shared.u64 %rd_a, [%r_p0]; ld.shared.u64 %rd_b, [%r_p1];")
            self.emit("    and.b32 %r_dir, %r_i0, %r_k; setp.ne.u32 %p_asc, %r_dir, 0;")
            self.emit("    setp.gt.u64 %p_gt, %rd_a, %rd_b; setp.lt.u64 %p_lt, %rd_a, %rd_b;")
            self.emit("    selp.u64 %rd_na, %rd_b, %rd_a, %p_gt; selp.u64 %rd_nb, %rd_a, %rd_b, %p_gt;")  # asc: (min, max)
            self.emit("    selp.u64 %rd_da, %rd_b, %rd_a, %p_lt; selp.u64 %rd_db, %rd_a, %rd_b, %p_lt;")  # desc: (max, min)
            self.emit("    selp.u64 %rd_oa, %rd_na, %rd_da, %p_asc; selp.u64 %rd_ob, %rd_nb, %rd_db, %p_asc;")
            self.emit("    st.shared.u64 [%r_p0], %rd_oa; st.shared.u64 [%r_p1], %rd_ob;")
        self.emit(f"    bar.sync 0; shr.u32 %r_j, %r_j, 1; bra {l_bj};")
        self.emit(f"{l_bjd}: shl.b32 %r_k, %r_k, 1; bra {l_bk};")
        self.emit(f"{l_bkd}: add.u32 %r_b0, %r_b0, 512; bra {l_bl};")
        self.emit(f"{l_bd}:")

        # Extract 512 block IDs into smem[0..2047] u32 (via regs + bar.sync so no alias hazard)
        self.emit("    ld.shared.u64 %rd_a, [%r_kp0]; ld.shared.u64 %rd_b, [%r_kp0+2048];")
        self.emit("    cvt.u32.u64 %r_id0, %rd_a; not.b32 %r_id0, %r_id0; cvt.u32.u64 %r_id1, %rd_b; not.b32 %r_id1, %r_id1;")
        self.emit("    bar.sync 0; shl.b32 %r_to4, %r_tid, 2; add.u32 %r_ip0, %r_sbase, %r_to4;")
        self.emit("    st.shared.u32 [%r_ip0], %r_id0; st.shared.u32 [%r_ip0+1024], %r_id1; bar.sync 0;")

        # Bitonic sort 512 block IDs ASCENDING (1 pair per thread!)
        self.emit("    mov.u32 %r_k, 2;")
        l_ak = self.lbl("ak"); l_akd = self.lbl("akd"); l_aj = self.lbl("aj"); l_ajd = self.lbl("ajd")
        self.emit(f"{l_ak}: setp.gt.u32 %p_d, %r_k, 512; @%p_d bra {l_akd};")
        self.emit("    shr.u32 %r_j, %r_k, 1;")
        self.emit(f"{l_aj}: setp.eq.u32 %p_d, %r_j, 0; @%p_d bra {l_ajd};")
        self.emit("    sub.u32 %r_jm1, %r_j, 1; and.b32 %r_lo, %r_tid, %r_jm1; sub.u32 %r_hi, %r_tid, %r_lo;")
        self.emit("    shl.b32 %r_hi, %r_hi, 1; or.b32 %r_i0, %r_hi, %r_lo; add.u32 %r_i1, %r_i0, %r_j;")
        self.emit("    shl.b32 %r_p0, %r_i0, 2; add.u32 %r_p0, %r_sbase, %r_p0; shl.b32 %r_p1, %r_i1, 2; add.u32 %r_p1, %r_sbase, %r_p1;")
        self.emit("    ld.shared.u32 %r_a, [%r_p0]; ld.shared.u32 %r_b, [%r_p1];")
        self.emit("    and.b32 %r_dir, %r_i0, %r_k; setp.eq.u32 %p_asc, %r_dir, 0;")
        self.emit("    min.u32 %r_mn, %r_a, %r_b; max.u32 %r_mx, %r_a, %r_b;")
        self.emit("    selp.u32 %r_oa, %r_mn, %r_mx, %p_asc; selp.u32 %r_ob, %r_mx, %r_mn, %p_asc;")
        self.emit(f"    st.shared.u32 [%r_p0], %r_oa; st.shared.u32 [%r_p1], %r_ob; bar.sync 0; shr.u32 %r_j, %r_j, 1; bra {l_aj};")
        self.emit(f"{l_ajd}: shl.b32 %r_k, %r_k, 1; bra {l_ak};")
        self.emit(f"{l_akd}:")

        self.emit("    ld.shared.u32 %r_id0, [%r_ip0]; ld.shared.u32 %r_id1, [%r_ip0+1024];")
        self.emit("    mul.wide.u32 %rd_o, %r_m, 1024; mul.wide.u32 %rd_t2, %r_tid, 2; add.u64 %rd_p, %rd_TB, %rd_o; add.u64 %rd_p, %rd_p, %rd_t2;")
        self.emit("    st.global.u16 [%rd_p], %r_id0; st.global.u16 [%rd_p+512], %r_id1;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0; @%p_t0 st.global.u16 [%rd_nbp], 512;")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    # =========================================================================
    # 17. Helper: pf_f32_to_f16 (optional utility for casting e.g. QSA Q f32->f16)
    #     Grid = (ceil(N/256), 1, 1), Block = (256, 1, 1).
    # =========================================================================
    def emit_pf_f32_to_f16(self):
        self.begin_kernel([
            ".visible .entry pf_f32_to_f16(",
            "    .param .u64 p_In, .param .u64 p_Out, .param .u32 p_N",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ])
        self.emit("    ld.param.u64 %rd_In, [p_In]; ld.param.u64 %rd_Out, [p_Out]; ld.param.u32 %r_N, [p_N];")
        self.emit("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_tid, %tid.x; mad.lo.u32 %r_i, %r_bx, 256, %r_tid;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_o, %r_i, %r_N; @%p_o bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_o4, %r_i, 4; add.u64 %rd_pi, %rd_In, %rd_o4; ld.global.cs.f32 %f_v, [%rd_pi];")
        self.emit("    cvt.rn.f16.f32 %h_v, %f_v; mul.wide.u32 %rd_o2, %r_i, 2; add.u64 %rd_po, %rd_Out, %rd_o2; st.global.b16 [%rd_po], %h_v;")
        self.emit(f"{l_ex}: ret;")
        self.end_kernel()

    def build(self) -> str:
        return "\n".join(self.out) + "\n"


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from gen_ptx_prefill_fast import PrefillFastMixin  # noqa: E402
from gen_ptx_prefill_gdn import PrefillGdnMixin  # noqa: E402
from gen_ptx_prefill_gemm import PrefillGemmMixin  # noqa: E402
from gen_ptx_prefill_qsa import PrefillQsaMixin  # noqa: E402


class PTXBuilder(PrefillQsaMixin, PrefillGdnMixin, PrefillFastMixin, PrefillGemmMixin, _BasePTXBuilder):
    """SM86 prefill PTX builder composed with OPT-1..4 fast mixins."""


def main():
    # Sanity check XOR swizzle helper across pitches 4, 8, 16, 32
    assert xor_swizzle_offset(3, 1, 4) == 16 * (3 * 4 + (1 ^ ((3 >> 1) & 3)))
    assert xor_swizzle_offset(5, 2, 8) == 16 * (5 * 8 + (2 ^ 5))
    assert xor_swizzle_offset(7, 9, 16) == 16 * (7 * 16 + (9 ^ 7))

    b = PTXBuilder()
    b.emit_pf_row_pow2_shift_f16()
    b.emit_pf_gemm_w8(True)
    b.emit_pf_gemm_w8(False)
    b.emit_pf_gemm_w4(True)
    b.emit_pf_gemm_w4(False)
    b.emit_pf_hc_down_silu(True)
    b.emit_pf_hc_down_silu(False)
    b.emit_pf_hc_up_mix(True)
    b.emit_pf_hc_up_mix(False)
    b.emit_pf_moe_group_hist()
    b.emit_pf_moe_group_scan_scatter()
    for bm in (64, 32, 16):
        b.emit_pf_moe_w13(bm, True)
        b.emit_pf_moe_w13(bm, False)
    for bm in (64, 32, 16):
        b.emit_pf_moe_w2(bm, True)
        b.emit_pf_moe_w2(bm, False)
    b.emit_pf_moe_reduce_top8_hc_cn()
    b.emit_pf_router_gemm_bf16()
    b.emit_pf_ple_gate_conv_add()
    b.emit_pf_ple_gate_conv_add_fast()
    b.emit_pf_gdn_conv_gate_pre()
    b.emit_pf_gdn_wy_intra_c64()
    b.emit_pf_gdn_carry_out_c64()
    b.emit_pf_qsa_fa2()
    b.emit_pf_qsa_fa2_sparse()
    b.emit_qsa_idx_prepare_compress()
    b.emit_qsa_idx_topk512()
    b.emit_qsa_idx_topk512_fast()
    b.emit_pf_f32_to_f16()

    ptx = b.build()
    here = os.path.dirname(os.path.abspath(__file__))
    ptx_path = os.path.join(here, "kernels_prefill_sm86.ptx")
    cubin_path = os.path.join(here, "kernels_prefill_sm86.cubin")
    with open(ptx_path, "w") as f:
        f.write(ptx)
    print(f"Wrote {ptx_path} ({len(ptx.splitlines())} lines)")

    if shutil.which("ptxas") is None:
        print("ptxas not found on PATH; skipped .cubin assembly.")
    else:
        r = subprocess.run(
            ["ptxas", "-O3", "-arch=sm_86", "-v", ptx_path, "-o", cubin_path],
            capture_output=True, text=True,
        )
        print(r.stderr)
        if r.returncode != 0:
            sys.exit(r.returncode)
        print(f"ASSEMBLED {cubin_path} OK!")


if __name__ == "__main__":
    main()
