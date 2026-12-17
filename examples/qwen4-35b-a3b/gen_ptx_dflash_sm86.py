#!/usr/bin/env python3
"""
Bare-metal SM86 PTX kernels for RadixArk/Qwen4-35B-A3B-Dflash2 (MODE=dflash).
Uses anything-assembly (`aasm`) PTX conventions: zero register spills, warp-shuffle reductions,
fused GroupedCausalConv + residual + RMSNorm, sliding-window GQA (16Q/2KV, head_dim=128,
RoPE theta=1e7, partial=1.0), 2-stage top-16 extraction, and fused CandidateSelector greedy_path.
"""
import importlib.util, os, shutil, struct, subprocess

_df_fast_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_ptx_dflash_fast.py")
_df_fast_spec = importlib.util.spec_from_file_location("gen_ptx_dflash_fast", _df_fast_path)
_df_fast_mod = importlib.util.module_from_spec(_df_fast_spec)
_df_fast_spec.loader.exec_module(_df_fast_mod)
DFlashFastMixin = _df_fast_mod.DFlashFastMixin

_df_opt8_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_ptx_dflash_opt8.py")
_df_opt8_spec = importlib.util.spec_from_file_location("gen_ptx_dflash_opt8", _df_opt8_path)
_df_opt8_mod = importlib.util.module_from_spec(_df_opt8_spec)
_df_opt8_spec.loader.exec_module(_df_opt8_mod)
DFlashOpt8Mixin = _df_opt8_mod.DFlashOpt8Mixin

class PtxBuilder(DFlashOpt8Mixin, DFlashFastMixin):
    def __init__(self):
        self.lines = [
            ".version 8.0",
            ".target sm_86",
            ".address_size 64",
            "",
        ]
        self._lc = 0

    def emit(self, s=""):
        self.lines.append(s)

    def lbl(self, pfx="L"):
        self._lc += 1
        return f"${pfx}_{self._lc}"

    def text(self):
        return "\n".join(self.lines) + "\n"

    # 1. df_tap_copy: copy src [M, 2048] f16 -> dst [M, 10240] f16 at column slot*2048
    # Grid = (1, M), Block = 256 (each thread copies 8 f16 = 16 bytes via v4.u32!)
    def emit_df_tap_copy(self):
        self.emit("""
.visible .entry df_tap_copy(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_slot
) {
    .reg .u32 %r_tid, %r_m, %r_slot, %r_v<4>;
    .reg .u64 %rd_src, %rd_dst, %rd_o1, %rd_o2;
    ld.param.u64 %rd_src, [p_src];
    ld.param.u64 %rd_dst, [p_dst];
    ld.param.u32 %r_slot, [p_slot];
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_m, %ctaid.y;

    mul.wide.u32 %rd_o1, %r_m, 4096;
    mul.wide.u32 %rd_o2, %r_tid, 16;
    add.u64 %rd_src, %rd_src, %rd_o1;
    add.u64 %rd_src, %rd_src, %rd_o2;

    mul.wide.u32 %rd_o1, %r_m, 20480;
    add.u64 %rd_dst, %rd_dst, %rd_o1;
    mul.wide.u32 %rd_o1, %r_slot, 4096;
    add.u64 %rd_dst, %rd_dst, %rd_o1;
    add.u64 %rd_dst, %rd_dst, %rd_o2;

    ld.global.v4.u32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_src];
    st.global.v4.u32 [%rd_dst], {%r_v0, %r_v1, %r_v2, %r_v3};
    ret;
}
""")

    # 2. df_embed_nvfp4: embed M tokens (from target NVFP4 embed table) into single-stream [M, 2048] f32
    # Grid = (M, 1), Block = 256 (each thread decodes 8 elements = 4 bytes via 7-insn prmt.b32 E2M1 LUT)
    def emit_df_embed_nvfp4(self):
        self.emit("""
.visible .entry df_embed_nvfp4(
    .param .u64 p_ew,
    .param .u64 p_es,
    .param .u64 p_es2,
    .param .u64 p_toks,
    .param .u64 p_out
) {
    .reg .b16 %rh_0, %rh_1;
    .reg .b32 %r_tid, %r_m, %r_tok, %r_w, %r_wh, %r_sc_idx, %r_b;
    .reg .b32 %r_clo, %r_chi, %r_c80, %r_zero, %r_sel, %r_mag, %r_sgn, %r_s7, %r_hi4, %r_b0, %r_b1;
    .reg .u64 %rd_ew, %rd_es, %rd_es2, %rd_toks, %rd_out, %rd_off, %rd_a;
    .reg .f32 %f_s2, %f_sc, %f_tot, %f_o<8>;

    ld.param.u64 %rd_ew, [p_ew];
    ld.param.u64 %rd_es, [p_es];
    ld.param.u64 %rd_es2, [p_es2];
    ld.param.u64 %rd_toks, [p_toks];
    ld.param.u64 %rd_out, [p_out];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_m, %ctaid.x;

    mul.wide.u32 %rd_off, %r_m, 4;
    add.u64 %rd_a, %rd_toks, %rd_off;
    ld.global.u32 %r_tok, [%rd_a];

    ld.global.ca.f32 %f_s2, [%rd_es2];
    mul.f32 %f_s2, %f_s2, 0f43800000; // fold 256.0 for branchless E4M3FN shl 7

    shr.u32 %r_sc_idx, %r_tid, 1;
    mul.wide.u32 %rd_off, %r_tok, 128;
    add.u64 %rd_a, %rd_es, %rd_off;
    cvt.u64.u32 %rd_off, %r_sc_idx;
    add.u64 %rd_a, %rd_a, %rd_off;
    ld.global.ca.u8 %r_b, [%rd_a];
    and.b32 %r_b, %r_b, 0x7F;
    shl.b32 %r_b, %r_b, 7;
    cvt.u16.u32 %rh_0, %r_b;
    cvt.f32.f16 %f_sc, %rh_0; // exact E4M3FN / 256.0 (no .ftz: preserves subnormals)
    mul.f32 %f_tot, %f_sc, %f_s2;

    mul.wide.u32 %rd_off, %r_tok, 1024;
    add.u64 %rd_a, %rd_ew, %rd_off;
    mul.wide.u32 %rd_off, %r_tid, 4;
    add.u64 %rd_a, %rd_a, %rd_off;
    ld.global.ca.u32 %r_w, [%rd_a];

    mov.b32 %r_clo, 0x3E3C3800;
    mov.b32 %r_chi, 0x46444240;
    mov.b32 %r_c80, 0x80808080;
    mov.b32 %r_zero, 0;

    // Low 4 nibbles -> o0..o3
    and.b32  %r_sel, %r_w, 0x7777;
    prmt.b32 %r_mag, %r_clo, %r_chi, %r_sel;
    prmt.b32 %r_sgn, %r_c80, %r_c80, %r_w;
    shl.b32  %r_s7,  %r_sgn, 7;
    lop3.b32 %r_hi4, %r_mag, %r_s7, %r_c80, 0xF8;
    prmt.b32 %r_b0,  %r_hi4, %r_zero, 0x1404;
    prmt.b32 %r_b1,  %r_hi4, %r_zero, 0x3424;
    mov.b32 {%rh_0, %rh_1}, %r_b0; cvt.f32.f16 %f_o0, %rh_0; cvt.f32.f16 %f_o1, %rh_1;
    mov.b32 {%rh_0, %rh_1}, %r_b1; cvt.f32.f16 %f_o2, %rh_0; cvt.f32.f16 %f_o3, %rh_1;
    mul.f32 %f_o0, %f_o0, %f_tot; mul.f32 %f_o1, %f_o1, %f_tot;
    mul.f32 %f_o2, %f_o2, %f_tot; mul.f32 %f_o3, %f_o3, %f_tot;

    // High 4 nibbles -> o4..o7
    shr.u32  %r_wh,  %r_w, 16;
    and.b32  %r_sel, %r_wh, 0x7777;
    prmt.b32 %r_mag, %r_clo, %r_chi, %r_sel;
    prmt.b32 %r_sgn, %r_c80, %r_c80, %r_wh;
    shl.b32  %r_s7,  %r_sgn, 7;
    lop3.b32 %r_hi4, %r_mag, %r_s7, %r_c80, 0xF8;
    prmt.b32 %r_b0,  %r_hi4, %r_zero, 0x1404;
    prmt.b32 %r_b1,  %r_hi4, %r_zero, 0x3424;
    mov.b32 {%rh_0, %rh_1}, %r_b0; cvt.f32.f16 %f_o4, %rh_0; cvt.f32.f16 %f_o5, %rh_1;
    mov.b32 {%rh_0, %rh_1}, %r_b1; cvt.f32.f16 %f_o6, %rh_0; cvt.f32.f16 %f_o7, %rh_1;
    mul.f32 %f_o4, %f_o4, %f_tot; mul.f32 %f_o5, %f_o5, %f_tot;
    mul.f32 %f_o6, %f_o6, %f_tot; mul.f32 %f_o7, %f_o7, %f_tot;

    mul.wide.u32 %rd_off, %r_m, 8192;
    add.u64 %rd_out, %rd_out, %rd_off;
    mul.wide.u32 %rd_off, %r_tid, 32;
    add.u64 %rd_out, %rd_out, %rd_off;
    st.global.v4.f32 [%rd_out], {%f_o0, %f_o1, %f_o2, %f_o3};
    st.global.v4.f32 [%rd_out+16], {%f_o4, %f_o5, %f_o6, %f_o7};
    ret;
}
""")

    # 3. df_rmsnorm_f32_to_f16: Standard RMSNorm (NO +1.0!), H=2048, eps=1e-6
    # Grid = (M, 1), Block = 256 (8 f32 per thread at stride 256 -> coalesced!)
    def emit_df_rmsnorm_f32_to_f16(self):
        self.emit("""
.visible .entry df_rmsnorm_f32_to_f16(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_y
) {
    .shared .align 16 .b8 smem[32];
    .reg .pred %p_l0;
    .reg .u16 %rs_bf;
    .reg .f16 %rh_h;
    .reg .u32 %r_tid, %r_lane, %r_wid, %r_m, %r_bf;
    .reg .u64 %rd_x, %rd_w, %rd_y, %rd_o, %rd_sm;
    .reg .f32 %f_x<8>, %f_ss, %f_sh, %f_inv, %f_w, %f_t;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_w, [p_w];
    ld.param.u64 %rd_y, [p_y];
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_m, %ctaid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wid, %r_tid, 5;

    mul.wide.u32 %rd_o, %r_m, 8192; add.u64 %rd_x, %rd_x, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_x, %rd_x, %rd_o;
    mul.wide.u32 %rd_o, %r_m, 4096; add.u64 %rd_y, %rd_y, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 2; add.u64 %rd_y, %rd_y, %rd_o;
    add.u64 %rd_w, %rd_w, %rd_o;

    mov.f32 %f_ss, 0f00000000;
""")
        for k in range(8):
            self.emit(f"    ld.global.f32 %f_x{k}, [%rd_x+{k*1024}];")
            self.emit(f"    fma.rn.f32 %f_ss, %f_x{k}, %f_x{k}, %f_ss;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_ss, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_ss, %f_ss, %f_sh;")
        l_w = self.lbl("rn_w")
        self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {l_w};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;")
        self.emit("    st.shared.f32 [%rd_sm], %f_ss;")
        self.emit(f"{l_w}: bar.sync 0;")
        self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_ss, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_ss, %f_ss, %f_t;")
        self.emit("    mul.f32 %f_ss, %f_ss, 0f3A000000;") # 1/2048
        self.emit("    add.f32 %f_ss, %f_ss, 0f358637BD;") # 1e-6
        self.emit("    rsqrt.approx.ftz.f32 %f_inv, %f_ss;")
        for k in range(8):
            self.emit(f"    ld.global.u16 %rs_bf, [%rd_w+{k*512}];")
            self.emit("    cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_w, %r_bf;")
            self.emit(f"    mul.f32 %f_t, %f_x{k}, %f_inv; mul.f32 %f_t, %f_t, %f_w;")
            self.emit("    cvt.rn.f16.f32 %rh_h, %f_t;")
            self.emit(f"    st.global.b16 [%rd_y+{k*512}], %rh_h;")
        self.emit("    ret;\n}\n")

    # 4. df_conv_prep_f16: side=0 causal conv (k=2, g=16) on X [8, 2048] f16 -> Y [8, 2048] f16
    # Grid = (8, 8), Block = 256 (blk_x=ch_blk 0..7, blk_y=t 0..7)
    def emit_df_conv_prep_f16(self):
        self.emit("""
.visible .entry df_conv_prep_f16(
    .param .u64 p_x,
    .param .u64 p_base,
    .param .u64 p_coeff,
    .param .u64 p_y
) {
    .reg .pred %p_t0;
    .reg .u16 %rs_bf;
    .reg .f16 %rh_h;
    .reg .u32 %r_tid, %r_ch, %r_t, %r_g, %r_bf, %r_tm1;
    .reg .u64 %rd_x, %rd_base, %rd_coeff, %rd_y, %rd_a, %rd_o;
    .reg .f32 %f_x0, %f_x1, %f_b0, %f_b1, %f_d0, %f_d1, %f_c, %f_acc;

    ld.param.u64 %rd_x, [p_x];
    ld.param.u64 %rd_base, [p_base];
    ld.param.u64 %rd_coeff, [p_coeff];
    ld.param.u64 %rd_y, [p_y];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ch, %ctaid.x; shl.b32 %r_ch, %r_ch, 8; add.u32 %r_ch, %r_ch, %r_tid;
    mov.u32 %r_t, %ctaid.y;
    shr.u32 %r_g, %r_ch, 4;

    mul.wide.u32 %rd_o, %r_ch, 2; add.u64 %rd_a, %rd_base, %rd_o;
    ld.global.u16 %rs_bf, [%rd_a]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_b0, %r_bf;

    mul.wide.u32 %rd_o, %r_t, 2048; add.u64 %rd_a, %rd_coeff, %rd_o;
    mul.wide.u32 %rd_o, %r_g, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.f32 %f_d0, [%rd_a];

    mul.wide.u32 %rd_o, %r_t, 4096; add.u64 %rd_a, %rd_x, %rd_o;
    mul.wide.u32 %rd_o, %r_ch, 2; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.b16 %rh_h, [%rd_a]; cvt.f32.f16 %f_x0, %rh_h;

    add.f32 %f_c, %f_b0, %f_d0;
    mul.f32 %f_acc, %f_c, %f_x0;

    setp.eq.u32 %p_t0, %r_t, 0;
    @%p_t0 bra $L_cp_st;

    mul.wide.u32 %rd_o, %r_ch, 2; add.u64 %rd_a, %rd_base, %rd_o;
    ld.global.u16 %rs_bf, [%rd_a+4096]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_b1, %r_bf;

    mul.wide.u32 %rd_o, %r_t, 2048; add.u64 %rd_a, %rd_coeff, %rd_o;
    mul.wide.u32 %rd_o, %r_g, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.f32 %f_d1, [%rd_a+512];

    sub.u32 %r_tm1, %r_t, 1;
    mul.wide.u32 %rd_o, %r_tm1, 4096; add.u64 %rd_a, %rd_x, %rd_o;
    mul.wide.u32 %rd_o, %r_ch, 2; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.b16 %rh_h, [%rd_a]; cvt.f32.f16 %f_x1, %rh_h;

    add.f32 %f_c, %f_b1, %f_d1;
    fma.rn.f32 %f_acc, %f_c, %f_x1, %f_acc;

$L_cp_st:
    mul.wide.u32 %rd_o, %r_t, 4096; add.u64 %rd_a, %rd_y, %rd_o;
    mul.wide.u32 %rd_o, %r_ch, 2; add.u64 %rd_a, %rd_a, %rd_o;
    cvt.rn.f16.f32 %rh_h, %f_acc;
    st.global.b16 [%rd_a], %rh_h;
    ret;
}
""")

    # 5. df_conv_fin_res_norm: side=1 causal conv on sub [8, 2048] f32 + hid[t,ch] += acc + optional RMSNorm -> normed [8, 2048] f16
    # Grid = (8, 1), Block = 256 (blk_x = t 0..7; each thread handles 8 channels ch = tid + k*256)
    def emit_df_conv_fin_res_norm(self):
        self.emit("""
.visible .entry df_conv_fin_res_norm(
    .param .u64 p_sub,
    .param .u64 p_base,
    .param .u64 p_coeff,
    .param .u64 p_hid,
    .param .u64 p_nw,
    .param .u64 p_normed,
    .param .u32 p_do_norm
) {
    .shared .align 16 .b8 smem[32];
    .reg .pred %p_t0, %p_dn, %p_l0;
    .reg .u16 %rs_bf;
    .reg .f16 %rh_h;
    .reg .u32 %r_tid, %r_lane, %r_wid, %r_t, %r_tm1, %r_ch, %r_g, %r_bf, %r_dn;
    .reg .u64 %rd_sub, %rd_base, %rd_coeff, %rd_hid, %rd_nw, %rd_normed, %rd_a, %rd_o, %rd_sm;
    .reg .f32 %f_h<8>, %f_s0, %f_s1, %f_b0, %f_b1, %f_d0, %f_d1, %f_c, %f_acc, %f_ss, %f_sh, %f_inv, %f_w, %f_t;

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
    setp.eq.u32 %p_t0, %r_t, 0;
    sub.u32 %r_tm1, %r_t, 1;

    add.u64 %rd_base, %rd_base, 8192;
    mul.wide.u32 %rd_o, %r_t, 2048; add.u64 %rd_coeff, %rd_coeff, %rd_o; add.u64 %rd_coeff, %rd_coeff, 1024;
    mul.wide.u32 %rd_o, %r_t, 8192; add.u64 %rd_hid, %rd_hid, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_hid, %rd_hid, %rd_o;

    mov.f32 %f_ss, 0f00000000;
""")
        for k in range(8):
            lk = self.lbl(f"cfr_{k}")
            self.emit(f"    add.u32 %r_ch, %r_tid, {k*256}; shr.u32 %r_g, %r_ch, 4;")
            self.emit("    mul.wide.u32 %rd_o, %r_ch, 2; add.u64 %rd_a, %rd_base, %rd_o;")
            self.emit("    ld.global.u16 %rs_bf, [%rd_a]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_b0, %r_bf;")
            self.emit("    mul.wide.u32 %rd_o, %r_g, 4; add.u64 %rd_a, %rd_coeff, %rd_o;")
            self.emit("    ld.global.f32 %f_d0, [%rd_a];")
            self.emit("    mul.wide.u32 %rd_o, %r_t, 8192; add.u64 %rd_a, %rd_sub, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_ch, 4; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    ld.global.f32 %f_s0, [%rd_a];")
            self.emit("    add.f32 %f_c, %f_b0, %f_d0; mul.f32 %f_acc, %f_c, %f_s0;")
            self.emit(f"    @%p_t0 bra {lk};")
            self.emit("    mul.wide.u32 %rd_o, %r_ch, 2; add.u64 %rd_a, %rd_base, %rd_o;")
            self.emit("    ld.global.u16 %rs_bf, [%rd_a+4096]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_b1, %r_bf;")
            self.emit("    mul.wide.u32 %rd_o, %r_g, 4; add.u64 %rd_a, %rd_coeff, %rd_o;")
            self.emit("    ld.global.f32 %f_d1, [%rd_a+512];")
            self.emit("    mul.wide.u32 %rd_o, %r_tm1, 8192; add.u64 %rd_a, %rd_sub, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_ch, 4; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    ld.global.f32 %f_s1, [%rd_a];")
            self.emit("    add.f32 %f_c, %f_b1, %f_d1; fma.rn.f32 %f_acc, %f_c, %f_s1, %f_acc;")
            self.emit(f"{lk}:")
            self.emit(f"    ld.global.f32 %f_h{k}, [%rd_hid+{k*1024}];")
            self.emit(f"    add.f32 %f_h{k}, %f_h{k}, %f_acc;")
            self.emit(f"    st.global.f32 [%rd_hid+{k*1024}], %f_h{k};")
            self.emit(f"    fma.rn.f32 %f_ss, %f_h{k}, %f_h{k}, %f_ss;")

        self.emit("    setp.eq.u32 %p_dn, %r_dn, 0; @%p_dn bra $L_cfr_ret;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_ss, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_ss, %f_ss, %f_sh;")
        l_w = self.lbl("cfr_w")
        self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {l_w};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;")
        self.emit("    st.shared.f32 [%rd_sm], %f_ss;")
        self.emit(f"{l_w}: bar.sync 0;")
        self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_ss, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_ss, %f_ss, %f_t;")
        self.emit("    mul.f32 %f_ss, %f_ss, 0f3A000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.ftz.f32 %f_inv, %f_ss;")
        self.emit("    mul.wide.u32 %rd_o, %r_t, 4096; add.u64 %rd_normed, %rd_normed, %rd_o;")
        self.emit("    mul.wide.u32 %rd_o, %r_tid, 2; add.u64 %rd_normed, %rd_normed, %rd_o; add.u64 %rd_nw, %rd_nw, %rd_o;")
        for k in range(8):
            self.emit(f"    ld.global.u16 %rs_bf, [%rd_nw+{k*512}];")
            self.emit("    cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_w, %r_bf;")
            self.emit(f"    mul.f32 %f_t, %f_h{k}, %f_inv; mul.f32 %f_t, %f_t, %f_w;")
            self.emit("    cvt.rn.f16.f32 %rh_h, %f_t;")
            self.emit(f"    st.global.b16 [%rd_normed+{k*512}], %rh_h;")
        self.emit("$L_cfr_ret:\n    ret;\n}\n")

    # 6. df_ctx_kv_norm_rope: context KV projection [M, 512] f32 -> k_norm + NeoX RoPE (dim=128) -> kv_k/kv_v [pos, 2, 128] f16
    # Grid = (2, M), Block = 64
    def emit_df_ctx_kv_norm_rope(self):
        self.emit("""
.visible .entry df_ctx_kv_norm_rope(
    .param .u64 p_kv_raw,
    .param .u64 p_kn,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_kv_k,
    .param .u64 p_kv_v,
    .param .u32 p_pos0
) {
    .shared .align 16 .b8 smem[8];
    .reg .pred %p_l0;
    .reg .u16 %rs_bf;
    .reg .f16 %rh_h;
    .reg .u32 %r_d, %r_lane, %r_wid, %r_h, %r_m, %r_pos, %r_bf;
    .reg .u64 %rd_raw, %rd_kn, %rd_cos, %rd_sin, %rd_kk, %rd_kv, %rd_a, %rd_o, %rd_sm;
    .reg .f32 %f_k0, %f_k1, %f_v0, %f_v1, %f_ss, %f_sh, %f_t, %f_inv, %f_w0, %f_w1, %f_cs, %f_sn, %f_r0, %f_r1;

    ld.param.u64 %rd_raw, [p_kv_raw];
    ld.param.u64 %rd_kn, [p_kn];
    ld.param.u64 %rd_cos, [p_cos];
    ld.param.u64 %rd_sin, [p_sin];
    ld.param.u64 %rd_kk, [p_kv_k];
    ld.param.u64 %rd_kv, [p_kv_v];
    ld.param.u32 %r_pos, [p_pos0];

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
    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra $L_ckv_s;
    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;
    st.shared.f32 [%rd_sm], %f_ss;
$L_ckv_s: bar.sync 0;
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
}
""")

    # 7. df_qkv_norm_rope_block: draft 8-token QKV [8, 2560] f32 -> q_norm/k_norm + NeoX RoPE (pos0+t)
    # Grid = (18, 8), Block = 64
    def emit_df_qkv_norm_rope_block(self):
        self.emit("""
.visible .entry df_qkv_norm_rope_block(
    .param .u64 p_qkv,
    .param .u64 p_qn,
    .param .u64 p_kn,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_pos,
    .param .u64 p_q_out,
    .param .u64 p_blk_k,
    .param .u64 p_blk_v
) {
    .shared .align 16 .b8 smem[8];
    .reg .pred %p_isq, %p_l0;
    .reg .u16 %rs_bf;
    .reg .f16 %rh_h;
    .reg .u32 %r_d, %r_lane, %r_wid, %r_b, %r_t, %r_pos, %r_bf, %r_kh;
    .reg .u64 %rd_qkv, %rd_qn, %rd_kn, %rd_cos, %rd_sin, %rd_pos, %rd_qo, %rd_bk, %rd_bv, %rd_a, %rd_nw, %rd_o, %rd_sm;
    .reg .f32 %f_x0, %f_x1, %f_v0, %f_v1, %f_ss, %f_sh, %f_t, %f_inv, %f_w0, %f_w1, %f_cs, %f_sn, %f_r0, %f_r1;

    ld.param.u64 %rd_qkv, [p_qkv];
    ld.param.u64 %rd_qn, [p_qn];
    ld.param.u64 %rd_kn, [p_kn];
    ld.param.u64 %rd_cos, [p_cos];
    ld.param.u64 %rd_sin, [p_sin];
    ld.param.u64 %rd_pos, [p_pos];
    ld.param.u64 %rd_qo, [p_q_out];
    ld.param.u64 %rd_bk, [p_blk_k];
    ld.param.u64 %rd_bv, [p_blk_v];

    mov.u32 %r_d, %tid.x;
    and.b32 %r_lane, %r_d, 31;
    shr.u32 %r_wid, %r_d, 5;
    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_t, %ctaid.y;
    ld.global.u32 %r_pos, [%rd_pos];
    add.u32 %r_pos, %r_pos, %r_t;

    mul.wide.u32 %rd_o, %r_t, 10240; add.u64 %rd_a, %rd_qkv, %rd_o;
    mul.wide.u32 %rd_o, %r_b, 512; add.u64 %rd_a, %rd_a, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.f32 %f_x0, [%rd_a];
    ld.global.f32 %f_x1, [%rd_a+256];

    setp.lt.u32 %p_isq, %r_b, 16;
    selp.u64 %rd_nw, %rd_qn, %rd_kn, %p_isq;

    mul.f32 %f_ss, %f_x0, %f_x0; fma.rn.f32 %f_ss, %f_x1, %f_x1, %f_ss;
    shfl.sync.bfly.b32 %f_sh, %f_ss, 16, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_ss,  8, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_ss,  4, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_ss,  2, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_ss,  1, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;
    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra $L_bqkv_s;
    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;
    st.shared.f32 [%rd_sm], %f_ss;
$L_bqkv_s: bar.sync 0;
    mov.u64 %rd_sm, smem; ld.shared.f32 %f_ss, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_ss, %f_ss, %f_t;
    mul.f32 %f_ss, %f_ss, 0f3C000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.ftz.f32 %f_inv, %f_ss;

    mul.wide.u32 %rd_o, %r_d, 2; add.u64 %rd_nw, %rd_nw, %rd_o;
    ld.global.u16 %rs_bf, [%rd_nw]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_w0, %r_bf;
    ld.global.u16 %rs_bf, [%rd_nw+128]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_w1, %r_bf;
    mul.f32 %f_x0, %f_x0, %f_inv; mul.f32 %f_x0, %f_x0, %f_w0;
    mul.f32 %f_x1, %f_x1, %f_inv; mul.f32 %f_x1, %f_x1, %f_w1;

    mul.wide.u32 %rd_o, %r_pos, 256; add.u64 %rd_cos, %rd_cos, %rd_o; add.u64 %rd_sin, %rd_sin, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 4; add.u64 %rd_cos, %rd_cos, %rd_o; add.u64 %rd_sin, %rd_sin, %rd_o;
    ld.global.f32 %f_cs, [%rd_cos]; ld.global.f32 %f_sn, [%rd_sin];
    mul.f32 %f_r0, %f_x0, %f_cs; mul.f32 %f_t, %f_x1, %f_sn; sub.f32 %f_r0, %f_r0, %f_t;
    mul.f32 %f_r1, %f_x1, %f_cs; fma.rn.f32 %f_r1, %f_x0, %f_sn, %f_r1;

    @!%p_isq bra $L_bqkv_kv;
    mul.wide.u32 %rd_o, %r_t, 8192; add.u64 %rd_qo, %rd_qo, %rd_o;
    mul.wide.u32 %rd_o, %r_b, 512; add.u64 %rd_qo, %rd_qo, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 4; add.u64 %rd_qo, %rd_qo, %rd_o;
    st.global.f32 [%rd_qo], %f_r0;
    st.global.f32 [%rd_qo+256], %f_r1;
    ret;

$L_bqkv_kv:
    sub.u32 %r_kh, %r_b, 16;
    ld.global.f32 %f_v0, [%rd_a+1024];
    ld.global.f32 %f_v1, [%rd_a+1280];
    mul.wide.u32 %rd_o, %r_t, 512; add.u64 %rd_bk, %rd_bk, %rd_o; add.u64 %rd_bv, %rd_bv, %rd_o;
    mul.wide.u32 %rd_o, %r_kh, 256; add.u64 %rd_bk, %rd_bk, %rd_o; add.u64 %rd_bv, %rd_bv, %rd_o;
    mul.wide.u32 %rd_o, %r_d, 2; add.u64 %rd_bk, %rd_bk, %rd_o; add.u64 %rd_bv, %rd_bv, %rd_o;
    cvt.rn.f16.f32 %rh_h, %f_r0; st.global.b16 [%rd_bk], %rh_h;
    cvt.rn.f16.f32 %rh_h, %f_r1; st.global.b16 [%rd_bk+128], %rh_h;
    cvt.rn.f16.f32 %rh_h, %f_v0; st.global.b16 [%rd_bv], %rh_h;
    cvt.rn.f16.f32 %rh_h, %f_v1; st.global.b16 [%rd_bv+128], %rh_h;
    ret;
}
""")

    # 8. df_gqa_attn: 8-WARP SPLIT-KV VECTORIZED GQA (16Q/2KV, head_dim=128, sliding_window=2048)
    # Grid = (16, 8), Block = 256 (1,024 active warps = 12.5 warps/SM! Each warp strided by 8 over KV, 1 final bar.sync!)
    def emit_df_gqa_attn(self):
        self.emit("""
.visible .entry df_gqa_attn(
    .param .u64 p_q,
    .param .u64 p_ctx_k,
    .param .u64 p_ctx_v,
    .param .u64 p_blk_k,
    .param .u64 p_blk_v,
    .param .u64 p_ctx_len,
    .param .u64 p_out
) {
    // smem: 8 warps * 128 f32 = 4096 B (o) + 8 f32 (m) + 8 f32 (l) = 4160 B
    .shared .align 16 .b8 smem[4160];
    .reg .pred %p_lp, %p_sw, %p_l0, %p_lt128;
    .reg .f16 %rh_0, %rh_1, %rh_2, %rh_3;
    .reg .u32 %r_tid, %r_wid, %r_lane, %r_qh, %r_kvh, %r_t, %r_clen, %r_k, %r_start;
    .reg .u32 %r_k01, %r_k23, %r_v01, %r_v23;
    .reg .u64 %rd_q, %rd_ck, %rd_cv, %rd_bk, %rd_bv, %rd_clen, %rd_out, %rd_a, %rd_o, %rd_kp, %rd_vp, %rd_sm, %rd_smo, %rd_od;
    .reg .f32 %f_q<4>, %f_k<4>, %f_v<4>, %f_acc<4>, %f_dot, %f_sh, %f_m, %f_nm, %f_l, %f_a, %f_p, %f_inv;
    .reg .f32 %f_gm, %f_gl, %f_go, %f_mw, %f_lw, %f_ow, %f_d, %f_sc, %f_t;

    ld.param.u64 %rd_q, [p_q];
    ld.param.u64 %rd_ck, [p_ctx_k];
    ld.param.u64 %rd_cv, [p_ctx_v];
    ld.param.u64 %rd_bk, [p_blk_k];
    ld.param.u64 %rd_bv, [p_blk_v];
    ld.param.u64 %rd_clen, [p_ctx_len];
    ld.param.u64 %rd_out, [p_out];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_wid, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    mov.u32 %r_qh, %ctaid.x;
    shr.u32 %r_kvh, %r_qh, 3;
    mov.u32 %r_t, %ctaid.y;
    ld.global.ca.u32 %r_clen, [%rd_clen];

    // Load Q[t, qh, lane*4..lane*4+3]
    mul.wide.u32 %rd_o, %r_t, 8192; add.u64 %rd_a, %rd_q, %rd_o;
    mul.wide.u32 %rd_o, %r_qh, 512; add.u64 %rd_a, %rd_a, %rd_o;
    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.ca.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_a];
    mul.f32 %f_q0, %f_q0, 0f3DB504F3;
    mul.f32 %f_q1, %f_q1, 0f3DB504F3;
    mul.f32 %f_q2, %f_q2, 0f3DB504F3;
    mul.f32 %f_q3, %f_q3, 0f3DB504F3;

    mov.f32 %f_m, 0fFF7FFFFF;
    mov.f32 %f_l, 0f00000000;
    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;
    mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;

    setp.gt.u32 %p_sw, %r_clen, 2040;
    sub.u32 %r_start, %r_clen, 2040;
    selp.u32 %r_start, %r_start, 0, %p_sw;

    mul.wide.u32 %rd_o, %r_kvh, 256; add.u64 %rd_ck, %rd_ck, %rd_o; add.u64 %rd_cv, %rd_cv, %rd_o;
    add.u64 %rd_bk, %rd_bk, %rd_o; add.u64 %rd_bv, %rd_bv, %rd_o;
    mul.wide.u32 %rd_o, %r_lane, 8; add.u64 %rd_ck, %rd_ck, %rd_o; add.u64 %rd_cv, %rd_cv, %rd_o;
    add.u64 %rd_bk, %rd_bk, %rd_o; add.u64 %rd_bv, %rd_bv, %rd_o;

    // Warp wid handles k = start + wid, start + wid + 8, ... (< clen)
    add.u32 %r_k, %r_start, %r_wid;
    mul.wide.u32 %rd_o, %r_k, 512;
    add.u64 %rd_kp, %rd_ck, %rd_o;
    add.u64 %rd_vp, %rd_cv, %rd_o;
    setp.lt.u32 %p_lp, %r_k, %r_clen;
    @!%p_lp bra $L_attn_blk;

$L_attn_ctx:
    ld.global.ca.v2.u32 {%r_k01, %r_k23}, [%rd_kp];
    ld.global.ca.v2.u32 {%r_v01, %r_v23}, [%rd_vp];
    mov.b32 {%rh_0, %rh_1}, %r_k01; mov.b32 {%rh_2, %rh_3}, %r_k23;
    cvt.f32.f16 %f_k0, %rh_0; cvt.f32.f16 %f_k1, %rh_1; cvt.f32.f16 %f_k2, %rh_2; cvt.f32.f16 %f_k3, %rh_3;
    mul.f32 %f_dot, %f_q0, %f_k0;
    fma.rn.f32 %f_dot, %f_q1, %f_k1, %f_dot;
    fma.rn.f32 %f_dot, %f_q2, %f_k2, %f_dot;
    fma.rn.f32 %f_dot, %f_q3, %f_k3, %f_dot;
    shfl.sync.bfly.b32 %f_sh, %f_dot, 16, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_dot,  8, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_dot,  4, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_dot,  2, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_dot,  1, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;

    max.f32 %f_nm, %f_m, %f_dot;
    sub.f32 %f_a, %f_m, %f_nm; mul.f32 %f_a, %f_a, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_a, %f_a;
    sub.f32 %f_p, %f_dot, %f_nm; mul.f32 %f_p, %f_p, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_p, %f_p;
    fma.rn.f32 %f_l, %f_l, %f_a, %f_p;
    mov.f32 %f_m, %f_nm;

    mov.b32 {%rh_0, %rh_1}, %r_v01; mov.b32 {%rh_2, %rh_3}, %r_v23;
    cvt.f32.f16 %f_v0, %rh_0; cvt.f32.f16 %f_v1, %rh_1; cvt.f32.f16 %f_v2, %rh_2; cvt.f32.f16 %f_v3, %rh_3;
    mul.f32 %f_acc0, %f_acc0, %f_a; fma.rn.f32 %f_acc0, %f_p, %f_v0, %f_acc0;
    mul.f32 %f_acc1, %f_acc1, %f_a; fma.rn.f32 %f_acc1, %f_p, %f_v1, %f_acc1;
    mul.f32 %f_acc2, %f_acc2, %f_a; fma.rn.f32 %f_acc2, %f_p, %f_v2, %f_acc2;
    mul.f32 %f_acc3, %f_acc3, %f_a; fma.rn.f32 %f_acc3, %f_p, %f_v3, %f_acc3;

    add.u64 %rd_kp, %rd_kp, 4096; // 8 * 512 B
    add.u64 %rd_vp, %rd_vp, 4096;
    add.u32 %r_k, %r_k, 8;
    setp.lt.u32 %p_lp, %r_k, %r_clen;
    @%p_lp bra $L_attn_ctx;

$L_attn_blk:
    // Each of the 8 warps handles EXACTLY 1 of the 8 draft block KV slots (bi = wid)! Zero loop!
    mul.wide.u32 %rd_o, %r_wid, 512;
    add.u64 %rd_kp, %rd_bk, %rd_o;
    add.u64 %rd_vp, %rd_bv, %rd_o;
    ld.global.ca.v2.u32 {%r_k01, %r_k23}, [%rd_kp];
    ld.global.ca.v2.u32 {%r_v01, %r_v23}, [%rd_vp];
    mov.b32 {%rh_0, %rh_1}, %r_k01; mov.b32 {%rh_2, %rh_3}, %r_k23;
    cvt.f32.f16 %f_k0, %rh_0; cvt.f32.f16 %f_k1, %rh_1; cvt.f32.f16 %f_k2, %rh_2; cvt.f32.f16 %f_k3, %rh_3;
    mul.f32 %f_dot, %f_q0, %f_k0;
    fma.rn.f32 %f_dot, %f_q1, %f_k1, %f_dot;
    fma.rn.f32 %f_dot, %f_q2, %f_k2, %f_dot;
    fma.rn.f32 %f_dot, %f_q3, %f_k3, %f_dot;
    shfl.sync.bfly.b32 %f_sh, %f_dot, 16, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_dot,  8, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_dot,  4, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_dot,  2, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_dot,  1, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;

    max.f32 %f_nm, %f_m, %f_dot;
    sub.f32 %f_a, %f_m, %f_nm; mul.f32 %f_a, %f_a, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_a, %f_a;
    sub.f32 %f_p, %f_dot, %f_nm; mul.f32 %f_p, %f_p, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_p, %f_p;
    fma.rn.f32 %f_l, %f_l, %f_a, %f_p;
    mov.f32 %f_m, %f_nm;

    mov.b32 {%rh_0, %rh_1}, %r_v01; mov.b32 {%rh_2, %rh_3}, %r_v23;
    cvt.f32.f16 %f_v0, %rh_0; cvt.f32.f16 %f_v1, %rh_1; cvt.f32.f16 %f_v2, %rh_2; cvt.f32.f16 %f_v3, %rh_3;
    mul.f32 %f_acc0, %f_acc0, %f_a; fma.rn.f32 %f_acc0, %f_p, %f_v0, %f_acc0;
    mul.f32 %f_acc1, %f_acc1, %f_a; fma.rn.f32 %f_acc1, %f_p, %f_v1, %f_acc1;
    mul.f32 %f_acc2, %f_acc2, %f_a; fma.rn.f32 %f_acc2, %f_p, %f_v2, %f_acc2;
    mul.f32 %f_acc3, %f_acc3, %f_a; fma.rn.f32 %f_acc3, %f_p, %f_v3, %f_acc3;

    // Store warp partial o[wid, lane*4..+3] and (m[wid], l[wid]) into smem (1 SINGLE bar.sync!)
    mov.u64 %rd_sm, smem;
    mul.wide.u32 %rd_o, %r_wid, 512; add.u64 %rd_smo, %rd_sm, %rd_o;
    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_smo, %rd_smo, %rd_o;
    st.shared.v4.f32 [%rd_smo], {%f_acc0, %f_acc1, %f_acc2, %f_acc3};
    setp.eq.u32 %p_l0, %r_lane, 0;
    @!%p_l0 bra $L_df_ml;
    mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    st.shared.f32 [%rd_a+4096], %f_m;
    st.shared.f32 [%rd_a+4128], %f_l;
$L_df_ml:
    bar.sync 0;

    // Threads 0..127 reduce the 8 warps for dim d = tid and write out[t, qh, d] f16!
    setp.lt.u32 %p_lt128, %r_tid, 128;
    @!%p_lt128 bra $L_df_ret;
    ld.shared.f32 %f_gm, [%rd_sm+4096];
""")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{4096+w*4}]; max.f32 %f_gm, %f_gm, %f_t;")
        self.emit("    mov.f32 %f_gl, 0f00000000; mov.f32 %f_go, 0f00000000;")
        self.emit("    mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_od, %rd_sm, %rd_o;")
        for w in range(8):
            self.emit(f"    ld.shared.f32 %f_mw, [%rd_sm+{4096+w*4}]; ld.shared.f32 %f_lw, [%rd_sm+{4128+w*4}]; ld.shared.f32 %f_ow, [%rd_od+{w*512}];")
            self.emit("    sub.f32 %f_d, %f_mw, %f_gm; mul.f32 %f_d, %f_d, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_sc, %f_d;")
            self.emit("    fma.rn.f32 %f_gl, %f_lw, %f_sc, %f_gl; fma.rn.f32 %f_go, %f_ow, %f_sc, %f_go;")
        self.emit("""
    rcp.approx.ftz.f32 %f_inv, %f_gl;
    mul.f32 %f_go, %f_go, %f_inv;
    cvt.rn.f16.f32 %rh_0, %f_go;
    mul.wide.u32 %rd_o, %r_t, 4096; add.u64 %rd_out, %rd_out, %rd_o;
    mul.wide.u32 %rd_o, %r_qh, 256; add.u64 %rd_out, %rd_out, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 2; add.u64 %rd_out, %rd_out, %rd_o;
    st.global.b16 [%rd_out], %rh_0;
$L_df_ret:
    ret;
}
""")

    # 9a. df_topk16_stage1: Grid = (64, 7), Block = 256
    def emit_df_topk16_stage1(self):
        self.emit("""
.visible .entry df_topk16_stage1(
    .param .u64 p_logits,
    .param .u64 p_s1_vals,
    .param .u64 p_s1_ids
) {
    .shared .align 16 .b8 smem[64];
    .reg .pred %p_lp, %p_gt, %p_l0, %p_eq, %p_ti, %p_sw;
    .reg .u32 %r_tid, %r_lane, %r_wid, %r_blk, %r_s, %r_i, %r_end, %r_bi, %r_sh, %r_gi, %r_ti<4>;
    .reg .u64 %rd_log, %rd_sv, %rd_si, %rd_o, %rd_a, %rd_sm;
    .reg .f32 %f_v, %f_bv, %f_sh, %f_gv, %f_tv<4>;

    ld.param.u64 %rd_log, [p_logits];
    ld.param.u64 %rd_sv, [p_s1_vals];
    ld.param.u64 %rd_si, [p_s1_ids];

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wid, %r_tid, 5;
    mov.u32 %r_blk, %ctaid.x;
    mov.u32 %r_s, %ctaid.y;

    mul.wide.u32 %rd_o, %r_s, 993280; add.u64 %rd_log, %rd_log, %rd_o;

    mov.f32 %f_tv0, 0fFF7FFFFF; mov.f32 %f_tv1, 0fFF7FFFFF; mov.f32 %f_tv2, 0fFF7FFFFF; mov.f32 %f_tv3, 0fFF7FFFFF;
    mov.u32 %r_ti0, 0xFFFFFFFF; mov.u32 %r_ti1, 0xFFFFFFFF; mov.u32 %r_ti2, 0xFFFFFFFF; mov.u32 %r_ti3, 0xFFFFFFFF;

    mul.lo.u32 %r_i, %r_blk, 3880;
    add.u32 %r_end, %r_i, 3880;
    add.u32 %r_i, %r_i, %r_tid;

$L_s1_lp:
    setp.lt.u32 %p_lp, %r_i, %r_end;
    @!%p_lp bra $L_s1_done;
    mul.wide.u32 %rd_o, %r_i, 4; add.u64 %rd_a, %rd_log, %rd_o;
    ld.global.f32 %f_v, [%rd_a];

    setp.gt.f32 %p_gt, %f_v, %f_tv3;
    @!%p_gt bra $L_s1_next;
    mov.f32 %f_tv3, %f_v; mov.u32 %r_ti3, %r_i;
    setp.gt.f32 %p_gt, %f_tv3, %f_tv2;
    @!%p_gt bra $L_s1_next;
    mov.f32 %f_bv, %f_tv2; mov.u32 %r_bi, %r_ti2;
    mov.f32 %f_tv2, %f_tv3; mov.u32 %r_ti2, %r_ti3;
    mov.f32 %f_tv3, %f_bv; mov.u32 %r_ti3, %r_bi;
    setp.gt.f32 %p_gt, %f_tv2, %f_tv1;
    @!%p_gt bra $L_s1_next;
    mov.f32 %f_bv, %f_tv1; mov.u32 %r_bi, %r_ti1;
    mov.f32 %f_tv1, %f_tv2; mov.u32 %r_ti1, %r_ti2;
    mov.f32 %f_tv2, %f_bv; mov.u32 %r_ti2, %r_bi;
    setp.gt.f32 %p_gt, %f_tv1, %f_tv0;
    @!%p_gt bra $L_s1_next;
    mov.f32 %f_bv, %f_tv0; mov.u32 %r_bi, %r_ti0;
    mov.f32 %f_tv0, %f_tv1; mov.u32 %r_ti0, %r_ti1;
    mov.f32 %f_tv1, %f_bv; mov.u32 %r_ti1, %r_bi;

$L_s1_next:
    add.u32 %r_i, %r_i, 256;
    bra $L_s1_lp;

$L_s1_done:
    mul.wide.u32 %rd_o, %r_s, 4096; add.u64 %rd_sv, %rd_sv, %rd_o; add.u64 %rd_si, %rd_si, %rd_o;
    mul.wide.u32 %rd_o, %r_blk, 64; add.u64 %rd_sv, %rd_sv, %rd_o; add.u64 %rd_si, %rd_si, %rd_o;
""")
        for k in range(16):
            lw = self.lbl(f"s1w_{k}")
            le = self.lbl(f"s1e_{k}")
            self.emit("    mov.f32 %f_bv, %f_tv0; mov.u32 %r_bi, %r_ti0;")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_bv, {off}, 31, 0xffffffff;")
                self.emit(f"    shfl.sync.bfly.b32 %r_sh, %r_bi, {off}, 31, 0xffffffff;")
                self.emit("    setp.gt.f32 %p_gt, %f_sh, %f_bv; setp.eq.f32 %p_ti, %f_sh, %f_bv; setp.lt.and.u32 %p_ti, %r_sh, %r_bi, %p_ti; or.pred %p_sw, %p_gt, %p_ti;")
                self.emit("    selp.f32 %f_bv, %f_sh, %f_bv, %p_sw; selp.u32 %r_bi, %r_sh, %r_bi, %p_sw;")
            self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {lw};")
            self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;")
            self.emit("    st.shared.f32 [%rd_sm], %f_bv; st.shared.u32 [%rd_sm+32], %r_bi;")
            self.emit(f"{lw}: bar.sync 0;")
            self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_gv, [%rd_sm]; ld.shared.u32 %r_gi, [%rd_sm+32];")
            for w in range(1, 8):
                self.emit(f"    ld.shared.f32 %f_sh, [%rd_sm+{w*4}]; ld.shared.u32 %r_sh, [%rd_sm+{32+w*4}];")
                self.emit("    setp.gt.f32 %p_gt, %f_sh, %f_gv; setp.eq.f32 %p_ti, %f_sh, %f_gv; setp.lt.and.u32 %p_ti, %r_sh, %r_gi, %p_ti; or.pred %p_sw, %p_gt, %p_ti;")
                self.emit("    selp.f32 %f_gv, %f_sh, %f_gv, %p_sw; selp.u32 %r_gi, %r_sh, %r_gi, %p_sw;")
            self.emit("    bar.sync 0;")
            self.emit(f"    setp.eq.u32 %p_eq, %r_tid, 0; @!%p_eq bra {le};")
            self.emit(f"    st.global.f32 [%rd_sv+{k*4}], %f_gv; st.global.u32 [%rd_si+{k*4}], %r_gi;")
            self.emit(f"{le}:")
            self.emit("    setp.eq.u32 %p_eq, %r_ti0, %r_gi;")
            self.emit("    @%p_eq mov.f32 %f_tv0, %f_tv1; @%p_eq mov.u32 %r_ti0, %r_ti1;")
            self.emit("    @%p_eq mov.f32 %f_tv1, %f_tv2; @%p_eq mov.u32 %r_ti1, %r_ti2;")
            self.emit("    @%p_eq mov.f32 %f_tv2, %f_tv3; @%p_eq mov.u32 %r_ti2, %r_ti3;")
            self.emit("    @%p_eq mov.f32 %f_tv3, 0fFF7FFFFF; @%p_eq mov.u32 %r_ti3, 0xFFFFFFFF;")
        self.emit("    ret;\n}\n")

    # 9b. df_topk16_stage2: Grid = (7, 1), Block = 256
    def emit_df_topk16_stage2(self):
        self.emit("""
.visible .entry df_topk16_stage2(
    .param .u64 p_s1_vals,
    .param .u64 p_s1_ids,
    .param .u64 p_cand_vals,
    .param .u64 p_cand_ids
) {
    .shared .align 16 .b8 smem[64];
    .reg .pred %p_gt, %p_l0, %p_eq, %p_ti, %p_sw;
    .reg .u32 %r_tid, %r_lane, %r_wid, %r_s, %r_bi, %r_sh, %r_gi, %r_ti<4>;
    .reg .u64 %rd_sv, %rd_si, %rd_cv, %rd_ci, %rd_o, %rd_sm;
    .reg .f32 %f_bv, %f_sh, %f_gv, %f_tv<4>;

    ld.param.u64 %rd_sv, [p_s1_vals];
    ld.param.u64 %rd_si, [p_s1_ids];
    ld.param.u64 %rd_cv, [p_cand_vals];
    ld.param.u64 %rd_ci, [p_cand_ids];

    mov.u32 %r_tid, %tid.x;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wid, %r_tid, 5;
    mov.u32 %r_s, %ctaid.x;

    mul.wide.u32 %rd_o, %r_s, 4096; add.u64 %rd_sv, %rd_sv, %rd_o; add.u64 %rd_si, %rd_si, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 16; add.u64 %rd_sv, %rd_sv, %rd_o; add.u64 %rd_si, %rd_si, %rd_o;
    ld.global.f32 %f_tv0, [%rd_sv];    ld.global.u32 %r_ti0, [%rd_si];
    ld.global.f32 %f_tv1, [%rd_sv+4];  ld.global.u32 %r_ti1, [%rd_si+4];
    ld.global.f32 %f_tv2, [%rd_sv+8];  ld.global.u32 %r_ti2, [%rd_si+8];
    ld.global.f32 %f_tv3, [%rd_sv+12]; ld.global.u32 %r_ti3, [%rd_si+12];

    mul.wide.u32 %rd_o, %r_s, 64; add.u64 %rd_cv, %rd_cv, %rd_o; add.u64 %rd_ci, %rd_ci, %rd_o;
""")
        for k in range(16):
            lw = self.lbl(f"s2w_{k}")
            le = self.lbl(f"s2e_{k}")
            self.emit("    mov.f32 %f_bv, %f_tv0; mov.u32 %r_bi, %r_ti0;")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_bv, {off}, 31, 0xffffffff;")
                self.emit(f"    shfl.sync.bfly.b32 %r_sh, %r_bi, {off}, 31, 0xffffffff;")
                self.emit("    setp.gt.f32 %p_gt, %f_sh, %f_bv; setp.eq.f32 %p_ti, %f_sh, %f_bv; setp.lt.and.u32 %p_ti, %r_sh, %r_bi, %p_ti; or.pred %p_sw, %p_gt, %p_ti;")
                self.emit("    selp.f32 %f_bv, %f_sh, %f_bv, %p_sw; selp.u32 %r_bi, %r_sh, %r_bi, %p_sw;")
            self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {lw};")
            self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;")
            self.emit("    st.shared.f32 [%rd_sm], %f_bv; st.shared.u32 [%rd_sm+32], %r_bi;")
            self.emit(f"{lw}: bar.sync 0;")
            self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_gv, [%rd_sm]; ld.shared.u32 %r_gi, [%rd_sm+32];")
            for w in range(1, 8):
                self.emit(f"    ld.shared.f32 %f_sh, [%rd_sm+{w*4}]; ld.shared.u32 %r_sh, [%rd_sm+{32+w*4}];")
                self.emit("    setp.gt.f32 %p_gt, %f_sh, %f_gv; setp.eq.f32 %p_ti, %f_sh, %f_gv; setp.lt.and.u32 %p_ti, %r_sh, %r_gi, %p_ti; or.pred %p_sw, %p_gt, %p_ti;")
                self.emit("    selp.f32 %f_gv, %f_sh, %f_gv, %p_sw; selp.u32 %r_gi, %r_sh, %r_gi, %p_sw;")
            self.emit("    bar.sync 0;")
            self.emit(f"    setp.eq.u32 %p_eq, %r_tid, 0; @!%p_eq bra {le};")
            self.emit(f"    st.global.f32 [%rd_cv+{k*4}], %f_gv; st.global.u32 [%rd_ci+{k*4}], %r_gi;")
            self.emit(f"{le}:")
            self.emit("    setp.eq.u32 %p_eq, %r_ti0, %r_gi;")
            self.emit("    @%p_eq mov.f32 %f_tv0, %f_tv1; @%p_eq mov.u32 %r_ti0, %r_ti1;")
            self.emit("    @%p_eq mov.f32 %f_tv1, %f_tv2; @%p_eq mov.u32 %r_ti1, %r_ti2;")
            self.emit("    @%p_eq mov.f32 %f_tv2, %f_tv3; @%p_eq mov.u32 %r_ti2, %r_ti3;")
            self.emit("    @%p_eq mov.f32 %f_tv3, 0fFF7FFFFF; @%p_eq mov.u32 %r_ti3, 0xFFFFFFFF;")
        self.emit("    ret;\n}\n")

    # 9b2. df_rescore_topk16_exact: exact 4+4 FP32 rescore of the 16 candidate rows per position,
    #      re-sorted descending with lowest token ID tie-break.
    # Grid = (M, 1), Block = (256, 1) (also supports any multiple-of-32 block size: 32/64/128/256).
    def emit_df_rescore_topk16_exact(self):
        self.emit("""
.visible .entry df_rescore_topk16_exact(
    .param .u64 p_Lo4,
    .param .u64 p_S,
    .param .u64 p_X,
    .param .u64 p_SumX,
    .param .u64 p_Approx,
    .param .u64 p_TopkIds,
    .param .u64 p_TopkVals,
    .param .u32 p_M
) {
    // smem: X[2048] f16 (4096 B) + SumX[16] f32 (64 B) + vals[16] f32 (64 B) + ids[16] u32 (64 B) = 4288 B
    .shared .align 16 .b8 smem[4288];
    .reg .pred %p_oob, %p_lp, %p_ok, %p_ap, %p_t4, %p_t0, %p_gt, %p_eq, %p_sw, %p_in;
    .reg .b16 %rh_0, %rh_1;
    .reg .b32 %r_tid, %r_ntid, %r_wid, %r_lane, %r_nw, %r_m, %r_M, %r_i, %r_w, %r_cand, %r_t4, %r_lg;
    .reg .b32 %r_tok, %r_stok, %r_rnt, %r_rg, %r_la, %r_kt, %r_l<4>, %r_rx, %r_rs, %r_c0, %r_c1, %r_tmp;
    .reg .b32 %r_si, %r_sj, %r_ki, %r_idj;
    .reg .u64 %rd_L4, %rd_S, %rd_X, %rd_SX, %rd_Ap, %rd_TI, %rd_TV, %rd_o, %rd_a, %rd_sm, %rd_lp, %rd_sp, %rd_xp;
    .reg .f32 %f_tot, %f_gs, %f_rs, %f_sx, %f_w0, %f_w1, %f_x0, %f_x1, %f_sh, %f_ap, %f_ex, %f_kv, %f_vj;

    ld.param.u64 %rd_L4, [p_Lo4];
    ld.param.u64 %rd_S, [p_S];
    ld.param.u64 %rd_X, [p_X];
    ld.param.u64 %rd_SX, [p_SumX];
    ld.param.u64 %rd_Ap, [p_Approx];
    ld.param.u64 %rd_TI, [p_TopkIds];
    ld.param.u64 %rd_TV, [p_TopkVals];
    ld.param.u32 %r_M, [p_M];

    mov.u32 %r_m, %ctaid.x;
    setp.ge.u32 %p_oob, %r_m, %r_M;
    @%p_oob bra $L_rs_ret;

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
$L_rs_lx:
    setp.ge.u32 %p_lp, %r_i, 1024;
    @%p_lp bra $L_rs_lsx;
    mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_lp, %rd_a, %rd_o; ld.global.ca.u32 %r_tmp, [%rd_lp];
    add.u64 %rd_xp, %rd_sm, %rd_o; st.shared.u32 [%rd_xp], %r_tmp;
    add.u32 %r_i, %r_i, %r_ntid;
    bra $L_rs_lx;

$L_rs_lsx:
    setp.lt.u32 %p_lp, %r_tid, 16;
    @!%p_lp bra $L_rs_sxd;
    mul.wide.u32 %rd_o, %r_m, 64; add.u64 %rd_a, %rd_SX, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.ca.f32 %f_sx, [%rd_a];
    add.u64 %rd_xp, %rd_sm, %rd_o; st.shared.f32 [%rd_xp+4096], %f_sx;
$L_rs_sxd:
    bar.sync 0;

    // Score 16 candidates: 8 per warp (4 lanes = tid4 0..3 per candidate), warp-uniform loop over w=0..1
    setp.ne.u64 %p_ap, %rd_Ap, 0;
    setp.eq.u32 %p_t4, %r_t4, 0;
    mov.u32 %r_w, %r_wid;
$L_rs_wl:
    setp.ge.u32 %p_lp, %r_w, 2;
    @%p_lp bra $L_rs_wd;
    shl.b32 %r_cand, %r_w, 3; add.u32 %r_cand, %r_cand, %r_lg;
    mad.lo.u32 %r_i, %r_m, 16, %r_cand; mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_a, %rd_TI, %rd_o; ld.global.ca.u32 %r_tok, [%rd_a];
    setp.lt.u32 %p_ok, %r_tok, 248320;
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
$L_rs_kl:
    ld.global.ca.v4.u32 {%r_l0, %r_l1, %r_l2, %r_l3}, [%rd_lp];
    ld.global.ca.u16 %r_rs, [%rd_sp]; shl.b32 %r_rs, %r_rs, 16; mov.b32 %f_rs, %r_rs;
    mov.f32 %f_gs, 0f00000000;
""")
        for p in range(4):
            for q, sh in enumerate((0, 4, 8, 12)):
                xoff = p * 64 + q * 16
                self.emit(f"    ld.shared.u32 %r_rx, [%rd_xp+{xoff}];")
                if sh == 0:
                    self.emit(f"    and.b32 %r_c0, %r_l{p}, 0xF; shr.u32 %r_c1, %r_l{p}, 16; and.b32 %r_c1, %r_c1, 0xF;")
                else:
                    self.emit(f"    shr.u32 %r_c0, %r_l{p}, {sh}; and.b32 %r_c0, %r_c0, 0xF; shr.u32 %r_c1, %r_l{p}, {sh+16}; and.b32 %r_c1, %r_c1, 0xF;")
                self.emit("    cvt.rn.f32.u32 %f_w0, %r_c0; cvt.rn.f32.u32 %f_w1, %r_c1;")
                self.emit("    mov.b32 {%rh_0, %rh_1}, %r_rx; cvt.f32.f16 %f_x0, %rh_0; cvt.f32.f16 %f_x1, %rh_1;")
                self.emit("    fma.rn.f32 %f_gs, %f_w0, %f_x0, %f_gs; fma.rn.f32 %f_gs, %f_w1, %f_x1, %f_gs;")
        self.emit("""    shfl.sync.bfly.b32 %f_sh, %f_gs, 2, 31, 0xffffffff; add.f32 %f_gs, %f_gs, %f_sh;
    shfl.sync.bfly.b32 %f_sh, %f_gs, 1, 31, 0xffffffff; add.f32 %f_gs, %f_gs, %f_sh;
    mul.wide.u32 %rd_o, %r_kt, 4; add.u64 %rd_a, %rd_sm, %rd_o; ld.shared.f32 %f_sx, [%rd_a+4096];
    fma.rn.f32 %f_gs, %f_sx, 0fC0F00000, %f_gs; // -7.5f * SumX[m, kt]
    fma.rn.f32 %f_tot, %f_gs, %f_rs, %f_tot;
    add.u64 %rd_lp, %rd_lp, 512; add.u64 %rd_sp, %rd_sp, 16; add.u64 %rd_xp, %rd_xp, 256;
    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_lp, %r_kt, 16; @%p_lp bra $L_rs_kl;

    @!%p_t4 bra $L_rs_wn;
    and.pred %p_sw, %p_ap, %p_ok;
    @%p_sw bra $L_rs_g_ap;
    mad.lo.u32 %r_i, %r_m, 16, %r_cand; mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_a, %rd_TV, %rd_o; ld.global.ca.f32 %f_ap, [%rd_a];
    bra $L_rs_g_dn;
$L_rs_g_ap:
    mul.wide.u32 %rd_o, %r_m, 993280; add.u64 %rd_a, %rd_Ap, %rd_o;
    mul.wide.u32 %rd_o, %r_stok, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.ca.f32 %f_ap, [%rd_a];
$L_rs_g_dn:
    add.f32 %f_ex, %f_ap, %f_tot;
    selp.f32 %f_ex, %f_ex, 0fFF7FFFFF, %p_ok;
    mul.wide.u32 %rd_o, %r_cand, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    st.shared.f32 [%rd_a+4160], %f_ex;
    st.shared.u32 [%rd_a+4224], %r_tok;
$L_rs_wn:
    add.u32 %r_w, %r_w, %r_nw;
    bra $L_rs_wl;

$L_rs_wd:
    bar.sync 0;

    // Insertion sort 16 items descending by val, ties broken by lowest token ID
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra $L_rs_st;
    mov.u32 %r_si, 1;
$L_rs_so:
    mul.wide.u32 %rd_o, %r_si, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    ld.shared.f32 %f_kv, [%rd_a+4160]; ld.shared.u32 %r_ki, [%rd_a+4224];
    mov.u32 %r_sj, %r_si;
$L_rs_si:
    setp.eq.u32 %p_in, %r_sj, 0; @%p_in bra $L_rs_sp;
    sub.u32 %r_tmp, %r_sj, 1;
    mul.wide.u32 %rd_o, %r_tmp, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    ld.shared.f32 %f_vj, [%rd_a+4160]; ld.shared.u32 %r_idj, [%rd_a+4224];
    // Move j-1 right if (kv > vj) || (kv == vj && ki < idj)
    setp.gt.f32 %p_gt, %f_kv, %f_vj;
    setp.eq.f32 %p_eq, %f_kv, %f_vj;
    setp.lt.and.u32 %p_eq, %r_ki, %r_idj, %p_eq;
    or.pred %p_sw, %p_gt, %p_eq;
    @!%p_sw bra $L_rs_sp;
    st.shared.f32 [%rd_a+4164], %f_vj; st.shared.u32 [%rd_a+4228], %r_idj;
    mov.u32 %r_sj, %r_tmp;
    bra $L_rs_si;
$L_rs_sp:
    mul.wide.u32 %rd_o, %r_sj, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    st.shared.f32 [%rd_a+4160], %f_kv; st.shared.u32 [%rd_a+4224], %r_ki;
    add.u32 %r_si, %r_si, 1; setp.lt.u32 %p_lp, %r_si, 16; @%p_lp bra $L_rs_so;

$L_rs_st:
    bar.sync 0;
    setp.lt.u32 %p_lp, %r_tid, 16;
    @!%p_lp bra $L_rs_ret;
    mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_a, %rd_sm, %rd_o;
    ld.shared.f32 %f_ex, [%rd_a+4160]; ld.shared.u32 %r_tok, [%rd_a+4224];
    mad.lo.u32 %r_i, %r_m, 16, %r_tid; mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_a, %rd_TV, %rd_o; st.global.f32 [%rd_a], %f_ex;
    add.u64 %rd_a, %rd_TI, %rd_o; st.global.u32 [%rd_a], %r_tok;
$L_rs_ret:
    ret;
}
""")

    # 9c. df_candidate_select: Grid = (1, 1), Block = 256 (coalesced v4.u32 reads of sel_proj [256, 2048]!)
    def emit_df_candidate_select(self):
        self.emit("""
.visible .entry df_candidate_select(
    .param .u64 p_hid_f16,
    .param .u64 p_sel_proj,
    .param .u64 p_sel_pred,
    .param .u64 p_sel_succ,
    .param .u64 p_cand_vals,
    .param .u64 p_cand_ids,
    .param .u64 p_anchor_ptr,
    .param .u64 p_out_toks
) {
    // smem: hid[7, 2048] f16 (28672 B) + hp[7, 256] f32 (7168 B) = 35840 B (reuses [0..31] in phase 2!)
    .shared .align 16 .b8 smem[35840];
    .reg .pred %p_lp, %p_ri, %p_l0, %p_gt, %p_eq, %p_sw, %p_t0;
    .reg .b16 %rs_bf, %rh_0, %rh_1;
    .reg .b32 %r_r, %r_lane, %r_wid, %r_ri, %r_row, %r_jb, %r_c, %r_prev, %r_cid, %r_best, %r_bf;
    .reg .b32 %r_w<4>, %r_x<4>;
    .reg .u64 %rd_hid, %rd_proj, %rd_pred, %rd_succ, %rd_cv, %rd_ci, %rd_anc, %rd_out, %rd_a, %rd_p, %rd_o, %rd_sm, %rd_xh;
    .reg .f32 %f_hp<7>, %f_w<8>, %f_h0, %f_h1, %f_pr, %f_ctx, %f_su, %f_dot, %f_sh, %f_t, %f_ul, %f_sc, %f_best;

    ld.param.u64 %rd_hid, [p_hid_f16];
    ld.param.u64 %rd_proj, [p_sel_proj];
    ld.param.u64 %rd_pred, [p_sel_pred];
    ld.param.u64 %rd_succ, [p_sel_succ];
    ld.param.u64 %rd_cv, [p_cand_vals];
    ld.param.u64 %rd_ci, [p_cand_ids];
    ld.param.u64 %rd_anc, [p_anchor_ptr];
    ld.param.u64 %rd_out, [p_out_toks];

    mov.u32 %r_r, %tid.x;
    and.b32 %r_lane, %r_r, 31;
    shr.u32 %r_wid, %r_r, 5;
    setp.eq.u32 %p_t0, %r_r, 0;
    setp.eq.u32 %p_l0, %r_lane, 0;
    mov.u64 %rd_sm, smem;

    // Stage hid_f16[0..6, 0..2047] into smem[0..28671] (256 threads x 16 B = 4096 B per slot, 100% coalesced!)
    mul.wide.u32 %rd_o, %r_r, 16;
    add.u64 %rd_a, %rd_hid, %rd_o;
    add.u64 %rd_xh, %rd_sm, %rd_o;
""")
        for s in range(7):
            self.emit(f"    ld.global.ca.v4.u32 {{%r_x0,%r_x1,%r_x2,%r_x3}}, [%rd_a+{s*4096}];")
            self.emit(f"    st.shared.v4.u32 [%rd_xh+{s*4096}], {{%r_x0,%r_x1,%r_x2,%r_x3}};")
        self.emit("""    bar.sync 0;

    // Phase 1: Each warp computes 32 rows of sel_proj[256, 2048] @ hid[7, 2048]^T with contiguous v4.u32 loads across lanes!
    mov.u32 %r_ri, 0;
$L_cs_ri:
    mad.lo.u32 %r_row, %r_wid, 32, %r_ri;
    mul.wide.u32 %rd_o, %r_row, 4096; add.u64 %rd_p, %rd_proj, %rd_o;
    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_p, %rd_p, %rd_o; add.u64 %rd_xh, %rd_sm, %rd_o;
    mov.f32 %f_hp0, 0f00000000; mov.f32 %f_hp1, 0f00000000; mov.f32 %f_hp2, 0f00000000;
    mov.f32 %f_hp3, 0f00000000; mov.f32 %f_hp4, 0f00000000; mov.f32 %f_hp5, 0f00000000; mov.f32 %f_hp6, 0f00000000;
    mov.u32 %r_jb, 0;
$L_cs_jb:
    ld.global.ca.v4.u32 {%r_w0,%r_w1,%r_w2,%r_w3}, [%rd_p];
""")
        for k in range(4):
            self.emit(f"    shl.b32 %r_bf, %r_w{k}, 16; mov.b32 %f_w{2*k}, %r_bf; and.b32 %r_bf, %r_w{k}, 0xFFFF0000; mov.b32 %f_w{2*k+1}, %r_bf;")
        for s in range(7):
            self.emit(f"    ld.shared.v4.u32 {{%r_x0,%r_x1,%r_x2,%r_x3}}, [%rd_xh+{s*4096}];")
            for k in range(4):
                self.emit(f"    mov.b32 {{%rh_0,%rh_1}}, %r_x{k}; cvt.f32.f16 %f_h0, %rh_0; cvt.f32.f16 %f_h1, %rh_1;")
                self.emit(f"    fma.rn.f32 %f_hp{s}, %f_h0, %f_w{2*k}, %f_hp{s}; fma.rn.f32 %f_hp{s}, %f_h1, %f_w{2*k+1}, %f_hp{s};")
        self.emit("    add.u64 %rd_p, %rd_p, 512; add.u64 %rd_xh, %rd_xh, 512;")
        self.emit("    add.u32 %r_jb, %r_jb, 1; setp.lt.u32 %p_lp, %r_jb, 8; @%p_lp bra $L_cs_jb;")
        for s in range(7):
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_hp{s}, {off}, 31, 0xffffffff; add.f32 %f_hp{s}, %f_hp{s}, %f_sh;")
        self.emit("    @!%p_l0 bra $L_cs_rn;")
        self.emit("    mul.wide.u32 %rd_o, %r_row, 4; add.u64 %rd_a, %rd_sm, %rd_o;")
        for s in range(7):
            self.emit(f"    st.shared.f32 [%rd_a+{28672 + s*1024}], %f_hp{s};")
        self.emit("""$L_cs_rn:
    add.u32 %r_ri, %r_ri, 1; setp.lt.u32 %p_ri, %r_ri, 32; @%p_ri bra $L_cs_ri;
    bar.sync 0;

    // Phase 2: Thread r owns state_rank r in 0..255
    mul.wide.u32 %rd_o, %r_r, 4; add.u64 %rd_a, %rd_sm, %rd_o;
""")
        for s in range(7):
            self.emit(f"    ld.shared.f32 %f_hp{s}, [%rd_a+{28672 + s*1024}];")
        self.emit("    bar.sync 0;\n    ld.global.u32 %r_prev, [%rd_anc];")
        for s in range(7):
            lp_c = self.lbl(f"csc_{s}")
            ls_w = self.lbl(f"csw_{s}")
            self.emit("    mul.wide.u32 %rd_o, %r_prev, 512; add.u64 %rd_a, %rd_pred, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_r, 2; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    ld.global.u16 %rs_bf, [%rd_a]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_pr, %r_bf;")
            self.emit(f"    mul.f32 %f_ctx, %f_pr, %f_hp{s};")
            self.emit("    mov.f32 %f_best, 0fFF7FFFFF; mov.u32 %r_best, 0xFFFFFFFF;")
            self.emit("    mov.u32 %r_c, 0;")
            self.emit(f"{lp_c}:")
            self.emit(f"    mul.wide.u32 %rd_o, %r_c, 4; add.u64 %rd_a, %rd_ci, %rd_o; ld.global.u32 %r_cid, [%rd_a+{s*64}];")
            self.emit(f"    add.u64 %rd_a, %rd_cv, %rd_o; ld.global.f32 %f_ul, [%rd_a+{s*64}];")
            self.emit("    mul.wide.u32 %rd_o, %r_cid, 512; add.u64 %rd_a, %rd_succ, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_r, 2; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    ld.global.u16 %rs_bf, [%rd_a]; cvt.u32.u16 %r_bf, %rs_bf; shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_su, %r_bf;")
            self.emit("    mul.f32 %f_dot, %f_ctx, %f_su;")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_dot, {off}, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;")
            self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {ls_w};")
            self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_o, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_o;")
            self.emit("    st.shared.f32 [%rd_sm], %f_dot;")
            self.emit(f"{ls_w}: bar.sync 0;")
            self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_dot, [%rd_sm];")
            for w in range(1, 8):
                self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_dot, %f_dot, %f_t;")
            self.emit("    bar.sync 0;")
            self.emit("    add.f32 %f_sc, %f_ul, %f_dot;")
            self.emit("    setp.gt.f32 %p_gt, %f_sc, %f_best; setp.eq.f32 %p_eq, %f_sc, %f_best; setp.lt.and.u32 %p_eq, %r_cid, %r_best, %p_eq; or.pred %p_sw, %p_gt, %p_eq;")
            self.emit("    selp.f32 %f_best, %f_sc, %f_best, %p_sw; selp.u32 %r_best, %r_cid, %r_best, %p_sw;")
            self.emit("    add.u32 %r_c, %r_c, 1; setp.lt.u32 %p_lp, %r_c, 16;")
            self.emit(f"    @%p_lp bra {lp_c};")
            self.emit("    mov.u32 %r_prev, %r_best;")
            self.emit(f"    @%p_t0 st.global.u32 [%rd_out+{s*4}], %r_best;")
        self.emit("    ret;\n}\n")

    # 10. qsa_flash_gqa8_batch: GQA-8 shared-KV attention for M >= 24 (copy_bench / prefill!)
    # Grid = (2, M), Block = 256 (8 warps = 8 Q heads sharing 1 KV head -> 8x less KV DRAM traffic, 0 SMEM, 0 bar.sync!)
    def emit_qsa_flash_gqa8_batch(self):
        self.emit("""
.visible .entry qsa_flash_gqa8_batch(
    .param .u64 p_Q,
    .param .u64 p_Gate,
    .param .u64 p_KCache,
    .param .u64 p_VCache,
    .param .u64 p_PosPtr,
    .param .u64 p_OutF16,
    .param .u64 p_ZeroBO
) {
    .reg .pred %p_lp, %p_k0;
    .reg .f16 %rh_a, %rh_b;
    .reg .u32 %r_tid, %r_wid, %r_lane, %r_kvh, %r_qh, %r_m, %r_pos0, %r_slen, %r_s, %r_qhb;
    .reg .u32 %r_k<4>, %r_v<4>, %r_o<4>;
    .reg .u64 %rd_Q, %rd_G, %rd_KC, %rd_VC, %rd_PP, %rd_Out, %rd_ZB, %rd_qp, %rd_gp, %rd_kp, %rd_vp, %rd_op, %rd_zp, %rd_o;
    .reg .f32 %f_q<8>, %f_o<8>, %f_g<8>, %f_a, %f_b, %f_dot, %f_sh, %f_m, %f_mn, %f_l, %f_dm, %f_dp, %f_al, %f_p, %f_invl, %f_sg;

    ld.param.u64 %rd_Q, [p_Q];
    ld.param.u64 %rd_G, [p_Gate];
    ld.param.u64 %rd_KC, [p_KCache];
    ld.param.u64 %rd_VC, [p_VCache];
    ld.param.u64 %rd_PP, [p_PosPtr];
    ld.param.u64 %rd_Out, [p_OutF16];
    ld.param.u64 %rd_ZB, [p_ZeroBO];

    ld.global.ca.u32 %r_pos0, [%rd_PP];
    mov.u32 %r_kvh, %ctaid.x;
    mov.u32 %r_m, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_wid, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_qh, %r_kvh, 3; add.u32 %r_qh, %r_qh, %r_wid;
    add.u32 %r_slen, %r_pos0, %r_m; add.u32 %r_slen, %r_slen, 1;

    // Q[m, qh, lane*8..lane*8+7] (16 heads * 256 f32 = 16384 B/row, 1024 B/head)
    mad.lo.u32 %r_qhb, %r_m, 16, %r_qh;
    mul.wide.u32 %rd_o, %r_qhb, 1024; add.u64 %rd_qp, %rd_Q, %rd_o; add.u64 %rd_gp, %rd_G, %rd_o;
    mul.wide.u32 %rd_o, %r_lane, 32; add.u64 %rd_qp, %rd_qp, %rd_o; add.u64 %rd_gp, %rd_gp, %rd_o;
    ld.global.v4.f32 {%f_q0,%f_q1,%f_q2,%f_q3}, [%rd_qp];
    ld.global.v4.f32 {%f_q4,%f_q5,%f_q6,%f_q7}, [%rd_qp+16];
""")
        for i in range(8):
            self.emit(f"    mul.f32 %f_q{i}, %f_q{i}, 0f3D800000; mov.f32 %f_o{i}, 0f00000000;")
        self.emit("""
    mov.f32 %f_m, 0fFF7FFFFF; mov.f32 %f_l, 0f00000000;
    // K/V[s, kvh, lane*8..lane*8+7]: stride per s = 2*256*2 = 1024 B, per kvh = 512 B, per lane = 16 B
    mul.wide.u32 %rd_o, %r_kvh, 512; add.u64 %rd_kp, %rd_KC, %rd_o; add.u64 %rd_vp, %rd_VC, %rd_o;
    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_kp, %rd_kp, %rd_o; add.u64 %rd_vp, %rd_vp, %rd_o;

    mov.u32 %r_s, 0;
$L_gqa8_lp:
    setp.ge.u32 %p_lp, %r_s, %r_slen;
    @%p_lp bra $L_gqa8_dn;
    ld.global.ca.v4.u32 {%r_k0,%r_k1,%r_k2,%r_k3}, [%rd_kp];
    ld.global.ca.v4.u32 {%r_v0,%r_v1,%r_v2,%r_v3}, [%rd_vp];
    mov.f32 %f_dot, 0f00000000;
""")
        for k in range(4):
            self.emit(f"    mov.b32 {{%rh_a,%rh_b}}, %r_k{k}; cvt.f32.f16 %f_a, %rh_a; cvt.f32.f16 %f_b, %rh_b;")
            self.emit(f"    fma.rn.f32 %f_dot, %f_q{2*k}, %f_a, %f_dot; fma.rn.f32 %f_dot, %f_q{2*k+1}, %f_b, %f_dot;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_dot, {off}, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;")
        self.emit("""
    max.f32 %f_mn, %f_m, %f_dot;
    sub.f32 %f_dm, %f_m, %f_mn; mul.f32 %f_dm, %f_dm, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_al, %f_dm;
    sub.f32 %f_dp, %f_dot, %f_mn; mul.f32 %f_dp, %f_dp, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_p, %f_dp;
    fma.rn.f32 %f_l, %f_l, %f_al, %f_p; mov.f32 %f_m, %f_mn;
""")
        for k in range(4):
            self.emit(f"    mov.b32 {{%rh_a,%rh_b}}, %r_v{k}; cvt.f32.f16 %f_a, %rh_a; cvt.f32.f16 %f_b, %rh_b;")
            self.emit(f"    mul.f32 %f_o{2*k}, %f_o{2*k}, %f_al; fma.rn.f32 %f_o{2*k}, %f_p, %f_a, %f_o{2*k};")
            self.emit(f"    mul.f32 %f_o{2*k+1}, %f_o{2*k+1}, %f_al; fma.rn.f32 %f_o{2*k+1}, %f_p, %f_b, %f_o{2*k+1};")
        self.emit("""
    add.u64 %rd_kp, %rd_kp, 1024;
    add.u64 %rd_vp, %rd_vp, 1024;
    add.u32 %r_s, %r_s, 1;
    bra $L_gqa8_lp;

$L_gqa8_dn:
    rcp.approx.ftz.f32 %f_invl, %f_l;
    ld.global.v4.f32 {%f_g0,%f_g1,%f_g2,%f_g3}, [%rd_gp];
    ld.global.v4.f32 {%f_g4,%f_g5,%f_g6,%f_g7}, [%rd_gp+16];
""")
        for k in range(4):
            for j in (0, 1):
                idx = 2 * k + j
                self.emit(f"    neg.f32 %f_a, %f_g{idx}; mul.f32 %f_a, %f_a, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_a, %f_a; add.f32 %f_a, %f_a, 0f3F800000; rcp.approx.ftz.f32 %f_sg, %f_a;")
                self.emit(f"    mul.f32 %f_b, %f_o{idx}, %f_invl; mul.f32 %f_b, %f_b, %f_sg;")
                self.emit(f"    cvt.rn.f16.f32 {'%rh_a' if j == 0 else '%rh_b'}, %f_b;")
            self.emit(f"    mov.b32 %r_o{k}, {{%rh_a, %rh_b}};")
        self.emit("""
    // Store OutF16[m, qh, lane*8..lane*8+7] (512 B/head, 16 B/lane)
    mul.wide.u32 %rd_o, %r_qhb, 512; add.u64 %rd_op, %rd_Out, %rd_o;
    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_op, %rd_op, %rd_o;
    st.global.v4.u32 [%rd_op], {%r_o0, %r_o1, %r_o2, %r_o3};

    // Zero BlockOut[m, 0..2047] from kvh==0 CTA (256 threads * 8 floats = 2048 floats!)
    setp.ne.u32 %p_k0, %r_kvh, 0;
    @%p_k0 bra $L_gqa8_ret;
    setp.eq.u64 %p_k0, %rd_ZB, 0;
    @%p_k0 bra $L_gqa8_ret;
    mul.wide.u32 %rd_o, %r_m, 8192; add.u64 %rd_zp, %rd_ZB, %rd_o;
    mul.wide.u32 %rd_o, %r_tid, 32; add.u64 %rd_zp, %rd_zp, %rd_o;
    st.global.v4.f32 [%rd_zp], {0f00000000, 0f00000000, 0f00000000, 0f00000000};
    st.global.v4.f32 [%rd_zp+16], {0f00000000, 0f00000000, 0f00000000, 0f00000000};
$L_gqa8_ret:
    ret;
}
""")

    # 11. router_gemv_bf16_v2: 8-row weight-reusing vectorized BF16 router + shared gate!
    # Grid = (257, ceil(M/8)), Block = 32 (1 warp loads W[row, k] ONCE for 8 tokens -> 8x-25x faster!)
    def emit_router_gemv_bf16_v2(self):
        self.emit("""
.visible .entry router_gemv_bf16_v2(
    .param .u64 p_RW,
    .param .u64 p_SGW,
    .param .u64 p_X,
    .param .u64 p_OutR,
    .param .u64 p_OutS,
    .param .u32 p_M
) {
    .reg .pred %p_sh, %p_lp, %p_m<8>, %p_l0;
    .reg .f16 %rh_a, %rh_b;
    .reg .u32 %r_lane, %r_row, %r_m0, %r_M, %r_m, %r_kb, %r_t0, %r_t1;
    .reg .u32 %r_w<4>, %r_x<4>;
    .reg .u64 %rd_RW, %rd_SGW, %rd_X, %rd_OR, %rd_OS, %rd_wp, %rd_xp, %rd_o, %rd_op;
    .reg .f32 %f_w<8>, %f_acc<8>, %f_a, %f_b, %f_sh;

    ld.param.u64 %rd_RW, [p_RW];
    ld.param.u64 %rd_SGW, [p_SGW];
    ld.param.u64 %rd_X, [p_X];
    ld.param.u64 %rd_OR, [p_OutR];
    ld.param.u64 %rd_OS, [p_OutS];
    ld.param.u32 %r_M, [p_M];

    mov.u32 %r_lane, %tid.x;
    mov.u32 %r_row, %ctaid.x;
    mov.u32 %r_m0, %ctaid.y; shl.b32 %r_m0, %r_m0, 3;

    // Weight base: row < 256 -> RW[row, lane*8], row == 256 -> SGW[lane*8]
    setp.eq.u32 %p_sh, %r_row, 256;
    mul.wide.u32 %rd_o, %r_row, 4096; add.u64 %rd_wp, %rd_RW, %rd_o;
    selp.u64 %rd_wp, %rd_SGW, %rd_wp, %p_sh;
    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_wp, %rd_wp, %rd_o;

    // X base for m0: X[m0, lane*8] (stride 2048 f16 = 4096 B/row)
    mul.wide.u32 %rd_o, %r_m0, 4096; add.u64 %rd_xp, %rd_X, %rd_o;
    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_xp, %rd_xp, %rd_o;
""")
        for j in range(8):
            self.emit(f"    add.u32 %r_m, %r_m0, {j}; setp.lt.u32 %p_m{j}, %r_m, %r_M; mov.f32 %f_acc{j}, 0f00000000;")
        self.emit("""
    mov.u32 %r_kb, 0;
$L_rg_k:
    // Load 8 BF16 weights ONCE for all 8 tokens!
    ld.global.ca.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];
""")
        for k in range(4):
            self.emit(f"    and.b32 %r_t0, %r_w{k}, 0xFFFF; shl.b32 %r_t0, %r_t0, 16; mov.b32 %f_w{2*k}, %r_t0;")
            self.emit(f"    and.b32 %r_t1, %r_w{k}, 0xFFFF0000; mov.b32 %f_w{2*k+1}, %r_t1;")
        for j in range(8):
            lsk = self.lbl(f"rg_sk{j}")
            self.emit(f"    @!%p_m{j} bra {lsk};")
            self.emit(f"    ld.global.ca.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_xp+{j*4096}];")
            for k in range(4):
                self.emit(f"    mov.b32 {{%rh_a, %rh_b}}, %r_x{k}; cvt.f32.f16 %f_a, %rh_a; cvt.f32.f16 %f_b, %rh_b;")
                self.emit(f"    fma.rn.f32 %f_acc{j}, %f_a, %f_w{2*k}, %f_acc{j}; fma.rn.f32 %f_acc{j}, %f_b, %f_w{2*k+1}, %f_acc{j};")
            self.emit(f"{lsk}:")
        self.emit("""
    add.u64 %rd_wp, %rd_wp, 512; // 256 bf16 = 512 B
    add.u64 %rd_xp, %rd_xp, 512; // 256 f16 = 512 B
    add.u32 %r_kb, %r_kb, 1;
    setp.lt.u32 %p_lp, %r_kb, 8;
    @%p_lp bra $L_rg_k;

    setp.eq.u32 %p_l0, %r_lane, 0;
""")
        for j in range(8):
            lst = self.lbl(f"rg_st{j}")
            lsh = self.lbl(f"rg_sh{j}")
            self.emit(f"    @!%p_m{j} bra {lst};")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_acc{j}, {off}, 31, 0xffffffff; add.f32 %f_acc{j}, %f_acc{j}, %f_sh;")
            self.emit(f"    @!%p_l0 bra {lst};")
            self.emit(f"    add.u32 %r_m, %r_m0, {j};")
            self.emit(f"    @%p_sh bra {lsh};")
            # RouterLog[m, row] (stride 256*4 = 1024 B)
            self.emit("    mul.wide.u32 %rd_o, %r_m, 1024; add.u64 %rd_op, %rd_OR, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_row, 4; add.u64 %rd_op, %rd_op, %rd_o;")
            self.emit(f"    st.global.f32 [%rd_op], %f_acc{j}; bra {lst};")
            self.emit(f"{lsh}:")
            # fast sigmoid: 1 / (1 + exp(-acc))
            self.emit(f"    neg.f32 %f_a, %f_acc{j}; mul.f32 %f_a, %f_a, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_a, %f_a; add.f32 %f_a, %f_a, 0f3F800000; rcp.approx.ftz.f32 %f_b, %f_a;")
            self.emit("    mul.wide.u32 %rd_o, %r_m, 4; add.u64 %rd_op, %rd_OS, %rd_o;")
            self.emit("    st.global.f32 [%rd_op], %f_b;")
            self.emit(f"{lst}:")
        self.emit("    ret;\n}\n")

    # 12. qsa_flash_mma: Tensor-Core FlashAttention-2 for QSA (16Q/2KV, head_dim=256, causal)
    # Grid = (2, ceil(M/2)), Block = 128 (4 warps split head_dim=256 into 4x64; 1 CTA = 16 queries = 2 tokens x 8 Q heads!)
    def emit_qsa_flash_mma(self):
        self.emit("""
.visible .entry qsa_flash_mma(
    .param .u64 p_Q,
    .param .u64 p_Gate,
    .param .u64 p_KCache,
    .param .u64 p_VCache,
    .param .u64 p_PosPtr,
    .param .u64 p_OutF16,
    .param .u64 p_ZeroBO,
    .param .u32 p_M
) {
    .shared .align 16 .b8 smem[21504];
    .reg .pred %p_lp, %p_v, %p_ok, %p_k0;
    .reg .f16 %rh_0, %rh_1, %rh_2, %rh_3;
    .reg .u32 %r_tid, %r_wid, %r_lane, %r_g, %r_t4, %r_kvh, %r_m0, %r_M, %r_pos0, %r_smax, %r_s0;
    .reg .u32 %r_row, %r_mt, %r_qh, %r_col, %r_s, %r_db, %r_lim0, %r_lim8, %r_qhb, %r_o0, %r_o1, %r_o2;
    .reg .b32 %r_a<4>, %r_b<2>, %r_p<4>;
    .reg .u32 %r_v<4>;
    .reg .u64 %rd_Q, %rd_G, %rd_KC, %rd_VC, %rd_PP, %rd_Out, %rd_ZB, %rd_o, %rd_a, %rd_sm, %rd_qsm, %rd_kvsm, %rd_ssm;
    .reg .f32 %f_o<32>, %f_s<8>, %f_m0, %f_m8, %f_l0, %f_l8, %f_nm0, %f_nm8, %f_al0, %f_al8, %f_p<8>;
    .reg .f32 %f_t, %f_sh, %f_inv0, %f_inv8, %f_g, %f_sg, %f_q<4>;

    ld.param.u64 %rd_Q, [p_Q];
    ld.param.u64 %rd_G, [p_Gate];
    ld.param.u64 %rd_KC, [p_KCache];
    ld.param.u64 %rd_VC, [p_VCache];
    ld.param.u64 %rd_PP, [p_PosPtr];
    ld.param.u64 %rd_Out, [p_OutF16];
    ld.param.u64 %rd_ZB, [p_ZeroBO];
    ld.param.u32 %r_M, [p_M];

    ld.global.ca.u32 %r_pos0, [%rd_PP];
    mov.u32 %r_kvh, %ctaid.x;
    mov.u32 %r_m0, %ctaid.y; shl.b32 %r_m0, %r_m0, 1;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_wid, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_g, %r_lane, 2;
    and.b32 %r_t4, %r_lane, 3;
    shl.b32 %r_db, %r_wid, 6;

    mov.u64 %rd_qsm, smem;
    mov.u64 %rd_kvsm, smem+8704;
    mov.u64 %rd_ssm, smem+17408;

    shr.u32 %r_row, %r_tid, 6;
    and.b32 %r_col, %r_tid, 63; shl.b32 %r_col, %r_col, 2;
""")
        for it in range(8):
            l_qz = self.lbl(f"qfz_{it}")
            l_qs = self.lbl(f"qfs_{it}")
            self.emit(f"    add.u32 %r_o0, %r_row, {it*2};")
            self.emit("    shr.u32 %r_mt, %r_o0, 3; add.u32 %r_mt, %r_mt, %r_m0;")
            self.emit("    and.b32 %r_qh, %r_o0, 7; shl.b32 %r_o1, %r_kvh, 3; add.u32 %r_qh, %r_qh, %r_o1;")
            self.emit(f"    setp.ge.u32 %p_v, %r_mt, %r_M; @%p_v bra {l_qz};")
            self.emit("    mad.lo.u32 %r_qhb, %r_mt, 16, %r_qh;")
            self.emit("    mul.wide.u32 %rd_o, %r_qhb, 1024; add.u64 %rd_a, %rd_Q, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_col, 4; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    ld.global.v4.f32 {%f_q0,%f_q1,%f_q2,%f_q3}, [%rd_a];")
            self.emit("    mul.f32 %f_q0, %f_q0, 0f3D800000; mul.f32 %f_q1, %f_q1, 0f3D800000;")
            self.emit("    mul.f32 %f_q2, %f_q2, 0f3D800000; mul.f32 %f_q3, %f_q3, 0f3D800000;")
            self.emit("    cvt.rn.f16.f32 %rh_0, %f_q0; cvt.rn.f16.f32 %rh_1, %f_q1; mov.b32 %r_o1, {%rh_0,%rh_1};")
            self.emit("    cvt.rn.f16.f32 %rh_2, %f_q2; cvt.rn.f16.f32 %rh_3, %f_q3; mov.b32 %r_o2, {%rh_2,%rh_3};")
            self.emit(f"    bra {l_qs};")
            self.emit(f"{l_qz}: mov.u32 %r_o1, 0; mov.u32 %r_o2, 0;")
            self.emit(f"{l_qs}:")
            self.emit("    mul.wide.u32 %rd_o, %r_o0, 544; add.u64 %rd_sm, %rd_qsm, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_col, 2; add.u64 %rd_sm, %rd_sm, %rd_o;")
            self.emit("    st.shared.v2.u32 [%rd_sm], {%r_o1, %r_o2};")

        for i in range(32):
            self.emit(f"    mov.f32 %f_o{i}, 0f00000000;")
        self.emit("""
    mov.f32 %f_m0, 0fFF7FFFFF; mov.f32 %f_m8, 0fFF7FFFFF;
    mov.f32 %f_l0, 0f00000000; mov.f32 %f_l8, 0f00000000;

    add.u32 %r_lim0, %r_pos0, %r_m0;
    add.u32 %r_lim8, %r_lim0, 1;
    sub.u32 %r_o0, %r_M, 1; add.u32 %r_o1, %r_m0, 1; min.u32 %r_o1, %r_o1, %r_o0;
    add.u32 %r_smax, %r_pos0, %r_o1; add.u32 %r_smax, %r_smax, 1;

    mov.u32 %r_s0, 0;
$L_fma_loop:
    setp.ge.u32 %p_lp, %r_s0, %r_smax;
    @%p_lp bra $L_fma_done;
""")
        for it in range(4):
            l_kz = self.lbl(f"kfz_{it}")
            l_ks = self.lbl(f"kfs_{it}")
            self.emit(f"    add.u32 %r_o0, %r_wid, {it*4};")
            self.emit("    add.u32 %r_s, %r_s0, %r_o0;")
            self.emit(f"    setp.ge.u32 %p_v, %r_s, %r_smax; @%p_v bra {l_kz};")
            self.emit("    mul.wide.u32 %rd_o, %r_s, 1024; add.u64 %rd_a, %rd_KC, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_kvh, 512; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    ld.global.ca.v4.u32 {%r_v0,%r_v1,%r_v2,%r_v3}, [%rd_a];")
            self.emit(f"    bra {l_ks};")
            self.emit(f"{l_kz}: mov.u32 %r_v0, 0; mov.u32 %r_v1, 0; mov.u32 %r_v2, 0; mov.u32 %r_v3, 0;")
            self.emit(f"{l_ks}:")
            self.emit("    mul.wide.u32 %rd_o, %r_o0, 544; add.u64 %rd_sm, %rd_kvsm, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_sm, %rd_sm, %rd_o;")
            self.emit("    st.shared.v4.u32 [%rd_sm], {%r_v0,%r_v1,%r_v2,%r_v3};")

        self.emit("    bar.sync 0;")
        for i in range(8):
            self.emit(f"    mov.f32 %f_s{i}, 0f00000000;")
        for ks in range(4):
            self.emit(f"    add.u32 %r_o0, %r_db, {ks*16}; shl.b32 %r_o1, %r_t4, 1; add.u32 %r_col, %r_o0, %r_o1;")
            self.emit("    mul.wide.u32 %rd_o, %r_g, 544; add.u64 %rd_sm, %rd_qsm, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_col, 2; add.u64 %rd_sm, %rd_sm, %rd_o;")
            self.emit("    ld.shared.u32 %r_a0, [%rd_sm]; ld.shared.u32 %r_a2, [%rd_sm+16];")
            self.emit("    ld.shared.u32 %r_a1, [%rd_sm+4352]; ld.shared.u32 %r_a3, [%rd_sm+4368];")
            self.emit("    mul.wide.u32 %rd_o, %r_g, 544; add.u64 %rd_sm, %rd_kvsm, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_col, 2; add.u64 %rd_sm, %rd_sm, %rd_o;")
            self.emit("    ld.shared.u32 %r_b0, [%rd_sm]; ld.shared.u32 %r_b1, [%rd_sm+16];")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_s0,%f_s1,%f_s2,%f_s3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_s0,%f_s1,%f_s2,%f_s3};")
            self.emit("    ld.shared.u32 %r_b0, [%rd_sm+4352]; ld.shared.u32 %r_b1, [%rd_sm+4368];")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_s4,%f_s5,%f_s6,%f_s7}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_s4,%f_s5,%f_s6,%f_s7};")

        self.emit("    mul.wide.u32 %rd_o, %r_wid, 1024; add.u64 %rd_sm, %rd_ssm, %rd_o;")
        self.emit("    mul.wide.u32 %rd_o, %r_g, 64; add.u64 %rd_sm, %rd_sm, %rd_o;")
        self.emit("    mul.wide.u32 %rd_o, %r_t4, 8; add.u64 %rd_sm, %rd_sm, %rd_o;")
        self.emit("    st.shared.v2.f32 [%rd_sm], {%f_s0,%f_s1}; st.shared.v2.f32 [%rd_sm+32], {%f_s4,%f_s5};")
        self.emit("    st.shared.v2.f32 [%rd_sm+512], {%f_s2,%f_s3}; st.shared.v2.f32 [%rd_sm+544], {%f_s6,%f_s7};")
        self.emit("    bar.sync 0;")

        self.emit("    mul.wide.u32 %rd_o, %r_g, 64; add.u64 %rd_sm, %rd_ssm, %rd_o;")
        self.emit("    mul.wide.u32 %rd_o, %r_t4, 8; add.u64 %rd_sm, %rd_sm, %rd_o;")
        self.emit("    ld.shared.v2.f32 {%f_s0,%f_s1}, [%rd_sm]; ld.shared.v2.f32 {%f_s4,%f_s5}, [%rd_sm+32];")
        self.emit("    ld.shared.v2.f32 {%f_s2,%f_s3}, [%rd_sm+512]; ld.shared.v2.f32 {%f_s6,%f_s7}, [%rd_sm+544];")
        for w in range(1, 4):
            wb = w * 1024
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{wb}]; add.f32 %f_s0, %f_s0, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{wb+4}]; add.f32 %f_s1, %f_s1, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{wb+32}]; add.f32 %f_s4, %f_s4, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{wb+36}]; add.f32 %f_s5, %f_s5, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{wb+512}]; add.f32 %f_s2, %f_s2, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{wb+516}]; add.f32 %f_s3, %f_s3, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{wb+544}]; add.f32 %f_s6, %f_s6, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{wb+548}]; add.f32 %f_s7, %f_s7, %f_t;")

        for it in range(4):
            l_vz = self.lbl(f"vfz_{it}")
            l_vs = self.lbl(f"vfs_{it}")
            self.emit(f"    add.u32 %r_o0, %r_wid, {it*4};")
            self.emit("    add.u32 %r_s, %r_s0, %r_o0;")
            self.emit(f"    setp.ge.u32 %p_v, %r_s, %r_smax; @%p_v bra {l_vz};")
            self.emit("    mul.wide.u32 %rd_o, %r_s, 1024; add.u64 %rd_a, %rd_VC, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_kvh, 512; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_a, %rd_a, %rd_o;")
            self.emit("    ld.global.ca.v4.u32 {%r_v0,%r_v1,%r_v2,%r_v3}, [%rd_a];")
            self.emit(f"    bra {l_vs};")
            self.emit(f"{l_vz}: mov.u32 %r_v0, 0; mov.u32 %r_v1, 0; mov.u32 %r_v2, 0; mov.u32 %r_v3, 0;")
            self.emit(f"{l_vs}:")
            self.emit("    mul.wide.u32 %rd_o, %r_o0, 544; add.u64 %rd_sm, %rd_kvsm, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_sm, %rd_sm, %rd_o;")
            self.emit("    st.shared.v4.u32 [%rd_sm], {%r_v0,%r_v1,%r_v2,%r_v3};")

        self.emit("    shl.b32 %r_o0, %r_t4, 1; add.u32 %r_o0, %r_o0, %r_s0;")
        for off, r0, r8 in [(0, "%f_s0", "%f_s2"), (1, "%f_s1", "%f_s3"), (8, "%f_s4", "%f_s6"), (9, "%f_s5", "%f_s7")]:
            self.emit(f"    add.u32 %r_s, %r_o0, {off};")
            self.emit(f"    setp.gt.u32 %p_v, %r_s, %r_lim0; selp.f32 {r0}, 0fFF7FFFFF, {r0}, %p_v;")
            self.emit(f"    setp.gt.u32 %p_v, %r_s, %r_lim8; selp.f32 {r8}, 0fFF7FFFFF, {r8}, %p_v;")

        self.emit("    max.f32 %f_nm0, %f_s0, %f_s1; max.f32 %f_t, %f_s4, %f_s5; max.f32 %f_nm0, %f_nm0, %f_t;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_nm0, 1, 31, 0xffffffff; max.f32 %f_nm0, %f_nm0, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_nm0, 2, 31, 0xffffffff; max.f32 %f_nm0, %f_nm0, %f_sh;")
        self.emit("    max.f32 %f_nm0, %f_m0, %f_nm0;")

        self.emit("    max.f32 %f_nm8, %f_s2, %f_s3; max.f32 %f_t, %f_s6, %f_s7; max.f32 %f_nm8, %f_nm8, %f_t;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_nm8, 1, 31, 0xffffffff; max.f32 %f_nm8, %f_nm8, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_nm8, 2, 31, 0xffffffff; max.f32 %f_nm8, %f_nm8, %f_sh;")
        self.emit("    max.f32 %f_nm8, %f_m8, %f_nm8;")

        self.emit("    sub.f32 %f_t, %f_m0, %f_nm0; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_al0, %f_t;")
        self.emit("    sub.f32 %f_t, %f_m8, %f_nm8; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_al8, %f_t;")
        self.emit("    mul.f32 %f_l0, %f_l0, %f_al0; mul.f32 %f_l8, %f_l8, %f_al8;")
        self.emit("    mov.f32 %f_m0, %f_nm0; mov.f32 %f_m8, %f_nm8;")
        for nt in range(8):
            self.emit(f"    mul.f32 %f_o{nt*4+0}, %f_o{nt*4+0}, %f_al0; mul.f32 %f_o{nt*4+1}, %f_o{nt*4+1}, %f_al0;")
            self.emit(f"    mul.f32 %f_o{nt*4+2}, %f_o{nt*4+2}, %f_al8; mul.f32 %f_o{nt*4+3}, %f_o{nt*4+3}, %f_al8;")

        for idx, mreg in [(0, "%f_m0"), (1, "%f_m0"), (4, "%f_m0"), (5, "%f_m0"),
                          (2, "%f_m8"), (3, "%f_m8"), (6, "%f_m8"), (7, "%f_m8")]:
            self.emit(f"    sub.f32 %f_t, %f_s{idx}, {mreg}; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_p{idx}, %f_t;")

        self.emit("    add.f32 %f_t, %f_p0, %f_p1; add.f32 %f_sh, %f_p4, %f_p5; add.f32 %f_t, %f_t, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_t, 1, 31, 0xffffffff; add.f32 %f_t, %f_t, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_t, 2, 31, 0xffffffff; add.f32 %f_t, %f_t, %f_sh;")
        self.emit("    add.f32 %f_l0, %f_l0, %f_t;")

        self.emit("    add.f32 %f_t, %f_p2, %f_p3; add.f32 %f_sh, %f_p6, %f_p7; add.f32 %f_t, %f_t, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_t, 1, 31, 0xffffffff; add.f32 %f_t, %f_t, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_t, 2, 31, 0xffffffff; add.f32 %f_t, %f_t, %f_sh;")
        self.emit("    add.f32 %f_l8, %f_l8, %f_t;")

        self.emit("    cvt.rn.f16.f32 %rh_0, %f_p0; cvt.rn.f16.f32 %rh_1, %f_p1; mov.b32 %r_p0, {%rh_0,%rh_1};")
        self.emit("    cvt.rn.f16.f32 %rh_0, %f_p2; cvt.rn.f16.f32 %rh_1, %f_p3; mov.b32 %r_p1, {%rh_0,%rh_1};")
        self.emit("    cvt.rn.f16.f32 %rh_0, %f_p4; cvt.rn.f16.f32 %rh_1, %f_p5; mov.b32 %r_p2, {%rh_0,%rh_1};")
        self.emit("    cvt.rn.f16.f32 %rh_0, %f_p6; cvt.rn.f16.f32 %rh_1, %f_p7; mov.b32 %r_p3, {%rh_0,%rh_1};")

        self.emit("    bar.sync 0;")

        self.emit("    shl.b32 %r_o0, %r_t4, 1; mul.wide.u32 %rd_o, %r_o0, 544; add.u64 %rd_sm, %rd_kvsm, %rd_o;")
        self.emit("    add.u32 %r_o1, %r_db, %r_g; mul.wide.u32 %rd_o, %r_o1, 2; add.u64 %rd_sm, %rd_sm, %rd_o;")
        for nt in range(8):
            bo = nt * 16
            self.emit(f"    ld.shared.b16 %rh_0, [%rd_sm+{bo}]; ld.shared.b16 %rh_1, [%rd_sm+{bo+544}]; mov.b32 %r_b0, {{%rh_0,%rh_1}};")
            self.emit(f"    ld.shared.b16 %rh_2, [%rd_sm+{bo+4352}]; ld.shared.b16 %rh_3, [%rd_sm+{bo+4896}]; mov.b32 %r_b1, {{%rh_2,%rh_3}};")
            self.emit(f"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%f_o{nt*4+0},%f_o{nt*4+1},%f_o{nt*4+2},%f_o{nt*4+3}}}, {{%r_p0,%r_p1,%r_p2,%r_p3}}, {{%r_b0,%r_b1}}, {{%f_o{nt*4+0},%f_o{nt*4+1},%f_o{nt*4+2},%f_o{nt*4+3}}};")

        self.emit("    bar.sync 0;")
        self.emit("    add.u32 %r_s0, %r_s0, 16; bra $L_fma_loop;")

        self.emit("$L_fma_done:")
        self.emit("    rcp.approx.ftz.f32 %f_inv0, %f_l0; rcp.approx.ftz.f32 %f_inv8, %f_l8;")
        self.emit("    shl.b32 %r_qh, %r_kvh, 3; add.u32 %r_qh, %r_qh, %r_g;")
        self.emit("    setp.lt.u32 %p_ok, %r_m0, %r_M; @!%p_ok bra $L_fma_r8;")
        self.emit("    mad.lo.u32 %r_qhb, %r_m0, 16, %r_qh;")
        self.emit("    shl.b32 %r_o0, %r_t4, 1; add.u32 %r_col, %r_db, %r_o0;")
        self.emit("    mul.wide.u32 %rd_o, %r_qhb, 1024; add.u64 %rd_a, %rd_G, %rd_o; mul.wide.u32 %rd_o, %r_col, 4; add.u64 %rd_a, %rd_a, %rd_o;")
        self.emit("    mul.wide.u32 %rd_o, %r_qhb, 512; add.u64 %rd_sm, %rd_Out, %rd_o; mul.wide.u32 %rd_o, %r_col, 2; add.u64 %rd_sm, %rd_sm, %rd_o;")
        for nt in range(8):
            go = nt * 32; oo = nt * 16
            self.emit(f"    ld.global.f32 %f_g, [%rd_a+{go}]; neg.f32 %f_t, %f_g; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_t, %f_t; add.f32 %f_t, %f_t, 0f3F800000; rcp.approx.ftz.f32 %f_sg, %f_t;")
            self.emit(f"    mul.f32 %f_t, %f_o{nt*4+0}, %f_inv0; mul.f32 %f_t, %f_t, %f_sg; cvt.rn.f16.f32 %rh_0, %f_t;")
            self.emit(f"    ld.global.f32 %f_g, [%rd_a+{go+4}]; neg.f32 %f_t, %f_g; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_t, %f_t; add.f32 %f_t, %f_t, 0f3F800000; rcp.approx.ftz.f32 %f_sg, %f_t;")
            self.emit(f"    mul.f32 %f_t, %f_o{nt*4+1}, %f_inv0; mul.f32 %f_t, %f_t, %f_sg; cvt.rn.f16.f32 %rh_1, %f_t;")
            self.emit(f"    mov.b32 %r_o1, {{%rh_0,%rh_1}}; st.global.u32 [%rd_sm+{oo}], %r_o1;")

        self.emit("$L_fma_r8:")
        self.emit("    add.u32 %r_mt, %r_m0, 1; setp.lt.u32 %p_ok, %r_mt, %r_M; @!%p_ok bra $L_fma_zbo;")
        self.emit("    mad.lo.u32 %r_qhb, %r_mt, 16, %r_qh;")
        self.emit("    shl.b32 %r_o0, %r_t4, 1; add.u32 %r_col, %r_db, %r_o0;")
        self.emit("    mul.wide.u32 %rd_o, %r_qhb, 1024; add.u64 %rd_a, %rd_G, %rd_o; mul.wide.u32 %rd_o, %r_col, 4; add.u64 %rd_a, %rd_a, %rd_o;")
        self.emit("    mul.wide.u32 %rd_o, %r_qhb, 512; add.u64 %rd_sm, %rd_Out, %rd_o; mul.wide.u32 %rd_o, %r_col, 2; add.u64 %rd_sm, %rd_sm, %rd_o;")
        for nt in range(8):
            go = nt * 32; oo = nt * 16
            self.emit(f"    ld.global.f32 %f_g, [%rd_a+{go}]; neg.f32 %f_t, %f_g; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_t, %f_t; add.f32 %f_t, %f_t, 0f3F800000; rcp.approx.ftz.f32 %f_sg, %f_t;")
            self.emit(f"    mul.f32 %f_t, %f_o{nt*4+2}, %f_inv8; mul.f32 %f_t, %f_t, %f_sg; cvt.rn.f16.f32 %rh_0, %f_t;")
            self.emit(f"    ld.global.f32 %f_g, [%rd_a+{go+4}]; neg.f32 %f_t, %f_g; mul.f32 %f_t, %f_t, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_t, %f_t; add.f32 %f_t, %f_t, 0f3F800000; rcp.approx.ftz.f32 %f_sg, %f_t;")
            self.emit(f"    mul.f32 %f_t, %f_o{nt*4+3}, %f_inv8; mul.f32 %f_t, %f_t, %f_sg; cvt.rn.f16.f32 %rh_1, %f_t;")
            self.emit(f"    mov.b32 %r_o1, {{%rh_0,%rh_1}}; st.global.u32 [%rd_sm+{oo}], %r_o1;")

        self.emit("$L_fma_zbo:")
        self.emit("    setp.ne.u32 %p_k0, %r_kvh, 0; @%p_k0 bra $L_fma_ret;")
        self.emit("    setp.eq.u64 %p_k0, %rd_ZB, 0; @%p_k0 bra $L_fma_ret;")
        for dm in (0, 1):
            lsk = self.lbl(f"zb_{dm}")
            self.emit(f"    add.u32 %r_mt, %r_m0, {dm}; setp.ge.u32 %p_ok, %r_mt, %r_M; @%p_ok bra {lsk};")
            self.emit("    mul.wide.u32 %rd_o, %r_mt, 8192; add.u64 %rd_a, %rd_ZB, %rd_o;")
            self.emit("    mul.wide.u32 %rd_o, %r_tid, 64; add.u64 %rd_a, %rd_a, %rd_o;")
            for off in (0, 16, 32, 48):
                self.emit(f"    st.global.v4.f32 [%rd_a+{off}], {{0f00000000,0f00000000,0f00000000,0f00000000}};")
            self.emit(f"{lsk}:")
        self.emit("$L_fma_ret:\n    ret;\n}\n")

def main():
    b = PtxBuilder()
    b.emit_df_tap_copy()
    b.emit_df_embed_nvfp4()
    b.emit_df_rmsnorm_f32_to_f16()
    b.emit_df_conv_prep_f16()
    b.emit_df_conv_fin_res_norm()
    b.emit_df_ctx_kv_norm_rope()
    b.emit_df_qkv_norm_rope_block()
    b.emit_df_gqa_attn()
    b.emit_df_topk16_stage1()
    b.emit_df_topk16_stage2()
    b.emit_df_rescore_topk16_exact()
    b.emit_df_candidate_select()
    b.emit_qsa_flash_gqa8_batch()
    b.emit_router_gemv_bf16_v2()
    b.emit_qsa_flash_mma()
    b.emit_all_dflash_fast()
    b.emit_all_dflash_opt8()

    here = os.path.dirname(os.path.abspath(__file__))
    ptx_path = os.path.join(here, "kernels_dflash_sm86.ptx")
    cubin_path = os.path.join(here, "kernels_dflash_sm86.cubin")
    with open(ptx_path, "w") as f:
        f.write(b.text())
    print(f"Wrote {len(b.lines)} lines to {ptx_path}")
    if shutil.which("ptxas") is None:
        print("ptxas not found on PATH; skipped .cubin assembly.")
    else:
        r = subprocess.run(["ptxas", "-arch=sm_86", "-O3", "-v", ptx_path, "-o", cubin_path], capture_output=True, text=True)
        print(r.stderr)
        if r.returncode != 0:
            raise RuntimeError("ptxas failed!")
        print(f"ptxas assembled cleanly -> {cubin_path}")

if __name__ == "__main__":
    main()
