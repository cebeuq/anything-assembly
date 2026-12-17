"""
Remaining SM86 bare-metal PTX kernels for 100% end-to-end Qwen4-35B-A3B B=1 decode:
  - embed_nvfp4_m1
  - ple_ngram_lookup_m1 + ple_gate_conv_add_m1
  - gdn_ab_conv_silu_l2_m1 + gdn_delta_recur_f32_m1 + gdn_delta_recur_bf16_m1 + gdn_gated_norm_m1
  - qsa_norm_rope_kv_m1 + qsa_flash_decode_m1
  - router_gemv_bf16_m1 + router_softmax_topk8_m1
  - lm_head_prep_m1 + lm_head_rescore_tau_m1 + lm_head_rescore_scan82_m1 + lm_head_rescore_exact_m1
  - lm_head_full_logits_f32 (every logit of 1..32 rows, for NLL and top-5 logprobs)
  - Low-SMEM persistent W4/W8 GEMVs (4KB/8KB SMEM for 100% 6-CTA/SM occupancy!)
"""
import math
import os
import sys

from gen_ptx_sm86 import PtxGen, write_and_assemble


class OpsPtxGen(PtxGen):
    LM_VOCAB = 248320     # rows of the LM head
    LM_SURV_CAP = 65536   # lm_head_rescore_scan82_multi_m1, also used by the multi-CTA exact pass
    LM_LEGACY_SURV_CAP = 4096  # qwen4_engine.cpp allocates this many ids and reads the screen key

    # =========================================================================
    # Low-SMEM W4 GPTQ g=32 & W8 g=128 GEMVs (exact SMEM sizing for max occupancy!)
    # =========================================================================
    def emit_gemv_w4_fast(self, name, k_dim, sk=1, out_f32=False):
        assert k_dim in (2048, 4096) and sk in (1, 2, 4, 8)
        nt_per_cta = 8 // sk
        x_bytes = k_dim * 2
        smem_bytes = 256 + x_bytes
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_Y,",
            "    .param .u32 p_NT",
            ") {",
        ], smem_bytes=smem_bytes)

        self.emit("    ld.param.u64 %rd_W, [p_W];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u32 %r_NT, [p_NT];")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit_load_x_to_smem("%rd_X", "%r_tid", 256, x_bytes)

        kt_const = k_dim // 128
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")
        if sk == 1:
            self.emit("    mov.u32 %r_sk_id, 0;")
            self.emit("    mad.lo.u32 %r_nt, %r_cta, 8, %r_wid;")
        else:
            sk_shift = {2: 1, 4: 2, 8: 3}[sk]
            self.emit(f"    shr.u32 %r_nt_loc, %r_wid, {sk_shift};")
            self.emit(f"    and.b32 %r_sk_id, %r_wid, {sk - 1};")
            self.emit(f"    mad.lo.u32 %r_nt, %r_cta, {nt_per_cta}, %r_nt_loc;")

        l_exit = self.lbl("exit")
        self.emit("    setp.ge.u32 %p_oob, %r_nt, %r_NT;")
        self.emit(f"    @%p_oob bra {l_exit};")

        self.emit(f"    mul.lo.u32 %r_ntkt, %r_nt, {kt_const};")
        self.emit("    mul.wide.u32 %rd_w0, %r_ntkt, 512;")
        self.emit("    mul.wide.u32 %rd_lo, %r_lane, 16;")
        self.emit("    add.u64 %rd_wptr, %rd_W, %rd_w0;")
        self.emit("    add.u64 %rd_wptr, %rd_wptr, %rd_lo;")
        self.emit("    mul.wide.u32 %rd_s0, %r_ntkt, 64;")
        self.emit("    mul.wide.u32 %rd_go, %r_gid, 8;")
        self.emit("    add.u64 %rd_sptr, %rd_S, %rd_s0;")
        self.emit("    add.u64 %rd_sptr, %rd_sptr, %rd_go;")
        self.emit("    mul.wide.u32 %rd_wsk, %r_sk_id, 512;")
        self.emit("    add.u64 %rd_wptr, %rd_wptr, %rd_wsk;")
        self.emit("    mul.wide.u32 %rd_ssk, %r_sk_id, 64;")
        self.emit("    add.u64 %rd_sptr, %rd_sptr, %rd_ssk;")
        self.emit("    mov.u64 %rd_xptr, smem+256;")
        self.emit("    mul.wide.u32 %rd_xsk, %r_sk_id, 256;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xptr, %rd_xptr, %rd_xsk;")
        self.emit("    add.u64 %rd_xptr, %rd_xptr, %rd_xt4;")

        self.emit("    mov.f32 %f_acc, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c6408, 0x64086408;")
        self.emit("    mov.b32 %r_maskf, 0x000F000F;")

        n_iters = kt_const // sk
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wptr];")
        self.emit("    ld.global.cs.v2.u32 {%r_sc01, %r_sc23}, [%rd_sptr];")
        self.emit("    mov.u32 %r_it, 0;")

        def emit_step():
            for g in range(4):
                wreg = f"%r_w{g}"
                screg = "%r_sc01" if g < 2 else "%r_sc23"
                if g % 2 == 0:
                    self.emit(f"    shl.b32 %r_sf, {screg}, 16;")
                else:
                    self.emit(f"    and.b32 %r_sf, {screg}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_sc, %r_sf;")
                off = g * 64
                self.emit(f"    ld.shared.u32 %r_x0, [%rd_xptr+{off}];")
                self.emit(f"    ld.shared.u32 %r_x1, [%rd_xptr+{off+16}];")
                self.emit(f"    ld.shared.u32 %r_x2, [%rd_xptr+{off+32}];")
                self.emit(f"    ld.shared.u32 %r_x3, [%rd_xptr+{off+48}];")
                self.emit(f"    lop3.b32 %r_b0, {wreg}, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6408;")
                self.emit("    mul.f16x2 %r_gd, %r_b0, %r_x0;")
                self.emit(f"    shr.u32 %r_u, {wreg}, 4;")
                self.emit("    lop3.b32 %r_b1, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6408;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b1, %r_x1, %r_gd;")
                self.emit(f"    shr.u32 %r_u, {wreg}, 8;")
                self.emit("    lop3.b32 %r_b2, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b2, %r_b2, %r_c6408;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b2, %r_x2, %r_gd;")
                self.emit(f"    shr.u32 %r_u, {wreg}, 12;")
                self.emit("    lop3.b32 %r_b3, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b3, %r_b3, %r_c6408;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b3, %r_x3, %r_gd;")
                self.emit("    mov.b32 {%h_lo, %h_hi}, %r_gd;")
                self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
                self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
                self.emit("    add.f32 %f_gs, %f_lo, %f_hi;")
                self.emit("    fma.rn.f32 %f_acc, %f_gs, %f_sc, %f_acc;")

        if n_iters > 1:
            l_lp = self.lbl("lp")
            l_lst = self.lbl("lst")
            self.emit(f"{l_lp}:")
            self.emit(f"    setp.eq.u32 %p_l, %r_it, {n_iters - 1};")
            self.emit(f"    @%p_l bra {l_lst};")
            self.emit(f"    ld.global.cs.v4.u32 {{%r_n0, %r_n1, %r_n2, %r_n3}}, [%rd_wptr+{512 * sk}];")
            self.emit(f"    ld.global.cs.v2.u32 {{%r_ns01, %r_ns23}}, [%rd_sptr+{64 * sk}];")
            emit_step()
            self.emit(f"    add.u64 %rd_wptr, %rd_wptr, {512 * sk};")
            self.emit(f"    add.u64 %rd_sptr, %rd_sptr, {64 * sk};")
            self.emit(f"    add.u64 %rd_xptr, %rd_xptr, {256 * sk};")
            self.emit("    add.u32 %r_it, %r_it, 1;")
            self.emit("    mov.u32 %r_w0, %r_n0; mov.u32 %r_w1, %r_n1; mov.u32 %r_w2, %r_n2; mov.u32 %r_w3, %r_n3;")
            self.emit("    mov.u32 %r_sc01, %r_ns01; mov.u32 %r_sc23, %r_ns23;")
            self.emit(f"    bra {l_lp};")
            self.emit(f"{l_lst}:")
        emit_step()

        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")

        if sk == 1:
            self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
            self.emit(f"    @!%p_w bra {l_exit};")
            self.emit("    mov.f32 %f_sum, %f_acc;")
        else:
            self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
            l_nos = self.lbl("nos")
            self.emit(f"    @!%p_w bra {l_nos};")
            self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
            self.emit("    shl.b32 %r_soff, %r_soff, 2;")
            self.emit("    mov.u64 %rd_sm, smem;")
            self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    st.shared.f32 [%rd_sm], %f_acc;")
            self.emit(f"{l_nos}:")
            self.emit("    bar.sync 0;")
            self.emit("    setp.eq.u32 %p_w, %r_sk_id, 0;")
            self.emit("    setp.eq.and.u32 %p_w, %r_tid4, 0, %p_w;")
            self.emit(f"    @!%p_w bra {l_exit};")
            self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
            self.emit("    shl.b32 %r_soff, %r_soff, 2;")
            self.emit("    mov.u64 %rd_sm, smem;")
            self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    ld.shared.f32 %f_sum, [%rd_sm];")
            for s_i in range(1, sk):
                self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{s_i * 32}];")
                self.emit("    add.f32 %f_sum, %f_sum, %f_t;")

        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        if out_f32:
            self.emit("    mul.wide.u32 %rd_yo, %r_row, 4;")
            self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    st.global.f32 [%rd_yp], %f_sum;")
        else:
            self.emit("    cvt.rn.f16.f32 %h_out, %f_sum;")
            self.emit("    mul.wide.u32 %rd_yo, %r_row, 2;")
            self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    st.global.u16 [%rd_yp], %h_out;")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    def emit_gemv_w8_fast(self, name, k_dim, sk=1, out_f32=False):
        assert k_dim in (2048, 4096) and sk in (1, 2, 4, 8)
        nt_per_cta = 8 // sk
        x_bytes = k_dim * 2
        smem_bytes = 256 + x_bytes
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_Y,",
            "    .param .u32 p_NT",
            ") {",
        ], smem_bytes=smem_bytes)

        self.emit("    ld.param.u64 %rd_W, [p_W];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u32 %r_NT, [p_NT];")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit_load_x_to_smem("%rd_X", "%r_tid", 256, x_bytes)

        kt_const = k_dim // 128
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")
        if sk == 1:
            self.emit("    mov.u32 %r_sk_id, 0;")
            self.emit("    mad.lo.u32 %r_nt, %r_cta, 8, %r_wid;")
        else:
            sk_shift = {2: 1, 4: 2, 8: 3}[sk]
            self.emit(f"    shr.u32 %r_nt_loc, %r_wid, {sk_shift};")
            self.emit(f"    and.b32 %r_sk_id, %r_wid, {sk - 1};")
            self.emit(f"    mad.lo.u32 %r_nt, %r_cta, {nt_per_cta}, %r_nt_loc;")

        l_exit = self.lbl("exit")
        self.emit("    setp.ge.u32 %p_oob, %r_nt, %r_NT;")
        self.emit(f"    @%p_oob bra {l_exit};")

        self.emit(f"    mul.lo.u32 %r_ntkt, %r_nt, {kt_const};")
        self.emit("    mul.wide.u32 %rd_w0, %r_ntkt, 1024;")
        self.emit("    mul.wide.u32 %rd_lo, %r_lane, 32;")
        self.emit("    add.u64 %rd_wptr, %rd_W, %rd_w0;")
        self.emit("    add.u64 %rd_wptr, %rd_wptr, %rd_lo;")
        self.emit("    mul.wide.u32 %rd_s0, %r_ntkt, 16;")
        self.emit("    mul.wide.u32 %rd_go, %r_gid, 2;")
        self.emit("    add.u64 %rd_sptr, %rd_S, %rd_s0;")
        self.emit("    add.u64 %rd_sptr, %rd_sptr, %rd_go;")
        self.emit("    mul.wide.u32 %rd_wsk, %r_sk_id, 1024;")
        self.emit("    add.u64 %rd_wptr, %rd_wptr, %rd_wsk;")
        self.emit("    mul.wide.u32 %rd_ssk, %r_sk_id, 16;")
        self.emit("    add.u64 %rd_sptr, %rd_sptr, %rd_ssk;")
        self.emit("    mov.u64 %rd_xptr, smem+256;")
        self.emit("    mul.wide.u32 %rd_xsk, %r_sk_id, 256;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xptr, %rd_xptr, %rd_xsk;")
        self.emit("    add.u64 %rd_xptr, %rd_xptr, %rd_xt4;")

        self.emit("    mov.f32 %f_acc, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c6480, 0x64806480;")
        n_iters = kt_const // sk
        self.emit("    mov.u32 %r_it, 0;")
        l_lp = self.lbl("lp")
        self.emit(f"{l_lp}:")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wptr];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wptr+16];")
        self.emit("    ld.global.cs.u16 %r_sc16, [%rd_sptr];")
        self.emit("    shl.b32 %r_sf, %r_sc16, 16;")
        self.emit("    mov.b32 %f_sc, %r_sf;")
        self.emit("    mov.f32 %f_gs, 0f00000000;")
        for s in range(8):
            off = s * 32
            self.emit(f"    ld.shared.u32 %r_x0, [%rd_xptr+{off}];")
            self.emit(f"    ld.shared.u32 %r_x1, [%rd_xptr+{off+16}];")
            self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150;")
            self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit("    mul.f16x2 %r_p0, %r_b0, %r_x0;")
            self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352;")
            self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    fma.rn.f16x2 %r_p0, %r_b1, %r_x1, %r_p0;")
            self.emit("    mov.b32 {%h_lo, %h_hi}, %r_p0;")
            self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
            self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_lo;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_hi;")
        self.emit("    fma.rn.f32 %f_acc, %f_gs, %f_sc, %f_acc;")
        self.emit(f"    add.u64 %rd_wptr, %rd_wptr, {1024 * sk};")
        self.emit(f"    add.u64 %rd_sptr, %rd_sptr, {16 * sk};")
        self.emit(f"    add.u64 %rd_xptr, %rd_xptr, {256 * sk};")
        self.emit("    add.u32 %r_it, %r_it, 1;")
        self.emit(f"    setp.lt.u32 %p_it, %r_it, {n_iters};")
        self.emit(f"    @%p_it bra {l_lp};")

        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        if sk == 1:
            self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
            self.emit(f"    @!%p_w bra {l_exit};")
            self.emit("    mov.f32 %f_sum, %f_acc;")
        else:
            self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
            l_nos = self.lbl("nos")
            self.emit(f"    @!%p_w bra {l_nos};")
            self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
            self.emit("    shl.b32 %r_soff, %r_soff, 2;")
            self.emit("    mov.u64 %rd_sm, smem;")
            self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    st.shared.f32 [%rd_sm], %f_acc;")
            self.emit(f"{l_nos}:")
            self.emit("    bar.sync 0;")
            self.emit("    setp.eq.u32 %p_w, %r_sk_id, 0;")
            self.emit("    setp.eq.and.u32 %p_w, %r_tid4, 0, %p_w;")
            self.emit(f"    @!%p_w bra {l_exit};")
            self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
            self.emit("    shl.b32 %r_soff, %r_soff, 2;")
            self.emit("    mov.u64 %rd_sm, smem;")
            self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    ld.shared.f32 %f_sum, [%rd_sm];")
            for s_i in range(1, sk):
                self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{s_i * 32}];")
                self.emit("    add.f32 %f_sum, %f_sum, %f_t;")
        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        if out_f32:
            self.emit("    mul.wide.u32 %rd_yo, %r_row, 4;")
            self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    st.global.f32 [%rd_yp], %f_sum;")
        else:
            self.emit("    cvt.rn.f16.f32 %h_out, %f_sum;")
            self.emit("    mul.wide.u32 %rd_yo, %r_row, 2;")
            self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    st.global.u16 [%rd_yp], %h_out;")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 1. EMBEDDING LOOKUP (NVFP4 row -> 4 replicated FP32 streams [4, 2048])
    #    Grid = (1, 1, 1), Block = 256 threads (each thread handles 8 cols = 4 bytes)
    # =========================================================================
    def emit_embed_nvfp4_m1(self, name="embed_nvfp4_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",       # [248320, 1024] u8
            "    .param .u64 p_S,",       # [248320, 128] u8 (E4M3)
            "    .param .u64 p_S2,",      # [1] f32
            "    .param .u64 p_TokPtr,",  # [1] i32
            "    .param .u64 p_X4Out",    # [4, 2048] f32
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_W, [p_W];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_S2, [p_S2];")
        self.emit("    ld.param.u64 %rd_TP, [p_TokPtr];")
        self.emit("    ld.param.u64 %rd_Out, [p_X4Out];")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    ld.global.u32 %r_tok, [%rd_TP];")
        self.emit("    ld.global.f32 %f_s2, [%rd_S2];")
        # Thread tid handles cols [tid*8 .. tid*8+7] -> 4 bytes at W[tok*1024 + tid*4], scale at S[tok*128 + tid/2]
        self.emit("    mul.wide.u32 %rd_tr, %r_tok, 1024;")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 4;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_tr;")
        self.emit("    add.u64 %rd_wp, %rd_wp, %rd_to;")
        self.emit("    ld.global.u32 %r_w, [%rd_wp];")

        self.emit("    mul.wide.u32 %rd_sr, %r_tok, 128;")
        self.emit("    shr.u32 %r_gi, %r_tid, 1;")
        self.emit("    cvt.u64.u32 %rd_go, %r_gi;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_sr;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_go;")
        self.emit("    ld.global.u8 %r_sb, [%rd_sp];")
        self.emit("    shl.b32 %r_sb, %r_sb, 7;")
        self.emit("    cvt.u16.u32 %h_sb, %r_sb;")
        self.emit("    cvt.f32.f16 %f_sc, %h_sb;")
        self.emit("    mul.f32 %f_sc, %f_sc, 0f43800000;")  # * 256.0
        self.emit("    mul.f32 %f_sc, %f_sc, %f_s2;")
        self.emit("    mul.f32 %f_sc, %f_sc, 0f46800000;")  # * 16384.0 (fused with E2M1 trick!)

        self.emit("    mul.wide.u32 %rd_oo, %r_tid, 32;")  # 8 floats = 32 B
        self.emit("    add.u64 %rd_op, %rd_Out, %rd_oo;")

        for i in range(8):
            if i == 0:
                self.emit("    and.b32 %r_nib, %r_w, 15;")
            else:
                self.emit(f"    shr.u32 %r_nib, %r_w, {i * 4};")
                self.emit("    and.b32 %r_nib, %r_nib, 15;")
            self.emit("    and.b32 %r_s, %r_nib, 8;")
            self.emit("    shl.b32 %r_s, %r_s, 12;")
            self.emit("    and.b32 %r_m, %r_nib, 7;")
            self.emit("    shl.b32 %r_m, %r_m, 9;")
            self.emit("    or.b32 %r_h, %r_s, %r_m;")
            self.emit("    cvt.u16.u32 %h_v, %r_h;")
            self.emit(f"    cvt.f32.f16 %f_v{i}, %h_v;")
            self.emit(f"    mul.f32 %f_v{i}, %f_v{i}, %f_sc;")

        for c in range(4):
            off = c * 8192
            self.emit(f"    st.global.v4.f32 [%rd_op+{off}], {{%f_v0, %f_v1, %f_v2, %f_v3}};")
            self.emit(f"    st.global.v4.f32 [%rd_op+{off+16}], {{%f_v4, %f_v5, %f_v6, %f_v7}};")

        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 2. PLE N-GRAM LOOKUP (UVA Zero-Copy from Host RAM -> ple_emb_f16[2048])
    #    Grid = (16, 1, 1) (16 n-gram heads), Block = 128 threads (128 dims/head)
    #    Updates ple_tok_hist[2] in-place when cta==0, tid==0!
    # =========================================================================
    def emit_ple_ngram_lookup_m1(self, name="ple_ngram_lookup_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_TablePtrs,", # [128] u64 device-mapped pointers to shard_0..127!
            "    .param .u64 p_TokPtr,",    # [1] i32 current token id
            "    .param .u64 p_Hist,",      # [2] i32 previous 2 tokens [t_{n-2}, t_{n-1}] (updated!)
            "    .param .u64 p_Mult,",      # [3] i64
            "    .param .u64 p_Sizes,",     # [16] i64
            "    .param .u64 p_Offs,",      # [16] i64
            "    .param .f32 p_Scale,",     # scalar ple_scale
            "    .param .u32 p_EosId,",     # 248044
            "    .param .u64 p_OutF16",     # [2048] f16
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_Tbls, [p_TablePtrs];")
        self.emit("    ld.param.u64 %rd_TP, [p_TokPtr];")
        self.emit("    ld.param.u64 %rd_Hist, [p_Hist];")
        self.emit("    ld.param.u64 %rd_Mult, [p_Mult];")
        self.emit("    ld.param.u64 %rd_Sz, [p_Sizes];")
        self.emit("    ld.param.u64 %rd_Of, [p_Offs];")
        self.emit("    ld.param.f32 %f_sc, [p_Scale];")
        self.emit("    ld.param.u32 %r_eos, [p_EosId];")
        self.emit("    ld.param.u64 %rd_Out, [p_OutF16];")

        self.emit("    mov.u32 %r_h, %ctaid.x;")
        self.emit("    mov.u32 %r_d, %tid.x;")
        self.emit("    ld.global.u32 %r_t0, [%rd_TP];")
        self.emit("    ld.global.u32 %r_hm2, [%rd_Hist];")
        self.emit("    ld.global.u32 %r_hm1, [%rd_Hist+4];")

        # Shift-right-ignore-eos:
        # if t_{n-1} == eos: t1 = eos, t2 = eos
        # else: t1 = t_{n-1}, t2 = (t_{n-2} == eos ? eos : t_{n-2})  (note if t_{n-2} == eos it's already eos!)
        self.emit("    setp.eq.u32 %p_e1, %r_hm1, %r_eos;")
        self.emit("    selp.u32 %r_t1, %r_eos, %r_hm1, %p_e1;")
        self.emit("    selp.u32 %r_t2, %r_eos, %r_hm2, %p_e1;")

        # Update hist AFTER reading (only h==0, d==0? Wait: race with other CTAs reading Hist!
        # Better: update Hist in ple_gate_conv_add_m1 which runs AFTER this kernel!)

        # Compute 64-bit hash!
        self.emit("    cvt.s64.s32 %rd_t0, %r_t0;")
        self.emit("    cvt.s64.s32 %rd_t1, %r_t1;")
        self.emit("    cvt.s64.s32 %rd_t2, %r_t2;")
        self.emit("    ld.global.u64 %rd_m0, [%rd_Mult];")
        self.emit("    ld.global.u64 %rd_m1, [%rd_Mult+8];")
        self.emit("    ld.global.u64 %rd_m2, [%rd_Mult+16];")
        self.emit("    mul.lo.s64 %rd_x0, %rd_t0, %rd_m0;")
        self.emit("    mul.lo.s64 %rd_x1, %rd_t1, %rd_m1;")
        self.emit("    xor.b64 %rd_m2v, %rd_x0, %rd_x1;")
        self.emit("    mul.lo.s64 %rd_x2, %rd_t2, %rd_m2;")
        self.emit("    xor.b64 %rd_m3v, %rd_m2v, %rd_x2;")
        self.emit("    setp.lt.u32 %p_h2, %r_h, 8;")
        self.emit("    selp.b64 %rd_mix, %rd_m2v, %rd_m3v, %p_h2;")

        # Python/PyTorch remainder on signed int64: ((mix % sz) + sz) % sz
        self.emit("    mul.wide.u32 %rd_ho, %r_h, 8;")
        self.emit("    add.u64 %rd_szp, %rd_Sz, %rd_ho;")
        self.emit("    add.u64 %rd_ofp, %rd_Of, %rd_ho;")
        self.emit("    ld.global.s64 %rd_sz, [%rd_szp];")
        self.emit("    ld.global.s64 %rd_of, [%rd_ofp];")
        self.emit("    rem.s64 %rd_rem, %rd_mix, %rd_sz;")
        self.emit("    setp.lt.s64 %p_neg, %rd_rem, 0;")
        self.emit("    add.s64 %rd_rem2, %rd_rem, %rd_sz;")
        self.emit("    selp.b64 %rd_rem, %rd_rem2, %rd_rem, %p_neg;")
        self.emit("    add.u64 %rd_gid, %rd_rem, %rd_of;")

        # shard = gid / 1250028, loc = gid % 1250028
        self.emit("    div.u64 %rd_sh, %rd_gid, 1250028;")
        self.emit("    rem.u64 %rd_loc, %rd_gid, 1250028;")
        self.emit("    shl.b64 %rd_sho, %rd_sh, 3;")
        self.emit("    add.u64 %rd_tp, %rd_Tbls, %rd_sho;")
        self.emit("    ld.global.u64 %rd_base, [%rd_tp];")
        self.emit("    shl.b64 %rd_lo, %rd_loc, 7;")  # * 128 bytes/row
        self.emit("    cvt.u64.u32 %rd_do, %r_d;")
        self.emit("    add.u64 %rd_ptr, %rd_base, %rd_lo;")
        self.emit("    add.u64 %rd_ptr, %rd_ptr, %rd_do;")
        # Load 1 byte F8_E4M3 (signed!) -> convert to FP32!
        # E4M3 signed: sign = (b & 0x80) << 8, mag = (b & 0x7F) << 7 -> fp16 * 256.0!
        self.emit("    ld.global.u8 %r_b, [%rd_ptr];")
        self.emit("    and.b32 %r_sg, %r_b, 128;")
        self.emit("    shl.b32 %r_sg, %r_sg, 8;")
        self.emit("    and.b32 %r_mg, %r_b, 127;")
        self.emit("    shl.b32 %r_mg, %r_mg, 7;")
        self.emit("    or.b32 %r_h16, %r_sg, %r_mg;")
        self.emit("    cvt.u16.u32 %h_v, %r_h16;")
        self.emit("    cvt.f32.f16 %f_v, %h_v;")
        self.emit("    mul.f32 %f_v, %f_v, 0f43800000;")  # * 256.0
        self.emit("    mul.f32 %f_v, %f_v, %f_sc;")
        self.emit("    cvt.rn.f16.f32 %h_out, %f_v;")

        self.emit("    mad.lo.u32 %r_oi, %r_h, 128, %r_d;")
        self.emit("    mul.wide.u32 %rd_oo, %r_oi, 2;")
        self.emit("    add.u64 %rd_op, %rd_Out, %rd_oo;")
        self.emit("    st.global.u16 [%rd_op], %h_out;")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 3. PLE GATE + DILATED CONV1D (k=4, dilation=3, state=9) + ADD TO X4 (M=1)
    #    Grid = (4, 1, 1) (1 CTA per stream c=0..3), Block = 256 threads (8 elems/thread)
    #    Also updates ple_tok_hist[2] on cta==0, tid==0!
    # =========================================================================
    def emit_ple_gate_conv_add_m1(self, name="ple_gate_conv_add_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_X4,",       # [4, 2048] f32 (in/out!)
            "    .param .u64 p_KV,",       # [10240] f32 (kp[8192] + vp[2048] from gemv_w8!)
            "    .param .u64 p_NormK,",    # [8192] bf16
            "    .param .u64 p_NormQ,",    # [8192] bf16
            "    .param .u64 p_NormC,",    # [8192] bf16
            "    .param .u64 p_ConvW,",    # [8192, 4] bf16
            "    .param .u64 p_ConvSt,",   # [8192, 9] f32 (in/out shift state!)
            "    .param .u64 p_TokPtr,",   # [1] i32
            "    .param .u64 p_Hist",      # [2] i32 (updated here!)
            ") {",
        ], smem_bytes=128)

        self.emit("    ld.param.u64 %rd_X4, [p_X4];")
        self.emit("    ld.param.u64 %rd_KV, [p_KV];")
        self.emit("    ld.param.u64 %rd_NK, [p_NormK];")
        self.emit("    ld.param.u64 %rd_NQ, [p_NormQ];")
        self.emit("    ld.param.u64 %rd_NC, [p_NormC];")
        self.emit("    ld.param.u64 %rd_CW, [p_ConvW];")
        self.emit("    ld.param.u64 %rd_CS, [p_ConvSt];")
        self.emit("    ld.param.u64 %rd_TP, [p_TokPtr];")
        self.emit("    ld.param.u64 %rd_Hist, [p_Hist];")

        self.emit("    mov.u32 %r_c, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")

        # Update token history on c==0, tid==0
        self.emit("    or.b32 %r_cz, %r_c, %r_tid;")
        self.emit("    setp.eq.u32 %p_u0, %r_cz, 0;")
        l_nh = self.lbl("nh")
        self.emit(f"    @!%p_u0 bra {l_nh};")
        self.emit("    ld.global.u32 %r_hm1, [%rd_Hist+4];")
        self.emit("    ld.global.u32 %r_t0, [%rd_TP];")
        self.emit("    st.global.u32 [%rd_Hist], %r_hm1;")
        self.emit("    st.global.u32 [%rd_Hist+4], %r_t0;")
        self.emit(f"{l_nh}:")

        # Each thread loads 8 elements: d = tid*4 + {0..3} and d = 1024 + tid*4 + {0..3}
        self.emit("    mul.wide.u32 %rd_cs4, %r_c, 8192;")
        self.emit("    mul.wide.u32 %rd_t16, %r_tid, 16;")
        self.emit("    add.u64 %rd_xp, %rd_X4, %rd_cs4;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    add.u64 %rd_kp, %rd_KV, %rd_cs4;")
        self.emit("    add.u64 %rd_kp, %rd_kp, %rd_t16;")
        self.emit("    add.u64 %rd_vp, %rd_KV, 32768;")  # 8192 * 4
        self.emit("    add.u64 %rd_vp, %rd_vp, %rd_t16;")

        self.emit("    ld.global.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_xp];")
        self.emit("    ld.global.v4.f32 {%f_q4, %f_q5, %f_q6, %f_q7}, [%rd_xp+4096];")
        self.emit("    ld.global.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_kp];")
        self.emit("    ld.global.v4.f32 {%f_k4, %f_k5, %f_k6, %f_k7}, [%rd_kp+4096];")
        self.emit("    ld.global.v4.f32 {%f_v0, %f_v1, %f_v2, %f_v3}, [%rd_vp];")
        self.emit("    ld.global.v4.f32 {%f_v4, %f_v5, %f_v6, %f_v7}, [%rd_vp+4096];")

        def emit_cta_sum(reg_f, sm_off):
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, {reg_f}, {off}, 31, 0xffffffff;")
                self.emit(f"    add.f32 {reg_f}, {reg_f}, %f_sh;")
            self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
            l_s = self.lbl("smw")
            self.emit(f"    @!%p_l0 bra {l_s};")
            self.emit(f"    mov.u64 %rd_sm, smem+{sm_off};")
            self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_wo;")
            self.emit(f"    st.shared.f32 [%rd_sm], {reg_f};")
            self.emit(f"{l_s}:")
            self.emit("    bar.sync 0;")
            self.emit(f"    mov.u64 %rd_sm, smem+{sm_off};")
            self.emit(f"    ld.shared.f32 {reg_f}, [%rd_sm];")
            for w in range(1, 8):
                self.emit(f"    ld.shared.f32 %f_sh, [%rd_sm+{w*4}];")
                self.emit(f"    add.f32 {reg_f}, {reg_f}, %f_sh;")

        # RMS of q and k
        self.emit("    mov.f32 %f_ssq, 0f00000000; mov.f32 %f_ssk, 0f00000000;")
        for i in range(8):
            self.emit(f"    fma.rn.f32 %f_ssq, %f_q{i}, %f_q{i}, %f_ssq;")
            self.emit(f"    fma.rn.f32 %f_ssk, %f_k{i}, %f_k{i}, %f_ssk;")
        emit_cta_sum("%f_ssq", 0)
        emit_cta_sum("%f_ssk", 32)
        self.emit("    mul.f32 %f_ssq, %f_ssq, 0f3A000000; add.f32 %f_ssq, %f_ssq, 0f358637BD; rsqrt.approx.f32 %f_rq, %f_ssq;")
        self.emit("    mul.f32 %f_ssk, %f_ssk, 0f3A000000; add.f32 %f_ssk, %f_ssk, 0f358637BD; rsqrt.approx.f32 %f_rk, %f_ssk;")

        # Dot(norm_k(k), norm_q(q)) -> gate
        self.emit("    mul.wide.u32 %rd_cs2, %r_c, 4096;")
        self.emit("    mul.wide.u32 %rd_t8, %r_tid, 8;")
        self.emit("    add.u64 %rd_nqp, %rd_NQ, %rd_cs2; add.u64 %rd_nqp, %rd_nqp, %rd_t8;")
        self.emit("    add.u64 %rd_nkp, %rd_NK, %rd_cs2; add.u64 %rd_nkp, %rd_nkp, %rd_t8;")
        self.emit("    mov.f32 %f_dot, 0f00000000;")
        for half_idx, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.v2.u32 {{%r_nq0, %r_nq1}}, [%rd_nqp+{boff}];")
            self.emit(f"    ld.global.v2.u32 {{%r_nk0, %r_nk1}}, [%rd_nkp+{boff}];")
            for k in range(4):
                r_q = "%r_nq0" if k < 2 else "%r_nq1"
                r_k = "%r_nk0" if k < 2 else "%r_nk1"
                if k % 2 == 0:
                    self.emit(f"    shl.b32 %r_wq, {r_q}, 16; shl.b32 %r_wk, {r_k}, 16;")
                else:
                    self.emit(f"    and.b32 %r_wq, {r_q}, 0xFFFF0000; and.b32 %r_wk, {r_k}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_wq, %r_wq; add.f32 %f_wq, %f_wq, 0f3F800000;")
                self.emit("    mov.b32 %f_wk, %r_wk; add.f32 %f_wk, %f_wk, 0f3F800000;")
                self.emit(f"    mul.f32 %f_tq, %f_q{half_idx+k}, %f_rq; mul.f32 %f_tq, %f_tq, %f_wq;")
                self.emit(f"    mul.f32 %f_tk, %f_k{half_idx+k}, %f_rk; mul.f32 %f_tk, %f_tk, %f_wk;")
                self.emit("    fma.rn.f32 %f_dot, %f_tq, %f_tk, %f_dot;")
        emit_cta_sum("%f_dot", 64)
        # gate = dot / sqrt(2048); gate = sign(gate) * sqrt(max(|gate|, 1e-6)); sig_g = sigmoid(gate)
        self.emit("    mul.f32 %f_g, %f_dot, 0f3CB504F3;")  # 1 / sqrt(2048) = 0.0220970869
        self.emit("    abs.f32 %f_ga, %f_g;")
        self.emit("    max.f32 %f_ga, %f_ga, 0f358637BD;")
        self.emit("    sqrt.approx.f32 %f_gsq, %f_ga;")
        self.emit("    setp.lt.f32 %p_gn, %f_g, 0f00000000;")
        self.emit("    neg.f32 %f_gsqn, %f_gsq;")
        self.emit("    selp.f32 %f_g, %f_gsqn, %f_gsq, %p_gn;")
        self.emit_fast_sigmoid("%f_sg", "%f_g")

        # gv = sg * v; norm_conv(gv)
        self.emit("    mov.f32 %f_ssg, 0f00000000;")
        for i in range(8):
            self.emit(f"    mul.f32 %f_gv{i}, %f_v{i}, %f_sg;")
            self.emit(f"    fma.rn.f32 %f_ssg, %f_gv{i}, %f_gv{i}, %f_ssg;")
        emit_cta_sum("%f_ssg", 0)
        self.emit("    mul.f32 %f_ssg, %f_ssg, 0f3A000000; add.f32 %f_ssg, %f_ssg, 0f358637BD; rsqrt.approx.f32 %f_rgv, %f_ssg;")

        # Apply norm_conv, dilated conv1d (taps: state[0]*w0 + state[3]*w1 + state[6]*w2 + gvn*w3), shift state, add gv + silu(conv) to q (x4)!
        self.emit("    add.u64 %rd_ncp, %rd_NC, %rd_cs2; add.u64 %rd_ncp, %rd_ncp, %rd_t8;")
        for half_idx, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.v2.u32 {{%r_nc0, %r_nc1}}, [%rd_ncp+{boff}];")
            for k in range(4):
                elem_i = half_idx + k
                r_nc = "%r_nc0" if k < 2 else "%r_nc1"
                if k % 2 == 0:
                    self.emit(f"    shl.b32 %r_wc, {r_nc}, 16;")
                else:
                    self.emit(f"    and.b32 %r_wc, {r_nc}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_wc, %r_wc; add.f32 %f_wc, %f_wc, 0f3F800000;")
                self.emit(f"    mul.f32 %f_gvn, %f_gv{elem_i}, %f_rgv; mul.f32 %f_gvn, %f_gvn, %f_wc;")

                # Channel ch = c * 2048 + (half_idx ? 1024 : 0) + tid * 4 + k
                d_base = 1024 if half_idx else 0
                self.emit(f"    mad.lo.u32 %r_ch, %r_c, 2048, {d_base + k};")
                self.emit("    mad.lo.u32 %r_ch, %r_tid, 4, %r_ch;")
                # ConvW[ch, 0..3] bf16 (stride 8 B)
                self.emit("    mul.wide.u32 %rd_cwo, %r_ch, 8;")
                self.emit("    add.u64 %rd_cwp, %rd_CW, %rd_cwo;")
                self.emit("    ld.global.v2.u32 {%r_cw01, %r_cw23}, [%rd_cwp];")
                # ConvSt[ch, 0..8] f32 (stride 36 B)
                self.emit("    mul.wide.u32 %rd_cso, %r_ch, 36;")
                self.emit("    add.u64 %rd_csp, %rd_CS, %rd_cso;")
                for si in range(9):
                    self.emit(f"    ld.global.f32 %f_cs{si}, [%rd_csp+{si*4}];")
                # Shift state: cs[0..7] = cs[1..8], cs[8] = gvn
                for si in range(8):
                    self.emit(f"    st.global.f32 [%rd_csp+{si*4}], %f_cs{si+1};")
                self.emit("    st.global.f32 [%rd_csp+32], %f_gvn;")

                # Extract 4 bf16 weights & convolve cs0*w0 + cs3*w1 + cs6*w2 + gvn*w3
                self.emit("    shl.b32 %r_t, %r_cw01, 16; mov.b32 %f_w0, %r_t;")
                self.emit("    and.b32 %r_t, %r_cw01, 0xFFFF0000; mov.b32 %f_w1, %r_t;")
                self.emit("    shl.b32 %r_t, %r_cw23, 16; mov.b32 %f_w2, %r_t;")
                self.emit("    and.b32 %r_t, %r_cw23, 0xFFFF0000; mov.b32 %f_w3, %r_t;")
                self.emit("    mul.f32 %f_co, %f_cs0, %f_w0;")
                self.emit("    fma.rn.f32 %f_co, %f_cs3, %f_w1, %f_co;")
                self.emit("    fma.rn.f32 %f_co, %f_cs6, %f_w2, %f_co;")
                self.emit("    fma.rn.f32 %f_co, %f_gvn, %f_w3, %f_co;")
                self.emit_fast_silu("%f_co", "%f_co", "%f_tmp")
                self.emit(f"    add.f32 %f_q{elem_i}, %f_q{elem_i}, %f_gv{elem_i};")
                self.emit(f"    add.f32 %f_q{elem_i}, %f_q{elem_i}, %f_co;")

        self.emit("    st.global.v4.f32 [%rd_xp], {%f_q0, %f_q1, %f_q2, %f_q3};")
        self.emit("    st.global.v4.f32 [%rd_xp+4096], {%f_q4, %f_q5, %f_q6, %f_q7};")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 4. GDN STAGE 1: in_proj_a/b + decay/beta + causal Conv1D + SiLU + Q/K L2Norm (M=1)
    #    Grid = (96, 1, 1), Block = 128 threads:
    #      - CTAs 0..31:  in_proj_a[h] & in_proj_b[h] (BF16 [64, 2048]) -> decay[h], beta[h]!
    #      - CTAs 32..47: Q heads 0..15 (128 dims each): Conv1D + SiLU + L2Norm / sqrt(128) -> Q_norm[16, 128]!
    #      - CTAs 48..63: K heads 0..15 (128 dims each): Conv1D + SiLU + L2Norm -> K_norm[16, 128]!
    #      - CTAs 64..95: V heads 0..31 (128 dims each): Conv1D + SiLU -> V_conv[32, 128]!
    #    ONE SINGLE LAUNCH for all of GDN pre-recurrence! (~3 us total!)
    # =========================================================================
    def emit_gdn_pre_recur_m1(self, name="gdn_pre_recur_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_HIn,",      # [2048] f16 (for a/b proj)
            "    .param .u64 p_ABW,",      # [64, 2048] bf16 (a: 0..31, b: 32..63)
            "    .param .u64 p_ALog,",     # [32] f32
            "    .param .u64 p_DtBias,",   # [32] f32
            "    .param .u64 p_QKVZ,",     # [12288] f32 (from W4 GEMV: qkv 0..8191, z 8192..12287)
            "    .param .u64 p_ConvW,",    # [8192, 4] bf16
            "    .param .u64 p_ConvSt,",   # [8192, 3] f32 (in/out!)
            "    .param .u64 p_QOut,",     # [16, 128] f32
            "    .param .u64 p_KOut,",     # [16, 128] f32
            "    .param .u64 p_VOut,",     # [32, 128] f32
            "    .param .u64 p_Decay,",    # [32] f32
            "    .param .u64 p_Beta",      # [32] f32
            ") {",
        ], smem_bytes=32)

        self.emit("    ld.param.u64 %rd_HIn, [p_HIn];")
        self.emit("    ld.param.u64 %rd_ABW, [p_ABW];")
        self.emit("    ld.param.u64 %rd_ALog, [p_ALog];")
        self.emit("    ld.param.u64 %rd_DtB, [p_DtBias];")
        self.emit("    ld.param.u64 %rd_QKVZ, [p_QKVZ];")
        self.emit("    ld.param.u64 %rd_CW, [p_ConvW];")
        self.emit("    ld.param.u64 %rd_CS, [p_ConvSt];")
        self.emit("    ld.param.u64 %rd_QO, [p_QOut];")
        self.emit("    ld.param.u64 %rd_KO, [p_KOut];")
        self.emit("    ld.param.u64 %rd_VO, [p_VOut];")
        self.emit("    ld.param.u64 %rd_Dec, [p_Decay];")
        self.emit("    ld.param.u64 %rd_Bet, [p_Beta];")

        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")

        l_conv = self.lbl("conv_branch")
        l_exit = self.lbl("exit")
        self.emit("    setp.ge.u32 %p_cb, %r_cta, 32;")
        self.emit(f"    @%p_cb bra {l_conv};")

        # -------- CTAs 0..31: a[h] & b[h] BF16 dot with HIn[2048] f16 -> decay[h], beta[h] --------
        # 128 threads x 16 elements = 2048!
        self.emit("    mul.wide.u32 %rd_ar, %r_cta, 4096;")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 32;")  # 16 elements * 2 B = 32 B
        self.emit("    add.u64 %rd_ap, %rd_ABW, %rd_ar; add.u64 %rd_ap, %rd_ap, %rd_to;")
        self.emit("    add.u64 %rd_bp, %rd_ap, 131072;")  # 32 * 4096
        self.emit("    add.u64 %rd_xp, %rd_HIn, %rd_to;")
        self.emit("    mov.f32 %f_da, 0f00000000; mov.f32 %f_db, 0f00000000;")
        for blk in (0, 16):
            self.emit(f"    ld.global.ca.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_xp+{blk}];")
            self.emit(f"    ld.global.cs.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_ap+{blk}];")
            self.emit(f"    ld.global.cs.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%rd_bp+{blk}];")
            for k in range(4):
                self.emit(f"    mov.b32 {{%h_x0, %h_x1}}, %r_x{k};")
                self.emit("    cvt.f32.f16 %f_x0, %h_x0; cvt.f32.f16 %f_x1, %h_x1;")
                self.emit(f"    shl.b32 %r_t0, %r_a{k}, 16; mov.b32 %f_w0, %r_t0;")
                self.emit(f"    and.b32 %r_t1, %r_a{k}, 0xFFFF0000; mov.b32 %f_w1, %r_t1;")
                self.emit("    fma.rn.f32 %f_da, %f_x0, %f_w0, %f_da; fma.rn.f32 %f_da, %f_x1, %f_w1, %f_da;")
                self.emit(f"    shl.b32 %r_t0, %r_b{k}, 16; mov.b32 %f_w0, %r_t0;")
                self.emit(f"    and.b32 %r_t1, %r_b{k}, 0xFFFF0000; mov.b32 %f_w1, %r_t1;")
                self.emit("    fma.rn.f32 %f_db, %f_x0, %f_w0, %f_db; fma.rn.f32 %f_db, %f_x1, %f_w1, %f_db;")
        # Reduce across 4 warps (128 threads)
        for acc, sm_off in (("%f_da", 0), ("%f_db", 16)):
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, {acc}, {off}, 31, 0xffffffff;")
                self.emit(f"    add.f32 {acc}, {acc}, %f_sh;")
            self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
            l_w = self.lbl("abw")
            self.emit(f"    @!%p_l0 bra {l_w};")
            self.emit(f"    mov.u64 %rd_sm, smem+{sm_off};")
            self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_wo;")
            self.emit(f"    st.shared.f32 [%rd_sm], {acc};")
            self.emit(f"{l_w}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
        self.emit(f"    @!%p_t0 bra {l_exit};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    ld.shared.f32 %f_da, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_da, %f_da, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+8]; add.f32 %f_da, %f_da, %f_t; ld.shared.f32 %f_t, [%rd_sm+12]; add.f32 %f_da, %f_da, %f_t;")
        self.emit("    ld.shared.f32 %f_db, [%rd_sm+16]; ld.shared.f32 %f_t, [%rd_sm+20]; add.f32 %f_db, %f_db, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+24]; add.f32 %f_db, %f_db, %f_t; ld.shared.f32 %f_t, [%rd_sm+28]; add.f32 %f_db, %f_db, %f_t;")

        # beta = sigmoid(db)
        self.emit_fast_sigmoid("%f_beta", "%f_db")
        # g = -exp(A_log) * softplus(da + dt_bias); decay = exp(g)
        # softplus(z) = z > 20 ? z : log(1 + exp(z))  (use ln(2) * lg2(1 + ex2(z * log2e)))
        self.emit("    mul.wide.u32 %rd_ho, %r_cta, 4;")
        self.emit("    add.u64 %rd_alp, %rd_ALog, %rd_ho; ld.global.f32 %f_al, [%rd_alp];")
        self.emit("    add.u64 %rd_dtp, %rd_DtB, %rd_ho; ld.global.f32 %f_dtb, [%rd_dtp];")
        self.emit("    add.f32 %f_z, %f_da, %f_dtb;")
        self.emit("    setp.gt.f32 %p_sp, %f_z, 0f41A00000;")  # > 20.0
        self.emit("    mul.f32 %f_e, %f_z, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_e, %f_e;")
        self.emit("    add.f32 %f_e, %f_e, 0f3F800000; lg2.approx.ftz.f32 %f_e, %f_e;")
        self.emit("    mul.f32 %f_sp, %f_e, 0f3F317218;")  # * ln(2)
        self.emit("    selp.f32 %f_sp, %f_z, %f_sp, %p_sp;")
        self.emit("    mul.f32 %f_ea, %f_al, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_ea, %f_ea;")
        self.emit("    mul.f32 %f_g, %f_ea, %f_sp; neg.f32 %f_g, %f_g;")
        self.emit("    mul.f32 %f_dec, %f_g, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_dec, %f_dec;")

        self.emit("    add.u64 %rd_dp, %rd_Dec, %rd_ho; st.global.f32 [%rd_dp], %f_dec;")
        self.emit("    add.u64 %rd_bp2, %rd_Bet, %rd_ho; st.global.f32 [%rd_bp2], %f_beta;")
        self.emit(f"    bra {l_exit};")

        # -------- CTAs 32..95: 64 heads of 128 channels (0..15=Q, 16..31=K, 32..63=V) --------
        self.emit(f"{l_conv}:")
        self.emit("    sub.u32 %r_ch_blk, %r_cta, 32;")  # 0..63
        self.emit("    mad.lo.u32 %r_ch, %r_ch_blk, 128, %r_tid;")
        self.emit("    mul.wide.u32 %rd_qo, %r_ch, 4;")
        self.emit("    add.u64 %rd_qp, %rd_QKVZ, %rd_qo;")
        self.emit("    ld.global.f32 %f_x, [%rd_qp];")
        # ConvSt[ch, 0..2] f32 (stride 12 B)
        self.emit("    mul.wide.u32 %rd_cso, %r_ch, 12;")
        self.emit("    add.u64 %rd_csp, %rd_CS, %rd_cso;")
        self.emit("    ld.global.f32 %f_s0, [%rd_csp];")
        self.emit("    ld.global.f32 %f_s1, [%rd_csp+4];")
        self.emit("    ld.global.f32 %f_s2, [%rd_csp+8];")
        self.emit("    st.global.f32 [%rd_csp], %f_s1;")
        self.emit("    st.global.f32 [%rd_csp+4], %f_s2;")
        self.emit("    st.global.f32 [%rd_csp+8], %f_x;")
        # ConvW[ch, 0..3] bf16 (stride 8 B)
        self.emit("    mul.wide.u32 %rd_cwo, %r_ch, 8;")
        self.emit("    add.u64 %rd_cwp, %rd_CW, %rd_cwo;")
        self.emit("    ld.global.v2.u32 {%r_w01, %r_w23}, [%rd_cwp];")
        self.emit("    shl.b32 %r_t, %r_w01, 16; mov.b32 %f_w0, %r_t;")
        self.emit("    and.b32 %r_t, %r_w01, 0xFFFF0000; mov.b32 %f_w1, %r_t;")
        self.emit("    shl.b32 %r_t, %r_w23, 16; mov.b32 %f_w2, %r_t;")
        self.emit("    and.b32 %r_t, %r_w23, 0xFFFF0000; mov.b32 %f_w3, %r_t;")
        self.emit("    mul.f32 %f_co, %f_s0, %f_w0;")
        self.emit("    fma.rn.f32 %f_co, %f_s1, %f_w1, %f_co;")
        self.emit("    fma.rn.f32 %f_co, %f_s2, %f_w2, %f_co;")
        self.emit("    fma.rn.f32 %f_co, %f_x, %f_w3, %f_co;")
        self.emit_fast_silu("%f_co", "%f_co", "%f_tmp")

        # If V (ch_blk >= 32): store directly to VOut[(ch_blk - 32)*128 + tid]!
        self.emit("    setp.ge.u32 %p_v, %r_ch_blk, 32;")
        l_qk = self.lbl("qk_norm")
        self.emit(f"    @!%p_v bra {l_qk};")
        self.emit("    sub.u32 %r_vch, %r_ch, 4096;")
        self.emit("    mul.wide.u32 %rd_vo, %r_vch, 4;")
        self.emit("    add.u64 %rd_vp, %rd_VO, %rd_vo;")
        self.emit("    st.global.f32 [%rd_vp], %f_co;")
        self.emit(f"    bra {l_exit};")

        # Q or K: L2 norm across 128 threads (4 warps)!
        self.emit(f"{l_qk}:")
        self.emit("    mul.f32 %f_sq, %f_co, %f_co;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_sq, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_sq, %f_sq, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_qw = self.lbl("qw")
        self.emit(f"    @!%p_l0 bra {l_qw};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sm], %f_sq;")
        self.emit(f"{l_qw}:")
        self.emit("    bar.sync 0;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    ld.shared.f32 %f_sq, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+8]; add.f32 %f_sq, %f_sq, %f_t; ld.shared.f32 %f_t, [%rd_sm+12]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    add.f32 %f_sq, %f_sq, 0f358637BD;")  # + 1e-6
        self.emit("    rsqrt.approx.f32 %f_rn, %f_sq;")
        self.emit("    mul.f32 %f_co, %f_co, %f_rn;")
        self.emit("    setp.lt.u32 %p_q, %r_ch_blk, 16;")
        l_isk = self.lbl("isk")
        self.emit(f"    @!%p_q bra {l_isk};")
        self.emit("    mul.f32 %f_co, %f_co, 0f3DB504F3;")  # * 1/sqrt(128) = 0.0883883476
        self.emit("    add.u64 %rd_op, %rd_QO, %rd_qo;")
        self.emit("    st.global.f32 [%rd_op], %f_co;")
        self.emit(f"    bra {l_exit};")
        self.emit(f"{l_isk}:")
        self.emit("    sub.u32 %r_kch, %r_ch, 2048;")
        self.emit("    mul.wide.u32 %rd_ko, %r_kch, 4;")
        self.emit("    add.u64 %rd_op, %rd_KO, %rd_ko;")
        self.emit("    st.global.f32 [%rd_op], %f_co;")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 5. GDN STAGE 2: SINGLE-PASS IN-REGISTER GATED DELTA RULE + GATED RMSNORM (M=1)
    #    State S: [32, 128_k, 128_v] in FP32 (or BF16 if state_bf16=True!)
    #    Grid = (256, 1, 1) = 32 V-heads x 8 v-blocks (16 v-cols each!), Block = 128 threads:
    #      tid = k_grp * 16 + v_loc  (k_grp in 0..7 -> handles 16 k-rows!, v_loc in 0..15)
    #      Wait: 16 consecutive threads share the SAME k_row and read 16 consecutive v-cols ->
    #      100.0% COALESCED 64B/128B DRAM LOADS & STORES!
    #      Each thread holds ONLY 16 floats of S in registers (ZERO spills!) ->
    #      EXACTLY 1 DRAM READ + 1 DRAM WRITE OF S!
    # =========================================================================
    def emit_gdn_delta_recur_m1(self, name="gdn_delta_recur_f32_m1", state_bf16=False):
        # SMEM: q[128] (512B) + k[128] (512B) + red[8][16] (512B) = 1536 B!
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_S,",      # [32, 128, 128] f32 or u16 (BF16)
            "    .param .u64 p_Q,",      # [16, 128] f32
            "    .param .u64 p_K,",      # [16, 128] f32
            "    .param .u64 p_V,",      # [32, 128] f32
            "    .param .u64 p_Decay,",  # [32] f32
            "    .param .u64 p_Beta,",   # [32] f32
            "    .param .u64 p_Out",     # [32, 128] f32 (core_o before gated norm)
            ") {",
        ], smem_bytes=1536)

        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_Q, [p_Q];")
        self.emit("    ld.param.u64 %rd_K, [p_K];")
        self.emit("    ld.param.u64 %rd_V, [p_V];")
        self.emit("    ld.param.u64 %rd_Dec, [p_Decay];")
        self.emit("    ld.param.u64 %rd_Bet, [p_Beta];")
        self.emit("    ld.param.u64 %rd_Out, [p_Out];")

        # cta = h * 8 + vb  (h in 0..31, vb in 0..7)
        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_h, %r_cta, 3;")
        self.emit("    and.b32 %r_vb, %r_cta, 7;")
        self.emit("    shr.u32 %r_kh, %r_h, 1;")       # Q/K head = h // 2
        self.emit("    shr.u32 %r_kgrp, %r_tid, 4;")   # 0..7
        self.emit("    and.b32 %r_vloc, %r_tid, 15;")  # 0..15

        # Load q[kh, 0..127] and k[kh, 0..127] into smem[0..512) and smem[512..1024)
        self.emit("    mad.lo.u32 %r_qki, %r_kh, 128, %r_tid;")
        self.emit("    mul.wide.u32 %rd_qko, %r_qki, 4;")
        self.emit("    add.u64 %rd_qp, %rd_Q, %rd_qko; ld.global.ca.f32 %f_tq, [%rd_qp];")
        self.emit("    add.u64 %rd_kp, %rd_K, %rd_qko; ld.global.ca.f32 %f_tk, [%rd_kp];")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 4;")
        self.emit("    mov.u64 %rd_smq, smem; add.u64 %rd_smq, %rd_smq, %rd_to;")
        self.emit("    st.shared.f32 [%rd_smq], %f_tq;")
        self.emit("    st.shared.f32 [%rd_smq+512], %f_tk;")
        self.emit("    bar.sync 0;")

        # Load decay[h], beta[h], v[h, vb*16 + vloc]
        self.emit("    mul.wide.u32 %rd_ho, %r_h, 4;")
        self.emit("    add.u64 %rd_dp, %rd_Dec, %rd_ho; ld.global.ca.f32 %f_dec, [%rd_dp];")
        self.emit("    add.u64 %rd_bp, %rd_Bet, %rd_ho; ld.global.ca.f32 %f_bet, [%rd_bp];")
        self.emit("    shl.b32 %r_vcol, %r_vb, 4; add.u32 %r_vcol, %r_vcol, %r_vloc;")
        self.emit("    mad.lo.u32 %r_vi, %r_h, 128, %r_vcol;")
        self.emit("    mul.wide.u32 %rd_vo, %r_vi, 4;")
        self.emit("    add.u64 %rd_vp, %rd_V, %rd_vo; ld.global.ca.f32 %f_v, [%rd_vp];")

        # S base for (h, k = kgrp*16 + i, v = vcol):
        # Stride per k-row = 128 elems (512 B for f32, 256 B for bf16)
        elem_b = 2 if state_bf16 else 4
        row_b = 128 * elem_b
        head_b = 16384 * elem_b
        self.emit(f"    mul.wide.u32 %rd_sh, %r_h, {head_b};")
        self.emit(f"    mul.wide.u32 %rd_sk, %r_kgrp, {16 * row_b};")
        self.emit(f"    mul.wide.u32 %rd_sv, %r_vcol, {elem_b};")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_sh;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_sk;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_sv;")

        self.emit("    mov.u64 %rd_km, smem+512;")
        self.emit("    mul.wide.u32 %rd_ko, %r_kgrp, 64;")
        self.emit("    add.u64 %rd_km, %rd_km, %rd_ko;")
        self.emit("    mov.u64 %rd_qm, smem;")
        self.emit("    add.u64 %rd_qm, %rd_qm, %rd_ko;")

        # Pass 1: Load 16 S values -> decay -> compute partial kv_mem!
        self.emit("    mov.f32 %f_kvm, 0f00000000;")
        for i in range(16):
            if state_bf16:
                self.emit(f"    ld.global.cs.u16 %r_sb, [%rd_sp+{i*row_b}];")
                self.emit("    shl.b32 %r_sb, %r_sb, 16;")
                self.emit(f"    mov.b32 %f_s{i}, %r_sb;")
            else:
                self.emit(f"    ld.global.cs.f32 %f_s{i}, [%rd_sp+{i*row_b}];")
            self.emit(f"    mul.f32 %f_s{i}, %f_s{i}, %f_dec;")
            self.emit(f"    ld.shared.f32 %f_kv, [%rd_km+{i*4}];")
            self.emit(f"    fma.rn.f32 %f_kvm, %f_s{i}, %f_kv, %f_kvm;")

        # Reduce kv_mem across 8 kgrp via SMEM[1024..1536) (8 x 16 floats)
        self.emit("    mov.u64 %rd_rm, smem+1024;")
        self.emit("    add.u64 %rd_rm, %rd_rm, %rd_to;")
        self.emit("    st.shared.f32 [%rd_rm], %f_kvm;")
        self.emit("    bar.sync 0;")
        self.emit("    mov.u64 %rd_rv, smem+1024;")
        self.emit("    mul.wide.u32 %rd_vlo, %r_vloc, 4;")
        self.emit("    add.u64 %rd_rv, %rd_rv, %rd_vlo;")
        self.emit("    ld.shared.f32 %f_kvm, [%rd_rv];")
        for g in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_rv+{g*64}];")
            self.emit("    add.f32 %f_kvm, %f_kvm, %f_t;")
        self.emit("    sub.f32 %f_del, %f_v, %f_kvm;")
        self.emit("    mul.f32 %f_del, %f_del, %f_bet;")

        # Pass 2: Rank-1 update S += k * delta, store S back ONCE, compute partial o = S^T q!
        self.emit("    mov.f32 %f_o, 0f00000000;")
        for i in range(16):
            self.emit(f"    ld.shared.f32 %f_kv, [%rd_km+{i*4}];")
            self.emit(f"    ld.shared.f32 %f_qv, [%rd_qm+{i*4}];")
            self.emit(f"    fma.rn.f32 %f_s{i}, %f_kv, %f_del, %f_s{i};")
            self.emit(f"    fma.rn.f32 %f_o, %f_s{i}, %f_qv, %f_o;")
            if state_bf16:
                self.emit(f"    cvt.rn.bf16.f32 %h_sb, %f_s{i};")
                self.emit(f"    st.global.cs.u16 [%rd_sp+{i*row_b}], %h_sb;")
            else:
                self.emit(f"    st.global.cs.f32 [%rd_sp+{i*row_b}], %f_s{i};")

        # Reduce o across 8 kgrp via SMEM[1024..1536)
        self.emit("    bar.sync 0;")
        self.emit("    st.shared.f32 [%rd_rm], %f_o;")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_k0, %r_kgrp, 0;")
        l_done = self.lbl("done")
        self.emit(f"    @!%p_k0 bra {l_done};")
        self.emit("    ld.shared.f32 %f_o, [%rd_rv];")
        for g in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_rv+{g*64}];")
            self.emit("    add.f32 %f_o, %f_o, %f_t;")
        self.emit("    add.u64 %rd_op, %rd_Out, %rd_vo;")
        self.emit("    st.global.f32 [%rd_op], %f_o;")
        self.emit(f"{l_done}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 6. GDN STAGE 3: Gated RMSNorm (w * rmsnorm(o) * sigmoid(z)) -> f16[4096]
    #    Grid = (32, 1, 1), Block = 128 threads
    # =========================================================================
    def emit_gdn_gated_norm_m1(self, name="gdn_gated_norm_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_CoreO,",    # [32, 128] f32
            "    .param .u64 p_Z,",        # [32, 128] f32 (at QKVZ + 8192*4!)
            "    .param .u64 p_NormW,",    # [128] bf16 (NOT 1+w! standard w!)
            "    .param .u64 p_OutF16",    # [4096] f16
            ") {",
        ], smem_bytes=16)

        self.emit("    ld.param.u64 %rd_O, [p_CoreO];")
        self.emit("    ld.param.u64 %rd_Z, [p_Z];")
        self.emit("    ld.param.u64 %rd_W, [p_NormW];")
        self.emit("    ld.param.u64 %rd_Out, [p_OutF16];")

        self.emit("    mov.u32 %r_h, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")

        self.emit("    mad.lo.u32 %r_idx, %r_h, 128, %r_tid;")
        self.emit("    mul.wide.u32 %rd_o4, %r_idx, 4;")
        self.emit("    add.u64 %rd_op, %rd_O, %rd_o4; ld.global.f32 %f_o, [%rd_op];")
        self.emit("    add.u64 %rd_zp, %rd_Z, %rd_o4; ld.global.f32 %f_z, [%rd_zp];")

        self.emit("    mul.f32 %f_sq, %f_o, %f_o;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_sq, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_sq, %f_sq, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_w = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {l_w};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sm], %f_sq;")
        self.emit(f"{l_w}:")
        self.emit("    bar.sync 0;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    ld.shared.f32 %f_sq, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+8]; add.f32 %f_sq, %f_sq, %f_t; ld.shared.f32 %f_t, [%rd_sm+12]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    mul.f32 %f_sq, %f_sq, 0f3C000000;")  # / 128.0
        self.emit("    add.f32 %f_sq, %f_sq, 0f358637BD;")  # + 1e-6
        self.emit("    rsqrt.approx.f32 %f_rn, %f_sq;")

        self.emit("    mul.wide.u32 %rd_w2, %r_tid, 2;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_w2; ld.global.u16 %r_wb, [%rd_wp];")
        self.emit("    shl.b32 %r_wb, %r_wb, 16; mov.b32 %f_w, %r_wb;")
        self.emit("    mul.f32 %f_v, %f_o, %f_rn; mul.f32 %f_v, %f_v, %f_w;")
        self.emit_fast_sigmoid("%f_sg", "%f_z")
        self.emit("    mul.f32 %f_v, %f_v, %f_sg;")
        self.emit("    cvt.rn.f16.f32 %h_out, %f_v;")
        self.emit("    mul.wide.u32 %rd_o2, %r_idx, 2;")
        self.emit("    add.u64 %rd_outp, %rd_Out, %rd_o2;")
        self.emit("    st.global.u16 [%rd_outp], %h_out;")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 7. QSA PRE-ATTN: Unpack Q/Gate + Q/K Gemma RMSNorm + Partial RoPE(64) + KV Append
    #    Grid = (20, 1, 1): CTAs 0..15 = Q heads, 16..17 = K heads, 18..19 = V heads
    #    Block = 256 threads (1 thread per head_dim=256!)
    # =========================================================================
    def emit_qsa_norm_rope_kv_m1(self, name="qsa_norm_rope_kv_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_QKV,",     # [9216] f32 (Q+Gate interleaved [16,512]=8192, K [2,256]=512, V [2,256]=512)
            "    .param .u64 p_QNorm,",   # [256] bf16
            "    .param .u64 p_KNorm,",   # [256] bf16
            "    .param .u64 p_Cos,",     # [max_seq, 32] f32 (precomputed cos[pos, 0..31]!)
            "    .param .u64 p_Sin,",     # [max_seq, 32] f32
            "    .param .u64 p_PosPtr,",  # [1] i32 current position!
            "    .param .u64 p_QOut,",    # [16, 256] f32
            "    .param .u64 p_GateOut,", # [16, 256] f32
            "    .param .u64 p_KCache,",  # [max_seq, 2, 256] f16
            "    .param .u64 p_VCache",   # [max_seq, 2, 256] f16
            ") {",
        ], smem_bytes=32 + 256)  # 32B warp reduce + 256B rope[64] f32!

        self.emit("    ld.param.u64 %rd_QKV, [p_QKV];")
        self.emit("    ld.param.u64 %rd_QN, [p_QNorm];")
        self.emit("    ld.param.u64 %rd_KN, [p_KNorm];")
        self.emit("    ld.param.u64 %rd_Cos, [p_Cos];")
        self.emit("    ld.param.u64 %rd_Sin, [p_Sin];")
        self.emit("    ld.param.u64 %rd_Pos, [p_PosPtr];")
        self.emit("    ld.param.u64 %rd_QO, [p_QOut];")
        self.emit("    ld.param.u64 %rd_GO, [p_GateOut];")
        self.emit("    ld.param.u64 %rd_KC, [p_KCache];")
        self.emit("    ld.param.u64 %rd_VC, [p_VCache];")

        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    ld.global.u32 %r_pos, [%rd_Pos];")

        l_v = self.lbl("v_branch")
        l_exit = self.lbl("exit")
        self.emit("    setp.ge.u32 %p_v, %r_cta, 18;")
        self.emit(f"    @%p_v bra {l_v};")

        # Q (cta < 16) or K (cta in 16..17)
        self.emit("    setp.lt.u32 %p_q, %r_cta, 16;")
        l_kload = self.lbl("kload")
        l_doneld = self.lbl("doneld")
        self.emit(f"    @!%p_q bra {l_kload};")
        # Q: interleaved [16, 512]: q at cta*512 + tid, gate at cta*512 + 256 + tid
        self.emit("    mad.lo.u32 %r_qi, %r_cta, 512, %r_tid;")
        self.emit("    mul.wide.u32 %rd_qo, %r_qi, 4;")
        self.emit("    add.u64 %rd_qp, %rd_QKV, %rd_qo;")
        self.emit("    ld.global.f32 %f_x, [%rd_qp];")
        self.emit("    ld.global.f32 %f_g, [%rd_qp+1024];")  # +256*4
        self.emit("    mad.lo.u32 %r_gi, %r_cta, 256, %r_tid;")
        self.emit("    mul.wide.u32 %rd_go, %r_gi, 4;")
        self.emit("    add.u64 %rd_gp, %rd_GO, %rd_go;")
        self.emit("    st.global.f32 [%rd_gp], %f_g;")
        self.emit("    mov.u64 %rd_nw, %rd_QN;")
        self.emit(f"    bra {l_doneld};")
        self.emit(f"{l_kload}:")
        self.emit("    sub.u32 %r_kh, %r_cta, 16;")
        self.emit("    mad.lo.u32 %r_ki, %r_kh, 256, %r_tid;")
        self.emit("    add.u32 %r_ki, %r_ki, 8192;")
        self.emit("    mul.wide.u32 %rd_ko, %r_ki, 4;")
        self.emit("    add.u64 %rd_kp, %rd_QKV, %rd_ko;")
        self.emit("    ld.global.f32 %f_x, [%rd_kp];")
        self.emit("    mov.u64 %rd_nw, %rd_KN;")
        self.emit(f"{l_doneld}:")

        # Gemma RMSNorm across 256 threads
        self.emit("    mul.f32 %f_sq, %f_x, %f_x;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_sq, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_sq, %f_sq, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_w = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {l_w};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sm], %f_sq;")
        self.emit(f"{l_w}:")
        self.emit("    bar.sync 0;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    ld.shared.f32 %f_sq, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    mul.f32 %f_sq, %f_sq, 0f3B800000; add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq;")
        self.emit("    mul.wide.u32 %rd_w2, %r_tid, 2;")
        self.emit("    add.u64 %rd_nwp, %rd_nw, %rd_w2; ld.global.u16 %r_wb, [%rd_nwp];")
        self.emit("    shl.b32 %r_wb, %r_wb, 16; mov.b32 %f_w, %r_wb; add.f32 %f_w, %f_w, 0f3F800000;")
        self.emit("    mul.f32 %f_x, %f_x, %f_rn; mul.f32 %f_x, %f_x, %f_w;")

        # Partial RoPE on first 64 dims via SMEM[32..288)!
        self.emit("    setp.lt.u32 %p_r64, %r_tid, 64;")
        l_nr1 = self.lbl("nr1")
        self.emit(f"    @!%p_r64 bra {l_nr1};")
        self.emit("    mov.u64 %rd_rs, smem+32;")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 4;")
        self.emit("    add.u64 %rd_rs, %rd_rs, %rd_to;")
        self.emit("    st.shared.f32 [%rd_rs], %f_x;")
        self.emit(f"{l_nr1}:")
        self.emit("    bar.sync 0;")
        l_nr2 = self.lbl("nr2")
        self.emit(f"    @!%p_r64 bra {l_nr2};")
        self.emit("    and.b32 %r_ri, %r_tid, 31;")  # freq index 0..31
        self.emit("    mad.lo.u32 %r_ci, %r_pos, 32, %r_ri;")
        self.emit("    mul.wide.u32 %rd_co, %r_ci, 4;")
        self.emit("    add.u64 %rd_cp, %rd_Cos, %rd_co; ld.global.ca.f32 %f_c, [%rd_cp];")
        self.emit("    add.u64 %rd_sp, %rd_Sin, %rd_co; ld.global.ca.f32 %f_s, [%rd_sp];")
        self.emit("    xor.b32 %r_partner, %r_tid, 32;")
        self.emit("    mov.u64 %rd_rs, smem+32;")
        self.emit("    mul.wide.u32 %rd_po, %r_partner, 4;")
        self.emit("    add.u64 %rd_rs, %rd_rs, %rd_po;")
        self.emit("    ld.shared.f32 %f_xp, [%rd_rs];")
        # if tid < 32: x*cos - xp*sin; else: x*cos + xp*sin
        self.emit("    setp.lt.u32 %p_lo, %r_tid, 32;")
        self.emit("    neg.f32 %f_xpn, %f_xp;")
        self.emit("    selp.f32 %f_xp, %f_xpn, %f_xp, %p_lo;")
        self.emit("    mul.f32 %f_x, %f_x, %f_c;")
        self.emit("    fma.rn.f32 %f_x, %f_xp, %f_s, %f_x;")
        self.emit(f"{l_nr2}:")

        # Write QOut (f32) or KCache[pos, kh, tid] (f16)
        l_wk = self.lbl("wk")
        self.emit(f"    @!%p_q bra {l_wk};")
        self.emit("    mad.lo.u32 %r_qi2, %r_cta, 256, %r_tid;")
        self.emit("    mul.wide.u32 %rd_qo2, %r_qi2, 4;")
        self.emit("    add.u64 %rd_op, %rd_QO, %rd_qo2;")
        self.emit("    st.global.f32 [%rd_op], %f_x;")
        self.emit(f"    bra {l_exit};")
        self.emit(f"{l_wk}:")
        self.emit("    sub.u32 %r_kh, %r_cta, 16;")
        self.emit("    mad.lo.u32 %r_kci, %r_pos, 512, %r_tid;")
        self.emit("    mad.lo.u32 %r_kci, %r_kh, 256, %r_kci;")
        self.emit("    mul.wide.u32 %rd_kco, %r_kci, 2;")
        self.emit("    add.u64 %rd_kcp, %rd_KC, %rd_kco;")
        self.emit("    cvt.rn.f16.f32 %h_k, %f_x;")
        self.emit("    st.global.u16 [%rd_kcp], %h_k;")
        self.emit(f"    bra {l_exit};")

        # V branch (cta in 18..19): copy QKV[8704 + vh*256 + tid] -> VCache[pos, vh, tid] f16
        self.emit(f"{l_v}:")
        self.emit("    sub.u32 %r_vh, %r_cta, 18;")
        self.emit("    mad.lo.u32 %r_vi, %r_vh, 256, %r_tid;")
        self.emit("    add.u32 %r_vi, %r_vi, 8704;")
        self.emit("    mul.wide.u32 %rd_vo, %r_vi, 4;")
        self.emit("    add.u64 %rd_vp, %rd_QKV, %rd_vo;")
        self.emit("    ld.global.f32 %f_v, [%rd_vp];")
        self.emit("    cvt.rn.f16.f32 %h_v, %f_v;")
        self.emit("    mad.lo.u32 %r_vci, %r_pos, 512, %r_tid;")
        self.emit("    mad.lo.u32 %r_vci, %r_vh, 256, %r_vci;")
        self.emit("    mul.wide.u32 %rd_vco, %r_vci, 2;")
        self.emit("    add.u64 %rd_vcp, %rd_VC, %rd_vco;")
        self.emit("    st.global.u16 [%rd_vcp], %h_v;")

        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 8. QSA FLASH-DECODE ATTENTION + FUSED SIGMOID GATE (M=1, seq_len <= 2048)
    #    Grid = (16, 1, 1) (16 Q heads, 8:1 GQA -> kvh = qh >> 3), Block = 256 threads (8 warps)
    #    Wait: 1 thread per head_dim=256? Better: 8 warps split seq_len! Each warp does 1/8 of tokens,
    #    holding 8 dims per lane (256/32 = 8 dims/lane)!
    #    - Each warp computes online softmax (m_w, l_w, o_w[8]) across its s = wid, wid+8, ...
    #    - Then 8 warps merge (m, l, o) in SMEM (only 8*(256+2)*4 = 8.2 KB), apply * sigmoid(gate),
    #      write attn_out_f16[16, 256]!
    #    100% coalesced KV reads, 8x warp parallelism per head, ZERO extra reduction launch!
    # =========================================================================
    def emit_qsa_flash_decode_m1(self, name="qsa_flash_decode_m1"):
        # smem: o[8, 256] (8192 B) + m[8] (32 B) + l[8] (32 B) = 8256 B
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_Q,",       # [16, 256] f32
            "    .param .u64 p_Gate,",    # [16, 256] f32
            "    .param .u64 p_KCache,",  # [max_seq, 2, 256] f16
            "    .param .u64 p_VCache,",  # [max_seq, 2, 256] f16
            "    .param .u64 p_PosPtr,",  # [1] i32 (seq_len = pos + 1)
            "    .param .u64 p_OutF16",   # [16, 256] f16
            ") {",
        ], smem_bytes=8256)

        self.emit("    ld.param.u64 %rd_Q, [p_Q];")
        self.emit("    ld.param.u64 %rd_G, [p_Gate];")
        self.emit("    ld.param.u64 %rd_KC, [p_KCache];")
        self.emit("    ld.param.u64 %rd_VC, [p_VCache];")
        self.emit("    ld.param.u64 %rd_Pos, [p_PosPtr];")
        self.emit("    ld.param.u64 %rd_Out, [p_OutF16];")

        self.emit("    mov.u32 %r_qh, %ctaid.x;")
        self.emit("    shr.u32 %r_kvh, %r_qh, 3;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    ld.global.u32 %r_pos, [%rd_Pos];")
        self.emit("    add.u32 %r_slen, %r_pos, 1;")

        # Load Q[qh, lane*8 .. lane*8+7] into registers (scaled by 1/16 = 0.0625!)
        self.emit("    mul.wide.u32 %rd_qh, %r_qh, 1024;")
        self.emit("    mul.wide.u32 %rd_lo, %r_lane, 32;")
        self.emit("    add.u64 %rd_qp, %rd_Q, %rd_qh; add.u64 %rd_qp, %rd_qp, %rd_lo;")
        self.emit("    ld.global.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_qp];")
        self.emit("    ld.global.v4.f32 {%f_q4, %f_q5, %f_q6, %f_q7}, [%rd_qp+16];")
        for i in range(8):
            self.emit(f"    mul.f32 %f_q{i}, %f_q{i}, 0f3D800000;")  # * 0.0625
            self.emit(f"    mov.f32 %f_o{i}, 0f00000000;")
        self.emit("    mov.f32 %f_m, 0fFF7FFFFF;")  # -inf
        self.emit("    mov.f32 %f_l, 0f00000000;")

        # KV cache row stride = 2 * 256 * 2B = 1024 B; kvh offset = kvh * 512 B; lane offset = lane * 16 B (8 f16!)
        self.emit("    mul.wide.u32 %rd_kvho, %r_kvh, 512;")
        self.emit("    mul.wide.u32 %rd_llo, %r_lane, 16;")
        self.emit("    mul.wide.u32 %rd_wo, %r_wid, 1024;")
        self.emit("    add.u64 %rd_kp, %rd_KC, %rd_kvho; add.u64 %rd_kp, %rd_kp, %rd_llo; add.u64 %rd_kp, %rd_kp, %rd_wo;")
        self.emit("    add.u64 %rd_vp, %rd_VC, %rd_kvho; add.u64 %rd_vp, %rd_vp, %rd_llo; add.u64 %rd_vp, %rd_vp, %rd_wo;")

        self.emit("    mov.u32 %r_s, %r_wid;")
        l_sl = self.lbl("sloop")
        l_sd = self.lbl("sdone")
        self.emit(f"{l_sl}:")
        self.emit("    setp.ge.u32 %p_s, %r_s, %r_slen;")
        self.emit(f"    @%p_s bra {l_sd};")
        self.emit("    ld.global.ca.v4.u32 {%r_k0, %r_k1, %r_k2, %r_k3}, [%rd_kp];")
        self.emit("    ld.global.ca.v4.u32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_vp];")
        self.emit("    mov.f32 %f_dot, 0f00000000;")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_a, %h_b}}, %r_k{k};")
            self.emit("    cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            self.emit(f"    fma.rn.f32 %f_dot, %f_q{2*k}, %f_a, %f_dot;")
            self.emit(f"    fma.rn.f32 %f_dot, %f_q{2*k+1}, %f_b, %f_dot;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_dot, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_dot, %f_dot, %f_sh;")
        # Online softmax update
        self.emit("    max.f32 %f_mn, %f_m, %f_dot;")
        self.emit("    sub.f32 %f_dm, %f_m, %f_mn; mul.f32 %f_dm, %f_dm, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_al, %f_dm;")
        self.emit("    sub.f32 %f_dp, %f_dot, %f_mn; mul.f32 %f_dp, %f_dp, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_p, %f_dp;")
        self.emit("    fma.rn.f32 %f_l, %f_l, %f_al, %f_p;")
        self.emit("    mov.f32 %f_m, %f_mn;")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_a, %h_b}}, %r_v{k};")
            self.emit("    cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            self.emit(f"    mul.f32 %f_o{2*k}, %f_o{2*k}, %f_al; fma.rn.f32 %f_o{2*k}, %f_p, %f_a, %f_o{2*k};")
            self.emit(f"    mul.f32 %f_o{2*k+1}, %f_o{2*k+1}, %f_al; fma.rn.f32 %f_o{2*k+1}, %f_p, %f_b, %f_o{2*k+1};")

        self.emit("    add.u64 %rd_kp, %rd_kp, 8192;")  # 8 * 1024
        self.emit("    add.u64 %rd_vp, %rd_vp, 8192;")
        self.emit("    add.u32 %r_s, %r_s, 8;")
        self.emit(f"    bra {l_sl};")
        self.emit(f"{l_sd}:")

        # Write each warp's (o[256], m, l) to SMEM
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_swo, %r_wid, 1024;")
        self.emit("    add.u64 %rd_smo, %rd_sm, %rd_swo; add.u64 %rd_smo, %rd_smo, %rd_lo;")
        self.emit("    st.shared.v4.f32 [%rd_smo], {%f_o0, %f_o1, %f_o2, %f_o3};")
        self.emit("    st.shared.v4.f32 [%rd_smo+16], {%f_o4, %f_o5, %f_o6, %f_o7};")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_nml = self.lbl("nml")
        self.emit(f"    @!%p_l0 bra {l_nml};")
        self.emit("    mul.wide.u32 %rd_w4, %r_wid, 4;")
        self.emit("    add.u64 %rd_smm, %rd_sm, %rd_w4;")
        self.emit("    st.shared.f32 [%rd_smm+8192], %f_m;")
        self.emit("    st.shared.f32 [%rd_smm+8224], %f_l;")
        self.emit(f"{l_nml}:")
        self.emit("    bar.sync 0;")

        # All 256 threads merge across 8 warps for dim = tid, apply sigmoid(gate), write OutF16!
        self.emit("    ld.shared.f32 %f_gm, [%rd_sm+8192];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{8192+w*4}]; max.f32 %f_gm, %f_gm, %f_t;")
        self.emit("    mov.f32 %f_gl, 0f00000000; mov.f32 %f_go, 0f00000000;")
        self.emit("    mul.wide.u32 %rd_t4, %r_tid, 4;")
        self.emit("    add.u64 %rd_od, %rd_sm, %rd_t4;")
        for w in range(8):
            self.emit(f"    ld.shared.f32 %f_mw, [%rd_sm+{8192+w*4}];")
            self.emit(f"    ld.shared.f32 %f_lw, [%rd_sm+{8224+w*4}];")
            self.emit(f"    ld.shared.f32 %f_ow, [%rd_od+{w*1024}];")
            self.emit("    sub.f32 %f_d, %f_mw, %f_gm; mul.f32 %f_d, %f_d, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_sc, %f_d;")
            self.emit("    fma.rn.f32 %f_gl, %f_lw, %f_sc, %f_gl;")
            self.emit("    fma.rn.f32 %f_go, %f_ow, %f_sc, %f_go;")
        self.emit("    rcp.approx.ftz.f32 %f_invl, %f_gl;")
        self.emit("    mul.f32 %f_go, %f_go, %f_invl;")
        # Multiply by sigmoid(gate[qh, tid])!
        self.emit("    add.u64 %rd_gp, %rd_G, %rd_qh; add.u64 %rd_gp, %rd_gp, %rd_t4;")
        self.emit("    ld.global.f32 %f_gv, [%rd_gp];")
        self.emit_fast_sigmoid("%f_sg", "%f_gv")
        self.emit("    mul.f32 %f_go, %f_go, %f_sg;")
        self.emit("    cvt.rn.f16.f32 %h_out, %f_go;")
        self.emit("    mad.lo.u32 %r_oi, %r_qh, 256, %r_tid;")
        self.emit("    mul.wide.u32 %rd_oo, %r_oi, 2;")
        self.emit("    add.u64 %rd_outp, %rd_Out, %rd_oo;")
        self.emit("    st.global.u16 [%rd_outp], %h_out;")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 9. ROUTER BF16 GEMV [256, 2048] + SHARED GATE [1, 2048] (M=1)
    #    Grid = (257, 1, 1), Block = 128 threads (16 elems/thread -> 100% coalesced!)
    # =========================================================================
    def emit_router_gemv_bf16_m1(self, name="router_gemv_bf16_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_RW,",      # [256, 2048] bf16
            "    .param .u64 p_ShGW,",    # [1, 2048] bf16
            "    .param .u64 p_X,",       # [2048] f16
            "    .param .u64 p_Logits,",  # [256] f32
            "    .param .u64 p_ShGate",   # [1] f32 (sigmoid applied!)
            ") {",
        ], smem_bytes=16)

        self.emit("    ld.param.u64 %rd_RW, [p_RW];")
        self.emit("    ld.param.u64 %rd_SGW, [p_ShGW];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_L, [p_Logits];")
        self.emit("    ld.param.u64 %rd_SG, [p_ShGate];")

        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    setp.eq.u32 %p_sg, %r_cta, 256;")
        self.emit("    mul.wide.u32 %rd_rr, %r_cta, 4096;")
        self.emit("    add.u64 %rd_wbase, %rd_RW, %rd_rr;")
        self.emit("    selp.b64 %rd_wbase, %rd_SGW, %rd_wbase, %p_sg;")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 32;")
        self.emit("    add.u64 %rd_wp, %rd_wbase, %rd_to;")
        self.emit("    add.u64 %rd_xp, %rd_X, %rd_to;")

        self.emit("    mov.f32 %f_acc, 0f00000000;")
        for blk in (0, 16):
            self.emit(f"    ld.global.ca.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_xp+{blk}];")
            self.emit(f"    ld.global.cs.v4.u32 {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_wp+{blk}];")
            for k in range(4):
                self.emit(f"    mov.b32 {{%h_x0, %h_x1}}, %r_x{k};")
                self.emit("    cvt.f32.f16 %f_x0, %h_x0; cvt.f32.f16 %f_x1, %h_x1;")
                self.emit(f"    shl.b32 %r_t0, %r_w{k}, 16; mov.b32 %f_w0, %r_t0;")
                self.emit(f"    and.b32 %r_t1, %r_w{k}, 0xFFFF0000; mov.b32 %f_w1, %r_t1;")
                self.emit("    fma.rn.f32 %f_acc, %f_x0, %f_w0, %f_acc;")
                self.emit("    fma.rn.f32 %f_acc, %f_x1, %f_w1, %f_acc;")

        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_acc, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_nw = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {l_nw};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sm], %f_acc;")
        self.emit(f"{l_nw}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
        l_ex = self.lbl("ex")
        self.emit(f"    @!%p_t0 bra {l_ex};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    ld.shared.f32 %f_acc, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_acc, %f_acc, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+8]; add.f32 %f_acc, %f_acc, %f_t; ld.shared.f32 %f_t, [%rd_sm+12]; add.f32 %f_acc, %f_acc, %f_t;")
        l_wr_sg = self.lbl("wrsg")
        self.emit(f"    @%p_sg bra {l_wr_sg};")
        self.emit("    mul.wide.u32 %rd_lo, %r_cta, 4;")
        self.emit("    add.u64 %rd_lp, %rd_L, %rd_lo;")
        self.emit("    st.global.f32 [%rd_lp], %f_acc;")
        self.emit(f"    bra {l_ex};")
        self.emit(f"{l_wr_sg}:")
        self.emit_fast_sigmoid("%f_sg", "%f_acc")
        self.emit("    st.global.f32 [%rd_SG], %f_sg;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 10. ROUTER SOFTMAX + TOPK(8) + RENORM (M=1), Grid=(1,1,1), Block=256 threads
    # =========================================================================
    def emit_router_softmax_topk8_m1(self, name="router_softmax_topk8_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_Logits,",  # [256] f32
            "    .param .u64 p_TopkIds,", # [8] i32
            "    .param .u64 p_TopkW",    # [8] f32
            ") {",
        ], smem_bytes=128)  # 8 warps * (val + idx) + 32B scratch

        self.emit("    ld.param.u64 %rd_L, [p_Logits];")
        self.emit("    ld.param.u64 %rd_Ids, [p_TopkIds];")
        self.emit("    ld.param.u64 %rd_W, [p_TopkW];")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 4;")
        self.emit("    add.u64 %rd_lp, %rd_L, %rd_to;")
        self.emit("    ld.global.f32 %f_v, [%rd_lp];")

        # Max across 256
        self.emit("    mov.f32 %f_m, %f_v;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_m, {off}, 31, 0xffffffff;")
            self.emit("    max.f32 %f_m, %f_m, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_m1 = self.lbl("m1")
        self.emit(f"    @!%p_l0 bra {l_m1};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sm], %f_m;")
        self.emit(f"{l_m1}:")
        self.emit("    bar.sync 0;")
        self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_m, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; max.f32 %f_m, %f_m, %f_t;")

        # exp(v - m) -> note for topk + renorm, softmax prob = exp(v-m)/sum, and renorm cancels sum anyway!
        # Computing prob = exp(v - m) directly is IDENTICAL after top-8 renorm!!
        self.emit("    sub.f32 %f_e, %f_v, %f_m; mul.f32 %f_e, %f_e, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_p, %f_e;")

        # 8 rounds of parallel argmax over 256 threads: highest score, then lowest expert id
        # (the same rule as router_topk8_batch, so base and verify pick the same experts on a tie).
        self.emit("    mov.f32 %f_cur, %f_p;")
        self.emit("    mov.f32 %f_tsum, 0f00000000;")
        self.emit("    bar.sync 0;")
        for k in range(8):
            self.emit("    mov.f32 %f_bv, %f_cur; mov.u32 %r_bi, %r_tid;")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_bv, {off}, 31, 0xffffffff;")
                self.emit(f"    shfl.sync.bfly.b32 %r_sh, %r_bi, {off}, 31, 0xffffffff;")
                self.emit_better("%p_gt", "%f_sh", "%r_sh", "%f_bv", "%r_bi")
                self.emit("    selp.f32 %f_bv, %f_sh, %f_bv, %p_gt;")
                self.emit("    selp.u32 %r_bi, %r_sh, %r_bi, %p_gt;")
            l_wk = self.lbl(f"tk{k}")
            self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
            self.emit(f"    @!%p_l0 bra {l_wk};")
            self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo;")
            self.emit("    st.shared.f32 [%rd_sm], %f_bv;")
            self.emit("    st.shared.u32 [%rd_sm+32], %r_bi;")
            self.emit(f"{l_wk}:")
            self.emit("    bar.sync 0;")
            self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_bv, [%rd_sm]; ld.shared.u32 %r_bi, [%rd_sm+32];")
            for w in range(1, 8):
                self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; ld.shared.u32 %r_t, [%rd_sm+{32+w*4}];")
                self.emit_better("%p_gt", "%f_t", "%r_t", "%f_bv", "%r_bi")
                self.emit("    selp.f32 %f_bv, %f_t, %f_bv, %p_gt;")
                self.emit("    selp.u32 %r_bi, %r_t, %r_bi, %p_gt;")
            # Mask out winning thread
            self.emit("    setp.eq.u32 %p_win, %r_tid, %r_bi;")
            self.emit("    selp.f32 %f_cur, 0fFF7FFFFF, %f_cur, %p_win;")
            # Thread 0 stores winning id and raw weight in smem[64..]
            self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
            self.emit(f"    @%p_t0 st.shared.f32 [%rd_sm+{64+k*4}], %f_bv;")
            self.emit(f"    @%p_t0 st.shared.u32 [%rd_sm+{96+k*4}], %r_bi;")
            self.emit("    add.f32 %f_tsum, %f_tsum, %f_bv;")
            self.emit("    bar.sync 0;")

        # Threads 0..7 write normalized TopkW & TopkIds!
        self.emit("    setp.lt.u32 %p_o8, %r_tid, 8;")
        l_ex = self.lbl("ex")
        self.emit(f"    @!%p_o8 bra {l_ex};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_to, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_to;")
        self.emit("    ld.shared.f32 %f_w, [%rd_sm+64]; ld.shared.u32 %r_id, [%rd_sm+96];")
        self.emit("    rcp.approx.ftz.f32 %f_inv, %f_tsum; mul.f32 %f_w, %f_w, %f_inv;")
        self.emit("    add.u64 %rd_ip, %rd_Ids, %rd_to; st.global.u32 [%rd_ip], %r_id;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_to; st.global.f32 [%rd_wp], %f_w;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 11. LM HEAD PREP (sum_x[16] + h_norm + reset BestKey & SurvCnt)
    #     Grid = (1, 1, 1), Block = 256 threads (~1 us!)
    # =========================================================================
    def emit_lm_head_prep_m1(self, name="lm_head_prep_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_X,",       # [2048] f16
            "    .param .u64 p_SumX,",    # [16] f32
            "    .param .u64 p_HNorm,",   # [1] f32
            "    .param .u64 p_BestKey,", # [1] u64 (zeroed!)
            "    .param .u64 p_SurvCnt",  # [1] u32 (zeroed!)
            ") {",
        ], smem_bytes=32)

        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_SX, [p_SumX];")
        self.emit("    ld.param.u64 %rd_HN, [p_HNorm];")
        self.emit("    ld.param.u64 %rd_BK, [p_BestKey];")
        self.emit("    ld.param.u64 %rd_SC, [p_SurvCnt];")

        # 16 groups of 128 f16 -> 16 threads per group (each thread loads 8 f16 = 16 B!)
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_grp, %r_tid, 4;")    # 0..15
        self.emit("    and.b32 %r_gl, %r_tid, 15;")    # 0..15
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")

        self.emit("    mul.wide.u32 %rd_to, %r_tid, 16;")
        self.emit("    add.u64 %rd_xp, %rd_X, %rd_to;")
        self.emit("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_xp];")
        self.emit("    mov.f32 %f_sum, 0f00000000; mov.f32 %f_ss, 0f00000000;")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_a, %h_b}}, %r_x{k};")
            self.emit("    cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            self.emit("    add.f32 %f_sum, %f_sum, %f_a; add.f32 %f_sum, %f_sum, %f_b;")
            self.emit("    fma.rn.f32 %f_ss, %f_a, %f_a, %f_ss; fma.rn.f32 %f_ss, %f_b, %f_b, %f_ss;")

        # 16-lane reduce for sum_x[grp]
        for off in (8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_sum, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_sum, %f_sum, %f_sh;")
        self.emit("    setp.eq.u32 %p_g0, %r_gl, 0;")
        l_ng = self.lbl("ng")
        self.emit(f"    @!%p_g0 bra {l_ng};")
        self.emit("    mul.wide.u32 %rd_go, %r_grp, 4;")
        self.emit("    add.u64 %rd_sxp, %rd_SX, %rd_go;")
        self.emit("    st.global.f32 [%rd_sxp], %f_sum;")
        self.emit(f"{l_ng}:")

        # Full 256-thread reduce for h_norm
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_ss, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_ss, %f_ss, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_nl = self.lbl("nl")
        self.emit(f"    @!%p_l0 bra {l_nl};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sm], %f_ss;")
        self.emit(f"{l_nl}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
        l_ex = self.lbl("ex")
        self.emit(f"    @!%p_t0 bra {l_ex};")
        self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_ss, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_ss, %f_ss, %f_t;")
        self.emit("    sqrt.approx.f32 %f_hn, %f_ss;")
        self.emit("    st.global.f32 [%rd_HN], %f_hn;")
        self.emit("    st.global.u64 [%rd_BK], 0;")
        self.emit("    st.global.u32 [%rd_SC], 0;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 12. 82-CTA PARALLEL EXACT LM HEAD RESCORE (cuts 337 us -> ~6 us!!)
    #     Step 12a: lm_head_rescore_tau_m1 (1 CTA x 32 threads: scores best_approx_id -> tau!)
    #     Step 12b: lm_head_rescore_scan82_m1 (82 CTAs x 256 threads: scans 248320 rows in 2.5 us -> global SurvIds!)
    #     Step 12c: lm_head_rescore_exact_m1 (1 CTA x 256 threads: scores ~15 survivors -> exact argmax!)
    #     Wait: EVEN BETTER — fuse 12a + 12b by having CTA 0 compute tau in 1 us? No, 3 tiny kernels = 2 us + 3 us + 3 us = 8 us total!
    # =========================================================================
    def _emit_score_one_row_helper(self, row_reg, out_f32_reg):
        """Exact logit of one row. int8 x FP16 fits in 19 bits, so each FP32 product is exact and only the
        sums round. lm_head_full_logits_f32 adds in the same order: keep the two in step (same bits)."""
        self.emit(f"    shr.u32 %r_snt, {row_reg}, 3;")
        self.emit(f"    and.b32 %r_sgid, {row_reg}, 7;")
        self.emit("    and.b32 %r_st4, %r_lane, 3;")
        self.emit("    shr.u32 %r_skt, %r_lane, 2;")
        self.emit("    shl.b32 %r_slane, %r_sgid, 2;")
        self.emit("    or.b32 %r_slane, %r_slane, %r_st4;")
        self.emit(f"    mov.f32 {out_f32_reg}, 0f00000000;")
        for step in (0, 8):
            self.emit(f"    add.u32 %r_ck, %r_skt, {step};")
            self.emit("    mad.lo.u32 %r_tidx, %r_snt, 16, %r_ck;")
            self.emit("    mul.wide.u32 %rd_to, %r_tidx, 512;")
            self.emit("    mul.wide.u32 %rd_lo2, %r_slane, 16;")
            self.emit("    add.u64 %rd_hp, %rd_Hi, %rd_to; add.u64 %rd_hp, %rd_hp, %rd_lo2;")
            self.emit("    add.u64 %rd_lp, %rd_Lo, %rd_to; add.u64 %rd_lp, %rd_lp, %rd_lo2;")
            self.emit("    mul.wide.u32 %rd_so2, %r_tidx, 16; mul.wide.u32 %rd_go2, %r_sgid, 2;")
            self.emit("    add.u64 %rd_sp2, %rd_S, %rd_so2; add.u64 %rd_sp2, %rd_sp2, %rd_go2;")
            self.emit("    mul.wide.u32 %rd_xo, %r_ck, 256; mul.wide.u32 %rd_xt, %r_st4, 4;")
            self.emit("    add.u64 %rd_xp2, %rd_X, %rd_xo; add.u64 %rd_xp2, %rd_xp2, %rd_xt;")

            self.emit("    ld.global.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_hp];")
            self.emit("    ld.global.v4.u32 {%r_l0, %r_l1, %r_l2, %r_l3}, [%rd_lp];")
            self.emit("    ld.global.u16 %r_sc16, [%rd_sp2];")
            self.emit("    shl.b32 %r_sf, %r_sc16, 16; mov.b32 %f_sc, %r_sf;")
            self.emit("    mov.f32 %f_gs, 0f00000000;")
            for g in range(4):
                off = g * 64
                self.emit(f"    ld.global.ca.u32 %r_x0, [%rd_xp2+{off}];")
                self.emit(f"    ld.global.ca.u32 %r_x1, [%rd_xp2+{off+16}];")
                self.emit(f"    ld.global.ca.u32 %r_x2, [%rd_xp2+{off+32}];")
                self.emit(f"    ld.global.ca.u32 %r_x3, [%rd_xp2+{off+48}];")
                for sh, xr in ((0, "%r_x0"), (4, "%r_x1"), (8, "%r_x2"), (12, "%r_x3")):
                    if sh == 0:
                        self.emit(f"    lop3.b32 %r_bh, %r_w{g}, %r_maskf, %r_c6400, 0xEA;")
                        self.emit(f"    lop3.b32 %r_bl, %r_l{g}, %r_maskf, %r_c6400, 0xEA;")
                    else:
                        self.emit(f"    shr.u32 %r_uh, %r_w{g}, {sh}; lop3.b32 %r_bh, %r_uh, %r_maskf, %r_c6400, 0xEA;")
                        self.emit(f"    shr.u32 %r_ul, %r_l{g}, {sh}; lop3.b32 %r_bl, %r_ul, %r_maskf, %r_c6400, 0xEA;")
                    self.emit("    sub.f16x2 %r_bh, %r_bh, %r_c6400; sub.f16x2 %r_bl, %r_bl, %r_c6400;")
                    self.emit("    fma.rn.f16x2 %r_bq, %r_bh, %r_c16, %r_bl; sub.f16x2 %r_bq, %r_bq, %r_c128;")
                    self.emit("    mov.b32 {%h_lo, %h_hi}, %r_bq;")
                    self.emit(f"    mov.b32 {{%h_xl, %h_xh}}, {xr};")
                    self.emit("    cvt.f32.f16 %f_lo, %h_lo; cvt.f32.f16 %f_hi, %h_hi;")
                    self.emit("    cvt.f32.f16 %f_xl, %h_xl; cvt.f32.f16 %f_xh, %h_xh;")
                    self.emit("    fma.rn.f32 %f_gs, %f_lo, %f_xl, %f_gs; fma.rn.f32 %f_gs, %f_hi, %f_xh, %f_gs;")
            self.emit(f"    fma.rn.f32 {out_f32_reg}, %f_gs, %f_sc, {out_f32_reg};")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {out_f32_reg}, {off}, 31, 0xffffffff;")
            self.emit(f"    add.f32 {out_f32_reg}, {out_f32_reg}, %f_sh;")

    def _emit_exact_key(self, score, token):
        """Pack numeric scores for unsigned max, matching emit_better even across signed zeros."""
        self.emit(f"    add.rn.f32 %f_canon, {score}, 0f00000000; mov.b32 %r_bits, %f_canon;")
        self.emit("    shr.s32 %r_sign, %r_bits, 31; or.b32 %r_sign, %r_sign, 0x80000000;")
        self.emit(f"    xor.b32 %r_ord, %r_bits, %r_sign; not.b32 %r_inv, {token};")
        self.emit("    mov.b64 %rd_key, {%r_inv, %r_ord};")

    def emit_lm_head_rescore_fast(self, multi=False):
        # Select all three entry points together. Only the multi variant owns BestKey after screen.
        suffix = "_multi_m1" if multi else "_m1"
        cap = self.LM_SURV_CAP if multi else self.LM_LEGACY_SURV_CAP
        # 12a: Compute exact tau for best_approx_id (1 CTA x 32 threads)
        self.begin_kernel([
            f".visible .entry lm_head_rescore_tau{suffix}(",
            "    .param .u64 p_Hi4,",
            "    .param .u64 p_Lo4,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_BestKey,",
            "    .param .u64 p_TauOut",   # [2] f32/u32: tau_f32, best_approx_id
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_Hi, [p_Hi4]; ld.param.u64 %rd_Lo, [p_Lo4]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_BK, [p_BestKey]; ld.param.u64 %rd_TO, [p_TauOut];")
        self.emit("    mov.u32 %r_lane, %tid.x;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c16, 0x4C004C00; mov.b32 %r_c128, 0x58005800; mov.b32 %r_maskf, 0x000F000F;")
        self.emit("    ld.global.u64 %rd_bk, [%rd_BK];")
        self.emit("    mov.b64 {%r_b0, %r_b1}, %rd_bk;")
        self._emit_score_one_row_helper("%r_b0", "%f_tau")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        if multi:
            # Replace the approximate key before any exact CTA can issue atom.max.
            # A NaN tau cannot prune anything and must not win the reduction.
            self._emit_exact_key("%f_tau", "%r_b0")
            self.emit("    setp.nan.f32 %p_nan, %f_tau, %f_tau;")
            self.emit("    @%p_nan mov.u64 %rd_key, 0; @%p_nan mov.f32 %f_tau, 0fFF800000;")
            self.emit("    @%p_l0 st.global.u64 [%rd_BK], %rd_key;")
        self.emit("    @%p_l0 st.global.f32 [%rd_TO], %f_tau;")
        self.emit("    @%p_l0 st.global.u32 [%rd_TO+4], %r_b0;")
        self.emit("    ret;")
        self.end_kernel()

        # 12b: 82-CTA parallel scan of approx + rl2*hn >= tau (2.5 us!)
        self.begin_kernel([
            f".visible .entry lm_head_rescore_scan82{suffix}(",
            "    .param .u64 p_Approx,",
            "    .param .u64 p_RL2,",
            "    .param .u64 p_HNorm,",
            "    .param .u64 p_TauOut,",
            "    .param .u64 p_SurvIds,",  # [cap] u32
            "    .param .u64 p_SurvCnt,",  # [1] u32: uncapped count
            "    .param .u32 p_N",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_Ap, [p_Approx]; ld.param.u64 %rd_RL2, [p_RL2]; ld.param.u64 %rd_HN, [p_HNorm];")
        self.emit("    ld.param.u64 %rd_TO, [p_TauOut]; ld.param.u64 %rd_SI, [p_SurvIds]; ld.param.u64 %rd_SC, [p_SurvCnt];")
        self.emit("    ld.param.u32 %r_N, [p_N];")
        self.emit("    ld.global.ca.f32 %f_hn, [%rd_HN];")
        self.emit("    ld.global.ca.f32 %f_tau, [%rd_TO];")
        self.emit("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_ncta, %nctaid.x; mov.u32 %r_tid, %tid.x;")
        self.emit("    mad.lo.u32 %r_i, %r_cta, 256, %r_tid;")
        self.emit("    shl.b32 %r_stride, %r_ncta, 8;")
        l_lp = self.lbl("scan")
        l_dn = self.lbl("scandone")
        self.emit(f"{l_lp}:")
        self.emit("    setp.ge.u32 %p_d, %r_i, %r_N;")
        self.emit(f"    @%p_d bra {l_dn};")
        self.emit("    mul.wide.u32 %rd_io, %r_i, 4;")
        self.emit("    add.u64 %rd_ap, %rd_Ap, %rd_io; add.u64 %rd_rp, %rd_RL2, %rd_io;")
        self.emit("    ld.global.f32 %f_av, [%rd_ap]; ld.global.f32 %f_rv, [%rd_rp];")
        # Outward-rounded conservative FP32 upper bound:
        #   bound = av + res * 1.002f + 0.002f + 1e-3f * (|av| + res), res = rl2 * hnorm
        # Since |lo4 - 7.5| >= 0.5, ||s||_2 <= 2*rl2; combined FP32 rounding of screen (depth 50/28),
        # exact (depth 38), rl2, and sqrt.approx hnorm is <= 0.00244 * res (< 0.003 * res).
        # Hex constants are rounded up in IEEE-754 f32: 1.002 -> 0x3F80418A, 0.002 -> 0x3B03126F, 1e-3 -> 0x3A83126F.
        self.emit("    mul.rp.f32 %f_res, %f_rv, %f_hn;")
        self.emit("    fma.rp.f32 %f_ub, %f_res, 0f3F80418A, %f_av;")
        self.emit("    add.rp.f32 %f_ub, %f_ub, 0f3B03126F;")
        self.emit("    abs.f32 %f_aa, %f_av;")
        self.emit("    add.rp.f32 %f_mag, %f_aa, %f_res;")
        self.emit("    fma.rp.f32 %f_ub, %f_mag, 0f3A83126F, %f_ub;")
        self.emit("    setp.ge.f32 %p_ge, %f_ub, %f_tau;")
        l_ns = self.lbl("ns")
        self.emit(f"    @!%p_ge bra {l_ns};")
        self.emit("    atom.global.add.u32 %r_pos, [%rd_SC], 1;")
        self.emit(f"    setp.lt.u32 %p_ok, %r_pos, {cap};")
        self.emit(f"    @!%p_ok bra {l_ns};")
        self.emit("    mul.wide.u32 %rd_po, %r_pos, 4; add.u64 %rd_sp, %rd_SI, %rd_po;")
        self.emit("    st.global.u32 [%rd_sp], %r_i;")
        self.emit(f"{l_ns}:")
        self.emit("    add.u32 %r_i, %r_i, %r_stride;")
        self.emit(f"    bra {l_lp};")
        self.emit(f"{l_dn}:")
        self.emit("    ret;")
        self.end_kernel()

        # 12c: On overflow score the entire vocabulary, ignoring the partial survivor list.
        # The multi-CTA output is the same BestKey seeded by tau. TauOut stays in the ABI.
        output = "p_BestKeyOut" if multi else "p_OutTok"
        self.begin_kernel([
            f".visible .entry lm_head_rescore_exact{suffix}(",
            "    .param .u64 p_Hi4,",
            "    .param .u64 p_Lo4,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_TauOut,",
            "    .param .u64 p_SurvIds,",
            "    .param .u64 p_SurvCnt,",
            f"    .param .u64 {output}",
            ")\n.reqntid 256, 1, 1\n{" if multi else ") {",
        ], smem_bytes=64)
        if multi:
            self.emit("    ld.param.u64 %rd_SC, [p_SurvCnt]; ld.global.u32 %r_scnt, [%rd_SC];")
            self.emit(f"    setp.gt.u32 %p_ovf, %r_scnt, {cap};")
            self.emit(f"    selp.u32 %r_scnt, {self.LM_VOCAB}, %r_scnt, %p_ovf;")
            self.emit("    mov.u32 %r_cta, %ctaid.x; add.u32 %r_live, %r_scnt, 7; shr.u32 %r_live, %r_live, 3;")
            self.emit("    setp.ge.u32 %p_empty, %r_cta, %r_live; @%p_empty ret;")
        self.emit("    ld.param.u64 %rd_Hi, [p_Hi4]; ld.param.u64 %rd_Lo, [p_Lo4]; ld.param.u64 %rd_S, [p_S];")
        if multi:
            self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_SI, [p_SurvIds]; ld.param.u64 %rd_Out, [p_BestKeyOut];")
        else:
            self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_TO, [p_TauOut];")
            self.emit("    ld.param.u64 %rd_SI, [p_SurvIds]; ld.param.u64 %rd_SC, [p_SurvCnt]; ld.param.u64 %rd_Out, [p_OutTok];")
        self.emit("    mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c16, 0x4C004C00; mov.b32 %r_c128, 0x58005800; mov.b32 %r_maskf, 0x000F000F;")
        if multi:
            self.emit("    mov.f32 %f_bestval, 0fFF800000; mov.u32 %r_bestid, 0xFFFFFFFF;")
            self.emit("    mov.u32 %r_grid, %nctaid.x; min.u32 %r_grid, %r_grid, %r_live;")
            self.emit("    shl.b32 %r_stride, %r_grid, 3; mad.lo.u32 %r_si, %r_cta, 8, %r_wid;")
        else:
            self.emit("    ld.global.f32 %f_bestval, [%rd_TO]; ld.global.u32 %r_bestid, [%rd_TO+4];")
            self.emit(f"    ld.global.u32 %r_scnt, [%rd_SC]; setp.gt.u32 %p_ovf, %r_scnt, {cap};")
            self.emit(f"    selp.u32 %r_scnt, {self.LM_VOCAB}, %r_scnt, %p_ovf;")
            self.emit("    mov.u32 %r_si, %r_wid;")
        l_lp = self.lbl("lp")
        l_dn = self.lbl("dn")
        self.emit(f"{l_lp}:")
        self.emit("    setp.ge.u32 %p_d, %r_si, %r_scnt;")
        self.emit(f"    @%p_d bra {l_dn};")
        self.emit("    mul.wide.u32 %rd_so, %r_si, 4; add.u64 %rd_sp, %rd_SI, %rd_so;")
        self.emit("    mov.u32 %r_crow, %r_si;")
        self.emit("    @!%p_ovf ld.global.u32 %r_crow, [%rd_sp];")
        self._emit_score_one_row_helper("%r_crow", "%f_cval")
        self.emit_better("%p_gt", "%f_cval", "%r_crow", "%f_bestval", "%r_bestid")
        self.emit("    selp.f32 %f_bestval, %f_cval, %f_bestval, %p_gt;")
        self.emit("    selp.u32 %r_bestid, %r_crow, %r_bestid, %p_gt;")
        stride = "%r_stride" if multi else "8"
        self.emit(f"    add.u32 %r_si, %r_si, {stride};")
        self.emit(f"    bra {l_lp};")
        self.emit(f"{l_dn}:")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_nw = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {l_nw};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sm], %f_bestval; st.shared.u32 [%rd_sm+32], %r_bestid;")
        self.emit(f"{l_nw}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
        l_fin = self.lbl("fin")
        self.emit(f"    @!%p_t0 bra {l_fin};")
        self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_bestval, [%rd_sm]; ld.shared.u32 %r_bestid, [%rd_sm+32];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; ld.shared.u32 %r_t, [%rd_sm+{32+w*4}];")
            self.emit_better("%p_gt", "%f_t", "%r_t", "%f_bestval", "%r_bestid")
            self.emit("    selp.f32 %f_bestval, %f_t, %f_bestval, %p_gt;")
            self.emit("    selp.u32 %r_bestid, %r_t, %r_bestid, %p_gt;")
        if multi:
            # emit_better ignores unordered candidates. All-NaN blocks retain the sentinel id.
            self.emit("    setp.ne.u32 %p_valid, %r_bestid, 0xFFFFFFFF;")
            self._emit_exact_key("%f_bestval", "%r_bestid")
            self.emit("    @%p_valid atom.global.max.u64 %rd_old, [%rd_Out], %rd_key;")
        else:
            self.emit("    st.global.u32 [%rd_Out], %r_bestid;")
        self.emit(f"{l_fin}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 12d. LM HEAD, EVERY LOGIT (teacher-forced NLL, top-5 logprobs)
    #      Grid = (ceil(N_vocab / 128), M, 1), Block = 128 threads, M = 1..32 rows
    # =========================================================================
    def emit_lm_head_full_logits_f32(self, name="lm_head_full_logits_f32"):
        """Out_f32[m, row] = sum_kt S[row, kt] * sum_k (16*hi4 + lo4 - 128)[row, k] * X_f16[m, k], K = 2048.

        One CTA does 128 rows: 4 warps x 4 row tiles, lane = (row & 7) * 4 + tid4. The warps stride over the tiles by
        the size of the launch, so any grid width and any whole number of warps per block cover every row. No atomics
        and a fixed order of additions, the one of _emit_score_one_row_helper, so Out_f32[m, row] has the bits
        lm_head_rescore_exact_m1 compares. The helper spreads the 8 k-tile pairs (skt, skt + 8) over lanes and adds them with butterflies 16,
        8, 4; here one lane walks skt = 0 4 2 6 1 5 3 7 and adds the same pairs in the same tree.
        """
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_Hi4,",     # [N_vocab/8, 16, 32 lanes, 4] u32
            "    .param .u64 p_Lo4,",     # [N_vocab/8, 16, 32 lanes, 4] u32
            "    .param .u64 p_S,",       # [N_vocab/8, 16, 8] bf16
            "    .param .u64 p_X,",       # [M, 2048] f16
            "    .param .u64 p_Out,",     # [M, N_vocab] f32
            "    .param .u32 p_M,",
            "    .param .u32 p_N",
            ") {",
        ], smem_bytes=8192)               # X of one row as f32[2048]
        self.emit("    ld.param.u64 %rd_Hi, [p_Hi4]; ld.param.u64 %rd_Lo, [p_Lo4]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Out, [p_Out];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_N, [p_N];")
        self.emit("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_mx, %r_m, %r_M; @%p_mx bra {l_ex};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_t4, %r_lane, 3;")

        # X[m] -> SMEM as FP32: 256 loads of 8 values, shared by the threads of the block
        self.emit("    mul.wide.u32 %rd_mo, %r_m, 4096; add.u64 %rd_xp, %rd_X, %rd_mo; mov.u64 %rd_sx, smem;")
        self.emit("    mov.u32 %r_nth, %ntid.x; mov.u32 %r_i, %r_tid;")
        l_xl = self.lbl("xl"); l_xd = self.lbl("xd")
        self.emit(f"{l_xl}:")
        self.emit(f"    setp.ge.u32 %p_xd, %r_i, 256; @%p_xd bra {l_xd};")
        self.emit("    mul.wide.u32 %rd_to, %r_i, 16; add.u64 %rd_xq, %rd_xp, %rd_to;")
        self.emit("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_xq];")
        for j in range(4):
            self.emit(f"    mov.b32 {{%h_a, %h_b}}, %r_x{j}; cvt.f32.f16 %f_x{2*j}, %h_a; cvt.f32.f16 %f_x{2*j+1}, %h_b;")
        self.emit("    mul.wide.u32 %rd_to, %r_i, 32; add.u64 %rd_sq, %rd_sx, %rd_to;")
        self.emit("    st.shared.v4.f32 [%rd_sq], {%f_x0, %f_x1, %f_x2, %f_x3}; st.shared.v4.f32 [%rd_sq+16], {%f_x4, %f_x5, %f_x6, %f_x7};")
        self.emit(f"    add.u32 %r_i, %r_i, %r_nth; bra {l_xl};")
        self.emit(f"{l_xd}:")
        self.emit("    bar.sync 0;")

        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_t4o, %r_t4, 8; add.u64 %rd_sm, %rd_sm, %rd_t4o;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 16; mul.wide.u32 %rd_go, %r_gid, 2;")
        self.emit("    setp.eq.u32 %p_t40, %r_t4, 0;")
        # row tiles nt = warp number in the launch, + the number of warps, + ...
        self.emit("    shr.u32 %r_nw, %r_nth, 5; mad.lo.u32 %r_nt, %r_cta, %r_nw, %r_wid;")
        self.emit("    mov.u32 %r_nts, %nctaid.x; mul.lo.u32 %r_nts, %r_nts, %r_nw;")
        l_row = self.lbl("row")
        self.emit(f"{l_row}:")
        self.emit("    shl.b32 %r_row, %r_nt, 3;")
        self.emit(f"    setp.ge.u32 %p_rx, %r_row, %r_N; @%p_rx bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_no, %r_nt, 8192; add.u64 %rd_no, %rd_no, %rd_lw;")
        self.emit("    add.u64 %rd_hn, %rd_Hi, %rd_no; add.u64 %rd_ln, %rd_Lo, %rd_no;")
        self.emit("    mul.wide.u32 %rd_so, %r_nt, 256; add.u64 %rd_sn, %rd_S, %rd_so; add.u64 %rd_sn, %rd_sn, %rd_go;")
        self.emit("    mov.f32 %f_s0, 0f00000000; mov.f32 %f_s1, 0f00000000; mov.f32 %f_s2, 0f00000000;")
        self.emit("    mov.u32 %r_n, 0;")
        l_kl = self.lbl("kl")
        self.emit(f"{l_kl}:")
        self.emit("    brev.b32 %r_skt, %r_n; shr.u32 %r_skt, %r_skt, 29;")
        self.emit("    mul.wide.u32 %rd_ko, %r_skt, 512;")
        self.emit("    add.u64 %rd_hp, %rd_hn, %rd_ko; add.u64 %rd_lp, %rd_ln, %rd_ko; add.u64 %rd_xs, %rd_sm, %rd_ko;")
        self.emit("    mul.wide.u32 %rd_kso, %r_skt, 16; add.u64 %rd_sp, %rd_sn, %rd_kso;")
        for step in (0, 8):
            k = "a" if step == 0 else "b"
            self.emit(f"    ld.global.v4.u32 {{%r_{k}h0, %r_{k}h1, %r_{k}h2, %r_{k}h3}}, [%rd_hp+{step*512}];")
            self.emit(f"    ld.global.v4.u32 {{%r_{k}l0, %r_{k}l1, %r_{k}l2, %r_{k}l3}}, [%rd_lp+{step*512}];")
            self.emit(f"    ld.global.u16 %r_{k}s, [%rd_sp+{step*16}];")
        self.emit("    mov.f32 %f_v, 0f00000000;")
        for step in (0, 8):
            k = "a" if step == 0 else "b"
            self.emit(f"    shl.b32 %r_{k}s, %r_{k}s, 16; mov.b32 %f_sc, %r_{k}s;")
            self.emit("    mov.f32 %f_gs, 0f00000000;")
            for g in range(4):
                # u8 = hi4 << 4 | lo4: %r_e holds nibbles 0 and 2 of both halves, %r_o nibbles 1 and 3
                self.emit(f"    shl.b32 %r_t, %r_{k}h{g}, 4; lop3.b32 %r_e, %r_t, %r_{k}l{g}, 0x0F0F0F0F, 0xD8;")
                self.emit(f"    shr.u32 %r_t, %r_{k}l{g}, 4; lop3.b32 %r_o, %r_{k}h{g}, %r_t, 0x0F0F0F0F, 0xD8;")
                for q in range(4):
                    src = "%r_o" if q & 1 else "%r_e"
                    b = q >> 1                    # byte b is the low half's element, byte b + 2 the high half's
                    self.emit(f"    ld.shared.v2.f32 {{%f_xl, %f_xh}}, [%rd_xs+{step*512 + g*128 + q*32}];")
                    for byte, x in ((b, "%f_xl"), (b + 2, "%f_xh")):
                        # float(0x4B000000 | u8) = 2^23 + u8, so subtracting 2^23 + 128 leaves u8 - 128 exactly
                        self.emit(f"    prmt.b32 %r_t, {src}, 0x4B000000, 0x{0x7440 | byte:04X}; mov.b32 %f_q, %r_t;")
                        self.emit("    sub.f32 %f_q, %f_q, 0f4B000080;")
                        self.emit(f"    fma.rn.f32 %f_gs, %f_q, {x}, %f_gs;")
            self.emit("    fma.rn.f32 %f_v, %f_gs, %f_sc, %f_v;")
        # Pairwise tree over n: the butterflies 16, 8 and 4 of the helper
        for lvl, mask in ((0, 1), (1, 3), (2, 7)):
            # complete at n & mask == mask; the left child is saved at n & mask == mask >> 1
            self.emit(f"    and.b32 %r_t, %r_n, {mask}; setp.eq.u32 %p_full, %r_t, {mask}; setp.eq.u32 %p_left, %r_t, {mask >> 1};")
            self.emit(f"    @%p_left mov.f32 %f_s{lvl}, %f_v;")
            self.emit(f"    @%p_full add.f32 %f_v, %f_s{lvl}, %f_v;")
        self.emit(f"    add.u32 %r_n, %r_n, 1; setp.lt.u32 %p_kl, %r_n, 8; @%p_kl bra {l_kl};")
        for off in (2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_v, {off}, 31, 0xffffffff; add.f32 %f_v, %f_v, %f_sh;")
        self.emit("    add.u32 %r_row, %r_row, %r_gid; setp.lt.u32 %p_rw, %r_row, %r_N; and.pred %p_rw, %p_rw, %p_t40;")
        self.emit("    mad.lo.u32 %r_oi, %r_m, %r_N, %r_row; mul.wide.u32 %rd_oo, %r_oi, 4; add.u64 %rd_op, %rd_Out, %rd_oo;")
        self.emit("    @%p_rw st.global.f32 [%rd_op], %f_v;")
        self.emit(f"    add.u32 %r_nt, %r_nt, %r_nts; bra {l_row};")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 13. Increment pos_ptr on GPU (for CUDA-Graph autoregressive decode!)
    # =========================================================================
    def emit_inc_pos(self, name="inc_pos_m1"):
        self.begin_kernel([
            f".visible .entry {name}(.param .u64 p_PosPtr) {{",
        ])
        self.emit("    ld.param.u64 %rd_P, [p_PosPtr];")
        self.emit("    ld.global.u32 %r_p, [%rd_P];")
        self.emit("    add.u32 %r_p, %r_p, 1;")
        self.emit("    st.global.u32 [%rd_P], %r_p;")
        self.emit("    ret;")
        self.end_kernel()

    def build_all(self):
        self.header()
        # Low-SMEM high-occupancy GEMVs
        self.emit_gemv_w4_fast("gemv_w4_k2048_sk2_f32", 2048, sk=2, out_f32=True)
        self.emit_gemv_w4_fast("gemv_w4_k2048_sk4_f32", 2048, sk=4, out_f32=True)
        self.emit_gemv_w4_fast("gemv_w4_k4096_sk8_f32", 4096, sk=8, out_f32=True)
        self.emit_gemv_w8_fast("gemv_w8_k2048_sk2_f32", 2048, sk=2, out_f32=True)
        self.emit_gemv_w8_fast("gemv_w8_k2048_sk4_f32", 2048, sk=4, out_f32=True)
        self.emit_gemv_w8_fast("gemv_w8_k4096_sk8_f32", 4096, sk=8, out_f32=True)
        # All model ops
        self.emit_embed_nvfp4_m1()
        self.emit_ple_ngram_lookup_m1()
        self.emit_ple_gate_conv_add_m1()
        self.emit_gdn_pre_recur_m1()
        self.emit_gdn_delta_recur_m1("gdn_delta_recur_f32_m1", state_bf16=False)
        self.emit_gdn_delta_recur_m1("gdn_delta_recur_bf16_m1", state_bf16=True)
        self.emit_gdn_gated_norm_m1()
        self.emit_qsa_norm_rope_kv_m1()
        self.emit_qsa_flash_decode_m1()
        self.emit_router_gemv_bf16_m1()
        self.emit_router_softmax_topk8_m1()
        self.emit_lm_head_prep_m1()
        self.emit_lm_head_rescore_fast()
        self.emit_lm_head_full_logits_f32()
        self.emit_inc_pos()
        self.emit_lm_head_rescore_fast(multi=True)
        return "\n".join(self.lines)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.exit(write_and_assemble(OpsPtxGen().build_all(), os.path.join(here, "kernels_ops_sm86.ptx")))
