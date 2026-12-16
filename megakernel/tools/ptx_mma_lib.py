#!/usr/bin/env python3
"""Reusable SM86 mma.sync.aligned.m16n8k16 W4A16 + Tree-Attention + Tree-DeltaNet PTX primitives
for anything-assembly (aasm) v10 single-GPU persistent megakernels.

Shared Memory Layout (84 KB dynamic SMEM = 86,016 bytes):
  During MMA GEMMs (K <= 1024 or Split-K slice <= 896):
    [0 .. 32767]:     A_pack[K/16][32][4] u32 (lane-direct mma.sync.m16n8k16, ZERO bank conflicts!)
    [32768 .. 33791]: xsum[16][16] f32 (up to 16 g128 groups x 16 tokens)
    [33792 .. 33855]: xscale[16] f32   (max_abs per token)
    [33856 .. 34047]: tmp scratch (LM head warp reductions)
  During Tree-Branching DeltaNet (16 CTAs, 16 warps/CTA, 16 tree nodes):
    [0 .. 8191]:      q[16][128] f32   (stride 512)
    [8192 .. 16383]:  k[16][128] f32   (stride 512)
    [16384 .. 24575]: v[16][128] f32   (stride 512)
    [24576 .. 32767]: o[16][128] f32   (stride 512)
    [32768 .. 32895]: decay[16], beta[16] f32
    [32896 .. 33023]: par_local[16], depth_local[16] u32
    [33280 .. 82431]: smem_S_ping[3][16][128] + smem_S_pong[3][16][128] = 6 x 8192 = 49,152 B!
                      (ends at 82,432 < 86,016 B!)
  During Tree-Masked FullAttn (8 CTAs, 16 warps/CTA):
    [0 .. 16383]:     o_warp[16][256] f32
    [16384 .. 16511]: max_warp[16] f32, sum_warp[16] f32
"""

from __future__ import annotations


class PtxMmaBuilder:
    S_XSUM = 32768
    S_XSCALE = 33792
    S_RED = 33856
    S_IDX = 33920

    # DeltaNet SMEM offsets (within 86,016 B dynamic smem)
    DN_Q = 0
    DN_K = 8192
    DN_V = 16384
    DN_O = 24576
    DN_DECAY = 32768
    DN_BETA = 32832
    DN_PAR = 32896
    DN_KQ = 32960   # Precomputed dot(Q_norm, K_norm) per node (16 f32 = 64 B)
    DN_S0 = 33280   # Ping buffer: 3 slots x 8192 B = 24,576 B (33280..57855)
    DN_S1 = 57856   # Pong buffer: 3 slots x 8192 B = 24,576 B (57856..82431)

    def __init__(self, sleep_ns: int = 0, n_sms: int = 28):
        self.sleep_ns = sleep_ns
        self.n_sms = int(n_sms)
        self.lines: list[str] = []
        self.lbl_id = 0

    def emit(self, s: str = ""):
        self.lines.append(s)

    def lbl(self, prefix: str) -> str:
        self.lbl_id += 1
        return f"L_{prefix}_{self.lbl_id}"

    def grid_sync(self, tag: str, prof_slot: int | None = None):
        l_spin = self.lbl(f"gs_s_{tag}")
        l_done = self.lbl(f"gs_d_{tag}")
        l_skip = self.lbl(f"gs_k_{tag}")
        self.emit("    bar.sync 0;")
        if prof_slot is not None:
            self.emit("    @%p_b0t0 mov.u64 %rd_ts0, %clock64;")
        self.emit(f"    @!%p_t0 bra {l_skip};")
        self.emit("    atom.global.acq_rel.gpu.add.u32 %r_tmp0, [%rd_bar_cnt], 1;")
        self.emit("    setp.eq.u32 %p0, %r_tmp0, %r_nctas_m1;")
        self.emit(f"    @!%p0 bra {l_spin};")
        self.emit("    st.global.relaxed.gpu.u32 [%rd_bar_cnt], 0;")
        self.emit("    add.u32 %r_tmp1, %r_local_gen, 1;")
        self.emit("    st.global.release.gpu.u32 [%rd_bar_gen], %r_tmp1;")
        self.emit(f"    bra {l_done};")
        self.emit(f"{l_spin}:")
        self.emit("    ld.global.acquire.gpu.u32 %r_tmp0, [%rd_bar_gen];")
        self.emit("    setp.le.u32 %p0, %r_tmp0, %r_local_gen;")
        if self.sleep_ns > 0:
            self.emit(f"    @%p0 nanosleep.u32 {self.sleep_ns};")
        self.emit(f"    @%p0 bra {l_spin};")
        self.emit(f"{l_done}:")
        self.emit("    add.u32 %r_local_gen, %r_local_gen, 1;")
        self.emit(f"{l_skip}:")
        if prof_slot is not None:
            self.emit("    @%p_b0t0 mov.u64 %rd_ts1, %clock64; @%p_b0t0 sub.u64 %rd_ts1, %rd_ts1, %rd_ts0;")
            self.emit(f"    @%p_b0t0 add.u64 %rd_pc{prof_slot}, %rd_pc{prof_slot}, %rd_ts1;")
        self.emit("    bar.sync 0;")

    def warp_reduce_sum(self, reg_f: str):
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    mov.b32 %r_sh0, {reg_f}; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_sh1, %r_sh1; add.f32 {reg_f}, {reg_f}, %f_sh1;")

    def warp_reduce_max(self, reg_f: str):
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    mov.b32 %r_sh0, {reg_f}; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_sh1, %r_sh1; max.f32 {reg_f}, {reg_f}, %f_sh1;")

    def fast_exp(self, dst: str, src: str):
        self.emit(f"    mul.f32 {dst}, {src}, 0f3FB8AA3B; ex2.approx.ftz.f32 {dst}, {dst};")

    def fast_sigmoid(self, dst: str, src: str):
        self.emit(f"    neg.f32 {dst}, {src}; mul.f32 {dst}, {dst}, 0f3FB8AA3B; ex2.approx.ftz.f32 {dst}, {dst}; add.f32 {dst}, {dst}, 0f3F800000; rcp.approx.ftz.f32 {dst}, {dst};")

    def fast_silu(self, dst: str, src: str, tmp: str):
        self.fast_sigmoid(tmp, src)
        self.emit(f"    mul.f32 {dst}, {src}, {tmp};")

    def emit_load_rmsnorm_1024_mma(
        self,
        tag: str,
        batch_reg: str,
        src_ptr: str | None,
        norm_w_ptr: str,
        save_res_ptr: str | None = None,
        save_f32_ptr: str | None = None,
        from_splitk7: bool = False,
        res_add_ptr: str | None = None,
        from_embed_toks_ptr: str | None = None,
        splitk_n: int = 7,
    ):
        """SINGLE-PASS IN-REGISTER 16-warp-parallel RMSNorm -> lane-direct mma.sync SMEM!
        Holds all 32 floats/lane (1024 elements/warp) in existing FP32 regs (%f_d0..7, %f_g0..7,
        %f_o0..7, %f_q0..7): ZERO extra regs, ZERO extra SMEM, ONE global pass, xscale=1.0!
        When from_splitk7=True: fuses 7-slice Split-K reduction (+ optional res_add_ptr) in regs,
        deleting an entire grid_sync + global round-trip per O_proj / MLP_Down / MTP GEMM!
        When from_embed_toks_ptr is set: reads BF16 embed_tokens[tok[warp]] directly (eliminating v_emb sync!)."""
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
        l_zero = self.lbl(f"lrn_z_{tag}")
        l_done = self.lbl(f"lrn_d_{tag}")
        self.emit(f"    // --- load_rmsnorm_1024_mma_1pass({tag}, sk7={from_splitk7}, emb={from_embed_toks_ptr is not None}) ---")
        self.emit("    and.b32 %r_tmp0, %r_warp, 7; shr.u32 %r_tmp1, %r_warp, 3;")
        self.emit("    shr.u32 %r_tmp2, %r_lane, 2; shl.b32 %r_tmp2, %r_tmp2, 9;")
        self.emit("    and.b32 %r_tmp3, %r_lane, 1; shl.b32 %r_tmp3, %r_tmp3, 1; shl.b32 %r_i0, %r_tmp0, 2; add.u32 %r_i0, %r_i0, %r_tmp3; shl.b32 %r_i0, %r_i0, 4;")
        self.emit("    shr.u32 %r_tmp3, %r_lane, 1; and.b32 %r_tmp3, %r_tmp3, 1; shl.b32 %r_tmp3, %r_tmp3, 1; add.u32 %r_tmp3, %r_tmp3, %r_tmp1; shl.b32 %r_tmp3, %r_tmp3, 2;")
        self.emit("    add.u32 %r_i0, %r_i0, %r_tmp2; add.u32 %r_i0, %r_i0, %r_tmp3; cvt.u64.u32 %rd_sa, %r_i0; add.u64 %rd_sa, %rd_smem, %rd_sa;")
        self.emit(f"    setp.ge.u32 %p0, %r_warp, {batch_reg}; @%p0 bra {l_zero};")

        self.emit("    mul.wide.u32 %rd_tmp0, %r_warp, 4096;")
        if from_embed_toks_ptr is not None:
            self.emit(f"    mul.wide.u32 %rd_tmp1, %r_warp, 4; add.u64 %rd_tmp1, {from_embed_toks_ptr}, %rd_tmp1; ld.global.u32 %r_tok0, [%rd_tmp1];")
            self.emit("    mul.wide.u32 %rd_tmp1, %r_tok0, 2048; add.u64 %rd_w0, %rd_embed, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane8;")
        elif from_splitk7:
            self.emit("    add.u64 %rd_w0, %rd_split_out, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            if res_add_ptr is not None:
                self.emit(f"    add.u64 %rd_w2, {res_add_ptr}, %rd_tmp0; add.u64 %rd_w2, %rd_w2, %rd_lane16;")
        else:
            self.emit(f"    add.u64 %rd_w0, {src_ptr}, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
        if save_res_ptr is not None:
            self.emit(f"    add.u64 %rd_w1, {save_res_ptr}, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_lane16;")

        self.emit("    mov.f32 %f_acc0, 0f00000000;")
        for g in range(8):
            r0, r1, r2, r3 = reg_groups[g]
            if from_embed_toks_ptr is not None:
                self.emit(f"    ld.global.v2.u32 {{%r_a0, %r_a1}}, [%rd_w0 + {g*256}];")
                self.emit(f"    shl.b32 %r_u0, %r_a0, 16; mov.b32 {r0}, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 {r1}, %r_u1;")
                self.emit(f"    shl.b32 %r_u0, %r_a1, 16; mov.b32 {r2}, %r_u0; and.b32 %r_u1, %r_a1, 0xFFFF0000; mov.b32 {r3}, %r_u1;")
            elif from_splitk7:
                self.emit(f"    ld.global.v4.f32 {{{r0}, {r1}, {r2}, {r3}}}, [%rd_w0 + {g*512}];")
                for sk in range(1, splitk_n):
                    self.emit(f"    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_w0 + {sk*65536 + g*512}];")
                    self.emit(f"    add.f32 {r0}, {r0}, %f_x0; add.f32 {r1}, {r1}, %f_x1; add.f32 {r2}, {r2}, %f_x2; add.f32 {r3}, {r3}, %f_x3;")
                if res_add_ptr is not None:
                    self.emit(f"    ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_w2 + {g*512}];")
                    self.emit(f"    add.f32 {r0}, {r0}, %f_x0; add.f32 {r1}, {r1}, %f_x1; add.f32 {r2}, {r2}, %f_x2; add.f32 {r3}, {r3}, %f_x3;")
            else:
                self.emit(f"    ld.global.v4.f32 {{{r0}, {r1}, {r2}, {r3}}}, [%rd_w0 + {g*512}];")
            self.emit(f"    fma.rn.f32 %f_acc0, {r0}, {r0}, %f_acc0; fma.rn.f32 %f_acc0, {r1}, {r1}, %f_acc0; fma.rn.f32 %f_acc0, {r2}, {r2}, %f_acc0; fma.rn.f32 %f_acc0, {r3}, {r3}, %f_acc0;")
            if save_res_ptr is not None:
                l_sr = self.lbl(f"sr_{tag}_{g}")
                self.emit(f"    @!%p_b0 bra {l_sr}; st.global.v4.f32 [%rd_w1 + {g*512}], {{{r0}, {r1}, {r2}, {r3}}};\n{l_sr}:")

        self.warp_reduce_sum("%f_acc0")
        self.emit("    fma.rn.f32 %f_acc0, %f_acc0, 0f3A800000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0;")
        self.emit(f"    add.u64 %rd_w2, {norm_w_ptr}, %rd_lane16;")
        self.emit(f"    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSCALE}], 0f3F800000;")
        if save_f32_ptr is not None:
            self.emit(f"    mul.wide.u32 %rd_tmp0, %r_warp, 4096; add.u64 %rd_w1, {save_f32_ptr}, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_lane16;")

        # Multiply in-register values by rstd * norm_w -> FP16x2 SMEM + xsum (+ optional CTA0 f32 save)!
        for g in range(8):
            r0, r1, r2, r3 = reg_groups[g]
            self.emit(f"    ld.global.v4.f32 {{%f_w0, %f_w1, %f_w2, %f_w3}}, [%rd_w2 + {g*512}];")
            self.emit(f"    mul.f32 {r0}, {r0}, %f_rstd; mul.f32 {r0}, {r0}, %f_w0; mul.f32 {r1}, {r1}, %f_rstd; mul.f32 {r1}, {r1}, %f_w1;")
            self.emit(f"    mul.f32 {r2}, {r2}, %f_rstd; mul.f32 {r2}, {r2}, %f_w2; mul.f32 {r3}, {r3}, %f_rstd; mul.f32 {r3}, {r3}, %f_w3;")
            if save_f32_ptr is not None:
                l_sf = self.lbl(f"sf_{tag}_{g}")
                self.emit(f"    @!%p_b0 bra {l_sf}; st.global.v4.f32 [%rd_w1 + {g*512}], {{{r0}, {r1}, {r2}, {r3}}};\n{l_sf}:")
            self.emit(f"    cvt.rn.f16x2.f32 %b_w0, {r1}, {r0}; cvt.rn.f16x2.f32 %b_w1, {r3}, {r2};")
            self.emit(f"    st.shared.u32 [%rd_sa + {g*4096}], %b_w0; st.shared.u32 [%rd_sa + {g*4096 + 16}], %b_w1;")
            self.emit(f"    add.f32 %f_acc0, {r0}, {r1}; add.f32 %f_t0, {r2}, {r3}; add.f32 %f_acc0, %f_acc0, %f_t0;")
            self.warp_reduce_sum("%f_acc0")
            self.emit(f"    @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSUM + g*64}], %f_acc0;")
        self.emit(f"    bra {l_done};")

        self.emit(f"{l_zero}:")
        self.emit(f"    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSCALE}], 0f3F800000;")
        for g in range(8):
            self.emit(f"    st.shared.u32 [%rd_sa + {g*4096}], 0; st.shared.u32 [%rd_sa + {g*4096 + 16}], 0;")
            self.emit(f"    @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSUM + g*64}], 0f00000000;")
        self.emit(f"{l_done}: bar.sync 0;")

    def emit_load_slice_f32_mma(
        self,
        tag: str,
        batch_reg: str,
        src_ptr: str,
        row_stride_bytes: int,
        g_start_reg: str,
        n_groups: int | None = None,
        n_groups_reg: str | None = None,
    ):
        """Load g_cnt x 128 FP32 slice starting at group g_start_reg into lane-direct mma.sync SMEM!
        Supports static n_groups (e.g. 4 for Split-K=7 MLP_Down) OR dynamic n_groups_reg (2 or 3 for K=2048)!"""
        l_zero = self.lbl(f"lsf_z_{tag}")
        l_done = self.lbl(f"lsf_d_{tag}")
        self.emit(f"    // --- load_slice_f32_mma({tag}, ng={n_groups}, reg={n_groups_reg}) ---")
        self.emit("    and.b32 %r_tmp0, %r_warp, 7; shr.u32 %r_tmp1, %r_warp, 3;")
        self.emit("    shr.u32 %r_tmp2, %r_lane, 2; shl.b32 %r_tmp2, %r_tmp2, 9;")
        self.emit("    and.b32 %r_tmp3, %r_lane, 1; shl.b32 %r_tmp3, %r_tmp3, 1; shl.b32 %r_i0, %r_tmp0, 2; add.u32 %r_i0, %r_i0, %r_tmp3; shl.b32 %r_i0, %r_i0, 4;")
        self.emit("    shr.u32 %r_tmp3, %r_lane, 1; and.b32 %r_tmp3, %r_tmp3, 1; shl.b32 %r_tmp3, %r_tmp3, 1; add.u32 %r_tmp3, %r_tmp3, %r_tmp1; shl.b32 %r_tmp3, %r_tmp3, 2;")
        self.emit("    add.u32 %r_i0, %r_i0, %r_tmp2; add.u32 %r_i0, %r_i0, %r_tmp3; cvt.u64.u32 %rd_sa, %r_i0; add.u64 %rd_sa, %rd_smem, %rd_sa;")
        self.emit(f"    setp.ge.u32 %p0, %r_warp, {batch_reg}; @%p0 bra {l_zero};")

        self.emit(f"    mul.wide.u32 %rd_tmp0, %r_warp, {row_stride_bytes}; mul.wide.u32 %rd_tmp1, {g_start_reg}, 512; add.u64 %rd_w0, {src_ptr}, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
        self.emit("    mov.f32 %f_maxs, 0f38D1B717;")
        if n_groups_reg is None:
            assert n_groups is not None
            # Hold up to 4 groups (16 regs!) directly in %f_d0..7, %f_g0..7 -> SINGLE GLOBAL PASS!!
            assert n_groups <= 4
            rg = [
                ("%f_d0", "%f_d1", "%f_d2", "%f_d3"),
                ("%f_d4", "%f_d5", "%f_d6", "%f_d7"),
                ("%f_g0", "%f_g1", "%f_g2", "%f_g3"),
                ("%f_g4", "%f_g5", "%f_g6", "%f_g7"),
            ]
            for g in range(n_groups):
                r0, r1, r2, r3 = rg[g]
                self.emit(f"    ld.global.v4.f32 {{{r0}, {r1}, {r2}, {r3}}}, [%rd_w0 + {g*512}];")
                for r in (r0, r1, r2, r3):
                    self.emit(f"    abs.f32 %f_t0, {r}; max.f32 %f_maxs, %f_maxs, %f_t0;")
            self.warp_reduce_max("%f_maxs")
            self.emit(f"    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSCALE}], %f_maxs;")
            self.emit("    rcp.approx.ftz.f32 %f_rstd, %f_maxs;")
            for g in range(n_groups):
                r0, r1, r2, r3 = rg[g]
                self.emit(f"    mul.f32 {r0}, {r0}, %f_rstd; mul.f32 {r1}, {r1}, %f_rstd; mul.f32 {r2}, {r2}, %f_rstd; mul.f32 {r3}, {r3}, %f_rstd;")
                self.emit(f"    cvt.rn.f16x2.f32 %b_w0, {r1}, {r0}; cvt.rn.f16x2.f32 %b_w1, {r3}, {r2};")
                self.emit(f"    st.shared.u32 [%rd_sa + {g*4096}], %b_w0; st.shared.u32 [%rd_sa + {g*4096 + 16}], %b_w1;")
                self.emit(f"    add.f32 %f_acc0, {r0}, {r1}; add.f32 %f_t0, {r2}, {r3}; add.f32 %f_acc0, %f_acc0, %f_t0;")
                self.warp_reduce_sum("%f_acc0")
                self.emit(f"    @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSUM + g*64}], %f_acc0;")
            self.emit(f"    bra {l_done};")
            self.emit(f"{l_zero}:")
            self.emit(f"    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSCALE}], 0f3F800000;")
            for g in range(n_groups):
                self.emit(f"    st.shared.u32 [%rd_sa + {g*4096}], 0; st.shared.u32 [%rd_sa + {g*4096 + 16}], 0;")
                self.emit(f"    @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSUM + g*64}], 0f00000000;")
        else:
            # Dynamic n_groups_reg in {2, 3} -> SINGLE PASS in regs (%f_d0..7, %f_g0..3)!!
            self.emit("    ld.global.v4.f32 {%f_d0, %f_d1, %f_d2, %f_d3}, [%rd_w0 + 0];")
            self.emit("    ld.global.v4.f32 {%f_d4, %f_d5, %f_d6, %f_d7}, [%rd_w0 + 512];")
            self.emit("    mov.f32 %f_g0, 0f00000000; mov.f32 %f_g1, 0f00000000; mov.f32 %f_g2, 0f00000000; mov.f32 %f_g3, 0f00000000;")
            l_s3 = self.lbl(f"lsf3_{tag}")
            self.emit(f"    setp.lt.u32 %p0, {n_groups_reg}, 3; @%p0 bra {l_s3}; ld.global.v4.f32 {{%f_g0, %f_g1, %f_g2, %f_g3}}, [%rd_w0 + 1024];\n{l_s3}:")
            for r in ("%f_d0", "%f_d1", "%f_d2", "%f_d3", "%f_d4", "%f_d5", "%f_d6", "%f_d7", "%f_g0", "%f_g1", "%f_g2", "%f_g3"):
                self.emit(f"    abs.f32 %f_t0, {r}; max.f32 %f_maxs, %f_maxs, %f_t0;")
            self.warp_reduce_max("%f_maxs")
            self.emit(f"    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSCALE}], %f_maxs;")
            self.emit("    rcp.approx.ftz.f32 %f_rstd, %f_maxs;")
            for g, (r0, r1, r2, r3) in enumerate([("%f_d0", "%f_d1", "%f_d2", "%f_d3"), ("%f_d4", "%f_d5", "%f_d6", "%f_d7"), ("%f_g0", "%f_g1", "%f_g2", "%f_g3")]):
                self.emit(f"    mul.f32 {r0}, {r0}, %f_rstd; mul.f32 {r1}, {r1}, %f_rstd; mul.f32 {r2}, {r2}, %f_rstd; mul.f32 {r3}, {r3}, %f_rstd;")
                self.emit(f"    cvt.rn.f16x2.f32 %b_w0, {r1}, {r0}; cvt.rn.f16x2.f32 %b_w1, {r3}, {r2};")
                self.emit(f"    st.shared.u32 [%rd_sa + {g*4096}], %b_w0; st.shared.u32 [%rd_sa + {g*4096 + 16}], %b_w1;")
                self.emit(f"    add.f32 %f_acc0, {r0}, {r1}; add.f32 %f_t0, {r2}, {r3}; add.f32 %f_acc0, %f_acc0, %f_t0;")
                self.warp_reduce_sum("%f_acc0")
                self.emit(f"    @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSUM + g*64}], %f_acc0;")
            self.emit(f"    bra {l_done};")
            self.emit(f"{l_zero}:")
            self.emit(f"    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSCALE}], 0f3F800000;")
            for g in range(3):
                self.emit(f"    st.shared.u32 [%rd_sa + {g*4096}], 0; st.shared.u32 [%rd_sa + {g*4096 + 16}], 0;")
                self.emit(f"    @%p_lane0 st.shared.f32 [%rd_sx + {self.S_XSUM + g*64}], 0f00000000;")
        self.emit(f"{l_done}: bar.sync 0;")

    def _emit_mma_16x16_g128_body(self, w_regs: list[str], wb_regs: list[str], tile_sm_stride: int, sm_addr: str, a_addr: str, xs_addr: str):
        """Inner body for ONE g128 group across TWO 8-row tiles (16 rows x 16 tokens = 16 mma.sync.m16n8k16!)."""
        self.emit(f"    ld.global.L1::no_allocate.v2.u32 {{%r_sm0, %r_sm1}}, [{sm_addr} + 0];")
        self.emit(f"    ld.global.L1::no_allocate.v2.u32 {{%r_sm2, %r_sm3}}, [{sm_addr} + {tile_sm_stride}];")
        self.emit("    mov.f32 %f_g0, 0f00000000; mov.f32 %f_g1, 0f00000000; mov.f32 %f_g2, 0f00000000; mov.f32 %f_g3, 0f00000000;")
        self.emit("    mov.f32 %f_g4, 0f00000000; mov.f32 %f_g5, 0f00000000; mov.f32 %f_g6, 0f00000000; mov.f32 %f_g7, 0f00000000;")
        for j in range(4):
            wr, wbr = w_regs[j], wb_regs[j]
            off0, off1 = (2 * j) * 512, (2 * j + 1) * 512
            self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [{a_addr} + {off0}];")
            self.emit(f"    lop3.b32 %b_w0, {wr}, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w0, %b_w0, %b_c6400;")
            self.emit(f"    shr.u32 %r_u0, {wr}, 4; lop3.b32 %b_w1, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w1, %b_w1, %b_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_g0, %f_g1, %f_g2, %f_g3}, {%r_x0, %r_x1, %r_x2, %r_x3}, {%b_w0, %b_w1}, {%f_g0, %f_g1, %f_g2, %f_g3};")
            self.emit(f"    lop3.b32 %b_w0, {wbr}, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w0, %b_w0, %b_c6400;")
            self.emit(f"    shr.u32 %r_u0, {wbr}, 4; lop3.b32 %b_w1, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w1, %b_w1, %b_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_g4, %f_g5, %f_g6, %f_g7}, {%r_x0, %r_x1, %r_x2, %r_x3}, {%b_w0, %b_w1}, {%f_g4, %f_g5, %f_g6, %f_g7};")

            self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [{a_addr} + {off1}];")
            self.emit(f"    shr.u32 %r_u0, {wr}, 8; lop3.b32 %b_w0, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w0, %b_w0, %b_c6400;")
            self.emit(f"    shr.u32 %r_u0, {wr}, 12; lop3.b32 %b_w1, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w1, %b_w1, %b_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_g0, %f_g1, %f_g2, %f_g3}, {%r_x0, %r_x1, %r_x2, %r_x3}, {%b_w0, %b_w1}, {%f_g0, %f_g1, %f_g2, %f_g3};")
            self.emit(f"    shr.u32 %r_u0, {wbr}, 8; lop3.b32 %b_w0, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w0, %b_w0, %b_c6400;")
            self.emit(f"    shr.u32 %r_u0, {wbr}, 12; lop3.b32 %b_w1, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w1, %b_w1, %b_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_g4, %f_g5, %f_g6, %f_g7}, {%r_x0, %r_x1, %r_x2, %r_x3}, {%b_w0, %b_w1}, {%f_g4, %f_g5, %f_g6, %f_g7};")

        self.emit(f"    ld.shared.f32 %f_xs0, [{xs_addr} + 0]; ld.shared.f32 %f_xs1, [{xs_addr} + 32];")
        self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %r_sm0; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
        self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %r_sm1; cvt.f32.f16 %f_w2, %h_tmp0; cvt.f32.f16 %f_w3, %h_tmp1;")
        self.emit("    fma.rn.f32 %f_d0, %f_g0, %f_w0, %f_d0; fma.rn.f32 %f_d0, %f_xs0, %f_w1, %f_d0;")
        self.emit("    fma.rn.f32 %f_d1, %f_g1, %f_w2, %f_d1; fma.rn.f32 %f_d1, %f_xs0, %f_w3, %f_d1;")
        self.emit("    fma.rn.f32 %f_d2, %f_g2, %f_w0, %f_d2; fma.rn.f32 %f_d2, %f_xs1, %f_w1, %f_d2;")
        self.emit("    fma.rn.f32 %f_d3, %f_g3, %f_w2, %f_d3; fma.rn.f32 %f_d3, %f_xs1, %f_w3, %f_d3;")
        self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %r_sm2; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
        self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %r_sm3; cvt.f32.f16 %f_w2, %h_tmp0; cvt.f32.f16 %f_w3, %h_tmp1;")
        self.emit("    fma.rn.f32 %f_d4, %f_g4, %f_w0, %f_d4; fma.rn.f32 %f_d4, %f_xs0, %f_w1, %f_d4;")
        self.emit("    fma.rn.f32 %f_d5, %f_g5, %f_w2, %f_d5; fma.rn.f32 %f_d5, %f_xs0, %f_w3, %f_d5;")
        self.emit("    fma.rn.f32 %f_d6, %f_g6, %f_w0, %f_d6; fma.rn.f32 %f_d6, %f_xs1, %f_w1, %f_d6;")
        self.emit("    fma.rn.f32 %f_d7, %f_g7, %f_w2, %f_d7; fma.rn.f32 %f_d7, %f_xs1, %f_w3, %f_d7;")

    def _emit_mma_1x8_g128_compute(self, w_regs: list[str], sm_lo: str, sm_hi: str, a_addr: str, a_off: int, xs_addr: str, xs_off: int):
        """Compute ONE 8-row x g128 group from preloaded weight/scale regs into FP32 %f_d0..3."""
        self.emit("    mov.f32 %f_g0, 0f00000000; mov.f32 %f_g1, 0f00000000; mov.f32 %f_g2, 0f00000000; mov.f32 %f_g3, 0f00000000;")
        for j in range(4):
            wr = w_regs[j]
            off0, off1 = a_off + (2 * j) * 512, a_off + (2 * j + 1) * 512
            self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [{a_addr} + {off0}];")
            self.emit(f"    lop3.b32 %b_w0, {wr}, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w0, %b_w0, %b_c6400;")
            self.emit(f"    shr.u32 %r_u0, {wr}, 4; lop3.b32 %b_w1, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w1, %b_w1, %b_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_g0, %f_g1, %f_g2, %f_g3}, {%r_x0, %r_x1, %r_x2, %r_x3}, {%b_w0, %b_w1}, {%f_g0, %f_g1, %f_g2, %f_g3};")
            self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [{a_addr} + {off1}];")
            self.emit(f"    shr.u32 %r_u0, {wr}, 8; lop3.b32 %b_w0, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w0, %b_w0, %b_c6400;")
            self.emit(f"    shr.u32 %r_u0, {wr}, 12; lop3.b32 %b_w1, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w1, %b_w1, %b_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_g0, %f_g1, %f_g2, %f_g3}, {%r_x0, %r_x1, %r_x2, %r_x3}, {%b_w0, %b_w1}, {%f_g0, %f_g1, %f_g2, %f_g3};")
        self.emit(f"    ld.shared.f32 %f_xs0, [{xs_addr} + {xs_off}]; ld.shared.f32 %f_xs1, [{xs_addr} + {xs_off + 32}];")
        self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, {sm_lo}; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
        self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, {sm_hi}; cvt.f32.f16 %f_w2, %h_tmp0; cvt.f32.f16 %f_w3, %h_tmp1;")
        self.emit("    fma.rn.f32 %f_d0, %f_g0, %f_w0, %f_d0; fma.rn.f32 %f_d0, %f_xs0, %f_w1, %f_d0;")
        self.emit("    fma.rn.f32 %f_d1, %f_g1, %f_w2, %f_d1; fma.rn.f32 %f_d1, %f_xs0, %f_w3, %f_d1;")
        self.emit("    fma.rn.f32 %f_d2, %f_g2, %f_w0, %f_d2; fma.rn.f32 %f_d2, %f_xs1, %f_w1, %f_d2;")
        self.emit("    fma.rn.f32 %f_d3, %f_g3, %f_w2, %f_d3; fma.rn.f32 %f_d3, %f_xs1, %f_w3, %f_d3;")

    def emit_mma_w4_k1024(self, tag: str, batch_reg: str, q4_ptr: str, sm_ptr: str, out_ptr: str, out_stride_bytes: int, out_dim: int, mode: str = "plain"):
        """16-token Multi-SM Tensor Core mma.sync.m16n8k16 W4A16 GEMM for K=1024 (xscale=1.0)!
        Dynamically scales across ANY SM count (28 -> 256 SMs):
        - mode == 'plain': full waves at 1 warp/tile (2x dual-group MLP) + Zero-Tail 4-warp cooperative
                           Split-K=4 in SMEM for remainder tiles (and all tiles when N/8 < N_SM*16)!
        - mode == 'silu_mul': 448 paired gate+up tiles; uses 1.000-wave 1 warp/tile at N_SM < 56 and
                              4-warp cooperative Split-K=4 in SMEM (2g/warp, 1 wave on 128+ SMs!) at N_SM >= 56!"""
        n_tiles = out_dim // 8
        total_warps = self.n_sms * 16
        tail_teams = self.n_sms * 4
        if mode == "silu_mul" and self.n_sms >= 56:
            # 4-warp cooperative Split-K=4 in SMEM for 448 paired gate+up tiles (100% SM saturation on 3090/4090/H100/5090/B200!)
            S_TAIL = 34048  # 16 warps x 1024 B = 16,384 B -> ends at 50,432 < 86,016 B!
            n_waves = (n_tiles + tail_teams - 1) // tail_teams
            self.emit(f"    // --- mma_w4_k1024_coop4_silu({tag}, N={out_dim}, sms={self.n_sms}, waves={n_waves}) ---")
            self.emit(f"    shl.b32 %r_tmp0, %r_gid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; add.u64 %rd_sx, %rd_sx, {self.S_XSUM};")
            self.emit("    add.u64 %rd_sa, %rd_smem, %rd_lane16;")
            self.emit("    shr.u32 %r_s3, %r_warp, 2; and.b32 %r_st, %r_warp, 3;")
            self.emit(f"    shl.b32 %r_tmp0, %r_warp, 10; add.u32 %r_tmp0, %r_tmp0, {S_TAIL}; cvt.u64.u32 %rd_tmp2, %r_tmp0; add.u64 %rd_tmp2, %rd_smem, %rd_tmp2; add.u64 %rd_tmp2, %rd_tmp2, %rd_lane16;")
            self.emit(f"    shl.b32 %r_tmp0, %r_s3, 12; add.u32 %r_tmp0, %r_tmp0, {S_TAIL}; cvt.u64.u32 %rd_tmp3, %r_tmp0; add.u64 %rd_tmp3, %rd_smem, %rd_tmp3; add.u64 %rd_tmp3, %rd_tmp3, %rd_lane16;")
            self.emit("    shl.b32 %r_tmp0, %r_st, 13; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w1, %rd_sa, %rd_tmp0;")
            self.emit("    shl.b32 %r_tmp0, %r_st, 7;  cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w3, %rd_sx, %rd_tmp0;")
            self.emit("    shl.b32 %r_tmp0, %r_bid, 2; add.u32 %r_p, %r_tmp0, %r_s3;")
            for tw in range(n_waves):
                l_tc = self.lbl(f"mm10sc_{tag}_{tw}")
                l_tr = self.lbl(f"mm10sr_{tag}_{tw}")
                l_ts0 = self.lbl(f"mm10ss0_{tag}_{tw}")
                self.emit(f"    setp.ge.u32 %p0, %r_p, {n_tiles}; @%p0 bra {l_tc};")
                self.emit("    shl.b32 %r_tmp0, %r_p, 1;")
                self.emit(f"    mul.wide.u32 %rd_w0, %r_tmp0, 4096; shl.b32 %r_tmp1, %r_st, 10; cvt.u64.u32 %rd_tmp0, %r_tmp1; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
                self.emit(f"    mul.wide.u32 %rd_w2, %r_tmp0, 256;  shl.b32 %r_tmp1, %r_st, 6;  cvt.u64.u32 %rd_tmp0, %r_tmp1; add.u64 %rd_w2, {sm_ptr}, %rd_w2; add.u64 %rd_w2, %rd_w2, %rd_tmp0; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
                self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
                self.emit("    mov.f32 %f_d4, 0f00000000; mov.f32 %f_d5, 0f00000000; mov.f32 %f_d6, 0f00000000; mov.f32 %f_d7, 0f00000000;")
                # Group 0 of 2
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 4096];")
                self._emit_mma_16x16_g128_body(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], 256, "%rd_w2", "%rd_w1", "%rd_w3")
                # Group 1 of 2
                self.emit("    add.u64 %rd_w0, %rd_w0, 512; add.u64 %rd_w2, %rd_w2, 32;")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 4096];")
                self.emit("    add.u64 %rd_tmp0, %rd_w1, 4096; add.u64 %rd_tmp1, %rd_w3, 64;")
                self._emit_mma_16x16_g128_body(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], 256, "%rd_w2", "%rd_tmp0", "%rd_tmp1")
                self.emit("    st.shared.v4.f32 [%rd_tmp2 + 0], {%f_d0, %f_d1, %f_d2, %f_d3};")
                self.emit("    st.shared.v4.f32 [%rd_tmp2 + 512], {%f_d4, %f_d5, %f_d6, %f_d7};")
                self.emit(f"{l_tc}: bar.sync 0;")
                self.emit(f"    setp.ge.u32 %p0, %r_p, {n_tiles}; @%p0 bra {l_tr}; setp.ne.u32 %p0, %r_st, 0; @%p0 bra {l_tr};")
                for sub_i in (1, 2, 3):
                    self.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp3 + {sub_i * 1024}];")
                    self.emit("    add.f32 %f_d0, %f_d0, %f_x0; add.f32 %f_d1, %f_d1, %f_x1; add.f32 %f_d2, %f_d2, %f_x2; add.f32 %f_d3, %f_d3, %f_x3;")
                    self.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp3 + {sub_i * 1024 + 512}];")
                    self.emit("    add.f32 %f_d4, %f_d4, %f_x0; add.f32 %f_d5, %f_d5, %f_x1; add.f32 %f_d6, %f_d6, %f_x2; add.f32 %f_d7, %f_d7, %f_x3;")
                self.fast_silu("%f_d0", "%f_d0", "%f_t0"); self.emit("    mul.f32 %f_d0, %f_d0, %f_d4;")
                self.fast_silu("%f_d1", "%f_d1", "%f_t0"); self.emit("    mul.f32 %f_d1, %f_d1, %f_d5;")
                self.fast_silu("%f_d2", "%f_d2", "%f_t0"); self.emit("    mul.f32 %f_d2, %f_d2, %f_d6;")
                self.fast_silu("%f_d3", "%f_d3", "%f_t0"); self.emit("    mul.f32 %f_d3, %f_d3, %f_d7;")
                self.emit("    shl.b32 %r_row0, %r_p, 3; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
                self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_ts0}; mul.wide.u32 %rd_tmp1, %r_gid, {out_stride_bytes}; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d0, %f_d1}};")
                self.emit(f"{l_ts0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_tr}; mul.wide.u32 %rd_tmp1, %r_tmp1, {out_stride_bytes}; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d2, %f_d3}};")
                self.emit(f"{l_tr}:")
                if tw + 1 < n_waves:
                    self.emit(f"    bar.sync 0; add.u32 %r_p, %r_p, {tail_teams};")
            return

        use_coop_tail = (mode == "plain") and (n_tiles % total_warps != 0)
        full_tiles = (n_tiles // total_warps) * total_warps if use_coop_tail else n_tiles
        rem_tiles = n_tiles - full_tiles
        l_lp = self.lbl(f"mm10_{tag}")
        l_dn = self.lbl(f"mm10d_{tag}")
        l_gl = self.lbl(f"mm10g_{tag}")
        l_gd = self.lbl(f"mm10gd_{tag}")
        self.emit(f"    // --- mma_w4_k1024({tag}, N={out_dim}, mode={mode}, sms={self.n_sms}, full={full_tiles}, rem={rem_tiles}) ---")
        self.emit(f"    shl.b32 %r_tmp0, %r_gid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; add.u64 %rd_sx, %rd_sx, {self.S_XSUM};")
        self.emit("    add.u64 %rd_sa, %rd_smem, %rd_lane16;")
        if full_tiles > 0:
            self.emit("    mul.lo.u32 %r_tmp0, %r_bid, 16; add.u32 %r_p, %r_tmp0, %r_warp; mul.lo.u32 %r_ppc, %r_nctas, 16;")
            self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, {full_tiles}; @%p0 bra {l_dn};")
            if mode == "silu_mul":
                self.emit("    shl.b32 %r_tmp0, %r_p, 1;")
                self.emit(f"    mul.wide.u32 %rd_w0, %r_tmp0, 4096; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
                self.emit(f"    mul.wide.u32 %rd_w2, %r_tmp0, 256;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
                self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
                self.emit("    mov.f32 %f_d4, 0f00000000; mov.f32 %f_d5, 0f00000000; mov.f32 %f_d6, 0f00000000; mov.f32 %f_d7, 0f00000000;")
                self.emit("    mov.u32 %r_j, 0; mov.u64 %rd_tmp2, %rd_sa; mov.u64 %rd_tmp3, %rd_sx;")
                self.emit(f"{l_gl}: setp.ge.u32 %p0, %r_j, 8; @%p0 bra {l_gd};")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 4096];")
                self._emit_mma_16x16_g128_body(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], 256, "%rd_w2", "%rd_tmp2", "%rd_tmp3")
                self.emit(f"    add.u32 %r_j, %r_j, 1; add.u64 %rd_w0, %rd_w0, 512; add.u64 %rd_w2, %rd_w2, 32; add.u64 %rd_tmp2, %rd_tmp2, 4096; add.u64 %rd_tmp3, %rd_tmp3, 64; bra {l_gl};")
                self.emit(f"{l_gd}:")
                self.fast_silu("%f_d0", "%f_d0", "%f_t0"); self.emit("    mul.f32 %f_d0, %f_d0, %f_d4;")
                self.fast_silu("%f_d1", "%f_d1", "%f_t0"); self.emit("    mul.f32 %f_d1, %f_d1, %f_d5;")
                self.fast_silu("%f_d2", "%f_d2", "%f_t0"); self.emit("    mul.f32 %f_d2, %f_d2, %f_d6;")
                self.fast_silu("%f_d3", "%f_d3", "%f_t0"); self.emit("    mul.f32 %f_d3, %f_d3, %f_d7;")
            else:
                self.emit(f"    mul.wide.u32 %rd_w0, %r_p, 4096; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
                self.emit(f"    mul.wide.u32 %rd_w2, %r_p, 256;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
                self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
                self.emit("    mov.u32 %r_j, 0; mov.u64 %rd_tmp2, %rd_sa; mov.u64 %rd_tmp3, %rd_sx;")
                self.emit(f"{l_gl}: setp.ge.u32 %p0, %r_j, 8; @%p0 bra {l_gd};")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
                self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 0];")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
                self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 32];")
                self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_tmp2", 0, "%rd_tmp3", 0)
                self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_tmp2", 4096, "%rd_tmp3", 64)
                self.emit(f"    add.u32 %r_j, %r_j, 2; add.u64 %rd_w0, %rd_w0, 1024; add.u64 %rd_w2, %rd_w2, 64; add.u64 %rd_tmp2, %rd_tmp2, 8192; add.u64 %rd_tmp3, %rd_tmp3, 128; bra {l_gl};")
                self.emit(f"{l_gd}:")
            self.emit("    shl.b32 %r_row0, %r_p, 3; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
            l_s0 = self.lbl(f"mm10s0_{tag}")
            l_s1 = self.lbl(f"mm10s1_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_s0};")
            self.emit(f"    mul.wide.u32 %rd_tmp1, %r_gid, {out_stride_bytes}; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;")
            self.emit("    st.global.v2.f32 [%rd_tmp1 + 0], {%f_d0, %f_d1};")
            self.emit(f"{l_s0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_s1};")
            self.emit(f"    mul.wide.u32 %rd_tmp1, %r_tmp1, {out_stride_bytes}; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;")
            self.emit("    st.global.v2.f32 [%rd_tmp1 + 0], {%f_d2, %f_d3};")
            self.emit(f"{l_s1}: add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};\n{l_dn}:")

        if use_coop_tail:
            # Phase 2: ZERO-TAIL 4-warp cooperative Split-K=4 in SMEM (34048..42239)!
            S_TAIL = 34048
            n_tail_waves = (rem_tiles + tail_teams - 1) // tail_teams
            self.emit("    shr.u32 %r_s3, %r_warp, 2; and.b32 %r_st, %r_warp, 3;")
            self.emit(f"    shl.b32 %r_tmp0, %r_warp, 9; add.u32 %r_tmp0, %r_tmp0, {S_TAIL}; cvt.u64.u32 %rd_tmp2, %r_tmp0; add.u64 %rd_tmp2, %rd_smem, %rd_tmp2; add.u64 %rd_tmp2, %rd_tmp2, %rd_lane16;")
            self.emit(f"    shl.b32 %r_tmp0, %r_s3, 11; add.u32 %r_tmp0, %r_tmp0, {S_TAIL}; cvt.u64.u32 %rd_tmp3, %r_tmp0; add.u64 %rd_tmp3, %rd_smem, %rd_tmp3; add.u64 %rd_tmp3, %rd_tmp3, %rd_lane16;")
            self.emit("    shl.b32 %r_tmp0, %r_st, 13; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w1, %rd_sa, %rd_tmp0;")
            self.emit("    shl.b32 %r_tmp0, %r_st, 7;  cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w3, %rd_sx, %rd_tmp0;")
            self.emit("    shl.b32 %r_tmp0, %r_bid, 2; add.u32 %r_p, %r_tmp0, %r_s3;")
            if full_tiles > 0:
                self.emit(f"    add.u32 %r_p, %r_p, {full_tiles};")
            for tw in range(n_tail_waves):
                l_tc = self.lbl(f"mm10tc_{tag}_{tw}")
                l_tr = self.lbl(f"mm10tr_{tag}_{tw}")
                l_ts0 = self.lbl(f"mm10ts0_{tag}_{tw}")
                self.emit(f"    setp.ge.u32 %p0, %r_p, {n_tiles}; @%p0 bra {l_tc};")
                self.emit(f"    mul.wide.u32 %rd_w0, %r_p, 4096; shl.b32 %r_tmp0, %r_st, 10; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
                self.emit(f"    mul.wide.u32 %rd_w2, %r_p, 256;  shl.b32 %r_tmp0, %r_st, 6;  cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w2, {sm_ptr}, %rd_w2; add.u64 %rd_w2, %rd_w2, %rd_tmp0; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
                self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
                self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 0];")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
                self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 32];")
                self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_w1", 0, "%rd_w3", 0)
                self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_w1", 4096, "%rd_w3", 64)
                self.emit("    st.shared.v4.f32 [%rd_tmp2], {%f_d0, %f_d1, %f_d2, %f_d3};")
                self.emit(f"{l_tc}: bar.sync 0;")
                self.emit(f"    setp.ge.u32 %p0, %r_p, {n_tiles}; @%p0 bra {l_tr}; setp.ne.u32 %p0, %r_st, 0; @%p0 bra {l_tr};")
                for sub_i in (1, 2, 3):
                    self.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp3 + {sub_i * 512}];")
                    self.emit("    add.f32 %f_d0, %f_d0, %f_x0; add.f32 %f_d1, %f_d1, %f_x1; add.f32 %f_d2, %f_d2, %f_x2; add.f32 %f_d3, %f_d3, %f_x3;")
                self.emit("    shl.b32 %r_row0, %r_p, 3; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
                self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_ts0}; mul.wide.u32 %rd_tmp1, %r_gid, {out_stride_bytes}; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d0, %f_d1}};")
                self.emit(f"{l_ts0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_tr}; mul.wide.u32 %rd_tmp1, %r_tmp1, {out_stride_bytes}; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d2, %f_d3}};")
                self.emit(f"{l_tr}:")
                if tw + 1 < n_tail_waves:
                    self.emit(f"    bar.sync 0; add.u32 %r_p, %r_p, {tail_teams};")

    def emit_mma_w4_splitk7_n1024(
        self,
        tag: str,
        batch_reg: str,
        src_ptr: str,
        src_stride_bytes: int,
        q4_ptr: str,
        sm_ptr: str,
        out_ptr: str | None,
        res_ptr: str | None,
        total_groups: int,
        prof_slot: int | None = None,
        atomic_inplace: bool = False,
    ):
        """Multi-SM Split-K Tensor Core GEMM for N=1024 scaling cleanly from 28 to 256 SMs!
        - When atomic_inplace=True & n_sms >= 56:
            * total_groups == 28 (MLP_Down): Split-K=14 (2g/slice, up to 8 CTAs/slice = 112 CTAs = 1.000 wave!)
            * total_groups == 16 (O_proj):   Split-K=16 (1g/slice, up to 8 CTAs/slice = 128 CTAs = 1.000 wave!)
        - When atomic_inplace=False & n_sms >= 32 (mtp.fc / prefill):
            * total_groups == 16: Split-K=4 x 8 CTAs/slice = 32 CTAs (1.000 exact wave, 0 tail!)
            * total_groups == 28: Split-K=7 x 4 CTAs/slice = 28 CTAs (bid >= 28 skips cleanly!)
        - When n_sms == 28 (RTX 3060): preserves exact v10.4 Split-K=7 (MLP_Down) & Split-K=4 + 4-warp tail (O_proj)."""
        tile_q4_b = total_groups * 512
        tile_sm_b = total_groups * 32

        # High-SM dynamic atomic Split-K path (RTX 3090=82, A100=108, RTX 4090=128, H100=132, B200=148, RTX 5090=170!)
        if atomic_inplace and self.n_sms >= 56:
            assert out_ptr is not None
            n_splits = 14 if total_groups == 28 else 16
            g_per_split = total_groups // n_splits  # 2 for MLP_Down, 1 for O_proj
            ctas_per_slice = min(8, self.n_sms // n_splits)
            active_ctas = n_splits * ctas_per_slice
            stride_tiles = ctas_per_slice * 16
            l_skip = self.lbl(f"skhi_sk_{tag}")
            l_lp = self.lbl(f"skhi_lp_{tag}")
            l_dn = self.lbl(f"skhi_dn_{tag}")
            self.emit(f"    // --- mma_w4_splitk{n_splits}_n1024_hiSM({tag}, sms={self.n_sms}, active={active_ctas}, g={g_per_split}) ---")
            self.emit(f"    setp.ge.u32 %p0, %r_bid, {active_ctas}; @%p0 bra {l_skip};")
            self.emit(f"    div.u32 %r_s3, %r_bid, {ctas_per_slice}; rem.u32 %r_ppc, %r_bid, {ctas_per_slice};")
            if g_per_split == 2:
                self.emit("    shl.b32 %r_st, %r_s3, 1;")
            else:
                self.emit("    mov.u32 %r_st, %r_s3;")
            self.emit_load_slice_f32_mma(f"sk_{tag}", batch_reg, src_ptr, src_stride_bytes, "%r_st", n_groups=g_per_split)
            self.emit(f"    shl.b32 %r_tmp0, %r_gid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0;")
            self.emit(f"    ld.shared.f32 %f_sc0, [%rd_sx + {self.S_XSCALE}]; ld.shared.f32 %f_sc1, [%rd_sx + {self.S_XSCALE + 32}];")
            self.emit(f"    add.u64 %rd_sx, %rd_sx, {self.S_XSUM}; add.u64 %rd_sa, %rd_smem, %rd_lane16;")
            self.emit("    shl.b32 %r_tmp0, %r_ppc, 4; add.u32 %r_p, %r_tmp0, %r_warp;")
            self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, 128; @%p0 bra {l_dn};")
            self.emit(f"    mul.wide.u32 %rd_w0, %r_p, {tile_q4_b}; mul.wide.u32 %rd_tmp0, %r_st, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit(f"    mul.wide.u32 %rd_w2, %r_p, {tile_sm_b}; mul.wide.u32 %rd_tmp0, %r_st, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; add.u64 %rd_w2, %rd_w2, %rd_tmp0; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
            self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
            if g_per_split == 2:
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
                self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 0];")
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
                self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 32];")
                self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_sa", 0, "%rd_sx", 0)
                self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_sa", 4096, "%rd_sx", 64)
            else:
                self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
                self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 0];")
                self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_sa", 0, "%rd_sx", 0)
            self.emit("    mul.f32 %f_d0, %f_d0, %f_sc0; mul.f32 %f_d1, %f_d1, %f_sc0; mul.f32 %f_d2, %f_d2, %f_sc1; mul.f32 %f_d3, %f_d3, %f_sc1;")
            self.emit("    shl.b32 %r_row0, %r_p, 3; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
            l_s0 = self.lbl(f"skhis0_{tag}")
            l_s1 = self.lbl(f"skhis1_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_s0}; mul.wide.u32 %rd_tmp1, %r_gid, 4096; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; red.global.add.f32 [%rd_tmp1 + 0], %f_d0; red.global.add.f32 [%rd_tmp1 + 4], %f_d1;")
            self.emit(f"{l_s0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_s1}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4096; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; red.global.add.f32 [%rd_tmp1 + 0], %f_d2; red.global.add.f32 [%rd_tmp1 + 4], %f_d3;")
            self.emit(f"{l_s1}: add.u32 %r_p, %r_p, {stride_tiles}; bra {l_lp};\n{l_dn}:\n{l_skip}:")
            self.grid_sync(f"sk_{tag}", prof_slot=prof_slot)
            return

        # Non-atomic Split-K=4 with >= 32 SMs: 8 CTAs/slice = 32 CTAs = 1.000 exact wave, 0 tail!
        if (not atomic_inplace) and total_groups == 16 and self.n_sms >= 32:
            l_skip = self.lbl(f"sk4na_sk_{tag}")
            self.emit(f"    // --- mma_w4_splitk4_n1024_32cta({tag}, fused_next={out_ptr is None}) ---")
            self.emit(f"    setp.ge.u32 %p0, %r_bid, 32; @%p0 bra {l_skip};")
            self.emit("    shr.u32 %r_s3, %r_bid, 3; and.b32 %r_ppc, %r_bid, 7; shl.b32 %r_st, %r_s3, 2;")
            self.emit_load_slice_f32_mma(f"sk_{tag}", batch_reg, src_ptr, src_stride_bytes, "%r_st", n_groups=4)
            self.emit(f"    shl.b32 %r_tmp0, %r_gid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0;")
            self.emit(f"    ld.shared.f32 %f_sc0, [%rd_sx + {self.S_XSCALE}]; ld.shared.f32 %f_sc1, [%rd_sx + {self.S_XSCALE + 32}];")
            self.emit(f"    add.u64 %rd_sx, %rd_sx, {self.S_XSUM}; add.u64 %rd_sa, %rd_smem, %rd_lane16;")
            self.emit("    shl.b32 %r_tmp0, %r_ppc, 4; add.u32 %r_p, %r_tmp0, %r_warp;")
            self.emit(f"    mul.wide.u32 %rd_w0, %r_p, {tile_q4_b}; mul.wide.u32 %rd_tmp0, %r_st, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit(f"    mul.wide.u32 %rd_w2, %r_p, {tile_sm_b}; mul.wide.u32 %rd_tmp0, %r_st, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; add.u64 %rd_w2, %rd_w2, %rd_tmp0; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
            self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 0];")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 32];")
            self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_sa", 0, "%rd_sx", 0)
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 1024];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 64];")
            self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_sa", 4096, "%rd_sx", 64)
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 1536];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 96];")
            self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_sa", 8192, "%rd_sx", 128)
            self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_sa", 12288, "%rd_sx", 192)
            self.emit("    mul.f32 %f_d0, %f_d0, %f_sc0; mul.f32 %f_d1, %f_d1, %f_sc0; mul.f32 %f_d2, %f_d2, %f_sc1; mul.f32 %f_d3, %f_d3, %f_sc1;")
            self.emit("    shl.b32 %r_row0, %r_p, 3; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
            l_s0 = self.lbl(f"sk4nas0_{tag}")
            l_s1 = self.lbl(f"sk4nas1_{tag}")
            self.emit("    mul.wide.u32 %rd_w3, %r_s3, 65536; add.u64 %rd_w3, %rd_split_out, %rd_w3;")
            self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_s0}; mul.wide.u32 %rd_tmp1, %r_gid, 4096; add.u64 %rd_tmp1, %rd_w3, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d0, %f_d1}};")
            self.emit(f"{l_s0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_s1}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4096; add.u64 %rd_tmp1, %rd_w3, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d2, %f_d3}};")
            self.emit(f"{l_s1}:\n{l_skip}:")
            self.grid_sync(f"sk_{tag}", prof_slot=prof_slot)
            if out_ptr is not None:
                l_rd = self.lbl(f"sk4nard_{tag}")
                self.emit(f"    setp.ge.u32 %p0, %r_bid, {batch_reg}; @%p0 bra {l_rd};")
                self.emit("    mul.wide.u32 %rd_tmp0, %r_bid, 4096; shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;")
                self.emit("    add.u64 %rd_w0, %rd_split_out, %rd_tmp0; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_w0 + 0];")
                for sk in range(1, 4):
                    self.emit(f"    ld.global.v2.f32 {{%f_w0, %f_w1}}, [%rd_w0 + {sk*65536}]; add.f32 %f_x0, %f_x0, %f_w0; add.f32 %f_x1, %f_x1, %f_w1;")
                if res_ptr is not None:
                    self.emit(f"    add.u64 %rd_w1, {res_ptr}, %rd_tmp0; ld.global.v2.f32 {{%f_w0, %f_w1}}, [%rd_w1]; add.f32 %f_x0, %f_x0, %f_w0; add.f32 %f_x1, %f_x1, %f_w1;")
                self.emit(f"    add.u64 %rd_w2, {out_ptr}, %rd_tmp0; st.global.v2.f32 [%rd_w2], {{%f_x0, %f_x1}};\n{l_rd}:")
                self.grid_sync(f"skr_{tag}", prof_slot=prof_slot)
            return

        n_splits = 7 if total_groups == 28 else 4
        self.emit(f"    // --- mma_w4_splitk{n_splits}_n1024({tag}, total_g={total_groups}, fused_next={out_ptr is None}) ---")
        if total_groups == 28:
            # Split-K=7: sk = bid >> 2 (0..6), local_bid = bid & 3 (0..3), guard bid >= 28 for high-SM prefill!
            l_dn = self.lbl(f"skdn_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_bid, 28; @%p0 bra {l_dn};")
            self.emit("    shr.u32 %r_s3, %r_bid, 2; shl.b32 %r_st, %r_s3, 2;")
            self.emit_load_slice_f32_mma(f"sk_{tag}", batch_reg, src_ptr, src_stride_bytes, "%r_st", n_groups=4)
            self.emit(f"    shl.b32 %r_tmp0, %r_gid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0;")
            self.emit(f"    ld.shared.f32 %f_sc0, [%rd_sx + {self.S_XSCALE}]; ld.shared.f32 %f_sc1, [%rd_sx + {self.S_XSCALE + 32}];")
            self.emit(f"    add.u64 %rd_sx, %rd_sx, {self.S_XSUM}; add.u64 %rd_sa, %rd_smem, %rd_lane16;")
            self.emit("    and.b32 %r_tmp0, %r_bid, 3; shl.b32 %r_tmp0, %r_tmp0, 4; add.u32 %r_p, %r_tmp0, %r_warp;")
            l_lp = self.lbl(f"sklp_{tag}")
            self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, 128; @%p0 bra {l_dn};")
            self.emit(f"    mul.wide.u32 %rd_w0, %r_p, {tile_q4_b}; mul.wide.u32 %rd_tmp0, %r_st, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit(f"    mul.wide.u32 %rd_w2, %r_p, {tile_sm_b}; mul.wide.u32 %rd_tmp0, %r_st, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; add.u64 %rd_w2, %rd_w2, %rd_tmp0; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
            self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 0];")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 32];")
            self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_sa", 0, "%rd_sx", 0)
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 1024];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 64];")
            self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_sa", 4096, "%rd_sx", 64)
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 1536];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 96];")
            self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_sa", 8192, "%rd_sx", 128)
            self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_sa", 12288, "%rd_sx", 192)
            self.emit("    mul.f32 %f_d0, %f_d0, %f_sc0; mul.f32 %f_d1, %f_d1, %f_sc0; mul.f32 %f_d2, %f_d2, %f_sc1; mul.f32 %f_d3, %f_d3, %f_sc1;")
            self.emit("    shl.b32 %r_row0, %r_p, 3; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
            l_s0 = self.lbl(f"sks0_{tag}")
            l_s1 = self.lbl(f"sks1_{tag}")
            if atomic_inplace:
                assert out_ptr is not None
                self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_s0}; mul.wide.u32 %rd_tmp1, %r_gid, 4096; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; red.global.add.f32 [%rd_tmp1 + 0], %f_d0; red.global.add.f32 [%rd_tmp1 + 4], %f_d1;")
                self.emit(f"{l_s0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_s1}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4096; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; red.global.add.f32 [%rd_tmp1 + 0], %f_d2; red.global.add.f32 [%rd_tmp1 + 4], %f_d3;")
                self.emit(f"{l_s1}: add.u32 %r_p, %r_p, 64; bra {l_lp};\n{l_dn}:")
                self.grid_sync(f"sk_{tag}", prof_slot=prof_slot)
                return
            self.emit("    mul.wide.u32 %rd_w0, %r_s3, 65536; add.u64 %rd_w0, %rd_split_out, %rd_w0;")
            self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_s0}; mul.wide.u32 %rd_tmp1, %r_gid, 4096; add.u64 %rd_tmp1, %rd_w0, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d0, %f_d1}};")
            self.emit(f"{l_s0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_s1}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4096; add.u64 %rd_tmp1, %rd_w0, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d2, %f_d3}};")
            self.emit(f"{l_s1}: add.u32 %r_p, %r_p, 64; bra {l_lp};\n{l_dn}:")
        else:
            # ZERO-IMBALANCE Split-K=4 (7 CTAs/slice, 4 exact groups/slice) + 4-warp coop tail for tiles 112..127!
            assert total_groups == 16
            self.emit("    setp.ge.u32 %p0, %r_bid, 7; selp.u32 %r_s3, 1, 0, %p0; setp.ge.u32 %p0, %r_bid, 14; selp.u32 %r_s3, 2, %r_s3, %p0; setp.ge.u32 %p0, %r_bid, 21; selp.u32 %r_s3, 3, %r_s3, %p0;")
            self.emit("    mul.lo.u32 %r_tmp0, %r_s3, 7; sub.u32 %r_ppc, %r_bid, %r_tmp0; shl.b32 %r_st, %r_s3, 2;")
            self.emit_load_slice_f32_mma(f"sk_{tag}", batch_reg, src_ptr, src_stride_bytes, "%r_st", n_groups=4)
            self.emit(f"    shl.b32 %r_tmp0, %r_gid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0;")
            self.emit(f"    ld.shared.f32 %f_sc0, [%rd_sx + {self.S_XSCALE}]; ld.shared.f32 %f_sc1, [%rd_sx + {self.S_XSCALE + 32}];")
            self.emit(f"    add.u64 %rd_sx, %rd_sx, {self.S_XSUM}; add.u64 %rd_sa, %rd_smem, %rd_lane16;")
            # Phase 1: 112 tiles = EXACT 1.000 wave across 112 warps (0 loop branches!)
            self.emit("    shl.b32 %r_tmp0, %r_ppc, 4; add.u32 %r_p, %r_tmp0, %r_warp;")
            self.emit(f"    mul.wide.u32 %rd_w0, %r_p, {tile_q4_b}; mul.wide.u32 %rd_tmp0, %r_st, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit(f"    mul.wide.u32 %rd_w2, %r_p, {tile_sm_b}; mul.wide.u32 %rd_tmp0, %r_st, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; add.u64 %rd_w2, %rd_w2, %rd_tmp0; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
            self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 0];")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 32];")
            self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_sa", 0, "%rd_sx", 0)
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 1024];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2 + 64];")
            self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_sa", 4096, "%rd_sx", 64)
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 1536];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm2, %r_sm3}, [%rd_w2 + 96];")
            self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_sa", 8192, "%rd_sx", 128)
            self._emit_mma_1x8_g128_compute(["%r_b0", "%r_b1", "%r_b2", "%r_b3"], "%r_sm2", "%r_sm3", "%rd_sa", 12288, "%rd_sx", 192)
            self.emit("    mul.f32 %f_d0, %f_d0, %f_sc0; mul.f32 %f_d1, %f_d1, %f_sc0; mul.f32 %f_d2, %f_d2, %f_sc1; mul.f32 %f_d3, %f_d3, %f_sc1;")
            self.emit("    shl.b32 %r_row0, %r_p, 3; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
            l_s0 = self.lbl(f"sk4s0_{tag}")
            l_s1 = self.lbl(f"sk4s1_{tag}")
            if atomic_inplace:
                assert out_ptr is not None
                self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_s0}; mul.wide.u32 %rd_tmp1, %r_gid, 4096; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; red.global.add.f32 [%rd_tmp1 + 0], %f_d0; red.global.add.f32 [%rd_tmp1 + 4], %f_d1;")
                self.emit(f"{l_s0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_s1}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4096; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; red.global.add.f32 [%rd_tmp1 + 0], %f_d2; red.global.add.f32 [%rd_tmp1 + 4], %f_d3;")
                self.emit(f"{l_s1}:")
            else:
                self.emit("    mul.wide.u32 %rd_w3, %r_s3, 65536; add.u64 %rd_w3, %rd_split_out, %rd_w3;")
                self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_s0}; mul.wide.u32 %rd_tmp1, %r_gid, 4096; add.u64 %rd_tmp1, %rd_w3, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d0, %f_d1}};")
                self.emit(f"{l_s0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_s1}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4096; add.u64 %rd_tmp1, %rd_w3, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d2, %f_d3}};")
                self.emit(f"{l_s1}:")

            # Phase 2: 16 tail tiles (112..127) -> local_bid 0..3 x 4 teams of 4 warps = 1 SINGLE GROUP PER WARP!
            S_TAIL = 34048
            l_tc = self.lbl(f"sk4tc_{tag}")
            l_td = self.lbl(f"sk4td_{tag}")
            l_ts0 = self.lbl(f"sk4ts0_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_ppc, 4; @%p0 bra {l_td};")
            self.emit("    shr.u32 %r_k, %r_warp, 2; and.b32 %r_ch, %r_warp, 3;")
            self.emit("    shl.b32 %r_tmp0, %r_ppc, 2; add.u32 %r_p, %r_tmp0, %r_k; add.u32 %r_p, %r_p, 112;")
            self.emit("    add.u32 %r_tmp1, %r_st, %r_ch;")
            self.emit(f"    mul.wide.u32 %rd_w0, %r_p, {tile_q4_b}; mul.wide.u32 %rd_tmp0, %r_tmp1, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit(f"    mul.wide.u32 %rd_w2, %r_p, {tile_sm_b}; mul.wide.u32 %rd_tmp0, %r_tmp1, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; add.u64 %rd_w2, %rd_w2, %rd_tmp0; shl.b32 %r_tmp0, %r_tid4, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
            self.emit("    shl.b32 %r_tmp0, %r_ch, 12; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w1, %rd_sa, %rd_tmp0;")
            self.emit("    shl.b32 %r_tmp0, %r_ch, 6;  cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp2, %rd_sx, %rd_tmp0;")
            self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0];")
            self.emit("    ld.global.L1::no_allocate.v2.u32 {%r_sm0, %r_sm1}, [%rd_w2];")
            self._emit_mma_1x8_g128_compute(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sm0", "%r_sm1", "%rd_w1", 0, "%rd_tmp2", 0)
            self.emit(f"    shl.b32 %r_tmp0, %r_warp, 9; add.u32 %r_tmp0, %r_tmp0, {S_TAIL}; cvt.u64.u32 %rd_tmp2, %r_tmp0; add.u64 %rd_tmp2, %rd_smem, %rd_tmp2; add.u64 %rd_tmp2, %rd_tmp2, %rd_lane16;")
            self.emit("    st.shared.v4.f32 [%rd_tmp2], {%f_d0, %f_d1, %f_d2, %f_d3};")
            self.emit(f"{l_tc}: bar.sync 0;")
            self.emit(f"    setp.ne.u32 %p0, %r_ch, 0; @%p0 bra {l_td};")
            self.emit(f"    shl.b32 %r_tmp0, %r_k, 11; add.u32 %r_tmp0, %r_tmp0, {S_TAIL}; cvt.u64.u32 %rd_tmp3, %r_tmp0; add.u64 %rd_tmp3, %rd_smem, %rd_tmp3; add.u64 %rd_tmp3, %rd_tmp3, %rd_lane16;")
            for sub_i in (1, 2, 3):
                self.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp3 + {sub_i * 512}];")
                self.emit("    add.f32 %f_d0, %f_d0, %f_x0; add.f32 %f_d1, %f_d1, %f_x1; add.f32 %f_d2, %f_d2, %f_x2; add.f32 %f_d3, %f_d3, %f_x3;")
            self.emit("    mul.f32 %f_d0, %f_d0, %f_sc0; mul.f32 %f_d1, %f_d1, %f_sc0; mul.f32 %f_d2, %f_d2, %f_sc1; mul.f32 %f_d3, %f_d3, %f_sc1;")
            self.emit("    shl.b32 %r_row0, %r_p, 3; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
            if atomic_inplace:
                self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_ts0}; mul.wide.u32 %rd_tmp1, %r_gid, 4096; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; red.global.add.f32 [%rd_tmp1 + 0], %f_d0; red.global.add.f32 [%rd_tmp1 + 4], %f_d1;")
                self.emit(f"{l_ts0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_td}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4096; add.u64 %rd_tmp1, {out_ptr}, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; red.global.add.f32 [%rd_tmp1 + 0], %f_d2; red.global.add.f32 [%rd_tmp1 + 4], %f_d3;")
                self.emit(f"{l_td}:")
                self.grid_sync(f"sk_{tag}", prof_slot=prof_slot)
                return
            self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_ts0}; mul.wide.u32 %rd_tmp1, %r_gid, 4096; add.u64 %rd_tmp1, %rd_w3, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d0, %f_d1}};")
            self.emit(f"{l_ts0}: add.u32 %r_tmp1, %r_gid, 8; setp.ge.u32 %p0, %r_tmp1, {batch_reg}; @%p0 bra {l_td}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4096; add.u64 %rd_tmp1, %rd_w3, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_d2, %f_d3}};")
            self.emit(f"{l_td}:")

        self.grid_sync(f"sk_{tag}", prof_slot=prof_slot)

        if out_ptr is not None:
            l_rd = self.lbl(f"skrd_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_bid, {batch_reg}; @%p0 bra {l_rd};")
            self.emit("    mul.wide.u32 %rd_tmp0, %r_bid, 4096; shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;")
            self.emit("    add.u64 %rd_w0, %rd_split_out, %rd_tmp0;")
            self.emit("    ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_w0 + 0];")
            for sk in range(1, n_splits):
                self.emit(f"    ld.global.v2.f32 {{%f_w0, %f_w1}}, [%rd_w0 + {sk*65536}]; add.f32 %f_x0, %f_x0, %f_w0; add.f32 %f_x1, %f_x1, %f_w1;")
            if res_ptr is not None:
                self.emit(f"    add.u64 %rd_w1, {res_ptr}, %rd_tmp0; ld.global.v2.f32 {{%f_w0, %f_w1}}, [%rd_w1]; add.f32 %f_x0, %f_x0, %f_w0; add.f32 %f_x1, %f_x1, %f_w1;")
            self.emit(f"    add.u64 %rd_w2, {out_ptr}, %rd_tmp0; st.global.v2.f32 [%rd_w2], {{%f_x0, %f_x1}};")
            self.emit(f"{l_rd}:")
            self.grid_sync(f"skr_{tag}", prof_slot=prof_slot)

    def emit_mma_lm_head_argmax(self, tag: str, batch_reg: str, vocab_n: int, out_pred_ptr: str, topk: int = 1, prof_slot: int | None = None, skip_final_sync: bool = False):
        """16-token SM86 Tensor Core mma.sync.m16n8k16 W4A16 LM_Head with FUSED IN-REGISTER ARGMAX (or ZERO-EX2 TOP-3 for beam tree)!
        ZERO 16 MB logit write! Runs ALL 16 tree tokens across 248,320 vocab in ~425 us (26.5 us/tok)!"""
        n_tiles = vocab_n // 16
        self.emit(f"    // --- mma_lm_head_argmax({tag}, V={vocab_n}, topk={topk}) ---")
        self.emit(f"    shl.b32 %r_tmp0, %r_gid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_tmp0; add.u64 %rd_sx, %rd_sx, {self.S_XSUM};")
        self.emit("    add.u64 %rd_sa, %rd_smem, %rd_lane16;")
        if topk == 1:
            self.emit("    mov.f32 %f_bv0, 0fF193E594; mov.u32 %r_bi0, 0; mov.f32 %f_bv1, 0fF193E594; mov.u32 %r_bi1, 0;")
        else:
            self.emit("    mov.f32 %f_bv0, 0fF193E594; mov.u32 %r_bi0, 0; mov.f32 %f_bv1, 0fF193E594; mov.u32 %r_bi1, 0; mov.f32 %f_bv2, 0fF193E594; mov.u32 %r_bi2, 0;")

        self.emit(f"    add.u32 %r_tmp0, %r_nctas_m1, {n_tiles}; div.u32 %r_ppc, %r_tmp0, %r_nctas; mul.lo.u32 %r_pstart, %r_bid, %r_ppc; add.u32 %r_pend, %r_pstart, %r_ppc; min.u32 %r_pend, %r_pend, {n_tiles}; add.u32 %r_p, %r_pstart, %r_warp;")
        l_lp = self.lbl(f"lm_lp_{tag}")
        l_dn = self.lbl(f"lm_dn_{tag}")
        l_gl = self.lbl(f"lm_gl_{tag}")
        l_gd = self.lbl(f"lm_gd_{tag}")
        self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, %r_pend; @%p0 bra {l_dn};")
        self.emit("    shl.b32 %r_tmp0, %r_p, 1;")
        self.emit("    mul.wide.u32 %rd_w0, %r_tmp0, 4096; add.u64 %rd_w0, %rd_lm_q4, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
        self.emit("    mul.wide.u32 %rd_w2, %r_tmp0, 256;  add.u64 %rd_w2, %rd_lm_sm, %rd_w2; shl.b32 %r_tmp1, %r_tid4, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
        self.emit("    mov.f32 %f_d0, 0f00000000; mov.f32 %f_d1, 0f00000000; mov.f32 %f_d2, 0f00000000; mov.f32 %f_d3, 0f00000000;")
        self.emit("    mov.f32 %f_d4, 0f00000000; mov.f32 %f_d5, 0f00000000; mov.f32 %f_d6, 0f00000000; mov.f32 %f_d7, 0f00000000;")
        self.emit("    mov.u32 %r_j, 0; mov.u64 %rd_tmp2, %rd_sa; mov.u64 %rd_tmp3, %rd_sx;")
        self.emit(f"{l_gl}: setp.ge.u32 %p0, %r_j, 8; @%p0 bra {l_gd};")
        self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
        self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 4096];")
        self._emit_mma_16x16_g128_body(["%r_a0", "%r_a1", "%r_a2", "%r_a3"], ["%r_b0", "%r_b1", "%r_b2", "%r_b3"], 256, "%rd_w2", "%rd_tmp2", "%rd_tmp3")
        self.emit(f"    add.u32 %r_j, %r_j, 1; add.u64 %rd_w0, %rd_w0, 512; add.u64 %rd_w2, %rd_w2, 32; add.u64 %rd_tmp2, %rd_tmp2, 4096; add.u64 %rd_tmp3, %rd_tmp3, 64; bra {l_gl};")
        self.emit(f"{l_gd}:")
        self.emit("    shl.b32 %r_row0, %r_p, 4; shl.b32 %r_tmp0, %r_tid4, 1; add.u32 %r_row0, %r_row0, %r_tmp0;")
        if topk == 1:
            for val_lo, val_hi, roff in [("%f_d0", "%f_d2", 0), ("%f_d1", "%f_d3", 1), ("%f_d4", "%f_d6", 8), ("%f_d5", "%f_d7", 9)]:
                self.emit(f"    add.u32 %r_tmp1, %r_row0, {roff};")
                self.emit(f"    setp.gt.f32 %p0, {val_lo}, %f_bv0; @%p0 mov.f32 %f_bv0, {val_lo}; @%p0 mov.u32 %r_bi0, %r_tmp1;")
                self.emit(f"    setp.gt.f32 %p0, {val_hi}, %f_bv1; @%p0 mov.f32 %f_bv1, {val_hi}; @%p0 mov.u32 %r_bi1, %r_tmp1;")
        else:
            # ZERO-EX2 pure top-3 raw logit tracking (xscale == 1.0 -> 0 SFU ops in inner loop!!)!
            for val_lo, roff in [("%f_d0", 0), ("%f_d1", 1), ("%f_d4", 8), ("%f_d5", 9)]:
                l_c1 = self.lbl(f"t3a_{tag}_{roff}")
                l_c2 = self.lbl(f"t3b_{tag}_{roff}")
                l_ce = self.lbl(f"t3e_{tag}_{roff}")
                self.emit(f"    setp.le.f32 %p0, {val_lo}, %f_bv2; @%p0 bra {l_ce};")
                self.emit(f"    add.u32 %r_tmp1, %r_row0, {roff};")
                self.emit(f"    setp.le.f32 %p0, {val_lo}, %f_bv1; @%p0 bra {l_c2};")
                self.emit(f"    setp.le.f32 %p0, {val_lo}, %f_bv0; @%p0 bra {l_c1};")
                self.emit(f"    mov.f32 %f_bv2, %f_bv1; mov.u32 %r_bi2, %r_bi1; mov.f32 %f_bv1, %f_bv0; mov.u32 %r_bi1, %r_bi0; mov.f32 %f_bv0, {val_lo}; mov.u32 %r_bi0, %r_tmp1; bra {l_ce};")
                self.emit(f"{l_c1}: mov.f32 %f_bv2, %f_bv1; mov.u32 %r_bi2, %r_bi1; mov.f32 %f_bv1, {val_lo}; mov.u32 %r_bi1, %r_tmp1; bra {l_ce};")
                self.emit(f"{l_c2}: mov.f32 %f_bv2, {val_lo}; mov.u32 %r_bi2, %r_tmp1;")
                self.emit(f"{l_ce}:")
        self.emit(f"    add.u32 %r_p, %r_p, 16; bra {l_lp};\n{l_dn}:")

        if topk == 1:
            for off in (2, 1):
                self.emit(f"    mov.b32 %r_sh0, %f_bv0; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_cand_val, %r_sh1; shfl.sync.bfly.b32 %r_cand_idx, %r_bi0, {off}, 31, 0xffffffff;")
                self.emit("    setp.gt.f32 %p0, %f_cand_val, %f_bv0; @%p0 mov.f32 %f_bv0, %f_cand_val; @%p0 mov.u32 %r_bi0, %r_cand_idx;")
                self.emit(f"    mov.b32 %r_sh0, %f_bv1; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_cand_val, %r_sh1; shfl.sync.bfly.b32 %r_cand_idx, %r_bi1, {off}, 31, 0xffffffff;")
                self.emit("    setp.gt.f32 %p0, %f_cand_val, %f_bv1; @%p0 mov.f32 %f_bv1, %f_cand_val; @%p0 mov.u32 %r_bi1, %r_cand_idx;")
            self.emit("    bar.sync 0;")
            l_w0 = self.lbl(f"lmw0_{tag}")
            self.emit(f"    setp.ne.u32 %p0, %r_tid4, 0; @%p0 bra {l_w0};")
            self.emit("    shl.b32 %r_tmp0, %r_gid, 6; shl.b32 %r_tmp1, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, %r_tmp1; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
            self.emit("    st.shared.f32 [%rd_tmp0 + 0], %f_bv0; st.shared.u32 [%rd_tmp0 + 1024], %r_bi0;")
            self.emit("    st.shared.f32 [%rd_tmp0 + 512], %f_bv1; st.shared.u32 [%rd_tmp0 + 1536], %r_bi1;")
            self.emit(f"{l_w0}: bar.sync 0;")
            l_ct = self.lbl(f"lmct_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_warp, {batch_reg}; @%p0 bra {l_ct};")
            self.emit("    setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_bv0, 0fF193E594; mov.u32 %r_bi0, 0;")
            self.emit("    shl.b32 %r_tmp0, %r_warp, 6; shl.b32 %r_tmp1, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, %r_tmp1; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
            self.emit("    @%p0 ld.shared.f32 %f_bv0, [%rd_tmp0 + 0]; @%p0 ld.shared.u32 %r_bi0, [%rd_tmp0 + 1024];")
            for off in (8, 4, 2, 1):
                self.emit(f"    mov.b32 %r_sh0, %f_bv0; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_cand_val, %r_sh1; shfl.sync.bfly.b32 %r_cand_idx, %r_bi0, {off}, 31, 0xffffffff;")
                self.emit("    setp.gt.f32 %p0, %f_cand_val, %f_bv0; @%p0 mov.f32 %f_bv0, %f_cand_val; @%p0 mov.u32 %r_bi0, %r_cand_idx;")
            self.emit("    @!%p_lane0 bra " + l_ct + ";")
            self.emit("    shl.b32 %r_tmp0, %r_warp, 10; shl.b32 %r_tmp1, %r_bid, 2; add.u32 %r_tmp0, %r_tmp0, %r_tmp1; cvt.u64.u32 %rd_tmp0, %r_tmp0;")
            self.emit("    add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0; st.global.f32 [%rd_tmp1], %f_bv0; add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0; st.global.u32 [%rd_tmp1], %r_bi0;")
            self.emit(f"{l_ct}:")
            self.grid_sync(f"lm1_{tag}", prof_slot=prof_slot)

            l_fn = self.lbl(f"lmfn_{tag}")
            l_flp = self.lbl(f"lmflp_{tag}")
            l_fdn = self.lbl(f"lmfdn_{tag}")
            self.emit(f"    @!%p_b0 bra {l_fn}; setp.ge.u32 %p0, %r_warp, {batch_reg}; @%p0 bra {l_fn};")
            self.emit("    mov.f32 %f_bv0, 0fF193E594; mov.u32 %r_bi0, 0; mov.u32 %r_j, %r_lane;")
            self.emit(f"{l_flp}: setp.ge.u32 %p0, %r_j, %r_nctas; @%p0 bra {l_fdn};")
            self.emit("    shl.b32 %r_tmp0, %r_warp, 10; shl.b32 %r_tmp1, %r_j, 2; add.u32 %r_tmp0, %r_tmp0, %r_tmp1; cvt.u64.u32 %rd_tmp0, %r_tmp0;")
            self.emit("    add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0; ld.global.f32 %f_cand_val, [%rd_tmp1]; add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0; ld.global.u32 %r_cand_idx, [%rd_tmp1];")
            self.emit("    setp.gt.f32 %p0, %f_cand_val, %f_bv0; @%p0 mov.f32 %f_bv0, %f_cand_val; @%p0 mov.u32 %r_bi0, %r_cand_idx;")
            self.emit(f"    add.u32 %r_j, %r_j, 32; bra {l_flp};\n{l_fdn}:")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    mov.b32 %r_sh0, %f_bv0; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_cand_val, %r_sh1; shfl.sync.bfly.b32 %r_cand_idx, %r_bi0, {off}, 31, 0xffffffff;")
                self.emit("    setp.gt.f32 %p0, %f_cand_val, %f_bv0; @%p0 mov.f32 %f_bv0, %f_cand_val; @%p0 mov.u32 %r_bi0, %r_cand_idx;")
            self.emit(f"    @!%p_lane0 bra {l_fn}; mul.wide.u32 %rd_tmp0, %r_warp, 4; add.u64 %rd_tmp0, {out_pred_ptr}, %rd_tmp0; st.global.release.gpu.u32 [%rd_tmp0], %r_bi0;")
            self.emit(f"{l_fn}:")
            if not skip_final_sync:
                self.grid_sync(f"lm2_{tag}", prof_slot=prof_slot)
        else:
            # ZERO-EX2 TOP-3 reduction across 64 partial lists -> CTA top-3 -> grid top-3 (supports up to 256 CTAs!) + top-3 logsoftmax!
            self.emit("    bar.sync 0;")
            l_st = self.lbl(f"t3st_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_gid, {batch_reg}; @%p0 bra {l_st};")
            self.emit("    shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, %r_tid4; shl.b32 %r_tmp1, %r_gid, 11;")
            self.emit("    shl.b32 %r_tmp0, %r_tmp0, 4; add.u32 %r_tmp0, %r_tmp0, %r_tmp1; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
            self.emit("    st.shared.v4.f32 [%rd_tmp0 + 0], {%f_bv0, %f_bv1, %f_bv2, %f_bv0};")
            self.emit("    st.shared.v4.u32 [%rd_tmp0 + 1024], {%r_bi0, %r_bi1, %r_bi2, %r_bi0};")
            self.emit(f"{l_st}: bar.sync 0;")
            l_rd = self.lbl(f"t3rd_{tag}")
            l_sl = self.lbl(f"t3sl_{tag}")
            l_sd = self.lbl(f"t3sd_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_tid, {batch_reg}; @%p0 bra {l_rd};")
            self.emit("    shl.b32 %r_tmp1, %r_tid, 11; cvt.u64.u32 %rd_w0, %r_tmp1; add.u64 %rd_w0, %rd_smem, %rd_w0;")
            self.emit("    mov.f32 %f_bv0, 0fF193E594; mov.u32 %r_bi0, 0; mov.f32 %f_bv1, 0fF193E594; mov.u32 %r_bi1, 0; mov.f32 %f_bv2, 0fF193E594; mov.u32 %r_bi2, 0; mov.u32 %r_j, 0;")
            self.emit(f"{l_sl}: setp.ge.u32 %p0, %r_j, 64; @%p0 bra {l_sd};")
            self.emit("    ld.shared.v4.f32 {%f_d0, %f_d1, %f_d2, %f_d3}, [%rd_w0 + 0];")
            self.emit("    ld.shared.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 1024];")
            for vi, ii in [("%f_d0", "%r_a0"), ("%f_d1", "%r_a1"), ("%f_d2", "%r_a2")]:
                l_a = self.lbl(f"m3a_{tag}")
                l_b = self.lbl(f"m3b_{tag}")
                l_e = self.lbl(f"m3e_{tag}")
                self.emit(f"    setp.le.f32 %p0, {vi}, %f_bv2; @%p0 bra {l_e}; setp.le.f32 %p0, {vi}, %f_bv1; @%p0 bra {l_b}; setp.le.f32 %p0, {vi}, %f_bv0; @%p0 bra {l_a};")
                self.emit(f"    mov.f32 %f_bv2, %f_bv1; mov.u32 %r_bi2, %r_bi1; mov.f32 %f_bv1, %f_bv0; mov.u32 %r_bi1, %r_bi0; mov.f32 %f_bv0, {vi}; mov.u32 %r_bi0, {ii}; bra {l_e};")
                self.emit(f"{l_a}: mov.f32 %f_bv2, %f_bv1; mov.u32 %r_bi2, %r_bi1; mov.f32 %f_bv1, {vi}; mov.u32 %r_bi1, {ii}; bra {l_e};")
                self.emit(f"{l_b}: mov.f32 %f_bv2, {vi}; mov.u32 %r_bi2, {ii};")
                self.emit(f"{l_e}:")
            self.emit(f"    add.u32 %r_j, %r_j, 1; add.u64 %rd_w0, %rd_w0, 16; bra {l_sl};\n{l_sd}:")
            self.emit("    shl.b32 %r_tmp0, %r_tid, 13; shl.b32 %r_tmp1, %r_bid, 5; add.u32 %r_tmp0, %r_tmp0, %r_tmp1; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_lm_vals, %rd_tmp0;")
            self.emit("    st.global.v4.f32 [%rd_tmp0 + 16384], {%f_bv0, %f_bv1, %f_bv2, %f_bv0}; st.global.v4.u32 [%rd_tmp0 + 16400], {%r_bi0, %r_bi1, %r_bi2, %r_bi0};")
            self.emit(f"{l_rd}:")
            self.grid_sync(f"t3g1_{tag}", prof_slot=prof_slot)

            l_fn = self.lbl(f"t3fn_{tag}")
            l_gl2 = self.lbl(f"t3g2_{tag}")
            l_gd2 = self.lbl(f"t3gd2_{tag}")
            self.emit(f"    @!%p_b0 bra {l_fn}; setp.ge.u32 %p0, %r_tid, {batch_reg}; @%p0 bra {l_fn};")
            self.emit("    shl.b32 %r_tmp0, %r_tid, 13; cvt.u64.u32 %rd_w0, %r_tmp0; add.u64 %rd_w0, %rd_lm_vals, %rd_w0; add.u64 %rd_w0, %rd_w0, 16384;")
            self.emit("    mov.f32 %f_bv0, 0fF193E594; mov.u32 %r_bi0, 0; mov.f32 %f_bv1, 0fF193E594; mov.u32 %r_bi1, 0; mov.f32 %f_bv2, 0fF193E594; mov.u32 %r_bi2, 0; mov.u32 %r_j, 0;")
            self.emit(f"{l_gl2}: setp.ge.u32 %p0, %r_j, %r_nctas; @%p0 bra {l_gd2};")
            self.emit("    ld.global.v4.f32 {%f_d0, %f_d1, %f_d2, %f_d3}, [%rd_w0 + 0]; ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 16];")
            for vi, ii in [("%f_d0", "%r_a0"), ("%f_d1", "%r_a1"), ("%f_d2", "%r_a2")]:
                l_a = self.lbl(f"g3a_{tag}")
                l_b = self.lbl(f"g3b_{tag}")
                l_e = self.lbl(f"g3e_{tag}")
                self.emit(f"    setp.le.f32 %p0, {vi}, %f_bv2; @%p0 bra {l_e}; setp.le.f32 %p0, {vi}, %f_bv1; @%p0 bra {l_b}; setp.le.f32 %p0, {vi}, %f_bv0; @%p0 bra {l_a};")
                self.emit(f"    mov.f32 %f_bv2, %f_bv1; mov.u32 %r_bi2, %r_bi1; mov.f32 %f_bv1, %f_bv0; mov.u32 %r_bi1, %r_bi0; mov.f32 %f_bv0, {vi}; mov.u32 %r_bi0, {ii}; bra {l_e};")
                self.emit(f"{l_a}: mov.f32 %f_bv2, %f_bv1; mov.u32 %r_bi2, %r_bi1; mov.f32 %f_bv1, {vi}; mov.u32 %r_bi1, {ii}; bra {l_e};")
                self.emit(f"{l_b}: mov.f32 %f_bv2, {vi}; mov.u32 %r_bi2, {ii};")
                self.emit(f"{l_e}:")
            self.emit(f"    add.u32 %r_j, %r_j, 1; add.u64 %rd_w0, %rd_w0, 32; bra {l_gl2};\n{l_gd2}:")
            # Top-3 exact log-softmax: lse3 = bv0 + ln(1 + exp(bv1 - bv0) + exp(bv2 - bv0)) -> ONLY 2 ex2 ops total!!
            self.emit("    sub.f32 %f_t1, %f_bv1, %f_bv0; sub.f32 %f_t2, %f_bv2, %f_bv0;")
            self.fast_exp("%f_ediff", "%f_t1")
            self.fast_exp("%f_wt", "%f_t2")
            self.emit("    add.f32 %f_sume, %f_ediff, %f_wt; add.f32 %f_sume, %f_sume, 0f3F800000;")
            self.emit("    lg2.approx.ftz.f32 %f_t0, %f_sume; fma.rn.f32 %f_t0, %f_t0, 0f3F317218, %f_bv0;")
            self.emit("    sub.f32 %f_bv0, %f_bv0, %f_t0; sub.f32 %f_bv1, %f_bv1, %f_t0; sub.f32 %f_bv2, %f_bv2, %f_t0;")
            self.emit(f"    shl.b32 %r_tmp0, %r_tid, 5; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, {out_pred_ptr}, %rd_tmp0;")
            self.emit("    st.global.v4.f32 [%rd_tmp0 + 0], {%f_bv0, %f_bv1, %f_bv2, %f_t0}; st.global.v4.u32 [%rd_tmp0 + 16], {%r_bi0, %r_bi1, %r_bi2, %r_tid};")
            self.emit(f"{l_fn}:")
            if not skip_final_sync:
                self.grid_sync(f"t3g2_{tag}", prof_slot=prof_slot)
            else:
                self.emit("    bar.sync 0;")

    def emit_tree_full_attn(
        self,
        tag: str,
        batch_reg: str,
        layer_slot_reg: str,
        pos_base_reg: str,
        is_mtp: bool,
        qkv_ptr: str,
        qn_ptr: str,
        kn_ptr: str,
        attn_out_ptr: str,
        tree_kv_layer_idx_reg: str,
        node_idx_base_reg: str,
        kv_only: bool = False,
        prof_slot: int | None = None,
    ):
        """Exact Tree-Masked Full Attention (8 Q heads, 2 KV heads, GQA 4:1) for B <= 16 tree nodes!
        - Writes each node's RoPE'd K, V into g_tree_kv[tree_kv_layer_idx][K/V][kv_h][node_idx] (zero pollution of main KV cache!)
        - Each node i attends to prefix [0 .. pos_base - 1] in main k_cache/v_cache PLUS every tree ancestor j where (anc_mask[node_idx] >> j) & 1 == 1!
        - When kv_only=True (for prefill / MTP KV fill): writes directly to main k_cache/v_cache at pos_base + i!"""
        k_base = "%rd_mtp_kcache" if is_mtp else "%rd_kcache_base"
        v_base = "%rd_mtp_vcache" if is_mtp else "%rd_vcache_base"
        fa_max_off = 16384
        fa_sum_off = 16448

        # P2: Q norm + RoPE (CTAs 0..7) and K norm + RoPE + V write (CTAs 8..9), warp t = 0..batch_reg-1!
        l_p2d = self.lbl(f"tfap2d_{tag}")
        l_p2kv = self.lbl(f"tfap2kv_{tag}")
        if kv_only:
            self.emit(f"    setp.lt.u32 %p0, %r_bid, 8; @%p0 bra {l_p2d}; setp.ge.u32 %p0, %r_bid, 10; @%p0 bra {l_p2d}; setp.ge.u32 %p0, %r_warp, {batch_reg}; @%p0 bra {l_p2d};")
        else:
            self.emit(f"    setp.ge.u32 %p0, %r_bid, 10; @%p0 bra {l_p2d}; setp.ge.u32 %p0, %r_warp, {batch_reg}; @%p0 bra {l_p2d};")

        # Node global index in tree = node_idx_base_reg + warp; token depth = depth[nid] (for kv_only, pos = pos_base + warp!)
        if kv_only:
            self.emit(f"    add.u32 %r_tpos, {pos_base_reg}, %r_warp;")
        else:
            self.emit(f"    add.u32 %r_tmp3, {node_idx_base_reg}, %r_warp; mul.wide.u32 %rd_tmp0, %r_tmp3, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_tmp0, [%rd_tmp0 + 384];")
            self.emit(f"    add.u32 %r_tpos, {pos_base_reg}, %r_tmp0;")
        self.emit("""    cvt.rn.f32.u32 %f_t0, %r_tpos; mul.wide.u32 %rd_tmp0, %r_lane, 4; add.u64 %rd_tmp1, %rd_rope, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1];
    mul.f32 %f_ang, %f_t0, %f_t1; mul.f32 %f_t2, %f_ang, 0f3E22F983; cvt.rni.f32.f32 %f_t2, %f_t2; neg.f32 %f_t2, %f_t2;
    fma.rn.f32 %f_ang, %f_t2, 0f40C90FDB, %f_ang; cos.approx.f32 %f_cv, %f_ang; sin.approx.f32 %f_sv, %f_ang;
    mul.wide.u32 %rd_p2, %r_warp, 32896; add.u64 %rd_p2, """ + qkv_ptr + """, %rd_p2;""")

        if not kv_only:
            self.emit(f"""    setp.ge.u32 %p1, %r_bid, 8; @%p1 bra {l_p2kv};
    mul.wide.u32 %rd_tmp0, %r_bid, 2048; add.u64 %rd_w0, %rd_p2, %rd_tmp0; mul.wide.u32 %rd_tmp1, %r_lane, 4; add.u64 %rd_w1, %rd_w0, %rd_tmp1; mov.f32 %f_acc0, 0f00000000;
    ld.global.f32 %f_q0, [%rd_w1 + 0]; fma.rn.f32 %f_acc0, %f_q0, %f_q0, %f_acc0; ld.global.f32 %f_q1, [%rd_w1 + 128]; fma.rn.f32 %f_acc0, %f_q1, %f_q1, %f_acc0;
    ld.global.f32 %f_q2, [%rd_w1 + 256]; fma.rn.f32 %f_acc0, %f_q2, %f_q2, %f_acc0; ld.global.f32 %f_q3, [%rd_w1 + 384]; fma.rn.f32 %f_acc0, %f_q3, %f_q3, %f_acc0;
    ld.global.f32 %f_q4, [%rd_w1 + 512]; fma.rn.f32 %f_acc0, %f_q4, %f_q4, %f_acc0; ld.global.f32 %f_q5, [%rd_w1 + 640]; fma.rn.f32 %f_acc0, %f_q5, %f_q5, %f_acc0;
    ld.global.f32 %f_q6, [%rd_w1 + 768]; fma.rn.f32 %f_acc0, %f_q6, %f_q6, %f_acc0; ld.global.f32 %f_q7, [%rd_w1 + 896]; fma.rn.f32 %f_acc0, %f_q7, %f_q7, %f_acc0;
""")
            self.warp_reduce_sum("%f_acc0")
            self.emit(f"""    fma.rn.f32 %f_acc0, %f_acc0, 0f3B800000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0; add.u64 %rd_w2, {qn_ptr}, %rd_tmp1;
    ld.global.f32 %f_w0, [%rd_w2 + 0]; mul.f32 %f_q0, %f_q0, %f_rstd; mul.f32 %f_q0, %f_q0, %f_w0;
    ld.global.f32 %f_w1, [%rd_w2 + 128]; mul.f32 %f_q1, %f_q1, %f_rstd; mul.f32 %f_q1, %f_q1, %f_w1;
    mul.f32 %f_t0, %f_q0, %f_cv; neg.f32 %f_t2, %f_sv; fma.rn.f32 %f_t0, %f_q1, %f_t2, %f_t0; mul.f32 %f_t1, %f_q0, %f_sv; fma.rn.f32 %f_t1, %f_q1, %f_cv, %f_t1;
    st.global.f32 [%rd_w1 + 0], %f_t0; st.global.f32 [%rd_w1 + 128], %f_t1;
""")
            for ki in range(2, 8):
                self.emit(f"    ld.global.f32 %f_w0, [%rd_w2 + {ki*128}]; mul.f32 %f_q{ki}, %f_q{ki}, %f_rstd; mul.f32 %f_q{ki}, %f_q{ki}, %f_w0; st.global.f32 [%rd_w1 + {ki*128}], %f_q{ki};")
            self.emit(f"    bra {l_p2d};\n{l_p2kv}:")

        self.emit(f"""    sub.u32 %r_tmp0, %r_bid, 8; mul.wide.u32 %rd_tmp0, %r_tmp0, 1024;
    add.u64 %rd_w0, %rd_p2, 16384; add.u64 %rd_w0, %rd_w0, %rd_tmp0; mul.wide.u32 %rd_tmp1, %r_lane, 4; add.u64 %rd_w1, %rd_w0, %rd_tmp1; mov.f32 %f_acc0, 0f00000000;
    ld.global.f32 %f_q0, [%rd_w1 + 0]; fma.rn.f32 %f_acc0, %f_q0, %f_q0, %f_acc0; ld.global.f32 %f_q1, [%rd_w1 + 128]; fma.rn.f32 %f_acc0, %f_q1, %f_q1, %f_acc0;
    ld.global.f32 %f_q2, [%rd_w1 + 256]; fma.rn.f32 %f_acc0, %f_q2, %f_q2, %f_acc0; ld.global.f32 %f_q3, [%rd_w1 + 384]; fma.rn.f32 %f_acc0, %f_q3, %f_q3, %f_acc0;
    ld.global.f32 %f_q4, [%rd_w1 + 512]; fma.rn.f32 %f_acc0, %f_q4, %f_q4, %f_acc0; ld.global.f32 %f_q5, [%rd_w1 + 640]; fma.rn.f32 %f_acc0, %f_q5, %f_q5, %f_acc0;
    ld.global.f32 %f_q6, [%rd_w1 + 768]; fma.rn.f32 %f_acc0, %f_q6, %f_q6, %f_acc0; ld.global.f32 %f_q7, [%rd_w1 + 896]; fma.rn.f32 %f_acc0, %f_q7, %f_q7, %f_acc0;
""")
        self.warp_reduce_sum("%f_acc0")
        self.emit(f"""    fma.rn.f32 %f_acc0, %f_acc0, 0f3B800000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0; add.u64 %rd_w2, {kn_ptr}, %rd_tmp1;
    ld.global.f32 %f_w0, [%rd_w2 + 0]; mul.f32 %f_q0, %f_q0, %f_rstd; mul.f32 %f_q0, %f_q0, %f_w0;
    ld.global.f32 %f_w1, [%rd_w2 + 128]; mul.f32 %f_q1, %f_q1, %f_rstd; mul.f32 %f_q1, %f_q1, %f_w1;
    mul.f32 %f_t0, %f_q0, %f_cv; neg.f32 %f_t2, %f_sv; fma.rn.f32 %f_t0, %f_q1, %f_t2, %f_t0; mul.f32 %f_t1, %f_q0, %f_sv; fma.rn.f32 %f_t1, %f_q1, %f_cv, %f_t1;
    mov.f32 %f_q0, %f_t0; mov.f32 %f_q1, %f_t1;
""")
        for ki in range(2, 8):
            self.emit(f"    ld.global.f32 %f_w0, [%rd_w2 + {ki*128}]; mul.f32 %f_q{ki}, %f_q{ki}, %f_rstd; mul.f32 %f_q{ki}, %f_q{ki}, %f_w0;")

        if kv_only:
            # Write directly to main k_cache / v_cache at pos = %r_tpos!
            if is_mtp:
                self.emit("    cvt.u64.u32 %rd_tmp2, %r_tmp0; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride;")
            else:
                self.emit(f"    shl.b32 %r_tmp1, {layer_slot_reg}, 1; add.u32 %r_tmp1, %r_tmp1, %r_tmp0; cvt.u64.u32 %rd_tmp2, %r_tmp1; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride;")
            self.emit("    mul.wide.u32 %rd_tmp3, %r_tpos, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3; mul.wide.u32 %rd_tmp3, %r_lane, 2;")
            self.emit(f"    add.u64 %rd_w3, {k_base}, %rd_tmp2; add.u64 %rd_w3, %rd_w3, %rd_tmp3;")
            for ki in range(8):
                self.emit(f"    cvt.rn.bf16.f32 %h_tmp0, %f_q{ki}; st.global.b16 [%rd_w3 + {ki*64}], %h_tmp0;")
            self.emit(f"    add.u64 %rd_w1, %rd_p2, 18432; add.u64 %rd_w1, %rd_w1, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_tmp1; add.u64 %rd_w3, {v_base}, %rd_tmp2; add.u64 %rd_w3, %rd_w3, %rd_tmp3;")
            for ki in range(8):
                self.emit(f"    ld.global.f32 %f_t0, [%rd_w1 + {ki*128}]; cvt.rn.bf16.f32 %h_tmp0, %f_t0; st.global.b16 [%rd_w3 + {ki*64}], %h_tmp0;")
        else:
            # Write to g_tree_kv[tree_kv_layer_idx][K/V][kv_h][node_idx]!
            self.emit(f"    mul.wide.u32 %rd_tmp2, {tree_kv_layer_idx_reg}, 32768; add.u64 %rd_tmp2, %rd_tree_kv, %rd_tmp2;")
            self.emit("    mul.wide.u32 %rd_tmp3, %r_tmp0, 8192; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3; mul.wide.u32 %rd_tmp3, %r_tmp3, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;")
            self.emit("    mul.wide.u32 %rd_tmp3, %r_lane, 2; add.u64 %rd_w3, %rd_tmp2, %rd_tmp3;")
            for ki in range(8):
                self.emit(f"    cvt.rn.bf16.f32 %h_tmp0, %f_q{ki}; st.global.b16 [%rd_w3 + {ki*64}], %h_tmp0;")
            self.emit("    add.u64 %rd_w1, %rd_p2, 18432; add.u64 %rd_w1, %rd_w1, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_tmp1; add.u64 %rd_w3, %rd_w3, 16384;")
            for ki in range(8):
                self.emit(f"    ld.global.f32 %f_t0, [%rd_w1 + {ki*128}]; cvt.rn.bf16.f32 %h_tmp0, %f_t0; st.global.b16 [%rd_w3 + {ki*64}], %h_tmp0;")
        self.emit(f"{l_p2d}:")
        self.grid_sync(f"tfap2_{tag}", prof_slot=prof_slot)
        if kv_only:
            return

        # P3: Tree-Masked Attention! Loop over local token slot r_st = 0..batch_reg-1 (CTAs 0..7 = 8 Q heads, 16 warps split prefix + tree ancestors!)
        l_p3d = self.lbl(f"tfap3d_{tag}")
        l_tok = self.lbl(f"tfatok_{tag}")
        l_kv = self.lbl(f"tfakv_{tag}")
        l_kvd = self.lbl(f"tfakvd_{tag}")
        l_tkv = self.lbl(f"tfatkv_{tag}")
        l_tkvd = self.lbl(f"tfatkvd_{tag}")
        l_tksk = self.lbl(f"tfatksk_{tag}")
        l_wst = self.lbl(f"tfawst_{tag}")
        self.emit(f"    setp.ge.u32 %p0, %r_bid, 8; @%p0 bra {l_p3d};")
        self.emit("    mov.u32 %r_st, 0;")
        self.emit(f"{l_tok}: setp.ge.u32 %p0, %r_st, {batch_reg}; @%p0 bra {l_p3d};")
        self.emit(f"    mul.wide.u32 %rd_tmp0, %r_st, 32896; add.u64 %rd_p2, {qkv_ptr}, %rd_tmp0; mul.wide.u32 %rd_tmp0, %r_bid, 2048; add.u64 %rd_w0, %rd_p2, %rd_tmp0; add.u64 %rd_tmp1, %rd_w0, %rd_lane32;")
        self.emit("    ld.global.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_tmp1]; ld.global.v4.f32 {%f_q4, %f_q5, %f_q6, %f_q7}, [%rd_tmp1 + 16];")
        # kv_head = bid >> 2 (0 or 1)
        self.emit("    shr.u32 %r_tmp0, %r_bid, 2;")
        if is_mtp:
            self.emit("    cvt.u64.u32 %rd_tmp2, %r_tmp0; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride;")
        else:
            self.emit(f"    shl.b32 %r_tmp1, {layer_slot_reg}, 1; add.u32 %r_tmp1, %r_tmp1, %r_tmp0; cvt.u64.u32 %rd_tmp2, %r_tmp1; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_head_stride;")
        self.emit(f"    add.u64 %rd_w1, {k_base}, %rd_tmp2; add.u64 %rd_w1, %rd_w1, %rd_lane16;")
        self.emit(f"    add.u64 %rd_w2, {v_base}, %rd_tmp2; add.u64 %rd_w2, %rd_w2, %rd_lane16;")
        self.emit("""    mov.f32 %f_maxs, 0fF193E594; mov.f32 %f_sume, 0f00000000;
    mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000; mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000;
    mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000; mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000;
    mov.u32 %r_p, %r_warp; mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w1, %rd_w1, %rd_tmp0; add.u64 %rd_w2, %rd_w2, %rd_tmp0;""")
        # 1) Attend over prefix [0 .. pos_base_reg - 1]
        self.emit(f"{l_kv}: setp.ge.u32 %p0, %r_p, {pos_base_reg}; @%p0 bra {l_kvd};")
        self.emit("    ld.global.cs.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w1]; ld.global.cs.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w2]; mov.f32 %f_score, 0f00000000;")
        for u, q0, q1 in [("%r_a0", "%f_q0", "%f_q1"), ("%r_a1", "%f_q2", "%f_q3"), ("%r_a2", "%f_q4", "%f_q5"), ("%r_a3", "%f_q6", "%f_q7")]:
            self.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; fma.rn.f32 %f_score, %f_w0, {q0}, %f_score; and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; fma.rn.f32 %f_score, %f_w1, {q1}, %f_score;")
        self.warp_reduce_sum("%f_score")
        self.emit("    mul.f32 %f_score, %f_score, 0f3D800000; max.f32 %f_nmax, %f_maxs, %f_score; sub.f32 %f_t0, %f_maxs, %f_nmax;")
        self.fast_exp("%f_ediff", "%f_t0")
        self.emit("    sub.f32 %f_t1, %f_score, %f_nmax;")
        self.fast_exp("%f_wt", "%f_t1")
        self.emit("    fma.rn.f32 %f_sume, %f_sume, %f_ediff, %f_wt; mov.f32 %f_maxs, %f_nmax;")
        for u, o0, o1 in [("%r_b0", "%f_o0", "%f_o1"), ("%r_b1", "%f_o2", "%f_o3"), ("%r_b2", "%f_o4", "%f_o5"), ("%r_b3", "%f_o6", "%f_o7")]:
            self.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; mul.f32 {o0}, {o0}, %f_ediff; fma.rn.f32 {o0}, %f_wt, %f_w0, {o0}; and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; mul.f32 {o1}, {o1}, %f_ediff; fma.rn.f32 {o1}, %f_wt, %f_w1, {o1};")
        self.emit(f"    add.u32 %r_p, %r_p, 16; add.u64 %rd_w1, %rd_w1, 8192; add.u64 %rd_w2, %rd_w2, 8192; bra {l_kv};\n{l_kvd}:")

        # 2) Warp 0 ALSO attends over tree ancestors j in anc_mask[node_idx_base_reg + r_st]!
        self.emit(f"    @!%p_w0 bra {l_tkvd};")
        self.emit(f"    add.u32 %r_tmp3, {node_idx_base_reg}, %r_st; mul.wide.u32 %rd_tmp0, %r_tmp3, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.u32 %r_k, [%rd_tmp0 + 448];")
        self.emit(f"    mul.wide.u32 %rd_tmp2, {tree_kv_layer_idx_reg}, 32768; add.u64 %rd_tmp2, %rd_tree_kv, %rd_tmp2; mul.wide.u32 %rd_tmp3, %r_tmp0, 8192; add.u64 %rd_w1, %rd_tmp2, %rd_tmp3; add.u64 %rd_w1, %rd_w1, %rd_lane16; add.u64 %rd_w2, %rd_w1, 16384;")
        self.emit("    mov.u32 %r_j, 0;")
        self.emit(f"{l_tkv}: setp.ge.u32 %p0, %r_j, 16; @%p0 bra {l_tkvd}; shr.u32 %r_tmp1, %r_k, %r_j; and.b32 %r_tmp1, %r_tmp1, 1; setp.eq.u32 %p0, %r_tmp1, 0; @%p0 bra {l_tksk};")
        self.emit("    ld.global.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w1]; ld.global.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w2]; mov.f32 %f_score, 0f00000000;")
        for u, q0, q1 in [("%r_a0", "%f_q0", "%f_q1"), ("%r_a1", "%f_q2", "%f_q3"), ("%r_a2", "%f_q4", "%f_q5"), ("%r_a3", "%f_q6", "%f_q7")]:
            self.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; fma.rn.f32 %f_score, %f_w0, {q0}, %f_score; and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; fma.rn.f32 %f_score, %f_w1, {q1}, %f_score;")
        self.warp_reduce_sum("%f_score")
        self.emit("    mul.f32 %f_score, %f_score, 0f3D800000; max.f32 %f_nmax, %f_maxs, %f_score; sub.f32 %f_t0, %f_maxs, %f_nmax;")
        self.fast_exp("%f_ediff", "%f_t0")
        self.emit("    sub.f32 %f_t1, %f_score, %f_nmax;")
        self.fast_exp("%f_wt", "%f_t1")
        self.emit("    fma.rn.f32 %f_sume, %f_sume, %f_ediff, %f_wt; mov.f32 %f_maxs, %f_nmax;")
        for u, o0, o1 in [("%r_b0", "%f_o0", "%f_o1"), ("%r_b1", "%f_o2", "%f_o3"), ("%r_b2", "%f_o4", "%f_o5"), ("%r_b3", "%f_o6", "%f_o7")]:
            self.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; mul.f32 {o0}, {o0}, %f_ediff; fma.rn.f32 {o0}, %f_wt, %f_w0, {o0}; and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; mul.f32 {o1}, {o1}, %f_ediff; fma.rn.f32 {o1}, %f_wt, %f_w1, {o1};")
        self.emit(f"{l_tksk}: add.u32 %r_j, %r_j, 1; add.u64 %rd_w1, %rd_w1, 512; add.u64 %rd_w2, %rd_w2, 512; bra {l_tkv};\n{l_tkvd}:")

        # 3) Merge 16 warps in SMEM, apply output gate, store attn_out[r_st][bid*256..]!
        self.emit(f"""    shl.b32 %r_tmp0, %r_warp, 10; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;
    st.shared.v4.f32 [%rd_tmp0], {{%f_o0, %f_o1, %f_o2, %f_o3}}; st.shared.v4.f32 [%rd_tmp0 + 16], {{%f_o4, %f_o5, %f_o6, %f_o7}};
    @!%p_lane0 bra {l_wst}; shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + {fa_max_off}], %f_maxs; st.shared.f32 [%rd_tmp0 + {fa_sum_off}], %f_sume;
{l_wst}:
    bar.sync 0; @!%p_w0 bra L_ENDW_{tag}; mov.f32 %f_maxs, 0fF193E594;""")
        for ww in range(16):
            self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {fa_max_off + ww*4}]; max.f32 %f_maxs, %f_maxs, %f_t0;")
        self.emit("    mov.f32 %f_sume, 0f00000000; mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000; mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000; mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000; mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000; add.u64 %rd_tmp1, %rd_smem, %rd_lane32;")
        for ww in range(16):
            l_skw = self.lbl(f"tfmw_{tag}_{ww}")
            self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {fa_max_off + ww*4}]; setp.lt.f32 %p0, %f_t0, 0fF0000000; @%p0 bra {l_skw}; sub.f32 %f_t0, %f_t0, %f_maxs;")
            self.fast_exp("%f_wt", "%f_t0")
            self.emit(f"    ld.shared.f32 %f_t1, [%rd_smem + {fa_sum_off + ww*4}]; fma.rn.f32 %f_sume, %f_t1, %f_wt, %f_sume;")
            self.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1 + {ww*1024}]; ld.shared.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_tmp1 + {ww*1024 + 16}];")
            for r in range(8):
                self.emit(f"    fma.rn.f32 %f_o{r}, %f_x{r}, %f_wt, %f_o{r};")
            self.emit(f"{l_skw}:")
        self.emit("    rcp.approx.ftz.f32 %f_rstd, %f_sume; add.u64 %rd_tmp1, %rd_w0, 1024; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane32; ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp1]; ld.global.v4.f32 {%f_w4, %f_w5, %f_w6, %f_w7}, [%rd_tmp1 + 16];")
        for r in range(8):
            self.fast_sigmoid("%f_t0", f"%f_w{r}")
            self.emit(f"    mul.f32 %f_o{r}, %f_o{r}, %f_rstd; mul.f32 %f_o{r}, %f_o{r}, %f_t0;")
        self.emit(f"    mul.wide.u32 %rd_tmp0, %r_st, 8192; add.u64 %rd_tmp0, {attn_out_ptr}, %rd_tmp0; mul.wide.u32 %rd_tmp1, %r_bid, 1024; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;")
        self.emit("    st.global.v4.f32 [%rd_tmp0], {%f_o0, %f_o1, %f_o2, %f_o3}; st.global.v4.f32 [%rd_tmp0 + 16], {%f_o4, %f_o5, %f_o6, %f_o7};")
        self.emit(f"L_ENDW_{tag}: bar.sync 0; add.u32 %r_st, %r_st, 1; bra {l_tok};\n{l_p3d}:")
        self.grid_sync(f"tfap3_{tag}", prof_slot=prof_slot)
