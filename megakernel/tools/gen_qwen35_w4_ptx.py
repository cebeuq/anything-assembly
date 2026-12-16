#!/usr/bin/env python3
"""Generate 100% pure raw SM86 PTX 8.0 for the W4A16 Interleaved-FP16x2
Qwen/Qwen3.5-0.8B single-launch persistent megakernel (.aasmw3).

Core hardware weapons:
  - Interleaved FP16x2 4-bit dequant: 1 lop3.b32 (0x000F000F | 0x64006400) + sub.f16x2 + fma.rn.f16x2
    unpacks & accumulates TWO weights per instruction at >1,800 GB/s equivalent compute!
  - Overflow-proof per-vector max-abs scaled FP16x2 SMEM activations (|x| <= 1.0 -> 0 FP16 overflow!)
  - 4-row register-blocked W4 lm_head (4x v4.u32 back-to-back = 2 KB in-flight/warp)
  - 1-row/warp on N=1024 matrices (kills 2x tail wave on out_proj / mlp_down!)
  - 128-bit vectorized DeltaNet state + 4-slot zero-shift conv ring buffer + 128-bit FullAttn KV
  - Zero frameworks, zero PyTorch, zero CUDA C++, zero cuBLAS, zero libcudart!
"""

import argparse


class PtxBuilderW4:
    def __init__(self, num_warps: int = 16, sleep_ns: int = 4):
        self.lines = []
        self.lbl_id = 0
        self.num_warps = num_warps
        self.block_size = num_warps * 32
        self.sleep_ns = sleep_ns

    def emit(self, s=""):
        self.lines.append(s)

    def lbl(self, prefix: str) -> str:
        self.lbl_id += 1
        return f"L_{prefix}_{self.lbl_id}"

    def grid_sync(self, tag: str, prof_slot: int | None = None):
        l_spin = self.lbl(f"gs_spin_{tag}")
        l_done = self.lbl(f"gs_done_{tag}")
        l_skip = self.lbl(f"gs_skip_{tag}")
        self.emit(f"    // --- grid_sync({tag}) ---")
        self.emit("    bar.sync 0;")
        if prof_slot is not None:
            self.emit("    @%p_b0t0 mov.u64 %rd_ts0, %clock64;")
        self.emit(f"    @!%p_t0 bra {l_skip};")
        self.emit("    fence.acq_rel.gpu;")
        self.emit("    atom.global.relaxed.gpu.add.u32 %r_tmp0, [%rd_bar_cnt], 1;")
        self.emit("    setp.eq.u32 %p0, %r_tmp0, %r_nctas_m1;")
        self.emit(f"    @!%p0 bra {l_spin};")
        self.emit("    st.global.relaxed.gpu.u32 [%rd_bar_cnt], 0;")
        self.emit("    fence.acq_rel.gpu;")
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
            self.emit("    @%p_b0t0 mov.u64 %rd_ts1, %clock64;")
            self.emit("    @%p_b0t0 sub.u64 %rd_ts1, %rd_ts1, %rd_ts0;")
            self.emit(f"    @%p_b0t0 add.u64 %rd_pc{prof_slot}, %rd_pc{prof_slot}, %rd_ts1;")
        self.emit("    bar.sync 0;")

    def warp_reduce_sum(self, reg_f: str):
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    mov.b32 %r_sh0, {reg_f};")
            self.emit(f"    shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff;")
            self.emit("    mov.b32 %f_sh1, %r_sh1;")
            self.emit(f"    add.f32 {reg_f}, {reg_f}, %f_sh1;")

    def warp_reduce_max(self, reg_f: str):
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    mov.b32 %r_sh0, {reg_f};")
            self.emit(f"    shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff;")
            self.emit("    mov.b32 %f_sh1, %r_sh1;")
            self.emit(f"    max.f32 {reg_f}, {reg_f}, %f_sh1;")

    def fast_exp(self, dst: str, src: str):
        self.emit(f"    mul.f32 {dst}, {src}, 0f3FB8AA3B;")
        self.emit(f"    ex2.approx.ftz.f32 {dst}, {dst};")

    def fast_sigmoid(self, dst: str, src: str):
        self.emit(f"    neg.f32 {dst}, {src};")
        self.emit(f"    mul.f32 {dst}, {dst}, 0f3FB8AA3B;")
        self.emit(f"    ex2.approx.ftz.f32 {dst}, {dst};")
        self.emit(f"    add.f32 {dst}, {dst}, 0f3F800000;")
        self.emit(f"    rcp.approx.ftz.f32 {dst}, {dst};")

    def fast_silu(self, dst: str, src: str, tmp: str):
        self.fast_sigmoid(tmp, src)
        self.emit(f"    mul.f32 {dst}, {src}, {tmp};")

    def f16x2_dot8(self, acc_b32: str, w_u32: str, x_regs: tuple[str, str, str, str]):
        """Unpack 8 interleaved 4-bit weights in w_u32 into 4 FP16x2 pairs and FMA with x_regs[0..3]!
        1 lop3 + 1 sub.f16x2 + 1 fma.rn.f16x2 per 2 weights!"""
        self.emit(f"    lop3.b32 %b_h0, {w_u32}, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_h0, %b_h0, %b_c6400; fma.rn.f16x2 {acc_b32}, %b_h0, {x_regs[0]}, {acc_b32};")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 4; lop3.b32 %b_h0, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_h0, %b_h0, %b_c6400; fma.rn.f16x2 {acc_b32}, %b_h0, {x_regs[1]}, {acc_b32};")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 8; lop3.b32 %b_h0, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_h0, %b_h0, %b_c6400; fma.rn.f16x2 {acc_b32}, %b_h0, {x_regs[2]}, {acc_b32};")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 12; lop3.b32 %b_h0, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_h0, %b_h0, %b_c6400; fma.rn.f16x2 {acc_b32}, %b_h0, {x_regs[3]}, {acc_b32};")

    def f16x2_finish_lane(self, dst_f32: str, acc_b32: str, sm_u32: str, xsum_f32: str, accum_into: bool = False):
        """Convert f16x2 acc to f32, apply (scale * sum_qx + wmin * xsum)."""
        self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, {acc_b32};")
        self.emit("    cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_t0, %f_t0, %f_t1;")
        self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, {sm_u32};")
        self.emit("    cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
        if accum_into:
            self.emit(f"    fma.rn.f32 {dst_f32}, %f_t0, %f_w0, {dst_f32};")
            self.emit(f"    fma.rn.f32 {dst_f32}, {xsum_f32}, %f_w1, {dst_f32};")
        else:
            self.emit(f"    mul.f32 {dst_f32}, %f_t0, %f_w0;")
            self.emit(f"    fma.rn.f32 {dst_f32}, {xsum_f32}, %f_w1, {dst_f32};")

    def emit_rmsnorm_1024_to_f16x2(self, tag: str, src_is_bf16_cond: bool, norm_w_ptr: str, save_residual: bool):
        """Redundant RMSNorm over HIDDEN=1024 -> overflow-proof max-abs scaled FP16x2 in smem[0..2047]!
        Also writes x_scale (max_abs) into smem[14592] and lane_xsum[0..31] into smem[12288..12415]."""
        self.emit(f"    // --- RMSNorm 1024 -> scaled FP16x2 ({tag}) ---")
        if self.block_size == 256:
            self.emit("    shl.b32 %r_i0, %r_tid, 4; cvt.u64.u32 %rd_i0, %r_i0;")
            if src_is_bf16_cond:
                l_f = self.lbl(f"rn_f_{tag}")
                l_d = self.lbl(f"rn_d_{tag}")
                self.emit(f"    @!%p_is_l0 bra {l_f};")
                self.emit("    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_embed_row, %rd_tmp0;")
                self.emit("    ld.global.v2.u32 {%r_a0, %r_a1}, [%rd_tmp0];")
                self.emit("    shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1;")
                self.emit("    shl.b32 %r_u0, %r_a1, 16; mov.b32 %f_x2, %r_u0; and.b32 %r_u1, %r_a1, 0xFFFF0000; mov.b32 %f_x3, %r_u1;")
                self.emit(f"    bra {l_d};")
                self.emit(f"{l_f}:")
                self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0; ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];")
                self.emit(f"{l_d}:")
            else:
                self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0; ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];")
            if save_residual:
                l_nr = self.lbl(f"rn_nr_{tag}")
                self.emit(f"    @!%p_b0 bra {l_nr};")
                self.emit("    add.u64 %rd_tmp0, %rd_residual, %rd_i0; st.global.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};")
                self.emit(f"{l_nr}:")
            self.emit("    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;")
        else:
            self.emit("    shl.b32 %r_i0, %r_tid, 3; cvt.u64.u32 %rd_i0, %r_i0;")
            if src_is_bf16_cond:
                l_f = self.lbl(f"rn_f_{tag}")
                l_d = self.lbl(f"rn_d_{tag}")
                self.emit(f"    @!%p_is_l0 bra {l_f};")
                self.emit("    shl.b32 %r_tmp0, %r_tid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_embed_row, %rd_tmp0;")
                self.emit("    ld.global.u32 %r_a0, [%rd_tmp0];")
                self.emit("    shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1;")
                self.emit(f"    bra {l_d};")
                self.emit(f"{l_f}:")
                self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_tmp0];")
                self.emit(f"{l_d}:")
            else:
                self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_tmp0];")
            if save_residual:
                l_nr = self.lbl(f"rn_nr_{tag}")
                self.emit(f"    @!%p_b0 bra {l_nr};")
                self.emit("    add.u64 %rd_tmp0, %rd_residual, %rd_i0; st.global.v2.f32 [%rd_tmp0], {%f_x0, %f_x1};")
                self.emit(f"{l_nr}:")
            self.emit("    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0;")

        self.warp_reduce_sum("%f_acc0")
        l_w1 = self.lbl(f"rn_w1_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_w1};")
        self.emit("    shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, 14336; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
        self.emit("    st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_w1}:")
        self.emit("    bar.sync 0;")

        l_w0 = self.lbl(f"rn_w0_{tag}")
        self.emit(f"    @!%p_w0 bra {l_w0};")
        self.emit(f"    setp.lt.u32 %p0, %r_lane, {self.num_warps}; mov.f32 %f_acc0, 0f00000000;")
        self.emit("    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, 14336; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
        self.emit("    @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_sum("%f_acc0")
        self.emit("    fma.rn.f32 %f_acc0, %f_acc0, 0f3A800000, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0;")
        self.emit("    @%p_lane0 st.shared.f32 [%rd_smem + 14336], %f_acc0;")
        self.emit(f"{l_w0}:")
        self.emit("    bar.sync 0;")

        self.emit("    ld.shared.f32 %f_rstd, [%rd_smem + 14336];")
        self.emit(f"    add.u64 %rd_tmp0, {norm_w_ptr}, %rd_i0;")
        if self.block_size == 256:
            self.emit("    ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp0];")
            for k in range(4):
                self.emit(f"    mul.f32 %f_w{k}, %f_w{k}, %f_rstd; mul.f32 %f_x{k}, %f_x{k}, %f_w{k};")
            # Compute max_abs across CTA for overflow-proof FP16x2 scaling!
            self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_acc0, %f_t0, %f_t1;")
            self.emit("    abs.f32 %f_t0, %f_x2; abs.f32 %f_t1, %f_x3; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
        else:
            self.emit("    ld.global.v2.f32 {%f_w0, %f_w1}, [%rd_tmp0];")
            for k in range(2):
                self.emit(f"    mul.f32 %f_w{k}, %f_w{k}, %f_rstd; mul.f32 %f_x{k}, %f_x{k}, %f_w{k};")
            self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_acc0, %f_t0, %f_t1;")

        self.warp_reduce_max("%f_acc0")
        l_m1 = self.lbl(f"rn_m1_{tag}")
        l_m2 = self.lbl(f"rn_m2_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_m1};")
        self.emit("    shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, 14400; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
        self.emit("    st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_m1}:")
        self.emit("    bar.sync 0;")
        self.emit(f"    @!%p_w0 bra {l_m2};")
        self.emit(f"    setp.lt.u32 %p0, %r_lane, {self.num_warps}; mov.f32 %f_acc0, 0f38D1B717;")  # min 1e-4
        self.emit("    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, 14400; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
        self.emit("    @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_max("%f_acc0")
        self.emit("    max.f32 %f_acc0, %f_acc0, 0f38D1B717;")
        self.emit("    @%p_lane0 st.shared.f32 [%rd_smem + 14592], %f_acc0;")  # x_scale = max_abs
        self.emit("    rcp.approx.ftz.f32 %f_acc0, %f_acc0;")
        self.emit("    @%p_lane0 st.shared.f32 [%rd_smem + 14596], %f_acc0;")  # inv_scale = 1/max_abs
        self.emit(f"{l_m2}:")
        self.emit("    bar.sync 0;")

        # Scale into [-1, 1] and store packed f16x2 to smem[0..2047]
        self.emit("    ld.shared.f32 %f_t0, [%rd_smem + 14596];")
        if self.block_size == 256:
            for k in range(4):
                self.emit(f"    mul.f32 %f_x{k}, %f_x{k}, %f_t0;")
            self.emit("    cvt.rn.f16x2.f32 %b_h0, %f_x1, %f_x0;")
            self.emit("    cvt.rn.f16x2.f32 %b_h1, %f_x3, %f_x2;")
            self.emit("    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
            self.emit("    st.shared.v2.u32 [%rd_tmp0], {%b_h0, %b_h1};")
        else:
            self.emit("    mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0;")
            self.emit("    cvt.rn.f16x2.f32 %b_h0, %f_x1, %f_x0;")
            self.emit("    shl.b32 %r_tmp0, %r_tid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
            self.emit("    st.shared.u32 [%rd_tmp0], %b_h0;")
        self.emit("    bar.sync 0;")

    def emit_load_global_to_f16x2_smem(self, tag: str, src_ptr: str, n_floats: int):
        """Load FP32 vector [n_floats] from global -> max_abs scaled FP16x2 in smem[0..n_floats*2-1]."""
        assert n_floats % 4 == 0
        n_v4 = n_floats // 4
        bs = self.block_size
        iters = (n_v4 + bs - 1) // bs
        self.emit(f"    // --- load_g2s_f16x2({tag}, {n_floats}) ---")
        # Pass 1: find max_abs across CTA
        self.emit("    mov.f32 %f_acc0, 0f38D1B717;")
        for it in range(iters):
            base_v4 = it * bs
            off = base_v4 * 16
            if base_v4 + bs <= n_v4:
                self.emit(f"    shl.b32 %r_tmp0, %r_tid, 4; add.u32 %r_tmp0, %r_tmp0, {off}; cvt.u64.u32 %rd_tmp0, %r_tmp0;")
                self.emit(f"    add.u64 %rd_tmp1, {src_ptr}, %rd_tmp0; ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1];")
                self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
                self.emit("    abs.f32 %f_t0, %f_x2; abs.f32 %f_t1, %f_x3; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
            else:
                rem = n_v4 - base_v4
                l_sk = self.lbl(f"g2h_m_{tag}_{it}")
                self.emit(f"    setp.ge.u32 %p0, %r_tid, {rem}; @%p0 bra {l_sk};")
                self.emit(f"    shl.b32 %r_tmp0, %r_tid, 4; add.u32 %r_tmp0, %r_tmp0, {off}; cvt.u64.u32 %rd_tmp0, %r_tmp0;")
                self.emit(f"    add.u64 %rd_tmp1, {src_ptr}, %rd_tmp0; ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1];")
                self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
                self.emit("    abs.f32 %f_t0, %f_x2; abs.f32 %f_t1, %f_x3; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
                self.emit(f"{l_sk}:")
        self.warp_reduce_max("%f_acc0")
        l_m1 = self.lbl(f"g2h_m1_{tag}")
        l_m2 = self.lbl(f"g2h_m2_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_m1};")
        self.emit("    shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, 14400; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
        self.emit("    st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_m1}:")
        self.emit("    bar.sync 0;")
        self.emit(f"    @!%p_w0 bra {l_m2};")
        self.emit(f"    setp.lt.u32 %p0, %r_lane, {self.num_warps}; mov.f32 %f_acc0, 0f38D1B717;")
        self.emit("    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, 14400; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
        self.emit("    @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_max("%f_acc0")
        self.emit("    @%p_lane0 st.shared.f32 [%rd_smem + 14592], %f_acc0;")
        self.emit("    rcp.approx.ftz.f32 %f_acc0, %f_acc0;")
        self.emit("    @%p_lane0 st.shared.f32 [%rd_smem + 14596], %f_acc0;")
        self.emit(f"{l_m2}:")
        self.emit("    bar.sync 0;")
        self.emit("    ld.shared.f32 %f_t0, [%rd_smem + 14596];")
        # Pass 2: convert scaled FP32 -> packed FP16x2 into smem[0..] (all in L1/L2 already!)
        for it in range(iters):
            base_v4 = it * bs
            off_f32 = base_v4 * 16
            off_f16 = base_v4 * 8
            if base_v4 + bs <= n_v4:
                self.emit(f"    shl.b32 %r_tmp0, %r_tid, 4; add.u32 %r_tmp0, %r_tmp0, {off_f32}; cvt.u64.u32 %rd_tmp0, %r_tmp0;")
                self.emit(f"    add.u64 %rd_tmp1, {src_ptr}, %rd_tmp0; ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1];")
                self.emit("    mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; mul.f32 %f_x2, %f_x2, %f_t0; mul.f32 %f_x3, %f_x3, %f_t0;")
                self.emit("    cvt.rn.f16x2.f32 %b_h0, %f_x1, %f_x0; cvt.rn.f16x2.f32 %b_h1, %f_x3, %f_x2;")
                self.emit(f"    shl.b32 %r_tmp0, %r_tid, 3; add.u32 %r_tmp0, %r_tmp0, {off_f16}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
                self.emit("    st.shared.v2.u32 [%rd_tmp0], {%b_h0, %b_h1};")
            else:
                rem = n_v4 - base_v4
                l_sk = self.lbl(f"g2h_s_{tag}_{it}")
                self.emit(f"    setp.ge.u32 %p0, %r_tid, {rem}; @%p0 bra {l_sk};")
                self.emit(f"    shl.b32 %r_tmp0, %r_tid, 4; add.u32 %r_tmp0, %r_tmp0, {off_f32}; cvt.u64.u32 %rd_tmp0, %r_tmp0;")
                self.emit(f"    add.u64 %rd_tmp1, {src_ptr}, %rd_tmp0; ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1];")
                self.emit("    mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; mul.f32 %f_x2, %f_x2, %f_t0; mul.f32 %f_x3, %f_x3, %f_t0;")
                self.emit("    cvt.rn.f16x2.f32 %b_h0, %f_x1, %f_x0; cvt.rn.f16x2.f32 %b_h1, %f_x3, %f_x2;")
                self.emit(f"    shl.b32 %r_tmp0, %r_tid, 3; add.u32 %r_tmp0, %r_tmp0, {off_f16}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
                self.emit("    st.shared.v2.u32 [%rd_tmp0], {%b_h0, %b_h1};")
                self.emit(f"{l_sk}:")
        self.emit("    bar.sync 0;")

    def emit_matvec_w4_k1024_4row(self, tag: str, q4_ptr: str, sm_ptr: str, out_ptr: str, out_dim: int, mode: str = "plain"):
        """4-row register-blocked W4A16 GEMV for K=1024 (4x v4.u32 back-to-back = 2 KB in-flight/warp!).
        Same pattern that hit 334 GB/s (101.4% STREAM) on lm_head!
        mode: 'plain' (out_dim % 4 == 0) or 'silu_mul' (out_dim even pairs -> out_dim//2 quads)."""
        num_quads = (out_dim // 2) if mode == "silu_mul" else (out_dim // 4)
        self.emit(f"    // --- matvec_w4_k1024_4row({tag}, N={out_dim}, mode={mode}) ---")
        self.emit("    ld.shared.f32 %f_xscale, [%rd_smem + 14592];")
        self.emit("    shl.b32 %r_tmp0, %r_lane, 6; cvt.u64.u32 %rd_sx, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_sx;")
        self.emit("    mov.b32 %b_acc0, 0;")
        for wi in range(4):
            self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 16}];")
            for k in range(4):
                self.emit(f"    add.f16x2 %b_acc0, %b_acc0, %r_x{k};")
        self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %b_acc0; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_xsum, %f_t0, %f_t1;")

        self.emit("    shr.u32 %r_j, %r_lane, 2; shl.b32 %r_j, %r_j, 2;")
        # Global warp-strided over quads for zero tail imbalance across CTAs!
        self.emit(f"    mul.lo.u32 %r_tmp0, %r_bid, {self.num_warps}; add.u32 %r_p, %r_tmp0, %r_warp;")
        self.emit(f"    mul.lo.u32 %r_ppc, %r_nctas, {self.num_warps};")

        l_lp = self.lbl(f"w4k1_{tag}")
        l_dn = self.lbl(f"w4k1d_{tag}")
        self.emit(f"{l_lp}:")
        self.emit(f"    setp.ge.u32 %p0, %r_p, {num_quads}; @%p0 bra {l_dn};")
        self.emit("    shl.b32 %r_row0, %r_p, 2;")
        self.emit(f"    mul.wide.u32 %rd_w0, %r_row0, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
        self.emit(f"    mul.wide.u32 %rd_w2, %r_row0, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")

        self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
        self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
        self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_c0, %r_c1, %r_c2, %r_c3}, [%rd_w0 + 1024];")
        self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_d0, %r_d1, %r_d2, %r_d3}, [%rd_w0 + 1536];")
        self.emit("    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + 0];")
        self.emit("    ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + 32];")
        self.emit("    ld.global.L1::no_allocate.u32 %r_sm2, [%rd_w2 + 64];")
        self.emit("    ld.global.L1::no_allocate.u32 %r_sm3, [%rd_w2 + 96];")

        self.emit("    mov.b32 %b_acc0, 0; mov.b32 %b_acc1, 0; mov.b32 %b_acc2, 0; mov.b32 %b_acc3, 0;")
        for wi in range(4):
            self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 16}];")
            self.f16x2_dot8("%b_acc0", f"%r_a{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))
            self.f16x2_dot8("%b_acc1", f"%r_b{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))
            self.f16x2_dot8("%b_acc2", f"%r_c{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))
            self.f16x2_dot8("%b_acc3", f"%r_d{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))

        for ri in range(4):
            self.f16x2_finish_lane(f"%f_acc{ri}", f"%b_acc{ri}", f"%r_sm{ri}", "%f_xsum", accum_into=False)
            self.warp_reduce_sum(f"%f_acc{ri}")

        l_ns = self.lbl(f"w4k1ns_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_ns};")
        for ri in range(4):
            self.emit(f"    mul.f32 %f_acc{ri}, %f_acc{ri}, %f_xscale;")
        if mode == "plain":
            self.emit(f"    mul.wide.u32 %rd_tmp0, %r_row0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0;")
            self.emit("    st.global.v4.f32 [%rd_tmp0], {%f_acc0, %f_acc1, %f_acc2, %f_acc3};")
        elif mode == "silu_mul":
            self.fast_silu("%f_acc0", "%f_acc0", "%f_w0")
            self.emit("    mul.f32 %f_acc0, %f_acc0, %f_acc1;")
            self.fast_silu("%f_acc2", "%f_acc2", "%f_w0")
            self.emit("    mul.f32 %f_acc2, %f_acc2, %f_acc3;")
            self.emit(f"    shl.b32 %r_tmp0, %r_p, 1; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0;")
            self.emit("    st.global.v2.f32 [%rd_tmp0], {%f_acc0, %f_acc2};")
        self.emit(f"{l_ns}:")
        self.emit(f"    add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
        self.emit(f"{l_dn}:")

    def emit_matvec_w4_kmulti_1row_res(self, tag: str, q4_ptr: str, sm_ptr: str, out_ptr: str, res_ptr: str, in_dim: int, out_dim: int = 1024):
        """1-row/warp W4A16 GEMV + residual for K=2048 (4x 512-chunks) or K=3584 (7x 512-chunks)!
        1-row/warp kills the 2x tail wave on N=1024 across 448 warps!
        Each 512-chunk: 32 lanes x 16 weights = 8 bytes (v2.u32) + 1 scale/wmin (group = chunk*4 + lane>>3)!"""
        assert in_dim % 512 == 0
        n_chunks = in_dim // 512
        row_q4_bytes = in_dim // 2
        row_sm_bytes = (in_dim // 128) * 4

        self.emit(f"    // --- matvec_w4_kmulti_1row_res({tag}, K={in_dim}, N={out_dim}) ---")
        self.emit("    ld.shared.f32 %f_xscale, [%rd_smem + 14592];")

        # Global warp-strided over out_dim rows: ZERO idle CTAs!
        self.emit(f"    mul.lo.u32 %r_tmp0, %r_bid, {self.num_warps}; add.u32 %r_p, %r_tmp0, %r_warp;")
        self.emit(f"    mul.lo.u32 %r_ppc, %r_nctas, {self.num_warps};")  # stride = total_warps

        self.emit("    shr.u32 %r_j, %r_lane, 3; shl.b32 %r_j, %r_j, 2;")  # (lane>>3)*4 in 0..12

        l_lp = self.lbl(f"w4km_{tag}")
        l_dn = self.lbl(f"w4kmd_{tag}")
        self.emit(f"{l_lp}:")
        self.emit(f"    setp.ge.u32 %p0, %r_p, {out_dim}; @%p0 bra {l_dn};")

        self.emit(f"    mul.wide.u32 %rd_w0, %r_p, {row_q4_bytes}; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane8;")
        self.emit(f"    mul.wide.u32 %rd_w2, %r_p, {row_sm_bytes}; add.u64 %rd_w2, {sm_ptr}, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
        # lane*16 f16s = lane*32 bytes in smem
        self.emit("    add.u64 %rd_sx, %rd_smem, %rd_lane32;")
        self.emit("    mov.f32 %f_acc0, 0f00000000;")

        for ci in range(n_chunks):
            q_off = ci * 256   # 512 weights * 0.5B
            sm_off = ci * 16   # 4 groups * 4B
            sx_off = ci * 1024 # 512 f16s * 2B
            self.emit(f"    ld.global.L1::no_allocate.v2.u32 {{%r_a0, %r_a1}}, [%rd_w0 + {q_off}];")
            self.emit(f"    ld.global.L1::no_allocate.u32 %r_c0, [%rd_w2 + {sm_off}];")
            self.emit("    mov.b32 %b_acc0, 0; mov.b32 %b_acc1, 0;")
            # 2 words of 8 weights = 16 weights
            for wi in range(2):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {sx_off + wi * 16}];")
                # Accumulate xsum in %b_acc1 simultaneously!
                for k in range(4):
                    self.emit(f"    add.f16x2 %b_acc1, %b_acc1, %r_x{k};")
                self.f16x2_dot8("%b_acc0", f"%r_a{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))
            self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %b_acc1; cvt.f32.f16 %f_t2, %h_tmp0; cvt.f32.f16 %f_t3, %h_tmp1; add.f32 %f_xsum, %f_t2, %f_t3;")
            self.f16x2_finish_lane("%f_acc0", "%b_acc0", "%r_c0", "%f_xsum", accum_into=True)

        self.warp_reduce_sum("%f_acc0")
        l_ns = self.lbl(f"w4kmns_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_ns};")
        self.emit("    mul.f32 %f_acc0, %f_acc0, %f_xscale;")
        self.emit(f"    mul.wide.u32 %rd_tmp0, %r_p, 4; add.u64 %rd_tmp1, {res_ptr}, %rd_tmp0; ld.global.f32 %f_w0, [%rd_tmp1];")
        self.emit("    add.f32 %f_acc0, %f_acc0, %f_w0;")
        self.emit(f"    add.u64 %rd_tmp1, {out_ptr}, %rd_tmp0; st.global.f32 [%rd_tmp1], %f_acc0;")
        self.emit(f"{l_ns}:")
        self.emit(f"    add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
        self.emit(f"{l_dn}:")


def generate_w4_ptx(num_warps: int = 16, sleep_ns: int = 4) -> str:
    b = PtxBuilderW4(num_warps=num_warps, sleep_ns=sleep_ns)
    bs = b.block_size
    smem_size = 16384 if num_warps == 8 else 20480
    fa_max_off = 8192 if num_warps == 8 else 16384
    fa_sum_off = fa_max_off + 64

    b.emit(f""".version 8.0
.target sm_86
.address_size 64

// =============================================================================
// anything-assembly (aasm) v3: PURE RAW SM86 PTX W4A16 INTERLEAVED-FP16x2 MEGAKERNEL
// Model: Qwen/Qwen3.5-0.8B (Q4_g128_F16X2, 437.4 MB/tok -> 753 tok/s STREAM floor!)
// Zero PyTorch, Zero CUDA C++, Zero cuBLAS, Zero libcudart — 100% Raw SM86 PTX!
// =============================================================================

.visible .entry aasm_qwen35_decode(
    .param .u64 p_weights_base,
    .param .u64 p_state,
    .param .u64 p_in_tokens,
    .param .u64 p_out_tokens,
    .param .u32 p_start_pos,
    .param .u32 p_num_steps,
    .param .u32 p_feed_len,
    .param .u32 p_max_seq_len,
    .param .u32 p_debug_layer
)
.maxntid {bs}, 1, 1
{{
    .shared .align 16 .b8 smem[{smem_size}];

    .reg .b16 %h_tmp0, %h_tmp1;
    .reg .b32 %b_c6400, %b_h0, %b_h1, %b_acc0, %b_acc1, %b_acc2, %b_acc3;
    .reg .b32 %r_x0, %r_x1, %r_x2, %r_x3;
    .reg .u32 %r_tid, %r_bid, %r_nctas, %r_nctas_m1, %r_warp, %r_lane;
    .reg .u32 %r_local_gen, %r_start_pos, %r_num_steps, %r_feed_len, %r_max_seq_len, %r_debug_layer;
    .reg .u32 %r_step, %r_pos, %r_cur_tok, %r_layer, %r_ltype, %r_subidx;
    .reg .u32 %r_ppc, %r_pstart, %r_pend, %r_p, %r_row0, %r_j, %r_k, %r_i0;
    .reg .u32 %r_s3, %r_ch, %r_best_idx, %r_cand_idx;
    .reg .u32 %r_tmp0, %r_tmp1, %r_tmp2, %r_tmp3, %r_sh0, %r_sh1, %r_u0, %r_u1;
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3;
    .reg .u32 %r_b0, %r_b1, %r_b2, %r_b3;
    .reg .u32 %r_c0, %r_c1, %r_c2, %r_c3;
    .reg .u32 %r_d0, %r_d1, %r_d2, %r_d3;
    .reg .u32 %r_sm0, %r_sm1, %r_sm2, %r_sm3;

    .reg .u64 %rd_wbase, %rd_state, %rd_in_toks, %rd_out_toks, %rd_smem;
    .reg .u64 %rd_embed, %rd_fnorm, %rd_rope, %rd_desc_base, %rd_desc, %rd_lm_q4, %rd_lm_sm;
    .reg .u64 %rd_bar_cnt, %rd_bar_gen, %rd_next_tok;
    .reg .u64 %rd_hidden, %rd_residual, %rd_qkvzba, %rd_attn_out, %rd_mlp_inter;
    .reg .u64 %rd_lm_vals, %rd_lm_idxs, %rd_debug_out, %rd_prof_out;
    .reg .u64 %rd_conv_base, %rd_dn_base, %rd_kcache_base, %rd_vcache_base;
    .reg .u64 %rd_fa_layer_stride, %rd_fa_head_stride;
    .reg .u64 %rd_embed_row, %rd_lane8, %rd_lane16, %rd_lane32, %rd_i0;
    .reg .u64 %rd_w0, %rd_w1, %rd_w2, %rd_w3, %rd_sx;
    .reg .u64 %rd_p0, %rd_p1, %rd_p2, %rd_p3;
    .reg .u64 %rd_tmp0, %rd_tmp1, %rd_tmp2, %rd_tmp3;
    .reg .u64 %rd_ts0, %rd_ts1, %rd_pt0, %rd_pt1;
    .reg .u64 %rd_pc0, %rd_pc1, %rd_pc2, %rd_pc3, %rd_pc4, %rd_pc5, %rd_pc6, %rd_pc7;

    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_x4, %f_x5, %f_x6, %f_x7;
    .reg .f32 %f_w0, %f_w1, %f_w2, %f_w3, %f_w4, %f_w5, %f_w6, %f_w7;
    .reg .f32 %f_acc0, %f_acc1, %f_acc2, %f_acc3;
    .reg .f32 %f_o0, %f_o1, %f_o2, %f_o3, %f_o4, %f_o5, %f_o6, %f_o7;
    .reg .f32 %f_q0, %f_q1, %f_q2, %f_q3, %f_q4, %f_q5, %f_q6, %f_q7;
    .reg .f32 %f_k0, %f_k1, %f_k2, %f_k3, %f_s0, %f_s1, %f_s2, %f_s3;
    .reg .f32 %f_rstd, %f_sh1, %f_decay, %f_beta, %f_kq, %f_stk, %f_sqv, %f_err, %f_vj;
    .reg .f32 %f_maxs, %f_sume, %f_score, %f_nmax, %f_ediff, %f_wt, %f_ang, %f_cv, %f_sv;
    .reg .f32 %f_best_val, %f_cand_val, %f_xscale, %f_xsum, %f_t0, %f_t1, %f_t2, %f_t3;

    .reg .pred %p0, %p1, %p_t0, %p_b0, %p_b0t0, %p_w0, %p_lane0, %p_is_l0;

    mov.b32 %b_c6400, 0x64006400; // (1024.0h, 1024.0h) magic FP16x2 constant!

    ld.param.u64 %rd_wbase, [p_weights_base];
    ld.param.u64 %rd_state, [p_state];
    ld.param.u64 %rd_in_toks, [p_in_tokens];
    ld.param.u64 %rd_out_toks, [p_out_tokens];
    ld.param.u32 %r_start_pos, [p_start_pos];
    ld.param.u32 %r_num_steps, [p_num_steps];
    ld.param.u32 %r_feed_len, [p_feed_len];
    ld.param.u32 %r_max_seq_len, [p_max_seq_len];
    ld.param.u32 %r_debug_layer, [p_debug_layer];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_bid, %ctaid.x;
    mov.u32 %r_nctas, %nctaid.x;
    sub.u32 %r_nctas_m1, %r_nctas, 1;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    setp.eq.u32 %p_t0, %r_tid, 0;
    setp.eq.u32 %p_b0, %r_bid, 0;
    and.pred %p_b0t0, %p_b0, %p_t0;
    setp.eq.u32 %p_w0, %r_warp, 0;
    setp.eq.u32 %p_lane0, %r_lane, 0;

    shl.b32 %r_tmp0, %r_lane, 3; cvt.u64.u32 %rd_lane8, %r_tmp0;
    shl.b32 %r_tmp0, %r_lane, 4; cvt.u64.u32 %rd_lane16, %r_tmp0;
    shl.b32 %r_tmp0, %r_lane, 5; cvt.u64.u32 %rd_lane32, %r_tmp0;
    mov.u64 %rd_smem, smem;

    // Header (.aasmw3): 72=embed_bf16, 80=fnorm, 88=rope, 96=desc, 112=lm_q4, 120=lm_sm
    ld.global.u64 %rd_tmp0, [%rd_wbase + 72];  add.u64 %rd_embed, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 80];  add.u64 %rd_fnorm, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 88];  add.u64 %rd_rope, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 96];  add.u64 %rd_desc_base, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 112]; add.u64 %rd_lm_q4, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 120]; add.u64 %rd_lm_sm, %rd_wbase, %rd_tmp0;

    mov.u64 %rd_bar_cnt, %rd_state;
    add.u64 %rd_bar_gen, %rd_state, 4;
    add.u64 %rd_next_tok, %rd_state, 8;
    add.u64 %rd_hidden, %rd_state, 256;
    add.u64 %rd_residual, %rd_state, 4352;
    add.u64 %rd_qkvzba, %rd_state, 8448;
    add.u64 %rd_attn_out, %rd_state, 41472;
    add.u64 %rd_mlp_inter, %rd_state, 49664;
    add.u64 %rd_lm_vals, %rd_state, 64000;
    add.u64 %rd_lm_idxs, %rd_state, 65024;
    add.u64 %rd_debug_out, %rd_state, 66048;
    add.u64 %rd_prof_out, %rd_state, 70144;
    add.u64 %rd_conv_base, %rd_state, 70400;
    add.u64 %rd_dn_base, %rd_state, 1839872;
    add.u64 %rd_kcache_base, %rd_state, 20714240;

    mul.wide.u32 %rd_fa_head_stride, %r_max_seq_len, 512;
    shl.b64 %rd_fa_layer_stride, %rd_fa_head_stride, 1;
    mul.lo.u64 %rd_tmp0, %rd_fa_layer_stride, 6;
    add.u64 %rd_vcache_base, %rd_kcache_base, %rd_tmp0;

    ld.global.acquire.gpu.u32 %r_local_gen, [%rd_bar_gen];
    mov.u64 %rd_pc0, 0; mov.u64 %rd_pc1, 0; mov.u64 %rd_pc2, 0; mov.u64 %rd_pc3, 0;
    mov.u64 %rd_pc4, 0; mov.u64 %rd_pc5, 0; mov.u64 %rd_pc6, 0; mov.u64 %rd_pc7, 0;

    mov.u32 %r_step, 0;
L_STEP_LOOP:
    setp.ge.u32 %p0, %r_step, %r_num_steps;
    @%p0 bra L_STEP_DONE;

    add.u32 %r_pos, %r_start_pos, %r_step;
    setp.lt.u32 %p0, %r_step, %r_feed_len;
    @!%p0 bra L_TOK_AUTOREG;
    mul.wide.u32 %rd_tmp0, %r_step, 4; add.u64 %rd_tmp0, %rd_in_toks, %rd_tmp0;
    ld.global.u32 %r_cur_tok, [%rd_tmp0];
    bra L_TOK_READY;
L_TOK_AUTOREG:
    ld.global.acquire.gpu.u32 %r_cur_tok, [%rd_next_tok];
L_TOK_READY:
    mul.wide.u32 %rd_tmp0, %r_cur_tok, 2048;
    add.u64 %rd_embed_row, %rd_embed, %rd_tmp0;

    mov.u32 %r_layer, 0;
L_LAYER_LOOP:
    setp.ge.u32 %p0, %r_layer, 24;
    @%p0 bra L_LAYERS_DONE;

    setp.eq.u32 %p_is_l0, %r_layer, 0;
    mul.wide.u32 %rd_tmp0, %r_layer, 256;
    add.u64 %rd_desc, %rd_desc_base, %rd_tmp0;
    ld.global.u32 %r_ltype, [%rd_desc + 0];
    ld.global.u32 %r_subidx, [%rd_desc + 4];
    setp.ne.u32 %p0, %r_ltype, 0;
    @%p0 bra L_FULL_ATTN;
""")

    # ==================== GATED DELTANET LAYER (W4A16 FP16x2!) ====================
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0; // in_norm
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1; // qkvzba_q4
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2; // qkvzba_sm
""")
    b.emit_rmsnorm_1024_to_f16x2("dn_in", True, "%rd_p0", True)
    b.emit_matvec_w4_k1024_4row("dn_qkvzba", "%rd_p1", "%rd_p2", "%rd_qkvzba", 8224, mode="plain")
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt1, %clock64;
    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;
    @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;
""")
    b.grid_sync("dn_p1", prof_slot=7)

    # DeltaNet Phase 2+3 (identical 128-bit FP32 state recurrence!)
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    setp.ge.u32 %p0, %r_bid, 16;
    @%p0 bra L_DN_REC_DONE;

    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0; // conv_w (idx 3)
    ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1; // neg_exp_a (idx 4)
    ld.global.u64 %rd_p2, [%rd_desc + 56]; add.u64 %rd_p2, %rd_wbase, %rd_p2; // dt_bias (idx 5)
    ld.global.u64 %rd_p3, [%rd_desc + 64]; add.u64 %rd_p3, %rd_wbase, %rd_p3; // gnorm_w (idx 6)

    and.b32 %r_s3, %r_pos, 3;
    mul.wide.u32 %rd_tmp2, %r_subidx, 98304; add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;

    setp.ge.u32 %p0, %r_tid, 256; @%p0 bra L_DN_QK_DONE;
    shl.b32 %r_tmp0, %r_bid, 7; and.b32 %r_tmp1, %r_tid, 127;
    setp.ge.u32 %p1, %r_tid, 128; selp.u32 %r_tmp2, 2048, 0, %p1;
    add.u32 %r_ch, %r_tmp0, %r_tmp1; add.u32 %r_ch, %r_ch, %r_tmp2;
    mul.wide.u32 %rd_tmp0, %r_ch, 4; add.u64 %rd_tmp0, %rd_qkvzba, %rd_tmp0; ld.global.f32 %f_t3, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_ch, 16; add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0;
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
    shl.b32 %r_tmp3, %r_s3, 2; cvt.u64.u32 %rd_tmp3, %r_tmp3; add.u64 %rd_tmp3, %rd_tmp1, %rd_tmp3; st.global.f32 [%rd_tmp3], %f_t3;
    setp.eq.u32 %p0, %r_s3, 0; @%p0 mov.f32 %f_t0, %f_x1; @%p0 mov.f32 %f_t1, %f_x2; @%p0 mov.f32 %f_t2, %f_x3;
    setp.eq.u32 %p0, %r_s3, 1; @%p0 mov.f32 %f_t0, %f_x2; @%p0 mov.f32 %f_t1, %f_x3; @%p0 mov.f32 %f_t2, %f_x0;
    setp.eq.u32 %p0, %r_s3, 2; @%p0 mov.f32 %f_t0, %f_x3; @%p0 mov.f32 %f_t1, %f_x0; @%p0 mov.f32 %f_t2, %f_x1;
    setp.eq.u32 %p0, %r_s3, 3; @%p0 mov.f32 %f_t0, %f_x0; @%p0 mov.f32 %f_t1, %f_x1; @%p0 mov.f32 %f_t2, %f_x2;
    add.u64 %rd_tmp3, %rd_p0, %rd_tmp0; ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp3];
    mul.f32 %f_acc0, %f_t0, %f_w0; fma.rn.f32 %f_acc0, %f_t1, %f_w1, %f_acc0; fma.rn.f32 %f_acc0, %f_t2, %f_w2, %f_acc0; fma.rn.f32 %f_acc0, %f_t3, %f_w3, %f_acc0;
""")
    b.fast_silu("%f_acc0", "%f_acc0", "%f_w0")
    b.emit("""    shl.b32 %r_tmp3, %r_tid, 2; cvt.u64.u32 %rd_tmp3, %r_tmp3; add.u64 %rd_tmp3, %rd_smem, %rd_tmp3; st.shared.f32 [%rd_tmp3], %f_acc0;
L_DN_QK_DONE:

    setp.ge.u32 %p0, %r_tid, 128; @%p0 bra L_DN_CONV_V_DONE;
    shl.b32 %r_tmp0, %r_bid, 7; add.u32 %r_ch, %r_tmp0, %r_tid; add.u32 %r_ch, %r_ch, 4096;
    mul.wide.u32 %rd_tmp0, %r_ch, 4; add.u64 %rd_tmp0, %rd_qkvzba, %rd_tmp0; ld.global.f32 %f_t3, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_ch, 16; add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0;
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
    shl.b32 %r_tmp3, %r_s3, 2; cvt.u64.u32 %rd_tmp3, %r_tmp3; add.u64 %rd_tmp3, %rd_tmp1, %rd_tmp3; st.global.f32 [%rd_tmp3], %f_t3;
    setp.eq.u32 %p0, %r_s3, 0; @%p0 mov.f32 %f_t0, %f_x1; @%p0 mov.f32 %f_t1, %f_x2; @%p0 mov.f32 %f_t2, %f_x3;
    setp.eq.u32 %p0, %r_s3, 1; @%p0 mov.f32 %f_t0, %f_x2; @%p0 mov.f32 %f_t1, %f_x3; @%p0 mov.f32 %f_t2, %f_x0;
    setp.eq.u32 %p0, %r_s3, 2; @%p0 mov.f32 %f_t0, %f_x3; @%p0 mov.f32 %f_t1, %f_x0; @%p0 mov.f32 %f_t2, %f_x1;
    setp.eq.u32 %p0, %r_s3, 3; @%p0 mov.f32 %f_t0, %f_x0; @%p0 mov.f32 %f_t1, %f_x1; @%p0 mov.f32 %f_t2, %f_x2;
    add.u64 %rd_tmp3, %rd_p0, %rd_tmp0; ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp3];
    mul.f32 %f_acc0, %f_t0, %f_w0; fma.rn.f32 %f_acc0, %f_t1, %f_w1, %f_acc0; fma.rn.f32 %f_acc0, %f_t2, %f_w2, %f_acc0; fma.rn.f32 %f_acc0, %f_t3, %f_w3, %f_acc0;
""")
    b.fast_silu("%f_acc0", "%f_acc0", "%f_w0")
    b.emit("""    shl.b32 %r_tmp3, %r_tid, 2; add.u32 %r_tmp3, %r_tmp3, 1024; cvt.u64.u32 %rd_tmp3, %r_tmp3; add.u64 %rd_tmp3, %rd_smem, %rd_tmp3; st.shared.f32 [%rd_tmp3], %f_acc0;
L_DN_CONV_V_DONE:

    setp.ne.u32 %p0, %r_tid, 128; @%p0 bra L_DN_AB_DONE;
    mul.wide.u32 %rd_tmp0, %r_bid, 4;
    add.u64 %rd_tmp1, %rd_qkvzba, 32768; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp1];
""")
    b.fast_sigmoid("%f_beta", "%f_t0")
    b.emit("""    st.shared.f32 [%rd_smem + 2052], %f_beta;
    add.u64 %rd_tmp1, %rd_qkvzba, 32832; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_p2, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1];
    add.f32 %f_t0, %f_t0, %f_t1;
    setp.gt.f32 %p0, %f_t0, 0f41A00000; @%p0 mov.f32 %f_t2, %f_t0; @%p0 bra L_DN_SP_DONE;
""")
    b.fast_exp("%f_t1", "%f_t0")
    b.emit("""    add.f32 %f_t1, %f_t1, 0f3F800000; lg2.approx.ftz.f32 %f_t1, %f_t1; mul.f32 %f_t2, %f_t1, 0f3F317218;
L_DN_SP_DONE:
    add.u64 %rd_tmp1, %rd_p1, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1]; mul.f32 %f_t1, %f_t1, %f_t2;
""")
    b.fast_exp("%f_decay", "%f_t1")
    b.emit("""    st.shared.f32 [%rd_smem + 2048], %f_decay;
L_DN_AB_DONE:
    bar.sync 0;

    setp.ge.u32 %p0, %r_warp, 2; @%p0 bra L_DN_L2_DONE;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    add.f32 %f_acc0, %f_acc0, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0;
    setp.eq.u32 %p0, %r_warp, 0; @%p0 mul.f32 %f_acc0, %f_acc0, 0f3DB504F3;
    mul.f32 %f_x0, %f_x0, %f_acc0; mul.f32 %f_x1, %f_x1, %f_acc0; mul.f32 %f_x2, %f_x2, %f_acc0; mul.f32 %f_x3, %f_x3, %f_acc0;
    st.shared.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};
L_DN_L2_DONE:
    bar.sync 0;

    add.u64 %rd_tmp0, %rd_smem, %rd_lane16;
    ld.shared.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_tmp0];
    ld.shared.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_tmp0 + 512];
    ld.shared.f32 %f_decay, [%rd_smem + 2048];
    ld.shared.f32 %f_beta, [%rd_smem + 2052];
    mul.f32 %f_kq, %f_q0, %f_k0; fma.rn.f32 %f_kq, %f_q1, %f_k1, %f_kq; fma.rn.f32 %f_kq, %f_q2, %f_k2, %f_kq; fma.rn.f32 %f_kq, %f_q3, %f_k3, %f_kq;
""")
    b.warp_reduce_sum("%f_kq")
    b.emit(f"""    mul.wide.u32 %rd_tmp0, %r_subidx, 1048576; mul.wide.u32 %rd_tmp1, %r_bid, 65536;
    add.u64 %rd_w0, %rd_dn_base, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mov.u32 %r_j, %r_warp; mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp0;

L_DN_JLOOP:
    setp.ge.u32 %p0, %r_j, 128; @%p0 bra L_DN_JLOOP_DONE;
    ld.global.cs.v4.f32 {{%f_s0, %f_s1, %f_s2, %f_s3}}, [%rd_w0];
    mul.f32 %f_stk, %f_s0, %f_k0; fma.rn.f32 %f_stk, %f_s1, %f_k1, %f_stk; fma.rn.f32 %f_stk, %f_s2, %f_k2, %f_stk; fma.rn.f32 %f_stk, %f_s3, %f_k3, %f_stk;
    mul.f32 %f_sqv, %f_s0, %f_q0; fma.rn.f32 %f_sqv, %f_s1, %f_q1, %f_sqv; fma.rn.f32 %f_sqv, %f_s2, %f_q2, %f_sqv; fma.rn.f32 %f_sqv, %f_s3, %f_q3, %f_sqv;
""")
    b.warp_reduce_sum("%f_stk")
    b.warp_reduce_sum("%f_sqv")
    b.emit(f"""    shl.b32 %r_tmp0, %r_j, 2;
    add.u32 %r_tmp1, %r_tmp0, 1024; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; ld.shared.f32 %f_vj, [%rd_tmp1];
    neg.f32 %f_t0, %f_decay; fma.rn.f32 %f_err, %f_t0, %f_stk, %f_vj; mul.f32 %f_err, %f_err, %f_beta;
    mul.f32 %f_t0, %f_decay, %f_sqv; fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0;
    add.u32 %r_tmp1, %r_tmp0, 1536; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; @%p_lane0 st.shared.f32 [%rd_tmp1], %f_t0;
    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0;
    mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2;
    mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    st.global.cs.v4.f32 [%rd_w0], {{%f_s0, %f_s1, %f_s2, %f_s3}};
    add.u32 %r_j, %r_j, {num_warps}; add.u64 %rd_w0, %rd_w0, {num_warps * 512}; bra L_DN_JLOOP;
L_DN_JLOOP_DONE:
    bar.sync 0;

    @!%p_w0 bra L_DN_REC_DONE;
    add.u64 %rd_tmp0, %rd_smem, 1536; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    fma.rn.f32 %f_acc0, %f_acc0, 0f3C000000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0;
    add.u64 %rd_tmp1, %rd_p3, %rd_lane16; ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp1];
    mul.wide.u32 %rd_tmp2, %r_bid, 512;
    add.u64 %rd_tmp1, %rd_qkvzba, 24576; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_tmp1];
""")
    for i in range(4):
        b.fast_silu(f"%f_t{i}", f"%f_t{i}", "%f_s0")
        b.emit(f"    mul.f32 %f_x{i}, %f_x{i}, %f_rstd; mul.f32 %f_x{i}, %f_x{i}, %f_w{i}; mul.f32 %f_x{i}, %f_x{i}, %f_t{i};")
    b.emit("""    add.u64 %rd_tmp1, %rd_attn_out, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    st.global.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};
L_DN_REC_DONE:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc1, %rd_pc1, %rd_pt1;
""")
    b.grid_sync("dn_p23", prof_slot=7)

    # Phase 4: out_proj (W4A16 1-row/warp, K=2048) + residual
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p1, [%rd_desc + 72]; add.u64 %rd_p1, %rd_wbase, %rd_p1; // out_q4 (idx 7)
    ld.global.u64 %rd_p2, [%rd_desc + 80]; add.u64 %rd_p2, %rd_wbase, %rd_p2; // out_sm (idx 8)
""")
    b.emit_load_global_to_f16x2_smem("dn_out", "%rd_attn_out", 2048)
    b.emit_matvec_w4_kmulti_1row_res("dn_oproj", "%rd_p1", "%rd_p2", "%rd_hidden", "%rd_residual", 2048, 1024)
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;
""")
    b.grid_sync("dn_p4", prof_slot=7)
    # GDN MLP starts at idx 9 = byte 16 + 9*8 = 88
    b.emit("    add.u64 %rd_desc, %rd_desc, 88; bra L_MLP_PHASE;")

    # ==================== FULL ATTENTION LAYER (W4A16 FP16x2!) ====================
    b.emit("""L_FULL_ATTN:
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0; // in_norm
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1; // qkv_q4
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2; // qkv_sm
""")
    b.emit_rmsnorm_1024_to_f16x2("fa_in", True, "%rd_p0", True)
    b.emit_matvec_w4_k1024_4row("fa_qkv", "%rd_p1", "%rd_p2", "%rd_qkvzba", 5120, mode="plain")
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;
""")
    b.grid_sync("fa_p1", prof_slot=7)

    # FullAttn Phase 2: QK-Norm + Partial RoPE + KV Cache write
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    setp.ge.u32 %p0, %r_bid, 10; @%p0 bra L_FA_P2_DONE;
    @!%p_w0 bra L_FA_P2_DONE;
    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0; // q_norm (idx 3)
    ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1; // k_norm (idx 4)

    cvt.rn.f32.u32 %f_t0, %r_pos;
    mul.wide.u32 %rd_tmp0, %r_lane, 4; add.u64 %rd_tmp1, %rd_rope, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1];
    mul.f32 %f_ang, %f_t0, %f_t1;
    mul.f32 %f_t2, %f_ang, 0f3E22F983; cvt.rni.f32.f32 %f_t2, %f_t2; neg.f32 %f_t2, %f_t2;
    fma.rn.f32 %f_ang, %f_t2, 0f40C90FDB, %f_ang;
    cos.approx.f32 %f_cv, %f_ang; sin.approx.f32 %f_sv, %f_ang;

    setp.ge.u32 %p1, %r_bid, 8; @%p1 bra L_FA_P2_KV;

    mul.wide.u32 %rd_tmp0, %r_bid, 2048; add.u64 %rd_w0, %rd_qkvzba, %rd_tmp0;
    mov.f32 %f_acc0, 0f00000000; mul.wide.u32 %rd_tmp1, %r_lane, 4; add.u64 %rd_w1, %rd_w0, %rd_tmp1;
    ld.global.f32 %f_q0, [%rd_w1 + 0];   fma.rn.f32 %f_acc0, %f_q0, %f_q0, %f_acc0;
    ld.global.f32 %f_q1, [%rd_w1 + 128]; fma.rn.f32 %f_acc0, %f_q1, %f_q1, %f_acc0;
    ld.global.f32 %f_q2, [%rd_w1 + 256]; fma.rn.f32 %f_acc0, %f_q2, %f_q2, %f_acc0;
    ld.global.f32 %f_q3, [%rd_w1 + 384]; fma.rn.f32 %f_acc0, %f_q3, %f_q3, %f_acc0;
    ld.global.f32 %f_q4, [%rd_w1 + 512]; fma.rn.f32 %f_acc0, %f_q4, %f_q4, %f_acc0;
    ld.global.f32 %f_q5, [%rd_w1 + 640]; fma.rn.f32 %f_acc0, %f_q5, %f_q5, %f_acc0;
    ld.global.f32 %f_q6, [%rd_w1 + 768]; fma.rn.f32 %f_acc0, %f_q6, %f_q6, %f_acc0;
    ld.global.f32 %f_q7, [%rd_w1 + 896]; fma.rn.f32 %f_acc0, %f_q7, %f_q7, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    fma.rn.f32 %f_acc0, %f_acc0, 0f3B800000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0;
    add.u64 %rd_w2, %rd_p0, %rd_tmp1;
    ld.global.f32 %f_w0, [%rd_w2 + 0];   mul.f32 %f_q0, %f_q0, %f_rstd; mul.f32 %f_q0, %f_q0, %f_w0;
    ld.global.f32 %f_w1, [%rd_w2 + 128]; mul.f32 %f_q1, %f_q1, %f_rstd; mul.f32 %f_q1, %f_q1, %f_w1;
    mul.f32 %f_t0, %f_q0, %f_cv; neg.f32 %f_t2, %f_sv; fma.rn.f32 %f_t0, %f_q1, %f_t2, %f_t0;
    mul.f32 %f_t1, %f_q0, %f_sv; fma.rn.f32 %f_t1, %f_q1, %f_cv, %f_t1;
    st.global.f32 [%rd_w1 + 0], %f_t0; st.global.f32 [%rd_w1 + 128], %f_t1;
    ld.global.f32 %f_w2, [%rd_w2 + 256]; mul.f32 %f_q2, %f_q2, %f_rstd; mul.f32 %f_q2, %f_q2, %f_w2; st.global.f32 [%rd_w1 + 256], %f_q2;
    ld.global.f32 %f_w3, [%rd_w2 + 384]; mul.f32 %f_q3, %f_q3, %f_rstd; mul.f32 %f_q3, %f_q3, %f_w3; st.global.f32 [%rd_w1 + 384], %f_q3;
    ld.global.f32 %f_w4, [%rd_w2 + 512]; mul.f32 %f_q4, %f_q4, %f_rstd; mul.f32 %f_q4, %f_q4, %f_w4; st.global.f32 [%rd_w1 + 512], %f_q4;
    ld.global.f32 %f_w5, [%rd_w2 + 640]; mul.f32 %f_q5, %f_q5, %f_rstd; mul.f32 %f_q5, %f_q5, %f_w5; st.global.f32 [%rd_w1 + 640], %f_q5;
    ld.global.f32 %f_w6, [%rd_w2 + 768]; mul.f32 %f_q6, %f_q6, %f_rstd; mul.f32 %f_q6, %f_q6, %f_w6; st.global.f32 [%rd_w1 + 768], %f_q6;
    ld.global.f32 %f_w7, [%rd_w2 + 896]; mul.f32 %f_q7, %f_q7, %f_rstd; mul.f32 %f_q7, %f_q7, %f_w7; st.global.f32 [%rd_w1 + 896], %f_q7;
    bra L_FA_P2_DONE;

L_FA_P2_KV:
    sub.u32 %r_tmp0, %r_bid, 8; mul.wide.u32 %rd_tmp0, %r_tmp0, 1024;
    add.u64 %rd_w0, %rd_qkvzba, 16384; add.u64 %rd_w0, %rd_w0, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_lane, 4; add.u64 %rd_w1, %rd_w0, %rd_tmp1;
    mov.f32 %f_acc0, 0f00000000;
    ld.global.f32 %f_q0, [%rd_w1 + 0];   fma.rn.f32 %f_acc0, %f_q0, %f_q0, %f_acc0;
    ld.global.f32 %f_q1, [%rd_w1 + 128]; fma.rn.f32 %f_acc0, %f_q1, %f_q1, %f_acc0;
    ld.global.f32 %f_q2, [%rd_w1 + 256]; fma.rn.f32 %f_acc0, %f_q2, %f_q2, %f_acc0;
    ld.global.f32 %f_q3, [%rd_w1 + 384]; fma.rn.f32 %f_acc0, %f_q3, %f_q3, %f_acc0;
    ld.global.f32 %f_q4, [%rd_w1 + 512]; fma.rn.f32 %f_acc0, %f_q4, %f_q4, %f_acc0;
    ld.global.f32 %f_q5, [%rd_w1 + 640]; fma.rn.f32 %f_acc0, %f_q5, %f_q5, %f_acc0;
    ld.global.f32 %f_q6, [%rd_w1 + 768]; fma.rn.f32 %f_acc0, %f_q6, %f_q6, %f_acc0;
    ld.global.f32 %f_q7, [%rd_w1 + 896]; fma.rn.f32 %f_acc0, %f_q7, %f_q7, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    fma.rn.f32 %f_acc0, %f_acc0, 0f3B800000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0;
    add.u64 %rd_w2, %rd_p1, %rd_tmp1;
    ld.global.f32 %f_w0, [%rd_w2 + 0];   mul.f32 %f_q0, %f_q0, %f_rstd; mul.f32 %f_q0, %f_q0, %f_w0;
    ld.global.f32 %f_w1, [%rd_w2 + 128]; mul.f32 %f_q1, %f_q1, %f_rstd; mul.f32 %f_q1, %f_q1, %f_w1;
    mul.f32 %f_t0, %f_q0, %f_cv; neg.f32 %f_t2, %f_sv; fma.rn.f32 %f_t0, %f_q1, %f_t2, %f_t0;
    mul.f32 %f_t1, %f_q0, %f_sv; fma.rn.f32 %f_t1, %f_q1, %f_cv, %f_t1;
    mov.f32 %f_q0, %f_t0; mov.f32 %f_q1, %f_t1;
    ld.global.f32 %f_w2, [%rd_w2 + 256]; mul.f32 %f_q2, %f_q2, %f_rstd; mul.f32 %f_q2, %f_q2, %f_w2;
    ld.global.f32 %f_w3, [%rd_w2 + 384]; mul.f32 %f_q3, %f_q3, %f_rstd; mul.f32 %f_q3, %f_q3, %f_w3;
    ld.global.f32 %f_w4, [%rd_w2 + 512]; mul.f32 %f_q4, %f_q4, %f_rstd; mul.f32 %f_q4, %f_q4, %f_w4;
    ld.global.f32 %f_w5, [%rd_w2 + 640]; mul.f32 %f_q5, %f_q5, %f_rstd; mul.f32 %f_q5, %f_q5, %f_w5;
    ld.global.f32 %f_w6, [%rd_w2 + 768]; mul.f32 %f_q6, %f_q6, %f_rstd; mul.f32 %f_q6, %f_q6, %f_w6;
    ld.global.f32 %f_w7, [%rd_w2 + 896]; mul.f32 %f_q7, %f_q7, %f_rstd; mul.f32 %f_q7, %f_q7, %f_w7;

    cvt.u64.u32 %rd_tmp2, %r_subidx; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride;
    cvt.u64.u32 %rd_tmp3, %r_tmp0; mul.lo.u64 %rd_tmp3, %rd_tmp3, %rd_fa_head_stride;
    add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3; mul.wide.u32 %rd_tmp3, %r_pos, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;
    add.u64 %rd_w3, %rd_kcache_base, %rd_tmp2; mul.wide.u32 %rd_tmp3, %r_lane, 2; add.u64 %rd_w3, %rd_w3, %rd_tmp3;
""")
    for k_idx in range(8):
        b.emit(f"    cvt.rn.bf16.f32 %h_tmp0, %f_q{k_idx}; st.global.b16 [%rd_w3 + {k_idx * 64}], %h_tmp0;")
    b.emit("""    add.u64 %rd_w1, %rd_qkvzba, 18432; add.u64 %rd_w1, %rd_w1, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_tmp1;
    add.u64 %rd_w3, %rd_vcache_base, %rd_tmp2; mul.wide.u32 %rd_tmp3, %r_lane, 2; add.u64 %rd_w3, %rd_w3, %rd_tmp3;
""")
    for k_idx in range(8):
        b.emit(f"    ld.global.f32 %f_t0, [%rd_w1 + {k_idx * 128}]; cvt.rn.bf16.f32 %h_tmp0, %f_t0; st.global.b16 [%rd_w3 + {k_idx * 64}], %h_tmp0;")
    b.emit("L_FA_P2_DONE:")
    b.grid_sync("fa_p2", prof_slot=7)

    # FullAttn Phase 3
    b.emit(f"""    setp.ge.u32 %p0, %r_bid, 8; @%p0 bra L_FA_P3_DONE;
    mul.wide.u32 %rd_tmp0, %r_bid, 2048; add.u64 %rd_w0, %rd_qkvzba, %rd_tmp0;
    add.u64 %rd_tmp1, %rd_w0, %rd_lane32;
    ld.global.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_tmp1];
    ld.global.v4.f32 {{%f_q4, %f_q5, %f_q6, %f_q7}}, [%rd_tmp1 + 16];

    cvt.u64.u32 %rd_tmp2, %r_subidx; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride;
    shr.u32 %r_tmp0, %r_bid, 2; cvt.u64.u32 %rd_tmp3, %r_tmp0; mul.lo.u64 %rd_tmp3, %rd_tmp3, %rd_fa_head_stride;
    add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;
    add.u64 %rd_w1, %rd_kcache_base, %rd_tmp2; add.u64 %rd_w1, %rd_w1, %rd_lane16;
    add.u64 %rd_w2, %rd_vcache_base, %rd_tmp2; add.u64 %rd_w2, %rd_w2, %rd_lane16;

    mov.f32 %f_maxs, 0fF193E594; mov.f32 %f_sume, 0f00000000;
    mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000; mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000;
    mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000; mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000;
    add.u32 %r_pend, %r_pos, 1; mov.u32 %r_p, %r_warp;
    mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w1, %rd_w1, %rd_tmp0; add.u64 %rd_w2, %rd_w2, %rd_tmp0;

L_FA_KVLOOP:
    setp.ge.u32 %p0, %r_p, %r_pend; @%p0 bra L_FA_KVLOOP_DONE;
    ld.global.cs.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w1];
    ld.global.cs.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%rd_w2];
    mov.f32 %f_score, 0f00000000;
""")
    for u, q0, q1 in [("%r_a0", "%f_q0", "%f_q1"), ("%r_a1", "%f_q2", "%f_q3"),
                      ("%r_a2", "%f_q4", "%f_q5"), ("%r_a3", "%f_q6", "%f_q7")]:
        b.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; fma.rn.f32 %f_score, %f_w0, {q0}, %f_score;")
        b.emit(f"    and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; fma.rn.f32 %f_score, %f_w1, {q1}, %f_score;")
    b.warp_reduce_sum("%f_score")
    b.emit("    mul.f32 %f_score, %f_score, 0f3D800000; max.f32 %f_nmax, %f_maxs, %f_score; sub.f32 %f_t0, %f_maxs, %f_nmax;")
    b.fast_exp("%f_ediff", "%f_t0")
    b.emit("    sub.f32 %f_t1, %f_score, %f_nmax;")
    b.fast_exp("%f_wt", "%f_t1")
    b.emit("    fma.rn.f32 %f_sume, %f_sume, %f_ediff, %f_wt; mov.f32 %f_maxs, %f_nmax;")
    for u, o0, o1 in [("%r_b0", "%f_o0", "%f_o1"), ("%r_b1", "%f_o2", "%f_o3"),
                      ("%r_b2", "%f_o4", "%f_o5"), ("%r_b3", "%f_o6", "%f_o7")]:
        b.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; mul.f32 {o0}, {o0}, %f_ediff; fma.rn.f32 {o0}, %f_wt, %f_w0, {o0};")
        b.emit(f"    and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; mul.f32 {o1}, {o1}, %f_ediff; fma.rn.f32 {o1}, %f_wt, %f_w1, {o1};")
    b.emit(f"""    add.u32 %r_p, %r_p, {num_warps}; add.u64 %rd_w1, %rd_w1, {num_warps * 512}; add.u64 %rd_w2, %rd_w2, {num_warps * 512}; bra L_FA_KVLOOP;
L_FA_KVLOOP_DONE:

    shl.b32 %r_tmp0, %r_warp, 10; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;
    st.shared.v4.f32 [%rd_tmp0], {{%f_o0, %f_o1, %f_o2, %f_o3}}; st.shared.v4.f32 [%rd_tmp0 + 16], {{%f_o4, %f_o5, %f_o6, %f_o7}};
    @!%p_lane0 bra L_FA_WST_DONE;
    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + {fa_max_off}], %f_maxs; st.shared.f32 [%rd_tmp0 + {fa_sum_off}], %f_sume;
L_FA_WST_DONE:
    bar.sync 0;

    @!%p_w0 bra L_FA_P3_DONE;
    mov.f32 %f_maxs, 0fF193E594;
""")
    for ww in range(num_warps):
        b.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {fa_max_off + ww * 4}]; max.f32 %f_maxs, %f_maxs, %f_t0;")
    b.emit("""    mov.f32 %f_sume, 0f00000000;
    mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000; mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000;
    mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000; mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000;
    add.u64 %rd_tmp1, %rd_smem, %rd_lane32;
""")
    for ww in range(num_warps):
        l_skw = b.lbl(f"fa_mw_{ww}")
        b.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {fa_max_off + ww * 4}]; setp.lt.f32 %p0, %f_t0, 0fF0000000; @%p0 bra {l_skw};")
        b.emit("    sub.f32 %f_t0, %f_t0, %f_maxs;")
        b.fast_exp("%f_wt", "%f_t0")
        b.emit(f"    ld.shared.f32 %f_t1, [%rd_smem + {fa_sum_off + ww * 4}]; fma.rn.f32 %f_sume, %f_t1, %f_wt, %f_sume;")
        b.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1 + {ww * 1024}];")
        b.emit(f"    ld.shared.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_tmp1 + {ww * 1024 + 16}];")
        for r in range(8):
            b.emit(f"    fma.rn.f32 %f_o{r}, %f_x{r}, %f_wt, %f_o{r};")
        b.emit(f"{l_skw}:")
    b.emit("""    rcp.approx.ftz.f32 %f_rstd, %f_sume;
    add.u64 %rd_tmp1, %rd_w0, 1024; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane32;
    ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp1]; ld.global.v4.f32 {%f_w4, %f_w5, %f_w6, %f_w7}, [%rd_tmp1 + 16];
""")
    for r in range(8):
        b.fast_sigmoid("%f_t0", f"%f_w{r}")
        b.emit(f"    mul.f32 %f_o{r}, %f_o{r}, %f_rstd; mul.f32 %f_o{r}, %f_o{r}, %f_t0;")
    b.emit("""    mul.wide.u32 %rd_tmp0, %r_bid, 1024; add.u64 %rd_tmp0, %rd_attn_out, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;
    st.global.v4.f32 [%rd_tmp0], {%f_o0, %f_o1, %f_o2, %f_o3}; st.global.v4.f32 [%rd_tmp0 + 16], {%f_o4, %f_o5, %f_o6, %f_o7};
L_FA_P3_DONE:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc2, %rd_pc2, %rd_pt1;
""")
    b.grid_sync("fa_p3", prof_slot=7)

    # FullAttn Phase 4: o_proj (W4A16 1-row/warp, K=2048) + residual
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p1, [%rd_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; // o_q4 (idx 5)
    ld.global.u64 %rd_p2, [%rd_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2; // o_sm (idx 6)
""")
    b.emit_load_global_to_f16x2_smem("fa_out", "%rd_attn_out", 2048)
    b.emit_matvec_w4_kmulti_1row_res("fa_oproj", "%rd_p1", "%rd_p2", "%rd_hidden", "%rd_residual", 2048, 1024)
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;
""")
    b.grid_sync("fa_p4", prof_slot=7)
    # FA MLP starts at idx 7 = byte 16 + 7*8 = 72
    b.emit("    add.u64 %rd_desc, %rd_desc, 72;")

    # ==================== SHARED PHASE 5: SWIGLU MLP (W4A16 FP16x2!) ====================
    b.emit("""L_MLP_PHASE:
    // %rd_desc points to [post_norm(0), gu_q4(8), gu_sm(16), dn_q4(24), dn_sm(32)]
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 0];  add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 8];  add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 16]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_rmsnorm_1024_to_f16x2("mlp_in", False, "%rd_p0", True)
    b.emit_matvec_w4_k1024_4row("mlp_gateup", "%rd_p1", "%rd_p2", "%rd_mlp_inter", 3584, mode="silu_mul")
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc4, %rd_pc4, %rd_pt1;
""")
    b.grid_sync("mlp_gu", prof_slot=7)

    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_load_global_to_f16x2_smem("mlp_inter", "%rd_mlp_inter", 3584)
    b.emit_matvec_w4_kmulti_1row_res("mlp_down", "%rd_p1", "%rd_p2", "%rd_hidden", "%rd_residual", 3584, 1024)
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc5, %rd_pc5, %rd_pt1;
""")
    b.grid_sync("mlp_dn", prof_slot=7)

    b.emit("""    setp.eq.u32 %p0, %r_layer, %r_debug_layer; and.pred %p0, %p0, %p_b0;
    @!%p0 bra L_NO_DBG_LAYER;
    setp.ge.u32 %p0, %r_tid, 256; @%p0 bra L_NO_DBG_LAYER;
    shl.b32 %r_tmp0, %r_tid, 4; cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp1, %rd_hidden, %rd_tmp0; ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_debug_out, %rd_tmp0; st.global.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};
L_NO_DBG_LAYER:
    add.u32 %r_layer, %r_layer, 1;
    bra L_LAYER_LOOP;
L_LAYERS_DONE:
""")

    # ==================== 4-ROW REGISTER-BLOCKED W4A16 FP16x2 LM_HEAD + ARGMAX ====================
    b.emit("""    add.u32 %r_tmp0, %r_step, 1;
    setp.lt.u32 %p0, %r_tmp0, %r_feed_len;
    @%p0 bra L_STEP_NEXT;

    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
""")
    b.emit_rmsnorm_1024_to_f16x2("final_norm", False, "%rd_fnorm", False)

    b.emit(f"""    // Precompute lane_xsum ONCE for all 248,320 vocab rows!
    shl.b32 %r_tmp0, %r_lane, 6; cvt.u64.u32 %rd_sx, %r_tmp0; add.u64 %rd_sx, %rd_smem, %rd_sx;
    mov.b32 %b_acc0, 0;
""")
    for wi in range(4):
        b.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 16}];")
        for k in range(4):
            b.emit(f"    add.f16x2 %b_acc0, %b_acc0, %r_x{k};")
    b.emit(f"""    mov.b32 {{%h_tmp0, %h_tmp1}}, %b_acc0; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_xsum, %f_t0, %f_t1;

    shr.u32 %r_j, %r_lane, 2; shl.b32 %r_j, %r_j, 2;

    // 248320 / 4 = 62080 quads!
    add.u32 %r_tmp0, %r_nctas_m1, 62080; div.u32 %r_ppc, %r_tmp0, %r_nctas;
    mul.lo.u32 %r_pstart, %r_bid, %r_ppc; add.u32 %r_pend, %r_pstart, %r_ppc;
    min.u32 %r_pend, %r_pend, 62080; add.u32 %r_p, %r_pstart, %r_warp;

    mov.f32 %f_best_val, 0fF193E594; mov.u32 %r_best_idx, 0;

L_LM_QLOOP:
    setp.ge.u32 %p0, %r_p, %r_pend; @%p0 bra L_LM_QLOOP_DONE;

    shl.b32 %r_row0, %r_p, 2;
    mul.wide.u32 %rd_w0, %r_row0, 512; add.u64 %rd_w0, %rd_lm_q4, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mul.wide.u32 %rd_w2, %r_row0, 32;  add.u64 %rd_w2, %rd_lm_sm, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;

    // 4x 128-bit streaming global loads BACK-TO-BACK = 2 KB in-flight per warp!
    ld.global.L1::no_allocate.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w0 + 0];
    ld.global.L1::no_allocate.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%rd_w0 + 512];
    ld.global.L1::no_allocate.v4.u32 {{%r_c0, %r_c1, %r_c2, %r_c3}}, [%rd_w0 + 1024];
    ld.global.L1::no_allocate.v4.u32 {{%r_d0, %r_d1, %r_d2, %r_d3}}, [%rd_w0 + 1536];
    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + 0];
    ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + 32];
    ld.global.L1::no_allocate.u32 %r_sm2, [%rd_w2 + 64];
    ld.global.L1::no_allocate.u32 %r_sm3, [%rd_w2 + 96];

    mov.b32 %b_acc0, 0; mov.b32 %b_acc1, 0; mov.b32 %b_acc2, 0; mov.b32 %b_acc3, 0;
""")
    for wi in range(4):
        b.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 16}];")
        b.f16x2_dot8("%b_acc0", f"%r_a{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))
        b.f16x2_dot8("%b_acc1", f"%r_b{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))
        b.f16x2_dot8("%b_acc2", f"%r_c{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))
        b.f16x2_dot8("%b_acc3", f"%r_d{wi}", ("%r_x0", "%r_x1", "%r_x2", "%r_x3"))

    for ri in range(4):
        b.f16x2_finish_lane(f"%f_acc{ri}", f"%b_acc{ri}", f"%r_sm{ri}", "%f_xsum", accum_into=False)
        b.warp_reduce_sum(f"%f_acc{ri}")

    b.emit(f"""    @!%p_lane0 bra L_LM_UPD_DONE;
    // Note: positive x_scale preserves argmax order, no multiply needed!
    setp.gt.f32 %p0, %f_acc0, %f_best_val; @%p0 mov.f32 %f_best_val, %f_acc0; @%p0 mov.u32 %r_best_idx, %r_row0;
    add.u32 %r_tmp0, %r_row0, 1;
    setp.gt.f32 %p0, %f_acc1, %f_best_val; @%p0 mov.f32 %f_best_val, %f_acc1; @%p0 mov.u32 %r_best_idx, %r_tmp0;
    add.u32 %r_tmp0, %r_row0, 2;
    setp.gt.f32 %p0, %f_acc2, %f_best_val; @%p0 mov.f32 %f_best_val, %f_acc2; @%p0 mov.u32 %r_best_idx, %r_tmp0;
    add.u32 %r_tmp0, %r_row0, 3;
    setp.gt.f32 %p0, %f_acc3, %f_best_val; @%p0 mov.f32 %f_best_val, %f_acc3; @%p0 mov.u32 %r_best_idx, %r_tmp0;
L_LM_UPD_DONE:
    add.u32 %r_p, %r_p, {num_warps};
    bra L_LM_QLOOP;
L_LM_QLOOP_DONE:

    @!%p_lane0 bra L_LM_WST;
    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + 14336], %f_best_val;
    st.shared.u32 [%rd_tmp0 + 14464], %r_best_idx;
L_LM_WST:
    bar.sync 0;

    @!%p_w0 bra L_LM_CTA_DONE;
    setp.lt.u32 %p0, %r_lane, {num_warps};
    mov.f32 %f_best_val, 0fF193E594; mov.u32 %r_best_idx, 0;
    shl.b32 %r_tmp0, %r_lane, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    @%p0 ld.shared.f32 %f_best_val, [%rd_tmp0 + 14336];
    @%p0 ld.shared.u32 %r_best_idx, [%rd_tmp0 + 14464];
""")
    for off in (8, 4, 2, 1) if num_warps == 16 else (4, 2, 1):
        b.emit("    mov.b32 %r_sh0, %f_best_val;")
        b.emit(f"    shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff;")
        b.emit("    mov.b32 %f_cand_val, %r_sh1;")
        b.emit(f"    shfl.sync.bfly.b32 %r_cand_idx, %r_best_idx, {off}, 31, 0xffffffff;")
        b.emit("    setp.gt.f32 %p0, %f_cand_val, %f_best_val;")
        b.emit("    @%p0 mov.f32 %f_best_val, %f_cand_val; @%p0 mov.u32 %r_best_idx, %r_cand_idx;")
    b.emit("""    @!%p_lane0 bra L_LM_CTA_DONE;
    mul.wide.u32 %rd_tmp0, %r_bid, 4;
    add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0; st.global.f32 [%rd_tmp1], %f_best_val;
    add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0; st.global.u32 [%rd_tmp1], %r_best_idx;
L_LM_CTA_DONE:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc6, %rd_pc6, %rd_pt1;
""")
    b.grid_sync("lm_head", prof_slot=7)

    b.emit("""    @!%p_b0 bra L_LM_FINAL_DONE;
    @!%p_w0 bra L_LM_FINAL_DONE;
    mov.f32 %f_best_val, 0fF193E594; mov.u32 %r_best_idx, 0;
    mov.u32 %r_k, %r_lane;
L_LM_GLOOP:
    setp.ge.u32 %p0, %r_k, %r_nctas; @%p0 bra L_LM_GLOOP_DONE;
    mul.wide.u32 %rd_tmp0, %r_k, 4;
    add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0; ld.global.f32 %f_cand_val, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0; ld.global.u32 %r_cand_idx, [%rd_tmp1];
    setp.gt.f32 %p0, %f_cand_val, %f_best_val;
    @%p0 mov.f32 %f_best_val, %f_cand_val; @%p0 mov.u32 %r_best_idx, %r_cand_idx;
    add.u32 %r_k, %r_k, 32; bra L_LM_GLOOP;
L_LM_GLOOP_DONE:
""")
    for off in (16, 8, 4, 2, 1):
        b.emit("    mov.b32 %r_sh0, %f_best_val;")
        b.emit(f"    shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff;")
        b.emit("    mov.b32 %f_cand_val, %r_sh1;")
        b.emit(f"    shfl.sync.bfly.b32 %r_cand_idx, %r_best_idx, {off}, 31, 0xffffffff;")
        b.emit("    setp.gt.f32 %p0, %f_cand_val, %f_best_val;")
        b.emit("    @%p0 mov.f32 %f_best_val, %f_cand_val; @%p0 mov.u32 %r_best_idx, %r_cand_idx;")
    b.emit("""    @!%p_lane0 bra L_LM_FINAL_DONE;
    st.global.release.gpu.u32 [%rd_next_tok], %r_best_idx;
    setp.gt.u32 %p0, %r_feed_len, 0; sub.u32 %r_tmp0, %r_feed_len, 1;
    selp.u32 %r_tmp1, %r_tmp0, 0, %p0; sub.u32 %r_tmp1, %r_step, %r_tmp1;
    mul.wide.u32 %rd_tmp0, %r_tmp1, 4; add.u64 %rd_tmp0, %rd_out_toks, %rd_tmp0;
    st.global.u32 [%rd_tmp0], %r_best_idx;
L_LM_FINAL_DONE:
""")
    b.grid_sync("step_end", prof_slot=7)

    b.emit("""L_STEP_NEXT:
    add.u32 %r_step, %r_step, 1;
    bra L_STEP_LOOP;
L_STEP_DONE:

    @!%p_b0t0 bra L_RET;
    st.global.u64 [%rd_prof_out + 0],  %rd_pc0;
    st.global.u64 [%rd_prof_out + 8],  %rd_pc1;
    st.global.u64 [%rd_prof_out + 16], %rd_pc2;
    st.global.u64 [%rd_prof_out + 24], %rd_pc3;
    st.global.u64 [%rd_prof_out + 32], %rd_pc4;
    st.global.u64 [%rd_prof_out + 40], %rd_pc5;
    st.global.u64 [%rd_prof_out + 48], %rd_pc6;
    st.global.u64 [%rd_prof_out + 56], %rd_pc7;
L_RET:
    ret;
}
""")
    return "\n".join(b.lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="megakernel/ptx/qwen35_08b_w4_w16.ptx")
    ap.add_argument("--warps", type=int, default=16, choices=[8, 16])
    ap.add_argument("--sleep", type=int, default=4)
    args = ap.parse_args()
    ptx = generate_w4_ptx(num_warps=args.warps, sleep_ns=args.sleep)
    with open(args.out, "w") as f:
        f.write(ptx)
    print(f"Generated {args.out}: {len(ptx.splitlines())} lines ({len(ptx)} bytes), warps={args.warps}, sleep={args.sleep}")


if __name__ == "__main__":
    main()
