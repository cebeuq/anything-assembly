#!/usr/bin/env python3
"""Generate 100% pure raw SM86 PTX 8.0 for aasm v5:
ZERO-NCCL BARE-METAL MULTI-GPU ASSEMBLY FEDERATION (TP=2 across 2x RTX 3060s = 659 GB/s GDDR6!).

  - ZERO NCCL, ZERO PyTorch, ZERO CUDA C++, ZERO cuBLAS, ZERO libcudart, ZERO CPU round-trips!
  - Exact zero-communication head/channel partitioning (8 GDN heads/GPU, 4 Q + 1 KV head/GPU,
    1792 MLP GateUp pairs/GPU, 124,160 vocab rows/GPU -> 218.5 MB/tok/GPU!).
  - Lock-free PCIe Zero-Copy Pinned-Host FP16 AllReduce + Argmax Exchange directly inside
    pure SM86 PTX using st.global.wt + fence.acq_rel.sys + .release.sys/.acquire.sys + ld.global.cv!
  - 4 ping-pong mailbox slots -> 100% mathematically race-free across both GPUs!
"""

import argparse


class PtxTp2Builder:
    S_RED = 14336
    S_RED2 = 14400
    S_IDX = 14464
    S_XSCALE = 14592
    S_INVSCALE = 14596

    def __init__(self, sleep_ns: int = 0):
        self.lines = []
        self.lbl_id = 0
        self.num_warps = 16
        self.block_size = 512
        self.sleep_ns = sleep_ns

    def emit(self, s=""):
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
            self.emit("    @%p_b0t0 mov.u64 %rd_ts1, %clock64; @%p_b0t0 sub.u64 %rd_ts1, %rd_ts1, %rd_ts0;")
            self.emit(f"    @%p_b0t0 add.u64 %rd_pc{prof_slot}, %rd_pc{prof_slot}, %rd_ts1;")
        self.emit("    bar.sync 0;")

    def sys_allreduce_add_res(self, tag: str):
        """ZERO-NCCL Lock-Free PCIe Pinned-Host FP16 AllReduce + Residual Add (CTA 0 only)!
        4 ping-pong slots in p_mailbox (stride 4096 B: rank0 at +0, rank1 at +2048).
        Flags at p_mailbox + 16384 (rank0 +0, rank1 +64).
        Reads local partial from g_hidden[0..1023], exchanges FP16 over PCIe, adds local + peer + g_residual -> g_hidden!"""
        l_skip = self.lbl(f"ar_sk_{tag}")
        l_spin = self.lbl(f"ar_sp_{tag}")
        l_nt0 = self.lbl(f"ar_nt0_{tag}")
        self.emit(f"    // --- ZERO-NCCL sys_allreduce_add_res({tag}) ---")
        self.emit("    @%p_b0t0 mov.u64 %rd_ts0, %clock64;")
        self.emit(f"    @!%p_b0 bra {l_skip};")
        # 512 threads -> 2 floats/thread -> 1 f16x2 u32!
        self.emit("    shl.b32 %r_i0, %r_tid, 3; cvt.u64.u32 %rd_i0, %r_i0;")
        self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_tmp0];")
        self.emit("    cvt.rn.f16x2.f32 %b_w0, %f_x1, %f_x0;")
        # slot = sys_gen & 3 -> slot_base = rd_mailbox + slot*4096
        self.emit("    and.b32 %r_tmp0, %r_sys_gen, 3; shl.b32 %r_tmp0, %r_tmp0, 12; cvt.u64.u32 %rd_w0, %r_tmp0; add.u64 %rd_w0, %rd_mailbox, %rd_w0;")
        self.emit("    shl.b32 %r_tmp1, %r_tid, 2; cvt.u64.u32 %rd_tmp1, %r_tmp1;")
        self.emit("    add.u64 %rd_w1, %rd_w0, %rd_my_mb_off; add.u64 %rd_w1, %rd_w1, %rd_tmp1;")
        self.emit("    st.global.wt.u32 [%rd_w1], %b_w0;")
        self.emit("    bar.sync 0;")
        self.emit(f"    @!%p_t0 bra {l_nt0};")
        self.emit("    fence.acq_rel.sys;")
        self.emit("    add.u32 %r_sys_gen, %r_sys_gen, 1;")
        self.emit("    st.global.release.sys.u32 [%rd_my_flag], %r_sys_gen;")
        self.emit(f"{l_spin}:")
        self.emit("    ld.global.acquire.sys.u32 %r_tmp0, [%rd_peer_flag];")
        self.emit("    setp.lt.u32 %p0, %r_tmp0, %r_sys_gen;")
        self.emit(f"    @%p0 bra {l_spin};")
        self.emit(f"{l_nt0}:")
        self.emit("    bar.sync 0;")
        # All 512 threads of CTA 0 read peer FP16x2 with .cv (bypass stale cache!), add local + peer + residual!
        self.emit("    add.u64 %rd_w2, %rd_w0, %rd_peer_mb_off; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
        self.emit("    ld.global.cv.u32 %b_w1, [%rd_w2];")
        self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %b_w1; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
        self.emit("    add.u64 %rd_tmp2, %rd_residual, %rd_i0; ld.global.v2.f32 {%f_t0, %f_t1}, [%rd_tmp2];")
        self.emit("    add.f32 %f_x0, %f_x0, %f_w0; add.f32 %f_x0, %f_x0, %f_t0;")
        self.emit("    add.f32 %f_x1, %f_x1, %f_w1; add.f32 %f_x1, %f_x1, %f_t1;")
        self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0; st.global.v2.f32 [%rd_tmp0], {%f_x0, %f_x1};")
        self.emit(f"{l_skip}:")
        self.emit("    @!%p_b0t0 add.u32 %r_sys_gen, %r_sys_gen, 1;")  # keep r_sys_gen uniform across all threads!
        self.emit("    @%p_b0t0 mov.u64 %rd_ts1, %clock64; @%p_b0t0 sub.u64 %rd_ts1, %rd_ts1, %rd_ts0; @%p_b0t0 add.u64 %rd_pc2, %rd_pc2, %rd_ts1;")
        self.grid_sync(f"ar_{tag}", prof_slot=7)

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

    def unpack_w_word(self, w_u32: str):
        self.emit(f"    lop3.b32 %b_w0, {w_u32}, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w0, %b_w0, %b_c6400;")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 4;  lop3.b32 %b_w1, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w1, %b_w1, %b_c6400;")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 8;  lop3.b32 %b_w2, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w2, %b_w2, %b_c6400;")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 12; lop3.b32 %b_w3, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 %b_w3, %b_w3, %b_c6400;")

    def emit_rmsnorm_1024_f16x2(self, tag: str, src_is_bf16_cond: bool, norm_w_ptr: str, save_residual: bool):
        """RMSNorm 1024 -> ZERO-CONFLICT swizzled FP16x2 in smem[0..2047]!"""
        self.emit(f"    // --- rmsnorm_1024_f16x2({tag}) ---")
        self.emit("    shl.b32 %r_i0, %r_tid, 3; cvt.u64.u32 %rd_i0, %r_i0;")
        if src_is_bf16_cond:
            l_fp32 = self.lbl(f"rn_fp_{tag}")
            l_ld = self.lbl(f"rn_ld_{tag}")
            self.emit(f"    @!%p_is_l0 bra {l_fp32};")
            self.emit("    shl.b32 %r_tmp0, %r_tid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_embed_row, %rd_tmp0;")
            self.emit("    ld.global.u32 %r_a0, [%rd_tmp0]; shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1;")
            self.emit(f"    bra {l_ld};")
            self.emit(f"{l_fp32}:")
            self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_tmp0];")
            self.emit(f"{l_ld}:")
        else:
            self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_tmp0];")
        if save_residual:
            l_nr = self.lbl(f"rn_nr_{tag}")
            self.emit(f"    @!%p_b0 bra {l_nr};")
            self.emit("    add.u64 %rd_tmp0, %rd_residual, %rd_i0; st.global.v2.f32 [%rd_tmp0], {%f_x0, %f_x1};")
            self.emit(f"{l_nr}:")
        self.emit("    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0;")
        self.warp_reduce_sum("%f_acc0")
        l_w1 = self.lbl(f"rw1_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_w1}; shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_w1}: bar.sync 0;")
        l_w0 = self.lbl(f"rw0_{tag}")
        self.emit(f"    @!%p_w0 bra {l_w0}; setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_acc0, 0f00000000;")
        self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_sum("%f_acc0")
        self.emit(f"    fma.rn.f32 %f_acc0, %f_acc0, 0f3A800000, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_RED}], %f_acc0;")
        self.emit(f"{l_w0}: bar.sync 0;")
        self.emit(f"    ld.shared.f32 %f_rstd, [%rd_smem + {self.S_RED}]; add.u64 %rd_tmp0, {norm_w_ptr}, %rd_i0; ld.global.v2.f32 {{%f_w0, %f_w1}}, [%rd_tmp0];")
        self.emit("    mul.f32 %f_w0, %f_w0, %f_rstd; mul.f32 %f_x0, %f_x0, %f_w0; mul.f32 %f_w1, %f_w1, %f_rstd; mul.f32 %f_x1, %f_x1, %f_w1;")
        self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_acc0, %f_t0, %f_t1;")
        self.warp_reduce_max("%f_acc0")
        l_m1 = self.lbl(f"rm1_{tag}")
        l_m2 = self.lbl(f"rm2_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_m1}; shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_m1}: bar.sync 0;")
        self.emit(f"    @!%p_w0 bra {l_m2}; setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_acc0, 0f38D1B717;")
        self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_max("%f_acc0")
        self.emit(f"    max.f32 %f_acc0, %f_acc0, 0f38D1B717; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_XSCALE}], %f_acc0; rcp.approx.ftz.f32 %f_acc0, %f_acc0; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_INVSCALE}], %f_acc0;")
        self.emit(f"{l_m2}: bar.sync 0;")
        self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {self.S_INVSCALE}]; mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; cvt.rn.f16x2.f32 %b_w0, %f_x1, %f_x0;")
        # ZERO-CONFLICT SWIZZLE: wi*512 + lane*16 + sub*4
        self.emit("    shr.u32 %r_tmp0, %r_tid, 4; shl.b32 %r_tmp0, %r_tmp0, 4; and.b32 %r_tmp1, %r_tid, 12; shl.b32 %r_tmp1, %r_tmp1, 7; and.b32 %r_tmp2, %r_tid, 3; shl.b32 %r_tmp2, %r_tmp2, 2;")
        self.emit("    or.b32 %r_tmp0, %r_tmp0, %r_tmp1; or.b32 %r_tmp0, %r_tmp0, %r_tmp2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.u32 [%rd_tmp0], %b_w0;")
        self.emit("    bar.sync 0;")

    def emit_load_1024_to_f16x2_swizzled(self, tag: str, src_ptr: str):
        """Load 1024 FP32 (attn_out for TP=2 out_proj/o_proj!) -> ZERO-CONFLICT swizzled FP16x2 in smem[0..2047]!"""
        self.emit(f"    // --- load_1024_f16x2({tag}) ---")
        self.emit(f"    shl.b32 %r_i0, %r_tid, 3; cvt.u64.u32 %rd_i0, %r_i0; add.u64 %rd_tmp0, {src_ptr}, %rd_i0; ld.global.v2.f32 {{%f_x0, %f_x1}}, [%rd_tmp0];")
        self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_acc0, %f_t0, %f_t1;")
        self.warp_reduce_max("%f_acc0")
        l_m1 = self.lbl(f"l1m1_{tag}")
        l_m2 = self.lbl(f"l1m2_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_m1}; shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_m1}: bar.sync 0;")
        self.emit(f"    @!%p_w0 bra {l_m2}; setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_acc0, 0f38D1B717;")
        self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_max("%f_acc0")
        self.emit(f"    max.f32 %f_acc0, %f_acc0, 0f38D1B717; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_XSCALE}], %f_acc0; rcp.approx.ftz.f32 %f_acc0, %f_acc0; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_INVSCALE}], %f_acc0;")
        self.emit(f"{l_m2}: bar.sync 0;")
        self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {self.S_INVSCALE}]; mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; cvt.rn.f16x2.f32 %b_w0, %f_x1, %f_x0;")
        self.emit("    shr.u32 %r_tmp0, %r_tid, 4; shl.b32 %r_tmp0, %r_tmp0, 4; and.b32 %r_tmp1, %r_tid, 12; shl.b32 %r_tmp1, %r_tmp1, 7; and.b32 %r_tmp2, %r_tid, 3; shl.b32 %r_tmp2, %r_tmp2, 2;")
        self.emit("    or.b32 %r_tmp0, %r_tmp0, %r_tmp1; or.b32 %r_tmp0, %r_tmp0, %r_tmp2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.u32 [%rd_tmp0], %b_w0;")
        self.emit("    bar.sync 0;")

    def emit_load_1792_to_f16x2_linear(self, tag: str, src_ptr: str):
        """Load 1792 FP32 (TP=2 MLP intermediate, 448 v4 loads in 1 pass!) -> LINEAR FP16x2 in smem[0..3583].
        For K=1792 (7 chunks x 256 elems), lane l reads smem[ci*512 + l*16] -> ALREADY ZERO BANK CONFLICTS!"""
        self.emit(f"    // --- load_1792_f16x2({tag}) ---")
        l_sk1 = self.lbl(f"l17_1_{tag}")
        self.emit("    mov.f32 %f_acc0, 0f38D1B717;")
        self.emit(f"    setp.ge.u32 %p0, %r_tid, 448; @%p0 bra {l_sk1};")
        self.emit(f"    shl.b32 %r_i0, %r_tid, 4; cvt.u64.u32 %rd_i0, %r_i0; add.u64 %rd_tmp0, {src_ptr}, %rd_i0; ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp0];")
        self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_acc0, %f_t0, %f_t1;")
        self.emit("    abs.f32 %f_t0, %f_x2; abs.f32 %f_t1, %f_x3; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
        self.emit(f"{l_sk1}:")
        self.warp_reduce_max("%f_acc0")
        l_m1 = self.lbl(f"l17m1_{tag}")
        l_m2 = self.lbl(f"l17m2_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_m1}; shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_m1}: bar.sync 0;")
        self.emit(f"    @!%p_w0 bra {l_m2}; setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_acc0, 0f38D1B717;")
        self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_max("%f_acc0")
        self.emit(f"    max.f32 %f_acc0, %f_acc0, 0f38D1B717; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_XSCALE}], %f_acc0; rcp.approx.ftz.f32 %f_acc0, %f_acc0; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_INVSCALE}], %f_acc0;")
        self.emit(f"{l_m2}: bar.sync 0;")
        l_sk2 = self.lbl(f"l17_2_{tag}")
        self.emit(f"    setp.ge.u32 %p0, %r_tid, 448; @%p0 bra {l_sk2};")
        self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {self.S_INVSCALE}];")
        self.emit("    mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; mul.f32 %f_x2, %f_x2, %f_t0; mul.f32 %f_x3, %f_x3, %f_t0;")
        self.emit("    cvt.rn.f16x2.f32 %b_w0, %f_x1, %f_x0; cvt.rn.f16x2.f32 %b_w1, %f_x3, %f_x2;")
        self.emit("    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.v2.u32 [%rd_tmp0], {%b_w0, %b_w1};")
        self.emit(f"{l_sk2}: bar.sync 0;")

    def emit_matvec_w4_k1024(self, tag: str, q4_ptr: str, sm_ptr: str, out_ptr: str, out_dim: int, mode: str = "plain", rows_per_warp: int = 4):
        """ZERO-CONFLICT W4A16 GEMV for K=1024 (4-row for QKV/GateUp, 2-row for 1024-row out_proj/o_proj -> 512 pairs across 448 warps!)."""
        self.emit(f"    // --- matvec_w4_k1024({tag}, N={out_dim}, mode={mode}, rpw={rows_per_warp}) ---")
        self.emit(f"    ld.shared.f32 %f_xscale, [%rd_smem + {self.S_XSCALE}];")
        self.emit("    add.u64 %rd_sx, %rd_smem, %rd_lane16; mov.b32 %b_acc0, 0;")
        for wi in range(4):
            self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 512}];")
            for k in range(4):
                self.emit(f"    add.f16x2 %b_acc0, %b_acc0, %r_x{k};")
        self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %b_acc0; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_xsum, %f_t0, %f_t1;")
        self.emit("    shr.u32 %r_j, %r_lane, 2; shl.b32 %r_j, %r_j, 2;")
        self.emit(f"    mul.lo.u32 %r_tmp0, %r_bid, {self.num_warps}; add.u32 %r_p, %r_tmp0, %r_warp; mul.lo.u32 %r_ppc, %r_nctas, {self.num_warps};")

        if rows_per_warp == 4:
            num_it = (out_dim // 2) if mode == "silu_mul" else (out_dim // 4)
            l_lp = self.lbl(f"mv4_{tag}")
            l_dn = self.lbl(f"mv4d_{tag}")
            self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, {num_it}; @%p0 bra {l_dn};")
            self.emit("    shl.b32 %r_row0, %r_p, 2;")
            self.emit(f"    mul.wide.u32 %rd_w0, %r_row0, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit(f"    mul.wide.u32 %rd_w2, %r_row0, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_c0, %r_c1, %r_c2, %r_c3}, [%rd_w0 + 1024];")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_d0, %r_d1, %r_d2, %r_d3}, [%rd_w0 + 1536];")
            self.emit("    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + 0]; ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + 32];")
            self.emit("    ld.global.L1::no_allocate.u32 %r_sm2, [%rd_w2 + 64]; ld.global.L1::no_allocate.u32 %r_sm3, [%rd_w2 + 96];")
            self.emit("    mov.b32 %b_acc0, 0; mov.b32 %b_acc1, 0; mov.b32 %b_acc2, 0; mov.b32 %b_acc3, 0;")
            for wi in range(4):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 512}];")
                for ri, ar in enumerate(["%r_a", "%r_b", "%r_c", "%r_d"]):
                    self.unpack_w_word(f"{ar}{wi}")
                    self.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w0, %r_x0, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w1, %r_x1, %b_acc{ri};")
                    self.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w2, %r_x2, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w3, %r_x3, %b_acc{ri};")
            for ri in range(4):
                self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %b_acc{ri}; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_t0, %f_t0, %f_t1;")
                self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %r_sm{ri}; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
                self.emit(f"    mul.f32 %f_acc{ri}, %f_t0, %f_w0; fma.rn.f32 %f_acc{ri}, %f_xsum, %f_w1, %f_acc{ri};")
                self.warp_reduce_sum(f"%f_acc{ri}")
            l_ns = self.lbl(f"mv4ns_{tag}")
            self.emit(f"    @!%p_lane0 bra {l_ns};")
            for ri in range(4):
                self.emit(f"    mul.f32 %f_acc{ri}, %f_acc{ri}, %f_xscale;")
            if mode == "plain":
                self.emit(f"    mul.wide.u32 %rd_tmp0, %r_row0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0; st.global.v4.f32 [%rd_tmp0], {{%f_acc0, %f_acc1, %f_acc2, %f_acc3}};")
            else:
                self.fast_silu("%f_acc0", "%f_acc0", "%f_w0")
                self.emit("    mul.f32 %f_acc0, %f_acc0, %f_acc1;")
                self.fast_silu("%f_acc2", "%f_acc2", "%f_w0")
                self.emit("    mul.f32 %f_acc2, %f_acc2, %f_acc3;")
                self.emit(f"    shl.b32 %r_tmp0, %r_p, 1; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0; st.global.v2.f32 [%rd_tmp0], {{%f_acc0, %f_acc2}};")
            self.emit(f"{l_ns}: add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
            self.emit(f"{l_dn}:")
        else:
            # 2-row blocking (perfect for 1024-row out_proj / o_proj -> 512 pairs across 448 warps!)
            num_it = out_dim // 2
            l_lp = self.lbl(f"mv2_{tag}")
            l_dn = self.lbl(f"mv2d_{tag}")
            self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, {num_it}; @%p0 bra {l_dn};")
            self.emit("    shl.b32 %r_row0, %r_p, 1;")
            self.emit(f"    mul.wide.u32 %rd_w0, %r_row0, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit(f"    mul.wide.u32 %rd_w2, %r_row0, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
            self.emit("    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + 0]; ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + 32];")
            self.emit("    mov.b32 %b_acc0, 0; mov.b32 %b_acc1, 0;")
            for wi in range(4):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 512}];")
                for ri, ar in enumerate(["%r_a", "%r_b"]):
                    self.unpack_w_word(f"{ar}{wi}")
                    self.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w0, %r_x0, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w1, %r_x1, %b_acc{ri};")
                    self.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w2, %r_x2, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w3, %r_x3, %b_acc{ri};")
            for ri in range(2):
                self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %b_acc{ri}; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_t0, %f_t0, %f_t1;")
                self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %r_sm{ri}; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
                self.emit(f"    mul.f32 %f_acc{ri}, %f_t0, %f_w0; fma.rn.f32 %f_acc{ri}, %f_xsum, %f_w1, %f_acc{ri};")
                self.warp_reduce_sum(f"%f_acc{ri}")
            l_ns = self.lbl(f"mv2ns_{tag}")
            self.emit(f"    @!%p_lane0 bra {l_ns}; mul.f32 %f_acc0, %f_acc0, %f_xscale; mul.f32 %f_acc1, %f_acc1, %f_xscale;")
            self.emit(f"    mul.wide.u32 %rd_tmp0, %r_row0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0; st.global.v2.f32 [%rd_tmp0], {{%f_acc0, %f_acc1}};")
            self.emit(f"{l_ns}: add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
            self.emit(f"{l_dn}:")

    def emit_matvec_w4_k1792_2row(self, tag: str, q4_ptr: str, sm_ptr: str, out_ptr: str):
        """2-ROW ZERO-CONFLICT W4A16 GEMV for sharded down_proj [1024, 1792] (7 chunks x 256 elems)!
        Each lane reads 1 u32 q4 word (8 weights) + 1 v4.u32 from linear smem[ci*512 + lane*16] (ZERO bank conflicts!)."""
        self.emit(f"    // --- matvec_w4_k1792_2row({tag}) ---")
        self.emit(f"    ld.shared.f32 %f_xscale, [%rd_smem + {self.S_XSCALE}];")
        self.emit("    add.u64 %rd_sx, %rd_smem, %rd_lane16;")
        self.emit("    shr.u32 %r_j, %r_lane, 4; shl.b32 %r_j, %r_j, 2;")  # group 0 (lane<16) or 1 (lane>=16) -> 0 or 4 B!
        self.emit(f"    mul.lo.u32 %r_tmp0, %r_bid, {self.num_warps}; add.u32 %r_p, %r_tmp0, %r_warp; mul.lo.u32 %r_ppc, %r_nctas, {self.num_warps};")

        l_lp = self.lbl(f"mv17_{tag}")
        l_dn = self.lbl(f"mv17d_{tag}")
        self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, 512; @%p0 bra {l_dn};")
        self.emit("    shl.b32 %r_row0, %r_p, 1;")
        # row_q4_bytes = 1792 / 2 = 896 B; row_sm_bytes = 14 * 4 = 56 B!
        self.emit(f"    mul.wide.u32 %rd_w0, %r_row0, 896; add.u64 %rd_w0, {q4_ptr}, %rd_w0; shl.b32 %r_tmp0, %r_lane, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp0;")
        self.emit(f"    mul.wide.u32 %rd_w2, %r_row0, 56;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;")

        for ci in range(7):
            q_off = ci * 128
            sm_off = ci * 8
            sx_off = ci * 512
            self.emit(f"    ld.global.L1::no_allocate.u32 %r_a0, [%rd_w0 + {q_off}];")
            self.emit(f"    ld.global.L1::no_allocate.u32 %r_b0, [%rd_w0 + {q_off + 896}];")
            self.emit(f"    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + {sm_off}];")
            self.emit(f"    ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + {sm_off + 56}];")
            self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {sx_off}];")
            self.emit("    add.f16x2 %b_acc2, %r_x0, %r_x1; add.f16x2 %b_acc3, %r_x2, %r_x3; add.f16x2 %b_acc2, %b_acc2, %b_acc3;")
            self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %b_acc2; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_xsum, %f_t0, %f_t1;")
            self.unpack_w_word("%r_a0")
            self.emit("    mul.f16x2 %b_acc0, %b_w0, %r_x0; fma.rn.f16x2 %b_acc0, %b_w1, %r_x1, %b_acc0; fma.rn.f16x2 %b_acc0, %b_w2, %r_x2, %b_acc0; fma.rn.f16x2 %b_acc0, %b_w3, %r_x3, %b_acc0;")
            self.unpack_w_word("%r_b0")
            self.emit("    mul.f16x2 %b_acc1, %b_w0, %r_x0; fma.rn.f16x2 %b_acc1, %b_w1, %r_x1, %b_acc1; fma.rn.f16x2 %b_acc1, %b_w2, %r_x2, %b_acc1; fma.rn.f16x2 %b_acc1, %b_w3, %r_x3, %b_acc1;")
            for ri in range(2):
                self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %b_acc{ri}; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_t0, %f_t0, %f_t1;")
                self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %r_sm{ri}; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
                self.emit(f"    fma.rn.f32 %f_acc{ri}, %f_t0, %f_w0, %f_acc{ri}; fma.rn.f32 %f_acc{ri}, %f_xsum, %f_w1, %f_acc{ri};")

        self.warp_reduce_sum("%f_acc0")
        self.warp_reduce_sum("%f_acc1")
        l_ns = self.lbl(f"mv17ns_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_ns}; mul.f32 %f_acc0, %f_acc0, %f_xscale; mul.f32 %f_acc1, %f_acc1, %f_xscale;")
        self.emit(f"    mul.wide.u32 %rd_tmp0, %r_row0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0; st.global.v2.f32 [%rd_tmp0], {{%f_acc0, %f_acc1}};")
        self.emit(f"{l_ns}: add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
        self.emit(f"{l_dn}:")


def generate_tp2_ptx(sleep_ns: int = 0) -> str:
    b = PtxTp2Builder(sleep_ns=sleep_ns)
    fa_max_off = 16384
    fa_sum_off = 16448

    b.emit(f""".version 8.0
.target sm_86
.address_size 64

// =============================================================================
// anything-assembly (aasm) v5: ZERO-NCCL BARE-METAL MULTI-GPU FEDERATION (TP=2)
// 2x RTX 3060 (659 GB/s GDDR6) | 218.5 MB/tok/GPU | ZERO NCCL, ZERO CPU ROUND-TRIPS!
// =============================================================================

.visible .entry aasm_qwen35_tp2_decode(
    .param .u64 p_weights_base,
    .param .u64 p_state,
    .param .u64 p_mailbox,
    .param .u64 p_in_tokens,
    .param .u64 p_out_tokens,
    .param .u32 p_rank,
    .param .u32 p_start_pos,
    .param .u32 p_num_steps,
    .param .u32 p_feed_len,
    .param .u32 p_max_seq_len
)
.maxntid 512, 1, 1
{{
    .shared .align 16 .b8 smem[20480];

    .reg .b16 %h_tmp0, %h_tmp1;
    .reg .b32 %b_c6400, %b_w0, %b_w1, %b_w2, %b_w3;
    .reg .b32 %b_acc0, %b_acc1, %b_acc2, %b_acc3;
    .reg .b32 %r_x0, %r_x1, %r_x2, %r_x3;

    .reg .u32 %r_tid, %r_bid, %r_nctas, %r_nctas_m1, %r_warp, %r_lane;
    .reg .u32 %r_rank, %r_peer, %r_vocab_off, %r_local_gen, %r_sys_gen;
    .reg .u32 %r_start_pos, %r_num_steps, %r_feed_len, %r_max_seq_len;
    .reg .u32 %r_step, %r_pos, %r_cur_tok, %r_layer, %r_ltype, %r_subidx;
    .reg .u32 %r_ppc, %r_pstart, %r_pend, %r_p, %r_row0, %r_i0, %r_j, %r_k, %r_s3, %r_ch;
    .reg .u32 %r_best_idx, %r_cand_idx, %r_tmp0, %r_tmp1, %r_tmp2, %r_tmp3, %r_sh0, %r_sh1, %r_u0, %r_u1;
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3, %r_b0, %r_b1, %r_b2, %r_b3;
    .reg .u32 %r_c0, %r_c1, %r_c2, %r_c3, %r_d0, %r_d1, %r_d2, %r_d3;
    .reg .u32 %r_sm0, %r_sm1, %r_sm2, %r_sm3;

    .reg .u64 %rd_wbase, %rd_state, %rd_mailbox, %rd_in_toks, %rd_out_toks, %rd_smem;
    .reg .u64 %rd_my_mb_off, %rd_peer_mb_off, %rd_my_flag, %rd_peer_flag;
    .reg .u64 %rd_embed, %rd_fnorm, %rd_rope, %rd_desc_base, %rd_desc, %rd_lm_q4, %rd_lm_sm;
    .reg .u64 %rd_bar_cnt, %rd_bar_gen, %rd_next_tok, %rd_hidden, %rd_residual;
    .reg .u64 %rd_qkvzba, %rd_attn_out, %rd_mlp_inter, %rd_lm_vals, %rd_lm_idxs, %rd_prof_out;
    .reg .u64 %rd_conv_base, %rd_dn_base, %rd_kcache_base, %rd_vcache_base, %rd_fa_layer_stride;
    .reg .u64 %rd_embed_row, %rd_lane8, %rd_lane16, %rd_lane32, %rd_i0, %rd_w0, %rd_w1, %rd_w2, %rd_w3, %rd_sx;
    .reg .u64 %rd_p0, %rd_p1, %rd_p2, %rd_p3, %rd_tmp0, %rd_tmp1, %rd_tmp2, %rd_tmp3;
    .reg .u64 %rd_ts0, %rd_ts1, %rd_pt0, %rd_pt1;
    .reg .u64 %rd_pc0, %rd_pc1, %rd_pc2, %rd_pc3, %rd_pc4, %rd_pc5, %rd_pc6, %rd_pc7;

    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3;
    .reg .f32 %f_w0, %f_w1, %f_w2, %f_w3, %f_w4, %f_w5, %f_w6, %f_w7;
    .reg .f32 %f_acc0, %f_acc1, %f_acc2, %f_acc3;
    .reg .f32 %f_o0, %f_o1, %f_o2, %f_o3, %f_o4, %f_o5, %f_o6, %f_o7;
    .reg .f32 %f_q0, %f_q1, %f_q2, %f_q3, %f_q4, %f_q5, %f_q6, %f_q7;
    .reg .f32 %f_k0, %f_k1, %f_k2, %f_k3, %f_s0, %f_s1, %f_s2, %f_s3;
    .reg .f32 %f_rstd, %f_sh1, %f_decay, %f_beta, %f_kq, %f_stk, %f_sqv, %f_err, %f_vj;
    .reg .f32 %f_maxs, %f_sume, %f_score, %f_nmax, %f_ediff, %f_wt, %f_ang, %f_cv, %f_sv;
    .reg .f32 %f_best_val, %f_cand_val, %f_xsum, %f_xscale, %f_t0, %f_t1, %f_t2, %f_t3;

    .reg .pred %p0, %p1, %p_t0, %p_b0, %p_b0t0, %p_w0, %p_lane0, %p_is_l0;

    mov.b32 %b_c6400, 0x64006400;

    ld.param.u64 %rd_wbase, [p_weights_base];
    ld.param.u64 %rd_state, [p_state];
    ld.param.u64 %rd_mailbox, [p_mailbox];
    ld.param.u64 %rd_in_toks, [p_in_tokens];
    ld.param.u64 %rd_out_toks, [p_out_tokens];
    ld.param.u32 %r_rank, [p_rank];
    ld.param.u32 %r_start_pos, [p_start_pos];
    ld.param.u32 %r_num_steps, [p_num_steps];
    ld.param.u32 %r_feed_len, [p_feed_len];
    ld.param.u32 %r_max_seq_len, [p_max_seq_len];

    xor.b32 %r_peer, %r_rank, 1;
    mul.lo.u32 %r_vocab_off, %r_rank, 124160;
    mul.wide.u32 %rd_my_mb_off, %r_rank, 2048;
    mul.wide.u32 %rd_peer_mb_off, %r_peer, 2048;
    mul.wide.u32 %rd_tmp0, %r_rank, 64; add.u64 %rd_my_flag, %rd_mailbox, 16384; add.u64 %rd_my_flag, %rd_my_flag, %rd_tmp0;
    mul.wide.u32 %rd_tmp0, %r_peer, 64; add.u64 %rd_peer_flag, %rd_mailbox, 16384; add.u64 %rd_peer_flag, %rd_peer_flag, %rd_tmp0;

    mov.u32 %r_tid, %tid.x; mov.u32 %r_bid, %ctaid.x; mov.u32 %r_nctas, %nctaid.x;
    sub.u32 %r_nctas_m1, %r_nctas, 1;
    shr.u32 %r_warp, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;
    setp.eq.u32 %p_t0, %r_tid, 0; setp.eq.u32 %p_b0, %r_bid, 0;
    and.pred %p_b0t0, %p_b0, %p_t0; setp.eq.u32 %p_w0, %r_warp, 0; setp.eq.u32 %p_lane0, %r_lane, 0;

    shl.b32 %r_tmp0, %r_lane, 3; cvt.u64.u32 %rd_lane8, %r_tmp0;
    shl.b32 %r_tmp0, %r_lane, 4; cvt.u64.u32 %rd_lane16, %r_tmp0;
    shl.b32 %r_tmp0, %r_lane, 5; cvt.u64.u32 %rd_lane32, %r_tmp0;
    mov.u64 %rd_smem, smem;

    ld.global.u64 %rd_tmp0, [%rd_wbase + 72];  add.u64 %rd_embed, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 80];  add.u64 %rd_fnorm, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 88];  add.u64 %rd_rope, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 96];  add.u64 %rd_desc_base, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 112]; add.u64 %rd_lm_q4, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 120]; add.u64 %rd_lm_sm, %rd_wbase, %rd_tmp0;

    // Local GPU state (HALF size: 8 GDN heads/layer, 1 KV head/layer!)
    mov.u64 %rd_bar_cnt, %rd_state;
    add.u64 %rd_bar_gen, %rd_state, 4;
    add.u64 %rd_next_tok, %rd_state, 8;
    add.u64 %rd_hidden, %rd_state, 256;
    add.u64 %rd_residual, %rd_state, 4352;
    add.u64 %rd_qkvzba, %rd_state, 8448;      // 4112 * 4 = 16,448 B
    add.u64 %rd_attn_out, %rd_state, 25088;   // 1024 * 4 = 4,096 B
    add.u64 %rd_mlp_inter, %rd_state, 29184;  // 1792 * 4 = 7,168 B
    add.u64 %rd_lm_vals, %rd_state, 36608;
    add.u64 %rd_lm_idxs, %rd_state, 37632;
    add.u64 %rd_prof_out, %rd_state, 38656;
    add.u64 %rd_conv_base, %rd_state, 40960;  // 18 * 3072 * 16 = 884,736 B
    add.u64 %rd_dn_base, %rd_state, 925696;   // 18 * 8 * 65536 = 9,437,184 B
    add.u64 %rd_kcache_base, %rd_state, 10362880; // 6 * 1 * max_seq * 512 B!

    mul.wide.u32 %rd_fa_layer_stride, %r_max_seq_len, 512;
    mul.lo.u64 %rd_tmp0, %rd_fa_layer_stride, 6;
    add.u64 %rd_vcache_base, %rd_kcache_base, %rd_tmp0;

    ld.global.acquire.gpu.u32 %r_local_gen, [%rd_bar_gen];
    ld.global.acquire.sys.u32 %r_sys_gen, [%rd_my_flag];
    mov.u64 %rd_pc0, 0; mov.u64 %rd_pc1, 0; mov.u64 %rd_pc2, 0; mov.u64 %rd_pc3, 0;
    mov.u64 %rd_pc4, 0; mov.u64 %rd_pc5, 0; mov.u64 %rd_pc6, 0; mov.u64 %rd_pc7, 0;

    mov.u32 %r_step, 0;
L_STEP_LOOP:
    setp.ge.u32 %p0, %r_step, %r_num_steps; @%p0 bra L_STEP_DONE;
    add.u32 %r_pos, %r_start_pos, %r_step;

    setp.lt.u32 %p0, %r_step, %r_feed_len; @!%p0 bra L_TOK_AUTO;
    mul.wide.u32 %rd_tmp0, %r_step, 4; add.u64 %rd_tmp0, %rd_in_toks, %rd_tmp0; ld.global.u32 %r_cur_tok, [%rd_tmp0];
    bra L_TOK_RDY;
L_TOK_AUTO:
    ld.global.acquire.gpu.u32 %r_cur_tok, [%rd_next_tok];
L_TOK_RDY:
    mul.wide.u32 %rd_tmp0, %r_cur_tok, 2048; add.u64 %rd_embed_row, %rd_embed, %rd_tmp0;

    mov.u32 %r_layer, 0;
L_LAYER_LOOP:
    setp.ge.u32 %p0, %r_layer, 24; @%p0 bra L_LAYERS_DONE;
    setp.eq.u32 %p_is_l0, %r_layer, 0;
    mul.wide.u32 %rd_tmp0, %r_layer, 256; add.u64 %rd_desc, %rd_desc_base, %rd_tmp0;
    ld.global.u32 %r_ltype, [%rd_desc + 0]; ld.global.u32 %r_subidx, [%rd_desc + 4];
    setp.ne.u32 %p0, %r_ltype, 0; @%p0 bra L_FULL_ATTN;

    // ==================== SHARDED GDN LAYER (8 HEADS / GPU!) ====================
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_rmsnorm_1024_f16x2("dn_in", True, "%rd_p0", True)
    b.emit_matvec_w4_k1024("dn_qkv", "%rd_p1", "%rd_p2", "%rd_qkvzba", 4112, mode="plain", rows_per_warp=4)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;")
    b.grid_sync("dn1", prof_slot=7)

    # Local 8-head DeltaNet recurrence (CTAs 0..7! Q=0..1023, K=1024..2047, V=2048..3071, Z=3072..4095, b=4096..4103, a=4104..4111)
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    setp.ge.u32 %p0, %r_bid, 8; @%p0 bra L_DN_RD;
    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 56]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
    ld.global.u64 %rd_p3, [%rd_desc + 64]; add.u64 %rd_p3, %rd_wbase, %rd_p3;
    and.b32 %r_s3, %r_pos, 3;
    mul.wide.u32 %rd_tmp2, %r_subidx, 49152; add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;

    // Threads 0..383 do Q(0..127), K(128..255), V(256..383) IN ONE SINGLE PASS!
    setp.ge.u32 %p0, %r_tid, 384; @%p0 bra L_DN_CONVD;
    shr.u32 %r_tmp0, %r_tid, 7; and.b32 %r_tmp1, %r_tid, 127;
    mul.lo.u32 %r_ch, %r_tmp0, 1024; shl.b32 %r_tmp2, %r_bid, 7; add.u32 %r_ch, %r_ch, %r_tmp2; add.u32 %r_ch, %r_ch, %r_tmp1;
    mul.wide.u32 %rd_tmp0, %r_ch, 4; add.u64 %rd_tmp0, %rd_qkvzba, %rd_tmp0; ld.global.f32 %f_t3, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_ch, 16; add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0; ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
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
L_DN_CONVD:
    setp.ne.u32 %p0, %r_tid, 384; @%p0 bra L_DN_ABD;
    mul.wide.u32 %rd_tmp0, %r_bid, 4;
    add.u64 %rd_tmp1, %rd_qkvzba, 16384; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp1];
""")
    b.fast_sigmoid("%f_beta", "%f_t0")
    b.emit("""    st.shared.f32 [%rd_smem + 2052], %f_beta;
    add.u64 %rd_tmp1, %rd_qkvzba, 16416; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_p2, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1]; add.f32 %f_t0, %f_t0, %f_t1;
    setp.gt.f32 %p0, %f_t0, 0f41A00000; @%p0 mov.f32 %f_t2, %f_t0; @%p0 bra L_DN_SPD;
""")
    b.fast_exp("%f_t1", "%f_t0")
    b.emit("""    add.f32 %f_t1, %f_t1, 0f3F800000; lg2.approx.ftz.f32 %f_t1, %f_t1; mul.f32 %f_t2, %f_t1, 0f3F317218;
L_DN_SPD:
    add.u64 %rd_tmp1, %rd_p1, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1]; mul.f32 %f_t1, %f_t1, %f_t2;
""")
    b.fast_exp("%f_decay", "%f_t1")
    b.emit("""    st.shared.f32 [%rd_smem + 2048], %f_decay;
L_DN_ABD:
    bar.sync 0;
    setp.ge.u32 %p0, %r_warp, 2; @%p0 bra L_DN_L2D;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    add.f32 %f_acc0, %f_acc0, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0;
    setp.eq.u32 %p0, %r_warp, 0; @%p0 mul.f32 %f_acc0, %f_acc0, 0f3DB504F3;
    mul.f32 %f_x0, %f_x0, %f_acc0; mul.f32 %f_x1, %f_x1, %f_acc0; mul.f32 %f_x2, %f_x2, %f_acc0; mul.f32 %f_x3, %f_x3, %f_acc0;
    st.shared.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};
L_DN_L2D:
    bar.sync 0;
    add.u64 %rd_tmp0, %rd_smem, %rd_lane16;
    ld.shared.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_tmp0]; ld.shared.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_tmp0 + 512];
    ld.shared.f32 %f_decay, [%rd_smem + 2048]; ld.shared.f32 %f_beta, [%rd_smem + 2052];
    mul.f32 %f_kq, %f_q0, %f_k0; fma.rn.f32 %f_kq, %f_q1, %f_k1, %f_kq; fma.rn.f32 %f_kq, %f_q2, %f_k2, %f_kq; fma.rn.f32 %f_kq, %f_q3, %f_k3, %f_kq;
""")
    b.warp_reduce_sum("%f_kq")
    b.emit("""    mul.wide.u32 %rd_tmp0, %r_subidx, 524288; mul.wide.u32 %rd_tmp1, %r_bid, 65536;
    add.u64 %rd_w0, %rd_dn_base, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mov.u32 %r_j, %r_warp; mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp0;
L_DN_JL:
    setp.ge.u32 %p0, %r_j, 128; @%p0 bra L_DN_JLD;
    ld.global.cs.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%rd_w0];
    mul.f32 %f_stk, %f_s0, %f_k0; fma.rn.f32 %f_stk, %f_s1, %f_k1, %f_stk; fma.rn.f32 %f_stk, %f_s2, %f_k2, %f_stk; fma.rn.f32 %f_stk, %f_s3, %f_k3, %f_stk;
    mul.f32 %f_sqv, %f_s0, %f_q0; fma.rn.f32 %f_sqv, %f_s1, %f_q1, %f_sqv; fma.rn.f32 %f_sqv, %f_s2, %f_q2, %f_sqv; fma.rn.f32 %f_sqv, %f_s3, %f_q3, %f_sqv;
""")
    b.warp_reduce_sum("%f_stk")
    b.warp_reduce_sum("%f_sqv")
    b.emit("""    shl.b32 %r_tmp0, %r_j, 2; add.u32 %r_tmp1, %r_tmp0, 1024; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; ld.shared.f32 %f_vj, [%rd_tmp1];
    neg.f32 %f_t0, %f_decay; fma.rn.f32 %f_err, %f_t0, %f_stk, %f_vj; mul.f32 %f_err, %f_err, %f_beta;
    mul.f32 %f_t0, %f_decay, %f_sqv; fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0;
    add.u32 %r_tmp1, %r_tmp0, 1536; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; @%p_lane0 st.shared.f32 [%rd_tmp1], %f_t0;
    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0;
    mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2;
    mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    st.global.cs.v4.f32 [%rd_w0], {%f_s0, %f_s1, %f_s2, %f_s3};
    add.u32 %r_j, %r_j, 16; add.u64 %rd_w0, %rd_w0, 8192; bra L_DN_JL;
L_DN_JLD:
    bar.sync 0; @!%p_w0 bra L_DN_RD;
    add.u64 %rd_tmp0, %rd_smem, 1536; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16; ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    fma.rn.f32 %f_acc0, %f_acc0, 0f3C000000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0;
    add.u64 %rd_tmp1, %rd_p3, %rd_lane16; ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp1];
    mul.wide.u32 %rd_tmp2, %r_bid, 512; add.u64 %rd_tmp1, %rd_qkvzba, 12288; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_tmp1];
""")
    for i in range(4):
        b.fast_silu(f"%f_t{i}", f"%f_t{i}", "%f_s0")
        b.emit(f"    mul.f32 %f_x{i}, %f_x{i}, %f_rstd; mul.f32 %f_x{i}, %f_x{i}, %f_w{i}; mul.f32 %f_x{i}, %f_x{i}, %f_t{i};")
    b.emit("""    add.u64 %rd_tmp1, %rd_attn_out, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16; st.global.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};
L_DN_RD:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc1, %rd_pc1, %rd_pt1;
""")
    b.grid_sync("dn2", prof_slot=7)

    # Row-parallel out_proj [1024, 1024] -> ZERO-NCCL AllReduce + residual!
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p1, [%rd_desc + 72]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 80]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_load_1024_to_f16x2_swizzled("dno", "%rd_attn_out")
    b.emit_matvec_w4_k1024("dno", "%rd_p1", "%rd_p2", "%rd_hidden", 1024, mode="plain", rows_per_warp=2)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;")
    b.grid_sync("dn4", prof_slot=7)
    b.sys_allreduce_add_res("dn")
    b.emit("    add.u64 %rd_desc, %rd_desc, 88; bra L_MLP;")

    # ==================== SHARDED FULL ATTENTION (4 Q + 1 KV HEAD / GPU!) ====================
    b.emit("""L_FULL_ATTN:
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_rmsnorm_1024_f16x2("fa_in", True, "%rd_p0", True)
    b.emit_matvec_w4_k1024("fa_qkv", "%rd_p1", "%rd_p2", "%rd_qkvzba", 2560, mode="plain", rows_per_warp=4)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;")
    b.grid_sync("fa1", prof_slot=7)

    # Phase 2: CTAs 0..3 = 4 Q heads (2048 B/head), CTA 4 = 1 KV head (K at +8192, V at +9216)!
    b.emit("""    setp.ge.u32 %p0, %r_bid, 5; @%p0 bra L_FAP2D;
    @!%p_w0 bra L_FAP2D;
    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    cvt.rn.f32.u32 %f_t0, %r_pos;
    mul.wide.u32 %rd_tmp0, %r_lane, 4; add.u64 %rd_tmp1, %rd_rope, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1];
    mul.f32 %f_ang, %f_t0, %f_t1;
    mul.f32 %f_t2, %f_ang, 0f3E22F983; cvt.rni.f32.f32 %f_t2, %f_t2; neg.f32 %f_t2, %f_t2;
    fma.rn.f32 %f_ang, %f_t2, 0f40C90FDB, %f_ang;
    cos.approx.f32 %f_cv, %f_ang; sin.approx.f32 %f_sv, %f_ang;

    setp.eq.u32 %p1, %r_bid, 4; @%p1 bra L_FAP2KV;
    mul.wide.u32 %rd_tmp0, %r_bid, 2048; add.u64 %rd_w0, %rd_qkvzba, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_lane, 4; add.u64 %rd_w1, %rd_w0, %rd_tmp1; mov.f32 %f_acc0, 0f00000000;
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
    bra L_FAP2D;
L_FAP2KV:
    add.u64 %rd_w0, %rd_qkvzba, 8192; mul.wide.u32 %rd_tmp1, %r_lane, 4; add.u64 %rd_w1, %rd_w0, %rd_tmp1; mov.f32 %f_acc0, 0f00000000;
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
    mul.wide.u32 %rd_tmp3, %r_pos, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;
    add.u64 %rd_w3, %rd_kcache_base, %rd_tmp2; mul.wide.u32 %rd_tmp3, %r_lane, 2; add.u64 %rd_w3, %rd_w3, %rd_tmp3;
""")
    for k_idx in range(8):
        b.emit(f"    cvt.rn.bf16.f32 %h_tmp0, %f_q{k_idx}; st.global.b16 [%rd_w3 + {k_idx * 64}], %h_tmp0;")
    b.emit("    add.u64 %rd_w1, %rd_qkvzba, 9216; add.u64 %rd_w1, %rd_w1, %rd_tmp1; add.u64 %rd_w3, %rd_vcache_base, %rd_tmp2; add.u64 %rd_w3, %rd_w3, %rd_tmp3;")
    for k_idx in range(8):
        b.emit(f"    ld.global.f32 %f_t0, [%rd_w1 + {k_idx * 128}]; cvt.rn.bf16.f32 %h_tmp0, %f_t0; st.global.b16 [%rd_w3 + {k_idx * 64}], %h_tmp0;")
    b.emit("L_FAP2D:")
    b.grid_sync("fa2", prof_slot=7)

    # Phase 3: CTAs 0..3 = 4 Q heads reading the 1 local KV head!
    b.emit(f"""    setp.ge.u32 %p0, %r_bid, 4; @%p0 bra L_FAP3D;
    mul.wide.u32 %rd_tmp0, %r_bid, 2048; add.u64 %rd_w0, %rd_qkvzba, %rd_tmp0; add.u64 %rd_tmp1, %rd_w0, %rd_lane32;
    ld.global.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_tmp1]; ld.global.v4.f32 {{%f_q4, %f_q5, %f_q6, %f_q7}}, [%rd_tmp1 + 16];
    cvt.u64.u32 %rd_tmp2, %r_subidx; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride;
    add.u64 %rd_w1, %rd_kcache_base, %rd_tmp2; add.u64 %rd_w1, %rd_w1, %rd_lane16;
    add.u64 %rd_w2, %rd_vcache_base, %rd_tmp2; add.u64 %rd_w2, %rd_w2, %rd_lane16;
    mov.f32 %f_maxs, 0fF193E594; mov.f32 %f_sume, 0f00000000;
    mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000; mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000;
    mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000; mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000;
    add.u32 %r_pend, %r_pos, 1; mov.u32 %r_p, %r_warp;
    mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w1, %rd_w1, %rd_tmp0; add.u64 %rd_w2, %rd_w2, %rd_tmp0;
L_FAKV:
    setp.ge.u32 %p0, %r_p, %r_pend; @%p0 bra L_FAKVD;
    ld.global.cs.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w1]; ld.global.cs.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%rd_w2];
    mov.f32 %f_score, 0f00000000;
""")
    for u, q0, q1 in [("%r_a0", "%f_q0", "%f_q1"), ("%r_a1", "%f_q2", "%f_q3"), ("%r_a2", "%f_q4", "%f_q5"), ("%r_a3", "%f_q6", "%f_q7")]:
        b.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; fma.rn.f32 %f_score, %f_w0, {q0}, %f_score;")
        b.emit(f"    and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; fma.rn.f32 %f_score, %f_w1, {q1}, %f_score;")
    b.warp_reduce_sum("%f_score")
    b.emit("    mul.f32 %f_score, %f_score, 0f3D800000; max.f32 %f_nmax, %f_maxs, %f_score; sub.f32 %f_t0, %f_maxs, %f_nmax;")
    b.fast_exp("%f_ediff", "%f_t0")
    b.emit("    sub.f32 %f_t1, %f_score, %f_nmax;")
    b.fast_exp("%f_wt", "%f_t1")
    b.emit("    fma.rn.f32 %f_sume, %f_sume, %f_ediff, %f_wt; mov.f32 %f_maxs, %f_nmax;")
    for u, o0, o1 in [("%r_b0", "%f_o0", "%f_o1"), ("%r_b1", "%f_o2", "%f_o3"), ("%r_b2", "%f_o4", "%f_o5"), ("%r_b3", "%f_o6", "%f_o7")]:
        b.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; mul.f32 {o0}, {o0}, %f_ediff; fma.rn.f32 {o0}, %f_wt, %f_w0, {o0};")
        b.emit(f"    and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; mul.f32 {o1}, {o1}, %f_ediff; fma.rn.f32 {o1}, %f_wt, %f_w1, {o1};")
    b.emit(f"""    add.u32 %r_p, %r_p, 16; add.u64 %rd_w1, %rd_w1, 8192; add.u64 %rd_w2, %rd_w2, 8192; bra L_FAKV;
L_FAKVD:
    shl.b32 %r_tmp0, %r_warp, 10; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;
    st.shared.v4.f32 [%rd_tmp0], {{%f_o0, %f_o1, %f_o2, %f_o3}}; st.shared.v4.f32 [%rd_tmp0 + 16], {{%f_o4, %f_o5, %f_o6, %f_o7}};
    @!%p_lane0 bra L_FAWST; shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + {fa_max_off}], %f_maxs; st.shared.f32 [%rd_tmp0 + {fa_sum_off}], %f_sume;
L_FAWST:
    bar.sync 0; @!%p_w0 bra L_FAP3D;
    mov.f32 %f_maxs, 0fF193E594;
""")
    for ww in range(16):
        b.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {fa_max_off + ww * 4}]; max.f32 %f_maxs, %f_maxs, %f_t0;")
    b.emit("""    mov.f32 %f_sume, 0f00000000;
    mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000; mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000;
    mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000; mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000;
    add.u64 %rd_tmp1, %rd_smem, %rd_lane32;
""")
    for ww in range(16):
        l_skw = b.lbl(f"famw_{ww}")
        b.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {fa_max_off + ww * 4}]; setp.lt.f32 %p0, %f_t0, 0fF0000000; @%p0 bra {l_skw};")
        b.emit("    sub.f32 %f_t0, %f_t0, %f_maxs;")
        b.fast_exp("%f_wt", "%f_t0")
        b.emit(f"    ld.shared.f32 %f_t1, [%rd_smem + {fa_sum_off + ww * 4}]; fma.rn.f32 %f_sume, %f_t1, %f_wt, %f_sume;")
        b.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1 + {ww * 1024}];")
        for r in range(4):
            b.emit(f"    fma.rn.f32 %f_o{r}, %f_x{r}, %f_wt, %f_o{r};")
        b.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1 + {ww * 1024 + 16}];")
        for r in range(4):
            b.emit(f"    fma.rn.f32 %f_o{r + 4}, %f_x{r}, %f_wt, %f_o{r + 4};")
        b.emit(f"{l_skw}:")
    b.emit("""    rcp.approx.ftz.f32 %f_rstd, %f_sume; add.u64 %rd_tmp1, %rd_w0, 1024; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane32;
    ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp1]; ld.global.v4.f32 {%f_w4, %f_w5, %f_w6, %f_w7}, [%rd_tmp1 + 16];
""")
    for r in range(8):
        b.fast_sigmoid("%f_t0", f"%f_w{r}")
        b.emit(f"    mul.f32 %f_o{r}, %f_o{r}, %f_rstd; mul.f32 %f_o{r}, %f_o{r}, %f_t0;")
    b.emit("""    mul.wide.u32 %rd_tmp0, %r_bid, 1024; add.u64 %rd_tmp0, %rd_attn_out, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;
    st.global.v4.f32 [%rd_tmp0], {%f_o0, %f_o1, %f_o2, %f_o3}; st.global.v4.f32 [%rd_tmp0 + 16], {%f_o4, %f_o5, %f_o6, %f_o7};
L_FAP3D:
""")
    b.grid_sync("fa3", prof_slot=7)

    # Row-parallel o_proj [1024, 1024] -> ZERO-NCCL AllReduce + residual!
    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p1, [%rd_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_load_1024_to_f16x2_swizzled("fao", "%rd_attn_out")
    b.emit_matvec_w4_k1024("fao", "%rd_p1", "%rd_p2", "%rd_hidden", 1024, mode="plain", rows_per_warp=2)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;")
    b.grid_sync("fa4", prof_slot=7)
    b.sys_allreduce_add_res("fa")
    b.emit("    add.u64 %rd_desc, %rd_desc, 72;")

    # ==================== SHARDED SWIGLU MLP (1792 PAIRS / GPU!) ====================
    b.emit("""L_MLP:
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 0];  add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 8];  add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 16]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_rmsnorm_1024_f16x2("mlp", False, "%rd_p0", True)
    b.emit_matvec_w4_k1024("gu", "%rd_p1", "%rd_p2", "%rd_mlp_inter", 1792, mode="silu_mul", rows_per_warp=4)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc4, %rd_pc4, %rd_pt1;")
    b.grid_sync("mlpg", prof_slot=7)

    b.emit("""    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_load_1792_to_f16x2_linear("md", "%rd_mlp_inter")
    b.emit_matvec_w4_k1792_2row("md", "%rd_p1", "%rd_p2", "%rd_hidden")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc5, %rd_pc5, %rd_pt1;")
    b.grid_sync("mlpd", prof_slot=7)
    b.sys_allreduce_add_res("mlp")

    b.emit("""    add.u32 %r_layer, %r_layer, 1; bra L_LAYER_LOOP;
L_LAYERS_DONE:
    add.u32 %r_tmp0, %r_step, 1; setp.lt.u32 %p0, %r_tmp0, %r_feed_len; @%p0 bra L_STEP_NEXT;

    // ==================== SHARDED LM HEAD (124,160 ROWS / GPU -> ~205 us!) + ZERO-NCCL 8-BYTE ARGMAX! ====================
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
""")
    b.emit_rmsnorm_1024_f16x2("fn", False, "%rd_fnorm", False)
    b.emit("""    add.u64 %rd_sx, %rd_smem, %rd_lane16; mov.b32 %b_acc0, 0;
""")
    for wi in range(4):
        b.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 512}];")
        for k in range(4):
            b.emit(f"    add.f16x2 %b_acc0, %b_acc0, %r_x{k};")
    b.emit("""    mov.b32 {%h_tmp0, %h_tmp1}, %b_acc0; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_xsum, %f_t0, %f_t1;
    // 124,160 / 4 = 31,040 quads per GPU!
    add.u32 %r_tmp0, %r_nctas_m1, 31040; div.u32 %r_ppc, %r_tmp0, %r_nctas;
    mul.lo.u32 %r_pstart, %r_bid, %r_ppc; add.u32 %r_pend, %r_pstart, %r_ppc;
    min.u32 %r_pend, %r_pend, 31040; add.u32 %r_p, %r_pstart, %r_warp;
    mov.f32 %f_best_val, 0fF193E594; mov.u32 %r_best_idx, 0;
    shr.u32 %r_j, %r_lane, 2; shl.b32 %r_j, %r_j, 2;

L_LM_LP:
    setp.ge.u32 %p0, %r_p, %r_pend; @%p0 bra L_LM_DN;
    shl.b32 %r_row0, %r_p, 2;
    mul.wide.u32 %rd_w0, %r_row0, 512; add.u64 %rd_w0, %rd_lm_q4, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mul.wide.u32 %rd_w2, %r_row0, 32;  add.u64 %rd_w2, %rd_lm_sm, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;
    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];
    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];
    ld.global.L1::no_allocate.v4.u32 {%r_c0, %r_c1, %r_c2, %r_c3}, [%rd_w0 + 1024];
    ld.global.L1::no_allocate.v4.u32 {%r_d0, %r_d1, %r_d2, %r_d3}, [%rd_w0 + 1536];
    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + 0]; ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + 32];
    ld.global.L1::no_allocate.u32 %r_sm2, [%rd_w2 + 64]; ld.global.L1::no_allocate.u32 %r_sm3, [%rd_w2 + 96];
    mov.b32 %b_acc0, 0; mov.b32 %b_acc1, 0; mov.b32 %b_acc2, 0; mov.b32 %b_acc3, 0;
""")
    for wi in range(4):
        b.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi * 512}];")
        for ri, ar in enumerate(["%r_a", "%r_b", "%r_c", "%r_d"]):
            b.unpack_w_word(f"{ar}{wi}")
            b.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w0, %r_x0, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w1, %r_x1, %b_acc{ri};")
            b.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w2, %r_x2, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w3, %r_x3, %b_acc{ri};")
    for ri in range(4):
        b.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %b_acc{ri}; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_t0, %f_t0, %f_t1;")
        b.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %r_sm{ri}; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
        b.emit(f"    mul.f32 %f_acc{ri}, %f_t0, %f_w0; fma.rn.f32 %f_acc{ri}, %f_xsum, %f_w1, %f_acc{ri};")
        b.warp_reduce_sum(f"%f_acc{ri}")
    b.emit("""    @!%p_lane0 bra L_LM_NX;
    setp.gt.f32 %p0, %f_acc0, %f_best_val; @%p0 mov.f32 %f_best_val, %f_acc0; @%p0 mov.u32 %r_best_idx, %r_row0;
    add.u32 %r_tmp0, %r_row0, 1; setp.gt.f32 %p0, %f_acc1, %f_best_val; @%p0 mov.f32 %f_best_val, %f_acc1; @%p0 mov.u32 %r_best_idx, %r_tmp0;
    add.u32 %r_tmp0, %r_row0, 2; setp.gt.f32 %p0, %f_acc2, %f_best_val; @%p0 mov.f32 %f_best_val, %f_acc2; @%p0 mov.u32 %r_best_idx, %r_tmp0;
    add.u32 %r_tmp0, %r_row0, 3; setp.gt.f32 %p0, %f_acc3, %f_best_val; @%p0 mov.f32 %f_best_val, %f_acc3; @%p0 mov.u32 %r_best_idx, %r_tmp0;
L_LM_NX:
    add.u32 %r_p, %r_p, 16; bra L_LM_LP;
L_LM_DN:
    @!%p_lane0 bra L_LM_WST;
    shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + 14336], %f_best_val; st.shared.u32 [%rd_tmp0 + 14464], %r_best_idx;
L_LM_WST:
    bar.sync 0; @!%p_w0 bra L_LM_CD;
    setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_best_val, 0fF193E594; mov.u32 %r_best_idx, 0;
    shl.b32 %r_tmp0, %r_lane, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    @%p0 ld.shared.f32 %f_best_val, [%rd_tmp0 + 14336]; @%p0 ld.shared.u32 %r_best_idx, [%rd_tmp0 + 14464];
""")
    for off in (8, 4, 2, 1):
        b.emit(f"    mov.b32 %r_sh0, %f_best_val; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_cand_val, %r_sh1;")
        b.emit(f"    shfl.sync.bfly.b32 %r_cand_idx, %r_best_idx, {off}, 31, 0xffffffff;")
        b.emit("    setp.gt.f32 %p0, %f_cand_val, %f_best_val; @%p0 mov.f32 %f_best_val, %f_cand_val; @%p0 mov.u32 %r_best_idx, %r_cand_idx;")
    b.emit("""    @!%p_lane0 bra L_LM_CD;
    mul.wide.u32 %rd_tmp0, %r_bid, 4;
    add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0; st.global.f32 [%rd_tmp1], %f_best_val;
    add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0; st.global.u32 [%rd_tmp1], %r_best_idx;
L_LM_CD:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc6, %rd_pc6, %rd_pt1;
""")
    b.grid_sync("lm1", prof_slot=7)

    # CTA 0 warp 0 reduces local GPU argmax, adds rank*124160, then exchanges 8 bytes across PCIe with peer GPU!
    b.emit("""    @!%p_b0 bra L_LM_FD; @!%p_w0 bra L_LM_FD;
    mov.f32 %f_best_val, 0fF193E594; mov.u32 %r_best_idx, 0; mov.u32 %r_k, %r_lane;
L_LM_GL:
    setp.ge.u32 %p0, %r_k, %r_nctas; @%p0 bra L_LM_GD;
    mul.wide.u32 %rd_tmp0, %r_k, 4;
    add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0; ld.global.f32 %f_cand_val, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0; ld.global.u32 %r_cand_idx, [%rd_tmp1];
    setp.gt.f32 %p0, %f_cand_val, %f_best_val; @%p0 mov.f32 %f_best_val, %f_cand_val; @%p0 mov.u32 %r_best_idx, %r_cand_idx;
    add.u32 %r_k, %r_k, 32; bra L_LM_GL;
L_LM_GD:
""")
    for off in (16, 8, 4, 2, 1):
        b.emit(f"    mov.b32 %r_sh0, %f_best_val; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_cand_val, %r_sh1;")
        b.emit(f"    shfl.sync.bfly.b32 %r_cand_idx, %r_best_idx, {off}, 31, 0xffffffff;")
        b.emit("    setp.gt.f32 %p0, %f_cand_val, %f_best_val; @%p0 mov.f32 %f_best_val, %f_cand_val; @%p0 mov.u32 %r_best_idx, %r_cand_idx;")
    b.emit("""    @!%p_lane0 bra L_LM_FD;
    // Split-top-32K global vocab ID mapping:
    //   Rank 0: local < 16384 -> local; else local + 16384
    //   Rank 1: local < 16384 -> local + 16384; else local + 124160
    setp.lt.u32 %p0, %r_best_idx, 16384;
    setp.eq.u32 %p1, %r_rank, 0;
    selp.u32 %r_tmp0, 0, 16384, %p1;
    selp.u32 %r_tmp1, 16384, 124160, %p1;
    selp.u32 %r_tmp2, %r_tmp0, %r_tmp1, %p0;
    add.u32 %r_best_idx, %r_best_idx, %r_tmp2;
    // ZERO-NCCL 8-byte Argmax Exchange across PCIe (slot at p_mailbox + 16640 + (sys_gen & 3)*128)!
    and.b32 %r_tmp0, %r_sys_gen, 3; shl.b32 %r_tmp0, %r_tmp0, 7; cvt.u64.u32 %rd_w0, %r_tmp0; add.u64 %rd_w0, %rd_w0, 16640; add.u64 %rd_w0, %rd_mailbox, %rd_w0;
    mul.wide.u32 %rd_tmp0, %r_rank, 64; add.u64 %rd_w1, %rd_w0, %rd_tmp0;
    st.global.wt.f32 [%rd_w1 + 0], %f_best_val;
    st.global.wt.u32 [%rd_w1 + 4], %r_best_idx;
    fence.acq_rel.sys;
    add.u32 %r_sys_gen, %r_sys_gen, 1;
    st.global.release.sys.u32 [%rd_my_flag], %r_sys_gen;
L_LM_SP:
    ld.global.acquire.sys.u32 %r_tmp0, [%rd_peer_flag];
    setp.lt.u32 %p0, %r_tmp0, %r_sys_gen;
    @%p0 bra L_LM_SP;
    mul.wide.u32 %rd_tmp0, %r_peer, 64; add.u64 %rd_w2, %rd_w0, %rd_tmp0;
    ld.global.cv.f32 %f_cand_val, [%rd_w2 + 0];
    ld.global.cv.u32 %r_cand_idx, [%rd_w2 + 4];
    setp.gt.f32 %p0, %f_cand_val, %f_best_val;
    @%p0 mov.f32 %f_best_val, %f_cand_val; @%p0 mov.u32 %r_best_idx, %r_cand_idx;
    st.global.release.gpu.u32 [%rd_next_tok], %r_best_idx;
    setp.gt.u32 %p0, %r_feed_len, 0; sub.u32 %r_tmp0, %r_feed_len, 1; selp.u32 %r_tmp1, %r_tmp0, 0, %p0;
    sub.u32 %r_tmp1, %r_step, %r_tmp1; mul.wide.u32 %rd_tmp0, %r_tmp1, 4; add.u64 %rd_tmp0, %rd_out_toks, %rd_tmp0;
    st.global.u32 [%rd_tmp0], %r_best_idx;
L_LM_FD:
    @!%p_b0t0 add.u32 %r_sys_gen, %r_sys_gen, 1;
""")
    b.grid_sync("step_end", prof_slot=7)

    b.emit("""L_STEP_NEXT:
    add.u32 %r_step, %r_step, 1; bra L_STEP_LOOP;
L_STEP_DONE:
    @!%p_b0t0 bra L_RET;
    st.global.u64 [%rd_prof_out + 0],  %rd_pc0; // QKV/QKVZBA (sharded)
    st.global.u64 [%rd_prof_out + 8],  %rd_pc1; // DeltaNet_Rec (8 heads)
    st.global.u64 [%rd_prof_out + 16], %rd_pc2; // Zero-NCCL PCIe AllReduce!
    st.global.u64 [%rd_prof_out + 24], %rd_pc3; // O_proj (sharded)
    st.global.u64 [%rd_prof_out + 32], %rd_pc4; // MLP_GateUp (sharded)
    st.global.u64 [%rd_prof_out + 40], %rd_pc5; // MLP_Down (sharded)
    st.global.u64 [%rd_prof_out + 48], %rd_pc6; // LM_Head 124K/GPU
    st.global.u64 [%rd_prof_out + 56], %rd_pc7; // Local GridSyncs
L_RET:
    ret;
}
""")
    return "\n".join(b.lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="megakernel/ptx/qwen35_08b_w4_tp2.ptx")
    ap.add_argument("--sleep", type=int, default=0)
    args = ap.parse_args()
    ptx = generate_tp2_ptx(sleep_ns=args.sleep)
    with open(args.out, "w") as f:
        f.write(ptx)
    print(f"Generated {args.out}: {len(ptx.splitlines())} lines ({len(ptx)} bytes)")


if __name__ == "__main__":
    main()
