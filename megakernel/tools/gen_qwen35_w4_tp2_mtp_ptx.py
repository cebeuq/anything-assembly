#!/usr/bin/env python3
"""Generate 100% pure raw SM86 PTX 8.0 for aasm v6:
ZERO-NCCL 2-GPU FEDERATED (TP=2) + FUSED NATIVE-MTP SPECULATIVE W4A16 MEGAKERNEL!

Combines ALL FOUR breakthroughs in ONE pure raw SM86 assembly binary (0 PyTorch, 0 NCCL, 0 CUDA C++):
  1. Interleaved-FP16x2 W4A16 lop3 0x64006400 + Zero-Bank-Conflict SMEM
  2. Sharded TP=2 across 2x RTX 3060 (659 GB/s combined GDDR6, 218.5 MB/tok/GPU)
  3. Lock-free PCIe Zero-Copy Pinned-Host FP16 AllReduce (amortized across K=2/3 tokens!)
  4. Chained Native mtp.layers.0 (replicated 10.86 MB -> 0 cross-GPU AR during drafting!)
     + Sharded top-32K draft lm_head (16,384 rows/GPU = 8.9 MB = 27 us/draft!)
     + Zero-Rollback Ping-Pong Exact DeltaNet Recurrence -> 100% EXACT GREEDY MATCH TO B=1!
"""

import argparse


class PtxTp2SpecBuilder:
    S_RED = 28672
    S_RED2 = 28736
    S_IDX = 28800
    S_XSCALE = 28864
    S_INVSCALE = 28880
    S_XSUM = 28928

    def __init__(self, spec_k: int = 3, sleep_ns: int = 0):
        assert spec_k in (2, 3, 4)
        self.spec_k = spec_k
        self.num_warps = 16
        self.block_size = 512
        self.sleep_ns = sleep_ns
        self.lines = []
        self.lbl_id = 0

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

    def sys_allreduce_batch_add_res(self, tag: str, batch_k: int, prof_slot: int | None = None):
        """ZERO-NCCL Lock-Free Coalesced Pipelined PCIe Pinned-Host FP16 AllReduce + Residual Add!
        Issues ALL K PCIe writes & ALL K PCIe reads back-to-back (v2.u32 for K=2, v2+u32 for K=3, v4.u32 for K=4)
        so ALL K tokens fly in ONE single pipelined PCIe burst instead of K serialized RTT stalls!"""
        l_skip = self.lbl(f"ar_sk_{tag}")
        l_spin = self.lbl(f"ar_sp_{tag}")
        l_nt0 = self.lbl(f"ar_nt0_{tag}")
        self.emit(f"    // --- ZERO-NCCL pipelined sys_allreduce_batch({tag}, B={batch_k}) ---")
        if prof_slot is not None:
            self.emit("    @%p_b0t0 mov.u64 %rd_ts0, %clock64;")
        self.emit(f"    @!%p_b0 bra {l_skip};")
        self.emit("    shl.b32 %r_i0, %r_tid, 3; cvt.u64.u32 %rd_i0, %r_i0;")
        self.emit("    and.b32 %r_tmp0, %r_sys_gen, 3; shl.b32 %r_tmp0, %r_tmp0, 14; cvt.u64.u32 %rd_w0, %r_tmp0; add.u64 %rd_w0, %rd_mailbox, %rd_w0;")
        self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0;")
        # Load ALL K local partials from DRAM back-to-back & convert to FP16x2
        for t in range(batch_k):
            self.emit(f"    ld.global.v2.f32 {{%f_x{2*t}, %f_x{2*t+1}}}, [%rd_tmp0 + {t * 4096}];")
        for t in range(batch_k):
            self.emit(f"    cvt.rn.f16x2.f32 %b_w{t}, %f_x{2*t+1}, %f_x{2*t};")
        # Vectorized coalesced PCIe write-through burst!
        if batch_k == 1:
            self.emit("    shl.b32 %r_tmp1, %r_tid, 2; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w1, %rd_w0, %rd_my_mb_off; add.u64 %rd_w1, %rd_w1, %rd_tmp1;")
            self.emit("    st.global.wt.u32 [%rd_w1], %b_w0;")
        elif batch_k == 2:
            self.emit("    shl.b32 %r_tmp1, %r_tid, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w1, %rd_w0, %rd_my_mb_off; add.u64 %rd_w1, %rd_w1, %rd_tmp1;")
            self.emit("    st.global.wt.v2.u32 [%rd_w1], {%b_w0, %b_w1};")
        elif batch_k == 3:
            self.emit("    shl.b32 %r_tmp1, %r_tid, 3; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w1, %rd_w0, %rd_my_mb_off; add.u64 %rd_w3, %rd_w1, %rd_tmp1;")
            self.emit("    shl.b32 %r_tmp2, %r_tid, 2; cvt.u64.u32 %rd_tmp2, %r_tmp2; add.u64 %rd_w1, %rd_w1, %rd_tmp2;")
            self.emit("    st.global.wt.v2.u32 [%rd_w3], {%b_w0, %b_w1};")
            self.emit("    st.global.wt.u32 [%rd_w1 + 4096], %b_w2;")
        else:  # batch_k == 4
            self.emit("    shl.b32 %r_tmp1, %r_tid, 4; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_w1, %rd_w0, %rd_my_mb_off; add.u64 %rd_w1, %rd_w1, %rd_tmp1;")
            self.emit("    st.global.wt.v4.u32 [%rd_w1], {%b_w0, %b_w1, %b_w2, %b_w3};")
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
        # Vectorized coalesced PCIe read burst — ALL K peer words AND residuals in flight simultaneously!
        self.emit("    add.u64 %rd_tmp3, %rd_residual, %rd_i0;")
        if batch_k == 1:
            self.emit("    add.u64 %rd_w2, %rd_w0, %rd_peer_mb_off; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
            self.emit("    ld.global.cv.u32 %r_a0, [%rd_w2];")
        elif batch_k == 2:
            self.emit("    add.u64 %rd_w2, %rd_w0, %rd_peer_mb_off; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
            self.emit("    ld.global.cv.v2.u32 {%r_a0, %r_a1}, [%rd_w2];")
        elif batch_k == 3:
            self.emit("    add.u64 %rd_w2, %rd_w0, %rd_peer_mb_off; add.u64 %rd_w3, %rd_w2, %rd_tmp1; add.u64 %rd_w2, %rd_w2, %rd_tmp2;")
            self.emit("    ld.global.cv.v2.u32 {%r_a0, %r_a1}, [%rd_w3];")
            self.emit("    ld.global.cv.u32 %r_a2, [%rd_w2 + 4096];")
        else:  # batch_k == 4
            self.emit("    add.u64 %rd_w2, %rd_w0, %rd_peer_mb_off; add.u64 %rd_w2, %rd_w2, %rd_tmp1;")
            self.emit("    ld.global.cv.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w2];")
        for t in range(batch_k):
            self.emit(f"    ld.global.v2.f32 {{%f_w{2*t}, %f_w{2*t+1}}}, [%rd_tmp3 + {t * 4096}];")
        for t in range(batch_k):
            self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %r_a{t}; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1;")
            self.emit(f"    add.f32 %f_x{2*t}, %f_x{2*t}, %f_t0; add.f32 %f_x{2*t}, %f_x{2*t}, %f_w{2*t};")
            self.emit(f"    add.f32 %f_x{2*t+1}, %f_x{2*t+1}, %f_t1; add.f32 %f_x{2*t+1}, %f_x{2*t+1}, %f_w{2*t+1};")
            self.emit(f"    st.global.v2.f32 [%rd_tmp0 + {t * 4096}], {{%f_x{2*t}, %f_x{2*t+1}}};")
        self.emit(f"{l_skip}:")
        self.emit("    @!%p_b0t0 add.u32 %r_sys_gen, %r_sys_gen, 1;")
        if prof_slot is not None:
            self.emit("    @%p_b0t0 mov.u64 %rd_ts1, %clock64; @%p_b0t0 sub.u64 %rd_ts1, %rd_ts1, %rd_ts0;")
            self.emit(f"    @%p_b0t0 add.u64 %rd_pc{prof_slot}, %rd_pc{prof_slot}, %rd_ts1;")
        self.grid_sync(f"ar_{tag}", prof_slot=7 if prof_slot is not None else None)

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

    def unpack_w_word(self, w_u32: str, dst_prefix: str = "%b_w"):
        self.emit(f"    lop3.b32 {dst_prefix}0, {w_u32}, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 {dst_prefix}0, {dst_prefix}0, %b_c6400;")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 4;  lop3.b32 {dst_prefix}1, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 {dst_prefix}1, {dst_prefix}1, %b_c6400;")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 8;  lop3.b32 {dst_prefix}2, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 {dst_prefix}2, {dst_prefix}2, %b_c6400;")
        self.emit(f"    shr.u32 %r_u0, {w_u32}, 12; lop3.b32 {dst_prefix}3, %r_u0, 0x000F000F, 0x64006400, 0xEA; sub.f16x2 {dst_prefix}3, {dst_prefix}3, %b_c6400;")

    def f16x2_finish_lane(self, dst_f32: str, acc_b32: str, sm_u32: str, xsum_f32: str, accum_into: bool = False):
        self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, {acc_b32}; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_t0, %f_t0, %f_t1;")
        self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, {sm_u32}; cvt.f32.f16 %f_w0, %h_tmp0; cvt.f32.f16 %f_w1, %h_tmp1;")
        if accum_into:
            self.emit(f"    fma.rn.f32 {dst_f32}, %f_t0, %f_w0, {dst_f32}; fma.rn.f32 {dst_f32}, {xsum_f32}, %f_w1, {dst_f32};")
        else:
            self.emit(f"    mul.f32 {dst_f32}, %f_t0, %f_w0; fma.rn.f32 {dst_f32}, {xsum_f32}, %f_w1, {dst_f32};")

    def emit_rmsnorm_1024_one(self, tag: str, src_ptr: str, src_is_bf16: bool, norm_w_ptr: str, smem_dst_off: int, xscale_slot: int, save_res_ptr: str | None = None, save_f32_out_ptr: str | None = None):
        self.emit(f"    // --- rmsnorm_1024_one({tag}, slot={xscale_slot}) ---")
        self.emit("    shl.b32 %r_i0, %r_tid, 3; cvt.u64.u32 %rd_i0, %r_i0;")
        if src_is_bf16:
            self.emit(f"    shl.b32 %r_tmp0, %r_tid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, {src_ptr}, %rd_tmp0; ld.global.u32 %r_a0, [%rd_tmp0];")
            self.emit("    shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1;")
        else:
            self.emit(f"    add.u64 %rd_tmp0, {src_ptr}, %rd_i0; ld.global.v2.f32 {{%f_x0, %f_x1}}, [%rd_tmp0];")
        if save_res_ptr is not None:
            l_nr = self.lbl(f"nr_{tag}")
            self.emit(f"    @!%p_b0 bra {l_nr}; add.u64 %rd_tmp0, {save_res_ptr}, %rd_i0; st.global.v2.f32 [%rd_tmp0], {{%f_x0, %f_x1}};")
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
        if save_f32_out_ptr is not None:
            l_nf = self.lbl(f"nf_{tag}")
            self.emit(f"    @!%p_b0 bra {l_nf}; add.u64 %rd_tmp0, {save_f32_out_ptr}, %rd_i0; st.global.v2.f32 [%rd_tmp0], {{%f_x0, %f_x1}};")
            self.emit(f"{l_nf}:")
        self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_acc0, %f_t0, %f_t1;")
        self.warp_reduce_max("%f_acc0")
        l_m1 = self.lbl(f"rm1_{tag}")
        l_m2 = self.lbl(f"rm2_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_m1}; shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_m1}: bar.sync 0;")
        self.emit(f"    @!%p_w0 bra {l_m2}; setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_acc0, 0f38D1B717;")
        self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_max("%f_acc0")
        self.emit(f"    max.f32 %f_acc0, %f_acc0, 0f38D1B717; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_XSCALE + xscale_slot*4}], %f_acc0; rcp.approx.ftz.f32 %f_acc0, %f_acc0; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_INVSCALE + xscale_slot*4}], %f_acc0;")
        self.emit(f"{l_m2}: bar.sync 0;")
        self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {self.S_INVSCALE + xscale_slot*4}]; mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; cvt.rn.f16x2.f32 %b_w0, %f_x1, %f_x0;")
        self.emit("    shr.u32 %r_tmp0, %r_tid, 4; shl.b32 %r_tmp0, %r_tmp0, 4; and.b32 %r_tmp1, %r_tid, 12; shl.b32 %r_tmp1, %r_tmp1, 7; and.b32 %r_tmp2, %r_tid, 3; shl.b32 %r_tmp2, %r_tmp2, 2;")
        self.emit(f"    or.b32 %r_tmp0, %r_tmp0, %r_tmp1; or.b32 %r_tmp0, %r_tmp0, %r_tmp2; add.u32 %r_tmp0, %r_tmp0, {smem_dst_off}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.u32 [%rd_tmp0], %b_w0;")
        self.emit("    bar.sync 0;")

    def emit_load_1024_one(self, tag: str, src_ptr: str, smem_dst_off: int, xscale_slot: int):
        """Load 1024 FP32 (TP=2 sharded attn_out!) -> ZERO-CONFLICT swizzled FP16x2 at smem[smem_dst_off..+2047]."""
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
        self.emit(f"    max.f32 %f_acc0, %f_acc0, 0f38D1B717; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_XSCALE + xscale_slot*4}], %f_acc0; rcp.approx.ftz.f32 %f_acc0, %f_acc0; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_INVSCALE + xscale_slot*4}], %f_acc0;")
        self.emit(f"{l_m2}: bar.sync 0;")
        self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {self.S_INVSCALE + xscale_slot*4}]; mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; cvt.rn.f16x2.f32 %b_w0, %f_x1, %f_x0;")
        self.emit("    shr.u32 %r_tmp0, %r_tid, 4; shl.b32 %r_tmp0, %r_tmp0, 4; and.b32 %r_tmp1, %r_tid, 12; shl.b32 %r_tmp1, %r_tmp1, 7; and.b32 %r_tmp2, %r_tid, 3; shl.b32 %r_tmp2, %r_tmp2, 2;")
        self.emit(f"    or.b32 %r_tmp0, %r_tmp0, %r_tmp1; or.b32 %r_tmp0, %r_tmp0, %r_tmp2; add.u32 %r_tmp0, %r_tmp0, {smem_dst_off}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.u32 [%rd_tmp0], %b_w0;")
        self.emit("    bar.sync 0;")

    def emit_load_1792_one(self, tag: str, src_ptr: str, smem_dst_off: int, xscale_slot: int):
        """Load 1792 FP32 (TP=2 sharded mlp_inter!) -> LINEAR FP16x2 at smem[smem_dst_off..+3583] (ZERO conflicts!)."""
        l_sk1 = self.lbl(f"l17a_{tag}")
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
        self.emit(f"    max.f32 %f_acc0, %f_acc0, 0f38D1B717; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_XSCALE + xscale_slot*4}], %f_acc0; rcp.approx.ftz.f32 %f_acc0, %f_acc0; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_INVSCALE + xscale_slot*4}], %f_acc0;")
        self.emit(f"{l_m2}: bar.sync 0;")
        l_sk2 = self.lbl(f"l17b_{tag}")
        self.emit(f"    setp.ge.u32 %p0, %r_tid, 448; @%p0 bra {l_sk2};")
        self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {self.S_INVSCALE + xscale_slot*4}];")
        self.emit("    mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; mul.f32 %f_x2, %f_x2, %f_t0; mul.f32 %f_x3, %f_x3, %f_t0;")
        self.emit("    cvt.rn.f16x2.f32 %b_w0, %f_x1, %f_x0; cvt.rn.f16x2.f32 %b_w1, %f_x3, %f_x2;")
        self.emit(f"    shl.b32 %r_tmp0, %r_tid, 3; add.u32 %r_tmp0, %r_tmp0, {smem_dst_off}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.v2.u32 [%rd_tmp0], {{%b_w0, %b_w1}};")
        self.emit(f"{l_sk2}: bar.sync 0;")

    def emit_load_mtp_multi_one(self, tag: str, src_ptr: str, n_floats: int):
        """Load 2048 or 3584 FP32 (for replicated MTP B=1!) -> ZERO-CONFLICT swizzled FP16x2 at smem[0..]."""
        assert n_floats in (2048, 3584)
        self.emit("    shl.b32 %r_i0, %r_tid, 4; cvt.u64.u32 %rd_i0, %r_i0;")
        self.emit(f"    add.u64 %rd_tmp0, {src_ptr}, %rd_i0; ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp0];")
        self.emit("    abs.f32 %f_t0, %f_x0; abs.f32 %f_t1, %f_x1; max.f32 %f_acc0, %f_t0, %f_t1;")
        self.emit("    abs.f32 %f_t0, %f_x2; abs.f32 %f_t1, %f_x3; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
        if n_floats == 3584:
            l_sk = self.lbl(f"lm35_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_tid, 384; @%p0 bra {l_sk};")
            self.emit(f"    add.u64 %rd_tmp0, {src_ptr}, %rd_i0; ld.global.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_tmp0 + 8192];")
            self.emit("    abs.f32 %f_t0, %f_x4; abs.f32 %f_t1, %f_x5; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
            self.emit("    abs.f32 %f_t0, %f_x6; abs.f32 %f_t1, %f_x7; max.f32 %f_t0, %f_t0, %f_t1; max.f32 %f_acc0, %f_acc0, %f_t0;")
            self.emit(f"{l_sk}:")
        self.warp_reduce_max("%f_acc0")
        l_m1 = self.lbl(f"lmm1_{tag}")
        l_m2 = self.lbl(f"lmm2_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_m1}; shl.b32 %r_tmp0, %r_warp, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_m1}: bar.sync 0;")
        self.emit(f"    @!%p_w0 bra {l_m2}; setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_acc0, 0f38D1B717;")
        self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_RED2}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_max("%f_acc0")
        self.emit(f"    max.f32 %f_acc0, %f_acc0, 0f38D1B717; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_XSCALE}], %f_acc0; rcp.approx.ftz.f32 %f_acc0, %f_acc0; @%p_lane0 st.shared.f32 [%rd_smem + {self.S_INVSCALE}], %f_acc0;")
        self.emit(f"{l_m2}: bar.sync 0;")
        self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {self.S_INVSCALE}];")
        self.emit("    mul.f32 %f_x0, %f_x0, %f_t0; mul.f32 %f_x1, %f_x1, %f_t0; mul.f32 %f_x2, %f_x2, %f_t0; mul.f32 %f_x3, %f_x3, %f_t0;")
        self.emit("    cvt.rn.f16x2.f32 %b_w0, %f_x1, %f_x0; cvt.rn.f16x2.f32 %b_w1, %f_x3, %f_x2;")
        self.emit("    shr.u32 %r_tmp0, %r_tid, 7; shl.b32 %r_tmp0, %r_tmp0, 10; and.b32 %r_tmp1, %r_tid, 2; shl.b32 %r_tmp1, %r_tmp1, 8; and.b32 %r_tmp2, %r_tid, 124; shl.b32 %r_tmp2, %r_tmp2, 2; and.b32 %r_tmp3, %r_tid, 1; shl.b32 %r_tmp3, %r_tmp3, 3;")
        self.emit("    or.b32 %r_tmp0, %r_tmp0, %r_tmp1; or.b32 %r_tmp2, %r_tmp2, %r_tmp3; or.b32 %r_tmp0, %r_tmp0, %r_tmp2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.v2.u32 [%rd_tmp0], {%b_w0, %b_w1};")
        if n_floats == 3584:
            l_sk2 = self.lbl(f"lm35s_{tag}")
            self.emit(f"    setp.ge.u32 %p0, %r_tid, 384; @%p0 bra {l_sk2};")
            self.emit("    mul.f32 %f_x4, %f_x4, %f_t0; mul.f32 %f_x5, %f_x5, %f_t0; mul.f32 %f_x6, %f_x6, %f_t0; mul.f32 %f_x7, %f_x7, %f_t0;")
            self.emit("    cvt.rn.f16x2.f32 %b_w0, %f_x5, %f_x4; cvt.rn.f16x2.f32 %b_w1, %f_x7, %f_x6; st.shared.v2.u32 [%rd_tmp0 + 4096], {%b_w0, %b_w1};")
            self.emit(f"{l_sk2}:")
        self.emit("    bar.sync 0;")

    def emit_matvec_w4_k1024_batch(self, tag: str, batch_k: int, q4_ptr: str, sm_ptr: str, out_ptr: str, out_stride_bytes: int, out_dim: int, mode: str = "plain", force_2row: bool = False):
        self.emit(f"    // --- matvec_w4_k1024_batch({tag}, B={batch_k}, N={out_dim}, mode={mode}) ---")
        for t in range(batch_k):
            self.emit(f"    ld.shared.f32 %f_sc{t}, [%rd_smem + {self.S_XSCALE + t*4}];")
        self.emit("    add.u64 %rd_sx, %rd_smem, %rd_lane16;")
        for t in range(batch_k):
            self.emit("    mov.b32 %b_acc0, 0;")
            for wi in range(4):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {t*2048 + wi*512}];")
                for k in range(4):
                    self.emit(f"    add.f16x2 %b_acc0, %b_acc0, %r_x{k};")
            self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %b_acc0; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_xs{t}, %f_t0, %f_t1;")
        self.emit("    shr.u32 %r_j, %r_lane, 2; shl.b32 %r_j, %r_j, 2;")
        self.emit("    mul.lo.u32 %r_tmp0, %r_bid, 16; add.u32 %r_p, %r_tmp0, %r_warp; mul.lo.u32 %r_ppc, %r_nctas, 16;")

        if batch_k == 1 and not force_2row:
            num_q = (out_dim // 2) if mode == "silu_mul" else (out_dim // 4)
            l_lp = self.lbl(f"w4q_{tag}")
            l_dn = self.lbl(f"w4qd_{tag}")
            self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, {num_q}; @%p0 bra {l_dn};")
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
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi*512}];")
                for ri, ar in enumerate(["%r_a", "%r_b", "%r_c", "%r_d"]):
                    self.unpack_w_word(f"{ar}{wi}", "%b_w")
                    self.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w0, %r_x0, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w1, %r_x1, %b_acc{ri};")
                    self.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w2, %r_x2, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w3, %r_x3, %b_acc{ri};")
            for ri in range(4):
                self.f16x2_finish_lane(f"%f_acc{ri}", f"%b_acc{ri}", f"%r_sm{ri}", "%f_xs0", accum_into=False)
                self.warp_reduce_sum(f"%f_acc{ri}")
            l_ns = self.lbl(f"w4qns_{tag}")
            self.emit(f"    @!%p_lane0 bra {l_ns};")
            for ri in range(4):
                self.emit(f"    mul.f32 %f_acc{ri}, %f_acc{ri}, %f_sc0;")
            if mode == "plain":
                self.emit(f"    mul.wide.u32 %rd_tmp0, %r_row0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0; st.global.v4.f32 [%rd_tmp0], {{%f_acc0, %f_acc1, %f_acc2, %f_acc3}};")
            else:
                self.fast_silu("%f_acc0", "%f_acc0", "%f_w0"); self.emit("    mul.f32 %f_acc0, %f_acc0, %f_acc1;")
                self.fast_silu("%f_acc2", "%f_acc2", "%f_w0"); self.emit("    mul.f32 %f_acc2, %f_acc2, %f_acc3;")
                self.emit(f"    shl.b32 %r_tmp0, %r_p, 1; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0; st.global.v2.f32 [%rd_tmp0], {{%f_acc0, %f_acc2}};")
            self.emit(f"{l_ns}: add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
            self.emit(f"{l_dn}:")
            return

        num_p = out_dim if mode == "silu_mul" else (out_dim // 2)
        l_lp = self.lbl(f"w4b_{tag}")
        l_dn = self.lbl(f"w4bd_{tag}")
        self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, {num_p}; @%p0 bra {l_dn};")
        self.emit("    shl.b32 %r_row0, %r_p, 1;")
        self.emit(f"    mul.wide.u32 %rd_w0, %r_row0, 512; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
        self.emit(f"    mul.wide.u32 %rd_w2, %r_row0, 32;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
        self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0];")
        self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
        self.emit("    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + 0]; ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + 32];")
        for t in range(batch_k):
            self.emit(f"    mov.b32 %b_acc{t}, 0; mov.b32 %b_ucc{t}, 0;")
        for wi in range(4):
            self.unpack_w_word(f"%r_a{wi}", "%b_w")
            self.unpack_w_word(f"%r_b{wi}", "%b_wb")
            for t in range(batch_k):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {t*2048 + wi*512}];")
                self.emit(f"    fma.rn.f16x2 %b_acc{t}, %b_w0, %r_x0, %b_acc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb0, %r_x0, %b_ucc{t};")
                self.emit(f"    fma.rn.f16x2 %b_acc{t}, %b_w1, %r_x1, %b_acc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb1, %r_x1, %b_ucc{t};")
                self.emit(f"    fma.rn.f16x2 %b_acc{t}, %b_w2, %r_x2, %b_acc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb2, %r_x2, %b_ucc{t};")
                self.emit(f"    fma.rn.f16x2 %b_acc{t}, %b_w3, %r_x3, %b_acc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb3, %r_x3, %b_ucc{t};")
        for t in range(batch_k):
            self.f16x2_finish_lane(f"%f_acc{t}", f"%b_acc{t}", "%r_sm0", f"%f_xs{t}", accum_into=False)
            self.f16x2_finish_lane(f"%f_ucc{t}", f"%b_ucc{t}", "%r_sm1", f"%f_xs{t}", accum_into=False)
            self.warp_reduce_sum(f"%f_acc{t}")
            self.warp_reduce_sum(f"%f_ucc{t}")
        l_ns = self.lbl(f"w4bns_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_ns};")
        if mode == "plain":
            self.emit(f"    mul.wide.u32 %rd_tmp0, %r_row0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0;")
            for t in range(batch_k):
                self.emit(f"    mul.f32 %f_acc{t}, %f_acc{t}, %f_sc{t}; mul.f32 %f_ucc{t}, %f_ucc{t}, %f_sc{t};")
                self.emit(f"    st.global.v2.f32 [%rd_tmp0 + {t*out_stride_bytes}], {{%f_acc{t}, %f_ucc{t}}};")
        else:
            self.emit(f"    mul.wide.u32 %rd_tmp0, %r_p, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0;")
            for t in range(batch_k):
                self.emit(f"    mul.f32 %f_acc{t}, %f_acc{t}, %f_sc{t}; mul.f32 %f_ucc{t}, %f_ucc{t}, %f_sc{t};")
                self.fast_silu(f"%f_acc{t}", f"%f_acc{t}", "%f_w0")
                self.emit(f"    mul.f32 %f_acc{t}, %f_acc{t}, %f_ucc{t}; st.global.f32 [%rd_tmp0 + {t*out_stride_bytes}], %f_acc{t};")
        self.emit(f"{l_ns}: add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
        self.emit(f"{l_dn}:")

    def emit_matvec_w4_k1792_batch(self, tag: str, batch_k: int, q4_ptr: str, sm_ptr: str, out_ptr: str):
        """2-ROW ZERO-CONFLICT SHARED-WEIGHT B=batch_k W4A16 GEMV for sharded down_proj [1024, 1792] (7 chunks x 256)!"""
        self.emit(f"    // --- matvec_w4_k1792_batch({tag}, B={batch_k}) ---")
        for t in range(batch_k):
            self.emit(f"    ld.shared.f32 %f_sc{t}, [%rd_smem + {self.S_XSCALE + t*4}];")
        # Precompute xsum[t][ci] into SMEM[S_XSUM + (t*7 + ci)*128 + lane*4]
        self.emit("    add.u64 %rd_sx, %rd_smem, %rd_lane16;")
        l_xs = self.lbl(f"xs17_{tag}")
        self.emit(f"    @!%p_w0 bra {l_xs};")
        self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_XSUM}; cvt.u64.u32 %rd_w3, %r_tmp0; add.u64 %rd_w3, %rd_smem, %rd_w3;")
        for t in range(batch_k):
            for ci in range(7):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {t*3584 + ci*512}];")
                self.emit("    add.f16x2 %b_acc0, %r_x0, %r_x1; add.f16x2 %b_acc1, %r_x2, %r_x3; add.f16x2 %b_acc0, %b_acc0, %b_acc1;")
                self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %b_acc0; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_t0, %f_t0, %f_t1; st.shared.f32 [%rd_w3 + {(t*7+ci)*128}], %f_t0;")
        self.emit(f"{l_xs}: bar.sync 0;")
        self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; add.u32 %r_tmp0, %r_tmp0, {self.S_XSUM}; cvt.u64.u32 %rd_w3, %r_tmp0; add.u64 %rd_w3, %rd_smem, %rd_w3;")
        self.emit("    shr.u32 %r_j, %r_lane, 4; shl.b32 %r_j, %r_j, 2;")
        self.emit("    mul.lo.u32 %r_tmp0, %r_bid, 16; add.u32 %r_p, %r_tmp0, %r_warp; mul.lo.u32 %r_ppc, %r_nctas, 16;")

        l_lp = self.lbl(f"m17b_{tag}")
        l_dn = self.lbl(f"m17bd_{tag}")
        self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, 512; @%p0 bra {l_dn};")
        self.emit("    shl.b32 %r_row0, %r_p, 1;")
        self.emit(f"    mul.wide.u32 %rd_w0, %r_row0, 896; add.u64 %rd_w0, {q4_ptr}, %rd_w0; shl.b32 %r_tmp0, %r_lane, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp0;")
        self.emit(f"    mul.wide.u32 %rd_w2, %r_row0, 56;  add.u64 %rd_w2, {sm_ptr}, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
        for t in range(batch_k):
            self.emit(f"    mov.f32 %f_acc{t}, 0f00000000; mov.f32 %f_ucc{t}, 0f00000000;")

        for ci in range(7):
            self.emit(f"    ld.global.L1::no_allocate.u32 %r_a0, [%rd_w0 + {ci*128}]; ld.global.L1::no_allocate.u32 %r_b0, [%rd_w0 + {ci*128 + 896}];")
            self.emit(f"    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + {ci*8}];  ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + {ci*8 + 56}];")
            self.unpack_w_word("%r_a0", "%b_w")
            self.unpack_w_word("%r_b0", "%b_wb")
            for t in range(batch_k):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {t*3584 + ci*512}];")
                self.emit(f"    mul.f16x2 %b_acc{t}, %b_w0, %r_x0; fma.rn.f16x2 %b_acc{t}, %b_w1, %r_x1, %b_acc{t}; fma.rn.f16x2 %b_acc{t}, %b_w2, %r_x2, %b_acc{t}; fma.rn.f16x2 %b_acc{t}, %b_w3, %r_x3, %b_acc{t};")
                self.emit(f"    mul.f16x2 %b_ucc{t}, %b_wb0, %r_x0; fma.rn.f16x2 %b_ucc{t}, %b_wb1, %r_x1, %b_ucc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb2, %r_x2, %b_ucc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb3, %r_x3, %b_ucc{t};")
                self.emit(f"    ld.shared.f32 %f_xs0, [%rd_w3 + {(t*7+ci)*128}];")
                self.f16x2_finish_lane(f"%f_acc{t}", f"%b_acc{t}", "%r_sm0", "%f_xs0", accum_into=True)
                self.f16x2_finish_lane(f"%f_ucc{t}", f"%b_ucc{t}", "%r_sm1", "%f_xs0", accum_into=True)

        for t in range(batch_k):
            self.warp_reduce_sum(f"%f_acc{t}")
            self.warp_reduce_sum(f"%f_ucc{t}")
        l_ns = self.lbl(f"m17bns_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_ns}; mul.wide.u32 %rd_tmp0, %r_row0, 4; add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0;")
        for t in range(batch_k):
            self.emit(f"    mul.f32 %f_acc{t}, %f_acc{t}, %f_sc{t}; mul.f32 %f_ucc{t}, %f_ucc{t}, %f_sc{t}; st.global.v2.f32 [%rd_tmp0 + {t*4096}], {{%f_acc{t}, %f_ucc{t}}};")
        self.emit(f"{l_ns}: add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
        self.emit(f"{l_dn}:")

    def emit_matvec_w4_mtp_kmulti_b1(self, tag: str, q4_ptr: str, sm_ptr: str, out_ptr: str, res_ptr: str | None, in_dim: int):
        """2-ROW ZERO-CONFLICT B=1 GEMV for replicated MTP fc (2048), o_proj (2048), down_proj (3584)."""
        n_chunks = in_dim // 512
        row_q4_b = in_dim // 2
        row_sm_b = (in_dim // 128) * 4
        self.emit(f"    ld.shared.f32 %f_sc0, [%rd_smem + {self.S_XSCALE}]; add.u64 %rd_sx, %rd_smem, %rd_lane16;")
        self.emit("    shr.u32 %r_j, %r_lane, 3; shl.b32 %r_j, %r_j, 2;")
        self.emit("    mul.lo.u32 %r_tmp0, %r_bid, 16; add.u32 %r_p, %r_tmp0, %r_warp; mul.lo.u32 %r_ppc, %r_nctas, 16;")
        l_lp = self.lbl(f"mtp_m_{tag}")
        l_dn = self.lbl(f"mtp_md_{tag}")
        self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, 512; @%p0 bra {l_dn};")
        self.emit("    shl.b32 %r_row0, %r_p, 1;")
        self.emit(f"    mul.wide.u32 %rd_w0, %r_row0, {row_q4_b}; add.u64 %rd_w0, {q4_ptr}, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane8;")
        self.emit(f"    mul.wide.u32 %rd_w2, %r_row0, {row_sm_b}; add.u64 %rd_w2, {sm_ptr}, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_ucc0, 0f00000000;")
        for ci in range(n_chunks):
            self.emit(f"    ld.global.L1::no_allocate.v2.u32 {{%r_a0, %r_a1}}, [%rd_w0 + {ci*256}]; ld.global.L1::no_allocate.v2.u32 {{%r_b0, %r_b1}}, [%rd_w0 + {ci*256 + row_q4_b}];")
            self.emit(f"    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + {ci*16}]; ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + {ci*16 + row_sm_b}];")
            self.emit("    mov.b32 %b_acc0, 0; mov.b32 %b_ucc0, 0; mov.b32 %b_acc1, 0;")
            for wi in range(2):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {ci*1024 + wi*512}];")
                for k in range(4):
                    self.emit(f"    add.f16x2 %b_acc1, %b_acc1, %r_x{k};")
                self.unpack_w_word(f"%r_a{wi}", "%b_w")
                self.emit("    fma.rn.f16x2 %b_acc0, %b_w0, %r_x0, %b_acc0; fma.rn.f16x2 %b_acc0, %b_w1, %r_x1, %b_acc0; fma.rn.f16x2 %b_acc0, %b_w2, %r_x2, %b_acc0; fma.rn.f16x2 %b_acc0, %b_w3, %r_x3, %b_acc0;")
                self.unpack_w_word(f"%r_b{wi}", "%b_w")
                self.emit("    fma.rn.f16x2 %b_ucc0, %b_w0, %r_x0, %b_ucc0; fma.rn.f16x2 %b_ucc0, %b_w1, %r_x1, %b_ucc0; fma.rn.f16x2 %b_ucc0, %b_w2, %r_x2, %b_ucc0; fma.rn.f16x2 %b_ucc0, %b_w3, %r_x3, %b_ucc0;")
            self.emit("    mov.b32 {%h_tmp0, %h_tmp1}, %b_acc1; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_xs0, %f_t0, %f_t1;")
            self.f16x2_finish_lane("%f_acc0", "%b_acc0", "%r_sm0", "%f_xs0", accum_into=True)
            self.f16x2_finish_lane("%f_ucc0", "%b_ucc0", "%r_sm1", "%f_xs0", accum_into=True)
        self.warp_reduce_sum("%f_acc0"); self.warp_reduce_sum("%f_ucc0")
        l_ns = self.lbl(f"mtp_mns_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_ns}; mul.f32 %f_acc0, %f_acc0, %f_sc0; mul.f32 %f_ucc0, %f_ucc0, %f_sc0; mul.wide.u32 %rd_tmp0, %r_row0, 4;")
        if res_ptr is not None:
            self.emit(f"    add.u64 %rd_tmp1, {res_ptr}, %rd_tmp0; ld.global.v2.f32 {{%f_w0, %f_w1}}, [%rd_tmp1]; add.f32 %f_acc0, %f_acc0, %f_w0; add.f32 %f_ucc0, %f_ucc0, %f_w1;")
        self.emit(f"    add.u64 %rd_tmp1, {out_ptr}, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_acc0, %f_ucc0}};")
        self.emit(f"{l_ns}: add.u32 %r_p, %r_p, %r_ppc; bra {l_lp};")
        self.emit(f"{l_dn}:")

    def emit_sharded_lm_head_batch(self, tag: str, batch_k: int, local_vocab_n: int, out_pred_base: str):
        """SHARDED TP=2 B=batch_k W4A16 LM_HEAD + ZERO-NCCL PCIe ARGMAX EXCHANGE!
        local_vocab_n = 16384 (for exact top-32K draft!) or 124160 (for exact full 248,320 verify!)."""
        self.emit(f"    // --- sharded_lm_head({tag}, B={batch_k}, local_V={local_vocab_n}) ---")
        self.emit("    add.u64 %rd_sx, %rd_smem, %rd_lane16;")
        for t in range(batch_k):
            self.emit("    mov.b32 %b_acc0, 0;")
            for wi in range(4):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {t*2048 + wi*512}];")
                for k in range(4):
                    self.emit(f"    add.f16x2 %b_acc0, %b_acc0, %r_x{k};")
            self.emit(f"    mov.b32 {{%h_tmp0, %h_tmp1}}, %b_acc0; cvt.f32.f16 %f_t0, %h_tmp0; cvt.f32.f16 %f_t1, %h_tmp1; add.f32 %f_xs{t}, %f_t0, %f_t1;")
        self.emit("    shr.u32 %r_j, %r_lane, 2; shl.b32 %r_j, %r_j, 2;")
        for t in range(batch_k):
            self.emit(f"    mov.f32 %f_bv{t}, 0fF193E594; mov.u32 %r_bi{t}, 0;")

        if batch_k == 1:
            n_q = local_vocab_n // 4
            self.emit(f"    add.u32 %r_tmp0, %r_nctas_m1, {n_q}; div.u32 %r_ppc, %r_tmp0, %r_nctas; mul.lo.u32 %r_pstart, %r_bid, %r_ppc; add.u32 %r_pend, %r_pstart, %r_ppc; min.u32 %r_pend, %r_pend, {n_q}; add.u32 %r_p, %r_pstart, %r_warp;")
            l_lp = self.lbl(f"slm1_{tag}")
            l_dn = self.lbl(f"slm1d_{tag}")
            self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, %r_pend; @%p0 bra {l_dn};")
            self.emit("    shl.b32 %r_row0, %r_p, 2; mul.wide.u32 %rd_w0, %r_row0, 512; add.u64 %rd_w0, %rd_lm_q4, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit("    mul.wide.u32 %rd_w2, %r_row0, 32; add.u64 %rd_w2, %rd_lm_sm, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0]; ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_c0, %r_c1, %r_c2, %r_c3}, [%rd_w0 + 1024]; ld.global.L1::no_allocate.v4.u32 {%r_d0, %r_d1, %r_d2, %r_d3}, [%rd_w0 + 1536];")
            self.emit("    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + 0]; ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + 32]; ld.global.L1::no_allocate.u32 %r_sm2, [%rd_w2 + 64]; ld.global.L1::no_allocate.u32 %r_sm3, [%rd_w2 + 96];")
            self.emit("    mov.b32 %b_acc0, 0; mov.b32 %b_acc1, 0; mov.b32 %b_acc2, 0; mov.b32 %b_acc3, 0;")
            for wi in range(4):
                self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {wi*512}];")
                for ri, ar in enumerate(["%r_a", "%r_b", "%r_c", "%r_d"]):
                    self.unpack_w_word(f"{ar}{wi}", "%b_w")
                    self.emit(f"    fma.rn.f16x2 %b_acc{ri}, %b_w0, %r_x0, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w1, %r_x1, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w2, %r_x2, %b_acc{ri}; fma.rn.f16x2 %b_acc{ri}, %b_w3, %r_x3, %b_acc{ri};")
            for ri in range(4):
                self.f16x2_finish_lane(f"%f_acc{ri}", f"%b_acc{ri}", f"%r_sm{ri}", "%f_xs0", accum_into=False)
                self.warp_reduce_sum(f"%f_acc{ri}")
            l_u = self.lbl(f"slm1u_{tag}")
            self.emit(f"    @!%p_lane0 bra {l_u};")
            self.emit("    setp.gt.f32 %p0, %f_acc0, %f_bv0; @%p0 mov.f32 %f_bv0, %f_acc0; @%p0 mov.u32 %r_bi0, %r_row0;")
            for ri in (1, 2, 3):
                self.emit(f"    add.u32 %r_tmp0, %r_row0, {ri}; setp.gt.f32 %p0, %f_acc{ri}, %f_bv0; @%p0 mov.f32 %f_bv0, %f_acc{ri}; @%p0 mov.u32 %r_bi0, %r_tmp0;")
            self.emit(f"{l_u}: add.u32 %r_p, %r_p, 16; bra {l_lp};")
            self.emit(f"{l_dn}:")
        else:
            n_p = local_vocab_n // 2
            self.emit(f"    add.u32 %r_tmp0, %r_nctas_m1, {n_p}; div.u32 %r_ppc, %r_tmp0, %r_nctas; mul.lo.u32 %r_pstart, %r_bid, %r_ppc; add.u32 %r_pend, %r_pstart, %r_ppc; min.u32 %r_pend, %r_pend, {n_p}; add.u32 %r_p, %r_pstart, %r_warp;")
            l_lp = self.lbl(f"slmb_{tag}")
            l_dn = self.lbl(f"slmbd_{tag}")
            self.emit(f"{l_lp}: setp.ge.u32 %p0, %r_p, %r_pend; @%p0 bra {l_dn};")
            self.emit("    shl.b32 %r_row0, %r_p, 1; mul.wide.u32 %rd_w0, %r_row0, 512; add.u64 %rd_w0, %rd_lm_q4, %rd_w0; add.u64 %rd_w0, %rd_w0, %rd_lane16;")
            self.emit("    mul.wide.u32 %rd_w2, %r_row0, 32; add.u64 %rd_w2, %rd_lm_sm, %rd_w2; cvt.u64.u32 %rd_tmp0, %r_j; add.u64 %rd_w2, %rd_w2, %rd_tmp0;")
            self.emit("    ld.global.L1::no_allocate.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w0 + 0]; ld.global.L1::no_allocate.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w0 + 512];")
            self.emit("    ld.global.L1::no_allocate.u32 %r_sm0, [%rd_w2 + 0]; ld.global.L1::no_allocate.u32 %r_sm1, [%rd_w2 + 32];")
            for t in range(batch_k):
                self.emit(f"    mov.b32 %b_acc{t}, 0; mov.b32 %b_ucc{t}, 0;")
            for wi in range(4):
                self.unpack_w_word(f"%r_a{wi}", "%b_w")
                self.unpack_w_word(f"%r_b{wi}", "%b_wb")
                for t in range(batch_k):
                    self.emit(f"    ld.shared.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_sx + {t*2048 + wi*512}];")
                    self.emit(f"    fma.rn.f16x2 %b_acc{t}, %b_w0, %r_x0, %b_acc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb0, %r_x0, %b_ucc{t};")
                    self.emit(f"    fma.rn.f16x2 %b_acc{t}, %b_w1, %r_x1, %b_acc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb1, %r_x1, %b_ucc{t};")
                    self.emit(f"    fma.rn.f16x2 %b_acc{t}, %b_w2, %r_x2, %b_acc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb2, %r_x2, %b_ucc{t};")
                    self.emit(f"    fma.rn.f16x2 %b_acc{t}, %b_w3, %r_x3, %b_acc{t}; fma.rn.f16x2 %b_ucc{t}, %b_wb3, %r_x3, %b_ucc{t};")
            for t in range(batch_k):
                self.f16x2_finish_lane(f"%f_acc{t}", f"%b_acc{t}", "%r_sm0", f"%f_xs{t}", accum_into=False)
                self.f16x2_finish_lane(f"%f_ucc{t}", f"%b_ucc{t}", "%r_sm1", f"%f_xs{t}", accum_into=False)
                self.warp_reduce_sum(f"%f_acc{t}"); self.warp_reduce_sum(f"%f_ucc{t}")
            l_u = self.lbl(f"slmbu_{tag}")
            self.emit(f"    @!%p_lane0 bra {l_u}; add.u32 %r_tmp0, %r_row0, 1;")
            for t in range(batch_k):
                self.emit(f"    setp.gt.f32 %p0, %f_acc{t}, %f_bv{t}; @%p0 mov.f32 %f_bv{t}, %f_acc{t}; @%p0 mov.u32 %r_bi{t}, %r_row0;")
                self.emit(f"    setp.gt.f32 %p0, %f_ucc{t}, %f_bv{t}; @%p0 mov.f32 %f_bv{t}, %f_ucc{t}; @%p0 mov.u32 %r_bi{t}, %r_tmp0;")
            self.emit(f"{l_u}: add.u32 %r_p, %r_p, 16; bra {l_lp};")
            self.emit(f"{l_dn}:")

        # Reduce local CTA argmax per t
        for t in range(batch_k):
            l_ws = self.lbl(f"slmws_{tag}_{t}")
            l_cd = self.lbl(f"slmcd_{tag}_{t}")
            self.emit(f"    @!%p_lane0 bra {l_ws}; shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.f32 [%rd_tmp0 + {self.S_RED}], %f_bv{t}; st.shared.u32 [%rd_tmp0 + {self.S_IDX}], %r_bi{t};")
            self.emit(f"{l_ws}: bar.sync 0; @!%p_w0 bra {l_cd}; setp.lt.u32 %p0, %r_lane, 16; mov.f32 %f_bv{t}, 0fF193E594; mov.u32 %r_bi{t}, 0;")
            self.emit(f"    shl.b32 %r_tmp0, %r_lane, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; @%p0 ld.shared.f32 %f_bv{t}, [%rd_tmp0 + {self.S_RED}]; @%p0 ld.shared.u32 %r_bi{t}, [%rd_tmp0 + {self.S_IDX}];")
            for off in (8, 4, 2, 1):
                self.emit(f"    mov.b32 %r_sh0, %f_bv{t}; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_cand_val, %r_sh1; shfl.sync.bfly.b32 %r_cand_idx, %r_bi{t}, {off}, 31, 0xffffffff;")
                self.emit(f"    setp.gt.f32 %p0, %f_cand_val, %f_bv{t}; @%p0 mov.f32 %f_bv{t}, %f_cand_val; @%p0 mov.u32 %r_bi{t}, %r_cand_idx;")
            self.emit(f"    @!%p_lane0 bra {l_cd}; mul.wide.u32 %rd_tmp0, %r_bid, 4; add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0; st.global.f32 [%rd_tmp1 + {t*1024}], %f_bv{t}; add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0; st.global.u32 [%rd_tmp1 + {t*1024}], %r_bi{t};")
            self.emit(f"{l_cd}: bar.sync 0;")
        self.grid_sync(f"slm_{tag}", prof_slot=7)

        # CTA 0 warp 0 reduces across local CTAs, maps local -> global vocab ID, exchanges across PCIe with peer GPU!
        l_fd = self.lbl(f"slmfd_{tag}")
        l_sp = self.lbl(f"slmsp_{tag}")
        self.emit(f"    @!%p_b0 bra {l_fd}; @!%p_w0 bra {l_fd};")
        for t in range(batch_k):
            l_gl = self.lbl(f"slmgl_{tag}_{t}")
            l_gd = self.lbl(f"slmgd_{tag}_{t}")
            self.emit(f"    mov.f32 %f_bv{t}, 0fF193E594; mov.u32 %r_bi{t}, 0; mov.u32 %r_k, %r_lane;")
            self.emit(f"{l_gl}: setp.ge.u32 %p0, %r_k, %r_nctas; @%p0 bra {l_gd};")
            self.emit(f"    mul.wide.u32 %rd_tmp0, %r_k, 4; add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0; ld.global.f32 %f_cand_val, [%rd_tmp1 + {t*1024}]; add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0; ld.global.u32 %r_cand_idx, [%rd_tmp1 + {t*1024}];")
            self.emit(f"    setp.gt.f32 %p0, %f_cand_val, %f_bv{t}; @%p0 mov.f32 %f_bv{t}, %f_cand_val; @%p0 mov.u32 %r_bi{t}, %r_cand_idx; add.u32 %r_k, %r_k, 32; bra {l_gl};")
            self.emit(f"{l_gd}:")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    mov.b32 %r_sh0, %f_bv{t}; shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff; mov.b32 %f_cand_val, %r_sh1; shfl.sync.bfly.b32 %r_cand_idx, %r_bi{t}, {off}, 31, 0xffffffff;")
                self.emit(f"    setp.gt.f32 %p0, %f_cand_val, %f_bv{t}; @%p0 mov.f32 %f_bv{t}, %f_cand_val; @%p0 mov.u32 %r_bi{t}, %r_cand_idx;")
        # Lane 0 maps ALL batch_k local IDs -> global IDs and exchanges ALL K pairs in ONE PCIe sync!
        self.emit(f"    @!%p_lane0 bra {l_fd};")
        self.emit("    and.b32 %r_tmp0, %r_sys_gen, 3; shl.b32 %r_tmp0, %r_tmp0, 7; cvt.u64.u32 %rd_w0, %r_tmp0; add.u64 %rd_w0, %rd_w0, 65792; add.u64 %rd_w0, %rd_mailbox, %rd_w0;")
        self.emit("    mul.wide.u32 %rd_tmp0, %r_rank, 64; add.u64 %rd_w1, %rd_w0, %rd_tmp0;")
        for t in range(batch_k):
            self.emit(f"    setp.lt.u32 %p0, %r_bi{t}, 16384; setp.eq.u32 %p1, %r_rank, 0; selp.u32 %r_tmp0, 0, 16384, %p1; selp.u32 %r_tmp1, 16384, 124160, %p1; selp.u32 %r_tmp2, %r_tmp0, %r_tmp1, %p0; add.u32 %r_bi{t}, %r_bi{t}, %r_tmp2;")
            self.emit(f"    st.global.wt.f32 [%rd_w1 + {t*8}], %f_bv{t}; st.global.wt.u32 [%rd_w1 + {t*8 + 4}], %r_bi{t};")
        self.emit("    fence.acq_rel.sys; add.u32 %r_sys_gen, %r_sys_gen, 1; st.global.release.sys.u32 [%rd_my_flag], %r_sys_gen;")
        self.emit(f"{l_sp}: ld.global.acquire.sys.u32 %r_tmp0, [%rd_peer_flag]; setp.lt.u32 %p0, %r_tmp0, %r_sys_gen; @%p0 bra {l_sp};")
        self.emit("    mul.wide.u32 %rd_tmp0, %r_peer, 64; add.u64 %rd_w2, %rd_w0, %rd_tmp0;")
        for t in range(batch_k):
            self.emit(f"    ld.global.cv.f32 %f_cand_val, [%rd_w2 + {t*8}]; ld.global.cv.u32 %r_cand_idx, [%rd_w2 + {t*8 + 4}];")
            self.emit(f"    setp.gt.f32 %p0, %f_cand_val, %f_bv{t}; setp.eq.f32 %p1, %f_cand_val, %f_bv{t}; setp.lt.and.u32 %p1, %r_cand_idx, %r_bi{t}, %p1; or.pred %p0, %p0, %p1;")
            self.emit(f"    @%p0 mov.f32 %f_bv{t}, %f_cand_val; @%p0 mov.u32 %r_bi{t}, %r_cand_idx;")
            self.emit(f"    st.global.release.gpu.u32 [{out_pred_base} + {t*4}], %r_bi{t};")
        self.emit(f"{l_fd}:")
        self.emit("    @!%p_b0t0 add.u32 %r_sys_gen, %r_sys_gen, 1;")
        self.grid_sync(f"slmd_{tag}", prof_slot=7)

    def emit_fa_p2_p3_one(self, tag: str, is_mtp: bool, subidx_reg: str, pos_reg: str, qkv_ptr: str, qn_ptr: str, kn_ptr: str, attn_out_ptr: str, kv_only: bool = False):
        """FullAttn P2+P3 for EITHER sharded main FA (4 Q + 1 KV) OR replicated MTP (8 Q + 2 KV)!"""
        n_q = 8 if is_mtp else 4
        n_kv = 2 if is_mtp else 1
        k_off = 16384 if is_mtp else 8192
        v_off = 18432 if is_mtp else 9216
        k_base = "%rd_mtp_kcache" if is_mtp else "%rd_kcache_base"
        v_base = "%rd_mtp_vcache" if is_mtp else "%rd_vcache_base"
        fa_max_off = 16384
        fa_sum_off = 16448

        l_p2d = self.lbl(f"fap2d_{tag}")
        l_p2kv = self.lbl(f"fap2kv_{tag}")
        if kv_only:
            self.emit(f"    setp.lt.u32 %p0, %r_bid, {n_q}; @%p0 bra {l_p2d}; setp.ge.u32 %p0, %r_bid, {n_q + n_kv}; @%p0 bra {l_p2d}; @!%p_w0 bra {l_p2d};")
        else:
            self.emit(f"    setp.ge.u32 %p0, %r_bid, {n_q + n_kv}; @%p0 bra {l_p2d}; @!%p_w0 bra {l_p2d};")
        self.emit(f"""    cvt.rn.f32.u32 %f_t0, {pos_reg};
    mul.wide.u32 %rd_tmp0, %r_lane, 4; add.u64 %rd_tmp1, %rd_rope, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1];
    mul.f32 %f_ang, %f_t0, %f_t1; mul.f32 %f_t2, %f_ang, 0f3E22F983; cvt.rni.f32.f32 %f_t2, %f_t2; neg.f32 %f_t2, %f_t2;
    fma.rn.f32 %f_ang, %f_t2, 0f40C90FDB, %f_ang; cos.approx.f32 %f_cv, %f_ang; sin.approx.f32 %f_sv, %f_ang;
""")
        if not kv_only:
            self.emit(f"""    setp.ge.u32 %p1, %r_bid, {n_q}; @%p1 bra {l_p2kv};
    mul.wide.u32 %rd_tmp0, %r_bid, 2048; add.u64 %rd_w0, {qkv_ptr}, %rd_tmp0; mul.wide.u32 %rd_tmp1, %r_lane, 4; add.u64 %rd_w1, %rd_w0, %rd_tmp1; mov.f32 %f_acc0, 0f00000000;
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
    ld.global.f32 %f_w2, [%rd_w2 + 256]; mul.f32 %f_q2, %f_q2, %f_rstd; mul.f32 %f_q2, %f_q2, %f_w2; st.global.f32 [%rd_w1 + 256], %f_q2;
    ld.global.f32 %f_w3, [%rd_w2 + 384]; mul.f32 %f_q3, %f_q3, %f_rstd; mul.f32 %f_q3, %f_q3, %f_w3; st.global.f32 [%rd_w1 + 384], %f_q3;
    ld.global.f32 %f_w4, [%rd_w2 + 512]; mul.f32 %f_q4, %f_q4, %f_rstd; mul.f32 %f_q4, %f_q4, %f_w4; st.global.f32 [%rd_w1 + 512], %f_q4;
    ld.global.f32 %f_w5, [%rd_w2 + 640]; mul.f32 %f_q5, %f_q5, %f_rstd; mul.f32 %f_q5, %f_q5, %f_w5; st.global.f32 [%rd_w1 + 640], %f_q5;
    ld.global.f32 %f_w6, [%rd_w2 + 768]; mul.f32 %f_q6, %f_q6, %f_rstd; mul.f32 %f_q6, %f_q6, %f_w6; st.global.f32 [%rd_w1 + 768], %f_q6;
    ld.global.f32 %f_w7, [%rd_w2 + 896]; mul.f32 %f_q7, %f_q7, %f_rstd; mul.f32 %f_q7, %f_q7, %f_w7; st.global.f32 [%rd_w1 + 896], %f_q7;
    bra {l_p2d};
{l_p2kv}:
""")
        self.emit(f"""    sub.u32 %r_tmp0, %r_bid, {n_q}; mul.wide.u32 %rd_tmp0, %r_tmp0, 1024;
    add.u64 %rd_w0, {qkv_ptr}, {k_off}; add.u64 %rd_w0, %rd_w0, %rd_tmp0; mul.wide.u32 %rd_tmp1, %r_lane, 4; add.u64 %rd_w1, %rd_w0, %rd_tmp1; mov.f32 %f_acc0, 0f00000000;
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
    ld.global.f32 %f_w2, [%rd_w2 + 256]; mul.f32 %f_q2, %f_q2, %f_rstd; mul.f32 %f_q2, %f_q2, %f_w2;
    ld.global.f32 %f_w3, [%rd_w2 + 384]; mul.f32 %f_q3, %f_q3, %f_rstd; mul.f32 %f_q3, %f_q3, %f_w3;
    ld.global.f32 %f_w4, [%rd_w2 + 512]; mul.f32 %f_q4, %f_q4, %f_rstd; mul.f32 %f_q4, %f_q4, %f_w4;
    ld.global.f32 %f_w5, [%rd_w2 + 640]; mul.f32 %f_q5, %f_q5, %f_rstd; mul.f32 %f_q5, %f_q5, %f_w5;
    ld.global.f32 %f_w6, [%rd_w2 + 768]; mul.f32 %f_q6, %f_q6, %f_rstd; mul.f32 %f_q6, %f_q6, %f_w6;
    ld.global.f32 %f_w7, [%rd_w2 + 896]; mul.f32 %f_q7, %f_q7, %f_rstd; mul.f32 %f_q7, %f_q7, %f_w7;
""")
        if is_mtp:
            self.emit(f"    cvt.u64.u32 %rd_tmp2, %r_tmp0; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride; mul.wide.u32 %rd_tmp3, {pos_reg}, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;")
        else:
            self.emit(f"    cvt.u64.u32 %rd_tmp2, {subidx_reg}; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride; mul.wide.u32 %rd_tmp3, {pos_reg}, 512; add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;")
        self.emit(f"    add.u64 %rd_w3, {k_base}, %rd_tmp2; mul.wide.u32 %rd_tmp3, %r_lane, 2; add.u64 %rd_w3, %rd_w3, %rd_tmp3;")
        for k_idx in range(8):
            self.emit(f"    cvt.rn.bf16.f32 %h_tmp0, %f_q{k_idx}; st.global.b16 [%rd_w3 + {k_idx*64}], %h_tmp0;")
        self.emit(f"    add.u64 %rd_w1, {qkv_ptr}, {v_off}; add.u64 %rd_w1, %rd_w1, %rd_tmp0; add.u64 %rd_w1, %rd_w1, %rd_tmp1; add.u64 %rd_w3, {v_base}, %rd_tmp2; add.u64 %rd_w3, %rd_w3, %rd_tmp3;")
        for k_idx in range(8):
            self.emit(f"    ld.global.f32 %f_t0, [%rd_w1 + {k_idx*128}]; cvt.rn.bf16.f32 %h_tmp0, %f_t0; st.global.b16 [%rd_w3 + {k_idx*64}], %h_tmp0;")
        self.emit(f"{l_p2d}:")
        self.grid_sync(f"fap2_{tag}", prof_slot=7)
        if kv_only:
            return

        l_p3d = self.lbl(f"fap3d_{tag}")
        l_kv = self.lbl(f"fakv_{tag}")
        l_kvd = self.lbl(f"fakvd_{tag}")
        l_wst = self.lbl(f"fawst_{tag}")
        self.emit(f"""    setp.ge.u32 %p0, %r_bid, {n_q}; @%p0 bra {l_p3d};
    mul.wide.u32 %rd_tmp0, %r_bid, 2048; add.u64 %rd_w0, {qkv_ptr}, %rd_tmp0; add.u64 %rd_tmp1, %rd_w0, %rd_lane32;
    ld.global.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_tmp1]; ld.global.v4.f32 {{%f_q4, %f_q5, %f_q6, %f_q7}}, [%rd_tmp1 + 16];
""")
        if is_mtp:
            self.emit("    shr.u32 %r_tmp0, %r_bid, 2; cvt.u64.u32 %rd_tmp2, %r_tmp0; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride;")
        else:
            self.emit(f"    cvt.u64.u32 %rd_tmp2, {subidx_reg}; mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride;")
        self.emit(f"""    add.u64 %rd_w1, {k_base}, %rd_tmp2; add.u64 %rd_w1, %rd_w1, %rd_lane16;
    add.u64 %rd_w2, {v_base}, %rd_tmp2; add.u64 %rd_w2, %rd_w2, %rd_lane16;
    mov.f32 %f_maxs, 0fF193E594; mov.f32 %f_sume, 0f00000000;
    mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000; mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000;
    mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000; mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000;
    add.u32 %r_pend, {pos_reg}, 1; mov.u32 %r_p, %r_warp;
    mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w1, %rd_w1, %rd_tmp0; add.u64 %rd_w2, %rd_w2, %rd_tmp0;
{l_kv}:
    setp.ge.u32 %p0, %r_p, %r_pend; @%p0 bra {l_kvd};
    ld.global.cs.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w1]; ld.global.cs.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%rd_w2];
    mov.f32 %f_score, 0f00000000;
""")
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
        self.emit(f"""    add.u32 %r_p, %r_p, 16; add.u64 %rd_w1, %rd_w1, 8192; add.u64 %rd_w2, %rd_w2, 8192; bra {l_kv};
{l_kvd}:
    shl.b32 %r_tmp0, %r_warp, 10; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;
    st.shared.v4.f32 [%rd_tmp0], {{%f_o0, %f_o1, %f_o2, %f_o3}}; st.shared.v4.f32 [%rd_tmp0 + 16], {{%f_o4, %f_o5, %f_o6, %f_o7}};
    @!%p_lane0 bra {l_wst}; shl.b32 %r_tmp0, %r_warp, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + {fa_max_off}], %f_maxs; st.shared.f32 [%rd_tmp0 + {fa_sum_off}], %f_sume;
{l_wst}:
    bar.sync 0; @!%p_w0 bra {l_p3d}; mov.f32 %f_maxs, 0fF193E594;
""")
        for ww in range(16):
            self.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {fa_max_off + ww*4}]; max.f32 %f_maxs, %f_maxs, %f_t0;")
        self.emit("    mov.f32 %f_sume, 0f00000000; mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000; mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000; mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000; mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000; add.u64 %rd_tmp1, %rd_smem, %rd_lane32;")
        for ww in range(16):
            l_skw = self.lbl(f"famw_{tag}_{ww}")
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
        self.emit(f"    mul.wide.u32 %rd_tmp0, %r_bid, 1024; add.u64 %rd_tmp0, {attn_out_ptr}, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32; st.global.v4.f32 [%rd_tmp0], {{%f_o0, %f_o1, %f_o2, %f_o3}}; st.global.v4.f32 [%rd_tmp0 + 16], {{%f_o4, %f_o5, %f_o6, %f_o7}};")
        self.emit(f"{l_p3d}:")
        self.grid_sync(f"fap3_{tag}", prof_slot=7)


def generate_tp2_spec_ptx(spec_k: int = 3, sleep_ns: int = 0) -> str:
    b = PtxTp2SpecBuilder(spec_k=spec_k, sleep_ns=sleep_ns)
    K = spec_k
    QKV_STRIDE = 20480  # >= max(5120*4 = 20480 for MTP, 4112*4 = 16448 for sharded GDN)
    ATTN_STRIDE = 8192  # >= max(2048*4 = 8192 for MTP, 1024*4 = 4096 for sharded main)
    MLP_STRIDE = 14336  # >= max(3584*4 for MTP, 1792*4 for sharded main)

    # Local GPU state offsets (256B aligned, ~15 MB + KV caches):
    #   0: bar_cnt, 4: bar_gen, 12: emitted, 16: spec_steps, 20: acc_len, 24: pos_saved
    #   64: cand[4], 80: pred[4]
    #   256:    g_hidden[4][1024]      = 16,384 B
    #   16640:  g_residual[4][1024]    = 16,384 B
    #   33024:  g_hnorm_out[4][1024]   = 16,384 B
    #   49408:  g_hnorm_prev[1024]     =  4,096 B
    #   53504:  g_mtp_cat[2048]        =  8,192 B
    #   61696:  g_mtp_hid[1024]        =  4,096 B
    #   65792:  g_mtp_res[1024]        =  4,096 B
    #   69888:  g_qkvzba[4][5120]      = 81,920 B (stride 20,480)
    #   151808: g_attn_out[4][2048]    = 32,768 B (stride 8,192)
    #   184576: g_mlp_inter[4][3584]   = 57,344 B (stride 14,336)
    #   241920: g_lm_vals[4][256]      =  4,096 B
    #   246016: g_lm_idxs[4][256]      =  4,096 B
    #   250112: g_prof_out[16] u64     =    128 B
    #   250368: g_dn_commit[2][18][3][8][272] f32 = 940,032 B (stride per buf=470,016, per layer=26,112, per ex=8,704, per head=1,088!)
    #   1190400: g_conv_raw[18][4][3072] f32 = 884,736 B (per layer=49,152, per t=12,288)
    #   2075136: conv_buf[18][3072][4] f32   = 884,736 B (per layer=49,152)
    #   2959872: dn_state[18][8][128][128] f32 = 9,437,184 B (per layer=524,288)
    #   12397056: fa_k_cache[6][1][max_seq][256] bf16
    #   + 6*ls:   fa_v_cache[6][1][max_seq][256] bf16
    #   + 6*ls:   mtp_k_cache[2][max_seq][256] bf16
    #   + 2*ls:   mtp_v_cache[2][max_seq][256] bf16

    b.emit(f""".version 8.0
.target sm_86
.address_size 64

// =============================================================================
// anything-assembly (aasm) v6: ZERO-NCCL 2-GPU FEDERATION (TP=2) + FUSED NATIVE-MTP (K={K})
// 2x RTX 3060 (659 GB/s) | 16K/GPU draft head (27 us!) | 124K/GPU verify head (220 us!)
// 100.000% EXACT GREEDY EQUIVALENCE TO 1-GPU B=1 W4A16 | ZERO NCCL, ZERO PYTORCH!
// =============================================================================

.visible .entry aasm_qwen35_tp2_spec_decode(
    .param .u64 p_weights_base,
    .param .u64 p_state,
    .param .u64 p_mailbox,
    .param .u64 p_in_tokens,
    .param .u64 p_out_tokens,
    .param .u32 p_rank,
    .param .u32 p_prompt_len,
    .param .u32 p_gen_tokens,
    .param .u32 p_max_seq_len,
    .param .u32 p_mode
)
.maxntid 512, 1, 1
{{
    .shared .align 16 .b8 smem[32768];

    .reg .b16 %h_tmp0, %h_tmp1;
    .reg .b32 %b_c6400, %b_w0, %b_w1, %b_w2, %b_w3, %b_wb0, %b_wb1, %b_wb2, %b_wb3;
    .reg .b32 %b_acc0, %b_acc1, %b_acc2, %b_acc3;
    .reg .b32 %b_ucc0, %b_ucc1, %b_ucc2, %b_ucc3;
    .reg .b32 %r_x0, %r_x1, %r_x2, %r_x3;

    .reg .u32 %r_tid, %r_bid, %r_nctas, %r_nctas_m1, %r_warp, %r_lane;
    .reg .u32 %r_rank, %r_peer, %r_local_gen, %r_sys_gen;
    .reg .u32 %r_prompt_len, %r_gen_tokens, %r_max_seq_len, %r_mode;
    .reg .u32 %r_pos, %r_emitted, %r_spec_steps, %r_prev_ex, %r_acc_len, %r_dstep;
    .reg .u32 %r_layer, %r_ltype, %r_subidx, %r_tpos, %r_mpos;
    .reg .u32 %r_ppc, %r_pstart, %r_pend, %r_p, %r_row0, %r_j, %r_k, %r_i0, %r_ch, %r_s3, %r_st;
    .reg .u32 %r_tok0, %r_tok1, %r_tok3, %r_bi0, %r_bi1, %r_bi2, %r_bi3, %r_cand_idx;
    .reg .u32 %r_tmp0, %r_tmp1, %r_tmp2, %r_tmp3, %r_sh0, %r_sh1, %r_u0, %r_u1;
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3, %r_b0, %r_b1, %r_b2, %r_b3;
    .reg .u32 %r_c0, %r_c1, %r_c2, %r_c3, %r_d0, %r_d1, %r_d2, %r_d3;
    .reg .u32 %r_sm0, %r_sm1, %r_sm2, %r_sm3;

    .reg .u64 %rd_wbase, %rd_state, %rd_mailbox, %rd_in_toks, %rd_out_toks, %rd_smem;
    .reg .u64 %rd_my_mb_off, %rd_peer_mb_off, %rd_my_flag, %rd_peer_flag;
    .reg .u64 %rd_embed, %rd_fnorm, %rd_rope, %rd_desc_base, %rd_desc, %rd_mtp_desc, %rd_lm_q4, %rd_lm_sm;
    .reg .u64 %rd_bar_cnt, %rd_bar_gen, %rd_hidden, %rd_residual, %rd_hnorm_out, %rd_hnorm_prev;
    .reg .u64 %rd_mtp_cat, %rd_mtp_hid, %rd_mtp_res, %rd_qkvzba, %rd_attn_out, %rd_mlp_inter;
    .reg .u64 %rd_lm_vals, %rd_lm_idxs, %rd_prof_out, %rd_dn_commit, %rd_conv_raw, %rd_conv_base, %rd_dn_base;
    .reg .u64 %rd_kcache_base, %rd_vcache_base, %rd_mtp_kcache, %rd_mtp_vcache, %rd_fa_layer_stride;
    .reg .u64 %rd_lane8, %rd_lane16, %rd_lane32, %rd_i0, %rd_w0, %rd_w1, %rd_w2, %rd_w3, %rd_sx;
    .reg .u64 %rd_p0, %rd_p1, %rd_p2, %rd_p3, %rd_erow, %rd_tmp0, %rd_tmp1, %rd_tmp2, %rd_tmp3;
    .reg .u64 %rd_ts0, %rd_ts1, %rd_pt0, %rd_pt1;
    .reg .u64 %rd_pc0, %rd_pc1, %rd_pc2, %rd_pc3, %rd_pc4, %rd_pc5, %rd_pc6, %rd_pc7;

    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_x4, %f_x5, %f_x6, %f_x7;
    .reg .f32 %f_w0, %f_w1, %f_w2, %f_w3, %f_w4, %f_w5, %f_w6, %f_w7;
    .reg .f32 %f_acc0, %f_acc1, %f_acc2, %f_acc3, %f_ucc0, %f_ucc1, %f_ucc2, %f_ucc3;
    .reg .f32 %f_sc0, %f_sc1, %f_sc2, %f_sc3, %f_xs0, %f_xs1, %f_xs2, %f_xs3;
    .reg .f32 %f_bv0, %f_bv1, %f_bv2, %f_bv3, %f_cand_val;
    .reg .f32 %f_o0, %f_o1, %f_o2, %f_o3, %f_o4, %f_o5, %f_o6, %f_o7;
    .reg .f32 %f_q0, %f_q1, %f_q2, %f_q3, %f_q4, %f_q5, %f_q6, %f_q7;
    .reg .f32 %f_k0, %f_k1, %f_k2, %f_k3, %f_s0, %f_s1, %f_s2, %f_s3;
    .reg .f32 %f_rstd, %f_sh1, %f_decay, %f_beta, %f_kq, %f_stk, %f_sqv, %f_err, %f_vj;
    .reg .f32 %f_maxs, %f_sume, %f_score, %f_nmax, %f_ediff, %f_wt, %f_ang, %f_cv, %f_sv;
    .reg .f32 %f_t0, %f_t1, %f_t2, %f_t3;

    .reg .pred %p0, %p1, %p_t0, %p_b0, %p_b0t0, %p_w0, %p_lane0;

    mov.b32 %b_c6400, 0x64006400;

    ld.param.u64 %rd_wbase, [p_weights_base];
    ld.param.u64 %rd_state, [p_state];
    ld.param.u64 %rd_mailbox, [p_mailbox];
    ld.param.u64 %rd_in_toks, [p_in_tokens];
    ld.param.u64 %rd_out_toks, [p_out_tokens];
    ld.param.u32 %r_rank, [p_rank];
    ld.param.u32 %r_prompt_len, [p_prompt_len];
    ld.param.u32 %r_gen_tokens, [p_gen_tokens];
    ld.param.u32 %r_max_seq_len, [p_max_seq_len];
    ld.param.u32 %r_mode, [p_mode];

    xor.b32 %r_peer, %r_rank, 1;
    mul.wide.u32 %rd_my_mb_off, %r_rank, 8192;
    mul.wide.u32 %rd_peer_mb_off, %r_peer, 8192;
    mul.wide.u32 %rd_tmp0, %r_rank, 64; add.u64 %rd_my_flag, %rd_mailbox, 65536; add.u64 %rd_my_flag, %rd_my_flag, %rd_tmp0;
    mul.wide.u32 %rd_tmp0, %r_peer, 64; add.u64 %rd_peer_flag, %rd_mailbox, 65536; add.u64 %rd_peer_flag, %rd_peer_flag, %rd_tmp0;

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
    ld.global.u64 %rd_tmp0, [%rd_wbase + 128]; add.u64 %rd_mtp_desc, %rd_wbase, %rd_tmp0;

    mov.u64 %rd_bar_cnt, %rd_state; add.u64 %rd_bar_gen, %rd_state, 4;
    add.u64 %rd_hidden, %rd_state, 256; add.u64 %rd_residual, %rd_state, 16640;
    add.u64 %rd_hnorm_out, %rd_state, 33024; add.u64 %rd_hnorm_prev, %rd_state, 49408;
    add.u64 %rd_mtp_cat, %rd_state, 53504; add.u64 %rd_mtp_hid, %rd_state, 61696; add.u64 %rd_mtp_res, %rd_state, 65792;
    add.u64 %rd_qkvzba, %rd_state, 69888; add.u64 %rd_attn_out, %rd_state, 151808; add.u64 %rd_mlp_inter, %rd_state, 184576;
    add.u64 %rd_lm_vals, %rd_state, 241920; add.u64 %rd_lm_idxs, %rd_state, 246016; add.u64 %rd_prof_out, %rd_state, 250112;
    add.u64 %rd_dn_commit, %rd_state, 250368; add.u64 %rd_conv_raw, %rd_state, 1190400;
    add.u64 %rd_conv_base, %rd_state, 2075136; add.u64 %rd_dn_base, %rd_state, 2959872;
    add.u64 %rd_kcache_base, %rd_state, 12397056;

    mul.wide.u32 %rd_fa_layer_stride, %r_max_seq_len, 512;
    mul.lo.u64 %rd_tmp0, %rd_fa_layer_stride, 6; add.u64 %rd_vcache_base, %rd_kcache_base, %rd_tmp0;
    add.u64 %rd_mtp_kcache, %rd_vcache_base, %rd_tmp0;
    shl.b64 %rd_tmp1, %rd_fa_layer_stride, 1; add.u64 %rd_mtp_vcache, %rd_mtp_kcache, %rd_tmp1;

    ld.global.acquire.gpu.u32 %r_local_gen, [%rd_bar_gen];
    ld.global.acquire.sys.u32 %r_sys_gen, [%rd_my_flag];
    mov.u64 %rd_pc0, 0; mov.u64 %rd_pc1, 0; mov.u64 %rd_pc2, 0; mov.u64 %rd_pc3, 0;
    mov.u64 %rd_pc4, 0; mov.u64 %rd_pc5, 0; mov.u64 %rd_pc6, 0; mov.u64 %rd_pc7, 0;

    setp.eq.u32 %p0, %r_mode, 1; @%p0 bra L_DEC_ENTRY;

    // =========================================================================
    // PHASE A (p_mode == 0): SHARDED TP=2 PREFILL + REPLICATED MTP KV WARM
    // =========================================================================
    mov.u32 %r_pos, 0;
L_PF_LOOP:
    setp.ge.u32 %p0, %r_pos, %r_prompt_len; @%p0 bra L_PF_DONE;
    mul.wide.u32 %rd_tmp0, %r_pos, 4; add.u64 %rd_tmp0, %rd_in_toks, %rd_tmp0; ld.global.u32 %r_tok0, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_erow, %rd_embed, %rd_tmp0;
    @!%p_b0 bra L_PF_EMBD;
    shl.b32 %r_tmp0, %r_tid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp1, %rd_erow, %rd_tmp0; ld.global.u32 %r_a0, [%rd_tmp1];
    shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1;
    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp1, %rd_hidden, %rd_tmp0; st.global.v2.f32 [%rd_tmp1], {{%f_x0, %f_x1}};
L_PF_EMBD:
""")
    b.grid_sync("pf_emb")
    b.emit("""    mov.u32 %r_layer, 0;
L_PF_LY:
    setp.ge.u32 %p0, %r_layer, 24; @%p0 bra L_PF_LYD;
    mul.wide.u32 %rd_tmp0, %r_layer, 256; add.u64 %rd_desc, %rd_desc_base, %rd_tmp0;
    ld.global.u32 %r_ltype, [%rd_desc + 0]; ld.global.u32 %r_subidx, [%rd_desc + 4];
    setp.ne.u32 %p0, %r_ltype, 0; @%p0 bra L_PF_FA;

    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_rmsnorm_1024_one("pf_dn", "%rd_hidden", False, "%rd_p0", 0, 0, save_res_ptr="%rd_residual")
    b.emit_matvec_w4_k1024_batch("pf_dn_qkv", 1, "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 4112, mode="plain")
    b.grid_sync("pf_dn1")
    b.emit("""    setp.ge.u32 %p0, %r_bid, 8; @%p0 bra L_PF_DNRD;
    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 56]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
    ld.global.u64 %rd_p3, [%rd_desc + 64]; add.u64 %rd_p3, %rd_wbase, %rd_p3;
    and.b32 %r_s3, %r_pos, 3; mul.wide.u32 %rd_tmp2, %r_subidx, 49152; add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;
    setp.ge.u32 %p0, %r_tid, 384; @%p0 bra L_PF_DNCD;
    shr.u32 %r_tmp0, %r_tid, 7; and.b32 %r_tmp1, %r_tid, 127; mul.lo.u32 %r_ch, %r_tmp0, 1024; shl.b32 %r_tmp2, %r_bid, 7; add.u32 %r_ch, %r_ch, %r_tmp2; add.u32 %r_ch, %r_ch, %r_tmp1;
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
L_PF_DNCD:
    setp.ne.u32 %p0, %r_tid, 384; @%p0 bra L_PF_DNABD;
    mul.wide.u32 %rd_tmp0, %r_bid, 4; add.u64 %rd_tmp1, %rd_qkvzba, 16384; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp1];
""")
    b.fast_sigmoid("%f_beta", "%f_t0")
    b.emit("""    st.shared.f32 [%rd_smem + 2052], %f_beta;
    add.u64 %rd_tmp1, %rd_qkvzba, 16416; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_p2, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1]; add.f32 %f_t0, %f_t0, %f_t1;
    setp.gt.f32 %p0, %f_t0, 0f41A00000; @%p0 mov.f32 %f_t2, %f_t0; @%p0 bra L_PF_DNSPD;
""")
    b.fast_exp("%f_t1", "%f_t0")
    b.emit("""    add.f32 %f_t1, %f_t1, 0f3F800000; lg2.approx.ftz.f32 %f_t1, %f_t1; mul.f32 %f_t2, %f_t1, 0f3F317218;
L_PF_DNSPD:
    add.u64 %rd_tmp1, %rd_p1, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp1]; mul.f32 %f_t1, %f_t1, %f_t2;
""")
    b.fast_exp("%f_decay", "%f_t1")
    b.emit("""    st.shared.f32 [%rd_smem + 2048], %f_decay;
L_PF_DNABD:
    bar.sync 0; setp.ge.u32 %p0, %r_warp, 2; @%p0 bra L_PF_DNL2D;
    shl.b32 %r_tmp0, %r_warp, 9; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    add.f32 %f_acc0, %f_acc0, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0; setp.eq.u32 %p0, %r_warp, 0; @%p0 mul.f32 %f_acc0, %f_acc0, 0f3DB504F3;
    mul.f32 %f_x0, %f_x0, %f_acc0; mul.f32 %f_x1, %f_x1, %f_acc0; mul.f32 %f_x2, %f_x2, %f_acc0; mul.f32 %f_x3, %f_x3, %f_acc0; st.shared.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};
L_PF_DNL2D:
    bar.sync 0; add.u64 %rd_tmp0, %rd_smem, %rd_lane16;
    ld.shared.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_tmp0]; ld.shared.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_tmp0 + 512];
    ld.shared.f32 %f_decay, [%rd_smem + 2048]; ld.shared.f32 %f_beta, [%rd_smem + 2052];
    mul.f32 %f_kq, %f_q0, %f_k0; fma.rn.f32 %f_kq, %f_q1, %f_k1, %f_kq; fma.rn.f32 %f_kq, %f_q2, %f_k2, %f_kq; fma.rn.f32 %f_kq, %f_q3, %f_k3, %f_kq;
""")
    b.warp_reduce_sum("%f_kq")
    b.emit("""    mul.wide.u32 %rd_tmp0, %r_subidx, 524288; mul.wide.u32 %rd_tmp1, %r_bid, 65536;
    add.u64 %rd_w0, %rd_dn_base, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mov.u32 %r_j, %r_warp; mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp0;
L_PF_DNJL:
    setp.ge.u32 %p0, %r_j, 128; @%p0 bra L_PF_DNJLD;
    ld.global.cs.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%rd_w0];
    mul.f32 %f_stk, %f_s0, %f_k0; fma.rn.f32 %f_stk, %f_s1, %f_k1, %f_stk; fma.rn.f32 %f_stk, %f_s2, %f_k2, %f_stk; fma.rn.f32 %f_stk, %f_s3, %f_k3, %f_stk;
    mul.f32 %f_sqv, %f_s0, %f_q0; fma.rn.f32 %f_sqv, %f_s1, %f_q1, %f_sqv; fma.rn.f32 %f_sqv, %f_s2, %f_q2, %f_sqv; fma.rn.f32 %f_sqv, %f_s3, %f_q3, %f_sqv;
""")
    b.warp_reduce_sum("%f_stk"); b.warp_reduce_sum("%f_sqv")
    b.emit("""    shl.b32 %r_tmp0, %r_j, 2; add.u32 %r_tmp1, %r_tmp0, 1024; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; ld.shared.f32 %f_vj, [%rd_tmp1];
    neg.f32 %f_t0, %f_decay; fma.rn.f32 %f_err, %f_t0, %f_stk, %f_vj; mul.f32 %f_err, %f_err, %f_beta;
    mul.f32 %f_t0, %f_decay, %f_sqv; fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0;
    add.u32 %r_tmp1, %r_tmp0, 1536; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; @%p_lane0 st.shared.f32 [%rd_tmp1], %f_t0;
    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0; mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2; mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    st.global.cs.v4.f32 [%rd_w0], {%f_s0, %f_s1, %f_s2, %f_s3}; add.u32 %r_j, %r_j, 16; add.u64 %rd_w0, %rd_w0, 8192; bra L_PF_DNJL;
L_PF_DNJLD:
    bar.sync 0; @!%p_w0 bra L_PF_DNRD;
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
    b.emit("    add.u64 %rd_tmp1, %rd_attn_out, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16; st.global.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};\nL_PF_DNRD:")
    b.grid_sync("pf_dn2")
    b.emit("    ld.global.u64 %rd_p1, [%rd_desc + 72]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 80]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_load_1024_one("pf_dno", "%rd_attn_out", 0, 0)
    b.emit_matvec_w4_k1024_batch("pf_dno", 1, "%rd_p1", "%rd_p2", "%rd_hidden", 4096, 1024, mode="plain", force_2row=True)
    b.grid_sync("pf_dn4")
    b.sys_allreduce_batch_add_res("pf_dn", 1)
    b.emit("    add.u64 %rd_desc, %rd_desc, 88; bra L_PF_MLP;")

    b.emit("""L_PF_FA:
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_rmsnorm_1024_one("pf_fa", "%rd_hidden", False, "%rd_p0", 0, 0, save_res_ptr="%rd_residual")
    b.emit_matvec_w4_k1024_batch("pf_fa_qkv", 1, "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 2560, mode="plain")
    b.grid_sync("pf_fa1")
    b.emit("    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    b.emit_fa_p2_p3_one("pf_fa", False, "%r_subidx", "%r_pos", "%rd_qkvzba", "%rd_p0", "%rd_p1", "%rd_attn_out")
    b.emit("    ld.global.u64 %rd_p1, [%rd_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_load_1024_one("pf_fao", "%rd_attn_out", 0, 0)
    b.emit_matvec_w4_k1024_batch("pf_fao", 1, "%rd_p1", "%rd_p2", "%rd_hidden", 4096, 1024, mode="plain", force_2row=True)
    b.grid_sync("pf_fa4")
    b.sys_allreduce_batch_add_res("pf_fa", 1)
    b.emit("    add.u64 %rd_desc, %rd_desc, 72;")

    b.emit("""L_PF_MLP:
    ld.global.u64 %rd_p0, [%rd_desc + 0];  add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 8];  add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 16]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    b.emit_rmsnorm_1024_one("pf_mlp", "%rd_hidden", False, "%rd_p0", 0, 0, save_res_ptr="%rd_residual")
    b.emit_matvec_w4_k1024_batch("pf_gu", 1, "%rd_p1", "%rd_p2", "%rd_mlp_inter", MLP_STRIDE, 1792, mode="silu_mul")
    b.grid_sync("pf_mlpg")
    b.emit("    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_load_1792_one("pf_md", "%rd_mlp_inter", 0, 0)
    b.emit_matvec_w4_k1792_batch("pf_md", 1, "%rd_p1", "%rd_p2", "%rd_hidden")
    b.grid_sync("pf_mlpd")
    b.sys_allreduce_batch_add_res("pf_mlp", 1)
    b.emit("    add.u32 %r_layer, %r_layer, 1; bra L_PF_LY;\nL_PF_LYD:")
    b.emit_rmsnorm_1024_one("pf_fn", "%rd_hidden", False, "%rd_fnorm", 0, 0, save_f32_out_ptr="%rd_hnorm_prev")
    b.grid_sync("pf_fn")

    # Warm replicated MTP KV cache on pos < prompt_len - 1 (ZERO cross-GPU AR!)
    b.emit("""    add.u32 %r_tmp0, %r_pos, 1; setp.ge.u32 %p0, %r_tmp0, %r_prompt_len; @%p0 bra L_PF_LAST_LM;
    mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, %rd_in_toks, %rd_tmp0; ld.global.u32 %r_tok1, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_tok1, 2048; add.u64 %rd_erow, %rd_embed, %rd_tmp0;
    ld.global.u64 %rd_p0, [%rd_mtp_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_mtp_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_mtp_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
    ld.global.u64 %rd_p3, [%rd_mtp_desc + 40]; add.u64 %rd_p3, %rd_wbase, %rd_p3;
""")
    b.emit_rmsnorm_1024_one("pf_me", "%rd_erow", True, "%rd_p0", 0, 0, save_f32_out_ptr="%rd_mtp_cat")
    b.emit("    add.u64 %rd_tmp2, %rd_mtp_cat, 4096;")
    b.emit_rmsnorm_1024_one("pf_mh", "%rd_hnorm_prev", False, "%rd_p1", 0, 0, save_f32_out_ptr="%rd_tmp2")
    b.grid_sync("pf_mc")
    b.emit_load_mtp_multi_one("pf_mfc", "%rd_mtp_cat", 2048)
    b.emit_matvec_w4_mtp_kmulti_b1("pf_mfc", "%rd_p2", "%rd_p3", "%rd_mtp_hid", None, 2048)
    b.grid_sync("pf_mfcd")
    b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 48]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_rmsnorm_1024_one("pf_min", "%rd_mtp_hid", False, "%rd_p0", 0, 0)
    b.emit_matvec_w4_k1024_batch("pf_mqkv", 1, "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 5120, mode="plain")
    b.grid_sync("pf_mqkvd")
    b.emit("    ld.global.u64 %rd_p1, [%rd_mtp_desc + 80]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    b.emit_fa_p2_p3_one("pf_mtp", True, "%r_subidx", "%r_pos", "%rd_qkvzba", "%rd_p1", "%rd_p1", "%rd_attn_out", kv_only=True)
    b.emit("    add.u32 %r_pos, %r_pos, 1; bra L_PF_LOOP;")

    b.emit("L_PF_LAST_LM:\n    add.u64 %rd_tmp3, %rd_state, 64;")
    b.emit_sharded_lm_head_batch("pf_lm", 1, 124160, "%rd_tmp3")
    b.emit("""    @!%p_b0t0 bra L_PF_FD; ld.global.u32 %r_tok0, [%rd_state + 64]; st.global.u32 [%rd_out_toks], %r_tok0;
L_PF_FD:
    add.u32 %r_pos, %r_pos, 1; bra L_PF_LOOP;
L_PF_DONE:
    @%p_b0t0 st.global.release.gpu.u32 [%rd_state + 24], %r_pos;
    bra L_RET;

L_DEC_ENTRY:
    // =========================================================================
    // PHASE B (p_mode == 1): 1-LAUNCH ZERO-NCCL 2-GPU FEDERATED SPECULATIVE DECODE!
    // =========================================================================
    ld.global.acquire.gpu.u32 %r_pos, [%rd_state + 24];
    mov.u64 %rd_pc0, 0; mov.u64 %rd_pc1, 0; mov.u64 %rd_pc2, 0; mov.u64 %rd_pc3, 0;
    mov.u64 %rd_pc4, 0; mov.u64 %rd_pc5, 0; mov.u64 %rd_pc6, 0; mov.u64 %rd_pc7, 0;
    mov.u32 %r_emitted, 0; mov.u32 %r_spec_steps, 0; mov.u32 %r_prev_ex, 0;
""")
    b.grid_sync("dec_st")

    b.emit(f"""L_SPEC_LOOP:
    setp.ge.u32 %p0, %r_emitted, %r_gen_tokens; @%p0 bra L_SPEC_DONE;

    // STEP 1: CHAIN {K-1} REPLICATED MTP DRAFTS (0 cross-GPU AR!) + SHARDED 16K/GPU DRAFT HEAD (27 us!)
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    mov.u32 %r_dstep, 0;
L_DRAFT_LOOP:
    setp.ge.u32 %p0, %r_dstep, {K - 1}; @%p0 bra L_DRAFT_DONE;
    mul.wide.u32 %rd_tmp0, %r_dstep, 4; add.u64 %rd_tmp0, %rd_state, %rd_tmp0; ld.global.acquire.gpu.u32 %r_tok0, [%rd_tmp0 + 64];
    mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_erow, %rd_embed, %rd_tmp0;
    setp.eq.u32 %p0, %r_dstep, 0; selp.u64 %rd_tmp3, %rd_hnorm_prev, %rd_mtp_res, %p0;
    ld.global.u64 %rd_p0, [%rd_mtp_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_mtp_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_mtp_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
    ld.global.u64 %rd_p3, [%rd_mtp_desc + 40]; add.u64 %rd_p3, %rd_wbase, %rd_p3;
""")
    b.emit_rmsnorm_1024_one("dr_me", "%rd_erow", True, "%rd_p0", 0, 0, save_f32_out_ptr="%rd_mtp_cat")
    b.emit("    add.u64 %rd_tmp2, %rd_mtp_cat, 4096;")
    b.emit_rmsnorm_1024_one("dr_mh", "%rd_tmp3", False, "%rd_p1", 0, 0, save_f32_out_ptr="%rd_tmp2")
    b.grid_sync("dr_mc", prof_slot=7)
    b.emit_load_mtp_multi_one("dr_mfc", "%rd_mtp_cat", 2048)
    b.emit_matvec_w4_mtp_kmulti_b1("dr_mfc", "%rd_p2", "%rd_p3", "%rd_mtp_hid", None, 2048)
    b.grid_sync("dr_mfcd", prof_slot=7)
    b.emit("    sub.u32 %r_mpos, %r_pos, 1; add.u32 %r_mpos, %r_mpos, %r_dstep; ld.global.u64 %rd_p0, [%rd_mtp_desc + 48]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_rmsnorm_1024_one("dr_in", "%rd_mtp_hid", False, "%rd_p0", 0, 0, save_res_ptr="%rd_mtp_res")
    b.emit_matvec_w4_k1024_batch("dr_qkv", 1, "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 5120, mode="plain")
    b.grid_sync("dr_qkv", prof_slot=7)
    b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 72]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 80]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    b.emit_fa_p2_p3_one("dr_fa", True, "%r_subidx", "%r_mpos", "%rd_qkvzba", "%rd_p0", "%rd_p1", "%rd_attn_out")
    b.emit("    ld.global.u64 %rd_p1, [%rd_mtp_desc + 88]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 96]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_load_mtp_multi_one("dr_o", "%rd_attn_out", 2048)
    b.emit_matvec_w4_mtp_kmulti_b1("dr_o", "%rd_p1", "%rd_p2", "%rd_mtp_hid", "%rd_mtp_res", 2048)
    b.grid_sync("dr_o", prof_slot=7)
    b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 104]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 112]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 120]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_rmsnorm_1024_one("dr_mlp", "%rd_mtp_hid", False, "%rd_p0", 0, 0, save_res_ptr="%rd_mtp_res")
    b.emit_matvec_w4_k1024_batch("dr_gu", 1, "%rd_p1", "%rd_p2", "%rd_mlp_inter", MLP_STRIDE, 3584, mode="silu_mul")
    b.grid_sync("dr_gu", prof_slot=7)
    b.emit("    ld.global.u64 %rd_p1, [%rd_mtp_desc + 128]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 136]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_load_mtp_multi_one("dr_dn", "%rd_mlp_inter", 3584)
    b.emit_matvec_w4_mtp_kmulti_b1("dr_dn", "%rd_p1", "%rd_p2", "%rd_mtp_hid", "%rd_mtp_res", 3584)
    b.grid_sync("dr_dn", prof_slot=7)
    b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 144]; add.u64 %rd_p0, %rd_wbase, %rd_p0;")
    b.emit_rmsnorm_1024_one("dr_mn", "%rd_mtp_hid", False, "%rd_p0", 0, 0, save_f32_out_ptr="%rd_mtp_res")
    # SHARDED 16,384 rows/GPU = EXACT TOP-32,768 DRAFT HEAD IN 27 us!!
    b.emit("    add.u32 %r_tmp0, %r_dstep, 1; mul.wide.u32 %rd_tmp3, %r_tmp0, 4; add.u64 %rd_tmp3, %rd_state, %rd_tmp3; add.u64 %rd_tmp3, %rd_tmp3, 64;")
    b.emit_sharded_lm_head_batch("dr_lm", 1, 16384, "%rd_tmp3")
    b.emit("""    add.u32 %r_dstep, %r_dstep, 1; bra L_DRAFT_LOOP;
L_DRAFT_DONE:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc1, %rd_pc1, %rd_pt1; // pc1 = MTP Draft!

    // STEP 2: SHARDED TP=2 B=K PARALLEL VERIFY OVER ALL 24 LAYERS!
    @!%p_b0 bra L_V_EMBD;
""")
    for t in range(K):
        b.emit(f"    ld.global.acquire.gpu.u32 %r_tok0, [%rd_state + {64+t*4}]; mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_erow, %rd_embed, %rd_tmp0;")
        b.emit(f"    shl.b32 %r_tmp0, %r_tid, 2; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp1, %rd_erow, %rd_tmp0; ld.global.u32 %r_a0, [%rd_tmp1];")
        b.emit(f"    shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0; and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1;")
        b.emit(f"    shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp1, %rd_hidden, %rd_tmp0; st.global.v2.f32 [%rd_tmp1 + {t*4096}], {{%f_x0, %f_x1}};")
    b.emit("L_V_EMBD:")
    b.grid_sync("v_emb", prof_slot=7)

    b.emit("""    mov.u32 %r_layer, 0;
L_V_LY:
    setp.ge.u32 %p0, %r_layer, 24; @%p0 bra L_V_LYD;
    mul.wide.u32 %rd_tmp0, %r_layer, 256; add.u64 %rd_desc, %rd_desc_base, %rd_tmp0;
    ld.global.u32 %r_ltype, [%rd_desc + 0]; ld.global.u32 %r_subidx, [%rd_desc + 4];
    setp.ne.u32 %p0, %r_ltype, 0; @%p0 bra L_V_FA;

    // SHARDED GDN (8 heads/GPU, B=K shared weights!)
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp2, %rd_hidden, {t*4096}; add.u64 %rd_tmp3, %rd_residual, {t*4096};")
        b.emit_rmsnorm_1024_one(f"v_dn_{t}", "%rd_tmp2", False, "%rd_p0", t*2048, t, save_res_ptr="%rd_tmp3")
    b.emit_matvec_w4_k1024_batch("v_dn_qkv", K, "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 4112, mode="plain")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;")
    b.grid_sync("v_dn1", prof_slot=7)

    # Zero-Rollback Ping-Pong Exact 8-Head B=K DeltaNet Recurrence!
    b.emit(f"""    setp.ge.u32 %p0, %r_bid, 8; @%p0 bra L_V_DNRD;
    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 56]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
    ld.global.u64 %rd_p3, [%rd_desc + 64]; add.u64 %rd_p3, %rd_wbase, %rd_p3;
    and.b32 %r_s3, %r_pos, 3;
    mul.wide.u32 %rd_tmp2, %r_subidx, 49152; add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;
    mul.wide.u32 %rd_tmp3, %r_subidx, 49152; add.u64 %rd_tmp3, %rd_conv_raw, %rd_tmp3;
    setp.ge.u32 %p0, %r_tid, 384; @%p0 bra L_V_DNCD;
    shr.u32 %r_tmp0, %r_tid, 7; and.b32 %r_tmp1, %r_tid, 127; mul.lo.u32 %r_ch, %r_tmp0, 1024; shl.b32 %r_tmp2, %r_bid, 7; add.u32 %r_ch, %r_ch, %r_tmp2; add.u32 %r_ch, %r_ch, %r_tmp1;
    mul.wide.u32 %rd_tmp0, %r_ch, 16; add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0; ld.global.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1];
    setp.eq.u32 %p0, %r_s3, 0; @%p0 mov.f32 %f_t0, %f_x1; @%p0 mov.f32 %f_t1, %f_x2; @%p0 mov.f32 %f_t2, %f_x3;
    setp.eq.u32 %p0, %r_s3, 1; @%p0 mov.f32 %f_t0, %f_x2; @%p0 mov.f32 %f_t1, %f_x3; @%p0 mov.f32 %f_t2, %f_x0;
    setp.eq.u32 %p0, %r_s3, 2; @%p0 mov.f32 %f_t0, %f_x3; @%p0 mov.f32 %f_t1, %f_x0; @%p0 mov.f32 %f_t2, %f_x1;
    setp.eq.u32 %p0, %r_s3, 3; @%p0 mov.f32 %f_t0, %f_x0; @%p0 mov.f32 %f_t1, %f_x1; @%p0 mov.f32 %f_t2, %f_x2;
    add.u64 %rd_w1, %rd_p0, %rd_tmp0; ld.global.v4.f32 {{%f_w0, %f_w1, %f_w2, %f_w3}}, [%rd_w1];
    mul.wide.u32 %rd_w2, %r_ch, 4; shl.b32 %r_i0, %r_tid, 2;
""")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp0, %rd_qkvzba, %rd_w2; ld.global.f32 %f_t3, [%rd_tmp0 + {t*QKV_STRIDE}];")
        b.emit(f"    add.u64 %rd_tmp0, %rd_tmp3, %rd_w2; st.global.f32 [%rd_tmp0 + {t*12288}], %f_t3;")
        b.emit("    mul.f32 %f_acc0, %f_t0, %f_w0; fma.rn.f32 %f_acc0, %f_t1, %f_w1, %f_acc0; fma.rn.f32 %f_acc0, %f_t2, %f_w2, %f_acc0; fma.rn.f32 %f_acc0, %f_t3, %f_w3, %f_acc0;")
        b.fast_silu("%f_acc0", "%f_acc0", "%f_s0")
        b.emit(f"    add.u32 %r_tmp0, %r_i0, {t*2048}; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; st.shared.f32 [%rd_tmp0], %f_acc0;")
        if t + 1 < K:
            b.emit("    mov.f32 %f_t0, %f_t1; mov.f32 %f_t1, %f_t2; mov.f32 %f_t2, %f_t3;")
    b.emit(f"""L_V_DNCD:
    sub.u32 %r_st, %r_tid, 384; setp.ge.u32 %p0, %r_st, {K}; @%p0 bra L_V_DNABD;
    mul.wide.u32 %rd_tmp0, %r_bid, 4; mul.wide.u32 %rd_tmp1, %r_st, {QKV_STRIDE}; add.u64 %rd_tmp1, %rd_qkvzba, %rd_tmp1; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.global.f32 %f_t0, [%rd_tmp1 + 16384];
""")
    b.fast_sigmoid("%f_beta", "%f_t0")
    b.emit("""    ld.global.f32 %f_t0, [%rd_tmp1 + 16416]; add.u64 %rd_tmp2, %rd_p2, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp2]; add.f32 %f_t0, %f_t0, %f_t1;
    setp.gt.f32 %p0, %f_t0, 0f41A00000; @%p0 mov.f32 %f_t2, %f_t0; @%p0 bra L_V_DNSPD;
""")
    b.fast_exp("%f_t1", "%f_t0")
    b.emit("""    add.f32 %f_t1, %f_t1, 0f3F800000; lg2.approx.ftz.f32 %f_t1, %f_t1; mul.f32 %f_t2, %f_t1, 0f3F317218;
L_V_DNSPD:
    add.u64 %rd_tmp2, %rd_p1, %rd_tmp0; ld.global.f32 %f_t1, [%rd_tmp2]; mul.f32 %f_t1, %f_t1, %f_t2;
""")
    b.fast_exp("%f_decay", "%f_t1")
    b.emit(f"""    shl.b32 %r_tmp0, %r_st, 3; add.u32 %r_tmp0, %r_tmp0, 8192; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + 0], %f_decay; st.shared.f32 [%rd_tmp0 + 4], %f_beta;
L_V_DNABD:
    bar.sync 0; setp.ge.u32 %p0, %r_warp, {2*K}; @%p0 bra L_V_DNL2D;
    shr.u32 %r_st, %r_warp, 1; and.b32 %r_tmp0, %r_warp, 1; shl.b32 %r_tmp1, %r_st, 11; shl.b32 %r_tmp2, %r_tmp0, 9; add.u32 %r_tmp1, %r_tmp1, %r_tmp2;
    cvt.u64.u32 %rd_tmp0, %r_tmp1; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    add.f32 %f_acc0, %f_acc0, 0f358637BD; rsqrt.approx.f32 %f_acc0, %f_acc0; setp.eq.u32 %p0, %r_tmp0, 0; @%p0 mul.f32 %f_acc0, %f_acc0, 0f3DB504F3;
    mul.f32 %f_x0, %f_x0, %f_acc0; mul.f32 %f_x1, %f_x1, %f_acc0; mul.f32 %f_x2, %f_x2, %f_acc0; mul.f32 %f_x3, %f_x3, %f_acc0; st.shared.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};
L_V_DNL2D:
    bar.sync 0;
    mul.wide.u32 %rd_tmp0, %r_subidx, 524288; mul.wide.u32 %rd_tmp1, %r_bid, 65536;
    add.u64 %rd_w0, %rd_dn_base, %rd_tmp0; add.u64 %rd_w0, %rd_w0, %rd_tmp1; add.u64 %rd_w0, %rd_w0, %rd_lane16;
    mul.wide.u32 %rd_tmp0, %r_warp, 512; add.u64 %rd_w0, %rd_w0, %rd_tmp0;
    mul.wide.u32 %rd_tmp0, %r_subidx, 26112; mul.wide.u32 %rd_tmp1, %r_bid, 1088;
    add.u64 %rd_tmp3, %rd_dn_commit, %rd_tmp0; add.u64 %rd_tmp3, %rd_tmp3, %rd_tmp1;
    and.b32 %r_tmp0, %r_spec_steps, 1; xor.b32 %r_tmp1, %r_tmp0, 1;
    mul.wide.u32 %rd_tmp0, %r_tmp0, 470016; add.u64 %rd_w1, %rd_tmp3, %rd_tmp0; // WRITE ping-pong buf
    mul.wide.u32 %rd_tmp1, %r_tmp1, 470016; add.u64 %rd_w2, %rd_tmp3, %rd_tmp1; // READ ping-pong buf
    mov.u32 %r_j, %r_warp;
L_V_DNJL:
    setp.ge.u32 %p0, %r_j, 128; @%p0 bra L_V_DNJLD;
    ld.global.cs.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%rd_w0];
    mov.u32 %r_st, 0;
L_V_DNCMT:
    setp.ge.u32 %p0, %r_st, %r_prev_ex; @%p0 bra L_V_DNCMTD;
    mul.wide.u32 %rd_tmp0, %r_st, 8704; add.u64 %rd_tmp0, %rd_w2, %rd_tmp0;
    add.u64 %rd_tmp1, %rd_tmp0, %rd_lane16; ld.global.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_tmp1];
    shl.b32 %r_tmp0, %r_j, 2; cvt.u64.u32 %rd_tmp1, %r_tmp0; add.u64 %rd_tmp1, %rd_tmp0, %rd_tmp1; ld.global.f32 %f_err, [%rd_tmp1 + 512];
    ld.global.f32 %f_decay, [%rd_tmp0 + 1024];
    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0; mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2; mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    add.u32 %r_st, %r_st, 1; bra L_V_DNCMT;
L_V_DNCMTD:
""")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp0, %rd_smem, %rd_lane16; ld.shared.v4.f32 {{%f_q0, %f_q1, %f_q2, %f_q3}}, [%rd_tmp0 + {t*2048}]; ld.shared.v4.f32 {{%f_k0, %f_k1, %f_k2, %f_k3}}, [%rd_tmp0 + {t*2048 + 512}];")
        b.emit(f"    ld.shared.f32 %f_decay, [%rd_smem + {8192+t*8}]; ld.shared.f32 %f_beta, [%rd_smem + {8192+t*8+4}];")
        b.emit("    mul.f32 %f_kq, %f_q0, %f_k0; fma.rn.f32 %f_kq, %f_q1, %f_k1, %f_kq; fma.rn.f32 %f_kq, %f_q2, %f_k2, %f_kq; fma.rn.f32 %f_kq, %f_q3, %f_k3, %f_kq;")
        b.emit("    mul.f32 %f_stk, %f_s0, %f_k0; fma.rn.f32 %f_stk, %f_s1, %f_k1, %f_stk; fma.rn.f32 %f_stk, %f_s2, %f_k2, %f_stk; fma.rn.f32 %f_stk, %f_s3, %f_k3, %f_stk;")
        b.emit("    mul.f32 %f_sqv, %f_s0, %f_q0; fma.rn.f32 %f_sqv, %f_s1, %f_q1, %f_sqv; fma.rn.f32 %f_sqv, %f_s2, %f_q2, %f_sqv; fma.rn.f32 %f_sqv, %f_s3, %f_q3, %f_sqv;")
        b.warp_reduce_sum("%f_kq"); b.warp_reduce_sum("%f_stk"); b.warp_reduce_sum("%f_sqv")
        b.emit(f"    shl.b32 %r_tmp0, %r_j, 2; add.u32 %r_tmp1, %r_tmp0, {t*2048+1024}; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; ld.shared.f32 %f_vj, [%rd_tmp1];")
        b.emit("    neg.f32 %f_t0, %f_decay; fma.rn.f32 %f_err, %f_t0, %f_stk, %f_vj; mul.f32 %f_err, %f_err, %f_beta;")
        b.emit(f"    mul.f32 %f_t0, %f_decay, %f_sqv; fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0; add.u32 %r_tmp1, %r_tmp0, {t*2048+1536}; cvt.u64.u32 %rd_tmp1, %r_tmp1; add.u64 %rd_tmp1, %rd_smem, %rd_tmp1; @%p_lane0 st.shared.f32 [%rd_tmp1], %f_t0;")
        if t < K - 1 or t == 0:
            b.emit("    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0; mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;")
            b.emit("    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2; mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;")
        if t == 0:
            b.emit("    st.global.cs.v4.f32 [%rd_w0], {%f_s0, %f_s1, %f_s2, %f_s3};")
        else:
            b.emit(f"    add.u64 %rd_tmp1, %rd_w1, {(t-1)*8704}; cvt.u64.u32 %rd_tmp2, %r_tmp0; add.u64 %rd_tmp2, %rd_tmp1, %rd_tmp2; @%p_lane0 st.global.f32 [%rd_tmp2 + 512], %f_err;")
            l_skk = b.lbl(f"skk_{t}")
            b.emit(f"    setp.ne.u32 %p0, %r_j, 0; @%p0 bra {l_skk}; add.u64 %rd_tmp2, %rd_tmp1, %rd_lane16; st.global.v4.f32 [%rd_tmp2], {{%f_k0, %f_k1, %f_k2, %f_k3}}; @%p_lane0 st.global.f32 [%rd_tmp1 + 1024], %f_decay;\n{l_skk}:")
    b.emit(f"""    add.u32 %r_j, %r_j, 16; add.u64 %rd_w0, %rd_w0, 8192; bra L_V_DNJL;
L_V_DNJLD:
    bar.sync 0; setp.ge.u32 %p0, %r_warp, {K}; @%p0 bra L_V_DNRD;
    shl.b32 %r_tmp0, %r_warp, 11; add.u32 %r_tmp0, %r_tmp0, 1536; cvt.u64.u32 %rd_tmp0, %r_tmp0; add.u64 %rd_tmp0, %rd_smem, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0; fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0; fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0; fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit(f"""    fma.rn.f32 %f_acc0, %f_acc0, 0f3C000000, 0f358637BD; rsqrt.approx.f32 %f_rstd, %f_acc0;
    add.u64 %rd_tmp1, %rd_p3, %rd_lane16; ld.global.v4.f32 {{%f_w0, %f_w1, %f_w2, %f_w3}}, [%rd_tmp1];
    mul.wide.u32 %rd_tmp2, %r_bid, 512; mul.wide.u32 %rd_tmp3, %r_warp, {QKV_STRIDE};
    add.u64 %rd_tmp1, %rd_qkvzba, %rd_tmp3; add.u64 %rd_tmp1, %rd_tmp1, 12288; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    ld.global.v4.f32 {{%f_t0, %f_t1, %f_t2, %f_t3}}, [%rd_tmp1];
""")
    for i in range(4):
        b.fast_silu(f"%f_t{i}", f"%f_t{i}", "%f_s0")
        b.emit(f"    mul.f32 %f_x{i}, %f_x{i}, %f_rstd; mul.f32 %f_x{i}, %f_x{i}, %f_w{i}; mul.f32 %f_x{i}, %f_x{i}, %f_t{i};")
    b.emit(f"    mul.wide.u32 %rd_tmp3, %r_warp, {ATTN_STRIDE}; add.u64 %rd_tmp1, %rd_attn_out, %rd_tmp3; add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp2; add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16; st.global.v4.f32 [%rd_tmp1], {{%f_x0, %f_x1, %f_x2, %f_x3}};\nL_V_DNRD:")
    b.grid_sync("v_dn2", prof_slot=7)

    # Sharded out_proj [1024, 1024] (B=K) -> ZERO-NCCL PCIe AllReduce + residual!
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64; ld.global.u64 %rd_p1, [%rd_desc + 72]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 80]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp2, %rd_attn_out, {t*ATTN_STRIDE};")
        b.emit_load_1024_one(f"v_dno_{t}", "%rd_tmp2", t*2048, t)
    b.emit_matvec_w4_k1024_batch("v_dno", K, "%rd_p1", "%rd_p2", "%rd_hidden", 4096, 1024, mode="plain", force_2row=True)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;")
    b.grid_sync("v_dn4", prof_slot=7)
    b.sys_allreduce_batch_add_res("v_dn", K, prof_slot=2)
    b.emit("    add.u64 %rd_desc, %rd_desc, 88; bra L_V_MLP;")

    # SHARDED FULL ATTENTION (4 Q + 1 KV head/GPU, B=K shared weights!)
    b.emit("""L_V_FA:
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp2, %rd_hidden, {t*4096}; add.u64 %rd_tmp3, %rd_residual, {t*4096};")
        b.emit_rmsnorm_1024_one(f"v_fa_{t}", "%rd_tmp2", False, "%rd_p0", t*2048, t, save_res_ptr="%rd_tmp3")
    b.emit_matvec_w4_k1024_batch("v_fa_qkv", K, "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 2560, mode="plain")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;")
    b.grid_sync("v_fa1", prof_slot=7)
    b.emit("    ld.global.u64 %rd_p0, [%rd_desc + 40]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_desc + 48]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    for t in range(K):
        b.emit(f"    add.u32 %r_tpos, %r_pos, {t}; add.u64 %rd_p2, %rd_qkvzba, {t*QKV_STRIDE}; add.u64 %rd_p3, %rd_attn_out, {t*ATTN_STRIDE};")
        b.emit_fa_p2_p3_one(f"v_fa_{t}", False, "%r_subidx", "%r_tpos", "%rd_p2", "%rd_p0", "%rd_p1", "%rd_p3")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64; ld.global.u64 %rd_p1, [%rd_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp2, %rd_attn_out, {t*ATTN_STRIDE};")
        b.emit_load_1024_one(f"v_fao_{t}", "%rd_tmp2", t*2048, t)
    b.emit_matvec_w4_k1024_batch("v_fao", K, "%rd_p1", "%rd_p2", "%rd_hidden", 4096, 1024, mode="plain", force_2row=True)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;")
    b.grid_sync("v_fa4", prof_slot=7)
    b.sys_allreduce_batch_add_res("v_fa", K, prof_slot=2)
    b.emit("    add.u64 %rd_desc, %rd_desc, 72;")

    # SHARDED SWIGLU MLP (1792 pairs/GPU, B=K shared weights!)
    b.emit("""L_V_MLP:
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.u64 %rd_p0, [%rd_desc + 0];  add.u64 %rd_p0, %rd_wbase, %rd_p0;
    ld.global.u64 %rd_p1, [%rd_desc + 8];  add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_desc + 16]; add.u64 %rd_p2, %rd_wbase, %rd_p2;
""")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp2, %rd_hidden, {t*4096}; add.u64 %rd_tmp3, %rd_residual, {t*4096};")
        b.emit_rmsnorm_1024_one(f"v_mlp_{t}", "%rd_tmp2", False, "%rd_p0", t*2048, t, save_res_ptr="%rd_tmp3")
    b.emit_matvec_w4_k1024_batch("v_gu", K, "%rd_p1", "%rd_p2", "%rd_mlp_inter", MLP_STRIDE, 1792, mode="silu_mul")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc4, %rd_pc4, %rd_pt1;")
    b.grid_sync("v_mlpg", prof_slot=7)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64; ld.global.u64 %rd_p1, [%rd_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp2, %rd_mlp_inter, {t*MLP_STRIDE};")
        b.emit_load_1792_one(f"v_md_{t}", "%rd_tmp2", t*3584, t)
    b.emit_matvec_w4_k1792_batch("v_md", K, "%rd_p1", "%rd_p2", "%rd_hidden")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc5, %rd_pc5, %rd_pt1;")
    b.grid_sync("v_mlpd", prof_slot=7)
    b.sys_allreduce_batch_add_res("v_mlp", K, prof_slot=2)
    b.emit("    add.u32 %r_layer, %r_layer, 1; bra L_V_LY;\nL_V_LYD:")

    # STEP 3: SHARDED 124,160-VOCAB/GPU B=K LM_HEAD + 1x PCIe ARGMAX EXCHANGE + IDENTICAL ACCEPT/REJECT ON BOTH GPUs!
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    for t in range(K):
        b.emit(f"    add.u64 %rd_tmp2, %rd_hidden, {t*4096}; add.u64 %rd_tmp3, %rd_hnorm_out, {t*4096};")
        b.emit_rmsnorm_1024_one(f"v_fn_{t}", "%rd_tmp2", False, "%rd_fnorm", t*2048, t, save_f32_out_ptr="%rd_tmp3")
    b.emit("    add.u64 %rd_tmp3, %rd_state, 80;")
    b.emit_sharded_lm_head_batch("v_lm", K, 124160, "%rd_tmp3")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc6, %rd_pc6, %rd_pt1;")

    b.emit("""    @!%p_b0t0 bra L_ACC_D;
    ld.global.acquire.gpu.u32 %r_tok0, [%rd_state + 80]; mov.u32 %r_acc_len, 1;
    add.u32 %r_tmp0, %r_emitted, 1; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, %rd_out_toks, %rd_tmp0; st.global.u32 [%rd_tmp0], %r_tok0;
    mov.u32 %r_tok3, %r_tok0;
""")
    for t in range(1, K):
        b.emit(f"    ld.global.acquire.gpu.u32 %r_tmp1, [%rd_state + {64+t*4}]; setp.ne.u32 %p0, %r_tok3, %r_tmp1; @%p0 bra L_ACC_END;")
        b.emit(f"    add.u32 %r_tmp2, %r_emitted, {t}; setp.ge.u32 %p0, %r_tmp2, %r_gen_tokens; @%p0 bra L_ACC_END;")
        b.emit(f"    ld.global.acquire.gpu.u32 %r_tok3, [%rd_state + {80+t*4}]; add.u32 %r_tmp0, %r_emitted, {t+1}; mul.wide.u32 %rd_tmp0, %r_tmp0, 4; add.u64 %rd_tmp0, %rd_out_toks, %rd_tmp0; st.global.u32 [%rd_tmp0], %r_tok3; mov.u32 %r_acc_len, {t+1};")
    b.emit("""L_ACC_END:
    st.global.release.gpu.u32 [%rd_state + 64], %r_tok3; st.global.release.gpu.u32 [%rd_state + 20], %r_acc_len;
L_ACC_D:
""")
    b.grid_sync("acc_d", prof_slot=7)

    # Copy hnorm_out[acc_len - 1] -> hnorm_prev & commit conv_buf (3072 chs/layer!)
    b.emit("""    ld.global.acquire.gpu.u32 %r_acc_len, [%rd_state + 20]; sub.u32 %r_prev_ex, %r_acc_len, 1;
    @!%p_b0 bra L_HNCP;
    mul.wide.u32 %rd_tmp0, %r_prev_ex, 4096; add.u64 %rd_tmp0, %rd_hnorm_out, %rd_tmp0; shl.b32 %r_tmp0, %r_tid, 3; cvt.u64.u32 %rd_tmp1, %r_tmp0;
    add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; ld.global.v2.f32 {%f_x0, %f_x1}, [%rd_tmp0]; add.u64 %rd_tmp2, %rd_hnorm_prev, %rd_tmp1; st.global.v2.f32 [%rd_tmp2], {%f_x0, %f_x1};
L_HNCP:
    setp.ge.u32 %p0, %r_bid, 18; @%p0 bra L_CVCD;
    mul.wide.u32 %rd_tmp2, %r_bid, 49152; add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;
    mul.wide.u32 %rd_tmp3, %r_bid, 49152; add.u64 %rd_tmp3, %rd_conv_raw, %rd_tmp3;
    mov.u32 %r_st, 0;
L_CVST:
    setp.ge.u32 %p0, %r_st, %r_acc_len; @%p0 bra L_CVCD;
    add.u32 %r_s3, %r_pos, %r_st; and.b32 %r_s3, %r_s3, 3; shl.b32 %r_s3, %r_s3, 2;
    mul.wide.u32 %rd_w1, %r_st, 12288; add.u64 %rd_w1, %rd_tmp3, %rd_w1; mov.u32 %r_ch, %r_tid;
L_CVCH:
    setp.ge.u32 %p0, %r_ch, 3072; @%p0 bra L_CVCHD;
    mul.wide.u32 %rd_tmp0, %r_ch, 4; add.u64 %rd_tmp0, %rd_w1, %rd_tmp0; ld.global.f32 %f_t0, [%rd_tmp0];
    mul.wide.u32 %rd_tmp0, %r_ch, 16; add.u64 %rd_tmp0, %rd_tmp2, %rd_tmp0; cvt.u64.u32 %rd_tmp1, %r_s3; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1; st.global.f32 [%rd_tmp0], %f_t0;
    add.u32 %r_ch, %r_ch, 512; bra L_CVCH;
L_CVCHD:
    add.u32 %r_st, %r_st, 1; bra L_CVST;
L_CVCD:
""")
    b.grid_sync("cvc", prof_slot=7)

    # Exact MTP KV fill when acc_len == K (ZERO holes, replicated -> 0 cross-GPU AR!)
    b.emit(f"""    setp.ne.u32 %p0, %r_acc_len, {K}; @%p0 bra L_MF_D;
    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
    ld.global.acquire.gpu.u32 %r_tok0, [%rd_state + {64+(K-1)*4}]; mul.wide.u32 %rd_tmp0, %r_tok0, 2048; add.u64 %rd_erow, %rd_embed, %rd_tmp0;
    add.u64 %rd_tmp3, %rd_hnorm_out, {(K-2)*4096};
    ld.global.u64 %rd_p0, [%rd_mtp_desc + 16]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 24]; add.u64 %rd_p1, %rd_wbase, %rd_p1;
    ld.global.u64 %rd_p2, [%rd_mtp_desc + 32]; add.u64 %rd_p2, %rd_wbase, %rd_p2; ld.global.u64 %rd_p3, [%rd_mtp_desc + 40]; add.u64 %rd_p3, %rd_wbase, %rd_p3;
""")
    b.emit_rmsnorm_1024_one("mf_me", "%rd_erow", True, "%rd_p0", 0, 0, save_f32_out_ptr="%rd_mtp_cat")
    b.emit("    add.u64 %rd_tmp2, %rd_mtp_cat, 4096;")
    b.emit_rmsnorm_1024_one("mf_mh", "%rd_tmp3", False, "%rd_p1", 0, 0, save_f32_out_ptr="%rd_tmp2")
    b.grid_sync("mf_mc", prof_slot=7)
    b.emit_load_mtp_multi_one("mf_mfc", "%rd_mtp_cat", 2048)
    b.emit_matvec_w4_mtp_kmulti_b1("mf_mfc", "%rd_p2", "%rd_p3", "%rd_mtp_hid", None, 2048)
    b.grid_sync("mf_mfcd", prof_slot=7)
    b.emit("    ld.global.u64 %rd_p0, [%rd_mtp_desc + 48]; add.u64 %rd_p0, %rd_wbase, %rd_p0; ld.global.u64 %rd_p1, [%rd_mtp_desc + 56]; add.u64 %rd_p1, %rd_wbase, %rd_p1; ld.global.u64 %rd_p2, [%rd_mtp_desc + 64]; add.u64 %rd_p2, %rd_wbase, %rd_p2;")
    b.emit_rmsnorm_1024_one("mf_in", "%rd_mtp_hid", False, "%rd_p0", 0, 0)
    b.emit_matvec_w4_k1024_batch("mf_qkv", 1, "%rd_p1", "%rd_p2", "%rd_qkvzba", QKV_STRIDE, 5120, mode="plain")
    b.grid_sync("mf_qkv", prof_slot=7)
    b.emit(f"    add.u32 %r_mpos, %r_pos, {K-2}; ld.global.u64 %rd_p1, [%rd_mtp_desc + 80]; add.u64 %rd_p1, %rd_wbase, %rd_p1;")
    b.emit_fa_p2_p3_one("mf_kv", True, "%r_subidx", "%r_mpos", "%rd_qkvzba", "%rd_p1", "%rd_p1", "%rd_attn_out", kv_only=True)
    b.emit("@%p_b0t0 mov.u64 %rd_pt1, %clock64; @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0; @%p_b0t0 add.u64 %rd_pc1, %rd_pc1, %rd_pt1;\nL_MF_D:")

    b.emit("""    add.u32 %r_pos, %r_pos, %r_acc_len; add.u32 %r_emitted, %r_emitted, %r_acc_len; add.u32 %r_spec_steps, %r_spec_steps, 1;
    bra L_SPEC_LOOP;

L_SPEC_DONE:
    @!%p_b0t0 bra L_RET;
    st.global.u32 [%rd_state + 12], %r_emitted; st.global.u32 [%rd_state + 16], %r_spec_steps;
    st.global.u64 [%rd_prof_out + 0],  %rd_pc0; // QKV/QKVZBA (1/2, B=K)
    st.global.u64 [%rd_prof_out + 8],  %rd_pc1; // MTP Draft+Fill (16K/GPU!)
    st.global.u64 [%rd_prof_out + 16], %rd_pc2; // ZeroNCCL PCIe AR (B=K!)
    st.global.u64 [%rd_prof_out + 24], %rd_pc3; // O_proj (1/2, B=K)
    st.global.u64 [%rd_prof_out + 32], %rd_pc4; // MLP_GateUp (1/2, B=K)
    st.global.u64 [%rd_prof_out + 40], %rd_pc5; // MLP_Down (1/2, B=K)
    st.global.u64 [%rd_prof_out + 48], %rd_pc6; // LM_Head 124K/GPU (B=K)
    st.global.u64 [%rd_prof_out + 56], %rd_pc7; // Local GridSyncs
L_RET:
    ret;
}
""")
    return "\n".join(b.lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="megakernel/ptx/qwen35_08b_w4_tp2_mtp_k3.ptx")
    ap.add_argument("--k", type=int, default=3, choices=[2, 3, 4])
    ap.add_argument("--sleep", type=int, default=0)
    args = ap.parse_args()
    ptx = generate_tp2_spec_ptx(spec_k=args.k, sleep_ns=args.sleep)
    with open(args.out, "w") as f:
        f.write(ptx)
    print(f"Generated {args.out}: {len(ptx.splitlines())} lines ({len(ptx)} bytes), TP=2 K={args.k}")


if __name__ == "__main__":
    main()
