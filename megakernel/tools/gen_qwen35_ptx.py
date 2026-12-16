#!/usr/bin/env python3
"""Generate 100% pure raw SM86 PTX 8.0 for the ENTIRE 24-layer Qwen/Qwen3.5-0.8B
single-launch persistent megakernel (zero PyTorch, zero CUDA C++, zero cuBLAS).

Features:
  - Single persistent launch across N tokens (prefill + autoregressive decode, 0 CPU round-trips)
  - Lock-free monotonic acquire/release GPU grid barrier with nanosleep (0 cudaMemsetAsync)
  - FP32 SMEM activations + 1-cycle IEEE-754 BF16 bit-unpack (shl/and, zero cvt in inner loop)
  - 2-row register-blocked 128-bit streaming GEMV (ld.global.L1::no_allocate.v4.u32)
  - 4-row register-blocked fused 248,320-vocab lm_head + online register argmax (0 logit write)
  - Fused offline [qkv,z,b,a], [q,k,v], and row-interleaved [gate,up] matrices
  - 128-bit vectorized DeltaNet state update (1 ld.v4.f32 + 1 st.v4.f32 per row) + 4-slot zero-shift conv ring buffer
  - 128-bit vectorized Full Attention KV loads + range-reduced precomputed Partial RoPE
  - Built-in CTA-0 hardware %clock64 per-phase profiler + strangler-fig debug layer dumper
"""

import argparse


class PtxBuilder:
    def __init__(self):
        self.lines = []
        self.lbl_id = 0

    def emit(self, s=""):
        self.lines.append(s)

    def lbl(self, prefix: str) -> str:
        self.lbl_id += 1
        return f"L_{prefix}_{self.lbl_id}"

    def grid_sync(self, tag: str, prof_slot: int | None = None):
        """Monotonic lock-free acquire/release grid barrier with nanosleep (0 memsets)."""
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
        self.emit("    @%p0 nanosleep.u32 32;")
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
        """Full butterfly reduction across all 32 lanes (all lanes receive the total sum)."""
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    mov.b32 %r_sh0, {reg_f};")
            self.emit(f"    shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff;")
            self.emit("    mov.b32 %f_sh1, %r_sh1;")
            self.emit(f"    add.f32 {reg_f}, {reg_f}, %f_sh1;")

    def fast_exp(self, dst: str, src: str):
        """exp(src) via ex2.approx.ftz.f32(src * LOG2E)."""
        self.emit(f"    mul.f32 {dst}, {src}, 0f3FB8AA3B;")
        self.emit(f"    ex2.approx.ftz.f32 {dst}, {dst};")

    def fast_sigmoid(self, dst: str, src: str):
        """1 / (1 + exp(-src))."""
        self.emit(f"    neg.f32 {dst}, {src};")
        self.emit(f"    mul.f32 {dst}, {dst}, 0f3FB8AA3B;")
        self.emit(f"    ex2.approx.ftz.f32 {dst}, {dst};")
        self.emit(f"    add.f32 {dst}, {dst}, 0f3F800000;")
        self.emit(f"    rcp.approx.ftz.f32 {dst}, {dst};")

    def fast_silu(self, dst: str, src: str, tmp: str):
        """src * sigmoid(src)."""
        self.fast_sigmoid(tmp, src)
        self.emit(f"    mul.f32 {dst}, {src}, {tmp};")

    def bf16_dot8_accum(self, acc: str, u0: str, u1: str, u2: str, u3: str):
        """Accumulate 8 BF16 weights (in u0..u3) dotted with FP32 %f_x0..%f_x7 into acc.
        Uses 1-cycle IEEE-754 shl/and unpack — ZERO cvt instructions!"""
        pairs = [(u0, "%f_x0", "%f_x1"), (u1, "%f_x2", "%f_x3"),
                 (u2, "%f_x4", "%f_x5"), (u3, "%f_x6", "%f_x7")]
        for u, x_lo, x_hi in pairs:
            self.emit(f"    shl.b32 %r_u0, {u}, 16;")
            self.emit(f"    and.b32 %r_u1, {u}, 0xFFFF0000;")
            self.emit("    mov.b32 %f_w0, %r_u0;")
            self.emit("    mov.b32 %f_w1, %r_u1;")
            self.emit(f"    fma.rn.f32 {acc}, %f_w0, {x_lo}, {acc};")
            self.emit(f"    fma.rn.f32 {acc}, %f_w1, {x_hi}, {acc};")

    def emit_rmsnorm_1024(self, tag: str, src_is_bf16_cond: bool, norm_w_ptr: str, save_residual: bool):
        """Redundant RMSNorm over HIDDEN=1024 into smem[0..4095] (FP32).
        256 threads => 4 floats per thread = 1 v4 load!
        Input:
          - if src_is_bf16_cond and %p_is_l0: reads BF16 embed row at %rd_embed_row
          - else: reads FP32 %rd_hidden
        If save_residual and CTA 0: stores unnormalized FP32 into %rd_residual.
        """
        self.emit(f"    // --- RMSNorm 1024 ({tag}) ---")
        # Thread tid handles elements [tid*4 .. tid*4 + 3]
        self.emit("    shl.b32 %r_i0, %r_tid, 4;")  # byte offset in FP32 [0..4092]
        self.emit("    cvt.u64.u32 %rd_i0, %r_i0;")
        if src_is_bf16_cond:
            l_fp32 = self.lbl(f"rn_fp32_{tag}")
            l_loaded = self.lbl(f"rn_loaded_{tag}")
            self.emit(f"    @!%p_is_l0 bra {l_fp32};")
            # BF16 embed row: 4 bf16s = 8 bytes = v2.u32
            self.emit("    shl.b32 %r_tmp0, %r_tid, 3;")
            self.emit("    cvt.u64.u32 %rd_tmp0, %r_tmp0;")
            self.emit("    add.u64 %rd_tmp0, %rd_embed_row, %rd_tmp0;")
            self.emit("    ld.global.v2.u32 {%r_a0, %r_a1}, [%rd_tmp0];")
            self.emit("    shl.b32 %r_u0, %r_a0, 16; mov.b32 %f_x0, %r_u0;")
            self.emit("    and.b32 %r_u1, %r_a0, 0xFFFF0000; mov.b32 %f_x1, %r_u1;")
            self.emit("    shl.b32 %r_u0, %r_a1, 16; mov.b32 %f_x2, %r_u0;")
            self.emit("    and.b32 %r_u1, %r_a1, 0xFFFF0000; mov.b32 %f_x3, %r_u1;")
            self.emit(f"    bra {l_loaded};")
            self.emit(f"{l_fp32}:")
            self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0;")
            self.emit("    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];")
            self.emit(f"{l_loaded}:")
        else:
            self.emit("    add.u64 %rd_tmp0, %rd_hidden, %rd_i0;")
            self.emit("    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];")

        if save_residual:
            l_nores = self.lbl(f"rn_nores_{tag}")
            self.emit(f"    @!%p_b0 bra {l_nores};")
            self.emit("    add.u64 %rd_tmp0, %rd_residual, %rd_i0;")
            self.emit("    st.global.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};")
            self.emit(f"{l_nores}:")

        # Sum of squares
        self.emit("    mul.f32 %f_acc0, %f_x0, %f_x0;")
        self.emit("    fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0;")
        self.emit("    fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0;")
        self.emit("    fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;")
        self.warp_reduce_sum("%f_acc0")

        # Store warp partial to smem + 14336 + warp*4
        l_nwl = self.lbl(f"rn_nwl_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_nwl};")
        self.emit("    shl.b32 %r_tmp0, %r_warp, 2;")
        self.emit("    add.u32 %r_tmp0, %r_tmp0, 14336;")
        self.emit("    cvt.u64.u32 %rd_tmp0, %r_tmp0;")
        self.emit("    add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
        self.emit("    st.shared.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_nwl}:")
        self.emit("    bar.sync 0;")

        # Warp 0 reduces 8 warps
        l_nw0 = self.lbl(f"rn_nw0_{tag}")
        self.emit(f"    @!%p_w0 bra {l_nw0};")
        self.emit("    setp.lt.u32 %p0, %r_lane, 8;")
        self.emit("    mov.f32 %f_acc0, 0f00000000;")
        self.emit("    shl.b32 %r_tmp0, %r_lane, 2;")
        self.emit("    add.u32 %r_tmp0, %r_tmp0, 14336;")
        self.emit("    cvt.u64.u32 %rd_tmp0, %r_tmp0;")
        self.emit("    add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;")
        self.emit("    @%p0 ld.shared.f32 %f_acc0, [%rd_tmp0];")
        self.warp_reduce_sum("%f_acc0")
        # rstd = rsqrt(sum / 1024.0 + 1e-6)  (1/1024 = 0x3A800000, 1e-6 = 0x358637BD)
        self.emit("    fma.rn.f32 %f_acc0, %f_acc0, 0f3A800000, 0f358637BD;")
        self.emit("    rsqrt.approx.f32 %f_acc0, %f_acc0;")
        self.emit("    @%p_lane0 st.shared.f32 [%rd_smem + 14336], %f_acc0;")
        self.emit(f"{l_nw0}:")
        self.emit("    bar.sync 0;")

        # Scale & write to smem[0..4095] (FP32)
        self.emit("    ld.shared.f32 %f_rstd, [%rd_smem + 14336];")
        self.emit(f"    add.u64 %rd_tmp0, {norm_w_ptr}, %rd_i0;")
        self.emit("    ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp0];")
        self.emit("    mul.f32 %f_w0, %f_w0, %f_rstd;")
        self.emit("    mul.f32 %f_w1, %f_w1, %f_rstd;")
        self.emit("    mul.f32 %f_w2, %f_w2, %f_rstd;")
        self.emit("    mul.f32 %f_w3, %f_w3, %f_rstd;")
        self.emit("    mul.f32 %f_x0, %f_x0, %f_w0;")
        self.emit("    mul.f32 %f_x1, %f_x1, %f_w1;")
        self.emit("    mul.f32 %f_x2, %f_x2, %f_w2;")
        self.emit("    mul.f32 %f_x3, %f_x3, %f_w3;")
        self.emit("    add.u64 %rd_tmp0, %rd_smem, %rd_i0;")
        self.emit("    st.shared.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};")
        self.emit("    bar.sync 0;")

    def emit_matvec_bf16_2row(
        self,
        tag: str,
        w_ptr: str,
        out_ptr: str,
        in_dim: int,
        out_dim: int,
        mode: str = "plain",  # "plain" | "res" | "silu_mul"
        res_ptr: str | None = None,
    ):
        """2-row register-blocked BF16 GEMV across ALL CTAs & ALL 8 warps/CTA.
        s_x[0..in_dim-1] is already FP32 in smem[0..].
        in_dim MUST be a multiple of 256; out_dim MUST be even (for plain/res).
        For mode == 'silu_mul': weight is row-interleaved [out_dim, 2, in_dim]
        (so total pairs = out_dim, row 2*m = gate_m, row 2*m+1 = up_m).
        """
        assert in_dim % 256 == 0
        if mode == "silu_mul":
            num_pairs = out_dim
        else:
            assert out_dim % 2 == 0
            num_pairs = out_dim // 2

        k_iters = in_dim // 256
        row_bytes = in_dim * 2
        self.emit(f"    // --- matvec_bf16_2row({tag}, K={in_dim}, N={out_dim}, mode={mode}) ---")

        # Global warp-strided over contiguous pair chunks per CTA for best DRAM locality:
        # pairs_per_cta = (num_pairs + nctas - 1) / nctas
        self.emit(f"    add.u32 %r_tmp0, %r_nctas_m1, {num_pairs};")
        self.emit("    div.u32 %r_ppc, %r_tmp0, %r_nctas;")
        self.emit("    mul.lo.u32 %r_pstart, %r_bid, %r_ppc;")
        self.emit("    add.u32 %r_pend, %r_pstart, %r_ppc;")
        self.emit(f"    min.u32 %r_pend, %r_pend, {num_pairs};")
        self.emit("    add.u32 %r_p, %r_pstart, %r_warp;")

        l_ploop = self.lbl(f"mv_p_{tag}")
        l_pdone = self.lbl(f"mv_pdone_{tag}")
        self.emit(f"{l_ploop}:")
        self.emit("    setp.ge.u32 %p0, %r_p, %r_pend;")
        self.emit(f"    @%p0 bra {l_pdone};")

        # Row addresses: row0 = 2*p, row1 = 2*p + 1
        self.emit("    shl.b32 %r_row0, %r_p, 1;")
        self.emit(f"    mul.wide.u32 %rd_w0, %r_row0, {row_bytes};")
        self.emit(f"    add.u64 %rd_w0, {w_ptr}, %rd_w0;")
        # Add lane*16 bytes (8 BF16 elements per lane)
        self.emit("    add.u64 %rd_w0, %rd_w0, %rd_lane16;")
        self.emit(f"    add.u64 %rd_w1, %rd_w0, {row_bytes};")

        # SMEM activation pointer for lane*8 floats = lane*32 bytes
        self.emit("    add.u64 %rd_sx, %rd_smem, %rd_lane32;")

        self.emit("    mov.f32 %f_acc0, 0f00000000;")
        self.emit("    mov.f32 %f_acc1, 0f00000000;")

        # Unroll K-loop completely for K=1024 (4 iters) or loop for K=2048/3584
        if k_iters <= 4:
            for ki in range(k_iters):
                sx_off = ki * 1024  # 256 floats = 1024 bytes
                w_off = ki * 512    # 256 bf16s = 512 bytes
                self.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_sx + {sx_off}];")
                self.emit(f"    ld.shared.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_sx + {sx_off + 16}];")
                self.emit(f"    ld.global.L1::no_allocate.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w0 + {w_off}];")
                self.emit(f"    ld.global.L1::no_allocate.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%rd_w1 + {w_off}];")
                self.bf16_dot8_accum("%f_acc0", "%r_a0", "%r_a1", "%r_a2", "%r_a3")
                self.bf16_dot8_accum("%f_acc1", "%r_b0", "%r_b1", "%r_b2", "%r_b3")
        else:
            # 2x-unrolled K-loop (k_iters is 8 or 14 — both even!)
            assert k_iters % 2 == 0
            l_kloop = self.lbl(f"mv_k_{tag}")
            self.emit(f"    mov.u32 %r_ki, {k_iters // 2};")
            self.emit(f"{l_kloop}:")
            for sub in range(2):
                sx_off = sub * 1024
                w_off = sub * 512
                self.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_sx + {sx_off}];")
                self.emit(f"    ld.shared.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_sx + {sx_off + 16}];")
                self.emit(f"    ld.global.L1::no_allocate.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w0 + {w_off}];")
                self.emit(f"    ld.global.L1::no_allocate.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%rd_w1 + {w_off}];")
                self.bf16_dot8_accum("%f_acc0", "%r_a0", "%r_a1", "%r_a2", "%r_a3")
                self.bf16_dot8_accum("%f_acc1", "%r_b0", "%r_b1", "%r_b2", "%r_b3")
            self.emit("    add.u64 %rd_sx, %rd_sx, 2048;")
            self.emit("    add.u64 %rd_w0, %rd_w0, 1024;")
            self.emit("    add.u64 %rd_w1, %rd_w1, 1024;")
            self.emit("    sub.u32 %r_ki, %r_ki, 1;")
            self.emit("    setp.ne.u32 %p0, %r_ki, 0;")
            self.emit(f"    @%p0 bra {l_kloop};")

        # Warp reduce both rows
        self.warp_reduce_sum("%f_acc0")
        self.warp_reduce_sum("%f_acc1")

        # Lane 0 writes output
        l_skip_st = self.lbl(f"mv_nost_{tag}")
        self.emit(f"    @!%p_lane0 bra {l_skip_st};")
        if mode == "plain":
            self.emit("    mul.wide.u32 %rd_tmp0, %r_row0, 4;")
            self.emit(f"    add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0;")
            self.emit("    st.global.v2.f32 [%rd_tmp0], {%f_acc0, %f_acc1};")
        elif mode == "res":
            self.emit("    mul.wide.u32 %rd_tmp0, %r_row0, 4;")
            self.emit(f"    add.u64 %rd_tmp1, {res_ptr}, %rd_tmp0;")
            self.emit("    ld.global.v2.f32 {%f_w0, %f_w1}, [%rd_tmp1];")
            self.emit("    add.f32 %f_acc0, %f_acc0, %f_w0;")
            self.emit("    add.f32 %f_acc1, %f_acc1, %f_w1;")
            # Round to BF16 precision (matching HF BF16 inter-layer residual) then keep in FP32
            self.emit("    cvt.rn.bf16x2.f32 %b_tmp0, %f_acc1, %f_acc0;")
            self.emit("    shl.b32 %r_u0, %b_tmp0, 16; mov.b32 %f_acc0, %r_u0;")
            self.emit("    and.b32 %r_u1, %b_tmp0, 0xFFFF0000; mov.b32 %f_acc1, %r_u1;")
            self.emit(f"    add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0;")
            self.emit("    st.global.v2.f32 [%rd_tmp0], {%f_acc0, %f_acc1};")
        elif mode == "silu_mul":
            self.fast_silu("%f_acc0", "%f_acc0", "%f_w0")
            self.emit("    mul.f32 %f_acc0, %f_acc0, %f_acc1;")
            self.emit("    mul.wide.u32 %rd_tmp0, %r_p, 4;")
            self.emit(f"    add.u64 %rd_tmp0, {out_ptr}, %rd_tmp0;")
            self.emit("    st.global.f32 [%rd_tmp0], %f_acc0;")
        self.emit(f"{l_skip_st}:")
        self.emit("    add.u32 %r_p, %r_p, 8;")
        self.emit(f"    bra {l_ploop};")
        self.emit(f"{l_pdone}:")

    def emit_load_global_to_smem(self, tag: str, src_ptr: str, n_floats: int):
        """Vectorized v4.f32 load of n_floats from global to smem[0..] using 256 threads."""
        assert n_floats % 4 == 0
        n_v4 = n_floats // 4
        self.emit(f"    // --- load_g2s({tag}, {n_floats} floats) ---")
        iters = (n_v4 + 255) // 256
        for it in range(iters):
            base_v4 = it * 256
            if base_v4 + 256 <= n_v4:
                off = base_v4 * 16
                self.emit("    shl.b32 %r_tmp0, %r_tid, 4;")
                self.emit(f"    add.u32 %r_tmp0, %r_tmp0, {off};")
                self.emit("    cvt.u64.u32 %rd_tmp0, %r_tmp0;")
                self.emit(f"    add.u64 %rd_tmp1, {src_ptr}, %rd_tmp0;")
                self.emit("    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];")
                self.emit("    add.u64 %rd_tmp1, %rd_smem, %rd_tmp0;")
                self.emit("    st.shared.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};")
            else:
                rem = n_v4 - base_v4
                off = base_v4 * 16
                l_sk = self.lbl(f"g2s_sk_{tag}_{it}")
                self.emit(f"    setp.ge.u32 %p0, %r_tid, {rem};")
                self.emit(f"    @%p0 bra {l_sk};")
                self.emit("    shl.b32 %r_tmp0, %r_tid, 4;")
                self.emit(f"    add.u32 %r_tmp0, %r_tmp0, {off};")
                self.emit("    cvt.u64.u32 %rd_tmp0, %r_tmp0;")
                self.emit(f"    add.u64 %rd_tmp1, {src_ptr}, %rd_tmp0;")
                self.emit("    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];")
                self.emit("    add.u64 %rd_tmp1, %rd_smem, %rd_tmp0;")
                self.emit("    st.shared.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};")
                self.emit(f"{l_sk}:")
        self.emit("    bar.sync 0;")


def generate_ptx() -> str:
    b = PtxBuilder()
    b.emit(""".version 8.0
.target sm_86
.address_size 64

// =============================================================================
// anything-assembly (aasm): 100% Pure Raw SM86 PTX Whole-Model Megakernel
// Model: Qwen/Qwen3.5-0.8B (24 layers: 18 Gated DeltaNet + 6 Gated GQA + 248K LM Head)
// Zero PyTorch, Zero CUDA C++, Zero cuBLAS, Zero cuDNN, Zero libcudart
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
.maxntid 256, 1, 1
{
    .shared .align 16 .b8 smem[16384];

    // Core thread / grid registers
    .reg .b16 %h_tmp0;
    .reg .b32 %b_tmp0;
    .reg .u32 %r_tid, %r_bid, %r_nctas, %r_nctas_m1, %r_warp, %r_lane;
    .reg .u32 %r_local_gen, %r_start_pos, %r_num_steps, %r_feed_len, %r_max_seq_len, %r_debug_layer;
    .reg .u32 %r_step, %r_pos, %r_cur_tok, %r_layer, %r_ltype, %r_subidx;
    .reg .u32 %r_ppc, %r_pstart, %r_pend, %r_p, %r_row0, %r_ki, %r_i0, %r_j, %r_k;
    .reg .u32 %r_s0, %r_s1, %r_s2, %r_s3, %r_ch, %r_best_idx, %r_cand_idx;
    .reg .u32 %r_tmp0, %r_tmp1, %r_tmp2, %r_tmp3;
    .reg .u32 %r_sh0, %r_sh1, %r_u0, %r_u1;
    .reg .u32 %r_a0, %r_a1, %r_a2, %r_a3;
    .reg .u32 %r_b0, %r_b1, %r_b2, %r_b3;
    .reg .u32 %r_c0, %r_c1, %r_c2, %r_c3;
    .reg .u32 %r_d0, %r_d1, %r_d2, %r_d3;

    // 64-bit pointers & offsets
    .reg .u64 %rd_wbase, %rd_state, %rd_in_toks, %rd_out_toks, %rd_smem;
    .reg .u64 %rd_embed, %rd_fnorm, %rd_rope, %rd_desc_base, %rd_desc;
    .reg .u64 %rd_bar_cnt, %rd_bar_gen, %rd_next_tok;
    .reg .u64 %rd_hidden, %rd_residual, %rd_qkvzba, %rd_attn_out, %rd_mlp_inter;
    .reg .u64 %rd_lm_vals, %rd_lm_idxs, %rd_debug_out, %rd_prof_out;
    .reg .u64 %rd_conv_base, %rd_dn_base, %rd_kcache_base, %rd_vcache_base;
    .reg .u64 %rd_fa_layer_stride, %rd_fa_head_stride;
    .reg .u64 %rd_embed_row, %rd_lane16, %rd_lane32, %rd_i0;
    .reg .u64 %rd_w0, %rd_w1, %rd_w2, %rd_w3, %rd_sx;
    .reg .u64 %rd_p0, %rd_p1, %rd_p2, %rd_p3, %rd_p4, %rd_p5, %rd_p6, %rd_p7, %rd_p8, %rd_p9;
    .reg .u64 %rd_tmp0, %rd_tmp1, %rd_tmp2, %rd_tmp3;
    .reg .u64 %rd_ts0, %rd_ts1, %rd_pt0, %rd_pt1;
    .reg .u64 %rd_pc0, %rd_pc1, %rd_pc2, %rd_pc3, %rd_pc4, %rd_pc5, %rd_pc6, %rd_pc7;

    // Floating-point registers
    .reg .f32 %f_x0, %f_x1, %f_x2, %f_x3, %f_x4, %f_x5, %f_x6, %f_x7;
    .reg .f32 %f_w0, %f_w1, %f_w2, %f_w3, %f_w4, %f_w5, %f_w6, %f_w7;
    .reg .f32 %f_acc0, %f_acc1, %f_acc2, %f_acc3;
    .reg .f32 %f_o0, %f_o1, %f_o2, %f_o3, %f_o4, %f_o5, %f_o6, %f_o7;
    .reg .f32 %f_q0, %f_q1, %f_q2, %f_q3, %f_q4, %f_q5, %f_q6, %f_q7;
    .reg .f32 %f_k0, %f_k1, %f_k2, %f_k3;
    .reg .f32 %f_s0, %f_s1, %f_s2, %f_s3;
    .reg .f32 %f_rstd, %f_sh1, %f_decay, %f_beta, %f_kq, %f_stk, %f_sqv, %f_err, %f_vj;
    .reg .f32 %f_maxs, %f_sume, %f_score, %f_nmax, %f_ediff, %f_wt, %f_ang, %f_cv, %f_sv;
    .reg .f32 %f_best_val, %f_cand_val, %f_t0, %f_t1, %f_t2, %f_t3;

    // Predicates
    .reg .pred %p0, %p1, %p2, %p_t0, %p_b0, %p_b0t0, %p_w0, %p_lane0, %p_is_l0;

    // ── Load kernel parameters ──
    ld.param.u64 %rd_wbase, [p_weights_base];
    ld.param.u64 %rd_state, [p_state];
    ld.param.u64 %rd_in_toks, [p_in_tokens];
    ld.param.u64 %rd_out_toks, [p_out_tokens];
    ld.param.u32 %r_start_pos, [p_start_pos];
    ld.param.u32 %r_num_steps, [p_num_steps];
    ld.param.u32 %r_feed_len, [p_feed_len];
    ld.param.u32 %r_max_seq_len, [p_max_seq_len];
    ld.param.u32 %r_debug_layer, [p_debug_layer];

    // ── Thread / CTA identities ──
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

    shl.b32 %r_tmp0, %r_lane, 4;
    cvt.u64.u32 %rd_lane16, %r_tmp0;
    shl.b32 %r_tmp0, %r_lane, 5;
    cvt.u64.u32 %rd_lane32, %r_tmp0;
    mov.u64 %rd_smem, smem;

    // ── Read .aasmw header offsets (header bytes 68..108: embed, fnorm, rope, desc) ──
    // Header layout: 8s (8B) + 15*u32 (60B) = 68B -> aligned to 8B = offset 72!
    // Wait: struct.pack("<8s15I5Q") has NO alignment padding with '<'! 8 + 60 = 68!
    // Let's load unaligned-safe OR wait: 68 is 4-byte aligned, NOT 8-byte aligned!
    // Load two u32s or fix export header to 16I (= 8+64 = 72)! Wait: 8+64 = 72 IS 8-byte aligned!
    // Let's check export_qwen35.py: "<8s15I5Q" => 8+60 = 68 (NOT 8-byte aligned for ld.global.u64!).
    // FIX: read as two u32s OR align header in export_qwen35.py to "<8s16I5Q" (offset 72).
    // Even safer: read header with u32 pairs here? No, fix export_qwen35.py to "<8s16I5Q" (72, 80, 88, 96)!
    ld.global.u64 %rd_tmp0, [%rd_wbase + 72];
    add.u64 %rd_embed, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 80];
    add.u64 %rd_fnorm, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 88];
    add.u64 %rd_rope, %rd_wbase, %rd_tmp0;
    ld.global.u64 %rd_tmp0, [%rd_wbase + 96];
    add.u64 %rd_desc_base, %rd_wbase, %rd_tmp0;

    // ── State buffer pointers ──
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

    // fa_head_stride = max_seq_len * 256 * 2 bytes = max_seq_len * 512
    mul.wide.u32 %rd_fa_head_stride, %r_max_seq_len, 512;
    // fa_layer_stride = 2 * fa_head_stride
    shl.b64 %rd_fa_layer_stride, %rd_fa_head_stride, 1;
    // vcache_base = kcache_base + 6 * fa_layer_stride
    mul.lo.u64 %rd_tmp0, %rd_fa_layer_stride, 6;
    add.u64 %rd_vcache_base, %rd_kcache_base, %rd_tmp0;

    // Initialize monotonic local barrier generation
    ld.global.acquire.gpu.u32 %r_local_gen, [%rd_bar_gen];

    // Zero cycle profiler accumulators
    mov.u64 %rd_pc0, 0; mov.u64 %rd_pc1, 0; mov.u64 %rd_pc2, 0; mov.u64 %rd_pc3, 0;
    mov.u64 %rd_pc4, 0; mov.u64 %rd_pc5, 0; mov.u64 %rd_pc6, 0; mov.u64 %rd_pc7, 0;

    // =========================================================================
    // OUTER PERSISTENT MULTI-TOKEN LOOP (0 CPU round-trips across all N steps!)
    // =========================================================================
    mov.u32 %r_step, 0;
L_STEP_LOOP:
    setp.ge.u32 %p0, %r_step, %r_num_steps;
    @%p0 bra L_STEP_DONE;

    add.u32 %r_pos, %r_start_pos, %r_step;

    // Select input token: feed from p_in_tokens[step] if step < feed_len, else state->next_tok
    setp.lt.u32 %p0, %r_step, %r_feed_len;
    @!%p0 bra L_TOK_AUTOREG;
    mul.wide.u32 %rd_tmp0, %r_step, 4;
    add.u64 %rd_tmp0, %rd_in_toks, %rd_tmp0;
    ld.global.u32 %r_cur_tok, [%rd_tmp0];
    bra L_TOK_READY;
L_TOK_AUTOREG:
    ld.global.acquire.gpu.u32 %r_cur_tok, [%rd_next_tok];
L_TOK_READY:
    // embed_row = rd_embed + cur_tok * 2048
    mul.wide.u32 %rd_tmp0, %r_cur_tok, 2048;
    add.u64 %rd_embed_row, %rd_embed, %rd_tmp0;

    // =========================================================================
    // 24-LAYER LOOP
    // =========================================================================
    mov.u32 %r_layer, 0;
L_LAYER_LOOP:
    setp.ge.u32 %p0, %r_layer, 24;
    @%p0 bra L_LAYERS_DONE;

    setp.eq.u32 %p_is_l0, %r_layer, 0;
    mul.wide.u32 %rd_tmp0, %r_layer, 128;
    add.u64 %rd_desc, %rd_desc_base, %rd_tmp0;
    ld.global.u32 %r_ltype, [%rd_desc + 0];
    ld.global.u32 %r_subidx, [%rd_desc + 4];

    setp.ne.u32 %p0, %r_ltype, 0;
    @%p0 bra L_FULL_ATTN;
""")

    # =========================================================================
    # GATED DELTANET LAYER (18 layers)
    # =========================================================================
    b.emit("    // ==================== GATED DELTANET LAYER ====================")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    # Load GDN offsets: 0=in_norm, 1=qkvzba, 2=conv_w, 3=neg_exp_a, 4=dt_bias, 5=gnorm_w, 6=out_proj, 7=post_norm, 8=gate_up, 9=down_proj
    for idx in range(10):
        b.emit(f"    ld.global.u64 %rd_p{idx}, [%rd_desc + {16 + idx * 8}];")
        b.emit(f"    add.u64 %rd_p{idx}, %rd_wbase, %rd_p{idx};")

    # Phase 1: RMSNorm + fused [qkv, z, beta, alpha] (8224 x 1024)
    b.emit_rmsnorm_1024("dn_in", True, "%rd_p0", True)
    b.emit_matvec_bf16_2row("dn_qkvzba", "%rd_p1", "%rd_qkvzba", 1024, 8224, mode="plain")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64;")
    b.emit("    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;")
    b.emit("    @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;")
    b.grid_sync("dn_p1", prof_slot=7)

    # Phase 2+3: Conv1D (4-slot zero-shift ring) + SiLU + L2-Norm + 128-bit State Recurrence + Gated RMSNorm
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    b.emit("    setp.ge.u32 %p0, %r_bid, 16;")
    b.emit("    @%p0 bra L_DN_REC_DONE;")

    b.emit("""    // Head h = %r_bid (0..15)
    // Ring buffer slots: s3 = pos & 3, s2 = (pos-1)&3, s1 = (pos-2)&3, s0 = (pos-3)&3
    and.b32 %r_s3, %r_pos, 3;
    sub.u32 %r_tmp0, %r_pos, 1; and.b32 %r_s2, %r_tmp0, 3;
    sub.u32 %r_tmp0, %r_pos, 2; and.b32 %r_s1, %r_tmp0, 3;
    sub.u32 %r_tmp0, %r_pos, 3; and.b32 %r_s0, %r_tmp0, 3;

    // Layer conv_buf base = rd_conv_base + subidx * (6144 * 4 * 4 = 98304)
    mul.wide.u32 %rd_tmp2, %r_subidx, 98304;
    add.u64 %rd_tmp2, %rd_conv_base, %rd_tmp2;

    // Threads 0..127 -> Q (ch = h*128 + tid), Threads 128..255 -> K (ch = 2048 + h*128 + (tid-128))
    // First pass: Q (tid < 128) and K (tid >= 128) in parallel across all 256 threads!
    shl.b32 %r_tmp0, %r_bid, 7;           // h * 128
    and.b32 %r_tmp1, %r_tid, 127;         // c in 0..127
    setp.ge.u32 %p1, %r_tid, 128;         // p1 = is_K
    selp.u32 %r_tmp2, 2048, 0, %p1;
    add.u32 %r_ch, %r_tmp0, %r_tmp1;
    add.u32 %r_ch, %r_ch, %r_tmp2;

    // Load current g_qkvzba[ch]
    mul.wide.u32 %rd_tmp0, %r_ch, 4;
    add.u64 %rd_tmp0, %rd_qkvzba, %rd_tmp0;
    ld.global.f32 %f_t3, [%rd_tmp0];

    // conv_buf[ch*4 + 0..3]
    mul.wide.u32 %rd_tmp0, %r_ch, 16;
    add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0; // &conv_buf[ch, 0]
    // Load 4 ring slots via v4.f32!
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
    // Write cur into slot s3 (only 1 float store!)
    shl.b32 %r_tmp3, %r_s3, 2;
    cvt.u64.u32 %rd_tmp3, %r_tmp3;
    add.u64 %rd_tmp3, %rd_tmp1, %rd_tmp3;
    st.global.f32 [%rd_tmp3], %f_t3;

    // Select t0 = ring[s0], t1 = ring[s1], t2 = ring[s2]
    // Since s0,s1,s2,s3 are cyclic rotations of 0,1,2,3:
    // s3==0 -> (t0,t1,t2)=(x1,x2,x3); s3==1 -> (x2,x3,x0); s3==2 -> (x3,x0,x1); s3==3 -> (x0,x1,x2)
    setp.eq.u32 %p0, %r_s3, 0;
    @%p0 mov.f32 %f_t0, %f_x1; @%p0 mov.f32 %f_t1, %f_x2; @%p0 mov.f32 %f_t2, %f_x3;
    setp.eq.u32 %p0, %r_s3, 1;
    @%p0 mov.f32 %f_t0, %f_x2; @%p0 mov.f32 %f_t1, %f_x3; @%p0 mov.f32 %f_t2, %f_x0;
    setp.eq.u32 %p0, %r_s3, 2;
    @%p0 mov.f32 %f_t0, %f_x3; @%p0 mov.f32 %f_t1, %f_x0; @%p0 mov.f32 %f_t2, %f_x1;
    setp.eq.u32 %p0, %r_s3, 3;
    @%p0 mov.f32 %f_t0, %f_x0; @%p0 mov.f32 %f_t1, %f_x1; @%p0 mov.f32 %f_t2, %f_x2;

    // Load conv_w[ch, 0..3] (FP32 v4)
    add.u64 %rd_tmp3, %rd_p2, %rd_tmp0;
    ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp3];
    mul.f32 %f_acc0, %f_t0, %f_w0;
    fma.rn.f32 %f_acc0, %f_t1, %f_w1, %f_acc0;
    fma.rn.f32 %f_acc0, %f_t2, %f_w2, %f_acc0;
    fma.rn.f32 %f_acc0, %f_t3, %f_w3, %f_acc0;
""")
    b.fast_silu("%f_acc0", "%f_acc0", "%f_w0")
    b.emit("""    // Store Q to smem[0 + c*4], K to smem[512 + c*4] (tid*4 IS exact!)
    shl.b32 %r_tmp3, %r_tid, 2;
    cvt.u64.u32 %rd_tmp3, %r_tmp3;
    add.u64 %rd_tmp3, %rd_smem, %rd_tmp3;
    st.shared.f32 [%rd_tmp3], %f_acc0;

    // Second pass: Threads 0..127 -> V (ch = 4096 + h*128 + tid)
    setp.ge.u32 %p0, %r_tid, 128;
    @%p0 bra L_DN_CONV_V_DONE;
    shl.b32 %r_tmp0, %r_bid, 7;
    add.u32 %r_ch, %r_tmp0, %r_tid;
    add.u32 %r_ch, %r_ch, 4096;

    mul.wide.u32 %rd_tmp0, %r_ch, 4;
    add.u64 %rd_tmp0, %rd_qkvzba, %rd_tmp0;
    ld.global.f32 %f_t3, [%rd_tmp0];

    mul.wide.u32 %rd_tmp0, %r_ch, 16;
    add.u64 %rd_tmp1, %rd_tmp2, %rd_tmp0;
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
    shl.b32 %r_tmp3, %r_s3, 2;
    cvt.u64.u32 %rd_tmp3, %r_tmp3;
    add.u64 %rd_tmp3, %rd_tmp1, %rd_tmp3;
    st.global.f32 [%rd_tmp3], %f_t3;

    setp.eq.u32 %p0, %r_s3, 0;
    @%p0 mov.f32 %f_t0, %f_x1; @%p0 mov.f32 %f_t1, %f_x2; @%p0 mov.f32 %f_t2, %f_x3;
    setp.eq.u32 %p0, %r_s3, 1;
    @%p0 mov.f32 %f_t0, %f_x2; @%p0 mov.f32 %f_t1, %f_x3; @%p0 mov.f32 %f_t2, %f_x0;
    setp.eq.u32 %p0, %r_s3, 2;
    @%p0 mov.f32 %f_t0, %f_x3; @%p0 mov.f32 %f_t1, %f_x0; @%p0 mov.f32 %f_t2, %f_x1;
    setp.eq.u32 %p0, %r_s3, 3;
    @%p0 mov.f32 %f_t0, %f_x0; @%p0 mov.f32 %f_t1, %f_x1; @%p0 mov.f32 %f_t2, %f_x2;

    add.u64 %rd_tmp3, %rd_p2, %rd_tmp0;
    ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp3];
    mul.f32 %f_acc0, %f_t0, %f_w0;
    fma.rn.f32 %f_acc0, %f_t1, %f_w1, %f_acc0;
    fma.rn.f32 %f_acc0, %f_t2, %f_w2, %f_acc0;
    fma.rn.f32 %f_acc0, %f_t3, %f_w3, %f_acc0;
""")
    b.fast_silu("%f_acc0", "%f_acc0", "%f_w0")
    b.emit("""    // Store V to smem[1024 + tid*4]
    shl.b32 %r_tmp3, %r_tid, 2;
    add.u32 %r_tmp3, %r_tmp3, 1024;
    cvt.u64.u32 %rd_tmp3, %r_tmp3;
    add.u64 %rd_tmp3, %rd_smem, %rd_tmp3;
    st.shared.f32 [%rd_tmp3], %f_acc0;
L_DN_CONV_V_DONE:

    // Thread 128 computes beta and decay (in parallel with V above!)
    setp.ne.u32 %p0, %r_tid, 128;
    @%p0 bra L_DN_AB_DONE;
    mul.wide.u32 %rd_tmp0, %r_bid, 4;
    // beta = sigmoid(g_qkvzba[8192 + h])
    add.u64 %rd_tmp1, %rd_qkvzba, 32768;
    add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.global.f32 %f_t0, [%rd_tmp1];
""")
    b.fast_sigmoid("%f_beta", "%f_t0")
    b.emit("""    st.shared.f32 [%rd_smem + 2052], %f_beta;
    // alpha = g_qkvzba[8208 + h], x = alpha + dt_bias[h]
    add.u64 %rd_tmp1, %rd_qkvzba, 32832;
    add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp0;
    ld.global.f32 %f_t0, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_p4, %rd_tmp0;
    ld.global.f32 %f_t1, [%rd_tmp1];
    add.f32 %f_t0, %f_t0, %f_t1;
    // softplus(x): if x > 20.0 -> x else ln(1 + exp(x))
    setp.gt.f32 %p0, %f_t0, 0f41A00000;
    @%p0 mov.f32 %f_t2, %f_t0;
    @%p0 bra L_DN_SP_DONE;
""")
    b.fast_exp("%f_t1", "%f_t0")
    b.emit("""    add.f32 %f_t1, %f_t1, 0f3F800000;
    lg2.approx.ftz.f32 %f_t1, %f_t1;
    mul.f32 %f_t2, %f_t1, 0f3F317218; // * ln(2)
L_DN_SP_DONE:
    add.u64 %rd_tmp1, %rd_p3, %rd_tmp0; // neg_exp_a[h]
    ld.global.f32 %f_t1, [%rd_tmp1];
    mul.f32 %f_t1, %f_t1, %f_t2;
""")
    b.fast_exp("%f_decay", "%f_t1")
    b.emit("""    st.shared.f32 [%rd_smem + 2048], %f_decay;
L_DN_AB_DONE:
    bar.sync 0;

    // L2-normalize s_q (warp 0) and s_k (warp 1) simultaneously!
    // Each lane owns 4 contiguous floats [lane*4 .. lane*4+3] via v4.f32!
    setp.ge.u32 %p0, %r_warp, 2;
    @%p0 bra L_DN_L2_DONE;
    shl.b32 %r_tmp0, %r_warp, 9; // warp 0 -> 0 (s_q), warp 1 -> 512 (s_k)
    cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0;
    fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0;
    fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0;
    fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    // eps = 1e-6 (0x358637BD); Q also scales by 1/sqrt(128) = 0.0883883476 (0x3DB504F3)
    add.f32 %f_acc0, %f_acc0, 0f358637BD;
    rsqrt.approx.f32 %f_acc0, %f_acc0;
    setp.eq.u32 %p0, %r_warp, 0;
    @%p0 mul.f32 %f_acc0, %f_acc0, 0f3DB504F3;
    mul.f32 %f_x0, %f_x0, %f_acc0;
    mul.f32 %f_x1, %f_x1, %f_acc0;
    mul.f32 %f_x2, %f_x2, %f_acc0;
    mul.f32 %f_x3, %f_x3, %f_acc0;
    st.shared.v4.f32 [%rd_tmp0], {%f_x0, %f_x1, %f_x2, %f_x3};
L_DN_L2_DONE:
    bar.sync 0;

    // ── 128-bit Vectorized State Recurrence (ALL 8 warps, 16 j-rows per warp!) ──
    // Load q_reg[4] and k_reg[4] ONCE into registers — ZERO SMEM reads for q/k inside loop!
    add.u64 %rd_tmp0, %rd_smem, %rd_lane16;
    ld.shared.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_tmp0];
    ld.shared.v4.f32 {%f_k0, %f_k1, %f_k2, %f_k3}, [%rd_tmp0 + 512];
    ld.shared.f32 %f_decay, [%rd_smem + 2048];
    ld.shared.f32 %f_beta, [%rd_smem + 2052];

    // kq = dot(k, q) in registers in 5 cycles!
    mul.f32 %f_kq, %f_q0, %f_k0;
    fma.rn.f32 %f_kq, %f_q1, %f_k1, %f_kq;
    fma.rn.f32 %f_kq, %f_q2, %f_k2, %f_kq;
    fma.rn.f32 %f_kq, %f_q3, %f_k3, %f_kq;
""")
    b.warp_reduce_sum("%f_kq")
    b.emit("""    // State head base = rd_dn_base + subidx * 1048576 + bid * 65536
    mul.wide.u32 %rd_tmp0, %r_subidx, 1048576;
    mul.wide.u32 %rd_tmp1, %r_bid, 65536;
    add.u64 %rd_w0, %rd_dn_base, %rd_tmp0;
    add.u64 %rd_w0, %rd_w0, %rd_tmp1;
    add.u64 %rd_w0, %rd_w0, %rd_lane16; // + lane*16

    // j = warp .. 127 step 8 (stride = 8 rows * 512 bytes = 4096 bytes)
    mov.u32 %r_j, %r_warp;
    mul.wide.u32 %rd_tmp0, %r_warp, 512;
    add.u64 %rd_w0, %rd_w0, %rd_tmp0;

L_DN_JLOOP:
    setp.ge.u32 %p0, %r_j, 128;
    @%p0 bra L_DN_JLOOP_DONE;

    // ONE 128-bit load = entire 128-float state row across warp!
    ld.global.cs.v4.f32 {%f_s0, %f_s1, %f_s2, %f_s3}, [%rd_w0];

    mul.f32 %f_stk, %f_s0, %f_k0;
    fma.rn.f32 %f_stk, %f_s1, %f_k1, %f_stk;
    fma.rn.f32 %f_stk, %f_s2, %f_k2, %f_stk;
    fma.rn.f32 %f_stk, %f_s3, %f_k3, %f_stk;

    mul.f32 %f_sqv, %f_s0, %f_q0;
    fma.rn.f32 %f_sqv, %f_s1, %f_q1, %f_sqv;
    fma.rn.f32 %f_sqv, %f_s2, %f_q2, %f_sqv;
    fma.rn.f32 %f_sqv, %f_s3, %f_q3, %f_sqv;
""")
    b.warp_reduce_sum("%f_stk")
    b.warp_reduce_sum("%f_sqv")
    b.emit("""    // Load s_v[j] from smem[1024 + j*4]
    shl.b32 %r_tmp0, %r_j, 2;
    add.u32 %r_tmp1, %r_tmp0, 1024;
    cvt.u64.u32 %rd_tmp1, %r_tmp1;
    add.u64 %rd_tmp1, %rd_smem, %rd_tmp1;
    ld.shared.f32 %f_vj, [%rd_tmp1];

    // err = (v_j - decay * stk) * beta
    neg.f32 %f_t0, %f_decay;
    fma.rn.f32 %f_err, %f_t0, %f_stk, %f_vj;
    mul.f32 %f_err, %f_err, %f_beta;

    // o_j = decay * sqv + err * kq -> store smem[1536 + j*4]
    mul.f32 %f_t0, %f_decay, %f_sqv;
    fma.rn.f32 %f_t0, %f_err, %f_kq, %f_t0;
    add.u32 %r_tmp1, %r_tmp0, 1536;
    cvt.u64.u32 %rd_tmp1, %r_tmp1;
    add.u64 %rd_tmp1, %rd_smem, %rd_tmp1;
    @%p_lane0 st.shared.f32 [%rd_tmp1], %f_t0;

    // s_new = s * decay + k * err -> ONE 128-bit store!
    mul.f32 %f_s0, %f_s0, %f_decay; fma.rn.f32 %f_s0, %f_k0, %f_err, %f_s0;
    mul.f32 %f_s1, %f_s1, %f_decay; fma.rn.f32 %f_s1, %f_k1, %f_err, %f_s1;
    mul.f32 %f_s2, %f_s2, %f_decay; fma.rn.f32 %f_s2, %f_k2, %f_err, %f_s2;
    mul.f32 %f_s3, %f_s3, %f_decay; fma.rn.f32 %f_s3, %f_k3, %f_err, %f_s3;
    st.global.cs.v4.f32 [%rd_w0], {%f_s0, %f_s1, %f_s2, %f_s3};

    add.u32 %r_j, %r_j, 8;
    add.u64 %rd_w0, %rd_w0, 4096;
    bra L_DN_JLOOP;
L_DN_JLOOP_DONE:
    bar.sync 0;

    // ── Gated RMSNorm on s_dn_out[0..127] (threads 0..127, 4 warps) ──
    // Warp 0 reduces all 128 floats via 4 floats/lane (v4.f32) in ONE warp — zero extra bar.sync!
    setp.ne.u32 %p0, %r_warp, 0;
    @%p0 bra L_DN_GN_W0_DONE;
    add.u64 %rd_tmp0, %rd_smem, 1536;
    add.u64 %rd_tmp0, %rd_tmp0, %rd_lane16;
    ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp0];
    mul.f32 %f_acc0, %f_x0, %f_x0;
    fma.rn.f32 %f_acc0, %f_x1, %f_x1, %f_acc0;
    fma.rn.f32 %f_acc0, %f_x2, %f_x2, %f_acc0;
    fma.rn.f32 %f_acc0, %f_x3, %f_x3, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    // rstd = rsqrt(sum / 128.0 + 1e-6)  (1/128 = 0x3C000000)
    fma.rn.f32 %f_acc0, %f_acc0, 0f3C000000, 0f358637BD;
    rsqrt.approx.f32 %f_rstd, %f_acc0;
    // Load gnorm_w[lane*4..+3] (NO +1.0!) and z[h*128 + lane*4..+3]
    add.u64 %rd_tmp1, %rd_p5, %rd_lane16;
    ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp1];
    mul.wide.u32 %rd_tmp2, %r_bid, 512; // h * 128 * 4
    add.u64 %rd_tmp1, %rd_qkvzba, 24576; // 6144 * 4
    add.u64 %rd_tmp1, %rd_tmp1, %rd_tmp2;
    add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    ld.global.v4.f32 {%f_t0, %f_t1, %f_t2, %f_t3}, [%rd_tmp1];
""")
    for i in range(4):
        b.fast_silu(f"%f_t{i}", f"%f_t{i}", "%f_s0")
        b.emit(f"    mul.f32 %f_x{i}, %f_x{i}, %f_rstd;")
        b.emit(f"    mul.f32 %f_x{i}, %f_x{i}, %f_w{i};")
        b.emit(f"    mul.f32 %f_x{i}, %f_x{i}, %f_t{i};")
    b.emit("""    // Store g_attn_out[h*128 + lane*4..+3]
    add.u64 %rd_tmp1, %rd_attn_out, %rd_tmp2;
    add.u64 %rd_tmp1, %rd_tmp1, %rd_lane16;
    st.global.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};
L_DN_GN_W0_DONE:

L_DN_REC_DONE:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64;
    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;
    @%p_b0t0 add.u64 %rd_pc1, %rd_pc1, %rd_pt1;
""")
    b.grid_sync("dn_p23", prof_slot=7)

    # Phase 4: out_proj + residual -> g_hidden
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    b.emit_load_global_to_smem("dn_out", "%rd_attn_out", 2048)
    b.emit_matvec_bf16_2row("dn_oproj", "%rd_p6", "%rd_hidden", 2048, 1024, mode="res", res_ptr="%rd_residual")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64;")
    b.emit("    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;")
    b.emit("    @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;")
    b.grid_sync("dn_p4", prof_slot=7)

    # Set MLP pointers (%rd_p7=post_norm, %rd_p8=gate_up, %rd_p9=down_proj) and jump to MLP!
    b.emit("    bra L_MLP_PHASE;")

    # =========================================================================
    # FULL ATTENTION LAYER (6 layers)
    # =========================================================================
    b.emit("L_FULL_ATTN:")
    b.emit("    // ==================== FULL ATTENTION LAYER ====================")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    # Load FA offsets: 0=in_norm, 1=qkv(5120), 2=q_norm, 3=k_norm, 4=o_proj, 5=post_norm, 6=gate_up, 7=down_proj
    for idx in range(8):
        b.emit(f"    ld.global.u64 %rd_p{idx}, [%rd_desc + {16 + idx * 8}];")
        b.emit(f"    add.u64 %rd_p{idx}, %rd_wbase, %rd_p{idx};")

    # Phase 1: RMSNorm + fused [q_proj(4096), k_proj(512), v_proj(512)] (5120 x 1024)
    b.emit_rmsnorm_1024("fa_in", True, "%rd_p0", True)
    b.emit_matvec_bf16_2row("fa_qkv", "%rd_p1", "%rd_qkvzba", 1024, 5120, mode="plain")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64;")
    b.emit("    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;")
    b.emit("    @%p_b0t0 add.u64 %rd_pc0, %rd_pc0, %rd_pt1;")
    b.grid_sync("fa_p1", prof_slot=7)

    # Phase 2: QK-Norm + Range-Reduced Precomputed Partial RoPE + KV Cache Write (10 CTAs in parallel!)
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    b.emit("    setp.ge.u32 %p0, %r_bid, 10;")
    b.emit("    @%p0 bra L_FA_P2_DONE;")
    b.emit("    @!%p_w0 bra L_FA_P2_DONE;")

    # Precompute cos/sin for lane = 0..31 using precomputed rope_inv_freq[lane] + 2pi range reduction!
    b.emit("""    // angle = pos * inv_freq[lane]; range-reduce: angle -= rint(angle * (1/(2*pi))) * (2*pi)
    cvt.rn.f32.u32 %f_t0, %r_pos;
    mul.wide.u32 %rd_tmp0, %r_lane, 4;
    add.u64 %rd_tmp1, %rd_rope, %rd_tmp0;
    ld.global.f32 %f_t1, [%rd_tmp1];
    mul.f32 %f_ang, %f_t0, %f_t1;
    // 1/(2*pi) = 0.15915494309189535 (0x3E22F983), 2*pi = 6.283185307179586 (0x40C90FDB)
    mul.f32 %f_t2, %f_ang, 0f3E22F983;
    cvt.rni.f32.f32 %f_t2, %f_t2;
    neg.f32 %f_t2, %f_t2;
    fma.rn.f32 %f_ang, %f_t2, 0f40C90FDB, %f_ang;
    cos.approx.f32 %f_cv, %f_ang;
    sin.approx.f32 %f_sv, %f_ang;

    setp.ge.u32 %p1, %r_bid, 8; // p1 = is_KV (bid 8, 9)
    @%p1 bra L_FA_P2_KV;

    // --- Q head qh = bid (0..7), ptr = g_qkvzba + qh * 2048 (512 floats: 256 Q + 256 gate) ---
    mul.wide.u32 %rd_tmp0, %r_bid, 2048;
    add.u64 %rd_w0, %rd_qkvzba, %rd_tmp0;
    // Compute sum(q[0..255]^2): lane owns lane + 32*k for k=0..7
    mov.f32 %f_acc0, 0f00000000;
    mul.wide.u32 %rd_tmp1, %r_lane, 4;
    add.u64 %rd_w1, %rd_w0, %rd_tmp1;
    ld.global.f32 %f_q0, [%rd_w1 + 0];    fma.rn.f32 %f_acc0, %f_q0, %f_q0, %f_acc0;
    ld.global.f32 %f_q1, [%rd_w1 + 128];  fma.rn.f32 %f_acc0, %f_q1, %f_q1, %f_acc0;
    ld.global.f32 %f_q2, [%rd_w1 + 256];  fma.rn.f32 %f_acc0, %f_q2, %f_q2, %f_acc0;
    ld.global.f32 %f_q3, [%rd_w1 + 384];  fma.rn.f32 %f_acc0, %f_q3, %f_q3, %f_acc0;
    ld.global.f32 %f_q4, [%rd_w1 + 512];  fma.rn.f32 %f_acc0, %f_q4, %f_q4, %f_acc0;
    ld.global.f32 %f_q5, [%rd_w1 + 640];  fma.rn.f32 %f_acc0, %f_q5, %f_q5, %f_acc0;
    ld.global.f32 %f_q6, [%rd_w1 + 768];  fma.rn.f32 %f_acc0, %f_q6, %f_q6, %f_acc0;
    ld.global.f32 %f_q7, [%rd_w1 + 896];  fma.rn.f32 %f_acc0, %f_q7, %f_q7, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    // rstd = rsqrt(sum / 256.0 + 1e-6)  (1/256 = 0x3B800000)
    fma.rn.f32 %f_acc0, %f_acc0, 0f3B800000, 0f358637BD;
    rsqrt.approx.f32 %f_rstd, %f_acc0;
    // Apply q_norm (rd_p2) + partial RoPE on pair (q0=lane, q1=lane+32)
    add.u64 %rd_w2, %rd_p2, %rd_tmp1;
    ld.global.f32 %f_w0, [%rd_w2 + 0];    mul.f32 %f_q0, %f_q0, %f_rstd; mul.f32 %f_q0, %f_q0, %f_w0;
    ld.global.f32 %f_w1, [%rd_w2 + 128];  mul.f32 %f_q1, %f_q1, %f_rstd; mul.f32 %f_q1, %f_q1, %f_w1;
    // Rotate (q0, q1)
    mul.f32 %f_t0, %f_q0, %f_cv; neg.f32 %f_t2, %f_sv; fma.rn.f32 %f_t0, %f_q1, %f_t2, %f_t0;
    mul.f32 %f_t1, %f_q0, %f_sv; fma.rn.f32 %f_t1, %f_q1, %f_cv, %f_t1;
    st.global.f32 [%rd_w1 + 0], %f_t0;
    st.global.f32 [%rd_w1 + 128], %f_t1;
    // Non-rotary dims 64..255
    ld.global.f32 %f_w2, [%rd_w2 + 256]; mul.f32 %f_q2, %f_q2, %f_rstd; mul.f32 %f_q2, %f_q2, %f_w2; st.global.f32 [%rd_w1 + 256], %f_q2;
    ld.global.f32 %f_w3, [%rd_w2 + 384]; mul.f32 %f_q3, %f_q3, %f_rstd; mul.f32 %f_q3, %f_q3, %f_w3; st.global.f32 [%rd_w1 + 384], %f_q3;
    ld.global.f32 %f_w4, [%rd_w2 + 512]; mul.f32 %f_q4, %f_q4, %f_rstd; mul.f32 %f_q4, %f_q4, %f_w4; st.global.f32 [%rd_w1 + 512], %f_q4;
    ld.global.f32 %f_w5, [%rd_w2 + 640]; mul.f32 %f_q5, %f_q5, %f_rstd; mul.f32 %f_q5, %f_q5, %f_w5; st.global.f32 [%rd_w1 + 640], %f_q5;
    ld.global.f32 %f_w6, [%rd_w2 + 768]; mul.f32 %f_q6, %f_q6, %f_rstd; mul.f32 %f_q6, %f_q6, %f_w6; st.global.f32 [%rd_w1 + 768], %f_q6;
    ld.global.f32 %f_w7, [%rd_w2 + 896]; mul.f32 %f_q7, %f_q7, %f_rstd; mul.f32 %f_q7, %f_q7, %f_w7; st.global.f32 [%rd_w1 + 896], %f_q7;
    bra L_FA_P2_DONE;

L_FA_P2_KV:
    // --- KV head kvh = bid - 8 (0..1) ---
    sub.u32 %r_tmp0, %r_bid, 8;
    // K source: g_qkvzba + (4096 + kvh*256)*4
    mul.wide.u32 %rd_tmp0, %r_tmp0, 1024;
    add.u64 %rd_w0, %rd_qkvzba, 16384;
    add.u64 %rd_w0, %rd_w0, %rd_tmp0;
    mul.wide.u32 %rd_tmp1, %r_lane, 4;
    add.u64 %rd_w1, %rd_w0, %rd_tmp1;

    mov.f32 %f_acc0, 0f00000000;
    ld.global.f32 %f_q0, [%rd_w1 + 0];    fma.rn.f32 %f_acc0, %f_q0, %f_q0, %f_acc0;
    ld.global.f32 %f_q1, [%rd_w1 + 128];  fma.rn.f32 %f_acc0, %f_q1, %f_q1, %f_acc0;
    ld.global.f32 %f_q2, [%rd_w1 + 256];  fma.rn.f32 %f_acc0, %f_q2, %f_q2, %f_acc0;
    ld.global.f32 %f_q3, [%rd_w1 + 384];  fma.rn.f32 %f_acc0, %f_q3, %f_q3, %f_acc0;
    ld.global.f32 %f_q4, [%rd_w1 + 512];  fma.rn.f32 %f_acc0, %f_q4, %f_q4, %f_acc0;
    ld.global.f32 %f_q5, [%rd_w1 + 640];  fma.rn.f32 %f_acc0, %f_q5, %f_q5, %f_acc0;
    ld.global.f32 %f_q6, [%rd_w1 + 768];  fma.rn.f32 %f_acc0, %f_q6, %f_q6, %f_acc0;
    ld.global.f32 %f_q7, [%rd_w1 + 896];  fma.rn.f32 %f_acc0, %f_q7, %f_q7, %f_acc0;
""")
    b.warp_reduce_sum("%f_acc0")
    b.emit("""    fma.rn.f32 %f_acc0, %f_acc0, 0f3B800000, 0f358637BD;
    rsqrt.approx.f32 %f_rstd, %f_acc0;
    add.u64 %rd_w2, %rd_p3, %rd_tmp1; // k_norm
    ld.global.f32 %f_w0, [%rd_w2 + 0];    mul.f32 %f_q0, %f_q0, %f_rstd; mul.f32 %f_q0, %f_q0, %f_w0;
    ld.global.f32 %f_w1, [%rd_w2 + 128];  mul.f32 %f_q1, %f_q1, %f_rstd; mul.f32 %f_q1, %f_q1, %f_w1;
    mul.f32 %f_t0, %f_q0, %f_cv; neg.f32 %f_t2, %f_sv; fma.rn.f32 %f_t0, %f_q1, %f_t2, %f_t0;
    mul.f32 %f_t1, %f_q0, %f_sv; fma.rn.f32 %f_t1, %f_q1, %f_cv, %f_t1;
    mov.f32 %f_q0, %f_t0; mov.f32 %f_q1, %f_t1;
    ld.global.f32 %f_w2, [%rd_w2 + 256]; mul.f32 %f_q2, %f_q2, %f_rstd; mul.f32 %f_q2, %f_q2, %f_w2;
    ld.global.f32 %f_w3, [%rd_w2 + 384]; mul.f32 %f_q3, %f_q3, %f_rstd; mul.f32 %f_q3, %f_q3, %f_w3;
    ld.global.f32 %f_w4, [%rd_w2 + 512]; mul.f32 %f_q4, %f_q4, %f_rstd; mul.f32 %f_q4, %f_q4, %f_w4;
    ld.global.f32 %f_w5, [%rd_w2 + 640]; mul.f32 %f_q5, %f_q5, %f_rstd; mul.f32 %f_q5, %f_q5, %f_w5;
    ld.global.f32 %f_w6, [%rd_w2 + 768]; mul.f32 %f_q6, %f_q6, %f_rstd; mul.f32 %f_q6, %f_q6, %f_w6;
    ld.global.f32 %f_w7, [%rd_w2 + 896]; mul.f32 %f_q7, %f_q7, %f_rstd; mul.f32 %f_q7, %f_q7, %f_w7;

    // Destination K/V cache slot: base + subidx*fa_layer_stride + kvh*fa_head_stride + pos*512
    cvt.u64.u32 %rd_tmp2, %r_subidx;
    mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride;
    cvt.u64.u32 %rd_tmp3, %r_tmp0; // kvh
    mul.lo.u64 %rd_tmp3, %rd_tmp3, %rd_fa_head_stride;
    add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;
    mul.wide.u32 %rd_tmp3, %r_pos, 512;
    add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;

    // Write K (BF16) at lane*2 + 64*k
    add.u64 %rd_w3, %rd_kcache_base, %rd_tmp2;
    mul.wide.u32 %rd_tmp3, %r_lane, 2;
    add.u64 %rd_w3, %rd_w3, %rd_tmp3;
""")
    for k_idx in range(8):
        b.emit(f"    cvt.rn.bf16.f32 %h_tmp0, %f_q{k_idx};")
        b.emit(f"    st.global.b16 [%rd_w3 + {k_idx * 64}], %h_tmp0;")
    b.emit("""    // Write V (BF16): source g_qkvzba + (4608 + kvh*256)*4 + lane*4 + 128*k
    add.u64 %rd_w1, %rd_qkvzba, 18432;
    add.u64 %rd_w1, %rd_w1, %rd_tmp0;
    add.u64 %rd_w1, %rd_w1, %rd_tmp1;
    add.u64 %rd_w3, %rd_vcache_base, %rd_tmp2;
    mul.wide.u32 %rd_tmp3, %r_lane, 2;
    add.u64 %rd_w3, %rd_w3, %rd_tmp3;
""")
    for k_idx in range(8):
        b.emit(f"    ld.global.f32 %f_t0, [%rd_w1 + {k_idx * 128}];")
        b.emit("    cvt.rn.bf16.f32 %h_tmp0, %f_t0;")
        b.emit(f"    st.global.b16 [%rd_w3 + {k_idx * 64}], %h_tmp0;")

    b.emit("L_FA_P2_DONE:")
    b.grid_sync("fa_p2", prof_slot=7)

    # Phase 3: Vectorized 128-bit Online-Softmax Full Attention + Sigmoid Output Gate
    b.emit("""    // --- Full Attention Phase 3 (8 CTAs, 8 warps/CTA, 128-bit v4.u32 KV loads!) ---
    setp.ge.u32 %p0, %r_bid, 8;
    @%p0 bra L_FA_P3_DONE;

    // Q head qh = bid (0..7), kvh = qh >> 2
    mul.wide.u32 %rd_tmp0, %r_bid, 2048;
    add.u64 %rd_w0, %rd_qkvzba, %rd_tmp0; // q_head[0..255], gate[256..511]
    // Each lane loads 8 CONTIGUOUS Q floats [lane*8 .. lane*8+7] -> 2x v4.f32!
    add.u64 %rd_tmp1, %rd_w0, %rd_lane32;
    ld.global.v4.f32 {%f_q0, %f_q1, %f_q2, %f_q3}, [%rd_tmp1];
    ld.global.v4.f32 {%f_q4, %f_q5, %f_q6, %f_q7}, [%rd_tmp1 + 16];

    // KV head base for this layer & kvh
    cvt.u64.u32 %rd_tmp2, %r_subidx;
    mul.lo.u64 %rd_tmp2, %rd_tmp2, %rd_fa_layer_stride;
    shr.u32 %r_tmp0, %r_bid, 2; // kvh
    cvt.u64.u32 %rd_tmp3, %r_tmp0;
    mul.lo.u64 %rd_tmp3, %rd_tmp3, %rd_fa_head_stride;
    add.u64 %rd_tmp2, %rd_tmp2, %rd_tmp3;
    add.u64 %rd_w1, %rd_kcache_base, %rd_tmp2; // k_base
    add.u64 %rd_w2, %rd_vcache_base, %rd_tmp2; // v_base
    add.u64 %rd_w1, %rd_w1, %rd_lane16;        // + lane*16 (8 bf16s!)
    add.u64 %rd_w2, %rd_w2, %rd_lane16;

    // Initialize online softmax state (max_s = -1e30f finite -> 0xF193E594)
    mov.f32 %f_maxs, 0fF193E594;
    mov.f32 %f_sume, 0f00000000;
    mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000;
    mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000;
    mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000;
    mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000;

    // Loop p = warp .. pos (inclusive! cache_len = pos + 1) step 8
    add.u32 %r_pend, %r_pos, 1;
    mov.u32 %r_p, %r_warp;
    mul.wide.u32 %rd_tmp0, %r_warp, 512;
    add.u64 %rd_w1, %rd_w1, %rd_tmp0;
    add.u64 %rd_w2, %rd_w2, %rd_tmp0;

L_FA_KVLOOP:
    setp.ge.u32 %p0, %r_p, %r_pend;
    @%p0 bra L_FA_KVLOOP_DONE;

    // ONE 128-bit load for 8 contiguous K bf16s + ONE 128-bit load for 8 V bf16s!
    ld.global.cs.v4.u32 {%r_a0, %r_a1, %r_a2, %r_a3}, [%rd_w1];
    ld.global.cs.v4.u32 {%r_b0, %r_b1, %r_b2, %r_b3}, [%rd_w2];

    mov.f32 %f_score, 0f00000000;
    // Dot Q[0..7] with K[0..7] (using 1-cycle shl/and unpack!)
""")
    for idx, (u, q0, q1) in enumerate([
        ("%r_a0", "%f_q0", "%f_q1"), ("%r_a1", "%f_q2", "%f_q3"),
        ("%r_a2", "%f_q4", "%f_q5"), ("%r_a3", "%f_q6", "%f_q7"),
    ]):
        b.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0; fma.rn.f32 %f_score, %f_w0, {q0}, %f_score;")
        b.emit(f"    and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1; fma.rn.f32 %f_score, %f_w1, {q1}, %f_score;")
    b.warp_reduce_sum("%f_score")
    b.emit("    mul.f32 %f_score, %f_score, 0f3D800000;")  # * (1/sqrt(256) = 0.0625)
    b.emit("    max.f32 %f_nmax, %f_maxs, %f_score;")
    b.emit("    sub.f32 %f_t0, %f_maxs, %f_nmax;")
    b.fast_exp("%f_ediff", "%f_t0")
    b.emit("    sub.f32 %f_t1, %f_score, %f_nmax;")
    b.fast_exp("%f_wt", "%f_t1")
    b.emit("    fma.rn.f32 %f_sume, %f_sume, %f_ediff, %f_wt;")
    b.emit("    mov.f32 %f_maxs, %f_nmax;")
    # Accumulate V
    for u, o0, o1 in [
        ("%r_b0", "%f_o0", "%f_o1"), ("%r_b1", "%f_o2", "%f_o3"),
        ("%r_b2", "%f_o4", "%f_o5"), ("%r_b3", "%f_o6", "%f_o7"),
    ]:
        b.emit(f"    shl.b32 %r_u0, {u}, 16; mov.b32 %f_w0, %r_u0;")
        b.emit(f"    and.b32 %r_u1, {u}, 0xFFFF0000; mov.b32 %f_w1, %r_u1;")
        b.emit(f"    mul.f32 {o0}, {o0}, %f_ediff; fma.rn.f32 {o0}, %f_wt, %f_w0, {o0};")
        b.emit(f"    mul.f32 {o1}, {o1}, %f_ediff; fma.rn.f32 {o1}, %f_wt, %f_w1, {o1};")
    b.emit("""    add.u32 %r_p, %r_p, 8;
    add.u64 %rd_w1, %rd_w1, 4096;
    add.u64 %rd_w2, %rd_w2, 4096;
    bra L_FA_KVLOOP;
L_FA_KVLOOP_DONE:

    // Store warp partial outputs to smem[warp*1024 + lane*32] and max/sum to smem[8192..]
    shl.b32 %r_tmp0, %r_warp, 10;
    cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;
    st.shared.v4.f32 [%rd_tmp0], {%f_o0, %f_o1, %f_o2, %f_o3};
    st.shared.v4.f32 [%rd_tmp0 + 16], {%f_o4, %f_o5, %f_o6, %f_o7};
    @!%p_lane0 bra L_FA_WSTORE_DONE;
    shl.b32 %r_tmp0, %r_warp, 2;
    cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + 8192], %f_maxs;
    st.shared.f32 [%rd_tmp0 + 8224], %f_sume;
L_FA_WSTORE_DONE:
    bar.sync 0;

    // Warp 0 merges all 8 warps + applies sigmoid output gate!
    @!%p_w0 bra L_FA_P3_DONE;
    mov.f32 %f_maxs, 0fF193E594;
""")
    # Find global max across 8 warps
    for ww in range(8):
        b.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {8192 + ww * 4}];")
        b.emit("    max.f32 %f_maxs, %f_maxs, %f_t0;")
    b.emit("""    mov.f32 %f_sume, 0f00000000;
    mov.f32 %f_o0, 0f00000000; mov.f32 %f_o1, 0f00000000;
    mov.f32 %f_o2, 0f00000000; mov.f32 %f_o3, 0f00000000;
    mov.f32 %f_o4, 0f00000000; mov.f32 %f_o5, 0f00000000;
    mov.f32 %f_o6, 0f00000000; mov.f32 %f_o7, 0f00000000;
    add.u64 %rd_tmp1, %rd_smem, %rd_lane32;
""")
    for ww in range(8):
        l_skw = b.lbl(f"fa_mw_{ww}")
        b.emit(f"    ld.shared.f32 %f_t0, [%rd_smem + {8192 + ww * 4}];")
        b.emit("    setp.lt.f32 %p0, %f_t0, 0fF0000000;")  # skip unused warp (< -1e29)
        b.emit(f"    @%p0 bra {l_skw};")
        b.emit("    sub.f32 %f_t0, %f_t0, %f_maxs;")
        b.fast_exp("%f_wt", "%f_t0")
        b.emit(f"    ld.shared.f32 %f_t1, [%rd_smem + {8224 + ww * 4}];")
        b.emit("    fma.rn.f32 %f_sume, %f_t1, %f_wt, %f_sume;")
        b.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_tmp1 + {ww * 1024}];")
        b.emit(f"    ld.shared.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_tmp1 + {ww * 1024 + 16}];")
        for r in range(8):
            b.emit(f"    fma.rn.f32 %f_o{r}, %f_x{r}, %f_wt, %f_o{r};")
        b.emit(f"{l_skw}:")

    b.emit("""    // Normalize by 1/sume and multiply by sigmoid(gate)
    rcp.approx.ftz.f32 %f_rstd, %f_sume;
    // gate is at rd_w0 + 1024 + lane*32
    add.u64 %rd_tmp1, %rd_w0, 1024;
    add.u64 %rd_tmp1, %rd_tmp1, %rd_lane32;
    ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%rd_tmp1];
    ld.global.v4.f32 {%f_w4, %f_w5, %f_w6, %f_w7}, [%rd_tmp1 + 16];
""")
    for r in range(8):
        b.fast_sigmoid("%f_t0", f"%f_w{r}")
        b.emit(f"    mul.f32 %f_o{r}, %f_o{r}, %f_rstd;")
        b.emit(f"    mul.f32 %f_o{r}, %f_o{r}, %f_t0;")
    b.emit("""    // Write g_attn_out[qh*256 + lane*8..+7]
    mul.wide.u32 %rd_tmp0, %r_bid, 1024;
    add.u64 %rd_tmp0, %rd_attn_out, %rd_tmp0;
    add.u64 %rd_tmp0, %rd_tmp0, %rd_lane32;
    st.global.v4.f32 [%rd_tmp0], {%f_o0, %f_o1, %f_o2, %f_o3};
    st.global.v4.f32 [%rd_tmp0 + 16], {%f_o4, %f_o5, %f_o6, %f_o7};

L_FA_P3_DONE:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64;
    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;
    @%p_b0t0 add.u64 %rd_pc2, %rd_pc2, %rd_pt1;
""")
    b.grid_sync("fa_p3", prof_slot=7)

    # Phase 4: o_proj + residual -> g_hidden
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    b.emit_load_global_to_smem("fa_out", "%rd_attn_out", 2048)
    b.emit_matvec_bf16_2row("fa_oproj", "%rd_p4", "%rd_hidden", 2048, 1024, mode="res", res_ptr="%rd_residual")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64;")
    b.emit("    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;")
    b.emit("    @%p_b0t0 add.u64 %rd_pc3, %rd_pc3, %rd_pt1;")
    b.grid_sync("fa_p4", prof_slot=7)

    # Map FA MLP pointers (%rd_p5, %rd_p6, %rd_p7) -> shared (%rd_p7, %rd_p8, %rd_p9)
    b.emit("    mov.u64 %rd_p9, %rd_p7;")
    b.emit("    mov.u64 %rd_p8, %rd_p6;")
    b.emit("    mov.u64 %rd_p7, %rd_p5;")

    # =========================================================================
    # SHARED PHASE 5: SWIGLU MLP (all 24 layers)
    # =========================================================================
    b.emit("L_MLP_PHASE:")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    b.emit_rmsnorm_1024("mlp_in", False, "%rd_p7", True)
    b.emit_matvec_bf16_2row("mlp_gateup", "%rd_p8", "%rd_mlp_inter", 1024, 3584, mode="silu_mul")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64;")
    b.emit("    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;")
    b.emit("    @%p_b0t0 add.u64 %rd_pc4, %rd_pc4, %rd_pt1;")
    b.grid_sync("mlp_gu", prof_slot=7)

    b.emit("    @%p_b0t0 mov.u64 %rd_pt0, %clock64;")
    b.emit_load_global_to_smem("mlp_inter", "%rd_mlp_inter", 3584)
    b.emit_matvec_bf16_2row("mlp_down", "%rd_p9", "%rd_hidden", 3584, 1024, mode="res", res_ptr="%rd_residual")
    b.emit("    @%p_b0t0 mov.u64 %rd_pt1, %clock64;")
    b.emit("    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;")
    b.emit("    @%p_b0t0 add.u64 %rd_pc5, %rd_pc5, %rd_pt1;")
    b.grid_sync("mlp_dn", prof_slot=7)

    # Optional strangler-fig debug dump after layer %r_layer (CTA 0 only)
    b.emit("""    setp.eq.u32 %p0, %r_layer, %r_debug_layer;
    and.pred %p0, %p0, %p_b0;
    @!%p0 bra L_NO_DBG_LAYER;
    shl.b32 %r_tmp0, %r_tid, 4;
    cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp1, %rd_hidden, %rd_tmp0;
    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_debug_out, %rd_tmp0;
    st.global.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};
L_NO_DBG_LAYER:
    add.u32 %r_layer, %r_layer, 1;
    bra L_LAYER_LOOP;
L_LAYERS_DONE:
""")

    # =========================================================================
    # FINAL RMSNORM + 4-ROW REGISTER-BLOCKED 248,320-VOCAB LM_HEAD + ARGMAX
    # Skip LM_HEAD on prompt prefill steps where step + 1 < feed_len!
    # =========================================================================
    b.emit("""    add.u32 %r_tmp0, %r_step, 1;
    setp.lt.u32 %p0, %r_tmp0, %r_feed_len;
    @%p0 bra L_STEP_NEXT;

    @%p_b0t0 mov.u64 %rd_pt0, %clock64;
""")
    b.emit_rmsnorm_1024("final_norm", False, "%rd_fnorm", False)

    # Optional debug dump of final normalized vector (debug_layer == 24)
    b.emit("""    setp.eq.u32 %p0, %r_debug_layer, 24;
    and.pred %p0, %p0, %p_b0;
    @!%p0 bra L_NO_DBG_FN;
    shl.b32 %r_tmp0, %r_tid, 4;
    cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp1, %rd_smem, %rd_tmp0;
    ld.shared.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_debug_out, %rd_tmp0;
    st.global.v4.f32 [%rd_tmp1], {%f_x0, %f_x1, %f_x2, %f_x3};
L_NO_DBG_FN:

    // 4-row register-blocked LM_HEAD: 248320 / 4 = 62080 quads!
    add.u32 %r_tmp0, %r_nctas_m1, 62080;
    div.u32 %r_ppc, %r_tmp0, %r_nctas;
    mul.lo.u32 %r_pstart, %r_bid, %r_ppc;
    add.u32 %r_pend, %r_pstart, %r_ppc;
    min.u32 %r_pend, %r_pend, 62080;
    add.u32 %r_p, %r_pstart, %r_warp;

    mov.f32 %f_best_val, 0fF193E594; // -1e30f
    mov.u32 %r_best_idx, 0;

    add.u64 %rd_sx, %rd_smem, %rd_lane32;

L_LM_QLOOP:
    setp.ge.u32 %p0, %r_p, %r_pend;
    @%p0 bra L_LM_QLOOP_DONE;

    // 4 consecutive rows starting at row0 = 4 * p (each row = 2048 bytes!)
    shl.b32 %r_row0, %r_p, 2;
    mul.wide.u32 %rd_w0, %r_row0, 2048;
    add.u64 %rd_w0, %rd_embed, %rd_w0;
    add.u64 %rd_w0, %rd_w0, %rd_lane16;
    add.u64 %rd_w1, %rd_w0, 2048;
    add.u64 %rd_w2, %rd_w0, 4096;
    add.u64 %rd_w3, %rd_w0, 6144;

    mov.f32 %f_acc0, 0f00000000;
    mov.f32 %f_acc1, 0f00000000;
    mov.f32 %f_acc2, 0f00000000;
    mov.f32 %f_acc3, 0f00000000;
""")
    # Unroll all 4 K-iterations (4 * 256 = 1024): 1 SMEM read reused across 4 streaming 128-bit weight loads!
    for ki in range(4):
        sx_off = ki * 1024
        w_off = ki * 512
        b.emit(f"    ld.shared.v4.f32 {{%f_x0, %f_x1, %f_x2, %f_x3}}, [%rd_sx + {sx_off}];")
        b.emit(f"    ld.shared.v4.f32 {{%f_x4, %f_x5, %f_x6, %f_x7}}, [%rd_sx + {sx_off + 16}];")
        b.emit(f"    ld.global.L1::no_allocate.v4.u32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%rd_w0 + {w_off}];")
        b.emit(f"    ld.global.L1::no_allocate.v4.u32 {{%r_b0, %r_b1, %r_b2, %r_b3}}, [%rd_w1 + {w_off}];")
        b.emit(f"    ld.global.L1::no_allocate.v4.u32 {{%r_c0, %r_c1, %r_c2, %r_c3}}, [%rd_w2 + {w_off}];")
        b.emit(f"    ld.global.L1::no_allocate.v4.u32 {{%r_d0, %r_d1, %r_d2, %r_d3}}, [%rd_w3 + {w_off}];")
        b.bf16_dot8_accum("%f_acc0", "%r_a0", "%r_a1", "%r_a2", "%r_a3")
        b.bf16_dot8_accum("%f_acc1", "%r_b0", "%r_b1", "%r_b2", "%r_b3")
        b.bf16_dot8_accum("%f_acc2", "%r_c0", "%r_c1", "%r_c2", "%r_c3")
        b.bf16_dot8_accum("%f_acc3", "%r_d0", "%r_d1", "%r_d2", "%r_d3")

    for r_i in range(4):
        b.warp_reduce_sum(f"%f_acc{r_i}")

    b.emit("""    @!%p_lane0 bra L_LM_UPD_DONE;
    setp.gt.f32 %p0, %f_acc0, %f_best_val;
    @%p0 mov.f32 %f_best_val, %f_acc0; @%p0 mov.u32 %r_best_idx, %r_row0;
    add.u32 %r_tmp0, %r_row0, 1;
    setp.gt.f32 %p0, %f_acc1, %f_best_val;
    @%p0 mov.f32 %f_best_val, %f_acc1; @%p0 mov.u32 %r_best_idx, %r_tmp0;
    add.u32 %r_tmp0, %r_row0, 2;
    setp.gt.f32 %p0, %f_acc2, %f_best_val;
    @%p0 mov.f32 %f_best_val, %f_acc2; @%p0 mov.u32 %r_best_idx, %r_tmp0;
    add.u32 %r_tmp0, %r_row0, 3;
    setp.gt.f32 %p0, %f_acc3, %f_best_val;
    @%p0 mov.f32 %f_best_val, %f_acc3; @%p0 mov.u32 %r_best_idx, %r_tmp0;
L_LM_UPD_DONE:
    add.u32 %r_p, %r_p, 8;
    bra L_LM_QLOOP;
L_LM_QLOOP_DONE:

    // Reduce 8 warps -> CTA argmax in smem[14336..], store to g_lm_vals[bid], g_lm_idxs[bid]
    @!%p_lane0 bra L_LM_WST_DONE;
    shl.b32 %r_tmp0, %r_warp, 2;
    cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    st.shared.f32 [%rd_tmp0 + 14336], %f_best_val;
    st.shared.u32 [%rd_tmp0 + 14464], %r_best_idx;
L_LM_WST_DONE:
    bar.sync 0;

    @!%p_w0 bra L_LM_CTA_DONE;
    setp.lt.u32 %p0, %r_lane, 8;
    mov.f32 %f_best_val, 0fF193E594;
    mov.u32 %r_best_idx, 0;
    shl.b32 %r_tmp0, %r_lane, 2;
    cvt.u64.u32 %rd_tmp0, %r_tmp0;
    add.u64 %rd_tmp0, %rd_smem, %rd_tmp0;
    @%p0 ld.shared.f32 %f_best_val, [%rd_tmp0 + 14336];
    @%p0 ld.shared.u32 %r_best_idx, [%rd_tmp0 + 14464];
""")
    # Warp argmax across lanes 0..7 (offsets 4, 2, 1)
    for off in (4, 2, 1):
        b.emit(f"    mov.b32 %r_sh0, %f_best_val;")
        b.emit(f"    shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff;")
        b.emit("    mov.b32 %f_cand_val, %r_sh1;")
        b.emit(f"    shfl.sync.bfly.b32 %r_cand_idx, %r_best_idx, {off}, 31, 0xffffffff;")
        b.emit("    setp.gt.f32 %p0, %f_cand_val, %f_best_val;")
        b.emit("    @%p0 mov.f32 %f_best_val, %f_cand_val;")
        b.emit("    @%p0 mov.u32 %r_best_idx, %r_cand_idx;")

    b.emit("""    @!%p_lane0 bra L_LM_CTA_DONE;
    mul.wide.u32 %rd_tmp0, %r_bid, 4;
    add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0;
    st.global.f32 [%rd_tmp1], %f_best_val;
    add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0;
    st.global.u32 [%rd_tmp1], %r_best_idx;
L_LM_CTA_DONE:
    @%p_b0t0 mov.u64 %rd_pt1, %clock64;
    @%p_b0t0 sub.u64 %rd_pt1, %rd_pt1, %rd_pt0;
    @%p_b0t0 add.u64 %rd_pc6, %rd_pc6, %rd_pt1;
""")
    b.grid_sync("lm_head", prof_slot=7)

    # CTA 0 warp 0 reduces all nctas results -> writes next_tok & p_out_tokens[out_idx]!
    b.emit("""    @!%p_b0 bra L_LM_FINAL_DONE;
    @!%p_w0 bra L_LM_FINAL_DONE;
    mov.f32 %f_best_val, 0fF193E594;
    mov.u32 %r_best_idx, 0;
    mov.u32 %r_k, %r_lane;
L_LM_GLOOP:
    setp.ge.u32 %p0, %r_k, %r_nctas;
    @%p0 bra L_LM_GLOOP_DONE;
    mul.wide.u32 %rd_tmp0, %r_k, 4;
    add.u64 %rd_tmp1, %rd_lm_vals, %rd_tmp0;
    ld.global.f32 %f_cand_val, [%rd_tmp1];
    add.u64 %rd_tmp1, %rd_lm_idxs, %rd_tmp0;
    ld.global.u32 %r_cand_idx, [%rd_tmp1];
    setp.gt.f32 %p0, %f_cand_val, %f_best_val;
    @%p0 mov.f32 %f_best_val, %f_cand_val;
    @%p0 mov.u32 %r_best_idx, %r_cand_idx;
    add.u32 %r_k, %r_k, 32;
    bra L_LM_GLOOP;
L_LM_GLOOP_DONE:
""")
    for off in (16, 8, 4, 2, 1):
        b.emit("    mov.b32 %r_sh0, %f_best_val;")
        b.emit(f"    shfl.sync.bfly.b32 %r_sh1, %r_sh0, {off}, 31, 0xffffffff;")
        b.emit("    mov.b32 %f_cand_val, %r_sh1;")
        b.emit(f"    shfl.sync.bfly.b32 %r_cand_idx, %r_best_idx, {off}, 31, 0xffffffff;")
        b.emit("    setp.gt.f32 %p0, %f_cand_val, %f_best_val;")
        b.emit("    @%p0 mov.f32 %f_best_val, %f_cand_val;")
        b.emit("    @%p0 mov.u32 %r_best_idx, %r_cand_idx;")

    b.emit("""    @!%p_lane0 bra L_LM_FINAL_DONE;
    st.global.release.gpu.u32 [%rd_next_tok], %r_best_idx;
    // out_idx = step - (feed_len > 0 ? feed_len - 1 : 0)
    setp.gt.u32 %p0, %r_feed_len, 0;
    sub.u32 %r_tmp0, %r_feed_len, 1;
    selp.u32 %r_tmp1, %r_tmp0, 0, %p0;
    sub.u32 %r_tmp1, %r_step, %r_tmp1;
    mul.wide.u32 %rd_tmp0, %r_tmp1, 4;
    add.u64 %rd_tmp0, %rd_out_toks, %rd_tmp0;
    st.global.u32 [%rd_tmp0], %r_best_idx;
L_LM_FINAL_DONE:
""")
    b.grid_sync("step_end", prof_slot=7)

    b.emit("""L_STEP_NEXT:
    add.u32 %r_step, %r_step, 1;
    bra L_STEP_LOOP;
L_STEP_DONE:

    // Save CTA 0 per-phase cycle counters
    @!%p_b0t0 bra L_RET;
    st.global.u64 [%rd_prof_out + 0],  %rd_pc0; // QKV / QKVZBA proj
    st.global.u64 [%rd_prof_out + 8],  %rd_pc1; // DeltaNet conv+rec+gnorm
    st.global.u64 [%rd_prof_out + 16], %rd_pc2; // FullAttn rope+kv+attn
    st.global.u64 [%rd_prof_out + 24], %rd_pc3; // O_proj + res
    st.global.u64 [%rd_prof_out + 32], %rd_pc4; // MLP gate_up_silu
    st.global.u64 [%rd_prof_out + 40], %rd_pc5; // MLP down + res
    st.global.u64 [%rd_prof_out + 48], %rd_pc6; // LM head + argmax
    st.global.u64 [%rd_prof_out + 56], %rd_pc7; // All grid_sync barriers
L_RET:
    ret;
}
""")
    return "\n".join(b.lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="megakernel/ptx/qwen35_08b_mega.ptx")
    args = ap.parse_args()
    ptx = generate_ptx()
    with open(args.out, "w") as f:
        f.write(ptx)
    print(f"Generated {args.out}: {len(ptx.splitlines())} lines ({len(ptx)} bytes)")


if __name__ == "__main__":
    main()
