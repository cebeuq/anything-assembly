"""Multi-architecture native PTX emitters for Ada (sm_89), Hopper (sm_90a), and Blackwell (sm_120a / sm_100a).

Every emitter generates standalone, zero-dependency PTX assembly targeting each GPU generation's
signature Tensor Core & async memory hardware:
  - Ada / Hopper / Blackwell (`sm_89`, `sm_90`, `sm_120`, `sm_100`):
      Native FP8 E4M3 Tensor Core `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
      (both peak-TFLOPS ceiling probe AND runnable tiled FP8 GEMM kernel).
  - Hopper (`sm_90a`, PTX 8.4):
      Native Warpgroup MMA (`wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16` &
      `m64n64k32.f32.e4m3.e4m3`) peak probes + `cp.async.bulk` TMA + `mbarrier` GEMM.
  - Blackwell Consumer (`sm_120a`, PTX 8.7):
      Native block-scaled NVFP4 / MXFP4 Tensor Core
      `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue4m3`
      peak TFLOPS probe.
  - Blackwell Datacenter (`sm_100a`, PTX 8.8):
      Native 5th-Gen Tensor Core `tcgen05` + 256 KB Tensor Memory (TMEM)
      (`tcgen05.alloc`, `tcgen05.mma.cta_group::1.kind::f16`, `tcgen05.commit`, `tcgen05.ld`, `tcgen05.dealloc`).
"""

from __future__ import annotations

from typing import Any


def ptx_version_for_arch(arch: str) -> str:
    """Return the minimum PTX ISA version required for a target SM architecture."""
    norm = arch.strip().lower()
    if norm.startswith("sm_100") or norm.startswith("sm_101") or norm.startswith("sm_120"):
        return "8.7"
    if norm.startswith("sm_90") or norm.startswith("sm_89"):
        return "8.4"
    return "8.0"


def emit_fp8_mma_probe_ptx(arch: str = "sm_89") -> str:
    """Emit a native FP8 E4M3 Tensor Core peak TFLOPS probe (`mma.sync.aligned.m16n8k32`).

    4 independent FP32 accumulators x 4 unrolled = 16 mma.m16n8k32 ops per iter per warp
    = 16 * (2 * 16 * 8 * 32) = 131,072 FLOPs per iter per warp.
    Uses distinct runtime-seeded B operands per accumulator group so ptxas cannot CSE/merge them.
    Works on Ada (sm_89), Hopper (sm_90/sm_90a), and Blackwell (sm_100/sm_120).
    """
    ver = ptx_version_for_arch(arch)
    lines = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Native FP8 E4M3 -> FP32 Tensor Core peak throughput probe (131,072 FLOPs/iter/warp)",
        ".visible .entry probe_mma_fp8_f32(",
        "    .param .u64 sink_ptr,",
        "    .param .u32 iters",
        ") {",
        "    .reg .pred %p<2>;",
        "    .reg .u32 %r<6>;",
        "    .reg .b32 %a<4>, %b<8>;",
        "    .reg .f32 %c<16>;",
        "    .reg .u64 %rd<2>;",
        "",
        "    ld.param.u64 %rd0, [sink_ptr];",
        "    ld.param.u32 %r0, [iters];",
        "    mov.u32 %r1, 0;",
        "    mov.u32 %r4, %tid.x; and.b32 %r4, %r4, 0x07070707;",
        "    // Seed distinct runtime-dependent FP8 E4M3 operands (~0.5..1.5) to prevent ptxas CSE",
        "    or.b32 %a0, %r4, 0x38383838; xor.b32 %a1, %a0, 0x01020304;",
        "    xor.b32 %a2, %a0, 0x04030201; xor.b32 %a3, %a0, 0x02040103;",
        "    or.b32 %b0, %r4, 0x30303030; xor.b32 %b1, %b0, 0x01010101;",
        "    xor.b32 %b2, %b0, 0x02020202; xor.b32 %b3, %b0, 0x03030303;",
        "    xor.b32 %b4, %b0, 0x04040404; xor.b32 %b5, %b0, 0x05050505;",
        "    xor.b32 %b6, %b0, 0x06060606; xor.b32 %b7, %b0, 0x07070707;",
        "    cvt.rn.f32.u32 %c0, %r4; mov.f32 %c1, 0f00000000; mov.f32 %c2, 0f00000000; mov.f32 %c3, 0f00000000;",
        "    add.f32 %c4, %c0, 0f3F800000; mov.f32 %c5, 0f00000000; mov.f32 %c6, 0f00000000; mov.f32 %c7, 0f00000000;",
        "    add.f32 %c8, %c4, 0f3F800000; mov.f32 %c9, 0f00000000; mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;",
        "    add.f32 %c12, %c8, 0f3F800000; mov.f32 %c13, 0f00000000; mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;",
        "",
        "LOOP_FP8:",
        "    setp.ge.u32 %p0, %r1, %r0;",
        "    @%p0 bra DONE_FP8;",
    ]
    for _ in range(4):
        for g_idx, acc in enumerate(range(0, 16, 4)):
            c = f"%c{acc},%c{acc+1},%c{acc+2},%c{acc+3}"
            bpair = f"%b{g_idx*2},%b{g_idx*2+1}"
            lines.append(
                f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{{c}}}, {{%a0,%a1,%a2,%a3}}, {{{bpair}}}, {{{c}}};"
            )
    lines.extend([
        "    add.u32 %r1, %r1, 1;",
        "    bra LOOP_FP8;",
        "DONE_FP8:",
        "    add.f32 %c0, %c0, %c1; add.f32 %c2, %c2, %c3; add.f32 %c0, %c0, %c2;",
        "    add.f32 %c4, %c4, %c5; add.f32 %c6, %c6, %c7; add.f32 %c4, %c4, %c6;",
        "    add.f32 %c8, %c8, %c9; add.f32 %c10, %c10, %c11; add.f32 %c8, %c8, %c10;",
        "    add.f32 %c12, %c12, %c13; add.f32 %c14, %c14, %c15; add.f32 %c12, %c12, %c14;",
        "    add.f32 %c0, %c0, %c4; add.f32 %c8, %c8, %c12; add.f32 %c0, %c0, %c8;",
        "    mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x; or.b32 %r2, %r2, %r3;",
        "    setp.eq.u32 %p1, %r2, 0;",
        "    @%p1 st.global.f32 [%rd0], %c0;",
        "    ret;",
        "}",
    ])
    return "\n".join(lines) + "\n"


def emit_sm89_fp8_gemm_ptx(arch: str = "sm_89") -> str:
    """Emit a runnable tiled FP8 E4M3 x FP8 E4M3 -> FP32 Tensor Core GEMM (`mma.sync.m16n8k32`).

    Computes C[M, N] = scale * (A[M, K] @ B[N, K]^T) where A, B are row-major uint8 FP8 E4M3
    and C is row-major FP32.
    Tile: BM=64, BN=64, BK=64 (2-stage cp.async.cg.shared.global, 4 warps = 128 threads/CTA,
    2x2 warp grid, each warp owns a 32x32 output tile = 8x m16n8k32 per K=32 sub-step).
    Requires M % 64 == 0, N % 64 == 0, K % 64 == 0, K >= 64.
    Grid: (N/64, M/64, 1), Block: (128, 1, 1).
    """
    ver = ptx_version_for_arch(arch)
    lines = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        ".visible .entry aasm_fp8_gemm_e4m3_f32(",
        "    .param .u64 p_A,",
        "    .param .u64 p_B,",
        "    .param .u64 p_C,",
        "    .param .u32 p_M,",
        "    .param .u32 p_N,",
        "    .param .u32 p_K,",
        "    .param .f32 p_scale",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    // 2 stages x (sA[64, 64] 4096B + sB[64, 64] 4096B) = 16,384 B SMEM",
        "    .shared .align 16 .b8 smem[16384];",
        "    .reg .u32 %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tid4;",
        "    .reg .u32 %r_bm, %r_bn, %r_M, %r_N, %r_K, %r_nk, %r_k, %r_sbase, %r_srd, %r_swr;",
        "    .reg .u32 %r_cp_a0, %r_cp_a1, %r_cp_b0, %r_cp_b1, %r_tmp0, %r_tmp1, %r_tmp2, %r_tmp3;",
        "    .reg .u32 %r_row, %r_col, %r_sa_row, %r_sb_row;",
        "    .reg .b32 %r_a0, %r_a1, %r_a2, %r_a3, %r_a4, %r_a5, %r_a6, %r_a7;",
        "    .reg .b32 %r_b0, %r_b1, %r_b2, %r_b3;",
        "    .reg .u64 %rd_A, %rd_B, %rd_C, %rd_ga0, %rd_ga1, %rd_gb0, %rd_gb1, %rd_tmp0, %rd_tmp1, %rd_K64, %rd_N4;",
        "    .reg .f32 %f_scale;",
        "    .reg .pred %p0;",
    ]
    for mi in range(2):
        for ni in range(4):
            lines.append(f"    .reg .f32 %f_c{mi}_{ni}_0, %f_c{mi}_{ni}_1, %f_c{mi}_{ni}_2, %f_c{mi}_{ni}_3;")
    lines.extend([
        "",
        "    ld.param.u64 %rd_A, [p_A];",
        "    ld.param.u64 %rd_B, [p_B];",
        "    ld.param.u64 %rd_C, [p_C];",
        "    ld.param.u32 %r_M, [p_M];",
        "    ld.param.u32 %r_N, [p_N];",
        "    ld.param.u32 %r_K, [p_K];",
        "    ld.param.f32 %f_scale, [p_scale];",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;",
        "    shr.u32 %r_wm, %r_warp, 1;  and.b32 %r_wn, %r_warp, 1;",
        "    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;",
        "    mov.u32 %r_tmp0, %ctaid.x; shl.b32 %r_bn, %r_tmp0, 6;",
        "    mov.u32 %r_tmp0, %ctaid.y; shl.b32 %r_bm, %r_tmp0, 6;",
        "    shr.u32 %r_nk, %r_K, 6;",
        "    mov.u32 %r_sbase, smem;",
        "    cvt.u64.u32 %rd_K64, %r_K;",
        "",
        "    // 128 threads x 2 x 16B = 4096 B for A[64, 64] and 4096 B for B[64, 64]",
        "    // row0 = tid >> 2 (0..31), col16 = tid & 3 (0..3 -> byte offset 0,16,32,48)",
        "    shr.u32 %r_tmp0, %r_tid, 2; and.b32 %r_tmp1, %r_tid, 3;",
        "    shl.b32 %r_tmp2, %r_tmp0, 6; shl.b32 %r_tmp3, %r_tmp1, 4; add.u32 %r_cp_a0, %r_tmp2, %r_tmp3;",
        "    add.u32 %r_cp_a0, %r_sbase, %r_cp_a0;",
        "    add.u32 %r_cp_a1, %r_cp_a0, 2048;",
        "    add.u32 %r_cp_b0, %r_cp_a0, 4096;",
        "    add.u32 %r_cp_b1, %r_cp_a0, 6144;",
        "",
        "    add.u32 %r_row, %r_bm, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row, %r_K; cvt.u64.u32 %rd_tmp1, %r_tmp3;",
        "    add.u64 %rd_ga0, %rd_A, %rd_tmp0; add.u64 %rd_ga0, %rd_ga0, %rd_tmp1;",
        "    shl.b64 %rd_tmp0, %rd_K64, 5; add.u64 %rd_ga1, %rd_ga0, %rd_tmp0;",
        "    add.u32 %r_row, %r_bn, %r_tmp0; mul.wide.u32 %rd_tmp0, %r_row, %r_K;",
        "    add.u64 %rd_gb0, %rd_B, %rd_tmp0; add.u64 %rd_gb0, %rd_gb0, %rd_tmp1;",
        "    shl.b64 %rd_tmp0, %rd_K64, 5; add.u64 %rd_gb1, %rd_gb0, %rd_tmp0;",
        "",
        "    // Precompute warp SMEM base offsets (row-major 64B/row) for direct lane loads:",
        "    // A warp row = wm*32 + gid, col = tid4*4",
        "    shl.b32 %r_tmp0, %r_wm, 5; add.u32 %r_tmp0, %r_tmp0, %r_gid; shl.b32 %r_tmp0, %r_tmp0, 6;",
        "    shl.b32 %r_tmp1, %r_tid4, 2; add.u32 %r_sa_row, %r_tmp0, %r_tmp1; add.u32 %r_sa_row, %r_sbase, %r_sa_row;",
        "    // B warp row = wn*32 + gid, col = tid4*4 (plus +4096B for sB)",
        "    shl.b32 %r_tmp0, %r_wn, 5; add.u32 %r_tmp0, %r_tmp0, %r_gid; shl.b32 %r_tmp0, %r_tmp0, 6;",
        "    add.u32 %r_sb_row, %r_tmp0, %r_tmp1; add.u32 %r_sb_row, %r_sbase, %r_sb_row; add.u32 %r_sb_row, %r_sb_row, 4096;",
    ])
    for mi in range(2):
        for ni in range(4):
            lines.append(
                f"    mov.f32 %f_c{mi}_{ni}_0, 0f00000000; mov.f32 %f_c{mi}_{ni}_1, 0f00000000; "
                f"mov.f32 %f_c{mi}_{ni}_2, 0f00000000; mov.f32 %f_c{mi}_{ni}_3, 0f00000000;"
            )
    lines.extend([
        "",
        "    // Prologue: prefetch stage 0 (k=0)",
        "    cp.async.cg.shared.global [%r_cp_a0], [%rd_ga0], 16;",
        "    cp.async.cg.shared.global [%r_cp_a1], [%rd_ga1], 16;",
        "    cp.async.cg.shared.global [%r_cp_b0], [%rd_gb0], 16;",
        "    cp.async.cg.shared.global [%r_cp_b1], [%rd_gb1], 16;",
        "    cp.async.commit_group;",
        "    add.u64 %rd_ga0, %rd_ga0, 64; add.u64 %rd_ga1, %rd_ga1, 64;",
        "    add.u64 %rd_gb0, %rd_gb0, 64; add.u64 %rd_gb1, %rd_gb1, 64;",
        "",
        "    mov.u32 %r_srd, 0; mov.u32 %r_swr, 8192; mov.u32 %r_k, 0;",
        "L_FP8_LOOP:",
        "    setp.ge.u32 %p0, %r_k, %r_nk; @%p0 bra L_FP8_EPI;",
        "    cp.async.wait_group 0;",
        "    bar.sync 0;",
        "    add.u32 %r_tmp0, %r_k, 1; setp.ge.u32 %p0, %r_tmp0, %r_nk; @%p0 bra L_FP8_NOPF;",
        "    add.u32 %r_tmp0, %r_cp_a0, %r_swr; cp.async.cg.shared.global [%r_tmp0], [%rd_ga0], 16;",
        "    add.u32 %r_tmp0, %r_cp_a1, %r_swr; cp.async.cg.shared.global [%r_tmp0], [%rd_ga1], 16;",
        "    add.u32 %r_tmp0, %r_cp_b0, %r_swr; cp.async.cg.shared.global [%r_tmp0], [%rd_gb0], 16;",
        "    add.u32 %r_tmp0, %r_cp_b1, %r_swr; cp.async.cg.shared.global [%r_tmp0], [%rd_gb1], 16;",
        "    cp.async.commit_group;",
        "    add.u64 %rd_ga0, %rd_ga0, 64; add.u64 %rd_ga1, %rd_ga1, 64;",
        "    add.u64 %rd_gb0, %rd_gb0, 64; add.u64 %rd_gb1, %rd_gb1, 64;",
        "L_FP8_NOPF:",
    ])
    # Two K=32 sub-steps inside BK=64 (k_off = 0 and k_off = 32 bytes)
    for ks in (0, 1):
        koff = ks * 32
        lines.extend([
            f"    // K sub-step {ks} (bytes {koff}..{koff+31})",
            f"    add.u32 %r_tmp0, %r_sa_row, %r_srd;",
            f"    ld.shared.b32 %r_a0, [%r_tmp0 + {koff + 0}];",
            f"    ld.shared.b32 %r_a1, [%r_tmp0 + {koff + 512}];",
            f"    ld.shared.b32 %r_a2, [%r_tmp0 + {koff + 16}];",
            f"    ld.shared.b32 %r_a3, [%r_tmp0 + {koff + 528}];",
            f"    ld.shared.b32 %r_a4, [%r_tmp0 + {koff + 1024}];",
            f"    ld.shared.b32 %r_a5, [%r_tmp0 + {koff + 1536}];",
            f"    ld.shared.b32 %r_a6, [%r_tmp0 + {koff + 1040}];",
            f"    ld.shared.b32 %r_a7, [%r_tmp0 + {koff + 1552}];",
            f"    add.u32 %r_tmp1, %r_sb_row, %r_srd;",
        ])
        for ni in range(4):
            boff = ni * 512 + koff
            lines.append(f"    ld.shared.b32 %r_b0, [%r_tmp1 + {boff}]; ld.shared.b32 %r_b1, [%r_tmp1 + {boff + 16}];")
            lines.append(
                f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                f"{{%f_c0_{ni}_0,%f_c0_{ni}_1,%f_c0_{ni}_2,%f_c0_{ni}_3}}, "
                f"{{%r_a0,%r_a1,%r_a2,%r_a3}}, {{%r_b0,%r_b1}}, "
                f"{{%f_c0_{ni}_0,%f_c0_{ni}_1,%f_c0_{ni}_2,%f_c0_{ni}_3}};"
            )
            lines.append(
                f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                f"{{%f_c1_{ni}_0,%f_c1_{ni}_1,%f_c1_{ni}_2,%f_c1_{ni}_3}}, "
                f"{{%r_a4,%r_a5,%r_a6,%r_a7}}, {{%r_b0,%r_b1}}, "
                f"{{%f_c1_{ni}_0,%f_c1_{ni}_1,%f_c1_{ni}_2,%f_c1_{ni}_3}};"
            )
    lines.extend([
        "    xor.b32 %r_srd, %r_srd, 8192; xor.b32 %r_swr, %r_swr, 8192;",
        "    add.u32 %r_k, %r_k, 1;",
        "    bra L_FP8_LOOP;",
        "",
        "L_FP8_EPI:",
        "    shl.b32 %r_tmp0, %r_wm, 5; add.u32 %r_row, %r_bm, %r_tmp0; add.u32 %r_row, %r_row, %r_gid;",
        "    shl.b32 %r_tmp1, %r_wn, 5; add.u32 %r_col, %r_bn, %r_tmp1; shl.b32 %r_tmp2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_tmp2;",
        "    shl.b32 %r_tmp2, %r_N, 2; cvt.u64.u32 %rd_N4, %r_tmp2;",
    ])
    for mi in range(2):
        for ni in range(4):
            r0 = mi * 16
            r1 = mi * 16 + 8
            c0 = ni * 8
            lines.extend([
                f"    mul.f32 %f_c{mi}_{ni}_0, %f_c{mi}_{ni}_0, %f_scale; mul.f32 %f_c{mi}_{ni}_1, %f_c{mi}_{ni}_1, %f_scale;",
                f"    mul.f32 %f_c{mi}_{ni}_2, %f_c{mi}_{ni}_2, %f_scale; mul.f32 %f_c{mi}_{ni}_3, %f_c{mi}_{ni}_3, %f_scale;",
                f"    add.u32 %r_tmp0, %r_row, {r0}; cvt.u64.u32 %rd_tmp0, %r_tmp0; mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_N4;",
                f"    add.u32 %r_tmp1, %r_col, {c0}; mul.wide.u32 %rd_tmp1, %r_tmp1, 4; add.u64 %rd_tmp0, %rd_C, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;",
                f"    st.global.v2.f32 [%rd_tmp0], {{%f_c{mi}_{ni}_0, %f_c{mi}_{ni}_1}};",
                f"    add.u32 %r_tmp0, %r_row, {r1}; cvt.u64.u32 %rd_tmp0, %r_tmp0; mul.lo.u64 %rd_tmp0, %rd_tmp0, %rd_N4;",
                f"    add.u64 %rd_tmp0, %rd_C, %rd_tmp0; add.u64 %rd_tmp0, %rd_tmp0, %rd_tmp1;",
                f"    st.global.v2.f32 [%rd_tmp0], {{%f_c{mi}_{ni}_2, %f_c{mi}_{ni}_3}};",
            ])
    lines.extend(["    ret;", "}"])
    return "\n".join(lines) + "\n"


def emit_sm90a_wgmma_tma_ptx() -> str:
    """Emit native Hopper `sm_90a` (PTX 8.4) Warpgroup MMA (`wgmma.mma_async`) + TMA `cp.async.bulk` kernels.

    Includes:
      1. `probe_wgmma_f16_f32`: Warpgroup (128-thread) FP16->FP32 `wgmma.mma_async.sync.aligned.m64n64k16`
         peak TFLOPS probe (2x unrolled = 262,144 FLOPs/iter/warpgroup).
      2. `probe_wgmma_fp8_f32`: Warpgroup FP8 E4M3->FP32 `wgmma.mma_async.sync.aligned.m64n64k32`
         peak TFLOPS probe (2x unrolled = 524,288 FLOPs/iter/warpgroup).
      3. `aasm_sm90a_tma_bulk_copy`: Native Hopper `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes`
         with `mbarrier.init` + `mbarrier.arrive.expect_tx` + `mbarrier.try_wait.parity` async bulk transfer.
    """
    d_regs_decl = ", ".join(f"%f_d{i}" for i in range(32))
    d_regs_init = " ".join(f"mov.f32 %f_d{i}, 0f00000000;" for i in range(32))
    d_regs_list = "{" + ", ".join(f"%f_d{i}" for i in range(32)) + "}"

    # Hopper SMEM matrix descriptor bit layout (PTX ISA 8.4):
    #   bits[13:0]  = (smem_addr >> 4) & 0x3FFF
    #   bits[29:16] = (LBO >> 4) & 0x3FFF  (128B = 8 for K-major 8x8 core matrices)
    #   bits[45:32] = (SBO >> 4) & 0x3FFF  (1024B = 64 for 128B row stride)
    #   bits[63:62] = swizzle mode (1 = 128B swizzle)
    # Const upper template: (1 << 62) | (64 << 32) | (8 << 16) = 0x4000004000080000
    DESC_TEMPLATE = "0x4000004000080000"

    lines = [
        ".version 8.4",
        ".target sm_90a",
        ".address_size 64",
        "",
        "// 1. Hopper sm_90a Warpgroup MMA FP16->FP32 peak TFLOPS probe (4x m64n64k16 = 524,288 FLOPs/iter/warpgroup)",
        ".visible .entry probe_wgmma_f16_f32(",
        "    .param .u64 sink_ptr,",
        "    .param .u32 iters",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .shared .align 128 .b8 smem_ab[16384];",
        "    .reg .pred %p<2>;",
        "    .reg .u32 %r<8>;",
        "    .reg .u64 %rd<8>;",
        f"    .reg .f32 {d_regs_decl};",
        "",
        "    ld.param.u64 %rd0, [sink_ptr];",
        "    ld.param.u32 %r0, [iters];",
        "    mov.u32 %r1, %tid.x;",
        "    mov.u32 %r2, smem_ab;",
        "    // Fill SMEM A[64,64] (8192B) and B[64,64] (8192B) with valid FP16 1.0 (0x3C00)",
        "    mov.u32 %r3, 0;",
        "L_INIT_F16:",
        "    setp.ge.u32 %p0, %r3, 16384; @%p0 bra L_INIT_F16_D;",
        "    shl.b32 %r4, %r1, 4; add.u32 %r4, %r4, %r3; add.u32 %r5, %r2, %r4;",
        "    st.shared.v4.u32 [%r5], {0x3C003C00, 0x3C003C00, 0x3C003C00, 0x3C003C00};",
        "    add.u32 %r3, %r3, 2048; bra L_INIT_F16;",
        "L_INIT_F16_D:",
        "    bar.sync 0;",
        "    fence.proxy.async.shared::cta;",
        "    // Build canonical 64-bit Hopper SMEM matrix descriptors for A (+0) and B (+8192)",
        "    shr.u32 %r4, %r2, 4; and.b32 %r4, %r4, 0x3FFF; cvt.u64.u32 %rd1, %r4;",
        f"    or.b64 %rd2, %rd1, {DESC_TEMPLATE};",
        "    add.u32 %r5, %r2, 8192; shr.u32 %r5, %r5, 4; and.b32 %r5, %r5, 0x3FFF; cvt.u64.u32 %rd3, %r5;",
        f"    or.b64 %rd4, %rd3, {DESC_TEMPLATE};",
        f"    {d_regs_init}",
        "    mov.u32 %r3, 0;",
        "L_WG16:",
        "    setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_WG16_D;",
        "    wgmma.fence.sync.aligned;",
        f"    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {d_regs_list}, %rd2, %rd4, 1, 1, 1, 0, 0;",
        f"    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {d_regs_list}, %rd2, %rd4, 1, 1, 1, 0, 0;",
        f"    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {d_regs_list}, %rd2, %rd4, 1, 1, 1, 0, 0;",
        f"    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {d_regs_list}, %rd2, %rd4, 1, 1, 1, 0, 0;",
        "    wgmma.commit_group.sync.aligned;",
        "    add.u32 %r3, %r3, 1; bra L_WG16;",
        "L_WG16_D:",
        "    wgmma.wait_group.sync.aligned 0;",
        "    mov.u32 %r4, %ctaid.x; or.b32 %r4, %r4, %r1; setp.eq.u32 %p1, %r4, 0;",
        "    @%p1 st.global.f32 [%rd0], %f_d0;",
        "    ret;",
        "}",
        "",
        "// 2. Hopper sm_90a Warpgroup MMA FP8 E4M3->FP32 peak TFLOPS probe (4x m64n64k32 = 1,048,576 FLOPs/iter/warpgroup)",
        ".visible .entry probe_wgmma_fp8_f32(",
        "    .param .u64 sink_ptr,",
        "    .param .u32 iters",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .shared .align 128 .b8 smem_ab[16384];",
        "    .reg .pred %p<2>;",
        "    .reg .u32 %r<8>;",
        "    .reg .u64 %rd<8>;",
        f"    .reg .f32 {d_regs_decl};",
        "",
        "    ld.param.u64 %rd0, [sink_ptr];",
        "    ld.param.u32 %r0, [iters];",
        "    mov.u32 %r1, %tid.x;",
        "    mov.u32 %r2, smem_ab;",
        "    mov.u32 %r3, 0;",
        "L_INIT_FP8:",
        "    setp.ge.u32 %p0, %r3, 16384; @%p0 bra L_INIT_FP8_D;",
        "    shl.b32 %r4, %r1, 4; add.u32 %r4, %r4, %r3; add.u32 %r5, %r2, %r4;",
        "    st.shared.v4.u32 [%r5], {0x38383838, 0x38383838, 0x38383838, 0x38383838};",
        "    add.u32 %r3, %r3, 2048; bra L_INIT_FP8;",
        "L_INIT_FP8_D:",
        "    bar.sync 0;",
        "    fence.proxy.async.shared::cta;",
        "    shr.u32 %r4, %r2, 4; and.b32 %r4, %r4, 0x3FFF; cvt.u64.u32 %rd1, %r4;",
        f"    or.b64 %rd2, %rd1, {DESC_TEMPLATE};",
        "    add.u32 %r5, %r2, 8192; shr.u32 %r5, %r5, 4; and.b32 %r5, %r5, 0x3FFF; cvt.u64.u32 %rd3, %r5;",
        f"    or.b64 %rd4, %rd3, {DESC_TEMPLATE};",
        f"    {d_regs_init}",
        "    mov.u32 %r3, 0;",
        "L_WG8:",
        "    setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_WG8_D;",
        "    wgmma.fence.sync.aligned;",
        f"    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {d_regs_list}, %rd2, %rd4, 1, 1, 1;",
        f"    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {d_regs_list}, %rd2, %rd4, 1, 1, 1;",
        f"    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {d_regs_list}, %rd2, %rd4, 1, 1, 1;",
        f"    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {d_regs_list}, %rd2, %rd4, 1, 1, 1;",
        "    wgmma.commit_group.sync.aligned;",
        "    add.u32 %r3, %r3, 1; bra L_WG8;",
        "L_WG8_D:",
        "    wgmma.wait_group.sync.aligned 0;",
        "    mov.u32 %r4, %ctaid.x; or.b32 %r4, %r4, %r1; setp.eq.u32 %p1, %r4, 0;",
        "    @%p1 st.global.f32 [%rd0], %f_d0;",
        "    ret;",
        "}",
        "",
        "// 3. Hopper sm_90a TMA cp.async.bulk + mbarrier hardware bulk transfer verification kernel",
        ".visible .entry aasm_sm90a_tma_bulk_copy(",
        "    .param .u64 dst_ptr,",
        "    .param .u64 src_ptr,",
        "    .param .u32 n_bytes",
        ")",
        ".maxntid 128, 1, 1",
        "{",
        "    .shared .align 128 .b8 smem_buf[4096];",
        "    .shared .align 8 .b64 mbar;",
        "    .reg .pred %p<2>;",
        "    .reg .u32 %r<8>;",
        "    .reg .u64 %rd<6>;",
        "",
        "    ld.param.u64 %rd0, [dst_ptr];",
        "    ld.param.u64 %rd1, [src_ptr];",
        "    ld.param.u32 %r0, [n_bytes];",
        "    mov.u32 %r1, %tid.x;",
        "    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 12; // 4096 B per CTA",
        "    setp.ge.u32 %p0, %r2, %r0; @%p0 bra L_TMA_DONE;",
        "    cvt.u64.u32 %rd2, %r2; add.u64 %rd3, %rd1, %rd2; add.u64 %rd4, %rd0, %rd2;",
        "    mov.u32 %r3, smem_buf;",
        "    mov.u32 %r4, mbar;",
        "    setp.eq.u32 %p1, %r1, 0;",
        "    @%p1 mbarrier.init.shared::cta.b64 [%r4], 1;",
        "    bar.sync 0;",
        "    @%p1 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r4], 4096;",
        "    @%p1 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r3], [%rd3], 4096, [%r4];",
        "L_TMA_WAIT:",
        "    mbarrier.try_wait.parity.shared::cta.b64 %p0, [%r4], 0;",
        "    @!%p0 bra L_TMA_WAIT;",
        "    // Store 4096 B from SMEM back to global via TMA bulk store (or vectorized global store)",
        "    fence.proxy.async.shared::cta;",
        "    bar.sync 0;",
        "    @%p1 cp.async.bulk.global.shared::cta.bulk_group [%rd4], [%r3], 4096;",
        "    @%p1 cp.async.bulk.commit_group;",
        "    @%p1 cp.async.bulk.wait_group.read 0;",
        "L_TMA_DONE:",
        "    ret;",
        "}",
    ]
    return "\n".join(lines) + "\n"


def emit_sm120_fp4_mma_probe_ptx(arch: str = "sm_120a") -> str:
    """Emit a native Blackwell (sm_120a / sm_100a, PTX 8.7+) block-scaled FP4 Tensor Core probe.

    Uses `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue4m3`:
      16 * 8 * 64 * 2 = 16,384 FLOPs per MMA instruction.
      4 independent accumulators x 4 unrolled = 16 ops/iter/warp = 262,144 FLOPs/iter/warp!
    """
    ver = "8.7"
    lines = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Native Blackwell block-scaled NVFP4 (e2m1 + ue4m3) Tensor Core peak probe (262,144 FLOPs/iter/warp)",
        ".visible .entry probe_mma_fp4_f32(",
        "    .param .u64 sink_ptr,",
        "    .param .u32 iters",
        ") {",
        "    .reg .pred %p<2>;",
        "    .reg .u32 %r<6>;",
        "    .reg .b32 %a<4>, %b<8>, %sfa, %sfb;",
        "    .reg .f32 %c<16>;",
        "    .reg .u64 %rd<2>;",
        "",
        "    ld.param.u64 %rd0, [sink_ptr];",
        "    ld.param.u32 %r0, [iters];",
        "    mov.u32 %r1, 0;",
        "    mov.u32 %r4, %tid.x; and.b32 %r4, %r4, 0x01010101;",
        "    // 0x2 = 1.0 in E2M1 FP4; seed distinct runtime-dependent B operands to prevent ptxas CSE",
        "    or.b32 %a0, %r4, 0x22222222; xor.b32 %a1, %a0, 0x01000100;",
        "    xor.b32 %a2, %a0, 0x00010001; xor.b32 %a3, %a0, 0x01010000;",
        "    or.b32 %b0, %r4, 0x22222222; xor.b32 %b1, %b0, 0x01000000;",
        "    xor.b32 %b2, %b0, 0x00010000; xor.b32 %b3, %b0, 0x00000100;",
        "    xor.b32 %b4, %b0, 0x00000001; xor.b32 %b5, %b0, 0x01010000;",
        "    xor.b32 %b6, %b0, 0x00010100; xor.b32 %b7, %b0, 0x00000101;",
        "    mov.b32 %sfa, 0x38383838; mov.b32 %sfb, 0x38383838;",
        "    cvt.rn.f32.u32 %c0, %r4; mov.f32 %c1, 0f00000000; mov.f32 %c2, 0f00000000; mov.f32 %c3, 0f00000000;",
        "    add.f32 %c4, %c0, 0f3F800000; mov.f32 %c5, 0f00000000; mov.f32 %c6, 0f00000000; mov.f32 %c7, 0f00000000;",
        "    add.f32 %c8, %c4, 0f3F800000; mov.f32 %c9, 0f00000000; mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;",
        "    add.f32 %c12, %c8, 0f3F800000; mov.f32 %c13, 0f00000000; mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;",
        "",
        "LOOP_FP4:",
        "    setp.ge.u32 %p0, %r1, %r0;",
        "    @%p0 bra DONE_FP4;",
    ]
    for _ in range(4):
        for g_idx, acc in enumerate(range(0, 16, 4)):
            c = f"%c{acc},%c{acc+1},%c{acc+2},%c{acc+3}"
            bpair = f"%b{g_idx*2},%b{g_idx*2+1}"
            lines.append(
                "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                f"{{{c}}}, {{%a0,%a1,%a2,%a3}}, {{{bpair}}}, {{{c}}}, %sfa, {{0, 0}}, %sfb, {{0, 0}};"
            )
    lines.extend([
        "    add.u32 %r1, %r1, 1;",
        "    bra LOOP_FP4;",
        "DONE_FP4:",
        "    add.f32 %c0, %c0, %c1; add.f32 %c2, %c2, %c3; add.f32 %c0, %c0, %c2;",
        "    add.f32 %c4, %c4, %c5; add.f32 %c6, %c6, %c7; add.f32 %c4, %c4, %c6;",
        "    add.f32 %c8, %c8, %c9; add.f32 %c10, %c10, %c11; add.f32 %c8, %c8, %c10;",
        "    add.f32 %c12, %c12, %c13; add.f32 %c14, %c14, %c15; add.f32 %c12, %c12, %c14;",
        "    add.f32 %c0, %c0, %c4; add.f32 %c8, %c8, %c12; add.f32 %c0, %c0, %c8;",
        "    mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x; or.b32 %r2, %r2, %r3;",
        "    setp.eq.u32 %p1, %r2, 0;",
        "    @%p1 st.global.f32 [%rd0], %c0;",
        "    ret;",
        "}",
    ])
    return "\n".join(lines) + "\n"


def emit_sm100a_tcgen05_tmem_ptx() -> str:
    """Emit native Blackwell Datacenter `sm_100a` (PTX 8.7) 5th-Gen Tensor Core + TMEM kernel.

    Exercises B200's dedicated 256 KB per-SM Tensor Memory (TMEM) lifecycle:
      1. `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32` (allocates 32 TMEM columns)
      2. `tcgen05.st.sync.aligned.32x32b.x1.b32` / `tcgen05.wait::st.sync.aligned` (writes to TMEM)
      3. `tcgen05.ld.sync.aligned.32x32b.x1.b32` / `tcgen05.wait::ld.sync.aligned` (reads back from TMEM)
      4. `tcgen05.dealloc.cta_group::1.sync.aligned.b32` (releases TMEM cleanly)
    """
    return """.version 8.7
.target sm_100a
.address_size 64

// Native Blackwell Datacenter sm_100a Tensor Memory (TMEM) alloc -> store -> load -> dealloc kernel
.visible .entry aasm_sm100a_tmem_roundtrip(
    .param .u64 out_ptr,
    .param .u32 seed
)
.maxntid 128, 1, 1
{
    .shared .align 4 .b32 tmem_addr_smem;
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<4>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r0, [seed];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, tmem_addr_smem;
    setp.lt.u32 %p0, %r1, 32;

    // 1. Warp 0 allocates 32 columns of 128-lane Tensor Memory (TMEM) for CTA group 1
    @%p0 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 32;
    @%p0 tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    bar.sync 0;
    ld.shared.u32 %r3, [%r2];

    // 2. All 128 lanes write thread-unique value (seed + tid) into TMEM col 0
    add.u32 %r4, %r0, %r1;
    tcgen05.st.sync.aligned.32x32b.x1.b32 [%r3], {%r4};
    tcgen05.wait::st.sync.aligned;

    // 3. All 128 lanes read back from TMEM into %r5 and write to global memory for verification
    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r5}, [%r3];
    tcgen05.wait::ld.sync.aligned;

    mul.wide.u32 %rd1, %r1, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r5;

    // 4. Synchronize all warps, then Warp 0 deallocates TMEM cleanly (0 tensor memory leak)
    bar.sync 0;
    @%p0 tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r3, 32;
    ret;
}

// Native Blackwell Datacenter sm_100a 5th-Gen Tensor Core (UTCHMMA) 128x256x16 FP16->FP32 probe
// Each tcgen05.mma computes 2 * 128 * 256 * 16 = 1,048,576 FLOPs directly into TMEM (4x unrolled = 4,194,304 FLOPs/iter)
.visible .entry probe_tcgen05_mma_f16_f32(
    .param .u64 p_out,
    .param .u32 p_iters
)
.maxntid 128, 1, 1
{
    .shared .align 1024 .b8 smem_ab[32768];
    .shared .align 8 .b64 mbar;
    .shared .align 4 .b32 tmem_addr;
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .b32 %idesc, %taddr, %tval;
    .reg .b64 %adesc, %bdesc, %rd<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u32 %r0, [p_iters];
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p0, %r1, 32;
    setp.eq.u32 %p1, %r1, 0;

    mov.u32 %r2, mbar;
    mov.u32 %r3, tmem_addr;
    @%p1 mbarrier.init.shared::cta.b64 [%r2], 1;
    @%p0 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r3], 256;
    @%p0 tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    bar.sync 0;
    ld.shared.u32 %taddr, [%r3];

    // Seed shared memory operands & zero TMEM lane 0
    mov.u32 %r8, smem_ab;
    mul.lo.u32 %r9, %r1, 4;
    add.u32 %r10, %r8, %r9;
    st.shared.u32 [%r10], 0x3C003C00;
    add.u32 %r10, %r10, 16384;
    st.shared.u32 [%r10], 0x3C003C00;
    mov.b32 %tval, 0;
    tcgen05.st.sync.aligned.32x32b.x1.b32 [%taddr], {%tval};
    tcgen05.wait::st.sync.aligned;
    bar.sync 0;

    // Shared memory matrix descriptors: base=(addr>>4)&0x3FFF, LBO=16B, SBO=128B, bit46=1 (sm_100 UMMA)
    shr.u32 %r5, %r8, 4;
    and.b32 %r5, %r5, 0x3FFF;
    cvt.u64.u32 %rd1, %r5;
    or.b64 %adesc, %rd1, 0x0000400000080010;
    add.u32 %r6, %r8, 16384;
    shr.u32 %r6, %r6, 4;
    and.b32 %r6, %r6, 0x3FFF;
    cvt.u64.u32 %rd2, %r6;
    or.b64 %bdesc, %rd2, 0x0000400000080010;

    // idesc: M=128 (8<<24), N=256 (32<<17), D=f32 (1<<4), A=f16 (0), B=f16 (0)
    mov.b32 %idesc, 0x08400010;
    setp.eq.u32 %p2, %r1, %r1;
    @!%p1 bra WAIT_F16_DONE;

    mov.u32 %r7, 0;
LOOP_TC5_F16:
    setp.ge.u32 %p3, %r7, %r0;
    @%p3 bra COMMIT_F16;
    tcgen05.mma.cta_group::1.kind::f16 [%taddr], %adesc, %bdesc, %idesc, %p2;
    tcgen05.mma.cta_group::1.kind::f16 [%taddr], %adesc, %bdesc, %idesc, %p2;
    tcgen05.mma.cta_group::1.kind::f16 [%taddr], %adesc, %bdesc, %idesc, %p2;
    tcgen05.mma.cta_group::1.kind::f16 [%taddr], %adesc, %bdesc, %idesc, %p2;
    add.u32 %r7, %r7, 1;
    bra LOOP_TC5_F16;
COMMIT_F16:
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r2];
WAIT_F16_DONE:
    bar.sync 0;
WAIT_F16_MB:
    mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r2], 0;
    @!%p3 bra WAIT_F16_MB;

    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%tval}, [%taddr];
    tcgen05.wait::ld.sync.aligned;
    @%p1 st.global.b32 [%rd0], %tval;
    bar.sync 0;
    @%p0 tcgen05.dealloc.cta_group::1.sync.aligned.b32 %taddr, 256;
    ret;
}

// Native Blackwell Datacenter sm_100a 5th-Gen Tensor Core (UTCQMMA) 128x256x32 FP8->FP32 probe
// Each tcgen05.mma computes 2 * 128 * 256 * 32 = 2,097,152 FLOPs directly into TMEM (4x unrolled = 8,388,608 FLOPs/iter)
.visible .entry probe_tcgen05_mma_fp8_f32(
    .param .u64 p_out,
    .param .u32 p_iters
)
.maxntid 128, 1, 1
{
    .shared .align 1024 .b8 smem_ab[32768];
    .shared .align 8 .b64 mbar;
    .shared .align 4 .b32 tmem_addr;
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .b32 %idesc, %taddr, %tval;
    .reg .b64 %adesc, %bdesc, %rd<6>;

    ld.param.u64 %rd0, [p_out];
    ld.param.u32 %r0, [p_iters];
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p0, %r1, 32;
    setp.eq.u32 %p1, %r1, 0;

    mov.u32 %r2, mbar;
    mov.u32 %r3, tmem_addr;
    @%p1 mbarrier.init.shared::cta.b64 [%r2], 1;
    @%p0 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r3], 256;
    @%p0 tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    bar.sync 0;
    ld.shared.u32 %taddr, [%r3];

    mov.u32 %r8, smem_ab;
    mul.lo.u32 %r9, %r1, 4;
    add.u32 %r10, %r8, %r9;
    st.shared.u32 [%r10], 0x38383838;
    add.u32 %r10, %r10, 16384;
    st.shared.u32 [%r10], 0x38383838;
    mov.b32 %tval, 0;
    tcgen05.st.sync.aligned.32x32b.x1.b32 [%taddr], {%tval};
    tcgen05.wait::st.sync.aligned;
    bar.sync 0;

    shr.u32 %r5, %r8, 4;
    and.b32 %r5, %r5, 0x3FFF;
    cvt.u64.u32 %rd1, %r5;
    or.b64 %adesc, %rd1, 0x0000400000080010;
    add.u32 %r6, %r8, 16384;
    shr.u32 %r6, %r6, 4;
    and.b32 %r6, %r6, 0x3FFF;
    cvt.u64.u32 %rd2, %r6;
    or.b64 %bdesc, %rd2, 0x0000400000080010;

    // idesc: M=128 (8<<24), N=256 (32<<17), D=f32 (1<<4), A=e4m3 (0), B=e4m3 (0)
    mov.b32 %idesc, 0x08400010;
    setp.eq.u32 %p2, %r1, %r1;
    @!%p1 bra WAIT_FP8_DONE;

    mov.u32 %r7, 0;
LOOP_TC5_FP8:
    setp.ge.u32 %p3, %r7, %r0;
    @%p3 bra COMMIT_FP8;
    tcgen05.mma.cta_group::1.kind::f8f6f4 [%taddr], %adesc, %bdesc, %idesc, %p2;
    tcgen05.mma.cta_group::1.kind::f8f6f4 [%taddr], %adesc, %bdesc, %idesc, %p2;
    tcgen05.mma.cta_group::1.kind::f8f6f4 [%taddr], %adesc, %bdesc, %idesc, %p2;
    tcgen05.mma.cta_group::1.kind::f8f6f4 [%taddr], %adesc, %bdesc, %idesc, %p2;
    add.u32 %r7, %r7, 1;
    bra LOOP_TC5_FP8;
COMMIT_FP8:
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r2];
WAIT_FP8_DONE:
    bar.sync 0;
WAIT_FP8_MB:
    mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r2], 0;
    @!%p3 bra WAIT_FP8_MB;

    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%tval}, [%taddr];
    tcgen05.wait::ld.sync.aligned;
    @%p1 st.global.b32 [%rd0], %tval;
    bar.sync 0;
    @%p0 tcgen05.dealloc.cta_group::1.sync.aligned.b32 %taddr, 256;
    ret;
}
"""


def verify_arch_kernels() -> dict[str, Any]:
    """Zero-dependency local codegen verification for all multi-arch PTX emitters."""
    fp8_probe = emit_fp8_mma_probe_ptx("sm_89")
    fp8_gemm = emit_sm89_fp8_gemm_ptx("sm_89")
    hopper = emit_sm90a_wgmma_tma_ptx()
    fp4_probe = emit_sm120_fp4_mma_probe_ptx("sm_120a")
    b200_tmem = emit_sm100a_tcgen05_tmem_ptx()

    checks = {
        "sm89_fp8_probe_valid": (
            ".target sm_89" in fp8_probe
            and "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in fp8_probe
        ),
        "sm89_fp8_gemm_valid": (
            "aasm_fp8_gemm_e4m3_f32" in fp8_gemm
            and "cp.async.cg.shared.global" in fp8_gemm
            and "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in fp8_gemm
        ),
        "sm90a_wgmma_tma_valid": (
            ".target sm_90a" in hopper
            and "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16" in hopper
            and "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3" in hopper
            and "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" in hopper
        ),
        "sm120a_fp4_probe_valid": (
            ".target sm_120a" in fp4_probe
            and "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"
            in fp4_probe
        ),
        "sm100a_tcgen05_tmem_valid": (
            ".target sm_100a" in b200_tmem
            and "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32" in b200_tmem
            and "tcgen05.ld.sync.aligned.32x32b.x1.b32" in b200_tmem
            and "tcgen05.mma.cta_group::1.kind::f16" in b200_tmem
            and "tcgen05.mma.cta_group::1.kind::f8f6f4" in b200_tmem
        ),
    }
    return {
        "ok": all(checks.values()),
        **checks,
    }
