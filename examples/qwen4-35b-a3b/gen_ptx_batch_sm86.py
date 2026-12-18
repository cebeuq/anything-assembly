"""
Bare-Metal SM86 Tensor Core (mma.sync.aligned.m16n8k16) Batched Verify + Prefill + Speculative PTX Suite.
Reads the EXACT SAME already-packed 8x128 lane-direct weight arena (ZERO repacking!).
Supports ANY M = 1..64+ tokens (verify, prefill, MTP, DFlash2)!

Kernels:
  1. gemm_w8_mma             : Universal W8_G128 m16n8k16 GEMM (Target HC/QSA/Shared/PLE, MTP, DFlash2!)
  2. gemm_w4_mma             : Universal W4_GPTQ m16n8k16 GEMM (GDN qkvz & out_proj)
  3. moe_group_experts       : 1-CTA GPU expert deduplication & <=16-row chunking for M*8 assignments
  4. moe_w13_dedup_mma       : Expert-deduplicated NVFP4 W13+SiLU m16n8k16 (loads each unique expert ONCE!)
  5. moe_w2_dedup_mma        : Expert-deduplicated NVFP4 W2 m16n8k16 -> red.global.add into block_out!
  6. lm_head_prep_batch      : Compute sum_x[M,16] + hnorm[M] + init bestkey[M], surv_cnt[M]
  7. lm_head_screen_mma      : 4-bit hi4 m16n8k16 screen across ALL M tokens (reads 254 MB ONCE per 16 toks!)
  8. lm_head_rescore_tau_b   : Grid=(1,M) exact tau for each token's bestkey
  9. lm_head_rescore_scan_b  : Grid=(82,M) parallel exact Cauchy-Schwarz survivor scan
 10. lm_head_rescore_exact_b : Grid=(1,M) exact 4+4 rescore -> target_toks[M]
 11. embed_nvfp4_batch       : Grid=(M,) NVFP4 embed -> x4[M, 4, 2048] f32
 12. ple_ngram_lookup_batch  : Grid=(16,M) UVA zero-copy PLE n-gram lookup
 13. ple_gate_conv_batch     : Grid=(4,) sequential dilated conv1d across M tokens (reads snapshot, writes end!)
 14. hc_combine_norm_batch   : Grid=(4,M) combine x4 += inj*bo + Gemma RMSNorm -> xn[M, 4, 2048] f16
 15. hc_down_act_batch       : Grid=(M,) SiLU(y/4) -> hc_down[M,256] f16 + 2*sigmoid(y/4) -> inj[M,4] f32
 16. hc_up_mix_batch         : Grid=(8,M) mean_s(sigmoid(up)*xn) -> mixed[M, 2048] f16
 17. router_gemv_bf16_batch  : Grid=(257,M) BF16 router + shared gate
 18. router_topk8_batch      : Grid=(M,) softmax + topk-8
 19. silu_mul_f32_to_f16     : Shared expert / DFlash2 SwiGLU [M, 2*inter] f32 -> [M, inter] f16
 20. scale_rows_f32          : Scale [M, D] f32 rows by per-row scalar [M] f32 (shared expert gate!)
 21. gdn_pre_batch           : Grid=(96,) batched a/b + sequential conv1d (snapshot->end!) + silu + Q/K L2 norm
 22. gdn_delta_recur_multi   : Grid=(256,) single-pass in-register multi-token BF16 GDN recurrence (S_in -> S_end!)
 23. gdn_delta_commit_bf16   : Grid=(256,) commit exact 0..n_acc-1 tokens into S_in in-place!
 24. gdn_gnorm_batch         : Grid=(32,M) gated RMSNorm -> attn_f16[M, 4096]
 25. qsa_norm_rope_kv_batch  : Grid=(20,M) Gemma RMSNorm + partial RoPE + KV append at pos+m
 26. qsa_flash_causal_batch  : Grid=(16,M) causal flash-decode attending 0..pos+m + sigmoid gate
 27. mtp_pre_fc_norm         : Gemma RMSNorm on emb[2048] + 4 streams of multi_hidden[4,2048]
 28. mtp_combine_x4          : x4_mtp[s, d] = fc_emb[d] + fc_hid[s, d]
 29. lm_head_screen_top1_m1  : Fast 64K-vocab (or full) hi4 screen argmax + confidence margin for MTP!
"""
import re, shutil, subprocess, sys

class _BasePTXBuilder:
    def __init__(self):
        self.out = [".version 8.0", ".target sm_86", ".address_size 64", ""]
        self._lbl = 0
        self._body = []

    def lbl(self, p="L"):
        self._lbl += 1
        return f"${p}_{self._lbl}"

    def emit(self, s):
        self._body.append(s)

    def begin_kernel(self, header_lines, smem_bytes=0):
        self._header = header_lines
        self._smem = smem_bytes
        self._body = []

    def end_kernel(self):
        regs = {"b16": set(), "b32": set(), "b64": set(), "f32": set(), "pred": set()}
        pat = re.compile(r'%(h|r|rd|f|p)_[A-Za-z0-9_]+')
        for line in self._body:
            for m in pat.finditer(line):
                tok, k = m.group(0), m.group(1)
                if k == "h": regs["b16"].add(tok)
                elif k == "r": regs["b32"].add(tok)
                elif k == "rd": regs["b64"].add(tok)
                elif k == "f": regs["f32"].add(tok)
                elif k == "p": regs["pred"].add(tok)
        self.out.extend(self._header)
        if self._smem > 0:
            self.out.append(f"    .shared .align 16 .b8 smem[{self._smem}];")
        for ty in ("b16", "b32", "b64", "f32", "pred"):
            if regs[ty]:
                self.out.append(f"    .reg .{ty} {', '.join(sorted(regs[ty]))};")
        self.out.extend(self._body)
        self.out.append("}\n")

    def emit_fast_sigmoid(self, dst, src):
        self.emit(f"    neg.f32 {dst}, {src}; mul.f32 {dst}, {dst}, 0f3FB8AA3B;")
        self.emit(f"    ex2.approx.ftz.f32 {dst}, {dst}; add.f32 {dst}, {dst}, 0f3F800000;")
        self.emit(f"    rcp.approx.ftz.f32 {dst}, {dst};")

    def emit_fast_silu(self, dst, src, tmp):
        self.emit_fast_sigmoid(tmp, src)
        self.emit(f"    mul.f32 {dst}, {src}, {tmp};")

    def emit_load_x_tile_16x128(self, rd_X_base, r_m0, r_M, r_kt, r_K, sm_base=0):
        """
        128 threads cooperatively load X[m0..m0+15, kt*128..kt*128+127] f16 into smem[16, 136] f16 (stride 272B)!
        8 threads per row: r_mr = tid >> 3 (0..15), r_mc = (tid & 7) << 4 (0,16..112 -> 16 halfs = 32B = 2 x v4.u32).
        Out-of-bounds rows (m0 + r_mr >= M) are zero-filled!
        """
        self.emit("    shr.u32 %r_mr, %r_tid, 3; and.b32 %r_mc, %r_tid, 7; shl.b32 %r_mc, %r_mc, 4;")
        self.emit(f"    add.u32 %r_mg, {r_m0}, %r_mr;")
        self.emit(f"    setp.lt.u32 %p_mv, %r_mg, {r_M};")
        self.emit(f"    shl.b32 %r_kbase, {r_kt}, 7; add.u32 %r_kc, %r_kbase, %r_mc;")
        self.emit(f"    mad.lo.u32 %r_xidx, %r_mg, {r_K}, %r_kc;")
        self.emit("    mul.wide.u32 %rd_xo, %r_xidx, 2;")
        self.emit(f"    add.u64 %rd_xg, {rd_X_base}, %rd_xo;")
        self.emit("    mov.u32 %r_lx0, 0; mov.u32 %r_lx1, 0; mov.u32 %r_lx2, 0; mov.u32 %r_lx3, 0;")
        self.emit("    mov.u32 %r_lx4, 0; mov.u32 %r_lx5, 0; mov.u32 %r_lx6, 0; mov.u32 %r_lx7, 0;")
        l_skip = self.lbl("xskip")
        self.emit(f"    @!%p_mv bra {l_skip};")
        self.emit("    ld.global.ca.v4.u32 {%r_lx0, %r_lx1, %r_lx2, %r_lx3}, [%rd_xg];")
        self.emit("    ld.global.ca.v4.u32 {%r_lx4, %r_lx5, %r_lx6, %r_lx7}, [%rd_xg+16];")
        self.emit(f"{l_skip}:")
        # smem addr = sm_base + r_mr * 272 + r_mc * 2
        self.emit("    mul.lo.u32 %r_smr, %r_mr, 272; shl.b32 %r_smc, %r_mc, 1; add.u32 %r_smo, %r_smr, %r_smc;")
        self.emit(f"    mov.u64 %rd_xs, smem+{sm_base}; cvt.u64.u32 %rd_smo, %r_smo; add.u64 %rd_xs, %rd_xs, %rd_smo;")
        self.emit("    st.shared.v4.u32 [%rd_xs], {%r_lx0, %r_lx1, %r_lx2, %r_lx3};")
        self.emit("    st.shared.v4.u32 [%rd_xs+16], {%r_lx4, %r_lx5, %r_lx6, %r_lx7};")

    def emit_mma_load_a(self, sm_row0_ptr, sm_row8_ptr, s_idx):
        """Load m16n8k16 A-fragment {a0,a1,a2,a3} for K=16 slice s_idx (0..7) from smem[16, 136] f16!"""
        off0 = s_idx * 32      # 16 halfs = 32 B
        off1 = off0 + 16       # +8 halfs = +16 B
        self.emit(f"    ld.shared.u32 %r_a0, [{sm_row0_ptr}+{off0}];")
        self.emit(f"    ld.shared.u32 %r_a1, [{sm_row8_ptr}+{off0}];")
        self.emit(f"    ld.shared.u32 %r_a2, [{sm_row0_ptr}+{off1}];")
        self.emit(f"    ld.shared.u32 %r_a3, [{sm_row8_ptr}+{off1}];")

    def emit_mma_store_c(self, rd_Y, r_m0, r_M, r_nt, r_N, out_f16_reg=None):
        """Store m16n8k16 C-fragment {f_acc0..3} to Y[M, N] (f32 or f16)!"""
        # Row0 = m0 + gid, Row1 = m0 + gid + 8; Col0 = nt*8 + 2*tid4, Col1 = Col0 + 1
        self.emit("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_idx, f0, f1 in (("%r_row0", "%f_acc0", "%f_acc1"), ("%r_row1", "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("ysk")
            self.emit(f"    setp.ge.u32 %p_yo, {r_idx}, {r_M};")
            self.emit(f"    @%p_yo bra {l_sk};")
            self.emit(f"    mad.lo.u32 %r_yi, {r_idx}, {r_N}, %r_col;")
            if out_f16_reg is None:
                self.emit("    mul.wide.u32 %rd_yo, %r_yi, 4; add.u64 %rd_yp, %rd_Y, %rd_yo;")
                self.emit(f"    st.global.v2.f32 [%rd_yp], {{{f0}, {f1}}};")
            else:
                l_f32 = self.lbl("yf32")
                self.emit(f"    setp.eq.u32 %p_f32, {out_f16_reg}, 0;")
                self.emit(f"    @%p_f32 bra {l_f32};")
                self.emit(f"    cvt.rn.f16.f32 %h_y0, {f0}; cvt.rn.f16.f32 %h_y1, {f1}; mov.b32 %r_y01, {{%h_y0, %h_y1}};")
                self.emit("    mul.wide.u32 %rd_yo, %r_yi, 2; add.u64 %rd_yp, %rd_Y, %rd_yo;")
                self.emit("    st.global.u32 [%rd_yp], %r_y01;")
                self.emit(f"    bra {l_sk};")
                self.emit(f"{l_f32}:")
                self.emit("    mul.wide.u32 %rd_yo, %r_yi, 4; add.u64 %rd_yp, %rd_Y, %rd_yo;")
                self.emit(f"    st.global.v2.f32 [%rd_yp], {{{f0}, {f1}}};")
            self.emit(f"{l_sk}:")

    # =========================================================================
    # 1. UNIVERSAL W8_G128 m16n8k16 GEMM (M=1..1024, NT, KT)
    #    Grid = (ceil(NT/4), ceil(M/16), 1), Block = 128 threads (4 warps)
    #    SMEM = 4352 B -> 12 CTAs/SM = 48/48 WARPS!!
    # =========================================================================
    def emit_gemm_w8_mma(self, name="gemm_w8_mma"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",      # [NT, KT, 32, 8] i32
            "    .param .u64 p_S,",      # [NT, KT, 8] bf16
            "    .param .u64 p_X,",      # [M, KT*128] f16
            "    .param .u64 p_Y,",      # [M, NT*8] f32 or f16
            "    .param .u32 p_M,",
            "    .param .u32 p_NT,",
            "    .param .u32 p_KT,",
            "    .param .u32 p_OutF16",  # 0=f32, 1=f16
            ") {",
        ], smem_bytes=4352)

        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        self.emit("    ld.param.u32 %r_KT, [p_KT]; ld.param.u32 %r_OF16, [p_OutF16];")

        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_mb, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4;")
        self.emit("    mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    shl.b32 %r_K, %r_KT, 7; shl.b32 %r_N, %r_NT, 3;")

        # Base W & S ptrs for this warp's nt: W stride per nt = KT*1024, S stride per nt = KT*16
        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 1024; mul.wide.u32 %rd_nw, %r_nt, %r_wstr;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 32; add.u64 %rd_wp, %rd_W, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    shl.b32 %r_sstr, %r_KT, 4; mul.wide.u32 %rd_ns, %r_nt, %r_sstr;")
        self.emit("    shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")  # 2*tid4 * 2B = tid4*4B!
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        # SMEM pointers for A-fragment: row0 = gid*272 + tid4*4, row8 = row0 + 8*272
        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t;")
        self.emit("    add.u64 %rd_ar8, %rd_ar0, 2176;")  # 8 * 272

        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;")
        self.emit("    mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")

        self.emit("    mov.u32 %r_kt, 0;")
        l_kl = self.lbl("kloop")
        l_kd = self.lbl("kdone")
        self.emit(f"{l_kl}:")
        self.emit("    setp.ge.u32 %p_kd, %r_kt, %r_KT;")
        self.emit(f"    @%p_kd bra {l_kd};")

        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")

        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wp+16];")
        self.emit("    ld.global.cs.u32 %r_sc01, [%rd_sp];")  # 2 bf16 scales: row 2*tid4 (lo16) and 2*tid4+1 (hi16)!
        self.emit("    shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_sc0, %r_t0;")
        self.emit("    and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
        for s in range(8):
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", s)
            self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150; sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352; sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
        self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 1024; add.u64 %rd_sp, %rd_sp, 16;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0;")
        self.emit("    add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    bra {l_kl};")
        self.emit(f"{l_kd}:")

        l_exit = self.lbl("exit")
        self.emit(f"    @!%p_ntok bra {l_exit};")
        self.emit_mma_store_c("%rd_Y", "%r_m0", "%r_M", "%r_nt", "%r_N", "%r_OF16")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 2. UNIVERSAL W4_GPTQ (g=32, f16 scale) m16n8k16 GEMM (GDN qkvz & out_proj)
    #    Grid = (ceil(NT/4), ceil(M/16), 1), Block = 128 threads (4 warps)
    # =========================================================================
    def emit_gemm_w4_mma(self, name="gemm_w4_mma"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",      # [NT, KT, 32, 4] i32
            "    .param .u64 p_S,",      # [NT, KT, 8, 4] f16
            "    .param .u64 p_X,",      # [M, KT*128] f16
            "    .param .u64 p_Y,",      # [M, NT*8] f32
            "    .param .u32 p_M,",
            "    .param .u32 p_NT,",
            "    .param .u32 p_KT",
            ") {",
        ], smem_bytes=4352)

        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT]; ld.param.u32 %r_KT, [p_KT];")

        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_mb, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    shl.b32 %r_K, %r_KT, 7; shl.b32 %r_N, %r_NT, 3;")

        # W stride per nt = KT*512, S stride per nt = KT*64; row 2*tid4 -> offset (2*tid4)*8 = tid4*16 B, row 2*tid4+1 -> +8 B!
        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 512; mul.wide.u32 %rd_nw, %r_nt, %r_wstr;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 16; add.u64 %rd_wp, %rd_W, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    shl.b32 %r_sstr, %r_KT, 6; mul.wide.u32 %rd_ns, %r_nt, %r_sstr;")
        self.emit("    shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t;")
        self.emit("    add.u64 %rd_ar8, %rd_ar0, 2176;")

        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000;")
        self.emit("    mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_msk, 0x000F000F; mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6408, 0x64086408;")

        self.emit("    mov.u32 %r_kt, 0;")
        l_kl = self.lbl("kloop")
        l_kd = self.lbl("kdone")
        self.emit(f"{l_kl}:")
        self.emit("    setp.ge.u32 %p_kd, %r_kt, %r_KT;")
        self.emit(f"    @%p_kd bra {l_kd};")

        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")

        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        # Load 4 f16 scales for row 2*tid4 (v2.u32 at +0) and row 2*tid4+1 (v2.u32 at +8)
        self.emit("    ld.global.cs.v2.u32 {%r_s0a, %r_s0b}, [%rd_sp];")
        self.emit("    ld.global.cs.v2.u32 {%r_s1a, %r_s1b}, [%rd_sp+8];")

        for p in range(4):
            wr = f"%r_w{p}"
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            # Slice 2*p: nibbles (0,4) -> b0, (1,5) -> b1
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p)
            self.emit(f"    lop3.b32 %r_b0, {wr}, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6408;")
            self.emit(f"    shr.u32 %r_t, {wr}, 4; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6408;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            # Slice 2*p+1: nibbles (2,6) -> b0, (3,7) -> b1
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p+1)
            self.emit(f"    shr.u32 %r_t, {wr}, 8; lop3.b32 %r_b0, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6408;")
            self.emit(f"    shr.u32 %r_t, {wr}, 12; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6408;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            # Scale for group p (f16 -> f32!)
            sr0 = "%r_s0a" if p < 2 else "%r_s0b"
            sr1 = "%r_s1a" if p < 2 else "%r_s1b"
            if p % 2 == 0:
                self.emit(f"    shl.b32 %r_t0, {sr0}, 16; mov.b32 %f_sc0, %r_t0; shl.b32 %r_t1, {sr1}, 16; mov.b32 %f_sc1, %r_t1;")
            else:
                self.emit(f"    and.b32 %r_t0, {sr0}, 0xFFFF0000; mov.b32 %f_sc0, %r_t0; and.b32 %r_t1, {sr1}, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
            self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
            self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")

        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0;")
        self.emit("    add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    bra {l_kl};")
        self.emit(f"{l_kd}:")

        l_exit = self.lbl("exit")
        self.emit(f"    @!%p_ntok bra {l_exit};")
        self.emit_mma_store_c("%rd_Y", "%r_m0", "%r_M", "%r_nt", "%r_N", None)
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 3. 1-CTA GPU EXPERT DEDUPLICATION & <=16-ROW CHUNKING (M <= 64, M*8 <= 512)
    #    Grid = (1, 1, 1), Block = 256 threads (1 thread per expert e in 0..255!)
    # =========================================================================

    # =========================================================================
    # 1b. SPLIT-K W8_G128 m16n8k16 GEMM (saturates all 82 SMs on small-NT!)
    #     Grid = (ceil(NT/4), SK, ceil(M/16)), Block = 128 threads, Y pre-zeroed!
    # =========================================================================
    def emit_gemm_w8_mma_sk(self, name="gemm_w8_mma_sk"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_Y,",
            "    .param .u32 p_M,",
            "    .param .u32 p_NT,",
            "    .param .u32 p_KT,",
            "    .param .u32 p_KTStep",
            ") {",
        ], smem_bytes=4352)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        self.emit("    ld.param.u32 %r_KT, [p_KT]; ld.param.u32 %r_KS, [p_KTStep];")
        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_sk, %ctaid.y; mov.u32 %r_mb, %ctaid.z; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    shl.b32 %r_K, %r_KT, 7; shl.b32 %r_N, %r_NT, 3;")
        self.emit("    mul.lo.u32 %r_kt, %r_sk, %r_KS; add.u32 %r_kte, %r_kt, %r_KS; min.u32 %r_kte, %r_kte, %r_KT;")

        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 1024; mul.wide.u32 %rd_nw, %r_nt, %r_wstr;")
        self.emit("    mul.wide.u32 %rd_kw, %r_kt, 1024; mul.wide.u32 %rd_lw, %r_lane, 32;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_kw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    shl.b32 %r_sstr, %r_KT, 4; mul.wide.u32 %rd_ns, %r_nt, %r_sstr;")
        self.emit("    mul.wide.u32 %rd_ks, %r_kt, 16; shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_ks; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")

        l_kl = self.lbl("kloop"); l_kd = self.lbl("kdone")
        self.emit(f"{l_kl}:")
        self.emit(f"    setp.ge.u32 %p_kd, %r_kt, %r_kte; @%p_kd bra {l_kd};")
        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")
        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wp+16];")
        self.emit("    ld.global.cs.u32 %r_sc01, [%rd_sp];")
        self.emit("    shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_sc0, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
        for s in range(8):
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", s)
            self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150; sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352; sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
        self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 1024; add.u64 %rd_sp, %rd_sp, 16;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    bra {l_kl};")
        self.emit(f"{l_kd}:")
        l_exit = self.lbl("exit")
        self.emit(f"    @!%p_ntok bra {l_exit};")
        self.emit("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_idx, f0, f1 in (("%r_row0", "%f_acc0", "%f_acc1"), ("%r_row1", "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("ysk")
            self.emit(f"    setp.ge.u32 %p_yo, {r_idx}, %r_M; @%p_yo bra {l_sk};")
            self.emit(f"    mad.lo.u32 %r_yi, {r_idx}, %r_N, %r_col; mul.wide.u32 %rd_yo, %r_yi, 4; add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit(f"    red.global.add.f32 [%rd_yp], {f0}; red.global.add.f32 [%rd_yp+4], {f1};")
            self.emit(f"{l_sk}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # 1c. SPLIT-K W8_G128 m16n8k16 GEMM WITH PER-ROW SCALE (fuses scale_rows into sh_d_sk4!)
    def emit_gemm_w8_mma_sk_scale(self, name="gemm_w8_mma_sk_scale"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_X, .param .u64 p_Y, .param .u64 p_RowScale,",
            "    .param .u32 p_M, .param .u32 p_NT, .param .u32 p_KT, .param .u32 p_KTStep",
            ") {",
        ], smem_bytes=4352)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Y, [p_Y]; ld.param.u64 %rd_RS, [p_RowScale];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        self.emit("    ld.param.u32 %r_KT, [p_KT]; ld.param.u32 %r_KS, [p_KTStep];")
        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_sk, %ctaid.y; mov.u32 %r_mb, %ctaid.z; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    shl.b32 %r_K, %r_KT, 7; shl.b32 %r_N, %r_NT, 3;")
        self.emit("    mul.lo.u32 %r_kt, %r_sk, %r_KS; add.u32 %r_kte, %r_kt, %r_KS; min.u32 %r_kte, %r_kte, %r_KT;")
        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 1024; mul.wide.u32 %rd_nw, %r_nt, %r_wstr;")
        self.emit("    mul.wide.u32 %rd_kw, %r_kt, 1024; mul.wide.u32 %rd_lw, %r_lane, 32;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_kw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    shl.b32 %r_sstr, %r_KT, 4; mul.wide.u32 %rd_ns, %r_nt, %r_sstr;")
        self.emit("    mul.wide.u32 %rd_ks, %r_kt, 16; shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_ks; add.u64 %rd_sp, %rd_sp, %rd_sco;")
        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")
        l_kl = self.lbl("kloop"); l_kd = self.lbl("kdone")
        self.emit(f"{l_kl}:")
        self.emit(f"    setp.ge.u32 %p_kd, %r_kt, %r_kte; @%p_kd bra {l_kd};")
        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")
        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wp+16];")
        self.emit("    ld.global.cs.u32 %r_sc01, [%rd_sp];")
        self.emit("    shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_sc0, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
        for s in range(8):
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", s)
            self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150; sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352; sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
        self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 1024; add.u64 %rd_sp, %rd_sp, 16;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    bra {l_kl};")
        self.emit(f"{l_kd}:")
        l_exit = self.lbl("exit")
        self.emit(f"    @!%p_ntok bra {l_exit};")
        self.emit("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_idx, f0, f1 in (("%r_row0", "%f_acc0", "%f_acc1"), ("%r_row1", "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("ysk")
            self.emit(f"    setp.ge.u32 %p_yo, {r_idx}, %r_M; @%p_yo bra {l_sk};")
            self.emit(f"    mul.wide.u32 %rd_rso, {r_idx}, 4; add.u64 %rd_rsp, %rd_RS, %rd_rso; ld.global.ca.f32 %f_rs, [%rd_rsp];")
            self.emit(f"    mul.f32 %f_v0, {f0}, %f_rs; mul.f32 %f_v1, {f1}, %f_rs;")
            self.emit(f"    mad.lo.u32 %r_yi, {r_idx}, %r_N, %r_col; mul.wide.u32 %rd_yo, %r_yi, 4; add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    red.global.add.f32 [%rd_yp], %f_v0; red.global.add.f32 [%rd_yp+4], %f_v1;")
            self.emit(f"{l_sk}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 2b. SPLIT-K W4_GPTQ m16n8k16 GEMM (GDN out_proj: 64*4 = 256 CTAs!)
    #     Grid = (ceil(NT/4), SK, ceil(M/16)), Block = 128 threads, Y pre-zeroed!
    # =========================================================================
    def emit_gemm_w4_mma_sk(self, name="gemm_w4_mma_sk"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_X, .param .u64 p_Y,",
            "    .param .u32 p_M, .param .u32 p_NT, .param .u32 p_KT, .param .u32 p_KTStep",
            ") {",
        ], smem_bytes=4352)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        self.emit("    ld.param.u32 %r_KT, [p_KT]; ld.param.u32 %r_KS, [p_KTStep];")
        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_sk, %ctaid.y; mov.u32 %r_mb, %ctaid.z; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    shl.b32 %r_K, %r_KT, 7; shl.b32 %r_N, %r_NT, 3;")
        self.emit("    mul.lo.u32 %r_kt, %r_sk, %r_KS; add.u32 %r_kte, %r_kt, %r_KS; min.u32 %r_kte, %r_kte, %r_KT;")

        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 512; mul.wide.u32 %rd_nw, %r_nt, %r_wstr;")
        self.emit("    mul.wide.u32 %rd_kw, %r_kt, 512; mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_kw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    shl.b32 %r_sstr, %r_KT, 6; mul.wide.u32 %rd_ns, %r_nt, %r_sstr;")
        self.emit("    mul.wide.u32 %rd_ks, %r_kt, 64; shl.b32 %r_scoff, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_scoff;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_ks; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_msk, 0x000F000F; mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6408, 0x64086408;")

        l_kl = self.lbl("kloop"); l_kd = self.lbl("kdone")
        self.emit(f"{l_kl}:")
        self.emit(f"    setp.ge.u32 %p_kd, %r_kt, %r_kte; @%p_kd bra {l_kd};")
        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")
        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v2.u32 {%r_s0a, %r_s0b}, [%rd_sp];")
        self.emit("    ld.global.cs.v2.u32 {%r_s1a, %r_s1b}, [%rd_sp+8];")
        for g in range(4):
            wr = f"%r_w{g}"
            sr0 = "%r_s0a" if g < 2 else "%r_s0b"
            sr1 = "%r_s1a" if g < 2 else "%r_s1b"
            if g % 2 == 0:
                self.emit(f"    shl.b32 %r_ts0, {sr0}, 16; mov.b32 %f_sc0, %r_ts0; shl.b32 %r_ts1, {sr1}, 16; mov.b32 %f_sc1, %r_ts1;")
            else:
                self.emit(f"    and.b32 %r_ts0, {sr0}, 0xFFFF0000; mov.b32 %f_sc0, %r_ts0; and.b32 %r_ts1, {sr1}, 0xFFFF0000; mov.b32 %f_sc1, %r_ts1;")
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*g)
            self.emit(f"    lop3.b32 %r_b0, {wr}, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6408;")
            self.emit(f"    shr.u32 %r_t, {wr}, 4; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6408;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*g+1)
            self.emit(f"    shr.u32 %r_t, {wr}, 8; lop3.b32 %r_b0, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6408;")
            self.emit(f"    shr.u32 %r_t, {wr}, 12; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6408;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
            self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    bra {l_kl};")
        self.emit(f"{l_kd}:")
        l_exit = self.lbl("exit")
        self.emit(f"    @!%p_ntok bra {l_exit};")
        self.emit("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_idx, f0, f1 in (("%r_row0", "%f_acc0", "%f_acc1"), ("%r_row1", "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("ysk")
            self.emit(f"    setp.ge.u32 %p_yo, {r_idx}, %r_M; @%p_yo bra {l_sk};")
            self.emit(f"    mad.lo.u32 %r_yi, {r_idx}, %r_N, %r_col; mul.wide.u32 %rd_yo, %r_yi, 4; add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit(f"    red.global.add.f32 [%rd_yp], {f0}; red.global.add.f32 [%rd_yp+4], {f1};")
            self.emit(f"{l_sk}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 1d. DETERMINISTIC SPLIT-K W8_G128 -> FP32 PARTIALS (ZERO ATOMICS!)
    #     Writes Partials_f32[sk * M * N + m * N + n] (N = NT * 8).
    #     Grid = (ceil(NT/4), split_k, ceil(M/16)), Block = 128 threads.
    # =========================================================================
    def emit_gemm_w8_mma_sk_part(self, name="gemm_w8_mma_sk_part"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_Partials,",
            "    .param .u32 p_M,",
            "    .param .u32 p_NT,",
            "    .param .u32 p_KT,",
            "    .param .u32 p_KTStep,",
            "    .param .u32 p_SplitK",
            ") {",
        ], smem_bytes=4352)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Y, [p_Partials];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        self.emit("    ld.param.u32 %r_KT, [p_KT]; ld.param.u32 %r_KS, [p_KTStep];")
        self.emit("    ld.param.u32 %r_SKN, [p_SplitK];")
        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_sk, %ctaid.y; mov.u32 %r_mb, %ctaid.z; mov.u32 %r_tid, %tid.x;")
        l_exit = self.lbl("exit")
        self.emit(f"    setp.ge.u32 %p_skoob, %r_sk, %r_SKN; @%p_skoob bra {l_exit};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    shl.b32 %r_K, %r_KT, 7; shl.b32 %r_N, %r_NT, 3;")
        self.emit("    mul.lo.u32 %r_kt, %r_sk, %r_KS; add.u32 %r_kte, %r_kt, %r_KS; min.u32 %r_kte, %r_kte, %r_KT;")

        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 1024; mul.wide.u32 %rd_nw, %r_nt, %r_wstr;")
        self.emit("    mul.wide.u32 %rd_kw, %r_kt, 1024; mul.wide.u32 %rd_lw, %r_lane, 32;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_kw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    shl.b32 %r_sstr, %r_KT, 4; mul.wide.u32 %rd_ns, %r_nt, %r_sstr;")
        self.emit("    mul.wide.u32 %rd_ks, %r_kt, 16; shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_ks; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")

        l_kl = self.lbl("kloop"); l_kd = self.lbl("kdone")
        self.emit(f"{l_kl}:")
        self.emit(f"    setp.ge.u32 %p_kd, %r_kt, %r_kte; @%p_kd bra {l_kd};")
        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")
        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wp+16];")
        self.emit("    ld.global.cs.u32 %r_sc01, [%rd_sp];")
        self.emit("    shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_sc0, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
        for s in range(8):
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", s)
            self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150; sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352; sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
        self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 1024; add.u64 %rd_sp, %rd_sp, 16;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    bra {l_kl};")
        self.emit(f"{l_kd}:")
        self.emit(f"    @!%p_ntok bra {l_exit};")
        self.emit("    mul.wide.u32 %rd_mn, %r_M, %r_N; cvt.u64.u32 %rd_sku, %r_sk; mul.lo.u64 %rd_skb, %rd_sku, %rd_mn; shl.b64 %rd_skb, %rd_skb, 2;")
        self.emit("    add.u64 %rd_Yb, %rd_Y, %rd_skb;")
        self.emit("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_idx, f0, f1 in (("%r_row0", "%f_acc0", "%f_acc1"), ("%r_row1", "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("ysk")
            self.emit(f"    setp.ge.u32 %p_yo, {r_idx}, %r_M; @%p_yo bra {l_sk};")
            self.emit(f"    mul.wide.u32 %rd_yi, {r_idx}, %r_N; cvt.u64.u32 %rd_co, %r_col; add.u64 %rd_yi, %rd_yi, %rd_co; shl.b64 %rd_yo, %rd_yi, 2;")
            self.emit(f"    add.u64 %rd_yp, %rd_Yb, %rd_yo; st.global.v2.f32 [%rd_yp], {{{f0}, {f1}}};")
            self.emit(f"{l_sk}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 2c0. DETERMINISTIC SPLIT-K W4_GPTQ -> FP32 PARTIALS (ZERO ATOMICS!)
    #      Grid = (ceil(NT/4), split_k, ceil(M/16)), Block = 128 threads.
    # =========================================================================
    def emit_gemm_w4_mma_sk_part(self, name="gemm_w4_mma_sk_part"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_X, .param .u64 p_Partials,",
            "    .param .u32 p_M, .param .u32 p_NT, .param .u32 p_KT, .param .u32 p_KTStep, .param .u32 p_SplitK",
            ") {",
        ], smem_bytes=4352)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_Y, [p_Partials];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        self.emit("    ld.param.u32 %r_KT, [p_KT]; ld.param.u32 %r_KS, [p_KTStep]; ld.param.u32 %r_SKN, [p_SplitK];")
        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_sk, %ctaid.y; mov.u32 %r_mb, %ctaid.z; mov.u32 %r_tid, %tid.x;")
        l_exit = self.lbl("exit")
        self.emit(f"    setp.ge.u32 %p_skoob, %r_sk, %r_SKN; @%p_skoob bra {l_exit};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    shl.b32 %r_K, %r_KT, 7; shl.b32 %r_N, %r_NT, 3;")
        self.emit("    mul.lo.u32 %r_kt, %r_sk, %r_KS; add.u32 %r_kte, %r_kt, %r_KS; min.u32 %r_kte, %r_kte, %r_KT;")

        self.emit("    mul.lo.u32 %r_wstr, %r_KT, 512; mul.wide.u32 %rd_nw, %r_nt, %r_wstr;")
        self.emit("    mul.wide.u32 %rd_kw, %r_kt, 512; mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_kw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    shl.b32 %r_sstr, %r_KT, 6; mul.wide.u32 %rd_ns, %r_nt, %r_sstr;")
        self.emit("    mul.wide.u32 %rd_ks, %r_kt, 64; shl.b32 %r_scoff, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_scoff;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_ks; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_msk, 0x000F000F; mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6408, 0x64086408;")

        l_kl = self.lbl("kloop"); l_kd = self.lbl("kdone")
        self.emit(f"{l_kl}:")
        self.emit(f"    setp.ge.u32 %p_kd, %r_kt, %r_kte; @%p_kd bra {l_kd};")
        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")
        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v2.u32 {%r_s0a, %r_s0b}, [%rd_sp];")
        self.emit("    ld.global.cs.v2.u32 {%r_s1a, %r_s1b}, [%rd_sp+8];")
        for g in range(4):
            wr = f"%r_w{g}"
            sr0 = "%r_s0a" if g < 2 else "%r_s0b"
            sr1 = "%r_s1a" if g < 2 else "%r_s1b"
            if g % 2 == 0:
                self.emit(f"    shl.b32 %r_ts0, {sr0}, 16; mov.b32 %f_sc0, %r_ts0; shl.b32 %r_ts1, {sr1}, 16; mov.b32 %f_sc1, %r_ts1;")
            else:
                self.emit(f"    and.b32 %r_ts0, {sr0}, 0xFFFF0000; mov.b32 %f_sc0, %r_ts0; and.b32 %r_ts1, {sr1}, 0xFFFF0000; mov.b32 %f_sc1, %r_ts1;")
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*g)
            self.emit(f"    lop3.b32 %r_b0, {wr}, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6408;")
            self.emit(f"    shr.u32 %r_t, {wr}, 4; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6408;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*g+1)
            self.emit(f"    shr.u32 %r_t, {wr}, 8; lop3.b32 %r_b0, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6408;")
            self.emit(f"    shr.u32 %r_t, {wr}, 12; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6408;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
            self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    bra {l_kl};")
        self.emit(f"{l_kd}:")
        self.emit(f"    @!%p_ntok bra {l_exit};")
        self.emit("    mul.wide.u32 %rd_mn, %r_M, %r_N; cvt.u64.u32 %rd_sku, %r_sk; mul.lo.u64 %rd_skb, %rd_sku, %rd_mn; shl.b64 %rd_skb, %rd_skb, 2;")
        self.emit("    add.u64 %rd_Yb, %rd_Y, %rd_skb;")
        self.emit("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_idx, f0, f1 in (("%r_row0", "%f_acc0", "%f_acc1"), ("%r_row1", "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("ysk")
            self.emit(f"    setp.ge.u32 %p_yo, {r_idx}, %r_M; @%p_yo bra {l_sk};")
            self.emit(f"    mul.wide.u32 %rd_yi, {r_idx}, %r_N; cvt.u64.u32 %rd_co, %r_col; add.u64 %rd_yi, %rd_yi, %rd_co; shl.b64 %rd_yo, %rd_yi, 2;")
            self.emit(f"    add.u64 %rd_yp, %rd_Yb, %rd_yo; st.global.v2.f32 [%rd_yp], {{{f0}, {f1}}};")
            self.emit(f"{l_sk}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 2c1. ORDERED DETERMINISTIC SPLIT-K REDUCTION (sk = 0..split_k-1)
    #      Grid = (ceil(total_elems/256), 1, 1), Block = 256 threads.
    # =========================================================================
    def emit_reduce_splitk_f32_ordered(self, name="reduce_splitk_f32_ordered"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_Partials, .param .u64 p_Out,",
            "    .param .u32 p_TotalElems, .param .u32 p_SplitK, .param .u32 p_ApplySiluDiv4",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_P, [p_Partials]; ld.param.u64 %rd_O, [p_Out];")
        self.emit("    ld.param.u32 %r_tot, [p_TotalElems]; ld.param.u32 %r_sk, [p_SplitK]; ld.param.u32 %r_act, [p_ApplySiluDiv4];")
        self.emit("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_tid, %tid.x; mad.lo.u32 %r_i, %r_bx, 256, %r_tid;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_o, %r_i, %r_tot; @%p_o bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_str, %r_tot, 4; mul.wide.u32 %rd_io, %r_i, 4;")
        self.emit("    add.u64 %rd_pp, %rd_P, %rd_io; add.u64 %rd_op, %rd_O, %rd_io;")
        self.emit("    mov.f32 %f_sum, 0f00000000; mov.u32 %r_s, 0;")
        l_lp = self.lbl("lp"); l_dn = self.lbl("dn")
        self.emit(f"{l_lp}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_s, %r_sk; @%p_d bra {l_dn};")
        self.emit("    ld.global.cs.f32 %f_v, [%rd_pp]; add.rn.f32 %f_sum, %f_sum, %f_v;")
        self.emit(f"    add.u64 %rd_pp, %rd_pp, %rd_str; add.u32 %r_s, %r_s, 1; bra {l_lp};")
        self.emit(f"{l_dn}:")
        l_st = self.lbl("st")
        self.emit(f"    setp.eq.u32 %p_na, %r_act, 0; @%p_na bra {l_st};")
        self.emit("    mul.f32 %f_sum, %f_sum, 0f3E800000;")
        self.emit_fast_silu("%f_sum", "%f_sum", "%f_t")
        self.emit(f"{l_st}:")
        self.emit("    st.global.f32 [%rd_op], %f_sum;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 2c. SUPER-FUSED HC_DOWN_ACT + HC_UP + SIGMOID + 4-STREAM MEAN m16n8k16!
    #     Eliminates hc_down_act_batch (-81 launches!) AND db_hc_down traffic!
    #     Grid = (256, ceil(M/16), 1), Block = 128 threads (4 warps = 4 streams s=0..3!)
    # =========================================================================
    def emit_hc_up_mix_mma(self, name="hc_up_mix_mma"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_HCRaw, .param .u64 p_XN,",
            "    .param .u64 p_Mixed, .param .u64 p_Inj, .param .u32 p_M, .param .u32 p_StrideN",
            ") {",
        ], smem_bytes=4352)
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_HR, [p_HCRaw]; ld.param.u64 %rd_XN, [p_XN];")
        self.emit("    ld.param.u64 %rd_Mix, [p_Mixed]; ld.param.u64 %rd_Inj, [p_Inj];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_SN, [p_StrideN];")
        self.emit("    mov.u32 %r_dt, %ctaid.x; mov.u32 %r_mb, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_s, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_s, 256, %r_dt;")

        # CTA 0 also computes Inj[m, 0..3] = 2 * sigmoid(RawY[m, 256..259] / 4) when StrideN == 264!
        l_ninj = self.lbl("ninj")
        self.emit("    setp.eq.u32 %p_ij, %r_dt, 0; setp.eq.and.u32 %p_ij, %r_SN, 264, %p_ij; setp.lt.and.u32 %p_ij, %r_tid, 64, %p_ij;")
        self.emit(f"    @!%p_ij bra {l_ninj};")
        self.emit("    shr.u32 %r_irm, %r_tid, 2; and.b32 %r_irc, %r_tid, 3; add.u32 %r_img, %r_m0, %r_irm;")
        self.emit(f"    setp.ge.u32 %p_imo, %r_img, %r_M; @%p_imo bra {l_ninj};")
        self.emit("    mad.lo.u32 %r_iyi, %r_img, 264, 256; add.u32 %r_iyi, %r_iyi, %r_irc; mul.wide.u32 %rd_iyo, %r_iyi, 4;")
        self.emit("    add.u64 %rd_iyp, %rd_HR, %rd_iyo; ld.global.ca.f32 %f_iv, [%rd_iyp]; mul.f32 %f_iv, %f_iv, 0f3E800000;")
        self.emit_fast_sigmoid("%f_io", "%f_iv")
        self.emit("    mul.f32 %f_io, %f_io, 0f40000000; mad.lo.u32 %r_ioi, %r_img, 4, %r_irc; mul.wide.u32 %rd_ioo, %r_ioi, 4;")
        self.emit("    add.u64 %rd_iop, %rd_Inj, %rd_ioo; st.global.f32 [%rd_iop], %f_io;")
        self.emit(f"{l_ninj}:")

        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 2048; mul.wide.u32 %rd_lw, %r_lane, 32;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 32; shl.b32 %r_scoff, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_scoff;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")
        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")

        # Precompute thread's row/col for loading 16 f32s -> SiLU(v/4) -> 16 f16s into smem[16, 136]!
        self.emit("    shr.u32 %r_mr, %r_tid, 3; and.b32 %r_mc, %r_tid, 7; shl.b32 %r_mc, %r_mc, 4;")
        self.emit("    add.u32 %r_mg, %r_m0, %r_mr; setp.lt.u32 %p_mv, %r_mg, %r_M;")
        self.emit("    mul.lo.u32 %r_smr, %r_mr, 272; shl.b32 %r_smc, %r_mc, 1; add.u32 %r_smo, %r_smr, %r_smc;")
        self.emit("    mov.u64 %rd_xs, smem; cvt.u64.u32 %rd_smo, %r_smo; add.u64 %rd_xs, %rd_xs, %rd_smo;")

        for kt_val in (0, 1):
            # Load 16 f32s in 4 chunks of 4, apply SiLU(v * 0.25), pack to f16x2, store into smem!
            self.emit(f"    add.u32 %r_kc, %r_mc, {kt_val*128}; mad.lo.u32 %r_hi, %r_mg, %r_SN, %r_kc; mul.wide.u32 %rd_ho, %r_hi, 4; add.u64 %rd_hp, %rd_HR, %rd_ho;")
            for q in range(4):
                lq = self.lbl(f"q{kt_val}_{q}")
                self.emit("    mov.u32 %r_p0, 0; mov.u32 %r_p1, 0;")
                self.emit(f"    @!%p_mv bra {lq};")
                self.emit(f"    ld.global.ca.v4.f32 {{%f_r0,%f_r1,%f_r2,%f_r3}}, [%rd_hp+{q*16}];")
                for j in range(4):
                    self.emit(f"    mul.f32 %f_r{j}, %f_r{j}, 0f3E800000;")
                    self.emit_fast_silu(f"%f_r{j}", f"%f_r{j}", "%f_st")
                    self.emit(f"    cvt.rn.f16.f32 %h_p{j}, %f_r{j};")
                self.emit("    mov.b32 %r_p0, {%h_p0, %h_p1}; mov.b32 %r_p1, {%h_p2, %h_p3};")
                self.emit(f"{lq}:")
                self.emit(f"    st.shared.v2.u32 [%rd_xs+{q*8}], {{%r_p0, %r_p1}};")
            self.emit("    bar.sync 0;")
            self.emit(f"    ld.global.cs.v4.u32 {{%r_w0,%r_w1,%r_w2,%r_w3}}, [%rd_wp+{kt_val*1024}];")
            self.emit(f"    ld.global.cs.v4.u32 {{%r_w4,%r_w5,%r_w6,%r_w7}}, [%rd_wp+{kt_val*1024+16}];")
            self.emit(f"    ld.global.cs.u32 %r_sc01, [%rd_sp+{kt_val*16}];")
            self.emit("    shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_sc0, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            for s in range(8):
                self.emit_mma_load_a("%rd_ar0", "%rd_ar8", s)
                self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150; sub.f16x2 %r_b0, %r_b0, %r_c6480;")
                self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352; sub.f16x2 %r_b1, %r_b1, %r_c6480;")
                self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
            self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
            self.emit("    bar.sync 0;")

        self.emit("    shl.b32 %r_col, %r_dt, 3; shl.b32 %r_cl, %r_tid4, 1; add.u32 %r_d, %r_col, %r_cl;")
        self.emit("    mul.wide.u32 %rd_xs2, %r_s, 4096; mul.wide.u32 %rd_d2, %r_d, 2; shl.b32 %r_sms, %r_s, 9;")
        for r_off, f0, f1 in ((0, "%f_acc0", "%f_acc1"), (8, "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("msk")
            self.emit(f"    add.u32 %r_rl, %r_gid, {r_off}; add.u32 %r_mg2, %r_m0, %r_rl;")
            self.emit(f"    setp.ge.u32 %p_mo, %r_mg2, %r_M; @%p_mo bra {l_sk};")
            self.emit("    mul.wide.u32 %rd_xm, %r_mg2, 16384; add.u64 %rd_xp, %rd_XN, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs2; add.u64 %rd_xp, %rd_xp, %rd_d2;")
            self.emit("    ld.global.ca.u32 %r_x01, [%rd_xp]; mov.b32 {%h_x0, %h_x1}, %r_x01; cvt.f32.f16 %f_x0, %h_x0; cvt.f32.f16 %f_x1, %h_x1;")
            self.emit_fast_sigmoid("%f_sg0", f0); self.emit_fast_sigmoid("%f_sg1", f1)
            self.emit("    mul.f32 %f_p0, %f_sg0, %f_x0; mul.f32 %f_p1, %f_sg1, %f_x1;")
            self.emit("    shl.b32 %r_so, %r_rl, 3; add.u32 %r_so, %r_so, %r_cl; shl.b32 %r_so, %r_so, 2; add.u32 %r_so, %r_so, %r_sms;")
            self.emit("    mov.u64 %rd_sm, smem; cvt.u64.u32 %rd_so, %r_so; add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    st.shared.v2.f32 [%rd_sm], {%f_p0, %f_p1};")
            self.emit(f"{l_sk}:")
        self.emit("    bar.sync 0;")
        self.emit("    shr.u32 %r_rl, %r_tid, 3; and.b32 %r_cl, %r_tid, 7; add.u32 %r_mg2, %r_m0, %r_rl;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_mo, %r_mg2, %r_M; @%p_mo bra {l_ex};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_t4;")
        self.emit("    ld.shared.f32 %f_m, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+512]; add.f32 %f_m, %f_m, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+1024]; add.f32 %f_m, %f_m, %f_t; ld.shared.f32 %f_t, [%rd_sm+1536]; add.f32 %f_m, %f_m, %f_t;")
        self.emit("    mul.f32 %f_m, %f_m, 0f3E800000; cvt.rn.f16.f32 %h_o, %f_m;")
        self.emit("    add.u32 %r_do, %r_col, %r_cl; mad.lo.u32 %r_oi, %r_mg2, 2048, %r_do; mul.wide.u32 %rd_oo, %r_oi, 2;")
        self.emit("    add.u64 %rd_op, %rd_Mix, %rd_oo; st.global.u16 [%rd_op], %h_o;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

    def emit_moe_group_experts(self, name="moe_group_experts"):
        # smem: ids[512] (2048 B) + cnt[256] (1024 B) + ccnt[256] (1024 B) = 4096 B
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_TopIds,",     # [M, 8] i32
            "    .param .u32 p_M,",
            "    .param .u64 p_ChunkEid,",   # [max_chunks] i32
            "    .param .u64 p_ChunkOff,",   # [max_chunks] i32
            "    .param .u64 p_ChunkCnt,",   # [max_chunks] i32
            "    .param .u64 p_SortedMS,",   # [M*8] i32 ((m << 3) | slot)
            "    .param .u64 p_NumChunks",   # [1] i32
            ") {",
        ], smem_bytes=6144)

        self.emit("    ld.param.u64 %rd_Ids, [p_TopIds]; ld.param.u32 %r_M, [p_M];")
        self.emit("    ld.param.u64 %rd_CE, [p_ChunkEid]; ld.param.u64 %rd_CO, [p_ChunkOff];")
        self.emit("    ld.param.u64 %rd_CC, [p_ChunkCnt]; ld.param.u64 %rd_SMS, [p_SortedMS];")
        self.emit("    ld.param.u64 %rd_NC, [p_NumChunks];")

        self.emit("    mov.u32 %r_e, %tid.x; shl.b32 %r_tot, %r_M, 3;")  # M * 8 <= 512
        # Load up to 512 ids into smem[0..2047]
        for k in (0, 256, 512, 768):
            l_sk = self.lbl("lsk")
            self.emit(f"    add.u32 %r_idx, %r_e, {k}; setp.ge.u32 %p_o, %r_idx, %r_tot; @%p_o bra {l_sk};")
            self.emit("    mul.wide.u32 %rd_o, %r_idx, 4; add.u64 %rd_p, %rd_Ids, %rd_o; ld.global.u32 %r_v, [%rd_p];")
            self.emit("    mov.u64 %rd_sm, smem; add.u64 %rd_sm, %rd_sm, %rd_o; st.shared.u32 [%rd_sm], %r_v;")
            self.emit(f"{l_sk}:")
        self.emit("    bar.sync 0;")

        # Each thread e counts occurrences of expert e in smem[0..tot-1]
        self.emit("    mov.u32 %r_cnt, 0; mov.u32 %r_i, 0; mov.u64 %rd_sp, smem;")
        l_cl = self.lbl("cloop")
        l_cd = self.lbl("cdone")
        self.emit(f"{l_cl}:")
        self.emit("    setp.ge.u32 %p_d, %r_i, %r_tot; @%p_d bra {0};".format(l_cd))
        self.emit("    ld.shared.u32 %r_v, [%rd_sp]; setp.eq.u32 %p_eq, %r_v, %r_e;")
        self.emit("    @%p_eq add.u32 %r_cnt, %r_cnt, 1;")
        self.emit("    add.u64 %rd_sp, %rd_sp, 4; add.u32 %r_i, %r_i, 1;")
        self.emit(f"    bra {l_cl};")
        self.emit(f"{l_cd}:")

        # nchunks_e = (cnt + 15) >> 4
        self.emit("    add.u32 %r_nc, %r_cnt, 15; shr.u32 %r_nc, %r_nc, 4;")
        self.emit("    mul.wide.u32 %rd_e4, %r_e, 4;")
        self.emit("    mov.u64 %rd_sc, smem+4096; add.u64 %rd_sc, %rd_sc, %rd_e4; st.shared.u32 [%rd_sc], %r_cnt;")
        self.emit("    mov.u64 %rd_sn, smem+5120; add.u64 %rd_sn, %rd_sn, %rd_e4; st.shared.u32 [%rd_sn], %r_nc;")
        self.emit("    bar.sync 0;")

        # Parallel 8-warp exclusive prefix sum over 256 ints (~0.5 us instead of ~5 us!)
        self.emit("    shr.u32 %r_wid, %r_e, 5; and.b32 %r_lane, %r_e, 31;")
        self.emit("    mov.u32 %r_pc, %r_cnt; mov.u32 %r_pn, %r_nc;")
        for sh in (1, 2, 4, 8, 16):
            self.emit(f"    shfl.sync.up.b32 %r_tc, %r_pc, {sh}, 0, 0xffffffff; shfl.sync.up.b32 %r_tn, %r_pn, {sh}, 0, 0xffffffff;")
            self.emit(f"    setp.ge.u32 %p_up, %r_lane, {sh}; @%p_up add.u32 %r_pc, %r_pc, %r_tc; @%p_up add.u32 %r_pn, %r_pn, %r_tn;")
        # Lane 31 writes warp totals to smem+4096[wid] and smem+5120[wid] (first 32 bytes!)
        l_nl31 = self.lbl("nl31")
        self.emit(f"    setp.ne.u32 %p_nl, %r_lane, 31; @%p_nl bra {l_nl31};")
        self.emit("    mul.wide.u32 %rd_w4, %r_wid, 4;")
        self.emit("    mov.u64 %rd_p1, smem+4096; add.u64 %rd_p1, %rd_p1, %rd_w4; st.shared.u32 [%rd_p1], %r_pc;")
        self.emit("    mov.u64 %rd_p2, smem+5120; add.u64 %rd_p2, %rd_p2, %rd_w4; st.shared.u32 [%rd_p2], %r_pn;")
        self.emit(f"{l_nl31}:")
        self.emit("    bar.sync 0;")
        # Warp 0 lanes 0..7 scan the 8 warp totals in 3 shuffles!
        l_nw0 = self.lbl("nw0")
        self.emit(f"    setp.ne.u32 %p_nw0, %r_wid, 0; @%p_nw0 bra {l_nw0};")
        self.emit("    setp.lt.u32 %p_l8, %r_lane, 8; mov.u32 %r_wc, 0; mov.u32 %r_wn, 0;")
        l_n8 = self.lbl("n8")
        self.emit(f"    @!%p_l8 bra {l_n8};")
        self.emit("    mul.wide.u32 %rd_l4, %r_lane, 4;")
        self.emit("    mov.u64 %rd_p1, smem+4096; add.u64 %rd_p1, %rd_p1, %rd_l4; ld.shared.u32 %r_wc, [%rd_p1];")
        self.emit("    mov.u64 %rd_p2, smem+5120; add.u64 %rd_p2, %rd_p2, %rd_l4; ld.shared.u32 %r_wn, [%rd_p2];")
        self.emit(f"{l_n8}:")
        self.emit("    mov.u32 %r_wc0, %r_wc; mov.u32 %r_wn0, %r_wn;")
        for sh in (1, 2, 4):
            self.emit(f"    shfl.sync.up.b32 %r_tc, %r_wc, {sh}, 0, 0xffffffff; shfl.sync.up.b32 %r_tn, %r_wn, {sh}, 0, 0xffffffff;")
            self.emit(f"    setp.ge.u32 %p_up, %r_lane, {sh}; @%p_up add.u32 %r_wc, %r_wc, %r_tc; @%p_up add.u32 %r_wn, %r_wn, %r_tn;")
        l_n8w = self.lbl("n8w")
        self.emit(f"    @!%p_l8 bra {l_n8w};")
        self.emit("    sub.u32 %r_wce, %r_wc, %r_wc0; sub.u32 %r_wne, %r_wn, %r_wn0;")
        self.emit("    st.shared.u32 [%rd_p1], %r_wce; st.shared.u32 [%rd_p2], %r_wne;")
        self.emit("    setp.eq.u32 %p_l7, %r_lane, 7; @%p_l7 st.global.u32 [%rd_NC], %r_wn;")
        self.emit(f"{l_n8w}:")
        self.emit(f"{l_nw0}:")
        self.emit("    bar.sync 0;")
        self.emit("    mul.wide.u32 %rd_w4, %r_wid, 4;")
        self.emit("    mov.u64 %rd_p1, smem+4096; add.u64 %rd_p1, %rd_p1, %rd_w4; ld.shared.u32 %r_wbc, [%rd_p1];")
        self.emit("    mov.u64 %rd_p2, smem+5120; add.u64 %rd_p2, %rd_p2, %rd_w4; ld.shared.u32 %r_wbn, [%rd_p2];")
        self.emit("    sub.u32 %r_off, %r_pc, %r_cnt; add.u32 %r_off, %r_off, %r_wbc;")
        self.emit("    sub.u32 %r_coff, %r_pn, %r_nc; add.u32 %r_coff, %r_coff, %r_wbn;")

        # If cnt > 0, scatter (m<<3)|slot and emit chunk descriptors!
        l_exit = self.lbl("exit")
        self.emit(f"    setp.eq.u32 %p_z, %r_cnt, 0; @%p_z bra {l_exit};")
        # %r_off and %r_coff already in registers!

        # Write chunk descriptors
        self.emit("    mov.u32 %r_rem, %r_cnt; mov.u32 %r_co, %r_off; mov.u32 %r_ci, %r_coff;")
        l_chl = self.lbl("chloop")
        self.emit(f"{l_chl}:")
        self.emit("    min.u32 %r_take, %r_rem, 16;")
        self.emit("    mul.wide.u32 %rd_co4, %r_ci, 4;")
        self.emit("    add.u64 %rd_p, %rd_CE, %rd_co4; st.global.u32 [%rd_p], %r_e;")
        self.emit("    add.u64 %rd_p, %rd_CO, %rd_co4; st.global.u32 [%rd_p], %r_co;")
        self.emit("    add.u64 %rd_p, %rd_CC, %rd_co4; st.global.u32 [%rd_p], %r_take;")
        self.emit("    add.u32 %r_co, %r_co, %r_take; sub.u32 %r_rem, %r_rem, %r_take; add.u32 %r_ci, %r_ci, 1;")
        self.emit(f"    setp.gt.u32 %p_rm, %r_rem, 0; @%p_rm bra {l_chl};")

        # Scatter SortedMSlot
        self.emit("    mov.u32 %r_pos, %r_off; mov.u32 %r_i, 0; mov.u64 %rd_sp, smem;")
        l_sl = self.lbl("sloop")
        l_sd = self.lbl("sdone")
        self.emit(f"{l_sl}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_i, %r_tot; @%p_d bra {l_sd};")
        self.emit("    ld.shared.u32 %r_v, [%rd_sp]; setp.ne.u32 %p_ne, %r_v, %r_e;")
        l_ns = self.lbl("ns")
        self.emit(f"    @%p_ne bra {l_ns};")
        self.emit("    mul.wide.u32 %rd_po, %r_pos, 4; add.u64 %rd_p, %rd_SMS, %rd_po; st.global.u32 [%rd_p], %r_i;")
        self.emit("    add.u32 %r_pos, %r_pos, 1;")
        self.emit(f"{l_ns}:")
        self.emit("    add.u64 %rd_sp, %rd_sp, 4; add.u32 %r_i, %r_i, 1;")
        self.emit(f"    bra {l_sl};")
        self.emit(f"{l_sd}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 4. EXPERT-DEDUPLICATED NVFP4 MoE W13+SiLU m16n8k16 GEMM!
    #    Grid = (16, max_chunks, 1) (64 N-tiles / 4 warps = 16), Block = 128 threads
    #    SMEM = 4352 B (X[16, 136] f16) + 64 B (mslot[16] u32) = 4416 B!
    # =========================================================================
    def emit_moe_w13_dedup_mma(self, name="moe_w13_dedup_mma"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W13,",       # [256, 128, 16, 32, 4] i32 (gate: nt=0..63, up: nt=64..127)
            "    .param .u64 p_S13,",       # [256, 128, 16, 8, 8] u8 E4M3
            "    .param .u64 p_S2G,",       # [256] f32
            "    .param .u64 p_S2U,",       # [256] f32
            "    .param .u64 p_X,",         # [M, 2048] f16
            "    .param .u64 p_ChunkEid,",
            "    .param .u64 p_ChunkOff,",
            "    .param .u64 p_ChunkCnt,",
            "    .param .u64 p_SortedMS,",
            "    .param .u64 p_NumChunks,",
            "    .param .u64 p_MoEOut,",    # [M, 8, 512] f16
            "    .param .u64 p_ShW, .param .u64 p_ShS, .param .u64 p_ShOut,",
            "    .param .u32 p_M, .param .u32 p_MaxCh",
            ") .maxnreg 72 {",
        ], smem_bytes=4416)

        self.emit("    ld.param.u64 %rd_W13, [p_W13]; ld.param.u64 %rd_S13, [p_S13];")
        self.emit("    ld.param.u64 %rd_S2G, [p_S2G]; ld.param.u64 %rd_S2U, [p_S2U];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_CE, [p_ChunkEid];")
        self.emit("    ld.param.u64 %rd_CO, [p_ChunkOff]; ld.param.u64 %rd_CC, [p_ChunkCnt];")
        self.emit("    ld.param.u64 %rd_SMS, [p_SortedMS]; ld.param.u64 %rd_NC, [p_NumChunks];")
        self.emit("    ld.param.u64 %rd_Out, [p_MoEOut];")

        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_ch, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_exit = self.lbl("exit")
        self.emit("    ld.param.u32 %r_maxch, [p_MaxCh];")
        l_sh13 = self.lbl("sh13")
        self.emit(f"    setp.ge.u32 %p_sh, %r_ch, %r_maxch; @%p_sh bra {l_sh13};")
        self.emit("    ld.global.ca.u32 %r_nch, [%rd_NC];")
        self.emit(f"    setp.ge.u32 %p_oob, %r_ch, %r_nch; @%p_oob bra {l_exit};")

        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    mul.wide.u32 %rd_cho, %r_ch, 4;")
        self.emit("    add.u64 %rd_p, %rd_CE, %rd_cho; ld.global.ca.u32 %r_eid, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_CO, %rd_cho; ld.global.ca.u32 %r_off, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_CC, %rd_cho; ld.global.ca.u32 %r_cnt, [%rd_p];")

        # Cache up to 16 SortedMSlot entries into smem+4352
        l_sms = self.lbl("smsd")
        self.emit(f"    setp.ge.u32 %p_s, %r_tid, %r_cnt; @%p_s bra {l_sms};")
        self.emit("    add.u32 %r_si, %r_off, %r_tid; mul.wide.u32 %rd_so, %r_si, 4;")
        self.emit("    add.u64 %rd_p, %rd_SMS, %rd_so; ld.global.ca.u32 %r_ms, [%rd_p];")
        self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_t4;")
        self.emit("    st.shared.u32 [%rd_sm], %r_ms;")
        self.emit(f"{l_sms}:")
        self.emit("    bar.sync 0;")

        # Weight & scale pointers for gate (up is +524288 W, +65536 S)
        self.emit("    mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    mul.wide.u32 %rd_ew, %r_eid, 1048576; mul.wide.u32 %rd_nw, %r_nt, 8192; mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    add.u64 %rd_wg, %rd_W13, %rd_ew; add.u64 %rd_wg, %rd_wg, %rd_nw; add.u64 %rd_wg, %rd_wg, %rd_lw;")
        # S13[eid, nt, kt, row, slice8]: row 2*tid4 at tid4*16 B, row 2*tid4+1 at +8 B!
        self.emit("    mul.wide.u32 %rd_es, %r_eid, 131072; mul.wide.u32 %rd_ns, %r_nt, 1024; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        self.emit("    add.u64 %rd_sg, %rd_S13, %rd_es; add.u64 %rd_sg, %rd_sg, %rd_ns; add.u64 %rd_sg, %rd_sg, %rd_sco;")

        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t;")
        self.emit("    add.u64 %rd_ar8, %rd_ar0, 2176;")

        self.emit("    mov.f32 %f_g0, 0f00000000; mov.f32 %f_g1, 0f00000000; mov.f32 %f_g2, 0f00000000; mov.f32 %f_g3, 0f00000000;")
        self.emit("    mov.f32 %f_u0, 0f00000000; mov.f32 %f_u1, 0f00000000; mov.f32 %f_u2, 0f00000000; mov.f32 %f_u3, 0f00000000;")
        self.emit("    mov.b32 %r_c16384, 0x74007400; mov.b32 %r_c256, 0x5C005C00;")
        self.emit("    mov.b32 %r_msks, 0x80008000; mov.b32 %r_mskm, 0x0E000E00;")

        # Precompute this thread's gathered X row m_tok for loading smem[16, 136]
        self.emit("    shr.u32 %r_mr, %r_tid, 3; and.b32 %r_mc, %r_tid, 7; shl.b32 %r_mc, %r_mc, 4;")
        self.emit("    setp.lt.u32 %p_mv, %r_mr, %r_cnt;")
        self.emit("    mov.u32 %r_mtok, 0;")
        l_gm = self.lbl("gm")
        self.emit(f"    @!%p_mv bra {l_gm};")
        self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_mro, %r_mr, 4; add.u64 %rd_sm, %rd_sm, %rd_mro;")
        self.emit("    ld.shared.u32 %r_msv, [%rd_sm]; shr.u32 %r_mtok, %r_msv, 3;")
        self.emit(f"{l_gm}:")
        self.emit("    mul.lo.u32 %r_smr, %r_mr, 272; shl.b32 %r_smc, %r_mc, 1; add.u32 %r_smo, %r_smr, %r_smc;")
        self.emit("    mov.u64 %rd_xs, smem; cvt.u64.u32 %rd_smo, %r_smo; add.u64 %rd_xs, %rd_xs, %rd_smo;")

        def emit_nvfp4_mma_block(w_pref, s0a, s0b, s1a, s1b, a0, a1, a2, a3):
            for p in range(4):
                wr = f"%r_{w_pref}{p}"
                sr0 = s0a if p < 2 else s0b
                sr1 = s1a if p < 2 else s1b
                psel = "0x4140" if (p % 2 == 0) else "0x4342"
                # Extract 2 E4M3 scales for row 2*tid4 (slice 2p, 2p+1) and row 2*tid4+1 (slice 2p, 2p+1)
                self.emit(f"    prmt.b32 %r_ts0, {sr0}, 0, {psel}; shl.b32 %r_ts0, %r_ts0, 7; mul.f16x2 %r_ts0, %r_ts0, %r_c256;")
                self.emit(f"    prmt.b32 %r_ts1, {sr1}, 0, {psel}; shl.b32 %r_ts1, %r_ts1, 7; mul.f16x2 %r_ts1, %r_ts1, %r_c256;")
                self.emit("    mov.b32 {%h_s0a, %h_s0b}, %r_ts0; mov.b32 {%h_s1a, %h_s1b}, %r_ts1;")
                self.emit("    cvt.f32.f16 %f_s0a, %h_s0a; cvt.f32.f16 %f_s0b, %h_s0b;")
                self.emit("    cvt.f32.f16 %f_s1a, %h_s1a; cvt.f32.f16 %f_s1b, %h_s1b;")
                # Slice 2*p
                self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p)
                self.emit(f"    shl.b32 %r_t0, {wr}, 12; shl.b32 %r_t1, {wr}, 9; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b0, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b0, %r_b0, %r_c16384;")
                self.emit(f"    shl.b32 %r_t0, {wr}, 8; shl.b32 %r_t1, {wr}, 5; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b1, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b1, %r_b1, %r_c16384;")
                self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
                self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
                self.emit(f"    fma.rn.f32 {a0}, %f_c0, %f_s0a, {a0}; fma.rn.f32 {a1}, %f_c1, %f_s1a, {a1};")
                self.emit(f"    fma.rn.f32 {a2}, %f_c2, %f_s0a, {a2}; fma.rn.f32 {a3}, %f_c3, %f_s1a, {a3};")
                # Slice 2*p+1
                self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p+1)
                self.emit(f"    shl.b32 %r_t0, {wr}, 4; shl.b32 %r_t1, {wr}, 1; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b0, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b0, %r_b0, %r_c16384;")
                self.emit(f"    and.b32 %r_t0, {wr}, %r_msks; shr.u32 %r_t1, {wr}, 3; lop3.b32 %r_b1, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b1, %r_b1, %r_c16384;")
                self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
                self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
                self.emit(f"    fma.rn.f32 {a0}, %f_c0, %f_s0b, {a0}; fma.rn.f32 {a1}, %f_c1, %f_s1b, {a1};")
                self.emit(f"    fma.rn.f32 {a2}, %f_c2, %f_s0b, {a2}; fma.rn.f32 {a3}, %f_c3, %f_s1b, {a3};")

        self.emit("    mov.u32 %r_kt, 0;")
        l_kl = self.lbl("kloop")
        self.emit(f"{l_kl}:")
        # Gather X[mtok, kt*128 + mc .. +15] in two 16-byte loads. CUDA 12.8 spills at 64 registers.
        self.emit("    mov.u32 %r_lx0, 0; mov.u32 %r_lx1, 0; mov.u32 %r_lx2, 0; mov.u32 %r_lx3, 0;")
        l_xsk1 = self.lbl("xsk1"); l_xsk2 = self.lbl("xsk2")
        self.emit("    shl.b32 %r_koff, %r_kt, 7; add.u32 %r_koff, %r_koff, %r_mc;")
        self.emit("    mad.lo.u32 %r_xidx, %r_mtok, 2048, %r_koff; mul.wide.u32 %rd_xo, %r_xidx, 2; add.u64 %rd_xg, %rd_X, %rd_xo;")
        self.emit(f"    @!%p_mv bra {l_xsk1};")
        self.emit("    ld.global.ca.v4.u32 {%r_lx0, %r_lx1, %r_lx2, %r_lx3}, [%rd_xg];")
        self.emit(f"{l_xsk1}:")
        self.emit("    st.shared.v4.u32 [%rd_xs], {%r_lx0, %r_lx1, %r_lx2, %r_lx3};")
        self.emit("    mov.u32 %r_lx0, 0; mov.u32 %r_lx1, 0; mov.u32 %r_lx2, 0; mov.u32 %r_lx3, 0;")
        self.emit(f"    @!%p_mv bra {l_xsk2};")
        self.emit("    ld.global.ca.v4.u32 {%r_lx0, %r_lx1, %r_lx2, %r_lx3}, [%rd_xg+16];")
        self.emit(f"{l_xsk2}:")
        self.emit("    st.shared.v4.u32 [%rd_xs+16], {%r_lx0, %r_lx1, %r_lx2, %r_lx3};")
        self.emit("    bar.sync 0;")

        # Gate (reuse %r_w0..3!)
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wg];")
        self.emit("    ld.global.cs.v2.u32 {%r_s0a, %r_s0b}, [%rd_sg]; ld.global.cs.v2.u32 {%r_s1a, %r_s1b}, [%rd_sg+8];")
        emit_nvfp4_mma_block("w", "%r_s0a", "%r_s0b", "%r_s1a", "%r_s1b", "%f_g0", "%f_g1", "%f_g2", "%f_g3")
        # Up (reuse %r_w0..3!)
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wg+524288];")
        self.emit("    ld.global.cs.v2.u32 {%r_s0a, %r_s0b}, [%rd_sg+65536]; ld.global.cs.v2.u32 {%r_s1a, %r_s1b}, [%rd_sg+65544];")
        emit_nvfp4_mma_block("w", "%r_s0a", "%r_s0b", "%r_s1a", "%r_s1b", "%f_u0", "%f_u1", "%f_u2", "%f_u3")

        self.emit("    bar.sync 0;")
        self.emit("    add.u64 %rd_wg, %rd_wg, 512; add.u64 %rd_sg, %rd_sg, 64; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    setp.lt.u32 %p_kl, %r_kt, 16; @%p_kl bra {l_kl};")

        # Epilogue: s2g, s2u, SiLU(g)*u -> scatter to MoEOut[ms, col0..1] f16!
        self.emit("    mul.wide.u32 %rd_eo, %r_eid, 4;")
        self.emit("    add.u64 %rd_p, %rd_S2G, %rd_eo; ld.global.ca.f32 %f_s2g, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_S2U, %rd_eo; ld.global.ca.f32 %f_s2u, [%rd_p];")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_off, fg0, fg1, fu0, fu1 in ((0, "%f_g0", "%f_g1", "%f_u0", "%f_u1"), (8, "%f_g2", "%f_g3", "%f_u2", "%f_u3")):
            l_sk = self.lbl("osk")
            self.emit(f"    add.u32 %r_lr, %r_gid, {r_off}; setp.ge.u32 %p_oo, %r_lr, %r_cnt; @%p_oo bra {l_sk};")
            self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_lo, %r_lr, 4; add.u64 %rd_sm, %rd_sm, %rd_lo;")
            self.emit("    ld.shared.u32 %r_ms, [%rd_sm];")
            for fg, fu, hdst in ((fg0, fu0, "%h_o0"), (fg1, fu1, "%h_o1")):
                self.emit(f"    mul.f32 %f_gv, {fg}, %f_s2g; mul.f32 %f_uv, {fu}, %f_s2u;")
                self.emit_fast_silu("%f_ac", "%f_gv", "%f_tm")
                self.emit(f"    mul.f32 %f_ac, %f_ac, %f_uv; cvt.rn.f16.f32 {hdst}, %f_ac;")
            self.emit("    mov.b32 %r_o01, {%h_o0, %h_o1};")
            self.emit("    mad.lo.u32 %r_oi, %r_ms, 512, %r_col; mul.wide.u32 %rd_oo, %r_oi, 2;")
            self.emit("    add.u64 %rd_op, %rd_Out, %rd_oo; st.global.u32 [%rd_op], %r_o01;")
            self.emit(f"{l_sk}:")

        self.emit(f"    bra {l_exit};")
        # --- SHARED EXPERT W8 GATE+UP+SILU (ch >= max_ch -> mb = ch - max_ch) ---
        self.emit(f"{l_sh13}:")
        self.emit("    ld.param.u64 %rd_SW, [p_ShW]; ld.param.u64 %rd_SS, [p_ShS]; ld.param.u64 %rd_SO, [p_ShOut]; ld.param.u32 %r_M, [p_M];")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    sub.u32 %r_mb, %r_ch, %r_maxch; shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid; mov.u32 %r_K, 2048;")
        # W8 [128, 16, 32, 8]: gate nt=0..63, up nt+64 (+1048576 B W, +16384 B S); stride per nt = 16384 B W, 256 B S
        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 16384; mul.wide.u32 %rd_lw, %r_lane, 32; add.u64 %rd_wg, %rd_SW, %rd_nw; add.u64 %rd_wg, %rd_wg, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 256; shl.b32 %r_sco, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_sco; add.u64 %rd_sg, %rd_SS, %rd_ns; add.u64 %rd_sg, %rd_sg, %rd_sco;")
        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_g0, 0f00000000; mov.f32 %f_g1, 0f00000000; mov.f32 %f_g2, 0f00000000; mov.f32 %f_g3, 0f00000000;")
        self.emit("    mov.f32 %f_u0, 0f00000000; mov.f32 %f_u1, 0f00000000; mov.f32 %f_u2, 0f00000000; mov.f32 %f_u3, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")
        self.emit("    mov.u32 %r_kt, 0;")
        l_skl = self.lbl("skl")
        self.emit(f"{l_skl}:")
        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")
        for woff, soff, a0, a1, a2, a3 in ((0, 0, "%f_g0", "%f_g1", "%f_g2", "%f_g3"), (1048576, 16384, "%f_u0", "%f_u1", "%f_u2", "%f_u3")):
            self.emit(f"    ld.global.cs.u32 %r_sc01, [%rd_sg+{soff}]; shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_s0a, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_s1a, %r_t1;")
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            for half_w in (0, 16):
                self.emit(f"    ld.global.cs.v4.u32 {{%r_w0,%r_w1,%r_w2,%r_w3}}, [%rd_wg+{woff+half_w}];")
                for s in range(4):
                    self.emit_mma_load_a("%rd_ar0", "%rd_ar8", (half_w // 4) + s)
                    self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150; sub.f16x2 %r_b0, %r_b0, %r_c6480;")
                    self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352; sub.f16x2 %r_b1, %r_b1, %r_c6480;")
                    self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit(f"    fma.rn.f32 {a0}, %f_c0, %f_s0a, {a0}; fma.rn.f32 {a1}, %f_c1, %f_s1a, {a1};")
            self.emit(f"    fma.rn.f32 {a2}, %f_c2, %f_s0a, {a2}; fma.rn.f32 {a3}, %f_c3, %f_s1a, {a3};")
        self.emit("    bar.sync 0; add.u64 %rd_wg, %rd_wg, 1024; add.u64 %rd_sg, %rd_sg, 16; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    setp.lt.u32 %p_skl, %r_kt, 16; @%p_skl bra {l_skl};")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_off, fg0, fg1, fu0, fu1 in ((0, "%f_g0", "%f_g1", "%f_u0", "%f_u1"), (8, "%f_g2", "%f_g3", "%f_u2", "%f_u3")):
            l_so = self.lbl("shos")
            self.emit(f"    add.u32 %r_lr, %r_gid, {r_off}; add.u32 %r_mg, %r_m0, %r_lr; setp.ge.u32 %p_oo, %r_mg, %r_M; @%p_oo bra {l_so};")
            for fg, fu, hdst in ((fg0, fu0, "%h_o0"), (fg1, fu1, "%h_o1")):
                self.emit_fast_silu("%f_ac", fg, "%f_tm")
                self.emit(f"    mul.f32 %f_ac, %f_ac, {fu}; cvt.rn.f16.f32 {hdst}, %f_ac;")
            self.emit("    mov.b32 %r_o01, {%h_o0, %h_o1}; mad.lo.u32 %r_oi, %r_mg, 512, %r_col; mul.wide.u32 %rd_oo, %r_oi, 2;")
            self.emit("    add.u64 %rd_op, %rd_SO, %rd_oo; st.global.u32 [%rd_op], %r_o01;")
            self.emit(f"{l_so}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 5. EXPERT-DEDUPLICATED NVFP4 MoE W2 m16n8k16 GEMM -> red.global.add!
    #    Grid = (64, max_chunks, 1) (256 N-tiles / 4 warps = 64), Block = 128 threads
    # =========================================================================
    def emit_moe_w2_dedup_mma(self, name="moe_w2_dedup_mma"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W2,",        # [256, 256, 4, 32, 4] i32
            "    .param .u64 p_S2,",        # [256, 256, 4, 8, 8] u8 E4M3
            "    .param .u64 p_S2D,",       # [256] f32
            "    .param .u64 p_MoEIn,",     # [M, 8, 512] f16
            "    .param .u64 p_TopW,",      # [M, 8] f32
            "    .param .u64 p_ChunkEid,",
            "    .param .u64 p_ChunkOff,",
            "    .param .u64 p_ChunkCnt,",
            "    .param .u64 p_SortedMS,",
            "    .param .u64 p_NumChunks,",
            "    .param .u64 p_BlockOut,",  # [M, 2048] f32 (pre-zeroed by router_topk!)
            "    .param .u64 p_ShW, .param .u64 p_ShS, .param .u64 p_ShIn, .param .u64 p_ShGate,",
            "    .param .u32 p_M, .param .u32 p_MaxCh",
            ") {",
        ], smem_bytes=4416)

        self.emit("    ld.param.u64 %rd_W2, [p_W2]; ld.param.u64 %rd_S2, [p_S2]; ld.param.u64 %rd_S2D, [p_S2D];")
        self.emit("    ld.param.u64 %rd_X, [p_MoEIn]; ld.param.u64 %rd_TW, [p_TopW];")
        self.emit("    ld.param.u64 %rd_CE, [p_ChunkEid]; ld.param.u64 %rd_CO, [p_ChunkOff];")
        self.emit("    ld.param.u64 %rd_CC, [p_ChunkCnt]; ld.param.u64 %rd_SMS, [p_SortedMS];")
        self.emit("    ld.param.u64 %rd_NC, [p_NumChunks]; ld.param.u64 %rd_Out, [p_BlockOut];")

        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_ch, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_exit = self.lbl("exit")
        self.emit("    ld.param.u32 %r_maxch, [p_MaxCh];")
        l_sh2 = self.lbl("sh2")
        self.emit(f"    setp.ge.u32 %p_sh, %r_ch, %r_maxch; @%p_sh bra {l_sh2};")
        self.emit("    ld.global.ca.u32 %r_nch, [%rd_NC];")
        self.emit(f"    setp.ge.u32 %p_oob, %r_ch, %r_nch; @%p_oob bra {l_exit};")

        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    mul.wide.u32 %rd_cho, %r_ch, 4;")
        self.emit("    add.u64 %rd_p, %rd_CE, %rd_cho; ld.global.ca.u32 %r_eid, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_CO, %rd_cho; ld.global.ca.u32 %r_off, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_CC, %rd_cho; ld.global.ca.u32 %r_cnt, [%rd_p];")

        l_sms = self.lbl("smsd")
        self.emit(f"    setp.ge.u32 %p_s, %r_tid, %r_cnt; @%p_s bra {l_sms};")
        self.emit("    add.u32 %r_si, %r_off, %r_tid; mul.wide.u32 %rd_so, %r_si, 4;")
        self.emit("    add.u64 %rd_p, %rd_SMS, %rd_so; ld.global.ca.u32 %r_ms, [%rd_p];")
        self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_t4;")
        self.emit("    st.shared.u32 [%rd_sm], %r_ms;")
        self.emit(f"{l_sms}:")
        self.emit("    bar.sync 0;")

        self.emit("    mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    mul.wide.u32 %rd_ew, %r_eid, 524288; mul.wide.u32 %rd_nw, %r_nt, 2048; mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    add.u64 %rd_wp, %rd_W2, %rd_ew; add.u64 %rd_wp, %rd_wp, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_es, %r_eid, 65536; mul.wide.u32 %rd_ns, %r_nt, 256; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        self.emit("    add.u64 %rd_sp, %rd_S2, %rd_es; add.u64 %rd_sp, %rd_sp, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t;")
        self.emit("    add.u64 %rd_ar8, %rd_ar0, 2176;")

        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c16384, 0x74007400; mov.b32 %r_c256, 0x5C005C00;")
        self.emit("    mov.b32 %r_msks, 0x80008000; mov.b32 %r_mskm, 0x0E000E00;")

        self.emit("    shr.u32 %r_mr, %r_tid, 3; and.b32 %r_mc, %r_tid, 7; shl.b32 %r_mc, %r_mc, 4;")
        self.emit("    setp.lt.u32 %p_mv, %r_mr, %r_cnt;")
        self.emit("    mov.u32 %r_msidx, 0;")
        l_gm = self.lbl("gm")
        self.emit(f"    @!%p_mv bra {l_gm};")
        self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_mro, %r_mr, 4; add.u64 %rd_sm, %rd_sm, %rd_mro;")
        self.emit("    ld.shared.u32 %r_msidx, [%rd_sm];")
        self.emit(f"{l_gm}:")
        self.emit("    mul.lo.u32 %r_smr, %r_mr, 272; shl.b32 %r_smc, %r_mc, 1; add.u32 %r_smo, %r_smr, %r_smc;")
        self.emit("    mov.u64 %rd_xs, smem; cvt.u64.u32 %rd_smo, %r_smo; add.u64 %rd_xs, %rd_xs, %rd_smo;")

        self.emit("    mov.u32 %r_kt, 0;")
        l_kl = self.lbl("kloop")
        self.emit(f"{l_kl}:")
        self.emit("    mov.u32 %r_lx0, 0; mov.u32 %r_lx1, 0; mov.u32 %r_lx2, 0; mov.u32 %r_lx3, 0;")
        self.emit("    mov.u32 %r_lx4, 0; mov.u32 %r_lx5, 0; mov.u32 %r_lx6, 0; mov.u32 %r_lx7, 0;")
        l_xsk = self.lbl("xsk")
        self.emit(f"    @!%p_mv bra {l_xsk};")
        self.emit("    shl.b32 %r_koff, %r_kt, 7; add.u32 %r_koff, %r_koff, %r_mc;")
        self.emit("    mad.lo.u32 %r_xidx, %r_msidx, 512, %r_koff; mul.wide.u32 %rd_xo, %r_xidx, 2; add.u64 %rd_xg, %rd_X, %rd_xo;")
        self.emit("    ld.global.ca.v4.u32 {%r_lx0, %r_lx1, %r_lx2, %r_lx3}, [%rd_xg];")
        self.emit("    ld.global.ca.v4.u32 {%r_lx4, %r_lx5, %r_lx6, %r_lx7}, [%rd_xg+16];")
        self.emit(f"{l_xsk}:")
        self.emit("    st.shared.v4.u32 [%rd_xs], {%r_lx0, %r_lx1, %r_lx2, %r_lx3};")
        self.emit("    st.shared.v4.u32 [%rd_xs+16], {%r_lx4, %r_lx5, %r_lx6, %r_lx7};")
        self.emit("    bar.sync 0;")

        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v2.u32 {%r_s0a, %r_s0b}, [%rd_sp]; ld.global.cs.v2.u32 {%r_s1a, %r_s1b}, [%rd_sp+8];")
        for p in range(4):
            wr = f"%r_w{p}"
            sr0 = "%r_s0a" if p < 2 else "%r_s0b"
            sr1 = "%r_s1a" if p < 2 else "%r_s1b"
            psel = "0x4140" if (p % 2 == 0) else "0x4342"
            self.emit(f"    prmt.b32 %r_ts0, {sr0}, 0, {psel}; shl.b32 %r_ts0, %r_ts0, 7; mul.f16x2 %r_ts0, %r_ts0, %r_c256;")
            self.emit(f"    prmt.b32 %r_ts1, {sr1}, 0, {psel}; shl.b32 %r_ts1, %r_ts1, 7; mul.f16x2 %r_ts1, %r_ts1, %r_c256;")
            self.emit("    mov.b32 {%h_s0a, %h_s0b}, %r_ts0; mov.b32 {%h_s1a, %h_s1b}, %r_ts1;")
            self.emit("    cvt.f32.f16 %f_s0a, %h_s0a; cvt.f32.f16 %f_s0b, %h_s0b;")
            self.emit("    cvt.f32.f16 %f_s1a, %h_s1a; cvt.f32.f16 %f_s1b, %h_s1b;")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p)
            self.emit(f"    shl.b32 %r_t0, {wr}, 12; shl.b32 %r_t1, {wr}, 9; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b0, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b0, %r_b0, %r_c16384;")
            self.emit(f"    shl.b32 %r_t0, {wr}, 8; shl.b32 %r_t1, {wr}, 5; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b1, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b1, %r_b1, %r_c16384;")
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_s0a, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_s1a, %f_acc1;")
            self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_s0a, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_s1a, %f_acc3;")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p+1)
            self.emit(f"    shl.b32 %r_t0, {wr}, 4; shl.b32 %r_t1, {wr}, 1; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b0, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b0, %r_b0, %r_c16384;")
            self.emit(f"    and.b32 %r_t0, {wr}, %r_msks; shr.u32 %r_t1, {wr}, 3; lop3.b32 %r_b1, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b1, %r_b1, %r_c16384;")
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_s0b, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_s1b, %f_acc1;")
            self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_s0b, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_s1b, %f_acc3;")

        self.emit("    bar.sync 0;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    setp.lt.u32 %p_kl, %r_kt, 4; @%p_kl bra {l_kl};")

        # Epilogue: multiply by topk_w[ms] * s2d[eid], red.global.add.f32 into BlockOut[m, col0..1]!
        self.emit("    mul.wide.u32 %rd_eo, %r_eid, 4; add.u64 %rd_p, %rd_S2D, %rd_eo; ld.global.ca.f32 %f_s2d, [%rd_p];")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_off, f0, f1 in ((0, "%f_acc0", "%f_acc1"), (8, "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("osk")
            self.emit(f"    add.u32 %r_lr, %r_gid, {r_off}; setp.ge.u32 %p_oo, %r_lr, %r_cnt; @%p_oo bra {l_sk};")
            self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_lo, %r_lr, 4; add.u64 %rd_sm, %rd_sm, %rd_lo;")
            self.emit("    ld.shared.u32 %r_ms, [%rd_sm];")
            self.emit("    mul.wide.u32 %rd_twp, %r_ms, 4; add.u64 %rd_twp, %rd_TW, %rd_twp; ld.global.ca.f32 %f_tw, [%rd_twp];")
            self.emit("    mul.f32 %f_eff, %f_tw, %f_s2d;")
            self.emit(f"    mul.f32 %f_v0, {f0}, %f_eff; mul.f32 %f_v1, {f1}, %f_eff;")
            self.emit("    shr.u32 %r_m, %r_ms, 3; mad.lo.u32 %r_oi, %r_m, 2048, %r_col; mul.wide.u32 %rd_oo, %r_oi, 4;")
            self.emit("    add.u64 %rd_op, %rd_Out, %rd_oo;")
            self.emit("    red.global.add.f32 [%rd_op], %f_v0; red.global.add.f32 [%rd_op+4], %f_v1;")
            self.emit(f"{l_sk}:")

        self.emit(f"    bra {l_exit};")
        # --- SHARED EXPERT W8 DOWN * ShGate -> red.global.add into BlockOut! ---
        self.emit(f"{l_sh2}:")
        self.emit("    ld.param.u64 %rd_SW, [p_ShW]; ld.param.u64 %rd_SS, [p_ShS]; ld.param.u64 %rd_SI, [p_ShIn]; ld.param.u64 %rd_SG, [p_ShGate]; ld.param.u32 %r_M, [p_M];")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    sub.u32 %r_mb, %r_ch, %r_maxch; shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid; mov.u32 %r_K, 512;")
        # W8 [256, 4, 32, 8]: stride per nt = 4096 B W, 64 B S
        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 4096; mul.wide.u32 %rd_lw, %r_lane, 32; add.u64 %rd_wp, %rd_SW, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 64; shl.b32 %r_sco, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_sco; add.u64 %rd_sp, %rd_SS, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")
        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")
        self.emit("    mov.u32 %r_kt, 0;")
        l_skl2 = self.lbl("skl2")
        self.emit(f"{l_skl2}:")
        self.emit_load_x_tile_16x128("%rd_SI", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")
        self.emit("    ld.global.cs.u32 %r_sc01, [%rd_sp]; shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_s0a, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_s1a, %r_t1;")
        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
        for half_w in (0, 16):
            self.emit(f"    ld.global.cs.v4.u32 {{%r_w0,%r_w1,%r_w2,%r_w3}}, [%rd_wp+{half_w}];")
            for s in range(4):
                self.emit_mma_load_a("%rd_ar0", "%rd_ar8", (half_w // 4) + s)
                self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150; sub.f16x2 %r_b0, %r_b0, %r_c6480;")
                self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352; sub.f16x2 %r_b1, %r_b1, %r_c6480;")
                self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_s0a, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_s1a, %f_acc1;")
        self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_s0a, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_s1a, %f_acc3;")
        self.emit("    bar.sync 0; add.u64 %rd_wp, %rd_wp, 1024; add.u64 %rd_sp, %rd_sp, 16; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    setp.lt.u32 %p_skl, %r_kt, 4; @%p_skl bra {l_skl2};")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_off, f0, f1 in ((0, "%f_acc0", "%f_acc1"), (8, "%f_acc2", "%f_acc3")):
            l_so = self.lbl("sh2o")
            self.emit(f"    add.u32 %r_lr, %r_gid, {r_off}; add.u32 %r_mg, %r_m0, %r_lr; setp.ge.u32 %p_oo, %r_mg, %r_M; @%p_oo bra {l_so};")
            self.emit("    mul.wide.u32 %rd_sgo, %r_mg, 4; add.u64 %rd_sgp, %rd_SG, %rd_sgo; ld.global.ca.f32 %f_sg, [%rd_sgp];")
            self.emit(f"    mul.f32 %f_v0, {f0}, %f_sg; mul.f32 %f_v1, {f1}, %f_sg;")
            self.emit("    mad.lo.u32 %r_oi, %r_mg, 2048, %r_col; mul.wide.u32 %rd_oo, %r_oi, 4; add.u64 %rd_op, %rd_Out, %rd_oo;")
            self.emit("    red.global.add.f32 [%rd_op], %f_v0; red.global.add.f32 [%rd_op+4], %f_v1;")
            self.emit(f"{l_so}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 5b. DETERMINISTIC MoE W2 -> 9 ORDERED FP32 SLOTS (ZERO ATOMICS!)
    #     Routed (m, slot) -> Slots_f32[(m * 9 + slot) * 2048 + h]
    #     Shared (m)       -> Slots_f32[(m * 9 + 8) * 2048 + h]
    #     Grid = (64, max_chunks + ceil(M/16), 1), Block = 128 threads.
    # =========================================================================
    def emit_moe_w2_dedup_mma_slots(self, name="moe_w2_dedup_mma_slots"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W2, .param .u64 p_S2, .param .u64 p_T2,",
            "    .param .u64 p_ShW, .param .u64 p_ShS,",
            "    .param .u64 p_Inter, .param .u64 p_ShInter,",
            "    .param .u64 p_ChunkEid, .param .u64 p_ChunkOff, .param .u64 p_ChunkCnt,",
            "    .param .u64 p_SortedMS, .param .u64 p_NumChunks,",
            "    .param .u64 p_TopkW, .param .u64 p_ShGate, .param .u64 p_Slots,",
            "    .param .u32 p_M, .param .u32 p_MaxCh",
            ") {",
        ], smem_bytes=4416)
        self.emit("    ld.param.u64 %rd_W2, [p_W2]; ld.param.u64 %rd_S2, [p_S2]; ld.param.u64 %rd_S2D, [p_T2];")
        self.emit("    ld.param.u64 %rd_X, [p_Inter]; ld.param.u64 %rd_TW, [p_TopkW];")
        self.emit("    ld.param.u64 %rd_CE, [p_ChunkEid]; ld.param.u64 %rd_CO, [p_ChunkOff];")
        self.emit("    ld.param.u64 %rd_CC, [p_ChunkCnt]; ld.param.u64 %rd_SMS, [p_SortedMS];")
        self.emit("    ld.param.u64 %rd_NC, [p_NumChunks]; ld.param.u64 %rd_Out, [p_Slots];")

        self.emit("    mov.u32 %r_nb, %ctaid.x; mov.u32 %r_ch, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_exit = self.lbl("exit")
        self.emit("    ld.param.u32 %r_maxch, [p_MaxCh];")
        l_sh2 = self.lbl("sh2")
        self.emit(f"    setp.ge.u32 %p_sh, %r_ch, %r_maxch; @%p_sh bra {l_sh2};")
        self.emit("    ld.global.ca.u32 %r_nch, [%rd_NC];")
        self.emit(f"    setp.ge.u32 %p_oob, %r_ch, %r_nch; @%p_oob bra {l_exit};")

        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    mul.wide.u32 %rd_cho, %r_ch, 4;")
        self.emit("    add.u64 %rd_p, %rd_CE, %rd_cho; ld.global.ca.u32 %r_eid, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_CO, %rd_cho; ld.global.ca.u32 %r_off, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_CC, %rd_cho; ld.global.ca.u32 %r_cnt, [%rd_p];")

        l_sms = self.lbl("smsd")
        self.emit(f"    setp.ge.u32 %p_s, %r_tid, %r_cnt; @%p_s bra {l_sms};")
        self.emit("    add.u32 %r_si, %r_off, %r_tid; mul.wide.u32 %rd_so, %r_si, 4;")
        self.emit("    add.u64 %rd_p, %rd_SMS, %rd_so; ld.global.ca.u32 %r_ms, [%rd_p];")
        self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_t4;")
        self.emit("    st.shared.u32 [%rd_sm], %r_ms;")
        self.emit(f"{l_sms}:")
        self.emit("    bar.sync 0;")

        self.emit("    mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        self.emit("    mul.wide.u32 %rd_ew, %r_eid, 524288; mul.wide.u32 %rd_nw, %r_nt, 2048; mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    add.u64 %rd_wp, %rd_W2, %rd_ew; add.u64 %rd_wp, %rd_wp, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_es, %r_eid, 65536; mul.wide.u32 %rd_ns, %r_nt, 256; shl.b32 %r_sco, %r_tid4, 4; cvt.u64.u32 %rd_sco, %r_sco;")
        self.emit("    add.u64 %rd_sp, %rd_S2, %rd_es; add.u64 %rd_sp, %rd_sp, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")

        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")

        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c16384, 0x74007400; mov.b32 %r_c256, 0x5C005C00;")
        self.emit("    mov.b32 %r_msks, 0x80008000; mov.b32 %r_mskm, 0x0E000E00;")

        self.emit("    shr.u32 %r_mr, %r_tid, 3; and.b32 %r_mc, %r_tid, 7; shl.b32 %r_mc, %r_mc, 4;")
        self.emit("    setp.lt.u32 %p_mv, %r_mr, %r_cnt; mov.u32 %r_msidx, 0;")
        l_gm = self.lbl("gm")
        self.emit(f"    @!%p_mv bra {l_gm};")
        self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_mro, %r_mr, 4; add.u64 %rd_sm, %rd_sm, %rd_mro;")
        self.emit("    ld.shared.u32 %r_msidx, [%rd_sm];")
        self.emit(f"{l_gm}:")
        self.emit("    mul.lo.u32 %r_smr, %r_mr, 272; shl.b32 %r_smc, %r_mc, 1; add.u32 %r_smo, %r_smr, %r_smc;")
        self.emit("    mov.u64 %rd_xs, smem; cvt.u64.u32 %rd_smo, %r_smo; add.u64 %rd_xs, %rd_xs, %rd_smo;")

        self.emit("    mov.u32 %r_kt, 0;")
        l_kl = self.lbl("kloop")
        self.emit(f"{l_kl}:")
        self.emit("    mov.u32 %r_lx0, 0; mov.u32 %r_lx1, 0; mov.u32 %r_lx2, 0; mov.u32 %r_lx3, 0;")
        self.emit("    mov.u32 %r_lx4, 0; mov.u32 %r_lx5, 0; mov.u32 %r_lx6, 0; mov.u32 %r_lx7, 0;")
        l_xsk = self.lbl("xsk")
        self.emit(f"    @!%p_mv bra {l_xsk};")
        self.emit("    shl.b32 %r_koff, %r_kt, 7; add.u32 %r_koff, %r_koff, %r_mc;")
        self.emit("    mad.lo.u32 %r_xidx, %r_msidx, 512, %r_koff; mul.wide.u32 %rd_xo, %r_xidx, 2; add.u64 %rd_xg, %rd_X, %rd_xo;")
        self.emit("    ld.global.ca.v4.u32 {%r_lx0, %r_lx1, %r_lx2, %r_lx3}, [%rd_xg];")
        self.emit("    ld.global.ca.v4.u32 {%r_lx4, %r_lx5, %r_lx6, %r_lx7}, [%rd_xg+16];")
        self.emit(f"{l_xsk}:")
        self.emit("    st.shared.v4.u32 [%rd_xs], {%r_lx0, %r_lx1, %r_lx2, %r_lx3};")
        self.emit("    st.shared.v4.u32 [%rd_xs+16], {%r_lx4, %r_lx5, %r_lx6, %r_lx7};")
        self.emit("    bar.sync 0;")

        self.emit("    ld.global.ca.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.ca.v2.u32 {%r_s0a, %r_s0b}, [%rd_sp]; ld.global.ca.v2.u32 {%r_s1a, %r_s1b}, [%rd_sp+8];")
        for p in range(4):
            wr = f"%r_w{p}"
            sr0 = "%r_s0a" if p < 2 else "%r_s0b"
            sr1 = "%r_s1a" if p < 2 else "%r_s1b"
            psel = "0x4140" if (p % 2 == 0) else "0x4342"
            self.emit(f"    prmt.b32 %r_ts0, {sr0}, 0, {psel}; shl.b32 %r_ts0, %r_ts0, 7; mul.f16x2 %r_ts0, %r_ts0, %r_c256;")
            self.emit(f"    prmt.b32 %r_ts1, {sr1}, 0, {psel}; shl.b32 %r_ts1, %r_ts1, 7; mul.f16x2 %r_ts1, %r_ts1, %r_c256;")
            self.emit("    mov.b32 {%h_s0a, %h_s0b}, %r_ts0; mov.b32 {%h_s1a, %h_s1b}, %r_ts1;")
            self.emit("    cvt.f32.f16 %f_s0a, %h_s0a; cvt.f32.f16 %f_s0b, %h_s0b;")
            self.emit("    cvt.f32.f16 %f_s1a, %h_s1a; cvt.f32.f16 %f_s1b, %h_s1b;")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p)
            self.emit(f"    shl.b32 %r_t0, {wr}, 12; shl.b32 %r_t1, {wr}, 9; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b0, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b0, %r_b0, %r_c16384;")
            self.emit(f"    shl.b32 %r_t0, {wr}, 8; shl.b32 %r_t1, {wr}, 5; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b1, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b1, %r_b1, %r_c16384;")
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_s0a, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_s1a, %f_acc1;")
            self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_s0a, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_s1a, %f_acc3;")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p+1)
            self.emit(f"    shl.b32 %r_t0, {wr}, 4; shl.b32 %r_t1, {wr}, 1; and.b32 %r_t0, %r_t0, %r_msks; lop3.b32 %r_b0, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b0, %r_b0, %r_c16384;")
            self.emit(f"    and.b32 %r_t0, {wr}, %r_msks; shr.u32 %r_t1, {wr}, 3; lop3.b32 %r_b1, %r_t1, %r_mskm, %r_t0, 0xEA; mul.f16x2 %r_b1, %r_b1, %r_c16384;")
            self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_s0b, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_s1b, %f_acc1;")
            self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_s0b, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_s1b, %f_acc3;")

        self.emit("    bar.sync 0;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 64; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    setp.lt.u32 %p_kl, %r_kt, 4; @%p_kl bra {l_kl};")

        # Routed epilogue: Slots_f32[(m * 9 + slot) * 2048 + col0..1]
        self.emit("    mul.wide.u32 %rd_eo, %r_eid, 4; add.u64 %rd_p, %rd_S2D, %rd_eo; ld.global.ca.f32 %f_s2d, [%rd_p];")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_off, f0, f1 in ((0, "%f_acc0", "%f_acc1"), (8, "%f_acc2", "%f_acc3")):
            l_sk = self.lbl("osk")
            self.emit(f"    add.u32 %r_lr, %r_gid, {r_off}; setp.ge.u32 %p_oo, %r_lr, %r_cnt; @%p_oo bra {l_sk};")
            self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_lo, %r_lr, 4; add.u64 %rd_sm, %rd_sm, %rd_lo;")
            self.emit("    ld.shared.u32 %r_ms, [%rd_sm];")
            self.emit("    mul.wide.u32 %rd_twp, %r_ms, 4; add.u64 %rd_twp, %rd_TW, %rd_twp; ld.global.ca.f32 %f_tw, [%rd_twp];")
            self.emit("    mul.f32 %f_eff, %f_tw, %f_s2d;")
            self.emit(f"    mul.f32 %f_v0, {f0}, %f_eff; mul.f32 %f_v1, {f1}, %f_eff;")
            self.emit("    shr.u32 %r_m, %r_ms, 3; and.b32 %r_sl, %r_ms, 7; mad.lo.u32 %r_sr, %r_m, 9, %r_sl;")
            self.emit("    mul.wide.u32 %rd_oo, %r_sr, 8192; mul.wide.u32 %rd_co, %r_col, 4; add.u64 %rd_op, %rd_Out, %rd_oo; add.u64 %rd_op, %rd_op, %rd_co;")
            self.emit("    st.global.v2.f32 [%rd_op], {%f_v0, %f_v1};")
            self.emit(f"{l_sk}:")

        self.emit(f"    bra {l_exit};")
        # Shared expert W8 down * ShGate -> Slots_f32[(m * 9 + 8) * 2048 + col0..1]
        self.emit(f"{l_sh2}:")
        self.emit("    ld.param.u64 %rd_SW, [p_ShW]; ld.param.u64 %rd_SS, [p_ShS]; ld.param.u64 %rd_SI, [p_ShInter]; ld.param.u64 %rd_SG, [p_ShGate]; ld.param.u32 %r_M, [p_M];")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    sub.u32 %r_mb, %r_ch, %r_maxch; shl.b32 %r_m0, %r_mb, 4; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid; mov.u32 %r_K, 512;")
        self.emit(f"    setp.ge.u32 %p_moob, %r_m0, %r_M; @%p_moob bra {l_exit};")
        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 4096; mul.wide.u32 %rd_lw, %r_lane, 32; add.u64 %rd_wp, %rd_SW, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 64; shl.b32 %r_sco, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_sco; add.u64 %rd_sp, %rd_SS, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")
        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")
        self.emit("    mov.u32 %r_kt, 0;")
        l_skl2 = self.lbl("skl2")
        self.emit(f"{l_skl2}:")
        self.emit_load_x_tile_16x128("%rd_SI", "%r_m0", "%r_M", "%r_kt", "%r_K")
        self.emit("    bar.sync 0;")
        self.emit("    ld.global.cs.u32 %r_sc01, [%rd_sp]; shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_s0a, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_s1a, %r_t1;")
        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
        for half_w in (0, 16):
            self.emit(f"    ld.global.cs.v4.u32 {{%r_w0,%r_w1,%r_w2,%r_w3}}, [%rd_wp+{half_w}];")
            for s in range(4):
                self.emit_mma_load_a("%rd_ar0", "%rd_ar8", (half_w // 4) + s)
                self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150; sub.f16x2 %r_b0, %r_b0, %r_c6480;")
                self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352; sub.f16x2 %r_b1, %r_b1, %r_c6480;")
                self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_s0a, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_s1a, %f_acc1;")
        self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_s0a, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_s1a, %f_acc3;")
        self.emit("    bar.sync 0; add.u64 %rd_wp, %rd_wp, 1024; add.u64 %rd_sp, %rd_sp, 16; add.u32 %r_kt, %r_kt, 1;")
        self.emit(f"    setp.lt.u32 %p_skl, %r_kt, 4; @%p_skl bra {l_skl2};")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2;")
        for r_off, f0, f1 in ((0, "%f_acc0", "%f_acc1"), (8, "%f_acc2", "%f_acc3")):
            l_so = self.lbl("sh2o")
            self.emit(f"    add.u32 %r_lr, %r_gid, {r_off}; add.u32 %r_mg, %r_m0, %r_lr; setp.ge.u32 %p_oo, %r_mg, %r_M; @%p_oo bra {l_so};")
            self.emit("    mul.wide.u32 %rd_sgo, %r_mg, 4; add.u64 %rd_sgp, %rd_SG, %rd_sgo; ld.global.ca.f32 %f_sg, [%rd_sgp];")
            self.emit(f"    mul.f32 %f_v0, {f0}, %f_sg; mul.f32 %f_v1, {f1}, %f_sg;")
            self.emit("    mad.lo.u32 %r_sr, %r_mg, 9, 8; mul.wide.u32 %rd_oo, %r_sr, 8192; mul.wide.u32 %rd_co, %r_col, 4;")
            self.emit("    add.u64 %rd_op, %rd_Out, %rd_oo; add.u64 %rd_op, %rd_op, %rd_co; st.global.v2.f32 [%rd_op], {%f_v0, %f_v1};")
            self.emit(f"{l_so}:")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 5c. ORDERED DETERMINISTIC 9-SLOT MoE REDUCTION (s = 0..8, add.rn.f32)
    #     Grid = (M * 8, 1, 1), Block = 256 threads.
    # =========================================================================
    def emit_moe_reduce_slots9_f32(self, name="moe_reduce_slots9_f32"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_Slots, .param .u64 p_Out, .param .u32 p_M",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_S, [p_Slots]; ld.param.u64 %rd_O, [p_Out]; ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_m, %r_bx, 3; and.b32 %r_hb, %r_bx, 7; mad.lo.u32 %r_h, %r_hb, 256, %r_tid;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_o, %r_m, %r_M; @%p_o bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_ms, %r_m, 73728; mul.wide.u32 %rd_ho, %r_h, 4;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_ms; add.u64 %rd_sp, %rd_sp, %rd_ho;")
        self.emit("    ld.global.cs.f32 %f_sum, [%rd_sp];")
        for s in range(1, 9):
            self.emit(f"    ld.global.cs.f32 %f_v, [%rd_sp+{s*8192}]; add.rn.f32 %f_sum, %f_sum, %f_v;")
        self.emit("    mul.wide.u32 %rd_mo, %r_m, 8192; add.u64 %rd_op, %rd_O, %rd_mo; add.u64 %rd_op, %rd_op, %rd_ho;")
        self.emit("    st.global.f32 [%rd_op], %f_sum;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 6. BATCHED EXACT 4+4 LM HEAD PREP + SCREEN (m16n8k16!) + PARALLEL RESCORE!
    # =========================================================================
    def emit_lm_head_batch(self):
        # 6a. lm_head_prep_batch: Grid=(M, 1, 1), Block=256
        self.begin_kernel([
            ".visible .entry lm_head_prep_batch(",
            "    .param .u64 p_X,",       # [M, 2048] f16
            "    .param .u64 p_SumX,",    # [M, 16] f32
            "    .param .u64 p_HNorm,",   # [M] f32
            "    .param .u64 p_BestKey,", # [M] u64
            "    .param .u64 p_TileMask", # [31040] u8 (zeroed by m==0!)
            ") {",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_SX, [p_SumX]; ld.param.u64 %rd_HN, [p_HNorm];")
        self.emit("    ld.param.u64 %rd_BK, [p_BestKey]; ld.param.u64 %rd_TM, [p_TileMask];")
        self.emit("    mov.u32 %r_m, %ctaid.x; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    mul.wide.u32 %rd_mo, %r_m, 4096; mul.wide.u32 %rd_to, %r_tid, 16;")
        self.emit("    add.u64 %rd_xp, %rd_X, %rd_mo; add.u64 %rd_xp, %rd_xp, %rd_to;")
        self.emit("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_xp];")
        self.emit("    mov.f32 %f_s, 0f00000000; mov.f32 %f_sq, 0f00000000;")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_a, %h_b}}, %r_x{k}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            self.emit("    add.f32 %f_s, %f_s, %f_a; add.f32 %f_s, %f_s, %f_b;")
            self.emit("    fma.rn.f32 %f_sq, %f_a, %f_a, %f_sq; fma.rn.f32 %f_sq, %f_b, %f_b, %f_sq;")
        # Each half-warp (16 threads x 8 elems = 128 elems!) reduces sum_x for one K=128 group!
        for off in (8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_t, %f_s, {off}, 31, 0xffffffff; add.f32 %f_s, %f_s, %f_t;")
        self.emit("    and.b32 %r_h16, %r_tid, 15; setp.eq.u32 %p_h0, %r_h16, 0;")
        l_nsx = self.lbl("nsx")
        self.emit(f"    @!%p_h0 bra {l_nsx};")
        self.emit("    shr.u32 %r_grp, %r_tid, 4; mad.lo.u32 %r_gi, %r_m, 16, %r_grp; mul.wide.u32 %rd_go, %r_gi, 4;")
        self.emit("    add.u64 %rd_p, %rd_SX, %rd_go; st.global.f32 [%rd_p], %f_s;")
        self.emit(f"{l_nsx}:")
        # Full CTA reduce sq -> hnorm
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_t, %f_sq, {off}, 31, 0xffffffff; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_nw = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {l_nw};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_sq;")
        self.emit(f"{l_nw}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
        l_ex = self.lbl("ex")
        self.emit(f"    @!%p_t0 bra {l_ex};")
        self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_sq, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    sqrt.approx.f32 %f_hn, %f_sq;")
        self.emit("    mul.wide.u32 %rd_m4, %r_m, 4; mul.wide.u32 %rd_m8, %r_m, 8;")
        self.emit("    add.u64 %rd_p, %rd_HN, %rd_m4; st.global.f32 [%rd_p], %f_hn;")
        self.emit("    add.u64 %rd_p, %rd_BK, %rd_m8; st.global.u64 [%rd_p], 0;")
        self.emit(f"{l_ex}:")
        # If m == 0, all 256 threads cooperatively zero 7760 u32s of TileMask (31040 bytes)!
        l_nzt = self.lbl("nztm"); l_ztl = self.lbl("ztl")
        self.emit(f"    setp.ne.u32 %p_nm0, %r_m, 0; @%p_nm0 bra {l_nzt};")
        self.emit("    mov.u32 %r_zi, %r_tid;")
        self.emit(f"{l_ztl}:")
        self.emit(f"    setp.ge.u32 %p_zd, %r_zi, 7760; @%p_zd bra {l_nzt};")
        self.emit("    mul.wide.u32 %rd_zo, %r_zi, 4; add.u64 %rd_zp, %rd_TM, %rd_zo; st.global.u32 [%rd_zp], 0;")
        self.emit("    add.u32 %r_zi, %r_zi, 256;")
        self.emit(f"    bra {l_ztl};")
        self.emit(f"{l_nzt}:")
        self.emit("    ret;")
        self.end_kernel()

        # 6b. GRID-STRIDED lm_head_screen_mma: Grid=(328, ceil(M/16), 1), Block=128 threads (4 warps)
        #     Reads 254 MB hi4 ONCE per 16 tokens with ONLY 1 warp-reduced atomic per CTA per row (95x less contention!)
        self.begin_kernel([
            ".visible .entry lm_head_screen_mma(",
            "    .param .u64 p_Hi4, .param .u64 p_S, .param .u64 p_X, .param .u64 p_SumX,",
            "    .param .u64 p_Approx, .param .u64 p_BestKey, .param .u32 p_M, .param .u32 p_NT",
            ") {",
        ], smem_bytes=4416)
        self.emit("    ld.param.u64 %rd_H4, [p_Hi4]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_SX, [p_SumX];")
        self.emit("    ld.param.u64 %rd_Ap, [p_Approx]; ld.param.u64 %rd_BK, [p_BestKey];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        self.emit("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_mb, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mov.u32 %r_K, 2048;")
        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 16; shl.b32 %r_sco, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_sco;")
        self.emit("    mov.b32 %r_msk, 0x000F000F; mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.f32 %f_bv0, 0fFF7FFFFF; mov.u32 %r_bi0, 0xFFFFFFFF; mov.f32 %f_bv1, 0fFF7FFFFF; mov.u32 %r_bi1, 0xFFFFFFFF;")
        self.emit("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        self.emit("    setp.lt.u32 %p_r0ok, %r_row0, %r_M; setp.lt.u32 %p_r1ok, %r_row1, %r_M;")

        self.emit("    shl.b32 %r_nb, %r_cta, 2;")
        l_tl = self.lbl("tloop"); l_td = self.lbl("tdone")
        self.emit(f"{l_tl}:")
        self.emit(f"    setp.ge.u32 %p_td, %r_nb, %r_NT; @%p_td bra {l_td};")
        self.emit("    add.u32 %r_nt, %r_nb, %r_wid; setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 8192; add.u64 %rd_wp, %rd_H4, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 256; add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")

        self.emit("    mov.u32 %r_kt, 0;")
        l_kl = self.lbl("kloop")
        self.emit(f"{l_kl}:")
        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        l_sxsk = self.lbl("sxsk")
        self.emit(f"    setp.ge.u32 %p_s, %r_tid, 16; @%p_s bra {l_sxsk};")
        self.emit("    add.u32 %r_mg, %r_m0, %r_tid; setp.ge.u32 %p_mo, %r_mg, %r_M; mov.f32 %f_sv, 0f00000000;")
        l_sxo = self.lbl("sxo")
        self.emit(f"    @%p_mo bra {l_sxo};")
        self.emit("    mad.lo.u32 %r_si, %r_mg, 16, %r_kt; mul.wide.u32 %rd_so, %r_si, 4; add.u64 %rd_p, %rd_SX, %rd_so; ld.global.ca.f32 %f_sv, [%rd_p];")
        self.emit(f"{l_sxo}:")
        self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_t4; st.shared.f32 [%rd_sm], %f_sv;")
        self.emit(f"{l_sxsk}:")
        self.emit("    bar.sync 0;")

        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.u32 %r_sc01, [%rd_sp];")
        self.emit("    shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_sc0, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
        for p in range(4):
            wr = f"%r_w{p}"
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p)
            self.emit(f"    lop3.b32 %r_b0, {wr}, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6400;")
            self.emit(f"    shr.u32 %r_t, {wr}, 4; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p+1)
            self.emit(f"    shr.u32 %r_t, {wr}, 8; lop3.b32 %r_b0, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6400;")
            self.emit(f"    shr.u32 %r_t, {wr}, 12; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self.emit("    mov.u64 %rd_sx0, smem+4352; mul.wide.u32 %rd_g4, %r_gid, 4; add.u64 %rd_sx0, %rd_sx0, %rd_g4;")
        self.emit("    ld.shared.f32 %f_sx0, [%rd_sx0]; ld.shared.f32 %f_sx1, [%rd_sx0+32];")
        self.emit("    mul.f32 %f_b0, %f_sx0, 0fC2F10000; mul.f32 %f_b1, %f_sx1, 0fC2F10000;")
        self.emit("    fma.rn.f32 %f_c0, %f_c0, 0f41800000, %f_b0; fma.rn.f32 %f_c1, %f_c1, 0f41800000, %f_b0;")
        self.emit("    fma.rn.f32 %f_c2, %f_c2, 0f41800000, %f_b1; fma.rn.f32 %f_c3, %f_c3, 0f41800000, %f_b1;")
        self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
        self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 16;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0; add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_kl, %r_kt, 16;")
        self.emit(f"    @%p_kl bra {l_kl};")

        l_ntsk = self.lbl("ntsk")
        self.emit(f"    @!%p_ntok bra {l_ntsk};")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2; add.u32 %r_col1, %r_col, 1;")
        for p_ok, r_row, f0, f1, fbv, rbi in (("%p_r0ok", "%r_row0", "%f_acc0", "%f_acc1", "%f_bv0", "%r_bi0"),
                                              ("%p_r1ok", "%r_row1", "%f_acc2", "%f_acc3", "%f_bv1", "%r_bi1")):
            l_rs = self.lbl("rsk")
            self.emit(f"    @!{p_ok} bra {l_rs};")
            self.emit(f"    mad.lo.u32 %r_ai, {r_row}, 248320, %r_col; mul.wide.u32 %rd_ao, %r_ai, 4; add.u64 %rd_ap, %rd_Ap, %rd_ao;")
            self.emit(f"    st.global.cs.v2.f32 [%rd_ap], {{{f0}, {f1}}};")
            self.emit(f"    setp.gt.f32 %p_gt, {f0}, {fbv}; setp.eq.f32 %p_eq, {f0}, {fbv}; setp.lt.and.u32 %p_ti, %r_col, {rbi}, %p_eq; or.pred %p_sw, %p_gt, %p_ti; selp.f32 {fbv}, {f0}, {fbv}, %p_sw; selp.u32 {rbi}, %r_col, {rbi}, %p_sw;")
            self.emit(f"    setp.gt.f32 %p_gt, {f1}, {fbv}; setp.eq.f32 %p_eq, {f1}, {fbv}; setp.lt.and.u32 %p_ti, %r_col1, {rbi}, %p_eq; or.pred %p_sw, %p_gt, %p_ti; selp.f32 {fbv}, {f1}, {fbv}, %p_sw; selp.u32 {rbi}, %r_col1, {rbi}, %p_sw;")
            self.emit(f"{l_rs}:")
        self.emit(f"{l_ntsk}:")
        self.emit("    add.u32 %r_nb, %r_nb, 2624;")
        self.emit(f"    bra {l_tl};")
        self.emit(f"{l_td}:")

        for p_ok, r_row, fbv, rbi in (("%p_r0ok", "%r_row0", "%f_bv0", "%r_bi0"), ("%p_r1ok", "%r_row1", "%f_bv1", "%r_bi1")):
            for off in (2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_ov, {fbv}, {off}, 31, 0xffffffff; shfl.sync.bfly.b32 %r_oi, {rbi}, {off}, 31, 0xffffffff;")
                self.emit(f"    setp.gt.f32 %p_gt, %f_ov, {fbv}; setp.eq.f32 %p_eq, %f_ov, {fbv}; setp.lt.and.u32 %p_ti, %r_oi, {rbi}, %p_eq; or.pred %p_sw, %p_gt, %p_ti; selp.f32 {fbv}, %f_ov, {fbv}, %p_sw; selp.u32 {rbi}, %r_oi, {rbi}, %p_sw;")
            l_nbk = self.lbl("nbk")
            self.emit(f"    setp.eq.u32 %p_t4, %r_tid4, 0; setp.ne.u32 %p_has, {rbi}, 0xFFFFFFFF; and.pred %p_do, %p_t4, {p_ok}; and.pred %p_do, %p_do, %p_has; @!%p_do bra {l_nbk};")
            self.emit(f"    mov.b32 %r_fb, {fbv}; shr.s32 %r_sg, %r_fb, 31; or.b32 %r_sg, %r_sg, 0x80000000; xor.b32 %r_ok, %r_fb, %r_sg;")
            self.emit(f"    not.b32 %r_nbi, {rbi}; mov.b64 %rd_key, {{%r_nbi, %r_ok}};")
            self.emit(f"    mul.wide.u32 %rd_m8, {r_row}, 8; add.u64 %rd_bkp, %rd_BK, %rd_m8;")
            self.emit("    atom.global.max.u64 %rd_old, [%rd_bkp], %rd_key;")
            self.emit(f"{l_nbk}:")
        self.emit("    ret;")
        self.end_kernel()

        # 6c. Batched 3-stage parallel exact rescore: tau (Grid=(1,M), 32 thr), scan82 (Grid=(82,M), 256 thr), exact (Grid=(1,M), 256 thr)!
        def emit_score_one_row_inline(row_r, out_f):
            self.emit(f"    shr.u32 %r_rnt, {row_r}, 3; and.b32 %r_rg, {row_r}, 7;")
            self.emit("    mul.wide.u32 %rd_rnw, %r_rnt, 8192; mul.wide.u32 %rd_rns, %r_rnt, 256;")
            self.emit("    shl.b32 %r_la, %r_rg, 2; add.u32 %r_la, %r_la, %r_tid4; mul.wide.u32 %rd_rla, %r_la, 16;")
            self.emit("    mul.wide.u32 %rd_rgo, %r_rg, 2;")
            self.emit("    add.u64 %rd_rhp, %rd_H4, %rd_rnw; add.u64 %rd_rhp, %rd_rhp, %rd_rla;")
            self.emit("    add.u64 %rd_rlp, %rd_L4, %rd_rnw; add.u64 %rd_rlp, %rd_rlp, %rd_rla;")
            self.emit("    add.u64 %rd_rsp, %rd_S, %rd_rns; add.u64 %rd_rsp, %rd_rsp, %rd_rgo;")
            self.emit("    mul.wide.u32 %rd_rxp, %r_tid4, 4; add.u64 %rd_rxp, %rd_Xm, %rd_rxp;")
            self.emit(f"    mov.f32 {out_f}, 0f00000000;")
            self.emit("    mov.u32 %r_rk, 0;")
            l_rl = self.lbl("rkl")
            self.emit(f"{l_rl}:")
            self.emit("    ld.global.ca.v4.u32 {%r_h0, %r_h1, %r_h2, %r_h3}, [%rd_rhp];")
            self.emit("    ld.global.ca.v4.u32 {%r_l0, %r_l1, %r_l2, %r_l3}, [%rd_rlp];")
            self.emit("    ld.global.ca.u16 %r_rs, [%rd_rsp]; shl.b32 %r_rs, %r_rs, 16; mov.b32 %f_rs, %r_rs;")
            self.emit("    mov.f32 %f_rgs, 0f00000000;")
            for p in range(4):
                hr, lr = f"%r_h{p}", f"%r_l{p}"
                for q, sh in enumerate((0, 4, 8, 12)):
                    xoff = p * 64 + q * 16
                    self.emit(f"    ld.global.ca.u32 %r_rx, [%rd_rxp+{xoff}];")
                    if sh == 0:
                        self.emit(f"    and.b32 %r_th, {hr}, 0x000F000F; and.b32 %r_tl, {lr}, 0x000F000F;")
                    else:
                        self.emit(f"    shr.u32 %r_th, {hr}, {sh}; and.b32 %r_th, %r_th, 0x000F000F;")
                        self.emit(f"    shr.u32 %r_tl, {lr}, {sh}; and.b32 %r_tl, %r_tl, 0x000F000F;")
                    self.emit("    shl.b32 %r_th, %r_th, 4; or.b32 %r_tu, %r_th, %r_tl; or.b32 %r_tu, %r_tu, 0x64006400;")
                    self.emit("    mov.b32 %r_c6480, 0x64806480; sub.f16x2 %r_tu, %r_tu, %r_c6480;")
                    self.emit("    mov.b32 {%h_wa, %h_wb}, %r_tu; cvt.f32.f16 %f_wa, %h_wa; cvt.f32.f16 %f_wb, %h_wb;")
                    self.emit("    mov.b32 {%h_a, %h_b}, %r_rx; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
                    self.emit("    fma.rn.f32 %f_rgs, %f_wa, %f_a, %f_rgs; fma.rn.f32 %f_rgs, %f_wb, %f_b, %f_rgs;")
            self.emit(f"    fma.rn.f32 {out_f}, %f_rgs, %f_rs, {out_f};")
            self.emit("    add.u64 %rd_rhp, %rd_rhp, 512; add.u64 %rd_rlp, %rd_rlp, 512; add.u64 %rd_rsp, %rd_rsp, 16; add.u64 %rd_rxp, %rd_rxp, 256;")
            self.emit(f"    add.u32 %r_rk, %r_rk, 1; setp.lt.u32 %p_rk, %r_rk, 16; @%p_rk bra {l_rl};")
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {out_f}, 2, 31, 0xffffffff; add.f32 {out_f}, {out_f}, %f_sh;")
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {out_f}, 1, 31, 0xffffffff; add.f32 {out_f}, {out_f}, %f_sh;")

        # Tau: Grid=(1, M), Block=32
        self.begin_kernel([
            ".visible .entry lm_head_rescore_tau_b(",
            "    .param .u64 p_Hi4, .param .u64 p_Lo4, .param .u64 p_S, .param .u64 p_X,",
            "    .param .u64 p_BestKey, .param .u64 p_TauOut",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_H4, [p_Hi4]; ld.param.u64 %rd_L4, [p_Lo4]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_BK, [p_BestKey]; ld.param.u64 %rd_TO, [p_TauOut];")
        self.emit("    mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x; and.b32 %r_tid4, %r_tid, 3;")
        self.emit("    mul.wide.u32 %rd_mo, %r_m, 4096; add.u64 %rd_Xm, %rd_X, %rd_mo;")
        self.emit("    mul.wide.u32 %rd_m8, %r_m, 8; add.u64 %rd_bkp, %rd_BK, %rd_m8;")
        self.emit("    ld.global.u64 %rd_bk, [%rd_bkp]; cvt.u32.u64 %r_b0, %rd_bk; not.b32 %r_b0, %r_b0;")
        self.emit("    setp.ge.u32 %p_boob, %r_b0, 248320; @%p_boob mov.u32 %r_b0, 0;")
        emit_score_one_row_inline("%r_b0", "%f_tau")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0; add.u64 %rd_top, %rd_TO, %rd_m8;")
        self.emit("    @%p_t0 st.global.f32 [%rd_top], %f_tau; @%p_t0 st.global.u32 [%rd_top+4], %r_b0;")
        # Clear BestKey so lm_head_refine_mma always chooses the exact FP32 refine score (lowest ID wins ties via ~tok_id).
        self.emit("    @%p_t0 st.global.u64 [%rd_bkp], 0;")
        self.emit("    ret;")
        self.end_kernel()

        # Scan82: Grid=(82, M), Block=256 -> ZERO ATOMICS! Sets TileMask[row >> 3] = 1 for any surviving row!
        self.begin_kernel([
            ".visible .entry lm_head_rescore_scan_b(",
            "    .param .u64 p_Approx, .param .u64 p_RL2, .param .u64 p_HNorm, .param .u64 p_Tau,",
            "    .param .u64 p_TileMask, .param .u32 p_N",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_Ap, [p_Approx]; ld.param.u64 %rd_RL2, [p_RL2];")
        self.emit("    ld.param.u64 %rd_HN, [p_HNorm]; ld.param.u64 %rd_TO, [p_Tau];")
        self.emit("    ld.param.u64 %rd_TM, [p_TileMask]; ld.param.u32 %r_N, [p_N];")
        self.emit("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    mul.wide.u32 %rd_m4, %r_m, 4; mul.wide.u32 %rd_m8, %r_m, 8;")
        self.emit("    add.u64 %rd_p, %rd_HN, %rd_m4; ld.global.ca.f32 %f_hn, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_TO, %rd_m8; ld.global.ca.f32 %f_tau, [%rd_p];")
        self.emit("    sub.f32 %f_tau, %f_tau, 0f3B03126F;")  # -0.002 safety margin
        self.emit("    mul.wide.u32 %rd_apb, %r_m, 993280; add.u64 %rd_Apm, %rd_Ap, %rd_apb;")
        self.emit("    mad.lo.u32 %r_i, %r_cta, 256, %r_tid;")
        l_sl = self.lbl("sl"); l_sd = self.lbl("sd")
        self.emit(f"{l_sl}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_i, %r_N; @%p_d bra {l_sd};")
        self.emit("    mul.wide.u32 %rd_o, %r_i, 4; add.u64 %rd_p1, %rd_Apm, %rd_o; add.u64 %rd_p2, %rd_RL2, %rd_o;")
        self.emit("    ld.global.cs.f32 %f_ap, [%rd_p1]; ld.global.cs.f32 %f_rl, [%rd_p2];")
        self.emit("    fma.rn.f32 %f_ub, %f_rl, %f_hn, %f_ap;")
        self.emit("    setp.ge.f32 %p_sv, %f_ub, %f_tau;")
        l_ns = self.lbl("ns")
        self.emit(f"    @!%p_sv bra {l_ns};")
        self.emit("    shr.u32 %r_nt, %r_i, 3; cvt.u64.u32 %rd_nto, %r_nt; add.u64 %rd_tp, %rd_TM, %rd_nto;")
        self.emit("    st.global.u8 [%rd_tp], 1;")
        self.emit(f"{l_ns}:")
        self.emit("    add.u32 %r_i, %r_i, 20992;")
        self.emit(f"    bra {l_sl};")
        self.emit(f"{l_sd}:")
        self.emit("    ret;")
        self.end_kernel()

        # 6d. SPARSE TENSOR-CORE EXACT LO4 REFINEMENT (lm_head_refine_mma): Grid=(656, ceil(M/16)), Block=128
        #     100% MATHEMATICALLY LOSSLESS! Skips any 4-tile block with TileMask==0 in 1 cycle!
        #     Reads ONLY lo4 on active tiles via m16n8k16 -> exact = approx + sum_kt sc*(mma(lo4,X) - 7.5*sum_x)!
        self.begin_kernel([
            ".visible .entry lm_head_refine_mma(",
            "    .param .u64 p_Lo4, .param .u64 p_S, .param .u64 p_X, .param .u64 p_SumX,",
            "    .param .u64 p_Approx, .param .u64 p_TileMask, .param .u64 p_BestKey,",
            "    .param .u32 p_M, .param .u32 p_NT",
            ") {",
        ], smem_bytes=4416)
        self.emit("    ld.param.u64 %rd_L4, [p_Lo4]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X]; ld.param.u64 %rd_SX, [p_SumX];")
        self.emit("    ld.param.u64 %rd_Ap, [p_Approx]; ld.param.u64 %rd_TM, [p_TileMask]; ld.param.u64 %rd_BK, [p_BestKey];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_NT, [p_NT];")
        self.emit("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_mb, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; mov.u32 %r_K, 2048; shl.b32 %r_wsh, %r_wid, 3;")
        self.emit("    mul.lo.u32 %r_ar0, %r_gid, 272; shl.b32 %r_ac, %r_tid4, 2; add.u32 %r_ar0, %r_ar0, %r_ac;")
        self.emit("    mov.u64 %rd_ar0, smem; cvt.u64.u32 %rd_t, %r_ar0; add.u64 %rd_ar0, %rd_ar0, %rd_t; add.u64 %rd_ar8, %rd_ar0, 2176;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 16; shl.b32 %r_sco, %r_tid4, 2; cvt.u64.u32 %rd_sco, %r_sco;")
        self.emit("    mov.b32 %r_msk, 0x000F000F; mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.f32 %f_bv0, 0fFF7FFFFF; mov.u32 %r_bi0, 0xFFFFFFFF; mov.f32 %f_bv1, 0fFF7FFFFF; mov.u32 %r_bi1, 0xFFFFFFFF;")
        self.emit("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        self.emit("    setp.lt.u32 %p_r0ok, %r_row0, %r_M; setp.lt.u32 %p_r1ok, %r_row1, %r_M;")

        self.emit("    shl.b32 %r_nb, %r_cta, 2;")
        l_tl = self.lbl("tloop"); l_td = self.lbl("tdone"); l_nxt = self.lbl("tnxt")
        self.emit(f"{l_tl}:")
        self.emit(f"    setp.ge.u32 %p_td, %r_nb, %r_NT; @%p_td bra {l_td};")
        # Fast CTA-uniform skip if ALL 4 tiles in [nb..nb+3] have TileMask == 0!
        self.emit("    cvt.u64.u32 %rd_nbo, %r_nb; add.u64 %rd_tmp, %rd_TM, %rd_nbo; ld.global.ca.u32 %r_m4, [%rd_tmp];")
        self.emit(f"    setp.eq.u32 %p_z4, %r_m4, 0; @%p_z4 bra {l_nxt};")

        self.emit("    add.u32 %r_nt, %r_nb, %r_wid; setp.lt.u32 %p_ntok, %r_nt, %r_NT;")
        self.emit("    shr.u32 %r_mw, %r_m4, %r_wsh; and.b32 %r_mw, %r_mw, 255; setp.ne.u32 %p_wok, %r_mw, 0;")
        self.emit("    and.pred %p_ntok, %p_ntok, %p_wok;")
        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 8192; add.u64 %rd_wp, %rd_L4, %rd_nw; add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 256; add.u64 %rd_sp, %rd_S, %rd_ns; add.u64 %rd_sp, %rd_sp, %rd_sco;")
        self.emit("    mov.f32 %f_acc0, 0f00000000; mov.f32 %f_acc1, 0f00000000; mov.f32 %f_acc2, 0f00000000; mov.f32 %f_acc3, 0f00000000;")

        self.emit("    mov.u32 %r_kt, 0;")
        l_kl = self.lbl("kloop")
        self.emit(f"{l_kl}:")
        self.emit_load_x_tile_16x128("%rd_X", "%r_m0", "%r_M", "%r_kt", "%r_K")
        l_sxsk = self.lbl("sxsk")
        self.emit(f"    setp.ge.u32 %p_s, %r_tid, 16; @%p_s bra {l_sxsk};")
        self.emit("    add.u32 %r_mg, %r_m0, %r_tid; setp.ge.u32 %p_mo, %r_mg, %r_M; mov.f32 %f_sv, 0f00000000;")
        l_sxo = self.lbl("sxo")
        self.emit(f"    @%p_mo bra {l_sxo};")
        self.emit("    mad.lo.u32 %r_si, %r_mg, 16, %r_kt; mul.wide.u32 %rd_so, %r_si, 4; add.u64 %rd_p, %rd_SX, %rd_so; ld.global.ca.f32 %f_sv, [%rd_p];")
        self.emit(f"{l_sxo}:")
        self.emit("    mov.u64 %rd_sm, smem+4352; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_t4; st.shared.f32 [%rd_sm], %f_sv;")
        self.emit(f"{l_sxsk}:")
        self.emit("    bar.sync 0;")

        l_skw = self.lbl("skw")
        self.emit(f"    @!%p_ntok bra {l_skw};")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.u32 %r_sc01, [%rd_sp];")
        self.emit("    shl.b32 %r_t0, %r_sc01, 16; mov.b32 %f_sc0, %r_t0; and.b32 %r_t1, %r_sc01, 0xFFFF0000; mov.b32 %f_sc1, %r_t1;")
        self.emit("    mov.f32 %f_c0, 0f00000000; mov.f32 %f_c1, 0f00000000; mov.f32 %f_c2, 0f00000000; mov.f32 %f_c3, 0f00000000;")
        for p in range(4):
            wr = f"%r_w{p}"
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p)
            self.emit(f"    lop3.b32 %r_b0, {wr}, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6400;")
            self.emit(f"    shr.u32 %r_t, {wr}, 4; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
            self.emit_mma_load_a("%rd_ar0", "%rd_ar8", 2*p+1)
            self.emit(f"    shr.u32 %r_t, {wr}, 8; lop3.b32 %r_b0, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b0, %r_b0, %r_c6400;")
            self.emit(f"    shr.u32 %r_t, {wr}, 12; lop3.b32 %r_b1, %r_t, %r_msk, %r_c6400, 0xEA; sub.f16x2 %r_b1, %r_b1, %r_c6400;")
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self.emit("    mov.u64 %rd_sx0, smem+4352; mul.wide.u32 %rd_g4, %r_gid, 4; add.u64 %rd_sx0, %rd_sx0, %rd_g4;")
        self.emit("    ld.shared.f32 %f_sx0, [%rd_sx0]; ld.shared.f32 %f_sx1, [%rd_sx0+32];")
        self.emit("    mul.f32 %f_b0, %f_sx0, 0fC0F00000; mul.f32 %f_b1, %f_sx1, 0fC0F00000;")  # -7.5f!
        self.emit("    add.f32 %f_c0, %f_c0, %f_b0; add.f32 %f_c1, %f_c1, %f_b0;")
        self.emit("    add.f32 %f_c2, %f_c2, %f_b1; add.f32 %f_c3, %f_c3, %f_b1;")
        self.emit("    fma.rn.f32 %f_acc0, %f_c0, %f_sc0, %f_acc0; fma.rn.f32 %f_acc1, %f_c1, %f_sc1, %f_acc1;")
        self.emit("    fma.rn.f32 %f_acc2, %f_c2, %f_sc0, %f_acc2; fma.rn.f32 %f_acc3, %f_c3, %f_sc1, %f_acc3;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 16;")
        self.emit(f"{l_skw}:")
        self.emit("    bar.sync 0; add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_kl, %r_kt, 16;")
        self.emit(f"    @%p_kl bra {l_kl};")

        # Add approx[row, col0..1] -> exact logit, update running best!
        l_ntsk = self.lbl("ntsk")
        self.emit(f"    @!%p_ntok bra {l_ntsk};")
        self.emit("    shl.b32 %r_col, %r_nt, 3; shl.b32 %r_t2, %r_tid4, 1; add.u32 %r_col, %r_col, %r_t2; add.u32 %r_col1, %r_col, 1;")
        for p_ok, r_row, f0, f1, fbv, rbi in (("%p_r0ok", "%r_row0", "%f_acc0", "%f_acc1", "%f_bv0", "%r_bi0"),
                                              ("%p_r1ok", "%r_row1", "%f_acc2", "%f_acc3", "%f_bv1", "%r_bi1")):
            l_rs = self.lbl("rsk")
            self.emit(f"    @!{p_ok} bra {l_rs};")
            self.emit(f"    mad.lo.u32 %r_ai, {r_row}, 248320, %r_col; mul.wide.u32 %rd_ao, %r_ai, 4; add.u64 %rd_ap, %rd_Ap, %rd_ao;")
            self.emit("    ld.global.ca.v2.f32 {%f_ap0, %f_ap1}, [%rd_ap];")
            self.emit(f"    add.f32 %f_ex0, %f_ap0, {f0}; add.f32 %f_ex1, %f_ap1, {f1};")
            self.emit(f"    setp.gt.f32 %p_gt, %f_ex0, {fbv}; setp.eq.f32 %p_eq, %f_ex0, {fbv}; setp.lt.and.u32 %p_ti, %r_col, {rbi}, %p_eq; or.pred %p_sw, %p_gt, %p_ti; selp.f32 {fbv}, %f_ex0, {fbv}, %p_sw; selp.u32 {rbi}, %r_col, {rbi}, %p_sw;")
            self.emit(f"    setp.gt.f32 %p_gt, %f_ex1, {fbv}; setp.eq.f32 %p_eq, %f_ex1, {fbv}; setp.lt.and.u32 %p_ti, %r_col1, {rbi}, %p_eq; or.pred %p_sw, %p_gt, %p_ti; selp.f32 {fbv}, %f_ex1, {fbv}, %p_sw; selp.u32 {rbi}, %r_col1, {rbi}, %p_sw;")
            self.emit(f"{l_rs}:")
        self.emit(f"{l_ntsk}:")
        self.emit(f"{l_nxt}:")
        self.emit("    add.u32 %r_nb, %r_nb, 2624;")
        self.emit(f"    bra {l_tl};")
        self.emit(f"{l_td}:")

        for p_ok, r_row, fbv, rbi in (("%p_r0ok", "%r_row0", "%f_bv0", "%r_bi0"), ("%p_r1ok", "%r_row1", "%f_bv1", "%r_bi1")):
            for off in (2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_ov, {fbv}, {off}, 31, 0xffffffff; shfl.sync.bfly.b32 %r_oi, {rbi}, {off}, 31, 0xffffffff;")
                self.emit(f"    setp.gt.f32 %p_gt, %f_ov, {fbv}; setp.eq.f32 %p_eq, %f_ov, {fbv}; setp.lt.and.u32 %p_ti, %r_oi, {rbi}, %p_eq; or.pred %p_sw, %p_gt, %p_ti; selp.f32 {fbv}, %f_ov, {fbv}, %p_sw; selp.u32 {rbi}, %r_oi, {rbi}, %p_sw;")
            l_nbk = self.lbl("nbk")
            self.emit(f"    setp.eq.u32 %p_t4, %r_tid4, 0; setp.ne.u32 %p_has, {rbi}, 0xFFFFFFFF; and.pred %p_do, %p_t4, {p_ok}; and.pred %p_do, %p_do, %p_has; @!%p_do bra {l_nbk};")
            self.emit(f"    mov.b32 %r_fb, {fbv}; shr.s32 %r_sg, %r_fb, 31; or.b32 %r_sg, %r_sg, 0x80000000; xor.b32 %r_ok, %r_fb, %r_sg;")
            self.emit(f"    not.b32 %r_nbi, {rbi}; mov.b64 %rd_key, {{%r_nbi, %r_ok}};")
            self.emit(f"    mul.wide.u32 %rd_m8, {r_row}, 8; add.u64 %rd_bkp, %rd_BK, %rd_m8;")
            self.emit("    atom.global.max.u64 %rd_old, [%rd_bkp], %rd_key;")
            self.emit(f"{l_nbk}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 7. BATCHED SUPPORT KERNELS (Embed, PLE, HC, Router, SwiGLU, GDN, QSA, MTP!)
    # =========================================================================
    def emit_support_batch(self):
        # 7a. embed_nvfp4_batch: Grid=(M, 1, 1), Block=256 -> writes x4[M, 4, 2048] f32!
        self.begin_kernel([
            ".visible .entry embed_nvfp4_batch(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_S2, .param .u64 p_TokIds, .param .u64 p_X4Out",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_S2, [p_S2];")
        self.emit("    ld.param.u64 %rd_Tok, [p_TokIds]; ld.param.u64 %rd_Out, [p_X4Out];")
        self.emit("    mov.u32 %r_m, %ctaid.x; mov.u32 %r_tid, %tid.x;")
        self.emit("    mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_tp, %rd_Tok, %rd_m4; ld.global.u32 %r_tok, [%rd_tp];")
        self.emit("    ld.global.ca.f32 %f_s2, [%rd_S2];")
        self.emit("    mul.wide.u32 %rd_wr, %r_tok, 1024; mul.wide.u32 %rd_to, %r_tid, 4;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_wr; add.u64 %rd_wp, %rd_wp, %rd_to; ld.global.u32 %r_w, [%rd_wp];")
        self.emit("    shr.u32 %r_sb, %r_tid, 1; mul.wide.u32 %rd_sr, %r_tok, 128; cvt.u64.u32 %rd_sbo, %r_sb;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_sr; add.u64 %rd_sp, %rd_sp, %rd_sbo; ld.global.u8 %r_sc, [%rd_sp];")
        self.emit("    shl.b32 %r_sc, %r_sc, 7; cvt.u16.u32 %h_sc, %r_sc; mov.b32 %r_sc2, {%h_sc, %h_sc};")
        self.emit("    mov.b32 %r_c5c, 0x5C005C00; mul.f16x2 %r_sc2, %r_sc2, %r_c5c; mov.b32 {%h_s0, %h_s1}, %r_sc2; cvt.f32.f16 %f_sc, %h_s0; mul.f32 %f_sc, %f_sc, %f_s2;")
        for i in range(8):
            sh = i * 4
            if sh == 0: self.emit("    and.b32 %r_n, %r_w, 15;")
            else: self.emit(f"    shr.u32 %r_n, %r_w, {sh}; and.b32 %r_n, %r_n, 15;")
            self.emit("    and.b32 %r_sg, %r_n, 8; shl.b32 %r_sg, %r_sg, 12; and.b32 %r_mg, %r_n, 7; shl.b32 %r_mg, %r_mg, 9; or.b32 %r_hb, %r_sg, %r_mg;")
            self.emit(f"    cvt.u16.u32 %h_v, %r_hb; mov.b32 %r_v2, {{%h_v, %h_v}}; mov.b32 %r_c74, 0x74007400; mul.f16x2 %r_v2, %r_v2, %r_c74; mov.b32 {{%h_v, %h_d}}, %r_v2; cvt.f32.f16 %f_v{i}, %h_v; mul.f32 %f_v{i}, %f_v{i}, %f_sc;")
        self.emit("    mul.wide.u32 %rd_mo, %r_m, 32768; mul.wide.u32 %rd_oo, %r_tid, 32; add.u64 %rd_op, %rd_Out, %rd_mo; add.u64 %rd_op, %rd_op, %rd_oo;")
        for s in range(4):
            self.emit(f"    st.global.v4.f32 [%rd_op+{s*8192}], {{%f_v0,%f_v1,%f_v2,%f_v3}}; st.global.v4.f32 [%rd_op+{s*8192+16}], {{%f_v4,%f_v5,%f_v6,%f_v7}};")
        self.emit("    ret;")
        self.end_kernel()

        # 7b. ple_ngram_lookup_batch: Grid=(16, M, 1), Block=128 (Hist[0..1] = t_{-2}, t_{-1}; Toks[0..M-1])
        self.begin_kernel([
            ".visible .entry ple_ngram_lookup_batch(",
            "    .param .u64 p_ShardPtrs, .param .u64 p_Toks, .param .u64 p_Hist,",
            "    .param .u64 p_Mult, .param .u64 p_Sizes, .param .u64 p_Offs,",
            "    .param .f32 p_Scale, .param .u32 p_Eos, .param .u64 p_OutF16",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_SP, [p_ShardPtrs]; ld.param.u64 %rd_Tok, [p_Toks]; ld.param.u64 %rd_Hist, [p_Hist];")
        self.emit("    ld.param.u64 %rd_Mult, [p_Mult]; ld.param.u64 %rd_Sz, [p_Sizes]; ld.param.u64 %rd_Off, [p_Offs];")
        self.emit("    ld.param.f32 %f_sc, [p_Scale]; ld.param.u32 %r_eos, [p_Eos]; ld.param.u64 %rd_Out, [p_OutF16];")
        self.emit("    mov.u32 %r_h, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        # t0 = Toks[m]; t1 = (m>=1 ? Toks[m-1] : Hist[1]); t2 = (m>=2 ? Toks[m-2] : (m==1 ? Hist[1] : Hist[0]))
        self.emit("    mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_p, %rd_Tok, %rd_m4; ld.global.u32 %r_t0, [%rd_p];")
        self.emit("    ld.global.u32 %r_h0, [%rd_Hist]; ld.global.u32 %r_h1, [%rd_Hist+4];")
        self.emit("    mov.u32 %r_t1, %r_h1; mov.u32 %r_t2, %r_h0;")
        l_m0 = self.lbl("m0"); l_m1 = self.lbl("m1")
        self.emit(f"    setp.eq.u32 %p_m0, %r_m, 0; @%p_m0 bra {l_m0};")
        self.emit("    sub.u64 %rd_pm4, %rd_p, 4; ld.global.u32 %r_t1, [%rd_pm4]; mov.u32 %r_t2, %r_h1;")
        self.emit(f"    setp.eq.u32 %p_m1, %r_m, 1; @%p_m1 bra {l_m1};")
        self.emit("    sub.u64 %rd_pm8, %rd_p, 8; ld.global.u32 %r_t2, [%rd_pm8];")
        self.emit(f"{l_m1}:")
        self.emit(f"{l_m0}:")
        # Exact same shift-right-ignore-eos + XOR hash + Python signed mod as B=1!
        self.emit("    setp.eq.u32 %p_e1, %r_t1, %r_eos;")
        self.emit("    selp.u32 %r_t1, %r_eos, %r_t1, %p_e1; selp.u32 %r_t2, %r_eos, %r_t2, %p_e1;")
        self.emit("    cvt.s64.s32 %rd_t0, %r_t0; cvt.s64.s32 %rd_t1, %r_t1; cvt.s64.s32 %rd_t2, %r_t2;")
        self.emit("    ld.global.ca.u64 %rd_m0, [%rd_Mult]; ld.global.ca.u64 %rd_m1, [%rd_Mult+8]; ld.global.ca.u64 %rd_m2, [%rd_Mult+16];")
        self.emit("    mul.lo.s64 %rd_a, %rd_t0, %rd_m0; mul.lo.s64 %rd_b, %rd_t1, %rd_m1; xor.b64 %rd_m2v, %rd_a, %rd_b;")
        self.emit("    mul.lo.s64 %rd_c, %rd_t2, %rd_m2; xor.b64 %rd_m3v, %rd_m2v, %rd_c;")
        self.emit("    setp.lt.u32 %p_bi, %r_h, 8; selp.b64 %rd_hs, %rd_m2v, %rd_m3v, %p_bi;")
        self.emit("    mul.wide.u32 %rd_ho, %r_h, 8; add.u64 %rd_szp, %rd_Sz, %rd_ho; ld.global.ca.s64 %rd_sz, [%rd_szp];")
        self.emit("    add.u64 %rd_ofp, %rd_Off, %rd_ho; ld.global.ca.s64 %rd_of, [%rd_ofp];")
        self.emit("    rem.s64 %rd_rem, %rd_hs, %rd_sz; setp.lt.s64 %p_neg, %rd_rem, 0; add.s64 %rd_rem2, %rd_rem, %rd_sz;")
        self.emit("    selp.b64 %rd_rem, %rd_rem2, %rd_rem, %p_neg; add.u64 %rd_id, %rd_rem, %rd_of;")
        self.emit("    div.u64 %rd_sh, %rd_id, 1250028; rem.u64 %rd_rw, %rd_id, 1250028;")
        self.emit("    shl.b64 %rd_sho, %rd_sh, 3; add.u64 %rd_spp, %rd_SP, %rd_sho; ld.global.ca.u64 %rd_base, [%rd_spp];")
        self.emit("    shl.b64 %rd_ro, %rd_rw, 7; cvt.u64.u32 %rd_t, %r_tid; add.u64 %rd_p, %rd_base, %rd_ro; add.u64 %rd_p, %rd_p, %rd_t;")
        self.emit("    ld.global.u8 %r_b, [%rd_p];")
        self.emit("    and.b32 %r_sg, %r_b, 128; shl.b32 %r_sg, %r_sg, 8; and.b32 %r_em, %r_b, 127; shl.b32 %r_em, %r_em, 7; or.b32 %r_h16, %r_sg, %r_em;")
        self.emit("    cvt.u16.u32 %h_v, %r_h16; mov.b32 %r_v2, {%h_v, %h_v}; mov.b32 %r_c5c, 0x5C005C00; mul.f16x2 %r_v2, %r_v2, %r_c5c;")
        self.emit("    mov.b32 {%h_v, %h_d}, %r_v2; cvt.f32.f16 %f_v, %h_v; mul.f32 %f_v, %f_v, %f_sc; cvt.rn.f16.f32 %h_out, %f_v;")
        self.emit("    mad.lo.u32 %r_oi, %r_m, 2048, %r_tid; mad.lo.u32 %r_oi, %r_h, 128, %r_oi; mul.wide.u32 %rd_oo, %r_oi, 2;")
        self.emit("    add.u64 %rd_op, %rd_Out, %rd_oo; st.global.u16 [%rd_op], %h_out;")
        self.emit("    ret;")
        self.end_kernel()

        # 7c. ple_gate_conv_batch: Grid=(4, 1, 1), Block=256 (reads ConvStIn[8192,9], loops m=0..M-1, writes X4[m,s] += conv_out & ConvStOut!)
        self.begin_kernel([
            ".visible .entry ple_gate_conv_batch(",
            "    .param .u64 p_X4, .param .u64 p_KV, .param .u64 p_NK, .param .u64 p_NQ, .param .u64 p_NC,",
            "    .param .u64 p_ConvW, .param .u64 p_ConvStIn, .param .u64 p_ConvStOut, .param .u32 p_M",
            ") {",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_X4, [p_X4]; ld.param.u64 %rd_KV, [p_KV];")
        self.emit("    ld.param.u64 %rd_NK, [p_NK]; ld.param.u64 %rd_NQ, [p_NQ]; ld.param.u64 %rd_NC, [p_NC];")
        self.emit("    ld.param.u64 %rd_CW, [p_ConvW]; ld.param.u64 %rd_CSI, [p_ConvStIn]; ld.param.u64 %rd_CSO, [p_ConvStOut];")
        self.emit("    ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_s, %ctaid.x; mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")

        # Load this stream's 8 channels' dilated conv states (9 floats each -> 72 floats? Keep in global CSI->CSO via scratch copy or update CSO directly!)
        # Actually: copy CSI -> CSO first for this stream (8 channels x 9 floats), then update CSO in-place across m = 0..M-1!
        # That keeps CSI 100% untouched for rollback, and CSO has exact end state!
        self.emit("    shl.b32 %r_sb, %r_s, 11;")  # s * 2048
        for half_i in (0, 4):
            for k in range(4):
                self.emit(f"    shl.b32 %r_ch, %r_tid, 2; add.u32 %r_ch, %r_ch, {half_i*256 + k}; add.u32 %r_ch, %r_ch, %r_sb;")
                self.emit("    mul.wide.u32 %rd_co, %r_ch, 36;")
                self.emit("    add.u64 %rd_ci, %rd_CSI, %rd_co; add.u64 %rd_co2, %rd_CSO, %rd_co;")
                for si in range(9):
                    self.emit(f"    ld.global.f32 %f_t, [%rd_ci+{si*4}]; st.global.f32 [%rd_co2+{si*4}], %f_t;")

        def emit_cta_sum(reg_f):
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, {reg_f}, {off}, 31, 0xffffffff; add.f32 {reg_f}, {reg_f}, %f_sh;")
            self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
            lw = self.lbl("pw")
            self.emit(f"    @!%p_l0 bra {lw};")
            self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], " + reg_f + ";")
            self.emit(f"{lw}:")
            self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 " + reg_f + ", [%rd_sm];")
            for w in range(1, 8):
                self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 {reg_f}, {reg_f}, %f_t;")
            self.emit("    bar.sync 0;")

        self.emit("    mov.u32 %r_m, 0;")
        l_ml = self.lbl("mloop"); l_md = self.lbl("mdone")
        self.emit(f"{l_ml}:")
        self.emit(f"    setp.ge.u32 %p_md, %r_m, %r_M; @%p_md bra {l_md};")
        # Load x4[m, s, 0..2047], key=KV[m, s*2048..+2047], val=KV[m, 8192..10239] (exact match with B=1!)
        self.emit("    mul.wide.u32 %rd_xm, %r_m, 32768; mul.wide.u32 %rd_xs, %r_s, 8192; mul.wide.u32 %rd_t16, %r_tid, 16;")
        self.emit("    add.u64 %rd_xp, %rd_X4, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    ld.global.v4.f32 {%f_q0,%f_q1,%f_q2,%f_q3}, [%rd_xp]; ld.global.v4.f32 {%f_q4,%f_q5,%f_q6,%f_q7}, [%rd_xp+4096];")
        self.emit("    mul.wide.u32 %rd_km, %r_m, 40960; add.u64 %rd_kb, %rd_KV, %rd_km;")
        self.emit("    add.u64 %rd_kp, %rd_kb, %rd_xs; add.u64 %rd_kp, %rd_kp, %rd_t16;")
        self.emit("    ld.global.v4.f32 {%f_k0,%f_k1,%f_k2,%f_k3}, [%rd_kp]; ld.global.v4.f32 {%f_k4,%f_k5,%f_k6,%f_k7}, [%rd_kp+4096];")
        self.emit("    add.u64 %rd_vp, %rd_kb, 32768; add.u64 %rd_vp, %rd_vp, %rd_t16;")
        self.emit("    ld.global.v4.f32 {%f_v0,%f_v1,%f_v2,%f_v3}, [%rd_vp]; ld.global.v4.f32 {%f_v4,%f_v5,%f_v6,%f_v7}, [%rd_vp+4096];")

        # RMSNorm query & key
        self.emit("    mov.f32 %f_qs, 0f00000000; mov.f32 %f_ks, 0f00000000;")
        for i in range(8):
            self.emit(f"    fma.rn.f32 %f_qs, %f_q{i}, %f_q{i}, %f_qs; fma.rn.f32 %f_ks, %f_k{i}, %f_k{i}, %f_ks;")
        emit_cta_sum("%f_qs"); emit_cta_sum("%f_ks")
        self.emit("    mul.f32 %f_qs, %f_qs, 0f3A000000; add.f32 %f_qs, %f_qs, 0f358637BD; rsqrt.approx.f32 %f_rq, %f_qs;")
        self.emit("    mul.f32 %f_ks, %f_ks, 0f3A000000; add.f32 %f_ks, %f_ks, 0f358637BD; rsqrt.approx.f32 %f_rk, %f_ks;")

        self.emit("    mul.wide.u32 %rd_s2, %r_s, 4096; mul.wide.u32 %rd_t8, %r_tid, 8;")
        self.emit("    add.u64 %rd_nqp, %rd_NQ, %rd_s2; add.u64 %rd_nqp, %rd_nqp, %rd_t8;")
        self.emit("    add.u64 %rd_nkp, %rd_NK, %rd_s2; add.u64 %rd_nkp, %rd_nkp, %rd_t8;")
        self.emit("    mov.f32 %f_dot, 0f00000000;")
        for half_i, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.v2.u32 {{%r_a0,%r_a1}}, [%rd_nqp+{boff}]; ld.global.v2.u32 {{%r_b0,%r_b1}}, [%rd_nkp+{boff}];")
            for k in range(4):
                ra, rb = ("%r_a0" if k < 2 else "%r_a1"), ("%r_b0" if k < 2 else "%r_b1")
                if k % 2 == 0: self.emit(f"    shl.b32 %r_ta, {ra}, 16; shl.b32 %r_tb, {rb}, 16;")
                else: self.emit(f"    and.b32 %r_ta, {ra}, 0xFFFF0000; and.b32 %r_tb, {rb}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_wa, %r_ta; add.f32 %f_wa, %f_wa, 0f3F800000; mov.b32 %f_wb, %r_tb; add.f32 %f_wb, %f_wb, 0f3F800000;")
                self.emit(f"    mul.f32 %f_qa, %f_q{half_i+k}, %f_rq; mul.f32 %f_qa, %f_qa, %f_wa;")
                self.emit(f"    mul.f32 %f_ka, %f_k{half_i+k}, %f_rk; mul.f32 %f_ka, %f_ka, %f_wb;")
                self.emit("    fma.rn.f32 %f_dot, %f_qa, %f_ka, %f_dot;")
        emit_cta_sum("%f_dot")
        # gate = dot / sqrt(2048); gate = sign(gate) * sqrt(max(|gate|, 1e-6)); sig_g = sigmoid(gate)
        self.emit("    mul.f32 %f_g, %f_dot, 0f3CB504F3;")
        self.emit("    abs.f32 %f_ga, %f_g; max.f32 %f_ga, %f_ga, 0f358637BD; sqrt.approx.f32 %f_gsq, %f_ga;")
        self.emit("    setp.lt.f32 %p_gn, %f_g, 0f00000000; neg.f32 %f_gsqn, %f_gsq; selp.f32 %f_g, %f_gsqn, %f_gsq, %p_gn;")
        self.emit_fast_sigmoid("%f_gate", "%f_g")
        # gated_v = gate * v; RMSNorm(gated_v, norm_conv) -> dilated conv1d (k=4, d=3), add gv + silu(conv) to q!
        self.emit("    mov.f32 %f_vs, 0f00000000;")
        for i in range(8):
            self.emit(f"    mul.f32 %f_v{i}, %f_v{i}, %f_gate; fma.rn.f32 %f_vs, %f_v{i}, %f_v{i}, %f_vs;")
        emit_cta_sum("%f_vs")
        self.emit("    mul.f32 %f_vs, %f_vs, 0f3A000000; add.f32 %f_vs, %f_vs, 0f358637BD; rsqrt.approx.f32 %f_rv, %f_vs;")
        self.emit("    add.u64 %rd_ncp, %rd_NC, %rd_s2; add.u64 %rd_ncp, %rd_ncp, %rd_t8;")
        for half_i, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.v2.u32 {{%r_c0,%r_c1}}, [%rd_ncp+{boff}];")
            for k in range(4):
                rc = "%r_c0" if k < 2 else "%r_c1"
                if k % 2 == 0: self.emit(f"    shl.b32 %r_tc, {rc}, 16;")
                else: self.emit(f"    and.b32 %r_tc, {rc}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_wc, %r_tc; add.f32 %f_wc, %f_wc, 0f3F800000;")
                self.emit(f"    mul.f32 %f_gvn, %f_v{half_i+k}, %f_rv; mul.f32 %f_gvn, %f_gvn, %f_wc;")
                self.emit(f"    shl.b32 %r_ch, %r_tid, 2; add.u32 %r_ch, %r_ch, {half_i*256 + k}; add.u32 %r_ch, %r_ch, %r_sb;")
                self.emit("    mul.wide.u32 %rd_co, %r_ch, 36; add.u64 %rd_csp, %rd_CSO, %rd_co;")
                for si in range(9):
                    self.emit(f"    ld.global.f32 %f_cs{si}, [%rd_csp+{si*4}];")
                for si in range(8):
                    self.emit(f"    st.global.f32 [%rd_csp+{si*4}], %f_cs{si+1};")
                self.emit("    st.global.f32 [%rd_csp+32], %f_gvn;")
                self.emit("    mul.wide.u32 %rd_cwo, %r_ch, 8; add.u64 %rd_cwp, %rd_CW, %rd_cwo; ld.global.v2.u32 {%r_w01, %r_w23}, [%rd_cwp];")
                self.emit("    shl.b32 %r_t, %r_w01, 16; mov.b32 %f_w0, %r_t; and.b32 %r_t, %r_w01, 0xFFFF0000; mov.b32 %f_w1, %r_t;")
                self.emit("    shl.b32 %r_t, %r_w23, 16; mov.b32 %f_w2, %r_t; and.b32 %r_t, %r_w23, 0xFFFF0000; mov.b32 %f_w3, %r_t;")
                self.emit("    mul.f32 %f_co, %f_cs0, %f_w0; fma.rn.f32 %f_co, %f_cs3, %f_w1, %f_co; fma.rn.f32 %f_co, %f_cs6, %f_w2, %f_co; fma.rn.f32 %f_co, %f_gvn, %f_w3, %f_co;")
                self.emit_fast_silu("%f_co", "%f_co", "%f_tm")
                self.emit(f"    add.f32 %f_q{half_i+k}, %f_q{half_i+k}, %f_v{half_i+k};")
                self.emit(f"    add.f32 %f_q{half_i+k}, %f_q{half_i+k}, %f_co;")
        self.emit("    st.global.v4.f32 [%rd_xp], {%f_q0,%f_q1,%f_q2,%f_q3}; st.global.v4.f32 [%rd_xp+4096], {%f_q4,%f_q5,%f_q6,%f_q7};")
        self.emit("    add.u32 %r_m, %r_m, 1;")
        self.emit(f"    bra {l_ml};")
        self.emit(f"{l_md}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7d. hc_combine_norm_batch: Grid=(4, M, 1), Block=256
        self.begin_kernel([
            ".visible .entry hc_combine_norm_batch(",
            "    .param .u64 p_X4, .param .u64 p_BO, .param .u64 p_Inj, .param .u64 p_NormW, .param .u64 p_XN, .param .u32 p_DoComb, .param .u64 p_ZeroHCRaw",
            ") {",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_X4, [p_X4]; ld.param.u64 %rd_BO, [p_BO]; ld.param.u64 %rd_Inj, [p_Inj];")
        self.emit("    ld.param.u64 %rd_NW, [p_NormW]; ld.param.u64 %rd_XN, [p_XN]; ld.param.u32 %r_dc, [p_DoComb];")
        self.emit("    mov.u32 %r_s, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    mul.wide.u32 %rd_xm, %r_m, 32768; mul.wide.u32 %rd_xs, %r_s, 8192; mul.wide.u32 %rd_t16, %r_tid, 16;")
        self.emit("    add.u64 %rd_xp, %rd_X4, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    ld.global.v4.f32 {%f_x0,%f_x1,%f_x2,%f_x3}, [%rd_xp]; ld.global.v4.f32 {%f_x4,%f_x5,%f_x6,%f_x7}, [%rd_xp+4096];")
        l_nc = self.lbl("nc")
        self.emit(f"    setp.eq.u32 %p_nc, %r_dc, 0; @%p_nc bra {l_nc};")
        self.emit("    mad.lo.u32 %r_ii, %r_m, 4, %r_s; mul.wide.u32 %rd_io, %r_ii, 4; add.u64 %rd_ip, %rd_Inj, %rd_io; ld.global.f32 %f_ij, [%rd_ip];")
        self.emit("    mul.wide.u32 %rd_bm, %r_m, 8192; add.u64 %rd_bp, %rd_BO, %rd_bm; add.u64 %rd_bp, %rd_bp, %rd_t16;")
        self.emit("    ld.global.v4.f32 {%f_b0,%f_b1,%f_b2,%f_b3}, [%rd_bp]; ld.global.v4.f32 {%f_b4,%f_b5,%f_b6,%f_b7}, [%rd_bp+4096];")
        for i in range(8): self.emit(f"    fma.rn.f32 %f_x{i}, %f_b{i}, %f_ij, %f_x{i};")
        self.emit("    st.global.v4.f32 [%rd_xp], {%f_x0,%f_x1,%f_x2,%f_x3}; st.global.v4.f32 [%rd_xp+4096], {%f_x4,%f_x5,%f_x6,%f_x7};")
        self.emit(f"{l_nc}:")
        self.emit("    mul.f32 %f_ss, %f_x0, %f_x0;")
        for i in range(1, 8): self.emit(f"    fma.rn.f32 %f_ss, %f_x{i}, %f_x{i}, %f_ss;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_ss, {off}, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        lw = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {lw};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_ss;")
        self.emit(f"{lw}:")
        self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 %f_ss, [%rd_sm];")
        for w in range(1, 8): self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_ss, %f_ss, %f_t;")
        self.emit("    mul.f32 %f_ss, %f_ss, 0f3A000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.f32 %f_rr, %f_ss;")
        self.emit("    mul.wide.u32 %rd_so2, %r_s, 4096; mul.wide.u32 %rd_t8, %r_tid, 8; add.u64 %rd_wp, %rd_NW, %rd_so2; add.u64 %rd_wp, %rd_wp, %rd_t8;")
        self.emit("    mul.wide.u32 %rd_om, %r_m, 16384; add.u64 %rd_op, %rd_XN, %rd_om; add.u64 %rd_op, %rd_op, %rd_so2; add.u64 %rd_op, %rd_op, %rd_t8;")
        for hi, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.v2.u32 {{%r_w0,%r_w1}}, [%rd_wp+{boff}];")
            for k in range(4):
                wr = "%r_w0" if k < 2 else "%r_w1"
                self.emit(f"    shl.b32 %r_t, {wr}, 16;" if k % 2 == 0 else f"    and.b32 %r_t, {wr}, 0xFFFF0000;")
                self.emit(f"    mov.b32 %f_w, %r_t; add.f32 %f_w, %f_w, 0f3F800000; mul.f32 %f_v, %f_x{hi+k}, %f_rr; mul.f32 %f_v, %f_v, %f_w; cvt.rn.f16.f32 %h_o{k%2}, %f_v;")
                if k % 2 == 1: self.emit(f"    mov.b32 %r_o{k//2}, {{%h_o0, %h_o1}};")
            self.emit(f"    st.global.v2.u32 [%rd_op+{boff}], {{%r_o0, %r_o1}};")
        l_nzhc = self.lbl("nzhc")
        self.emit(f"    setp.ne.u32 %p_ns0, %r_s, 0; @%p_ns0 bra {l_nzhc};")
        self.emit(f"    ld.param.u64 %rd_ZH, [p_ZeroHCRaw]; setp.eq.u64 %p_zhn, %rd_ZH, 0; @%p_zhn bra {l_nzhc};")
        self.emit("    mad.lo.u32 %r_zi, %r_m, 264, %r_tid; mul.wide.u32 %rd_zo, %r_zi, 4;")
        self.emit("    add.u64 %rd_zp, %rd_ZH, %rd_zo; st.global.f32 [%rd_zp], 0f00000000;")
        self.emit("    setp.lt.u32 %p_t8, %r_tid, 8; @%p_t8 st.global.f32 [%rd_zp+1024], 0f00000000;")
        self.emit(f"{l_nzhc}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7e. hc_down_act_batch: Grid=(M, 1, 1), Block=260 -> SiLU(y/4)->f16 [M,256] + 2*sigmoid(y/4)->f32 [M,4]
        self.begin_kernel([
            ".visible .entry hc_down_act_batch(",
            "    .param .u64 p_RawY, .param .u64 p_HCDown, .param .u64 p_Inj, .param .u32 p_StrideN",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_Y, [p_RawY]; ld.param.u64 %rd_HD, [p_HCDown]; ld.param.u64 %rd_Inj, [p_Inj]; ld.param.u32 %r_SN, [p_StrideN];")
        self.emit("    mov.u32 %r_m, %ctaid.x; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_o, %r_tid, %r_SN; @%p_o bra {l_ex};")
        self.emit("    mad.lo.u32 %r_yi, %r_m, %r_SN, %r_tid; mul.wide.u32 %rd_yo, %r_yi, 4; add.u64 %rd_yp, %rd_Y, %rd_yo;")
        self.emit("    ld.global.f32 %f_v, [%rd_yp]; st.global.f32 [%rd_yp], 0f00000000; mul.f32 %f_v, %f_v, 0f3E800000;")
        l_ij = self.lbl("ij")
        self.emit(f"    setp.ge.u32 %p_ij, %r_tid, 256; @%p_ij bra {l_ij};")
        self.emit_fast_silu("%f_o", "%f_v", "%f_t")
        self.emit("    cvt.rn.f16.f32 %h_o, %f_o; mad.lo.u32 %r_oi, %r_m, 256, %r_tid; mul.wide.u32 %rd_oo, %r_oi, 2; add.u64 %rd_op, %rd_HD, %rd_oo; st.global.u16 [%rd_op], %h_o;")
        self.emit(f"    bra {l_ex};")
        self.emit(f"{l_ij}:")
        self.emit(f"    setp.ge.u32 %p_o2, %r_tid, 260; @%p_o2 bra {l_ex};")
        self.emit_fast_sigmoid("%f_o", "%f_v")
        self.emit("    mul.f32 %f_o, %f_o, 0f40000000; sub.u32 %r_ir, %r_tid, 256; mad.lo.u32 %r_oi, %r_m, 4, %r_ir; mul.wide.u32 %rd_oo, %r_oi, 4;")
        self.emit("    add.u64 %rd_op, %rd_Inj, %rd_oo; st.global.f32 [%rd_op], %f_o;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7f. hc_up_mix_batch: Grid=(8, M, 1), Block=256 (8*256 = 2048 dims per token!)
        self.begin_kernel([
            ".visible .entry hc_up_mix_batch(",
            "    .param .u64 p_UpRaw, .param .u64 p_XN, .param .u64 p_Mixed",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_Up, [p_UpRaw]; ld.param.u64 %rd_XN, [p_XN]; ld.param.u64 %rd_Mix, [p_Mixed];")
        self.emit("    mov.u32 %r_b, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    mad.lo.u32 %r_d, %r_b, 256, %r_tid;")
        self.emit("    mul.wide.u32 %rd_um, %r_m, 32768; mul.wide.u32 %rd_d4, %r_d, 4; add.u64 %rd_up, %rd_Up, %rd_um; add.u64 %rd_up, %rd_up, %rd_d4;")
        self.emit("    mul.wide.u32 %rd_xm, %r_m, 16384; mul.wide.u32 %rd_d2, %r_d, 2; add.u64 %rd_xp, %rd_XN, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_d2;")
        self.emit("    mov.f32 %f_mix, 0f00000000;")
        for s in range(4):
            self.emit(f"    ld.global.f32 %f_a, [%rd_up+{s*8192}];")
            self.emit_fast_sigmoid("%f_sg", "%f_a")
            self.emit(f"    ld.global.u16 %h_x, [%rd_xp+{s*4096}]; cvt.f32.f16 %f_x, %h_x; fma.rn.f32 %f_mix, %f_sg, %f_x, %f_mix;")
        self.emit("    mul.f32 %f_mix, %f_mix, 0f3E800000; cvt.rn.f16.f32 %h_o, %f_mix;")
        self.emit("    mul.wide.u32 %rd_mm, %r_m, 4096; add.u64 %rd_op, %rd_Mix, %rd_mm; add.u64 %rd_op, %rd_op, %rd_d2; st.global.u16 [%rd_op], %h_o;")
        self.emit("    ret;")
        self.end_kernel()

        # 7g. ZERO-BARRIER 1-WARP router_gemv_bf16_batch (Grid=(257, 1, 1), Block=32 -> 0 SMEM, 0 bar.sync!)
        self.begin_kernel([
            ".visible .entry router_gemv_bf16_batch(",
            "    .param .u64 p_RW, .param .u64 p_SGW, .param .u64 p_X, .param .u64 p_Logits, .param .u64 p_SGOut, .param .u32 p_M",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_RW, [p_RW]; ld.param.u64 %rd_SGW, [p_SGW]; ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_Log, [p_Logits]; ld.param.u64 %rd_SG, [p_SGOut]; ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_row, %ctaid.x; mov.u32 %r_lane, %tid.x;")
        self.emit("    setp.eq.u32 %p_sg, %r_row, 256; mul.wide.u32 %rd_ro, %r_row, 4096; add.u64 %rd_wp, %rd_RW, %rd_ro;")
        self.emit("    selp.u64 %rd_wp, %rd_SGW, %rd_wp, %p_sg; mul.wide.u32 %rd_to, %r_lane, 128; add.u64 %rd_wp, %rd_wp, %rd_to;")
        # Load 64 BF16s (32 u32 = 128 B) ONCE into registers!
        for b in range(8):
            self.emit(f"    ld.global.ca.v4.u32 {{%r_w{4*b},%r_w{4*b+1},%r_w{4*b+2},%r_w{4*b+3}}}, [%rd_wp+{b*16}];")
        self.emit("    mov.u32 %r_m, 0;")
        l_rml = self.lbl("rml"); l_rmd = self.lbl("rmd")
        self.emit(f"{l_rml}:")
        self.emit(f"    setp.ge.u32 %p_md, %r_m, %r_M; @%p_md bra {l_rmd};")
        self.emit("    mul.wide.u32 %rd_mo, %r_m, 4096; add.u64 %rd_xp, %rd_X, %rd_mo; add.u64 %rd_xp, %rd_xp, %rd_to;")
        self.emit("    mov.f32 %f_acc, 0f00000000;")
        for b in range(8):
            self.emit(f"    ld.global.ca.v4.u32 {{%r_x0,%r_x1,%r_x2,%r_x3}}, [%rd_xp+{b*16}];")
            for k in range(4):
                self.emit(f"    mov.b32 {{%h_a,%h_b}}, %r_x{k}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
                self.emit(f"    shl.b32 %r_t0, %r_w{4*b+k}, 16; mov.b32 %f_w0, %r_t0; and.b32 %r_t1, %r_w{4*b+k}, 0xFFFF0000; mov.b32 %f_w1, %r_t1;")
                self.emit("    fma.rn.f32 %f_acc, %f_a, %f_w0, %f_acc; fma.rn.f32 %f_acc, %f_b, %f_w1, %f_acc;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_acc, {off}, 31, 0xffffffff; add.f32 %f_acc, %f_acc, %f_sh;")
        l_n0 = self.lbl("rn0"); lsg = self.lbl("sg")
        self.emit(f"    setp.ne.u32 %p_n0, %r_lane, 0; @%p_n0 bra {l_n0};")
        self.emit(f"    @%p_sg bra {lsg};")
        self.emit("    mad.lo.u32 %r_li, %r_m, 256, %r_row; mul.wide.u32 %rd_lo, %r_li, 4; add.u64 %rd_lp, %rd_Log, %rd_lo; st.global.f32 [%rd_lp], %f_acc;")
        self.emit(f"    bra {l_n0};")
        self.emit(f"{lsg}:")
        self.emit_fast_sigmoid("%f_sg", "%f_acc")
        self.emit("    mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_sp, %rd_SG, %rd_m4; st.global.f32 [%rd_sp], %f_sg;")
        self.emit(f"{l_n0}:")
        self.emit("    add.u32 %r_m, %r_m, 1;")
        self.emit(f"    bra {l_rml};")
        self.emit(f"{l_rmd}:")
        self.emit("    ret;")
        self.end_kernel()

        self.begin_kernel([
            ".visible .entry router_topk8_batch(",
            "    .param .u64 p_Logits, .param .u64 p_TopIds, .param .u64 p_TopW, .param .u64 p_ZeroBO",
            ") {",
        ], smem_bytes=128)
        self.emit("    ld.param.u64 %rd_Log, [p_Logits]; ld.param.u64 %rd_Ids, [p_TopIds]; ld.param.u64 %rd_TW, [p_TopW];")
        self.emit("    mov.u32 %r_m, %ctaid.x; mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    mad.lo.u32 %r_li, %r_m, 256, %r_tid; mul.wide.u32 %rd_lo, %r_li, 4; add.u64 %rd_lp, %rd_Log, %rd_lo; ld.global.f32 %f_v, [%rd_lp];")
        self.emit("    mov.f32 %f_mx, %f_v;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_mx, {off}, 31, 0xffffffff; max.f32 %f_mx, %f_mx, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        lw = self.lbl("w1")
        self.emit(f"    @!%p_l0 bra {lw};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_mx;")
        self.emit(f"{lw}:")
        self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 %f_mx, [%rd_sm];")
        for w in range(1, 8): self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; max.f32 %f_mx, %f_mx, %f_t;")
        self.emit("    bar.sync 0;")
        self.emit("    sub.f32 %f_e, %f_v, %f_mx; mul.f32 %f_e, %f_e, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_e, %f_e; mov.f32 %f_es, %f_e;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_es, {off}, 31, 0xffffffff; add.f32 %f_es, %f_es, %f_sh;")
        lw2 = self.lbl("w2")
        self.emit(f"    @!%p_l0 bra {lw2};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_es;")
        self.emit(f"{lw2}:")
        self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 %f_es, [%rd_sm];")
        for w in range(1, 8): self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_es, %f_es, %f_t;")
        self.emit("    bar.sync 0;")
        self.emit("    rcp.approx.ftz.f32 %f_invs, %f_es; mul.f32 %f_p, %f_e, %f_invs; mov.f32 %f_tksum, 0f00000000; setp.eq.u32 %p_t0, %r_tid, 0;")
        for k in range(8):
            self.emit("    mov.f32 %f_bv, %f_p; mov.u32 %r_bi, %r_tid;")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_ov, %f_bv, {off}, 31, 0xffffffff; shfl.sync.bfly.b32 %r_oi, %r_bi, {off}, 31, 0xffffffff;")
                self.emit("    setp.gt.f32 %p_gt, %f_ov, %f_bv; setp.eq.f32 %p_eq, %f_ov, %f_bv; setp.lt.and.u32 %p_ti, %r_oi, %r_bi, %p_eq; or.pred %p_sw, %p_gt, %p_ti;")
                self.emit("    selp.f32 %f_bv, %f_ov, %f_bv, %p_sw; selp.u32 %r_bi, %r_oi, %r_bi, %p_sw;")
            lk = self.lbl(f"tk{k}")
            self.emit(f"    @!%p_l0 bra {lk};")
            self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_bv; st.shared.u32 [%rd_sm+32], %r_bi;")
            self.emit(f"{lk}:")
            self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 %f_bv, [%rd_sm]; ld.shared.u32 %r_bi, [%rd_sm+32];")
            for w in range(1, 8):
                self.emit(f"    ld.shared.f32 %f_ov, [%rd_sm+{w*4}]; ld.shared.u32 %r_oi, [%rd_sm+{32+w*4}];")
                self.emit("    setp.gt.f32 %p_gt, %f_ov, %f_bv; setp.eq.f32 %p_eq, %f_ov, %f_bv; setp.lt.and.u32 %p_ti, %r_oi, %r_bi, %p_eq; or.pred %p_sw, %p_gt, %p_ti;")
                self.emit("    selp.f32 %f_bv, %f_ov, %f_bv, %p_sw; selp.u32 %r_bi, %r_oi, %r_bi, %p_sw;")
            self.emit("    add.f32 %f_tksum, %f_tksum, %f_bv; setp.eq.u32 %p_win, %r_tid, %r_bi; selp.f32 %f_p, 0fBF800000, %f_p, %p_win;")
            ls = self.lbl(f"ts{k}")
            self.emit(f"    @!%p_t0 bra {ls};")
            self.emit(f"    st.shared.u32 [%rd_sm+{64+k*4}], %r_bi; st.shared.f32 [%rd_sm+{96+k*4}], %f_bv;")
            self.emit(f"{ls}:")
            self.emit("    bar.sync 0;")
        lex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_o, %r_tid, 8; @%p_o bra {lex};")
        self.emit("    rcp.approx.ftz.f32 %f_inv, %f_tksum; mov.u64 %rd_sm, smem; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_t4;")
        self.emit("    ld.shared.u32 %r_id, [%rd_sm+64]; ld.shared.f32 %f_w, [%rd_sm+96]; mul.f32 %f_w, %f_w, %f_inv;")
        self.emit("    mad.lo.u32 %r_oi, %r_m, 8, %r_tid; mul.wide.u32 %rd_oo, %r_oi, 4;")
        self.emit("    add.u64 %rd_p, %rd_Ids, %rd_oo; st.global.u32 [%rd_p], %r_id; add.u64 %rd_p, %rd_TW, %rd_oo; st.global.f32 [%rd_p], %f_w;")
        self.emit(f"{lex}:")
        l_nzr = self.lbl("nzrbo")
        self.emit(f"    ld.param.u64 %rd_ZB, [p_ZeroBO]; setp.eq.u64 %p_zbn, %rd_ZB, 0; @%p_zbn bra {l_nzr};")
        self.emit("    mul.wide.u32 %rd_zm, %r_m, 8192; mul.wide.u32 %rd_zt, %r_tid, 32;")
        self.emit("    add.u64 %rd_zp, %rd_ZB, %rd_zm; add.u64 %rd_zp, %rd_zp, %rd_zt;")
        self.emit("    mov.f32 %f_z, 0f00000000; st.global.v4.f32 [%rd_zp], {%f_z,%f_z,%f_z,%f_z}; st.global.v4.f32 [%rd_zp+16], {%f_z,%f_z,%f_z,%f_z};")
        self.emit(f"{l_nzr}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7h. silu_mul_f32_to_f16: Grid=(ceil(inter/256), M), Block=256 (In[M, 2*inter] f32 -> Out[M, inter] f16)
        self.begin_kernel([
            ".visible .entry silu_mul_f32_to_f16(",
            "    .param .u64 p_In, .param .u64 p_Out, .param .u32 p_Inter",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_In, [p_In]; ld.param.u64 %rd_Out, [p_Out]; ld.param.u32 %r_I, [p_Inter];")
        self.emit("    mov.u32 %r_b, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x; mad.lo.u32 %r_c, %r_b, 256, %r_tid;")
        lex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_o, %r_c, %r_I; @%p_o bra {lex};")
        self.emit("    shl.b32 %r_I2, %r_I, 1; mad.lo.u32 %r_gi, %r_m, %r_I2, %r_c; add.u32 %r_ui, %r_gi, %r_I;")
        self.emit("    mul.wide.u32 %rd_go, %r_gi, 4; add.u64 %rd_gp, %rd_In, %rd_go; ld.global.f32 %f_g, [%rd_gp]; st.global.f32 [%rd_gp], 0f00000000;")
        self.emit("    mul.wide.u32 %rd_uo, %r_ui, 4; add.u64 %rd_up, %rd_In, %rd_uo; ld.global.f32 %f_u, [%rd_up]; st.global.f32 [%rd_up], 0f00000000;")
        self.emit_fast_silu("%f_a", "%f_g", "%f_t")
        self.emit("    mul.f32 %f_a, %f_a, %f_u; cvt.rn.f16.f32 %h_o, %f_a;")
        self.emit("    mad.lo.u32 %r_oi, %r_m, %r_I, %r_c; mul.wide.u32 %rd_oo, %r_oi, 2; add.u64 %rd_op, %rd_Out, %rd_oo; st.global.u16 [%rd_op], %h_o;")
        self.emit(f"{lex}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7i. scale_rows_f32: Grid=(8, M), Block=256 -> Y[m, d] *= s[m] (D=2048!)
        self.begin_kernel([
            ".visible .entry scale_rows_f32(",
            "    .param .u64 p_Y, .param .u64 p_S",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_Y, [p_Y]; ld.param.u64 %rd_S, [p_S];")
        self.emit("    mov.u32 %r_b, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_sp, %rd_S, %rd_m4; ld.global.ca.f32 %f_s, [%rd_sp];")
        self.emit("    mad.lo.u32 %r_d, %r_b, 256, %r_tid; mad.lo.u32 %r_i, %r_m, 2048, %r_d; mul.wide.u32 %rd_o, %r_i, 4;")
        self.emit("    add.u64 %rd_yp, %rd_Y, %rd_o; ld.global.f32 %f_v, [%rd_yp]; mul.f32 %f_v, %f_v, %f_s; st.global.f32 [%rd_yp], %f_v;")
        self.emit("    ret;")
        self.end_kernel()

        # 7j. gdn_pre_batch: Grid=(96, 1, 1), Block=128
        #     Reads ConvStIn[8192,3], loops m=0..M-1 writing Q[M,2048], K[M,2048], V[M,4096], Dec[M,32], Bet[M,32] AND ConvStOut[8192,3]!
        #     Also saves ConvStHist[M, 8192, 3]? Even simpler: we also expose gdn_conv_commit(QKVZ, ConvStIn, n_acc)!
        self.begin_kernel([
            ".visible .entry gdn_pre_batch(",
            "    .param .u64 p_HIn, .param .u64 p_ABW, .param .u64 p_ALog, .param .u64 p_DtBias,",
            "    .param .u64 p_QKVZ, .param .u64 p_ConvW, .param .u64 p_ConvStIn, .param .u64 p_ConvStOut,",
            "    .param .u64 p_QOut, .param .u64 p_KOut, .param .u64 p_VOut, .param .u64 p_Decay, .param .u64 p_Beta, .param .u32 p_M",
            ") {",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_HIn, [p_HIn]; ld.param.u64 %rd_ABW, [p_ABW]; ld.param.u64 %rd_ALog, [p_ALog]; ld.param.u64 %rd_DtB, [p_DtBias];")
        self.emit("    ld.param.u64 %rd_QKVZ, [p_QKVZ]; ld.param.u64 %rd_CW, [p_ConvW]; ld.param.u64 %rd_CSI, [p_ConvStIn]; ld.param.u64 %rd_CSO, [p_ConvStOut];")
        self.emit("    ld.param.u64 %rd_QO, [p_QOut]; ld.param.u64 %rd_KO, [p_KOut]; ld.param.u64 %rd_VO, [p_VOut];")
        self.emit("    ld.param.u64 %rd_Dec, [p_Decay]; ld.param.u64 %rd_Bet, [p_Beta]; ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        l_cb = self.lbl("cb"); l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_cb, %r_cta, 32; @%p_cb bra {l_cb};")

        # CTAs 0..31: loop m=0..M-1 computing decay[m, cta] & beta[m, cta]
        self.emit("    mul.wide.u32 %rd_ar, %r_cta, 4096; mul.wide.u32 %rd_to, %r_tid, 32;")
        self.emit("    add.u64 %rd_ap, %rd_ABW, %rd_ar; add.u64 %rd_ap, %rd_ap, %rd_to; add.u64 %rd_bp, %rd_ap, 131072;")
        # Load a,b weights ONCE into registers across all M tokens!
        self.emit("    ld.global.ca.v4.u32 {%r_a0,%r_a1,%r_a2,%r_a3}, [%rd_ap]; ld.global.ca.v4.u32 {%r_a4,%r_a5,%r_a6,%r_a7}, [%rd_ap+16];")
        self.emit("    ld.global.ca.v4.u32 {%r_b0,%r_b1,%r_b2,%r_b3}, [%rd_bp]; ld.global.ca.v4.u32 {%r_b4,%r_b5,%r_b6,%r_b7}, [%rd_bp+16];")
        self.emit("    mul.wide.u32 %rd_ho, %r_cta, 4; add.u64 %rd_p, %rd_ALog, %rd_ho; ld.global.ca.f32 %f_al, [%rd_p];")
        self.emit("    add.u64 %rd_p, %rd_DtB, %rd_ho; ld.global.ca.f32 %f_dtb, [%rd_p];")
        self.emit("    mul.f32 %f_ea, %f_al, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_ea, %f_ea;")

        self.emit("    mov.u32 %r_m, 0;")
        l_ml = self.lbl("abml")
        self.emit(f"{l_ml}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_m, %r_M; @%p_d bra {l_ex};")
        self.emit("    mul.wide.u32 %rd_mo, %r_m, 4096; add.u64 %rd_xp, %rd_HIn, %rd_mo; add.u64 %rd_xp, %rd_xp, %rd_to;")
        self.emit("    mov.f32 %f_da, 0f00000000; mov.f32 %f_db, 0f00000000;")
        for blk, base in ((0, 0), (16, 4)):
            self.emit(f"    ld.global.ca.v4.u32 {{%r_x0,%r_x1,%r_x2,%r_x3}}, [%rd_xp+{blk}];")
            for k in range(4):
                self.emit(f"    mov.b32 {{%h_x0,%h_x1}}, %r_x{k}; cvt.f32.f16 %f_x0, %h_x0; cvt.f32.f16 %f_x1, %h_x1;")
                self.emit(f"    shl.b32 %r_t0, %r_a{base+k}, 16; mov.b32 %f_w0, %r_t0; and.b32 %r_t1, %r_a{base+k}, 0xFFFF0000; mov.b32 %f_w1, %r_t1;")
                self.emit("    fma.rn.f32 %f_da, %f_x0, %f_w0, %f_da; fma.rn.f32 %f_da, %f_x1, %f_w1, %f_da;")
                self.emit(f"    shl.b32 %r_t0, %r_b{base+k}, 16; mov.b32 %f_w0, %r_t0; and.b32 %r_t1, %r_b{base+k}, 0xFFFF0000; mov.b32 %f_w1, %r_t1;")
                self.emit("    fma.rn.f32 %f_db, %f_x0, %f_w0, %f_db; fma.rn.f32 %f_db, %f_x1, %f_w1, %f_db;")
        for acc, sm_o in (("%f_da", 0), ("%f_db", 16)):
            for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, {acc}, {off}, 31, 0xffffffff; add.f32 {acc}, {acc}, %f_sh;")
            self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
            lw = self.lbl("abw")
            self.emit(f"    @!%p_l0 bra {lw};")
            self.emit(f"    mov.u64 %rd_sm, smem+{sm_o}; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], {acc};")
            self.emit(f"{lw}:")
        self.emit("    bar.sync 0; setp.eq.u32 %p_t0, %r_tid, 0;")
        l_n0 = self.lbl("abn0")
        self.emit(f"    @!%p_t0 bra {l_n0};")
        self.emit("    mov.u64 %rd_sm, smem; ld.shared.f32 %f_da, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_da, %f_da, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+8]; add.f32 %f_da, %f_da, %f_t; ld.shared.f32 %f_t, [%rd_sm+12]; add.f32 %f_da, %f_da, %f_t;")
        self.emit("    ld.shared.f32 %f_db, [%rd_sm+16]; ld.shared.f32 %f_t, [%rd_sm+20]; add.f32 %f_db, %f_db, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+24]; add.f32 %f_db, %f_db, %f_t; ld.shared.f32 %f_t, [%rd_sm+28]; add.f32 %f_db, %f_db, %f_t;")
        self.emit_fast_sigmoid("%f_beta", "%f_db")
        self.emit("    add.f32 %f_z, %f_da, %f_dtb; setp.gt.f32 %p_sp, %f_z, 0f41A00000;")
        self.emit("    mul.f32 %f_e, %f_z, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_e, %f_e; add.f32 %f_e, %f_e, 0f3F800000; lg2.approx.ftz.f32 %f_e, %f_e;")
        self.emit("    mul.f32 %f_sp, %f_e, 0f3F317218; selp.f32 %f_sp, %f_z, %f_sp, %p_sp;")
        self.emit("    mul.f32 %f_g, %f_ea, %f_sp; neg.f32 %f_g, %f_g; mul.f32 %f_dec, %f_g, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_dec, %f_dec;")
        self.emit("    mad.lo.u32 %r_di, %r_m, 32, %r_cta; mul.wide.u32 %rd_do, %r_di, 4;")
        self.emit("    add.u64 %rd_p, %rd_Dec, %rd_do; st.global.f32 [%rd_p], %f_dec;")
        self.emit("    add.u64 %rd_p, %rd_Bet, %rd_do; st.global.f32 [%rd_p], %f_beta;")
        self.emit(f"{l_n0}:")
        self.emit("    bar.sync 0; add.u32 %r_m, %r_m, 1;")
        self.emit(f"    bra {l_ml};")

        # CTAs 32..95: 64 heads of 128 channels — hold s0, s1, s2 AND w0..w3 in REGISTERS across all M tokens!
        self.emit(f"{l_cb}:")
        self.emit("    sub.u32 %r_chb, %r_cta, 32; mad.lo.u32 %r_ch, %r_chb, 128, %r_tid;")
        self.emit("    mul.wide.u32 %rd_cso, %r_ch, 12; add.u64 %rd_csi, %rd_CSI, %rd_cso; add.u64 %rd_cso2, %rd_CSO, %rd_cso;")
        self.emit("    ld.global.f32 %f_s0, [%rd_csi]; ld.global.f32 %f_s1, [%rd_csi+4]; ld.global.f32 %f_s2, [%rd_csi+8];")
        self.emit("    mul.wide.u32 %rd_cwo, %r_ch, 8; add.u64 %rd_cwp, %rd_CW, %rd_cwo; ld.global.v2.u32 {%r_w01, %r_w23}, [%rd_cwp];")
        self.emit("    shl.b32 %r_t, %r_w01, 16; mov.b32 %f_w0, %r_t; and.b32 %r_t, %r_w01, 0xFFFF0000; mov.b32 %f_w1, %r_t;")
        self.emit("    shl.b32 %r_t, %r_w23, 16; mov.b32 %f_w2, %r_t; and.b32 %r_t, %r_w23, 0xFFFF0000; mov.b32 %f_w3, %r_t;")
        self.emit("    setp.ge.u32 %p_v, %r_chb, 32; setp.lt.u32 %p_q, %r_chb, 16;")
        self.emit("    mov.u32 %r_m, 0;")
        l_cml = self.lbl("cml"); l_cmd = self.lbl("cmd")
        self.emit(f"{l_cml}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_m, %r_M; @%p_d bra {l_cmd};")
        self.emit("    mad.lo.u32 %r_qi, %r_m, 12288, %r_ch; mul.wide.u32 %rd_qo, %r_qi, 4; add.u64 %rd_qp, %rd_QKVZ, %rd_qo;")
        self.emit("    ld.global.f32 %f_x, [%rd_qp];")
        self.emit("    mul.f32 %f_co, %f_s0, %f_w0; fma.rn.f32 %f_co, %f_s1, %f_w1, %f_co; fma.rn.f32 %f_co, %f_s2, %f_w2, %f_co; fma.rn.f32 %f_co, %f_x, %f_w3, %f_co;")
        self.emit("    mov.f32 %f_s0, %f_s1; mov.f32 %f_s1, %f_s2; mov.f32 %f_s2, %f_x;")
        self.emit_fast_silu("%f_co", "%f_co", "%f_tm")
        l_qk = self.lbl("qk"); l_cnxt = self.lbl("cnxt")
        self.emit(f"    @!%p_v bra {l_qk};")
        self.emit("    sub.u32 %r_vc, %r_ch, 4096; mad.lo.u32 %r_vi, %r_m, 4096, %r_vc; mul.wide.u32 %rd_vo, %r_vi, 4;")
        self.emit("    add.u64 %rd_vp, %rd_VO, %rd_vo; st.global.f32 [%rd_vp], %f_co;")
        self.emit(f"    bra {l_cnxt};")
        self.emit(f"{l_qk}:")
        self.emit("    mul.f32 %f_sq, %f_co, %f_co;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_sq, {off}, 31, 0xffffffff; add.f32 %f_sq, %f_sq, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        lqw = self.lbl("qw")
        self.emit(f"    @!%p_l0 bra {lqw};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_sq;")
        self.emit(f"{lqw}:")
        self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 %f_sq, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+8]; add.f32 %f_sq, %f_sq, %f_t; ld.shared.f32 %f_t, [%rd_sm+12]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq; mul.f32 %f_co, %f_co, %f_rn;")
        l_isk = self.lbl("isk")
        self.emit(f"    @!%p_q bra {l_isk};")
        self.emit("    mul.f32 %f_co, %f_co, 0f3DB504F3; mad.lo.u32 %r_oi, %r_m, 2048, %r_ch; mul.wide.u32 %rd_oo, %r_oi, 4;")
        self.emit("    add.u64 %rd_op, %rd_QO, %rd_oo; st.global.f32 [%rd_op], %f_co;")
        self.emit(f"    bra {l_cnxt};")
        self.emit(f"{l_isk}:")
        self.emit("    sub.u32 %r_kc, %r_ch, 2048; mad.lo.u32 %r_oi, %r_m, 2048, %r_kc; mul.wide.u32 %rd_oo, %r_oi, 4;")
        self.emit("    add.u64 %rd_op, %rd_KO, %rd_oo; st.global.f32 [%rd_op], %f_co;")
        self.emit(f"{l_cnxt}:")
        self.emit("    bar.sync 0; add.u32 %r_m, %r_m, 1;")
        self.emit(f"    bra {l_cml};")
        self.emit(f"{l_cmd}:")
        self.emit("    st.global.f32 [%rd_cso2], %f_s0; st.global.f32 [%rd_cso2+4], %f_s1; st.global.f32 [%rd_cso2+8], %f_s2;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7k. gdn_conv_commit: Grid=(64, 1, 1), Block=128 -> advances ConvStIn[8192,3] by exact n_acc steps from saved QKVZ[M, 12288]!
        self.begin_kernel([
            ".visible .entry gdn_conv_commit(",
            "    .param .u64 p_QKVZ, .param .u64 p_ConvSt, .param .u32 p_NAcc",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_QKVZ, [p_QKVZ]; ld.param.u64 %rd_CS, [p_ConvSt]; ld.param.u32 %r_N, [p_NAcc];")
        self.emit("    mov.u32 %r_b, %ctaid.x; mov.u32 %r_tid, %tid.x; mad.lo.u32 %r_ch, %r_b, 128, %r_tid;")
        self.emit("    mul.wide.u32 %rd_cso, %r_ch, 12; add.u64 %rd_csp, %rd_CS, %rd_cso;")
        self.emit("    ld.global.f32 %f_s0, [%rd_csp]; ld.global.f32 %f_s1, [%rd_csp+4]; ld.global.f32 %f_s2, [%rd_csp+8];")
        self.emit("    mov.u32 %r_m, 0;")
        ll = self.lbl("cl"); ld = self.lbl("cd")
        self.emit(f"{ll}:")
        self.emit(f"    setp.ge.u32 %p_d, %r_m, %r_N; @%p_d bra {ld};")
        self.emit("    mad.lo.u32 %r_qi, %r_m, 12288, %r_ch; mul.wide.u32 %rd_qo, %r_qi, 4; add.u64 %rd_qp, %rd_QKVZ, %rd_qo;")
        self.emit("    ld.global.f32 %f_x, [%rd_qp]; mov.f32 %f_s0, %f_s1; mov.f32 %f_s1, %f_s2; mov.f32 %f_s2, %f_x;")
        self.emit(f"    add.u32 %r_m, %r_m, 1; bra {ll};")
        self.emit(f"{ld}:")
        self.emit("    st.global.f32 [%rd_csp], %f_s0; st.global.f32 [%rd_csp+4], %f_s1; st.global.f32 [%rd_csp+8], %f_s2;")
        self.emit("    ret;")
        self.end_kernel()

        # 7l. gdn_delta_recur_multi_{bf16,f32}: Grid=(256, 1, 1), Block=128
        #     Reads S_in ONCE into 16 regs/thread, runs m=0..M-1 in registers writing CoreOut[m] (if CoreOut!=0!),
        #     writes S_out ONCE! Works for BOTH verify (S_in -> S_end, CoreOut!=0) AND commit (S_in -> S_in, CoreOut==0)!!
        for state_bf16 in (True, False):
            kname = "gdn_delta_recur_multi_bf16" if state_bf16 else "gdn_delta_recur_multi_f32"
            elem_b = 2 if state_bf16 else 4
            row_b = 128 * elem_b
            head_b = 128 * row_b
            self.begin_kernel([
                f".visible .entry {kname}(",
                "    .param .u64 p_SIn, .param .u64 p_SOut,",
                "    .param .u64 p_Q, .param .u64 p_K, .param .u64 p_V, .param .u64 p_Dec, .param .u64 p_Bet,",
                "    .param .u64 p_CoreOut, .param .u32 p_M",
                ") {",
            ], smem_bytes=1536)
            self.emit("    ld.param.u64 %rd_SI, [p_SIn]; ld.param.u64 %rd_SO, [p_SOut];")
            self.emit("    ld.param.u64 %rd_Q, [p_Q]; ld.param.u64 %rd_K, [p_K]; ld.param.u64 %rd_V, [p_V];")
            self.emit("    ld.param.u64 %rd_Dec, [p_Dec]; ld.param.u64 %rd_Bet, [p_Bet]; ld.param.u64 %rd_CO, [p_CoreOut];")
            self.emit("    ld.param.u32 %r_M, [p_M];")
            self.emit("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_tid, %tid.x;")
            self.emit("    shr.u32 %r_vh, %r_cta, 3; and.b32 %r_vb, %r_cta, 7; shr.u32 %r_kh, %r_vh, 1;")
            self.emit("    shr.u32 %r_kg, %r_tid, 4; and.b32 %r_vl, %r_tid, 15; shl.b32 %r_kbase, %r_kg, 4;")
            self.emit("    shl.b32 %r_vc, %r_vb, 4; add.u32 %r_vc, %r_vc, %r_vl;")

            # Load S_in[vh, kbase..kbase+15, vc] ONCE -> %f_s0..15!
            self.emit(f"    mul.wide.u32 %rd_vho, %r_vh, {head_b}; mul.wide.u32 %rd_kbo, %r_kbase, {row_b}; mul.wide.u32 %rd_vco, %r_vc, {elem_b};")
            self.emit("    add.u64 %rd_spi, %rd_SI, %rd_vho; add.u64 %rd_spi, %rd_spi, %rd_kbo; add.u64 %rd_spi, %rd_spi, %rd_vco;")
            self.emit("    add.u64 %rd_spo, %rd_SO, %rd_vho; add.u64 %rd_spo, %rd_spo, %rd_kbo; add.u64 %rd_spo, %rd_spo, %rd_vco;")
            for i in range(16):
                if state_bf16:
                    self.emit(f"    ld.global.cs.u16 %r_sb, [%rd_spi+{i*row_b}]; shl.b32 %r_sb, %r_sb, 16; mov.b32 %f_s{i}, %r_sb;")
                else:
                    self.emit(f"    ld.global.cs.f32 %f_s{i}, [%rd_spi+{i*row_b}];")

            self.emit("    setp.ne.u64 %p_wco, %rd_CO, 0;")
            self.emit("    mov.u32 %r_m, 0;")
            l_ml = self.lbl("gml"); l_md = self.lbl("gmd")
            self.emit(f"{l_ml}:")
            self.emit(f"    setp.ge.u32 %p_d, %r_m, %r_M; @%p_d bra {l_md};")

            # Load q[m, kh, tid] & k[m, kh, tid] into smem[0..511] and smem[512..1023]
            self.emit("    mad.lo.u32 %r_qki, %r_m, 2048, %r_tid; mad.lo.u32 %r_qki, %r_kh, 128, %r_qki; mul.wide.u32 %rd_qko, %r_qki, 4;")
            self.emit("    add.u64 %rd_qp, %rd_Q, %rd_qko; add.u64 %rd_kp, %rd_K, %rd_qko;")
            self.emit("    ld.global.ca.f32 %f_qv, [%rd_qp]; ld.global.ca.f32 %f_kv, [%rd_kp];")
            self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_sm, %rd_sm, %rd_t4;")
            self.emit("    st.shared.f32 [%rd_sm], %f_qv; st.shared.f32 [%rd_sm+512], %f_kv;")
            self.emit("    bar.sync 0;")

            self.emit("    mad.lo.u32 %r_di, %r_m, 32, %r_vh; mul.wide.u32 %rd_do, %r_di, 4;")
            self.emit("    add.u64 %rd_p, %rd_Dec, %rd_do; ld.global.ca.f32 %f_dec, [%rd_p];")
            self.emit("    add.u64 %rd_p, %rd_Bet, %rd_do; ld.global.ca.f32 %f_bet, [%rd_p];")
            self.emit("    mad.lo.u32 %r_vi, %r_m, 4096, %r_vc; mad.lo.u32 %r_vi, %r_vh, 128, %r_vi; mul.wide.u32 %rd_vo, %r_vi, 4;")
            self.emit("    add.u64 %rd_vp, %rd_V, %rd_vo; ld.global.ca.f32 %f_v, [%rd_vp];")

            # Decay + pred_v = sum_k S * k
            self.emit("    mov.u64 %rd_sk, smem+512; mul.wide.u32 %rd_k4, %r_kbase, 4; add.u64 %rd_sk, %rd_sk, %rd_k4;")
            self.emit("    mov.f32 %f_kv_p, 0f00000000;")
            for i in range(16):
                self.emit(f"    mul.f32 %f_s{i}, %f_s{i}, %f_dec; ld.shared.f32 %f_k{i}, [%rd_sk+{i*4}]; fma.rn.f32 %f_kv_p, %f_s{i}, %f_k{i}, %f_kv_p;")
            self.emit("    mov.u64 %rd_sr, smem+1024; add.u64 %rd_sr, %rd_sr, %rd_t4; st.shared.f32 [%rd_sr], %f_kv_p;")
            self.emit("    bar.sync 0;")
            self.emit("    mov.u64 %rd_sv, smem+1024; mul.wide.u32 %rd_vl4, %r_vl, 4; add.u64 %rd_sv, %rd_sv, %rd_vl4;")
            self.emit("    ld.shared.f32 %f_pv, [%rd_sv];")
            for g in range(1, 8): self.emit(f"    ld.shared.f32 %f_t, [%rd_sv+{g*64}]; add.f32 %f_pv, %f_pv, %f_t;")
            self.emit("    sub.f32 %f_dv, %f_v, %f_pv; mul.f32 %f_dv, %f_dv, %f_bet;")

            # Update S += k * dv AND compute o = sum_k S * q
            self.emit("    mov.u64 %rd_sq, smem; add.u64 %rd_sq, %rd_sq, %rd_k4; mov.f32 %f_op, 0f00000000;")
            for i in range(16):
                self.emit(f"    fma.rn.f32 %f_s{i}, %f_k{i}, %f_dv, %f_s{i}; ld.shared.f32 %f_qt, [%rd_sq+{i*4}]; fma.rn.f32 %f_op, %f_s{i}, %f_qt, %f_op;")
            l_nwo = self.lbl("nwo")
            self.emit(f"    @!%p_wco bra {l_nwo};")
            self.emit("    bar.sync 0; st.shared.f32 [%rd_sr], %f_op; bar.sync 0;")
            self.emit("    setp.eq.u32 %p_k0, %r_kg, 0;")
            self.emit(f"    @!%p_k0 bra {l_nwo};")
            self.emit("    ld.shared.f32 %f_o, [%rd_sv];")
            for g in range(1, 8): self.emit(f"    ld.shared.f32 %f_t, [%rd_sv+{g*64}]; add.f32 %f_o, %f_o, %f_t;")
            self.emit("    add.u64 %rd_cop, %rd_CO, %rd_vo; st.global.f32 [%rd_cop], %f_o;")
            self.emit(f"{l_nwo}:")
            self.emit("    bar.sync 0; add.u32 %r_m, %r_m, 1;")
            self.emit(f"    bra {l_ml};")
            self.emit(f"{l_md}:")

            # Write S_out ONCE!
            for i in range(16):
                if state_bf16:
                    self.emit(f"    cvt.rn.bf16.f32 %h_sb, %f_s{i}; st.global.cs.u16 [%rd_spo+{i*row_b}], %h_sb;")
                else:
                    self.emit(f"    st.global.cs.f32 [%rd_spo+{i*row_b}], %f_s{i};")
            self.emit("    ret;")
            self.end_kernel()

        # 7m. gdn_gnorm_batch: Grid=(32, M, 1), Block=128 (standard RMSNorm w*norm * sigmoid(z)!)
        self.begin_kernel([
            ".visible .entry gdn_gnorm_batch(",
            "    .param .u64 p_CoreOut, .param .u64 p_QKVZ, .param .u64 p_NormW, .param .u64 p_OutF16, .param .u64 p_ZeroBO",
            ") {",
        ], smem_bytes=16)
        self.emit("    ld.param.u64 %rd_CO, [p_CoreOut]; ld.param.u64 %rd_QKVZ, [p_QKVZ]; ld.param.u64 %rd_NW, [p_NormW]; ld.param.u64 %rd_Out, [p_OutF16];")
        self.emit("    mov.u32 %r_h, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    mad.lo.u32 %r_ci, %r_m, 4096, %r_tid; mad.lo.u32 %r_ci, %r_h, 128, %r_ci; mul.wide.u32 %rd_co, %r_ci, 4;")
        self.emit("    add.u64 %rd_cp, %rd_CO, %rd_co; ld.global.f32 %f_x, [%rd_cp];")
        self.emit("    mad.lo.u32 %r_zi, %r_m, 12288, %r_tid; mad.lo.u32 %r_zi, %r_h, 128, %r_zi; add.u32 %r_zi, %r_zi, 8192;")
        self.emit("    mul.wide.u32 %rd_zo, %r_zi, 4; add.u64 %rd_zp, %rd_QKVZ, %rd_zo; ld.global.f32 %f_z, [%rd_zp];")
        self.emit("    mul.f32 %f_sq, %f_x, %f_x;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_sq, {off}, 31, 0xffffffff; add.f32 %f_sq, %f_sq, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        lw = self.lbl("gw")
        self.emit(f"    @!%p_l0 bra {lw};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_sq;")
        self.emit(f"{lw}:")
        self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 %f_sq, [%rd_sm]; ld.shared.f32 %f_t, [%rd_sm+4]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    ld.shared.f32 %f_t, [%rd_sm+8]; add.f32 %f_sq, %f_sq, %f_t; ld.shared.f32 %f_t, [%rd_sm+12]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    mul.f32 %f_sq, %f_sq, 0f3C000000; add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq;")
        self.emit("    mul.wide.u32 %rd_w2, %r_tid, 2; add.u64 %rd_wp, %rd_NW, %rd_w2; ld.global.u16 %r_wb, [%rd_wp]; shl.b32 %r_wb, %r_wb, 16; mov.b32 %f_w, %r_wb;")
        self.emit("    mul.f32 %f_x, %f_x, %f_rn; mul.f32 %f_x, %f_x, %f_w;")
        self.emit_fast_sigmoid("%f_sg", "%f_z")
        self.emit("    mul.f32 %f_x, %f_x, %f_sg; cvt.rn.f16.f32 %h_o, %f_x;")
        self.emit("    mul.wide.u32 %rd_oo, %r_ci, 2; add.u64 %rd_op, %rd_Out, %rd_oo; st.global.u16 [%rd_op], %h_o;")
        l_nz = self.lbl("nzbo")
        self.emit(f"    setp.ge.u32 %p_nz, %r_tid, 64; @%p_nz bra {l_nz};")
        self.emit(f"    ld.param.u64 %rd_ZB, [p_ZeroBO]; setp.eq.u64 %p_zbn, %rd_ZB, 0; @%p_zbn bra {l_nz};")
        self.emit("    mad.lo.u32 %r_zi2, %r_m, 2048, %r_tid; mad.lo.u32 %r_zi2, %r_h, 64, %r_zi2;")
        self.emit("    mul.wide.u32 %rd_zo2, %r_zi2, 4; add.u64 %rd_zp2, %rd_ZB, %rd_zo2; st.global.f32 [%rd_zp2], 0f00000000;")
        self.emit(f"{l_nz}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7n. qsa_norm_rope_kv_batch: Grid=(20, M, 1), Block=256 (writes KV at pos + m!)
        self.begin_kernel([
            ".visible .entry qsa_norm_rope_kv_batch(",
            "    .param .u64 p_QKV, .param .u64 p_QNorm, .param .u64 p_KNorm, .param .u64 p_Cos, .param .u64 p_Sin,",
            "    .param .u64 p_PosPtr, .param .u64 p_QOut, .param .u64 p_GateOut, .param .u64 p_KCache, .param .u64 p_VCache",
            ") {",
        ], smem_bytes=288)
        self.emit("    ld.param.u64 %rd_QKV, [p_QKV]; ld.param.u64 %rd_QN, [p_QNorm]; ld.param.u64 %rd_KN, [p_KNorm];")
        self.emit("    ld.param.u64 %rd_Cos, [p_Cos]; ld.param.u64 %rd_Sin, [p_Sin]; ld.param.u64 %rd_PP, [p_PosPtr]; ld.global.ca.u32 %r_pos0, [%rd_PP];")
        self.emit("    ld.param.u64 %rd_QO, [p_QOut]; ld.param.u64 %rd_GO, [p_GateOut]; ld.param.u64 %rd_KC, [p_KCache]; ld.param.u64 %rd_VC, [p_VCache];")
        self.emit("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; add.u32 %r_pos, %r_pos0, %r_m;")
        self.emit("    mul.wide.u32 %rd_qm, %r_m, 36864; add.u64 %rd_QKVm, %rd_QKV, %rd_qm;")  # 9216*4
        lv = self.lbl("vb"); lex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_v, %r_cta, 18; @%p_v bra {lv};")
        self.emit("    setp.lt.u32 %p_q, %r_cta, 16;")
        lk = self.lbl("kl"); ld = self.lbl("dl")
        self.emit(f"    @!%p_q bra {lk};")
        self.emit("    mad.lo.u32 %r_qi, %r_cta, 512, %r_tid; mul.wide.u32 %rd_qo, %r_qi, 4; add.u64 %rd_qp, %rd_QKVm, %rd_qo;")
        self.emit("    ld.global.f32 %f_x, [%rd_qp]; ld.global.f32 %f_g, [%rd_qp+1024];")
        self.emit("    mad.lo.u32 %r_gi, %r_m, 4096, %r_tid; mad.lo.u32 %r_gi, %r_cta, 256, %r_gi; mul.wide.u32 %rd_go, %r_gi, 4;")
        self.emit("    add.u64 %rd_gp, %rd_GO, %rd_go; st.global.f32 [%rd_gp], %f_g; mov.u64 %rd_nw, %rd_QN;")
        self.emit(f"    bra {ld};")
        self.emit(f"{lk}:")
        self.emit("    sub.u32 %r_kh, %r_cta, 16; mad.lo.u32 %r_ki, %r_kh, 256, %r_tid; add.u32 %r_ki, %r_ki, 8192;")
        self.emit("    mul.wide.u32 %rd_ko, %r_ki, 4; add.u64 %rd_kp, %rd_QKVm, %rd_ko; ld.global.f32 %f_x, [%rd_kp]; mov.u64 %rd_nw, %rd_KN;")
        self.emit(f"{ld}:")
        self.emit("    mul.f32 %f_sq, %f_x, %f_x;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_sq, {off}, 31, 0xffffffff; add.f32 %f_sq, %f_sq, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        lw = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {lw};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_sq;")
        self.emit(f"{lw}:")
        self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 %f_sq, [%rd_sm];")
        for w in range(1, 8): self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_sq, %f_sq, %f_t;")
        self.emit("    mul.f32 %f_sq, %f_sq, 0f3B800000; add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq;")
        self.emit("    mul.wide.u32 %rd_w2, %r_tid, 2; add.u64 %rd_p, %rd_nw, %rd_w2; ld.global.u16 %r_wb, [%rd_p];")
        self.emit("    shl.b32 %r_wb, %r_wb, 16; mov.b32 %f_w, %r_wb; add.f32 %f_w, %f_w, 0f3F800000; mul.f32 %f_x, %f_x, %f_rn; mul.f32 %f_x, %f_x, %f_w;")
        self.emit("    setp.lt.u32 %p_r64, %r_tid, 64;")
        ln1 = self.lbl("nr1"); ln2 = self.lbl("nr2")
        self.emit(f"    @!%p_r64 bra {ln1};")
        self.emit("    mov.u64 %rd_rs, smem+32; mul.wide.u32 %rd_to, %r_tid, 4; add.u64 %rd_rs, %rd_rs, %rd_to; st.shared.f32 [%rd_rs], %f_x;")
        self.emit(f"{ln1}:")
        self.emit("    bar.sync 0;")
        self.emit(f"    @!%p_r64 bra {ln2};")
        self.emit("    and.b32 %r_ri, %r_tid, 31; mad.lo.u32 %r_ci, %r_pos, 32, %r_ri; mul.wide.u32 %rd_co, %r_ci, 4;")
        self.emit("    add.u64 %rd_cp, %rd_Cos, %rd_co; ld.global.ca.f32 %f_c, [%rd_cp]; add.u64 %rd_sp, %rd_Sin, %rd_co; ld.global.ca.f32 %f_s, [%rd_sp];")
        self.emit("    xor.b32 %r_pt, %r_tid, 32; mov.u64 %rd_rs, smem+32; mul.wide.u32 %rd_po, %r_pt, 4; add.u64 %rd_rs, %rd_rs, %rd_po; ld.shared.f32 %f_xp, [%rd_rs];")
        self.emit("    setp.lt.u32 %p_lo, %r_tid, 32; neg.f32 %f_xpn, %f_xp; selp.f32 %f_xp, %f_xpn, %f_xp, %p_lo;")
        self.emit("    mul.f32 %f_x, %f_x, %f_c; fma.rn.f32 %f_x, %f_xp, %f_s, %f_x;")
        self.emit(f"{ln2}:")
        lwk = self.lbl("wk")
        self.emit(f"    @!%p_q bra {lwk};")
        self.emit("    mad.lo.u32 %r_qi2, %r_m, 4096, %r_tid; mad.lo.u32 %r_qi2, %r_cta, 256, %r_qi2; mul.wide.u32 %rd_qo2, %r_qi2, 4;")
        self.emit("    add.u64 %rd_op, %rd_QO, %rd_qo2; st.global.f32 [%rd_op], %f_x;")
        self.emit(f"    bra {lex};")
        self.emit(f"{lwk}:")
        self.emit("    sub.u32 %r_kh, %r_cta, 16; mad.lo.u32 %r_kci, %r_pos, 512, %r_tid; mad.lo.u32 %r_kci, %r_kh, 256, %r_kci;")
        self.emit("    mul.wide.u32 %rd_kco, %r_kci, 2; add.u64 %rd_kcp, %rd_KC, %rd_kco; cvt.rn.f16.f32 %h_k, %f_x; st.global.u16 [%rd_kcp], %h_k;")
        self.emit(f"    bra {lex};")
        self.emit(f"{lv}:")
        self.emit("    sub.u32 %r_vh, %r_cta, 18; mad.lo.u32 %r_vi, %r_vh, 256, %r_tid; add.u32 %r_vi, %r_vi, 8704;")
        self.emit("    mul.wide.u32 %rd_vo, %r_vi, 4; add.u64 %rd_vp, %rd_QKVm, %rd_vo; ld.global.f32 %f_v, [%rd_vp]; cvt.rn.f16.f32 %h_v, %f_v;")
        self.emit("    mad.lo.u32 %r_vci, %r_pos, 512, %r_tid; mad.lo.u32 %r_vci, %r_vh, 256, %r_vci; mul.wide.u32 %rd_vco, %r_vci, 2;")
        self.emit("    add.u64 %rd_vcp, %rd_VC, %rd_vco; st.global.u16 [%rd_vcp], %h_v;")
        self.emit(f"{lex}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7o. qsa_flash_causal_batch: Grid=(16, M, 1), Block=256 (attends causally 0 .. pos0 + m!)
        self.begin_kernel([
            ".visible .entry qsa_flash_causal_batch(",
            "    .param .u64 p_Q, .param .u64 p_Gate, .param .u64 p_KCache, .param .u64 p_VCache,",
            "    .param .u64 p_PosPtr, .param .u64 p_OutF16, .param .u64 p_ZeroBO",
            ") {",
        ], smem_bytes=8256)
        self.emit("    ld.param.u64 %rd_Q, [p_Q]; ld.param.u64 %rd_G, [p_Gate]; ld.param.u64 %rd_KC, [p_KCache]; ld.param.u64 %rd_VC, [p_VCache];")
        self.emit("    ld.param.u64 %rd_PP, [p_PosPtr]; ld.global.ca.u32 %r_pos0, [%rd_PP]; ld.param.u64 %rd_Out, [p_OutF16];")
        self.emit("    mov.u32 %r_qh, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_kvh, %r_qh, 3; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    add.u32 %r_slen, %r_pos0, %r_m; add.u32 %r_slen, %r_slen, 1;")
        self.emit("    mad.lo.u32 %r_qhb, %r_m, 16, %r_qh; mul.wide.u32 %rd_qh, %r_qhb, 1024; mul.wide.u32 %rd_lo, %r_lane, 32;")
        self.emit("    add.u64 %rd_qp, %rd_Q, %rd_qh; add.u64 %rd_qp, %rd_qp, %rd_lo;")
        self.emit("    ld.global.v4.f32 {%f_q0,%f_q1,%f_q2,%f_q3}, [%rd_qp]; ld.global.v4.f32 {%f_q4,%f_q5,%f_q6,%f_q7}, [%rd_qp+16];")
        for i in range(8): self.emit(f"    mul.f32 %f_q{i}, %f_q{i}, 0f3D800000; mov.f32 %f_o{i}, 0f00000000;")
        self.emit("    mov.f32 %f_m, 0fFF7FFFFF; mov.f32 %f_l, 0f00000000;")
        self.emit("    mul.wide.u32 %rd_kvho, %r_kvh, 512; mul.wide.u32 %rd_llo, %r_lane, 16; mul.wide.u32 %rd_wo, %r_wid, 1024;")
        self.emit("    add.u64 %rd_kp, %rd_KC, %rd_kvho; add.u64 %rd_kp, %rd_kp, %rd_llo; add.u64 %rd_kp, %rd_kp, %rd_wo;")
        self.emit("    add.u64 %rd_vp, %rd_VC, %rd_kvho; add.u64 %rd_vp, %rd_vp, %rd_llo; add.u64 %rd_vp, %rd_vp, %rd_wo;")
        self.emit("    mov.u32 %r_s, %r_wid;")
        lsl = self.lbl("sl"); lsd = self.lbl("sd")
        self.emit(f"{lsl}:")
        self.emit(f"    setp.ge.u32 %p_s, %r_s, %r_slen; @%p_s bra {lsd};")
        self.emit("    ld.global.ca.v4.u32 {%r_k0,%r_k1,%r_k2,%r_k3}, [%rd_kp]; ld.global.ca.v4.u32 {%r_v0,%r_v1,%r_v2,%r_v3}, [%rd_vp];")
        self.emit("    mov.f32 %f_dot, 0f00000000;")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_a,%h_b}}, %r_k{k}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            self.emit(f"    fma.rn.f32 %f_dot, %f_q{2*k}, %f_a, %f_dot; fma.rn.f32 %f_dot, %f_q{2*k+1}, %f_b, %f_dot;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_dot, {off}, 31, 0xffffffff; add.f32 %f_dot, %f_dot, %f_sh;")
        self.emit("    max.f32 %f_mn, %f_m, %f_dot; sub.f32 %f_dm, %f_m, %f_mn; mul.f32 %f_dm, %f_dm, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_al, %f_dm;")
        self.emit("    sub.f32 %f_dp, %f_dot, %f_mn; mul.f32 %f_dp, %f_dp, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_p, %f_dp;")
        self.emit("    fma.rn.f32 %f_l, %f_l, %f_al, %f_p; mov.f32 %f_m, %f_mn;")
        for k in range(4):
            self.emit(f"    mov.b32 {{%h_a,%h_b}}, %r_v{k}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            self.emit(f"    mul.f32 %f_o{2*k}, %f_o{2*k}, %f_al; fma.rn.f32 %f_o{2*k}, %f_p, %f_a, %f_o{2*k};")
            self.emit(f"    mul.f32 %f_o{2*k+1}, %f_o{2*k+1}, %f_al; fma.rn.f32 %f_o{2*k+1}, %f_p, %f_b, %f_o{2*k+1};")
        self.emit(f"    add.u64 %rd_kp, %rd_kp, 8192; add.u64 %rd_vp, %rd_vp, 8192; add.u32 %r_s, %r_s, 8; bra {lsl};")
        self.emit(f"{lsd}:")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_swo, %r_wid, 1024; add.u64 %rd_smo, %rd_sm, %rd_swo; add.u64 %rd_smo, %rd_smo, %rd_lo;")
        self.emit("    st.shared.v4.f32 [%rd_smo], {%f_o0,%f_o1,%f_o2,%f_o3}; st.shared.v4.f32 [%rd_smo+16], {%f_o4,%f_o5,%f_o6,%f_o7};")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        lnml = self.lbl("nml")
        self.emit(f"    @!%p_l0 bra {lnml};")
        self.emit("    mul.wide.u32 %rd_w4, %r_wid, 4; add.u64 %rd_smm, %rd_sm, %rd_w4; st.shared.f32 [%rd_smm+8192], %f_m; st.shared.f32 [%rd_smm+8224], %f_l;")
        self.emit(f"{lnml}:")
        self.emit("    bar.sync 0; ld.shared.f32 %f_gm, [%rd_sm+8192];")
        for w in range(1, 8): self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{8192+w*4}]; max.f32 %f_gm, %f_gm, %f_t;")
        self.emit("    mov.f32 %f_gl, 0f00000000; mov.f32 %f_go, 0f00000000; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_od, %rd_sm, %rd_t4;")
        for w in range(8):
            self.emit(f"    ld.shared.f32 %f_mw, [%rd_sm+{8192+w*4}]; ld.shared.f32 %f_lw, [%rd_sm+{8224+w*4}]; ld.shared.f32 %f_ow, [%rd_od+{w*1024}];")
            self.emit("    sub.f32 %f_d, %f_mw, %f_gm; mul.f32 %f_d, %f_d, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_sc, %f_d;")
            self.emit("    fma.rn.f32 %f_gl, %f_lw, %f_sc, %f_gl; fma.rn.f32 %f_go, %f_ow, %f_sc, %f_go;")
        self.emit("    rcp.approx.ftz.f32 %f_invl, %f_gl; mul.f32 %f_go, %f_go, %f_invl;")
        self.emit("    add.u64 %rd_gp, %rd_G, %rd_qh; add.u64 %rd_gp, %rd_gp, %rd_t4; ld.global.f32 %f_gv, [%rd_gp];")
        self.emit_fast_sigmoid("%f_sg", "%f_gv")
        self.emit("    mul.f32 %f_go, %f_go, %f_sg; cvt.rn.f16.f32 %h_out, %f_go;")
        self.emit("    mad.lo.u32 %r_oi, %r_qhb, 256, %r_tid; mul.wide.u32 %rd_oo, %r_oi, 2; add.u64 %rd_outp, %rd_Out, %rd_oo; st.global.u16 [%rd_outp], %h_out;")
        l_nzq = self.lbl("nzqbo")
        self.emit(f"    setp.ge.u32 %p_nz, %r_tid, 128; @%p_nz bra {l_nzq};")
        self.emit(f"    ld.param.u64 %rd_ZB, [p_ZeroBO]; setp.eq.u64 %p_zbn, %rd_ZB, 0; @%p_zbn bra {l_nzq};")
        self.emit("    mad.lo.u32 %r_zi2, %r_m, 2048, %r_tid; mad.lo.u32 %r_zi2, %r_qh, 128, %r_zi2;")
        self.emit("    mul.wide.u32 %rd_zo2, %r_zi2, 4; add.u64 %rd_zp2, %rd_ZB, %rd_zo2; st.global.f32 [%rd_zp2], 0f00000000;")
        self.emit(f"{l_nzq}:")
        self.emit("    ret;")
        self.end_kernel()

        # 7p. mtp_pre_fc_norm_batch: Grid=(5, M, 1), Block=256
        #     cta.x == 0: Gemma RMSNorm on emb[m, 0..2047] (from X4_emb[m, 0]) -> OutF16[m, 0]
        #     cta.x in 1..4: Gemma RMSNorm on multi_hidden[m, s, 0..2047] -> OutF16[m, s+1] (stride 5*2048!)
        #     Wait: even cleaner, write EmbNorm[M, 2048] f16 AND HidNorm[M*4, 2048] f16 separately!
        self.begin_kernel([
            ".visible .entry mtp_pre_fc_norm_batch(",
            "    .param .u64 p_EmbX4, .param .u64 p_MultiHid, .param .u64 p_NormEmb, .param .u64 p_NormHid,",
            "    .param .u64 p_EmbOut, .param .u64 p_HidOut",
            ") {",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_EX, [p_EmbX4]; ld.param.u64 %rd_MH, [p_MultiHid];")
        self.emit("    ld.param.u64 %rd_NE, [p_NormEmb]; ld.param.u64 %rd_NH, [p_NormHid];")
        self.emit("    ld.param.u64 %rd_EO, [p_EmbOut]; ld.param.u64 %rd_HO, [p_HidOut];")
        self.emit("    mov.u32 %r_b, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    mul.wide.u32 %rd_t16, %r_tid, 16; mul.wide.u32 %rd_t8, %r_tid, 8;")
        l_hid = self.lbl("hid"); l_go = self.lbl("go")
        self.emit(f"    setp.ne.u32 %p_h, %r_b, 0; @%p_h bra {l_hid};")
        self.emit("    mul.wide.u32 %rd_xm, %r_m, 32768; add.u64 %rd_xp, %rd_EX, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    add.u64 %rd_wp, %rd_NE, %rd_t8; mul.wide.u32 %rd_om, %r_m, 4096; add.u64 %rd_op, %rd_EO, %rd_om; add.u64 %rd_op, %rd_op, %rd_t8;")
        self.emit(f"    bra {l_go};")
        self.emit(f"{l_hid}:")
        self.emit("    sub.u32 %r_s, %r_b, 1; mul.wide.u32 %rd_xm, %r_m, 32768; mul.wide.u32 %rd_xs, %r_s, 8192;")
        self.emit("    add.u64 %rd_xp, %rd_MH, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    mul.wide.u32 %rd_ws, %r_s, 4096; add.u64 %rd_wp, %rd_NH, %rd_ws; add.u64 %rd_wp, %rd_wp, %rd_t8;")
        self.emit("    mul.wide.u32 %rd_om, %r_m, 16384; add.u64 %rd_op, %rd_HO, %rd_om; add.u64 %rd_op, %rd_op, %rd_ws; add.u64 %rd_op, %rd_op, %rd_t8;")
        self.emit(f"{l_go}:")
        self.emit("    ld.global.v4.f32 {%f_x0,%f_x1,%f_x2,%f_x3}, [%rd_xp]; ld.global.v4.f32 {%f_x4,%f_x5,%f_x6,%f_x7}, [%rd_xp+4096];")
        self.emit("    mul.f32 %f_ss, %f_x0, %f_x0;")
        for i in range(1, 8): self.emit(f"    fma.rn.f32 %f_ss, %f_x{i}, %f_x{i}, %f_ss;")
        for off in (16, 8, 4, 2, 1): self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_ss, {off}, 31, 0xffffffff; add.f32 %f_ss, %f_ss, %f_sh;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        lw = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {lw};")
        self.emit("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], %f_ss;")
        self.emit(f"{lw}:")
        self.emit("    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 %f_ss, [%rd_sm];")
        for w in range(1, 8): self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 %f_ss, %f_ss, %f_t;")
        self.emit("    mul.f32 %f_ss, %f_ss, 0f3A000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.f32 %f_rr, %f_ss;")
        for hi, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.v2.u32 {{%r_w0,%r_w1}}, [%rd_wp+{boff}];")
            for k in range(4):
                wr = "%r_w0" if k < 2 else "%r_w1"
                self.emit(f"    shl.b32 %r_t, {wr}, 16;" if k % 2 == 0 else f"    and.b32 %r_t, {wr}, 0xFFFF0000;")
                self.emit(f"    mov.b32 %f_w, %r_t; add.f32 %f_w, %f_w, 0f3F800000; mul.f32 %f_v, %f_x{hi+k}, %f_rr; mul.f32 %f_v, %f_v, %f_w; cvt.rn.f16.f32 %h_o{k%2}, %f_v;")
                if k % 2 == 1: self.emit(f"    mov.b32 %r_o{k//2}, {{%h_o0, %h_o1}};")
            self.emit(f"    st.global.v2.u32 [%rd_op+{boff}], {{%r_o0, %r_o1}};")
        self.emit("    ret;")
        self.end_kernel()

        # 7q. mtp_combine_x4_batch: Grid=(4, M, 1), Block=256 -> X4[m, s, d] = FCEmb[m, d] + FCHid[m, s, d]
        self.begin_kernel([
            ".visible .entry mtp_combine_x4_batch(",
            "    .param .u64 p_FCEmb, .param .u64 p_FCHid, .param .u64 p_X4Out",
            ") {",
        ])
        self.emit("    ld.param.u64 %rd_FE, [p_FCEmb]; ld.param.u64 %rd_FH, [p_FCHid]; ld.param.u64 %rd_Out, [p_X4Out];")
        self.emit("    mov.u32 %r_s, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x; mul.wide.u32 %rd_t16, %r_tid, 16;")
        self.emit("    mul.wide.u32 %rd_em, %r_m, 8192; add.u64 %rd_ep, %rd_FE, %rd_em; add.u64 %rd_ep, %rd_ep, %rd_t16;")
        self.emit("    mul.wide.u32 %rd_hm, %r_m, 32768; mul.wide.u32 %rd_hs, %r_s, 8192;")
        self.emit("    add.u64 %rd_hp, %rd_FH, %rd_hm; add.u64 %rd_hp, %rd_hp, %rd_hs; add.u64 %rd_hp, %rd_hp, %rd_t16;")
        self.emit("    add.u64 %rd_op, %rd_Out, %rd_hm; add.u64 %rd_op, %rd_op, %rd_hs; add.u64 %rd_op, %rd_op, %rd_t16;")
        for boff in (0, 4096):
            self.emit(f"    ld.global.v4.f32 {{%f_a0,%f_a1,%f_a2,%f_a3}}, [%rd_ep+{boff}]; ld.global.v4.f32 {{%f_b0,%f_b1,%f_b2,%f_b3}}, [%rd_hp+{boff}];")
            for k in range(4): self.emit(f"    add.f32 %f_a{k}, %f_a{k}, %f_b{k};")
            self.emit(f"    st.global.v4.f32 [%rd_op+{boff}], {{%f_a0,%f_a1,%f_a2,%f_a3}};")
        self.emit("    ret;")
        self.end_kernel()

    def build(self):
        return "\n".join(self.out)


import os as _os_bf
_THIS_DIR_BF = _os_bf.path.dirname(_os_bf.path.abspath(__file__))
if _THIS_DIR_BF not in sys.path:
    sys.path.insert(0, _THIS_DIR_BF)
from gen_ptx_batch_fast import BatchFastMixin as _BatchFastMixin
from gen_ptx_tree_spec import TreeSpecMixin as _TreeSpecMixin
from gen_ptx_batch_opt8 import BatchOpt8Mixin as _BatchOpt8Mixin
from gen_ptx_moe_opt8 import MoeOpt8Mixin as _MoeOpt8Mixin
from gen_ptx_batch_opt9 import BatchOpt9Mixin as _BatchOpt9Mixin
from gen_ptx_batch_opt9b import BatchOpt9bMixin as _BatchOpt9bMixin
from gen_ptx_lm_opt9 import LmOpt9Mixin as _LmOpt9Mixin
from gen_ptx_tree_opt9 import TreeOpt9Mixin as _TreeOpt9Mixin


class PTXBuilder(
    _TreeOpt9Mixin,
    _LmOpt9Mixin,
    _BatchOpt9bMixin,
    _BatchOpt9Mixin,
    _MoeOpt8Mixin,
    _BatchOpt8Mixin,
    _TreeSpecMixin,
    _BatchFastMixin,
    _BasePTXBuilder,
):
    pass

if __name__ == "__main__":
    b = PTXBuilder()
    b.emit_gemm_w8_mma()
    b.emit_gemm_w8_mma_sk()
    b.emit_gemm_w8_mma_sk_scale()
    b.emit_gemm_w8_mma_sk_part()
    b.emit_gemm_w4_mma()
    b.emit_gemm_w4_mma_sk()
    b.emit_gemm_w4_mma_sk_part()
    b.emit_reduce_splitk_f32_ordered()
    b.emit_hc_up_mix_mma()
    b.emit_moe_group_experts()
    b.emit_moe_w13_dedup_mma()
    b.emit_moe_w2_dedup_mma()
    b.emit_moe_w2_dedup_mma_slots()
    b.emit_moe_reduce_slots9_f32()
    b.emit_lm_head_batch()
    b.emit_support_batch()
    b.emit_all_batch_fast()
    b.emit_all_tree_spec()
    b.emit_all_batch_opt8()
    b.emit_all_moe_opt8()
    b.emit_all_batch_opt9()
    b.emit_all_batch_opt9b()
    b.emit_all_lm_opt9()
    b.emit_all_tree_opt9()
    ptx = b.build()
    import os as _os
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _ptx_p = _os.path.join(_here, "kernels_batch_sm86.ptx")
    _cubin_p = _os.path.join(_here, "kernels_batch_sm86.cubin")
    open(_ptx_p, "w").write(ptx)
    print(f"Wrote {_ptx_p} ({len(ptx.splitlines())} lines)")
    if shutil.which("ptxas") is None:
        print("ptxas not found on PATH; skipped .cubin assembly.")
    else:
        r = subprocess.run(["ptxas", "-O3", "-arch=sm_86", "-v", _ptx_p, "-o", _cubin_p],
                           capture_output=True, text=True)
        print(r.stderr)
        if r.returncode != 0:
            sys.exit(r.returncode)
        print("ASSEMBLED kernels_batch_sm86.cubin OK!")
