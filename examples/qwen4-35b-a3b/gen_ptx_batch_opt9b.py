"""Additive SM86 batch kernels. Mix BatchOpt9bMixin into the batch builder
with BatchFastMixin, BatchOpt8Mixin, MoeOpt8Mixin and BatchOpt9Mixin.

All blocks are (128, 1, 1), with no dynamic shared memory. Zero the u32
counters once. Give overlapping launches separate scratch and counters.
The HC entry requires cooperative launch. See its argument list below.
"""

__all__ = ("BatchOpt9bMixin", "HC_ALL_GRID_X", "HC_ALL_BLOCK_X", "HC_ALL_SMEM")

HC_ALL_GRID_X = 82
HC_ALL_BLOCK_X = 128
_X_TILE = 16 * 272                 # [16, 128] halves plus 16 B skew per row
_GEMM_SMEM = 2 * _X_TILE
HC_ALL_SMEM = _GEMM_SMEM + 3 * 512  # retain both activated tiles during mixing


class BatchOpt9bMixin:
    def emit_all_batch_opt9b(self):
        self.emit_hc_cn_down_up_fused_m16()
        self.emit_gemm_w4_mma_sk_det_fused()
        self.emit_moe_w13_dedup_mma_f16_cs()
        self.emit_moe_w2_dedup_mma_slots_f16_cs()
        self.emit_gemm_w8_mma_cs_m16()
        self.emit_gemm_w4_mma_cs_m16()
        self.emit_hc_up_mix_mma_wave_w4()

    def _opt9b_begin(self, name, groups, smem, limit, threads=128):
        """Preserve positional types and load each phase's arguments on demand."""
        types = {arg: ty for ty, names in groups for arg in names.split()}
        params = ",\n".join(f"    .param .{ty} p_{arg}" for arg, ty in types.items())
        self.begin_kernel([f".visible .entry {name}(", params, ")", f".reqntid {threads}, 1, 1",
                           f".maxnreg {limit}", "{"], smem_bytes=smem)

        def load(names):
            for arg in names.split():
                ty = types[arg]
                reg = "rd" if ty == "u64" else "r"
                dst = "Out" if arg == "HCRaw" else arg
                self.emit(f"    ld.param.{ty} %{reg}_{dst}, [p_{arg}];")
        return load

    # ---- Dense GEMMs -------------------------------------------------------
    def _opt9b_dot(self, fmt, prefetch=False):
        """Consume one bank of lane-direct W/S. Keep rounding at G32 or G128."""
        e = self.emit
        w8 = fmt == "w8"
        bias = "0x64806480" if w8 else "0x64086408"
        e(f"    mov.b32 %r_bias16, {bias};")
        for k in range(8):
            if k == 0 or (not w8 and k % 2 == 0):
                self._fast_zero("c")
            word = k if w8 else k // 2
            self._fast_unpack(fmt, f"%r_w{word}", k % 2)
            last = k == 7 if w8 else k % 2 == 1
            if last:
                if w8:
                    self._fast_bf_pair("%r_s0", "%f_sc0", "%f_sc1")
                else:
                    # Two consecutive u32s hold four BF16 scales for one column.
                    for col in (0, 1):
                        src = f"%r_s{2 * col + k // 4}"
                        if k % 4 == 1:
                            e(f"    shl.b32 %r_bits, {src}, 16;")
                        else:
                            e(f"    and.b32 %r_bits, {src}, 0xffff0000;")
                        e(f"    mov.b32 %f_sc{col}, %r_bits;")
            if k == 7 and prefetch:
                # The last B and scales are decoded. Refill the same bank while
                # the last ldmatrix, MMA, scale and next X barrier are pending.
                wb, sb = (1024, 16) if w8 else (512, 64)
                e(f"    add.u64 %rd_wp, %rd_wp, {wb}; add.u64 %rd_sp, %rd_sp, {sb};")
                self._fast_weights(fmt, pred="%p_more")
            self._mo8_mma(k)
            if last:
                for i in range(4):
                    e(f"    fma.rn.f32 %f_acc{i}, %f_c{i}, %f_sc{i % 2}, %f_acc{i};")

    def _opt9b_dense_loop(self, fmt):
        """Nonempty [kt,end). Two X stages, one W/S bank and one barrier per tile."""
        e = self.emit
        self._fast_weight_base(fmt)
        self._fast_weights(fmt)
        e("    and.b32 %r_col, %r_tid, 15; shl.b32 %r_col, %r_col, 4; shr.u32 %r_row, %r_tid, 4;")
        e("    mad.lo.u32 %r_dst0, %r_row, 272, %r_col; add.u32 %r_dst0, %r_dst0, %r_sm;")
        # ldmatrix addresses for the four 8x8 quadrants in MMA A order.
        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lc, %r_lane, 4;")
        e("    mad.lo.u32 %r_ld0, %r_lr, 272, %r_sm; mad.lo.u32 %r_ld0, %r_lc, 16, %r_ld0;")
        e("    mad.lo.u32 %r_kbyte, %r_kt, 256, %r_col; shl.b32 %r_pitch, %r_KT, 8;")
        for hi in (0, 8):
            e(f"    add.u32 %r_local, %r_row, {hi}; setp.lt.u32 %p_ok, %r_local, %r_rows;")
            e(f"    selp.u32 %r_size{hi}, 16, 0, %p_ok; add.u32 %r_m, %r_m0, %r_local;")
            e("    @!%p_ok mov.u32 %r_m, 0; mul.wide.u32 %rd_row, %r_m, %r_pitch;")
            e(f"    add.u64 %rd_src, %rd_X, %rd_row; mad.wide.u32 %rd_x{hi}, %r_kbyte, 1, %rd_src;")

        def stage(guard=""):
            for hi in (0, 8):
                e(f"    {guard}cp.async.cg.shared.global [%r_dst+{hi * 272}], [%rd_x{hi}], 16, %r_size{hi};")
            e("    cp.async.commit_group;")

        loop = self.lbl("cs_k")
        e("    mov.u32 %r_stage, 0; mov.u32 %r_dst, %r_dst0;")
        stage()
        e(f"{loop}:")
        e("    add.u32 %r_ldm, %r_ld0, %r_stage;")
        e(f"    xor.b32 %r_stage, %r_stage, {_X_TILE}; add.u32 %r_dst, %r_dst0, %r_stage;")
        e("    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, %r_end;")
        e("    add.u64 %rd_x0, %rd_x0, 256; add.u64 %rd_x8, %rd_x8, 256;")
        e("    cp.async.wait_group 0; bar.sync 0;")
        stage("@%p_more ")
        self._opt9b_dot(fmt, prefetch=True)
        e(f"    @%p_more bra {loop};")

    def _opt9b_publish(self, done):
        """Store [sk,m,n]. The last CTA in (mb,bx) folds split 0 through SK-1."""
        e = self.emit
        ticket = self.lbl("sk_ticket")
        e("    mul.wide.u32 %rd_stride, %r_M, %r_N; shl.b64 %rd_stride, %rd_stride, 2;")
        e(f"    @%p_tail bra {ticket};")
        e("    cvt.u64.u32 %rd_split, %r_sk; mul.lo.u64 %rd_off, %rd_split, %rd_stride;")
        e("    add.u64 %rd_Y, %rd_Partials, %rd_off;")
        self.emit_mma_store_c("%rd_Y", "%r_m0", "%r_M", "%r_nt", "%r_N")
        e(f"{ticket}:")
        e("    mov.u32 %r_grid, %nctaid.x; mad.lo.u32 %r_ci, %r_mb, %r_grid, %r_bx;")
        e("    mad.wide.u32 %rd_cnt, %r_ci, 4, %rd_Cnt;")
        # The CTA barrier before the acq_rel ticket also retires all X readers.
        self._opt9_ticket("%rd_cnt", "%r_SK", 0)
        e(f"    @!%p_lastcta bra {done};")
        self._opt8_finish_splitk()
        e("    bar.sync 0; @%p_leader st.release.gpu.global.u32 [%rd_cnt], 0;")

    def _opt9b_gemm(self, fmt, split=False):
        if split:
            groups = (("u64", "W S X Partials Out Cnt"), ("u32", "M NT KT KPerSplit SK"))
            load = self._opt9b_begin("gemm_w4_mma_sk_det_fused", groups, _GEMM_SMEM, 48)
        else:
            args = "M NT KT OutF16" if fmt == "w8" else "M NT KT"
            groups = (("u64", "W S X Y"), ("u32", args))
            load = self._opt9b_begin(f"gemm_{fmt}_mma_cs_m16", groups, _GEMM_SMEM, 48)
        e = self.emit
        load("M NT KT")
        self._fast_lanes()
        self._fast_sm()
        if split:
            load("KPerSplit SK")
            e("    mov.u32 %r_mb, %ctaid.z; mov.u32 %r_sk, %ctaid.y;")
            e("    setp.ge.u32 %p_oob, %r_sk, %r_SK; @%p_oob ret;")
            e("    mul.wide.u32 %rd_start, %r_sk, %r_KPerSplit; cvt.u64.u32 %rd_lim, %r_KT;")
            e("    min.u64 %rd_start, %rd_start, %rd_lim; cvt.u32.u64 %r_kt, %rd_start;")
            e("    sub.u32 %r_left, %r_KT, %r_kt; min.u32 %r_left, %r_left, %r_KPerSplit;")
            e("    add.u32 %r_end, %r_kt, %r_left;")
        else:
            e("    mov.u32 %r_mb, %ctaid.y; mov.u32 %r_kt, 0; mov.u32 %r_end, %r_KT;")
        e("    shl.b32 %r_m0, %r_mb, 4; sub.u32 %r_rows, %r_M, %r_m0;")
        e("    setp.ge.u32 %p_oob, %r_m0, %r_M; @%p_oob ret;")
        e("    mad.lo.u32 %r_nt, %r_bx, 4, %r_wid; setp.ge.u32 %p_tail, %r_nt, %r_NT;")
        e("    @%p_tail mov.u32 %r_nt, 0;")
        self._fast_zero("acc")
        store = self.lbl("cs_store")
        # An empty split must still publish zeros and take a ticket.
        e(f"    setp.ge.u32 %p_empty, %r_kt, %r_end; @%p_empty bra {store};")
        load("W S X")
        self._opt9b_dense_loop(fmt)
        e(f"{store}:")
        # Recompute output coordinates here to keep them out of the K loop.
        self._fast_lanes()
        load("M NT")
        e("    mad.lo.u32 %r_nt, %r_bx, 4, %r_wid; shl.b32 %r_N, %r_NT, 3;")
        e("    setp.ge.u32 %p_tail, %r_nt, %r_NT;")
        if split:
            load("Partials Out Cnt SK")
            self._fast_sm()
            e("    mov.u32 %r_mb, %ctaid.z; mov.u32 %r_sk, %ctaid.y; shl.b32 %r_m0, %r_mb, 4;")
            done = self.lbl("sk_done")
            self._opt9b_publish(done)
            e(f"{done}:")
        else:
            e("    @%p_tail ret;")
            e("    mov.u32 %r_mb, %ctaid.y; shl.b32 %r_m0, %r_mb, 4;")
            load("Y OutF16" if fmt == "w8" else "Y")
            out_type = "%r_OutF16" if fmt == "w8" else None
            self.emit_mma_store_c("%rd_Y", "%r_m0", "%r_M", "%r_nt", "%r_N", out_type)
        e("    ret;")
        self.end_kernel()

    def emit_gemm_w4_mma_sk_det_fused(self):
        """W8 deterministic ABI. Grid (ceil(NT/4), SK, ceil(M/16)).
        Cnt[z,x] is u32, Partials[SK,M,8*NT] and Out[M,8*NT] are f32.
        """
        self._opt9b_gemm("w4", split=True)

    def emit_gemm_w8_mma_cs_m16(self):
        """gemm_w8_mma_db ABI. Grid (ceil(NT/4), ceil(M/16), 1)."""
        self._opt9b_gemm("w8")

    def emit_gemm_w4_mma_cs_m16(self):
        """gemm_w4_mma_db ABI. Grid (ceil(NT/4), ceil(M/16), 1)."""
        self._opt9b_gemm("w4")

    # ---- Cooperative HC ----------------------------------------------------
    def _opt9b_grid_barrier(self, counter):
        """One distinct counter per phase. Every CTA arrives, even idle CTAs."""
        e = self.emit
        wait, ready = self.lbl("hc_wait"), self.lbl("hc_ready")
        e("    bar.sync 0; setp.ne.u32 %p_peer, %r_tid, 0;")
        e(f"    @%p_peer bra {ready};")
        # Each leader observes its own increment or a later modification.
        # Only the last arrival can write zero, after acquiring every producer.
        e(f"    atom.acq_rel.gpu.global.add.u32 %r_prev, [{counter}], 1;")
        e(f"    setp.eq.u32 %p_last, %r_prev, {HC_ALL_GRID_X - 1};")
        e(f"    @%p_last st.release.gpu.global.u32 [{counter}], 0; @%p_last bra {ready};")
        e(f"{wait}:")
        e(f"    ld.acquire.gpu.global.u32 %r_seen, [{counter}];")
        e(f"    setp.ne.u32 %p_wait, %r_seen, 0; @%p_wait bra {wait};")
        e(f"{ready}:")
        e("    bar.sync 0;")

    def _opt9b_hc_activate(self):
        """CTA 0 writes injection. Stage SiLU(raw / 4) once for all up tiles."""
        e = self.emit
        skip = self.lbl("hc_no_inj")
        e("    shr.u32 %r_m, %r_tid, 2; setp.eq.u32 %p_inj, %r_bx, 0;")
        e("    setp.eq.and.u32 %p_inj, %r_SN, 264, %p_inj;")
        e(f"    setp.lt.and.u32 %p_inj, %r_m, %r_M, %p_inj; @!%p_inj bra {skip};")
        e("    mad.lo.u32 %r_idx, %r_m, 264, %r_tid4; mad.wide.u32 %rd_p, %r_idx, 4, %rd_Out;")
        e("    ld.global.cs.f32 %f_v, [%rd_p+1024]; mul.rn.f32 %f_v, %f_v, 0f3E800000;")
        self.emit_fast_sigmoid("%f_g", "%f_v")
        e("    mul.rn.f32 %f_g, %f_g, 0f40000000; mad.wide.u32 %rd_p, %r_tid, 4, %rd_Inj;")
        e("    st.global.wb.f32 [%rd_p], %f_g;")
        e(f"{skip}:")
        e("    shr.u32 %r_m, %r_tid, 3; and.b32 %r_c, %r_tid, 7; shl.b32 %r_c, %r_c, 2;")
        e("    mad.lo.u32 %r_idx, %r_m, %r_SN, %r_c; mad.wide.u32 %rd_raw, %r_idx, 4, %rd_Out;")
        e("    mad.lo.u32 %r_dst, %r_m, 272, %r_sm; mad.lo.u32 %r_dst, %r_c, 2, %r_dst;")
        e("    setp.lt.u32 %p_in, %r_m, %r_M;")
        for stripe in range(8):
            self._fast_zero("raw")
            e(f"    @%p_in ld.global.cs.v4.f32 {{%f_raw0,%f_raw1,%f_raw2,%f_raw3}}, [%rd_raw+{128 * stripe}];")
            for i in range(4):
                e(f"    mul.rn.f32 %f_raw{i}, %f_raw{i}, 0f3E800000;")
                self.emit_fast_silu("%f_act", f"%f_raw{i}", "%f_tmp")
                e(f"    cvt.rn.f16.f32 %h_act{i}, %f_act;")
            off = (stripe // 4) * _X_TILE + (stripe % 4) * 64
            e("    mov.b32 %r_h0, {%h_act0,%h_act1}; mov.b32 %r_h1, {%h_act2,%h_act3};")
            e(f"    st.shared.v2.u32 [%r_dst+{off}], {{%r_h0,%r_h1}};")
        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lc, %r_lane, 4;")
        e("    mad.lo.u32 %r_ld0, %r_lr, 272, %r_sm; mad.lo.u32 %r_ld0, %r_lc, 16, %r_ld0;")
        e("    bar.sync 0;")

    def _opt9b_hc_mix(self):
        """Warp 0 keeps its own stream and folds the other three in order."""
        e = self.emit
        e("    mad.lo.u32 %r_pair, %r_bx, 4, %r_tid4; setp.ne.u32 %p_peer, %r_wid, 0;")
        e("    mad.lo.u32 %r_prod, %r_lane, 8, %r_sm;")
        e(f"    add.u32 %r_prod, %r_prod, {_GEMM_SMEM - 512};")
        e("    mad.lo.u32 %r_slot, %r_wid, 512, %r_prod;")
        for row in (0, 1):
            skip = self.lbl("hc_skip_row")
            e(f"    add.u32 %r_row{row}, %r_gid, {8 * row};")
            e(f"    setp.ge.u32 %p_tail{row}, %r_row{row}, %r_M; @%p_tail{row} bra {skip};")
            e(f"    mad.lo.u32 %r_idx, %r_row{row}, 4, %r_wid; mad.lo.u32 %r_idx, %r_idx, 1024, %r_pair;")
            e("    mad.wide.u32 %rd_p, %r_idx, 4, %rd_XN; ld.global.cs.u32 %r_x, [%rd_p];")
            e("    mov.b32 {%h_x0,%h_x1}, %r_x;")
            for j in range(2):
                i = 2 * row + j
                self.emit_fast_sigmoid("%f_gate", f"%f_acc{i}")
                e(f"    cvt.f32.f16 %f_x, %h_x{j}; mul.rn.f32 %f_acc{i}, %f_gate, %f_x;")
            e(f"    @%p_peer st.shared.v2.f32 [%r_slot+{256 * row}], {{%f_acc{2 * row},%f_acc{2 * row + 1}}};")
            e(f"{skip}:")
        done = self.lbl("hc_next")
        e(f"    bar.sync 0; @%p_peer bra {done};")
        for row in (0, 1):
            e(f"    @%p_tail{row} bra {done};")
            for stream in (1, 2, 3):
                e(f"    ld.shared.v2.f32 {{%f_t0,%f_t1}}, [%r_prod+{512 * stream + 256 * row}];")
                for j in range(2):
                    i = 2 * row + j
                    e(f"    add.rn.f32 %f_acc{i}, %f_acc{i}, %f_t{j};")
            for j in range(2):
                e(f"    mul.rn.f32 %f_y, %f_acc{2 * row + j}, 0f3E800000; cvt.rn.f16.f32 %h_y{j}, %f_y;")
            e(f"    mov.b32 %r_y, {{%h_y0,%h_y1}}; mad.lo.u32 %r_idx, %r_row{row}, 1024, %r_pair;")
            e("    mad.wide.u32 %rd_p, %r_idx, 4, %rd_Mixed; st.global.wb.u32 [%rd_p], %r_y;")
        e(f"{done}:")

    def emit_hc_cn_down_up_fused_m16(self):
        """cuLaunchCooperativeKernel only, grid (82,1,1), block (128,1,1).
        Verify cooperative launch support and that SM count times active blocks
        per SM for this entry (128 threads, zero dynamic smem) is at least 82.

        Positional ABI, extending hc_cn_down_fused_m16 at the end
          u64 X4 BO Inj NormW XN W S Partials HCRaw Cnt cnt_cn
          u32 Mode BOSK M NT SK
          u64 UW US Mixed cnt_down
          u32 SN
        HCRaw is the old Out slot, required f32[M,SN]. W/S are down weights.
        M=1..16, NT=32 or 33, SK=8, SN=8*NT. Mode 0 skips BO, 1 folds
        BO[BOSK,M,2048], 2 folds BO[M,9,2048]. SN=256 leaves Inj unchanged.
        Partials[8,M,SN] may alias BO. Cnt[ceil(NT/4)], cnt_cn and cnt_down
        are disjoint u32 counters. Both grid barriers are single-use.
        """
        groups = (("u64", "X4 BO Inj NormW XN W S Partials HCRaw Cnt cnt_cn"),
                  ("u32", "Mode BOSK M NT SK"), ("u64", "UW US Mixed cnt_down"), ("u32", "SN"))
        load = self._opt9b_begin("hc_cn_down_up_fused_m16", groups, HC_ALL_SMEM, 96, HC_ALL_BLOCK_X)
        e = self.emit
        load("M NT SK SN")
        self._fast_lanes()
        self._fast_sm()
        # Reject a bad launch uniformly, before any counter or output changes.
        e("    mov.u32 %r_gx, %nctaid.x; mov.u32 %r_gy, %nctaid.y; mov.u32 %r_gz, %nctaid.z;")
        e(f"    setp.ne.u32 %p_bad, %r_gx, {HC_ALL_GRID_X};")
        e("    setp.ne.or.u32 %p_bad, %r_gy, 1, %p_bad; setp.ne.or.u32 %p_bad, %r_gz, 1, %p_bad;")
        e("    sub.u32 %r_mm, %r_M, 1; setp.ge.or.u32 %p_bad, %r_mm, 16, %p_bad;")
        e("    sub.u32 %r_nn, %r_NT, 32; setp.gt.or.u32 %p_bad, %r_nn, 1, %p_bad;")
        e("    shl.b32 %r_N, %r_NT, 3; setp.ne.or.u32 %p_bad, %r_SN, %r_N, %p_bad;")
        e("    setp.ne.or.u32 %p_bad, %r_SK, 8, %p_bad; @%p_bad ret;")
        cn, down, up = self.lbl("hc_cn"), self.lbl("hc_down"), self.lbl("hc_up")
        e("    shl.b32 %r_producers, %r_M, 2;")
        e(f"    setp.ge.u32 %p_idle, %r_bx, %r_producers; @%p_idle bra {cn};")
        load("X4 BO Inj NormW XN Mode BOSK")
        self._opt9_cn()
        e(f"{cn}:")
        load("cnt_cn")
        self._opt9b_grid_barrier("%rd_cnt_cn")

        # Eight consecutive CTAs per 32-column block. Idle CTAs join the
        # second barrier too. The last split per block owns its ordered sum.
        e("    and.b32 %r_sk, %r_bx, 7; shr.u32 %r_bx, %r_bx, 3; shl.b32 %r_n0, %r_bx, 2;")
        e(f"    setp.ge.u32 %p_idle, %r_n0, %r_NT; @%p_idle bra {down};")
        load("W S XN")
        e("    add.u32 %r_nt, %r_n0, %r_wid; setp.ge.u32 %p_tail, %r_nt, %r_NT; @%p_tail mov.u32 %r_nt, 0;")
        e("    mov.u32 %r_mb, 0; mov.u32 %r_m0, 0; mov.u32 %r_rows, %r_M; mov.u64 %rd_X, %rd_XN;")
        e("    mov.u32 %r_KT, 64; shl.b32 %r_kt, %r_sk, 3; add.u32 %r_end, %r_kt, 8;")
        self._fast_zero("acc")
        self._opt9b_dense_loop("w8")
        load("Partials HCRaw Cnt")
        self._opt9b_publish(down)
        e(f"{down}:")
        load("cnt_down")
        self._opt9b_grid_barrier("%rd_cnt_down")

        load("XN HCRaw UW US Mixed Inj")
        e("    mov.u32 %r_bx, %ctaid.x;")
        self._opt9b_hc_activate()
        e(f"{up}:")
        e("    mad.lo.u32 %r_nt, %r_wid, 256, %r_bx; mov.u32 %r_KT, 2; mov.u32 %r_kt, 0;")
        self._fast_weight_base("w8", "%rd_UW", "%rd_US")
        self._fast_zero("acc")
        for kt in (0, 1):
            self._fast_weights("w8", tile=kt)
            e(f"    add.u32 %r_ldm, %r_ld0, {kt * _X_TILE};")
            self._opt9b_dot("w8")
        self._opt9b_hc_mix()
        e(f"    add.u32 %r_bx, %r_bx, {HC_ALL_GRID_X}; setp.lt.u32 %p_more, %r_bx, 256;")
        e(f"    @%p_more bar.sync 0; @%p_more bra {up}; ret;")
        self.end_kernel()

    # ---- MoE ---------------------------------------------------------------
    def _opt9b_nv_tile(self, acc, bank, up):
        """One fresh FP16 dot per K16. Feed its four results to FP32 FMAs."""
        e = self.emit
        for word in range(4):
            half = "ab"[word // 2]
            sel = ("0x4140", "0x4342")[word % 2]
            for col in (0, 1):
                e(f"    prmt.b32 %r_ts, %r_s{col}{half}, 0, {sel}; shl.b32 %r_ts, %r_ts, 7;")
                e(f"    mul.f16x2 %r_ts, %r_ts, %r_c256; mov.b32 {{%h_s{col}0,%h_s{col}1}}, %r_ts;")
            self._mo8_e2m1_mag(f"%r_w{word}")
            if word == 3:
                # Gate -> up in the same tile, otherwise advance to the next K.
                if up:
                    self._mo8_load(bank, 524288, 65536, guard="@%p_live ")
                else:
                    e("    add.u32 %r_wo, %r_wo, 512;")
                    self._mo8_load(bank, guard="@%p_more ")
            for sub in (0, 1):
                k = 2 * word + sub
                self._mo8_e2m1_slice(sub)
                e("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                  f"{{%r_a0,%r_a1,%r_a2,%r_a3}}, [%r_ldm+{32 * k}];")
                e("    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r_d0,%r_d1}, "
                  "{%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%r_zero,%r_zero};")
                for col in (0, 1):
                    e(f"    cvt.f32.f16 %f_s{col}, %h_s{col}{sub};")
                for row in (0, 1):
                    e(f"    mov.b32 {{%h_lo,%h_hi}}, %r_d{row};")
                    for col, h in enumerate(("lo", "hi")):
                        dst = acc[2 * row + col]
                        e(f"    cvt.f32.f16 %f_dot, %h_{h}; fma.rn.f32 {dst}, %f_dot, %f_s{col}, {dst};")

    def _opt9b_nv_loop(self, bank, x, kt, accs):
        e = self.emit
        e("    mov.b32 %r_clo, 0x3e3c3800; mov.b32 %r_chi, 0x46444240; mov.b32 %r_c256, 0x5c005c00;")
        for acc in accs:
            self._mo8_zero(acc)

        def stage_x():
            for hi in (0, 8):
                e(f"    add.u32 %r_t0, %r_x{hi}, %r_k; ld.param.u64 %rd_t, [{x}];")
                e("    mad.wide.u32 %rd_t, %r_t0, 1, %rd_t;")
                e(f"    @%p_v{hi} cp.async.ca.shared.global [%r_dst+{hi * 272}], [%rd_t], 16;")
            e("    cp.async.wait_all; bar.sync 0;")

        loop, done = self.lbl("nv16_k"), self.lbl("nv16_done")
        e("    mov.u32 %r_k, 0; setp.ne.u32 %p_live, %r_rows, 0;")
        # As in _mo8_k_loop, keep the first X copy outside the decode loop.
        stage_x()
        e(f"{loop}:")
        e(f"    add.u32 %r_k, %r_k, 256; setp.lt.u32 %p_more, %r_k, {kt * 256};")
        for i, acc in enumerate(accs):
            self._opt9b_nv_tile(acc, bank, up=i + 1 < len(accs))
        e(f"    @!%p_more bra {done}; bar.sync 0;")
        stage_x()
        e(f"    bra {loop};")
        e(f"{done}:")

    def _opt9b_scale_at(self, dst, param, index):
        e = self.emit
        e(f"    ld.param.u64 %rd_t, [p_{param}]; mad.wide.u32 %rd_t, {index}, 4, %rd_t;")
        e(f"    ld.global.cs.f32 {dst}, [%rd_t];")

    def _opt9b_moe_out(self, gate_up, routed, accs, done):
        e = self.emit
        self._mo8_rederive(routed)
        if routed:
            for name in (("S2G", "S2U") if gate_up else ("T2",)):
                self._opt9b_scale_at(f"%f_{name}", name, "%r_eid")
        e("    shl.b32 %r_oc, %r_nt, 3; mad.lo.u32 %r_oc, %r_tid4, 2, %r_oc;")
        for hi in (0, 8):
            self._mo8_out_row(hi, done, routed)
            if gate_up:
                for j in (0, 1):
                    g, u = (acc[hi // 4 + j] for acc in accs)
                    if routed:
                        e(f"    mul.rn.f32 {g}, {g}, %f_S2G; mul.rn.f32 {u}, {u}, %f_S2U;")
                    self.emit_fast_silu("%f_act", g, "%f_tmp")
                    e(f"    mul.rn.f32 %f_act, %f_act, {u}; cvt.rn.f16.f32 %h_o{j}, %f_act;")
                out = "MoEOut" if routed else "ShOut"
                e("    mov.b32 %r_out, {%h_o0,%h_o1}; mad.lo.u32 %r_oi, %r_ms, 512, %r_oc;")
                e(f"    ld.param.u64 %rd_t, [p_{out}]; mad.wide.u32 %rd_t, %r_oi, 2, %rd_t;")
                e("    st.global.wb.u32 [%rd_t], %r_out;")
            else:
                self._opt9b_scale_at("%f_wt", "TopkW" if routed else "ShGate", "%r_ms")
                if routed:
                    e("    mul.rn.f32 %f_wt, %f_wt, %f_T2; shr.u32 %r_m, %r_ms, 3; add.u32 %r_ms, %r_ms, %r_m;")
                else:
                    e("    mad.lo.u32 %r_ms, %r_ms, 9, 8;")
                a, b = accs[0][hi // 4:hi // 4 + 2]
                e(f"    mul.rn.f32 {a}, {a}, %f_wt; mul.rn.f32 {b}, {b}, %f_wt;")
                e("    ld.param.u64 %rd_t, [p_Slots]; mad.wide.u32 %rd_t, %r_ms, 8192, %rd_t;")
                e(f"    mad.wide.u32 %rd_t, %r_oc, 4, %rd_t; st.global.wb.v2.f32 [%rd_t], {{{a},{b}}};")
        e(f"    bra {done};")

    def _opt9b_moe(self, gate_up):
        chunks = "ChunkEid ChunkOff ChunkCnt SortedMS NumChunks"
        if gate_up:
            name = "moe_w13_dedup_mma_f16_cs"
            args = f"W13 S13 S2G S2U X {chunks} MoEOut ShW ShS ShOut"
            bank = ("nv", "p_W13", "p_S13")
            kt, pitch, expert_bytes = 16, 4096, 1048576
            x, sh_x = "p_X", "p_X"
            prefixes = ("gate", "up")
        else:
            name = "moe_w2_dedup_mma_slots_f16_cs"
            args = f"W2 S2 T2 ShW ShS Inter ShInter {chunks} TopkW ShGate Slots"
            bank = ("nv", "p_W2", "p_S2")
            kt, pitch, expert_bytes = 4, 1024, 524288
            x, sh_x = "p_Inter", "p_ShInter"
            prefixes = ("acc",)
        params = [f"    .param .u64 p_{arg}," for arg in args.split()]
        params.append("    .param .u32 p_M, .param .u32 p_MaxCh")
        shared, done = self._mo8_begin(name, params, maxnreg=40)
        accs = [[f"%f_{prefix}{i}" for i in range(4)] for prefix in prefixes]
        self._mo8_chunk()
        self._mo8_lanes()
        self._mo8_weight_offset(kt * 512, 16, expert_bytes)
        self._mo8_load(bank)
        self._mo8_stage_setup(pitch, True, ms_shift=3 if gate_up else 0)
        self._opt9b_nv_loop(bank, x, kt, accs)
        self._opt9b_moe_out(gate_up, True, accs, done)

        # The engine appends the shared expert after MaxCh, outside ChunkEid.
        # Keep the complete G128 dot in FP32 for these W8 weights.
        self.emit(f"{shared}:")
        self._mo8_shared_rows()
        self.emit(f"    setp.ge.u32 %p_idle, %r_m0, %r_M; @%p_idle bra {done};")
        self._mo8_lanes()
        self._mo8_weight_offset(kt * 1024, 32)
        bank = ("w8", "p_ShW", "p_ShS")
        self._mo8_load(bank)
        self._mo8_stage_setup(pitch, False)
        self._mo8_k_loop(bank, sh_x, kt, accs, w_up=1048576, s_up=16384)
        self._opt9b_moe_out(gate_up, False, accs, done)
        self.emit(f"{done}:")
        self.emit("    ret;")
        self.end_kernel()

    def emit_moe_w13_dedup_mma_f16_cs(self):
        """W13 fast ABI. Grid (16, MaxCh + ceil(M/16), 1)."""
        self._opt9b_moe(True)

    def emit_moe_w2_dedup_mma_slots_f16_cs(self):
        """W2 slots ABI. Grid (64, MaxCh + ceil(M/16), 1)."""
        self._opt9b_moe(False)

    def emit_hc_up_mix_mma_wave_w4(self):
        """W4_G32 variant of hc_up_mix_mma_wave (opt-in dense W4 lane). Grid (gx, ceil(M/16), 1), block 128."""
        self._fast_begin("hc_up_mix_mma_wave_w4", "UW US HcRaw Xn Mixed Inj", "M SN",
                         smem=4352, limit=64)
        e = self.emit
        self._fast_lanes()
        self._fast_sm()
        e("    setp.ge.u32 %p_out, %r_bx, 256; @%p_out ret;")
        e("    mov.u32 %r_mb, %ctaid.y; shl.b32 %r_m0, %r_mb, 4;")
        self._opt8_hc_inputs()
        loop = self.lbl("wave4_tile")
        e(f"{loop}:")
        e("    mad.lo.u32 %r_nt, %r_wid, 256, %r_bx; mov.u32 %r_KT, 2; mov.u32 %r_kt, 0;")
        self._fast_weight_base("w4", "%rd_UW", "%rd_US")
        self._fast_weights("w4")
        self._fast_zero("acc")
        for kt in (0, 1):
            for stripe in range(4):
                i = 8 * kt + 2 * stripe
                e(f"    st.shared.v2.u32 [%r_dst+{64*stripe}], {{%r_hc{i},%r_hc{i+1}}};")
            e("    bar.sync 0;")
            if kt == 0:
                self._fast_weights("w4", "next", tile=1)
            self._fast_mma("w4", bank="next" if kt else "")
            e("    bar.sync 0;")
        self._opt8_hc_mix()
        e("    mov.u32 %r_grid, %nctaid.x; add.u32 %r_bx, %r_bx, %r_grid;")
        e("    setp.ge.u32 %p_done, %r_bx, 256; @%p_done ret;")
        e(f"    bar.sync 0; bra {loop};")
        self.end_kernel()
