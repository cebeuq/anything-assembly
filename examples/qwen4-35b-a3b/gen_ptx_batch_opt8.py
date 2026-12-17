"""SM86 batch kernels for the lane-direct W8 and hi4 layouts.

Mix BatchOpt8Mixin into the builder with BatchFastMixin and _BasePTXBuilder,
then call emit_all_batch_opt8(). All three entries use 128 threads per CTA.
"""

HC_UP_WAVE_GRID_X = 164
HC_UP_WAVE_SMEM = 4352


class BatchOpt8Mixin:
    def emit_gemm_w8_mma_sk_det_fused(self):
        """Grid (ceil(NT/4), SK, ceil(M/16)). Zero Cnt once before first use.

        Each (z,x) owns one u32 counter. Sequential launches may reuse both
        scratch arrays. Concurrent launches need independent scratch arrays.
        """
        self._fast_begin("gemm_w8_mma_sk_det_fused", "W S X Partials Out Cnt",
                         "M NT KT KPerSplit SK", smem=8704, limit=48)
        e = self.emit
        self._fast_lanes()
        self._fast_sm()
        e("    mov.u32 %r_sk, %ctaid.y; mov.u32 %r_mb, %ctaid.z;")
        e("    shl.b32 %r_m0, %r_mb, 4; sub.u32 %r_rows, %r_M, %r_m0;")
        e("    setp.ge.u32 %p_out, %r_m0, %r_M; setp.ge.or.u32 %p_out, %r_sk, %r_SK, %p_out;")
        e("    @%p_out ret;")
        e("    mad.lo.u32 %r_nt, %r_bx, 4, %r_wid; setp.ge.u32 %p_tail, %r_nt, %r_NT;")
        e("    shl.b32 %r_N, %r_NT, 3;")
        # Clamp empty splits too. They must publish zero and take a ticket.
        e("    mul.wide.u32 %rd_start, %r_sk, %r_KPerSplit; cvt.u64.u32 %rd_lim, %r_KT;")
        e("    min.u64 %rd_start, %rd_start, %rd_lim; cvt.u32.u64 %r_kt, %rd_start;")
        e("    sub.u32 %r_left, %r_KT, %r_kt; min.u32 %r_left, %r_left, %r_KPerSplit;")
        e("    add.u32 %r_end, %r_kt, %r_left;")
        self._fast_zero("acc")
        store, publish = self.lbl("det_store"), self.lbl("det_publish")
        e(f"    setp.eq.u32 %p_empty, %r_left, 0; @%p_empty bra {store};")
        # Tail warps still own part of the cooperative X copy.
        e("    @%p_tail mov.u32 %r_nt, 0;")
        self._fast_weight_base("w8")
        self._fast_pipeline("w8")
        e(f"{store}:")
        e("    mul.wide.u32 %rd_stride, %r_M, %r_N; shl.b64 %rd_stride, %rd_stride, 2;")
        e(f"    @%p_tail bra {publish};")
        e("    cvt.u64.u32 %rd_split, %r_sk; mul.lo.u64 %rd_off, %rd_split, %rd_stride;")
        e("    add.u64 %rd_Y, %rd_Partials, %rd_off;")
        self.emit_mma_store_c("%rd_Y", "%r_m0", "%r_M", "%r_nt", "%r_N")
        e(f"{publish}:")
        # All partial stores happen before the leader's release fence. Reuse
        # the now-dead first X stage to broadcast the old counter value.
        e("    mov.u32 %r_grid, %nctaid.x; mad.lo.u32 %r_ci, %r_mb, %r_grid, %r_bx;")
        e("    mul.wide.u32 %rd_co, %r_ci, 4; add.u64 %rd_cnt, %rd_Cnt, %rd_co;")
        e("    setp.eq.u32 %p_leader, %r_tid, 0; bar.sync 0;")
        e("    @%p_leader membar.gl;")
        e("    @%p_leader atom.global.add.u32 %r_prev, [%rd_cnt], 1;")
        e("    @%p_leader st.shared.u32 [%r_sm], %r_prev;")
        e("    bar.sync 0; ld.shared.u32 %r_prev, [%r_sm];")
        e("    sub.u32 %r_last, %r_SK, 1; setp.ne.u32 %p_done, %r_prev, %r_last;")
        e("    @%p_done ret; membar.gl;")
        self._opt8_finish_splitk()
        e("    bar.sync 0; @%p_leader st.global.u32 [%rd_cnt], 0;")
        e("    ret;")
        self.end_kernel()

    def _opt8_finish_splitk(self):
        # One aligned float4 per thread. Even the last 8-column warp tile
        # consists of whole vectors. Bypass L1 for inter-CTA partial reads.
        e = self.emit
        loop, single, done = self.lbl("det_four"), self.lbl("det_one"), self.lbl("det_done")
        e("    shr.u32 %r_mr, %r_tid, 3; add.u32 %r_m, %r_m0, %r_mr;")
        e("    and.b32 %r_v, %r_tid, 7; mad.lo.u32 %r_v, %r_bx, 8, %r_v;")
        e("    shl.b32 %r_c, %r_v, 2; setp.ge.u32 %p_skip, %r_m, %r_M;")
        e(f"    setp.ge.or.u32 %p_skip, %r_c, %r_N, %p_skip; @%p_skip bra {done};")
        e("    mad.lo.u32 %r_i, %r_m, %r_N, %r_c; mul.wide.u32 %rd_i, %r_i, 4;")
        e("    add.u64 %rd_pp, %rd_Partials, %rd_i; add.u64 %rd_op, %rd_Out, %rd_i;")
        self._fast_zero("sum")
        e("    mov.u32 %r_rem, %r_SK;")
        e(f"    setp.lt.u32 %p_short, %r_rem, 4; @%p_short bra {single};")
        # Issue four independent loads before consuming them in split order.
        # Keep the initial +0 and each individual rounded add from the reducer.
        e(f"{loop}:")
        for group in range(4):
            regs = ", ".join(f"%f_val{group}_{i}" for i in range(4))
            e(f"    ld.global.cg.v4.f32 {{{regs}}}, [%rd_pp];")
            e("    add.u64 %rd_pp, %rd_pp, %rd_stride;")
        for group in range(4):
            for i in range(4):
                e(f"    add.rn.f32 %f_sum{i}, %f_sum{i}, %f_val{group}_{i};")
        e("    sub.u32 %r_rem, %r_rem, 4; setp.ge.u32 %p_four, %r_rem, 4;")
        e(f"    @%p_four bra {loop};")
        write = self.lbl("det_write")
        e(f"    setp.eq.u32 %p_zero, %r_rem, 0; @%p_zero bra {write};")
        e(f"{single}:")
        e("    ld.global.cg.v4.f32 {%f_val0_0,%f_val0_1,%f_val0_2,%f_val0_3}, [%rd_pp];")
        for i in range(4):
            e(f"    add.rn.f32 %f_sum{i}, %f_sum{i}, %f_val0_{i};")
        e("    add.u64 %rd_pp, %rd_pp, %rd_stride; sub.u32 %r_rem, %r_rem, 1;")
        e(f"    setp.ne.u32 %p_more, %r_rem, 0; @%p_more bra {single};")
        e(f"{write}:")
        e("    st.global.v4.f32 [%rd_op], {%f_sum0,%f_sum1,%f_sum2,%f_sum3};")
        e(f"{done}:")

    def _opt8_hc_inputs(self):
        """Cache the two activated 128-wide groups in 16 packed words per lane."""
        e = self.emit
        skip = self.lbl("wave_no_inj")
        e("    shr.u32 %r_local, %r_tid, 2; add.u32 %r_m, %r_m0, %r_local;")
        e("    setp.eq.u32 %p_inj, %r_bx, 0; setp.eq.and.u32 %p_inj, %r_SN, 264, %p_inj;")
        e("    setp.lt.and.u32 %p_inj, %r_tid, 64, %p_inj;")
        e(f"    setp.lt.and.u32 %p_inj, %r_m, %r_M, %p_inj; @!%p_inj bra {skip};")
        e("    mad.lo.u32 %r_idx, %r_m, 264, %r_tid4; mul.wide.u32 %rd_o, %r_idx, 4;")
        e("    add.u64 %rd_p, %rd_HcRaw, %rd_o; ld.global.ca.f32 %f_v, [%rd_p+1024];")
        e("    mul.rn.f32 %f_v, %f_v, 0f3E800000;")
        self.emit_fast_sigmoid("%f_g", "%f_v")
        e("    mul.rn.f32 %f_g, %f_g, 0f40000000; mad.lo.u32 %r_idx, %r_m, 4, %r_tid4;")
        e("    mul.wide.u32 %rd_o, %r_idx, 4; add.u64 %rd_p, %rd_Inj, %rd_o;")
        e("    st.global.f32 [%rd_p], %f_g;")
        e(f"{skip}:")
        # Eight threads per row, four adjacent floats per thread per stripe.
        e("    shr.u32 %r_mr, %r_tid, 3; and.b32 %r_mc, %r_tid, 7;")
        e("    add.u32 %r_m, %r_m0, %r_mr; setp.lt.u32 %p_in, %r_m, %r_M;")
        e("    shl.b32 %r_mc, %r_mc, 2; mad.lo.u32 %r_idx, %r_m, %r_SN, %r_mc;")
        e("    mul.wide.u32 %rd_o, %r_idx, 4; add.u64 %rd_raw, %rd_HcRaw, %rd_o;")
        for stripe in range(8):
            self._fast_zero("raw")
            e(f"    @%p_in ld.global.ca.v4.f32 {{%f_raw0,%f_raw1,%f_raw2,%f_raw3}}, [%rd_raw+{stripe*128}];")
            for i in range(4):
                e(f"    mul.rn.f32 %f_raw{i}, %f_raw{i}, 0f3E800000;")
                self.emit_fast_silu("%f_act", f"%f_raw{i}", "%f_tmp")
                e(f"    cvt.rn.f16.f32 %h_act{i}, %f_act;")
            e(f"    mov.b32 %r_hc{2*stripe}, {{%h_act0,%h_act1}};")
            e(f"    mov.b32 %r_hc{2*stripe+1}, {{%h_act2,%h_act3}};")
        e("    mad.lo.u32 %r_dst, %r_mr, 272, %r_sm; mad.lo.u32 %r_dst, %r_mc, 2, %r_dst;")
        e("    mad.lo.u32 %r_ar0, %r_gid, 272, %r_sm; mad.lo.u32 %r_ar0, %r_tid4, 4, %r_ar0;")
        e("    add.u32 %r_ar8, %r_ar0, 2176;")

    def _opt8_hc_mix(self):
        # Keep stream zero's products in registers and collect streams 1..3
        # from shared memory in that order. Each lane handles two columns in two rows.
        e = self.emit
        e("    mad.lo.u32 %r_pair, %r_bx, 4, %r_tid4;")
        e("    mad.lo.u32 %r_prod, %r_lane, 8, %r_sm;")
        e("    mad.lo.u32 %r_slot, %r_wid, 512, %r_prod; setp.ne.u32 %p_peer, %r_wid, 0;")
        for row in (0, 1):
            skip = self.lbl("wave_row")
            e(f"    add.u32 %r_local, %r_gid, {8*row}; add.u32 %r_row{row}, %r_m0, %r_local;")
            e(f"    setp.ge.u32 %p_tail{row}, %r_row{row}, %r_M; @%p_tail{row} bra {skip};")
            e(f"    mad.lo.u32 %r_idx, %r_row{row}, 4, %r_wid; mad.lo.u32 %r_idx, %r_idx, 1024, %r_pair;")
            e("    mul.wide.u32 %rd_o, %r_idx, 4; add.u64 %rd_p, %rd_Xn, %rd_o;")
            e("    ld.global.ca.u32 %r_x, [%rd_p]; mov.b32 {%h_x0,%h_x1}, %r_x;")
            for j in range(2):
                i = row*2 + j
                self.emit_fast_sigmoid("%f_gate", f"%f_acc{i}")
                e(f"    cvt.f32.f16 %f_x, %h_x{j}; mul.rn.f32 %f_acc{i}, %f_gate, %f_x;")
            e(f"    @%p_peer st.shared.v2.f32 [%r_slot+{256*row}], {{%f_acc{2*row},%f_acc{2*row+1}}};")
            e(f"{skip}:")
        done = self.lbl("wave_next")
        e(f"    bar.sync 0; @%p_peer bra {done};")
        for row in (0, 1):
            e(f"    @%p_tail{row} bra {done};")
            for stream in (1, 2, 3):
                e(f"    ld.shared.v2.f32 {{%f_t0,%f_t1}}, [%r_prod+{512*stream+256*row}];")
                for j in range(2):
                    i = 2*row + j
                    e(f"    add.rn.f32 %f_acc{i}, %f_acc{i}, %f_t{j};")
            for j in range(2):
                e(f"    mul.rn.f32 %f_y, %f_acc{2*row+j}, 0f3E800000; cvt.rn.f16.f32 %h_y{j}, %f_y;")
            e(f"    mov.b32 %r_y, {{%h_y0,%h_y1}}; mad.lo.u32 %r_idx, %r_row{row}, 1024, %r_pair;")
            e("    mul.wide.u32 %rd_o, %r_idx, 4; add.u64 %rd_p, %rd_Mixed, %rd_o;")
            e("    st.global.u32 [%rd_p], %r_y;")
        e(f"{done}:")

    def emit_hc_up_mix_mma_wave(self):
        """Grid (HC_UP_WAVE_GRID_X, ceil(M/16), 1), any positive X stride."""
        self._fast_begin("hc_up_mix_mma_wave", "UW US HcRaw Xn Mixed Inj", "M SN",
                         smem=HC_UP_WAVE_SMEM, limit=48)
        e = self.emit
        self._fast_lanes()
        self._fast_sm()
        e("    setp.ge.u32 %p_out, %r_bx, 256; @%p_out ret;")
        e("    mov.u32 %r_mb, %ctaid.y; shl.b32 %r_m0, %r_mb, 4;")
        self._opt8_hc_inputs()
        loop = self.lbl("wave_tile")
        e(f"{loop}:")
        e("    mad.lo.u32 %r_nt, %r_wid, 256, %r_bx; mov.u32 %r_KT, 2; mov.u32 %r_kt, 0;")
        self._fast_weight_base("w8", "%rd_UW", "%rd_US")
        self._fast_weights("w8")
        self._fast_zero("acc")
        for kt in (0, 1):
            for stripe in range(4):
                i = 8*kt + 2*stripe
                e(f"    st.shared.v2.u32 [%r_dst+{64*stripe}], {{%r_hc{i},%r_hc{i+1}}};")
            e("    bar.sync 0;")
            if kt == 0:
                self._fast_weights("w8", "next", tile=1)
            self._fast_mma("w8", bank="next" if kt else "")
            e("    bar.sync 0;")
        self._opt8_hc_mix()
        e("    mov.u32 %r_grid, %nctaid.x; add.u32 %r_bx, %r_bx, %r_grid;")
        e("    setp.ge.u32 %p_done, %r_bx, 256; @%p_done ret;")
        # Stream zero must finish reading before any warp reuses the A tile.
        e(f"    bar.sync 0; bra {loop};")
        self.end_kernel()

    def _opt8_lm_layout(self):
        e = self.emit
        # Each thread copies one 16-byte vector for a low and a high row.
        # Transpose SumX to [kt, row] once for the entire grid-stride loop.
        e("    shr.u32 %r_mr, %r_tid, 4; and.b32 %r_vec, %r_tid, 15;")
        e("    add.u32 %r_m, %r_m0, %r_mr; mad.lo.u32 %r_i, %r_m, 16, %r_vec;")
        e("    mul.wide.u32 %rd_o, %r_i, 4; add.u64 %rd_p, %rd_SumX, %rd_o;")
        e("    mad.lo.u32 %r_dst, %r_vec, 64, %r_sm; mad.lo.u32 %r_dst, %r_mr, 4, %r_dst;")
        for row in (0, 8):
            e(f"    add.u32 %r_mg, %r_m, {row}; setp.lt.u32 %p_live{row}, %r_mg, %r_M;")
            e(f"    mov.f32 %f_sx, 0f00000000; @%p_live{row} ld.global.ca.f32 %f_sx, [%rd_p+{row*64}];")
            e(f"    st.shared.f32 [%r_dst+{8192+row*4}], %f_sx;")
        e("    mad.lo.u32 %r_i, %r_m, 256, %r_vec; mul.wide.u32 %rd_o, %r_i, 16;")
        e("    add.u64 %rd_src, %rd_X, %rd_o;")
        # X[stage, row, vec ^ (row & 7)] makes each ldmatrix group use
        # distinct banks. Matrix order is (low, high) rows, then the next K8.
        e("    xor.b32 %r_sw, %r_vec, %r_mr; mad.lo.u32 %r_base, %r_mr, 256, %r_sm;")
        e("    mad.lo.u32 %r_xbase, %r_sw, 16, %r_base;")
        e("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4;")
        e("    and.b32 %r_sw, %r_lane, 7; xor.b32 %r_lv, %r_lv, %r_sw;")
        e("    shl.b32 %r_lv, %r_lv, 4; mad.lo.u32 %r_abase, %r_lr, 256, %r_lv;")
        e("    mad.lo.u32 %r_sbase, %r_gid, 4, %r_sm; add.u32 %r_sbase, %r_sbase, 8192;")

    def _opt8_lm_fetch(self, prefetch):
        e = self.emit
        bank = "next" if prefetch else ""
        pred = "@%p_more " if prefetch else ""
        words = ", ".join(f"%r_{bank}w{i}" for i in range(4))
        e(f"    {pred}ld.global.cs.v4.u32 {{{words}}}, [%rd_wp];")
        e(f"    {pred}ld.global.cs.u32 %r_{bank}s0, [%rd_sp];")
        for row in (0, 8):
            live = f"%p_live{row}"
            if prefetch:
                e(f"    and.pred %p_fetch, %p_more, {live};")
                live = "%p_fetch"
            else:
                for i in range(4):
                    e(f"    mov.b32 %r_x{row}_{i}, 0;")
            words = ", ".join(f"%r_x{row}_{i}" for i in range(4))
            e(f"    @{live} ld.global.ca.v4.u32 {{{words}}}, [%rd_xp+{4096*row}];")

    def _opt8_lm_mma(self):
        e = self.emit
        self._fast_zero("c")
        e("    mov.b32 %r_bias16, 0x64006400;")
        for k in range(8):
            e(f"    xor.b32 %r_ao, %r_abase, {32*k}; add.u32 %r_ap, %r_ao, %r_stagebase;")
            e("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_a0,%r_a1,%r_a2,%r_a3}, [%r_ap];")
            self._fast_unpack("lm", f"%r_w{k//2}", k % 2)
            e("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%f_c0,%f_c1,%f_c2,%f_c3}, {%r_a0,%r_a1,%r_a2,%r_a3}, "
              "{%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")
        self._fast_bf_pair("%r_s0", "%f_sc0", "%f_sc1")
        for row in (0, 1):
            e(f"    ld.shared.f32 %f_sx, [%r_sxp+{32*row}]; mul.rn.f32 %f_bias, %f_sx, 0fC2F10000;")
            for j in range(2):
                i = row*2 + j
                e(f"    fma.rn.f32 %f_c{i}, %f_c{i}, 0f41800000, %f_bias;")
                e(f"    fma.rn.f32 %f_acc{i}, %f_c{i}, %f_sc{j}, %f_acc{i};")

    def _opt8_lm_store(self):
        e = self.emit
        skip = self.lbl("m16_next")
        e(f"    @!%p_tile bra {skip};")
        e("    shl.b32 %r_pair, %r_tid4, 1; mad.lo.u32 %r_col, %r_nt, 8, %r_pair;")
        e("    add.u32 %r_col1, %r_col, 1;")
        for row in (0, 1):
            # Approx has the full vocabulary pitch even on a partial screen.
            e(f"    @!%p_row{row} bra {skip};")
            e(f"    mad.lo.u32 %r_i, %r_row{row}, 248320, %r_col; mul.wide.u32 %rd_o, %r_i, 4;")
            e("    add.u64 %rd_p, %rd_Approx, %rd_o;")
            e(f"    @%p_store st.global.cs.v2.f32 [%rd_p], {{%f_acc{2*row},%f_acc{2*row+1}}};")
            e(f"    mov.f32 %f_best, %f_best{row}; mov.u32 %r_id, %r_id{row};")
            self._fast_best(f"%f_acc{2*row}", "%r_col")
            self._fast_best(f"%f_acc{2*row+1}", "%r_col1")
            e(f"    mov.f32 %f_best{row}, %f_best; mov.u32 %r_id{row}, %r_id;")
        e(f"{skip}:")

    def _opt8_lm_keys(self):
        e = self.emit
        for row in (0, 1):
            skip = self.lbl("m16_no_key")
            e(f"    mov.f32 %f_best, %f_best{row}; mov.u32 %r_id, %r_id{row};")
            for off in (2, 1):
                e(f"    shfl.sync.bfly.b32 %f_peer, %f_best, {off}, 31, 0xffffffff;")
                e(f"    shfl.sync.bfly.b32 %r_peer, %r_id, {off}, 31, 0xffffffff;")
                self._fast_best("%f_peer", "%r_peer")
            e(f"    setp.eq.and.u32 %p_write, %r_tid4, 0, %p_row{row};")
            e(f"    setp.ne.and.u32 %p_write, %r_id, 0xffffffff, %p_write; @!%p_write bra {skip};")
            # Preserve the exact FP32 bits (including signed zero) used by
            # lm_head_screen_mma. The low word breaks ties by smallest token.
            e("    mov.b32 %r_bits, %f_best; shr.s32 %r_sign, %r_bits, 31;")
            e("    or.b32 %r_sign, %r_sign, 0x80000000; xor.b32 %r_ord, %r_bits, %r_sign;")
            e("    not.b32 %r_inv, %r_id; mov.b64 %rd_key, {%r_inv,%r_ord};")
            e(f"    mul.wide.u32 %rd_o, %r_row{row}, 8; add.u64 %rd_p, %rd_BestKey, %rd_o;")
            e("    atom.global.max.u64 %rd_old, [%rd_p], %rd_key;")
            e(f"{skip}:")

    def emit_lm_head_screen_mma_m16_fast(self):
        """Grid (656, ceil(M/16), 1), any positive X stride."""
        self._fast_begin("lm_head_screen_mma_m16_fast", "Hi4 S X SumX Approx BestKey",
                         "M NT", smem=8192 + 1024, limit=64)
        e = self.emit
        self._fast_lanes()
        self._fast_sm()
        e("    mov.u32 %r_mb, %ctaid.y; shl.b32 %r_m0, %r_mb, 4;")
        e("    mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 2;")
        e("    shl.b32 %r_nb, %r_bx, 2; setp.ge.u32 %p_out, %r_nb, %r_NT; @%p_out ret;")
        self._opt8_lm_layout()
        e("    setp.ne.u64 %p_store, %rd_Approx, 0;")
        e("    add.u32 %r_row0, %r_m0, %r_gid; add.u32 %r_row1, %r_row0, 8;")
        for row in (0, 1):
            e(f"    setp.lt.u32 %p_row{row}, %r_row{row}, %r_M;")
            e(f"    mov.f32 %f_best{row}, 0fFF7FFFFF; mov.u32 %r_id{row}, 0xffffffff;")
        e("    mul.wide.u32 %rd_lw, %r_lane, 16; mul.wide.u32 %rd_ls, %r_tid4, 4;")
        e("    add.u64 %rd_Hi4, %rd_Hi4, %rd_lw; add.u64 %rd_S, %rd_S, %rd_ls;")
        tile, kloop = self.lbl("m16_tile"), self.lbl("m16_k")
        e(f"{tile}:")
        # The CTA walks whole groups of four NT tiles. A tail warp copies X
        # and participates in every barrier, but never publishes a result.
        e("    add.u32 %r_nt, %r_nb, %r_wid; setp.lt.u32 %p_tile, %r_nt, %r_NT;")
        e("    selp.u32 %r_safe, %r_nt, %r_nb, %p_tile;")
        e("    mul.wide.u32 %rd_o, %r_safe, 8192; add.u64 %rd_wp, %rd_Hi4, %rd_o;")
        e("    mul.wide.u32 %rd_o, %r_safe, 256; add.u64 %rd_sp, %rd_S, %rd_o;")
        e("    mov.u64 %rd_xp, %rd_src; mov.u32 %r_sxp, %r_sbase;")
        self._opt8_lm_fetch(False)
        self._fast_zero("acc")
        e("    mov.u32 %r_stage, 0; mov.u32 %r_kt, 0;")
        e(f"{kloop}:")
        e("    add.u32 %r_dst, %r_xbase, %r_stage; add.u32 %r_stagebase, %r_sm, %r_stage;")
        for row in (0, 8):
            words = ", ".join(f"%r_x{row}_{i}" for i in range(4))
            e(f"    st.shared.v4.u32 [%r_dst+{256*row}], {{{words}}};")
        e("    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, 16;")
        e("    add.u64 %rd_xp, %rd_xp, 256; add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 16;")
        # This barrier also releases the other stage for the next iteration.
        # The 16th group reads stage 1, so the next NT tile can start on 0.
        e("    bar.sync 0;")
        self._opt8_lm_fetch(True)
        self._opt8_lm_mma()
        self._fast_promote("lm")
        e("    add.u32 %r_sxp, %r_sxp, 64; xor.b32 %r_stage, %r_stage, 4096;")
        e(f"    @%p_more bra {kloop};")
        self._opt8_lm_store()
        e("    add.u32 %r_nb, %r_nb, %r_stride; setp.lt.u32 %p_again, %r_nb, %r_NT;")
        e(f"    @%p_again bra {tile};")
        self._opt8_lm_keys()
        e("    ret;")
        self.end_kernel()

    def emit_all_batch_opt8(self):
        self.emit_gemm_w8_mma_sk_det_fused()
        self.emit_hc_up_mix_mma_wave()
        self.emit_lm_head_screen_mma_m16_fast()
