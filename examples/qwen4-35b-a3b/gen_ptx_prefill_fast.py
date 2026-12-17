"""SM86 prefill kernels for PTXBuilder. Keep this mixin independent of its driver."""

PF_ROUTER_GRID_X = 5
PF_HC_DOWN_BM = 32
PF_HC_DOWN_GRID_X = 2


def _vec(regs):
    return "{" + ", ".join(regs) + "}"


def emit_cp_async_16(b, dst, src, size=None):
    tail = f", {size}" if size else ""
    b.emit(f"    cp.async.cg.shared.global.L2::128B [{dst}], [{src}], 16{tail};")


def emit_ldmatrix(b, regs, addr):
    b.emit(f"    ldmatrix.sync.aligned.m8n8.x{len(regs)}.shared.b16 {_vec(regs)}, [{addr}];")


def emit_mma(b, types, d, a, w, c):
    b.emit(f"    mma.sync.aligned.m16n8k16.row.col.{types} "
           f"{_vec(d)}, {_vec(a)}, {_vec(w)}, {_vec(c)};")


def _emit_swizzle(b):
    """64 halfs per row. Each 16-byte vector is XORed with the low three row bits."""
    b.emit("    shr.u32 %r_cr, %r_tid, 3; and.b32 %r_cv, %r_tid, 7;")
    b.emit("    and.b32 %r_delta, %r_cr, 7; xor.b32 %r_sw, %r_cv, %r_delta;")
    b.emit("    shl.b32 %r_sw, %r_sw, 4; mad.lo.u32 %r_cp, %r_cr, 128, %r_sw;")
    # ldmatrix.x4 supplies (row, vector) = (lane & 15, lane >> 4).
    b.emit("    and.b32 %r_lr, %r_lane, 15; shr.u32 %r_lv, %r_lane, 4;")
    b.emit("    and.b32 %r_ld, %r_lane, 7; xor.b32 %r_lv, %r_lv, %r_ld;")
    b.emit("    shl.b32 %r_lv, %r_lv, 4; mad.lo.u32 %r_ldm, %r_lr, 128, %r_lv;")


class PrefillFastMixin:
    def emit_pf_router_gemm_bf16(self):
        """Grid (5, ceil(M/64)). Four expert tiles, then the SIMT shared gate."""
        self.begin_kernel([
            ".visible .entry pf_router_gemm_bf16(",
            "    .param .u64 p_RouterW, .param .u64 p_ShGateW, .param .u64 p_Mixed,",
            "    .param .u64 p_OutLogits, .param .u64 p_OutShGate, .param .u32 p_M",
            ")",
            ".reqntid 128, 1, 1",
            ".maxnreg 80",
            "{",
        ], smem_bytes=32768)
        e = self.emit
        gate = self.lbl("gate")
        e("    ld.param.u64 %rd_X, [p_Mixed]; ld.param.u32 %r_M, [p_M];")
        e("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_by, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        e("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e("    shl.b32 %r_m0, %r_by, 6; setp.ge.u32 %p_oob, %r_m0, %r_M; @%p_oob ret;")
        e(f"    setp.eq.u32 %p_gate, %r_bx, 4; @%p_gate bra {gate};")
        e("    ld.param.u64 %rd_W, [p_RouterW]; mov.u32 %r_base, smem;")
        _emit_swizzle(self)
        e("    shl.b32 %r_n0, %r_bx, 6; add.u32 %r_n, %r_n0, %r_cr;")
        e("    mul.wide.u32 %rd_v, %r_cv, 16; mul.wide.u32 %rd_off, %r_n, 4096;")
        e("    add.u64 %rd_wp, %rd_W, %rd_off; add.u64 %rd_wp, %rd_wp, %rd_v;")
        e("    add.u32 %r_m, %r_m0, %r_cr; mul.wide.u32 %rd_off, %r_m, 4096;")
        e("    add.u64 %rd_xp, %rd_X, %rd_off; add.u64 %rd_xp, %rd_xp, %rd_v;")
        for i in range(4):
            e(f"    add.u32 %r_mi, %r_m, {16*i}; setp.lt.u32 %p_row{i}, %r_mi, %r_M;")

        # Two stages of X[64,64], W[64,64]. Convert X once per CTA on the
        # way to shared memory, so all four warps reuse the same BF16 values.
        def issue():
            e("    add.u32 %r_dst, %r_base, %r_cp;")
            for i in range(4):
                emit_cp_async_16(self, f"%r_dst+{8192 + i*2048}", f"%rd_wp+{i*65536}")
            e("    cp.async.commit_group;")
            for i in range(4):
                v = _vec(f"%r_x{i}_{j}" for j in range(4))
                e(f"    @%p_row{i} ld.global.ca.v4.u32 {v}, [%rd_xp+{i*65536}];")
            e("    add.u64 %rd_wp, %rd_wp, 128; add.u64 %rd_xp, %rd_xp, 128;")

        def stage_x():
            # Tail rows have no consumers in the epilogue. Write zeros there.
            for i in range(4):
                for j in range(4):
                    e(f"    @!%p_row{i} mov.b32 %r_x{i}_{j}, 0;")
                    e(f"    mov.b32 {{%h_lo, %h_hi}}, %r_x{i}_{j};")
                    e("    cvt.f32.f16 %f_lo, %h_lo; cvt.f32.f16 %f_hi, %h_hi;")
                    e(f"    cvt.rn.bf16x2.f32 %r_bf{j}, %f_hi, %f_lo;")
                e(f"    st.shared.v4.u32 [%r_dst+{i*2048}], {{%r_bf0, %r_bf1, %r_bf2, %r_bf3}};")
            e("    xor.b32 %r_cp, %r_cp, 16384;")

        issue()
        for mi in range(4):
            for ni in range(2):
                for j in range(4):
                    e(f"    mov.f32 %f_acc_{mi}_{ni}_{j}, 0f00000000;")
        stage_x()
        loop, drain, done = self.lbl("router"), self.lbl("drain"), self.lbl("store")
        e("    mov.u32 %r_k, 1; mad.lo.u32 %r_wo, %r_wid, 2048, 8192;")
        e(f"{loop}:")
        e("    cp.async.wait_group 0; bar.sync 0;")
        e(f"    setp.lt.u32 %p_more, %r_k, 32; @!%p_more bra {drain};")
        issue()
        e(f"{drain}:")
        a = [f"%r_a{j}" for j in range(4)]
        w = [f"%r_w{j}" for j in range(4)]
        for ks in range(4):
            e(f"    xor.b32 %r_lk, %r_ldm, {ks*32}; add.u32 %r_lk, %r_base, %r_lk;")
            e("    add.u32 %r_lw, %r_lk, %r_wo;")
            emit_ldmatrix(self, w, "%r_lw")
            for mi in range(4):
                emit_ldmatrix(self, a, f"%r_lk+{mi*2048}")
                for ni in range(2):
                    d = [f"%f_acc_{mi}_{ni}_{j}" for j in range(4)]
                    # x4 returns low K for both 8-row groups, then high K.
                    emit_mma(self, "f32.bf16.bf16.f32", d, a, [w[ni], w[ni+2]], d)
        e(f"    @!%p_more bra {done};")
        stage_x()
        e("    xor.b32 %r_ldm, %r_ldm, 16384; add.u32 %r_k, %r_k, 1;")
        e(f"    bra {loop};")
        e(f"{done}:")
        e("    ld.param.u64 %rd_out, [p_OutLogits];")
        e("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_t4, %r_lane, 3;")
        e("    mad.lo.u32 %r_n, %r_wid, 16, %r_n0; mad.lo.u32 %r_n, %r_t4, 2, %r_n;")
        e("    add.u32 %r_m, %r_m0, %r_gid; mad.lo.u32 %r_pos, %r_m, 256, %r_n;")
        e("    mul.wide.u32 %rd_off, %r_pos, 4; add.u64 %rd_dst, %rd_out, %rd_off;")
        for mi in range(4):
            for half in range(2):
                row = mi*16 + half*8
                e(f"    add.u32 %r_mi, %r_m, {row}; setp.lt.u32 %p_ok, %r_mi, %r_M;")
                for ni in range(2):
                    d = _vec(f"%f_acc_{mi}_{ni}_{half*2+j}" for j in range(2))
                    e(f"    @%p_ok st.global.v2.f32 [%rd_dst+{row*1024+ni*32}], {d};")
        e("    ret;")
        e(f"{gate}:")
        self._emit_router_shared_gate()
        self.end_kernel()

    def _emit_router_shared_gate(self):
        """Same FP16 inputs, FP32 dot order and sigmoid as router_gemv_bf16_v2."""
        e = self.emit
        rows, loop = self.lbl("gate_rows"), self.lbl("gate_k")
        e("    ld.param.u64 %rd_sg, [p_ShGateW]; ld.param.u64 %rd_os, [p_OutShGate];")
        e("    mad.lo.u32 %r_m, %r_wid, 16, %r_m0; add.u32 %r_end, %r_m, 16;")
        e("    mul.wide.u32 %rd_l, %r_lane, 16; setp.eq.u32 %p_l0, %r_lane, 0;")
        e(f"{rows}:")
        e("    setp.ge.u32 %p_end, %r_m, %r_M; @%p_end ret;")
        e("    add.u64 %rd_wp, %rd_sg, %rd_l; mul.wide.u32 %rd_off, %r_m, 4096;")
        e("    add.u64 %rd_xp, %rd_X, %rd_off; add.u64 %rd_xp, %rd_xp, %rd_l;")
        for j in range(8):
            e(f"    add.u32 %r_mi, %r_m, {j}; setp.lt.u32 %p_ok{j}, %r_mi, %r_M;")
            e(f"    mov.f32 %f_dot{j}, 0f00000000;")
        e("    mov.u32 %r_k, 0;")
        e(f"{loop}:")
        e("    ld.global.ca.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        for i in range(4):
            e(f"    shl.b32 %r_temp, %r_w{i}, 16; mov.b32 %f_w{2*i}, %r_temp;")
            e(f"    and.b32 %r_temp, %r_w{i}, 0xffff0000; mov.b32 %f_w{2*i+1}, %r_temp;")
        for j in range(8):
            skip = self.lbl("gate_skip")
            e(f"    @!%p_ok{j} bra {skip};")
            e(f"    ld.global.ca.v4.u32 {{%r_x0, %r_x1, %r_x2, %r_x3}}, [%rd_xp+{4096*j}];")
            for i in range(4):
                e(f"    mov.b32 {{%h_lo, %h_hi}}, %r_x{i}; cvt.f32.f16 %f_lo, %h_lo; cvt.f32.f16 %f_hi, %h_hi;")
                e(f"    fma.rn.f32 %f_dot{j}, %f_lo, %f_w{2*i}, %f_dot{j};")
                e(f"    fma.rn.f32 %f_dot{j}, %f_hi, %f_w{2*i+1}, %f_dot{j};")
            e(f"{skip}:")
        e("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_xp, %rd_xp, 512;")
        e(f"    add.u32 %r_k, %r_k, 1; setp.lt.u32 %p_more, %r_k, 8; @%p_more bra {loop};")
        e("    mul.wide.u32 %rd_off, %r_m, 4; add.u64 %rd_sp, %rd_os, %rd_off;")
        for j in range(8):
            e(f"    @!%p_ok{j} ret;")
            for off in (16, 8, 4, 2, 1):
                e(f"    shfl.sync.bfly.b32 %f_sh, %f_dot{j}, {off}, 31, 0xffffffff;")
                e(f"    add.f32 %f_dot{j}, %f_dot{j}, %f_sh;")
            self.emit_fast_sigmoid("%f_gate", f"%f_dot{j}")
            e(f"    @%p_l0 st.global.f32 [%rd_sp+{j*4}], %f_gate;")
        e(f"    add.u32 %r_m, %r_m, 8; setp.lt.u32 %p_more, %r_m, %r_end; @%p_more bra {rows};")
        e("    ret;")

    def emit_pf_ple_gate_conv_add_fast(self):
        """One CTA per (row, stream), followed by independent 32-row convolutions."""
        self.begin_kernel([
            ".visible .entry pf_ple_gate_norm(",
            "    .param .u64 p_PleKv, .param .u64 p_X4, .param .u64 p_NormK, .param .u64 p_NormQ,",
            "    .param .u64 p_NormC, .param .u64 p_GvnOut, .param .u32 p_M",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_KV, [p_PleKv]; ld.param.u64 %rd_X4, [p_X4];")
        self.emit("    ld.param.u64 %rd_NK, [p_NormK]; ld.param.u64 %rd_NQ, [p_NormQ]; ld.param.u64 %rd_NC, [p_NormC];")
        self.emit("    ld.param.u64 %rd_SN, [p_GvnOut]; ld.param.u32 %r_M, [p_M];")
        self.emit("    mov.u32 %r_s, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        l_pex = self.lbl("pex")
        self.emit(f"    setp.ge.u32 %p_po, %r_m, %r_M; setp.ge.u32 %p_so, %r_s, 4; or.pred %p_po, %p_po, %p_so; @%p_po bra {l_pex};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mov.u32 %r_sbase, smem;")
        self.emit("    mul.wide.u32 %rd_xs, %r_s, 8192; mul.wide.u32 %rd_s2, %r_s, 4096;")
        self.emit("    mul.wide.u32 %rd_t16, %r_tid, 16; mul.wide.u32 %rd_t8, %r_tid, 8;")
        self.emit("    add.u64 %rd_nqp, %rd_NQ, %rd_s2; add.u64 %rd_nqp, %rd_nqp, %rd_t8;")
        self.emit("    add.u64 %rd_nkp, %rd_NK, %rd_s2; add.u64 %rd_nkp, %rd_nkp, %rd_t8;")
        self.emit("    add.u64 %rd_ncp, %rd_NC, %rd_s2; add.u64 %rd_ncp, %rd_ncp, %rd_t8;")

        self.emit("    mul.wide.u32 %rd_xm, %r_m, 32768; add.u64 %rd_xp, %rd_X4, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    ld.global.v4.f32 {%f_q0,%f_q1,%f_q2,%f_q3}, [%rd_xp]; ld.global.v4.f32 {%f_q4,%f_q5,%f_q6,%f_q7}, [%rd_xp+4096];")
        self.emit("    mul.wide.u32 %rd_km, %r_m, 40960; add.u64 %rd_kb, %rd_KV, %rd_km;")
        self.emit("    add.u64 %rd_kp, %rd_kb, %rd_xs; add.u64 %rd_kp, %rd_kp, %rd_t16;")
        self.emit("    ld.global.cs.v4.f32 {%f_k0,%f_k1,%f_k2,%f_k3}, [%rd_kp]; ld.global.cs.v4.f32 {%f_k4,%f_k5,%f_k6,%f_k7}, [%rd_kp+4096];")
        self.emit("    add.u64 %rd_vp, %rd_kb, 32768; add.u64 %rd_vp, %rd_vp, %rd_t16;")
        self.emit("    ld.global.cs.v4.f32 {%f_v0,%f_v1,%f_v2,%f_v3}, [%rd_vp]; ld.global.cs.v4.f32 {%f_v4,%f_v5,%f_v6,%f_v7}, [%rd_vp+4096];")

        self.emit("    mov.f32 %f_qs, 0f00000000; mov.f32 %f_ks, 0f00000000;")
        for i in range(8):
            self.emit(f"    fma.rn.f32 %f_qs, %f_q{i}, %f_q{i}, %f_qs; fma.rn.f32 %f_ks, %f_k{i}, %f_k{i}, %f_ks;")
        self.emit_cta_sum_256("%f_qs", 0)
        self.emit_cta_sum_256("%f_ks", 0)
        self.emit("    mul.f32 %f_qs, %f_qs, 0f3A000000; add.f32 %f_qs, %f_qs, 0f358637BD; rsqrt.approx.f32 %f_rq, %f_qs;")
        self.emit("    mul.f32 %f_ks, %f_ks, 0f3A000000; add.f32 %f_ks, %f_ks, 0f358637BD; rsqrt.approx.f32 %f_rk, %f_ks;")

        self.emit("    mov.f32 %f_dot, 0f00000000;")
        for hi, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.ca.v2.u32 {{%r_a0,%r_a1}}, [%rd_nqp+{boff}]; ld.global.ca.v2.u32 {{%r_b0,%r_b1}}, [%rd_nkp+{boff}];")
            for k in range(4):
                ra, rb = ("%r_a0" if k < 2 else "%r_a1"), ("%r_b0" if k < 2 else "%r_b1")
                if k % 2 == 0:
                    self.emit(f"    shl.b32 %r_ta, {ra}, 16; shl.b32 %r_tb, {rb}, 16;")
                else:
                    self.emit(f"    and.b32 %r_ta, {ra}, 0xFFFF0000; and.b32 %r_tb, {rb}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_wa, %r_ta; add.f32 %f_wa, %f_wa, 0f3F800000; mov.b32 %f_wb, %r_tb; add.f32 %f_wb, %f_wb, 0f3F800000;")
                self.emit(f"    mul.f32 %f_qa, %f_q{hi+k}, %f_rq; mul.f32 %f_qa, %f_qa, %f_wa;")
                self.emit(f"    mul.f32 %f_ka, %f_k{hi+k}, %f_rk; mul.f32 %f_ka, %f_ka, %f_wb;")
                self.emit("    fma.rn.f32 %f_dot, %f_qa, %f_ka, %f_dot;")
        self.emit_cta_sum_256("%f_dot", 0)
        self.emit("    mul.f32 %f_g, %f_dot, 0f3CB504F3; abs.f32 %f_ga, %f_g; max.f32 %f_ga, %f_ga, 0f358637BD; sqrt.approx.f32 %f_gsq, %f_ga;")
        self.emit("    setp.eq.f32 %p_gz, %f_g, 0f00000000; setp.lt.f32 %p_gn, %f_g, 0f00000000; neg.f32 %f_gsqn, %f_gsq;")
        self.emit("    selp.f32 %f_g, %f_gsqn, %f_gsq, %p_gn; selp.f32 %f_g, 0f00000000, %f_g, %p_gz;")
        self.emit_fast_sigmoid("%f_gate", "%f_g")

        self.emit("    mov.f32 %f_vs, 0f00000000;")
        for i in range(8):
            self.emit(f"    mul.f32 %f_v{i}, %f_v{i}, %f_gate; fma.rn.f32 %f_vs, %f_v{i}, %f_v{i}, %f_vs;")
        self.emit_cta_sum_256("%f_vs", 0)
        self.emit("    mul.f32 %f_vs, %f_vs, 0f3A000000; add.f32 %f_vs, %f_vs, 0f358637BD; rsqrt.approx.f32 %f_rv, %f_vs;")

        for hi, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.ca.v2.u32 {{%r_c0,%r_c1}}, [%rd_ncp+{boff}];")
            for k in range(4):
                rc = "%r_c0" if k < 2 else "%r_c1"
                self.emit(f"    shl.b32 %r_tc, {rc}, 16;" if k % 2 == 0 else f"    and.b32 %r_tc, {rc}, 0xFFFF0000;")
                self.emit(f"    mov.b32 %f_wc, %r_tc; add.f32 %f_wc, %f_wc, 0f3F800000; mul.f32 %f_n{hi+k}, %f_v{hi+k}, %f_rv; mul.f32 %f_n{hi+k}, %f_n{hi+k}, %f_wc;")

        # Preserve the serial (q + gated_v) + conv rounding across the kernel boundary.
        self.emit("    add.u64 %rd_snp, %rd_SN, %rd_xm; add.u64 %rd_snp, %rd_snp, %rd_xs; add.u64 %rd_snp, %rd_snp, %rd_t16;")
        for i in range(8):
            self.emit(f"    add.rn.f32 %f_q{i}, %f_q{i}, %f_v{i};")
        for hi, off in ((0, 0), (4, 4096)):
            n = _vec(f"%f_n{i}" for i in range(hi, hi+4))
            q = _vec(f"%f_q{i}" for i in range(hi, hi+4))
            self.emit(f"    st.global.v4.f32 [%rd_snp+{off}], {n}; st.global.v4.f32 [%rd_xp+{off}], {q};")
        self.emit(f"{l_pex}: ret;")
        self.end_kernel()
        self._emit_ple_conv_add_par()

    def _emit_ple_conv_add_par(self):
        """Grid (64, ceil(M/32)). State input and output are distinct [8192,9] arrays."""
        self.begin_kernel([
            ".visible .entry pf_ple_conv_add_par(",
            "    .param .u64 p_GvnIn, .param .u64 p_X4, .param .u64 p_ConvW,",
            "    .param .u64 p_ConvStIn, .param .u64 p_ConvStOut, .param .u32 p_M",
            ")",
            ".reqntid 128, 1, 1",
            "{",
        ])
        e = self.emit
        e("    ld.param.u64 %rd_G, [p_GvnIn]; ld.param.u64 %rd_X, [p_X4]; ld.param.u64 %rd_W, [p_ConvW];")
        e("    ld.param.u64 %rd_In, [p_ConvStIn]; ld.param.u64 %rd_Out, [p_ConvStOut]; ld.param.u32 %r_M, [p_M];")
        e("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_by, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        e("    mad.lo.u32 %r_ch, %r_bx, 128, %r_tid; shl.b32 %r_m, %r_by, 5;")
        e("    setp.ge.u32 %p_out, %r_m, %r_M; @%p_out ret;")
        e("    add.u32 %r_end, %r_m, 32; min.u32 %r_end, %r_end, %r_M;")
        e("    mul.wide.u32 %rd_off, %r_ch, 8; add.u64 %rd_wp, %rd_W, %rd_off;")
        e("    ld.global.ca.v2.u32 {%r_w01, %r_w23}, [%rd_wp];")
        e("    mul.wide.u32 %rd_so, %r_ch, 36; add.u64 %rd_si, %rd_In, %rd_so;")
        e("    mad.lo.u32 %r_i, %r_m, 8192, %r_ch; mul.wide.u32 %rd_off, %r_i, 4;")
        e("    add.u64 %rd_g, %rd_G, %rd_off; add.u64 %rd_x, %rd_X, %rd_off;")
        # Only the first chunk needs old state. Other chunks read nine preceding Gvn rows.
        e("    setp.eq.u32 %p_first, %r_m, 0; sub.u64 %rd_hist, %rd_g, 294912;")
        for i in range(9):
            e(f"    @%p_first ld.global.ca.f32 %f_h{i}, [%rd_si+{i*4}];")
            e(f"    @!%p_first ld.global.ca.f32 %f_h{i}, [%rd_hist+{i*32768}];")
        for i, word in ((0, "%r_w01"), (2, "%r_w23")):
            e(f"    shl.b32 %r_u, {word}, 16; mov.b32 %f_w{i}, %r_u;")
            e(f"    and.b32 %r_u, {word}, 0xFFFF0000; mov.b32 %f_w{i+1}, %r_u;")

        # Unroll a full register ring. Each normalized sample is loaded once per chunk.
        loop, done = self.lbl("conv"), self.lbl("history")
        e(f"{loop}:")
        for i in range(9):
            e(f"    setp.ge.u32 %p_done, %r_m, %r_end; @%p_done bra {done};")
            e(f"    ld.global.ca.f32 %f_cur, [%rd_g+{i*32768}]; ld.global.f32 %f_x, [%rd_x+{i*32768}];")
            e(f"    mul.f32 %f_co, %f_h{i}, %f_w0;")
            e(f"    fma.rn.f32 %f_co, %f_h{(i+3)%9}, %f_w1, %f_co;")
            e(f"    fma.rn.f32 %f_co, %f_h{(i+6)%9}, %f_w2, %f_co;")
            e("    fma.rn.f32 %f_co, %f_cur, %f_w3, %f_co;")
            self.emit_fast_silu("%f_co", "%f_co", "%f_st")
            e(f"    add.f32 %f_x, %f_x, %f_co; st.global.f32 [%rd_x+{i*32768}], %f_x;")
            e(f"    mov.f32 %f_h{i}, %f_cur; add.u32 %r_m, %r_m, 1;")
        e("    add.u64 %rd_g, %rd_g, 294912; add.u64 %rd_x, %rd_x, 294912;")
        e(f"    bra {loop};")
        e(f"{done}:")
        e("    setp.ne.u32 %p_skip, %r_end, %r_M; @%p_skip ret;")
        # Last chunk only. The state is the last nine rows of concat(old_state, Gvn).
        e("    add.u64 %rd_so, %rd_Out, %rd_so; mul.wide.u32 %rd_off, %r_M, 4;")
        e("    add.u64 %rd_si, %rd_si, %rd_off; mad.lo.u32 %r_i, %r_M, 8192, %r_ch;")
        e("    mul.wide.u32 %rd_off, %r_i, 4; add.u64 %rd_g, %rd_G, %rd_off; sub.u64 %rd_g, %rd_g, 294912;")
        for i in range(9):
            e(f"    setp.lt.u32 %p_old, %r_M, {9-i};")
            e(f"    @%p_old ld.global.ca.f32 %f_sv, [%rd_si+{i*4}];")
            e(f"    @!%p_old ld.global.ca.f32 %f_sv, [%rd_g+{i*32768}];")
            e(f"    st.global.f32 [%rd_so+{i*4}], %f_sv;")
        e("    ret;")
        self.end_kernel()

    def emit_pf_row_pow2_shift_f16(self):
        self.begin_kernel([
            ".visible .entry pf_row_pow2_shift_f16(",
            "    .param .u64 p_Xin, .param .u64 p_Xout, .param .u64 p_Shift,",
            "    .param .u32 p_M, .param .u32 p_K, .param .f32 p_Thresh",
            ")",
            ".reqntid 256, 1, 1",
            "{",
        ], smem_bytes=32)
        self.emit("    ld.param.u64 %rd_Xi, [p_Xin]; ld.param.u64 %rd_Xo, [p_Xout]; ld.param.u64 %rd_Sh, [p_Shift];")
        self.emit("    ld.param.u32 %r_M, [p_M]; ld.param.u32 %r_K, [p_K]; ld.param.f32 %f_thr, [p_Thresh];")
        self.emit("    mov.u32 %r_m, %ctaid.x; mov.u32 %r_tid, %tid.x;")
        l_ex = self.lbl("ex")
        self.emit(f"    setp.ge.u32 %p_oob, %r_m, %r_M; @%p_oob bra {l_ex};")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mov.u32 %r_sbase, smem;")
        self.emit("    shl.b32 %r_rb, %r_K, 1; mul.wide.u32 %rd_mo, %r_m, %r_rb;")
        self.emit("    add.u64 %rd_ri, %rd_Xi, %rd_mo; add.u64 %rd_ro, %rd_Xo, %rd_mo;")

        self.emit("    mov.f32 %f_amx, 0f00000000; setp.eq.u32 %p_t0, %r_tid, 0;")
        self.emit("    cvt.u32.u64 %r_ari, %rd_ri; cvt.u32.u64 %r_aro, %rd_ro;")
        e = self.emit
        # A vector fits iff both pointers and the byte count have its alignment.
        e("    or.b32 %r_am, %r_ari, %r_aro; or.b32 %r_am, %r_am, %r_rb;")
        e("    and.b32 %r_t, %r_am, 15; setp.eq.u32 %p_vec, %r_t, 0;")
        e("    and.b32 %r_t, %r_am, 3; setp.eq.u32 %p_pair, %r_t, 0;")
        e("    mov.b32 %r_max2, 0;")
        scalar, pair, reduce = self.lbl("scalar"), self.lbl("pair"), self.lbl("reduce")
        e(f"    @!%p_pair bra {scalar}; @!%p_vec bra {pair};")
        e("    mul.wide.u32 %rd_vec, %r_tid, 16; add.u64 %rd_pi, %rd_ri, %rd_vec;")
        e("    shl.b32 %r_k0, %r_tid, 3;")

        def max_pair(word):
            # Seed both lanes with +0 and ignore NaNs, as in max.f32.
            e(f"    and.b32 %r_mag, {word}, 0x7fff7fff; max.f16x2 %r_max2, %r_max2, %r_mag;")

        # Keep up to four vectors per thread live across the CTA reduction.
        cached = [[f"%r_v{i}_{j}" for j in range(4)] for i in range(4)]
        for i, words in enumerate(cached):
            e(f"    add.u32 %r_k, %r_k0, {2048*i}; setp.ge.u32 %p_d, %r_k, %r_K; @%p_d bra {reduce};")
            e(f"    ld.global.ca.v4.u32 {_vec(words)}, [%rd_pi+{4096*i}];")
            for word in words:
                max_pair(word)

        def stream(width, finish, write):
            """Generic tail for K > 8192 and all unaligned rows."""
            loop = self.lbl("shift")
            ty = {1: "b16", 2: "u32", 8: "v4.u32"}[width]
            words = [f"%r_u{j}" for j in range(width//2)]
            dst = {1: "%h_0", 2: "%r_u0", 8: _vec(words)}[width]
            e(f"    mad.lo.u32 %r_k, %r_tid, {width}, {8192 if width == 8 else 0};")
            e(f"{loop}:")
            e(f"    setp.ge.u32 %p_d, %r_k, %r_K; @%p_d bra {finish};")
            e("    mul.wide.u32 %rd_ko, %r_k, 2; add.u64 %rd_pi, %rd_ri, %rd_ko;")
            e(f"    ld.global.ca.{ty} {dst}, [%rd_pi];")
            if write:
                e("    add.u64 %rd_po, %rd_ro, %rd_ko;")
                if words:
                    self._emit_scale_pairs(words)
                else:
                    e("    @!%p_z cvt.f32.f16 %f_t, %h_0; @!%p_z mul.rn.f32 %f_t, %f_t, %f_sc;")
                    e("    @!%p_z cvt.rn.f16.f32 %h_0, %f_t;")
                e(f"    st.global.{ty} [%rd_po], {dst};")
            elif words:
                for word in words:
                    max_pair(word)
            else:
                e("    cvt.f32.f16 %f_t, %h_0; abs.f32 %f_t, %f_t; max.f32 %f_amx, %f_amx, %f_t;")
            e(f"    add.u32 %r_k, %r_k, {256*width}; bra {loop};")

        stream(8, reduce, False)
        e(f"{pair}:")
        stream(2, reduce, False)
        e(f"{scalar}:")
        stream(1, reduce, False)
        e(f"{reduce}:")
        e("    mov.b32 {%h_0, %h_1}, %r_max2; cvt.f32.f16 %f_a, %h_0; cvt.f32.f16 %f_b, %h_1;")
        e("    max.f32 %f_amx, %f_amx, %f_a; max.f32 %f_amx, %f_amx, %f_b;")
        # Nonnegative float bits are ordered as unsigned integers.
        e("    mov.b32 %r_amx, %f_amx; redux.sync.max.u32 %r_amx, %r_amx, 0xffffffff; mov.b32 %f_amx, %r_amx;")
        l_w = self.lbl("wm")
        self.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {l_w};")
        self.emit("    shl.b32 %r_wo, %r_wid, 2; add.u32 %r_wo, %r_sbase, %r_wo; st.shared.f32 [%r_wo], %f_amx;")
        self.emit(f"{l_w}: bar.sync 0; ld.shared.f32 %f_amx, [%r_sbase];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_st, [%r_sbase+{w*4}]; max.f32 %f_amx, %f_amx, %f_st;")

        self.emit("    mov.u32 %r_sh, 0; mov.f32 %f_sc, 0f3F800000;")
        self.emit("    setp.gt.f32 %p_gt, %f_amx, %f_thr; setp.gt.and.f32 %p_gt, %f_thr, 0f00000000, %p_gt;")
        l_sd = self.lbl("shd")
        self.emit(f"    @!%p_gt bra {l_sd};")
        self.emit("    div.rn.f32 %f_rat, %f_amx, %f_thr; mov.b32 %r_rbits, %f_rat;")
        self.emit("    shr.u32 %r_re, %r_rbits, 23; and.b32 %r_re, %r_re, 0xFF; sub.s32 %r_sh, %r_re, 127;")
        self.emit("    and.b32 %r_rm, %r_rbits, 0x007FFFFF; setp.ne.u32 %p_fr, %r_rm, 0; @%p_fr add.s32 %r_sh, %r_sh, 1;")
        self.emit("    max.s32 %r_sh, %r_sh, 1; min.s32 %r_sh, %r_sh, 30;")
        self.emit("    sub.u32 %r_se, 127, %r_sh; shl.b32 %r_se, %r_se, 23; mov.b32 %f_sc, %r_se;")
        self.emit("    mul.rn.f32 %f_chk, %f_amx, %f_sc; setp.gt.f32 %p_bp, %f_chk, %f_thr;")
        self.emit("    @%p_bp add.u32 %r_sh, %r_sh, 1; @%p_bp min.s32 %r_sh, %r_sh, 30;")
        self.emit("    @%p_bp sub.u32 %r_se, 127, %r_sh; @%p_bp shl.b32 %r_se, %r_se, 23; @%p_bp mov.b32 %f_sc, %r_se;")
        self.emit(f"{l_sd}:")

        l_nws = self.lbl("nws")
        self.emit(f"    setp.ne.u64 %p_shok, %rd_Sh, 0; and.pred %p_ws, %p_t0, %p_shok; @!%p_ws bra {l_nws};")
        self.emit("    mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_sp, %rd_Sh, %rd_m4; st.global.u32 [%rd_sp], %r_sh;")
        self.emit(f"{l_nws}:")

        # Fast exit if in-place and sh == 0
        self.emit("    setp.eq.u32 %p_z, %r_sh, 0; setp.eq.u64 %p_ip, %rd_ri, %rd_ro; and.pred %p_done, %p_z, %p_ip;")
        self.emit(f"    @%p_done bra {l_ex};")

        scalar, pair = self.lbl("scalar"), self.lbl("pair")
        e(f"    @!%p_pair bra {scalar};")
        e("    setp.gt.u32 %p_wide, %r_sh, 24; cvt.rn.f16.f32 %h_sc, %f_sc; mov.b32 %r_sc2, {%h_sc, %h_sc};")
        e(f"    @!%p_vec bra {pair};")
        e("    add.u64 %rd_po, %rd_ro, %rd_vec;")
        for i, words in enumerate(cached):
            e(f"    add.u32 %r_k, %r_k0, {2048*i}; setp.ge.u32 %p_d, %r_k, %r_K; @%p_d bra {l_ex};")
            self._emit_scale_pairs(words)
            e(f"    st.global.v4.u32 [%rd_po+{i*4096}], {_vec(words)};")
        stream(8, l_ex, True)
        e(f"{pair}:")
        stream(2, l_ex, True)
        e(f"{scalar}:")
        stream(1, l_ex, True)
        e(f"{l_ex}: ret;")
        self.end_kernel()

    def _emit_scale_pairs(self, words):
        """2^-shift is an exact half down to 2^-24. Use FP32 for smaller factors."""
        e = self.emit
        done, wide = self.lbl("copy"), self.lbl("wide")
        e(f"    @%p_z bra {done}; @%p_wide bra {wide};")
        for word in words:
            e(f"    mul.rn.f16x2 {word}, {word}, %r_sc2;")
        e(f"    bra {done};")
        e(f"{wide}:")
        for word in words:
            e(f"    mov.b32 {{%h_0, %h_1}}, {word};")
            for j in range(2):
                e(f"    cvt.f32.f16 %f_t, %h_{j}; mul.rn.f32 %f_t, %f_t, %f_sc; cvt.rn.f16.f32 %h_{j}, %f_t;")
            e(f"    mov.b32 {word}, {{%h_0, %h_1}};")
        e(f"{done}:")

    def emit_pf_hc_down_silu(self, acc_f16: bool):
        """Grid (2, ceil(M/32)). Warp 0 in block x=0 also computes the padded injection tile."""
        name = "pf_hc_down_silu_f16" if acc_f16 else "pf_hc_down_silu_f32"
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W, .param .u64 p_S, .param .u64 p_Xn,",
            "    .param .u64 p_Bot, .param .u64 p_Inj, .param .u64 p_Shift,",
            "    .param .u32 p_M, .param .u32 p_HasInj",
            ")",
            ".reqntid 256, 1, 1",
            ".maxnreg 128",
            "{",
        ], smem_bytes=8192)
        e = self.emit
        e("    ld.param.u64 %rd_W, [p_W]; ld.param.u64 %rd_S, [p_S]; ld.param.u64 %rd_X, [p_Xn];")
        e("    ld.param.u64 %rd_Inj, [p_Inj]; ld.param.u32 %r_HI, [p_HasInj]; ld.param.u32 %r_M, [p_M];")
        e("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_by, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        e(f"    mul.lo.u32 %r_m0, %r_by, {PF_HC_DOWN_BM}; setp.ge.u32 %p_end, %r_m0, %r_M; @%p_end ret;")
        e(f"    setp.ge.u32 %p_end, %r_bx, {PF_HC_DOWN_GRID_X}; @%p_end ret;")
        e("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_t4, %r_lane, 3; mov.u32 %r_base, smem;")
        e("    shl.b32 %r_nt, %r_bx, 4; mad.lo.u32 %r_nt, %r_wid, 2, %r_nt;")
        e("    setp.eq.u32 %p_inj, %r_nt, 0; setp.ne.and.u32 %p_inj, %r_HI, 0, %p_inj;")
        e("    setp.ne.and.u64 %p_inj, %rd_Inj, 0, %p_inj;")

        # Packed W[nt,64,32,8] u32 and S[nt,64,8] bf16. Only nt=0 uses the +32 offset.
        e("    mad.lo.u32 %r_wo, %r_nt, 2048, %r_lane; mul.wide.u32 %rd_wo, %r_wo, 32;")
        e("    mad.lo.u32 %r_so, %r_nt, 256, %r_t4; mul.wide.u32 %rd_so, %r_so, 4;")
        e("    add.u64 %rd_wp, %rd_W, %rd_wo; add.u64 %rd_sp, %rd_S, %rd_so;")
        _emit_swizzle(self)
        e("    add.u32 %r_cp, %r_base, %r_cp; add.u32 %r_m, %r_m0, %r_cr;")
        e("    setp.lt.u32 %p_live, %r_m, %r_M; selp.u32 %r_sz, 16, 0, %p_live;")
        e("    mad.lo.u32 %r_xv, %r_m, 1024, %r_cv; mul.wide.u32 %rd_xo, %r_xv, 16;")
        e("    add.u64 %rd_xp, %rd_X, %rd_xo; selp.u64 %rd_xp, %rd_xp, %rd_X, %p_live;")
        emit_cp_async_16(self, "%r_cp", "%rd_xp", "%r_sz")
        e("    cp.async.commit_group;")
        for mi in range(2):
            for ni in range(3):
                for j in range(4):
                    e(f"    mov.f32 %f_acc_{mi}_{ni}_{j}, 0f00000000;")
        if acc_f16:
            e("    mov.b32 %r_zero, 0; mov.b32 %r_bias, 0x48; mov.b32 %r_offset, 0xC880C880;")
        else:
            e("    mov.b32 %r_bias, 0x64006400; mov.b32 %r_offset, 0x64806480;")

        loop, drain = self.lbl("hc_k"), self.lbl("hc_drain")
        e("    mov.u32 %r_kt, 0;")
        e(f"{loop}:")
        for half in range(2):
            for ni, delta in enumerate((0, 1, 32)):
                pred = "@%p_inj " if ni == 2 else ""
                words = _vec(f"%r_w{ni}_{ks}" for ks in range(4))
                e(f"    {pred}ld.global.ca.v4.u32 {words}, [%rd_wp+{delta*65536+half*16}];")
                if half:
                    e(f"    {pred}ld.global.ca.u32 %r_sc{ni}, [%rd_sp+{delta*1024}];")
            e("    cp.async.wait_group 0; bar.sync 0;")
            if half:
                e("    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, 64;")
                e(f"    @!%p_more bra {drain};")
                e("    add.u64 %rd_xp, %rd_xp, 256;")
                emit_cp_async_16(self, "%r_cp", "%rd_xp", "%r_sz")
                e("    cp.async.commit_group;")
                e(f"{drain}:")
            else:
                emit_cp_async_16(self, "%r_cp+4096", "%rd_xp+128", "%r_sz")
                e("    cp.async.commit_group;")
            self._emit_hc_half(acc_f16, half)

        for ni in range(3):
            if ni == 2:
                skip = self.lbl("no_injection")
                e(f"    @!%p_inj bra {skip};")
            e(f"    shl.b32 %r_sl, %r_sc{ni}, 16; and.b32 %r_sh, %r_sc{ni}, 0xffff0000;")
            e("    mov.b32 %f_s0, %r_sl; mov.b32 %f_s1, %r_sh;")
            if acc_f16:
                e("    mul.f32 %f_s0, %f_s0, 0f43000000; mul.f32 %f_s1, %f_s1, 0f43000000;")
            for mi in range(2):
                for j in range(4):
                    acc = f"%f_acc_{mi}_{ni}_{j}"
                    val = f"%f_c_{mi}_{ni}_{j}"
                    if acc_f16:
                        if j % 2 == 0:
                            e(f"    mov.b32 {{%h_0, %h_1}}, %r_c_{mi}_{ni}_{j//2};")
                        e(f"    cvt.f32.f16 %f_val, %h_{j%2};")
                        val = "%f_val"
                    e(f"    fma.rn.f32 {acc}, {val}, %f_s{j%2}, {acc};")
        e(f"{skip}:")
        e("    add.u64 %rd_wp, %rd_wp, 1024; add.u64 %rd_sp, %rd_sp, 16;")
        e(f"    @%p_more bra {loop};")
        self._emit_hc_store()
        self.end_kernel()

    def _emit_hc_half(self, acc_f16, half):
        """Four K16 steps. Reuse both X fragments for the optional third MMA."""
        e = self.emit
        types = "f16.f16.f16.f16" if acc_f16 else "f32.f16.f16.f32"
        selectors = ("0x4140", "0x4342") if acc_f16 else ("0x5150", "0x5352")
        op = "add" if acc_f16 else "sub"
        a = [[f"%r_a{mi}_{j}" for j in range(4)] for mi in range(2)]
        for ks in range(4):
            e(f"    xor.b32 %r_lk, %r_ldm, {ks*32}; add.u32 %r_lk, %r_base, %r_lk;")
            for mi in range(2):
                emit_ldmatrix(self, a[mi], f"%r_lk+{4096*half+2048*mi}")
            for ni in range(3):
                if ni == 2:
                    skip = self.lbl("no_tile")
                    e(f"    @!%p_inj bra {skip};")
                for j, sel in enumerate(selectors):
                    e(f"    prmt.b32 %r_b{j}, %r_w{ni}_{ks}, %r_bias, {sel};")
                    e(f"    {op}.f16x2 %r_b{j}, %r_b{j}, %r_offset;")
                for mi in range(2):
                    if acc_f16:
                        d = [f"%r_c_{mi}_{ni}_{j}" for j in range(2)]
                        c = ["%r_zero", "%r_zero"] if half == ks == 0 else d
                    else:
                        d = [f"%f_c_{mi}_{ni}_{j}" for j in range(4)]
                        if half == ks == 0:
                            for reg in d:
                                e(f"    mov.f32 {reg}, 0f00000000;")
                        c = d
                    emit_mma(self, types, d, a[mi], ["%r_b0", "%r_b1"], c)
            e(f"{skip}:")

    def _emit_hc_store(self):
        e = self.emit
        e("    ld.param.u64 %rd_Bot, [p_Bot]; ld.param.u64 %rd_Sh, [p_Shift];")
        e("    shl.b32 %r_t2, %r_t4, 1; mad.lo.u32 %r_col, %r_nt, 8, %r_t2;")
        e("    setp.lt.and.u32 %p_save, %r_t4, 2, %p_inj;")
        e("    add.u32 %r_row0, %r_m0, %r_gid;")
        for mi in range(2):
            for ri in range(2):
                done = self.lbl("hc_next")
                e(f"    add.u32 %r_row, %r_row0, {16*mi+8*ri};")
                e(f"    setp.ge.u32 %p_tail, %r_row, %r_M; @%p_tail bra {done};")
                self.emit_load_row_shift("%rd_Sh", "%r_row", "%f_rsh")
                e("    mul.f32 %f_rsh4, %f_rsh, 0f3E800000;")
                e("    mad.lo.u32 %r_bi, %r_row, 256, %r_col; mul.wide.u32 %rd_bo, %r_bi, 2;")
                e("    add.u64 %rd_bp, %rd_Bot, %rd_bo;")
                for ni in range(3):
                    if ni == 2:
                        e(f"    @!%p_save bra {done};")
                    for j in range(2):
                        v = f"%f_v{j}"
                        e(f"    mul.rn.f32 {v}, %f_acc_{mi}_{ni}_{2*ri+j}, %f_rsh4;")
                        if ni == 2:
                            self.emit_fast_sigmoid(v, v)
                            e(f"    mul.f32 {v}, {v}, 0f40000000;")
                        else:
                            self.emit_fast_silu(v, v, "%f_st")
                            e(f"    cvt.rn.f16.f32 %h_{j}, {v};")
                    if ni == 2:
                        e("    mad.lo.u32 %r_ii, %r_row, 4, %r_t2; mul.wide.u32 %rd_io, %r_ii, 4;")
                        e("    add.u64 %rd_ip, %rd_Inj, %rd_io; st.global.v2.f32 [%rd_ip], {%f_v0, %f_v1};")
                    else:
                        e(f"    mov.b32 %r_pair, {{%h_0, %h_1}}; st.global.u32 [%rd_bp+{16*ni}], %r_pair;")
                e(f"{done}:")
        e("    ret;")
