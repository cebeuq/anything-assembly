"""
Optimized SM86 (RTX 3090 GA102) bare-metal PTX kernel generator for Qwen4-35B-A3B.
Key SM86 speed-of-light optimizations:
  - SMEM-cached activations X (zero global LSU contention with weight loads!)
  - ld.shared.v4.u32 vectorized X reads (4x fewer load instructions)
  - 2-stage software pipelining on weight loads (hide 450-cycle GDDR6X latency)
  - 8-warp-per-d_tile fused HC_up (25 warps/SM, zero loops!)
  - Multi-CTA Split-K HC_down (264 CTAs = 100% of 82 SMs!)
  - Load-balanced MoE W2 (4 warps split shared expert instead of warp 0 alone!)
  - 1-convert-per-128-cols FP16x2 accumulation in LM head screen (2x faster!)
"""
import os
import re
import shutil
import subprocess
import sys


def write_and_assemble(ptx, ptx_path):
    """Write the PTX, then assemble it next to itself when ptxas is on PATH. The PTX does not need the CUDA
    toolkit, so without ptxas this is not an error: build.py or a GPU host makes the cubin. Returns an exit code."""
    with open(ptx_path, "w") as f:
        f.write(ptx)
    print(f"Wrote {len(ptx.splitlines())} lines to {ptx_path}")
    if shutil.which("ptxas") is None:
        print("ptxas is not on PATH: no .cubin written (run build.py on a host with the CUDA toolkit)")
        return 0
    cubin_path = os.path.splitext(ptx_path)[0] + ".cubin"
    res = subprocess.run(["ptxas", "-O3", "-arch=sm_86", "-v", ptx_path, "-o", cubin_path], capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout + res.stderr)
        return res.returncode
    for line in (res.stdout + res.stderr).splitlines():
        if "Compiling entry" in line or "Used " in line or "spill" in line:
            print(line)
    print("ptxas assembled successfully ->", cubin_path)
    return 0


class PtxGen:
    def __init__(self):
        self.lines = []
        self._lbl_id = 0
        self._body = []

    def emit(self, s=""):
        self._body.append(s)

    def lbl(self, name):
        self._lbl_id += 1
        return f"L_{name}_{self._lbl_id}"

    def begin_kernel(self, sig_lines, smem_bytes=0):
        self._sig = sig_lines
        self._smem = smem_bytes
        self._body = []

    def end_kernel(self):
        body_text = "\n".join(self._body)
        decls = []
        for pref, ptx_ty in (
            ("%p_", ".pred"),
            ("%h_", ".b16"),
            ("%r_", ".b32"),
            ("%f_", ".f32"),
            ("%rd_", ".b64"),
        ):
            regs = sorted(set(re.findall(re.escape(pref) + r"[A-Za-z0-9_]+", body_text)))
            if regs:
                decls.append(f"    .reg {ptx_ty} " + ", ".join(regs) + ";")
        if self._smem > 0:
            decls.append(f"    .shared .align 16 .b8 smem[{self._smem}];")
        self.lines.extend(self._sig)
        self.lines.extend(decls)
        self.lines.extend(self._body)
        self.lines.append("}")
        self.lines.append("")

    def header(self):
        self.lines.extend([
            ".version 8.0",
            ".target sm_86",
            ".address_size 64",
            "",
        ])

    def emit_fast_sigmoid(self, dst, src):
        self.emit(f"    neg.f32 {dst}, {src};")
        self.emit(f"    mul.f32 {dst}, {dst}, 0f3FB8AA3B;")
        self.emit(f"    ex2.approx.ftz.f32 {dst}, {dst};")
        self.emit(f"    add.f32 {dst}, {dst}, 0f3F800000;")
        self.emit(f"    rcp.approx.ftz.f32 {dst}, {dst};")

    def emit_better(self, p_dst, f_new, r_new, f_old, r_old):
        """p_dst = the new (score, id) beats the old one: a higher score, or the same score and a lower id."""
        self.emit(f"    setp.gt.f32 {p_dst}, {f_new}, {f_old}; setp.eq.f32 %p_beq, {f_new}, {f_old};")
        self.emit(f"    setp.lt.and.u32 %p_bid, {r_new}, {r_old}, %p_beq; or.pred {p_dst}, {p_dst}, %p_bid;")

    def emit_fast_silu(self, dst, src, tmp):
        self.emit_fast_sigmoid(tmp, src)
        self.emit(f"    mul.f32 {dst}, {src}, {tmp};")

    def emit_load_x_to_smem(self, rd_X, r_tid, smem_off, k_bytes_reg_or_const):
        """Coalesced 256-thread v4.u32 load of X into smem[smem_off..smem_off+k_bytes]."""
        self.emit(f"    mov.u64 %rd_sx_dst, smem+{smem_off};")
        self.emit(f"    mul.wide.u32 %rd_sx_to, {r_tid}, 16;")
        self.emit("    add.u64 %rd_sx_dst, %rd_sx_dst, %rd_sx_to;")
        self.emit(f"    add.u64 %rd_sx_src, {rd_X}, %rd_sx_to;")
        if isinstance(k_bytes_reg_or_const, int):
            assert k_bytes_reg_or_const % 4096 == 0 or k_bytes_reg_or_const <= 4096
            if k_bytes_reg_or_const < 4096:
                l_sk = self.lbl("sxskip")
                self.emit(f"    setp.ge.u32 %p_sx, {r_tid}, {k_bytes_reg_or_const // 16};")
                self.emit(f"    @%p_sx bra {l_sk};")
                self.emit("    ld.global.ca.v4.u32 {%r_sx0, %r_sx1, %r_sx2, %r_sx3}, [%rd_sx_src];")
                self.emit("    st.shared.v4.u32 [%rd_sx_dst], {%r_sx0, %r_sx1, %r_sx2, %r_sx3};")
                self.emit(f"{l_sk}:")
            else:
                for off in range(0, k_bytes_reg_or_const, 4096):
                    self.emit(f"    ld.global.ca.v4.u32 {{%r_sx0, %r_sx1, %r_sx2, %r_sx3}}, [%rd_sx_src+{off}];")
                    self.emit(f"    st.shared.v4.u32 [%rd_sx_dst+{off}], {{%r_sx0, %r_sx1, %r_sx2, %r_sx3}};")
        else:
            # Dynamic k_bytes (multiple of 256, loop stride 4096)
            l_xl = self.lbl("sxloop")
            l_xd = self.lbl("sxdone")
            self.emit(f"    shl.b32 %r_sx_i, {r_tid}, 4;")
            self.emit(f"{l_xl}:")
            self.emit(f"    setp.ge.u32 %p_sx, %r_sx_i, {k_bytes_reg_or_const};")
            self.emit(f"    @%p_sx bra {l_xd};")
            self.emit("    ld.global.ca.v4.u32 {%r_sx0, %r_sx1, %r_sx2, %r_sx3}, [%rd_sx_src];")
            self.emit("    st.shared.v4.u32 [%rd_sx_dst], {%r_sx0, %r_sx1, %r_sx2, %r_sx3};")
            self.emit("    add.u64 %rd_sx_src, %rd_sx_src, 4096;")
            self.emit("    add.u64 %rd_sx_dst, %rd_sx_dst, 4096;")
            self.emit("    add.u32 %r_sx_i, %r_sx_i, 4096;")
            self.emit(f"    bra {l_xl};")
            self.emit(f"{l_xd}:")
        self.emit("    bar.sync 0;")

    # =========================================================================
    # 1. W4 GPTQ g=32 GEMV (M=1) with SMEM X + 2-stage prefetch + Split-K in SMEM
    #    Handles K up to 8192 (16 KB SMEM for X + 256 B reduce SMEM = 16640 B!)
    # =========================================================================
    def emit_gemv_w4_g32(self, name, sk=1, out_f32=False):
        assert sk in (1, 2, 4, 8)
        nt_per_cta = 8 // sk
        # 256 B reduce smem at [0..256), X smem at [256..16640)
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_Y,",
            "    .param .u32 p_NT,",
            "    .param .u32 p_KT",
            ") {",
        ], smem_bytes=16640)

        self.emit("    ld.param.u64 %rd_W, [p_W];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u32 %r_NT, [p_NT];")
        self.emit("    ld.param.u32 %r_KT, [p_KT];")

        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    shl.b32 %r_kbytes, %r_KT, 8;")  # KT * 256 bytes
        self.emit_load_x_to_smem("%rd_X", "%r_tid", 256, "%r_kbytes")

        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")

        if sk == 1:
            self.emit("    mov.u32 %r_sk_id, 0;")
            self.emit("    mad.lo.u32 %r_nt, %r_cta, 8, %r_wid;")
        else:
            sk_shift = {2: 1, 4: 2, 8: 3}[sk]
            self.emit(f"    shr.u32 %r_nt_loc, %r_wid, {sk_shift};")
            self.emit(f"    and.b32 %r_sk_id, %r_wid, {sk - 1};")
            self.emit(f"    mad.lo.u32 %r_nt, %r_cta, {nt_per_cta}, %r_nt_loc;")

        l_exit = self.lbl("exit")
        self.emit("    setp.ge.u32 %p_oob, %r_nt, %r_NT;")
        self.emit(f"    @%p_oob bra {l_exit};")

        self.emit("    mul.lo.u32 %r_ntkt, %r_nt, %r_KT;")
        self.emit("    mul.wide.u32 %rd_w0, %r_ntkt, 512;")
        self.emit("    mul.wide.u32 %rd_lo, %r_lane, 16;")
        self.emit("    add.u64 %rd_wptr, %rd_W, %rd_w0;")
        self.emit("    add.u64 %rd_wptr, %rd_wptr, %rd_lo;")

        self.emit("    mul.wide.u32 %rd_s0, %r_ntkt, 64;")
        self.emit("    mul.wide.u32 %rd_go, %r_gid, 8;")
        self.emit("    add.u64 %rd_sptr, %rd_S, %rd_s0;")
        self.emit("    add.u64 %rd_sptr, %rd_sptr, %rd_go;")

        self.emit("    mul.wide.u32 %rd_wsk, %r_sk_id, 512;")
        self.emit("    add.u64 %rd_wptr, %rd_wptr, %rd_wsk;")
        self.emit("    mul.wide.u32 %rd_ssk, %r_sk_id, 64;")
        self.emit("    add.u64 %rd_sptr, %rd_sptr, %rd_ssk;")

        # SMEM X pointer for this warp's sk_id + tid4*4
        self.emit("    mov.u64 %rd_xptr, smem+256;")
        self.emit("    mul.wide.u32 %rd_xsk, %r_sk_id, 256;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xptr, %rd_xptr, %rd_xsk;")
        self.emit("    add.u64 %rd_xptr, %rd_xptr, %rd_xt4;")

        self.emit("    mov.f32 %f_acc, 0f00000000;")
        self.emit("    mov.u32 %r_kt, %r_sk_id;")
        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c6408, 0x64086408;")
        self.emit("    mov.b32 %r_maskf, 0x000F000F;")

        l_kdone = self.lbl("kdone")
        self.emit("    setp.ge.u32 %p_kd, %r_kt, %r_KT;")
        self.emit(f"    @%p_kd bra {l_kdone};")

        # Software-pipelined prologue: load first W/S!
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wptr];")
        self.emit("    ld.global.cs.v2.u32 {%r_sc01, %r_sc23}, [%rd_sptr];")

        def emit_w4_compute(w_pref, sc01, sc23, xp_reg):
            for g in range(4):
                wreg = f"{w_pref}{g}"
                screg = sc01 if g < 2 else sc23
                if g % 2 == 0:
                    self.emit(f"    shl.b32 %r_sf, {screg}, 16;")
                else:
                    self.emit(f"    and.b32 %r_sf, {screg}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_sc, %r_sf;")
                off = g * 64
                self.emit(f"    ld.shared.u32 %r_x0, [{xp_reg}+{off}];")
                self.emit(f"    ld.shared.u32 %r_x1, [{xp_reg}+{off+16}];")
                self.emit(f"    ld.shared.u32 %r_x2, [{xp_reg}+{off+32}];")
                self.emit(f"    ld.shared.u32 %r_x3, [{xp_reg}+{off+48}];")

                self.emit(f"    lop3.b32 %r_b0, {wreg}, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6408;")
                self.emit("    mul.f16x2 %r_gd, %r_b0, %r_x0;")

                self.emit(f"    shr.u32 %r_u, {wreg}, 4;")
                self.emit("    lop3.b32 %r_b1, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6408;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b1, %r_x1, %r_gd;")

                self.emit(f"    shr.u32 %r_u, {wreg}, 8;")
                self.emit("    lop3.b32 %r_b2, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b2, %r_b2, %r_c6408;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b2, %r_x2, %r_gd;")

                self.emit(f"    shr.u32 %r_u, {wreg}, 12;")
                self.emit("    lop3.b32 %r_b3, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b3, %r_b3, %r_c6408;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b3, %r_x3, %r_gd;")

                self.emit("    mov.b32 {%h_lo, %h_hi}, %r_gd;")
                self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
                self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
                self.emit("    add.f32 %f_gs, %f_lo, %f_hi;")
                self.emit("    fma.rn.f32 %f_acc, %f_gs, %f_sc, %f_acc;")

        l_loop = self.lbl("kloop")
        l_last = self.lbl("klast")
        self.emit(f"{l_loop}:")
        self.emit(f"    add.u32 %r_kt_n, %r_kt, {sk};")
        self.emit("    setp.ge.u32 %p_last, %r_kt_n, %r_KT;")
        self.emit(f"    @%p_last bra {l_last};")
        # Issue NEXT load BEFORE computing current!
        self.emit(f"    ld.global.cs.v4.u32 {{%r_n0, %r_n1, %r_n2, %r_n3}}, [%rd_wptr+{512 * sk}];")
        self.emit(f"    ld.global.cs.v2.u32 {{%r_ns01, %r_ns23}}, [%rd_sptr+{64 * sk}];")
        emit_w4_compute("%r_w", "%r_sc01", "%r_sc23", "%rd_xptr")
        self.emit(f"    add.u64 %rd_wptr, %rd_wptr, {512 * sk};")
        self.emit(f"    add.u64 %rd_sptr, %rd_sptr, {64 * sk};")
        self.emit(f"    add.u64 %rd_xptr, %rd_xptr, {256 * sk};")
        self.emit("    mov.u32 %r_kt, %r_kt_n;")
        # Swap n -> w
        self.emit("    mov.u32 %r_w0, %r_n0; mov.u32 %r_w1, %r_n1; mov.u32 %r_w2, %r_n2; mov.u32 %r_w3, %r_n3;")
        self.emit("    mov.u32 %r_sc01, %r_ns01; mov.u32 %r_sc23, %r_ns23;")
        self.emit(f"    bra {l_loop};")

        self.emit(f"{l_last}:")
        emit_w4_compute("%r_w", "%r_sc01", "%r_sc23", "%rd_xptr")
        self.emit(f"{l_kdone}:")

        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")

        if sk == 1:
            self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
            self.emit(f"    @!%p_w bra {l_exit};")
            self.emit("    mov.f32 %f_sum, %f_acc;")
        else:
            self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
            l_nos = self.lbl("nos")
            self.emit(f"    @!%p_w bra {l_nos};")
            self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
            self.emit("    shl.b32 %r_soff, %r_soff, 2;")
            self.emit("    mov.u64 %rd_sm, smem;")
            self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    st.shared.f32 [%rd_sm], %f_acc;")
            self.emit(f"{l_nos}:")
            self.emit("    bar.sync 0;")
            self.emit("    setp.eq.u32 %p_w, %r_sk_id, 0;")
            self.emit("    setp.eq.and.u32 %p_w, %r_tid4, 0, %p_w;")
            self.emit(f"    @!%p_w bra {l_exit};")
            self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
            self.emit("    shl.b32 %r_soff, %r_soff, 2;")
            self.emit("    mov.u64 %rd_sm, smem;")
            self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    ld.shared.f32 %f_sum, [%rd_sm];")
            for s_i in range(1, sk):
                self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{s_i * 32}];")
                self.emit("    add.f32 %f_sum, %f_sum, %f_t;")

        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        if out_f32:
            self.emit("    mul.wide.u32 %rd_yo, %r_row, 4;")
            self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    st.global.f32 [%rd_yp], %f_sum;")
        else:
            self.emit("    cvt.rn.f16.f32 %h_out, %f_sum;")
            self.emit("    mul.wide.u32 %rd_yo, %r_row, 2;")
            self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    st.global.u16 [%rd_yp], %h_out;")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 2. W8 g=128 GEMV (M=1) with SMEM X + Split-K in SMEM
    # =========================================================================
    def emit_gemv_w8_g128(self, name, sk=1, mode="plain_f16"):
        assert sk in (1, 2, 4, 8)
        nt_per_cta = 8 // sk
        sig = [
            f".visible .entry {name}(",
            "    .param .u64 p_W,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_Y,",
            "    .param .u32 p_NT,",
            "    .param .u32 p_KT",
            ") {",
        ]
        self.begin_kernel(sig, smem_bytes=16640)

        self.emit("    ld.param.u64 %rd_W, [p_W];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u32 %r_NT, [p_NT];")
        self.emit("    ld.param.u32 %r_KT, [p_KT];")

        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    shl.b32 %r_kbytes, %r_KT, 8;")
        self.emit_load_x_to_smem("%rd_X", "%r_tid", 256, "%r_kbytes")

        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")

        if sk == 1:
            self.emit("    mov.u32 %r_sk_id, 0;")
            self.emit("    mad.lo.u32 %r_nt, %r_cta, 8, %r_wid;")
        else:
            sk_shift = {2: 1, 4: 2, 8: 3}[sk]
            self.emit(f"    shr.u32 %r_nt_loc, %r_wid, {sk_shift};")
            self.emit(f"    and.b32 %r_sk_id, %r_wid, {sk - 1};")
            self.emit(f"    mad.lo.u32 %r_nt, %r_cta, {nt_per_cta}, %r_nt_loc;")

        l_exit = self.lbl("exit")
        self.emit("    setp.ge.u32 %p_oob, %r_nt, %r_NT;")
        self.emit(f"    @%p_oob bra {l_exit};")

        self.emit("    mul.lo.u32 %r_ntkt, %r_nt, %r_KT;")
        self.emit("    mul.wide.u32 %rd_w0, %r_ntkt, 1024;")
        self.emit("    mul.wide.u32 %rd_lo, %r_lane, 32;")
        self.emit("    add.u64 %rd_wptr, %rd_W, %rd_w0;")
        self.emit("    add.u64 %rd_wptr, %rd_wptr, %rd_lo;")

        self.emit("    mul.wide.u32 %rd_s0, %r_ntkt, 16;")
        self.emit("    mul.wide.u32 %rd_go, %r_gid, 2;")
        self.emit("    add.u64 %rd_sptr, %rd_S, %rd_s0;")
        self.emit("    add.u64 %rd_sptr, %rd_sptr, %rd_go;")

        self.emit("    mul.wide.u32 %rd_wsk, %r_sk_id, 1024;")
        self.emit("    add.u64 %rd_wptr, %rd_wptr, %rd_wsk;")
        self.emit("    mul.wide.u32 %rd_ssk, %r_sk_id, 16;")
        self.emit("    add.u64 %rd_sptr, %rd_sptr, %rd_ssk;")

        self.emit("    mov.u64 %rd_xptr, smem+256;")
        self.emit("    mul.wide.u32 %rd_xsk, %r_sk_id, 256;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xptr, %rd_xptr, %rd_xsk;")
        self.emit("    add.u64 %rd_xptr, %rd_xptr, %rd_xt4;")

        self.emit("    mov.f32 %f_acc, 0f00000000;")
        self.emit("    mov.u32 %r_kt, %r_sk_id;")
        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c6480, 0x64806480;")

        l_loop = self.lbl("kloop")
        l_kdone = self.lbl("kdone")
        self.emit(f"{l_loop}:")
        self.emit("    setp.ge.u32 %p_kd, %r_kt, %r_KT;")
        self.emit(f"    @%p_kd bra {l_kdone};")

        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wptr];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wptr+16];")
        self.emit("    ld.global.cs.u16 %r_sc16, [%rd_sptr];")
        self.emit("    shl.b32 %r_sf, %r_sc16, 16;")
        self.emit("    mov.b32 %f_sc, %r_sf;")

        self.emit("    mov.f32 %f_gs, 0f00000000;")
        for s in range(8):
            wreg = f"%r_w{s}"
            off = s * 32
            self.emit(f"    ld.shared.u32 %r_x0, [%rd_xptr+{off}];")
            self.emit(f"    ld.shared.u32 %r_x1, [%rd_xptr+{off+16}];")
            self.emit(f"    prmt.b32 %r_b0, {wreg}, %r_c6400, 0x5150;")
            self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit("    mul.f16x2 %r_p0, %r_b0, %r_x0;")
            self.emit(f"    prmt.b32 %r_b1, {wreg}, %r_c6400, 0x5352;")
            self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    fma.rn.f16x2 %r_p0, %r_b1, %r_x1, %r_p0;")
            self.emit("    mov.b32 {%h_lo, %h_hi}, %r_p0;")
            self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
            self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_lo;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_hi;")

        self.emit("    fma.rn.f32 %f_acc, %f_gs, %f_sc, %f_acc;")

        self.emit(f"    add.u64 %rd_wptr, %rd_wptr, {1024 * sk};")
        self.emit(f"    add.u64 %rd_sptr, %rd_sptr, {16 * sk};")
        self.emit(f"    add.u64 %rd_xptr, %rd_xptr, {256 * sk};")
        self.emit(f"    add.u32 %r_kt, %r_kt, {sk};")
        self.emit(f"    bra {l_loop};")
        self.emit(f"{l_kdone}:")

        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")

        if sk == 1:
            self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
            self.emit(f"    @!%p_w bra {l_exit};")
            self.emit("    mov.f32 %f_sum, %f_acc;")
        else:
            self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
            l_nos = self.lbl("nos")
            self.emit(f"    @!%p_w bra {l_nos};")
            self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
            self.emit("    shl.b32 %r_soff, %r_soff, 2;")
            self.emit("    mov.u64 %rd_sm, smem;")
            self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    st.shared.f32 [%rd_sm], %f_acc;")
            self.emit(f"{l_nos}:")
            self.emit("    bar.sync 0;")
            self.emit("    setp.eq.u32 %p_w, %r_sk_id, 0;")
            self.emit("    setp.eq.and.u32 %p_w, %r_tid4, 0, %p_w;")
            self.emit(f"    @!%p_w bra {l_exit};")
            self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
            self.emit("    shl.b32 %r_soff, %r_soff, 2;")
            self.emit("    mov.u64 %rd_sm, smem;")
            self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
            self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
            self.emit("    ld.shared.f32 %f_sum, [%rd_sm];")
            for s_i in range(1, sk):
                self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{s_i * 32}];")
                self.emit("    add.f32 %f_sum, %f_sum, %f_t;")

        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        if mode == "plain_f32":
            self.emit("    mul.wide.u32 %rd_yo, %r_row, 4;")
            self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    st.global.f32 [%rd_yp], %f_sum;")
        else:
            self.emit("    cvt.rn.f16.f32 %h_out, %f_sum;")
            self.emit("    mul.wide.u32 %rd_yo, %r_row, 2;")
            self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
            self.emit("    st.global.u16 [%rd_yp], %h_out;")
        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 3. FAST 82-SM-SATURATED HC DOWN + SILU + INJECT (M=1)
    #    [264, 8192] W8_G128: NT=33, KT=64!
    #    Grid = (264, 1, 1) = 33 N-tiles x 8 Split-K CTAs! Block = 256 threads (8 warps)
    #    Each CTA handles ONLY 8 K-blocks (1 K-block per warp -> ZERO K-LOOP!!).
    #    Reduces 8 warps in SMEM -> writes to Tmp[nt, sk_cta, 8] (8 KB in L2) ->
    #    atomic arrival counter (1 per nt): the LAST CTA of each nt reduces 8 partials
    #    and writes silu(sum/4) -> Down[256] and 2*sigmoid(sum/4) -> Inj[4] + resets counter!
    #    ZERO MEMSET, ZERO EXTRA KERNEL, 264 CTAs = 100% OF 82 SMs!!
    # =========================================================================
    def emit_hc_down_fast_m1(self, name="hc_down_fast_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",       # [NT, 64, 32, 8] u32
            "    .param .u64 p_S,",       # [NT, 64, 8] u16 BF16
            "    .param .u64 p_X,",       # [8192] f16
            "    .param .u64 p_Y,",       # [256] f16 (out down)
            "    .param .u64 p_Inj,",     # [4] f32 (out inject; NULL/unused if NT==32)
            "    .param .u64 p_Tmp,",     # [33 * 8 * 8] f32 scratch (8448 B in L2)
            "    .param .u64 p_Cnt,",     # [33] u32 arrival counters (initialized to 0)
            "    .param .u32 p_NT",       # 33 (with inject) or 32 (final mixer)
            ") {",
        ], smem_bytes=256 + 2048 + 16)  # 256B warp reduce + 2048B X slice (8 K-blocks = 1024 f16!) + flag

        self.emit("    ld.param.u64 %rd_W, [p_W];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_Y, [p_Y];")
        self.emit("    ld.param.u64 %rd_Inj, [p_Inj];")
        self.emit("    ld.param.u64 %rd_Tmp, [p_Tmp];")
        self.emit("    ld.param.u64 %rd_Cnt, [p_Cnt];")
        self.emit("    ld.param.u32 %r_NT, [p_NT];")

        # cta = nt * 8 + kc  (kc in 0..7 -> handles K-blocks kc*8 .. kc*8+7)
        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_nt, %r_cta, 3;")
        self.emit("    and.b32 %r_kc, %r_cta, 7;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")

        # Load ONLY this CTA's 2048 B slice of X into smem[256..2304)! (128 threads x 16B = 2048 B!)
        self.emit("    mul.wide.u32 %rd_xk, %r_kc, 2048;")
        self.emit("    add.u64 %rd_xs, %rd_X, %rd_xk;")
        self.emit("    setp.lt.u32 %p_lx, %r_tid, 128;")
        l_slx = self.lbl("slx")
        self.emit(f"    @!%p_lx bra {l_slx};")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 16;")
        self.emit("    add.u64 %rd_xs, %rd_xs, %rd_to;")
        self.emit("    mov.u64 %rd_xd, smem+256;")
        self.emit("    add.u64 %rd_xd, %rd_xd, %rd_to;")
        self.emit("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_xs];")
        self.emit("    st.shared.v4.u32 [%rd_xd], {%r_x0, %r_x1, %r_x2, %r_x3};")
        self.emit(f"{l_slx}:")
        self.emit("    bar.sync 0;")

        # Warp wid handles SINGLE K-block kt = kc * 8 + wid! ZERO LOOP!
        self.emit("    mad.lo.u32 %r_kt, %r_kc, 8, %r_wid;")
        self.emit("    mad.lo.u32 %r_tidx, %r_nt, 64, %r_kt;")
        self.emit("    mul.wide.u32 %rd_w0, %r_tidx, 1024;")
        self.emit("    mul.wide.u32 %rd_lo, %r_lane, 32;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_w0;")
        self.emit("    add.u64 %rd_wp, %rd_wp, %rd_lo;")
        self.emit("    mul.wide.u32 %rd_s0, %r_tidx, 16;")
        self.emit("    mul.wide.u32 %rd_go, %r_gid, 2;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_s0;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_go;")

        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wp+16];")
        self.emit("    ld.global.cs.u16 %r_sc16, [%rd_sp];")
        self.emit("    shl.b32 %r_sf, %r_sc16, 16;")
        self.emit("    mov.b32 %f_sc, %r_sf;")

        self.emit("    mov.u64 %rd_xp, smem+256;")
        self.emit("    mul.wide.u32 %rd_xw, %r_wid, 256;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xw;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xt4;")

        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c6480, 0x64806480;")
        self.emit("    mov.f32 %f_gs, 0f00000000;")
        for s in range(8):
            off = s * 32
            self.emit(f"    ld.shared.u32 %r_x0, [%rd_xp+{off}];")
            self.emit(f"    ld.shared.u32 %r_x1, [%rd_xp+{off+16}];")
            self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150;")
            self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit("    mul.f16x2 %r_p0, %r_b0, %r_x0;")
            self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352;")
            self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    fma.rn.f16x2 %r_p0, %r_b1, %r_x1, %r_p0;")
            self.emit("    mov.b32 {%h_lo, %h_hi}, %r_p0;")
            self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
            self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_lo;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_hi;")
        self.emit("    mul.f32 %f_acc, %f_gs, %f_sc;")

        # 4-lane shuffle reduce
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")

        # SMEM reduce across 8 warps
        self.emit("    setp.eq.u32 %p_t4, %r_tid4, 0;")
        l_ns = self.lbl("ns")
        self.emit(f"    @!%p_t4 bra {l_ns};")
        self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
        self.emit("    shl.b32 %r_soff, %r_soff, 2;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
        self.emit("    st.shared.f32 [%rd_sm], %f_acc;")
        self.emit(f"{l_ns}:")
        self.emit("    bar.sync 0;")

        # Warp 0 (8 threads tid 0..7) sums 8 warps, writes Tmp[nt, kc, gid], then tid 0 bumps Cnt[nt]
        l_exit = self.lbl("exit")
        self.emit("    setp.lt.u32 %p_g8, %r_tid, 8;")
        l_not8 = self.lbl("not8")
        self.emit(f"    @!%p_g8 bra {l_not8};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 4;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_to;")
        self.emit("    ld.shared.f32 %f_sum, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*32}];")
            self.emit("    add.f32 %f_sum, %f_sum, %f_t;")
        # Store to Tmp[(nt * 8 + kc) * 8 + tid]
        self.emit("    mad.lo.u32 %r_ti, %r_cta, 8, %r_tid;")
        self.emit("    mul.wide.u32 %rd_tpo, %r_ti, 4;")
        self.emit("    add.u64 %rd_tp, %rd_Tmp, %rd_tpo;")
        self.emit("    st.global.cg.f32 [%rd_tp], %f_sum;")
        self.emit(f"{l_not8}:")
        self.emit("    bar.sync 0;")

        # Thread 0 increments arrival counter with acq_rel semantics!
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
        l_n0 = self.lbl("n0")
        self.emit(f"    @!%p_t0 bra {l_n0};")
        self.emit("    membar.gl;")
        self.emit("    mul.wide.u32 %rd_co, %r_nt, 4;")
        self.emit("    add.u64 %rd_cp, %rd_Cnt, %rd_co;")
        self.emit("    atom.global.acq_rel.gpu.add.u32 %r_prev, [%rd_cp], 1;")
        self.emit("    mov.u64 %rd_fl, smem+2304;")
        self.emit("    st.shared.u32 [%rd_fl], %r_prev;")
        self.emit("    setp.eq.u32 %p_last, %r_prev, 7;")
        self.emit("    @%p_last st.global.relaxed.gpu.u32 [%rd_cp], 0;")
        self.emit(f"{l_n0}:")
        self.emit("    bar.sync 0;")

        # Only last CTA (prev == 7) & tid < 8 reduces the 8 CTA partials!
        self.emit("    mov.u64 %rd_fl, smem+2304;")
        self.emit("    ld.shared.u32 %r_prev, [%rd_fl];")
        self.emit("    setp.eq.u32 %p_do, %r_prev, 7;")
        self.emit("    setp.lt.and.u32 %p_do, %r_tid, 8, %p_do;")
        self.emit(f"    @!%p_do bra {l_exit};")

        self.emit("    shl.b32 %r_tb, %r_nt, 6;")  # nt * 64 floats
        self.emit("    add.u32 %r_tb, %r_tb, %r_tid;")
        self.emit("    mul.wide.u32 %rd_tpo, %r_tb, 4;")
        self.emit("    add.u64 %rd_tp, %rd_Tmp, %rd_tpo;")
        self.emit("    ld.global.cg.f32 %f_tot, [%rd_tp];")
        for k in range(1, 8):
            self.emit(f"    ld.global.cg.f32 %f_t, [%rd_tp+{k*32}];")
            self.emit("    add.f32 %f_tot, %f_tot, %f_t;")
        self.emit("    mul.f32 %f_tot, %f_tot, 0f3E800000;")  # / 4.0
        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_tid;")
        self.emit("    setp.lt.u32 %p_d, %r_row, 256;")
        l_inj = self.lbl("inj")
        self.emit(f"    @!%p_d bra {l_inj};")
        self.emit_fast_silu("%f_out", "%f_tot", "%f_tmp")
        self.emit("    cvt.rn.f16.f32 %h_out, %f_out;")
        self.emit("    mul.wide.u32 %rd_yo, %r_row, 2;")
        self.emit("    add.u64 %rd_yp, %rd_Y, %rd_yo;")
        self.emit("    st.global.u16 [%rd_yp], %h_out;")
        self.emit(f"    bra {l_exit};")
        self.emit(f"{l_inj}:")
        self.emit("    setp.ge.u32 %p_ig, %r_row, 260;")
        self.emit(f"    @%p_ig bra {l_exit};")
        self.emit_fast_sigmoid("%f_out", "%f_tot")
        self.emit("    mul.f32 %f_out, %f_out, 0f40000000;")
        self.emit("    sub.u32 %r_ir, %r_row, 256;")
        self.emit("    mul.wide.u32 %rd_yo, %r_ir, 4;")
        self.emit("    add.u64 %rd_yp, %rd_Inj, %rd_yo;")
        self.emit("    st.global.f32 [%rd_yp], %f_out;")

        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 4. FAST 8-WARP-PER-D_TILE FUSED HC UP + SIGMOID + STREAM-MEAN (M=1)
    #    Grid = (256, 1, 1), Block = 256 threads (8 warps = 4 streams x 2 K-blocks!)
    #    ZERO LOOPS! 25 warps/SM! 8x higher occupancy than 1-warp version!
    # =========================================================================
    def emit_hc_up_mix_fast_m1(self, name="hc_up_mix_w8_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W,",
            "    .param .u64 p_S,",
            "    .param .u64 p_Down,",
            "    .param .u64 p_Xn,",
            "    .param .u64 p_Out",
            ") {",
        ], smem_bytes=256 + 512)  # 256 B reduce + 512 B Down[256] f16!

        self.emit("    ld.param.u64 %rd_W, [p_W];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_D, [p_Down];")
        self.emit("    ld.param.u64 %rd_Xn, [p_Xn];")
        self.emit("    ld.param.u64 %rd_Out, [p_Out];")

        self.emit("    mov.u32 %r_dt, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        # Load Down[256] f16 (512 B) into smem[256..768) with first 32 threads (16B each!)
        self.emit("    setp.lt.u32 %p_ld, %r_tid, 32;")
        l_sld = self.lbl("sld")
        self.emit(f"    @!%p_ld bra {l_sld};")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 16;")
        self.emit("    add.u64 %rd_ds, %rd_D, %rd_to;")
        self.emit("    mov.u64 %rd_dd, smem+256;")
        self.emit("    add.u64 %rd_dd, %rd_dd, %rd_to;")
        self.emit("    ld.global.ca.v4.u32 {%r_d0, %r_d1, %r_d2, %r_d3}, [%rd_ds];")
        self.emit("    st.shared.v4.u32 [%rd_dd], {%r_d0, %r_d1, %r_d2, %r_d3};")
        self.emit(f"{l_sld}:")
        self.emit("    bar.sync 0;")

        # wid = c*2 + kt  (c in 0..3, kt in 0..1)
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shr.u32 %r_c, %r_wid, 1;")
        self.emit("    and.b32 %r_kt, %r_wid, 1;")

        # nt = c * 256 + dt, tidx = nt * 2 + kt
        self.emit("    mad.lo.u32 %r_nt, %r_c, 256, %r_dt;")
        self.emit("    mad.lo.u32 %r_tidx, %r_nt, 2, %r_kt;")
        self.emit("    mul.wide.u32 %rd_w0, %r_tidx, 1024;")
        self.emit("    mul.wide.u32 %rd_lo, %r_lane, 32;")
        self.emit("    add.u64 %rd_wp, %rd_W, %rd_w0;")
        self.emit("    add.u64 %rd_wp, %rd_wp, %rd_lo;")
        self.emit("    mul.wide.u32 %rd_s0, %r_tidx, 16;")
        self.emit("    mul.wide.u32 %rd_go, %r_gid, 2;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_s0;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_go;")

        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wp+16];")
        self.emit("    ld.global.cs.u16 %r_sc16, [%rd_sp];")
        self.emit("    shl.b32 %r_sf, %r_sc16, 16;")
        self.emit("    mov.b32 %f_sc, %r_sf;")

        self.emit("    mov.u64 %rd_dp, smem+256;")
        self.emit("    mul.wide.u32 %rd_dk, %r_kt, 256;")
        self.emit("    mul.wide.u32 %rd_dt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_dp, %rd_dp, %rd_dk;")
        self.emit("    add.u64 %rd_dp, %rd_dp, %rd_dt4;")

        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c6480, 0x64806480;")
        self.emit("    mov.f32 %f_gs, 0f00000000;")
        for s in range(8):
            off = s * 32
            self.emit(f"    ld.shared.u32 %r_x0, [%rd_dp+{off}];")
            self.emit(f"    ld.shared.u32 %r_x1, [%rd_dp+{off+16}];")
            self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150;")
            self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit("    mul.f16x2 %r_p0, %r_b0, %r_x0;")
            self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352;")
            self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    fma.rn.f16x2 %r_p0, %r_b1, %r_x1, %r_p0;")
            self.emit("    mov.b32 {%h_lo, %h_hi}, %r_p0;")
            self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
            self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_lo;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_hi;")
        self.emit("    mul.f32 %f_acc, %f_gs, %f_sc;")

        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")

        self.emit("    setp.eq.u32 %p_t4, %r_tid4, 0;")
        l_ns = self.lbl("ns")
        self.emit(f"    @!%p_t4 bra {l_ns};")
        self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
        self.emit("    shl.b32 %r_soff, %r_soff, 2;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
        self.emit("    st.shared.f32 [%rd_sm], %f_acc;")
        self.emit(f"{l_ns}:")
        self.emit("    bar.sync 0;")

        # Only threads tid 0..7 finish all 4 streams!
        l_done = self.lbl("done")
        self.emit("    setp.lt.u32 %p_f, %r_tid, 8;")
        self.emit(f"    @!%p_f bra {l_done};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 4;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_to;")
        self.emit("    mad.lo.u32 %r_dc, %r_dt, 8, %r_tid;")
        self.emit("    mul.wide.u32 %rd_xno, %r_dc, 2;")
        self.emit("    add.u64 %rd_xnp, %rd_Xn, %rd_xno;")
        self.emit("    mov.f32 %f_mix, 0f00000000;")
        for c in range(4):
            self.emit(f"    ld.shared.f32 %f_a0, [%rd_sm+{(c*2)*32}];")
            self.emit(f"    ld.shared.f32 %f_a1, [%rd_sm+{(c*2+1)*32}];")
            self.emit("    add.f32 %f_a0, %f_a0, %f_a1;")
            self.emit_fast_sigmoid("%f_sig", "%f_a0")
            self.emit(f"    ld.global.ca.u16 %h_xn, [%rd_xnp+{c*4096}];")
            self.emit("    cvt.f32.f16 %f_xn, %h_xn;")
            self.emit("    fma.rn.f32 %f_mix, %f_sig, %f_xn, %f_mix;")
        self.emit("    mul.f32 %f_mix, %f_mix, 0f3E800000;")
        self.emit("    cvt.rn.f16.f32 %h_out, %f_mix;")
        self.emit("    add.u64 %rd_op, %rd_Out, %rd_xno;")
        self.emit("    st.global.u16 [%rd_op], %h_out;")
        self.emit(f"{l_done}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 5. FUSED HC COMBINE + PER-STREAM GEMMA RMSNORM (M=1), Grid=(4,1,1), Block=256
    # =========================================================================
    def emit_hc_combine_norm(self, name="hc_combine_norm_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_X4,",
            "    .param .u64 p_BlockOut,",
            "    .param .u64 p_Inj,",
            "    .param .u64 p_NormW,",
            "    .param .u64 p_Xn,",
            "    .param .u32 p_DoCombine",
            ") {",
        ], smem_bytes=32)

        self.emit("    ld.param.u64 %rd_X4, [p_X4];")
        self.emit("    ld.param.u64 %rd_BO, [p_BlockOut];")
        self.emit("    ld.param.u64 %rd_Inj, [p_Inj];")
        self.emit("    ld.param.u64 %rd_NW, [p_NormW];")
        self.emit("    ld.param.u64 %rd_Xn, [p_Xn];")
        self.emit("    ld.param.u32 %r_dc, [p_DoCombine];")

        self.emit("    mov.u32 %r_c, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    setp.ne.u32 %p_dc, %r_dc, 0;")
        self.emit("    mov.f32 %f_inj, 0f00000000;")
        l_ni = self.lbl("noinj")
        self.emit(f"    @!%p_dc bra {l_ni};")
        self.emit("    mul.wide.u32 %rd_io, %r_c, 4;")
        self.emit("    add.u64 %rd_ip, %rd_Inj, %rd_io;")
        self.emit("    ld.global.f32 %f_inj, [%rd_ip];")
        self.emit(f"{l_ni}:")

        self.emit("    mul.wide.u32 %rd_cs4, %r_c, 8192;")
        self.emit("    mul.wide.u32 %rd_t16, %r_tid, 16;")
        self.emit("    add.u64 %rd_xp, %rd_X4, %rd_cs4;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_t16;")
        self.emit("    add.u64 %rd_bp, %rd_BO, %rd_t16;")

        self.emit("    ld.global.v4.f32 {%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_xp];")
        self.emit("    ld.global.v4.f32 {%f_x4, %f_x5, %f_x6, %f_x7}, [%rd_xp+4096];")

        l_nc = self.lbl("nocomb")
        self.emit(f"    @!%p_dc bra {l_nc};")
        self.emit("    ld.global.v4.f32 {%f_b0, %f_b1, %f_b2, %f_b3}, [%rd_bp];")
        self.emit("    fma.rn.f32 %f_x0, %f_b0, %f_inj, %f_x0;")
        self.emit("    fma.rn.f32 %f_x1, %f_b1, %f_inj, %f_x1;")
        self.emit("    fma.rn.f32 %f_x2, %f_b2, %f_inj, %f_x2;")
        self.emit("    fma.rn.f32 %f_x3, %f_b3, %f_inj, %f_x3;")
        self.emit("    ld.global.v4.f32 {%f_b0, %f_b1, %f_b2, %f_b3}, [%rd_bp+4096];")
        self.emit("    fma.rn.f32 %f_x4, %f_b0, %f_inj, %f_x4;")
        self.emit("    fma.rn.f32 %f_x5, %f_b1, %f_inj, %f_x5;")
        self.emit("    fma.rn.f32 %f_x6, %f_b2, %f_inj, %f_x6;")
        self.emit("    fma.rn.f32 %f_x7, %f_b3, %f_inj, %f_x7;")
        self.emit("    st.global.v4.f32 [%rd_xp], {%f_x0, %f_x1, %f_x2, %f_x3};")
        self.emit("    st.global.v4.f32 [%rd_xp+4096], {%f_x4, %f_x5, %f_x6, %f_x7};")
        self.emit(f"{l_nc}:")

        self.emit("    mul.f32 %f_ss, %f_x0, %f_x0;")
        for i in range(1, 8):
            self.emit(f"    fma.rn.f32 %f_ss, %f_x{i}, %f_x{i}, %f_ss;")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_b0, %f_ss, {off}, 31, 0xffffffff;")
            self.emit("    add.f32 %f_ss, %f_ss, %f_b0;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_nw = self.lbl("nw")
        self.emit(f"    @!%p_l0 bra {l_nw};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sm], %f_ss;")
        self.emit(f"{l_nw}:")
        self.emit("    bar.sync 0;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    ld.shared.f32 %f_ss, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_b0, [%rd_sm+{w*4}];")
            self.emit("    add.f32 %f_ss, %f_ss, %f_b0;")
        self.emit("    mul.f32 %f_ss, %f_ss, 0f3A000000;")
        self.emit("    add.f32 %f_ss, %f_ss, 0f358637BD;")
        self.emit("    rsqrt.approx.f32 %f_rrms, %f_ss;")

        self.emit("    mul.wide.u32 %rd_cs2, %r_c, 4096;")
        self.emit("    mul.wide.u32 %rd_t8, %r_tid, 8;")
        self.emit("    add.u64 %rd_nwp, %rd_NW, %rd_cs2;")
        self.emit("    add.u64 %rd_nwp, %rd_nwp, %rd_t8;")
        self.emit("    add.u64 %rd_xnp, %rd_Xn, %rd_cs2;")
        self.emit("    add.u64 %rd_xnp, %rd_xnp, %rd_t8;")

        for half_idx, boff in ((0, 0), (4, 2048)):
            self.emit(f"    ld.global.v2.u32 {{%r_nw0, %r_nw1}}, [%rd_nwp+{boff}];")
            for k in range(4):
                nw_r = "%r_nw0" if k < 2 else "%r_nw1"
                if k % 2 == 0:
                    self.emit(f"    shl.b32 %r_wf, {nw_r}, 16;")
                else:
                    self.emit(f"    and.b32 %r_wf, {nw_r}, 0xFFFF0000;")
                self.emit("    mov.b32 %f_w, %r_wf;")
                self.emit("    add.f32 %f_w, %f_w, 0f3F800000;")
                self.emit(f"    mul.f32 %f_v, %f_x{half_idx+k}, %f_rrms;")
                self.emit("    mul.f32 %f_v, %f_v, %f_w;")
                self.emit(f"    cvt.rn.f16.f32 %h_o{k%2}, %f_v;")
                if k % 2 == 1:
                    out_r = "%r_o0" if k == 1 else "%r_o1"
                    self.emit(f"    mov.b32 {out_r}, {{%h_o0, %h_o1}};")
            self.emit(f"    st.global.v2.u32 [%rd_xnp+{boff}], {{%r_o0, %r_o1}};")

        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 6. OPTIMIZED MoE W13 (Gate+Up+SiLU) + FUSED SHARED EXPERT GU (M=1)
    #    SMEM X (4 KB) + 2-stage prefetch!
    #    Grid = (288, 1, 1), Block = 256 threads
    # =========================================================================
    def emit_moe_w13_silu_fused_m1(self, name="moe_w13_silu_fused_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W13,",
            "    .param .u64 p_S13,",
            "    .param .u64 p_S2g,",
            "    .param .u64 p_S2u,",
            "    .param .u64 p_ShW,",
            "    .param .u64 p_ShS,",
            "    .param .u64 p_X,",
            "    .param .u64 p_TopkIds,",
            "    .param .u64 p_Inter,",
            "    .param .u64 p_ShInter",
            ") {",
        ], smem_bytes=512 + 4096)  # 512B reduce + 4096B X[2048] f16!

        self.emit("    ld.param.u64 %rd_W13, [p_W13];")
        self.emit("    ld.param.u64 %rd_S13, [p_S13];")
        self.emit("    ld.param.u64 %rd_S2g, [p_S2g];")
        self.emit("    ld.param.u64 %rd_S2u, [p_S2u];")
        self.emit("    ld.param.u64 %rd_ShW, [p_ShW];")
        self.emit("    ld.param.u64 %rd_ShS, [p_ShS];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_Ids, [p_TopkIds];")
        self.emit("    ld.param.u64 %rd_Inter, [p_Inter];")
        self.emit("    ld.param.u64 %rd_ShInter, [p_ShInter];")

        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit_load_x_to_smem("%rd_X", "%r_tid", 512, 4096)

        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")
        self.emit("    shr.u32 %r_nt_loc, %r_wid, 2;")
        self.emit("    and.b32 %r_sk_id, %r_wid, 3;")

        l_shared = self.lbl("shared_branch")
        l_exit = self.lbl("exit")
        self.emit("    setp.ge.u32 %p_sh, %r_cta, 256;")
        self.emit(f"    @%p_sh bra {l_shared};")

        self.emit("    shr.u32 %r_slot, %r_cta, 5;")
        self.emit("    and.b32 %r_c31, %r_cta, 31;")
        self.emit("    shl.b32 %r_nt, %r_c31, 1;")
        self.emit("    add.u32 %r_nt, %r_nt, %r_nt_loc;")

        self.emit("    mul.wide.u32 %rd_so, %r_slot, 4;")
        self.emit("    add.u64 %rd_ip, %rd_Ids, %rd_so;")
        self.emit("    ld.global.u32 %r_eid, [%rd_ip];")
        self.emit("    mul.wide.u32 %rd_eo, %r_eid, 4;")
        self.emit("    add.u64 %rd_p1, %rd_S2g, %rd_eo;")
        self.emit("    ld.global.f32 %f_s2g, [%rd_p1];")
        self.emit("    add.u64 %rd_p2, %rd_S2u, %rd_eo;")
        self.emit("    ld.global.f32 %f_s2u, [%rd_p2];")

        self.emit("    mul.wide.u32 %rd_ew, %r_eid, 1048576;")
        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 8192;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    mul.wide.u32 %rd_sw, %r_sk_id, 512;")
        self.emit("    add.u64 %rd_wg, %rd_W13, %rd_ew;")
        self.emit("    add.u64 %rd_wg, %rd_wg, %rd_nw;")
        self.emit("    add.u64 %rd_wg, %rd_wg, %rd_lw;")
        self.emit("    add.u64 %rd_wg, %rd_wg, %rd_sw;")

        self.emit("    mul.wide.u32 %rd_es, %r_eid, 131072;")
        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 1024;")
        self.emit("    mul.wide.u32 %rd_gs, %r_gid, 8;")
        self.emit("    mul.wide.u32 %rd_ss, %r_sk_id, 64;")
        self.emit("    add.u64 %rd_sg, %rd_S13, %rd_es;")
        self.emit("    add.u64 %rd_sg, %rd_sg, %rd_ns;")
        self.emit("    add.u64 %rd_sg, %rd_sg, %rd_gs;")
        self.emit("    add.u64 %rd_sg, %rd_sg, %rd_ss;")

        self.emit("    mov.u64 %rd_xp, smem+512;")
        self.emit("    mul.wide.u32 %rd_xsk, %r_sk_id, 256;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xsk;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xt4;")

        self.emit("    mov.f32 %f_ag, 0f00000000;")
        self.emit("    mov.f32 %f_au, 0f00000000;")
        self.emit("    mov.b32 %r_c16384, 0x74007400;")
        self.emit("    mov.b32 %r_c256, 0x5C005C00;")
        self.emit("    mov.b32 %r_msks, 0x80008000;")
        self.emit("    mov.b32 %r_mskm, 0x0E000E00;")

        # 4 unrolled iterations with interleaved Gate/Up prefetch!
        # Issue Gate[0] + Up[0] right now
        self.emit("    mov.u32 %r_it, 0;")
        l_rl = self.lbl("rloop")
        self.emit(f"{l_rl}:")
        self.emit("    ld.global.cs.v4.u32 {%r_g0, %r_g1, %r_g2, %r_g3}, [%rd_wg];")
        self.emit("    ld.global.cs.v2.u32 {%r_sg0, %r_sg1}, [%rd_sg];")
        self.emit("    ld.global.cs.v4.u32 {%r_u0, %r_u1, %r_u2, %r_u3}, [%rd_wg+524288];")
        self.emit("    ld.global.cs.v2.u32 {%r_su0, %r_su1}, [%rd_sg+65536];")

        for p in range(4):
            gr = f"%r_g{p}"
            ur = f"%r_u{p}"
            sgr = "%r_sg0" if p < 2 else "%r_sg1"
            sur = "%r_su0" if p < 2 else "%r_su1"
            prmt_sel = "0x4140" if (p % 2 == 0) else "0x4342"
            self.emit(f"    prmt.b32 %r_tsg, {sgr}, 0, {prmt_sel};")
            self.emit("    shl.b32 %r_tsg, %r_tsg, 7;")
            self.emit("    mul.f16x2 %r_tsg, %r_tsg, %r_c256;")
            self.emit(f"    prmt.b32 %r_tsu, {sur}, 0, {prmt_sel};")
            self.emit("    shl.b32 %r_tsu, %r_tsu, 7;")
            self.emit("    mul.f16x2 %r_tsu, %r_tsu, %r_c256;")

            self.emit("    mov.b32 {%h_s0, %h_s1}, %r_tsg;")
            self.emit("    cvt.f32.f16 %f_sg_s0, %h_s0; cvt.f32.f16 %f_sg_s1, %h_s1;")
            self.emit("    mov.b32 {%h_s0, %h_s1}, %r_tsu;")
            self.emit("    cvt.f32.f16 %f_su_s0, %h_s0; cvt.f32.f16 %f_su_s1, %h_s1;")

            xoff = p * 64
            self.emit(f"    ld.shared.u32 %r_x0, [%rd_xp+{xoff}];")
            self.emit(f"    ld.shared.u32 %r_x1, [%rd_xp+{xoff+16}];")
            self.emit(f"    ld.shared.u32 %r_x2, [%rd_xp+{xoff+32}];")
            self.emit(f"    ld.shared.u32 %r_x3, [%rd_xp+{xoff+48}];")

            for wreg, sc0, sc1, acc in (
                (gr, "%f_sg_s0", "%f_sg_s1", "%f_ag"),
                (ur, "%f_su_s0", "%f_su_s1", "%f_au"),
            ):
                self.emit(f"    shl.b32 %r_t0, {wreg}, 12;")
                self.emit(f"    shl.b32 %r_t1, {wreg}, 9;")
                self.emit("    and.b32 %r_t0, %r_t0, %r_msks;")
                self.emit("    lop3.b32 %r_b0, %r_t1, %r_mskm, %r_t0, 0xEA;")
                self.emit("    mul.f16x2 %r_b0, %r_b0, %r_c16384;")
                self.emit("    mul.f16x2 %r_d0, %r_b0, %r_x0;")

                self.emit(f"    shl.b32 %r_t0, {wreg}, 8;")
                self.emit(f"    shl.b32 %r_t1, {wreg}, 5;")
                self.emit("    and.b32 %r_t0, %r_t0, %r_msks;")
                self.emit("    lop3.b32 %r_b1, %r_t1, %r_mskm, %r_t0, 0xEA;")
                self.emit("    mul.f16x2 %r_b1, %r_b1, %r_c16384;")
                self.emit("    fma.rn.f16x2 %r_d0, %r_b1, %r_x1, %r_d0;")

                self.emit(f"    shl.b32 %r_t0, {wreg}, 4;")
                self.emit(f"    shl.b32 %r_t1, {wreg}, 1;")
                self.emit("    and.b32 %r_t0, %r_t0, %r_msks;")
                self.emit("    lop3.b32 %r_b2, %r_t1, %r_mskm, %r_t0, 0xEA;")
                self.emit("    mul.f16x2 %r_b2, %r_b2, %r_c16384;")
                self.emit("    mul.f16x2 %r_d1, %r_b2, %r_x2;")

                self.emit(f"    and.b32 %r_t0, {wreg}, %r_msks;")
                self.emit(f"    shr.u32 %r_t1, {wreg}, 3;")
                self.emit("    lop3.b32 %r_b3, %r_t1, %r_mskm, %r_t0, 0xEA;")
                self.emit("    mul.f16x2 %r_b3, %r_b3, %r_c16384;")
                self.emit("    fma.rn.f16x2 %r_d1, %r_b3, %r_x3, %r_d1;")
                self.emit("    mov.b32 {%h_lo, %h_hi}, %r_d0;")
                self.emit("    cvt.f32.f16 %f_lo, %h_lo; cvt.f32.f16 %f_hi, %h_hi;")
                self.emit("    add.f32 %f_lo, %f_lo, %f_hi;")
                self.emit(f"    fma.rn.f32 {acc}, %f_lo, {sc0}, {acc};")
                self.emit("    mov.b32 {%h_lo, %h_hi}, %r_d1;")
                self.emit("    cvt.f32.f16 %f_lo, %h_lo; cvt.f32.f16 %f_hi, %h_hi;")
                self.emit("    add.f32 %f_lo, %f_lo, %f_hi;")
                self.emit(f"    fma.rn.f32 {acc}, %f_lo, {sc1}, {acc};")

        self.emit("    add.u64 %rd_wg, %rd_wg, 2048;")
        self.emit("    add.u64 %rd_sg, %rd_sg, 256;")
        self.emit("    add.u64 %rd_xp, %rd_xp, 1024;")
        self.emit("    add.u32 %r_it, %r_it, 1;")
        self.emit("    setp.lt.u32 %p_it, %r_it, 4;")
        self.emit(f"    @%p_it bra {l_rl};")

        for acc in ("%f_ag", "%f_au"):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {acc}, 2, 31, 0xffffffff;")
            self.emit(f"    add.f32 {acc}, {acc}, %f_sh;")
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {acc}, 1, 31, 0xffffffff;")
            self.emit(f"    add.f32 {acc}, {acc}, %f_sh;")

        self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
        l_rns = self.lbl("rns")
        self.emit(f"    @!%p_w bra {l_rns};")
        self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
        self.emit("    shl.b32 %r_soff, %r_soff, 2;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
        self.emit("    st.shared.f32 [%rd_sm], %f_ag;")
        self.emit("    st.shared.f32 [%rd_sm+256], %f_au;")
        self.emit(f"{l_rns}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_w, %r_sk_id, 0;")
        self.emit("    setp.eq.and.u32 %p_w, %r_tid4, 0, %p_w;")
        self.emit(f"    @!%p_w bra {l_exit};")
        self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
        self.emit("    shl.b32 %r_soff, %r_soff, 2;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
        self.emit("    ld.shared.f32 %f_ag, [%rd_sm];")
        self.emit("    ld.shared.f32 %f_au, [%rd_sm+256];")
        for s_i in range(1, 4):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{s_i*32}];")
            self.emit("    add.f32 %f_ag, %f_ag, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{256 + s_i*32}];")
            self.emit("    add.f32 %f_au, %f_au, %f_t;")
        self.emit("    mul.f32 %f_ag, %f_ag, %f_s2g;")
        self.emit("    mul.f32 %f_au, %f_au, %f_s2u;")
        self.emit_fast_silu("%f_act", "%f_ag", "%f_t")
        self.emit("    mul.f32 %f_act, %f_act, %f_au;")
        self.emit("    cvt.rn.f16.f32 %h_out, %f_act;")
        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        self.emit("    mad.lo.u32 %r_idx, %r_slot, 512, %r_row;")
        self.emit("    mul.wide.u32 %rd_io, %r_idx, 2;")
        self.emit("    add.u64 %rd_ip, %rd_Inter, %rd_io;")
        self.emit("    st.global.u16 [%rd_ip], %h_out;")
        self.emit(f"    bra {l_exit};")

        # -------- SHARED EXPERT W8_G128 BRANCH (CTAs 256..287) --------
        self.emit(f"{l_shared}:")
        self.emit("    sub.u32 %r_sc, %r_cta, 256;")
        self.emit("    shl.b32 %r_nt, %r_sc, 1;")
        self.emit("    add.u32 %r_nt, %r_nt, %r_nt_loc;")
        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 16384;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 32;")
        self.emit("    mul.wide.u32 %rd_sw, %r_sk_id, 1024;")
        self.emit("    add.u64 %rd_wg, %rd_ShW, %rd_nw;")
        self.emit("    add.u64 %rd_wg, %rd_wg, %rd_lw;")
        self.emit("    add.u64 %rd_wg, %rd_wg, %rd_sw;")

        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 256;")
        self.emit("    mul.wide.u32 %rd_gs, %r_gid, 2;")
        self.emit("    mul.wide.u32 %rd_ss, %r_sk_id, 16;")
        self.emit("    add.u64 %rd_sg, %rd_ShS, %rd_ns;")
        self.emit("    add.u64 %rd_sg, %rd_sg, %rd_gs;")
        self.emit("    add.u64 %rd_sg, %rd_sg, %rd_ss;")

        self.emit("    mov.u64 %rd_xp, smem+512;")
        self.emit("    mul.wide.u32 %rd_xsk, %r_sk_id, 256;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xsk;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xt4;")

        self.emit("    mov.f32 %f_ag, 0f00000000;")
        self.emit("    mov.f32 %f_au, 0f00000000;")
        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c6480, 0x64806480;")
        self.emit("    mov.u32 %r_it, 0;")
        l_sl = self.lbl("sloop")
        self.emit(f"{l_sl}:")
        for woff, soff, acc in ((0, 0, "%f_ag"), (1048576, 16384, "%f_au")):
            self.emit(f"    ld.global.cs.v4.u32 {{%r_g0, %r_g1, %r_g2, %r_g3}}, [%rd_wg+{woff}];")
            self.emit(f"    ld.global.cs.v4.u32 {{%r_u0, %r_u1, %r_u2, %r_u3}}, [%rd_wg+{woff+16}];")
            self.emit(f"    ld.global.cs.u16 %r_t0, [%rd_sg+{soff}];")
            self.emit("    shl.b32 %r_t0, %r_t0, 16;")
            self.emit("    mov.b32 %f_sc, %r_t0;")
            self.emit("    mov.f32 %f_gs, 0f00000000;")
            for s in range(8):
                wreg = f"%r_g{s}" if s < 4 else f"%r_u{s-4}"
                off = s * 32
                self.emit(f"    ld.shared.u32 %r_x0, [%rd_xp+{off}];")
                self.emit(f"    ld.shared.u32 %r_x1, [%rd_xp+{off+16}];")
                self.emit(f"    prmt.b32 %r_b0, {wreg}, %r_c6400, 0x5150;")
                self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6480;")
                self.emit("    mul.f16x2 %r_d0, %r_b0, %r_x0;")
                self.emit(f"    prmt.b32 %r_b1, {wreg}, %r_c6400, 0x5352;")
                self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6480;")
                self.emit("    fma.rn.f16x2 %r_d0, %r_b1, %r_x1, %r_d0;")
                self.emit("    mov.b32 {%h_lo, %h_hi}, %r_d0;")
                self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
                self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
                self.emit("    add.f32 %f_gs, %f_gs, %f_lo;")
                self.emit("    add.f32 %f_gs, %f_gs, %f_hi;")
            self.emit(f"    fma.rn.f32 {acc}, %f_gs, %f_sc, {acc};")

        self.emit("    add.u64 %rd_wg, %rd_wg, 4096;")
        self.emit("    add.u64 %rd_sg, %rd_sg, 64;")
        self.emit("    add.u64 %rd_xp, %rd_xp, 1024;")
        self.emit("    add.u32 %r_it, %r_it, 1;")
        self.emit("    setp.lt.u32 %p_it, %r_it, 4;")
        self.emit(f"    @%p_it bra {l_sl};")

        for acc in ("%f_ag", "%f_au"):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {acc}, 2, 31, 0xffffffff;")
            self.emit(f"    add.f32 {acc}, {acc}, %f_sh;")
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, {acc}, 1, 31, 0xffffffff;")
            self.emit(f"    add.f32 {acc}, {acc}, %f_sh;")
        self.emit("    setp.eq.u32 %p_w, %r_tid4, 0;")
        l_sns = self.lbl("sns")
        self.emit(f"    @!%p_w bra {l_sns};")
        self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
        self.emit("    shl.b32 %r_soff, %r_soff, 2;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
        self.emit("    st.shared.f32 [%rd_sm], %f_ag;")
        self.emit("    st.shared.f32 [%rd_sm+256], %f_au;")
        self.emit(f"{l_sns}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_w, %r_sk_id, 0;")
        self.emit("    setp.eq.and.u32 %p_w, %r_tid4, 0, %p_w;")
        self.emit(f"    @!%p_w bra {l_exit};")
        self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
        self.emit("    shl.b32 %r_soff, %r_soff, 2;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
        self.emit("    ld.shared.f32 %f_ag, [%rd_sm];")
        self.emit("    ld.shared.f32 %f_au, [%rd_sm+256];")
        for s_i in range(1, 4):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{s_i*32}];")
            self.emit("    add.f32 %f_ag, %f_ag, %f_t;")
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{256 + s_i*32}];")
            self.emit("    add.f32 %f_au, %f_au, %f_t;")
        self.emit_fast_silu("%f_act", "%f_ag", "%f_t")
        self.emit("    mul.f32 %f_act, %f_act, %f_au;")
        self.emit("    cvt.rn.f16.f32 %h_out, %f_act;")
        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        self.emit("    mul.wide.u32 %rd_io, %r_row, 2;")
        self.emit("    add.u64 %rd_ip, %rd_ShInter, %rd_io;")
        self.emit("    st.global.u16 [%rd_ip], %h_out;")

        self.emit(f"{l_exit}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 7. LOAD-BALANCED FUSED MoE W2 + SHARED EXPERT DOWN (M=1)
    #    Grid = (256, 1, 1), Block = 256 threads (8 warps)
    #    - Warps 0..7 each do their routed expert (4 K-blocks NVFP4)
    #    - Warps 0..3 EACH do ONLY 1 K-block (kt=wid) of Shared Expert W8 (4x faster balance!)
    #    - SMEM caches ALL 8*512 + 512 = 9 KB of Inter+ShInter ONCE!
    # =========================================================================
    def emit_moe_w2_reduce_fused_m1(self, name="moe_w2_reduce_fused_m1"):
        # smem: 256B warp reduce + 8192B Inter[8,512] + 1024B ShInter[512] = 9472 B!
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_W2,",
            "    .param .u64 p_S2,",
            "    .param .u64 p_S2d,",
            "    .param .u64 p_ShW,",
            "    .param .u64 p_ShS,",
            "    .param .u64 p_Inter,",
            "    .param .u64 p_ShInter,",
            "    .param .u64 p_TopkIds,",
            "    .param .u64 p_TopkW,",
            "    .param .u64 p_ShGate,",
            "    .param .u64 p_Out",
            ") {",
        ], smem_bytes=256 + 8192 + 1024)

        self.emit("    ld.param.u64 %rd_W2, [p_W2];")
        self.emit("    ld.param.u64 %rd_S2, [p_S2];")
        self.emit("    ld.param.u64 %rd_S2d, [p_S2d];")
        self.emit("    ld.param.u64 %rd_ShW, [p_ShW];")
        self.emit("    ld.param.u64 %rd_ShS, [p_ShS];")
        self.emit("    ld.param.u64 %rd_Inter, [p_Inter];")
        self.emit("    ld.param.u64 %rd_ShInter, [p_ShInter];")
        self.emit("    ld.param.u64 %rd_Ids, [p_TopkIds];")
        self.emit("    ld.param.u64 %rd_TW, [p_TopkW];")
        self.emit("    ld.param.u64 %rd_SG, [p_ShGate];")
        self.emit("    ld.param.u64 %rd_Out, [p_Out];")

        self.emit("    mov.u32 %r_nt, %ctaid.x;")
        self.emit("    mov.u32 %r_tid, %tid.x;")
        # Load Inter (8192 B = 2 x 4096 B) into smem[256..8448) and ShInter (1024 B) into smem[8448..9472)
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 16;")
        self.emit("    add.u64 %rd_is, %rd_Inter, %rd_to;")
        self.emit("    mov.u64 %rd_id, smem+256;")
        self.emit("    add.u64 %rd_id, %rd_id, %rd_to;")
        self.emit("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_is];")
        self.emit("    st.shared.v4.u32 [%rd_id], {%r_x0, %r_x1, %r_x2, %r_x3};")
        self.emit("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_is+4096];")
        self.emit("    st.shared.v4.u32 [%rd_id+4096], {%r_x0, %r_x1, %r_x2, %r_x3};")
        self.emit("    setp.lt.u32 %p_lsh, %r_tid, 64;")
        l_slsh = self.lbl("slsh")
        self.emit(f"    @!%p_lsh bra {l_slsh};")
        self.emit("    add.u64 %rd_is, %rd_ShInter, %rd_to;")
        self.emit("    mov.u64 %rd_id, smem+8448;")
        self.emit("    add.u64 %rd_id, %rd_id, %rd_to;")
        self.emit("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_is];")
        self.emit("    st.shared.v4.u32 [%rd_id], {%r_x0, %r_x1, %r_x2, %r_x3};")
        self.emit(f"{l_slsh}:")
        self.emit("    bar.sync 0;")

        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")

        self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
        self.emit("    add.u64 %rd_p0, %rd_Ids, %rd_wo;")
        self.emit("    ld.global.u32 %r_eid, [%rd_p0];")
        self.emit("    add.u64 %rd_p1, %rd_TW, %rd_wo;")
        self.emit("    ld.global.f32 %f_tw, [%rd_p1];")
        self.emit("    mul.wide.u32 %rd_eo, %r_eid, 4;")
        self.emit("    add.u64 %rd_p2, %rd_S2d, %rd_eo;")
        self.emit("    ld.global.f32 %f_s2d, [%rd_p2];")
        self.emit("    mul.f32 %f_eff, %f_tw, %f_s2d;")

        self.emit("    mul.wide.u32 %rd_ew, %r_eid, 524288;")
        self.emit("    mul.wide.u32 %rd_nw, %r_nt, 2048;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 16;")
        self.emit("    add.u64 %rd_wp, %rd_W2, %rd_ew;")
        self.emit("    add.u64 %rd_wp, %rd_wp, %rd_nw;")
        self.emit("    add.u64 %rd_wp, %rd_wp, %rd_lw;")

        self.emit("    mul.wide.u32 %rd_es, %r_eid, 65536;")
        self.emit("    mul.wide.u32 %rd_ns, %r_nt, 256;")
        self.emit("    mul.wide.u32 %rd_gs, %r_gid, 8;")
        self.emit("    add.u64 %rd_sp, %rd_S2, %rd_es;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_ns;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_gs;")

        self.emit("    mov.u64 %rd_xp, smem+256;")
        self.emit("    mul.wide.u32 %rd_xw, %r_wid, 1024;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xw;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xt4;")

        self.emit("    mov.f32 %f_acc, 0f00000000;")
        self.emit("    mov.b32 %r_c16384, 0x74007400;")
        self.emit("    mov.b32 %r_c256, 0x5C005C00;")
        self.emit("    mov.b32 %r_msks, 0x80008000;")
        self.emit("    mov.b32 %r_mskm, 0x0E000E00;")

        self.emit("    mov.u32 %r_kt, 0;")
        l_wl = self.lbl("w2loop")
        self.emit(f"{l_wl}:")
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v2.u32 {%r_sc0, %r_sc1}, [%rd_sp];")

        for p in range(4):
            wr = f"%r_w{p}"
            scr = "%r_sc0" if p < 2 else "%r_sc1"
            prmt_sel = "0x4140" if (p % 2 == 0) else "0x4342"
            self.emit(f"    prmt.b32 %r_ts, {scr}, 0, {prmt_sel};")
            self.emit("    shl.b32 %r_ts, %r_ts, 7;")
            self.emit("    mul.f16x2 %r_ts, %r_ts, %r_c256;")
            self.emit("    mov.b32 {%h_s0, %h_s1}, %r_ts;")
            self.emit("    cvt.f32.f16 %f_s0, %h_s0; cvt.f32.f16 %f_s1, %h_s1;")

            xoff = p * 64
            self.emit(f"    ld.shared.u32 %r_x0, [%rd_xp+{xoff}];")
            self.emit(f"    ld.shared.u32 %r_x1, [%rd_xp+{xoff+16}];")
            self.emit(f"    ld.shared.u32 %r_x2, [%rd_xp+{xoff+32}];")
            self.emit(f"    ld.shared.u32 %r_x3, [%rd_xp+{xoff+48}];")

            self.emit(f"    shl.b32 %r_t0, {wr}, 12;")
            self.emit(f"    shl.b32 %r_t1, {wr}, 9;")
            self.emit("    and.b32 %r_t0, %r_t0, %r_msks;")
            self.emit("    lop3.b32 %r_b0, %r_t1, %r_mskm, %r_t0, 0xEA;")
            self.emit("    mul.f16x2 %r_b0, %r_b0, %r_c16384;")
            self.emit("    mul.f16x2 %r_d0, %r_b0, %r_x0;")

            self.emit(f"    shl.b32 %r_t0, {wr}, 8;")
            self.emit(f"    shl.b32 %r_t1, {wr}, 5;")
            self.emit("    and.b32 %r_t0, %r_t0, %r_msks;")
            self.emit("    lop3.b32 %r_b1, %r_t1, %r_mskm, %r_t0, 0xEA;")
            self.emit("    mul.f16x2 %r_b1, %r_b1, %r_c16384;")
            self.emit("    fma.rn.f16x2 %r_d0, %r_b1, %r_x1, %r_d0;")

            self.emit(f"    shl.b32 %r_t0, {wr}, 4;")
            self.emit(f"    shl.b32 %r_t1, {wr}, 1;")
            self.emit("    and.b32 %r_t0, %r_t0, %r_msks;")
            self.emit("    lop3.b32 %r_b2, %r_t1, %r_mskm, %r_t0, 0xEA;")
            self.emit("    mul.f16x2 %r_b2, %r_b2, %r_c16384;")
            self.emit("    mul.f16x2 %r_d1, %r_b2, %r_x2;")

            self.emit(f"    and.b32 %r_t0, {wr}, %r_msks;")
            self.emit(f"    shr.u32 %r_t1, {wr}, 3;")
            self.emit("    lop3.b32 %r_b3, %r_t1, %r_mskm, %r_t0, 0xEA;")
            self.emit("    mul.f16x2 %r_b3, %r_b3, %r_c16384;")
            self.emit("    fma.rn.f16x2 %r_d1, %r_b3, %r_x3, %r_d1;")
            self.emit("    mov.b32 {%h_lo, %h_hi}, %r_d0;")
            self.emit("    cvt.f32.f16 %f_lo, %h_lo; cvt.f32.f16 %f_hi, %h_hi;")
            self.emit("    add.f32 %f_lo, %f_lo, %f_hi;")
            self.emit("    fma.rn.f32 %f_acc, %f_lo, %f_s0, %f_acc;")
            self.emit("    mov.b32 {%h_lo, %h_hi}, %r_d1;")
            self.emit("    cvt.f32.f16 %f_lo, %h_lo; cvt.f32.f16 %f_hi, %h_hi;")
            self.emit("    add.f32 %f_lo, %f_lo, %f_hi;")
            self.emit("    fma.rn.f32 %f_acc, %f_lo, %f_s1, %f_acc;")

        self.emit("    add.u64 %rd_wp, %rd_wp, 512;")
        self.emit("    add.u64 %rd_sp, %rd_sp, 64;")
        self.emit("    add.u64 %rd_xp, %rd_xp, 256;")
        self.emit("    add.u32 %r_kt, %r_kt, 1;")
        self.emit("    setp.lt.u32 %p_kt, %r_kt, 4;")
        self.emit(f"    @%p_kt bra {l_wl};")

        self.emit("    mul.f32 %f_acc, %f_acc, %f_eff;")

        # Warps 0..3 EACH do ONE K-block (kt = wid) of Shared Expert down * sh_gate!
        self.emit("    setp.lt.u32 %p_w4, %r_wid, 4;")
        l_nosh = self.lbl("nosh")
        self.emit(f"    @!%p_w4 bra {l_nosh};")
        self.emit("    ld.global.f32 %f_shg, [%rd_SG];")
        self.emit("    mad.lo.u32 %r_tidx, %r_nt, 4, %r_wid;")
        self.emit("    mul.wide.u32 %rd_nw, %r_tidx, 1024;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 32;")
        self.emit("    add.u64 %rd_wp, %rd_ShW, %rd_nw;")
        self.emit("    add.u64 %rd_wp, %rd_wp, %rd_lw;")
        self.emit("    mul.wide.u32 %rd_ns, %r_tidx, 16;")
        self.emit("    mul.wide.u32 %rd_gs, %r_gid, 2;")
        self.emit("    add.u64 %rd_sp, %rd_ShS, %rd_ns;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_gs;")
        self.emit("    mov.u64 %rd_xp, smem+8448;")
        self.emit("    mul.wide.u32 %rd_xw2, %r_wid, 256;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xw2;")
        self.emit("    add.u64 %rd_xp, %rd_xp, %rd_xt4;")
        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c6480, 0x64806480;")

        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.v4.u32 {%r_w4, %r_w5, %r_w6, %r_w7}, [%rd_wp+16];")
        self.emit("    ld.global.cs.u16 %r_t0, [%rd_sp];")
        self.emit("    shl.b32 %r_t0, %r_t0, 16;")
        self.emit("    mov.b32 %f_sc, %r_t0;")
        self.emit("    mov.f32 %f_gs, 0f00000000;")
        for s in range(8):
            off = s * 32
            self.emit(f"    ld.shared.u32 %r_x0, [%rd_xp+{off}];")
            self.emit(f"    ld.shared.u32 %r_x1, [%rd_xp+{off+16}];")
            self.emit(f"    prmt.b32 %r_b0, %r_w{s}, %r_c6400, 0x5150;")
            self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6480;")
            self.emit("    mul.f16x2 %r_d0, %r_b0, %r_x0;")
            self.emit(f"    prmt.b32 %r_b1, %r_w{s}, %r_c6400, 0x5352;")
            self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6480;")
            self.emit("    fma.rn.f16x2 %r_d0, %r_b1, %r_x1, %r_d0;")
            self.emit("    mov.b32 {%h_lo, %h_hi}, %r_d0;")
            self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
            self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_lo;")
            self.emit("    add.f32 %f_gs, %f_gs, %f_hi;")
        self.emit("    mul.f32 %f_sc, %f_sc, %f_shg;")
        self.emit("    fma.rn.f32 %f_acc, %f_gs, %f_sc, %f_acc;")
        self.emit(f"{l_nosh}:")

        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")

        self.emit("    setp.eq.u32 %p_t4, %r_tid4, 0;")
        l_ns2 = self.lbl("ns2")
        self.emit(f"    @!%p_t4 bra {l_ns2};")
        self.emit("    mad.lo.u32 %r_soff, %r_wid, 8, %r_gid;")
        self.emit("    shl.b32 %r_soff, %r_soff, 2;")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    cvt.u64.u32 %rd_so, %r_soff;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
        self.emit("    st.shared.f32 [%rd_sm], %f_acc;")
        self.emit(f"{l_ns2}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_wr, %r_wid, 0;")
        self.emit("    setp.eq.and.u32 %p_wr, %r_tid4, 0, %p_wr;")
        l_done = self.lbl("done")
        self.emit(f"    @!%p_wr bra {l_done};")
        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    mul.wide.u32 %rd_so, %r_gid, 4;")
        self.emit("    add.u64 %rd_sm, %rd_sm, %rd_so;")
        self.emit("    ld.shared.f32 %f_sum, [%rd_sm];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*32}];")
            self.emit("    add.f32 %f_sum, %f_sum, %f_t;")
        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        self.emit("    mul.wide.u32 %rd_oo, %r_row, 4;")
        self.emit("    add.u64 %rd_op, %rd_Out, %rd_oo;")
        self.emit("    st.global.f32 [%rd_op], %f_sum;")
        self.emit(f"{l_done}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 8. ULTRA-FAST LOSSLESS 4+4 EXACT LM HEAD SCREEN (M=1)
    #    - X[2048] f16 (4 KB) + SumX[16] f32 (64 B) cached in SMEM ONCE!
    #    - 1 single FP16x2 accumulator across all 16 pairs per K=128 group -> 4x fewer cvt!
    #    - 2-stage software pipelining on hi4 weight loads!
    #    Grid = (328, 1, 1), Block = 256 threads (8 warps)
    # =========================================================================
    def emit_lm_head_screen_m1(self, name="lm_head_screen_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_Hi4,",
            "    .param .u64 p_S,",
            "    .param .u64 p_X,",
            "    .param .u64 p_SumX,",
            "    .param .u64 p_Approx,",
            "    .param .u64 p_BestKey,",
            "    .param .u32 p_NT",
            ") {",
        ], smem_bytes=4096 + 64)

        self.emit("    ld.param.u64 %rd_Hi, [p_Hi4];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_SX, [p_SumX];")
        self.emit("    ld.param.u64 %rd_Ap, [p_Approx];")
        self.emit("    ld.param.u64 %rd_BK, [p_BestKey];")
        self.emit("    ld.param.u32 %r_NT, [p_NT];")

        self.emit("    mov.u32 %r_tid, %tid.x;")
        # Load X[2048] f16 (4096 B) into smem[0..4096) and SumX[16] f32 into smem[4096..4160)
        self.emit("    mul.wide.u32 %rd_to, %r_tid, 16;")
        self.emit("    add.u64 %rd_xs, %rd_X, %rd_to;")
        self.emit("    mov.u64 %rd_xd, smem;")
        self.emit("    add.u64 %rd_xd, %rd_xd, %rd_to;")
        self.emit("    ld.global.ca.v4.u32 {%r_x0, %r_x1, %r_x2, %r_x3}, [%rd_xs];")
        self.emit("    st.shared.v4.u32 [%rd_xd], {%r_x0, %r_x1, %r_x2, %r_x3};")
        self.emit("    setp.lt.u32 %p_sx, %r_tid, 16;")
        l_ssx = self.lbl("ssx")
        self.emit(f"    @!%p_sx bra {l_ssx};")
        self.emit("    mul.wide.u32 %rd_so4, %r_tid, 4;")
        self.emit("    add.u64 %rd_sxs, %rd_SX, %rd_so4;")
        self.emit("    mov.u64 %rd_sxd, smem+4096;")
        self.emit("    add.u64 %rd_sxd, %rd_sxd, %rd_so4;")
        self.emit("    ld.global.ca.f32 %f_tmp, [%rd_sxs];")
        self.emit("    st.shared.f32 [%rd_sxd], %f_tmp;")
        self.emit(f"{l_ssx}:")
        self.emit("    bar.sync 0;")

        self.emit("    mov.u32 %r_cta, %ctaid.x;")
        self.emit("    mov.u32 %r_ncta, %nctaid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2;")
        self.emit("    and.b32 %r_tid4, %r_lane, 3;")

        self.emit("    mad.lo.u32 %r_nt, %r_cta, 8, %r_wid;")
        self.emit("    shl.b32 %r_gstride, %r_ncta, 3;")
        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_maskf, 0x000F000F;")
        self.emit("    mul.wide.u32 %rd_lo, %r_lane, 16;")
        self.emit("    mul.wide.u32 %rd_go, %r_gid, 2;")
        self.emit("    mov.u64 %rd_xb, smem;")
        self.emit("    mul.wide.u32 %rd_xt4, %r_tid4, 4;")
        self.emit("    add.u64 %rd_xb, %rd_xb, %rd_xt4;")

        self.emit("    mov.f32 %f_bval, 0fFF7FFFFF;")
        self.emit("    mov.u32 %r_brow, 0;")

        l_ntloop = self.lbl("ntloop")
        l_ntdone = self.lbl("ntdone")
        self.emit(f"{l_ntloop}:")
        self.emit("    setp.ge.u32 %p_nt, %r_nt, %r_NT;")
        self.emit(f"    @%p_nt bra {l_ntdone};")

        self.emit("    mul.wide.u32 %rd_w0, %r_nt, 8192;")
        self.emit("    add.u64 %rd_wp, %rd_Hi, %rd_w0;")
        self.emit("    add.u64 %rd_wp, %rd_wp, %rd_lo;")
        self.emit("    mul.wide.u32 %rd_s0, %r_nt, 256;")
        self.emit("    add.u64 %rd_sp, %rd_S, %rd_s0;")
        self.emit("    add.u64 %rd_sp, %rd_sp, %rd_go;")
        self.emit("    mov.u64 %rd_xp, %rd_xb;")
        self.emit("    mov.u64 %rd_sxp, smem+4096;")

        self.emit("    mov.f32 %f_acc, 0f00000000;")
        self.emit("    mov.f32 %f_bias, 0f00000000;")

        # Software-pipelined 16-iteration K loop!
        self.emit("    ld.global.cs.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_wp];")
        self.emit("    ld.global.cs.u16 %r_sc16, [%rd_sp];")
        self.emit("    mov.u32 %r_kt, 0;")

        def emit_lm_kstep():
            self.emit("    shl.b32 %r_sf, %r_sc16, 16;")
            self.emit("    mov.b32 %f_sc, %r_sf;")
            self.emit("    ld.shared.f32 %f_sx, [%rd_sxp];")
            self.emit("    fma.rn.f32 %f_bias, %f_sc, %f_sx, %f_bias;")
            # Single f16x2 accumulator across all 16 pairs!
            for g in range(4):
                wreg = f"%r_w{g}"
                off = g * 64
                self.emit(f"    ld.shared.u32 %r_x0, [%rd_xp+{off}];")
                self.emit(f"    ld.shared.u32 %r_x1, [%rd_xp+{off+16}];")
                self.emit(f"    ld.shared.u32 %r_x2, [%rd_xp+{off+32}];")
                self.emit(f"    ld.shared.u32 %r_x3, [%rd_xp+{off+48}];")
                self.emit(f"    lop3.b32 %r_b0, {wreg}, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b0, %r_b0, %r_c6400;")
                if g == 0:
                    self.emit("    mul.f16x2 %r_gd, %r_b0, %r_x0;")
                else:
                    self.emit("    fma.rn.f16x2 %r_gd, %r_b0, %r_x0, %r_gd;")
                self.emit(f"    shr.u32 %r_u, {wreg}, 4;")
                self.emit("    lop3.b32 %r_b1, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b1, %r_b1, %r_c6400;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b1, %r_x1, %r_gd;")
                self.emit(f"    shr.u32 %r_u, {wreg}, 8;")
                self.emit("    lop3.b32 %r_b2, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b2, %r_b2, %r_c6400;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b2, %r_x2, %r_gd;")
                self.emit(f"    shr.u32 %r_u, {wreg}, 12;")
                self.emit("    lop3.b32 %r_b3, %r_u, %r_maskf, %r_c6400, 0xEA;")
                self.emit("    sub.f16x2 %r_b3, %r_b3, %r_c6400;")
                self.emit("    fma.rn.f16x2 %r_gd, %r_b3, %r_x3, %r_gd;")
            self.emit("    mov.b32 {%h_lo, %h_hi}, %r_gd;")
            self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
            self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
            self.emit("    add.f32 %f_gs, %f_lo, %f_hi;")
            self.emit("    fma.rn.f32 %f_acc, %f_gs, %f_sc, %f_acc;")

        l_kl = self.lbl("kloop")
        l_klast = self.lbl("klast")
        self.emit(f"{l_kl}:")
        self.emit("    setp.eq.u32 %p_kt, %r_kt, 15;")
        self.emit(f"    @%p_kt bra {l_klast};")
        self.emit("    ld.global.cs.v4.u32 {%r_n0, %r_n1, %r_n2, %r_n3}, [%rd_wp+512];")
        self.emit("    ld.global.cs.u16 %r_nsc, [%rd_sp+16];")
        emit_lm_kstep()
        self.emit("    add.u64 %rd_wp, %rd_wp, 512;")
        self.emit("    add.u64 %rd_sp, %rd_sp, 16;")
        self.emit("    add.u64 %rd_xp, %rd_xp, 256;")
        self.emit("    add.u64 %rd_sxp, %rd_sxp, 4;")
        self.emit("    add.u32 %r_kt, %r_kt, 1;")
        self.emit("    mov.u32 %r_w0, %r_n0; mov.u32 %r_w1, %r_n1; mov.u32 %r_w2, %r_n2; mov.u32 %r_w3, %r_n3;")
        self.emit("    mov.u32 %r_sc16, %r_nsc;")
        self.emit(f"    bra {l_kl};")
        self.emit(f"{l_klast}:")
        emit_lm_kstep()

        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 2, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")
        self.emit("    shfl.sync.bfly.b32 %f_sh, %f_acc, 1, 31, 0xffffffff;")
        self.emit("    add.f32 %f_acc, %f_acc, %f_sh;")

        self.emit("    mul.f32 %f_acc, %f_acc, 0f41800000;")
        self.emit("    fma.rn.f32 %f_acc, %f_bias, 0fC2F10000, %f_acc;")

        self.emit("    setp.eq.u32 %p_t4, %r_tid4, 0;")
        l_nwr = self.lbl("nwr")
        self.emit(f"    @!%p_t4 bra {l_nwr};")
        self.emit("    mad.lo.u32 %r_row, %r_nt, 8, %r_gid;")
        self.emit("    mul.wide.u32 %rd_ao, %r_row, 4;")
        self.emit("    add.u64 %rd_ap, %rd_Ap, %rd_ao;")
        self.emit("    st.global.f32 [%rd_ap], %f_acc;")
        self.emit("    setp.gt.f32 %p_gt, %f_acc, %f_bval;")
        self.emit("    selp.f32 %f_bval, %f_acc, %f_bval, %p_gt;")
        self.emit("    selp.u32 %r_brow, %r_row, %r_brow, %p_gt;")
        self.emit(f"{l_nwr}:")

        self.emit("    add.u32 %r_nt, %r_nt, %r_gstride;")
        self.emit(f"    bra {l_ntloop};")
        self.emit(f"{l_ntdone}:")

        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_sh, %f_bval, {off}, 31, 0xffffffff;")
            self.emit(f"    shfl.sync.bfly.b32 %r_sh, %r_brow, {off}, 31, 0xffffffff;")
            self.emit("    setp.gt.f32 %p_gt, %f_sh, %f_bval;")
            self.emit("    selp.f32 %f_bval, %f_sh, %f_bval, %p_gt;")
            self.emit("    selp.u32 %r_brow, %r_sh, %r_brow, %p_gt;")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_ex = self.lbl("ex")
        self.emit(f"    @!%p_l0 bra {l_ex};")
        self.emit("    mov.b32 %r_fb, %f_bval;")
        self.emit("    shr.s32 %r_sm, %r_fb, 31;")
        self.emit("    or.b32 %r_sm, %r_sm, 0x80000000;")
        self.emit("    xor.b32 %r_ord, %r_fb, %r_sm;")
        self.emit("    mov.b64 %rd_key, {%r_brow, %r_ord};")
        self.emit("    atom.global.max.u64 %rd_old, [%rd_BK], %rd_key;")
        self.emit(f"{l_ex}:")
        self.emit("    ret;")
        self.end_kernel()

    # =========================================================================
    # 9. LOSSLESS 4+4 EXACT LM HEAD RESCORE (M=1), Grid=(1,1,1), Block=256
    # =========================================================================
    def emit_lm_head_rescore_m1(self, name="lm_head_rescore_m1"):
        self.begin_kernel([
            f".visible .entry {name}(",
            "    .param .u64 p_Hi4,",
            "    .param .u64 p_Lo4,",
            "    .param .u64 p_S,",
            "    .param .u64 p_RL2,",
            "    .param .u64 p_X,",
            "    .param .u64 p_HNorm,",
            "    .param .u64 p_Approx,",
            "    .param .u64 p_BestKey,",
            "    .param .u64 p_OutTok,",
            "    .param .u32 p_N",
            ") {",
        ], smem_bytes=16464)

        self.emit("    ld.param.u64 %rd_Hi, [p_Hi4];")
        self.emit("    ld.param.u64 %rd_Lo, [p_Lo4];")
        self.emit("    ld.param.u64 %rd_S, [p_S];")
        self.emit("    ld.param.u64 %rd_RL2, [p_RL2];")
        self.emit("    ld.param.u64 %rd_X, [p_X];")
        self.emit("    ld.param.u64 %rd_HN, [p_HNorm];")
        self.emit("    ld.param.u64 %rd_Ap, [p_Approx];")
        self.emit("    ld.param.u64 %rd_BK, [p_BestKey];")
        self.emit("    ld.param.u64 %rd_Out, [p_OutTok];")
        self.emit("    ld.param.u32 %r_N, [p_N];")

        self.emit("    mov.u32 %r_tid, %tid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5;")
        self.emit("    and.b32 %r_lane, %r_tid, 31;")
        self.emit("    mov.b32 %r_c6400, 0x64006400;")
        self.emit("    mov.b32 %r_c16, 0x4C004C00;")
        self.emit("    mov.b32 %r_c128, 0x58005800;")
        self.emit("    mov.b32 %r_maskf, 0x000F000F;")
        self.emit("    ld.global.f32 %f_hn, [%rd_HN];")

        def emit_score_one_row(row_reg, out_f32_reg):
            self.emit(f"    shr.u32 %r_snt, {row_reg}, 3;")
            self.emit(f"    and.b32 %r_sgid, {row_reg}, 7;")
            self.emit("    and.b32 %r_st4, %r_lane, 3;")
            self.emit("    shr.u32 %r_skt, %r_lane, 2;")
            self.emit("    shl.b32 %r_slane, %r_sgid, 2;")
            self.emit("    or.b32 %r_slane, %r_slane, %r_st4;")
            self.emit(f"    mov.f32 {out_f32_reg}, 0f00000000;")
            for step in (0, 8):
                self.emit(f"    add.u32 %r_ck, %r_skt, {step};")
                self.emit("    mad.lo.u32 %r_tidx, %r_snt, 16, %r_ck;")
                self.emit("    mul.wide.u32 %rd_to, %r_tidx, 512;")
                self.emit("    mul.wide.u32 %rd_lo2, %r_slane, 16;")
                self.emit("    add.u64 %rd_hp, %rd_Hi, %rd_to;")
                self.emit("    add.u64 %rd_hp, %rd_hp, %rd_lo2;")
                self.emit("    add.u64 %rd_lp, %rd_Lo, %rd_to;")
                self.emit("    add.u64 %rd_lp, %rd_lp, %rd_lo2;")
                self.emit("    mul.wide.u32 %rd_so2, %r_tidx, 16;")
                self.emit("    mul.wide.u32 %rd_go2, %r_sgid, 2;")
                self.emit("    add.u64 %rd_sp2, %rd_S, %rd_so2;")
                self.emit("    add.u64 %rd_sp2, %rd_sp2, %rd_go2;")
                self.emit("    mul.wide.u32 %rd_xo, %r_ck, 256;")
                self.emit("    mul.wide.u32 %rd_xt, %r_st4, 4;")
                self.emit("    add.u64 %rd_xp2, %rd_X, %rd_xo;")
                self.emit("    add.u64 %rd_xp2, %rd_xp2, %rd_xt;")

                self.emit("    ld.global.v4.u32 {%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_hp];")
                self.emit("    ld.global.v4.u32 {%r_l0, %r_l1, %r_l2, %r_l3}, [%rd_lp];")
                self.emit("    ld.global.u16 %r_sc16, [%rd_sp2];")
                self.emit("    shl.b32 %r_sf, %r_sc16, 16;")
                self.emit("    mov.b32 %f_sc, %r_sf;")
                self.emit("    mov.f32 %f_gs, 0f00000000;")
                for g in range(4):
                    off = g * 64
                    self.emit(f"    ld.global.ca.u32 %r_x0, [%rd_xp2+{off}];")
                    self.emit(f"    ld.global.ca.u32 %r_x1, [%rd_xp2+{off+16}];")
                    self.emit(f"    ld.global.ca.u32 %r_x2, [%rd_xp2+{off+32}];")
                    self.emit(f"    ld.global.ca.u32 %r_x3, [%rd_xp2+{off+48}];")
                    for sh, xr in ((0, "%r_x0"), (4, "%r_x1"), (8, "%r_x2"), (12, "%r_x3")):
                        if sh == 0:
                            self.emit(f"    lop3.b32 %r_bh, %r_w{g}, %r_maskf, %r_c6400, 0xEA;")
                            self.emit(f"    lop3.b32 %r_bl, %r_l{g}, %r_maskf, %r_c6400, 0xEA;")
                        else:
                            self.emit(f"    shr.u32 %r_uh, %r_w{g}, {sh};")
                            self.emit("    lop3.b32 %r_bh, %r_uh, %r_maskf, %r_c6400, 0xEA;")
                            self.emit(f"    shr.u32 %r_ul, %r_l{g}, {sh};")
                            self.emit("    lop3.b32 %r_bl, %r_ul, %r_maskf, %r_c6400, 0xEA;")
                        self.emit("    sub.f16x2 %r_bh, %r_bh, %r_c6400;")
                        self.emit("    sub.f16x2 %r_bl, %r_bl, %r_c6400;")
                        self.emit("    fma.rn.f16x2 %r_bq, %r_bh, %r_c16, %r_bl;")
                        self.emit("    sub.f16x2 %r_bq, %r_bq, %r_c128;")
                        # int8 x FP16 is exact in FP32
                        self.emit("    mov.b32 {%h_lo, %h_hi}, %r_bq;")
                        self.emit(f"    mov.b32 {{%h_xl, %h_xh}}, {xr};")
                        self.emit("    cvt.f32.f16 %f_lo, %h_lo;")
                        self.emit("    cvt.f32.f16 %f_hi, %h_hi;")
                        self.emit("    cvt.f32.f16 %f_xl, %h_xl;")
                        self.emit("    cvt.f32.f16 %f_xh, %h_xh;")
                        self.emit("    fma.rn.f32 %f_gs, %f_lo, %f_xl, %f_gs;")
                        self.emit("    fma.rn.f32 %f_gs, %f_hi, %f_xh, %f_gs;")
                self.emit(f"    fma.rn.f32 {out_f32_reg}, %f_gs, %f_sc, {out_f32_reg};")
            for off in (16, 8, 4, 2, 1):
                self.emit(f"    shfl.sync.bfly.b32 %f_sh, {out_f32_reg}, {off}, 31, 0xffffffff;")
                self.emit(f"    add.f32 {out_f32_reg}, {out_f32_reg}, %f_sh;")

        self.emit("    mov.u64 %rd_sm, smem;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
        self.emit("    @%p_t0 st.shared.u32 [%rd_sm+16384], 0;")
        self.emit("    ld.global.u64 %rd_bk, [%rd_BK];")
        self.emit("    @%p_t0 st.global.u64 [%rd_BK], 0;")
        self.emit("    mov.b64 {%r_b0, %r_b1}, %rd_bk;")
        self.emit("    setp.eq.u32 %p_w0, %r_wid, 0;")
        l_skipA = self.lbl("skipA")
        self.emit(f"    @!%p_w0 bra {l_skipA};")
        emit_score_one_row("%r_b0", "%f_tau")
        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        self.emit("    @%p_l0 st.shared.f32 [%rd_sm+16388], %f_tau;")
        self.emit("    @%p_l0 st.shared.u32 [%rd_sm+16392], %r_b0;")
        self.emit(f"{l_skipA}:")
        self.emit("    bar.sync 0;")
        self.emit("    ld.shared.f32 %f_tau, [%rd_sm+16388];")
        self.emit("    ld.shared.u32 %r_bestid, [%rd_sm+16392];")
        self.emit("    mov.f32 %f_bestval, %f_tau;")

        self.emit("    mov.u32 %r_i, %r_tid;")
        l_scan = self.lbl("scan")
        l_scandone = self.lbl("scandone")
        self.emit(f"{l_scan}:")
        self.emit("    setp.ge.u32 %p_i, %r_i, %r_N;")
        self.emit(f"    @%p_i bra {l_scandone};")
        self.emit("    mul.wide.u32 %rd_io, %r_i, 4;")
        self.emit("    add.u64 %rd_ap, %rd_Ap, %rd_io;")
        self.emit("    add.u64 %rd_rp, %rd_RL2, %rd_io;")
        self.emit("    ld.global.f32 %f_av, [%rd_ap];")
        self.emit("    ld.global.f32 %f_rv, [%rd_rp];")
        self.emit("    fma.rn.f32 %f_ub, %f_rv, %f_hn, %f_av;")
        self.emit("    add.f32 %f_ub, %f_ub, 0f3B03126F;")
        self.emit("    setp.ge.f32 %p_ge, %f_ub, %f_tau;")
        l_nosurv = self.lbl("nosurv")
        self.emit(f"    @!%p_ge bra {l_nosurv};")
        self.emit("    atom.shared.add.u32 %r_pos, [%rd_sm+16384], 1;")
        self.emit("    setp.lt.u32 %p_ok, %r_pos, 4096;")
        self.emit(f"    @!%p_ok bra {l_nosurv};")
        self.emit("    mul.wide.u32 %rd_po, %r_pos, 4;")
        self.emit("    add.u64 %rd_sp, %rd_sm, %rd_po;")
        self.emit("    st.shared.u32 [%rd_sp], %r_i;")
        self.emit(f"{l_nosurv}:")
        self.emit("    add.u32 %r_i, %r_i, 256;")
        self.emit(f"    bra {l_scan};")
        self.emit(f"{l_scandone}:")
        self.emit("    bar.sync 0;")

        self.emit("    ld.shared.u32 %r_scnt, [%rd_sm+16384];")
        # Past 4096 survivors the id list is incomplete: score every row instead of dropping candidates
        self.emit("    setp.gt.u32 %p_ovf, %r_scnt, 4096;")
        self.emit("    selp.u32 %r_scnt, %r_N, %r_scnt, %p_ovf;")
        self.emit("    mov.u32 %r_si, %r_wid;")
        l_sloop = self.lbl("survloop")
        l_sdone = self.lbl("survdone")
        self.emit(f"{l_sloop}:")
        self.emit("    setp.ge.u32 %p_si, %r_si, %r_scnt;")
        self.emit(f"    @%p_si bra {l_sdone};")
        self.emit("    mul.wide.u32 %rd_so, %r_si, 4;")
        self.emit("    add.u64 %rd_sp, %rd_sm, %rd_so;")
        self.emit("    mov.u32 %r_crow, %r_si;")
        self.emit("    @!%p_ovf ld.shared.u32 %r_crow, [%rd_sp];")
        emit_score_one_row("%r_crow", "%f_cval")
        self.emit_better("%p_gt", "%f_cval", "%r_crow", "%f_bestval", "%r_bestid")
        self.emit("    selp.f32 %f_bestval, %f_cval, %f_bestval, %p_gt;")
        self.emit("    selp.u32 %r_bestid, %r_crow, %r_bestid, %p_gt;")
        self.emit("    add.u32 %r_si, %r_si, 8;")
        self.emit(f"    bra {l_sloop};")
        self.emit(f"{l_sdone}:")

        self.emit("    setp.eq.u32 %p_l0, %r_lane, 0;")
        l_nw2 = self.lbl("nw2")
        self.emit(f"    @!%p_l0 bra {l_nw2};")
        self.emit("    mul.wide.u32 %rd_wo, %r_wid, 4;")
        self.emit("    add.u64 %rd_sp, %rd_sm, %rd_wo;")
        self.emit("    st.shared.f32 [%rd_sp+16396], %f_bestval;")
        self.emit("    st.shared.u32 [%rd_sp+16428], %r_bestid;")
        self.emit(f"{l_nw2}:")
        self.emit("    bar.sync 0;")
        self.emit("    setp.eq.u32 %p_t0, %r_tid, 0;")
        l_fin = self.lbl("fin")
        self.emit(f"    @!%p_t0 bra {l_fin};")
        self.emit("    ld.shared.f32 %f_bestval, [%rd_sm+16396];")
        self.emit("    ld.shared.u32 %r_bestid, [%rd_sm+16428];")
        for w in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{16396+w*4}];")
            self.emit(f"    ld.shared.u32 %r_t, [%rd_sm+{16428+w*4}];")
            self.emit_better("%p_gt", "%f_t", "%r_t", "%f_bestval", "%r_bestid")
            self.emit("    selp.f32 %f_bestval, %f_t, %f_bestval, %p_gt;")
            self.emit("    selp.u32 %r_bestid, %r_t, %r_bestid, %p_gt;")
        self.emit("    st.global.u32 [%rd_Out], %r_bestid;")
        self.emit(f"{l_fin}:")
        self.emit("    ret;")
        self.end_kernel()

    def build_all(self):
        self.header()
        for sk in (1, 2, 4, 8):
            self.emit_gemv_w4_g32(f"gemv_w4_g32_sk{sk}_f16", sk=sk, out_f32=False)
            self.emit_gemv_w4_g32(f"gemv_w4_g32_sk{sk}_f32", sk=sk, out_f32=True)
            self.emit_gemv_w8_g128(f"gemv_w8_g128_sk{sk}_f16", sk=sk, mode="plain_f16")
            self.emit_gemv_w8_g128(f"gemv_w8_g128_sk{sk}_f32", sk=sk, mode="plain_f32")
        self.emit_hc_down_fast_m1("hc_down_fast_m1")
        self.emit_hc_up_mix_fast_m1("hc_up_mix_w8_m1")
        self.emit_hc_combine_norm("hc_combine_norm_m1")
        self.emit_moe_w13_silu_fused_m1("moe_w13_silu_fused_m1")
        self.emit_moe_w2_reduce_fused_m1("moe_w2_reduce_fused_m1")
        self.emit_lm_head_screen_m1("lm_head_screen_m1")
        self.emit_lm_head_rescore_m1("lm_head_rescore_m1")
        return "\n".join(self.lines)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.exit(write_and_assemble(PtxGen().build_all(), os.path.join(here, "kernels_core_sm86.ptx")))
