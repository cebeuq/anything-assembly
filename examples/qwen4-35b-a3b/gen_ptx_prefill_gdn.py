"""SM86 prefill GDN. Both entries use 128 threads and static shared memory."""

# Match the engine's static-memory thresholds so it requests zero dynamic bytes.
PF_GDN_WY_SMEM = 45056
PF_GDN_CARRY_SMEM = 24576
PF_GDN_CARRY_GRID_Y = 8

# WY: K/V, Q (aliased by a padded FP32 inverse), gates, then merge scratch
# (aliased by the scaled BF16 inverse). All offsets and pitches are in bytes.
_M, _PITCH = 16384, 72 * 4
_G = _M + 64 * _PITCH
_B, _BD, _TB = _G + 256, _G + 512, _G + 768
assert _TB + 8192 <= PF_GDN_WY_SMEM

# Carry: Q/K, S, E, g, decay. S and E use contiguous 8x8 BF16 tiles.
_S, _E, _CG, _DECAY = 16384, 20480, 22528, 22784
assert _DECAY + 256 <= PF_GDN_CARRY_SMEM

_FP16 = "m16n8k16.row.col.f32.f16.f16.f32"
_BF16 = "m16n8k16.row.col.f32.bf16.bf16.f32"
_AREG = [f"%r_a{i}" for i in range(4)]
_BREG = [f"%r_b{i}" for i in range(4)]


def emit_cp_async_16(b, dst32, src64, valid_bytes):
    b.emit(f"    cp.async.cg.shared.global.L2::128B [{dst32}], [{src64}], 16, {valid_bytes};")


def emit_ldmatrix(b, regs, addr, trans=False):
    suffix = ".trans" if trans else ""
    b.emit(f"    ldmatrix.sync.aligned.m8n8.x{len(regs)}{suffix}.shared.b16 "
           f"{{{', '.join(regs)}}}, [{addr}];")


def emit_mma(b, op, d, a, br, c):
    b.emit(f"    mma.sync.aligned.{op} "
           f"{{{', '.join(d)}}}, {{{', '.join(a)}}}, {{{', '.join(br)}}}, {{{', '.join(c)}}};")


def _acc(name, n):
    return [f"%f_{name}{n}_{i}" for i in range(4)]


def _zero(b, name, count):
    for n in range(count):
        for reg in _acc(name, n):
            b.emit(f"    mov.f32 {reg}, 0f00000000;")


def _mma_pair(b, op, name, n=0):
    for j in range(2):
        acc = _acc(name, n + j)
        emit_mma(b, op, acc, _AREG, _BREG[2*j:2*j+2], acc)


def _pack(b, dst, lo, hi):
    # cvt puts the first source in the high half.
    b.emit(f"    cvt.rn.bf16x2.f32 {dst}, {hi}, {lo};")


def _half_pair(b, reg, scale=False):
    b.emit(f"    mov.b32 {{%h_lo, %h_hi}}, {reg};")
    for h in ("lo", "hi"):
        b.emit(f"    cvt.f32.f16 %f_{h}, %h_{h};")
        if scale:
            b.emit(f"    mul.f32 %f_{h}, %f_{h}, %f_d{h};")
    _pack(b, reg, "%f_lo", "%f_hi")


def _exp(b, dst, src):
    b.emit(f"    mul.f32 {dst}, {src}, 0f3FB8AA3B; ex2.approx.ftz.f32 {dst}, {dst};")


def _begin(b, name, ptrs, scalars, smem):
    params = [f".param .u64 p_{p}" for p in ptrs] + [f".param .u32 p_{p}" for p in scalars]
    # ptxas 12.8.93 spills at 96 registers for the WY kernel.
    b.begin_kernel([f".visible .entry {name}(", "    " + ",\n    ".join(params),
                    ")", ".reqntid 128, 1, 1", ".maxnreg 128", "{"], smem_bytes=smem)
    for p in ptrs:
        b.emit(f"    ld.param.u64 %rd_{p}, [p_{p}];")
    for p in scalars:
        b.emit(f"    ld.param.u32 %r_{p}, [p_{p}];")
    e = b.emit
    e("    mov.u32 %r_vh, %ctaid.x; mov.u32 %r_y, %ctaid.y; mov.u32 %r_tid, %tid.x;")
    e("    shr.u32 %r_kh, %r_vh, 1; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
    e("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_t4, %r_lane, 3; shl.b32 %r_col, %r_t4, 1;")
    e("    mad.lo.u32 %r_row, %r_wid, 16, %r_gid; mov.u32 %r_sm, smem;")
    e("    add.u32 %r_nch, %r_M, 63; shr.u32 %r_nch, %r_nch, 6;")
    # 16-byte copies to [64,128]. XOR the vector index with the low 3 row bits.
    e("    shr.u32 %r_cr, %r_tid, 4; and.b32 %r_cv, %r_tid, 15;")
    e("    xor.b32 %r_sv, %r_cv, %r_cr; mad.lo.u32 %r_sv, %r_cr, 16, %r_sv;")
    e("    mad.lo.u32 %r_copy, %r_sv, 16, %r_sm;")
    # Address providers for x4. Normal order is TL, BL, TR, BR. Swapping
    # bits 3 and 4 yields TL, TR, BL, BR for K as B or K^T as A.
    e("    and.b32 %r_l7, %r_lane, 7; and.b32 %r_l15, %r_lane, 15;")
    e("    shr.u32 %r_l16, %r_lane, 4; shr.u32 %r_l8, %r_lane, 3; and.b32 %r_l8, %r_l8, 1;")
    e("    xor.b32 %r_vec, %r_l16, %r_l7; shl.b32 %r_vec, %r_vec, 4;")
    e("    mad.lo.u32 %r_lr, %r_wid, 16, %r_l15; mad.lo.u32 %r_left, %r_lr, 256, %r_vec;")
    e("    mad.lo.u32 %r_tr, %r_l16, 8, %r_l7; xor.b32 %r_tv, %r_l8, %r_l7;")
    e("    shl.b32 %r_tv, %r_tv, 4; mad.lo.u32 %r_swap, %r_tr, 256, %r_tv;")


def _chunk(b, c):
    e = b.emit
    e(f"    shl.b32 %r_m0, {c}, 6; sub.u32 %r_len, %r_M, %r_m0; min.u32 %r_len, %r_len, 64;")
    e("    sub.u32 %r_last, %r_len, 1; min.u32 %r_gr, %r_tid, %r_last;")
    e("    add.u32 %r_gr, %r_gr, %r_m0; mad.lo.u32 %r_gi, %r_gr, 32, %r_vh;")
    e("    mul.wide.u32 %rd_go, %r_gi, 4; add.u64 %rd_gp, %rd_Gcum, %rd_go;")
    e("    setp.lt.u32 %p_gate, %r_tid, 64; mad.lo.u32 %r_gs, %r_tid, 4, %r_sm;")
    e("    mov.f32 %f_g, 0f00000000; @%p_gate ld.global.ca.f32 %f_g, [%rd_gp];")
    e(f"    mad.lo.u32 %r_ai, %r_vh, %r_nch, {c}; mul.wide.u32 %rd_ao, %r_ai, 16384;")
    e("    add.u64 %rd_ab, %rd_A, %rd_ao;")
    e("    add.u32 %r_m, %r_m0, %r_row; mad.lo.u32 %r_vo, %r_vh, 128, %r_col;")
    for j in (0, 1):
        e(f"    add.u32 %r_i{j}, %r_row, {8*j}; setp.lt.u32 %p_iv{j}, %r_i{j}, %r_len;")


def _copy_tile(b, sources, value=False):
    """Issue one async group of zero-filled FP16 tiles, eight vectors per thread."""
    e = b.emit
    head, stride = ("%r_vh", 8192) if value else ("%r_kh", 4096)
    e(f"    mad.lo.u32 %r_src, {head}, 16, %r_cv; mul.wide.u32 %rd_src, %r_src, 16;")
    e(f"    add.u32 %r_first, %r_cr, %r_m0; mul.wide.u32 %rd_first, %r_first, {stride};")
    e("    add.u64 %rd_src, %rd_src, %rd_first;")
    for src, _ in sources:
        e(f"    add.u64 %rd_base{src}, %rd_{src}, %rd_src;")
    for i in range(8):
        e(f"    add.u32 %r_rr, %r_cr, {i*8}; setp.lt.u32 %p_copy, %r_rr, %r_len;")
        e("    selp.u32 %r_bytes, 16, 0, %p_copy;")
        for src, off in sources:
            e(f"    add.u64 %rd_src, %rd_base{src}, {i*8*stride};")
            e(f"    selp.u64 %rd_src, %rd_src, %rd_{src}, %p_copy;")
            emit_cp_async_16(b, f"%r_copy+{off+i*2048}", "%rd_src", "%r_bytes")
    e("    cp.async.commit_group;")


def _gram(b, lower):
    """A = tril(Q K^T) * decay or L = tril(K K^T, -1) * decay * beta."""
    e = b.emit
    _zero(b, "c", 8)
    for k in range(8):
        e(f"    xor.b32 %r_la, %r_left, {k*32}; add.u32 %r_la, %r_la, %r_sm;")
        e(f"    xor.b32 %r_lb, %r_swap, {k*32}; add.u32 %r_lb, %r_lb, %r_sm;")
        emit_ldmatrix(b, _AREG, "%r_la" if lower else f"%r_la+{_M}")
        for n in range(4):
            emit_ldmatrix(b, _BREG, f"%r_lb+{n*4096}")
            _mma_pair(b, _FP16, "c", 2*n)
    if lower:
        e("    bar.sync 0;")  # All warps are done with Q before writing L.
        e(f"    mad.lo.u32 %r_mp, %r_row, {_PITCH}, %r_sm; mad.lo.u32 %r_mp, %r_col, 4, %r_mp;")
    else:
        e("    mad.lo.u32 %r_ac, %r_row, 64, %r_col; mul.wide.u32 %rd_ac, %r_ac, 4;")
        e("    add.u64 %rd_ap, %rd_ab, %rd_ac;")
    e("    mad.lo.u32 %r_gj, %r_col, 4, %r_sm; mad.lo.u32 %r_gi, %r_row, 4, %r_sm;")
    for ri in (0, 1):
        e(f"    ld.shared.f32 %f_gi{ri}, [%r_gi+{_G+32*ri}];")
        if lower:
            e(f"    ld.shared.f32 %f_bi{ri}, [%r_gi+{_B+32*ri}];")
    for n in range(8):
        e(f"    ld.shared.v2.f32 {{%f_gj0, %f_gj1}}, [%r_gj+{_G+n*32}];")
        for ri in (0, 1):
            for ci in (0, 1):
                fc = _acc("c", n)[2*ri+ci]
                e(f"    add.u32 %r_j, %r_col, {8*n+ci};")
                e(f"    setp.{'lt' if lower else 'le'}.and.u32 %p_ok, %r_j, %r_i{ri}, %p_iv{ri};")
                e(f"    sub.f32 %f_d, %f_gi{ri}, %f_gj{ci}; min.f32 %f_d, %f_d, 0f00000000;")
                _exp(b, "%f_d", "%f_d")
                e(f"    mul.f32 %f_v{ci}, {fc}, %f_d;")
                if lower:
                    e(f"    mul.f32 %f_v{ci}, %f_v{ci}, %f_bi{ri};")
                e(f"    selp.f32 %f_v{ci}, %f_v{ci}, 0f00000000, %p_ok;")
            if lower:
                e(f"    st.shared.v2.f32 [%r_mp+{_M+8*ri*_PITCH+n*32}], {{%f_v0, %f_v1}};")
            else:
                e(f"    st.global.v2.f32 [%rd_ap+{ri*2048+n*32}], {{%f_v0, %f_v1}};")


def _inverse(b):
    """Four independent 16-row solves followed by two FP32 block merges."""
    e = b.emit
    # Each warp produced its entire diagonal block. Lane j solves column j.
    # Keep all solved rows live until the last read of the original block.
    e("    bar.warp.sync 0xffffffff;")
    e(f"    mad.lo.u32 %r_diag, %r_wid, {16*(_PITCH+4)}, %r_sm;")
    e("    mad.lo.u32 %r_dc, %r_lane, 4, %r_diag; setp.lt.u32 %p_first, %r_lane, 16;")
    for i in range(16):
        e(f"    setp.eq.u32 %p_one, %r_lane, {i}; selp.f32 %f_x{i}, 0f3F800000, 0f00000000, %p_one;")
        for k in range(i):
            e(f"    ld.shared.f32 %f_l, [%r_diag+{_M+i*_PITCH+k*4}]; neg.f32 %f_l, %f_l;")
            e(f"    fma.rn.f32 %f_x{i}, %f_l, %f_x{k}, %f_x{i};")
    e("    bar.warp.sync 0xffffffff;")
    for i in range(16):
        e(f"    @%p_first st.shared.f32 [%r_dc+{_M+i*_PITCH}], %f_x{i};")
    e("    bar.sync 0;")

    # Each warp owns 8 rows. Each lane owns two of those rows, 4 apart,
    # and 2 or 4 adjacent columns. Scratch is disjoint from both inputs.
    e("    shr.u32 %r_rr, %r_lane, 3; mad.lo.u32 %r_rr, %r_wid, 8, %r_rr;")
    e("    and.b32 %r_pair, %r_wid, 2;")
    for size in (16, 32):
        width = size // 8
        if size == 16:
            e(f"    mad.lo.u32 %r_block, %r_pair, {16*(_PITCH+4)}, %r_sm;")
            e("    and.b32 %r_subrow, %r_rr, 15;")
        else:
            e("    mov.u32 %r_block, %r_sm; mov.u32 %r_subrow, %r_rr;")
        e(f"    mul.lo.u32 %r_cc, %r_l7, {width*4};")
        e(f"    mad.lo.u32 %r_ar, %r_subrow, {_PITCH}, %r_block;")
        e("    add.u32 %r_bc, %r_block, %r_cc; add.u32 %r_dst, %r_ar, %r_cc;")
        e("    mad.lo.u32 %r_tmp, %r_rr, 128, %r_cc; add.u32 %r_tmp, %r_tmp, %r_sm;")
        e("    add.u32 %r_tc, %r_sm, %r_cc;")
        if size == 16:
            e("    mad.lo.u32 %r_tc, %r_pair, 1024, %r_tc;")
        for left in (False, True):
            # X = L10 T00, then T10 = -T11 X. No read/write alias in either product.
            for i in (0, 1):
                for j in range(width):
                    e(f"    mov.f32 %f_z{i}_{j}, 0f00000000;")
            br = ", ".join(f"%f_y{j}" for j in range(width))
            for k in range(size):
                src = f"%r_tc+{_TB+k*128}" if left else f"%r_bc+{_M+k*_PITCH}"
                e(f"    ld.shared.v{width}.f32 {{{br}}}, [{src}];")
                for i in (0, 1):
                    off = _M + (size+4*i)*_PITCH + (size if left else 0)*4 + 4*k
                    e(f"    ld.shared.f32 %f_l, [%r_ar+{off}];")
                    if left:
                        e("    neg.f32 %f_l, %f_l;")
                    for j in range(width):
                        z = f"%f_z{i}_{j}"
                        e(f"    fma.rn.f32 {z}, %f_l, %f_y{j}, {z};")
            for i in (0, 1):
                dst = f"%r_dst+{_M+(size+4*i)*_PITCH}" if left else f"%r_tmp+{_TB+i*512}"
                zr = ", ".join(f"%f_z{i}_{j}" for j in range(width))
                e(f"    st.shared.v{width}.f32 [{dst}], {{{zr}}};")
            e("    bar.sync 0;")


def _wy_product(b, out, scale):
    """Convert T diag(scale) and the staged K or V once, then run two 16x64 tiles."""
    e = b.emit
    # Each warp packs sixteen contiguous rows, one adjacent pair per lane.
    e("    mad.lo.u32 %r_sp, %r_lane, 8, %r_sm;")
    e(f"    ld.shared.v2.f32 {{%f_b0, %f_b1}}, [%r_sp+{scale}];")
    e(f"    mad.lo.u32 %r_tp, %r_wid, {16*_PITCH}, %r_sp;")
    e("    shl.b32 %r_off, %r_lane, 2; mad.lo.u32 %r_off, %r_wid, 2048, %r_off;")
    for i in range(16):
        e(f"    ld.shared.v2.f32 {{%f_t0, %f_t1}}, [%r_tp+{_M+i*_PITCH}];")
        for j in (0, 1):
            e(f"    mul.f32 %f_t{j}, %f_t{j}, %f_b{j};")
        _pack(b, "%r_ts", "%f_t0", "%f_t1")
        e(f"    xor.b32 %r_to, %r_off, {(i&7)*16}; add.u32 %r_to, %r_to, %r_sm;")
        e(f"    st.shared.b32 [%r_to+{_TB+128*i}], %r_ts;")
    vec = ", ".join(_BREG)
    for i in range(8):
        e(f"    ld.shared.v4.b32 {{{vec}}}, [%r_copy+{2048*i}];")
        for reg in _BREG:
            _half_pair(b, reg)
        e(f"    st.shared.v4.b32 [%r_copy+{2048*i}], {{{vec}}};")
    e("    bar.sync 0;")
    e("    mad.lo.u32 %r_ta, %r_lr, 128, %r_vec; mad.lo.u32 %r_kv, %r_l15, 256, %r_vec;")
    e("    mul.wide.u32 %rd_out, %r_m, 16384; mul.wide.u32 %rd_vo, %r_vo, 4;")
    e(f"    add.u64 %rd_out, %rd_{out}, %rd_out; add.u64 %rd_out, %rd_out, %rd_vo;")
    for half in (0, 1):
        _zero(b, "c", 8)
        for k in range(4):
            e(f"    xor.b32 %r_la, %r_ta, {k*32}; add.u32 %r_la, %r_la, %r_sm;")
            emit_ldmatrix(b, _AREG, f"%r_la+{_TB}")
            for n in range(4):
                e(f"    xor.b32 %r_lb, %r_kv, {n*32}; add.u32 %r_lb, %r_lb, %r_sm;")
                emit_ldmatrix(b, _BREG, f"%r_lb+{4096*k+128*half}", trans=True)
                _mma_pair(b, _BF16, "c", 2*n)
        for n in range(8):
            for ri in (0, 1):
                lo, hi = _acc("c", n)[ri*2:ri*2+2]
                off = 8*ri*16384 + 256*half + n*32
                e(f"    @%p_iv{ri} st.global.v2.f32 [%rd_out+{off}], {{{lo}, {hi}}};")


class PrefillGdnMixin:
    def emit_pf_gdn_wy_intra_c64(self):
        """Grid (32, ceil(M/64), 1). One warp per sixteen token rows."""
        _begin(self, "pf_gdn_wy_intra_c64", ("Qn", "Kn", "V", "Gcum", "Beta", "W", "U", "A"),
               ("M",), PF_GDN_WY_SMEM)
        e = self.emit
        done = self.lbl("wy_done")
        e(f"    setp.ge.u32 %p_oob, %r_y, %r_nch; @%p_oob bra {done};")
        _chunk(self, "%r_y")
        e("    add.u64 %rd_bp, %rd_Beta, %rd_go; setp.lt.u32 %p_valid, %r_tid, %r_len;")
        e("    mov.f32 %f_b, 0f00000000; @%p_valid ld.global.ca.f32 %f_b, [%rd_bp];")
        _copy_tile(self, [("Kn", 0), ("Qn", _M)])
        e(f"    @%p_gate st.shared.f32 [%r_gs+{_G}], %f_g;")
        e(f"    @%p_gate st.shared.f32 [%r_gs+{_B}], %f_b;")
        _exp(self, "%f_bd", "%f_g")
        e("    mul.f32 %f_bd, %f_bd, %f_b;")
        e(f"    @%p_gate st.shared.f32 [%r_gs+{_BD}], %f_bd;")
        e("    cp.async.wait_group 0; bar.sync 0;")
        _gram(self, lower=False)
        _gram(self, lower=True)
        _inverse(self)
        _wy_product(self, "W", _BD)
        e("    bar.sync 0;")
        _copy_tile(self, [("V", 0)], value=True)
        e("    cp.async.wait_group 0; bar.sync 0;")
        _wy_product(self, "U", _B)
        e(f"{done}: ret;")
        self.end_kernel()

    def emit_pf_gdn_carry_out_c64(self):
        """Grid (32, 8, 1). A CTA carries 16 value columns through every chunk."""
        _begin(self, "pf_gdn_carry_out_c64",
               ("StateIn", "StateOut", "Qn", "Kn", "W", "U", "A", "Gcum", "Out"),
               ("M", "StateIsBf16"), PF_GDN_CARRY_SMEM)
        e = self.emit
        loop, done = self.lbl("carry_loop"), self.lbl("carry_done")
        e("    setp.ne.u32 %p_bf, %r_StateIsBf16, 0; shl.b32 %r_vb, %r_y, 4;")
        e("    mad.lo.u32 %r_ks, %r_wid, 32, %r_gid; mad.lo.u32 %r_si, %r_vh, 128, %r_ks;")
        e("    mad.lo.u32 %r_si, %r_si, 128, %r_vb; add.u32 %r_si, %r_si, %r_col;")
        _state_io(self, store=False)
        # One 8x8 tile per 128 bytes. x4.trans wants the two row tiles
        # for columns 0..7 first, then the two for columns 8..15.
        e("    mad.lo.u32 %r_tile, %r_l8, 2, %r_l16; mad.lo.u32 %r_tile, %r_tile, 8, %r_l7;")
        e("    mad.lo.u32 %r_right, %r_tile, 16, %r_sm;")
        e("    mad.lo.u32 %r_st, %r_lane, 4, %r_sm; mad.lo.u32 %r_et, %r_wid, 512, %r_st;")
        e("    mad.lo.u32 %r_st, %r_wid, 1024, %r_st;")
        e("    shl.b32 %r_wcol, %r_wid, 6; xor.b32 %r_kt, %r_swap, %r_wcol;")
        e("    mad.lo.u32 %r_ds, %r_col, 4, %r_sm; mad.lo.u32 %r_og, %r_row, 4, %r_sm;")
        e("    mov.u32 %r_c, 0;")
        e(f"{loop}: setp.ge.u32 %p_end, %r_c, %r_nch; @%p_end bra {done};")
        _chunk(self, "%r_c")
        _copy_tile(self, [("Qn", 0)])
        e(f"    @%p_gate st.shared.f32 [%r_gs+{_CG}], %f_g;")
        # Keep S in FP32. All four warps read the same rounded snapshot.
        for block in (0, 1):
            for n in (0, 1):
                for ri in (0, 1):
                    lo, hi = _acc("s", 2*block+n)[ri*2:ri*2+2]
                    _pack(self, "%r_pair", lo, hi)
                    off = _S + block*512 + n*128 + ri*256
                    e(f"    st.shared.b32 [%r_st+{off}], %r_pair;")
        e("    mul.wide.u32 %rd_row, %r_m, 16384; mul.wide.u32 %rd_col, %r_vo, 4;")
        e("    add.u64 %rd_row, %rd_row, %rd_col; add.u64 %rd_wp, %rd_W, %rd_row;")
        e("    mul.wide.u32 %rd_vb, %r_vb, 4; add.u64 %rd_uv, %rd_row, %rd_vb;")
        e("    add.u64 %rd_up, %rd_U, %rd_uv;")
        e("    bar.sync 0;")
        e("    mad.lo.u32 %r_gl, %r_last, 4, %r_sm;")
        e(f"    ld.shared.f32 %f_glast, [%r_gl+{_CG}];")
        e("    sub.f32 %f_d, %f_glast, %f_g; min.f32 %f_d, %f_d, 0f00000000;")
        _exp(self, "%f_d", "%f_d")
        e(f"    @%p_gate st.shared.f32 [%r_gs+{_DECAY}], %f_d;")

        # E = U - W S. W and A are already FP32 and each group of four
        # lanes reads a whole 32-byte sector directly into an A fragment.
        _zero(self, "c", 2)
        _global_mma(self, "c", "%rd_wp", _S, 8, 16384, masked=True)
        for n in (0, 1):
            for ri in (0, 1):
                off = ri*8*16384 + n*32
                e("    mov.f32 %f_u0, 0f00000000; mov.f32 %f_u1, 0f00000000;")
                e(f"    @%p_iv{ri} ld.global.ca.v2.f32 {{%f_u0, %f_u1}}, [%rd_up+{off}];")
                for j in (0, 1):
                    e(f"    sub.rn.f32 %f_u{j}, %f_u{j}, {_acc('c', n)[ri*2+j]};")
                _pack(self, "%r_pair", "%f_u0", "%f_u1")
                e(f"    st.shared.b32 [%r_et+{_E+n*128+ri*256}], %r_pair;")
        e("    cp.async.wait_group 0; bar.sync 0;")

        # O_inter = exp(g) Q S. The same lanes will add A E to these registers.
        _zero(self, "o", 2)
        for k in range(8):
            e(f"    xor.b32 %r_la, %r_left, {k*32}; add.u32 %r_la, %r_la, %r_sm;")
            emit_ldmatrix(self, _AREG, "%r_la")
            emit_ldmatrix(self, _BREG, f"%r_right+{_S+k*512}", trans=True)
            for reg in _AREG:
                _half_pair(self, reg)
            _mma_pair(self, _BF16, "o")
        for ri in (0, 1):
            e(f"    ld.shared.f32 %f_eg, [%r_og+{_CG+ri*32}];")
            _exp(self, "%f_eg", "%f_eg")
            for n in (0, 1):
                for reg in _acc("o", n)[ri*2:ri*2+2]:
                    e(f"    mul.f32 {reg}, {reg}, %f_eg;")
        e("    bar.sync 0;")  # Q storage can now be reused by K.
        _copy_tile(self, [("Kn", 0)])

        # Finish O while K is in flight. The producer has zeroed A's entire
        # upper triangle and padded rows, including the final partial chunk.
        e("    mad.lo.u32 %r_ac, %r_row, 64, %r_col; mul.wide.u32 %rd_ac, %r_ac, 4;")
        e("    add.u64 %rd_ap, %rd_ab, %rd_ac;")
        _global_mma(self, "o", "%rd_ap", _E, 4, 256, masked=False)
        e("    add.u64 %rd_op, %rd_Out, %rd_uv;")
        for n in (0, 1):
            for ri in (0, 1):
                lo, hi = _acc("o", n)[ri*2:ri*2+2]
                off = ri*8*16384 + n*32
                e(f"    @%p_iv{ri} st.global.v2.f32 [%rd_op+{off}], {{{lo}, {hi}}};")

        # S = exp(g_last) S + (K * exp(g_last - g))^T E.
        _exp(self, "%f_dl", "%f_glast")
        for n in range(4):
            for reg in _acc("s", n):
                e(f"    mul.f32 {reg}, {reg}, %f_dl;")
        e("    cp.async.wait_group 0; bar.sync 0;")
        for k in range(4):
            emit_ldmatrix(self, _BREG, f"%r_right+{_E+k*512}", trans=True)
            for block in (0, 1):
                e(f"    xor.b32 %r_la, %r_kt, {block*32}; add.u32 %r_la, %r_la, %r_sm;")
                emit_ldmatrix(self, _AREG, f"%r_la+{4096*k}", trans=True)
                # After transposition, each A pair spans two consecutive
                # tokens. A0/A1 share the low pair, A2/A3 the high pair.
                for j in (0, 1):
                    off = _DECAY + k*64 + j*32
                    e(f"    ld.shared.v2.f32 {{%f_dlo, %f_dhi}}, [%r_ds+{off}];")
                    for reg in _AREG[j*2:j*2+2]:
                        _half_pair(self, reg, scale=True)
                _mma_pair(self, _BF16, "s", 2*block)
        e(f"    bar.sync 0; add.u32 %r_c, %r_c, 1; bra {loop};")
        e(f"{done}:")
        _state_io(self, store=True)
        e("    ret;")
        self.end_kernel()


def _state_io(b, store):
    """S[vh, wid*32 + block*16 + gid + ri*8, vb*16 + n*8 + 2*t4 : +2]."""
    e = b.emit
    bf, done = b.lbl("state_bf"), b.lbl("state_done")
    e(f"    @%p_bf bra {bf};")
    for size in (4, 2):
        if size == 2:
            e(f"    bra {done};")
            e(f"{bf}:")
        base = "%rd_StateOut" if store else "%rd_StateIn"
        e(f"    mul.wide.u32 %rd_so, %r_si, {size}; add.u64 %rd_sp, {base}, %rd_so;")
        for block in (0, 1):
            for n in (0, 1):
                for ri in (0, 1):
                    lo, hi = _acc("s", 2*block+n)[ri*2:ri*2+2]
                    off = ((block*16 + 8*ri)*128 + n*8)*size
                    addr = f"[%rd_sp+{off}]"
                    if size == 4:
                        if store:
                            e(f"    st.global.v2.f32 {addr}, {{{lo}, {hi}}};")
                        else:
                            e(f"    ld.global.ca.v2.f32 {{{lo}, {hi}}}, {addr};")
                    elif store:
                        _pack(b, "%r_pair", lo, hi)
                        e(f"    st.global.b32 {addr}, %r_pair;")
                    else:
                        e(f"    ld.global.ca.b32 %r_pair, {addr}; mov.b32 {{%h_lo, %h_hi}}, %r_pair;")
                        e(f"    cvt.f32.bf16 {lo}, %h_lo; cvt.f32.bf16 {hi}, %h_hi;")
    e(f"{done}:")


def _global_mma(b, name, ptr, right, steps, pitch, masked):
    """Read an FP32 left operand directly in m16k16 register order."""
    e = b.emit
    for k in range(steps):
        emit_ldmatrix(b, _BREG, f"%r_right+{right+k*512}", trans=True)
        for j, reg in enumerate(_AREG):
            ri = j & 1
            off = ri*8*pitch + k*64 + (j//2)*32
            if masked:
                e("    mov.f32 %f_lo, 0f00000000; mov.f32 %f_hi, 0f00000000;")
            pred = f"@%p_iv{ri} " if masked else ""
            e(f"    {pred}ld.global.ca.v2.f32 {{%f_lo, %f_hi}}, [{ptr}+{off}];")
            _pack(b, reg, "%f_lo", "%f_hi")
        _mma_pair(b, _BF16, name)
