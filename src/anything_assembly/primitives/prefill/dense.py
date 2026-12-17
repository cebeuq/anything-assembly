"""Warp MMA over staged A[M,K] and B[N,K] rows or offline lane planes."""

from .dispatch import select_backend
from .layout import pitch, stage_bytes
from .packing import packed_size
from .pipeline import Module, braces, emit_copy, emit_ldmatrix, emit_mma, f32
from .quant import (
    _row_transform, emit_e2m1_to_f16_lut, emit_e2m1_to_s8_doubled,
    emit_e4m3_to_f16x2_div256, emit_s4_to_s8, emit_w4_to_f16_div8,
    emit_w4_to_f16_exact, emit_w8_to_f16_div128, emit_w8_to_f16_exact,
)
from .reduce import _reduce, add_epilogue, epilogue
from .types import Gemm, ceildiv


def split_ranges(s: Gemm):
    units = ceildiv(s.k, s.unit)
    ends = [min(s.k, z * units // s.split_k * s.unit) for z in range(s.split_k + 1)]
    return tuple(zip(ends, ends[1:]))


def _unpack(e, word):
    h = e.regs(2, "b16")
    e.emit(f"mov.b32 {braces(h)}, {word};")
    return tuple(e.op("cvt.f32.f16", v) for v in h)


def _vector(e, dst, src, pitch_bytes, byte, valid_row, safe_src, *, aligned):
    """byte is relative to the current row. Reused ring slots always get defined."""
    if aligned:
        p = e.addr(src, byte)
        valid = e.both(valid_row, e.test("lt", byte, pitch_bytes))
        # All aligned row pitches and offsets here are multiples of 16.
        p = e.op("selp.u64", p, safe_src, valid, ty="u64")
        emit_copy(e, dst, p, e.op("selp.u32", 16, 0, valid))
    else:
        for i in range(16):
            j = e.add(byte, i)
            v = e.load(src, j, "u8", e.both(valid_row, e.test("lt", j, pitch_bytes)))
            e.emit(f"st.shared.u8 [{dst}+{i}], {v};")


def _pack_nibbles(e, x):
    """Low nibble of four bytes to four consecutive nibbles."""
    a = e.op("and.b32", x, "0x0f0f0f0f")
    b = e.op("or.b32", a, e.op("shr.u32", a, 4))
    return e.op("prmt.b32", b, 0, "0x4420")


def _compressed_b(e, s, base, row, k, upper):
    """Return the B words for one lane and K16 or K32 step."""
    q, t = s.quant, s.tile
    if q.weight_layout != "row":
        plane = (k // 32 * (q.bits // 4)) + (int(upper) if q.bits == 8 else 0)
        group = e.op("shr.u32", row, 3)
        tile = e.mad(group, t.bk * q.bits, e.mad(e.lane, 4, base))
        word = e.op("ld.shared.b32", f"[{tile}+{128 * plane}]")
        if q.bits == 8 and s.byte_mma:
            pair = (word, e.op("ld.shared.b32", f"[{tile}+{128 * (plane + 1)}]"))
        elif q.bits == 4 and not s.byte_mma and q.weight == "nvfp4_e2m1":
            x = e.op("shr.u32", word, 8) if upper else word
            lo = e.op("and.b32", x, "0x000F000F")
            hi = e.op("and.b32", e.op("shr.u32", x, 4), "0x000F000F")
            word = _pack_nibbles(e, e.op("prmt.b32", lo, hi, "0x6420"))
    else:
        u = 4 if s.byte_mma else 2
        # Each half lies within one 16-byte vector at a statically known vector offset.
        def read(start, size):
            vec, off = divmod(start * q.bits // 8, 16)
            p = e.swizzle(row, vec, pitch(q.bits, t.bk), base)
            p = e.mad(e.t, u * q.bits // 8, p)
            return e.op(f"ld.shared.u{size}", f"[{p}+{off}]")

        x, y = (read(k + j * 4 * u, u * q.bits) for j in range(2))
        if s.byte_mma and q.bits == 8:
            pair = x, y
        elif s.byte_mma:
            def expand(v):
                low = e.op("and.b32", v, "0x0F0F")
                high = e.op("and.b32", e.op("shr.u32", v, 4), "0x0F0F")
                return e.op("prmt.b32", low, high, "0x5140")
            word = e.op("or.b32", expand(x), e.op("shl.b32", expand(y), 4))
        elif q.bits == 8:
            word = e.op("prmt.b32", x, y, "0x5410")
        elif q.weight == "nvfp4_e2m1":
            word = e.op("prmt.b32", x, y, "0x4440")
        else:
            joined = e.op("or.b32", x, e.op("shl.b32", y, 8))
            even = e.op("and.b32", joined, "0x0F0F")
            odd = e.op("and.b32", e.op("shr.u32", joined, 4), "0x0F0F")
            word = e.op("prmt.b32", even, odd, "0x5410")
            word = e.op("or.b32", word, e.op("shr.u32", word, 4))
            upper = False
    if s.byte_mma:
        if q.bits == 8:
            return tuple(e.op("xor.b32", p, "0x80808080") for p in pair) if q.biased else pair
        if q.weight == "s4":
            return emit_s4_to_s8(e, word, biased=q.biased)
        return tuple(emit_e2m1_to_s8_doubled(e, _pack_nibbles(e, v))
                     for v in (word, e.op("shr.u32", word, 4)))
    if q.weight == "nvfp4_e2m1":
        pair = emit_e2m1_to_f16_lut(e, word)
    elif q.bits == 8:
        fn = emit_w8_to_f16_div128 if s.acc == "f16_promote" else emit_w8_to_f16_exact
        pair = fn(e, word, biased=q.biased)
    else:
        fn = emit_w4_to_f16_div8 if s.acc == "f16_promote" else emit_w4_to_f16_exact
        pair = fn(e, word, biased=q.biased, upper=upper)
    if s.dtype == "bf16":
        return tuple(e.op("cvt.rn.bf16x2.f32", *reversed(_unpack(e, p)), ty="b32") for p in pair)
    return pair


def _weights(module, s, name, experts):
    q = s.quant
    leading = ((experts,) if experts else ()) + ((s.planes,) if s.planes > 1 else ())
    if q.weight_layout != "row":
        module.buffer(name, "weight", "u8", *leading, ceildiv(s.n, 8), ceildiv(s.k, 32), 32 * q.bits)
    else:
        dtype = {"dense": s.dtype, "e4m3fn": "e4m3fn", "s8": "u8" if q.biased else "i8"}.get(q.weight, "u8")
        module.buffer(name, "weight", dtype, *leading, s.n, ceildiv(s.k, 2) if q.bits == 4 else s.k)
    names = [name]
    if q.weight != "dense":
        scale = "S" + name
        groups = ceildiv(s.k, q.w_group or s.k)
        module.buffer(scale, "weight", "e4m3fn" if q.weight == "nvfp4_e2m1" else "f32", *leading, s.n, groups)
        names.append(scale)
        if q.affine:
            names.append("offset_" + name)
            module.buffer(names[-1], "weight", "f32", *leading, s.n, groups)
    return names


def _gemm(module, s, src, dst, weight, name, *, extra=(), expert=None):
    """expert=(expert_count,topk,table,live,sorted_route,gather_input,capacity)."""
    t, q = s.tile, s.quant
    select_backend(module.target, "gemm", s.acc)
    nv = q.weight == "nvfp4_e2m1"
    half = s.acc == "f16_promote"
    b2 = half and nv
    dynamic = s.acc == "s32" and s.dtype != "i8"
    shift = half and q.weight != "dense"
    gather = bool(expert and expert[5])
    rows = s.m // expert[1] if gather else s.m
    a_bits = 8 if s.byte_mma else 16
    lda = ceildiv(s.k, 32) * 32 if dynamic else s.k * a_bits // 8
    ldb = (ceildiv(s.k, 32) * 32 * q.bits if q.weight_layout != "row" else ceildiv(s.k * q.bits, 8))
    ldc = s.n * (4 if s.out == "f32" or s.split_k > 1 else 2)
    sa = "S" + src
    if dynamic or shift:
        converted = name + "_A"
        sa = name + "_SA"
        module.temp(converted, rows * lda)
        module.temp(sa, rows * ceildiv(s.k, q.a_group or s.k) * 4)
        _row_transform(module, name + "_prepare", src, converted, sa, rows, s.k, s.dtype, q.a_group, shift)
        src = converted
    elif s.byte_mma:
        module.buffer(sa, "in", "f32", rows, ceildiv(s.k, q.a_group or s.k))
    weights = _weights(module, s, weight, expert[0] if expert else 0)
    params = [dst, src, weight]
    if shift or s.byte_mma:
        params.append(sa)
    params += weights[1:] + list(extra)
    if expert:
        params += list(expert[2:5])
    params += [("M", "u32", s.m), ("N", "u32", s.n), ("K", "u32", s.k),
               ("lda", "u64", lda), ("ldb", "u64", ldb), ("ldc", "u64", ldc)]
    if q.tensor_scale != 1 or nv:
        params.append(("tensor_scale", "f32", q.tensor_scale))
    mt, nt = ceildiv(s.m, t.bm), ceildiv(s.n, t.bn)
    stride = stage_bytes(s)
    grid = ((expert[6] if expert else mt) * nt, 1, s.split_k)
    e = module.kernel(name, params, grid, t.threads, stride * t.stages, 192)
    m, n, k = (e.param[key] for key in "MNK")
    if expert:
        _, topk, table, live, routes, _, _ = expert
        ix = e.op("div.u32", e.x, nt)
        e.emit(f"@{e.test('ge', ix, e.load(live, dtype='u32'))} ret;")
        desc = e.addr(table, ix, 16)
        eid, m0, count = (e.load(desc, i, "u32") for i in range(3))
        n0 = e.mul(e.op("rem.u32", e.x, nt), t.bn)
        for w in weights:
            e.param[w] = e.addr(w, eid, module.sizes[w] // expert[0])
    else:
        first = e.mul(e.op("div.u32", e.x, t.group_m * nt), t.group_m)
        height = e.op("min.u32", t.group_m, e.op("sub.u32", mt, first))
        local = e.op("rem.u32", e.x, t.group_m * nt)
        m0 = e.mul(e.add(first, e.op("rem.u32", local, height)), t.bm)
        n0 = e.mul(e.op("div.u32", local, height), t.bn)
        count = e.op("sub.u32", m, m0)
    if s.split_k > 1:
        units = ceildiv(s.k, s.unit)
        def boundary(z):
            val = e.op("mul.wide.u32", z, units, ty="u64")
            return e.mul(e.op("cvt.u32.u64", e.op("div.u64", val, s.split_k, ty="u64")), s.unit)
        begin = boundary(e.z)
        end = e.op("min.u32", boundary(e.add(e.z, 1)), k)
        e.param[dst] = e.addr(dst, e.z, s.planes * s.m * ldc)
    else:
        begin, end = 0, k
    rm, rn = t.bm // t.wm, t.bn // t.wn
    wm = e.mul(e.op("div.u32", e.warp, t.wn), rm)
    wn = e.mul(e.op("rem.u32", e.warp, t.wn), rn)
    ap, bp = pitch(a_bits, t.bk), pitch(q.bits, t.bk)
    abytes = t.bm * ap * 16
    bbytes = (stride - abytes) // s.planes
    a_rows, out_rows, valid_rows, cols, valid_cols = {}, {}, {}, {}, {}
    for i in range(0, rm, 8):
        r = e.add(e.add(wm, e.g), i)
        p = e.add(m0, r)
        valid_rows[i] = e.test("lt", r, count)
        a_rows[i] = out_rows[i] = p
        if expert:
            route = e.load(routes, p, "u32", valid_rows[i])
            if gather:
                a_rows[i] = e.op("div.u32", route, topk)
            else:
                out_rows[i] = route
    for j in range(0, rn, 8):
        for c in (j, j + 1):
            cols[c] = e.add(e.add(n0, wn), e.mad(e.t, 2, c))
            valid_cols[c] = e.test("lt", cols[c], n)

    def issue(tile_k, slot):
        base = e.mad(slot, stride, e.sm)
        for plane in range(-1, s.planes):
            a = plane == -1
            lane_layout = not a and q.weight_layout != "row"
            root, size, bits = (src, lda, a_bits) if a else (weight, ldb, q.bits)
            smbase = base if a else e.add(base, abytes + plane * bbytes)
            ptr = e.param[root] if a else e.addr(weight, plane, packed_size(s.n, s.k, q))
            vecs = (abytes if a else bbytes) // 16
            for first_v in range(0, vecs, t.threads):
                v = e.add(e.tid, first_v)
                skip = e.label("vec")
                if first_v + t.threads > vecs:
                    e.emit(f"@{e.test('ge', v, vecs)} bra {skip};")
                width = t.bk * bits // 16 if lane_layout else ap if a else bp
                row = e.op("div.u32", v, width)
                c = e.op("rem.u32", v, width)
                if lane_layout:
                    row = e.add(e.op("shr.u32", n0, 3), row)
                    valid = e.test("lt", row, ceildiv(s.n, 8))
                    byte = e.mad(c, 16, e.mul(tile_k, bits))
                    target = e.mad(v, 16, smbase)
                else:
                    target = e.swizzle(row, c, width, smbase)
                    valid = e.test("lt", row, count) if a else e.test("lt", e.add(n0, row), n)
                    row = e.add(m0 if a else n0, row)
                    if a and gather:
                        row = e.op("div.u32", e.load(routes, row, "u32", valid), topk)
                    start_byte = e.op("shr.u32", tile_k, 1) if bits == 4 else e.mul(tile_k, bits // 8)
                    byte = e.mad(c, 16, start_byte)
                    if width * 128 > t.bk * bits:
                        valid = e.both(valid, e.test("lt", c, ceildiv(t.bk * bits, 128)))
                p = e.addr(ptr, row, e.param["lda" if a else "ldb"])
                aligned = size % 16 == 0 and (lane_layout or t.bk * bits % 128 == 0)
                full_rows = s.m % t.bm == 0 if a else s.n % t.bn == 0
                full_k = s.k % t.bk == 0 and (lane_layout or width * 128 == t.bk * bits)
                if not expert and aligned and full_rows and full_k:
                    emit_copy(e, target, e.addr(p, byte))
                else:
                    _vector(e, target, p, size, byte, valid, e.param[root], aligned=aligned)
                if first_v + t.threads > vecs:
                    e.emit(skip + ":")
        e.emit("cp.async.commit_group;")

    # Accumulation spans ring boundaries. Reset only on promotion or scale boundaries.
    op = s.acc if s.acc != "f32" else s.dtype
    running, accum, sums = {}, {}, {}
    direct = q.weight == "dense" and not half
    for h in range(s.planes):
        for j in range(0, rn, 8):
            for i in range(0, rm, 16):
                key = h, j, i
                running[key] = e.regs(4, "f32", True)
                if direct:
                    accum[key] = running[key]
                else:
                    accum[key] = e.regs(2 if half else 4, "b32" if half or s.acc == "s32" else "f32", True)
                if q.affine and i not in sums:
                    sums[i] = e.regs(4, "b32" if s.acc == "s32" else "f32", True)

    def scale(base, row, valid, pos, group, dtype):
        size = 1 if dtype == "u8" else 4
        p = e.addr(base, row, ceildiv(s.k, group or s.k) * size)
        group_idx = e.op("div.u32", pos, group) if group else 0
        value = e.load(p, group_idx, dtype, valid)
        if dtype == "u8":
            e.emit(f"@{e.test('gt', value, 126)} trap;")
        else:
            e.emit(f"@{e.test('geu', e.op('abs.f32', value), '0f7F800000', 'f32')} trap;")
        return value

    def flush(pos, h, j, i, key):
        frag = accum[key]
        values = [v for p in frag for v in _unpack(e, p)] if half else frag
        for idx, (v, dst_reg) in enumerate(zip(values, running[key])):
            r, c = i + 8 * (idx // 2), j + idx % 2
            if s.acc == "s32":
                v = e.op("cvt.rn.f32.s32", v, ty="f32")
            if q.weight != "dense" and not b2:
                col = e.add(cols[c], h * s.n)
                factor = scale(weights[1], col, valid_cols[c], pos, q.w_group, "u8" if nv else "f32")
                if nv:
                    bits = e.op("cvt.u16.u32", e.op("shl.b32", factor, 7), ty="b16")
                    factor = e.op("mul.f32", e.op("cvt.f32.f16", bits), f32(128 if s.byte_mma else 256))
                if half:
                    factor = e.op("mul.f32", factor, f32(128 if q.bits == 8 else 8))
                if q.affine:
                    off = scale(weights[2], col, valid_cols[c], pos, q.w_group, "f32")
                    sx = sums[i][idx]
                    if s.acc == "s32":
                        sx = e.op("cvt.rn.f32.s32", sx, ty="f32")
                    v = e.op("fma.rn.f32", v, factor, e.op("mul.f32", sx, off))
                    factor = f32(1)
                if s.byte_mma:
                    a_scale = scale(sa, a_rows[r], valid_rows[r], pos, q.a_group, "f32")
                    factor = e.op("mul.f32", factor, a_scale)
                e.op("fma.rn.f32", v, factor, dst_reg, dst=dst_reg)
            else:
                e.op("add.rn.f32", dst_reg, v, dst=dst_reg)
        for reg in frag:
            e.emit(f"mov.b32 {reg}, 0;")

    step = 32 if s.byte_mma else 16
    def consume(tile_k, slot):
        base = e.mad(slot, stride, e.sm)
        for kk in range(0, t.bk, step):
            pos = e.add(tile_k, kk)
            done = e.label("tail")
            ragged = s.k % t.bk != 0
            if ragged:
                e.emit(f"@{e.test('ge', pos, end)} bra.uni {done};")
            a_frag = {}
            for i in range(0, rm, 16):
                r = e.add(e.add(wm, i), e.op("and.b32", e.lane, 15))
                v = e.add(e.op("shr.u32", e.lane, 4), kk * 2 // step)
                a_frag[i] = e.regs(4)
                emit_ldmatrix(e, a_frag[i], e.swizzle(r, v, ap, base))
                if q.affine:
                    one = e.op("mov.b32", {"f16": "0x3c003c00", "bf16": "0x3f803f80", "s32": "0x01010101"}[
                        "s32" if s.byte_mma else s.dtype])
                    emit_mma(e, "s32" if s.byte_mma else s.dtype, sums[i], a_frag[i], (one, one), sums[i])
            b_frag = {}
            for h in range(s.planes):
                bbase = e.add(base, abytes + h * bbytes)
                for j in range(0, rn, 8):
                    if q.weight == "dense":
                        b = e.regs(2)
                        r = e.add(e.add(wn, j), e.op("and.b32", e.lane, 7))
                        v = e.add(e.op("and.b32", e.op("shr.u32", e.lane, 3), 1), kk // 8)
                        emit_ldmatrix(e, b, e.swizzle(r, v, bp, bbase))
                    else:
                        r = e.add(e.add(wn, j), e.g)
                        b = _compressed_b(e, s, bbase, r, kk, bool(kk % 32))
                    b_frag[h, j] = b
            for part in range(2 if nv and s.byte_mma else 1):
                at = e.add(pos, part * 16)
                if part and ragged:
                    e.emit(f"@{e.test('ge', at, end)} bra.uni {done};")
                for (h, j), b in b_frag.items():
                    if nv and s.byte_mma:
                        zero = e.op("mov.b32", 0)
                        b = (zero, b[1]) if part else (b[0], zero)
                    if b2:
                        scales = [scale(weights[1], e.add(cols[c], h * s.n), valid_cols[c], at, 16, "u8")
                                  for c in (j, j + 1)]
                        sc = emit_e4m3_to_f16x2_div256(e, *scales)[0]
                        zero = e.op("mov.b32", 0)
                    for i, a in a_frag.items():
                        d = accum[h, j, i]
                        if b2:
                            temp = e.regs(2)
                            emit_mma(e, op, temp, a, b, (zero, zero))
                            for x, y in zip(d, temp):
                                e.op("fma.rn.f16x2", y, sc, x, dst=x)
                        else:
                            emit_mma(e, op, d, a, b, d)
                if not direct:
                    # Integer accumulators are drained before a worst-case signed-byte overflow.
                    intervals = [v for v in (q.a_group, 0 if b2 else q.w_group, 16 * s.k_promote) if v]
                    if s.acc == "s32":
                        intervals.append(131040)
                    next_k = e.add(at, 16 if nv else step)
                    flush_now = e.test("ge", next_k, end)
                    for group in intervals:
                        boundary = e.test("eq", e.op("rem.u32", next_k, group), 0)
                        flush_now = e.op("or.pred", flush_now, boundary, ty="pred")
                    skip = e.label("keep")
                    e.emit(f"@!{flush_now} bra.uni {skip};")
                    for key in accum:
                        flush(at, *key, key)
                    for frag in sums.values():
                        for reg in frag:
                            e.emit(f"mov.b32 {reg}, 0;")
                    e.emit(skip + ":")
            if ragged:
                e.emit(done + ":")

    # Peel the last wait for S=3. Never wait on an uncommitted or already retired group.
    issue(begin, 0)
    if t.stages == 3:
        ahead = e.add(begin, t.bk)
        e.emit(f"@{e.test('ge', ahead, end)} bra.uni prologue_done;")
        issue(ahead, 1)
        e.emit("prologue_done:")
    tile_k, slot = e.op("mov.u32", begin), e.op("mov.u32", 0)
    e.emit("stage_loop:")
    if t.stages == 3:
        e.emit(f"@{e.test('ge', e.add(tile_k, t.bk), end)} bra.uni drain;")
        e.emit("cp.async.wait_group 1;")
        e.emit("bra.uni ready;")
        e.emit("drain:")
    e.emit("cp.async.wait_group 0;")
    e.emit("ready:")
    e.emit("bar.sync 0;")
    ahead = e.add(tile_k, (t.stages - 1) * t.bk)
    e.emit(f"@{e.test('ge', ahead, end)} bra.uni consume;")
    issue(ahead, e.op("rem.u32", e.add(slot, t.stages - 1), t.stages))
    e.emit("consume:")
    consume(tile_k, slot)
    e.op("add.u32", tile_k, t.bk, dst=tile_k)
    e.op("rem.u32", e.add(slot, 1), t.stages, dst=slot)
    e.emit(f"@{e.test('lt', tile_k, end)} bra.uni stage_loop;")
    e.emit("bar.sync 0;")

    for i in range(0, rm, 8):
        factor = e.param.get("tensor_scale", f32(1))
        if b2:
            factor = e.op("mul.f32", factor, f32(256))
        if shift:
            factor = e.op("mul.f32", factor, e.load(sa, a_rows[i], pred=valid_rows[i]))
        for j in range(0, rn, 8):
            # Every lane owns a consecutive output pair. Only odd pitches need scalar stores.
            pairs = [[] for _ in range(s.planes if s.split_k > 1 else 1)]
            for c in (j, j + 1):
                idx = 2 * ((i // 8) % 2) + c % 2
                valid = e.both(valid_rows[i], valid_cols[c])
                values = [running[h, j, i // 16 * 16][idx] for h in range(s.planes)]
                if factor != f32(1):
                    values = [e.op("mul.f32", v, factor) for v in values]
                if s.split_k == 1:
                    values = [epilogue(e, s, values, out_rows[i], cols[c], valid, e.param["ldc"])]
                for pair, value in zip(pairs, values):
                    pair.append(value)
            dtype = "f32" if s.split_k > 1 else s.out
            for h, pair in enumerate(pairs):
                ptr = e.addr(dst, e.add(out_rows[i], h * s.m), e.param["ldc"])
                if s.n % 2:
                    for c, value in zip((j, j + 1), pair):
                        e.store(ptr, cols[c], value, dtype, e.both(valid_rows[i], valid_cols[c]))
                else:
                    valid = e.both(valid_rows[i], valid_cols[j])
                    if dtype == "f32":
                        e.emit(f"@{valid} st.global.v2.f32 [{e.addr(ptr, cols[j], 4)}], {braces(pair)};")
                    else:
                        packed = e.op(f"cvt.rn.{dtype}x2.f32", *reversed(pair), ty="b32")
                        e.emit(f"@{valid} st.global.b32 [{e.addr(ptr, cols[j], 2)}], {packed};")


def emit_gemm(spec: Gemm, *, target="sm_86"):
    module = Module(target, spec.acc)
    module.buffer("C", "out", spec.out, spec.m, spec.n)
    module.buffer("A", "in", spec.dtype, spec.m, spec.k)
    extra = add_epilogue(module, spec)
    if spec.split_k > 1:
        module.temp("partials", 4 * spec.split_k * spec.planes * spec.m * spec.n)
        _gemm(module, spec, "A", "partials", "B", "gemm")
        _reduce(module, spec, spec.split_k, extra)
    else:
        _gemm(module, spec, "A", "C", "B", "gemm", extra=extra)
    return module.finish()
