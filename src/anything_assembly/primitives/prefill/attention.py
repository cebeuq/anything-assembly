"""Causal FA2 with an optional CSR walker. No score matrix leaves the CTA."""

import math

from .pipeline import Module, emit_copy, emit_ldmatrix, emit_mma, f32
from .types import Attention, ceildiv


def validate_csr(row_ptr, col_idx, rows, blocks):
    """CSR selects Bc-sized blocks in strictly increasing order within each query tile."""
    if len(row_ptr) != rows + 1 or row_ptr[0] != 0:
        raise ValueError("wrong CSR shape")
    for lo, hi in zip(row_ptr, row_ptr[1:]):
        if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= len(col_idx):
            raise ValueError("invalid CSR offsets")
        last = -1
        for index in col_idx[lo:hi]:
            if type(index) is not int or not last < index < blocks:
                raise ValueError("invalid or duplicate key block")
            last = index


def emit_attention(spec: Attention, *, target="sm_86"):
    """Q,K,V are head-major. O is [batch,query,head,d]. Empty rows return zero and LSE=-inf.

    Packed mode maps eight heads of the same KV head and eight tokens to one CTA.
    CSR has one row per (batch, head group, query tile), shared by its packed heads.
    """
    s = spec
    mod = Module(target, "f32")
    pack = 8 if s.pack_gqa else 1
    br, bc = 64 // pack, 64 if s.d == 64 else 32
    nq, nh, d = ceildiv(s.q_len, br), s.hq // pack, s.d
    pv = d // 8
    stage = bc * d * 4
    qbytes = 64 * d * 2 if d == 256 else 0
    mod.buffer("O", "out", s.dtype, s.batch, s.q_len, s.hq, d)
    mod.buffer("Q", "in", s.dtype, s.batch, s.hq, s.q_len, d)
    for name in ("K", "V"):
        mod.buffer(name, "in", s.dtype, s.batch, s.hkv, s.kv_len, d)
    params = ["O", "Q", "K", "V"]
    if s.ragged:
        for name in ("lengths_q", "lengths_kv", "q_start"):
            mod.buffer(name, "in", "u32", s.batch)
            params.append(name)
    if s.sparse:
        mod.buffer("row_ptr", "in", "u32", s.batch * nh * nq + 1)
        mod.buffer("col_idx", "in", "u32", s.nnz_capacity)
        params += ["row_ptr", "col_idx"]
    if s.return_lse:
        mod.buffer("LSE", "out", "f32", s.batch, s.hq, s.q_len)
        params.append("LSE")
    params.append(("scale", "f32", 1 / math.sqrt(d)))
    e = mod.kernel("flash_attn", params, (nq, nh, s.batch), 128, 2 * stage + qbytes, 240)
    neg_inf = "0fFF800000"
    qbase = e.add(e.sm, 2 * stage) if qbytes else e.sm
    q0, h0 = e.mul(e.x, br), e.mul(e.y, pack)
    kh = e.op("div.u32", h0, s.hq // s.hkv)
    kv_start = e.mul(e.mad(e.z, s.hkv, kh), s.kv_len)
    if s.ragged:
        qlen, kvlen, start = (e.load(name, e.z, "u32") for name in ("lengths_q", "lengths_kv", "q_start"))
        for size, cap in ((qlen, s.q_len), (kvlen, s.kv_len)):
            e.emit(f"@{e.test('gt', size, cap)} trap;")
        origin = e.op("cvt.u64.u32", start, ty="u64")
    else:
        qlen, kvlen = s.q_len, s.kv_len
        origin = e.op("mov.s64", kvlen - qlen, ty="u64")

    def query(r):
        if pack == 1:
            return e.add(q0, r), h0
        return e.add(q0, e.op("shr.u32", r, 3)), e.add(h0, e.op("and.b32", r, 7))

    def copy_row(name, row_idx, local, vec, pred, base):
        row = e.addr(name, row_idx, d * 2)
        p = e.op("selp.u64", e.addr(row, vec, 16), e.param[name], pred, ty="u64")
        addr = e.swizzle(local, vec, pv, base)
        emit_copy(e, addr, p, e.op("selp.u32", 16, 0, pred))

    for first in range(0, 64 * pv, 128):
        v = e.add(e.tid, first)
        r, c = e.op("div.u32", v, pv), e.op("rem.u32", v, pv)
        qi, head = query(r)
        index = e.mad(e.mad(e.z, s.hq, head), s.q_len, qi)
        copy_row("Q", index, r, c, e.test("lt", qi, qlen), qbase)
    e.emit("cp.async.commit_group;")
    e.emit("cp.async.wait_group 0;")
    e.emit("bar.sync 0;")
    qrow = e.mad(e.warp, 16, e.op("and.b32", e.lane, 15))
    vbit = e.op("shr.u32", e.lane, 4)

    def qfrag(k):
        a = e.regs(4)
        emit_ldmatrix(e, a, e.swizzle(qrow, e.add(vbit, k // 8), pv, qbase))
        return a

    if not qbytes:
        qregs = [qfrag(k) for k in range(0, d, 16)]
        e.emit("bar.sync 0;")
    valid_q, coords, positions = [], [], []
    for i in (0, 8):
        qi, head = query(e.add(e.mad(e.warp, 16, e.g), i))
        valid_q.append(e.test("lt", qi, qlen))
        coords.append((qi, head))
        positions.append(e.op("add.s64", origin, e.op("cvt.u64.u32", qi, ty="u64"), ty="u64"))
    scale = e.op("mul.f32", e.param["scale"], f32(math.log2(math.e)))
    maximum = [e.op("mov.f32", neg_inf) for _ in range(2)]
    denom = [e.op("mov.f32", f32(0)) for _ in range(2)]
    out = [e.regs(4, "f32", True) for _ in range(d // 8)]
    blocks = e.op("div.u32", e.add(kvlen, bc - 1), bc)
    if s.sparse:
        csr = e.mad(e.mad(e.z, nh, e.y), nq, e.x)
        first = e.load("row_ptr", csr, "u32")
        last = e.load("row_ptr", e.add(csr, 1), "u32")
        e.emit(f"@{e.test('gt', first, last)} trap;")
        e.emit(f"@{e.test('gt', last, s.nnz_capacity)} trap;")
        bad_origin = e.both(e.test("eq", csr, 0), e.test("ne", first, 0))
        e.emit(f"@{bad_origin} trap;")
    else:
        first, last = 0, blocks
        if s.causal:
            end = e.op("min.u32", e.add(q0, br), qlen)
            stop = e.op("add.s64", origin, e.op("cvt.u64.u32", end, ty="u64"), ty="u64")
            stop = e.op("max.s64", stop, 0, ty="u64")
            stop = e.op("min.u64", stop, e.op("cvt.u64.u32", kvlen, ty="u64"), ty="u64")
            last = e.op("div.u32", e.add(e.op("cvt.u32.u64", stop), bc - 1), bc)
    cursor = e.op("mov.u32", first)
    e.emit(f"@{e.test('ge', cursor, last)} bra.uni normalize;")

    def block_id():
        if not s.sparse:
            return e.op("mov.u32", cursor)
        block = e.load("col_idx", cursor, "u32")
        e.emit(f"@{e.test('ge', block, blocks)} trap;")
        return block

    def issue(block, base):
        for first in range(0, bc * pv, 128):
            v = e.add(e.tid, first)
            r, c = e.op("div.u32", v, pv), e.op("rem.u32", v, pv)
            key = e.mad(block, bc, r)
            valid = e.test("lt", key, kvlen)
            row = e.add(kv_start, key)
            copy_row("K", row, r, c, valid, base)
            copy_row("V", row, r, c, valid, e.add(base, stage // 2))
        e.emit("cp.async.commit_group;")

    current = block_id()
    slot = e.op("mov.u32", 0)
    issue(current, e.sm)
    e.emit("block_loop:")
    e.emit("cp.async.wait_group 0;")
    e.emit("bar.sync 0;")
    kbase = e.mad(slot, stage, e.sm)
    key0 = e.mul(current, bc)
    e.op("add.u32", cursor, 1, dst=cursor)
    e.op("xor.b32", slot, 1, dst=slot)
    more = e.test("lt", cursor, last)
    e.emit(f"@!{more} bra.uni score;")
    following = block_id()
    if s.sparse:
        e.emit(f"@{e.test('le', following, current)} trap;")
    e.op("mov.u32", following, dst=current)
    issue(current, e.mad(slot, stage, e.sm))
    e.emit("score:")
    scores = [e.regs(4, "f32", True) for _ in range(bc // 8)]
    for k in range(0, d, 16):
        a = qfrag(k) if qbytes else qregs[k // 16]
        for j in range(0, bc, 16):
            b = e.regs(4)
            r = e.add(e.mad(vbit, 8, e.op("and.b32", e.lane, 7)), j)
            v = e.add(e.op("and.b32", e.op("shr.u32", e.lane, 3), 1), k // 8)
            emit_ldmatrix(e, b, e.swizzle(r, v, pv, kbase))
            for i in range(2):
                acc = scores[j // 8 + i]
                emit_mma(e, s.dtype, acc, a, b[2*i:2*i+2], acc)
    for i in range(2):
        row_max = maximum[i]
        for j, frag in enumerate(scores):
            for c in range(2):
                key = e.add(key0, e.mad(e.t, 2, 8*j+c))
                valid = e.both(valid_q[i], e.test("lt", key, kvlen))
                if s.causal:
                    valid = e.both(valid, e.test("le", e.op("cvt.u64.u32", key, ty="u64"), positions[i], "s64"))
                v = frag[2*i+c]
                e.op("selp.f32", e.op("mul.f32", v, scale), neg_inf, valid, dst=v)
                row_max = e.op("max.f32", row_max, v)
        new = e.reduce(row_max, "max", 4)
        anchor = e.op("selp.f32", new, f32(0), e.test("gt", new, neg_inf, "f32"))
        alpha = e.op("ex2.approx.ftz.f32", e.op("sub.f32", maximum[i], anchor))
        e.op("mov.f32", new, dst=maximum[i])
        total = f32(0)
        for frag in scores:
            for v in frag[2*i:2*i+2]:
                e.op("ex2.approx.ftz.f32", e.op("sub.f32", v, anchor), dst=v)
                total = e.op("add.f32", total, v)
        total = e.reduce(total, width=4)
        e.op("fma.rn.f32", denom[i], alpha, total, dst=denom[i])
        for acc in out:
            for v in acc[2*i:2*i+2]:
                e.op("mul.f32", alpha, v, dst=v)
    vbase = e.add(kbase, stage // 2)
    for j in range(0, bc, 16):
        p = tuple(e.op(f"cvt.rn.{s.dtype}x2.f32", frag[i+1], frag[i], ty="b32")
                  for frag in scores[j//8:j//8+2] for i in (0, 2))
        r = e.add(e.op("and.b32", e.lane, 15), j)
        for dp in range(0, d, 16):
            vf = e.regs(4)
            emit_ldmatrix(e, vf, e.swizzle(r, e.add(vbit, dp // 8), pv, vbase), trans=True)
            for i in range(2):
                acc = out[dp // 8 + i]
                emit_mma(e, s.dtype, acc, p, vf[2*i:2*i+2], acc)
    e.emit(f"@{more} bra.uni block_loop;")
    e.emit("normalize:")
    for i, (qi, head) in enumerate(coords):
        valid = e.test("lt", qi, s.q_len)
        present = e.test("gt", denom[i], f32(0), "f32")
        safe = e.op("selp.f32", denom[i], f32(1), present)
        inv = e.op("div.rn.f32", f32(1), safe)
        if s.return_lse:
            lse = e.op("mul.f32", e.op("add.f32", maximum[i], e.op("lg2.approx.f32", safe)), f32(math.log(2)))
            index = e.mad(e.mad(e.z, s.hq, head), s.q_len, qi)
            e.store("LSE", index, lse, pred=e.both(valid, e.test("eq", e.t, 0)))
        index = e.mad(e.mad(e.z, s.q_len, qi), s.hq, head)
        ptr = e.addr("O", index, d * 2)
        for j, acc in enumerate(out):
            vals = [e.op("mul.f32", v, inv) for v in acc[2*i:2*i+2]]
            pair = e.op(f"cvt.rn.{s.dtype}x2.f32", vals[1], vals[0], ty="b32")
            e.store(ptr, e.add(e.t, j * 4), pair, "b32", valid)
    return mod.finish()
