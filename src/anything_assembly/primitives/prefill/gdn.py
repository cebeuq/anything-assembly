"""Chunk-parallel gated DeltaNet. The state owner walks chunks in time order.

Inputs and Y are [batch,time,head,channel]. S is in/out [batch,Hv,Dk,Dv].
Prepared gates are log decay and beta. Raw gates use A_log and dt_bias.
A positive conv_width selects depthwise causal convolution followed by SiLU.
All workspaces use [batch,Hv,chunk,C,...], padded by zero through the tail.
"""

import math

from .pipeline import Module, emit_mma, f32
from .types import Gdn, ceildiv, positive


def _exp(e, x):
    return e.op("ex2.approx.f32", e.op("mul.f32", x, f32(math.log2(math.e))))


def _softplus(e, x):
    u = _exp(e, e.op("neg.f32", e.op("abs.f32", x)))
    lg = e.op("lg2.approx.f32", e.op("add.f32", f32(1), u))
    large = e.op("mul.f32", lg, f32(math.log(2)))
    t = e.op("fma.rn.f32", u, f32(1/3), f32(-.5))
    small = e.op("fma.rn.f32", e.op("mul.f32", u, u), t, u)
    corr = e.op("selp.f32", small, large, e.test("lt", u, f32(2**-8), "f32"))
    return e.op("add.f32", e.op("max.f32", x, f32(0)), corr)


def _gates(mod, s, chunks):
    c = s.chunk
    count = s.batch * s.hv * chunks
    for name in ("log_d", "beta", "d", "suffix", "prefix"):
        mod.temp(name, 4 * count * c)
    params = ["log_d", "beta", "d", "suffix", "prefix", "gate_a", "gate_b"]
    for name in ("gate_a", "gate_b"):
        mod.buffer(name, "in", "f32", s.batch, s.length, s.hv)
    if s.gate_mode == "raw":
        for name in ("A_log", "dt_bias"):
            mod.buffer(name, "weight", "f32", s.hv)
            params.append(name)
    e = mod.kernel("gdn_gates", params, (count, 1, 1), c, 4 * c + 8, 48)
    bh, ch = e.op("div.u32", e.x, chunks), e.op("rem.u32", e.x, chunks)
    b, h = e.op("div.u32", bh, s.hv), e.op("rem.u32", bh, s.hv)
    time = e.mad(ch, c, e.tid)
    valid = e.test("lt", time, s.length)
    row = e.mad(e.mad(b, s.length, time), s.hv, h)
    a, beta = (e.load(name, row, pred=valid) for name in ("gate_a", "gate_b"))
    if s.gate_mode == "raw":
        x = e.op("add.f32", a, e.load("dt_bias", h))
        a = e.op("mul.f32", e.op("neg.f32", _exp(e, e.load("A_log", h))), _softplus(e, x))
        beta = e.sigmoid(beta)
    a = e.op("selp.f32", a, f32(0), valid)
    beta = e.op("selp.f32", beta, f32(0), valid)
    e.emit(f"@{e.test('gtu', a, f32(0), 'f32')} trap;")
    pos = e.mad(e.x, c, e.tid)
    e.store("log_d", pos, a)
    e.store("beta", pos, beta)
    # Scan forward inclusive and backwards exclusive so long decays never need division.
    e.emit(f"st.shared.f32 [{e.mad(e.tid, 4, e.sm)}], {a};")
    e.emit("bar.sync 0;")
    reverse = e.op("sub.s32", c, e.tid)
    rev = e.op("mov.f32", f32(0))
    e.op("ld.shared.f32", f"[{e.mad(reverse, 4, e.sm)}]", dst=rev, pred=e.test("lt", reverse, c))
    for i, val in enumerate((a, rev)):
        for delta in (1, 2, 4, 8, 16):
            other = e.op("shfl.sync.up.b32", val, delta, 0, "0xffffffff", ty="f32")
            val = e.op("selp.f32", e.op("add.f32", val, other), val, e.test("ge", e.lane, delta))
        if c == 64:
            addr = e.add(e.sm, 4 * (c + i))
            e.emit(f"@{e.test('eq', e.tid, 31)} st.shared.f32 [{addr}], {val};")
            e.emit("bar.sync 0;")
            carry = e.op("ld.shared.f32", f"[{addr}]")
            val = e.op("selp.f32", e.op("add.f32", carry, val), val, e.test("eq", e.warp, 1))
        if i == 0:
            e.store("prefix", pos, val)
            e.store("d", pos, _exp(e, val))
        else:
            out = e.mad(e.x, c, e.op("sub.u32", c - 1, e.tid))
            e.store("suffix", out, _exp(e, val))


def _prepare(mod, s, chunks, name, heads, width, padded):
    c, f = s.chunk, s.conv_width
    rows = s.batch * s.hv * chunks * c
    mod.buffer(name, "in", s.dtype, s.batch, s.length, heads, width)
    dst = name + "n"
    mod.temp(dst, 4 * rows * padded)
    params = [dst, name]
    if name != "V":
        scaled, factor = ("Qd", "d") if name == "Q" else ("Kt", "suffix")
        mod.temp(scaled, 4 * rows * padded)
        params += [scaled, factor]
    filt, bias = name + "_filter", name + "_bias"
    hist, tail = name + "_history", name + "_tail"
    if f:
        mod.buffer(filt, "weight", "f32", heads, width, f)
        mod.buffer(bias, "weight", "f32", heads, width)
        params.extend((filt, bias))
        if f > 1:
            for buf, role in ((hist, "in"), (tail, "out")):
                mod.buffer(buf, role, s.dtype, s.batch, f - 1, heads, width)
            params.append(hist)
            # History is immutable for the entire prepare pass, even for prompts shorter than F-1.
            n = s.batch * (f - 1) * heads * width
            e = mod.kernel("gdn_history_" + name, [tail, hist, name], (ceildiv(n, 128), 1, 1), 128, limit=32)
            ix = e.mad(e.x, 128, e.tid)
            e.emit(f"@{e.test('ge', ix, n)} ret;")
            b = e.op("div.u32", ix, (f - 1) * heads * width)
            j = e.op("rem.u32", ix, (f - 1) * heads * width)
            from_hist = e.test("lt", e.add(j, s.length * heads * width), (f - 1) * heads * width)
            old = e.load(hist, e.add(ix, s.length * heads * width), s.dtype, from_hist)
            idx = e.mad(b, s.length * heads * width, e.add(j, (s.length - f + 1) * heads * width))
            new = e.load(name, idx, s.dtype, "!" + from_hist)
            e.store(tail, ix, e.op("selp.f32", old, new, from_hist), s.dtype)
    e = mod.kernel("gdn_prepare_" + name, params, (rows, 1, 1), 32, limit=64)
    bh = e.op("div.u32", e.x, chunks * c)
    time = e.op("rem.u32", e.x, chunks * c)
    batch = e.op("div.u32", bh, s.hv)
    head = e.op("div.u32", e.op("rem.u32", bh, s.hv), s.hv // heads)
    channel = e.mad(head, width, e.lane)
    valid = e.test("lt", time, s.length)
    squares = f32(0)
    vals = []
    for start in range(0, padded, 32):
        ch = e.add(channel, start)
        alive = e.both(valid, e.test("lt", e.add(e.lane, start), width))
        v = e.load(bias, ch, pred=alive) if f else f32(0)
        for j in range(f or 1):
            at = e.add(time, j - f + 1) if f else time
            inside = e.test("lt", at, s.length)
            index = e.mad(e.mad(batch, s.length, at), heads * width, ch)
            x = e.load(name, index, s.dtype, e.both(inside, alive))
            if j < f - 1:
                idx = e.mad(e.mad(batch, f - 1, e.add(time, j)), heads * width, ch)
                past = e.load(hist, idx, s.dtype, e.both(alive, e.test("lt", time, f - j - 1)))
                x = e.op("selp.f32", x, past, inside)
            if f:
                weight = e.load(filt, e.mad(ch, f, j), pred=alive)
                v = e.op("fma.rn.f32", x, weight, v)
            else:
                v = x
        if f:
            v = e.op("mul.f32", v, e.sigmoid(v))
        vals.append(v)
        if name != "V":
            squares = e.op("fma.rn.f32", v, v, squares)
    if name != "V":
        norm = e.op("sqrt.rn.f32", e.op("add.f32", e.reduce(squares), f32(1e-6)))
        inv = e.op("div.rn.f32", f32(1 / math.sqrt(width) if name == "Q" else 1), norm)
        decay = e.load(factor, e.x)
    for j, v in enumerate(vals):
        col = e.add(e.lane, j * 32)
        keep = e.test("lt", col, padded)
        idx = e.mad(e.x, padded, col)
        if name != "V":
            v = e.op("mul.f32", v, inv)
            e.store(scaled, idx, e.op("mul.f32", v, decay), pred=keep)
        e.store(dst, idx, v, pred=keep)


def _product(e, mode, length, left, right, initial=None):
    """One m16n8 product. left(i,k), right(k,j) return FP32 scalars."""
    out = initial or e.regs(4, "f32", True)
    k = e.op("mov.u32", 0)
    loop = e.label("dot")
    e.emit(loop + ":")
    if mode == "fp32":
        a = [left(e.add(e.g, i), k) for i in (0, 8)]
        b = [right(k, e.mad(e.t, 2, j)) for j in (0, 1)]
        for i, val in enumerate(out):
            e.op("fma.rn.f32", a[i // 2], b[i % 2], val, dst=val)
        step = 1
    else:
        def planes(x, y):
            hi = e.op("cvt.rn.bf16x2.f32", y, x, ty="b32")
            if mode == "tc":
                return (hi,)
            residual = []
            for v in (x, y):
                h = e.op("cvt.rn.bf16.f32", v, ty="b16")
                residual.append(e.op("sub.f32", v, e.op("cvt.f32.bf16", h)))
            lo = e.op("cvt.rn.bf16x2.f32", *reversed(residual), ty="b32")
            return hi, lo

        a, b = [], []
        for shift in (0, 8):
            pos = e.add(k, e.mad(e.t, 2, shift))
            for row in (e.g, e.add(e.g, 8)):
                a.append(planes(left(row, pos), left(row, e.add(pos, 1))))
            b.append(planes(right(pos, e.g), right(e.add(pos, 1), e.g)))
        for lhs in zip(*a):
            for rhs in zip(*b):
                emit_mma(e, "bf16", out, lhs, rhs, out)
        step = 16
    e.op("add.u32", k, step, dst=k)
    e.emit(f"@{e.test('lt', k, length)} bra {loop};")
    return out


def _gram(mod, s, chunks, dk):
    c = s.chunk
    count = s.batch * s.hv * chunks
    for name in ("L", "A"):
        mod.temp(name, count * c * c * 4)
    e = mod.kernel("gdn_gram", ["L", "A", "Qn", "Kn", "beta", "prefix", "log_d"],
                   (count, c // 8, 1), c * 2, limit=112)
    start = e.mul(e.x, c)
    rows = e.mad(e.warp, 16, start)
    cols = e.mad(e.y, 8, start)

    def left(name):
        return lambda i, k: e.load(name, e.mad(e.add(rows, i), dk, k))

    def key(k, j):
        return e.load("Kn", e.mad(e.add(cols, j), dk, k))

    kk = _product(e, s.math_mode, dk, left("Kn"), key)
    qk = _product(e, s.math_mode, dk, left("Qn"), key)
    for r in range(4):
        i = e.add(rows, e.add(e.g, (r // 2) * 8))
        j = e.add(cols, e.mad(e.t, 2, r % 2))
        idx = e.mad(i, c, e.op("sub.u32", j, start))
        causal, strict = e.test("ge", i, j), e.test("gt", i, j)
        gi, gj = e.load("prefix", i), e.load("prefix", j)
        diff = e.op("sub.f32", gi, gj)
        # Avoid infinity minus infinity and cancellation after very large negative gates.
        fallback = e.both(causal, e.test("lt", gi, f32(-256), "f32"))
        label = e.label("segment")
        e.emit(f"@!{fallback} bra {label}_done;")
        e.op("mov.f32", f32(0), dst=diff)
        t = e.op("mov.u32", i)
        e.emit(label + ":")
        e.emit(f"@{e.test('le', t, j)} bra {label}_done;")
        e.op("add.f32", diff, e.load("log_d", t), dst=diff)
        e.op("sub.u32", t, 1, dst=t)
        e.emit(f"bra {label};")
        e.emit(label + "_done:")
        decay = _exp(e, e.op("selp.f32", diff, f32(0), causal))
        l = e.op("mul.f32", kk[r], e.op("mul.f32", e.load("beta", i), decay))
        a = e.op("mul.f32", qk[r], decay)
        e.store("L", idx, e.op("selp.f32", l, f32(0), strict))
        e.store("A", idx, e.op("selp.f32", a, f32(0), causal))


def _solve(mod, s, chunks, dk, dv):
    """Forward substitution for both right hand sides, one thread per column."""
    c = s.chunk
    count = s.batch * s.hv * chunks
    mod.temp("W", count * c * dk * 4)
    mod.temp("U", count * c * dv * 4)
    e = mod.kernel("gdn_solve", ["W", "U", "L", "Kn", "Vn", "d", "beta"],
                   (count, ceildiv(dk + dv, 128), 1), 128, 4 * c * (c + 1), 152)
    for i in range(0, c * c, 128):
        p = e.add(e.tid, i)
        addr = e.mad(e.add(p, e.op("div.u32", p, c)), 4, e.sm)
        x = e.load("L", e.mad(e.x, c*c, p))
        e.emit(f"st.shared.f32 [{addr}], {x};")
    e.emit("bar.sync 0;")
    col = e.mad(e.y, 128, e.tid)
    e.emit(f"@{e.test('ge', col, dk + dv)} ret;")
    is_k = e.test("lt", col, dk)
    j = e.op("selp.u32", col, e.op("sub.u32", col, dk), is_k)
    width = e.op("selp.u32", dk, dv, is_k)
    src = e.op("selp.u64", e.param["Kn"], e.param["Vn"], is_k, ty="u64")
    dst = e.op("selp.u64", e.param["W"], e.param["U"], is_k, ty="u64")
    prior = []
    for i in range(c):
        row = e.mad(e.x, c, i)
        idx = e.mad(row, width, j)
        value = e.op("mul.f32", e.load(src, idx), e.load("beta", row))
        e.op("mul.f32", value, e.load("d", row), dst=value, pred=is_k)
        for j0, x in enumerate(prior):
            l = e.op("ld.shared.f32", f"[{e.sm}+{4 * (i * (c + 1) + j0)}]")
            e.op("fma.rn.f32", e.op("neg.f32", l), x, value, dst=value)
        prior.append(value)
        e.store(dst, idx, value)


def _carry(mod, s, chunks, dk, dv):
    """One persistent CTA per (batch, value head, eight V columns)."""
    c = s.chunk
    warps = c // 16
    result = "Yraw" if s.post_gate else "Y"
    if s.post_gate:
        mod.temp(result, 4 * s.batch * s.length * s.hv * s.dv)
    e = mod.kernel("gdn_carry", [result, "S", "W", "U", "Qd", "Kt", "A", "d"],
                   (s.batch * s.hv, ceildiv(s.dv, 8), 1), 32 * warps, 4 * 8 * (dk + c), 180)
    batch, head = e.op("div.u32", e.x, s.hv), e.op("rem.u32", e.x, s.hv)
    col0 = e.mul(e.y, 8)
    state_base = e.addr("S", e.x, 4 * s.dk * s.dv)
    err_base = e.add(e.sm, 32 * dk)
    rows = e.mul(e.warp, 16)
    cols = [e.mad(e.t, 2, j) for j in range(2)]
    stripe = [e.add(col0, j) for j in cols]

    def coords(offset):
        return [(e.add(rows, e.add(e.g, offset + i // 2 * 8)), cols[i % 2]) for i in range(4)]

    def shared(base):
        return lambda k, j: e.op("ld.shared.f32", f"[{e.mad(e.mad(k, 8, j), 4, base)}]")

    def publish(base, xy, values, limit):
        for (r, j), val in zip(xy, values):
            addr = e.mad(e.mad(r, 8, j), 4, base)
            e.emit(f"@{e.test('lt', r, limit)} st.shared.f32 [{addr}], {val};")

    states = []
    for offset in range(0, dk, c):
        xy = coords(offset)
        regs, indices = [], []
        for i, (r, _) in enumerate(xy):
            j = stripe[i % 2]
            valid = e.both(e.test("lt", r, s.dk), e.test("lt", j, s.dv))
            index = e.mad(r, s.dv, j)
            regs.append(e.load(state_base, index, pred=valid))
            indices.append((index, valid))
        states.append((offset, xy, regs, indices))
    ch = e.op("mov.u32", 0)
    e.emit("chunk:")
    start = e.mul(e.mad(e.x, chunks, ch), c)
    for _, xy, regs, _ in states:
        publish(e.sm, xy, regs, dk)
    e.emit("bar.sync 0;")
    token0 = e.add(start, rows)

    def matrix(name, width):
        return lambda i, k: e.load(name, e.mad(e.add(token0, i), width, k))

    ws = _product(e, s.math_mode, dk, matrix("W", dk), shared(e.sm))
    direct = _product(e, s.math_mode, dk, matrix("Qd", dk), shared(e.sm))
    err, xy = [], coords(0)
    for i, (r, _) in enumerate(xy):
        u = e.load("U", e.mad(e.add(start, r), dv, stripe[i % 2]))
        err.append(e.op("sub.rn.f32", u, ws[i]))
    publish(err_base, xy, err, c)
    e.emit("bar.sync 0;")
    _product(e, s.math_mode, c, matrix("A", c), shared(err_base), direct)
    for i, (r, _) in enumerate(xy):
        time = e.mad(ch, c, r)
        j = stripe[i % 2]
        valid = e.both(e.test("lt", time, s.length), e.test("lt", j, s.dv))
        row = e.mad(e.mad(batch, s.length, time), s.hv, head)
        e.store(result, e.mad(row, s.dv, j), direct[i], "f32" if s.post_gate else s.dtype, valid)
    decay = e.load("d", e.add(start, c - 1))
    for offset, _, regs, _ in states:
        for v in regs:
            e.op("mul.f32", v, decay, dst=v)

        def kt(i, k):
            r = e.add(e.add(rows, offset), i)
            return e.load("Kt", e.mad(e.add(start, k), dk, r), pred=e.test("lt", r, dk))

        _product(e, s.math_mode, c, kt, shared(err_base), regs)
    e.emit("bar.sync 0;")
    e.op("add.u32", ch, 1, dst=ch)
    e.emit(f"@{e.test('lt', ch, chunks)} bra.uni chunk;")
    for _, _, regs, indices in states:
        for v, (index, valid) in zip(regs, indices):
            e.store(state_base, index, v, pred=valid)


def _post_gate(mod, s):
    mod.buffer("Z", "in", s.dtype, s.batch, s.length, s.hv, s.dv)
    mod.buffer("norm", "weight", "f32", s.hv, s.dv)
    e = mod.kernel("gdn_post_gate", ["Y", "Yraw", "Z", "norm"],
                   (s.batch * s.length * s.hv, 1, 1), 32, limit=64)
    square = f32(0)
    values = []
    for j in range(0, s.dv, 32):
        col = e.add(e.lane, j)
        idx = e.mad(e.x, s.dv, col)
        valid = e.test("lt", col, s.dv)
        y = e.load("Yraw", idx, pred=valid)
        square = e.op("fma.rn.f32", y, y, square)
        values.append((y, col, idx, valid))
    mean = e.op("fma.rn.f32", e.reduce(square), f32(1/s.dv), f32(1e-6))
    inv = e.op("div.rn.f32", f32(1), e.op("sqrt.rn.f32", mean))
    for y, col, idx, valid in values:
        z = e.load("Z", idx, s.dtype, valid)
        w = e.load("norm", e.mad(e.op("rem.u32", e.x, s.hv), s.dv, col), pred=valid)
        norm = e.op("mul.f32", e.op("mul.f32", y, inv), w)
        e.store("Y", idx, e.op("mul.f32", norm, e.op("mul.f32", z, e.sigmoid(z))), s.dtype, valid)


def emit_gdn(spec: Gdn, *, target="sm_86"):
    s = spec
    chunks = ceildiv(s.length, s.chunk)
    dk, dv = ceildiv(s.dk, 16) * 16, ceildiv(s.dv, 8) * 8
    positive(s.batch * s.hv * chunks * s.chunk * max(dk, dv), limit=2**30 - 1)
    mod = Module(target, s.math_mode)
    mod.buffer("Y", "out", s.dtype, s.batch, s.length, s.hv, s.dv)
    mod.buffer("S", "state", "f32", s.batch, s.hv, s.dk, s.dv)
    _gates(mod, s, chunks)
    _prepare(mod, s, chunks, "Q", s.hq, s.dk, dk)
    _prepare(mod, s, chunks, "K", s.hk, s.dk, dk)
    _prepare(mod, s, chunks, "V", s.hv, s.dv, dv)
    _gram(mod, s, chunks, dk)
    _solve(mod, s, chunks, dk, dv)
    _carry(mod, s, chunks, dk, dv)
    if s.post_gate:
        _post_gate(mod, s)
    return mod.finish()
