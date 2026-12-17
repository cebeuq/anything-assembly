"""Stable expert grouping, table-driven gate/up and down, ordered route combination."""

from dataclasses import replace

from .dense import _gemm
from .pipeline import Module, f32
from .types import Moe, ceildiv, positive


def route_table(ids, experts, bm):
    """CPU model of stable counting sort and 16-byte expert tile descriptors."""
    positive(experts)
    if bm not in (16, 32, 64):
        raise ValueError("unsupported expert tile")
    buckets = [[] for _ in range(experts)]
    for r, expert in enumerate(ids):
        if type(expert) is not int or not 0 <= expert < experts:
            raise ValueError("invalid expert id")
        buckets[expert].append(r)
    ordered, inverse, table = [], [0] * len(ids), []
    for eid, routes in enumerate(buckets):
        for first in range(0, len(routes), bm):
            table.append((eid, len(ordered) + first, min(bm, len(routes) - first), first))
        for r in routes:
            inverse[r] = len(ordered)
            ordered.append(r)
    return ordered, inverse, table


def _hist(module, length, experts, chunks):
    module.temp("local_rank", length * 4)
    module.temp("counts", chunks * experts * 4)
    e = module.kernel("moe_hist", ["local_rank", "counts", "ids", "weight", "error"],
                      (chunks, 1, 1), 256, 8 * 129 * 4, 48)
    r = e.mad(e.x, 256, e.tid)
    live = e.test("lt", r, length)
    expert = e.load("ids", r, "u32", live)
    finite = e.test("lt", e.op("abs.f32", e.load("weight", r, pred=live)), "0f7F800000", "f32")
    valid = e.both(e.test("lt", expert, experts), finite)
    e.store("error", r, e.op("selp.u32", 0, 1, valid), "u32", live)
    # Keep a defined slot even for bad metadata. Callers must check error before using Y.
    expert = e.op("selp.u32", expert, 0, valid)
    expert = e.op("selp.u32", expert, "0xffffffff", live)
    peers = e.op("match.any.sync.b32", expert, "0xffffffff")
    rank = e.op("popc.b32", e.op("and.b32", peers, e.op("mov.u32", "%lanemask_lt")))
    size = e.op("popc.b32", peers)
    panel = e.op("mov.u32", 0)
    e.emit("panel:")
    for i in range(4):
        ix = e.add(e.tid, i * 256)
        addr = e.mad(e.add(ix, e.op("shr.u32", ix, 7)), 4, e.sm)
        e.emit(f"st.shared.u32 [{addr}], 0;")
    e.emit("bar.sync 0;")
    col = e.op("sub.u32", expert, panel)
    inside = e.test("lt", col, 128)
    ptr = e.mad(e.mad(e.warp, 129, col), 4, e.sm)
    first = e.both(inside, e.test("eq", rank, 0))
    e.emit(f"@{first} st.shared.u32 [{ptr}], {size};")
    e.emit("bar.sync 0;")
    eid = e.add(panel, e.tid)
    active = e.both(e.test("lt", e.tid, 128), e.test("lt", eid, experts))
    e.emit(f"@!{active} bra scanned;")
    running = e.op("mov.u32", 0)
    addr = e.mad(e.tid, 4, e.sm)
    for w in range(8):
        x = e.op("ld.shared.u32", f"[{addr}+{w * 516}]")
        e.emit(f"st.shared.u32 [{addr}+{w * 516}], {running};")
        running = e.add(running, x)
    e.store("counts", e.mad(eid, chunks, e.x), running, "u32")
    e.emit("scanned:")
    e.emit("bar.sync 0;")
    prior = e.op("ld.shared.u32", f"[{ptr}]", pred=inside)
    e.store("local_rank", r, e.add(prior, rank), "u32", inside)
    e.emit("bar.sync 0;")
    e.op("add.u32", panel, 128, dst=panel)
    e.emit(f"@{e.test('lt', panel, experts)} bra.uni panel;")


def _scan(module, name, source, prefix, totals, length, rows, divisor=1):
    """Exclusive CTA scan. Warp 0 scans eight subtotals for each 256-value strip."""
    module.temp(prefix, 4 * rows * length)
    module.temp(totals, 4 * rows)
    e = module.kernel(name, [prefix, totals, source], (rows, 1, 1), 256, 32, 48)
    carry = e.op("mov.u32", 0)
    start = e.op("mov.u32", 0)

    def inclusive(x, width):
        for d in (1, 2, 4, 8, 16):
            if d >= width:
                break
            y = e.op("shfl.sync.up.b32", x, d, 0, "0xffffffff")
            x = e.op("selp.u32", e.add(x, y), x, e.test("ge", e.lane, d))
        return x

    e.emit("strip:")
    col = e.add(start, e.tid)
    valid = e.test("lt", col, length)
    idx = e.mad(e.x, length, col)
    x = e.load(source, idx, "u32", valid)
    if divisor > 1:
        x = e.op("div.u32", e.add(x, divisor - 1), divisor)
    value = inclusive(x, 32)
    addr = e.mad(e.warp, 4, e.sm)
    e.emit(f"@{e.test('eq', e.lane, 31)} st.shared.u32 [{addr}], {value};")
    e.emit("bar.sync 0;")
    e.emit(f"@{e.test('ne', e.warp, 0)} bra merge;")
    p = e.mad(e.op("and.b32", e.lane, 7), 4, e.sm)
    subtotal = inclusive(e.op("ld.shared.u32", f"[{p}]"), 8)
    e.emit(f"@{e.test('lt', e.lane, 8)} st.shared.u32 [{p}], {subtotal};")
    e.emit("merge:")
    e.emit("bar.sync 0;")
    prev = e.op("mov.u32", 0)
    before = e.op("sub.u32", addr, 4)
    e.op("ld.shared.u32", f"[{before}]", dst=prev, pred=e.test("ne", e.warp, 0))
    value = e.add(e.add(prev, carry), e.op("sub.u32", value, x))
    e.store(prefix, idx, value, "u32", valid)
    e.op("add.u32", carry, e.op("ld.shared.u32", f"[{e.sm}+28]"), dst=carry)
    e.emit("bar.sync 0;")
    e.op("add.u32", start, 256, dst=start)
    e.emit(f"@{e.test('lt', start, length)} bra.uni strip;")
    e.store(totals, e.x, carry, "u32", e.test("eq", e.tid, 0))


def _group(module, s):
    length = s.tokens * s.topk
    chunks = ceildiv(length, 256)
    _hist(module, length, s.experts, chunks)
    _scan(module, "moe_scan_chunks", "counts", "prefix", "totals", chunks, s.experts)
    _scan(module, "moe_scan_experts", "totals", "base", "route_count", s.experts, 1)
    module.temp("sorted_route", length * 4)
    module.temp("inverse", length * 4)
    e = module.kernel("moe_scatter", ["sorted_route", "inverse", "ids", "error", "base", "prefix", "local_rank"],
                      (chunks, 1, 1), 256, limit=40)
    r = e.mad(e.x, 256, e.tid)
    e.emit(f"@{e.test('ge', r, length)} ret;")
    eid = e.op("selp.u32", 0, e.load("ids", r, "u32"), e.test("ne", e.load("error", r, "u32"), 0))
    rank = e.add(e.load("local_rank", r, "u32"), e.load("prefix", e.mad(eid, chunks, e.x), "u32"))
    ix = e.add(e.load("base", eid, "u32"), rank)
    e.store("sorted_route", ix, r, "u32")
    e.store("inverse", r, ix, "u32")

    tables = {}
    for bm in dict.fromkeys((s.gate_up.tile.bm, s.down.tile.bm)):
        table, live, base = f"table{bm}", f"live{bm}", f"tile_base{bm}"
        capacity = min(length, ceildiv(length, bm) + s.experts - 1)
        tables[bm] = table, live, capacity
        _scan(module, f"moe_scan_tiles{bm}", "totals", base, live, s.experts, 1, bm)
        module.temp(table, capacity * 16)
        e = module.kernel(f"moe_make_tiles{bm}", [table, "base", base, "totals"],
                          (s.experts, 1, 1), 128, limit=32)
        count = e.load("totals", e.x, "u32")
        j = e.op("mov.u32", e.tid)
        e.emit("tile:")
        local = e.mul(j, bm)
        e.emit(f"@{e.test('ge', local, count)} ret;")
        pos = e.add(e.load(base, e.x, "u32"), j)
        first = e.add(e.load("base", e.x, "u32"), local)
        size = e.op("min.u32", bm, e.op("sub.u32", count, local))
        e.emit(f"st.global.v4.u32 [{e.addr(table, pos, 16)}], {{{e.x}, {first}, {size}, {local}}};")
        e.op("add.u32", j, 128, dst=j)
        e.emit("bra tile;")
    return tables


def emit_moe(spec: Moe, *, target="sm_86"):
    s = spec
    module = Module(target, s.gate_up.acc + "/" + s.down.acc)
    length = s.tokens * s.topk
    module.buffer("Y", "out", s.down.out, s.tokens, s.hidden)
    module.buffer("X", "in", s.gate_up.dtype, s.tokens, s.hidden)
    module.buffer("ids", "in", "u32", s.tokens, s.topk)
    module.buffer("weight", "in", "f32", s.tokens, s.topk)
    module.buffer("error", "out", "u32", s.tokens, s.topk)
    tables = _group(module, s)
    module.temp("hidden", 2 * length * s.inter)
    module.temp("partial", 4 * length * s.hidden)
    gate = replace(s.gate_up, epilogue="silu_mul", out=s.down.dtype)
    down = replace(s.down, out="f32")
    for g, a, c, b, name, gather in ((gate, "X", "hidden", "W13", "moe_gate_up", True),
                                    (down, "hidden", "partial", "W2", "moe_down", False)):
        table, live, cap = tables[g.tile.bm]
        _gemm(module, g, a, c, b, name, expert=(s.experts, s.topk, table, live, "sorted_route", gather, cap))
    params = ["Y", "partial", "weight", "error"]
    if s.shared_inter:
        module.temp("shared_hidden", 2 * s.tokens * s.shared_inter)
        module.temp("shared_out", 4 * s.tokens * s.hidden)
        _gemm(module, replace(gate, m=s.tokens, n=s.shared_inter), "X", "shared_hidden", "W13s", "moe_shared_gate")
        _gemm(module, replace(down, m=s.tokens, k=s.shared_inter), "shared_hidden", "shared_out", "W2s", "moe_shared_down")
        params.append("shared_out")
    blocks = ceildiv(s.hidden, 256)
    e = module.kernel("moe_combine", params, (blocks * s.tokens, 1, 1), 256, limit=40)
    token = e.op("div.u32", e.x, blocks)
    col = e.mad(e.op("rem.u32", e.x, blocks), 256, e.tid)
    e.emit(f"@{e.test('ge', col, s.hidden)} ret;")
    result, slot = e.op("mov.f32", f32(0)), e.op("mov.u32", 0)
    e.emit("slot:")
    route = e.mad(token, s.topk, slot)
    valid = e.test("eq", e.load("error", route, "u32"), 0)
    p = e.load("partial", e.mad(route, s.hidden, col))
    e.op("fma.rn.f32", e.load("weight", route, pred=valid), p, result, dst=result)
    e.op("add.u32", slot, 1, dst=slot)
    e.emit(f"@{e.test('lt', slot, s.topk)} bra slot;")
    idx = e.mad(token, s.hidden, col)
    if s.shared_inter:
        result = e.op("add.rn.f32", result, e.load("shared_out", idx))
    e.store("Y", idx, result, s.down.out)
    return module.finish()
