"""Ordered split-K merge. Planes stay separate until the single final epilogue."""

from .pipeline import Module
from .types import Gemm, ceildiv, positive


def add_epilogue(module, spec):
    extra = []
    if spec.epilogue in ("bias", "bias_residual"):
        module.buffer("bias", "weight", "f32", spec.n)
        extra.append("bias")
    if spec.epilogue == "bias_residual":
        module.buffer("residual", "in", spec.out, spec.m, spec.n)
        extra.append("residual")
    return extra


def epilogue(e, spec, values, row, col, valid, stride):
    x = values[0]
    if spec.epilogue in ("bias", "bias_residual"):
        x = e.op("add.rn.f32", x, e.load("bias", col, pred=valid))
    if spec.epilogue == "bias_residual":
        residual = e.load(e.addr("residual", row, stride), col, spec.out, valid)
        x = e.op("add.rn.f32", x, residual)
    if spec.epilogue == "silu_mul":
        x = e.op("mul.rn.f32", e.op("mul.rn.f32", x, e.sigmoid(x)), values[1])
    return x


def _reduce(module, spec, slices, extra):
    blocks = ceildiv(spec.n, 1024)
    e = module.kernel("split_reduce", ["C", "partials", *extra], (spec.m * blocks, 1, 1), 256, limit=48)
    row = e.op("div.u32", e.x, blocks)
    start = e.mul(e.mad(e.op("rem.u32", e.x, blocks), 256, e.tid), 4)
    valid = [e.test("lt", e.add(start, c), spec.n) for c in range(4)]
    sums = [e.regs(4, "f32", True) for _ in range(spec.planes)]
    z = e.op("mov.u32", 0)
    e.emit("split_loop:")
    base = e.addr("partials", z, 4 * spec.planes * spec.m * spec.n)
    for plane, acc in enumerate(sums):
        p = e.addr(base, e.add(row, plane * spec.m), 4 * spec.n)
        if spec.n % 4 == 0:
            vals = e.regs(4, "f32", True)
            e.emit(f"@{valid[0]} ld.global.v4.f32 {{{', '.join(vals)}}}, [{e.addr(p, start, 4)}];")
        else:
            vals = [e.load(p, e.add(start, c), pred=valid[c]) for c in range(4)]
        for a, v in zip(acc, vals):
            e.op("add.rn.f32", a, v, dst=a)
    e.op("add.u32", z, 1, dst=z)
    e.emit(f"@{e.test('lt', z, slices)} bra.uni split_loop;")
    for c in range(4):
        col = e.add(start, c)
        stride = spec.n * (4 if spec.out == "f32" else 2)
        x = epilogue(e, spec, [s[c] for s in sums], row, col, valid[c], stride)
        e.store(e.addr("C", row, stride), col, x, spec.out, valid[c])


def emit_split_reduce(spec: Gemm, *, target="sm_86", slices: int):
    positive(slices, limit=65535)
    module = Module(target, "ordered_f32")
    module.buffer("C", "out", spec.out, spec.m, spec.n)
    module.buffer("partials", "in", "f32", slices, spec.planes, spec.m, spec.n)
    _reduce(module, spec, slices, add_epilogue(module, spec))
    return module.finish()
