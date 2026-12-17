"""Packed conversions. Half pairs use a low element in bits 0..15."""

from .pipeline import Module, emit_row_pow2_shift, f32
from .types import ceildiv, flags, positive


def _lookup(e, word, lo, hi):
    selectors = e.op("and.b32", word, "0x7777")
    mag = e.op("prmt.b32", lo, hi, selectors)
    signs = e.op("prmt.b32", "0x80808080", "0x80808080", word)
    return selectors, mag, signs


def emit_e2m1_to_f16_lut(e, word):
    """Seven instructions for four consecutive nibbles, preserving negative zero."""
    _, mag, signs = _lookup(e, word, "0x3E3C3800", "0x46444240")
    hi = e.op("lop3.b32", mag, e.op("shl.b32", signs, 7), "0x80808080", "0xF8")
    return tuple(e.op("prmt.b32", hi, 0, sel) for sel in ("0x1404", "0x3424"))


def emit_e4m3_to_f16x2_div256(e, sr0, sr1, *, high=False):
    """Two consecutive scale slices for one D column pair. Restore 256 in the epilogue."""
    flags(high)
    pair = e.op("prmt.b32", sr0, sr1, "0x7362" if high else "0x5140")
    return tuple(e.op("shl.b32", e.op("prmt.b32", pair, 0, sel), 7) for sel in ("0x4140", "0x4342"))


def _w8(e, word, biased, scaled):
    flags(biased)
    x = word if biased else e.op("xor.b32", word, "0x80808080")
    high = "0x48" if scaled else "0x64"
    bias = e.op("mov.b32", "0xC880C880" if scaled else "0x64806480")
    return tuple(e.op("add.f16x2" if scaled else "sub.f16x2",
                      e.op("prmt.b32", x, high, sel), bias) for sel in ("0x4140", "0x4342"))


def _w4(e, word, biased, scaled, upper):
    flags(biased, upper)
    x = word if biased else e.op("xor.b32", word, "0x88888888")
    base = "0x58005800" if scaled else "0x64006400"
    bias = e.op("mov.b32", "0xD808D808" if scaled else "0x64086408")
    pairs = []
    for shift in (8 * upper, 8 * upper + 4):
        raw = e.op("shr.u32", x, shift) if shift else x
        p = e.op("lop3.b32", raw, "0x000F000F", base, "0xEA")
        pairs.append(e.op("add.f16x2" if scaled else "sub.f16x2", p, bias))
    return tuple(pairs)


def emit_w8_to_f16_div128(e, word, *, biased=True):
    return _w8(e, word, biased, True)


def emit_w8_to_f16_exact(e, word, *, biased=False):
    return _w8(e, word, biased, False)


def emit_w4_to_f16_div8(e, word, *, biased=True, upper=False):
    return _w4(e, word, biased, True, upper)


def emit_w4_to_f16_exact(e, word, *, biased=True, upper=False):
    return _w4(e, word, biased, False, upper)


def emit_s4_to_s8(e, word, *, biased=False):
    """Sign-extend the low and high nibbles of each byte independently."""
    flags(biased)
    if biased:
        word = e.op("xor.b32", word, "0x88888888")
    out = []
    for raw in (word, e.op("shr.u32", word, 4)):
        x = e.op("and.b32", raw, "0x0F0F0F0F")
        signs = e.op("shr.u32", e.op("and.b32", x, "0x08080808"), 3)
        out.append(e.op("or.b32", x, e.mul(signs, 240)))
    return tuple(out)


def emit_e2m1_to_s8_doubled(e, word, *, canonical_zero=False):
    """Decode four consecutive codes. The faster canonical path requires no 0x8 nibbles."""
    flags(canonical_zero)
    sel, pos, signs = _lookup(e, word, "0x03020100", "0x0C080604")
    bit = e.op("and.b32", signs, "0x01010101")
    mask = e.mul(bit, 255)
    if canonical_zero:
        return e.add(e.op("xor.b32", pos, mask), bit)
    neg = e.op("prmt.b32", "0xFDFEFF00", "0xF4F8FAFC", sel)
    return e.op("lop3.b32", neg, pos, mask, "0xE4")


def _row_transform(module, name, src, dst, scales, m, k, dtype, group, shift=False):
    """Two passes over one row/group per CTA. Reject nonfinite or inexact shifted inputs."""
    width = group or k
    groups, padded = ceildiv(k, width), ceildiv(k, 32) * 32
    threads = 32 if width <= 128 else 128
    e = module.kernel(name, [dst, scales, src], (m * groups, 1, 1), threads,
                      16 if threads == 128 else 0, 48)
    row = e.op("div.u32", e.x, groups)
    start = e.mul(e.op("rem.u32", e.x, groups), width)
    src_row = e.addr(src, row, 2 * k)
    dst_row = e.addr(dst, row, 2 * k if shift else padded)
    maximum = e.op("mov.f32", f32(0))
    for i in range(2):
        j = e.op("mov.u32", e.tid)
        label = e.label("pass")
        e.emit(f"{label}:")
        c = e.add(start, j)
        valid = e.test("lt", c, k)
        x = e.load(src_row, c, dtype, valid)
        if i == 0:
            ax = e.op("abs.f32", x)
            e.emit(f"@{e.test('geu', ax, '0f7F800000', 'f32')} trap;")
            e.op("max.f32", maximum, ax, dst=maximum)
        elif shift:
            scaled = e.op("mul.f32", x, factor)
            half = e.op("cvt.rn.f16.f32", scaled, ty="b16")
            inexact = e.test("ne", e.op("cvt.f32.f16", half), scaled, "f32")
            e.emit(f"@{inexact} trap;")
            e.emit(f"@{valid} st.global.b16 [{e.addr(dst_row, c, 2)}], {half};")
        else:
            q = e.op("cvt.rni.s32.f32", e.op("div.rn.f32", x, scale), ty="b32")
            q = e.op("min.s32", 127, e.op("max.s32", -127, q))
            e.store(dst_row, c, q, "u8", e.test("lt", c, padded))
        e.op("add.u32", j, threads, dst=j)
        loop_end = ceildiv(width, 32) * 32 if i and not shift else width
        e.emit(f"@{e.test('lt', j, loop_end)} bra {label};")
        if i:
            break
        mx = e.reduce(maximum, "max")
        if threads == 128:
            addr = e.mad(e.warp, 4, e.sm)
            e.emit(f"@{e.test('eq', e.lane, 0)} st.shared.f32 [{addr}], {mx};")
            e.emit("bar.sync 0;")
            addr = e.mad(e.op("and.b32", e.lane, 3), 4, e.sm)
            mx = e.reduce(e.op("ld.shared.f32", f"[{addr}]"), "max", 4)
        if shift:
            factor, scale = emit_row_pow2_shift(e, mx)
        else:
            raw = e.op("max.f32", "0f00000001", e.op("div.rn.f32", mx, f32(127)))
            scale = e.op("selp.f32", f32(1), raw, e.test("eq", mx, f32(0), "f32"))
        e.store(scales, e.x, scale, pred=e.test("eq", e.tid, 0))


def emit_dynamic_quant_s8(m: int, k: int, *, dtype="f16", group=0, target="sm_86"):
    """Per-row or per-group nearest-even INT8 with positive FP32 scales and zero K padding."""
    positive(m, k)
    if dtype not in ("bf16", "f16") or type(group) is not int or group not in (0, 32, 128):
        raise ValueError("expected f16/bf16 and group 0, 32 or 128")
    module = Module(target, "s32")
    module.buffer("A", "in", dtype, m, k)
    module.buffer("Aq", "out", "i8", m, ceildiv(k, 32) * 32)
    module.buffer("SA", "out", "f32", m, ceildiv(k, group or k))
    _row_transform(module, "quant_s8", "A", "Aq", "SA", m, k, dtype, group)
    return module.finish()
