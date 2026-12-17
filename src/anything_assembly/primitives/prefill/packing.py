"""Little-endian offline transforms. Packed words are [N/8,K/32,plane,lane]."""

import math
import struct

from .types import Quant, ceildiv, flags, positive


E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def _code(x, low, high):
    if type(x) is not int or not low <= x <= high:
        raise ValueError(f"code must be an integer in [{low}, {high}]")
    return x


def decode_e2m1(code: int, *, canonical_zero=False) -> float:
    flags(canonical_zero)
    _code(code, 0, 15)
    return -E2M1[code & 7] if code >= 8 and not (canonical_zero and code == 8) else E2M1[code & 7]


def encode_e2m1(value: float, *, canonical_zero=False) -> int:
    flags(canonical_zero)
    mag = E2M1.index(abs(value))
    return mag | (8 if math.copysign(1, value) < 0 and (mag or not canonical_zero) else 0)


def decode_e4m3fn(code: int) -> float:
    """Nonnegative finite scale encoding, including exponent-15 finite values."""
    exponent, mantissa = divmod(_code(code, 0, 126), 8)
    if exponent == 0:
        return math.ldexp(mantissa, -9)
    return math.ldexp(8 + mantissa, exponent - 10)


_E4M3 = tuple(decode_e4m3fn(i) for i in range(127))


def encode_e4m3fn(value: float) -> int:
    if math.copysign(1, value) < 0:
        raise ValueError("negative scale")
    return _E4M3.index(value)


def pack_e2m1(values, *, canonical_zero=False) -> bytes:
    codes = [encode_e2m1(x, canonical_zero=canonical_zero) for x in values]
    if len(codes) % 2:
        codes.append(0)
    return bytes(a | (b << 4) for a, b in zip(codes[::2], codes[1::2]))


def unpack_e2m1(data, *, canonical_zero=False) -> tuple[float, ...]:
    return tuple(decode_e2m1((b >> s) & 15, canonical_zero=canonical_zero) for b in data for s in (0, 4))


def pack_e4m3fn(values) -> bytes:
    return bytes(map(encode_e4m3fn, values))


def unpack_e4m3fn(data) -> tuple[float, ...]:
    return tuple(map(decode_e4m3fn, data))


def _position(n, k, width, q):
    """Return byte index and bit shift of one logical code."""
    bits = q.bits
    if q.weight_layout == "row":
        return n * ceildiv(width * bits, 8) + k * bits // 8, k * bits % 8
    j, i = divmod(k, 32)
    plane, c = divmod(i, 16)
    if q.weight_layout == "lane16":
        lane = 4 * (n % 8) + (c % 8) // 2
        if bits == 4:
            shift = 16 * (c % 2) + 8 * plane + 4 * (c // 8)
        else:
            shift = 8 * (2 * (c // 8) + c % 2)
    else:
        lane = 4 * (n % 8) + c // 4
        shift = 8 * (c % 4) + (4 * plane if bits == 4 else 0)
    word = (n // 8 * ceildiv(width, 32) + j) * (bits // 4) + (plane if bits == 8 else 0)
    return 4 * (word * 32 + lane) + shift // 8, shift % 8


def packed_size(n, k, q):
    if q.weight_layout == "row":
        return n * ceildiv(k * q.bits, 8)
    return ceildiv(n, 8) * ceildiv(k, 32) * q.bits * 32


def _validate(n, k, q, acc):
    positive(n, k)
    if acc not in ("f32", "f16_promote", "s32", "fp8_f32"):
        raise ValueError("unknown numeric policy")
    if q.weight_layout not in ("row", "lane32" if acc in ("s32", "fp8_f32") else "lane16"):
        raise ValueError("wrong lane layout for accumulator")
    if (acc == "fp8_f32") != (q.weight == "e4m3fn") or acc == "s32" and q.weight == "dense":
        raise ValueError("incompatible weight and accumulator")


def pack_linear(w: memoryview, n: int, k: int, quant: Quant, *, acc: str, canonical_zero=False) -> bytes:
    """Input is signed bytes for S4/S8, unpacked codes for floats or raw 16-bit dense storage."""
    q = quant
    _validate(n, k, q, acc)
    flags(canonical_zero)
    if q.bits == 16:
        if memoryview(w).nbytes != n * k * 2:
            raise ValueError("invalid dense byte length")
        return bytes(w)
    if isinstance(w, (memoryview, bytes, bytearray)):
        w = memoryview(w).cast("b" if q.weight in ("s4", "s8") else "B")
    if len(w) != n * k:
        raise ValueError("expected one code per element")
    bias = (1 << (q.bits - 1)) if q.biased else 0
    pad = bias * (17 if q.bits == 4 else 1)
    out = bytearray([pad]) * packed_size(n, k, q)
    mask = (1 << q.bits) - 1
    for i, x in enumerate(w):
        if q.weight == "nvfp4_e2m1":
            code = _code(x, 0, 15)
            if canonical_zero and code == 8:
                code = 0
        elif q.weight == "e4m3fn":
            code = _code(x, 0, 255)
            if code & 127 == 127:
                raise ValueError("nonfinite FP8 weight")
        else:
            code = (_code(x, -(mask // 2) - 1, mask // 2) + bias) & mask
        byte, shift = _position(i // k, i % k, k, q)
        out[byte] = (out[byte] & ~(mask << shift)) | (code << shift)
    return bytes(out)


def unpack_linear(data, n: int, k: int, quant: Quant, *, acc: str) -> tuple[int, ...]:
    q = quant
    _validate(n, k, q, acc)
    if len(data) != packed_size(n, k, q):
        raise ValueError("wrong packed byte length")
    if q.bits == 16:
        return tuple(x for x, in struct.iter_unpack("<H", data))
    result = []
    sign = 1 << (q.bits - 1)
    for i in range(n * k):
        index, shift = _position(i // k, i % k, k, q)
        x = (data[index] >> shift) & (2 * sign - 1)
        if q.weight in ("s4", "s8"):
            x = (x if q.biased else x ^ sign) - sign
        elif q.weight == "e4m3fn" and x & 127 == 127:
            raise ValueError("nonfinite FP8 weight")
        result.append(x)
    return tuple(result)
