"""Lossless entropy analysis and warp-parallel SM 8.6 PTX weight codecs.

Stdlib-only at module import (optional ``numpy`` fast paths are imported only
when a NumPy array is passed to :func:`analyze_tensor_entropy`). Provides:

1. **Entropy analyzer** — Shannon entropy and format-aware diagnostics for
   ``nvfp4_e2m1``, ``e4m3_scale``, ``w8_u8`` (including ``hi4``/``lo4`` split),
   ``w4_u4``, and ``bf16_u16``.
2. **``E4M3_NBIT``** — bit-exact offset-packed N-bit (1..8) E4M3 scale coding
   (LSB-first in little-endian ``uint32`` words) + branchless SM 8.6 PTX unpack
   snippet using ``shf.r.clamp.b32`` + ``and.b32`` + ``add.u32``.
3. **``HUFF8``** — exact optimal length-limited (``<= 8`` bits) canonical
   Huffman coding (via Package-Merge) over 16 symbols, compiling to a single
   256-byte shared-memory LUT ``(sym << 4) | length``, with 32-lane word-aligned
   MSB-first ``uint32`` streams and an SM 8.6 PTX decode kernel using 64-bit
   ``(buf_hi, buf_lo, nbits)`` refill + ``shf.l.clamp.b32``.
4. **``W8_HI4_HUFF_LO4_RAW``** — bit-exact lossless ``uint8`` weight codec
   splitting ``hi4 = u >> 4`` (``HUFF8``) and ``lo4 = u & 0xF`` (raw, 8 nibbles
   per little-endian ``uint32``, 32-lane coalesced), requiring 1 LUT lookup per
   byte, plus an SM 8.6 PTX smoke kernel.

Note on PTX shift syntax: the PTX ISA requires an explicit shift mode
(``.clamp`` or ``.wrap``) on ``shf.{l,r}.b32``; emitted PTX uses ``.clamp``
(``shf.r.clamp.b32`` / ``shf.l.clamp.b32``) so ``ptxas`` accepts it cleanly.
"""

from __future__ import annotations

from array import array
from collections import Counter
from collections.abc import Mapping
import math
import random
import re
import sys
from typing import Any

WARP_SIZE = 32
_BF16_EXP_BASE = 109
_BF16_EXP_COUNT = 15  # exponents [109..123], matching lossless_bf16.py
_U32_CODE = "I" if array("I").itemsize == 4 else "L"
_U16_CODE = "H"
_IS_BIG_ENDIAN = sys.byteorder == "big"
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REG_TOKEN_RE = re.compile(r"%[A-Za-z_][A-Za-z0-9_]*")
_FLOAT_ATOMIC_RE = re.compile(r"\batom\b[^\n;]*\.f(?:16|32|64|16x2|bf16)\b")
_SPECIAL_REGS = frozenset({
    "%tid", "%ntid", "%ctaid", "%nctaid", "%laneid", "%warpid", "%nwarpid",
    "%smid", "%nsmid", "%clock", "%clock64", "%globaltimer",
})

# fmt -> (raw_bits_per_weight, alphabet_size)
SUPPORTED_FORMATS: dict[str, tuple[float, int]] = {
    "nvfp4_e2m1": (4.0, 16),
    "w4_u4": (4.0, 16),
    "e4m3_scale": (8.0, 256),
    "w8_u8": (8.0, 256),
    "bf16_u16": (16.0, 65536),
}

BufferLike = bytes | bytearray | memoryview


def _as_bytes(data: BufferLike, name: str = "data") -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, memoryview):
        return data.tobytes()
    raise TypeError(f"{name} must be bytes, bytearray, or memoryview, got {type(data).__name__}")


def _byte_hist_256(raw: bytes | bytearray | memoryview) -> list[int]:
    """Return a 256-entry histogram of raw bytes without third-party imports."""
    if isinstance(raw, memoryview):
        raw = raw.tobytes()
    if len(raw) >= 4096:
        # CPython's bytes.count uses vectorized memchr; faster than Counter on larger buffers.
        return [raw.count(i) for i in range(256)]
    counts = Counter(raw)
    return [counts.get(i, 0) for i in range(256)]


def _fold_byte_hist_to_nibbles(byte_hist: list[int]) -> list[int]:
    """Expand a 256-entry histogram of packed 2-nibble bytes into 16 nibble counts."""
    hist16 = [0] * 16
    for byte_val, cnt in enumerate(byte_hist):
        if cnt:
            hist16[byte_val & 0xF] += cnt
            hist16[byte_val >> 4] += cnt
    return hist16


def _u32_array_from_bytes(buf: bytes | bytearray | memoryview) -> array:
    raw = buf if isinstance(buf, (bytes, bytearray)) else buf.tobytes()
    words = array(_U32_CODE)
    words.frombytes(raw)
    if _IS_BIG_ENDIAN:
        words.byteswap()
    return words


def _u32_array_to_bytes(words: array) -> bytes:
    if _IS_BIG_ENDIAN:
        out = array(_U32_CODE, words)
        out.byteswap()
        return out.tobytes()
    return words.tobytes()


# ---------------------------------------------------------------------------
# 1. Entropy Analyzer
# ---------------------------------------------------------------------------


def shannon_entropy_bits(counts: list[int] | dict[int, int]) -> float:
    """Compute exact Shannon entropy in bits/symbol from non-negative integer counts."""
    values = counts.values() if isinstance(counts, Mapping) else counts
    total = 0
    weighted_log = 0.0
    for c in values:
        if isinstance(c, bool) or not isinstance(c, int):
            raise TypeError(f"Histogram count must be an int, got {type(c).__name__}")
        if c < 0:
            raise ValueError(f"Histogram count must be non-negative, got {c}")
        if c > 0:
            total += c
            weighted_log += c * math.log2(c)
    if total == 0:
        return 0.0
    # log2(N) - (1/N) * sum(c * log2(c)) avoids per-symbol division rounding noise.
    entropy = math.log2(total) - weighted_log / total
    return 0.0 if entropy <= 0.0 else entropy


def _extract_histogram(counts_or_bytes: Any, fmt: str, alphabet_size: int) -> dict[int, int]:
    """Normalize a histogram, raw buffer, or optional NumPy uint8/uint16 array into {sym: count}."""
    if isinstance(counts_or_bytes, Mapping):
        hist: dict[int, int] = {}
        for sym, cnt in counts_or_bytes.items():
            if isinstance(sym, bool) or not isinstance(sym, int):
                raise TypeError(f"Histogram symbol key must be an int, got {type(sym).__name__}")
            if isinstance(cnt, bool) or not isinstance(cnt, int):
                raise TypeError(f"Histogram count must be an int, got {type(cnt).__name__}")
            if sym < 0 or sym >= alphabet_size:
                raise ValueError(f"Symbol {sym} out of range [0, {alphabet_size - 1}] for fmt={fmt!r}")
            if cnt < 0:
                raise ValueError(f"Histogram count must be non-negative, got {cnt}")
            if cnt > 0:
                hist[sym] = cnt
        return hist

    if isinstance(counts_or_bytes, (list, tuple)):
        if len(counts_or_bytes) > alphabet_size:
            raise ValueError(
                f"Histogram length {len(counts_or_bytes)} exceeds alphabet size {alphabet_size} for fmt={fmt!r}"
            )
        hist = {}
        for sym, cnt in enumerate(counts_or_bytes):
            if isinstance(cnt, bool) or not isinstance(cnt, int):
                raise TypeError(f"Histogram count must be an int, got {type(cnt).__name__}")
            if cnt < 0:
                raise ValueError(f"Histogram count must be non-negative, got {cnt}")
            if cnt > 0:
                hist[sym] = cnt
        return hist

    if isinstance(counts_or_bytes, (bytes, bytearray, memoryview)):
        raw = _as_bytes(counts_or_bytes, "counts_or_bytes")
        return _hist_from_raw_bytes(raw, fmt)

    if isinstance(counts_or_bytes, array):
        if counts_or_bytes.typecode == "B":
            return _hist_from_raw_bytes(counts_or_bytes.tobytes(), fmt)
        if counts_or_bytes.typecode == "H" and fmt == "bf16_u16":
            return {int(k): int(v) for k, v in Counter(counts_or_bytes).items() if v > 0}
        raise ValueError(f"Unsupported array.array typecode {counts_or_bytes.typecode!r} for fmt={fmt!r}")

    if type(counts_or_bytes).__module__.split(".", 1)[0] == "numpy":
        return _hist_from_numpy(counts_or_bytes, fmt)

    raise TypeError(
        f"Expected histogram (list/dict), raw bytes/bytearray/memoryview, or uint8/uint16 array; "
        f"got {type(counts_or_bytes).__name__}"
    )


def _hist_from_raw_bytes(raw: bytes, fmt: str) -> dict[int, int]:
    if fmt == "bf16_u16":
        if len(raw) % 2 != 0:
            raise ValueError(f"bf16_u16 raw byte buffer must have even length, got {len(raw)}")
        vals = array(_U16_CODE)
        vals.frombytes(raw)
        if _IS_BIG_ENDIAN:
            vals.byteswap()
        return {int(k): int(v) for k, v in Counter(vals).items() if v > 0}
    byte_hist = _byte_hist_256(raw)
    if fmt in ("nvfp4_e2m1", "w4_u4"):
        hist16 = _fold_byte_hist_to_nibbles(byte_hist)
        return {sym: cnt for sym, cnt in enumerate(hist16) if cnt > 0}
    return {sym: cnt for sym, cnt in enumerate(byte_hist) if cnt > 0}


def _hist_from_numpy(arr: Any, fmt: str) -> dict[int, int]:
    import numpy as np

    if arr.dtype == np.uint8:
        if fmt == "bf16_u16":
            if arr.size % 2 != 0:
                raise ValueError(f"bf16_u16 uint8 array must have even size, got {arr.size}")
            u16 = np.ascontiguousarray(arr).ravel().view("<u2")
            bc = np.bincount(u16)
            nz = np.nonzero(bc)[0]
            return {int(k): int(bc[k]) for k in nz}
        bc = np.bincount(arr.ravel(), minlength=256).tolist()
        if fmt in ("nvfp4_e2m1", "w4_u4"):
            hist16 = _fold_byte_hist_to_nibbles(bc)
            return {sym: cnt for sym, cnt in enumerate(hist16) if cnt > 0}
        return {sym: cnt for sym, cnt in enumerate(bc) if cnt > 0}

    if arr.dtype == np.uint16:
        if fmt != "bf16_u16":
            raise ValueError(f"uint16 numpy array is only valid for fmt='bf16_u16', got fmt={fmt!r}")
        bc = np.bincount(arr.ravel().astype(np.uint16, copy=False))
        nz = np.nonzero(bc)[0]
        return {int(k): int(bc[k]) for k in nz}

    raise ValueError(f"Unsupported numpy dtype {arr.dtype} for fmt={fmt!r}; expected uint8 or uint16")


def analyze_tensor_entropy(
    counts_or_bytes: Any,
    fmt: str,
    *,
    group_size: int | None = None,
) -> dict[str, Any]:
    """Analyze symbol entropy and recommend a lossless GPU-friendly codec.

    Supports ``fmt`` in ``{"nvfp4_e2m1", "e4m3_scale", "w8_u8", "w4_u4", "bf16_u16"}``.
    For 4-bit formats (``nvfp4_e2m1``, ``w4_u4``), raw byte buffers are interpreted
    as two packed nibbles per byte (low and high); for ``bf16_u16``, raw byte
    buffers are interpreted as little-endian ``uint16`` values.
    """
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported fmt {fmt!r}; expected one of {sorted(SUPPORTED_FORMATS)}")
    if group_size is not None and (isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0):
        raise ValueError(f"group_size must be a positive int or None, got {group_size!r}")

    raw_bpw, alphabet_size = SUPPORTED_FORMATS[fmt]
    hist = _extract_histogram(counts_or_bytes, fmt, alphabet_size)
    total = sum(hist.values())

    if total == 0:
        result: dict[str, Any] = {
            "fmt": fmt,
            "raw_bpw": raw_bpw,
            "total_symbols": 0,
            "shannon_bpw": 0.0,
            "savings_pct": 0.0,
            "unique_symbols": 0,
            "min_symbol": None,
            "max_symbol": None,
            "span": 0,
            "sign_bit_zero_frac": None,
            "recommended_codec": "raw",
            "estimated_codec_bpw": raw_bpw,
            "estimated_codec_savings_pct": 0.0,
        }
        if fmt == "w8_u8":
            result.update({
                "hi4_shannon_bpw": 0.0,
                "lo4_shannon_bpw": 0.0,
                "hi4_huff8_bpw": 0.0,
                "hi4_lo4_sum_bpw": 0.0,
            })
        elif fmt == "e4m3_scale":
            result.update({"bits_per_scale": 1, "base_code": None})
        elif fmt == "bf16_u16":
            result.update({"bf16_in_range_frac": 0.0, "bf16_escape_frac": 0.0})
        if group_size is not None:
            result["group_size"] = group_size
        return result

    shannon_bpw = shannon_entropy_bits(hist)
    savings_pct = 100.0 * (raw_bpw - shannon_bpw) / raw_bpw
    min_sym = min(hist)
    max_sym = max(hist)
    span = max_sym - min_sym

    sign_zero_frac: float | None = None
    recommended_codec = "raw"
    estimated_codec_bpw = raw_bpw
    extras: dict[str, Any] = {}

    if fmt == "e4m3_scale":
        pos_count = sum(cnt for sym, cnt in hist.items() if (sym & 0x80) == 0)
        sign_zero_frac = pos_count / total
        nbit = max(1, span.bit_length())
        extras["bits_per_scale"] = nbit
        extras["base_code"] = min_sym
        if nbit <= 7:
            recommended_codec = "E4M3_NBIT"
            estimated_codec_bpw = float(nbit)
        else:
            recommended_codec = "raw"
            estimated_codec_bpw = 8.0
    elif fmt in ("nvfp4_e2m1", "w4_u4"):
        hist16 = [hist.get(i, 0) for i in range(16)]
        cb = build_canonical_huff8(hist16, max_len=8)
        huff_bpw = cb["avg_bits"]
        extras["huff8_avg_bpw"] = huff_bpw
        if huff_bpw < 3.85:
            recommended_codec = "HUFF8"
            estimated_codec_bpw = huff_bpw
    elif fmt == "w8_u8":
        hi4_hist = [0] * 16
        lo4_hist = [0] * 16
        for sym, cnt in hist.items():
            hi4_hist[sym >> 4] += cnt
            lo4_hist[sym & 0xF] += cnt
        hi4_ent = shannon_entropy_bits(hi4_hist)
        lo4_ent = shannon_entropy_bits(lo4_hist)
        hi4_huff = build_canonical_huff8(hi4_hist, max_len=8)["avg_bits"]
        split_bpw = hi4_huff + 4.0
        extras.update({
            "hi4_shannon_bpw": hi4_ent,
            "lo4_shannon_bpw": lo4_ent,
            "hi4_huff8_bpw": hi4_huff,
            "hi4_lo4_sum_bpw": hi4_ent + lo4_ent,
        })
        if split_bpw < 7.6:
            recommended_codec = "W8_HI4_HUFF_LO4_RAW"
            estimated_codec_bpw = split_bpw
    elif fmt == "bf16_u16":
        in_range = 0
        for sym, cnt in hist.items():
            exp = (sym >> 7) & 0xFF
            if (_BF16_EXP_BASE <= exp < _BF16_EXP_BASE + _BF16_EXP_COUNT) or (sym & 0x7FFF) == 0:
                in_range += cnt
        in_range_frac = in_range / total
        escape_frac = 1.0 - in_range_frac
        # 12 bits per in-range/zero weight + 32-bit CSR escape record (col_u16 | bf16_u16).
        est_12bit = 12.0 + 32.0 * escape_frac
        extras.update({
            "bf16_in_range_frac": in_range_frac,
            "bf16_escape_frac": escape_frac,
        })
        if est_12bit < 15.5:
            recommended_codec = "BF16_12BIT_LOSSLESS"
            estimated_codec_bpw = est_12bit

    est_savings_pct = 100.0 * (raw_bpw - estimated_codec_bpw) / raw_bpw
    result = {
        "fmt": fmt,
        "raw_bpw": raw_bpw,
        "total_symbols": total,
        "shannon_bpw": shannon_bpw,
        "savings_pct": savings_pct,
        "unique_symbols": len(hist),
        "min_symbol": min_sym,
        "max_symbol": max_sym,
        "span": span,
        "sign_bit_zero_frac": sign_zero_frac,
        "recommended_codec": recommended_codec,
        "estimated_codec_bpw": estimated_codec_bpw,
        "estimated_codec_savings_pct": est_savings_pct,
        **extras,
    }
    if group_size is not None:
        result["group_size"] = group_size
        if fmt == "e4m3_scale":
            result["amortized_scale_raw_bpw"] = raw_bpw / group_size
            result["amortized_scale_codec_bpw"] = estimated_codec_bpw / group_size
    return result


# ---------------------------------------------------------------------------
# 2. Codec 1 — E4M3_NBIT (bit-exact offset-packed N-bit E4M3 scales)
# ---------------------------------------------------------------------------


def pack_e4m3_nbit(scales_u8: BufferLike) -> tuple[bytes, int, int]:
    """Pack uint8 E4M3 scales tightly LSB-first into little-endian ``uint32`` words.

    Each scale ``s`` is stored as ``(s - base_code)`` in ``bits_per_scale`` bits,
    where ``bits_per_scale = max(1, (max - min).bit_length())`` (1..8).
    Returns ``(packed_bytes, base_code, bits_per_scale)``.
    """
    data = _as_bytes(scales_u8, "scales_u8")
    if not data:
        return b"", 0, 1

    base = min(data)
    span = max(data) - base
    bps = max(1, span.bit_length())

    words = array(_U32_CODE)
    acc = 0
    acc_bits = 0
    for s in data:
        acc |= (s - base) << acc_bits
        acc_bits += bps
        if acc_bits >= 32:
            words.append(acc & 0xFFFFFFFF)
            acc >>= 32
            acc_bits -= 32
    if acc_bits > 0:
        words.append(acc & 0xFFFFFFFF)
    return _u32_array_to_bytes(words), base, bps


def unpack_e4m3_nbit(
    packed: BufferLike,
    count: int,
    base_code: int,
    bits_per_scale: int,
) -> bytes:
    """Bit-exact inverse of :func:`pack_e4m3_nbit`."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count must be a non-negative int, got {count!r}")
    if isinstance(bits_per_scale, bool) or not isinstance(bits_per_scale, int) or not (1 <= bits_per_scale <= 8):
        raise ValueError(f"bits_per_scale must be in 1..8, got {bits_per_scale!r}")
    if isinstance(base_code, bool) or not isinstance(base_code, int) or not (0 <= base_code <= 255):
        raise ValueError(f"base_code must be in 0..255, got {base_code!r}")

    raw = _as_bytes(packed, "packed")
    if len(raw) % 4 != 0:
        raise ValueError(f"packed buffer length must be a multiple of 4 bytes, got {len(raw)}")
    if count == 0:
        return b""

    need_words = (count * bits_per_scale + 31) // 32
    need_bytes = need_words * 4
    if len(raw) < need_bytes:
        raise ValueError(f"packed buffer too short: need {need_bytes} bytes, got {len(raw)}")

    words = _u32_array_from_bytes(raw[:need_bytes])
    out = bytearray(count)
    mask = (1 << bits_per_scale) - 1
    acc = 0
    acc_bits = 0
    w_idx = 0
    for i in range(count):
        if acc_bits < bits_per_scale:
            acc |= words[w_idx] << acc_bits
            acc_bits += 32
            w_idx += 1
        val = base_code + (acc & mask)
        if val > 255:
            raise ValueError(f"Decoded E4M3 scale {val} overflows uint8 at index {i}")
        out[i] = val
        acc >>= bits_per_scale
        acc_bits -= bits_per_scale
    return bytes(out)


def emit_e4m3_nbit_decode_ptx(
    bits_per_scale: int,
    count: int = 8,
    *,
    w0_reg: str = "%r_w0",
    w1_reg: str = "%r_w1",
    base_reg: str = "%r_base",
    dst_prefix: str = "%r_s",
    start_bit: int = 0,
    bit_offset_reg: str | None = None,
) -> str:
    """Emit a branchless SM 8.6 PTX snippet decoding 1 or 8 scales from ``(w0, w1)``.

    Supports ``bits_per_scale`` in ``4..7`` and ``count`` in ``{1, 8}``. Note
    ``8 * 7 = 56 <= 64``, so 8 consecutive scales always fit in two adjacent
    ``u32`` words when ``start_bit <= 64 - count * bits_per_scale``.
    For ``count == 1``, ``bit_offset_reg`` may supply a runtime offset in ``0..31``.
    Uses ``shf.r.clamp.b32`` + ``and.b32`` + ``add.u32`` (with ``shr.u32`` once a
    static lane offset reaches bit 32 or above).
    """
    if bits_per_scale not in (4, 5, 6, 7):
        raise ValueError(f"bits_per_scale must be in 4..7, got {bits_per_scale!r}")
    if count not in (1, 8):
        raise ValueError(f"count must be 1 or 8, got {count!r}")
    mask = (1 << bits_per_scale) - 1
    lines = [
        f"// E4M3_NBIT decode: {count} x {bits_per_scale}-bit (mask=0x{mask:02x}) from ({w0_reg}, {w1_reg}) + {base_reg}",
    ]
    if bit_offset_reg is not None:
        if count != 1:
            raise ValueError("bit_offset_reg is only supported when count == 1")
        dst = f"{dst_prefix}0"
        lines.extend([
            f"    shf.r.clamp.b32 {dst}, {w0_reg}, {w1_reg}, {bit_offset_reg};",
            f"    and.b32 {dst}, {dst}, 0x{mask:02x};",
            f"    add.u32 {dst}, {dst}, {base_reg};",
        ])
        return "\n".join(lines) + "\n"

    max_start = 64 - count * bits_per_scale
    if not (0 <= start_bit <= max_start):
        raise ValueError(f"start_bit must be in 0..{max_start} for count={count}, bits={bits_per_scale}")
    for i in range(count):
        off = start_bit + i * bits_per_scale
        dst = f"{dst_prefix}{i}"
        if off < 32:
            lines.append(f"    shf.r.clamp.b32 {dst}, {w0_reg}, {w1_reg}, {off};")
        else:
            lines.append(f"    shr.u32 {dst}, {w1_reg}, {off - 32};")
        lines.append(f"    and.b32 {dst}, {dst}, 0x{mask:02x};")
        lines.append(f"    add.u32 {dst}, {dst}, {base_reg};")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 3. Codec 2 — HUFF8 length-limited canonical Huffman (16 symbols, max_len<=8)
# ---------------------------------------------------------------------------


def _package_merge_lengths(active: list[tuple[int, int]], max_len: int) -> dict[int, int]:
    """Exact Larmore-Hirschberg Package-Merge optimal length-limited code lengths."""
    k = len(active)
    if k == 0:
        return {}
    if k == 1:
        return {active[0][1]: 1}
    if k > (1 << max_len):
        raise ValueError(f"Cannot assign prefix codes to {k} active symbols with max_len={max_len}")

    items: list[tuple[int, list[int]]] = [(cnt, [sym]) for cnt, sym in sorted(active)]
    packages: list[tuple[int, list[int]]] = []
    for level in range(max_len):
        merged = sorted(items + packages, key=lambda x: x[0])
        if level == max_len - 1:
            lengths: dict[int, int] = {sym: 0 for _, sym in active}
            for _, syms in merged[: 2 * k - 2]:
                for sym in syms:
                    lengths[sym] += 1
            return lengths
        packages = [
            (merged[i][0] + merged[i + 1][0], merged[i][1] + merged[i + 1][1])
            for i in range(0, len(merged) - 1, 2)
        ]
    raise AssertionError("unreachable")


def build_canonical_huff8(hist16: list[int], max_len: int = 8) -> dict[str, Any]:
    """Build a valid length-limited canonical Huffman codebook over symbols ``0..15``.

    Uses exact Package-Merge so the Kraft inequality
    ``sum(2**(max_len - L_i)) <= 2**max_len`` holds for every histogram (including
    uniform, single-symbol, and Fibonacci-skewed distributions), every symbol with
    ``count > 0`` gets ``1 <= L_i <= max_len``, and ``lut256`` packs
    ``(sym << 4) | length`` indexed by the next 8 bits MSB-first.
    """
    if isinstance(max_len, bool) or not isinstance(max_len, int) or not (1 <= max_len <= 8):
        raise ValueError(f"max_len must be an int in 1..8, got {max_len!r}")
    if len(hist16) != 16:
        raise ValueError(f"hist16 must have exactly 16 entries, got {len(hist16)}")

    active: list[tuple[int, int]] = []
    total = 0
    for sym, cnt in enumerate(hist16):
        if isinstance(cnt, bool) or not isinstance(cnt, int):
            raise TypeError(f"hist16[{sym}] must be an int, got {type(cnt).__name__}")
        if cnt < 0:
            raise ValueError(f"hist16[{sym}] must be non-negative, got {cnt}")
        if cnt > 0:
            active.append((cnt, sym))
            total += cnt

    lengths = [0] * 16
    codes = [0] * 16
    lut256 = [0] * 256
    if not active:
        return {
            "lengths": lengths,
            "codes": codes,
            "lut256": lut256,
            "avg_bits": 0.0,
            "max_len": 0,
            "max_len_limit": max_len,
            "kraft_sum": 0,
            "kraft_limit": 1 << max_len,
        }

    len_map = _package_merge_lengths(active, max_len)
    for sym, clen in len_map.items():
        if not (1 <= clen <= max_len):
            raise AssertionError(f"Invalid code length {clen} for symbol {sym}")
        lengths[sym] = clen

    kraft_sum = sum(1 << (max_len - clen) for clen in lengths if clen > 0)
    kraft_limit = 1 << max_len
    if kraft_sum > kraft_limit:
        raise AssertionError(f"Kraft inequality violated: {kraft_sum} > {kraft_limit}")

    # Assign canonical MSB-first codes ordered by (length, symbol).
    code = 0
    prev_len = 0
    for sym in sorted(len_map, key=lambda s: (lengths[s], s)):
        clen = lengths[sym]
        code <<= clen - prev_len
        codes[sym] = code
        shift = 8 - clen
        entry = (sym << 4) | clen
        base = code << shift
        for suffix in range(1 << shift):
            slot = base | suffix
            if lut256[slot] != 0:
                raise AssertionError(f"HUFF8 LUT prefix collision at slot {slot}")
            lut256[slot] = entry
        code += 1
        prev_len = clen

    avg_bits = sum(hist16[s] * lengths[s] for s in range(16)) / total
    return {
        "lengths": lengths,
        "codes": codes,
        "lut256": lut256,
        "avg_bits": avg_bits,
        "max_len": max(lengths),
        "max_len_limit": max_len,
        "kraft_sum": kraft_sum,
        "kraft_limit": kraft_limit,
    }


def pack_huff8_lane_interleaved(
    nibbles_by_lane: list[list[int]],
    codebook: dict[str, Any],
) -> tuple[bytes, list[int]]:
    """Pack 32 independent MSB-first ``HUFF8`` lane streams into word-aligned ``uint32`` words.

    Returns ``(stream_bytes, lane_word_offsets)`` where ``lane_word_offsets[lane]``
    is the starting little-endian ``uint32`` word index for ``lane`` (ready for
    ``ld.global.cs.u32`` at byte offset ``lane_word_offsets[lane] * 4``). Each
    lane stores ``max(2, ceil(bits / 32) + 1)`` words so at least 32 trailing
    zero bits follow the final symbol, guaranteeing that a 2-word preload plus
    ``nbits < 32`` 64-bit refill and 8-bit peek never reads out of bounds.
    """
    if len(nibbles_by_lane) != WARP_SIZE:
        raise ValueError(f"nibbles_by_lane must contain {WARP_SIZE} lanes, got {len(nibbles_by_lane)}")
    lengths = codebook["lengths"]
    codes = codebook["codes"]
    if len(lengths) != 16 or len(codes) != 16:
        raise ValueError("codebook must have 16-entry 'lengths' and 'codes'")

    words = array(_U32_CODE)
    lane_word_offsets: list[int] = [0] * WARP_SIZE
    for lane, lane_syms in enumerate(nibbles_by_lane):
        lane_word_offsets[lane] = len(words)
        buf = 0
        nbits = 0
        lane_bits = 0
        for sym in lane_syms:
            if not (0 <= sym < 16):
                raise ValueError(f"Nibble {sym} out of range 0..15 in lane {lane}")
            clen = lengths[sym]
            if clen <= 0:
                raise ValueError(f"Symbol {sym} in lane {lane} has zero length in codebook")
            buf = (buf << clen) | codes[sym]
            nbits += clen
            lane_bits += clen
            if nbits >= 32:
                nbits -= 32
                words.append((buf >> nbits) & 0xFFFFFFFF)
                buf &= (1 << nbits) - 1
        if nbits > 0:
            words.append((buf << (32 - nbits)) & 0xFFFFFFFF)
        # Guard zero word(s): guarantees >= 32 zero pad bits and >= 2 words per lane.
        words.append(0)
        if lane_bits == 0:
            words.append(0)

    return _u32_array_to_bytes(words), lane_word_offsets


def unpack_huff8_lane_interleaved(
    stream: BufferLike,
    lane_offsets: list[int],
    symbols_per_lane: int,
    lut256: list[int],
) -> list[list[int]]:
    """Bit-exact inverse of :func:`pack_huff8_lane_interleaved` (64-bit MSB-first refill)."""
    if len(lane_offsets) != WARP_SIZE:
        raise ValueError(f"lane_offsets must have {WARP_SIZE} entries, got {len(lane_offsets)}")
    if len(lut256) != 256:
        raise ValueError(f"lut256 must have 256 entries, got {len(lut256)}")
    if isinstance(symbols_per_lane, bool) or not isinstance(symbols_per_lane, int) or symbols_per_lane < 0:
        raise ValueError(f"symbols_per_lane must be a non-negative int, got {symbols_per_lane!r}")

    raw = _as_bytes(stream, "stream")
    if len(raw) % 4 != 0:
        raise ValueError(f"stream length must be a multiple of 4 bytes, got {len(raw)}")
    if symbols_per_lane == 0:
        return [[] for _ in range(WARP_SIZE)]

    words = _u32_array_from_bytes(raw)
    n_words = len(words)
    out: list[list[int]] = []
    for lane in range(WARP_SIZE):
        w_ptr = lane_offsets[lane]
        if w_ptr < 0 or w_ptr + 2 > n_words:
            raise ValueError(f"lane_offsets[{lane}]={w_ptr} out of bounds for {n_words} u32 words")
        buf_hi = words[w_ptr]
        buf_lo = words[w_ptr + 1]
        w_ptr += 2
        nbits = 64
        lane_out = [0] * symbols_per_lane
        for i in range(symbols_per_lane):
            if nbits < 32:
                if w_ptr >= n_words:
                    raise ValueError(f"Truncated HUFF8 stream for lane {lane} at symbol {i}")
                word = words[w_ptr]
                w_ptr += 1
                buf_hi |= word >> nbits
                buf_lo = (word << (32 - nbits)) & 0xFFFFFFFF
                nbits += 32
            entry = lut256[buf_hi >> 24]
            clen = entry & 0xF
            if clen == 0 or clen > 8:
                raise ValueError(f"Invalid HUFF8 LUT entry 0x{entry:02x} in lane {lane} at symbol {i}")
            lane_out[i] = entry >> 4
            buf_hi = ((buf_hi << clen) | (buf_lo >> (32 - clen))) & 0xFFFFFFFF
            buf_lo = (buf_lo << clen) & 0xFFFFFFFF
            nbits -= clen
        out.append(lane_out)
    return out


def _validate_fn_name(fn_name: str) -> None:
    if not isinstance(fn_name, str) or not _IDENT_RE.fullmatch(fn_name):
        raise ValueError(f"Invalid PTX entry identifier: {fn_name!r}")


def emit_huff8_decode_helper_ptx(fn_name: str = "aasm_huff8_smoke_decode") -> str:
    """Emit a standalone SM 8.6 PTX kernel decoding ``N`` ``HUFF8`` symbols per lane.

    Launch geometry: 1 warp per CTA (``.reqntid 32, 1, 1``).
    Output layout: warp-coalesced ``out[i * 32 + lane]`` (``uint8`` nibble in ``0..15``).
    Stream layout: matches :func:`pack_huff8_lane_interleaved` (``lane_off`` holds
    per-lane ``uint32`` word indices; each lane has a 2-word-safe guard tail).
    """
    _validate_fn_name(fn_name)
    lut_load = [
        f"    ld.global.u8 %r_tmp, [%rd_lut_p + {k * 32}]; st.shared.u8 [%r_sm_p + {k * 32}], %r_tmp;"
        for k in range(8)
    ]
    lines = [
        ".version 8.0",
        ".target sm_86",
        ".address_size 64",
        "",
        "// Warp-parallel HUFF8 decoder (256-entry SMEM LUT, 64-bit MSB-first refill).",
        "// Zero float atomics. Output out[i * 32 + lane] = decoded nibble (0..15).",
        f".visible .entry {fn_name}(",
        "    .param .u64 p_stream,",
        "    .param .u64 p_lane_off,",
        "    .param .u64 p_lut,",
        "    .param .u64 p_out,",
        "    .param .u32 p_n_per_lane",
        ")",
        ".reqntid 32, 1, 1",
        "{",
        "    .shared .align 16 .u8 sm_lut[256];",
        "    .reg .pred %p_done, %p_refill, %p_loop;",
        "    .reg .u32 %r_n, %r_lane, %r_sbase, %r_sm_p, %r_tmp, %r_woff;",
        "    .reg .u32 %r_buf_hi, %r_buf_lo, %r_nbits, %r_i, %r_w, %r_sh;",
        "    .reg .u32 %r_idx, %r_entry, %r_sym, %r_clen;",
        "    .reg .u64 %rd_stream, %rd_lane_off, %rd_lut, %rd_out;",
        "    .reg .u64 %rd_lane, %rd_lut_p, %rd_off4, %rd_loff_p, %rd_woff_b, %rd_ptr, %rd_out_p;",
        "",
        "    ld.param.u32 %r_n, [p_n_per_lane];",
        "    setp.eq.u32 %p_done, %r_n, 0;",
        "    @%p_done bra L_DONE;",
        "",
        "    ld.param.u64 %rd_stream, [p_stream];",
        "    ld.param.u64 %rd_lane_off, [p_lane_off];",
        "    ld.param.u64 %rd_lut, [p_lut];",
        "    ld.param.u64 %rd_out, [p_out];",
        "",
        "    mov.u32 %r_lane, %tid.x;",
        "    mov.u32 %r_sbase, sm_lut;",
        "    cvt.u64.u32 %rd_lane, %r_lane;",
        "    add.u64 %rd_lut_p, %rd_lut, %rd_lane;",
        "    add.u32 %r_sm_p, %r_sbase, %r_lane;",
        *lut_load,
        "    bar.sync 0;",
        "",
        "    mul.wide.u32 %rd_off4, %r_lane, 4;",
        "    add.u64 %rd_loff_p, %rd_lane_off, %rd_off4;",
        "    ld.global.u32 %r_woff, [%rd_loff_p];",
        "    mul.wide.u32 %rd_woff_b, %r_woff, 4;",
        "    add.u64 %rd_ptr, %rd_stream, %rd_woff_b;",
        "    ld.global.cs.u32 %r_buf_hi, [%rd_ptr];",
        "    ld.global.cs.u32 %r_buf_lo, [%rd_ptr + 4];",
        "    add.u64 %rd_ptr, %rd_ptr, 8;",
        "    mov.u32 %r_nbits, 64;",
        "",
        "    add.u64 %rd_out_p, %rd_out, %rd_lane;",
        "    mov.u32 %r_i, 0;",
        "L_LOOP:",
        "    setp.lt.u32 %p_refill, %r_nbits, 32;",
        "    @!%p_refill bra L_NO_REFILL;",
        "    ld.global.cs.u32 %r_w, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_ptr, 4;",
        "    shr.u32 %r_tmp, %r_w, %r_nbits;",
        "    or.b32 %r_buf_hi, %r_buf_hi, %r_tmp;",
        "    sub.u32 %r_sh, 32, %r_nbits;",
        "    shl.b32 %r_buf_lo, %r_w, %r_sh;",
        "    add.u32 %r_nbits, %r_nbits, 32;",
        "L_NO_REFILL:",
        "    shr.u32 %r_idx, %r_buf_hi, 24;",
        "    add.u32 %r_sm_p, %r_sbase, %r_idx;",
        "    ld.shared.u8 %r_entry, [%r_sm_p];",
        "    shr.u32 %r_sym, %r_entry, 4;",
        "    and.b32 %r_clen, %r_entry, 15;",
        "    st.global.u8 [%rd_out_p], %r_sym;",
        "    shf.l.clamp.b32 %r_buf_hi, %r_buf_lo, %r_buf_hi, %r_clen;",
        "    shl.b32 %r_buf_lo, %r_buf_lo, %r_clen;",
        "    sub.u32 %r_nbits, %r_nbits, %r_clen;",
        "    add.u64 %rd_out_p, %rd_out_p, 32;",
        "    add.u32 %r_i, %r_i, 1;",
        "    setp.lt.u32 %p_loop, %r_i, %r_n;",
        "    @%p_loop bra L_LOOP;",
        "L_DONE:",
        "    ret;",
        "}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. Codec 3 — W8_HI4_HUFF_LO4_RAW (lossless uint8 split codec)
# ---------------------------------------------------------------------------


def pack_w8_hi4_huff(
    data_u8: BufferLike,
    codebook: dict[str, Any],
) -> tuple[bytes, bytes, list[int]]:
    """Pack ``uint8`` weights into ``HUFF8``-coded ``hi4`` + raw ``lo4`` (32-lane interleaved).

    Byte ``idx`` is assigned to ``lane = idx & 31`` at slot ``i = idx >> 5``.
    - ``hi4_stream``: 32-lane word-aligned ``HUFF8`` bitstream of ``u >> 4``.
    - ``lo4_packed``: little-endian ``uint32`` words at ``word_idx * 32 + lane``
      (128-byte warp-coalesced), each holding 8 consecutive ``u & 0xF`` nibbles
      LSB-first (nibble ``j`` at bits ``[4*j, 4*j + 3]``).
    - ``lane_offsets``: 32 ``uint32`` word offsets into ``hi4_stream``.
    """
    data = _as_bytes(data_u8, "data_u8")
    n = len(data)
    if n == 0:
        return b"", b"", [0] * WARP_SIZE

    lengths = codebook["lengths"]
    active_syms = [s for s in range(16) if lengths[s] > 0]
    if not active_syms:
        raise ValueError("HUFF8 codebook has no active symbols")
    pad_hi4 = min(active_syms, key=lambda s: (lengths[s], s))

    per_lane = (n + WARP_SIZE - 1) // WARP_SIZE
    words_per_lane = (per_lane + 7) // 8
    hi4_by_lane: list[list[int]] = [[pad_hi4] * per_lane for _ in range(WARP_SIZE)]
    lo_words = array(_U32_CODE, [0]) * (words_per_lane * WARP_SIZE)

    for lane in range(WARP_SIZE):
        hi_lane = hi4_by_lane[lane]
        lane_bytes = data[lane::WARP_SIZE]
        for w in range(words_per_lane):
            i0 = w << 3
            chunk = lane_bytes[i0 : i0 + 8]
            word = 0
            for j, b in enumerate(chunk):
                hi_lane[i0 + j] = b >> 4
                word |= (b & 0xF) << (j << 2)
            lo_words[(w << 5) | lane] = word

    hi4_stream, lane_offsets = pack_huff8_lane_interleaved(hi4_by_lane, codebook)
    return hi4_stream, _u32_array_to_bytes(lo_words), lane_offsets


def unpack_w8_hi4_huff(
    hi4_stream: BufferLike,
    lo4_packed: BufferLike,
    lane_offsets: list[int],
    count: int,
    lut256: list[int],
) -> bytes:
    """Bit-exact inverse of :func:`pack_w8_hi4_huff`."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count must be a non-negative int, got {count!r}")
    if count == 0:
        return b""

    per_lane = (count + WARP_SIZE - 1) // WARP_SIZE
    words_per_lane = (per_lane + 7) // 8
    need_lo_bytes = words_per_lane * WARP_SIZE * 4
    lo_raw = _as_bytes(lo4_packed, "lo4_packed")
    if len(lo_raw) % 4 != 0:
        raise ValueError(f"lo4_packed length must be a multiple of 4 bytes, got {len(lo_raw)}")
    if len(lo_raw) < need_lo_bytes:
        raise ValueError(f"lo4_packed buffer too short: need {need_lo_bytes} bytes, got {len(lo_raw)}")

    hi4_by_lane = unpack_huff8_lane_interleaved(hi4_stream, lane_offsets, per_lane, lut256)
    lo_words = _u32_array_from_bytes(lo_raw[:need_lo_bytes])
    out = bytearray(count)
    for lane in range(WARP_SIZE):
        hi_lane = hi4_by_lane[lane]
        lo_w = 0
        for i in range(per_lane):
            if (i & 7) == 0:
                lo_w = lo_words[((i >> 3) << 5) | lane]
            pos = (i << 5) | lane
            if pos < count:
                out[pos] = (hi_lane[i] << 4) | (lo_w & 0xF)
            lo_w >>= 4
    return bytes(out)


def emit_w8_hi4_huff_smoke_ptx(fn_name: str = "aasm_w8_hi4_huff_smoke_decode") -> str:
    """Emit a standalone SM 8.6 PTX kernel decoding ``W8_HI4_HUFF_LO4_RAW`` bytes.

    Launch geometry: 1 warp per CTA (``.reqntid 32, 1, 1``). Decodes ``p_count``
    bytes with 1 SMEM LUT lookup per byte and one 128-byte coalesced ``lo4``
    ``ld.global.cs.u32`` load per 8 iterations.
    """
    _validate_fn_name(fn_name)
    lut_load = [
        f"    ld.global.u8 %r_tmp, [%rd_lut_p + {k * 32}]; st.shared.u8 [%r_sm_p + {k * 32}], %r_tmp;"
        for k in range(8)
    ]
    lines = [
        ".version 8.0",
        ".target sm_86",
        ".address_size 64",
        "",
        "// Warp-parallel W8_HI4_HUFF_LO4_RAW decoder (1 SMEM LUT lookup/byte, coalesced lo4).",
        "// Zero float atomics. Writes exact p_count decoded uint8 bytes to p_out.",
        f".visible .entry {fn_name}(",
        "    .param .u64 p_hi4_stream,",
        "    .param .u64 p_lo4_packed,",
        "    .param .u64 p_lane_off,",
        "    .param .u64 p_lut,",
        "    .param .u64 p_out,",
        "    .param .u32 p_count",
        ")",
        ".reqntid 32, 1, 1",
        "{",
        "    .shared .align 16 .u8 sm_lut[256];",
        "    .reg .pred %p_done, %p_refill, %p_lo, %p_store, %p_loop;",
        "    .reg .u32 %r_count, %r_n, %r_lane, %r_sbase, %r_sm_p, %r_tmp, %r_woff;",
        "    .reg .u32 %r_buf_hi, %r_buf_lo, %r_nbits, %r_i, %r_w, %r_sh;",
        "    .reg .u32 %r_idx, %r_entry, %r_sym, %r_clen, %r_lo_w, %r_lo_nib, %r_val, %r_pos;",
        "    .reg .u64 %rd_hi4, %rd_lo4, %rd_lane_off, %rd_lut, %rd_out;",
        "    .reg .u64 %rd_lane, %rd_lut_p, %rd_off4, %rd_loff_p, %rd_woff_b, %rd_ptr, %rd_lo_p, %rd_out_p;",
        "",
        "    ld.param.u32 %r_count, [p_count];",
        "    setp.eq.u32 %p_done, %r_count, 0;",
        "    @%p_done bra L_DONE;",
        "",
        "    add.u32 %r_tmp, %r_count, 31;",
        "    shr.u32 %r_n, %r_tmp, 5;",
        "    ld.param.u64 %rd_hi4, [p_hi4_stream];",
        "    ld.param.u64 %rd_lo4, [p_lo4_packed];",
        "    ld.param.u64 %rd_lane_off, [p_lane_off];",
        "    ld.param.u64 %rd_lut, [p_lut];",
        "    ld.param.u64 %rd_out, [p_out];",
        "",
        "    mov.u32 %r_lane, %tid.x;",
        "    mov.u32 %r_sbase, sm_lut;",
        "    cvt.u64.u32 %rd_lane, %r_lane;",
        "    add.u64 %rd_lut_p, %rd_lut, %rd_lane;",
        "    add.u32 %r_sm_p, %r_sbase, %r_lane;",
        *lut_load,
        "    bar.sync 0;",
        "",
        "    mul.wide.u32 %rd_off4, %r_lane, 4;",
        "    add.u64 %rd_loff_p, %rd_lane_off, %rd_off4;",
        "    ld.global.u32 %r_woff, [%rd_loff_p];",
        "    mul.wide.u32 %rd_woff_b, %r_woff, 4;",
        "    add.u64 %rd_ptr, %rd_hi4, %rd_woff_b;",
        "    ld.global.cs.u32 %r_buf_hi, [%rd_ptr];",
        "    ld.global.cs.u32 %r_buf_lo, [%rd_ptr + 4];",
        "    add.u64 %rd_ptr, %rd_ptr, 8;",
        "    mov.u32 %r_nbits, 64;",
        "",
        "    add.u64 %rd_lo_p, %rd_lo4, %rd_off4;",
        "    add.u64 %rd_out_p, %rd_out, %rd_lane;",
        "    mov.u32 %r_lo_w, 0;",
        "    mov.u32 %r_i, 0;",
        "L_LOOP:",
        "    setp.lt.u32 %p_refill, %r_nbits, 32;",
        "    @!%p_refill bra L_NO_REFILL;",
        "    ld.global.cs.u32 %r_w, [%rd_ptr];",
        "    add.u64 %rd_ptr, %rd_ptr, 4;",
        "    shr.u32 %r_tmp, %r_w, %r_nbits;",
        "    or.b32 %r_buf_hi, %r_buf_hi, %r_tmp;",
        "    sub.u32 %r_sh, 32, %r_nbits;",
        "    shl.b32 %r_buf_lo, %r_w, %r_sh;",
        "    add.u32 %r_nbits, %r_nbits, 32;",
        "L_NO_REFILL:",
        "    and.b32 %r_tmp, %r_i, 7;",
        "    setp.eq.u32 %p_lo, %r_tmp, 0;",
        "    @!%p_lo bra L_NO_LO;",
        "    ld.global.cs.u32 %r_lo_w, [%rd_lo_p];",
        "    add.u64 %rd_lo_p, %rd_lo_p, 128;",
        "L_NO_LO:",
        "    shr.u32 %r_idx, %r_buf_hi, 24;",
        "    add.u32 %r_sm_p, %r_sbase, %r_idx;",
        "    ld.shared.u8 %r_entry, [%r_sm_p];",
        "    shr.u32 %r_sym, %r_entry, 4;",
        "    and.b32 %r_clen, %r_entry, 15;",
        "    shl.b32 %r_val, %r_sym, 4;",
        "    and.b32 %r_lo_nib, %r_lo_w, 15;",
        "    or.b32 %r_val, %r_val, %r_lo_nib;",
        "    shr.u32 %r_lo_w, %r_lo_w, 4;",
        "    shl.b32 %r_pos, %r_i, 5;",
        "    or.b32 %r_pos, %r_pos, %r_lane;",
        "    setp.lt.u32 %p_store, %r_pos, %r_count;",
        "    @%p_store st.global.u8 [%rd_out_p], %r_val;",
        "    shf.l.clamp.b32 %r_buf_hi, %r_buf_lo, %r_buf_hi, %r_clen;",
        "    shl.b32 %r_buf_lo, %r_buf_lo, %r_clen;",
        "    sub.u32 %r_nbits, %r_nbits, %r_clen;",
        "    add.u64 %rd_out_p, %rd_out_p, 32;",
        "    add.u32 %r_i, %r_i, 1;",
        "    setp.lt.u32 %p_loop, %r_i, %r_n;",
        "    @%p_loop bra L_LOOP;",
        "L_DONE:",
        "    ret;",
        "}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 5. GPU-Free Self-Test
# ---------------------------------------------------------------------------


def _check_ptx_kernel_smoke(ptx: str, fn_name: str) -> bool:
    """Offline structural check for emitted SM 8.6 PTX kernels (ASCII, regs, labels, no fp atomics)."""
    try:
        ptx.encode("ascii")
    except UnicodeEncodeError:
        return False

    required = (
        ".version 8.0",
        ".target sm_86",
        ".address_size 64",
        f".visible .entry {fn_name}(",
        ".reqntid 32, 1, 1",
        ".shared .align 16 .u8 sm_lut[256];",
        "ld.global.cs.u32",
        "shf.l.clamp.b32",
        "bar.sync 0;",
        "ret;",
    )
    if not all(tok in ptx for tok in required):
        return False
    if ptx.count("{") != 1 or ptx.count("}") != 1 or ptx.index("{") > ptx.index("}"):
        return False
    if _FLOAT_ATOMIC_RE.search(ptx):
        return False

    declared: set[str] = set()
    used: set[str] = set()
    defined_labels: set[str] = set()
    branch_targets: set[str] = set()
    for raw_line in ptx.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith(".reg "):
            for tok in re.findall(r"%[A-Za-z_][A-Za-z0-9_]*(?:<\d+>)?", line):
                if "<" in tok:
                    base, rest = tok.split("<", 1)
                    for idx in range(int(rest[:-1])):
                        declared.add(f"{base}{idx}")
                else:
                    declared.add(tok)
            continue
        label_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", line)
        if label_match:
            defined_labels.add(label_match.group(1))
            line = label_match.group(2).strip()
            if not line:
                continue
        for m in re.finditer(r"\bbra(?:\.uni)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", line):
            branch_targets.add(m.group(1))
        for tok in _REG_TOKEN_RE.findall(line):
            if tok not in _SPECIAL_REGS:
                used.add(tok)

    return branch_targets.issubset(defined_labels) and used.issubset(declared)


def _check_huff8_case(hist16: list[int], rng: random.Random, *, n_per_lane: int = 128) -> tuple[bool, int]:
    cb = build_canonical_huff8(hist16, max_len=8)
    lengths = cb["lengths"]
    active = [s for s in range(16) if hist16[s] > 0]
    if not all(1 <= lengths[s] <= 8 for s in active):
        return False, cb["max_len"]
    if not all(lengths[s] == 0 for s in range(16) if hist16[s] == 0):
        return False, cb["max_len"]
    if len(active) == 16 and cb["max_len"] < 4:
        return False, cb["max_len"]
    kraft = sum(1 << (8 - lengths[s]) for s in active)
    if kraft > 256 or cb["max_len"] > 8:
        return False, cb["max_len"]
    weights = [hist16[s] for s in active]
    lanes = [rng.choices(active, weights=weights, k=n_per_lane) for _ in range(WARP_SIZE)]
    # Guarantee every active symbol appears at least once in lane 0 when n_per_lane permits.
    if n_per_lane >= len(active):
        lanes[0][: len(active)] = active
    stream, offsets = pack_huff8_lane_interleaved(lanes, cb)
    decoded = unpack_huff8_lane_interleaved(stream, offsets, n_per_lane, cb["lut256"])
    return decoded == lanes, cb["max_len"]


def verify_entropy_primitives() -> dict[str, Any]:
    """GPU-free deterministic self-test for all entropy analysis, codec, and PTX helpers."""
    rng = random.Random(42)

    shannon_ok = (
        shannon_entropy_bits([]) == 0.0
        and shannon_entropy_bits([0, 0, 5, 0]) == 0.0
        and math.isclose(shannon_entropy_bits([1] * 16), 4.0, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(shannon_entropy_bits({0: 1, 1: 1, 2: 2}), 1.5, rel_tol=1e-12, abs_tol=1e-12)
    )

    # Analyze all 5 supported formats.
    nv_res = analyze_tensor_entropy(bytes([0x77] * 64 + [0x01] * 4), "nvfp4_e2m1")
    w4_res = analyze_tensor_entropy([10] * 16, "w4_u4")
    e4_res = analyze_tensor_entropy(bytes(range(40, 100)), "e4m3_scale", group_size=16)
    w8_res = analyze_tensor_entropy(bytes([120, 121, 128, 129] * 64), "w8_u8")
    bf_vals = array(_U16_CODE, [(0 << 15) | (115 << 7) | (i & 0x7F) for i in range(128)])
    if _IS_BIG_ENDIAN:
        bf_vals.byteswap()
    bf_res = analyze_tensor_entropy(bf_vals.tobytes(), "bf16_u16")
    analyze_ok = (
        nv_res["raw_bpw"] == 4.0 and nv_res["recommended_codec"] == "HUFF8"
        and math.isclose(w4_res["shannon_bpw"], 4.0, abs_tol=1e-12) and w4_res["recommended_codec"] == "raw"
        and e4_res["raw_bpw"] == 8.0 and e4_res["sign_bit_zero_frac"] == 1.0
        and e4_res["span"] == 59 and e4_res["recommended_codec"] == "E4M3_NBIT"
        and e4_res["estimated_codec_bpw"] == 6.0 and e4_res["group_size"] == 16
        and w8_res["raw_bpw"] == 8.0 and "hi4_shannon_bpw" in w8_res and "lo4_shannon_bpw" in w8_res
        and w8_res["recommended_codec"] == "W8_HI4_HUFF_LO4_RAW"
        and bf_res["raw_bpw"] == 16.0 and bf_res["recommended_codec"] == "BF16_12BIT_LOSSLESS"
    )

    # E4M3_NBIT roundtrip across bits = 1..8.
    e4m3_ok = True
    for bps in range(1, 9):
        span = 0 if bps == 1 else (1 << (bps - 1))
        base = 0 if bps == 8 else 17
        hi = min(255, base + (1 << bps) - 1)
        if bps == 1:
            vals = bytes([base] * 137)
        else:
            vals = bytes([base, base + span, hi] + [rng.randint(base, hi) for _ in range(134)])
        packed, got_base, got_bps = pack_e4m3_nbit(vals)
        if got_bps != bps or got_base != min(vals):
            e4m3_ok = False
        if unpack_e4m3_nbit(packed, len(vals), got_base, got_bps) != vals:
            e4m3_ok = False
    # Also confirm span=1 -> 1-bit and empty roundtrip.
    p1, b1, w1 = pack_e4m3_nbit(bytes([200, 201, 200] * 17))
    if (b1, w1) != (200, 1) or unpack_e4m3_nbit(p1, 51, b1, w1) != bytes([200, 201, 200] * 17):
        e4m3_ok = False
    p0, b0, w0 = pack_e4m3_nbit(b"")
    if (p0, b0, w0) != (b"", 0, 1) or unpack_e4m3_nbit(p0, 0, b0, w0) != b"":
        e4m3_ok = False

    # HUFF8 Kraft inequality + roundtrip on uniform, Gaussian, single-symbol, and Fibonacci-like.
    uniform_hist = [100] * 16
    gauss_hist = [1, 3, 10, 30, 80, 180, 340, 500, 500, 340, 180, 80, 30, 10, 3, 1]
    single_hist = [0] * 11 + [999] + [0] * 4
    fib_hist = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]

    huff_uniform_ok, _ = _check_huff8_case(uniform_hist, rng)
    huff_gauss_ok, _ = _check_huff8_case(gauss_hist, rng)
    huff_single_ok, _ = _check_huff8_case(single_hist, rng)
    huff_fib_ok, fib_max_len = _check_huff8_case(fib_hist, rng)

    # W8_HI4_HUFF_LO4_RAW roundtrip + compression checks.
    # Note: i.i.d. N(128, 30^2) has Shannon entropy 0.5*log2(2*pi*e*900) ~= 6.956 bpw,
    # so no lossless codec can achieve < 6.5 bpw at sigma=30. We verify sigma=30 stays
    # within 0.35 bpw of its Shannon limit, and sigma=18 (hi4 H ~= 2.27 bpw, typical
    # W8_G128 scale) stays strictly below 6.5 bpw.
    def _bench_w8_gauss(sigma: float, count: int) -> tuple[bool, float, float]:
        samples = bytes(max(0, min(255, int(round(128.0 + rng.gauss(0.0, sigma))))) for _ in range(count))
        hi_hist = [0] * 16
        for b in samples:
            hi_hist[b >> 4] += 1
        cb = build_canonical_huff8(hi_hist, max_len=8)
        hi_s, lo_p, loffs = pack_w8_hi4_huff(samples, cb)
        rec = unpack_w8_hi4_huff(hi_s, lo_p, loffs, len(samples), cb["lut256"])
        bpw = (len(hi_s) + len(lo_p)) * 8.0 / len(samples)
        shannon = shannon_entropy_bits(_byte_hist_256(samples))
        return rec == samples, bpw, shannon

    s18_ok, s18_bpw, _ = _bench_w8_gauss(18.0, 32 * 512)
    s30_ok, s30_bpw, s30_shannon = _bench_w8_gauss(30.0, 32 * 512)
    w8_roundtrip_ok = s18_ok and s30_ok
    w8_s18_ok = s18_bpw < 6.5
    w8_s30_ok = s30_bpw < s30_shannon + 0.35

    # PTX smoke checks.
    ptx_e4m3_ok = True
    for bps in (4, 5, 6, 7):
        for cnt in (1, 8):
            snip = emit_e4m3_nbit_decode_ptx(bps, cnt)
            if (
                "shf.r.clamp.b32" not in snip
                or "and.b32" not in snip
                or "add.u32" not in snip
                or re.search(r"\bbra\b", snip) is not None
            ):
                ptx_e4m3_ok = False
    ptx_huff_ok = _check_ptx_kernel_smoke(emit_huff8_decode_helper_ptx(), "aasm_huff8_smoke_decode")
    ptx_w8_ok = _check_ptx_kernel_smoke(emit_w8_hi4_huff_smoke_ptx(), "aasm_w8_hi4_huff_smoke_decode")

    checks = {
        "shannon_entropy_ok": shannon_ok,
        "analyze_all_formats_ok": analyze_ok,
        "e4m3_nbit_roundtrip_1_to_8_ok": e4m3_ok,
        "huff8_uniform_ok": huff_uniform_ok,
        "huff8_gaussian_ok": huff_gauss_ok,
        "huff8_single_symbol_ok": huff_single_ok,
        "huff8_fibonacci_ok": huff_fib_ok,
        "w8_hi4_huff_roundtrip_ok": w8_roundtrip_ok,
        "w8_hi4_huff_sigma18_under_6_5_bpw_ok": w8_s18_ok,
        "w8_hi4_huff_sigma30_near_shannon_ok": w8_s30_ok,
        "ptx_e4m3_snippets_ok": ptx_e4m3_ok,
        "ptx_huff8_kernel_ok": ptx_huff_ok,
        "ptx_w8_hi4_kernel_ok": ptx_w8_ok,
    }
    return {
        "ok": all(checks.values()),
        **checks,
        "huff8_fibonacci_max_len": fib_max_len,
        "w8_sigma18_bpw": round(s18_bpw, 4),
        "w8_sigma30_bpw": round(s30_bpw, 4),
        "w8_sigma30_shannon_bpw": round(s30_shannon, 4),
    }


__all__ = [
    "SUPPORTED_FORMATS",
    "WARP_SIZE",
    "analyze_tensor_entropy",
    "build_canonical_huff8",
    "emit_e4m3_nbit_decode_ptx",
    "emit_huff8_decode_helper_ptx",
    "emit_w8_hi4_huff_smoke_ptx",
    "pack_e4m3_nbit",
    "pack_huff8_lane_interleaved",
    "pack_w8_hi4_huff",
    "shannon_entropy_bits",
    "unpack_e4m3_nbit",
    "unpack_huff8_lane_interleaved",
    "unpack_w8_hi4_huff",
    "verify_entropy_primitives",
]
