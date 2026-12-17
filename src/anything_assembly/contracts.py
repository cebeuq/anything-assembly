"""aasm-contract/1 and aasm-exec/1: schemas, exact array comparison and the trusted contract registry.

A *contract* says what a GPU region must compute: named typed buffers plus a
reference oracle and a tolerance policy. A *plan* says how a candidate computes it:
compiled images and an ordered list of kernel launches. Contract + plan (+ run
settings) form an ``aasm-exec/1`` program, executed by ``aasm_run exec``.

This module is the referee-owned source of truth for

* the wire schemas (validated to the same limits as the native runner),
* ``compare_arrays``: full-precision element-wise comparison,
* the built-in contract registry: hidden input generators and FP64 reference
  oracles the candidate cannot edit, each identified by a hash of its own source,
* the ``self-attested`` lane for user-supplied oracle code, which is never
  publishable and never packable.

Python standard library only. NumPy, when importable, only accelerates matrix
products in the oracles.
"""

from __future__ import annotations

import array as _array
import ast
import bisect
import functools
import hashlib
import inspect
import json
import linecache
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from operator import add as _op_add
from operator import mul as _op_mul
from operator import sub as _op_sub
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

try:
    from anything_assembly.crypto import canonical_json_bytes, hash_canonical
except ImportError:  # flat layout next to crypto.py
    from crypto import canonical_json_bytes, hash_canonical  # type: ignore[no-redef]

CONTRACT_VERSION = "aasm-contract/1"
EXEC_VERSION = "aasm-exec/1"

TRUST_BUILTIN = "trusted-builtin"
TRUST_SELF_ATTESTED = "self-attested"

ROLES: tuple[str, ...] = ("in", "out", "inout", "state", "weight")
WRITABLE_ROLES: frozenset[str] = frozenset({"out", "inout", "state"})
FIXTURE_ROLES: frozenset[str] = frozenset({"in", "inout", "state", "weight"})
AXES: tuple[str, ...] = ("static", "step")
MODES: tuple[str, ...] = ("verify", "bench", "publish")
CACHE_MODES: tuple[str, ...] = ("deployment", "displaced")
LAUNCH_KINDS: tuple[str, ...] = ("normal", "cooperative")
NONFINITE_POLICIES: tuple[str, ...] = ("forbid", "match_exact")

# Limits shared with the native runner (runner/libaasm.c).
MAX_RANK = 8
MAX_DIM = 2**32 - 1
MAX_BYTES = 2**53 - 1
MAX_BUFFERS = 1024
MAX_PARAMS = 256
MAX_CALLS = 1 << 24
MAX_IMAGES = 1024
MAX_NAME = 64
INT_MAX = 2**31 - 1

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_TARGET_RE = re.compile(r"^sm_(\d{2,3})([af]?)$")
_ALIGNMENTS: frozenset[int] = frozenset({1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096})


class ContractError(ValueError):
    """A contract, plan, run block or array is invalid. ``code`` is machine readable."""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


# ======================================================================================
# Data types and raw little-endian codecs
# ======================================================================================


@dataclass(frozen=True)
class DTypeInfo:
    name: str
    itemsize: int
    kind: str  # "u" unsigned int, "i" signed int, "f" float, "b" bool
    code: str  # array / struct type code ("" for formats decoded by hand)


DTYPES: dict[str, DTypeInfo] = {
    "u8": DTypeInfo("u8", 1, "u", "B"),
    "i8": DTypeInfo("i8", 1, "i", "b"),
    "u16": DTypeInfo("u16", 2, "u", "H"),
    "i16": DTypeInfo("i16", 2, "i", "h"),
    "u32": DTypeInfo("u32", 4, "u", "I"),
    "i32": DTypeInfo("i32", 4, "i", "i"),
    "u64": DTypeInfo("u64", 8, "u", "Q"),
    "i64": DTypeInfo("i64", 8, "i", "q"),
    "f16": DTypeInfo("f16", 2, "f", "e"),
    "bf16": DTypeInfo("bf16", 2, "f", ""),
    "f32": DTypeInfo("f32", 4, "f", "f"),
    "f64": DTypeInfo("f64", 8, "f", "d"),
    "e4m3fn": DTypeInfo("e4m3fn", 1, "f", ""),
    "e5m2": DTypeInfo("e5m2", 1, "f", ""),
    "bool": DTypeInfo("bool", 1, "b", "B"),
}

_NUMPY_NAMES: dict[str, str] = {
    "uint8": "u8", "int8": "i8", "uint16": "u16", "int16": "i16", "uint32": "u32", "int32": "i32",
    "uint64": "u64", "int64": "i64", "float16": "f16", "float32": "f32", "float64": "f64", "bool": "bool",
    "bfloat16": "bf16",
}

_BIG_ENDIAN = sys.byteorder == "big"


def dtype_info(dtype: str) -> DTypeInfo:
    info = DTYPES.get(dtype)
    if info is None:
        raise ContractError(f"unknown dtype {dtype!r}; expected one of {', '.join(DTYPES)}", "invalid_dtype")
    return info


def _decode_fp8_table(fmt: str) -> list[float]:
    table: list[float] = []
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        if fmt == "e4m3fn":
            exp, mant = (byte >> 3) & 0xF, byte & 0x7
            if exp == 0xF and mant == 0x7:
                value = math.nan
            elif exp == 0:
                value = sign * mant * 2.0**-9
            else:
                value = sign * (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
        else:  # e5m2
            exp, mant = (byte >> 2) & 0x1F, byte & 0x3
            if exp == 0x1F:
                value = sign * math.inf if mant == 0 else math.nan
            elif exp == 0:
                value = sign * mant * 2.0**-16
            else:
                value = sign * (1.0 + mant / 4.0) * 2.0 ** (exp - 15)
        table.append(value)
    return table


_FP8_DECODE: dict[str, list[float]] = {"e4m3fn": _decode_fp8_table("e4m3fn"), "e5m2": _decode_fp8_table("e5m2")}
# Sorted finite non-negative magnitudes with their codes, for nearest-value encoding.
_FP8_ENCODE: dict[str, tuple[list[float], list[int]]] = {}
for _fmt, _table in _FP8_DECODE.items():
    _pairs = sorted((v, c) for c, v in enumerate(_table[:128]) if math.isfinite(v))
    _FP8_ENCODE[_fmt] = ([p[0] for p in _pairs], [p[1] for p in _pairs])


def _array_from_le(code: str, data: bytes) -> _array.array:
    arr = _array.array(code)
    arr.frombytes(data)
    if _BIG_ENDIAN:
        arr.byteswap()
    return arr


def _array_to_le(arr: _array.array) -> bytes:
    if _BIG_ENDIAN:
        arr = _array.array(arr.typecode, arr)
        arr.byteswap()
    return arr.tobytes()


def decode_values(dtype: str, data: bytes | bytearray | memoryview) -> Sequence[Any]:
    """Decode raw little-endian bytes into Python ints (integer/bool dtypes) or floats.

    Returns a compact sequence (``array`` or list). Every supported float format is
    a subset of FP64, so decoding is exact.
    """
    info = dtype_info(dtype)
    raw = bytes(data)
    if len(raw) % info.itemsize:
        raise ContractError(f"{len(raw)} bytes is not a whole number of {dtype} elements", "shape_mismatch")
    n = len(raw) // info.itemsize
    if dtype in _FP8_DECODE:
        table = _FP8_DECODE[dtype]
        return _array.array("f", [table[b] for b in raw])
    if dtype == "f16":
        return _array.array("f", struct.unpack(f"<{n}e", raw))
    if dtype == "bf16":
        halves = _array_from_le("H", raw)
        words = _array.array("I", [h << 16 for h in halves])
        return _array.array("f", words.tobytes())
    return _array_from_le(info.code, raw)


def _round_to_bf16(x: float) -> int:
    """Correctly rounded (nearest, ties to even) bfloat16 bit pattern of an FP64 value."""
    if x != x:
        return 0x7FC0
    sign = 0x8000 if math.copysign(1.0, x) < 0 else 0
    mag = abs(x)
    if mag == 0.0:
        return sign
    if math.isinf(mag):
        return sign | 0x7F80
    mant, exp = math.frexp(mag)  # mag = mant * 2**exp, 0.5 <= mant < 1
    e = exp - 1  # unbiased exponent of the leading bit
    if e < -126:
        shift = -126 - 7  # subnormal spacing 2**-133
        q = Fraction(mag) / Fraction(2) ** shift
        scaled = _round_half_even(q)
        if scaled >= 128:  # rounded up into the normal range
            return sign | (1 << 7)
        return sign | scaled
    q = Fraction(mag) / Fraction(2) ** (e - 7)  # in [128, 256)
    scaled = _round_half_even(q)
    if scaled == 256:
        scaled, e = 128, e + 1
    if e > 127:
        return sign | 0x7F80
    return sign | ((e + 127) << 7) | (scaled - 128)


def _round_half_even(q: Fraction) -> int:
    floor = q.numerator // q.denominator
    rem = q - floor
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and floor % 2 == 1):
        return floor + 1
    return floor


def _encode_fp8(fmt: str, x: float) -> int:
    if x != x:
        return 0x7F if fmt == "e4m3fn" else 0x7E
    sign = 0x80 if math.copysign(1.0, x) < 0 else 0
    mag = abs(x)
    values, codes = _FP8_ENCODE[fmt]
    top = values[-1]
    if mag >= top:
        if fmt == "e4m3fn":
            return sign | codes[-1]  # no infinity: saturate
        overflow_at = top + (top - values[-2]) / 2.0
        return sign | (0x7C if mag >= overflow_at else codes[-1])
    idx = bisect.bisect_left(values, mag)
    if values[idx] == mag:
        return sign | codes[idx]
    lo, hi = values[idx - 1], values[idx]
    mid = (lo + hi) / 2.0
    if mag < mid:
        return sign | codes[idx - 1]
    if mag > mid:
        return sign | codes[idx]
    return sign | (codes[idx - 1] if codes[idx - 1] % 2 == 0 else codes[idx])


_F16_OVERFLOW = 65520.0  # first magnitude that rounds to infinity in binary16


def encode_values(dtype: str, values: Iterable[Any]) -> bytes:
    """Encode Python numbers as raw little-endian ``dtype`` bytes.

    Floats are rounded to nearest (ties to even); values beyond the format's range
    become infinities (``e4m3fn`` saturates, it has none). Integers must be in range.
    """
    info = dtype_info(dtype)
    vals = values if isinstance(values, (list, tuple, _array.array)) else list(values)
    if info.kind in "ui":
        try:
            return _array_to_le(_array.array(info.code, vals))
        except (OverflowError, TypeError) as exc:
            raise ContractError(f"value out of range for {dtype}: {exc}", "invalid_value") from exc
    if info.kind == "b":
        return bytes(1 if v else 0 for v in vals)
    if dtype == "f64":
        return _array_to_le(_array.array("d", vals))
    if dtype == "f32":
        return _array_to_le(_array.array("f", vals))
    if dtype == "f16":
        clipped = [
            (math.copysign(math.inf, v) if (v == v and abs(v) >= _F16_OVERFLOW) else v) for v in vals
        ]
        return struct.pack(f"<{len(clipped)}e", *clipped)
    if dtype == "bf16":
        return _array_to_le(_array.array("H", [_round_to_bf16(float(v)) for v in vals]))
    return bytes(_encode_fp8(dtype, float(v)) for v in vals)


def round_values(dtype: str, values: Iterable[Any]) -> Sequence[Any]:
    """Round ``values`` to ``dtype`` and return them as exact FP64 values (or ints)."""
    return decode_values(dtype, encode_values(dtype, values))


def _shape_size(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


class TypedArray:
    """An immutable n-dimensional array: dtype name, shape and raw little-endian bytes."""

    __slots__ = ("dtype", "shape", "data", "_values")

    def __init__(self, dtype: str, shape: Sequence[int], data: bytes | bytearray | memoryview) -> None:
        info = dtype_info(dtype)
        shp = tuple(int(d) for d in shape)
        if any(d < 0 for d in shp):
            raise ContractError(f"negative dimension in shape {list(shp)}", "invalid_shape")
        raw = bytes(data)
        expected = _shape_size(shp) * info.itemsize
        if len(raw) != expected:
            raise ContractError(
                f"{dtype}{list(shp)} needs {expected} bytes but {len(raw)} were given", "shape_mismatch"
            )
        self.dtype = dtype
        self.shape = shp
        self.data = raw
        self._values: Sequence[Any] | None = None

    @classmethod
    def from_values(cls, dtype: str, shape: Sequence[int], values: Iterable[Any]) -> "TypedArray":
        return cls(dtype, shape, encode_values(dtype, values))

    @property
    def size(self) -> int:
        return _shape_size(self.shape)

    @property
    def nbytes(self) -> int:
        return len(self.data)

    def values(self) -> Sequence[Any]:
        """Flat row-major element sequence (cached; do not mutate)."""
        if self._values is None:
            self._values = decode_values(self.dtype, self.data)
        return self._values

    def tobytes(self) -> bytes:
        return self.data

    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    def __repr__(self) -> str:
        return f"TypedArray({self.dtype}{list(self.shape)}, {self.nbytes} bytes)"


def as_typed_array(obj: Any) -> TypedArray:
    """Accept a :class:`TypedArray` or any array exposing ``dtype``, ``shape`` and ``tobytes()``.

    Nothing is cast or reshaped: the object's own dtype and shape are kept.
    """
    if isinstance(obj, TypedArray):
        return obj
    if hasattr(obj, "dtype") and hasattr(obj, "shape") and hasattr(obj, "tobytes"):
        raw_name = getattr(obj.dtype, "name", None) or str(obj.dtype)
        name = _NUMPY_NAMES.get(raw_name, raw_name)
        byteorder = getattr(obj.dtype, "byteorder", "=")
        if byteorder == ">" or (byteorder == "=" and _BIG_ENDIAN):
            obj = obj.byteswap()
        return TypedArray(name, tuple(obj.shape), obj.tobytes())
    raise ContractError(f"cannot interpret {type(obj).__name__} as a typed array", "invalid_array")


# ======================================================================================
# Full-precision comparison
# ======================================================================================

_SUMPROD = getattr(math, "sumprod", None)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    if _SUMPROD is not None:
        return _SUMPROD(a, b)
    return math.fsum(map(_op_mul, a, b))


def _ordered_bits(dtype: str, value_bytes: bytes) -> int | None:
    """Map a float bit pattern to an integer whose differences count units in the last place."""
    width = len(value_bytes) * 8
    bits = int.from_bytes(value_bytes, "little")
    sign = bits >> (width - 1)
    mag = bits & ((1 << (width - 1)) - 1)
    return -mag if sign else mag


def ulp_distance(dtype: str, got_bytes: bytes, ref_bytes: bytes) -> int | None:
    """Units-in-the-last-place between two finite values of an IEEE-style float dtype."""
    if dtype_info(dtype).kind != "f":
        return None
    a, b = _ordered_bits(dtype, got_bytes), _ordered_bits(dtype, ref_bytes)
    if a is None or b is None:
        return None
    return abs(a - b)


def _classify_nonfinite(g: float, r: float, policy: str) -> str | None:
    g_nan, r_nan = g != g, r != r
    g_inf, r_inf = (not g_nan) and math.isinf(g), (not r_nan) and math.isinf(r)
    if policy == "forbid":
        if r_nan or r_inf:
            return "nonfinite_reference"
        if g_nan:
            return "nan_output"
        if g_inf:
            return "inf_output"
        return None
    if r_nan:
        return None if g_nan else "nonfinite_mismatch"
    if r_inf:
        return None if (g_inf and g == r) else "nonfinite_mismatch"
    if g_nan:
        return "nan_output"
    if g_inf:
        return "inf_output"
    return None


def compare_arrays(
    got: Any,
    ref: Any,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    nonfinite_policy: str = "forbid",
    min_cosine: float | None = None,
    max_samples: int = 4,
    require_bit_exact: bool = False,
) -> dict[str, Any]:
    """Compare ``got`` against the reference ``ref`` element by element at full precision.

    * Shape and dtype must match exactly. Nothing is reshaped, cast or rounded.
    * Integer and bool arrays must be equal; they are compared as exact integers,
      never through floating point.
    * A finite float element passes when ``|got - ref| <= atol + rtol * |ref|``,
      evaluated per element in FP64 (exact for every supported float dtype).
    * ``nonfinite_policy="forbid"``: any NaN/Inf fails (in ``got`` or in ``ref``).
      ``"match_exact"``: NaN must meet NaN and each infinity the same infinity.
    * ``min_cosine``, when given, additionally bounds the cosine similarity.

    Returns a JSON-ready report. ``ok`` is the verdict; ``reason`` is one of
    ``shape_mismatch``, ``dtype_mismatch``, ``nan_output``, ``inf_output``,
    ``nonfinite_mismatch``, ``nonfinite_reference``, ``numerical_mismatch``,
    ``cosine_below_threshold`` or ``None``.
    """
    if nonfinite_policy not in NONFINITE_POLICIES:
        raise ContractError(
            f"nonfinite_policy must be one of {NONFINITE_POLICIES}, got {nonfinite_policy!r}", "invalid_policy"
        )
    atol_f, rtol_f = float(atol), float(rtol)
    if not (math.isfinite(atol_f) and math.isfinite(rtol_f)) or atol_f < 0 or rtol_f < 0:
        raise ContractError("atol and rtol must be finite and non-negative", "invalid_policy")
    if min_cosine is not None and not (-1.0 <= float(min_cosine) <= 1.0):
        raise ContractError("min_cosine must be within [-1, 1]", "invalid_policy")

    g_arr, r_arr = as_typed_array(got), as_typed_array(ref)
    report: dict[str, Any] = {
        "ok": False,
        "reason": None,
        "dtype": r_arr.dtype,
        "shape": list(r_arr.shape),
        "n_elements": r_arr.size,
        "bit_exact": False,
        "n_violations": 0,
        "first_violation_index": None,
        "last_violation_index": None,
        "worst_index": None,
        "max_abs": None,
        "max_rel": None,
        "worst_ulp": None,
        "cosine": None,
        "atol": atol_f,
        "rtol": rtol_f,
        "nonfinite_policy": nonfinite_policy,
        "samples": [],
    }
    if g_arr.dtype != r_arr.dtype:
        report.update(reason="dtype_mismatch", got_dtype=g_arr.dtype)
        return report
    if g_arr.shape != r_arr.shape:
        report.update(reason="shape_mismatch", got_shape=list(g_arr.shape))
        return report

    info = dtype_info(r_arr.dtype)
    n = r_arr.size
    item = info.itemsize
    bit_exact = g_arr.data == r_arr.data
    report["bit_exact"] = bit_exact

    def sample(i: int, g: Any, r: Any) -> None:
        if len(report["samples"]) < max_samples:
            report["samples"].append({"index": i, "got": _json_number(g), "ref": _json_number(r)})

    # ---- integers and bools: exact ---------------------------------------------------
    if info.kind != "f":
        if bit_exact:
            report.update(ok=True, max_abs=0, max_rel=0.0)
            return report
        gv, rv = g_arr.values(), r_arr.values()
        if info.kind == "b":
            gv, rv = list(g_arr.data), list(r_arr.data)  # non-canonical bool bytes must not hide
        bad = [i for i in range(n) if gv[i] != rv[i]]
        worst = max(bad, key=lambda i: abs(int(gv[i]) - int(rv[i])))
        for i in bad[:max_samples]:
            sample(i, gv[i], rv[i])
        report.update(
            reason="numerical_mismatch",
            n_violations=len(bad),
            first_violation_index=bad[0],
            last_violation_index=bad[-1],
            worst_index=worst,
            max_abs=abs(int(gv[worst]) - int(rv[worst])),
        )
        return report

    # ---- floats ----------------------------------------------------------------------
    gv, rv = g_arr.values(), r_arr.values()
    if n == 0:
        report.update(ok=True, max_abs=0.0, max_rel=0.0, cosine=1.0)
        return report

    all_finite = all(map(math.isfinite, rv)) and (bit_exact or all(map(math.isfinite, gv)))
    violations: list[int] = []
    reason: str | None = None

    if all_finite:
        diffs = _array.array("d") if bit_exact else _array.array("d", map(abs, map(_op_sub, gv, rv)))
        max_abs = max(diffs) if diffs else 0.0
        worst = diffs.index(max_abs) if diffs else 0
        if max_abs > atol_f:  # only then can any element exceed atol + rtol * |ref|
            if rtol_f == 0.0:
                violations = [i for i, d in enumerate(diffs) if d > atol_f]
            else:
                violations = [i for i, d in enumerate(diffs) if d > atol_f + rtol_f * abs(rv[i])]
            if violations:
                reason = "numerical_mismatch"
        max_rel = 0.0
        if max_abs > 0.0:
            for i, d in enumerate(diffs):
                if d:
                    denom = abs(rv[i])
                    rel = d / denom if denom > 0.0 else math.inf
                    if rel > max_rel:
                        max_rel = rel
        g_norm, r_norm = math.sqrt(_dot(gv, gv)), math.sqrt(_dot(rv, rv))
        if g_norm == 0.0 and r_norm == 0.0:
            cosine = 1.0
        elif g_norm == 0.0 or r_norm == 0.0:
            cosine = 0.0
        else:
            cosine = max(-1.0, min(1.0, _dot(gv, rv) / (g_norm * r_norm)))
        report.update(max_abs=max_abs, max_rel=_json_number(max_rel), worst_index=worst, cosine=cosine)
    else:
        max_abs, worst, first_reason_rank = 0.0, None, 99
        rank = {"nonfinite_reference": 0, "nan_output": 1, "inf_output": 2, "nonfinite_mismatch": 3,
                "numerical_mismatch": 4}
        for i in range(n):
            g, r = gv[i], rv[i]
            if math.isfinite(g) and math.isfinite(r):
                d = abs(g - r)
                if d > max_abs:
                    max_abs, worst = d, i
                if d > atol_f + rtol_f * abs(r):
                    violations.append(i)
                    if first_reason_rank > 4:
                        first_reason_rank, reason = 4, "numerical_mismatch"
                continue
            why = _classify_nonfinite(g, r, nonfinite_policy)
            if why is not None:
                violations.append(i)
                if rank[why] < first_reason_rank:
                    first_reason_rank, reason = rank[why], why
        report.update(max_abs=max_abs, worst_index=worst if worst is not None else (violations[0] if violations else None))

    if require_bit_exact and not bit_exact and all_finite:
        violations = [i for i in range(n) if g_arr.data[i * item:(i + 1) * item] != r_arr.data[i * item:(i + 1) * item]]
        reason = "numerical_mismatch"
        if report["max_abs"] == 0:
            report["worst_index"] = violations[0]
    if violations:
        for i in violations[:max_samples]:
            sample(i, gv[i], rv[i])
        v0 = violations[0]
        vw = report["worst_index"] if report["worst_index"] in violations else v0
        if math.isfinite(gv[vw]) and math.isfinite(rv[vw]):
            report["worst_ulp"] = ulp_distance(
                r_arr.dtype, g_arr.data[vw * item:(vw + 1) * item], r_arr.data[vw * item:(vw + 1) * item]
            )
        report.update(
            reason=reason,
            n_violations=len(violations),
            first_violation_index=v0,
            last_violation_index=violations[-1],
        )
        return report

    if min_cosine is not None:
        cosine = report["cosine"]
        if cosine is None or cosine < float(min_cosine):
            report.update(reason="cosine_below_threshold", min_cosine=float(min_cosine))
            return report
    report["ok"] = True
    return report


def _json_number(x: Any) -> Any:
    if isinstance(x, float) and not math.isfinite(x):
        return "nan" if x != x else ("inf" if x > 0 else "-inf")
    return x


# ======================================================================================
# aasm-contract/1 and aasm-exec/1 schemas
# ======================================================================================


def _require_keys(obj: Any, required: Sequence[str], what: str, optional: Sequence[str] = ()) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ContractError(f"{what} must be an object", "invalid_schema")
    allowed = set(required) | set(optional)
    extra = sorted(set(obj) - allowed)
    if extra:
        raise ContractError(f"{what} has unknown field(s): {', '.join(extra)}", "unknown_field")
    missing = [k for k in required if k not in obj]
    if missing:
        raise ContractError(f"{what} is missing field(s): {', '.join(missing)}", "missing_field")
    return obj


def _uint(value: Any, lo: int, hi: int, what: str, code: str = "invalid_value") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo or value > hi:
        raise ContractError(f"{what} must be an integer in [{lo}, {hi}], got {value!r}", code)
    return value


def _ident(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _IDENT_RE.match(value):
        raise ContractError(
            f"{what} must be an identifier of letters, digits and '_' (max {MAX_NAME} chars), got {value!r}",
            "invalid_name",
        )
    return value


@dataclass(frozen=True)
class BufferSpec:
    """One named contiguous buffer. ``shape`` is the per-step shape when ``axis == "step"``."""

    name: str
    role: str
    dtype: str
    shape: tuple[int, ...]
    alignment: int
    axis: str

    @property
    def slice_bytes(self) -> int:
        return _shape_size(self.shape) * DTYPES[self.dtype].itemsize

    def total_bytes(self, steps: int) -> int:
        return self.slice_bytes * (steps if self.axis == "step" else 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "alignment": self.alignment,
            "axis": self.axis,
        }


def validate_buffer(name: Any, spec: Any, steps: int) -> BufferSpec:
    _ident(name, "buffer name")
    what = f"buffer '{name}'"
    obj = _require_keys(spec, ("role", "dtype", "shape", "alignment", "axis"), what)
    role, dtype, axis = obj["role"], obj["dtype"], obj["axis"]
    if role not in ROLES:
        raise ContractError(f"{what} has invalid role {role!r}; expected one of {ROLES}", "invalid_role")
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ContractError(f"{what} has invalid dtype {dtype!r}; expected one of {tuple(DTYPES)}", "invalid_dtype")
    if axis not in AXES:
        raise ContractError(f"{what} has invalid axis {axis!r}; expected one of {AXES}", "invalid_axis")
    if axis == "step" and role in ("state", "weight"):
        raise ContractError(f"{what}: role {role!r} cannot vary per step", "invalid_axis")
    shape = obj["shape"]
    if not isinstance(shape, (list, tuple)) or not (1 <= len(shape) <= MAX_RANK):
        raise ContractError(
            f"{what} shape must list 1 to {MAX_RANK} concrete dimensions (contiguous row-major); got {shape!r}",
            "invalid_shape",
        )
    itemsize = DTYPES[dtype].itemsize
    nbytes = itemsize
    for dim in shape:
        d = _uint(dim, 1, MAX_DIM, f"{what} dimension", "invalid_shape")
        if nbytes > MAX_BYTES // d:
            raise ContractError(f"{what} shape {list(shape)} overflows the byte limit", "shape_overflow")
        nbytes *= d
    slices = steps if axis == "step" else 1
    if nbytes > MAX_BYTES // slices:
        raise ContractError(f"{what} overflows the byte limit across {steps} steps", "shape_overflow")
    alignment = obj["alignment"]
    if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment not in _ALIGNMENTS:
        raise ContractError(
            f"{what} alignment must be one of {sorted(_ALIGNMENTS)}, got {alignment!r}", "invalid_alignment"
        )
    if alignment % itemsize:
        raise ContractError(
            f"{what} alignment {alignment} is smaller than its {dtype} element size {itemsize}", "invalid_alignment"
        )
    return BufferSpec(name, role, dtype, tuple(int(d) for d in shape), alignment, axis)


@dataclass(frozen=True)
class Contract:
    oracle: str
    policy: str
    steps: int
    buffers: tuple[BufferSpec, ...]

    def buffer(self, name: str) -> BufferSpec:
        for b in self.buffers:
            if b.name == name:
                return b
        raise KeyError(name)

    @property
    def names(self) -> list[str]:
        return [b.name for b in self.buffers]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": CONTRACT_VERSION,
            "oracle": self.oracle,
            "policy": self.policy,
            "steps": self.steps,
            "buffers": {b.name: b.to_dict() for b in self.buffers},
        }

    def hash(self) -> str:
        return hash_canonical(self.to_dict())


def validate_contract(obj: Any) -> Contract:
    """Validate an ``aasm-contract/1`` object and return it as a :class:`Contract`."""
    c = _require_keys(obj, ("version", "oracle", "policy", "steps", "buffers"), "contract")
    if c["version"] != CONTRACT_VERSION:
        raise ContractError(f"contract version must be {CONTRACT_VERSION!r}, got {c['version']!r}", "invalid_version")
    for key in ("oracle", "policy"):
        if not isinstance(c[key], str) or not _HEX64_RE.match(c[key]):
            raise ContractError(f"contract {key} must be a lowercase SHA-256 hex digest", "invalid_hash")
    steps = _uint(c["steps"], 1, MAX_DIM, "contract steps")
    buffers = c["buffers"]
    if not isinstance(buffers, dict) or not buffers:
        raise ContractError("contract buffers must be a non-empty object", "invalid_schema")
    if len(buffers) > MAX_BUFFERS:
        raise ContractError(f"contract declares more than {MAX_BUFFERS} buffers", "invalid_schema")
    specs = [validate_buffer(name, spec, steps) for name, spec in buffers.items()]
    total = 0
    for b in specs:
        total += b.total_bytes(steps)
        if total > MAX_BYTES:
            raise ContractError("total contract buffer size overflows the byte limit", "shape_overflow")
    if not any(b.role in WRITABLE_ROLES for b in specs):
        raise ContractError("contract has no writable buffer (role out, inout or state)", "invalid_schema")
    return Contract(c["oracle"], c["policy"], steps, tuple(specs))


def scalar_arg(kind: str, value: Any) -> list[Any]:
    """Build an exact-bit scalar argument tuple, e.g. ``["u32", "00000400"]``."""
    if kind == "u32":
        return [kind, format(_uint(value, 0, 2**32 - 1, "u32 argument"), "08x")]
    if kind == "i32":
        return [kind, format(_uint(value, -(2**31), 2**31 - 1, "i32 argument") & 0xFFFFFFFF, "08x")]
    if kind == "u64":
        return [kind, format(_uint(value, 0, 2**64 - 1, "u64 argument"), "016x")]
    if kind == "i64":
        return [kind, format(_uint(value, -(2**63), 2**63 - 1, "i64 argument") & (2**64 - 1), "016x")]
    if kind == "f32":
        return [kind, _array_to_le(_array.array("f", [float(value)]))[::-1].hex()]
    if kind == "f64":
        return [kind, struct.pack(">d", float(value)).hex()]
    raise ContractError(f"unknown scalar kind {kind!r}", "invalid_arg")


def scalar_value(arg: Sequence[Any]) -> Any:
    """Decode an exact-bit scalar argument tuple back to a Python number."""
    kind, hexed = arg[0], arg[1]
    bits = int(hexed, 16)
    if kind == "u32" or kind == "u64":
        return bits
    if kind == "i32":
        return bits - 2**32 if bits >= 2**31 else bits
    if kind == "i64":
        return bits - 2**64 if bits >= 2**63 else bits
    if kind == "f32":
        return struct.unpack(">f", bits.to_bytes(4, "big"))[0]
    if kind == "f64":
        return struct.unpack(">d", bits.to_bytes(8, "big"))[0]
    raise ContractError(f"unknown scalar kind {kind!r}", "invalid_arg")


_SCALAR_HEX_LEN = {"u32": 8, "i32": 8, "f32": 8, "u64": 16, "i64": 16, "f64": 16}


def _validate_arg(arg: Any, sizes: dict[str, tuple[int, BufferSpec | None]], steps: int, target_sm: int) -> list[Any]:
    if not isinstance(arg, (list, tuple)) or len(arg) < 2 or not isinstance(arg[0], str):
        raise ContractError(f"launch argument must be a tagged tuple, got {arg!r}", "invalid_arg")
    kind = arg[0]
    if kind in ("ptr", "tma"):
        name = arg[1]
        if not isinstance(name, str) or name not in sizes:
            raise ContractError(f"argument references unknown buffer {name!r}", "unknown_buffer")
        slice_bytes, spec = sizes[name]
        if kind == "ptr":
            if len(arg) != 4:
                raise ContractError('ptr argument must be ["ptr", buffer, byte_offset, accessible_bytes]', "invalid_arg")
            offset = _uint(arg[2], 0, MAX_BYTES, "ptr byte_offset", "invalid_arg")
            accessible = _uint(arg[3], 0, MAX_BYTES, "ptr accessible_bytes", "invalid_arg")
            if offset >= slice_bytes or accessible > slice_bytes - offset:
                raise ContractError(
                    f"ptr argument reaches outside buffer '{name}' ({offset}+{accessible} of {slice_bytes} bytes)",
                    "ptr_out_of_bounds",
                )
            return ["ptr", name, offset, accessible]
        if len(arg) != 5:
            raise ContractError('tma argument must be ["tma", buffer, boxDim, elemStrides, swizzleBytes]', "invalid_arg")
        if spec is None:
            raise ContractError("tma arguments cannot describe scratch buffers", "invalid_arg")
        rank = len(spec.shape)
        if rank > 5 or spec.alignment < 16 or target_sm < 90:
            raise ContractError("tma needs rank <= 5, alignment >= 16 and an sm_90+ target", "invalid_arg")
        if spec.axis == "step" and steps > 1 and spec.slice_bytes % 16:
            raise ContractError("tma per-step slices must be multiples of 16 bytes", "invalid_arg")
        box, strides, swizzle = arg[2], arg[3], arg[4]
        if not isinstance(box, (list, tuple)) or len(box) != rank or not isinstance(strides, (list, tuple)) or len(strides) != rank:
            raise ContractError("tma boxDim and elemStrides must have one entry per dimension", "invalid_arg")
        box = [_uint(v, 1, 256, "tma boxDim", "invalid_arg") for v in box]
        strides = [_uint(v, 1, 8, "tma elemStrides", "invalid_arg") for v in strides]
        if isinstance(swizzle, bool) or swizzle not in (0, 32, 64, 128):
            raise ContractError("tma swizzleBytes must be 0, 32, 64 or 128", "invalid_arg")
        inner = box[0] * DTYPES[spec.dtype].itemsize
        if inner % 16 or (swizzle and inner > swizzle):
            raise ContractError("tma inner box width must be a multiple of 16 bytes within the swizzle span", "invalid_arg")
        return ["tma", name, box, strides, swizzle]
    if kind == "step":
        if len(arg) != 2:
            raise ContractError('step argument must be ["step", base_u32]', "invalid_arg")
        return ["step", _uint(arg[1], 0, 2**32 - 1 - (steps - 1), "step base", "invalid_arg")]
    if kind in _SCALAR_HEX_LEN:
        hexed = arg[1]
        if len(arg) != 2 or not isinstance(hexed, str) or not re.fullmatch(r"[0-9a-f]{%d}" % _SCALAR_HEX_LEN[kind], hexed):
            raise ContractError(
                f"{kind} argument must carry exactly {_SCALAR_HEX_LEN[kind]} lowercase hex digits, got {arg!r}",
                "invalid_arg",
            )
        return [kind, hexed]
    raise ContractError(f"unknown argument kind {kind!r}", "invalid_arg")


@dataclass(frozen=True)
class Launch:
    image: int
    entry: str
    kind: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem: int
    args: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "entry": self.entry,
            "kind": self.kind,
            "grid": list(self.grid),
            "block": list(self.block),
            "smem": self.smem,
            "args": [list(a) for a in self.args],
        }


@dataclass(frozen=True)
class Plan:
    target: str
    images: tuple[str, ...]
    scratch: tuple[tuple[str, int], ...]
    launches: tuple[Launch, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "images": list(self.images),
            "scratch": {name: size for name, size in self.scratch},
            "launches": [launch.to_dict() for launch in self.launches],
        }

    def hash(self) -> str:
        return hash_canonical(self.to_dict())


def _vec3(value: Any, what: str, maxes: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ContractError(f"{what} must list exactly 3 positive integers, got {value!r}", "invalid_launch")
    return tuple(_uint(v, 1, m, what, "invalid_launch") for v, m in zip(value, maxes))  # type: ignore[return-value]


def validate_plan(obj: Any, contract: Contract) -> Plan:
    """Validate a plan against its contract and return it as a :class:`Plan`."""
    p = _require_keys(obj, ("target", "images", "scratch", "launches"), "plan")
    target = p["target"]
    m = _TARGET_RE.match(target) if isinstance(target, str) else None
    if not m:
        raise ContractError(f"plan target must look like sm_86 or sm_100a, got {target!r}", "invalid_target")
    target_sm = int(m.group(1))
    images = p["images"]
    if not isinstance(images, (list, tuple)) or not (1 <= len(images) <= MAX_IMAGES):
        raise ContractError(f"plan images must list 1 to {MAX_IMAGES} SHA-256 digests", "invalid_images")
    for digest in images:
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            raise ContractError(f"plan image {digest!r} is not a lowercase SHA-256 hex digest", "invalid_images")
    if len(set(images)) != len(images):
        raise ContractError("plan images must be unique", "invalid_images")
    scratch = p["scratch"]
    if not isinstance(scratch, dict):
        raise ContractError("plan scratch must be an object of name -> byte count", "invalid_scratch")
    contract_names = set(contract.names)
    sizes: dict[str, tuple[int, BufferSpec | None]] = {b.name: (b.slice_bytes, b) for b in contract.buffers}
    scratch_items: list[tuple[str, int]] = []
    total = sum(b.total_bytes(contract.steps) for b in contract.buffers)
    for name, size in scratch.items():
        _ident(name, "scratch buffer name")
        if name in contract_names:
            raise ContractError(f"scratch buffer '{name}' collides with a contract buffer", "invalid_scratch")
        nbytes = _uint(size, 1, MAX_DIM, f"scratch buffer '{name}' size", "invalid_scratch")
        total += nbytes
        sizes[name] = (nbytes, None)
        scratch_items.append((name, nbytes))
    if len(sizes) > MAX_BUFFERS or total > MAX_BYTES:
        raise ContractError("plan exceeds the buffer count or total byte limit", "shape_overflow")
    launches = p["launches"]
    if not isinstance(launches, (list, tuple)) or not launches or len(launches) > MAX_CALLS // contract.steps:
        raise ContractError("plan launches must be a non-empty list within the launch budget", "invalid_launch")
    parsed: list[Launch] = []
    for i, raw in enumerate(launches):
        what = f"launch[{i}]"
        launch = _require_keys(raw, ("image", "entry", "kind", "grid", "block", "smem", "args"), what)
        image = _uint(launch["image"], 0, len(images) - 1, f"{what} image index", "invalid_launch")
        entry = _ident(launch["entry"], f"{what} entry")
        if launch["kind"] not in LAUNCH_KINDS:
            raise ContractError(f"{what} kind must be one of {LAUNCH_KINDS}", "invalid_launch")
        grid = _vec3(launch["grid"], f"{what} grid", (INT_MAX, 65535, 65535))
        block = _vec3(launch["block"], f"{what} block", (1024, 1024, 64))
        if block[0] * block[1] * block[2] > 1024:
            raise ContractError(f"{what} block exceeds 1024 threads", "invalid_launch")
        smem = _uint(launch["smem"], 0, INT_MAX, f"{what} smem", "invalid_launch")
        args = launch["args"]
        if not isinstance(args, (list, tuple)) or len(args) > MAX_PARAMS:
            raise ContractError(f"{what} args must be a list of at most {MAX_PARAMS} arguments", "invalid_launch")
        parsed.append(
            Launch(image, entry, launch["kind"], grid, block, smem,
                   tuple(tuple(_validate_arg(a, sizes, contract.steps, target_sm)) for a in args))
        )
    return Plan(target, tuple(images), tuple(scratch_items), tuple(parsed))


@dataclass(frozen=True)
class RunConfig:
    device: int
    mode: str
    graph: bool
    cache: str
    warmup: int
    trials: int
    checks: int
    soak_ms: int = 0
    window_ms: int = 0  # 0: no hot window

    def to_dict(self) -> dict[str, Any]:
        hot = {"soak_ms": self.soak_ms, "window_ms": self.window_ms} if self.window_ms else {}
        return {
            **hot,
            "device": self.device,
            "mode": self.mode,
            "graph": self.graph,
            "cache": self.cache,
            "warmup": self.warmup,
            "trials": self.trials,
            "checks": self.checks,
        }


def candidate_digest(request: dict[str, Any]) -> str:
    """Bind a result to the submitted source or binary and launch arguments, including batch defaults."""
    fields = ("ptx", "cubin_b64", "images", "entry", "launches", "grid", "grid_x", "kind", "args",
              "contract_code", "contract_spec")
    candidate = {k: request[k] for k in fields if request.get(k) is not None}
    candidate.update(block=request.get("block", [256, 1, 1]), smem=request.get("smem", 0), scratch=request.get("scratch", {}))
    return hash_canonical(candidate)


def measurement_options(request: dict[str, Any]) -> dict[str, Any]:
    """Normalize measurement policy identically for the caller and the worker."""
    spec = request.get("spec") or request.get("program") or {}
    if not isinstance(spec, dict):
        raise ContractError("spec must be an object", "invalid_request")
    run = spec.get("run") or request.get("run") or {}
    if not isinstance(run, dict):
        raise ContractError("run must be an object", "invalid_request")
    out: dict[str, Any] = {}
    for key in ("require_power_limit_w", "set_power_limit_w"):
        watts = request.get(key)
        if watts is not None:
            if type(watts) not in (int, float) or not 1 <= watts <= 10000:
                raise ContractError(f"invalid {key}", "invalid_request")
            out[key] = float(watts)
    if "set_power_limit_w" in out:
        out["require_power_limit_w"] = min(out["set_power_limit_w"], out.get("require_power_limit_w", math.inf))
    for key, lo, hi in (("soak_ms", 0, 60000), ("window_ms", 50, 60000), ("repeat_checks", 1, 1000)):
        value = request.get(key)
        if value is not None and key in run and value != run[key]:
            raise ContractError(f"conflicting {key}", "invalid_request")
        value = run.get(key) if value is None else value
        if value is not None:
            out[key] = _uint(value, lo, hi, key, "invalid_request")
    durations = "soak_ms" in out or "window_ms" in out
    hot = request.get("hot")
    if hot is not None and (type(hot) is not bool or (durations and not hot)):
        raise ContractError("hot must be true when a duration is supplied", "invalid_request")
    out["hot"] = durations or bool(hot)
    return out


def validate_run(obj: Any) -> RunConfig:
    r = _require_keys(obj, ("device", "mode", "graph", "cache", "warmup", "trials", "checks"), "run",
                      ("soak_ms", "window_ms"))
    if ("soak_ms" in r) != ("window_ms" in r):
        raise ContractError("run soak_ms and window_ms go together", "invalid_run")
    if r["mode"] not in MODES:
        raise ContractError(f"run mode must be one of {MODES}, got {r['mode']!r}", "invalid_run")
    if r["cache"] not in CACHE_MODES:
        raise ContractError(f"run cache must be one of {CACHE_MODES}, got {r['cache']!r}", "invalid_run")
    if not isinstance(r["graph"], bool):
        raise ContractError("run graph must be true or false", "invalid_run")
    device = _uint(r["device"], 0, INT_MAX, "run device", "invalid_run")
    warmup = _uint(r["warmup"], 0, MAX_DIM, "run warmup", "invalid_run")
    trials = _uint(r["trials"], 1, MAX_DIM, "run trials", "invalid_run")
    checks = _uint(r["checks"], 1, trials, "run checks (1..trials)", "invalid_run")
    if r["mode"] == "publish" and checks != trials:
        raise ContractError(
            f"publish must verify every measured trial: checks ({checks}) != trials ({trials})",
            "publish_requires_full_checks",
        )
    soak = _uint(r["soak_ms"], 0, 60000, "run soak_ms", "invalid_run") if "soak_ms" in r else 0
    window = _uint(r["window_ms"], 50, 60000, "run window_ms", "invalid_run") if "window_ms" in r else 0
    return RunConfig(device, r["mode"], r["graph"], r["cache"], warmup, trials, checks, soak, window)


@dataclass(frozen=True)
class ExecSpec:
    contract: Contract
    plan: Plan
    run: RunConfig | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"version": EXEC_VERSION, "contract": self.contract.to_dict(), "plan": self.plan.to_dict()}
        if self.run is not None:
            out["run"] = self.run.to_dict()
        return out

    def program_dict(self) -> dict[str, Any]:
        """The run-independent program (what a pack ships and a claim hashes)."""
        return {"version": EXEC_VERSION, "contract": self.contract.to_dict(), "plan": self.plan.to_dict()}

    def to_json_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())


def validate_exec_spec(obj: Any, *, require_run: bool = False) -> ExecSpec:
    """Validate a complete ``aasm-exec/1`` program (optionally with its ``run`` block)."""
    # Version first: a program from another schema version gets one clear error, not a field-by-field one.
    if isinstance(obj, dict) and "version" in obj and obj["version"] != EXEC_VERSION:
        raise ContractError(f"exec spec version must be {EXEC_VERSION!r}, got {obj['version']!r}", "invalid_version")
    spec = _require_keys(obj, ("version", "contract", "plan"), "exec spec", optional=("run",))
    contract = validate_contract(spec["contract"])
    plan = validate_plan(spec["plan"], contract)
    run = None
    if "run" in spec or require_run:
        if "run" not in spec:
            raise ContractError("exec spec is missing its run block", "missing_field")
        run = validate_run(spec["run"])
        if run.trials + run.warmup > MAX_CALLS // contract.steps // len(plan.launches):
            raise ContractError("run requests more launches than the runner budget allows", "invalid_run")
    return ExecSpec(contract, plan, run)


def contract_hash(contract: dict[str, Any] | Contract) -> str:
    c = contract if isinstance(contract, Contract) else validate_contract(contract)
    return c.hash()


def plan_hash(plan: dict[str, Any] | Plan) -> str:
    return plan.hash() if isinstance(plan, Plan) else hash_canonical(plan)


# ---- symbolic launch dimensions ----------------------------------------------------------


def _ceildiv(a: int, b: int) -> int:
    return -(-a // b)


_EXPR_FUNCS: dict[str, Callable[..., int]] = {"ceildiv": _ceildiv, "max": max, "min": min}


def eval_dim_expr(expr: Any, env: dict[str, int]) -> int:
    """Evaluate an integer launch expression such as ``"ceildiv(n, 256)"``.

    Only integer literals, names from ``env``, ``+ - * // %`` and ``ceildiv``/``min``/
    ``max`` are accepted; anything else raises :class:`ContractError`.
    """
    if isinstance(expr, bool):
        raise ContractError(f"invalid launch expression {expr!r}", "invalid_expr")
    if isinstance(expr, int):
        return expr
    if not isinstance(expr, str) or len(expr) > 200:
        raise ContractError(f"invalid launch expression {expr!r}", "invalid_expr")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ContractError(f"invalid launch expression {expr!r}: {exc.msg}", "invalid_expr") from exc

    def ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ContractError(f"unknown name {node.id!r} in launch expression {expr!r}", "invalid_expr")
            return int(env[node.id])
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                if right == 0:
                    raise ContractError(f"division by zero in launch expression {expr!r}", "invalid_expr")
                return left // right if isinstance(node.op, ast.FloorDiv) else left % right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _EXPR_FUNCS and not node.keywords:
            args = [ev(a) for a in node.args]
            if node.func.id == "ceildiv":
                if len(args) != 2 or args[1] == 0:
                    raise ContractError(f"ceildiv needs two arguments and a non-zero divisor in {expr!r}", "invalid_expr")
            elif len(args) < 2:
                raise ContractError(f"{node.func.id} needs at least two arguments in {expr!r}", "invalid_expr")
            return _EXPR_FUNCS[node.func.id](*args)
        raise ContractError(f"unsupported syntax in launch expression {expr!r}", "invalid_expr")

    return ev(tree)


# ======================================================================================
# Oracle math helpers (FP64, hashed into every oracle identity that uses them)
# ======================================================================================


def _np() -> Any:
    if os.environ.get("AASM_NO_NUMPY"):
        return None
    try:
        import numpy  # type: ignore[import-not-found]

        return numpy
    except Exception:  # pragma: no cover - numpy is optional
        return None


def _linear_rows(x_rows: Sequence[Sequence[float]], w_rows: Sequence[Sequence[float]],
                 bias: Sequence[float] | None = None) -> list[list[float]]:
    """``y[t][o] = sum_i x[t][i] * w[o][i] (+ bias[o])`` in FP64 (PyTorch Linear layout)."""
    np = _np()
    if np is not None and len(x_rows) * len(w_rows) * len(w_rows[0]) > 200_000:
        y = np.asarray(x_rows, dtype=np.float64) @ np.asarray(w_rows, dtype=np.float64).T
        if bias is not None:
            y = y + np.asarray(bias, dtype=np.float64)
        return y.tolist()
    if bias is None:
        return [[_dot(x, w) for w in w_rows] for x in x_rows]
    return [[_dot(x, w) + b for w, b in zip(w_rows, bias)] for x in x_rows]


def _fma_seconds() -> float:
    """Seconds per multiply-add inside ``_dot`` / ``_linear_rows`` on this interpreter."""
    if _np() is not None:
        return 2e-10
    return 3e-9 if _SUMPROD is not None else 8e-8


def _rows(flat: Sequence[float], width: int) -> list[tuple[float, ...]]:
    return [tuple(flat[i:i + width]) for i in range(0, len(flat), width)]


def _layer_norm(x: list[float], eps: float) -> list[float]:
    n = len(x)
    mean = math.fsum(x) / n
    centered = [v - mean for v in x]
    var = _dot(centered, centered) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [c * inv for c in centered]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


_SQRT1_2 = math.sqrt(0.5)


def _gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x * _SQRT1_2))


def _softmax(x: list[float]) -> list[float]:
    top = max(x)
    exps = [math.exp(v - top) for v in x]
    total = math.fsum(exps)
    return [e / total for e in exps]


def _f32_round(x: float) -> float:
    return _array.array("f", [x])[0]


def _f32_bits(x: float) -> int:
    return int.from_bytes(_array_to_le(_array.array("f", [x])), "little")


def _f32_from_bits(bits: int) -> float:
    return _array_from_le("f", (bits & 0xFFFFFFFF).to_bytes(4, "little"))[0]


def _f32_round_exact(value: Fraction) -> float:
    """Correctly rounded (nearest, ties to even) binary32 value of an exact rational."""
    guess = _f32_round(float(value))
    if math.isinf(guess) or guess != guess:
        return guess
    bits = _f32_bits(guess)
    mag = bits & 0x7FFFFFFF
    sign = bits & 0x80000000
    candidates = [guess]
    if mag > 0:
        candidates.append(_f32_from_bits(sign | (mag - 1)))
    else:
        candidates.append(_f32_from_bits((sign ^ 0x80000000) | 1))
    if mag < 0x7F7FFFFF:
        candidates.append(_f32_from_bits(sign | (mag + 1)))
    best, best_err, best_bits = guess, abs(Fraction(guess) - value), bits
    for cand in candidates[1:]:
        err = abs(Fraction(cand) - value)
        cb = _f32_bits(cand)
        if err < best_err or (err == best_err and cb % 2 == 0 and best_bits % 2 == 1):
            best, best_err, best_bits = cand, err, cb
    return best


def _f32_add_exact(a: Sequence[float], b: Sequence[float]) -> _array.array:
    """Element-wise IEEE binary32 ``a + b`` (round to nearest even) for binary32-valued inputs.

    The FP64 sum is exact for almost every pair (checked with an error-free
    transformation); the rest are redone in exact rational arithmetic so double
    rounding can never change the last bit.
    """
    sums = _array.array("d", map(_op_add, a, b))
    out = _array.array("f", sums)
    bb = _array.array("d", map(_op_sub, sums, a))
    err = map(_op_add, map(_op_sub, a, map(_op_sub, sums, bb)), map(_op_sub, b, bb))
    if any(err):
        for i, total in enumerate(sums):
            if not math.isfinite(total):
                continue
            x, y = a[i], b[i]
            t = total - x
            if (x - (total - t)) + (y - t) != 0.0:
                out[i] = _f32_round_exact(Fraction(x) + Fraction(y))
    return out


def _uniform(rng: random.Random, n: int, lo: float, hi: float) -> list[float]:
    """``n`` uniform values on a 2**-24 grid of [lo, hi); fast and reproducible from the seed."""
    if n <= 0:
        return []
    words = _array.array("I")
    words.frombytes(rng.randbytes(4 * n))
    scale = (hi - lo) / 16777216.0
    return [lo + (w >> 8) * scale for w in words]


def _normalish(rng: random.Random, n: int, std: float = 1.0) -> list[float]:
    """Approximately normal values (sum of four uniforms), zero mean, given standard deviation."""
    u = _uniform(rng, 4 * n, -0.5, 0.5)
    k = std * math.sqrt(3.0)
    return [(u[4 * i] + u[4 * i + 1] + u[4 * i + 2] + u[4 * i + 3]) * k for i in range(n)]


_ORACLE_HELPERS: tuple[Callable[..., Any], ...] = (
    _dot, _linear_rows, _rows, _layer_norm, _sigmoid, _gelu, _softmax, _f32_round, _f32_round_exact,
    _f32_add_exact, _uniform, _normalish, encode_values, decode_values, _round_to_bf16, _encode_fp8,
)


@functools.lru_cache(maxsize=1)
def _class_sources() -> dict[str, str]:
    """Parse this module once instead of walking its entire AST for each oracle class."""
    lines = linecache.getlines(__file__)
    classes = {}
    for node in ast.parse("".join(lines)).body:
        if isinstance(node, ast.ClassDef):
            first = node.decorator_list[0] if node.decorator_list else node
            classes[node.name] = "".join(inspect.getblock(lines[first.lineno - 1:]))
    return classes


@functools.lru_cache(maxsize=None)
def _source_bytes(obj: Any) -> bytes:
    """Source of one class or function, right-stripped line by line. Read once per process."""
    try:
        if inspect.isclass(obj) and obj.__module__ == __name__ and obj.__qualname__ == obj.__name__:
            src = _class_sources()[obj.__name__]
        else:
            src = inspect.getsource(obj)
    except (OSError, TypeError, KeyError) as exc:  # pragma: no cover - needs source files on disk
        raise ContractError(f"cannot hash oracle source for {obj!r}: {exc}", "oracle_source_unavailable") from exc
    return b"".join(line.rstrip().encode("utf-8") + b"\n" for line in src.splitlines())


def _source_digest(objs: Iterable[Any]) -> str:
    h = hashlib.sha256()
    for obj in objs:
        h.update(_source_bytes(obj))
        h.update(b"\x00")
    return h.hexdigest()


# ======================================================================================
# Trusted built-in contract registry
# ======================================================================================


@dataclass
class ContractInstance:
    """A contract family bound to concrete parameters (shapes, steps)."""

    family: str
    params: dict[str, int]
    contract: Contract
    policy: dict[str, Any]
    oracle_version: int
    trust_tier: str
    flops: float
    flop_class: str
    scalars: dict[str, Any] = field(default_factory=dict)
    oracle_mode: str = "fp64-cpu-full"
    _generate: Callable[[int], dict[str, TypedArray]] | None = None
    _edge_generate: Callable[[int], dict[str, TypedArray]] | None = None
    _reference: Callable[[dict[str, TypedArray]], dict[str, TypedArray]] | None = None
    _compulsory: Callable[[dict[str, TypedArray]], int] | None = None
    _default_args: Callable[[], list[Any]] | None = None
    _default_grid: Callable[[tuple[int, int, int]], list[int] | None] | None = None

    @property
    def contract_dict(self) -> dict[str, Any]:
        return self.contract.to_dict()

    @property
    def contract_hash(self) -> str:
        return self.contract.hash()

    @property
    def policy_hash(self) -> str:
        return self.contract.policy

    @property
    def steps(self) -> int:
        return self.contract.steps

    def read_bytes(self, inputs: dict[str, TypedArray] | None = None) -> int:
        """Bytes the region must read at least once (inputs, weights, prior state) for these inputs."""
        if inputs is not None and self._compulsory is not None:
            return self._compulsory(inputs)
        return sum(b.total_bytes(self.steps) for b in self.contract.buffers if b.role in FIXTURE_ROLES)

    def write_bytes(self) -> int:
        """Bytes the region must write (outputs, in-place results, new state)."""
        return sum(b.total_bytes(self.steps) for b in self.contract.buffers if b.role in WRITABLE_ROLES)

    def make_inputs(self, seed: int, *, edge: bool = False) -> dict[str, TypedArray]:
        """Hidden adversarial fixture for every in/inout/state/weight buffer."""
        assert self._generate is not None
        fixtures = (self._edge_generate if edge and self._edge_generate else self._generate)(int(seed))
        for b in self.contract.buffers:
            if b.role in FIXTURE_ROLES:
                arr = fixtures.get(b.name)
                if arr is None or arr.dtype != b.dtype or arr.nbytes != b.total_bytes(self.steps):
                    raise ContractError(f"oracle produced no valid fixture for buffer '{b.name}'", "oracle_error")
        return fixtures

    def reference(self, inputs: dict[str, TypedArray]) -> dict[str, TypedArray]:
        """Expected final contents of every out/inout/state buffer."""
        assert self._reference is not None
        expected = self._reference(inputs)
        for b in self.contract.buffers:
            if b.role in WRITABLE_ROLES:
                arr = expected.get(b.name)
                if arr is None or arr.dtype != b.dtype or arr.nbytes != b.total_bytes(self.steps):
                    raise ContractError(f"oracle produced no valid reference for buffer '{b.name}'", "oracle_error")
        return expected

    def buffer_policy(self, name: str) -> dict[str, Any]:
        compare = self.policy.get("compare", {})
        pol = dict(compare.get("*", {}))
        pol.update(compare.get(name, {}))
        return {
            "atol": float(pol.get("atol", 0.0)),
            "rtol": float(pol.get("rtol", 0.0)),
            "nonfinite_policy": pol.get("nonfinite_policy", "forbid"),
            "min_cosine": pol.get("min_cosine"),
            **({"require_bit_exact": True} if pol.get("require_bit_exact") else {}),
        }

    def array_shape(self, name: str) -> tuple[int, ...]:
        b = self.contract.buffer(name)
        return ((self.steps,) + b.shape) if b.axis == "step" else b.shape

    def default_args(self) -> list[Any]:
        if self._default_args is None:
            raise ContractError(f"contract '{self.family}' has no default argument order; give launch args", "args_required")
        return self._default_args()

    def default_grid(self, block: tuple[int, int, int]) -> list[int] | None:
        return self._default_grid(block) if self._default_grid is not None else None

    def expr_env(self, block: tuple[int, int, int] = (1, 1, 1)) -> dict[str, int]:
        env = {k: int(v) for k, v in self.params.items()}
        env.update(steps=self.steps, block_x=block[0], block_y=block[1], block_z=block[2])
        return env


def _buf(role: str, dtype: str, shape: Sequence[int], axis: str = "static", alignment: int = 16) -> dict[str, Any]:
    return {"role": role, "dtype": dtype, "shape": [int(d) for d in shape], "alignment": alignment, "axis": axis}


class ContractFamily:
    """Base class of a trusted built-in contract. Subclasses are the hashed oracles."""

    name: str = ""
    oracle_version: int = 1
    summary: str = ""
    flop_class: str = "simt_f32"
    params: dict[str, int] = {}
    min_params: dict[str, int] = {}  # smallest legal value where it is not 1
    size_param: str = "n"
    domain: str = ""
    # Estimated seconds of CPU reference time above which a shape is refused.
    oracle_budget_s: float = 300.0

    # ---- overridden by subclasses ----
    def buffers(self, p: dict[str, int]) -> dict[str, dict[str, Any]]:
        raise NotImplementedError

    def steps(self, p: dict[str, int]) -> int:
        return 1

    def compare_policy(self, p: dict[str, int]) -> dict[str, dict[str, Any]]:
        raise NotImplementedError

    def generate(self, p: dict[str, int], rng: random.Random) -> dict[str, list[Any]]:
        raise NotImplementedError

    def compute(self, p: dict[str, int], x: dict[str, list[Any]]) -> dict[str, list[Any]]:
        raise NotImplementedError

    def flops(self, p: dict[str, int]) -> float:
        raise NotImplementedError

    def oracle_cost(self, p: dict[str, int]) -> float:
        """Rough seconds of pure-Python reference time for these parameters."""
        steps = self.steps(p)
        elements = sum(
            _shape_size(b["shape"]) * (steps if b["axis"] == "step" else 1) for b in self.buffers(p).values()
        )
        return 2e-6 * elements + self.dot_products(p) * _fma_seconds()

    def dot_products(self, p: dict[str, int]) -> float:
        """Multiply-adds the oracle performs inside vector dot products."""
        return 0.0

    def compulsory_read_bytes(self, p: dict[str, int], x: dict[str, TypedArray]) -> int:
        """Fixture bytes any correct implementation must read. Override when the inputs select what is read."""
        return sum(a.nbytes for a in x.values())

    def scalars(self, p: dict[str, int]) -> dict[str, Any]:
        return {}

    def args(self, p: dict[str, int]) -> list[Any] | None:
        return None

    def grid(self, p: dict[str, int], block: tuple[int, int, int]) -> list[int] | None:
        return None

    def check_params(self, p: dict[str, int]) -> None:
        return None

    def adversarial_params(self, primary: dict[str, int]) -> list[dict[str, int]]:
        return []

    def legacy_params(self, n: int) -> dict[str, int]:
        return {self.size_param: int(n)}

    # ---- shared machinery ----
    def normalize_params(self, params: dict[str, Any] | None) -> dict[str, int]:
        given = dict(params or {})
        unknown = sorted(set(given) - set(self.params))
        if unknown:
            raise ContractError(
                f"contract '{self.name}' has no parameter(s) {', '.join(unknown)}; known: {', '.join(self.params)}",
                "invalid_params",
            )
        out: dict[str, int] = {}
        for key, default in self.params.items():
            value = given.get(key, default)
            out[key] = _uint(value, self.min_params.get(key, 1), MAX_DIM, f"{self.name} parameter '{key}'", "invalid_params")
        self.check_params(out)
        return out

    def source_digest(self) -> str:
        return _source_digest((type(self),) + _ORACLE_HELPERS)

    def oracle_id(self) -> dict[str, Any]:
        return {
            "registry": "aasm-builtin",
            "family": self.name,
            "oracle_version": self.oracle_version,
            "source_sha256": self.source_digest(),
        }

    def oracle_hash(self) -> str:
        return hash_canonical(self.oracle_id())

    def policy_doc(self, p: dict[str, int]) -> dict[str, Any]:
        return {
            "family": self.name,
            "compare": self.compare_policy(p),
            "inputs": "hidden; seeded from the OS random source per evaluation",
            "oracle_precision": "fp64",
        }

    def instantiate(self, params: dict[str, Any] | None = None) -> ContractInstance:
        p = self.normalize_params(params)
        cost = self.oracle_cost(p)
        budget = float(os.environ.get("AASM_ORACLE_BUDGET_S") or self.oracle_budget_s)
        if cost > budget:
            raise ContractError(
                f"{self.name}{p} needs about {cost:.0f}s of FP64 CPU reference time, above the {budget:.0f}s "
                "budget (AASM_ORACLE_BUDGET_S); use a smaller shape",
                "oracle_too_large",
            )
        policy = self.policy_doc(p)
        steps = self.steps(p)
        contract = validate_contract({
            "version": CONTRACT_VERSION,
            "oracle": self.oracle_hash(),
            "policy": hash_canonical(policy),
            "steps": steps,
            "buffers": self.buffers(p),
        })

        def to_arrays(vals: dict[str, list[Any]], roles: frozenset[str]) -> dict[str, TypedArray]:
            out: dict[str, TypedArray] = {}
            for b in contract.buffers:
                if b.role in roles and b.name in vals:
                    shape = ((steps,) + b.shape) if b.axis == "step" else b.shape
                    out[b.name] = TypedArray.from_values(b.dtype, shape, vals[b.name])
            return out

        def generate(seed: int) -> dict[str, TypedArray]:
            return to_arrays(self.generate(p, random.Random(seed)), FIXTURE_ROLES)

        def reference(inputs: dict[str, TypedArray]) -> dict[str, TypedArray]:
            vals = {name: arr.values() for name, arr in inputs.items()}
            return to_arrays(self.compute(p, vals), WRITABLE_ROLES)

        return ContractInstance(
            family=self.name,
            params=p,
            contract=contract,
            policy=policy,
            oracle_version=self.oracle_version,
            trust_tier=TRUST_BUILTIN,
            flops=float(self.flops(p)),
            flop_class=self.flop_class,
            scalars=self.scalars(p),
            _generate=generate,
            _edge_generate=(lambda seed: to_arrays(self.generate(p, random.Random(seed), edge=True), FIXTURE_ROLES))
            if isinstance(self, _PrefillFamily) else None,
            _reference=reference,
            _compulsory=lambda inputs: self.compulsory_read_bytes(p, inputs),
            _default_args=(lambda: self.args(p)) if self.args(p) is not None else None,
            _default_grid=lambda block: self.grid(p, block),
        )


_SWEEP_1D = (1, 7, 31, 33, 255, 257, 1025, 65537)


class VecAddF32(ContractFamily):
    name = "vec_add_f32"
    summary = "out[i] = a[i] + b[i] in IEEE binary32 (bit-exact)."
    params = {"n": 4 * 1024 * 1024}

    def buffers(self, p):
        n = p["n"]
        return {"out": _buf("out", "f32", [n]), "a": _buf("in", "f32", [n]), "b": _buf("in", "f32", [n])}

    def compare_policy(self, p):
        return {"*": {"atol": 0.0, "rtol": 0.0, "nonfinite_policy": "forbid"}}

    def generate(self, p, rng):
        n = p["n"]
        a, b = _uniform(rng, n, -4.0, 4.0), _uniform(rng, n, -4.0, 4.0)
        if n >= 8:
            a[0], b[0] = 0.0, -0.0
            a[1], b[1] = 1e-30, 1e-30
            a[2], b[2] = 1e4, -1e4 + 1e-3
            a[5], b[5] = 16777216.0, 1.0  # tie: exact sum is halfway between two floats
            a[6], b[6] = 3.0e38, 1.0e-38
            a[-1], b[-1] = -3.75, 2.25
        return {"a": a, "b": b}

    def compute(self, p, x):
        return {"out": _f32_add_exact(x["a"], x["b"])}

    def flops(self, p):
        return float(p["n"])

    def args(self, p):
        return [["ptr", "out"], ["ptr", "a"], ["ptr", "b"], ["u32", "n"]]

    def grid(self, p, block):
        return [max(1, _ceildiv(p["n"], block[0])), 1, 1]

    def adversarial_params(self, primary):
        return [{"n": n} for n in _SWEEP_1D]


class FusedSiluMulF32(ContractFamily):
    name = "fused_silu_mul_f32"
    summary = "out[i] = gate[i] * sigmoid(gate[i]) * up[i] (SwiGLU gate)."
    params = {"n": 4 * 1024 * 1024}

    def buffers(self, p):
        n = p["n"]
        return {"out": _buf("out", "f32", [n]), "gate": _buf("in", "f32", [n]), "up": _buf("in", "f32", [n])}

    def compare_policy(self, p):
        return {"*": {"atol": 2e-4, "rtol": 2e-4, "nonfinite_policy": "forbid"}}

    def generate(self, p, rng):
        n = p["n"]
        gate, up = _uniform(rng, n, -6.0, 6.0), _normalish(rng, n)
        if n >= 8:
            gate[0], up[0] = 0.0, 1.5
            gate[1], up[1] = -20.0, 3.0
            gate[2], up[2] = 20.0, -2.0
            gate[-1], up[-1] = 1.25, -0.75
        return {"gate": gate, "up": up}

    def compute(self, p, x):
        return {"out": [g * _sigmoid(g) * u for g, u in zip(x["gate"], x["up"])]}

    def flops(self, p):
        return 5.0 * p["n"]

    def args(self, p):
        return [["ptr", "out"], ["ptr", "gate"], ["ptr", "up"], ["u32", "n"]]

    def grid(self, p, block):
        return [max(1, _ceildiv(p["n"], block[0])), 1, 1]

    def adversarial_params(self, primary):
        return [{"n": n} for n in _SWEEP_1D]


class RmsNormF32(ContractFamily):
    name = "rmsnorm_f32"
    summary = "out = rmsnorm(x + res) * w per row (fused residual RMSNorm, eps 1e-6)."
    params = {"rows": 4096, "dim": 1024}
    size_param = "rows"
    EPS = 1e-6

    def buffers(self, p):
        rows, dim = p["rows"], p["dim"]
        return {
            "out": _buf("out", "f32", [rows, dim]),
            "x": _buf("in", "f32", [rows, dim]),
            "res": _buf("in", "f32", [rows, dim]),
            "w": _buf("weight", "f32", [dim]),
        }

    def compare_policy(self, p):
        return {"*": {"atol": 5e-4, "rtol": 5e-4, "nonfinite_policy": "forbid"}}

    def generate(self, p, rng):
        rows, dim = p["rows"], p["dim"]
        x, res = _normalish(rng, rows * dim), _normalish(rng, rows * dim)
        if rows >= 3:
            x[0:dim] = [0.0] * dim  # zero row: output must be exactly eps-guarded zero
            res[0:dim] = [0.0] * dim
            x[dim:2 * dim] = [v * 1e3 for v in x[dim:2 * dim]]  # mixed scale across rows
        return {"x": x, "res": res, "w": _uniform(rng, dim, 0.5, 1.5)}

    def compute(self, p, x):
        dim = p["dim"]
        w = x["w"]
        out: list[float] = []
        for xr, rr in zip(_rows(x["x"], dim), _rows(x["res"], dim)):
            s = [a + b for a, b in zip(xr, rr)]
            inv = 1.0 / math.sqrt(_dot(s, s) / dim + self.EPS)
            out.extend(v * inv * wi for v, wi in zip(s, w))
        return {"out": out}

    def flops(self, p):
        return 6.0 * p["rows"] * p["dim"]

    def args(self, p):
        return [["ptr", "out"], ["ptr", "x"], ["ptr", "res"], ["ptr", "w"], ["u32", "rows"], ["u32", "dim"]]

    def grid(self, p, block):
        return [p["rows"], 1, 1]

    def legacy_params(self, n):
        return {"rows": max(1, int(n) // 1024), "dim": 1024}

    def adversarial_params(self, primary):
        return [{"rows": r, "dim": primary["dim"]} for r in (1, 7, 33, 257)]


class GemmF16F32(ContractFamily):
    name = "gemm_f16_f32"
    summary = "c[m,n] = a[m,k] @ b[k,n]: binary16 operands, binary32 accumulate and result."
    flop_class = "tensor_f16_f32"
    params = {"m": 1024, "n": 1024, "k": 1024}
    size_param = "m"

    def buffers(self, p):
        return {
            "c": _buf("out", "f32", [p["m"], p["n"]]),
            "a": _buf("in", "f16", [p["m"], p["k"]]),
            "b": _buf("weight", "f16", [p["k"], p["n"]]),
        }

    def compare_policy(self, p):
        # FP32 accumulation of k products of unit-scale operands; cosine guards global structure.
        return {"*": {"atol": 2e-6 * p["k"] + 1e-5, "rtol": 2e-4, "nonfinite_policy": "forbid", "min_cosine": 0.99999}}

    def generate(self, p, rng):
        m, n, k = p["m"], p["n"], p["k"]
        a, b = _normalish(rng, m * k), _normalish(rng, k * n)
        if m >= 2 and k >= 4:
            a[0:k] = [0.0] * k  # zero row
            a[k:2 * k] = [v * 32.0 for v in a[k:2 * k]]  # large-magnitude row
        return {"a": a, "b": b}

    def compute(self, p, x):
        m, n, k = p["m"], p["n"], p["k"]
        b_cols = [x["b"][j::n] for j in range(n)]  # column j of b as a k-vector
        c = _linear_rows(_rows(x["a"], k), b_cols)
        return {"c": [v for row in c for v in row]}

    def flops(self, p):
        return 2.0 * p["m"] * p["n"] * p["k"]

    def dot_products(self, p):
        return float(p["m"]) * p["n"] * p["k"]

    def args(self, p):
        return [["ptr", "c"], ["ptr", "a"], ["ptr", "b"], ["u32", "m"], ["u32", "n"], ["u32", "k"]]

    def adversarial_params(self, primary):
        return [
            {"m": 1, "n": 1, "k": 1}, {"m": 7, "n": 5, "k": 3}, {"m": 16, "n": 8, "k": 32},
            {"m": 33, "n": 17, "k": 31}, {"m": 129, "n": 65, "k": 33},
        ]


class _DitAdaLN(ContractFamily):
    summary = "out = layernorm(x, no affine) * (1 + scale[b]) + shift[b] (DiT / Flux AdaLN-Zero)."
    params = {"batch": 2, "tokens": 1024, "dim": 1024}
    size_param = "tokens"
    dtype = "f32"
    EPS = 1e-6
    tol = 2e-4

    def buffers(self, p):
        b, n, d = p["batch"], p["tokens"], p["dim"]
        return {
            "out": _buf("out", self.dtype, [b, n, d]),
            "x": _buf("in", self.dtype, [b, n, d]),
            "scale": _buf("in", self.dtype, [b, d]),
            "shift": _buf("in", self.dtype, [b, d]),
        }

    def compare_policy(self, p):
        return {"*": {"atol": self.tol, "rtol": self.tol, "nonfinite_policy": "forbid"}}

    def scalars(self, p):
        return {"eps": _f32_round(self.EPS)}

    def generate(self, p, rng):
        b, n, d = p["batch"], p["tokens"], p["dim"]
        x = _normalish(rng, b * n * d)
        x[0:d] = [0.5] * d  # constant token: zero variance, output must equal shift
        if n >= 2:
            x[d:2 * d] = [v * 24.0 + 8.0 for v in x[d:2 * d]]  # large offset and spread
        return {"x": x, "scale": _normalish(rng, b * d, 0.2), "shift": _normalish(rng, b * d, 0.1)}

    def compute(self, p, x):
        b, n, d = p["batch"], p["tokens"], p["dim"]
        eps = _f32_round(self.EPS)
        scale, shift = _rows(x["scale"], d), _rows(x["shift"], d)
        tokens = _rows(x["x"], d)
        out: list[float] = []
        for bi in range(b):
            gain = [1.0 + s for s in scale[bi]]
            for t in range(n):
                normed = _layer_norm(tokens[bi * n + t], eps)
                out.extend(v * g + sh for v, g, sh in zip(normed, gain, shift[bi]))
        return {"out": out}

    def flops(self, p):
        return 8.0 * p["batch"] * p["tokens"] * p["dim"]

    def args(self, p):
        return [["ptr", "out"], ["ptr", "x"], ["ptr", "scale"], ["ptr", "shift"], ["u32", "tokens"], ["f32", self.EPS]]

    def grid(self, p, block):
        return [p["batch"] * p["tokens"], 1, 1]

    def adversarial_params(self, primary):
        d = primary["dim"]
        return [{"batch": b, "tokens": n, "dim": d} for b, n in ((1, 1), (1, 7), (2, 33), (3, 5))]


class DitAdaLNF16(_DitAdaLN):
    name = "dit_adaln_f16"
    dtype = "f16"
    tol = 2e-3


class DitAdaLNF32(_DitAdaLN):
    name = "dit_adaln_f32"


class _VaeGroupNormSilu(ContractFamily):
    summary = "out = silu(group_norm(x, groups, w, b)) on [batch, channels, height, width] (VAE decoder)."
    params = {"batch": 1, "channels": 512, "groups": 32, "height": 64, "width": 64}
    size_param = "batch"
    domain = "channels % groups == 0"
    dtype = "f32"
    EPS = 1e-6
    tol = 3e-4

    def check_params(self, p):
        if p["channels"] % p["groups"]:
            raise ContractError(f"{self.name}: channels must be a multiple of groups", "invalid_params")

    def buffers(self, p):
        shape = [p["batch"], p["channels"], p["height"], p["width"]]
        return {
            "out": _buf("out", self.dtype, shape),
            "x": _buf("in", self.dtype, shape),
            "w": _buf("weight", self.dtype, [p["channels"]]),
            "b": _buf("weight", self.dtype, [p["channels"]]),
        }

    def compare_policy(self, p):
        return {"*": {"atol": self.tol, "rtol": self.tol, "nonfinite_policy": "forbid"}}

    def scalars(self, p):
        return {"eps": _f32_round(self.EPS)}

    def generate(self, p, rng):
        c, hw = p["channels"], p["height"] * p["width"]
        total = p["batch"] * c * hw
        x = _normalish(rng, total)
        per_group = (c // p["groups"]) * hw
        x[0:per_group] = [0.25] * per_group  # constant group: zero variance
        w = [1.0 + v for v in _normalish(rng, c, 0.2)]
        return {"x": x, "w": w, "b": _normalish(rng, c, 0.1)}

    def compute(self, p, x):
        bsz, c, g = p["batch"], p["channels"], p["groups"]
        hw = p["height"] * p["width"]
        cpg = c // g
        eps = _f32_round(self.EPS)
        data, w, bias = x["x"], x["w"], x["b"]
        out: list[float] = []
        for bi in range(bsz):
            for gi in range(g):
                start = (bi * c + gi * cpg) * hw
                normed = _layer_norm(data[start:start + cpg * hw], eps)
                for ci in range(cpg):
                    wc, bc = w[gi * cpg + ci], bias[gi * cpg + ci]
                    for v in normed[ci * hw:(ci + 1) * hw]:
                        y = v * wc + bc
                        out.append(y * _sigmoid(y))
        return {"out": out}

    def flops(self, p):
        return 12.0 * p["batch"] * p["channels"] * p["height"] * p["width"]

    def args(self, p):
        return [["ptr", "out"], ["ptr", "x"], ["ptr", "w"], ["ptr", "b"], ["u32", "channels"], ["u32", "groups"],
                ["u32", "height*width"], ["f32", self.EPS]]

    def grid(self, p, block):
        return [p["batch"] * p["groups"], 1, 1]

    def adversarial_params(self, primary):
        c, g = primary["channels"], primary["groups"]
        return [
            {"batch": b, "channels": c, "groups": g, "height": h, "width": w}
            for b, h, w in ((1, 2, 2), (1, 4, 6), (2, 8, 4), (3, 2, 10))
        ]


class VaeGroupNormSiluF16(_VaeGroupNormSilu):
    name = "vae_groupnorm_silu_f16"
    dtype = "f16"
    tol = 3e-3


class VaeGroupNormSiluF32(_VaeGroupNormSilu):
    name = "vae_groupnorm_silu_f32"


class Qwen35GdnStepF32(ContractFamily):
    name = "qwen35_gdn_step_f32"
    summary = "Gated DeltaNet recurrent decode: `steps` sequential updates of a persistent [batch,heads,k,v] state."
    params = {"batch": 1, "heads": 8, "k_dim": 128, "v_dim": 128, "steps": 4}
    size_param = "batch"
    domain = "steps >= 4"
    EPS = 1e-6

    def check_params(self, p):
        if p["steps"] < 4:
            raise ContractError(f"{self.name}: a stateful contract needs steps >= 4 to expose stale state", "invalid_params")

    def steps(self, p):
        return p["steps"]

    def buffers(self, p):
        b, h, k, v = p["batch"], p["heads"], p["k_dim"], p["v_dim"]
        return {
            "out": _buf("out", "f32", [b, h, v], axis="step"),
            "state": _buf("state", "f32", [b, h, k, v]),
            "q": _buf("in", "f32", [b, h, k], axis="step"),
            "k": _buf("in", "f32", [b, h, k], axis="step"),
            "v": _buf("in", "f32", [b, h, v], axis="step"),
            "g": _buf("in", "f32", [b, h], axis="step"),
            "beta": _buf("in", "f32", [b, h], axis="step"),
        }

    def compare_policy(self, p):
        return {"*": {"atol": 5e-4, "rtol": 5e-4, "nonfinite_policy": "forbid"}}

    def scalars(self, p):
        return {"scale_q": _f32_round(1.0 / math.sqrt(p["k_dim"])), "eps": _f32_round(self.EPS)}

    def generate(self, p, rng):
        b, h, k, v, s = p["batch"], p["heads"], p["k_dim"], p["v_dim"], p["steps"]
        bh = b * h
        return {
            "state": _normalish(rng, bh * k * v, 0.1),
            "q": _normalish(rng, s * bh * k),
            "k": _normalish(rng, s * bh * k),
            "v": _normalish(rng, s * bh * v),
            "g": [-u for u in _uniform(rng, s * bh, 0.0, 2.0)],
            "beta": [_sigmoid(u) for u in _normalish(rng, s * bh)],
        }

    def compute(self, p, x):
        b, h, kd, vd, steps = p["batch"], p["heads"], p["k_dim"], p["v_dim"], p["steps"]
        bh = b * h
        sc = self.scalars(p)
        scale_q, eps = sc["scale_q"], sc["eps"]
        # state[i] is a list of v-vectors, one per key dimension, stored column-wise for the products below.
        state = [_rows(x["state"][i * kd * vd:(i + 1) * kd * vd], vd) for i in range(bh)]
        out: list[float] = []
        for s in range(steps):
            for i in range(bh):
                base_k, base_v = (s * bh + i) * kd, (s * bh + i) * vd
                q = x["q"][base_k:base_k + kd]
                key = x["k"][base_k:base_k + kd]
                val = x["v"][base_v:base_v + vd]
                qn_scale = scale_q / math.sqrt(_dot(q, q) + eps)
                kn_scale = 1.0 / math.sqrt(_dot(key, key) + eps)
                q_n = [e * qn_scale for e in q]
                k_n = [e * kn_scale for e in key]
                decay = math.exp(x["g"][s * bh + i])
                beta = x["beta"][s * bh + i]
                st = [[e * decay for e in row] for row in state[i]]
                cols = list(zip(*st))  # cols[v] is the k-vector state[:, v]
                delta = [(val[j] - _dot(k_n, cols[j])) * beta for j in range(vd)]
                st = [[e + kk * d for e, d in zip(row, delta)] for row, kk in zip(st, k_n)]
                cols = list(zip(*st))
                out.extend(_dot(q_n, cols[j]) for j in range(vd))
                state[i] = st
        return {"out": out, "state": [e for st in state for row in st for e in row]}

    def flops(self, p):
        return 7.0 * p["batch"] * p["heads"] * p["k_dim"] * p["v_dim"] * p["steps"]

    def oracle_cost(self, p):
        return 1.5e-6 * self.flops(p)

    def args(self, p):
        sc = self.scalars(p)
        return [["ptr", "out"], ["ptr", "state"], ["ptr", "q"], ["ptr", "k"], ["ptr", "v"], ["ptr", "g"],
                ["ptr", "beta"], ["f32", sc["scale_q"]], ["f32", sc["eps"]]]

    def grid(self, p, block):
        return [p["batch"] * p["heads"], 1, 1]

    def adversarial_params(self, primary):
        base = {"k_dim": primary["k_dim"], "v_dim": primary["v_dim"], "steps": primary["steps"]}
        return [dict(base, batch=b, heads=h) for b, h in ((1, 1), (1, 3), (2, 2), (3, 5))]


class Dinov2BlockF16(ContractFamily):
    name = "dinov2_block_f16"
    summary = "One DINOv2 ViT block: x + ls1*attn(norm1(x)), then + ls2*mlp(norm2(.)) (GEMM + epilogue)."
    flop_class = "tensor_f16_f32"
    params = {"batch": 1, "tokens": 257, "dim": 768, "heads": 12, "mlp_ratio": 4}
    size_param = "batch"
    domain = "dim % heads == 0"
    EPS = 1e-6

    def check_params(self, p):
        if p["dim"] % p["heads"]:
            raise ContractError(f"{self.name}: dim must be a multiple of heads", "invalid_params")

    def buffers(self, p):
        b, t, d, hid = p["batch"], p["tokens"], p["dim"], p["dim"] * p["mlp_ratio"]
        w = lambda *shape: _buf("weight", "f16", list(shape))  # noqa: E731
        return {
            "out": _buf("out", "f16", [b, t, d]),
            "x": _buf("in", "f16", [b, t, d]),
            "norm1_w": w(d), "norm1_b": w(d),
            "qkv_w": w(3 * d, d), "qkv_b": w(3 * d),
            "proj_w": w(d, d), "proj_b": w(d),
            "ls1": w(d),
            "norm2_w": w(d), "norm2_b": w(d),
            "fc1_w": w(hid, d), "fc1_b": w(hid),
            "fc2_w": w(d, hid), "fc2_b": w(d),
            "ls2": w(d),
        }

    def compare_policy(self, p):
        return {"*": {"atol": 6e-3, "rtol": 6e-3, "nonfinite_policy": "forbid", "min_cosine": 0.9999}}

    def generate(self, p, rng):
        b, t, d, hid = p["batch"], p["tokens"], p["dim"], p["dim"] * p["mlp_ratio"]
        lin = lambda rows, cols: _normalish(rng, rows * cols, 1.0 / math.sqrt(cols))  # noqa: E731
        return {
            "x": _normalish(rng, b * t * d),
            "norm1_w": [1.0 + v for v in _normalish(rng, d, 0.1)], "norm1_b": _normalish(rng, d, 0.05),
            "qkv_w": lin(3 * d, d), "qkv_b": _normalish(rng, 3 * d, 0.02),
            "proj_w": lin(d, d), "proj_b": _normalish(rng, d, 0.02),
            "ls1": _uniform(rng, d, 0.05, 0.5),
            "norm2_w": [1.0 + v for v in _normalish(rng, d, 0.1)], "norm2_b": _normalish(rng, d, 0.05),
            "fc1_w": lin(hid, d), "fc1_b": _normalish(rng, hid, 0.02),
            "fc2_w": lin(d, hid), "fc2_b": _normalish(rng, d, 0.02),
            "ls2": _uniform(rng, d, 0.05, 0.5),
        }

    def compute(self, p, x):
        b, t, d, heads = p["batch"], p["tokens"], p["dim"], p["heads"]
        hid, hd = d * p["mlp_ratio"], d // heads
        eps = _f32_round(self.EPS)
        attn_scale = 1.0 / math.sqrt(hd)
        qkv_w, proj_w = _rows(x["qkv_w"], d), _rows(x["proj_w"], d)
        fc1_w, fc2_w = _rows(x["fc1_w"], d), _rows(x["fc2_w"], hid)
        out: list[float] = []
        for bi in range(b):
            tok = _rows(x["x"][bi * t * d:(bi + 1) * t * d], d)
            h1 = [[v * w + bb for v, w, bb in zip(_layer_norm(row, eps), x["norm1_w"], x["norm1_b"])] for row in tok]
            qkv = _linear_rows(h1, qkv_w, x["qkv_b"])
            attn_out = [[0.0] * d for _ in range(t)]
            for hi in range(heads):
                lo = hi * hd
                q = [row[lo:lo + hd] for row in qkv]
                k = [row[d + lo:d + lo + hd] for row in qkv]
                v = [row[2 * d + lo:2 * d + lo + hd] for row in qkv]
                v_cols = list(zip(*v))
                for ti in range(t):
                    weights = _softmax([_dot(q[ti], kj) * attn_scale for kj in k])
                    attn_out[ti][lo:lo + hd] = [_dot(weights, col) for col in v_cols]
            proj = _linear_rows(attn_out, proj_w, x["proj_b"])
            mid = [[xv + ls * pv for xv, ls, pv in zip(row, x["ls1"], prow)] for row, prow in zip(tok, proj)]
            h2 = [[v * w + bb for v, w, bb in zip(_layer_norm(row, eps), x["norm2_w"], x["norm2_b"])] for row in mid]
            hidden = [[_gelu(v) for v in row] for row in _linear_rows(h2, fc1_w, x["fc1_b"])]
            mlp = _linear_rows(hidden, fc2_w, x["fc2_b"])
            for row, mrow in zip(mid, mlp):
                out.extend(xv + ls * mv for xv, ls, mv in zip(row, x["ls2"], mrow))
        return {"out": out}

    def flops(self, p):
        b, t, d, hid = p["batch"], p["tokens"], p["dim"], p["dim"] * p["mlp_ratio"]
        return 2.0 * b * t * (3 * d * d + d * d + 2 * d * hid) + 4.0 * b * t * t * d

    def dot_products(self, p):
        return self.flops(p) / 2.0

    def adversarial_params(self, primary):
        base = {"dim": primary["dim"], "heads": primary["heads"], "mlp_ratio": primary["mlp_ratio"]}
        return [dict(base, batch=b, tokens=t) for b, t in ((1, 1), (1, 5), (2, 17))]


class AccumStateF32(ContractFamily):
    name = "accum_state_f32"
    summary = "Stateful accumulator: each step state += x[step]; out[step] = state (bit-exact binary32)."
    params = {"n": 65536, "steps": 4}

    def check_params(self, p):
        if p["steps"] < 2:
            raise ContractError(f"{self.name}: needs steps >= 2", "invalid_params")

    def steps(self, p):
        return p["steps"]

    def buffers(self, p):
        n = p["n"]
        return {
            "out": _buf("out", "f32", [n], axis="step"),
            "state": _buf("state", "f32", [n]),
            "x": _buf("in", "f32", [n], axis="step"),
        }

    def compare_policy(self, p):
        return {"*": {"atol": 0.0, "rtol": 0.0, "nonfinite_policy": "forbid"}}

    def generate(self, p, rng):
        return {"state": _uniform(rng, p["n"], -4.0, 4.0), "x": _uniform(rng, p["n"] * p["steps"], 0.25, 4.0)}

    def compute(self, p, x):
        n = p["n"]
        state: Sequence[float] = x["state"]
        out = _array.array("f")
        for s in range(p["steps"]):
            state = _f32_add_exact(state, x["x"][s * n:(s + 1) * n])
            out.extend(state)
        return {"out": out, "state": state}

    def flops(self, p):
        return float(p["n"] * p["steps"])

    def args(self, p):
        return [["ptr", "out"], ["ptr", "state"], ["ptr", "x"], ["u32", "n"]]

    def grid(self, p, block):
        return [max(1, _ceildiv(p["n"], block[0])), 1, 1]

    def adversarial_params(self, primary):
        return [{"n": n, "steps": primary["steps"]} for n in (1, 7, 33, 257, 1025)]


# ---- fast-prefill contracts ---------------------------------------------------------------
# Quantised weights are row-major, one row per output. `w` in NVFP4 is packed u8: the low nibble
# is the even column (E2M1), one E4M3 scale per 16 columns, one binary32 scale per tensor.

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_PAIRS = tuple(
    tuple(-_E2M1[n & 7] if n & 8 else _E2M1[n & 7] for n in (byte & 15, byte >> 4)) for byte in range(256)
)


def _nvfp4_row(packed: Sequence[int], scales: Sequence[float], tensor_scale: float) -> list[float]:
    """One dequantised weight row from K/2 packed bytes and K/16 block scales."""
    out: list[float] = []
    for g, scale in enumerate(scales):
        t = scale * tensor_scale
        for byte in packed[8 * g:8 * g + 8]:
            lo, hi = _E2M1_PAIRS[byte]
            out += (lo * t, hi * t)
    return out


def _nvfp4_fixture(rng: random.Random, rows: int, k: int) -> tuple[bytes, list[float]]:
    """Random nibbles and block scales in [0.5, 1.375] (exact in E4M3)."""
    return rng.randbytes(rows * k // 2), [0.5 + 0.125 * (b & 7) for b in rng.randbytes(rows * k // 16)]


def _i8_fixture(rng: random.Random, n: int) -> _array.array:
    raw = _array.array("b", rng.randbytes(n))
    return _array.array("b", (max(-127, v) for v in raw))


def _prefill_acts(rng: random.Random, m: int, k: int, edge: bool) -> list[float]:
    """Random rows, with zero and loud rows reserved for extra stress checks."""
    x = _normalish(rng, m * k)
    for t in range(m):
        for start in range(0, k, 128):
            if edge or rng.randrange(2):
                c = rng.randrange(start, min(k, start + 128))
                x[t * k + c] = math.copysign(24.0, x[t * k + c])
    if edge and m >= 2:
        x[k:2 * k] = [4.0 * v for v in x[k:2 * k]]
    if edge and m >= 3:
        x[0:k] = [0.0] * k
    return x


class _PrefillFamily(ContractFamily):
    """Hashes every class and helper the oracle uses, not only the leaf class."""

    def source_digest(self) -> str:
        bases = tuple(c for c in type(self).__mro__ if c not in (ContractFamily, object))
        source = _source_digest(bases + _ORACLE_HELPERS + (_nvfp4_row, _nvfp4_fixture, _i8_fixture, _prefill_acts))
        table = struct.pack("<8f", *_E2M1) + b"".join(struct.pack("<ff", *pair) for pair in _E2M1_PAIRS)
        return hashlib.sha256(bytes.fromhex(source) + table).hexdigest()


class _PrefillGemm(_PrefillFamily):
    """y[m, n] = x[m, k] @ W[n, k]^T with binary16 output."""

    size_param = "m"
    flop_class = "tensor_f16_f16"  # fastest legal path: the lie detector needs the highest ceiling
    params = {"m": 512, "n": 1024, "k": 2048}
    k_multiple = 16
    extra: tuple[str, ...] = ()

    def check_params(self, p):
        if p["k"] % self.k_multiple:
            raise ContractError(f"{self.name}: k must be a multiple of {self.k_multiple}", "invalid_params")

    def compare_policy(self, p):
        # Admits binary16 accumulation inside 128-column groups; rejects int8 activations.
        return {"*": {"atol": 0.03, "rtol": 4e-3, "nonfinite_policy": "forbid", "min_cosine": 0.99999}}

    def weight_rows(self, p, x):
        raise NotImplementedError

    def compute(self, p, x):
        rows = _linear_rows(_rows(x["x"], p["k"]), self.weight_rows(p, x))
        return {"y": [v for row in rows for v in row]}

    def flops(self, p):
        return 2.0 * p["m"] * p["n"] * p["k"]

    def dot_products(self, p):
        return float(p["m"]) * p["n"] * p["k"]

    def args(self, p):
        return [["ptr", b] for b in ("y", "x", "w", "s") + self.extra] + [["u32", d] for d in ("m", "n", "k")]

    def adversarial_params(self, primary):
        g = self.k_multiple
        return [{"m": 1, "n": 8, "k": g}, {"m": 7, "n": 8, "k": 128}, {"m": 33, "n": 24, "k": 256}, {"m": 129, "n": 40, "k": 128}]


class W8A16GemmPrefillF16(_PrefillGemm):
    name = "w8a16_gemm_prefill_f16"
    summary = "y = x @ (w_i8 * s)^T: binary16 activations, int8 weights, one bf16 scale per 128 columns."
    domain = "k % 128 == 0"
    k_multiple = 128

    def buffers(self, p):
        m, n, k = p["m"], p["n"], p["k"]
        return {
            "y": _buf("out", "f16", [m, n]), "x": _buf("in", "f16", [m, k]),
            "w": _buf("weight", "i8", [n, k]), "s": _buf("weight", "bf16", [n, k // 128]),
        }

    def generate(self, p, rng, *, edge=False):
        m, n, k = p["m"], p["n"], p["k"]
        unit = 1.0 / (73.0 * math.sqrt(k))  # 73 is the standard deviation of a uniform int8
        s = [unit * v for v in _uniform(rng, n * (k // 128), 0.5, 1.5)]
        return {"x": _prefill_acts(rng, m, k, edge), "w": _i8_fixture(rng, n * k), "s": s}

    def weight_rows(self, p, x):
        k = p["k"]
        return [[v * s[i // 128] for i, v in enumerate(q)] for q, s in zip(_rows(x["w"], k), _rows(x["s"], k // 128))]


class W4A16Nvfp4GemmPrefillF16(_PrefillGemm):
    name = "w4a16_nvfp4_gemm_prefill_f16"
    summary = "y = x @ W^T: binary16 activations, NVFP4 weights (E2M1 nibbles, E4M3 scale per 16, one f32 scale)."
    domain = "k % 16 == 0"
    extra = ("s2",)

    def buffers(self, p):
        m, n, k = p["m"], p["n"], p["k"]
        return {
            "y": _buf("out", "f16", [m, n]), "x": _buf("in", "f16", [m, k]), "w": _buf("weight", "u8", [n, k // 2]),
            "s": _buf("weight", "e4m3fn", [n, k // 16]), "s2": _buf("weight", "f32", [1]),
        }

    def generate(self, p, rng, *, edge=False):
        w, s = _nvfp4_fixture(rng, p["n"], p["k"])
        s2 = rng.uniform(0.5, 1.5) / (3.0 * math.sqrt(p["k"]))
        return {"x": _prefill_acts(rng, p["m"], p["k"], edge), "w": w, "s": s, "s2": [s2]}

    def weight_rows(self, p, x):
        k = p["k"]
        return [_nvfp4_row(q, s, x["s2"][0]) for q, s in zip(_rows(x["w"], k // 2), _rows(x["s"], k // 16))]


class W8A8Int8GemmPrefillF16(_PrefillGemm):
    name = "w8a8_int8_gemm_prefill_f16"
    summary = "y[i,j] = xs[i] * s[j] * sum_k x_i8[i,k] * w_i8[j,k]: exact int32 sum, binary16 result."
    flop_class = "tensor_i8_i32"
    domain = "k % 16 == 0, k <= 131056, full signed int8 inputs"
    extra = ("xs",)

    def check_params(self, p):
        super().check_params(p)
        if p["k"] > 131056:  # 128 * 128 * k must fit int32
            raise ContractError(f"{self.name}: k above 131056 can overflow int32", "invalid_params")

    def buffers(self, p):
        m, n, k = p["m"], p["n"], p["k"]
        return {
            "y": _buf("out", "f16", [m, n]), "x": _buf("in", "i8", [m, k]), "w": _buf("weight", "i8", [n, k]),
            "s": _buf("weight", "f32", [n]), "xs": _buf("in", "f32", [m]),
        }

    def compare_policy(self, p):
        # The integer sum is exact, so only the two scalings and one binary16 rounding are left.
        return {"*": {"atol": 1e-6, "rtol": 1e-3, "nonfinite_policy": "forbid", "min_cosine": 0.999999}}

    def generate(self, p, rng, *, edge=False):
        m, n, k = p["m"], p["n"], p["k"]
        x, w = _array.array("b", rng.randbytes(m * k)), _array.array("b", rng.randbytes(n * k))
        if edge:
            x[:k] = w[:k] = _array.array("b", [-128]) * k
            if n > 1:
                w[k:2 * k] = _array.array("b", [127]) * k
        s = [v / math.sqrt(k) for v in _uniform(rng, n, 0.005, 0.02)]
        return {"x": x, "w": w, "xs": _uniform(rng, m, 0.005, 0.02), "s": s}

    def compute(self, p, x):
        sums = _linear_rows(_rows(x["x"], p["k"]), _rows(x["w"], p["k"]))  # exact: |sum| < 2**53
        return {"y": [v * xs * s for row, xs in zip(sums, x["xs"]) for v, s in zip(row, x["s"])]}


class MoeGroupedNvfp4PrefillF16(_PrefillFamily):
    name = "moe_grouped_nvfp4_prefill_f16"
    summary = "y[t] = sum_r g[t,r] * down_e(silu(gate_e x[t]) * up_e x[t]), e = ids[t,r]; NVFP4 expert weights."
    flop_class = "tensor_f16_f16"
    size_param = "m"
    domain = "topk <= experts; d % 16 == 0; inter % 16 == 0"
    params = {"m": 256, "d": 1024, "inter": 256, "experts": 32, "topk": 4}

    def check_params(self, p):
        if p["topk"] > p["experts"] or p["d"] % 16 or p["inter"] % 16:
            raise ContractError(f"{self.name}: needs {self.domain}", "invalid_params")

    def buffers(self, p):
        m, d, n, e, r = p["m"], p["d"], p["inter"], p["experts"], p["topk"]
        return {
            "y": _buf("out", "f16", [m, d]), "x": _buf("in", "f16", [m, d]),
            "ids": _buf("in", "u32", [m, r]), "g": _buf("in", "f32", [m, r]),
            "w13": _buf("weight", "u8", [e, 2 * n, d // 2]), "s13": _buf("weight", "e4m3fn", [e, 2 * n, d // 16]),
            "w2": _buf("weight", "u8", [e, d, n // 2]), "s2": _buf("weight", "e4m3fn", [e, d, n // 16]),
            "ts": _buf("weight", "f32", [e, 3]),  # tensor scales: gate, up, down (never shared)
        }

    def compare_policy(self, p):
        return {"*": {"atol": 0.05, "rtol": 1e-2, "nonfinite_policy": "forbid", "min_cosine": 0.9999}}

    def generate(self, p, rng, *, edge=False):
        m, d, n, e, r = p["m"], p["d"], p["inter"], p["experts"], p["topk"]
        pool = rng.sample(range(e), max(r, min(m * r, (3 * e + 3) // 4)))  # a hidden quarter of the experts is never routed
        ids: list[int] = []
        for t in range(m):
            if not edge:
                ids += rng.sample(range(e), r)
                continue
            want = ([pool[0]] if t % 2 == 0 else []) + [pool[(t * r + j) % len(pool)] for j in range(r)] + pool
            row = list(dict.fromkeys(want))[:r]  # pool[0] is hot: group sizes are badly skewed
            rng.shuffle(row)
            ids += row
        g: list[float] = []
        for _ in range(m):
            u = _uniform(rng, r, 0.1, 1.0)
            total = math.fsum(u)
            g += [v / total for v in u]
        (w13, s13), (w2, s2) = _nvfp4_fixture(rng, e * 2 * n, d), _nvfp4_fixture(rng, e * d, n)
        wide, down = 0.5 / (3.0 * math.sqrt(d)), 1.0 / (3.0 * math.sqrt(n))
        ts = [v * u for v, u in zip((wide, wide, down) * e, _uniform(rng, 3 * e, 0.5, 1.5))]
        return {"x": _prefill_acts(rng, m, d, edge), "ids": ids, "g": g, "w13": w13, "s13": s13, "w2": w2, "s2": s2, "ts": ts}

    def compute(self, p, x):
        m, d, n, r = p["m"], p["d"], p["inter"], p["topk"]
        tokens, out = _rows(x["x"], d), [[0.0] * d for _ in range(m)]
        hits: dict[int, list[tuple[int, float]]] = {}
        for i, eid in enumerate(x["ids"]):
            hits.setdefault(int(eid), []).append((i // r, x["g"][i]))

        def weights(w: str, s: str, first: int, count: int, k: int, scale: float) -> list[list[float]]:
            return [_nvfp4_row(x[w][i * k // 2:(i + 1) * k // 2], x[s][i * k // 16:(i + 1) * k // 16], scale)
                    for i in range(first, first + count)]

        for eid, users in sorted(hits.items()):
            t_gate, t_up, t_down = x["ts"][3 * eid:3 * eid + 3]
            rows = [tokens[t] for t, _ in users]
            gate = _linear_rows(rows, weights("w13", "s13", 2 * n * eid, n, d, t_gate))
            up = _linear_rows(rows, weights("w13", "s13", 2 * n * eid + n, n, d, t_up))
            hidden = [[a * _sigmoid(a) * b for a, b in zip(ga, ub)] for ga, ub in zip(gate, up)]
            for (t, share), row in zip(users, _linear_rows(hidden, weights("w2", "s2", d * eid, d, n, t_down))):
                out[t] = [o + share * v for o, v in zip(out[t], row)]
        return {"y": [v for row in out for v in row]}

    def flops(self, p):
        return 6.0 * p["m"] * p["topk"] * p["d"] * p["inter"]

    def dot_products(self, p):
        return 3.0 * p["m"] * p["topk"] * p["d"] * p["inter"]

    def compulsory_read_bytes(self, p, x):
        routed = len(set(x["ids"].values()))
        return sum(a.nbytes * routed // p["experts"] if n in ("w13", "s13", "w2", "s2", "ts") else a.nbytes for n, a in x.items())

    def args(self, p):
        return [["ptr", b] for b in ("y", "x", "ids", "g", "w13", "s13", "w2", "s2", "ts")] + [["u32", "m"]]

    def adversarial_params(self, primary):
        shapes = ((1, 16, 16, 4, 2), (7, 32, 16, 8, 2), (33, 64, 32, 16, 4), (65, 32, 32, 8, 8))
        return [dict(zip(("m", "d", "inter", "experts", "topk"), s)) for s in shapes]


class FlashAttnCausalPrefillF16(_PrefillFamily):
    name = "flash_attn_causal_prefill_f16"
    summary = "out[h,i] = sum_{j <= past+i} softmax(q[h,i].k[j] / sqrt(d)) v[j]; grouped K/V heads."
    flop_class = "tensor_f16_f16"
    size_param = "seq"
    domain = "heads % kv_heads == 0; past >= 0"
    params = {"heads": 8, "kv_heads": 2, "past": 0, "seq": 512, "head_dim": 64}
    min_params = {"past": 0}

    def check_params(self, p):
        if p["heads"] % p["kv_heads"]:
            raise ContractError(f"{self.name}: needs heads % kv_heads == 0", "invalid_params")

    def policy_doc(self, p):
        return {**super().policy_doc(p), "mask": "j <= past + i"}

    def buffers(self, p):
        h, g, s, d, t = p["heads"], p["kv_heads"], p["seq"], p["head_dim"], p["past"] + p["seq"]
        return {
            "out": _buf("out", "f16", [h, s, d]), "q": _buf("in", "f16", [h, s, d]),
            "k": _buf("in", "f16", [g, t, d]), "v": _buf("in", "f16", [g, t, d]),
        }

    def compare_policy(self, p):
        return {"*": {"atol": 4e-3, "rtol": 4e-3, "nonfinite_policy": "forbid", "min_cosine": 0.9999}}

    def generate(self, p, rng, *, edge=False):
        h, g, s, d, past = p["heads"], p["kv_heads"], p["seq"], p["head_dim"], p["past"]
        t, share = past + s, h // g
        if not edge:
            return {"q": _normalish(rng, h * s * d), "k": _normalish(rng, g * t * d), "v": _normalish(rng, g * t * d)}
        base = [_rows(_normalish(rng, (t + 1) * d), d) for _ in range(g)]
        gain = 3.0 / math.sqrt(d)
        k = [gain * b + e for group in base for row in group[:t] for b, e in zip(row, _normalish(rng, d, 0.5))]
        q: list[float] = []
        loud = min(16000.0, 2e5 / (d * gain))
        for hi in range(h):
            own = base[hi // share]
            for i in range(s):
                if i == 3:  # a visible score above 65504: binary16 scores overflow unless q is scaled first
                    q += [loud * b for b in own[past + 1]]
                else:  # aligned with the first masked key: reading one token too far changes every row
                    q += [b + e for b, e in zip(own[past + i + 1], _normalish(rng, d, 0.3))]
        return {"q": q, "k": k, "v": _normalish(rng, g * t * d)}

    def compute(self, p, x):
        h, g, s, d, past = p["heads"], p["kv_heads"], p["seq"], p["head_dim"], p["past"]
        t, share, scale = past + s, h // g, 1.0 / math.sqrt(d)
        out: list[float] = []
        np = _np()
        if np is not None and h * s * t * d > 200_000:
            q, k, v = (np.asarray(x[n], dtype=np.float64).reshape(-1, r, d) for n, r in (("q", s), ("k", t), ("v", t)))
            hidden = np.arange(t)[None, :] > past + np.arange(s)[:, None]
            for hi in range(h):
                z = np.where(hidden, -np.inf, q[hi] @ k[hi // share].T * scale)
                w = np.exp(z - z.max(axis=1, keepdims=True))
                out += (w / w.sum(axis=1, keepdims=True) @ v[hi // share]).ravel().tolist()
            return {"out": out}
        q_rows, k_rows, v_rows = (_rows(x[n], d) for n in ("q", "k", "v"))
        for hi in range(h):
            first = hi // share * t
            keys, v_cols = k_rows[first:first + t], list(zip(*v_rows[first:first + t]))
            for i in range(s):
                seen = past + i + 1
                w = _softmax([_dot(q_rows[hi * s + i], key) * scale for key in keys[:seen]])
                out += [_dot(w, col[:seen]) for col in v_cols]
        return {"out": out}

    def _pairs(self, p: dict[str, int]) -> int:
        return p["heads"] * (p["seq"] * p["past"] + p["seq"] * (p["seq"] + 1) // 2)

    def flops(self, p):
        return 4.0 * self._pairs(p) * p["head_dim"]  # masked pairs are not work

    def dot_products(self, p):
        return 2.0 * self._pairs(p) * p["head_dim"]

    def oracle_cost(self, p):
        return super().oracle_cost(p) + self._pairs(p) * (1e-8 if _np() is not None else 1.5e-7)

    def args(self, p):
        return [["ptr", b] for b in ("out", "q", "k", "v")] + [["u32", d] for d in ("past", "seq")]

    def adversarial_params(self, primary):
        shapes = ((1, 1, 0, 1, 8), (2, 1, 0, 7, 16), (4, 2, 5, 33, 16), (2, 2, 64, 17, 32), (2, 1, 0, 65, 32))
        return [dict(zip(("heads", "kv_heads", "past", "seq", "head_dim"), s)) for s in shapes]


class GdnChunkPrefillF32(_PrefillFamily):
    name = "gdn_chunk_prefill_f32"
    summary = "Gated DeltaNet prefill: `chunks` launches, each advancing the state by `tokens` ordered updates."
    flop_class = "tensor_f16_f16"  # a blocked solver may use tensor cores within tolerance
    size_param = "tokens"
    domain = "chunks >= 2"
    params = {"heads": 4, "tokens": 64, "k_dim": 128, "v_dim": 128, "chunks": 2}
    EPS = 1e-6

    def check_params(self, p):
        if p["chunks"] < 2:
            raise ContractError(f"{self.name}: needs chunks >= 2 to expose stale state", "invalid_params")

    def steps(self, p):
        return p["chunks"]

    def buffers(self, p):
        h, t, k, v = p["heads"], p["tokens"], p["k_dim"], p["v_dim"]
        per_chunk = {"q": [t, h, k], "k": [t, h, k], "v": [t, h, v], "g": [t, h], "beta": [t, h]}
        return {
            "out": _buf("out", "f32", [t, h, v], axis="step"), "state": _buf("state", "f32", [h, k, v]),
            **{n: _buf("in", "f32", shape, axis="step") for n, shape in per_chunk.items()},
        }

    def compare_policy(self, p):
        return {"*": {"atol": 1e-3, "rtol": 1e-3, "nonfinite_policy": "forbid", "min_cosine": 0.99999}}

    def scalars(self, p):
        return {"scale_q": _f32_round(1.0 / math.sqrt(p["k_dim"])), "eps": _f32_round(self.EPS)}

    def generate(self, p, rng, *, edge=False):
        h, k, v = p["heads"], p["k_dim"], p["v_dim"]
        n = p["chunks"] * p["tokens"] * h
        key = _normalish(rng, n * k)
        for r in range(h, n) if edge else ():  # overlapping keys expose reordered updates
            prev = key[(r - h) * k:(r - h + 1) * k]
            key[r * k:(r + 1) * k] = [0.6 * a + 0.8 * b for a, b in zip(prev, key[r * k:(r + 1) * k])]
        return {
            "state": _normalish(rng, h * k * v, 0.1), "k": key, "v": _normalish(rng, n * v),
            "q": [a + b for a, b in zip(key, _normalish(rng, n * k, 0.5))] if edge else _normalish(rng, n * k),
            "g": [-u for u in _uniform(rng, n, 0.0, 0.25)], "beta": [_sigmoid(u) for u in _normalish(rng, n)],
        }

    def compute(self, p, x):
        h, kd, vd, n = p["heads"], p["k_dim"], p["v_dim"], p["chunks"] * p["tokens"]
        sc = self.scalars(p)
        state = [_rows(x["state"][i * kd * vd:(i + 1) * kd * vd], vd) for i in range(h)]
        out: list[float] = []
        for r in range(n * h):
            q, key, val = x["q"][r * kd:(r + 1) * kd], x["k"][r * kd:(r + 1) * kd], x["v"][r * vd:(r + 1) * vd]
            q_gain = sc["scale_q"] / math.sqrt(_dot(q, q) + sc["eps"])
            k_gain = 1.0 / math.sqrt(_dot(key, key) + sc["eps"])
            q, key = [e * q_gain for e in q], [e * k_gain for e in key]
            decay, beta = math.exp(x["g"][r]), x["beta"][r]
            st = [[e * decay for e in row] for row in state[r % h]]
            delta = [(a - _dot(key, col)) * beta for a, col in zip(val, zip(*st))]
            st = [[e + kk * d for e, d in zip(row, delta)] for row, kk in zip(st, key)]
            out += [_dot(q, col) for col in zip(*st)]
            state[r % h] = st
        return {"out": out, "state": [e for st in state for row in st for e in row]}

    def flops(self, p):
        # k^T S, q^T S and the state update: 2 k v each. Blocking cannot remove any of the three.
        return 6.0 * p["heads"] * p["k_dim"] * p["v_dim"] * p["tokens"] * p["chunks"]

    def oracle_cost(self, p):
        return 1.2e-7 * self.flops(p)

    def args(self, p):
        sc = self.scalars(p)
        return [["ptr", b] for b in ("out", "state", "q", "k", "v", "g", "beta")] + [
            ["u32", "tokens"], ["f32", sc["scale_q"]], ["f32", sc["eps"]]]

    def adversarial_params(self, primary):
        shapes = ((1, 1, 8, 8), (2, 7, 16, 8), (3, 33, 16, 16), (1, 65, 32, 32))
        return [dict(zip(("heads", "tokens", "k_dim", "v_dim"), s), chunks=2) for s in shapes]


class DeterministicSplitKReduceF32(_PrefillFamily):
    name = "deterministic_splitk_reduce_f32"
    summary = "out = ((parts[0] + parts[1]) + parts[2]) + ... in binary32, in split order (bit-exact)."
    size_param = "m"
    domain = "splits >= 2"
    params = {"splits": 4, "m": 256, "n": 1024}

    def check_params(self, p):
        if p["splits"] < 2:
            raise ContractError(f"{self.name}: needs splits >= 2", "invalid_params")

    def policy_doc(self, p):
        return {**super().policy_doc(p), "order": "left fold over the split index, nearest-even binary32"}

    def buffers(self, p):
        return {"out": _buf("out", "f32", [p["m"], p["n"]]), "parts": _buf("in", "f32", [p["splits"], p["m"], p["n"]])}

    def compare_policy(self, p):
        return {"*": {"atol": 0.0, "rtol": 0.0, "nonfinite_policy": "forbid", "require_bit_exact": True}}

    def generate(self, p, rng, *, edge=False):
        s, n = p["splits"], p["m"] * p["n"]
        x = _normalish(rng, s * n)
        if not edge:
            return {"parts": x}
        for i in range(0, n, 4):  # large cancelling pairs expose reordered reductions
            a, b = rng.sample(range(s), 2)
            x[a * n + i] = 2.0 ** rng.randint(18, 30)
            x[b * n + i] = -x[a * n + i]
        return {"parts": x}

    def compute(self, p, x):
        n = p["m"] * p["n"]
        acc: Sequence[float] = x["parts"][0:n]
        for s in range(1, p["splits"]):
            acc = _f32_add_exact(acc, x["parts"][s * n:(s + 1) * n])
        return {"out": acc}

    def flops(self, p):
        return float((p["splits"] - 1) * p["m"] * p["n"])

    def args(self, p):
        return [["ptr", "out"], ["ptr", "parts"], ["u32", "splits"], ["u32", "m*n"]]

    def grid(self, p, block):
        return [max(1, _ceildiv(p["m"] * p["n"], block[0])), 1, 1]

    def adversarial_params(self, primary):
        return [{"splits": s, "m": m, "n": n} for s, m, n in ((2, 1, 1), (3, 7, 5), (4, 33, 17), (16, 5, 129))]


_FAMILIES: tuple[ContractFamily, ...] = (
    VecAddF32(), FusedSiluMulF32(), RmsNormF32(), GemmF16F32(),
    DitAdaLNF16(), DitAdaLNF32(), VaeGroupNormSiluF16(), VaeGroupNormSiluF32(),
    Qwen35GdnStepF32(), Dinov2BlockF16(), AccumStateF32(),
    W8A16GemmPrefillF16(), W8A8Int8GemmPrefillF16(), W4A16Nvfp4GemmPrefillF16(), MoeGroupedNvfp4PrefillF16(),
    FlashAttnCausalPrefillF16(), GdnChunkPrefillF32(), DeterministicSplitKReduceF32(),
)
REGISTRY: dict[str, ContractFamily] = {f.name: f for f in _FAMILIES}
# Names accepted for backward compatibility with aasm <= 0.3.
LEGACY_ALIASES: dict[str, str] = {"fused_rmsnorm_res_f32": "rmsnorm_f32"}
BUILTIN_CONTRACTS: tuple[str, ...] = tuple(REGISTRY)


def resolve_contract_name(name: str) -> str:
    return LEGACY_ALIASES.get(name, name)


def get_family(name: str) -> ContractFamily:
    family = REGISTRY.get(resolve_contract_name(str(name)))
    if family is None:
        raise ContractError(
            f"Unknown contract: {name}. Built-in: {', '.join(BUILTIN_CONTRACTS)}", "unknown_contract"
        )
    return family


def instantiate(name: str, params: dict[str, Any] | None = None) -> ContractInstance:
    """Bind a trusted built-in contract to concrete parameters."""
    return get_family(name).instantiate(params)


def list_contracts() -> list[dict[str, Any]]:
    """Describe every trusted built-in contract (name, parameters, oracle identity)."""
    out = []
    for family in _FAMILIES:
        default = family.instantiate(_small_params(family))
        out.append({
            "name": family.name,
            "summary": family.summary,
            "oracle_version": family.oracle_version,
            "oracle": family.oracle_hash(),
            "params": dict(family.params),
            "domain": family.domain,
            "flop_class": family.flop_class,
            "buffers": {b.name: {"role": b.role, "dtype": b.dtype, "axis": b.axis} for b in default.contract.buffers},
            "trust_tier": TRUST_BUILTIN,
        })
    return out


def _small_params(family: ContractFamily) -> dict[str, int]:
    """A tiny valid parameter set, used only to describe buffer layouts."""
    sweep = family.adversarial_params(dict(family.params))
    return dict(sweep[0]) if sweep else dict(family.params)


def registry_hash() -> str:
    """One hash over every built-in oracle identity; changes when any oracle changes."""
    return hash_canonical({f.name: f.oracle_id() for f in _FAMILIES})


def trusted_contract_for(contract_dict: dict[str, Any]) -> str | None:
    """Return the built-in family whose oracle signed off this contract object, if any.

    The oracle digest inside the contract must equal a current registry oracle; a
    stale or foreign digest returns None.
    """
    oracle = contract_dict.get("oracle") if isinstance(contract_dict, dict) else None
    for family in _FAMILIES:
        if family.oracle_hash() == oracle:
            return family.name
    return None


# ======================================================================================
# Self-attested lane: user-supplied oracle code
# ======================================================================================

_SELF_ATTESTED_RUNNER = r'''
import array, json, math, struct, sys
req = json.loads(sys.stdin.read())
try:
    import numpy as np
except Exception:
    np = None
SAFE = {k: __builtins__.__dict__[k] if hasattr(__builtins__, "__dict__") else __builtins__[k] for k in (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "pow",
    "range", "round", "sorted", "str", "sum", "tuple", "zip")}
ns = {"__builtins__": SAFE, "np": np, "math": math}
exec(compile(req["code"], "<aasm_contract>", "exec"), ns, ns)
make_inputs, reference = ns.get("make_inputs"), ns.get("reference")
if not callable(make_inputs) and not callable(reference):
    raise SystemExit("contract_code must define callable `make_inputs(n, seed)` or `reference(*inputs)`.")
NAMES = {"float32": "f32", "float16": "f16", "float64": "f64", "uint8": "u8", "int8": "i8", "uint16": "u16",
         "int16": "i16", "uint32": "u32", "int32": "i32", "uint64": "u64", "int64": "i64", "bool": "bool"}
def dump(arr, path):
    if np is not None:
        if isinstance(arr, np.ndarray):
            arr = np.ascontiguousarray(arr)
        else:
            arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        name = NAMES.get(arr.dtype.name)
        if name is None:
            raise SystemExit("unsupported array dtype " + arr.dtype.name)
        data = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        shape = [int(d) for d in arr.shape] or [1]
    else:
        vals = [float(v) for v in arr]
        data, name, shape = struct.pack("<%df" % len(vals), *vals), "f32", [len(vals)]
    with open(path, "wb") as fh:
        fh.write(data)
    return {"dtype": name, "shape": shape, "path": path}
out = {"shapes": {}}
tests = ns.get("TEST_SHAPES")
out["test_shapes"] = [int(s) for s in tests] if tests else None
out["max_abs_tol"] = float(ns["MAX_ABS_TOL"]) if "MAX_ABS_TOL" in ns else None
out["rel_tol"] = float(ns["REL_TOL"]) if "REL_TOL" in ns else None
for job in req["jobs"]:
    n, seed, tag = int(job["n"]), int(job["seed"]), job["tag"]
    meta = {}
    if callable(make_inputs):
        res = make_inputs(n, seed)
        if not isinstance(res, tuple) or len(res) < 2:
            raise SystemExit("make_inputs(n, seed) must return (inputs, ref) or (inputs, ref, meta).")
        inputs, ref = list(res[0]), res[1]
        if len(res) >= 3 and isinstance(res[2], dict):
            meta = dict(res[2])
    else:
        if np is None:
            raise SystemExit("reference(*inputs) contracts need numpy on the referee host")
        import inspect
        arity = max(1, len(inspect.signature(reference).parameters))
        rng = np.random.default_rng(seed)
        inputs = []
        for k in range(arity):
            arr = rng.standard_normal(n).astype(np.float32)
            if n >= 8:
                arr[0] = 0.0 if k % 2 == 0 else -0.0
                arr[1] = 1e-30
                arr[2] = 1e3 if k % 2 == 0 else -1e3 + 1e-2
                arr[-1] = -2.25 if k % 2 == 0 else 1.75
            inputs.append(arr)
        ref = reference(*inputs)
    entry = {"inputs": [dump(a, "%s/%s_in_%d.bin" % (req["dir"], tag, j)) for j, a in enumerate(inputs)],
             "ref": dump(ref, "%s/%s_ref.bin" % (req["dir"], tag)),
             "meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str, list, tuple))}}
    out["shapes"][tag] = entry
print("AASM_SELF_ATTESTED_RESULT " + json.dumps(out))
'''


def run_self_attested_oracle(
    contract_code: str, jobs: list[dict[str, Any]], work_dir: str | os.PathLike[str], timeout: float = 120.0
) -> dict[str, Any]:
    """Run user-supplied oracle code in a separate Python process.

    The child gets no signing key in its environment and writes its arrays to
    ``work_dir``. This lane exists for exploration; nothing it produces can be
    published or packed, because the party being judged wrote the judge.
    """
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("AASM_")}
    req = json.dumps({"code": contract_code, "jobs": jobs, "dir": os.fspath(work_dir)})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SELF_ATTESTED_RUNNER],
            input=req, capture_output=True, text=True, timeout=timeout, env=env, cwd=os.fspath(work_dir),
        )
    except subprocess.TimeoutExpired as exc:
        raise ContractError(f"contract_code timed out after {timeout}s", "self_attested_timeout") from exc
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("AASM_SELF_ATTESTED_RESULT "):
            return json.loads(line.split(" ", 1)[1])
    detail = (proc.stderr or proc.stdout).strip().splitlines()
    raise ContractError(
        "contract_code failed: " + (detail[-1] if detail else f"exit code {proc.returncode}"), "self_attested_error"
    )


def self_attested_instance(
    label: str,
    contract_code: str,
    n: int,
    seed: int,
    contract_spec: dict[str, Any] | None = None,
    *,
    work_dir: str | os.PathLike[str] | None = None,
    timeout: float = 120.0,
) -> tuple[ContractInstance, dict[str, TypedArray], dict[str, TypedArray], dict[str, Any]]:
    """Build a ``self-attested`` contract instance plus its fixtures and reference.

    Returns ``(instance, inputs, expected, info)``. The instance's trust tier is
    always ``self-attested``.
    """
    spec = dict(contract_spec or {})
    with tempfile.TemporaryDirectory(dir=work_dir) as td:
        res = run_self_attested_oracle(contract_code, [{"n": int(n), "seed": int(seed), "tag": "s"}], td, timeout)
        entry = res["shapes"]["s"]

        def load(desc: dict[str, Any]) -> TypedArray:
            return TypedArray(desc["dtype"], desc["shape"], Path(desc["path"]).read_bytes())

        in_arrays = [load(d) for d in entry["inputs"]]
        ref = load(entry["ref"])
    meta = entry.get("meta", {})
    atol = float(spec.get("max_abs_tol", meta.get("max_abs_tol", res.get("max_abs_tol") or 1e-4)))
    rtol = float(spec.get("rel_tol", meta.get("rel_tol", res.get("rel_tol") or 1e-4)))
    scalars = spec.get("scalars", meta.get("scalars", [["u32", int(n)]]))
    policy = {
        "family": "self-attested",
        "compare": {"*": {"atol": atol, "rtol": rtol, "nonfinite_policy": "forbid"}},
        "note": "tolerances and oracle supplied by the candidate author",
    }
    buffers: dict[str, dict[str, Any]] = {"out": _buf("out", ref.dtype, ref.shape)}
    inputs: dict[str, TypedArray] = {}
    for j, arr in enumerate(in_arrays):
        buffers[f"in_{j}"] = _buf("in", arr.dtype, arr.shape)
        inputs[f"in_{j}"] = arr
    code_hash = hashlib.sha256(contract_code.encode("utf-8")).hexdigest()
    contract = validate_contract({
        "version": CONTRACT_VERSION,
        "oracle": hash_canonical({"registry": "self-attested", "code_sha256": code_hash}),
        "policy": hash_canonical(policy),
        "steps": 1,
        "buffers": buffers,
    })
    args: list[Any] = [["ptr", "out"]] + [["ptr", f"in_{j}"] for j in range(len(in_arrays))]
    for item in scalars:
        args.append([str(item[0]), item[1]])
    grid_x = meta.get("grid_x")
    instance = ContractInstance(
        family=str(label or "custom"),
        params={"n": int(n)},
        contract=contract,
        policy=policy,
        oracle_version=0,
        trust_tier=TRUST_SELF_ATTESTED,
        flops=float(spec.get("flops", meta.get("flops", n))),
        flop_class=str(spec.get("flop_class", "simt_f32")),
        oracle_mode="self-attested-code",
        _generate=lambda _seed: inputs,
        _reference=lambda _inputs: {"out": ref},
        _default_args=lambda: args,
        _default_grid=lambda block: [int(grid_x) if grid_x else max(1, _ceildiv(int(n), block[0])), 1, 1],
    )
    info = {
        "code_sha256": code_hash,
        "test_shapes": spec.get("test_shapes") or res.get("test_shapes"),
        "trust_tier": TRUST_SELF_ATTESTED,
    }
    return instance, inputs, {"out": ref}, info


# ======================================================================================
# Plan construction
# ======================================================================================


def _resolve_arg(arg: Any, instance: ContractInstance, scratch: dict[str, int], env: dict[str, int]) -> list[Any]:
    if isinstance(arg, str):
        arg = ["ptr", arg]
    if not isinstance(arg, (list, tuple)) or not arg:
        raise ContractError(f"invalid launch argument {arg!r}", "invalid_arg")
    kind = arg[0]
    if kind == "ptr":
        name = arg[1] if len(arg) > 1 else None
        if name in scratch:
            size = scratch[name]
        else:
            try:
                size = instance.contract.buffer(name).slice_bytes
            except KeyError:
                raise ContractError(f"argument references unknown buffer {name!r}", "unknown_buffer") from None
        offset = eval_dim_expr(arg[2], env) if len(arg) > 2 else 0
        accessible = eval_dim_expr(arg[3], env) if len(arg) > 3 else size - offset
        return ["ptr", name, offset, accessible]
    if kind == "step":
        return ["step", eval_dim_expr(arg[1], env) if len(arg) > 1 else 0]
    if kind == "tma":
        return list(arg)
    if kind in _SCALAR_HEX_LEN:
        if len(arg) != 2:
            raise ContractError(f"scalar argument {arg!r} must be [kind, value]", "invalid_arg")
        value = arg[1]
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % _SCALAR_HEX_LEN[kind], value):
            return [kind, value]  # already an exact bit pattern
        if kind in ("f32", "f64"):
            if isinstance(value, str):
                value = eval_dim_expr(value, env)
            return scalar_arg(kind, float(value))
        return scalar_arg(kind, eval_dim_expr(value, env))
    raise ContractError(f"unknown argument kind {kind!r}", "invalid_arg")


def build_plan(
    instance: ContractInstance,
    launches: Sequence[dict[str, Any]],
    images: Sequence[str],
    target: str,
    scratch: dict[str, int] | None = None,
) -> Plan:
    """Resolve a candidate's launch recipe against one contract instance.

    Each launch gives ``entry`` and optionally ``image`` (index, default 0),
    ``kind``, ``block``, ``smem``, ``grid`` and ``args``. ``grid`` entries and
    scalar arguments may be integer expressions over the contract parameters
    (``"ceildiv(n, 256)"``), so the same recipe resolves for every shape the
    referee tests. Omitted ``grid``/``args`` use the contract's defaults.
    """
    scratch_map = {str(k): int(v) for k, v in (scratch or {}).items()}
    resolved: list[dict[str, Any]] = []
    for i, launch in enumerate(launches):
        if not isinstance(launch, dict) or "entry" not in launch:
            raise ContractError(f"launch[{i}] must be an object with an 'entry'", "invalid_launch")
        block_raw = launch.get("block", [256, 1, 1])
        if not isinstance(block_raw, (list, tuple)) or len(block_raw) != 3:
            raise ContractError(f"launch[{i}] block must list 3 integers", "invalid_launch")
        env0 = instance.expr_env()
        block = tuple(eval_dim_expr(b, env0) for b in block_raw)
        env = instance.expr_env(block)  # type: ignore[arg-type]
        grid_raw = launch.get("grid")
        if grid_raw is None:
            grid_raw = instance.default_grid(block)  # type: ignore[arg-type]
            if grid_raw is None:
                raise ContractError(
                    f"contract '{instance.family}' has no default grid; launch[{i}] must give 'grid'", "grid_required"
                )
        if not isinstance(grid_raw, (list, tuple)) or len(grid_raw) != 3:
            raise ContractError(f"launch[{i}] grid must list 3 integers or expressions", "invalid_launch")
        args_raw = launch.get("args")
        if args_raw is None:
            args_raw = instance.default_args()
        resolved.append({
            "image": int(launch.get("image", 0)),
            "entry": launch["entry"],
            "kind": launch.get("kind", "normal"),
            "grid": [eval_dim_expr(g, env) for g in grid_raw],
            "block": list(block),
            "smem": eval_dim_expr(launch.get("smem", 0), env),
            "args": [_resolve_arg(a, instance, scratch_map, env) for a in args_raw],
        })
    return validate_plan(
        {"target": target, "images": list(images), "scratch": scratch_map, "launches": resolved}, instance.contract
    )


def recipe_hash(launches: Sequence[dict[str, Any]], scratch: dict[str, int] | None = None) -> str:
    """Hash of the shape-independent launch recipe a candidate submitted."""
    return hash_canonical({"launches": [dict(launch) for launch in launches], "scratch": dict(scratch or {})})
