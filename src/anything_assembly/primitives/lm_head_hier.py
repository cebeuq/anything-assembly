"""Exact, lossless hierarchical bit-split argmax for W8_G128 LM heads (stdlib only).

Format (the W8_G128 bytes regrouped into bit planes, plus two FP32 norms per row):
  q in [-127..127], u = q + 128 in [1..255], one scale s per 128-column group (g = k // 128).
  2+2+4 split: hi2 = (u >> 6) & 3, mid2 = (u >> 4) & 3, lo4 = u & 15
               u = (hi2 << 6) + (mid2 << 4) + lo4,   hi4 = (hi2 << 2) | mid2 = u >> 4
               248,320 x 2,048 head: hi2 plane 127.1 MB, mid2 plane 127.1 MB, lo4 plane 254.3 MB.
  3+5 split:   hi3 = u >> 5, lo5 = u & 31.

Theorem (Cauchy-Schwarz). For a prefix with center c (hi2: hi2*64 + 31.5, hi4: hi4*16 + 7.5,
hi3: hi3*32 + 15.5) and residual r = u - c (|r| <= 31.5, 7.5, 15.5):
    z[n] = sum_k h[k] (u - 128) s = a[n] + sum_k h[k] r s,     a[n] = sum_k h[k] (c - 128) s
    |z[n] - a[n]| <= ||h||_2 * r_l2[n],                          r_l2[n] = ||r * s||_2
For any tau <= max_n z[n] (e.g. tau = exact logit of a draft token), a row with
ub[n] = a[n] + ||h|| r_l2[n] (rounded up) < tau cannot be the argmax, so pruning is lossless,
ties included (every row attaining the max has ub >= max >= tau).

Rounding. Norms are exact rational sums of squares whose square root is rounded up with
math.nextafter and then checked exactly. The bound check is emulated bit-exactly in FP32 the way the
GPU runs it:  t = mul.rp.f32(r_l2, hnorm);  ub = fma.rp.f32(t, factor, approx);  ub = add.rp.f32(ub, margin)
and the row is pruned iff ub < tau (setp.lt.f32). Here approx is the exact prefix logit rounded up to
FP32; on the GPU, factor >= 1 and margin >= 0 must also cover FP32 accumulation error in approx and
hnorm. ptx_bound_constants() gives the outward-rounded FP32 hex constants.
"""

from __future__ import annotations

import math
import operator
import random
import struct
import sys
from fractions import Fraction

GROUP = 128
FLT_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]

# Prefix centers in q units (u - 128). All are exact in FP16 and FP32.
HI2_CENTERS_Q = tuple(h * 64 + 31.5 - 128.0 for h in range(4))  # (-96.5, -32.5, 31.5, 95.5)
HI4_CENTERS_Q = tuple(h * 16 + 7.5 - 128.0 for h in range(16))
HI3_CENTERS_Q = tuple(h * 32 + 15.5 - 128.0 for h in range(8))

# Integer coefficient tables: 2 * (center - 128) for prefix logits (denominator 2), u - 128 for exact.
_C_HI2 = tuple(128 * h - 193 for h in range(4))
_C_HI4 = tuple(32 * h - 241 for h in range(16))
_C_HI3 = tuple(64 * h - 225 for h in range(8))
_C_EXACT = tuple(u - 128 for u in range(256))
# (2 * residual)^2 as integers, indexed by u.
_SQ6 = tuple((2 * (u & 63) - 63) ** 2 for u in range(256))
_SQ4 = tuple((2 * (u & 15) - 15) ** 2 for u in range(256))
_SQ5 = tuple((2 * (u & 31) - 31) ** 2 for u in range(256))


# ----------------------------------------------------------------------------- FP32 / FP64 rounding


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f32_from_bits(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b))[0]


def _rn_f32(x: float) -> float:
    """Round to nearest even FP32, IEEE overflow to +-inf."""
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _next_up_f32(f: float) -> float:
    if math.isnan(f) or f == math.inf:
        return f
    if f == -math.inf:
        return -FLT_MAX
    if f == 0.0:
        return _f32_from_bits(1)
    b = _f32_bits(f)
    return _f32_from_bits(b + 1 if f > 0 else b - 1)


def outward_f32(x: float) -> float:
    """Smallest FP32 value >= x (round toward +inf), i.e. a sound FP32 upper bound for x."""
    x = float(x)
    if math.isnan(x):
        raise ValueError("outward_f32: NaN has no upper bound")
    if math.isinf(x):
        return x
    if x > FLT_MAX:
        return math.inf
    if x < -FLT_MAX:
        return -FLT_MAX
    f = struct.unpack("<f", struct.pack("<f", x))[0]
    if f < x:
        f = _next_up_f32(f)
    return f


def outward_f32_hex(x: float) -> str:
    """outward_f32(x) as a PTX FP32 hex literal, e.g. 1.0 -> '0f3F800000'."""
    return "0f%08X" % _f32_bits(outward_f32(x))


def _ceil_f64(v: Fraction) -> float:
    """Smallest FP64 value >= the exact rational v."""
    try:
        f = float(v)  # correctly rounded
    except OverflowError:
        return math.inf if v > 0 else -sys.float_info.max
    if Fraction(f) < v:
        f = math.nextafter(f, math.inf)
    return f


def _ceil_f32_exact(v: Fraction) -> float:
    """Smallest FP32 value >= the exact rational v (ceil_f32(ceil_f64(v)) == ceil_f32(v))."""
    return outward_f32(_ceil_f64(v))


def _sqrt_up(v: Fraction) -> float:
    """FP64 upper bound of sqrt(v): math.nextafter(sqrt, +inf), then checked exactly."""
    if v < 0:
        raise ValueError("sqrt of a negative value")
    if v == 0:
        return 0.0
    try:
        x = float(v)
    except OverflowError:
        return math.inf
    if x >= sys.float_info.min:
        r = math.nextafter(math.sqrt(x), math.inf)
        for _ in range(4):
            if math.isinf(r):
                return r
            fr = Fraction(r)
            if fr * fr >= v:
                return r
            r = math.nextafter(r, math.inf)
    # Subnormal range (or the loop did not settle): integer square root.
    n, d = v.numerator, v.denominator
    m = n * d  # sqrt(n / d) = sqrt(n * d) / d
    t = max(0, (140 - m.bit_length()) // 2 + 1)
    root = math.isqrt(m << (2 * t)) + 1  # > sqrt(m) * 2**t
    return math.nextafter(_ceil_f64(Fraction(root, d << t)), math.inf)


# ----------------------------------------------------------------------------- exact integer arithmetic


def _scaled_ints(xs, what: str) -> tuple[list[int], int]:
    """Exact: xs[i] == ints[i] / den, den a power of two."""
    ratios = []
    for x in xs:
        x = float(x)
        if not math.isfinite(x):
            raise ValueError(f"{what} must be finite, got {x!r}")
        ratios.append(x.as_integer_ratio())
    den = max((d for _, d in ratios), default=1)
    return [n * (den // d) for n, d in ratios], den


def _as_u8_row(u_row) -> list[int]:
    u = [operator.index(x) for x in u_row]
    if not u:
        raise ValueError("u_row is empty")
    lo, hi = min(u), max(u)
    if lo < 0 or hi > 255:
        raise ValueError(f"u values must be in [0, 255], got range [{lo}, {hi}]")
    return u


def _check_scales(scales_g128, k: int) -> list[float]:
    s = [float(x) for x in scales_g128]
    groups = -(-k // GROUP)
    if len(s) != groups:
        raise ValueError(f"expected {groups} scales for K={k} (one per {GROUP} columns), got {len(s)}")
    for x in s:
        if not math.isfinite(x):
            raise ValueError(f"scales must be finite, got {x!r}")
    return s


class _HVec:
    """h_row as exact integers per 128-group, plus an FP64 upper bound of ||h||_2."""

    __slots__ = ("k", "groups", "den", "norm_up")

    def __init__(self, h_row) -> None:
        ints, den = _scaled_ints(h_row, "h_row")
        if not ints:
            raise ValueError("h_row is empty")
        self.k = len(ints)
        self.groups = [ints[i : i + GROUP] for i in range(0, len(ints), GROUP)]
        self.den = den
        self.norm_up = _sqrt_up(Fraction(sum(i * i for i in ints), den * den))


def _dot_frac(hv: _HVec, coefs: list[int], s_scaled: tuple[list[int], int], coef_den: int) -> Fraction:
    """Exact sum_k h[k] * (coefs[k] / coef_den) * s[k // 128]."""
    s_ints, s_den = s_scaled
    num = 0
    for g, hg in enumerate(hv.groups):
        num += s_ints[g] * sum(map(operator.mul, hg, coefs[g * GROUP : (g + 1) * GROUP]))
    return Fraction(num, hv.den * s_den * coef_den)


def _res_norm_up(u: list[int], s: list[float], sq_table: tuple[int, ...]) -> float:
    """Upper bound of sqrt(sum_k (residual_k * s_g)^2), residual from the (2*r)^2 table."""
    s_ints, s_den = _scaled_ints(s, "scales")
    acc = 0
    for g, sg in enumerate(s_ints):
        acc += sg * sg * sum(map(sq_table.__getitem__, u[g * GROUP : (g + 1) * GROUP]))
    return _sqrt_up(Fraction(acc, 4 * s_den * s_den))


# ----------------------------------------------------------------------------- splits and exact dot


def split_w8_row_2_2_4(u_row, scales_g128) -> tuple[list[int], list[int], list[int], float, float]:
    """Lossless 2+2+4 split of one W8_G128 row.

    Returns (hi2, mid2, lo4, r_l2_6, r_l2_4) where
      r_l2_6 >= ||(u - (hi2*64 + 31.5)) * s||_2   (hi2 -> exact residual)
      r_l2_4 >= ||(lo4 - 7.5) * s||_2              (hi4 -> exact residual)
    are FP64 upper bounds (exact sum of squares, sqrt rounded up). Store outward_f32(r) on the GPU.
    """
    u = _as_u8_row(u_row)
    s = _check_scales(scales_g128, len(u))
    hi2 = [(x >> 6) & 3 for x in u]
    mid2 = [(x >> 4) & 3 for x in u]
    lo4 = [x & 15 for x in u]
    return hi2, mid2, lo4, _res_norm_up(u, s, _SQ6), _res_norm_up(u, s, _SQ4)


def split_w8_row_3_5(u_row, scales_g128) -> tuple[list[int], list[int], float]:
    """Lossless 3+5 split: (hi3 = u >> 5, lo5 = u & 31, r_l2_5 >= ||(lo5 - 15.5) * s||_2)."""
    u = _as_u8_row(u_row)
    s = _check_scales(scales_g128, len(u))
    return [x >> 5 for x in u], [x & 31 for x in u], _res_norm_up(u, s, _SQ5)


def exact_dot_w8_row(u_row, scales_g128, h_row) -> float:
    """Correctly rounded FP64 value of the exact sum_k h[k] * (u[k] - 128) * s[k // 128]."""
    u = _as_u8_row(u_row)
    s = _check_scales(scales_g128, len(u))
    hv = _HVec(h_row)
    if hv.k != len(u):
        raise ValueError(f"h_row has {hv.k} entries, u_row has {len(u)}")
    return float(_dot_frac(hv, [_C_EXACT[x] for x in u], _scaled_ints(s, "scales"), 1))


# ----------------------------------------------------------------------------- FP32 bound emulation


def _check_eps(eps_factor: float, eps_abs: float) -> None:
    if not (math.isfinite(eps_factor) and eps_factor >= 1.0):
        raise ValueError(f"eps_factor must be finite and >= 1.0 (a smaller factor breaks the bound), got {eps_factor!r}")
    if not (math.isfinite(eps_abs) and eps_abs >= 0.0):
        raise ValueError(f"eps_abs must be finite and >= 0.0, got {eps_abs!r}")


def _ub_f32(a: Fraction, r_l2: float, hn32: float, factor32: float, margin32: float) -> float:
    """Bit-exact emulation of approx = ceil_f32(a); t = mul.rp(r, hn); ub = fma.rp(t, f, approx); add.rp(ub, m)."""
    approx = _ceil_f32_exact(a)
    r32 = outward_f32(r_l2)
    if math.isinf(r32) or math.isinf(hn32) or math.isinf(approx):
        return math.inf
    t = outward_f32(r32 * hn32)  # FP32 * FP32 is exact in FP64
    if math.isinf(t):
        return math.inf
    ub = _ceil_f32_exact(Fraction(t) * Fraction(factor32) + Fraction(approx))
    if math.isinf(ub):
        return math.inf
    return _ceil_f32_exact(Fraction(ub) + Fraction(margin32))


def ptx_bound_constants(eps_factor: float = 1.002, eps_abs: float = 1e-4) -> dict:
    """Outward-rounded FP32 constants and the PTX prune check they plug into."""
    _check_eps(eps_factor, eps_abs)
    fh, mh = outward_f32_hex(eps_factor), outward_f32_hex(eps_abs)
    ptx = (
        "mul.rp.f32 %f_t, %f_rl2, %f_hnorm;\n"
        f"fma.rp.f32 %f_ub, %f_t, {fh}, %f_approx;\n"
        f"add.rp.f32 %f_ub, %f_ub, {mh};\n"
        "setp.lt.f32 %p_prune, %f_ub, %f_tau;"
    )
    return {
        "factor": outward_f32(eps_factor),
        "factor_hex": fh,
        "margin": outward_f32(eps_abs),
        "margin_hex": mh,
        "hi2_centers_q": list(HI2_CENTERS_Q),
        "hi2_centers_q_hex": [outward_f32_hex(c) for c in HI2_CENTERS_Q],
        "ptx": ptx,
    }


# ----------------------------------------------------------------------------- hierarchical argmax


def _hier_impl(rows_u, rows_s, hv, splits, s_scaled, seed_tok, eps_factor, eps_abs) -> dict:
    n_rows = len(rows_u)
    k = hv.k
    groups = -(-k // GROUP)
    hn64 = hv.norm_up
    hn32 = outward_f32(hn64)
    f32 = outward_f32(eps_factor)
    m32 = outward_f32(eps_abs)

    def exact_from_planes(n: int) -> Fraction:
        hi2, mid2, lo4 = splits[n][0], splits[n][1], splits[n][2]
        coefs = [((a << 6) | (b << 4) | c) - 128 for a, b, c in zip(hi2, mid2, lo4)]
        return _dot_frac(hv, coefs, s_scaled[n], 1)

    # Stage 1: hi2 plane for every row.
    a1 = [_dot_frac(hv, [_C_HI2[x] for x in splits[n][0]], s_scaled[n], 2) for n in range(n_rows)]
    if seed_tok is None:
        seed_used = max(range(n_rows), key=lambda n: (a1[n], -n))
    else:
        seed_used = operator.index(seed_tok)
        if not 0 <= seed_used < n_rows:
            raise ValueError(f"seed_tok {seed_used} outside [0, {n_rows})")
    tau = exact_from_planes(seed_used)
    tau32 = _rn_f32(float(tau))  # sound: ub (FP32) >= z >= tau implies ub >= RN(tau)

    surv1 = [n for n in range(n_rows) if not (_ub_f32(a1[n], splits[n][3], hn32, f32, m32) < tau32)]

    # Stage 2: mid2 plane for stage-1 survivors (hi4 = hi2 << 2 | mid2).
    surv2 = []
    for n in surv1:
        hi2, mid2 = splits[n][0], splits[n][1]
        a2 = _dot_frac(hv, [_C_HI4[(a << 2) | b] for a, b in zip(hi2, mid2)], s_scaled[n], 2)
        if not (_ub_f32(a2, splits[n][4], hn32, f32, m32) < tau32):
            surv2.append(n)

    # Stage 3: lo4 plane for stage-2 survivors, exact logits, ties -> smallest index.
    best_n, best_z = -1, None
    for n in surv2:
        z = tau if n == seed_used else exact_from_planes(n)
        if best_z is None or z > best_z:
            best_n, best_z = n, z

    plane2 = (k + 3) // 4
    plane4 = (k + 1) // 2
    sbytes = 2 * groups  # BF16 scales, re-read at every stage (conservative)
    bytes_read = (
        n_rows * (plane2 + sbytes + 4)  # hi2 + scales + r_l2_6
        + len(surv1) * (plane2 + sbytes + 4)  # mid2 + scales + r_l2_4
        + len(surv2) * (plane4 + sbytes)  # lo4 + scales
        + (2 * plane2 + plane4 + sbytes)  # full seed row for tau
    )
    bytes_dense = n_rows * (k + sbytes)
    return {
        "argmax": best_n,
        "score": float(best_z),
        "surv_stage1": len(surv1),
        "surv_stage2": len(surv2),
        "stage2_ids": surv2,
        "bytes_read_equiv": bytes_read,
        "bytes_dense_w8": bytes_dense,
        "bytes_ratio": bytes_read / bytes_dense,
        "tau": float(tau),
        "seed_tok": seed_used,
        "seeded": seed_tok is not None,
        "hnorm": hn64,
        "n_rows": n_rows,
        "k": k,
        "eps_factor": eps_factor,
        "eps_abs": eps_abs,
    }


def hier_argmax_2_2_4(
    rows_u,
    rows_s,
    h_row,
    *,
    seed_tok: int | None = None,
    eps_factor: float = 1.002,
    eps_abs: float = 1e-4,
) -> dict:
    """Simulate draft-seeded hierarchical exact argmax over rows of a W8_G128 head.

    tau = exact logit of seed_tok (or, unseeded, of the row with the best hi2 prefix logit).
    Stage 1 prunes every row on hi2, stage 2 refines survivors with mid2 (hi4), stage 3 computes
    exact logits with lo4. The result equals the exact argmax (ties -> smallest index).
    bytes_read_equiv counts plane bytes, BF16 scales per stage, FP32 norms and the seed row.
    """
    _check_eps(eps_factor, eps_abs)
    if len(rows_u) == 0 or len(rows_u) != len(rows_s):
        raise ValueError(f"need >= 1 row and one scale list per row, got {len(rows_u)} rows, {len(rows_s)} scale lists")
    hv = _HVec(h_row)
    splits, s_scaled = [], []
    for n, (u, s) in enumerate(zip(rows_u, rows_s)):
        sp = split_w8_row_2_2_4(u, s)
        if len(sp[0]) != hv.k:
            raise ValueError(f"row {n} has {len(sp[0])} columns, h_row has {hv.k}")
        splits.append(sp)
        s_scaled.append(_scaled_ints(s, "scales"))
    return _hier_impl(rows_u, rows_s, hv, splits, s_scaled, seed_tok, eps_factor, eps_abs)


# ----------------------------------------------------------------------------- draft vocab shortlist


def build_vocab_shortlist(
    scores_or_freqs,
    k: int = 49152,
    *,
    force_include: list[int] | None = None,
    align: int = 32,
) -> list[int]:
    """Top token IDs for a draft-only LM-head shortlist.

    Size = max(k, len(force_include)) rounded up to a multiple of align, capped at the vocab size.
    Every forced ID (EOS, specials) is kept. Output is sorted by descending score, ties by smaller ID;
    NaN scores rank last.
    """
    vocab = len(scores_or_freqs)
    if vocab == 0:
        raise ValueError("scores_or_freqs is empty")
    k = operator.index(k)
    align = operator.index(align)
    if k < 1 or align < 1:
        raise ValueError(f"k and align must be >= 1, got k={k}, align={align}")
    forced: list[int] = []
    seen: set[int] = set()
    for t in force_include or ():
        t = operator.index(t)
        if not 0 <= t < vocab:
            raise ValueError(f"force_include id {t} outside [0, {vocab})")
        if t not in seen:
            seen.add(t)
            forced.append(t)
    target = min(-(-max(k, len(forced)) // align) * align, vocab)

    keys = []
    for i, x in enumerate(scores_or_freqs):
        x = float(x)
        keys.append((math.inf if math.isnan(x) else -x, i))
    chosen = set(forced)
    need = target - len(chosen)
    if need > 0:
        for i in sorted(range(vocab), key=keys.__getitem__):
            if i not in chosen:
                chosen.add(i)
                need -= 1
                if need == 0:
                    break
    return sorted(chosen, key=keys.__getitem__)


# ----------------------------------------------------------------------------- self-check


def _rn_bf16(x: float) -> float:
    b = _f32_bits(_rn_f32(x))
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return _f32_from_bits(b)


def _exhaustive_u_failures() -> list[str]:
    fails: list[str] = []
    for c in HI2_CENTERS_Q + HI4_CENTERS_Q + HI3_CENTERS_Q:
        if struct.unpack("<e", struct.pack("<e", c))[0] != c or _rn_f32(c) != c:
            fails.append(f"center {c} not exact in FP16/FP32")
    for u in range(256):
        hi2, mid2, lo4 = (u >> 6) & 3, (u >> 4) & 3, u & 15
        hi4, hi3, lo5 = (hi2 << 2) | mid2, u >> 5, u & 31
        q = u - 128
        r6 = u - (hi2 * 64 + 31.5)
        ok = (
            (hi2 << 6) + (mid2 << 4) + lo4 == u
            and hi4 == u >> 4
            and (hi4 << 4) | lo4 == u
            and (hi3 << 5) + lo5 == u
            and -31.5 <= r6 <= 31.5
            and abs(lo4 - 7.5) <= 7.5
            and abs(lo5 - 15.5) <= 15.5
            and r6 == 16 * (mid2 - 1.5) + (lo4 - 7.5)
            and q == HI2_CENTERS_Q[hi2] + r6
            and q == HI4_CENTERS_Q[hi4] + (lo4 - 7.5)
            and q == HI3_CENTERS_Q[hi3] + (lo5 - 15.5)
            and _SQ6[u] == (2 * r6) ** 2
            and _SQ4[u] == (2 * lo4 - 15) ** 2
            and _SQ5[u] == (2 * lo5 - 31) ** 2
            and 2 * HI2_CENTERS_Q[hi2] == _C_HI2[hi2]
            and 2 * HI4_CENTERS_Q[hi4] == _C_HI4[hi4]
            and 2 * HI3_CENTERS_Q[hi3] == _C_HI3[hi3]
        )
        if not ok:
            fails.append(f"u={u}: plane/center identity failed")
            continue
        p = split_w8_row_2_2_4([u], [1.0])
        p35 = split_w8_row_3_5([u], [1.0])
        if p[:3] != ([hi2], [mid2], [lo4]) or p[3] < abs(r6) or p[4] < abs(lo4 - 7.5):
            fails.append(f"u={u}: split_w8_row_2_2_4 mismatch")
        if p35[:2] != ([hi3], [lo5]) or p35[2] < abs(lo5 - 15.5):
            fails.append(f"u={u}: split_w8_row_3_5 mismatch")
        # One element: Cauchy-Schwarz holds with equality, so this probes the rounding directly.
        for s in (1.0, 2.0**-7, 0.0123):
            s_sc = _scaled_ints([s], "s")
            sp = split_w8_row_2_2_4([u], [s])
            sp35 = split_w8_row_3_5([u], [s])
            for h in (1.0, -1.0, 0.3, -7.25e-3):
                hv = _HVec([h])
                hn32 = outward_f32(hv.norm_up)
                z = _dot_frac(hv, [q], s_sc, 1)
                for coefs, r in (([_C_HI2[hi2]], sp[3]), ([_C_HI4[hi4]], sp[4]), ([_C_HI3[hi3]], sp35[2])):
                    ub = _ub_f32(_dot_frac(hv, coefs, s_sc, 2), r, hn32, 1.0, 0.0)
                    if not ub >= z:
                        fails.append(f"u={u} s={s} h={h}: ub {ub!r} < z {float(z)!r}")
    return fails


def verify_lm_head_hier_theorem(*, trials: int = 500, seed: int = 20261217) -> dict:
    """Exhaustive u in 0..255 identities + randomized exact-argmax equivalence (synthetic heads).

    Each trial checks, for every row, ub >= exact logit for the hi2, hi4 and hi3 bounds with no slack
    (factor 1, margin 0), and that hier_argmax_2_2_4 returns exactly the brute-force argmax and score.
    Trials cycle seed modes (unseeded, perfect draft, random draft, worst draft) and include u=1/u=255
    boundary rows, exact ties, near-duplicate rivals, all-zero h, BF16/FP32/FP64 inputs, mixed-sign scales.
    Survival and byte stats are from synthetic data, not a real model.
    """
    rng = random.Random(seed)
    failures = _exhaustive_u_failures()
    stats = {
        "seeded_trials": 0,
        "unseeded_trials": 0,
        "tie_trials": 0,
        "boundary_trials": 0,
        "trials_with_u1_and_u255": 0,
        "near_rival_trials": 0,
        "zero_h_trials": 0,
        "mixed_sign_scale_trials": 0,
        "tight_eps_trials": 0,
    }
    viol = {"hi2": 0, "hi4": 0, "hi3": 0}
    bound_checks = 0
    argmax_mismatch = score_mismatch = seed_pruned = 0
    surv1_frac = surv2_frac = bytes_ratio = 0.0
    default_runs = 0

    for t in range(trials):
        n_rows = rng.randint(4, 20)
        k = rng.choice((128, 256))
        groups = k // GROUP
        if t % 50 == 7:
            h = [0.0] * k
            stats["zero_h_trials"] += 1
        else:
            h = [rng.gauss(0.0, 1.0) for _ in range(k)]
            if t % 3 == 0:
                h = [_rn_f32(x) for x in h]
            elif t % 3 == 1:
                h = [_rn_bf16(x) for x in h]
        mixed = t % 7 == 3
        stats["mixed_sign_scale_trials"] += mixed

        def make_scales() -> list[float]:
            s = [_rn_bf16(abs(rng.gauss(0.0, 0.01)) + 1e-4) for _ in range(groups)]
            return [x if not mixed or rng.random() < 0.5 else -x for x in s]

        sigma = rng.choice((6.0, 25.0, 60.0, 200.0))
        rows_u = [[min(255, max(1, round(128 + rng.gauss(0.0, sigma)))) for _ in range(k)] for _ in range(n_rows)]
        rows_s = [make_scales() for _ in range(n_rows)]
        if rng.random() < 0.7:  # planted winner aligned with h
            j = rng.randrange(n_rows)
            amp = rng.randint(20, 110)
            rows_u[j] = [
                min(255, max(1, 128 + (amp if h[c] * rows_s[j][c // GROUP] >= 0 else -amp) + rng.randint(-8, 8)))
                for c in range(k)
            ]
            if t % 3 == 2:  # near-duplicate rivals: +-1 edits of the winner
                stats["near_rival_trials"] += 1
                for _ in range(rng.randint(1, 3)):
                    row = list(rows_u[j])
                    for c in rng.sample(range(k), 3):
                        row[c] = min(255, max(1, row[c] + rng.choice((-1, 1))))
                    rows_u.append(row)
                    rows_s.append(list(rows_s[j]))
        if t % 5 == 0:
            stats["boundary_trials"] += 1
            s0 = make_scales()
            for row in (
                [255] * k,
                [1] * k,
                [255 if h[c] * s0[c // GROUP] >= 0 else 1 for c in range(k)],
            ):
                pos = rng.randrange(len(rows_u) + 1)
                rows_u.insert(pos, row)
                rows_s.insert(pos, list(s0))

        hv = _HVec(h)
        s_scaled = [_scaled_ints(s, "scales") for s in rows_s]
        z = [_dot_frac(hv, [_C_EXACT[x] for x in u], ss, 1) for u, ss in zip(rows_u, s_scaled)]
        if t % 6 == 1:  # exact ties: copies of the winner before and after it
            stats["tie_trials"] += 1
            j = max(range(len(z)), key=lambda n: (z[n], -n))
            row_u, row_s, z_j, ss_j = rows_u[j], rows_s[j], z[j], s_scaled[j]
            for pos in (0, len(rows_u) + 1):  # index 0, then append after the shift
                rows_u.insert(pos, list(row_u))
                rows_s.insert(pos, list(row_s))
                z.insert(pos, z_j)
                s_scaled.insert(pos, ss_j)
        n_all = len(rows_u)
        flat = [x for row in rows_u for x in row]
        stats["trials_with_u1_and_u255"] += (1 in flat) and (255 in flat)
        ref = max(range(n_all), key=lambda n: (z[n], -n))

        splits = [split_w8_row_2_2_4(u, s) for u, s in zip(rows_u, rows_s)]
        hn32 = outward_f32(hv.norm_up)
        for n in range(n_all):
            hi2, mid2, _, r6, r4 = splits[n]
            hi3, _, r5 = split_w8_row_3_5(rows_u[n], rows_s[n])
            a1 = _dot_frac(hv, [_C_HI2[x] for x in hi2], s_scaled[n], 2)
            a2 = _dot_frac(hv, [_C_HI4[(a << 2) | b] for a, b in zip(hi2, mid2)], s_scaled[n], 2)
            a3 = _dot_frac(hv, [_C_HI3[x] for x in hi3], s_scaled[n], 2)
            for name, a, r in (("hi2", a1, r6), ("hi4", a2, r4), ("hi3", a3, r5)):
                bound_checks += 1
                if not _ub_f32(a, r, hn32, 1.0, 0.0) >= z[n]:
                    viol[name] += 1
                    failures.append(f"trial {t} row {n}: {name} bound below exact logit")

        mode = t % 4
        seed_tok = None if mode == 0 else ref if mode == 1 else rng.randrange(n_all) if mode == 2 else min(
            range(n_all), key=lambda n: (z[n], n)
        )
        stats["unseeded_trials" if seed_tok is None else "seeded_trials"] += 1
        configs = [(1.002, 1e-4)]
        if t % 2 == 0:
            configs.append((1.0, 0.0))
            stats["tight_eps_trials"] += 1
        for eps_factor, eps_abs in configs:
            res = _hier_impl(rows_u, rows_s, hv, splits, s_scaled, seed_tok, eps_factor, eps_abs)
            if res["argmax"] != ref:
                argmax_mismatch += 1
                failures.append(f"trial {t} eps=({eps_factor},{eps_abs}): argmax {res['argmax']} != ref {ref}")
            if res["score"] != float(z[ref]):
                score_mismatch += 1
                failures.append(f"trial {t}: score {res['score']!r} != ref {float(z[ref])!r}")
            if res["seed_tok"] not in res["stage2_ids"]:
                seed_pruned += 1
                failures.append(f"trial {t}: seed row {res['seed_tok']} was pruned")
            if (eps_factor, eps_abs) == (1.002, 1e-4):
                default_runs += 1
                surv1_frac += res["surv_stage1"] / n_all
                surv2_frac += res["surv_stage2"] / n_all
                bytes_ratio += res["bytes_ratio"]

    ok = (
        not failures
        and argmax_mismatch == 0
        and score_mismatch == 0
        and seed_pruned == 0
        and not any(viol.values())
        and stats["trials_with_u1_and_u255"] > 0
        and stats["tie_trials"] > 0
    )
    runs = max(default_runs, 1)
    return {
        "ok": ok,
        "exhaustive_u_values": 256,
        "trials": trials,
        **stats,
        "bound_checks": bound_checks,
        "bound_violations": viol,
        "argmax_mismatches": argmax_mismatch,
        "score_mismatches": score_mismatch,
        "seed_pruned": seed_pruned,
        "mean_surv_stage1_frac": surv1_frac / runs,
        "mean_surv_stage2_frac": surv2_frac / runs,
        "mean_bytes_ratio_vs_w8": bytes_ratio / runs,
        "stats_note": "survival and byte ratios are from small synthetic heads, not a real model",
        "ptx": ptx_bound_constants(),
        "failures": failures[:20],
    }
