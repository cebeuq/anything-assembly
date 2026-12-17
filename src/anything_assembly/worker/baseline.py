"""Fair A/B timing for the aasm referee.

Two implementations are compared by running them alternately (A B A B, or A B B A
to cancel linear drift) so thermal and clock changes hit both equally. The speedup
is reported as a paired median with a bootstrap 95% confidence interval; a
challenger is promoted only when the *lower bound* clears the threshold.

Both sides must be timed at the same boundary: inputs already on the GPU, outputs
left on the GPU, the same buffers and dtypes, synchronisation inside the timed
region. ``same_io_boundary`` checks the contract side of that; the optional PyTorch
baseline follows the same rule.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any, Callable, Sequence

if __package__:
    from . import physics
else:
    import physics  # type: ignore[no-redef]

PROMOTE_THRESHOLD = 1.02
PATTERNS: tuple[str, ...] = ("ABAB", "ABBA")


def interleave_order(rounds: int, pattern: str = "ABAB") -> list[str]:
    """Run order with ``rounds`` samples of each side, e.g. ``A B A B`` for 2 rounds."""
    if pattern not in PATTERNS:
        raise ValueError(f"pattern must be one of {PATTERNS}")
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    if pattern == "ABAB":
        return ["A", "B"] * rounds
    order: list[str] = []
    for i in range(rounds):  # A B B A A B ...: each pair runs back to back, order alternates
        order.extend(("A", "B") if i % 2 == 0 else ("B", "A"))
    return order


def run_interleaved(
    run_a: Callable[[], float],
    run_b: Callable[[], float],
    rounds: int,
    pattern: str = "ABAB",
) -> dict[str, Any]:
    """Call the two timing functions alternately; each returns one sample in ms."""
    order = interleave_order(rounds, pattern)
    a_ms: list[float] = []
    b_ms: list[float] = []
    for side in order:
        (a_ms if side == "A" else b_ms).append(float(run_a() if side == "A" else run_b()))
    return {"order": "".join(order), "a_ms": a_ms, "b_ms": b_ms}


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] = statistics.median,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0x5EED,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of ``stat`` over ``values``."""
    if not values:
        raise ValueError("bootstrap_ci needs at least one value")
    rng = random.Random(seed)
    n = len(values)
    boots = sorted(stat(rng.choices(values, k=n)) for _ in range(n_boot))
    tail = (1.0 - confidence) / 2.0
    lo = boots[min(n_boot - 1, max(0, int(tail * n_boot)))]
    hi = boots[min(n_boot - 1, max(0, int((1.0 - tail) * n_boot) - 1))]
    return lo, hi


def summarize(samples_ms: Sequence[float]) -> dict[str, Any]:
    ordered = sorted(samples_ms)
    n = len(ordered)
    return {
        "n": n,
        "median_ms": statistics.median(ordered),
        "min_ms": ordered[0],
        "p90_ms": ordered[min(n - 1, int(0.9 * n))],
        "max_ms": ordered[-1],
    }


def paired_speedup(
    a_ms: Sequence[float],
    b_ms: Sequence[float],
    *,
    threshold: float = PROMOTE_THRESHOLD,
    n_boot: int = 2000,
    seed: int = 0x5EED,
) -> dict[str, Any]:
    """Speedup of B over A from paired samples (``a_ms[i]`` and ``b_ms[i]`` ran back to back).

    ``speedup_lower_bound`` is the lower end of the bootstrap 95% interval of the
    median paired ratio ``a / b``. ``promoted`` is true only when it exceeds
    ``threshold``.
    """
    if len(a_ms) != len(b_ms) or not a_ms:
        raise ValueError("paired_speedup needs two non-empty sample lists of equal length")
    if any(v <= 0 for v in a_ms) or any(v <= 0 for v in b_ms):
        raise ValueError("timing samples must be positive")
    ratios = [a / b for a, b in zip(a_ms, b_ms)]
    lo, hi = bootstrap_ci(ratios, n_boot=n_boot, seed=seed)
    return {
        "n_pairs": len(ratios),
        "baseline_median_ms": statistics.median(a_ms),
        "challenger_median_ms": statistics.median(b_ms),
        "median_speedup": statistics.median(ratios),
        "ci95_low": lo,
        "ci95_high": hi,
        "speedup_lower_bound": lo,
        "threshold": threshold,
        "promoted": lo > threshold,
    }


def settled(hot: dict[str, Any]) -> bool:
    """Was the card in a steady state: end of soak within 3% of the window, window halves within 2%?"""
    first, second = hot["half_median_ms"]
    return abs(hot["soak_tail_ms"] / hot["median_ms"] - 1) <= 0.03 and abs(first / second - 1) <= 0.02


def same_conditions(a_starts: Sequence[dict[str, Any]], b_starts: Sequence[dict[str, Any]],
                    required_w: float | None = None, max_delta_c: float = 3.0) -> dict[str, Any]:
    """Did A and B start their blocks equally warm and under one unchanged power limit?

    Each item is a telemetry snapshot. An unreadable temperature or limit counts as "no".
    """
    temps = [[s.get("temp_c") for s in side] for side in (a_starts, b_starts)]
    limits = [s.get("enforced_power_limit_w") for s in (*a_starts, *b_starts)]
    out: dict[str, Any] = {"ok": False, "reason": None, "start_temp_delta_c": None, "enforced_w": None}
    if (not all(temps) or any(type(t) not in (int, float) or not math.isfinite(t) for side in temps for t in side)
            or any(physics.check_power_limit(s, None) for s in (*a_starts, *b_starts))):
        return {**out, "reason": "telemetry_unreadable"}
    out.update(start_temp_delta_c=round(abs(statistics.median(temps[0]) - statistics.median(temps[1])), 2),
               enforced_w=[min(limits), max(limits)])
    if (max(limits) - min(limits) > physics.POWER_TOLERANCE_W
            or any(physics.check_power_limit(s, required_w) for s in (*a_starts, *b_starts))):
        return {**out, "reason": "power_limit_changed"}
    if out["start_temp_delta_c"] > max_delta_c:
        return {**out, "reason": "unequal_start_temperature"}
    return {**out, "ok": True}


def same_io_boundary(contract_a: dict[str, Any], contract_b: dict[str, Any]) -> dict[str, Any]:
    """Check two ``aasm-contract/1`` objects describe the same buffers.

    A/B timings are only comparable when both sides read and write the same named
    buffers with the same role, dtype, shape and step axis.
    """
    buf_a, buf_b = contract_a.get("buffers", {}), contract_b.get("buffers", {})
    diffs: list[str] = []
    for name in sorted(set(buf_a) | set(buf_b)):
        if name not in buf_a or name not in buf_b:
            diffs.append(f"{name}: present on one side only")
            continue
        for key in ("role", "dtype", "shape", "axis"):
            if buf_a[name].get(key) != buf_b[name].get(key):
                diffs.append(f"{name}.{key}: {buf_a[name].get(key)!r} != {buf_b[name].get(key)!r}")
    if contract_a.get("steps") != contract_b.get("steps"):
        diffs.append(f"steps: {contract_a.get('steps')!r} != {contract_b.get('steps')!r}")
    return {"ok": not diffs, "differences": diffs}


def interleaved_ab(
    run_a: Callable[[], float],
    run_b: Callable[[], float],
    *,
    rounds: int = 7,
    pattern: str = "ABAB",
    threshold: float = PROMOTE_THRESHOLD,
) -> dict[str, Any]:
    """Interleave two timing functions and report the paired speedup of B over A."""
    runs = run_interleaved(run_a, run_b, rounds, pattern)
    report = paired_speedup(runs["a_ms"], runs["b_ms"], threshold=threshold)
    report.update(order=runs["order"], a_ms=runs["a_ms"], b_ms=runs["b_ms"])
    return report


# ---- optional PyTorch baseline -----------------------------------------------------------


def torch_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return False
    return bool(torch.cuda.is_available())


_TORCH_DTYPES = {
    "f16": "float16", "bf16": "bfloat16", "f32": "float32", "f64": "float64", "u8": "uint8", "i8": "int8",
    "i16": "int16", "i32": "int32", "i64": "int64", "bool": "bool",
}


def torch_reference(family: str) -> Callable[..., Any] | None:
    """The straightforward PyTorch implementation of a built-in contract, or None.

    Each takes the contract's input tensors by buffer name and returns the output
    tensor, in the contract's own dtype and shape.
    """
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    def vec_add(a: Any, b: Any, **_: Any) -> Any:
        return a + b

    def silu_mul(gate: Any, up: Any, **_: Any) -> Any:
        return F.silu(gate) * up

    def rmsnorm(x: Any, res: Any, w: Any, **_: Any) -> Any:
        s = x + res
        return s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6) * w

    def gemm(a: Any, b: Any, **_: Any) -> Any:
        return (a @ b).float()

    def adaln(x: Any, scale: Any, shift: Any, **_: Any) -> Any:
        normed = F.layer_norm(x, (x.shape[-1],), None, None, 1e-6)
        return normed * (1 + scale[:, None, :]) + shift[:, None, :]

    def gn_silu(x: Any, w: Any, b: Any, groups: int = 32, **_: Any) -> Any:
        return F.silu(F.group_norm(x, groups, w, b, 1e-6))

    table: dict[str, Callable[..., Any]] = {
        "vec_add_f32": vec_add, "fused_silu_mul_f32": silu_mul, "rmsnorm_f32": rmsnorm, "gemm_f16_f32": gemm,
        "dit_adaln_f16": adaln, "dit_adaln_f32": adaln, "vae_groupnorm_silu_f16": gn_silu,
        "vae_groupnorm_silu_f32": gn_silu,
    }
    return table.get(family)


def torch_timer(
    family: str,
    fixtures: dict[str, Any],
    params: dict[str, int],
    device: int,
    trials: int = 10,
    warmup: int = 3,
) -> Callable[[], float]:
    """Build a timing function for the PyTorch baseline of a built-in contract.

    ``fixtures`` maps buffer name to an object with ``dtype``, ``shape`` and
    ``tobytes()`` (the referee's own fixtures), so PyTorch sees exactly the bytes
    the candidate sees. Tensors are moved to the GPU before timing and the output
    stays there; each sample is the median of ``trials`` synchronised calls.
    """
    import torch  # type: ignore[import-not-found]

    fn = torch_reference(family)
    if fn is None:
        raise ValueError(f"no PyTorch baseline for contract '{family}'")
    dev = torch.device(f"cuda:{device}")
    tensors = {}
    for name, arr in fixtures.items():
        dtype = getattr(torch, _TORCH_DTYPES[arr.dtype])
        tensors[name] = torch.frombuffer(bytearray(arr.tobytes()), dtype=dtype).reshape(tuple(arr.shape)).to(dev)
    kwargs = {"groups": params["groups"]} if "groups" in params else {}

    def sample() -> float:
        times = []
        with torch.inference_mode():
            for i in range(warmup + trials):
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                fn(**tensors, **kwargs)
                torch.cuda.synchronize(dev)
                if i >= warmup:
                    times.append((time.perf_counter() - t0) * 1e3)
        return statistics.median(times)

    return sample
