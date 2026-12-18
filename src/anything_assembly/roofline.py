"""Per-op DRAM / compute / launch roofline for one decode step (stdlib only).

For each op (bytes in B, flops in FLOP, peaks in decimal GB/s and TFLOP/s):
  dram_bytes       = weight_bytes + state_bytes + act_bytes
  dram_floor_ms    = dram_bytes / (dram_bw_gb_s * 1e6)
  compute_floor_ms = flops / (peak_tflops[precision] * 1e9)     (0 when that peak is not given)
  launch_floor_ms  = launches * launch_overhead_us / 1000
  floor_ms         = max of the three; bottleneck = which one (ties: dram, compute, launch)
  gap_ms           = measured_ms - floor_ms        (negative => inputs are inconsistent; see warnings)
  dram_sol_pct     = 100 * dram_floor_ms / measured_ms
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping

_OP_KEYS = frozenset(
    {"name", "measured_ms", "launches", "weight_bytes", "state_bytes", "act_bytes", "flops", "precision"}
)
_BOTTLENECKS = ("dram", "compute", "launch")


def _nonneg(name: str, key: str, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"op {name!r}: {key} must be a number, got {v!r}")
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"op {name!r}: {key} must be finite and >= 0, got {v!r}")
    return v


def _peak(key: str, v: float | None) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"{key} must be a finite number > 0 or None, got {v!r}")
    return float(v)


def analyze_step_roofline(
    ops: list[dict],
    *,
    dram_bw_gb_s: float,
    tensor_tf_f32: float | None = None,
    tensor_tf_f16: float | None = None,
    launch_overhead_us: float = 0.65,
) -> dict:
    """Roofline every op of one step and rank ops by recoverable time (gap_ms)."""
    bw = _peak("dram_bw_gb_s", dram_bw_gb_s)
    if bw is None:
        raise ValueError("dram_bw_gb_s is required")
    peaks = {"f32": _peak("tensor_tf_f32", tensor_tf_f32), "f16": _peak("tensor_tf_f16", tensor_tf_f16)}
    if isinstance(launch_overhead_us, bool) or not math.isfinite(launch_overhead_us) or launch_overhead_us < 0:
        raise ValueError(f"launch_overhead_us must be finite and >= 0, got {launch_overhead_us!r}")

    rows: list[dict] = []
    warnings: list[str] = []
    for i, op in enumerate(ops):
        if not isinstance(op, Mapping):
            raise TypeError(f"op {i} must be a dict, got {type(op).__name__}")
        unknown = sorted(set(op) - _OP_KEYS)
        if unknown:
            raise ValueError(f"op {i}: unknown keys {unknown}; allowed: {sorted(_OP_KEYS)}")
        if "name" not in op or "measured_ms" not in op:
            raise ValueError(f"op {i}: 'name' and 'measured_ms' are required")
        name = op["name"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"op {i}: name must be a non-empty string, got {name!r}")
        measured = float(_nonneg(name, "measured_ms", op["measured_ms"]))
        launches = op.get("launches", 1)
        if isinstance(launches, bool):
            raise ValueError(f"op {name!r}: launches must be an int, got {launches!r}")
        try:
            launches = operator.index(launches)
        except TypeError:
            raise ValueError(f"op {name!r}: launches must be an int, got {launches!r}") from None
        _nonneg(name, "launches", launches)
        wb = _nonneg(name, "weight_bytes", op.get("weight_bytes", 0))
        sb = _nonneg(name, "state_bytes", op.get("state_bytes", 0))
        ab = _nonneg(name, "act_bytes", op.get("act_bytes", 0))
        flops = _nonneg(name, "flops", op.get("flops", 0))
        precision = op.get("precision", "f32")
        if precision not in peaks:
            raise ValueError(f"op {name!r}: precision must be 'f32' or 'f16', got {precision!r}")

        dram_bytes = wb + sb + ab
        dram_floor = dram_bytes / (bw * 1e6)
        peak = peaks[precision]
        if flops and peak is None:
            compute_floor = 0.0
            warnings.append(f"{name}: no {precision} tensor peak given; compute floor taken as 0")
        else:
            compute_floor = flops / (peak * 1e9) if flops else 0.0
        launch_floor = launches * launch_overhead_us / 1000.0
        floors = {"dram": dram_floor, "compute": compute_floor, "launch": launch_floor}
        bottleneck = max(_BOTTLENECKS, key=floors.__getitem__)  # first max wins ties
        floor = floors[bottleneck]
        gap = measured - floor
        if gap < 0:
            warnings.append(
                f"{name}: measured {measured:.6g} ms is below its {bottleneck} floor {floor:.6g} ms (check bytes/peaks)"
            )
        rows.append(
            {
                "index": i,
                "name": name,
                "measured_ms": measured,
                "launches": launches,
                "precision": precision,
                "weight_bytes": wb,
                "state_bytes": sb,
                "act_bytes": ab,
                "dram_bytes": dram_bytes,
                "flops": flops,
                "dram_floor_ms": dram_floor,
                "compute_floor_ms": compute_floor,
                "launch_floor_ms": launch_floor,
                "floor_ms": floor,
                "gap_ms": gap,
                "bottleneck": bottleneck,
                "dram_sol_pct": 100.0 * dram_floor / measured if measured > 0 else None,
                "achieved_gb_s": dram_bytes / (measured * 1e6) if measured > 0 else None,
                "achieved_tflops": flops / (measured * 1e9) if measured > 0 else None,
            }
        )

    total_measured = sum(r["measured_ms"] for r in rows)
    total_dram_floor = sum(r["dram_floor_ms"] for r in rows)
    total_floor = sum(r["floor_ms"] for r in rows)
    ranked = sorted(rows, key=lambda r: (-r["gap_ms"], r["index"]))
    by_bottleneck = {b: sum(r["measured_ms"] for r in rows if r["bottleneck"] == b) for b in _BOTTLENECKS}
    return {
        "params": {
            "dram_bw_gb_s": bw,
            "tensor_tf_f32": peaks["f32"],
            "tensor_tf_f16": peaks["f16"],
            "launch_overhead_us": float(launch_overhead_us),
        },
        "ops": rows,
        "total_measured_ms": total_measured,
        "total_dram_bytes": sum(r["dram_bytes"] for r in rows),
        "total_dram_floor_ms": total_dram_floor,
        "total_compute_floor_ms": sum(r["compute_floor_ms"] for r in rows),
        "total_launches": sum(r["launches"] for r in rows),
        "total_launch_floor_ms": sum(r["launch_floor_ms"] for r in rows),
        "total_floor_ms": total_floor,
        "total_gap_ms": total_measured - total_floor,
        "overall_dram_sol_pct": 100.0 * total_dram_floor / total_measured if total_measured > 0 else None,
        "speedup_bound": total_measured / total_floor if total_floor > 0 else None,
        "measured_ms_by_bottleneck": by_bottleneck,
        "ranked_by_gap": [
            {
                "index": r["index"],
                "name": r["name"],
                "gap_ms": r["gap_ms"],
                "gap_pct_of_step": 100.0 * r["gap_ms"] / total_measured if total_measured > 0 else None,
            }
            for r in ranked
        ],
        "warnings": warnings,
    }


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:.1f}"


def format_roofline_table(report: dict, *, top_k: int | None = None) -> str:
    """Plain-text table, ops ranked by gap_ms (largest first); top_k limits the rows."""
    if top_k is not None:
        top_k = operator.index(top_k)
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k}")
    ops = report["ops"]
    order = [entry["index"] for entry in report["ranked_by_gap"]]
    by_index = {r["index"]: r for r in ops}
    shown = order if top_k is None else order[:top_k]
    lines = [
        f"{'rank':>4}  {'op':<28} {'meas_ms':>9} {'floor_ms':>9} {'gap_ms':>9} {'bound':<7} "
        f"{'DRAM_MB':>9} {'SOL%':>6} {'launch':>6}"
    ]
    for rank, idx in enumerate(shown, start=1):
        r = by_index[idx]
        name = r["name"] if len(r["name"]) <= 28 else r["name"][:27] + "~"
        lines.append(
            f"{rank:>4}  {name:<28} {r['measured_ms']:>9.4f} {r['floor_ms']:>9.4f} {r['gap_ms']:>9.4f} "
            f"{r['bottleneck']:<7} {r['dram_bytes'] / 1e6:>9.2f} {_pct(r['dram_sol_pct']):>6} {r['launches']:>6}"
        )
    hidden = order[len(shown) :]
    if hidden:
        hidden_gap = sum(by_index[i]["gap_ms"] for i in hidden)
        lines.append(f"      ... {len(hidden)} more ops, {hidden_gap:.4f} ms gap")
    lines.append(
        f"TOTAL {len(ops)} ops: measured {report['total_measured_ms']:.4f} ms, floor {report['total_floor_ms']:.4f} ms, "
        f"gap {report['total_gap_ms']:.4f} ms, DRAM {report['total_dram_bytes'] / 1e6:.2f} MB, "
        f"DRAM SOL {_pct(report['overall_dram_sol_pct'])}%, launches {report['total_launches']}"
    )
    for w in report.get("warnings", []):
        lines.append(f"WARN  {w}")
    return "\n".join(lines)


def verify_roofline() -> dict:
    """Hand-computed checks of the floors, classification, totals, ranking, validation and table."""
    failures: list[str] = []
    checks = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)

    def close(a, b) -> bool:
        return a is not None and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)

    ops = [
        {"name": "gemv_dram", "measured_ms": 2.5, "weight_bytes": 2_000_000_000},  # 2 ms DRAM floor
        {"name": "mma_compute", "measured_ms": 0.05, "flops": 2e9, "precision": "f16", "act_bytes": 1_000_000},
        {"name": "tiny_launch", "measured_ms": 0.1, "launches": 100, "state_bytes": 1000},
        {"name": "f32_compute", "measured_ms": 0.5, "flops": 1e10, "weight_bytes": 0},
        {"name": "no_peak", "measured_ms": 0.01, "flops": 1e9, "precision": "f16", "launches": 0},
    ]
    rep = analyze_step_roofline(ops, dram_bw_gb_s=1000.0, tensor_tf_f32=50.0, tensor_tf_f16=100.0)
    o = rep["ops"]
    check(close(o[0]["dram_floor_ms"], 2.0) and o[0]["bottleneck"] == "dram", "dram floor")
    check(close(o[0]["gap_ms"], 0.5) and close(o[0]["dram_sol_pct"], 80.0), "dram gap/SOL")
    check(close(o[0]["achieved_gb_s"], 800.0), "achieved GB/s")
    check(close(o[1]["compute_floor_ms"], 0.02) and o[1]["bottleneck"] == "compute", "f16 compute floor")
    check(close(o[1]["dram_floor_ms"], 0.001) and close(o[1]["gap_ms"], 0.03), "f16 op dram/gap")
    check(close(o[2]["launch_floor_ms"], 0.065) and o[2]["bottleneck"] == "launch", "launch floor")
    check(close(o[3]["compute_floor_ms"], 0.2) and o[3]["bottleneck"] == "compute", "f32 compute floor")
    rep_nopeak = analyze_step_roofline(ops[4:], dram_bw_gb_s=1000.0, tensor_tf_f32=50.0)
    check(rep_nopeak["ops"][0]["compute_floor_ms"] == 0.0 and len(rep_nopeak["warnings"]) == 1, "missing peak")
    check(close(rep["total_measured_ms"], 3.16), "total measured")
    check(rep["total_dram_bytes"] == 2_001_001_000, "total bytes")
    check(rep["total_launches"] == 103 and close(rep["total_launch_floor_ms"], 103 * 0.65e-3), "total launches")
    total_floor = 2.0 + 0.02 + 0.065 + 0.2 + 0.01
    check(close(rep["total_floor_ms"], total_floor) and close(rep["total_gap_ms"], 3.16 - total_floor), "total gap")
    check(close(rep["overall_dram_sol_pct"], 100.0 * rep["total_dram_floor_ms"] / 3.16), "overall SOL")
    check([e["name"] for e in rep["ranked_by_gap"]][:2] == ["gemv_dram", "f32_compute"], "ranking")
    check(rep["warnings"] == [], "no warnings for consistent inputs")
    below = analyze_step_roofline([{"name": "x", "measured_ms": 0.5, "weight_bytes": 1e9}], dram_bw_gb_s=1000.0)
    check(below["ops"][0]["gap_ms"] < 0 and len(below["warnings"]) == 1, "below-floor warning")
    tie = analyze_step_roofline([{"name": "t", "measured_ms": 1.0, "launches": 0}], dram_bw_gb_s=1.0)
    check(tie["ops"][0]["bottleneck"] == "dram", "tie order")

    for bad, kw in (
        ({"name": "a", "measured_ms": 1.0, "weight_bytes": -1}, {}),
        ({"name": "a", "measured_ms": 1.0, "weights_bytes": 1}, {}),
        ({"name": "a", "measured_ms": 1.0, "precision": "bf16"}, {}),
        ({"name": "a", "measured_ms": float("nan")}, {}),
        ({"name": "a", "measured_ms": 1.0, "launches": 1.5}, {}),
        ({"measured_ms": 1.0}, {}),
        ({"name": "a", "measured_ms": 1.0}, {"dram_bw_gb_s": 0.0}),
        ({"name": "a", "measured_ms": 1.0}, {"tensor_tf_f16": -1.0}),
    ):
        try:
            analyze_step_roofline([bad], **{"dram_bw_gb_s": 1.0, **kw})
            check(False, f"accepted invalid input {bad} {kw}")
        except ValueError:
            check(True, "")

    table = format_roofline_table(rep, top_k=2)
    check("gemv_dram" in table and "f32_compute" in table and "tiny_launch" not in table, "table top_k")
    check("3 more ops" in table and table.splitlines()[-1].startswith("TOTAL 5 ops"), "table footer")
    return {"ok": not failures, "checks": checks, "failures": failures}
