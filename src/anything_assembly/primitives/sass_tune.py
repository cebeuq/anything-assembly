"""Automated Ampere/Ada (SM 75/80/86/87/89) .cubin scheduling control-word autotuner. Stdlib only.

Safety invariant: only the ``stall``, ``yield`` and ``reuse`` fields of the 21-bit control word ever change. Opcode,
operands, ``wait``, ``wr_bar`` and ``rd_bar`` never change, and every patched cubin is re-checked bit by bit against
the original before it is benchmarked or returned. Cubins whose control-word layout is unverified are refused.

A patch is kept only if the patched cubin is correct on every round of an interleaved ABAB benchmark
(base, cand, cand, base) x rounds, its median beats the base median by ``min_gain_pct``, and it wins a strict majority
of the paired rounds. Greedy coordinate ascent over (kernel, policy): each kept patch becomes the next base.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
import struct
import tempfile
from pathlib import Path
from typing import Any, Callable

from .sass_hmma import (
    decode_ampere_ctrl,
    detect_cubin_arch,
    disassemble_cubin_kernels,
    encode_ampere_ctrl,
    parse_cubin_text_sections,
)

# Bits of hi64 a patch may change: stall [41:44], yield [45], reuse [58:61]. Everything else is frozen.
SCHED_HI_MASK = (0xF << 41) | (0x1 << 45) | (0xF << 58)

_POLICY_TABLE: dict[str, tuple[frozenset[str], str]] = {
    "hmma_yield0": (frozenset({"HMMA", "IMMA"}), "yield0"),
    "hmma_yield1": (frozenset({"HMMA", "IMMA"}), "yield1"),
    "ldgsts_yield0": (frozenset({"LDGSTS", "LDG"}), "yield0"),
    "ldgsts_yield1": (frozenset({"LDGSTS", "LDG"}), "yield1"),
    "fma_yield0": (frozenset({"FFMA", "HFMA2"}), "yield0"),
    "hmma_stall_dec1": (frozenset({"HMMA"}), "stall_dec1"),
    "hmma_reuse_clear": (frozenset({"HMMA"}), "reuse_clear"),
    "all_yield0": (frozenset({"HMMA", "IMMA", "FFMA", "HFMA2"}), "yield0"),
}
POLICIES: tuple[str, ...] = tuple(_POLICY_TABLE)
# Shortening a stall can break a fixed-latency dependency. These are only ever kept after live correctness checks,
# which tune_cubin_abab always runs on every round.
LIVE_CHECK_POLICIES: frozenset[str] = frozenset({"hmma_stall_dec1"})

BenchFn = Callable[[bytes], "tuple[float, bool]"]
DisasmFn = Callable[[bytes], "dict[str, list[dict[str, Any]]]"]


def _require_patchable(cubin_bytes: bytes) -> dict[str, Any]:
    arch = detect_cubin_arch(cubin_bytes)
    if not arch["ctrl_word_patchable"]:
        raise ValueError(
            f"refusing to patch {arch['arch']} cubin (ELF ABI {arch['abi_version']}, control-word format "
            f"{arch['ctrl_word_format']}): only the SM 75/80/86/87/89 layout is verified"
        )
    return arch


def _family(ins: dict[str, Any]) -> str:
    fam = ins.get("fam")
    if fam:
        return str(fam)
    return str(ins.get("op", "")).split(".")[0]


def _apply(action: str, hi: int) -> int:
    ctrl = decode_ampere_ctrl(hi)
    if action == "yield0":
        return encode_ampere_ctrl(hi, yld=0) if ctrl["yield"] else hi
    if action == "yield1":
        # On Ampere SM 86 (verified across 97,056 ptxas 12.8.93 instructions: 0 occurrences of yield=1
        # at stall=0 or stall>=12), setting yield=1 at stall=15 on HMMA deterministically corrupts output.
        if ctrl["yield"] or not (1 <= ctrl["stall"] <= 11):
            return hi
        return encode_ampere_ctrl(hi, yld=1)
    if action == "stall_dec1":
        if ctrl["stall"] > 1 and ctrl["wait"] == 0:
            return encode_ampere_ctrl(hi, stall=ctrl["stall"] - 1)
        return hi
    if action == "reuse_clear":
        return encode_ampere_ctrl(hi, reuse=0) if ctrl["reuse"] else hi
    raise ValueError(f"unknown action {action!r}")


def patch_kernel_ctrl_words(
    cubin_bytes: bytes,
    section_name: str,
    insns: list[dict[str, Any]],
    *,
    policy: str,
) -> tuple[bytes, int]:
    """Apply one scheduling policy to one kernel. Returns ``(patched_bytes, n_words_modified)``.

    ``insns`` is the disassembly of ``section_name`` (``disassemble_cubin_kernels`` format; ``idx`` is the 16-byte
    instruction index). The current bytes are the source of truth for the control word; ``lo`` and the frozen bits of
    ``hi`` from the disassembly must match them, so a stale or misaligned disassembly is refused, never patched.
    """
    if policy not in _POLICY_TABLE:
        raise ValueError(f"unknown policy {policy!r}; known: {', '.join(POLICIES)}")
    _require_patchable(cubin_bytes)
    sections = parse_cubin_text_sections(cubin_bytes)
    if section_name not in sections:
        raise ValueError(f"section {section_name!r} not in cubin")
    sec_off, sec_sz = sections[section_name]
    fams, action = _POLICY_TABLE[policy]
    out = bytearray(cubin_bytes)
    n = 0
    for ins in insns:
        if _family(ins) not in fams:
            continue
        idx = ins.get("idx")
        if type(idx) is not int or idx < 0 or idx * 16 + 16 > sec_sz:
            raise ValueError(f"{section_name}: instruction index {idx!r} outside the section")
        off = sec_off + idx * 16
        lo = int.from_bytes(out[off : off + 8], "little")
        hi = int.from_bytes(out[off + 8 : off + 16], "little")
        if "lo" in ins and ins["lo"] != lo:
            raise ValueError(f"{section_name}+0x{idx * 16:x}: disassembly does not match the cubin bytes (lo)")
        if "hi" in ins and (ins["hi"] ^ hi) & ~SCHED_HI_MASK:
            raise ValueError(f"{section_name}+0x{idx * 16:x}: disassembly does not match the cubin bytes (hi)")
        new = _apply(action, hi)
        if new == hi:
            continue
        if (new ^ hi) & ~SCHED_HI_MASK:  # unreachable: encode_ampere_ctrl only writes stall/yield/reuse
            raise RuntimeError("patch touched frozen control-word bits")
        out[off + 8 : off + 16] = new.to_bytes(8, "little")
        n += 1
    return bytes(out), n


def verify_sched_only_diff(orig: bytes, patched: bytes) -> int:
    """Return how many instruction words differ; raise ValueError if anything but stall/yield/reuse bits changed."""
    if len(orig) != len(patched):
        raise ValueError("patched cubin changed size")
    if orig == patched:
        return 0
    ranges = sorted(parse_cubin_text_sections(orig).values())
    changed, pos = 0, 0
    for off, sz in ranges:
        if off > pos and orig[pos:off] != patched[pos:off]:
            raise ValueError(f"bytes outside .text sections changed in [0x{pos:x}, 0x{off:x})")
        whole = sz - sz % 16
        if orig[off : off + sz] != patched[off : off + sz]:
            for k in range(off, off + whole, 16):
                a, b = orig[k : k + 16], patched[k : k + 16]
                if a == b:
                    continue
                if a[:8] != b[:8]:
                    raise ValueError(f"opcode/operand bits (lo64) changed at 0x{k:x}")
                ha, hb = int.from_bytes(a[8:], "little"), int.from_bytes(b[8:], "little")
                if (ha ^ hb) & ~SCHED_HI_MASK:
                    raise ValueError(f"frozen hi64 bits (opcode/operand/wait/barrier) changed at 0x{k:x}")
                changed += 1
            if orig[off + whole : off + sz] != patched[off + whole : off + sz]:
                raise ValueError(f"partial trailing word changed in section at 0x{off:x}")
        pos = max(pos, off + sz)
    if orig[pos:] != patched[pos:]:
        raise ValueError(f"bytes after the last .text section changed (from 0x{pos:x})")
    return changed


def _default_disasm(cubin_bytes: bytes) -> dict[str, list[dict[str, Any]]]:
    with tempfile.TemporaryDirectory(prefix="aasm-sass-tune-") as tmp:
        path = Path(tmp) / "tune.cubin"
        path.write_bytes(cubin_bytes)
        try:
            return disassemble_cubin_kernels(path)
        except FileNotFoundError as exc:
            raise RuntimeError("nvdisasm not found on PATH; pass disasm_fn= to tune without the CUDA toolkit") from exc


def _resolve_section(name: str, sections: dict[str, tuple[int, int]]) -> str:
    for cand in (name, f".text.{name}"):
        if cand in sections:
            return cand
    have = ", ".join(sorted(sections)[:8])
    raise ValueError(f"kernel {name!r} has no .text section in the cubin (have: {have}{', ...' if len(sections) > 8 else ''})")


class _BaseIncorrect(Exception):
    pass


def _bench_once(bench_fn: BenchFn, blob: bytes, counter: list[int]) -> tuple[float, bool]:
    counter[0] += 1
    ms, ok = bench_fn(blob)
    ms = float(ms)
    return ms, bool(ok) and math.isfinite(ms) and ms > 0.0


def _abab(base: bytes, cand: bytes, bench_fn: BenchFn, rounds: int, min_gain_pct: float, counter: list[int]) -> dict[str, Any]:
    base_ms: list[float] = []
    cand_ms: list[float] = []
    wins = 0
    for r in range(rounds):
        b1, ok = _bench_once(bench_fn, base, counter)
        if not ok:
            raise _BaseIncorrect(r)
        c1, ok1 = _bench_once(bench_fn, cand, counter)
        c2, ok2 = (_bench_once(bench_fn, cand, counter) if ok1 else (float("nan"), False))
        if not (ok1 and ok2):
            return {"accepted": False, "reason": "candidate_incorrect", "failed_round": r, "cand_ok": False,
                    "base_ms": base_ms + [b1], "cand_ms": cand_ms, "wins": wins}
        b2, ok = _bench_once(bench_fn, base, counter)
        if not ok:
            raise _BaseIncorrect(r)
        base_ms += [b1, b2]
        cand_ms += [c1, c2]
        wins += int(c1 + c2 < b1 + b2)
    bm, cm = statistics.median(base_ms), statistics.median(cand_ms)
    gain = (bm - cm) / bm * 100.0
    faster = cm < bm * (1.0 - min_gain_pct / 100.0)
    majority = wins > rounds // 2
    reason = "accepted" if faster and majority else ("below_noise_floor" if not faster else "lost_paired_rounds")
    return {"accepted": faster and majority, "reason": reason, "cand_ok": True, "base_ms": base_ms, "cand_ms": cand_ms,
            "base_median_ms": bm, "cand_median_ms": cm, "gain_pct": gain, "wins": wins}


def tune_cubin_abab(
    cubin_bytes: bytes,
    target_kernels: list[str],
    bench_fn: BenchFn,
    *,
    policies: list[str] | None = None,
    rounds: int = 3,
    min_gain_pct: float = 0.25,
    disasm_fn: DisasmFn | None = None,
    max_passes: int = 1,
) -> dict[str, Any]:
    """Greedy ABAB control-word search. ``bench_fn(cubin) -> (latency_ms, correctness_ok)``.

    ``target_kernels`` are kernel names or ``.text.*`` section names. ``disasm_fn(cubin) -> {section: insns}`` defaults
    to ``nvdisasm`` via ``disassemble_cubin_kernels``; it is called once, on the input (patches never move code).
    ``max_passes > 1`` repeats the sweep while it still finds gains. Non-finite or non-positive latencies count as
    incorrect. The returned ``patched_cubin`` is the input unless a patch survived every check.
    """
    arch = _require_patchable(cubin_bytes)
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    if not (min_gain_pct >= 0.0):
        raise ValueError("min_gain_pct must be >= 0")
    pols = list(POLICIES if policies is None else policies)
    bad = [p for p in pols if p not in _POLICY_TABLE]
    if bad:
        raise ValueError(f"unknown policies {bad}; known: {', '.join(POLICIES)}")
    sections = parse_cubin_text_sections(cubin_bytes)
    targets = list(dict.fromkeys(_resolve_section(k, sections) for k in target_kernels))
    kernels = (disasm_fn or _default_disasm)(cubin_bytes)
    counter = [0]
    result: dict[str, Any] = {"ok": False, "arch": arch["arch"], "arch_info": arch, "rounds": rounds,
                              "min_gain_pct": min_gain_pct, "targets": targets, "applied": [], "trials": [],
                              "patched_cubin": cubin_bytes, "n_words_modified": 0}

    base_samples = []
    for _ in range(rounds):
        ms, ok = _bench_once(bench_fn, cubin_bytes, counter)
        if not ok:
            result.update(error="baseline cubin failed correctness", bench_calls=counter[0])
            return result
        base_samples.append(ms)
    baseline_ms = statistics.median(base_samples)
    result["initial_baseline_ms"] = baseline_ms

    cur = cubin_bytes
    seen = {hashlib.sha256(cur).digest()}
    applied: list[dict[str, Any]] = []
    trials: list[dict[str, Any]] = []
    try:
        for pass_i in range(max(1, max_passes)):
            improved = False
            for sec in targets:
                insns = kernels.get(sec)
                if insns is None:
                    trials.append({"pass": pass_i, "kernel": sec, "policy": None, "accepted": False, "reason": "no_disassembly"})
                    continue
                for pol in pols:
                    cand, n = patch_kernel_ctrl_words(cur, sec, insns, policy=pol)
                    rec: dict[str, Any] = {"pass": pass_i, "kernel": sec, "policy": pol, "n_words": n}
                    digest = hashlib.sha256(cand).digest()
                    if n == 0 or digest in seen:
                        rec.update(accepted=False, reason="no_change" if n == 0 else "duplicate")
                        trials.append(rec)
                        continue
                    seen.add(digest)
                    verify_sched_only_diff(cubin_bytes, cand)
                    rec.update(_abab(cur, cand, bench_fn, rounds, min_gain_pct, counter))
                    trials.append(rec)
                    if rec["accepted"]:
                        cur = cand
                        improved = True
                        applied.append({"pass": pass_i, "kernel": sec, "policy": pol, "n_words": n,
                                        "gain_pct": rec["gain_pct"]})
            if not improved:
                break
    except _BaseIncorrect:
        result.update(error="the current best cubin failed correctness during tuning (flaky patch); reverted",
                      trials=trials, bench_calls=counter[0])
        return result

    result.update(trials=trials, baseline_ms=baseline_ms, final_ms=baseline_ms, total_gain_pct=0.0)
    if applied:
        try:
            final = _abab(cubin_bytes, cur, bench_fn, rounds, min_gain_pct, counter)
        except _BaseIncorrect:
            result.update(error="original cubin failed correctness in the final check", bench_calls=counter[0])
            return result
        result["final_check"] = final
        if not final["accepted"]:
            result.update(ok=True, reverted=final["reason"], reverted_applied=applied, bench_calls=counter[0])
            return result
        result.update(baseline_ms=final["base_median_ms"], final_ms=final["cand_median_ms"],
                      total_gain_pct=final["gain_pct"], applied=applied, patched_cubin=cur,
                      n_words_modified=verify_sched_only_diff(cubin_bytes, cur))
    result.update(ok=True, bench_calls=counter[0])
    return result


# ---------------------------------------------------------------------------------------------------------------------
# GPU-free fixtures and self-check.


def build_synthetic_cubin(kernels: dict[str, list[tuple[int, int]]], *, sm: int = 86, abi: int = 7) -> bytes:
    """Minimal ELF64 cubin: one ``.text.<name>`` section of (lo64, hi64) words per kernel, plus a ``.nv.info`` blob."""
    shstr = bytearray(b"\x00")

    def add_name(s: str) -> int:
        off = len(shstr)
        shstr.extend(s.encode() + b"\x00")
        return off

    body = bytearray()
    secs: list[tuple[int, int, int, int, int]] = []  # name_off, type, flags, offset, size
    for name, words in kernels.items():
        while (64 + len(body)) % 128:
            body.append(0)
        off = 64 + len(body)
        for lo, hi in words:
            body += lo.to_bytes(8, "little") + hi.to_bytes(8, "little")
        secs.append((add_name(f".text.{name}"), 1, 0x6, off, 16 * len(words)))
    info = bytes(range(48))
    secs.append((add_name(".nv.info"), 0x70000000, 0, 64 + len(body), len(info)))
    body += info
    shstr_name = add_name(".shstrtab")
    secs.append((shstr_name, 3, 0, 64 + len(body), len(shstr)))
    body += shstr
    while (64 + len(body)) % 8:
        body.append(0)
    e_shoff = 64 + len(body)
    e_flags = (sm << 8) if abi >= 8 else (sm | (sm << 16))
    ident = b"\x7fELF" + bytes([2, 1, 1, 0x33, abi]) + bytes(7)
    hdr = struct.pack("<16sHHIQQQIHHHHHH", ident, 2, 190, 1, 0, 0, e_shoff, e_flags, 64, 56, 0, 64, len(secs) + 1, len(secs))
    sh = bytearray(64)
    for name_off, typ, flags, off, size in secs:
        sh += struct.pack("<IIQQQQIIQQ", name_off, typ, flags, 0, off, size, 0, 0, 16 if typ == 1 else 1, 0)
    return bytes(hdr + body + sh)


def synthetic_disasm_fn(fams_by_section: dict[str, list[str]]) -> DisasmFn:
    """Fake ``disasm_fn``: decodes words straight from the cubin and labels them with the given opcode families."""

    def disasm(cubin_bytes: bytes) -> dict[str, list[dict[str, Any]]]:
        secs = parse_cubin_text_sections(cubin_bytes)
        out: dict[str, list[dict[str, Any]]] = {}
        for sec, fams in fams_by_section.items():
            off, _ = secs[sec]
            rows = []
            for i, fam in enumerate(fams):
                lo = int.from_bytes(cubin_bytes[off + 16 * i : off + 16 * i + 8], "little")
                hi = int.from_bytes(cubin_bytes[off + 16 * i + 8 : off + 16 * i + 16], "little")
                rows.append({"pc": 16 * i, "idx": i, "asm": f"{fam} R0, R1, R2", "op": fam, "fam": fam, "lo": lo,
                             "hi": hi, "ctrl": decode_ampere_ctrl(hi), "regs": [0, 1, 2]})
            out[sec] = rows
        return out

    return disasm


def make_ctrl_hi(rng: random.Random, *, stall: int, yld: int, wr_bar: int, rd_bar: int, wait: int, reuse: int) -> int:
    """hi64 with random opcode/operand bits [0:40] and [62:63] around the given control fields."""
    hi = rng.getrandbits(41) | (rng.getrandbits(2) << 62)
    return (hi | (stall << 41) | (yld << 45) | (wr_bar << 46) | (rd_bar << 49) | (wait << 52) | (reuse << 58))


def _frozen_fields(blob: bytes, sec_off: int, n: int) -> list[tuple[int, int, int, int, int]]:
    rows = []
    for i in range(n):
        lo = int.from_bytes(blob[sec_off + 16 * i : sec_off + 16 * i + 8], "little")
        hi = int.from_bytes(blob[sec_off + 16 * i + 8 : sec_off + 16 * i + 16], "little")
        c = decode_ampere_ctrl(hi)
        rows.append((lo, hi & ~SCHED_HI_MASK, c["wait"], c["wr_bar"], c["rd_bar"]))
    return rows


def verify_sass_tune() -> dict[str, Any]:
    """GPU-free self-check on a synthetic SM86 cubin with fake disassembler and benchmark."""
    rng = random.Random(1234)
    fams_a = ["HMMA", "HMMA", "FFMA", "LDGSTS", "HMMA", "IMMA", "HFMA2", "LDG", "MOV", "HMMA"]
    fams_b = ["HMMA", "FFMA", "BAR"]
    spec = {"HMMA": dict(stall=4, yld=1, reuse=3), "IMMA": dict(stall=2, yld=1, reuse=0),
            "FFMA": dict(stall=2, yld=1, reuse=1), "HFMA2": dict(stall=1, yld=1, reuse=0),
            "LDGSTS": dict(stall=1, yld=0, reuse=0), "LDG": dict(stall=1, yld=0, reuse=0),
            "MOV": dict(stall=5, yld=1, reuse=0), "BAR": dict(stall=6, yld=0, reuse=0)}

    def words(fams):
        out = []
        for i, f in enumerate(fams):
            wait = 0x01 if (f == "HMMA" and i == 4) else 0  # one HMMA waits on a scoreboard
            out.append((rng.getrandbits(64), make_ctrl_hi(rng, wr_bar=(i % 7), rd_bar=((i + 3) % 7), wait=wait, **spec[f])))
        return out

    cubin = build_synthetic_cubin({"gemm_k": words(fams_a), "other_k": words(fams_b)})
    secs = parse_cubin_text_sections(cubin)
    sa, sb = ".text.gemm_k", ".text.other_k"
    disasm = synthetic_disasm_fn({sa: fams_a, sb: fams_b})
    checks: dict[str, bool] = {}

    insns = disasm(cubin)
    frozen0 = _frozen_fields(cubin, secs[sa][0], len(fams_a))
    expected = {"hmma_yield0": 5, "hmma_yield1": 0, "ldgsts_yield0": 0, "ldgsts_yield1": 2, "fma_yield0": 2,
                "hmma_stall_dec1": 3, "hmma_reuse_clear": 4, "all_yield0": 7}
    counts, frozen_ok = {}, True
    for pol in POLICIES:
        patched, n = patch_kernel_ctrl_words(cubin, sa, insns[sa], policy=pol)
        counts[pol] = n
        frozen_ok &= verify_sched_only_diff(cubin, patched) == n
        frozen_ok &= _frozen_fields(patched, secs[sa][0], len(fams_a)) == frozen0
        frozen_ok &= patched[secs[sb][0] : secs[sb][0] + secs[sb][1]] == cubin[secs[sb][0] : secs[sb][0] + secs[sb][1]]
    checks["policy_counts"] = counts == expected
    checks["barrier_fields_untouched"] = bool(frozen_ok)

    def hmma_ctrls(blob):
        off = parse_cubin_text_sections(blob)[sa][0]
        return [decode_ampere_ctrl(int.from_bytes(blob[off + 16 * i + 8 : off + 16 * i + 16], "little"))
                for i, f in enumerate(fams_a) if f == "HMMA"]

    orig_hmma = hmma_ctrls(cubin)
    noise = random.Random(7)

    def bench(blob):
        ctl = hmma_ctrls(blob)
        ok = all(c["stall"] == o["stall"] for c, o in zip(ctl, orig_hmma))  # a shortened stall is a hazard here
        off = parse_cubin_text_sections(blob)[sa][0]
        ffma_y = decode_ampere_ctrl(int.from_bytes(blob[off + 2 * 16 + 8 : off + 3 * 16], "little"))["yield"]
        ms = 10.0 - (0.4 if all(c["yield"] == 0 for c in ctl) else 0.0) + (0.2 if ffma_y == 0 else 0.0)
        return ms * (1.0 + noise.uniform(-2e-4, 2e-4)), ok

    res = tune_cubin_abab(cubin, ["gemm_k"], bench, disasm_fn=disasm,
                          policies=["hmma_stall_dec1", "fma_yield0", "hmma_reuse_clear", "hmma_yield0"])
    by_pol = {t["policy"]: t for t in res["trials"]}
    checks["failing_correctness_rejected"] = (by_pol["hmma_stall_dec1"]["reason"] == "candidate_incorrect")
    checks["slower_rejected"] = not by_pol["fma_yield0"]["accepted"]
    checks["noise_rejected"] = by_pol["hmma_reuse_clear"]["reason"] == "below_noise_floor"
    checks["winner_accepted"] = (res["ok"] and [(a["kernel"], a["policy"]) for a in res["applied"]] == [(sa, "hmma_yield0")]
                                 and 3.5 < res["total_gain_pct"] < 4.5)
    checks["final_sched_only"] = verify_sched_only_diff(cubin, res["patched_cubin"]) == 5

    sm100 = build_synthetic_cubin({"gemm_k": words(fams_a)}, sm=100, abi=8)
    rejected = 0
    for fn in (lambda: patch_kernel_ctrl_words(sm100, sa, insns[sa], policy="hmma_yield0"),
               lambda: tune_cubin_abab(sm100, ["gemm_k"], bench, disasm_fn=disasm)):
        try:
            fn()
        except ValueError:
            rejected += 1
    checks["sm100_abi8_rejected"] = rejected == 2 and detect_cubin_arch(sm100)["sm_num"] == 100
    return {"ok": all(checks.values()), "checks": checks, "policy_counts": counts,
            "tune_gain_pct": res.get("total_gain_pct"), "bench_calls": res.get("bench_calls")}


__all__ = [
    "LIVE_CHECK_POLICIES",
    "POLICIES",
    "SCHED_HI_MASK",
    "build_synthetic_cubin",
    "make_ctrl_hi",
    "patch_kernel_ctrl_words",
    "synthetic_disasm_fn",
    "tune_cubin_abab",
    "verify_sass_tune",
    "verify_sched_only_diff",
]
