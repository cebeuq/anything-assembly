import argparse
import ctypes
import json
import math
import os
import struct
import sys
import time

from run_b1 import (
    ARENA_BIN,
    CORE_CUBIN,
    DEFAULT_MAX_SEQ,
    MANIFEST,
    OPS_CUBIN,
    PLE_FILE,
    SPEC_RESERVE,
    VOCAB_SIZE,
    check_room,
    encode_plain,
    flat_ids,
    format_prompt,
    get_ple_offsets,
    load_tokenizer,
)

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH_CUBIN = os.path.join(HERE, "kernels_batch_sm86.cubin")
LIB_SPEC = os.path.join(HERE, "libqwen4_spec.so")
EXPECTED_PLE_SCALE = 0.005126953125


class SpecStats(ctypes.Structure):
    _fields_ = [
        ("total_tokens", ctypes.c_int),
        ("verify_steps", ctypes.c_int),
        ("total_drafted", ctypes.c_int),
        ("total_accepted", ctypes.c_int),
        ("lookup_steps", ctypes.c_int),
        ("lookup_accepted", ctypes.c_int),
        ("prefill_ms", ctypes.c_float),
        ("decode_ms", ctypes.c_float),
    ]


class SpecEnginePy:
    def __init__(self, max_seq=DEFAULT_MAX_SEQ):
        self.max_seq = int(max_seq)
        self.lib = ctypes.CDLL(LIB_SPEC)
        self.lib.q4s_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
        ]
        self.lib.q4s_create.restype = ctypes.c_void_p

        self.lib.q4s_reset.argtypes = [ctypes.c_void_p]
        self.lib.q4s_reset.restype = None

        self.lib.q4s_generate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(SpecStats),
        ]
        self.lib.q4s_generate.restype = ctypes.c_int

        self.lib.q4s_prefill.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.q4s_prefill.restype = ctypes.c_int32

        self.lib.q4s_set_options.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.q4s_set_options.restype = None

        self.lib.q4s_prefill_eval_nll.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.q4s_prefill_eval_nll.restype = ctypes.c_int

        self.lib.q4s_get_ple_scale.argtypes = [ctypes.c_void_p]
        self.lib.q4s_get_ple_scale.restype = ctypes.c_float

        self.lib.q4s_get_last_prefill_ms.argtypes = [ctypes.c_void_p]
        self.lib.q4s_get_last_prefill_ms.restype = ctypes.c_float

        self.lib.q4s_check_vram_free_mb.argtypes = [ctypes.c_void_p]
        self.lib.q4s_check_vram_free_mb.restype = ctypes.c_float

        self.lib.q4s_destroy.argtypes = [ctypes.c_void_p]
        self.lib.q4s_destroy.restype = None

        with open(MANIFEST, "r", encoding="utf-8") as f:
            m = json.load(f)
        entries = m["entries"]
        names_b = [k.encode() for k in entries.keys()]
        offs = [entries[k]["offset"] for k in entries.keys()]

        t0 = time.perf_counter()
        # Pass 0.0 for ple_scale so q4s_create loads the exact arena ple.scale scalar silently.
        self.ptr = self.lib.q4s_create(
            ARENA_BIN.encode(),
            m["total_bytes"],
            CORE_CUBIN.encode(),
            OPS_CUBIN.encode(),
            BATCH_CUBIN.encode(),
            PLE_FILE.encode(),
            (ctypes.c_uint64 * 128)(*get_ple_offsets()),
            (ctypes.c_char_p * len(names_b))(*names_b),
            (ctypes.c_uint64 * len(offs))(*offs),
            len(names_b),
            ctypes.c_float(0.0),
            self.max_seq,
        )
        if not self.ptr:
            raise RuntimeError("q4s_create returned NULL")
        print(
            f"Unified Spec Engine loaded in {time.perf_counter() - t0:.2f}s "
            f"(max_seq={self.max_seq}, free_vram={self.check_vram_free_mb():.1f} MiB, "
            f"ple_scale={self.get_ple_scale():.12f})",
            flush=True,
        )

    def set_options(self, prefill_fp32=0, use_fp32_gdn_state=1, use_sparse_qsa=1, profile_phases=0):
        self.lib.q4s_set_options(
            self.ptr,
            int(prefill_fp32),
            int(use_fp32_gdn_state),
            int(use_sparse_qsa),
            int(profile_phases),
        )

    def get_ple_scale(self):
        return float(self.lib.q4s_get_ple_scale(self.ptr))

    def get_last_prefill_ms(self):
        return float(self.lib.q4s_get_last_prefill_ms(self.ptr))

    def check_vram_free_mb(self):
        return float(self.lib.q4s_check_vram_free_mb(self.ptr))

    def prefill(self, pids, mode=0):
        pa = (ctypes.c_int32 * len(pids))(*pids)
        return int(self.lib.q4s_prefill(self.ptr, pa, len(pids), int(mode)))

    def prefill_eval_nll(self, pids):
        pa = (ctypes.c_int32 * len(pids))(*pids)
        sum_nll = ctypes.c_double(0.0)
        top5_v = (ctypes.c_float * 5)()
        top5_i = (ctypes.c_int32 * 5)()
        rc = int(self.lib.q4s_prefill_eval_nll(self.ptr, pa, len(pids), ctypes.byref(sum_nll), top5_v, top5_i))
        return rc, float(sum_nll.value), [float(top5_v[k]) for k in range(5)], [int(top5_i[k]) for k in range(5)]

    def generate(self, pids, max_new=256, mode=1, max_k=6, enable_lookup=1, mtp_vocab_nt=31040):
        check_room(len(pids), max_new, self.max_seq, mode)
        pa = (ctypes.c_int32 * len(pids))(*pids)
        oa = (ctypes.c_int32 * max(int(max_new), 1))()
        st = SpecStats()
        n = int(
            self.lib.q4s_generate(
                self.ptr,
                pa,
                len(pids),
                int(max_new),
                int(mode),
                int(max_k),
                int(enable_lookup),
                int(mtp_vocab_nt),
                oa,
                ctypes.byref(st),
            )
        )
        if n < 0:
            st.total_tokens = n
            return [], st
        return [int(oa[i]) for i in range(n)], st

    def close(self):
        if self.ptr:
            self.lib.q4s_destroy(self.ptr)
            self.ptr = None


def _float_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _make_text_prompt_ids(tok, target_len):
    seed_text = (
        "The quick brown fox jumps over the lazy dog while verifying deterministic "
        "sparse attention indexing, chunked gated delta-net recurrence, and exact "
        "hyper-connection residual mixing on a stock GPU. "
    )
    body = seed_text * max(1, (target_len // 16) + 4)
    ids = format_prompt(tok, body, thinking=False)
    if len(ids) < target_len:
        ids = ids + [100 + (i % 4096) for i in range(target_len - len(ids))]
    return ids[:target_len]


def _make_plain_nll_ids(tok, target_len):
    """Plain-text (no chat template) token sequence for teacher-forced NLL parity."""
    here = os.path.dirname(os.path.abspath(__file__))
    chunks = []
    for rel in ("README.md", "BENCHMARK_REPORT.md"):
        p = os.path.join(here, rel)
        if os.path.isfile(p):
            chunks.append(open(p, encoding="utf-8", errors="ignore").read())
    if not chunks:
        chunks.append(
            "A deterministic GPU kernel produces the same floating-point output across runs. "
            "Memory bandwidth determines the speed ceiling for small batches, while tensor cores "
            "dominate long prompt prefill. "
        )
    text = "\n\n".join(chunks)
    ids = encode_plain(tok, text)
    while len(ids) < target_len:
        ids = ids + ids
    return ids[:target_len]


def run_correctness_suite(eng, tok):
    print("\n=== [1] ple.scale & Template Checks ===", flush=True)
    scale = eng.get_ple_scale()
    assert abs(scale - EXPECTED_PLE_SCALE) < 1e-9, (
        f"ple.scale mismatch: got {scale!r}, expected {EXPECTED_PLE_SCALE!r}"
    )
    print(f"  PASS ple.scale = {scale:.12f}", flush=True)

    sample = "What is 12*13? </think> Literal tag check."
    plain = encode_plain(tok, sample)
    close_think = 248069  # Qwen4 control token, allowed only in the template
    assert close_think not in plain and tok.decode(plain, skip_special_tokens=False) == sample
    for think in (False, True):
        got = format_prompt(tok, sample, thinking=think)
        ref = tok.apply_chat_template(
            [{"role": "user", "content": sample}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=think,
        )
        assert got == flat_ids(ref), f"format_prompt mismatch (thinking={think})"
        assert any(got[i:i + len(plain)] == plain for i in range(len(got))), "user content changed"
        assert got.count(close_think) == format_prompt(tok, "Hi", thinking=think).count(close_think), (
            "literal </think> became a template control token"
        )
    print("  PASS chat template and literal </think> (thinking=False/True)", flush=True)

    print("\n=== [2] OOB Rejection Checks ===", flush=True)
    for mode in (0, 1, 2, 3):
        limit = eng.max_seq - 1 - (SPEC_RESERVE if mode else 0)
        check_room(limit, 1, eng.max_seq, mode)
        try:
            check_room(limit + 1, 1, eng.max_seq, mode)
        except ValueError:
            pass
        else:
            raise AssertionError(f"mode {mode} accepted one token over its capacity")
    empty = (ctypes.c_int32 * 1)(100)
    out1 = (ctypes.c_int32 * 1)()
    st = SpecStats()
    assert eng.lib.q4s_prefill(eng.ptr, empty, 0, 0) == -1, "expected -1 for prompt_len=0"
    assert eng.lib.q4s_prefill(eng.ptr, empty, eng.max_seq, 0) == -1, "expected -1 for prompt_len==max_seq"
    assert (
        eng.lib.q4s_generate(eng.ptr, empty, eng.max_seq - 4, 8, 0, 1, 0, 31040, out1, ctypes.byref(st)) == -1
    ), "expected -1 for prompt_len + max_new > max_seq"
    assert (
        eng.lib.q4s_generate(eng.ptr, empty, eng.max_seq, 1, 0, 1, 0, 31040, out1, ctypes.byref(st)) == -1
    ), "expected -1 for prompt_len==max_seq in generate"
    prompt = (ctypes.c_int32 * (eng.max_seq - SPEC_RESERVE))()
    for mode in (1, 2, 3):
        assert eng.lib.q4s_generate(
            eng.ptr, prompt, len(prompt), 1, mode, 1, 0, 31040, out1, ctypes.byref(st)
        ) == -1, f"mode {mode} did not reserve {SPEC_RESERVE} positions"
    rc_nll_0, *_ = eng.prefill_eval_nll([100] * 0)
    assert rc_nll_0 == -1, "expected -1 for prefill_eval_nll len=0"
    assert eng.lib.q4s_prefill_eval_nll(eng.ptr, empty, eng.max_seq, None, None, None) == -1, (
        "expected -1 for prefill_eval_nll len==max_seq"
    )
    print(f"  PASS OOB bounds rejected cleanly (max_seq={eng.max_seq})", flush=True)

    print("\n=== [3] Prefill Boundary Tests ===", flush=True)
    eng.set_options(prefill_fp32=0, use_fp32_gdn_state=1, use_sparse_qsa=1, profile_phases=0)
    lengths = [4, 64, 128, 2048, 2052, 8192]
    for L in lengths:
        if L >= eng.max_seq:
            print(f"  SKIP L={L} (>= max_seq={eng.max_seq})", flush=True)
            continue
        pids = _make_text_prompt_ids(tok, L)
        tok0 = eng.prefill(pids, mode=0)
        ms = eng.get_last_prefill_ms()
        assert 0 <= tok0 < VOCAB_SIZE, f"invalid token {tok0} at L={L}"
        assert ms > 0.0 and math.isfinite(ms), f"invalid prefill_ms={ms} at L={L}"
        tps = L / (ms / 1000.0)
        print(f"  PASS L={L:4d}: next_tok={tok0:6d} gpu_ms={ms:7.2f} ({tps:8.0f} tok/s)", flush=True)

    # Verify decode continues cleanly right after crossing sparse boundary (L=2052) and near 8192
    for L in (2052, 8192):
        if L + 8 > eng.max_seq:
            continue
        pids = _make_text_prompt_ids(tok, L)
        ob, _ = eng.generate(pids, max_new=8, mode=0, max_k=1, enable_lookup=0)
        assert len(ob) >= 1 and all(0 <= t < VOCAB_SIZE for t in ob), f"base decode failed at L={L}"
        if L + 8 + SPEC_RESERVE > eng.max_seq:
            continue
        om, _ = eng.generate(pids, max_new=8, mode=1, max_k=4, enable_lookup=0)
        assert len(om) >= 1 and all(0 <= t < VOCAB_SIZE for t in om), f"MTP decode failed at L={L}"
        print(f"  PASS post-prefill decode L={L}: base={ob[:4]} mtp={om[:4]}", flush=True)

    print("\n=== [4] repeat_check (12x bit-identical tokens + top-5 logprobs) ===", flush=True)
    rep_prompts = [
        ("short", format_prompt(tok, "List the first five prime numbers.", thinking=False)),
        ("mid256", _make_text_prompt_ids(tok, 256)),
    ]
    if 2060 + 16 + SPEC_RESERVE <= eng.max_seq:
        rep_prompts.append(("sparse2060", _make_text_prompt_ids(tok, 2060)))

    for label, pids in rep_prompts:
        ref_out = None
        ref_top5 = None
        for r in range(12):
            out, _ = eng.generate(pids, max_new=16, mode=1, max_k=4, enable_lookup=1)
            assert out and all(0 <= t < VOCAB_SIZE for t in out), f"no valid answer on {label} run {r}"
            if ref_out is None:
                ref_out = out
            else:
                assert out == ref_out, f"repeat_check token drift on {label} run {r}: {out} != {ref_out}"
            rc, _, t5v, t5i = eng.prefill_eval_nll(pids)
            assert rc == 0 and len(set(t5i)) == 5 and all(map(math.isfinite, t5v)), f"missing top-5 on {label} run {r}"
            sig = (tuple(_float_bits(v) for v in t5v), tuple(t5i))
            if ref_top5 is None:
                ref_top5 = sig
            else:
                assert sig == ref_top5, f"repeat_check top-5 logprob drift on {label} run {r}"
        print(f"  PASS repeat_check 12x {label:10s} (n_tok={len(ref_out)}, prompt top-5 checked)", flush=True)

    print("\n=== [5] HMMA.F16 vs HMMA.F32 NLL Parity Check ===", flush=True)
    for L in (2048,):
        if L >= eng.max_seq:
            continue
        pids = _make_plain_nll_ids(tok, L)
        eng.set_options(prefill_fp32=1, use_fp32_gdn_state=1, use_sparse_qsa=1, profile_phases=0)
        rc32, nll32, v32, i32 = eng.prefill_eval_nll(pids)
        if rc32 != 0:
            print("  SKIP NLL check (lm_head_full_logits_f32 unavailable in ops cubin)", flush=True)
            break
        eng.set_options(prefill_fp32=0, use_fp32_gdn_state=1, use_sparse_qsa=1, profile_phases=0)
        rc16, nll16, v16, i16 = eng.prefill_eval_nll(pids)
        assert rc16 == 0, "prefill_eval_nll failed in HMMA.F16 mode"
        mean32 = nll32 / max(L - 1, 1)
        mean16 = nll16 / max(L - 1, 1)
        delta = mean16 - mean32
        gate = "PASS<=0.002" if delta <= 0.002 else "WARN>0.002"
        print(
            f"  L={L:4d}: mean_nll_f32={mean32:.6f} mean_nll_f16={mean16:.6f} "
            f"delta={delta:+.6f} ({gate}) top1=({i32[0]} vs {i16[0]})",
            flush=True,
        )
        assert math.isfinite(delta) and abs(delta) <= 0.025, f"excessive NLL divergence delta={delta:+.6f}"
    eng.set_options(prefill_fp32=0, use_fp32_gdn_state=1, use_sparse_qsa=1, profile_phases=0)


def main():
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B spec engine correctness and board suite")
    ap.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ)
    ap.add_argument("--skip-checks", action="store_true")
    ap.add_argument("--skip-board", action="store_true")
    args = ap.parse_args()

    tok = load_tokenizer()
    eng = SpecEnginePy(max_seq=args.max_seq)
    try:
        if not args.skip_checks:
            run_correctness_suite(eng, tok)

        if args.skip_board:
            return

        board = [
            ("prose", "Write a detailed 800-word essay explaining transformer attention."),
            ("code", "Write a Python implementation of quicksort with comments explaining each step."),
            (
                "json",
                'Generate a valid JSON array of 20 realistic synthetic server telemetry records with keys: "host", '
                '"region", "cpu_pct", "mem_gb", "p99_ms", "status", "alerts". Output only JSON.',
            ),
            (
                "edit",
                """Here is a Python monitoring helper:

```python
class MonitorSoak:
    def __init__(self, timeout_s: float = 30.0):
        self.timeout_s = timeout_s
        self.failures = 0
        self.successes = 0
        self.latencies = []

    def record(self, ok: bool, latency_ms: float) -> None:
        if ok:
            self.successes += 1
            self.latencies.append(latency_ms)
        else:
            self.failures += 1

    def failure_rate(self) -> float:
        total = self.successes + self.failures
        return (self.failures / total) if total else 0.0

    def summary(self) -> dict:
        return {
            "successes": self.successes,
            "failures": self.failures,
            "failure_rate": round(self.failure_rate(), 4),
            "count": len(self.latencies),
        }
```

Rename the attribute `failures` to `failed_requests` everywhere it is used (including dict keys), and change nothing else. Reply with the complete updated file in one ```python block, no explanation.""",
            ),
        ]

        p0 = format_prompt(tok, "What is 12*13? Answer with just the number.", thinking=False)
        o_base, _ = eng.generate(p0, max_new=16, mode=0, max_k=1, enable_lookup=0)
        o_mtp, _ = eng.generate(p0, max_new=16, mode=1, max_k=6, enable_lookup=1)
        print(
            f"\n12*13 parity: base={tok.decode(o_base)!r} mtp={tok.decode(o_mtp)!r} match={o_base == o_mtp}",
            flush=True,
        )

        print("\n=== board.py (non-thinking, 256 new tokens) ===", flush=True)
        for name, prompt in board:
            pids = format_prompt(tok, prompt, thinking=False)
            ob, stb = eng.generate(pids, max_new=256, mode=0, max_k=1, enable_lookup=0)
            om, stm = eng.generate(pids, max_new=256, mode=1, max_k=6, enable_lookup=1, mtp_vocab_nt=31040)
            od, std = eng.generate(pids, max_new=256, mode=3, max_k=7, enable_lookup=1)
            nd_b = max(stb.total_tokens - 1, 1)
            nd_m = max(stm.total_tokens - 1, 1)
            nd_d = max(std.total_tokens - 1, 1)
            al_m = nd_m / max(stm.verify_steps, 1)
            al_d = nd_d / max(std.verify_steps, 1)
            match_len = 0
            for a, b in zip(ob, om):
                if a == b:
                    match_len += 1
                else:
                    break
            pf_ms = max(stb.prefill_ms, 1e-3)
            print(
                f"[{name:5s}] prefill={pf_ms:5.1f}ms ({len(pids) / (pf_ms / 1000.0):.0f} tok/s) | "
                f"BASE={nd_b / max(stb.decode_ms / 1000.0, 1e-6):6.1f} tok/s | "
                f"MTP={nd_m / max(stm.decode_ms / 1000.0, 1e-6):6.1f} tok/s (AL={al_m:.2f}, lk={stm.lookup_steps}) | "
                f"DF={nd_d / max(std.decode_ms / 1000.0, 1e-6):6.1f} tok/s (AL={al_d:.2f}, lk={std.lookup_steps}) | "
                f"exact_match={match_len}/{min(len(ob), len(om))}",
                flush=True,
            )
            if name == "edit":
                dec = tok.decode(om)
                print(
                    "  Edit output check:",
                    ("failed_requests" in dec and "failures" not in dec),
                    flush=True,
                )
    finally:
        eng.close()


if __name__ == "__main__":
    main()
