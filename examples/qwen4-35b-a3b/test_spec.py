import os
import ctypes, json, time, subprocess
from run_b1 import load_tokenizer, format_prompt, get_ple_offsets, ARENA_BIN, MANIFEST, PLE_FILE, CORE_CUBIN, OPS_CUBIN

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH_CUBIN = os.path.join(HERE, "kernels_batch_sm86.cubin")
LIB_SPEC = os.path.join(HERE, "libqwen4_spec.so")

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
    def __init__(self, max_seq=4096):
        self.lib = ctypes.CDLL(LIB_SPEC)
        self.lib.q4s_create.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_float, ctypes.c_int
        ]
        self.lib.q4s_create.restype = ctypes.c_void_p
        self.lib.q4s_generate.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(SpecStats)
        ]
        self.lib.q4s_generate.restype = ctypes.c_int
        self.lib.q4s_destroy.argtypes = [ctypes.c_void_p]

        m = json.load(open(MANIFEST))
        entries = m["entries"]
        names_b = [k.encode() for k in entries.keys()]
        offs = [entries[k]["offset"] for k in entries.keys()]
        t0 = time.perf_counter()
        self.ptr = self.lib.q4s_create(
            ARENA_BIN.encode(), m["total_bytes"],
            CORE_CUBIN.encode(), OPS_CUBIN.encode(), BATCH_CUBIN.encode(),
            PLE_FILE.encode(), (ctypes.c_uint64 * 128)(*get_ple_offsets()),
            (ctypes.c_char_p * len(names_b))(*names_b), (ctypes.c_uint64 * len(offs))(*offs),
            len(names_b), ctypes.c_float(0.0051), max_seq
        )
        print(f"Unified Spec Engine loaded in {time.perf_counter()-t0:.2f}s", flush=True)

    def generate(self, pids, max_new=256, mode=1, max_k=6, enable_lookup=1, mtp_vocab_nt=31040):
        pa = (ctypes.c_int32 * len(pids))(*pids)
        oa = (ctypes.c_int32 * max_new)()
        st = SpecStats()
        n = self.lib.q4s_generate(self.ptr, pa, len(pids), max_new, mode, max_k, enable_lookup, mtp_vocab_nt, oa, ctypes.byref(st))
        return [oa[i] for i in range(n)], st

    def close(self):
        if self.ptr:
            self.lib.q4s_destroy(self.ptr); self.ptr = None

if __name__ == "__main__":
    tok = load_tokenizer()
    eng = SpecEnginePy(max_seq=4096)

    # Exact HyperQwen board.py prompts (non-thinking, 256 new tokens)
    BOARD = [
        ("prose", "Write a detailed 800-word essay explaining transformer attention."),
        ("code", "Write a Python implementation of quicksort with comments explaining each step."),
        ("json", 'Generate a valid JSON array of 20 realistic synthetic server telemetry records with keys: "host", '
                 '"region", "cpu_pct", "mem_gb", "p99_ms", "status", "alerts". Output only JSON.'),
        ("edit", """Here is a Python monitoring helper:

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

Rename the attribute `failures` to `failed_requests` everywhere it is used (including dict keys), and change nothing else. Reply with the complete updated file in one ```python block, no explanation."""),
    ]

    # Warmup
    p0 = format_prompt(tok, "What is 12*13? Answer with just the number.")
    o_base, st_b = eng.generate(p0, max_new=16, mode=0)
    o_mtp, st_m = eng.generate(p0, max_new=16, mode=1, max_k=6, enable_lookup=1)
    print(f"12*13 parity: base={tok.decode(o_base)!r} mtp={tok.decode(o_mtp)!r} match={o_base==o_mtp}", flush=True)

    # Compare BASE vs MTP+Lookup on all 4 board.py prompts!
    print("\n=== HYPERQWEN board.py (non-thinking, 256 new tokens) ===", flush=True)
    for name, prompt in BOARD:
        pids = format_prompt(tok, prompt, thinking=False)
        ob, stb = eng.generate(pids, max_new=256, mode=0)
        om, stm = eng.generate(pids, max_new=256, mode=1, max_k=6, enable_lookup=1, mtp_vocab_nt=31040)
        om_fast, stmf = eng.generate(pids, max_new=256, mode=1, max_k=6, enable_lookup=1, mtp_vocab_nt=8192)
        nd_b = max(stb.total_tokens - 1, 1)
        nd_m = max(stm.total_tokens - 1, 1)
        nd_mf = max(stmf.total_tokens - 1, 1)
        al_m = nd_m / max(stm.verify_steps, 1)
        al_mf = nd_mf / max(stmf.verify_steps, 1)
        # Check exact prefix match between base and spec!
        match_len = 0
        for a, b in zip(ob, om):
            if a == b: match_len += 1
            else: break
        print(f"[{name:5s}] prefill={stb.prefill_ms:5.1f}ms ({len(pids)/(stb.prefill_ms/1000):.0f} tok/s) | "
              f"BASE={nd_b/(stb.decode_ms/1000):6.1f} tok/s | "
              f"MTP-248K={nd_m/(stm.decode_ms/1000):6.1f} tok/s (AL={al_m:.2f}, steps={stm.verify_steps}, lk={stm.lookup_steps}) | "
              f"MTP-64K={nd_mf/(stmf.decode_ms/1000):6.1f} tok/s (AL={al_mf:.2f}) | exact_match={match_len}/{min(len(ob),len(om))}", flush=True)
        if name == "edit":
            print("  Edit output check:", ("failed_requests" in tok.decode(om) and "failures" not in tok.decode(om)), flush=True)
    eng.close()
