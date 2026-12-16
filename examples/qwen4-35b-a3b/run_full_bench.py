#!/usr/bin/env python3
"""
Complete Head-to-Head Benchmark & Verification Suite vs syv-ai/HyperQwen on RTX 3090 (B=1).
Measures (single engine load, honest wall-clock + CUDA-event timing + live nvidia-smi telemetry):
  1. Base no-drafter B=1 (mode=0): 256-tok decode tok/s, ms/step, % DRAM SOL + 2,048-tok prefill tok/s
  2. qa_eval (all 65 arithmetic questions): exact accuracy in Base (mode=0), MTP (mode=1), DFlash2 (mode=3)
  3. al_eval (exact prose, math, code categories, 400 max_tokens, non-thinking) in MTP + DFlash2
  4. board.py (exact essay, quicksort, 20 JSON, 30-line rename, 256 new tokens) in non-thinking & thinking
  5. copy_bench.py (exact 220-line suites.py: rename:text:output_text, insert, repeat, json:40) + exact output check
  6. suites.py HumanEval-164 (all 164 problems, 512 max_tokens, sandboxed test execution -> pass@1 + mean/pooled tok/s)
  7. suites.py GSM8K-200 (first 200 problems, 512 max_tokens, exact numeric scoring -> accuracy + mean/pooled tok/s)
  8. Exact greedy parity checks & coherent sample outputs
Saves full structured JSON to bench_results.json in this directory.
"""
import ast, ctypes, gzip, json, os, random, re, signal, subprocess, sys, tempfile, threading, time
import pyarrow.parquet as pq
from test_spec import SpecEnginePy
from run_b1 import load_tokenizer, format_prompt

HERE = os.path.dirname(os.path.abspath(__file__))
HQ_DIR = os.environ.get("HYPERQWEN_BENCH_DIR", os.path.join(HERE, "hq_bench"))
OUT_JSON = os.path.join(HERE, "bench_results.json")

def load_var(path, name):
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")

class GpuTelemetry:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._th = None

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output([
                    "nvidia-smi",
                    "--query-gpu=power.draw,power.limit,clocks.current.sm,clocks.current.memory,temperature.gpu,memory.used",
                    "--format=csv,noheader,nounits"
                ], text=True, timeout=2).strip()
                parts = [float(x.strip()) for x in out.split(",")]
                if len(parts) == 6:
                    self.samples.append({
                        "power_w": parts[0], "power_cap_w": parts[1],
                        "sm_mhz": parts[2], "mem_mhz": parts[3],
                        "temp_c": parts[4], "vram_mib": parts[5]
                    })
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._stop.clear()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=3)
        if not self.samples:
            return {}
        active = [s for s in self.samples if s["power_w"] > 100.0] or self.samples
        return {
            "n_samples": len(self.samples),
            "n_active": len(active),
            "power_cap_w": active[-1]["power_cap_w"],
            "mean_active_power_w": round(sum(s["power_w"] for s in active) / len(active), 1),
            "peak_power_w": round(max(s["power_w"] for s in active), 1),
            "mean_active_sm_mhz": round(sum(s["sm_mhz"] for s in active) / len(active), 0),
            "peak_sm_mhz": round(max(s["sm_mhz"] for s in active), 0),
            "mem_mhz": round(max(s["mem_mhz"] for s in active), 0),
            "peak_temp_c": round(max(s["temp_c"] for s in active), 1),
            "peak_vram_mib": round(max(s["vram_mib"] for s in active), 0),
        }

# Exact HumanEval & GSM8K scoring functions from HyperQwen suites.py
def he_program(prompt_code, completion_text, test_code, entry_point):
    text = completion_text
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    body = m.group(1) if m else text.split("```")[0]
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", body, re.MULTILINE):
        return prompt_code + "\n" + body + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    lines = body.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln if ln.strip() else ln for ln in lines]
    return prompt_code + "\n".join(lines) + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"

HE_RUNNER = """
import sys
try:
    import resource
    for what, limit in ((resource.RLIMIT_AS, 4 << 30), (resource.RLIMIT_FSIZE, 64 << 20)):
        try:
            resource.setrlimit(what, (limit, limit))
        except (ValueError, OSError):
            pass
except ImportError:
    pass
exec(compile(open(sys.argv[1]).read(), "answer", "exec"), {})
open(sys.argv[2], "w").write("passed")
"""

def he_run(prog, timeout=5.0):
    with tempfile.TemporaryDirectory(prefix="he_") as d:
        p, out, mark = (os.path.join(d, x) for x in ("prog.py", "output.txt", "passed"))
        with open(p, "w") as f:
            f.write(prog)
        with open(out, "wb") as o:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", HE_RUNNER, p, mark],
                cwd=d, stdin=subprocess.DEVNULL, stdout=o, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                proc.wait(timeout=timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        if timed_out:
            return False, "Timeout"
        if os.path.exists(mark):
            return True, ""
        with open(out, "rb") as f:
            f.seek(max(os.path.getsize(out) - 2000, 0))
            tail = f.read().decode("utf-8", "replace").strip().splitlines()
        return False, (tail[-1] if tail else f"exit code {proc.returncode}")[:200]

def gsm_number(text):
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").replace("$", "").strip()
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None

def norm_num(s):
    if s is None:
        return None
    try:
        v = float(s)
        return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.6g}"
    except Exception:
        return s.strip()

def build_copy_prompt(task, src_path, lines_n=220):
    exact = True
    if task.startswith("json:"):
        rnd = random.Random(1)
        first = "Anna Bo Carl Dina Emil Freja Gorm Hanne Ivan Jette Karl Lone Mads Nina Otto Pia".split()
        city = "Aarhus Odense Aalborg Esbjerg Randers Kolding Horsens Vejle Roskilde Herning".split()
        tag = "admin editor viewer billing support beta".split()
        rec = [{"id": 1000 + i, "name": rnd.choice(first), "age": rnd.randint(19, 67), "city": rnd.choice(city),
                "active": rnd.random() < 0.8, "tags": rnd.sample(tag, rnd.randint(1, 3))} for i in range(int(task[5:]))]
        src = json.dumps(rec, indent=2) + "\n"
        lang = "json"
        for r in rec:
            r["active"] = r["active"] and r["age"] <= 40
        want = json.dumps(rec, indent=2) + "\n"
        ask = 'Set "active" to false in every record whose "age" is over 40, and change nothing else.'
    else:
        lines = open(src_path, encoding="utf-8").read().split("\n")[:lines_n]
        src = "\n".join(lines).rstrip() + "\n"
        lang = "python"
        if task.startswith("rename:"):
            _, old, new = task.split(":")
            want = re.sub(r"\b" + re.escape(old) + r"\b", new, src)
            ask = f"Rename the identifier `{old}` to `{new}` everywhere it is used, and change nothing else."
        elif task == "insert":
            body = src.rstrip().split("\n")
            defs = [i for i, line in enumerate(body)
                    if line.lstrip().startswith(("def ", "class ")) and body.count(line) == 1]
            at = min(defs or [i for i, line in enumerate(body) if line.strip() and body.count(line) == 1],
                     key=lambda i: abs(i - len(body) // 2))
            indent = body[at][: len(body[at]) - len(body[at].lstrip())]
            want = "\n".join(body[:at] + [indent + "# TODO: review"] + body[at:]) + "\n"
            ask = (f"Insert the comment line `# TODO: review` directly above the line `{body[at].strip()}`, with "
                   "that line's indentation, and change nothing else.")
        elif task == "repeat":
            want = src
            ask = "Repeat this file exactly as it is."
        else:
            raise ValueError(task)
    tail = f" Reply with the complete file in one ```{lang} block, no explanation."
    prompt = f"Here is a file:\n\n```{lang}\n{src}```\n\n" + ask + tail
    return prompt, want, lang

def main():
    t_start = time.perf_counter()
    tok = load_tokenizer()
    eng = SpecEnginePy(max_seq=8192)
    eng.lib.q4s_bench_verify_ms.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int]
    eng.lib.q4s_bench_verify_ms.restype = ctypes.c_float
    eng.lib.q4s_bench_dflash_ms.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    eng.lib.q4s_bench_dflash_ms.restype = ctypes.c_float

    tel = GpuTelemetry(interval=0.5)
    tel.start()

    res = {
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 3090 (SM 8.6, 82 SMs, 24 GB GDDR6X)",
            "measured_dram_sol_gbs": 832.53,
            "b1_weight_bytes_mb": 2342.0,
            "b1_dram_sol_ms": round(2342.0 / 832.53, 3),
            "b1_dram_sol_tps": round(832530.0 / 2342.0, 1),
        }
    }

    def run_ids(pids, max_new, mode, max_k=7, lk=1, vnt=16384):
        ids, st = eng.generate(pids, max_new=max_new, mode=mode, max_k=max_k, enable_lookup=lk, mtp_vocab_nt=vnt)
        dec_n = max(st.total_tokens - 1, 0)
        dec_tps = dec_n / (st.decode_ms / 1000.0) if (st.decode_ms > 0 and dec_n > 0) else 0.0
        tot_tps = st.total_tokens / (st.decode_ms / 1000.0) if st.decode_ms > 0 else 0.0
        al = st.total_tokens / st.verify_steps if st.verify_steps > 0 else 0.0
        ms_st = st.decode_ms / st.verify_steps if st.verify_steps > 0 else 0.0
        return ids, st, dec_tps, tot_tps, al, ms_st

    def run_p(prompt, max_new, mode, max_k=7, lk=1, vnt=16384, think=False):
        pids = format_prompt(tok, prompt, thinking=think)
        return run_ids(pids, max_new, mode, max_k=max_k, lk=lk, vnt=vnt)

    # Warm CUDA graph buckets
    for m, mk in [(0, 1), (1, 8), (3, 7)]:
        run_p("Hello, count to five.", 32, mode=m, max_k=mk, lk=1)

    # 1. Kernel Microbenchmarks (Verify M=1..128 + DFlash2 draft latency)
    print("\n=== [1] CUDA-Event Kernel Microbenchmarks ===", flush=True)
    verify_ms = {}
    for M in [1, 2, 4, 6, 8, 16, 32, 64, 128]:
        t_arr = (ctypes.c_int32 * M)(*[100 + i * 7 for i in range(M)])
        ms = float(eng.lib.q4s_bench_verify_ms(eng.ptr, t_arr, M, 15))
        verify_ms[str(M)] = round(ms, 3)
        print(f"  Verify M={M:3d}: {ms:.3f} ms", flush=True)
    df_ms = {}
    for cl in [64, 256, 512, 1024, 2040]:
        ms = float(eng.lib.q4s_bench_dflash_ms(eng.ptr, cl, 30))
        df_ms[str(cl)] = round(ms, 3)
        print(f"  DFlash2 draft ctx_len={cl:4d}: {ms:.3f} ms", flush=True)
    res["microbench"] = {"verify_ms": verify_ms, "dflash_draft_ms": df_ms}

    # 2. Base No-Drafter B=1 (mode=0) + 2048-tok Prefill
    print("\n=== [2] Base No-Drafter B=1 (mode=0) & Prefill ===", flush=True)
    board_prompts = load_var(f"{HQ_DIR}/board.py", "BOARD")
    b1_runs = []
    for name, prompt in board_prompts[:3]:
        ids, st, dec_tps, tot_tps, al, ms_st = run_p(prompt, 256, mode=0, max_k=1, lk=0)
        b1_runs.append({"prompt": name, "tokens": st.total_tokens, "decode_ms": round(st.decode_ms, 2),
                        "decode_tps": round(dec_tps, 1), "ms_per_tok": round(st.decode_ms / max(st.total_tokens - 1, 1), 3)})
        print(f"  Base B=1 {name:8s}: {dec_tps:.1f} tok/s ({st.decode_ms / max(st.total_tokens - 1, 1):.3f} ms/tok)", flush=True)
    b1_mean_tps = sum(x["decode_tps"] for x in b1_runs) / len(b1_runs)
    b1_mean_ms = 1000.0 / b1_mean_tps
    b1_sol_pct = 100.0 * (res["hardware"]["b1_dram_sol_ms"] / b1_mean_ms)
    # 2048-tok prefill
    pf_ids = [100 + (i % 5000) for i in range(2048)]
    _, st_pf, *_ = run_ids(pf_ids, 2, mode=0, max_k=1, lk=0)
    pf_tps = 2048.0 / (st_pf.prefill_ms / 1000.0)
    print(f"  Base B=1 mean: {b1_mean_tps:.1f} tok/s ({b1_mean_ms:.3f} ms/tok, {b1_sol_pct:.1f}% DRAM SOL) | Prefill-2048: {pf_tps:.0f} tok/s ({st_pf.prefill_ms:.1f} ms)", flush=True)
    res["base_b1"] = {
        "mean_decode_tps": round(b1_mean_tps, 1),
        "mean_ms_per_tok": round(b1_mean_ms, 3),
        "dram_sol_pct": round(b1_sol_pct, 1),
        "prefill_2048_tps": round(pf_tps, 0),
        "prefill_2048_ms": round(st_pf.prefill_ms, 1),
        "runs": b1_runs,
    }

    # 3. qa_eval (all 65 questions, exact random.seed(7) generator from HyperQwen qa_eval.py)
    print("\n=== [3] qa_eval (65 Arithmetic Questions) ===", flush=True)
    rng_qa = random.Random(7)
    qa_cases = []
    for _ in range(25):
        h1, m1 = rng_qa.randint(6, 15), rng_qa.choice([5, 10, 20, 35, 40, 55])
        dh, dm = rng_qa.randint(1, 5), rng_qa.choice([15, 25, 45, 50])
        t2 = h1 * 60 + m1 + dh * 60 + dm
        qa_cases.append((f"A train leaves at {h1:02d}:{m1:02d} and arrives at {t2//60:02d}:{t2%60:02d}. How many minutes is the trip? Answer with just the number.", str(dh * 60 + dm)))
    for _ in range(25):
        a, b = rng_qa.randint(12, 99), rng_qa.randint(12, 99)
        qa_cases.append((f"What is {a}*{b}? Answer with just the number.", str(a * b)))
    for _ in range(15):
        n = rng_qa.randint(3, 9); w = rng_qa.choice(["apples", "books", "coins"]); g = rng_qa.randint(2, 6)
        qa_cases.append((f"Anna has {n*g} {w} and shares them equally among {g} friends. How many does each friend get? Answer with just the number.", str(n)))
    res["qa_eval"] = {}
    for label, m, mk, lk in [("base", 0, 1, 0), ("mtp", 1, 8, 1), ("dflash", 3, 7, 1)]:
        ok = 0; tot_tok = 0; tot_ms = 0.0; tot_st = 0
        for prompt, expected in qa_cases:
            ids, st, *_ = run_p(prompt, 40, mode=m, max_k=mk, lk=lk)
            txt = tok.decode(ids, skip_special_tokens=True).replace(",", "").strip()
            nums = re.findall(r"-?\d+", txt)
            if bool(nums) and nums[-1] == expected:
                ok += 1
            tot_tok += st.total_tokens; tot_ms += st.decode_ms; tot_st += max(st.verify_steps, 1)
        tps = tot_tok / (tot_ms / 1000.0) if tot_ms > 0 else 0
        print(f"  qa_eval [{label:6s}]: {ok}/{len(qa_cases)} | {tps:.1f} tok/s | AL={tot_tok/tot_st:.2f}", flush=True)
        res["qa_eval"][label] = {"passed": ok, "total": len(qa_cases), "tps": round(tps, 1), "al": round(tot_tok / tot_st, 2)}

    # 4. al_eval (exact HyperQwen prose, math, code, 400 max_tokens, non-thinking)
    print("\n=== [4] al_eval.py (400 max_tokens, non-thinking) ===", flush=True)
    al_cats = load_var(f"{HQ_DIR}/al_eval.py", "CATS")
    res["al_eval"] = {}
    for label, m, mk in [("mtp", 1, 8), ("dflash", 3, 7)]:
        res["al_eval"][label] = {}
        for cat, ps in al_cats.items():
            tot_tok = 0; tot_ms = 0.0; tot_st = 0; tot_lk = 0
            for p in ps:
                _, st, *_ = run_p(p, 400, mode=m, max_k=mk, lk=1)
                tot_tok += st.total_tokens; tot_ms += st.decode_ms; tot_st += st.verify_steps; tot_lk += st.lookup_steps
            tps = tot_tok / (tot_ms / 1000.0)
            al = tot_tok / tot_st
            ms_st = tot_ms / tot_st
            print(f"  al_eval [{label:6s}] {cat:6s}: {tps:6.1f} tok/s | AL={al:5.2f} ms/st={ms_st:5.2f} n={tot_tok} lk={tot_lk}", flush=True)
            res["al_eval"][label][cat] = {"tps": round(tps, 1), "al": round(al, 2), "ms_st": round(ms_st, 2), "tokens": tot_tok, "lookup_steps": tot_lk}

    # 5. board.py (non-thinking AND thinking, 256 new tokens, best of 2 + mean)
    print("\n=== [5] board.py (256 new tokens, non-thinking & thinking) ===", flush=True)
    res["board"] = {}
    for think_lbl, think_flag in [("non_thinking", False), ("thinking", True)]:
        res["board"][think_lbl] = {}
        for label, m, mk in [("mtp", 1, 8), ("dflash", 3, 7)]:
            res["board"][think_lbl][label] = {}
            for name, prompt in board_prompts:
                runs = []
                sample_txt = ""
                for r_i in range(2):
                    ids, st, dec_tps, tot_tps, al, ms_st = run_p(prompt, 256, mode=m, max_k=mk, lk=1, think=think_flag)
                    runs.append((tot_tps, al, ms_st, st.total_tokens, st.verify_steps, st.lookup_steps, st.lookup_accepted))
                    if r_i == 1:
                        sample_txt = tok.decode(ids[:48], skip_special_tokens=True)
                best = max(runs, key=lambda x: x[0])
                mean_tps = sum(x[0] for x in runs) / len(runs)
                print(f"  board [{think_lbl:12s}][{label:6s}] {name:6s}: best={best[0]:6.1f} mean={mean_tps:6.1f} tok/s | AL={best[1]:5.2f} ms/st={best[2]:5.2f} lk={best[5]}({best[6]})", flush=True)
                res["board"][think_lbl][label][name] = {
                    "best_tps": round(best[0], 1), "mean_tps": round(mean_tps, 1),
                    "al": round(best[1], 2), "ms_st": round(best[2], 2),
                    "tokens": best[3], "steps": best[4], "lookup_steps": best[5],
                    "sample_prefix": sample_txt[:140]
                }

    # 6. copy_bench.py (220-line suites.py: rename:text:output_text, insert, repeat, json:40)
    print("\n=== [6] copy_bench.py (220-line file edits, DFlash2 + Lookup) ===", flush=True)
    res["copy_bench"] = {}
    for task in ["rename:text:output_text", "insert", "repeat", "json:40"]:
        prompt, want, lang = build_copy_prompt(task, f"{HQ_DIR}/suites.py", 220)
        pids = format_prompt(tok, prompt, thinking=False)
        # 2 runs (warm bucket graphs, exact HyperQwen RUNS=2 protocol)
        runs = []
        last_txt = ""
        for _ in range(2):
            ids, st, dec_tps, tot_tps, al, ms_st = run_ids(pids, 4096, mode=3, max_k=7, lk=1)
            runs.append((tot_tps, al, ms_st, st.total_tokens, st.verify_steps, st.lookup_steps, st.lookup_accepted, st.prefill_ms))
            last_txt = tok.decode(ids, skip_special_tokens=True)
        best = max(runs, key=lambda x: x[0])
        # Extract code block (greedy match up to last ```)
        m_blk = re.search(rf"```{lang}\n(.*)\n```", last_txt, re.S)
        got = (m_blk.group(1).rstrip() + "\n") if m_blk else last_txt
        got_lines = got.splitlines(); want_lines = want.splitlines()
        line_match = sum(a == b for a, b in zip(got_lines, want_lines))
        print(f"  copy_bench {task:24s}: best={best[0]:7.1f} tok/s (r1={runs[0][0]:6.1f}) | n={best[3]:4d} st={best[4]:3d} AL={best[1]:6.2f} ms/st={best[2]:5.2f} lk={best[5]}({best[6]}) | lines={line_match}/{len(want_lines)}", flush=True)
        res["copy_bench"][task] = {
            "best_tps": round(best[0], 1), "mean_tps": round((runs[0][0] + runs[1][0]) / 2, 1),
            "al": round(best[1], 2), "ms_st": round(best[2], 2),
            "tokens": best[3], "steps": best[4], "lookup_steps": best[5],
            "lines_matched": line_match, "lines_total": len(want_lines),
            "prefill_ms": round(best[7], 1),
        }

    # 7. HumanEval-164 (all 164 problems, 512 max_tokens, exact HyperQwen prompts & he_run!)
    print("\n=== [7] suites.py HumanEval-164 (DFlash2 + Lookup, 512 max_tokens) ===", flush=True)
    he_rows = [json.loads(x) for x in gzip.open(f"{HQ_DIR}/HumanEval.jsonl.gz", "rt") if x.strip()]
    fence_ids = tok.encode("```python\n", add_special_tokens=False)
    he_ok = 0; he_rates = []; he_tot_tok = 0; he_tot_ms = 0.0; he_tot_st = 0; he_tot_pf = 0.0
    for idx, r in enumerate(he_rows):
        u_msg = ("Complete the following Python function. Output ONLY valid Python code "
                 "(either the full function or its body) inside a ```python code block, with no explanations.\n\n"
                 f"```python\n{r['prompt']}```")
        pids = format_prompt(tok, u_msg, thinking=False) + fence_ids
        ids, st, dec_tps, tot_tps, al, ms_st = run_ids(pids, 512, mode=3, max_k=7, lk=1)
        out_txt = tok.decode(ids, skip_special_tokens=True)
        good, _ = he_run(he_program(r["prompt"], out_txt, r["test"], r["entry_point"]))
        he_ok += int(good)
        if tot_tps > 0:
            he_rates.append(tot_tps)
        he_tot_tok += st.total_tokens; he_tot_ms += st.decode_ms; he_tot_st += st.verify_steps; he_tot_pf += st.prefill_ms
        if (idx + 1) % 40 == 0 or (idx + 1) == len(he_rows):
            print(f"  HumanEval {idx+1:3d}/164: pass={he_ok}/{idx+1} mean_rate={sum(he_rates)/len(he_rates):.1f} pooled={he_tot_tok/(he_tot_ms/1000.0):.1f} AL={he_tot_tok/he_tot_st:.2f} ms/st={he_tot_ms/he_tot_st:.2f}", flush=True)
    res["humaneval_164"] = {
        "passed": he_ok, "total": len(he_rows), "pct": round(100.0 * he_ok / len(he_rows), 2),
        "mean_of_rates_tps": round(sum(he_rates) / len(he_rates), 1),
        "peak_rate_tps": round(max(he_rates), 1),
        "pooled_decode_tps": round(he_tot_tok / (he_tot_ms / 1000.0), 1),
        "al": round(he_tot_tok / he_tot_st, 2),
        "ms_per_step": round(he_tot_ms / he_tot_st, 2),
        "total_tokens": he_tot_tok,
    }

    # 8. GSM8K-200 (first 200 problems, 512 max_tokens, exact HyperQwen prompts & scoring!)
    print("\n=== [8] suites.py GSM8K-200 (DFlash2 + Lookup, 512 max_tokens) ===", flush=True)
    tbl = pq.read_table(f"{HQ_DIR}/gsm8k_test.parquet")
    gsm_rows = [{"question": q, "answer": a} for q, a in zip(tbl.column("question").to_pylist()[:200], tbl.column("answer").to_pylist()[:200])]
    gsm_ok = 0; gsm_rates = []; gsm_tot_tok = 0; gsm_tot_ms = 0.0; gsm_tot_st = 0
    for idx, r in enumerate(gsm_rows):
        u_msg = ("Solve the following grade-school math problem concisely step by step. "
                 "End your response with the final numeric answer on the last line in the exact format: "
                 f"#### <number>\n\nProblem: {r['question']}")
        pids = format_prompt(tok, u_msg, thinking=False)
        ids, st, dec_tps, tot_tps, al, ms_st = run_ids(pids, 512, mode=3, max_k=7, lk=1)
        out_txt = tok.decode(ids, skip_special_tokens=True)
        got_n, gold = norm_num(gsm_number(out_txt)), norm_num(gsm_number(r["answer"]))
        if got_n is not None and got_n == gold:
            gsm_ok += 1
        if tot_tps > 0:
            gsm_rates.append(tot_tps)
        gsm_tot_tok += st.total_tokens; gsm_tot_ms += st.decode_ms; gsm_tot_st += st.verify_steps
        if (idx + 1) % 50 == 0 or (idx + 1) == len(gsm_rows):
            print(f"  GSM8K {idx+1:3d}/200: right={gsm_ok}/{idx+1} mean_rate={sum(gsm_rates)/len(gsm_rates):.1f} pooled={gsm_tot_tok/(gsm_tot_ms/1000.0):.1f} AL={gsm_tot_tok/gsm_tot_st:.2f} ms/st={gsm_tot_ms/gsm_tot_st:.2f}", flush=True)
    res["gsm8k_200"] = {
        "right": gsm_ok, "total": len(gsm_rows), "pct": round(100.0 * gsm_ok / len(gsm_rows), 2),
        "mean_of_rates_tps": round(sum(gsm_rates) / len(gsm_rates), 1),
        "peak_rate_tps": round(max(gsm_rates), 1),
        "pooled_decode_tps": round(gsm_tot_tok / (gsm_tot_ms / 1000.0), 1),
        "al": round(gsm_tot_tok / gsm_tot_st, 2),
        "ms_per_step": round(gsm_tot_ms / gsm_tot_st, 2),
        "total_tokens": gsm_tot_tok,
    }

    # 9. Exact Greedy Parity Check (mode=0 vs mode=1 vs mode=3 on deterministic prompts)
    print("\n=== [9] Greedy Parity Verification (Base vs MTP vs DFlash2) ===", flush=True)
    parity = []
    for pname, prm, mn in [
        ("arith_12x13", "What is 12 * 13? Answer with just the number.", 16),
        ("board_edit", board_prompts[3][1], 256),
        ("board_json", board_prompts[2][1], 256),
    ]:
        ids0, *_ = run_p(prm, mn, mode=0, max_k=1, lk=0)
        ids1, *_ = run_p(prm, mn, mode=1, max_k=8, lk=1)
        ids3, *_ = run_p(prm, mn, mode=3, max_k=7, lk=1)
        eq1 = sum(a == b for a, b in zip(ids0, ids1))
        eq3 = sum(a == b for a, b in zip(ids0, ids3))
        m_len = min(len(ids0), len(ids1), len(ids3))
        print(f"  parity {pname:12s}: MTP={eq1}/{m_len}, DFlash2={eq3}/{m_len}", flush=True)
        parity.append({"prompt": pname, "len": m_len, "mtp_match": eq1, "dflash_match": eq3})
    res["greedy_parity"] = parity

    res["telemetry"] = tel.stop()
    res["total_wall_s"] = round(time.perf_counter() - t_start, 1)
    eng.close()

    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nDONE in {res['total_wall_s']}s! Telemetry: {res['telemetry']}", flush=True)
    print(f"Saved full results -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
