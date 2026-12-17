#!/usr/bin/env python3
"""Speed and accuracy of the Qwen4-35B-A3B engine, one request at a time, with HyperQwen's prompts and scoring.

    python run_full_bench.py --require-power-limit 270            # everything; void if the card may draw more
    python run_full_bench.py --require-power-limit 270 --exact-power-limit --phases repeat_check
    python run_full_bench.py --quick --phases base_b1,prefill     # a few minutes; not comparable with a full run
    python run_full_bench.py --phases nll --nll-files a.txt b.txt --win 2048 8192 --ab-fp32
    python run_full_bench.py --rescore bench_results_humaneval_dflash.json      # score saved answers again, no GPU

HYPERQWEN_BENCH_DIR holds HyperQwen's board.py, al_eval.py and suites.py plus HumanEval.jsonl.gz and
gsm8k_test.parquet (read with pyarrow). HumanEval uses process limits only. Run it in a disposable Linux container
with no secrets, host write access or network.

How a run is counted
  The prefill yields the first token, so n tokens are n-1 decoded ones.
  decode_tps       (n-1) / the engine's decode time
  wall_decode_tps  (n-1) / (return to Python - first token), HyperQwen's formula with a first chunk of one token
  whole_tps        n / the whole call, prefill included (what HyperQwen's al_eval prints, there with HTTP on top)
  al               (n-1) / verify steps: tokens per decode step, 1.00 without a drafter
  al_hq            n / (verify steps + 1): HyperQwen's version, which counts the prefill as a step

Files, next to --out: the results; *_details.json with the token ids and text of every timed answer;
*_humaneval_MODE.json and *_gsm8k_MODE.json in the format of HyperQwen's suites.py; *_telemetry.csv with every
nvidia-smi sample. Exit code 0: fine, 1: a phase or a check failed, 3: the run is void.
"""
import argparse
import ast
import csv
import difflib
import gzip
import json
import math
import os
import random
import re
import secrets
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from pathlib import Path

# Use the repo's own anything_assembly when this file is still inside the repo, else the installed one.
_parents = Path(__file__).resolve().parents
if len(_parents) > 2 and (_parents[2] / "src" / "anything_assembly").is_dir():
    sys.path.insert(0, str(_parents[2] / "src"))

from run_b1 import (DEFAULT_MAX_SEQ, EOS_IDS, SPEC_RESERVE, VOCAB_SIZE, SpecEngine, check_room, encode_plain,
                    format_prompt, int32s, load_manifest, load_tokenizer)

HERE = Path(__file__).resolve().parent
HQ_DIR = Path(os.environ.get("HYPERQWEN_BENCH_DIR", HERE / "hq_bench"))
HE_TIMEOUT = float(os.environ.get("HE_TIMEOUT", "5"))

# mtp_vocab_nt: the MTP drafter picks among the first 16,384 x 8 token ids. It limits drafts, never answers.
MODES = {
    "base": dict(mode=0, max_k=1, enable_lookup=0, mtp_vocab_nt=16384),
    "mtp": dict(mode=1, max_k=8, enable_lookup=1, mtp_vocab_nt=16384),
    "dflash": dict(mode=3, max_k=7, enable_lookup=1, mtp_vocab_nt=16384),
}
PREFILL_SIZES = (512, 1024, 2048, 4096, 8192, 16384)
COPY_TASKS = ("rename:text:output_text", "insert", "repeat", "json:40")
SOAK_MS = 350
POWER_TOLERANCE_W = 0.5
REPEAT_TOKENS = 48
MAX_UNLOCK_RATIO = 0.75     # FP32 / FP16 accumulation rate of the tensor cores: 0.5 on a stock GeForce card
NLL_TARGET = 0.002          # nats per token that FP16 accumulation may cost
TIE = 0.13                  # logits closer than one bf16 step count as a tie (HyperQwen's repeat_check)


# ---------------------------------------------------------------- one request

def measure(eng, ids, max_new, mode):
    """Generate, and work out the rates of this one run."""
    t0 = time.perf_counter()
    out, st = eng.generate(ids, max_new=max_new, **MODES[mode])
    whole_s = time.perf_counter() - t0
    if st.total_tokens != len(out):
        raise RuntimeError(f"the engine returned {len(out)} tokens and reports {st.total_tokens}")
    n, steps, decode_s = len(out), st.verify_steps, st.decode_ms / 1000.0
    after_first_s = whole_s - st.prefill_ms / 1000.0
    return {
        "mode": mode, "prompt_tokens": len(ids), "tokens": n, "first_tokens": 1, "verify_steps": steps,
        "drafted": st.total_drafted, "accepted": st.total_accepted,
        "lookup_steps": st.lookup_steps, "lookup_accepted": st.lookup_accepted,
        "prefill_ms": st.prefill_ms, "decode_s": decode_s, "after_first_s": after_first_s, "whole_s": whole_s,
        "decode_tps": (n - 1) / decode_s if n > 1 and decode_s > 0 else 0.0,
        "wall_decode_tps": (n - 1) / after_first_s if n > 1 and after_first_s > 0 else 0.0,
        "finish": "eos" if out[-1] in EOS_IDS else "length", "ids": out,
    }


def per(a, b, digits=2):
    return round(a / b, digits) if b else None


def pooled(runs):
    """Rates over several runs together: all tokens over all time, so long answers weigh more."""
    total = lambda key: sum(r[key] for r in runs)
    n, steps = total("tokens"), total("verify_steps")
    decoded = n - total("first_tokens")
    return {
        "decode_tps": per(decoded, total("decode_s"), 1), "wall_decode_tps": per(decoded, total("after_first_s"), 1),
        "whole_tps": per(n, total("whole_s"), 1), "al": per(decoded, steps), "al_hq": per(n, steps + len(runs)),
        "ms_per_step": per(1000 * total("decode_s"), steps, 3), "tokens": n, "verify_steps": steps,
        "lookup_steps": total("lookup_steps"), "lookup_accepted": total("lookup_accepted"),
    }


def show(r):
    return f"{r['decode_tps'] or 0:7.1f} tok/s  AL={r['al'] or 0:5.2f}  {r['ms_per_step'] or 0:6.3f} ms/step"


def strip_terminal_stop(ids):
    return ids[:-1] if ids and ids[-1] in EOS_IDS else ids


def answer_text(tok, ids):
    """The answer without its end token. Nothing else is dropped, so a "</think>" stays visible."""
    return tok.decode(strip_terminal_stop(ids), skip_special_tokens=False)


def first_diff(a, b):
    """Index of the first token where two answers differ, None if they are the same."""
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def parity(ids_by_mode):
    """Each pair of modes: where their answers part."""
    names = [m for m in MODES if m in ids_by_mode]
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            at = first_diff(ids_by_mode[a], ids_by_mode[b])
            out[f"{a}_vs_{b}"] = {"same": at is None, "first_diff": at, "tokens": [len(ids_by_mode[a]), len(ids_by_mode[b])]}
    return out


def spread(values, digits=3):
    return {"median": round(statistics.median(values), digits), "mean": round(statistics.fmean(values), digits),
            "std": round(statistics.stdev(values), digits) if len(values) > 1 else 0.0,
            "min": round(min(values), digits), "max": round(max(values), digits), "n": len(values)}


# ---------------------------------------------------------------- power and clocks

def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def gpu_uuid(value):
    """CUDA emits 32 hex digits. nvidia-smi prefixes the hyphenated UUID with GPU-."""
    try:
        device = uuid.UUID(str(value).lower().removeprefix("gpu-"))
    except ValueError:
        return None
    return device.hex if device.int else None


class Telemetry:
    """nvidia-smi samples over the whole run. A phase is a time window of them."""
    PERIOD_MS = 100
    MAX_GAP_S = 2.0

    def __init__(self, physics, device, required_w, exact=False):
        self.physics, self.device, self.required_w = physics, device, required_w
        self.exact = exact
        self.windows = {}
        self.start()

    def start(self):
        """Begin sampling, and wait for the first sample so that the run is covered from its start."""
        self.bad_snaps, self.ended = [], None
        self.sampler = self.physics.PowerSampler(self.device, period_ms=self.PERIOD_MS)
        self.wait(lambda rows: rows)
        self.began = time.time()

    def wait(self, ready):
        deadline = time.time() + 10   # nvidia-smi may hold back a few seconds of output
        while self.sampler.fields and not ready(self.sampler.rows) and time.time() < deadline:
            time.sleep(0.05)

    def rows(self):
        return list(self.sampler.rows)

    def limit_ok(self, enforced):
        if not positive(enforced):
            return False
        delta = enforced - self.required_w
        return (abs(delta) if self.exact else delta) <= POWER_TOLERANCE_W

    def check_snapshot(self, where, enforced):
        if self.required_w is not None and not self.limit_ok(enforced):
            self.bad_snaps.append(f"{where}: invalid enforced limit {enforced} W (required {self.required_w:g} W)")

    def check_now(self, where):
        """One direct query. The samples can arrive late, this does not."""
        snap = self.physics.capture_telemetry(self.device) or {}
        self.check_snapshot(where, snap.get("enforced_power_limit_w") if snap.get("ok", True) else None)
        return snap

    def void_reasons(self):
        """Why the samples so far do not show a card held at the required limit."""
        if self.required_w is None:
            return []
        out, rows = list(self.bad_snaps), self.rows()
        if not rows:
            return [*out, "nvidia-smi gave no samples"]
        bad = [s.get("enforced_power_limit_w") for _, s in rows if not self.limit_ok(s.get("enforced_power_limit_w"))]
        if bad:
            out.append(f"{len(bad)} of {len(rows)} samples have invalid enforced limits, first {bad[0]} W (required {self.required_w:g} W)")
        times = [t for t, _ in rows]
        if (not all(map(positive, times)) or times[0] > self.began
                or (self.ended is not None and times[-1] < self.ended)):
            out.append("nvidia-smi samples do not cover the run")
        elif any(not 0 < b - a <= self.MAX_GAP_S for a, b in zip(times, times[1:])):
            out.append(f"nvidia-smi timestamps out of order or more than {self.MAX_GAP_S:g} s apart")
        return out

    def stop(self):
        self.ended = time.time()
        self.wait(lambda rows: rows and rows[-1][0] >= self.ended)
        self.sampler.stop()

    def summary(self, begin, end):
        rows = [s for t, s in self.rows() if begin <= t <= end]
        out = {"seconds": round(end - begin, 1), "samples": len(rows)}
        if not rows:
            return out

        def stat(key, name, *fns):
            vals = [v for s in rows if type(v := s.get(key)) in (int, float) and math.isfinite(v)]
            for fn in fns if vals else ():
                out[f"{fn.__name__.replace('fmean', 'mean')}_{name}"] = round(fn(vals), 1)

        stat("power_instant_w", "power_instant_w", statistics.fmean, max)
        stat("power_w", "power_averaged_w", statistics.fmean, max)
        stat("enforced_power_limit_w", "enforced_limit_w", min, max)
        stat("clock_mhz", "sm_mhz", statistics.fmean, min, max)
        stat("mem_clock_mhz", "mem_mhz", min, max)
        stat("temp_c", "temp_c", max)
        stat("util_pct", "util_pct", statistics.fmean)
        events = [s["event_reasons"] for s in rows if isinstance(s.get("event_reasons"), int)]
        for name, bit in self.physics.EVENT_BITS.items() if events else ():
            out[f"pct_{name}"] = round(100 * sum(bool(e & bit) for e in events) / len(events), 1)
        return out

    def report(self):
        return {name: self.summary(*w) for name, w in self.windows.items()}

    def write_csv(self, path):
        rows = self.rows()
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            keys = list(self.physics.TELEMETRY_FIELDS)
            w.writerow(["unix_time", *keys])
            w.writerows([f"{t:.3f}", *(s.get(k) for k in keys)] for t, s in rows)


# ---------------------------------------------------------------- HyperQwen's scoring, unchanged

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
import os, resource, sys

def run():
    fd, seconds = map(int, sys.argv[1:])
    sys.argv[:] = ["answer"]
    os.set_inheritable(fd, False)
    for what, limit in ((resource.RLIMIT_AS, 4 << 30), (resource.RLIMIT_CPU, seconds),
                        (resource.RLIMIT_FSIZE, 64 << 20)):
        hard = resource.getrlimit(what)[1]
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        try:
            resource.setrlimit(what, (limit, limit))
        except (OSError, ValueError):
            os.write(fd, b"rlimit unavailable")
            raise
    write, close = os.write, os.close
    nonce = sys.stdin.buffer.read(32)
    program = sys.stdin.buffer.read().decode("utf-8")
    exec(compile(program, "answer", "exec"), {})
    write(fd, nonce)
    close(fd)

run()
"""


def he_run(prog, timeout=HE_TIMEOUT):
    """Require normal test completion and a clean exit. Only a disposable container isolates untrusted code."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("HE_TIMEOUT must be finite and positive")
    nonce = secrets.token_bytes(32)
    with tempfile.TemporaryDirectory(prefix="he_") as d, tempfile.TemporaryFile() as output:
        reader, writer = os.pipe()
        with os.fdopen(reader, "rb", buffering=0) as verdict, os.fdopen(writer, "wb", buffering=0) as sender:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", HE_RUNNER, str(writer), str(math.ceil(timeout))],
                cwd=d, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT, pass_fds=(writer,),
                env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"}, start_new_session=True)
            sender.close()
            try:
                proc.communicate(nonce + prog.encode("utf-8"), timeout=timeout)
            except subprocess.TimeoutExpired:
                return False, "Timeout"
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                proc.stdin.close()
                proc.wait()
            os.set_blocking(reader, False)  # a descendant could still hold a descriptor
            receipt = verdict.read(len(nonce) + 1)
            if proc.returncode and receipt == b"rlimit unavailable":
                raise RuntimeError("HumanEval needs working resource limits in a disposable Linux container")
            if proc.returncode == 0 and receipt == nonce:
                return True, ""
        output.seek(max(os.fstat(output.fileno()).st_size - 2000, 0))
        tail = output.read(2000).decode("utf-8", "replace").strip().splitlines()
        reason = f"exit code {proc.returncode}" if proc.returncode else "missing or invalid verdict"
        return False, (tail[-1] if tail else reason)[:200]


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
    except ValueError:
        return s.strip()


def suite_rows(suite):
    if suite == "humaneval":
        with gzip.open(HQ_DIR / "HumanEval.jsonl.gz", "rt") as f:
            return [json.loads(x) for x in f if x.strip()][:164]
    import pyarrow.parquet as pq
    t = pq.read_table(HQ_DIR / "gsm8k_test.parquet")
    return [{"question": q, "answer": a} for q, a in zip(t.column("question").to_pylist()[:200], t.column("answer").to_pylist()[:200])]


def suite_prompt(tok, suite, row):
    if suite == "humaneval":   # the answer starts inside an opened code block
        return format_prompt(tok, "Complete the following Python function. Output ONLY valid Python code "
                                  "(either the full function or its body) inside a ```python code block, with no explanations.\n\n"
                                  f"```python\n{row['prompt']}```") + encode_plain(tok, "```python\n")
    return format_prompt(tok, "Solve the following grade-school math problem concisely step by step. "
                              "End your response with the final numeric answer on the last line in the exact format: "
                              f"#### <number>\n\nProblem: {row['question']}")


def suite_score(suite, details, rows):
    """Set ok and err on every saved answer. Returns how many are right."""
    for x in details:
        r = rows[x["i"]]
        if suite == "humaneval":
            x["ok"], x["err"] = he_run(he_program(r["prompt"], x["text"], r["test"], r["entry_point"]))
        else:
            got, gold = norm_num(gsm_number(x["text"])), norm_num(gsm_number(r["answer"]))
            x["ok"], x["err"] = got is not None and got == gold, f"{got} / {gold}"
    return sum(x["ok"] for x in details)


def suite_summary(suite, details, right):
    """HyperQwen's summary line, with its definitions of steps and al."""
    n, total = len(details), lambda key: sum(x[key] for x in details)
    tokens, steps, decode_s = total("tokens"), total("steps"), total("decode_s")
    rates = [x["decode_tps"] for x in details if x["decode_tps"] > 0] or [0.0]
    return {"suite": suite, **({"sandbox": "process_rlimit_only"} if suite == "humaneval" else {}),
            "n": n, "right": right, "pct": round(100.0 * right / n, 2),
            "mean_of_rates": round(sum(rates) / len(rates), 1), "peak_rate": round(max(rates), 1),
            "pooled_decode_tps": round((tokens - total("first_tokens")) / max(decode_s, 1e-9), 1),
            "pooled_whole_tps": round(tokens / max(total("whole_s"), 1e-9), 1),
            "al": round(tokens / steps, 3), "mean_al": round(total("al") / n, 3),
            "step_ms": round(decode_s * 1e3 / max(steps - n, 1), 2), "tokens": int(tokens),
            "mean_tokens": round(tokens / n, 1), "wall_s": round(total("whole_s"), 1)}


def rescore(path, suite, out):
    saved = json.loads(Path(path).read_text())
    details = saved["details"]
    suite = suite or saved.get("summary", {}).get("suite")
    if suite not in ("humaneval", "gsm8k"):
        sys.exit(f"{path} does not say which suite it is: pass --suite humaneval or --suite gsm8k")
    before = {x["i"]: x.get("ok") for x in details}
    right = suite_score(suite, details, suite_rows(suite))
    summary = {**saved.get("summary", {}), **suite_summary(suite, details, right)}
    print(f"{suite}: {right}/{len(details)} ({summary['pct']}%)")
    for x in details:
        changed = before[x["i"]] is not None and before[x["i"]] != x["ok"]
        if changed or not x["ok"]:
            print(f"  {x['i']:3d} {'right' if x['ok'] else 'WRONG'}{' (changed)' if changed else ''}: {x['err']}")
    if out:
        write_json(out, {"summary": summary, "details": details}, indent=None)


# ---------------------------------------------------------------- prompts and data

def load_var(name, var):
    """A literal from one of HyperQwen's scripts, without running the script."""
    for node in ast.parse((HQ_DIR / name).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{var} not found in {HQ_DIR / name}")


def qa_cases():
    """The 65 questions of HyperQwen's qa_eval.py."""
    rnd, q = random.Random(7), []
    for _ in range(25):
        h1, m1 = rnd.randint(6, 15), rnd.choice([5, 10, 20, 35, 40, 55])
        dh, dm = rnd.randint(1, 5), rnd.choice([15, 25, 45, 50])
        t2 = h1 * 60 + m1 + dh * 60 + dm
        q.append((f"A train leaves at {h1:02d}:{m1:02d} and arrives at {t2//60:02d}:{t2%60:02d}. How many minutes is the trip? Answer with just the number.", str(dh * 60 + dm)))
    for _ in range(25):
        a, b = rnd.randint(12, 99), rnd.randint(12, 99)
        q.append((f"What is {a}*{b}? Answer with just the number.", str(a * b)))
    for _ in range(15):
        n = rnd.randint(3, 9); w = rnd.choice(["apples", "books", "coins"]); g = rnd.randint(2, 6)
        q.append((f"Anna has {n*g} {w} and shares them equally among {g} friends. How many does each friend get? Answer with just the number.", str(n)))
    return q


def copy_task(task, lines_n=220):
    """(prompt, the file the model should send back, its language), as in HyperQwen's copy_bench.py."""
    if task.startswith("json:"):
        rnd, lang = random.Random(1), "json"
        first = "Anna Bo Carl Dina Emil Freja Gorm Hanne Ivan Jette Karl Lone Mads Nina Otto Pia".split()
        city = "Aarhus Odense Aalborg Esbjerg Randers Kolding Horsens Vejle Roskilde Herning".split()
        tag = "admin editor viewer billing support beta".split()
        rec = [{"id": 1000 + i, "name": rnd.choice(first), "age": rnd.randint(19, 67), "city": rnd.choice(city),
                "active": rnd.random() < 0.8, "tags": rnd.sample(tag, rnd.randint(1, 3))} for i in range(int(task[5:]))]
        src = json.dumps(rec, indent=2) + "\n"
        for r in rec:
            r["active"] = r["active"] and r["age"] <= 40
        want = json.dumps(rec, indent=2) + "\n"
        ask = 'Set "active" to false in every record whose "age" is over 40, and change nothing else.'
    else:
        src = "\n".join((HQ_DIR / "suites.py").read_text(encoding="utf-8").split("\n")[:lines_n]).rstrip() + "\n"
        lang = "python"
        if task.startswith("rename:"):
            _, old, new = task.split(":")
            want = re.sub(r"\b" + re.escape(old) + r"\b", new, src)
            ask = f"Rename the identifier `{old}` to `{new}` everywhere it is used, and change nothing else."
        elif task == "insert":
            body = src.rstrip().split("\n")
            defs = [i for i, line in enumerate(body) if line.lstrip().startswith(("def ", "class ")) and body.count(line) == 1]
            at = min(defs or [i for i, line in enumerate(body) if line.strip() and body.count(line) == 1],
                     key=lambda i: abs(i - len(body) // 2))
            indent = body[at][: len(body[at]) - len(body[at].lstrip())]
            want = "\n".join(body[:at] + [indent + "# TODO: review"] + body[at:]) + "\n"
            ask = (f"Insert the comment line `# TODO: review` directly above the line `{body[at].strip()}`, with "
                   "that line's indentation, and change nothing else.")
        elif task == "repeat":
            want, ask = src, "Repeat this file exactly as it is."
        else:
            raise ValueError(task)
    tail = f" Reply with the complete file in one ```{lang} block, no explanation."
    return f"Here is a file:\n\n```{lang}\n{src}```\n\n" + ask + tail, want, lang


def compare_copy(tok, ids, want, lang):
    """How an answer differs from the file asked for: by tokens, and by lines with extra and missing ones counted."""
    got_ids = strip_terminal_stop(ids)
    want_ids = encode_plain(tok, f"```{lang}\n{want}```")
    text = answer_text(tok, ids)
    m = re.search(r"```" + lang + r"\n(.*?)```\s*$", text, re.S) or re.search(r"```\w*\n(.*?)```", text, re.S)
    got, w = (m.group(1) if m else text).rstrip().split("\n"), want.rstrip().split("\n")
    ops = [o for o in difflib.SequenceMatcher(None, w, got, autojunk=False).get_opcodes() if o[0] != "equal"]
    tokens_exact = got_ids == want_ids
    res = {"exact": tokens_exact, "tokens_exact": tokens_exact, "first_diff_token": first_diff(want_ids, got_ids), "lines_exact": got == w,
           "lines_differ": sum(max(o[2] - o[1], o[4] - o[3]) for o in ops), "lines_total": len(w), "lines_got": len(got),
           "closed_block": m is not None, "only_the_block": m is not None and m.span() == (0, len(text.rstrip()))}
    if ops:
        _, a, _, b, _ = ops[0]
        res["first_diff_line"] = {"line": a + 1, "got": got[b][:80] if b < len(got) else None, "want": w[a][:80] if a < len(w) else None}
    return res


def repeat_prompts():
    """The prompts of HyperQwen's repeat_check.py. "select" is past 2,048 tokens, where the sparse attention selects blocks."""
    doc = [f"Section {i}: the {w} subsystem keeps {i * 7 % 13 + 2} queues and reports status code {i * 31 % 97}."
           for i, w in enumerate(("ingest", "routing", "billing", "audit", "cache", "scheduler", "telemetry") * 8)]
    ask = "\n\nUsing only the text above, how many queues does the billing subsystem keep in Section 2? Answer in one sentence."
    return {"short": "Hi",
            "mid": "List three facts about the river Rhine, one sentence each, and then name the country where it rises.",
            "qa": "A train leaves at 15:05 and arrives at 20:55. How many minutes is the trip? Answer with just the number.",
            "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
            "long": "\n".join(doc[:21]) + ask,
            "two-chunk": "\n".join(doc) + ask,
            "select": "\n".join(s.replace("Section", f"Part {k}, section") for k in range(2) for s in doc)
                      + ask.replace("Section 2", "Part 1, section 2")}


def full_head_step(eng, prefix):
    """Top five after this prefix, in the full head's greedy order."""
    total, top = eng.eval_nll(prefix)
    if (not math.isfinite(total) or len(top) != 5 or len(dict(top)) != 5
            or any(not 0 <= token < VOCAB_SIZE or not math.isfinite(lp) for token, lp in top)
            or any(a[1] < b[1] for a, b in zip(top, top[1:]))):
        raise ValueError(f"invalid full-head evidence after {len(prefix)} tokens: {top}")
    return {"id": top[0][0], "top5": top, "nll_sum": total}


def step_bits(step):
    """Use the ABI's double NLL and five int32/float32 pairs, including the sign of zero."""
    return struct.pack("<d" + "if" * 5, step["nll_sum"], *(v for pair in step["top5"] for v in pair))


def full_head_trajectory(eng, ids, steps):
    prefix, path = list(ids), []
    for _ in range(steps):
        step = full_head_step(eng, prefix)
        path.append(step)
        if step["id"] in EOS_IDS:
            break
        prefix.append(step["id"])
    return path


def compare_full_head(path, answer):
    """Only the first disagreement has a common prefix and a meaningful logprob gap."""
    ids = [step["id"] for step in path]
    at = first_diff(ids, answer[:len(ids)])
    if at is None:
        return {"first_diff": None, "compared_steps": len(ids), "passed": True}
    top = dict(path[at]["top5"])
    token = answer[at] if at < len(answer) else None
    gap = top[ids[at]] - top[token] if token in top else None
    tie = gap is not None and gap <= TIE
    return {"first_diff": at, "compared_steps": at + 1, "full_head_id": ids[at], "text_id": token,
            "gap": gap, "tie": tie, "passed": tie}


def b1_weight_bytes(manifest):
    """Bytes of weights that decoding one token reads: every layer and the LM-head screen, with 8 of the 256 experts."""
    total = 0.0
    for name, e in manifest["entries"].items():
        if name.startswith(("embed.", "mtp.", "df.")) or name == "lm_head.lo4":   # single rows, or drafters
            continue
        total += e["nbytes"] * (8 / 256 if re.search(r"\.moe\.w(13|2)_", name) else 1)
    return total


def write_json(path, obj, indent=2):
    """Replace the file in one step, so that an interrupted run leaves the last complete one."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.write("\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- the phases

class Bench:
    def __init__(self, args, physics):
        self.args, self.physics, self.quick = args, physics, args.quick
        self.out, self.stem = Path(args.out), str(Path(args.out).with_suffix(""))
        self.tok = self.eng = None
        self.loaded = False
        self.details = {}
        self.began = time.time()
        self.tel = Telemetry(physics, args.device, args.require_power_limit, args.exact_power_limit)
        self.res = {"complete": False, "phases_completed": [], "success": False,
                    "valid": None, "void_reasons": [], "failures": [], "warnings": [],
                    "config": {"quick": self.quick, "max_seq": args.max_seq, "phases": args.phases, "modes": MODES,
                               "suite_modes": args.suite_modes, "required_power_limit_w": args.require_power_limit,
                               "exact_power_limit": args.exact_power_limit, "soak_ms": args.soak_ms}}
        self.probe_verified = False
        self.probe_void = []

    # -- bookkeeping

    def warn(self, text):
        self.res["warnings"].append(text)
        print(f"WARNING: {text}", file=sys.stderr, flush=True)

    def fail(self, text):
        self.res["failures"].append(text)
        print(f"FAILED: {text}", file=sys.stderr, flush=True)

    def section(self, *keys):
        d = self.res
        for k in keys:
            d = d.setdefault(k, {})
        return d

    def keep(self, phase, measured, **tags):
        """Move a run's answer to the details file."""
        ids = measured.pop("ids")
        self.details.setdefault(phase, []).append({**tags, **measured, "ids": ids, "text": answer_text(self.tok, ids)})

    def void_reasons(self):
        return self.probe_void + self.tel.void_reasons()

    def save(self):
        self.res["void_reasons"] = self.void_reasons()
        if self.args.require_power_limit is not None and not self.probe_verified and not self.probe_void:
            self.res["void_reasons"].append("missing verified hardware probe")
        # None: nobody asked for a power limit, so nothing was checked
        self.res["valid"] = None if self.args.require_power_limit is None else not self.res["void_reasons"]
        self.res["success"] = bool(self.res["complete"] and self.res["valid"] and not self.res["failures"])
        self.res["telemetry"] = self.tel.report()
        self.res["total_wall_s"] = round(time.time() - self.began, 1)
        write_json(self.out, self.res)
        self.tel.write_csv(self.stem + "_telemetry.csv")
        if self.details:
            write_json(self.stem + "_details.json", self.details, indent=None)

    def phase(self, name, fn, *a):
        """Record completion independently of telemetry and benchmark pass/fail checks."""
        print(f"\n=== {name} ===", flush=True)
        begin = time.time()
        try:
            fn(*a)
        except Exception as e:
            traceback.print_exc()
            self.fail(f"{name}: {type(e).__name__}: {e}")
            if name == "probe" and self.args.require_power_limit is not None:
                self.probe_void.append(f"hardware probe failed: {e}")
            return False
        else:
            if name in self.args.phases:
                self.res["phases_completed"].append(name)
        finally:
            self.tel.windows[name] = (begin, time.time())
            self.tel.check_now(f"after {name}")
            self.save()
        return not self.void_reasons()

    def chat(self, text, think=False):
        return format_prompt(self.tok, text, thinking=think)

    def best_of(self, phase, ids, max_new, mode, runs, **tags):
        """One warm-up, then timed runs. Every timing stays with its own answer."""
        measure(self.eng, ids, max_new, mode)
        got = [measure(self.eng, ids, max_new, mode) for _ in range(runs)]
        answers = [r["ids"] for r in got]
        rates = [r["decode_tps"] for r in got]
        best = rates.index(max(rates))
        for i, r in enumerate(got):
            self.keep(phase, r, run=i, **tags)
        row = {"best_tps": round(rates[best], 1), "median_tps": round(statistics.median(rates), 1), "best_run": best,
               "best": pooled([got[best]]), "all_runs": pooled(got), "run_tps": [round(x, 1) for x in rates],
               "prefill_ms": round(statistics.median(r["prefill_ms"] for r in got), 2), "finish": got[best]["finish"],
               "distinct_answers": len({tuple(a) for a in answers}), "sample": answer_text(self.tok, answers[best][:48])}
        if row["distinct_answers"] > 1:
            self.fail(f"{phase} {tags} {mode}: {row['distinct_answers']} different answers in {runs} identical greedy runs")
        return row, answers

    # -- hardware

    def probe(self):
        hw = self.section("hardware")
        ident = self.physics.gpu_identity(self.args.device)
        hw.update({k: ident.get(k) for k in ("name", "driver", "compute_cap", "uuid")})
        if not os.environ.get("AASM_RUN_BIN"):
            from anything_assembly import bare_metal
            built = bare_metal.ensure_runner()
            if not built["ok"]:
                raise RuntimeError(f"no aasm_run: {built['reason']}")
            os.environ["AASM_RUN_BIN"] = os.fspath(built["aasm_run"])
        rep = self.physics.probe_gpu(self.args.device, soak_ms=self.args.soak_ms)
        if rep.get("ok") is not True or not isinstance(rep.get("measured"), dict):
            raise RuntimeError(rep.get("error") or rep.get("stderr") or "the probe measured nothing")
        device = gpu_uuid(rep.get("uuid"))
        after = self.physics.gpu_identity(self.args.device)
        actual = rep.get("soak_ms")
        power = rep.get("power") or {}
        if "power" in rep:
            self.tel.check_snapshot("probe", power.get("enforced_w"))
        power = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in power.items()}
        m = rep["measured"]
        keys = ("dram_bw_gb_s", "tensor_f16_f32_tflops", "tensor_f16_f16_tflops", "tensor_i8_i32_tops", "fp32_to_fp16_ratio")
        hw["measured"] = {k: m[k] if positive(m.get(k)) else None for k in keys}
        hw["probe"] = {"uuid": device, "soak_ms": actual if positive(actual) else None, "power": power}
        print("  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, (int, float)) else f"{k}=?" for k, v in hw["measured"].items()))
        ratio = m.get("fp32_to_fp16_ratio")
        if not device or device != gpu_uuid(ident.get("uuid")) or device != gpu_uuid(after.get("uuid")):
            why = "CUDA probe UUID missing or different from the GPU sampled by nvidia-smi"
        elif not positive(actual) or actual < self.args.soak_ms:
            why = f"probe reported {actual} ms of soak, need at least {self.args.soak_ms} ms"
        elif not positive(ratio):
            why = "the FP32/FP16 tensor rate ratio could not be measured, so the card is not known to be stock"
        elif ratio > MAX_UNLOCK_RATIO:
            why = (f"FP32 accumulation runs at {ratio:.2f} of the FP16 rate. A stock GeForce card is near 0.5, so this one looks "
                   "unlocked (gpu-unlock) and its numbers do not compare with a stock card")
        else:
            self.probe_verified = True
            return
        self.warn(why)
        if self.args.require_power_limit is not None:
            self.probe_void.append(why)

    def load(self):
        self.tok = load_tokenizer()
        self.eng = SpecEngine(max_seq=self.args.max_seq)
        manifest = load_manifest()
        cfg = self.res["config"]
        cfg["arena_sha256"] = manifest.get("arena_sha256")
        if self.eng.has("q4s_check_vram_free_mb"):
            cfg["vram_free_mib_after_load"] = round(self.eng.vram_free_mb())
        hw = self.section("hardware")
        hw["b1_weight_mb"] = round(b1_weight_bytes(manifest) / 1e6, 1)
        bw = (hw.get("measured") or {}).get("dram_bw_gb_s")
        if bw:
            hw["b1_dram_sol_ms"] = round(hw["b1_weight_mb"] / bw, 3)
        else:
            self.warn("no measured DRAM bandwidth (run the probe phase): no speed-of-light figures")
        # Without its weights the engine turns mode 3 into plain lookup and says nothing
        if self.eng.has("q4s_bench_dflash_ms") and self.eng.lib.q4s_bench_dflash_ms(self.eng.ptr, 64, 1) < 0:
            raise RuntimeError("the engine has no DFlash2 drafter loaded: pack the arena with it")
        for mode in MODES:   # the engine records a CUDA graph the first time it meets a batch size
            for text in ("Hello, count to five.", "Write the numbers from 1 to 60, separated by commas. Then write the same line twice more."):
                measure(self.eng, self.chat(text), 256, mode)
        self.loaded = True

    def microbench(self):
        missing = [n for n in ("q4s_bench_verify_ms", "q4s_bench_dflash_ms") if not self.eng.has(n)]
        if missing:
            raise RuntimeError(f"the library does not export {', '.join(missing)}")
        res, lib = self.section("microbench"), self.eng.lib

        def timed(name, what, ms):
            if ms < 0:
                raise RuntimeError(f"{name} refused {what}")
            self.section("microbench", name)[str(what)] = round(ms, 3)

        for m in (1, 8, 128) if self.quick else (1, 2, 4, 6, 8, 16, 32, 64, 128):
            timed("verify_ms", m, float(lib.q4s_bench_verify_ms(self.eng.ptr, int32s([100 + i * 7 for i in range(m)]), m, 15)))
        for n in (64, 2040) if self.quick else (64, 256, 512, 1024, 2040):
            timed("dflash_draft_ms", n, float(lib.q4s_bench_dflash_ms(self.eng.ptr, n, 30)))
        for name, row in res.items():
            print(f"  {name}: " + "  ".join(f"{k}:{v}" for k, v in row.items()))

    # -- speed

    def base_b1(self):
        res = self.section("base_b1")
        rows = res["prompts"] = {}
        for name, prompt in load_var("board.py", "BOARD")[:3]:
            rows[name], _ = self.best_of("base_b1", self.chat(prompt), 256, "base", 1 if self.quick else 3, prompt=name)
            print(f"  {name:6s} {show(rows[name]['all_runs'])}", flush=True)
        ms = statistics.fmean(1000 / r["median_tps"] for r in rows.values())
        res.update(ms_per_token=round(ms, 3), decode_tps=round(1000 / ms, 1))
        sol = self.res["hardware"].get("b1_dram_sol_ms")
        res["dram_sol_pct"] = round(100 * sol / ms, 1) if sol else None
        print(f"  mean   {res['decode_tps']:7.1f} tok/s  {ms:.3f} ms/token  {res['dram_sol_pct']}% of the DRAM limit")

    def prefill_text(self, n):
        if self.args.text:
            text, name = Path(self.args.text).read_text(encoding="utf-8"), Path(self.args.text).name
        else:
            text, name = "\n\n".join(r["prompt"] + r["canonical_solution"] for r in suite_rows("humaneval")), "HumanEval prompts and solutions"
        ids = encode_plain(self.tok, text)
        if len(ids) < n:
            raise ValueError(f"{name} has {len(ids)} tokens, the prefill test needs {n}: pass a longer file with --text")
        return ids[:n], name

    def prefill(self, n):
        res = self.section("prefill", str(n))
        real, res["text"] = self.prefill_text(n)
        warm, reps = (1, 2) if self.quick else (2, 5)
        cases = [(m, "real", real) for m in (("base",) if self.quick else MODES)]
        cases.append(("base", "synthetic", [100 + i % 5000 for i in range(n)]))
        for mode, kind, ids in cases:
            wall, gpu, first = [], [], set()
            for i in range(warm + reps):
                r = measure(self.eng, ids, 1, mode)
                first.add(r["ids"][0])
                if i >= warm:
                    wall.append(r["prefill_ms"])
                    if self.eng.has("q4s_get_last_prefill_ms"):
                        gpu.append(self.eng.last_prefill_gpu_ms())
            row = res[f"{mode}_{kind}"] = {"wall_ms": spread(wall), "wall_tps": round(1000 * n / statistics.median(wall), 1)}
            if gpu and min(gpu) > 0:
                row.update(gpu_ms=spread(gpu), gpu_tps=round(1000 * n / statistics.median(gpu), 1))
            else:
                row["gpu_ms"] = None
            if len(first) > 1:
                self.fail(f"prefill {n} {mode} {kind}: {len(first)} different first tokens for one prompt")
            g = row["gpu_ms"]
            print(f"  {mode:6s} {kind:9s} {row['wall_tps']:7.0f} tok/s  engine {row['wall_ms']['median']:.2f} ms (mean {row['wall_ms']['mean']:.2f} "
                  f"± {row['wall_ms']['std']:.2f}, {row['wall_ms']['min']:.2f}-{row['wall_ms']['max']:.2f})  "
                  + (f"GPU {g['median']:.2f} ms ({g['min']:.2f}-{g['max']:.2f})" if g else "GPU time not reported by this library"), flush=True)

    def al_eval(self):
        for mode in ("mtp", "dflash"):
            for cat, prompts in load_var("al_eval.py", "CATS").items():
                measure(self.eng, self.chat(prompts[0]), 400, mode)   # warm-up
                runs = [measure(self.eng, self.chat(p), 400, mode) for p in (prompts[:1] if self.quick else prompts)]
                for i, r in enumerate(runs):
                    self.keep("al_eval", r, category=cat, prompt=i)
                row = self.section("al_eval", mode)[cat] = pooled(runs)
                print(f"  {mode:6s} {cat:6s} {show(row)}  whole calls {row['whole_tps']} tok/s", flush=True)

    def board(self):
        for think in (False, True):
            label = "thinking" if think else "non_thinking"
            for name, prompt in load_var("board.py", "BOARD"):
                ids, answers = self.chat(prompt, think), {}
                for mode in MODES:
                    row, got = self.best_of("board", ids, 256, mode, 1 if self.quick else 3, prompt=name, think=think)
                    self.section("board", label, mode)[name] = row
                    answers[mode] = got[0]
                    print(f"  {label:12s} {name:5s} {mode:6s} best {show(row['best'])}  median {row['median_tps']:7.1f} tok/s", flush=True)
                self.note_parity(f"board/{label}/{name}", answers)

    def note_parity(self, name, answers):
        row = self.section("greedy_parity")[name] = parity(answers)
        print("  " + name + ": " + ", ".join(f"{k} {'same' if v['same'] else 'part at token ' + str(v['first_diff'])}" for k, v in row.items()), flush=True)

    def copy(self):
        for task in ("rename:text:output_text", "json:40") if self.quick else COPY_TASKS:
            prompt, want, lang = copy_task(task)
            ids, answers = self.chat(prompt), {}
            for mode in ("mtp", "dflash"):
                row, got = self.best_of("copy", ids, 4096, mode, 1 if self.quick else 2, task=task)
                row["match"] = [compare_copy(self.tok, a, want, lang) for a in got]
                self.section("copy_bench", task)[mode] = row
                answers[mode] = got[0]
                m = row["match"][row["best_run"]]
                verdict = "exact" if m["tokens_exact"] else f"first token mismatch at {m['first_diff_token']}"
                verdict += f"  lines_exact={m['lines_exact']}"
                if not m["lines_exact"]:
                    verdict += f"  {m['lines_differ']} of {m['lines_total']} lines differ, first {m['first_diff_line']}"
                print(f"  {task:24s} {mode:6s} best {show(row['best'])}  {row['best']['tokens']} tokens  {verdict}", flush=True)
            self.note_parity(f"copy/{task}", answers)

    # -- accuracy

    def qa_eval(self):
        cases = qa_cases()[::5] if self.quick else qa_cases()
        answers = {}
        for mode in MODES:
            runs = [measure(self.eng, self.chat(q), 40, mode) for q, _ in cases]
            answers[mode] = [r["ids"] for r in runs]
            wrong = []
            for (q, want), r in zip(cases, runs):
                nums = re.findall(r"-?\d+", answer_text(self.tok, r["ids"]).replace(",", ""))
                if not nums or nums[-1] != want:
                    wrong.append({"question": q, "want": want, "got": answer_text(self.tok, r["ids"])})
                self.keep("qa_eval", r, question=q, want=want)
            row = self.section("qa_eval")[mode] = {"right": len(cases) - len(wrong), "total": len(cases), "wrong": wrong, **pooled(runs)}
            print(f"  {mode:6s} {row['right']}/{row['total']}  {show(row)}", flush=True)
        self.section("qa_eval")["answers_that_differ"] = {
            f"{a}_vs_{b}": sum(x != y for x, y in zip(answers[a], answers[b])) for a, b in (("base", "mtp"), ("base", "dflash"), ("mtp", "dflash"))}
        print(f"  answers that differ: {self.res['qa_eval']['answers_that_differ']}")

    def suite(self, suite):
        rows = suite_rows(suite)
        todo = rows[: self.args.limit or (20 if self.quick else len(rows))]
        for mode in self.args.suite_modes:
            path, runs, details = f"{self.stem}_{suite}_{mode}.json", [], []
            measure(self.eng, suite_prompt(self.tok, suite, rows[0]), 64, mode)
            for i, r in enumerate(todo):
                run = measure(self.eng, suite_prompt(self.tok, suite, r), 512, mode)
                runs.append(run)
                steps = run["verify_steps"] + 1   # HyperQwen counts the prefill as a step
                details.append({"i": i, **{k: run[k] for k in ("prompt_tokens", "tokens", "first_tokens", "accepted", "verify_steps", "decode_s",
                                                               "after_first_s", "whole_s", "decode_tps", "wall_decode_tps", "finish", "ids")},
                                "steps": steps, "first_ms": run["prefill_ms"], "al": run["tokens"] / steps, "text": answer_text(self.tok, run["ids"])})
                if (i + 1) % 40 == 0:
                    print(f"  {mode} {i + 1}/{len(todo)}: {show(pooled(runs))}", flush=True)
            write_json(path, {"details": details}, indent=None)   # the answers are safe before anything is scored
            summary = suite_summary(suite, details, suite_score(suite, details, rows))
            write_json(path, {"summary": summary, "details": details}, indent=None)
            self.section(f"{suite}_{len(rows)}")[mode] = {
                **summary, "answers": Path(path).name, "cut_at_512_tokens": sum(x["finish"] == "length" for x in details),
                "pooled": pooled(runs), "wrong": [{"i": x["i"], "err": x["err"]} for x in details if not x["ok"]]}
            print(f"  {mode}: {summary['right']}/{summary['n']} ({summary['pct']}%)  mean of rates {summary['mean_of_rates']} tok/s  {show(pooled(runs))}", flush=True)

    def nll(self):
        res = self.section("nll")
        as_configured = int(os.environ.get("AASM_PREFILL_FP32") or 0)
        variants = {"fp32": 1, "fp16": 0} if self.args.ab_fp32 else {"default": None}
        if self.args.ab_fp32 and not self.eng.has("q4s_set_options"):
            raise RuntimeError("--ab-fp32 needs a library with q4s_set_options")
        texts = [(Path(p).name, encode_plain(self.tok, Path(p).read_text(encoding="utf-8"))) for p in self.args.nll_files]
        try:
            for win in self.args.win:
                windows = [(name, at, ids[at:at + win]) for name, ids in texts for at in range(0, len(ids), win)]
                windows = [w for w in windows if len(w[2]) >= 2]   # the first token of a window has no prediction
                count = sum(len(w[2]) - 1 for w in windows)
                if not count:
                    raise ValueError("the --nll-files hold fewer than 2 tokens")
                row = res[f"win_{win}"] = {"tokens": count, "windows": len(windows), "files": len(texts)}
                sums = {}
                for label, fp32 in variants.items():
                    if fp32 is not None:
                        self.eng.set_options(prefill_fp32=fp32, use_fp32_gdn_state=-1, use_sparse_qsa=-1, profile_phases=-1)
                    sums[label] = [self.eng.eval_nll(w[2])[0] for w in windows]
                    row[f"nll_{label}"] = round(math.fsum(sums[label]) / count, 6)
                    print(f"  window {win}: {row[f'nll_{label}']:.6f} nats/token ({label}) over {count} tokens", flush=True)
                row["per_window"] = [{"file": name, "at": at, "tokens": len(ids) - 1, **{k: round(v[i] / (len(ids) - 1), 6) for k, v in sums.items()}}
                                     for i, (name, at, ids) in enumerate(windows)]
                if self.args.ab_fp32:
                    delta = (math.fsum(sums["fp16"]) - math.fsum(sums["fp32"])) / count
                    row.update(delta_fp16_minus_fp32=round(delta, 7), within_target=delta <= NLL_TARGET)
                    print(f"  window {win}: FP16 accumulation costs {delta:+.6f} nats/token (target at most {NLL_TARGET})")
                    if sums["fp16"] == sums["fp32"]:
                        self.fail(f"nll window {win}: FP32 and FP16 sums are bit-identical, so the switch had no effect and this is no comparison")
                    elif delta > NLL_TARGET:
                        self.fail(f"nll window {win}: FP16 accumulation costs {delta:+.6f} nats/token, above {NLL_TARGET}")
        finally:
            if self.args.ab_fp32:
                self.eng.set_options(prefill_fp32=as_configured, use_fp32_gdn_state=-1, use_sparse_qsa=-1, profile_phases=-1)

    def repeat_check(self):
        """Repeat the complete text answers and a bounded full-head path independently."""
        n, max_new, steps = 12, REPEAT_TOKENS, self.args.repeat_logprob_steps
        res = self.section("repeat_check")
        res.update(runs=n, max_new=max_new, logprob_steps=steps, tie_tolerance=TIE, passed=False, prompts={})
        logprobs = self.eng.has("q4s_prefill_eval_nll")
        if not logprobs:
            self.fail("repeat_check: the library has no q4s_prefill_eval_nll, so only token ids were compared")
        bad = 0
        for name, text in repeat_prompts().items():
            ids = self.chat(text)
            row = res["prompts"][name] = {"prompt_tokens": len(ids)}
            if name == "select" and len(ids) <= 2051:
                raise ValueError("the select prompt does not reach sparse attention")
            check_room(len(ids), max_new, self.args.max_seq, mode=1)
            answers = {}
            for mode in MODES:
                runs = [measure(self.eng, ids, max_new, mode)["ids"] for _ in range(n)]
                if any(not r or len(r) > max_new or (len(r) < max_new and r[-1] not in EOS_IDS)
                       or any(not 0 <= t < VOCAB_SIZE for t in r) or any(t in EOS_IDS for t in r[:-1]) for r in runs):
                    raise ValueError(f"{name}/{mode}: invalid or incomplete text-only answer")
                answers[mode] = runs[0]
                other = next((r for r in runs if r != runs[0]), None)
                row[mode] = {"ids": runs[0], "distinct": len({tuple(r) for r in runs}),
                             "first_diff": first_diff(runs[0], other) if other is not None else None}
                bad += row[mode]["distinct"] > 1
            row["parity"] = parity(answers)
            if logprobs:
                paths = [full_head_trajectory(self.eng, ids, steps) for _ in range(n)]
                signatures = [tuple(map(step_bits, path)) for path in paths]
                differences = [(first_diff(signatures[0], sig), i) for i, sig in enumerate(signatures, 1)
                               if sig != signatures[0]]
                at, trial = min(differences, default=(None, None))
                row["full_head"] = {"steps": paths[0], "distinct": len(set(signatures)),
                                    "first_diff": at, "divergent_run": trial}
                row["after_prompt"] = {**paths[0][0], "distinct": len({s[0] for s in signatures})}
                row["first_token_gap"] = compare_full_head(paths[0][:1], answers["base"]).get("gap", 0.0)
                bad += bool(differences)
                # Keep the original teacher-forced check over the entire base answer, beyond the greedy horizon.
                ends = [full_head_step(self.eng, ids + answers["base"]) for _ in range(n)]
                row["after_answer"] = {**ends[0], "distinct": len(set(map(step_bits, ends)))}
                bad += row["after_answer"]["distinct"] > 1
                for mode, answer in answers.items():
                    diff = row[mode]["vs_full_head"] = compare_full_head(paths[0], answer)
                    bad += not diff["passed"]
                    if diff["first_diff"] is not None:
                        label = "TIE" if diff["tie"] else "MISMATCH"
                        print(f"  {name}/{mode} {label} at token {diff['first_diff']}: full head "
                              f"{diff['full_head_id']}, text {diff['text_id']}, gap {diff['gap']}")
            print(f"  {name:9s} {len(ids):4d} tokens  distinct answers " + " ".join(f"{m}={row[m]['distinct']}" for m in MODES)
                  + (f"  distinct full-head paths {row['full_head']['distinct']}" if logprobs else ""), flush=True)
        res["passed"] = bad == 0 and logprobs
        if bad:
            self.fail(f"repeat_check: {bad} repeatability or full-head comparison failure(s)")

    def run(self):
        todo = list(self.args.phases)
        begin = time.time()
        steps = {"microbench": self.microbench, "base_b1": self.base_b1, "al_eval": self.al_eval, "board": self.board, "copy": self.copy,
                 "qa_eval": self.qa_eval, "nll": self.nll, "repeat_check": self.repeat_check}
        try:
            self.tel.check_now("start")
            good = not self.void_reasons()
            if good and "probe" in todo:
                good = self.phase("probe", self.probe)
            if good and todo != ["probe"]:
                good = self.phase("load", self.load) and self.loaded
            for name in todo if good else ():
                if name == "probe":
                    continue
                if name.startswith("prefill_"):
                    good = self.phase(name, self.prefill, int(name[8:]))
                elif name in ("humaneval", "gsm8k"):
                    good = self.phase(name, self.suite, name)
                else:
                    good = self.phase(name, steps[name])
                if not good:
                    break
            self.res["complete"] = self.res["phases_completed"] == todo
        finally:
            self.tel.windows["full_suite"] = (begin, time.time())
            self.tel.stop()
            if self.eng is not None:
                self.eng.close()
            for name, t in self.tel.report().items():
                hot = [f"{k[4:]} {t[k]}%" for k in ("pct_sw_thermal", "pct_hw_thermal", "pct_hw_slowdown") if t.get(k)]
                if hot and name != "full_suite":
                    self.warn(f"{name}: clocks were cut by {', '.join(hot)} of the samples")
            self.save()


# ---------------------------------------------------------------- command line

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phases", default="all", metavar="A,B",
                    help="probe, microbench, base_b1, prefill (or prefill_2048, ...), al_eval, board, copy, qa_eval, humaneval, gsm8k, nll, repeat_check; default: all")
    ap.add_argument("--quick", action="store_true", help="fewer prompts and repeats except for repeat_check")
    ap.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ, help="context of the engine (default %(default)s; 16904 adds prefill_16384)")
    ap.add_argument("--device", type=int, default=int(os.environ.get("AASM_CUDA_DEVICE") or os.environ.get("CUDA_DEVICE") or 0))
    ap.add_argument("--require-power-limit", type=float, metavar="W",
                    help="void the run if the enforced power limit is ever above W or cannot be read, or if the card looks unlocked")
    ap.add_argument("--exact-power-limit", action="store_true",
                    help="require every enforced limit within 0.5 W of --require-power-limit")
    ap.add_argument("--soak-ms", type=int, default=SOAK_MS, help="probe warmup in ms (350 to 60000)")
    ap.add_argument("--repeat-logprob-steps", type=int, default=16, help="full-head greedy steps per trial (1 to 48)")
    ap.add_argument("--suite-modes", default="dflash", metavar="A,B", help="modes for humaneval and gsm8k: base, mtp, dflash (default %(default)s)")
    ap.add_argument("--limit", type=int, metavar="N", help="only the first N problems of humaneval and gsm8k")
    ap.add_argument("--text", metavar="FILE", help="real text for the prefill tests (default: HumanEval's prompts and solutions)")
    ap.add_argument("--nll-files", nargs="+", default=[], metavar="FILE", help="texts for the nll phase")
    ap.add_argument("--win", type=int, nargs="+", default=[2048], metavar="N", help="window sizes of the nll phase in tokens (default 2048)")
    ap.add_argument("--ab-fp32", action="store_true", help="nll: compare FP16 with FP32 accumulation in the prefill")
    ap.add_argument("--rescore", metavar="FILE", help="score a saved *_humaneval_*.json or *_gsm8k_*.json again; writes only with --out")
    ap.add_argument("--suite", choices=("humaneval", "gsm8k"), help="with --rescore: the suite, if the file does not say")
    ap.add_argument("--out", help="results file (default: bench_results.json here)")
    args = ap.parse_args(argv)
    if args.require_power_limit is not None and not positive(args.require_power_limit):
        ap.error("--require-power-limit must be finite and positive")
    if args.exact_power_limit and args.require_power_limit is None:
        ap.error("--exact-power-limit needs --require-power-limit W")
    if not SOAK_MS <= args.soak_ms <= 60_000:
        ap.error(f"--soak-ms must be between {SOAK_MS} and 60000")
    if not 1 <= args.repeat_logprob_steps <= REPEAT_TOKENS:
        ap.error(f"--repeat-logprob-steps must be between 1 and {REPEAT_TOKENS}")
    if args.rescore:
        if args.require_power_limit is not None:
            ap.error("--rescore runs without a GPU and cannot verify --require-power-limit")
        return args

    sizes = [f"prefill_{n}" for n in PREFILL_SIZES]
    reserve = 0 if args.quick else SPEC_RESERVE  # quick prefill measures base mode only
    fitting = [f"prefill_{n}" for n in PREFILL_SIZES if n + 1 + reserve <= args.max_seq]
    everything = ["probe", "microbench", "base_b1", *fitting, "al_eval", "board", "copy", "qa_eval", "humaneval", "gsm8k", "nll", "repeat_check"]
    asked = [p for p in args.phases.split(",") if p]
    picked = set()
    for p in asked:
        if p == "all":
            picked |= {x for x in everything if x != "nll" or args.nll_files}
        elif p == "prefill":
            picked |= {f for f in fitting if not args.quick or f in ("prefill_2048", "prefill_8192")}
        elif p in everything:
            picked.add(p)
        elif p in sizes:
            ap.error(f"{p} does not fit --max-seq {args.max_seq}")
        else:
            ap.error(f"unknown phase {p!r}")
    if not picked:
        ap.error("no phase selected")
    if args.require_power_limit is not None:
        picked.add("probe")
    args.nll_skipped = "all" in asked and not args.nll_files
    if args.quick and "all" in asked:
        picked -= {f for f in fitting if f not in asked and f not in ("prefill_2048", "prefill_8192")}
    args.phases = [p for p in everything if p in picked]
    args.suite_modes = [m for m in args.suite_modes.split(",") if m]
    if not args.suite_modes or set(args.suite_modes) - set(MODES):
        ap.error(f"--suite-modes takes {', '.join(MODES)}")
    if "nll" in picked and not args.nll_files:
        ap.error("the nll phase needs --nll-files")
    if "nll" in picked and (min(args.win) < 2 or max(args.win) >= args.max_seq):
        ap.error(f"--win has to be between 2 and {args.max_seq - 1}")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    if "copy" in picked and args.max_seq < DEFAULT_MAX_SEQ:
        ap.error(f"copy needs --max-seq {DEFAULT_MAX_SEQ} or more")
    args.out = args.out or str(HERE / ("bench_results_quick.json" if args.quick else "bench_results.json"))

    # Find missing files now, not after an hour
    need = {"base_b1": ["board.py"], "board": ["board.py"], "al_eval": ["al_eval.py"], "copy": ["suites.py"],
            "humaneval": ["HumanEval.jsonl.gz"], "gsm8k": ["gsm8k_test.parquet"]}
    files = {HQ_DIR / f for p in picked for f in need.get(p, [])} | {Path(f) for f in args.nll_files}
    if any(p.startswith("prefill_") for p in picked):
        files.add(Path(args.text) if args.text else HQ_DIR / "HumanEval.jsonl.gz")
    missing = sorted(str(f) for f in files if not f.is_file())
    if missing:
        ap.error("missing files (HYPERQWEN_BENCH_DIR sets the folder): " + ", ".join(missing))
    if "gsm8k" in picked:
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            ap.error("gsm8k needs pyarrow")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.rescore:
        rescore(args.rescore, args.suite, args.out)
        return 0
    # Number GPUs the way nvidia-smi does, and give the engine the card that is being watched
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["AASM_CUDA_DEVICE"] = str(args.device)
    try:
        from anything_assembly.worker import physics
    except ImportError:
        sys.exit("anything_assembly is not importable: run this from the repo, or pip install the package")
    bench = Bench(args, physics)
    if args.nll_skipped:
        bench.warn("nll skipped: pass --nll-files to run it")
    if args.require_power_limit is None:
        bench.warn("no --require-power-limit: the power limit is recorded, not checked")
    if "probe" not in args.phases:
        bench.warn("no probe phase: nothing shows that the card is stock, or that nvidia-smi and CUDA number the GPUs alike")
    bench.run()
    res = bench.res
    print(f"\n{'complete' if res['complete'] else 'INCOMPLETE'} after {res['total_wall_s']} s -> {args.out}")
    for kind in ("warnings", "failures", "void_reasons"):
        for text in res[kind]:
            print(f"  {kind[:-1].replace('_', ' ')}: {text}")
    if res["void_reasons"]:
        print("VOID: do not publish these numbers")
        return 3
    return 1 if res["failures"] or not res["complete"] else 0


if __name__ == "__main__":
    sys.exit(main())
