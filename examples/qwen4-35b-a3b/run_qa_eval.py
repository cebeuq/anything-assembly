import random, re, sys, time
from run_b1 import Qwen4EnginePy, load_tokenizer, format_prompt

random.seed(7)
Q = []
for _ in range(25):
    h1, m1 = random.randint(6, 15), random.choice([5, 10, 20, 35, 40, 55]); dh, dm = random.randint(1, 5), random.choice([15, 25, 45, 50])
    t2 = h1 * 60 + m1 + dh * 60 + dm
    Q.append((f"A train leaves at {h1:02d}:{m1:02d} and arrives at {t2//60:02d}:{t2%60:02d}. How many minutes is the trip? Answer with just the number.", str(dh * 60 + dm)))
for _ in range(25):
    a, b = random.randint(12, 99), random.randint(12, 99)
    Q.append((f"What is {a}*{b}? Answer with just the number.", str(a * b)))
for _ in range(15):
    n = random.randint(3, 9); w = random.choice(["apples", "books", "coins"]); g = random.randint(2, 6)
    Q.append((f"Anna has {n*g} {w} and shares them equally among {g} friends. How many does each friend get? Answer with just the number.", str(n)))

tok = load_tokenizer()
bf16 = ("--bf16" in sys.argv)
eng = Qwen4EnginePy(max_seq=1024, use_bf16_gdn_state=bf16)
ok = 0
t0 = time.perf_counter()
for idx, (q, ans) in enumerate(Q):
    pids = format_prompt(tok, q, thinking=False)
    out_ids, _, _ = eng.generate(pids, max_new=40)
    txt = tok.decode([x for x in out_ids if x not in (248044, 248046)]).replace(",", "")
    nums = re.findall(r"-?\d+", txt)
    hit = bool(nums) and nums[-1] == ans
    ok += int(hit)
    if not hit:
        print(f"MISS [{idx}]: {q!r} expected={ans} got={txt!r}")
dt = time.perf_counter() - t0
print(f"QA accuracy (bf16_gdn={bf16}): {ok}/{len(Q)} in {dt:.2f}s", flush=True)
eng.close()
