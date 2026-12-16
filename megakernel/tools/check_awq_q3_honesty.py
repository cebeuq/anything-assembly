#!/usr/bin/env python3
"""Zero-Compromise Gate: Evaluate AWQ-calibrated Q3_g64 (MLP-only & All-body) vs Q4_g128 vs BF16
on Qwen/Qwen3.5-0.8B (held-out PPL + greedy text coherence check)."""

import copy
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CALIB_TEXTS = [
    "In CUDA and PTX programming on NVIDIA Ampere SM86 GPUs, warp divergence occurs when threads within the same 32-thread warp follow different execution paths through conditional branches.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n",
    '{"service": "inference", "gpu": "RTX 3060", "metrics": {"throughput_tok_s": 1054.8, "latency_ms": 0.948, "status": "ok"}}',
    "The memory bandwidth of GDDR6 on an RTX 3060 is 360 GB/s theoretical peak and 329.5 GB/s sustained STREAM copy bandwidth across its 192-bit bus.",
]

EVAL_TEXT = (
    "Modern GPU microarchitectures hide global memory latency through massive thread-level parallelism and "
    "asynchronous shared memory pipelines. When executing low-batch large language model inference, the "
    "arithmetic intensity of linear projections drops below the hardware ridge point, making matrix-vector "
    "products strictly memory-bandwidth bound. Tensor Core matrix multiply-accumulate instructions such as "
    "mma.sync.aligned.m16n8k16 amortize weight reads across speculative tree verification batches of 8 to 16 "
    "candidate tokens, lifting effective throughput beyond the single-token DRAM speed of light while "
    "preserving bit-exact greedy equivalence to autoregressive decoding.\n"
    "def binary_search(nums, target):\n"
    "    lo, hi = 0, len(nums) - 1\n"
    "    while lo <= hi:\n"
    "        mid = (lo + hi) // 2\n"
    "        if nums[mid] == target:\n"
    "            return mid\n"
    "        elif nums[mid] < target:\n"
    "            lo = mid + 1\n"
    "        else:\n"
    "            hi = mid - 1\n"
    "    return -1\n"
)


def fake_quant_group(w: torch.Tensor, bits: int, group: int, act_scale: torch.Tensor | None = None) -> torch.Tensor:
    orig_dtype = w.dtype
    wf = w.float()
    if act_scale is not None:
        s = act_scale.to(wf.device).float().clamp(min=1e-4)
        wf = wf * s.unsqueeze(0)
    N, K = wf.shape
    qmax = (1 << bits) - 1
    wg = wf.view(N, K // group, group)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    sc = (wmax - wmin).clamp(min=1e-8) / float(qmax)
    q = torch.round((wg - wmin) / sc).clamp(0, qmax)
    wh = (q * sc + wmin).reshape(N, K)
    if act_scale is not None:
        wh = wh / s.unsqueeze(0)
    return wh.to(orig_dtype)


def eval_ppl(model, tok, text: str) -> float:
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        out = model(ids, labels=ids)
    return math.exp(float(out.loss.item()))


def sample_gen(model, tok, prompt: str) -> str:
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=32, do_sample=False, use_cache=True)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).replace("\n", "\\n")


def main():
    model_dir = "/work/models/Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(model_dir)
    base = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()

    # Collect per-Linear input activation magnitudes for AWQ channel scaling (alpha=0.5)
    act_abs = {}
    hooks = []
    for name, mod in base.named_modules():
        if isinstance(mod, torch.nn.Linear) and "layers." in name and "mtp" not in name:
            def _hook(m, inp, out, n=name):
                x = inp[0].detach().abs().float().reshape(-1, inp[0].shape[-1]).mean(dim=0)
                act_abs[n] = x if n not in act_abs else 0.5 * (act_abs[n] + x)
            hooks.append(mod.register_forward_hook(_hook))
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            base(tok(txt, return_tensors="pt").input_ids.cuda())
    for h in hooks:
        h.remove()

    # Save original BF16 weights on CPU
    orig_w = {
        name: mod.weight.data.detach().cpu().clone()
        for name, mod in base.named_modules()
        if isinstance(mod, torch.nn.Linear) and "layers." in name and "mtp" not in name
    }

    configs = [
        ("BF16 (Lossless)", None, None, False),
        ("Q4_g128 (v10.3)", 4, 4, False),
        ("AWQ Q3_g64_mlp + Q4_g128_attn", 3, 4, True),
        ("AWQ Q3_g64_all", 3, 3, True),
    ]

    for label, mlp_bits, attn_bits, use_awq in configs:
        for name, mod in base.named_modules():
            if name in orig_w:
                w = orig_w[name].cuda()
                if mlp_bits is not None:
                    is_mlp = ".mlp." in name
                    bits = mlp_bits if is_mlp else attn_bits
                    grp = 64 if bits == 3 else 128
                    sc = (act_abs[name] ** 0.5) if (use_awq and name in act_abs) else None
                    w = fake_quant_group(w, bits, grp, sc)
                mod.weight.data.copy_(w)
        ppl = eval_ppl(base, tok, EVAL_TEXT)
        gen = sample_gen(base, tok, "Explain GPU warp divergence:")
        print(f"{label:32s} | PPL={ppl:7.3f} | gen: {gen}")


if __name__ == "__main__":
    main()
