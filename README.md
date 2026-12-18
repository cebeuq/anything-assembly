# anything-assembly (`aasm`)

[![CI](https://github.com/cebeuq/anything-assembly/actions/workflows/ci.yml/badge.svg)](https://github.com/cebeuq/anything-assembly/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**Write, test, and run custom NVIDIA GPU kernels from PyTorch or a coding agent.**

`aasm` traces a model, ranks expensive operations by how much faster they could run,
and checks your PTX kernels against a reference implementation. Once a kernel passes,
you can package it in a signed `.aasm-pack` and load it into an existing PyTorch model.

You can also use the toolkit to build a standalone inference engine. The Qwen and
DINOv2 examples below run directly through the CUDA Driver API.

## GPU compatibility

We tested both language and vision models on seven NVIDIA GPUs. Each run used a
single card. The SM column gives the architecture target to use when building
kernels for that GPU.

| GPU | Architecture | SM | Qwen W4A16 (tok/s) | Qwen BF16 (tok/s) | DINOv2 (img/s) |
|---|---|---|---:|---:|---:|
| A100 SXM4 | Ampere | 80 | 1,256 | 694 | 305 |
| RTX 3060 | Ampere | 86 | 986 | 562 | 109 |
| RTX 3090 | Ampere | 86 | 1,413 | 765 | 209 |
| RTX 4090 | Ada | 89 | 1,985 | 1,094 | 600 |
| H100 SXM | Hopper | 90a | 2,119 | 1,220 | 708 |
| B200 | Blackwell | 100a | 2,035 | 1,273 | 770 |
| RTX 5090 | Blackwell | 120a | 2,266 | 1,319 | 727 |

**Qwen3.5-0.8B** results average four prompts at batch size 1 using multi-token
prediction (MTP). W4A16 uses 4-bit weights and 16-bit activations. The BF16 version
preserves every bit of the original weights. Both columns use the same set of
prompts and exclude the optional suffix lookup that accelerates repetitive text.

**DINOv2 ViT-B/14** processed batches of eight 518 × 518 images with FP16
accumulation. On the RTX 3060, it reached 109 images per second versus 69 with
`torch.compile`. On H100 and B200, `torch.compile` was faster. The vision kernels
still use the older `mma.sync` instructions on those cards.

The [full benchmarks](docs/benchmarks.md) include peak speeds, FP32 accumulation,
output comparisons, and hardware measurements for each GPU.

## Beating HyperQwen on a single RTX 3090

Using `aasm`, we built a standalone Qwen4-35B-A3B inference engine from scratch
directly over the CUDA Driver API, with no PyTorch, vLLM, Triton, or cuBLAS in
the hot path. The current `v0.7` build runs **209 custom SM 8.6 PTX kernels** with
**zero register spills** (`97,056` SASS instructions) across five `.cubin` modules.
The initial engine took three hours on a rented RTX 3090 ($1.71); a second session
($0.85, `v0.4`, 186 kernels) added the prefill engine, tree speculative decoding,
zero-atomic determinism, and matched-power verification; a third session ($0.65,
2.78 hr) added `OPT-9` decode optimizations (`v0.7` / opt-in `v0.7b`) and six
reusable zero-dependency toolkit modules (`megakernel`, `l2_pin`, `entropy`,
`lm_head_hier`, `sass_tune`, and `roofline`).

Both engines below are compared at a **270 W power cap** on a single 24 GB RTX
3090 (stock `9,501 MHz` GDDR6X, no overclock, no `gpu-unlock`, verified across
26,639 telemetry samples with `enforced.power.limit = 270.0 W` and `266.4 W`
mean draw).

| Single-stream workload (270 W RTX 3090) | HyperQwen (tok/s) | aasm (tok/s) | Change |
|---|---:|---:|---:|
| Base decoding (no drafter) | 194 | 225.6 | +16.3% |
| Prose (`al_eval`) | 226 | 240.9 | +6.6% |
| Math (`al_eval`) | 438 | 570.8 | +30.3% |
| Code (`al_eval`) | 418 | 481.1 | +15.1% |
| GSM8K-200 (mean of problem rates) | 545.4 | 595.8 | +9.2% |
| HumanEval-164 (mean of problem rates) | 880.7 | 766.8 | −12.9% |
| Prefill, 2,048 tokens | 5,854 | 8,017.7 | +37.0% |
| Prefill, 8,192 tokens | 5,677 | 7,486.7 | +31.9% |

For prose, math, and code, the table shows the fastest standard decoding mode
for each engine (`MODE=mtp` vs `MODE=dflash` in
[HyperQwen](https://github.com/syv-ai/HyperQwen)). On 8,192-token prompts, `aasm`
also leads HyperQwen's 4,096-row chunked setting (`6,290 tok/s`, +19.0%). On
HumanEval-164, HyperQwen reached a higher mean problem rate (`880.7` vs `766.8`;
`aasm` pooled `783.1 tok/s`) while both engines tied at **152 / 164** passing.
On GSM8K-200, `aasm` solved **194 / 200** versus HyperQwen's **196 / 200**
(DFlash2) and **194 / 200** (MTP). Both engines scored **65 / 65** on `qa_eval`.
On `copy_bench` (220-line file edits), `aasm` reached **2,268.1 tok/s** on
`insert` and **2,214.3 tok/s** on `repeat` (both exact) versus HyperQwen's
reported `1,063–2,125 tok/s` range.

Compared against the public LocalMaxxing RTX 3090 snapshot using 7-iteration
odd-medians with cache-bust nonces at the same stock 270 W cap (NVFP4 + W8
weights), `aasm` reaches **358.4 tok/s** (`robotics`, `o=1024`, lookup on;
`353.9` lookup off), **350.9 tok/s** (`logtally`, `o=1024`; `354.6` with opt-in
4-bit draft weights), and **626.5 tok/s** (`robotics`, `o=320`). That leads the
fastest non-overclocked `1× RTX 3090` entries (`298.2` / `296.5 tok/s` at 330 W)
and the fastest `1× RTX 3090` NVFP4 entry (`308.2` / `318.1 tok/s` at 350 W
overclocked), while remaining behind `395.0–465.3 tok/s` `IQ4_XS` entries run on
a 350 W overclocked card (`+2,200 MHz` GDDR6X). In the `v0.7` follow-up on a stock
`350 W` RTX 3090 (`9,501 MHz` GDDR6X, no OC; host throttled by `sw_thermal` on
80–99% of sustained decode samples), lossless `v0.7` reached **375.0 / 379.3 tok/s**
(`robotics`, `lk=1/0`, `8.53 ms/step` vs. `346.3` / `9.08 ms` `v0.4` on the same
card), **376.2 / 402.6 tok/s** (`logtally`, peak **505.9**), **709.2 tok/s**
(`o=320`), **5,702.6 tok/s** (`robotics` prefill), **8,674.4 tok/s** (Prefill-2048),
**613.6 tok/s** (`GSM8K-200`, `194/200`), and **791.6 tok/s** (`HumanEval-164`,
`151/164`), while opt-in `v0.7b` (183 dense matrices requantized to `W4_G32` + `BF16`
GDN) reached **413.4 / 428.1 tok/s** (`robotics`, peak **509.1**) and
**403.5 / 409.8 tok/s** (`logtally`) at `+0.0536` nats/tok 16×2K NLL shift.

[Browse the engine and PTX generators](examples/qwen4-35b-a3b/) or
[read the benchmark report](examples/qwen4-35b-a3b/BENCHMARK_REPORT.md)
for per-prompt results, power telemetry, NLL parity, and correctness checks.

## Quick start

### Plan an optimization without a GPU

The CLI requires Python 3.11+ and has no third-party runtime dependencies.
From a checkout, use [uv](https://docs.astral.sh/uv/) to run the first example.

```bash
git clone https://github.com/cebeuq/anything-assembly.git
cd anything-assembly
uv sync
source .venv/bin/activate
aasm ingest qwen3.5-0.8b --gpu rtx3060
```

The report estimates how much data the GPU must read and how much computation
each token requires. For this model at batch size 1, memory bandwidth is the
bottleneck. Compare the BF16 and W4A16 rows to see how reducing the weight size
changes the estimated throughput ceiling.

Try a different model or point the CLI at a local Hugging Face configuration.

```bash
aasm ingest --list-presets
aasm ingest llama-3-8b --gpu b200
aasm ingest /path/to/config.json --gpu rtx5090 --save
```

### Run on a GPU

On Linux or WSL2, check the host for the NVIDIA driver and build tools, then
start the worker. It compiles the native runner on first use.

```bash
aasm worker check
aasm worker start --host 127.0.0.1 --port 7420
```

In a second terminal with the same environment active, probe the GPU to measure
its memory bandwidth and compute throughput. If you already have a PTX kernel,
build it and compare its output with a built-in reference.

```bash
aasm doctor
aasm hw probe --devices auto
aasm build my_kernel.ptx --arch auto
aasm eval my_kernel.ptx --entry my_entry --contract fused_silu_mul_f32 --device 0
```

The [worker setup guide](docs/quickstart.md) also covers Docker and remote GPUs
over SSH or HTTP.

### Use a kernel in PyTorch

Start with `aasm trace my_model.py:make_model --gpu rtx3090` to identify operations
worth replacing. Once you have a compatible pack and its trusted public keys,
apply it to your model and check which calls used the kernel.

```python
import anything_assembly as aasm

aasm.patch(
    model,
    pack="my_kernel.aasm-pack.tar.gz",
    require_trust="project-verified",
    trusted_pubkeys=[builder_key, worker_key],
)
output = model(x)
print(aasm.patch_stats(model))
aasm.unpatch(model)
```

Packs contain a signed manifest and compiled kernels. Model weights stay in
PyTorch. If an input’s shape, dtype, or memory layout falls outside the kernel’s
requirements, PyTorch runs the original operation.

## Coding agents

The MCP server gives coding agents access to the same tools for planning,
building, profiling, and checking kernels. Preview the configuration changes
before installing the server and [agent skill](skills/anything-assembly/SKILL.md).

```bash
aasm setup --dry-run
aasm setup --apply --install-skill
```

See the [MCP reference](docs/mcp-contract.md) for tool inputs and outputs, or
the [architecture guide](docs/architecture.md) for how the worker checks
correctness and signs benchmark results.
