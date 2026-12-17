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

In three hours, a coding agent used `aasm` to build a Qwen4-35B-A3B inference
engine from scratch. The engine runs 91 custom PTX kernels on a 24 GB RTX 3090.
The rental cost $1.71.

With speculative decoding disabled, the engine averaged **243.7 tokens per second**,
25.6% faster than [HyperQwen](https://github.com/syv-ai/HyperQwen) at 194.
The two runs used different power limits. Our card ran with a 350 W cap and
HyperQwen reported 270 W.

| Single-stream workload | HyperQwen (tok/s) | aasm (tok/s) | Change |
|---|---:|---:|---:|
| Base decoding | 194 | 243.7 | +25.6% |
| Prose | 226 | 283.2 | +25.3% |
| Math | 438 | 532.5 | +21.6% |
| Code | 418 | 462.2 | +10.6% |
| GSM8K | 545.4 | 573.5 | +5.2% |
| HumanEval | 880.7 | 910.3 | +3.4% |
| Prefill, 2,048 tokens | 5,854 | 3,212 | −45.1% |

For prose, math, and code, the table shows the fastest reported decoding mode
for each engine. Native MTP worked best for prose. DFlash2, a smaller model that
drafts several tokens for the main model to check at once, worked best for math
and code.

HyperQwen processed the initial prompt faster and scored higher on both accuracy
tests. It solved 196 of 200 GSM8K problems and passed 152 of 164 HumanEval tasks.
The `aasm` engine scored 195 and 146, respectively.

[Browse the engine and PTX generators](examples/qwen4-35b-a3b/) or
[read the benchmark report](examples/qwen4-35b-a3b/BENCHMARK_REPORT.md)
for per-prompt results, power measurements, and correctness checks.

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
