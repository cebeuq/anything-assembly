# anything-assembly (`aasm`)

[![CI](https://github.com/cebeuq/anything-assembly/actions/workflows/ci.yml/badge.svg)](https://github.com/cebeuq/anything-assembly/actions/workflows/ci.yml)

`aasm` helps developers and coding agents find bottlenecks in PyTorch models,
test custom NVIDIA GPU kernels, and load them back into PyTorch.

## Try it without a GPU

With [uv](https://docs.astral.sh/uv/) and Python 3.11+, try the built-in Qwen example.

```bash
uvx anything-assembly ingest qwen3.5-0.8b --gpu rtx3060
```

The built-in RTX 3060 profile predicts that memory bandwidth limits Qwen3.5-0.8B
at batch size 1. The report compares how much data each precision reads per step
and estimates the maximum tokens per second.

## Test a kernel on hardware

1. Trace your model with `aasm trace` to find operations with the most room for improvement.
2. Use a [GPU worker](docs/quickstart.md) to compile your PTX, check outputs against a reference, and measure latency.
3. Load a signed kernel bundle with `aasm.patch()`. PyTorch falls back to the original operation when inputs don’t match the kernel’s requirements.

For example, on an RTX 4090, a patched DiT AdaLN-Zero operation took **14.34 µs**
versus **26.62 µs** with `torch.compile` (FP16, shape `[2, 1024, 1024]`).
[See the benchmark setup and results across seven GPUs](docs/benchmarks.md).

## Explore

- [Install the CLI, connect a worker, or configure a coding agent](docs/quickstart.md)
- [Browse the MCP tools](docs/mcp-contract.md) and [agent skill](skills/anything-assembly/SKILL.md)
- [How kernel verification works](docs/architecture.md)
- [Qwen4-35B-A3B on an RTX 3090 compared with HyperQwen](examples/qwen4-35b-a3b/BENCHMARK_REPORT.md)
