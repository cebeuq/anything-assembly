# anything-assembly (`aasm`)

[![CI](https://github.com/cebeuq/anything-assembly/actions/workflows/ci.yml/badge.svg)](https://github.com/cebeuq/anything-assembly/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

**Trace any PyTorch neural network, compile verified PTX/SASS kernels into signed `.aasm-pack` bundles, and patch them back into PyTorch in one line—at hardware speed-of-light.**

`anything-assembly` (`v0.5.0`) is a zero-dependency CLI (`aasm`), stdio MCP server (`anything-assembly-mcp`, 17 tools), bare-metal GPU worker (`aasm worker start`, zero Docker required), native C execution library (`libaasm.so`, linking only `libc` and `dlopen("libcuda.so.1")`), and drop-in PyTorch runtime (`aasm.patch(model, pack=...)`).

```python
import anything_assembly as aasm

# 1. Trace any PyTorch model -> rank hotspots by (t_measured - t_SOL) -> emit aasm-contract/1 drafts
report = aasm.trace_pytorch_model(model, (x, scale, shift), gpu="rtx4090")

# 2. Drop a cryptographically verified .aasm-pack straight into PyTorch (CUDA-Graph safe, 100% reversible)
aasm.patch(model, pack="dit_adaln_sm89.aasm-pack.tar.gz", require_trust="project-verified", trusted_pubkeys=[...])
# Live RTX 4090 DiT AdaLN-Zero FP16 [2,1024,1024]: 14.34 us vs 64.51 us Eager (4.50x) & 26.62 us torch.compile (1.86x)
```

---

## Generalized Neural-Network Platform (`v0.5.0`, Live RTX 4090 Verified)

| Component | Live Verified Capability | Proof on Real Silicon (`RTX 4090 sm_89`) |
|---|---|---|
| **Shared Native C Engine (`runner/libaasm.so`, `aasm_run`)** | `aasm-exec/1` multi-buffer, multi-launch, stateful + TMA + CUDA Graph ABI (`dlopen("libcuda.so.1")`, **zero CUDA/PyTorch link deps**) | Compiled `-O3 -Wall -Wextra -Werror`; `ldd` confirms zero `libcuda`/`libtorch` `DT_NEEDED`; `15/15` C/ABI unit tests pass |
| **Bulletproof Anti-Cheat Referee (`worker/referee.py`)** | Explicit 7-stage verdicts, byte-complete 2-fill poison, randomized 4 KiB canaries, single hashed launch plan, compute+BW SOL physics gate, **RFC 8032 Ed25519 signed claims** | **`29/29` adversarial cheats rejected at exact expected stage + `3/3` honest controls passed (`100%`)** on live RTX 4090 |
| **Multi-Archetype Trusted Contracts (`contracts.py`)** | `dit_adaln_f16/f32`, `vae_groupnorm_silu_f16/f32`, `qwen35_gdn_step_f32`, `dinov2_block_f16`, `gemm_f16_f32`, `rmsnorm_f32`, `fused_silu_mul_f32`, `accum_state_f32` (`contract_code` demoted to `self-attested`) | Publish-grade `/exec` PASS: `fused_silu_mul_f32` **`94.27%` DRAM SOL**, `dit_adaln_f16` **`14.34 µs`**, 4-step stateful `accum_state_f32` **`14.34 µs`** |
| **Signed `.aasm-pack` Bundles (`pack.py`)** | Portable code-only bundles (`manifest.json` + hashed ELF cubins; strictly forbids weights/pickles); trust tiers `self-signed` / `reproduced` / `project-verified` | `5.3 KB` pack built & GPU-rerun reproduced on RTX 4090 (`rerun_ok=True`), verified cross-machine offline on macOS (`project-verified`) |
| **Tracer + 1-Line PyTorch Patcher (`trace.py`, `runtime.py`)** | `torch.export → torch.fx → hooks` SOL profiler + `aasm.patch()` / `unpatch()` / `patch_stats()` with strict guards (shape, dtype, strides, alignment, aliasing, weight version) & nested `CUDAGraph` safety | DiT AdaLN FP16: **`14.34 µs`** (**`4.50×`** PyTorch Eager `64.51 µs`, **`1.86×`** `torch.compile` `26.62 µs`), identical `14.34 µs` inside nested `torch.cuda.CUDAGraph` (`1 ULP`), 3/3 guard fallbacks verified |
| **Zero-Docker Bare-Metal Worker (`bare_metal.py`)** | `aasm worker check` / `aasm worker start` with capability Tiers `0..3` (Linux + WSL2), auto-compiles native runner, bearer token auth (`AASM_WORKER_TOKEN`) | Tier 3 (`publish`) auto-detected, `401` rejected without token, `/doctor`, `/hw/probe`, `/exec`, `/pack/verify`, `/referee/selftest` all live-verified |

---

## Live Agent Proof: Beating `HyperQwen` on `Qwen4-35B-A3B` From Scratch in 3 Hours

Starting from a blank directory with only `anything-assembly` (`aasm`) and a rented 1× RTX 3090 (24 GB VRAM, `$1.71` total cloud cost), a single autonomous agent built **91 custom SM 8.6 PTX kernels** (90/91 with `0` register spills) + a bare-metal CUDA Driver API engine (zero PyTorch/vLLM/Triton/cuBLAS in the inference hot path, including a full pure-PTX `DFlash2` drafter) and beat [`syv-ai/HyperQwen`](https://github.com/syv-ai/HyperQwen) across single-stream (`B=1`) benchmarks:

| `Qwen4-35B-A3B` (`B=1`, 1× RTX 3090) | `HyperQwen` (270 W, patched vLLM) | **`aasm` Scratch PTX (350 W)** | Delta vs. Best `HyperQwen` |
|---|---:|---:|---:|
| **Base `B=1` (no drafter)** *(first beat at 1h 01m)* | `194 tok/s` (`5.15 ms`, `54.6%` SOL) | **`245.9 tok/s`** (`4.07 ms`, **`69.2%` SOL**) | **`+26.8%`** |
| **`al_eval` Prose** (`400` tok) | `226` MTP / `205` DF | **`283.2 tok/s`** (MTP) | **`+25.3%`** |
| **`al_eval` Math** (`400` tok) | `431–438` DF / `383–388` MTP | **`532.5 tok/s`** (DFlash2) | **`+21.6%`** |
| **`al_eval` Code** (`400` tok) | `415–418` DF / `397–400` MTP | **`462.2 tok/s`** (DFlash2) | **`+10.6%`** |
| **`GSM8K-200`** (`512` tok) | `545.4` (`196/200`) | **`573.5 tok/s`** (`195/200 = 97.5%`) | **`+5.2%`** |
| **`HumanEval-164`** (`512` tok) | `880.7` mean / `691.5` pooled (`152/164`) | **`910.3`** mean / **`904.5`** pooled (`146/164`) | **`+3.4%` mean / `+30.8%` pooled** |
| **`copy_bench` 220-Line Edits** | `1,060–2,130 tok/s` | **`2,309.7 tok/s`** (`repeat`) / **`2,235.0`** (`insert`) | **`+8.4%` over peak** |

Verified with `qa_eval` **`65/65` (100%)** across Base, MTP, and DFlash2, `212/212` bit-exact cross-mode parity on `board_edit`, and `compute-sanitizer --tool memcheck`: **`0` errors** across all 4 `.cubin` modules. Full code, PTX, power-draw telemetry, and caveats (350 W container cap vs 270 W; cuBLAS prefill lead): [examples/qwen4-35b-a3b/BENCHMARK_REPORT.md](examples/qwen4-35b-a3b/BENCHMARK_REPORT.md).

---

## Verified Multi-Architecture Silicon Results (7 NVIDIA GPUs, `SM 8.0` – `SM 12.0a`, Zero PCIe)

Every whole-model runtime below executes on a **single GPU with zero PyTorch, zero CUDA C++, zero cuBLAS, zero cuDNN, zero Triton, and zero multi-GPU/PCIe traffic**—linking only `libcuda.so.1`, `libc`, and `libm`. Verified live across **all 5 modern NVIDIA SM architectures** (`compute-sanitizer --tool memcheck: 0 errors` on every GPU):

| GPU (`SM`, SMs) | Cold DRAM BW (`4×L2`) | Native Gen-Specific Tensor Core PTX Peak | `Qwen3.5-0.8B` W4A16 (`Pure` / `Hybrid` peak) | `Qwen3.5-0.8B` Lossless BF16 (`Pure` / `Hybrid` peak) | `DINOv2-ViT-B/14` `B=8` `aasm-vit` (`FP32` / `FP16`) vs `torch.compile` |
|---|---:|---|---:|---:|---|
| **RTX 3060** (`sm_86`, 28) | `329.5 GB/s` | `51.0 TF` (`HMMA.F16`) · `+4.02%` live SASS patch | `986` avg / **`1,672`** tok/s | `562` avg / **`877`** tok/s | **`75.4` / `108.8` img/s** vs `69.4` (**`1.09×` / `1.57×`**) |
| **RTX 3090** (`sm_86`, 82) | `833.3 GB/s` | `166.1 TF` (`HMMA.F16`) · `244w` live SASS patch (`-1.55%`) | `1,413` avg / **`2,282`** tok/s | `765` avg / **`1,425`** tok/s | **`171.5` / `208.9` img/s** vs `158.5` (**`1.08×` / `1.32×`**) |
| **A100 SXM4** (`sm_80`, 108) | `1,328.7 GB/s` | `301.2 TF` (`HMMA.F16`, `96.5%` peak) | `1,256` avg / **`1,995`** tok/s | `694` avg / **`1,322`** tok/s | **`297.3` / `305.4` img/s** vs `290.3` (**`1.02×` / `1.05×`**) |
| **RTX 4090** (`sm_89`, 128) | `901.7 GB/s` | `361.9 TF` FP8 probe · `260.6 TF` FP8 GEMM (`0.0` err) · `255w` Ada SASS patch | `1,985` avg / **`3,256`** tok/s | `1,093` avg / **`2,029`** tok/s | **`433.7` / `599.9` img/s** vs `393.8` (**`1.10×` / `1.52×`**) |
| **H100 SXM** (`sm_90a`, 132) | `2,850.7 GB/s` | **`971.6 TF` FP16 / `1,944.0 TF` FP8 (`wgmma`, `98.2%` peak)** · TMA `1,372 GB/s` | `2,118` avg / **`3,416`** tok/s | `1,220` avg / **`2,344`** tok/s | `634.9` / `708.0` img/s *(legacy `mma.sync`; cuBLAS `wgmma`: `1,111`)* |
| **RTX 5090** (`sm_120a`, 170) | `1,507.2 GB/s` | **`2,012.9 TF` (2.01 PFLOPS) NVFP4 (`OMMA.SF`)** · `385.3 TF` FP8 GEMM | **`2,266` avg / `3,665`** tok/s | **`1,319` avg / `2,487`** tok/s | **`562.4` / `726.9` img/s** vs `521.2` (**`1.08×` / `1.40×`**) |
| **B200 `1kW`** (`sm_100a`, 148) | **`5,995.1 GB/s`** | **`2,197.0 TF` FP16 (`UTCHMMA`) / `4,409.3 TF` FP8 (`UTCQMMA`, `98.0%` peak)** · TMEM `128/128` | `2,035` avg / **`3,328`** tok/s | `1,273` avg / **`2,449`** tok/s | `731.1` / `770.2` img/s *(legacy `mma.sync`; cuBLAS `tcgen05`: `1,796`)* |

### Detailed Baseline Comparison (1× RTX 3060 12 GiB, Zero PCIe)

| Workload | `aasm` Runtime | Math Lane | Verified Result | vs. Strongest Baseline | Verification |
|---|---|---|---|---|---|
| **`Qwen/Qwen3.5-0.8B`** (`tg128`, 24 hybrid layers, 248K vocab) | **`aasm` v10.4** (Pure-MTP W4A16 + `mma.sync` `tree7_d3`, 28-CTA DN) | `contract-fork` (`Q4_g128`) | **`986.4 tok/s` avg** (`827.5`–`1,161.0`) | **`2.82×–3.32×` `llama.cpp Q4_K_M`** · **`6.36×–7.49×` `llama.cpp BF16`** | `129/129` exact all 4 prompts · `memcheck/synccheck/racecheck: 0` |
| **`Qwen/Qwen3.5-0.8B`** (`tg128`, 24 hybrid layers, 248K vocab) | **`aasm` v10.4-Hybrid** (`tree7_d3` + 16-node Pure-PTX Longest-Suffix) | `contract-fork` (`Q4_g128`) | **`1,671.7 tok/s` peak** (`1,204.8` 4-prompt avg) | **`4.78×` `llama.cpp Q4_K_M`** · **`10.78×` `llama.cpp BF16`** · **`52.8×` PyTorch** | `129/129` exact all 4 prompts · `memcheck/synccheck/racecheck: 0` |
| **`Qwen/Qwen3.5-0.8B`** (`tg128`, 24 hybrid layers, 248K vocab) | **`aasm` v8.2** (12-bit MMA Lossless BF16 + `0x6400` Q8 `lm_head`) | **`same-math` (100% Bit-Exact BF16)** | **`625.5` Pure-MTP** / **`876.7` Hybrid** (`561.6`/`643.1` avg) | **`1.79×–2.51×` faster than `llama.cpp Q4_K_M`** · **`4.03×–5.65×` `llama.cpp BF16`** | **`0` bit diffs / 497.61M weights** · `129/129` exact all 4 prompts · `0` sanitizer errors |
| **`DINOv2-ViT-B/14`** (`518×518`, `B=8`, `304.2 GFLOPs/img`) | **`aasm-vit` v2.1** (`128×128`, 3-stage `cp.async`, `HMMA.F16`) | `contract-fork` (`HMMA.F16` + FP32 epilogue) | **`33.1 TFLOPS` / `108.8 img/s`** (`9.19 ms/img`) | **`1.57×` `torch.compile(mode="max-autotune")`** | `cos_sim = 0.999963` vs `timm` FP32 · `0` spills · `0` sanitizer errors |
| **`DINOv2-ViT-B/14`** (`518×518`, `B=8`, strict FP32-acc) | **`aasm-vit` v1.1** (`128×128`, 3-stage `cp.async`, `HMMA.F32`) | **`same-math` (Strict FP32-acc)** | **`22.9 TFLOPS` / `75.4 img/s`** (`89.9%` of 25.5 TFLOPS cap) | **`1.09×` `torch.compile(mode="max-autotune")`** | `cos_sim = 0.999999` vs `timm` FP32 · `0` spills · `0` sanitizer errors |
| **Direct SM86/SM89 ELF SASS Surgery** (`aasm-vit` v1, 2 CTAs/SM) | **`sass_hmma`** (`hmma_yield` control-word bit `[45]` patch) | **`same-math` (In-place ELF binary patch)** | **`+4.02%` RTX 3060 / `+1.55%` RTX 3090 / `+0.87%` RTX 4090** | **Live-verified on SM 8.6 & SM 8.9** | `cos_sim = 0.999999` unchanged · `memcheck: 0` |

See [docs/benchmarks.md](docs/benchmarks.md) for the complete 7-GPU live-silicon tables, methodology, and AWQ 3-bit honesty gate, and [megakernel/RESULTS-APOTHEOSIS.md](megakernel/RESULTS-APOTHEOSIS.md) for the full technical report.

---

## Quick Start

Zero third-party Python dependencies are required on the client machine. Roofline planning, PTX/SASS primitives verification, ELF `.cubin` control-word profiling, and Evidence Pages all run locally even on CPU-only laptops.

```bash
# 1. Preview & install MCP server config (Claude Code, Cursor, Codex, generic) + Agent Skill
uvx anything-assembly setup --dry-run
uvx anything-assembly setup --apply --install-skill

# 2. Analyze a neural network against GPU hardware physics (12 built-in GPU profiles, no GPU required)
aasm ingest qwen3.5-0.8b --gpu rtx3060
aasm ingest dinov2-vit-b14 --gpu rtx5090
aasm ingest llama-3-8b --gpu b200

# 3. Verify built-in multi-arch PTX/SASS math theorems & code generators (SM 8.0–12.0a)
aasm primitives --verify

# 4. Run a zero-Docker bare-metal GPU worker (Linux or WSL2) & verify host capabilities
aasm worker check
aasm worker start --host 127.0.0.1 --port 7420

# 5. Connect to a local or remote GPU worker, trace models, and verify signed packs/claims offline
aasm doctor
aasm hw probe --devices auto
aasm trace my_model.py:make_model --gpu rtx4090
aasm pack verify dit_adaln_sm89.aasm-pack.tar.gz --trusted-key <pubkey-hex>
aasm claim verify signed_claim.json --pubkey <pubkey-hex>
```

### Connecting to a GPU Worker

`aasm` resolves GPU workers automatically in three clean modes (set `AASM_WORKER_TOKEN` for bearer auth on non-loopback hosts):

1. **Direct HTTP (`AASM_WORKER_URL`):** `export AASM_WORKER_URL=http://gpu-host:7420`
2. **SSH Tunnel (`AASM_SSH_HOST`):** `export AASM_SSH_HOST=user@gpu-host` (tunnels `127.0.0.1:17420 → 127.0.0.1:7420`)
3. **Local Worker (default):** automatically checks `http://127.0.0.1:7420` (start bare-metal via `aasm worker start`, or in Docker via `docker compose -f docker/compose.worker.yaml up -d`)

---

## Core Design Principles

1. **Grade against physics, not weak baselines.** Every GPU is probed live (`aasm hw probe`); claims report `% SOL` against both bandwidth and compute roofs alongside genuine `torch.compile(mode="max-autotune")`, CUDA Graphs, and `llama.cpp` baselines.
2. **Whole-workload plans on the R0–R6 ladder.** Start with `aasm trace` or `aasm ingest` to rank bottlenecks by `(t_measured - t_SOL)`, then move directly to the rung that closes the dominant gap—from fused PTX regions (`R3`) and single-launch persistent megakernels (`R4`) to direct `.cubin` SASS binary scheduling (`R5–R6`).
3. **Trusted, uneditable referee with Ed25519 provenance.** Candidate kernels execute inside disposable GPU subprocesses via `aasm_run exec` with byte-complete two-fill output/scratch poison, randomized 4 KiB guard canaries, read-only input hashing, hidden adversarial shapes, `compute-sanitizer`, single hashed launch plans, and RFC 8032 Ed25519 signatures verified offline by `aasm claim verify` and `aasm pack verify`.
4. **Two strict math lanes & weight-free packs.** `same-math` rewrites match reference precision; `contract-fork` lanes opt into reduced precision with explicit quality gates. `.aasm-pack` bundles carry only signed manifests and hashed ELF cubins—never weights or pickles.
5. **Retained Evidence Pages (`.aasm/runs/`).** Every build, eval, trace, ingest, and SASS profile run can be stored locally and inspected incrementally (`aasm runs show <id> --section <name> --offset 0 --limit 50`).

---

## MCP Server & Agent Skill

`anything-assembly-mcp` exposes **17 stdio JSON-RPC tools** (zero runtime dependencies):

- **9 Local Zero-Dependency Tools** (work anywhere, no GPU required):
  `aasm_ingest_model`, `aasm_primitives_verify`, `aasm_guidance`, `aasm_runs_list`, `aasm_runs_read`, `aasm_sass_inspect`, `aasm_worker_capabilities`, `aasm_pack_inspect`, `aasm_claim_verify`
- **8 GPU Worker & Referee Tools** (via bare-metal worker, Docker, HTTP, or SSH tunnel):
  `aasm_doctor`, `aasm_hw_probe`, `aasm_build`, `aasm_eval`, `aasm_eval_batch`, `aasm_exec`, `aasm_sass_qualify`, `aasm_ncu_profile`

The bundled Agent Skill ([skills/anything-assembly/SKILL.md](skills/anything-assembly/SKILL.md)) pairs with **11 compact microarchitecture and pattern playbooks** loaded on demand via `aasm guidance <topic>`:

- Architectures: `arch/sm80` (A100), `arch/sm86` (RTX 3060 / 3090), `arch/sm89` (RTX 4090 / L40S Ada), `arch/sm90` (H100 / H200 Hopper `sm_90a`), `arch/sm100` (B200 Blackwell Datacenter `sm_100a`), `arch/sm120` (RTX 5090 / RTX PRO 6000 Blackwell Consumer `sm_120a`)
- Methodology: `ladder`, `referee`
- Patterns: `patterns/gated/deltanet`, `patterns/vision/image`, `patterns/w4a16/marlin`

---

## Documentation

| Guide | Contents |
|---|---|
| [docs/quickstart.md](docs/quickstart.md) | Installation, CPU-only planning, local Docker GPU worker, remote SSH worker, and coding-agent MCP/Skill setup |
| [docs/architecture.md](docs/architecture.md) | Control plane, Evidence Pages, trusted referee isolation, built-in PTX/SASS primitives, and two math lanes |
| [docs/mcp-contract.md](docs/mcp-contract.md) | Exact MCP JSON-RPC protocol, tool names, input schemas, and error handling contract |
| [docs/benchmarks.md](docs/benchmarks.md) | Live-verified `v0.5.0` RTX 4090 results, 7-GPU SM 8.0–12.0a matrix, `Qwen4-35B-A3B` vs `HyperQwen`, and methodology |
| [examples/qwen4-35b-a3b/BENCHMARK_REPORT.md](examples/qwen4-35b-a3b/BENCHMARK_REPORT.md) | 3-hour from-scratch bare-metal SM 8.6 PTX `Qwen4-35B-A3B` + `DFlash2` engine beating `HyperQwen` on RTX 3090 |
| [megakernel/RESULTS-APOTHEOSIS.md](megakernel/RESULTS-APOTHEOSIS.md) | Complete Project Apotheosis technical breakdown (`Qwen3.5-0.8B` & `DINOv2-ViT-B/14`) |
| [skills/anything-assembly/SKILL.md](skills/anything-assembly/SKILL.md) | Agent Skill directives and workflow loop |

## License

MIT — see [LICENSE](LICENSE).
