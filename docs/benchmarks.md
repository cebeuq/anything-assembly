# Benchmarks & Verification

All whole-model, drop-in `.aasm-pack`, and microkernel benchmarks below were measured live on **7 distinct single-GPU NVIDIA silicon targets spanning all 5 modern SM generations** (`SM 8.0` A100 SXM4, `SM 8.6` RTX 3060 & RTX 3090, `SM 8.9` RTX 4090, `SM 9.0a` H100 SXM, `SM 12.0a` RTX 5090, and `SM 10.0a` B200 1,000 W) with **zero multi-GPU / PCIe communication** and `compute-sanitizer --tool memcheck: 0 errors` on every GPU.

---

## 0. Generalized Platform & Drop-In PyTorch Runtime (`v0.5.0`, Live RTX 4090 `sm_89`)

Measured live on an RTX 4090 (`sm_89`, CUDA 12.8, PyTorch `2.7.0+cu128`) using the bare-metal Tier-3 worker (`aasm worker start`), native `libaasm.so` / `aasm_run` compiled with `-O3 -std=c11 -Wall -Wextra -Werror` (zero `libcuda` or `libtorch` `DT_NEEDED`), and RFC 8032 Ed25519 claim/pack signatures:

| Proof | Measurement | Result |
|---|---|---|
| **Bulletproof Referee Selftest (`/referee/selftest`)** | 29 adversarial cheat PTX/spec/claim/pack fixtures + 3 honest controls (`publish`, stateful `accum`, `exec`) | **`29/29` cheats rejected at exact expected stage/reason · `3/3` honest controls PASS** (`80.41%` DRAM SOL on publish control) |
| **Generalized Publish-Grade `/exec` Contracts** | Full sanitizer + all-trial verification + Ed25519 signed claim | `fused_silu_mul_f32` **`59.39 µs` (`94.27%` DRAM SOL)** · `dit_adaln_f16` **`14.34 µs` (`65.16%` SOL)** · 4-step stateful `accum_state_f32` **`14.34 µs`** |
| **Signed `.aasm-pack` Cross-Machine Verification** | `5.3 KB` `dit-adaln-f16-d1024` pack (`8,608 B` cubin, `contains_weights: false`) | GPU rerun reproduction **`rerun_ok=True`** on RTX 4090; verified offline on CPU-only macOS via `aasm pack verify` → **`effective_trust_tier: project-verified`** |
| **1-Line Drop-In `aasm.patch(model, pack=...)`** | Live PyTorch `DiT/FLUX AdaLN-Zero FP16` (`[2, 1024, 1024]`, cold 128 MB L2 flush, 60 trials) | PyTorch Eager **`64.51 µs`** · `torch.compile(max-autotune)` **`26.62 µs`** · **`aasm.patch`**: **`14.34 µs`** (**`4.50×`** Eager, **`1.86×`** `torch.compile`) |
| **Nested `torch.cuda.CUDAGraph` + Guard Fallbacks** | Captured `aasm.patch` inside caller's `torch.cuda.CUDAGraph`, mutated inputs, replayed; then tested wrong shape, wrong dtype, and non-contiguous input | Graph replay **`14.34 µs`** (`max_abs_err = 0.001953`, 1 FP16 ULP); **`3/3` guard misses fell back cleanly** (`shape_mismatch`, `dtype_mismatch`, `non_contiguous`); `aasm.unpatch()` cleanly restored |

### DINOv2-ViT-B/14 `torch.compile` Re-Qualification Audit (RTX 4090, PyTorch `2.7.0+cu128`)

During our `v0.5.0` audit we discovered that `bench_dinov2_pytorch.py` in `v0.3` called `m_comp.forward_features(x)` directly on a compiled `timm` module, bypassing Dynamo (`dynamo_frames = 0`). We fixed `bench_dinov2_pytorch.py` to wrap `forward_features` in a dedicated `_ForwardFeaturesModule` and assert `dynamo_frames > 0`, and added `--include-body-only` (12 blocks + final norm, excluding `patch_embed`) for apples-to-apples comparison. Live re-qualification on RTX 4090 (`PyTorch 2.7.0+cu128`):

| DINOv2-ViT-B/14 (`518×518`) on RTX 4090 | `B=1` (`ms/img` / `img/s` / `TF`) | `B=8` (`ms/img` / `img/s` / `TF`) | Notes |
|---|---:|---:|---|
| PyTorch Eager FP16 (`cuBLAS + SDPA`) | `3.737 ms` / `267.62` / `81.4 TF` | `3.024 ms` / `330.65` / `100.6 TF` | Baseline |
| PyTorch Eager + CUDA Graph | `3.608 ms` / `277.20` / `84.3 TF` | `2.874 ms` / `348.00` / `105.9 TF` | Graph replay |
| PyTorch Body-Only (12 blocks + norm, post-patch) | `3.620 ms` / `276.22` | `2.947 ms` / `339.29` | Excludes `patch_embed` (`0.06–0.08 ms`) |
| **Genuine `torch.compile(max-autotune)`** (`dynamo_frames > 0`) | **`3.565 ms` / `280.54` / `85.3 TF`** (`frames=1`) | **`2.683 ms` / `372.77` / `113.4 TF`** (`frames=2`) | Genuine Triton + cuBLAS autotuning (`+12.7%` vs Eager at `B=8`) |
| `aasm-vit` (Strict FP32-acc / `HMMA.F16`, prior RTX 4090 run) | — | `2.306 ms` (`433.7 img/s`) / `1.667 ms` (`599.9 img/s`) | **`1.16×` / `1.61×`** vs genuine `torch.compile(max-autotune)` (`372.77 img/s`) |

*(Note: in Table 1d below, historical `v0.3` `torch.compile` entries predated the `_ForwardFeaturesModule` fix; RTX 4090 has now been re-qualified above with `dynamo_frames > 0`.)*

### From-Scratch `Qwen4-35B-A3B` Single-Stream Showcase vs. `syv-ai/HyperQwen` (1× RTX 3090, 270 W)

Standalone CUDA Driver API engine built with `aasm` (**186 custom SM 8.6 PTX kernels**, **0 / 186 register spills**, `80,352` SASS instructions, zero PyTorch/vLLM/Triton/cuBLAS in the hot path, zero-atomic deterministic reductions, FP32 GDN state by default). Measured on a stock single RTX 3090 locked to an **exact `270.0 W` enforced power limit** (`834.52 GB/s` probed DRAM SOL, `156.03 TF` FP16/FP16, `81.13 TF` FP16/FP32, `306.88 TOPS` INT8, `fp32_to_fp16_ratio = 0.520`, stock `9,501 MHz` GDDR6X, no OC) matching `HyperQwen`'s reported 270 W cap. See [examples/qwen4-35b-a3b/BENCHMARK_REPORT.md](../examples/qwen4-35b-a3b/BENCHMARK_REPORT.md) and [bench_results.json](../examples/qwen4-35b-a3b/bench_results.json) for full tables, telemetry (`26,639` samples, `266.4 W` mean, `0.0%` hardware slowdown), and LocalMaxxing comparisons:

- **Prefill (real prompts, 4K aliased chunk, `HMMA.F16`):** `512` **`6,350.6`**, `1,024` **`7,520.6`**, `2,048` **`8,017.7 tok/s`** (`255.44 ms`, **`+37.0%`** vs `HyperQwen` `5,854`), `4,096` **`7,893.3`**, `8,192` **`7,486.7 tok/s`** (`1,094.21 ms`, **`+31.9%`** vs `5,677`, **`+19.0%`** vs `6,290` at 4K chunk).
- **Base `B=1` (no drafter, deterministic, FP32 GDN):** **`225.6 tok/s`** (`4.433 ms/tok`, `60.5%` DRAM SOL) vs `HyperQwen` `194 tok/s` (**`+16.3%`**).
- **Speculative single-stream:** `al_eval` prose **`240.9`** (`+6.6%`), math **`570.8`** (`+30.3%`), code **`481.1`** (`+15.1%`); `board` **7 / 8** wins vs `HyperQwen` standard modes; `GSM8K-200` **`595.8 tok/s`** mean / `566.5` pooled (`194/200 = 97.0%`, **`+9.2%`** vs `545.4`); `HumanEval-164` **`766.8 tok/s`** mean / `783.1` pooled (`152/164 = 92.68%` accuracy tie, `-12.9%` vs `880.7` mean); `copy_bench` `insert` **`2,268.1`** (exact), `repeat` **`2,214.3`** (exact), `rename` **`1,537.1`**, `json:40` **`895.1 tok/s`** (exact).
- **Verification & NLL parity:** `qa_eval` **`65/65`** across all 3 modes (`0` differing answers); `repeat_check` **`7/7`** prompts (`12/12` runs `distinct=1` across all modes and 16-step full-head paths, including sparse-attention `select` at `2,863` tokens); FP16 vs FP32 NLL **`+0.000535`** at window `2,048` (`264,971` tokens) and **`+0.000708`** at window `8,192` (`265,069` tokens); `compute-sanitizer --tool memcheck` **`0 errors`**.
- **`v0.7` (`OPT-9`) & `v0.7b` update (stock 350 W, thermally throttled host) + `aasm-toolkit-v0.12`:** Expanded to **209 / 209** custom SM 8.6 kernels (**0 spills**, `97,056` SASS instructions) and added 6 stdlib-only toolkit modules (`megakernel.py`, `l2_pin.py`, `entropy.py`, `lm_head_hier.py`, `sass_tune.py` with Ampere SM 86 `1 <= stall <= 11` `yield=1` guard, and `roofline.py`; `293/293` local tests + `82/82` remote `AASM_REQUIRE_PTXAS=1` tests). On a stock `350 W` RTX 3090 (`9,501 MHz` GDDR6X, no OC; host `sw_thermal`-throttled 80–99% of sustained decode samples to `1,515–1,644 MHz`, `2.78 hr` / `$0.65`), lossless `v0.7` (`AASM_OPT9_MASK=0x7D25`, `AASM_DF_SHORT_K=98304`, `AASM_VERIFY_PF_MIN=96`) reached **`8,674.4 tok/s`** Prefill-2048, **`230.3`** base, **`6.751 / 26.115 ms`** `M=8/64` verify, **`613.6`** `GSM8K-200` (`194/200`), **`791.6`** `HumanEval-164` (`151/164`), **`65/65`** `qa_eval`, **`7/7`** `repeat_check` (`0` diffs vs. full-head), **`0`** `memcheck` errors, and 7-iter nonced LocalMaxxing **`375.0`/`379.3`** (`robotics`, `lk=1/0`, `8.53 ms/step` vs. `BASE 0x0` `346.3`/`9.08`, `-1` parity), **`376.2`/`402.6`** (`logtally`, peak **`505.9`**), **`709.2`** (`o=320`), **`5,702.6`** prefill. Opt-in `v0.7b` (`AASM_DENSE_W4=2 AASM_DF_W4=2 AASM_GDN_FP32=0`, 183 dense matrices `W4_G32`) reached **`413.4`/`428.1`** (`robotics`, peak **`509.1`**), **`403.5`/`409.8`** (`logtally`), and **`646.4`/`555.9`** `al_eval` math/code (`196/200` GSM8K, `147/164` HumanEval, `64/65` `qa_eval`, `+0.0536` nats/tok 16×2K NLL). See [BENCHMARK_REPORT.md §6](../examples/qwen4-35b-a3b/BENCHMARK_REPORT.md#6-v07-opt-9--v07b-opt-in-w4_g32-dense-update-stock-350-w-rtx-3090).

---

## 1. Multi-Architecture Live Silicon Matrix (`aasm` v0.3.0, CUDA 12.8)

### 1a. Track 0 — Empirical Hardware Ceilings (`aasm hw probe`, Dynamic `4× L2` Cold-DRAM Flush)

Every GPU passed `aasm referee-selftest` (`6/6` adversarial cheats caught + honest kernel passed), CUDA IPC crash recovery (`< 250 ms`), and graceful Nsight Compute (`aasm ncu`) Tier-0 fallback where container perf counters are restricted.

| GPU | Arch (`SM`, SMs) | L2 / STREAM Buf | Cold DRAM BW (`GB/s`) | SIMT FP32 (`TF`) | `mma` FP16→FP32 (`TF`) | `mma` FP16→FP16 (`TF`) | `mma` FP8→FP32 (`TF`) | CUDA Graph Launch (`µs`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 3060 12G** | `sm_86` (28) | `2.3 / 128 MB` | `329.5` | `12.7` | `25.5` | `51.0` | — | `~0.8` |
| **RTX 3090 24G** | `sm_86` (82) | `6 / 128 MB` | `833.33` | `33.64` | `73.62` | `166.12` | — | `0.577` |
| **A100 SXM4 40G** | `sm_80` (108) | `40 / 160 MB` | `1,328.66` | `15.11` | `255.75` | `301.23` (`96.5%`) | — | `0.799` |
| **RTX 4090 24G** | `sm_89` (128) | `72 / 288 MB` | `901.73` | `78.09` | `179.01` | `359.49` | `361.92` | `0.508` |
| **H100 SXM 80G** | `sm_90a` (132) | `50 / 200 MB` | `2,850.68` | `64.32` | `646.21` | `660.49` | `903.75` | `0.784` |
| **RTX 5090 32G** | `sm_120a` (170) | `96 / 384 MB` | `1,507.16` | `120.71` | `252.66` | `502.60` | `504.88` | `0.401` |
| **B200 183G (`1kW`)** | `sm_100a` (148) | `126 / 506 MB` | **`5,995.14`** | `70.97` | `554.16` | `554.17` | `1,027.06` | `0.527` |

> **Power-Cap Diagnostics Note:** An earlier B200 cloud host capped at `287 W` (vs `1,000 W` TDP, with `269 W` idle floor) was immediately flagged by `aasm hw probe` (`2,569 GB/s`, `48.4 TF` SIMT) and confirmed via `nvidia-smi`; even PyTorch cuBLAS collapsed to `87.9 TF` (`B=8`) on that host. The table above reports the verified unthrottled `1,000 W` B200.

### 1b. Track 1 — Native Generation-Specific PTX Kernels & ELF64/SASS Verification (`primitives/arch_kernels.py`)

| Target Arch | Native PTX Kernel | Hardware Instruction (`nvdisasm`) | Live Measured Result | Accuracy / Sanitizer | ELF64 `e_flags` & ABI |
|---|---|---|---|---|---|
| **Ada `sm_89`** (RTX 4090) | `aasm_fp8_gemm_e4m3_f32` (`4096³`) | `QMMA.16832.F32.E4M3` + `cp.async` | **`260.62 TFLOPS`** (`329.96 TF` probe) | `max_abs_err = 0.0` · `memcheck: 0` | `0x00590559` (ABI 7, patchable `23-bit`) |
| **Ada `sm_89`** (RTX 4090) | `sass_hmma` `hmma_yield` (`BN=64`) | Direct in-place ELF `.cubin` patch (`255` words) | `18.557 → 18.395 ms` (`-0.87%`) | `cos_sim = 0.999999` unchanged | `0x00590559` (`ctrl_word_patchable=True`) |
| **Hopper `sm_90a`** (H100 SXM) | `probe_wgmma_f16_f32` / `fp8_f32` | `GMMA` 64×64×16 / 64×64×32 | **`971.61 TF` FP16** / **`1,943.99 TF` FP8** (`98.2%` peak) | `0` spills · `1.50×`/`2.15×` vs `mma.sync` | `0x005a0d5a` (ABI 7, guarded) |
| **Hopper `sm_90a`** (H100 SXM) | `aasm_sm90a_tma_bulk_copy` (`4 MB`) | `UTMALDG` + `mbarrier::complete_tx` | **`1,372.48 GB/s`** (`0` mismatches) | `memcheck: 0` | `0x005a0d5a` (`ctrl_word_patchable=False`) |
| **Blackwell `sm_120a`** (RTX 5090) | `probe_mma_fp4_f32` (NVFP4) | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | **`2,012.94 TFLOPS` (2.01 PFLOPS)** | `4.0×` FP8 · `memcheck: 0` | `0x0600780a` (**ABI 8**, guarded) |
| **Blackwell `sm_120a`** (RTX 5090) | `aasm_fp8_gemm_e4m3_f32` (`4096³`) | `QMMA.16832.F32.E4M3` + `cp.async` | **`385.34 TFLOPS`** (`504.64 TF` probe) | `max_abs_err = 0.0` · `memcheck: 0` | `0x06007802` (**ABI 8**, guarded) |
| **Blackwell `sm_100a`** (B200 `1kW`) | `aasm_sm100a_tmem_roundtrip` | `UTCATOMSWS` + `STTM` / `LDTM` (256 KB TMEM) | **`128/128` lanes bit-exact** (`0` TMEM leak) | `memcheck: 0` · 12 regs | `0x0600640a` (**ABI 8**, guarded) |
| **Blackwell `sm_100a`** (B200 `1kW`) | `probe_tcgen05_mma_f16_f32` / `fp8` | `UTCHMMA` / `UTCQMMA` (128×256 TMEM) | **`2,197.03 TF` FP16 (`97.6%`)** / **`4,409.29 TF` FP8 (`98.0%`)** | **`3.96×`/`4.29×` vs `mma.sync`** · `memcheck: 0` | `0x0600640a` (**ABI 8**, guarded) |

### 1c. Track 2 — Whole-Model Pure-PTX `Qwen3.5-0.8B` Scaling Across All 7 GPUs (`tg128`, 4 Prompts)

One unified multi-SM pure-PTX generator (`28`–`170` cooperative CTAs, `0` PyTorch/cuBLAS/Triton, `0` bit diffs across all `497.61M` lossless BF16 weights, `compute-sanitizer --tool memcheck: 0 errors` on all 7 GPUs):

| GPU (CTAs) | `v10.4` W4A16 Pure-MTP (`avg` / `peak`) | `v10.4-Hybrid` W4A16 (`avg` / `peak`) | `v8.2` Lossless BF16 Pure-MTP (`avg` / `peak`) | `v8.2-Hybrid` Lossless BF16 (`avg` / `peak`) | Greedy Parity (`129/129`) |
|---|---:|---:|---:|---:|---|
| **RTX 3060** (28) | `986.4` / `1,102.8` tok/s | `1,204.8` / `1,671.7` tok/s | `561.6` / `625.5` tok/s | `643.1` / `876.7` tok/s | `16/16` prompts exact |
| **A100 SXM4** (108) | `1,256.4` / `1,385.2` tok/s | `1,457.2` / `1,995.0` tok/s | `693.9` / `801.1` tok/s | `913.7` / `1,322.0` tok/s | `16/16` prompts exact |
| **RTX 3090** (82) | `1,412.5` / `1,560.1` tok/s | `1,659.3` / `2,282.0` tok/s | `765.1` / `870.9` tok/s | `978.7` / `1,424.7` tok/s | `16/16` prompts exact |
| **RTX 4090** (128) | `1,985.2` / `2,191.0` tok/s | `2,359.9` / `3,255.6` tok/s | `1,093.5` / `1,249.6` tok/s | `1,403.5` / `2,029.2` tok/s | `16/16` prompts exact |
| **B200 `1kW`** (148) | `2,034.7` / `2,230.9` tok/s | `2,397.9` / `3,328.4` tok/s | `1,272.8` / `1,447.3` tok/s | `1,693.2` / `2,448.8` tok/s | `16/16` prompts exact |
| **H100 SXM** (132) | `2,118.5` / `2,318.8` tok/s | `2,477.3` / `3,415.6` tok/s | `1,220.3` / `1,391.6` tok/s | `1,622.4` / `2,343.6` tok/s | `15/16` exact *(1-ULP atomic tie on `v8.2-H` `warp` tok 66)* |
| **RTX 5090** (170) | **`2,266.1` / `2,502.5` tok/s** | **`2,669.2` / `3,664.9` tok/s** | **`1,318.6` / `1,500.0` tok/s** | **`1,724.0` / `2,487.4` tok/s** | `15/16` exact *(1-ULP atomic tie on `v10.4-H` `json` tok 13)* |

> **Why RTX 5090 beats H100/B200 on 0.8B `B=1` decode:** At `264 MB` (`W4A16`), `Qwen3.5-0.8B` is latency-, SM-parallelism-, and L2-cache-sensitive; RTX 5090 combines **170 SMs** (vs 132/148), higher boost clocks (`>2.7 GHz`), `96 MB` L2, and `0.401 µs` graph launch, reaching **`3,664.9 tok/s` (`0.273 ms/tok`)**. On larger models (`≥7B`), H100 (`2.85 TB/s`) and B200 (`6.0 TB/s`) dominate by HBM bandwidth.

### 1d. Track 3 — Whole-Model Pure-PTX `DINOv2-ViT-B/14` (`518×518`, `B=8`) vs PyTorch / `torch.compile` Across All 7 GPUs

| GPU (`SM`) | PyTorch Eager+CUDAGraph (`B=8`) | `torch.compile(max-autotune)` (`B=8`) | `aasm-vit` Strict FP32-acc (`cos=0.999999`) | `aasm-vit` `HMMA.F16` (`cos≥0.999963`) | `aasm-vit` vs `torch.compile` | Architectural Finding |
|---|---:|---:|---:|---:|---:|---|
| **RTX 3060** (`sm_86`) | `69.67 img/s` (`21.2 TF`) | `69.43 img/s` (`21.1 TF`) | **`75.39 img/s` (`22.9 TF`)** | **`108.82 img/s` (`33.1 TF`)** | **`1.09×` / `1.57×`** | Beats PyTorch in both lanes (`memcheck: 0`) |
| **RTX 3090** (`sm_86`) | `159.34 img/s` (`48.5 TF`) | `158.52 img/s` (`48.2 TF`) | **`171.54 img/s` (`52.2 TF`)** | **`208.94 img/s` (`63.6 TF`)** | **`1.08×` / `1.32×`** | Beats PyTorch in both lanes (`memcheck: 0`) |
| **A100 SXM4** (`sm_80`) | `291.04 img/s` (`88.5 TF`) | `290.31 img/s` (`88.3 TF`) | **`297.28 img/s` (`90.4 TF`)** | **`305.37 img/s` (`92.9 TF`)** | **`1.02×` / `1.05×`** | Beats datacenter cuBLAS + SDPA (`memcheck: 0`) |
| **RTX 4090** (`sm_89`) | `398.82 img/s` (`121.3 TF`) | `393.80 img/s` (`119.8 TF`) | **`433.67 img/s` (`131.9 TF`)** | **`599.90 img/s` (`182.5 TF`)** | **`1.10×` / `1.52×`** | Beats PyTorch + `torch.compile` by `1.52×` (`memcheck: 0`) |
| **RTX 5090** (`sm_120a`) | `520.80 img/s` (`158.4 TF`) | `521.19 img/s` (`158.5 TF`) | **`562.36 img/s` (`171.1 TF`)** | **`726.92 img/s` (`221.1 TF`)** | **`1.08×` / `1.40×`** | Beats CUDA 13.2 PyTorch by `1.40×` (`memcheck: 0`) |
| **H100 SXM** (`sm_90a`) | `1,111.35 img/s` (`338.1 TF`) | — | `634.93 img/s` (`193.2 TF`) | `708.02 img/s` (`215.4 TF`) | `0.64×` *(legacy `mma.sync`)* | Proves Hopper compute GEMMs need `wgmma` (`972 TF` vs `646 TF`) |
| **B200 `1kW`** (`sm_100a`) | `1,795.72 img/s` (`546.3 TF`) | `1,722.27 img/s` (`523.9 TF`) | `731.05 img/s` (`222.4 TF`) | `770.20 img/s` (`234.3 TF`) | `0.45×` *(legacy `mma.sync`)* | Proves B200 compute GEMMs need `tcgen05` (`2,197 TF` vs `554 TF`) |

---

## 2. Detailed RTX 3060 Baseline — `Qwen/Qwen3.5-0.8B` (1× RTX 3060, `tg128`)

Empirical ceilings measured on a **single NVIDIA GeForce RTX 3060 12 GiB** (GA106, SM 8.6, 28 SMs): `329.5 GB/s` STREAM (`213.3 tok/s` uncompressed BF16 ceiling), `25.5–26.1 TFLOPS` FP32-acc TC, `50.6–56.3 TFLOPS` FP16-acc TC, `2.25 MB` L2.

24 hybrid layers (18× Gated DeltaNet linear recurrence + 6× Full Attention, 248,320 vocab, native `mtp.layers.0`), executed in **one cooperative GPU launch** linking only `libcuda.so.1`, `libc`, and `libm` (5-run medians across 4 diverse prompts: `json`, `code`, `tech`, `warp`).

| Engine / Version | Math Lane | Best `tg128` (`tok/s`) | Range Across 4 Prompts | `ms/tok` | vs. `llama.cpp` BF16 | vs. `llama.cpp` Q4_K_M | Verification |
|---|---|---:|---|---:|---:|---:|---|
| HF PyTorch + Hub Kernels | Uncompressed BF16 | `31.65` | — | `31.60` | `0.20×` | `0.09×` | Warmed median |
| `llama.cpp` (CUDA Graphs + FA) | Uncompressed BF16 (`1.44 GiB`) | `155.05` | — | `6.45` | `1.00×` | `0.44×` | `llama-bench -ngl 99 -fa 1 -p 0 -n 128 -r 5` |
| `Luce-Org/lucebox` | Uncompressed BF16 (`1.50 GB`) | `158.21` | — | `6.32` | `1.02×` | `0.45×` | Exact 128 decode steps |
| **`aasm` v2.1** (Pure PTX Lossless) | **`same-math` (100% Bit-Exact BF16)** | `294.82` | — | `3.39` | `1.90×` | `0.84×` | `0` bit diffs / 497.61M weights · `0` sanitizer errors |
| `llama.cpp` (CUDA Graphs + FA) | `Q4_K_M` (`511.5 MiB`) | `349.92` | — | `2.86` | `2.26×` | `1.00×` | `llama-bench -ngl 99 -fa 1 -p 0 -n 128 -r 5` |
| **`aasm` v3** (Pure PTX W4A16) | `contract-fork` (`Q4_g128`, `B=1`) | `567.99` | — | `1.76` | `3.66×` | `1.62×` | `0` spills · `memcheck: 0` · `racecheck: 0` |
| **`aasm` v8.2** (**Pure-MTP Lossless**) | **`same-math` (100% Bit-Exact BF16 + `tree10_d4` MTP)** | **`625.49`** | `442.80`–`625.49` *(avg `561.55`)* | **`1.599`** | **`4.03×`** | **`1.79×`** | **`0` bit diffs / 497.61M weights** · `129/129` exact all 4 prompts · `0` sanitizer errors |
| **`aasm` v8.2-Hybrid** (**Tree + Suffix Lossless**) | **`same-math` (100% Bit-Exact BF16 + `tree7_d3` + Longest-Suffix)** | **`876.69`** | `447.47`–`876.69` *(avg `643.06`)* | **`1.141`** | **`5.65×`** | **`2.51×`** | **`0` bit diffs / 497.61M weights** · `129/129` exact all 4 prompts · `0` sanitizer errors |
| **`aasm` v10.4** (**Pure-MTP W4A16**) | `contract-fork` (`Q4_g128` + `tree7_d3`, `r0=48K/16K`) | **`1,102.83`** *(t8: `1,160.99`)* | `827.50`–`1,102.83` *(avg **`986.43`**)* | **`0.907`** | **`7.11×`** | **`3.15×`** | **`129/129` exact all 4 prompts** · **`34.8×` PyTorch** · `memcheck/synccheck/racecheck: 0` |
| **`aasm` v10.4-Hybrid** (**Tree + Suffix W4A16**) | `contract-fork` (`Q4_g128` + `tree7_d3` + 16-node Longest-Suffix) | **`1,671.73`** | `792.38`–`1,671.73` *(avg **`1,204.77`**)* | **`0.598`** | **`10.78×`** | **`4.78×`** | **`129/129` exact all 4 prompts** · **`52.8×` PyTorch** · `memcheck/synccheck/racecheck: 0` |

**Key techniques behind `v8.2` & `v10.4`:**
- **28-CTA Full-SM Pipelined DeltaNet:** All 28 SMs stream `dn_state` with 2× software-pipelined prefetch and interleaved warp shuffles, cutting DeltaNet time `-41%` (`577 → 339 µs/step`).
- **Zero-Tail QKV + Zero-Imbalance Split-K=4 + Single-Op `acq_rel` Barriers:** Cooperative 4-warp SMEM remainder waves, Split-K=4 `O_proj`/`mtp.fc` (W4A16), and eliminated `init_r`/`v_emb`/`mf_g`/`lm2` barriers cut GridSyncs `-33.5%` (`391 → 260 µs/step`).
- **Asymmetric Round-0 Draft Vocab (`48K/16K`) + `tree7_d3` + Pure-PTX Longest-Suffix:** Pure-MTP averages **`986.43 tok/s`** (`2.81 ms/step`) across all 4 prompts; adding the `< 0.2 µs` in-kernel Longest-Suffix matcher (`L ∈ [3..16]`) lifts the 4-prompt average to **`1,204.77 tok/s`** (`1,671.73 tok/s` peak) while preserving `129/129` exact greedy parity.
- **12-Bit MMA-Native Lossless BF16 (`v8.2`) + `0x6400` Q8 Exact `lm_head`:** `99.9596%` of weights satisfy `FP16(16 * w) / 16.0 == w` bit-identically (`12.039 bpw` with CSR escapes), paired with 1-instruction `prmt.b32` Cauchy-Schwarz pruning + exact full-BF16 verification (`837 µs/step`).

---

## 3. Whole-Model Vision Transformer — `DINOv2-ViT-B/14` (`518×518`, 1× RTX 3060)

Real pretrained Meta `vit_base_patch14_reg4_dinov2.lvd142m` (`86.6M` params, 12 layers, `D=768`, 12 heads, `MLP=3072`, `N=1,374` tokens, `304.2 GFLOPs/img`). All 7 kernels emitted in raw SM86 PTX with `0` register spills and executed in a single CUDA Graph (`0` PyTorch, `0` cuBLAS, `0` cuDNN, `0` Triton).

| Engine / Version | Math Lane | `B=1` (`img/s`) | `B=8` (`ms/img`) | `B=8` (`img/s`) | `B=8` TFLOPS | vs. `torch.compile` (`B=8`) | `cos_sim` vs. `timm` FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch Eager (`cuBLAS + SDPA`) | FP16 / FP32-acc | `62.16` | `14.399` | `69.45` | `21.13` | `1.00×` | `0.999999` |
| `torch.compile(mode="max-autotune")` | FP16 / FP32-acc | `62.12` | `14.402` | `69.43` | `21.12` | `1.00×` | `0.999999` |
| PyTorch Eager + CUDA Graph | FP16 / FP32-acc | `63.05` | `14.354` | `69.67` | `21.19` | `1.00×` | `0.999999` |
| **`aasm-vit` v1** (`128×64`, `ptxas -O3`) | **`same-math` (Strict FP32-acc)** | `67.02` | `14.133` | `70.76` | `21.52` | `1.02×` | **`0.999999`** |
| **`aasm-vit` v1 + Direct SASS** (`hmma_yield`) | **`same-math` (ELF binary patch)** | `68.03` | `13.594` | `73.56` | `22.38` | `1.06×` | **`0.999999`** |
| **`aasm-vit` v1.1** (`128×128`, 3-stage `cp.async`) | **`same-math` (Strict FP32-acc)** | `65.57` | **`13.264`** | **`75.39`** | **`22.93`** (`89.9%` of cap) | **`1.09×`** | **`0.999999`** |
| **`aasm-vit` v2.1** (`128×128`, `HMMA.F16`) | `contract-fork` (`HMMA.F16` + FP32 epilogue) | **`97.17`** | **`9.189`** | **`108.82`** | **`33.10`** (`64.9%` of 51 peak) | **`1.57×`** (`1.54×` soaked) | **`0.999963`** |

### Direct SM86 ELF SASS Binary Patching (`primitives.sass_hmma`)

- **2 CTAs/SM (`aasm-vit` v1, `BN=64`):** `ptxas -O3` sets `yield=1` (no-yield) on all 244 `HMMA.16816.F32` words, starving the peer warp in each SM sub-partition during 16-cycle `HMMA` latency. Clearing bit `[45]` (`hmma_yield`) in place beat `ptxas -O3` by **`+4.02%` (`113.306 → 108.755 ms`, 4/4 ABAB wins)** with `cos_sim = 0.999999` unchanged.
- **1 CTA/SM (`aasm-vit` v1.1 / v2.1, `BN=128`):** With only 1 resident warp per sub-partition, there is no peer warp to swap to — forcing `yield=0` adds overhead (`-2.23%`), while `BN=128` tile reuse directly hits `89.9%` of the FP32-acc wall (`v1.1`) and `33.10 TFLOPS` (`v2.1`).
- **Automatic Hazard Gate:** Aggressive stall-tightening (`ldsm_tight`) caused `cos_sim = 0.202504` drift and was automatically rejected by the numerical verifier.

---

## 4. Multi-Archetype Fused PTX Kernels (Cold-L2, `same-math`)

All 7 kernel benchmarks below passed `same-math` equivalence (`max_abs ≤ 1.7e-6`), `compute-sanitizer --tool memcheck` (`0` errors), `0` register spills, and interleaved ABAB timing with 24 MB cold-L2 flushes:

| Archetype | Workload | `torch.compile` *(max-autotune)* | Raw SM86 PTX (`aasm`) | Speedup *(95% CI)* | % GDDR6 SOL |
|---|---|---:|---:|---:|---:|
| Hybrid LLM | `Qwen3.5-0.8B` All 18 GDN Layers (`B=1`, +CUDA Graph) | `1.521 ms` | **`0.142 ms`** | **`10.83×`** `[10.56, 11.07]` | **81.8%** |
| Hybrid LLM | `Qwen3.5-0.8B` Single GDN Layer (`B=16`, cold L2) | `0.192 ms` | **`0.106 ms`** | **`1.89×`** `[1.85, 1.91]` | **97.9%** |
| Vision (DINO) | `DINOv3` Fused `LayerScale + Residual + LN` (`B=8`) | `0.731 ms` | **`0.310 ms`** | **`2.39×`** `[2.31, 2.46]` | **99.0%** |
| Vision (DINO) | `DINOv3` Fused `QKV Unpack + 2D Axial RoPE` (`B=8`) | `1.076 ms` | **`0.489 ms`** | **`2.34×`** `[2.23, 2.42]` | **94.5%** |
| Diffusion DiT | `DiT/Flux` Fused `AdaLN-Zero` (`B=4, N=4096, D=1024`) | `0.870 ms` | **`0.407 ms`** | **`2.22×`** `[2.15, 2.26]` | **100.2%** |
| Diffusion VAE | `AutoencoderKL` Fused `GroupNorm + SiLU` (`B=2, C=256`) | `0.811 ms` | **`0.303 ms`** | **`2.68×`** `[2.68, 2.69]` | **~100%** (2-pass) |
| Modern CNN | `ConvNeXt-Small` Coalesced NHWC `7×7` DWConv (`C=768`) | `0.227 ms` *(cuDNN: `0.134`)* | **`0.054 ms`** | **`4.27×`** *(2.49× cuDNN)* | bit-exact (`0.0`) |

---

## 5. Honesty Gate — Rejected AWQ 3-Bit (`Qwen3.5-0.8B`)

Before writing any 3-bit assembly kernel, we evaluated AWQ-calibrated `Q3_g64` perplexity and greedy generation quality (`megakernel/tools/check_awq_q3_honesty.py`):

| Quantization | Mean PPL | Delta vs. BF16 | Greedy Generation Quality | Shipped? |
|---|---:|---:|---|---|
| **BF16 Lossless (`aasm` v8.2)** | **`17.807`** | `0.0%` | Bit-identical to PyTorch BF16 | **YES (`625.49` Pure / `876.69` Hybrid)** |
| **`Q4_g128` (`aasm` v10.4)** | **`18.991`** | `+6.6%` | Fluent, coherent across all prompts | **YES (`1,102.83` Pure / `1,671.73` Hybrid)** |
| AWQ `Q3_g64` MLP + `Q4_g128` Attn | `23.528` | `+32.1%` | Severe degradation | **NO (Rejected)** |
| AWQ `Q3_g64` All Layers | `27.773` | `+56.0%` | Total `-\n-\n-` repetition collapse | **NO (Rejected)** |

We do not ship degraded quantization checkpoints to inflate headline `tok/s`.

---

## 6. Methodology & Sanitizer Checklist

Every promoted benchmark in this repository enforces:
1. **Same physical GPU** for baseline and candidate (`interleaved A/B/A/B` trials where thermal drift can matter).
2. **Cold-L2 flushes (`>8× L2`)** for memory-bound kernel benchmarks so L2 hits never masquerade as DRAM bandwidth.
3. **Full sanitizer sweeps:** `compute-sanitizer --tool memcheck`, `racecheck`, `synccheck`, and `initcheck` (`0` errors).
4. **Zero-dependency mathematical self-tests:** `aasm primitives --verify` proves all 3,840 BF16 12-bit states, all 256 `0x6400` Q8 states, SM86 23-bit control-code roundtrips, and ViT PTX emission.

For full prompt-by-prompt tables and file links, see [megakernel/RESULTS-APOTHEOSIS.md](../megakernel/RESULTS-APOTHEOSIS.md).
