# `anything-assembly` (`aasm`) — Project Apotheosis Results (Single-GPU, Zero-PCIe)

**What this is:** Complete neural networks (`Qwen/Qwen3.5-0.8B` hybrid LLM and Meta `DINOv2-ViT-B/14` vision foundation model) rewritten from scratch into raw NVIDIA Ampere (`SM 8.6`) PTX assembly and directly patched SM86 SASS machine code — running with **`0` PyTorch, `0` CUDA C++, `0` cuBLAS, `0` cuDNN, `0` Triton, `0` `libcudart`, and `0` PCIe/multi-GPU dependency**. Every binary links **only** `libcuda.so.1`, `libc`, and `libm`.

**Hardware (100% Single-GPU):** 1× NVIDIA GeForce RTX 3060 12 GiB (GA106, SM 8.6, 28 SMs).
- **Measured DRAM STREAM bandwidth:** `329.5 GB/s` → hard uncompressed BF16 1-GPU decode ceiling for `Qwen3.5-0.8B` (`1.545 GB/tok`) = **`213.3 tok/s`**.
- **Measured Compute Ceilings:** `25.5 TFLOPS` FP16×FP16→FP32 Tensor Core (GeForce Ampere 2:1 consumer cap) and `51.0 TFLOPS` FP16×FP16→FP16 Tensor Core.

---

## 1. Hybrid LLM Decode — `Qwen/Qwen3.5-0.8B` (1× RTX 3060, Zero PCIe, `tg128`)

24 hybrid layers (18× Gated DeltaNet + 6× Full Attention, 248,320 vocab, native `mtp.layers.0`), executed in **one single cooperative GPU launch** (`0` CPU round-trips). All speeds are 5-run medians on GPU 2 (`tg128`).

### Master Single-GPU Scoreboard

| Engine / Version | Math Lane | Best `tg128` (`tok/s`) | `ms/tok` | `%` BF16 SOL | vs `llama.cpp` BF16 | vs `llama.cpp` Q4_K_M | Verification |
|---|---|---:|---:|---:|---:|---:|---|
| **HF PyTorch + Hub Kernels** | Uncompressed BF16 | `31.65` | `31.60` | `14.8%` | `0.20×` | `0.09×` | Warmed median, GPU 2 |
| **`llama.cpp`** (CUDA Graphs + FA) | Uncompressed BF16 (`1.44 GiB`) | `155.05` | `6.45` | `72.7%` | `1.00×` | `0.44×` | `llama-bench -ngl 99 -fa 1 -p 0 -n 128 -r 5` |
| **`Luce-Org/lucebox`** | Uncompressed BF16 (`1.50 GB`) | `158.21` | `6.32` | `74.2%` | `1.02×` | `0.45×` | Exact 128 decode steps, GPU 2 |
| **`aasm` v2.1** (Pure PTX Lossless) | **100% Bit-Exact Lossless BF16** | `294.82` | `3.39` | `138.2%` | `1.90×` | `0.84×` | `0` bit diffs / 497.61M weights, `memcheck: 0`, `racecheck: 0` |
| **`llama.cpp`** (CUDA Graphs + FA) | `Q4_K_M` (`511.5 MiB`) | `349.92` | `2.86` | `164.1%` | `2.26×` | `1.00×` | `llama-bench -ngl 99 -fa 1 -p 0 -n 128 -r 5` |
| **`aasm` v3** (Pure PTX W4A16) | `Q4_g128` (`B=1`, non-spec) | `567.99` | `1.76` | `266.3%` | `3.66×` | `1.62×` | `0` spills, `memcheck: 0`, `racecheck: 0` |
| **`aasm` v8.1** (Apotheosis Lossless) | **100.000% Bit-Exact Lossless BF16** + `mma.sync` Spec Tree | `579.66` (`410.39`–`579.66`) | `1.725` | `271.8%` | `3.74×` | `1.66×` | `0` bit diffs / 497.61M weights, `32/32` exact vs HF BF16, `0` sanitizer errors |
| **`aasm` v8.2** (**Pure-MTP Lossless**) | **100.000% Bit-Exact Lossless BF16** (`tree10_d4`, 28-CTA DN, `V=32K`) | **`625.49`** (`442.80`–`625.49`, avg `561.55`) | **`1.599`** | **`293.2%`** | **`4.03×`** | **`1.79×`** | **`0` bit diffs / 497.61M weights**, **`129/129` exact all 4 prompts**, `memcheck/synccheck/racecheck: 0` |
| **`aasm` v8.2-Hybrid** (**Tree + Suffix Lossless**) | **100.000% Bit-Exact Lossless BF16** (`tree7_d3` + 16-node Longest-Suffix `L≥4`) | **`876.69`** (`447.47`–`876.69`, avg `643.06`) | **`1.141`** | **`411.0%`** | **`5.65×`** | **`2.51×`** | **`0` bit diffs / 497.61M weights**, **`129/129` exact all 4 prompts**, `memcheck/synccheck: 0` |
| **`aasm` v4** (Pure PTX W4A16 + MTP) | `Q4_g128` + linear `mtp.layers.0` | `973.17` (`712.54`–`973.17`) | `1.028` | `456.3%` | `6.28×` | `2.78×` | `129/129` exact vs v3, `memcheck: 0`, `racecheck: 0` |
| **`aasm` v10.3** (Apotheosis W4A16) | `Q4_g128` + `mma.sync` Spec Tree | `1,054.85` (`675.03`–`1,054.85`) | `0.948` | `494.6%` | `6.80×` | `3.01×` | `129/129` exact all 4 prompts, `memcheck: 0`, `racecheck: 0` |
| **`aasm` v10.4** (**Pure-MTP W4A16**) | `Q4_g128` (`tree7_d3`, `r0=48K/16K`, 28-CTA DN, Zero-Tail QKV, Split-K=4) | **`1,102.83`** (`827.50`–`1,102.83`, avg **`986.43`**; `tree8_d4` `json`: **`1,160.99`**) | **`0.907`** *(avg `1.014`)* | **`517.0%`** | **`7.11×`** | **`3.15×`** | **`129/129` exact all 4 prompts**, **`34.8×` PyTorch**, `memcheck/synccheck/racecheck: 0` |
| **`aasm` v10.4-Hybrid** (**Tree + Suffix W4A16**) | `Q4_g128` (`tree7_d3` + 16-node Longest-Suffix `L≥3`, `r0=48K/16K`) | **`1,671.73`** (`792.38`–`1,671.73`, avg **`1,204.77`**) | **`0.598`** *(avg `0.830`)* | **`783.7%`** | **`10.78×`** | **`4.78×`** | **`129/129` exact all 4 prompts**, **`52.8×` PyTorch**, `memcheck/synccheck/racecheck: 0` |

> **Key Milestone:** On 1× RTX 3060 with zero PCIe traffic:
> - **Pure-MTP (zero suffix drafting):** **`aasm` v10.4** averages **`986.43 tok/s`** across all 4 prompts (`827.50` `warp` to `1,102.83` `json`; `1,160.99` on `tree8_d4`) — **`2.82×–3.32×` faster than `llama.cpp Q4_K_M`**, while **`aasm` v8.2** runs **100.000% bit-exact lossless BF16** at **`561.55 tok/s` avg / `625.49` peak** (**`1.60×–1.79×` faster than `llama.cpp Q4_K_M`** and **`4.03×` faster than `llama.cpp BF16`**).
> - **Unified Hybrid (Pure-PTX Longest-Suffix + Beam-Tree fallback):** **`aasm` v10.4-Hybrid** averages **`1,204.77 tok/s`** and peaks at **`1,671.73 tok/s`** (`0.598 ms/tok` — **`4.78×` `llama.cpp Q4_K_M`**, **`10.78×` `llama.cpp BF16`**), while **`aasm` v8.2-Hybrid** reaches **`876.69 tok/s`** (**`5.65×` `llama.cpp BF16`**) in 100.000% bit-exact lossless BF16 — all with `129/129` exact greedy parity.

### Multi-Prompt Breakdown (Single GPU 2, `tg128`, 5-Run Medians, All `129/129` Exact)

| Prompt | Domain | `v8.2` Pure-MTP Lossless (`tree10_d4`) | `v8.2-Hybrid` Lossless (`tree7_d3+sfx4`) | `v10.4` Pure-MTP W4A16 (`tree7_d3`) | `v10.4-Hybrid` W4A16 (`tree7_d3+sfx3`) | `v10.4-Hybrid` vs `llama.cpp` Q4_K_M |
|---|---|---:|---:|---:|---:|---:|
| `warp` | Technical prose | `442.80` (`2.37t/st`) | `447.47` (`2.21t/st`) | **`827.50`** (`2.33t/st`) | `792.38` *(sfx4: `809.49`)* | `2.26×` *(Pure: `2.36×`)* |
| `tech` | Architecture Q&A | `582.69` (`3.12t/st`) | **`876.69`** (`4.41t/st`) | **`1,009.42`** (`2.84t/st`) | **`1,671.73`** (`4.92t/st`) | **`4.78×`** *(10.78× BF16)* |
| `code` | Python code gen | **`625.49`** (`3.37t/st`) | `614.70` (`3.05t/st`) | **`1,005.97`** (`2.84t/st`) | **`1,239.20`** (`3.56t/st`) | **`3.54×`** *(7.99× BF16)* |
| `json` | Structured JSON | `595.22` (`3.20t/st`) | **`633.39`** *(t8+sfx3: `660.51`)* | **`1,102.83`** *(t8: `1,160.99`)* | **`1,115.76`** *(t8+sfx4: `1,226.79`)* | **`3.19×`** *(t8+sfx4: `3.51×`)* |
| **4-Prompt Avg** | — | **`561.55 tok/s`** | **`643.06 tok/s`** | **`986.43 tok/s`** | **`1,204.77 tok/s`** | **`3.44×`** *(7.77× BF16)* |

### How `v10.4` and `v8.2` Work

1. **28-CTA Full-SM Pipelined DeltaNet (`-41%` DeltaNet Time, `577 → 339 µs`):**
   - Stage 2 partitions all 128 16-row `dn_state` blocks across **all 28 SMs** (4–5 blocks/CTA instead of 8 on 16 SMs), with 2× software-pipelined `ld.global.cs.v4.f32` prefetch overlapping the next block's DRAM read across the current block's recurrence and interleaved `stk`/`sqv` warp-shuffle reductions.
2. **Zero-Tail Cooperative QKV + Zero-Imbalance Split-K=4 + Deleted Syncs (`-33.5%` GridSync Time, `391 → 260 µs`):**
   - `emit_mma_w4_k1024` runs 4-warp cooperative Split-K=4 in SMEM for remainder tiles (`QKVZBA` & `QKV`), `emit_mma_w4_splitk7_n1024` uses Zero-Imbalance Split-K=4 (`7 CTAs/slice`) for `K=2048` (`O_proj` / `mtp.fc`), `grid_sync` uses single-op `atom.global.acq_rel.gpu.add.u32`, and per-step `init_r`, `v_emb`, `mf_g`, and `lm2` barriers are eliminated.
3. **Asymmetric Round-0 Draft Vocab (`r0=49,152 / r1..2=16,384`) + 3-Round `tree7_d3`:**
   - Covers `96.1%–100.0%` of generated token IDs on Round 0 for only `+25 µs/step` while dropping a full MTP round (`-220 µs/step`), pushing `v10.4` Pure-MTP to `2.81 ms/step` (`827.50–1,102.83 tok/s`, `986.43 avg`).
4. **Unified Hybrid Tree + Pure-PTX Longest-Suffix Drafter (`v10.4-Hybrid` & `v8.2-Hybrid`):**
   - In-kernel `CTA 0` backward scanner (`< 0.2 µs`) finds the longest matching historical suffix (`L ∈ [3..16]`, ties broken by recency); on hit it bypasses MTP completely and verifies a 16-token chain in one pass, and on miss seamlessly runs the full beam tree with split Stage-2 DeltaNet dispatch (zero overhead on novel prose).
5. **12-Bit MMA-Native Lossless BF16 (`v8.2` — `0` Bit Diffs Across 497,614,848 Weights) + `0x6400` Q8 `LM_Head`:**
   - `99.9596%` of `Qwen3.5-0.8B` body weights satisfy `FP16(16*w)/16 == w` bit-identically (`12.039 bpw` including CSR sparse escapes for the `0.0404%` outliers), paired with 1-instruction `prmt.b32` Q8_g128 Cauchy-Schwarz pruning and exact full-BF16 survivor verification (`837 µs/step`).

---

## 2. Whole-Model Vision Foundation Model — `DINOv2-ViT-B/14` (`518×518`, 1× RTX 3060)

**Model:** Real pretrained Meta `vit_base_patch14_reg4_dinov2.lvd142m` (`86.6M` params, 12 Transformer blocks, `D=768`, 12 heads, `MLP=3072`, `518×518` input → `N=1,374` tokens, `304.2 GFLOPs/img`).
**Software Stack Deleted:** `0` PyTorch, `0` cuBLAS, `0` cuDNN, `0` Triton. All 7 kernels (PatchEmbed, 1-pass warp LayerNorm, QKV+scatter GEMM, pure-PTX `mma.sync` FlashAttention-2 with `ldmatrix.x4.trans` & online softmax, O+LayerScale+Residual GEMM, FC1+exact-`erf`-GELU GEMM, FC2+LayerScale+Residual GEMM) are emitted directly in raw SM86 PTX with **0 register spills** and executed inside a single CUDA Graph via `libcuda.so.1`.

### Verified Scoreboard (Exact Same GPU 2, `518×518`, `304.2 GFLOPs/img`)

| Engine / Version | Precision / Accumulation Lane | `B=1` (`ms/img`) | `B=1` (`img/s`) | `B=8` (`ms/batch`) | `B=8` (`ms/img`) | `B=8` (`img/s`) | `B=8` TFLOPS | vs `torch.compile` (`B=8`) | `cos_sim` vs `timm` FP32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **PyTorch Eager** (`cuBLAS + SDPA`) | FP16 / FP32-acc | `16.087` | `62.16` | `115.192` | `14.399` | `69.45` | `21.13` | `1.00×` | `0.999999` |
| **`torch.compile(mode="max-autotune")`** | FP16 / FP32-acc | `16.098` | `62.12` | `115.218` | `14.402` | `69.43` | `21.12` | `1.00×` | `0.999999` |
| **PyTorch Eager + CUDAGraph** | FP16 / FP32-acc | `15.860` | `63.05` | `114.834` | `14.354` | `69.67` | `21.19` | `1.00×` | `0.999999` |
| **`aasm-vit` v1** (`128×64`, `ptxas -O3`) | **Strict FP32-acc** (Same-Math) | `14.921` | `67.02` | `113.062` | `14.133` | `70.76` | `21.52` | `1.02×` | **`0.999999`** |
| **`aasm-vit` v1 + Direct SASS** (`hmma_yield`) | **Strict FP32-acc** (ELF binary patch) | `14.700` | `68.03` | `108.755` *(ABAB)* / `110.839` | `13.594` | `73.56` | `22.38` | `1.06×` | **`0.999999`** |
| **`aasm-vit` v1.1** (`128×128`, 3-stage `cp.async`) | **Strict FP32-acc** (Same-Math) | `15.251` | `65.57` | **`106.116`** | **`13.264`** | **`75.39`** | **`22.93`** (`89.9%` of 25.5 cap) | **`1.09×`** | **`0.999999`** |
| **`aasm-vit` v2** (`128×64`, `HMMA.F16`) | **Full-51-TFLOPS `HMMA.F16`** + FP32 epilogue/softmax | `10.680` | `93.63` | `82.271` | `10.284` | `97.24` | `29.58` | `1.40×` | `0.999963` |
| **`aasm-vit` v2.1** (`128×128`, `HMMA.F16`) | **Full-51-TFLOPS `HMMA.F16`** + FP32 epilogue/softmax | **`10.291`** (`10.553` soaked) | **`97.17`** | **`73.513`** (`74.922` soaked) | **`9.189`** | **`108.82`** | **`33.10`** (`64.9%` of 51 peak) | **`1.57×`** (`1.54×` soaked) | **`0.999963`** |

### Direct Raw SM86 ELF `.cubin` SASS Binary Scheduling Findings (`sass_hmma_optimize.py`)

We wrote a zero-dependency ELF64 `.cubin` patcher that decodes the 23-bit Ampere instruction scheduling control word (`stall [41:44]`, `yield [45]`, `wr_bar [46:48]`, `rd_bar [49:51]`, `wait [52:57]`, `reuse [58:61]`) directly in compiled `.text.*` machine code without re-running `ptxas`, gated by interleaved 4-round ABAB trials and `cos_sim >= 0.99995`:

- **2 CTAs/SM (`aasm-vit` v1, `BN=64`, 2 warps per SM sub-partition):** `ptxas -O3` sets `yield=1` (no-yield) on all 244 `HMMA.16816.F32` words, starving the second warp in each sub-partition during the 16-cycle `HMMA` latency. Clearing bit `[45]` (`hmma_yield`) in place beat `ptxas -O3` by **`+4.02%` (`113.306 ms → 108.755 ms`, 4/4 ABAB wins)** with **`cos_sim = 0.999999` unchanged** (`22.38 TFLOPS`).
- **1 CTA/SM (`aasm-vit` v1.1 / v2.1, `BN=128`, 48 KB SMEM, 1 warp per SM sub-partition):** With 1 resident warp per sub-partition, there is no peer warp to swap to — forcing `yield=0` adds scheduler overhead (`-2.23%` / `-1.39%`), while `BN=128`'s 2× tile reuse already hits **`22.93 TFLOPS` (`89.9%` of the 25.5 TFLOPS FP32-acc wall)** on `v1.1` and **`33.10 TFLOPS`** (`+7.6 TFLOPS` above the FP32-acc cap) on `v2.1`.
- **Automatic Hazard Gate:** An aggressive `ldsm_tight` stall-tightening policy introduced `cos_sim = 0.202504` drift on `v2` and was automatically rejected by the numerical verifier.

---

## 3. Zero-Compromise Honesty Gate — AWQ 3-Bit Evaluation (`Qwen3.5-0.8B`)

Before writing any 3-bit assembly kernel, we evaluated AWQ-calibrated 3-bit (`Q3_g64`) perplexity and greedy generation quality on `Qwen3.5-0.8B` (`megakernel/tools/check_awq_q3_honesty.py`):

| Quantization | Mean PPL | Delta vs BF16 | Greedy Generation Quality | Shipped? |
|---|---:|---:|---|---|
| **BF16 Lossless (`aasm` v8.2)** | **`17.807`** | `0.0%` | Exact bit-identical to PyTorch BF16 | **YES (`625.49` Pure / `876.69` Hybrid)** |
| **`Q4_g128` (`aasm` v10.4)** | **`18.991`** | `+6.6%` | Fluent, coherent across all prompts | **YES (`1,160.99` Pure / `1,671.73` Hybrid)** |
| AWQ `Q3_g64` MLP + `Q4_g128` Attn | `23.528` | `+32.1%` | Severe degradation | **NO (Rejected)** |
| AWQ `Q3_g64` All Layers | `27.773` | `+56.0%` | Total `-\n-\n-` repetition collapse | **NO (Rejected)** |

We refused to ship degraded 3-bit weights to chase a misleading speed headline.

---

## 4. Sanitizer & Unit Verification Summary

- **`aasm` v10.4 (Pure-MTP & Unified Hybrid W4A16):** `129/129` exact match on all 4 prompts (`warp`, `tech`, `code`, `json`), `compute-sanitizer --tool memcheck`: **0 errors**, `synccheck`: **0 errors**, `racecheck`: **0 hazards**.
- **`aasm` v8.2 (Pure-MTP & Unified Hybrid Lossless BF16):** `0` bit diffs across all `497,614,848` body weights, `32/32` exact token match vs Hugging Face PyTorch BF16, `129/129` exact across all 4 prompts, `memcheck`: **0 errors**, `synccheck`: **0 errors**, `racecheck`: **0 hazards**.
- **`aasm-vit` v1, v1+SASS, v1.1, v2.1 (DINOv2-ViT-B/14):** `0` register spills across all 7 kernels; `cos_sim = 0.999999` (FP32-acc lane) and `0.999963` (`HMMA.F16` lane) vs `timm` FP32; `memcheck`: **0 errors** on `v1+SASS`, `v1.1`, `v2.1`; `racecheck`: **0 errors, 0 warnings** (`v1` & `v2.1`); `synccheck` & `initcheck`: **0 errors**.
- **`aasm` Toolkit v2 Primitives:** `.venv/bin/python tests/test_cli_and_mcp.py` & `uv run aasm primitives --verify` — **PASSED** (verifies all 3,840 BF16 `FP16(16*w)/16` exact states, all 256 `0x6400` Q8 unpack states, SM86 23-bit control-code roundtrip, ViT PTX codegen, and MCP JSON-RPC contract with zero external dependencies).

---

## 5. Source Files

- **Track 1 (`v10.3` W4A16 MMA Tree):** [export_qwen35_w4_mma.py](tools/export_qwen35_w4_mma.py), [ptx_mma_lib.py](tools/ptx_mma_lib.py), [gen_qwen35_w4_mma_tree_ptx.py](tools/gen_qwen35_w4_mma_tree_ptx.py), [aasm_qwen35_tree.c](src/aasm_qwen35_tree.c)
- **Track 2 (`v8.1` Lossless BF16 MMA Tree):** [export_qwen35_lossless_mma.py](tools/export_qwen35_lossless_mma.py), [gen_qwen35_lossless_mma_tree_ptx.py](tools/gen_qwen35_lossless_mma_tree_ptx.py)
- **Track 3 (`aasm-vit` DINOv2 + SM86 SASS Scheduler):** [export_dinov2.py](tools/export_dinov2.py), [gen_dinov2_mma_ptx.py](tools/gen_dinov2_mma_ptx.py), [aasm_dinov2.c](src/aasm_dinov2.c), [bench_dinov2_pytorch.py](tools/bench_dinov2_pytorch.py), [sass_hmma_optimize.py](tools/sass_hmma_optimize.py)
- **Track 4 (AWQ Q3 Honesty Gate):** [check_awq_q3_honesty.py](tools/check_awq_q3_honesty.py)
- **Track 5 (`aasm` Toolkit v0.3.0 Multi-Arch Primitives):** [primitives/](../src/anything_assembly/primitives/), [cli.py](../src/anything_assembly/cli.py), [SKILL.md](../skills/anything-assembly/SKILL.md), [tests/](../tests/)

---

## 6. Multi-GPU Scaling Verification (`aasm` v0.3.0 — 7 Live NVIDIA GPUs, `SM 8.0` – `SM 12.0a`)

Both the `Qwen3.5-0.8B` megakernel (`28`–`170` CTAs) and `aasm-vit` (`DINOv2-ViT-B/14`) plus native generation-specific PTX kernels (`primitives/arch_kernels.py`) were verified live across 7 single-GPU targets (`0` `compute-sanitizer --tool memcheck` errors everywhere):

| GPU (`SM`, SMs) | Cold DRAM BW | Native Gen-Specific TC PTX Peak | `Qwen3.5-0.8B` W4A16 (`Pure` / `Hybrid` peak) | `Qwen3.5-0.8B` Lossless BF16 (`Pure` / `Hybrid` peak) | `DINOv2` `B=8` `aasm-vit` (`FP32` / `FP16`) vs `torch.compile` |
|---|---:|---|---:|---:|---|
| **RTX 3060** (`sm_86`, 28) | `329.5 GB/s` | `51.0 TF` (`HMMA.F16`) · `+4.02%` SASS patch | `986` / **`1,672`** tok/s | `562` / **`877`** tok/s | **`75.4` / `108.8`** (`1.09×` / `1.57×`) |
| **A100 SXM4** (`sm_80`, 108) | `1,328.7 GB/s` | `301.2 TF` (`HMMA.F16`, `96.5%` peak) | `1,256` / **`1,995`** tok/s | `694` / **`1,322`** tok/s | **`297.3` / `305.4`** (`1.02×` / `1.05×`) |
| **RTX 3090** (`sm_86`, 82) | `833.3 GB/s` | `166.1 TF` (`HMMA.F16`) · `244w` SASS patch (`-1.55%`) | `1,413` / **`2,282`** tok/s | `765` / **`1,425`** tok/s | **`171.5` / `208.9`** (`1.08×` / `1.32×`) |
| **RTX 4090** (`sm_89`, 128) | `901.7 GB/s` | `361.9 TF` FP8 probe · `260.6 TF` FP8 GEMM · `255w` Ada SASS patch | `1,985` / **`3,256`** tok/s | `1,093` / **`2,029`** tok/s | **`433.7` / `599.9`** (`1.10×` / `1.52×`) |
| **H100 SXM** (`sm_90a`, 132) | `2,850.7 GB/s` | **`971.6 TF` FP16 / `1,944.0 TF` FP8 (`wgmma`, `98.2%`)** · TMA `1,372 GB/s` | `2,118` / **`3,416`** tok/s | `1,220` / **`2,344`** tok/s | `634.9` / `708.0` *(cuBLAS `wgmma`: `1,111`)* |
| **RTX 5090** (`sm_120a`, 170) | `1,507.2 GB/s` | **`2,012.9 TF` (2.01 PF) NVFP4 (`OMMA.SF`)** · `385.3 TF` FP8 GEMM | **`2,266` / `3,665`** tok/s | **`1,319` / `2,487`** tok/s | **`562.4` / `726.9`** (`1.08×` / `1.40×`) |
| **B200 `1kW`** (`sm_100a`, 148) | **`5,995.1 GB/s`** | **`2,197.0 TF` FP16 (`UTCHMMA`) / `4,409.3 TF` FP8 (`UTCQMMA`, `98.0%`)** · TMEM `128/128` | `2,035` / **`3,328`** tok/s | `1,273` / **`2,449`** tok/s | `731.1` / `770.2` *(cuBLAS `tcgen05`: `1,796`)* |

Full hardware probes, ELF64 ABI 7/8 header audits, and prompt-by-prompt parity notes live in [docs/benchmarks.md](../docs/benchmarks.md).
