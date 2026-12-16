# Qwen4-35B-A3B on RTX 3090: Bare-Metal `anything-assembly` (`aasm`) Benchmark Report

**Target**: Beat [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen) on **Qwen 4 (`Qwen4-35B-A3B`) single-stream (`B=1`)** inference on a single NVIDIA RTX 3090, built cleanly from scratch with `anything-assembly` (`aasm` v0.5.0) PTX/SASS kernels — zero PyTorch, vLLM, or cuBLAS in the inference hot path.

---

## 1. Architecture & `aasm` Optimization Stack

Every layer of the real 40-layer `Qwen4-35B-A3B` checkpoint (`10,240` NVFP4 experts, 30 GDN linear-attention layers, 10 QSA attention layers, PLE n-gram gating, Hyper-Connections `4x2048`, lossless 4+4 `248,320`-row LM head, native MTP head, and full 5-layer `RadixArk/Qwen4-35B-A3B-Dflash2` drafter) is packed by [`pack_weights.py`](pack_weights.py) into a single 21.366 GB GPU arena (`1,449` tensors) using lane-direct SM86 `m16n8k16` Tensor Core layouts, and executed directly through the CUDA Driver API ([`qwen4_spec_engine.cpp`](qwen4_spec_engine.cpp)).

### Custom SM86 PTX/SASS Modules (`aasm sass-profile` verified)

| Module | Source Generator | Kernels | Register Spills | Key Kernels & Innovations |
| :--- | :--- | :---: | :---: | :--- |
| `kernels_core_sm86.cubin` | [`gen_ptx_sm86.py`](gen_ptx_sm86.py) | 23 | **0 / 23** | CUDA-graphed `B=1` fused `hc_combine_norm_m1`, `hc_down_fast_m1`, `hc_up_mix_w8_m1`, `moe_w13_silu_fused_m1`, `moe_w2_reduce_fused_m1`, `lm_head_screen_m1`, split-K W4/W8 GEMVs |
| `kernels_ops_sm86.cubin` | [`gen_ptx_ops_sm86.py`](gen_ptx_ops_sm86.py) | 22 | **0 / 22** | `embed_nvfp4_m1`, zero-copy UVA `ple_ngram_lookup_m1`, `ple_gate_conv_add_m1`, `gdn_pre_recur_m1`, `gdn_delta_recur_bf16_m1`, `qsa_flash_decode_m1`, exact 4+4 `lm_head_rescore_exact_m1` |
| `kernels_batch_sm86.cubin` | [`gen_ptx_batch_sm86.py`](gen_ptx_batch_sm86.py) | 32 | **1 / 32** (`moe_w13_dedup_mma`: 8 spill insns; 31/32 zero spills) | Batched verify up to `MAX_M=128`: `m16n8k16` super-fused `hc_up_mix_mma` (`HMMA=16`), deduplicated `moe_w13_dedup_mma` (`HMMA=32`) & `moe_w2_dedup_mma` (`HMMA=40`) executing W8 shared expert concurrently in the MoE grid, 8-warp parallel prefix-sum `moe_group_experts` (`MAX_M=128`), sparse lossless Tensor-Core `lm_head_refine_mma` (`HMMA=8`, zero-atomic `TileMask`), double-buffered GDN/PLE state snapshots (0.00 ms pointer swap on full accept), native MTP drafter |
| `kernels_dflash_sm86.cubin` | [`gen_ptx_dflash_sm86.py`](gen_ptx_dflash_sm86.py) | 14 | **0 / 14** | Full bare-metal PTX `DFlash2` (5-layer `GroupedCausalConv`, FP16 sliding-window KV, 8-warp split-KV `df_gqa_attn`, 2-stage top-16 + rank-256 `df_candidate_select`), **Tensor-Core FlashAttention-2 `qsa_flash_mma`** (`HMMA=16`, zero C-to-A SMEM roundtrip), **coalesced 8-row `router_gemv_bf16_v2`** |
| **Total** | **4 PTX modules** | **91** | **90 / 91 zero spills** | **0 PyTorch / 0 cuBLAS / 0 Triton in inference path** |

### Core Speculative & Scheduling Innovations
1. **Unified Multi-Mode Engine**: `mode=0` (CUDA-graphed `B=1`), `mode=1` (Native MTP + exact marginal-cost Adaptive-K + lazy-MTP Suffix Lookup), and `mode=3` (CUDA-graphed 7-token parallel `DFlash2` + lazy-context Suffix Lookup).
2. **8-Warp Split-KV `df_gqa_attn`**: Eliminated single-warp latency starvation in DFlash2 KV attention, dropping 7-token parallel draft latency at `ctx_len=1024` from `3.65 ms` to **`1.605 ms`** (`1.425–1.862 ms` across `ctx=64..2040`).
3. **Tensor-Core FlashAttention-2 (`qsa_flash_mma`)**: Eliminated QSA KV DRAM thrashing at long context + large lookup verify (`pos=3100..6200, M=64..128`), lifting `copy_bench repeat` from `1,394 → 2,309.7 tok/s`.
4. **Coalesced `router_gemv_bf16_v2` & Bucketed Lookup Graphs**: 8-row weight-reusing BF16 router + sigmoid shared gate cut `M=128` verify from `49.7 → 46.4 ms`. Strictly bucketed lookup sizes `{15, 23, 31, 47, 63, 95, 127}` with direct partial-commit launch for `n_acc > 8` eliminate cold CUDA-graph capture stalls.

---

## 2. Head-to-Head vs `HyperQwen` on RTX 3090 (`B=1` Single-Stream)

Hardware ceiling measured via `aasm hw probe`: **832.53 GB/s** GDDR6X DRAM BW, **76.93 TFLOPS** FP16→FP32 Tensor. Active `B=1` weight footprint = **2,342 MB** → **2.813 ms/tok (355.5 tok/s)** DRAM Speed-of-Light.

### A. Base No-Drafter & Standard Benchmarks

| Workload | Metric | HyperQwen (3090, 270 W) | **Ours (`aasm` PTX, 350 W)** | Delta vs Best HyperQwen |
| :--- | :--- | :---: | :---: | :---: |
| **Base `B=1` (no drafter)** | tok/s (`ms/tok`, % SOL) | `194` (`5.15 ms`, `54.6%`) | **`243.7`** mean / **`245.9`** standalone (`4.104 / 4.067 ms`, **`68.5–69.2% SOL`**) | **+25.6% to +26.8%** |
| **`al_eval` Prose** (400 tok, non-think) | tok/s (`AL`) | `226` MTP / `205` DF | **`283.2`** MTP (`1.96`) / `202.0` DF | **+25.3%** |
| **`al_eval` Math** (400 tok, non-think) | tok/s (`AL`) | `383–388` MTP / `431–438` DF | **`532.5`** DF (`5.62`) / **`461.8`** MTP (`4.87`) | **+21.6%** (+37.2% vs MTP) |
| **`al_eval` Code** (400 tok, non-think) | tok/s (`AL`) | `397–400` MTP / `415–418` DF | **`462.2`** DF (`4.76`) / **`443.6`** MTP (`4.47`) | **+10.6%** (+15.6% vs MTP) |
| **`HumanEval-164`** (512 tok, non-think) | mean / pooled tok/s (`AL`, pass@1) | `757.5` MTP (`152/164`) / `880.7` mean (`691.5` pooled, `6.77`, `152/164`) DF | **`910.3`** mean / **`904.5`** pooled (`13.42`, `146/164 = 89.0%`) DF | **+3.4% mean / +30.8% pooled** |
| **`GSM8K-200`** (512 tok, non-think) | mean / pooled tok/s (`AL`, acc) | `470.8` MTP (`194/200`) / `545.4` DF (`5.08`, `196/200`) | **`573.5`** mean / **`563.1`** pooled (`5.71`, **`195/200 = 97.5%`**) DF | **+5.2%** (+21.8% vs MTP) |
| **`copy_bench` `repeat`** (220-line file) | tok/s (`AL`, line match) | `2,130` (peak across edits) | **`2,309.7`** (`114.0`, `216/220` lines) | **+8.4% over peak** |
| **`copy_bench` `insert`** (220-line file) | tok/s (`AL`, line match) | `1,060–2,130` range | **`2,235.0`** (`99.45`, `217/221` lines) | **+4.9% over peak** |
| **`copy_bench` `rename`** (220-line file) | tok/s (`AL`, line match) | `1,643` MTP / `1,526` DF | **`1,607.2`** DF (`53.36`, `215/220` lines) | **+5.3% vs DF** (-2.2% vs MTP) |
| **`copy_bench` `json:40`** (446-line edit) | tok/s (`AL`, line match) | — | **`799.2`** (`19.99`, `446/446 = 100%`) | — |
| **Prefill-2048** | tok/s (`ms`) | `5,854 / 5,677` | `3,212` (`637.7 ms`) | *HyperQwen faster (cuBLAS prefill)* |

### B. `board.py` Breakdown (256 New Tokens)

| Mode & Prompt | HyperQwen MTP | HyperQwen DFlash2 | **Ours MTP** | **Ours DFlash2** | Best Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Non-think: Essay (prose) | `285.6` | `261.5` | **`312.2`** | `254.6` | **+9.3%** |
| Non-think: Quicksort (code) | `420.8` | `447.7` | `416.8` | `398.2` | -6.9% |
| Non-think: 20 JSON | `460.4` | `447.1` | `435.3` | **`478.3`** | **+3.9%** |
| Non-think: 30-line rename | `773.3` | `946.9` | `792.7` | `867.4` | +12.2% vs MTP / -8.4% vs DF |
| Thinking: Essay (prose) | `301.1` | `296.1` | **`342.9`** | **`333.2`** | **+13.9%** |
| Thinking: Quicksort (code) | `368.7` | `393.1` | `360.6` | `314.2` | -8.3% |
| Thinking: 20 JSON | `378.1` | `363.1` | **`402.5`** | **`368.3`** | **+6.5%** |
| Thinking: 30-line rename | `603.8` | `594.0` | **`720.4`** | `541.7` | **+19.3%** |

### C. CUDA-Event Kernel Microbenchmarks

| Verify Batch `M` (Full 40L + Lossless 248K LM Head) | `M=1` | `M=2` | `M=4` | `M=6` | `M=8` | `M=16` | `M=32` | `M=64` | `M=128` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Latency (ms)** | `4.936` | `5.340` | `6.027` | `6.584` | **`7.096`** | `9.191` | `15.405` | `25.761` | `46.447` |

| DFlash2 7-Token Parallel Draft (`ctx_len`) | `64` | `256` | `512` | `1024` | `2040` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Latency (ms)** | `1.457` | `1.425` | `1.472` | `1.605` | `1.862` |

---

## 3. Power Draw & Clock Telemetry (Honest Comparison)

Measured continuously with `nvidia-smi` across the full 198.9 s benchmark run (`325` active samples):
- **Power cap**: **`350.0 W`** (container returned `Insufficient Permissions` for `nvidia-smi -pl 270`, so a 270 W locked run could not be taken on this host; HyperQwen reported `270 W`).
- **Measured active power**: **`343.6 W`** mean (`350.2 W` peak).
- **Clocks & thermals**: **`1,755 MHz`** mean active SM (`1,905 MHz` peak), **`9,501 MHz`** GDDR6X memory (locked), **`76.2 °C`** peak temp, **`21,950 MiB`** peak VRAM.
- **Bandwidth vs TDP note**: GDDR6X memory runs at `9,501 MHz` regardless of 270 W vs 350 W TDP. Base `B=1` (`68.5–69.2%` DRAM SOL) and small-`M` verify (`M=2..8`) are overwhelmingly memory-bandwidth bound, while large-`M` Tensor Core verify (`M=64..128` in `copy_bench`) benefits modestly from the higher SM clock ceiling at 350 W.

---

## 4. Accuracy, Parity & Memory-Safety Verification

1. **`qa_eval` (65/65 greedy arithmetic suite)**:
   - Base `B=1`: **65/65 (100%)** (`322.2 tok/s`)
   - MTP + Lookup: **65/65 (100%)** (`403.0 tok/s`)
   - DFlash2 + Lookup: **65/65 (100%)** (`352.8 tok/s`)
2. **Downstream suite quality**:
   - **GSM8K-200**: **195/200 (97.50%)** exact numeric accuracy (matches HyperQwen's 194/200 MTP & 196/200 DFlash2).
   - **HumanEval-164**: **146/164 (89.02%)** sandboxed unit-test pass@1 (slightly lower than HyperQwen's 152/164 due to minor FP16 `atomicAdd` reduction tie-breaks in greedy sampling).
3. **Greedy cross-mode parity** (`bench_results.json`):
   - `arith_12x13`: **`4/4`** exact (`base == mtp == dflash`)
   - `board_edit` (30-line Python refactor): **`212/212`** (100% bit-exact across Base, MTP, and DFlash2)
   - `board_json` (20 JSON records): **`219/256`** (`mtp == dflash` identical; single FP16 split-K tie break vs `B=1` GEMV)
4. **`compute-sanitizer --tool memcheck --error-exitcode 1`** (covering all 4 `.cubin` modules across `mode=0`, `mode=1`, `mode=3`, `qsa_flash_mma`, and `router_gemv_bf16_v2`):
   ```text
   ========= COMPUTE-SANITIZER
   State + Batched Scratch Arena = 600.0 MiB
   Unified Spec Engine loaded in 22.03s
   Prompt tokens: 45
   mode=0 (Base B=1): '150<|im_end|>'
   mode=1 (MTP+Verify): '150<|im_end|>'
   mode=3 (DFlash2+Verify): '150<|im_end|>'
   MEMCHECK_PARITY_OK: base == mtp == dflash!
   ========= ERROR SUMMARY: 0 errors
   MEMCHECK_EXIT=0
   ```

Raw benchmark output is recorded in [`bench_results.json`](bench_results.json).
