# Qwen4-35B-A3B on RTX 3090: Bare-Metal `anything-assembly` (`aasm`) Benchmark Report

**Target:** Benchmark a standalone SM 8.6 PTX inference engine for **`Qwen4-35B-A3B`** against [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen) and the public LocalMaxxing RTX 3090 leaderboard on a single NVIDIA RTX 3090 locked to an **exact 270 W power cap** — stock clocks, no overclock, no `gpu-unlock`, and zero PyTorch, vLLM, Triton, or cuBLAS in the inference hot path.

Raw scrubbed results are saved in [`bench_results.json`](bench_results.json) (`complete: true`, `success: true`, `valid: true`, `void_reasons: []`, `failures: []`, `warnings: []`, arena SHA-256 `2920bcdf350946ac4a2f69b8eb724b29203fb629e475cbdc1ad1a7ed38f90eb2`).

---

## 1. Architecture & `aasm` Optimization Stack

All 40 layers of `Qwen4-35B-A3B` (`10,240` NVFP4 experts, 30 GDN linear-attention layers, 10 QSA attention layers, PLE n-gram gating with exact `ple.scale = 0.005126953125`, Hyper-Connections `4×2048`, lossless 4+4 `248,320`-row LM head, native MTP head, and full 5-layer `RadixArk/Qwen4-35B-A3B-Dflash2` drafter) are packed by [`pack_weights.py`](pack_weights.py) into a single **21,365,933,312-byte** (`21.37 GB`) GPU arena (`1,449` tensors) using lane-direct SM 8.6 `m16n8k16` Tensor Core layouts, and executed directly via the CUDA Driver API ([`qwen4_spec_engine.cpp`](qwen4_spec_engine.cpp)). At `max_seq = 8,712` with a `4,096`-token aliased prefill workspace (`768.7 MiB`) and `897.6 MiB` verify/state arena (`gdn_fp32=1`, `det_sk=1`, `det_moe=1`, `tree=1`), the engine loads in `21.1 s` with **`1,752.6 MiB` free VRAM**.

### Custom SM 8.6 PTX Modules (`build.py --check-zero-spills`, `ptxas 12.8.93 -O3`)

| Module | Primary Generator (+ Mixins) | Kernels | Max Regs (Kernel) | Spills | SASS Insns |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `kernels_core_sm86.cubin` | [`gen_ptx_sm86.py`](gen_ptx_sm86.py) | 23 | 42 (`moe_w13_silu_fused_m1`) | **0 / 23** | 8,120 |
| `kernels_ops_sm86.cubin` | [`gen_ptx_ops_sm86.py`](gen_ptx_ops_sm86.py) | 26 | 48 (`lm_head_full_logits_f32`) | **0 / 26** | 7,376 |
| `kernels_batch_sm86.cubin` | [`gen_ptx_batch_sm86.py`](gen_ptx_batch_sm86.py) (+ `batch_fast`, `tree_spec`, `batch_opt8`, `moe_opt8`, `batch_opt9`, `batch_opt9b`, `lm_opt9`, `tree_opt9`) | 98 | 128 (`OPT-9` fused kernels) | **0 / 98** | 41,392 |
| `kernels_dflash_sm86.cubin` | [`gen_ptx_dflash_sm86.py`](gen_ptx_dflash_sm86.py) (+ `dflash_fast`, `dflash_opt8`) | 25 | 126 (`df_gqa_attn_mma_part`) | **0 / 25** | 10,112 |
| `kernels_prefill_sm86.cubin` | [`gen_ptx_prefill_sm86.py`](gen_ptx_prefill_sm86.py) (+ `prefill_gemm`, `prefill_gdn`, `prefill_qsa`, `prefill_fast`) | 37 | 166 (`pf_qsa_fa2_sparse`) | **0 / 37** | 30,056 |
| **Total (`v0.7`)** | **5 modules (19 generator files)** | **209** | **166** | **0 / 209** | **97,056** |

*(Sections 2–5 below preserve the locked exact `270 W` `v0.4` baseline, which used `186` kernels / `80,352` SASS instructions; see Section 6 for `v0.7` / `v0.7b` results on a stock `350 W` RTX 3090.)*

### Key Optimizations (`v0.4` vs. legacy `v0.1`)

1. **Chunked `HMMA.F16` Prefill Engine (`OPT-1..4`):**
   - `MAX_M_PREFILL = 4096` aliased workspace (`768.7 MiB`), last-row-only `B=1` LM head, and an `HMMA.F32` reference path (`AASM_PREFILL_FP32=1`).
   - `pf_qsa_fa2_sparse` (`95,232 B` dynamic SMEM, `.maxnreg 200` → 166 regs) and `qsa_idx_topk512_fast` (48 regs) for sparse QSA past 2,048 tokens.
   - `HMMA` chunked `C=64` WY GDN intra-chunk and carry-out kernels (128 regs each).
   - `pf_router_gemm_bf16`, parallel PLE gate/conv (`pf_ple_gate_norm`, `pf_ple_conv_add_par`), vectorized row power-of-2 shift, `pf_hc_down_silu`, and multi-CTA exact 4+4 LM-head rescore (`65,536` survivor cap, keeping the legacy `4,096` trio intact for `qwen4_engine.cpp`, with automatic full-rescore fallback on flat-logit overflow).
   - BF16 MoE slots (`4,096 B/route`), `PF_HC_UP_GRID_X = 32`, and `prefetch_ws=(bm != 64)` which dropped `pf_moe_{w13,w2}_bm64_f16` from 138 to 103 regs (**2 CTAs/SM**, `-9.26 ms` on Prefill-2048).
2. **Fast Deterministic Batch Verify (`OPT-5`, `OPT-8A`, `OPT-8C`):**
   - Double-buffered W4/W8/MoE MMA kernels and compact list-refined LM head. Single-bit ablation on live silicon dropped `hc_up_sk` (`+1.12 ms` at `M=8`), `moe_w2_fast` (`+0.12 ms`), and `moe_w13_cs` (`+0.09 ms` at `M=2/4`), locking `AASM_BF_MASK = 0x2FF5F`.
   - `gemm_w8_mma_sk_det_fused` (48 regs) finishes split-K in fixed order using a `u32` arrival counter (zero float atomics, eliminating 101 `reduce_sk` launches per step).
   - `moe_w2_dedup_mma_slots_cs` (40 regs, 12 CTAs/SM, `ld.global.cs` on W2, `st.global.wb` on slots) saves `-224 µs` at `M=16`.
3. **Lattice-DDTree Speculative Decoding & Fast DFlash2 (`OPT-6`, `OPT-7`, `OPT-8B`):**
   - `df_lattice_build_m16` (48 regs) implements exact optimal best-first stopping (`p_m * C_m > E_m * c_tok`), with locked defaults `M_max = 12`, `max_br = 2`, `c_tok = 0.50`, `c_base = 6.8`.
   - `gdn_delta_recur_tree` parameterized by `max_slots` (`4` / `2` / `0` → `34,304` / `17,920` / `1,536 B` SMEM), plus `q4s_compact_rows_16b` and pointer-graphed `df_ctx_kv_norm_rope_ptr` / `qsa_idx_prepare_compress_ptr` inside `commit_graphs` and `tree_commit_graphs`.
   - Tensor-Core split-KV `df_gqa_attn_mma_part` (`126` regs) + fused full-vocab 248K `df_lm_screen_m7_topk16` (`63` regs, removing the 7 MB approx-logit round-trip) hold 7-token parallel DFlash2 draft latency at **`1.104–1.161 ms`** across `ctx = 64..2,040` (down from `1.425–1.862 ms`).
   - Opt-in load-time `df_requant_w8_to_w4_g32` (`AASM_DF_W4=2`, `126.6 MiB` lazy draft-only cache, zero impact on target verification) defaults to `0`.
4. **Correctness Fixes:** Official chat template (replacing the hand-written `v0.1` template), exact `ple.scale` from checkpoint, `max_seq` bounds checks, exact FP32 LM-head screening with outward-rounded scan bounds, FP32 GDN recurrent state by default (`AASM_GDN_FP32=1`), and `q4s_prefill_eval_nll` for full-head NLL/top-5 verification.

---

## 2. Head-to-Head vs. `HyperQwen` on RTX 3090 (Matched 270 W)

Hardware ceilings measured by `aasm hw probe --soak-ms 350` at the start of the run: **`834.52 GB/s`** GDDR6X DRAM BW, **`81.13 TFLOPS`** FP16→FP32 Tensor, **`156.03 TFLOPS`** FP16→FP16 Tensor, **`306.88 TOPS`** INT8, **`fp32_to_fp16_ratio = 0.520`** (confirming stock GeForce firmware, no `gpu-unlock`). Separate 2,000 ms sustained soak: `835.05 GB/s`, `74.61 TF` FP16→FP32, `139.70 TF` FP16→FP16, `275.69 TOPS` INT8. Active `B=1` weight footprint = **`2,238.8 MB`** → **`2.683 ms/tok` (`372.7 tok/s`)** DRAM speed-of-light.

HyperQwen baseline figures are taken from its published 270 W RTX 3090 `results.md` (Triton W8A16 + Marlin W4/NVFP4). Note that host CPU, warm-up, and prompt splits differ across separate machines.

### A. Prefill Throughput (Real Prompts, 5-Run Medians, 270 W)

| Prompt Length | `base` real (`tok/s` / `ms`) | `mtp` real (`tok/s` / `ms`) | `dflash` real (`tok/s` / `ms`) | `base` synthetic (`tok/s`) | HyperQwen (270 W) | Delta vs. HyperQwen |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | `6,350.6` (`80.62 ms`) | `6,178.0` (`82.87 ms`) | `6,287.9` (`81.43 ms`) | `6,507.8` | — | — |
| **1,024** | `7,520.6` (`136.16 ms`) | `7,259.9` (`141.05 ms`) | `7,358.3` (`139.16 ms`) | `7,649.7` | — | — |
| **2,048** | **`8,017.7`** (`255.44 ms`) | `7,702.2` (`265.90 ms`) | `7,759.3` (`263.94 ms`) | `8,035.2` | `5,854` | **+37.0%** |
| **4,096** | **`7,893.3`** (`518.92 ms`) | `7,576.0` (`540.65 ms`) | `7,685.6` (`532.94 ms`) | `7,886.0` | — | — |
| **8,192** | **`7,486.7`** (`1,094.21 ms`) | `7,220.0` (`1,134.62 ms`) | `7,340.7` (`1,115.97 ms`) | `7,496.0` | `5,677` (`6,290` @ 4K chunk) | **+31.9%** (**+19.0%** @ 4K) |

### B. Single-Stream Decode, Suites & Edits (270 W)

| Workload | Metric | HyperQwen (270 W) | **Ours (`aasm`, 270 W)** | Delta vs. Best HyperQwen |
| :--- | :--- | :---: | :---: | :---: |
| **Base `B=1` (no drafter)** | tok/s (`ms/tok`, % SOL) | `194` (`5.15 ms`) | **`225.6`** (`4.433 ms`, `60.5%` SOL) | **+16.3%** |
| **`al_eval` Prose** | tok/s (`AL`) | `226` MTP / `205` DF | **`240.9`** MTP (`1.61`) / `235.7` DF (`1.97`) | **+6.6%** |
| **`al_eval` Math** | tok/s (`AL`) | `383–388` MTP / `431–438` DF | **`570.8`** DF (`5.90`) / `461.9` MTP (`4.57`) | **+30.3%** |
| **`al_eval` Code** | tok/s (`AL`) | `397–400` MTP / `415–418` DF | **`481.1`** DF (`4.87`) / `427.1` MTP (`4.27`) | **+15.1%** |
| **`GSM8K-200`** (512 tok) | mean / pooled (`AL`, acc) | `470.8` MTP (`194/200`) / `545.4` DF (`196/200`, `AL=5.08`, peak `809.1`) | **`595.8`** mean / `566.5` pooled (`194/200 = 97.0%`, `AL=5.55`, peak `821.4`) DF; `469.4` MTP (`194/200`) | **+9.2%** mean (`+6.9%` vs `ADAPT=0` `557.4`) |
| **`HumanEval-164`** (512 tok) | mean / pooled (`AL`, pass@1) | `757.5` MTP (`152/164`) / **`880.7`** DF (`152/164`, `AL=9.68`, peak `1,404.5`) | `766.8` mean / `783.1` pooled (**`152/164 = 92.68%`**, `AL=10.81`, peak `1,248.7`) DF; `665.0` MTP (`151/164`) | −12.9% mean (accuracy tie) |
| **`copy_bench` `insert`** (220 lines) | tok/s (`AL`, match) | `1,063–2,125` DF / `1,180–2,024` MTP range | **`2,268.1`** DF (`106.28`, **exact**) / `2,224.2` MTP | **+6.7%** vs. range top |
| **`copy_bench` `repeat`** (220 lines) | tok/s (`AL`, match) | `1,063–2,125` DF / `1,180–2,024` MTP range | **`2,214.3`** DF (`106.10`, **exact**) / `2,201.3` MTP | **+4.2%** vs. range top |
| **`copy_bench` `rename`** (220 lines) | tok/s (`AL`, match) | **`1,643`** MTP / `1,526` DF | `1,537.1` MTP (`67.26`, 219/220 lines*) / `1,484.2` DF | −6.4% vs. MTP |
| **`copy_bench` `json:40`** (446 lines) | tok/s (`AL`, match) | — | **`895.1`** DF (`23.26`, **exact**) / `893.0` MTP | — |

*\*The single differing line in `rename:text:output_text` is line 84, where the model kept the dictionary key literal `c.get("text")` instead of renaming it to `c.get("output_text")`. Both MTP and DFlash2 produced the exact same 3,095 tokens.*

*Why `base_b1` and `HumanEval` changed vs. `v0.1`:* `base_b1` moved from `243.7` (350 W, BF16 GDN, float atomics) to `225.6 tok/s` under the stricter 270 W cap with FP32 GDN state and deterministic ordered reductions enabled. `HumanEval-164` accuracy rose from `146/164` to **`152/164`** after adopting the official chat template and exact `ple.scale`, while mean rate moved to `766.8 tok/s` (`AL=10.81`, `13.80 ms/step`) under 270 W and `AASM_VERIFY_PF_MIN=64`.

### C. `board.py` Breakdown (256 New Tokens, Best Run, 270 W)

| Mode & Prompt | HQ `MODE=mtp` | HQ `MODE=dflash` | **Ours `base`** | **Ours `mtp`** | **Ours `dflash`** | Best Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Non-think: Essay (prose) | `285.6` | `261.5` | `224.7` | `292.0` | **`313.2`** (`med 313.0`) | **+9.7%** |
| Non-think: Quicksort (code) | `420.8` | `447.7` | `224.5` | `379.6` | **`467.4`** (`med 466.1`) | **+4.4%** |
| Non-think: 20 JSON | `460.4` | `447.1` | `224.0` | `488.9` | **`496.9`** (`med 496.1`) | **+7.9%** |
| Non-think: 30-line rename | `773.3` | **`946.9`** | `218.6` | `674.1` | `670.0` (`med 669.2`) | −28.8% |
| Thinking: Essay (prose) | `301.1` | `296.1` | `224.7` | `313.2` | **`375.5`** (`med 375.1`) | **+24.7%** |
| Thinking: Quicksort (code) | `368.7` | `393.1` | `224.8` | `383.7` | **`417.6`** (`med 417.6`) | **+6.2%** |
| Thinking: 20 JSON | `378.1` | `363.1` | `224.1` | `372.7` | **`406.3`** (`med 406.2`) | **+7.5%** |
| Thinking: 30-line rename | `603.8` | `594.0` | `218.2` | `566.8` | **`619.1`** (`med 617.0`) | **+2.5%** |

*(In HyperQwen's `ADAPT=0` ablation columns, non-think prose reached `303.3` MTP and non-think quicksort reached `474.7` DFlash2.)*

### D. CUDA-Event Kernel Microbenchmarks (270 W)

| Verify Batch `M` (Full 40L + Lossless 248K LM Head) | `M=1` | `M=2` | `M=4` | `M=6` | `M=8` | `M=16` | `M=32` | `M=64` | `M=128` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Latency (ms)** | `4.843` | `5.458` | `6.439` | `6.782` | `7.264` | `9.702` | `17.646` | `30.429` | `47.702` |

| DFlash2 7-Token Parallel Draft (`ctx_len`) | `64` | `256` | `512` | `1024` | `2040` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Latency (ms)** | `1.110` | `1.112` | `1.104` | `1.118` | `1.161` |

---

## 3. LocalMaxxing RTX 3090 Comparison (270 W Stock, 7-Iter Odd-Median)

Measured at `enforced.power.limit = 270.0 W` (`9,501 MHz` GDDR6X, `68 °C`, `22,478–22,580 MiB` VRAM, `max_seq = 4,096`) using 7 deterministic 128-bit `[LocalMaxxing cache-bust nonce: ...]` prompts per case (greedy `mode=3`, `max_k=7`, `gdn_fp32=1`):

| Case (`prompt_tok`, `max_new`) | Config | Median `tok/s` (`[min..max]`) | Median `AL` | Median `kd` | `ms/step` | Prefill `tok/s` (`ms`) | Lookup Accepted (7-run sum) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `robotics` (`think=1`, 320, `o=1024`, `lk=1`) | default (`df_w4=0`) | **`358.4`** `[317.9..377.8]` | `3.32` | `5.68` | `9.29` | `5,261.4` (`60.4`) | 248 |
| `robotics` (`think=1`, 320, `o=1024`, `lk=0`) | default (`df_w4=0`) | **`353.9`** `[317.7..409.9]` | `3.24` | `5.42` | `9.15` | **`5,285.8`** (`60.0`) | 0 |
| `robotics` (`think=1`, 320, `o=1024`, `lk=1`) | `AASM_DF_W4=2` | `358.1` `[321.1..381.7]` | `3.30` | `5.57` | `9.21` | `5,244.4` (`60.5`) | 219 |
| `robotics` (`think=1`, 320, `o=1024`, `lk=0`) | `AASM_DF_W4=2` | `351.7` `[319.4..410.6]` | `3.20` | `5.37` | `9.09` | `5,250.9` (`60.1`) | 0 |
| `logtally` (`think=1`, 255, `o=1024`, `lk=0`) | default (`df_w4=0`) | **`350.9`** `[329.1..414.1]` | `3.23` | `5.56` | `9.17` | `4,570.6` (`55.1`) | 0 |
| `logtally` (`think=1`, 255, `o=1024`, `lk=1`) | default (`df_w4=0`) | `348.9` `[324.7..413.1]` | `3.23` | `5.56` | `9.18` | `4,571.9` (`55.3`) | 16 |
| `logtally` (`think=1`, 255, `o=1024`, `lk=0`) | `AASM_DF_W4=2` | **`354.6`** `[324.7..414.3]` | `3.23` | `5.50` | `9.08` | `4,573.4` (`55.2`) | 0 |
| `logtally` (`think=1`, 255, `o=1024`, `lk=1`) | `AASM_DF_W4=2` | `351.8` `[324.3..413.7]` | `3.22` | `5.53` | `9.09` | `4,566.8` (`55.4`) | 20 |
| `robotics` (`think=0`, 321, `o=1024`, `lk=0`) | default (`df_w4=0`) | `334.0` `[322.5..350.2]` | `3.10` | `5.60` | `9.28` | `5,210.4` (`61.0`) | 0 |
| `logtally` (`think=0`, 256, `o=1024`, `lk=0`) | default (`df_w4=0`) | `516.9` `[482.2..542.7]` | `5.09` | `6.81` | `9.83` | `4,517.3` (`55.9`) | 0 |
| `robotics` (`think=1`, 320, `o=320`, `lk=0`) | default (`df_w4=0`) | **`626.5`** `[579.1..651.9]` | `6.25` | `7.04` | `9.95` | `5,177.4` (`61.4`) | 0 |
| `robotics` (`think=1`, 320, `o=320`, `lk=1`) | default (`df_w4=0`) | `612.8` `[582.9..677.3]` | `6.25` | `7.30` | `10.02` | `5,175.5` (`61.4`) | 100 |

### Context Against Public LocalMaxxing Snapshot (433 total entries; 120 non-Ti RTX 3090, 27 `1×`)

- **Faster at 270 W stock than:**
  - `#1` `1× RTX 3090` `NVFP4` (`qwengine-c1a62a3`, 350 W, `+120 MHz` SM / `+2,200 MHz` GDDR6X OC): `308.2` (`robotics`) / `318.1` (`logtally`) → **`358.4` (+16.3%) / `350.9` (+10.3%; `354.6` +11.5% with `df_w4=2`)**.
  - `#1` stock (non-OC) `1× RTX 3090` `o=1024` (`Strata qwen4-opt`, 330 W, `IQ4_XS`): `298.2` / `296.5` → **+20.2% / +18.3%**.
  - `#1` `1× RTX 3090` `o=512` (`llama.cpp` `pi2 v7r`, `GSQ-RCO IQ3_XXS`): `330.4` → **+8.5%** (even at `o=1024` and `NVFP4`).
  - `#1` `1× RTX 3090` prefill (`seppia v0.7.0`, 350 W OC, `4,882.9 tok/s`) and `#1` `2× RTX 3090` prefill (`QEngine 2.4.0`, `2×350 W`, `5,098.8 tok/s`) → **`5,285.8 tok/s`** on `robotics` (**+8.3% / +3.7%**) and **`8,017.7 tok/s`** on `Prefill-2048`.
  - `#1` RTX 3090 `o=320` (`2× RTX 3090` `vLLM`, `W4A16`): `561.4` → **`626.5 tok/s` (+11.6%)** on a single card.
  - Fastest `1× RTX 3090 Ti` (`llamAmpere v0.9-base`, 350 W, `4.6 bpw`, `pt=315, o=1024`): `358.3` (decode) and `6,209.2` (100K-token prefill).
- **Behind (different power/clock/quant class):** All 6 faster `1×` non-Ti RTX 3090 entries (`395.0–465.3 tok/s`: `qwen4_fast v0.4.0` up to `465.3`, `seppia v0.7.0` up to `433.8`) ran **`IQ4_XS`** (~9% smaller weights) on a **350 W overclocked rig** (`+120 MHz` SM, `1,980 MHz` cap, `+2,200 MHz` / `10,601–10,851 MHz` GDDR6X vs. our stock `9,501 MHz`). At 270 W (`834.5 GB/s`, `21.37 GB` NVFP4 + W8), our pure-weight DRAM roofline at `M ≈ 6.7` is `~7.1 ms/step`; `9.08–9.29 ms/step` sustains ~77–78% of that floor end-to-end.

*(Note: `default` `AASM_DF_W4=0` and `AASM_DF_W4=2` are within ~1% of each other; `0` stays default to avoid the `126.6 MiB` draft cache and any draft-weight requantization.)*

---

## 4. Power Draw, Clocks & Telemetry

Sampled continuously by `run_full_bench.py` across the full `2,762.7 s` benchmark (`26,639` samples, driver `595.99.02`):

| Phase | Duration (s) | Mean Power (W) | Enforced Cap (W) | Mean SM (MHz) | Mem (MHz) | Peak Temp (°C) | Power-Capped (%) | HW Slowdown (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_b1` | `13.9` | `268.8` | `270.0–270.0` | `1,694` | `9,501` | `66.0` | `100.0` | `0.0` |
| `prefill_2048` | `7.4` | `269.4` | `270.0–270.0` | `1,343` | `9,501` | `67.0` | `100.0` | `0.0` |
| `prefill_8192` | `31.1` | `268.6` | `270.0–270.0` | `1,351` | `9,501` | `69.0` | `100.0` | `0.0` |
| `al_eval` | `22.1` | `268.6` | `270.0–270.0` | `1,603` | `9,501` | `69.0` | `100.0` | `0.0` |
| `copy` | `57.8` | `268.3` | `270.0–270.0` | `1,603` | `9,501` | `68.0` | `100.0` | `0.0` |
| `humaneval` | `86.3` | `259.6` | `270.0–270.0` | `1,599` | `9,501` | `68.0` | `93.2` | `0.0` |
| `gsm8k` | `142.5` | `267.9` | `270.0–270.0` | `1,578` | `9,501` | `68.0` | `99.5` | `0.0` |
| **Full suite** | **`2,762.7`** | **`266.4`** | **`270.0–270.0`** | **`1,633`** | `810–9,751`* | **`69.0`** | **`98.9`** | **`0.0`** |

*\*`9,501 MHz` throughout every compute phase; `810 MHz` idle / `9,751 MHz` P0 transient appeared only during the 1.8 s probe and 24.7 s weight load. Software thermal, hardware thermal, and power-brake counters were `0.0%` throughout.*

---

## 5. Accuracy, NLL Parity, Determinism & Memory Safety

1. **`test_spec.py --skip-board` (`exit 0`):** Passed `[1]` `ple.scale` + official chat template, `[2]` OOB rejection (`max_seq=8,712`), `[3]` prefill boundaries (`L = 4, 64, 128, 2048, 2052, 8192`) + exact `base == mtp` post-prefill decode, `[4]` 12× `repeat_check` (`short`, `mid256`, `sparse2060`), and `[5]` plain-token `L=2,048` NLL parity (`1.358215` FP32 vs `1.357305` FP16, `Δ = -0.000910`, `top1 = 23/23`).
2. **Full-corpus FP16 vs. FP32 NLL (`--ab-fp32`, 2 files: prose + C++ engine):**
   - `window 2,048` (`264,971` tokens, 131 windows): `1.004073` FP32 vs. `1.004608` FP16 → **`Δ = +0.000535` nats/token** (target `≤ 0.002`; note the single opening 2,048-token `pride_and_prejudice.txt` window was `1.986323` vs `2.001147`, `Δ = +0.014824`).
   - `window 8,192` (`265,069` tokens, 33 windows): `0.813101` FP32 vs. `0.813809` FP16 → **`Δ = +0.000708` nats/token** (target `≤ 0.002`).
3. **`repeat_check` (`passed: true`, 12 runs × 7 prompts, `max_new = 48`, 16-step full-head + after-answer top-5, `tie_tolerance = 0.13`):**
   - All **7 / 7** prompts (`short` 24, `mid` 45, `qa` 56, `story` 40, `long` 484, `two-chunk` 1,229, and sparse-attention `select` 2,863 tokens) produced **`distinct = 1`** across `base`, `mtp`, `dflash`, full-head trajectories, and after-answer checks.
   - Cross-mode parity within `repeat_check`: `mtp == dflash` on **7 / 7** prompts; `base == mtp == dflash` on **6 / 7** (`story` parts at token 25, matching HyperQwen's note on cross-batch rounding ties).
4. **`qa_eval` (65 greedy arithmetic problems):** **`65 / 65` (100%)** on `base` (`221.1 tok/s`), `mtp` (`278.6 tok/s`), and `dflash` (`316.9 tok/s`), with **0 differing answers** across all three pairs.
5. **Cross-mode greedy parity on `board` & `copy_bench`:**
   - `copy_bench`: `mtp == dflash` on **4 / 4** (`3,095`, `3,083`, `3,078`, `2,839` tokens).
   - `board`: `mtp == dflash` on **7 / 8** (`thinking/code` parts at token 134); `base` matches both on `non_thinking/edit` (212/212) and `thinking/prose` (256/256), and parts on the remaining 6 due to `M=1` GEMV vs. batched `HMMA` tie-breaks (first diffs: 35, 95, 185, 67, 107, 67).
   - Standalone 1,024-token parity checks during `OPT-6..8C` verification with `gdn_fp32=1` produced zero diffs between tree and chain modes (note: `AASM_GDN_FP32=0` BF16 state can drift at tight rounding boundaries when tree and chain commit different chunk sizes).
6. **Downstream suites:** `HumanEval-164` **`152 / 164` (92.68%)** DFlash2 / `151 / 164` MTP (sandboxed `process_rlimit_only`); `GSM8K-200` **`194 / 200` (97.0%)** in both modes.
7. **`compute-sanitizer --tool memcheck --error-exitcode=1 --report-api-errors=no`:** **`ERROR SUMMARY: 0 errors`** across `mode=0`, `mode=1`, `mode=3` tree (`br=2` default `0x2FF5F`, `br=4` `0x3FF5F` with `AASM_DF_W4=2` and lookup), `mode=3` chain, and sparse `Prefill-2100 + decode`.

---

## 6. `v0.7` (`OPT-9`) & `v0.7b` (Opt-In `W4_G32` Dense) Update (Stock 350 W RTX 3090)

Added 4 batch/tree/LM-head mixin generators ([`gen_ptx_batch_opt9.py`](gen_ptx_batch_opt9.py), [`gen_ptx_batch_opt9b.py`](gen_ptx_batch_opt9b.py), [`gen_ptx_lm_opt9.py`](gen_ptx_lm_opt9.py), [`gen_ptx_tree_opt9.py`](gen_ptx_tree_opt9.py)), bringing the engine to **209 / 209 SM 8.6 kernels with 0 register spills (`97,056` SASS instructions)** across 19 generator files (`ptxas 12.8.93 -O3`). Raw scrubbed JSON outputs live in [`bench_v07_350w.json`](bench_v07_350w.json), [`bench_v07b_350w.json`](bench_v07b_350w.json), [`lmx_v07_results.json`](lmx_v07_results.json), and [`nll_v07b_ab.json`](nll_v07b_ab.json).

> **Power & Thermal Caveat:** This session ran on a rented stock `350 W` RTX 3090 (`enforced.power.limit = 350.0 W` locked, stock `9,501 MHz` GDDR6X, driver `595.112.07`, probed `832.8 GB/s` DRAM BW, `81.33 TF` FP16→FP32, `161.11 TF` FP16→FP16, `321.12 TOPS` INT8, `fp32_to_fp16_ratio = 0.505`, `2.78 hr` / `$0.65`). Under sustained load, the card entered **software thermal slowdown on 80.4–99.4% of decode samples** (and `1.1%` hardware thermal slowdown during `copy`), throttling SM clocks from `1,920–1,965 MHz` (cool) down to `1,515–1,644 MHz` (`~274–310 W`). Because the cap is `350 W` (not `270 W`) and the card throttled, these numbers are **not** apples-to-apples with the locked `270 W` `v0.4` run above or HyperQwen's `270 W` cap; `BASE 0x0` (`v0.4` path) is also benchmarked on the exact same card below for direct `v0.7` isolation.

### A. Single Unified Default (`v0.7`, `AASM_OPT9_MASK=0x7D25`) & Ablated-Off Features

**Enabled by default (100% lossless `NVFP4 + W8`, `AASM_GDN_FP32=1`, `AASM_DF_W4=0`, `AASM_DENSE_W4=0`, `AASM_DF_SHORT_K=98304`, `AASM_VERIFY_PF_MIN=96`):**
- `0x0001` — Single-launch 30-layer GDN tree commit (`gdn_tree_commit_all30_{bf16,f32}`, 1 launch vs. 60).
- `0x0004` — Fused router GEMV + top-8 + expert grouping (`router_gemv_topk_group_m16`, 1 launch vs. 2 × 40).
- `0x0020` — Ordered zero-float-atomic fused `W4` split-K (`gemm_w4_mma_sk_det_fused`).
- `0x0100` — `98,304`-token frequency-shortlisted DFlash2 LM-head screen (`0..98,271` + 32 specials `248,044..248,075`), automatically falling back to the full 248K graph whenever any of the last 16 tokens falls in `[98,272..248,043]` (`95–100%` hit rate on English/code; target verification remains 100% exact 248K).
- `0x0400` — Contiguous `2.90 MiB` `M <= 16` scratch (`d_l2_hot`) pinned in L2 (`hitRatio = 1.0`, gated on `run_lm_head` so short prefills and NLL write directly to `db_mixed`; unpinned during prefill/NLL).
- `0x0800` — Disjoint pinned host DMA staging (`PinnedHostStage`) + `CU_CTX_SCHED_SPIN` (`AASM_CTX_SPIN=1`).
- `0x1000` — Lazy `skip_qsa_idx` when `prompt_len + max_new + reserve < 2,052`.
- `0x2000` — Calibrated `df_lattice_build_m16_cal` (19-config sweep confirmed `beta_log=1.0, beta_bilin=1.0, c_base=6.8, c_tok=0.50, M_max=12, br=2` optimal).
- `0x4000` — Merged-lookup guard (`lk_from_followed || k_merge >= 4`).
- `AASM_VERIFY_PF_MIN=96` — Raised from `64` after `verify_ms` crossover showed batch kernels beat prefill by `~2.0–2.5 ms` at `M=64` (`31.5` vs. `34.0 ms`), with prefill winning at `M >= 96`.

**Tested live and kept OFF by default:**
- `0x0200` (`lm_head_hi2_*`, `AASM_LM_HI2_PREALLOC=0`): Bit-exact, but the 2-bit Cauchy-Schwarz radius is `4×` wider than `hi4`, overflowing 91–100% of rows (`1.35M–1.99M` survivors vs. `65` for `hi4`).
- `0x0008` / `0x0010` (cooperative `hc_cn_down` / `hc_cn_down_up`): `+0.111 ms` / `+0.683 ms` slower (72/82 CTAs forced to `.maxnreg 96` + global DRAM barriers × 81 layers).
- `0x0002` (32-CTA fused `gdn_delta_recur_gnorm_tree2`): `+0.249 ms` slower (leaves 50/82 SMs idle vs. 256-CTA `gdn_delta_recur_tree2`).
- `0x0080` (`gemm_w4/w8_mma_cs_m16`): `+0.435 ms` slower than double-buffered `_db` kernels.
- `0x0040` / `0x8000` (`moe_w13/w2_*_f16_cs`): Slightly slower end-to-end (`8.90/9.05` vs. `8.73/8.74 ms`) with a tie-break difference.
- **Automated SASS control-word tuning (`aasm.primitives.sass_tune`, 27 ABAB trials on 8 hot kernels):** Kept the stock `ptxas 12.8.93` cubin — best single policy (`gemm_w4_mma_db` `ldgsts_yield0`) was `+0.25%` (4/7 wins, noise floor) and the 4-policy combo was `−0.13%` (2/7 wins). Notably, `sass_tune`'s correctness gate caught a deterministic `diff=4` when flipping `yield=0→1` on a single `HMMA.16816.F32` at `stall=15` in `moe_w2_dedup_mma_slots_cs`. Inspecting all `97,056` `ptxas 12.8.93` instructions confirmed `0` occurrences of `yield=1` at `stall=0` or `stall >= 12`, so `sass_tune` now guards `yield1` to `1 <= stall <= 11`.
- **Weight Shannon-entropy audit (`aasm.primitives.entropy`):** `NVFP4 E2M1` = `3.9415 / 4.000` bits (only `1.46%` slack — runtime Huffman decode skipped), `E4M3` scales = `4.7191 / 8.000` (`min=59, max=126, sign0=100%`), `W4 GDN` = `3.5144`, `W8` `HC/QSA/Shared` = `7.148 / 7.216 / 7.194` (high nibble `3.187–3.250`, low nibble `3.999`), `lm_head` `hi4/lo4` = `3.4819 / 3.9998`.

### B. `v0.7` vs. `v0.7b` Single-Stream Suite (Stock 350 W, Thermally Throttled Host, `max_seq=8,712`)

Cool graph-timed `tree_parts` (`~54–60 °C`, `~1,850 MHz`): `BASE 0x0000` `0.913 + 0.322 + 0.078 + 6.974 =` **`8.287 ms`** → `v0.7 0x7D25` (`KS=65536, df_w4=2`) `0.551 + 0.234 + 0.076 + 6.283 =` **`7.144 ms`** (`−13.8%`, `+16.0%` faster per step); at default `KS=98304`, draft is `0.710 ms` (`df_w4=0`) / `0.597 ms` (`df_w4=2`), and `BF16` GDN commit drops to `0.164 ms` (`−49.1%`).

Cool `verify_ms` (`microbench`, `1,818 MHz`, `0% sw_thermal`): `M=1: 4.629`, `2: 5.107`, `4: 5.981`, `6: 6.341`, **`8: 6.751`**, `16: 8.949`, `32: 15.530`, **`64: 26.115`** (`−4.31 ms` vs. `v0.4` `30.429`), **`128: 44.063`** ms; chain DFlash2 draft `1.016–1.120 ms`.

| Workload (DFlash2 `mode=3` unless noted) | `v0.7` Lossless (`350 W` throttled) | `v0.7` Mean SM / `sw_th` | `v0.7b` Opt-In (`W4_G32` + `DF_W4` + `BF16` GDN) |
| :--- | :---: | :---: | :---: |
| **Base `B=1`** (`tok/s` / `ms`) | **`230.3`** (`4.343 ms`, `61.9%` SOL) | `1,820 MHz` / `34.8%` | **`235.1`** (`4.253 ms`) |
| **Prefill-2048** real (`base` / `dflash`) | **`8,674.4`** / **`8,045.6`** | `1,499 MHz` / `63.8%` | — |
| **Prefill-8192** real (`base` / `dflash` / syn) | `6,681.2` / `7,123.2` / `7,875.5` *(cool `8,521` in `test_spec`)* | `1,528 MHz` / `60.6%` | — |
| **`al_eval`** Prose / Math / Code | **`251.2`** / **`588.5`** / **`501.1`** | `1,644 MHz` / `97.1%` | `258.6` MTP (`221.5` DF) / **`646.4`** / **`555.9`** |
| **`board` non-think** Prose / Code / JSON / Edit | **`332.6`** / **`489.7`** / **`518.5`** / `719.0` MTP (`686.0` DF) | `1,622 MHz` / `99.4%` | `321.0` / **`553.6`** / **`540.3`** / `705.8` |
| **`board` thinking** Prose / Code / JSON / Edit | **`395.4`** / **`434.9`** / **`421.4`** / **`640.7`** | `1,622 MHz` / `99.4%` | `382.4` / **`599.3`** / **`453.7`** / **`720.5`** |
| **`copy_bench`** `insert` / `repeat` / `rename` / `json:40` | `2,217.0` / `2,181.4` / `1,495.2` MTP / `899.3` | `1,574 MHz` / `95.2%` | — |
| **`qa_eval`** (65 arithmetic) | **`65 / 65`** (`329.2 tok/s`, 0 cross-mode diffs) | `1,515 MHz` / `91.7%` | **`64 / 65`** (`344.5 tok/s`, 0 cross-mode diffs) |
| **`GSM8K-200`** mean / pooled (`acc`, peak) | **`613.6`** / `562.0` (**`194/200`**, `858.8`) | `1,592 MHz` / `89.1%` | **`616.6`** / `584.2` (**`196/200`**, `897.8`) |
| **`HumanEval-164`** mean / pooled (`pass@1`, peak) | **`791.6`** / `767.6` (**`151/164`**, `1,279.5`)* | `1,599 MHz` / `80.4%` | `768.1` / `746.9` (**`147/164`**, `1,094.3`) |

*\*`v0.7` flipped 3 HumanEval problems vs. `v0.4` DFlash2 (`+75, −89, −108` → `151/164`, matching `v0.4` MTP's `151/164`) from raising `AASM_VERIFY_PF_MIN` from `64` to `96` (`M=64..95` lookup verify switches from `HMMA.F16` prefill to `HMMA.F32` batch).*

### C. LocalMaxxing RTX 3090 (7-Iter Odd-Median, Same 7 Deterministic Nonces, Stock 350 W Host)

All runs below use stock `9,501 MHz` GDDR6X (no OC) and identical SHA-256 128-bit `[LocalMaxxing cache-bust nonce: ...]` prompts across configs (`max_seq=4,096`). For context, the `#1` overall `1× RTX 3090` LocalMaxxing entries (`qwen4_fast v0.4.0` `465.3` / `seppia v0.7.0` `433.8 tok/s`) ran `IQ4_XS` on a `350 W` overclocked rig (`+120 MHz` SM, `+2,200 MHz` GDDR6X).

| Case (`o=1024` unless noted) | Config | Median `tok/s` (`[min..max]`) | `AL` | `ms/step` | Prefill `tok/s` | Med SM / `sw_th` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `robotics` (`t=1, lk=1`) | `BASE 0x0` (`v0.4`) | `346.3` `[336.1..408.0]` | `3.20` | `9.08` | `5,714.0` | `1,815 MHz` / `4.5/20.9s` |
| `robotics` (`t=1, lk=1`) | **`v0.7` default** | **`375.0`** `[356.8..436.5]` | `3.20` | **`8.53`** | `5,691.6` | `1,815 MHz` / `4.0/19.3s` |
| `robotics` (`t=1, lk=0`) | **`v0.7` default** | **`379.3`** `[349.7..427.2]` | `3.28` | `8.72` | `5,477.9` | `1,635 MHz` / `18.5/19.3s` |
| `robotics` (`t=1, lk=1`) | `v0.7` + `df_w4=2` | **`407.8`** `[286.4..422.5]` | `3.40` | **`8.31`** | `5,698.1` | `1,845 MHz` / `0.0/21.3s` |
| `robotics` (`t=1, lk=1`) | `v0.7b` (`W4` + `BF16` GDN) | **`413.4`** `[247.0..466.1]` | `3.55` | `8.41` | **`5,718.8`** | `1,845 MHz` / `0.0/21.5s` |
| `robotics` (`t=1, lk=0`) | `v0.7b` (`W4` + `BF16` GDN) | **`428.1`** `[340.6..509.1]` | `3.53` | **`8.24`** | `5,570.7` | `1,770 MHz` / `10.3/19.9s` |
| `logtally` (`t=1, lk=1`) | `BASE 0x0` (`v0.4`) | `377.9` `[359.2..468.3]` | `3.31` | `8.84` | `4,922.3` | `1,755 MHz` / `6.4/23.5s` |
| `logtally` (`t=1, lk=1`) | **`v0.7` default** | `376.2` `[364.0..486.9]` | `3.31` | **`8.66`** | `4,778.7` | `1,605 MHz` / `18.6/20.8s` |
| `logtally` (`t=1, lk=0`) | **`v0.7` default** | **`402.6`** `[370.3..505.9]` | `3.32` | **`8.39`** | `4,911.3` | `1,920 MHz` / `4.7/27.0s` |
| `logtally` (`t=1, lk=1`) | `v0.7` + `df_w4=2` | `390.3` `[368.3..521.3]` | `3.31` | `8.48` | `4,878.0` | `1,905 MHz` / `13.0/21.5s` |
| `logtally` (`t=1, lk=1`) | `v0.7b` (`W4` + `BF16` GDN) | **`403.5`** `[377.3..420.9]` | `3.37` | **`8.35`** | `4,832.3` | `1,665 MHz` / `16.5/19.5s` |
| `logtally` (`t=1, lk=0`) | `v0.7b` (`W4` + `BF16` GDN) | **`409.8`** `[370.2..419.5]` | `3.33` | `8.42` | `4,826.3` | `1,680 MHz` / `13.8/20.1s` |
| `robotics` (`t=0, lk=0`) | `v0.7` / `v0.7b` | `358.7` / `350.6` | `3.10` / `3.02` | `8.65` / `8.61` | `5,614.2` | `1,920` / `1,680 MHz` |
| `logtally` (`t=0, lk=0`) | `v0.7` / `v0.7b` | `531.7` / **`556.0`** | `4.92` / `5.14` | `9.07` / `9.23` | `4,849.3` | `1,755` / `1,635 MHz` |
| `robotics` (`t=1, o=320, lk=1`) | **`v0.7` default** | **`709.2`** `[630.3..717.9]` | `6.38` | `8.95` | `5,702.6` | `1,815 MHz` / `0.0/4.0s` |
| `robotics` (`t=1, o=320, lk=0`) | `v0.7` default | `686.1` `[622.2..711.9]` | `6.13` | `8.94` | `5,637.4` | `1,935 MHz` / `0.0/18.6s` |
| Fixed non-nonce (`robo` / `log`) | `v0.7` / `v0.7b` | `412.9` / `417.2` · **`501.1`** / `411.5` | `3.61`/`3.55` · `4.85`/`3.43` | `8.76`/`8.51` · `9.68`/`8.34` | — | `1,710` · `1,590–1,635 MHz` |

### D. `v0.7` / `v0.7b` Verification & NLL A/B (`nll_v07b_ab.json`)

- **Memory safety:** `compute-sanitizer --tool memcheck --error-exitcode=1 --report-api-errors=no` exited with **`0 errors`** on both `v0.7` (covering `mode=0/1/3`, `eval_nll`, and sparse `L=2,100`) and `v0.7b` (covering `mode=3` and `M<=16` `W4_G32` `eval_nll`).
- **Parity & determinism (`v0.7`):** `1,024 / 1,024` bit-exact parity vs. `BASE 0x0` (`diff = -1`) on both fixed and nonce-0 `robotics` and `logtally`; `test_spec.py --skip-board` passed (`max_seq=8,712`, `1,663.1 MiB` free VRAM); `repeat_check` **`7 / 7`** prompts `distinct=1` across `base`, `mtp`, `dflash`, and 16-step full-head paths with **0 diffs vs. full-head** on all 7 prompts (including `select` at `2,863` tokens); `board` (`7/8` `mtp==dflash`) and `copy_bench` (`4/4` `mtp==dflash`) match `v0.4` token-for-token.
- **16 × 2,048-token NLL A/B (`32,752` predicted tokens: 8 C++ + 8 HumanEval windows; `q4s_prefill_eval_nll` uses `M<=16` batch verify when `dense_w4 > 0` so the actual `W4_G32` weights are measured):**

| Config | Mean NLL | `Δ` vs. `W8 FP32` | C++ NLL | HumanEval NLL | End-of-Window Top-1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0.7` (`W8`, `prefill_fp32=1`) | `0.559421` | `0.000000` | `0.906299` | `0.212543` | `16 / 16` |
| `v0.7` (`W8`, `prefill_fp32=0`, default) | `0.560782` | **`+0.001361`** *(≤ 0.002)* | `0.908788` | `0.212776` | `16 / 16` |
| `v0.7b` (`W4_G32`, `gdn_fp32=1`) | `0.612051` | `+0.052630` | `0.959464` | `0.264638` | `16 / 16` |
| `v0.7b` (`W4_G32`, `gdn_fp32=0`) | `0.613047` | `+0.053626` | `0.960962` | `0.265132` | `16 / 16` |

*Because round-to-nearest `W8 → W4_G32` on 183 dense `HC/QSA/PLE` matrices adds `+0.0526` nats/tok (while `BF16` GDN adds `+0.0010`), drops `HumanEval-164` from `151/164` to `147/164` and `qa_eval` from `65/65` to `64/65`, and causes `mode=1/3` (`W4_G32`) to diverge from `mode=0` `B=1` (`W8`) at tokens 4–30 on `board`, `v0.7b` remains strictly opt-in (`AASM_DENSE_W4=2 AASM_DF_W4=2 AASM_GDN_FP32=0`) and `v0.7` lossless stays the sole default.*
