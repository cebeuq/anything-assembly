# Qwen4-35B-A3B on RTX 3090 (`aasm` SM 8.6 PTX Engine)

Standalone NVIDIA RTX 3090 (SM 8.6) inference engine for **`Qwen4-35B-A3B`** written directly in SM 8.6 PTX using `anything-assembly` (`aasm`), with zero PyTorch, vLLM, Triton, or cuBLAS in the inference hot path.

See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [bench_results.json](bench_results.json) for full head-to-head results against `syv-ai/HyperQwen`, telemetry, and LocalMaxxing 3090 comparisons.

## Key Results (1× RTX 3090, Exact 270 W Stock Cap)

Measured with `enforced.power.limit = 270.0 W` (no overclock, no `gpu-unlock`, stock `9,501 MHz` GDDR6X), `AASM_GDN_FP32=1`, and zero-atomic deterministic reductions:

- **Prefill (real prompts, 4K aliased chunk):** `2,048` **`8,017.7 tok/s`** (`255.44 ms`, **+37.0%** vs HyperQwen `5,854`), `4,096` **`7,893.3 tok/s`** (`518.92 ms`), `8,192` **`7,486.7 tok/s`** (`1,094.21 ms`, **+31.9%** vs `5,677`, **+19.0%** vs `6,290` @ 4K chunk)
- **Base `B=1` (no drafter):** **`225.6 tok/s`** (`4.433 ms/tok`, `60.5%` DRAM SOL) vs HyperQwen `194 tok/s` (**+16.3%**)
- **`al_eval`:** **`240.9`** prose (**+6.6%**), **`570.8`** math (**+30.3%**), **`481.1`** code (**+15.1%**)
- **`board.py` (256 new tok):** **7 / 8** wins against HyperQwen's standard `MODE=mtp` / `MODE=dflash` modes
- **`GSM8K-200`:** **`595.8 tok/s`** mean of problem rates / `566.5` pooled (`194/200 = 97.0%`, **+9.2%** vs HyperQwen `545.4`)
- **`HumanEval-164`:** **`766.8 tok/s`** mean / `783.1` pooled (**`152/164 = 92.68%`**, tying HyperQwen's accuracy; `-12.9%` vs `880.7` mean)
- **`copy_bench` (220-line file edits):** **`2,268.1 tok/s`** (`insert`, exact), **`2,214.3 tok/s`** (`repeat`, exact), **`1,537.1 tok/s`** (`rename`, 219/220 lines), **`895.1 tok/s`** (`json:40`, exact)
- **LocalMaxxing 3090 (7-iter odd-median, cache-bust nonces):** **`358.4 tok/s`** (`robotics`, `o=1024`, lookup on; `353.9` lookup off), **`350.9 tok/s`** (`logtally`, `o=1024`; `354.6` with `AASM_DF_W4=2`), **`626.5 tok/s`** (`robotics`, `o=320`)
- **Verification:** **209 / 209** custom kernels with **0 register spills** (`97,056` SASS instructions in `v0.7`; `186 / 186` in the locked `270 W` `v0.4` run); `compute-sanitizer --tool memcheck` **0 errors**; `qa_eval` **65 / 65** across all 3 modes (`0` differing answers); `repeat_check` **7 / 7** prompts (`12/12` runs bit-identical across all modes and 16-step full-head paths); FP16 vs FP32 NLL **`+0.000535`** (`2,048` window, `264,971` tok) and **`+0.000708`** (`8,192` window, `265,069` tok).

### `v0.7` (`OPT-9`) & `v0.7b` Opt-In Update (Stock 350 W, Thermally Throttled Host)

On a stock `350 W` RTX 3090 (`9,501 MHz` GDDR6X, no OC; note the host ran in `sw_thermal` on 80–99% of sustained decode samples, throttling SM clocks to `1,515–1,644 MHz`), `v0.7` (`AASM_OPT9_MASK=0x7D25`, `AASM_DF_SHORT_K=98304`, `AASM_VERIFY_PF_MIN=96`, 100% lossless) reached **`375.0`/`379.3 tok/s`** (`robotics`, `o=1024`, `lk=1/0`, `ms=8.53` vs. `BASE 0x0` `346.3`/`9.08`, `-1` parity), **`376.2`/`402.6 tok/s`** (`logtally`, peak **`505.9`**), **`709.2 tok/s`** (`robotics`, `o=320`), **`5,702.6 tok/s`** (`robotics` prefill), **`8,674.4 tok/s`** (`Prefill-2048`), **`230.3 tok/s`** base, **`613.6 tok/s`** `GSM8K-200` (`194/200`), and **`791.6 tok/s`** `HumanEval-164` (`151/164`), with `memcheck` **0 errors**, `qa_eval` **65/65**, and `repeat_check` **7/7** (`0` diffs vs. full-head). The opt-in `v0.7b` lane (`AASM_DENSE_W4=2 AASM_DF_W4=2 AASM_GDN_FP32=0`, load-time `W4_G32` on 183 dense matrices, `−279.4 MB/step`) reached **`413.4`/`428.1 tok/s`** (`robotics`, peak **`509.1`**), **`403.5`/`409.8 tok/s`** (`logtally`), **`646.4`** `al_eval` math, **`555.9`** code, and **`196/200`** `GSM8K-200` (`616.6 tok/s`), at a measured **`+0.0536`** nats/tok 16×2K NLL shift (`HumanEval-164` `147/164`, `qa_eval` `64/65`). See Section 6 of [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [`bench_v07_350w.json`](bench_v07_350w.json) / [`bench_v07b_350w.json`](bench_v07b_350w.json) / [`lmx_v07_results.json`](lmx_v07_results.json) / [`nll_v07b_ab.json`](nll_v07b_ab.json).

## File Layout

### Core engine and tooling
- `build.py` — Parallel builder: runs all 5 PTX generators, assembles `sm_86` `.cubin`s with optional `--check-zero-spills`, profiles with `aasm sass-profile`, and compiles `libqwen4_spec.so`.
- `pack_weights.py` — Packs `Qwen4-35B-A3B` (NVFP4/W4/W8 + 4+4 LM head + MTP) and `RadixArk/Qwen4-35B-A3B-Dflash2` into a single SM 8.6 lane-direct 21.37 GB GPU arena (`1,449` tensors).
- `qwen4_spec_engine.cpp` — Unified CUDA Driver API engine (`mode=0` Base, `mode=1` MTP + Lookup, `mode=3` DFlash2 Lattice-DDTree + Lookup) plus embedded utility PTX.
- `qwen4_engine.cpp` / `run_b1.py` — Standalone `B=1` runner and Python bindings (`SpecEngine`, official tokenizer/chat template).
- `run_full_bench.py`, `run_qa_eval.py`, `test_spec.py`, `ref_qwen4.py` — Full benchmark harness (with telemetry, NLL A/B, and `repeat_check`), QA suite, parity checks, and PyTorch reference validator.

### PTX generators (5 modules, 209 kernels, 0 spills)
- `gen_ptx_sm86.py` → `kernels_core_sm86.ptx` — 23 `B=1` core GEMV/MoE/HC/LM-head kernels (max 42 regs).
- `gen_ptx_ops_sm86.py` → `kernels_ops_sm86.ptx` — 26 `B=1` GDN, QSA, PLE, router, and exact/multi-CTA 4+4 rescore kernels (max 48 regs).
- `gen_ptx_batch_sm86.py` → `kernels_batch_sm86.ptx` — 98 batched verify (`MAX_M=128`), MTP, and tree-spec kernels (max 128 regs), mixing in:
  - `gen_ptx_batch_fast.py` — double-buffered W4/W8/MoE MMA verify and compact LM-head refine kernels.
  - `gen_ptx_tree_spec.py` — Lattice-DDTree builder (with optimal best-first stopping) and tree GDN/QSA/PLE/commit kernels.
  - `gen_ptx_batch_opt8.py` — ordered zero-float-atomic split-K W8, wave-scaled HC-up, and fast `M=16` LM-head screen.
  - `gen_ptx_moe_opt8.py` — 40-register L2-streaming (`.cs`) MoE W13/W2 kernels.
  - `gen_ptx_batch_opt9.py` — 1-launch 30-layer GDN tree commit, fused router top-k+group, and experimental fused HC/GDN kernels.
  - `gen_ptx_batch_opt9b.py` — ordered fused `W4` split-K, `hc_up_mix_mma_wave_w4` (`v0.7b`), and experimental `.cs` / FP16-accum variants.
  - `gen_ptx_lm_opt9.py` — `98,304`-token frequency-shortlisted DFlash2 LM head and optional `hi2+mid2+lo4` hierarchical target screener.
  - `gen_ptx_tree_opt9.py` — calibrated `df_lattice_build_m16_cal` with telemetry outputs (`p_tail`, `exp_gain`).
- `gen_ptx_dflash_sm86.py` → `kernels_dflash_sm86.ptx` — 25 DFlash2, `qsa_flash_mma`, and router kernels (max 126 regs), mixing in:
  - `gen_ptx_dflash_fast.py` — Tensor-Core split-KV `df_gqa_attn` and pointer-graphed context-append/QSA-indexer prep.
  - `gen_ptx_dflash_opt8.py` — fused 248K `df_lm_screen_m7_topk16`, top-16 merge/rescore, and load-time `W8 -> W4_G32` requantizer.
- `gen_ptx_prefill_sm86.py` → `kernels_prefill_sm86.ptx` — 37 chunked prefill kernels (`MAX_M_PREFILL=4096`, max 166 regs), mixing in:
  - `gen_ptx_prefill_gemm.py` — `HMMA.F16` / `HMMA.F32` W4/W8/MoE GEMMs (BF16 slots, 2 CTAs/SM `BM=64`) and HC-up.
  - `gen_ptx_prefill_gdn.py` — `HMMA` chunked WY GDN intra-chunk and carry-out kernels.
  - `gen_ptx_prefill_qsa.py` — `HMMA` sparse QSA FA2 (`95,232 B` dsmem) and fast top-512 indexer.
  - `gen_ptx_prefill_fast.py` — BF16 router GEMM, parallel PLE gate/conv, row power-of-2 shift, and HC-down SiLU.

## Build & Reproduce (RTX 3090, CUDA 12.8+)

```bash
# 1. Pack Qwen4-35B-A3B + DFlash2 weights into the GPU arena
python3 pack_weights.py

# 2. Generate PTX, assemble SM 8.6 cubins (failing on any spill), and compile libqwen4_spec.so
python3 build.py --check-zero-spills

# 3. Run unit/parity checks (requires prefill cubin)
AASM_REQUIRE_PREFILL=1 python3 test_spec.py

# 4. Run full 270 W benchmark suite (requires HyperQwen bench checkout in HYPERQWEN_BENCH_DIR)
AASM_REQUIRE_PREFILL=1 python3 run_full_bench.py \
  --require-power-limit 270 --exact-power-limit --soak-ms 350 --max-seq 8712 \
  --suite-modes dflash,mtp --out bench_270w.json
```

### Selected Runtime Environment Variables

| Variable | Default | Purpose |
|---|---:|---|
| `AASM_PREFILL_CHUNK` | `4096` | Prefill chunk size (auto-steps down if VRAM is tighter) |
| `AASM_PREFILL_FP32` | `0` | Set `1` to force FP32-accumulated prefill reference path |
| `AASM_GDN_FP32` | `1` | Keep GDN recurrent state in FP32 (`0` uses BF16) |
| `AASM_SPARSE_QSA` | `1` | Enable sparse top-512 QSA indexer past `2,048` tokens |
| `AASM_BF_MASK` | `0x2FF5F` | Bitmask enabling ablated fast batch-verify kernels |
| `AASM_TREE_SPEC` | `1` | Enable Lattice-DDTree speculative drafting in `mode=3` |
| `AASM_TREE_M_MAX` | `12` | Max tree nodes verified per step (`2..16`) |
| `AASM_TREE_MAX_BR` | `2` | Max branches per tree depth (`0..4`) |
| `AASM_TREE_C_TOK` | `0.50` | Marginal per-token cost used by optimal tree stopping |
| `AASM_DF_LM_FUSED` | `1` | Use fused full-vocab top-16 DFlash2 LM-head screen |
| `AASM_DF_GQA_SPLITS` | `8` | Split-KV partitions for `df_gqa_attn_mma_part` |
| `AASM_DF_W4` | `0` | Opt-in draft-only `W4_G32` cache (`0..2`; `126.6 MiB` lazy alloc, zero target impact) |
| `AASM_DENSE_W4` | `0` | Opt-in target dense `W4_G32` cache (`0`=lossless `W8`, `1`=`qsa+hc_down+ple`, `2`=`+hc_up`, `342.6 MiB`) |
| `AASM_OPT9_MASK` | `0x7D25` | Bitmask enabling ablated `OPT-9` lossless kernels, L2 hot scratch, pinned DMA, and shortlist draft head |
| `AASM_DF_SHORT_K` | `98304` | DFlash2 draft LM-head shortlist size (auto-falls back to full 248K on rare tokens) |
| `AASM_CTX_SPIN` | `1` | Enable `CU_CTX_SCHED_SPIN` for low-latency CUDA stream sync |
| `AASM_VERIFY_PF_MIN` | `96` | Route large lookup verifies (`M >= N`) through prefill kernels |
