# HyperQwen `aasm` Race — Bare-Metal SM86 PTX Engine for Qwen4-35B-A3B

From-scratch NVIDIA RTX 3090 (SM 8.6) inference engine for **`Qwen4-35B-A3B`** written directly in PTX/SASS using `anything-assembly` (`aasm`), with zero PyTorch/vLLM/cuBLAS in the inference hot path.

See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) and [bench_results.json](bench_results.json) for full head-to-head results vs `syv-ai/HyperQwen`.

## Key Results (RTX 3090, `B=1` Single-Stream)

- **Base `B=1` (no drafter)**: **243.7–245.9 tok/s** (`4.10–4.07 ms/tok`, **68.5–69.2% DRAM SOL**) vs HyperQwen `194 tok/s` (**+26.8%**)
- **`al_eval` (400 tok)**: **283.2** prose (+25.3%), **532.5** math (+21.6%), **462.2** code (+10.6%)
- **`HumanEval-164`**: **910.3 tok/s** mean / **904.5 tok/s** pooled (`AL=13.42`, `146/164` pass@1) vs HyperQwen `880.7` mean / `691.5` pooled
- **`GSM8K-200`**: **573.5 tok/s** mean (`AL=5.71`, `195/200 = 97.5%`) vs HyperQwen `545.4 tok/s`
- **`copy_bench` (220-line file edits)**: **2,309.7 tok/s** (`repeat`), **2,235.0 tok/s** (`insert`), **1,607.2 tok/s** (`rename`)
- **Verification**: `qa_eval` **65/65** across all 3 modes; `compute-sanitizer --tool memcheck` **0 errors** across all 91 custom PTX kernels.

## File Layout

- `pack_weights.py` — Packs `Qwen4-35B-A3B` (NVFP4/W4/W8 + 4+4 LM head + MTP) and `RadixArk/Qwen4-35B-A3B-Dflash2` into a single SM86 lane-direct 21.37 GB GPU arena.
- `gen_ptx_sm86.py` → `kernels_core_sm86.ptx` — 23 `B=1` core GEMV/MoE/HC/LM-head kernels (0 spills).
- `gen_ptx_ops_sm86.py` → `kernels_ops_sm86.ptx` — 22 `B=1` GDN, QSA, PLE, router, and exact 4+4 rescore kernels (0 spills).
- `gen_ptx_batch_sm86.py` → `kernels_batch_sm86.ptx` — 32 `m16n8k16` Tensor-Core batched verify (`MAX_M=128`) and MTP kernels.
- `gen_ptx_dflash_sm86.py` → `kernels_dflash_sm86.ptx` — 14 bare-metal DFlash2, Tensor-Core FlashAttention-2 (`qsa_flash_mma`), and coalesced router (`router_gemv_bf16_v2`) kernels (0 spills).
- `qwen4_spec_engine.cpp` — Unified CUDA Driver API engine (`mode=0` Base, `mode=1` MTP + Lookup, `mode=3` DFlash2 + Lookup).
- `qwen4_engine.cpp` / `run_b1.py` — Standalone `B=1` CUDA-graphed runner.
- `run_full_bench.py`, `run_qa_eval.py`, `test_spec.py`, `ref_qwen4.py` — Full HyperQwen benchmark harness, QA accuracy suite, parity tests, and PyTorch reference validator.

## Build & Reproduce (on RTX 3090 with CUDA 12.8 & `aasm`)

```bash
# 1. Pack Qwen4-35B-A3B + DFlash2 weights into GPU arena
python3 pack_weights.py

# 2. Generate PTX and assemble SM86 cubins
python3 gen_ptx_sm86.py && ptxas -arch=sm_86 -O3 kernels_core_sm86.ptx -o kernels_core_sm86.cubin
python3 gen_ptx_ops_sm86.py && ptxas -arch=sm_86 -O3 kernels_ops_sm86.ptx -o kernels_ops_sm86.cubin
python3 gen_ptx_batch_sm86.py && ptxas -arch=sm_86 -O3 kernels_batch_sm86.ptx -o kernels_batch_sm86.cubin
python3 gen_ptx_dflash_sm86.py && ptxas -arch=sm_86 -O3 kernels_dflash_sm86.ptx -o kernels_dflash_sm86.cubin

# 3. Compile CUDA Driver API engine
g++ -O3 -shared -fPIC qwen4_spec_engine.cpp -o libqwen4_spec.so -I/usr/local/cuda/include -lcuda

# 4. Run full HyperQwen benchmark suite & memcheck
python3 run_full_bench.py
compute-sanitizer --tool memcheck --error-exitcode 1 python3 test_spec.py
```
