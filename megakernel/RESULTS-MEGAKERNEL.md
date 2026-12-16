# `anything-assembly` (`aasm`) — Whole-Model Pure SM86 PTX Megakernel Results

**Model:** `Qwen/Qwen3.5-0.8B` (24 hybrid layers: 18× Gated DeltaNet + 6× Full Attention, 248,320 vocab, native `mtp.layers.0`)
**Hardware:** NVIDIA GeForce RTX 3060 12 GiB (GA106, SM 8.6, 28 SMs, 329.5 GB/s measured STREAM bandwidth, PCIe non-P2P across 2 GPUs for TP=2 runs)
**Software Stack Deleted:** `0` PyTorch, `0` CUDA C++, `0` cuBLAS, `0` cuDNN, `0` Triton, `0` `libcudart`, `0` NCCL. Every `aasm` binary links **only** `libcuda.so.1`, `libc`, and `libm` and executes 128 autoregressive tokens in **one single cooperative GPU launch** (`0` CPU round-trips).

---

## Verified `tg128` Scoreboard (Apples-to-Apples Lanes)

| Engine / Version | Lane (Precision / Mode) | GPUs | `tg128` (`tok/s`) | `ms/tok` | vs `llama.cpp` BF16 | vs `llama.cpp` Q4_K_M | Verification |
|---|---|---:|---:|---:|---:|---:|---|
| **HF PyTorch + Hub Kernels** (warmed) | Uncompressed BF16 | 1 | `31.65` | `31.60` | `0.20×` | — | Median of 3 warmed runs (GPU 2) |
| **`llama.cpp`** (`-ngl 99 -fa 1 -sm layer`) | Uncompressed BF16 (`1.44 GiB`) | 2 | `148.41 ± 0.35` | `6.74` | `0.96×` | — | `-sm row` fails on non-P2P RTX 3060 |
| **`llama.cpp`** (CUDA Graphs + FA) | Uncompressed BF16 (`1.44 GiB`) | 1 | `155.05 ± 0.16` | `6.45` | `1.00×` | — | `llama-bench -ngl 99 -fa 1 -p 0 -n 128 -r 5` |
| **`Luce-Org/lucebox`** (CUDA C++ megakernel) | Uncompressed BF16 (`1.50 GB`) | 1 | `158.21` | `6.32` | `1.02×` | — | Built & timed on GPU 2 (exact 128 steps) |
| **`aasm` v1** — Pure Raw PTX | Uncompressed BF16 | 1 | **`199.96`** | **`5.001`** | **`1.29×`** | — | **93.8% STREAM**, L0/L3/L23 cos `0.99998/0.99999/0.99981`, `memcheck: 0 err` |
| **`aasm` v2.1** — Pure Raw PTX Lossless | **100% Bit-Exact Lossless BF16** (12-bit body + exact Cauchy-Schwarz `lm_head`) | 1 | **`294.82`** | **`3.392`** | **`1.90×`** (`1.86×` vs Lucebox) | — | **0 bit diffs across 497.61M weights**, **138.2% of BF16 SOL**, `0` spills, `memcheck: 0`, `racecheck: 0` |
| **`aasm` v8.1** — **Apotheosis Lossless MMA Tree** | **100.000% Bit-Exact Lossless BF16** (12-bit MMA + `0x6400` Q8 exact 248K `lm_head`, **Zero PCIe**) | 1 | **`579.66`** (`410.39`–`579.66`) | **`1.725`** | **`3.74×`** | **`1.66×`** | **0 bit diffs / 497.61M weights**, **`32/32` exact vs HF BF16**, **271.8% BF16 SOL**, `memcheck: 0`, `racecheck: 0` |
| **`llama.cpp`** (`-ngl 99 -fa 1 -sm layer`) | `Q4_K_M` (`511.5 MiB`) | 2 | `322.65 ± 0.57` | `3.10` | `2.08×` | `0.92×` | `-sm row` fails (`does not support split buffers`) |
| **`llama.cpp`** (CUDA Graphs + FA) | `Q4_K_M` (`511.5 MiB`) | 1 | `349.92 ± 0.38` | `2.86` | `2.26×` | `1.00×` | `llama-bench -ngl 99 -fa 1 -p 0 -n 128 -r 5` |
| **`aasm` v3** — Pure Raw PTX W4A16 | Interleaved-`FP16x2` `Q4_g128` (`437 MB/tok`) | 1 | **`567.99`** | **`1.761`** | **`3.66×`** | **`1.62×`** | `0` spills, `memcheck: 0`, `racecheck: 0`, `lm_head = 402.2 µs` (**101.4% STREAM**) |
| **`aasm` v5** — Zero-NCCL 2-GPU Federation | Sharded `TP=2` W4A16 (`218.7 MB/tok/GPU`, `B=1`) | 2 | **`697.56`** | **`1.434`** | **`4.50×`** | **`1.99×`** (`2.16×` vs 2-GPU llama.cpp) | `0` spills (`109` regs), `5.96 µs/AR` PCIe mailbox, **`129/129` exact vs v3**, `memcheck: 0` |
| **`aasm` v4** — Pure Raw PTX Fused Native-MTP | W4A16 + Chained `mtp.layers.0` (`K=2, 3`, 1 GPU) | 1 | **`712.54` – `973.17`** | **`1.028` – `1.403`** | **`4.60×` – `6.28×`** | **`2.04×` – `2.78×`** | **`129/129` exact vs v3**, `0` spills, `memcheck: 0`, `racecheck: 0` |
| **`aasm` v10.3** — **Apotheosis W4A16 MMA Tree** | `Q4_g128` + SM86 `mma.sync` Spec Tree (**1 GPU, Zero PCIe**) | 1 | **`675.03` – `1,054.85`** | **`0.948` – `1.481`** | **`4.35×` – `6.80×`** | **`1.93×` – `3.01×`** | **`129/129` exact on all 4 prompts**, **494.6% BF16 SOL**, **`33.3×` PyTorch**, `memcheck: 0`, `racecheck: 0` |
| **`aasm` v6** — Zero-NCCL 2-GPU + Fused Native-MTP | Sharded `TP=2` W4A16 + Replicated `mtp.layers.0` + 16K/GPU draft head | 2 | **`828.57` – `1,112.52`** | **`0.899` – `1.207`** | **`5.34×` – `7.18×`** | **`2.37×` – `3.18×`** (`3.45×` vs 2-GPU llama.cpp) | **`129/129` exact vs 1-GPU v3 on all 4 prompts (`1,548/1,548` toks)**, `0` spills (`K=2,3`), **`memcheck: 0`**, **`racecheck: 0`** |

> **See also [RESULTS-APOTHEOSIS.md](RESULTS-APOTHEOSIS.md)** for full single-GPU Zero-PCIe Project Apotheosis benchmarks, including **`aasm-vit` (`DINOv2-ViT-B/14`, `108.82 img/s` / `33.10 TFLOPS` = `1.57×` `torch.compile max-autotune`)**, direct SM86 ELF `HMMA` SASS binary scheduling (`+4.02%` vs `ptxas -O3`), and the AWQ 3-bit honesty gate.

> **Physical Speed-of-Light (SOL) Reference:** Uncompressed BF16 reads `1.545 GB/tok` on a `329.5 GB/s` RTX 3060 → hard uncompressed 1-GPU ceiling is **`213.3 tok/s`**. `aasm` v1 hits **93.8%** of that wall; `aasm` v2.1 breaks past it to **138.2%** with **zero bit loss**; `aasm` v4 reaches **456.3%** on 1 GPU; `aasm` v6 hits **521.6%** (**sub-millisecond `0.899 ms/tok`**) across 2 consumer GPUs with zero NCCL.

---

## Multi-Prompt Speculative Breakdown (`aasm` v4 1-GPU vs `aasm` v6 2-GPU)

All 4 prompts verify **`129/129` bit-exact greedy equivalence** against 1-GPU non-speculative `aasm` v3 (`0` rank0≠rank1 mismatches).

| Prompt | Workload Type | `aasm` v4 (1 GPU, best `K`) | `aasm` v6 (2 GPUs, `K=2`) | `aasm` v6 (2 GPUs, `K=3`) | `aasm` v6 (2 GPUs, `K=4`) | Best `tok/step` (`K=3`) | Exact vs v3 |
|---|---|---:|---:|---:|---:|---:|---|
| `warp` | Technical prose | `712.54 tok/s` (`K=2`) | **`828.57 tok/s`** | `746.99 tok/s` | `652.17 tok/s` | `1.684` (`1.561` at `K=2`) | `129/129` |
| `tech` | Architecture Q&A | `808.28 tok/s` (`K=3`) | `888.33 tok/s` | **`924.28 tok/s`** | `845.17 tok/s` | `2.098` | `129/129` |
| `code` | Python code gen | `827.39 tok/s` (`K=3`) | `930.47 tok/s` | **`935.16 tok/s`** | `919.77 tok/s` | `2.133` | `129/129` |
| `json` | Structured JSON | `973.17 tok/s` (`K=3`) | `979.76 tok/s` | **`1,112.52 tok/s`** | `996.23 tok/s` | `2.560` | `129/129` |

---

## Key Architectural Breakthroughs

1. **100% Bit-Exact Lossless 12-Bit BF16 (`aasm` v2.1 — `294.82 tok/s`):**
   - `99.9596%` of `Qwen3.5-0.8B`'s `497.61M` body weights have BF16 exponent `E ∈ [109..123]`. Scaling by `16.0` maps every in-range weight to normal FP16 (`e4 = E - 108 ∈ [1..15]`, `mant7 << 3`, `sign << 15`) with **0.0 absolute error** (`0` bit diffs across all 497.61M weights), while `e4 = 0, sm = 0` encodes zero/escape as exact `+0.0` with **zero branches** inside the FMA loop (`12 bits/weight` → `25%` DRAM reduction).
   - Paired with a **provably exact Cauchy-Schwarz `FP16x2` upper-bound `lm_head`**, only `~336 / 248,320` (`0.135%`) full BF16 rows are fetched per token while guaranteeing exact argmax.
2. **Interleaved-`FP16x2` `LOP3` W4A16 + Zero-Bank-Conflict SMEM (`aasm` v3 — `567.99 tok/s`):**
   - Packing `[w7,w5,w3,w1,w6,w4,w2,w0]` nibbles per `u32` unpacks two FP16 weights in 2 instructions (`lop3.b32 0x64006400` + `sub.f16x2`) directly into `fma.rn.f16x2`, hitting `0` register spills and `402.2 µs` for the full 248,320-row `lm_head` (**101.4% of STREAM**).
3. **Zero-Rollback Ping-Pong Exact DeltaNet + Fused Native-MTP (`aasm` v4 — `973.17 tok/s` 1-GPU):**
   - Double-buffered `g_dn_commit` indexed by `spec_steps & 1` commits accepted Gated DeltaNet updates lazily on the next step with zero state rollback and **0 `racecheck` hazards**.
   - Uniform exact MTP KV fill when `acc_len == K` eliminates KV holes; `129/129` bit-exact match to `B=1`.
4. **Zero-NCCL Bare-Metal PCIe Multi-GPU Federation (`aasm` v5 `697.56` & v6 `1,112.52 tok/s`):**
   - `llama.cpp -sm row` fails on non-P2P consumer RTX 3060s, and `-sm layer` runs slower than 1 GPU (`322.65 tok/s`).
   - `aasm` uses a lock-free 128 KB zero-copy pinned-host PCIe mailbox (`CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`) with coalesced `st.global.wt.v2/v4` + `fence.acq_rel.sys` + `.release/.acquire.sys` + `ld.global.cv.v2/v4`, achieving **`5.96 µs/AllReduce`** at `B=1` and **`10.42 µs/AllReduce`** amortized over `K=3` tokens (`3.47 µs/tok`), plus deterministic cross-GPU argmax tie-breaking.
   - Replicating the tiny `10.86 MB` `mtp.layers.0` across both GPUs requires **0 cross-GPU AllReduces during drafting**, paired with a split top-32K draft `lm_head` (`16,384 rows/GPU = 8.9 MB`).
5. **Raw SM86 128-Bit SASS Disassembly & Binary ELF Control-Code Surgery (`aasm` R5):**
   - Decoded all `6,384` SM86 128-bit instructions in `qwen35_08b_w4_w16.cubin` (100% byte-exact `.text` offset `0x1880`).
   - Inner `LM_Head` loop runs at **`stall=1`** back-to-back across `SHF` / `LOP3.LUT` / `HADD2` / `HFMA2` with `.reuse` on `0x64006400`.
   - Paired ABAB ELF control-code patching (`no_yield`: `+0.02%`, `all_yield`: `-0.37%`, `stall_minus1`: breaks fixed-latency pipeline hazards) empirically confirmed the hand-scheduled PTX + `ptxas -O3` binary already sits at GA106 silicon saturation.

---

## Source Files

- **Generators:** [gen_qwen35_ptx.py](tools/gen_qwen35_ptx.py) (v1), [gen_qwen35_lossless_ptx.py](tools/gen_qwen35_lossless_ptx.py) (v2.1), [gen_qwen35_w4_ptx.py](tools/gen_qwen35_w4_ptx.py) (v3), [gen_qwen35_w4_mtp_ptx.py](tools/gen_qwen35_w4_mtp_ptx.py) (v4), [gen_qwen35_w4_tp2_ptx.py](tools/gen_qwen35_w4_tp2_ptx.py) (v5), [gen_qwen35_w4_tp2_mtp_ptx.py](tools/gen_qwen35_w4_tp2_mtp_ptx.py) (v6).
- **Exporters:** [export_qwen35.py](tools/export_qwen35.py), [export_qwen35_lossless.py](tools/export_qwen35_lossless.py), [export_qwen35_w4.py](tools/export_qwen35_w4.py), [export_qwen35_w4_tp2.py](tools/export_qwen35_w4_tp2.py).
- **Pure-C Driver Runners (`-lcuda -lm` only):** [aasm_qwen35.c](src/aasm_qwen35.c), [aasm_qwen35_spec.c](src/aasm_qwen35_spec.c), [aasm_qwen35_tp2.c](src/aasm_qwen35_tp2.c), [aasm_qwen35_tp2_spec.c](src/aasm_qwen35_tp2_spec.c).
