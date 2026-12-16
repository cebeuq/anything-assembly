# RTX 4090 / Ada Lovelace SM89 Microarchitecture Playbook

## Verified Hardware Limits (AD102 / SM 8.9)
- **SMs:** **128** on RTX 4090 (exact power-of-2 — clean tile divisibility; L40S has 142 SMs).
- **Warps / SM:** max **48** (same occupancy ceiling as SM86).
- **Registers / SM:** 65,536 32-bit registers (max 255/thread).
- **Shared Memory / SM:** 128 KB unified L1/SMEM, max **99 KB opt-in per block** (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) — same per-block SMEM ceiling as SM86!
- **L2 Cache:** **72 MB** on RTX 4090 (96 MB on full AD102 / L40S) — **32× larger than RTX 3060!**
  - **Benchmarking trap:** Models or activations `<72 MB` fit entirely in L2 and will report inflated bandwidth (`>1 TB/s`). Flush `≥192–256 MB` for honest cold-DRAM timing, and explicitly exploit L2 persistence in whole-model execution plans.
- **Memory Bandwidth:** 384-bit GDDR6X @ 21 Gbps = **1,008 GB/s** spec (~860–920 GB/s sustained STREAM).
- **Tensor Cores:**
  - `f16 × f16 → f32`: **~165 TFLOPS** on GeForce RTX 4090 (2:1 consumer FP32-acc throttle; L40S runs full-rate ~362 TFLOPS).
  - `f16 × f16 → f16`: **~330 TFLOPS** on RTX 4090 (`contract-fork` lane!).
  - **Native FP8 (`e4m3` / `e5m2`, `mma.sync.aligned.m16n8k32`):** **~330 TFLOPS** (FP32-acc) / **~660 TFLOPS** (FP16-acc) dense on RTX 4090 (`contract-fork` lane).
  - `f32` SIMT: **~82.6 TFLOPS**.
- **Not present on SM89:** No TMA, no `wgmma`, no thread-block clusters (Hopper SM90+ only).

## Key PTX / SASS Idioms for SM89
- **Extreme Ridge Point (~180–360 FLOPs/byte for FP16, ~360–720 for FP8):** Single-batch LLM decode is intensely memory-bound while large-batch ViT/DiT/prefill is compute-bound. Use W4A16/FP8 weight compression + speculative tree verification for decode, and large `128×128` / `128×256` tiles for compute-bound vision/diffusion models.
- **FP8 MMA (`m16n8k32`):** Pack 32 K-elements per `mma.sync` instruction; keep per-channel or per-block scaling in FP32 epilogues and verify end-to-end accuracy (`contract-fork` gate).
- **Respect the 99 KB SMEM Cap:** Size 2–3 stage `cp.async.cg.shared.global` buffers carefully (`BN=128` with 3 stages fits in 48–72 KB), pairing with `ldmatrix.x4` and XOR-swizzled SMEM layouts.
- **Exploit the 72 MB L2:** Swizzle CTA launch order (`M`-grouped Hilbert/zig-zag blocks) so concurrent SMs share A/B tiles inside L2, cutting GDDR6X misses by 20–40% on medium GEMMs and keeping Gated DeltaNet / KV states L2-resident.
- **GeForce FP32-acc vs FP16-acc Split:** Just like SM86, never silently switch `f32` accumulation to `f16` accumulation — declare a `contract-fork` lane and validate cosine similarity / perplexity.
