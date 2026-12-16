# RTX 5090 / Blackwell Consumer SM120 (`sm_120` / `sm_120a`) Microarchitecture Playbook

## Verified Hardware Limits (GB202 / RTX 5090 / SM 12.0)
- **SMs:** **170** SMs on GeForce RTX 5090 (non-power-of-2 → dynamic multi-SM partitioning & Split-K!).
- **Warps / SM:** max **48** (1,536 threads/SM — consumer SM ceiling, same as SM86/SM89, NOT 64 like SM90/SM100).
- **Registers / SM:** 65,536 32-bit registers (max 255/thread).
- **Shared Memory / SM:** 128 KB unified L1/SMEM, max **99 KB opt-in per block** (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) — same per-block SMEM ceiling as SM86/SM89!
- **L2 Cache:** **96 MB** L2 — **42× larger than RTX 3060!**
  - **Benchmarking trap:** Models/activations `<96 MB` live completely inside L2. Flush `≥256–384 MB` between timed runs for honest cold-GDDR7 numbers, and explicitly keep recurrent states / KV / hot vocab slices L2-resident in persistent megakernels.
- **Memory Bandwidth:** 512-bit GDDR7 @ 28 Gbps = **1,792 GB/s** peak (~1,500–1,650 GB/s sustained STREAM).
- **Tensor Cores (5th-Gen Consumer — `mma.sync`, NOT `tcgen05`!):**
  - `f16` / `bf16` → `f32` accumulate: **~209.5 TFLOPS** dense (GeForce 2:1 FP32-acc throttle).
  - `f16` / `bf16` → `f16` accumulate: **~419 TFLOPS** dense (`contract-fork` lane!).
  - **Native FP8 (`e4m3`/`e5m2`, `mma.sync.aligned.m16n8k32`):** **~419 TFLOPS** (FP32-acc) / **~838 TFLOPS** (FP16-acc) dense.
  - **Native Block-Scaled FP4 (`mxfp4` / `nvfp4`, `mma.sync.aligned.m16n8k64.kind::mxf4nvf4`, requires CUDA 12.8+ & `.target sm_120a`):** **~1,676 TFLOPS** dense (`contract-fork` lane!).
  - `f32` SIMT: **~104.8 TFLOPS**.
- **Critical Distinction vs B200 (`sm_100a`):** GeForce SM120 has **NO `tcgen05`**, **NO 256 KB TMEM**, and **NO `wgmma`**! It uses warp-level `mma.sync` (including new `m16n8k64` MXFP4/NVFP4 block-scaled instructions), `ldmatrix` (plus `ldmatrix.b4x16_p64` for 4-bit unpacking!), `cp.async`, and 1-CTA TMA (`cp.async.bulk`).

## Key PTX / SASS Idioms for SM120 (`sm_120` / `sm_120a`)
- **Requires CUDA 12.8+ (`ptxas` PTX 8.7+):** Use `.target sm_120` for standard portable Blackwell kernels and `.target sm_120a` for block-scaled FP4 (`mxf4`/`nvf4`) `mma.sync.aligned.m16n8k64` instructions.
- **Saturate All 170 SMs on Small-Model Decode:** On 0.5B–3B LLMs, standard 1-warp-per-tile GEMMs (`N=3584` = 448 tiles) leave **>75% of RTX 5090's 170 SMs idle**! Use **4-warp cooperative SMEM Split-K** on `QKV` / `MLP_GateUp`, **Split-K=14/16** with L2 `red.global.add.f32` on `O_proj` / `MLP_Down`, and **128-CTA 1-block/SM DeltaNet** to pull >1 TB/s out of GDDR7.
- **Exploit the 96 MB L2 Cache:** Swizzle 2D GEMM CTA grids (`M`-grouped) and keep recurrent DeltaNet states (`18 × 1 MB = 18 MB`) + activations 100% resident in L2 across all 24 layers!
- **FP4 Block-Scaled GEMMs (`contract-fork`):** Pack 64 FP4 elements per `mma.sync.m16n8k64` with per-16 (`nvfp4`, `ue4m3`) or per-32 (`mxfp4`, `ue8m0`) micro-scaling factors; validate end-to-end perplexity/accuracy before shipping.
- **Respect the 99 KB SMEM Cap & 48 Warps/SM Limit:** Size `cp.async` pipelines identically to SM86/SM89 (`48 KB` × 2 CTAs/SM = `96 KB ≤ 99 KB`), never assume Hopper/B200's 227 KB SMEM cap.
