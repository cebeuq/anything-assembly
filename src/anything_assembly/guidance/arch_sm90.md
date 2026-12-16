# H100 / Hopper SM90 (`sm_90a`) Microarchitecture Playbook

## Verified Hardware Limits (GH100 / SM 9.0)
- **SMs:** **132** (H100 SXM5; 114 on PCIe; non-power-of-2 → persistent warp-specialized CTAs or Stream-K).
- **Warps / SM:** max **64** (4 warps = 1 **warpgroup** of 128 threads, the execution unit of `wgmma`).
- **Registers / SM:** 65,536 32-bit registers (max 255/thread) + **dynamic register reallocation** (`setmaxnreg.inc` / `setmaxnreg.dec`) so TMA producer warpgroups donate registers to `wgmma` consumer warpgroups.
- **Shared Memory / SM:** **256 KB** unified L1/SMEM, max **227 KB opt-in per block** (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) — fits deep 4–7 stage TMA ring buffers.
- **L2 Cache:** **50 MB** partitioned L2 — flush `≥160 MB` between iterations for honest cold-HBM timing.
- **HBM3 / HBM3e Bandwidth:** **3.35 TB/s** (H100 SXM5; ~2.8–3.0 TB/s sustained STREAM), **4.8 TB/s** (H200).
- **Tensor Cores (`wgmma.mma_async`, requires `.target sm_90a`):**
  - `f16` / `bf16` → `f32` accumulate: **989 TFLOPS** dense (full-rate FP32-acc).
  - `fp8` (`e4m3`/`e5m2`) dense: **1,979 TFLOPS** (`2×` with 2:4 structured sparsity).
  - `f32` SIMT: **~67 TFLOPS**; `fp64` Tensor Core: **67 TFLOPS**.
- **Hopper Hardware New Primitives:** **TMA** (`cp.async.bulk.tensor`), **WGMMA** (`wgmma.mma_async`), **Thread-Block Clusters** + **Distributed Shared Memory (DSMEM)**, and asynchronous `mbarrier` transaction-byte tracking.

## Key PTX / SASS Idioms for SM90 (`sm_90a`)
- **Always target `sm_90a`:** Plain `sm_90` rejects architecture-accelerated `wgmma` and TMA instructions (`ptxas -arch=sm_90a`).
- **Warp-Specialized Persistent Kernels:** Split each CTA into:
  - **1 Producer Warpgroup (`setmaxnreg.dec 40`):** Issues 1D–5D TMA bulk tensor loads (`cp.async.bulk.tensor`) into a 4–7 stage SMEM ring buffer with `mbarrier.arrive.expect_tx` and hardware `SWIZZLE_128B`.
  - **2 Consumer Warpgroups (`setmaxnreg.inc 232`):** Execute back-to-back `wgmma.mma_async.sync.aligned.m64n{64..256}k{16,32}` reading A/B directly from SMEM descriptors (no `ldmatrix` needed!), overlapping the next K-tile's TMA load with the current epilogue's TMA store (`cp.async.bulk.tensor.global.shared`).
- **Thread-Block Clusters & TMA Multicast:** Group 2×1, 2×2, or 4×1 CTAs into a cluster; issue one TMA multicast load to fill SMEM across all cluster CTAs simultaneously, cutting HBM3/L2 traffic on shared A or B tiles by 2–4×. Use DSMEM for fast cross-CTA Split-K reductions without HBM round-trips.
- **FP8 Accumulation Caution:** Hopper `wgmma` FP8 uses lower-precision internal accumulation (~14-bit mantissa) before adding into FP32 registers. For long K dimensions (`K ≥ 2048`), periodically promote intermediate accumulators into dedicated FP32 registers (every 4–8 K-tiles) to eliminate drift.
- **W4A16 / W4A8 on Hopper:** Feed unpacked register operand `A` (`rs`) directly into `wgmma` while streaming activations from SMEM (`ss`/`rs` mode), keeping weight dequantization completely overlapped with Tensor Core pipelines.
