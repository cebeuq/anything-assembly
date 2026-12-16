# B200 / Blackwell Datacenter SM100 (`sm_100a`) Microarchitecture Playbook

## Verified Hardware Limits (GB200 / B200 / SM 10.0)
- **SMs:** **148** active SMs on B200 SXM (dual-reticle NV-HBI die pair presented as one coherent GPU; up to 160 physical SMs on full GB100).
- **Warps / SM:** max **64** (2,048 threads/SM).
- **Registers / SM:** 65,536 32-bit registers (max 255/thread) + dynamic register reallocation (`setmaxnreg.inc` / `setmaxnreg.dec`).
- **Shared Memory / SM:** 256 KB unified L1/SMEM, max **227 KB opt-in per block** (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`).
- **NEW — Tensor Memory (TMEM):** **256 KB dedicated per-SM on-chip Tensor Memory** (`128 lanes × 512 columns × 32-bit`), allocated dynamically via `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32`! Holds MMA accumulators off the register file, eliminating register pressure and freeing registers for epilogues and software pipelining.
- **L2 Cache:** **126 MB** partitioned L2 — **MUST flush `≥384–512 MB`** between iterations for honest cold-HBM3e timing!
- **HBM3e Bandwidth:** **8.0 TB/s** peak (~6.8–7.4 TB/s sustained STREAM).
- **5th-Gen Tensor Cores (`tcgen05.mma`, requires CUDA 12.8+ & `.target sm_100a`):**
  - `f16` / `bf16` → `f32` accumulate: **2,250 TFLOPS** dense (4,500 sparse).
  - `fp8` (`e4m3` / `e5m2`): **4,500 TFLOPS** dense (9,000 sparse).
  - **Native `nvfp4` / `mxfp4` (`e2m1` block-scaled):** **9,000 TFLOPS** dense (18,000 sparse).
  - `f32` SIMT: **~80 TFLOPS**.

## Key PTX / SASS Idioms for SM100 (`sm_100a`)
- **Always target `sm_100a` with PTX 8.8+ (CUDA 12.8+):** Plain `sm_100` omits architecture-accelerated `tcgen05` and 2-CTA cooperative MMA (`cta_group::2`) instructions.
- **Single-Thread Asynchronous Tensor Core Issue (`tcgen05.mma`):** Unlike Hopper's warpgroup-wide `wgmma`, a **single warp / single elected thread** issues asynchronous `tcgen05.mma` ops reading A/B from SMEM (or TMEM) and accumulating directly into **TMEM**, tracked via `tcgen05.commit.cta_group::1.mbarrier::arrive::one`!
- **2-CTA Cooperative MMA (`cta_group::2`):** Two CTAs in a cluster cooperate on a single `256×N` Tensor Core instruction, cutting TMA B-matrix bandwidth in half via cluster multicast.
- **TMEM Load/Store Epilogues:** Drain finished accumulators from TMEM into registers with `tcgen05.ld.sync.aligned.32x32b.x{16,32,64,128}` only during the epilogue, then release TMEM with `tcgen05.dealloc`.
- **Scaling Persistent Megakernels to 148 SMs:** Avoid hardcoded 28-CTA / 32-CTA reduction grids! Partition `N=1024` Split-K across `Split-K=14` (`112 CTAs`) or `Split-K=16` (`128 CTAs`) with 1–2 groups per warp and `128-CTA` 1-block-per-SM DeltaNet so all 148 SMs pull HBM3e at multi-TB/s.
- **SASS Caution:** Do NOT apply Ampere/Ada 23-bit control-word bit patches directly to `sm_100a` cubins without verifying exact `nvdisasm -c -hex` control-word layout first (`aasm_sass_inspect` auto-detects ELF `e_flags` and guards against unsafe patching).
