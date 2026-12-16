# A100 / Ampere SM80 Microarchitecture Playbook

## Verified Hardware Limits (GA100 / SM 8.0)
- **SMs:** 108 (A100 80GB SXM4/PCIe; non-power-of-2 = `4 × 27` — use **Stream-K** or 108-multiple persistent CTAs to eliminate tail waves).
- **Warps / SM:** max **64** (higher latency-hiding headroom than SM86's 48).
- **Registers / SM:** 65,536 32-bit registers (max 255/thread).
  - For 256-thread blocks (8 warps): `≤64 regs → 4 blocks (32 warps, 50%)`, `≤96 regs → 2 blocks (16 warps, 25%)`, `≤128 regs → 2 blocks (16 warps, 25%)`, `129 regs → 1 block (8 warps, 12.5% cliff)`.
- **Shared Memory / SM:** **192 KB** unified L1/SMEM, max **164 KB (163 KB opt-in) per block** (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) — enables deep 3–5 stage `cp.async` pipelines (`128×128×64` or `128×256×32`).
- **L2 Cache:** **40 MB** partitioned L2 — flush `≥128–160 MB` between iterations for honest cold-HBM timing.
- **HBM2e Bandwidth:** 1,555 GB/s (40GB PCIe), 1,935 GB/s (80GB PCIe), 2,039 GB/s (80GB SXM4; ~1.60–1.75 TB/s sustained STREAM).
- **Tensor Cores (`mma.sync.m16n8k16`):**
  - `bf16 × bf16 → f32` and `f16 × f16 → f32`: **312 TFLOPS** full-rate (no GeForce 2:1 FP32-acc throttle!).
  - `tf32 × tf32 → f32`: **156 TFLOPS**; `f32` SIMT: **19.5 TFLOPS**; `int8 → int32`: **624 TOPS**; `fp64` Tensor Core (`dmma`): **19.5 TFLOPS**.
- **Not present on SM80:** No TMA, no `wgmma`, no thread-block clusters, no native FP8 Tensor Cores.

## Key PTX / SASS Idioms for SM80
- **Native BF16 MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`):** Use directly for compute-bound BF16 GEMMs and FlashAttention-2 with zero FP32-acc penalty.
- **Memory-bound LLM decode:** Even at 2.0 TB/s HBM2e, `B=1..8` decode sits far below the ~156–195 FLOPs/byte ridge point — apply **12-bit lossless BF16** (25% HBM cut, exact `same-math`) or **W4A16 `lop3` + `0x6400`** (`contract-fork`) plus speculative tree batching.
- **Deep `cp.async` pipelining:** With 163 KB SMEM/block, run 4–5 stages of `cp.async.cg.shared.global` (16B L1-bypass) + `ldmatrix.x4` + XOR-swizzle to absorb HBM2e latency (~400+ cycles).
- **L2 Residency Controls:** Pin small hot weights or KV descriptors in the 40 MB L2 via `cp.async` / `ld.global.L2::256B` prefetch hints and rasterize CTA grids in L2-friendly swizzled tiles.
- **SASS Control Word:** Identical 23-bit Ampere encoding to SM86 (`stall [41:44]`, `yield [45]`, `wr_bar [46:48]`, `rd_bar [49:51]`, `wait [52:57]`, `reuse [58:61]`) — `anything_assembly.primitives.sass_hmma` applies directly.
