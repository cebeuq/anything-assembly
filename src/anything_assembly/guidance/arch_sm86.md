# RTX 3060 / Ampere SM86 Microarchitecture Playbook

## Verified Hardware Limits (RTX 3060 — GA106, SM 8.6)
- **SMs:** 28 (non-power-of-2 — naive 32/64-tile grids suffer 14–28% tail-wave waste; use **Stream-K** or 28-multiple persistent CTAs).
- **Warps / SM:** max **48** (not 64 like A100 SM80).
- **Registers / SM:** 65,536 32-bit registers (max 255/thread).
  - For 256-thread blocks (8 warps): `≤64 regs → 4 blocks (32 warps, 66.7%)`, `≤80 regs → 3 blocks (24 warps, 50%)`, `≤128 regs → 2 blocks (16 warps, 33.3%)`, `129 regs → 1 block (8 warps, 16.7% cliff)`.
- **Shared Memory / SM:** 100 KB total, max **99 KB opt-in per block** (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) — not 164 KB like A100.
- **L2 Cache:** **2.25 MB (`2,359,296` bytes)** measured on RTX 3060 (GA106, SM 8.6) — flush `≥16–24 MB` between timed iterations for honest cold-DRAM timing.
- **Memory Bandwidth:** 192-bit GDDR6 @ 15 Gbps = 360 GB/s spec (**329.1–329.8 GB/s** measured sustained STREAM on RTX 3060).
- **Tensor Cores (`mma.sync.m16n8k16`):**
  - `f16 × f16 → f32` accumulate: **25.46–26.09 TFLOPS** measured (GeForce consumer 2:1 half-rate FP32 accumulate; strict `same-math` ceiling).
  - `f16 × f16 → f16` accumulate: **50.60–56.28 TFLOPS** measured (2× rate — strictly `contract-fork` lane!).
  - `f32` SIMT FMA: **12.05–12.25 TFLOPS** measured.
  - Launch overhead: **1.77 µs** direct vs. **0.50 µs** CUDA Graph replay.
- **Power cap:** MMA-heavy kernels reach the board limit and the SM clock drops until they fit. `aasm hw probe` is short and runs cold, so its FLOP ceilings overstate what you can sustain. Time kernels at your cap: `aasm eval ... --hot --require-power-limit 270`.
  - At the cap, speed follows energy per call: fewer DRAM bytes and fewer FLOPs pay; a new tile shape that does the same work mostly does not.
  - Re-sweep wide int8 GEMMs hot. On a capped RTX 3090, 2 pipeline stages and 128-wide tiles won; the cold pick (3 stages) was 14–20% slower at 96 rows (HyperQwen).
- **Not present on SM86:** No TMA, no `wgmma`, no thread-block clusters, no native FP8 MMA.

## Key PTX / SASS Idioms for SM86
- Use `cp.async.cg.shared.global` (16-byte L1-bypass) for 2–3 stage pipelining sized to fit `≤99 KB` SMEM.
- Use `ldmatrix.sync.aligned.m8n8.x4` + XOR-swizzled SMEM layouts to eliminate 32-bank SMEM conflicts.
- Use `lop3.b32` + `sub.f16x2` (`0x6400` trick) for register-only W4A16 dequantization (never spill unpacked weights to SMEM).
- **SASS Control Word (`hi64` bits `[41:61]`):** `stall [41:44]`, `yield [45]`, `wr_bar [46:48]`, `rd_bar [49:51]`, `wait [52:57]`, `reuse [58:61]`.
  - With **2 CTAs/SM** (e.g., `128×64` tile, 2 warps per SM sub-partition), `ptxas -O3` often leaves `yield=1` on `HMMA` instructions; clearing bit `[45]` (`hmma_yield`) lets the peer warp hide 16-cycle `HMMA` latency (`+4.02%` verified on `DINOv2-ViT-B/14`).
  - With **1 CTA/SM** (e.g., `128×128` tile, 1 warp per sub-partition), there is no peer warp to swap to — keep `yield=1` and maximize tile reuse instead.
- Watch `nvdisasm` hot loops for: `lmem > 0` (local spills), missing `.reuse` flags on broadcast operands, and register bank conflicts (`Ra % 4 == Rb % 4`) on `HMMA`/`FFMA` operands.
- **Layout & coalescing beat everything:** Keep spatial convs NHWC end-to-end with warp lanes mapped across contiguous channels (`c..c+31`) and offline-repacked weights for 100% coalesced 128-byte transactions.
