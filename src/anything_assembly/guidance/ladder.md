# The R0–R6 Speed-of-Light Optimization Ladder

Never guess an optimization tier. Measure physical hardware limits first, decompose where time actually goes, and **jump directly to the rung that closes the dominant gap**.

$$T_{\text{meas}} = T_{\text{SOL}} + G_{\text{launch}} + G_{\text{traffic}} + G_{\text{kernel}} + G_{\text{wave/sync}}$$

## Rungs

| Rung | Name | Closes Gap | Concrete Techniques |
|---|---|---|---|
| **R0** | **Physics & Roofline Decomposition** | Unknown ceiling | `aasm doctor`, `aasm hw probe`, `aasm ingest <model> --gpu <gpu>`. Measure real DRAM STREAM BW, FP32-acc / FP16-acc Tensor Core TFLOPS, L2 size, and launch latency. |
| **R0p** | **Prefill and power check** | Wrong regime | `aasm ingest <model> --mode prefill --seq-len N --chunk M --power-limit W`. Says whether each layer is bandwidth-, compute- or power-bound. Fix chunk size before touching a kernel. |
| **R1** | **Strongest Existing Baseline** | Weak strawman | Benchmark `torch.compile(mode="max-autotune")`, CUDA Graphs, cuBLASLt, FlashAttention, Marlin, or `llama.cpp` on the exact same GPU and dtype. Never claim victory over eager PyTorch alone. |
| **R2** | **Region Fusion (Triton / CuTe)** | `G_traffic`, `G_launch` | Fuse adjacent memory-bound ops (RMSNorm, RoPE, AdaLN-Zero, GroupNorm+SiLU, LayerScale+Residual) to eliminate intermediate DRAM round-trips. |
| **R3** | **Custom CUDA / Standalone PTX** | `G_kernel`, `G_traffic`, `G_wave` | Direct SM80/86/89/90 PTX: `mma.sync` / `wgmma`, `ldmatrix.x4`, XOR-swizzled `cp.async` / TMA, register-only `lop3` W4A16 dequant, 12-bit lossless BF16 packing, Stream-K / SM-matched persistent waves, `0` register spills. |
| **R4** | **Persistent Megakernel** | `G_launch`, `G_traffic`, `G_sync` | Collapse an entire layer or whole decode step into **one cooperative GPU launch** (`libcuda.so` only, static VRAM arena, L2 atomic grid barriers, zero CPU round-trips). Build incrementally using Strangler-Fig `AASM_TAP` equivalence checkpoints. |
| **R5** | **Surgical SASS Binary Patching** | `G_kernel` (issue/stall) | Disassemble hot `.cubin` (`aasm sass-profile` / `nvdisasm -c -hex`), patch 23-bit scheduling control words in-place (`yield`, `stall`, `.reuse`, bank conflicts) via `primitives.sass_hmma`, gated by numerical check + interleaved ABAB timing. |
| **R6** | **Automated SASS Schedule Search** | `G_kernel` (micro-arch tail) | Bounded dependency-preserving search over hot-loop SASS scheduling policies and instruction orderings on compute-bound `HMMA`/`FFMA` inner loops, validated end-to-end by the trusted referee. |

## Discipline Rules

1. **Burden of proof on the timid choice:** State the `maximal_design` for the dominant gap before coding. Choosing a lower rung requires a written, evidence-based `why_not_maximal`.
2. **No ambition theater:** Do **not** run R5/R6 SASS surgery on a kernel that takes `<20%` of end-to-end time or is already `≥85%` DRAM-bandwidth bound. Fix fusion, layout, and compression first.
3. **Two strict math lanes:**
   - `same-math`: Bit-exact or strict FP32-acc equivalence (`cos_sim ≥ 0.99999`, `ΔPPL ≈ 0`). Example: 12-bit lossless BF16 (`0` bit diffs).
   - `contract-fork`: Explicit opt-in precision/quantization/accumulation changes (`W4A16`, `FP8`, `HMMA.F16`). Must pass an end-to-end quality gate (PPL, cosine similarity, or exact task metrics) — reject degraded checkpoints instead of shipping fake speedups.
4. **State the power limit:** Every number names the enforced limit and whether it was cold or hot. Compare two kernels hot at the same enforced limit; a cold win is not evidence of a win in serving.
5. **Honest measurement:** Always flush `>8× L2` for cold-DRAM microbenchmarks, check `compute-sanitizer` (`memcheck` + `racecheck`), and promote champions only via interleaved `A/B/A/B` trials on the same GPU. Any result implying `>1.05×` measured SOL is automatically a bug.
