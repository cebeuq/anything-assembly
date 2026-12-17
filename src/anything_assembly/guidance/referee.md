# Trusted Referee & Anti-Reward-Hacking Contract

1. **Isolation:** The harness, reference oracle, tolerance contract, and timing loop live inside the worker container—never editable by the optimizing agent.
2. **Physics Lie Detector:** Any benchmark implying DRAM bandwidth or TFLOPS `> 1.05×` empirically probed GPU ceilings is **auto-rejected** (`physics_ok: false`).
3. **Output & Input Integrity:**
   - Output buffers are prefilled with NaN sentinels (`0x7FC00000` / `0x7E00`) before launch.
   - Randomized 4 KiB canary guard zones bracket every output buffer; any OOB write fails immediately.
   - Input buffers are hashed before and after execution; any unexpected input mutation fails immediately.
4. **Two-Run Determinism & Adversarial Shapes:**
   - Every candidate must match bit-for-bit across 8 runs and two processes. There is no allowance for atomics: one bit of drift fails. `--check-determinism N` raises the count and reports the drift in ULPs.
   - Sweep includes non-powers-of-2 (`1, 7, 15, 17, 31, 33, 127, 129, 1025`), zeros, negative values, outliers, and subnormals.
5. **Timing Integrity:**
   - Pure-C CUDA Driver API timing (`cuEventElapsedTime` + optional CUDA Graph replay), zero Python in the timed loop.
   - Explicit `cold_l2` mode flushes a buffer `>8×` the GPU's L2 cache (e.g., 24 MB on RTX 3060's 2.25 MB L2, 160 MB on A100/H100) before each timed iteration.
   - Final promotion runs interleaved `A/B/A/B` pairs on the same Gold Judge GPU with bootstrap 95% confidence intervals.
6. **Power and heat:**
   - `--require-power-limit W` fails the claim unless the driver reports an enforced limit of at most `W + 0.5` before, during and after the run. An unreadable limit also fails.
   - `--power-limit W` tries `nvidia-smi -pl W`, reads the limit back and restores the old one afterwards. Without permission the run stops; it never continues uncapped.
   - `--hot` replays the kernel back to back (350 ms soak, then a 500 ms timed window; 1500 ms if the driver only reports averaged power) and signs time, watts, joules per call, SM clock and the share of samples at the power cap. Cold trials still decide correctness.
   - Outputs and scratch are overwritten and state is restored on the GPU between hot calls, so no call can reuse the last one's result.
   - Energy figures are diagnostics and never pass or fail a candidate. Use them only when `hot.power.status` is `ok` and `hot.steady` is true.
