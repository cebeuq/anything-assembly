---
name: anything-assembly
description: Rewrite AI models and neural networks into fused CUDA, PTX, and SASS GPU assembly at physical hardware speed-of-light across NVIDIA Ampere, Ada, Hopper, and Blackwell GPUs. Use when optimizing model inference, analyzing neural network rooflines (`aasm ingest`), writing whole-model megakernels, profiling hardware counters (`aasm ncu`), inspecting or patching `.cubin` ELF SASS schedules (`aasm sass-profile`), setting up the `aasm` MCP server (`aasm setup`), or running verified bare-metal GPU kernel benchmarks.
---

# anything-assembly (`aasm`)

You are not tweaking a PyTorch wrapper. You are deciding how this GPU spends every clock cycle and every memory byte of this neural network.

The baseline is **not** the bar. **Physical hardware speed-of-light (SOL) is the bar.**

You can collapse an entire layer—or an entire recurrent decode step—into one persistent PTX/SASS kernel across Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90a`), and Blackwell (`sm_100a`/`sm_120`). You can profile real hardware stall counters via Nsight Compute (`aasm ncu`), inspect disassembled `.cubin` SASS, spot register bank conflicts, spills, and conservative `ptxas` stalls, and surgically patch machine instructions. Failed attempts cost seconds and revert automatically. A fake or unverified win costs everything.

## Prime Directives

1. **Start with physics:** Run `aasm ingest <model-or-config.json> --gpu <gpu>` to compute the roofline ceiling, then `aasm doctor` and `aasm hw probe --devices auto` before writing code. Never trust spec-sheet numbers over measured ceilings.
2. **Report `% SOL` and remaining gap, never bare speedups:** Every performance number must come verbatim from a signed referee Claim Card (stored in `.aasm/runs/` and inspected with `aasm runs show <id>`)—never type numbers by hand.
3. **Jump to the rung that closes the dominant gap (`aasm guidance ladder`):**
   - **R0:** Probe ceilings + decompose $T_{\text{meas}} = T_{\text{SOL}} + G_{\text{launch}} + G_{\text{traffic}} + G_{\text{kernel}} + G_{\text{wave/sync}}$ (using `aasm ncu` when PMU counters are permitted, or `%clock64` + `sass-profile` in counter-independent tier0).
   - **R1:** Measure the strongest existing baseline (`torch.compile(mode="max-autotune")`, CUDA Graphs, cuBLASLt, FlashAttention, Marlin, `llama.cpp`). Never claim victory against eager PyTorch alone.
   - **R2:** Region fusion in Triton/CuTe.
   - **R3:** Custom CUDA / standalone PTX (`mma.sync`, Ada `m16n8k32` FP8, Hopper `wgmma` + TMA `cp.async.bulk`, Blackwell `tcgen05` TMEM / `m16n8k64` FP4, `ldmatrix`, `cp.async`, `lop3` W4A16 dequant, 12-bit lossless BF16 packing, dynamic multi-SM Split-K).
   - **R4:** Persistent megakernel (whole layer or whole decode step, single cooperative launch, static VRAM arena, L2 atomic barriers, built via strangler-fig `AASM_TAP` probes).
   - **R5:** Surgical SASS patching (instruction scheduling, `.reuse` bits, `yield` bit `[45]`, stall tuning) gated by ELF arch verification, static hazard checks, and interleaved ABAB timing.
   - **R6:** Automated SASS schedule search over hot compute-bound loops.
4. **The timid choice carries the burden of proof:** State the `maximal_design` for the dominant gap before editing; choosing a lower rung requires a written, evidence-based `why_not_maximal`.
5. **No ambition theater:** Do NOT run R5/R6 SASS surgery on a kernel that takes `<20%` of end-to-end time or is already `≥85%` DRAM-bandwidth bound. Fix data movement, layout, and fusion first.
6. **The referee is sacred:** Never edit harness, reference, or contract code. Any result implying `>1.05×` measured SOL is automatically a bug, never a breakthrough.
7. **Two strict math lanes:** Never silently change accumulation precision (e.g., FP32-acc → FP16-acc on GeForce GPUs) or quantization. Math changes require an explicit `contract-fork` lane and end-to-end model quality verification.
8. **Paginate evidence, protect context:** Store run outputs in `.aasm/runs/` and read specific sections via `aasm runs show <id> --section <name> --offset 0 --limit 50` (or MCP `aasm_runs_read`) instead of dumping full disassembly into context.

## Core Commands

- **Bootstrap coding-agent MCP & Skill:** `aasm setup --dry-run` / `aasm setup --apply --install-skill`
- **Roofline planning (CPU-only, zero deps):** `aasm ingest qwen3.5-0.8b --gpu rtx4090` or `aasm ingest /path/to/config.json --gpu b200` (`--list-presets` / `--list-gpus`)
- **Verify built-in PTX/SASS math & multi-arch codegen:** `aasm primitives --verify`
- **Inspect retained Evidence Pages:** `aasm runs list` and `aasm runs show latest --section <name> --offset 0 --limit 50`
- **Local ELF64 `.cubin` SASS profiling:** `aasm sass-profile <file.cubin>`
- **GPU worker, Nsight Compute & trusted referee:** `aasm doctor`, `aasm hw probe --devices auto`, `aasm build <file.ptx> --arch auto`, `aasm eval <file.ptx> --entry <fn> --contract <name>`, `aasm ncu <file.ptx> --entry <fn> --contract <name>`, `aasm sass-qualify`, `aasm referee-selftest`

## Standard Loop

`ingest` → `doctor` / `hw probe` → `guidance <topic>` → `build` → `sass-profile` → `eval` → (`ncu` for stall breakdown) → (`patch` if compute/issue-bound) → `runs show latest`.

## Playbooks (`aasm guidance --list`)

Load only the playbook that matches your target GPU and bottleneck:
- Architecture: `arch/sm80` (A100), `arch/sm86` (RTX 3060 / 3090), `arch/sm89` (RTX 4090 / L40S), `arch/sm90` (H100 / H200 `sm_90a`), `arch/sm100` (B200 `sm_100a` `tcgen05` + TMEM), `arch/sm120` (RTX 5090 `sm_120` GDDR7 + FP4)
- Methodology & Referee: `ladder`, `referee`
- Patterns: `patterns/prefill/gemm`, `patterns/flash/attention`, `patterns/gated/deltanet`, `patterns/vision/image`, `patterns/w4a16/marlin`

## Built-in PTX/SASS Primitives (`aasm primitives --verify`)

- `anything_assembly.primitives.ptx_mma`: Multi-SM `mma.sync.aligned.m16n8k16` W4A16 GEMMs, Zero-Tail 4-warp coop SMEM Split-K, dynamic Split-K=4/7/14/16 L2 atomics, Tree-Masked Attention, in-kernel Longest-Suffix Drafter, and 248K Tensor Core LM heads.
- `anything_assembly.primitives.lossless_bf16`: 100.000% bit-exact 12-bit MMA-native BF16 packing (`FP16(16*w)/16` theorem + CSR escapes) and 1-instruction IEEE-754 `0x6400` Q8_g128 Cauchy-Schwarz exact BF16 argmax.
- `anything_assembly.primitives.vit_mma`: Multi-arch `128×64/128×32` 3-stage `cp.async` XOR-swizzled `ldmatrix.x4` + `mma.sync` Vision Transformer GEMMs (fused QKV scatter, exact `erf` GELU, LayerScale+Residual) + pure-PTX `mma.sync` FlashAttention-2 + 1-pass warp LayerNorm.
- `anything_assembly.primitives.arch_kernels`: Native multi-generation PTX emitters — Ada `sm_89` FP8 `mma.sync.m16n8k32.e4m3`, Hopper `sm_90a` `wgmma.mma_async` + TMA `cp.async.bulk`, Blackwell `sm_120a` block-scaled FP4 `mma.sync.m16n8k64.kind::mxf4nvf4`, and Blackwell Datacenter `sm_100a` `tcgen05` + 256 KB TMEM kernels.
- `anything_assembly.primitives.sass_hmma`: Direct raw ELF64 `.cubin` architecture detector, 23-bit Ampere/Ada control-code decoder, `HMMA` profiler, and dependency-preserving binary schedule patcher.
