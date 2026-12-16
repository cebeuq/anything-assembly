# anything-assembly (`aasm`): Architecture & Phased Plan

> **Tagline:** *Rewrite any neural network into raw GPU assembly at hardware speed-of-light.*  
> **Synthesized from:** 3-model architecture council — **Claude Opus 5.5 (XHigh)** (product UX, skill psychology, CLI/MCP), **GPT-6.3 Astra (XHigh)** (PTX/SASS compiler stack, hazard verification, multi-GPU providers, anti-cheat referee), and **Gemini 4 Neon (XHigh)** (whole-model megakernel pipeline, parallel 3× RTX 3060 runtime, phased benchmarks).

---

## 1. Core Thesis

AI models leave massive throughput on the table across **operator boundaries** (DRAM round-trips for intermediate tensors), **compiler boundaries** (`ptxas` spills, conservative stall counts, register bank conflicts), and **framework boundaries** (Python/PyTorch dispatch). Coding agents can afford to specialize per model, per GPU, and per shape—if they have REA-style deterministic tools, visible physical ceilings, and a ruthless referee.

**`anything-assembly`** (`aasm`) combines:
1. **An ambitious Agent Skill (`skills/anything-assembly/SKILL.md`) + situational `guidance` CLI** that frames every task against empirically measured speed-of-light (`% SOL`) and makes the timid choice carry the burden of proof.
2. **A thin, REA-style CLI (`anything-assembly` / `aasm`) + compact MCP server (`anything-assembly-mcp`)** with strict inward dependency flow (`Adapters → Workflows → Domain Contracts → Hardware Providers`).
3. **An isolated, read-only Trusted Referee** running inside GPU worker containers with CUDA IPC fixture custody, hidden adversarial inputs, NaN-poisoned outputs, `compute-sanitizer`, interleaved ABAB timing, and a physics lie detector (`> 1.05× SOL` auto-rejected).
4. **Two strict math lanes:** `same-math` (must match reference accumulation/precision) vs. `contract-fork` (explicitly opt-in precision/quantization/accumulation changes graded by both speed and end-to-end model quality).

---

## 2. Multi-Archetype Neural Network Test Zoo (3× RTX 3060, SM86)

Instead of testing only dense Transformer GEMMs, `anything-assembly` validates across six genuinely distinct GPU compute archetypes on RTX 3060 12 GiB hardware (SM 8.6, 28 SMs, ~360 GB/s GDDR6):

| # | Archetype | Concrete Modern Target (2025–2026) | Why It Matters for Raw Assembly |
|---|---|---|---|
| **1** | **Hybrid Modern Small LLM** (memory-bound + linear recurrence) | **`Qwen/Qwen3.5-0.8B`** (18× Gated DeltaNet + 6× Gated GQA + SwiGLU) & `Qwen/Qwen3-0.6B` / `1.7B` | 75% Gated DeltaNet recurrent state matrix + causal Conv1D + L2 norm: stock PyTorch launches dozens of tiny kernels; register-resident PTX/SASS state updates + persistent megakernel crush baselines. |
| **2** | **Vision Foundation Model (DINO)** (compute-bound ViT + 2D RoPE) | **`DINOv3`** (`vit_base_patch16_dinov3` via `timm`, 2D axial RoPE + registers + LayerScale) / `DINOv2` | Tests fused PatchEmbed, 2D axial RoPE attention (identity on CLS/register tokens), Stream-K GEMMs eliminating 28-SM tail waves, and SASS surgery on hot `HMMA` loops. |
| **3** | **Image Generation — DiT / MMDiT** (AdaLN-Zero + diffusion block) | **DiT / Sana / Flux-style single block & full denoising step** (`B=1..8`, FP16) | Tests fused AdaLN-Zero scale/shift/gate modulation directly inside QKV/MLP epilogues, eliminating activation traffic across modulation layers. |
| **4** | **Image Generation — Diffusion VAE Decoder** (spatial CNN + GroupNorm) | **AutoencoderKL VAE Decoder** (`Conv2d + GroupNorm + SiLU + Upsample`) | Completely non-Transformer workload: fused implicit-GEMM Conv2d + GroupNorm + SiLU keeps large spatial feature maps out of GDDR6. |
| **5** | **Modern CNN** (depthwise spatial conv) | **`ConvNeXt-Small`** (`7×7` depthwise Conv2d + LayerNorm + GELU inverted bottleneck) | Large-kernel 7×7 depthwise conv is heavily memory/register bound in stock PyTorch; custom SMEM-tiled PTX/SASS fuses Depthwise7x7 → LayerNorm → PW1 → GELU. |
| **6** | **Pure SSM / Audio** (selective scan & 1D conv) | **`Mamba-2`** selective scan & **`Whisper-small`** (Conv1D + cross-attention) | Exercises warp-shuffle parallel scans, register-resident recurrent state, and irregular cross-attention reductions. |

---

## 3. Resolved Council Decisions

1. **`CuAssembler` for SM86 + mandatory byte-identical qualification:** `CuAssembler` explicitly supports `sm_86`, while `nvidia-sass-document` focuses on SM70/80/90/100/103/120. We wrap `CuAssembler` (plus a surgical in-place `.text` ELF patcher preserving CUDA 12.6 metadata verbatim) and qualify every backend with a byte-identical round-trip gate. Every ISA fact carries an evidence grade (`Documented / Encoded / Measured / Inferred / Unknown`).
2. **Tier-0 counter-independent profiling by default:** Works under `RmProfilingAdminOnly: 1` via `cuEventElapsedTime`, CUDA Graphs, in-kernel `%clock64` phase probes, `ptxas -v`, `cuobjdump`, `nvdisasm` static control-code/liveness audits, and `nsys --trace=cuda,nvtx --sample=none`. Auto-enables `ncu` (Tier-1) whenever `aasm doctor` detects permission.
3. **Whole-workload plans with Strangler-Fig megakernels (`AASM_TAP`):** Plans map regions to reference, vendor libs, fused PTX/SASS kernels, or persistent megakernels. Both megakernels and CUDA-Graph multi-kernel plans compete honestly under the referee.
4. **LLM structure + mechanical parameter search:** The LLM chooses fusion boundaries, weight layouts, memory pipelines, and SASS rewrite templates; mechanical search (Optuna / beam search / successive halving) sweeps tile dimensions, unrolls, register caps, and dependency-preserving SASS schedules across K7's 3 GPUs.
5. **Parallel K7 topology:** GPU0 (Gen3 x1) and GPU1 (Gen3 x4) run parallel exploration/verification using **CUDA IPC fixture custody** (0 PCIe bytes reloaded on crash recovery); GPU2 (Gen3 x8, 2130 MHz) acts as the **Gold Judge** for interleaved ABAB promotion and whole-model benchmarks.

---

## 4. Phased Build & Validation Roadmap

- **Phase 0 (Current — Feasibility Spike & Trusted Referee):**
  - Slim `anything-assembly-worker-sm86` Docker image (CUDA 12.6.3 devel + `CuAssembler` + pure-C `aasm_run` Driver API runner).
  - Live `aasm doctor` and `aasm hw probe` empirically measuring SM86 SOL ceilings on RTX 3060.
  - Byte-identical SM86 SASS round-trip + live patched-SASS kernel execution (`aasm sass-qualify`).
  - CUDA IPC crash-recovery test on GPU0 (Gen3 x1): deliberate illegal-memory-access PTX kernel recovers in `<250 ms` with zero PCIe fixture reload.
  - Anti-cheat referee self-test (`aasm referee-selftest`): 100% rejection of deliberately broken/cheating kernels.
  - Parallel 3-GPU batch evaluation (`aasm eval-batch`) across GPU0/1/2 + Gold-GPU ABAB champion gate.
- **Phase 1 (MVP Toolkit, Model Ingestion & Multi-Archetype Kernels):**
  - `torch.export` / FX model ingestion, golden layer checkpoints, hardware gap decomposition, and hash-chained ledger.
  - Full 10-tool MCP server + situational `guidance` + Optuna mechanical sweep across K7's 3 GPUs.
  - First autonomous agent benchmarks on hot regions from **`Qwen3.5-0.8B`** (Gated DeltaNet step + W4A16 GEMV), **`DINOv3`** (2D-RoPE attention + GEMM), **VAE Decoder** (fused GroupNorm+SiLU+Conv), and **`ConvNeXt`** (7×7 depthwise fusion).
- **Phase 2 (Surgical SASS Scheduler, Whole-Model Megakernel & Export):**
  - Bounded `aasm patch` SASS surgery with three-valued static hazard checker (`PASS / FAIL / UNKNOWN`) and dataflow-canonicalized SASS diff.
  - Strangler-Fig persistent megakernel scaffolding (`AASM_TAP`) + offline weight repacking (`.aasmw`) + static VRAM arena.
  - Zero-dependency `libaasm_runtime.so` (`libcuda.so` only) + guarded `torch.library` / DLPack drop-in export.
  - Whole-model V3+V4 proofs on **`Qwen3.5-0.8B`**, **`DINOv3`**, **Diffusion DiT/VAE**, and **`ConvNeXt-Small`**.
- **Phase 3 (Multi-Vendor & Next-Gen Backends):**
  - **AMD AMDGCN** (`amdclang` / `llvm-mc` / `lld` / `rocprofv3` — open native ISA!).
  - **Hopper & Blackwell** (`sm_90a` / `sm_100a` / `sm_120a` via `nvidia-sass-document` + `F2Asm`).
  - **Apple Silicon** (`Metal` / `AIR` local) & **CPU** (`AVX-512` / `NEON` / `SME`).
