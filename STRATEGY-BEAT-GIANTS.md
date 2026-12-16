# Where `anything-assembly` Can Actually Beat Giant Companies

> **Synthesized from a 3-model adversarial council:**  
> - **Claude Opus 5.5 (XHigh)** — Brutal Red-Team Skeptic & Moat Analyst  
> - **GPT-6.3 Astra (XHigh)** — Megakernel, Raw SASS & Bespoke Quantization Physicist  
> - **Gemini 4 Neon (XHigh)** — Frontier Architecture Gaps, Neglected Hardware Arbitrage & Killer Demo Architect  
> Grounded in our own measured logs ([RESULTS.md](RESULTS.md), [cmp170hx-k2-optimize/notes/llm-results.md](../cmp170hx-k2-optimize/notes/llm-results.md), [llm-round2.md](../cmp170hx-k2-optimize/notes/llm-round2.md)) and 2025–2026 external baselines (`vLLM`, `SGLang`, `llama.cpp`, `TensorRT 10`, `FLA`, `Marlin`, `Lucebox`, `Mirage MPK`, `AsmEvo`, `SASS control-code opt`).

---

## 1. The Brutal Headline Verdict

**Phase 1 did NOT beat giant companies yet.** Every Phase 1 speedup (`2.2×–10.8×`) was measured in FP32 against PyTorch eager / `torch.compile` (which was slower than eager on 3 rows!), not against `vLLM`, `llama.cpp`, `FLA`, `Marlin`, or `TensorRT FP16`. Also, our `Qwen3.5-0.8B` 18-layer GDN kernel only covers ~2.5% of BF16 (or ~8% of all-W4) full-token traffic, and our R5 SASS stall-count control measured `1.0000×`. *(Audit fix noted: in `RESULTS.md`, the `B=4` standalone ratio `1.943/0.502 = 3.87×` differed from the paired ABAB `5.59×` because standalone and paired timings ran separately; future reports must print matched paired medians only.)*

**Does a real, defensible wedge against giant companies still exist? YES — a huge one.**
Your own `cmp170hx-k2-optimize` cluster logs prove giant production engines are currently leaving **33%–88% of physical memory bandwidth unused**:
- `llama.cpp` (`b12282`, CUDA Graphs + FA + GPU sampling): `Qwen3-0.6B Q4_0` hits **12% SOL** (`485 tok/s`); `Llama-3.1-8B Q4_K_M` hits **39% SOL**; `Qwen3.8-27B Q4_K_M` hits **46% SOL** (power-throttled by scalar dequant).
- `vLLM` (`0.32.0`, Marlin + FLA + CUDA Graphs): `Qwen3.5-4B AWQ` hits **~48–53% SOL** (`240.8 tok/s`); `Qwen3.8-27B` `B=128` hits **40% compute SOL** (`70 / 176 TFLOPS`); turning on `MTP k=3` spikes step latency **+51%** (`15.4 → 23.2 ms`) for `M=4`.
- On **fine-grained 256-expert MoE** (`Qwen3.5-35B-A3B`, `moe_intermediate_size=512`), `vLLM`/`SGLang` pad `B=1` active experts to `M=16` (**93.75% wasted MMA lanes**) and bounce **1 KB intermediates** to DRAM across 5–7 launches/layer.

**The true agent moat is NOT "assembly beats cuBLAS on dense H100 GEMMs."** It is **the automated bespoke-specialization factory**: combining model-specific weight layouts, cross-op/whole-model fusion, exact-SM-count scheduling, and selective binary/SASS optimization for every `(new architecture × non-flagship GPU × quant format × batch)` cell that human teams at NVIDIA/Meta/vLLM will never dedicate 6 engineer-months to—backed by a **7-day factory test** on newly released models.

---

## 2. Ranked Surviving Wedges (Filtered Through the Red Team)

*All speedups below are realistic projections vs. the **strongest compatible Goliath production engine** (never PyTorch eager).*

| Rank | Surviving Wedge | Goliath Beaten | Realistic Win vs. Goliath | Speedup | Feasibility | Durability | Provability (K7/K10) | **Total (/40)** | Why It Survives the Red Team |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| **1** | **Whole-Model Persistent Decode Megakernels for Hybrid MoE + GDN/SSM Models (`B=1..8`)** | `vLLM` (Marlin+FLA), `SGLang`, `llama.cpp`, `Lucebox`, `Mirage MPK` | **1.6×–3.1×** vs `vLLM`/`SGLang` · **2.0×–4.5×** vs `llama.cpp` | 9 | 8 | 8 | 10 | **35** | Giant stacks waste 50–88% of bandwidth on small/MoE hybrids (93.75% `M=16` padding on `Qwen3.5-35B-A3B`, 1 KB expert intermediates written to DRAM, 8–12 GDN launches/layer, +51% MTP overhead). `Mirage MPK` lacks GDN/MoE/SM80-86; `Lucebox` leaves 12–20 of 28 SMs idle on RTX 3060. |
| **2** | **Weird / Power-Capped / No-P2P Hardware Arbitrage (CMP 170HX 70-SM 200W, RTX 3060 28-SM, RTX 5090 `sm_120`, RDNA3/4)** | `vLLM`, `llama.cpp`, `NCCL`, `TensorRT`, `ROCm` | **1.25×–3.5×** *(highest on CMP 170HX multi-GPU & RDNA3/4)* | 9 | 8 | 10 | 9 | **36** | NVIDIA has **negative incentive** to optimize CMP 170HX (200W power cap makes fewer SASS dequant ops → higher clocks!) or unlock GeForce's 2× FP16-acc rate (`contract-fork`). Zero-NCCL wire-quantized pinned-host AllReduce crushes PCIe Gen2 x4 `TP=4` (`1.69 GB/s`). |
| **3** | **Bespoke Low-Bit, Asymmetric, Vector Quant & Fused Multi-LoRA Assembly** (`W2`/`W3`/`1.58b BitNet`/FP4-on-Ampere/`QuIP#`/fused LoRA) | `Marlin`, `llama.cpp` k-quants, `Microsoft BitNet`, `vLLM LoRA` | **1.25×–2.5×** *(on matched formats / heterogeneous ranks)* | 7 | 8 | 9 | 9 | **33** | Combinatorial explosion (`quant × layout × head × LoRA rank × SM count`) makes general libraries impossible. Baking exact dims, bit-planes, zero-point sums, and adapter epilogues into assembly stays permanently out of reach for hand-maintained libraries. |
| **4** | **Single-Kernel Chunked Linear-Recurrence Prefill on SM80/SM86** (`GDN`, `Mamba-2`, `KDA`, `DSA` sparse attention) | `FLA` Triton kernels (used by `vLLM`/`SGLang`) | **1.3×–2.5×** per op · **1.15×–1.4×** TTFT | 7 | 7 | 7 | 9 | **30** | `FLA` targets H100 and splits chunked prefill into 6–8 Triton kernels writing intermediates to DRAM; `FlashMLA`/`DeepGEMM` are `sm_90a/100a`-only. Every new recurrence gate breaks hand-written kernels; agents regenerate in hours. |
| **5** | **Vertical Cross-Conv Fusion on Diffusion 2D/3D VAEs** (`FLUX.1` 2D VAE, `Wan2.1` Causal 3D VAE) | **NVIDIA `TensorRT 10` FP16**, `cuDNN`, `ComfyUI` | **1.2–1.4×** (`same-math`) · **2.1–2.6×** (`contract-fork` FP16-acc) on FLUX; **1.7–2.3×** (`same-math`) on Wan2.1 3D | 7 | 7 | 8 | 9 | **31** | `TensorRT` cannot fuse 2-pass `GroupNorm+SiLU` across `Conv2d`/`Conv3d` boundaries (moving ~38 GB on 1024² maps 100× larger than RTX 3060 L2). Online-Welford epilogue + prologue-fused Conv cuts DRAM traffic ~3.5× and fits untiled in <2.5 GB VRAM. |
| **6** | **Selective Binary/SASS Control-Code & AMD AMDGCN Optimization** (as an optimization pass, *never* standalone) | `ptxas -O3`, `Triton`, `AMD AITER` | **+2–8%** on barrier-heavy NVIDIA tiles · **+15–31%** on AMD `AMDGCN` MoE (`AsmEvo`) | 5 | 6 | 7 | 7 | **25** | Published 2026 evidence (`SASS control-code opt`: +5.4% Marlin MoE, +4.7% `llama.cpp` Q4_K; `AsmEvo`: +31% MI300X MoE) proves SASS/AMDGCN is a real final-mile multiplier on **compute/barrier/dequant-bound loops**, NOT on streaming kernels (0–2%). |

---

## 3. Hard Kill List (Do NOT Waste Time Here)

1. **Beating `cuBLASLt`/`CUTLASS` on standalone dense GEMMs** (already 85–95% SOL; `157/178 TFLOPS` measured on CMP 170HX). Use custom GEMMs *only* when fusing prologues/epilogues/dequant/Stream-K across boundaries.
2. **Standalone SASS stall-count surgery as a headline pitch.** Our own control proved `1.0000×`; even on production kernels it's a 1–5% cherry on top, and `nvcc` eventually absorbs generic patterns (as happened to `DeepGEMM` in CUDA 12.9).
3. **Standalone FlashAttention or standalone W4A16 GEMM.** `FlashAttention-2`, `FlashInfer`, `SageAttention` (already using GeForce 2× FP16-acc!), and `Marlin` (literally tuned on SM86 A10!) leave minimal standalone room.
4. **Standalone norms, RoPE, AdaLN, or elementwise kernels as deliverables.** They are `<5%` of whole-model time; build them *only* as fused prologues/epilogues inside larger blocks or megakernels.
5. **FP32 vision/diffusion benchmarks vs. `torch.compile` (`DINOv3`, `ConvNeXt`).** Nobody serves FP32; any vision/diffusion claim must beat **TensorRT 10 FP16** end-to-end or be dropped.
6. **Hopper/Blackwell/AMD claims without hardware in hand.** Never advertise beating `DeepGEMM`, `FlashAttention-4`, or `AMD AITER` without physical H100/B200/MI300 validation.
7. **Standard `TP` AllReduce across PCIe Gen2 x4 / Gen3 x1** without wire compression & overlap.

---

## 4. Exact Top 3 Unfakeable "David vs. Goliath" Killer Proofs

All three compete against **the strongest production engines on identical real weights, with matched precision/MTP flags, full end-to-end throughput, interleaved A/B 95% CIs, and explicit kill criteria**.

### Proof #1 (FASTEST VALIDATION — 3–5 Days on RTX 3060): `Qwen/Qwen3.5-0.8B` Full-Model Decode vs. `llama.cpp`, `vLLM`, and `Lucebox`
- **Target:** Full 24-layer real `Qwen/Qwen3.5-0.8B` (18 GDN + 6 GQA + SwiGLU + 248k `lm_head` + GPU argmax), tested in **BF16** (`1.55 GB/tok`, STREAM floor `4.71 ms` = `212.5 tok/s`) AND **W4A16** (`433.6 MB/tok`, floor `1.32 ms` = `760 tok/s`) at `B=1, C=512 / 4096` and `B=4`.
- **Goliath Baselines (exact same RTX 3060, exact same weights):**
  1. `llama.cpp` CUDA (CUDA Graphs + FA + `gated_delta_net.cu` + `-bs` GPU sampling)
  2. `vLLM` (CUDA Graphs + FLA packed recurrent GDN)
  3. **`Lucebox` (`Luce-Org/lucebox`)** — an existing bespoke SM86 megakernel for this exact model! *(Fix its off-by-one prefill token counting bug and exploit its exact vulnerability: it runs GDN on 16 blocks and GQA on 8 blocks, leaving 12 and 20 of RTX 3060's 28 SMs idle!)*
- **Assembly Plan:** Compete 3 execution plans honestly under our referee—(a) custom CUDA Graph, (b) persistent 28-SM body + dedicated 248k `lm_head` kernel, (c) single-launch full persistent megakernel with 4-way V-split GDN (saturating all 28 SMs) + cross-op weight prefetch + offline-packed QKVZβα weights + selective SASS scheduling on hot loops.
- **Pass / Kill Criterion:**
  - **Pass:** Lower 95% CI **≥1.15×** over the fastest of (`llama.cpp`, `vLLM`, `Lucebox`) on BF16 (**≥182 tok/s**, ≤5.50 ms) and **≥1.5×** on W4A16; ≥99.5% greedy token match over 256+ tokens.
  - **Kill:** If the fastest competitor already runs `<5.18 ms` in BF16 (near STREAM floor), stop chasing same-byte BF16 and move immediately to W4A16 / Proof #2.

### Proof #2 (THE UNKILLABLE FRONTIER SHOWCASE — 7–10 Days on 1× CMP 170HX, replicated on RTX 3090): `Qwen/Qwen3.5-35B-A3B` Persistent 70-SM W4A16 MoE + GDN Megakernel
- **Target:** Real 35B frontier reasoning model (**256 routed experts top-8 + 1 shared expert**, `moe_intermediate_size=512`, 30× GDN + 10× GQA, 2.95B active, ~21 GB W4A16 — fits on **1× 64 GB CMP 170HX** or **1× 24 GB RTX 3090**!).
- **Why Skeptics Can't Dismiss It:** Not a toy 0.8B model; CMP 170HX is `sm_80` (A100 die—home turf for `vLLM`, `Marlin`, `FLA`, `FA2`) and RTX 3090 is home turf for `llama.cpp` / `ExLlamaV3`.
- **Goliath Baselines:** `vLLM` (AWQ Marlin + FLA + CUDA Graphs), `SGLang`, `llama.cpp` (`Q4_K_M` + CUDA Graphs + `-bs`), `Mirage MPK` (unsupported).
- **Assembly Plan:**
  - Hold every active expert's **1 KB** `gate_up` intermediate **100% in SMEM/registers**—eliminating `M=16` padding (93.75% waste), `moe_align_block_size`, `silu_mul` DRAM round-trips, and separate shared-expert launches.
  - Power-minimal `lop3.b32` + `fma.rn.f16x2` + `cp.async.cg` W4A16 dequant (keeping the 200W CMP card unthrottled) partitioned cleanly across **all 70 SMs** (or 82 SMs on RTX 3090).
  - Fused 8-op GDN recurrence + single-launch persistent grid + in-kernel GPU sampling (4 bytes over PCIe).
- **Pass / Kill Criterion:**
  - **Pass:** **≥1.60×** over the fastest of (`vLLM`, `SGLang`, `llama.cpp`) on identical W4A16 weights at `B=1` (**470–510 tok/s** target vs ~150–275 tok/s Goliath) AND **≥1.25×** at `B=8`, at ≥99.5% greedy agreement / matched KL.
  - **Day-1 Falsification Gate:** Benchmark `vLLM`, `SGLang`, and `llama.cpp` on Day 1 first—if Goliath unexpectedly exceeds 65% HBM SOL, pivot immediately to Proof #3.

### Proof #3 (NON-LLM NVIDIA-VS-NVIDIA SHOWCASE — 6–8 Days on RTX 3060): `FLUX.1-dev` `1024×1024` VAE Decoder (or `Wan2.1` 3D Causal VAE) vs. **NVIDIA TensorRT 10 FP16**
- **Target:** Real `black-forest-labs/FLUX.1-dev` `AutoencoderKL` decoder (`1×16×128×128 → 1×3×1024×1024`).
- **Goliath Baselines:** **NVIDIA `TensorRT 10` FP16 (`trtexec` / `cuDNN` + `Myelin`)**, `torch.compile(max-autotune)`, `diffusers`/ComfyUI FP16.
- **Assembly Plan:** Online-Welford GroupNorm statistics fused into `Conv3×3` epilogue + `GroupNorm_Apply + SiLU` fused into the next `Conv3×3`'s SMEM halo prologue (**cuts GDDR6 traffic 3.5×: ~38 GB → ~11 GB**, fits untiled in `<2.5 GB` VRAM!) + 28-SM Stream-K `mma.m16n8k16` + R5 SASS scheduling on the compute-bound `HMMA` inner loop. Report both lanes explicitly:
  - `same-math` (FP32-acc): target **1.20×–1.40×** vs TensorRT 10 (`1.7×–2.3×` on `Wan2.1` 3D Causal VAE).
  - `contract-fork` (K-chunked FP16-acc with outer FP32 promotion, verified **PSNR > 50 dB / SSIM > 0.9995**): target **2.1×–2.6×** vs TensorRT 10 FP16.
- **Pass / Kill Criterion:** Kill if `same-math < 1.15×` vs TensorRT 10 OR `contract-fork < 1.85×` / `<45 dB PSNR` across 20 real FLUX latents.

*(Plus the ultimate credibility seal — **The 7-Day Factory Test**: once `aasm` clears Proofs #1–#3, take a brand-new model released afterward and clear the same Goliath bar within 7 days of autonomous agent time.)*

---

## 5. Recommended Execution Sequence Starting Tomorrow
1. **Day 1 (Truth-Setting Baseline Sweep on RTX 3060):** Run `llama.cpp`, `vLLM` (with FLA), and `Lucebox` on real **`Qwen/Qwen3.5-0.8B`** (BF16 + W4) on RTX 3060 — AND run `TensorRT 10 FP16` on **`FLUX.1` VAE** — so we see the EXACT Goliath `tok/s` and `ms` numbers before writing a single line of new PTX.
2. **Days 2–5 (Proof #1 on RTX 3060):** Build and race the 3 `aasm` execution plans (CUDA Graph vs persistent body + head vs full persistent) for `Qwen/Qwen3.5-0.8B` directly against `llama.cpp`, `vLLM`, and `Lucebox`.
3. **Days 6–14 (Proof #2 on CMP 170HX & RTX 3090):** Scale the exact proven SM80/SM86 persistent GDN + `lop3` W4A16 engine to **`Qwen/Qwen3.5-35B-A3B`** (256-expert MoE, 1 KB SMEM intermediates) to beat `vLLM`, `SGLang`, and `llama.cpp` by **2×–3×** on a real 35B model.
