# Phase 1 Verified Benchmark Results (3× RTX 3060 SM 8.6)

All measurements collected on NVIDIA GeForce RTX 3060 12 GiB (SM 8.6, 28 SMs, driver `595.99.02`, CUDA `12.6.3`, PyTorch cu126).
Empirical hardware ceiling measured live via `aasm_run probe`: **329.1–329.8 GB/s** sustained GDDR6, **25.5–26.1 TFLOPS** FP16→FP32-acc, **50.6–56.3 TFLOPS** FP16→FP16-acc, **2.25 MB L2**.
All 6 production raw SM86 PTX kernels passed **V1** numerical equivalence (`same-math`, `cos_sim = 1.0`, `max_abs ≤ 1.7e-6`), **V2** `compute-sanitizer --tool memcheck` (**0 errors**), **0 register spills**, and **interleaved ABAB** timing with 24 MB cold-L2 flushes and bootstrap 95% CIs.

## 1. Kernel & Layer Benchmarks (Raw SM86 PTX vs. Strongest Baselines)

| Neural Net Archetype | Real Workload | PyTorch Eager | `torch.compile` *(max-autotune)* | Raw SM86 PTX (`aasm`) | vs. Eager | vs. `torch.compile` *(95% CI)* | % GDDR6 SOL | Accuracy (`max_abs` / SNR) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Hybrid Small LLM** | `Qwen3.5-0.8B` **All 18 GDN Layers** Decode (`B=1`, +CUDA Graph) | 3.624 ms | 1.521 ms | **0.142 ms** | **25.48×** | **10.83×** `[10.56, 11.07]` | **81.8%** | `0.0` / 135.6 dB (`state`: `1e-7`) |
| **Hybrid Small LLM** | `Qwen3.5-0.8B` **All 18 GDN Layers** Decode (`B=4`, +CUDA Graph) | 3.715 ms | 1.943 ms | **0.502 ms** | **7.40×** | **5.59×** `[5.53, 5.74]` | **92.7%** | `0.0` / 135.6 dB (`state`: `1e-7`) |
| **Hybrid Small LLM** | `Qwen3.5-0.8B` Single GDN Layer (`B=1`, cold L2) | 0.162 ms | 0.053 ms | **0.0098 ms** | **16.56×** | **6.21×** `[5.85, 6.41]` | 66.1% | `0.0` / 136.8 dB |
| **Hybrid Small LLM** | `Qwen3.5-0.8B` Single GDN Layer (`B=16`, cold L2) | 0.749 ms | 0.192 ms | **0.106 ms** | **7.08×** | **1.89×** `[1.85, 1.91]` | **97.9%** | `0.0` / 135.6 dB |
| **Modern CNN** | `ConvNeXt-Small` Coalesced NHWC `7×7` DWConv (`B=16, C=768, 7×7`) | 0.176 ms *(cuDNN: 0.134)* | 0.227 ms | **0.054 ms** | **3.27×** *(2.49× cuDNN)* | **4.27×** `[4.19, 4.31]` | 28.0%* | **0.0 (bit-exact)** / ∞ dB |
| **Modern CNN** | `ConvNeXt-Small` Coalesced NHWC `7×7` DWConv (`B=16, C=192, 28×28`) | 0.599 ms *(cuDNN: 0.435)* | 0.667 ms | **0.188 ms** | **3.19×** *(2.31× cuDNN)* | **3.57×** `[3.55, 3.58]` | 31.2%* | **0.0 (bit-exact)** / ∞ dB |
| **Modern CNN** | `ConvNeXt-Small` Coalesced NHWC `7×7` DWConv (`B=16, C=96, 56×56`) | 1.211 ms *(cuDNN: 0.837)* | 0.933 ms | **0.412 ms** | **2.94×** *(2.17× cuDNN)* | **2.38×** `[2.29, 2.46]` | 28.4%* | **0.0 (bit-exact)** / ∞ dB |
| **Diffusion VAE** | `AutoencoderKL` Fused `GroupNorm + SiLU` (`B=2, C=256, 128×128`) | 0.539 ms | 0.811 ms | **0.303 ms** | **1.78×** | **2.68×** `[2.68, 2.69]` | 67.1%† | `1.7e-6` / 139.5 dB |
| **Diffusion VAE** | `AutoencoderKL` Fused `GroupNorm + SiLU` (`B=1, C=128, 256×256`) | 0.602 ms | 0.717 ms | **0.311 ms** | **1.94×** | **2.22×** `[2.21, 2.23]` | 65.5%† | `1.4e-6` / 142.1 dB |
| **Vision (DINO)** | `DINOv3` Fused `LayerScale + Residual + LN` (`B=8, N=1029, D=768`) | 0.567 ms | 0.731 ms | **0.310 ms** | **1.83×** | **2.39×** `[2.31, 2.46]` | **99.0%** | `1.0e-6` / 144.2 dB |
| **Vision (DINO)** | `DINOv3` Fused `QKV Unpack + 2D Axial RoPE` (`B=8, N=1029, H=12`) | 2.303 ms | 1.076 ms | **0.489 ms** | **4.71×** | **2.34×** `[2.23, 2.42]` | **94.5%** | `5.0e-7` / 149.4 dB |
| **Diffusion DiT** | `DiT/Flux` Fused `AdaLN-Zero` (`B=4, N=4096, D=1024`) | 1.378 ms | 0.870 ms | **0.407 ms** | **3.39×** | **2.22×** `[2.15, 2.26]` | **100.2%** | `1.0e-6` / 143.0 dB |

*\*ConvNeXt 7×7 has 49 FMAs/pixel (compute/halo-limited, not pure 1-pass DRAM).*  
*†VAE GroupNorm is 2-pass over tensors >2.25 MB L2 (67% of 1-pass SOL = ~100% of 2-pass DRAM SOL).*

## 2. Full End-to-End Multi-Layer Model Drop-In Results (Honest Amdahl Check)

| Full Model | Eager | `torch.compile` | Raw PTX Drop-In | Result & Honest Lesson |
|---|---:|---:|---:|---|
| **`Qwen3.5-0.8B` All 18 GDN Layers (`B=1`)** | 3.624 ms | 1.521 ms | **0.142 ms** | **25.48× vs. eager, 10.83× vs. `torch.compile`** — entire recurrent state stack replaced! |
| **`DINOv3` 12-Layer ViT-B/16 (`B=4, 512×512`)** | 169.56 ms | 160.80 ms | **157.83 ms** | **1.071× vs. eager, 1.020× vs. `torch.compile`** (`max_abs=5e-7`, 152.7 dB) — beats full-graph `torch.compile` even before replacing GEMMs or SDPA! |
| **`ConvNeXt-Small` 36-Block `timm` (`B=16, 224×224`)** | 59.46 ms | **54.35 ms** | 58.14 ms | **1.023× vs. eager**, `0.930×` vs. full-graph `torch.compile` — proves replacing only 1 op (`DW7×7`) isn't enough when `torch.compile` fuses the other 4 ops (`LN+GELU+LS+Res`); Phase 2 fuses the whole block! |

## 3. R5 SM86 SASS Surgery Proof (Honest Control Result)
- Patched 2 stalled `IMAD` control codes (`stall 6 → 5`) in `convnext_dw7x7_nhwc_f32` via our in-place `.text` ELF patcher: **bit-exact (`max_abs=0.0`)**, measured **`1.0000×` (`CI [0.9995, 1.0005]`)**—confirming `anything-assembly`'s anti-theater rule: SASS stall surgery only yields big gains on compute/issue-bound `HMMA`/GEMM hot loops (Phase 2), not memory/halo-bound loops!
