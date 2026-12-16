# Pattern: DINOv3 (2D Axial RoPE ViT) & Image Models (DiT / VAE / ConvNeXt)

## DINOv3 (`vit_base_patch16_dinov3`)
- **2D Axial RoPE fusion:** Apply 2D rotary embeddings directly inside QK loading/epilogue before attention, preserving identity rotation on `[CLS]` and register tokens (zero extra DRAM pass for RoPE).
- **28-SM Stream-K GEMMs:** Eliminate tail waves on RTX 3060's 28 SMs for QKV, OutProj, and MLP GEMMs (`B=16..64`).
- **Fused LayerScale + Residual + LayerNorm:** Keep residual stream in registers/L2 instead of 3 separate elementwise kernels per sub-block.

## Diffusion DiT / MMDiT & VAE Decoder
- **DiT AdaLN-Zero:** Fuse `(1 + scale) * LayerNorm(x) + shift` into GEMM prologue and `gate * out + residual` into GEMM epilogue.
- **VAE Decoder (`Conv2d + GroupNorm + SiLU + Upsample`):** GroupNorm reduction across `(H, W, C/G)` followed by SiLU is pure DRAM-bandwidth waste in PyTorch. Fuse GroupNorm + SiLU + nearest-neighbor upsample or pack directly into implicit-GEMM Conv2d input tiles.

## ConvNeXt (`7×7` Depthwise Conv)
- Load 2D input halo tile into SMEM once, compute `7×7` depthwise stencil entirely in registers, immediately accumulate per-channel LayerNorm moments, and fuse into the `1×1` expansion GEMM.
