#!/usr/bin/env python3
"""Export pretrained Meta DINOv2-ViT-B/14 (vit_base_patch14_reg4_dinov2.lvd142m, 86.6M params)
into .aasmvit1 binary format for aasm-vit v1 (100% pure SM86 PTX mma.sync + FlashAttention-2 +
Direct SM86 HMMA SASS Binary Scheduler, ZERO PyTorch/cuBLAS/cuDNN at runtime!).

Also exports deterministic 518x518 test input + exact timm FP32/FP16 reference outputs for
bit-accurate cosine similarity verification (target: cos_sim > 0.9999).

Header (256 bytes, "<8s16I14Q", magic = b"AASMV001"):
  u32[0..15]: version=1, num_layers=12, hidden=768, num_heads=12, head_dim=64, mlp_dim=3072,
              img_size=518, patch_size=14, num_patches=1369, num_prefix=5, n_real=1374, n_pad=1408,
              patch_k_real=588, patch_k_pad=608, 0, 0
  u64[0..13]:
    0 (byte 72):  patch_w_off   [768, 608] f16
    1 (byte 80):  patch_b_off   [768] f32
    2 (byte 88):  cls_reg_off   [5, 768] f32 (concat [cls_token(1), reg_token(4)])
    3 (byte 96):  pos_emb_off   [1369, 768] f32
    4 (byte 104): fnorm_w_off   [768] f32
    5 (byte 112): fnorm_b_off   [768] f32
    6 (byte 120): desc_off      [12] BlockDesc (256 bytes each)
    7 (byte 128): total_bytes

BlockDesc (256 bytes, "<4I30Q"):
  u64[0]:  norm1_w  [768] f32
  u64[1]:  norm1_b  [768] f32
  u64[2]:  qkv_w    [2304, 768] f16
  u64[3]:  qkv_b    [2304] f32
  u64[4]:  proj_w   [768, 768] f16
  u64[5]:  proj_b   [768] f32
  u64[6]:  ls1_g    [768] f32
  u64[7]:  norm2_w  [768] f32
  u64[8]:  norm2_b  [768] f32
  u64[9]:  fc1_w    [3072, 768] f16
  u64[10]: fc1_b    [3072] f32
  u64[11]: fc2_w    [768, 3072] f16
  u64[12]: fc2_b    [768] f32
  u64[13]: ls2_g    [768] f32
"""

import argparse
import os
import struct
import time
import numpy as np
import timm
import torch

ALIGN = 256


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def to_f32(t: torch.Tensor) -> bytes:
    return t.detach().to(torch.float32).contiguous().cpu().numpy().tobytes()


def to_f16(t: torch.Tensor) -> bytes:
    return t.detach().to(torch.float16).contiguous().cpu().numpy().tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/work/dinov2_vitb14_reg4.aasmvit1")
    ap.add_argument("--ref-dir", default="/work/dinov2_ref")
    args = ap.parse_args()
    t0 = time.perf_counter()

    m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).eval()
    sd = m.state_dict()

    num_layers = 12
    desc_off = 256
    data_start = align_up(desc_off + num_layers * 256, 4096)
    cur_off = data_start
    chunks: list[bytes] = []

    def add_blob(raw: bytes) -> int:
        nonlocal cur_off
        aligned = align_up(cur_off, ALIGN)
        if aligned > cur_off:
            chunks.append(b"\x00" * (aligned - cur_off))
            cur_off = aligned
        off = cur_off
        chunks.append(raw)
        cur_off += len(raw)
        return off

    # Patch embedding weight [768, 3, 14, 14] -> [768, 588] -> pad K to 608 (multiple of 32)
    pw = sd["patch_embed.proj.weight"].reshape(768, 588).to(torch.float16)
    pw_pad = torch.zeros((768, 608), dtype=torch.float16)
    pw_pad[:, :588] = pw
    patch_w_off = add_blob(to_f16(pw_pad))
    patch_b_off = add_blob(to_f32(sd["patch_embed.proj.bias"]))

    # Prefix tokens: verify exact timm token order [cls_token(1), reg_token(4), patches(1369)]!
    cls_reg = torch.cat([sd["cls_token"].reshape(1, 768), sd["reg_token"].reshape(4, 768)], dim=0)
    cls_reg_off = add_blob(to_f32(cls_reg))
    pos_emb_off = add_blob(to_f32(sd["pos_embed"].reshape(1369, 768)))
    fnorm_w_off = add_blob(to_f32(sd["norm.weight"]))
    fnorm_b_off = add_blob(to_f32(sd["norm.bias"]))

    descs = []
    for l in range(num_layers):
        p = f"blocks.{l}."
        offs = [0] * 30
        offs[0] = add_blob(to_f32(sd[p + "norm1.weight"]))
        offs[1] = add_blob(to_f32(sd[p + "norm1.bias"]))
        offs[2] = add_blob(to_f16(sd[p + "attn.qkv.weight"]))
        offs[3] = add_blob(to_f32(sd[p + "attn.qkv.bias"]))
        offs[4] = add_blob(to_f16(sd[p + "attn.proj.weight"]))
        offs[5] = add_blob(to_f32(sd[p + "attn.proj.bias"]))
        offs[6] = add_blob(to_f32(sd[p + "ls1.gamma"]))
        offs[7] = add_blob(to_f32(sd[p + "norm2.weight"]))
        offs[8] = add_blob(to_f32(sd[p + "norm2.bias"]))
        offs[9] = add_blob(to_f16(sd[p + "mlp.fc1.weight"]))
        offs[10] = add_blob(to_f32(sd[p + "mlp.fc1.bias"]))
        offs[11] = add_blob(to_f16(sd[p + "mlp.fc2.weight"]))
        offs[12] = add_blob(to_f32(sd[p + "mlp.fc2.bias"]))
        offs[13] = add_blob(to_f32(sd[p + "ls2.gamma"]))
        descs.append(offs)

    total_bytes = align_up(cur_off, ALIGN)
    if total_bytes > cur_off:
        chunks.append(b"\x00" * (total_bytes - cur_off))

    header = bytearray(256)
    struct.pack_into(
        "<8s16I14Q", header, 0,
        b"AASMV001", 1, num_layers, 768, 12, 64, 3072,
        518, 14, 1369, 5, 1374, 1408, 588, 608, 0, 0,
        patch_w_off, patch_b_off, cls_reg_off, pos_emb_off,
        fnorm_w_off, fnorm_b_off, desc_off, total_bytes,
        0, 0, 0, 0, 0, 0,
    )
    desc_buf = bytearray(num_layers * 256)
    for i, offs in enumerate(descs):
        struct.pack_into("<4I30Q", desc_buf, i * 256, i, 0, 0, 0, *offs)

    with open(args.out, "wb") as f:
        f.write(header)
        f.write(desc_buf)
        f.write(b"\x00" * (data_start - (256 + num_layers * 256)))
        for c in chunks:
            f.write(c)

    # Export deterministic test image & exact timm FP32/FP16 reference outputs
    os.makedirs(args.ref_dir, exist_ok=True)
    torch.manual_seed(42)
    img = torch.randn(1, 3, 518, 518, dtype=torch.float32)
    # Also prepare unfolded patches [1369, 608] f16 matching Conv2d(3, 768, 14, 14) exactly!
    # Conv2d weight layout is [768, 3, 14, 14] -> flatten [C=3, ph=14, pw=14] per patch (py, px) in 37x37!
    patches = img.unfold(2, 14, 14).unfold(3, 14, 14)  # [1, 3, 37, 37, 14, 14]
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(1369, 588).contiguous()
    patches_pad = torch.zeros((1369, 608), dtype=torch.float16)
    patches_pad[:, :588] = patches.to(torch.float16)

    with torch.no_grad():
        # Verify our exact manual patch+prefix formula matches timm._pos_embed!
        x_timm = m._pos_embed(m.patch_embed(img))
        x_man_patch = torch.nn.functional.linear(patches, sd["patch_embed.proj.weight"].reshape(768, 588), sd["patch_embed.proj.bias"]) + sd["pos_embed"].reshape(1369, 768)
        x_man = torch.cat([cls_reg, x_man_patch], dim=0).unsqueeze(0)
        pe_diff = (x_timm - x_man).abs().max().item()
        assert pe_diff < 1e-4, f"Patch/prefix order mismatch vs timm: max_diff={pe_diff}"

        y_f32 = m.forward_features(img)
        if torch.cuda.is_available():
            m_f16 = m.half().cuda()
            y_f16 = m_f16.forward_features(img.half().cuda()).float().cpu()
        else:
            y_f16 = y_f32

    cos_f16_vs_f32 = torch.nn.functional.cosine_similarity(y_f16.flatten(), y_f32.flatten(), dim=0).item()
    img.numpy().astype(np.float32).tofile(os.path.join(args.ref_dir, "img_518.f32"))
    patches_pad.numpy().astype(np.float16).tofile(os.path.join(args.ref_dir, "patches_1369x608.f16"))
    y_f32.numpy().astype(np.float32).tofile(os.path.join(args.ref_dir, "ref_f32.bin"))
    y_f16.numpy().astype(np.float32).tofile(os.path.join(args.ref_dir, "ref_f16.bin"))

    print(f"Exported DINOv2-ViT-B/14 (.aasmvit1) -> {args.out} ({total_bytes/1e6:.2f} MB in {time.perf_counter()-t0:.1f}s)")
    print(f"  Verified patch+prefix order vs timm: max_abs_diff={pe_diff:.2e} | timm FP16 vs FP32 cos_sim={cos_f16_vs_f32:.6f}")


if __name__ == "__main__":
    main()
