#!/usr/bin/env python3
"""Export real Qwen/Qwen3.5-0.8B into .aasmw3:
  100% Hardware-Native Interleaved-FP16x2 W4A16 (Q4_g128, ~4.25 BPW)
  + Full Native MTP Layer 0 weights (mtp.fc, mtp.layers.0, mtp.norm) packed in the SAME format!

Weight packing for [N, K] (K multiple of 512):
  - Quantized asymmetric unsigned 4-bit [0..15] per group of 128 elements.
  - Scale & wmin stored as packed f16x2 [N, K/128] u32 (lo16=scale_f16, hi16=wmin_f16).
  - Interleaved FP16x2 nibble packing per 8 weights [w0..w7] into 1 u32:
      bits  3:0  = w0,  bits 19:16 = w1   -> (u & 0x000F000F) | 0x64006400 = f16x2(1024+w0, 1024+w1)
      bits  7:4  = w2,  bits 23:20 = w3
      bits 11:8  = w4,  bits 27:24 = w5
      bits 15:12 = w6,  bits 31:28 = w7
  - Each row is [N, K/2] bytes contiguous (for K=1024: 512B = 1x v4.u32 per lane!).
  - embed_tokens kept in BF16 for exact token embedding lookup (and lm_head uses Q4_g128!).

Header (256 bytes, "<8s16I14Q"):
  magic = b"AASMW003"
  off[0]  (72):  embed_bf16_off    [248320, 1024] bf16
  off[1]  (80):  fnorm_off         [1024] f32 (1+w)
  off[2]  (88):  rope_off          [32] f32 (inv_freq)
  off[3]  (96):  desc_off          [24] LayerDesc3 (256 bytes each)
  off[4]  (104): total_bytes
  off[5]  (112): lm_q4_off         [248320, 512] u8
  off[6]  (120): lm_sm_off         [248320, 8] u32
  off[7]  (128): mtp_desc_off      MtpDesc (256 bytes, same FullAttn + pre-norms + fc!)
  off[8..13]: 0

LayerDesc3 (256 bytes, "<4I30Q"):
  u32 layer_type, sub_idx, pad0, pad1
  For GDN (type 0):
    0: in_norm_f32
    1: qkvzba_q4        [8224, 512] u8
    2: qkvzba_sm        [8224, 8] u32
    3: conv_w_f32       [6144, 4] f32
    4: neg_exp_a_f32    [16] f32
    5: dt_bias_f32      [16] f32
    6: gnorm_w_f32      [128] f32
    7: out_q4           [1024, 1024] u8
    8: out_sm           [1024, 16] u32
    9: post_norm_f32
   10: gate_up_q4       [7168, 512] u8  (row-interleaved [gate_m, up_m])
   11: gate_up_sm       [7168, 8] u32
   12: down_q4          [1024, 1792] u8
   13: down_sm          [1024, 28] u32
  For FullAttn (type 1):
    0: in_norm_f32
    1: qkv_q4           [5120, 512] u8
    2: qkv_sm           [5120, 8] u32
    3: q_norm_f32       [256] f32
    4: k_norm_f32       [256] f32
    5: o_q4             [1024, 1024] u8
    6: o_sm             [1024, 16] u32
    7: post_norm_f32
    8: gate_up_q4       [7168, 512] u8
    9: gate_up_sm       [7168, 8] u32
   10: down_q4          [1024, 1792] u8
   11: down_sm          [1024, 28] u32

MtpDesc (256 bytes, "<4I30Q"):
    0: pre_fc_norm_emb_f32  [1024] f32 (1+w)
    1: pre_fc_norm_hid_f32  [1024] f32 (1+w)
    2: fc_q4                [1024, 1024] u8
    3: fc_sm                [1024, 16] u32
    4: in_norm_f32          [1024] f32 (1+w)
    5: qkv_q4               [5120, 512] u8
    6: qkv_sm               [5120, 8] u32
    7: q_norm_f32           [256] f32 (1+w)
    8: k_norm_f32           [256] f32 (1+w)
    9: o_q4                 [1024, 1024] u8
   10: o_sm                 [1024, 16] u32
   11: post_norm_f32        [1024] f32 (1+w)
   12: gate_up_q4           [7168, 512] u8
   13: gate_up_sm           [7168, 8] u32
   14: down_q4              [1024, 1792] u8
   15: down_sm              [1024, 28] u32
   16: mtp_norm_f32         [1024] f32 (1+w)
"""

import argparse
import json
import os
import struct
import time
import numpy as np
import torch
from safetensors import safe_open

ALIGN = 256
GS = 128


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def to_f32_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.float32).contiguous().cpu().numpy().tobytes()


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes()


def quantize_w4_f16x2(w_tensor: torch.Tensor, verify: bool = False):
    """Quantize [N, K] tensor to asymmetric Q4_g128 with interleaved FP16x2 nibble packing.
    Runs on GPU for instant speed.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    W = w_tensor.to(device=dev, dtype=torch.float32)
    N, K = W.shape
    assert K % GS == 0 and K % 8 == 0
    NG = K // GS

    Wg = W.view(N, NG, GS)
    wmin = Wg.amin(dim=-1, keepdim=True)
    wmax = Wg.amax(dim=-1, keepdim=True)
    scale = (wmax - wmin).clamp(min=1e-8) / 15.0

    scale_f16 = scale.to(torch.float16)
    wmin_f16 = wmin.to(torch.float16)
    scale_eff = scale_f16.to(torch.float32).clamp(min=1e-7)
    wmin_eff = wmin_f16.to(torch.float32)

    q = torch.round((Wg - wmin_eff) / scale_eff).clamp(0, 15).to(torch.int32).view(N, K // 8, 8)

    # Interleaved FP16x2 packing per 8 weights into 1 uint32:
    #   lo16: [w6<<12 | w4<<8 | w2<<4 | w0]
    #   hi16: [w7<<12 | w5<<8 | w3<<4 | w1]
    u = (
        q[..., 0]
        | (q[..., 2] << 4)
        | (q[..., 4] << 8)
        | (q[..., 6] << 12)
        | (q[..., 1] << 16)
        | (q[..., 3] << 20)
        | (q[..., 5] << 24)
        | (q[..., 7] << 28)
    ).to(torch.uint32)

    s_u16 = scale_f16.squeeze(-1).view(torch.uint16).to(torch.int32)
    m_u16 = wmin_f16.squeeze(-1).view(torch.uint16).to(torch.int32)
    sm_u32 = (s_u16 | (m_u16 << 16)).to(torch.uint32)

    if verify:
        # Verify exact unpack of interleaved FP16x2 magic-float trick!
        u_i = u.to(torch.int32)
        rec = torch.empty((N, K // 8, 8), dtype=torch.float32, device=dev)
        for p in range(4):
            sh = (u_i >> (p * 4)) & 0x000F000F
            magic = (sh | 0x64006400).to(torch.int32).view(torch.float16).view(N, K // 8, 2)
            # magic has shape [..., 2] float16
            vals = (magic.to(torch.float32) - 1024.0)
            rec[..., 2 * p] = vals[..., 0]
            rec[..., 2 * p + 1] = vals[..., 1]
        assert torch.equal(rec.to(torch.int32), q), "FP16x2 INTERLEAVED UNPACK MISMATCH!"

    return u.contiguous().cpu().numpy().tobytes(), sm_u32.contiguous().cpu().numpy().tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/Qwen3.5-0.8B")
    ap.add_argument("--out", default="/work/qwen35_08b_w4_mtp.aasmw3")
    args = ap.parse_args()

    t0 = time.perf_counter()
    st_path = os.path.join(args.model_dir, "model.safetensors-00001-of-00001.safetensors")
    if not os.path.exists(st_path):
        st_path = os.path.join(args.model_dir, "model.safetensors")

    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    num_layers = tc["num_hidden_layers"]
    hidden_size = tc["hidden_size"]
    inter_size = tc["intermediate_size"]
    vocab_size = tc["vocab_size"]
    layer_types = [0 if lt == "linear_attention" else 1 for lt in tc["layer_types"]]
    rope_theta = float(tc["rope_parameters"]["rope_theta"])
    fa_rot_dim = 64

    desc_off = 256
    mtp_desc_off = desc_off + num_layers * 256
    data_start = align_up(mtp_desc_off + 256, 4096)
    cur_off = data_start
    chunks = []

    def add_blob(data: bytes) -> int:
        nonlocal cur_off
        off = align_up(cur_off, ALIGN)
        if off > cur_off:
            chunks.append(b"\x00" * (off - cur_off))
        chunks.append(data)
        cur_off = off + len(data)
        return off

    descs = []
    body_bytes = 0

    with safe_open(st_path, framework="pt", device="cpu") as f:
        def get(name: str) -> torch.Tensor:
            if name in f.keys():
                return f.get_tensor(name)
            return f.get_tensor(name.replace("model.language_model.", "model."))

        embed = get("model.language_model.embed_tokens.weight").to(torch.bfloat16)
        embed_off = add_blob(to_bf16_bytes(embed))
        lm_q4, lm_sm = quantize_w4_f16x2(embed, verify=True)
        lm_q4_off = add_blob(lm_q4)
        lm_sm_off = add_blob(lm_sm)

        fnorm = 1.0 + get("model.language_model.norm.weight").float()
        fnorm_off = add_blob(to_f32_bytes(fnorm))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, fa_rot_dim, 2, dtype=torch.float64) / fa_rot_dim))
        rope_off = add_blob(inv_freq.to(torch.float32).numpy().tobytes())

        dn_idx = 0
        fa_idx = 0
        for i in range(num_layers):
            p = f"model.language_model.layers.{i}."
            lt = layer_types[i]
            offs = [0] * 30

            in_norm = 1.0 + get(p + "input_layernorm.weight").float()
            post_norm = 1.0 + get(p + "post_attention_layernorm.weight").float()
            gate_w = get(p + "mlp.gate_proj.weight")
            up_w = get(p + "mlp.up_proj.weight")
            gate_up = torch.stack([gate_w, up_w], dim=1).reshape(inter_size * 2, hidden_size).contiguous()
            down_w = get(p + "mlp.down_proj.weight")

            gu_q4, gu_sm = quantize_w4_f16x2(gate_up, verify=(i == 0))
            dn_q4, dn_sm = quantize_w4_f16x2(down_w, verify=(i == 0))
            body_bytes += len(gu_q4) + len(gu_sm) + len(dn_q4) + len(dn_sm)

            if lt == 0:
                qkv = get(p + "linear_attn.in_proj_qkv.weight")
                z = get(p + "linear_attn.in_proj_z.weight")
                b = get(p + "linear_attn.in_proj_b.weight")
                a = get(p + "linear_attn.in_proj_a.weight")
                qkvzba = torch.cat([qkv, z, b, a], dim=0).contiguous()
                out_w = get(p + "linear_attn.out_proj.weight")

                q_q4, q_sm = quantize_w4_f16x2(qkvzba, verify=(i == 0))
                o_q4, o_sm = quantize_w4_f16x2(out_w, verify=(i == 0))
                body_bytes += len(q_q4) + len(q_sm) + len(o_q4) + len(o_sm)

                conv_w = get(p + "linear_attn.conv1d.weight").float().squeeze(1).contiguous()
                neg_exp_a = -torch.exp(get(p + "linear_attn.A_log").float())
                dt_bias = get(p + "linear_attn.dt_bias").float()
                gnorm_w = get(p + "linear_attn.norm.weight").float()

                offs[0] = add_blob(to_f32_bytes(in_norm))
                offs[1] = add_blob(q_q4)
                offs[2] = add_blob(q_sm)
                offs[3] = add_blob(to_f32_bytes(conv_w))
                offs[4] = add_blob(to_f32_bytes(neg_exp_a))
                offs[5] = add_blob(to_f32_bytes(dt_bias))
                offs[6] = add_blob(to_f32_bytes(gnorm_w))
                offs[7] = add_blob(o_q4)
                offs[8] = add_blob(o_sm)
                offs[9] = add_blob(to_f32_bytes(post_norm))
                offs[10] = add_blob(gu_q4)
                offs[11] = add_blob(gu_sm)
                offs[12] = add_blob(dn_q4)
                offs[13] = add_blob(dn_sm)
                descs.append((0, dn_idx, offs))
                dn_idx += 1
            else:
                q_w = get(p + "self_attn.q_proj.weight")
                k_w = get(p + "self_attn.k_proj.weight")
                v_w = get(p + "self_attn.v_proj.weight")
                qkv = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
                o_w = get(p + "self_attn.o_proj.weight")

                q_q4, q_sm = quantize_w4_f16x2(qkv, verify=(i == 3))
                o_q4, o_sm = quantize_w4_f16x2(o_w, verify=(i == 3))
                body_bytes += len(q_q4) + len(q_sm) + len(o_q4) + len(o_sm)

                qn = 1.0 + get(p + "self_attn.q_norm.weight").float()
                kn = 1.0 + get(p + "self_attn.k_norm.weight").float()

                offs[0] = add_blob(to_f32_bytes(in_norm))
                offs[1] = add_blob(q_q4)
                offs[2] = add_blob(q_sm)
                offs[3] = add_blob(to_f32_bytes(qn))
                offs[4] = add_blob(to_f32_bytes(kn))
                offs[5] = add_blob(o_q4)
                offs[6] = add_blob(o_sm)
                offs[7] = add_blob(to_f32_bytes(post_norm))
                offs[8] = add_blob(gu_q4)
                offs[9] = add_blob(gu_sm)
                offs[10] = add_blob(dn_q4)
                offs[11] = add_blob(dn_sm)
                descs.append((1, fa_idx, offs))
                fa_idx += 1

        # Pack REAL Native MTP Layer 0 weights!
        mtp_offs = [0] * 30
        mtp_bytes = 0
        if "mtp.fc.weight" in f.keys():
            fc_q4, fc_sm = quantize_w4_f16x2(get("mtp.fc.weight"))
            mq_w = get("mtp.layers.0.self_attn.q_proj.weight")
            mk_w = get("mtp.layers.0.self_attn.k_proj.weight")
            mv_w = get("mtp.layers.0.self_attn.v_proj.weight")
            mqkv_q4, mqkv_sm = quantize_w4_f16x2(torch.cat([mq_w, mk_w, mv_w], dim=0).contiguous())
            mo_q4, mo_sm = quantize_w4_f16x2(get("mtp.layers.0.self_attn.o_proj.weight"))
            mg_w = get("mtp.layers.0.mlp.gate_proj.weight")
            mu_w = get("mtp.layers.0.mlp.up_proj.weight")
            mgu_q4, mgu_sm = quantize_w4_f16x2(torch.stack([mg_w, mu_w], dim=1).reshape(inter_size * 2, hidden_size).contiguous())
            mdn_q4, mdn_sm = quantize_w4_f16x2(get("mtp.layers.0.mlp.down_proj.weight"))
            mtp_bytes = sum(len(x) for x in [fc_q4, fc_sm, mqkv_q4, mqkv_sm, mo_q4, mo_sm, mgu_q4, mgu_sm, mdn_q4, mdn_sm])

            mtp_offs[0] = add_blob(to_f32_bytes(1.0 + get("mtp.pre_fc_norm_embedding.weight").float()))
            mtp_offs[1] = add_blob(to_f32_bytes(1.0 + get("mtp.pre_fc_norm_hidden.weight").float()))
            mtp_offs[2] = add_blob(fc_q4)
            mtp_offs[3] = add_blob(fc_sm)
            mtp_offs[4] = add_blob(to_f32_bytes(1.0 + get("mtp.layers.0.input_layernorm.weight").float()))
            mtp_offs[5] = add_blob(mqkv_q4)
            mtp_offs[6] = add_blob(mqkv_sm)
            mtp_offs[7] = add_blob(to_f32_bytes(1.0 + get("mtp.layers.0.self_attn.q_norm.weight").float()))
            mtp_offs[8] = add_blob(to_f32_bytes(1.0 + get("mtp.layers.0.self_attn.k_norm.weight").float()))
            mtp_offs[9] = add_blob(mo_q4)
            mtp_offs[10] = add_blob(mo_sm)
            mtp_offs[11] = add_blob(to_f32_bytes(1.0 + get("mtp.layers.0.post_attention_layernorm.weight").float()))
            mtp_offs[12] = add_blob(mgu_q4)
            mtp_offs[13] = add_blob(mgu_sm)
            mtp_offs[14] = add_blob(mdn_q4)
            mtp_offs[15] = add_blob(mdn_sm)
            mtp_offs[16] = add_blob(to_f32_bytes(1.0 + get("mtp.norm.weight").float()))

    total_bytes = align_up(cur_off, ALIGN)
    if total_bytes > cur_off:
        chunks.append(b"\x00" * (total_bytes - cur_off))

    header = bytearray(256)
    struct.pack_into(
        "<8s16I14Q",
        header,
        0,
        b"AASMW003",
        3,
        num_layers,
        hidden_size,
        inter_size,
        vocab_size,
        8, 2, 256, 64,
        16, 128, 128, 4,
        0, 0, 0,
        embed_off,
        fnorm_off,
        rope_off,
        desc_off,
        total_bytes,
        lm_q4_off,
        lm_sm_off,
        mtp_desc_off,
        0, 0, 0, 0, 0, 0,
    )

    desc_buf = bytearray(num_layers * 256)
    for i, (lt, sub, offs) in enumerate(descs):
        struct.pack_into("<4I30Q", desc_buf, i * 256, lt, sub, 0, 0, *offs)

    mtp_buf = bytearray(256)
    struct.pack_into("<4I30Q", mtp_buf, 0, 1, 6, 0, 0, *mtp_offs)

    with open(args.out, "wb") as out_f:
        out_f.write(header)
        out_f.write(desc_buf)
        out_f.write(mtp_buf)
        pad_len = data_start - (256 + num_layers * 256 + 256)
        out_f.write(b"\x00" * pad_len)
        for c in chunks:
            out_f.write(c)

    lm_bytes = len(lm_q4) + len(lm_sm)
    elapsed = time.perf_counter() - t0
    print(f"VERIFIED W4A16 Interleaved-FP16x2 + Native MTP .aasmw3 -> {args.out}")
    print(f"  Body W4 (24 layers): {body_bytes/1e6:.2f} MB | LM head W4: {lm_bytes/1e6:.2f} MB | MTP head W4: {mtp_bytes/1e6:.2f} MB")
    print(f"  Active DRAM/tok (B=1): {(body_bytes + lm_bytes + 38e6)/1e6:.1f} MB -> 329.5 GB/s STREAM floor = {329500/((body_bytes + lm_bytes + 38e6)/1e6):.1f} tok/s!")
    print(f"  Total file: {total_bytes/1e6:.2f} MB (includes BF16 embed_tokens) in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
