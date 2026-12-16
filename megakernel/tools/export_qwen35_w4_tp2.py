#!/usr/bin/env python3
"""Export Qwen/Qwen3.5-0.8B into TWO TP=2 sharded Interleaved-FP16x2 W4A16 (.aasmw3)
weight files (rank0 + rank1) for ZERO-NCCL Bare-Metal Multi-GPU Assembly Federation!

Exact ZERO-COMMUNICATION head/channel partitioning (every single dimension divides cleanly by 2!):
  - GDN layers (18): 8 heads/GPU (Q/K/V/Z/b/a = 4112 rows/GPU, conv1d = 3072 chs/GPU),
                     out_proj = [1024, 1024] row-parallel/GPU -> 1x 2KB pinned-host AllReduce!
  - FullAttn layers (6): 4 Q heads + 1 KV head/GPU (qkv = 2560 rows/GPU),
                     o_proj = [1024, 1024] row-parallel/GPU -> 1x 2KB pinned-host AllReduce!
  - SwiGLU MLP (24): 1792 Gate/Up pairs/GPU (3584 rows/GPU),
                     down_proj = [1024, 1792] row-parallel/GPU (7 chunks x 256!) -> 1x 2KB AllReduce!
  - LM Head (248,320): 124,160 vocab rows/GPU -> 1x 8-byte argmax exchange!

Active DRAM per GPU per token: 218.5 MB (HALF of 1-GPU!) -> 659 GB/s combined GDDR6!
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


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def to_f32_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.float32).contiguous().cpu().numpy().tobytes()


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes()


def quantize_w4_f16x2(w_bf16: torch.Tensor):
    """Interleaved-FP16x2 4-bit asymmetric g128 quantization:
    [w7@28, w5@24, w3@20, w1@16, w6@12, w4@8, w2@4, w0@0] per u32.
    Works for any K % 128 == 0 (1024, 1792, 2048, 3584)!"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    W = w_bf16.to(device=device, dtype=torch.float32)
    N, K = W.shape
    assert K % 128 == 0
    NG = K // 128
    Wg = W.view(N, NG, 128)
    wmin = Wg.amin(dim=-1, keepdim=True)
    wmax = Wg.amax(dim=-1, keepdim=True)
    scale = (wmax - wmin).clamp(min=1e-8) / 15.0

    scale_f16 = scale.to(torch.float16)
    wmin_f16 = wmin.to(torch.float16)
    q = torch.round((Wg - wmin_f16.float()) / scale_f16.float().clamp(min=1e-7)).clamp(0, 15).to(torch.int32)
    q8 = q.view(N, K // 8, 8)
    packed_u32 = (
        q8[..., 0]
        | (q8[..., 2] << 4)
        | (q8[..., 4] << 8)
        | (q8[..., 6] << 12)
        | (q8[..., 1] << 16)
        | (q8[..., 3] << 20)
        | (q8[..., 5] << 24)
        | (q8[..., 7] << 28)
    ).to(torch.uint32).contiguous()

    s_u16 = scale_f16.squeeze(-1).view(torch.uint16).to(torch.int32)
    m_u16 = wmin_f16.squeeze(-1).view(torch.uint16).to(torch.int32)
    sm_u32 = (s_u16 | (m_u16 << 16)).to(torch.uint32).contiguous()
    return packed_u32.cpu().numpy().tobytes(), sm_u32.cpu().numpy().tobytes()


def export_rank(model_dir: str, out_path: str, rank: int):
    assert rank in (0, 1)
    t0 = time.perf_counter()
    st_path = os.path.join(model_dir, "model.safetensors-00001-of-00001.safetensors")
    if not os.path.exists(st_path):
        st_path = os.path.join(model_dir, "model.safetensors")

    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    num_layers = tc["num_hidden_layers"]
    hidden_size = tc["hidden_size"]
    inter_size = tc["intermediate_size"]  # 3584 -> 1792 per rank!
    half_inter = inter_size // 2
    vocab_size = tc["vocab_size"]  # 248320 -> 124160 per rank!
    half_vocab = vocab_size // 2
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

        # Full embed_tokens (lookup is 1 row = 2KB/tok, replicated).
        # LM head sharded 124,160 rows/rank with TOP-32K split cleanly across ranks (16,384 draft rows/rank -> 27 us/draft!):
        #   Rank 0: [0 .. 16383] + [32768 .. 140543]  (local r < 16384 -> r; else r + 16384)
        #   Rank 1: [16384 .. 32767] + [140544 .. 248319]  (local r < 16384 -> r + 16384; else r + 124160)
        embed = get("model.language_model.embed_tokens.weight").to(torch.bfloat16)
        embed_off = add_blob(to_bf16_bytes(embed))
        if rank == 0:
            lm_slice = torch.cat([embed[0:16384], embed[32768:140544]], dim=0).contiguous()
        else:
            lm_slice = torch.cat([embed[16384:32768], embed[140544:248320]], dim=0).contiguous()
        assert lm_slice.shape[0] == half_vocab
        lm_q4, lm_sm = quantize_w4_f16x2(lm_slice)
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

            # MLP: shard 1792 pairs per rank, down_proj [1024, 1792] row-parallel!
            gate_w = get(p + "mlp.gate_proj.weight")[rank * half_inter : (rank + 1) * half_inter]
            up_w = get(p + "mlp.up_proj.weight")[rank * half_inter : (rank + 1) * half_inter]
            gate_up = torch.stack([gate_w, up_w], dim=1).reshape(half_inter * 2, hidden_size).contiguous()
            down_w = get(p + "mlp.down_proj.weight")[:, rank * half_inter : (rank + 1) * half_inter].contiguous()

            gu_q4, gu_sm = quantize_w4_f16x2(gate_up)
            dn_q4, dn_sm = quantize_w4_f16x2(down_w)
            body_bytes += len(gu_q4) + len(gu_sm) + len(dn_q4) + len(dn_sm)

            if lt == 0:
                # GDN: 16 heads -> 8 heads/rank!
                # qkv [6144, 1024] = [Q(2048), K(2048), V(2048)] -> each rank takes Q_half(1024), K_half(1024), V_half(1024)!
                qkv_full = get(p + "linear_attn.in_proj_qkv.weight")
                q_part = qkv_full[0:2048][rank * 1024 : (rank + 1) * 1024]
                k_part = qkv_full[2048:4096][rank * 1024 : (rank + 1) * 1024]
                v_part = qkv_full[4096:6144][rank * 1024 : (rank + 1) * 1024]
                z_part = get(p + "linear_attn.in_proj_z.weight")[rank * 1024 : (rank + 1) * 1024]
                b_part = get(p + "linear_attn.in_proj_b.weight")[rank * 8 : (rank + 1) * 8]
                a_part = get(p + "linear_attn.in_proj_a.weight")[rank * 8 : (rank + 1) * 8]
                qkvzba = torch.cat([q_part, k_part, v_part, z_part, b_part, a_part], dim=0).contiguous()  # [4112, 1024]

                # out_proj [1024, 2048] -> [1024, 1024] row-parallel!
                out_w = get(p + "linear_attn.out_proj.weight")[:, rank * 1024 : (rank + 1) * 1024].contiguous()

                q_q4, q_sm = quantize_w4_f16x2(qkvzba)
                o_q4, o_sm = quantize_w4_f16x2(out_w)
                body_bytes += len(q_q4) + len(q_sm) + len(o_q4) + len(o_sm)

                conv_full = get(p + "linear_attn.conv1d.weight").float().squeeze(1)  # [6144, 4]
                conv_w = torch.cat([
                    conv_full[0:2048][rank * 1024 : (rank + 1) * 1024],
                    conv_full[2048:4096][rank * 1024 : (rank + 1) * 1024],
                    conv_full[4096:6144][rank * 1024 : (rank + 1) * 1024],
                ], dim=0).contiguous()  # [3072, 4]
                neg_exp_a = (-torch.exp(get(p + "linear_attn.A_log").float()))[rank * 8 : (rank + 1) * 8].contiguous()
                dt_bias = get(p + "linear_attn.dt_bias").float()[rank * 8 : (rank + 1) * 8].contiguous()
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
                # FullAttn: 8 Q heads (4096 rows) + 2 KV heads (512 each) -> 4 Q heads (2048) + 1 KV head (256 each) = 2560 rows!
                q_w = get(p + "self_attn.q_proj.weight")[rank * 2048 : (rank + 1) * 2048]
                k_w = get(p + "self_attn.k_proj.weight")[rank * 256 : (rank + 1) * 256]
                v_w = get(p + "self_attn.v_proj.weight")[rank * 256 : (rank + 1) * 256]
                qkv = torch.cat([q_w, k_w, v_w], dim=0).contiguous()  # [2560, 1024]
                o_w = get(p + "self_attn.o_proj.weight")[:, rank * 1024 : (rank + 1) * 1024].contiguous()

                q_q4, q_sm = quantize_w4_f16x2(qkv)
                o_q4, o_sm = quantize_w4_f16x2(o_w)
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

        # Replicate real native mtp.layers.0 (10.86 MB -> 33 us/draft with ZERO cross-GPU AllReduce during drafting!)
        mtp_offs = [0] * 30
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
        b"AASMWTP2",
        5,
        num_layers,
        hidden_size,
        half_inter,
        half_vocab,
        4, 1, 256, 64,
        8, 128, 128, 4,
        rank, 2, rank * half_vocab,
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

    with open(out_path, "wb") as out_f:
        out_f.write(header)
        out_f.write(desc_buf)
        out_f.write(mtp_buf)
        pad_len = data_start - (256 + num_layers * 256 + 256)
        out_f.write(b"\x00" * pad_len)
        for c in chunks:
            out_f.write(c)

    lm_bytes = len(lm_q4) + len(lm_sm)
    active_mb = (body_bytes + lm_bytes + 19e6) / 1e6
    print(f"[TP2 rank {rank}] -> {out_path} ({total_bytes/1e6:.1f} MB) | body={body_bytes/1e6:.2f} MB + lm={lm_bytes/1e6:.2f} MB + dn=19 MB = {active_mb:.1f} MB/tok/GPU ({time.perf_counter()-t0:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/Qwen3.5-0.8B")
    ap.add_argument("--out-prefix", default="/work/qwen35_08b_w4_tp2")
    args = ap.parse_args()
    export_rank(args.model_dir, f"{args.out_prefix}_r0.aasmw", 0)
    export_rank(args.model_dir, f"{args.out_prefix}_r1.aasmw", 1)


if __name__ == "__main__":
    main()
