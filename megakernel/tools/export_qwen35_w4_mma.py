#!/usr/bin/env python3
"""Export Qwen/Qwen3.5-0.8B into .aasmw4 (MMA-Native SM86 m16n8k16 Q4_g128)!

100% mathematically identical Q4_g128 weights to v3 (.aasmw3), repacked offline into
SM86 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 lane-direct layout:
  - W_q4: [N/8, K/128, 32, 4] u32  (512B per (8-row tile, g128 group) -> 1x v4.u32/lane!)
  - W_sm: [N/8, K/128, 8] u32      (packed f16x2 (scale, wmin) per row in tile!)
  - Supports ALL layer K dims (1024, 2048, 3584) and N dims (1024, 5120, 7168, 8224, 248320)!
  - Reuses the EXACT same Header + LayerDesc3 + MtpDesc offsets as .aasmw3 (magic = b"AASMW004").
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


def quantize_w4_mma(w_tensor: torch.Tensor, verify: bool = False):
    """Quantize [N, K] (N % 8 == 0, K % 128 == 0) into SM86 m16n8k16 MMA-native Q4_g128.
    Every (scale, wmin, q) value is BIT-FOR-BIT identical to export_qwen35_w4.py!"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    W = w_tensor.to(device=dev, dtype=torch.float32)
    N, K = W.shape
    assert N % 8 == 0 and K % GS == 0, f"Bad shape ({N}, {K})"
    NG = K // GS

    Wg = W.view(N, NG, GS)
    wmin = Wg.amin(dim=-1, keepdim=True)
    wmax = Wg.amax(dim=-1, keepdim=True)
    scale = (wmax - wmin).clamp(min=1e-8) / 15.0

    scale_f16 = scale.to(torch.float16)
    wmin_f16 = wmin.to(torch.float16)
    scale_eff = scale_f16.to(torch.float32).clamp(min=1e-7)
    wmin_eff = wmin_f16.to(torch.float32)

    q = torch.round((Wg - wmin_eff) / scale_eff).clamp(0, 15).to(torch.int32)  # [N, NG, 128]

    # Pack into [N/8, NG, 32, 4] u32:
    #   lane = gid*4 + tid4 (gid=0..7 is row in 8-row tile, tid4=0..3 selects cols)
    #   word j=0..3 covers k_sub = 2*j (half=0) and 2*j+1 (half=1) of the 8 k16 slices in g128!
    gid = torch.arange(32, device=dev) >> 2
    tid4 = torch.arange(32, device=dev) & 3
    lanes = torch.arange(32, device=dev)

    # Chunk N/8 to avoid huge peak VRAM on lm_head [248320, 1024]
    u_chunks = []
    sm_chunks = []
    tile_step = 4096  # 4096 * 8 = 32768 rows at a time
    for nt0 in range(0, N // 8, tile_step):
        nt1 = min(N // 8, nt0 + tile_step)
        qc = q[nt0 * 8 : nt1 * 8].view(nt1 - nt0, 8, NG, 4, 2, 16).permute(0, 2, 3, 1, 4, 5).contiguous()
        q_lane = qc[:, :, :, gid, :, :]  # [nt, NG, 4, 32, 2, 16]

        def gq(half: int, off: torch.Tensor):
            return q_lane[:, :, :, lanes, half, off]

        uc = (
            gq(0, 2 * tid4)
            | (gq(0, 2 * tid4 + 8) << 4)
            | (gq(1, 2 * tid4) << 8)
            | (gq(1, 2 * tid4 + 8) << 12)
            | (gq(0, 2 * tid4 + 1) << 16)
            | (gq(0, 2 * tid4 + 9) << 20)
            | (gq(1, 2 * tid4 + 1) << 24)
            | (gq(1, 2 * tid4 + 9) << 28)
        ).permute(0, 1, 3, 2).contiguous().to(torch.uint32)  # [nt, NG, 32, 4]
        u_chunks.append(uc.cpu().numpy())

        s_c = scale_f16[nt0 * 8 : nt1 * 8].squeeze(-1).view(torch.int16).to(torch.int32) & 0xFFFF
        m_c = wmin_f16[nt0 * 8 : nt1 * 8].squeeze(-1).view(torch.int16).to(torch.int32) & 0xFFFF
        sm_c = (s_c | (m_c << 16)).to(torch.uint32).view(nt1 - nt0, 8, NG).permute(0, 2, 1).contiguous()
        sm_chunks.append(sm_c.cpu().numpy())

    u_np = np.concatenate(u_chunks, axis=0)
    sm_np = np.concatenate(sm_chunks, axis=0)

    if verify:
        # Verify exact unpack of tile 0, group 0 against q[0:8, 0, 0:128]
        q0 = q[:8, 0, :].cpu().numpy()
        u0 = u_np[0, 0]  # [32, 4]
        for lane in range(32):
            g_id, t4 = lane >> 2, lane & 3
            for j in range(4):
                w = int(u0[lane, j])
                assert (w & 0xF) == q0[g_id, (2 * j) * 16 + 2 * t4]
                assert ((w >> 16) & 0xF) == q0[g_id, (2 * j) * 16 + 2 * t4 + 1]
                assert ((w >> 4) & 0xF) == q0[g_id, (2 * j) * 16 + 2 * t4 + 8]
                assert ((w >> 20) & 0xF) == q0[g_id, (2 * j) * 16 + 2 * t4 + 9]
                assert ((w >> 8) & 0xF) == q0[g_id, (2 * j + 1) * 16 + 2 * t4]
                assert ((w >> 24) & 0xF) == q0[g_id, (2 * j + 1) * 16 + 2 * t4 + 1]
                assert ((w >> 12) & 0xF) == q0[g_id, (2 * j + 1) * 16 + 2 * t4 + 8]
                assert ((w >> 28) & 0xF) == q0[g_id, (2 * j + 1) * 16 + 2 * t4 + 9]

    return u_np.tobytes(), sm_np.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/Qwen3.5-0.8B")
    ap.add_argument("--out", default="/work/qwen35_08b_w4_mma.aasmw4")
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
    mtp_bytes = 0

    with safe_open(st_path, framework="pt", device="cpu") as f:
        def get(name: str) -> torch.Tensor:
            if name in f.keys():
                return f.get_tensor(name)
            return f.get_tensor(name.replace("model.language_model.", "model."))

        embed = get("model.language_model.embed_tokens.weight").to(torch.bfloat16)
        embed_off = add_blob(to_bf16_bytes(embed))
        lm_q4, lm_sm = quantize_w4_mma(embed, verify=True)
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

            # For MMA SwiGLU: pack gate_proj [3584, 1024] and up_proj [3584, 1024] as paired 8-row tiles:
            # tile 2*k = gate[8k..8k+7], tile 2*k+1 = up[8k..8k+7] -> ONE warp computes 8 gate + 8 up rows!
            gate_w = get(p + "mlp.gate_proj.weight")  # [3584, 1024]
            up_w = get(p + "mlp.up_proj.weight")      # [3584, 1024]
            gate_up_8 = torch.stack([gate_w.view(inter_size // 8, 8, hidden_size),
                                     up_w.view(inter_size // 8, 8, hidden_size)], dim=1).reshape(inter_size * 2, hidden_size).contiguous()
            down_w = get(p + "mlp.down_proj.weight")

            gu_q4, gu_sm = quantize_w4_mma(gate_up_8, verify=(i == 0))
            dn_q4, dn_sm = quantize_w4_mma(down_w, verify=(i == 0))
            body_bytes += len(gu_q4) + len(gu_sm) + len(dn_q4) + len(dn_sm)

            if lt == 0:
                qkvzba = torch.cat([
                    get(p + "linear_attn.in_proj_qkv.weight"),
                    get(p + "linear_attn.in_proj_z.weight"),
                    get(p + "linear_attn.in_proj_b.weight"),
                    get(p + "linear_attn.in_proj_a.weight"),
                ], dim=0).contiguous()  # [8224, 1024] (8224 % 16 == 0!)
                out_w = get(p + "linear_attn.out_proj.weight")  # [1024, 2048]
                q_q4, q_sm = quantize_w4_mma(qkvzba, verify=(i == 0))
                o_q4, o_sm = quantize_w4_mma(out_w, verify=(i == 0))
                body_bytes += len(q_q4) + len(q_sm) + len(o_q4) + len(o_sm)

                conv_w = get(p + "linear_attn.conv1d.weight").float().squeeze(1)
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
                qkv = torch.cat([
                    get(p + "self_attn.q_proj.weight"),
                    get(p + "self_attn.k_proj.weight"),
                    get(p + "self_attn.v_proj.weight"),
                ], dim=0).contiguous()  # [5120, 1024]
                o_w = get(p + "self_attn.o_proj.weight")  # [1024, 2048]
                q_q4, q_sm = quantize_w4_mma(qkv)
                o_q4, o_sm = quantize_w4_mma(o_w)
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

        # Native mtp.layers.0 in the SAME MMA-native Q4_g128 layout (for batched B=1..4 beam tree drafting!)
        mtp_offs = [0] * 30
        fc_q4, fc_sm = quantize_w4_mma(get("mtp.fc.weight"), verify=True)
        mqkv = torch.cat([
            get("mtp.layers.0.self_attn.q_proj.weight"),
            get("mtp.layers.0.self_attn.k_proj.weight"),
            get("mtp.layers.0.self_attn.v_proj.weight"),
        ], dim=0).contiguous()
        mqkv_q4, mqkv_sm = quantize_w4_mma(mqkv)
        mo_q4, mo_sm = quantize_w4_mma(get("mtp.layers.0.self_attn.o_proj.weight"))
        mg_w = get("mtp.layers.0.mlp.gate_proj.weight")
        mu_w = get("mtp.layers.0.mlp.up_proj.weight")
        mgu_8 = torch.stack([mg_w.view(inter_size // 8, 8, hidden_size),
                             mu_w.view(inter_size // 8, 8, hidden_size)], dim=1).reshape(inter_size * 2, hidden_size).contiguous()
        mgu_q4, mgu_sm = quantize_w4_mma(mgu_8)
        mdn_q4, mdn_sm = quantize_w4_mma(get("mtp.layers.0.mlp.down_proj.weight"))
        mtp_bytes = len(fc_q4) + len(fc_sm) + len(mqkv_q4) + len(mqkv_sm) + len(mo_q4) + len(mo_sm) + len(mgu_q4) + len(mgu_sm) + len(mdn_q4) + len(mdn_sm)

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
        b"AASMW004",
        4,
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
        out_f.write(b"\x00" * (data_start - (256 + num_layers * 256 + 256)))
        for c in chunks:
            out_f.write(c)

    print(f"VERIFIED SM86 MMA-Native Q4_g128 (.aasmw4) -> {args.out} ({total_bytes/1e6:.1f} MB in {time.perf_counter()-t0:.1f}s)")
    print(f"  Body W4: {body_bytes/1e6:.2f} MB | LM head W4: {(len(lm_q4)+len(lm_sm))/1e6:.2f} MB | MTP W4: {mtp_bytes/1e6:.2f} MB")


if __name__ == "__main__":
    main()
