#!/usr/bin/env python3
"""Export real Qwen/Qwen3.5-0.8B weights into hardware-native .aasmw format
AND capture exact HuggingFace golden layer-by-layer reference + benchmark.

Binary format (.aasmw v1 — BF16 body + FP32 exact norms/scalars):
Header (256 bytes, all little-endian):
  magic:       char[8]  = b"AASMW001"
  version:     u32      = 1
  num_layers:  u32      = 24
  hidden_size: u32      = 1024
  inter_size:  u32      = 3584
  vocab_size:  u32      = 248320
  fa_q_heads:  u32      = 8
  fa_kv_heads: u32      = 2
  fa_head_dim: u32      = 256
  fa_rot_dim:  u32      = 64
  dn_heads:    u32      = 16
  dn_k_dim:    u32      = 128
  dn_v_dim:    u32      = 128
  dn_conv_k:   u32      = 4
  reserved:    u32[2]
  embed_off:   u64      # [248320, 1024] bf16 (also tied lm_head)
  fnorm_off:   u64      # [1024] f32 (1.0 + weight)
  rope_off:    u64      # [32] f32 (inv_freq)
  desc_off:    u64      # [24] LayerDesc structs (128 bytes each)
  total_bytes: u64
  pad to 256 bytes

LayerDesc (128 bytes per layer):
  u32 layer_type  (0 = GDN, 1 = FullAttn)
  u32 sub_idx     (0..17 for GDN, 0..5 for FA)
  u32 pad0, pad1
  u64 offsets[14]:
    For GDN (type 0):
      0: in_norm_f32        [1024] f32 (1.0 + w)
      1: qkvzba_bf16        [8224, 1024] bf16  (qkv[6144] | z[2048] | b[16] | a[16])
      2: conv_w_f32         [6144, 4] f32      (exact f32 for fast fma)
      3: neg_exp_a_f32      [16] f32           (-exp(A_log))
      4: dt_bias_f32        [16] f32
      5: gnorm_w_f32        [128] f32          (NO +1.0)
      6: out_proj_bf16      [1024, 2048] bf16
      7: post_norm_f32      [1024] f32 (1.0 + w)
      8: gate_up_bf16       [3584, 2, 1024] bf16 (row-interleaved [gate_m, up_m])
      9: down_proj_bf16     [1024, 3584] bf16
     10..13: 0
    For FullAttn (type 1):
      0: in_norm_f32        [1024] f32 (1.0 + w)
      1: qkv_bf16           [5120, 1024] bf16  (q_proj[4096] | k_proj[512] | v_proj[512])
      2: q_norm_f32         [256] f32 (1.0 + w)
      3: k_norm_f32         [256] f32 (1.0 + w)
      4: o_proj_bf16        [1024, 2048] bf16
      5: post_norm_f32      [1024] f32 (1.0 + w)
      6: gate_up_bf16       [3584, 2, 1024] bf16 (row-interleaved [gate_m, up_m])
      7: down_proj_bf16     [1024, 3584] bf16
      8..13: 0
"""

import argparse
import json
import os
import struct
import time
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ALIGN = 256

def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes()


def to_f32_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.float32).contiguous().cpu().numpy().tobytes()


def pack_weights(model_dir: str, out_path: str):
    st_path = os.path.join(model_dir, "model.safetensors-00001-of-00001.safetensors")
    if not os.path.exists(st_path):
        st_path = os.path.join(model_dir, "model.safetensors")

    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    num_layers = tc["num_hidden_layers"]
    hidden_size = tc["hidden_size"]
    inter_size = tc["intermediate_size"]
    vocab_size = tc["vocab_size"]
    layer_types = [0 if lt == "linear_attention" else 1 for lt in tc["layer_types"]]
    rope_theta = float(tc["rope_parameters"]["rope_theta"])
    fa_rot_dim = int(tc["head_dim"] * tc["rope_parameters"]["partial_rotary_factor"])
    assert fa_rot_dim == 64

    chunks = []
    # Reserve header (256 bytes) + 24 * 128 bytes desc table = 3328 -> align to 4096
    desc_off = 256
    cur_off = align_up(desc_off + num_layers * 128, 4096)

    def add_blob(data: bytes) -> int:
        nonlocal cur_off
        off = align_up(cur_off, ALIGN)
        if off > cur_off:
            chunks.append(b"\x00" * (off - cur_off))
        chunks.append(data)
        cur_off = off + len(data)
        return off

    descs = []
    with safe_open(st_path, framework="pt", device="cpu") as f:
        def get(name: str) -> torch.Tensor:
            if name in f.keys():
                return f.get_tensor(name)
            alt = name.replace("model.language_model.", "model.")
            return f.get_tensor(alt)

        # Reserve initial padding from header+desc to 4096
        chunks.append(b"\x00" * cur_off)

        # Global tensors
        embed = get("model.language_model.embed_tokens.weight")
        assert tuple(embed.shape) == (vocab_size, hidden_size)
        embed_off = add_blob(to_bf16_bytes(embed))

        fnorm = 1.0 + get("model.language_model.norm.weight").float()
        fnorm_off = add_blob(to_f32_bytes(fnorm))

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, fa_rot_dim, 2, dtype=torch.float64) / fa_rot_dim))
        rope_off = add_blob(inv_freq.to(torch.float32).numpy().tobytes())

        dn_idx = 0
        fa_idx = 0
        for i in range(num_layers):
            p = f"model.language_model.layers.{i}."
            lt = layer_types[i]
            offs = [0] * 14
            in_norm = 1.0 + get(p + "input_layernorm.weight").float()
            post_norm = 1.0 + get(p + "post_attention_layernorm.weight").float()
            gate_w = get(p + "mlp.gate_proj.weight").to(torch.bfloat16)
            up_w = get(p + "mlp.up_proj.weight").to(torch.bfloat16)
            # Row-interleaved [3584, 2, 1024] -> gate_row_m followed immediately by up_row_m!
            gate_up = torch.stack([gate_w, up_w], dim=1).contiguous()
            down_w = get(p + "mlp.down_proj.weight").to(torch.bfloat16)

            if lt == 0:
                qkv = get(p + "linear_attn.in_proj_qkv.weight").to(torch.bfloat16)
                z = get(p + "linear_attn.in_proj_z.weight").to(torch.bfloat16)
                b = get(p + "linear_attn.in_proj_b.weight").to(torch.bfloat16)
                a = get(p + "linear_attn.in_proj_a.weight").to(torch.bfloat16)
                qkvzba = torch.cat([qkv, z, b, a], dim=0).contiguous()
                assert tuple(qkvzba.shape) == (8224, 1024)

                conv_w = get(p + "linear_attn.conv1d.weight").float().squeeze(1).contiguous()
                assert tuple(conv_w.shape) == (6144, 4)
                a_log = get(p + "linear_attn.A_log").float()
                neg_exp_a = -torch.exp(a_log)
                dt_bias = get(p + "linear_attn.dt_bias").float()
                gnorm_w = get(p + "linear_attn.norm.weight").float()
                out_w = get(p + "linear_attn.out_proj.weight").to(torch.bfloat16)

                offs[0] = add_blob(to_f32_bytes(in_norm))
                offs[1] = add_blob(to_bf16_bytes(qkvzba))
                offs[2] = add_blob(to_f32_bytes(conv_w))
                offs[3] = add_blob(to_f32_bytes(neg_exp_a))
                offs[4] = add_blob(to_f32_bytes(dt_bias))
                offs[5] = add_blob(to_f32_bytes(gnorm_w))
                offs[6] = add_blob(to_bf16_bytes(out_w))
                offs[7] = add_blob(to_f32_bytes(post_norm))
                offs[8] = add_blob(to_bf16_bytes(gate_up))
                offs[9] = add_blob(to_bf16_bytes(down_w))
                descs.append((0, dn_idx, offs))
                dn_idx += 1
            else:
                q_w = get(p + "self_attn.q_proj.weight").to(torch.bfloat16)
                k_w = get(p + "self_attn.k_proj.weight").to(torch.bfloat16)
                v_w = get(p + "self_attn.v_proj.weight").to(torch.bfloat16)
                qkv = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
                assert tuple(qkv.shape) == (5120, 1024)

                qn = 1.0 + get(p + "self_attn.q_norm.weight").float()
                kn = 1.0 + get(p + "self_attn.k_norm.weight").float()
                o_w = get(p + "self_attn.o_proj.weight").to(torch.bfloat16)

                offs[0] = add_blob(to_f32_bytes(in_norm))
                offs[1] = add_blob(to_bf16_bytes(qkv))
                offs[2] = add_blob(to_f32_bytes(qn))
                offs[3] = add_blob(to_f32_bytes(kn))
                offs[4] = add_blob(to_bf16_bytes(o_w))
                offs[5] = add_blob(to_f32_bytes(post_norm))
                offs[6] = add_blob(to_bf16_bytes(gate_up))
                offs[7] = add_blob(to_bf16_bytes(down_w))
                descs.append((1, fa_idx, offs))
                fa_idx += 1

    total_bytes = align_up(cur_off, ALIGN)
    if total_bytes > cur_off:
        chunks.append(b"\x00" * (total_bytes - cur_off))

    header = bytearray(256)
    struct.pack_into(
        "<8s16I5Q",
        header,
        0,
        b"AASMW001",
        1,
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
    )

    desc_buf = bytearray(num_layers * 128)
    for i, (lt, sub, offs) in enumerate(descs):
        struct.pack_into("<4I14Q", desc_buf, i * 128, lt, sub, 0, 0, *offs)

    with open(out_path, "wb") as out_f:
        out_f.write(header)
        out_f.write(desc_buf)
        pad_len = align_up(desc_off + num_layers * 128, 4096) - (256 + num_layers * 128)
        out_f.write(b"\x00" * pad_len)
        for c in chunks[1:]:
            out_f.write(c)

    print(f"Packed {out_path}: {total_bytes / 1e6:.2f} MB (embed_off={embed_off}, layers={num_layers})")


def export_golden_and_bench(model_dir: str, out_npz: str, prompt: str, gen_tokens: int):
    print(f"Loading HF model from {model_dir} on CUDA...")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()

    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    print(f"Prompt ({len(prompt_ids)} tokens): {prompt!r}")
    print(f"Prompt IDs: {prompt_ids}")

    # Capture per-layer hidden states on token 0 (pos=0) and token 1 (pos=1) for strangler-fig verification!
    layer_outs_t0 = {}
    hooks = []
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    for idx, layer in enumerate(lm.layers):
        def _make_hook(i):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                layer_outs_t0[f"layer_{i}"] = h[0, -1].detach().float().cpu().numpy()
            return _hook
        hooks.append(layer.register_forward_hook(_make_hook(idx)))

    with torch.no_grad():
        # Step-by-step single-token decode starting from prompt_ids[0] to match megakernel token-by-token
        inp0 = torch.tensor([[prompt_ids[0]]], device="cuda", dtype=torch.long)
        out0 = model(inp0, use_cache=True)
        past = out0.past_key_values
        t0_logits = out0.logits[0, -1].float().cpu().numpy()
        t0_top10_idx = np.argsort(t0_logits)[-10:][::-1].copy()
        t0_top10_val = t0_logits[t0_top10_idx].copy()

        for h in hooks:
            h.remove()

        # Feed remaining prompt tokens sequentially
        cur_logits = out0.logits[0, -1]
        for tid in prompt_ids[1:]:
            inp = torch.tensor([[tid]], device="cuda", dtype=torch.long)
            out = model(inp, past_key_values=past, use_cache=True)
            past = out.past_key_values
            cur_logits = out.logits[0, -1]

        first_gen = int(cur_logits.argmax(-1).item())
        gen_ids = [first_gen]
        nid = torch.tensor([[first_gen]], device="cuda", dtype=torch.long)

        # Timed autoregressive decode of gen_tokens steps
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(gen_tokens):
            out = model(nid, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax(-1).item())
            gen_ids.append(next_tok)
            nid = torch.tensor([[next_tok]], device="cuda", dtype=torch.long)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        hf_tps = gen_tokens / (elapsed_ms / 1000.0)

    gen_text = tok.decode(gen_ids, skip_special_tokens=False)
    print(f"HF PyTorch BF16 decode: {hf_tps:.2f} tok/s ({elapsed_ms/gen_tokens:.3f} ms/tok over {gen_tokens} steps)")
    print(f"Token 0 top-5: {list(zip(t0_top10_idx[:5].tolist(), [round(float(x), 3) for x in t0_top10_val[:5]]))}")
    print(f"Generated ({len(gen_ids)} toks): {gen_text[:300]!r}")

    save_dict = {
        "prompt_ids": np.array(prompt_ids, dtype=np.int32),
        "gen_ids": np.array(gen_ids, dtype=np.int32),
        "t0_top10_idx": t0_top10_idx.astype(np.int32),
        "t0_top10_val": t0_top10_val.astype(np.float32),
        "hf_tps": np.array([hf_tps], dtype=np.float32),
    }
    save_dict.update(layer_outs_t0)
    np.savez(out_npz, **save_dict)
    print(f"Saved golden reference to {out_npz}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/work/models/Qwen3.5-0.8B")
    ap.add_argument("--out-weights", default="/work/qwen35_08b_bf16.aasmw")
    ap.add_argument("--out-golden", default="/work/golden_qwen35.npz")
    ap.add_argument("--prompt", default="Explain how GPU warp scheduling hides memory latency in three clear steps:")
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--skip-pack", action="store_true")
    ap.add_argument("--skip-golden", action="store_true")
    args = ap.parse_args()

    if not args.skip_pack:
        pack_weights(args.model_dir, args.out_weights)
    if not args.skip_golden:
        export_golden_and_bench(args.model_dir, args.out_golden, args.prompt, args.gen_tokens)


if __name__ == "__main__":
    main()
