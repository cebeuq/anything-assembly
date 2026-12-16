import importlib.util
import json
import math
import os
import sys
import time
from types import ModuleType

import safetensors
import torch
import torch.nn.functional as F

MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/models/qwen4-35b-a3b-hyperqwen"))

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def load_tokenizer(mdir=MODEL_DIR):
    pkg = ModuleType("qwen4_tok_pkg")
    pkg.__path__ = [mdir]
    sys.modules["qwen4_tok_pkg"] = pkg
    spec = importlib.util.spec_from_file_location(
        "qwen4_tok_pkg.tokenization_qwen4", f"{mdir}/tokenization_qwen4.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qwen4_tok_pkg.tokenization_qwen4"] = mod
    spec.loader.exec_module(mod)
    return mod.Qwen4Tokenizer.from_pretrained(mdir)


def gemma_rmsnorm(x, w, eps=1e-6, group_size=None):
    xf = x.float()
    if group_size is not None:
        orig_shape = xf.shape
        xf = xf.view(*orig_shape[:-1], -1, group_size)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        xf = xf.view(orig_shape)
    else:
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + w.float())).to(x.dtype)


def rmsnorm_gated(x, z, w, eps=1e-6, activation="sigmoid"):
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    out = w * xf.to(dtype)
    if activation == "sigmoid":
        out = out * torch.sigmoid(z.float())
    else:
        out = out * F.silu(z.float())
    return out.to(dtype)


def dequant_nvfp4_rows(packed, bs, s2, lut):
    # packed: [..., K//2] uint8, bs: [..., K//16] float8_e4m3fn, s2: scalar fp32
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*packed.shape[:-1], -1, 16)
    scales = bs.float() * s2.float()
    return (vals * scales.unsqueeze(-1)).reshape(*packed.shape[:-1], -1)


def linear_int8(x, w_i8, s_bf16, gs=128):
    # x: [T, K], w_i8: [N, K] int8, s_bf16: [N, K//gs] bf16
    N, K = w_i8.shape
    if N <= 32768:
        w = (w_i8.float().view(N, K // gs, gs) * s_bf16.float().unsqueeze(-1)).view(N, K).to(x.dtype)
        return F.linear(x, w)
    outs = []
    for i in range(0, N, 32768):
        j = min(N, i + 32768)
        w = (w_i8[i:j].float().view(j - i, K // gs, gs) * s_bf16[i:j].float().unsqueeze(-1)).view(j - i, K).to(x.dtype)
        outs.append(F.linear(x, w))
    return torch.cat(outs, dim=-1)


def linear_w4(x, q_i8, s_bf16, gs=32):
    N, K = q_i8.shape
    w = (q_i8.float().view(N, K // gs, gs) * s_bf16.float().unsqueeze(-1)).view(N, K).to(x.dtype)
    return F.linear(x, w)


def apply_partial_rope(q, k, positions, theta=1e7, rotary_dim=64):
    # q: [T, Hq, D], k: [T, Hk, D], positions: [T]
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, device=q.device, dtype=torch.float32) / rotary_dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, 32]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(q.dtype).unsqueeze(1)  # [T, 1, 64]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(q.dtype).unsqueeze(1)

    def rot(x):
        xr, xn = x[..., :rotary_dim], x[..., rotary_dim:]
        x1, x2 = xr[..., :rotary_dim // 2], xr[..., rotary_dim // 2:]
        xr = xr * cos + torch.cat([-x2, x1], dim=-1) * sin
        return torch.cat([xr, xn], dim=-1)

    return rot(q), rot(k)


class Qwen4ReferenceModel:
    def __init__(self, mdir=MODEL_DIR, use_w4_gdn=True, device="cuda"):
        t0 = time.time()
        self.device = device
        self.use_w4_gdn = use_w4_gdn
        self.cfg = json.load(open(f"{mdir}/config.json"))["text_config"]
        self.lut = E2M1_LUT.to(device)
        idx = json.load(open(f"{mdir}/model.safetensors.index.json"))
        wm = idx["weight_map"]
        by_shard = {}
        for k, v in wm.items():
            if "ngram_embedding.shard_" in k or k.startswith("mtp."):
                continue
            by_shard.setdefault(v, []).append(k)

        self.w = {}
        for shard, ks in sorted(by_shard.items()):
            p = f"{mdir}/{shard}"
            if os.path.getsize(p) < 1000:
                continue
            with safetensors.safe_open(p, framework="pt", device="cpu") as f:
                for k in ks:
                    if use_w4_gdn and any(x in k for x in [
                        ".linear_attn.in_proj_qkv.", ".linear_attn.in_proj_z.", ".linear_attn.out_proj."
                    ]):
                        continue
                    t = f.get_tensor(k)
                    # Keep embed_tokens on CPU to save VRAM
                    if k.startswith("model.language_model.embed_tokens."):
                        self.w[k] = t
                    else:
                        self.w[k] = t.to(device)

        # Stack experts per layer for clean indexing
        self.experts = []
        for l in range(40):
            pref = f"model.language_model.layers.{l}.mlp.experts"
            e = {}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                e[f"{proj}.w"] = torch.stack([self.w.pop(f"{pref}.{i}.{proj}.weight") for i in range(256)], dim=0)
                e[f"{proj}.s"] = torch.stack([self.w.pop(f"{pref}.{i}.{proj}.weight_scale") for i in range(256)], dim=0)
                e[f"{proj}.s2"] = torch.stack([self.w.pop(f"{pref}.{i}.{proj}.weight_scale_2") for i in range(256)], dim=0)
                for i in range(256):
                    self.w.pop(f"{pref}.{i}.{proj}.input_scale", None)
            self.experts.append(e)

        # Load w4_gptq sidecar for GDN
        if use_w4_gdn:
            with safetensors.safe_open(f"{mdir}/w4_gptq.safetensors", framework="pt", device="cpu") as f:
                for k in f.keys():
                    self.w[k] = f.get_tensor(k).to(device)

        # Open PLE ngram shards lazily (mmap)
        self.ple_sf = safetensors.safe_open(f"{mdir}/ple-ngram.safetensors", framework="pt", device="cpu")
        self.ple_shard_rows = 1250028
        self.ple_scale = self.w["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"].float().item()
        self.ple_mult = self.w["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"].cpu().tolist()
        self.ple_sizes = self.w["model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"].cpu().tolist()
        self.ple_offs = self.w["model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"].cpu().tolist()
        self.eos_id = self.cfg["eos_token_id"]
        print(f"Loaded Qwen4ReferenceModel in {time.time()-t0:.1f}s, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    def reset_cache(self):
        self.gdn_conv = [torch.zeros(8192, 3, dtype=torch.bfloat16, device=self.device) for _ in range(40)]
        self.gdn_state = [torch.zeros(32, 128, 128, dtype=torch.float32, device=self.device) for _ in range(40)]
        self.ple_token_hist = [self.eos_id, self.eos_id]
        self.ple_conv_state = torch.zeros(8192, 9, dtype=torch.bfloat16, device=self.device)
        self.kv_k = [None] * 40
        self.kv_v = [None] * 40
        self.pos = 0

    def embed(self, token_ids):
        # token_ids: list[int] or 1D CPU tensor
        idx = torch.as_tensor(token_ids, dtype=torch.long)
        w = self.w["model.language_model.embed_tokens.weight"][idx].to(self.device)
        s = self.w["model.language_model.embed_tokens.weight_scale"].view(torch.uint8)[idx].view(torch.float8_e4m3fn).to(self.device)
        s2 = self.w["model.language_model.embed_tokens.weight_scale_2"].to(self.device)
        return dequant_nvfp4_rows(w, s, s2, self.lut).to(torch.bfloat16)

    def ple_lookup(self, token_ids):
        # token_ids: list[int]
        hist = self.ple_token_hist + list(token_ids)
        self.ple_token_hist = hist[-2:]
        T = len(token_ids)
        # shift_right_ignore_eos
        L = len(hist)
        seg_start = [0] * L
        last_eos = -1
        for i in range(L):
            seg_start[i] = last_eos + 1
            if hist[i] == self.eos_id:
                last_eos = i
        out = torch.empty(T, 16, 128, dtype=torch.float32)
        for ti in range(T):
            p = ti + 2
            pos_in_seg = p - seg_start[p]
            t0 = hist[p]
            t1 = hist[p - 1] if (pos_in_seg >= 1 and p - 1 >= 0) else self.eos_id
            t2 = hist[p - 2] if (pos_in_seg >= 2 and p - 2 >= 0) else self.eos_id
            m2 = (t0 * self.ple_mult[0]) ^ (t1 * self.ple_mult[1])
            m3 = m2 ^ (t2 * self.ple_mult[2])
            for h in range(16):
                mixed = m2 if h < 8 else m3
                gid = (mixed % self.ple_sizes[h]) + self.ple_offs[h]
                sh = gid // self.ple_shard_rows
                loc = gid % self.ple_shard_rows
                sl = self.ple_sf.get_slice(
                    f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{sh}.weight"
                )
                out[ti, h] = sl[loc : loc + 1].float().squeeze(0) * self.ple_scale
        return out.view(T, 2048).to(device=self.device, dtype=torch.bfloat16)

    def hc_forward(self, x, prefix, use_combine=True):
        xn = gemma_rmsnorm(x, self.w[f"{prefix}.hc_norm.weight"], group_size=2048)
        d = F.silu(F.linear(xn, self.w[f"{prefix}.input_mix_weight_down.weight"]) / 4.0)
        u = torch.sigmoid(F.linear(d, self.w[f"{prefix}.input_mix_weight_up.weight"]))
        mixed = (u.view(-1, 4, 2048) * xn.view(-1, 4, 2048)).mean(dim=1)
        if not use_combine:
            return mixed
        inj = 2.0 * torch.sigmoid(F.linear(xn, self.w[f"{prefix}.block_inject_weight.weight"]) / 4.0)
        return mixed, x, inj

    @torch.no_grad()
    def forward(self, token_ids, record_taps=False):
        T = len(token_ids)
        positions = torch.arange(self.pos, self.pos + T, device=self.device)
        self.pos += T
        emb = self.embed(token_ids)  # [T, 2048]
        x = emb.repeat(1, 4)  # [T, 8192]
        taps = {}
        if record_taps:
            taps["embed"] = emb.cpu()

        for l in range(40):
            lp = f"model.language_model.layers.{l}"
            # PLE at layer 1
            if l == 1:
                ple_emb = self.ple_lookup(token_ids)
                kp = linear_int8(ple_emb, self.w[f"{lp}.ple.key_proj.weight"], self.w[f"{lp}.ple.key_proj.weight_scale"])
                vp = linear_int8(ple_emb, self.w[f"{lp}.ple.value_proj.weight"], self.w[f"{lp}.ple.value_proj.weight_scale"])
                kn = gemma_rmsnorm(kp, self.w[f"{lp}.ple.norm_key.weight"], group_size=2048).view(T, 4, 2048)
                qn = gemma_rmsnorm(x, self.w[f"{lp}.ple.norm_query.weight"], group_size=2048).view(T, 4, 2048)
                gate = (kn.float() * qn.float()).sum(dim=-1, keepdim=True) / math.sqrt(2048.0)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gv = (torch.sigmoid(gate) * vp.float().unsqueeze(1)).to(torch.bfloat16)
                gvn = gemma_rmsnorm(gv.view(T, 8192), self.w[f"{lp}.ple.norm_conv.weight"], group_size=2048)
                # dilated conv1d (kernel=4, dilation=3, state_len=9)
                seq = torch.cat([self.ple_conv_state, gvn.t()], dim=1)  # [8192, 9+T]
                self.ple_conv_state = seq[:, -9:].contiguous()
                cw = self.w[f"{lp}.ple.conv1d.weight"].squeeze(1)  # [8192, 4]
                conv_out = (
                    seq[:, 0:T] * cw[:, 0:1]
                    + seq[:, 3:3+T] * cw[:, 1:2]
                    + seq[:, 6:6+T] * cw[:, 2:3]
                    + seq[:, 9:9+T] * cw[:, 3:4]
                )
                conv_out = F.silu(conv_out.float()).to(torch.bfloat16).t()
                x = x + gv.view(T, 8192) + conv_out

            # Attention HC
            h_in, h_res, inj = self.hc_forward(x, f"{lp}.attn_hyper_connection", use_combine=True)
            if record_taps and l in (0, 1, 3, 19, 39):
                taps[f"l{l}_attn_in"] = h_in.cpu()

            if self.cfg["layer_types"][l] == "linear_attention":
                if self.use_w4_gdn:
                    qkvz = linear_w4(
                        h_in,
                        self.w[f"language_model.model.layers.{l}.linear_attn.in_proj_qkvz.q"],
                        self.w[f"language_model.model.layers.{l}.linear_attn.in_proj_qkvz.s"],
                    )
                    qkv = qkvz[:, :8192]
                    z = qkvz[:, 8192:].view(T, 32, 128)
                else:
                    qkv = linear_int8(h_in, self.w[f"{lp}.linear_attn.in_proj_qkv.weight"], self.w[f"{lp}.linear_attn.in_proj_qkv.weight_scale"])
                    z = linear_int8(h_in, self.w[f"{lp}.linear_attn.in_proj_z.weight"], self.w[f"{lp}.linear_attn.in_proj_z.weight_scale"]).view(T, 32, 128)
                a = F.linear(h_in, self.w[f"{lp}.linear_attn.in_proj_a.weight"])
                b = F.linear(h_in, self.w[f"{lp}.linear_attn.in_proj_b.weight"])
                # causal conv1d (kernel=4, state=3)
                seq = torch.cat([self.gdn_conv[l], qkv.t()], dim=1)  # [8192, 3+T]
                self.gdn_conv[l] = seq[:, -3:].contiguous()
                cw = self.w[f"{lp}.linear_attn.conv1d.weight"].squeeze(1)  # [8192, 4]
                conv = (
                    seq[:, 0:T] * cw[:, 0:1]
                    + seq[:, 1:1+T] * cw[:, 1:2]
                    + seq[:, 2:2+T] * cw[:, 2:3]
                    + seq[:, 3:3+T] * cw[:, 3:4]
                )
                conv = F.silu(conv.float()).t()  # [T, 8192] fp32
                q = conv[:, :2048].view(T, 16, 128)
                k = conv[:, 2048:4096].view(T, 16, 128)
                v = conv[:, 4096:].view(T, 32, 128)
                q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
                q = q.repeat_interleave(2, dim=1)
                k = k.repeat_interleave(2, dim=1)
                beta = torch.sigmoid(b.float())
                g = -self.w[f"{lp}.linear_attn.A_log"].float().exp() * F.softplus(
                    a.float() + self.w[f"{lp}.linear_attn.dt_bias"].float()
                )
                S = self.gdn_state[l]
                outs = []
                for ti in range(T):
                    dec = g[ti].exp().view(32, 1, 1)
                    S = S * dec
                    kt = k[ti]  # [32, 128]
                    vt = v[ti]
                    qt = q[ti]
                    bt = beta[ti].view(32, 1)
                    kv_mem = torch.einsum("hkv,hk->hv", S, kt)
                    delta = (vt - kv_mem) * bt
                    S = S + torch.einsum("hk,hv->hkv", kt, delta)
                    ot = torch.einsum("hkv,hk->hv", S, qt)
                    outs.append(ot)
                self.gdn_state[l] = S
                core = torch.stack(outs, dim=0).to(torch.bfloat16)  # [T, 32, 128]
                core = rmsnorm_gated(core, z, self.w[f"{lp}.linear_attn.norm.weight"], activation="sigmoid").view(T, 4096)
                if self.use_w4_gdn:
                    attn_out = linear_w4(
                        core,
                        self.w[f"language_model.model.layers.{l}.linear_attn.out_proj.q"],
                        self.w[f"language_model.model.layers.{l}.linear_attn.out_proj.s"],
                    )
                else:
                    attn_out = linear_int8(core, self.w[f"{lp}.linear_attn.out_proj.weight"], self.w[f"{lp}.linear_attn.out_proj.weight_scale"])
            else:
                # QSA full attention (exact for seq_len <= 2048)
                qg = linear_int8(h_in, self.w[f"{lp}.self_attn.q_proj.weight"], self.w[f"{lp}.self_attn.q_proj.weight_scale"]).view(T, 16, 512)
                q, gate = qg[..., :256], qg[..., 256:].reshape(T, 4096)
                k = linear_int8(h_in, self.w[f"{lp}.self_attn.k_proj.weight"], self.w[f"{lp}.self_attn.k_proj.weight_scale"]).view(T, 2, 256)
                v = linear_int8(h_in, self.w[f"{lp}.self_attn.v_proj.weight"], self.w[f"{lp}.self_attn.v_proj.weight_scale"]).view(T, 2, 256)
                q = gemma_rmsnorm(q, self.w[f"{lp}.self_attn.q_norm.weight"])
                k = gemma_rmsnorm(k, self.w[f"{lp}.self_attn.k_norm.weight"])
                q, k = apply_partial_rope(q, k, positions)
                if self.kv_k[l] is None:
                    self.kv_k[l], self.kv_v[l] = k, v
                else:
                    self.kv_k[l] = torch.cat([self.kv_k[l], k], dim=0)
                    self.kv_v[l] = torch.cat([self.kv_v[l], v], dim=0)
                ks = self.kv_k[l].repeat_interleave(8, dim=1)  # [S, 16, 256]
                vs = self.kv_v[l].repeat_interleave(8, dim=1)
                S_len = ks.shape[0]
                scores = torch.einsum("thd,shd->hts", q.float(), ks.float()) / math.sqrt(256.0)
                if T > 1:
                    q_pos = positions.unsqueeze(-1)
                    k_pos = torch.arange(S_len, device=self.device).unsqueeze(0)
                    mask = k_pos > q_pos
                    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                ao = torch.einsum("hts,shd->thd", probs, vs.float()).to(torch.bfloat16).reshape(T, 4096)
                ao = ao * torch.sigmoid(gate.float()).to(torch.bfloat16)
                attn_out = linear_int8(ao, self.w[f"{lp}.self_attn.o_proj.weight"], self.w[f"{lp}.self_attn.o_proj.weight_scale"])

            x = h_res + (attn_out.unsqueeze(1) * inj.unsqueeze(-1)).view(T, 8192)
            if record_taps and l in (0, 1, 3, 19, 39):
                taps[f"l{l}_attn_out"] = attn_out.cpu()

            # MLP HC
            m_in, m_res, m_inj = self.hc_forward(x, f"{lp}.mlp_hyper_connection", use_combine=True)
            # Shared expert
            sg = linear_int8(m_in, self.w[f"{lp}.mlp.shared_expert.gate_proj.weight"], self.w[f"{lp}.mlp.shared_expert.gate_proj.weight_scale"])
            su = linear_int8(m_in, self.w[f"{lp}.mlp.shared_expert.up_proj.weight"], self.w[f"{lp}.mlp.shared_expert.up_proj.weight_scale"])
            sm = F.silu(sg.float()).to(torch.bfloat16) * su
            s_out = linear_int8(sm, self.w[f"{lp}.mlp.shared_expert.down_proj.weight"], self.w[f"{lp}.mlp.shared_expert.down_proj.weight_scale"])
            s_gate = torch.sigmoid(F.linear(m_in, self.w[f"{lp}.mlp.shared_expert_gate.weight"]).float()).to(torch.bfloat16)
            s_out = s_out * s_gate

            # Router + TopK=8
            r_logits = F.linear(m_in, self.w[f"{lp}.mlp.gate.weight"])
            r_probs = torch.softmax(r_logits.float(), dim=-1)
            topk_w, topk_i = torch.topk(r_probs, 8, dim=-1)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

            # Routed experts (NVFP4)
            e = self.experts[l]
            e_out = torch.zeros_like(m_in, dtype=torch.float32)
            uniq_e = torch.unique(topk_i).tolist()
            for eid in uniq_e:
                tok_idx, k_pos = torch.where(topk_i == eid)
                xi = m_in[tok_idx]
                wg = dequant_nvfp4_rows(e["gate_proj.w"][eid], e["gate_proj.s"][eid], e["gate_proj.s2"][eid], self.lut).to(torch.bfloat16)
                wu = dequant_nvfp4_rows(e["up_proj.w"][eid], e["up_proj.s"][eid], e["up_proj.s2"][eid], self.lut).to(torch.bfloat16)
                wd = dequant_nvfp4_rows(e["down_proj.w"][eid], e["down_proj.s"][eid], e["down_proj.s2"][eid], self.lut).to(torch.bfloat16)
                act = F.silu(F.linear(xi, wg).float()).to(torch.bfloat16) * F.linear(xi, wu)
                yo = F.linear(act, wd).float() * topk_w[tok_idx, k_pos].unsqueeze(-1)
                e_out.index_add_(0, tok_idx, yo)

            mlp_out = e_out.to(torch.bfloat16) + s_out
            x = m_res + (mlp_out.unsqueeze(1) * m_inj.unsqueeze(-1)).view(T, 8192)
            if record_taps and l in (0, 1, 3, 19, 39):
                taps[f"l{l}_mlp_out"] = mlp_out.cpu()
                taps[f"l{l}_topk_i"] = topk_i.cpu()

        # Final HC mixer
        h_final = self.hc_forward(x, "model.language_model.hyper_connection_mixer", use_combine=False)
        logits = linear_int8(h_final[-1:], self.w["lm_head.weight"], self.w["lm_head.weight_scale"])
        if record_taps:
            taps["h_final"] = h_final.cpu()
            taps["logits"] = logits.cpu()
        return logits, h_final, taps


if __name__ == "__main__":
    tok = load_tokenizer()
    model = Qwen4ReferenceModel(use_w4_gdn=True)
    for prompt in [
        "What is 12*13? Answer with just the number.",
        "Explain what a mixture-of-experts layer does, in two sentences.",
    ]:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        model.reset_cache()
        logits, _, taps0 = model.forward(ids, record_taps=(prompt.startswith("What is")))
        gen = [int(logits.argmax(-1).item())]
        taps_dec = []
        for step in range(48):
            if gen[-1] in (248044, 248046):
                break
            logits, _, td = model.forward([gen[-1]], record_taps=(prompt.startswith("What is") and step < 4))
            if prompt.startswith("What is") and step < 4:
                taps_dec.append((gen[-1], td))
            gen.append(int(logits.argmax(-1).item()))
        print("PROMPT:", prompt)
        print("OUTPUT:", repr(tok.decode(gen)))
        if prompt.startswith("What is"):
            torch.save({"prompt_ids": ids, "gen_ids": gen, "prefill_taps": taps0, "dec_taps": taps_dec}, os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_ref.pt"))
            print("Saved golden_ref.pt!")
