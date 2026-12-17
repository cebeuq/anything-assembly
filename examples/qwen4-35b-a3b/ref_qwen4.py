"""Reference forward pass of Qwen4-35B-A3B in PyTorch: slow, plain and exact. The engine is checked against it.

    python ref_qwen4.py                              # two short prompts, writes golden_ref.pt
    python ref_qwen4.py --qsa-selftest               # the sparse block indexer alone: CPU, no weights, seconds
    python ref_qwen4.py --compare-lengths 2047,2048,2049,2052,4096 --text FILE    # dense against sparse logits

Sparse attention (QSA). Above indexer_budget = 2,048 tokens the 10 full-attention layers do not attend to everything.
A small indexer scores the past in blocks of 4 tokens and keeps the best 512. A query whose sequence is n tokens long
(itself included) sees n // 4 complete blocks plus the n % 4 newest tokens:
  - n // 4 <= 512 (n <= 2,051): every token, ordinary causal attention;
  - otherwise (first at n = 2,052): the 512 best blocks and the n % 4 newest tokens.
"""
import argparse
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


def _rotate(x, positions, theta, rotary_dim):
    # x: [T, H, D], positions: [T]. Rotates the first rotary_dim dims, half against half.
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32) / rotary_dim))
    freqs = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, 32]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(x.dtype).unsqueeze(1)  # [T, 1, 64]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(x.dtype).unsqueeze(1)
    xr, xn = x[..., :rotary_dim], x[..., rotary_dim:]
    x1, x2 = xr[..., :rotary_dim // 2], xr[..., rotary_dim // 2:]
    xr = xr * cos + torch.cat([-x2, x1], dim=-1) * sin
    return torch.cat([xr, xn], dim=-1)


def main_norm_rope(x, weight, positions, theta=1e7, rotary_dim=64, eps=1e-6):
    """Main Q/K round once after RMSNorm, then rotate in FP32 before the BF16 store."""
    y = gemma_rmsnorm(x.float(), weight, eps).to(torch.bfloat16)
    return _rotate(y.float(), positions, theta, rotary_dim)


def index_norm_rope(x, weight, positions, theta=1e7, rotary_dim=64, eps=1e-6, cos_sin_dtype=torch.bfloat16):
    """Indexer Q/K cast the FP32 norm directly to the rotary table dtype."""
    y = gemma_rmsnorm(x.float(), weight, eps).to(cos_sin_dtype)
    return _rotate(y, positions, theta, rotary_dim)


class QSAIndexer:
    """The block indexer of one QSA layer: which past tokens each query may attend to.

    push() takes the raw output of index_qk_proj ([T, 4 * 128 query heads + 128 key]) for the next T tokens.
    Key of block b: the FP32 mean of the 4 raw keys rounded to BF16, Gemma RMSNorm (FP32, weight 1 + w), then RoPE at
    the block's first token, 4b. Query: the same norm (its own weight) and RoPE at the token's position. RoPE turns the
    first 64 of 128 dims with theta 1e7. The rotary table selects the indexer's arithmetic precision.
    Score of a block: the sum over the 4 heads of relu(q_h . k), in FP32. Ties go to the lowest block id.
    """

    def __init__(self, q_norm, k_norm, budget=2048, ratio=4, n_heads=4, head_dim=128, theta=1e7, eps=1e-6,
                 cos_sin_dtype=torch.bfloat16):
        if cos_sin_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("indexer cos_sin_dtype must be torch.bfloat16 or torch.float32")
        self.cos_sin_dtype = cos_sin_dtype
        self.q_norm, self.k_norm = q_norm, k_norm
        self.topk, self.ratio = budget // ratio, ratio
        self.n_heads, self.head_dim, self.theta, self.eps = n_heads, head_dim, theta, eps
        self.reset()

    def reset(self):
        self.pos = 0        # tokens seen
        self.keys = None    # [complete blocks, head_dim], normalised and rotated
        self.tail = None    # [pos % ratio, head_dim] raw keys of the incomplete block

    def push(self, qk_raw):
        T, D = qk_raw.shape[0], self.head_dim
        assert qk_raw.shape == (T, (self.n_heads + 1) * D)
        q_raw, k_raw = qk_raw[:, :self.n_heads * D].reshape(T, self.n_heads, D), qk_raw[:, self.n_heads * D:]
        positions = torch.arange(self.pos, self.pos + T, device=qk_raw.device)
        q = index_norm_rope(q_raw, self.q_norm, positions, self.theta, D // 2, self.eps, self.cos_sin_dtype)

        first = self.pos // self.ratio
        raw = k_raw if self.tail is None else torch.cat([self.tail, k_raw], dim=0)
        n_new = raw.shape[0] // self.ratio
        groups = raw[:n_new * self.ratio].float().view(n_new, self.ratio, D)
        pooled = (groups.sum(dim=1) / self.ratio).to(torch.bfloat16)
        starts = torch.arange(first, first + n_new, device=raw.device) * self.ratio
        new = index_norm_rope(pooled.unsqueeze(1), self.k_norm, starts, self.theta, D // 2,
                              self.eps, self.cos_sin_dtype).squeeze(1)
        self.keys = new if self.keys is None else torch.cat([self.keys, new], dim=0)
        self.tail = raw[n_new * self.ratio:].clone()
        self.pos += T
        return q, positions

    def select(self, q, positions):
        """Block ids [T, topk], ascending, for queries that see more than topk complete blocks."""
        visible = (positions + 1) // self.ratio
        assert int(visible.min()) > self.topk
        scores = torch.einsum("thd,bd->thb", q.float(), self.keys.float()).relu().sum(dim=1)  # [T, blocks]
        blocks = torch.arange(scores.shape[1], device=q.device)
        scores = scores.masked_fill(blocks >= visible.unsqueeze(-1), -1.0)  # real scores are >= 0
        order = torch.sort(scores, dim=-1, descending=True, stable=True).indices  # stable: the lowest id wins a tie
        return order[:, :self.topk].sort(dim=-1).values

    def allowed(self, q, positions):
        """Bool mask [T, pos]: the tokens each query attends to."""
        k_pos = torch.arange(self.pos, device=q.device).unsqueeze(0)
        q_pos = positions.unsqueeze(-1)
        causal = k_pos <= q_pos
        visible = (positions + 1) // self.ratio
        sparse = visible > self.topk
        if not bool(sparse.any()):
            return causal
        rows = sparse.nonzero().squeeze(-1)
        ids = self.select(q[rows], positions[rows])
        toks = (ids.unsqueeze(-1) * self.ratio + torch.arange(self.ratio, device=q.device)).flatten(1)
        keep = causal[rows] & (k_pos >= visible[rows].unsqueeze(-1) * self.ratio)  # the incomplete newest block
        keep.scatter_(1, toks, True)
        causal[rows] = keep
        return causal


def qsa_attention(q, k, v, positions, indexer=None, q_idx=None, rows=128):
    """q [T, 16, 256] against the cache k, v [S, 2, 256], FP32. indexer=None: dense causal attention.
    `rows` queries at a time, so a 4,096-token chunk does not need a [16, T, S] score tensor."""
    ks, vs = k.repeat_interleave(8, dim=1).float(), v.repeat_interleave(8, dim=1).float()  # [S, 16, 256]
    k_pos = torch.arange(ks.shape[0], device=q.device).unsqueeze(0)
    out = []
    for i in range(0, q.shape[0], rows):
        pos = positions[i:i + rows]
        keep = k_pos <= pos.unsqueeze(-1) if indexer is None else indexer.allowed(q_idx[i:i + rows], pos)
        scores = torch.einsum("thd,shd->hts", q[i:i + rows].float(), ks) / math.sqrt(256.0)
        probs = torch.softmax(scores.masked_fill(~keep.unsqueeze(0), float("-inf")), dim=-1)
        out.append(torch.einsum("hts,shd->thd", probs, vs).to(torch.bfloat16))
    return torch.cat(out, dim=0)


class Qwen4ReferenceModel:
    def __init__(self, mdir=MODEL_DIR, use_w4_gdn=True, device="cuda", use_sparse=True, cos_sin_dtype=torch.bfloat16):
        """use_sparse=False attends densely at every length. That is not the released model above 2,051 tokens; it is
        there to compare with. It can be switched at any time: the indexer's keys are always kept."""
        t0 = time.time()
        self.device = device
        self.use_w4_gdn = use_w4_gdn
        self.use_sparse = use_sparse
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
        assert self.cfg["indexer_kv_heads"] == 1
        self.indexers = {}
        for l in range(40):
            if self.cfg["layer_types"][l] != "linear_attention":
                ip = f"model.language_model.layers.{l}.self_attn.indexer"
                self.indexers[l] = QSAIndexer(
                    self.w[f"{ip}.q_layernorm.weight"], self.w[f"{ip}.k_layernorm.weight"],
                    budget=self.cfg["indexer_budget"], ratio=self.cfg["indexer_compress_ratio"],
                    n_heads=self.cfg["indexer_n_heads"], head_dim=self.cfg["indexer_head_dim"],
                    theta=self.cfg["rope_parameters"]["rope_theta"],
                    cos_sin_dtype=cos_sin_dtype,
                )
        vram = f", VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB" if torch.cuda.is_available() else ""
        print(f"Loaded Qwen4ReferenceModel in {time.time()-t0:.1f}s{vram}")

    def reset_cache(self):
        self.gdn_conv = [torch.zeros(8192, 3, dtype=torch.bfloat16, device=self.device) for _ in range(40)]
        self.gdn_state = [torch.zeros(32, 128, 128, dtype=torch.float32, device=self.device) for _ in range(40)]
        self.ple_token_hist = [self.eos_id, self.eos_id]
        self.ple_conv_state = torch.zeros(8192, 9, dtype=torch.bfloat16, device=self.device)
        self.kv_k = [None] * 40
        self.kv_v = [None] * 40
        for ix in self.indexers.values():
            ix.reset()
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
                # QSA: full attention up to 2,051 tokens, then the 512 best blocks (QSAIndexer)
                qg = linear_int8(h_in, self.w[f"{lp}.self_attn.q_proj.weight"], self.w[f"{lp}.self_attn.q_proj.weight_scale"]).view(T, 16, 512)
                q, gate = qg[..., :256], qg[..., 256:].reshape(T, 4096)
                k = linear_int8(h_in, self.w[f"{lp}.self_attn.k_proj.weight"], self.w[f"{lp}.self_attn.k_proj.weight_scale"]).view(T, 2, 256)
                v = linear_int8(h_in, self.w[f"{lp}.self_attn.v_proj.weight"], self.w[f"{lp}.self_attn.v_proj.weight_scale"]).view(T, 2, 256)
                theta = self.cfg["rope_parameters"]["rope_theta"]
                q = main_norm_rope(q, self.w[f"{lp}.self_attn.q_norm.weight"], positions, theta).to(torch.bfloat16)
                k = main_norm_rope(k, self.w[f"{lp}.self_attn.k_norm.weight"], positions, theta).to(torch.bfloat16)
                if self.kv_k[l] is None:
                    self.kv_k[l], self.kv_v[l] = k, v
                else:
                    self.kv_k[l] = torch.cat([self.kv_k[l], k], dim=0)
                    self.kv_v[l] = torch.cat([self.kv_v[l], v], dim=0)
                ix = self.indexers[l]
                q_idx, _ = ix.push(linear_int8(h_in, self.w[f"{lp}.self_attn.indexer.index_qk_proj.weight"],
                                               self.w[f"{lp}.self_attn.indexer.index_qk_proj.weight_scale"]))
                if record_taps and (self.pos // ix.ratio) > ix.topk:
                    taps[f"l{l}_qsa_blocks"] = ix.select(q_idx[-1:], positions[-1:]).cpu()  # the last token's blocks
                ao = qsa_attention(q, self.kv_k[l], self.kv_v[l], positions, ix if self.use_sparse else None, q_idx)
                ao = ao.reshape(T, 4096)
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
            topk_w, topk_i = torch.sort(r_probs, dim=-1, descending=True, stable=True)  # a tie: the lowest expert id
            topk_w, topk_i = topk_w[:, :8], topk_i[:, :8]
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


def prompt_ids(tok, prompt):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def compare_dense_sparse(model, ids, lengths, chunk=512):
    """Last-token logits of ids[:n] with dense and with sparse attention. Equal up to n = 2,051, by definition. From
    2,052 on they are different functions, and the distance says how much the missing indexer would have mattered."""
    rows = []
    for n in lengths:
        if n > len(ids):
            raise ValueError(f"the text has {len(ids)} tokens, {n} needed")
        got = []
        for sparse in (False, True):
            model.use_sparse = sparse
            model.reset_cache()
            for i in range(0, n, chunk):
                logits, _, _ = model.forward(ids[i:min(i + chunk, n)])
            got.append(logits[0].float())
        model.use_sparse = True
        d, sp = got
        kl = float((d.log_softmax(-1).exp() * (d.log_softmax(-1) - sp.log_softmax(-1))).sum())
        rows.append({"n": n, "identical": bool(torch.equal(d, sp)), "max_abs_logit_diff": float((d - sp).abs().max()),
                     "kl_dense_sparse": kl, "argmax_dense": int(d.argmax()), "argmax_sparse": int(sp.argmax())})
        print(rows[-1], flush=True)
        assert rows[-1]["identical"] or n >= 2052, f"dense and sparse differ at {n} tokens"
    return rows


def qsa_selftest():
    """The indexer against a plain per-query loop, at the lengths where its rule changes. CPU, random inputs."""
    torch.manual_seed(0)
    H, D = 4, 128
    qn, kn = (torch.randn(D) * 0.1).to(torch.bfloat16), (torch.randn(D) * 0.1).to(torch.bfloat16)
    raw = torch.randn(4100, (H + 1) * D).to(torch.bfloat16)

    # At position one, compare the main path to an independent pairwise FP32 rotation.
    x = raw[:1, :256].view(1, 1, 256)
    weight = qn.repeat(2)
    y = gemma_rmsnorm(x, weight).float()
    angle = torch.tensor([1e7 ** (-2 * j / 64) for j in range(32)])
    a, b = y[..., :32], y[..., 32:64]
    expected = torch.cat([a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin(), y[..., 64:]], -1)
    torch.testing.assert_close(main_norm_rope(x, weight, torch.tensor([1])), expected, atol=1e-6, rtol=1e-6)

    def run(n, step, **kw):
        ix, qs = QSAIndexer(qn, kn, **kw), []
        for i in range(0, n, step):
            qs.append(ix.push(raw[i:min(i + step, n)])[0])
        return ix, torch.cat(qs)

    def by_hand(n, budget=2048, dtype=torch.bfloat16):
        """The token set of the last query of an n-token sequence, straight from the definition."""
        def norm_rope(x, w, pos):
            x = x.float()
            y = (x * torch.rsqrt((x * x).sum() / D + 1e-6) * (1.0 + w.float())).to(dtype)
            ang = [pos / (1e7 ** (2 * j / 64)) for j in range(32)]
            c = torch.tensor([math.cos(t) for t in ang]).to(dtype)
            s = torch.tensor([math.sin(t) for t in ang]).to(dtype)
            return torch.cat([y[:32] * c - y[32:64] * s, y[32:64] * c + y[:32] * s, y[64:]])
        full = n // 4
        if full <= budget // 4:
            return list(range(n))
        q = [norm_rope(raw[n - 1, h * D:(h + 1) * D], qn, n - 1).double() for h in range(H)]
        score = []
        for b in range(full):
            mean = (raw[4 * b:4 * b + 4, H * D:].float().sum(0) / 4).to(torch.bfloat16)
            k = norm_rope(mean, kn, 4 * b).double()
            score.append(sum(max(float(qh @ k), 0.0) for qh in q))
        best = sorted(sorted(range(full), key=lambda b: (-score[b], b))[:budget // 4])
        return [4 * b + j for b in best for j in range(4)] + list(range(4 * full, n))

    for n in (1, 3, 4, 2047, 2048, 2049, 2051, 2052, 2053, 2055, 2056, 4096, 4099):
        ix, q = run(n, 512)
        keep = ix.allowed(q[-1:], torch.tensor([n - 1]))[0].nonzero().squeeze(-1).tolist()
        assert keep == by_hand(n), n
        want = n if n <= 2051 else 2048 + n % 4
        assert len(keep) == want, (n, len(keep), want)
        print(f"  n={n:5d}: attends to {len(keep):4d} tokens" + ("" if n <= 2051 else f", {n // 4 - 512} blocks dropped"))

    for dtype in (torch.bfloat16, torch.float32):
        ix, qs = run(2053, 2051, cos_sin_dtype=dtype)  # finish a block from a 3-token tail
        whole, all_q = run(2053, 2053, cos_sin_dtype=dtype)
        assert qs.dtype == ix.keys.dtype == dtype
        assert torch.equal(ix.keys, whole.keys) and torch.equal(qs, all_q)
        for n in (2051, 2052, 2053):
            pos = torch.tensor([n - 1])
            keep = ix.allowed(qs[n - 1:n], pos)[0].nonzero().flatten().tolist()
            assert keep == by_hand(n, dtype=dtype), (dtype, n)
    print("  BF16 and FP32 indexers agree with their references across a partial block")

    ix0, q0 = run(2300, 2300)
    m0 = ix0.allowed(q0, torch.arange(2300))
    for step in (1, 16, 64, 128, 1000):
        ix, q = run(2300, step)
        assert torch.equal(ix.keys, ix0.keys) and torch.equal(q, q0) and torch.equal(ix.tail, ix0.tail), step
        assert torch.equal(ix.allowed(q, torch.arange(2300)), m0), step
    print("  chunks of 1, 16, 64, 128, 1000 and 2300 tokens: the same keys and the same selection")

    ix = QSAIndexer(qn, kn)
    ix.push(raw[:1].expand(2400, -1).clone())
    ix.keys = torch.ones(600, D, dtype=torch.bfloat16)
    ids = ix.select(torch.ones(1, H, D, dtype=torch.bfloat16), torch.tensor([2399]))[0]
    assert ids.tolist() == list(range(512))
    ids = ix.select(-torch.ones(1, H, D, dtype=torch.bfloat16), torch.tensor([2399]))[0]  # every score is relu(-) = 0
    assert ids.tolist() == list(range(512))
    ix.keys[[5, 77, 590]] *= 2
    ids = ix.select(torch.ones(1, H, D, dtype=torch.bfloat16), torch.tensor([2399]))[0]
    assert ids.tolist() == list(range(511)) + [590]
    print("  ties: the lowest block ids, emitted in ascending order")

    k, v = torch.randn(2060, 2, 256).to(torch.bfloat16), torch.randn(2060, 2, 256).to(torch.bfloat16)
    q = torch.randn(2060, 16, 256).to(torch.bfloat16)
    ix, qi = run(2060, 2060)
    pos = torch.arange(2060)
    dense, sparse = qsa_attention(q, k, v, pos), qsa_attention(q, k, v, pos, ix, qi)
    same = (dense == sparse).flatten(1).all(dim=1)
    assert bool(same[:2051].all()) and not bool(same[2051:].any())
    print("  attention output: dense == sparse for the first 2,051 tokens, different for every later one")
    print("QSA self-test: PASSED")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dense", action="store_true", help="dense attention at every length (not the model above 2,051)")
    ap.add_argument("--qsa-selftest", action="store_true")
    ap.add_argument("--cos-sin-dtype", choices=("bf16", "fp32"), default="bf16", help="indexer rotary table precision")
    ap.add_argument("--compare-lengths", metavar="N,N,...", help="dense against sparse last-token logits")
    ap.add_argument("--text", help="text file for --compare-lengths")
    args = ap.parse_args()
    if args.qsa_selftest:
        return qsa_selftest()
    if args.compare_lengths and not args.text:
        ap.error("--compare-lengths needs --text FILE")
    tok = load_tokenizer()
    model = Qwen4ReferenceModel(use_w4_gdn=True, use_sparse=not args.dense,
                                cos_sin_dtype=torch.float32 if args.cos_sin_dtype == "fp32" else torch.bfloat16)
    if args.compare_lengths:
        ids = tok.encode(open(args.text, encoding="utf-8").read(), allow_special_tokens=False)
        compare_dense_sparse(model, ids, [int(x) for x in args.compare_lengths.split(",")])
        return
    for prompt in [
        "What is 12*13? Answer with just the number.",
        "Explain what a mixture-of-experts layer does, in two sentences.",
    ]:
        ids = prompt_ids(tok, prompt)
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


if __name__ == "__main__":
    main()
