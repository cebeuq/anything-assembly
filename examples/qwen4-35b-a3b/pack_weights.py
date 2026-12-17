"""
GPU-accelerated offline weight repacker for Qwen4-35B-A3B SM86 bare-metal engine.
Packs ALL matrices into exact mma.sync.aligned.m16n8k16 lane-direct 8x128 tiles:
  - Lane l in 0..31: gid = l >> 2 (row 0..7), tid4 = l & 3
  - Within each K=16 slice s (0..7 of a K=128 block):
      cols = [2*tid4, 2*tid4+1, 2*tid4+8, 2*tid4+9]  (c0, c1, c2, c3)
  - Supports BOTH M=1 GEMV (coalesced v4.u32, 4-lane shuffle) AND M=2..128 mma.sync.m16n8k16
    from the EXACT SAME GPU memory bytes!

Formats:
  1. NVFP4 (g=16, 4.5 bpw):
     - W_packed: [N/8, K/128, 32 lanes, 4 uint32] (512 B/tile)
       Each uint32 holds 2 K=16 slices (s0=2*w, s1=2*w+1), 8 E2M1 nibbles:
         bits[3:0]=s0.c0,   bits[19:16]=s0.c1  (pair 0 -> mma b0 of s0)
         bits[7:4]=s0.c2,   bits[23:20]=s0.c3  (pair 1 -> mma b1 of s0)
         bits[11:8]=s1.c0,  bits[27:24]=s1.c1  (pair 2 -> mma b0 of s1)
         bits[15:12]=s1.c2, bits[31:28]=s1.c3  (pair 3 -> mma b1 of s1)
     - S_packed: [N/8, K/128, 8 rows, 8 bytes E4M3] (64 B/tile, uint8 raw E4M3)
     - s2: float32 scalar (per tensor / per expert)

  2. W4_GPTQ (g=32, 4.5 bpw):
     - q in [-7..7] -> u = q + 8 in [1..15]
     - W_packed: [N/8, K/128, 32 lanes, 4 uint32] (512 B/tile), SAME bit packing as NVFP4!
       Each uint32 holds ONE K=32 group (2 K=16 slices sharing 1 BF16 scale)!
     - S_packed: [N/8, K/128, 8 rows, 4 uint16 BF16] (64 B/tile)

  3. W8_G128 (g=128, 8.125 bpw):
     - q in [-127..127] -> u = q + 128 in [1..255]
     - W_packed: [N/8, K/128, 32 lanes, 8 uint32] (1024 B/tile)
       uint32[s] for s in 0..7 holds (u_c0, u_c1, u_c2, u_c3) as 4 bytes:
         byte0=c0, byte1=c1, byte2=c2, byte3=c3
       So prmt(w, 0x64006400, 0x5150) -> (c0, c1) in b0,
          prmt(w, 0x64006400, 0x5352) -> (c2, c3) in b1!
     - S_packed: [N/8, K/128, 8 rows] uint16 BF16 (16 B/tile)

  4. LM4_SPLIT (lossless 4+4 bit-split of W8_G128, 0 extra VRAM):
     - u = q + 128 in [1..255]: hi4 = u >> 4, lo4 = u & 15
     - hi4_packed: [N/8, K/128, 32 lanes, 4 uint32] (SAME bit packing as W4_GPTQ!)
     - lo4_packed: [N/8, K/128, 32 lanes, 4 uint32]
     - S_packed:   [N/8, K/128, 8 rows] uint16 BF16
     - r_l2:       [N] float32 = ||((lo4 - 7.5) * s)||_2 per row (low-nibble residual only)

Usage:
    python pack_weights.py                  # self-test, then pack the arena and its manifest
    python pack_weights.py --self-test      # round-trip tests only: no weights, any device, seconds
    python pack_weights.py --check-hashes   # re-hash the arena and the checkpoint against the manifest
    python pack_weights.py --record-hashes  # add the hashes to the manifest of an arena packed before they existed

Arena format 1: 21,365,933,312 bytes. The manifest is {"total_bytes", "entries"} plus, since they were added,
"format_version", "arena_sha256" and "model_sha256". Readers only need the first two.
"""
import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import safetensors
import torch

MODELS_ROOT = os.environ.get("QWEN4_MODELS_DIR", os.path.expanduser("~/models"))
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.join(MODELS_ROOT, "qwen4-35b-a3b-hyperqwen"))
DFLASH_DIR = os.environ.get("QWEN4_DFLASH_DIR", os.path.join(MODELS_ROOT, "qwen4-35b-a3b-dflash2"))
OUT_BIN = os.environ.get("QWEN4_ARENA_BIN", os.path.join(MODELS_ROOT, "qwen4_sm86_arena.bin"))
OUT_META = os.environ.get("QWEN4_MANIFEST", os.path.join(MODELS_ROOT, "qwen4_sm86_manifest.json"))

FORMAT_VERSION = 1
ARENA_BYTES = 21_365_933_312  # format 1, all tensors and padding

# Packing needs the GPU for speed only; the self-test also runs on the CPU
DEVICE = os.environ.get("QWEN4_PACK_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# Precomputed lane mappings on GPU
_L = torch.arange(32, device=DEVICE)
_GID = _L >> 2          # [32] in 0..7
_TID4 = _L & 3          # [32] in 0..3
_C0 = 2 * _TID4         # [32]
_C1 = 2 * _TID4 + 1
_C2 = 2 * _TID4 + 8
_C3 = 2 * _TID4 + 9


def pack_u4_mma(nibbles_u8: torch.Tensor):
    """nibbles_u8: [..., N, K] uint8 with values in 0..15, N%8==0, K%128==0.
    Returns [..., N//8, K//128, 32, 4] uint32.
    """
    lead = nibbles_u8.shape[:-2]
    N, K = nibbles_u8.shape[-2], nibbles_u8.shape[-1]
    assert N % 8 == 0 and K % 128 == 0
    # Reshape to [..., N//8, 8, K//128, 4, 2, 16] -> permute to [..., N//8, K//128, 4, 2, 8, 16]
    x = nibbles_u8.view(*lead, N // 8, 8, K // 128, 4, 2, 16)
    # Gather (gid, c) across last two dims: x[..., n_t, gid, k_t, w, sub, col]
    # Move 8 and 16 to the end: [..., N//8, K//128, 4, 2, 8, 16]
    dims = list(range(len(lead))) + [len(lead), len(lead) + 2, len(lead) + 3, len(lead) + 4, len(lead) + 1, len(lead) + 5]
    x = x.permute(*dims)  # [..., N//8, K//128, 4, 2, 8, 16]
    # Index into (8, 16) using (_GID, _C*) -> [..., N//8, K//128, 4, 2, 32]
    v0 = x[..., _GID, _C0].to(torch.int32)
    v1 = x[..., _GID, _C1].to(torch.int32)
    v2 = x[..., _GID, _C2].to(torch.int32)
    v3 = x[..., _GID, _C3].to(torch.int32)
    # sub=0 -> s0, sub=1 -> s1
    u = (
        v0[..., 0, :]
        | (v1[..., 0, :] << 16)
        | (v2[..., 0, :] << 4)
        | (v3[..., 0, :] << 20)
        | (v0[..., 1, :] << 8)
        | (v1[..., 1, :] << 24)
        | (v2[..., 1, :] << 12)
        | (v3[..., 1, :] << 28)
    )  # [..., N//8, K//128, 4, 32]
    # Transpose last two -> [..., N//8, K//128, 32, 4]
    return u.transpose(-1, -2).contiguous()


def pack_nvfp4_mma(packed_u8: torch.Tensor, scales_e4m3: torch.Tensor):
    """packed_u8: [..., N, K//2] uint8 (even col low nibble, odd col high nibble)
    scales_e4m3: [..., N, K//16] float8_e4m3fn (or uint8)
    Returns (W_u32 [..., N//8, K//128, 32, 4], S_u8 [..., N//8, K//128, 8, 8]).
    """
    lead = packed_u8.shape[:-2]
    N, Kh = packed_u8.shape[-2], packed_u8.shape[-1]
    K = Kh * 2
    lo = packed_u8 & 0x0F
    hi = packed_u8 >> 4
    nib = torch.stack([lo, hi], dim=-1).view(*lead, N, K)
    W = pack_u4_mma(nib)
    su8 = scales_e4m3.view(torch.uint8).view(*lead, N // 8, 8, K // 128, 8)
    dims = list(range(len(lead))) + [len(lead), len(lead) + 2, len(lead) + 1, len(lead) + 3]
    S = su8.permute(*dims).contiguous()
    return W, S


def pack_w4_gptq_mma(q_i8: torch.Tensor, s_bf16: torch.Tensor):
    """q_i8: [N, K] int8 in [-7..7], s_bf16: [N, K//32] bf16."""
    N, K = q_i8.shape
    nib = (q_i8.to(torch.int16) + 8).to(torch.uint8)
    W = pack_u4_mma(nib)
    S = s_bf16.view(torch.uint16).view(N // 8, 8, K // 128, 4).permute(0, 2, 1, 3).contiguous()
    return W, S


def pack_w8_g128_mma(q_i8: torch.Tensor, s_bf16: torch.Tensor):
    """q_i8: [N, K] int8 in [-127..127], s_bf16: [N, K//128] bf16."""
    N, K = q_i8.shape
    assert N % 8 == 0 and K % 128 == 0
    u = (q_i8.to(torch.int16) + 128).to(torch.uint8)
    # [N//8, 8, K//128, 8, 16] -> [N//8, K//128, 8_s, 8_r, 16_c]
    x = u.view(N // 8, 8, K // 128, 8, 16).permute(0, 2, 3, 1, 4)
    v0 = x[:, :, :, _GID, _C0].to(torch.int32)
    v1 = x[:, :, :, _GID, _C1].to(torch.int32)
    v2 = x[:, :, :, _GID, _C2].to(torch.int32)
    v3 = x[:, :, :, _GID, _C3].to(torch.int32)
    w = v0 | (v1 << 8) | (v2 << 16) | (v3 << 24)  # [N//8, K//128, 8_s, 32]
    W = w.transpose(-1, -2).contiguous()          # [N//8, K//128, 32, 8]
    S = s_bf16.view(torch.uint16).view(N // 8, 8, K // 128).permute(0, 2, 1).contiguous()  # [N//8, K//128, 8]
    return W, S


def quant_bf16_to_w8_g128(w_bf16: torch.Tensor):
    N, K = w_bf16.shape
    wf = w_bf16.float().view(N, K // 128, 128)
    s = (wf.abs().amax(dim=-1).clamp_min(1e-8) / 127.0).to(torch.bfloat16)
    q = torch.round(wf / s.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view(N, K)
    return q, s


def pack_lm4_split_mma(w_i8: torch.Tensor, s_bf16: torch.Tensor):
    """Lossless 4+4 bit-split of lm_head [N, K] into hi4, lo4, S, and exact r_l2."""
    N, K = w_i8.shape
    hi4_chunks, lo4_chunks, s_chunks, rl2_chunks = [], [], [], []
    step = 16384
    for i in range(0, N, step):
        j = min(N, i + step)
        q = w_i8[i:j].to(DEVICE)
        s = s_bf16[i:j].to(DEVICE)
        u = q.to(torch.int16) + 128
        hi4 = (u >> 4).to(torch.uint8)
        lo4 = (u & 15).to(torch.uint8)
        H_p = pack_u4_mma(hi4).cpu()
        L_p = pack_u4_mma(lo4).cpu()
        S_p = s.view(torch.uint16).view((j - i) // 8, 8, K // 128).permute(0, 2, 1).contiguous().cpu()
        # Exact residual L2 norm: ((lo4 - 7.5) * s).norm(dim=-1)
        wr = (lo4.float() - 7.5).view(j - i, K // 128, 128) * s.float().unsqueeze(-1)
        rl2 = wr.view(j - i, K).norm(dim=-1).cpu()
        hi4_chunks.append(H_p)
        lo4_chunks.append(L_p)
        s_chunks.append(S_p)
        rl2_chunks.append(rl2)
    return (
        torch.cat(hi4_chunks, dim=0),
        torch.cat(lo4_chunks, dim=0),
        torch.cat(s_chunks, dim=0),
        torch.cat(rl2_chunks, dim=0),
    )


def unpack_u4_mma(W):
    """Inverse of pack_u4_mma, written from the layout in the header: [..., nt, kt, 32, 4] u32 -> [..., N, K] uint8."""
    W = W.to(torch.int64) & 0xFFFFFFFF
    *lead, nt, kt, _, _ = W.shape
    out = torch.zeros(*lead, nt, kt, 8, 128, dtype=torch.uint8, device=W.device)
    for lane in range(32):
        gid, t = lane >> 2, lane & 3
        for w in range(4):
            for sub in range(2):
                for ci, (col, bit) in enumerate(((2 * t, 0), (2 * t + 1, 16), (2 * t + 8, 4), (2 * t + 9, 20))):
                    out[..., gid, (2 * w + sub) * 16 + col] = ((W[..., lane, w] >> (bit + 8 * sub)) & 15).to(torch.uint8)
    return out.transpose(-3, -2).reshape(*lead, nt * 8, kt * 128)


def unpack_w8_mma(W):
    """Inverse of the W8_G128 word layout: [nt, kt, 32, 8] u32 -> [N, K] int8."""
    W = W.to(torch.int64) & 0xFFFFFFFF
    nt, kt = W.shape[:2]
    out = torch.zeros(nt, kt, 8, 128, dtype=torch.int16, device=W.device)
    for lane in range(32):
        gid, t = lane >> 2, lane & 3
        for sl in range(8):
            for byte, col in enumerate((2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9)):
                out[:, :, gid, sl * 16 + col] = ((W[:, :, lane, sl] >> (8 * byte)) & 255).to(torch.int16) - 128
    return out.transpose(1, 2).reshape(nt * 8, kt * 128).to(torch.int8)


def e2m1_value(nib):
    """Value of an E2M1 nibble, from the format: sign, 2 exponent bits (bias 1), 1 mantissa bit, subnormals."""
    e, m = (nib >> 1) & 3, nib & 1
    v = m * 0.5 if e == 0 else (1 + m * 0.5) * 2.0 ** (e - 1)
    return -v if nib & 8 else v


def e4m3fn_value(u8):
    """Value of an E4M3FN byte, from the format: sign, 4 exponent bits (bias 7), 3 mantissa bits, no infinities."""
    e, m = (u8 >> 3) & 15, u8 & 7
    v = float("nan") if (u8 & 127) == 127 else m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return -v if u8 & 128 else v


def test_w4_w8():
    q = torch.randint(-7, 8, (16, 256), dtype=torch.int8, device=DEVICE)
    s = torch.randn(16, 8, dtype=torch.bfloat16, device=DEVICE).abs() + 0.01
    W, S = pack_w4_gptq_mma(q, s)
    assert torch.equal(unpack_u4_mma(W).to(torch.int8) - 8, q), "W4 pack roundtrip failed!"
    assert torch.equal(S.permute(0, 2, 1, 3).reshape(16, 8), s.view(torch.uint16)), "W4 scale roundtrip failed!"
    q8 = torch.randint(-127, 128, (16, 256), dtype=torch.int8, device=DEVICE)
    s8 = torch.randn(16, 2, dtype=torch.bfloat16, device=DEVICE).abs() + 0.01
    W8, S8 = pack_w8_g128_mma(q8, s8)
    assert torch.equal(unpack_w8_mma(W8), q8), "W8 pack roundtrip failed!"
    assert torch.equal(S8.permute(0, 2, 1).reshape(16, 2), s8.view(torch.uint16)), "W8 scale roundtrip failed!"


def test_nvfp4():
    """Expert weights: every E2M1 nibble and every finite E4M3 scale, gate and up with a scale_2 of their own, packed
    the way main() does it and decoded against ref_qwen4.dequant_nvfp4_rows on the unpacked checkpoint layout."""
    from ref_qwen4 import E2M1_LUT, dequant_nvfp4_rows
    lut = E2M1_LUT.to(DEVICE)
    assert all(lut[n].item() == e2m1_value(n) for n in range(16)), "E2M1 table"
    codes = torch.arange(256, dtype=torch.uint8, device=DEVICE)
    f8 = codes.view(torch.float8_e4m3fn).float()
    for u in range(256):
        v = e4m3fn_value(u)
        assert f8[u].item() == v or (math.isnan(v) and math.isnan(f8[u].item())), f"E4M3 code {u}"
    # The kernels read a positive E4M3 byte as FP16 bits u8 << 7 times 256 (same mantissa, exponent bias 15 - 7)
    pos = codes[:127]
    assert torch.equal((pos.to(torch.int32) << 7).to(torch.uint16).view(torch.float16).float() * 256, f8[:127]), "E4M3 as FP16"

    E, N, K = 3, 512, 2048
    gw, uw = (torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=DEVICE) for _ in range(2))
    gs, us = (torch.randint(0, 127, (E, N, K // 16), dtype=torch.uint8, device=DEVICE).view(torch.float8_e4m3fn) for _ in range(2))
    gw[0, 0, :256] = codes                                       # all 16 x 16 nibble pairs
    gs.view(torch.uint8)[0, 0, :127] = pos                       # all finite positive scales
    s2g = torch.tensor([0.0123, 0.5, 3.0e-4], device=DEVICE)
    s2u = torch.tensor([0.0456, 0.25, 7.0e-4], device=DEVICE)
    W13, S13 = pack_nvfp4_mma(torch.cat([gw, uw], dim=1), torch.cat([gs, us], dim=1))
    assert W13.shape == (E, 2 * N // 8, K // 128, 32, 4) and S13.shape == (E, 2 * N // 8, K // 128, 8, 8)
    vals = lut[unpack_u4_mma(W13).long()]
    scales = S13.permute(0, 1, 3, 2, 4).reshape(E, 2 * N, K // 16).contiguous().view(torch.float8_e4m3fn).float()
    for e in range(E):
        for half, w, sc, s2 in ((slice(0, N), gw, gs, s2g), (slice(N, 2 * N), uw, us, s2u)):
            got = vals[e, half] * (scales[e, half] * s2[e]).repeat_interleave(16, dim=-1)
            assert torch.equal(got, dequant_nvfp4_rows(w[e], sc[e], s2[e], lut)), "NVFP4 pack roundtrip failed!"


def test_lm_split():
    """Check the lossless split and low-nibble bound. This does not bound FP16 accumulation error."""
    N, K = 64, 2048
    q = torch.randint(-128, 128, (N, K), dtype=torch.int8, device=DEVICE)
    q[0], q[1], q[2, :], q[3, ::2] = 127, -128, 0, -127
    s = (torch.rand(N, K // 128, device=DEVICE) * 0.01 + 1e-4).to(torch.bfloat16)
    hi4, lo4, S, rl2 = (t.to(DEVICE) for t in pack_lm4_split_mma(q, s))
    hi, lo = unpack_u4_mma(hi4).to(torch.int32), unpack_u4_mma(lo4).to(torch.int32)
    assert torch.equal(16 * hi + lo - 128, q.to(torch.int32)), "LM head 4+4 split is not exact!"
    assert torch.equal(S.permute(0, 2, 1).reshape(N, K // 128), s.view(torch.uint16)), "LM head scale roundtrip failed!"
    # float64 on the CPU from here: the bound is compared without rounding of its own
    sf = s.cpu().double().repeat_interleave(128, dim=1)
    rest = (lo.cpu().double() - 7.5) * sf                        # exact weight minus the screen's weight
    true = rest.norm(dim=1)
    err = ((rl2.cpu().double() - true).abs() / true).max().item()
    assert err < 1e-5, f"rl2 is off by {err:.1e} relative"
    screen = (16 * hi.cpu().double() - 120.5) * sf
    exact = q.cpu().double() * sf
    xs = torch.cat([torch.randn(64, K, dtype=torch.float64), rest / true.unsqueeze(1) * 50.0, -rest / true.unsqueeze(1) * 50.0])
    gap = (xs @ exact.T - xs @ screen.T).abs()                   # [x, row]; the last 2N rows of xs meet the bound
    bound = xs.norm(dim=1, keepdim=True) * rl2.cpu().double()
    assert bool((gap <= bound * (1 + 1e-5)).all()), "rl2 * |x| does not bound the screen's error!"
    i = torch.arange(N)
    tight = (gap[64 + i, i] / bound[64 + i, i]).min().item()
    assert tight > 1 - 1e-5, f"the bound should be met with equality for x along the residual, got {tight}"


def test_ple_scale():
    """ple.scale goes through ArenaWriter as one finite positive float32, readable from the manifest alone."""
    with tempfile.TemporaryDirectory(prefix="qwen4_pack_") as d:
        path = os.path.join(d, "arena.bin")
        aw = ArenaWriter(path)
        aw.add("first", torch.arange(3, dtype=torch.uint8))
        aw.add("ple.scale", check_ple_scale(torch.tensor(0.005126953125, dtype=torch.bfloat16)))
        aw.close()
        meta = {"total_bytes": aw.offset, "entries": aw.entries}
        assert aw.entries["ple.scale"] == {"offset": 256, "nbytes": 4, "shape": [], "dtype": "float32"}
        assert read_ple_scale(path, meta) == 0.005126953125
        assert aw.sha256.hexdigest() == sha256_file(path)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        try:
            check_ple_scale(torch.tensor(bad))
        except ValueError:
            continue
        raise AssertionError(f"ple.scale = {bad} was accepted")


def self_test():
    """Round trips of every packed format. Runs before each packing."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        for test in (test_w4_w8, test_nvfp4, test_lm_split, test_ple_scale):
            test()
            print(f"  {test.__name__}: ok")
    print("Packer self-test: PASSED 100%!")


def check_ple_scale(t):
    """The n-gram embedding's scale as float32. The engine reads it from the arena, so a bad value must stop here."""
    t = t.float()
    if t.numel() != 1 or not math.isfinite(t.item()) or t.item() <= 0:
        raise ValueError(f"ple.scale must be one finite positive number, got {t.tolist()}")
    return t


def read_ple_scale(arena_path, manifest):
    """ple.scale as the engine will read it: one float32 at the offset the manifest gives."""
    e = manifest["entries"]["ple.scale"]
    if e["nbytes"] != 4 or e["dtype"] != "float32":
        raise ValueError(f"invalid ple.scale layout: {e}")
    with open(arena_path, "rb") as f:
        f.seek(e["offset"])
        return check_ple_scale(torch.frombuffer(bytearray(f.read(4)), dtype=torch.float32)).item()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def model_files():
    """{name in the manifest: path} of every checkpoint file the arena or the engine is made from."""
    wm = json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))["weight_map"]
    names = sorted(set(wm.values()) | {"config.json", "model.safetensors.index.json", "w4_gptq.safetensors", "ple-ngram.safetensors"})
    files = {n: f"{MODEL_DIR}/{n}" for n in names if os.path.exists(f"{MODEL_DIR}/{n}")}
    files["dflash2/model.safetensors"] = f"{DFLASH_DIR}/model.safetensors"
    return files


def hash_model():
    out = {}
    for name, path in model_files().items():
        t0 = time.time()
        out[name] = sha256_file(path)
        print(f"  {out[name][:16]}  {name} ({time.time()-t0:.1f}s)", flush=True)
    return out


def write_manifest(meta, *, arena_tmp=None):
    """Stage both files before publishing either. Retain the current inode until both renames succeed."""
    tmp = Path(f"{OUT_META}.tmp")
    f = tmp.open("x")
    try:
        with f:
            json.dump(meta, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        if arena_tmp is None:
            os.replace(tmp, OUT_META)
            return
        with tempfile.TemporaryDirectory(dir=Path(OUT_BIN).parent) as d:
            current = Path(d) / "arena"
            if os.path.lexists(OUT_BIN):
                os.link(OUT_BIN, current, follow_symlinks=False)  # no second copy of the weights
            try:
                os.replace(arena_tmp, OUT_BIN)
                os.replace(tmp, OUT_META)
            except BaseException:
                if tmp.exists() and not os.path.exists(arena_tmp):
                    if os.path.lexists(current):
                        os.replace(current, OUT_BIN)
                    else:
                        os.replace(OUT_BIN, arena_tmp)
                raise
    finally:
        tmp.unlink(missing_ok=True)


def check_hashes():
    """Compare the arena and the checkpoint files with the manifest. Returns the number of problems."""
    meta = json.load(open(OUT_META))
    bad = 0

    def report(ok, what):
        nonlocal bad
        bad += not ok
        print(("ok        " if ok else "MISMATCH  ") + what, flush=True)

    if "arena_sha256" not in meta or "model_sha256" not in meta:
        print(f"{OUT_META} has no hashes (packed before they were added). Run --record-hashes to add them.")
        return 1
    report(meta.get("format_version") == FORMAT_VERSION, f"format_version {meta.get('format_version')}")
    report(os.path.getsize(OUT_BIN) == meta["total_bytes"] == ARENA_BYTES, f"arena size {os.path.getsize(OUT_BIN):,} B")
    report(sha256_file(OUT_BIN) == meta["arena_sha256"], "arena sha256")
    print(f"          ple.scale = {read_ple_scale(OUT_BIN, meta)!r}")
    now = model_files()
    for name, want in meta["model_sha256"].items():
        report(name in now and os.path.exists(now[name]) and sha256_file(now[name]) == want, name)
    for name in sorted(set(now) - set(meta["model_sha256"])):
        report(False, f"{name} (not in the manifest)")
    print("all hashes match" if not bad else f"{bad} problem(s)")
    return bad


def record_hashes():
    """Add format_version and the hashes to an existing manifest. The arena itself is not touched."""
    meta = json.load(open(OUT_META))
    size = os.path.getsize(OUT_BIN)
    if size != meta["total_bytes"]:
        raise SystemExit(f"{OUT_BIN} has {size:,} B, its manifest says {meta['total_bytes']:,}")
    print(f"ple.scale = {read_ple_scale(OUT_BIN, meta)!r}")
    print("Hashing the arena and the checkpoint files. This records what is on disk now; it does not prove that the "
          "arena was packed from these files.")
    meta.update(format_version=FORMAT_VERSION, arena_sha256=sha256_file(OUT_BIN), model_sha256=hash_model())
    write_manifest(meta)


class ArenaWriter:
    def __init__(self, path):
        self.f = open(path, "xb")
        self.offset = 0
        self.entries = {}
        self.sha256 = hashlib.sha256()

    def add(self, name: str, tensor: torch.Tensor):
        if name in self.entries:
            raise ValueError(f"duplicate arena entry {name}")
        t = tensor.detach().cpu().contiguous()
        # Align to 256 bytes for optimal GPU memory alignment
        pad = (256 - (self.offset % 256)) % 256
        if pad:
            self._write(b"\x00" * pad)
            self.offset += pad
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        self._write(raw)
        self.entries[name] = {
            "offset": self.offset,
            "nbytes": len(raw),
            "shape": list(t.shape),
            "dtype": str(t.dtype).replace("torch.", ""),
        }
        self.offset += len(raw)

    def _write(self, raw):
        self.f.write(raw)
        self.sha256.update(raw)

    def close(self):
        self.f.close()


def verify_arena(path, aw):
    """Validate the staged bytes against the writer's layout and incremental digest."""
    end = 0
    for name, e in aw.entries.items():
        size = math.prod(e["shape"]) * getattr(torch, e["dtype"]).itemsize
        if e["offset"] != (end + 255) // 256 * 256 or e["nbytes"] != size or size <= 0:
            raise ValueError(f"invalid arena layout at {name}: {e}")
        end = e["offset"] + size
    if not end == aw.offset == os.path.getsize(path) == ARENA_BYTES:
        raise ValueError(f"arena size or layout mismatch, expected {ARENA_BYTES:,} bytes for format {FORMAT_VERSION}")
    meta = {"format_version": FORMAT_VERSION, "total_bytes": end, "entries": aw.entries,
            "arena_sha256": aw.sha256.hexdigest()}
    print(f"ple.scale = {read_ple_scale(path, meta)!r}")
    if sha256_file(path) != meta["arena_sha256"]:
        raise ValueError("staged arena SHA-256 mismatch")
    return meta


def pack():
    t0 = time.time()
    self_test()
    tmp = Path(f"{OUT_BIN}.tmp")
    aw = ArenaWriter(tmp)
    try:
        with aw.f:
            pack_tensors(aw, t0)
            aw.f.flush()
            os.fsync(aw.f.fileno())
        meta = verify_arena(tmp, aw)
        print(f"Hashing the checkpoint ({time.time()-t0:.1f}s)...")
        meta["model_sha256"] = hash_model()
        write_manifest(meta, arena_tmp=tmp)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"DONE packing arena: {aw.offset/1e9:.3f} GB ({aw.offset/1024**3:.3f} GiB), {len(aw.entries)} tensors in {time.time()-t0:.1f}s!")


def pack_tensors(aw, t0):
    idx = json.load(open(f"{MODEL_DIR}/model.safetensors.index.json"))
    wm = idx["weight_map"]
    shards = {}
    for shard_name in sorted(set(wm.values())):
        p = f"{MODEL_DIR}/{shard_name}"
        if "ple-ngram" in shard_name or os.path.getsize(p) < 1000:
            continue
        shards[shard_name] = safetensors.safe_open(p, framework="pt", device="cpu")
    w4_sf = safetensors.safe_open(f"{MODEL_DIR}/w4_gptq.safetensors", framework="pt", device="cpu")
    df_sf = safetensors.safe_open(f"{DFLASH_DIR}/model.safetensors", framework="pt", device="cpu")

    def get(k):
        return shards[wm[k]].get_tensor(k)

    # 1. Embed tokens (NVFP4 row-major as-is: [248320, 1024] u8 + [248320, 128] u8 + s2 f32)
    aw.add("embed.w", get("model.language_model.embed_tokens.weight"))
    aw.add("embed.s", get("model.language_model.embed_tokens.weight_scale").view(torch.uint8))
    aw.add("embed.s2", get("model.language_model.embed_tokens.weight_scale_2").float())

    # 2. LM Head (lossless 4+4 bit-split MMA layout!)
    print("Packing LM head (lossless 4+4 bit-split)...")
    lm_hi4, lm_lo4, lm_s, lm_rl2 = pack_lm4_split_mma(get("lm_head.weight"), get("lm_head.weight_scale"))
    aw.add("lm_head.hi4", lm_hi4)
    aw.add("lm_head.lo4", lm_lo4)
    aw.add("lm_head.s", lm_s)
    aw.add("lm_head.rl2", lm_rl2)
    del lm_hi4, lm_lo4, lm_s, lm_rl2

    # 3. Helper to pack Hyper-Connection
    def pack_hc(out_pref, src_pref, use_combine=True):
        aw.add(f"{out_pref}.norm", get(f"{src_pref}.hc_norm.weight"))
        wd = get(f"{src_pref}.input_mix_weight_down.weight").to(DEVICE)
        if use_combine:
            wi = get(f"{src_pref}.block_inject_weight.weight").to(DEVICE)  # [4, 8192]
            # Pad to [8, 8192] and concat with down [256, 8192] -> [264, 8192] (divisible by 8!)
            wi_pad = torch.cat([wi, torch.zeros(4, 8192, dtype=wi.dtype, device=DEVICE)], dim=0)
            wd_comb = torch.cat([wd, wi_pad], dim=0)  # [264, 8192]
            qd, sd = quant_bf16_to_w8_g128(wd_comb)
        else:
            qd, sd = quant_bf16_to_w8_g128(wd)
        Wd, Sd = pack_w8_g128_mma(qd, sd)
        aw.add(f"{out_pref}.down_w", Wd)
        aw.add(f"{out_pref}.down_s", Sd)

        wu = get(f"{src_pref}.input_mix_weight_up.weight").to(DEVICE)  # [8192, 256]
        qu, su = quant_bf16_to_w8_g128(wu)
        Wu, Su = pack_w8_g128_mma(qu, su)
        aw.add(f"{out_pref}.up_w", Wu)
        aw.add(f"{out_pref}.up_s", Su)

    pack_hc("final_hc", "model.language_model.hyper_connection_mixer", use_combine=False)

    # 4. Pack 40 decoder layers
    cfg = json.load(open(f"{MODEL_DIR}/config.json"))["text_config"]
    for l in range(40):
        lp = f"model.language_model.layers.{l}"
        op = f"L{l}"
        if l % 8 == 0:
            print(f"Packing layers {l}..{min(39, l+7)} ({time.time()-t0:.1f}s)...")

        # PLE at layer 1
        if l == 1:
            # Fuse key_proj [8192, 2048] + value_proj [2048, 2048] -> [10240, 2048]
            qk = torch.cat([get(f"{lp}.ple.key_proj.weight"), get(f"{lp}.ple.value_proj.weight")], dim=0).to(DEVICE)
            sk = torch.cat([get(f"{lp}.ple.key_proj.weight_scale"), get(f"{lp}.ple.value_proj.weight_scale")], dim=0).to(DEVICE)
            Wkv, Skv = pack_w8_g128_mma(qk, sk)
            aw.add("ple.kv_w", Wkv); aw.add("ple.kv_s", Skv)
            aw.add("ple.norm_key", get(f"{lp}.ple.norm_key.weight"))
            aw.add("ple.norm_query", get(f"{lp}.ple.norm_query.weight"))
            aw.add("ple.norm_conv", get(f"{lp}.ple.norm_conv.weight"))
            aw.add("ple.conv1d", get(f"{lp}.ple.conv1d.weight").squeeze(1).contiguous())
            aw.add("ple.scale", check_ple_scale(get(f"{lp}.ple.ple_embedding.ngram_embedding.weight_scale")))
            aw.add("ple.mult", get(f"{lp}.ple.ple_embedding.layer_multipliers"))
            aw.add("ple.offs", get(f"{lp}.ple.ple_embedding.ngram_heads_offsets"))
            aw.add("ple.sizes", get(f"{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"))

        # Attention HC & MLP HC
        pack_hc(f"{op}.attn_hc", f"{lp}.attn_hyper_connection", use_combine=True)
        pack_hc(f"{op}.mlp_hc", f"{lp}.mlp_hyper_connection", use_combine=True)

        # Attention: GDN or QSA
        if cfg["layer_types"][l] == "linear_attention":
            q_qkvz = w4_sf.get_tensor(f"language_model.model.layers.{l}.linear_attn.in_proj_qkvz.q").to(DEVICE)
            s_qkvz = w4_sf.get_tensor(f"language_model.model.layers.{l}.linear_attn.in_proj_qkvz.s").to(DEVICE)
            W_qkvz, S_qkvz = pack_w4_gptq_mma(q_qkvz, s_qkvz)
            aw.add(f"{op}.gdn.qkvz_w", W_qkvz); aw.add(f"{op}.gdn.qkvz_s", S_qkvz)

            q_out = w4_sf.get_tensor(f"language_model.model.layers.{l}.linear_attn.out_proj.q").to(DEVICE)
            s_out = w4_sf.get_tensor(f"language_model.model.layers.{l}.linear_attn.out_proj.s").to(DEVICE)
            W_out, S_out = pack_w4_gptq_mma(q_out, s_out)
            aw.add(f"{op}.gdn.out_w", W_out); aw.add(f"{op}.gdn.out_s", S_out)

            # Small BF16 params: fuse in_proj_a [32,2048] + in_proj_b [32,2048] -> [64, 2048]
            ab = torch.cat([get(f"{lp}.linear_attn.in_proj_a.weight"), get(f"{lp}.linear_attn.in_proj_b.weight")], dim=0)
            aw.add(f"{op}.gdn.ab_w", ab)
            aw.add(f"{op}.gdn.conv1d", get(f"{lp}.linear_attn.conv1d.weight").squeeze(1).contiguous())
            aw.add(f"{op}.gdn.A_log", get(f"{lp}.linear_attn.A_log").float())
            aw.add(f"{op}.gdn.dt_bias", get(f"{lp}.linear_attn.dt_bias").float())
            aw.add(f"{op}.gdn.norm", get(f"{lp}.linear_attn.norm.weight"))
        else:
            # QSA: fuse q_proj [8192,2048] + k_proj [512,2048] + v_proj [512,2048] -> [9216, 2048]
            q_qkv = torch.cat([
                get(f"{lp}.self_attn.q_proj.weight"),
                get(f"{lp}.self_attn.k_proj.weight"),
                get(f"{lp}.self_attn.v_proj.weight"),
            ], dim=0).to(DEVICE)
            s_qkv = torch.cat([
                get(f"{lp}.self_attn.q_proj.weight_scale"),
                get(f"{lp}.self_attn.k_proj.weight_scale"),
                get(f"{lp}.self_attn.v_proj.weight_scale"),
            ], dim=0).to(DEVICE)
            W_qkv, S_qkv = pack_w8_g128_mma(q_qkv, s_qkv)
            aw.add(f"{op}.qsa.qkv_w", W_qkv); aw.add(f"{op}.qsa.qkv_s", S_qkv)

            W_o, S_o = pack_w8_g128_mma(
                get(f"{lp}.self_attn.o_proj.weight").to(DEVICE),
                get(f"{lp}.self_attn.o_proj.weight_scale").to(DEVICE),
            )
            aw.add(f"{op}.qsa.o_w", W_o); aw.add(f"{op}.qsa.o_s", S_o)
            aw.add(f"{op}.qsa.q_norm", get(f"{lp}.self_attn.q_norm.weight"))
            aw.add(f"{op}.qsa.k_norm", get(f"{lp}.self_attn.k_norm.weight"))
            # Also pack indexer for long context (>2048)
            W_idx, S_idx = pack_w8_g128_mma(
                get(f"{lp}.self_attn.indexer.index_qk_proj.weight").to(DEVICE),
                get(f"{lp}.self_attn.indexer.index_qk_proj.weight_scale").to(DEVICE),
            )
            aw.add(f"{op}.qsa.idx_w", W_idx); aw.add(f"{op}.qsa.idx_s", S_idx)
            aw.add(f"{op}.qsa.idx_qn", get(f"{lp}.self_attn.indexer.q_layernorm.weight"))
            aw.add(f"{op}.qsa.idx_kn", get(f"{lp}.self_attn.indexer.k_layernorm.weight"))

        # Router [256, 2048] + shared_expert_gate [1, 2048] (BF16)
        aw.add(f"{op}.moe.router_w", get(f"{lp}.mlp.gate.weight"))
        aw.add(f"{op}.moe.sh_gate_w", get(f"{lp}.mlp.shared_expert_gate.weight"))

        # Shared expert: fuse gate [512,2048] + up [512,2048] -> [1024, 2048]
        q_sgu = torch.cat([
            get(f"{lp}.mlp.shared_expert.gate_proj.weight"),
            get(f"{lp}.mlp.shared_expert.up_proj.weight"),
        ], dim=0).to(DEVICE)
        s_sgu = torch.cat([
            get(f"{lp}.mlp.shared_expert.gate_proj.weight_scale"),
            get(f"{lp}.mlp.shared_expert.up_proj.weight_scale"),
        ], dim=0).to(DEVICE)
        W_sgu, S_sgu = pack_w8_g128_mma(q_sgu, s_sgu)
        aw.add(f"{op}.moe.sh_gu_w", W_sgu); aw.add(f"{op}.moe.sh_gu_s", S_sgu)
        W_sd, S_sd = pack_w8_g128_mma(
            get(f"{lp}.mlp.shared_expert.down_proj.weight").to(DEVICE),
            get(f"{lp}.mlp.shared_expert.down_proj.weight_scale").to(DEVICE),
        )
        aw.add(f"{op}.moe.sh_d_w", W_sd); aw.add(f"{op}.moe.sh_d_s", S_sd)

        # Routed Experts: 256 experts NVFP4!
        # Fuse gate_proj [512, 2048] + up_proj [512, 2048] -> w13 [256, 1024, 2048]
        # Store separate s2_gate[256] and s2_up[256] (exact, 0 scale mismatch!)
        ep = f"{lp}.mlp.experts"
        gw = torch.stack([get(f"{ep}.{e}.gate_proj.weight") for e in range(256)], dim=0).to(DEVICE)
        gs = torch.stack([get(f"{ep}.{e}.gate_proj.weight_scale") for e in range(256)], dim=0).to(DEVICE)
        uw = torch.stack([get(f"{ep}.{e}.up_proj.weight") for e in range(256)], dim=0).to(DEVICE)
        us = torch.stack([get(f"{ep}.{e}.up_proj.weight_scale") for e in range(256)], dim=0).to(DEVICE)
        w13_raw = torch.cat([gw, uw], dim=1)  # [256, 1024, 1024]
        s13_raw = torch.cat([gs, us], dim=1)  # [256, 1024, 128]
        W13, S13 = pack_nvfp4_mma(w13_raw, s13_raw)
        s2_g = torch.stack([get(f"{ep}.{e}.gate_proj.weight_scale_2").float().reshape(()) for e in range(256)])
        s2_u = torch.stack([get(f"{ep}.{e}.up_proj.weight_scale_2").float().reshape(()) for e in range(256)])
        aw.add(f"{op}.moe.w13_w", W13); aw.add(f"{op}.moe.w13_s", S13)
        aw.add(f"{op}.moe.w13_s2g", s2_g); aw.add(f"{op}.moe.w13_s2u", s2_u)
        del gw, gs, uw, us, w13_raw, s13_raw, W13, S13

        dw = torch.stack([get(f"{ep}.{e}.down_proj.weight") for e in range(256)], dim=0).to(DEVICE)
        ds = torch.stack([get(f"{ep}.{e}.down_proj.weight_scale") for e in range(256)], dim=0).to(DEVICE)
        W2, S2 = pack_nvfp4_mma(dw, ds)
        s2_d = torch.stack([get(f"{ep}.{e}.down_proj.weight_scale_2").float().reshape(()) for e in range(256)])
        aw.add(f"{op}.moe.w2_w", W2); aw.add(f"{op}.moe.w2_s", S2); aw.add(f"{op}.moe.w2_s2", s2_d)
        del dw, ds, W2, S2

    # 5. Pack MTP layer (mtp.layers.0 + projections + final HC)
    print(f"Packing MTP layer ({time.time()-t0:.1f}s)...")
    aw.add("mtp.pre_fc_norm_emb", get("mtp.pre_fc_norm_embedding.weight"))
    aw.add("mtp.pre_fc_norm_hid", get("mtp.pre_fc_norm_hidden.weight"))
    W_fe, S_fe = pack_w8_g128_mma(get("mtp.fc_embedding.weight").to(DEVICE), get("mtp.fc_embedding.weight_scale").to(DEVICE))
    aw.add("mtp.fc_emb_w", W_fe); aw.add("mtp.fc_emb_s", S_fe)
    W_fh, S_fh = pack_w8_g128_mma(get("mtp.fc_hidden.weight").to(DEVICE), get("mtp.fc_hidden.weight_scale").to(DEVICE))
    aw.add("mtp.fc_hid_w", W_fh); aw.add("mtp.fc_hid_s", S_fh)
    pack_hc("mtp.attn_hc", "mtp.layers.0.attn_hyper_connection", use_combine=True)
    pack_hc("mtp.mlp_hc", "mtp.layers.0.mlp_hyper_connection", use_combine=True)
    pack_hc("mtp.final_hc", "mtp.hyper_connection_mixer", use_combine=False)
    mp = "mtp.layers.0"
    q_qkv = torch.cat([get(f"{mp}.self_attn.q_proj.weight"), get(f"{mp}.self_attn.k_proj.weight"), get(f"{mp}.self_attn.v_proj.weight")], dim=0).to(DEVICE)
    s_qkv = torch.cat([get(f"{mp}.self_attn.q_proj.weight_scale"), get(f"{mp}.self_attn.k_proj.weight_scale"), get(f"{mp}.self_attn.v_proj.weight_scale")], dim=0).to(DEVICE)
    W_qkv, S_qkv = pack_w8_g128_mma(q_qkv, s_qkv)
    aw.add("mtp.qsa.qkv_w", W_qkv); aw.add("mtp.qsa.qkv_s", S_qkv)
    W_o, S_o = pack_w8_g128_mma(get(f"{mp}.self_attn.o_proj.weight").to(DEVICE), get(f"{mp}.self_attn.o_proj.weight_scale").to(DEVICE))
    aw.add("mtp.qsa.o_w", W_o); aw.add("mtp.qsa.o_s", S_o)
    aw.add("mtp.qsa.q_norm", get(f"{mp}.self_attn.q_norm.weight"))
    aw.add("mtp.qsa.k_norm", get(f"{mp}.self_attn.k_norm.weight"))
    aw.add("mtp.moe.router_w", get(f"{mp}.mlp.gate.weight"))
    aw.add("mtp.moe.sh_gate_w", get(f"{mp}.mlp.shared_expert_gate.weight"))
    q_sgu = torch.cat([get(f"{mp}.mlp.shared_expert.gate_proj.weight"), get(f"{mp}.mlp.shared_expert.up_proj.weight")], dim=0).to(DEVICE)
    s_sgu = torch.cat([get(f"{mp}.mlp.shared_expert.gate_proj.weight_scale"), get(f"{mp}.mlp.shared_expert.up_proj.weight_scale")], dim=0).to(DEVICE)
    W_sgu, S_sgu = pack_w8_g128_mma(q_sgu, s_sgu)
    aw.add("mtp.moe.sh_gu_w", W_sgu); aw.add("mtp.moe.sh_gu_s", S_sgu)
    W_sd, S_sd = pack_w8_g128_mma(get(f"{mp}.mlp.shared_expert.down_proj.weight").to(DEVICE), get(f"{mp}.mlp.shared_expert.down_proj.weight_scale").to(DEVICE))
    aw.add("mtp.moe.sh_d_w", W_sd); aw.add("mtp.moe.sh_d_s", S_sd)
    ep = f"{mp}.mlp.experts"
    gw = torch.stack([get(f"{ep}.{e}.gate_proj.weight") for e in range(256)], dim=0).to(DEVICE)
    gs = torch.stack([get(f"{ep}.{e}.gate_proj.weight_scale") for e in range(256)], dim=0).to(DEVICE)
    uw = torch.stack([get(f"{ep}.{e}.up_proj.weight") for e in range(256)], dim=0).to(DEVICE)
    us = torch.stack([get(f"{ep}.{e}.up_proj.weight_scale") for e in range(256)], dim=0).to(DEVICE)
    W13, S13 = pack_nvfp4_mma(torch.cat([gw, uw], dim=1), torch.cat([gs, us], dim=1))
    s2_g = torch.stack([get(f"{ep}.{e}.gate_proj.weight_scale_2").float().reshape(()) for e in range(256)])
    s2_u = torch.stack([get(f"{ep}.{e}.up_proj.weight_scale_2").float().reshape(()) for e in range(256)])
    aw.add("mtp.moe.w13_w", W13); aw.add("mtp.moe.w13_s", S13); aw.add("mtp.moe.w13_s2g", s2_g); aw.add("mtp.moe.w13_s2u", s2_u)
    dw = torch.stack([get(f"{ep}.{e}.down_proj.weight") for e in range(256)], dim=0).to(DEVICE)
    ds = torch.stack([get(f"{ep}.{e}.down_proj.weight_scale") for e in range(256)], dim=0).to(DEVICE)
    W2, S2 = pack_nvfp4_mma(dw, ds)
    s2_d = torch.stack([get(f"{ep}.{e}.down_proj.weight_scale_2").float().reshape(()) for e in range(256)])
    aw.add("mtp.moe.w2_w", W2); aw.add("mtp.moe.w2_s", S2); aw.add("mtp.moe.w2_s2", s2_d)
    del gw, gs, uw, us, W13, S13, dw, ds, W2, S2

    # 6. Pack DFlash2 Drafter (quantize 5 layers + fc to W8_G128 for 2x faster draft!)
    print(f"Packing DFlash2 drafter (W8_G128) ({time.time()-t0:.1f}s)...")
    q_fc, s_fc = quant_bf16_to_w8_g128(df_sf.get_tensor("fc.weight").to(DEVICE))
    W_fc, S_fc = pack_w8_g128_mma(q_fc, s_fc)
    aw.add("df.fc_w", W_fc); aw.add("df.fc_s", S_fc)
    aw.add("df.hidden_norm", df_sf.get_tensor("hidden_norm.weight"))
    aw.add("df.norm", df_sf.get_tensor("norm.weight"))
    aw.add("df.sel_proj", df_sf.get_tensor("candidate_selector.hidden_projection.weight"))
    # Keep predecessor/successor codebooks in separate host/GPU file or arena: 254 MB total
    aw.add("df.sel_pred", df_sf.get_tensor("candidate_selector.predecessor_codebook"))
    aw.add("df.sel_succ", df_sf.get_tensor("candidate_selector.successor_codebook"))
    for dl in range(5):
        dp = f"layers.{dl}"
        op = f"df.L{dl}"
        aw.add(f"{op}.in_norm", df_sf.get_tensor(f"{dp}.input_layernorm.weight"))
        aw.add(f"{op}.post_norm", df_sf.get_tensor(f"{dp}.post_attention_layernorm.weight"))
        aw.add(f"{op}.q_norm", df_sf.get_tensor(f"{dp}.self_attn.q_norm.weight"))
        aw.add(f"{op}.k_norm", df_sf.get_tensor(f"{dp}.self_attn.k_norm.weight"))
        aw.add(f"{op}.attn_conv_base", df_sf.get_tensor(f"{dp}.attention_conv.base_kernel"))
        q_ac, s_ac = quant_bf16_to_w8_g128(df_sf.get_tensor(f"{dp}.attention_conv.kernel_projection.weight").to(DEVICE))
        W_ac, S_ac = pack_w8_g128_mma(q_ac, s_ac)
        aw.add(f"{op}.attn_conv_w", W_ac); aw.add(f"{op}.attn_conv_s", S_ac)
        aw.add(f"{op}.mlp_conv_base", df_sf.get_tensor(f"{dp}.mlp_conv.base_kernel"))
        q_mc, s_mc = quant_bf16_to_w8_g128(df_sf.get_tensor(f"{dp}.mlp_conv.kernel_projection.weight").to(DEVICE))
        W_mc, S_mc = pack_w8_g128_mma(q_mc, s_mc)
        aw.add(f"{op}.mlp_conv_w", W_mc); aw.add(f"{op}.mlp_conv_s", S_mc)
        qkv = torch.cat([
            df_sf.get_tensor(f"{dp}.self_attn.q_proj.weight"),
            df_sf.get_tensor(f"{dp}.self_attn.k_proj.weight"),
            df_sf.get_tensor(f"{dp}.self_attn.v_proj.weight"),
        ], dim=0).to(DEVICE)  # [2560, 2048]
        qq, sq = quant_bf16_to_w8_g128(qkv)
        Wq, Sq = pack_w8_g128_mma(qq, sq)
        aw.add(f"{op}.qkv_w", Wq); aw.add(f"{op}.qkv_s", Sq)
        qo, so = quant_bf16_to_w8_g128(df_sf.get_tensor(f"{dp}.self_attn.o_proj.weight").to(DEVICE))
        Wo, So = pack_w8_g128_mma(qo, so)
        aw.add(f"{op}.o_w", Wo); aw.add(f"{op}.o_s", So)
        gu = torch.cat([
            df_sf.get_tensor(f"{dp}.mlp.gate_proj.weight"),
            df_sf.get_tensor(f"{dp}.mlp.up_proj.weight"),
        ], dim=0).to(DEVICE)  # [12288, 2048]
        qgu, sgu = quant_bf16_to_w8_g128(gu)
        Wgu, Sgu = pack_w8_g128_mma(qgu, sgu)
        aw.add(f"{op}.gu_w", Wgu); aw.add(f"{op}.gu_s", Sgu)
        qd, sd = quant_bf16_to_w8_g128(df_sf.get_tensor(f"{dp}.mlp.down_proj.weight").to(DEVICE))
        Wd, Sd = pack_w8_g128_mma(qd, sd)
        aw.add(f"{op}.d_w", Wd); aw.add(f"{op}.d_s", Sd)


def main():
    ap = argparse.ArgumentParser(description="Pack the Qwen4-35B-A3B checkpoint into the SM86 arena.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--self-test", action="store_true", help="round-trip tests only")
    g.add_argument("--check-hashes", action="store_true", help="re-hash arena and checkpoint; exit 1 on a mismatch")
    g.add_argument("--record-hashes", action="store_true", help="add hashes to the manifest of an existing arena")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.check_hashes:
        raise SystemExit(1 if check_hashes() else 0)
    elif args.record_hashes:
        record_hashes()
    else:
        pack()


if __name__ == "__main__":
    main()
