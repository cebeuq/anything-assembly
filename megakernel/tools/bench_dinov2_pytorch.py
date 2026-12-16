#!/usr/bin/env python3
"""Apples-to-apples PyTorch Eager FP16 + torch.compile (reduce-overhead & max-autotune) FP16
benchmark of Meta DINOv2-ViT-B/14 (vit_base_patch14_reg4_dinov2.lvd142m, 518x518, B=1 & B=8)
on the exact same RTX 3060 GPU 2 as aasm-vit v1."""

import argparse
import statistics
import time
import timm
import torch


def bench_fn(fn, warmup: int, runs: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ms = []
    for _ in range(runs):
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        ms.append(ev0.elapsed_time(ev1))
    return statistics.median(ms)


class _ForwardFeaturesModule(torch.nn.Module):
    """Wraps timm's forward_features() as forward() so torch.compile actually compiles it.

    Calling m_comp.forward_features(x) on torch.compile(m) forwards directly to the
    uncompiled module in PyTorch's OptimizedModule, bypassing Dynamo compilation.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_features(x)


class _TransformerBodyModule(torch.nn.Module):
    """Runs the 12 transformer blocks + final norm on pre-embedded tokens [B, 1374, 768]."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.blocks = model.blocks
        self.norm = model.norm

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.blocks(tokens))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--include-body-only", action="store_true", help="Also time post-patch_embed body only")
    args = ap.parse_args()

    print(f"[pytorch-vit] GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    m = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, dynamic_img_size=True).eval().half().cuda()
    feat_mod = _ForwardFeaturesModule(m).eval()
    body_mod = _TransformerBodyModule(m).eval()

    gflops_per_img = 304.2
    for b_str in args.batches.split(","):
        B = int(b_str.strip())
        x = torch.randn(B, 3, 518, 518, device="cuda", dtype=torch.float16)
        runs = args.runs if B == 1 else max(25, args.runs // 2)
        warmup = args.warmup if B == 1 else max(10, args.warmup // 2)

        with torch.inference_mode():
            med_eager = bench_fn(lambda: feat_mod(x), warmup, runs)
            print(f"  PyTorch Eager FP16 (SDPA+cuBLAS) B={B}: {med_eager:.3f} ms/batch ({med_eager/B:.3f} ms/img) | {B*1000.0/med_eager:.2f} img/s | {gflops_per_img*B/med_eager:.2f} TFLOPS")

            # CUDA-Graphed Eager FP16 (gives PyTorch full CUDA Graph parity with aasm-vit!)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = feat_mod(x)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _out_g = feat_mod(x)
            med_cg = bench_fn(lambda: g.replay(), warmup, runs)
            print(f"  PyTorch Eager+CUDAGraph FP16     B={B}: {med_cg:.3f} ms/batch ({med_cg/B:.3f} ms/img) | {B*1000.0/med_cg:.2f} img/s | {gflops_per_img*B/med_cg:.2f} TFLOPS")

            # Genuinely compiled torch.compile(mode="max-autotune") on forward_features wrapper
            try:
                torch._dynamo.reset()
                m_comp = torch.compile(feat_mod, mode="max-autotune")
                for _ in range(3):
                    _ = m_comp(x)
                torch.cuda.synchronize()
                compiled_frames = int(torch._dynamo.utils.counters["frames"].get("ok", 0))
                if compiled_frames <= 0:
                    raise RuntimeError(f"Dynamo compiled 0 frames (counters={dict(torch._dynamo.utils.counters['frames'])})")
                med_tc = bench_fn(lambda: m_comp(x), warmup, runs)
                print(
                    f"  torch.compile(max-autotune) FP16 B={B}: {med_tc:.3f} ms/batch ({med_tc/B:.3f} ms/img) | "
                    f"{B*1000.0/med_tc:.2f} img/s | {gflops_per_img*B/med_tc:.2f} TFLOPS | dynamo_frames={compiled_frames}"
                )
            except Exception as exc:
                print(f"  torch.compile(max-autotune) B={B} FAILED: {exc}")

            if args.include_body_only:
                toks = m._pos_embed(m.patch_embed(x))
                toks = m.patch_drop(toks)
                toks = m.norm_pre(toks)
                med_body = bench_fn(lambda: body_mod(toks), warmup, runs)
                print(f"  PyTorch Body-Only (post-patch)   B={B}: {med_body:.3f} ms/batch ({med_body/B:.3f} ms/img) | {B*1000.0/med_body:.2f} img/s")


if __name__ == "__main__":
    main()
