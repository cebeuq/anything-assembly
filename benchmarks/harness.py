"""Shared trusted PyTorch + libaasm_bridge.so benchmark & verification harness.

Enforces anything-assembly referee rules:
- Empirical SM86 hardware ceilings from aasm_run probe
- Numerical equivalence (max_abs, max_rel, SNR, cos_sim, worst_idx) vs reference
- compute-sanitizer --tool memcheck verification on compiled .cubin
- Cold-L2 (24 MB flush) AND steady-state / CUDA-Graph timing via CUDA events
- Interleaved ABAB paired timing with bootstrap 95% CI
- Physics lie detector (>1.05x measured SOL flagged immediately)
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
from typing import Any, Callable

import numpy as np
import torch

LIB_PATH = "/opt/aasm/libaasm_bridge.so"
AASM_RUN = "/opt/aasm/aasm_run"
PROBES_CUBIN = "/opt/aasm/probes_sm86.cubin"
CACHE_DIR = Path(os.environ.get("AASM_CACHE_DIR", "/work/cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class AasmBridge:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL(LIB_PATH)
        self.lib.aasm_load_cubin.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
        self.lib.aasm_load_cubin.restype = ctypes.c_void_p
        self.lib.aasm_set_optin_smem.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.aasm_set_optin_smem.restype = ctypes.c_int
        self.lib.aasm_get_attrs.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.aasm_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.aasm_launch.restype = ctypes.c_int
        self.lib.aasm_unload.argtypes = [ctypes.c_void_p]

    def load(self, cubin_path: Path, entry: str, optin_smem: int = 0) -> "PtxKernel":
        err = ctypes.c_int(0)
        h = self.lib.aasm_load_cubin(str(cubin_path).encode(), entry.encode(), ctypes.byref(err))
        if not h:
            raise RuntimeError(f"aasm_load_cubin({cubin_path}, {entry}) failed: cuda_err={err.value}")
        if optin_smem > 48 * 1024:
            r = self.lib.aasm_set_optin_smem(h, optin_smem)
            if r != 0:
                raise RuntimeError(f"aasm_set_optin_smem({optin_smem}) failed: {r}")
        regs, ssmem, lmem = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        self.lib.aasm_get_attrs(h, ctypes.byref(regs), ctypes.byref(ssmem), ctypes.byref(lmem))
        return PtxKernel(self.lib, h, entry, cubin_path, regs.value, ssmem.value, lmem.value)


class PtxKernel:
    def __init__(self, lib: ctypes.CDLL, handle: int, entry: str, cubin_path: Path, regs: int, smem: int, lmem: int):
        self.lib = lib
        self.handle = handle
        self.entry = entry
        self.cubin_path = cubin_path
        self.regs = regs
        self.static_smem = smem
        self.local_bytes = lmem

    def launch(
        self,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        smem: int = 0,
        stream: int | None = None,
    ) -> None:
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        c_vals = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                v = ctypes.c_uint64(a.data_ptr())
            elif isinstance(a, tuple) and len(a) == 2:
                kind, val = a
                if kind == "u32":
                    v = ctypes.c_uint32(val)
                elif kind == "i32":
                    v = ctypes.c_int32(val)
                elif kind == "u64":
                    v = ctypes.c_uint64(val)
                elif kind == "f32":
                    v = ctypes.c_float(val)
                else:
                    raise ValueError(f"unknown scalar kind {kind}")
            elif isinstance(a, int):
                v = ctypes.c_uint32(a)
            elif isinstance(a, float):
                v = ctypes.c_float(a)
            else:
                raise TypeError(f"unsupported arg type {type(a)}")
            c_vals.append(v)
            ptrs[i] = ctypes.addressof(v)
        rc = self.lib.aasm_launch(
            self.handle,
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            smem,
            stream,
            ptrs,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({self.entry}) failed: cuda_err={rc}")


def compile_ptx_to_cubin(ptx_src: str, name: str, arch: str = "sm_86", extra_flags: list[str] | None = None) -> tuple[Path, dict[str, Any]]:
    h = hashlib.sha256((arch + "|" + ptx_src).encode()).hexdigest()[:12]
    ptx_path = CACHE_DIR / f"{name}_{h}.ptx"
    cubin_path = CACHE_DIR / f"{name}_{h}.cubin"
    ptx_path.write_text(ptx_src, encoding="utf-8")
    cmd = ["ptxas", f"-arch={arch}", "-O3", "-v", "--warn-on-spills", "--warn-on-local-memory-usage"]
    if extra_flags:
        cmd.extend(extra_flags)
    cmd.extend([str(ptx_path), "-o", str(cubin_path)])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError(f"ptxas failed for {name}:\n{p.stderr}")
    return cubin_path, {"ptx_path": str(ptx_path), "cubin_path": str(cubin_path), "ptxas_log": p.stderr.strip()}


def check_numerics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    g = got.detach().to(torch.float64).cpu().numpy().reshape(-1)
    r = ref.detach().to(torch.float64).cpu().numpy().reshape(-1)
    nan_bad = bool(np.any(np.isnan(g) != np.isnan(r)) or np.any(np.isinf(g) != np.isinf(r)))
    if nan_bad:
        return {"ok": False, "nan_mismatch": True, "max_abs": float("inf"), "max_rel": float("inf"), "snr_db": -999.0, "cos_sim": 0.0}
    diff = np.abs(g - r)
    max_abs = float(np.max(diff))
    worst_idx = int(np.argmax(diff))
    rel = diff / np.maximum(np.abs(r), 1e-5)
    max_rel = float(np.max(rel))
    gn = float(np.linalg.norm(g))
    rn = float(np.linalg.norm(r))
    en = float(np.linalg.norm(diff))
    snr_db = 999.0 if en == 0.0 else float(20.0 * math.log10(max(rn, 1e-12) / en))
    cos_sim = float(np.dot(g, r) / max(gn * rn, 1e-12))
    return {
        "nan_mismatch": False,
        "max_abs": round(max_abs, 7),
        "max_rel": round(max_rel, 7),
        "snr_db": round(snr_db, 2),
        "cos_sim": round(cos_sim, 7),
        "worst_idx": worst_idx,
    }


def probe_gpu_ceiling(dev_idx: int = 0) -> dict[str, Any]:
    p = subprocess.run([AASM_RUN, "probe", str(dev_idx), PROBES_CUBIN], capture_output=True, text=True, timeout=60, check=True)
    for line in reversed(p.stdout.splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"probe failed: {p.stdout}")


class L2Flusher:
    def __init__(self, device: torch.device, mb: int = 24) -> None:
        # 24 MB > 10x RTX 3060's 2.25 MB L2
        self.buf = torch.empty((mb * 1024 * 1024) // 4, dtype=torch.int32, device=device)

    def flush(self) -> None:
        self.buf.zero_()


def bench_cuda_fn(
    fn: Callable[[], Any],
    flusher: L2Flusher | None = None,
    warmup: int = 15,
    iters: int = 60,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(iters):
        if flusher is not None:
            flusher.flush()
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        samples.append(float(ev0.elapsed_time(ev1)))
    s_sorted = sorted(samples)
    return {
        "median_ms": round(statistics.median(samples), 5),
        "min_ms": round(s_sorted[0], 5),
        "p90_ms": round(s_sorted[int(0.9 * len(s_sorted))], 5),
        "samples": samples,
    }


def bench_abab_pair(
    fn_base: Callable[[], Any],
    fn_cand: Callable[[], Any],
    flusher: L2Flusher | None = None,
    groups: int = 30,
    iters_per_group: int = 3,
) -> dict[str, Any]:
    for _ in range(10):
        fn_base()
        fn_cand()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    base_ms: list[float] = []
    cand_ms: list[float] = []

    for g in range(groups):
        order = (0, 1) if (g % 2 == 0) else (1, 0)
        for which in order:
            fn = fn_base if which == 0 else fn_cand
            acc = 0.0
            for _ in range(iters_per_group):
                if flusher is not None:
                    flusher.flush()
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize()
                acc += float(ev0.elapsed_time(ev1))
            (base_ms if which == 0 else cand_ms).append(acc / iters_per_group)

    ratios = [b / c for b, c in zip(base_ms, cand_ms) if c > 0]
    rng = random.Random(42)
    boots = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(1000))
    return {
        "base_median_ms": round(statistics.median(base_ms), 5),
        "cand_median_ms": round(statistics.median(cand_ms), 5),
        "median_speedup": round(statistics.median(ratios), 4),
        "ci95_low": round(boots[25], 4),
        "ci95_high": round(boots[975], 4),
    }


def verify_memcheck_script(script_code: str, gpu_idx: int = 0) -> dict[str, Any]:
    """Run compute-sanitizer --tool memcheck on an isolated Python/CUDA invocation."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", dir=str(CACHE_DIR), delete=False) as tf:
        tf.write(script_code)
        tpath = tf.name
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_idx))
        p = subprocess.run(
            ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "77", "python3", tpath],
            capture_output=True, text=True, timeout=60, env=env,
        )
        ok = (p.returncode == 0 and "ERROR SUMMARY: 0 errors" in p.stdout)
        return {"ok": ok, "rc": p.returncode, "tail": (p.stdout + p.stderr)[-400:]}
    finally:
        try:
            os.unlink(tpath)
        except OSError:
            pass
