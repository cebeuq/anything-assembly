"""Host, GPU and physics layer of the aasm worker.

Three jobs, no judging of candidates:

1. Find things on the host: the native runner, CUDA tools (``ptxas``, ``nvdisasm``,
   ``compute-sanitizer``, ``ncu``), GPUs, a cache directory.
2. Measure the GPU: probe its real memory bandwidth and FLOP ceilings, and read
   clock / temperature / power around a benchmark.
3. Speed-of-light (SOL) model: the least time any correct kernel could take,
   ``t_sol = max(dram_bytes / dram_bandwidth, flops / flop_ceiling)``. A result
   faster than 1.05x that bound is flagged for investigation.

There is no default ceiling. If a GPU has not been probed the SOL is ``unknown``
and nothing is claimed about it.
"""

from __future__ import annotations

import contextvars
import ctypes
import functools
import glob
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# Per-GPU probe results ({"measured": {...}, "l2_bytes": ...}), filled by probe_gpu().
HW_PROFILES: dict[str, dict[str, Any]] = {}
_GPU_LOCKS_GUARD = threading.Lock()
GPU_LOCKS: dict[str, threading.RLock] = {}
QUARANTINED_GPUS: set[int] = set()

# Optional allow-list of GPU indices this worker may use, e.g. "0,2".
DEVICES_ENV = "AASM_DEVICES"

# A measurement faster than this multiple of the speed of light is not believed.
LIE_THRESHOLD = 1.05

# Contract flop class -> key of the probed ceiling (TFLOP/s) in a hardware profile.
FLOP_CLASS_KEYS: dict[str, str] = {
    "simt_f32": "simt_f32_tflops",
    "tensor_f16_f32": "tensor_f16_f32_tflops",
    "tensor_f16_f16": "tensor_f16_f16_tflops",
    "tensor_fp8_f32": "tensor_fp8_f32_tflops",
    "tensor_i8_i32": "tensor_i8_i32_tops",
}


# ---- host override -----------------------------------------------------------------------

# A "host" object can stand in for the real machine in the current context (thread /
# task). It provides run_cmd(), find_tool(), run_bin, probes_cubin, cache_dir and
# hw_profiles. The referee's simulated backend and the unit tests use this.
_HOST: contextvars.ContextVar[Any] = contextvars.ContextVar("aasm_host", default=None)


def current_host() -> Any:
    return _HOST.get()


@contextmanager
def use_host(host: Any) -> Iterator[Any]:
    """Route every host interaction in this context through ``host``."""
    token = _HOST.set(host)
    try:
        yield host
    finally:
        _HOST.reset(token)


def _profiles() -> dict[str, dict[str, Any]]:
    host = _HOST.get()
    return host.hw_profiles if host is not None else HW_PROFILES


# ---- processes -------------------------------------------------------------------------


def run_cmd(cmd: list[str], timeout: float = 30.0) -> tuple[int, str, str, float]:
    """Run a command; return ``(exit_code, stdout, stderr, elapsed_ms)``. Never raises."""
    host = _HOST.get()
    if host is not None:
        return host.run_cmd(cmd, timeout)
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr, (time.monotonic() - t0) * 1000.0
    except FileNotFoundError:
        return -127, "", f"executable not found: {cmd[0]}", (time.monotonic() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        return -9, "", f"TIMEOUT after {timeout}s", (time.monotonic() - t0) * 1000.0
    except OSError as exc:
        return -1, "", str(exc), (time.monotonic() - t0) * 1000.0


def parse_last_json(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                pass
    return {"ok": False, "raw_stdout": stdout[-500:]}


def get_gpu_lock(dev_idx: int) -> threading.RLock:
    key = smi_target(dev_idx) or f"unmapped:{dev_idx}"
    with _GPU_LOCKS_GUARD:
        return GPU_LOCKS.setdefault(key, threading.RLock())


# ---- locating tools and the runner -------------------------------------------------------

_PIP_NVCC_DISTS = ("nvidia-cuda-nvcc-cu13", "nvidia-cuda-nvcc-cu12", "nvidia-cuda-nvcc")


def user_bin_dir() -> Path:
    """Where ``aasm worker start`` builds the native runner (``~/.cache/aasm/bin``)."""
    base = os.environ.get("AASM_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or "~/.cache", "aasm")
    return Path(base).expanduser() / "bin"


def _pip_tool(name: str) -> str | None:
    """Find a CUDA tool shipped inside a pip package (``nvidia-cuda-nvcc-cu12`` ships ptxas)."""
    for dist_name in _PIP_NVCC_DISTS:
        try:
            dist = importlib.metadata.distribution(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        for entry in dist.files or []:
            if entry.name == name and "bin" in entry.parts:
                path = Path(str(dist.locate_file(entry)))
                if path.is_file():
                    if not os.access(path, os.X_OK):
                        try:
                            path.chmod(path.stat().st_mode | 0o111)
                        except OSError:
                            continue
                    return str(path)
    return None


def _tool_dirs() -> list[str]:
    dirs: list[str] = []
    for var in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
        if os.environ.get(var):
            dirs.append(os.path.join(os.environ[var], "bin"))
    dirs.append("/usr/local/cuda/bin")
    dirs.extend(sorted(glob.glob("/usr/local/cuda-*/bin"), reverse=True))
    dirs.append("/opt/cuda/bin")
    dirs.append("/usr/local/cuda/extras/compute-sanitizer")
    dirs.extend(sorted(glob.glob("/usr/local/cuda-*/extras/compute-sanitizer"), reverse=True))
    dirs.extend(sorted(glob.glob("/opt/nvidia/nsight-compute/*"), reverse=True))
    return dirs


@functools.lru_cache(maxsize=None)
def _find_tool_cached(name: str, path_env: str, override: str) -> str | None:
    if override:
        return override if os.path.isfile(override) else None
    found = shutil.which(name)
    if found:
        return found
    for directory in _tool_dirs():
        cand = os.path.join(directory, name)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return _pip_tool(name)


def find_tool(name: str) -> str | None:
    """Absolute path of a CUDA tool, or None.

    Search order: ``AASM_<NAME>_BIN``, ``PATH``, the usual CUDA toolkit folders,
    then pip-installed NVIDIA packages.
    """
    host = _HOST.get()
    if host is not None:
        return host.find_tool(name)
    override = os.environ.get("AASM_" + name.upper().replace("-", "_") + "_BIN", "")
    return _find_tool_cached(name, os.environ.get("PATH", ""), override)


def forget_tools() -> None:
    _find_tool_cached.cache_clear()


def _resolve_run_bin() -> Path:
    host = _HOST.get()
    if host is not None:
        return Path(host.run_bin)
    env_val = os.environ.get("AASM_RUN_BIN")
    if env_val:
        return Path(env_val)
    which_val = shutil.which("aasm_run")
    if which_val:
        return Path(which_val)
    for cand in (
        Path(__file__).resolve().parents[3] / "runner" / "aasm_run",
        user_bin_dir() / "aasm_run",
    ):
        if cand.exists():
            return cand
    return Path("/opt/aasm/aasm_run")


def _resolve_probes_ptx(run_bin: Path | None = None) -> Path | None:
    rb = run_bin or _resolve_run_bin()
    for cand in (
        rb.parent / "probes.ptx",
        rb.parent / "runner" / "probes.ptx",
        Path(__file__).resolve().parents[1] / "runner" / "probes.ptx",
        Path(__file__).resolve().parents[3] / "runner" / "probes.ptx",
        Path("/opt/aasm/runner/probes.ptx"),
    ):
        if cand.exists():
            return cand
    return None


def _ptx_version_for_arch(arch: str) -> str:
    a = arch.strip().lower()
    if a.startswith("sm_100") or a.startswith("sm_101") or a.startswith("sm_120"):
        return "8.7"
    if a.startswith("sm_90") or a.startswith("sm_89"):
        return "8.4"
    return "8.0"


def detect_device_arch(dev_idx: int | None = None) -> str:
    """Detect the SM target (e.g. sm_86, sm_89, sm_90, sm_100, sm_120) for a live GPU."""
    env_arch = os.environ.get("AASM_CUDA_ARCH")
    target = smi_target(dev_idx if dev_idx is not None else resolve_default_device())
    for gpu in discover_gpus(timeout=5.0):
        if target and _uuid(gpu["uuid"]) == target:
            cc = str(gpu.get("compute_cap") or "").strip()
            if re.fullmatch(r"[0-9]+[.][0-9]+", cc):
                return "sm_" + cc.replace(".", "")
    return env_arch or "sm_86"


def resolve_target_arch(requested: str | None = None, dev_idx: int | None = None) -> str:
    if requested and requested.strip().lower() != "auto":
        return requested.strip().lower()
    return detect_device_arch(dev_idx)


_FP8_PROBE_SNIPPET = """
// Optional FP8 E4M3 -> FP32 Tensor Core probe (131,072 FLOPs/iter/warp on SM89+)
.visible .entry probe_mma_fp8_f32(
    .param .u64 sink_ptr,
    .param .u32 iters
) {
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .b32 %a<4>, %b<8>;
    .reg .f32 %c<16>;
    .reg .u64 %rd<2>;
    ld.param.u64 %rd0, [sink_ptr];
    ld.param.u32 %r0, [iters];
    mov.u32 %r1, 0;
    mov.u32 %r4, %tid.x; and.b32 %r4, %r4, 0x07070707;
    or.b32 %a0, %r4, 0x38383838; xor.b32 %a1, %a0, 0x01020304;
    xor.b32 %a2, %a0, 0x04030201; xor.b32 %a3, %a0, 0x02040103;
    or.b32 %b0, %r4, 0x30303030; xor.b32 %b1, %b0, 0x01010101;
    xor.b32 %b2, %b0, 0x02020202; xor.b32 %b3, %b0, 0x03030303;
    xor.b32 %b4, %b0, 0x04040404; xor.b32 %b5, %b0, 0x05050505;
    xor.b32 %b6, %b0, 0x06060606; xor.b32 %b7, %b0, 0x07070707;
    cvt.rn.f32.u32 %c0, %r4; mov.f32 %c1, 0f00000000; mov.f32 %c2, 0f00000000; mov.f32 %c3, 0f00000000;
    add.f32 %c4, %c0, 0f3F800000; mov.f32 %c5, 0f00000000; mov.f32 %c6, 0f00000000; mov.f32 %c7, 0f00000000;
    add.f32 %c8, %c4, 0f3F800000; mov.f32 %c9, 0f00000000; mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;
    add.f32 %c12, %c8, 0f3F800000; mov.f32 %c13, 0f00000000; mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;
LOOP_FP8:
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra DONE_FP8;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c4,%c5,%c6,%c7}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%c4,%c5,%c6,%c7};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c8,%c9,%c10,%c11}, {%a0,%a1,%a2,%a3}, {%b4,%b5}, {%c8,%c9,%c10,%c11};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c12,%c13,%c14,%c15}, {%a0,%a1,%a2,%a3}, {%b6,%b7}, {%c12,%c13,%c14,%c15};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c4,%c5,%c6,%c7}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%c4,%c5,%c6,%c7};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c8,%c9,%c10,%c11}, {%a0,%a1,%a2,%a3}, {%b4,%b5}, {%c8,%c9,%c10,%c11};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c12,%c13,%c14,%c15}, {%a0,%a1,%a2,%a3}, {%b6,%b7}, {%c12,%c13,%c14,%c15};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c4,%c5,%c6,%c7}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%c4,%c5,%c6,%c7};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c8,%c9,%c10,%c11}, {%a0,%a1,%a2,%a3}, {%b4,%b5}, {%c8,%c9,%c10,%c11};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c12,%c13,%c14,%c15}, {%a0,%a1,%a2,%a3}, {%b6,%b7}, {%c12,%c13,%c14,%c15};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c4,%c5,%c6,%c7}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%c4,%c5,%c6,%c7};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c8,%c9,%c10,%c11}, {%a0,%a1,%a2,%a3}, {%b4,%b5}, {%c8,%c9,%c10,%c11};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%c12,%c13,%c14,%c15}, {%a0,%a1,%a2,%a3}, {%b6,%b7}, {%c12,%c13,%c14,%c15};
    add.u32 %r1, %r1, 1;
    bra LOOP_FP8;
DONE_FP8:
    add.f32 %c0, %c0, %c1; add.f32 %c2, %c2, %c3; add.f32 %c0, %c0, %c2;
    add.f32 %c4, %c4, %c5; add.f32 %c6, %c6, %c7; add.f32 %c4, %c4, %c6;
    add.f32 %c8, %c8, %c9; add.f32 %c10, %c10, %c11; add.f32 %c8, %c8, %c10;
    add.f32 %c12, %c12, %c13; add.f32 %c14, %c14, %c15; add.f32 %c12, %c12, %c14;
    add.f32 %c0, %c0, %c4; add.f32 %c8, %c8, %c12; add.f32 %c0, %c0, %c8;
    mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x; or.b32 %r2, %r2, %r3;
    setp.eq.u32 %p1, %r2, 0;
    @%p1 st.global.f32 [%rd0], %c0;
    ret;
}
"""


def _compile_probes(probes_ptx: Path, arch: str, ptxas: str) -> Path:
    """Assemble ``probes.ptx`` for ``arch``. The file name carries the hash of the exact source, so an edited
    ``probes.ptx`` can never be answered with an older cubin."""
    src = probes_ptx.read_text(encoding="utf-8")
    src = src.replace(".version 8.0", f".version {_ptx_version_for_arch(arch)}", 1).replace(".target sm_86", f".target {arch}", 1)
    if arch in {"sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_120", "sm_120a"}:
        src += "\n" + _FP8_PROBE_SNIPPET
    cache = _resolve_cache_dir()
    cubin = cache / f"probes_{arch}_{hashlib.sha256(src.encode('utf-8')).hexdigest()[:16]}.cubin"
    if cubin.exists():
        return cubin
    with tempfile.TemporaryDirectory(dir=cache, prefix="probes_") as td:  # same filesystem, so the rename is atomic
        ptx, built = Path(td) / "probes.ptx", Path(td) / "probes.cubin"
        ptx.write_text(src, encoding="utf-8")
        rc, out, err, _ = run_cmd([ptxas, f"-arch={arch}", "-O3", str(ptx), "-o", str(built)], timeout=30.0)
        if rc != 0 or not built.exists():
            raise RuntimeError(f"probe_assembly_failed: {(err or out)[-500:]}")
        os.replace(built, cubin)
    return cubin


def _resolve_probes_cubin(run_bin: Path | None = None, dev_idx: int | None = None) -> Path:
    """``AASM_PROBES_CUBIN``, else a cubin of the current ``probes.ptx``, else (no source) a prebuilt one."""
    host = _HOST.get()
    if host is not None:
        return Path(host.probes_cubin)
    env_val = os.environ.get("AASM_PROBES_CUBIN")
    if env_val:
        if not Path(env_val).is_file():
            raise FileNotFoundError(env_val)
        return Path(env_val)
    arch = detect_device_arch(dev_idx)
    rb = run_bin or _resolve_run_bin()
    probes_ptx, ptxas = _resolve_probes_ptx(rb), find_tool("ptxas")
    if probes_ptx is not None:
        if not ptxas:
            raise RuntimeError("probe_assembly_failed: ptxas unavailable")
        return _compile_probes(probes_ptx, arch, ptxas)
    for cand in (rb.parent / f"probes_{arch}.cubin", Path(f"/opt/aasm/probes_{arch}.cubin")):
        if cand.exists():
            return cand
    sibling = rb.parent / "probes_sm86.cubin"
    if sibling.exists():
        return sibling
    return Path("/opt/aasm/probes_sm86.cubin")


def _resolve_cache_dir() -> Path:
    host = _HOST.get()
    if host is not None:
        return Path(host.cache_dir)
    env_val = os.environ.get("AASM_CACHE_DIR")
    if env_val:
        p = Path(env_val)
    else:
        p = Path(tempfile.gettempdir()) / "aasm-worker-cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---- GPU discovery -----------------------------------------------------------------------


def allowed_devices() -> set[int] | None:
    """GPU indices this worker is limited to (``AASM_DEVICES``), or None for all."""
    raw = os.environ.get(DEVICES_ENV, "").strip()
    if not raw or _HOST.get() is not None:
        return None
    return {int(x) for x in raw.split(",") if x.strip()}


def _check_allowed(dev_idx: int) -> int:
    allowed = allowed_devices()
    if allowed is not None and dev_idx not in allowed:
        raise ValueError(f"GPU {dev_idx} is not enabled on this worker ({DEVICES_ENV}={sorted(allowed)})")
    return dev_idx


def discover_gpus(timeout: float = 5.0) -> list[dict[str, Any]]:
    """Dynamically discover NVIDIA GPUs via nvidia-smi, falling back gracefully to []."""
    rc, out, _, _ = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,compute_cap,memory.total",
            "--format=csv,noheader,nounits",
        ],
        timeout=timeout,
    )
    if rc != 0 or not out.strip():
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        mem_mb: int | None = None
        if len(parts) >= 5:
            try:
                mem_mb = int(float(parts[4]))
            except ValueError:
                mem_mb = None
        gpus.append({
            "index": idx,
            "uuid": parts[1],
            "name": parts[2],
            "compute_cap": parts[3] if len(parts) >= 4 else None,
            "memory_mb": mem_mb,
        })
    allowed = allowed_devices()
    # Apply the worker allow-list to CUDA ordinals, even under CUDA_VISIBLE_DEVICES.
    by_uuid = {_uuid(g["uuid"]): g for g in gpus}
    mapped = [(idx, smi_target(idx)) for idx in range(len(gpus)) if allowed is None or idx in allowed]
    return [dict(by_uuid[target], index=idx) for idx, target in mapped if target and target in by_uuid]


def discover_gpu_indices(exclude_quarantined: bool = False) -> list[int]:
    indices = [g["index"] for g in discover_gpus()]
    if exclude_quarantined:
        indices = [i for i in indices if i not in QUARANTINED_GPUS]
    return indices


def resolve_device_list(requested: Any = None, exclude_quarantined: bool = False) -> list[int]:
    """Resolve an explicit device list or auto-discover all visible GPUs."""
    if requested is None or requested == "auto" or requested == []:
        return discover_gpu_indices(exclude_quarantined=exclude_quarantined)
    if isinstance(requested, str):
        devs = [int(x.strip()) for x in requested.split(",") if x.strip()]
    else:
        devs = [int(x) for x in requested]
    devs = [_check_allowed(d) for d in devs]
    if exclude_quarantined:
        devs = [d for d in devs if d not in QUARANTINED_GPUS]
    return devs


def resolve_default_device(requested: Any = None) -> int:
    if requested is not None and requested != "auto":
        return _check_allowed(int(requested))
    discovered = discover_gpu_indices(exclude_quarantined=True)
    return discovered[0] if discovered else 0


def gpu_identity(dev_idx: int) -> dict[str, Any]:
    """UUID, name, driver version and compute capability of one GPU (None when unknown)."""
    ident: dict[str, Any] = {"index": dev_idx, "uuid": None, "name": None, "driver": None, "compute_cap": None}
    target = smi_target(dev_idx)
    rc, out, _, _ = run_cmd(
        ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,compute_cap", "--format=csv,noheader,nounits"],
        timeout=5.0,
    )
    if rc != 0:
        return ident
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and target and target == _uuid(parts[1]):
            ident.update(uuid=target, name=parts[2], driver=parts[3], compute_cap=parts[4] if len(parts) > 4 else None)
    return ident


def _num(text: str) -> float | None:
    try:
        value = float(text.split()[0])
        return value if math.isfinite(value) else None
    except (ValueError, IndexError):
        return None


# ---- telemetry and power -----------------------------------------------------------------

# Reading -> nvidia-smi field names, newest first. The first name the driver accepts is used.
TELEMETRY_FIELDS: dict[str, tuple[str, ...]] = {
    "clock_mhz": ("clocks.current.sm",),
    "max_clock_mhz": ("clocks.max.sm",),
    "mem_clock_mhz": ("clocks.current.memory",),
    "temp_c": ("temperature.gpu",),
    "power_w": ("power.draw",),
    "power_instant_w": ("power.draw.instant",),
    "power_limit_w": ("power.limit",),
    "enforced_power_limit_w": ("enforced.power.limit",),
    "default_power_limit_w": ("power.default_limit",),
    "util_pct": ("utilization.gpu",),
    "event_reasons": ("clocks_event_reasons.active", "clocks_throttle_reasons.active"),
}
EVENT_BITS = {"power_capped": 0x4, "hw_slowdown": 0x8, "sw_thermal": 0x20, "hw_thermal": 0x40, "power_brake": 0x80}
POWER_TOLERANCE_W = 0.5
MAX_SAMPLE_GAP_S = 0.1  # five nominal 20 ms sampling periods
MAX_SOAK_MS = 60_000
_BAD_FIELD = re.compile(r'Field "([^"]+)" is not a valid field')
_FIELD_CACHE: dict[str, dict[str, str]] = {}


def _uuid(value: Any) -> str:
    raw = str(value).lower().removeprefix("gpu-").replace("-", "")
    if not re.fullmatch("[0-9a-f]{32}", raw) or not int(raw, 16):
        return ""
    return f"GPU-{raw[:8]}-{raw[8:12]}-{raw[12:16]}-{raw[16:20]}-{raw[20:]}"


@functools.lru_cache(maxsize=1)
def _cuda_driver() -> Any:
    lib = ctypes.CDLL("libcuda.so.1")
    if lib.cuInit(0):
        raise OSError("cuInit failed")
    return lib


def cuda_uuid(dev_idx: int) -> str | None:
    """Resolve a CUDA ordinal without probing, sampling or assuming PCI order."""
    host = _HOST.get()
    if host is not None:
        resolve = getattr(host, "cuda_uuid", None)
        return resolve(dev_idx) if resolve else None
    try:
        lib = _cuda_driver()
        dev, raw = ctypes.c_int(), ctypes.create_string_buffer(16)
        if lib.cuDeviceGet(ctypes.byref(dev), dev_idx) or lib.cuDeviceGetUuid_v2(ctypes.byref(raw), dev):
            return None
        return raw.raw.hex()
    except (OSError, AttributeError):
        return None


def smi_target(dev_idx: int) -> str:
    """An unresolved CUDA device has no safe nvidia-smi target."""
    return _uuid(cuda_uuid(dev_idx))


def _smi_query(target: str, fields: list[str]) -> list[str]:
    return ["nvidia-smi", "-i", target, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]


def telemetry_fields(target: str) -> dict[str, str]:
    """The field names this driver accepts: ask, and replace or drop each one it rejects."""
    if not target:
        return {}
    cached = _FIELD_CACHE.get(target) if _HOST.get() is None else None
    if cached:
        return cached
    names = {k: list(v) for k, v in TELEMETRY_FIELDS.items()}
    for _ in range(sum(map(len, names.values()))):
        use = {k: v[0] for k, v in names.items() if v}
        rc, out, err, _ = run_cmd(_smi_query(target, list(use.values())), timeout=5.0)
        if rc == 0 and out.strip():
            if _HOST.get() is None:
                _FIELD_CACHE[target] = use
            return use
        bad = _BAD_FIELD.search(out + err)
        key = next((k for k, v in use.items() if bad and v == bad.group(1)), None)
        if key is None:
            return {}
        names[key].pop(0)
    return {}


def _parse_telemetry(use: dict[str, str], line: str) -> dict[str, Any]:
    snap: dict[str, Any] = dict.fromkeys(TELEMETRY_FIELDS)
    for key, text in zip(use, (p.strip() for p in line.split(","))):
        try:
            snap[key] = int(text, 16) if key == "event_reasons" else _num(text)
        except ValueError:
            pass
    return snap


def capture_telemetry(dev_idx: int) -> dict[str, Any]:
    """Clocks, temperature, power and limits of one GPU right now. Missing readings are None."""
    target = smi_target(dev_idx)
    use = telemetry_fields(target)
    rc, out = -1, ""
    if use:
        rc, out, _, _ = run_cmd(_smi_query(target, list(use.values())), timeout=5.0)
    ok = rc == 0 and bool(out.strip())
    snap = {"ok": ok, "device": dev_idx, **_parse_telemetry(use, out.strip().splitlines()[0] if ok else "")}
    clock, max_clock = snap["clock_mhz"], snap["max_clock_mhz"]
    if ok:
        snap["clock_fraction"] = round(clock / max_clock, 4) if clock and max_clock else None
    return snap


def positive(value: Any) -> bool:
    return type(value) in (int, float) and 0 < value < math.inf


def check_power_limit(snap: dict[str, Any], required_w: float | None) -> str | None:
    """Check one enforced limit. Power draw is a separate, optional sensor."""
    enforced = snap.get("enforced_power_limit_w") if isinstance(snap, dict) else None
    if not positive(enforced) or (required_w is not None and not positive(required_w)):
        return "power_limit_unreadable"
    if required_w is not None and enforced > required_w + POWER_TOLERANCE_W:
        return "power_limit_above_required"
    return None


def cap_evidence(before: dict[str, Any], after: dict[str, Any], rows: list[tuple[float, dict[str, Any]]],
                 required_w: float | None, begin: float, end: float,
                 window: tuple[float, float] | None = None) -> dict[str, Any]:
    """Require a sampled interval bracketing the runner, with no blind spots."""
    result: dict[str, Any] = {"coverage_verified": False, "samples": len(rows), "begin_unix": begin, "end_unix": end}
    snapshots = [before, *(snap for _, snap in rows), after]
    for snap in snapshots:
        error = check_power_limit(snap, required_w)
        if error:
            return {**result, "error": "power_limit_raised_during_run" if error == "power_limit_above_required" else error}
    seen = [snap["enforced_power_limit_w"] for snap in snapshots]
    result.update(enforced_w=seen[0], enforced_min_w=min(seen), enforced_max_w=max(seen))
    times = [stamp for stamp, _ in rows]
    if (len(times) < 2 or not all(positive(t) for t in (begin, end, *times))
            or not times[0] <= begin < end <= times[-1]):
        return {**result, "error": "power_limit_coverage_missing"}
    start, finish = window or (begin, end)
    inside = sum(start <= t <= finish for t in times)
    if not inside or not begin <= start < finish <= end:
        return {**result, "error": "power_limit_coverage_missing"}
    result["inside_samples"] = inside
    gaps = [b - a for a, b in zip(times, times[1:])]
    result.update(max_gap_ms=round(1000 * max(gaps), 3), first_unix=times[0], last_unix=times[-1])
    if min(gaps) <= 0 or result["max_gap_ms"] > MAX_SAMPLE_GAP_S * 1000:
        return {**result, "error": "power_limit_coverage_gap"}
    return {**result, "coverage_verified": True}


def _write_limit(dev_idx: int, target: str, watts: float) -> str | None:
    if not target or smi_target(dev_idx) != target or _uuid(gpu_identity(dev_idx)["uuid"]) != target:
        return "power_device_unmapped"
    rc, out, err, _ = run_cmd(["nvidia-smi", "-i", target, "-pl", str(watts)], timeout=15.0)
    if rc != 0:
        text = (out + err).strip()
        code = "power_limit_permission_denied" if "permission" in text.lower() else "power_limit_rejected"
        return f"{code}: {text[-200:]}"
    return None


def set_power_limit(dev_idx: int, watts: float) -> str | None:
    """Set an at-most-default limit and verify enforcement."""
    target = smi_target(dev_idx)
    if not target:
        return "power_device_unmapped"
    before = capture_telemetry(dev_idx)
    default = before.get("default_power_limit_w")
    if not all(positive(v) for v in (default, watts, before.get("power_limit_w"))):
        return "power_limit_unreadable"
    if watts > default + POWER_TOLERANCE_W:
        return f"power_limit_above_default: {watts:g} W asked, default is {default:g} W"
    error = _write_limit(dev_idx, target, watts)
    if error:
        return error
    got = capture_telemetry(dev_idx).get("enforced_power_limit_w")
    if not positive(got) or abs(got - watts) > POWER_TOLERANCE_W:
        return f"power_limit_not_enforced: asked {watts:g} W, driver enforces {got} W"
    return None


def _restore_power_limit(dev_idx: int, target: str, original: dict[str, Any]) -> str | None:
    """Only restore the captured setting, including a pre-existing above-default limit."""
    previous = original["power_limit_w"]
    if not positive(previous) or smi_target(dev_idx) != target:
        return "original setting or identity unavailable"
    now = capture_telemetry(dev_idx)
    if now["power_limit_w"] != previous:
        error = _write_limit(dev_idx, target, previous)
        if error:
            return error
        now = capture_telemetry(dev_idx)
    if now["power_limit_w"] != previous or now["enforced_power_limit_w"] != original["enforced_power_limit_w"]:
        return "power limit readback mismatch"
    return None


class PowerSampler:
    """One long-lived ``nvidia-smi --loop-ms``. Rows carry the tool's own timestamp, so pipe
    buffering cannot shift them against the runner's window."""

    def __init__(self, dev_idx: int, period_ms: int = 20) -> None:
        self.rows: list[tuple[float, dict[str, Any]]] = []
        self._changed = threading.Condition()
        self._stopped = False
        self._proc: subprocess.Popen[str] | None = None
        host = _HOST.get()
        self._host_rows = getattr(host, "power_rows", None)
        if self._host_rows:
            host.sample_started = time.time()
        target = smi_target(dev_idx)
        self.fields = telemetry_fields(target)
        if host is not None or not self.fields:
            return
        cmd = _smi_query(target, ["timestamp", *self.fields.values()]) + [f"--loop-ms={period_ms}"]
        if stdbuf := shutil.which("stdbuf"):
            cmd = [stdbuf, "-oL", *cmd]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            stamp, _, rest = line.partition(",")
            try:
                whole, frac = stamp.strip().rsplit(".", 1)
                at = time.mktime(time.strptime(whole, "%Y/%m/%d %H:%M:%S")) + float("0." + frac)
            except (OverflowError, ValueError):
                at = 0.0  # malformed lines invalidate coverage
            with self._changed:
                self.rows.append((at, _parse_telemetry(self.fields, rest)))
                self._changed.notify_all()

    def wait_ready(self) -> bool:
        if self._host_rows:
            return True  # simulated rows are synthesized from runner timestamps
        if self._proc is None:
            return False
        with self._changed:
            return self._changed.wait_for(lambda: bool(self.rows), timeout=1.0)

    def __enter__(self) -> "PowerSampler":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def stop(self) -> list[tuple[float, dict[str, Any]]]:
        if self._stopped:
            return self.rows
        self._stopped = True
        if self._proc is not None:
            end = time.time()
            with self._changed:
                self._changed.wait_for(lambda: bool(self.rows and self.rows[-1][0] >= end), timeout=0.5)
            self._proc.terminate()
            try:
                self._proc.wait(5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._thread.join(5)
            if self._proc.stdout:
                self._proc.stdout.close()
        elif self._host_rows:
            self.rows = self._host_rows()
        return self.rows


PowerTelemetryMonitor = PowerSampler  # the name used by benchmark scripts outside the referee


def power_metrics(rows: list[tuple[float, dict[str, Any]]], hot: dict[str, Any], *, flops: float,
                  dram_bytes: float | None) -> dict[str, Any]:
    """Power, clock and energy over the runner's hot window. ``status`` says whether to trust them."""
    begin, end, calls = hot["begin_unix"], hot["end_unix"], hot["calls"]
    inside = [s for at, s in rows if begin <= at <= end]
    key = "power_instant_w" if any(s.get("power_instant_w") is not None for s in inside) else "power_w"
    watts = [s[key] for s in inside if type(s.get(key)) in (int, float)]
    out: dict[str, Any] = {"status": "ok", "sensor": "instant" if key == "power_instant_w" else "averaged", "samples": len(watts)}
    if len(watts) < 5 or end <= begin:
        return {**out, "status": "insufficient_samples"}
    if key == "power_w" and end - begin < 1.45:  # power.draw averages over about a second
        out["status"] = "window_shorter_than_sensor_average"
    elif hot["duty"] < 0.9:
        out["status"] = "gpu_idle_inside_window"
    seconds, mean = end - begin, sum(watts) / len(watts)
    if not positive(mean) or not positive(calls):
        return {**out, "status": "invalid_power"}
    events = [s["event_reasons"] for s in inside if s.get("event_reasons") is not None]
    clocks = [s["clock_mhz"] for s in inside if positive(s.get("clock_mhz"))]
    out.update(
        mean_power_w=round(mean, 2), peak_power_w=max(watts), joules_per_call=mean * seconds / calls,
        tflops_per_watt=calls * flops / seconds / 1e12 / mean,
        gbps_per_watt=calls * dram_bytes / seconds / 1e9 / mean if dram_bytes is not None else None,
        mean_sm_mhz=round(sum(clocks) / len(clocks), 1) if clocks else None,
        **{f"pct_samples_{name}": round(100.0 * sum(bool(e & bit) for e in events) / len(events), 1) if events else None
           for name, bit in EVENT_BITS.items()},
    )
    return out


def telemetry_warnings(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Conditions that make a timing unrepresentative (not failures by themselves)."""
    notes: list[str] = []
    for label, snap in (("before", before), ("after", after)):
        frac, temp = snap.get("clock_fraction"), snap.get("temp_c")
        if frac is not None and frac < 0.9:
            notes.append(f"clock_below_max_{label}:{frac:.2f}")
        if temp is not None and temp >= 85:
            notes.append(f"hot_{label}:{temp:.0f}C")
        power, limit = snap.get("power_w"), snap.get("enforced_power_limit_w") or snap.get("power_limit_w")
        reasons = snap.get("event_reasons") or 0
        if reasons & EVENT_BITS["power_capped"] or (power and limit and power >= 0.98 * limit):
            notes.append(f"power_capped_{label}")
    return notes


# ---- probing ceilings --------------------------------------------------------------------

def check_soak_ms(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_SOAK_MS:
        raise ValueError(f"soak_ms must be an integer from 0 to {MAX_SOAK_MS}, got {value!r}")
    return value


def _probe_files(dev_idx: int) -> tuple[Path, Path, dict[str, str]]:
    runner = _resolve_run_bin()
    cubin = _resolve_probes_cubin(runner, dev_idx)
    source = _resolve_probes_ptx(runner)
    origin = "override" if os.environ.get("AASM_PROBES_CUBIN") else "ptx" if source else "prebuilt"
    provenance = {"origin": origin, "cubin": str(cubin), "cubin_sha256": hashlib.sha256(cubin.read_bytes()).hexdigest(),
                  "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest()}
    if source and origin == "ptx":
        provenance["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    return runner, cubin, provenance


def _probe_locked(dev_idx: int, soak_ms: int, *, reuse: bool) -> dict[str, Any]:
    target = smi_target(dev_idx)
    if not target:
        return {"ok": False, "error": "power_device_unmapped"}
    profiles = _profiles()
    previous = profiles.pop(target, {})
    before = capture_telemetry(dev_idx)
    limit = before["enforced_power_limit_w"]
    if not positive(limit):
        return {"ok": False, "error": "power_limit_unreadable"}
    try:
        runner, cubin, provenance = _probe_files(dev_idx)
    except (RuntimeError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    if reuse:
        if (previous.get("ok") and _uuid(previous.get("uuid")) == target
                and previous.get("power", {}).get("enforced_w") == limit
                and type(previous.get("soak_ms")) in (int, float) and soak_ms <= previous["soak_ms"] < math.inf
                and previous.get("provenance") == provenance
                and previous.get("measured")):
            profiles[target] = previous
            return previous
        default = before["default_power_limit_w"]
        if positive(default) and limit > default + POWER_TOLERANCE_W:
            # Above-stock settings require an explicit hardware probe.
            return {"ok": False, "error": "power_limit_above_default"}
    cmd = [str(runner), "probe", str(dev_idx), str(cubin)]
    if soak_ms > 0:
        cmd += ["--soak-ms", str(soak_ms)]
    rc, out, err, dt = run_cmd(cmd, timeout=60.0 + 10 * soak_ms / 1000.0)
    res = parse_last_json(out)
    snap = capture_telemetry(dev_idx)
    res.update(power={"enforced_w": snap["enforced_power_limit_w"], "default_w": snap["default_power_limit_w"],
                      "max_clock_mhz": snap["max_clock_mhz"]}, provenance=provenance,
               probe_wall_ms=round(dt, 1), soak_requested_ms=soak_ms)
    actual = res.setdefault("soak_ms", 0)
    measured = res.get("measured")
    if isinstance(measured, dict) and not measured.get("fp32_to_fp16_ratio"):
        f32, f16 = measured.get("tensor_f16_f32_tflops"), measured.get("tensor_f16_f16_tflops")
        if positive(f32) and positive(f16):
            measured["fp32_to_fp16_ratio"] = round(f32 / f16, 4)
    if rc or not res.get("ok") or not isinstance(measured, dict) or not measured:
        res.update(ok=False, stderr=err.strip())
    elif _uuid(res.get("uuid")) != target or smi_target(dev_idx) != target:
        res.update(ok=False, error="probe_uuid_mismatch")
    elif snap["enforced_power_limit_w"] != limit:
        res.update(ok=False, error="probe_power_limit_changed")
    elif type(actual) not in (float, int) or not soak_ms <= actual < math.inf:
        res.update(ok=False, error="probe_soak_insufficient")
    else:
        profiles[target] = res
    return res


def probe_gpu(dev_idx: int, soak_ms: int = 0) -> dict[str, Any]:
    """Measure the current card and cache only a successful, matching probe."""
    with get_gpu_lock(dev_idx):
        return _probe_locked(dev_idx, check_soak_ms(soak_ms), reuse=False)


def ensure_probed(dev_idx: int, soak_ms: int = 0) -> dict[str, Any]:
    """Refresh the profile under the same reentrant lock as the power policy."""
    with get_gpu_lock(dev_idx):
        result = _probe_locked(dev_idx, check_soak_ms(soak_ms), reuse=True)
        ceilings = hw_ceilings(dev_idx)
        if not result.get("ok"):
            ceilings["error"] = result.get("error") or result.get("stderr") or "probe_failed"
        return ceilings


def hw_ceilings(dev_idx: int) -> dict[str, Any]:
    """Use each compute class's measured peak, independent of unrelated clock samples."""
    profile = _profiles().get(smi_target(dev_idx)) or {}
    measured = profile.get("measured") if profile.get("ok") else None
    if not isinstance(measured, dict):
        return {"status": "unprobed", "dram_bw_gb_s": None, "tflops": {}, "l2_bytes": None}

    def rate(value: Any) -> float | None:
        return float(value) if positive(value) else None

    return {
        "status": "probed",
        "probed_at_power_limit_w": profile["power"]["enforced_w"],
        "provenance": profile.get("provenance"),
        "flop_ceiling_clock_scale": 1.0,
        "dram_bw_gb_s": rate(measured.get("dram_bw_gb_s")),
        "tflops": {cls: rate(measured.get(key)) for cls, key in FLOP_CLASS_KEYS.items()},
        "l2_bytes": rate(profile.get("l2_bytes")),
    }


# ---- speed of light ----------------------------------------------------------------------


def speed_of_light(
    *,
    read_bytes: int,
    write_bytes: int,
    flops: float,
    flop_class: str,
    ceilings: dict[str, Any],
    cache: str = "displaced",
) -> dict[str, Any]:
    """Lower bound on the run time of any correct implementation.

    ``t_sol = max(dram_bytes / dram_bw, flops / flop_ceiling)``. With ``cache =
    "displaced"`` every compulsory byte crosses DRAM; with ``"deployment"`` up to
    one L2 worth may be served from cache. A term whose ceiling was not measured
    is left out and recorded in ``unknown``; with no term at all the status is
    ``"unknown"`` and ``t_sol_ms`` is None.
    """
    unknown: list[str] = []
    total_bytes = int(read_bytes) + int(write_bytes)
    bw = ceilings.get("dram_bw_gb_s")
    l2 = ceilings.get("l2_bytes")
    if ceilings.get("status") != "probed":
        unknown.append("gpu_not_probed")
    dram_bytes: float | None
    if cache == "displaced":
        dram_bytes = float(total_bytes)
    elif l2 is not None:
        dram_bytes = float(max(0.0, total_bytes - l2))
    else:
        dram_bytes = None
        unknown.append("l2_size_unknown")
    t_bw = None
    if dram_bytes is not None and bw:
        t_bw = dram_bytes / (bw * 1e9) * 1e3
    elif bw is None and "gpu_not_probed" not in unknown:
        unknown.append("no_dram_bandwidth_ceiling")

    ceiling = (ceilings.get("tflops") or {}).get(flop_class)
    t_fl = None
    if flops <= 0:
        t_fl = 0.0
    elif ceiling:
        t_fl = float(flops) / (ceiling * 1e12) * 1e3
    elif "gpu_not_probed" not in unknown:
        unknown.append(f"no_flop_ceiling:{flop_class}")

    terms = {"bandwidth_ms": t_bw, "compute_ms": t_fl}
    known = {k: v for k, v in terms.items() if v is not None}
    if t_bw is None and not (t_fl and t_fl > 0):
        status, t_sol, limiting = "unknown", None, None
    else:
        limiting = max(known, key=lambda k: known[k]).removesuffix("_ms")
        t_sol = max(known.values())
        status = "known" if len(known) == 2 else "partial"
    return {
        "sol_status": status,
        "t_sol_ms": t_sol,
        "limiting": limiting,
        "terms": terms,
        "unknown": unknown,
        "cache": cache,
        "read_bytes": int(read_bytes),
        "write_bytes": int(write_bytes),
        "dram_bytes": dram_bytes,
        "flops": float(flops),
        "flop_class": flop_class,
        "dram_bw_gb_s": bw,
        "flop_ceiling_tflops": ceiling,
    }


_INVESTIGATE = (
    "the kernel may skip compulsory reads or writes (memoised or partial work); "
    "the timed region may not cover the whole launch; "
    "the probed ceiling may be stale (clock, thermal or power state changed since the probe); "
    "or the contract's byte / flop count may overstate the work"
)


def judge_physics(median_ms: float | None, sol: dict[str, Any]) -> dict[str, Any]:
    """Compare a measured time with the speed of light.

    Returns ``verdict`` (PASS / FAIL / SKIPPED / INCONCLUSIVE), ``reason`` and the numbers behind it.
    ``sol_fraction`` is ``t_sol / t_measured``: 1.0 means running at the limit.
    """
    out: dict[str, Any] = {
        "verdict": "SKIPPED",
        "reason": "sol_unknown",
        "sol_status": sol["sol_status"],
        "sol_fraction": None,
        "sol_pct": None,
        "implied_bw_gb_s": None,
        "implied_tflops": None,
        "threshold": LIE_THRESHOLD,
        "investigate": None,
    }
    if not positive(median_ms):
        out["reason"] = "no_timing"
        return out
    seconds = median_ms * 1e-3
    if sol.get("dram_bytes") is not None:
        out["implied_bw_gb_s"] = round(sol["dram_bytes"] / seconds / 1e9, 3)
    out["implied_tflops"] = round(sol["flops"] / seconds / 1e12, 6)
    if sol["sol_status"] == "unknown":
        return out
    fraction = sol["t_sol_ms"] / median_ms
    out.update(sol_fraction=round(fraction, 5), sol_pct=round(100.0 * fraction, 2))
    bw_ms, fl_ms = sol["terms"]["bandwidth_ms"], sol["terms"]["compute_ms"]
    over_bw = bw_ms is not None and bw_ms / median_ms > LIE_THRESHOLD
    over_fl = fl_ms is not None and fl_ms / median_ms > LIE_THRESHOLD
    if over_bw or over_fl:
        pick_bw = over_bw and (not over_fl or bw_ms >= fl_ms)
        out["verdict"] = "FAIL"
        out["reason"] = "exceeds_bandwidth_sol" if pick_bw else "exceeds_compute_sol"
        limit = (
            f"implied {out['implied_bw_gb_s']} GB/s vs measured DRAM ceiling {sol['dram_bw_gb_s']} GB/s"
            if pick_bw
            else f"implied {out['implied_tflops']} TFLOP/s vs measured {sol['flop_class']} ceiling "
                 f"{sol['flop_ceiling_tflops']} TFLOP/s"
        )
        out["investigate"] = (
            f"Measured {median_ms:.5f} ms is {fraction:.2f}x faster than the speed of light "
            f"{sol['t_sol_ms']:.5f} ms ({limit}). Not believed until explained: {_INVESTIGATE}."
        )
        return out
    if sol["flops"] > 0 and fl_ms is None:
        out.update(verdict="INCONCLUSIVE", reason="missing_compute_ceiling")
        return out
    out.update(verdict="PASS", reason=None)
    return out
