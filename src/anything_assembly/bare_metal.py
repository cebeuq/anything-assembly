"""Run the aasm worker directly on a Linux or WSL2 host: no Docker, no CUDA toolkit required.

``aasm worker start`` calls :func:`run_bare_metal_worker`. What the host can do is
graded in three capability tiers by :func:`detect_capability_tier`:

====  ===========  ==========================================  ==============================
tier  name         needs                                       can do
====  ===========  ==========================================  ==============================
1     driver-only  NVIDIA driver (``libcuda.so.1``)            run and verify prebuilt cubins
2     authoring    tier 1 + ``ptxas``                          also assemble PTX
3     publish      tier 2 + ``nvdisasm`` + compute-sanitizer   also publish-grade claims
====  ===========  ==========================================  ==============================

``ptxas`` is found on ``PATH``, in ``/usr/local/cuda/bin`` or inside the pip
package ``nvidia-cuda-nvcc-cu12`` / ``-cu13``. ``ncu`` (Nsight Compute) is optional.

The native runner (``aasm_run`` and ``libaasm.so``) is compiled once from the
bundled ``runner/`` sources into ``~/.cache/aasm/bin`` with the system C compiler.
"""

from __future__ import annotations

import argparse
import ctypes.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from anything_assembly import crypto
from anything_assembly.worker import physics

TIER_NAMES: dict[int, str] = {0: "none", 1: "driver-only", 2: "authoring", 3: "publish"}
RUNNER_SOURCES: tuple[str, ...] = ("aasm_run.c", "libaasm.c", "aasm_abi.h", "aasm_exec_internal.h", "cuda_min.h")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_LIBCUDA_PATHS: tuple[str, ...] = (
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
    "/usr/lib64/libcuda.so.1",
    "/usr/lib/libcuda.so.1",
    "/usr/lib/wsl/lib/libcuda.so.1",  # WSL2: provided by the Windows driver
    "/usr/local/nvidia/lib64/libcuda.so.1",
    "/usr/local/cuda/compat/libcuda.so.1",
)


def is_wsl2() -> bool:
    if os.path.isdir("/usr/lib/wsl/lib"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return False


def find_libcuda() -> str | None:
    """Path (or loader name) of the NVIDIA driver library ``libcuda.so.1``, or None."""
    override = os.environ.get("AASM_LIBCUDA")
    if override:
        return override if os.path.isfile(override) else None
    dirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if d]
    for cand in [os.path.join(d, "libcuda.so.1") for d in dirs] + list(_LIBCUDA_PATHS):
        if os.path.isfile(cand):
            return cand
    name = ctypes.util.find_library("cuda")
    if name and "cuda" in os.path.basename(name):
        return name
    return None


def find_compiler() -> str | None:
    return os.environ.get("CC") and shutil.which(os.environ["CC"]) or shutil.which("gcc") or shutil.which("cc")


def runner_source_dir() -> Path | None:
    """Folder holding the bundled runner sources (wheel or source checkout)."""
    here = Path(__file__).resolve()
    candidates = [here.parent / "runner", here.parents[2] / "runner"]
    if os.environ.get("AASM_RUNNER_SRC"):
        candidates.insert(0, Path(os.environ["AASM_RUNNER_SRC"]))
    for cand in candidates:
        if all((cand / name).is_file() for name in RUNNER_SOURCES):
            return cand
    return None


def detect_capability_tier() -> dict[str, Any]:
    """Grade this host: 0 none, 1 driver-only, 2 authoring, 3 publish.

    Returns ``tier``, ``name``, what was found and where, what is missing for the
    next tier, and one hint per missing piece.
    """
    libcuda = find_libcuda()
    tools = {name: physics.find_tool(name) for name in ("ptxas", "nvdisasm", "compute-sanitizer", "ncu")}
    tier = 0
    if libcuda:
        tier = 1
        if tools["ptxas"]:
            tier = 2
            if tools["nvdisasm"] and tools["compute-sanitizer"]:
                tier = 3
    hints = {
        "libcuda.so.1": "install the NVIDIA driver (on WSL2: the Windows NVIDIA driver; the library appears in /usr/lib/wsl/lib)",
        "ptxas": "pip install nvidia-cuda-nvcc-cu12 (or install the CUDA toolkit)",
        "nvdisasm": "install the CUDA toolkit (the pip packages do not ship nvdisasm)",
        "compute-sanitizer": "install the CUDA toolkit (the pip packages do not ship compute-sanitizer)",
    }
    need = {1: ["libcuda.so.1"], 2: ["ptxas"], 3: ["nvdisasm", "compute-sanitizer"]}
    found = {"libcuda.so.1": libcuda, **tools}
    missing = [name for level in (1, 2, 3) for name in need[level] if not found[name]]
    run_bin = physics._resolve_run_bin()
    return {
        "tier": tier,
        "name": TIER_NAMES[tier],
        "libcuda": libcuda,
        "wsl2": is_wsl2(),
        "tools": tools,
        "optional": {"ncu": tools["ncu"]},
        "compiler": find_compiler(),
        "runner": {"path": str(run_bin), "built": run_bin.is_file(), "sources": str(runner_source_dir() or "")},
        "can": {
            "run_prebuilt_cubins": tier >= 1,
            "assemble_ptx": tier >= 2,
            "publish_claims": tier >= 3,
            "profile_with_ncu": bool(tier >= 1 and tools["ncu"]),
        },
        "missing_for_next_tier": [n for n in need.get(tier + 1, []) if not found[n]],
        "missing": missing,
        "hints": [f"{name}: {hints[name]}" for name in missing],
    }


def ensure_runner(force: bool = False) -> dict[str, Any]:
    """Compile ``aasm_run`` and ``libaasm.so`` into ``~/.cache/aasm/bin`` if they are stale or absent.

    Returns ``{ok, built, bin_dir, aasm_run, libaasm, reason}``. ``ok`` is false
    when there is no compiler, no source, or the build fails; nothing is raised.
    """
    out_dir = physics.user_bin_dir()
    result: dict[str, Any] = {"ok": False, "built": False, "bin_dir": str(out_dir), "aasm_run": str(out_dir / "aasm_run"),
                              "libaasm": str(out_dir / "libaasm.so"), "reason": None}
    src = runner_source_dir()
    if src is None:
        result["reason"] = "runner sources not found (set AASM_RUNNER_SRC)"
        return result
    cc = find_compiler()
    if cc is None:
        result["reason"] = "no C compiler (install gcc, or point AASM_RUN_BIN at a prebuilt aasm_run)"
        return result
    sources = {n: crypto.sha256_file(src / n) for n in RUNNER_SOURCES}
    probes = src / "probes.ptx"
    if probes.is_file():
        sources[probes.name] = crypto.sha256_file(probes)
    stamp = crypto.hash_canonical({"cc": cc, "sources": sources})
    stamp_file = out_dir / "build.json"
    exe, lib = out_dir / "aasm_run", out_dir / "libaasm.so"
    if not force and exe.is_file() and lib.is_file():
        try:
            if (json.loads(stamp_file.read_text(encoding="utf-8")).get("stamp") == stamp and
                    (probes.name not in sources or crypto.sha256_file(out_dir / probes.name) == sources[probes.name])):
                result.update(ok=True, reason="up to date")
                return result
        except (OSError, ValueError):
            pass
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-std=c11", "-Wall", "-Wextra"]
    libs = ["-ldl", "-lpthread", "-lm"]
    steps = [
        [cc, *flags, "-shared", "-fPIC", "-o", str(lib) + ".tmp", "libaasm.c", *libs],
        [cc, *flags, "-o", str(exe) + ".tmp", "aasm_run.c", "libaasm.c", *libs],
    ]
    log: list[str] = []
    for cmd in steps:
        try:
            proc = subprocess.run(cmd, cwd=src, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["reason"] = f"build failed: {exc}"
            return result
        log.append(proc.stderr.strip())
        if proc.returncode != 0:
            result["reason"] = "build failed: " + proc.stderr.strip()[-1500:]
            return result
    os.replace(str(lib) + ".tmp", lib)
    os.replace(str(exe) + ".tmp", exe)
    if probes.name in sources and probes.resolve() != (out_dir / probes.name).resolve():
        shutil.copyfile(probes, out_dir / probes.name)
    stamp_file.write_text(json.dumps({"stamp": stamp, "compiler": cc, "source": str(src)}), encoding="utf-8")
    result.update(ok=True, built=True, reason="built", warnings=[line for line in log if line][:5])
    return result


def _parse_devices(devices: Any) -> list[int] | None:
    if devices in (None, "", "auto", []):
        return None
    if isinstance(devices, str):
        return [int(x) for x in devices.split(",") if x.strip()]
    if isinstance(devices, int):
        return [devices]
    return [int(x) for x in devices]


def prepare_bare_metal(host: str, port: int, devices: Any = None, token: str | None = None, *,
                       build: bool = True, allow_no_gpu: bool = False) -> dict[str, Any]:
    """Everything :func:`run_bare_metal_worker` does before it starts serving.

    Validates the bind address, grades the host, builds the runner and narrows the
    visible devices. Raises ``ValueError`` / ``RuntimeError`` with an actionable message.
    """
    if not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"invalid port {port!r}")
    token = token or os.environ.get("AASM_WORKER_TOKEN") or None
    if host not in LOOPBACK_HOSTS and not token:
        raise ValueError(
            f"refusing to listen on {host} without a token: anyone who can reach the port could run GPU code. "
            "Pass token=... (or set AASM_WORKER_TOKEN), or bind to 127.0.0.1."
        )
    caps = detect_capability_tier()
    if caps["tier"] == 0 and not allow_no_gpu:
        raise RuntimeError("no NVIDIA driver found (libcuda.so.1). " + "; ".join(caps["hints"][:1]))
    runner: dict[str, Any] = {"ok": Path(caps["runner"]["path"]).is_file(), "built": False, "reason": "existing"}
    if build and not os.environ.get("AASM_RUN_BIN"):
        runner = ensure_runner()
        if runner["ok"]:
            os.environ["AASM_RUN_BIN"] = runner["aasm_run"]
    if not runner["ok"] and not Path(physics._resolve_run_bin()).is_file() and not allow_no_gpu:
        raise RuntimeError(f"no native runner: {runner['reason']}")
    selected = _parse_devices(devices)
    if selected is not None:
        os.environ[physics.DEVICES_ENV] = ",".join(str(d) for d in selected)
    else:
        os.environ.pop(physics.DEVICES_ENV, None)
    physics.forget_tools()
    caps = detect_capability_tier()
    return {"host": host, "port": port, "token": token, "capabilities": caps, "runner": runner,
            "devices": selected if selected is not None else physics.discover_gpu_indices()}


def run_bare_metal_worker(host: str = "127.0.0.1", port: int = 7420, devices: Any = None, token: str | None = None, *,
                          build: bool = True, allow_no_gpu: bool = False) -> int:
    """Start the worker in the foreground on this host and serve until interrupted.

    ``devices`` limits the worker to those GPU indices (list, ``"0,2"`` or None for
    all). ``token`` turns on bearer authentication and is required for any
    non-loopback ``host``. Returns the process exit code.
    """
    from anything_assembly.worker import sign, worker_server

    setup = prepare_bare_metal(host, port, devices, token, build=build, allow_no_gpu=allow_no_gpu)
    caps = setup["capabilities"]
    server = worker_server.make_server(host, port, setup["token"])
    bound_port = server.server_address[1]
    tools = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in caps["tools"].items())
    print(f"aasm worker {worker_server.VERSION} on http://{host}:{bound_port}", flush=True)
    print(f"  capability tier {caps['tier']} ({caps['name']}); {tools}", flush=True)
    print(f"  runner {physics._resolve_run_bin()} ({setup['runner']['reason']}); GPUs {setup['devices'] or 'none detected'}", flush=True)
    print(f"  signing key {sign.signer_info()['key_id']}; auth {'bearer token' if setup['token'] else 'off (loopback only)'}", flush=True)
    for hint in caps["hints"]:
        print(f"  to unlock more: {hint}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("aasm worker stopped", flush=True)
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aasm-worker", description="Run the aasm GPU worker on this host (no Docker).")
    ap.add_argument("--host", default=os.environ.get("AASM_BIND_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("AASM_PORT", "7420")))
    ap.add_argument("--devices", default=None, help="GPU indices to use, e.g. 0,1 (default: all)")
    ap.add_argument("--token", default=None, help="bearer token (env: AASM_WORKER_TOKEN)")
    ap.add_argument("--no-build", action="store_true", help="do not compile the native runner")
    ap.add_argument("--check", action="store_true", help="print the capability report as JSON and exit")
    args = ap.parse_args(argv)
    if args.check:
        print(json.dumps(detect_capability_tier(), indent=2))
        return 0
    try:
        return run_bare_metal_worker(args.host, args.port, args.devices, args.token, build=not args.no_build)
    except (ValueError, RuntimeError) as exc:
        print(f"aasm worker: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
