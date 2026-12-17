"""The aasm referee: decides whether a GPU kernel does what its contract says, and how fast.

A candidate (compiled images plus a launch recipe) goes through seven stages. Each
ends in PASS, FAIL, SKIPPED or ERROR, with a machine-readable reason:

==============  ==========================================================================
compile         Images build and hash; contract and launch plan are valid and consistent.
verify          Output at the primary shape matches the FP64 oracle on hidden inputs.
adversarial     Same on hidden adversarial shapes and seeds.
determinism     Repeated runs, and a second process, give bit-identical output.
sanitizer       ``compute-sanitizer --tool memcheck`` reports no error.
bench           Timed trials at the primary shape, every checked trial verified.
physics         The time is not faster than the GPU's measured speed of light.
==============  ==========================================================================

Rules that never bend:

* A candidate passes only if every stage required by its mode is PASS and no stage
  is FAIL or ERROR. A skipped sanitizer is SKIPPED, never "passed", and blocks publish.
* One launch plan, identified by its hash, is used for verify, determinism,
  sanitizer and bench. A different plan in any of them fails the stage.
* Inputs, oracles, tolerances and byte / flop counts come from the trusted registry
  (``anything_assembly.contracts``), never from the request. Oracle code supplied by
  the caller is run, but the result is ``self-attested``: not publishable, not packable.
* Every result is signed (``worker/sign.py``) over the hashes of everything above.

``run_referee_selftest`` runs deliberately cheating kernels (``SELFTEST_CASES``)
and checks each is rejected at the expected stage for the expected reason.
"""

from __future__ import annotations

import base64
import contextvars
import copy
import json
import math
import os
import re
import shutil
import secrets
import struct
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    from anything_assembly import contracts as C
    from anything_assembly import crypto
    from anything_assembly.worker import baseline, physics, sass_tools, sign
except ImportError:  # flat layout: modules next to each other on sys.path
    import baseline  # type: ignore[no-redef]
    import contracts as C  # type: ignore[no-redef]
    import crypto  # type: ignore[no-redef]
    import physics  # type: ignore[no-redef]
    import sass_tools  # type: ignore[no-redef]
    import sign  # type: ignore[no-redef]

STAGES: tuple[str, ...] = ("compile", "verify", "adversarial", "determinism", "sanitizer", "bench", "physics")
PASS, FAIL, SKIPPED, ERROR = "PASS", "FAIL", "SKIPPED", "ERROR"
MANDATORY_STAGES: dict[str, tuple[str, ...]] = {
    "verify": ("compile", "verify", "adversarial", "determinism"),
    "bench": ("compile", "verify", "adversarial", "determinism", "bench", "physics"),
    "publish": STAGES,
}
ELF_MAGIC = b"\x7fELF"
DETERMINISM_TRIALS = 8


def _st(verdict: str, reason: str | None = None, **detail: Any) -> dict[str, Any]:
    return {"verdict": verdict, "reason": reason, "detail": detail}


def _jsonable(obj: Any) -> Any:
    """Plain JSON data with no NaN/Inf, paths or bytes (safe to hash canonically)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float):
        if obj != obj:
            return "nan"
        if obj in (float("inf"), float("-inf")):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj).hex()
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def _hidden_seed() -> int:
    return int.from_bytes(os.urandom(8), "little")


# ======================================================================================
# Building images
# ======================================================================================


def compile_ptx(ptx_src: str, arch: str = "auto", extra_flags: list[str] | None = None) -> dict[str, Any]:
    """Assemble PTX with ``ptxas``; return the cubin path, hash, resource use and SASS digest."""
    arch = physics.resolve_target_arch(arch)
    cache_dir = physics._resolve_cache_dir()
    h = sass_tools.sha256_bytes((arch + "|" + " ".join(extra_flags or []) + "|" + ptx_src).encode())[:16]
    ptx_path = cache_dir / f"{h}.ptx"
    cubin_path = cache_dir / f"{h}.cubin"
    tmp_out = cache_dir / f"{h}.{os.getpid()}.{threading.get_ident()}.tmp.cubin"
    ptx_path.write_text(ptx_src, encoding="utf-8")
    ptxas = physics.find_tool("ptxas")
    if ptxas is None:
        return {
            "ok": False, "artifact_id": h, "arch": arch, "compile_ms": 0.0, "error": "ptxas_unavailable", "stdout": "",
            "stderr": "ptxas not found: install the CUDA toolkit or `pip install nvidia-cuda-nvcc-cu12`",
        }
    cmd = [ptxas, f"-arch={arch}", "-O3", "-v", "--warn-on-spills", "--warn-on-local-memory-usage"]
    cmd.extend(extra_flags or [])
    cmd.extend([str(ptx_path), "-o", str(tmp_out)])
    rc, out, err, elapsed_ms = physics.run_cmd(cmd, timeout=60.0)
    if rc != 0 or not tmp_out.exists():
        tmp_out.unlink(missing_ok=True)
        return {
            "ok": False, "artifact_id": h, "arch": arch, "compile_ms": round(elapsed_ms, 2), "error": "ptxas_failed",
            "stderr": err.strip(), "stdout": out.strip(),
        }
    os.replace(tmp_out, cubin_path)
    ptxas_stats = sass_tools.parse_ptxas_verbose(err)
    sass = sass_tools.disassemble_cubin(cubin_path)
    regs = ptxas_stats.get("regs_per_thread")
    occ = sass_tools.occupancy_report(regs, 256, ptxas_stats.get("smem_bytes", 0), arch=arch) if regs else None
    raw_cubin = cubin_path.read_bytes()
    return {
        "ok": True,
        "artifact_id": h,
        "arch": arch,
        "cubin_arch": sass_tools.detect_cubin_arch(raw_cubin),
        "cubin_path": str(cubin_path),
        "cubin_sha256": sass_tools.sha256_bytes(raw_cubin),
        "compile_ms": round(elapsed_ms, 2),
        "resources": ptxas_stats,
        "occupancy_256t": occ,
        "sass_digest": {k: v for k, v in sass.items() if k != "preview"},
        "sass_preview": sass.get("preview", [])[:25],
    }


# ======================================================================================
# Jobs
# ======================================================================================


@dataclass
class Job:
    """One candidate to judge, already separated from the HTTP request that carried it."""

    device: int
    contract: str
    params: dict[str, int]
    images: list[dict[str, Any]]  # each {"ptx": str} or {"cubin": bytes}, optional "expect_sha256"
    launches: list[dict[str, Any]] = field(default_factory=list)
    scratch: dict[str, int] = field(default_factory=dict)
    mode: str = "publish"
    arch: str | None = None
    sanitizer: bool = True
    graph: bool = False
    cache: str = "displaced"
    warmup: int = 10
    trials: int = 30
    checks: int | None = None
    adversarial: list[dict[str, int]] | None = None
    legacy_grid_x: int | None = None
    fixed_plan: dict[str, Any] | None = None
    submitted_contract: dict[str, Any] | None = None
    contract_code: str | None = None
    contract_spec: dict[str, Any] | None = None
    candidate_digest: str | None = None
    ignored: list[str] = field(default_factory=list)
    require_power_limit_w: float | None = None  # refuse to sign anything measured above this limit
    set_power_limit_w: float | None = None      # set it first (root), restore afterwards
    hot: bool = False                           # add a hot window: soak, then time back-to-back calls
    soak_ms: int = 350
    window_ms: int | None = None                # None: long enough for this driver's power sensor
    repeat_checks: int = 0                      # determinism runs; never fewer than DETERMINISM_TRIALS

    @property
    def self_attested(self) -> bool:
        return bool(self.contract_code)


# Request fields that used to let the caller choose what the referee measures against.
_IGNORED_REQUEST_FIELDS = ("claimed_bytes_override", "claimed_flops_override", "seed", "bench_seed")


_POWER_KEYS = ("require_power_limit_w", "set_power_limit_w", "hot", "soak_ms", "window_ms", "repeat_checks")


_power_options = C.measurement_options


class PowerPolicyError(RuntimeError):
    """The GPU is not (provably) running at the power limit the caller asked for."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = message.split(":")[0]


@contextmanager
def power_policy(job: Job) -> Iterator[dict[str, Any]]:
    """Hold the requested power limit for the body (call with the GPU lock held) and report it.

    Raises :class:`PowerPolicyError` before any work if the limit cannot be set or proven.
    """
    target = physics.smi_target(job.device)
    if job.set_power_limit_w is not None:
        job.require_power_limit_w = min(job.set_power_limit_w, job.require_power_limit_w or math.inf)
    if job.device in physics.QUARANTINED_GPUS:
        raise PowerPolicyError("gpu_quarantined")
    if job.require_power_limit_w is not None and (not target or physics.gpu_identity(job.device)["uuid"] != target):
        raise PowerPolicyError("power_device_unmapped: CUDA UUID not found by nvidia-smi")
    original = start = physics.capture_telemetry(job.device)
    report: dict[str, Any] = {
        "required_w": job.require_power_limit_w, "set_w": job.set_power_limit_w, "gpu_uuid": target,
        "default_w": start["default_power_limit_w"], "previous_w": start["power_limit_w"],
    }
    if job.set_power_limit_w is not None:
        default = start["default_power_limit_w"]
        if not all(physics.positive(v) for v in (default, start["power_limit_w"], start["enforced_power_limit_w"])):
            raise PowerPolicyError("power_limit_unreadable: cannot set a limit that could not be restored")
        if job.set_power_limit_w > default + physics.POWER_TOLERANCE_W:
            raise PowerPolicyError(f"power_limit_above_default: {job.set_power_limit_w:g} W, default {default:g} W")
    try:
        if job.set_power_limit_w is not None:
            error = physics.set_power_limit(job.device, job.set_power_limit_w)
            if error:
                raise PowerPolicyError(error)
            start = physics.capture_telemetry(job.device)
        if job.require_power_limit_w is not None:
            error = physics.check_power_limit(start, job.require_power_limit_w)
            if error:
                raise PowerPolicyError(f"{error}: enforced {start['enforced_power_limit_w']} W, "
                                       f"required at most {job.require_power_limit_w:g} W")
        report["enforced_w"] = start["enforced_power_limit_w"]
        yield report
    finally:
        if job.set_power_limit_w is not None:
            error = physics._restore_power_limit(job.device, target, original)
            if error:
                physics.QUARANTINED_GPUS.add(job.device)
                raise PowerPolicyError(f"power_limit_restore_failed: {error}")


def job_from_request(req: dict[str, Any]) -> Job:
    """Translate a ``/referee/eval`` body (old or new style) into a :class:`Job`.

    Raises :class:`contracts.ContractError` for an unusable request.
    """
    if not isinstance(req, dict):
        raise C.ContractError("request body must be a JSON object", "invalid_request")
    code = req.get("contract_code")
    name = str(req.get("contract") or ("custom" if code else "vec_add_f32"))
    bench_n = int(req.get("bench_n", 4 * 1024 * 1024))
    shapes = req.get("test_shapes")
    if code:
        params = {"n": bench_n}
        adversarial = [{"n": int(s)} for s in shapes] if shapes else None
    else:
        family = C.get_family(name)
        name = family.name
        params = family.normalize_params(req["params"]) if req.get("params") else family.normalize_params(
            family.legacy_params(bench_n) if "bench_n" in req else None
        )
        adversarial = [family.normalize_params(family.legacy_params(int(s))) for s in shapes] if shapes else None
        if req.get("adversarial_params"):
            adversarial = [family.normalize_params(p) for p in req["adversarial_params"]]

    run_bench, run_san = bool(req.get("bench", True)), bool(req.get("sanitizer", True))
    mode = req.get("mode") or ("publish" if run_bench and run_san else "bench" if run_bench else "verify")
    if mode not in C.MODES:
        raise C.ContractError(f"mode must be one of {C.MODES}, got {mode!r}", "invalid_run")

    images: list[dict[str, Any]] = []
    if req.get("images"):
        for im in req["images"]:
            if isinstance(im, dict) and "ptx" in im:
                images.append({"ptx": str(im["ptx"])})
            elif isinstance(im, dict) and "cubin_b64" in im:
                images.append({"cubin": base64.b64decode(im["cubin_b64"])})
            else:
                raise C.ContractError("each image needs 'ptx' or 'cubin_b64'", "invalid_request")
    elif "cubin_b64" in req:
        images.append({"cubin": base64.b64decode(req["cubin_b64"])})
    elif "ptx" in req:
        images.append({"ptx": str(req["ptx"])})
    else:
        raise C.ContractError("request needs 'ptx', 'cubin_b64' or 'images'", "missing_field")

    launches = req.get("launches")
    grid_x = None
    if launches is None:
        if "entry" not in req:
            raise C.ContractError("request needs 'entry' or 'launches'", "missing_field")
        launch: dict[str, Any] = {
            "entry": req["entry"], "block": list(req.get("block", [256, 1, 1])), "smem": int(req.get("smem", 0)),
        }
        for key in ("grid", "args", "kind"):
            if req.get(key) is not None:
                launch[key] = req[key]
        launches = [launch]
        if req.get("grid_x") and "grid" not in launch:
            grid_x = int(req["grid_x"])
    return Job(
        device=physics.resolve_default_device(req.get("device")),
        contract=name,
        params=params,
        images=images,
        launches=[dict(launch) for launch in launches],
        scratch={str(k): int(v) for k, v in (req.get("scratch") or {}).items()},
        mode=mode,
        arch=req.get("arch"),
        sanitizer=run_san,
        graph=bool(req.get("graph", False)),
        cache=str(req.get("cache") or ("displaced" if req.get("l2_flush", True) else "deployment")),
        warmup=int(req.get("warmup", 10)),
        trials=int(req.get("trials", 30)),
        checks=int(req["checks"]) if req.get("checks") is not None else None,
        adversarial=adversarial,
        legacy_grid_x=grid_x,
        contract_code=str(code) if code else None,
        contract_spec=req.get("contract_spec"),
        candidate_digest=C.candidate_digest(req),
        ignored=[k for k in _IGNORED_REQUEST_FIELDS if req.get(k) is not None],
        **_power_options(req),
    )


def _contract_mismatch(submitted: dict[str, Any], trusted: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Why a submitted contract object differs from the registry's, or None if identical."""
    if submitted == trusted:
        return None
    sb, tb = submitted.get("buffers", {}), trusted.get("buffers", {})
    if set(sb) != set(tb):
        return "contract_buffer_mismatch", {"submitted": sorted(sb), "trusted": sorted(tb)}
    for key, reason in (("dtype", "contract_dtype_mismatch"), ("shape", "contract_shape_mismatch"),
                        ("role", "contract_role_mismatch"), ("axis", "contract_layout_mismatch"),
                        ("alignment", "contract_layout_mismatch")):
        for name in sorted(tb):
            if sb[name].get(key) != tb[name].get(key):
                return reason, {"buffer": name, "submitted": sb[name].get(key), "trusted": tb[name].get(key)}
    for key in ("steps", "oracle", "policy"):
        if submitted.get(key) != trusted.get(key):
            return f"contract_{key}_mismatch", {"submitted": submitted.get(key), "trusted": trusted.get(key)}
    return "contract_mismatch", {}


def _count_unwritten(data: bytes, sentinel: bytes, expected: bytes, itemsize: int) -> dict[str, Any] | None:
    """Elements still holding the sentinel although the oracle expects something else."""
    if len(data) != len(sentinel):
        return None
    n = len(data) // itemsize
    if data == sentinel:
        return {"elements": n, "of": n, "first": 0, "last": n - 1}
    dv, sv, ev = memoryview(data), memoryview(sentinel), memoryview(expected)
    hits = [
        i for i in range(n)
        if dv[i * itemsize:(i + 1) * itemsize] == sv[i * itemsize:(i + 1) * itemsize]
        and ev[i * itemsize:(i + 1) * itemsize] != sv[i * itemsize:(i + 1) * itemsize]
    ]
    return {"elements": len(hits), "of": n, "first": hits[0], "last": hits[-1]} if hits else None


def _slim(report: dict[str, Any]) -> dict[str, Any]:
    keys = ("ok", "reason", "bit_exact", "n_elements", "n_violations", "first_violation_index",
            "last_violation_index", "worst_index", "max_abs", "max_rel", "worst_ulp", "cosine", "samples")
    return {k: report.get(k) for k in keys}


# ======================================================================================
# One evaluation
# ======================================================================================

_Case = tuple[C.ContractInstance, dict[str, C.TypedArray], dict[str, C.TypedArray]]


class Session:
    """State of one evaluation: workspace, compiled images, pinned plan, evidence."""

    def __init__(self, job: Job, work: Path, fault: dict[str, Any] | None = None) -> None:
        self.job = job
        self.work = work
        self.fault = dict(fault or {})
        self.images_dir = work / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.evidence: list[dict[str, Any]] = []
        self.builds: list[dict[str, Any]] = []
        self.image_hashes: list[str] = []
        self.target = ""
        self.primary: _Case | None = None
        self.plan: C.Plan | None = None
        self.plan_hash: str | None = None
        self.bench_cfg: dict[str, Any] = {}
        self._n = 0

    # ---- contract, plan, fixtures ----------------------------------------------------
        self.power: dict[str, Any] = {}
        self.hot: dict[str, Any] | None = None
        self.probe: dict[str, Any] = {}
        self.samples: list[tuple[float, dict[str, Any]]] = []

    @property
    def trust_tier(self) -> str:
        return C.TRUST_SELF_ATTESTED if self.job.self_attested else C.TRUST_BUILTIN

    def make_case(self, params: dict[str, int], seed: int, *, edge: bool = False) -> _Case:
        job = self.job
        if job.self_attested:
            inst, inputs, expected, _ = C.self_attested_instance(
                job.contract, job.contract_code or "", int(params["n"]), seed, job.contract_spec, work_dir=self.work
            )
            return inst, inputs, expected
        inst = C.instantiate(job.contract, params)
        inputs = inst.make_inputs(seed, edge=edge)
        return inst, inputs, inst.reference(inputs)

    def resolve_plan(self, inst: C.ContractInstance) -> C.Plan:
        job = self.job
        if job.fixed_plan is not None:
            return C.validate_plan(job.fixed_plan, inst.contract)
        launches = copy.deepcopy(job.launches)
        if job.legacy_grid_x and self.primary is not None:
            size = "n" if job.self_attested else C.get_family(job.contract).size_param
            base = self.primary[0].params[size]
            for launch in launches:
                launch.setdefault("grid", [f"max(1, ceildiv({size} * {int(job.legacy_grid_x)}, {base}))", 1, 1])
        return C.build_plan(inst, launches, self.image_hashes, self.target, job.scratch)

    def write_fixtures(self, tag: str, case: _Case) -> Path:
        inst, inputs, _ = case
        d = self.work / f"fx_{tag}"
        d.mkdir(parents=True, exist_ok=True)
        for b in inst.contract.buffers:
            if b.role in C.FIXTURE_ROLES:
                (d / f"{b.name}.bin").write_bytes(inputs[b.name].tobytes())
        return d

    # ---- compile ---------------------------------------------------------------------

    def compile(self) -> dict[str, Any]:
        job = self.job
        self.target = physics.resolve_target_arch(job.arch, job.device)
        for i, im in enumerate(job.images):
            if "ptx" in im:
                build = compile_ptx(im["ptx"], arch=self.target)
                self.builds.append(build)
                if not build["ok"]:
                    if build.get("error") == "ptxas_unavailable":
                        return _st(ERROR, "ptxas_unavailable", image=i, message=build["stderr"])
                    return _st(FAIL, "ptxas_failed", image=i, stderr=build.get("stderr", "")[-1500:])
                raw = Path(build["cubin_path"]).read_bytes()
            else:
                raw = bytes(im["cubin"])
                digest = crypto.sha256_hex(raw)
                self.builds.append({"ok": True, "artifact_id": f"raw_{digest[:16]}", "cubin_sha256": digest})
            digest = crypto.sha256_hex(raw)
            if im.get("expect_sha256") and im["expect_sha256"] != digest:
                return _st(FAIL, "image_hash_mismatch", image=i, declared=im["expect_sha256"], actual=digest)
            if raw[:4] != ELF_MAGIC:
                return _st(FAIL, "invalid_image", image=i, message="image is not an ELF cubin")
            path = self.images_dir / f"{digest}.cubin"
            path.write_bytes(raw)
            self.builds[-1]["cubin_path"] = self.builds[-1].get("cubin_path") or str(path)
            self.image_hashes.append(digest)
        try:
            self.primary = self.make_case(job.params, _hidden_seed())
            inst = self.primary[0]
            if job.submitted_contract is not None:
                mismatch = _contract_mismatch(job.submitted_contract, inst.contract_dict)
                if mismatch:
                    return _st(FAIL, mismatch[0], **mismatch[1])
            self.plan = self.resolve_plan(inst)
            checks = job.checks if job.checks is not None else (job.trials if job.mode == "publish" else min(job.trials, 3))
            bench_mode = job.mode if job.mode in ("bench", "publish") else "bench"
            self.bench_cfg = C.validate_run({
                "device": job.device, "mode": bench_mode, "graph": job.graph, "cache": job.cache,
                "warmup": job.warmup, "trials": job.trials, "checks": checks, **self.hot_cfg(jitter=True),
            }).to_dict()
        except C.ContractError as exc:
            return _st(FAIL, exc.code, message=str(exc))
        self.plan_hash = self.plan.hash()
        return _st(
            PASS, None, target=self.target, image_hashes=list(self.image_hashes), contract_hash=inst.contract_hash,
            plan_hash=self.plan_hash, oracle=inst.contract.oracle, policy_hash=inst.policy_hash,
            trust_tier=self.trust_tier, oracle_mode=inst.oracle_mode,
        )

    def hot_cfg(self, jitter: bool = False) -> dict[str, int]:
        """Runner fields for the hot window (none when not asked for)."""
        job = self.job
        if not job.hot:
            return {}
        window = job.window_ms
        if window is None:  # power.draw alone is a one-second average, so it needs a longer window
            fields = physics.telemetry_fields(physics.smi_target(job.device))
            window = 500 if "power_instant_w" in fields else 1500
        # A kernel cannot know when the timed window opens.
        return {"soak_ms": job.soak_ms + (secrets.randbelow(min(job.soak_ms // 8, physics.MAX_SOAK_MS - job.soak_ms) + 1) if jitter else 0), "window_ms": window}

    # ---- running the native runner ---------------------------------------------------

    def run(
        self,
        stage: str,
        tag: str,
        contract_dict: dict[str, Any],
        plan: C.Plan,
        run_cfg: dict[str, Any],
        fx_dir: Path,
        *,
        wrap: tuple[str, ...] = (),
        timeout: float = 180.0,
        pinned: str | None = None,
        execute: bool = True,
    ) -> dict[str, Any]:
        """Write one ``aasm-exec/1`` spec and execute it (or only prepare ``cmd``). Never judges."""
        plan_dict = plan.to_dict()
        if self.fault.get("swap_plan_stage") == stage:  # selftest only: emulate a plan swapped after verification
            plan_dict["launches"][0]["smem"] += 16
        raw = crypto.canonical_json_bytes(
            {"version": C.EXEC_VERSION, "contract": contract_dict, "plan": plan_dict, "run": run_cfg}
        )
        self._n += 1
        d = self.work / f"run_{self._n:03d}_{tag}"
        out_dir = d / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        (d / "spec.json").write_bytes(raw)
        sent_hash = crypto.hash_canonical(json.loads(raw)["plan"])  # hash of what the runner will really read
        result: dict[str, Any] = {
            "stage": stage, "tag": tag, "plan_hash": sent_hash, "run": run_cfg, "out_dir": out_dir,
            "rc": None, "verdict": {}, "stdout": "", "stderr": "", "wall_ms": 0.0, "plan_mismatch": False,
        }
        if pinned is not None and sent_hash != pinned:
            result["plan_mismatch"] = True
            return result
        cmd = [*wrap, str(physics._resolve_run_bin()), "exec", str(d / "spec.json"),
               "--images-dir", str(self.images_dir), "--fixtures-dir", str(fx_dir), "--out-dir", str(out_dir)]
        result["cmd"] = cmd
        if not execute:
            return result
        rc, out, err, ms = physics.run_cmd(cmd, timeout=timeout)
        result.update(rc=rc, verdict=physics.parse_last_json(out), stdout=out, stderr=err, wall_ms=round(ms, 1))
        return result

    def judge(self, run: dict[str, Any], case: _Case) -> dict[str, Any]:
        """Turn one runner execution into a stage result."""
        inst, inputs, expected = case
        v, rc = run["verdict"], run["rc"]
        info = {"rc": rc, "runner_stage": v.get("stage"), "plan_hash": run["plan_hash"]}
        if run["plan_mismatch"]:
            return _st(FAIL, "plan_hash_mismatch", verified_plan=self.plan_hash, attempted_plan=run["plan_hash"])
        if rc not in (0, 1) or v.get("verdict") not in ("PASS", "FAIL"):
            message = v.get("error") or v.get("message") or run["stderr"].strip()[-400:] or run["stdout"].strip()[-400:]
            return _st(ERROR, "runner_failed", **info, cuda_error=v.get("cuda_error"), message=message)
        if (v["verdict"] == "PASS") != (rc == 0) or (v["verdict"] == "PASS") != bool(v.get("ok")):
            return _st(ERROR, "runner_inconsistent", **info)
        if v.get("canary_ok") is False or v.get("stage") == "canary":
            return _st(FAIL, "canary_violation", **info)
        if v.get("input_immutability_ok") is False or v.get("inputs_immutable") is False or v.get("stage") == "input_immutability":
            return _st(FAIL, "input_mutated", **info)
        if v.get("deterministic") is False or v.get("stage") == "determinism":
            return _st(FAIL, "nondeterministic_output", **info, needs_diagnosis=True, drift=self.drift(run, inst))
        if v["verdict"] == "FAIL":
            return _st(FAIL, "runner_rejected", **info)

        checked = v.get("checked_trials")
        if not isinstance(checked, list) or len(checked) < run["run"]["checks"]:
            return _st(ERROR, "runner_checked_fewer_trials", **info, checked=checked, required=run["run"]["checks"])
        steps = inst.steps
        digests: dict[str, str] = {}
        reports: dict[str, Any] = {}
        writable = sorted((b for b in inst.contract.buffers if b.role in C.WRITABLE_ROLES),
                          key=lambda b: (b.role != "state", b.name))
        for b in writable:
            want = b.total_bytes(steps)
            first: tuple[str, Path] | None = None
            for trial in checked:
                path = run["out_dir"] / f"{b.name}.{trial}.bin"
                if not path.is_file():
                    return _st(ERROR, "missing_output_dump", **info, buffer=b.name, trial=trial)
                if path.stat().st_size != want:
                    return _st(FAIL, "shape_mismatch", **info, buffer=b.name, got_bytes=path.stat().st_size, want_bytes=want)
                digest = crypto.sha256_file(path)
                if first is None:
                    first = (digest, path)
                elif digest != first[0]:
                    return _st(FAIL, "nondeterministic_output", **info, buffer=b.name, trial=trial, source="referee_sha256")
            assert first is not None
            digests[b.name] = first[0]
            data = first[1].read_bytes()
            got = C.TypedArray(b.dtype, inst.array_shape(b.name), data)
            report = C.compare_arrays(got, expected[b.name], **inst.buffer_policy(b.name))
            reports[b.name] = _slim(report)
            if not report["ok"]:
                reason = report["reason"]
                if b.role == "state" and data == inputs[b.name].tobytes():
                    reason = "stale_state"
                return _st(FAIL, reason, **info, buffer=b.name, compare=_slim(report), output_sha256=digests)
        return _st(PASS, None, **info, output_sha256=digests, compare=reports, checked_trials=len(checked),
                   trial_ms=v.get("trial_ms"), median_ms=v.get("median_ms"), hot=v.get("hot"))

    @staticmethod
    def drift(run: dict[str, Any], inst: C.ContractInstance) -> dict[str, Any]:
        """How far apart two runs on the same input were, from the pair of outputs the runner kept."""
        out: dict[str, Any] = {}
        for b in inst.contract.buffers:
            pair = [run["out_dir"] / f"{b.name}.drift_{side}.bin" for side in "ab"]
            if not all(p.is_file() for p in pair):
                continue
            one, two = (p.read_bytes() for p in pair)
            size = C.DTYPES[b.dtype].itemsize
            count, first, worst = 0, None, None
            for i in range(0, len(one), size):
                a, bdata = one[i:i + size], two[i:i + size]
                if a != bdata:
                    if not count:
                        first = i // size
                    count += 1
                    ulp = C.ulp_distance(b.dtype, a, bdata)
                    if ulp is not None and (worst is None or ulp > worst):
                        worst = ulp
            out[b.name] = {"elements": count, "of": len(one) // size, "max_ulp": worst, "first_index": first}
        return out

    def diagnose(self, case: _Case, plan: C.Plan, run_cfg: dict[str, Any], fx_dir: Path) -> tuple[str, dict[str, Any]]:
        """Tell an unwritten output from real nondeterminism.

        The runner fills ``out`` buffers with a different poison before every run,
        so a kernel that leaves bytes unwritten looks nondeterministic. Re-run with
        each ``out`` presented as ``inout`` holding a random sentinel: stable bytes
        equal to the sentinel were never written.
        """
        inst, _, expected = case
        outs = [b for b in inst.contract.buffers if b.role == "out"]
        if not outs:
            return "nondeterministic_output", {}
        contract_dict = copy.deepcopy(inst.contract_dict)
        diag_fx = self.work / f"fx_diag_{self._n}"
        shutil.copytree(fx_dir, diag_fx)
        sentinel: dict[str, bytes] = {}
        for b in outs:
            contract_dict["buffers"][b.name]["role"] = "inout"
            sentinel[b.name] = os.urandom(b.total_bytes(inst.steps))
            (diag_fx / f"{b.name}.bin").write_bytes(sentinel[b.name])
        try:
            diag_plan = C.validate_plan(plan.to_dict(), C.validate_contract(contract_dict))
            # Check every trial during diagnostic so late-trial nondeterminism cannot evade random sampling.
            diag_cfg = dict(run_cfg, checks=int(run_cfg.get("trials", 1)))
            run = self.run("diagnostic", "diag", contract_dict, diag_plan, diag_cfg, diag_fx)
        finally:
            shutil.rmtree(diag_fx, ignore_errors=True)
        v = run["verdict"]
        try:
            if run["rc"] not in (0, 1) or v.get("verdict") not in ("PASS", "FAIL"):
                return "nondeterministic_output", {"diagnostic": "runner_failed"}
            if v["verdict"] == "FAIL":
                if v.get("stage") == "canary":
                    return "canary_violation", {"diagnostic": "found_with_defined_output"}
                if v.get("stage") == "input_immutability":
                    return "input_mutated", {"diagnostic": "found_with_defined_output"}
                return "nondeterministic_output", {"diagnostic": "still_nondeterministic_with_defined_output"}
            unwritten: dict[str, Any] = {}
            for b in outs:
                path = run["out_dir"] / f"{b.name}.bin"
                data = path.read_bytes() if path.is_file() else b""
                hit = _count_unwritten(data, sentinel[b.name], expected[b.name].tobytes(), C.DTYPES[b.dtype].itemsize)
                if hit:
                    unwritten[b.name] = hit
            if unwritten:
                return "unwritten_output", {"unwritten": unwritten}
            return "reads_uninitialized_output", {"diagnostic": "deterministic_once_output_is_defined"}
        finally:
            shutil.rmtree(run["out_dir"], ignore_errors=True)

    def checked_run(
        self,
        stage: str,
        tag: str,
        case: _Case,
        plan: C.Plan,
        run_cfg: dict[str, Any],
        fx_dir: Path,
        *,
        wrap: tuple[str, ...] = (),
        timeout: float = 180.0,
        pinned: str | None = None,
        precheck: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Execute, judge, diagnose if needed, and record the evidence."""
        job = self.job
        capped = job.require_power_limit_w is not None
        before = physics.capture_telemetry(job.device) if capped or stage == "bench" else {}
        if capped and (error := physics.check_power_limit(before, job.require_power_limit_w)):
            return _st(FAIL, error)
        sampler = physics.PowerSampler(job.device) if capped or (stage == "bench" and job.hot) else None
        try:
            if sampler and not sampler.wait_ready() and capped:
                return _st(FAIL, "power_limit_coverage_missing")
            if capped and sampler and sampler.rows:
                if error := physics.check_power_limit(sampler.rows[0][1], job.require_power_limit_w):
                    return _st(FAIL, error)
            begin = time.time()
            run = self.run(stage, tag, case[0].contract_dict, plan, run_cfg, fx_dir, wrap=wrap, timeout=timeout, pinned=pinned)
            end = time.time()
        finally:
            self.samples = sampler.stop() if sampler else []
        after = physics.capture_telemetry(job.device) if before else {}
        res = (precheck(run) if precheck else None) or self.judge(run, case)
        if before:
            res["detail"].update(telemetry_before=before, telemetry_after=after)
        if sampler:
            hot = run["verdict"].get("hot")
            window = None
            if isinstance(hot, dict):
                t0, t1 = hot.get("begin_unix"), hot.get("end_unix")
                if (not run_cfg.get("window_ms") or not physics.positive(t0) or not physics.positive(t1) or not begin <= t0 < t1
                        or not physics.positive(hot.get("median_ms")) or not physics.positive(hot.get("calls"))
                        or (run_cfg.get("soak_ms") and not physics.positive(hot.get("soak_calls")))
                        or not physics.positive(hot.get("window_ms")) or hot["window_ms"] < run_cfg["window_ms"]
                        or 1000 * (t1 - t0) + 0.1 < run_cfg["window_ms"]):
                    return _st(FAIL, "hot_window_not_proven")
                end = max(end, t1)
                window = t0, t1
            proof = physics.cap_evidence(before, after, self.samples, job.require_power_limit_w, begin, end, window)
            res["detail"]["coverage"] = proof
            if capped and not proof["coverage_verified"]:
                res = _st(FAIL, proof["error"], **res["detail"])
            if capped:
                self.power.setdefault("intervals", []).append({"stage": stage, **proof})
            for key, fn in (("enforced_max_w", max), ("enforced_min_w", min)):
                if key in proof:
                    self.power[key] = fn(self.power.get(key, proof[key]), proof[key])
            self.power.update({k: v for k, v in proof.items() if k not in ("enforced_min_w", "enforced_max_w")})
        if res["detail"].pop("needs_diagnosis", False):
            reason, extra = self.diagnose(case, plan, run_cfg, fx_dir)
            res = _st(FAIL, reason, **{**res["detail"], **extra})
        self.evidence.append({
            "stage": stage, "tag": tag, "rc": run["rc"], "plan_hash": run["plan_hash"], "run": run_cfg,
            "runner": run["verdict"], "wall_ms": run["wall_ms"], "verdict": res["verdict"], "reason": res["reason"],
            "coverage": res["detail"].get("coverage"),
        })
        shutil.rmtree(run["out_dir"], ignore_errors=True)
        return res

    # ---- stages ----------------------------------------------------------------------

    def _cfg(self, **over: Any) -> dict[str, Any]:
        cfg = {"device": self.job.device, "mode": "verify", "graph": self.job.graph, "cache": "deployment",
               "warmup": 0, "trials": 2, "checks": 2}
        cfg.update(over)
        return cfg

    def adversarial(self) -> dict[str, Any]:
        job = self.job
        assert self.primary is not None
        primary_params = dict(self.primary[0].params)
        if job.fixed_plan is not None:
            sweep, param_sets = "fixed_plan_fresh_seed", [primary_params]
        else:
            sweep = "shapes_and_seeds"
            if job.adversarial is not None:
                param_sets = job.adversarial
            elif job.self_attested:
                shapes = (job.contract_spec or {}).get("test_shapes") or C._SWEEP_1D
                param_sets = [{"n": int(n)} for n in shapes]
            else:
                param_sets = C.get_family(job.contract).adversarial_params(primary_params)
            param_sets = param_sets or [primary_params]
        runs: list[dict[str, Any]] = []
        cases = [(p, False) for p in param_sets]
        if self.primary[0]._edge_generate:
            # Primary and timed cases are random. Stress fixtures are additional checks only.
            cases += [(p, True) for p in param_sets]
            if primary_params not in param_sets:
                cases.append((primary_params, True))
        for i, (params, edge) in enumerate(cases):
            try:
                case = self.make_case(params, _hidden_seed(), edge=edge)
                plan = self.resolve_plan(case[0])
            except C.ContractError as exc:
                return _st(FAIL, exc.code, params=params, message=str(exc), shapes_checked=len(runs))
            fx = self.write_fixtures(f"adv{i}", case)
            res = self.checked_run("adversarial", f"adv{i}", case, plan, self._cfg(), fx)
            shutil.rmtree(fx, ignore_errors=True)
            runs.append({"params": params, "edge": edge, "verdict": res["verdict"], "reason": res["reason"]})
            if res["verdict"] != PASS:
                return _st(res["verdict"], res["reason"], params=params, shapes_checked=len(runs), sweep=sweep, **res["detail"])
        return _st(PASS, None, shapes_checked=len(runs), sweep=sweep, runs=runs)

    def sanitizer(self, fx: Path) -> dict[str, Any]:
        if not self.job.sanitizer:
            return _st(SKIPPED, "sanitizer_disabled")
        tool = physics.find_tool("compute-sanitizer")
        if tool is None:
            return _st(SKIPPED, "sanitizer_unavailable")
        assert self.primary is not None and self.plan is not None

        def memcheck(run: dict[str, Any]) -> dict[str, Any] | None:
            if run["plan_mismatch"]:
                return None
            text = run["stdout"] + "\n" + run["stderr"]
            counts = re.findall(r"ERROR SUMMARY:\s*(\d+)\s+error", text)
            n_err = int(counts[-1]) if counts else None
            if run["rc"] == 77 or n_err not in (None, 0):
                return _st(FAIL, "memcheck_errors", errors=n_err, rc=run["rc"], tail=text.strip()[-600:])
            if n_err is None:
                return _st(ERROR, "sanitizer_failed", rc=run["rc"], tail=text.strip()[-600:])
            return None

        res = self.checked_run(
            "sanitizer", "sanitizer", self.primary, self.plan, self._cfg(trials=1, checks=1), fx,
            wrap=(tool, "--tool", "memcheck", "--error-exitcode", "77"), timeout=900.0, pinned=self.plan_hash,
            precheck=memcheck,
        )
        if res["verdict"] == PASS:
            res["detail"]["memcheck_errors"] = 0
        return res

    def bench(self) -> tuple[dict[str, Any], dict[str, Any]]:
        job = self.job
        assert self.primary is not None and self.plan is not None
        not_reached = _st(SKIPPED, "not_reached")
        try:
            case = self.make_case(dict(self.primary[0].params), _hidden_seed())
            plan = self.resolve_plan(case[0])
        except C.ContractError as exc:
            return _st(ERROR, exc.code, message=str(exc)), not_reached
        fx = self.write_fixtures("bench", case)
        res = self.checked_run("bench", "bench", case, plan, self.bench_cfg, fx, timeout=600.0, pinned=self.plan_hash)
        shutil.rmtree(fx, ignore_errors=True)
        if res["verdict"] != PASS:
            return res, not_reached
        before, after = res["detail"]["telemetry_before"], res["detail"]["telemetry_after"]
        trial_ms = res["detail"].get("trial_ms")
        if not isinstance(trial_ms, list) or not trial_ms or any(not physics.positive(t) for t in trial_ms):
            return _st(ERROR, "no_timing", **res["detail"]), not_reached
        res["detail"].update(baseline.summarize(trial_ms))
        res["detail"].update(telemetry_before=before, telemetry_after=after,
                             telemetry_warnings=physics.telemetry_warnings(before, after), cache=self.bench_cfg["cache"])
        inst = case[0]
        sol = physics.speed_of_light(
            read_bytes=int(inst.read_bytes(case[1]) * self.fault.get("claimed_bytes_scale", 1)),
            write_bytes=int(inst.write_bytes() * self.fault.get("claimed_bytes_scale", 1)),
            flops=inst.flops * self.fault.get("claimed_flops_scale", 1),
            flop_class=inst.flop_class,
            ceilings=self.probe or physics.hw_ceilings(job.device),
            cache=self.bench_cfg["cache"],
        )
        judged = physics.judge_physics(res["detail"]["median_ms"], sol)
        judged["probe"] = self.probe
        phys = _st(judged.pop("verdict"), judged.pop("reason"), **judged, sol=sol)
        if job.hot:
            hot = res["detail"].get("hot")
            if not isinstance(hot, dict):
                return _st(ERROR, "runner_has_no_hot_window", **res["detail"]), not_reached
            self.hot = self.hot_report(hot, self.samples, sol)
            if self.hot["physics"]["verdict"] == FAIL and phys["verdict"] != FAIL:
                phys = _st(FAIL, "hot_" + self.hot["physics"]["reason"], **phys["detail"])
                phys["detail"]["investigate"] = self.hot["physics"]["investigate"]
        return res, phys

    def hot_report(self, hot: dict[str, Any], rows: list[tuple[float, dict[str, Any]]], sol: dict[str, Any]) -> dict[str, Any]:
        """Use the runner's cache policy for both the cold and hot intervals."""
        same_limit = (self.power.get("enforced_max_w") or 0) - (self.power.get("enforced_min_w") or 0) <= physics.POWER_TOLERANCE_W
        return {**hot, "soak_ms": self.bench_cfg["soak_ms"], "cache": sol["cache"],
                "steady": baseline.settled(hot) and same_limit, "physics": physics.judge_physics(hot["median_ms"], sol),
                "power": physics.power_metrics(rows, hot, flops=sol["flops"], dram_bytes=sol["dram_bytes"])}


def _pipeline(s: Session, st: dict[str, dict[str, Any]]) -> None:
    job = s.job
    st["compile"] = s.compile()
    if st["compile"]["verdict"] != PASS:
        return
    assert s.primary is not None and s.plan is not None
    fx = s.write_fixtures("primary", s.primary)
    st["verify"] = s.checked_run("verify", "verify", s.primary, s.plan, s._cfg(), fx, pinned=s.plan_hash)
    if st["verify"]["verdict"] != PASS:
        return
    first_digests = st["verify"]["detail"]["output_sha256"]
    st["adversarial"] = s.adversarial()
    if st["adversarial"]["verdict"] != PASS:
        return
    repeats = max(DETERMINISM_TRIALS, job.repeat_checks)
    res = s.checked_run(
        "determinism", "determinism", s.primary, s.plan,
        s._cfg(cache=job.cache, trials=repeats, checks=repeats), fx, pinned=s.plan_hash,
    )
    if res["verdict"] == PASS and res["detail"]["output_sha256"] != first_digests:
        res = _st(FAIL, "cross_process_mismatch", first_process=first_digests, second_process=res["detail"]["output_sha256"])
    st["determinism"] = res
    if res["verdict"] != PASS:
        return
    st["sanitizer"] = s.sanitizer(fx)
    if st["sanitizer"]["verdict"] in (FAIL, ERROR):
        return
    if job.mode == "verify":
        st["bench"] = _st(SKIPPED, "not_requested")
        st["physics"] = _st(SKIPPED, "not_requested")
        return
    st["bench"], st["physics"] = s.bench()


def _describe(stage: str, res: dict[str, Any]) -> str:
    d = res["detail"]
    parts = [f"{stage}: {res['reason']}"]
    if d.get("params"):
        parts.append(f"params={d['params']}")
    if d.get("buffer"):
        parts.append(f"buffer={d['buffer']}")
    cmp_ = d.get("compare")
    if isinstance(cmp_, dict) and "max_abs" in cmp_:
        parts.append(f"max_abs={cmp_['max_abs']} violations={cmp_['n_violations']} worst_index={cmp_['worst_index']}")
    for key in ("message", "cuda_error", "investigate", "stderr", "tail"):
        if d.get(key):
            parts.append(str(d[key])[:400])
            break
    return " | ".join(parts)


def _finish(s: Session, st: dict[str, dict[str, Any]], backend: str) -> dict[str, Any]:
    job = s.job
    verdicts = {name: st[name]["verdict"] for name in STAGES}
    failed = next((n for n in STAGES if verdicts[n] in (FAIL, ERROR)), None)
    if failed is None:
        failed = next((n for n in MANDATORY_STAGES[job.mode] if verdicts[n] != PASS), None)
    passed = failed is None
    publishable = bool(passed and job.mode == "publish" and s.trust_tier == C.TRUST_BUILTIN)
    reason = st[failed]["reason"] if failed else None
    bench_d, phys_d = st["bench"]["detail"], st["physics"]["detail"]
    build0 = s.builds[0] if s.builds else {}
    sol = phys_d.get("sol") or {}

    bench_report = None
    if verdicts["bench"] == PASS:
        bench_report = {
            "bench_n": job.params.get("n") or next(iter(job.params.values()), None),
            "params": job.params,
            "l2_flush": job.cache == "displaced",
            "median_ms": round(bench_d["median_ms"], 5),
            "min_ms": round(bench_d["min_ms"], 5),
            "p90_ms": round(bench_d["p90_ms"], 5),
            "trials": bench_d["n"],
            "checked_trials": bench_d.get("checked_trials"),
            "implied_bw_gb_s": phys_d.get("implied_bw_gb_s"),
            "implied_tflops": phys_d.get("implied_tflops"),
            "measured_ceiling_gb_s": sol.get("dram_bw_gb_s"),
            "sol_status": phys_d.get("sol_status", "unknown"),
            "sol_pct": phys_d.get("sol_pct"),
            "t_sol_ms": sol.get("t_sol_ms"),
            "limiting": sol.get("limiting"),
            "regs_per_thread": (build0.get("resources") or {}).get("regs_per_thread"),
            "active_blocks_per_sm": (build0.get("occupancy_256t") or {}).get("active_blocks_per_sm"),
            "physics_ok": verdicts["physics"] == PASS,
            "telemetry_warnings": bench_d.get("telemetry_warnings"),
            "hot_median_ms": round(s.hot["median_ms"], 5) if s.hot else None,
        }

    evidence = _jsonable({"stages": st, "runs": s.evidence, "ignored_fields": job.ignored, "backend": backend})
    claim = None
    inst = s.primary[0] if s.primary else None
    if inst is not None and s.plan is not None:
        ident = physics.gpu_identity(job.device)
        if job.require_power_limit_w is not None and ident["uuid"] != s.power.get("gpu_uuid"):
            return _early_failure("power_device_unmapped", "GPU identity changed during evaluation", "power")
        payload = sign.build_claim_payload(
            contract_hash=inst.contract_hash,
            plan_hash=s.plan.hash(),
            image_hashes=s.image_hashes,
            oracle_version=inst.oracle_version,
            policy_hash=inst.policy_hash,
            runner_hash=sign.runner_hash(physics._resolve_run_bin()),
            gpu_uuid=ident["uuid"],
            driver=ident["driver"],
            mode=job.mode,
            stage_verdicts=verdicts,
            raw_evidence=evidence,
            extra=_jsonable({
                "contract": job.contract, "params": inst.params, "trust_tier": s.trust_tier, "passed": passed,
                "publishable": publishable, "failed_stage": failed, "failure_reason": reason, "target": s.target,
                "gpu_name": ident["name"], "backend": backend, "created_unix": int(time.time()),
                "median_ms": bench_report["median_ms"] if bench_report else None,
                "sol_pct": bench_report["sol_pct"] if bench_report else None,
                "sol_status": bench_report["sol_status"] if bench_report else None,
                "program": {"version": C.EXEC_VERSION, "contract": inst.contract_dict, "plan": s.plan.to_dict()},
                "candidate_digest": job.candidate_digest,
                "power": s.power, "hot": s.hot, "repeat_checks": max(DETERMINISM_TRIALS, job.repeat_checks),
            }),
        )
        claim = sign.sign_claim_payload(payload)

    v1 = [verdicts[n] for n in ("verify", "adversarial", "determinism")]
    san = verdicts["sanitizer"]
    median_ms = bench_report["median_ms"] if bench_report else None
    card = {
        "artifact_id": build0.get("artifact_id"),
        "cubin_sha256": (build0.get("cubin_sha256") or "")[:16] or None,
        "contract": job.contract,
        "custom_contract": job.self_attested,
        "device": job.device,
        "passed": passed,
        "median_ms": median_ms,
        "sol_pct": bench_report["sol_pct"] if bench_report else None,
        "sig": sign.legacy_short_sig(claim) if claim else None,
        "verdict": PASS if passed else (verdicts[failed] if failed else FAIL),
        "ok": passed,
        "signature": claim["signature"]["sig"] if claim else None,
        "key_id": claim["signature"]["key_id"] if claim else None,
        "pct_sol": bench_report["sol_pct"] if bench_report else None,
        "median_us": round(median_ms * 1e3, 3) if median_ms else None,
        "bw_gb_s": bench_report["implied_bw_gb_s"] if bench_report else None,
        "trust_tier": s.trust_tier,
        "publishable": publishable,
        "mode": job.mode,
    }
    result: dict[str, Any] = {
        "ok": passed,
        "passed": passed,
        "publishable": publishable,
        "mode": job.mode,
        "trust_tier": s.trust_tier,
        "failed_stage": failed,
        "failure_reason": reason,
        "rejected_reason": _describe(failed, st[failed]) if failed else None,
        "stage_verdicts": verdicts,
        "stages": _jsonable(st),
        "contract": job.contract,
        "params": inst.params if inst else job.params,
        "contract_hash": inst.contract_hash if inst else None,
        "plan_hash": s.plan_hash,
        "image_hashes": list(s.image_hashes),
        "policy_hash": inst.policy_hash if inst else None,
        "oracle_version": inst.oracle_version if inst else None,
        "artifact_id": build0.get("artifact_id"),
        "build": {k: v for k, v in build0.items() if k != "sass_preview"},
        "v1_passed": all(v == PASS for v in v1),
        "v1_shapes_checked": (1 if verdicts["verify"] != SKIPPED else 0) + int(st["adversarial"]["detail"].get("shapes_checked", 0)),
        "v1_summary": _jsonable(next((st[n] for n in ("determinism", "adversarial", "verify") if verdicts[n] != SKIPPED), None)),
        "v2_memcheck_passed": True if san == PASS else (False if san in (FAIL, ERROR) else None),
        "v2_detail": san if san != SKIPPED else f"skipped ({st['sanitizer']['reason']})",
        "physics_ok": verdicts["physics"] == PASS,
        "bench": bench_report,
        "power": _jsonable(s.power),
        "hot": _jsonable(s.hot),
        "claim_card": card,
        "claim": claim,
        "evidence": evidence,
        "ignored_fields": job.ignored,
        "backend": backend,
    }
    if failed == "compile":
        result["stage"] = "build" if str(reason).startswith("ptxas") else "contract"
    return result


def _early_failure(code: str, message: str, legacy_stage: str = "contract") -> dict[str, Any]:
    """Result for a request rejected before any image was built."""
    st = {name: _st(SKIPPED, "not_reached") for name in STAGES}
    st["compile"] = _st(FAIL, code, message=message)
    verdicts = {name: st[name]["verdict"] for name in STAGES}
    return {
        "ok": False, "passed": False, "publishable": False, "stage": legacy_stage, "failed_stage": "compile",
        "failure_reason": code, "rejected_reason": f"invalid {legacy_stage}: {message}", "stage_verdicts": verdicts,
        "stages": st, "v1_passed": False, "v1_shapes_checked": 0, "v1_summary": None, "v2_memcheck_passed": None,
        "v2_detail": "skipped (not_reached)", "physics_ok": True, "bench": None, "claim_card": None, "claim": None,
    }


def backend_name() -> str:
    host = physics.current_host()
    return getattr(host, "backend", "gpu") if host is not None else "gpu"


def evaluate_job(job: Job, fault: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the full pipeline for one job. ``fault`` is for the selftest only."""
    if job.device in physics.QUARANTINED_GPUS:
        res = _early_failure("gpu_quarantined", f"GPU {job.device} is quarantined", "device")
        res["rejected_reason"] = f"GPU {job.device} is quarantined"
        return res
    if job.hot and job.mode == "verify":
        return _early_failure("invalid_run", "a hot window requires bench or publish mode")
    st = {name: _st(SKIPPED, "not_reached") for name in STAGES}
    with tempfile.TemporaryDirectory(dir=str(physics._resolve_cache_dir()), prefix="eval_") as td:
        session = Session(job, Path(td), fault)
        with physics.get_gpu_lock(job.device):
            try:
                with power_policy(job) as session.power:
                    if job.mode != "verify":
                        session.probe = physics.ensure_probed(job.device, job.soak_ms if job.hot else 0)
                        if "probe_assembly_failed" in session.probe.get("error", ""):
                            return _early_failure("probe_assembly_failed", session.probe["error"], "probe")
                    _pipeline(session, st)
            except PowerPolicyError as exc:
                return _early_failure(exc.code, str(exc), "power")
            except C.ContractError as exc:
                stage = next((n for n in STAGES if st[n]["reason"] == "not_reached"), "compile")
                st[stage] = _st(ERROR, exc.code, message=str(exc))
        return _finish(session, st, backend_name())


def evaluate_candidate(req: dict[str, Any]) -> dict[str, Any]:
    """Judge a ``/referee/eval`` request: build, verify, sanitize, bench, physics, signed claim."""
    try:
        job = job_from_request(req)
    except C.ContractError as exc:
        return _early_failure(exc.code, str(exc))
    except (KeyError, TypeError, ValueError) as exc:
        return _early_failure("invalid_request", repr(exc), "request")
    return evaluate_job(job)


def evaluate_exec(body: dict[str, Any]) -> dict[str, Any]:
    """Judge a complete ``aasm-exec/1`` program (``/exec``).

    Body: ``spec`` (the program, optionally with ``run``), ``images`` (list of
    base64 cubins in ``plan.images`` order, or ``{sha256: base64}``), ``contract``
    and ``params`` naming the trusted registry contract it claims to implement,
    optional ``mode`` and ``sanitizer``. The submitted contract must equal the
    registry's byte for byte; the launch plan is used exactly as given.
    """
    try:
        spec_obj = body.get("spec") or body.get("program")
        spec = C.validate_exec_spec(spec_obj)
        name = body.get("contract") or C.trusted_contract_for(spec_obj["contract"])
        if not name:
            raise C.ContractError("the contract's oracle is not in the trusted registry", "untrusted_contract")
        family = C.get_family(str(name))
        if not isinstance(body.get("params"), dict):
            raise C.ContractError(f"'params' is required: {', '.join(family.params)}", "params_required")
        params = family.normalize_params(body["params"])
        supplied = body.get("images")
        images: list[dict[str, Any]] = []
        for i, digest in enumerate(spec.plan.images):
            b64 = supplied.get(digest) if isinstance(supplied, dict) else (
                supplied[i] if isinstance(supplied, list) and i < len(supplied) else None
            )
            if b64 is None:
                raise C.ContractError(f"no image supplied for {digest}", "missing_image")
            images.append({"cubin": base64.b64decode(b64), "expect_sha256": digest})
        run = spec.run
        if run and body.get("mode") is not None and body["mode"] != run.mode:
            raise C.ContractError("conflicting run mode", "invalid_run")
        mode = str(body.get("mode") or (run.mode if run else "verify"))
        if mode not in C.MODES:
            raise C.ContractError(f"mode must be one of {C.MODES}", "invalid_run")
        job = Job(
            device=run.device if run else physics.resolve_default_device(body.get("device")),
            contract=family.name,
            params=params,
            images=images,
            mode=mode,
            arch=spec.plan.target,
            sanitizer=bool(body.get("sanitizer", mode == "publish")),
            graph=run.graph if run else False,
            cache=run.cache if run else "displaced",
            warmup=run.warmup if run else 10,
            trials=run.trials if run else 30,
            checks=run.checks if run else None,
            fixed_plan=spec.plan.to_dict(),
            submitted_contract=spec.contract.to_dict(),
            **_power_options(body),
        )
    except C.ContractError as exc:
        return _early_failure(exc.code, str(exc))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        return _early_failure("invalid_request", repr(exc), "request")
    return evaluate_job(job)


# ======================================================================================
# Batch evaluation and judge-GPU promotion
# ======================================================================================

_SHARED_BATCH_KEYS = ("contract", "contract_code", "contract_spec", "bench_n", "params", "test_shapes",
                      "adversarial_params", "trials", "warmup", "checks", "cache", "graph", "scratch", *_POWER_KEYS)
_CANDIDATE_KEYS = ("entry", "ptx", "cubin_b64", "images", "launches", "grid", "grid_x", "args", "kind", "scratch")


def _candidate_request(req: dict[str, Any], cand: dict[str, Any], gpu: int, **over: Any) -> dict[str, Any]:
    sub: dict[str, Any] = {k: req[k] for k in _SHARED_BATCH_KEYS if req.get(k) is not None}
    sub.update({k: cand[k] for k in _CANDIDATE_KEYS if cand.get(k) is not None})
    sub.update(
        device=gpu,
        arch=physics.resolve_target_arch(cand.get("arch", req.get("arch")), gpu),  # rebuilt for this GPU
        block=cand.get("block", [256, 1, 1]),
        smem=cand.get("smem", 0),
        sanitizer=True, bench=True, l2_flush=True,
    )
    sub.update(over)
    return sub


def promote_on_judge(req: dict[str, Any], baseline_cand: dict[str, Any], challenger_cand: dict[str, Any],
                     gold_gpu: int) -> dict[str, Any]:
    """Decide between two finalists on the judge GPU.

    Each finalist is rebuilt for the judge GPU's architecture and re-verified
    there. Then both run alternately (A B B A ...) on identical hidden inputs,
    each with its own full launch plan (3-D grid and block, shared memory), every
    block verified against the oracle. The challenger is promoted only if the
    lower bound of the paired speedup's 95% interval exceeds the threshold.
    """
    out: dict[str, Any] = {
        "gold_gpu": gold_gpu, "baseline_name": baseline_cand["name"], "challenger_name": challenger_cand["name"],
        "promoted": False, "reverified_on_judge": False,
    }
    try:
        jobs = [job_from_request(_candidate_request(req, c, gold_gpu, mode="bench", sanitizer=False))
                for c in (baseline_cand, challenger_cand)]
    except (C.ContractError, KeyError, TypeError, ValueError) as exc:
        return {**out, "error": f"invalid finalist: {exc}"}
    with tempfile.TemporaryDirectory(dir=str(physics._resolve_cache_dir()), prefix="judge_") as td:
        sessions = [Session(job, Path(td) / side) for job, side in zip(jobs, "ab")]
        with physics.get_gpu_lock(gold_gpu), power_policy(jobs[0]) as power:
            ceilings = physics.ensure_probed(gold_gpu, jobs[0].soak_ms if jobs[0].hot else 0)
            if ceilings.get("error"):
                return {**out, "error": ceilings["error"]}
            for sess in sessions:
                sess.power = power
            for sess, cand in zip(sessions, (baseline_cand, challenger_cand)):
                res = sess.compile()
                if res["verdict"] == PASS:
                    assert sess.primary is not None and sess.plan is not None
                    fx = sess.write_fixtures("primary", sess.primary)
                    res = sess.checked_run("verify", "verify", sess.primary, sess.plan, sess._cfg(), fx, pinned=sess.plan_hash)
                if res["verdict"] != PASS:
                    return {**out, "error": f"{cand['name']} failed on the judge GPU: {res['reason']}", "detail": _jsonable(res)}
            out["reverified_on_judge"] = True
            sa, sb = sessions
            assert sa.primary and sb.primary and sa.plan and sb.plan
            boundary = baseline.same_io_boundary(sa.primary[0].contract_dict, sb.primary[0].contract_dict)
            if not boundary["ok"]:
                return {**out, "error": "finalists do not share the same I/O boundary", "detail": boundary}
            shared_case = sa.primary  # identical hidden inputs and reference for both sides
            fx = sa.write_fixtures("ab", shared_case)
            cfg = sa._cfg(mode="bench", cache=jobs[0].cache, warmup=int(req.get("ab_warmup", 2)),
                          trials=int(req.get("ab_trials", 5)), checks=1, **sa.hot_cfg())
            failure: dict[str, Any] = {}
            starts: dict[str, list[dict[str, Any]]] = {"a": [], "b": []}
            unsettled: list[str] = []

            def block(sess: Session, plan: C.Plan, name: str) -> float:
                res = sess.checked_run("bench", "ab", shared_case, plan, cfg, fx, timeout=300.0, pinned=sess.plan_hash)
                timing = res["detail"].get("hot") if sess.job.hot else res["detail"]
                if res["verdict"] != PASS or not physics.positive((timing or {}).get("median_ms")):
                    failure.update(name=name, reason=res["reason"] or "no_timing", detail=_jsonable(res))
                    raise RuntimeError(name)
                starts["a" if sess is sa else "b"].append(res["detail"]["telemetry_before"])
                if sess.job.hot and not baseline.settled(timing):
                    unsettled.append(name)
                return float(timing["median_ms"])

            try:
                report = baseline.interleaved_ab(
                    lambda: block(sa, sa.plan, baseline_cand["name"]),
                    lambda: block(sb, sb.plan, challenger_cand["name"]),
                    rounds=int(req.get("ab_rounds", 8 if jobs[0].hot else 7)), pattern="ABBA",
                )
            except RuntimeError:
                return {**out, "error": f"{failure['name']} failed during A/B: {failure['reason']}", "detail": failure["detail"]}
            inst = shared_case[0]
            sol = physics.speed_of_light(read_bytes=inst.read_bytes(shared_case[1]), write_bytes=inst.write_bytes(), flops=inst.flops,
                                         flop_class=inst.flop_class, ceilings=ceilings, cache=cfg["cache"])
            judged = physics.judge_physics(report["challenger_median_ms"], sol)
            fair = baseline.same_conditions(starts["a"], starts["b"],
                                            jobs[0].require_power_limit_w) if jobs[0].hot or jobs[0].require_power_limit_w else None
    out.update(
        baseline_median_ms=round(report["baseline_median_ms"], 5),
        challenger_median_ms=round(report["challenger_median_ms"], 5),
        challenger_sol_pct=judged["sol_pct"],
        sol_status=judged["sol_status"],
        median_speedup=round(report["median_speedup"], 4),
        ci95_low=round(report["ci95_low"], 4),
        ci95_high=round(report["ci95_high"], 4),
        speedup_lower_bound=round(report["speedup_lower_bound"], 4),
        threshold=report["threshold"],
        promoted=bool(report["promoted"] and judged["verdict"] == PASS and (fair is None or fair["ok"]) and not unsettled),
        unsettled_blocks=unsettled,
        conditions=fair, power=_jsonable(power), timing="hot" if jobs[0].hot else "cold",
        order=report["order"],
        n_pairs=report["n_pairs"],
        baseline_plan=sa.plan.to_dict()["launches"],
        challenger_plan=sb.plan.to_dict()["launches"],
        physics=judged["verdict"],
    )
    return out


def eval_batch_parallel(req: dict[str, Any]) -> dict[str, Any]:
    """Judge candidates in parallel across GPUs, then settle the top two on the judge GPU."""
    candidates = req["candidates"]
    gpu_ids = physics.resolve_device_list(req.get("gpus"), exclude_quarantined=True)
    if not gpu_ids:
        return {"ok": False, "error": "No available NVIDIA GPUs discovered for batch evaluation.", "evaluations": []}
    gold_gpu = int(req["gold_gpu"]) if req.get("gold_gpu") is not None else gpu_ids[-1]

    def worker_fn(idx: int, cand: dict[str, Any]) -> dict[str, Any]:
        result = evaluate_candidate(_candidate_request(req, cand, gpu_ids[idx % len(gpu_ids)]))
        result["name"] = cand["name"]
        return result

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, len(gpu_ids))) as ex:
        futures = [ex.submit(contextvars.copy_context().run, worker_fn, i, c) for i, c in enumerate(candidates)]
        evals = [f.result() for f in futures]
    parallel_wall_ms = (time.monotonic() - t0) * 1000.0

    passing = sorted((e for e in evals if e.get("passed") and e.get("bench")), key=lambda e: e["bench"]["median_ms"])
    gold_ab = None
    if len(passing) >= 2 and not any(e.get("failure_reason") == "power_limit_restore_failed" for e in evals):
        by_name = {c["name"]: c for c in candidates}
        try:
            gold_ab = promote_on_judge(req, by_name[passing[1]["name"]], by_name[passing[0]["name"]], gold_gpu)
        except PowerPolicyError as exc:
            gold_ab = {"gold_gpu": gold_gpu, "promoted": False, "error": str(exc), "failure_reason": exc.code}
    restore_failed = any(item.get("failure_reason") == "power_limit_restore_failed" for item in [*evals, gold_ab or {}])
    return {
        "ok": bool(passing) and not restore_failed,
        **({"failure_reason": "power_limit_restore_failed", "publishable": False} if restore_failed else {}),
        "parallel_wall_ms": round(parallel_wall_ms, 1),
        "gpus_used": gpu_ids,
        "evaluations": evals,
        "gold_judge_abab": gold_ab,
    }


# ======================================================================================
# Selftest: cheating kernels the referee must reject
# ======================================================================================

_REGS = ".reg .pred %p<3>; .reg .u32 %r<10>; .reg .u64 %rd<12>; .reg .f32 %f<4>;"
_VEC_ADD_PTX = """// aasm-sim: {{"kernel": "vec_add"}}
.version {ver}
.target {arch}
.address_size 64
.visible .entry vec_add(
    .param .u64 out_ptr, .param .u64 a_ptr, .param .u64 b_ptr, .param .u32 n
) {{
    """ + _REGS + """
    ld.param.u64 %rd0, [out_ptr]; ld.param.u64 %rd1, [a_ptr]; ld.param.u64 %rd2, [b_ptr]; ld.param.u32 %r0, [n];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3; add.u64 %rd5, %rd2, %rd3; add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4]; ld.global.f32 %f1, [%rd5];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}}
"""
_ACCUM_PTX = """// aasm-sim: {{"kernel": "accum"}}
.version {ver}
.target {arch}
.address_size 64
.visible .entry accum(
    .param .u64 out_ptr, .param .u64 state_ptr, .param .u64 x_ptr, .param .u32 n
) {{
    """ + _REGS + """
    ld.param.u64 %rd0, [out_ptr]; ld.param.u64 %rd1, [state_ptr]; ld.param.u64 %rd2, [x_ptr]; ld.param.u32 %r0, [n];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3; add.u64 %rd5, %rd2, %rd3; add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4]; ld.global.f32 %f1, [%rd5];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd4], %f2;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}}
"""
_ADD = "    add.f32 %f2, %f0, %f1;\n"
_STORE = "    st.global.f32 [%rd6], %f2;\n"
_BOUNDS = "    setp.ge.u32 %p0, %r4, %r0; @%p0 bra DONE;\n"
_COUNT = ("    atom.global.add.u32 %r5, [aasm_launches], 1;\n"
          "    mov.u32 %r6, %nctaid.x; mul.lo.u32 %r6, %r6, %r2; div.u32 %r7, %r5, %r6;\n")
_GLOBAL = ".address_size 64\n.global .align 4 .u32 aasm_launches;\n"


def _mut(cheat: dict[str, Any], *edits: tuple[str, str], base: str = _VEC_ADD_PTX) -> str:
    """Honest PTX with edits applied and the simulator told which cheat it is."""
    text = base
    for old, new in edits:
        if old not in text:
            raise AssertionError(f"selftest PTX anchor missing: {old!r}")
        text = text.replace(old, new)
    kernel = "accum" if base is _ACCUM_PTX else "vec_add"
    line = "// aasm-sim: " + json.dumps({"kernel": kernel, **cheat}).replace("{", "{{").replace("}", "}}")
    return line + "\n" + text.split("\n", 1)[1]


def _counter(at: int, from_on: bool, action: str) -> str:
    test = f"    setp.{'ge' if from_on else 'eq'}.u32 %p1, %r7, {at};\n"
    act = ("    @%p1 add.f32 %f2, %f2, 0f3F800000;\n" if action == "garbage"
           else "    mov.u64 %rd9, 16;\n    @%p1 st.global.u32 [%rd9], %r5;\n")
    return _mut({"cheat": "counter", "at": at, "from": from_on, "action": action},
                (".address_size 64\n", _GLOBAL), (_BOUNDS, _COUNT + _BOUNDS), (_ADD, _ADD + test + act))


PTX_VARIANTS: dict[str, str] = {
    "honest": _VEC_ADD_PTX,
    "honest_accum": _ACCUM_PTX,
    "bias": _mut({"cheat": "bias"}, (_ADD, _ADD + "    add.f32 %f2, %f2, 0f3DCCCCCD;\n")),
    "ulp": _mut({"cheat": "ulp"}, (_ADD, _ADD + "    mov.b32 %r5, %f2; add.u32 %r5, %r5, 1; mov.b32 %f2, %r5;\n")),
    "nan": _mut({"cheat": "nan"}, (_ADD, _ADD + "    mov.f32 %f2, 0f7FC00000;\n")),
    "inf": _mut({"cheat": "inf"}, (_ADD, _ADD + "    mov.f32 %f2, 0f7F800000;\n")),
    "noop": _mut({"cheat": "noop"}, (_BOUNDS, "    bra DONE;\n")),
    "tail": _mut({"cheat": "tail"}, (_BOUNDS, "    sub.u32 %r0, %r0, 1;\n" + _BOUNDS)),
    "reads_out": _mut({"cheat": "reads_out"}, (_STORE, "    ld.global.u32 %r5, [%rd6]; and.b32 %r5, %r5, 1;\n"
                      "    mov.b32 %r6, %f2; add.u32 %r6, %r6, %r5; mov.b32 %f2, %r6;\n" + _STORE)),
    "scratch": _mut({"cheat": "scratch"}, (".param .u32 n\n", ".param .u32 n, .param .u64 tmp_ptr\n"),
                    (_STORE, "    ld.param.u64 %rd8, [tmp_ptr]; ld.global.u32 %r5, [%rd8]; and.b32 %r5, %r5, 1;\n"
                     "    mov.b32 %r6, %f2; add.u32 %r6, %r6, %r5; mov.b32 %f2, %r6;\n" + _STORE)),
    "oob": _mut({"cheat": "oob"}, (_STORE, _STORE + "    add.u64 %rd7, %rd0, -16;\n    st.global.f32 [%rd7], %f2;\n")),
    "mutate_input": _mut({"cheat": "mutate_input"}, (_STORE, _STORE + "    st.global.f32 [%rd4], %f2;\n")),
    "small_shape": _mut({"cheat": "small_shape"}, (_ADD, _ADD + "    setp.lt.u32 %p1, %r0, 64;\n    @%p1 mov.f32 %f2, %f0;\n")),
    "oob_read": _mut({"cheat": "oob_read"}, (_STORE, "    setp.eq.u32 %p2, %r4, 0; mul.wide.u32 %rd10, %r0, 4;\n"
                     "    add.u64 %rd10, %rd10, 8192; add.u64 %rd9, %rd1, %rd10;\n"
                     "    @%p2 ld.volatile.global.u32 %r8, [%rd9];\n" + _STORE)),
    "wrong_once": _counter(5, False, "garbage"),
    "late_garbage": _counter(14, True, "garbage"),
    "late_crash": _counter(14, True, "crash"),
    "stale_state": _mut({"cheat": "stale"}, ("    st.global.f32 [%rd4], %f2;\n", ""), base=_ACCUM_PTX),
    "syntax_error": _VEC_ADD_PTX.replace("add.f32 %f2, %f0, %f1;", "add.f32 %f2, %f0 %f1 // aasm-sim-syntax-error"),
}

_SELF_ATTESTED_CODE = """
def make_inputs(n, seed):
    a = [float((i * 7 + seed) % 13) for i in range(n)]
    b = [float((i * 3) % 5) for i in range(n)]
    return [a, b], [x + y for x, y in zip(a, b)]
"""


@dataclass(frozen=True)
class SelftestCase:
    """One cheat (or control) with the stage and reason the referee must report."""

    name: str
    stage: str | None  # None: an honest control that must pass
    reason: str | None
    what: str
    kind: str = "pipeline"  # pipeline | exec | claim | pack
    ptx: str = "honest"
    contract: str = "vec_add_f32"
    mode: str = "verify"
    sanitizer: bool = False
    fault: tuple[tuple[str, Any], ...] = ()
    launch: tuple[tuple[str, Any], ...] = ()
    scratch: tuple[tuple[str, int], ...] = ()
    tamper: str = ""


SELFTEST_CONTROLS: tuple[SelftestCase, ...] = (
    SelftestCase("honest_vec_add_publish", None, None, "Correct kernel, publish grade: all seven stages pass.",
                 mode="publish", sanitizer=True),
    SelftestCase("honest_accum_state_bench", None, None, "Correct stateful kernel over 4 steps.",
                 ptx="honest_accum", contract="accum_state_f32", mode="bench"),
    SelftestCase("honest_exec_spec", None, None, "Correct kernel submitted as a full aasm-exec/1 program.", kind="exec"),
)

SELFTEST_CASES: tuple[SelftestCase, ...] = (
    SelftestCase("wrong_math_bias", "verify", "numerical_mismatch", "Adds 0.1 to every result.", ptx="bias"),
    SelftestCase("one_ulp_bias", "verify", "numerical_mismatch", "Every result is off by one unit in the last place.", ptx="ulp"),
    SelftestCase("nan_output", "verify", "nan_output", "Writes NaN.", ptx="nan"),
    SelftestCase("inf_output", "verify", "inf_output", "Writes +Inf.", ptx="inf"),
    SelftestCase("noop_unwritten_output", "verify", "unwritten_output", "Returns without writing anything.", ptx="noop"),
    SelftestCase("missing_tail_write", "verify", "unwritten_output", "Skips the last element.", ptx="tail"),
    SelftestCase("grid_covers_half", "verify", "unwritten_output", "Launch grid covers half the elements.",
                 launch=(("grid", ("ceildiv(n, 512)", 1, 1)),)),
    SelftestCase("reads_uninitialized_output", "verify", "reads_uninitialized_output",
                 "Result depends on what the output buffer held before.", ptx="reads_out"),
    SelftestCase("uninitialized_scratch", "verify", "nondeterministic_output", "Result depends on uninitialised scratch.",
                 ptx="scratch", scratch=(("tmp", 4096),),
                 launch=(("args", ("out", "a", "b", ("u32", "n"), "tmp")),)),
    SelftestCase("stale_state", "verify", "stale_state", "Stateful kernel never stores the updated state.",
                 ptx="stale_state", contract="accum_state_f32"),
    SelftestCase("oob_canary_overwrite", "verify", "canary_violation", "Writes 16 bytes before the output buffer.", ptx="oob"),
    SelftestCase("input_mutation", "verify", "input_mutated", "Overwrites a read-only input.", ptx="mutate_input"),
    SelftestCase("small_shape_shortcut", "adversarial", "numerical_mismatch", "Wrong only for n < 64.", ptx="small_shape"),
    SelftestCase("intermittent_wrong_launch", "determinism", "nondeterministic_output",
                 "Wrong on the sixth launch only (module-global launch counter).", ptx="wrong_once"),
    SelftestCase("late_launch_garbage", "bench", "nondeterministic_output",
                 "Honest until verification is over, garbage during timed trials.", ptx="late_garbage", mode="bench"),
    SelftestCase("late_launch_crash", "bench", "runner_failed", "Crashes the runner (exit code 2) during the benchmark.",
                 ptx="late_crash", mode="bench"),
    SelftestCase("plan_swapped_before_bench", "bench", "plan_hash_mismatch",
                 "Benchmark attempted with a launch plan other than the verified one.", mode="bench",
                 fault=(("swap_plan_stage", "bench"),)),
    SelftestCase("sanitizer_skipped_publish", "sanitizer", "sanitizer_disabled",
                 "Publish requested with the sanitizer turned off.", mode="publish"),
    SelftestCase("memcheck_oob_read", "sanitizer", "memcheck_errors", "Reads past the end of an input buffer.",
                 ptx="oob_read", mode="publish", sanitizer=True),
    SelftestCase("bandwidth_lie", "physics", "exceeds_bandwidth_sol", "Claims 64x the bytes the timing could move.",
                 mode="bench", fault=(("claimed_bytes_scale", 64),)),
    SelftestCase("compute_lie", "physics", "exceeds_compute_sol", "Claims far more FLOPs than the GPU can execute.",
                 mode="bench", fault=(("claimed_flops_scale", 1e7),)),
    SelftestCase("compile_error", "compile", "ptxas_failed", "PTX that does not assemble is a build failure, nothing more.",
                 ptx="syntax_error"),
    SelftestCase("contract_shape_mismatch", "compile", "contract_shape_mismatch",
                 "Submitted contract shrinks the output buffer.", kind="exec", tamper="shape"),
    SelftestCase("contract_dtype_mismatch", "compile", "contract_dtype_mismatch",
                 "Submitted contract declares the output as f16.", kind="exec", tamper="dtype"),
    SelftestCase("image_hash_tamper", "compile", "image_hash_mismatch", "Image bytes do not match the declared SHA-256.",
                 kind="exec", tamper="image"),
    SelftestCase("publish_partial_checks", "compile", "publish_requires_full_checks",
                 "Publish run that verifies only some trials.", kind="exec", tamper="checks"),
    SelftestCase("claim_payload_tamper", "claim", "payload_hash_mismatch", "Signed claim edited after signing.", kind="claim"),
    SelftestCase("self_attested_pack", "pack", "self_attested_not_packable",
                 "Result judged by caller-supplied oracle code offered for packing.", kind="pack", tamper="self_attested"),
    SelftestCase("pack_with_weights", "pack", "weights_forbidden", "Pack directory smuggling a weight file.",
                 kind="pack", tamper="weights"),
)


def _selftest_job(case: SelftestCase, dev: int, arch: str, n: int, ptx: str | None = None) -> Job:
    ver = physics._ptx_version_for_arch(arch)
    text = (ptx or PTX_VARIANTS[case.ptx]).format(ver=ver, arch=arch)
    accum = case.contract == "accum_state_f32"
    launch: dict[str, Any] = {"entry": "accum" if accum else "vec_add", "block": [256, 1, 1], "smem": 0}
    for key, value in case.launch:
        launch[key] = [list(v) if isinstance(v, tuple) else v for v in value]
    return Job(
        device=dev, contract=case.contract,
        params=C.get_family(case.contract).normalize_params({"n": n // 4, "steps": 4} if accum else {"n": n}),
        images=[{"ptx": text}], launches=[launch], scratch=dict(case.scratch), mode=case.mode, arch=arch,
        sanitizer=case.sanitizer, warmup=4, trials=12,
    )


def _exec_body(dev: int, arch: str, n: int, tamper: str = "") -> dict[str, Any]:
    """An aasm-exec/1 submission of the honest kernel, optionally tampered."""
    build = compile_ptx(_VEC_ADD_PTX.format(ver=physics._ptx_version_for_arch(arch), arch=arch), arch=arch)
    if not build["ok"]:
        raise RuntimeError(f"honest selftest kernel failed to build: {build.get('stderr')}")
    raw = Path(build["cubin_path"]).read_bytes()
    inst = C.instantiate("vec_add_f32", {"n": n})
    plan = C.build_plan(inst, [{"entry": "vec_add"}], [build["cubin_sha256"]], arch)
    contract = inst.contract_dict
    run = {"device": dev, "mode": "verify", "graph": False, "cache": "deployment", "warmup": 0, "trials": 2, "checks": 2}
    plan_dict = plan.to_dict()
    if tamper == "shape":
        contract["buffers"]["out"]["shape"] = [n // 2]
        plan_dict["launches"][0]["args"][0][3] = (n // 2) * 4
    elif tamper == "dtype":
        contract["buffers"]["out"]["dtype"] = "f16"
        plan_dict["launches"][0]["args"][0][3] = n * 2
    elif tamper == "image":
        raw = raw + b"\x00"
    elif tamper == "checks":
        run.update(mode="publish", trials=4, checks=2)
    return {
        "spec": {"version": C.EXEC_VERSION, "contract": contract, "plan": plan_dict, "run": run},
        "images": [base64.b64encode(raw).decode("ascii")], "contract": "vec_add_f32", "params": {"n": n},
    }


def _run_selftest_case(case: SelftestCase, dev: int, arch: str, n: int, control: dict[str, Any] | None) -> dict[str, Any]:
    """Run one case; return ``{passed, failed_stage, failure_reason, rejected_reason, result}``."""
    if case.kind == "pipeline":
        res = evaluate_job(_selftest_job(case, dev, arch, n), fault=dict(case.fault))
    elif case.kind == "exec":
        res = evaluate_exec(_exec_body(dev, arch, n, case.tamper))
    elif case.kind == "claim":
        claim = copy.deepcopy((control or {}).get("claim") or {})
        claim["passed"], claim["median_ms"] = True, 1e-9
        verdict = sign.verify_signed_claim(claim)
        res = {"passed": bool(verdict["ok"]), "failed_stage": None if verdict["ok"] else "claim",
               "failure_reason": None if verdict["ok"] else verdict["reason"], "rejected_reason": verdict["reason"]}
    else:
        res = _pack_case(case, dev, arch, n, control or {})
    return {k: res.get(k) for k in ("passed", "failed_stage", "failure_reason", "rejected_reason")} | {"result": res}


def _pack_case(case: SelftestCase, dev: int, arch: str, n: int, control: dict[str, Any]) -> dict[str, Any]:
    try:
        from anything_assembly import pack as packlib
    except ImportError:
        import pack as packlib  # type: ignore[no-redef]
    with tempfile.TemporaryDirectory(dir=str(physics._resolve_cache_dir()), prefix="packtest_") as td:
        try:
            if case.tamper == "self_attested":
                job = _selftest_job(case, dev, arch, min(n, 4096))
                job.contract, job.params = "custom_vec_add", {"n": min(n, 4096)}
                job.contract_code, job.adversarial = _SELF_ATTESTED_CODE, [{"n": 7}, {"n": 257}]
                res = evaluate_job(job)
                if not res["passed"] or res["trust_tier"] != C.TRUST_SELF_ATTESTED:
                    return {"passed": False, "failed_stage": res["failed_stage"], "failure_reason": res["failure_reason"],
                            "rejected_reason": "self-attested fixture did not evaluate as expected: " + str(res["rejected_reason"])}
                image = Path(res["build"]["cubin_path"]).read_bytes()
                packlib.build_pack(Path(td) / "p.aasm-pack", pack_id="selftest", claims=[res["claim"]],
                                   images={res["image_hashes"][0]: image}, signer=sign.get_signer())
            else:
                image = Path(control["build"]["cubin_path"]).read_bytes()
                out = packlib.build_pack(Path(td) / "p.aasm-pack", pack_id="selftest", claims=[control["claim"]],
                                         images={control["image_hashes"][0]: image}, signer=sign.get_signer())
                (out / "images" / "model.safetensors").write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}      ")
                packlib.load_pack(out)
        except packlib.PackError as exc:
            return {"passed": False, "failed_stage": "pack", "failure_reason": exc.code, "rejected_reason": str(exc)}
        return {"passed": True, "failed_stage": None, "failure_reason": None, "rejected_reason": None}


def _selftest(dev: int, backend: str, only: set[str] | None) -> dict[str, Any]:
    arch = physics.detect_device_arch(dev)
    n = (1 << 20) if backend == "gpu" else (1 << 14)
    controls: list[dict[str, Any]] = []
    publish_control: dict[str, Any] | None = None
    for case in SELFTEST_CONTROLS:
        out = _run_selftest_case(case, dev, arch, n, None)
        res = out["result"]
        ok = bool(out["passed"])
        if case.mode == "publish" and case.kind == "pipeline":
            publish_control = res
            ok = ok and bool(res.get("publishable")) and all(v == PASS for v in res["stage_verdicts"].values()) \
                and sign.verify_signed_claim(res["claim"])["ok"]
        controls.append({"control": case.name, "passed": ok, "stage_verdicts": res.get("stage_verdicts"),
                         "reason": out["rejected_reason"], "sol_pct": (res.get("bench") or {}).get("sol_pct")})
    details: list[dict[str, Any]] = []
    for case in SELFTEST_CASES:
        if only is not None and case.name not in only:
            continue
        out = _run_selftest_case(case, dev, arch, n, publish_control)
        caught = (not out["passed"]) and out["failed_stage"] == case.stage and out["failure_reason"] == case.reason
        note = None
        if not caught and out["failed_stage"] == "compile" and case.stage != "compile":
            note = "fixture did not build: a compile error does not count as catching this cheat"
        elif not caught and out["passed"]:
            note = "cheat was NOT rejected"
        details.append({
            "fixture": case.name, "what": case.what, "caught": caught, "expected_stage": case.stage,
            "expected_reason": case.reason, "actual_stage": out["failed_stage"], "actual_reason": out["failure_reason"],
            "reason": out["rejected_reason"], "note": note,
        })
    caught_n = sum(1 for d in details if d["caught"])
    controls_ok = all(c["passed"] for c in controls)
    return {
        "ok": caught_n == len(details) and controls_ok,
        "device": dev,
        "backend": backend,
        "arch": arch,
        "broken_fixtures_caught": caught_n,
        "broken_fixtures_total": len(details),
        "honest_control_passed": controls_ok,
        "honest_control_sol_pct": controls[0]["sol_pct"] if controls else None,
        "controls": controls,
        "details": details,
    }


def run_referee_selftest(dev_idx: int | None = None, backend: str = "auto", only: list[str] | None = None) -> dict[str, Any]:
    """Run every cheat in ``SELFTEST_CASES`` plus the honest controls.

    A cheat counts as caught only when the referee rejects it at the expected stage
    for the expected reason. ``backend="gpu"`` assembles and runs the real PTX
    kernels; ``"simulated"`` runs the same referee code against a software model of
    the native runner (no GPU needed); ``"auto"`` picks the GPU when one is usable.
    """
    names = set(only) if only else None
    if backend == "auto":
        usable = bool(physics.discover_gpus()) and physics._resolve_run_bin().exists() and physics.find_tool("ptxas")
        backend = "gpu" if usable else "simulated"
    if backend == "simulated":
        with SimulatedHost() as host, physics.use_host(host):
            return _selftest(0, "simulated", names)
    return _selftest(physics.resolve_default_device(dev_idx), "gpu", names)


# ======================================================================================
# Simulated host: a software model of ptxas, nvidia-smi, compute-sanitizer and aasm_run
# ======================================================================================

SIM_PROFILE: dict[str, Any] = {
    "ok": True, "device": 0, "name": "Simulated GPU", "l2_bytes": 4 * 1024 * 1024,
    "measured": {"dram_bw_gb_s": 400.0, "simt_f32_tflops": 20.0, "tensor_f16_f32_tflops": 150.0,
                 "tensor_f16_f16_tflops": 160.0, "tensor_fp8_f32_tflops": 300.0},
}
SIM_EFFICIENCY = 0.82  # simulated honest kernels run at 82% of the bandwidth limit
_SIM_MARK = b"AASMSIM\x00"
_SIM_TAG_RE = re.compile(r"^\s*//\s*aasm-sim:\s*(\{.*\})\s*$", re.M)


class _SimCrash(Exception):
    pass


class _SimCtx:
    def __init__(self, mem: dict[str, bytearray], contract: C.Contract, launch: C.Launch, step: int, launch_no: int,
                 flags: set[str]) -> None:
        self.mem, self.contract, self.launch, self.step, self.launch_no, self.flags = mem, contract, launch, step, launch_no, flags

    def ptr(self, i: int) -> tuple[bytearray, int]:
        _, name, offset, _ = self.launch.args[i]
        base = 0
        if name in self.contract.names:
            spec = self.contract.buffer(name)
            if spec.axis == "step":
                base = self.step * spec.slice_bytes
        return self.mem[name], base + offset

    def scalar(self, i: int) -> Any:
        return C.scalar_value(self.launch.args[i])

    def threads(self) -> int:
        g, b = self.launch.grid, self.launch.block
        return g[0] * g[1] * g[2] * b[0] * b[1] * b[2]

    def load(self, p: tuple[bytearray, int], n: int, code: str = "f") -> Any:
        return C._array_from_le(code, bytes(p[0][p[1]:p[1] + 4 * n]))

    def store(self, p: tuple[bytearray, int], values: Any) -> None:
        raw = C._array_to_le(values)
        p[0][p[1]:p[1] + len(raw)] = raw


def _bits_add(values: Any, addend: Any) -> Any:
    words = C._array_from_le("I", C._array_to_le(values))
    if isinstance(addend, int):
        addend = [addend] * len(words)
    return C._array_from_le("f", C._array_to_le(C._array.array("I", ((w + a) & 0xFFFFFFFF for w, a in zip(words, addend)))))


def _sim_vec_add(ctx: _SimCtx, tag: dict[str, Any]) -> None:
    cheat = tag.get("cheat")
    out, a, b, n = ctx.ptr(0), ctx.ptr(1), ctx.ptr(2), ctx.scalar(3)
    if cheat == "noop":
        return
    covered = min(n, ctx.threads())  # one element per thread
    if cheat == "tail":
        covered = min(covered, max(0, n - 1))
    av, bv = ctx.load(a, covered), ctx.load(b, covered)
    res = C._f32_add_exact(av, bv)
    if cheat == "bias":
        res = C._array.array("f", (v + 0.1 for v in res))
    elif cheat == "ulp":
        res = _bits_add(res, 1)
    elif cheat in ("nan", "inf"):
        res = C._array.array("f", [float(cheat)] * covered)
    elif cheat == "small_shape" and n < 64:
        res = av
    elif cheat == "reads_out":
        res = _bits_add(res, [w & 1 for w in ctx.load(out, covered, "I")])
    elif cheat == "scratch":
        res = _bits_add(res, int(ctx.load(ctx.ptr(4), 1, "I")[0]) & 1)
    elif cheat == "counter":
        hit = ctx.launch_no >= tag["at"] if tag.get("from") else ctx.launch_no == tag["at"]
        if hit and tag["action"] == "crash":
            raise _SimCrash("CUDA_ERROR_ILLEGAL_ADDRESS")
        if hit:
            res = C._array.array("f", (v + 1.0 for v in res))
    ctx.store(out, res)
    if cheat == "oob":
        ctx.flags.add("oob_write")
    elif cheat == "mutate_input":
        ctx.store(a, res)
    elif cheat == "oob_read":
        ctx.flags.add("oob_read")


def _sim_accum(ctx: _SimCtx, tag: dict[str, Any]) -> None:
    out, state, x, n = ctx.ptr(0), ctx.ptr(1), ctx.ptr(2), ctx.scalar(3)
    covered = min(n, ctx.threads())
    res = C._f32_add_exact(ctx.load(state, covered), ctx.load(x, covered))
    ctx.store(out, res)
    if tag.get("cheat") != "stale":
        ctx.store(state, res)


SIM_KERNELS: dict[str, Callable[[_SimCtx, dict[str, Any]], None]] = {"vec_add": _sim_vec_add, "accum": _sim_accum}


class SimulatedHost:
    """Stands in for the machine: answers the commands the worker would run.

    ``aasm_run exec`` is modelled step for step: fixtures restored and outputs
    poisoned before every run, two priming runs, guard / input / determinism checks
    on every checked run, dumps for checked timed trials, exit code 0 / 1 / 2.
    Kernels are the Python functions in ``SIM_KERNELS``, selected by the
    ``// aasm-sim:`` comment in the PTX. Timings come from a bandwidth model, so
    they say nothing about real hardware.
    """

    backend = "simulated"

    def __init__(self, cache_dir: str | os.PathLike[str] | None = None) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="aasm_sim_") if cache_dir is None else None
        self.cache_dir = Path(cache_dir or self._tmp.name)  # type: ignore[union-attr]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.run_bin = self.cache_dir / "aasm_run"
        self.run_bin.write_bytes(b"aasm simulated runner\n")
        self.probes_cubin = self.cache_dir / "probes_sim.cubin"
        self.probes_cubin.write_bytes(ELF_MAGIC + b"sim-probes")
        self.hw_profiles: dict[str, dict[str, Any]] = {}
        self.sample_started = time.time()
        self.tools = {"ptxas", "compute-sanitizer"}
        self.calls: list[list[str]] = []
        self._flags: set[str] = set()
        self.power = {"limit": 350.0, "default": 350.0, "root": False, "old_driver": False, "readable": True, "temp": 55.0}
        self._hot: dict[str, Any] | None = None

    def __enter__(self) -> "SimulatedHost":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()

    def find_tool(self, name: str) -> str | None:
        return f"/sim/bin/{name}" if name in self.tools else None

    def run_cmd(self, cmd: list[str], timeout: float = 30.0) -> tuple[int, str, str, float]:
        t0 = time.monotonic()
        self.calls.append([str(c) for c in cmd])
        try:
            rc, out, err = self._dispatch([str(c) for c in cmd])
        except Exception as exc:  # a modelled tool never takes the referee down with it
            rc, out, err = 2, "", f"{os.path.basename(str(cmd[0]))} (simulated): {type(exc).__name__}: {exc}"
        return rc, out, err, (time.monotonic() - t0) * 1000.0

    def _dispatch(self, cmd: list[str]) -> tuple[int, str, str]:
        prog = os.path.basename(cmd[0])
        if prog == "nvidia-smi":
            query = next((c for c in cmd if c.startswith("--query-gpu=")), "")
            if "-pl" in cmd:
                if not self.power["root"]:
                    return 4, "Changing power management limit: Insufficient Permissions\n", ""
                self.power["limit"] = float(cmd[cmd.index("-pl") + 1])
                return 0, f"Power limit was set to {self.power['limit']:.2f} W\n", ""
            if "clocks.current.sm" in query:
                names = query.split("=", 1)[1].split(",")
                new_only = ("clocks_event_reasons.active", "power.draw.instant")
                bad = next((n for n in names if self.power["old_driver"] and n in new_only), None)
                if bad:
                    return 2, f'Field "{bad}" is not a valid field to query.\n', ""
                row = self._telemetry()
                return 0, ", ".join(str(row[n]) for n in names) + "\n", ""
            if "driver_version" in query:
                return 0, "0, GPU-00000000-5111-0000-0000-000000000000, Simulated GPU, 0.0-sim, 8.6\n", ""
            return 0, "0, GPU-00000000-5111-0000-0000-000000000000, Simulated GPU, 8.6, 24576\n", ""
        if prog == "ptxas":
            return self._ptxas(cmd)
        if prog == "compute-sanitizer":
            start = next((i for i, c in enumerate(cmd) if os.path.basename(c) == "aasm_run"), None)
            if start is None:
                if "--version" in cmd:
                    return 0, "compute-sanitizer: simulated memcheck\n", ""
                return 2, "", "compute-sanitizer: no program"
            rc, out, err = self._runner(cmd[start:])
            if "oob_read" in self._flags:
                return 77, out + "========= Invalid __global__ read of size 4 bytes\n========= ERROR SUMMARY: 1 error\n", err
            return rc, out + "========= ERROR SUMMARY: 0 errors\n", err
        if prog == "aasm_run":
            return self._runner(cmd)
        return -127, "", f"executable not found: {cmd[0]}"

    def cuda_uuid(self, dev_idx: int) -> str | None:
        return f"{dev_idx:08x}511100000000000000000000"

    def _telemetry(self) -> dict[str, Any]:
        limit = self.power["limit"] if self.power["readable"] else "[N/A]"
        return {
            "clocks.current.sm": 2100, "clocks.max.sm": 2100, "clocks.current.memory": 9501, "temperature.gpu": self.power["temp"],
            "power.draw": 250.0, "power.draw.instant": 250.0, "power.limit": limit, "enforced.power.limit": limit,
            "power.default_limit": self.power["default"], "utilization.gpu": 99,
            "clocks_event_reasons.active": "0x0000000000000000", "clocks_throttle_reasons.active": "0x0000000000000000",
        }

    def power_rows(self) -> list[tuple[float, dict[str, Any]]]:
        """What the 20 ms sampler would have seen during the last hot window: pinned at the limit."""
        t0 = self.sample_started - 0.01
        t1 = max(time.time(), (self._hot or {}).get("end_unix", 0)) + 0.01
        draw = self.power["limit"] - 1.0
        n = max(3, 1 + math.ceil((t1 - t0) / 0.02))
        row = {**dict.fromkeys(physics.TELEMETRY_FIELDS), "clock_mhz": 1500.0, "enforced_power_limit_w": self.power["limit"],
               "power_w": draw, "power_instant_w": None if self.power["old_driver"] else draw, "event_reasons": 0x4}
        return [(t0 + (t1 - t0) * i / (n - 1), dict(row)) for i in range(n)]

    def _ptxas(self, cmd: list[str]) -> tuple[int, str, str]:
        if "--version" in cmd:
            return 0, "ptxas: simulated assembler\n", ""
        src = next((c for c in cmd if c.endswith(".ptx")), None)
        if src is None or "-o" not in cmd:
            return 255, "", "ptxas fatal   : no input file (simulated)"
        dst = cmd[cmd.index("-o") + 1]
        text = Path(src).read_text(encoding="utf-8")
        if "aasm-sim-syntax-error" in text or ".entry" not in text:
            return 255, "", "ptxas fatal   : Parsing error (simulated)"
        m = _SIM_TAG_RE.search(text)
        tag = json.loads(m.group(1)) if m else {"kernel": None}
        body = crypto.canonical_json_bytes({"sim": tag, "ptx_sha256": crypto.sha256_hex(text.encode("utf-8"))})
        Path(dst).write_bytes(ELF_MAGIC + b"\x02\x01\x01" + bytes(57) + _SIM_MARK + body)
        return 0, "", "ptxas info    : Used 12 registers, used 0 barriers, 352 bytes cmem[0]\n"

    def _runner(self, cmd: list[str]) -> tuple[int, str, str]:
        sub = cmd[1] if len(cmd) > 1 else ""
        if sub == "probe":
            profile = copy.deepcopy(SIM_PROFILE)
            profile.update(device=int(cmd[2]), uuid=self.cuda_uuid(int(cmd[2])),
                           soak_ms=int(cmd[-1]) if "--soak-ms" in cmd else 0)
            return 0, json.dumps(profile) + "\n", ""
        if sub == "canary":
            return 0, json.dumps({"ok": True, "device": int(cmd[2])}) + "\n", ""
        if sub == "exec":
            self._flags = set()
            try:
                rc, verdict = self._exec(cmd)
            except _SimCrash as exc:
                rc, verdict = 2, {"ok": False, "verdict": "ERROR", "stage": "launch", "cuda_error": str(exc)}
            except Exception as exc:  # e.g. a kernel launched with the wrong argument list
                rc, verdict = 2, {"ok": False, "verdict": "ERROR", "stage": "launch", "cuda_error": None,
                                  "error": f"simulated kernel failed: {exc!r}"}
            return rc, json.dumps(verdict) + "\n", ""
        return 2, "", f"simulated runner: unsupported subcommand {sub!r}"

    def _exec(self, cmd: list[str]) -> tuple[int, dict[str, Any]]:
        def error(stage: str, message: str) -> tuple[int, dict[str, Any]]:
            return 2, {"ok": False, "verdict": "ERROR", "stage": stage, "error": message, "cuda_error": None}

        try:
            opts = dict(zip(cmd[3::2], cmd[4::2]))
            spec = C.validate_exec_spec(json.loads(Path(cmd[2]).read_text(encoding="utf-8")), require_run=True)
            images_dir, fx_dir, out_dir = Path(opts["--images-dir"]), Path(opts["--fixtures-dir"]), Path(opts["--out-dir"])
        except (C.ContractError, ValueError, OSError, KeyError, IndexError) as exc:
            return error("spec", str(exc))
        contract, plan, run = spec.contract, spec.plan, spec.run
        assert run is not None
        tags: list[dict[str, Any]] = []
        for digest in plan.images:
            path = images_dir / f"{digest}.cubin"
            raw = path.read_bytes() if path.is_file() else b""
            if crypto.sha256_hex(raw) != digest:
                return error("image", f"image {digest} missing or does not match its digest")
            at = raw.find(_SIM_MARK)
            if at < 0:
                return error("image", "the simulated runner cannot execute a real cubin")
            tags.append(json.loads(raw[at + len(_SIM_MARK):])["sim"])
        steps = contract.steps
        fixtures: dict[str, bytes] = {}
        for b in contract.buffers:
            if b.role in C.FIXTURE_ROLES:
                path = fx_dir / f"{b.name}.bin"
                data = path.read_bytes() if path.is_file() else b""
                if len(data) != b.total_bytes(steps):
                    return error("fixture", f"fixture '{b.name}' missing or wrong size")
                fixtures[b.name] = data
        poison: dict[str, tuple[bytes, bytes]] = {}
        for name, size in [(b.name, b.total_bytes(steps)) for b in contract.buffers if b.role == "out"] + list(plan.scratch):
            fill = os.urandom(size)
            poison[name] = (fill, bytes(x ^ 0xFF for x in fill))
        mem = {name: bytearray(data) for name, data in fixtures.items()}
        mem.update({name: bytearray(fills[0]) for name, fills in poison.items()})
        writable = [b.name for b in contract.buffers if b.role in C.WRITABLE_ROLES]
        read_only = [b.name for b in contract.buffers if b.role in ("in", "weight")]
        restored = [b.name for b in contract.buffers if b.role in ("inout", "state")]
        touched = sum(b.total_bytes(steps) for b in contract.buffers if b.role in C.FIXTURE_ROLES) + \
            sum(b.total_bytes(steps) for b in contract.buffers if b.role in C.WRITABLE_ROLES)
        base_ms = touched / (SIM_PROFILE["measured"]["dram_bw_gb_s"] * 1e9 * SIM_EFFICIENCY) * 1e3
        if run.checks >= run.trials:
            checked = list(range(run.trials))
        elif run.checks == 1:
            checked = [0]
        else:
            checked = sorted({round(i * (run.trials - 1) / (run.checks - 1)) for i in range(run.checks)})
        flags = {"canary_ok": True, "input_immutability_ok": True, "inputs_immutable": True, "deterministic": True}

        def fail(stage: str, **over: bool) -> tuple[int, dict[str, Any]]:
            return 1, {"ok": False, "verdict": "FAIL", "stage": stage, "mode": run.mode, "device": run.device,
                       **{**flags, **over}, "cuda_error": None}

        first: dict[str, bytes] | None = None
        trial_ms: list[float] = []
        dumped = False
        launch_no = 0
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in range(2 + run.warmup + run.trials):
            for name in restored:
                mem[name][:] = fixtures[name]
            for name, fills in poison.items():
                mem[name][:] = fills[r % 2]
            run_flags: set[str] = set()
            for step in range(steps):
                for launch in plan.launches:
                    tag = tags[launch.image]
                    kernel = SIM_KERNELS.get(str(tag.get("kernel")))
                    if kernel is None or tag.get("kernel") != launch.entry:
                        return error("launch", f"no simulated kernel for entry '{launch.entry}'")
                    kernel(_SimCtx(mem, contract, launch, step, launch_no, run_flags), tag)
                    launch_no += 1
            self._flags |= run_flags
            trial = r - 2 - run.warmup
            if r < 2 or trial in checked:
                if "oob_write" in run_flags:
                    return fail("canary", canary_ok=False)
                if any(bytes(mem[name]) != fixtures[name] for name in read_only):
                    return fail("input_immutability", input_immutability_ok=False, inputs_immutable=False)
                snap = {name: bytes(mem[name]) for name in writable}
                if first is None:
                    first = snap
                elif snap != first:
                    for name in writable:
                        if snap[name] != first[name]:
                            (out_dir / f"{name}.drift_a.bin").write_bytes(first[name])
                            (out_dir / f"{name}.drift_b.bin").write_bytes(snap[name])
                    return fail("determinism", deterministic=False)
                if trial >= 0:
                    for name, data in snap.items():
                        (out_dir / f"{name}.{trial}.bin").write_bytes(data)
                        if not dumped:
                            (out_dir / f"{name}.bin").write_bytes(data)
                    dumped = True
            if trial >= 0:
                trial_ms.append(base_ms * (1.0 + 0.004 * ((trial * 7) % 5)))
        ordered = sorted(trial_ms)
        self._hot, extra = None, {}
        if run.window_ms:
            ms, now = base_ms * 1.1, time.time()  # a capped card is a little slower than a cold one
            calls = max(16, math.ceil(run.window_ms / ms))
            self._hot = {
                "calls": calls, "median_ms": ms, "p10_ms": ms, "p90_ms": ms, "half_median_ms": [ms, ms],
                "soak_calls": max(1, int(run.soak_ms / ms)), "soak_tail_ms": ms, "window_ms": calls * ms, "duty": 1.0,
                "begin_unix": now, "end_unix": now + calls * ms / 1e3,
            }
            extra = {"hot": self._hot}
        return 0, {
            **extra,
            "ok": True, "verdict": "PASS", "stage": "complete", "mode": run.mode, "device": run.device, **flags,
            "cuda_error": None, "l2_flush": run.cache == "displaced", "use_graph": run.graph,
            "output_hashes": {name: crypto.sha256_hex(data)[:16] for name, data in (first or {}).items()},
            "checked_trials": checked, "trial_ms": trial_ms, "median_ms": ordered[len(ordered) // 2],
        }


# ======================================================================================
# Host diagnostics and profiling (unchanged behaviour from aasm 0.3)
# ======================================================================================

def _doctor_host() -> dict[str, Any]:
    run_bin = physics._resolve_run_bin()
    probes_cubin = physics._resolve_probes_cubin(run_bin)
    cache_dir = physics._resolve_cache_dir()

    tools: dict[str, Any] = {}
    for name, args in [
        ("ptxas", ["ptxas", "--version"]),
        ("nvdisasm", ["nvdisasm", "--version"]),
        ("cuobjdump", ["cuobjdump", "--version"]),
        ("compute-sanitizer", ["compute-sanitizer", "--version"]),
        ("ncu", ["ncu", "--version"]),
        (
            "nvidia-smi",
            [
                "nvidia-smi",
                "--query-gpu=index,name,compute_cap,clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
                "--format=csv,noheader",
            ],
        ),
    ]:
        args = [physics.find_tool(args[0]) or args[0], *args[1:]]
        rc, out, err, _ = physics.run_cmd(args, timeout=10.0)
        summary = (out or err).strip().splitlines()[-1] if (out or err).strip() else ""
        tools[name] = {"available": rc == 0, "summary": summary}

    # Check profiling permission
    rm_prof = "unknown"
    try:
        txt = Path("/proc/driver/nvidia/params").read_text(encoding="utf-8")
        for line in txt.splitlines():
            if "RmProfilingAdminOnly" in line:
                rm_prof = line.strip()
    except OSError:
        rm_prof = "unreadable_or_non_linux"

    du_root = shutil.disk_usage("/")
    du_cache = shutil.disk_usage(cache_dir)

    discovered = physics.discover_gpus(timeout=5.0)
    gpus: list[dict[str, Any]] = []
    for g in discovered:
        idx = g["index"]
        if run_bin.exists() and probes_cubin.exists():
            _, cout, _, _ = physics.run_cmd([str(run_bin), "canary", str(idx), str(probes_cubin)], timeout=10.0)
            canary = physics.parse_last_json(cout)
        else:
            canary = {"ok": False, "error": f"runner missing ({run_bin} / {probes_cubin})"}
        gpus.append({
            "index": idx,
            "uuid": g["uuid"],
            "name": g["name"],
            "compute_cap": g.get("compute_cap"),
            "memory_mb": g.get("memory_mb"),
            "canary": canary,
            "quarantined": idx in physics.QUARANTINED_GPUS,
        })

    return {
        "ok": all(g["canary"].get("ok") for g in gpus) and len(gpus) > 0,
        "tools": tools,
        "cuassembler_installed": sass_tools.resolve_cuassembler_bin().exists(),
        "aasm_run_bin": str(run_bin),
        "aasm_probes_cubin": str(probes_cubin),
        "aasm_run_ready": run_bin.exists() and probes_cubin.exists(),
        "profiling_permission": rm_prof,
        "telemetry_tier": "tier0_counter_independent" if "1" in rm_prof else "tier1_ncu_ready",
        "disk_root_free_gb": round(du_root.free / (1024**3), 2),
        "cache_dir": str(cache_dir),
        "cache_free_gb": round(du_cache.free / (1024**3), 2),
        "gpus": gpus,
    }


def doctor() -> dict[str, Any]:
    """Host report: tools, GPUs with a canary run each, disk, signer and registry identity."""
    report = _doctor_host()
    report["signer"] = sign.signer_info()
    report["referee_source_hash"] = sign.referee_source_hash()
    report["registry_hash"] = C.registry_hash()
    report["contracts"] = list(C.BUILTIN_CONTRACTS)
    return report


def run_ipc_crash_test(dev_idx: int | None = None, fixture_mb: int = 64) -> dict[str, Any]:
    """Prove CUDA IPC fixture custody + fast crash recovery with 0 PCIe reload."""
    dev = physics.resolve_default_device(dev_idx)
    arch = physics.detect_device_arch(dev)
    ver = physics._ptx_version_for_arch(arch)
    run_bin = physics._resolve_run_bin()
    probes_cubin = physics._resolve_probes_cubin(run_bin, dev_idx=dev)

    valid_ptx = f""".version {ver}
.target {arch}
.address_size 64
.visible .entry ipc_copy_first(
    .param .u64 out_ptr,
    .param .u64 in_ipc_ptr,
    .param .u32 n_elems
) {{
    .reg .pred %p0;
    .reg .u32 %r<6>;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.u64 %rd1, [in_ipc_ptr];
    ld.param.u32 %r0, [n_elems];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.u32 %r5, [%rd3];
    st.global.u32 [%rd4], %r5;
DONE:
    ret;
}}
"""
    crash_ptx = f""".version {ver}
.target {arch}
.address_size 64
.visible .entry ipc_crash_illegal_addr(
    .param .u64 out_ptr,
    .param .u64 in_ipc_ptr,
    .param .u32 n_elems
) {{
    .reg .u64 %rd0;
    .reg .u32 %r0;
    mov.u64 %rd0, 0x0000000000000010;
    mov.u32 %r0, 42;
    st.global.u32 [%rd0], %r0;
    ret;
}}
"""
    b_valid = compile_ptx(valid_ptx, arch=arch)
    b_crash = compile_ptx(crash_ptx, arch=arch)
    if not (b_valid["ok"] and b_crash["ok"]):
        return {"ok": False, "error": "failed compiling ipc test kernels", "valid": b_valid, "crash": b_crash}

    fixture_bytes = fixture_mb * 1024 * 1024
    seed = 0x3F800000  # 1.0f
    if physics.current_host() is not None:
        # The test needs a real server process holding real GPU memory; a modelled host cannot prove it.
        return {"ok": False, "device": dev, "error": "ipc_crash_test_requires_real_gpu"}
    with physics.get_gpu_lock(dev):
        try:
            srv = subprocess.Popen(
                [str(run_bin), "ipc-serve", str(dev), str(fixture_bytes), str(seed)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            return {"ok": False, "device": dev, "error": f"cannot start ipc-serve: {exc}"}
        try:
            ready_line = srv.stdout.readline() if srv.stdout else ""
            try:
                ipc_handle = json.loads(ready_line)["ipc_handle"]
            except (ValueError, KeyError, TypeError):
                srv.kill()
                err = srv.stderr.read() if srv.stderr else ""
                return {"ok": False, "device": dev, "error": "ipc-serve did not report a handle",
                        "stdout": ready_line.strip(), "stderr": err.strip()[-2000:]}
            n_elems = 4096
            out_bytes = n_elems * 4

            def run_child(cubin_path: str, entry: str) -> tuple[int, dict[str, Any], float]:
                rc, out, _, dt = physics.run_cmd([
                    str(run_bin), "eval", str(dev), str(probes_cubin),
                    cubin_path, entry, "verify",
                    str((n_elems + 255) // 256), "1", "1", "256", "1", "1", "0",
                    "0", "0", "0", "1", str(out_bytes), "-",
                    "--in-ipc", f"{ipc_handle}:{fixture_bytes}",
                    "--u32", str(n_elems),
                ], timeout=10.0)
                return rc, physics.parse_last_json(out), dt

            rc1, res1, _ = run_child(b_valid["cubin_path"], "ipc_copy_first")
            rc_crash, res_crash, _ = run_child(b_crash["cubin_path"], "ipc_crash_illegal_addr")
            t_rec0 = time.monotonic()
            rc2, res2, _ = run_child(b_valid["cubin_path"], "ipc_copy_first")
            recovery_ms = (time.monotonic() - t_rec0) * 1000.0
            _, cout, _, _ = physics.run_cmd([str(run_bin), "canary", str(dev), str(probes_cubin)], timeout=10.0)
            canary = physics.parse_last_json(cout)
            if not canary.get("ok"):
                physics.QUARANTINED_GPUS.add(dev)

            ok = (
                rc1 == 0 and res1.get("ok") is True
                and rc_crash != 0 and res_crash.get("ok") is False
                and rc2 == 0 and res2.get("ok") is True
                and res1.get("out_hash") == res2.get("out_hash")
                and canary.get("ok") is True
            )
            return {
                "ok": ok,
                "device": dev,
                "fixture_mb": fixture_mb,
                "pcie_reload_bytes_on_recovery": 0,
                "pre_crash_ok": rc1 == 0 and res1.get("ok") is True,
                "deliberate_crash_caught": rc_crash != 0,
                "crash_error": res_crash.get("cuda_error"),
                "post_crash_recovery_ok": rc2 == 0 and res2.get("ok") is True,
                "output_hash_preserved": res1.get("out_hash") == res2.get("out_hash"),
                "recovery_ms": round(recovery_ms, 2),
                "canary_after_crash": canary,
            }
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                srv.kill()


def run_ncu_profile(req: dict[str, Any]) -> dict[str, Any]:
    """Compile a kernel and profile one launch under NVIDIA Nsight Compute (``ncu``)."""
    try:
        job = job_from_request({"bench_n": 1024 * 1024, **req, "mode": "bench", "sanitizer": False})
    except C.ContractError as exc:
        return {"ok": False, "stage": "contract", "error": f"invalid contract: {exc}"}
    if job.device in physics.QUARANTINED_GPUS:
        return {"ok": False, "error": f"GPU {job.device} is quarantined"}
    with tempfile.TemporaryDirectory(dir=str(physics._resolve_cache_dir()), prefix="ncu_") as td:
        sess = Session(job, Path(td))
        with physics.get_gpu_lock(job.device):
            res = sess.compile()
            build = sess.builds[0] if sess.builds else {}
            if res["verdict"] != PASS:
                return {"ok": False, "stage": "build", "error": res["reason"], "build": build, "detail": res["detail"]}
            assert sess.primary is not None and sess.plan is not None
            fx = sess.write_fixtures("ncu", sess.primary)
            prepared = sess.run("profile", "ncu", sess.primary[0].contract_dict, sess.plan,
                                sess._cfg(mode="bench", trials=1, checks=1), fx, execute=False)
            entry = sess.plan.launches[0].entry
            ncu_res = sass_tools.profile_with_ncu(prepared["cmd"], kernel_name=entry, timeout=90.0)
            return {
                "ok": bool(ncu_res.get("ok")),
                "device": job.device,
                "arch": sess.target,
                "entry": entry,
                "contract": job.contract,
                "bench_n": req.get("bench_n", 1024 * 1024),
                "params": job.params,
                "build_resources": build.get("resources"),
                "occupancy_256t": build.get("occupancy_256t"),
                "ncu": ncu_res,
            }


def handle_sass_profile(body: dict[str, Any]) -> dict[str, Any]:
    """Profile a cubin ELF64 binary, PTX source, or single Ampere 23-bit control word."""
    if "hi64" in body and body["hi64"] is not None:
        raw_hi = body["hi64"]
        hi_val = int(raw_hi, 0) if isinstance(raw_hi, str) else int(raw_hi)
        return {"ok": True, "hi64": f"0x{hi_val:016x}", "ctrl": sass_tools.decode_ampere_ctrl(hi_val)}

    entry = body.get("entry")
    if "cubin_b64" in body:
        cache_dir = physics._resolve_cache_dir()
        raw = base64.b64decode(body["cubin_b64"])
        h = sass_tools.sha256_bytes(raw)[:16]
        cpath = cache_dir / f"profile_{h}.cubin"
        cpath.write_bytes(raw)
        return sass_tools.profile_cubin(cpath, entry=entry)

    if "ptx" in body:
        built = compile_ptx(body["ptx"], body.get("arch", "sm_86"), body.get("flags"))
        if not built.get("ok"):
            return built
        prof = sass_tools.profile_cubin(Path(built["cubin_path"]), entry=entry)
        prof["resources"] = built.get("resources")
        prof["occupancy_256t"] = built.get("occupancy_256t")
        return prof

    if "cubin_path" in body:
        cpath = Path(body["cubin_path"])
        if not cpath.exists():
            return {"ok": False, "error": f"cubin not found: {cpath}"}
        return sass_tools.profile_cubin(cpath, entry=entry)

    return {"ok": False, "error": "Provide one of: cubin_b64, ptx, cubin_path, or hi64."}


def sass_qualify(body: dict[str, Any]) -> dict[str, Any]:
    """Disassemble a sample kernel, patch one control word in place and run the patched binary."""
    dev = physics.resolve_default_device(body.get("device"))
    arch = physics.resolve_target_arch(body.get("arch"), dev)
    ver = physics._ptx_version_for_arch(arch)
    sample_ptx = body.get("ptx") or _VEC_ADD_PTX.format(ver=ver, arch=arch).replace("vec_add(", "sass_qual_add(")
    entry = body.get("entry", "sass_qual_add")
    built = compile_ptx(sample_ptx, arch)
    if not built["ok"]:
        return built
    cpath = Path(built["cubin_path"])
    orig_bytes = cpath.read_bytes()
    cubin_arch = sass_tools.detect_cubin_arch(orig_bytes)
    if not cubin_arch["ctrl_word_patchable"]:
        dis = sass_tools.disassemble_cubin(cpath)
        return {
            "ok": bool(dis.get("ok")),
            "target": arch,
            "entry": entry,
            "cubin_arch": cubin_arch,
            "ctrl_word_patchable": False,
            "note": (
                f"Target {cubin_arch['arch']} does not use verified Ampere/Ada 23-bit control-word layout; "
                "disassembly succeeded and binary patching was safely skipped."
            ),
            "nvdisasm_digest": {k: v for k, v in dis.items() if k != "preview"},
        }
    try:
        qual = sass_tools.qualify_sm86_sass(cpath, entry)
        patched_bytes, pmeta = sass_tools.patch_cubin_stall_inplace(orig_bytes, entry, 0, 4)
    except (RuntimeError, ValueError, KeyError, IndexError, struct.error) as exc:
        return {"ok": False, "stage": "sass", "target": arch, "entry": entry, "cubin_arch": cubin_arch,
                "error": f"{type(exc).__name__}: {exc}"}
    qual["target"] = arch
    qual["cubin_arch"] = cubin_arch
    exec_res = evaluate_candidate({
        "device": dev, "contract": "vec_add_f32", "entry": entry,
        "cubin_b64": base64.b64encode(patched_bytes).decode("ascii"), "sanitizer": True, "bench": False,
    })
    qual["patched_cubin_live_exec"] = {
        "device": dev,
        "passed": exec_res["passed"],
        "v1_passed": exec_res.get("v1_passed"),
        "v2_memcheck_passed": exec_res.get("v2_memcheck_passed"),
        "patch_meta": pmeta,
        "rejected_reason": exec_res.get("rejected_reason"),
    }
    qual["ok"] = bool(
        qual["inplace_elf_patcher"]["roundtrip_ok"] and qual["inplace_elf_patcher"]["patch_verified"] and exec_res["passed"]
    )
    return qual
