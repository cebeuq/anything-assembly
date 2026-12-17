"""HTTP front end of the aasm GPU worker.

Binds to 127.0.0.1:7420 by default (``AASM_BIND_HOST`` / ``AASM_PORT``). This file
only routes: judging lives in ``referee.py``, hardware in ``physics.py``, keys in
``sign.py``.

If ``AASM_WORKER_TOKEN`` is set (or ``--token`` given) every endpoint except
``GET /health`` needs ``Authorization: Bearer <token>``.

GET   /health  /doctor  /contracts  /pubkey
POST  /hw/probe  /build  /referee/eval  /referee/selftest  /eval-batch  /exec
      /pack/verify  /claim/verify  /ncu/profile  /sass/profile  /sass/qualify
      /ipc/crash-test
"""

from __future__ import annotations

import argparse
import base64
import contextvars
import hmac
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):  # started as a script: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from anything_assembly import contracts, crypto
from anything_assembly.worker import WORKER_VERSION, baseline, physics, referee, sign  # noqa: F401

# ---- names kept for callers of aasm <= 0.3 -------------------------------------------------
from anything_assembly.worker.physics import (  # noqa: E402,F401
    _FP8_PROBE_SNIPPET,
    GPU_LOCKS,
    HW_PROFILES,
    QUARANTINED_GPUS,
    _ptx_version_for_arch,
    _resolve_cache_dir,
    _resolve_probes_cubin,
    _resolve_probes_ptx,
    _resolve_run_bin,
    detect_device_arch,
    discover_gpu_indices,
    discover_gpus,
    get_gpu_lock,
    parse_last_json,
    probe_gpu,
    resolve_default_device,
    resolve_device_list,
    resolve_target_arch,
    run_cmd,
)
from anything_assembly.worker.referee import (  # noqa: E402,F401
    compile_ptx,
    doctor,
    eval_batch_parallel,
    evaluate_candidate,
    evaluate_exec,
    handle_sass_profile,
    run_ipc_crash_test,
    run_ncu_profile,
    run_referee_selftest,
    sass_qualify,
)

VERSION = WORKER_VERSION
TOKEN_ENV = "AASM_WORKER_TOKEN"
MAX_BODY_BYTES = 256 * 1024 * 1024
BUILTIN_CONTRACTS: tuple[str, ...] = contracts.BUILTIN_CONTRACTS + tuple(contracts.LEGACY_ALIASES)


def sign_claim(payload: dict[str, Any]) -> str:
    """Short identifier of an Ed25519 signature over ``payload`` (was an HMAC prefix in 0.3)."""
    return sign.legacy_short_sig(crypto.sign_document(payload, sign.get_signer()))


def make_contract_inputs(contract: str, n: int, seed: int) -> tuple[list[Any], Any, dict[str, Any]]:
    """Inputs, reference output and metadata of a built-in contract at legacy size ``n``.

    Arrays are ``contracts.TypedArray`` objects (``dtype``, ``shape``, ``tobytes()``).
    """
    family = contracts.get_family(contract)
    inst = family.instantiate(family.legacy_params(int(n)))
    inputs = inst.make_inputs(int(seed))
    expected = inst.reference(inputs)
    policy = inst.buffer_policy("out") if "out" in expected else {"atol": 0.0, "rtol": 0.0}
    args = inst.default_args() if inst._default_args else []
    ordered = [inputs[a[1]] for a in args if isinstance(a, list) and a[0] == "ptr" and a[1] in inputs]
    plan_args = contracts.build_plan(inst, [{"entry": "k", "grid": [1, 1, 1]}], ["0" * 64], "sm_86").launches[0].args if args else ()
    meta = {
        "scalars": [(a[0], contracts.scalar_value(a)) for a in plan_args if a[0] in ("u32", "i32", "f32", "u64", "i64", "f64")],
        "max_abs_tol": policy["atol"],
        "rel_tol": policy["rtol"],
        "compulsory_bytes": inst.read_bytes() + inst.write_bytes(),
        "flops": inst.flops,
    }
    return ordered or list(inputs.values()), expected.get("out") or next(iter(expected.values())), meta


def compute_error_metrics(got: Any, ref: Any) -> dict[str, Any]:
    """Full-precision error summary of ``got`` against ``ref`` (exact shape and dtype)."""
    rep = contracts.compare_arrays(got, ref, atol=float("0"), rtol=0.0, nonfinite_policy="match_exact")
    return {
        "max_abs": rep["max_abs"],
        "max_rel": rep["max_rel"],
        "nan_or_inf_mismatch": rep["reason"] in ("nan_output", "inf_output", "nonfinite_mismatch"),
        "shape_or_dtype_mismatch": rep["reason"] in ("shape_mismatch", "dtype_mismatch"),
        "worst_idx": rep["worst_index"],
        "bit_exact": rep["bit_exact"],
    }


def compile_custom_contract(contract_code: str, contract_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Wrap caller-supplied oracle code. It runs in a separate process and is always ``self-attested``."""
    spec = dict(contract_spec or {})

    def generator(n: int, seed: int) -> tuple[list[Any], Any, dict[str, Any]]:
        inst, inputs, expected, _ = contracts.self_attested_instance("custom", contract_code, int(n), int(seed), spec)
        policy = inst.buffer_policy("out")
        meta = {"scalars": spec.get("scalars", [["u32", int(n)]]), "max_abs_tol": policy["atol"], "rel_tol": policy["rtol"],
                "compulsory_bytes": inst.read_bytes() + inst.write_bytes()}
        return list(inputs.values()), expected["out"], meta

    return {
        "generator": generator,
        "test_shapes": [int(s) for s in (spec.get("test_shapes") or contracts._SWEEP_1D)],
        "trust_tier": contracts.TRUST_SELF_ATTESTED,
    }


# ---- endpoint bodies -----------------------------------------------------------------------


def health() -> dict[str, Any]:
    return {
        "ok": True,
        "service": "anything-assembly-worker",
        "version": VERSION,
        "gpus_detected": len(physics.discover_gpus()),
        "default_arch": physics.detect_device_arch(),
    }


def list_contracts() -> dict[str, Any]:
    return {"ok": True, "registry_hash": contracts.registry_hash(), "contracts": contracts.list_contracts(),
            "legacy_aliases": dict(contracts.LEGACY_ALIASES)}


def pubkey() -> dict[str, Any]:
    return {"ok": True, **sign.signer_info(), "referee_source_hash": sign.referee_source_hash()}


def hw_probe(body: dict[str, Any]) -> dict[str, Any]:
    try:
        soak_ms = physics.check_soak_ms(body.get("soak_ms") or 0)
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "devices": []}
    devs = physics.resolve_device_list(body.get("devices"))
    if not devs:
        return {"ok": False, "error": "No NVIDIA GPUs discovered via nvidia-smi.", "devices": []}
    jobs = [(contextvars.copy_context(), d) for d in devs]  # pool threads keep the caller's host override
    with ThreadPoolExecutor(max_workers=len(devs)) as ex:
        res = list(ex.map(lambda job: job[0].run(physics.probe_gpu, job[1], soak_ms=soak_ms), jobs))
    return {"ok": all(r.get("ok") for r in res), "soak_ms": soak_ms, "devices": res}


def build(body: dict[str, Any]) -> dict[str, Any]:
    return referee.compile_ptx(body["ptx"], body.get("arch", "auto"), body.get("flags"))


def selftest(body: dict[str, Any]) -> dict[str, Any]:
    return referee.run_referee_selftest(body.get("device"), backend=str(body.get("backend", "auto")), only=body.get("only"))


def ipc_crash_test(body: dict[str, Any]) -> dict[str, Any]:
    return referee.run_ipc_crash_test(body.get("device"), int(body.get("fixture_mb", 64)))


def claim_verify(body: dict[str, Any]) -> dict[str, Any]:
    """Verify a signed claim; optionally check the raw evidence it was computed from."""
    claim = body.get("claim")
    res = sign.verify_signed_claim(claim, body.get("trusted_keys") or None)
    res["referee_source_matches"] = isinstance(claim, dict) and claim.get("referee_source_hash") == sign.referee_source_hash()
    if "evidence" in body and isinstance(claim, dict):
        res["evidence_matches"] = sign.evidence_hash(body["evidence"]) == claim.get("raw_evidence_hash")
        res["ok"] = bool(res["ok"] and res["evidence_matches"])
        if not res["evidence_matches"] and res["reason"] == "verified":
            res["reason"] = "evidence_hash_mismatch"
    if res["ok"] and isinstance(claim, dict):
        res["claim_summary"] = {k: claim.get(k) for k in (
            "contract", "params", "mode", "passed", "publishable", "trust_tier", "stage_verdicts", "gpu_uuid", "driver",
            "median_ms", "sol_pct", "power", "hot", "repeat_checks")}
    return res


def pack_verify(body: dict[str, Any]) -> dict[str, Any]:
    """Verify a pack given by ``path`` (on this host) or ``pack_b64`` (a .tar.gz). ``rerun: true`` re-executes it."""
    from anything_assembly import pack as packlib

    trusted = body.get("trusted_keys") or sorted(sign.trusted_project_keys()) or None

    def check(path: str) -> dict[str, Any]:
        if body.get("rerun"):
            rep = packlib.verify_pack_rerun(path, device=body.get("device"), mode=str(body.get("mode", "verify")))
            rep["trusted"] = packlib.verify_pack_signatures(path, trusted)
            return rep
        return packlib.verify_pack_signatures(path, trusted)

    if body.get("pack_b64"):
        with tempfile.TemporaryDirectory(dir=str(physics._resolve_cache_dir()), prefix="pack_") as td:
            path = os.path.join(td, "pack.tar.gz")
            with open(path, "wb") as fh:
                fh.write(base64.b64decode(body["pack_b64"]))
            return check(path)
    return check(str(body["path"]))


GET_ROUTES: dict[str, Callable[[], dict[str, Any]]] = {
    "/health": health,
    "/doctor": referee.doctor,
    "/contracts": list_contracts,
    "/pubkey": pubkey,
}
POST_ROUTES: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "/hw/probe": hw_probe,
    "/build": build,
    "/ncu/profile": referee.run_ncu_profile,
    "/sass/profile": referee.handle_sass_profile,
    "/sass/qualify": referee.sass_qualify,
    "/ipc/crash-test": ipc_crash_test,
    "/referee/eval": referee.evaluate_candidate,
    "/referee/selftest": selftest,
    "/eval-batch": referee.eval_batch_parallel,
    "/exec": referee.evaluate_exec,
    "/pack/verify": pack_verify,
    "/claim/verify": claim_verify,
}
PUBLIC_PATHS = frozenset({"/health"})


class WorkerHandler(BaseHTTPRequestHandler):
    server_version = f"aasm-worker/{VERSION}"
    token: str | None = None  # set by make_server(); falls back to AASM_WORKER_TOKEN

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # quiet structured responses

    def _send(self, code: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(raw)

    def _authorized(self, path: str) -> bool:
        token = self.token if self.token is not None else os.environ.get(TOKEN_ENV)
        if not token or path in PUBLIC_PATHS:
            return True
        header = self.headers.get("Authorization", "")
        scheme, _, given = header.partition(" ")
        return scheme.lower() == "bearer" and hmac.compare_digest(given.strip().encode(), token.encode())

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_BODY_BYTES:
            raise OverflowError(f"request body over {MAX_BODY_BYTES} bytes")
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        return body

    def _dispatch(self, method: str) -> None:
        path = self.path.split("?", 1)[0]
        if not self._authorized(path):
            self._send(401, {"ok": False, "error": "unauthorized: send 'Authorization: Bearer <token>'"},
                       {"WWW-Authenticate": "Bearer"})
            return
        try:
            if method == "GET":
                handler = GET_ROUTES.get(path)
                if handler is None:
                    self._send(404, {"ok": False, "error": f"unknown GET {path}"})
                    return
                if path == "/health":
                    token = self.token if self.token is not None else os.environ.get(TOKEN_ENV)
                    self._send(200, {**handler(), "auth_required": bool(token)})
                    return
                self._send(200, handler())
                return
            post = POST_ROUTES.get(path)
            if post is None:
                self._send(404, {"ok": False, "error": f"unknown POST {path}"})
                return
            self._send(200, post(self._read_json()))
        except OverflowError as exc:
            self._send(413, {"ok": False, "error": str(exc)})
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send(400, {"ok": False, "error": f"invalid JSON body: {exc}"})
        except KeyError as exc:
            self._send(400, {"ok": False, "error": f"missing field: {exc}"})
        except contracts.ContractError as exc:
            self._send(400, {"ok": False, "error": str(exc), "code": exc.code})
        except Exception as exc:  # last resort: report, keep serving
            self._send(500, {"ok": False, "error": repr(exc)})

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")


def make_server(host: str, port: int, token: str | None = None) -> ThreadingHTTPServer:
    """Create the worker's HTTP server (not yet serving). ``token`` enables bearer auth."""
    handler = type("BoundWorkerHandler", (WorkerHandler,), {"token": token}) if token is not None else WorkerHandler
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    default_host = os.environ.get("AASM_BIND_HOST", "127.0.0.1")
    default_port = int(os.environ.get("AASM_PORT", "7420"))
    ap = argparse.ArgumentParser(description="anything-assembly trusted GPU worker & referee server")
    ap.add_argument("--host", default=default_host, help="Bind host (env: AASM_BIND_HOST, default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=default_port, help="Bind port (env: AASM_PORT, default: 7420)")
    ap.add_argument("--token", default=None, help=f"Bearer token required on every endpoint but /health (env: {TOKEN_ENV})")
    args = ap.parse_args(argv)
    token = args.token or os.environ.get(TOKEN_ENV) or None
    srv = make_server(args.host, args.port, token)
    if not token and args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: listening on {args.host} without {TOKEN_ENV}; anyone who can reach this port can run kernels",
              file=sys.stderr, flush=True)
    print(f"anything-assembly worker listening on {args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
