"""HTTP/SSH client connecting the anything-assembly control plane to a GPU worker.

Connection modes are resolved in strict priority order:
  1. Direct HTTP via ``AASM_WORKER_URL`` (or explicit ``worker_url``).
  2. Ephemeral local-forward SSH tunnel via ``AASM_SSH_HOST`` (or explicit ``ssh_host``).
  3. Automatic local GPU worker check at ``http://127.0.0.1:7420``.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_LOCAL_WORKER_URL = "http://127.0.0.1:7420"
DEFAULT_WORKER_PORT = 7420
DEFAULT_TUNNEL_LOCAL_PORT = 17420


class WorkerConnectionError(RuntimeError):
    """Raised when no GPU worker is reachable via direct URL, SSH tunnel, or localhost."""


def _pick_free_local_port(preferred: int | None = None) -> int:
    """Return ``preferred`` if bindable on loopback, otherwise an ephemeral free TCP port."""
    if preferred is not None and preferred > 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", preferred))
                return preferred
            except OSError:
                pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def detect_local_gpus(timeout: float = 5.0) -> list[dict[str, Any]]:
    """Query local NVIDIA GPUs via ``nvidia-smi``.

    Returns an empty list gracefully on CPU-only or macOS hosts without ``nvidia-smi``.
    """
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,compute_cap,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []

    gpus: list[dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        mem_mb: int | None = None
        try:
            mem_mb = int(float(parts[3]))
        except ValueError:
            mem_mb = None
        gpus.append(
            {
                "index": idx,
                "name": parts[1],
                "compute_cap": parts[2],
                "memory_mb": mem_mb,
            }
        )
    return gpus


def resolve_worker_connection(
    worker_url: str | None = None,
    ssh_host: str | None = None,
    local_url: str = DEFAULT_LOCAL_WORKER_URL,
    local_port: int | None = None,
    remote_port: int | None = None,
) -> dict[str, Any]:
    """Resolve the active worker connection mode without opening sockets.

    Resolution order:
      1. Explicit ``worker_url`` or ``AASM_WORKER_URL`` -> ``mode="direct"``
      2. Explicit ``ssh_host`` or ``AASM_SSH_HOST`` -> ``mode="ssh_tunnel"``
      3. Local worker fallback (``http://127.0.0.1:7420``) -> ``mode="local"``
    """
    env_url = os.environ.get("AASM_WORKER_URL", "").strip()
    env_ssh = os.environ.get("AASM_SSH_HOST", "").strip()
    env_remote_port = os.environ.get("AASM_REMOTE_PORT", "").strip()
    env_tunnel_port = os.environ.get("AASM_TUNNEL_PORT", "").strip()

    eff_remote_port = remote_port or (int(env_remote_port) if env_remote_port.isdigit() else DEFAULT_WORKER_PORT)
    eff_local_port = local_port or (int(env_tunnel_port) if env_tunnel_port.isdigit() else DEFAULT_TUNNEL_LOCAL_PORT)

    # Explicit overrides take priority; otherwise strict env order (a) -> (b) -> (c).
    chosen_url = (worker_url or "").strip()
    chosen_ssh = (ssh_host or "").strip()

    if chosen_url:
        return {"mode": "direct", "url": chosen_url.rstrip("/"), "ssh_host": None}
    if chosen_ssh:
        return {
            "mode": "ssh_tunnel",
            "url": f"http://127.0.0.1:{eff_local_port}",
            "ssh_host": chosen_ssh,
            "local_port": eff_local_port,
            "remote_port": eff_remote_port,
        }
    if env_url:
        return {"mode": "direct", "url": env_url.rstrip("/"), "ssh_host": None}
    if env_ssh:
        return {
            "mode": "ssh_tunnel",
            "url": f"http://127.0.0.1:{eff_local_port}",
            "ssh_host": env_ssh,
            "local_port": eff_local_port,
            "remote_port": eff_remote_port,
        }
    return {"mode": "local", "url": local_url.rstrip("/"), "ssh_host": None}


def _build_friendly_connection_help(attempted: str, detail: str | None = None) -> str:
    local_gpus = detect_local_gpus()
    lines = [f"Could not connect to an anything-assembly GPU worker ({attempted})."]
    if detail:
        lines.append(f"Detail: {detail}")
    lines.append("")
    if local_gpus:
        gpu_desc = ", ".join(f"GPU{g['index']}: {g['name']}" for g in local_gpus)
        lines.append(f"Detected {len(local_gpus)} local NVIDIA GPU(s): {gpu_desc}")
        lines.append("Start a zero-Docker local worker on this machine:")
        lines.append("  aasm worker start")
        lines.append("  # or via Docker:")
        lines.append("  docker compose -f docker/compose.worker.yaml up -d")
    else:
        lines.append("No local NVIDIA GPUs were detected on this host.")
        lines.append("Connect to a remote GPU worker using either:")
        lines.append("  export AASM_WORKER_URL=http://<gpu-host>:7420      # direct HTTP worker")
        lines.append("  export AASM_SSH_HOST=<user>@<gpu-host>             # automatic SSH tunnel to 127.0.0.1:7420")
        lines.append("Or start a worker on a CUDA machine:")
        lines.append("  aasm worker start")
    lines.append("")
    lines.append(
        "Tip: Offline commands work without a GPU worker: "
        "`aasm setup`, `aasm ingest`, `aasm trace`, `aasm primitives --verify`, `aasm pack inspect`, `aasm claim verify`, `aasm guidance`, `aasm runs`, `aasm sass-profile`."
    )
    return "\n".join(lines)


class WorkerClient:
    """Minimal stdlib HTTP client for talking to an anything-assembly GPU worker."""

    def __init__(
        self,
        base_url: str = DEFAULT_LOCAL_WORKER_URL,
        timeout: float = 120.0,
        mode: str = "direct",
        token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.mode = mode
        self.token = token if token is not None else (os.environ.get("AASM_WORKER_TOKEN", "").strip() or None)

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        data: bytes | None = None
        headers: dict[str, str] = self._auth_headers()
        if method == "POST":
            data = json.dumps(payload or {}).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    parsed.setdefault("ok", False)
                    parsed.setdefault("http_status", exc.code)
                    return parsed
            except json.JSONDecodeError:
                pass
            raise WorkerConnectionError(
                f"Worker returned HTTP {exc.code} for {method} {path}: {body.strip() or exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise WorkerConnectionError(
                _build_friendly_connection_help(f"{self.mode} -> {self.base_url}", str(exc))
            ) from exc

    def get(self, path: str) -> dict[str, Any]:
        return self._request("GET", path)

    def post(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("POST", path, payload=payload)

    def health(self, timeout: float = 2.0) -> bool:
        try:
            req = urllib.request.Request(
                f"{self.base_url}/health",
                headers=self._auth_headers(),
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return bool(data.get("ok"))
        except Exception:
            return False


def confirm_measurement_policy(request: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Fail a passing result whose signed claim does not show the power limit or hot window asked for.

    A worker older than these fields ignores them without an error, so the claim has to prove them.
    """
    claims = [response] if "claim" in response else [e for e in response.get("evaluations") or [] if e.get("passed")]
    watts = [float(request[k]) for k in ("require_power_limit_w", "set_power_limit_w") if request.get(k) is not None]
    hot = bool(request.get("hot", request.get("soak_ms") is not None or request.get("window_ms") is not None))
    if not response.get("ok") or not (watts or hot):
        return response
    for item in claims:
        claim = item.get("claim") or {}
        enforced = (claim.get("power") or {}).get("enforced_max_w") or (claim.get("power") or {}).get("enforced_w")
        if watts and (enforced is None or enforced > min(watts) + 0.5):
            reason = "power_limit_not_proven"
        elif hot and claim.get("mode") != "verify" and not claim.get("hot"):
            reason = "hot_window_not_proven"
        else:
            continue
        return {**response, "ok": False, "passed": False, "failure_reason": reason,
                "error": f"{reason}: the worker's signed claim does not show it. Update the worker and run again."}
    return response


class WorkerConnection:
    """Context manager opening a worker connection across direct, SSH tunnel, or local modes."""

    def __init__(
        self,
        worker_url: str | None = None,
        ssh_host: str | None = None,
        local_url: str = DEFAULT_LOCAL_WORKER_URL,
        local_port: int | None = None,
        remote_port: int = DEFAULT_WORKER_PORT,
        timeout: float = 120.0,
        verify_health: bool = True,
    ) -> None:
        self.worker_url = worker_url
        self.ssh_host = ssh_host
        self.local_url = local_url
        self.local_port = local_port
        self.remote_port = remote_port
        self.timeout = timeout
        self.verify_health = verify_health
        self.proc: subprocess.Popen[bytes] | None = None
        self.resolved: dict[str, Any] = {}

    @property
    def url(self) -> str:
        if self.resolved:
            return str(self.resolved["url"])
        info = resolve_worker_connection(
            worker_url=self.worker_url,
            ssh_host=self.ssh_host,
            local_url=self.local_url,
            local_port=self.local_port,
            remote_port=self.remote_port,
        )
        return str(info["url"])

    def _cleanup_proc(self) -> None:
        if self.proc is not None:
            proc = self.proc
            self.proc = None
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)

    def __enter__(self) -> WorkerClient:
        info = resolve_worker_connection(
            worker_url=self.worker_url,
            ssh_host=self.ssh_host,
            local_url=self.local_url,
            local_port=self.local_port,
            remote_port=self.remote_port,
        )
        self.resolved = info
        mode = info["mode"]

        if mode == "direct":
            client = WorkerClient(info["url"], timeout=self.timeout, mode="direct")
            if self.verify_health and not client.health():
                raise WorkerConnectionError(
                    _build_friendly_connection_help(
                        f"AASM_WORKER_URL={info['url']}",
                        "Health check GET /health failed or timed out.",
                    )
                )
            return client

        if mode == "ssh_tunnel":
            chosen_local_port = _pick_free_local_port(self.local_port or info.get("local_port"))
            tunnel_url = f"http://127.0.0.1:{chosen_local_port}"
            self.resolved = {**info, "local_port": chosen_local_port, "url": tunnel_url}
            host = str(info["ssh_host"])
            rport = int(info["remote_port"])
            try:
                self.proc = subprocess.Popen(
                    [
                        "ssh",
                        "-N",
                        "-o",
                        "ExitOnForwardFailure=yes",
                        "-o",
                        "ConnectTimeout=8",
                        "-L",
                        f"127.0.0.1:{chosen_local_port}:127.0.0.1:{rport}",
                        host,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except FileNotFoundError as exc:
                raise WorkerConnectionError(
                    _build_friendly_connection_help(f"AASM_SSH_HOST={host}", "`ssh` binary not found in PATH.")
                ) from exc

            client = WorkerClient(tunnel_url, timeout=self.timeout, mode="ssh_tunnel")
            for _ in range(40):
                if client.health(timeout=0.5):
                    return client
                if self.proc.poll() is not None:
                    err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                    self._cleanup_proc()
                    raise WorkerConnectionError(
                        _build_friendly_connection_help(f"SSH tunnel to {host}", err.strip() or "ssh exited early")
                    )
                time.sleep(0.1)

            self._cleanup_proc()
            raise WorkerConnectionError(
                _build_friendly_connection_help(
                    f"SSH tunnel to {host} (remote port {rport})",
                    "Timed out waiting for worker /health over SSH tunnel.",
                )
            )

        # Mode 3: Automatic local worker check at http://127.0.0.1:7420
        client = WorkerClient(info["url"], timeout=self.timeout, mode="local")
        if not self.verify_health or client.health(timeout=1.5):
            return client
        raise WorkerConnectionError(
            _build_friendly_connection_help(
                f"local worker at {info['url']}",
                "No worker responded on 127.0.0.1:7420 and neither AASM_WORKER_URL nor AASM_SSH_HOST is set.",
            )
        )

    def __exit__(self, *args: Any) -> None:
        self._cleanup_proc()


class SSHTunnel(WorkerConnection):
    """Backward-compatible alias for :class:`WorkerConnection`.

    Supports all three connection modes (``AASM_WORKER_URL``, ``AASM_SSH_HOST``,
    and automatic local worker fallback) when instantiated without arguments.
    """

    def __init__(
        self,
        ssh_host: str | None = None,
        local_port: int | None = None,
        remote_port: int = DEFAULT_WORKER_PORT,
        *,
        worker_url: str | None = None,
        local_url: str = DEFAULT_LOCAL_WORKER_URL,
        timeout: float = 120.0,
        verify_health: bool = True,
    ) -> None:
        super().__init__(
            worker_url=worker_url,
            ssh_host=ssh_host,
            local_url=local_url,
            local_port=local_port,
            remote_port=remote_port,
            timeout=timeout,
            verify_health=verify_health,
        )


def connect_worker(
    worker_url: str | None = None,
    ssh_host: str | None = None,
    local_url: str = DEFAULT_LOCAL_WORKER_URL,
    local_port: int | None = None,
    remote_port: int = DEFAULT_WORKER_PORT,
    timeout: float = 120.0,
    verify_health: bool = True,
) -> WorkerConnection:
    """Create a worker connection context manager using 3-mode resolution."""
    return WorkerConnection(
        worker_url=worker_url,
        ssh_host=ssh_host,
        local_url=local_url,
        local_port=local_port,
        remote_port=remote_port,
        timeout=timeout,
        verify_health=verify_health,
    )


__all__ = [
    "DEFAULT_LOCAL_WORKER_URL",
    "DEFAULT_TUNNEL_LOCAL_PORT",
    "DEFAULT_WORKER_PORT",
    "SSHTunnel",
    "WorkerClient",
    "WorkerConnection",
    "WorkerConnectionError",
    "connect_worker",
    "detect_local_gpus",
    "resolve_worker_connection",
]
