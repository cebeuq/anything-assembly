"""Claim signing boundary of the aasm referee.

Everything that touches the worker's private key is in this file. The referee hands
over facts (hashes, stage verdicts, evidence); this module adds the hash of the
referee's own source and signs the result with Ed25519 (``anything_assembly.crypto``).

A claim binds: contract, plan, images, oracle version, policy, runner binary,
referee source, GPU UUID, driver, mode, per-stage verdicts and the hash of the raw
evidence. Changing any of them invalidates the signature.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

try:
    from anything_assembly import crypto
except ImportError:  # flat layout
    import crypto  # type: ignore[no-redef]

TRUSTED_KEYS_ENV = "AASM_TRUSTED_KEYS"

_LOCK = threading.Lock()
_SIGNER: crypto.KeyPair | None = None
_SIGNER_INFO: dict[str, Any] = {}
_SOURCE_HASH: str | None = None

_PKG = Path(__file__).resolve().parent.parent
# Every file whose behaviour decides a verdict. Order does not matter.
REFEREE_SOURCES: tuple[Path, ...] = (
    _PKG / "contracts.py",
    _PKG / "crypto.py",
    _PKG / "worker" / "physics.py",
    _PKG / "worker" / "referee.py",
    _PKG / "worker" / "baseline.py",
    _PKG / "worker" / "sign.py",
)


def referee_source_hash(refresh: bool = False) -> str:
    """SHA-256 over the referee's own source files (name and content of each)."""
    global _SOURCE_HASH
    if _SOURCE_HASH is None or refresh:
        entries = {}
        for path in REFEREE_SOURCES:
            entries[path.name] = crypto.sha256_file(path) if path.is_file() else "missing"
        _SOURCE_HASH = crypto.hash_canonical(entries)
    return _SOURCE_HASH


def runner_hash(run_bin: str | os.PathLike[str] | None) -> str:
    """SHA-256 of the native runner binary, or ``"unavailable"``."""
    if run_bin and Path(run_bin).is_file():
        return crypto.sha256_file(run_bin)
    return "unavailable"


def get_signer() -> crypto.KeyPair:
    """The worker's signing key.

    Taken from ``AASM_SIGNING_KEY`` (hex seed or key file) or the key file under
    ``~/.config/aasm``, which is created on first use. If that file cannot be
    written the key lives only in this process and claims say ``ephemeral``.
    """
    global _SIGNER
    with _LOCK:
        if _SIGNER is None:
            try:
                _SIGNER = crypto.load_or_create_keypair()
                _SIGNER_INFO.update(ephemeral=False)
            except OSError:
                _SIGNER = crypto.generate_keypair()
                _SIGNER_INFO.update(ephemeral=True)
        return _SIGNER


def set_signer(keypair: crypto.KeyPair | None) -> None:
    """Install a specific signing key (or None to reload on next use)."""
    global _SIGNER
    with _LOCK:
        _SIGNER = keypair
        _SIGNER_INFO.clear()
        if keypair is not None:
            _SIGNER_INFO.update(ephemeral=False)


def signer_info() -> dict[str, Any]:
    key = get_signer()
    return {"public_key": key.public_hex, "key_id": key.key_id, "ephemeral": bool(_SIGNER_INFO.get("ephemeral"))}


def trusted_project_keys() -> set[str]:
    """Public keys (hex) whose claims count as ``project-verified``.

    Read from ``AASM_TRUSTED_KEYS`` (comma separated) and from
    ``trusted_keys.json`` next to the signing key (a JSON list).
    """
    keys = {k.strip().lower() for k in os.environ.get(TRUSTED_KEYS_ENV, "").split(",") if k.strip()}
    path = crypto.default_signing_key_path().parent / "trusted_keys.json"
    try:
        listed = json.loads(path.read_text(encoding="utf-8"))
        keys.update(str(k).lower() for k in listed if isinstance(k, str))
    except (OSError, ValueError):
        pass
    return {k for k in keys if len(k) == 64}


def evidence_hash(raw_evidence: Any) -> str:
    """Hash of the raw evidence a claim summarises (canonical JSON)."""
    return crypto.hash_canonical(raw_evidence)


def build_claim_payload(
    *,
    contract_hash: str,
    plan_hash: str,
    image_hashes: list[str],
    oracle_version: int,
    policy_hash: str,
    runner_hash: str,
    gpu_uuid: str | None,
    driver: str | None,
    mode: str,
    stage_verdicts: dict[str, str],
    raw_evidence: Any,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the unsigned claim. ``extra`` adds descriptive fields; it cannot replace signed ones."""
    payload: dict[str, Any] = dict(extra or {})
    payload.update(
        schema=crypto.CLAIM_SCHEMA,
        contract_hash=contract_hash,
        plan_hash=plan_hash,
        image_hashes=sorted(image_hashes),
        oracle_version=int(oracle_version),
        policy_hash=policy_hash,
        runner_hash=runner_hash,
        referee_source_hash=referee_source_hash(),
        gpu_uuid=gpu_uuid or "unknown",
        driver=driver or "unknown",
        mode=mode,
        stage_verdicts=dict(stage_verdicts),
        raw_evidence_hash=evidence_hash(raw_evidence),
    )
    return payload


def sign_claim_payload(payload: dict[str, Any], keypair: crypto.KeyPair | None = None) -> dict[str, Any]:
    """Sign a claim payload with the worker key (or the given one)."""
    return crypto.sign_claim(payload, keypair or get_signer())


def verify_signed_claim(signed_claim: Any, trusted_keys: Any = None) -> dict[str, Any]:
    """Check a signed claim.

    Returns ``{ok, reason, key_id, public_key, signer}`` where ``signer`` is
    ``"this-worker"``, ``"project"``, ``"other"`` or None when verification failed.
    With ``trusted_keys`` the signer must be one of them.
    """
    res = dict(crypto.explain_verification(signed_claim, trusted_keys))
    res["signer"] = None
    if res.get("ok"):
        pub = res.get("public_key")
        if pub == get_signer().public_hex:
            res["signer"] = "this-worker"
        elif pub in trusted_project_keys():
            res["signer"] = "project"
        else:
            res["signer"] = "other"
    return res


def legacy_short_sig(signed_claim: dict[str, Any]) -> str:
    """24 hex characters identifying a signed claim (the old ``claim_card.sig`` field)."""
    return hashlib.sha256(signed_claim["signature"]["sig"].encode("ascii")).hexdigest()[:24]
