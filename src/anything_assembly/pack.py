""".aasm-pack: a signed, portable bundle of verified GPU kernels.

A pack is a directory (or a tarball of it) holding exactly::

    manifest.json                signed ``aasm-pack/1`` manifest
    images/<sha256>.cubin        compiled kernel images named by their hash

For each GPU target (``sm_86``, ...) the manifest carries the ``aasm-exec/1``
program (contract + launch plan) and the referee's signed claim that it passed.
The manifest itself is signed by whoever built the pack.

Packs never contain model weights. Any file other than the two kinds above is
refused, and weight formats (``.safetensors``, PyTorch ``.pt`` / ``.pt2``, pickle,
GGUF, NumPy, HDF5, ONNX, ...) are refused by name and by content.

Trust tiers, lowest to highest:

* ``self-signed``       signatures are intact; you trust whoever signed.
* ``reproduced``        this machine re-ran the programs and they passed again.
* ``project-verified``  manifest and claims are signed by keys you listed as trusted.

Results judged by caller-supplied oracle code (``self-attested``) cannot be packed.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    from anything_assembly import contracts as C
    from anything_assembly import crypto
except ImportError:  # flat layout
    import contracts as C  # type: ignore[no-redef]
    import crypto  # type: ignore[no-redef]

PACK_SCHEMA = "aasm-pack/1"
MANIFEST_NAME = "manifest.json"
IMAGES_DIR = "images"
TRUST_TIERS: tuple[str, ...] = ("self-signed", "reproduced", "project-verified")
TRUST_RANK: dict[str, int] = {"unsigned": 0, "self-attested": 0, "self-signed": 1, "reproduced": 2, "project-verified": 3}

MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_PACK_BYTES = 512 * 1024 * 1024
MAX_FILES = 4096

_IMAGE_RE = re.compile(r"^images/([0-9a-f]{64})\.cubin$")
_PACK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ELF = b"\x7fELF"
WEIGHT_SUFFIXES: frozenset[str] = frozenset({
    ".safetensors", ".pt", ".pth", ".pt2", ".ckpt", ".bin", ".gguf", ".ggml", ".npy", ".npz", ".pkl", ".pickle",
    ".h5", ".hdf5", ".onnx", ".pb", ".tflite", ".engine", ".plan", ".mlmodel", ".joblib", ".ot", ".msgpack", ".weights",
})


class PackError(ValueError):
    """A pack is malformed, unsafe or not allowed. ``code`` is machine readable."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


def looks_like_weights(name: str, head: bytes, size: int) -> str | None:
    """Why a file looks like model weights or a pickle, or None."""
    suffix = Path(name).suffix.lower()
    if suffix in WEIGHT_SUFFIXES:
        return f"file extension {suffix}"
    if head[:4] == b"PK\x03\x04":
        return "zip archive (PyTorch .pt / .pt2 / .npz container)"
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return "Python pickle stream"
    if head[:4] in (b"GGUF", b"GGML", b"ggjt"):
        return "GGUF / GGML weights"
    if head[:6] == b"\x93NUMPY":
        return "NumPy array file"
    if head[:8] == b"\x89HDF\r\n\x1a\n":
        return "HDF5 file"
    if len(head) >= 9 and head[8:9] == b"{" and 2 <= int.from_bytes(head[:8], "little") <= size:
        return "safetensors header"
    return None


def _check_member(rel: str, size: int, head: bytes) -> str | None:
    """Validate one file of a pack; return the image digest for images, None for the manifest."""
    if rel == MANIFEST_NAME:
        if size > MAX_MANIFEST_BYTES:
            raise PackError(f"manifest is {size} bytes; the limit is {MAX_MANIFEST_BYTES}", "manifest_too_large")
        return None
    m = _IMAGE_RE.match(rel)
    why = looks_like_weights(rel, head, size)
    if why and not (m and head[:4] == _ELF):
        raise PackError(f"packs never contain model weights or pickles: '{rel}' ({why})", "weights_forbidden")
    if not m:
        raise PackError(f"unexpected file in pack: '{rel}' (only {MANIFEST_NAME} and images/<sha256>.cubin)", "unexpected_file")
    if head[:4] != _ELF:
        raise PackError(f"'{rel}' is not an ELF cubin", "invalid_image")
    if size > MAX_IMAGE_BYTES:
        raise PackError(f"'{rel}' is {size} bytes; images are code and limited to {MAX_IMAGE_BYTES}", "image_too_large")
    return m.group(1)


@dataclass
class Pack:
    """A loaded, structurally valid pack."""

    root: Path
    manifest: dict[str, Any]
    images: dict[str, Path]
    _tmp: Any = field(default=None, repr=False)

    @property
    def pack_id(self) -> str:
        return str(self.manifest.get("pack_id"))

    @property
    def targets(self) -> dict[str, Any]:
        return self.manifest.get("targets", {})

    def image_bytes(self, digest: str) -> bytes:
        return self.images[digest].read_bytes()

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


# ---- claims ------------------------------------------------------------------------------


def check_claim_packable(claim: Any) -> dict[str, Any]:
    """Raise :class:`PackError` unless a signed referee claim may go into a pack."""
    if not isinstance(claim, dict):
        raise PackError("claim must be a signed aasm-claim/1 object", "invalid_claim")
    if claim.get("trust_tier") == C.TRUST_SELF_ATTESTED or claim.get("custom_contract"):
        raise PackError(
            "this result was judged by caller-supplied oracle code (self-attested) and cannot be packed",
            "self_attested_not_packable",
        )
    verdict = crypto.explain_verification(claim)
    if not verdict["ok"]:
        raise PackError(f"claim signature does not verify: {verdict['reason']}", "claim_signature_invalid")
    if claim.get("schema") != crypto.CLAIM_SCHEMA:
        raise PackError("claim is not an aasm-claim/1 document", "invalid_claim")
    stages = claim.get("stage_verdicts")
    all_pass = isinstance(stages, dict) and bool(stages) and all(v == "PASS" for v in stages.values())
    if not (claim.get("passed") is True and claim.get("publishable") is True and claim.get("mode") == "publish" and all_pass):
        raise PackError(
            "only publish-grade results can be packed (mode 'publish', every stage PASS); "
            f"this claim has mode={claim.get('mode')!r} stages={stages!r}",
            "claim_not_publishable",
        )
    if claim.get("trust_tier") != C.TRUST_BUILTIN:
        raise PackError("claim was not judged against a trusted built-in contract", "self_attested_not_packable")
    program = claim.get("program")
    try:
        spec = C.validate_exec_spec(program)
    except C.ContractError as exc:
        raise PackError(f"claim carries no valid aasm-exec/1 program: {exc}", "claim_program_invalid") from exc
    if spec.contract.hash() != claim.get("contract_hash") or spec.plan.hash() != claim.get("plan_hash"):
        raise PackError("claim's program does not match its signed contract / plan hashes", "claim_program_mismatch")
    if sorted(spec.plan.images) != sorted(claim.get("image_hashes") or []):
        raise PackError("claim's program does not match its signed image hashes", "claim_program_mismatch")
    if not isinstance(claim.get("target"), str) or claim["target"] != spec.plan.target:
        raise PackError("claim target does not match its program", "claim_program_mismatch")
    return claim


# ---- build -------------------------------------------------------------------------------


def build_pack(
    out_path: str | os.PathLike[str],
    *,
    pack_id: str,
    claims: list[dict[str, Any]],
    images: dict[str, bytes | str | os.PathLike[str]],
    signer: Any,
    version: str = "0.1",
    guards: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    tarball: bool = False,
    overwrite: bool = False,
) -> Path:
    """Write a signed pack.

    ``claims`` are signed referee claims (the ``claim`` field of a publish-grade
    ``/referee/eval`` result), one per GPU target. ``images`` maps SHA-256 to image
    bytes or a file path and must cover every image the claims name. ``signer`` is
    the builder's key (``crypto.KeyPair``, seed bytes or hex). ``guards`` and
    ``metadata`` are copied into the manifest for the runtime loader.

    Returns the pack directory, or the ``.tar.gz`` file when ``tarball`` is true.
    """
    if not isinstance(pack_id, str) or not _PACK_ID_RE.match(pack_id):
        raise PackError("pack_id must be 1-128 characters of letters, digits, '.', '_' or '-'", "invalid_pack_id")
    if not claims:
        raise PackError("a pack needs at least one claim", "invalid_claim")
    targets: dict[str, Any] = {}
    needed: set[str] = set()
    for claim in claims:
        check_claim_packable(claim)
        target = claim["target"]
        if target in targets:
            raise PackError(f"two claims for target {target}", "duplicate_target")
        program = claim["program"]
        targets[target] = {
            "program_json": program,
            "claim": claim,
            "contract": claim.get("contract"),
            "params": claim.get("params"),
            "contract_hash": claim["contract_hash"],
            "plan_hash": claim["plan_hash"],
            "images": list(program["plan"]["images"]),
        }
        needed.update(program["plan"]["images"])

    blobs: dict[str, bytes] = {}
    for digest, src in images.items():
        raw = bytes(src) if isinstance(src, (bytes, bytearray, memoryview)) else Path(src).read_bytes()
        _check_member(f"{IMAGES_DIR}/{digest}.cubin", len(raw), raw[:16])
        if crypto.sha256_hex(raw) != digest:
            raise PackError(f"image bytes do not hash to {digest}", "image_hash_mismatch")
        blobs[digest] = raw
    missing = sorted(needed - set(blobs))
    if missing:
        raise PackError(f"missing image(s): {', '.join(missing)}", "missing_image")
    extra = sorted(set(blobs) - needed)
    if extra:
        raise PackError(f"image(s) not referenced by any claim: {', '.join(extra)}", "unreferenced_image")

    manifest = {
        "schema": PACK_SCHEMA,
        "pack_id": pack_id,
        "version": str(version),
        "created_unix": int(time.time()),
        "trust_tier": "self-signed",
        "targets": targets,
        "images": {d: {"bytes": len(raw), "path": f"{IMAGES_DIR}/{d}.cubin"} for d, raw in sorted(blobs.items())},
        "guards": dict(guards or {}),
        "metadata": dict(metadata or {}),
    }
    signed = crypto.sign_document(manifest, signer)
    raw_manifest = json.dumps(signed, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if len(raw_manifest) > MAX_MANIFEST_BYTES:
        raise PackError("manifest too large", "manifest_too_large")

    out = Path(out_path)
    if out.exists():
        if not overwrite:
            raise PackError(f"{out} already exists", "exists")
        shutil.rmtree(out) if out.is_dir() else out.unlink()
    if tarball:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as tar:
            for name, raw in [(MANIFEST_NAME, raw_manifest)] + [(f"{IMAGES_DIR}/{d}.cubin", b) for d, b in sorted(blobs.items())]:
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = len(raw), 0o644, manifest["created_unix"]
                tar.addfile(info, io.BytesIO(raw))
        return out
    (out / IMAGES_DIR).mkdir(parents=True)
    (out / MANIFEST_NAME).write_bytes(raw_manifest)
    for digest, raw in blobs.items():
        (out / IMAGES_DIR / f"{digest}.cubin").write_bytes(raw)
    return out


# ---- load --------------------------------------------------------------------------------


def _extract_tarball(path: Path, dest: Path) -> None:
    total = 0
    try:
        with tarfile.open(path, "r:*") as tar:
            members = tar.getmembers()
            if len(members) > MAX_FILES:
                raise PackError("too many files in pack archive", "unsafe_archive")
            for member in members:
                name = member.name.lstrip("./")
                if member.isdir():
                    continue
                parts = Path(member.name).parts
                if not member.isfile() or member.name.startswith("/") or ".." in parts:
                    raise PackError(f"unsafe archive member '{member.name}'", "unsafe_archive")
                total += member.size
                if total > MAX_PACK_BYTES:
                    raise PackError("pack archive is too large", "pack_too_large")
                src = tar.extractfile(member)
                head = src.read(16) if src else b""
                _check_member(name, member.size, head)
                target = dest / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "wb") as fh:
                    fh.write(head)
                    if src:
                        shutil.copyfileobj(src, fh)
    except tarfile.TarError as exc:
        raise PackError(f"cannot read pack archive: {exc}", "unsafe_archive") from exc


def load_pack(path: str | os.PathLike[str]) -> Pack:
    """Open a pack directory or tarball and check its structure.

    Checks the file list (nothing but the manifest and hashed ELF images, no
    weights, no links), image hashes and sizes, and that every image a target
    needs is present. Does not check signatures: see :func:`verify_pack_signatures`.
    """
    src = Path(path)
    tmp = None
    if src.is_file():
        tmp = tempfile.TemporaryDirectory(prefix="aasm_pack_")
        root = Path(tmp.name)
        try:
            _extract_tarball(src, root)
        except Exception:
            tmp.cleanup()
            raise
    elif src.is_dir():
        root = src
    else:
        raise PackError(f"no pack at {src}", "not_found")
    try:
        images: dict[str, Path] = {}
        total = count = 0
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            for name in dirnames + filenames:
                full = Path(dirpath) / name
                if full.is_symlink():
                    raise PackError(f"links are not allowed in a pack: '{full.relative_to(root)}'", "unsafe_path")
            for name in filenames:
                full = Path(dirpath) / name
                rel = full.relative_to(root).as_posix()
                size = full.stat().st_size
                count += 1
                total += size
                if count > MAX_FILES or total > MAX_PACK_BYTES:
                    raise PackError("pack is too large", "pack_too_large")
                with open(full, "rb") as fh:
                    head = fh.read(16)
                digest = _check_member(rel, size, head)
                if digest is not None:
                    if crypto.sha256_file(full) != digest:
                        raise PackError(f"'{rel}' does not hash to its file name", "image_hash_mismatch")
                    images[digest] = full
        manifest_path = root / MANIFEST_NAME
        if not manifest_path.is_file():
            raise PackError(f"pack has no {MANIFEST_NAME}", "missing_manifest")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise PackError(f"manifest is not valid JSON: {exc}", "invalid_manifest") from exc
        if not isinstance(manifest, dict) or manifest.get("schema") != PACK_SCHEMA:
            raise PackError(f"manifest schema must be {PACK_SCHEMA!r}", "invalid_manifest")
        targets = manifest.get("targets")
        if not isinstance(targets, dict) or not targets:
            raise PackError("manifest has no targets", "invalid_manifest")
        needed: set[str] = set()
        for target, entry in targets.items():
            try:
                spec = C.validate_exec_spec(entry.get("program_json") if isinstance(entry, dict) else None)
            except C.ContractError as exc:
                raise PackError(f"target {target}: invalid program: {exc}", "invalid_manifest") from exc
            if spec.plan.target != target:
                raise PackError(f"target {target}: program is built for {spec.plan.target}", "invalid_manifest")
            needed.update(spec.plan.images)
        if needed - set(images):
            raise PackError(f"missing image(s): {', '.join(sorted(needed - set(images)))}", "missing_image")
        if set(images) - needed:
            raise PackError(f"unreferenced image(s): {', '.join(sorted(set(images) - needed))}", "unreferenced_image")
    except Exception:
        if tmp is not None:
            tmp.cleanup()
        raise
    return Pack(root=root, manifest=manifest, images=images, _tmp=tmp)


def inspect_pack(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Human-oriented summary of a pack (structure checked, signatures not)."""
    pack = load_pack(path)
    try:
        m = pack.manifest
        sig = m.get("signature") if isinstance(m.get("signature"), dict) else {}
        targets = {}
        for target, entry in pack.targets.items():
            claim = entry.get("claim") or {}
            program = entry["program_json"]
            targets[target] = {
                "contract": entry.get("contract"),
                "params": entry.get("params"),
                "contract_hash": entry.get("contract_hash"),
                "plan_hash": entry.get("plan_hash"),
                "images": program["plan"]["images"],
                "launches": [
                    {k: launch[k] for k in ("entry", "kind", "grid", "block", "smem")} for launch in program["plan"]["launches"]
                ],
                "buffers": {n: f"{b['role']} {b['dtype']}{b['shape']}" for n, b in program["contract"]["buffers"].items()},
                "median_ms": claim.get("median_ms"),
                "sol_pct": claim.get("sol_pct"),
                "gpu": claim.get("gpu_name"),
                "gpu_uuid": claim.get("gpu_uuid"),
                "claim_key_id": (claim.get("signature") or {}).get("key_id"),
            }
        return {
            "ok": True,
            "pack_id": m.get("pack_id"),
            "version": m.get("version"),
            "schema": m.get("schema"),
            "created_unix": m.get("created_unix"),
            "trust_tier": m.get("trust_tier", "unsigned"),
            "signer_key_id": sig.get("key_id"),
            "signer_public_key": sig.get("public_key"),
            "targets": targets,
            "guards": m.get("guards", {}),
            "metadata": m.get("metadata", {}),
            "n_images": len(pack.images),
            "total_image_bytes": sum(p.stat().st_size for p in pack.images.values()),
            "contains_weights": False,
        }
    finally:
        pack.close()


# ---- verify ------------------------------------------------------------------------------


def _key_set(trusted_keys: Any) -> set[str]:
    if not trusted_keys:
        return set()
    if isinstance(trusted_keys, (str, bytes)) or hasattr(trusted_keys, "public_hex"):
        trusted_keys = [trusted_keys]
    out = set()
    for key in trusted_keys:
        if hasattr(key, "public_hex"):
            out.add(key.public_hex)
        elif isinstance(key, bytes):
            out.add(key.hex())
        else:
            out.add(str(key).lower())
    return out


def verify_pack_signatures(path: str | os.PathLike[str], trusted_keys: Any = None) -> dict[str, Any]:
    """Check every signature in a pack and what the pack may claim.

    ``ok`` requires: a valid manifest signature; for every target a valid,
    publish-grade claim whose signed hashes match the shipped program and images;
    and a declared trust tier no higher than what can be established here. With
    ``trusted_keys`` (hex public keys) a pack signed entirely by them is
    ``project-verified``. ``effective_trust_tier`` is what was actually established.
    """
    report: dict[str, Any] = {"ok": False, "reason": None, "pack_id": None, "declared_trust_tier": None,
                              "effective_trust_tier": "unsigned", "manifest_signer": None, "targets": {}}
    try:
        pack = load_pack(path)
    except PackError as exc:
        report.update(reason=exc.code, message=str(exc))
        return report
    try:
        m = pack.manifest
        trusted = _key_set(trusted_keys)
        report.update(pack_id=m.get("pack_id"), declared_trust_tier=m.get("trust_tier", "unsigned"))
        sig = crypto.explain_verification(m)
        report["manifest_signer"] = {"key_id": sig.get("key_id"), "public_key": sig.get("public_key")}
        if not sig["ok"]:
            report.update(reason="manifest_signature_invalid", message=sig["reason"])
            return report
        signers = {sig["public_key"]}
        for target, entry in pack.targets.items():
            claim = entry.get("claim")
            tr: dict[str, Any] = {"ok": False, "reason": None}
            report["targets"][target] = tr
            try:
                check_claim_packable(claim)
            except PackError as exc:
                tr.update(reason=exc.code, message=str(exc))
                report.update(reason=exc.code, message=f"target {target}: {exc}")
                return report
            program = entry["program_json"]
            if C.contract_hash(program["contract"]) != claim["contract_hash"] or C.plan_hash(program["plan"]) != claim["plan_hash"]:
                tr["reason"] = "claim_program_mismatch"
                report.update(reason="claim_program_mismatch", message=f"target {target}: shipped program differs from the claim")
                return report
            signers.add(claim["signature"]["public_key"])
            tr.update(ok=True, claim_key_id=claim["signature"]["key_id"], gpu_uuid=claim.get("gpu_uuid"),
                      oracle_in_registry=C.trusted_contract_for(program["contract"]) is not None,
                      referee_source_hash=claim.get("referee_source_hash"))
        effective = "project-verified" if trusted and signers <= trusted else "self-signed"
        if effective == "self-signed" and m.get("trust_tier") == "reproduced" and isinstance(m.get("reproduced_by"), dict):
            effective = "reproduced"  # asserted by the manifest signer; re-run locally to confirm
        report["effective_trust_tier"] = effective
        if TRUST_RANK.get(str(m.get("trust_tier")), 99) > TRUST_RANK[effective]:
            report.update(reason="trust_tier_not_established",
                          message=f"pack declares '{m.get('trust_tier')}' but only '{effective}' can be established")
            return report
        report["ok"] = True
        return report
    finally:
        pack.close()


def verify_pack_rerun(
    path: str | os.PathLike[str],
    *,
    evaluate: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    device: int | None = None,
    device_arch: str | None = None,
    mode: str = "verify",
    resign_with: Any = None,
) -> dict[str, Any]:
    """Re-run a pack's programs on this machine's referee.

    Every target built for this GPU is executed again through the full pipeline
    (hidden inputs, FP64 oracle, canaries, determinism). ``ok`` means at least one
    target was reproduced and none failed. With ``resign_with`` (a key) and a
    directory pack, the manifest is re-signed as ``reproduced``.

    ``evaluate`` defaults to the local worker's ``referee.evaluate_exec``.
    """
    sig_report = verify_pack_signatures(path)
    report: dict[str, Any] = {"ok": False, "reason": None, "signatures": sig_report, "reproduced": [], "skipped": [], "failed": []}
    if not sig_report["ok"]:
        report["reason"] = "signatures_invalid"
        return report
    if evaluate is None or device_arch is None:
        try:
            from anything_assembly.worker import physics, referee
        except ImportError:
            import physics  # type: ignore[no-redef]
            import referee  # type: ignore[no-redef]
        evaluate = evaluate or referee.evaluate_exec
        if device is None:
            device = physics.resolve_default_device(None)
        device_arch = device_arch or physics.detect_device_arch(device)
    pack = load_pack(path)
    try:
        for target, entry in sorted(pack.targets.items()):
            if target != device_arch:
                report["skipped"].append({"target": target, "reason": f"this GPU is {device_arch}"})
                continue
            program = entry["program_json"]
            body = {
                "spec": {k: program[k] for k in ("version", "contract", "plan")},
                "images": {d: base64.b64encode(pack.image_bytes(d)).decode("ascii") for d in program["plan"]["images"]},
                "contract": entry.get("contract"),
                "params": entry.get("params"),
                "device": device,
                "mode": mode,
            }
            res = evaluate(body)
            same = res.get("contract_hash") == entry["contract_hash"] and res.get("plan_hash") == entry["plan_hash"]
            item = {"target": target, "passed": bool(res.get("passed")), "failed_stage": res.get("failed_stage"),
                    "failure_reason": res.get("failure_reason"), "stage_verdicts": res.get("stage_verdicts"),
                    "claim": res.get("claim")}
            (report["reproduced"] if res.get("passed") and same else report["failed"]).append(item)
        report["ok"] = bool(report["reproduced"]) and not report["failed"]
        if not report["ok"]:
            report["reason"] = "rerun_failed" if report["failed"] else "no_target_for_this_gpu"
        elif resign_with is not None and pack._tmp is None:
            manifest = {k: v for k, v in pack.manifest.items() if k != "signature"}
            manifest["trust_tier"] = "reproduced"
            manifest["reproduced_by"] = {
                "unix": int(time.time()),
                "targets": {r["target"]: (r["claim"] or {}).get("gpu_uuid") for r in report["reproduced"]},
            }
            signed = crypto.sign_document(manifest, resign_with)
            (pack.root / MANIFEST_NAME).write_bytes(json.dumps(signed, indent=2, sort_keys=True).encode("utf-8") + b"\n")
            report["resigned"] = True
        return report
    finally:
        pack.close()
