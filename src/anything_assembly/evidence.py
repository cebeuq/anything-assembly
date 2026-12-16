"""Retained `.aasm/runs/` Evidence Store (REA-style paginated Evidence Pages).

Persists build, eval, hardware probe, roofline ingest, and SASS profile outputs
into structured, section-paginated artifacts under ``.aasm/runs/<run_id>/`` so
coding agents can inspect large SASS dumps, resource tables, and signed Claim
Cards incrementally without flooding context windows.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_RUN_SEQ = itertools.count(1)

_SCALAR_SUMMARY_KEYS = (
    "ok",
    "status",
    "verdict",
    "artifact_id",
    "arch",
    "contract",
    "entry",
    "device",
    "compile_ms",
    "target",
    "gpu",
    "cubin_path",
    "cubin_sha256",
    "nvdisasm_available",
    "speedup",
    "pct_sol",
    "error",
)


def _sanitize_slug(text: str, default: str = "run") -> str:
    cleaned = _SAFE_NAME_RE.sub("-", text.strip().lower()).strip("-._")
    return cleaned[:48] or default


def _is_safe_token(token: str) -> bool:
    if not token or token in {".", ".."}:
        return False
    if "/" in token or "\\" in token or ".." in token:
        return False
    return True


def resolve_runs_dir(root: Path | str | None = None) -> Path:
    """Resolve the ``.aasm/runs`` directory for a project root.

    Defaults to ``$AASM_ROOT`` if set, otherwise the current working directory.
    """
    base = Path(root) if root is not None else Path(os.environ.get("AASM_ROOT") or Path.cwd())
    if base.name == "runs" and base.parent.name == ".aasm":
        return base
    if base.name == ".aasm":
        return base / "runs"
    return base / ".aasm" / "runs"


def _section_item_count(value: Any) -> int:
    if isinstance(value, list):
        return len(value)
    if isinstance(value, dict):
        return len(value)
    if isinstance(value, str):
        return len(value.splitlines()) if value else 0
    return 1


def _build_summary(kind: str, payload: dict[str, Any], label: str | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {"kind": kind}
    if label:
        summary["label"] = label
    for key in _SCALAR_SUMMARY_KEYS:
        if key in payload and isinstance(payload[key], (bool, int, float, str, type(None))):
            summary[key] = payload[key]
    # Also surface compact nested highlights without dumping big structures.
    if isinstance(payload.get("model"), dict):
        m = payload["model"]
        summary["model_name"] = m.get("name") or m.get("id")
        if "active_params_b" in m:
            summary["active_params_b"] = m["active_params_b"]
    if isinstance(payload.get("diagnosis"), dict):
        d = payload["diagnosis"]
        if "dominant_bound" in d:
            summary["dominant_bound"] = d["dominant_bound"]
    if isinstance(payload.get("recommendation"), dict):
        r = payload["recommendation"]
        if "rung" in r:
            summary["recommended_rung"] = r["rung"]
    if isinstance(payload.get("claim_card"), dict):
        cc = payload["claim_card"]
        for ck in ("verdict", "ok", "signature", "pct_sol", "median_us", "bw_gb_s"):
            if ck in cc and ck not in summary:
                summary[ck] = cc[ck]
    return summary


def _extract_sections(kind: str, payload: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    sections: dict[str, Any] = {"summary": summary}

    # Semantic section: resources
    if "resources" in payload:
        sections["resources"] = payload["resources"]
    elif "occupancy_256t" in payload or "occupancy" in payload:
        sections["resources"] = payload.get("occupancy_256t") or payload.get("occupancy")

    # Semantic section: sass (line/instruction oriented for clean pagination)
    for sass_key in ("sass", "sass_preview", "disassembly", "instructions", "kernels", "sass_digest"):
        if sass_key in payload and payload[sass_key] is not None:
            sections["sass"] = payload[sass_key]
            break

    # Semantic section: claim_card
    if "claim_card" in payload and payload["claim_card"] is not None:
        sections["claim_card"] = payload["claim_card"]
    elif "claim" in payload and payload["claim"] is not None:
        sections["claim_card"] = payload["claim"]
    else:
        claim_fields = {
            k: payload[k]
            for k in (
                "verdict",
                "ok",
                "contract",
                "entry",
                "signature",
                "claim_signature",
                "verification",
                "benchmark",
                "bench",
                "honesty_gate",
                "physics_check",
            )
            if k in payload
        }
        if len(claim_fields) >= 2 and ("signature" in claim_fields or "verdict" in claim_fields or "verification" in claim_fields):
            sections["claim_card"] = claim_fields

    # Expose every other structured or long top-level key directly as a section.
    for key, val in payload.items():
        sec_name = _sanitize_slug(str(key), default="section")
        if sec_name in sections or sec_name == "raw":
            continue
        if isinstance(val, (list, dict)) or (isinstance(val, str) and ("\n" in val or len(val) > 200)):
            sections[sec_name] = val

    # Full payload as pretty-printed JSON lines so any artifact can always be paged cleanly.
    sections["raw"] = json.dumps(payload, indent=2, default=str).splitlines()
    return sections


def save_run(
    kind: str,
    payload: dict[str, Any],
    root: Path | str | None = None,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    """Persist a run payload into ``.aasm/runs/<run_id>/`` as paginated Evidence Pages."""
    if not isinstance(payload, dict):
        raise TypeError("Evidence payload must be a JSON-serializable dict.")

    runs_dir = resolve_runs_dir(root)
    runs_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    seq = next(_RUN_SEQ)
    kind_slug = _sanitize_slug(kind, default="run")
    ts_part = now.strftime("%Y%m%d-%H%M%S-%f")[:-3] + "Z"
    suffix = secrets.token_hex(2)
    run_id = f"{ts_part}-{seq:04d}-{kind_slug}-{suffix}"
    created_at = now.isoformat().replace("+00:00", "Z")

    run_dir = runs_dir / run_id
    sections_dir = run_dir / "sections"
    sections_dir.mkdir(parents=True, exist_ok=True)

    summary = _build_summary(kind, payload, label=label)
    sections = _extract_sections(kind, payload, summary)
    section_counts = {name: _section_item_count(val) for name, val in sections.items()}

    for sec_name, sec_val in sections.items():
        (sections_dir / f"{sec_name}.json").write_text(
            json.dumps(sec_val, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    (run_dir / "payload.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    meta: dict[str, Any] = {
        "run_id": run_id,
        "kind": kind,
        "label": label,
        "created_at": created_at,
        "seq": seq,
        "ok": payload.get("ok"),
        "sections": list(sections.keys()),
        "section_counts": section_counts,
        "summary": summary,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "run_id": run_id,
        "kind": kind,
        "created_at": created_at,
        "path": str(run_dir),
        "sections": meta["sections"],
        "section_counts": section_counts,
        "summary": summary,
    }


def list_runs(
    root: Path | str | None = None,
    *,
    kind: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """List saved runs in newest-first order with compact metadata only."""
    runs_dir = resolve_runs_dir(root)
    if not runs_dir.exists():
        return []

    records: list[tuple[tuple[str, int, str], dict[str, Any]]] = []
    for child in runs_dir.iterdir():
        if not child.is_dir():
            continue
        meta_path = child / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if kind and meta.get("kind") != kind:
            continue
        sort_key = (str(meta.get("created_at", "")), int(meta.get("seq", 0) or 0), str(meta.get("run_id", child.name)))
        entry = {
            "run_id": meta.get("run_id", child.name),
            "kind": meta.get("kind", "unknown"),
            "label": meta.get("label"),
            "created_at": meta.get("created_at"),
            "ok": meta.get("ok"),
            "sections": meta.get("sections", []),
            "section_counts": meta.get("section_counts", {}),
            "summary": meta.get("summary", {}),
            "path": str(child),
        }
        records.append((sort_key, entry))

    records.sort(key=lambda pair: pair[0], reverse=True)
    start = max(0, int(offset))
    count = max(0, int(limit))
    return [entry for _, entry in records[start : start + count]]


def _paginate_value(value: Any, offset: int, limit: int) -> tuple[int, list[Any], Any]:
    start = max(0, int(offset))
    count = max(0, int(limit))

    if isinstance(value, list):
        total = len(value)
        sliced = value[start : start + count]
        return total, sliced, sliced

    if isinstance(value, str):
        lines = value.splitlines()
        total = len(lines)
        sliced = lines[start : start + count]
        return total, sliced, "\n".join(sliced)

    if isinstance(value, dict):
        pairs = list(value.items())
        total = len(pairs)
        sliced_pairs = pairs[start : start + count]
        items = [{"key": k, "value": v} for k, v in sliced_pairs]
        return total, items, dict(sliced_pairs)

    total = 1
    sliced = [value] if (start == 0 and count > 0) else []
    return total, sliced, (value if sliced else None)


def read_run(
    run_id: str,
    section: str | None = None,
    offset: int = 0,
    limit: int = 50,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Read a saved run overview or a paginated Evidence Page section.

    Args:
        run_id: Target run ID, or ``"latest"`` for the most recent saved run.
        section: Section name (e.g. ``"sass"``, ``"resources"``, ``"claim_card"``, ``"raw"``).
            When ``None``, returns the compact run overview without large payloads.
        offset: Zero-based item/line/key offset within the section.
        limit: Maximum number of items/lines/keys to return in this page.
        root: Optional project root directory (defaults to ``$AASM_ROOT`` or CWD).
    """
    runs_dir = resolve_runs_dir(root)
    resolved_id = run_id
    if run_id == "latest":
        recent = list_runs(root=runs_dir, limit=1)
        if not recent:
            return {"ok": False, "error": "No saved runs found in Evidence Store.", "runs_dir": str(runs_dir)}
        resolved_id = str(recent[0]["run_id"])

    if not _is_safe_token(resolved_id):
        return {"ok": False, "error": f"Invalid run_id '{run_id}'", "run_id": run_id}

    run_dir = runs_dir / resolved_id
    meta_path = run_dir / "meta.json"
    if not meta_path.is_file():
        return {"ok": False, "error": f"Run '{resolved_id}' not found", "run_id": resolved_id}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if section is None:
        return {
            "ok": True,
            "run_id": resolved_id,
            "kind": meta.get("kind"),
            "label": meta.get("label"),
            "created_at": meta.get("created_at"),
            "path": str(run_dir),
            "sections": meta.get("sections", []),
            "section_counts": meta.get("section_counts", {}),
            "summary": meta.get("summary", {}),
        }

    if not _is_safe_token(section):
        return {
            "ok": False,
            "error": f"Invalid section name '{section}'",
            "run_id": resolved_id,
            "available_sections": meta.get("sections", []),
        }

    sec_path = run_dir / "sections" / f"{section}.json"
    sec_value: Any
    if sec_path.is_file():
        sec_value = json.loads(sec_path.read_text(encoding="utf-8"))
    else:
        payload_path = run_dir / "payload.json"
        payload = json.loads(payload_path.read_text(encoding="utf-8")) if payload_path.is_file() else {}
        if section in payload:
            sec_value = payload[section]
        else:
            return {
                "ok": False,
                "error": f"Unknown section '{section}' for run '{resolved_id}'",
                "run_id": resolved_id,
                "available_sections": meta.get("sections", []),
            }

    eff_offset = max(0, int(offset))
    eff_limit = max(0, int(limit))
    total, items, data = _paginate_value(sec_value, eff_offset, eff_limit)
    returned = len(items)
    has_more = (eff_offset + returned) < total
    next_offset = (eff_offset + returned) if has_more else None

    return {
        "ok": True,
        "run_id": resolved_id,
        "kind": meta.get("kind"),
        "section": section,
        "offset": eff_offset,
        "limit": eff_limit,
        "total": total,
        "returned": returned,
        "has_more": has_more,
        "next_offset": next_offset,
        "items": items,
        "data": data,
    }


__all__ = [
    "list_runs",
    "read_run",
    "resolve_runs_dir",
    "save_run",
]
