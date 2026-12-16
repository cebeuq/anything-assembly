"""Zero-dependency interactive/CLI setup wizard for anything-assembly (`aasm setup`).

Detects installed coding-agent MCP configurations (Claude Code, Cursor, Codex,
and generic MCP JSON), safely merges the ``anything-assembly`` MCP server entry
without clobbering existing keys or other servers, and optionally installs the
``anything-assembly`` agent skill (``SKILL.md``).

Defaults to safe ``dry-run`` preview mode; pass ``apply=True`` (``--apply``) to
write changes to disk.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

from anything_assembly.client import detect_local_gpus


SERVER_NAME = "anything-assembly"
SUPPORTED_CLIENTS = ("claude", "cursor", "codex", "generic")

_CODEX_SECTION_RE = re.compile(
    r"""^\s*\[mcp_servers\.(?:anything-assembly|"anything-assembly"|'anything-assembly')(\.env)?\]\s*(?:#.*)?$"""
)
_ANY_TOML_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]\s*(?:#.*)?$")


def _resolve_home(home: Path | str | None = None) -> Path:
    return Path(home).expanduser().resolve() if home is not None else Path.home().resolve()


def _client_specs(home_dir: Path, generic_path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    gen_path = Path(generic_path).expanduser().resolve() if generic_path is not None else (home_dir / ".mcp.json")
    return {
        "claude": {
            "client": "claude",
            "label": "Claude Code",
            "format": "json",
            "path": home_dir / ".claude.json",
            "probe_paths": [home_dir / ".claude.json", home_dir / ".claude"],
        },
        "cursor": {
            "client": "cursor",
            "label": "Cursor",
            "format": "json",
            "path": home_dir / ".cursor" / "mcp.json",
            "probe_paths": [home_dir / ".cursor" / "mcp.json", home_dir / ".cursor"],
        },
        "codex": {
            "client": "codex",
            "label": "Codex",
            "format": "toml",
            "path": home_dir / ".codex" / "config.toml",
            "probe_paths": [home_dir / ".codex" / "config.toml", home_dir / ".codex"],
        },
        "generic": {
            "client": "generic",
            "label": "Generic MCP JSON",
            "format": "json",
            "path": gen_path,
            "probe_paths": [gen_path],
        },
    }


def detect_clients(
    home: Path | str | None = None,
    generic_path: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Inspect ``home`` for installed coding-agent MCP configuration files."""
    home_dir = _resolve_home(home)
    specs = _client_specs(home_dir, generic_path=generic_path)
    result: dict[str, dict[str, Any]] = {}
    for name, spec in specs.items():
        cfg_path: Path = spec["path"]
        detected = any(p.exists() for p in spec["probe_paths"])
        configured = False
        if cfg_path.is_file():
            configured = _is_server_configured(cfg_path, spec["format"])
        result[name] = {
            "client": name,
            "label": spec["label"],
            "format": spec["format"],
            "path": str(cfg_path),
            "detected": detected,
            "config_exists": cfg_path.is_file(),
            "already_configured": configured,
        }
    return result


def _is_server_configured(path: Path, fmt: str) -> bool:
    try:
        raw = path.read_text(encoding="utf-8")
        if fmt == "json":
            data = json.loads(raw)
            return isinstance(data, dict) and isinstance(data.get("mcpServers"), dict) and SERVER_NAME in data["mcpServers"]
        if fmt == "toml":
            data = tomllib.loads(raw)
            servers = data.get("mcp_servers")
            return isinstance(servers, dict) and SERVER_NAME in servers
    except Exception:
        return False
    return False


def build_mcp_server_entry(
    command: str | None = None,
    args: list[str] | None = None,
    worker_url: str | None = None,
    ssh_host: str | None = None,
    use_uvx: bool = False,
) -> dict[str, Any]:
    """Build the MCP server launch entry for ``anything-assembly``."""
    if command:
        cmd = command
        cmd_args = list(args) if args is not None else []
    elif use_uvx:
        cmd = "uvx"
        cmd_args = ["--from", "anything-assembly", "anything-assembly-mcp"]
    elif shutil.which("anything-assembly-mcp"):
        cmd = "anything-assembly-mcp"
        cmd_args = []
    else:
        cmd = sys.executable
        cmd_args = ["-m", "anything_assembly.mcp_server"]

    entry: dict[str, Any] = {"command": cmd, "args": cmd_args}
    env_map: dict[str, str] = {}
    if worker_url:
        env_map["AASM_WORKER_URL"] = worker_url.strip()
    if ssh_host:
        env_map["AASM_SSH_HOST"] = ssh_host.strip()
    if env_map:
        entry["env"] = env_map
    return entry


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_format_toml_value(v) for v in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _render_codex_toml_block(entry: dict[str, Any]) -> str:
    lines = [
        f"[mcp_servers.{SERVER_NAME}]",
        f"command = {_format_toml_value(entry['command'])}",
        f"args = {_format_toml_value(entry.get('args', []))}",
    ]
    env_map = entry.get("env")
    if isinstance(env_map, dict) and env_map:
        lines.append("")
        lines.append(f"[mcp_servers.{SERVER_NAME}.env]")
        for k, v in env_map.items():
            key_repr = k if re.match(r"^[A-Za-z0-9_-]+$", k) else json.dumps(k)
            lines.append(f"{key_repr} = {_format_toml_value(str(v))}")
    return "\n".join(lines) + "\n"


def _merge_codex_toml_text(existing_text: str, entry: dict[str, Any]) -> tuple[str, str]:
    """Non-destructively insert or replace ``[mcp_servers.anything-assembly]`` in TOML."""
    parsed_existing: dict[str, Any] = {}
    if existing_text.strip():
        parsed_existing = tomllib.loads(existing_text)

    existing_entry = None
    if isinstance(parsed_existing.get("mcp_servers"), dict):
        existing_entry = parsed_existing["mcp_servers"].get(SERVER_NAME)
    if existing_entry == entry:
        return existing_text, "unchanged"

    block = _render_codex_toml_block(entry).rstrip("\n")
    if not existing_text.strip():
        merged = block + "\n"
        tomllib.loads(merged)
        return merged, "create"

    lines = existing_text.splitlines()
    out_lines: list[str] = []
    i = 0
    replaced = False
    while i < len(lines):
        if _CODEX_SECTION_RE.match(lines[i]):
            if not replaced:
                out_lines.extend(block.splitlines())
                replaced = True
            i += 1
            while i < len(lines) and not _ANY_TOML_HEADER_RE.match(lines[i]):
                i += 1
            continue
        out_lines.append(lines[i])
        i += 1

    if not replaced:
        if out_lines and out_lines[-1].strip() != "":
            out_lines.append("")
        out_lines.extend(block.splitlines())

    merged = "\n".join(out_lines).rstrip("\n") + "\n"
    # Validate merged TOML syntax and ensure our server section landed cleanly.
    validated = tomllib.loads(merged)
    if validated.get("mcp_servers", {}).get(SERVER_NAME) != entry:
        raise ValueError("Merged TOML validation mismatch for anything-assembly MCP server.")
    return merged, ("update" if existing_entry is not None else "merge")


def _plan_or_apply_json_config(
    spec: dict[str, Any],
    entry: dict[str, Any],
    apply: bool,
) -> dict[str, Any]:
    path: Path = spec["path"]
    existed = path.is_file()
    existing_data: dict[str, Any] = {}
    preserved_servers: list[str] = []

    if existed:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "ok": False,
                "client": spec["client"],
                "label": spec["label"],
                "format": "json",
                "path": str(path),
                "action": "error",
                "applied": False,
                "error": f"Refusing to overwrite invalid JSON config: {exc}",
            }
        if not isinstance(raw, dict):
            return {
                "ok": False,
                "client": spec["client"],
                "label": spec["label"],
                "format": "json",
                "path": str(path),
                "action": "error",
                "applied": False,
                "error": "Existing JSON config root must be an object; refusing to overwrite.",
            }
        existing_data = raw

    mcp_servers = existing_data.get("mcpServers")
    if mcp_servers is None:
        mcp_servers = {}
    elif not isinstance(mcp_servers, dict):
        return {
            "ok": False,
            "client": spec["client"],
            "label": spec["label"],
            "format": "json",
            "path": str(path),
            "action": "error",
            "applied": False,
            "error": "Existing `mcpServers` field is not a JSON object; refusing to overwrite.",
        }

    preserved_servers = sorted(k for k in mcp_servers.keys() if k != SERVER_NAME)
    if mcp_servers.get(SERVER_NAME) == entry:
        return {
            "ok": True,
            "client": spec["client"],
            "label": spec["label"],
            "format": "json",
            "path": str(path),
            "action": "unchanged",
            "applied": False,
            "already_configured": True,
            "preserved_servers": preserved_servers,
        }

    action = "create" if not existed else ("update" if SERVER_NAME in mcp_servers else "merge")
    merged_data = dict(existing_data)
    merged_servers = dict(mcp_servers)
    merged_servers[SERVER_NAME] = entry
    merged_data["mcpServers"] = merged_servers

    if apply:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(merged_data, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "client": spec["client"],
        "label": spec["label"],
        "format": "json",
        "path": str(path),
        "action": action,
        "applied": bool(apply),
        "already_configured": False,
        "preserved_servers": preserved_servers,
        "preview_entry": {SERVER_NAME: entry},
    }


def _plan_or_apply_toml_config(
    spec: dict[str, Any],
    entry: dict[str, Any],
    apply: bool,
) -> dict[str, Any]:
    path: Path = spec["path"]
    existed = path.is_file()
    existing_text = ""
    preserved_servers: list[str] = []

    if existed:
        try:
            existing_text = path.read_text(encoding="utf-8")
            parsed = tomllib.loads(existing_text) if existing_text.strip() else {}
        except (OSError, tomllib.TOMLDecodeError) as exc:
            return {
                "ok": False,
                "client": spec["client"],
                "label": spec["label"],
                "format": "toml",
                "path": str(path),
                "action": "error",
                "applied": False,
                "error": f"Refusing to overwrite invalid TOML config: {exc}",
            }
        servers = parsed.get("mcp_servers")
        if isinstance(servers, dict):
            preserved_servers = sorted(k for k in servers.keys() if k != SERVER_NAME)

    try:
        merged_text, action = _merge_codex_toml_text(existing_text, entry)
    except Exception as exc:
        return {
            "ok": False,
            "client": spec["client"],
            "label": spec["label"],
            "format": "toml",
            "path": str(path),
            "action": "error",
            "applied": False,
            "error": f"Failed to merge TOML config safely: {exc}",
        }

    if action == "unchanged":
        return {
            "ok": True,
            "client": spec["client"],
            "label": spec["label"],
            "format": "toml",
            "path": str(path),
            "action": "unchanged",
            "applied": False,
            "already_configured": True,
            "preserved_servers": preserved_servers,
        }

    if apply:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(merged_text, encoding="utf-8")

    return {
        "ok": True,
        "client": spec["client"],
        "label": spec["label"],
        "format": "toml",
        "path": str(path),
        "action": action,
        "applied": bool(apply),
        "already_configured": False,
        "preserved_servers": preserved_servers,
        "preview_toml": _render_codex_toml_block(entry).strip(),
    }


def find_bundled_skill_path() -> Path | None:
    """Locate bundled ``skills/anything-assembly/SKILL.md`` in both wheel and repo layouts."""
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "skills" / "anything-assembly" / "SKILL.md",
        here.parent / "SKILL.md",
    ]
    if len(here.parents) >= 3:
        candidates.append(here.parents[2] / "skills" / "anything-assembly" / "SKILL.md")
    candidates.extend(
        [
            Path.cwd() / "skills" / "anything-assembly" / "SKILL.md",
            Path(sys.prefix) / "share" / "anything-assembly" / "skills" / "anything-assembly" / "SKILL.md",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def install_skill(
    home: Path | str | None = None,
    skill_dir: Path | str | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """Copy ``skills/anything-assembly/SKILL.md`` into the user's agent skill directory."""
    src = find_bundled_skill_path()
    if src is None:
        return {
            "ok": False,
            "action": "error",
            "applied": False,
            "error": "Bundled skills/anything-assembly/SKILL.md could not be located.",
        }

    home_dir = _resolve_home(home)
    if skill_dir is not None:
        base_dir = Path(skill_dir).expanduser().resolve()
        dest = (base_dir / "SKILL.md") if base_dir.name == "anything-assembly" else (base_dir / "anything-assembly" / "SKILL.md")
    else:
        dest = home_dir / ".agents" / "skills" / "anything-assembly" / "SKILL.md"

    src_text = src.read_text(encoding="utf-8")
    if dest.is_file():
        try:
            if dest.read_text(encoding="utf-8") == src_text:
                return {
                    "ok": True,
                    "source": str(src),
                    "destination": str(dest),
                    "action": "unchanged",
                    "applied": False,
                    "bytes": len(src_text.encode("utf-8")),
                }
        except OSError:
            pass
        action = "update"
    else:
        action = "install"

    if apply:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(src_text, encoding="utf-8")

    return {
        "ok": True,
        "source": str(src),
        "destination": str(dest),
        "action": action,
        "applied": bool(apply),
        "bytes": len(src_text.encode("utf-8")),
    }


_install_skill_impl = install_skill


def run_setup(
    *,
    client: str = "all",
    apply: bool = False,
    dry_run: bool | None = None,
    install_skill: bool = False,
    skill_dir: Path | str | None = None,
    home: Path | str | None = None,
    generic_path: Path | str | None = None,
    worker_url: str | None = None,
    ssh_host: str | None = None,
    command: str | None = None,
    use_uvx: bool = False,
) -> dict[str, Any]:
    """Run the ``aasm setup`` wizard (dry-run by default; pass ``apply=True`` to write)."""
    normalized_client = client.strip().lower()
    if normalized_client != "all" and normalized_client not in SUPPORTED_CLIENTS:
        raise ValueError(
            f"Unsupported client '{client}'. Expected 'all' or one of: {', '.join(SUPPORTED_CLIENTS)}"
        )

    # Safe default: dry-run unless apply=True and dry_run is not explicitly True.
    do_apply = bool(apply) and (dry_run is not True)

    home_dir = _resolve_home(home)
    specs = _client_specs(home_dir, generic_path=generic_path)
    detected = detect_clients(home=home_dir, generic_path=generic_path)
    entry = build_mcp_server_entry(
        command=command,
        worker_url=worker_url,
        ssh_host=ssh_host,
        use_uvx=use_uvx,
    )

    if normalized_client == "all":
        targets = [c for c in SUPPORTED_CLIENTS if detected[c]["detected"]]
        if not targets:
            targets = ["generic"]
    else:
        targets = [normalized_client]

    actions: list[dict[str, Any]] = []
    for name in targets:
        spec = specs[name]
        if spec["format"] == "toml":
            actions.append(_plan_or_apply_toml_config(spec, entry, apply=do_apply))
        else:
            actions.append(_plan_or_apply_json_config(spec, entry, apply=do_apply))

    skill_result: dict[str, Any] | None = None
    if install_skill:
        skill_result = _install_skill_impl(home=home_dir, skill_dir=skill_dir, apply=do_apply)

    all_ok = all(a.get("ok", False) for a in actions) and (skill_result is None or bool(skill_result.get("ok", False)))
    return {
        "ok": all_ok,
        "mode": "apply" if do_apply else "dry-run",
        "dry_run": not do_apply,
        "applied": do_apply,
        "home": str(home_dir),
        "client_filter": normalized_client,
        "server_name": SERVER_NAME,
        "mcp_server_entry": entry,
        "generic_mcp_config": {"mcpServers": {SERVER_NAME: entry}},
        "detected_clients": detected,
        "targets": targets,
        "actions": actions,
        "skill": skill_result,
        "local_gpus": detect_local_gpus(),
    }


__all__ = [
    "SERVER_NAME",
    "SUPPORTED_CLIENTS",
    "build_mcp_server_entry",
    "detect_clients",
    "find_bundled_skill_path",
    "install_skill",
    "run_setup",
]
