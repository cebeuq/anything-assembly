"""Automated public-release readiness and hygiene gate for anything-assembly."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from anything_assembly import mcp_server

REPO_ROOT = Path(__file__).resolve().parent.parent
GUIDANCE_DIR = REPO_ROOT / "src" / "anything_assembly" / "guidance"
SKILL_MD = REPO_ROOT / "skills" / "anything-assembly" / "SKILL.md"
MCP_CONTRACT_MD = REPO_ROOT / "docs" / "mcp-contract.md"
LICENSE_FILE = REPO_ROOT / "LICENSE"

# Constructed indirectly so this test file itself never contains literal private tokens.
FORBIDDEN_INFRA_TOKENS: tuple[str, ...] = (
    "kl" + "aus-7",
    "kl" + "aus-10",
    "kl" + "aus-hub",
    "100." + "80." + "232.",
    "tail" + "2124a5",
    "/us" + "ers/",  # a macOS home directory; lines are lowercased before the search
)

SCAN_TARGETS: tuple[str, ...] = (
    "src",
    "skills",
    "README.md",
    "docs",
    "pyproject.toml",
    "docker",
    "examples",
    "runner",
    "tests",
    ".github",
)

SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".cubin", ".png", ".jpg", ".jpeg", ".gif", ".whl"}


def _iter_scan_files() -> list[Path]:
    files: list[Path] = []
    for rel in SCAN_TARGETS:
        target = REPO_ROOT / rel
        if not target.exists():
            continue
        if target.is_file():
            files.append(target)
        else:
            for path in sorted(target.rglob("*")):
                if not path.is_file():
                    continue
                if "__pycache__" in path.parts:
                    continue
                if path.suffix.lower() in SKIP_SUFFIXES:
                    continue
                files.append(path)
    return files


def _extract_skill_guidance_topics(skill_text: str) -> set[str]:
    topics: set[str] = set()
    # 1. Backticked canonical guidance topic references (e.g., `arch/sm86`, `ladder`, `patterns/w4a16-marlin`).
    for m in re.finditer(r"`((?:arch|patterns)/[a-z0-9/_-]+|ladder|referee)`", skill_text):
        topics.add(m.group(1))
    # 2. Explicit `aasm guidance <topic>` or `aasm guidance --topic <topic>` CLI examples.
    for m in re.finditer(r"aasm\s+guidance\s+(?:--topic\s+)?([a-zA-Z0-9][a-zA-Z0-9/_-]*)", skill_text):
        cand = m.group(1)
        if not cand.startswith("-"):
            topics.add(cand)
    return topics


def _extract_documented_mcp_tools(doc_text: str) -> set[str]:
    tools: set[str] = set()
    # Match tool headings (##/### `aasm_...` or ##/### aasm_...)
    for m in re.finditer(r"^#{2,4}\s+`?(aasm_[a-z0-9_]+)`?\b", doc_text, flags=re.MULTILINE):
        tools.add(m.group(1))
    # Match markdown table first-column tool cells: | `aasm_...` |
    for m in re.finditer(r"^\|\s*`(aasm_[a-z0-9_]+)`\s*\|", doc_text, flags=re.MULTILINE):
        tools.add(m.group(1))
    # Fallback: if doc uses bullet lists like - `aasm_...`
    if not tools:
        for m in re.finditer(r"^\s*[-*]\s+`(aasm_[a-z0-9_]+)`", doc_text, flags=re.MULTILINE):
            tools.add(m.group(1))
    return tools


def _resolve_guidance_file(topic: str) -> Path | None:
    candidates = [
        GUIDANCE_DIR / f"{topic.replace('/', '_')}.md",
        GUIDANCE_DIR / f"{topic.replace('/', '_').replace('-', '_')}.md",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class TestPublicHygiene(unittest.TestCase):
    def test_license_exists_and_is_mit(self) -> None:
        self.assertTrue(LICENSE_FILE.is_file(), f"Missing LICENSE file at {LICENSE_FILE}")
        text = LICENSE_FILE.read_text(encoding="utf-8").strip()
        self.assertTrue(len(text) > 100, "LICENSE file is unexpectedly short or empty")
        lower = text.lower()
        self.assertIn("mit license", lower, "LICENSE does not appear to be MIT License")
        self.assertIn(
            "permission is hereby granted, free of charge",
            lower,
            "LICENSE is missing standard MIT grant language",
        )

    def test_zero_private_infra_leaks(self) -> None:
        violations: list[str] = []
        files = _iter_scan_files()
        self.assertGreater(len(files), 0, "No files found to scan for private infra leaks")
        for path in files:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), start=1):
                low = line.lower()
                for token in FORBIDDEN_INFRA_TOKENS:
                    if token in low:
                        rel = path.relative_to(REPO_ROOT)
                        violations.append(f"{rel}:{lineno}: contains '{token}'")
        self.assertEqual(
            violations,
            [],
            "Private infrastructure references leaked into public release files:\n  "
            + "\n  ".join(violations),
        )

    def test_skill_guidance_topics_resolve_to_markdown_files(self) -> None:
        self.assertTrue(SKILL_MD.is_file(), f"Missing {SKILL_MD}")
        skill_text = SKILL_MD.read_text(encoding="utf-8")
        mentioned = _extract_skill_guidance_topics(skill_text)
        self.assertTrue(
            len(mentioned) >= 4,
            f"Expected >= 4 guidance topics in SKILL.md, found: {sorted(mentioned)}",
        )
        missing_files: list[str] = []
        resolver_failures: list[str] = []
        for topic in sorted(mentioned):
            path = _resolve_guidance_file(topic)
            if path is None:
                missing_files.append(topic)
                continue
            self.assertGreater(path.stat().st_size, 0, f"Guidance file {path} is empty")
            try:
                res = mcp_server.handle_call("aasm_guidance", {"topic": topic})
                if "error" in res or not res.get("content"):
                    resolver_failures.append(f"{topic} -> {res}")
            except Exception as exc:
                resolver_failures.append(f"{topic} -> {type(exc).__name__}: {exc}")

        self.assertEqual(
            missing_files,
            [],
            f"Guidance topics mentioned in SKILL.md have no matching .md file in {GUIDANCE_DIR}: {missing_files}",
        )
        self.assertEqual(
            resolver_failures,
            [],
            f"Guidance topics mentioned in SKILL.md failed to resolve via aasm_guidance: {resolver_failures}",
        )

    def test_mcp_contract_docs_match_registered_tools(self) -> None:
        self.assertTrue(MCP_CONTRACT_MD.is_file(), f"Missing {MCP_CONTRACT_MD}")
        doc_text = MCP_CONTRACT_MD.read_text(encoding="utf-8")
        documented = _extract_documented_mcp_tools(doc_text)
        registered = {tool["name"] for tool in mcp_server.TOOLS}

        self.assertTrue(len(registered) > 0, "mcp_server.TOOLS is empty")
        self.assertTrue(
            len(documented) > 0,
            f"Could not extract any documented MCP tool names from {MCP_CONTRACT_MD}",
        )
        undocumented = sorted(registered - documented)
        stale_in_docs = sorted(documented - registered)
        self.assertEqual(
            undocumented,
            [],
            f"Registered MCP tools missing from docs/mcp-contract.md: {undocumented}",
        )
        self.assertEqual(
            stale_in_docs,
            [],
            f"Tools documented in docs/mcp-contract.md not found in mcp_server.TOOLS: {stale_in_docs}",
        )


if __name__ == "__main__":
    unittest.main()
