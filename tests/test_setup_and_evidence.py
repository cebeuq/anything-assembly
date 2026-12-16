"""Tests for setup_wizard, evidence store, and worker client connection resolution.

All filesystem operations run inside temporary directories — never touching real user home configs.
"""

from __future__ import annotations

import http.server
import json
import os
import socket
import subprocess
import tempfile
import threading
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from anything_assembly import client as aasm_client
from anything_assembly import evidence, setup_wizard


class _MockWorkerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"ok": True, "service": "mock-worker"})
            return
        if self.path == "/doctor":
            self._send_json(200, {"ok": True, "gpus": [{"index": 0, "name": "Mock GPU"}]})
            return
        self._send_json(404, {"ok": False, "error": f"not found: {self.path}"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path == "/hw/probe":
            self._send_json(200, {"ok": True, "echo_devices": body.get("devices")})
            return
        self._send_json(404, {"ok": False, "error": f"not found: {self.path}"})


class TestSetupWizard(unittest.TestCase):
    def test_dry_run_default_does_not_write_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            (home / ".claude").mkdir()

            res = setup_wizard.run_setup(home=home)
            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], "dry-run")
            self.assertTrue(res["dry_run"])
            self.assertFalse(res["applied"])
            self.assertEqual(res["targets"], ["claude"])
            self.assertFalse((home / ".claude.json").exists())

            # Explicit dry_run=True overrides apply=True for safety.
            res2 = setup_wizard.run_setup(home=home, apply=True, dry_run=True)
            self.assertTrue(res2["dry_run"])
            self.assertFalse(res2["applied"])
            self.assertFalse((home / ".claude.json").exists())

    def test_apply_merges_existing_json_without_clobbering_servers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            claude_cfg = home / ".claude.json"
            existing = {
                "theme": "dark",
                "numStartups": 42,
                "mcpServers": {
                    "filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem"]},
                    "git": {"command": "uvx", "args": ["mcp-server-git"]},
                },
            }
            claude_cfg.write_text(json.dumps(existing, indent=2), encoding="utf-8")

            res = setup_wizard.run_setup(
                home=home,
                client="claude",
                apply=True,
                worker_url="http://127.0.0.1:7420",
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], "apply")
            self.assertTrue(res["applied"])
            act = res["actions"][0]
            self.assertEqual(act["action"], "merge")
            self.assertTrue(act["applied"])
            self.assertEqual(act["preserved_servers"], ["filesystem", "git"])

            written = json.loads(claude_cfg.read_text(encoding="utf-8"))
            self.assertEqual(written["theme"], "dark")
            self.assertEqual(written["numStartups"], 42)
            self.assertIn("filesystem", written["mcpServers"])
            self.assertIn("git", written["mcpServers"])
            self.assertIn("anything-assembly", written["mcpServers"])
            self.assertEqual(
                written["mcpServers"]["anything-assembly"]["env"]["AASM_WORKER_URL"],
                "http://127.0.0.1:7420",
            )

            # Re-running with identical config is idempotent ("unchanged").
            res_again = setup_wizard.run_setup(
                home=home,
                client="claude",
                apply=True,
                worker_url="http://127.0.0.1:7420",
            )
            self.assertTrue(res_again["ok"])
            self.assertEqual(res_again["actions"][0]["action"], "unchanged")
            self.assertFalse(res_again["actions"][0]["applied"])

            detected = setup_wizard.detect_clients(home=home)
            self.assertTrue(detected["claude"]["detected"])
            self.assertTrue(detected["claude"]["already_configured"])

    def test_apply_merges_cursor_and_codex_toml_non_destructively(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            (home / ".cursor").mkdir(parents=True)
            (home / ".codex").mkdir(parents=True)

            cursor_cfg = home / ".cursor" / "mcp.json"
            cursor_cfg.write_text(json.dumps({"mcpServers": {"other": {"command": "other-mcp"}}}), encoding="utf-8")

            codex_cfg = home / ".codex" / "config.toml"
            codex_cfg.write_text(
                'model = "o3"\n\n[mcp_servers.other]\ncommand = "other-mcp"\nargs = ["--stdio"]\n',
                encoding="utf-8",
            )

            res = setup_wizard.run_setup(home=home, client="all", apply=True, use_uvx=True)
            self.assertTrue(res["ok"])
            self.assertEqual(set(res["targets"]), {"cursor", "codex"})

            # Verify Cursor JSON preserved "other"
            cur_data = json.loads(cursor_cfg.read_text(encoding="utf-8"))
            self.assertIn("other", cur_data["mcpServers"])
            self.assertEqual(cur_data["mcpServers"]["anything-assembly"]["command"], "uvx")

            # Verify Codex TOML preserved model + [mcp_servers.other] and is valid TOML
            codex_data = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
            self.assertEqual(codex_data["model"], "o3")
            self.assertEqual(codex_data["mcp_servers"]["other"]["command"], "other-mcp")
            self.assertEqual(codex_data["mcp_servers"]["anything-assembly"]["command"], "uvx")

            # Updating Codex entry with SSH host updates in place without duplicating sections
            res2 = setup_wizard.run_setup(
                home=home,
                client="codex",
                apply=True,
                use_uvx=True,
                ssh_host="dev@gpu-node",
            )
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["actions"][0]["action"], "update")
            codex_data2 = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
            self.assertEqual(codex_data2["mcp_servers"]["other"]["command"], "other-mcp")
            self.assertEqual(
                codex_data2["mcp_servers"]["anything-assembly"]["env"]["AASM_SSH_HOST"],
                "dev@gpu-node",
            )

    def test_refuses_to_clobber_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            claude_cfg = home / ".claude.json"
            claude_cfg.write_text("{not valid json", encoding="utf-8")

            res = setup_wizard.run_setup(home=home, client="claude", apply=True)
            self.assertFalse(res["ok"])
            self.assertEqual(res["actions"][0]["action"], "error")
            self.assertEqual(claude_cfg.read_text(encoding="utf-8"), "{not valid json")

    def test_install_skill_into_temp_skill_dir_and_temp_home(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            custom_skills = Path(td) / "custom-skills"
            home.mkdir()

            # Dry-run preview does not create file
            preview = setup_wizard.run_setup(
                home=home,
                client="generic",
                install_skill=True,
                skill_dir=custom_skills,
                apply=False,
            )
            self.assertTrue(preview["ok"])
            self.assertIsNotNone(preview["skill"])
            self.assertEqual(preview["skill"]["action"], "install")
            self.assertFalse(preview["skill"]["applied"])
            expected_dest = custom_skills / "anything-assembly" / "SKILL.md"
            self.assertFalse(expected_dest.exists())

            # Apply copies bundled SKILL.md cleanly
            applied = setup_wizard.run_setup(
                home=home,
                client="generic",
                install_skill=True,
                skill_dir=custom_skills,
                apply=True,
            )
            self.assertTrue(applied["ok"])
            self.assertTrue(applied["skill"]["applied"])
            self.assertTrue(expected_dest.is_file())
            self.assertIn("anything-assembly", expected_dest.read_text(encoding="utf-8"))

            # Re-running install_skill is idempotent
            again = setup_wizard.install_skill(home=home, skill_dir=custom_skills, apply=True)
            self.assertTrue(again["ok"])
            self.assertEqual(again["action"], "unchanged")

            # Default skill_dir=None installs into <temp_home>/.agents/skills/anything-assembly/SKILL.md
            default_res = setup_wizard.install_skill(home=home, apply=True)
            self.assertTrue(default_res["ok"])
            self.assertTrue((home / ".agents" / "skills" / "anything-assembly" / "SKILL.md").is_file())

    def test_invalid_client_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                setup_wizard.run_setup(home=td, client="unknown-ide")


class TestEvidenceStore(unittest.TestCase):
    def test_save_list_and_paginated_read_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(evidence.list_runs(root=root), [])

            sass_lines = [f"/*{i * 16:04x}*/ HMMA.16816.F32 R{i % 32}, R2, R8, R{i % 32};" for i in range(120)]
            eval_payload = {
                "ok": True,
                "verdict": "PASS",
                "contract": "fused_silu_mul_f32",
                "entry": "silu_mul_vec4",
                "resources": {"regs": 32, "smem_bytes": 0, "occupancy_pct": 100.0, "spills": 0},
                "sass": sass_lines,
                "claim_card": {
                    "verdict": "PASS",
                    "signature": "sha256:deadbeef",
                    "pct_sol": 94.2,
                    "median_us": 148.5,
                    "bw_gb_s": 310.4,
                },
            }
            saved1 = evidence.save_run("eval", eval_payload, root=root, label="silu-v1")
            self.assertTrue(saved1["ok"])
            self.assertIn("sass", saved1["sections"])
            self.assertIn("resources", saved1["sections"])
            self.assertIn("claim_card", saved1["sections"])
            self.assertIn("raw", saved1["sections"])
            self.assertEqual(saved1["section_counts"]["sass"], 120)

            saved2 = evidence.save_run(
                "ingest",
                {
                    "ok": True,
                    "target": "qwen3.5-0.8b",
                    "model": {"name": "Qwen/Qwen3.5-0.8B", "active_params_b": 0.75},
                    "diagnosis": {"dominant_bound": "memory-bound"},
                    "recommendation": {"rung": "R4"},
                },
                root=root,
            )
            self.assertTrue(saved2["ok"])

            # list_runs returns newest first and supports kind filtering + pagination
            all_runs = evidence.list_runs(root=root)
            self.assertEqual(len(all_runs), 2)
            self.assertEqual(all_runs[0]["run_id"], saved2["run_id"])
            self.assertEqual(all_runs[1]["run_id"], saved1["run_id"])

            only_eval = evidence.list_runs(root=root, kind="eval")
            self.assertEqual([r["run_id"] for r in only_eval], [saved1["run_id"]])

            paged_list = evidence.list_runs(root=root, offset=1, limit=1)
            self.assertEqual([r["run_id"] for r in paged_list], [saved1["run_id"]])

            # read_run overview (section=None) + "latest" alias
            latest = evidence.read_run("latest", root=root)
            self.assertTrue(latest["ok"])
            self.assertEqual(latest["run_id"], saved2["run_id"])
            self.assertNotIn("items", latest)

            # Paginate SASS lines: page 1 (0..25), middle page (50..75), tail page (100..120)
            p1 = evidence.read_run(saved1["run_id"], section="sass", offset=0, limit=25, root=root)
            self.assertTrue(p1["ok"])
            self.assertEqual(p1["total"], 120)
            self.assertEqual(p1["returned"], 25)
            self.assertTrue(p1["has_more"])
            self.assertEqual(p1["next_offset"], 25)
            self.assertEqual(p1["items"][0], sass_lines[0])
            self.assertEqual(p1["items"][-1], sass_lines[24])

            p_tail = evidence.read_run(saved1["run_id"], section="sass", offset=100, limit=30, root=root)
            self.assertTrue(p_tail["ok"])
            self.assertEqual(p_tail["returned"], 20)
            self.assertFalse(p_tail["has_more"])
            self.assertIsNone(p_tail["next_offset"])
            self.assertEqual(p_tail["items"][-1], sass_lines[119])

            # Dict section pagination (resources)
            res_page = evidence.read_run(saved1["run_id"], section="resources", offset=1, limit=2, root=root)
            self.assertTrue(res_page["ok"])
            self.assertEqual(res_page["total"], 4)
            self.assertEqual(res_page["returned"], 2)
            self.assertTrue(res_page["has_more"])
            self.assertEqual(len(res_page["data"]), 2)

            # Claim card section
            cc_page = evidence.read_run(saved1["run_id"], section="claim_card", offset=0, limit=10, root=root)
            self.assertTrue(cc_page["ok"])
            self.assertEqual(cc_page["data"]["verdict"], "PASS")
            self.assertEqual(cc_page["data"]["pct_sol"], 94.2)

    def test_error_handling_and_path_traversal_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertFalse(evidence.read_run("latest", root=root)["ok"])
            self.assertFalse(evidence.read_run("../escape", root=root)["ok"])
            self.assertFalse(evidence.read_run("does-not-exist", root=root)["ok"])

            saved = evidence.save_run("build", {"ok": True, "arch": "sm_86"}, root=root)
            bad_sec = evidence.read_run(saved["run_id"], section="../secret", root=root)
            self.assertFalse(bad_sec["ok"])
            missing_sec = evidence.read_run(saved["run_id"], section="nonexistent", root=root)
            self.assertFalse(missing_sec["ok"])
            self.assertIn("available_sections", missing_sec)


class TestClientConnectionAndGpuDetection(unittest.TestCase):
    def test_connection_resolution_priority_order(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"AASM_WORKER_URL", "AASM_SSH_HOST", "AASM_REMOTE_PORT", "AASM_TUNNEL_PORT"}
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            # 1. Default local fallback
            r_local = aasm_client.resolve_worker_connection()
            self.assertEqual(r_local["mode"], "local")
            self.assertEqual(r_local["url"], aasm_client.DEFAULT_LOCAL_WORKER_URL)

            # 2. AASM_SSH_HOST takes precedence over local fallback
            with mock.patch.dict(
                os.environ,
                {"AASM_SSH_HOST": "dev@gpu-host", "AASM_REMOTE_PORT": "7421", "AASM_TUNNEL_PORT": "17421"},
            ):
                r_ssh = aasm_client.resolve_worker_connection()
                self.assertEqual(r_ssh["mode"], "ssh_tunnel")
                self.assertEqual(r_ssh["ssh_host"], "dev@gpu-host")
                self.assertEqual(r_ssh["remote_port"], 7421)
                self.assertEqual(r_ssh["local_port"], 17421)

            # 3. AASM_WORKER_URL takes strict priority over AASM_SSH_HOST
            with mock.patch.dict(
                os.environ,
                {"AASM_WORKER_URL": "http://10.0.0.5:7420/", "AASM_SSH_HOST": "dev@gpu-host"},
            ):
                r_direct = aasm_client.resolve_worker_connection()
                self.assertEqual(r_direct["mode"], "direct")
                self.assertEqual(r_direct["url"], "http://10.0.0.5:7420")

            # 4. Explicit args override env vars
            r_override = aasm_client.resolve_worker_connection(worker_url="http://127.0.0.1:9999/")
            self.assertEqual(r_override["mode"], "direct")
            self.assertEqual(r_override["url"], "http://127.0.0.1:9999")

    def test_connect_worker_against_local_mock_http_server(self) -> None:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockWorkerHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            with aasm_client.connect_worker(worker_url=url) as client:
                self.assertTrue(client.health())
                doc = client.get("/doctor")
                self.assertTrue(doc["ok"])
                probe = client.post("/hw/probe", {"devices": "auto"})
                self.assertTrue(probe["ok"])
                self.assertEqual(probe["echo_devices"], "auto")

            # Backward-compatible SSHTunnel alias also supports direct mode
            with aasm_client.SSHTunnel(worker_url=url) as client:
                self.assertTrue(client.get("/doctor")["ok"])
        finally:
            server.shutdown()
            server.server_close()

    def test_unreachable_worker_raises_friendly_error(self) -> None:
        # Pick an unbound local port so connection is refused immediately.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            unused_port = s.getsockname()[1]

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"AASM_WORKER_URL", "AASM_SSH_HOST"}
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            with self.assertRaises(aasm_client.WorkerConnectionError) as ctx:
                with aasm_client.connect_worker(local_url=f"http://127.0.0.1:{unused_port}"):
                    pass
            msg = str(ctx.exception)
            self.assertIn("aasm worker start", msg)
            self.assertTrue("AASM_WORKER_URL" in msg or "local worker" in msg)

    def test_detect_local_gpus_graceful_fallback_and_csv_parsing(self) -> None:
        with mock.patch("anything_assembly.client.subprocess.run", side_effect=FileNotFoundError):
            self.assertEqual(aasm_client.detect_local_gpus(), [])

        failed = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=1, stdout="", stderr="failed")
        with mock.patch("anything_assembly.client.subprocess.run", return_value=failed):
            self.assertEqual(aasm_client.detect_local_gpus(), [])

        sample_csv = "0, NVIDIA GeForce RTX 3060, 8.6, 12288\n1, NVIDIA H100 80GB HBM3, 9.0, 81559\n"
        ok_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout=sample_csv, stderr="")
        with mock.patch("anything_assembly.client.subprocess.run", return_value=ok_proc):
            gpus = aasm_client.detect_local_gpus()
            self.assertEqual(len(gpus), 2)
            self.assertEqual(gpus[0]["index"], 0)
            self.assertEqual(gpus[0]["name"], "NVIDIA GeForce RTX 3060")
            self.assertEqual(gpus[0]["compute_cap"], "8.6")
            self.assertEqual(gpus[0]["memory_mb"], 12288)
            self.assertEqual(gpus[1]["index"], 1)
            self.assertEqual(gpus[1]["memory_mb"], 81559)


if __name__ == "__main__":
    unittest.main()
