"""End-to-end stdio JSON-RPC MCP server and CLI subprocess tests for anything-assembly."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


EXPECTED_MCP_TOOLS = {
    # Remote / GPU worker tools
    "aasm_doctor",
    "aasm_hw_probe",
    "aasm_build",
    "aasm_eval",
    "aasm_eval_batch",
    "aasm_sass_qualify",
    "aasm_ncu_profile",
    "aasm_exec",
    # Local zero-dependency tools
    "aasm_guidance",
    "aasm_primitives_verify",
    "aasm_ingest_model",
    "aasm_runs_list",
    "aasm_runs_read",
    "aasm_sass_inspect",
    "aasm_worker_capabilities",
    "aasm_pack_inspect",
    "aasm_claim_verify",
}


def _build_minimal_cubin(sections: list[tuple[str, bytes]]) -> bytes:
    """Build a minimal little-endian ELF64 binary with .text.* sections for local CLI/MCP tests."""
    shstr = bytearray(b"\x00")
    name_offsets: list[int] = [0]
    for sec_name, _ in sections:
        name_offsets.append(len(shstr))
        shstr.extend(sec_name.encode("utf-8") + b"\x00")
    shstrtab_off = len(shstr)
    shstr.extend(b".shstrtab\x00")

    buf = bytearray(64)
    sec_meta: list[tuple[int, int, int]] = [(0, 0, 0)]
    for idx, (_, data) in enumerate(sections, start=1):
        while len(buf) % 16 != 0:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
        sec_meta.append((name_offsets[idx], off, len(data)))

    while len(buf) % 16 != 0:
        buf.append(0)
    str_off = len(buf)
    buf.extend(shstr)
    sec_meta.append((shstrtab_off, str_off, len(shstr)))

    while len(buf) % 8 != 0:
        buf.append(0)
    e_shoff = len(buf)
    for sh_name, sh_offset, sh_size in sec_meta:
        sh = bytearray(64)
        struct.pack_into("<I", sh, 0, sh_name)
        struct.pack_into("<QQ", sh, 24, sh_offset, sh_size)
        buf.extend(sh)

    buf[0:4] = b"\x7fELF"
    buf[4] = 2
    buf[5] = 1
    buf[6] = 1
    struct.pack_into("<Q", buf, 40, e_shoff)
    struct.pack_into("<HHH", buf, 58, 64, len(sec_meta), len(sec_meta) - 1)
    return bytes(buf)


def _encode_ctrl_hi64(stall: int, yld: int = 0, wr_bar: int = 7, rd_bar: int = 7, wait: int = 0, reuse: int = 0) -> int:
    return (
        ((stall & 0xF) << 41)
        | ((yld & 0x1) << 45)
        | ((wr_bar & 0x7) << 46)
        | ((rd_bar & 0x7) << 49)
        | ((wait & 0x3F) << 52)
        | ((reuse & 0xF) << 58)
    )


def _run_mcp_session(lines: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> list[dict]:
    payload = "\n".join(lines) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "anything_assembly.mcp_server"],
        input=payload,
        capture_output=True,
        text=True,
        timeout=20,
        cwd=str(cwd) if cwd else None,
        env=env,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]


def _run_cli(args: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "anything_assembly.cli", *args],
        capture_output=True,
        text=True,
        timeout=20,
        cwd=str(cwd) if cwd else None,
        env=env,
        check=check,
    )


class TestMcpStdioContract(unittest.TestCase):
    def test_full_stdio_lifecycle_and_all_local_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cubin_path = root / "sample.cubin"
            hi0 = _encode_ctrl_hi64(stall=4, yld=0, reuse=0x1)
            hi1 = _encode_ctrl_hi64(stall=2, yld=1, wr_bar=2, wait=0x04)
            cubin_bytes = _build_minimal_cubin(
                [(".text.demo_gemm", struct.pack("<QQQQ", 0x1111, hi0, 0x2222, hi1))]
            )
            cubin_path.write_bytes(cubin_bytes)

            messages = [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                # Notification must NOT produce a response!
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}),
                # Local tool 1: aasm_guidance (list + topic)
                json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "aasm_guidance", "arguments": {}}}),
                json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "aasm_guidance", "arguments": {"topic": "arch/sm86"}}}),
                # Local tool 2: aasm_primitives_verify
                json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "aasm_primitives_verify", "arguments": {}}}),
                # Local tool 3: aasm_ingest_model (save=True into temp root)
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "aasm_ingest_model",
                        "arguments": {"target": "qwen3.5-0.8b", "gpu": "rtx3060", "save": True, "root": str(root)},
                    },
                }),
                # Local tool 4: aasm_runs_list
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "aasm_runs_list", "arguments": {"root": str(root)}},
                }),
                # Local tool 5: aasm_runs_read (overview + paginated section)
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {
                        "name": "aasm_runs_read",
                        "arguments": {"run_id": "latest", "section": "lanes", "offset": 0, "limit": 2, "root": str(root)},
                    },
                }),
                # Local tool 6a: aasm_sass_inspect (control word decode + patch)
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "aasm_sass_inspect",
                        "arguments": {"hi64": f"0x{hi0:016x}", "patch_stall": 1, "patch_yield": 1, "patch_reuse": 3},
                    },
                }),
                # Local tool 6b: aasm_sass_inspect (ELF64 cubin)
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "aasm_sass_inspect", "arguments": {"cubin_path": str(cubin_path)}},
                }),
            ]

            resps = _run_mcp_session(messages, cwd=root)
            # 12 messages sent, 1 notification -> exactly 11 responses
            self.assertEqual(len(resps), 11)
            by_id = {r["id"]: r for r in resps}

            # 1. initialize
            init_res = by_id[1]["result"]
            self.assertEqual(init_res["serverInfo"]["name"], "anything-assembly-mcp")
            self.assertEqual(init_res["serverInfo"]["version"], "0.5.0")
            self.assertEqual(init_res["protocolVersion"], "2024-11-05")
            self.assertIn("tools", init_res["capabilities"])

            # 2. ping
            self.assertEqual(by_id[2]["result"], {})

            # 3. tools/list
            tools = by_id[3]["result"]["tools"]
            tool_names = {t["name"] for t in tools}
            self.assertEqual(tool_names, EXPECTED_MCP_TOOLS)
            for t in tools:
                self.assertIn("description", t)
                self.assertIn("inputSchema", t)

            # 4 & 5. aasm_guidance
            guid_list = json.loads(by_id[4]["result"]["content"][0]["text"])
            self.assertTrue(guid_list["ok"])
            self.assertIn("arch/sm86", guid_list["topics"])
            self.assertIn("arch/sm100", guid_list["topics"])
            self.assertIn("arch/sm120", guid_list["topics"])
            guid_sm86 = json.loads(by_id[5]["result"]["content"][0]["text"])
            self.assertTrue(guid_sm86["ok"])
            self.assertIn("SM 8.6", guid_sm86["content"])

            # 6. aasm_primitives_verify
            prim = json.loads(by_id[6]["result"]["content"][0]["text"])
            self.assertTrue(prim["ok"])
            self.assertTrue(prim["verified"]["lossless_12bit_bf16_bit_exact"])
            self.assertTrue(prim["verified"]["q8_0x6400_exact"])
            self.assertTrue(prim["verified"]["ampere_ctrl_roundtrip"])
            self.assertTrue(prim["verified"]["multi_arch_kernels"]["ok"])

            # 7. aasm_ingest_model
            ing = json.loads(by_id[7]["result"]["content"][0]["text"])
            self.assertTrue(ing["ok"])
            self.assertEqual(ing["model"]["id"], "qwen3.5-0.8b")
            self.assertIn("evidence_run_id", ing)

            # 8. aasm_runs_list
            runs_list = json.loads(by_id[8]["result"]["content"][0]["text"])
            self.assertTrue(runs_list["ok"])
            self.assertEqual(runs_list["count"], 1)
            self.assertEqual(runs_list["runs"][0]["run_id"], ing["evidence_run_id"])

            # 9. aasm_runs_read
            runs_read = json.loads(by_id[9]["result"]["content"][0]["text"])
            self.assertTrue(runs_read["ok"])
            self.assertEqual(runs_read["section"], "lanes")
            self.assertEqual(runs_read["total"], 3)
            self.assertEqual(runs_read["returned"], 2)
            self.assertTrue(runs_read["has_more"])
            self.assertEqual(runs_read["next_offset"], 2)

            # 10. aasm_sass_inspect control word
            sass_cw = json.loads(by_id[10]["result"]["content"][0]["text"])
            self.assertTrue(sass_cw["ok"])
            self.assertEqual(sass_cw["ctrl"]["stall"], 4)
            self.assertEqual(sass_cw["ctrl"]["reuse"], 1)
            self.assertEqual(sass_cw["patched_ctrl"]["stall"], 1)
            self.assertEqual(sass_cw["patched_ctrl"]["yield"], 1)
            self.assertEqual(sass_cw["patched_ctrl"]["reuse"], 3)

            # 11. aasm_sass_inspect cubin
            sass_cubin = json.loads(by_id[11]["result"]["content"][0]["text"])
            self.assertTrue(sass_cubin["ok"])
            self.assertEqual(sass_cubin["section_count"], 1)
            sec = sass_cubin["sections"][".text.demo_gemm"]
            self.assertEqual(sec["instruction_count"], 2)
            self.assertEqual(sec["stall_histogram"], {"2": 1, "4": 1})

    def test_mcp_error_handling_returns_is_error_without_crashing(self) -> None:
        messages = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            # Unknown tool -> must return isError=True, not crash
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "aasm_does_not_exist", "arguments": {}}}),
            # Valid tool raising ValueError -> must return isError=True, not crash
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "aasm_ingest_model", "arguments": {"target": "no-such-preset"}}}),
            # Unknown JSON-RPC method -> -32601 error
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "unknown/method", "params": {}}),
            # Malformed JSON -> -32700 parse error
            "{bad json line",
            # Verify stdio loop is STILL alive and responds cleanly afterwards!
            json.dumps({"jsonrpc": "2.0", "id": 5, "method": "ping", "params": {}}),
        ]
        resps = _run_mcp_session(messages)
        self.assertEqual(len(resps), 6)

        # Unknown tool -> isError=True
        r2 = resps[1]
        self.assertEqual(r2["id"], 2)
        self.assertTrue(r2["result"].get("isError"))
        body2 = json.loads(r2["result"]["content"][0]["text"])
        self.assertFalse(body2["ok"])
        self.assertIn("Unknown tool", body2["error"])

        # Tool exception -> isError=True
        r3 = resps[2]
        self.assertEqual(r3["id"], 3)
        self.assertTrue(r3["result"].get("isError"))
        body3 = json.loads(r3["result"]["content"][0]["text"])
        self.assertFalse(body3["ok"])

        # Unknown method -> JSON-RPC -32601
        self.assertEqual(resps[3]["error"]["code"], -32601)

        # Malformed JSON -> JSON-RPC -32700
        self.assertEqual(resps[4]["error"]["code"], -32700)

        # Alive check after errors
        self.assertEqual(resps[5]["id"], 5)
        self.assertEqual(resps[5]["result"], {})


class TestCliSubprocess(unittest.TestCase):
    def test_help_for_root_and_subcommands(self) -> None:
        subcommands = [
            ["--help"],
            ["setup", "--help"],
            ["runs", "--help"],
            ["runs", "list", "--help"],
            ["runs", "show", "--help"],
            ["ingest", "--help"],
            ["sass-profile", "--help"],
            ["primitives", "--help"],
            ["guidance", "--help"],
            ["doctor", "--help"],
            ["hw", "--help"],
            ["build", "--help"],
            ["eval", "--help"],
            ["ncu", "--help"],
            ["referee-selftest", "--help"],
            ["trace", "--help"],
            ["worker", "--help"],
            ["worker", "check", "--help"],
            ["worker", "start", "--help"],
            ["pack", "--help"],
            ["pack", "inspect", "--help"],
            ["pack", "verify", "--help"],
            ["claim", "--help"],
            ["claim", "verify", "--help"],
        ]
        for argv in subcommands:
            proc = _run_cli(argv)
            self.assertEqual(proc.returncode, 0, f"CLI {argv} failed: {proc.stderr}")
            self.assertIn("usage:", proc.stdout.lower())

    def test_cli_local_commands_json_and_human_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "proj"
            home = Path(td) / "fake_home"
            skill_dir = Path(td) / "skills"
            root.mkdir()
            home.mkdir()
            env = {**os.environ, "HOME": str(home), "AASM_ROOT": str(root)}

            # 1. primitives --verify (both --json placements + human-readable)
            p_json1 = _run_cli(["--json", "primitives", "--verify"], cwd=root, env=env)
            self.assertTrue(json.loads(p_json1.stdout)["ok"])
            p_json2 = _run_cli(["primitives", "--verify", "--json"], cwd=root, env=env)
            self.assertTrue(json.loads(p_json2.stdout)["ok"])
            p_human = _run_cli(["primitives", "--verify"], cwd=root, env=env)
            self.assertIn("PASSED", p_human.stdout)

            # 2. guidance --list and topic read
            g_list = json.loads(_run_cli(["guidance", "--list", "--json"], cwd=root, env=env).stdout)
            self.assertIn("arch/sm86", g_list["topics"])
            g_read = _run_cli(["guidance", "arch/sm86"], cwd=root, env=env)
            self.assertIn("SM 8.6", g_read.stdout)

            # 3. ingest (preset JSON, list-presets, human-readable, and --save into temp root)
            ing_json = json.loads(
                _run_cli(["ingest", "qwen3.5-0.8b", "--gpu", "rtx3060", "--save", "--root", str(root), "--json"], cwd=root, env=env).stdout
            )
            self.assertTrue(ing_json["ok"])
            self.assertEqual(ing_json["model"]["id"], "qwen3.5-0.8b")
            self.assertIn("run_id", ing_json)

            presets_json = json.loads(_run_cli(["ingest", "--list-presets", "--json"], cwd=root, env=env).stdout)
            self.assertGreaterEqual(len(presets_json["presets"]), 5)

            ing_human = _run_cli(["ingest", "dinov2-vit-b14", "--gpu", "h100"], cwd=root, env=env)
            self.assertIn("Roofline & Assembly Plan", ing_human.stdout)
            self.assertIn("compute-bound", ing_human.stdout.lower())

            # 4. runs list and runs show with pagination
            runs_list = json.loads(_run_cli(["runs", "list", "--root", str(root), "--json"], cwd=root, env=env).stdout)
            self.assertTrue(runs_list["ok"])
            self.assertEqual(runs_list["count"], 1)

            run_show = json.loads(
                _run_cli(
                    ["runs", "show", "latest", "--section", "raw", "--offset", "0", "--limit", "10", "--root", str(root), "--json"],
                    cwd=root,
                    env=env,
                ).stdout
            )
            self.assertTrue(run_show["ok"])
            self.assertEqual(run_show["returned"], 10)
            self.assertTrue(run_show["has_more"])

            # 5. setup --dry-run and --apply into isolated temp home & skill dir
            setup_dry = json.loads(
                _run_cli(["setup", "--dry-run", "--home", str(home), "--json"], cwd=root, env=env).stdout
            )
            self.assertTrue(setup_dry["ok"])
            self.assertTrue(setup_dry["dry_run"])
            self.assertFalse((home / ".claude.json").exists())

            setup_apply = json.loads(
                _run_cli(
                    [
                        "setup",
                        "--apply",
                        "--client",
                        "claude",
                        "--install-skill",
                        "--home",
                        str(home),
                        "--skill-dir",
                        str(skill_dir),
                        "--json",
                    ],
                    cwd=root,
                    env=env,
                ).stdout
            )
            self.assertTrue(setup_apply["ok"])
            self.assertTrue(setup_apply["applied"])
            self.assertTrue((home / ".claude.json").is_file())
            self.assertTrue((skill_dir / "anything-assembly" / "SKILL.md").is_file())

            # 6. sass-profile on synthetic ELF64 .cubin
            cubin_file = root / "kernel.cubin"
            hi = _encode_ctrl_hi64(stall=5, yld=1, reuse=0x2)
            cubin_file.write_bytes(_build_minimal_cubin([(".text.test_kernel", struct.pack("<QQ", 0xCAFE, hi))]))

            sp_json = json.loads(
                _run_cli(["sass-profile", str(cubin_file), "--save", "--root", str(root), "--json"], cwd=root, env=env).stdout
            )
            self.assertTrue(sp_json["ok"])
            self.assertEqual(sp_json["kernel_count"], 1)
            self.assertIn(".text.test_kernel", sp_json["sections"])
            self.assertEqual(sp_json["sections"][".text.test_kernel"]["insn_count"], 1)
            self.assertEqual(sp_json["sections"][".text.test_kernel"]["reuse_nonzero"], 1)

            sp_human = _run_cli(["sass-profile", str(cubin_file)], cwd=root, env=env)
            self.assertIn("SASS Profile:", sp_human.stdout)

            # 7. worker check + claim verify (offline Ed25519)
            w_check = json.loads(_run_cli(["worker", "check", "--json"], cwd=root, env=env).stdout)
            self.assertTrue(w_check["ok"])
            self.assertIn("tier", w_check)

            from anything_assembly import crypto

            kp = crypto.generate_keypair()
            signed = crypto.sign_claim(
                {
                    "contract": "vec_add_f32",
                    "passed": True,
                    "contract_hash": "0" * 64,
                    "plan_hash": "1" * 64,
                    "image_hashes": ["2" * 64],
                    "oracle_version": "aasm-contracts/1",
                    "policy_hash": "3" * 64,
                    "runner_hash": "4" * 64,
                    "referee_source_hash": "5" * 64,
                    "gpu_uuid": "GPU-0000",
                    "driver": "580.00",
                    "mode": "verify",
                    "stage_verdicts": {"compile": "PASS"},
                    "raw_evidence_hash": "6" * 64,
                },
                kp,
            )
            claim_file = root / "claim.json"
            claim_file.write_text(json.dumps(signed), encoding="utf-8")
            c_ok = json.loads(_run_cli(["claim", "verify", str(claim_file), "--pubkey", kp.public_hex, "--json"], cwd=root, env=env).stdout)
            self.assertTrue(c_ok["ok"])
            self.assertEqual(c_ok["reason"], "verified")

            # Tampered claim must exit non-zero
            tampered = dict(signed)
            tampered["passed"] = False
            tampered_file = root / "tampered.json"
            tampered_file.write_text(json.dumps(tampered), encoding="utf-8")
            c_bad = _run_cli(["claim", "verify", str(tampered_file), "--json"], cwd=root, env=env, check=False)
            self.assertNotEqual(c_bad.returncode, 0)
            self.assertFalse(json.loads(c_bad.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
