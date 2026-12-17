"""Compact stdio JSON-RPC MCP server for anything-assembly (aasm)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
import sys
from typing import Any

from anything_assembly.client import confirm_measurement_policy, connect_worker
from anything_assembly.evidence import list_runs, read_run, save_run
from anything_assembly.ingest import PRESET_NAMES, analyze_model, list_gpus, list_presets


SERVER_NAME = "anything-assembly-mcp"
SERVER_VERSION = "0.5.0"
PROTOCOL_VERSION = "2024-11-05"
GUIDANCE_DIR = Path(__file__).parent / "guidance"


POWER_PROPERTIES: dict[str, Any] = {
    "require_power_limit_w": {"type": "number", "description": "Refuse to measure unless the driver enforces a limit of at most this many watts."},
    "set_power_limit_w": {"type": "number", "description": "Set this limit first (needs root on the worker) and restore the old one afterwards."},
    "hot": {"type": "boolean", "default": False, "description": "Also time back-to-back calls after a soak, with power, energy and clocks."},
    "soak_ms": {"type": "integer", "default": 350, "description": "Soak before the hot window; implies hot."},
    "window_ms": {"type": "integer", "description": "Length of the hot window (default 500, or 1500 if the driver only reports averaged power)."},
    "repeat_checks": {"type": "integer", "default": 8, "description": "Runs compared bit for bit in the determinism stage (minimum 8)."},
}

TOOLS: list[dict[str, Any]] = [
    # ---- Remote / GPU Worker Tools ----
    {
        "name": "aasm_doctor",
        "description": "Check GPU worker health, CUDA/SASS tools, profiling permissions, disk space, and GPU canaries.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "aasm_hw_probe",
        "description": "Empirically probe GPU speed-of-light ceilings (DRAM BW, Tensor Core FP32-acc/FP16-acc TFLOPS, SIMT TFLOPS, launch latency). Omit devices to auto-discover all visible GPUs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "devices": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional GPU indices to probe; omit or pass empty array to auto-discover all GPUs.",
                },
                "save": {
                    "type": "boolean",
                    "default": True,
                    "description": "Persist result as an Evidence Page under .aasm/runs/.",
                },
            },
        },
    },
    {
        "name": "aasm_build",
        "description": "Assemble PTX to cubin via ptxas and return compact resource, occupancy, and SASS control-code digest.",
        "inputSchema": {
            "type": "object",
            "required": ["ptx"],
            "properties": {
                "ptx": {"type": "string", "description": "PTX assembly source code."},
                "arch": {"type": "string", "default": "auto", "description": "Target SM architecture (auto, sm_80, sm_86, sm_89, sm_90, sm_90a, sm_100, sm_100a, sm_120, sm_120a)."},
                "flags": {"type": "array", "items": {"type": "string"}, "description": "Optional extra ptxas flags."},
                "save": {"type": "boolean", "default": True, "description": "Persist result as an Evidence Page under .aasm/runs/."},
            },
        },
    },
    {
        "name": "aasm_eval",
        "description": "Run the isolated trusted referee (V1 hidden adversarial sweep + V2 compute-sanitizer + L2-flushed bench + physics lie detector) and emit a signed Claim Card. Supports built-in contracts or a custom Python reference oracle via contract_code.",
        "inputSchema": {
            "type": "object",
            "required": ["entry", "ptx"],
            "properties": {
                "contract": {
                    "type": "string",
                    "description": "Built-in contract (vec_add_f32, fused_silu_mul_f32, fused_rmsnorm_res_f32) or custom label when contract_code is supplied.",
                },
                "contract_code": {
                    "type": "string",
                    "description": "Optional Python reference oracle defining make_inputs(n, seed) -> (inputs, ref, meta) or reference(*inputs) -> ref.",
                },
                "contract_spec": {
                    "type": "object",
                    "description": "Optional tolerance/shape overrides (test_shapes, max_abs_tol, rel_tol, flops, scalars).",
                },
                "entry": {"type": "string", "description": "Kernel entry symbol name in PTX."},
                "ptx": {"type": "string", "description": "PTX assembly source code."},
                "arch": {"type": "string", "default": "sm_86"},
                "device": {"type": "integer", "default": 0, "description": "GPU index (default 0)."},
                "bench_n": {"type": "integer", "default": 4194304},
                "block": {"type": "array", "items": {"type": "integer"}, "default": [256, 1, 1]},
                "grid_x": {"type": "integer"},
                "smem": {"type": "integer", "default": 0},
                "sanitizer": {"type": "boolean", "default": True},
                "bench": {"type": "boolean", "default": True},
                "l2_flush": {"type": "boolean", "default": True},
                "params": {"type": "object", "description": "Contract parameters (replaces bench_n), e.g. {\"m\":512,\"n\":2048,\"k\":2048}."},
                "launches": {"type": "array", "items": {"type": "object"}, "description": "Full launch list (entry, grid, block, smem, args)."},
                "mode": {"type": "string", "enum": ["verify", "bench", "publish"]},
                **POWER_PROPERTIES,
                "save": {"type": "boolean", "default": True, "description": "Persist signed Claim Card as an Evidence Page under .aasm/runs/."},
            },
        },
    },
    {
        "name": "aasm_eval_batch",
        "description": "Evaluate multiple PTX candidates in parallel across available GPUs and promote top candidates via interleaved ABAB measurement on a judge GPU.",
        "inputSchema": {
            "type": "object",
            "required": ["contract", "candidates"],
            "properties": {
                "contract": {"type": "string"},
                "contract_code": {"type": "string", "description": "Optional custom Python reference oracle."},
                "contract_spec": {"type": "object"},
                "bench_n": {"type": "integer", "default": 8388608},
                "gpus": {"type": "array", "items": {"type": "integer"}, "description": "Optional GPU list; omit to auto-discover."},
                "gold_gpu": {"type": "integer", "description": "Optional judge GPU for interleaved ABAB promotion."},
                "candidates": {"type": "array", "items": {"type": "object"}},
                "params": {"type": "object", "description": "Contract parameters (replaces bench_n)."},
                **POWER_PROPERTIES,
                "save": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "aasm_sass_qualify",
        "description": "Verify SASS round-trip and live patched cubin execution on hardware (Ampere/Ada 23-bit patching, safe disassembly-only on Hopper/Blackwell).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "integer", "default": 0},
                "arch": {"type": "string", "default": "auto"},
                "ptx": {"type": "string"},
                "entry": {"type": "string"},
                "save": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "aasm_ncu_profile",
        "description": "Profile a PTX kernel with NVIDIA Nsight Compute (ncu) for live hardware roofline (% SOL), L1/L2 hit rates, achieved occupancy, and warp stall breakdown, with automatic Tier-0 fallback if PMU counters are restricted.",
        "inputSchema": {
            "type": "object",
            "required": ["entry", "ptx"],
            "properties": {
                "contract": {
                    "type": "string",
                    "description": "Built-in contract (vec_add_f32, fused_silu_mul_f32, fused_rmsnorm_res_f32) or custom label.",
                },
                "contract_code": {"type": "string", "description": "Optional Python custom contract oracle."},
                "contract_spec": {"type": "object"},
                "entry": {"type": "string", "description": "Kernel entry symbol name in PTX."},
                "ptx": {"type": "string", "description": "PTX assembly source code."},
                "arch": {"type": "string", "default": "auto"},
                "device": {"type": "integer", "default": 0},
                "bench_n": {"type": "integer", "default": 1048576},
                "block": {"type": "array", "items": {"type": "integer"}, "default": [256, 1, 1]},
                "grid_x": {"type": "integer"},
                "smem": {"type": "integer", "default": 0},
                "save": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "aasm_exec",
        "description": "Evaluate a multi-buffer, multi-launch aasm-exec/1 program (including stateful kernels and AdaLN/GroupNorm/GDN/DINOv2 contracts) on the GPU referee and emit an Ed25519-signed Claim Card.",
        "inputSchema": {
            "type": "object",
            "required": ["spec"],
            "properties": {
                "spec": {"type": "object", "description": "aasm-exec/1 program specification with version, contract, and plan."},
                "images": {
                    "type": "object",
                    "description": "Map of sha256 -> base64-encoded ELF64 cubin bytes referenced by plan.images.",
                },
                "ptx_sources": {
                    "type": "object",
                    "description": "Optional map of name -> PTX source string to compile on the worker before execution.",
                },
                "contract": {"type": "string", "description": "Optional registered contract family name."},
                "params": {"type": "object", "description": "Optional parameters for the registered contract family."},
                "device": {"type": "integer", "default": 0, "description": "GPU index (default 0)."},
                "mode": {"type": "string", "default": "verify", "description": "Referee mode: verify or publish."},
                **POWER_PROPERTIES,
                "save": {"type": "boolean", "default": True, "description": "Persist result as an Evidence Page under .aasm/runs/."},
            },
        },
    },
    # ---- Local Zero-Dependency Tools (work anywhere, no SSH/GPU required) ----
    {
        "name": "aasm_guidance",
        "description": "Load a compact architecture or pattern playbook (e.g. arch/sm80, arch/sm86, arch/sm89, arch/sm90, arch/sm100, arch/sm120, ladder, referee, patterns/gated/deltanet, patterns/vision/image, patterns/w4a16/marlin). Omit topic to list all available topics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Playbook topic path; omit to list all topics."},
            },
        },
    },
    {
        "name": "aasm_primitives_verify",
        "description": "Run local zero-dependency mathematical & codegen verification of built-in PTX/SASS primitives (12-bit lossless BF16 theorem, 0x6400 Q8 unpack, Ampere 23-bit control word roundtrip, ViT MMA PTX codegen).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "aasm_ingest_model",
        "description": "Zero-dependency neural network roofline & assembly planner. Accepts built-in presets (qwen3.5-0.8b, dinov2-vit-b14, llama-3-8b, qwen3-1.7b, ergo-1.1t), a local HuggingFace config.json path, or a custom JSON spec.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": f"Preset ({', '.join(PRESET_NAMES)}), local config.json path, or custom JSON path. Omit or set list_presets=true to list presets & GPUs.",
                },
                "gpu": {
                    "type": "string",
                    "default": "rtx3060",
                    "description": "Target GPU profile (rtx3060, rtx3090, rtx4090, a100-80g, cmp170hx, h100).",
                },
                "batch_size": {"type": "integer", "default": 1},
                "seq_len": {"type": "integer", "description": "Context length; the prompt length in prefill mode."},
                "mode": {"type": "string", "enum": ["decode", "prefill"], "default": "decode"},
                "chunk": {"type": "integer", "description": "Prompt tokens per prefill pass (default: whole prompt)."},
                "power_limit_w": {"type": "number", "description": "Also estimate the compute floor at this power limit."},
                "list_presets": {"type": "boolean", "default": False},
                "save": {"type": "boolean", "default": False, "description": "Optionally save roofline plan to .aasm/runs/."},
                "root": {"type": "string", "description": "Optional workspace root for Evidence Store."},
            },
        },
    },
    {
        "name": "aasm_runs_list",
        "description": "List retained .aasm/runs/ Evidence Pages (newest first) with compact summaries so context is never flooded.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "description": "Optional filter by run kind (e.g. eval, build, hw_probe, ingest, sass_profile)."},
                "limit": {"type": "integer", "default": 20},
                "offset": {"type": "integer", "default": 0},
                "root": {"type": "string", "description": "Optional workspace root directory."},
            },
        },
    },
    {
        "name": "aasm_runs_read",
        "description": "Read a retained Evidence Page by run_id (or 'latest'), optionally sliced by section and paginated with offset/limit.",
        "inputSchema": {
            "type": "object",
            "required": ["run_id"],
            "properties": {
                "run_id": {"type": "string", "description": "Run ID from aasm_runs_list, or 'latest'."},
                "section": {"type": "string", "description": "Optional section name (e.g. summary, resources, sass, claim_card, raw). Omit for compact overview."},
                "offset": {"type": "integer", "default": 0},
                "limit": {"type": "integer", "default": 50},
                "root": {"type": "string", "description": "Optional workspace root directory."},
            },
        },
    },
    {
        "name": "aasm_sass_inspect",
        "description": "Local zero-dependency Ampere SM80/SM86 SASS inspector: decode/patch a 23-bit Ampere scheduling control word (hi64) OR profile a local ELF64 .cubin file via primitives.sass_hmma.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "hi64": {
                    "type": ["string", "integer"],
                    "description": "Upper 64-bit SASS word (hex string like '0x000fe20000000000' or integer) to decode.",
                },
                "patch_stall": {"type": "integer", "description": "Optional new stall count (0..15) when encoding hi64."},
                "patch_yield": {"type": "integer", "description": "Optional new yield bit (0 or 1) when encoding hi64."},
                "patch_reuse": {"type": "integer", "description": "Optional new 4-bit reuse mask (0..15) when encoding hi64."},
                "cubin_path": {"type": "string", "description": "Path to a local ELF64 .cubin file to profile."},
                "entry": {"type": "string", "description": "Optional kernel entry name filter when profiling cubin_path."},
            },
        },
    },
    {
        "name": "aasm_worker_capabilities",
        "description": "Inspect this host's bare-metal GPU capability tier (0=none, 1=driver-only, 2=authoring, 3=publish), driver library, ptxas/nvdisasm/compute-sanitizer availability, and native runner status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "aasm_pack_inspect",
        "description": "Inspect a signed .aasm-pack kernel bundle directory or .tar.gz offline and verify its Ed25519 manifest & claim signatures without executing any code.",
        "inputSchema": {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string", "description": "Path to .aasm-pack directory or .tar.gz archive."},
                "verify_signatures": {"type": "boolean", "default": True, "description": "Also verify Ed25519 signatures and trust tier."},
                "trusted_keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of trusted Ed25519 public keys (hex) for project-verified trust tier.",
                },
            },
        },
    },
    {
        "name": "aasm_claim_verify",
        "description": "Cryptographically verify an Ed25519-signed referee Claim Card offline (accepts a claim dict or a local JSON file path).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "claim": {"type": "object", "description": "Signed claim JSON object to verify."},
                "path": {"type": "string", "description": "Optional local path to a signed claim JSON file (or eval output containing 'claim')."},
                "public_key": {"type": "string", "description": "Optional expected Ed25519 public key (hex)."},
            },
        },
    },
]

TOOL_NAMES: frozenset[str] = frozenset(t["name"] for t in TOOLS)


def _try_save_evidence(kind: str, payload: dict[str, Any], *, root: str | None = None, label: str | None = None) -> None:
    try:
        saved = save_run(kind, payload, root=root, label=label)
        if saved.get("ok"):
            payload["evidence_run_id"] = saved["run_id"]
    except OSError:
        pass


def _handle_guidance(args: dict[str, Any]) -> dict[str, Any]:
    topic = args.get("topic")
    topics = sorted(p.stem.replace("_", "/") for p in GUIDANCE_DIR.glob("*.md"))
    if not topic:
        return {"ok": True, "topics": topics}
    norm = str(topic).strip().replace("/", "_").replace("-", "_")
    p = GUIDANCE_DIR / f"{norm}.md"
    if not p.exists():
        raise ValueError(f"Unknown guidance topic '{topic}'. Available: {', '.join(topics)}")
    return {"ok": True, "topic": topic, "canonical_topic": p.stem.replace("_", "/"), "content": p.read_text(encoding="utf-8")}


def _handle_primitives_verify() -> dict[str, Any]:
    from anything_assembly.primitives import (
        decode_ampere_ctrl,
        encode_ampere_ctrl,
        verify_0x6400_q8_unpack,
        verify_12bit_bf16_theorem_stdlib,
        verify_arch_kernels,
    )
    from anything_assembly.primitives.vit_mma import generate_dinov2_ptx

    bf16_ok = verify_12bit_bf16_theorem_stdlib()
    q8_ok = verify_0x6400_q8_unpack()
    hi = encode_ampere_ctrl(0, stall=4, yld=1, reuse=0x2)
    ctrl = decode_ampere_ctrl(hi)
    ctrl_ok = ctrl["stall"] == 4 and ctrl["yield"] == 1 and ctrl["reuse"] == 2
    vit_ptx = generate_dinov2_ptx()
    vit_ok = "aasm_vit_flash_attn_f16" in vit_ptx and "mma.sync.aligned.m16n8k16" in vit_ptx
    arch_checks = verify_arch_kernels()
    all_ok = bool(bf16_ok and q8_ok and ctrl_ok and vit_ok and arch_checks["ok"])

    return {
        "ok": all_ok,
        "primitives": [
            "anything_assembly.primitives.ptx_mma",
            "anything_assembly.primitives.lossless_bf16",
            "anything_assembly.primitives.vit_mma",
            "anything_assembly.primitives.arch_kernels",
            "anything_assembly.primitives.sass_hmma",
        ],
        "verified": {
            "lossless_12bit_bf16_bit_exact": bf16_ok,
            "bf16_states_proven": 2 * 15 * 128,
            "q8_0x6400_exact": q8_ok,
            "q8_states_proven": 256,
            "ampere_ctrl_roundtrip": ctrl_ok,
            "vit_mma_ptx_valid": vit_ok,
            "vit_mma_ptx_lines": len(vit_ptx.splitlines()),
            "multi_arch_kernels": arch_checks,
        },
    }


def _handle_ingest_model(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("list_presets") or not args.get("target"):
        return {
            "ok": True,
            "presets": list_presets(),
            "gpus": list_gpus(),
        }
    target = str(args["target"])
    gpu = str(args.get("gpu", "rtx3060"))
    batch_size = int(args.get("batch_size", 1))
    seq_len = int(args["seq_len"]) if args.get("seq_len") is not None else None
    result = analyze_model(
        target, gpu=gpu, batch_size=batch_size, seq_len=seq_len, mode=str(args.get("mode", "decode")),
        chunk=int(args["chunk"]) if args.get("chunk") is not None else None,
        power_limit_w=float(args["power_limit_w"]) if args.get("power_limit_w") is not None else None,
    )
    if args.get("save"):
        _try_save_evidence("ingest", result, root=args.get("root"), label=f"{result['model']['id']}-{result['gpu']['id']}")
    return result


def _handle_sass_inspect(args: dict[str, Any]) -> dict[str, Any]:
    from anything_assembly.primitives.sass_hmma import (
        decode_ampere_ctrl,
        detect_cubin_arch,
        disassemble_cubin_kernels,
        encode_ampere_ctrl,
        parse_cubin_text_sections,
        summarize_hmma_sass,
    )

    if args.get("hi64") is not None:
        raw_hi = args["hi64"]
        hi_val = int(raw_hi, 0) if isinstance(raw_hi, str) else int(raw_hi)
        ctrl = decode_ampere_ctrl(hi_val)
        res: dict[str, Any] = {
            "ok": True,
            "mode": "control_word",
            "hi64": f"0x{hi_val:016x}",
            "ctrl": ctrl,
        }
        p_stall = args.get("patch_stall")
        p_yield = args.get("patch_yield")
        p_reuse = args.get("patch_reuse")
        if p_stall is not None or p_yield is not None or p_reuse is not None:
            patched = encode_ampere_ctrl(
                hi_val,
                stall=int(p_stall) if p_stall is not None else None,
                yld=int(p_yield) if p_yield is not None else None,
                reuse=int(p_reuse) if p_reuse is not None else None,
            )
            res["patched_hi64"] = f"0x{patched:016x}"
            res["patched_ctrl"] = decode_ampere_ctrl(patched)
        return res

    cubin_arg = args.get("cubin_path")
    if not cubin_arg:
        raise ValueError("Provide either 'hi64' (23-bit Ampere control word) or 'cubin_path' (local ELF64 .cubin file).")

    cubin_path = Path(str(cubin_arg)).expanduser()
    if not cubin_path.is_file():
        raise FileNotFoundError(f"cubin file not found: {cubin_path}")

    raw = cubin_path.read_bytes()
    cubin_arch = detect_cubin_arch(raw)
    sections = parse_cubin_text_sections(raw)
    entry_filter = args.get("entry")
    if entry_filter:
        ef = str(entry_filter)
        sections = {k: v for k, v in sections.items() if k == f".text.{ef}" or ef in k}

    sec_profiles: dict[str, Any] = {}
    for sec_name, (sec_off, sec_sz) in sections.items():
        n_insns = sec_sz // 16
        stall_hist: Counter[int] = Counter()
        yield_hist: Counter[int] = Counter()
        reuse_ops = 0
        barrier_ops = 0
        for idx in range(n_insns):
            hi_off = sec_off + idx * 16 + 8
            hi64 = int.from_bytes(raw[hi_off : hi_off + 8], "little")
            c = decode_ampere_ctrl(hi64)
            stall_hist[c["stall"]] += 1
            yield_hist[c["yield"]] += 1
            if c["reuse"] != 0:
                reuse_ops += 1
            if c["wr_bar"] != 7 or c["rd_bar"] != 7 or c["wait"] != 0:
                barrier_ops += 1
        sec_profiles[sec_name] = {
            "file_offset": sec_off,
            "size_bytes": sec_sz,
            "instruction_count": n_insns,
            "total_encoded_stalls": sum(k * v for k, v in stall_hist.items()),
            "max_stall": max(stall_hist.keys()) if stall_hist else 0,
            "stall_histogram": dict(sorted(stall_hist.items())),
            "yield_histogram": dict(sorted(yield_hist.items())),
            "reuse_annotated_ops": reuse_ops,
            "barrier_ops": barrier_ops,
        }

    out: dict[str, Any] = {
        "ok": True,
        "mode": "cubin_elf64",
        "cubin_path": str(cubin_path),
        "cubin_bytes": len(raw),
        "cubin_arch": cubin_arch,
        "section_count": len(sec_profiles),
        "sections": sec_profiles,
        "nvdisasm_available": bool(shutil.which("nvdisasm")),
    }
    if out["nvdisasm_available"]:
        try:
            kernels = disassemble_cubin_kernels(cubin_path)
            if entry_filter:
                ef = str(entry_filter)
                kernels = {k: v for k, v in kernels.items() if k == f".text.{ef}" or ef in k}
            out["hmma_summary"] = summarize_hmma_sass(kernels)
        except Exception as exc:
            out["nvdisasm_error"] = str(exc)
    return out


def handle_call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch a single MCP tool call."""
    params = dict(args or {})

    if name not in TOOL_NAMES:
        raise ValueError(f"Unknown tool '{name}'. Available tools: {', '.join(sorted(TOOL_NAMES))}")

    # Local zero-dependency tools
    if name == "aasm_guidance":
        return _handle_guidance(params)
    if name == "aasm_primitives_verify":
        return _handle_primitives_verify()
    if name == "aasm_ingest_model":
        return _handle_ingest_model(params)
    if name == "aasm_runs_list":
        runs = list_runs(
            root=params.get("root"),
            kind=params.get("kind"),
            limit=int(params.get("limit", 20)),
            offset=int(params.get("offset", 0)),
        )
        return {"ok": True, "count": len(runs), "runs": runs}
    if name == "aasm_runs_read":
        if "run_id" not in params:
            raise ValueError("Missing required argument 'run_id'.")
        return read_run(
            run_id=str(params["run_id"]),
            section=params.get("section"),
            offset=int(params.get("offset", 0)),
            limit=int(params.get("limit", 50)),
            root=params.get("root"),
        )
    if name == "aasm_sass_inspect":
        return _handle_sass_inspect(params)
    if name == "aasm_worker_capabilities":
        from anything_assembly.bare_metal import detect_capability_tier

        return {"ok": True, **detect_capability_tier()}
    if name == "aasm_pack_inspect":
        from anything_assembly.pack import inspect_pack, verify_pack_signatures

        pack_path = params.get("path")
        if not pack_path:
            raise ValueError("Missing required argument 'path'.")
        info = inspect_pack(str(pack_path))
        if params.get("verify_signatures", True):
            info["signature_verification"] = verify_pack_signatures(
                str(pack_path),
                trusted_keys=params.get("trusted_keys") or None,
            )
        return info
    if name == "aasm_claim_verify":
        from anything_assembly.crypto import explain_verification

        doc = params.get("claim")
        if doc is None and params.get("path"):
            loaded = json.loads(Path(str(params["path"])).expanduser().read_text(encoding="utf-8"))
            doc = loaded["claim"] if isinstance(loaded, dict) and isinstance(loaded.get("claim"), dict) else loaded
        if not isinstance(doc, dict):
            raise ValueError("Provide either 'claim' (object) or 'path' (path to signed claim JSON).")
        return explain_verification(doc, pubkey=params.get("public_key") or None)

    # Remote / GPU worker tools
    should_save = bool(params.pop("save", True))
    root = params.pop("root", None)
    with connect_worker() as client:
        if name == "aasm_doctor":
            return client.get("/doctor")
        if name == "aasm_hw_probe":
            payload: dict[str, Any] = {}
            if params.get("devices"):
                payload["devices"] = params["devices"]
            res = client.post("/hw/probe", payload)
            if should_save:
                _try_save_evidence("hw_probe", res, root=root)
            return res
        if name == "aasm_build":
            if "ptx" not in params:
                raise ValueError("Missing required argument 'ptx'.")
            res = client.post("/build", {
                "ptx": params["ptx"],
                "arch": params.get("arch", "auto"),
                "flags": params.get("flags"),
            })
            if should_save:
                _try_save_evidence("build", res, root=root, label=res.get("artifact_id"))
            return res
        if name == "aasm_ncu_profile":
            if "entry" not in params:
                raise ValueError("Missing required argument 'entry'.")
            if "ptx" not in params:
                raise ValueError("Missing required argument 'ptx'.")
            if not params.get("contract") and not params.get("contract_code"):
                raise ValueError("Provide either a built-in 'contract' or custom 'contract_code'.")
            res = client.post("/ncu/profile", params)
            if should_save:
                _try_save_evidence("ncu", res, root=root, label=params.get("entry"))
            return res
        if name == "aasm_eval":
            if "entry" not in params:
                raise ValueError("Missing required argument 'entry'.")
            if "ptx" not in params and "cubin_b64" not in params:
                raise ValueError("Provide either 'ptx' or 'cubin_b64'.")
            if not params.get("contract") and not params.get("contract_code"):
                raise ValueError("Provide either a built-in 'contract' or custom 'contract_code'.")
            res = confirm_measurement_policy(params, client.post("/referee/eval", params))
            if should_save:
                _try_save_evidence("eval", res, root=root, label=params.get("entry"))
            return res
        if name == "aasm_eval_batch":
            if "candidates" not in params:
                raise ValueError("Missing required argument 'candidates'.")
            res = confirm_measurement_policy(params, client.post("/eval-batch", params))
            if should_save:
                _try_save_evidence("eval_batch", res, root=root, label=params.get("contract"))
            return res
        if name == "aasm_sass_qualify":
            res = client.post("/sass/qualify", params)
            if should_save:
                _try_save_evidence("sass_qualify", res, root=root)
            return res
        if name == "aasm_exec":
            if "spec" not in params:
                raise ValueError("Missing required argument 'spec'.")
            res = confirm_measurement_policy(params, client.post("/exec", params))
            if should_save:
                _try_save_evidence("exec", res, root=root, label=params.get("contract") or "exec")
            return res

    raise ValueError(f"Unhandled tool '{name}'")


def process_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one decoded JSON-RPC 2.0 message and return a response dict, or None for notifications."""
    mid = msg.get("id")
    method = msg.get("method")

    # MCP notifications (e.g. notifications/initialized, notifications/cancelled) must not receive a response
    if method == "notifications/initialized" or (isinstance(method, str) and method.startswith("notifications/")) or mid is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        tool_name = params.get("name", "")
        tool_args = params.get("arguments") or {}
        try:
            out = handle_call(str(tool_name), tool_args if isinstance(tool_args, dict) else {})
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                },
            }
        except Exception as exc:
            err_payload = {
                "ok": False,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "tool": tool_name,
            }
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": json.dumps(err_payload, indent=2)}],
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": mid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()
            continue

        if not isinstance(msg, dict):
            continue

        resp = process_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
