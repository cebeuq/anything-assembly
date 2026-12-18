"""anything-assembly (`aasm`) command-line interface."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from anything_assembly.client import WorkerConnectionError, confirm_measurement_policy, connect_worker
from anything_assembly.contracts import BUILTIN_CONTRACTS
from anything_assembly.evidence import list_runs, read_run, resolve_runs_dir, save_run
from anything_assembly.setup_wizard import SUPPORTED_CLIENTS, run_setup


GUIDANCE_DIR = Path(__file__).parent / "guidance"


# Built-in 3-way parallel PTX race for SwiGLU (fused SiLU * Up):
# Compares scalar PTX vs vectorized 128-bit v4.f32 streaming (.cs) vs grid-stride v4.f32 PTX.
SILU_SCALAR_PTX = """.version 8.0
.target sm_86
.address_size 64
.visible .entry silu_mul_scalar(
    .param .u64 out_ptr, .param .u64 gate_ptr, .param .u64 up_ptr, .param .u32 n
) {
    .reg .pred %p0;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<9>;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.u64 %rd1, [gate_ptr];
    ld.param.u64 %rd2, [up_ptr];
    ld.param.u32 %r0, [n];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    // sigmoid(x) = 1 / (1 + exp(-x)), log2(e) = 1.4426950408889634 (0x3FB8AA3B)
    mul.f32 %f2, %f0, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %f3, %f2;
    add.f32 %f4, %f3, 0f3F800000;
    rcp.approx.ftz.f32 %f5, %f4;
    mul.f32 %f6, %f0, %f5;
    mul.f32 %f7, %f6, %f1;
    st.global.f32 [%rd6], %f7;
DONE:
    ret;
}
"""

SILU_VEC4_PTX = """.version 8.0
.target sm_86
.address_size 64
.visible .entry silu_mul_vec4(
    .param .u64 out_ptr, .param .u64 gate_ptr, .param .u64 up_ptr, .param .u32 n
) {
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %g<4>, %u<4>, %t<8>, %o<4>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u64 %rd1, [gate_ptr];
    ld.param.u64 %rd2, [up_ptr];
    ld.param.u32 %r0, [n];

    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    shl.b32 %r5, %r4, 2;          // base = tid * 4
    add.u32 %r6, %r5, 4;
    setp.le.u32 %p0, %r6, %r0;    // fast 128-bit aligned path when base + 4 <= n
    @!%p0 bra TAIL;

    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;

    ld.global.cs.v4.f32 {%g0, %g1, %g2, %g3}, [%rd4];
    ld.global.cs.v4.f32 {%u0, %u1, %u2, %u3}, [%rd5];

    mul.f32 %t0, %g0, 0fBFB8AA3B; mul.f32 %t1, %g1, 0fBFB8AA3B;
    mul.f32 %t2, %g2, 0fBFB8AA3B; mul.f32 %t3, %g3, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %t0, %t0; ex2.approx.ftz.f32 %t1, %t1;
    ex2.approx.ftz.f32 %t2, %t2; ex2.approx.ftz.f32 %t3, %t3;
    add.f32 %t0, %t0, 0f3F800000; add.f32 %t1, %t1, 0f3F800000;
    add.f32 %t2, %t2, 0f3F800000; add.f32 %t3, %t3, 0f3F800000;
    rcp.approx.ftz.f32 %t4, %t0; rcp.approx.ftz.f32 %t5, %t1;
    rcp.approx.ftz.f32 %t6, %t2; rcp.approx.ftz.f32 %t7, %t3;
    mul.f32 %o0, %g0, %t4; mul.f32 %o1, %g1, %t5;
    mul.f32 %o2, %g2, %t6; mul.f32 %o3, %g3, %t7;
    mul.f32 %o0, %o0, %u0; mul.f32 %o1, %o1, %u1;
    mul.f32 %o2, %o2, %u2; mul.f32 %o3, %o3, %u3;

    st.global.cs.v4.f32 [%rd6], {%o0, %o1, %o2, %o3};
    ret;

TAIL:
    mov.u32 %r7, %r5;
TAIL_LOOP:
    setp.ge.u32 %p1, %r7, %r0;
    @%p1 bra DONE;
    setp.ge.u32 %p2, %r7, %r6;
    @%p2 bra DONE;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3; add.u64 %rd5, %rd2, %rd3; add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %g0, [%rd4]; ld.global.f32 %u0, [%rd5];
    mul.f32 %t0, %g0, 0fBFB8AA3B; ex2.approx.ftz.f32 %t0, %t0;
    add.f32 %t0, %t0, 0f3F800000; rcp.approx.ftz.f32 %t4, %t0;
    mul.f32 %o0, %g0, %t4; mul.f32 %o0, %o0, %u0;
    st.global.f32 [%rd6], %o0;
    add.u32 %r7, %r7, 1;
    bra TAIL_LOOP;
DONE:
    ret;
}
"""

SILU_VEC4_STRIDE_PTX = """.version 8.0
.target sm_86
.address_size 64
.visible .entry silu_mul_vec4_stride(
    .param .u64 out_ptr, .param .u64 gate_ptr, .param .u64 up_ptr, .param .u32 n
) {
    .reg .pred %p<4>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<10>;
    .reg .f32 %g<4>, %u<4>, %t<8>, %o<4>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u64 %rd1, [gate_ptr];
    ld.param.u64 %rd2, [up_ptr];
    ld.param.u32 %r0, [n];

    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mov.u32 %r9, %nctaid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    mul.lo.u32 %r10, %r9, %r2;    // total_threads
    shr.u32 %r11, %r0, 2;         // n_vec4 = n / 4

LOOP_V4:
    setp.ge.u32 %p0, %r4, %r11;
    @%p0 bra TAIL_START;

    shl.b32 %r5, %r4, 2;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;

    ld.global.cs.v4.f32 {%g0, %g1, %g2, %g3}, [%rd4];
    ld.global.cs.v4.f32 {%u0, %u1, %u2, %u3}, [%rd5];

    mul.f32 %t0, %g0, 0fBFB8AA3B; mul.f32 %t1, %g1, 0fBFB8AA3B;
    mul.f32 %t2, %g2, 0fBFB8AA3B; mul.f32 %t3, %g3, 0fBFB8AA3B;
    ex2.approx.ftz.f32 %t0, %t0; ex2.approx.ftz.f32 %t1, %t1;
    ex2.approx.ftz.f32 %t2, %t2; ex2.approx.ftz.f32 %t3, %t3;
    add.f32 %t0, %t0, 0f3F800000; add.f32 %t1, %t1, 0f3F800000;
    add.f32 %t2, %t2, 0f3F800000; add.f32 %t3, %t3, 0f3F800000;
    rcp.approx.ftz.f32 %t4, %t0; rcp.approx.ftz.f32 %t5, %t1;
    rcp.approx.ftz.f32 %t6, %t2; rcp.approx.ftz.f32 %t7, %t3;
    mul.f32 %o0, %g0, %t4; mul.f32 %o1, %g1, %t5;
    mul.f32 %o2, %g2, %t6; mul.f32 %o3, %g3, %t7;
    mul.f32 %o0, %o0, %u0; mul.f32 %o1, %o1, %u1;
    mul.f32 %o2, %o2, %u2; mul.f32 %o3, %o3, %u3;

    st.global.cs.v4.f32 [%rd6], {%o0, %o1, %o2, %o3};
    add.u32 %r4, %r4, %r10;
    bra LOOP_V4;

TAIL_START:
    // Only threads 0..3 handle remaining 0..3 tail elements
    mad.lo.u32 %r12, %r1, %r2, %r3;
    shl.b32 %r13, %r11, 2;
    add.u32 %r7, %r13, %r12;
    setp.ge.u32 %p1, %r7, %r0;
    @%p1 bra DONE;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3; add.u64 %rd5, %rd2, %rd3; add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %g0, [%rd4]; ld.global.f32 %u0, [%rd5];
    mul.f32 %t0, %g0, 0fBFB8AA3B; ex2.approx.ftz.f32 %t0, %t0;
    add.f32 %t0, %t0, 0f3F800000; rcp.approx.ftz.f32 %t4, %t0;
    mul.f32 %o0, %g0, %t4; mul.f32 %o0, %o0, %u0;
    st.global.f32 [%rd6], %o0;
DONE:
    ret;
}
"""


def profile_cubin_local(cubin_path: Path | str) -> dict[str, Any]:
    """Profile a local ELF64 ``.cubin`` via pure-Python ELF64 parsing + optional ``nvdisasm``."""
    from anything_assembly.primitives.sass_hmma import (
        decode_ampere_ctrl,
        detect_cubin_arch,
        disassemble_cubin_kernels,
        parse_cubin_text_sections,
        summarize_hmma_sass,
    )

    path = Path(cubin_path).expanduser()
    if not path.is_file():
        return {"ok": False, "error": f"Cubin file not found: {path}", "cubin_path": str(path)}

    data = path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        return {
            "ok": False,
            "error": f"File is not a valid 64-bit ELF cubin: {path}",
            "cubin_path": str(path),
        }

    try:
        cubin_arch = detect_cubin_arch(data)
        sections = parse_cubin_text_sections(data)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Failed to parse ELF64 sections in {path}: {exc}",
            "cubin_path": str(path),
        }

    section_reports: dict[str, dict[str, Any]] = {}
    for sec_name, (sec_off, sec_size) in sorted(sections.items()):
        insn_count = sec_size // 16
        stall_hist: Counter[int] = Counter()
        yield_hist: Counter[int] = Counter()
        reuse_nonzero = 0
        wait_nonzero = 0
        wr_bar_set = 0
        rd_bar_set = 0
        for idx in range(insn_count):
            hi_off = sec_off + idx * 16 + 8
            if hi_off + 8 > len(data):
                break
            hi64 = int.from_bytes(data[hi_off : hi_off + 8], "little")
            ctrl = decode_ampere_ctrl(hi64)
            stall_hist[ctrl["stall"]] += 1
            yield_hist[ctrl["yield"]] += 1
            if ctrl["reuse"] != 0:
                reuse_nonzero += 1
            if ctrl["wait"] != 0:
                wait_nonzero += 1
            if ctrl["wr_bar"] != 7:
                wr_bar_set += 1
            if ctrl["rd_bar"] != 7:
                rd_bar_set += 1

        section_reports[sec_name] = {
            "offset": sec_off,
            "size_bytes": sec_size,
            "insn_count": insn_count,
            "stall_histogram": dict(sorted(stall_hist.items())),
            "yield_histogram": dict(sorted(yield_hist.items())),
            "reuse_nonzero": reuse_nonzero,
            "wait_nonzero": wait_nonzero,
            "wr_barrier_insns": wr_bar_set,
            "rd_barrier_insns": rd_bar_set,
        }

    nvdisasm_bin = shutil.which("nvdisasm")
    nvdisasm_available = nvdisasm_bin is not None
    hmma_summary: dict[str, Any] = {}
    sass_lines: list[str] = []
    nvdisasm_note: str | None = None

    if nvdisasm_available:
        try:
            kernels = disassemble_cubin_kernels(path)
            hmma_summary = summarize_hmma_sass(kernels)
            for sec_name, insns in kernels.items():
                sass_lines.append(f";; {sec_name} ({len(insns)} insns)")
                for ins in insns:
                    c = ins["ctrl"]
                    sass_lines.append(
                        f"/*{ins['pc']:04x}*/ {ins['asm']}  "
                        f"[stall={c['stall']} yld={c['yield']} wait=0x{c['wait']:02x} reuse=0x{c['reuse']:x}]"
                    )
        except (subprocess.CalledProcessError, OSError) as exc:
            nvdisasm_note = f"nvdisasm returned an error (ELF64 control-word analysis still succeeded): {exc}"
    else:
        nvdisasm_note = "nvdisasm not found in PATH; showing pure-Python ELF64 .text.* and 23-bit Ampere control-word analysis."

    res: dict[str, Any] = {
        "ok": True,
        "cubin_path": str(path),
        "cubin_size_bytes": len(data),
        "cubin_sha256": hashlib.sha256(data).hexdigest(),
        "cubin_arch": cubin_arch,
        "kernel_count": len(section_reports),
        "nvdisasm_available": nvdisasm_available,
        "sections": section_reports,
        "hmma_summary": hmma_summary,
    }
    if sass_lines:
        res["sass"] = sass_lines
    if nvdisasm_note:
        res["note"] = nvdisasm_note
    return res


def _maybe_save_run(kind: str, payload: dict[str, Any], root: str | None, enabled: bool) -> dict[str, Any]:
    if not enabled:
        return payload
    try:
        meta = save_run(kind, payload, root=root)
        enriched = dict(payload)
        enriched["run_id"] = meta["run_id"]
        return enriched
    except OSError:
        return payload


def _parse_devices_arg(devices_arg: str) -> str | list[int]:
    val = devices_arg.strip().lower()
    if not val or val == "auto":
        return "auto"
    devs = [int(part.strip()) for part in val.split(",") if part.strip()]
    if not devs:
        return "auto"
    return devs


def _format_human_setup(data: dict[str, Any]) -> str:
    mode_tag = "APPLIED" if data.get("applied") else "DRY-RUN PREVIEW"
    lines = [
        f"anything-assembly setup [{mode_tag}]",
        f"  Home:   {data.get('home')}",
        f"  Server: {data.get('server_name')} -> {data['mcp_server_entry']['command']} "
        + " ".join(data["mcp_server_entry"].get("args", [])),
    ]
    gpus = data.get("local_gpus") or []
    if gpus:
        gpu_text = ", ".join(f"GPU{g['index']} {g['name']}" for g in gpus)
        lines.append(f"  GPUs:   {gpu_text}")
    else:
        lines.append("  GPUs:   none detected locally (use AASM_WORKER_URL or AASM_SSH_HOST for remote GPU)")

    lines.append("")
    lines.append("MCP Client Targets:")
    for act in data.get("actions", []):
        status = act.get("action", "unknown").upper()
        if act.get("applied"):
            status = f"{status} (written)"
        elif status != "UNCHANGED" and status != "ERROR":
            status = f"{status} (preview)"
        preserved = act.get("preserved_servers") or []
        extra = f" [preserved: {', '.join(preserved)}]" if preserved else ""
        lines.append(f"  - {act.get('label', act.get('client')):<18} {status:<20} {act.get('path')}{extra}")
        if act.get("error"):
            lines.append(f"      error: {act['error']}")

    skill = data.get("skill")
    if isinstance(skill, dict):
        lines.append("")
        s_act = str(skill.get("action", "unknown")).upper()
        if skill.get("applied"):
            s_act = f"{s_act} (written)"
        elif s_act not in {"UNCHANGED", "ERROR"}:
            s_act = f"{s_act} (preview)"
        lines.append(f"Agent Skill: {s_act}")
        if skill.get("destination"):
            lines.append(f"  Destination: {skill['destination']}")
        if skill.get("error"):
            lines.append(f"  Error: {skill['error']}")

    if data.get("dry_run"):
        lines.append("")
        lines.append("Run with `--apply` to write these changes (add `--install-skill` to install SKILL.md).")
    return "\n".join(lines)


def _format_human_runs_list(data: dict[str, Any]) -> str:
    runs = data.get("runs", [])
    lines = [f"Evidence Store: {data.get('runs_dir')} ({len(runs)} run(s))"]
    if not runs:
        lines.append("  No saved runs yet. Runs are recorded automatically by GPU commands or with `--save`.")
        return "\n".join(lines)
    lines.append(f"  {'RUN ID':<42} {'KIND':<14} {'OK':<5} {'SECTIONS'}")
    for r in runs:
        ok_str = "yes" if r.get("ok") is True else ("no" if r.get("ok") is False else "-")
        secs = ", ".join(r.get("sections", [])[:6])
        lines.append(f"  {str(r.get('run_id', '')):<42} {str(r.get('kind', '')):<14} {ok_str:<5} {secs}")
    return "\n".join(lines)


def _format_human_run_show(data: dict[str, Any]) -> str:
    if not data.get("ok"):
        return f"Error: {data.get('error', 'Failed to read run')}"
    if "section" not in data:
        lines = [
            f"Run:     {data.get('run_id')}",
            f"Kind:    {data.get('kind')}",
            f"Created: {data.get('created_at')}",
            f"Path:    {data.get('path')}",
            "",
            "Summary:",
        ]
        for k, v in (data.get("summary") or {}).items():
            lines.append(f"  {k}: {v}")
        lines.append("")
        lines.append("Sections (read with `aasm runs show <id> --section <name> --offset 0 --limit 50`):")
        counts = data.get("section_counts") or {}
        for sec in data.get("sections", []):
            lines.append(f"  - {sec:<18} ({counts.get(sec, 0)} items/lines)")
        return "\n".join(lines)

    header = (
        f"Run {data.get('run_id')} | section={data.get('section')} "
        f"| items {data.get('offset')}..{data.get('offset', 0) + data.get('returned', 0)} of {data.get('total')}"
    )
    lines = [header]
    items = data.get("items") or []
    for item in items:
        if isinstance(item, dict) and set(item.keys()) == {"key", "value"}:
            val = item["value"]
            val_str = json.dumps(val) if isinstance(val, (dict, list)) else str(val)
            lines.append(f"  {item['key']}: {val_str}")
        elif isinstance(item, (dict, list)):
            lines.append("  " + json.dumps(item))
        else:
            lines.append(f"  {item}")
    if data.get("has_more"):
        lines.append(f"... more available: pass `--offset {data.get('next_offset')} --limit {data.get('limit')}`")
    return "\n".join(lines)


def _format_human_ingest(data: dict[str, Any]) -> str:
    if "presets" in data:
        lines = ["Built-in model presets (`aasm ingest <preset> --gpu <gpu>`):"]
        for p in data["presets"]:
            tot_b = (p.get("total_params", 0) or 0) / 1e9
            act_b = (p.get("active_params", 0) or 0) / 1e9
            lines.append(
                f"  - {p['id']:<16} {p.get('kind', ''):<8} "
                f"total={tot_b:6.2f}B active={act_b:6.2f}B  {p.get('summary', '')}"
            )
        return "\n".join(lines)

    if "gpus" in data:
        lines = ["Built-in GPU profiles (`--gpu <id>`):"]
        for g in data["gpus"]:
            lines.append(
                f"  - {g['id']:<10} {g.get('name', ''):<32} {g.get('arch', ''):<6} "
                f"VRAM={g.get('vram_gb'):>5.1f}GB  BW={g.get('dram_bw_gb_s'):>6.1f} GB/s  "
                f"TC(FP32acc)={g.get('tc_fp16_fp32acc_tflops'):>5.1f} TF"
            )
        return "\n".join(lines)

    if not data.get("ok"):
        return f"Error: {data.get('error', 'ingest failed')}"

    m = data.get("model", {})
    g = data.get("gpu", {})
    work = data.get("work", {})
    diag = data.get("diagnosis", {})
    rec = data.get("recommendation", {})
    unit = work.get("unit", "tok/s")

    lines = [
        f"Roofline & Assembly Plan: {m.get('name', data.get('target'))} on {g.get('name', g.get('id'))} ({g.get('arch', '')})",
        f"  Params:   total={m.get('total_params_b', 0):.3f}B  active={m.get('active_params_b', 0):.3f}B  "
        f"kind={m.get('kind')}  batch={m.get('batch_size')}",
        f"  Work:     {work.get('active_gflops', 0):.2f} GFLOPs/step | "
        f"GPU BW={g.get('dram_bw_gb_s')} GB/s | TC(FP32-acc)={g.get('tc_fp16_fp32acc_tflops')} TFLOPS | "
        f"Ridge={g.get('ridge_point_fp32acc')} FLOP/B",
        "",
        f"  {'LANE':<18} {'DRAM/STEP':>11} {'VRAM':>8} {'AI':>8} {'BOUND':<14} {'SOL CEILING':>16}",
    ]
    for lane_key in ("bf16", "bf12_lossless", "w4a16", "checkpoint"):
        lane = (data.get("lanes") or {}).get(lane_key)
        if not isinstance(lane, dict):
            continue
        fits = "fits" if lane.get("fits_vram") else f"{lane.get('min_gpus_for_vram')}xGPU"
        lines.append(
            f"  {str(lane.get('label', lane_key)):<18} "
            f"{lane.get('dram_mb_per_step', 0):8.1f} MB "
            f"{fits:>8} "
            f"{lane.get('arithmetic_intensity', 0):8.2f} "
            f"{str(lane.get('bound', '')):<14} "
            f"{lane.get('sol_ceiling', 0):10.1f} {unit}"
        )

    pre = data.get("prefill")
    if pre:
        low, high = pre["power"]["low"], pre["power"]["high"]
        lines += ["", f"  Prefill of {pre['seq_len']} tokens, {pre['chunk']} per pass, lane '{pre['lane']}', "
                  f"{pre['power']['power_limit_w']:g} W (clock x{low:.2f}-{high:.2f}, {pre['power']['source']})",
                  f"  {'LAYER KIND':<28} {'DRAM GB':>9} {'GFLOP':>9} {'FLOP/B':>9} {'BW ms':>8} {'FP32acc':>8} {'AT LIMIT ms':>15}  BOUND"]
        for r in pre["layers"]:
            a, b = r["compute_ms_at_power_limit"]
            lines.append(f"  {r['name'] + ' x' + str(r['count']):<28} {r['dram_gb']:9.2f} {r['gflops']:9.1f} {r['arithmetic_intensity'] or 0:9.1f} "
                         f"{r['bandwidth_ms']:8.2f} {r['compute_ms_fp32acc']:8.2f} {a:7.2f}-{b:<7.2f}  {r['bound']}")
        for r in pre["by_chunk"]:
            lines.append(f"  chunk {r['chunk']:>5}: {r['dram_gb']:8.1f} GB, floor {r['floor_ms_fp32acc']:7.1f} ms (FP32-acc), {r['floor_ms_fp16acc']:7.1f} ms (FP16-acc)")

    lines.append("")
    lines.append(f"Diagnosis:      {diag.get('dominant_bound')} — {diag.get('summary', '')}")
    lines.append(f"Recommended:    {rec.get('rung')} ({rec.get('rung_title', '')})")
    if rec.get("why"):
        lines.append(f"  Why:          {rec['why']}")
    if rec.get("maximal_design"):
        lines.append(f"  Maximal:      {rec['maximal_design']}")
    if rec.get("primitives"):
        lines.append(f"  Primitives:   {', '.join(rec['primitives'])}")
    if rec.get("guidance_topics"):
        lines.append(f"  Playbooks:    {', '.join(rec['guidance_topics'])}")
    if data.get("run_id"):
        lines.append(f"  Saved Run:    {data['run_id']}")
    return "\n".join(lines)


def _format_human_sass_profile(data: dict[str, Any]) -> str:
    if not data.get("ok"):
        return f"Error: {data.get('error', 'sass-profile failed')}"
    lines = [
        f"SASS Profile: {data.get('cubin_path')} ({data.get('cubin_size_bytes')} bytes, {data.get('kernel_count')} kernel section(s))",
        f"  SHA256:   {str(data.get('cubin_sha256', ''))[:16]}...",
        f"  nvdisasm: {'available' if data.get('nvdisasm_available') else 'unavailable (ELF64 control-word mode)'}",
    ]
    if data.get("note"):
        lines.append(f"  Note:     {data['note']}")
    hmma = data.get("hmma_summary") or {}
    lines.append("")
    for sec, info in (data.get("sections") or {}).items():
        h = hmma.get(sec)
        h_str = ""
        if isinstance(h, dict):
            h_str = (
                f" | HMMA={h.get('hmma', 0)} LDSM={h.get('ldsm', 0)} "
                f"LDGSTS={h.get('ldgsts', 0)} spills={h.get('spills', 0)}"
            )
        lines.append(
            f"  - {sec}: {info['insn_count']} insns ({info['size_bytes']} B @ 0x{info['offset']:x}) "
            f"| reuse={info['reuse_nonzero']} wait={info['wait_nonzero']}{h_str}"
        )
        lines.append(f"      stalls={info['stall_histogram']} yields={info['yield_histogram']}")
    if data.get("run_id"):
        lines.append(f"  Saved Run: {data['run_id']}")
    return "\n".join(lines)


def _format_human_primitives(data: dict[str, Any]) -> str:
    lines = ["anything-assembly Built-in PTX/SASS Primitives:"]
    for p in data.get("primitives", []):
        lines.append(f"  - {p}")
    verified = data.get("verified")
    if isinstance(verified, dict):
        lines.append("")
        lines.append(f"Self-Verification: {'PASSED' if data.get('ok') else 'FAILED'}")
        for k, v in verified.items():
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def _format_human_generic(cmd: str, data: dict[str, Any]) -> str:
    status = "OK" if data.get("ok") else "FAILED"
    lines = [f"aasm {cmd}: {status}"]
    if data.get("run_id"):
        lines.append(f"  run_id: {data['run_id']}")
    if data.get("error"):
        lines.append(f"  error:  {data['error']}")
    for k, v in data.items():
        if k in {"ok", "run_id", "error"}:
            continue
        if isinstance(v, (bool, int, float, str)):
            lines.append(f"  {k}: {v}")
        elif isinstance(v, dict) and len(v) <= 8 and all(isinstance(sv, (bool, int, float, str, type(None))) for sv in v.values()):
            lines.append(f"  {k}: " + ", ".join(f"{sk}={sv}" for sk, sv in v.items()))
        elif isinstance(v, list):
            lines.append(f"  {k}: [{len(v)} items] (use `--json` or `aasm runs show {data.get('run_id', 'latest')} --section {k}`)")
        elif isinstance(v, dict):
            lines.append(f"  {k}: {{{len(v)} keys}} (use `--json` or `aasm runs show {data.get('run_id', 'latest')} --section {k}`)")
    return "\n".join(lines)


def emit(data: dict[str, Any], as_json: bool, *, cmd: str = "") -> None:
    if as_json:
        print(json.dumps(data, indent=2))
        return
    if cmd == "setup":
        print(_format_human_setup(data))
    elif cmd == "runs:list":
        print(_format_human_runs_list(data))
    elif cmd == "runs:show":
        print(_format_human_run_show(data))
    elif cmd == "ingest":
        print(_format_human_ingest(data))
    elif cmd == "sass-profile":
        if "policies" in data and "sections" not in data:
            print(_format_human_generic(cmd, data))
        elif "n_words_modified" in data and "sections" not in data:
            print(_format_human_generic(cmd, data))
        else:
            print(_format_human_sass_profile(data))
    elif cmd == "hw roofline":
        if data.get("ok") and data.get("table"):
            print(data["table"])
        else:
            print(_format_human_generic(cmd, data))
    elif cmd == "primitives":
        print(_format_human_primitives(data))
    elif cmd == "guidance":
        topics = data.get("topics", [])
        print("Available guidance playbooks (`aasm guidance <topic>`):")
        for t in topics:
            print(f"  - {t}")
    else:
        print(_format_human_generic(cmd or "result", data))


def _resolve_guidance_file(topic: str) -> Path | None:
    raw = topic.strip().removesuffix(".md")
    candidates = [
        raw.replace("/", "_"),
        raw.replace("/", "_").replace("-", "_"),
    ]
    for key in candidates:
        f = GUIDANCE_DIR / f"{key}.md"
        if f.is_file():
            return f
    return None


def _add_power_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--require-power-limit", type=float, default=None, metavar="W",
                        help="Refuse to measure unless the driver enforces a limit of at most W watts")
    parser.add_argument("--power-limit", type=float, default=None, metavar="W",
                        help="Set the limit to W watts first (needs root on the worker), restore it afterwards")
    parser.add_argument("--hot", action="store_true", default=False,
                        help="Also time back-to-back calls after a soak, with power, energy and clocks")
    parser.add_argument("--soak-ms", type=int, default=None, help="Soak before the hot window (default 350; implies --hot)")
    parser.add_argument("--window-ms", type=int, default=None, help="Length of the hot window (default 500, or 1500 on old drivers)")
    parser.add_argument("--check-determinism", type=int, default=None, metavar="N",
                        help="Compare N runs bit for bit (default and minimum 8)")


def _power_payload(args: argparse.Namespace) -> dict[str, Any]:
    fields = {"require_power_limit_w": args.require_power_limit, "set_power_limit_w": args.power_limit, "hot": args.hot or None,
              "soak_ms": args.soak_ms, "window_ms": args.window_ms, "repeat_checks": args.check_determinism}
    return {k: v for k, v in fields.items() if v is not None}


def _build_parser() -> argparse.ArgumentParser:
    contract_help = f"Built-in contract name ({', '.join(BUILTIN_CONTRACTS)})"
    json_parent = argparse.ArgumentParser(add_help=False)
    json_parent.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON",
    )

    ap = argparse.ArgumentParser(
        prog="aasm",
        description="Bare-metal GPU assembly toolkit for AI agents (anything-assembly)",
    )
    ap.add_argument("--json", action="store_true", default=False, help="Emit machine-readable JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # Local zero-dependency commands
    p_setup = sub.add_parser(
        "setup",
        parents=[json_parent],
        help="Detect coding-agent MCP configs and configure anything-assembly (dry-run by default)",
    )
    p_setup.add_argument("--dry-run", action="store_true", default=False, help="Preview changes without writing (default)")
    p_setup.add_argument("--apply", action="store_true", default=False, help="Write merged configs and/or install skill")
    p_setup.add_argument(
        "--client",
        default="all",
        choices=("all", *SUPPORTED_CLIENTS),
        help="Target coding-agent client (default: all detected)",
    )
    p_setup.add_argument(
        "--install-skill",
        action="store_true",
        default=False,
        help="Install skills/anything-assembly/SKILL.md into ~/.agents/skills/anything-assembly/SKILL.md",
    )
    p_setup.add_argument("--skill-dir", default=None, help="Custom directory for --install-skill")
    p_setup.add_argument("--home", default=None, help="Override home directory (useful for isolated testing)")
    p_setup.add_argument("--generic-path", default=None, help="Override path for generic MCP JSON target")
    p_setup.add_argument("--worker-url", default=None, help="Embed AASM_WORKER_URL in MCP server env")
    p_setup.add_argument("--ssh-host", default=None, help="Embed AASM_SSH_HOST in MCP server env")
    p_setup.add_argument("--command", default=None, help="Override MCP server command executable")
    p_setup.add_argument("--uvx", action="store_true", default=False, help="Configure MCP launch via `uvx`")

    p_runs = sub.add_parser(
        "runs",
        parents=[json_parent],
        help="Inspect retained .aasm/runs/ Evidence Pages",
    )
    runs_sub = p_runs.add_subparsers(dest="runs_action", required=True)

    p_runs_list = runs_sub.add_parser("list", parents=[json_parent], help="List saved runs (newest first)")
    p_runs_list.add_argument("--kind", default=None, help="Filter runs by kind (e.g. build, eval, ingest)")
    p_runs_list.add_argument("--limit", type=int, default=50, help="Maximum number of runs to return")
    p_runs_list.add_argument("--offset", type=int, default=0, help="Pagination offset")
    p_runs_list.add_argument("--root", default=None, help="Project root directory containing .aasm/runs/")

    p_runs_show = runs_sub.add_parser("show", parents=[json_parent], help="Show a saved run overview or paginated section")
    p_runs_show.add_argument("run_id", help="Run ID (or 'latest')")
    p_runs_show.add_argument("--section", default=None, help="Evidence section to paginate (e.g. sass, resources, claim_card, raw)")
    p_runs_show.add_argument("--offset", type=int, default=0, help="Zero-based page offset")
    p_runs_show.add_argument("--limit", type=int, default=50, help="Maximum items/lines per page")
    p_runs_show.add_argument("--root", default=None, help="Project root directory containing .aasm/runs/")

    p_ingest = sub.add_parser(
        "ingest",
        parents=[json_parent],
        help="Analyze a neural network preset or HuggingFace config.json against GPU hardware ceilings",
    )
    p_ingest.add_argument("target", nargs="?", default=None, help="Preset name (e.g. qwen3.5-0.8b) or path to config.json")
    p_ingest.add_argument("--gpu", default="rtx3060", help="Target GPU profile (default: rtx3060)")
    p_ingest.add_argument("--batch-size", type=int, default=1, help="Batch size for arithmetic intensity calculation")
    p_ingest.add_argument("--seq-len", type=int, default=None, help="Optional sequence/token length override")
    p_ingest.add_argument("--mode", choices=["decode", "prefill"], default="decode", help="prefill needs --seq-len (the prompt length)")
    p_ingest.add_argument("--chunk", type=int, default=None, help="Prompt tokens per prefill pass (default: whole prompt)")
    p_ingest.add_argument("--power-limit", type=float, default=None, metavar="W", help="Also estimate the compute floor at W watts")
    p_ingest.add_argument("--list-presets", action="store_true", default=False, help="List built-in model presets")
    p_ingest.add_argument("--list-gpus", action="store_true", default=False, help="List built-in GPU profiles")
    p_ingest.add_argument("--save", action="store_true", default=False, help="Persist report into .aasm/runs/")
    p_ingest.add_argument("--root", default=None, help="Project root for --save")

    p_sp = sub.add_parser(
        "sass-profile",
        parents=[json_parent],
        help="Profile a local ELF64 .cubin (.text.* control words + nvdisasm HMMA breakdown) or apply a scheduling policy",
    )
    p_sp.add_argument("cubin_file", nargs="?", default=None, help="Path to compiled .cubin file")
    p_sp.add_argument("--list-policies", action="store_true", default=False, help="List available Ampere/Ada SASS scheduling policies")
    p_sp.add_argument("--tune-policy", default=None, help="Apply a single scheduling-only control-word policy (stall/yield/reuse only)")
    p_sp.add_argument("--kernel", default=None, help="Target kernel or .text.<name> section for --tune-policy (default: all)")
    p_sp.add_argument("--out", default=None, help="Output path for patched .cubin when using --tune-policy")
    p_sp.add_argument("--save", action="store_true", default=False, help="Persist profile into .aasm/runs/")
    p_sp.add_argument("--root", default=None, help="Project root for --save")

    p_guid = sub.add_parser("guidance", parents=[json_parent], help="Read compact architecture and pattern playbooks")
    p_guid.add_argument("topic", nargs="?")
    p_guid.add_argument("--list", action="store_true", default=False)

    p_prim = sub.add_parser("primitives", parents=[json_parent], help="Inspect or self-verify built-in PTX/SASS primitives (SM 8.0 to SM 12.0)")
    p_prim.add_argument("--verify", action="store_true", default=False, help="Run local mathematical & codegen self-tests")

    p_trace = sub.add_parser(
        "trace",
        parents=[json_parent],
        help="Trace a PyTorch module/callable, rank regions by SOL headroom, and emit aasm-contract/1 drafts",
    )
    p_trace.add_argument("target", help="Python target spec: path/to/file.py:factory_fn or module.path:factory_fn")
    p_trace.add_argument("--gpu", default="rtx3060", help="Target GPU profile for SOL roofline ranking (default: rtx3060)")
    p_trace.add_argument("--mode", choices=["auto", "decode", "prefill"], default="auto",
                         help="Pass to run: passed on to a factory with a 'mode' parameter; prefill counts attention as causal")
    p_trace.add_argument("--warmup", type=int, default=5, help="Warmup iterations before timing (default: 5)")
    p_trace.add_argument("--runs", type=int, default=15, help="Timed iterations per region (default: 15)")
    p_trace.add_argument("--export-pt2", default=None, help="Optional output path to export .pt2 bundle via torch.export")
    p_trace.add_argument("--save", action="store_true", default=False, help="Persist trace report into .aasm/runs/")
    p_trace.add_argument("--root", default=None, help="Project root for --save")

    p_worker = sub.add_parser(
        "worker",
        parents=[json_parent],
        help="Run or check the zero-Docker bare-metal GPU referee worker",
    )
    worker_sub = p_worker.add_subparsers(dest="worker_action", required=True)
    worker_sub.add_parser("check", parents=[json_parent], help="Grade this host's CUDA driver/toolchain capability tier (0..3)")
    p_wstart = worker_sub.add_parser("start", parents=[json_parent], help="Start the bare-metal HTTP GPU worker in the foreground")
    p_wstart.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1; non-loopback requires --token)")
    p_wstart.add_argument("--port", type=int, default=7420, help="Listen port (default: 7420)")
    p_wstart.add_argument("--devices", default="auto", help="Comma-separated GPU indices or 'auto'")
    p_wstart.add_argument("--token", default=None, help="Bearer token (or set AASM_WORKER_TOKEN)")
    p_wstart.add_argument("--no-build", action="store_true", default=False, help="Skip compiling native aasm_run/libaasm.so")
    p_wstart.add_argument("--allow-no-gpu", action="store_true", default=False, help="Allow starting even without libcuda.so.1")

    p_pack = sub.add_parser(
        "pack",
        parents=[json_parent],
        help="Inspect or verify signed .aasm-pack kernel bundles (never contains weights)",
    )
    pack_sub = p_pack.add_subparsers(dest="pack_action", required=True)
    p_pinspect = pack_sub.add_parser("inspect", parents=[json_parent], help="Inspect a .aasm-pack directory or tarball")
    p_pinspect.add_argument("path", help="Path to .aasm-pack directory or .tar.gz")
    p_pverify = pack_sub.add_parser("verify", parents=[json_parent], help="Verify Ed25519 signatures (and optionally re-run on live GPU)")
    p_pverify.add_argument("path", help="Path to .aasm-pack directory or .tar.gz")
    p_pverify.add_argument("--trusted-key", action="append", default=[], help="Trusted Ed25519 public key hex (repeatable)")
    p_pverify.add_argument("--rerun", action="store_true", default=False, help="Re-execute pack on live GPU referee to confirm reproduction")
    p_pverify.add_argument("--device", type=int, default=None, help="GPU index for --rerun")
    p_pverify.add_argument("--mode", default="verify", choices=["verify", "publish"], help="Referee mode for --rerun")

    p_claim = sub.add_parser(
        "claim",
        parents=[json_parent],
        help="Cryptographically verify Ed25519-signed referee claims offline",
    )
    claim_sub = p_claim.add_subparsers(dest="claim_action", required=True)
    p_cverify = claim_sub.add_parser("verify", parents=[json_parent], help="Verify a signed claim JSON file offline")
    p_cverify.add_argument("path", help="Path to signed claim JSON file (or eval output containing a 'claim' object)")
    p_cverify.add_argument("--pubkey", default=None, help="Optional expected Ed25519 public key hex")

    # Worker / GPU commands
    sub.add_parser("doctor", parents=[json_parent], help="Check GPU worker, toolchains, profiling perms, and GPU health")

    p_hw = sub.add_parser("hw", parents=[json_parent], help="Hardware probes and speed-of-light ceilings")
    p_hw.add_argument("action", choices=["probe", "roofline"])
    p_hw.add_argument("ops_file", nargs="?", default=None, help="JSON file of per-op measurements for `hw roofline`")
    p_hw.add_argument("--devices", default="auto", help="Comma-separated GPU indices or 'auto' (default: auto)")
    p_hw.add_argument("--soak-ms", type=int, default=0, metavar="MS",
                      help="Load the GPU this long before each compute probe, for sustained rates at the power limit (default: 0)")
    p_hw.add_argument("--dram-bw", type=float, default=None, help="Measured DRAM bandwidth in GB/s for `hw roofline`")
    p_hw.add_argument("--tensor-f32", type=float, default=None, help="Measured FP32-accum tensor peak in TFLOP/s for `hw roofline`")
    p_hw.add_argument("--tensor-f16", type=float, default=None, help="Measured FP16-accum tensor peak in TFLOP/s for `hw roofline`")
    p_hw.add_argument("--launch-us", type=float, default=None, help="Per-launch overhead in microseconds for `hw roofline` (default: 0.65)")
    p_hw.add_argument("--top-k", type=int, default=None, help="Limit rows printed in `hw roofline` table")
    p_hw.add_argument("--no-save", action="store_true", default=False, help="Do not persist output to .aasm/runs/")
    p_hw.add_argument("--root", default=None, help="Project root for Evidence Store")

    p_build = sub.add_parser("build", parents=[json_parent], help="Compile PTX to cubin and return SASS digest")
    p_build.add_argument("ptx_file", help="Path to .ptx file")
    p_build.add_argument("--arch", default="auto", help="Target SM arch (default: auto-detect live GPU)")
    p_build.add_argument("--no-save", action="store_true", default=False)
    p_build.add_argument("--root", default=None)

    p_sq = sub.add_parser("sass-qualify", parents=[json_parent], help="Verify SASS round-trip & live patched cubin execution")
    p_sq.add_argument("--device", type=int, default=0)
    p_sq.add_argument("--arch", default="auto")
    p_sq.add_argument("--no-save", action="store_true", default=False)
    p_sq.add_argument("--root", default=None)

    p_ncu = sub.add_parser("ncu", parents=[json_parent], help="Profile a PTX kernel with Nsight Compute (ncu) for hardware roofline & warp stall counters")
    p_ncu.add_argument("ptx_file", help="Path to .ptx file")
    p_ncu.add_argument("--contract", default=None, help=contract_help)
    p_ncu.add_argument("--contract-file", default=None, help="Optional Python custom contract oracle file")
    p_ncu.add_argument("--entry", required=True)
    p_ncu.add_argument("--arch", default="auto")
    p_ncu.add_argument("--device", type=int, default=0)
    p_ncu.add_argument("--bench-n", type=int, default=1024 * 1024)
    p_ncu.add_argument("--no-save", action="store_true", default=False)
    p_ncu.add_argument("--root", default=None)

    p_ipc = sub.add_parser("ipc-crash-test", parents=[json_parent], help="Verify CUDA IPC fixture custody & fast crash recovery")
    p_ipc.add_argument("--device", type=int, default=0)
    p_ipc.add_argument("--fixture-mb", type=int, default=64)
    p_ipc.add_argument("--no-save", action="store_true", default=False)
    p_ipc.add_argument("--root", default=None)

    p_st = sub.add_parser("referee-selftest", parents=[json_parent], help="Prove referee rejects 100%% of deliberately broken/cheating kernels")
    p_st.add_argument("--device", type=int, default=0)
    p_st.add_argument("--no-save", action="store_true", default=False)
    p_st.add_argument("--root", default=None)

    p_ev = sub.add_parser("eval", parents=[json_parent], help="Verify & benchmark a PTX kernel against a referee contract")
    p_ev.add_argument("ptx_file")
    p_ev.add_argument("--contract", default=None, help=contract_help)
    p_ev.add_argument("--contract-file", default=None, help="Optional Python custom contract oracle file")
    p_ev.add_argument("--entry", required=True)
    p_ev.add_argument("--arch", default="auto")
    p_ev.add_argument("--device", type=int, default=0)
    p_ev.add_argument("--bench-n", type=int, default=4 * 1024 * 1024)
    p_ev.add_argument("--params", default=None, help="Contract parameters as JSON, e.g. '{\"m\":512,\"n\":2048,\"k\":2048}' (replaces --bench-n)")
    p_ev.add_argument("--launches", default=None, help="Full launch list as JSON (grid, block, smem, args); --entry is then only a label")
    p_ev.add_argument("--block", default=None, help="Thread block as X,Y,Z (default 256,1,1)")
    p_ev.add_argument("--grid", default=None, help="Launch grid as X,Y,Z")
    p_ev.add_argument("--smem", type=int, default=None, help="Dynamic shared memory bytes")
    p_ev.add_argument("--mode", choices=["verify", "bench", "publish"], default=None)
    _add_power_args(p_ev)
    p_ev.add_argument("--no-save", action="store_true", default=False)
    p_ev.add_argument("--root", default=None)

    p_race = sub.add_parser("eval-batch-demo", parents=[json_parent], help="Run a multi-candidate parallel PTX race + ABAB promotion")
    p_race.add_argument("--bench-n", type=int, default=8 * 1024 * 1024)
    p_race.add_argument("--devices", default="auto", help="Comma-separated GPU indices or 'auto' (default: auto)")
    p_race.add_argument("--gold-gpu", type=int, default=None, help="Optional Gold Judge GPU index")
    p_race.add_argument("--no-save", action="store_true", default=False)
    p_race.add_argument("--root", default=None)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    as_json = bool(getattr(args, "json", False))

    if args.cmd == "setup":
        dry_run_override: bool | None = True if args.dry_run else None
        res = run_setup(
            client=args.client,
            apply=args.apply,
            dry_run=dry_run_override,
            install_skill=args.install_skill,
            skill_dir=args.skill_dir,
            home=args.home,
            generic_path=args.generic_path,
            worker_url=args.worker_url,
            ssh_host=args.ssh_host,
            command=args.command,
            use_uvx=args.uvx,
        )
        emit(res, as_json, cmd="setup")
        return 0 if res.get("ok") else 1

    if args.cmd == "runs":
        if args.runs_action == "list":
            items = list_runs(root=args.root, kind=args.kind, limit=args.limit, offset=args.offset)
            res = {
                "ok": True,
                "runs_dir": str(resolve_runs_dir(args.root)),
                "count": len(items),
                "runs": items,
            }
            emit(res, as_json, cmd="runs:list")
            return 0
        if args.runs_action == "show":
            res = read_run(
                args.run_id,
                section=args.section,
                offset=args.offset,
                limit=args.limit,
                root=args.root,
            )
            emit(res, as_json, cmd="runs:show")
            return 0 if res.get("ok") else 1
        return 2

    if args.cmd == "ingest":
        from anything_assembly.ingest import analyze_model, list_gpus, list_presets

        if args.list_gpus:
            res = {"ok": True, "gpus": list_gpus()}
            emit(res, as_json, cmd="ingest")
            return 0
        if args.list_presets or not args.target:
            res = {"ok": True, "presets": list_presets()}
            emit(res, as_json, cmd="ingest")
            return 0
        try:
            res = analyze_model(
                args.target,
                gpu=args.gpu,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                mode=args.mode,
                chunk=args.chunk,
                power_limit_w=args.power_limit,
            )
        except Exception as exc:
            err = {"ok": False, "error": str(exc), "target": args.target, "gpu": args.gpu}
            emit(err, as_json, cmd="ingest")
            return 1
        res = _maybe_save_run("ingest", res, args.root, enabled=bool(args.save))
        emit(res, as_json, cmd="ingest")
        return 0 if res.get("ok", True) else 1

    if args.cmd == "sass-profile":
        if args.list_policies:
            from anything_assembly.primitives.sass_tune import LIVE_CHECK_POLICIES, POLICIES

            res = {"ok": True, "policies": list(POLICIES), "live_check_policies": sorted(LIVE_CHECK_POLICIES)}
            emit(res, as_json, cmd="sass-profile")
            return 0
        if not args.cubin_file:
            emit({"ok": False, "error": "Provide cubin_file or pass --list-policies"}, as_json, cmd="sass-profile")
            return 2
        if args.tune_policy:
            from anything_assembly.primitives.sass_hmma import disassemble_cubin_kernels, parse_cubin_text_sections
            from anything_assembly.primitives.sass_tune import patch_kernel_ctrl_words, verify_sched_only_diff

            try:
                src_path = Path(args.cubin_file)
                orig = src_path.read_bytes()
                secs = parse_cubin_text_sections(orig)
                dis = disassemble_cubin_kernels(src_path)
                if args.kernel:
                    cand = args.kernel if args.kernel in secs else f".text.{args.kernel}"
                    if cand not in secs:
                        raise ValueError(f"kernel {args.kernel!r} not found in cubin")
                    targets = [cand]
                else:
                    targets = sorted(secs)
                cur = orig
                per_kernel: dict[str, int] = {}
                for sec in targets:
                    insns = dis.get(sec)
                    if insns is None:
                        continue
                    cur, n_mod = patch_kernel_ctrl_words(cur, sec, insns, policy=args.tune_policy)
                    if n_mod:
                        per_kernel[sec] = n_mod
                total_mod = verify_sched_only_diff(orig, cur)
                if args.out:
                    Path(args.out).write_bytes(cur)
                res = {
                    "ok": True,
                    "cubin_path": str(src_path),
                    "out_path": str(args.out) if args.out else None,
                    "policy": args.tune_policy,
                    "n_words_modified": total_mod,
                    "kernels_modified": per_kernel,
                }
            except Exception as exc:
                res = {"ok": False, "error": str(exc), "policy": args.tune_policy}
            emit(res, as_json, cmd="sass-profile")
            return 0 if res.get("ok") else 1
        res = profile_cubin_local(args.cubin_file)
        if res.get("ok"):
            res = _maybe_save_run("sass_profile", res, args.root, enabled=bool(args.save))
        emit(res, as_json, cmd="sass-profile")
        return 0 if res.get("ok") else 1

    if args.cmd == "hw" and args.action == "roofline":
        from anything_assembly.roofline import analyze_step_roofline, format_roofline_table

        if not args.ops_file:
            emit({"ok": False, "error": "Provide ops_file JSON path for `aasm hw roofline <ops.json>`"}, as_json, cmd="hw roofline")
            return 2
        try:
            raw = json.loads(Path(args.ops_file).read_text(encoding="utf-8"))
            if isinstance(raw, list):
                ops, meta = raw, {}
            elif isinstance(raw, dict) and isinstance(raw.get("ops"), list):
                ops, meta = raw["ops"], raw
            else:
                raise ValueError("ops_file must be a JSON list of ops or an object containing an 'ops' list")
            bw = args.dram_bw if args.dram_bw is not None else meta.get("dram_bw_gb_s")
            tf32 = args.tensor_f32 if args.tensor_f32 is not None else meta.get("tensor_tf_f32")
            tf16 = args.tensor_f16 if args.tensor_f16 is not None else meta.get("tensor_tf_f16")
            lus = args.launch_us if args.launch_us is not None else meta.get("launch_overhead_us", 0.65)
            report = analyze_step_roofline(ops, dram_bw_gb_s=bw, tensor_tf_f32=tf32, tensor_tf_f16=tf16, launch_overhead_us=lus)
            table = format_roofline_table(report, top_k=args.top_k)
            res = {"ok": True, **report, "table": table}
            if as_json:
                res.pop("table", None)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        emit(res, as_json, cmd="hw roofline")
        return 0 if res.get("ok") else 1

    if args.cmd == "primitives":
        from anything_assembly.primitives import PRIMITIVE_MODULES, verify_all_primitives

        info = verify_all_primitives() if args.verify else {"ok": True, "primitives": list(PRIMITIVE_MODULES)}
        emit(info, as_json, cmd="primitives")
        return 0 if info["ok"] else 1

    if args.cmd == "guidance":
        topics = sorted(p.stem.replace("_", "/") for p in GUIDANCE_DIR.glob("*.md"))
        if args.list or not args.topic:
            emit({"ok": True, "topics": topics}, as_json, cmd="guidance")
            return 0
        f = _resolve_guidance_file(args.topic)
        if f is None:
            err_msg = f"Unknown topic '{args.topic}'. Available: {', '.join(topics)}"
            if as_json:
                emit({"ok": False, "error": err_msg, "topics": topics}, True)
            else:
                print(err_msg, file=sys.stderr)
            return 2
        content = f.read_text(encoding="utf-8")
        if as_json:
            emit({"ok": True, "topic": f.stem.replace("_", "/"), "content": content}, True)
        else:
            print(content)
        return 0

    if args.cmd == "trace":
        from anything_assembly.trace import load_python_entrypoint, trace_pytorch_model

        try:
            model_or_fn, sample_inputs, sample_kwargs = load_python_entrypoint(args.target, mode=args.mode)
            res = trace_pytorch_model(
                model_or_fn,
                sample_inputs,
                example_kwargs=sample_kwargs,
                mode=args.mode,
                gpu=args.gpu,
                warmup=args.warmup,
                runs=args.runs,
                export_pt2_path=args.export_pt2,
            )
            res = _maybe_save_run("trace", res, args.root, enabled=bool(args.save))
        except Exception as exc:
            err = {"ok": False, "error": str(exc), "target": args.target}
            emit(err, as_json, cmd="trace")
            return 1
        emit(res, as_json, cmd="trace")
        return 0 if res.get("ok") else 1

    if args.cmd == "worker":
        from anything_assembly.bare_metal import detect_capability_tier, run_bare_metal_worker

        if args.worker_action == "check":
            caps = detect_capability_tier()
            res = {"ok": True, **caps}
            emit(res, as_json, cmd="worker check")
            return 0
        if args.worker_action == "start":
            devs = None if str(args.devices).strip().lower() == "auto" else args.devices
            try:
                return run_bare_metal_worker(
                    host=args.host,
                    port=args.port,
                    devices=devs,
                    token=args.token,
                    build=not args.no_build,
                    allow_no_gpu=bool(args.allow_no_gpu),
                )
            except (ValueError, RuntimeError) as exc:
                if as_json:
                    emit({"ok": False, "error": str(exc)}, True)
                else:
                    print(f"Error: {exc}", file=sys.stderr)
                return 1
        return 2

    if args.cmd == "pack":
        from anything_assembly.pack import PackError, inspect_pack, verify_pack_rerun, verify_pack_signatures

        if args.pack_action == "inspect":
            try:
                res = inspect_pack(args.path)
            except (PackError, OSError) as exc:
                res = {"ok": False, "error": str(exc), "code": getattr(exc, "code", "io_error")}
            emit(res, as_json, cmd="pack inspect")
            return 0 if res.get("ok") else 1
        if args.pack_action == "verify":
            trusted = args.trusted_key or None
            if args.rerun:
                res = verify_pack_rerun(args.path, device=args.device, mode=args.mode)
                if trusted:
                    res["trusted"] = verify_pack_signatures(args.path, trusted_keys=trusted)
            else:
                res = verify_pack_signatures(args.path, trusted_keys=trusted)
            emit(res, as_json, cmd="pack verify")
            return 0 if res.get("ok") else 1
        return 2

    if args.cmd == "claim":
        from anything_assembly.crypto import explain_verification

        if args.claim_action == "verify":
            try:
                raw_obj = json.loads(Path(args.path).expanduser().read_text(encoding="utf-8"))
                doc = raw_obj["claim"] if isinstance(raw_obj, dict) and isinstance(raw_obj.get("claim"), dict) else raw_obj
                res = explain_verification(doc, pubkey=args.pubkey)
            except Exception as exc:
                res = {"ok": False, "reason": "read_error", "error": str(exc)}
            emit(res, as_json, cmd="claim verify")
            return 0 if res.get("ok") else 1
        return 2

    # Remote / local GPU worker commands
    save_enabled = not bool(getattr(args, "no_save", False)) and args.cmd != "doctor"
    root_dir = getattr(args, "root", None)
    try:
        with connect_worker() as client:
            if args.cmd == "doctor":
                res = client.get("/doctor")
            elif args.cmd == "hw":
                devs = _parse_devices_arg(args.devices)
                probe: dict[str, Any] = {"devices": devs}
                if args.soak_ms:
                    probe["soak_ms"] = args.soak_ms
                    client.timeout = 600.0  # several probes soak, one after another, on every GPU
                res = client.post("/hw/probe", probe)
            elif args.cmd == "build":
                src = Path(args.ptx_file).read_text(encoding="utf-8")
                res = client.post("/build", {"ptx": src, "arch": args.arch})
            elif args.cmd == "sass-qualify":
                res = client.post("/sass/qualify", {"device": args.device, "arch": args.arch})
            elif args.cmd == "ncu":
                if not args.contract and not args.contract_file:
                    err = {"ok": False, "error": "Provide --contract <name> or --contract-file <path>"}
                    emit(err, as_json, cmd="ncu")
                    return 2
                src = Path(args.ptx_file).read_text(encoding="utf-8")
                payload_ncu: dict[str, Any] = {
                    "device": args.device,
                    "arch": args.arch,
                    "entry": args.entry,
                    "ptx": src,
                    "bench_n": args.bench_n,
                }
                if args.contract:
                    payload_ncu["contract"] = args.contract
                if args.contract_file:
                    payload_ncu["contract_code"] = Path(args.contract_file).read_text(encoding="utf-8")
                res = client.post("/ncu/profile", payload_ncu)
            elif args.cmd == "ipc-crash-test":
                res = client.post("/ipc/crash-test", {"device": args.device, "fixture_mb": args.fixture_mb})
            elif args.cmd == "referee-selftest":
                res = client.post("/referee/selftest", {"device": args.device})
            elif args.cmd == "eval":
                if not args.contract and not args.contract_file:
                    err = {"ok": False, "error": "Provide --contract <name> or --contract-file <path>"}
                    emit(err, as_json, cmd="eval")
                    return 2
                src = Path(args.ptx_file).read_text(encoding="utf-8")
                payload: dict[str, Any] = {
                    "device": args.device,
                    "arch": args.arch,
                    "entry": args.entry,
                    "ptx": src,
                    "bench_n": args.bench_n,
                }
                if args.params:
                    payload["params"] = json.loads(args.params)
                    del payload["bench_n"]
                if args.launches:
                    payload["launches"] = json.loads(args.launches)
                for key in ("block", "grid"):
                    if getattr(args, key):
                        payload[key] = [int(v) for v in getattr(args, key).split(",")]
                for key in ("smem", "mode"):
                    if getattr(args, key) is not None:
                        payload[key] = getattr(args, key)
                payload.update(_power_payload(args))
                if args.contract:
                    payload["contract"] = args.contract
                if args.contract_file:
                    payload["contract_code"] = Path(args.contract_file).read_text(encoding="utf-8")
                res = confirm_measurement_policy(payload, client.post("/referee/eval", payload))
            elif args.cmd == "eval-batch-demo":
                devs = _parse_devices_arg(args.devices)
                batch_payload: dict[str, Any] = {
                    "contract": "fused_silu_mul_f32",
                    "bench_n": args.bench_n,
                    "candidates": [
                        {"name": "silu_scalar", "entry": "silu_mul_scalar", "ptx": SILU_SCALAR_PTX, "block": [256, 1, 1]},
                        {
                            "name": "silu_vec4_cs",
                            "entry": "silu_mul_vec4",
                            "ptx": SILU_VEC4_PTX,
                            "block": [256, 1, 1],
                            "grid_x": max(1, (args.bench_n // 4 + 255) // 256),
                        },
                        {
                            "name": "silu_vec4_stride",
                            "entry": "silu_mul_vec4_stride",
                            "ptx": SILU_VEC4_STRIDE_PTX,
                            "block": [256, 1, 1],
                            "grid_x": 28 * 16,
                        },
                    ],
                }
                if isinstance(devs, list):
                    batch_payload["gpus"] = devs
                if args.gold_gpu is not None:
                    batch_payload["gold_gpu"] = args.gold_gpu
                res = client.post("/eval-batch", batch_payload)
            else:
                return 2
    except WorkerConnectionError as exc:
        if as_json:
            emit({"ok": False, "error": str(exc)}, True)
        else:
            print(str(exc), file=sys.stderr)
        return 1

    res = _maybe_save_run(args.cmd, res, root_dir, enabled=save_enabled)
    emit(res, as_json, cmd=args.cmd)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
