"""SASS inspection, multi-arch occupancy, 23-bit Ampere/Ada control-code decoding, ELF64 profiling, and Nsight Compute (`ncu`) parsing."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


# Architectural SM limits keyed by compute capability target
SM_ARCH_LIMITS: dict[str, dict[str, int]] = {
    "sm_80": {"max_warps": 64, "max_regs": 65536, "max_smem": 167936, "max_blocks": 32},
    "sm_86": {"max_warps": 48, "max_regs": 65536, "max_smem": 102400, "max_blocks": 16},
    "sm_89": {"max_warps": 48, "max_regs": 65536, "max_smem": 102400, "max_blocks": 24},
    "sm_90": {"max_warps": 64, "max_regs": 65536, "max_smem": 233472, "max_blocks": 32},
    "sm_90a": {"max_warps": 64, "max_regs": 65536, "max_smem": 233472, "max_blocks": 32},
    "sm_100": {"max_warps": 64, "max_regs": 65536, "max_smem": 233472, "max_blocks": 32},
    "sm_100a": {"max_warps": 64, "max_regs": 65536, "max_smem": 233472, "max_blocks": 32},
    "sm_120": {"max_warps": 48, "max_regs": 65536, "max_smem": 102400, "max_blocks": 24},
    "sm_120a": {"max_warps": 48, "max_regs": 65536, "max_smem": 102400, "max_blocks": 24},
}

# Core Nsight Compute (ncu) metrics for roofline & warp-stall bottleneck diagnosis
NCU_DEFAULT_METRICS: tuple[str, ...] = (
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
)

# SM86 (Ampere GA10x) architectural constants kept for backward compatibility
SM86_MAX_WARPS_PER_SM = 48
SM86_MAX_REGS_PER_SM = 65536
SM86_MAX_SMEM_PER_SM = 102400
SM86_MAX_BLOCKS_PER_SM = 16


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_ptxas_verbose(stderr: str) -> dict[str, Any]:
    """Parse `ptxas -v` stderr for registers, spills, smem, cmem."""
    info: dict[str, Any] = {
        "regs_per_thread": None,
        "spill_stores_bytes": 0,
        "spill_loads_bytes": 0,
        "stack_frame_bytes": 0,
        "smem_bytes": 0,
        "cmem_bytes": {},
        "warnings": [],
    }
    for line in stderr.splitlines():
        s = line.strip()
        if "warning" in s.lower():
            info["warnings"].append(s)
        m = re.search(r"Used\s+(\d+)\s+registers", s)
        if m:
            info["regs_per_thread"] = int(m.group(1))
        m_sm = re.search(r"(\d+)\s+bytes\s+smem", s)
        if m_sm:
            info["smem_bytes"] = int(m_sm.group(1))
        m_sp = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", s)
        if m_sp:
            info["spill_stores_bytes"] = int(m_sp.group(1))
            info["spill_loads_bytes"] = int(m_sp.group(2))
        m_st = re.search(r"(\d+)\s+bytes\s+stack\s+frame", s)
        if m_st:
            info["stack_frame_bytes"] = int(m_st.group(1))
        for bank, bsz in re.findall(r"(\d+)\s+bytes\s+cmem\[(\d+)\]", s):
            info["cmem_bytes"][int(bsz)] = int(bank)
    return info


def occupancy_report(
    regs_per_thread: int | None,
    block_threads: int = 256,
    smem_bytes: int = 0,
    arch: str = "sm_86",
) -> dict[str, Any]:
    """Compute theoretical occupancy and register cliff for the requested SM architecture."""
    if not regs_per_thread or regs_per_thread <= 0:
        return {"unknown": True, "arch": arch}
    limits = SM_ARCH_LIMITS.get(arch.lower(), SM_ARCH_LIMITS["sm_86"])
    max_warps = limits["max_warps"]
    max_regs = limits["max_regs"]
    max_smem = limits["max_smem"]
    max_blocks = limits["max_blocks"]

    warps_per_block = max(1, (block_threads + 31) // 32)
    # Ampere/Ada/Hopper allocate registers in blocks of 256 regs per warp (granularity = 8 regs/thread)
    regs_per_warp = ((regs_per_thread * 32 + 255) // 256) * 256
    max_warps_by_regs = max_regs // regs_per_warp
    blocks_by_regs = max_warps_by_regs // warps_per_block
    blocks_by_warps = max_warps // warps_per_block
    blocks_by_smem = (max_smem // smem_bytes) if smem_bytes > 0 else max_blocks
    active_blocks = max(0, min(max_blocks, blocks_by_regs, blocks_by_warps, blocks_by_smem))
    active_warps = active_blocks * warps_per_block

    next_cliff_regs = None
    if active_blocks == blocks_by_regs and active_blocks < blocks_by_warps:
        target_warps = (active_blocks + 1) * warps_per_block
        if target_warps <= max_warps:
            allowed_regs_per_warp = (max_regs // target_warps) // 256 * 256
            next_cliff_regs = allowed_regs_per_warp // 32
    return {
        "arch": arch,
        "block_threads": block_threads,
        "regs_per_thread": regs_per_thread,
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "occupancy_pct": round(100.0 * active_warps / max_warps, 1),
        "limiter": (
            "registers"
            if active_blocks == blocks_by_regs and blocks_by_regs < blocks_by_warps
            else ("smem" if active_blocks == blocks_by_smem and blocks_by_smem < blocks_by_warps else "warps")
        ),
        "next_reg_cliff_for_plus1_block": next_cliff_regs,
    }


def sm86_occupancy_report(
    regs_per_thread: int | None,
    block_threads: int = 256,
    smem_bytes: int = 0,
) -> dict[str, Any]:
    return occupancy_report(regs_per_thread, block_threads, smem_bytes, arch="sm_86")


def decode_ampere_ctrl(hi64: int) -> dict[str, Any]:
    """Decode Ampere (SM80/SM86) 23-bit control code from upper 64 bits of 128-bit SASS word.

    In SM75/SM80/SM86 128-bit SASS instructions, bits [105:127] (bits [41:63] of hi64) encode:
      [41:44] stall count (4 bits, 0..15)
      [45]    yield flag (1 = no-yield / 0 = yield)
      [46:48] write barrier (3 bits, 0..5, 7=none)
      [49:51] read barrier (3 bits, 0..5, 7=none)
      [52:57] wait barrier bitmask (6 bits, B0..B5)
      [58:61] operand reuse flags (4 bits)
    """
    stall = (hi64 >> 41) & 0xF
    yield_bit = (hi64 >> 45) & 0x1
    wr_bar = (hi64 >> 46) & 0x7
    rd_bar = (hi64 >> 49) & 0x7
    wait_mask = (hi64 >> 52) & 0x3F
    reuse_mask = (hi64 >> 58) & 0xF
    return {
        "stall": stall,
        "yield_bit": yield_bit,
        "wr_bar": None if wr_bar == 7 else wr_bar,
        "rd_bar": None if rd_bar == 7 else rd_bar,
        "wait_mask": wait_mask,
        "reuse_mask": reuse_mask,
    }


def encode_ampere_stall(hi64: int, new_stall: int) -> int:
    """Safely update ONLY the 4-bit stall field [41:44] of an Ampere hi64 word."""
    if not (0 <= new_stall <= 15):
        raise ValueError("stall must be in 0..15")
    mask = 0xF << 41
    return (hi64 & ~mask) | ((new_stall & 0xF) << 41)


def list_text_sections(cubin_bytes: bytes) -> dict[str, tuple[int, int]]:
    """Zero-dependency ELF64 parser returning {section_name: (file_offset, section_size)} for .text.* sections."""
    if len(cubin_bytes) < 64 or cubin_bytes[:4] != b"\x7fELF" or cubin_bytes[4] != 2:
        raise ValueError("Input is not a valid 64-bit ELF cubin")
    e_shoff = struct.unpack_from("<Q", cubin_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin_bytes, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return {}
    str_sh_off = e_shoff + e_shstrndx * e_shentsize
    shstr_off, shstr_sz = struct.unpack_from("<QQ", cubin_bytes, str_sh_off + 24)
    shstr = cubin_bytes[shstr_off : shstr_off + shstr_sz]
    sections: dict[str, tuple[int, int]] = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", cubin_bytes, off)[0]
        sh_offset, sh_size = struct.unpack_from("<QQ", cubin_bytes, off + 24)
        end = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name : (end if end != -1 else len(shstr))].decode("utf-8", errors="ignore")
        if name.startswith(".text."):
            sections[name] = (int(sh_offset), int(sh_size))
    return sections


def extract_text_section(cubin_bytes: bytes, entry: str) -> tuple[int, bytes]:
    """Return (file_offset, section_bytes) for .text.<entry> inside a CUDA ELF64 cubin."""
    sections = list_text_sections(cubin_bytes)
    target = f".text.{entry}"
    if target in sections:
        off, sz = sections[target]
        return off, cubin_bytes[off : off + sz]
    if sections:
        first_name = next(iter(sections))
        off, sz = sections[first_name]
        return off, cubin_bytes[off : off + sz]
    raise RuntimeError(f"No .text section found for entry {entry}")


def disassemble_cubin(cubin_path: Path) -> dict[str, Any]:
    """Run nvdisasm to produce a compact, token-efficient SASS digest."""
    if not shutil.which("nvdisasm"):
        return {"ok": False, "error": "nvdisasm not found in PATH"}
    try:
        nv = subprocess.run(
            ["nvdisasm", "-c", "-hex", str(cubin_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    if nv.returncode != 0:
        return {"ok": False, "error": nv.stderr.strip()}

    op_counts: Counter[str] = Counter()
    instructions: list[dict[str, Any]] = []
    insn_re = re.compile(
        r"/\*([0-9a-fA-F]+)\*/\s+([^;]+?)\s*;\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/"
    )
    hi_re = re.compile(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/")

    lines = nv.stdout.splitlines()
    i = 0
    while i < len(lines):
        m = insn_re.search(lines[i])
        if m:
            pc = int(m.group(1), 16)
            asm = " ".join(m.group(2).split())
            hi_hex = None
            if i + 1 < len(lines):
                mh = hi_re.search(lines[i + 1])
                if mh and not insn_re.search(lines[i + 1]):
                    hi_hex = mh.group(1)
                    i += 1
            toks = asm.split()
            op = toks[1] if (toks and toks[0].startswith("@")) else (toks[0] if toks else "UNKNOWN")
            op_family = op.split(".")[0]
            op_counts[op_family] += 1
            ctrl = decode_ampere_ctrl(int(hi_hex, 16)) if hi_hex else None
            regs = [int(r) for r in re.findall(r"\bR(\d+)\b", asm)]
            src_regs = regs[1:] if len(regs) > 2 else []
            bank_conflict = False
            if op_family in ("FFMA", "FMUL", "FADD", "HFMA2", "HMMA", "IMAD") and len(src_regs) >= 2:
                banks = [r % 4 for r in src_regs[:3]]
                if len(banks) != len(set(banks)):
                    bank_conflict = True
            instructions.append({
                "pc": f"0x{pc:04x}",
                "asm": asm,
                "op": op_family,
                "ctrl": ctrl,
                "bank_conflict_hint": bank_conflict,
            })
        i += 1

    stalls = [x["ctrl"]["stall"] for x in instructions if x.get("ctrl")]
    bank_conflicts = sum(1 for x in instructions if x.get("bank_conflict_hint"))
    reuse_count = sum(1 for x in instructions if x.get("ctrl") and x["ctrl"]["reuse_mask"] > 0)
    local_ops = sum(op_counts[k] for k in ("LDL", "STL"))

    return {
        "ok": True,
        "instruction_count": len(instructions),
        "op_mix": dict(op_counts.most_common(15)),
        "local_spill_ops": local_ops,
        "total_encoded_stalls": sum(stalls),
        "max_stall": max(stalls) if stalls else 0,
        "reuse_annotated_ops": reuse_count,
        "reg_bank_conflict_hints": bank_conflicts,
        "top_stalled_pcs": sorted(
            [x for x in instructions if x.get("ctrl") and x["ctrl"]["stall"] >= 4],
            key=lambda x: -x["ctrl"]["stall"],
        )[:10],
        "preview": instructions[:40],
    }


def profile_cubin(cubin_path: Path, entry: str | None = None) -> dict[str, Any]:
    """Profile an ELF64 .cubin: raw 23-bit Ampere control-word stats + optional nvdisasm digest."""
    raw = cubin_path.read_bytes()
    sections = list_text_sections(raw)
    if entry:
        target = entry if entry.startswith(".text.") else f".text.{entry}"
        sections = {k: v for k, v in sections.items() if k == target or entry in k}

    section_stats: dict[str, Any] = {}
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
            yield_hist[c["yield_bit"]] += 1
            if c["reuse_mask"] != 0:
                reuse_ops += 1
            if c["wr_bar"] is not None or c["rd_bar"] is not None or c["wait_mask"] != 0:
                barrier_ops += 1
        section_stats[sec_name] = {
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

    dis = disassemble_cubin(cubin_path) if shutil.which("nvdisasm") else {"ok": False, "skipped": "nvdisasm not found"}
    return {
        "ok": True,
        "cubin_path": str(cubin_path),
        "cubin_sha256": sha256_bytes(raw),
        "cubin_bytes": len(raw),
        "sections": section_stats,
        "nvdisasm": {k: v for k, v in dis.items() if k != "preview"} if isinstance(dis, dict) else dis,
        "preview": dis.get("preview", [])[:25] if isinstance(dis, dict) and dis.get("ok") else [],
    }


def patch_cubin_stall_inplace(
    cubin_bytes: bytes, entry: str, insn_index: int, new_stall: int
) -> tuple[bytes, dict[str, Any]]:
    """Surgically patch the 4-bit stall count of one 128-bit SM86 instruction in place.

    Preserves 100% of CUDA ELF headers, .nv.info, symbols, and relocations verbatim.
    """
    sec_off, sec_data = extract_text_section(cubin_bytes, entry)
    if len(sec_data) % 16 != 0:
        raise RuntimeError(f".text.{entry} size {len(sec_data)} is not a multiple of 16 bytes")
    n_insns = len(sec_data) // 16
    if not (0 <= insn_index < n_insns):
        raise ValueError(f"insn_index {insn_index} out of range 0..{n_insns - 1}")

    word_off = sec_off + insn_index * 16
    hi_off = word_off + 8
    hi_old = int.from_bytes(cubin_bytes[hi_off : hi_off + 8], "little")
    old_ctrl = decode_ampere_ctrl(hi_old)
    hi_new = encode_ampere_stall(hi_old, new_stall)
    new_ctrl = decode_ampere_ctrl(hi_new)

    out = bytearray(cubin_bytes)
    out[hi_off : hi_off + 8] = hi_new.to_bytes(8, "little")
    return bytes(out), {
        "entry": entry,
        "insn_index": insn_index,
        "pc": f"0x{insn_index * 16:04x}",
        "old_ctrl": old_ctrl,
        "new_ctrl": new_ctrl,
        "section_offset": sec_off,
        "patched_file_offset": hi_off,
    }


def resolve_cuassembler_bin() -> Path:
    return Path(os.environ.get("AASM_CUASSEMBLER_BIN", "/opt/CuAssembler/bin/cuasm.py"))


def qualify_sm86_sass(cubin_path: Path, entry: str) -> dict[str, Any]:
    """Run local SM86 SASS qualification suite:
    1) Optional CuAssembler cubin -> cuasm -> cubin round-trip (if installed).
    2) Surgical in-place .text ELF round-trip & live stall-field patch.
    """
    orig_bytes = cubin_path.read_bytes()
    orig_off, orig_text = extract_text_section(orig_bytes, entry)
    result: dict[str, Any] = {
        "target": "sm_86",
        "entry": entry,
        "orig_cubin_sha256": sha256_bytes(orig_bytes),
        "orig_text_offset": orig_off,
        "orig_text_bytes": len(orig_text),
        "orig_text_sha256": sha256_bytes(orig_text),
        "cuassembler": {"available": False, "roundtrip_ok": False, "text_byte_identical": False},
        "inplace_elf_patcher": {"available": True, "roundtrip_ok": False, "patch_verified": False},
    }

    # 1. Test CuAssembler (optional)
    cuasm_bin = resolve_cuassembler_bin()
    if cuasm_bin.exists():
        result["cuassembler"]["available"] = True
        cuasm_root = os.environ.get("AASM_CUASSEMBLER_DIR", str(cuasm_bin.parent.parent))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            c_in = td_p / "in.cubin"
            c_asm = td_p / "out.cuasm"
            c_out = td_p / "rebuilt.cubin"
            c_in.write_bytes(orig_bytes)
            env = dict(os.environ, PYTHONPATH=cuasm_root)
            p1 = subprocess.run(
                [sys.executable, "-W", "ignore", str(cuasm_bin), "--bin2asm", str(c_in), "-o", str(c_asm)],
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
            if p1.returncode == 0 and c_asm.exists():
                p2 = subprocess.run(
                    [sys.executable, "-W", "ignore", str(cuasm_bin), "--asm2bin", str(c_asm), "-o", str(c_out)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env=env,
                )
                if p2.returncode == 0 and c_out.exists():
                    rebuilt = c_out.read_bytes()
                    _, rebuilt_text = extract_text_section(rebuilt, entry)
                    result["cuassembler"]["roundtrip_ok"] = True
                    result["cuassembler"]["text_byte_identical"] = rebuilt_text == orig_text
                    result["cuassembler"]["rebuilt_text_sha256"] = sha256_bytes(rebuilt_text)
                else:
                    result["cuassembler"]["error"] = (p2.stderr or p2.stdout)[-500:]
            else:
                result["cuassembler"]["error"] = (p1.stderr or p1.stdout)[-500:]

    # 2. Test in-place ELF patcher round-trip + verifiable stall mutation
    try:
        hi0 = int.from_bytes(orig_text[8:16], "little")
        ctrl0 = decode_ampere_ctrl(hi0)
        noop_bytes, _ = patch_cubin_stall_inplace(orig_bytes, entry, 0, ctrl0["stall"])
        result["inplace_elf_patcher"]["roundtrip_ok"] = noop_bytes == orig_bytes

        new_stall = min(15, ctrl0["stall"] + 1) if ctrl0["stall"] < 15 else 14
        patched_bytes, patch_meta = patch_cubin_stall_inplace(orig_bytes, entry, 0, new_stall)
        with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
            tf.write(patched_bytes)
            tf.flush()
            dis = disassemble_cubin(Path(tf.name))
            ok_nv = dis.get("ok", False) and len(dis.get("preview", [])) > 0
            decoded_after = dis["preview"][0]["ctrl"]["stall"] if ok_nv and dis["preview"][0].get("ctrl") else None
            result["inplace_elf_patcher"]["patch_verified"] = bool(ok_nv and decoded_after == new_stall)
            result["inplace_elf_patcher"]["patch_meta"] = patch_meta
            result["inplace_elf_patcher"]["nvdisasm_stall_after"] = decoded_after
            result["patched_cubin_bytes_b64_sha256"] = sha256_bytes(patched_bytes)
    except Exception as exc:
        result["inplace_elf_patcher"]["error"] = str(exc)

    return result


def detect_cubin_arch(cubin_bytes: bytes) -> dict[str, Any]:
    """Detect target SM architecture from CUDA ELF64 e_flags."""
    if len(cubin_bytes) < 64 or cubin_bytes[:4] != b"\x7fELF" or cubin_bytes[4] != 2:
        raise ValueError("Input is not a valid 64-bit ELF cubin")
    e_machine = struct.unpack_from("<H", cubin_bytes, 18)[0]
    e_flags = struct.unpack_from("<I", cubin_bytes, 48)[0]
    sm_num = e_flags & 0xFF
    if sm_num == 0:
        return {
            "e_machine": e_machine,
            "e_flags": f"0x{e_flags:08x}",
            "sm_num": None,
            "arch": "unknown",
            "ctrl_word_patchable": True,
        }
    return {
        "e_machine": e_machine,
        "e_flags": f"0x{e_flags:08x}",
        "sm_num": sm_num,
        "arch": f"sm_{sm_num}",
        "ctrl_word_patchable": sm_num in {75, 80, 86, 87, 89},
    }


def _parse_float(raw: str) -> float | None:
    s = raw.strip().replace(",", "").replace("%", "")
    if not s or s.lower() in {"n/a", "nan", "inf", "-inf"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_ncu_csv(csv_text: str) -> dict[str, Any]:
    """Parse `ncu --csv` output into compact per-kernel roofline, memory, and stall summaries."""
    lines = csv_text.splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('"ID",') or stripped.startswith("ID,"):
            header_idx = idx
            break
    if header_idx is None:
        return {"ok": False, "error": "No CSV header found in ncu output", "kernels": []}

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    by_kernel: dict[tuple[str, str], dict[str, Any]] = {}
    for row in reader:
        kid = str(row.get("ID") or "0").strip()
        kname = str(row.get("Kernel Name") or "unknown").strip()
        mname = str(row.get("Metric Name") or "").strip()
        mval = _parse_float(str(row.get("Metric Value") or ""))
        munit = str(row.get("Metric Unit") or "").strip()
        if not mname or mval is None:
            continue
        key = (kid, kname)
        entry = by_kernel.setdefault(
            key,
            {
                "id": kid,
                "kernel_name": kname,
                "block_size": str(row.get("Block Size") or "").strip() or None,
                "grid_size": str(row.get("Grid Size") or "").strip() or None,
                "metrics": {},
            },
        )
        entry["metrics"][mname] = {"value": round(mval, 4), "unit": munit}

    kernels: list[dict[str, Any]] = []
    for entry in by_kernel.values():
        m = entry["metrics"]

        def _val(name: str) -> float | None:
            item = m.get(name)
            return float(item["value"]) if item is not None else None

        stalls = {
            "long_scoreboard_pct": _val("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
            "short_scoreboard_pct": _val("smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"),
            "barrier_pct": _val("smsp__warp_issue_stalled_barrier_per_warp_active.pct"),
            "math_pipe_throttle_pct": _val("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"),
            "wait_pct": _val("smsp__warp_issue_stalled_wait_per_warp_active.pct"),
            "mio_throttle_pct": _val("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"),
        }
        non_null_stalls = {k: v for k, v in stalls.items() if v is not None}
        top_stall = max(non_null_stalls.items(), key=lambda kv: kv[1])[0] if non_null_stalls else None

        compute_sol = _val("sm__throughput.avg.pct_of_peak_sustained_elapsed")
        dram_sol = _val("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed")
        if compute_sol is not None and dram_sol is not None:
            bound = "compute-bound" if compute_sol >= dram_sol else "memory-bound"
        else:
            bound = "unknown"

        kernels.append({
            "id": entry["id"],
            "kernel_name": entry["kernel_name"],
            "grid_size": entry["grid_size"],
            "block_size": entry["block_size"],
            "roofline": {
                "compute_sol_pct": compute_sol,
                "dram_sol_pct": dram_sol,
                "tensor_pipe_pct": _val("smsp__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active"),
                "bound": bound,
            },
            "memory": {
                "l2_hit_rate_pct": _val("lts__t_sector_hit_rate.pct"),
                "l1_hit_rate_pct": _val("l1tex__t_sector_hit_rate.pct"),
            },
            "occupancy_achieved_pct": _val("sm__warps_active.avg.pct_of_peak_sustained_active"),
            "stalls": stalls,
            "top_stall_reason": top_stall,
            "raw_metrics": m,
        })

    return {
        "ok": len(kernels) > 0,
        "kernel_count": len(kernels),
        "kernels": kernels,
    }


def profile_with_ncu(
    cmd: list[str],
    *,
    kernel_name: str | None = None,
    metrics: tuple[str, ...] = NCU_DEFAULT_METRICS,
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Run NVIDIA Nsight Compute (`ncu --csv`) on a target command with graceful permission fallback."""
    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        return {
            "ok": False,
            "available": False,
            "permission_denied": False,
            "fallback_tier": "tier0_counter_independent",
            "error": "ncu (NVIDIA Nsight Compute CLI) not found in PATH.",
        }

    ncu_cmd = [
        ncu_bin,
        "--csv",
        "--target-processes",
        "all",
        "--launch-count",
        "1",
        "--metrics",
        ",".join(metrics),
    ]
    if kernel_name:
        ncu_cmd.extend(["--kernel-name", kernel_name])
    ncu_cmd.extend(cmd)

    try:
        proc = subprocess.run(ncu_cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "available": True,
            "permission_denied": False,
            "fallback_tier": "tier0_counter_independent",
            "error": f"ncu timed out after {timeout}s",
        }
    except OSError as exc:
        return {
            "ok": False,
            "available": False,
            "permission_denied": False,
            "fallback_tier": "tier0_counter_independent",
            "error": str(exc),
        }

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "ERR_NVGPUCTRPERM" in combined or "permission" in combined.lower() and "performance counter" in combined.lower():
        return {
            "ok": False,
            "available": True,
            "permission_denied": True,
            "fallback_tier": "tier0_counter_independent",
            "error": "ERR_NVGPUCTRPERM: GPU performance counters are restricted on this host/container.",
            "remediation": (
                "Run with CAP_SYS_ADMIN / root or set kernel module option "
                "NVreg_RestrictProfilingToAdminUsers=0; otherwise use Tier-0 profiling "
                "(aasm sass-profile + %clock64 + occupancy_report)."
            ),
            "stderr_tail": combined.strip()[-400:],
        }

    parsed = parse_ncu_csv(proc.stdout or "")
    parsed["available"] = True
    parsed["permission_denied"] = False
    parsed["returncode"] = proc.returncode
    parsed["telemetry_tier"] = "tier1_ncu_hardware_counters" if parsed.get("ok") else "tier0_counter_independent"
    if not parsed.get("ok"):
        parsed["stderr_tail"] = combined.strip()[-500:]
    return parsed
