"""Direct raw ELF64 .cubin arch detector, 21-bit Ampere/Ada control-code decoder & HMMA/IMMA scheduler."""

from __future__ import annotations

import re
import struct
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any


AMPERE_ADA_SMS: frozenset[int] = frozenset({75, 80, 86, 87, 89})


def detect_cubin_arch(cubin_bytes: bytes) -> dict[str, Any]:
    """Inspect ELF64 header (e_ident[8], e_machine, e_flags) to identify target CUDA SM architecture.

    Handles both:
      - CUDA ELF ABI <= 7 (SM 70..90): sm_num = e_flags & 0xFF; arch-specific 'a' = bool(e_flags & 0x800).
      - CUDA ELF ABI >= 8 (Blackwell SM 100/120+): sm_num = (e_flags >> 8) & 0xFF; 'a' = bool(e_flags & 0x08).

    Ampere (SM80/SM86) and Ada Lovelace (SM89) share the verified 21-bit control-word layout
    at bits [41:61] of hi64. Hopper (SM90) and Blackwell (SM100/SM120) are flagged so binary
    schedule patching never corrupts an unverified control-word layout.
    """
    if len(cubin_bytes) < 64 or cubin_bytes[:4] != b"\x7fELF" or cubin_bytes[4] != 2:
        raise ValueError("Input is not a valid 64-bit ELF cubin")
    abi_version = int(cubin_bytes[8])
    e_machine = struct.unpack_from("<H", cubin_bytes, 18)[0]
    e_flags = struct.unpack_from("<I", cubin_bytes, 48)[0]
    if abi_version >= 8:
        sm_num = (e_flags >> 8) & 0xFF
        is_accel = bool(e_flags & 0x08)
    else:
        sm_num = e_flags & 0xFF
        is_accel = bool(e_flags & 0x800)
    if sm_num == 0:
        return {
            "e_machine": e_machine,
            "abi_version": abi_version,
            "e_flags": f"0x{e_flags:08x}",
            "sm_num": None,
            "arch": "unknown",
            "arch_accel": "unknown",
            "ctrl_word_format": "unknown",
            "ctrl_word_patchable": False,
        }
    is_ampere_ada = sm_num in AMPERE_ADA_SMS
    arch = f"sm_{sm_num}"
    arch_accel = f"{arch}a" if is_accel else arch
    return {
        "e_machine": e_machine,
        "abi_version": abi_version,
        "e_flags": f"0x{e_flags:08x}",
        "sm_num": sm_num,
        "arch": arch,
        "arch_accel": arch_accel,
        "ctrl_word_format": "ampere_ada_23bit" if is_ampere_ada else f"sm_{sm_num}_extended",
        "ctrl_word_patchable": is_ampere_ada,
    }


def decode_ampere_ctrl(hi64: int) -> dict[str, int]:
    """Decode Ampere/Ada (SM80/SM86/SM89) 21-bit scheduling control word from hi64 of a 128-bit SASS word."""
    return {
        "stall": (hi64 >> 41) & 0xF,
        "yield": (hi64 >> 45) & 0x1,
        "wr_bar": (hi64 >> 46) & 0x7,
        "rd_bar": (hi64 >> 49) & 0x7,
        "wait": (hi64 >> 52) & 0x3F,
        "reuse": (hi64 >> 58) & 0xF,
    }


def encode_ampere_ctrl(
    hi64: int,
    *,
    stall: int | None = None,
    yld: int | None = None,
    reuse: int | None = None,
) -> int:
    """Safely update scheduling control fields in hi64 without altering opcode, operands, or barriers."""
    out = hi64
    if stall is not None:
        if not (0 <= stall <= 15):
            raise ValueError(f"stall {stall} out of range 0..15")
        out = (out & ~(0xF << 41)) | ((stall & 0xF) << 41)
    if yld is not None:
        out = (out & ~(0x1 << 45)) | ((yld & 0x1) << 45)
    if reuse is not None:
        out = (out & ~(0xF << 58)) | ((reuse & 0xF) << 58)
    return out


def parse_cubin_text_sections(cubin_bytes: bytes) -> dict[str, tuple[int, int]]:
    """Zero-dependency ELF64 parser returning {section_name: (file_offset, section_size)} for .text.* sections."""
    detect_cubin_arch(cubin_bytes)
    e_shoff = struct.unpack_from("<Q", cubin_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin_bytes, 58)
    if e_shentsize < 64 or e_shstrndx >= e_shnum or e_shoff + e_shentsize * e_shnum > len(cubin_bytes):
        raise ValueError("invalid ELF section table")
    str_sh_off = e_shoff + e_shstrndx * e_shentsize
    shstr_off, shstr_sz = struct.unpack_from("<QQ", cubin_bytes, str_sh_off + 24)
    if shstr_off + shstr_sz > len(cubin_bytes):
        raise ValueError("invalid ELF string table")
    shstr = cubin_bytes[shstr_off : shstr_off + shstr_sz]
    sections: dict[str, tuple[int, int]] = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", cubin_bytes, off)[0]
        sh_offset, sh_size = struct.unpack_from("<QQ", cubin_bytes, off + 24)
        end = shstr.find(b"\x00", sh_name)
        if end < 0:
            raise ValueError("invalid ELF section name")
        name = shstr[sh_name:end].decode("utf-8", errors="ignore")
        if name.startswith(".text."):
            if sh_offset + sh_size > len(cubin_bytes):
                raise ValueError("invalid ELF text section")
            sections[name] = (int(sh_offset), int(sh_size))
    return sections


def disassemble_cubin_kernels(cubin_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Disassemble all kernel sections in a cubin via `nvdisasm -c -hex`."""
    p = subprocess.run(["nvdisasm", "-c", "-hex", str(cubin_path)], capture_output=True, text=True, check=True)
    sec_re = re.compile(r"\.section\s+(\.text\.[^\s,]+)")
    insn_re = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+([^;]+?)\s*;\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/")
    hi_re = re.compile(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/")

    kernels: dict[str, list[dict[str, Any]]] = {}
    cur_sec: str | None = None
    lines = p.stdout.splitlines()
    i = 0
    while i < len(lines):
        ms = sec_re.search(lines[i])
        if ms:
            cur_sec = ms.group(1)
            kernels.setdefault(cur_sec, [])
            i += 1
            continue
        m = insn_re.search(lines[i])
        if m and cur_sec is not None:
            pc = int(m.group(1), 16)
            asm = " ".join(m.group(2).split())
            lo = int(m.group(3), 16)
            hi = 0
            if i + 1 < len(lines):
                mh = hi_re.search(lines[i + 1])
                if mh and not insn_re.search(lines[i + 1]):
                    hi = int(mh.group(1), 16)
                    i += 1
            toks = asm.split()
            op = toks[1] if (toks and toks[0].startswith("@")) else (toks[0] if toks else "UNK")
            op_fam = op.split(".")[0]
            operands = asm.split(op, 1)[1].strip().split(",")
            regs = [int(m[1]) if (m := re.fullmatch(r"R(\d+)(?:\.reuse)?", arg.strip())) else None
                    for arg in operands]
            kernels[cur_sec].append({
                "pc": pc, "idx": pc // 16, "asm": asm, "op": op, "fam": op_fam,
                "lo": lo, "hi": hi, "ctrl": decode_ampere_ctrl(hi), "regs": regs,
            })
        i += 1
    return kernels


def summarize_hmma_sass(kernels: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Summarize matrix instructions, LDSM/LDGSTS counts, stalls, yields, reuse bits, and spills per kernel."""
    summary: dict[str, Any] = {}
    for sec, insns in kernels.items():
        c = Counter(x["fam"] for x in insns)
        hmma = [x for x in insns if x["fam"] == "HMMA"]
        imma = [x for x in insns if x["fam"] == "IMMA"]
        summary[sec] = {
            "imma": len(imma),
            "imma_stalls": dict(sorted(Counter(x["ctrl"]["stall"] for x in imma).items())),
            "imma_yields": dict(sorted(Counter(x["ctrl"]["yield"] for x in imma).items())),
            "imma_reuse": sum(1 for x in imma if x["ctrl"]["reuse"] != 0),
            "hgmma": c["HGMMA"],
            "utchmma": c["UTCHMMA"],
            "utcqmma": c["UTCQMMA"],
            "depbar": c["DEPBAR"],
            "bar": c["BAR"],
            "total_insns": len(insns),
            "hmma": len(hmma),
            "ldsm": c["LDSM"],
            "ldgsts": c["LDGSTS"],
            "spills": c["LDL"] + c["STL"],
            "hmma_stalls": dict(sorted(Counter(x["ctrl"]["stall"] for x in hmma).items())),
            "hmma_yields": dict(sorted(Counter(x["ctrl"]["yield"] for x in hmma).items())),
            "hmma_reuse": sum(1 for x in hmma if x["ctrl"]["reuse"] != 0),
        }
    return summary


def patch_cubin_hmma_schedule(
    orig_bytes: bytes,
    sections: dict[str, tuple[int, int]],
    kernels: dict[str, list[dict[str, Any]]],
    policy: str,
    target_substrs: tuple[str, ...] = ("gemm", "flash_attn", "moe_", "gdn_", "qsa_", "hc_", "pf_"),
    force_unverified_arch: bool = False,
) -> tuple[bytes, int]:
    """Patch Ampere/Ada 21-bit scheduling control words in-place inside ELF .text.* sections."""
    arch_info = detect_cubin_arch(orig_bytes)
    if arch_info["sm_num"] is None:
        raise ValueError("Unknown SM architecture cannot be patched")
    if not arch_info["ctrl_word_patchable"] and not force_unverified_arch:
        raise ValueError(
            f"Refusing to apply Ampere/Ada 21-bit control-word patch to {arch_info['arch']} cubin "
            f"(format={arch_info['ctrl_word_format']}); verify encoding via nvdisasm first or pass force_unverified_arch=True."
        )
    out = bytearray(orig_bytes)
    n_patched = 0
    for sec, (sec_off, sec_sz) in sections.items():
        if not any(sub in sec for sub in target_substrs):
            continue
        insns = kernels.get(sec, [])
        for k, ins in enumerate(insns):
            if sec_off < 0 or sec_off + sec_sz > len(out) or ins["idx"] < 0:
                raise ValueError("invalid SASS section or instruction offset")
            if ins["idx"] * 16 + 16 > sec_sz:
                continue
            hi_off = sec_off + ins["idx"] * 16 + 8
            hi_cur = int.from_bytes(out[hi_off : hi_off + 8], "little")
            ctrl = decode_ampere_ctrl(hi_cur)
            hi_new = hi_cur

            if ins["fam"] not in ("HMMA", "IMMA"):
                continue
            pair = (k + 1 < len(insns) and insns[k + 1]["fam"] in ("HMMA", "IMMA")
                    and insns[k + 1]["idx"] == ins["idx"] + 1)
            if policy == "hmma_noyield":
                if ctrl["yield"] == 0:
                    hi_new = encode_ampere_ctrl(hi_cur, yld=1)
            elif policy == "hmma_yield":
                if ctrl["yield"] == 1:
                    hi_new = encode_ampere_ctrl(hi_cur, yld=0)
            elif policy.startswith("hmma_pair_stall_"):
                st = int(policy.split("_")[-1])
                if pair:
                    # Conservatively model four-register ranges including A, B and C.
                    regs, following = ins["regs"], insns[k + 1]["regs"]
                    if (len(regs) >= 3 and len(following) >= 3
                            and regs[0] is not None and all(r is not None and abs(regs[0] - r) >= 4 for r in following)
                            and ctrl["wr_bar"] == ctrl["rd_bar"] == 7 and not ctrl["wait"]):
                        hi_new = encode_ampere_ctrl(hi_cur, stall=st, yld=1)
            elif policy == "hmma_reuse_rb" and pair:
                following = insns[k + 1]
                regs, nxt = ins["regs"], following["regs"]
                if (any(i.get("asm", "").lstrip().startswith("@") for i in (ins, following))
                        or min(len(regs), len(nxt)) < 3 or any(type(r) is not int for r in regs[:3] + nxt[:3])
                        or any(abs(regs[0] - src) < 4 for src in regs[1:3])):
                    continue
                reuse = ctrl["reuse"]
                for pos in (1, 2):
                    if regs[pos] == nxt[pos]:
                        reuse |= 1 << (pos - 1)
                hi_new = encode_ampere_ctrl(hi_cur, reuse=reuse)

            if hi_new != hi_cur:
                out[hi_off : hi_off + 8] = hi_new.to_bytes(8, "little")
                n_patched += 1

    return bytes(out), n_patched


def profile_cubin_local(cubin_path: Path | str) -> dict[str, Any]:
    """Use the CLI's existing profiler without importing the CLI during package import."""
    from ..cli import profile_cubin_local as profile

    return profile(cubin_path)
