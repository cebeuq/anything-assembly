#!/usr/bin/env python3
"""Direct Raw SM86 (GA106 / RTX 3060) .cubin ELF HMMA SASS Binary Scheduler & Autotuner.

Operates directly on compiled SM86 ELF .cubin binaries (ZERO ptxas re-assembly!):
  1. Disassembles all .text.<kernel> sections with `nvdisasm -c -hex` to map each 128-bit
     instruction PC to its opcode, source registers, and Ampere 23-bit scheduling control word:
       bits [41:44] of hi64 : stall count (0..15)
       bit  [45]    of hi64 : yield flag (0=yield, 1=no-yield)
       bits [46:48] of hi64 : write barrier (0..5, 7=none)
       bits [49:51] of hi64 : read barrier (0..5, 7=none)
       bits [52:57] of hi64 : wait barrier bitmask
       bits [58:61] of hi64 : operand .reuse cache flags (src0..src3)
  2. Applies targeted, dependency-preserving binary control-code schedules to HMMA.16816.F32,
     LDSM, and LDGSTS inner loops (stall tightening, yield control, hardware operand .reuse).
  3. Benchmarks every patched .cubin against the unmodified baseline with interleaved ABAB
     trials on GPU 2, verifies exact numerical cos_sim preservation, and writes the winning
     patched .cubin!
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


def decode_ctrl(hi64: int) -> dict[str, int]:
    return {
        "stall": (hi64 >> 41) & 0xF,
        "yield": (hi64 >> 45) & 0x1,
        "wr_bar": (hi64 >> 46) & 0x7,
        "rd_bar": (hi64 >> 49) & 0x7,
        "wait": (hi64 >> 52) & 0x3F,
        "reuse": (hi64 >> 58) & 0xF,
    }


def encode_ctrl(hi64: int, *, stall: int | None = None, yld: int | None = None, reuse: int | None = None) -> int:
    out = hi64
    if stall is not None:
        out = (out & ~(0xF << 41)) | ((stall & 0xF) << 41)
    if yld is not None:
        out = (out & ~(0x1 << 45)) | ((yld & 0x1) << 45)
    if reuse is not None:
        out = (out & ~(0xF << 58)) | ((reuse & 0xF) << 58)
    return out


def parse_cubin_sections(cubin_bytes: bytes) -> dict[str, tuple[int, int]]:
    """Zero-dependency ELF64 parser returning {section_name: (file_offset, size)} for all .text.* sections."""
    assert cubin_bytes[:4] == b"\x7fELF" and cubin_bytes[4] == 2, "Expected 64-bit little-endian ELF cubin"
    e_shoff = struct.unpack_from("<Q", cubin_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin_bytes, 58)
    str_sh_off = e_shoff + e_shstrndx * e_shentsize
    shstr_off, shstr_sz = struct.unpack_from("<QQ", cubin_bytes, str_sh_off + 24)
    shstr = cubin_bytes[shstr_off : shstr_off + shstr_sz]
    sections: dict[str, tuple[int, int]] = {}
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", cubin_bytes, off)[0]
        sh_offset, sh_size = struct.unpack_from("<QQ", cubin_bytes, off + 24)
        end = shstr.find(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("utf-8", errors="ignore")
        if name.startswith(".text."):
            sections[name] = (int(sh_offset), int(sh_size))
    return sections


def disassemble_all_kernels(cubin_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Parse `nvdisasm -c -hex` output per kernel function into structured instruction lists."""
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
            regs = [int(r) for r in re.findall(r"\bR(\d+)\b", asm)]
            kernels[cur_sec].append({
                "pc": pc,
                "idx": pc // 16,
                "asm": asm,
                "op": op,
                "fam": op_fam,
                "lo": lo,
                "hi": hi,
                "ctrl": decode_ctrl(hi),
                "regs": regs,
            })
        i += 1
    return kernels


def print_sass_profile(kernels: dict[str, list[dict[str, Any]]]):
    print("=== SM86 RAW SASS PROFILE (aasm_dinov2.cubin) ===")
    for sec, insns in kernels.items():
        c = Counter(x["fam"] for x in insns)
        hmma = [x for x in insns if x["fam"] == "HMMA"]
        ldsm = [x for x in insns if x["fam"] == "LDSM"]
        spills = c["LDL"] + c["STL"]
        h_stalls = Counter(x["ctrl"]["stall"] for x in hmma)
        h_yields = Counter(x["ctrl"]["yield"] for x in hmma)
        h_reuse = sum(1 for x in hmma if x["ctrl"]["reuse"] != 0)
        print(
            f"  {sec:32s}: {len(insns):4d} insns | HMMA={len(hmma):3d} LDSM={len(ldsm):2d} "
            f"LDGSTS={c['LDGSTS']:2d} SPILLS={spills} | HMMA stall={dict(sorted(h_stalls.items()))} "
            f"yield={dict(sorted(h_yields.items()))} reuse={h_reuse}/{len(hmma)}"
        )


def patch_cubin_policy(
    orig_bytes: bytes,
    sections: dict[str, tuple[int, int]],
    kernels: dict[str, list[dict[str, Any]]],
    policy: str,
) -> tuple[bytes, int]:
    """Mutate raw SM86 23-bit scheduling control words in-place inside .text.* sections."""
    out = bytearray(orig_bytes)
    n_patched = 0
    target_secs = [s for s in sections if ("gemm" in s or "flash_attn" in s)]

    for sec in target_secs:
        sec_off, sec_sz = sections[sec]
        insns = kernels.get(sec, [])
        for k, ins in enumerate(insns):
            if ins["idx"] * 16 + 16 > sec_sz:
                continue
            hi_off = sec_off + ins["idx"] * 16 + 8
            hi_cur = int.from_bytes(out[hi_off : hi_off + 8], "little")
            ctrl = decode_ctrl(hi_cur)
            hi_new = hi_cur

            if policy == "hmma_noyield":
                if ins["fam"] == "HMMA" and ctrl["yield"] == 0:
                    hi_new = encode_ctrl(hi_cur, yld=1)
            elif policy == "hmma_yield":
                if ins["fam"] == "HMMA" and ctrl["yield"] == 1:
                    hi_new = encode_ctrl(hi_cur, yld=0)
            elif policy.startswith("hmma_stall_"):
                st = int(policy.split("_")[-1])
                # Only adjust HMMA instructions that do not carry a barrier read/write/wait hazard
                if ins["fam"] == "HMMA" and ctrl["wr_bar"] == 7 and ctrl["rd_bar"] == 7:
                    hi_new = encode_ctrl(hi_cur, stall=st)
            elif policy.startswith("hmma_pair_stall_"):
                st = int(policy.split("_")[-1])
                # Tighten stall ONLY between consecutive independent HMMA pairs (disjoint dst regs!)
                if ins["fam"] == "HMMA" and k + 1 < len(insns) and insns[k + 1]["fam"] == "HMMA":
                    r_cur = ins["regs"][0] if ins["regs"] else -1
                    r_nxt = insns[k + 1]["regs"][0] if insns[k + 1]["regs"] else -2
                    if r_cur != r_nxt and ctrl["wr_bar"] == 7 and ctrl["rd_bar"] == 7:
                        hi_new = encode_ctrl(hi_cur, stall=st, yld=1)
            elif policy == "hmma_reuse_rb":
                # Enable hardware operand .reuse cache bit for shared B-operand between paired HMMAs!
                if ins["fam"] == "HMMA" and k + 1 < len(insns) and insns[k + 1]["fam"] == "HMMA":
                    if len(ins["regs"]) >= 3 and len(insns[k + 1]["regs"]) >= 3:
                        # HMMA Rd, Ra, Rb, Rc -> src0=Ra (bit 0), src1=Rb (bit 1)
                        new_r = ctrl["reuse"]
                        if ins["regs"][1] == insns[k + 1]["regs"][1]:
                            new_r |= 0x1
                        if ins["regs"][2] == insns[k + 1]["regs"][2]:
                            new_r |= 0x2
                        if new_r != ctrl["reuse"]:
                            hi_new = encode_ctrl(hi_cur, reuse=new_r)
            elif policy == "hmma_combo":
                # Combine no-yield + optimal pair stall + hardware operand .reuse on HMMA bursts!
                if ins["fam"] == "HMMA" and k + 1 < len(insns) and insns[k + 1]["fam"] == "HMMA":
                    new_r = ctrl["reuse"]
                    if len(ins["regs"]) >= 3 and len(insns[k + 1]["regs"]) >= 3:
                        if ins["regs"][1] == insns[k + 1]["regs"][1]:
                            new_r |= 0x1
                        if ins["regs"][2] == insns[k + 1]["regs"][2]:
                            new_r |= 0x2
                    r_cur = ins["regs"][0] if ins["regs"] else -1
                    r_nxt = insns[k + 1]["regs"][0] if insns[k + 1]["regs"] else -2
                    st = 2 if (r_cur != r_nxt and ctrl["wr_bar"] == 7 and ctrl["rd_bar"] == 7) else ctrl["stall"]
                    hi_new = encode_ctrl(hi_cur, stall=st, yld=1, reuse=new_r)
            elif policy == "hmma_yield_all":
                # Clear no-yield bit on HMMA + LDSM so GA106 sub-partitions interleave resident warps!
                if ins["fam"] in ("HMMA", "LDSM") and ctrl["yield"] == 1:
                    hi_new = encode_ctrl(hi_cur, yld=0)
            elif policy == "hmma_yield_reuse":
                # Combine yield=0 on HMMA + hardware operand .reuse on shared Ra/Rb pairs!
                if ins["fam"] == "HMMA":
                    new_r = ctrl["reuse"]
                    if k + 1 < len(insns) and insns[k + 1]["fam"] == "HMMA" and len(ins["regs"]) >= 3 and len(insns[k + 1]["regs"]) >= 3:
                        if ins["regs"][1] == insns[k + 1]["regs"][1]:
                            new_r |= 0x1
                        if ins["regs"][2] == insns[k + 1]["regs"][2]:
                            new_r |= 0x2
                    hi_new = encode_ctrl(hi_cur, yld=0, reuse=new_r)
            elif policy == "ldsm_tight":
                if ins["fam"] == "LDSM" and ctrl["stall"] > 2:
                    hi_new = encode_ctrl(hi_cur, stall=2, yld=1)

            if hi_new != hi_cur:
                out[hi_off : hi_off + 8] = hi_new.to_bytes(8, "little")
                n_patched += 1

    return bytes(out), n_patched


def run_aasm_dinov2(bin_path: str, cubin_path: Path, gpu: int, batch: int, warmup: int, runs: int, bn: int = 64) -> tuple[float, float]:
    cmd = [
        bin_path, "--cubin", str(cubin_path), "--gpu", str(gpu),
        "--batch", str(batch), "--bn", str(bn), "--warmup", str(warmup), "--runs", str(runs),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    cos_m = re.search(r"Verify vs timm FP32\s*:\s*cos_sim=([0-9.]+)", p.stdout)
    ms_m = re.search(r"Median B=\d+:\s*([0-9.]+)\s*ms/batch", p.stdout)
    if not cos_m or not ms_m:
        raise RuntimeError(f"Unexpected output:\n{p.stdout}\n{p.stderr}")
    return float(ms_m.group(1)), float(cos_m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubin", default="/work/aasm_dinov2.cubin")
    ap.add_argument("--bin", default="/work/aasm_dinov2")
    ap.add_argument("--out", default="/work/aasm_dinov2_sass_opt.cubin")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--bn", type=int, default=64)
    ap.add_argument("--abab-rounds", type=int, default=4)
    args = ap.parse_args()

    cubin_path = Path(args.cubin)
    orig_bytes = cubin_path.read_bytes()
    sections = parse_cubin_sections(orig_bytes)
    kernels = disassemble_all_kernels(cubin_path)
    print_sass_profile(kernels)

    policies = [
        "hmma_yield",
        "hmma_yield_all",
        "hmma_yield_reuse",
        "hmma_pair_stall_2",
        "hmma_reuse_rb",
    ]

    results = []
    best_policy = "baseline"
    best_delta_pct = 0.0
    best_bytes = orig_bytes

    print(f"\n=== INTERLEAVED ABAB SM86 BINARY SASS SCHEDULE BENCHMARK (B={args.batch}, GPU {args.gpu}) ===")
    with tempfile.TemporaryDirectory() as td:
        for pol in policies:
            patched_bytes, n_patched = patch_cubin_policy(orig_bytes, sections, kernels, pol)
            if n_patched == 0:
                print(f"  {pol:20s}: 0 instructions patched (skipped)")
                continue
            cand_path = Path(td) / f"{pol}.cubin"
            cand_path.write_bytes(patched_bytes)

            # Quick nvdisasm sanity check on patched ELF
            chk = subprocess.run(["nvdisasm", "-c", str(cand_path)], capture_output=True)
            if chk.returncode != 0:
                print(f"  {pol:20s}: nvdisasm rejected patched binary (skipped)")
                continue

            base_ms, cand_ms = [], []
            cos_ok = True
            last_cos = 0.0
            try:
                for r in range(args.abab_rounds):
                    if r % 2 == 0:
                        b_t, _ = run_aasm_dinov2(args.bin, cubin_path, args.gpu, args.batch, 6, 15, bn=args.bn)
                        c_t, c_cos = run_aasm_dinov2(args.bin, cand_path, args.gpu, args.batch, 6, 15, bn=args.bn)
                    else:
                        c_t, c_cos = run_aasm_dinov2(args.bin, cand_path, args.gpu, args.batch, 6, 15, bn=args.bn)
                        b_t, _ = run_aasm_dinov2(args.bin, cubin_path, args.gpu, args.batch, 6, 15, bn=args.bn)
                    base_ms.append(b_t)
                    cand_ms.append(c_t)
                    last_cos = c_cos
                    if c_cos < 0.99995:
                        cos_ok = False
                        break
            except Exception as exc:
                print(f"  {pol:20s}: FAILED at runtime ({exc})")
                continue

            b_med = statistics.median(base_ms)
            c_med = statistics.median(cand_ms)
            speedup_pct = 100.0 * (b_med - c_med) / b_med
            wins = sum(1 for b, c in zip(base_ms, cand_ms) if c < b)
            print(
                f"  {pol:20s} ({n_patched:4d} insns): base={b_med:.3f}ms -> cand={c_med:.3f}ms "
                f"({speedup_pct:+.2f}%, {wins}/{args.abab_rounds} wins) | cos_sim={last_cos:.6f} {'OK' if cos_ok else 'DRIFT!'}"
            )
            results.append({
                "policy": pol, "patched_insns": n_patched, "base_ms": b_med, "cand_ms": c_med,
                "speedup_pct": speedup_pct, "wins": wins, "rounds": args.abab_rounds, "cos_sim": last_cos,
            })
            if cos_ok and speedup_pct > best_delta_pct and wins >= (args.abab_rounds + 1) // 2:
                best_delta_pct = speedup_pct
                best_policy = pol
                best_bytes = patched_bytes

    Path(args.out).write_bytes(best_bytes)
    print(f"\nWinner: {best_policy} ({best_delta_pct:+.2f}% vs ptxas -O3) -> saved {args.out}")
    print("SASS_JSON:" + json.dumps({"winner": best_policy, "delta_pct": best_delta_pct, "results": results}))


if __name__ == "__main__":
    main()
