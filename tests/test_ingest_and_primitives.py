"""Tests for neural network roofline ingest planner and SM86 PTX/SASS primitives."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from anything_assembly import ingest
from anything_assembly.primitives import (
    EXP_BASE,
    decode_ampere_ctrl,
    detect_cubin_arch,
    encode_ampere_ctrl,
    parse_cubin_text_sections,
    patch_cubin_hmma_schedule,
    verify_0x6400_q8_unpack,
    verify_12bit_bf16_theorem_stdlib,
    verify_arch_kernels,
)
from anything_assembly.primitives.ptx_mma import PtxMmaBuilder
from anything_assembly.primitives.sass_hmma import summarize_hmma_sass
from anything_assembly.primitives.vit_mma import generate_dinov2_ptx
from anything_assembly.worker.sass_tools import occupancy_report, parse_ncu_csv


def build_synthetic_cubin(sections: list[tuple[str, bytes]], *, sm: int = 86) -> bytes:
    """Construct a valid minimal little-endian ELF64 binary with the requested sections."""
    shstr = bytearray(b"\x00")
    name_offsets: list[int] = [0]
    for sec_name, _ in sections:
        name_offsets.append(len(shstr))
        shstr.extend(sec_name.encode("utf-8") + b"\x00")
    shstrtab_name_off = len(shstr)
    shstr.extend(b".shstrtab\x00")

    payload = bytearray(64)
    sec_meta: list[tuple[int, int, int]] = [(0, 0, 0)]

    for idx, (_, data) in enumerate(sections, start=1):
        while len(payload) % 16 != 0:
            payload.append(0)
        off = len(payload)
        payload.extend(data)
        sec_meta.append((name_offsets[idx], off, len(data)))

    while len(payload) % 16 != 0:
        payload.append(0)
    shstr_off = len(payload)
    payload.extend(shstr)
    sec_meta.append((shstrtab_name_off, shstr_off, len(shstr)))

    while len(payload) % 8 != 0:
        payload.append(0)
    e_shoff = len(payload)
    e_shentsize = 64
    e_shnum = len(sec_meta)
    e_shstrndx = e_shnum - 1

    for sh_name, sh_offset, sh_size in sec_meta:
        sh = bytearray(e_shentsize)
        struct.pack_into("<I", sh, 0, sh_name)
        struct.pack_into("<QQ", sh, 24, sh_offset, sh_size)
        payload.extend(sh)

    payload[0:4] = b"\x7fELF"
    payload[4] = 2  # ELFCLASS64
    payload[5] = 1  # ELFDATA2LSB
    payload[6] = 1  # EV_CURRENT
    struct.pack_into("<Q", payload, 40, e_shoff)
    struct.pack_into("<I", payload, 48, sm & 0xFF)  # e_flags SM number
    struct.pack_into("<HHH", payload, 58, e_shentsize, e_shnum, e_shstrndx)
    return bytes(payload)


def _pack_sass_word(lo64: int, hi64: int) -> bytes:
    return struct.pack("<QQ", lo64, hi64)


def _make_hi64(
    *,
    opcode_bits: int = 0x00000123456789AB,
    stall: int = 0,
    yld: int = 0,
    wr_bar: int = 7,
    rd_bar: int = 7,
    wait: int = 0,
    reuse: int = 0,
) -> int:
    base = opcode_bits & ((1 << 41) - 1)
    ctrl = (
        ((stall & 0xF) << 41)
        | ((yld & 0x1) << 45)
        | ((wr_bar & 0x7) << 46)
        | ((rd_bar & 0x7) << 49)
        | ((wait & 0x3F) << 52)
        | ((reuse & 0xF) << 58)
    )
    return base | ctrl


class TestIngestRooflinePlanner(unittest.TestCase):
    def test_list_presets_and_gpus(self) -> None:
        presets = ingest.list_presets()
        preset_ids = {p["id"] for p in presets}
        self.assertTrue(
            {"qwen3.5-0.8b", "dinov2-vit-b14", "llama-3-8b", "qwen3-1.7b", "ergo-1.1t"}.issubset(preset_ids)
        )
        for p in presets:
            self.assertGreater(p["total_params"], 0)
            self.assertGreater(p["active_params"], 0)
            self.assertLessEqual(p["active_params"], p["total_params"])

        gpus = ingest.list_gpus()
        gpu_ids = {g["id"] for g in gpus}
        self.assertTrue(
            {"rtx3060", "rtx3090", "rtx4090", "l40s", "a100-40g", "a100-80g", "cmp170hx", "h100", "h200", "rtx5090", "b200"}.issubset(gpu_ids)
        )

    def test_blackwell_and_hopper_gpu_profiles_roofline(self) -> None:
        r_4090 = ingest.analyze_model("qwen3.5-0.8b", gpu="rtx4090")
        r_5090 = ingest.analyze_model("qwen3.5-0.8b", gpu="rtx5090")
        r_b200 = ingest.analyze_model("qwen3.5-0.8b", gpu="b200")
        self.assertEqual(r_4090["gpu"]["arch"], "sm_89")
        self.assertEqual(r_5090["gpu"]["arch"], "sm_120")
        self.assertEqual(r_b200["gpu"]["arch"], "sm_100")
        self.assertLess(r_4090["lanes"]["w4a16"]["sol_ceiling"], r_5090["lanes"]["w4a16"]["sol_ceiling"])
        self.assertLess(r_5090["lanes"]["w4a16"]["sol_ceiling"], r_b200["lanes"]["w4a16"]["sol_ceiling"])

        # Compute-bound ViT on Hopper/Blackwell recommends arch_kernels
        v_b200 = ingest.analyze_model("dinov2-vit-b14", gpu="b200")
        self.assertEqual(v_b200["diagnosis"]["dominant_bound"], "compute-bound")
        self.assertIn("anything_assembly.primitives.arch_kernels", v_b200["recommendation"]["primitives"])

    def test_qwen35_08b_rtx3060_roofline(self) -> None:
        res = ingest.analyze_model("qwen3.5-0.8b", gpu="rtx3060")
        self.assertTrue(res["ok"])
        self.assertEqual(res["source"], "preset")
        self.assertEqual(res["model"]["kind"], "llm")
        self.assertEqual(res["work"]["unit"], "tok/s")
        self.assertEqual(res["diagnosis"]["dominant_bound"], "memory-bound")
        self.assertEqual(res["recommendation"]["rung"], "R4")

        lanes = res["lanes"]
        self.assertEqual(set(lanes.keys()), {"bf16", "bf12_lossless", "w4a16"})
        self.assertLess(lanes["w4a16"]["dram_bytes_per_step"], lanes["bf12_lossless"]["dram_bytes_per_step"])
        self.assertLess(lanes["bf12_lossless"]["dram_bytes_per_step"], lanes["bf16"]["dram_bytes_per_step"])
        self.assertGreater(lanes["w4a16"]["sol_ceiling"], lanes["bf12_lossless"]["sol_ceiling"])
        self.assertGreater(lanes["bf12_lossless"]["sol_ceiling"], lanes["bf16"]["sol_ceiling"])
        self.assertTrue(lanes["bf16"]["fits_vram"])
        self.assertTrue(lanes["w4a16"]["fits_vram"])
        self.assertIn("anything_assembly.primitives.lossless_bf16", res["recommendation"]["primitives"])

    def test_dinov2_vit_b14_compute_bound_vision(self) -> None:
        res = ingest.analyze_model("dinov2-vit-b14", gpu="rtx3060")
        self.assertTrue(res["ok"])
        self.assertEqual(res["model"]["kind"], "vision")
        self.assertEqual(res["work"]["unit"], "img/s")
        self.assertEqual(res["diagnosis"]["dominant_bound"], "compute-bound")
        self.assertEqual(res["recommendation"]["rung"], "R5")
        self.assertIn("anything_assembly.primitives.vit_mma", res["recommendation"]["primitives"])
        self.assertIn("anything_assembly.primitives.sass_hmma", res["recommendation"]["primitives"])
        self.assertGreater(res["lanes"]["bf16"]["arithmetic_intensity"], res["gpu"]["ridge_point_fp32acc"])
        self.assertGreater(res["work"]["active_gflops"], 200.0)

    def test_llama3_8b_across_multiple_gpu_profiles(self) -> None:
        r_3060 = ingest.analyze_model("llama-3-8b", gpu="rtx3060")
        r_a100 = ingest.analyze_model("llama-3-8b", gpu="a100-80g")
        r_h100 = ingest.analyze_model("llama-3-8b", gpu="h100")

        # 8B BF16 (~16 GB) doesn't fit on 12GB RTX 3060, but fits on A100-80G and H100; W4A16 (~4.3 GB) fits on all 3.
        self.assertFalse(r_3060["lanes"]["bf16"]["fits_vram"])
        self.assertGreaterEqual(r_3060["lanes"]["bf16"]["min_gpus_for_vram"], 2)
        self.assertTrue(r_3060["lanes"]["w4a16"]["fits_vram"])
        self.assertTrue(r_a100["lanes"]["bf16"]["fits_vram"])
        self.assertTrue(r_h100["lanes"]["bf16"]["fits_vram"])

        # Higher memory bandwidth GPUs must yield strictly higher decode ceilings.
        self.assertLess(r_3060["lanes"]["w4a16"]["sol_ceiling"], r_a100["lanes"]["w4a16"]["sol_ceiling"])
        self.assertLess(r_a100["lanes"]["w4a16"]["sol_ceiling"], r_h100["lanes"]["w4a16"]["sol_ceiling"])
        self.assertEqual(r_a100["gpu"]["arch"], "sm_80")
        self.assertEqual(r_h100["gpu"]["arch"], "sm_90")

        # Sparse MoE preset sanity check: active << total params
        r_moe = ingest.analyze_model("ergo-1.1t", gpu="h100")
        self.assertGreater(r_moe["model"]["total_params_b"], 900.0)
        self.assertLess(r_moe["model"]["active_ratio"], 0.1)

    def test_custom_temp_hf_config_json_file_and_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "custom-llm-2b"
            model_dir.mkdir()
            cfg = {
                "model_type": "llama",
                "hidden_size": 2048,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "intermediate_size": 5632,
                "vocab_size": 65536,
                "tie_word_embeddings": True,
            }
            cfg_path = model_dir / "config.json"
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            by_file = ingest.analyze_model(str(cfg_path), gpu="a100-80g")
            by_dir = ingest.analyze_model(str(model_dir), gpu="a100")
            self.assertTrue(by_file["ok"])
            self.assertEqual(by_file["source"], "config_json")
            self.assertEqual(by_file["model"]["total_params"], by_dir["model"]["total_params"])
            self.assertEqual(by_file["gpu"]["id"], "a100-80g")
            self.assertGreater(by_file["model"]["total_params"], 1_000_000_000)

            # Custom vision config.json
            vit_path = Path(td) / "custom_vit.json"
            vit_path.write_text(
                json.dumps(
                    {
                        "model_type": "dinov2",
                        "hidden_size": 1024,
                        "num_hidden_layers": 24,
                        "num_attention_heads": 16,
                        "intermediate_size": 4096,
                        "image_size": 518,
                        "patch_size": 14,
                    }
                ),
                encoding="utf-8",
            )
            vit_res = ingest.analyze_model(str(vit_path), gpu="h100")
            self.assertEqual(vit_res["model"]["kind"], "vision")
            self.assertEqual(vit_res["work"]["unit"], "img/s")

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ingest.analyze_model("no-such-model-preset", gpu="rtx3060")
        with self.assertRaises(ValueError):
            ingest.analyze_model("qwen3.5-0.8b", gpu="no-such-gpu")
        with self.assertRaises(ValueError):
            ingest.analyze_model("qwen3.5-0.8b", gpu="rtx3060", batch_size=0)


class TestPrimitivesAndSassHmma(unittest.TestCase):
    def test_lossless_bf16_and_q8_theorems(self) -> None:
        self.assertEqual(EXP_BASE, 109)
        self.assertTrue(verify_12bit_bf16_theorem_stdlib())
        self.assertTrue(verify_0x6400_q8_unpack())

    def test_ampere_ctrl_roundtrip_and_bit_preservation(self) -> None:
        low_payload = 0x155A55A55A5
        for stall in (0, 1, 4, 9, 15):
            for yld in (0, 1):
                for reuse in (0, 1, 2, 3, 0xF):
                    hi = _make_hi64(
                        opcode_bits=low_payload,
                        stall=stall,
                        yld=yld,
                        wr_bar=3,
                        rd_bar=5,
                        wait=0x2A,
                        reuse=reuse,
                    )
                    ctrl = decode_ampere_ctrl(hi)
                    self.assertEqual(ctrl["stall"], stall)
                    self.assertEqual(ctrl["yield"], yld)
                    self.assertEqual(ctrl["wr_bar"], 3)
                    self.assertEqual(ctrl["rd_bar"], 5)
                    self.assertEqual(ctrl["wait"], 0x2A)
                    self.assertEqual(ctrl["reuse"], reuse)

                    hi2 = encode_ampere_ctrl(hi, stall=15 - stall, yld=1 - yld, reuse=reuse ^ 0x3)
                    self.assertEqual(hi2 & ((1 << 41) - 1), low_payload)
                    ctrl2 = decode_ampere_ctrl(hi2)
                    self.assertEqual(ctrl2["stall"], 15 - stall)
                    self.assertEqual(ctrl2["yield"], 1 - yld)
                    self.assertEqual(ctrl2["wr_bar"], 3)
                    self.assertEqual(ctrl2["rd_bar"], 5)
                    self.assertEqual(ctrl2["wait"], 0x2A)
                    self.assertEqual(ctrl2["reuse"], reuse ^ 0x3)

        with self.assertRaises(ValueError):
            encode_ampere_ctrl(0, stall=-1)
        with self.assertRaises(ValueError):
            encode_ampere_ctrl(0, stall=16)

    def test_elf64_parse_cubin_text_sections(self) -> None:
        gemm_bytes = _pack_sass_word(0x1111, _make_hi64(stall=2, yld=0)) + _pack_sass_word(
            0x2222, _make_hi64(stall=4, yld=1)
        )
        attn_bytes = _pack_sass_word(0x3333, _make_hi64(stall=1, yld=0))
        cubin = build_synthetic_cubin(
            [
                (".nv.info", b"\x00" * 32),
                (".text.aasm_vit_gemm_plain", gemm_bytes),
                (".rodata", b"metadata"),
                (".text.aasm_vit_flash_attn_f16", attn_bytes),
                (".text.helper_kernel", b"\x00" * 16),
            ]
        )
        sections = parse_cubin_text_sections(cubin)
        self.assertEqual(
            set(sections.keys()),
            {
                ".text.aasm_vit_gemm_plain",
                ".text.aasm_vit_flash_attn_f16",
                ".text.helper_kernel",
            },
        )
        gemm_off, gemm_sz = sections[".text.aasm_vit_gemm_plain"]
        self.assertEqual(gemm_sz, len(gemm_bytes))
        self.assertEqual(cubin[gemm_off : gemm_off + gemm_sz], gemm_bytes)
        attn_off, attn_sz = sections[".text.aasm_vit_flash_attn_f16"]
        self.assertEqual(attn_sz, len(attn_bytes))
        self.assertEqual(cubin[attn_off : attn_off + attn_sz], attn_bytes)

    def test_summarize_and_patch_cubin_hmma_schedule(self) -> None:
        hi0 = _make_hi64(stall=6, yld=0, wr_bar=7, rd_bar=7, reuse=0)
        hi1 = _make_hi64(stall=2, yld=0, wr_bar=7, rd_bar=7, reuse=0)
        hi2 = _make_hi64(stall=1, yld=1, wr_bar=1, rd_bar=7, reuse=0)
        gemm_bytes = (
            _pack_sass_word(0xAAAA, hi0)
            + _pack_sass_word(0xBBBB, hi1)
            + _pack_sass_word(0xCCCC, hi2)
        )
        helper_bytes = _pack_sass_word(0xDDDD, hi0)
        cubin = build_synthetic_cubin(
            [
                (".text.aasm_vit_gemm_plain", gemm_bytes),
                (".text.helper_norm", helper_bytes),
            ]
        )
        sections = parse_cubin_text_sections(cubin)
        kernels = {
            ".text.aasm_vit_gemm_plain": [
                {
                    "pc": 0,
                    "idx": 0,
                    "asm": "HMMA.16816.F32 R16, R2, R8, R16",
                    "op": "HMMA.16816.F32",
                    "fam": "HMMA",
                    "lo": 0xAAAA,
                    "hi": hi0,
                    "ctrl": decode_ampere_ctrl(hi0),
                    "regs": [16, 2, 8, 16],
                },
                {
                    "pc": 16,
                    "idx": 1,
                    "asm": "HMMA.16816.F32 R20, R2, R10, R20",
                    "op": "HMMA.16816.F32",
                    "fam": "HMMA",
                    "lo": 0xBBBB,
                    "hi": hi1,
                    "ctrl": decode_ampere_ctrl(hi1),
                    "regs": [20, 2, 10, 20],
                },
                {
                    "pc": 32,
                    "idx": 2,
                    "asm": "LDSM.16.M88.4 R2, [R0]",
                    "op": "LDSM.16.M88.4",
                    "fam": "LDSM",
                    "lo": 0xCCCC,
                    "hi": hi2,
                    "ctrl": decode_ampere_ctrl(hi2),
                    "regs": [2, 0],
                },
            ],
            ".text.helper_norm": [
                {
                    "pc": 0,
                    "idx": 0,
                    "asm": "HMMA.16816.F32 R4, R2, R8, R4",
                    "op": "HMMA.16816.F32",
                    "fam": "HMMA",
                    "lo": 0xDDDD,
                    "hi": hi0,
                    "ctrl": decode_ampere_ctrl(hi0),
                    "regs": [4, 2, 8, 4],
                },
            ],
        }

        summary = summarize_hmma_sass(kernels)
        gemm_sum = summary[".text.aasm_vit_gemm_plain"]
        self.assertEqual(gemm_sum["total_insns"], 3)
        self.assertEqual(gemm_sum["hmma"], 2)
        self.assertEqual(gemm_sum["ldsm"], 1)
        self.assertEqual(gemm_sum["spills"], 0)
        self.assertEqual(gemm_sum["hmma_stalls"], {2: 1, 6: 1})

        patched, count = patch_cubin_hmma_schedule(cubin, sections, kernels, "hmma_noyield")
        self.assertEqual(count, 2)
        gemm_off, _ = sections[".text.aasm_vit_gemm_plain"]
        helper_off, _ = sections[".text.helper_norm"]
        self.assertEqual(decode_ampere_ctrl(int.from_bytes(patched[gemm_off + 8 : gemm_off + 16], "little"))["yield"], 1)
        self.assertEqual(decode_ampere_ctrl(int.from_bytes(patched[gemm_off + 24 : gemm_off + 32], "little"))["yield"], 1)
        self.assertEqual(decode_ampere_ctrl(int.from_bytes(patched[helper_off + 8 : helper_off + 16], "little"))["yield"], 0)

        patched_st, count_st = patch_cubin_hmma_schedule(cubin, sections, kernels, "hmma_pair_stall_1")
        self.assertEqual(count_st, 1)
        ctrl0 = decode_ampere_ctrl(int.from_bytes(patched_st[gemm_off + 8 : gemm_off + 16], "little"))
        self.assertEqual(ctrl0["stall"], 1)
        self.assertEqual(ctrl0["yield"], 1)

        patched_r, count_r = patch_cubin_hmma_schedule(cubin, sections, kernels, "hmma_reuse_rb")
        self.assertEqual(count_r, 1)
        ctrl0_r = decode_ampere_ctrl(int.from_bytes(patched_r[gemm_off + 8 : gemm_off + 16], "little"))
        self.assertEqual(ctrl0_r["reuse"], 0x1)

    def test_vit_mma_and_ptx_mma_codegen(self) -> None:
        vit_ptx = generate_dinov2_ptx()
        self.assertGreater(len(vit_ptx.splitlines()), 1500)
        self.assertIn("aasm_vit_flash_attn_f16", vit_ptx)
        self.assertIn("mma.sync.aligned.m16n8k16", vit_ptx)

        builder = PtxMmaBuilder(sleep_ns=16)
        builder.grid_sync("test")
        builder.fast_silu("%f0", "%f1", "%f2")
        ptx_text = "\n".join(builder.lines)
        self.assertIn("nanosleep.u32 16", ptx_text)
        self.assertIn("ex2.approx.ftz.f32", ptx_text)

    def test_cli_primitives_verify(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "anything_assembly.cli", "--json", "primitives", "--verify"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        verified = data["verified"]
        self.assertTrue(verified["lossless_12bit_bf16_bit_exact"])
        self.assertTrue(verified["q8_0x6400_exact"])
        self.assertTrue(verified["ampere_ctrl_roundtrip"])
        self.assertGreater(verified["vit_mma_ptx_lines"], 1500)
        self.assertTrue(verified["multi_arch_kernels"]["ok"])

    def test_multi_arch_emitters_elf_guard_occupancy_and_ncu_parser(self) -> None:
        arch_v = verify_arch_kernels()
        self.assertTrue(arch_v["ok"])
        self.assertTrue(arch_v["sm89_fp8_probe_valid"])
        self.assertTrue(arch_v["sm89_fp8_gemm_valid"])
        self.assertTrue(arch_v["sm90a_wgmma_tma_valid"])
        self.assertTrue(arch_v["sm120a_fp4_probe_valid"])
        self.assertTrue(arch_v["sm100a_tcgen05_tmem_valid"])

        # ELF64 arch detection & safe refusal on Hopper/Blackwell
        gemm_bytes = _pack_sass_word(0xAAAA, _make_hi64(stall=6, yld=0))
        cubin_89 = build_synthetic_cubin([(".text.aasm_vit_gemm_plain", gemm_bytes)], sm=89)
        cubin_90 = build_synthetic_cubin([(".text.aasm_vit_gemm_plain", gemm_bytes)], sm=90)
        cubin_100 = build_synthetic_cubin([(".text.aasm_vit_gemm_plain", gemm_bytes)], sm=100)
        self.assertEqual(detect_cubin_arch(cubin_89)["sm_num"], 89)
        self.assertTrue(detect_cubin_arch(cubin_89)["ctrl_word_patchable"])
        self.assertEqual(detect_cubin_arch(cubin_90)["arch"], "sm_90")
        self.assertFalse(detect_cubin_arch(cubin_90)["ctrl_word_patchable"])
        self.assertEqual(detect_cubin_arch(cubin_100)["arch"], "sm_100")

        # Blackwell Mercury/Capmerc CUDA ELF ABI 8 (e_ident[8]==8, sm=(e_flags>>8)&0xFF, accel=e_flags&0x8)
        cubin_100a_abi8 = bytearray(cubin_100)
        cubin_100a_abi8[7] = 0x41
        cubin_100a_abi8[8] = 8
        struct.pack_into("<I", cubin_100a_abi8, 48, 0x0600640A)
        d100a = detect_cubin_arch(bytes(cubin_100a_abi8))
        self.assertEqual(d100a["sm_num"], 100)
        self.assertEqual(d100a["arch_accel"], "sm_100a")
        self.assertFalse(d100a["ctrl_word_patchable"])

        cubin_120a_abi8 = bytearray(cubin_100a_abi8)
        struct.pack_into("<I", cubin_120a_abi8, 48, 0x0600780A)
        d120a = detect_cubin_arch(bytes(cubin_120a_abi8))
        self.assertEqual(d120a["sm_num"], 120)
        self.assertEqual(d120a["arch_accel"], "sm_120a")
        self.assertFalse(d120a["ctrl_word_patchable"])

        sections_90 = parse_cubin_text_sections(cubin_90)
        fake_kernels = {
            ".text.aasm_vit_gemm_plain": [{
                "pc": 0, "idx": 0, "asm": "HMMA.16816.F32 R16, R2, R8, R16",
                "op": "HMMA.16816.F32", "fam": "HMMA", "lo": 0xAAAA, "hi": _make_hi64(stall=6, yld=0),
                "ctrl": decode_ampere_ctrl(_make_hi64(stall=6, yld=0)), "regs": [16, 2, 8, 16],
            }]
        }
        with self.assertRaises(ValueError):
            patch_cubin_hmma_schedule(cubin_90, sections_90, fake_kernels, "hmma_noyield")

        # Multi-arch occupancy calculations
        for arch in ("sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"):
            occ = occupancy_report(64, 256, 32768, arch=arch)
            self.assertEqual(occ["arch"], arch)
            self.assertGreater(occ["active_blocks_per_sm"], 0)
            self.assertGreater(occ["occupancy_pct"], 0.0)

        # Multi-SM PTX codegen check for Hopper/Blackwell
        vit_90 = generate_dinov2_ptx(arch="sm_90a")
        self.assertIn(".version 8.4", vit_90)
        self.assertIn(".target sm_90a", vit_90)
        b_hi = PtxMmaBuilder(n_sms=128)
        b_hi.emit_mma_w4_k1024("t", "%r_batch", "%rd_p1", "%rd_p2", "%rd_mlp_inter", 14336, 3584, mode="silu_mul")
        self.assertIn("mma_w4_k1024_coop4_silu", "\n".join(b_hi.lines))

        # Nsight Compute CSV parser
        sample_csv = "\n".join([
            '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"',
            '"0","123","aasm_run","host","vec_add","1","7","(256,1,1)","(4096,1,1)","0","8.9","SpeedOfLight","gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed","%","89.4"',
            '"0","123","aasm_run","host","vec_add","1","7","(256,1,1)","(4096,1,1)","0","8.9","SpeedOfLight","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","41.2"',
            '"0","123","aasm_run","host","vec_add","1","7","(256,1,1)","(4096,1,1)","0","8.9","WarpStateStats","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","34.5"',
        ])
        parsed = parse_ncu_csv(sample_csv)
        self.assertTrue(parsed["ok"])
        self.assertEqual(len(parsed["kernels"]), 1)
        k0 = parsed["kernels"][0]
        self.assertAlmostEqual(k0["roofline"]["dram_sol_pct"], 89.4, places=1)
        self.assertEqual(k0["roofline"]["bound"], "memory-bound")
        self.assertAlmostEqual(k0["stalls"]["long_scoreboard_pct"], 34.5, places=1)
        self.assertEqual(k0["top_stall_reason"], "long_scoreboard_pct")


if __name__ == "__main__":
    unittest.main()
