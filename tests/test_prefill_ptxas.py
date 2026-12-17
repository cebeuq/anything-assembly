"""Offline assembly smoke tests. AASM_REQUIRE_PTXAS=1 makes the compiler mandatory."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from anything_assembly.primitives import prefill as pf


def cases():
    tile = pf.Tile(64, 64, 32, 2, 2, 2)
    base = pf.Gemm(129, 127, 256, tile)
    yield "dense", pf.emit_gemm(base)
    yield "bf16_split", pf.emit_gemm(replace(base, dtype="bf16", split_k=2, epilogue="bias_residual"))
    yield "half", pf.emit_gemm(replace(base, acc="f16_promote", k_promote=4, bounds=(1, 2)))
    yield "imma", pf.emit_gemm(replace(base, acc="s32", quant=pf.Quant("s8", 128, 128, "lane32")))
    nv = pf.Quant("nvfp4_e2m1", 0, 16, "lane16")
    yield "nvfp4", pf.emit_gemm(replace(base, acc="f16_promote", k_promote=4, quant=nv))
    small = pf.Tile(32, 32, 32, 2, 2, 3)
    for weight in ("s8", "s4"):
        q = pf.Quant(weight, 0, 128, "lane16", biased=True)
        yield weight, pf.emit_gemm(replace(base, tile=small, acc="f16_promote", k_promote=4, quant=q))
    yield "odd", pf.emit_gemm(replace(base, tile=small, k=65, quant=pf.Quant("s4", w_group=32, affine=True)))
    q = pf.Quant("s4", 32, 128, "lane32")
    yield "int4", pf.emit_gemm(replace(base, tile=small, k=65, acc="s32", quant=q))
    yield "fp4_imma", pf.emit_gemm(replace(base, tile=small, k=33, dtype="i8", acc="s32",
                                             quant=replace(nv, weight_layout="lane32")))
    gate = pf.Gemm(514, 64, 128, small, quant=nv, acc="f16_promote", k_promote=4)
    down = pf.Gemm(514, 128, 64, replace(tile, bn=32))
    yield "moe", pf.emit_moe(pf.Moe(257, 128, 64, 17, 2, gate, down))
    for d in (64, 128, 256):
        yield f"attention_{d}", pf.emit_attention(
            pf.Attention(1, 69, 73, 8, 1, d, sparse=d == 256, pack_gqa=d == 256,
                         nnz_capacity=32 if d == 256 else 0, ragged=True, return_lse=True))
    for mode in ("fp32", "tc", "tc_split"):
        yield f"gdn_{mode}", pf.emit_gdn(
            pf.Gdn(1, 133, 1, 1, 2, 128, 128, chunk=32 if mode == "tc" else 64,
                   math_mode=mode, conv_width=4, gate_mode="raw", post_gate=True))
    yield "fp8", pf.emit_gemm(replace(base, dtype="e4m3fn", acc="fp8_f32", quant=pf.Quant("e4m3fn")),
                              target="sm_89")


class AssemblerTests(unittest.TestCase):
    def test_prefill_ptxas(self):
        compiler = shutil.which("ptxas")
        if not compiler:
            if os.getenv("AASM_REQUIRE_PTXAS") == "1":
                self.fail("AASM_REQUIRE_PTXAS=1 but ptxas was not found")
            self.skipTest("ptxas not found")
        with tempfile.TemporaryDirectory() as temp:
            for name, bundle in cases():
                with self.subTest(name=name):
                    for i, source in enumerate(bundle.ptx):
                        path = Path(temp) / f"{name}_{i}.ptx"
                        binary = path.with_suffix(".cubin")
                        path.write_text(source, encoding="ascii")
                        result = subprocess.run(
                            [compiler, f"-arch={bundle.target}", "-O3", "-v", "-warn-spills", str(path), "-o", str(binary)],
                            capture_output=True, text=True, timeout=30,
                        )
                        log = result.stderr + result.stdout
                        self.assertEqual(result.returncode, 0, log)
                        self.assertGreater(binary.stat().st_size, 0)
                        self.assertNotRegex(log, r"\b[1-9]\d* bytes (?:spill|stack)")
                        entries = re.findall(r"Compiling entry function '([^']+)'", log)
                        regs = re.findall(r"Used (\d+) registers", log)
                        self.assertEqual(len(entries), len(regs), log)
                        self.assertEqual(set(entries), {l.entry for l in bundle.launches if l.image == i}, log)
                        if os.getenv("AASM_REPORT_PTXAS") == "1":
                            print(name, dict(zip(entries, map(int, regs))))


if __name__ == "__main__":
    unittest.main()
