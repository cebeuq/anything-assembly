"""Whole-sequence PTX generators. Importing the package never probes a device."""

from .attention import emit_attention, validate_csr
from .dense import emit_gemm, split_ranges
from .dispatch import CAPABILITIES, Capability, capability, select_backend
from .gdn import emit_gdn
from .layout import fragment_a, fragment_b, fragment_d, matrix_coords, offset, pitch, raster, stage_bytes
from .moe import emit_moe, route_table
from .packing import (
    E2M1, decode_e2m1, decode_e4m3fn, encode_e2m1, encode_e4m3fn,
    pack_e2m1, pack_e4m3fn, pack_linear, packed_size, unpack_e2m1, unpack_e4m3fn, unpack_linear,
)
from .pipeline import (
    MMA_OPS, Kernel, Module, emit_copy, emit_ldmatrix, emit_mma, emit_row_pow2_shift, emit_stage_loop,
)
from .quant import (
    emit_dynamic_quant_s8, emit_e2m1_to_f16_lut, emit_e2m1_to_s8_doubled, emit_e4m3_to_f16x2_div256,
    emit_s4_to_s8, emit_w4_to_f16_div8, emit_w4_to_f16_exact, emit_w8_to_f16_div128, emit_w8_to_f16_exact,
)
from .reduce import emit_split_reduce
from .types import Attention, Bundle, Gdn, Gemm, Moe, Quant, Tile, make_plan


def verify_prefill_primitives() -> dict:
    """Cheap offline invariant checks for the CLI and MCP. No assembler or driver required."""
    tile = Tile(16, 8, 32, 1, 1, 2)
    q = Quant("s8", weight_layout="lane16")
    data = tuple(range(-128, 128))
    code = emit_gemm(Gemm(17, 9, 32, tile)).ptx[0]
    checks = {
        "swizzle": all(len({offset(i, j, p) // 16 % 8 for i in range(8)}) == 8
                       for p in (1, 2, 4, 8, 16, 32) for j in range(p)),
        "fragments": len({fragment_d(l, i) for i in range(4) for l in range(32)}) == 128,
        "packing": unpack_linear(pack_linear(data, 8, 32, q, acc="f32"), 8, 32, q, acc="f32") == data,
        "fp4": all(encode_e2m1(decode_e2m1(i)) == i for i in range(16)),
        "fp8": all(encode_e4m3fn(decode_e4m3fn(i)) == i for i in range(127)),
        "gemm": all(op in code for op in (MMA_OPS["f16"], "cp.async.wait_group 0", "ldmatrix.sync")),
        "routing": route_table([2, 1, 2, 1], 3, 16)[0] == [1, 3, 0, 2],
    }
    return {"ok": all(checks.values()), **checks}


__all__ = [
    "Attention", "Bundle", "CAPABILITIES", "Capability", "E2M1", "Gdn", "Gemm", "Kernel", "MMA_OPS",
    "Module", "Moe", "Quant", "Tile", "capability", "decode_e2m1", "decode_e4m3fn", "emit_attention",
    "emit_copy", "emit_dynamic_quant_s8", "emit_e2m1_to_f16_lut", "emit_e2m1_to_s8_doubled",
    "emit_e4m3_to_f16x2_div256", "emit_gdn", "emit_gemm", "emit_ldmatrix", "emit_mma", "emit_moe",
    "emit_row_pow2_shift", "emit_s4_to_s8", "emit_split_reduce", "emit_stage_loop", "emit_w4_to_f16_div8",
    "emit_w4_to_f16_exact", "emit_w8_to_f16_div128", "emit_w8_to_f16_exact", "encode_e2m1", "encode_e4m3fn",
    "fragment_a", "fragment_b", "fragment_d", "make_plan", "matrix_coords", "offset", "pack_e2m1",
    "pack_e4m3fn", "pack_linear", "packed_size", "pitch", "raster", "route_table", "select_backend",
    "split_ranges", "stage_bytes", "unpack_e2m1", "unpack_e4m3fn", "unpack_linear", "validate_csr",
    "verify_prefill_primitives",
]
