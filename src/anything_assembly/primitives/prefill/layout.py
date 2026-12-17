"""Shared-memory and warp maps. All shared addresses are byte offsets."""

from .types import Gemm, ceildiv, positive


def offset(row: int, vec: int, pitch_vec: int) -> int:
    positive(pitch_vec)
    if pitch_vec & (pitch_vec - 1) or type(row) is not int or row < 0 or type(vec) is not int or not 0 <= vec < pitch_vec:
        raise ValueError("expected power-of-two pitch and in-row vector")
    v = min(8, pitch_vec)
    delta = (row >> ((8 // v).bit_length() - 1)) & (v - 1)
    return 16 * (row * pitch_vec + (vec ^ delta))


def pitch(bits: int, bk: int) -> int:
    return 1 << (ceildiv(bits * bk, 128) - 1).bit_length()


def stage_bytes(spec: Gemm) -> int:
    t, q = spec.tile, spec.quant
    a = t.bm * 16 * pitch(8 if spec.byte_mma else 16, t.bk)
    b = t.bn * (16 * pitch(q.bits, t.bk) if q.weight_layout == "row" else t.bk * q.bits // 8)
    return a + spec.planes * b


def raster(pid: int, mt: int, nt: int, group: int) -> tuple[int, int]:
    positive(mt, nt, group)
    if type(pid) is not int or not 0 <= pid < mt * nt:
        raise ValueError("tile id outside grid")
    panel, q = divmod(pid, group * nt)
    first = panel * group
    col, row = divmod(q, min(group, mt - first))
    return first + row, col


def _fragment(lane, reg, count, u):
    if any(type(i) is not int for i in (lane, reg, u)) or not 0 <= lane < 32 or not 0 <= reg < count or u not in (2, 4):
        raise ValueError("invalid fragment")


def fragment_a(lane: int, reg: int, u: int = 2) -> tuple[int, int]:
    """Row and first K element of one A word. u counts elements per word."""
    _fragment(lane, reg, 4, u)
    return lane // 4 + 8 * (reg & 1), u * (lane % 4 + 4 * (reg // 2))


def fragment_b(lane: int, reg: int, u: int = 2) -> tuple[int, int]:
    _fragment(lane, reg, 4, u)
    return lane // 4 + 8 * (reg // 2), u * (lane % 4 + 4 * (reg & 1))


def fragment_d(lane: int, reg: int) -> tuple[int, int]:
    _fragment(lane, reg, 4, 2)
    return lane // 4 + 8 * (reg // 2), 2 * (lane % 4) + reg % 2


def matrix_coords(lane: int, operand: str) -> tuple[int, int]:
    """Source row and vector for A, B, paired B, transposed V or transposed Kt."""
    _fragment(lane, 0, 1, 2)
    if operand in ("a", "v"):
        return lane % 16, lane // 16
    if operand in ("b", "b4", "kt"):
        return lane % 8 + (0 if operand == "b" else 8 * (lane // 16)), (lane // 8) % 2
    raise ValueError("unknown matrix operand")
