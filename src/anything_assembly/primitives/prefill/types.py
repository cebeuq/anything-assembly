"""Specialized shapes and the ordered, single-step aasm-exec/1 launch ABI."""

from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite, lcm

from ...contracts import BufferSpec, Contract, Launch, Plan, validate_buffer, validate_plan
from .dispatch import capability


def ceildiv(n, d):
    return (n + d - 1) // d


def positive(*values, limit=2**31 - 1):
    if any(type(x) is not int or not 1 <= x <= limit for x in values):
        raise ValueError(f"expected integers in [1, {limit}], got {values}")


def flags(*values):
    if any(type(x) is not bool for x in values):
        raise ValueError("expected boolean flag")


def finite(x):
    return type(x) in (float, int) and abs(x) <= 3.4028234663852886e38 and isfinite(x)


@dataclass(frozen=True, slots=True)
class Tile:
    bm: int
    bn: int
    bk: int
    wm: int
    wn: int
    stages: int
    group_m: int = 4

    def __post_init__(self):
        positive(self.bm, self.bn, self.bk, self.wm, self.wn, self.stages, self.group_m)
        positive(self.wm * self.wn, limit=32)
        if self.bm % (16 * self.wm) or self.bn % (8 * self.wn) or self.bk % 16:
            raise ValueError("warps must own complete m16n8k16 fragments")
        if self.stages not in (2, 3):
            raise ValueError("expected two or three stages")

    @property
    def threads(self):
        return 32 * self.wm * self.wn


@dataclass(frozen=True, slots=True)
class Quant:
    """Integer weights are signed unless stored with a midpoint bias. Affine means w=s*q+offset."""
    weight: str = "dense"
    a_group: int = 0
    w_group: int = 0
    weight_layout: str = "row"
    affine: bool = False
    tensor_scale: float = 1.0
    biased: bool = False

    def __post_init__(self):
        flags(self.affine, self.biased)
        if not finite(self.tensor_scale) or self.tensor_scale < 2**-149:
            raise ValueError("tensor scale must be finite and positive")
        if self.weight not in ("dense", "s4", "s8", "nvfp4_e2m1", "e4m3fn"):
            raise ValueError("unknown weight type")
        if self.weight_layout not in ("row", "lane16", "lane32"):
            raise ValueError("unknown weight layout")
        if type(self.a_group) is not int or self.a_group not in (0, 32, 128):
            raise ValueError("invalid activation group")
        groups = {"dense": (0,), "nvfp4_e2m1": (16,)}
        if type(self.w_group) is not int or self.w_group not in groups.get(self.weight, (0, 32, 128)):
            raise ValueError("invalid weight group")
        if self.weight not in ("s4", "s8") and (self.affine or self.biased):
            raise ValueError("only integer weights support bias encoding or affine correction")
        if self.weight == "dense" and (self.weight_layout != "row" or self.a_group):
            raise ValueError("dense operands require row storage and no scale groups")
        if self.weight == "e4m3fn" and self.weight_layout == "lane16":
            raise ValueError("byte MMA needs lane32 or row")

    @property
    def bits(self):
        return {"dense": 16, "s4": 4, "nvfp4_e2m1": 4}.get(self.weight, 8)


@dataclass(frozen=True, slots=True)
class Gemm:
    """A[M,K] times B[N,K] transposed. k_promote counts K16 instructions."""
    m: int
    n: int
    k: int
    tile: Tile
    dtype: str = "f16"
    out: str = "f16"
    acc: str = "f32"
    quant: Quant = Quant()
    k_promote: int = 0
    split_k: int = 1
    epilogue: str = "plain"
    bounds: tuple[float, float] | None = None

    def __post_init__(self):
        positive(self.m, self.n, self.k)
        positive(self.split_k, limit=65535)
        if not isinstance(self.tile, Tile) or not isinstance(self.quant, Quant):
            raise ValueError("Gemm requires Tile and Quant")
        q = self.quant
        if self.out not in ("f16", "bf16", "f32") or self.epilogue not in ("plain", "bias", "bias_residual", "silu_mul"):
            raise ValueError("unsupported output or epilogue")
        if self.acc == "s32":
            if self.dtype not in ("i8", "f16", "bf16") or q.weight not in ("s4", "s8", "nvfp4_e2m1"):
                raise ValueError("IMMA needs integer weights or doubled E2M1")
        elif self.acc == "fp8_f32":
            if self.dtype != "e4m3fn" or q.weight != "e4m3fn":
                raise ValueError("FP8 requires two encoded E4M3 operands")
        elif self.acc in ("f32", "f16_promote"):
            if self.dtype not in ("f16", "bf16") or q.weight == "e4m3fn" or q.a_group:
                raise ValueError("invalid 16-bit MMA operands")
        else:
            raise ValueError("unknown accumulation policy")
        if q.weight_layout not in ("row", "lane32" if self.byte_mma else "lane16"):
            raise ValueError("packed layout incompatible with MMA")
        if self.tile.bk % 32 and (self.byte_mma or q.weight_layout != "row"):
            raise ValueError("byte MMA and lane packing require BK multiple of 32")
        if type(self.k_promote) is not int:
            raise ValueError("integer promotion interval required")
        if self.acc == "f16_promote":
            positive(self.k_promote, limit=16)
            if self.dtype != "f16":
                raise ValueError("half accumulation needs half input")
            if q.weight == "nvfp4_e2m1" and self.k_promote > 4:
                raise ValueError("hierarchical NVFP4 promotion is bounded at K64")
            if self.bounds is None:
                if q.weight == "dense":
                    raise ValueError("dense half accumulation requires finite operand bounds")
            elif (not isinstance(self.bounds, tuple) or len(self.bounds) != 2
                  or not all(finite(v) and 0 <= v <= 65504 for v in self.bounds)
                  or 16 * self.k_promote * self.bounds[0] * self.bounds[1] > 32752):
                raise ValueError("unsafe half accumulator bounds")
        elif self.k_promote or self.bounds is not None:
            raise ValueError("promotion settings require f16_promote")
        if q.weight_layout != "row" and ceildiv(self.k, 32) * 32 * q.bits > 2**32 - 1:
            raise ValueError("packed eight-row tile exceeds 32-bit vector offsets")
        if self.split_k > ceildiv(self.k, self.unit):
            raise ValueError("split would produce an empty slice")
        positive(ceildiv(self.m, self.tile.bm) * ceildiv(self.n, self.tile.bn))
        positive(self.tile.group_m * ceildiv(self.n, self.tile.bn), limit=2**32 - 1)

    @property
    def planes(self):
        return 2 if self.epilogue == "silu_mul" else 1

    @property
    def byte_mma(self):
        return self.acc in ("s32", "fp8_f32")

    @property
    def unit(self):
        return lcm(self.tile.bk, self.quant.a_group or 1, self.quant.w_group or 1, 16 * self.k_promote or 1)


@dataclass(frozen=True, slots=True)
class Moe:
    tokens: int
    hidden: int
    inter: int
    experts: int
    topk: int
    gate_up: Gemm
    down: Gemm
    shared_inter: int = 0
    shared_mode: str = "off"

    def __post_init__(self):
        positive(self.tokens, self.hidden, self.inter, self.experts, self.topk)
        positive(self.topk, limit=self.experts)
        positive(self.tokens * self.topk)
        if type(self.shared_inter) is not int or self.shared_inter < 0 or self.shared_mode != ("serial" if self.shared_inter else "off"):
            raise ValueError("shared experts require serial mode and positive shared_inter")
        for s, n, k in ((self.gate_up, self.inter, self.hidden), (self.down, self.hidden, self.inter)):
            if not isinstance(s, Gemm) or (s.m, s.n, s.k) != (self.tokens * self.topk, n, k):
                raise ValueError("expert template shape mismatch")
            if s.tile.bm not in (16, 32, 64) or s.split_k != 1 or s.dtype not in ("f16", "bf16"):
                raise ValueError("expert tasks require BM 16/32/64, split=1 and floating inputs")
        if self.gate_up.epilogue not in ("plain", "silu_mul") or self.down.epilogue != "plain":
            raise ValueError("expert epilogues must be gate/up SiLU and plain down")


@dataclass(frozen=True, slots=True)
class Attention:
    batch: int
    q_len: int
    kv_len: int
    hq: int
    hkv: int
    d: int
    dtype: str = "bf16"
    causal: bool = True
    sparse: bool = False
    nnz_capacity: int = 0
    ragged: bool = False
    return_lse: bool = False
    pack_gqa: bool = False

    def __post_init__(self):
        positive(self.batch, self.hq, self.hkv, limit=65535)
        positive(self.q_len, self.kv_len, self.d)
        flags(self.causal, self.sparse, self.ragged, self.return_lse, self.pack_gqa)
        if self.hq % self.hkv or self.d not in (64, 128, 256) or self.dtype not in ("f16", "bf16"):
            raise ValueError("unsupported attention geometry or dtype")
        if self.pack_gqa and (self.hq % (8 * self.hkv) or self.d != 256):
            raise ValueError("packed GQA needs 8 query heads per group and D=256")
        if type(self.nnz_capacity) is not int or self.nnz_capacity < 0 or self.sparse != bool(self.nnz_capacity):
            raise ValueError("sparse attention requires a positive CSR capacity")
        positive(self.batch * self.hq * max(self.q_len, self.kv_len), limit=2**32 - 1)


@dataclass(frozen=True, slots=True)
class Gdn:
    batch: int
    length: int
    hq: int
    hk: int
    hv: int
    dk: int
    dv: int
    chunk: int = 64
    dtype: str = "bf16"
    math_mode: str = "fp32"
    conv_width: int = 0
    gate_mode: str = "prepared"
    post_gate: bool = False

    def __post_init__(self):
        positive(self.batch, self.length, self.hq, self.hk, self.hv, self.dk, self.dv, self.chunk)
        flags(self.post_gate)
        if self.hv % self.hq or self.hv % self.hk or self.chunk not in (32, 64):
            raise ValueError("GDN requires grouped heads and chunk 32 or 64")
        if self.dtype not in ("f16", "bf16", "f32") or self.math_mode not in ("fp32", "tc", "tc_split"):
            raise ValueError("invalid GDN math or dtype")
        if self.gate_mode not in ("prepared", "raw") or type(self.conv_width) is not int or self.conv_width < 0:
            raise ValueError("invalid gate or causal convolution mode")
        positive(self.dk, limit=256)
        positive(self.conv_width or 1, limit=64)


@dataclass(frozen=True, slots=True)
class Bundle:
    target: str
    ptx: tuple[str, ...]
    buffers: tuple[BufferSpec, ...]
    scratch: tuple[tuple[str, int], ...]
    launches: tuple[Launch, ...]
    numeric_policy: str
    reg_limits: tuple[int, ...]

    def __post_init__(self):
        cap = capability(self.target)
        if not self.ptx or not all(isinstance(p, str) and p.strip() for p in self.ptx):
            raise ValueError("nonempty PTX modules required")
        if len(self.reg_limits) != len(self.launches) or len(dict(self.scratch)) != len(self.scratch):
            raise ValueError("invalid launch metadata")
        if len({b.name for b in self.buffers}) != len(self.buffers):
            raise ValueError("duplicate buffers")
        for b in self.buffers:
            validate_buffer(b.name, b.to_dict(), 1)
        for limit, launch in zip(self.reg_limits, self.launches):
            positive(limit, limit=255)
            if launch.smem > cap.shared:
                raise ValueError("launch exceeds target dynamic shared memory")
        plan = Plan(self.target, tuple(f"{i:064x}" for i in range(len(self.ptx))), self.scratch, self.launches)
        validate_plan(plan.to_dict(), Contract("", "", 1, self.buffers))


def make_plan(bundle: Bundle, images: tuple[bytes, ...], contract: Contract) -> Plan:
    """Bind cubins in module order and validate the complete one-step launch sequence."""
    if contract.steps != 1 or len(images) != len(bundle.ptx):
        raise ValueError("expected one step and one image per PTX module")
    if not all(isinstance(im, bytes) and im for im in images):
        raise ValueError("nonempty cubin bytes required")
    provided = {b.name: b for b in contract.buffers}
    if len(provided) != len(contract.buffers) or len(provided) != len(bundle.buffers):
        raise ValueError("contract does not match prefill buffer ABI")
    for needed in bundle.buffers:
        actual = provided.get(needed.name)
        if (actual is None or actual.alignment < needed.alignment
                or replace(actual, alignment=needed.alignment) != needed):
            raise ValueError(f"contract does not match prefill buffer {needed.name!r}")
    digests = tuple(sha256(im).hexdigest() for im in images)
    unique = tuple(dict.fromkeys(digests))
    launches = tuple(replace(l, image=unique.index(digests[l.image])) for l in bundle.launches)
    return validate_plan(Plan(bundle.target, unique, bundle.scratch, launches).to_dict(), contract)
