"""PTX building blocks and a kernel-local register/label allocator."""

from collections import Counter
from struct import pack

from ...contracts import BufferSpec, Launch, scalar_arg
from .dispatch import capability
from .types import Bundle, positive


def f32(value):
    return "0f" + pack(">f", value).hex().upper()


def braces(regs):
    return "{" + ", ".join(regs) + "}"


def emit_copy(e, dst, src, valid_bytes=16, hint=True):
    """Copy one aligned vector. For valid_bytes=0 use a valid aligned source."""
    if type(hint) is not bool and hint not in (None, "", "L2::128B"):
        raise ValueError("expected L2::128B or no prefetch hint")
    if valid_bytes is None:
        valid_bytes = 16
    if not (isinstance(valid_bytes, str) and valid_bytes.startswith("%")
            or type(valid_bytes) is int and 0 <= valid_bytes <= 16):
        raise ValueError("expected 0..16 valid bytes or a u32 register")
    suffix = ".L2::128B" if hint else ""
    tail = "" if valid_bytes == 16 else f", {valid_bytes}"
    e.emit(f"cp.async.cg.shared.global{suffix} [{dst}], [{src}], 16{tail};")


def emit_stage_loop(e, stages, tiles, issue, consume):
    """Static pipeline trace. Each callback receives the logical tile and ring slot."""
    positive(tiles)
    if type(stages) is not int or stages not in (2, 3):
        raise ValueError("invalid stage count")

    def commit(i):
        issue(i, i % stages)
        e.emit("cp.async.commit_group;")

    for i in range(min(tiles, stages - 1)):
        commit(i)
    for i in range(tiles):
        e.emit(f"cp.async.wait_group {min(stages - 2, tiles - i - 1)};")
        e.emit("bar.sync 0;")
        if i + stages - 1 < tiles:
            commit(i + stages - 1)
        consume(i, i % stages)
    e.emit("bar.sync 0;")


def emit_ldmatrix(e, regs, addr, trans=False):
    if len(regs) not in (2, 4) or type(trans) is not bool:
        raise ValueError("ldmatrix requires two or four destination words")
    suffix = ".trans" if trans else ""
    e.emit(f"ldmatrix.sync.aligned.m8n8.x{len(regs)}{suffix}.shared.b16 {braces(regs)}, [{addr}];")


MMA_OPS = {
    "f16": "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
    "bf16": "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
    "f16_promote": "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16",
    "s32": "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
    "fp8_f32": "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
}


def emit_mma(e, op, d, a, b, c):
    op = MMA_OPS.get(op, op)
    if op.startswith("m16n8k"):
        op = "mma.sync.aligned." + op
    if op not in MMA_OPS.values() or len(a) != 4 or len(b) != 2 or len(c) != len(d) or len(d) != (2 if op.endswith(".f16") else 4):
        raise ValueError("invalid MMA opcode or fragment sizes")
    e.emit(f"{op} {braces(d)}, {braces(a)}, {braces(b)}, {braces(c)};")


def emit_row_pow2_shift(e, amax, limit=64):
    """Return f32 (scale, inverse) for finite half rows. Round the ratio up to a power of two."""
    positive(limit, limit=32768)
    if limit & (limit - 1):
        raise ValueError("limit must be a power of two")
    bits = e.op("mov.b32", amax)
    exponent = e.op("shr.u32", e.add(bits, 0x7FFFFF), 23)
    shift = e.op("max.s32", 0, e.op("sub.s32", exponent, 126 + limit.bit_length()))
    adjust = e.op("shl.b32", shift, 23)
    return tuple(e.op("mov.b32", e.op(op, 0x3F800000, adjust), ty="f32") for op in ("sub.u32", "add.u32"))


class Kernel:
    """Registers are local to one entry. Widths and the ordered argument list come from Module."""

    def __init__(self, name, args, threads, limit=255):
        self.limit = limit
        self.name, self.threads = name, threads
        self.lines, self.params, self.param = [], [], {}
        self.count = Counter()
        for name, ty in args:
            self.params.append(f".param .{ty} arg_{name}")
            self.param[name] = self.op(f"ld.param.{ty}", f"[arg_{name}]", ty=ty)
        self.tid = self.op("mov.u32", "%tid.x")
        self.lane = self.op("mov.u32", "%laneid")
        self.warp = self.op("shr.u32", self.tid, 5)
        self.x, self.y, self.z = (self.op("mov.u32", f"%ctaid.{i}") for i in "xyz")
        self.g = self.op("shr.u32", self.lane, 2)
        self.t = self.op("and.b32", self.lane, 3)
        self.sm = self.op("mov.u32", "sm")

    def emit(self, line):
        self.lines.append(line)

    def reg(self, ty="b32"):
        self.count[ty] += 1
        return f"%v_{ty}_{self.count[ty] - 1}"

    def regs(self, count, ty="b32", zero=False):
        regs = tuple(self.reg(ty) for _ in range(count))
        if zero:
            for r in regs:
                self.emit(f"mov.b32 {r}, 0;")
        return regs

    def label(self, prefix="L"):
        return f"{prefix}_{len(self.lines)}_{self.count.total()}"

    def op(self, opcode, *args, ty=None, dst=None, pred=None):
        if dst is None:
            if ty is None:
                ty = "f32" if opcode.endswith(".f32") else "b32"
            dst = self.reg(ty)
        prefix = f"@{pred} " if pred else ""
        self.emit(f"{prefix}{opcode} {dst}, {', '.join(map(str, args))};")
        return dst

    def test(self, condition, left, right, ty="u32"):
        return self.op(f"setp.{condition}.{ty}", left, right, ty="pred")

    def both(self, *preds):
        result = preds[0]
        for p in preds[1:]:
            result = self.op("and.pred", result, p, ty="pred")
        return result

    def add(self, a, b):
        return a if b == 0 else self.op("add.u32", a, b)

    def mul(self, a, b):
        return a if b == 1 else self.op("mul.lo.u32", a, b)

    def mad(self, a, b, c):
        return self.op("mad.lo.u32", a, b, c)

    def addr(self, base, index=0, stride=1, offset=0):
        """Promote before multiplying, even for buffers spanning more than 4 GiB."""
        ptr = self.param.get(base, base)
        if index != 0:
            if type(stride) is int and stride < 2**32:
                ptr = self.op("mad.wide.u32", index, stride, ptr, ty="u64")
            else:
                ptr = self.op("mad.lo.u64", self.op("cvt.u64.u32", index, ty="u64"), stride, ptr, ty="u64")
        return f"{ptr}+{offset}" if offset else ptr

    def load(self, base, index=0, dtype="f32", pred=None, *, offset=0):
        """Zero-fill a predicated-off scalar. Floating loads always return FP32."""
        size = {"u8": 1, "s8": 1, "f16": 2, "bf16": 2, "f32": 4, "u32": 4, "b32": 4}[dtype]
        p = self.addr(base, index, size, offset)
        ty = "b16" if size == 2 else "f32" if dtype == "f32" else "b32"
        val = self.reg(ty)
        if pred:
            self.emit(f"mov.b{16 if size == 2 else 32} {val}, 0;")
        self.op("ld.global." + ("b16" if size == 2 else dtype), f"[{p}]", dst=val, pred=pred)
        return self.op(f"cvt.f32.{dtype}", val) if size == 2 else val

    def store(self, base, index, val, dtype="f32", pred=None):
        size = {"u8": 1, "f16": 2, "bf16": 2, "f32": 4, "u32": 4, "b32": 4}[dtype]
        if size == 2:
            val = self.op(f"cvt.rn.{dtype}.f32", val, ty="b16")
            dtype = "b16"
        p = self.addr(base, index, size)
        self.emit((f"@{pred} " if pred else "") + f"st.global.{dtype} [{p}], {val};")

    def swizzle(self, row, vec, pitch, base):
        shift = (8 // min(pitch, 8)).bit_length() - 1
        delta = self.op("and.b32", self.op("shr.u32", row, shift), min(pitch, 8) - 1)
        idx = self.mad(row, pitch, self.op("xor.b32", vec, delta))
        return self.mad(idx, 16, base)

    def reduce(self, value, op="add", width=32):
        while width > 1:
            width //= 2
            other = self.op("shfl.sync.bfly.b32", value, width, 31, "0xffffffff", ty="f32")
            value = self.op(f"{op}.f32", value, other)
        return value

    def sigmoid(self, val):
        u = self.op("ex2.approx.f32", self.op("mul.f32", self.op("abs.f32", val), f32(-1.4426950408889634)))
        inv = self.op("div.rn.f32", f32(1), self.op("add.f32", u, f32(1)))
        return self.op("selp.f32", inv, self.op("mul.f32", inv, u), self.test("ge", val, f32(0), "f32"))

    def text(self):
        regs = [f"    .reg .{ty} %v_{ty}_<{count}>;" for ty, count in self.count.items()]
        return "\n".join([f".visible .entry {self.name}({', '.join(self.params)})",
                          f".reqntid {self.threads}, 1, 1", f".maxnreg {self.limit}", "{", *regs,
                          *("    " + line for line in self.lines), "    ret;", "}"])


class Module:
    """Construct a PTX module and launch metadata together to prevent ABI drift."""

    def __init__(self, target, policy):
        self.target, self.policy = target, policy
        self.cap = capability(target)
        self.buffers, self.scratch, self.sizes = [], {}, {}
        self.launches, self.limits, self.kernels = [], [], []

    def buffer(self, name, role, dtype, *shape):
        spec = BufferSpec(name, role, dtype, tuple(shape), 16, "static")
        self.buffers.append(spec)
        self.sizes[name] = spec.slice_bytes

    def temp(self, name, size):
        positive(size, limit=2**32 - 1)
        self.scratch[name] = self.sizes[name] = size

    def kernel(self, entry, params, grid, threads, smem=0, limit=128):
        if smem > self.cap.shared:
            raise ValueError("shared memory limit exceeded")
        args, types = [], []
        for arg in params:
            if isinstance(arg, str):
                args.append(("ptr", arg, 0, self.sizes[arg]))
                types.append((arg, "u64"))
            else:
                name, ty, value = arg
                args.append(tuple(scalar_arg(ty, value)))
                types.append((name, ty))
        e = Kernel("pf_" + entry, types, threads, limit)
        self.kernels.append(e)
        self.launches.append(Launch(0, e.name, "normal", grid, (threads, 1, 1), smem, tuple(args)))
        self.limits.append(limit)
        return e

    def finish(self):
        head = f".version {self.cap.ptx}\n.target {self.target}\n.address_size 64\n.extern .shared .align 128 .b8 sm[];\n"
        source = head + "\n".join(k.text() for k in self.kernels)
        return Bundle(self.target, (source,), tuple(self.buffers), tuple(self.scratch.items()),
                      tuple(self.launches), self.policy, tuple(self.limits))
