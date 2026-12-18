"""PTX 8.0 primitives for cooperative, one-dimensional SM 80–90 grids.

Pass an emit(line) callback, PTX operands without brackets and unique label
prefixes. Every thread in a CTA must participate in each CTA collective.
Counters are distinct, naturally aligned global u32 words, initially zero.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import permutations

Emit = Callable[[str], None]


def _check_operands(label: str, *regs: str) -> None:
    if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", label):
        raise ValueError("expected a PTX label prefix")
    if any(not isinstance(r, str) or not re.fullmatch(r"%?[A-Za-z_$][A-Za-z0-9_$]*", r) for r in regs):
        raise ValueError("expected PTX register names")
    if len(set(regs)) != len(regs):
        raise ValueError("use distinct registers for inputs, outputs and scratch")


def emit_grid_barrier_acq_rel(
    emit: Emit, *, sense_reg: str, flag_ptr_reg: str, n_ctas_reg: str, tid_reg: str,
    tmp_u32: tuple[str, str], pred: str, label: str,
) -> None:
    """Publish CTA writes and wait for the whole cooperative grid with one atomic per CTA.

    Launch all N > 0 CTAs concurrently resident. All must reach the same barriers
    in the same order. Initialize thread zero's private sense_reg and the shared
    global counter to zero once. Preserve them across rounds, with no other writers.
    Round r (one-based) waits for r*N, so at most floor(0xffffffff / N) rounds
    are legal before reinitializing both between launches. A fast CTA can already
    have arrived at r+1 when a slow one completes its acquire for r.
    """
    if not isinstance(tmp_u32, tuple) or len(tmp_u32) != 2:
        raise ValueError("expected two u32 scratch registers")
    _check_operands(label, sense_reg, flag_ptr_reg, n_ctas_reg, tid_reg, *tmp_u32, pred)
    old, seen = tmp_u32
    emit("    bar.sync 0;")
    emit(f"    setp.ne.u32 {pred}, {tid_reg}, 0;")
    emit(f"    @{pred} bra {label}_done;")
    emit(f"    add.u32 {sense_reg}, {sense_reg}, {n_ctas_reg};")
    emit(f"    atom.global.release.gpu.add.u32 {old}, [{flag_ptr_reg}], 1;")
    emit(f"{label}_spin:")
    emit(f"    ld.global.acquire.gpu.u32 {seen}, [{flag_ptr_reg}];")
    emit(f"    setp.lt.u32 {pred}, {seen}, {sense_reg};")
    emit(f"    @{pred} bra {label}_spin;")
    emit(f"{label}_done:")
    emit("    bar.sync 0;")


def emit_ordered_splitk_arrive(
    emit: Emit, *, cnt_ptr_reg: str, sk_reg: str, tid_reg: str, tmp_u32: str,
    pred_last: str, label: str,
) -> None:
    """Elect one reducer CTA after sk_reg > 0 CTAs publish disjoint partials.

    Each contributor writes its own split-indexed slot before arriving once.
    The winning thread acquires earlier publications through the atomic chain.
    The CTA barrier OR broadcasts its vote to every warp. Only the winning
    CTA reduces the slots, in increasing split order regardless of arrival.
    """
    _check_operands(label, cnt_ptr_reg, sk_reg, tid_reg, tmp_u32, pred_last)
    emit("    bar.sync 0;")
    emit(f"    setp.eq.u32 {pred_last}, {tid_reg}, 0;")
    emit(f"    @!{pred_last} bra {label}_vote;")
    emit(f"    atom.global.acq_rel.gpu.add.u32 {tmp_u32}, [{cnt_ptr_reg}], 1;")
    emit(f"    add.u32 {tmp_u32}, {tmp_u32}, 1;")
    emit(f"    setp.eq.u32 {pred_last}, {tmp_u32}, {sk_reg};")
    emit(f"{label}_vote:")
    emit(f"    bar.red.or.pred {pred_last}, 0, {pred_last};")


def emit_ordered_splitk_reset(
    emit: Emit, *, cnt_ptr_reg: str, tid_reg: str, pred_last: str, label: str,
) -> None:
    """Consume pred_last after reduction and release the winning CTA's counter.

    Before reusing slots or the counter, all contributors must synchronize with
    the winner, e.g. via emit_grid_barrier_acq_rel. Losers do not wait here.
    """
    _check_operands(label, cnt_ptr_reg, tid_reg, pred_last)
    emit(f"    @!{pred_last} bra {label}_reset_done;")
    emit("    bar.sync 0;")
    emit(f"    setp.eq.u32 {pred_last}, {tid_reg}, 0;")
    emit(f"    @{pred_last} st.global.release.gpu.u32 [{cnt_ptr_reg}], 0;")
    emit("    bar.sync 0;")
    emit(f"{label}_reset_done:")


def emit_persistent_tile_loop(
    emit: Emit, *, tile_reg: str, total_tiles_reg: str, ctaid_reg: str, nctaid_reg: str,
    pred: str, label: str, body_fn: Callable[[], None], dynamic: bool = False,
    work_ctr_ptr_reg: str | None = None, smem_u32_addr: str | None = None,
) -> None:
    """Emit a static grid stride or one relaxed work claim per CTA per iteration.

    body_fn() emits the body once and must preserve tile_reg and the loop inputs.
    Dynamic mode uses one dedicated aligned shared word per CTA. Work assignments
    may vary, so index outputs by tile. The zeroed work counter ends at total_tiles
    + nctaid (one failed claim per CTA), which must be <= 0xffffffff. Grid
    barriers belong outside loops with possibly unequal iteration counts.
    """
    if not callable(body_fn) or type(dynamic) is not bool:
        raise ValueError("expected a body callback and boolean dynamic flag")
    # A single-tile-per-CTA pass can share total_tiles_reg and nctaid_reg.
    regs = (tile_reg, total_tiles_reg, ctaid_reg, pred)
    if nctaid_reg != total_tiles_reg:
        regs += (nctaid_reg,)
    if dynamic:
        if not work_ctr_ptr_reg or not isinstance(smem_u32_addr, str) or not re.fullmatch(
            r"(?:%?[A-Za-z_$][A-Za-z0-9_$]*(?:\s*\+\s*\d+)?|\d+)", smem_u32_addr
        ):
            raise ValueError("dynamic work needs work_ctr_ptr_reg and smem_u32_addr")
        regs += (work_ctr_ptr_reg,)
        base, _, offset = smem_u32_addr.partition("+")
        if base.strip() in (tile_reg, pred):
            raise ValueError("shared address must survive the work claim")
        if (base.isdigit() and int(base) % 4) or (offset and int(offset) % 4):
            raise ValueError("expected a four-byte aligned shared word")
    _check_operands(label, *regs)
    if not dynamic:
        emit(f"    mov.u32 {tile_reg}, {ctaid_reg};")
    emit(f"{label}_loop:")
    if dynamic:
        emit(f"    mov.u32 {tile_reg}, %tid.x;")
        emit(f"    setp.eq.u32 {pred}, {tile_reg}, 0;")
        emit(f"    @{pred} atom.global.relaxed.gpu.add.u32 {tile_reg}, [{work_ctr_ptr_reg}], 1;")
        emit(f"    @{pred} st.shared.u32 [{smem_u32_addr}], {tile_reg};")
        emit("    bar.sync 0;")
        emit(f"    ld.shared.u32 {tile_reg}, [{smem_u32_addr}];")
        emit("    bar.sync 0;")  # All warps must have read the ticket before reuse.
    emit(f"    setp.ge.u32 {pred}, {tile_reg}, {total_tiles_reg};")
    emit(f"    @{pred} bra {label}_done;")
    body_fn()
    if dynamic:
        emit(f"    bra {label}_loop;")
    else:
        emit(f"    add.u32 {tile_reg}, {tile_reg}, {nctaid_reg};")
        emit(f"    setp.lt.u32 {pred}, {tile_reg}, {nctaid_reg};")  # u32 wrap
        emit(f"    @!{pred} bra {label}_loop;")
    emit(f"{label}_done:")


def emit_evict_load_ptx(policy: str, width_bits: int = 128) -> str:
    """Return the cache suffix only, before the caller's scalar/vector type.

    ca, cv, lu and L2 prefetch sizes are load-only, wb and wt are store-only.
    cg and cs work for either. Prefetch size is independent of operand width.
    """
    if type(width_bits) is not int or width_bits not in (8, 16, 32, 64, 128):
        raise ValueError("expected an 8, 16, 32, 64 or 128 bit access")
    if policy not in ("cs", "cg", "ca", "cv", "lu", "wb", "wt", "L2_128B", "L2_256B"):
        raise ValueError(f"unsupported cache policy {policy!r}")
    return "." + policy.replace("L2_", "L2::")


def emit_megakernel_smoke_ptx(sm: int = 86, n_ctas: int = 82) -> str:
    """Emit a cooperative launch for (n_ctas, 1, 1) blocks of 128 threads.

    Pass three zeroed u32s (barrier, split, work) and a separate n_ctas+1
    word buffer. Static then dynamic passes produce data[i] = i+2. The last
    CTA writes their sum modulo 2**32 at data[n_ctas]. Final counters are
    (2*n_ctas, 0, 2*n_ctas). Launch only if the entire grid fits concurrently.
    """
    if type(sm) is not int or sm not in (80, 86, 87, 89, 90):
        raise ValueError("expected SM 80, 86, 87, 89 or 90")
    if type(n_ctas) is not int or not 1 <= n_ctas <= 0x7fffffff:
        raise ValueError("expected 1..2147483647 CTAs")
    lines = [
        ".version 8.0", f".target sm_{sm}", ".address_size 64", "",
        ".visible .entry aasm_megakernel_smoke(",
        "    .param .u64 counters_ptr, .param .u64 data_ptr",
        ")", ".reqntid 128, 1, 1", "{",
        "    .shared .align 4 .u32 ticket;",
        "    .reg .pred %p, %last, %leader;",
        "    .reg .u32 %t, %b, %n, %tile, %target, %old, %seen, %val, %sum;",
        "    .reg .u64 %grid, %split, %work, %data, %addr;",
        "    mov.u32 %t, %tid.x;",
        "    mov.u32 %b, %ctaid.x;",
        "    mov.u32 %n, %nctaid.x;",
        f"    setp.ne.u32 %p, %n, {n_ctas};",
        "    @%p ret;",
        "    ld.param.u64 %grid, [counters_ptr];",
        "    add.u64 %split, %grid, 4;",
        "    add.u64 %work, %grid, 8;",
        "    ld.param.u64 %data, [data_ptr];",
        "    mov.u32 %target, 0;",
        "    setp.eq.u32 %leader, %t, 0;",
    ]
    emit = lines.append

    def barrier(label: str) -> None:
        emit_grid_barrier_acq_rel(
            emit, sense_reg="%target", flag_ptr_reg="%grid", n_ctas_reg="%n",
            tid_reg="%t", tmp_u32=("%old", "%seen"), pred="%p", label=label,
        )

    def write_tile() -> None:
        emit("    mad.wide.u32 %addr, %tile, 4, %data;")
        emit("    add.u32 %val, %tile, 1;")
        emit(f"    @%leader st.global{emit_evict_load_ptx('wb', 32)}.u32 [%addr], %val;")

    def increment_tile() -> None:
        emit("    mad.wide.u32 %addr, %tile, 4, %data;")
        emit(f"    @%leader ld.global{emit_evict_load_ptx('cg', 32)}.u32 %val, [%addr];")
        emit("    @%leader add.u32 %val, %val, 1;")
        emit("    @%leader st.global.u32 [%addr], %val;")

    emit_persistent_tile_loop(
        emit, tile_reg="%tile", total_tiles_reg="%n", ctaid_reg="%b",
        nctaid_reg="%n", pred="%p", label="init", body_fn=write_tile,
    )
    barrier("ready")
    emit_persistent_tile_loop(
        emit, tile_reg="%tile", total_tiles_reg="%n", ctaid_reg="%b",
        nctaid_reg="%n", pred="%p", label="update", body_fn=increment_tile,
        dynamic=True, work_ctr_ptr_reg="%work", smem_u32_addr="ticket",
    )
    emit_ordered_splitk_arrive(
        emit, cnt_ptr_reg="%split", sk_reg="%n", tid_reg="%t",
        tmp_u32="%old", pred_last="%last", label="partials",
    )
    emit("    @!%last bra reduced;")
    emit("    @!%leader bra reduced;")
    emit("    mov.u32 %tile, 0;")
    emit("    mov.u32 %sum, 0;")
    emit("reduce_loop:")
    emit("    mad.wide.u32 %addr, %tile, 4, %data;")
    emit(f"    ld.global{emit_evict_load_ptx('L2_128B', 32)}.u32 %val, [%addr];")
    emit("    add.u32 %sum, %sum, %val;")
    emit("    add.u32 %tile, %tile, 1;")
    emit("    setp.lt.u32 %p, %tile, %n;")
    emit("    @%p bra reduce_loop;")
    emit("    st.global.u32 [%addr+4], %sum;")
    emit("reduced:")
    emit_ordered_splitk_reset(
        emit, cnt_ptr_reg="%split", tid_reg="%t", pred_last="%last", label="partials",
    )
    barrier("finished")
    emit("    ret;")
    emit("}")
    return "\n".join(lines) + "\n"


def _valid_smoke(ptx: str, sm: int) -> bool:
    required = (
        f".target sm_{sm}", ".reqntid", ".shared ", "bar.sync 0;", "bar.red.or.pred",
        "atom.global.release.gpu.add.u32", "ld.global.acquire.gpu.u32",
        "atom.global.acq_rel.gpu.add.u32", "st.global.release.gpu.u32",
        "atom.global.relaxed.gpu.add.u32", "st.shared.u32", "ld.shared.u32",
        "ld.global.L2::128B.u32", "ret;",
    )
    labels = re.findall(r"(?m)^\s*(\w+):", ptx)
    branches = re.findall(r"\bbra\s+(\w+);", ptx)
    return (
        all(op in ptx for op in required)
        and ptx.count("{") == ptx.count("}") == 1 and ptx.index("{") < ptx.index("}")
        and len(set(labels)) == len(labels) and set(branches) <= set(labels)
        and not re.search(r"\b(?:atom|red)\.[\w.]*add\.f32\b", ptx)
    )


def _simulate_arrivals(n: int) -> int:
    """Try every arrival order over successive rounds, including late waiters."""
    grid = split = 0
    targets = [0] * n
    rounds = 0
    for order in permutations(range(n)):
        rounds += 1
        slots = [None] * n
        winners = []
        for cta in order:
            # Complete the previous acquire only now. Faster CTAs may have
            # incremented grid past this CTA's target in the meantime.
            if grid < targets[cta]:
                return 0
            slots[cta] = (rounds, cta)
            old = split
            split += 1
            if old + 1 == n:
                winners.append(cta)
                if slots != [(rounds, i) for i in range(n)]:
                    return 0
                split = 0
            targets[cta] += n
            grid += 1
            if (grid >= targets[cta]) != (cta == order[-1]):
                return 0
        if winners != [order[-1]] or split or targets != [grid] * n:
            return 0
    return rounds


def verify_megakernel_primitives() -> dict:
    """Check emitted instructions and all 153 arrival orders for grids of 1..5 CTAs."""
    targets = {f"sm_{sm}": _valid_smoke(emit_megakernel_smoke_ptx(sm), sm) for sm in (80, 86, 89)}
    rounds = sum(_simulate_arrivals(n) for n in range(1, 6))
    return {"ok": all(targets.values()) and rounds == 153, "targets": targets, "rounds": rounds}
