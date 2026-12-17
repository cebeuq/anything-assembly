"""Low-register, high-occupancy SM86 MoE kernels for small-M batched verify (M = 1..16).

Drop-in replacements, same ABI, grid and output bits:
  moe_w13_dedup_mma_cs       for moe_w13_dedup_mma       grid (16, MaxCh + ceil(M/16)), block 128
  moe_w2_dedup_mma_slots_cs  for moe_w2_dedup_mma_slots  grid (64, MaxCh + ceil(M/16)), block 128

Mix MoeOpt8Mixin into the batch PTXBuilder and call emit_all_moe_opt8(). This module imports
nothing. It needs only begin_kernel, emit, end_kernel, lbl and emit_fast_silu from the builder.

What differs from the originals:
  1. Weights never wait behind the X copy. There is one weight bank (4 W words + 4 scale words).
     The moment its last word is decoded, the next load is issued into the same registers, so the
     DRAM fetch overlaps two MMAs, both barriers and the X staging.
  2. X goes global -> shared with cp.async, so staging holds no data registers. Rows 8..15 issue
     no copies at all when a chunk has <= 8 rows, the usual case at small M.
  3. One ldmatrix.x4 replaces four ld.shared per MMA, with one 32-bit address register.
  4. Routed and shared W/S loads are .cs (evict-first), X and Inter loads are .ca.
  5. SortedMS is read straight from global memory, so smem holds nothing but X.

Shared memory: X[16 rows][136 f16], a 272 B stride, 4352 B, single stage.
CTAs per SM by register allocation: 40 regs -> 12, 48 -> 10, 56 -> 9, 64 -> 8, 72 -> 7.
"""

_CHUNK_PARAMS = [
    "    .param .u64 p_ChunkEid, .param .u64 p_ChunkOff, .param .u64 p_ChunkCnt,",
    "    .param .u64 p_SortedMS, .param .u64 p_NumChunks,",
]
_STRIDE = 272           # bytes per staged X row: 256 B of data + 16 B of skew
_SMEM = 16 * _STRIDE    # 4352 B
_HI = 8 * _STRIDE       # row r + 8


class MoeOpt8Mixin:
    # ---- addressing -------------------------------------------------------------------------
    def _mo8_lanes(self):
        """One warp owns 8 output columns (nt). gid is the MMA row, tid4 the column pair."""
        e = self.emit
        e("    mov.u32 %r_tid, %tid.x; mov.u32 %r_nb, %ctaid.x;")
        e("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31; mad.lo.u32 %r_nt, %r_nb, 4, %r_wid;")
        e("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")

    def _mo8_weight_offset(self, nt_bytes, lane_bytes, eid_bytes=0):
        """%r_wo = byte offset of this lane's W words at kt = 0. A layer's W is <= 256 MB."""
        e = self.emit
        e(f"    mul.lo.u32 %r_wo, %r_nt, {nt_bytes}; mad.lo.u32 %r_wo, %r_lane, {lane_bytes}, %r_wo;")
        if eid_bytes:
            e(f"    mad.lo.u32 %r_wo, %r_eid, {eid_bytes}, %r_wo;")

    def _mo8_stage_setup(self, pitch, gathered, ms_shift=0):
        """Per-thread X staging state: 16 threads per row, rows r and r + 8, 16 B each.

        gathered: the row index comes from SortedMS[off + r] >> ms_shift, else it is m0 + r.
        Rows past the chunk are zeroed once here and never written again.
        %r_x0 and %r_x8 are byte offsets into X.
        """
        e = self.emit
        e("    shr.u32 %r_row, %r_tid, 4; and.b32 %r_col, %r_tid, 15; shl.b32 %r_col, %r_col, 4;")
        e("    mov.u64 %rd_sm, smem; cvt.u32.u64 %r_sm, %rd_sm;")
        e(f"    mad.lo.u32 %r_dst, %r_row, {_STRIDE}, %r_col; add.u32 %r_dst, %r_dst, %r_sm;")
        # ldmatrix.x4: lanes 0-7 -> a0, 8-15 -> a1 (rows + 8), 16-23 -> a2 (k + 8), 24-31 -> a3
        e(f"    and.b32 %r_t0, %r_lane, 15; mad.lo.u32 %r_ldm, %r_t0, {_STRIDE}, %r_sm;")
        e("    shr.u32 %r_t0, %r_lane, 4; mad.lo.u32 %r_ldm, %r_t0, 16, %r_ldm;")
        e("    mov.u32 %r_zero, 0;")
        for hi in (0, 8):
            live = f"%p_v{hi}"
            e(f"    add.u32 %r_t0, %r_row, {hi}; setp.lt.u32 {live}, %r_t0, %r_rows; mov.u32 %r_x{hi}, 0;")
            e(f"    @!{live} st.shared.v4.u32 [%r_dst+{_HI if hi else 0}], {{%r_zero, %r_zero, %r_zero, %r_zero}};")
            if gathered:
                e("    add.u32 %r_t0, %r_t0, %r_off; ld.param.u64 %rd_t, [p_SortedMS];")
                e(f"    mad.wide.u32 %rd_t, %r_t0, 4, %rd_t; @{live} ld.global.ca.u32 %r_x{hi}, [%rd_t];")
            else:
                e(f"    @{live} add.u32 %r_x{hi}, %r_t0, %r_m0;")
        if gathered:
            # Fence only: without it ptxas sinks the first W and scale loads below these loads.
            e("    bar.sync 0;")
        for hi in (0, 8):
            if ms_shift:
                e(f"    shr.u32 %r_x{hi}, %r_x{hi}, {ms_shift};")
            e(f"    mad.lo.u32 %r_x{hi}, %r_x{hi}, {pitch}, %r_col;")

    # ---- weight bank ------------------------------------------------------------------------
    def _mo8_load(self, bank, w_add=0, s_add=0, guard="", scales=True):
        """Issue one bank load in place. Both addresses come from the single offset %r_wo.

        nv: 512 B of W and 64 B of S per tile, 16 B per lane and per column pair. Offsets are
            multiples of 16, so S = (wo >> 3) with its low 6 bits taken from wo (tid4 * 16).
        w8: 1024 B of W and 16 B of S per tile, 32 B per lane and 4 B per column pair, so
            S = (wo >> 6) with its low 4 bits taken from wo >> 3 (tid4 * 4).
        """
        e = self.emit
        fmt, w_param, s_param = bank
        e(f"    ld.param.u64 %rd_t, [{w_param}]; mad.wide.u32 %rd_t, %r_wo, 1, %rd_t;")
        e(f"    {guard}ld.global.cs.v4.u32 {{%r_w0, %r_w1, %r_w2, %r_w3}}, [%rd_t+{w_add}];")
        if not scales:
            return
        if fmt == "nv":
            e("    shr.u32 %r_t0, %r_wo, 3; lop3.b32 %r_t0, %r_wo, %r_t0, 63, 0xE4;")
            dst = "v4.u32 {%r_s0a, %r_s0b, %r_s1a, %r_s1b}"
        else:
            e("    shr.u32 %r_t0, %r_wo, 6; shr.u32 %r_t1, %r_wo, 3; lop3.b32 %r_t0, %r_t1, %r_t0, 15, 0xE4;")
            dst = "u32 %r_s0a"
        e(f"    ld.param.u64 %rd_t, [{s_param}]; mad.wide.u32 %rd_t, %r_t0, 1, %rd_t;")
        e(f"    {guard}ld.global.cs.{dst}, [%rd_t+{s_add}];")

    def _mo8_mma(self, k):
        self.emit(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r_a0, %r_a1, %r_a2, %r_a3}}, [%r_ldm+{32 * k}];")
        self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f_c0,%f_c1,%f_c2,%f_c3}, "
                  "{%r_a0,%r_a1,%r_a2,%r_a3}, {%r_b0,%r_b1}, {%f_c0,%f_c1,%f_c2,%f_c3};")

    def _mo8_zero(self, regs):
        self.emit("    " + " ".join(f"mov.f32 {r}, 0f00000000;" for r in regs))

    def _mo8_scale_acc(self, acc, s0, s1):
        for i, s in enumerate((s0, s1, s0, s1)):
            self.emit(f"    fma.rn.f32 {acc[i]}, %f_c{i}, {s}, {acc[i]};")

    def _mo8_e2m1_mag(self, word):
        """%r_mlo, %r_mhi = FP16 high bytes of |nibbles 0-3| and |nibbles 4-7|, by byte lookup of
        the 3-bit code in {0, .5, 1, 1.5, 2, 3, 4, 6}. %r_word keeps the sign bits."""
        e = self.emit
        e(f"    mov.b32 %r_word, {word}; and.b32 %r_t0, %r_word, 0x77777777; shr.u32 %r_t1, %r_t0, 16;")
        e("    prmt.b32 %r_mlo, %r_clo, %r_chi, %r_t0; prmt.b32 %r_mhi, %r_clo, %r_chi, %r_t1;")

    def _mo8_e2m1_slice(self, sub):
        """%r_b0, %r_b1 = signed FP16 pairs (n, n + 4) for n = 2*sub, 2*sub + 1.

        Magnitude bytes are below 0x80, so selector 8 + i (replicate the sign of byte i) reads as a
        zero byte and one prmt builds the whole pair. Zero keeps its sign: code 8 decodes to -0.0.
        """
        for b in (0, 1):
            n = 2 * sub + b
            sign = "%r_word"
            if n < 3:
                sign = "%r_sgn"
                self.emit(f"    shl.b32 %r_sgn, %r_word, {12 - 4 * n};")
            self.emit(f"    prmt.b32 %r_b{b}, %r_mlo, %r_mhi, 0x{n + 4}8{n}8; "
                      f"lop3.b32 %r_b{b}, %r_b{b}, {sign}, 0x80008000, 0xF8;")

    # Both tile emitters stop where the weight bank is dead and return the code that finishes the
    # tile, so the caller can issue the next bank load in between.
    def _mo8_tile_nv(self, acc):
        """One K = 128 NVFP4 tile: 8 slices, a fresh accumulator and an E4M3 scale per slice."""
        e = self.emit

        def slices(p):
            for sub in (0, 1):
                self._mo8_e2m1_slice(sub)
                self._mo8_zero([f"%f_c{i}" for i in range(4)])
                self._mo8_mma(2 * p + sub)
                e(f"    cvt.f32.f16 %f_s0, %h_0{sub}; cvt.f32.f16 %f_s1, %h_1{sub};")
                self._mo8_scale_acc(acc, "%f_s0", "%f_s1")

        for p in range(4):
            half, sel = "ab"[p // 2], ("0x4140", "0x4342")[p % 2]
            for row in (0, 1):
                e(f"    prmt.b32 %r_ts{row}, %r_s{row}{half}, 0, {sel}; shl.b32 %r_ts{row}, %r_ts{row}, 7;")
                e(f"    mul.f16x2 %r_ts{row}, %r_ts{row}, %r_c256; mov.b32 {{%h_{row}0, %h_{row}1}}, %r_ts{row};")
            self._mo8_e2m1_mag(f"%r_w{p}")
            if p < 3:
                slices(p)
        return lambda: slices(3)

    def _mo8_tile_w8(self, acc, bank, w_add):
        """One K = 128 W8 tile: 8 slices into one accumulator, one BF16 scale per column."""
        e = self.emit
        self._mo8_zero([f"%f_c{i}" for i in range(4)])
        for k in range(8):
            for b, sel in enumerate(("0x5150", "0x5352")):
                e(f"    prmt.b32 %r_b{b}, %r_w{k % 4}, %r_c6400, {sel}; sub.f16x2 %r_b{b}, %r_b{b}, %r_c6480;")
            if k == 3:
                self._mo8_load(bank, w_add + 16, scales=False)
            if k < 7:
                self._mo8_mma(k)
        e("    shl.b32 %r_t0, %r_s0a, 16; mov.b32 %f_s0, %r_t0;")
        e("    and.b32 %r_t0, %r_s0a, 0xFFFF0000; mov.b32 %f_s1, %r_t0;")

        def finish():
            self._mo8_mma(7)
            self._mo8_scale_acc(acc, "%f_s0", "%f_s1")
        return finish

    def _mo8_k_loop(self, bank, x_param, k_tiles, accs, w_up=0, s_up=0):
        """Run all K tiles. accs holds one accumulator set, or two (gate, up) that share X."""
        e = self.emit
        nv = bank[0] == "nv"
        if nv:
            e("    mov.b32 %r_clo, 0x3E3C3800; mov.b32 %r_chi, 0x46444240; mov.b32 %r_c256, 0x5C005C00;")
        else:
            e("    mov.b32 %r_c6400, 0x64006400; mov.b32 %r_c6480, 0x64806480;")
        for acc in accs:
            self._mo8_zero(acc)

        def stage_x():
            for hi in (0, 8):
                e(f"    add.u32 %r_t0, %r_x{hi}, %r_k; ld.param.u64 %rd_t, [{x_param}];")
                e("    mad.wide.u32 %rd_t, %r_t0, 1, %rd_t;")
                e(f"    @%p_v{hi} cp.async.ca.shared.global [%r_dst+{_HI if hi else 0}], [%rd_t], 16;")
            e("    cp.async.wait_all;")
            e("    bar.sync 0;")

        loop, done = self.lbl("mo8_k"), self.lbl("mo8_done")
        e("    mov.u32 %r_k, 0; setp.ne.u32 %p_live, %r_rows, 0;")
        stage_x()
        # The label sits after the staging barrier on purpose. In a single block ptxas hoists the
        # W decode above the copies, and every X copy then waits for DRAM.
        e(f"{loop}:")
        e(f"    add.u32 %r_k, %r_k, 256; setp.lt.u32 %p_more, %r_k, {256 * k_tiles};")
        for i, acc in enumerate(accs):
            finish = self._mo8_tile_nv(acc) if nv else self._mo8_tile_w8(acc, bank, i * w_up)
            # Keep both loads predicated. A predicated load merges with the old value, so ptxas has
            # to reuse the bank. Otherwise it hoists the load into a second bank or peels the first
            # tile, and spills at 40 registers. %p_live (rows > 0) is always true.
            if i < len(accs) - 1:
                self._mo8_load(bank, w_up, s_up, guard="@%p_live ")
            else:
                e(f"    add.u32 %r_wo, %r_wo, {512 if nv else 1024};")
                self._mo8_load(bank, guard="@%p_more ")
            finish()
        e(f"    @!%p_more bra {done};")
        e("    bar.sync 0;")     # every warp is done with this X tile
        stage_x()
        e(f"    bra {loop};")
        e(f"{done}:")

    # ---- kernel skeleton --------------------------------------------------------------------
    def _mo8_begin(self, name, params, maxnreg):
        head = [f".visible .entry {name}("] + params + [")", ".reqntid 128, 1, 1"]
        if maxnreg:
            head.append(f".maxnreg {maxnreg}")
        self.begin_kernel(head + ["{"], smem_bytes=_SMEM)
        e = self.emit
        shared, done = self.lbl("mo8_shared"), self.lbl("mo8_exit")
        e("    mov.u32 %r_ch, %ctaid.y; ld.param.u32 %r_maxch, [p_MaxCh];")
        e(f"    setp.ge.u32 %p_sh, %r_ch, %r_maxch; @%p_sh bra {shared};")
        # Idle chunk slots (NumChunks <= ch < MaxCh) leave after this single load.
        e("    ld.param.u64 %rd_t, [p_NumChunks]; ld.global.ca.u32 %r_nch, [%rd_t];")
        e(f"    setp.ge.u32 %p_idle, %r_ch, %r_nch; @%p_idle bra {done};")
        return shared, done

    def _mo8_chunk(self):
        e = self.emit
        for dst, param in (("%r_eid", "p_ChunkEid"), ("%r_off", "p_ChunkOff"), ("%r_rows", "p_ChunkCnt")):
            e(f"    ld.param.u64 %rd_t, [{param}]; mad.wide.u32 %rd_t, %r_ch, 4, %rd_t; ld.global.ca.u32 {dst}, [%rd_t];")

    def _mo8_shared_rows(self):
        e = self.emit
        e("    ld.param.u32 %r_M, [p_M]; sub.u32 %r_m0, %r_ch, %r_maxch; shl.b32 %r_m0, %r_m0, 4; sub.u32 %r_rows, %r_M, %r_m0;")

    def _mo8_rederive(self, gathered):
        """Recompute chunk and lane indices after the K loop, so the loop does not hold them."""
        if gathered:
            self._mo8_chunk()
        else:
            self._mo8_shared_rows()
        self._mo8_lanes()

    def _mo8_out_row(self, hi, done, gathered):
        """%r_ms = output row of MMA row gid + hi. Leaves the kernel past the last live row."""
        e = self.emit
        e(f"    add.u32 %r_lr, %r_gid, {hi}; setp.ge.u32 %p_end, %r_lr, %r_rows; @%p_end bra {done};")
        if gathered:
            e("    add.u32 %r_lr, %r_lr, %r_off; ld.param.u64 %rd_t, [p_SortedMS];")
            e("    mad.wide.u32 %rd_t, %r_lr, 4, %rd_t; ld.global.ca.u32 %r_ms, [%rd_t];")
        else:
            e("    add.u32 %r_ms, %r_lr, %r_m0;")

    def _mo8_f32_at(self, dst, param, index):
        self.emit(f"    ld.param.u64 %rd_t, [{param}]; mad.wide.u32 %rd_t, {index}, 4, %rd_t; ld.global.ca.f32 {dst}, [%rd_t];")

    # =========================================================================
    # 1. W13 (gate + up) + SiLU, same ABI as moe_w13_dedup_mma
    #    W13[256, 128 nt, 16 kt, 32 lanes, 4 u32], S13[256, 128, 16, 8, 8 u8], up = nt + 64
    #    Routed -> MoEOut[ms, 512] f16, shared (ch >= MaxCh) -> ShOut[m, 512] f16
    # =========================================================================
    def emit_moe_w13_dedup_mma_cs(self, name="moe_w13_dedup_mma_cs", maxnreg=40):
        e = self.emit
        gate = [f"%f_g{i}" for i in range(4)]
        up = [f"%f_u{i}" for i in range(4)]
        shared, done = self._mo8_begin(name, [
            "    .param .u64 p_W13, .param .u64 p_S13, .param .u64 p_S2G, .param .u64 p_S2U,",
            "    .param .u64 p_X,",
            *_CHUNK_PARAMS,
            "    .param .u64 p_MoEOut,",
            "    .param .u64 p_ShW, .param .u64 p_ShS, .param .u64 p_ShOut,",
            "    .param .u32 p_M, .param .u32 p_MaxCh",
        ], maxnreg)

        def epilogue(gathered, out):
            self._mo8_rederive(gathered)
            if gathered:
                self._mo8_f32_at("%f_s2g", "p_S2G", "%r_eid")
                self._mo8_f32_at("%f_s2u", "p_S2U", "%r_eid")
            e("    shl.b32 %r_oc, %r_nt, 3; mad.lo.u32 %r_oc, %r_tid4, 2, %r_oc;")
            for hi in (0, 8):
                self._mo8_out_row(hi, done, gathered)
                for j in range(2):
                    g, u = gate[hi // 4 + j], up[hi // 4 + j]
                    if gathered:
                        e(f"    mul.f32 {g}, {g}, %f_s2g; mul.f32 {u}, {u}, %f_s2u;")
                    self.emit_fast_silu("%f_ac", g, "%f_tm")
                    e(f"    mul.f32 %f_ac, %f_ac, {u}; cvt.rn.f16.f32 %h_o{j}, %f_ac;")
                e("    mov.b32 %r_o01, {%h_o0, %h_o1}; mad.lo.u32 %r_oi, %r_ms, 512, %r_oc;")
                e(f"    ld.param.u64 %rd_t, [{out}]; mad.wide.u32 %rd_t, %r_oi, 2, %rd_t;")
                e("    st.global.wb.u32 [%rd_t], %r_o01;")
            e(f"    bra {done};")

        self._mo8_chunk()
        self._mo8_lanes()
        self._mo8_weight_offset(8192, 16, 1048576)
        bank = ("nv", "p_W13", "p_S13")
        self._mo8_load(bank)
        self._mo8_stage_setup(4096, True, ms_shift=3)
        self._mo8_k_loop(bank, "p_X", 16, (gate, up), 524288, 65536)
        epilogue(True, "p_MoEOut")

        e(f"{shared}:")
        self._mo8_shared_rows()
        e(f"    setp.ge.u32 %p_idle, %r_m0, %r_M; @%p_idle bra {done};")
        self._mo8_lanes()
        self._mo8_weight_offset(16384, 32)
        bank = ("w8", "p_ShW", "p_ShS")
        self._mo8_load(bank)
        self._mo8_stage_setup(4096, False)
        self._mo8_k_loop(bank, "p_X", 16, (gate, up), 1048576, 16384)
        epilogue(False, "p_ShOut")
        e(f"{done}:")
        e("    ret;")
        self.end_kernel()

    # =========================================================================
    # 2. W2 -> per-slot rows, same ABI as moe_w2_dedup_mma_slots
    #    W2[256, 256 nt, 4 kt, 32 lanes, 4 u32], S2[256, 256, 4, 8, 8 u8]
    #    Routed -> Slots[m*9 + slot, 2048] * TopkW * T2, shared -> Slots[m*9 + 8, 2048] * ShGate
    # =========================================================================
    def emit_moe_w2_dedup_mma_slots_cs(self, name="moe_w2_dedup_mma_slots_cs", maxnreg=40):
        e = self.emit
        acc = [f"%f_acc{i}" for i in range(4)]
        shared, done = self._mo8_begin(name, [
            "    .param .u64 p_W2, .param .u64 p_S2, .param .u64 p_T2,",
            "    .param .u64 p_ShW, .param .u64 p_ShS,",
            "    .param .u64 p_Inter, .param .u64 p_ShInter,",
            *_CHUNK_PARAMS,
            "    .param .u64 p_TopkW, .param .u64 p_ShGate, .param .u64 p_Slots,",
            "    .param .u32 p_M, .param .u32 p_MaxCh",
        ], maxnreg)

        def epilogue(gathered):
            self._mo8_rederive(gathered)
            if gathered:
                self._mo8_f32_at("%f_s2d", "p_T2", "%r_eid")
            e("    shl.b32 %r_oc, %r_nt, 3; mad.lo.u32 %r_oc, %r_tid4, 2, %r_oc;")
            for hi in (0, 8):
                self._mo8_out_row(hi, done, gathered)
                self._mo8_f32_at("%f_wt", "p_TopkW" if gathered else "p_ShGate", "%r_ms")
                if gathered:
                    # ms = m*8 + slot, so m*9 + slot = ms + (ms >> 3)
                    e("    mul.f32 %f_wt, %f_wt, %f_s2d; shr.u32 %r_t0, %r_ms, 3; add.u32 %r_ms, %r_ms, %r_t0;")
                else:
                    e("    mad.lo.u32 %r_ms, %r_ms, 9, 8;")
                a0, a1 = acc[hi // 4:hi // 4 + 2]
                e(f"    mul.f32 {a0}, {a0}, %f_wt; mul.f32 {a1}, {a1}, %f_wt;")
                e("    ld.param.u64 %rd_t, [p_Slots]; mad.wide.u32 %rd_t, %r_ms, 8192, %rd_t;")
                e(f"    mad.wide.u32 %rd_t, %r_oc, 4, %rd_t; st.global.wb.v2.f32 [%rd_t], {{{a0}, {a1}}};")
            e(f"    bra {done};")

        self._mo8_chunk()
        self._mo8_lanes()
        self._mo8_weight_offset(2048, 16, 524288)
        bank = ("nv", "p_W2", "p_S2")
        self._mo8_load(bank)
        self._mo8_stage_setup(1024, True)
        self._mo8_k_loop(bank, "p_Inter", 4, (acc,))
        epilogue(True)

        e(f"{shared}:")
        self._mo8_shared_rows()
        e(f"    setp.ge.u32 %p_idle, %r_m0, %r_M; @%p_idle bra {done};")
        self._mo8_lanes()
        self._mo8_weight_offset(4096, 32)
        bank = ("w8", "p_ShW", "p_ShS")
        self._mo8_load(bank)
        self._mo8_stage_setup(1024, False)
        self._mo8_k_loop(bank, "p_ShInter", 4, (acc,))
        epilogue(False)
        e(f"{done}:")
        e("    ret;")
        self.end_kernel()

    def emit_all_moe_opt8(self):
        self.emit_moe_w13_dedup_mma_cs()
        self.emit_moe_w2_dedup_mma_slots_cs()
