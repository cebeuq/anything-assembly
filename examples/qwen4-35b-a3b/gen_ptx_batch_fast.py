"""Additional deterministic SM86 kernels for the batched verifier and draft.

Mix BatchFastMixin into the batch PTXBuilder and call emit_all_batch_fast().
All shared allocations are static. The original packed weight layouts and
split-major partial strides are used throughout.
"""


def _vec(prefix, n=4, start=0):
    return "{" + ", ".join(f"%{prefix}{i}" for i in range(start, start + n)) + "}"


class BatchFastMixin:
    def _fast_begin(self, name, pointers, integers="", *, threads=128, smem=0, limit=None):
        args = [(arg, "u64", "rd") for arg in pointers.split()]
        args += [(arg, "u32", "r") for arg in integers.split()]
        params = ",\n".join(f"    .param .{ty} p_{arg}" for arg, ty, _ in args)
        header = [f".visible .entry {name}(", params, ")", f".reqntid {threads}, 1, 1"]
        if limit:
            header.append(f".maxnreg {limit}")
        self.begin_kernel(header + ["{"], smem_bytes=smem)
        for arg, ty, reg in args:
            self.emit(f"    ld.param.{ty} %{reg}_{arg}, [p_{arg}];")

    def _fast_lanes(self):
        self.emit("    mov.u32 %r_tid, %tid.x; mov.u32 %r_bx, %ctaid.x;")
        self.emit("    shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        self.emit("    shr.u32 %r_gid, %r_lane, 2; and.b32 %r_tid4, %r_lane, 3;")

    def _fast_sm(self):
        self.emit("    cvta.shared.u64 %rd_generic, smem; cvta.to.shared.u64 %rd_base, %rd_generic;")
        self.emit("    cvt.u32.u64 %r_sm, %rd_base;")

    def _fast_zero(self, prefix, n=4):
        for i in range(n):
            self.emit(f"    mov.f32 %f_{prefix}{i}, 0f00000000;")

    def _fast_sum(self, reg, offsets=(16, 8, 4, 2, 1)):
        for off in offsets:
            self.emit(f"    shfl.sync.bfly.b32 %f_shuf, {reg}, {off}, 31, 0xffffffff;")
            self.emit(f"    add.rn.f32 {reg}, {reg}, %f_shuf;")

    def _fast_bf_pair(self, word, lo, hi):
        self.emit(f"    shl.b32 %r_low, {word}, 16; mov.b32 {lo}, %r_low;")
        self.emit(f"    and.b32 %r_high, {word}, 0xffff0000; mov.b32 {hi}, %r_high;")

    # One warp covers 8 output columns. Each K tile spans 128 inputs.
    def _fast_weight_base(self, fmt, w="%rd_W", s="%rd_S"):
        wb, sb = (1024, 16) if fmt == "w8" else (512, 64)
        self.emit("    mad.lo.u32 %r_tile, %r_nt, %r_KT, %r_kt;")
        self.emit(f"    mul.wide.u32 %rd_wo, %r_tile, {wb}; mul.wide.u32 %rd_wl, %r_lane, {wb//32};")
        self.emit(f"    mul.wide.u32 %rd_so, %r_tile, {sb}; mul.wide.u32 %rd_sl, %r_tid4, {sb//4};")
        self.emit(f"    add.u64 %rd_wp, {w}, %rd_wo; add.u64 %rd_wp, %rd_wp, %rd_wl;")
        self.emit(f"    add.u64 %rd_sp, {s}, %rd_so; add.u64 %rd_sp, %rd_sp, %rd_sl;")

    def _fast_weights(self, fmt, bank="", pred="", tile=0):
        wb, sb = (1024, 16) if fmt == "w8" else (512, 64)
        guard = f"@{pred} " if pred else ""
        for offset in range(0, wb // 32, 16):
            vec = _vec(f"r_{bank}w", 4, offset // 4)
            self.emit(f"    {guard}ld.global.cs.v4.u32 {vec}, [%rd_wp+{tile*wb + offset}];")
        if fmt == "w8":
            self.emit(f"    {guard}ld.global.cs.u32 %r_{bank}s0, [%rd_sp+{tile*sb}];")
        else:
            self.emit(f"    {guard}ld.global.cs.v4.u32 {_vec('r_'+bank+'s')}, [%rd_sp+{tile*sb}];")

    def _fast_promote(self, fmt):
        nw, ns = {"w8": (8, 1), "w4": (4, 4), "nv": (4, 4), "lm": (4, 1)}[fmt]
        for part, size in (("w", nw), ("s", ns)):
            for i in range(size):
                self.emit(f"    mov.b32 %r_{part}{i}, %r_next{part}{i};")

    def _fast_unpack(self, fmt, word, half):
        for b in range(2):
            shift = 8 * half + 4 * b
            if fmt == "w8":
                sel = ("0x5150", "0x5352")[b]
                self.emit(f"    prmt.b32 %r_b{b}, {word}, 0x64006400, {sel};")
                self.emit(f"    sub.f16x2 %r_b{b}, %r_b{b}, %r_bias16;")
            elif fmt == "nv":
                # Each packed E2M1 pair becomes two signed half values.
                self.emit(f"    shl.b32 %r_sign, {word}, {12-shift};")
                self.emit("    and.b32 %r_sign, %r_sign, 0x80008000;")
                if shift == 12:
                    self.emit(f"    shr.u32 %r_mag, {word}, 3;")
                else:
                    self.emit(f"    shl.b32 %r_mag, {word}, {9-shift};")
                self.emit(f"    lop3.b32 %r_b{b}, %r_mag, 0x0e000e00, %r_sign, 0xea;")
                self.emit(f"    mul.f16x2 %r_b{b}, %r_b{b}, %r_nv16;")
            else:
                self.emit(f"    shr.u32 %r_bits, {word}, {shift};")
                self.emit(f"    lop3.b32 %r_b{b}, %r_bits, 0x000f000f, 0x64006400, 0xea;")
                self.emit(f"    sub.f16x2 %r_b{b}, %r_b{b}, %r_bias16;")

    def _fast_mma(self, fmt, acc="acc", bank=""):
        # FP32 accumulation resets at each scale boundary. W4 scales are
        # packed BF16 pairs per output column, NVFP4 scales are E4M3 bytes.
        group = {"w8": 8, "w4": 2, "nv": 1, "lm": 8}[fmt]
        if fmt == "nv":
            self.emit("    mov.b32 %r_nv16, 0x74007400; mov.b32 %r_nv256, 0x5c005c00;")
        else:
            bias = {"w8": "0x64806480", "w4": "0x64086408", "lm": "0x64006400"}[fmt]
            self.emit(f"    mov.b32 %r_bias16, {bias};")
        for k in range(8):
            if k % group == 0:
                self._fast_zero("c")
            if fmt == "lm":
                # X[kt, sixteen 16-byte vectors, row, word]. The two
                # unused high-row MMA inputs alias the low-row fragments.
                self.emit(f"    ld.shared.u32 %r_a0, [%r_ar0+{256*k}];")
                self.emit(f"    ld.shared.u32 %r_a2, [%r_ar0+{256*k+128}];")
                a = "{%r_a0,%r_a0,%r_a2,%r_a2}"
            else:
                self.emit_mma_load_a("%r_ar0", "%r_ar8", k)
                a = _vec("r_a")
            word = k if fmt == "w8" else k // 2
            self._fast_unpack(fmt, f"%r_{bank}w{word}", k % 2)
            self.emit("    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                      f"{_vec('f_c')}, {a}, {_vec('r_b', 2)}, {_vec('f_c')};")
            if (k + 1) % group:
                continue
            if fmt in ("w8", "lm"):
                self._fast_bf_pair(f"%r_{bank}s0", "%f_sc0", "%f_sc1")
            elif fmt == "w4":
                for col in range(2):
                    src = f"%r_{bank}s{col*2+k//4}"
                    if k % 4 == 1:
                        self.emit(f"    shl.b32 %r_bits, {src}, 16;")
                    else:
                        self.emit(f"    and.b32 %r_bits, {src}, 0xffff0000;")
                    self.emit(f"    mov.b32 %f_sc{col}, %r_bits;")
            elif k % 2 == 0:
                for col in range(2):
                    src = f"%r_{bank}s{col*2+k//4}"
                    sel = "0x4140" if k % 4 == 0 else "0x4342"
                    self.emit(f"    prmt.b32 %r_scale, {src}, 0, {sel}; shl.b32 %r_scale, %r_scale, 7;")
                    self.emit("    mul.f16x2 %r_scale, %r_scale, %r_nv256;")
                    self.emit(f"    mov.b32 {{%h_sc{col}, %h_sc{col+2}}}, %r_scale;")
            if fmt == "nv":
                for col in range(2):
                    self.emit(f"    cvt.f32.f16 %f_sc{col}, %h_sc{col+2*(k%2)};")
            if fmt == "lm":
                self.emit("    ld.shared.f32 %f_sx, [%r_sxp]; mul.rn.f32 %f_bias, %f_sx, 0fC2F10000;")
                for i in range(2):
                    self.emit(f"    fma.rn.f32 %f_c{i}, %f_c{i}, 0f41800000, %f_bias;")
            for i in range(2 if fmt == "lm" else 4):
                self.emit(f"    fma.rn.f32 %f_{acc}{i}, %f_c{i}, %f_sc{i%2}, %f_{acc}{i};")

    def _fast_stage_x(self, guard=""):
        # 16 threads per row, 8 rows per copy. No upper-half reads or
        # writes for a short tile. src-size zero pads other invalid rows.
        pred = f"@{guard} " if guard else ""
        if guard:
            self.emit(f"    and.pred %p_copyhi, {guard}, %p_hi;")
        hipred = "%p_copyhi" if guard else "%p_hi"
        self.emit(f"    {pred}cp.async.ca.shared.global [%r_dst], [%rd_x0], 16, %r_size0;")
        self.emit(f"    @{hipred} cp.async.ca.shared.global [%r_dst+2176], [%rd_x8], 16, %r_size8;")
        self.emit("    cp.async.commit_group;")

    def _fast_pipeline(self, fmt, *, gathered=False, gate_up=False):
        """Two X stages, one barrier per tile. kt < end on entry."""
        self.emit("    shr.u32 %r_mr, %r_tid, 4; and.b32 %r_mc, %r_tid, 15;")
        self.emit("    shl.b32 %r_mc, %r_mc, 4; mad.lo.u32 %r_xoff, %r_mr, 272, %r_mc;")
        self.emit("    add.u32 %r_xoff, %r_xoff, %r_sm; mov.u32 %r_dst, %r_xoff;")
        self.emit("    shl.b32 %r_col4, %r_tid4, 2; mad.lo.u32 %r_aoff, %r_gid, 272, %r_col4;")
        self.emit("    add.u32 %r_aoff, %r_aoff, %r_sm;")
        self.emit("    setp.gt.u32 %p_hi, %r_rows, 8; selp.u32 %r_gap, 2176, 0, %p_hi;")
        self.emit("    mad.lo.u32 %r_kbyte, %r_kt, 256, %r_mc; shl.b32 %r_pitch, %r_KT, 8;")
        for row in (0, 8):
            self.emit(f"    add.u32 %r_local, %r_mr, {row}; setp.lt.u32 %p_live, %r_local, %r_rows;")
            self.emit(f"    selp.u32 %r_size{row}, 16, 0, %p_live;")
            if gathered:
                self.emit("    mad.lo.u32 %r_msaddr, %r_local, 4, %r_sm; mov.u32 %r_row, 0;")
                self.emit("    @%p_live ld.shared.u32 %r_row, [%r_msaddr+8704];")
                if gate_up:
                    self.emit("    shr.u32 %r_row, %r_row, 3;")
            else:
                self.emit("    add.u32 %r_row, %r_local, %r_m0; @!%p_live mov.u32 %r_row, 0;")
            self.emit("    mul.wide.u32 %rd_xrow, %r_row, %r_pitch; cvt.u64.u32 %rd_kbyte, %r_kbyte;")
            self.emit(f"    add.u64 %rd_x{row}, %rd_X, %rd_xrow; add.u64 %rd_x{row}, %rd_x{row}, %rd_kbyte;")
        self._fast_stage_x()
        self._fast_weights(fmt)
        loop = self.lbl("db_k")
        self.emit("    mov.u32 %r_stage, 0;")
        self.emit(f"{loop}:")
        self.emit("    add.u32 %r_ar0, %r_aoff, %r_stage; add.u32 %r_ar8, %r_ar0, %r_gap;")
        self.emit("    xor.b32 %r_stage, %r_stage, 4352; add.u32 %r_dst, %r_xoff, %r_stage;")
        self.emit("    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, %r_end;")
        self.emit("    add.u64 %rd_x0, %rd_x0, 256; add.u64 %rd_x8, %rd_x8, 256;")
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self._fast_stage_x("%p_more")
        if gate_up:
            self._fast_weights(fmt, "up", tile=64*16)
            self._fast_mma(fmt, "gate")
        wb, sb = (1024, 16) if fmt == "w8" else (512, 64)
        self.emit(f"    add.u64 %rd_wp, %rd_wp, {wb}; add.u64 %rd_sp, %rd_sp, {sb};")
        if gate_up:
            self._fast_weights(fmt, pred="%p_more")
            self._fast_mma(fmt, "up", "up")
        else:
            self._fast_weights(fmt, "next", "%p_more")
            self._fast_mma(fmt)
            self._fast_promote(fmt)
        self.emit(f"    @%p_more bra {loop};")

    def _fast_gemm(self, fmt, split):
        suffix = "_sk_part_db" if split else "_db"
        extra = " KTStep SplitK" if split else (" OutF16" if fmt == "w8" else "")
        self._fast_begin(f"gemm_{fmt}_mma{suffix}", "W S X " + ("Partials" if split else "Y"),
                         "M NT KT" + extra, smem=8704)
        self._fast_lanes()
        self._fast_sm()
        self.emit("    mad.lo.u32 %r_nt, %r_bx, 4, %r_wid; shl.b32 %r_N, %r_NT, 3;")
        self.emit("    setp.ge.u32 %p_tail, %r_nt, %r_NT;")
        if split:
            self.emit("    mov.u32 %r_sk, %ctaid.y; mov.u32 %r_mb, %ctaid.z;")
            self.emit("    setp.ge.u32 %p_oob, %r_sk, %r_SplitK; @%p_oob ret;")
            self.emit("    mul.wide.u32 %rd_start, %r_sk, %r_KTStep; cvt.u64.u32 %rd_lim, %r_KT;")
            self.emit("    min.u64 %rd_start, %rd_start, %rd_lim; cvt.u32.u64 %r_kt, %rd_start;")
            self.emit("    sub.u32 %r_left, %r_KT, %r_kt; min.u32 %r_left, %r_left, %r_KTStep;")
            self.emit("    add.u32 %r_end, %r_kt, %r_left;")
        else:
            self.emit("    mov.u32 %r_mb, %ctaid.y; mov.u32 %r_kt, 0; mov.u32 %r_end, %r_KT;")
        self.emit("    shl.b32 %r_m0, %r_mb, 4; sub.u32 %r_rows, %r_M, %r_m0;")
        self._fast_zero("acc")
        done = self.lbl("gemm_store")
        self.emit(f"    setp.ge.u32 %p_empty, %r_kt, %r_end; @%p_empty bra {done};")
        # All warps participate in the X copies and barrier, including a
        # ragged last N tile. Tail warps read a valid tile and never store.
        self.emit("    @%p_tail mov.u32 %r_nt, 0;")
        self._fast_weight_base(fmt)
        self._fast_pipeline(fmt)
        self.emit(f"{done}:")
        self.emit("    @%p_tail ret;")
        if split:
            self.emit("    mul.wide.u32 %rd_pitch, %r_M, %r_N; cvt.u64.u32 %rd_split, %r_sk;")
            self.emit("    mul.lo.u64 %rd_ofs, %rd_pitch, %rd_split; shl.b64 %rd_ofs, %rd_ofs, 2;")
            self.emit("    add.u64 %rd_Y, %rd_Partials, %rd_ofs;")
        out_type = "%r_OutF16" if fmt == "w8" and not split else None
        self.emit_mma_store_c("%rd_Y", "%r_m0", "%r_M", "%r_nt", "%r_N", out_type)
        self.emit("    ret;")
        self.end_kernel()

    def emit_gemm_w8_mma_db(self):
        self._fast_gemm("w8", False)

    def emit_gemm_w4_mma_db(self):
        self._fast_gemm("w4", False)

    def emit_gemm_w8_mma_sk_part_db(self):
        self._fast_gemm("w8", True)

    def emit_gemm_w4_mma_sk_part_db(self):
        self._fast_gemm("w4", True)

    def _fast_expert(self, gate_up, shared):
        # Routed row indices are m*8 + slot. W13 gathers m and scatters
        # m*8 + slot, W2 gathers the latter and scatters m*9 + slot.
        fmt = "w8" if shared else "nv"
        if shared:
            self.emit("    sub.u32 %r_mb, %r_ch, %r_MaxCh; shl.b32 %r_m0, %r_mb, 4;")
            self.emit("    setp.ge.u32 %p_oob, %r_m0, %r_M; @%p_oob ret;")
            self.emit("    sub.u32 %r_rows, %r_M, %r_m0;")
            if not gate_up:
                self.emit("    mov.u64 %rd_X, %rd_ShInter;")
            self._fast_weight_base(fmt, "%rd_ShW", "%rd_ShS")
        else:
            self.emit("    ld.global.ca.u32 %r_nch, [%rd_NumChunks];")
            self.emit("    setp.ge.u32 %p_oob, %r_ch, %r_nch; @%p_oob ret;")
            self.emit("    mul.wide.u32 %rd_off, %r_ch, 4;")
            for name, var in (("Eid", "eid"), ("Off", "start"), ("Cnt", "rows")):
                self.emit(f"    add.u64 %rd_p, %rd_Chunk{name}, %rd_off; ld.global.ca.u32 %r_{var}, [%rd_p];")
            self.emit("    add.u32 %r_idx, %r_start, %r_tid; mul.wide.u32 %rd_off, %r_idx, 4;")
            self.emit("    add.u64 %rd_p, %rd_SortedMS, %rd_off; setp.lt.u32 %p_in, %r_tid, %r_rows;")
            self.emit("    @%p_in ld.global.ca.u32 %r_ms, [%rd_p];")
            self.emit("    mad.lo.u32 %r_addr, %r_tid, 4, %r_sm; @%p_in st.shared.u32 [%r_addr+8704], %r_ms;")
            self.emit("    bar.sync 0;")
            if not gate_up:
                self.emit("    mov.u64 %rd_X, %rd_Inter;")
            suffix = "13" if gate_up else "2"
            tiles = 2048 if gate_up else 1024
            self.emit(f"    mul.wide.u32 %rd_ew, %r_eid, {tiles*512}; add.u64 %rd_W, %rd_W{suffix}, %rd_ew;")
            self.emit(f"    mul.wide.u32 %rd_es, %r_eid, {tiles*64}; add.u64 %rd_S, %rd_S{suffix}, %rd_es;")
            self._fast_weight_base(fmt)
        if gate_up:
            self._fast_zero("gate")
            self._fast_zero("up")
        else:
            self._fast_zero("acc")
        self._fast_pipeline(fmt, gathered=not shared, gate_up=gate_up)
        if not shared:
            self.emit("    mul.wide.u32 %rd_eo, %r_eid, 4;")
            for scale in (("S2G", "S2U") if gate_up else ("T2",)):
                self.emit(f"    add.u64 %rd_p, %rd_{scale}, %rd_eo; ld.global.ca.f32 %f_{scale}, [%rd_p];")
        self.emit("    shl.b32 %r_pair, %r_tid4, 1; mad.lo.u32 %r_col, %r_nt, 8, %r_pair;")
        for group in (0, 1):
            self.emit(f"    add.u32 %r_local, %r_gid, {8*group};")
            self.emit("    setp.ge.u32 %p_oob, %r_local, %r_rows; @%p_oob ret;")
            if shared:
                self.emit("    add.u32 %r_ms, %r_m0, %r_local;")
            else:
                self.emit("    mad.lo.u32 %r_addr, %r_local, 4, %r_sm; ld.shared.u32 %r_ms, [%r_addr+8704];")
            if gate_up:
                dest = "%rd_ShOut" if shared else "%rd_MoEOut"
                for j in range(2):
                    g, u = f"%f_gate{2*group+j}", f"%f_up{2*group+j}"
                    if not shared:
                        self.emit(f"    mul.rn.f32 {g}, {g}, %f_S2G; mul.rn.f32 {u}, {u}, %f_S2U;")
                    self.emit_fast_silu("%f_act", g, "%f_tmp")
                    self.emit(f"    mul.rn.f32 %f_v, %f_act, {u}; cvt.rn.f16.f32 %h_v{j}, %f_v;")
                self.emit("    mov.b32 %r_v, {%h_v0,%h_v1}; mad.lo.u32 %r_i, %r_ms, 512, %r_col;")
                self.emit(f"    mul.wide.u32 %rd_o, %r_i, 2; add.u64 %rd_p, {dest}, %rd_o; st.global.u32 [%rd_p], %r_v;")
            else:
                src = "%rd_ShGate" if shared else "%rd_TopkW"
                self.emit(f"    mul.wide.u32 %rd_o, %r_ms, 4; add.u64 %rd_p, {src}, %rd_o;")
                self.emit("    ld.global.ca.f32 %f_wt, [%rd_p];")
                if shared:
                    self.emit("    mad.lo.u32 %r_slot, %r_ms, 9, 8;")
                else:
                    self.emit("    mul.rn.f32 %f_wt, %f_wt, %f_T2;")
                    self.emit("    shr.u32 %r_m, %r_ms, 3; add.u32 %r_slot, %r_ms, %r_m;")
                for j in range(2):
                    self.emit(f"    mul.rn.f32 %f_v{j}, %f_acc{2*group+j}, %f_wt;")
                self.emit("    mad.lo.u32 %r_i, %r_slot, 2048, %r_col; mul.wide.u32 %rd_o, %r_i, 4;")
                self.emit("    add.u64 %rd_p, %rd_Slots, %rd_o; st.global.v2.f32 [%rd_p], {%f_v0,%f_v1};")
        self.emit("    ret;")

    def _fast_moe(self, gate_up):
        chunks = "ChunkEid ChunkOff ChunkCnt SortedMS NumChunks"
        if gate_up:
            name = "moe_w13_dedup_mma_fast"
            args = f"W13 S13 S2G S2U X {chunks} MoEOut ShW ShS ShOut"
        else:
            name = "moe_w2_dedup_mma_slots_fast"
            args = f"W2 S2 T2 ShW ShS Inter ShInter {chunks} TopkW ShGate Slots"
        self._fast_begin(name, args, "M MaxCh", smem=8768)
        self._fast_lanes()
        self._fast_sm()
        self.emit("    mov.u32 %r_ch, %ctaid.y; mad.lo.u32 %r_nt, %r_bx, 4, %r_wid;")
        self.emit(f"    mov.u32 %r_kt, 0; mov.u32 %r_KT, {16 if gate_up else 4}; mov.u32 %r_end, %r_KT;")
        shared = self.lbl("shared_expert")
        self.emit(f"    setp.ge.u32 %p_shared, %r_ch, %r_MaxCh; @%p_shared bra {shared};")
        self._fast_expert(gate_up, False)
        self.emit(f"{shared}:")
        self._fast_expert(gate_up, True)
        self.end_kernel()

    def emit_moe_w13_dedup_mma_fast(self):
        self._fast_moe(True)

    def emit_moe_w2_dedup_mma_slots_fast(self):
        self._fast_moe(False)

    def _fast_hc_stage(self, kt):
        # Eight lanes cover a row with four coalesced 32-float stripes.
        # The stride between splits is M*StrideN floats, even on a tail CTA.
        loop, packed = self.lbl("hc_reduce"), self.lbl("hc_pack")
        self.emit(f"    add.u64 %rd_part, %rd_first, {kt*512}; mov.u32 %r_sk, 0;")
        self._fast_zero("sum", 16)
        self.emit(f"    @!%p_in bra {packed};")
        self.emit(f"{loop}:")
        for j in range(4):
            self.emit(f"    ld.global.ca.v4.f32 {_vec('f_val')}, [%rd_part+{128*j}];")
            for k in range(4):
                i = 4*j+k
                self.emit(f"    add.rn.f32 %f_sum{i}, %f_sum{i}, %f_val{k};")
        self.emit("    add.u64 %rd_part, %rd_part, %rd_stride; add.u32 %r_sk, %r_sk, 1;")
        self.emit(f"    setp.lt.u32 %p_more, %r_sk, %r_SK; @%p_more bra {loop};")
        self.emit(f"{packed}:")
        for j in range(4):
            for k in range(4):
                val = f"%f_sum{j*4+k}"
                self.emit(f"    mul.rn.f32 {val}, {val}, 0f3E800000;")
                self.emit_fast_silu("%f_act", val, "%f_tmp")
                self.emit(f"    cvt.rn.f16.f32 %h_v{k}, %f_act;")
            self.emit("    mov.b32 %r_v0, {%h_v0,%h_v1}; mov.b32 %r_v1, {%h_v2,%h_v3};")
            self.emit(f"    st.shared.v2.u32 [%r_dst+{64*j}], {{%r_v0,%r_v1}};")
        self.emit("    bar.sync 0;")

    def emit_hc_up_mix_mma_sk(self):
        self._fast_begin("hc_up_mix_mma_sk", "W S Partials XN Mixed Inj", "M StrideN SK",
                         smem=4352, limit=64)
        self._fast_lanes()
        self._fast_sm()
        self.emit("    mov.u32 %r_mb, %ctaid.y; shl.b32 %r_m0, %r_mb, 4;")
        self.emit("    mul.wide.u32 %rd_stride, %r_M, %r_StrideN; shl.b64 %rd_stride, %rd_stride, 2;")
        self.emit("    shr.u32 %r_local, %r_tid, 2; add.u32 %r_m, %r_m0, %r_local;")
        self.emit("    setp.eq.u32 %p_inj, %r_bx, 0; setp.eq.and.u32 %p_inj, %r_StrideN, 264, %p_inj;")
        self.emit("    setp.lt.and.u32 %p_inj, %r_tid, 64, %p_inj; setp.lt.and.u32 %p_inj, %r_m, %r_M, %p_inj;")
        skip, loop = self.lbl("hc_skip_inj"), self.lbl("hc_inj")
        self.emit(f"    @!%p_inj bra {skip};")
        self.emit("    mad.lo.u32 %r_idx, %r_m, 264, %r_tid4; mul.wide.u32 %rd_off, %r_idx, 4;")
        self.emit("    add.u64 %rd_part, %rd_Partials, %rd_off; mov.f32 %f_sum, 0f00000000; mov.u32 %r_sk, 0;")
        self.emit(f"{loop}:")
        self.emit("    ld.global.ca.f32 %f_val, [%rd_part+1024]; add.rn.f32 %f_sum, %f_sum, %f_val;")
        self.emit("    add.u64 %rd_part, %rd_part, %rd_stride; add.u32 %r_sk, %r_sk, 1;")
        self.emit(f"    setp.lt.u32 %p_more, %r_sk, %r_SK; @%p_more bra {loop};")
        self.emit("    mul.rn.f32 %f_sum, %f_sum, 0f3E800000;")
        self.emit_fast_sigmoid("%f_inj", "%f_sum")
        self.emit("    mul.rn.f32 %f_inj, %f_inj, 0f40000000; mad.lo.u32 %r_idx, %r_m, 4, %r_tid4;")
        self.emit("    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_p, %rd_Inj, %rd_off; st.global.f32 [%rd_p], %f_inj;")
        self.emit(f"{skip}:")
        self.emit("    mad.lo.u32 %r_nt, %r_wid, 256, %r_bx; mov.u32 %r_KT, 2; mov.u32 %r_kt, 0;")
        self._fast_weight_base("w8")
        self._fast_weights("w8")
        self.emit("    shr.u32 %r_mr, %r_tid, 3; and.b32 %r_mc, %r_tid, 7; shl.b32 %r_mc, %r_mc, 2;")
        self.emit("    add.u32 %r_m, %r_m0, %r_mr; setp.lt.u32 %p_in, %r_m, %r_M;")
        self.emit("    mad.lo.u32 %r_idx, %r_m, %r_StrideN, %r_mc; mul.wide.u32 %rd_off, %r_idx, 4;")
        self.emit("    add.u64 %rd_first, %rd_Partials, %rd_off; mad.lo.u32 %r_dst, %r_mr, 272, %r_sm;")
        self.emit("    mad.lo.u32 %r_dst, %r_mc, 2, %r_dst; mad.lo.u32 %r_ar0, %r_gid, 272, %r_sm;")
        self.emit("    mad.lo.u32 %r_ar0, %r_tid4, 4, %r_ar0; add.u32 %r_ar8, %r_ar0, 2176;")
        self._fast_hc_stage(0)
        self._fast_weights("w8", "next", tile=1)
        self._fast_zero("acc")
        self._fast_mma("w8")
        self.emit("    bar.sync 0;")
        self._fast_hc_stage(1)
        self._fast_mma("w8", bank="next")
        self.emit("    bar.sync 0;")
        # Reuse the A tile for four streams of [16,8] FP32 products.
        self.emit("    mad.lo.u32 %r_pair, %r_bx, 4, %r_tid4;")
        self.emit("    mad.lo.u32 %r_prod, %r_wid, 512, %r_sm; mad.lo.u32 %r_prod, %r_lane, 8, %r_prod;")
        for row in (0, 1):
            skip = self.lbl("hc_tail")
            self.emit(f"    add.u32 %r_local, %r_gid, {8*row}; add.u32 %r_m, %r_m0, %r_local;")
            self.emit(f"    setp.ge.u32 %p_tail, %r_m, %r_M; @%p_tail bra {skip};")
            self.emit("    mad.lo.u32 %r_idx, %r_m, 4, %r_wid; mad.lo.u32 %r_idx, %r_idx, 1024, %r_pair;")
            self.emit("    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_p, %rd_XN, %rd_off;")
            self.emit("    ld.global.ca.u32 %r_x, [%rd_p]; mov.b32 {%h_x0,%h_x1}, %r_x;")
            for j in range(2):
                self.emit_fast_sigmoid("%f_gate", f"%f_acc{row*2+j}")
                self.emit(f"    cvt.f32.f16 %f_x, %h_x{j}; mul.rn.f32 %f_v{j}, %f_gate, %f_x;")
            self.emit(f"    st.shared.v2.f32 [%r_prod+{256*row}], {{%f_v0,%f_v1}};")
            self.emit(f"{skip}:")
        self.emit("    bar.sync 0; setp.ge.u32 %p_tail, %r_tid, 64; @%p_tail ret;")
        self.emit("    shr.u32 %r_local, %r_tid, 2; add.u32 %r_m, %r_m0, %r_local;")
        self.emit("    setp.ge.u32 %p_tail, %r_m, %r_M; @%p_tail ret;")
        self.emit("    mad.lo.u32 %r_prod, %r_tid, 8, %r_sm; ld.shared.v2.f32 {%f_v0,%f_v1}, [%r_prod];")
        for i in (1, 2, 3):
            self.emit(f"    ld.shared.v2.f32 {{%f_t0,%f_t1}}, [%r_prod+{512*i}];")
            self.emit("    add.rn.f32 %f_v0, %f_v0, %f_t0; add.rn.f32 %f_v1, %f_v1, %f_t1;")
        for i in range(2):
            self.emit(f"    mul.rn.f32 %f_v{i}, %f_v{i}, 0f3E800000; cvt.rn.f16.f32 %h_y{i}, %f_v{i};")
        self.emit("    mov.b32 %r_y, {%h_y0,%h_y1}; mad.lo.u32 %r_idx, %r_m, 1024, %r_pair;")
        self.emit("    mul.wide.u32 %rd_off, %r_idx, 4; add.u64 %rd_p, %rd_Mixed, %rd_off; st.global.u32 [%rd_p], %r_y;")
        self.emit("    ret;")
        self.end_kernel()

    def emit_hc_combine_norm_fused_batch(self):
        self._fast_begin("hc_combine_norm_fused_batch", "X4 BO Inj NormW XN", "Mode SK M",
                         threads=256, smem=32)
        self._fast_lanes()
        self._fast_sm()
        self.emit("    mov.u32 %r_m, %ctaid.y; mad.lo.u32 %r_ms, %r_m, 4, %r_bx;")
        self.emit("    mad.lo.u32 %r_q, %r_ms, 512, %r_tid; mul.wide.u32 %rd_xo, %r_q, 16;")
        self.emit("    add.u64 %rd_xp, %rd_X4, %rd_xo; mul.wide.u32 %rd_yo, %r_q, 8;")
        self.emit("    add.u64 %rd_yp, %rd_XN, %rd_yo; mad.lo.u32 %r_wq, %r_bx, 512, %r_tid;")
        self.emit("    mul.wide.u32 %rd_wo, %r_wq, 8; add.u64 %rd_wp, %rd_NormW, %rd_wo;")
        for j in (0, 1):
            self.emit(f"    ld.global.v4.f32 {_vec('f_x',4,4*j)}, [%rd_xp+{4096*j}];")
            self.emit(f"    ld.global.ca.v2.u32 {_vec('r_w',2,2*j)}, [%rd_wp+{2048*j}];")
        norm, loop = self.lbl("norm"), self.lbl("combine")
        self.emit(f"    setp.eq.u32 %p_skip, %r_Mode, 0; @%p_skip bra {norm};")
        self.emit("    setp.eq.u32 %p_split, %r_Mode, 1; setp.eq.and.u32 %p_empty, %r_SK, 0, %p_split;")
        self.emit(f"    @%p_empty bra {norm};")
        self.emit("    mul.wide.u32 %rd_io, %r_ms, 4; add.u64 %rd_ip, %rd_Inj, %rd_io; ld.global.ca.f32 %f_ij, [%rd_ip];")
        self.emit("    setp.eq.u32 %p_slots, %r_Mode, 2; selp.u32 %r_count, 9, %r_SK, %p_slots;")
        self.emit("    selp.u32 %r_step, 1, %r_M, %p_slots; mul.wide.u32 %rd_stride, %r_step, 8192;")
        self.emit("    selp.u32 %r_pitch, 4608, 512, %p_slots; mad.lo.u32 %r_off, %r_m, %r_pitch, %r_tid;")
        self.emit("    mul.wide.u32 %rd_bo, %r_off, 16; add.u64 %rd_bp, %rd_BO, %rd_bo;")
        self._fast_zero("sum", 8)
        self.emit(f"{loop}:")
        self.emit(f"    ld.global.ca.v4.f32 {_vec('f_v')}, [%rd_bp];")
        self.emit(f"    ld.global.ca.v4.f32 {_vec('f_v',4,4)}, [%rd_bp+4096];")
        for i in range(8):
            self.emit(f"    add.rn.f32 %f_sum{i}, %f_sum{i}, %f_v{i};")
        self.emit("    add.u64 %rd_bp, %rd_bp, %rd_stride; sub.u32 %r_count, %r_count, 1;")
        self.emit(f"    setp.ne.u32 %p_more, %r_count, 0; @%p_more bra {loop};")
        for i in range(8):
            self.emit(f"    fma.rn.f32 %f_x{i}, %f_sum{i}, %f_ij, %f_x{i};")
        for j in (0, 1):
            self.emit(f"    st.global.v4.f32 [%rd_xp+{4096*j}], {_vec('f_x',4,4*j)};")
        self.emit(f"{norm}:")
        self.emit("    mul.rn.f32 %f_ss, %f_x0, %f_x0;")
        for i in range(1, 8):
            self.emit(f"    fma.rn.f32 %f_ss, %f_x{i}, %f_x{i}, %f_ss;")
        self._fast_sum("%f_ss")
        self.emit("    mad.lo.u32 %r_addr, %r_wid, 4, %r_sm; setp.eq.u32 %p_lane0, %r_lane, 0;")
        self.emit("    @%p_lane0 st.shared.f32 [%r_addr], %f_ss; bar.sync 0; ld.shared.f32 %f_ss, [%r_sm];")
        for i in range(1, 8):
            self.emit(f"    ld.shared.f32 %f_t, [%r_sm+{i*4}]; add.rn.f32 %f_ss, %f_ss, %f_t;")
        self.emit("    mul.f32 %f_ss, %f_ss, 0f3A000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.f32 %f_rr, %f_ss;")
        for i in range(4):
            self._fast_bf_pair(f"%r_w{i}", "%f_w0", "%f_w1")
            for j in (0, 1):
                self.emit(f"    add.rn.f32 %f_w{j}, %f_w{j}, 0f3F800000; mul.rn.f32 %f_v, %f_x{2*i+j}, %f_rr;")
                self.emit(f"    mul.rn.f32 %f_v, %f_v, %f_w{j}; cvt.rn.f16.f32 %h_y{j}, %f_v;")
            self.emit(f"    mov.b32 %r_y{i}, {{%h_y0,%h_y1}};")
        for j in (0, 1):
            self.emit(f"    st.global.v2.u32 [%rd_yp+{2048*j}], {_vec('r_y',2,2*j)};")
        self.emit("    ret;")
        self.end_kernel()

    def emit_router_gemv_bf16_m16(self):
        # 65 CTAs, one weight row per warp. Cache eight tokens per pass.
        self._fast_begin("router_gemv_bf16_m16", "RW SGW X Logits SGOut", "M", smem=32768)
        self._fast_lanes()
        self._fast_sm()
        self.emit("    mad.lo.u32 %r_row, %r_bx, 4, %r_wid; setp.eq.u32 %p_gate, %r_row, 256;")
        self.emit("    setp.gt.u32 %p_idle, %r_row, 256; mul.wide.u32 %rd_o, %r_row, 4096;")
        self.emit("    add.u64 %rd_row, %rd_RW, %rd_o; @%p_gate mov.u64 %rd_row, %rd_SGW;")
        self.emit("    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_row, %rd_row, %rd_o;")
        self.emit("    mad.lo.u32 %r_dst, %r_tid, 16, %r_sm; mul.wide.u32 %rd_off, %r_tid, 16;")
        self.emit("    add.u64 %rd_src, %rd_X, %rd_off; mov.u32 %r_m0, 0;")
        rows, kloop, done = self.lbl("router_rows"), self.lbl("router_k"), self.lbl("router_idle")
        self.emit(f"{rows}:")
        self.emit("    sub.u32 %r_left, %r_M, %r_m0;")
        for m in range(8):
            self.emit(f"    setp.gt.u32 %p_live, %r_left, {m}; selp.u32 %r_bytes, 16, 0, %p_live;")
            for half in (0, 2048):
                off = 4096*m+half
                self.emit(f"    cp.async.ca.shared.global [%r_dst+{off}], [%rd_src+{off}], 16, %r_bytes;")
            if m % 4 == 3:
                self.emit("    cp.async.commit_group;")
        self._fast_zero("acc", 8)
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self.emit(f"    @%p_idle bra {done};")
        self.emit("    mov.u64 %rd_wp, %rd_row; mad.lo.u32 %r_xp, %r_lane, 16, %r_sm; mov.u32 %r_kb, 0;")
        self.emit(f"{kloop}:")
        self.emit(f"    ld.global.ca.v4.u32 {_vec('r_w')}, [%rd_wp];")
        for j in range(4):
            self._fast_bf_pair(f"%r_w{j}", f"%f_w{2*j}", f"%f_w{2*j+1}")
        for m in range(8):
            self.emit(f"    ld.shared.v4.u32 {_vec('r_x')}, [%r_xp+{4096*m}];")
            for j in range(4):
                self.emit(f"    mov.b32 {{%h_a,%h_b}}, %r_x{j}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
                self.emit(f"    fma.rn.f32 %f_acc{m}, %f_a, %f_w{2*j}, %f_acc{m};")
                self.emit(f"    fma.rn.f32 %f_acc{m}, %f_b, %f_w{2*j+1}, %f_acc{m};")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u32 %r_xp, %r_xp, 512; add.u32 %r_kb, %r_kb, 1;")
        self.emit(f"    setp.lt.u32 %p_more, %r_kb, 8; @%p_more bra {kloop};")
        self.emit("    setp.eq.u32 %p_first, %r_lane, 0;")
        for m in range(8):
            self._fast_sum(f"%f_acc{m}")
        self.emit(f"    @!%p_first bra {done};")
        gate = self.lbl("router_gate")
        self.emit(f"    @%p_gate bra {gate};")
        self.emit("    mad.lo.u32 %r_idx, %r_m0, 256, %r_row; mul.wide.u32 %rd_o, %r_idx, 4;")
        self.emit("    add.u64 %rd_p, %rd_Logits, %rd_o;")
        for m in range(8):
            self.emit(f"    setp.gt.u32 %p_live, %r_left, {m}; @%p_live st.global.f32 [%rd_p+{1024*m}], %f_acc{m};")
        self.emit(f"    bra {done};")
        self.emit(f"{gate}:")
        self.emit("    mul.wide.u32 %rd_o, %r_m0, 4; add.u64 %rd_p, %rd_SGOut, %rd_o;")
        for m in range(8):
            self.emit_fast_sigmoid("%f_gate", f"%f_acc{m}")
            self.emit(f"    setp.gt.u32 %p_live, %r_left, {m}; @%p_live st.global.f32 [%rd_p+{4*m}], %f_gate;")
        self.emit(f"{done}:")
        self.emit("    add.u32 %r_m0, %r_m0, 8; setp.ge.u32 %p_done, %r_m0, %r_M; @%p_done ret;")
        self.emit(f"    bar.sync 0; add.u64 %rd_src, %rd_src, 32768; bra {rows};")
        self.end_kernel()

    def emit_router_topk8_and_group_m16(self):
        # SMEM holds 256 token masks, 256 offsets, 128 selected IDs and
        # 8 packed warp totals. One warp owns one token at a time.
        self._fast_begin("router_topk8_and_group_m16",
                         "Logits TopIds TopW ChunkEid ChunkOff ChunkCnt SortedMS NumChunks",
                         "M", threads=256, smem=2592)
        self._fast_lanes()
        self._fast_sm()
        self.emit("    mad.lo.u32 %r_expert, %r_tid, 4, %r_sm; st.shared.u32 [%r_expert], 0;")
        self.emit("    bar.sync 0; mov.u32 %r_m, %r_wid;")
        token, group = self.lbl("top_token"), self.lbl("top_group")
        self.emit(f"{token}:")
        self.emit(f"    setp.ge.u32 %p_done, %r_m, %r_M; @%p_done bra {group};")
        self.emit("    mad.lo.u32 %r_idx, %r_m, 256, %r_lane; mul.wide.u32 %rd_o, %r_idx, 4;")
        self.emit("    add.u64 %rd_p, %rd_Logits, %rd_o;")
        for i in range(8):
            self.emit(f"    ld.global.ca.f32 %f_v{i}, [%rd_p+{128*i}];")
        self.emit("    mov.f32 %f_max, %f_v0;")
        for i in range(1, 8):
            self.emit(f"    max.f32 %f_max, %f_max, %f_v{i};")
        for off in (16, 8, 4, 2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_t, %f_max, {off}, 31, 0xffffffff; max.f32 %f_max, %f_max, %f_t;")
        # Reproduce the original 8 butterfly sums followed by a left fold.
        for i in range(8):
            self.emit(f"    sub.rn.f32 %f_t, %f_v{i}, %f_max; mul.rn.f32 %f_t, %f_t, 0f3FB8AA3B;")
            self.emit(f"    ex2.approx.ftz.f32 %f_v{i}, %f_t; mov.f32 %f_t, %f_v{i};")
            self._fast_sum("%f_t")
            self.emit("    add.rn.f32 %f_sum, %f_sum, %f_t;" if i else "    mov.f32 %f_sum, %f_t;")
        self.emit("    rcp.approx.ftz.f32 %f_inv, %f_sum; mov.f32 %f_top, 0f00000000;")
        self.emit("    mov.f32 %f_keep, 0f00000000; mov.u32 %r_keep, 0;")
        for i in range(8):
            self.emit(f"    mul.rn.f32 %f_v{i}, %f_v{i}, %f_inv; add.u32 %r_id{i}, %r_lane, {32*i};")
        # Positive FP32 probabilities sort as signed integers. The -1
        # sentinel sorts below a softmax probability that underflowed to 0.
        choose = self.lbl("top_choose")
        self.emit("    mov.u32 %r_rank, 0;")
        self.emit(f"{choose}:")
        self.emit("    mov.b32 %r_val, %f_v0; mov.u32 %r_id, %r_id0;")
        for i in range(1, 8):
            self.emit(f"    mov.b32 %r_bits, %f_v{i}; setp.gt.s32 %p_win, %r_bits, %r_val;")
            self.emit(f"    selp.u32 %r_id, %r_id{i}, %r_id, %p_win; max.s32 %r_val, %r_bits, %r_val;")
        self.emit("    redux.sync.max.s32 %r_max, %r_val, 0xffffffff; mov.b32 %f_best, %r_max;")
        self.emit("    setp.eq.u32 %p_win, %r_max, %r_val; selp.u32 %r_id, %r_id, 0xffffffff, %p_win;")
        self.emit("    redux.sync.min.u32 %r_best, %r_id, 0xffffffff; add.rn.f32 %f_top, %f_top, %f_best;")
        self.emit("    setp.eq.u32 %p_keep, %r_lane, %r_rank;")
        self.emit("    @%p_keep mov.u32 %r_keep, %r_best; @%p_keep mov.f32 %f_keep, %f_best;")
        for i in range(8):
            self.emit(f"    setp.eq.u32 %p_win, %r_id{i}, %r_best; @%p_win mov.f32 %f_v{i}, 0fBF800000;")
        self.emit("    add.u32 %r_rank, %r_rank, 1; setp.lt.u32 %p_more, %r_rank, 8;")
        self.emit(f"    @%p_more bra {choose};")
        self.emit("    setp.lt.u32 %p_store, %r_lane, 8; rcp.approx.ftz.f32 %f_inv, %f_top;")
        self.emit("    mul.rn.f32 %f_weight, %f_keep, %f_inv; mad.lo.u32 %r_ms, %r_m, 8, %r_lane;")
        self.emit("    mul.wide.u32 %rd_o, %r_ms, 4; add.u64 %rd_p, %rd_TopIds, %rd_o;")
        self.emit("    @%p_store st.global.u32 [%rd_p], %r_keep; add.u64 %rd_p, %rd_TopW, %rd_o;")
        self.emit("    @%p_store st.global.f32 [%rd_p], %f_weight; mad.lo.u32 %r_a, %r_ms, 4, %r_sm;")
        self.emit("    @%p_store st.shared.u32 [%r_a+2048], %r_keep; mad.lo.u32 %r_a, %r_keep, 4, %r_sm;")
        self.emit("    shl.b32 %r_bit, 1, %r_m; @%p_store atom.shared.or.b32 %r_old, [%r_a], %r_bit;")
        self.emit(f"    add.u32 %r_m, %r_m, 8; bra {token};")
        self.emit(f"{group}:")
        self.emit("    bar.sync 0; ld.shared.u32 %r_mask, [%r_expert]; popc.b32 %r_count, %r_mask;")
        self.emit("    setp.ne.u32 %p_active, %r_count, 0; selp.u32 %r_active, 1, 0, %p_active;")
        # The low 16 bits count chunks and the high 16 count assignments.
        self.emit("    mad.lo.u32 %r_packed, %r_count, 65536, %r_active; mov.u32 %r_sum, %r_packed;")
        for off in (1, 2, 4, 8, 16):
            self.emit(f"    shfl.sync.up.b32 %r_t|%p_ok, %r_sum, {off}, 0, 0xffffffff;")
            self.emit("    @%p_ok add.u32 %r_sum, %r_sum, %r_t;")
        self.emit("    mad.lo.u32 %r_a, %r_wid, 4, %r_sm; setp.eq.u32 %p_last, %r_lane, 31;")
        self.emit("    @%p_last st.shared.u32 [%r_a+2560], %r_sum; bar.sync 0;")
        self.emit("    sub.u32 %r_prefix, %r_sum, %r_packed;")
        for w in range(7):
            self.emit(f"    ld.shared.u32 %r_t, [%r_sm+{2560+w*4}]; setp.gt.u32 %p_before, %r_wid, {w};")
            self.emit("    @%p_before add.u32 %r_prefix, %r_prefix, %r_t;")
        self.emit("    shr.u32 %r_off, %r_prefix, 16; and.b32 %r_chunk, %r_prefix, 65535;")
        self.emit("    st.shared.u32 [%r_expert+1024], %r_off; mul.wide.u32 %rd_o, %r_chunk, 4;")
        for ptr, reg in (("Eid", "tid"), ("Off", "off"), ("Cnt", "count")):
            self.emit(f"    add.u64 %rd_p, %rd_Chunk{ptr}, %rd_o; @%p_active st.global.u32 [%rd_p], %r_{reg};")
        self.emit("    add.u32 %r_total, %r_chunk, %r_active; setp.eq.u32 %p_last, %r_tid, 255;")
        self.emit("    @%p_last st.global.u32 [%rd_NumChunks], %r_total; bar.sync 0;")
        self.emit("    shr.u32 %r_m, %r_tid, 3; setp.ge.u32 %p_done, %r_m, %r_M; @%p_done ret;")
        self.emit("    ld.shared.u32 %r_id, [%r_expert+2048]; mad.lo.u32 %r_a, %r_id, 4, %r_sm;")
        self.emit("    ld.shared.u32 %r_mask, [%r_a]; ld.shared.u32 %r_off, [%r_a+1024];")
        self.emit("    shl.b32 %r_bit, 1, %r_m; sub.u32 %r_bit, %r_bit, 1; and.b32 %r_mask, %r_mask, %r_bit;")
        self.emit("    popc.b32 %r_rank, %r_mask; add.u32 %r_idx, %r_off, %r_rank; mul.wide.u32 %rd_o, %r_idx, 4;")
        self.emit("    add.u64 %rd_p, %rd_SortedMS, %rd_o; st.global.u32 [%rd_p], %r_tid; ret;")
        self.end_kernel()

    def _fast_lm_variant(self, prep):
        """Reuse the original prep and masked fallback verbatim, including their ABIs."""
        original = "lm_head_prep_batch" if prep else "lm_head_refine_mma"
        name = "lm_head_prep_list_batch" if prep else "lm_head_refine_mma_cond"

        # The builder emits all LM bodies in one method. Capture just the
        # selected kernel before register declarations, using fresh labels.
        class Capture(type(self)):
            def end_kernel(builder):
                if builder._header[0] == f".visible .entry {original}(":
                    builder.selected = builder._header[1:-1], builder._smem, builder._body

        capture = Capture()
        capture.lbl = self.lbl
        capture.emit_lm_head_batch()
        params, smem, body = capture.selected
        extra = ".param .u64 p_SurvCnt" + ("" if prep else ", .param .u32 p_Cap")
        self.begin_kernel([f".visible .entry {name}(", *params[:-1], params[-1]+",",
                           "    "+extra, ")", f".reqntid {256 if prep else 128}, 1, 1", "{"],
                          smem_bytes=smem)
        self.emit("    ld.param.u64 %rd_count, [p_SurvCnt];")
        if prep:
            self.emit("    mov.u32 %r_ct, %ctaid.x; mov.u32 %r_th, %tid.x; or.b32 %r_zero, %r_ct, %r_th;")
            self.emit("    setp.eq.u32 %p_reset, %r_zero, 0; @%p_reset st.global.u32 [%rd_count], 0;")
        else:
            self.emit("    ld.global.ca.u32 %r_count, [%rd_count]; ld.param.u32 %r_cap, [p_Cap];")
            self.emit("    setp.le.u32 %p_fits, %r_count, %r_cap; @%p_fits ret;")
        for line in body:
            self.emit(line)
        self.end_kernel()

    def emit_lm_head_prep_list_batch(self):
        self._fast_lm_variant(True)

    def emit_lm_head_refine_mma_cond(self):
        self._fast_lm_variant(False)

    def _fast_best(self, value, index):
        self.emit(f"    setp.gt.f32 %p_gt, {value}, %f_best; setp.eq.f32 %p_eq, {value}, %f_best;")
        self.emit(f"    setp.lt.and.u32 %p_tie, {index}, %r_id, %p_eq; or.pred %p_take, %p_gt, %p_tie;")
        self.emit(f"    selp.f32 %f_best, {value}, %f_best, %p_take; selp.u32 %r_id, {index}, %r_id, %p_take;")

    def _fast_key(self, row):
        # Canonicalize signed zero before applying the float ordering.
        self.emit("    add.rn.f32 %f_best, %f_best, 0f00000000;")
        self.emit("    mov.b32 %r_bits, %f_best; shr.s32 %r_sign, %r_bits, 31;")
        self.emit("    or.b32 %r_sign, %r_sign, 0x80000000; xor.b32 %r_ord, %r_bits, %r_sign;")
        self.emit("    not.b32 %r_inv, %r_id; mov.b64 %rd_key, {%r_inv,%r_ord};")
        self.emit(f"    mul.wide.u32 %rd_o, {row}, 8; add.u64 %rd_p, %rd_BestKey, %rd_o;")
        self.emit("    atom.global.max.u64 %rd_old, [%rd_p], %rd_key;")

    def emit_lm_head_screen_mma_m8_fast(self):
        self._fast_begin("lm_head_screen_mma_m8_fast", "Hi4 S X SumX Approx BestKey", "M NT", smem=33280)
        self._fast_lanes()
        self._fast_sm()
        # Transpose the row and 16-byte vector indices on the way in.
        # Every A load then covers 32 distinct banks, with no padding.
        self.emit("    shr.u32 %r_m, %r_tid, 4; and.b32 %r_vec, %r_tid, 15;")
        self.emit("    setp.lt.u32 %p_valid, %r_m, %r_M; selp.u32 %r_bytes, 16, 0, %p_valid;")
        self.emit("    mad.lo.u32 %r_idx, %r_m, 256, %r_vec; mul.wide.u32 %rd_o, %r_idx, 16;")
        self.emit("    add.u64 %rd_src, %rd_X, %rd_o; mad.lo.u32 %r_v, %r_vec, 8, %r_m;")
        self.emit("    mad.lo.u32 %r_dst, %r_v, 16, %r_sm;")
        for k in range(16):
            self.emit(f"    cp.async.ca.shared.global [%r_dst+{2048*k}], [%rd_src+{256*k}], 16, %r_bytes;")
            if k % 8 == 7:
                self.emit("    cp.async.commit_group;")
        self.emit("    mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_p, %rd_SumX, %rd_o;")
        self.emit("    mov.f32 %f_sx, 0f00000000; @%p_valid ld.global.ca.f32 %f_sx, [%rd_p];")
        self.emit("    mad.lo.u32 %r_dst, %r_v, 4, %r_sm; st.shared.f32 [%r_dst+32768], %f_sx;")
        self.emit("    cp.async.wait_group 0; bar.sync 0;")
        self.emit("    mad.lo.u32 %r_nt, %r_bx, 4, %r_wid; mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 2;")
        self.emit("    mov.f32 %f_best, 0fFF7FFFFF; mov.u32 %r_id, 0xffffffff;")
        self.emit("    setp.lt.u32 %p_row, %r_gid, %r_M; setp.ne.and.u64 %p_store, %rd_Approx, 0, %p_row;")
        self.emit("    mul.wide.u32 %rd_lw, %r_lane, 16; mul.wide.u32 %rd_ls, %r_tid4, 4;")
        self.emit("    add.u64 %rd_Hi4, %rd_Hi4, %rd_lw; add.u64 %rd_S, %rd_S, %rd_ls;")
        self.emit("    mad.lo.u32 %r_abase, %r_lane, 4, %r_sm; mad.lo.u32 %r_sbase, %r_gid, 4, %r_sm;")
        tiles, done, kloop = self.lbl("screen_tiles"), self.lbl("screen_end"), self.lbl("screen_k")
        self.emit(f"{tiles}:")
        self.emit(f"    setp.ge.u32 %p_done, %r_nt, %r_NT; @%p_done bra {done};")
        self.emit("    mul.wide.u32 %rd_o, %r_nt, 8192; add.u64 %rd_wp, %rd_Hi4, %rd_o;")
        self.emit("    mul.wide.u32 %rd_o, %r_nt, 256; add.u64 %rd_sp, %rd_S, %rd_o;")
        self.emit(f"    ld.global.cs.v4.u32 {_vec('r_w')}, [%rd_wp]; ld.global.cs.u32 %r_s0, [%rd_sp];")
        self.emit("    mov.u32 %r_kt, 0; mov.u32 %r_ar0, %r_abase; add.u32 %r_sxp, %r_sbase, 32768;")
        self._fast_zero("acc", 2)
        self.emit(f"{kloop}:")
        self.emit("    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, 16;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 16;")
        self.emit(f"    @%p_more ld.global.cs.v4.u32 {_vec('r_nextw')}, [%rd_wp];")
        self.emit("    @%p_more ld.global.cs.u32 %r_nexts0, [%rd_sp];")
        self._fast_mma("lm")
        self._fast_promote("lm")
        self.emit("    add.u32 %r_ar0, %r_ar0, 2048; add.u32 %r_sxp, %r_sxp, 32;")
        self.emit(f"    @%p_more bra {kloop};")
        self.emit("    shl.b32 %r_pair, %r_tid4, 1; mad.lo.u32 %r_col, %r_nt, 8, %r_pair;")
        self.emit("    mad.lo.u32 %r_idx, %r_gid, 248320, %r_col; mul.wide.u32 %rd_o, %r_idx, 4;")
        self.emit("    add.u64 %rd_p, %rd_Approx, %rd_o; @%p_store st.global.cs.v2.f32 [%rd_p], {%f_acc0,%f_acc1};")
        self._fast_best("%f_acc0", "%r_col")
        self.emit("    add.u32 %r_col, %r_col, 1;")
        self._fast_best("%f_acc1", "%r_col")
        self.emit(f"    add.u32 %r_nt, %r_nt, %r_stride; bra {tiles};")
        self.emit(f"{done}:")
        for off in (2, 1):
            self.emit(f"    shfl.sync.bfly.b32 %f_peer, %f_best, {off}, 31, 0xffffffff;")
            self.emit(f"    shfl.sync.bfly.b32 %r_peer, %r_id, {off}, 31, 0xffffffff;")
            self._fast_best("%f_peer", "%r_peer")
        self.emit("    setp.eq.and.u32 %p_write, %r_tid4, 0, %p_row;")
        self.emit("    setp.ne.and.u32 %p_write, %r_id, 0xffffffff, %p_write; @!%p_write ret;")
        self._fast_key("%r_gid")
        self.emit("    ret;")
        self.end_kernel()

    def emit_lm_head_rescore_scan_list_b(self):
        self._fast_begin("lm_head_rescore_scan_list_b", "Approx RL2 HNorm Tau TileMask SurvList SurvCnt",
                         "Cap N", threads=256)
        self.emit("    mov.u32 %r_bx, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        self.emit("    mad.lo.u32 %r_i, %r_bx, 256, %r_tid; mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 8;")
        self.emit("    mul.wide.u32 %rd_o, %r_m, 4; add.u64 %rd_p, %rd_HNorm, %rd_o; ld.global.ca.f32 %f_hn, [%rd_p];")
        self.emit("    mul.wide.u32 %rd_o, %r_m, 8; add.u64 %rd_p, %rd_Tau, %rd_o; ld.global.ca.f32 %f_tau, [%rd_p];")
        self.emit("    mul.wide.u32 %rd_o, %r_m, 993280; add.u64 %rd_base, %rd_Approx, %rd_o; shl.b32 %r_hi, %r_m, 20;")
        loop, skip = self.lbl("bound"), self.lbl("bound_next")
        self.emit(f"{loop}:")
        self.emit("    setp.ge.u32 %p_done, %r_i, %r_N; @%p_done ret;")
        self.emit("    mul.wide.u32 %rd_o, %r_i, 4; add.u64 %rd_a, %rd_base, %rd_o; add.u64 %rd_r, %rd_RL2, %rd_o;")
        self.emit("    ld.global.ca.f32 %f_av, [%rd_a]; ld.global.ca.f32 %f_rv, [%rd_r];")
        # Keep every directed rounding and constant from scan82_multi_m1.
        self.emit("    mul.rp.f32 %f_res, %f_rv, %f_hn;")
        self.emit("    fma.rp.f32 %f_ub, %f_res, 0f3F80418A, %f_av;")
        self.emit("    add.rp.f32 %f_ub, %f_ub, 0f3B03126F;")
        self.emit("    abs.f32 %f_aa, %f_av;")
        self.emit("    add.rp.f32 %f_mag, %f_aa, %f_res;")
        self.emit("    fma.rp.f32 %f_ub, %f_mag, 0f3A83126F, %f_ub;")
        self.emit(f"    setp.ge.f32 %p_ge, %f_ub, %f_tau; @!%p_ge bra {skip};")
        self.emit("    shr.u32 %r_tile, %r_i, 3; cvt.u64.u32 %rd_o, %r_tile; add.u64 %rd_p, %rd_TileMask, %rd_o;")
        self.emit("    st.global.u8 [%rd_p], 1; atom.global.add.u32 %r_pos, [%rd_SurvCnt], 1;")
        self.emit("    setp.lt.u32 %p_fits, %r_pos, %r_Cap; or.b32 %r_entry, %r_hi, %r_i;")
        self.emit("    mul.wide.u32 %rd_o, %r_pos, 4; add.u64 %rd_p, %rd_SurvList, %rd_o;")
        self.emit("    @%p_fits st.global.u32 [%rd_p], %r_entry;")
        self.emit(f"{skip}:")
        self.emit(f"    add.u32 %r_i, %r_i, %r_stride; bra {loop};")
        self.end_kernel()

    def emit_lm_head_refine_list_b(self):
        self.begin_kernel([
            ".visible .entry lm_head_refine_list_b(",
            "    .param .u64 p_Lo4, .param .u64 p_S, .param .u64 p_X, .param .u64 p_SumX,",
            "    .param .u64 p_Approx, .param .u64 p_SurvList, .param .u64 p_SurvCnt,",
            "    .param .u32 p_Cap, .param .u64 p_BestKey, .param .u32 p_M",
            ")", ".reqntid 256, 1, 1", "{",
        ])
        self.emit("    ld.param.u64 %rd_cnt, [p_SurvCnt]; ld.global.ca.u32 %r_count, [%rd_cnt]; ld.param.u32 %r_cap, [p_Cap];")
        self.emit("    setp.eq.u32 %p_skip, %r_count, 0; setp.gt.or.u32 %p_skip, %r_count, %r_cap, %p_skip; @%p_skip ret;")
        self._fast_lanes()
        self.emit("    mad.lo.u32 %r_warp, %r_bx, 8, %r_wid; shl.b32 %r_base, %r_warp, 3;")
        self.emit("    mov.u32 %r_grid, %nctaid.x; shl.b32 %r_stride, %r_grid, 6;")
        for ptr in ("Lo4", "S", "X", "SumX", "Approx", "SurvList", "BestKey"):
            self.emit(f"    ld.param.u64 %rd_{ptr}, [p_{ptr}];")
        self.emit("    ld.param.u32 %r_M, [p_M];")
        loop, kloop, next_group = self.lbl("list"), self.lbl("list_k"), self.lbl("list_next")
        self.emit(f"{loop}:")
        self.emit("    setp.ge.u32 %p_done, %r_base, %r_count; @%p_done ret;")
        # Keep the final warp converged across the XOR shuffles. Inactive
        # quads score a safe dummy pair and never participate in the max.
        self.emit("    add.u32 %r_idx, %r_base, %r_gid; setp.lt.u32 %p_ok, %r_idx, %r_count;")
        self.emit("    mul.wide.u32 %rd_o, %r_idx, 4; add.u64 %rd_p, %rd_SurvList, %rd_o;")
        self.emit("    mov.u32 %r_entry, 0; @%p_ok ld.global.ca.u32 %r_entry, [%rd_p];")
        self.emit("    shr.u32 %r_m, %r_entry, 20; and.b32 %r_id, %r_entry, 0xfffff;")
        self.emit("    setp.lt.and.u32 %p_ok, %r_m, %r_M, %p_ok; setp.lt.and.u32 %p_ok, %r_id, 248320, %p_ok;")
        self.emit("    @!%p_ok mov.u32 %r_m, 0; @!%p_ok mov.u32 %r_id, 0;")
        self.emit("    shr.u32 %r_nt, %r_id, 3; and.b32 %r_rg, %r_id, 7; mad.lo.u32 %r_la, %r_rg, 4, %r_tid4;")
        self.emit("    mad.lo.u32 %r_w, %r_nt, 512, %r_la; mul.wide.u32 %rd_o, %r_w, 16; add.u64 %rd_wp, %rd_Lo4, %rd_o;")
        self.emit("    mad.lo.u32 %r_s, %r_nt, 128, %r_rg; mul.wide.u32 %rd_o, %r_s, 2; add.u64 %rd_sp, %rd_S, %rd_o;")
        self.emit("    mad.lo.u32 %r_x, %r_m, 1024, %r_tid4; mul.wide.u32 %rd_o, %r_x, 4; add.u64 %rd_xp, %rd_X, %rd_o;")
        self.emit("    mul.wide.u32 %rd_o, %r_m, 64; add.u64 %rd_sxp, %rd_SumX, %rd_o;")
        self.emit("    mad.lo.u32 %r_i, %r_m, 248320, %r_id; mul.wide.u32 %rd_o, %r_i, 4;")
        self.emit("    add.u64 %rd_p, %rd_Approx, %rd_o; ld.global.ca.f32 %f_ap, [%rd_p];")
        self.emit("    mov.f32 %f_total, 0f00000000; mov.u32 %r_kt, 0;")
        self.emit(f"{kloop}:")
        self.emit(f"    ld.global.ca.v4.u32 {_vec('r_w')}, [%rd_wp]; ld.global.ca.u16 %r_sc, [%rd_sp];")
        self.emit("    ld.global.ca.f32 %f_sx, [%rd_sxp]; shl.b32 %r_sc, %r_sc, 16; mov.b32 %f_scale, %r_sc;")
        self.emit("    mov.f32 %f_gs, 0f00000000;")
        for i in range(16):
            self.emit(f"    ld.global.ca.u32 %r_rx, [%rd_xp+{16*i}]; mov.b32 {{%h_x0,%h_x1}}, %r_rx;")
            for j in range(2):
                self.emit(f"    bfe.u32 %r_wt, %r_w{i//4}, {4*(i%4)+16*j}, 4; cvt.rn.f32.u32 %f_w, %r_wt;")
                self.emit(f"    cvt.f32.f16 %f_x, %h_x{j}; fma.rn.f32 %f_gs, %f_w, %f_x, %f_gs;")
        self._fast_sum("%f_gs", (2, 1))
        self.emit("    fma.rn.f32 %f_gs, %f_sx, 0fC0F00000, %f_gs; fma.rn.f32 %f_total, %f_gs, %f_scale, %f_total;")
        self.emit("    add.u64 %rd_wp, %rd_wp, 512; add.u64 %rd_sp, %rd_sp, 16;")
        self.emit("    add.u64 %rd_xp, %rd_xp, 256; add.u64 %rd_sxp, %rd_sxp, 4;")
        self.emit(f"    add.u32 %r_kt, %r_kt, 1; setp.lt.u32 %p_more, %r_kt, 16; @%p_more bra {kloop};")
        self.emit("    add.rn.f32 %f_best, %f_ap, %f_total; setp.eq.and.u32 %p_write, %r_tid4, 0, %p_ok;")
        self.emit(f"    setp.num.and.f32 %p_write, %f_best, %f_best, %p_write; @!%p_write bra {next_group};")
        self._fast_key("%r_m")
        self.emit(f"{next_group}:")
        self.emit(f"    add.u32 %r_base, %r_base, %r_stride; bra {loop};")
        self.end_kernel()

    def _fast_gdn_reduce(self, partial, dest, output):
        # Gather each warp's adjacent kg pair in its low lanes. Only pair
        # zero may be pre-added: rounding (p0+p1)+(p2+p3) would change the
        # state. Keep the other pairs as float2 to fold in kg order.
        self.emit(f"    shfl.sync.bfly.b32 %f_odd, {partial}, 16, 31, 0xffffffff;")
        self.emit(f"    @%p_warp0 add.rn.f32 {partial}, {partial}, %f_odd;")
        self.emit(f"    @%p_even st.shared.v2.f32 [%r_wr], {{{partial},%f_odd}};")
        self.emit("    bar.sync 0;")
        if output:
            self.emit("    @%p_writer ld.shared.f32 %f_out, [%r_rd];")
        else:
            self.emit(f"    ld.shared.f32 {dest}, [%r_rd];")
        guard = "@%p_writer " if output else ""
        for w in range(1, 4):
            self.emit(f"    {guard}ld.shared.v2.f32 {{%f_lo,%f_hi}}, [%r_rd+{128*w}];")
            self.emit(f"    {guard}add.rn.f32 {dest}, {dest}, %f_lo;")
            self.emit(f"    {guard}add.rn.f32 {dest}, {dest}, %f_hi;")

    def _fast_gdn_vector(self, q):
        # For M > 16, the two half-warps read their 16-element slices
        # directly from global memory and need no extra CTA barrier.
        vec = "q" if q else "k"
        offset = 8192 if q else 0
        for i in range(0, 16, 4):
            regs = _vec("f_"+vec, 4, i)
            self.emit(f"    @%p_cached ld.shared.v4.f32 {regs}, [%r_qk+{offset+4*i}];")
            self.emit(f"    @!%p_cached ld.global.ca.v4.f32 {regs}, [%rd_{vec}p+{4*i}];")

    def _fast_gdn(self, bf16):
        dtype = "bf16" if bf16 else "f32"
        self._fast_begin(f"gdn_delta_recur_multi_fast_{dtype}", "SIn SOut Q K V Dec Bet CoreOut",
                         "M", smem=17920)
        self._fast_lanes()
        self._fast_sm()
        self.emit("    shr.u32 %r_vh, %r_bx, 3; shr.u32 %r_kh, %r_vh, 1; and.b32 %r_vb, %r_bx, 7;")
        self.emit("    shr.u32 %r_kg, %r_tid, 4; and.b32 %r_vl, %r_tid, 15; mad.lo.u32 %r_vc, %r_vb, 16, %r_vl;")
        self.emit("    setp.ne.u64 %p_core, %rd_CoreOut, 0; setp.le.u32 %p_cached, %r_M, 16;")
        self.emit("    mul.wide.u32 %rd_ho, %r_kh, 512; add.u64 %rd_K, %rd_K, %rd_ho; add.u64 %rd_Q, %rd_Q, %rd_ho;")
        preload_end = self.lbl("gdn_preload_end")
        self.emit(f"    @!%p_cached bra {preload_end};")
        self.emit("    mad.lo.u32 %r_dst, %r_tid, 16, %r_sm; mad.lo.u32 %r_offset, %r_wid, 512, %r_lane;")
        self.emit("    mul.wide.u32 %rd_o, %r_offset, 16; add.u64 %rd_ks, %rd_K, %rd_o; add.u64 %rd_qs, %rd_Q, %rd_o;")
        for m in range(0, 16, 4):
            self.emit(f"    add.u32 %r_tok, %r_wid, {m}; setp.lt.u32 %p_in, %r_tok, %r_M;")
            self.emit("    and.pred %p_readq, %p_in, %p_core;")
            self.emit(f"    @%p_in cp.async.ca.shared.global [%r_dst+{m*512}], [%rd_ks+{m*8192}], 16;")
            self.emit(f"    @%p_readq cp.async.ca.shared.global [%r_dst+{8192+m*512}], [%rd_qs+{m*8192}], 16;")
        self.emit("    cp.async.commit_group;")
        self.emit(f"{preload_end}:")
        size = 2 if bf16 else 4
        self.emit("    mad.lo.u32 %r_i, %r_vh, 8, %r_kg; mad.lo.u32 %r_i, %r_i, 2048, %r_vc;")
        self.emit(f"    mul.wide.u32 %rd_o, %r_i, {size}; add.u64 %rd_si, %rd_SIn, %rd_o; add.u64 %rd_so, %rd_SOut, %rd_o;")
        for i in range(16):
            if bf16:
                self.emit(f"    ld.global.cs.u16 %r_sb, [%rd_si+{256*i}]; shl.b32 %r_sb, %r_sb, 16; mov.b32 %f_s{i}, %r_sb;")
            else:
                self.emit(f"    ld.global.cs.f32 %f_s{i}, [%rd_si+{512*i}];")
        self.emit("    mul.wide.u32 %rd_g, %r_kg, 64; mad.lo.u32 %r_qk, %r_kg, 64, %r_sm;")
        self.emit("    add.u64 %rd_kp, %rd_K, %rd_g; add.u64 %rd_qp, %rd_Q, %rd_g;")
        self.emit("    mul.wide.u32 %rd_o, %r_vh, 4; add.u64 %rd_dp, %rd_Dec, %rd_o; add.u64 %rd_bp, %rd_Bet, %rd_o;")
        self.emit("    mad.lo.u32 %r_i, %r_vh, 128, %r_vc; mul.wide.u32 %rd_o, %r_i, 4;")
        self.emit("    add.u64 %rd_vp, %rd_V, %rd_o; add.u64 %rd_op, %rd_CoreOut, %rd_o;")
        self.emit("    setp.eq.u32 %p_warp0, %r_wid, 0; setp.lt.u32 %p_even, %r_lane, 16;")
        self.emit("    setp.eq.u32 %p_writer, %r_kg, 0; mad.lo.u32 %r_lane8, %r_vl, 8, %r_sm;")
        self.emit("    mad.lo.u32 %r_write, %r_wid, 128, %r_lane8; mov.u32 %r_slot, 16384;")
        self.emit("    mov.u32 %r_m, 0;")
        loop, store, advance = self.lbl("gdn_token"), self.lbl("gdn_store"), self.lbl("gdn_advance")
        self.emit(f"    setp.eq.u32 %p_empty, %r_M, 0; @%p_empty bra {store};")
        self.emit("    @%p_cached cp.async.wait_group 0; @%p_cached bar.sync 0;")
        self.emit(f"{loop}:")
        self.emit("    ld.global.ca.f32 %f_d, [%rd_dp]; ld.global.ca.f32 %f_b, [%rd_bp]; ld.global.ca.f32 %f_v, [%rd_vp];")
        self._fast_gdn_vector(False)
        self.emit("    mov.f32 %f_kv, 0f00000000;")
        for i in range(16):
            self.emit(f"    mul.rn.f32 %f_s{i}, %f_s{i}, %f_d; fma.rn.f32 %f_kv, %f_s{i}, %f_k{i}, %f_kv;")
        # The next prediction can start before every warp has read the
        # current prediction. Alternate slots even when CoreOut is null.
        self.emit("    add.u32 %r_wr, %r_write, %r_slot; add.u32 %r_rd, %r_lane8, %r_slot;")
        self._fast_gdn_reduce("%f_kv", "%f_pv", False)
        self.emit("    sub.rn.f32 %f_dv, %f_v, %f_pv; mul.rn.f32 %f_dv, %f_dv, %f_b;")
        for i in range(16):
            self.emit(f"    fma.rn.f32 %f_s{i}, %f_k{i}, %f_dv, %f_s{i};")
        self.emit(f"    @!%p_core bra {advance};")
        self._fast_gdn_vector(True)
        self.emit("    mov.f32 %f_op, 0f00000000;")
        for i in range(16):
            self.emit(f"    fma.rn.f32 %f_op, %f_s{i}, %f_q{i}, %f_op;")
        self.emit("    add.u32 %r_wr, %r_write, 17408; add.u32 %r_rd, %r_lane8, 17408;")
        self._fast_gdn_reduce("%f_op", "%f_out", True)
        self.emit("    @%p_writer st.global.f32 [%rd_op], %f_out;")
        self.emit(f"{advance}:")
        self.emit("    xor.b32 %r_slot, %r_slot, 512; add.u32 %r_qk, %r_qk, 512;")
        self.emit("    add.u64 %rd_kp, %rd_kp, 8192; add.u64 %rd_qp, %rd_qp, 8192;")
        self.emit("    add.u64 %rd_dp, %rd_dp, 128; add.u64 %rd_bp, %rd_bp, 128;")
        self.emit("    add.u64 %rd_vp, %rd_vp, 16384; add.u64 %rd_op, %rd_op, 16384;")
        self.emit(f"    add.u32 %r_m, %r_m, 1; setp.lt.u32 %p_more, %r_m, %r_M; @%p_more bra {loop};")
        self.emit(f"{store}:")
        for i in range(16):
            if bf16:
                self.emit(f"    cvt.rn.bf16.f32 %h_sb, %f_s{i}; st.global.cs.u16 [%rd_so+{256*i}], %h_sb;")
            else:
                self.emit(f"    st.global.cs.f32 [%rd_so+{512*i}], %f_s{i};")
        self.emit("    ret;")
        self.end_kernel()

    def emit_gdn_delta_recur_multi_fast_bf16(self):
        self._fast_gdn(True)

    def emit_gdn_delta_recur_multi_fast_f32(self):
        self._fast_gdn(False)

    def emit_all_batch_fast(self):
        self.emit_hc_up_mix_mma_sk()
        self.emit_hc_combine_norm_fused_batch()
        self.emit_gemm_w8_mma_db()
        self.emit_gemm_w4_mma_db()
        self.emit_gemm_w8_mma_sk_part_db()
        self.emit_gemm_w4_mma_sk_part_db()
        self.emit_moe_w13_dedup_mma_fast()
        self.emit_moe_w2_dedup_mma_slots_fast()
        self.emit_router_topk8_and_group_m16()
        self.emit_router_gemv_bf16_m16()
        self.emit_lm_head_prep_list_batch()
        self.emit_lm_head_screen_mma_m8_fast()
        self.emit_lm_head_rescore_scan_list_b()
        self.emit_lm_head_refine_list_b()
        self.emit_lm_head_refine_mma_cond()
        self.emit_gdn_delta_recur_multi_fast_bf16()
        self.emit_gdn_delta_recur_multi_fast_f32()
