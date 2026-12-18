"""Additive SM86 verifier kernels for 1..16 tokens.

Mix BatchOpt9Mixin into PTXBuilder alongside BatchFastMixin and BatchOpt8Mixin.
All counters are device u32s, initially zero, reset by the kernel. Use private
scratch and counters for each concurrent stream. See the HC launch contract.
"""

GDN_COMMIT_GRID_X = 30 * 32
GDN_COMMIT_BLOCK_X = 512
GDN_COMMIT_SMEM = 512 + 4096
GDN_GNORM_GRID_X = 32
GDN_GNORM_BLOCK_X = 512
# Q, two [8,128] reduction arrays and four RMS sums, then K and snapshots.
_GDN_K = 512 + 2 * 4096 + 16
GDN_GNORM_TREE2_SMEM = _GDN_K + 512 + 2 * 9 * 512 * 4
GDN_GNORM_TREE_SMEM = _GDN_K + 16 * (512 + 512 + 4)
ROUTER_GRID_X = 65
ROUTER_BLOCK_X = 128
ROUTER_SMEM = 32768
HC_CN_DOWN_GRID_X = 72
HC_CN_DOWN_BLOCK_X = 128
HC_CN_DOWN_SMEM = 8704


def _vec(name, start=0, size=4):
    return "{" + ",".join(f"%{name}{i}" for i in range(start, start + size)) + "}"


class BatchOpt9Mixin:
    def emit_all_batch_opt9(self):
        for bf16 in (True, False):
            self.emit_gdn_tree_commit_all30(bf16)
            for slots in (2, 4):
                self.emit_gdn_delta_recur_gnorm_tree(bf16, slots)
        self.emit_router_gemv_topk_group_m16()
        self.emit_hc_cn_down_fused_m16()

    def _opt9_state(self, bf16, rows, store=False):
        """Each thread owns one column of a contiguous strip of key rows."""
        e = self.emit
        width = 2 if bf16 else 4
        e(f"    mul.wide.u32 %rd_so, %r_cell, {width};")
        base = "%rd_SOut" if store else "%rd_SIn"
        e(f"    add.u64 %rd_sp, {base}, %rd_so;")
        for i in range(rows):
            p = f"[%rd_sp+{i * 128 * width}]"
            if store:
                if bf16:
                    e(f"    cvt.rn.bf16.f32 %h_sb, %f_s{i}; st.global.wb.u16 {p}, %h_sb;")
                else:
                    e(f"    st.global.wb.f32 {p}, %f_s{i};")
            elif bf16:
                e(f"    ld.global.cs.u16 %r_sb, {p}; shl.b32 %r_sb, %r_sb, 16; mov.b32 %f_s{i}, %r_sb;")
            else:
                e(f"    ld.global.cs.f32 %f_s{i}, {p};")

    def _opt9_conv_commit(self):
        """ConvSt[8192,3] is channel major. QKVZ has 12288 floats per node."""
        e = self.emit
        e("    mad.lo.u32 %r_ch, %r_head, 256, %r_tid;")
        e("    mul.wide.u32 %rd_o, %r_ch, 12; add.u64 %rd_cs, %rd_conv, %rd_o;")
        e("    mul.wide.u32 %rd_o, %r_ch, 4; add.u64 %rd_qc, %rd_qkvz, %rd_o;")
        # Load both channels' three sources before overwriting either history.
        for j in range(3):
            old, join = self.lbl("cn_old"), self.lbl("cn_join")
            e(f"    add.u32 %r_j, %r_n, {j}; mul.wide.u32 %rd_o, %r_j, 4;")
            e(f"    setp.lt.u32 %p_old, %r_j, 3; @%p_old bra {old};")
            e("    add.u64 %rd_p, %rd_path, %rd_o; ld.global.ca.u32 %r_node, [%rd_p+-12];")
            e("    mul.wide.u32 %rd_o, %r_node, 49152; add.u64 %rd_p, %rd_qc, %rd_o;")
            for c in range(2):
                e(f"    ld.global.cs.f32 %f_hist{c}_{j}, [%rd_p+{512*c}];")
            e(f"    bra {join};")
            e(f"{old}:")
            e("    add.u64 %rd_p, %rd_cs, %rd_o;")
            for c in range(2):
                e(f"    ld.global.f32 %f_hist{c}_{j}, [%rd_p+{1536*c}];")
            e(f"{join}:")
        for c in range(2):
            for j in range(3):
                e(f"    st.global.wb.f32 [%rd_cs+{1536*c + 4*j}], %f_hist{c}_{j};")

    def emit_gdn_tree_commit_all30(self, bf16):
        """960 CTAs x 512 threads (4 row-groups x 128 cols, 32 rows/thread).

        Eight u64[30] tables, then u32 path[16] and device u32 n_acc.
        Use the live state parity's table. The Q table is ABI-only and may be
        null because the commit has no core output. No stride depends on M.
        """
        dtype = "bf16" if bf16 else "f32"
        self._fast_begin(f"gdn_tree_commit_all30_{dtype}",
                         "state_tbl conv_tbl qkvz_tbl q_tbl k_tbl v_tbl dec_tbl bet_tbl path n_acc",
                         threads=GDN_COMMIT_BLOCK_X, smem=GDN_COMMIT_SMEM)
        e = self.emit
        self._fast_lanes()
        self._fast_sm()
        e("    ld.global.ca.u32 %r_n, [%rd_n_acc]; setp.eq.u32 %p_empty, %r_n, 0; @%p_empty ret;")
        e("    shr.u32 %r_layer, %r_bx, 5; and.b32 %r_head, %r_bx, 31; shr.u32 %r_kh, %r_head, 1;")
        e("    shr.u32 %r_pair, %r_tid, 7; and.b32 %r_col, %r_tid, 127; setp.eq.u32 %p_first, %r_pair, 0;")
        e("    mul.wide.u32 %rd_lo, %r_layer, 8;")
        for tbl, dest in (("state", "SIn"), ("conv", "conv"), ("qkvz", "qkvz"),
                          ("k", "K"), ("v", "V"), ("dec", "Dec"), ("bet", "Bet")):
            e(f"    add.u64 %rd_p, %rd_{tbl}_tbl, %rd_lo; ld.global.ca.u64 %rd_{dest}, [%rd_p];")
        skip_conv = self.lbl("skip_conv")
        e(f"    @!%p_first bra {skip_conv};")
        self._opt9_conv_commit()
        e(f"{skip_conv}:")
        e("    mad.lo.u32 %r_cell, %r_head, 16384, %r_col; mad.lo.u32 %r_cell, %r_pair, 4096, %r_cell;")
        e("    mad.lo.u32 %r_scol, %r_col, 4, %r_sm;")
        e("    mad.lo.u32 %r_red, %r_pair, 1024, %r_scol; mad.lo.u32 %r_bank, %r_pair, 128, %r_sm;")
        self._opt9_state(bf16, 32)
        e("    mov.u32 %r_i, 0;")
        loop = self.lbl("all30")
        e(f"{loop}:")
        e("    mul.wide.u32 %rd_o, %r_i, 4; add.u64 %rd_p, %rd_path, %rd_o; ld.global.ca.u32 %r_m, [%rd_p];")
        e("    mad.lo.u32 %r_qki, %r_m, 2048, %r_col; mad.lo.u32 %r_qki, %r_kh, 128, %r_qki;")
        e("    mul.wide.u32 %rd_o, %r_qki, 4; add.u64 %rd_p, %rd_K, %rd_o; @%p_first ld.global.cs.f32 %f_kv, [%rd_p];")
        e("    mad.lo.u32 %r_di, %r_m, 32, %r_head; mul.wide.u32 %rd_o, %r_di, 4;")
        e("    add.u64 %rd_p, %rd_Dec, %rd_o; ld.global.cs.f32 %f_dec, [%rd_p];")
        e("    add.u64 %rd_p, %rd_Bet, %rd_o; ld.global.cs.f32 %f_bet, [%rd_p];")
        e("    mad.lo.u32 %r_vi, %r_di, 128, %r_col; mul.wide.u32 %rd_o, %r_vi, 4;")
        e("    add.u64 %rd_p, %rd_V, %rd_o; ld.global.cs.f32 %f_v, [%rd_p];")
        e("    @%p_first st.shared.f32 [%r_scol], %f_kv; bar.sync 0;")
        self._opt9_dot(32, output=False)
        e("    bar.sync 0;")
        self._opt9_fold(False)
        e("    sub.rn.f32 %f_dv, %f_v, %f_val; mul.rn.f32 %f_dv, %f_dv, %f_bet;")
        for i in range(32):
            e(f"    ld.shared.f32 %f_ki, [%r_bank+{4*i}]; fma.rn.f32 %f_s{i}, %f_ki, %f_dv, %f_s{i};")
        e("    bar.sync 0;")
        e(f"    add.u32 %r_i, %r_i, 1; setp.lt.u32 %p_more, %r_i, %r_n; @%p_more bra {loop};")
        e("    mov.u64 %rd_SOut, %rd_SIn;")
        self._opt9_state(bf16, 32, store=True)
        e("    ret;")
        self.end_kernel()

    def _opt9_gdn_inputs(self, verify):
        e = self.emit
        col = "%r_col" if verify else "%r_tid"
        e(f"    mad.lo.u32 %r_qki, %r_m, 2048, {col}; mad.lo.u32 %r_qki, %r_kh, 128, %r_qki;")
        if verify:
            e("    ld.param.u64 %rd_K, [p_K]; ld.param.u64 %rd_Q, [p_Q];")
        e("    mul.wide.u32 %rd_o, %r_qki, 4; add.u64 %rd_p, %rd_K, %rd_o;")
        if verify:
            e("    @%p_first ld.global.cs.f32 %f_kv, [%rd_p]; add.u64 %rd_p, %rd_Q, %rd_o;")
            e("    @%p_first ld.global.cs.f32 %f_qv, [%rd_p];")
        else:
            e("    ld.global.cs.f32 %f_kv, [%rd_p];")
        e("    mad.lo.u32 %r_di, %r_m, 32, %r_head; mul.wide.u32 %rd_o, %r_di, 4;")
        for arg, reg in (("Dec", "dec"), ("Bet", "bet")):
            if verify:
                e(f"    ld.param.u64 %rd_{arg}, [p_{arg}];")
            e(f"    add.u64 %rd_p, %rd_{arg}, %rd_o; ld.global.cs.f32 %f_{reg}, [%rd_p];")
        e(f"    mad.lo.u32 %r_vi, %r_di, 128, {col}; mul.wide.u32 %rd_o, %r_vi, 4;")
        if verify:
            e("    ld.param.u64 %rd_V, [p_V];")
        e("    add.u64 %rd_p, %rd_V, %rd_o; ld.global.cs.f32 %f_v, [%rd_p];")

    def _opt9_dot(self, rows, output):
        e = self.emit
        for start in range(0, rows, 16):
            e("    mov.f32 %f_part, 0f00000000;")
            for i in range(start, start + 16):
                e(f"    ld.shared.f32 %f_ki, [%r_bank+{4*i}];")
                if output:
                    e(f"    fma.rn.f32 %f_s{i}, %f_ki, %f_dv, %f_s{i}; ld.shared.f32 %f_ki, [%r_qbase+{4*i}];")
                else:
                    e(f"    mul.rn.f32 %f_s{i}, %f_s{i}, %f_dec;")
                e(f"    fma.rn.f32 %f_part, %f_s{i}, %f_ki, %f_part;")
            if rows == 128:
                if start:
                    e("    add.rn.f32 %f_pred, %f_pred, %f_part;")
                else:
                    e("    mov.f32 %f_pred, %f_part;")
            else:
                offset = 512 + 4096 * int(output) + 512 * (start // 16)
                e(f"    st.shared.f32 [%r_red+{offset}], %f_part;")

    def _opt9_two_slots(self, restore):
        # 32 FP32s per thread per snapshot. Keep 23 in registers and 9 in
        # thread-private SMEM planes. The maximum footprint is 46,096 bytes.
        e = self.emit
        slot = "%r_load" if restore else "%r_save"
        skip = self.lbl("snap_skip")
        e(f"    setp.ge.u32 %p_none, {slot}, 2; @%p_none bra {skip};")
        e(f"    mad.lo.u32 %r_snap, {slot}, 18432, %r_st;")
        for i in range(9):
            addr = f"[%r_snap+{_GDN_K + 512 + i*2048}]"
            e(f"    ld.shared.f32 %f_s{i}, {addr};" if restore else f"    st.shared.f32 {addr}, %f_s{i};")
        e(f"    setp.eq.u32 %p_slot0, {slot}, 0;")
        for i in range(9, 32):
            if restore:
                e(f"    selp.f32 %f_s{i}, %f_a{i}, %f_b{i}, %p_slot0;")
            else:
                e(f"    @%p_slot0 mov.f32 %f_a{i}, %f_s{i}; @!%p_slot0 mov.f32 %f_b{i}, %f_s{i};")
        e(f"{skip}:")

    def _opt9_replay(self):
        # Four 64 KiB snapshots cannot fit on one SM. A snapshot instead
        # records the exact rank-one updates on its path. Replay the rounded
        # decays and FMAs in preorder, never recomputing a prediction.
        e = self.emit
        ready, loop = self.lbl("no_replay"), self.lbl("replay")
        e(f"    setp.ge.u32 %p_none, %r_load, 4; @%p_none bra {ready};")
        for j in range(4):
            e(f"    setp.eq.u32 %p_slot, %r_load, {j}; @%p_slot mov.u32 %r_path, %r_slot{j};")
        for i in range(32):
            e(f"    mov.f32 %f_s{i}, %f_base{i};")
        e("    mov.u32 %r_bits, %r_path;")
        e(f"{loop}:")
        e("    brev.b32 %r_j, %r_bits; clz.b32 %r_j, %r_j;")
        e("    mad.lo.u32 %r_addr, %r_j, 4, %r_sm;")
        e(f"    ld.shared.f32 %f_decay, [%r_addr+{_GDN_K+16384}];")
        e("    mad.lo.u32 %r_addr, %r_j, 512, %r_scol;")
        e(f"    ld.shared.f32 %f_delta, [%r_addr+{_GDN_K+8192}];")
        e("    mad.lo.u32 %r_addr, %r_j, 512, %r_qbase;")
        for i in range(32):
            e(f"    ld.shared.f32 %f_ki, [%r_addr+{_GDN_K+i*4}];")
            e(f"    mul.rn.f32 %f_s{i}, %f_s{i}, %f_decay; fma.rn.f32 %f_s{i}, %f_ki, %f_delta, %f_s{i};")
        e("    sub.u32 %r_t, %r_bits, 1; and.b32 %r_bits, %r_bits, %r_t;")
        e(f"    setp.ne.u32 %p_again, %r_bits, 0; @%p_again bra {loop};")
        e(f"{ready}:")

    def _opt9_fold(self, output):
        e = self.emit
        base = 512 + 4096 * int(output)
        e(f"    ld.shared.f32 %f_val, [%r_scol+{base}];")
        for i in range(1, 8):
            e(f"    ld.shared.f32 %f_t, [%r_scol+{base+512*i}]; add.rn.f32 %f_val, %f_val, %f_t;")

    def _opt9_gnorm(self):
        # Only the first 128 threads own outputs. The full CTA participates
        # in both barriers. The original kernel gates with sigmoid(z).
        e = self.emit
        wait, done = self.lbl("norm_wait"), self.lbl("norm_done")
        e(f"    @!%p_first bra {wait};")
        self._opt9_fold(True)
        e("    ld.param.u64 %rd_QKVZ, [p_QKVZ]; ld.param.u64 %rd_NormW, [p_NormW];")
        e("    mad.lo.u32 %r_zi, %r_m, 8192, %r_vi; mul.wide.u32 %rd_o, %r_zi, 4;")
        e("    add.u64 %rd_p, %rd_QKVZ, %rd_o; ld.global.cs.f32 %f_z, [%rd_p+32768];")
        e("    mul.wide.u32 %rd_o, %r_col, 2; add.u64 %rd_p, %rd_NormW, %rd_o;")
        e("    ld.global.ca.u16 %r_w, [%rd_p]; shl.b32 %r_w, %r_w, 16; mov.b32 %f_w, %r_w;")
        e("    mul.rn.f32 %f_sq, %f_val, %f_val;")
        self._fast_sum("%f_sq")
        e("    mad.lo.u32 %r_addr, %r_wid, 4, %r_sm; setp.eq.u32 %p_lane0, %r_lane, 0;")
        e("    @%p_lane0 st.shared.f32 [%r_addr+8704], %f_sq;")
        e(f"{wait}:")
        e(f"    bar.sync 0; @!%p_first bra {done};")
        e("    ld.shared.f32 %f_sq, [%r_sm+8704];")
        for i in range(1, 4):
            e(f"    ld.shared.f32 %f_t, [%r_sm+{8704+4*i}]; add.rn.f32 %f_sq, %f_sq, %f_t;")
        e("    mul.f32 %f_sq, %f_sq, 0f3C000000; add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq;")
        e("    mul.rn.f32 %f_val, %f_val, %f_rn; mul.rn.f32 %f_val, %f_val, %f_w;")
        self.emit_fast_sigmoid("%f_gate", "%f_z")
        e("    mul.rn.f32 %f_val, %f_val, %f_gate; cvt.rn.f16.f32 %h_y, %f_val;")
        e("    ld.param.u64 %rd_OutF16, [p_OutF16]; ld.param.u64 %rd_ZeroBO, [p_ZeroBO];")
        e("    mul.wide.u32 %rd_o, %r_vi, 2; add.u64 %rd_p, %rd_OutF16, %rd_o; st.global.u16 [%rd_p], %h_y;")
        e("    setp.ne.u64 %p_zero, %rd_ZeroBO, 0; setp.lt.and.u32 %p_zero, %r_col, 64, %p_zero;")
        e("    mad.lo.u32 %r_zi, %r_di, 64, %r_col; mul.wide.u32 %rd_o, %r_zi, 4;")
        e("    add.u64 %rd_p, %rd_ZeroBO, %rd_o; @%p_zero st.global.f32 [%rd_p], 0f00000000;")
        e(f"{done}:")

    def emit_gdn_delta_recur_gnorm_tree(self, bf16, max_slots=4):
        """One 512-thread CTA per value head. SOut, ZeroBO and WinPath may be null.

        As in tree verification, slot indices >= max_slots are inactive.
        A non-null WinPath selects node indices and disables snapshots.
        """
        tag = {2: "tree2", 4: "tree"}[max_slots]
        dtype = "bf16" if bf16 else "f32"
        replay = max_slots == 4
        # Load pointers at their use sites to keep them out of the live
        # register set across the recurrence and snapshot loops.
        args = "SIn SOut Q K V Dec Bet QKVZ NormW OutF16 ZeroBO SaveSlot LoadSlot WinPath"
        self.begin_kernel([f".visible .entry gdn_delta_recur_gnorm_{tag}_{dtype}(",
                           *(f"    .param .u64 p_{arg}," for arg in args.split()),
                           "    .param .u32 p_M", ")", f".reqntid {GDN_GNORM_BLOCK_X}, 1, 1", "{"],
                          smem_bytes=GDN_GNORM_TREE_SMEM if replay else GDN_GNORM_TREE2_SMEM)
        e = self.emit
        e("    ld.param.u64 %rd_SIn, [p_SIn]; ld.param.u64 %rd_WinPath, [p_WinPath]; ld.param.u32 %r_M, [p_M];")
        self._fast_lanes()
        self._fast_sm()
        e("    mov.u32 %r_head, %r_bx; shr.u32 %r_kh, %r_head, 1;")
        e("    shr.u32 %r_pair, %r_tid, 7; and.b32 %r_col, %r_tid, 127; setp.eq.u32 %p_first, %r_pair, 0;")
        e("    mad.lo.u32 %r_cell, %r_head, 16384, %r_col; mad.lo.u32 %r_cell, %r_pair, 4096, %r_cell;")
        e("    mad.lo.u32 %r_scol, %r_col, 4, %r_sm; mad.lo.u32 %r_st, %r_tid, 4, %r_sm;")
        e("    mad.lo.u32 %r_red, %r_pair, 1024, %r_scol; mad.lo.u32 %r_qbase, %r_pair, 128, %r_sm;")
        self._opt9_state(bf16, 32)
        if replay:
            for i in range(32):
                e(f"    mov.f32 %f_base{i}, %f_s{i};")
            e("    mov.u32 %r_path, 0;")
        loop, finish, path, ready = (self.lbl(p) for p in ("gn_node", "gn_end", "gn_path", "gn_ready"))
        e("    mov.u32 %r_i, 0; setp.ne.u64 %p_path, %rd_WinPath, 0;")
        e(f"{loop}:")
        e(f"    setp.ge.u32 %p_end, %r_i, %r_M; @%p_end bra {finish};")
        e("    mul.wide.u32 %rd_i4, %r_i, 4; mov.u32 %r_m, %r_i; mov.u32 %r_save, 0xffffffff;")
        e(f"    @%p_path bra {path};")
        e("    ld.param.u64 %rd_SaveSlot, [p_SaveSlot]; ld.param.u64 %rd_LoadSlot, [p_LoadSlot];")
        e("    add.u64 %rd_p, %rd_SaveSlot, %rd_i4; ld.global.ca.u32 %r_save, [%rd_p];")
        e("    add.u64 %rd_p, %rd_LoadSlot, %rd_i4; ld.global.ca.u32 %r_load, [%rd_p];")
        e(f"    setp.eq.u32 %p_root, %r_i, 0; @%p_root bra {ready};")
        if replay:
            self._opt9_replay()
        else:
            self._opt9_two_slots(True)
        e(f"    bra {ready};")
        e(f"{path}:")
        e("    add.u64 %rd_p, %rd_WinPath, %rd_i4; ld.global.ca.u32 %r_m, [%rd_p];")
        e(f"{ready}:")
        self._opt9_gdn_inputs(True)
        e(f"    mov.u32 %r_koff, {_GDN_K};")
        if replay:
            e("    mad.lo.u32 %r_koff, %r_i, 512, %r_koff;")
        e("    add.u32 %r_bank, %r_qbase, %r_koff; add.u32 %r_kdst, %r_scol, %r_koff;")
        e("    @%p_first st.shared.f32 [%r_scol], %f_qv; @%p_first st.shared.f32 [%r_kdst], %f_kv;")
        e("    bar.sync 0;")
        self._opt9_dot(32, output=False)
        e("    bar.sync 0;")
        self._opt9_fold(False)
        e("    sub.rn.f32 %f_dv, %f_v, %f_val; mul.rn.f32 %f_dv, %f_dv, %f_bet;")
        if replay:
            e("    mad.lo.u32 %r_addr, %r_i, 4, %r_sm; setp.eq.u32 %p_t0, %r_tid, 0;")
            e(f"    @%p_t0 st.shared.f32 [%r_addr+{_GDN_K+16384}], %f_dec;")
            e("    @%p_first st.shared.f32 [%r_kdst+8192], %f_dv;")
            e("    shl.b32 %r_bit, 1, %r_i; or.b32 %r_path, %r_path, %r_bit;")
            for j in range(4):
                e(f"    setp.eq.u32 %p_slot, %r_save, {j}; @%p_slot mov.u32 %r_slot{j}, %r_path;")
        self._opt9_dot(32, output=True)
        if not replay:
            self._opt9_two_slots(False)
        e("    bar.sync 0;")
        self._opt9_gnorm()
        e(f"    add.u32 %r_i, %r_i, 1; bra {loop};")
        e(f"{finish}:")
        e("    ld.param.u64 %rd_SOut, [p_SOut]; setp.eq.u64 %p_null, %rd_SOut, 0; @%p_null ret;")
        self._opt9_state(bf16, 32, store=True)
        e("    ret;")
        self.end_kernel()

    def _opt9_ticket(self, counter, limit, offset):
        """Publish every warp's stores, acquire earlier CTAs and broadcast the ticket."""
        e = self.emit
        e("    setp.eq.u32 %p_leader, %r_tid, 0; bar.sync 0;")
        e(f"    @%p_leader atom.acq_rel.gpu.global.add.u32 %r_prev, [{counter}], 1;")
        e(f"    @%p_leader st.shared.u32 [%r_sm+{offset}], %r_prev;")
        e(f"    bar.sync 0; ld.shared.u32 %r_prev, [%r_sm+{offset}];")
        e(f"    add.u32 %r_ticket, %r_prev, 1; setp.eq.u32 %p_lastcta, %r_ticket, {limit};")

    def emit_router_gemv_topk_group_m16(self):
        """65 CTAs. Logits is f32[M,256] scratch. One u32 cnt is sufficient."""
        self._fast_begin("router_gemv_topk_group_m16",
                         "RW SGW X Logits SGOut TopIds TopW ChunkEid ChunkOff ChunkCnt SortedMS NumChunks cnt",
                         "M", threads=ROUTER_BLOCK_X, smem=ROUTER_SMEM)
        e = self.emit
        self._fast_lanes()
        self._fast_sm()
        # Same lane order, 8-token stages and BF16 dot products as router_gemv_bf16_m16.
        e("    mad.lo.u32 %r_row, %r_bx, 4, %r_wid; setp.eq.u32 %p_gate, %r_row, 256;")
        e("    setp.gt.u32 %p_idle, %r_row, 256; mul.wide.u32 %rd_o, %r_row, 4096;")
        e("    add.u64 %rd_row, %rd_RW, %rd_o; @%p_gate mov.u64 %rd_row, %rd_SGW;")
        e("    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_row, %rd_row, %rd_o;")
        e("    mad.lo.u32 %r_dst, %r_tid, 16, %r_sm; mul.wide.u32 %rd_off, %r_tid, 16;")
        e("    add.u64 %rd_src, %rd_X, %rd_off; mov.u32 %r_m0, 0;")
        rows, kloop, done = self.lbl("router_rows"), self.lbl("router_k"), self.lbl("router_idle")
        e(f"{rows}:")
        e("    sub.u32 %r_left, %r_M, %r_m0;")
        for m in range(8):
            e(f"    setp.gt.u32 %p_live, %r_left, {m}; selp.u32 %r_bytes, 16, 0, %p_live;")
            for half in (0, 2048):
                off = 4096*m+half
                e(f"    cp.async.ca.shared.global [%r_dst+{off}], [%rd_src+{off}], 16, %r_bytes;")
            if m % 4 == 3:
                e("    cp.async.commit_group;")
        self._fast_zero("acc", 8)
        e("    cp.async.wait_group 0; bar.sync 0;")
        e(f"    @%p_idle bra {done};")
        e("    mov.u64 %rd_wp, %rd_row; mad.lo.u32 %r_xp, %r_lane, 16, %r_sm; mov.u32 %r_kb, 0;")
        e(f"{kloop}:")
        e(f"    ld.global.ca.v4.u32 {_vec('r_w')}, [%rd_wp];")
        for j in range(4):
            self._fast_bf_pair(f"%r_w{j}", f"%f_w{2*j}", f"%f_w{2*j+1}")
        for m in range(8):
            e(f"    ld.shared.v4.u32 {_vec('r_x')}, [%r_xp+{4096*m}];")
            for j in range(4):
                e(f"    mov.b32 {{%h_a,%h_b}}, %r_x{j}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
                e(f"    fma.rn.f32 %f_acc{m}, %f_a, %f_w{2*j}, %f_acc{m};")
                e(f"    fma.rn.f32 %f_acc{m}, %f_b, %f_w{2*j+1}, %f_acc{m};")
        e("    add.u64 %rd_wp, %rd_wp, 512; add.u32 %r_xp, %r_xp, 512; add.u32 %r_kb, %r_kb, 1;")
        e(f"    setp.lt.u32 %p_more, %r_kb, 8; @%p_more bra {kloop};")
        e("    setp.eq.u32 %p_first, %r_lane, 0;")
        for m in range(8):
            self._fast_sum(f"%f_acc{m}")
        e(f"    @!%p_first bra {done};")
        gate = self.lbl("router_gate")
        e(f"    @%p_gate bra {gate};")
        e("    mad.lo.u32 %r_idx, %r_m0, 256, %r_row; mul.wide.u32 %rd_o, %r_idx, 4;")
        e("    add.u64 %rd_p, %rd_Logits, %rd_o;")
        for m in range(8):
            e(f"    setp.gt.u32 %p_live, %r_left, {m}; @%p_live st.global.f32 [%rd_p+{1024*m}], %f_acc{m};")
        e(f"    bra {done};")
        e(f"{gate}:")
        e("    mul.wide.u32 %rd_o, %r_m0, 4; add.u64 %rd_p, %rd_SGOut, %rd_o;")
        for m in range(8):
            self.emit_fast_sigmoid("%f_gate", f"%f_acc{m}")
            e(f"    setp.gt.u32 %p_live, %r_left, {m}; @%p_live st.global.f32 [%rd_p+{4*m}], %f_gate;")
        e(f"{done}:")
        arrived = self.lbl("router_arrive")
        e(f"    add.u32 %r_m0, %r_m0, 8; setp.ge.u32 %p_done, %r_m0, %r_M; @%p_done bra {arrived};")
        e(f"    bar.sync 0; add.u64 %rd_src, %rd_src, 32768; bra {rows};")
        e(f"{arrived}:")
        # The ticket must not overlap mask initialization after the broadcast.
        self._opt9_ticket("%rd_cnt", ROUTER_GRID_X, ROUTER_SMEM - 4)
        e("    @!%p_lastcta ret; @%p_leader st.release.gpu.global.u32 [%rd_cnt], 0;")
        e("    mad.lo.u32 %r_expert, %r_tid, 4, %r_sm; st.shared.u32 [%r_expert], 0;")
        e("    st.shared.u32 [%r_expert+512], 0; bar.sync 0; mov.u32 %r_m, %r_wid;")
        # Four warps process tokens in steps of four, preserving the
        # eight probability folds and ID tie-break of the 256-thread kernel.
        token, group = self.lbl("top_token"), self.lbl("top_group")
        e(f"{token}:")
        e(f"    setp.ge.u32 %p_done, %r_m, %r_M; @%p_done bra {group};")
        e("    mad.lo.u32 %r_idx, %r_m, 256, %r_lane; mul.wide.u32 %rd_o, %r_idx, 4;")
        e("    add.u64 %rd_p, %rd_Logits, %rd_o;")
        for i in range(8):
            e(f"    ld.global.cg.f32 %f_v{i}, [%rd_p+{128*i}];")
        e("    mov.f32 %f_max, %f_v0;")
        for i in range(1, 8):
            e(f"    max.f32 %f_max, %f_max, %f_v{i};")
        for off in (16, 8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_t, %f_max, {off}, 31, 0xffffffff; max.f32 %f_max, %f_max, %f_t;")
        # Reproduce the original 8 butterfly sums followed by a left fold.
        for i in range(8):
            e(f"    sub.rn.f32 %f_t, %f_v{i}, %f_max; mul.rn.f32 %f_t, %f_t, 0f3FB8AA3B;")
            e(f"    ex2.approx.ftz.f32 %f_v{i}, %f_t; mov.f32 %f_t, %f_v{i};")
            self._fast_sum("%f_t")
            e("    add.rn.f32 %f_sum, %f_sum, %f_t;" if i else "    mov.f32 %f_sum, %f_t;")
        e("    rcp.approx.ftz.f32 %f_inv, %f_sum; mov.f32 %f_top, 0f00000000;")
        e("    mov.f32 %f_keep, 0f00000000; mov.u32 %r_keep, 0;")
        for i in range(8):
            e(f"    mul.rn.f32 %f_v{i}, %f_v{i}, %f_inv; add.u32 %r_id{i}, %r_lane, {32*i};")
        # Positive FP32 probabilities sort as signed integers. The -1
        # sentinel sorts below a softmax probability that underflowed to 0.
        choose = self.lbl("top_choose")
        e("    mov.u32 %r_rank, 0;")
        e(f"{choose}:")
        e("    mov.b32 %r_val, %f_v0; mov.u32 %r_id, %r_id0;")
        for i in range(1, 8):
            e(f"    mov.b32 %r_bits, %f_v{i}; setp.gt.s32 %p_win, %r_bits, %r_val;")
            e(f"    selp.u32 %r_id, %r_id{i}, %r_id, %p_win; max.s32 %r_val, %r_bits, %r_val;")
        e("    redux.sync.max.s32 %r_max, %r_val, 0xffffffff; mov.b32 %f_best, %r_max;")
        e("    setp.eq.u32 %p_win, %r_max, %r_val; selp.u32 %r_id, %r_id, 0xffffffff, %p_win;")
        e("    redux.sync.min.u32 %r_best, %r_id, 0xffffffff; add.rn.f32 %f_top, %f_top, %f_best;")
        e("    setp.eq.u32 %p_keep, %r_lane, %r_rank;")
        e("    @%p_keep mov.u32 %r_keep, %r_best; @%p_keep mov.f32 %f_keep, %f_best;")
        for i in range(8):
            e(f"    setp.eq.u32 %p_win, %r_id{i}, %r_best; @%p_win mov.f32 %f_v{i}, 0fBF800000;")
        e("    add.u32 %r_rank, %r_rank, 1; setp.lt.u32 %p_more, %r_rank, 8;")
        e(f"    @%p_more bra {choose};")
        e("    setp.lt.u32 %p_store, %r_lane, 8; rcp.approx.ftz.f32 %f_inv, %f_top;")
        e("    mul.rn.f32 %f_weight, %f_keep, %f_inv; mad.lo.u32 %r_ms, %r_m, 8, %r_lane;")
        e("    mul.wide.u32 %rd_o, %r_ms, 4; add.u64 %rd_p, %rd_TopIds, %rd_o;")
        e("    @%p_store st.global.u32 [%rd_p], %r_keep; add.u64 %rd_p, %rd_TopW, %rd_o;")
        e("    @%p_store st.global.f32 [%rd_p], %f_weight; mad.lo.u32 %r_a, %r_ms, 4, %r_sm;")
        e("    @%p_store st.shared.u32 [%r_a+2048], %r_keep; mad.lo.u32 %r_a, %r_keep, 4, %r_sm;")
        e("    shl.b32 %r_bit, 1, %r_m; @%p_store atom.shared.or.b32 %r_old, [%r_a], %r_bit;")
        e(f"    add.u32 %r_m, %r_m, 4; bra {token};")
        e(f"{group}:")
        self._opt9_group_pairs()
        e("    shr.u32 %r_m, %r_tid, 3; setp.ge.u32 %p_done, %r_m, %r_M; @%p_done ret;")
        e("    ld.shared.u32 %r_id, [%r_expert+2048]; mad.lo.u32 %r_a, %r_id, 4, %r_sm;")
        e("    ld.shared.u32 %r_mask, [%r_a]; ld.shared.u32 %r_off, [%r_a+1024];")
        e("    shl.b32 %r_bit, 1, %r_m; sub.u32 %r_bit, %r_bit, 1; and.b32 %r_mask, %r_mask, %r_bit;")
        e("    popc.b32 %r_rank, %r_mask; add.u32 %r_idx, %r_off, %r_rank; mul.wide.u32 %rd_o, %r_idx, 4;")
        e("    add.u64 %rd_p, %rd_SortedMS, %rd_o; st.global.u32 [%rd_p], %r_tid; ret;")
        self.end_kernel()

    def _opt9_group_pairs(self):
        # Scan two adjacent experts per thread. Low 16 bits count chunks,
        # high 16 bits count assignments. Both totals are at most 128.
        e = self.emit
        e("    bar.sync 0; mad.lo.u32 %r_pairp, %r_tid, 8, %r_sm;")
        e("    ld.shared.v2.u32 {%r_mask0,%r_mask1}, [%r_pairp];")
        for j in range(2):
            e(f"    popc.b32 %r_count{j}, %r_mask{j}; setp.ne.u32 %p_on{j}, %r_count{j}, 0;")
            e(f"    selp.u32 %r_on{j}, 1, 0, %p_on{j}; mad.lo.u32 %r_pack{j}, %r_count{j}, 65536, %r_on{j};")
        e("    add.u32 %r_pair, %r_pack0, %r_pack1; mov.u32 %r_sum, %r_pair;")
        for off in (1, 2, 4, 8, 16):
            e(f"    shfl.sync.up.b32 %r_t|%p_ok, %r_sum, {off}, 0, 0xffffffff;")
            e("    @%p_ok add.u32 %r_sum, %r_sum, %r_t;")
        e("    mad.lo.u32 %r_a, %r_wid, 4, %r_sm; setp.eq.u32 %p_last, %r_lane, 31;")
        e("    @%p_last st.shared.u32 [%r_a+2560], %r_sum; bar.sync 0;")
        e("    sub.u32 %r_prefix, %r_sum, %r_pair;")
        for w in range(3):
            e(f"    ld.shared.u32 %r_t, [%r_sm+{2560+4*w}]; setp.gt.u32 %p_before, %r_wid, {w};")
            e("    @%p_before add.u32 %r_prefix, %r_prefix, %r_t;")
        for j in range(2):
            e(f"    mad.lo.u32 %r_id, %r_tid, 2, {j}; shr.u32 %r_off, %r_prefix, 16;")
            e(f"    st.shared.u32 [%r_pairp+{1024+4*j}], %r_off; and.b32 %r_chunk, %r_prefix, 65535;")
            e("    mul.wide.u32 %rd_o, %r_chunk, 4;")
            for ptr, reg in (("Eid", "id"), ("Off", "off"), ("Cnt", f"count{j}")):
                e(f"    add.u64 %rd_p, %rd_Chunk{ptr}, %rd_o; @%p_on{j} st.global.u32 [%rd_p], %r_{reg};")
            e(f"    add.u32 %r_prefix, %r_prefix, %r_pack{j};")
        e("    and.b32 %r_total, %r_prefix, 65535; setp.eq.u32 %p_last, %r_tid, 127;")
        e("    @%p_last st.global.u32 [%rd_NumChunks], %r_total; bar.sync 0;")

    def _opt9_cn(self):
        """Run two logical threads (t and t+128) of the 256-thread HC kernel."""
        e = self.emit
        e("    shr.u32 %r_m, %r_bx, 2; and.b32 %r_stream, %r_bx, 3;")
        e("    mad.lo.u32 %r_q, %r_bx, 512, %r_tid; mul.wide.u32 %rd_xo, %r_q, 16;")
        e("    add.u64 %rd_xp, %rd_X4, %rd_xo; mul.wide.u32 %rd_yo, %r_q, 8;")
        e("    add.u64 %rd_yp, %rd_XN, %rd_yo; mad.lo.u32 %r_wq, %r_stream, 512, %r_tid;")
        e("    mul.wide.u32 %rd_wo, %r_wq, 8; add.u64 %rd_wp, %rd_NormW, %rd_wo;")
        stripes = (0, 2, 1, 3)
        for j, stripe in enumerate(stripes):
            e(f"    ld.global.v4.f32 {_vec('f_x',4*j)}, [%rd_xp+{2048*stripe}];")
        norm, loop = self.lbl("hc_norm"), self.lbl("hc_bo")
        e(f"    setp.eq.u32 %p_skip, %r_Mode, 0; @%p_skip bra {norm};")
        e("    setp.eq.u32 %p_slots, %r_Mode, 2; selp.u32 %r_count, 9, %r_BOSK, %p_slots;")
        e(f"    setp.eq.u32 %p_empty, %r_count, 0; @%p_empty bra {norm};")
        e("    mul.wide.u32 %rd_io, %r_bx, 4; add.u64 %rd_ip, %rd_Inj, %rd_io; ld.global.ca.f32 %f_ij, [%rd_ip];")
        e("    selp.u32 %r_step, 1, %r_M, %p_slots; mul.wide.u32 %rd_stride, %r_step, 8192;")
        e("    selp.u32 %r_pitch, 4608, 512, %p_slots; mad.lo.u32 %r_off, %r_m, %r_pitch, %r_tid;")
        e("    mul.wide.u32 %rd_bo, %r_off, 16; add.u64 %rd_bp, %rd_BO, %rd_bo;")
        self._fast_zero("sum", 16)
        e(f"{loop}:")
        for j, stripe in enumerate(stripes):
            e(f"    ld.global.ca.v4.f32 {_vec('f_v',4*j)}, [%rd_bp+{2048*stripe}];")
        for i in range(16):
            e(f"    add.rn.f32 %f_sum{i}, %f_sum{i}, %f_v{i};")
        e("    add.u64 %rd_bp, %rd_bp, %rd_stride; sub.u32 %r_count, %r_count, 1;")
        e(f"    setp.ne.u32 %p_more, %r_count, 0; @%p_more bra {loop};")
        for i in range(16):
            e(f"    fma.rn.f32 %f_x{i}, %f_sum{i}, %f_ij, %f_x{i};")
        for j, stripe in enumerate(stripes):
            e(f"    st.global.v4.f32 [%rd_xp+{2048*stripe}], {_vec('f_x',4*j)};")
        e(f"{norm}:")
        e("    mad.lo.u32 %r_addr, %r_wid, 4, %r_sm; setp.eq.u32 %p_l0, %r_lane, 0;")
        for half in (0, 8):
            e(f"    mul.rn.f32 %f_ss, %f_x{half}, %f_x{half};")
            for i in range(half+1, half+8):
                e(f"    fma.rn.f32 %f_ss, %f_x{i}, %f_x{i}, %f_ss;")
            self._fast_sum("%f_ss")
            e(f"    @%p_l0 st.shared.f32 [%r_addr+{half*2}], %f_ss;")
        e("    bar.sync 0; ld.shared.f32 %f_ss, [%r_sm];")
        for i in range(1, 8):
            e(f"    ld.shared.f32 %f_t, [%r_sm+{4*i}]; add.rn.f32 %f_ss, %f_ss, %f_t;")
        e("    mul.f32 %f_ss, %f_ss, 0f3A000000; add.f32 %f_ss, %f_ss, 0f358637BD; rsqrt.approx.f32 %f_rr, %f_ss;")
        for j, stripe in enumerate(stripes):
            e(f"    ld.global.ca.v2.u32 {{%r_w0,%r_w1}}, [%rd_wp+{1024*stripe}];")
            for pair in (0, 1):
                self._fast_bf_pair(f"%r_w{pair}", "%f_w0", "%f_w1")
                for k in (0, 1):
                    i = 4*j + 2*pair + k
                    e(f"    add.rn.f32 %f_w{k}, %f_w{k}, 0f3F800000; mul.rn.f32 %f_v, %f_x{i}, %f_rr;")
                    e(f"    mul.rn.f32 %f_v, %f_v, %f_w{k}; cvt.rn.f16.f32 %h_y{k}, %f_v;")
                e(f"    mov.b32 %r_y{pair}, {{%h_y0,%h_y1}};")
            e(f"    st.global.v2.u32 [%rd_yp+{1024*stripe}], {{%r_y0,%r_y1}};")

    def _opt9_cn_barrier(self):
        # BO can alias Partials. All producers must have finished reading it
        # and published XN before even the earliest split may write a result.
        e = self.emit
        wait, ready = self.lbl("cn_wait"), self.lbl("cn_ready")
        e("    bar.sync 0; setp.ne.u32 %p_peer, %r_tid, 0;")
        e(f"    @%p_peer bra {ready};")
        e("    @%p_producer atom.acq_rel.gpu.global.add.u32 %r_prev, [%rd_cnt_cn], 1;")
        e(f"{wait}:")
        e("    ld.acquire.gpu.global.u32 %r_seen, [%rd_cnt_cn];")
        e(f"    setp.lt.u32 %p_wait, %r_seen, %r_producers; @%p_wait bra {wait};")
        # After reaching 4*M, continue counting departures in the same word.
        # Only the last observer can reset it, including on the 256-wide tail.
        e("    atom.acq_rel.gpu.global.add.u32 %r_prev, [%rd_cnt_cn], 1;")
        e(f"    add.u32 %r_last, %r_producers, {HC_CN_DOWN_GRID_X-1}; setp.eq.u32 %p_reset, %r_prev, %r_last;")
        e("    @%p_reset st.release.gpu.global.u32 [%rd_cnt_cn], 0;")
        e(f"{ready}:")
        e("    bar.sync 0;")

    def emit_hc_cn_down_fused_m16(self):
        """Cooperative launch only, grid (72,1,1), block (128,1,1).

        The grid barrier requires n_ctas <= sm_count * min_ctas_per_sm
        for this kernel. Check cooperative launch support and occupancy.
        Normal CUDA block scheduling alone does not guarantee co-residency.

        Mode/BOSK match hc_combine_norm_fused_batch (skip, split, nine slots).
        NT=32 or 33, SK=8,16 or 32. XN survives for HC up. Partials[SK,M,8*NT]
        may alias BO. Pass Out=0 for hc_up_mix_mma_sk, else Out[M,8*NT] and
        Cnt[ceil(NT/4)] get the ordered reduction. cnt_cn is a separate u32.
        """
        self._fast_begin("hc_cn_down_fused_m16", "X4 BO Inj NormW XN W S Partials Out Cnt cnt_cn",
                         "Mode BOSK M NT SK", threads=HC_CN_DOWN_BLOCK_X, smem=HC_CN_DOWN_SMEM, limit=96)
        e = self.emit
        self._fast_lanes()
        self._fast_sm()
        meet = self.lbl("cn_meet")
        e("    shl.b32 %r_producers, %r_M, 2; setp.lt.u32 %p_producer, %r_bx, %r_producers;")
        e(f"    @!%p_producer bra {meet};")
        self._opt9_cn()
        e(f"{meet}:")
        self._opt9_cn_barrier()
        # Eight CTAs per N block. The 16/32-split cases retain the engine's
        # rounding boundaries by visiting two/four independent splits per CTA.
        e("    div.u32 %r_sk, %r_bx, 9; rem.u32 %r_bx, %r_bx, 9;")
        e("    shl.b32 %r_n0, %r_bx, 2; setp.ge.u32 %p_idle, %r_n0, %r_NT; @%p_idle ret;")
        e("    add.u32 %r_nt, %r_n0, %r_wid; setp.ge.u32 %p_tail, %r_nt, %r_NT; @%p_tail mov.u32 %r_nt, 0;")
        e("    mov.u64 %rd_X, %rd_XN; mov.u32 %r_m0, 0; mov.u32 %r_rows, %r_M;")
        e("    shl.b32 %r_N, %r_NT, 3; mov.u32 %r_KT, 64; div.u32 %r_step, %r_KT, %r_SK;")
        e("    mul.wide.u32 %rd_stride, %r_M, %r_N; shl.b64 %rd_stride, %rd_stride, 2;")
        split, publish = self.lbl("cn_split"), self.lbl("cn_publish")
        e(f"{split}:")
        e("    mul.lo.u32 %r_kt, %r_sk, %r_step; add.u32 %r_end, %r_kt, %r_step;")
        self._fast_zero("acc")
        self._fast_weight_base("w8")
        self._fast_pipeline("w8")
        e(f"    @%p_tail bra {publish};")
        e("    cvt.u64.u32 %rd_split, %r_sk; mul.lo.u64 %rd_off, %rd_split, %rd_stride;")
        e("    add.u64 %rd_Y, %rd_Partials, %rd_off;")
        self.emit_mma_store_c("%rd_Y", "%r_m0", "%r_M", "%r_nt", "%r_N")
        e(f"{publish}:")
        e("    add.u32 %r_sk, %r_sk, 8; setp.lt.u32 %p_more, %r_sk, %r_SK;")
        e(f"    @%p_more bar.sync 0; @%p_more bra {split};")
        e("    setp.eq.u64 %p_only, %rd_Out, 0; @%p_only ret;")
        e("    mul.wide.u32 %rd_co, %r_bx, 4; add.u64 %rd_cnt, %rd_Cnt, %rd_co;")
        self._opt9_ticket("%rd_cnt", 8, 0)
        e("    @!%p_lastcta ret;")
        self._opt8_finish_splitk()
        e("    bar.sync 0; @%p_leader st.release.gpu.global.u32 [%rd_cnt], 0; ret;")
        self.end_kernel()
