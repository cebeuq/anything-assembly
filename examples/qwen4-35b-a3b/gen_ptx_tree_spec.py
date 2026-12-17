"""SM86 tree speculative decoding kernels for PTXBuilder. Keep this mixin independent of its driver.

One verify batch holds a whole draft tree instead of one draft chain. Node 0 is the verified anchor token. Every other
node m has a parent with a smaller index. Each kernel gives node m the result that the existing batch kernel gives it
when the root-to-m path is run alone as a chain, bit for bit.

Tree metadata is a set of flat u32[16] arrays, all written by df_lattice_build_m16 in DFS preorder:
  toks, parent (root: NONE), depth (root: 0), anc_mask (bit k set: node k is on the root-to-m path, m included),
  save_slot / load_slot (GDN snapshot slot 0..3, or NONE).
Slots out_m..15 are padded (anchor token, parent 0, depth 1, anc_mask 1), so a fixed M=16 launch never reads garbage.
Never accept a node with index >= out_m.

Host contract:
  * p_GvnScratch must survive from verify to commit. Do not alias a buffer that later layers overwrite.
  * The KV cache needs room for pos0 + M positions, because node m is stored at pos0 + m until compaction.
  * WinPath is the accepted root-to-leaf path: WinPath[0] = 0, strictly increasing.
"""

TREE_MAX_M = 16
TREE_MAX_BRANCH = 4
TREE_MAX_DEPTH = 7

NONE = "0xFFFFFFFF"
VOCAB = 248320
EOS_IDS = (248044, 248046)

# Children kept per expansion. The frontier is 64 entries (2 per lane) and can never overflow, so nothing is evicted.
TOPK_ROOT = 4
TOPK_DEEP = 3
FRONTIER = 64
assert TOPK_ROOT + (TREE_MAX_M - 2) * TOPK_DEEP <= FRONTIER
assert VOCAB <= 1 << 18


def _entry(name, params, block):
    rows = ",\n".join(f"    .param .{ty} {p}" for ty, p in params)
    return [f".visible .entry {name}(", rows, ")", f".reqntid {block}, 1, 1", "{"]


def _u64(*names):
    return [("u64", n) for n in names]


def _load_params(b, pairs):
    for reg, p in pairs:
        ty = "u64" if reg.startswith("%rd_") else "u32"
        b.emit(f"    ld.param.{ty} {reg}, [{p}];")


def _warp_sum(b, reg):
    for off in (16, 8, 4, 2, 1):
        b.emit(f"    shfl.sync.bfly.b32 %f_sh, {reg}, {off}, 31, 0xffffffff; add.f32 {reg}, {reg}, %f_sh;")


def _cta_sum(b, reg, warps, close=True):
    """Sum over the whole block through smem[0..4*warps-1], in the same order as the batch kernels."""
    _warp_sum(b, reg)
    skip = b.lbl("ts_w")
    b.emit(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {skip};")
    b.emit(f"    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm], {reg};")
    b.emit(f"{skip}:")
    b.emit(f"    bar.sync 0; mov.u64 %rd_sm, smem; ld.shared.f32 {reg}, [%rd_sm];")
    for w in range(1, warps):
        b.emit(f"    ld.shared.f32 %f_t, [%rd_sm+{w*4}]; add.f32 {reg}, {reg}, %f_t;")
    if close:
        b.emit("    bar.sync 0;")


def _bf16_pair(b, lo, hi, word, tmp="%r_bf"):
    b.emit(f"    shl.b32 {tmp}, {word}, 16; mov.b32 {lo}, {tmp}; and.b32 {tmp}, {word}, 0xFFFF0000; mov.b32 {hi}, {tmp};")


def _load_parent_pack(b, rd_parent):
    """%rd_pk = Parent[1..15] as 4-bit fields, so an ancestor walk needs no memory access."""
    for m in range(1, TREE_MAX_M):
        b.emit(f"    ld.global.ca.u32 %r_pv{m}, [{rd_parent}+{m*4}];")
    b.emit("    mov.b64 %rd_pk, 0;")
    for m in range(1, TREE_MAX_M):
        b.emit(f"    and.b32 %r_pv{m}, %r_pv{m}, 15; cvt.u64.u32 %rd_pv, %r_pv{m}; shl.b64 %rd_pv, %rd_pv, {m*4}; or.b64 %rd_pk, %rd_pk, %rd_pv;")


def _step_up(b, cur):
    """One token back: Parent[cur] for cur >= 1, else cur - 1. So -k is the k-th committed token before the root."""
    b.emit(f"    shl.b32 %r_psh, {cur}, 2; shr.u64 %rd_psh, %rd_pk, %r_psh; cvt.u32.u64 %r_pnx, %rd_psh; and.b32 %r_pnx, %r_pnx, 15;")
    b.emit(f"    sub.s32 %r_phx, {cur}, 1; setp.gt.s32 %p_pin, {cur}, 0; selp.b32 {cur}, %r_pnx, %r_phx, %p_pin;")


def _take_better(b, f_dst, k_dst, f_src, k_src):
    """Keep the higher probability. Ties go to the lower key."""
    b.emit(f"    setp.gt.f32 %p_gt, {f_src}, {f_dst}; setp.eq.f32 %p_eq, {f_src}, {f_dst};")
    b.emit(f"    setp.lt.and.u32 %p_eq, {k_src}, {k_dst}, %p_eq; or.pred %p_sw, %p_gt, %p_eq;")
    b.emit(f"    selp.f32 {f_dst}, {f_src}, {f_dst}, %p_sw; selp.b32 {k_dst}, {k_src}, {k_dst}, %p_sw;")


def _nibble(b, dst, shift):
    b.emit(f"    shr.u64 %rd_nb, %rd_cc, {shift}; cvt.u32.u64 {dst}, %rd_nb; and.b32 {dst}, {dst}, 15;")


class TreeSpecMixin:
    def emit_all_tree_spec(self):
        self.emit_df_sel_proj_hp()
        self.emit_df_lattice_build_m16()
        self.emit_ple_ngram_lookup_tree()
        self.emit_ple_gate_conv_tree()
        self.emit_gdn_pre_tree()
        self.emit_gdn_conv_commit_path()
        self.emit_gdn_delta_recur_tree(state_bf16=True, max_slots=4)
        self.emit_gdn_delta_recur_tree(state_bf16=False, max_slots=4)
        self.emit_gdn_delta_recur_tree(state_bf16=True, max_slots=2)
        self.emit_gdn_delta_recur_tree(state_bf16=False, max_slots=2)
        self.emit_gdn_delta_recur_tree(state_bf16=True, max_slots=0)
        self.emit_gdn_delta_recur_tree(state_bf16=False, max_slots=0)
        self.emit_qsa_norm_rope_kv_tree()
        self.emit_qsa_flash_causal_tree()
        self.emit_qsa_kv_compact_path()

    def emit_df_sel_proj_hp(self):
        """Grid (32). hp[s, r] = sum_k sel_proj[r, k] * hid[s, k]. One row per warp, summed as in df_candidate_select."""
        self.begin_kernel(_entry("df_sel_proj_hp", _u64("p_hid_f16", "p_sel_proj", "p_hp_out"), 256), smem_bytes=28672)
        e = self.emit
        _load_params(self, (("%rd_hid", "p_hid_f16"), ("%rd_proj", "p_sel_proj"), ("%rd_out", "p_hp_out")))
        e("    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_wid, %r_tid, 5; mov.u32 %r_cta, %ctaid.x;")
        e("    mul.wide.u32 %rd_o, %r_tid, 16; add.u64 %rd_a, %rd_hid, %rd_o; mov.u64 %rd_sm, smem; add.u64 %rd_xh, %rd_sm, %rd_o;")
        for s in range(7):
            e(f"    ld.global.ca.v4.u32 {{%r_x0,%r_x1,%r_x2,%r_x3}}, [%rd_a+{s*4096}]; st.shared.v4.u32 [%rd_xh+{s*4096}], {{%r_x0,%r_x1,%r_x2,%r_x3}};")
        e("    mad.lo.u32 %r_row, %r_cta, 8, %r_wid; mul.wide.u32 %rd_o, %r_row, 4096; add.u64 %rd_p, %rd_proj, %rd_o;")
        e("    mul.wide.u32 %rd_o, %r_lane, 16; add.u64 %rd_p, %rd_p, %rd_o; add.u64 %rd_xh, %rd_sm, %rd_o;")
        for j in range(8):
            e(f"    ld.global.ca.v4.u32 {{%r_w{j}_0,%r_w{j}_1,%r_w{j}_2,%r_w{j}_3}}, [%rd_p+{j*512}];")
        for s in range(7):
            e(f"    mov.f32 %f_hp{s}, 0f00000000;")
        e("    bar.sync 0;")
        for j in range(8):
            for k in range(4):
                _bf16_pair(self, f"%f_w{2*k}", f"%f_w{2*k+1}", f"%r_w{j}_{k}")
            for s in range(7):
                e(f"    ld.shared.v4.u32 {{%r_x0,%r_x1,%r_x2,%r_x3}}, [%rd_xh+{s*4096 + j*512}];")
                for k in range(4):
                    e(f"    mov.b32 {{%h_0,%h_1}}, %r_x{k}; cvt.f32.f16 %f_h0, %h_0; cvt.f32.f16 %f_h1, %h_1;")
                    e(f"    fma.rn.f32 %f_hp{s}, %f_h0, %f_w{2*k}, %f_hp{s}; fma.rn.f32 %f_hp{s}, %f_h1, %f_w{2*k+1}, %f_hp{s};")
        for s in range(7):
            _warp_sum(self, f"%f_hp{s}")
        done = self.lbl("sp_d")
        e(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {done};")
        e("    mul.wide.u32 %rd_o, %r_row, 4; add.u64 %rd_a, %rd_out, %rd_o;")
        for s in range(7):
            e(f"    st.global.f32 [%rd_a+{s*1024}], %f_hp{s};")
        e(f"{done}:")
        e("    ret;")
        self.end_kernel()

    def emit_df_lattice_build_m16(self):
        """Grid (1). Best-first tree over cumulative draft probability, then DFS preorder renumbering.

        Thread r owns codebook rank r for the dot products. All other state is small, so every warp keeps its own full
        copy in registers: lane i holds tree node i and frontier entries i and i + 32. Thread 0 broadcasts each popped
        entry through smem before any branch, so all 256 threads meet the same bar.sync sequence.

        All 16 candidates are scored together at every slot. One expansion costs one memory round trip, and
        max_branches = 0 gives exactly the chain of df_candidate_select.
        """
        PART, CTRL, CIDS, CVAL = 0, 512, 528, 976
        LOG2E = "0f3FB8AA3B"
        self.begin_kernel(_entry("df_lattice_build_m16", _u64(
            "p_hp", "p_sel_pred", "p_sel_succ", "p_cand_vals", "p_cand_ids", "p_anchor_ptr",
            "p_tree_toks", "p_tree_parent", "p_tree_depth", "p_tree_ancmask", "p_tree_save_slot", "p_tree_load_slot",
            "p_spine_out", "p_out_m") + [("u32", "p_m_max"), ("u32", "p_max_branches"), ("f32", "p_c_base"), ("f32", "p_c_tok")], 256), smem_bytes=1424)
        e = self.emit
        loop, expand, no_expand, done, ret = (self.lbl(p) for p in ("lt_l", "lt_x", "lt_n", "lt_d", "lt_r"))
        _load_params(self, (("%rd_hp", "p_hp"), ("%rd_pred", "p_sel_pred"), ("%rd_succ", "p_sel_succ"),
                            ("%rd_cv", "p_cand_vals"), ("%rd_ci", "p_cand_ids"), ("%rd_anc", "p_anchor_ptr"),
                            ("%r_mmax", "p_m_max"), ("%r_mbr", "p_max_branches")))
        e(f"    ld.param.f32 %f_cb, [p_c_base]; ld.param.f32 %f_ct, [p_c_tok];")
        e(f"    max.u32 %r_mmax, %r_mmax, 1; min.u32 %r_mmax, %r_mmax, {TREE_MAX_M}; min.u32 %r_mbr, %r_mbr, {TREE_MAX_BRANCH};")
        e("    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_wid, %r_tid, 5; add.u32 %r_lane2, %r_lane, 32;")
        e("    setp.eq.u32 %p_t0, %r_tid, 0; and.b32 %r_t, %r_lane, 1; setp.eq.u32 %p_even, %r_t, 0;")
        for off in (16, 8, 4, 2):
            e(f"    and.b32 %r_t, %r_lane, {off}; setp.ne.u32 %p_hi{off}, %r_t, 0;")
        e("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_t4, %r_tid, 4; mul.wide.u32 %rd_t2, %r_tid, 2; add.u64 %rd_a, %rd_hp, %rd_t4;")
        for s in range(7):
            e(f"    ld.global.f32 %f_hp{s}, [%rd_a+{s*1024}];")
        # Per-lane addresses: partial sums are [cand][warp], lane pair 2c/2c+1 produces candidate c, lane & 15 consumes it.
        e("    mul.wide.u32 %rd_o, %r_lane, 16; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_pw, %rd_sm, %rd_o; add.u64 %rd_pw, %rd_pw, %rd_wo;")
        e("    and.b32 %r_c, %r_lane, 15; mul.wide.u32 %rd_o, %r_c, 32; add.u64 %rd_pr, %rd_sm, %rd_o; mul.wide.u32 %rd_c4, %r_c, 4;")

        stage = self.lbl("lt_s")
        e(f"    setp.ge.u32 %p_x, %r_tid, 112; @%p_x bra {stage};")
        e("    add.u64 %rd_a, %rd_ci, %rd_t4; ld.global.u32 %r_t, [%rd_a]; add.u64 %rd_a, %rd_cv, %rd_t4; ld.global.f32 %f_t, [%rd_a];")
        e(f"    add.u64 %rd_a, %rd_sm, %rd_t4; st.shared.u32 [%rd_a+{CIDS}], %r_t; st.shared.f32 [%rd_a+{CVAL}], %f_t;")
        e("    @%p_t0 ld.global.u32 %r_t, [%rd_anc];")
        e(f"    @%p_t0 st.shared.u32 [%rd_sm+{CTRL}], %r_t;")
        e(f"{stage}:")
        e(f"    bar.sync 0; ld.shared.u32 %r_anc, [%rd_sm+{CTRL}];")

        for i in (0, 1):
            e(f"    mov.f32 %f_e{i}, 0fBF800000; mov.u32 %r_k{i}, {NONE}; mov.u32 %r_rk{i}, 0;")
        e("    mov.u32 %r_cnt, 1; mov.u32 %r_nbr, 0; mov.b64 %rd_cc, 0; mov.b64 %rd_one, 1; mov.u32 %r_fe, 0;")
        e("    mov.f32 %f_esum, 0f3F800000; add.f32 %f_cost, %f_cb, %f_ct;")
        e(f"    mov.u32 %r_nt, %r_anc; mov.u32 %r_np, {NONE}; mov.u32 %r_nd, 0;")
        e("    setp.eq.u32 %p_x, %r_lane, 0; selp.b32 %r_na, 1, 0, %p_x;")
        e("    mov.u32 %r_xi, 0; mov.u32 %r_xt, %r_anc; mov.u32 %r_xs, 0; mov.f32 %f_xp, 0f3F800000;")
        e(f"    setp.ne.u32 %p_do, %r_anc, {EOS_IDS[0]}; setp.ne.and.u32 %p_do, %r_anc, {EOS_IDS[1]}, %p_do;")
        e(f"    setp.lt.and.u32 %p_do, %r_anc, {VOCAB}, %p_do; setp.gt.and.u32 %p_do, %r_mmax, 1, %p_do;")
        e(f"    bra {expand};")

        # ---- Pop the best admissible frontier entry. Key = slot:3 | tok:18 | entry:6 | parent:4, so ties order by slot, tok.
        e(f"{loop}:")
        e(f"    setp.ge.u32 %p_x, %r_cnt, %r_mmax; @%p_x bra {done};")
        for i in (0, 1):
            e(f"    and.b32 %r_par, %r_k{i}, 15; shl.b32 %r_psh, %r_par, 2;")
            _nibble(self, "%r_cn", "%r_psh")
            # Siblings leave in rank order, which fixes the order when two of them round to the same probability.
            e(f"    setp.ge.f32 %p_a, %f_e{i}, 0f00000000; setp.le.and.u32 %p_a, %r_rk{i}, %r_cn, %p_a;")
            e("    setp.ne.u32 %p_b, %r_cn, 1; setp.lt.or.u32 %p_b, %r_nbr, %r_mbr, %p_b; and.pred %p_a, %p_a, %p_b;")
            e(f"    selp.f32 %f_c{i}, %f_e{i}, 0fBF800000, %p_a; selp.b32 %r_c{i}, %r_k{i}, {NONE}, %p_a;")
        _take_better(self, "%f_c0", "%r_c0", "%f_c1", "%r_c1")
        for off in (16, 8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_c1, %f_c0, {off}, 31, 0xffffffff; shfl.sync.bfly.b32 %r_c1, %r_c0, {off}, 31, 0xffffffff;")
            _take_better(self, "%f_c0", "%r_c0", "%f_c1", "%r_c1")
        e(f"    @%p_t0 st.shared.f32 [%rd_sm+{CTRL}], %f_c0;")
        e(f"    @%p_t0 st.shared.u32 [%rd_sm+{CTRL+4}], %r_c0;")
        e(f"    bar.sync 0; ld.shared.f32 %f_xp, [%rd_sm+{CTRL}]; ld.shared.u32 %r_key, [%rd_sm+{CTRL+4}];")
        e(f"    setp.ge.f32 %p_x, %f_xp, 0f00000000; @!%p_x bra {done};")
        # Exact optimal best-first stopping: keep node iff p_m * C_m > E_m * c_tok (always keep M>=2; c_tok<=0 disables).
        e("    mul.f32 %f_lhs, %f_xp, %f_cost; mul.f32 %f_rhs, %f_esum, %f_ct;")
        e("    setp.gt.f32 %p_kp, %f_lhs, %f_rhs; setp.eq.or.u32 %p_kp, %r_cnt, 1, %p_kp;")
        e(f"    setp.le.or.f32 %p_kp, %f_ct, 0f00000000, %p_kp; @!%p_kp bra {done};")
        e("    add.f32 %f_esum, %f_esum, %f_xp; add.f32 %f_cost, %f_cost, %f_ct;")

        e("    shr.u32 %r_id, %r_key, 4; and.b32 %r_id, %r_id, 63; and.b32 %r_par, %r_key, 15;")
        e("    shr.u32 %r_xt, %r_key, 10; and.b32 %r_xt, %r_xt, 0x3FFFF; shr.u32 %r_xs, %r_key, 28; add.u32 %r_xs, %r_xs, 1;")
        e("    setp.eq.u32 %p_x, %r_id, %r_lane; selp.f32 %f_e0, 0fBF800000, %f_e0, %p_x;")
        e("    setp.eq.u32 %p_x, %r_id, %r_lane2; selp.f32 %f_e1, 0fBF800000, %f_e1, %p_x;")
        e("    shl.b32 %r_psh, %r_par, 2;")
        _nibble(self, "%r_cn", "%r_psh")
        e("    setp.eq.u32 %p_x, %r_cn, 1; selp.b32 %r_t, 1, 0, %p_x; add.u32 %r_nbr, %r_nbr, %r_t;")
        e("    shl.b64 %rd_o, %rd_one, %r_psh; add.u64 %rd_cc, %rd_cc, %rd_o;")
        e("    mov.u32 %r_xi, %r_cnt; add.u32 %r_cnt, %r_cnt, 1;")
        e("    shfl.sync.idx.b32 %r_pa, %r_na, %r_par, 31, 0xffffffff; mov.u32 %r_one, 1; shl.b32 %r_t, %r_one, %r_xi; or.b32 %r_pa, %r_pa, %r_t;")
        e("    setp.eq.u32 %p_x, %r_lane, %r_xi; selp.b32 %r_nt, %r_xt, %r_nt, %p_x; selp.b32 %r_np, %r_par, %r_np, %p_x;")
        e("    selp.b32 %r_nd, %r_xs, %r_nd, %p_x; selp.b32 %r_na, %r_pa, %r_na, %p_x;")
        e(f"    setp.ne.u32 %p_do, %r_xt, {EOS_IDS[0]}; setp.ne.and.u32 %p_do, %r_xt, {EOS_IDS[1]}, %p_do;")
        e(f"    setp.lt.and.u32 %p_do, %r_xs, {TREE_MAX_DEPTH}, %p_do; setp.lt.and.u32 %p_do, %r_cnt, %r_mmax, %p_do;")

        # ---- Expand node xi (token xt) at slot xs: score[c] = cand_vals[xs, c] + sum_r pred[xt, r] * hp[xs, r] * succ[cid, r].
        e(f"{expand}:")
        e(f"    @!%p_do bra {no_expand};")
        e("    mul.wide.u32 %rd_o, %r_xt, 512; add.u64 %rd_a, %rd_pred, %rd_o; add.u64 %rd_a, %rd_a, %rd_t2; ld.global.ca.u16 %r_bf, [%rd_a];")
        e("    mul.wide.u32 %rd_o, %r_xs, 64; add.u64 %rd_cs, %rd_sm, %rd_o; add.u64 %rd_su, %rd_succ, %rd_t2;")
        for q in range(4):
            e(f"    ld.shared.v4.u32 {{%r_i{4*q},%r_i{4*q+1},%r_i{4*q+2},%r_i{4*q+3}}}, [%rd_cs+{CIDS + q*16}];")
        for c in range(16):
            e(f"    setp.lt.u32 %p_x, %r_i{c}, {VOCAB}; selp.b32 %r_t, %r_i{c}, 0, %p_x; mul.wide.u32 %rd_o, %r_t, 512; add.u64 %rd_a, %rd_su, %rd_o; ld.global.ca.u16 %r_su{c}, [%rd_a];")
        e("    mov.f32 %f_h, %f_hp0;")
        for s in range(1, 7):
            e(f"    setp.eq.u32 %p_x, %r_xs, {s}; selp.f32 %f_h, %f_hp{s}, %f_h, %p_x;")
        e("    shl.b32 %r_bf, %r_bf, 16; mov.b32 %f_pr, %r_bf; mul.f32 %f_ctx, %f_pr, %f_h;")
        for c in range(16):
            e(f"    shl.b32 %r_bf, %r_su{c}, 16; mov.b32 %f_t, %r_bf; mul.f32 %f_d{c}, %f_ctx, %f_t;")
        # Recursive halving: the butterfly sum tree for 16 values in 16 shuffles instead of 80. Candidate = lane >> 1.
        for off, n in ((16, 8), (8, 4), (4, 2), (2, 1)):
            for i in range(n):
                e(f"    selp.f32 %f_sd, %f_d{i}, %f_d{i+n}, %p_hi{off}; selp.f32 %f_d{i}, %f_d{i+n}, %f_d{i}, %p_hi{off};")
                e(f"    shfl.sync.bfly.b32 %f_sh, %f_sd, {off}, 31, 0xffffffff; add.f32 %f_d{i}, %f_d{i}, %f_sh;")
        e("    shfl.sync.bfly.b32 %f_sh, %f_d0, 1, 31, 0xffffffff; add.f32 %f_d0, %f_d0, %f_sh;")
        e(f"    @%p_even st.shared.f32 [%rd_pw+{PART}], %f_d0;")
        e(f"    bar.sync 0; ld.shared.v4.f32 {{%f_d0,%f_d1,%f_d2,%f_d3}}, [%rd_pr+{PART}]; ld.shared.v4.f32 {{%f_d4,%f_d5,%f_d6,%f_d7}}, [%rd_pr+{PART+16}];")
        for w in range(1, 8):
            e(f"    add.f32 %f_d0, %f_d0, %f_d{w};")
        e(f"    add.u64 %rd_a, %rd_cs, %rd_c4; ld.shared.f32 %f_ul, [%rd_a+{CVAL}]; ld.shared.u32 %r_cid, [%rd_a+{CIDS}];")
        e(f"    add.f32 %f_sc, %f_ul, %f_d0; setp.lt.u32 %p_val, %r_cid, {VOCAB}; selp.f32 %f_sc, %f_sc, 0fFF800000, %p_val;")
        # Softmax over the 16 candidates (lanes 16..31 mirror lanes 0..15).
        e("    mov.f32 %f_mx, %f_sc; mov.u32 %r_rank, 0;")
        for off in (8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_sh, %f_mx, {off}, 31, 0xffffffff; max.f32 %f_mx, %f_mx, %f_sh;")
        e(f"    sub.f32 %f_ex, %f_sc, %f_mx; mul.f32 %f_ex, %f_ex, {LOG2E}; ex2.approx.ftz.f32 %f_ex, %f_ex; mov.f32 %f_sum, %f_ex;")
        for off in (8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_sh, %f_sum, {off}, 31, 0xffffffff; add.f32 %f_sum, %f_sum, %f_sh;")
        e("    rcp.approx.ftz.f32 %f_sum, %f_sum; mul.f32 %f_ex, %f_ex, %f_sum; mul.f32 %f_ex, %f_xp, %f_ex;")
        for x in range(1, 16):
            e(f"    shfl.sync.bfly.b32 %f_sh, %f_sc, {x}, 31, 0xffffffff; shfl.sync.bfly.b32 %r_sh, %r_cid, {x}, 31, 0xffffffff;")
            e("    setp.gt.f32 %p_gt, %f_sh, %f_sc; setp.eq.f32 %p_eq, %f_sh, %f_sc; setp.lt.and.u32 %p_eq, %r_sh, %r_cid, %p_eq; or.pred %p_sw, %p_gt, %p_eq;")
            e("    selp.b32 %r_t, 1, 0, %p_sw; add.u32 %r_rank, %r_rank, %r_t;")
        e("    setp.lt.and.u32 %p_val, %r_lane, 16, %p_val; setp.eq.u32 %p_rt, %r_xi, 0;")
        for k in range(TOPK_ROOT):
            e(f"    setp.eq.and.u32 %p_x, %r_rank, {k}, %p_val; vote.sync.ballot.b32 %r_bal, %p_x, 0xffffffff; setp.ne.u32 %p_a, %r_bal, 0;")
            if k >= TOPK_DEEP:
                e("    and.pred %p_a, %p_a, %p_rt;")
            e("    brev.b32 %r_bal, %r_bal; clz.b32 %r_src, %r_bal; and.b32 %r_src, %r_src, 31;")
            e("    shfl.sync.idx.b32 %f_sh, %f_ex, %r_src, 31, 0xffffffff; shfl.sync.idx.b32 %r_sh, %r_cid, %r_src, 31, 0xffffffff;")
            e(f"    add.u32 %r_id, %r_fe, {k}; shl.b32 %r_key, %r_xs, 28; shl.b32 %r_t, %r_sh, 10; or.b32 %r_key, %r_key, %r_t;")
            e("    shl.b32 %r_t, %r_id, 4; or.b32 %r_key, %r_key, %r_t; or.b32 %r_key, %r_key, %r_xi;")
            for i, lane in ((0, "%r_lane"), (1, "%r_lane2")):
                e(f"    setp.eq.and.u32 %p_x, %r_id, {lane}, %p_a; selp.f32 %f_e{i}, %f_sh, %f_e{i}, %p_x;")
                e(f"    selp.b32 %r_k{i}, %r_key, %r_k{i}, %p_x; selp.b32 %r_rk{i}, {k}, %r_rk{i}, %p_x;")
        e(f"    selp.b32 %r_t, {TOPK_ROOT}, {TOPK_DEEP}, %p_rt; add.u32 %r_fe, %r_fe, %r_t; bra {loop};")
        e(f"{no_expand}:")
        e(f"    bar.sync 0; bra {loop};")  # thread 0 may overwrite CTRL only after everyone has read it

        # ---- DFS preorder. Append order is also sibling order, so two ancestor masks decide which node comes first.
        e(f"{done}:")
        e(f"    setp.ne.u32 %p_x, %r_wid, 0; @%p_x bra {ret};")
        e("    mov.u32 %r_pos, 0; not.b32 %r_nai, %r_na; mov.u32 %r_one, 1;")
        for x in range(1, 16):
            e(f"    shfl.sync.bfly.b32 %r_aj, %r_na, {x}, 31, 0xffffffff; not.b32 %r_naj, %r_aj; and.b32 %r_oj, %r_aj, %r_nai; and.b32 %r_oi, %r_na, %r_naj;")
            e("    or.b32 %r_xd, %r_oi, %r_oj; neg.s32 %r_t, %r_xd; and.b32 %r_xd, %r_xd, %r_t; and.b32 %r_xd, %r_xd, %r_aj;")
            e("    setp.ne.u32 %p_a, %r_xd, 0; setp.ne.and.u32 %p_a, %r_oi, 0, %p_a; setp.eq.or.u32 %p_a, %r_oj, 0, %p_a; setp.ne.and.u32 %p_a, %r_aj, 0, %p_a;")
            e("    selp.b32 %r_t, 1, 0, %p_a; add.u32 %r_pos, %r_pos, %r_t;")
        e("    setp.lt.u32 %p_val, %r_lane, %r_cnt; selp.b32 %r_pos, %r_pos, %r_lane, %p_val;")
        e("    shl.b32 %r_psh, %r_lane, 2;")
        _nibble(self, "%r_cn", "%r_psh")
        e("    setp.ge.u32 %p_br, %r_cn, 2; selp.b32 %r_t, 256, 0, %p_br; or.b32 %r_pb, %r_pos, %r_t;")
        e("    shl.b32 %r_am, %r_one, %r_pos; mov.u32 %r_sv, 0;")
        for x in range(1, 16):
            e(f"    shfl.sync.bfly.b32 %r_sh, %r_pb, {x}, 31, 0xffffffff; and.b32 %r_pj, %r_sh, 31; xor.b32 %r_j, %r_lane, {x};")
            e("    shr.u32 %r_t, %r_na, %r_j; and.b32 %r_t, %r_t, 1; shl.b32 %r_t, %r_t, %r_pj; or.b32 %r_am, %r_am, %r_t;")
            e("    setp.ge.u32 %p_a, %r_sh, 256; setp.lt.and.u32 %p_a, %r_pj, %r_pos, %p_a; selp.b32 %r_t, 1, 0, %p_a; add.u32 %r_sv, %r_sv, %r_t;")
        e(f"    selp.b32 %r_sv, %r_sv, {NONE}, %p_br;")
        e("    and.b32 %r_src, %r_np, 31; shfl.sync.idx.b32 %r_pp, %r_pos, %r_src, 31, 0xffffffff; shfl.sync.idx.b32 %r_ps, %r_sv, %r_src, 31, 0xffffffff;")
        e("    setp.ne.u32 %p_nr, %r_lane, 0; add.u32 %r_t, %r_pp, 1; setp.ne.and.u32 %p_x, %r_t, %r_pos, %p_nr;")
        e(f"    selp.b32 %r_ls, %r_ps, {NONE}, %p_x; selp.b32 %r_pp, %r_pp, {NONE}, %p_nr;")
        # The first-child chain is the set of nodes whose preorder index equals their depth.
        e("    setp.eq.and.u32 %p_sp, %r_pos, %r_nd, %p_val; vote.sync.ballot.b32 %r_bal, %p_sp, 0xffffffff; popc.b32 %r_len, %r_bal; sub.u32 %r_len, %r_len, 1;")
        e("    ld.param.u64 %rd_o, [p_spine_out]; setp.ne.and.u32 %p_sp, %r_nd, 0, %p_sp; mul.wide.u32 %rd_a, %r_nd, 4; add.u64 %rd_a, %rd_a, %rd_o;")
        e("    @%p_sp st.global.u32 [%rd_a+-4], %r_nt;")
        e("    setp.lt.u32 %p_x, %r_lane, 7; setp.ge.and.u32 %p_x, %r_lane, %r_len, %p_x; mul.wide.u32 %rd_a, %r_lane, 4; add.u64 %rd_a, %rd_a, %rd_o;")
        e("    @%p_x st.global.u32 [%rd_a], 0;")
        e("    ld.param.u64 %rd_o, [p_out_m];")
        e("    @%p_t0 st.global.u32 [%rd_o], %r_cnt;")
        e(f"    setp.ge.u32 %p_x, %r_lane, {TREE_MAX_M}; @%p_x bra {ret};")
        for reg, pad in (("%r_nt", "%r_anc"), ("%r_pp", "0"), ("%r_nd", "1"), ("%r_am", "1"), ("%r_sv", NONE), ("%r_ls", NONE)):
            e(f"    selp.b32 {reg}, {reg}, {pad}, %p_val;")
        e("    mul.wide.u32 %rd_po, %r_pos, 4;")
        for reg, p in (("%r_nt", "p_tree_toks"), ("%r_pp", "p_tree_parent"), ("%r_nd", "p_tree_depth"),
                       ("%r_am", "p_tree_ancmask"), ("%r_sv", "p_tree_save_slot"), ("%r_ls", "p_tree_load_slot")):
            e(f"    ld.param.u64 %rd_o, [{p}]; add.u64 %rd_a, %rd_o, %rd_po; st.global.u32 [%rd_a], {reg};")
        e(f"{ret}:")
        e("    ret;")
        self.end_kernel()

    def emit_ple_ngram_lookup_tree(self):
        """Grid (16, M). ple_ngram_lookup_batch with the two previous tokens taken from the parent path."""
        self.begin_kernel(_entry("ple_ngram_lookup_tree", _u64("p_ShardPtrs", "p_Toks", "p_Hist", "p_Mult", "p_Sizes", "p_Offs") + [
            ("f32", "p_Scale"), ("u32", "p_Eos"), ("u64", "p_OutF16"), ("u64", "p_Parent")], 128))
        e = self.emit
        _load_params(self, (("%rd_SP", "p_ShardPtrs"), ("%rd_Tok", "p_Toks"), ("%rd_Hist", "p_Hist"), ("%rd_Mult", "p_Mult"),
                            ("%rd_Sz", "p_Sizes"), ("%rd_Off", "p_Offs"), ("%r_eos", "p_Eos"), ("%rd_Out", "p_OutF16"), ("%rd_Par", "p_Parent")))
        e("    ld.param.f32 %f_sc, [p_Scale];")
        e("    mov.u32 %r_h, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        e("    mul.wide.u32 %rd_m4, %r_m, 4; add.u64 %rd_p, %rd_Tok, %rd_m4; ld.global.u32 %r_t0, [%rd_p];")
        e("    ld.global.u32 %r_h0, [%rd_Hist]; ld.global.u32 %r_h1, [%rd_Hist+4];")
        e("    mov.u32 %r_t1, %r_h1; mov.u32 %r_t2, %r_h0;")
        known = self.lbl("tk")
        e(f"    add.u64 %rd_p, %rd_Par, %rd_m4; ld.global.u32 %r_p1, [%rd_p]; setp.eq.u32 %p_m0, %r_p1, {NONE}; @%p_m0 bra {known};")
        e("    mul.wide.u32 %rd_m4, %r_p1, 4; add.u64 %rd_p, %rd_Tok, %rd_m4; ld.global.u32 %r_t1, [%rd_p]; mov.u32 %r_t2, %r_h1;")
        e(f"    add.u64 %rd_p, %rd_Par, %rd_m4; ld.global.u32 %r_p2, [%rd_p]; setp.eq.u32 %p_m1, %r_p2, {NONE}; @%p_m1 bra {known};")
        e("    mul.wide.u32 %rd_m4, %r_p2, 4; add.u64 %rd_p, %rd_Tok, %rd_m4; ld.global.u32 %r_t2, [%rd_p];")
        e(f"{known}:")
        # From here on identical to ple_ngram_lookup_batch.
        e("    setp.eq.u32 %p_e1, %r_t1, %r_eos;")
        e("    selp.u32 %r_t1, %r_eos, %r_t1, %p_e1; selp.u32 %r_t2, %r_eos, %r_t2, %p_e1;")
        e("    cvt.s64.s32 %rd_t0, %r_t0; cvt.s64.s32 %rd_t1, %r_t1; cvt.s64.s32 %rd_t2, %r_t2;")
        e("    ld.global.ca.u64 %rd_m0, [%rd_Mult]; ld.global.ca.u64 %rd_m1, [%rd_Mult+8]; ld.global.ca.u64 %rd_m2, [%rd_Mult+16];")
        e("    mul.lo.s64 %rd_a, %rd_t0, %rd_m0; mul.lo.s64 %rd_b, %rd_t1, %rd_m1; xor.b64 %rd_m2v, %rd_a, %rd_b;")
        e("    mul.lo.s64 %rd_c, %rd_t2, %rd_m2; xor.b64 %rd_m3v, %rd_m2v, %rd_c;")
        e("    setp.lt.u32 %p_bi, %r_h, 8; selp.b64 %rd_hs, %rd_m2v, %rd_m3v, %p_bi;")
        e("    mul.wide.u32 %rd_ho, %r_h, 8; add.u64 %rd_szp, %rd_Sz, %rd_ho; ld.global.ca.s64 %rd_sz, [%rd_szp];")
        e("    add.u64 %rd_ofp, %rd_Off, %rd_ho; ld.global.ca.s64 %rd_of, [%rd_ofp];")
        e("    rem.s64 %rd_rem, %rd_hs, %rd_sz; setp.lt.s64 %p_neg, %rd_rem, 0; add.s64 %rd_rem2, %rd_rem, %rd_sz;")
        e("    selp.b64 %rd_rem, %rd_rem2, %rd_rem, %p_neg; add.u64 %rd_id, %rd_rem, %rd_of;")
        e("    div.u64 %rd_sh, %rd_id, 1250028; rem.u64 %rd_rw, %rd_id, 1250028;")
        e("    shl.b64 %rd_sho, %rd_sh, 3; add.u64 %rd_spp, %rd_SP, %rd_sho; ld.global.ca.u64 %rd_base, [%rd_spp];")
        e("    shl.b64 %rd_ro, %rd_rw, 7; cvt.u64.u32 %rd_t, %r_tid; add.u64 %rd_p, %rd_base, %rd_ro; add.u64 %rd_p, %rd_p, %rd_t;")
        e("    ld.global.u8 %r_b, [%rd_p];")
        e("    and.b32 %r_sg, %r_b, 128; shl.b32 %r_sg, %r_sg, 8; and.b32 %r_em, %r_b, 127; shl.b32 %r_em, %r_em, 7; or.b32 %r_h16, %r_sg, %r_em;")
        e("    cvt.u16.u32 %h_v, %r_h16; mov.b32 %r_v2, {%h_v, %h_v}; mov.b32 %r_c5c, 0x5C005C00; mul.f16x2 %r_v2, %r_v2, %r_c5c;")
        e("    mov.b32 {%h_v, %h_d}, %r_v2; cvt.f32.f16 %f_v, %h_v; mul.f32 %f_v, %f_v, %f_sc; cvt.rn.f16.f32 %h_out, %f_v;")
        e("    mad.lo.u32 %r_oi, %r_m, 2048, %r_tid; mad.lo.u32 %r_oi, %r_h, 128, %r_oi; mul.wide.u32 %rd_oo, %r_oi, 2;")
        e("    add.u64 %rd_op, %rd_Out, %rd_oo; st.global.u16 [%rd_op], %h_out;")
        e("    ret;")
        self.end_kernel()

    def emit_ple_gate_conv_tree(self):
        """Grid (4). Mode 0 verifies the tree and fills GvnScratch[16, 4, 2048]. Mode 1 commits WinPath[0..M-1].

        Mode 0 never writes the conv state. Mode 1 only reads GvnScratch, ConvStIn and WinPath; in place is safe.
        """
        self.begin_kernel(_entry("ple_gate_conv_tree", _u64(
            "p_X4", "p_KV", "p_NK", "p_NQ", "p_NC", "p_ConvW", "p_ConvStIn", "p_ConvStOut", "p_GvnScratch", "p_Parent", "p_WinPath")
            + [("u32", "p_M"), ("u32", "p_Mode")], 256), smem_bytes=32)
        e = self.emit
        commit = self.lbl("pg_c")
        _load_params(self, (("%rd_CSI", "p_ConvStIn"), ("%rd_Scr", "p_GvnScratch"), ("%r_M", "p_M"), ("%r_mode", "p_Mode")))
        e("    mov.u32 %r_s, %ctaid.x; mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        # ch0 = first of this thread's 4 + 4 channels; the second group starts 1024 channels later.
        e("    shl.b32 %r_ch0, %r_s, 11; mad.lo.u32 %r_ch0, %r_tid, 4, %r_ch0;")
        e("    mul.wide.u32 %rd_o, %r_ch0, 4; add.u64 %rd_sb, %rd_Scr, %rd_o; mul.wide.u32 %rd_c36, %r_ch0, 36; add.u64 %rd_cb, %rd_CSI, %rd_c36;")
        e(f"    setp.eq.u32 %p_cm, %r_mode, 1; @%p_cm bra {commit};")

        _load_params(self, (("%rd_X4", "p_X4"), ("%rd_KV", "p_KV"), ("%rd_NK", "p_NK"), ("%rd_NQ", "p_NQ"), ("%rd_NC", "p_NC"),
                            ("%rd_CW", "p_ConvW"), ("%rd_Par", "p_Parent")))
        _load_parent_pack(self, "%rd_Par")
        e("    mul.wide.u32 %rd_o, %r_ch0, 8; add.u64 %rd_cwp, %rd_CW, %rd_o; mul.wide.u32 %rd_xs, %r_s, 8192; mul.wide.u32 %rd_t16, %r_tid, 16;")
        e("    mul.wide.u32 %rd_s2, %r_s, 4096; mul.wide.u32 %rd_t8, %r_tid, 8;")
        for p, base in (("%rd_nqp", "%rd_NQ"), ("%rd_nkp", "%rd_NK"), ("%rd_ncp", "%rd_NC")):
            e(f"    add.u64 {p}, {base}, %rd_s2; add.u64 {p}, {p}, %rd_t8;")
        e("    mov.u32 %r_m, 0;")
        loop, end = self.lbl("pg_l"), self.lbl("pg_d")
        e(f"{loop}:")
        e(f"    setp.ge.u32 %p_md, %r_m, %r_M; @%p_md bra {end};")
        e("    mul.wide.u32 %rd_xm, %r_m, 32768; add.u64 %rd_xp, %rd_X4, %rd_xm; add.u64 %rd_xp, %rd_xp, %rd_xs; add.u64 %rd_xp, %rd_xp, %rd_t16;")
        e("    ld.global.v4.f32 {%f_q0,%f_q1,%f_q2,%f_q3}, [%rd_xp]; ld.global.v4.f32 {%f_q4,%f_q5,%f_q6,%f_q7}, [%rd_xp+4096];")
        e("    mul.wide.u32 %rd_km, %r_m, 40960; add.u64 %rd_kb, %rd_KV, %rd_km; add.u64 %rd_kp, %rd_kb, %rd_xs; add.u64 %rd_kp, %rd_kp, %rd_t16;")
        e("    ld.global.v4.f32 {%f_k0,%f_k1,%f_k2,%f_k3}, [%rd_kp]; ld.global.v4.f32 {%f_k4,%f_k5,%f_k6,%f_k7}, [%rd_kp+4096];")
        e("    add.u64 %rd_vp, %rd_kb, 32768; add.u64 %rd_vp, %rd_vp, %rd_t16;")
        e("    ld.global.v4.f32 {%f_v0,%f_v1,%f_v2,%f_v3}, [%rd_vp]; ld.global.v4.f32 {%f_v4,%f_v5,%f_v6,%f_v7}, [%rd_vp+4096];")
        e("    mov.f32 %f_qs, 0f00000000; mov.f32 %f_ks, 0f00000000;")
        for i in range(8):
            e(f"    fma.rn.f32 %f_qs, %f_q{i}, %f_q{i}, %f_qs; fma.rn.f32 %f_ks, %f_k{i}, %f_k{i}, %f_ks;")
        _cta_sum(self, "%f_qs", 8)
        _cta_sum(self, "%f_ks", 8)
        e("    mul.f32 %f_qs, %f_qs, 0f3A000000; add.f32 %f_qs, %f_qs, 0f358637BD; rsqrt.approx.f32 %f_rq, %f_qs;")
        e("    mul.f32 %f_ks, %f_ks, 0f3A000000; add.f32 %f_ks, %f_ks, 0f358637BD; rsqrt.approx.f32 %f_rk, %f_ks;")
        e("    mov.f32 %f_dot, 0f00000000;")
        for h, boff in ((0, 0), (4, 2048)):
            e(f"    ld.global.ca.v2.u32 {{%r_a0,%r_a1}}, [%rd_nqp+{boff}]; ld.global.ca.v2.u32 {{%r_b0,%r_b1}}, [%rd_nkp+{boff}];")
            for k in range(0, 4, 2):
                _bf16_pair(self, "%f_wa0", "%f_wa1", f"%r_a{k//2}")
                _bf16_pair(self, "%f_wb0", "%f_wb1", f"%r_b{k//2}")
                for j in (0, 1):
                    e(f"    add.f32 %f_wa, %f_wa{j}, 0f3F800000; add.f32 %f_wb, %f_wb{j}, 0f3F800000;")
                    e(f"    mul.f32 %f_qa, %f_q{h+k+j}, %f_rq; mul.f32 %f_qa, %f_qa, %f_wa; mul.f32 %f_ka, %f_k{h+k+j}, %f_rk; mul.f32 %f_ka, %f_ka, %f_wb;")
                    e("    fma.rn.f32 %f_dot, %f_qa, %f_ka, %f_dot;")
        _cta_sum(self, "%f_dot", 8)
        e("    mul.f32 %f_g, %f_dot, 0f3CB504F3; abs.f32 %f_ga, %f_g; max.f32 %f_ga, %f_ga, 0f358637BD; sqrt.approx.f32 %f_gsq, %f_ga;")
        e("    setp.lt.f32 %p_gn, %f_g, 0f00000000; neg.f32 %f_gsqn, %f_gsq; selp.f32 %f_g, %f_gsqn, %f_gsq, %p_gn;")
        self.emit_fast_sigmoid("%f_gate", "%f_g")
        e("    mov.f32 %f_vs, 0f00000000;")
        for i in range(8):
            e(f"    mul.f32 %f_v{i}, %f_v{i}, %f_gate; fma.rn.f32 %f_vs, %f_v{i}, %f_v{i}, %f_vs;")
        _cta_sum(self, "%f_vs", 8)
        e("    mul.f32 %f_vs, %f_vs, 0f3A000000; add.f32 %f_vs, %f_vs, 0f358637BD; rsqrt.approx.f32 %f_rv, %f_vs;")
        for h, boff in ((0, 0), (4, 2048)):
            e(f"    ld.global.ca.v2.u32 {{%r_c0,%r_c1}}, [%rd_ncp+{boff}];")
            for k in range(0, 4, 2):
                _bf16_pair(self, "%f_wc0", "%f_wc1", f"%r_c{k//2}")
                for j in (0, 1):
                    e(f"    add.f32 %f_wc, %f_wc{j}, 0f3F800000; mul.f32 %f_n{h+k+j}, %f_v{h+k+j}, %f_rv; mul.f32 %f_n{h+k+j}, %f_n{h+k+j}, %f_wc;")
        e("    add.u64 %rd_sp, %rd_sb, %rd_xm;")
        e("    st.global.v4.f32 [%rd_sp], {%f_n0,%f_n1,%f_n2,%f_n3}; st.global.v4.f32 [%rd_sp+4096], {%f_n4,%f_n5,%f_n6,%f_n7};")

        # Dilated taps t-3, t-6, t-9. A thread only reads back scratch values it wrote itself, so no barrier is needed.
        e("    mov.u32 %r_cur, %r_m;")
        for back in (3, 6, 9):
            for _ in range(3):
                _step_up(self, "%r_cur")
            hist, join = self.lbl("pg_h"), self.lbl("pg_j")
            c = f"%f_c{back}_"
            e(f"    setp.lt.s32 %p_h, %r_cur, 0; @%p_h bra {hist};")
            e("    mul.wide.u32 %rd_o, %r_cur, 32768; add.u64 %rd_a, %rd_sb, %rd_o;")
            for h in (0, 4):
                e(f"    ld.global.v4.f32 {{{c}{h},{c}{h+1},{c}{h+2},{c}{h+3}}}, [%rd_a+{h*1024}];")
            e(f"    bra {join};")
            e(f"{hist}:")  # ConvStIn[ch, 9 + cur]: entry 8 is the last committed token
            e("    add.s32 %r_t, %r_cur, 9; mul.wide.s32 %rd_o, %r_t, 4; add.s64 %rd_a, %rd_cb, %rd_o;")
            for i in range(8):
                e(f"    ld.global.ca.f32 {c}{i}, [%rd_a+{(i//4)*36864 + (i%4)*36}];")
            e(f"{join}:")
        for i in range(8):
            e(f"    ld.global.ca.v2.u32 {{%r_w01, %r_w23}}, [%rd_cwp+{(i//4)*8192 + (i%4)*8}];")
            _bf16_pair(self, "%f_w0", "%f_w1", "%r_w01")
            _bf16_pair(self, "%f_w2", "%f_w3", "%r_w23")
            e(f"    mul.f32 %f_co, %f_c9_{i}, %f_w0; fma.rn.f32 %f_co, %f_c6_{i}, %f_w1, %f_co; fma.rn.f32 %f_co, %f_c3_{i}, %f_w2, %f_co; fma.rn.f32 %f_co, %f_n{i}, %f_w3, %f_co;")
            self.emit_fast_silu("%f_co", "%f_co", "%f_tm")
            e(f"    add.f32 %f_q{i}, %f_q{i}, %f_v{i}; add.f32 %f_q{i}, %f_q{i}, %f_co;")
        e("    st.global.v4.f32 [%rd_xp], {%f_q0,%f_q1,%f_q2,%f_q3}; st.global.v4.f32 [%rd_xp+4096], {%f_q4,%f_q5,%f_q6,%f_q7};")
        e(f"    add.u32 %r_m, %r_m, 1; bra {loop};")
        e(f"{end}:")
        e("    ret;")

        # Commit: the new state is the last 9 entries of ConvStIn[ch, 0..8] ++ GvnScratch[WinPath[0..M-1]].
        e(f"{commit}:")
        e("    ld.param.u64 %rd_CSO, [p_ConvStOut]; ld.param.u64 %rd_WP, [p_WinPath]; add.u64 %rd_ob, %rd_CSO, %rd_c36;")
        for i in range(9):
            e(f"    add.u32 %r_src{i}, %r_M, {i}; setp.ge.u32 %p_g{i}, %r_src{i}, 9; mul.wide.u32 %rd_o, %r_src{i}, 4; add.u64 %rd_a, %rd_WP, %rd_o;")
            e(f"    @%p_g{i} ld.global.ca.u32 %r_src{i}, [%rd_a+-36];")
        for h in (0, 1):
            for i in range(9):
                old, join = self.lbl("pg_o"), self.lbl("pg_j")
                e(f"    @!%p_g{i} bra {old};")
                e(f"    mul.wide.u32 %rd_o, %r_src{i}, 32768; add.u64 %rd_a, %rd_sb, %rd_o;")
                e(f"    ld.global.v4.f32 {{%f_s{i}_0,%f_s{i}_1,%f_s{i}_2,%f_s{i}_3}}, [%rd_a+{h*4096}]; bra {join};")
                e(f"{old}:")
                e(f"    mul.wide.u32 %rd_o, %r_src{i}, 4; add.u64 %rd_a, %rd_cb, %rd_o;")
                for k in range(4):
                    e(f"    ld.global.f32 %f_s{i}_{k}, [%rd_a+{h*36864 + k*36}];")
                e(f"{join}:")
            for k in range(4):
                for i in range(9):
                    e(f"    st.global.f32 [%rd_ob+{h*36864 + k*36 + i*4}], %f_s{i}_{k};")
        e("    ret;")
        self.end_kernel()

    def emit_gdn_pre_tree(self):
        """Grid (96). gdn_pre_batch with the conv1d taps taken from the parent path. p_ConvStOut is never touched."""
        self.begin_kernel(_entry("gdn_pre_tree", _u64(
            "p_HIn", "p_ABW", "p_ALog", "p_DtBias", "p_QKVZ", "p_ConvW", "p_ConvStIn", "p_ConvStOut",
            "p_QOut", "p_KOut", "p_VOut", "p_Decay", "p_Beta") + [("u32", "p_M"), ("u64", "p_Parent")], 128), smem_bytes=9792)
        e = self.emit
        conv, ret = self.lbl("gp_c"), self.lbl("gp_r")
        e(f"    ld.param.u32 %r_M, [p_M]; min.u32 %r_M, %r_M, {TREE_MAX_M};")
        e("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e(f"    setp.ge.u32 %p_cb, %r_cta, 32; @%p_cb bra {conv};")

        # CTAs 0..31: decay[m, cta] and beta[m, cta]. These depend only on token m, so this is gdn_pre_batch unchanged.
        _load_params(self, (("%rd_HIn", "p_HIn"), ("%rd_ABW", "p_ABW"), ("%rd_ALog", "p_ALog"), ("%rd_DtB", "p_DtBias"),
                            ("%rd_Dec", "p_Decay"), ("%rd_Bet", "p_Beta")))
        e("    mul.wide.u32 %rd_ar, %r_cta, 4096; mul.wide.u32 %rd_to, %r_tid, 32;")
        e("    add.u64 %rd_ap, %rd_ABW, %rd_ar; add.u64 %rd_ap, %rd_ap, %rd_to; add.u64 %rd_bp, %rd_ap, 131072;")
        e("    ld.global.ca.v4.u32 {%r_a0,%r_a1,%r_a2,%r_a3}, [%rd_ap]; ld.global.ca.v4.u32 {%r_a4,%r_a5,%r_a6,%r_a7}, [%rd_ap+16];")
        e("    ld.global.ca.v4.u32 {%r_b0,%r_b1,%r_b2,%r_b3}, [%rd_bp]; ld.global.ca.v4.u32 {%r_b4,%r_b5,%r_b6,%r_b7}, [%rd_bp+16];")
        e("    mul.wide.u32 %rd_ho, %r_cta, 4; add.u64 %rd_p, %rd_ALog, %rd_ho; ld.global.ca.f32 %f_al, [%rd_p];")
        e("    add.u64 %rd_p, %rd_DtB, %rd_ho; ld.global.ca.f32 %f_dtb, [%rd_p];")
        e("    mul.f32 %f_ea, %f_al, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_ea, %f_ea;")
        e("    mov.u32 %r_m, 0;")
        loop = self.lbl("gp_ab")
        e(f"{loop}:")
        e(f"    setp.ge.u32 %p_d, %r_m, %r_M; @%p_d bra {ret};")
        e("    mul.wide.u32 %rd_mo, %r_m, 4096; add.u64 %rd_xp, %rd_HIn, %rd_mo; add.u64 %rd_xp, %rd_xp, %rd_to;")
        e("    mov.f32 %f_da, 0f00000000; mov.f32 %f_db, 0f00000000;")
        for blk, base in ((0, 0), (16, 4)):
            e(f"    ld.global.ca.v4.u32 {{%r_x0,%r_x1,%r_x2,%r_x3}}, [%rd_xp+{blk}];")
            for k in range(4):
                e(f"    mov.b32 {{%h_x0,%h_x1}}, %r_x{k}; cvt.f32.f16 %f_x0, %h_x0; cvt.f32.f16 %f_x1, %h_x1;")
                for w, acc in (("a", "%f_da"), ("b", "%f_db")):
                    _bf16_pair(self, "%f_w0", "%f_w1", f"%r_{w}{base+k}")
                    e(f"    fma.rn.f32 {acc}, %f_x0, %f_w0, {acc}; fma.rn.f32 {acc}, %f_x1, %f_w1, {acc};")
        for acc, sm in (("%f_da", 0), ("%f_db", 16)):
            _warp_sum(self, acc)
            skip = self.lbl("gp_w")
            e(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {skip};")
            e(f"    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_sm, %rd_sm, %rd_wo; st.shared.f32 [%rd_sm+{sm}], {acc};")
            e(f"{skip}:")
        skip = self.lbl("gp_n")
        e(f"    bar.sync 0; setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra {skip};")
        e("    mov.u64 %rd_sm, smem;")
        for acc, sm in (("%f_da", 0), ("%f_db", 16)):
            e(f"    ld.shared.f32 {acc}, [%rd_sm+{sm}];")
            for w in range(1, 4):
                e(f"    ld.shared.f32 %f_t, [%rd_sm+{sm + w*4}]; add.f32 {acc}, {acc}, %f_t;")
        self.emit_fast_sigmoid("%f_beta", "%f_db")
        e("    add.f32 %f_z, %f_da, %f_dtb; setp.gt.f32 %p_sp, %f_z, 0f41A00000;")
        e("    mul.f32 %f_e, %f_z, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_e, %f_e; add.f32 %f_e, %f_e, 0f3F800000; lg2.approx.ftz.f32 %f_e, %f_e;")
        e("    mul.f32 %f_sp, %f_e, 0f3F317218; selp.f32 %f_sp, %f_z, %f_sp, %p_sp;")
        e("    mul.f32 %f_g, %f_ea, %f_sp; neg.f32 %f_g, %f_g; mul.f32 %f_dec, %f_g, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_dec, %f_dec;")
        e("    mad.lo.u32 %r_di, %r_m, 32, %r_cta; mul.wide.u32 %rd_do, %r_di, 4;")
        e("    add.u64 %rd_p, %rd_Dec, %rd_do; st.global.f32 [%rd_p], %f_dec;")
        e("    add.u64 %rd_p, %rd_Bet, %rd_do; st.global.f32 [%rd_p], %f_beta;")
        e(f"{skip}:")
        e(f"    bar.sync 0; add.u32 %r_m, %r_m, 1; bra {loop};")

        # CTAs 32..95: smem row r + 3 holds this thread's channel at walk position r (rows 0..2 = ConvStIn t-3, t-2, t-1).
        ROW0 = 64 + 3 * 512
        e(f"{conv}:")
        _load_params(self, (("%rd_QKVZ", "p_QKVZ"), ("%rd_CW", "p_ConvW"), ("%rd_CSI", "p_ConvStIn"), ("%rd_Par", "p_Parent"),
                            ("%rd_QO", "p_QOut"), ("%rd_KO", "p_KOut"), ("%rd_VO", "p_VOut")))
        _load_parent_pack(self, "%rd_Par")
        e("    sub.u32 %r_chb, %r_cta, 32; mad.lo.u32 %r_ch, %r_chb, 128, %r_tid;")
        e("    mul.wide.u32 %rd_o, %r_ch, 12; add.u64 %rd_csi, %rd_CSI, %rd_o; mul.wide.u32 %rd_o, %r_ch, 4; add.u64 %rd_qp, %rd_QKVZ, %rd_o;")
        e("    ld.global.f32 %f_s0, [%rd_csi]; ld.global.f32 %f_s1, [%rd_csi+4]; ld.global.f32 %f_s2, [%rd_csi+8];")
        for m in range(TREE_MAX_M):
            e(f"    setp.gt.u32 %p_q{m}, %r_M, {m};")
            e(f"    @%p_q{m} ld.global.f32 %f_q{m}, [%rd_qp+{m*49152}];")
        e(f"    mov.u64 %rd_row, smem+{ROW0}; mul.wide.u32 %rd_o, %r_tid, 4; add.u64 %rd_row, %rd_row, %rd_o;")
        e("    st.shared.f32 [%rd_row+-1536], %f_s0; st.shared.f32 [%rd_row+-1024], %f_s1; st.shared.f32 [%rd_row+-512], %f_s2;")
        for m in range(TREE_MAX_M):
            e(f"    @%p_q{m} st.shared.f32 [%rd_row+{m*512}], %f_q{m};")
        e("    mul.wide.u32 %rd_o, %r_ch, 8; add.u64 %rd_cwp, %rd_CW, %rd_o; ld.global.v2.u32 {%r_w01, %r_w23}, [%rd_cwp];")
        _bf16_pair(self, "%f_w0", "%f_w1", "%r_w01")
        _bf16_pair(self, "%f_w2", "%f_w3", "%r_w23")
        e("    setp.ge.u32 %p_v, %r_chb, 32; setp.lt.u32 %p_q, %r_chb, 16; mov.u32 %r_m, 0;")
        loop, qk, isk, nxt = (self.lbl(p) for p in ("gp_l", "gp_qk", "gp_k", "gp_x"))
        e(f"{loop}:")
        e(f"    setp.ge.u32 %p_d, %r_m, %r_M; @%p_d bra {ret};")
        e("    mul.wide.u32 %rd_o, %r_m, 512; add.u64 %rd_a, %rd_row, %rd_o; ld.shared.f32 %f_x, [%rd_a]; mov.u32 %r_cur, %r_m;")
        for s in (2, 1, 0):
            _step_up(self, "%r_cur")
            e(f"    mul.wide.s32 %rd_o, %r_cur, 512; add.s64 %rd_a, %rd_row, %rd_o; ld.shared.f32 %f_s{s}, [%rd_a];")
        e("    mul.f32 %f_co, %f_s0, %f_w0; fma.rn.f32 %f_co, %f_s1, %f_w1, %f_co; fma.rn.f32 %f_co, %f_s2, %f_w2, %f_co; fma.rn.f32 %f_co, %f_x, %f_w3, %f_co;")
        self.emit_fast_silu("%f_co", "%f_co", "%f_tm")
        e(f"    @!%p_v bra {qk};")
        e("    sub.u32 %r_vc, %r_ch, 4096; mad.lo.u32 %r_vi, %r_m, 4096, %r_vc; mul.wide.u32 %rd_vo, %r_vi, 4;")
        e(f"    add.u64 %rd_vp, %rd_VO, %rd_vo; st.global.f32 [%rd_vp], %f_co; bra {nxt};")
        e(f"{qk}:")
        e("    mul.f32 %f_sq, %f_co, %f_co;")
        _cta_sum(self, "%f_sq", 4, close=False)
        e("    add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq; mul.f32 %f_co, %f_co, %f_rn;")
        e(f"    @!%p_q bra {isk};")
        e("    mul.f32 %f_co, %f_co, 0f3DB504F3; mad.lo.u32 %r_oi, %r_m, 2048, %r_ch; mul.wide.u32 %rd_oo, %r_oi, 4;")
        e(f"    add.u64 %rd_op, %rd_QO, %rd_oo; st.global.f32 [%rd_op], %f_co; bra {nxt};")
        e(f"{isk}:")
        e("    sub.u32 %r_kc, %r_ch, 2048; mad.lo.u32 %r_oi, %r_m, 2048, %r_kc; mul.wide.u32 %rd_oo, %r_oi, 4;")
        e("    add.u64 %rd_op, %rd_KO, %rd_oo; st.global.f32 [%rd_op], %f_co;")
        e(f"{nxt}:")
        e(f"    bar.sync 0; add.u32 %r_m, %r_m, 1; bra {loop};")
        e(f"{ret}:")
        e("    ret;")
        self.end_kernel()

    def emit_gdn_conv_commit_path(self):
        """Grid (64). ConvSt[ch, 0..2] = last 3 entries of ConvSt[ch, 0..2] ++ QKVZ[WinPath[0..NAcc-1], ch], in place."""
        self.begin_kernel(_entry("gdn_conv_commit_path", _u64("p_QKVZ", "p_ConvSt", "p_WinPath") + [("u32", "p_NAcc")], 128))
        e = self.emit
        _load_params(self, (("%rd_QKVZ", "p_QKVZ"), ("%rd_CS", "p_ConvSt"), ("%rd_WP", "p_WinPath"), ("%r_N", "p_NAcc")))
        e("    mov.u32 %r_b, %ctaid.x; mov.u32 %r_tid, %tid.x; mad.lo.u32 %r_ch, %r_b, 128, %r_tid;")
        e("    mul.wide.u32 %rd_o, %r_ch, 12; add.u64 %rd_csp, %rd_CS, %rd_o; mul.wide.u32 %rd_o, %r_ch, 4; add.u64 %rd_qc, %rd_QKVZ, %rd_o;")
        for i in range(3):
            old, join = self.lbl("cp_o"), self.lbl("cp_j")
            e(f"    add.u32 %r_j, %r_N, {i}; mul.wide.u32 %rd_o, %r_j, 4; setp.lt.u32 %p_o, %r_j, 3; @%p_o bra {old};")
            e("    add.u64 %rd_a, %rd_WP, %rd_o; ld.global.ca.u32 %r_node, [%rd_a+-12];")
            e(f"    mul.wide.u32 %rd_o, %r_node, 49152; add.u64 %rd_a, %rd_qc, %rd_o; ld.global.f32 %f_s{i}, [%rd_a]; bra {join};")
            e(f"{old}:")
            e(f"    add.u64 %rd_a, %rd_csp, %rd_o; ld.global.f32 %f_s{i}, [%rd_a];")
            e(f"{join}:")
        e("    st.global.f32 [%rd_csp], %f_s0; st.global.f32 [%rd_csp+4], %f_s1; st.global.f32 [%rd_csp+8], %f_s2;")
        e("    ret;")
        self.end_kernel()

    def emit_gdn_delta_recur_tree(self, state_bf16, max_slots=4):
        """Grid (256). gdn_delta_recur_multi over a tree: a branch node's state is kept in smem until its last child ran.

        WinPath == 0: verify nodes 0..M-1. WinPath != 0: commit nodes WinPath[0..M-1]; save/load slots are ignored.
        SOut == 0 skips the state write, CoreOut == 0 skips the output write.
        max_slots=0 emits the commit-only 1,536 B SMEM variant; max_slots=2 emits the 17,920 B SMEM (<=2 branch) variant.
        """
        tag = {4: "tree", 2: "tree2", 0: "commit"}[max_slots]
        name = f"gdn_delta_recur_{tag}_" + ("bf16" if state_bf16 else "f32")
        elem = 2 if state_bf16 else 4
        row, head = 128 * elem, 128 * 128 * elem
        Q = max_slots * 8192
        K, RED = Q + 512, Q + 1024
        self.begin_kernel(_entry(name, _u64(
            "p_SIn", "p_SOut", "p_Q", "p_K", "p_V", "p_Dec", "p_Bet", "p_CoreOut", "p_SaveSlot", "p_LoadSlot", "p_WinPath")
            + [("u32", "p_M")], 128), smem_bytes=Q + 1536)
        e = self.emit
        _load_params(self, (("%rd_SI", "p_SIn"), ("%rd_SO", "p_SOut"), ("%rd_Q", "p_Q"), ("%rd_K", "p_K"), ("%rd_V", "p_V"),
                            ("%rd_Dec", "p_Dec"), ("%rd_Bet", "p_Bet"), ("%rd_CO", "p_CoreOut"), ("%rd_SS", "p_SaveSlot"),
                            ("%rd_LS", "p_LoadSlot"), ("%rd_WP", "p_WinPath"), ("%r_M", "p_M")))
        e("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_tid, %tid.x; shr.u32 %r_vh, %r_cta, 3; and.b32 %r_vb, %r_cta, 7; shr.u32 %r_kh, %r_vh, 1;")
        e("    shr.u32 %r_kg, %r_tid, 4; and.b32 %r_vl, %r_tid, 15; shl.b32 %r_kbase, %r_kg, 4; shl.b32 %r_vc, %r_vb, 4; add.u32 %r_vc, %r_vc, %r_vl;")
        e("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_st, %rd_sm, %rd_t4;")
        e("    mul.wide.u32 %rd_k4, %r_kbase, 4; add.u64 %rd_sk, %rd_sm, %rd_k4; mul.wide.u32 %rd_vl4, %r_vl, 4; add.u64 %rd_sv, %rd_sm, %rd_vl4;")
        e(f"    mul.wide.u32 %rd_so, %r_vh, {head}; mul.wide.u32 %rd_o, %r_kbase, {row}; add.u64 %rd_so, %rd_so, %rd_o; mul.wide.u32 %rd_o, %r_vc, {elem}; add.u64 %rd_so, %rd_so, %rd_o;")
        e("    add.u64 %rd_spi, %rd_SI, %rd_so;")
        for i in range(16):
            if state_bf16:
                e(f"    ld.global.cs.u16 %r_sb, [%rd_spi+{i*row}]; shl.b32 %r_sb, %r_sb, 16; mov.b32 %f_s{i}, %r_sb;")
            else:
                e(f"    ld.global.cs.f32 %f_s{i}, [%rd_spi+{i*row}];")
        e("    setp.ne.u64 %p_wco, %rd_CO, 0; setp.ne.u64 %p_cm, %rd_WP, 0; setp.eq.u32 %p_k0, %r_kg, 0; mov.u32 %r_i, 0;")

        loop, end, commit, ready, no_out, no_save = (self.lbl(p) for p in ("gt_l", "gt_d", "gt_c", "gt_r", "gt_o", "gt_s"))
        e(f"{loop}:")
        e(f"    setp.ge.u32 %p_d, %r_i, %r_M; @%p_d bra {end};")
        e(f"    mov.u32 %r_m, %r_i; mov.u32 %r_sl, {NONE}; mul.wide.u32 %rd_i4, %r_i, 4; @%p_cm bra {commit};")
        if max_slots > 0:
            e("    add.u64 %rd_p, %rd_SS, %rd_i4; ld.global.ca.u32 %r_sl, [%rd_p]; add.u64 %rd_p, %rd_LS, %rd_i4; ld.global.ca.u32 %r_ll, [%rd_p];")
            # A thread only touches its own snapshot column, so restore and save need no barrier.
            e(f"    setp.lt.u32 %p_rs, %r_ll, {max_slots}; setp.ne.and.u32 %p_rs, %r_i, 0, %p_rs; @!%p_rs bra {ready};")
            e("    mul.wide.u32 %rd_o, %r_ll, 8192; add.u64 %rd_p, %rd_st, %rd_o;")
            for i in range(16):
                e(f"    ld.shared.f32 %f_s{i}, [%rd_p+{i*512}];")
            e(f"    bra {ready};")
        else:
            e(f"    bra {ready};")
        e(f"{commit}:")
        e("    add.u64 %rd_p, %rd_WP, %rd_i4; ld.global.ca.u32 %r_m, [%rd_p];")
        e(f"{ready}:")

        e("    mad.lo.u32 %r_qki, %r_m, 2048, %r_tid; mad.lo.u32 %r_qki, %r_kh, 128, %r_qki; mul.wide.u32 %rd_qko, %r_qki, 4;")
        e("    add.u64 %rd_qp, %rd_Q, %rd_qko; add.u64 %rd_kp, %rd_K, %rd_qko; ld.global.ca.f32 %f_qv, [%rd_qp]; ld.global.ca.f32 %f_kv, [%rd_kp];")
        e("    mad.lo.u32 %r_di, %r_m, 32, %r_vh; mul.wide.u32 %rd_do, %r_di, 4;")
        e("    add.u64 %rd_p, %rd_Dec, %rd_do; ld.global.ca.f32 %f_dec, [%rd_p]; add.u64 %rd_p, %rd_Bet, %rd_do; ld.global.ca.f32 %f_bet, [%rd_p];")
        e("    mad.lo.u32 %r_vi, %r_m, 4096, %r_vc; mad.lo.u32 %r_vi, %r_vh, 128, %r_vi; mul.wide.u32 %rd_vo, %r_vi, 4;")
        e("    add.u64 %rd_vp, %rd_V, %rd_vo; ld.global.ca.f32 %f_v, [%rd_vp];")
        e(f"    st.shared.f32 [%rd_st+{Q}], %f_qv; st.shared.f32 [%rd_st+{K}], %f_kv;")
        e("    bar.sync 0; mov.f32 %f_kv_p, 0f00000000;")
        for i in range(16):
            e(f"    mul.f32 %f_s{i}, %f_s{i}, %f_dec; ld.shared.f32 %f_k{i}, [%rd_sk+{K + i*4}]; fma.rn.f32 %f_kv_p, %f_s{i}, %f_k{i}, %f_kv_p;")
        e(f"    st.shared.f32 [%rd_st+{RED}], %f_kv_p; bar.sync 0; ld.shared.f32 %f_pv, [%rd_sv+{RED}];")
        for g in range(1, 8):
            e(f"    ld.shared.f32 %f_t, [%rd_sv+{RED + g*64}]; add.f32 %f_pv, %f_pv, %f_t;")
        e("    sub.f32 %f_dv, %f_v, %f_pv; mul.f32 %f_dv, %f_dv, %f_bet; mov.f32 %f_op, 0f00000000;")
        for i in range(16):
            e(f"    fma.rn.f32 %f_s{i}, %f_k{i}, %f_dv, %f_s{i}; ld.shared.f32 %f_qt, [%rd_sk+{Q + i*4}]; fma.rn.f32 %f_op, %f_s{i}, %f_qt, %f_op;")
        e(f"    @!%p_wco bra {no_out};")
        e(f"    bar.sync 0; st.shared.f32 [%rd_st+{RED}], %f_op; bar.sync 0;")
        e(f"    @!%p_k0 bra {no_out};")
        e(f"    ld.shared.f32 %f_o, [%rd_sv+{RED}];")
        for g in range(1, 8):
            e(f"    ld.shared.f32 %f_t, [%rd_sv+{RED + g*64}]; add.f32 %f_o, %f_o, %f_t;")
        e("    add.u64 %rd_cop, %rd_CO, %rd_vo; st.global.f32 [%rd_cop], %f_o;")
        e(f"{no_out}:")
        if max_slots > 0:
            e(f"    setp.ge.u32 %p_ns, %r_sl, {max_slots}; @%p_ns bra {no_save};")
            e("    mul.wide.u32 %rd_o, %r_sl, 8192; add.u64 %rd_p, %rd_st, %rd_o;")
            for i in range(16):
                e(f"    st.shared.f32 [%rd_p+{i*512}], %f_s{i};")
        e(f"{no_save}:")
        e(f"    bar.sync 0; add.u32 %r_i, %r_i, 1; bra {loop};")
        e(f"{end}:")
        e("    setp.eq.u64 %p_d, %rd_SO, 0; @%p_d ret;")
        e("    add.u64 %rd_spo, %rd_SO, %rd_so;")
        for i in range(16):
            if state_bf16:
                e(f"    cvt.rn.bf16.f32 %h_sb, %f_s{i}; st.global.cs.u16 [%rd_spo+{i*row}], %h_sb;")
            else:
                e(f"    st.global.cs.f32 [%rd_spo+{i*row}], %f_s{i};")
        e("    ret;")
        self.end_kernel()

    def emit_qsa_norm_rope_kv_tree(self):
        """Grid (20, M). qsa_norm_rope_kv_batch with RoPE at pos0 + Depth[m]. K and V still go to slot pos0 + m."""
        self.begin_kernel(_entry("qsa_norm_rope_kv_tree", _u64(
            "p_QKV", "p_QNorm", "p_KNorm", "p_Cos", "p_Sin", "p_PosPtr", "p_QOut", "p_GateOut", "p_KCache", "p_VCache", "p_Depth"), 256),
            smem_bytes=288)
        e = self.emit
        _load_params(self, (("%rd_QKV", "p_QKV"), ("%rd_QN", "p_QNorm"), ("%rd_KN", "p_KNorm"), ("%rd_Cos", "p_Cos"), ("%rd_Sin", "p_Sin"),
                            ("%rd_PP", "p_PosPtr"), ("%rd_QO", "p_QOut"), ("%rd_GO", "p_GateOut"), ("%rd_KC", "p_KCache"),
                            ("%rd_VC", "p_VCache"), ("%rd_Dep", "p_Depth")))
        e("    mov.u32 %r_cta, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e("    ld.global.ca.u32 %r_pos0, [%rd_PP]; add.u32 %r_kv_pos, %r_pos0, %r_m;")
        e("    mul.wide.u32 %rd_o, %r_m, 4; add.u64 %rd_p, %rd_Dep, %rd_o; ld.global.ca.u32 %r_dep, [%rd_p]; add.u32 %r_rope_pos, %r_pos0, %r_dep;")
        e("    mul.wide.u32 %rd_qm, %r_m, 36864; add.u64 %rd_QKVm, %rd_QKV, %rd_qm;")
        val, kld, norm, r1, r2, wk, ret = (self.lbl(p) for p in ("qr_v", "qr_k", "qr_n", "qr_a", "qr_b", "qr_w", "qr_r"))
        e(f"    setp.ge.u32 %p_v, %r_cta, 18; @%p_v bra {val};")
        e(f"    setp.lt.u32 %p_q, %r_cta, 16; @!%p_q bra {kld};")
        e("    mad.lo.u32 %r_qi, %r_cta, 512, %r_tid; mul.wide.u32 %rd_qo, %r_qi, 4; add.u64 %rd_qp, %rd_QKVm, %rd_qo;")
        e("    ld.global.f32 %f_x, [%rd_qp]; ld.global.f32 %f_g, [%rd_qp+1024];")
        e("    mad.lo.u32 %r_gi, %r_m, 4096, %r_tid; mad.lo.u32 %r_gi, %r_cta, 256, %r_gi; mul.wide.u32 %rd_go, %r_gi, 4;")
        e(f"    add.u64 %rd_gp, %rd_GO, %rd_go; st.global.f32 [%rd_gp], %f_g; mov.u64 %rd_nw, %rd_QN; bra {norm};")
        e(f"{kld}:")
        e("    sub.u32 %r_kh, %r_cta, 16; mad.lo.u32 %r_ki, %r_kh, 256, %r_tid; add.u32 %r_ki, %r_ki, 8192;")
        e("    mul.wide.u32 %rd_ko, %r_ki, 4; add.u64 %rd_kp, %rd_QKVm, %rd_ko; ld.global.f32 %f_x, [%rd_kp]; mov.u64 %rd_nw, %rd_KN;")
        e(f"{norm}:")
        e("    mul.f32 %f_sq, %f_x, %f_x;")
        _cta_sum(self, "%f_sq", 8, close=False)
        e("    mul.f32 %f_sq, %f_sq, 0f3B800000; add.f32 %f_sq, %f_sq, 0f358637BD; rsqrt.approx.f32 %f_rn, %f_sq;")
        e("    mul.wide.u32 %rd_w2, %r_tid, 2; add.u64 %rd_p, %rd_nw, %rd_w2; ld.global.u16 %r_wb, [%rd_p];")
        e("    shl.b32 %r_wb, %r_wb, 16; mov.b32 %f_w, %r_wb; add.f32 %f_w, %f_w, 0f3F800000; mul.f32 %f_x, %f_x, %f_rn; mul.f32 %f_x, %f_x, %f_w;")
        e(f"    setp.lt.u32 %p_r64, %r_tid, 64; @!%p_r64 bra {r1};")
        e("    mov.u64 %rd_rs, smem+32; mul.wide.u32 %rd_to, %r_tid, 4; add.u64 %rd_rs, %rd_rs, %rd_to; st.shared.f32 [%rd_rs], %f_x;")
        e(f"{r1}:")
        e(f"    bar.sync 0; @!%p_r64 bra {r2};")
        e("    and.b32 %r_ri, %r_tid, 31; mad.lo.u32 %r_ci, %r_rope_pos, 32, %r_ri; mul.wide.u32 %rd_co, %r_ci, 4;")
        e("    add.u64 %rd_cp, %rd_Cos, %rd_co; ld.global.ca.f32 %f_c, [%rd_cp]; add.u64 %rd_sp, %rd_Sin, %rd_co; ld.global.ca.f32 %f_s, [%rd_sp];")
        e("    xor.b32 %r_pt, %r_tid, 32; mov.u64 %rd_rs, smem+32; mul.wide.u32 %rd_po, %r_pt, 4; add.u64 %rd_rs, %rd_rs, %rd_po; ld.shared.f32 %f_xp, [%rd_rs];")
        e("    setp.lt.u32 %p_lo, %r_tid, 32; neg.f32 %f_xpn, %f_xp; selp.f32 %f_xp, %f_xpn, %f_xp, %p_lo;")
        e("    mul.f32 %f_x, %f_x, %f_c; fma.rn.f32 %f_x, %f_xp, %f_s, %f_x;")
        e(f"{r2}:")
        e(f"    @!%p_q bra {wk};")
        e("    mad.lo.u32 %r_qi2, %r_m, 4096, %r_tid; mad.lo.u32 %r_qi2, %r_cta, 256, %r_qi2; mul.wide.u32 %rd_qo2, %r_qi2, 4;")
        e(f"    add.u64 %rd_op, %rd_QO, %rd_qo2; st.global.f32 [%rd_op], %f_x; bra {ret};")
        e(f"{wk}:")
        e("    sub.u32 %r_kh, %r_cta, 16; mad.lo.u32 %r_kci, %r_kv_pos, 512, %r_tid; mad.lo.u32 %r_kci, %r_kh, 256, %r_kci;")
        e(f"    mul.wide.u32 %rd_kco, %r_kci, 2; add.u64 %rd_kcp, %rd_KC, %rd_kco; cvt.rn.f16.f32 %h_k, %f_x; st.global.u16 [%rd_kcp], %h_k; bra {ret};")
        e(f"{val}:")
        e("    sub.u32 %r_vh, %r_cta, 18; mad.lo.u32 %r_vi, %r_vh, 256, %r_tid; add.u32 %r_vi, %r_vi, 8704;")
        e("    mul.wide.u32 %rd_vo, %r_vi, 4; add.u64 %rd_vp, %rd_QKVm, %rd_vo; ld.global.f32 %f_v, [%rd_vp]; cvt.rn.f16.f32 %h_v, %f_v;")
        e("    mad.lo.u32 %r_vci, %r_kv_pos, 512, %r_tid; mad.lo.u32 %r_vci, %r_vh, 256, %r_vci; mul.wide.u32 %rd_vco, %r_vci, 2;")
        e("    add.u64 %rd_vcp, %rd_VC, %rd_vco; st.global.u16 [%rd_vcp], %h_v;")
        e(f"{ret}:")
        e("    ret;")
        self.end_kernel()

    def emit_qsa_flash_causal_tree(self):
        """Grid (16, M). qsa_flash_causal_batch over keys 0..pos0-1 plus the ancestors of m (AncMask, m included).

        The ancestor at depth d is handled as sequence position pos0 + d, by the warp that owns that position, although
        its KV sits at pos0 + node. Every partial sum then has the same terms in the same order as in a chain, so the
        output is bit-identical to greedy. Walking physical slots instead would only match up to rounding.
        """
        self.begin_kernel(_entry("qsa_flash_causal_tree", _u64(
            "p_Q", "p_Gate", "p_KCache", "p_VCache", "p_PosPtr", "p_OutF16", "p_ZeroBO", "p_AncMask") + [("u32", "p_M")], 256),
            smem_bytes=8256)
        e = self.emit
        _load_params(self, (("%rd_Q", "p_Q"), ("%rd_G", "p_Gate"), ("%rd_KC", "p_KCache"), ("%rd_VC", "p_VCache"), ("%rd_PP", "p_PosPtr"),
                            ("%rd_Out", "p_OutF16"), ("%rd_AM", "p_AncMask"), ("%r_M", "p_M")))
        e("    mov.u32 %r_qh, %ctaid.x; mov.u32 %r_m, %ctaid.y; mov.u32 %r_tid, %tid.x;")
        e("    shr.u32 %r_kvh, %r_qh, 3; shr.u32 %r_wid, %r_tid, 5; and.b32 %r_lane, %r_tid, 31;")
        e("    mul.wide.u32 %rd_o, %r_m, 4; add.u64 %rd_p, %rd_AM, %rd_o; ld.global.ca.u32 %r_am, [%rd_p]; ld.global.ca.u32 %r_pos0, [%rd_PP];")
        e("    mov.u32 %r_t, 1; shl.b32 %r_t, %r_t, %r_M; sub.u32 %r_t, %r_t, 1; and.b32 %r_am, %r_am, %r_t; popc.b32 %r_t, %r_am; add.u32 %r_slen, %r_pos0, %r_t;")
        e("    mad.lo.u32 %r_qhb, %r_m, 16, %r_qh; mul.wide.u32 %rd_qh, %r_qhb, 1024; mul.wide.u32 %rd_lo, %r_lane, 32;")
        e("    add.u64 %rd_qp, %rd_Q, %rd_qh; add.u64 %rd_qp, %rd_qp, %rd_lo;")
        e("    ld.global.v4.f32 {%f_q0,%f_q1,%f_q2,%f_q3}, [%rd_qp]; ld.global.v4.f32 {%f_q4,%f_q5,%f_q6,%f_q7}, [%rd_qp+16];")
        for i in range(8):
            e(f"    mul.f32 %f_q{i}, %f_q{i}, 0f3D800000; mov.f32 %f_o{i}, 0f00000000;")
        e("    mov.f32 %f_m, 0fFF7FFFFF; mov.f32 %f_l, 0f00000000;")
        e("    mul.wide.u32 %rd_kvho, %r_kvh, 512; mul.wide.u32 %rd_llo, %r_lane, 16; mul.wide.u32 %rd_wo, %r_wid, 1024;")
        for p, base in (("%rd_kp", "%rd_KC"), ("%rd_vp", "%rd_VC")):
            e(f"    add.u64 {p}, {base}, %rd_kvho; add.u64 {p}, {p}, %rd_llo; add.u64 {p}, {p}, %rd_wo;")
        e("    mov.u32 %r_s, %r_wid;")
        loop, strip, found, score, end = (self.lbl(p) for p in ("qt_l", "qt_a", "qt_f", "qt_k", "qt_d"))
        e(f"{loop}:")
        e(f"    setp.ge.u32 %p_s, %r_s, %r_slen; @%p_s bra {end};")
        e(f"    mov.u64 %rd_ka, %rd_kp; mov.u64 %rd_va, %rd_vp; setp.lt.u32 %p_h, %r_s, %r_pos0; @%p_h bra {score};")
        # Node at depth d = s - pos0 is the d-th set bit of the ancestor mask. Runs at most twice per warp.
        e("    sub.u32 %r_d, %r_s, %r_pos0; mov.u32 %r_n, %r_d; mov.u32 %r_am2, %r_am;")
        e(f"{strip}:")
        e(f"    setp.eq.u32 %p_n, %r_n, 0; @%p_n bra {found};")
        e(f"    sub.u32 %r_t, %r_am2, 1; and.b32 %r_am2, %r_am2, %r_t; sub.u32 %r_n, %r_n, 1; bra {strip};")
        e(f"{found}:")
        e("    brev.b32 %r_t, %r_am2; clz.b32 %r_t, %r_t; sub.u32 %r_t, %r_t, %r_d; mul.wide.u32 %rd_o, %r_t, 1024;")
        e("    add.u64 %rd_ka, %rd_ka, %rd_o; add.u64 %rd_va, %rd_va, %rd_o;")
        e(f"{score}:")
        e("    ld.global.ca.v4.u32 {%r_k0,%r_k1,%r_k2,%r_k3}, [%rd_ka]; ld.global.ca.v4.u32 {%r_v0,%r_v1,%r_v2,%r_v3}, [%rd_va];")
        e("    mov.f32 %f_dot, 0f00000000;")
        for k in range(4):
            e(f"    mov.b32 {{%h_a,%h_b}}, %r_k{k}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            e(f"    fma.rn.f32 %f_dot, %f_q{2*k}, %f_a, %f_dot; fma.rn.f32 %f_dot, %f_q{2*k+1}, %f_b, %f_dot;")
        _warp_sum(self, "%f_dot")
        e("    max.f32 %f_mn, %f_m, %f_dot; sub.f32 %f_dm, %f_m, %f_mn; mul.f32 %f_dm, %f_dm, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_al, %f_dm;")
        e("    sub.f32 %f_dp, %f_dot, %f_mn; mul.f32 %f_dp, %f_dp, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_p, %f_dp;")
        e("    fma.rn.f32 %f_l, %f_l, %f_al, %f_p; mov.f32 %f_m, %f_mn;")
        for k in range(4):
            e(f"    mov.b32 {{%h_a,%h_b}}, %r_v{k}; cvt.f32.f16 %f_a, %h_a; cvt.f32.f16 %f_b, %h_b;")
            e(f"    mul.f32 %f_o{2*k}, %f_o{2*k}, %f_al; fma.rn.f32 %f_o{2*k}, %f_p, %f_a, %f_o{2*k};")
            e(f"    mul.f32 %f_o{2*k+1}, %f_o{2*k+1}, %f_al; fma.rn.f32 %f_o{2*k+1}, %f_p, %f_b, %f_o{2*k+1};")
        e(f"    add.u64 %rd_kp, %rd_kp, 8192; add.u64 %rd_vp, %rd_vp, 8192; add.u32 %r_s, %r_s, 8; bra {loop};")
        e(f"{end}:")
        e("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_swo, %r_wid, 1024; add.u64 %rd_smo, %rd_sm, %rd_swo; add.u64 %rd_smo, %rd_smo, %rd_lo;")
        e("    st.shared.v4.f32 [%rd_smo], {%f_o0,%f_o1,%f_o2,%f_o3}; st.shared.v4.f32 [%rd_smo+16], {%f_o4,%f_o5,%f_o6,%f_o7};")
        skip = self.lbl("qt_m")
        e(f"    setp.eq.u32 %p_l0, %r_lane, 0; @!%p_l0 bra {skip};")
        e("    mul.wide.u32 %rd_w4, %r_wid, 4; add.u64 %rd_smm, %rd_sm, %rd_w4; st.shared.f32 [%rd_smm+8192], %f_m; st.shared.f32 [%rd_smm+8224], %f_l;")
        e(f"{skip}:")
        e("    bar.sync 0; ld.shared.f32 %f_gm, [%rd_sm+8192];")
        for w in range(1, 8):
            e(f"    ld.shared.f32 %f_t, [%rd_sm+{8192+w*4}]; max.f32 %f_gm, %f_gm, %f_t;")
        e("    mov.f32 %f_gl, 0f00000000; mov.f32 %f_go, 0f00000000; mul.wide.u32 %rd_t4, %r_tid, 4; add.u64 %rd_od, %rd_sm, %rd_t4;")
        for w in range(8):
            e(f"    ld.shared.f32 %f_mw, [%rd_sm+{8192+w*4}]; ld.shared.f32 %f_lw, [%rd_sm+{8224+w*4}]; ld.shared.f32 %f_ow, [%rd_od+{w*1024}];")
            e("    sub.f32 %f_d, %f_mw, %f_gm; mul.f32 %f_d, %f_d, 0f3FB8AA3B; ex2.approx.ftz.f32 %f_sc, %f_d;")
            e("    fma.rn.f32 %f_gl, %f_lw, %f_sc, %f_gl; fma.rn.f32 %f_go, %f_ow, %f_sc, %f_go;")
        e("    rcp.approx.ftz.f32 %f_invl, %f_gl; mul.f32 %f_go, %f_go, %f_invl;")
        e("    add.u64 %rd_gp, %rd_G, %rd_qh; add.u64 %rd_gp, %rd_gp, %rd_t4; ld.global.f32 %f_gv, [%rd_gp];")
        self.emit_fast_sigmoid("%f_sg", "%f_gv")
        e("    mul.f32 %f_go, %f_go, %f_sg; cvt.rn.f16.f32 %h_out, %f_go;")
        e("    mad.lo.u32 %r_oi, %r_qhb, 256, %r_tid; mul.wide.u32 %rd_oo, %r_oi, 2; add.u64 %rd_outp, %rd_Out, %rd_oo; st.global.u16 [%rd_outp], %h_out;")
        ret = self.lbl("qt_r")
        e(f"    setp.ge.u32 %p_nz, %r_tid, 128; @%p_nz bra {ret};")
        e(f"    ld.param.u64 %rd_ZB, [p_ZeroBO]; setp.eq.u64 %p_zbn, %rd_ZB, 0; @%p_zbn bra {ret};")
        e("    mad.lo.u32 %r_zi2, %r_m, 2048, %r_tid; mad.lo.u32 %r_zi2, %r_qh, 128, %r_zi2;")
        e("    mul.wide.u32 %rd_zo2, %r_zi2, 4; add.u64 %rd_zp2, %rd_ZB, %rd_zo2; st.global.f32 [%rd_zp2], 0f00000000;")
        e(f"{ret}:")
        e("    ret;")
        self.end_kernel()

    def emit_qsa_kv_compact_path(self):
        """Grid (2). Moves K and V of WinPath[i] from slot Pos0 + WinPath[i] to slot Pos0 + i.

        Each thread loads all its sources before its first store, so overlapping moves are safe.
        """
        self.begin_kernel(_entry("qsa_kv_compact_path", _u64("p_KCache", "p_VCache", "p_WinPath") + [("u32", "p_Pos0"), ("u32", "p_NAcc")], 256))
        e = self.emit
        _load_params(self, (("%rd_KC", "p_KCache"), ("%rd_VC", "p_VCache"), ("%rd_WP", "p_WinPath"), ("%r_pos0", "p_Pos0"), ("%r_N", "p_NAcc")))
        e("    mov.u32 %r_kvh, %ctaid.x; mov.u32 %r_tid, %tid.x; mad.lo.u32 %r_c, %r_kvh, 256, %r_tid; mul.wide.u32 %rd_o, %r_c, 2;")
        e("    mul.wide.u32 %rd_po, %r_pos0, 1024; add.u64 %rd_o, %rd_o, %rd_po; add.u64 %rd_kb, %rd_KC, %rd_o; add.u64 %rd_vb, %rd_VC, %rd_o;")
        for i in range(TREE_MAX_M):
            e(f"    mov.u32 %r_s{i}, {i}; setp.gt.u32 %p_x, %r_N, {i};")
            e(f"    @%p_x ld.global.ca.u32 %r_s{i}, [%rd_WP+{i*4}];")
        for i in range(TREE_MAX_M):
            e(f"    setp.ne.u32 %p_c{i}, %r_s{i}, {i}; mul.wide.u32 %rd_o, %r_s{i}, 1024; add.u64 %rd_a, %rd_kb, %rd_o; add.u64 %rd_b, %rd_vb, %rd_o;")
            e(f"    @%p_c{i} ld.global.u16 %h_k{i}, [%rd_a];")
            e(f"    @%p_c{i} ld.global.u16 %h_v{i}, [%rd_b];")
        for i in range(TREE_MAX_M):
            e(f"    @%p_c{i} st.global.u16 [%rd_kb+{i*1024}], %h_k{i};")
            e(f"    @%p_c{i} st.global.u16 [%rd_vb+{i*1024}], %h_v{i};")
        e("    ret;")
        self.end_kernel()
