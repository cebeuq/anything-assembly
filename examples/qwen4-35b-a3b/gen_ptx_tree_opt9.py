"""OPT-9 calibrated, expert-aware Lattice-DDTree builder for PTXBuilder, plus a bit-faithful pure-Python simulator.

Mix TreeOpt9Mixin into PTXBuilder (gen_ptx_batch_sm86.py) and call emit_all_tree_opt9(). The module imports only the
stdlib and gen_ptx_tree_spec (which imports nothing), so it works with a plain import and with runpy.run_path.

df_lattice_build_m16_cal takes the 18 params of df_lattice_build_m16 unchanged, then:
  19 p_beta_log      f32  scale on the DFlash2 candidate logits cand_vals (temperature; fixes over/under-confidence)
  20 p_beta_bilin    f32  scale on the bilinear CandidateSelector transition score
  21 p_c_tok_branch  f32  marginal cost of a sibling branch node; p_c_tok stays the cost of a first child (new depth)
  22 p_p_tail_out    u64  -> f32: max path probability over selected depth-7 nodes (0 if none). NULL skips the store.
  23 p_exp_gain_out  u64  -> f32: E_m = 1 + sum of selected path probabilities (bonus token included). NULL skips.

Changes against df_lattice_build_m16 (everything else, including the DFS preorder output, is the same code):
  * score[c] = beta_log * cand_vals[s, c] + beta_bilin * bilinear(parent, s, c).
  * A pop takes the admissible entry with the largest p * w (ties: lower key). w = c_tok / c_tok_branch when the parent
    already has a child, else 1; w = 1 when either cost is <= 0. So the greedy order is benefit per unit cost.
  * It keeps the node iff p * C > E * c_m (always the first child; never stops when c_tok <= 0), where c_m is the node's
    own marginal cost; C grows by c_m.
With beta_log = beta_bilin = 1 and c_tok_branch = c_tok every value is bit-identical to df_lattice_build_m16:
x * 1.0 is exact, c_tok / c_tok is exactly 1.0, the new multiplies are .rn (never contracted), and ul + 1.0 * d == ul + d.

simulate_lattice_m16_cal() replays the same algorithm with IEEE f32 rounding at every step and the kernel's exact
summation order (butterfly halving, warp order 0..7), so it reproduces the kernel's tree for calibration of
(beta_log, beta_bilin, c_base, c_tok, c_tok_branch) on recorded DFlash2 traces. Only ex2.approx/rcp.approx are modeled
as correctly rounded, so a GPU tree can differ only where two candidates tie to within ~2 ulp.
"""

from __future__ import annotations

import math as _math
import os as _os
import re as _re
import struct as _struct
import sys as _sys
from array import array as _array

_HERE = _os.path.dirname(_os.path.abspath(__file__))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)

from gen_ptx_tree_spec import (  # noqa: E402
    EOS_IDS,
    NONE,
    TOPK_DEEP,
    TOPK_ROOT,
    TREE_MAX_BRANCH,
    TREE_MAX_DEPTH,
    TREE_MAX_M,
    VOCAB,
    _entry,
    _load_params,
    _nibble,
    _u64,
)

NONE_U32 = 0xFFFFFFFF
LATTICE_SMEM = 1424  # PART[16][8] f32 @0, CTRL @512, CIDS[7][16] @528, CVAL[7][16] @976
_PART, _CTRL, _CIDS, _CVAL = 0, 512, 528, 976
_LOG2E = "0f3FB8AA3B"

LATTICE_BASE_PARAMS = _u64(
    "p_hp", "p_sel_pred", "p_sel_succ", "p_cand_vals", "p_cand_ids", "p_anchor_ptr",
    "p_tree_toks", "p_tree_parent", "p_tree_depth", "p_tree_ancmask", "p_tree_save_slot", "p_tree_load_slot",
    "p_spine_out", "p_out_m") + [("u32", "p_m_max"), ("u32", "p_max_branches"), ("f32", "p_c_base"), ("f32", "p_c_tok")]
LATTICE_CAL_PARAMS = LATTICE_BASE_PARAMS + [
    ("f32", "p_beta_log"), ("f32", "p_beta_bilin"), ("f32", "p_c_tok_branch"), ("u64", "p_p_tail_out"),
    ("u64", "p_exp_gain_out")]

# Engine meta layout (u32 words): toks 0, parent 16, depth 32, ancmask 48, save 64, load 80, spine 96..102, out_m 103.
META_WORDS = 104


def _take_better3(b):
    """(f_c0, r_c0, f_q0) <- better of itself and (f_c1, r_c1, f_q1). Higher value wins, ties go to the lower key."""
    b.emit("    setp.gt.f32 %p_gt, %f_c1, %f_c0; setp.eq.f32 %p_eq, %f_c1, %f_c0;")
    b.emit("    setp.lt.and.u32 %p_eq, %r_c1, %r_c0, %p_eq; or.pred %p_sw, %p_gt, %p_eq;")
    b.emit("    selp.f32 %f_c0, %f_c1, %f_c0, %p_sw; selp.b32 %r_c0, %r_c1, %r_c0, %p_sw; selp.f32 %f_q0, %f_q1, %f_q0, %p_sw;")


class TreeOpt9Mixin:
    def emit_all_tree_opt9(self):
        self.emit_df_lattice_build_m16_cal()

    def emit_df_lattice_build_m16_cal(self):
        """Grid (1), block 256. df_lattice_build_m16 with calibrated scores and branch-aware costs. See module doc."""
        PART, CTRL, CIDS, CVAL = _PART, _CTRL, _CIDS, _CVAL
        self.begin_kernel(_entry("df_lattice_build_m16_cal", LATTICE_CAL_PARAMS, 256), smem_bytes=LATTICE_SMEM)
        e = self.emit
        loop, expand, no_expand, done, ret = (self.lbl(p) for p in ("lc_l", "lc_x", "lc_n", "lc_d", "lc_r"))
        _load_params(self, (("%rd_hp", "p_hp"), ("%rd_pred", "p_sel_pred"), ("%rd_succ", "p_sel_succ"),
                            ("%rd_cv", "p_cand_vals"), ("%rd_ci", "p_cand_ids"), ("%rd_anc", "p_anchor_ptr"),
                            ("%r_mmax", "p_m_max"), ("%r_mbr", "p_max_branches")))
        e("    ld.param.f32 %f_cb, [p_c_base]; ld.param.f32 %f_ct, [p_c_tok];")
        e("    ld.param.f32 %f_bl, [p_beta_log]; ld.param.f32 %f_bb, [p_beta_bilin]; ld.param.f32 %f_ctb, [p_c_tok_branch];")
        # Sibling weight w = c_tok / c_tok_branch (exactly 1.0 when equal), or 1.0 when either cost is <= 0 or NaN.
        e("    div.rn.f32 %f_wb, %f_ct, %f_ctb; setp.gt.f32 %p_x, %f_ct, 0f00000000; setp.gt.and.f32 %p_x, %f_ctb, 0f00000000, %p_x;")
        e("    selp.f32 %f_wb, %f_wb, 0f3F800000, %p_x;")
        e(f"    max.u32 %r_mmax, %r_mmax, 1; min.u32 %r_mmax, %r_mmax, {TREE_MAX_M}; min.u32 %r_mbr, %r_mbr, {TREE_MAX_BRANCH};")
        e("    mov.u32 %r_tid, %tid.x; and.b32 %r_lane, %r_tid, 31; shr.u32 %r_wid, %r_tid, 5; add.u32 %r_lane2, %r_lane, 32;")
        e("    setp.eq.u32 %p_t0, %r_tid, 0; and.b32 %r_t, %r_lane, 1; setp.eq.u32 %p_even, %r_t, 0;")
        for off in (16, 8, 4, 2):
            e(f"    and.b32 %r_t, %r_lane, {off}; setp.ne.u32 %p_hi{off}, %r_t, 0;")
        e("    mov.u64 %rd_sm, smem; mul.wide.u32 %rd_t4, %r_tid, 4; mul.wide.u32 %rd_t2, %r_tid, 2; add.u64 %rd_a, %rd_hp, %rd_t4;")
        for s in range(7):
            e(f"    ld.global.f32 %f_hp{s}, [%rd_a+{s*1024}];")
        e("    mul.wide.u32 %rd_o, %r_lane, 16; mul.wide.u32 %rd_wo, %r_wid, 4; add.u64 %rd_pw, %rd_sm, %rd_o; add.u64 %rd_pw, %rd_pw, %rd_wo;")
        e("    and.b32 %r_c, %r_lane, 15; mul.wide.u32 %rd_o, %r_c, 32; add.u64 %rd_pr, %rd_sm, %rd_o; mul.wide.u32 %rd_c4, %r_c, 4;")

        stage = self.lbl("lc_s")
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
        e("    mov.f32 %f_esum, 0f3F800000; add.f32 %f_cost, %f_cb, %f_ct; mov.f32 %f_npr, 0f3F800000;")
        e(f"    mov.u32 %r_nt, %r_anc; mov.u32 %r_np, {NONE}; mov.u32 %r_nd, 0;")
        e("    setp.eq.u32 %p_x, %r_lane, 0; selp.b32 %r_na, 1, 0, %p_x;")
        e("    mov.u32 %r_xi, 0; mov.u32 %r_xt, %r_anc; mov.u32 %r_xs, 0; mov.f32 %f_xp, 0f3F800000;")
        e(f"    setp.ne.u32 %p_do, %r_anc, {EOS_IDS[0]}; setp.ne.and.u32 %p_do, %r_anc, {EOS_IDS[1]}, %p_do;")
        e(f"    setp.lt.and.u32 %p_do, %r_anc, {VOCAB}, %p_do; setp.gt.and.u32 %p_do, %r_mmax, 1, %p_do;")
        e(f"    bra {expand};")

        # ---- Pop the admissible entry with the largest p * w. Key = slot:3 | tok:18 | entry:6 | parent:4.
        e(f"{loop}:")
        e(f"    setp.ge.u32 %p_x, %r_cnt, %r_mmax; @%p_x bra {done};")
        for i in (0, 1):
            e(f"    and.b32 %r_par, %r_k{i}, 15; shl.b32 %r_psh, %r_par, 2;")
            _nibble(self, "%r_cn", "%r_psh")
            e(f"    setp.ge.f32 %p_a, %f_e{i}, 0f00000000; setp.le.and.u32 %p_a, %r_rk{i}, %r_cn, %p_a;")
            e("    setp.ne.u32 %p_b, %r_cn, 1; setp.lt.or.u32 %p_b, %r_nbr, %r_mbr, %p_b; and.pred %p_a, %p_a, %p_b;")
            # A sibling branch (parent already has a child) is ranked by p * c_tok / c_tok_branch.
            e(f"    setp.ne.u32 %p_b, %r_cn, 0; mul.rn.f32 %f_v, %f_e{i}, %f_wb; selp.f32 %f_v, %f_v, %f_e{i}, %p_b;")
            e(f"    selp.f32 %f_c{i}, %f_v, 0fBF800000, %p_a; selp.f32 %f_q{i}, %f_e{i}, 0fBF800000, %p_a; selp.b32 %r_c{i}, %r_k{i}, {NONE}, %p_a;")
        _take_better3(self)
        for off in (16, 8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_c1, %f_c0, {off}, 31, 0xffffffff; shfl.sync.bfly.b32 %r_c1, %r_c0, {off}, 31, 0xffffffff;")
            e(f"    shfl.sync.bfly.b32 %f_q1, %f_q0, {off}, 31, 0xffffffff;")
            _take_better3(self)
        e(f"    @%p_t0 st.shared.f32 [%rd_sm+{CTRL}], %f_q0;")
        e(f"    @%p_t0 st.shared.u32 [%rd_sm+{CTRL+4}], %r_c0;")
        e(f"    bar.sync 0; ld.shared.f32 %f_xp, [%rd_sm+{CTRL}]; ld.shared.u32 %r_key, [%rd_sm+{CTRL+4}];")
        e(f"    setp.ge.f32 %p_x, %f_xp, 0f00000000; @!%p_x bra {done};")
        # Keep iff p_m * C > E * c_m, c_m = this node's marginal cost (always keep M>=2; c_tok<=0 disables).
        e("    and.b32 %r_par, %r_key, 15; shl.b32 %r_psh, %r_par, 2;")
        _nibble(self, "%r_cn", "%r_psh")
        e("    setp.ne.u32 %p_b, %r_cn, 0; selp.f32 %f_cm, %f_ctb, %f_ct, %p_b;")
        e("    mul.f32 %f_lhs, %f_xp, %f_cost; mul.f32 %f_rhs, %f_esum, %f_cm;")
        e("    setp.gt.f32 %p_kp, %f_lhs, %f_rhs; setp.eq.or.u32 %p_kp, %r_cnt, 1, %p_kp;")
        e(f"    setp.le.or.f32 %p_kp, %f_ct, 0f00000000, %p_kp; @!%p_kp bra {done};")
        e("    add.f32 %f_esum, %f_esum, %f_xp; add.f32 %f_cost, %f_cost, %f_cm;")

        e("    shr.u32 %r_id, %r_key, 4; and.b32 %r_id, %r_id, 63;")
        e("    shr.u32 %r_xt, %r_key, 10; and.b32 %r_xt, %r_xt, 0x3FFFF; shr.u32 %r_xs, %r_key, 28; add.u32 %r_xs, %r_xs, 1;")
        e("    setp.eq.u32 %p_x, %r_id, %r_lane; selp.f32 %f_e0, 0fBF800000, %f_e0, %p_x;")
        e("    setp.eq.u32 %p_x, %r_id, %r_lane2; selp.f32 %f_e1, 0fBF800000, %f_e1, %p_x;")
        e("    setp.eq.u32 %p_x, %r_cn, 1; selp.b32 %r_t, 1, 0, %p_x; add.u32 %r_nbr, %r_nbr, %r_t;")
        e("    shl.b64 %rd_o, %rd_one, %r_psh; add.u64 %rd_cc, %rd_cc, %rd_o;")
        e("    mov.u32 %r_xi, %r_cnt; add.u32 %r_cnt, %r_cnt, 1;")
        e("    shfl.sync.idx.b32 %r_pa, %r_na, %r_par, 31, 0xffffffff; mov.u32 %r_one, 1; shl.b32 %r_t, %r_one, %r_xi; or.b32 %r_pa, %r_pa, %r_t;")
        e("    setp.eq.u32 %p_x, %r_lane, %r_xi; selp.b32 %r_nt, %r_xt, %r_nt, %p_x; selp.b32 %r_np, %r_par, %r_np, %p_x;")
        e("    selp.b32 %r_nd, %r_xs, %r_nd, %p_x; selp.b32 %r_na, %r_pa, %r_na, %p_x; selp.f32 %f_npr, %f_xp, %f_npr, %p_x;")
        e(f"    setp.ne.u32 %p_do, %r_xt, {EOS_IDS[0]}; setp.ne.and.u32 %p_do, %r_xt, {EOS_IDS[1]}, %p_do;")
        e(f"    setp.lt.and.u32 %p_do, %r_xs, {TREE_MAX_DEPTH}, %p_do; setp.lt.and.u32 %p_do, %r_cnt, %r_mmax, %p_do;")

        # ---- Expand node xi (token xt) at slot xs: score[c] = bl * cand_vals[xs, c] + bb * sum_r pred*hp*succ.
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
        e("    mul.rn.f32 %f_ul, %f_ul, %f_bl; mul.rn.f32 %f_bz, %f_d0, %f_bb;")
        e(f"    add.f32 %f_sc, %f_ul, %f_bz; setp.lt.u32 %p_val, %r_cid, {VOCAB}; selp.f32 %f_sc, %f_sc, 0fFF800000, %p_val;")
        e("    mov.f32 %f_mx, %f_sc; mov.u32 %r_rank, 0;")
        for off in (8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_sh, %f_mx, {off}, 31, 0xffffffff; max.f32 %f_mx, %f_mx, %f_sh;")
        e(f"    sub.f32 %f_ex, %f_sc, %f_mx; mul.f32 %f_ex, %f_ex, {_LOG2E}; ex2.approx.ftz.f32 %f_ex, %f_ex; mov.f32 %f_sum, %f_ex;")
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
        e(f"    bar.sync 0; bra {loop};")

        # ---- Telemetry, then the DFS preorder of df_lattice_build_m16 unchanged. Warp 0 only.
        e(f"{done}:")
        e(f"    setp.ne.u32 %p_x, %r_wid, 0; @%p_x bra {ret};")
        e(f"    setp.lt.u32 %p_tv, %r_lane, %r_cnt; setp.eq.and.u32 %p_tv, %r_nd, {TREE_MAX_DEPTH}, %p_tv; selp.f32 %f_tl, %f_npr, 0f00000000, %p_tv;")
        for off in (16, 8, 4, 2, 1):
            e(f"    shfl.sync.bfly.b32 %f_sh, %f_tl, {off}, 31, 0xffffffff; max.f32 %f_tl, %f_tl, %f_sh;")
        e("    ld.param.u64 %rd_tl, [p_p_tail_out]; setp.ne.u64 %p_w, %rd_tl, 0; and.pred %p_w, %p_w, %p_t0;")
        e("    @%p_w st.global.f32 [%rd_tl], %f_tl;")
        e("    ld.param.u64 %rd_eg, [p_exp_gain_out]; setp.ne.u64 %p_w, %rd_eg, 0; and.pred %p_w, %p_w, %p_t0;")
        e("    @%p_w st.global.f32 [%rd_eg], %f_esum;")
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


class StandalonePTXBuilder:
    """Minimal copy of gen_ptx_batch_sm86._BasePTXBuilder, so this file can emit and test PTX without the driver."""

    def __init__(self):
        self.out = [".version 8.0", ".target sm_86", ".address_size 64", ""]
        self._lbl = 0
        self._body = []

    def lbl(self, p="L"):
        self._lbl += 1
        return f"${p}_{self._lbl}"

    def emit(self, s):
        self._body.append(s)

    def begin_kernel(self, header_lines, smem_bytes=0):
        self._header = header_lines
        self._smem = smem_bytes
        self._body = []

    def end_kernel(self):
        regs = {"b16": set(), "b32": set(), "b64": set(), "f32": set(), "pred": set()}
        kinds = {"h": "b16", "r": "b32", "rd": "b64", "f": "f32", "p": "pred"}
        for line in self._body:
            for m in _re.finditer(r"%(h|r|rd|f|p)_[A-Za-z0-9_]+", line):
                regs[kinds[m.group(1)]].add(m.group(0))
        self.out.extend(self._header)
        if self._smem > 0:
            self.out.append(f"    .shared .align 16 .b8 smem[{self._smem}];")
        for ty in ("b16", "b32", "b64", "f32", "pred"):
            if regs[ty]:
                self.out.append(f"    .reg .{ty} {', '.join(sorted(regs[ty]))};")
        self.out.extend(self._body)
        self.out.append("}\n")

    def build(self):
        return "\n".join(self.out)


def build_tree_opt9_ptx(include_base: bool = False) -> str:
    """PTX module with df_lattice_build_m16_cal (and df_lattice_build_m16 first when include_base)."""
    if include_base:
        from gen_ptx_tree_spec import TreeSpecMixin

        class _B(TreeOpt9Mixin, TreeSpecMixin, StandalonePTXBuilder):
            pass

        b = _B()
        b.emit_df_lattice_build_m16()
    else:
        class _B(TreeOpt9Mixin, StandalonePTXBuilder):  # type: ignore[no-redef]
            pass

        b = _B()
    b.emit_all_tree_opt9()
    return b.build()


# ---------------------------------------------------------------------------------------------------------------------
# Pure-Python simulator. Every f32 operation is rounded like the kernel's.

_FA = _array("f", [0.0])
_FTZ_MIN = 2.0 ** -126
_LOG2E_F = _struct.unpack("<f", (0x3FB8AA3B).to_bytes(4, "little"))[0]


def _f32(x: float) -> float:
    _FA[0] = x
    return _FA[0]


def _ftz(x: float) -> float:
    return 0.0 * x if (x == x and abs(x) < _FTZ_MIN) else x


def ex2_approx_ftz(x: float) -> float:
    """ex2.approx.ftz.f32 modeled as the correctly rounded 2^x (hardware: <= 2 ulp), with flush-to-zero."""
    x = _ftz(x)
    if x != x:
        return x
    try:
        return _ftz(_f32(2.0 ** x))
    except OverflowError:
        return float("inf")


def rcp_approx_ftz(x: float) -> float:
    """rcp.approx.ftz.f32 modeled as the correctly rounded 1/x, with flush-to-zero."""
    x = _ftz(x)
    if x == 0.0:
        return _math.copysign(float("inf"), x)
    return _ftz(_f32(1.0 / x))


def _fmax(a: float, b: float) -> float:
    if a != a:
        return b
    if b != b:
        return a
    return a if a > b else b


def bf16_round(x: float) -> float:
    """Truncate an f32 to the bf16 the tables hold (the kernel widens bf16 by shifting left 16)."""
    u = _struct.unpack("<I", _struct.pack("<f", _f32(x)))[0] & 0xFFFF0000
    return _struct.unpack("<f", _struct.pack("<I", u))[0]


def lattice_bilinear_f32(hp_row, pred_row, succ_rows) -> list[float]:
    """sum_r pred[r] * hp[r] * succ_c[r] for 16 candidates, in the kernel's exact f32 order.

    Thread r = 32 * warp + lane: ctx = pred * hp, d_c = ctx * succ_c; recursive-halving butterfly within the warp leaves
    candidate lane >> 1 on each lane pair, the pair is summed, and the 8 warp partials are added in warp order.
    """
    ctx = [_f32(_f32(pred_row[r]) * _f32(hp_row[r])) for r in range(256)]
    parts = [[0.0] * 8 for _ in range(16)]
    for w in range(8):
        d = [[_f32(ctx[32 * w + lane] * succ_rows[c][32 * w + lane]) for c in range(16)] for lane in range(32)]
        for off, n in ((16, 8), (8, 4), (4, 2), (2, 1)):
            sent = []
            for lane in range(32):
                row = d[lane]
                if lane & off:
                    sent.append(row[:n])
                    row[:n] = row[n : 2 * n]
                else:
                    sent.append(row[n : 2 * n])
            for lane in range(32):
                row, src = d[lane], sent[lane ^ off]
                for i in range(n):
                    row[i] = _f32(row[i] + src[i])
        for c in range(16):
            parts[c][w] = _f32(d[2 * c][0] + d[2 * c + 1][0])
    out = []
    for c in range(16):
        t = parts[c][0]
        for w in range(1, 8):
            t = _f32(t + parts[c][w])
        out.append(t)
    return out


def make_bilinear_fn(hp, sel_pred, sel_succ, cand_ids, cache: dict | None = None):
    """Memoized bilin(parent_tok, slot) -> 16 f32 scores from hp[7][256] and bf16-valued table rows.

    sel_pred / sel_succ map a token id to 256 floats (a dict, list or array of rows). Pass the same ``cache`` dict to
    many simulate_lattice_m16_cal calls to make parameter sweeps cost milliseconds.
    """
    ids = _flat(cand_ids, _u32)
    zero = [0.0] * 256
    memo = {} if cache is None else cache

    def bilin(parent_tok: int, slot: int) -> list[float]:
        key = (parent_tok, slot)
        if key not in memo:
            succ = [sel_succ[t] if t < VOCAB else zero for t in ids[16 * slot : 16 * slot + 16]]
            memo[key] = lattice_bilinear_f32(hp[slot], sel_pred[parent_tok], succ)
        return memo[key]

    return bilin


def _u32(v) -> int:
    return int(v) & NONE_U32


def _flat(x, cast):
    if len(x) == 7 and hasattr(x[0], "__len__"):
        x = [v for row in x for v in row]
    if len(x) != 112:
        raise ValueError("expected 7 x 16 = 112 entries")
    return [cast(v) for v in x]


def simulate_lattice_m16_cal(
    anchor: int,
    cand_vals,
    cand_ids,
    *,
    bilin=None,
    m_max: int = 12,
    max_branches: int = 2,
    c_base: float = 6.8,
    c_tok: float = 0.5,
    beta_log: float = 1.0,
    beta_bilin: float = 1.0,
    c_tok_branch: float | None = None,
) -> dict:
    """Run df_lattice_build_m16_cal on the host. ``c_tok_branch=None`` means c_tok (the df_lattice_build_m16 case).

    cand_vals / cand_ids: 7 x 16 (or flat 112) DFlash2 top-16 logits and token ids per slot.
    bilin(parent_tok, slot) -> 16 bilinear scores (make_bilinear_fn); None means 0 (logits only).
    Returns the kernel outputs (``meta`` is the engine's u32[104] d_tree_meta image) plus ``p_tail``, ``exp_gain`` and
    per-node path probabilities in preorder (``node_prob``).
    """
    vals, ids = [_f32(v) for v in _flat(cand_vals, float)], _flat(cand_ids, _u32)
    mmax = min(max(int(m_max), 1), TREE_MAX_M)
    mbr = min(int(max_branches), TREE_MAX_BRANCH)
    cb, ct = _f32(c_base), _f32(c_tok)
    ctb = ct if c_tok_branch is None else _f32(c_tok_branch)
    bl, bb = _f32(beta_log), _f32(beta_bilin)
    w = _f32(ct / ctb) if (ct > 0.0 and ctb > 0.0) else 1.0
    anc = int(anchor) & NONE_U32

    ep, ek, erk = [-1.0] * 64, [NONE_U32] * 64, [0] * 64
    cnt, nbr, fe = 1, 0, 0
    cc = [0] * 16
    esum, cost = 1.0, _f32(cb + ct)
    nt, npar, nd, na, npr = [anc] * 32, [NONE_U32] * 32, [0] * 32, [1] + [0] * 31, [1.0] * 32
    xi, xt, xs, xp = 0, anc, 0, 1.0
    do = anc not in EOS_IDS and anc < VOCAB and mmax > 1

    while True:
        if do:
            row_v, row_i = vals[16 * xs : 16 * xs + 16], ids[16 * xs : 16 * xs + 16]
            bil = bilin(xt, xs) if bilin is not None else [0.0] * 16
            sc = []
            for c in range(16):
                s = _f32(_f32(row_v[c] * bl) + _f32(_f32(bil[c]) * bb))
                sc.append(s if row_i[c] < VOCAB else float("-inf"))
            mx = sc[0]
            for s in sc[1:]:
                mx = _fmax(mx, s)
            ex = [ex2_approx_ftz(_f32(_f32(s - mx) * _LOG2E_F)) for s in sc]
            sums = ex[:]
            for off in (8, 4, 2, 1):
                sums = [_f32(sums[lane] + sums[lane ^ off]) for lane in range(16)]
            r = rcp_approx_ftz(sums[0])
            prob = [_f32(xp * _f32(v * r)) for v in ex]
            rank = [sum(1 for o in range(16) if o != c and (sc[o] > sc[c] or (sc[o] == sc[c] and row_i[o] < row_i[c])))
                    for c in range(16)]
            root = xi == 0
            for k in range(TOPK_ROOT):
                lanes = [c for c in range(16) if rank[c] == k and row_i[c] < VOCAB]
                if not lanes or (k >= TOPK_DEEP and not root):
                    continue
                src = lanes[0]
                eid = fe + k
                ep[eid], ek[eid], erk[eid] = prob[src], (xs << 28) | (row_i[src] << 10) | (eid << 4) | xi, k
            fe += TOPK_ROOT if root else TOPK_DEEP
        if cnt >= mmax:
            break
        best = None
        for eid in range(64):
            cn = cc[ek[eid] & 15]
            if not (ep[eid] >= 0.0 and erk[eid] <= cn and (cn != 1 or nbr < mbr)):
                continue
            v = _f32(ep[eid] * w) if cn != 0 else ep[eid]
            if best is None or v > best[0] or (v == best[0] and ek[eid] < best[1]):
                best = (v, ek[eid], ep[eid])
        if best is None:
            break
        key, xp = best[1], best[2]
        par = key & 15
        cn = cc[par]
        cm = ctb if cn != 0 else ct
        if not (_f32(xp * cost) > _f32(esum * cm) or cnt == 1 or ct <= 0.0):
            break
        esum, cost = _f32(esum + xp), _f32(cost + cm)
        eid, xt, xs = (key >> 4) & 63, (key >> 10) & 0x3FFFF, (key >> 28) + 1
        ep[eid] = -1.0
        nbr += cn == 1
        cc[par] += 1
        xi, cnt = cnt, cnt + 1
        nt[xi], npar[xi], nd[xi], na[xi], npr[xi] = xt, par, xs, na[par] | (1 << xi), xp
        do = xt not in EOS_IDS and xs < TREE_MAX_DEPTH and cnt < mmax

    return _finalize(anc, cnt, cc, nt, npar, nd, na, npr, esum)


def _finalize(anc, cnt, cc, nt, npar, nd, na, npr, esum) -> dict:
    """DFS preorder renumbering, save/load slots and spine, exactly as warp 0 of the kernel computes them."""
    valid = [i < cnt for i in range(16)]
    pos = []
    for i in range(16):
        if not valid[i]:
            pos.append(i)
            continue
        p = 0
        for x in range(1, 16):
            j = i ^ x
            aj = na[j]
            oj, oi = aj & ~na[i] & NONE_U32, na[i] & ~aj & NONE_U32
            xd = oi | oj
            xd &= (-xd) & NONE_U32
            xd &= aj
            p += bool(((xd != 0 and oi != 0) or oj == 0) and aj != 0)
        pos.append(p)
    br = [cc[i] >= 2 for i in range(16)]
    pb = [pos[i] | (256 if br[i] else 0) for i in range(16)]
    am, sv = [], []
    for i in range(16):
        a, s = 1 << pos[i], 0
        for x in range(1, 16):
            j = i ^ x
            a |= ((na[i] >> j) & 1) << (pb[j] & 31)
            s += pb[j] >= 256 and (pb[j] & 31) < pos[i]
        am.append(a)
        sv.append(s if br[i] else NONE_U32)
    toks, parent, depth, anc_m, save, load = ([0] * 16 for _ in range(6))
    node_prob = [0.0] * 16
    for i in range(16):
        if valid[i]:
            src = npar[i] & 31
            pp, ps = (pos[src], sv[src]) if src < 16 else (src, NONE_U32)  # lanes >= 16: pos = lane, never branch
            ls = ps if (i != 0 and ((pp + 1) & NONE_U32) != pos[i]) else NONE_U32
            pp = pp if i != 0 else NONE_U32
            row = (nt[i], pp, nd[i], am[i], sv[i], ls)
            node_prob[pos[i]] = npr[i]
        else:
            row = (anc, 0, 1, 1, NONE_U32, NONE_U32)
        toks[pos[i]], parent[pos[i]], depth[pos[i]], anc_m[pos[i]], save[pos[i]], load[pos[i]] = row
    sp = [i for i in range(16) if valid[i] and pos[i] == nd[i]]
    spine = [0] * 7
    for i in sp:
        if nd[i]:
            spine[nd[i] - 1] = nt[i]
    p_tail = 0.0
    for i in range(16):
        if valid[i] and nd[i] == TREE_MAX_DEPTH:
            p_tail = _fmax(p_tail, npr[i])
    meta = toks + parent + depth + anc_m + save + load + spine + [cnt]
    return {"out_m": cnt, "toks": toks, "parent": parent, "depth": depth, "ancmask": anc_m, "save_slot": save,
            "load_slot": load, "spine": spine, "p_tail": p_tail, "exp_gain": esum, "node_prob": node_prob[:cnt],
            "n_branch_nodes": sum(br[:cnt]), "meta": meta}


__all__ = [
    "LATTICE_BASE_PARAMS",
    "LATTICE_CAL_PARAMS",
    "LATTICE_SMEM",
    "META_WORDS",
    "StandalonePTXBuilder",
    "TreeOpt9Mixin",
    "bf16_round",
    "build_tree_opt9_ptx",
    "ex2_approx_ftz",
    "lattice_bilinear_f32",
    "make_bilinear_fn",
    "rcp_approx_ftz",
    "simulate_lattice_m16_cal",
]

if __name__ == "__main__":
    ptx = build_tree_opt9_ptx()
    out = _os.path.join(_HERE, "kernels_tree_opt9_sm86.ptx")
    with open(out, "w") as fh:
        fh.write(ptx)
    print(f"Wrote {out} ({len(ptx.splitlines())} lines)")
