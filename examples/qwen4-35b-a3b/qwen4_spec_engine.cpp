/*
 * Qwen4-35B-A3B Bare-Metal SM86 Engine
 * Base B=1 CUDA Graph + Deterministic mma.sync Verify + Aliased 2K/4K Prefill
 * + Sparse QSA Top-512 Indexer + MTP + DFlash2 + spec-lookup-places.
 * 100% hand-crafted SM86 PTX via CUDA Driver API. Zero PyTorch/vLLM/cuBLAS in the hot path.
 */
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <climits>
#include <cerrno>
#include <atomic>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <thread>
#include <chrono>

#define CU_CHECK(call) do { \
    CUresult _e = (call); \
    if (_e != CUDA_SUCCESS) { \
        const char* _s = nullptr; cuGetErrorString(_e, &_s); \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, _s ? _s : "?", __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static constexpr int MAX_M = 128;          // Fixed verify chunk cap (avoids blowing VRAM with shared verify snapshots)
static constexpr int MAX_CHUNKS = 512;     // Max legacy expert chunks (min(M*8, 256+M) <= 384 <= 512)
static constexpr uint32_t VOCAB_SIZE = 248320u;
static constexpr uint32_t VOCAB_NT = 31040u;
static constexpr uint32_t EOS_TOK_0 = 248044u;
static constexpr uint32_t EOS_TOK_1 = 248046u;
static constexpr uint32_t DF_MASK_TOK = 248077u;
static constexpr uint32_t QSA_SPARSE_CUTOFF = 2052u; // First cull at 1-based visible length n = 2052 (> 512*4 + 3)
static constexpr int SPEC_RESERVE = 8;                // Reserved KV/RoPE positions for speculative verification/DFlash2
static constexpr uint64_t PREFILL_VRAM_MARGIN_B = 500ULL * 1024ULL * 1024ULL;
static constexpr uint64_t MAX_SK_PARTIALS_B = (uint64_t)MAX_M * 264ULL * 32ULL * 4ULL; // 4,325,376 B (covers HC SK32 & 2048 SK4)
static constexpr size_t MAX_PREFILL_GRAPHS = 32;

// Tiny embedded SM86 utility PTX kernels (loaded via cuModuleLoadData):
//   - q4s_f32_to_f16:    cast [n] fp32 -> fp16 (used for QSA Q -> pf_qsa_fa2 if cubin lacks pf_f32_to_f16)
//   - q4s_unpack_bk_tok: decode lowest-ID-inverted BestKey u64 -> u32 tok + write list[idx] (single-sync MTP loop)
//   - q4s_df_trim_k:     on-device confidence-gated DFlash2 verify bucket trimming (k in {1,3,5,7} -> M in {2,4,6,8})
static const char* kUtilPtxSrc = R"PTX(
.version 8.0
.target sm_86
.address_size 64

.visible .entry q4s_f32_to_f16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r_i, %r_b, %r_t, %r_n;
    .reg .u64 %rd_s, %rd_d, %rd_o4, %rd_o2;
    .reg .f32 %f0;
    .reg .f16 %h0;
    ld.param.u64 %rd_s, [p_src];
    ld.param.u64 %rd_d, [p_dst];
    ld.param.u32 %r_n, [p_n];
    mov.u32 %r_b, %ctaid.x;
    mov.u32 %r_t, %tid.x;
    mad.lo.u32 %r_i, %r_b, 256, %r_t;
    setp.ge.u32 %p0, %r_i, %r_n;
    @%p0 bra $L_f2h_end;
    mul.wide.u32 %rd_o4, %r_i, 4;
    mul.wide.u32 %rd_o2, %r_i, 2;
    add.u64 %rd_s, %rd_s, %rd_o4;
    add.u64 %rd_d, %rd_d, %rd_o2;
    ld.global.f32 %f0, [%rd_s];
    cvt.rn.f16.f32 %h0, %f0;
    st.global.b16 [%rd_d], %h0;
$L_f2h_end:
    ret;
}

.visible .entry q4s_unpack_bk_tok(
    .param .u64 p_bk,
    .param .u64 p_tok,
    .param .u64 p_list,
    .param .u32 p_idx,
    .param .u32 p_vocab
) {
    .reg .pred %p_inv;
    .reg .u32 %r_lo, %r_not, %r_idx, %r_v;
    .reg .u64 %rd_bk, %rd_tok, %rd_lst, %rd_off;
    ld.param.u64 %rd_bk, [p_bk];
    ld.param.u64 %rd_tok, [p_tok];
    ld.param.u64 %rd_lst, [p_list];
    ld.param.u32 %r_idx, [p_idx];
    ld.param.u32 %r_v, [p_vocab];
    ld.global.u32 %r_lo, [%rd_bk];
    setp.ge.u32 %p_inv, %r_lo, %r_v;
    not.b32 %r_not, %r_lo;
    selp.u32 %r_lo, %r_not, %r_lo, %p_inv;
    st.global.u32 [%rd_tok], %r_lo;
    mul.wide.u32 %rd_off, %r_idx, 4;
    add.u64 %rd_lst, %rd_lst, %rd_off;
    st.global.u32 [%rd_lst], %r_lo;
    ret;
}

.visible .entry q4s_df_trim_k(
    .param .u64 p_cvals,
    .param .u64 p_cids,
    .param .u64 p_otoks,
    .param .u64 p_out_k,
    .param .f32 p_c1,
    .param .f32 p_c3,
    .param .f32 p_c5,
    .param .f32 p_c7
) {
    .reg .pred %p_sl, %p_cl, %p_gt, %p_eq, %p_fnd, %p_eos0, %p_eos1, %p_eos, %p_k1, %p_k3, %p_k5, %p_k7, %p_chk, %p_br;
    .reg .u32 %r_s, %r_c, %r_tok, %r_cid, %r_bk, %r_ck, %r_z, %r_one;
    .reg .u64 %rd_cv, %rd_ci, %rd_ot, %rd_ok, %rd_rv, %rd_ri, %rd_p, %rd_o;
    .reg .f32 %f_mx, %f_vc, %f_v, %f_sum, %f_d, %f_e, %f_ps, %f_inv, %f_prod, %f_exp, %f_bestr, %f_rate, %f_cost;
    .reg .f32 %f_c1, %f_c3, %f_c5, %f_c7;
    ld.param.u64 %rd_cv, [p_cvals];
    ld.param.u64 %rd_ci, [p_cids];
    ld.param.u64 %rd_ot, [p_otoks];
    ld.param.u64 %rd_ok, [p_out_k];
    ld.param.f32 %f_c1, [p_c1];
    ld.param.f32 %f_c3, [p_c3];
    ld.param.f32 %f_c5, [p_c5];
    ld.param.f32 %f_c7, [p_c7];
    mov.f32 %f_prod, 0f3F800000;
    mov.f32 %f_exp, 0f3F800000;
    mov.f32 %f_bestr, 0f00000000;
    mov.u32 %r_bk, 1;
    mov.u32 %r_z, 0;
    mov.u32 %r_one, 1;
    mov.u32 %r_s, 0;
$L_df_s:
    setp.ge.u32 %p_sl, %r_s, 7;
    @%p_sl bra $L_df_done;
    mul.wide.u32 %rd_o, %r_s, 4;
    add.u64 %rd_p, %rd_ot, %rd_o;
    ld.global.u32 %r_tok, [%rd_p];
    mul.wide.u32 %rd_o, %r_s, 64;
    add.u64 %rd_rv, %rd_cv, %rd_o;
    add.u64 %rd_ri, %rd_ci, %rd_o;
    mov.f32 %f_mx, 0fFF7FFFFF;
    mov.f32 %f_vc, 0fFF7FFFFF;
    setp.eq.u32 %p_fnd, %r_z, %r_one;
    mov.u32 %r_c, 0;
$L_df_c1:
    setp.ge.u32 %p_cl, %r_c, 16;
    @%p_cl bra $L_df_c1d;
    mul.wide.u32 %rd_o, %r_c, 4;
    add.u64 %rd_p, %rd_rv, %rd_o;
    ld.global.f32 %f_v, [%rd_p];
    add.u64 %rd_p, %rd_ri, %rd_o;
    ld.global.u32 %r_cid, [%rd_p];
    setp.gt.f32 %p_gt, %f_v, %f_mx;
    selp.f32 %f_mx, %f_v, %f_mx, %p_gt;
    setp.eq.u32 %p_eq, %r_cid, %r_tok;
    selp.f32 %f_vc, %f_v, %f_vc, %p_eq;
    or.pred %p_fnd, %p_fnd, %p_eq;
    add.u32 %r_c, %r_c, 1;
    bra $L_df_c1;
$L_df_c1d:
    selp.f32 %f_vc, %f_vc, %f_mx, %p_fnd;
    mov.f32 %f_sum, 0f00000000;
    mov.u32 %r_c, 0;
$L_df_c2:
    setp.ge.u32 %p_cl, %r_c, 16;
    @%p_cl bra $L_df_c2d;
    mul.wide.u32 %rd_o, %r_c, 4;
    add.u64 %rd_p, %rd_rv, %rd_o;
    ld.global.f32 %f_v, [%rd_p];
    sub.f32 %f_d, %f_v, %f_mx;
    mul.f32 %f_d, %f_d, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f_e, %f_d;
    add.f32 %f_sum, %f_sum, %f_e;
    add.u32 %r_c, %r_c, 1;
    bra $L_df_c2;
$L_df_c2d:
    sub.f32 %f_d, %f_vc, %f_mx;
    mul.f32 %f_d, %f_d, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f_e, %f_d;
    rcp.approx.ftz.f32 %f_inv, %f_sum;
    mul.f32 %f_ps, %f_e, %f_inv;
    mul.f32 %f_prod, %f_prod, %f_ps;
    add.f32 %f_exp, %f_exp, %f_prod;
    setp.eq.u32 %p_eos0, %r_tok, 248044;
    setp.eq.u32 %p_eos1, %r_tok, 248046;
    or.pred %p_eos, %p_eos0, %p_eos1;
    @%p_eos mov.f32 %f_prod, 0f00000000;
    setp.eq.u32 %p_k1, %r_s, 0;
    setp.eq.u32 %p_k3, %r_s, 2;
    setp.eq.u32 %p_k5, %r_s, 4;
    setp.eq.u32 %p_k7, %r_s, 6;
    or.pred %p_chk, %p_k1, %p_k3;
    or.pred %p_chk, %p_chk, %p_k5;
    or.pred %p_chk, %p_chk, %p_k7;
    @!%p_chk bra $L_df_sn;
    add.u32 %r_ck, %r_s, 1;
    mov.f32 %f_cost, %f_c7;
    selp.f32 %f_cost, %f_c1, %f_cost, %p_k1;
    selp.f32 %f_cost, %f_c3, %f_cost, %p_k3;
    selp.f32 %f_cost, %f_c5, %f_cost, %p_k5;
    rcp.approx.ftz.f32 %f_inv, %f_cost;
    mul.f32 %f_rate, %f_exp, %f_inv;
    setp.gt.f32 %p_br, %f_rate, %f_bestr;
    selp.f32 %f_bestr, %f_rate, %f_bestr, %p_br;
    selp.u32 %r_bk, %r_ck, %r_bk, %p_br;
$L_df_sn:
    add.u32 %r_s, %r_s, 1;
    bra $L_df_s;
$L_df_done:
    st.global.u32 [%rd_ok], %r_bk;
    ret;
}

.visible .entry q4s_compact_rows_16b(
    .param .u64 p_buf,
    .param .u64 p_wp,
    .param .u32 p_nacc,
    .param .u32 p_row_v4
) {
    .reg .pred %p_ok, %p_lp, %p_mv;
    .reg .u32 %r_bx, %r_tx, %r_c, %r_rv4, %r_n, %r_i, %r_src, %r_a, %r_b, %r_c2, %r_d;
    .reg .u64 %rd_buf, %rd_wp, %rd_rb, %rd_co, %rd_o, %rd_s, %rd_d;
    ld.param.u64 %rd_buf, [p_buf];
    ld.param.u64 %rd_wp, [p_wp];
    ld.param.u32 %r_n, [p_nacc];
    ld.param.u32 %r_rv4, [p_row_v4];
    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tx, %tid.x;
    mad.lo.u32 %r_c, %r_bx, 256, %r_tx;
    setp.ge.u32 %p_ok, %r_c, %r_rv4;
    @%p_ok ret;
    mul.wide.u32 %rd_rb, %r_rv4, 16;
    mul.wide.u32 %rd_co, %r_c, 16;
    add.u64 %rd_buf, %rd_buf, %rd_co;
    mov.u32 %r_i, 0;
$L_cr_lp:
    setp.ge.u32 %p_lp, %r_i, %r_n;
    @%p_lp ret;
    mul.wide.u32 %rd_o, %r_i, 4;
    add.u64 %rd_s, %rd_wp, %rd_o;
    ld.global.ca.u32 %r_src, [%rd_s];
    setp.eq.u32 %p_mv, %r_src, %r_i;
    @%p_mv bra $L_cr_nx;
    cvt.u64.u32 %rd_o, %r_src; mul.lo.u64 %rd_o, %rd_o, %rd_rb; add.u64 %rd_s, %rd_buf, %rd_o;
    cvt.u64.u32 %rd_o, %r_i;   mul.lo.u64 %rd_o, %rd_o, %rd_rb; add.u64 %rd_d, %rd_buf, %rd_o;
    ld.global.v4.u32 {%r_a, %r_b, %r_c2, %r_d}, [%rd_s];
    st.global.v4.u32 [%rd_d], {%r_a, %r_b, %r_c2, %r_d};
$L_cr_nx:
    add.u32 %r_i, %r_i, 1;
    bra $L_cr_lp;
}

.visible .entry q4s_tree_seed_toks(
    .param .u64 p_toks,
    .param .u64 p_parent,
    .param .u64 p_depth,
    .param .u64 p_out_m,
    .param .u64 p_cand_ids,
    .param .u64 p_seed_out
) {
    .reg .pred %p_ge, %p_hasc, %p_par, %p_d7, %p_ok;
    .reg .u32 %r_t, %r_m, %r_tn, %r_p, %r_d, %r_s, %r_idx;
    .reg .u64 %rd_a, %rd_o;
    mov.u32 %r_t, %tid.x;
    ld.param.u64 %rd_a, [p_out_m];
    ld.global.ca.u32 %r_m, [%rd_a];
    mov.u32 %r_s, 0;
    setp.ge.u32 %p_ge, %r_t, %r_m;
    @%p_ge bra $L_ts_st;
    add.u32 %r_tn, %r_t, 1;
    setp.lt.u32 %p_hasc, %r_tn, %r_m;
    @!%p_hasc bra $L_ts_leaf;
    ld.param.u64 %rd_a, [p_parent];
    mul.wide.u32 %rd_o, %r_tn, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.ca.u32 %r_p, [%rd_a];
    setp.eq.u32 %p_par, %r_p, %r_t;
    @!%p_par bra $L_ts_leaf;
    ld.param.u64 %rd_a, [p_toks];
    add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.ca.u32 %r_s, [%rd_a];
    bra $L_ts_st;
$L_ts_leaf:
    ld.param.u64 %rd_a, [p_depth];
    mul.wide.u32 %rd_o, %r_t, 4; add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.ca.u32 %r_d, [%rd_a];
    setp.lt.u32 %p_d7, %r_d, 7;
    @!%p_d7 bra $L_ts_st;
    shl.b32 %r_idx, %r_d, 4;
    mul.wide.u32 %rd_o, %r_idx, 4;
    ld.param.u64 %rd_a, [p_cand_ids];
    add.u64 %rd_a, %rd_a, %rd_o;
    ld.global.ca.u32 %r_s, [%rd_a];
    setp.lt.u32 %p_ok, %r_s, 248320;
    selp.u32 %r_s, %r_s, 0, %p_ok;
$L_ts_st:
    ld.param.u64 %rd_a, [p_seed_out];
    mul.wide.u32 %rd_o, %r_t, 4; add.u64 %rd_a, %rd_a, %rd_o;
    st.global.u32 [%rd_a], %r_s;
    ret;
}
)PTX";

// Generated from anything_assembly.primitives.l2_pin.emit_cpp_l2_pin_snippet()
static inline bool aasm_pin_l2_window(CUstream stream, CUdeviceptr base_ptr,
                                      std::size_t persist_limit_bytes, std::size_t window_bytes,
                                      float hit_ratio, std::size_t* out_prev_limit = nullptr) {
#if CUDA_VERSION >= 11000
    if (!base_ptr || !persist_limit_bytes || !window_bytes ||
        !(hit_ratio > 0.0f && hit_ratio <= 1.0f)) return false;
    int version = 0, capacity = 0, max_window = 0;
    CUdevice device;
    if (cuDriverGetVersion(&version) != CUDA_SUCCESS || version < 11000 ||
        cuCtxGetDevice(&device) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&capacity, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                             device) != CUDA_SUCCESS || capacity <= 0 ||
        cuDeviceGetAttribute(&max_window, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
                             device) != CUDA_SUCCESS || max_window <= 0) return false;
    if (window_bytes > std::size_t(max_window)) window_bytes = std::size_t(max_window);
    if (persist_limit_bytes > std::size_t(capacity)) persist_limit_bytes = std::size_t(capacity);
    if (persist_limit_bytes > window_bytes) persist_limit_bytes = window_bytes;
    constexpr auto limit = CU_LIMIT_PERSISTING_L2_CACHE_SIZE;
    std::size_t previous = 0, granted = 0;
    if (cuCtxGetLimit(&previous, limit) != CUDA_SUCCESS ||
        cuCtxSetLimit(limit, persist_limit_bytes) != CUDA_SUCCESS) return false;
    if (cuCtxGetLimit(&granted, limit) == CUDA_SUCCESS && granted) {
        CUstreamAttrValue attr{};
        auto& w = attr.accessPolicyWindow;
        w.base_ptr = reinterpret_cast<void*>(base_ptr);
        w.num_bytes = window_bytes;
        const float available = float(granted) / float(window_bytes);
        w.hitRatio = available < hit_ratio ? available : hit_ratio;
        w.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
        w.missProp = CU_ACCESS_PROPERTY_NORMAL;
        if (cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                 &attr) == CUDA_SUCCESS) {
            if (out_prev_limit) *out_prev_limit = previous;
            return true;
        }
    }
    (void)cuCtxSetLimit(limit, previous);
#else
    (void)stream; (void)base_ptr; (void)persist_limit_bytes;
    (void)window_bytes; (void)hit_ratio; (void)out_prev_limit;
#endif
    return false;
}

static inline void aasm_clear_l2_window(CUstream stream) {
#if CUDA_VERSION >= 11000
    CUstreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = CU_ACCESS_PROPERTY_NORMAL;
    attr.accessPolicyWindow.missProp = CU_ACCESS_PROPERTY_NORMAL;
    (void)cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr);
#else
    (void)stream;
#endif
}

struct PinnedHostStage {
    int32_t df_toks8[8];
    uint32_t df_pos;
    uint32_t df_pos_append;
    uint32_t pos0_commit;
    uint32_t pos0_verify;
    uint32_t upos;
    uint32_t h2[2];
    uint32_t win_path[16];
    uint32_t tree_meta[104];
    float tree_ptail;
    float tree_egain;
    uint64_t bks[16];
    int32_t batch_toks[MAX_M];
};

static inline bool is_eos_tok(int32_t tok) {
    return tok == (int32_t)EOS_TOK_0 || tok == (int32_t)EOS_TOK_1;
}

static inline int32_t decode_bestkey_tok(uint64_t bk) {
    uint32_t lo = (uint32_t)(bk & 0xffffffffULL);
    if (lo >= VOCAB_SIZE) lo = ~lo;
    return (int32_t)lo;
}

static inline uint64_t align256(uint64_t x) {
    return (x + 255ULL) & ~255ULL;
}

static inline int read_env_int(const char* name, int def_val) {
    const char* v = getenv(name);
    if (!v || !v[0]) return def_val;
    char* end = nullptr;
    int base = (v[0] == '0' && (v[1] == 'x' || v[1] == 'X')) ? 16 : 10;
    long x = strtol(v, &end, base);
    if (end == v || x < INT_MIN || x > INT_MAX) return def_val;
    return (int)x;
}

static inline bool is_prefill_graph_bucket(uint32_t M) {
    return M == 256u || M == 512u || M == 1024u || M == 2048u || M == 4096u;
}

static inline int snap_copy_bucket(int v, bool allow127) {
    if (v <= 7) return 7;
    if (v <= 15) return 15;
    if (v <= 23) return 23;
    if (v <= 31) return 31;
    if (v <= 47) return 47;
    if (v <= 63) return 63;
    if (v <= 95 || !allow127) return 95;
    return 127;
}

static inline bool is_valid_tok(int32_t tok) {
    return tok >= 0 && (uint32_t)tok < VOCAB_SIZE;
}

struct LayerPtrs {
    bool is_gdn = false;
    int gdn_idx = -1, qsa_idx = -1;
    CUdeviceptr ahc_norm = 0, ahc_dw = 0, ahc_ds = 0, ahc_uw = 0, ahc_us = 0;
    CUdeviceptr mhc_norm = 0, mhc_dw = 0, mhc_ds = 0, mhc_uw = 0, mhc_us = 0;
    CUdeviceptr ahc_dw4 = 0, ahc_ds4 = 0, ahc_uw4 = 0, ahc_us4 = 0;
    CUdeviceptr mhc_dw4 = 0, mhc_ds4 = 0, mhc_uw4 = 0, mhc_us4 = 0;
    CUdeviceptr gdn_qkvz_w = 0, gdn_qkvz_s = 0, gdn_out_w = 0, gdn_out_s = 0;
    CUdeviceptr gdn_ab_w = 0, gdn_conv1d = 0, gdn_A_log = 0, gdn_dt_bias = 0, gdn_norm = 0;
    CUdeviceptr qsa_qkv_w = 0, qsa_qkv_s = 0, qsa_o_w = 0, qsa_o_s = 0, qsa_qn = 0, qsa_kn = 0;
    CUdeviceptr qsa_qkv_w4 = 0, qsa_qkv_s4 = 0, qsa_o_w4 = 0, qsa_o_s4 = 0;
    CUdeviceptr qsa_idx_w = 0, qsa_idx_s = 0, qsa_idx_qn = 0, qsa_idx_kn = 0;
    CUdeviceptr router_w = 0, sh_gate_w = 0, sh_gu_w = 0, sh_gu_s = 0, sh_d_w = 0, sh_d_s = 0;
    CUdeviceptr w13_w = 0, w13_s = 0, w13_s2g = 0, w13_s2u = 0, w13_s2_pair = 0;
    CUdeviceptr w2_w = 0, w2_s = 0, w2_s2 = 0;
};

struct MtpPtrs {
    CUdeviceptr pre_norm_emb = 0, pre_norm_hid = 0;
    CUdeviceptr fc_emb_w = 0, fc_emb_s = 0, fc_hid_w = 0, fc_hid_s = 0;
    CUdeviceptr ahc_norm = 0, ahc_dw = 0, ahc_ds = 0, ahc_uw = 0, ahc_us = 0;
    CUdeviceptr mhc_norm = 0, mhc_dw = 0, mhc_ds = 0, mhc_uw = 0, mhc_us = 0;
    CUdeviceptr fhc_norm = 0, fhc_dw = 0, fhc_ds = 0, fhc_uw = 0, fhc_us = 0;
    CUdeviceptr qsa_qkv_w = 0, qsa_qkv_s = 0, qsa_o_w = 0, qsa_o_s = 0, qsa_qn = 0, qsa_kn = 0;
    CUdeviceptr router_w = 0, sh_gate_w = 0, sh_gu_w = 0, sh_gu_s = 0, sh_d_w = 0, sh_d_s = 0;
    CUdeviceptr w13_w = 0, w13_s = 0, w13_s2g = 0, w13_s2u = 0, w13_s2_pair = 0;
    CUdeviceptr w2_w = 0, w2_s = 0, w2_s2 = 0;
};

struct DFlashLayerPtrs {
    CUdeviceptr in_norm = 0, post_norm = 0, q_norm = 0, k_norm = 0;
    CUdeviceptr attn_conv_base = 0, attn_conv_w = 0, attn_conv_s = 0;
    CUdeviceptr mlp_conv_base = 0, mlp_conv_w = 0, mlp_conv_s = 0;
    CUdeviceptr qkv_w = 0, qkv_s = 0, o_w = 0, o_s = 0, gu_w = 0, gu_s = 0, d_w = 0, d_s = 0;
    CUdeviceptr qkv_w4 = 0, qkv_s4 = 0, o_w4 = 0, o_s4 = 0, gu_w4 = 0, gu_s4 = 0, d_w4 = 0, d_s4 = 0;
};

struct DFlashPtrs {
    bool loaded = false;
    CUdeviceptr fc_w = 0, fc_s = 0, hidden_norm = 0, norm = 0;
    CUdeviceptr sel_proj = 0, sel_pred = 0, sel_succ = 0;
    DFlashLayerPtrs L[5];
};

struct SpecStats {
    int total_tokens = 0;
    int verify_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int lookup_steps = 0;
    int lookup_accepted = 0;
    float prefill_ms = 0.0f;
    float decode_ms = 0.0f;
};

struct PrefillLayout {
    uint64_t total_bytes = 0;
    // Persistent across the chunk
    uint64_t o_x4 = 0, o_inj = 0, o_toks = 0, o_df_taps = 0;
    uint64_t o_mixed = 0, o_xn = 0, o_block_out = 0;
    uint64_t o_shift = 0, o_tile_counts = 0;
    // Phase HC
    uint64_t o_hc_xshift = 0, o_hc_bot = 0;
    // Phase PLE
    uint64_t o_ple_emb = 0, o_ple_xshift = 0, o_ple_kv = 0, o_ple_scratch = 0;
    // Phase GDN
    uint64_t o_gdn_qkvz = 0, o_gdn_qn = 0, o_gdn_kn = 0, o_gdn_gcum = 0;
    uint64_t o_gdn_w = 0, o_gdn_u = 0, o_gdn_a = 0;
    uint64_t o_gdn_v = 0, o_gdn_beta = 0, o_gdn_xshift = 0, o_gdn_out = 0, o_gdn_attn_f16 = 0;
    // Phase QSA
    uint64_t o_qsa_qkv = 0, o_qsa_xshift = 0, o_qsa_gate = 0, o_qsa_q_f16 = 0, o_qsa_q_f32 = 0;
    uint64_t o_qsa_idx_raw = 0, o_qsa_idx_q = 0, o_qsa_topk_blocks = 0, o_qsa_num_blocks = 0, o_qsa_attn_f16 = 0;
    // Phase MoE
    uint64_t o_moe_xshift = 0, o_moe_sh_gate = 0, o_moe_topk_w = 0, o_moe_sorted_route = 0;
    uint64_t o_moe_tiles64 = 0, o_moe_tiles32 = 0, o_moe_tiles16 = 0;
    uint64_t o_moe_inter = 0, o_moe_sh_out = 0, o_moe_slots = 0;
    uint64_t o_moe_router_log = 0, o_moe_topk_ids = 0, o_moe_local_rank = 0, o_moe_counts = 0;
    uint64_t o_moe_sh_raw = 0, o_moe_sh_inter = 0;
};

static PrefillLayout compute_prefill_layout(uint64_t MP, bool with_df_taps) {
    PrefillLayout L{};
    uint64_t cur = 0;
    auto A = [&](uint64_t n) -> uint64_t {
        cur = align256(cur);
        uint64_t o = cur;
        cur += n;
        return o;
    };
    uint64_t c64_max = (MP + 63ULL) / 64ULL;
    uint64_t l_max = MP * 8ULL;
    uint64_t nch_max = (l_max + 255ULL) / 256ULL;
    uint64_t t64_max = (l_max + 63ULL) / 64ULL + 256ULL;

    // Persistent region (live across phases)
    L.o_x4 = A(MP * 32768ULL);
    L.o_inj = A(MP * 16ULL);
    L.o_toks = A(MP * 4ULL);
    L.o_df_taps = with_df_taps ? A(MP * 20480ULL) : 0ULL;
    L.o_mixed = A(MP * 4096ULL);
    L.o_xn = A(MP * 16384ULL);
    L.o_block_out = A(MP * 8192ULL);
    L.o_shift = A(l_max * 4ULL);
    L.o_tile_counts = A(256ULL);

    uint64_t phase_base = align256(cur);
    uint64_t phase_max = phase_base;
    auto alloc_phase = [&](uint64_t& pcur, uint64_t n) -> uint64_t {
        pcur = align256(pcur);
        uint64_t o = pcur;
        pcur += n;
        return o;
    };

    // Phase HC (writes pf_hc_xshift so pf_xn remains unshifted for pf_hc_up_mix)
    {
        uint64_t p = phase_base;
        L.o_hc_xshift = alloc_phase(p, MP * 16384ULL);
        L.o_hc_bot = alloc_phase(p, MP * 512ULL);
        phase_max = std::max(phase_max, p);
    }

    // Phase PLE
    {
        uint64_t p = phase_base;
        L.o_ple_emb = alloc_phase(p, MP * 4096ULL);
        L.o_ple_xshift = alloc_phase(p, MP * 4096ULL);
        L.o_ple_kv = alloc_phase(p, MP * 40960ULL);
        L.o_ple_scratch = alloc_phase(p, MP * 32768ULL);
        phase_max = std::max(phase_max, p);
    }

    // Phase GDN (v/beta/xshift die before carry_out writes o_gdn_out; w dies before gnorm writes o_gdn_attn_f16)
    {
        uint64_t p = phase_base;
        L.o_gdn_qkvz = alloc_phase(p, MP * 49152ULL);
        L.o_gdn_qn = alloc_phase(p, MP * 4096ULL);
        L.o_gdn_kn = alloc_phase(p, MP * 4096ULL);
        L.o_gdn_gcum = alloc_phase(p, MP * 128ULL);
        L.o_gdn_w = alloc_phase(p, MP * 16384ULL);
        L.o_gdn_u = alloc_phase(p, MP * 16384ULL);
        L.o_gdn_a = alloc_phase(p, 32ULL * c64_max * 64ULL * 64ULL * 4ULL);
        uint64_t tail_base = align256(p);
        uint64_t p_prep = tail_base;
        L.o_gdn_v = alloc_phase(p_prep, MP * 8192ULL);
        L.o_gdn_beta = alloc_phase(p_prep, MP * 128ULL);
        L.o_gdn_xshift = alloc_phase(p_prep, MP * 4096ULL);
        uint64_t p_out = tail_base;
        L.o_gdn_out = alloc_phase(p_out, MP * 16384ULL);
        L.o_gdn_attn_f16 = L.o_gdn_w; // 8,192 B/row <= 16,384 B/row; w is dead when gnorm runs
        p = std::max(p_prep, p_out);
        phase_max = std::max(phase_max, p);
    }

    // Phase QSA (qkv dies before pf_qsa_fa2 writes o_qsa_attn_f16)
    {
        uint64_t p = phase_base;
        L.o_qsa_qkv = alloc_phase(p, MP * 36864ULL);
        L.o_qsa_xshift = alloc_phase(p, MP * 4096ULL);
        L.o_qsa_gate = alloc_phase(p, MP * 16384ULL);
        L.o_qsa_q_f16 = alloc_phase(p, MP * 8192ULL);
        L.o_qsa_q_f32 = alloc_phase(p, MP * 16384ULL);
        L.o_qsa_idx_raw = alloc_phase(p, MP * 2560ULL);
        L.o_qsa_idx_q = alloc_phase(p, MP * 1024ULL);
        L.o_qsa_topk_blocks = alloc_phase(p, MP * 1024ULL);
        L.o_qsa_num_blocks = alloc_phase(p, MP * 2ULL);
        L.o_qsa_attn_f16 = L.o_qsa_qkv; // 8,192 B/row <= 36,864 B/row; qkv is dead after norm/RoPE
        phase_max = std::max(phase_max, p);
    }

    // Phase MoE (router/group/shared scratch are sub-aliased inside o_moe_slots since all die before W2)
    {
        uint64_t p = phase_base;
        L.o_moe_xshift = alloc_phase(p, MP * 4096ULL);
        L.o_moe_sh_gate = alloc_phase(p, MP * 4ULL);
        L.o_moe_topk_w = alloc_phase(p, MP * 32ULL);
        L.o_moe_sorted_route = alloc_phase(p, l_max * 4ULL);
        L.o_moe_tiles64 = alloc_phase(p, t64_max * 8ULL);
        L.o_moe_tiles32 = alloc_phase(p, 256ULL * 8ULL);
        L.o_moe_tiles16 = alloc_phase(p, 256ULL * 8ULL);
        L.o_moe_inter = alloc_phase(p, l_max * 512ULL * 2ULL);
        L.o_moe_sh_out = alloc_phase(p, MP * 8192ULL);
        uint64_t slots_base = align256(p);
        uint64_t p_sub = slots_base;
        L.o_moe_router_log = alloc_phase(p_sub, MP * 256ULL * 4ULL);
        L.o_moe_topk_ids = alloc_phase(p_sub, l_max * 4ULL);
        L.o_moe_local_rank = alloc_phase(p_sub, l_max * 2ULL);
        L.o_moe_counts = alloc_phase(p_sub, (nch_max + 1ULL) * 256ULL * 4ULL);
        L.o_moe_sh_raw = alloc_phase(p_sub, MP * 1024ULL * 4ULL);
        L.o_moe_sh_inter = alloc_phase(p_sub, MP * 512ULL * 2ULL);
        uint64_t p_slots = slots_base;
        L.o_moe_slots = alloc_phase(p_slots, MP * 8ULL * 2048ULL * 2ULL);
        p = std::max(p_sub, p_slots);
        phase_max = std::max(phase_max, p);
    }

    L.total_bytes = align256(phase_max);
    return L;
}

struct Qwen4SpecEngine {
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUmodule mod_core = nullptr, mod_ops = nullptr, mod_batch = nullptr, mod_df = nullptr;
    CUmodule mod_prefill = nullptr, mod_util = nullptr;

    // Runtime options
    int prefill_fp32 = 0;
    int use_fp32_gdn_state = 1;
    int use_sparse_qsa = 1;
    int profile_phases = 0;
    int verify_use_pf = 1;
    int verify_pf_min = 96;
    int df_trim_enabled = 1;
    float df_trim_c[4] = {7.63f, 8.91f, 10.17f, 10.77f};
    int batch_fast = 1;
    int batch_fast_mask = 0x2FF5F;
    int hc_sk = 16;
    int hc_up_gx = 256;
    int df_fast = 1;
    int df_gqa_splits = 8;
    int df_lm_fused = 1;
    int df_lm_g = 164;
    int df_w4 = 0; // 0=W8, 1=MLP W4_G32 (gu/d), 2=MLP+Attn W4_G32 (gu/d/qkv/o)
    int tree_spec = 1;
    int tree_m_max = 12;
    int tree_max_branches = 2;
    float tree_c_base = 6.8f;
    float tree_c_tok = 0.50f;
    float tree_beta_log = 1.0f;
    float tree_beta_bilin = 1.0f;
    float tree_c_tok_branch = 0.50f;
    int opt9_mask = 0x7D25;
    int dense_w4 = 0; // 0=lossless W8 (default), 1=qsa+hc_down+ple W4_G32, 2=+hc_up W4_G32 (opt-in v0.7b)
    int df_short_k = 98304;
    int df_short_g = 164;
    int lm_hi2_noapprox = 1;
    int lm_hi2_cap = 65536;
    int stat_full7 = 0, stat_off_spine = 0, stat_short_steps = 0, stat_full_steps = 0;
    bool skip_qsa_idx = false;
    bool df_use_short_step = false;
    bool can_coop_hc_all = false;
    bool can_coop_hc_dn = false;
    bool l2_pin_active = false;
    bool l2_limit_saved = false;
    std::size_t l2_prev_limit = 0;

    // Capability flags
    bool has_det_sk = false;
    bool has_det_moe = false;
    bool has_qsa_idx = false;
    bool prefill_ready = false;
    bool gdn_state_alloc_fp32 = false;
    bool warned_legacy_atomics = false;
    bool warned_missing_sparse = false;
    bool warned_lm_overflow = false;
    bool legacy_lm_exact = false;
    bool has_lm_multi = false;
    bool idx_k_end_valid = false;

    // Utility kernels (embedded PTX)
    CUfunction u_f32_to_f16 = nullptr;
    CUfunction u_unpack_bk_tok = nullptr;
    CUfunction u_df_trim_k = nullptr;
    CUfunction u_compact_rows_16b = nullptr;
    CUfunction u_tree_seed_toks = nullptr;

    // B=1 functions
    CUfunction fn_hc_cn = nullptr, fn_hc_dn = nullptr, fn_hc_up = nullptr, fn_moe_w13 = nullptr, fn_moe_w2 = nullptr, fn_lm_screen = nullptr;
    CUfunction fn_w4_2048_sk2 = nullptr, fn_w4_4096_sk8 = nullptr, fn_w8_2048_sk2 = nullptr, fn_w8_2048_sk4 = nullptr, fn_w8_4096_sk8 = nullptr;
    CUfunction fn_embed = nullptr, fn_ple_lookup = nullptr, fn_ple_gate_conv = nullptr;
    CUfunction fn_gdn_pre = nullptr, fn_gdn_recur_bf16 = nullptr, fn_gdn_recur_f32 = nullptr, fn_gdn_gnorm = nullptr;
    CUfunction fn_qsa_pre = nullptr, fn_qsa_attn = nullptr, fn_router_gemv = nullptr, fn_router_topk = nullptr;
    CUfunction fn_lm_prep = nullptr, fn_lm_tau = nullptr, fn_lm_scan82 = nullptr, fn_lm_exact = nullptr, fn_inc_pos = nullptr;
    CUfunction fn_lm_tau_multi = nullptr, fn_lm_scan82_multi = nullptr, fn_lm_exact_multi = nullptr;
    CUfunction fn_lm_full_logits = nullptr;

    // Batched mma.sync functions (M = 1..128)
    CUfunction b_gemm_w8 = nullptr, b_gemm_w8_sk = nullptr, b_gemm_w8_sk_scale = nullptr, b_gemm_w4 = nullptr, b_gemm_w4_sk = nullptr;
    CUfunction b_gemm_w8_sk_part = nullptr, b_gemm_w4_sk_part = nullptr, b_reduce_sk_ord = nullptr;
    CUfunction b_gemm_w8_sk_fused = nullptr, b_hc_up_wave = nullptr, b_lm_screen_m16 = nullptr;
    CUfunction b_moe_w2_slots = nullptr, b_moe_red_slots9 = nullptr;
    CUfunction b_hc_up_mix_mma = nullptr, b_hc_up_sk = nullptr, b_hc_cn_fused = nullptr;
    CUfunction b_moe_group = nullptr, b_moe_w13 = nullptr, b_moe_w2 = nullptr;
    CUfunction b_lm_prep = nullptr, b_lm_screen = nullptr, b_lm_tau = nullptr, b_lm_scan = nullptr, b_lm_exact = nullptr;
    CUfunction b_lm_prep_list = nullptr, b_lm_screen_m8 = nullptr, b_lm_scan_list = nullptr, b_lm_refine_list = nullptr, b_lm_refine_cond = nullptr;
    CUfunction b_router_m16 = nullptr, b_router_tk_grp = nullptr;
    CUfunction b_embed = nullptr, b_ple_lookup = nullptr, b_ple_gate_conv = nullptr;
    CUfunction b_hc_cn = nullptr, b_hc_dn_act = nullptr, b_hc_up_mix = nullptr;
    CUfunction b_router_gemv = nullptr, b_router_topk = nullptr, b_silu_mul = nullptr, b_scale_rows = nullptr;
    CUfunction b_gdn_pre = nullptr, b_gdn_conv_commit = nullptr, b_gdn_recur_multi = nullptr, b_gdn_recur_multi_f32 = nullptr, b_gdn_gnorm = nullptr;
    CUfunction b_qsa_pre = nullptr, b_qsa_attn = nullptr;
    // Tree speculative decoding functions (OPT-6, in mod_batch)
    CUfunction t_df_sel_proj = nullptr, t_df_lattice = nullptr;
    CUfunction t_ple_lookup = nullptr, t_ple_gate_conv = nullptr;
    CUfunction t_gdn_pre = nullptr, t_gdn_conv_commit = nullptr;
    CUfunction t_gdn_recur_bf16 = nullptr, t_gdn_recur_f32 = nullptr;
    CUfunction t_gdn_recur2_bf16 = nullptr, t_gdn_recur2_f32 = nullptr;
    CUfunction t_gdn_recur_cm_bf16 = nullptr, t_gdn_recur_cm_f32 = nullptr;
    CUfunction t_qsa_pre = nullptr, t_qsa_attn = nullptr, t_qsa_kv_compact = nullptr;
    bool has_tree_spec = false;
    // OPT-9 fused/hierarchical kernels (in mod_batch)
    CUfunction o9_gdn_commit_bf16 = nullptr, o9_gdn_commit_f32 = nullptr;
    CUfunction o9_gdn_rg2_bf16 = nullptr, o9_gdn_rg2_f32 = nullptr;
    CUfunction o9_gdn_rg_bf16 = nullptr, o9_gdn_rg_f32 = nullptr;
    CUfunction o9_router_fused = nullptr;
    CUfunction o9_hc_cn_dn = nullptr, o9_hc_all = nullptr;
    CUfunction o9_w4_sk_fused = nullptr, o9_w4_cs = nullptr, o9_w8_cs = nullptr, o9_hc_up_wave_w4 = nullptr;
    CUfunction o9_moe_w13_f16 = nullptr, o9_moe_w2_f16 = nullptr;
    CUfunction o9_pack_short = nullptr, o9_df_lm_short = nullptr;
    CUfunction o9_pack_hi2 = nullptr, o9_lm_seed = nullptr, o9_lm_hi2_scan = nullptr;
    CUfunction o9_lm_hi2_ref = nullptr, o9_lm_hi2_fb = nullptr;
    CUfunction o9_df_lattice_cal = nullptr;
    bool has_lm_hi2 = false;
    bool has_df_short = false;
    CUfunction b_mtp_pre_norm = nullptr, b_mtp_combine = nullptr;

    // DFlash2 functions (mode == 3)
    CUfunction df_tap_copy = nullptr, df_embed = nullptr, df_rmsnorm = nullptr, df_conv_prep = nullptr, df_conv_fin_res_norm = nullptr;
    CUfunction df_ctx_kv_nr = nullptr, df_qkv_nr_blk = nullptr, df_gqa_attn = nullptr;
    CUfunction df_gqa_attn_part = nullptr, df_gqa_attn_red = nullptr, df_ctx_kv_nr_ptr = nullptr;
    CUfunction fn_qsa_idx_prep_ptr = nullptr, df_conv_prep_fast = nullptr, df_conv_fin_fast = nullptr;
    CUfunction df_lm_screen_topk = nullptr, df_topk_merge_any = nullptr, df_rescore_from_vals = nullptr, df_requant_w4 = nullptr;
    CUfunction df_topk16_s1 = nullptr, df_topk16_s2 = nullptr, df_rescore_topk16 = nullptr, df_cand_sel = nullptr;
    CUfunction b_qsa_attn_gqa8 = nullptr, b_qsa_attn_mma = nullptr, b_router_v2 = nullptr;

    // Prefill high-M functions (kernels_prefill_sm86.cubin)
    CUfunction fn_pf_pow2_shift = nullptr;
    CUfunction fn_pf_gemm_w8[2] = {nullptr, nullptr};
    CUfunction fn_pf_gemm_w4[2] = {nullptr, nullptr};
    CUfunction fn_pf_hc_down[2] = {nullptr, nullptr};
    CUfunction fn_pf_hc_up[2] = {nullptr, nullptr};
    CUfunction fn_pf_moe_hist = nullptr, fn_pf_moe_scan_scatter = nullptr;
    CUfunction fn_pf_moe_w13_64[2] = {nullptr, nullptr};
    CUfunction fn_pf_moe_w13_32[2] = {nullptr, nullptr};
    CUfunction fn_pf_moe_w13_16[2] = {nullptr, nullptr};
    CUfunction fn_pf_moe_w2_64[2] = {nullptr, nullptr};
    CUfunction fn_pf_moe_w2_32[2] = {nullptr, nullptr};
    CUfunction fn_pf_moe_w2_16[2] = {nullptr, nullptr};
    CUfunction fn_pf_moe_reduce_hc_cn = nullptr;
    CUfunction fn_pf_router_gemm = nullptr;
    CUfunction fn_pf_ple_gate_conv = nullptr, fn_pf_ple_gate_norm = nullptr, fn_pf_ple_conv_par = nullptr;
    CUfunction fn_pf_gdn_pre = nullptr, fn_pf_gdn_wy = nullptr, fn_pf_gdn_carry = nullptr;
    CUfunction fn_pf_qsa_fa2 = nullptr, fn_pf_qsa_fa2_sparse = nullptr, fn_pf_qsa_norm_rope = nullptr, fn_pf_f32_to_f16 = nullptr;
    CUfunction fn_qsa_idx_prep = nullptr, fn_qsa_idx_topk = nullptr, fn_qsa_idx_topk_fast = nullptr;

    // Resolved dynamic SMEM bytes per prefill kernel (0 if kernel already uses sufficient static .shared)
    uint32_t sm_pf_w8[2] = {0, 0}, sm_pf_w4[2] = {0, 0}, sm_pf_hc_dn[2] = {0, 0}, sm_pf_hc_up[2] = {0, 0};
    uint32_t sm_pf_w13_64[2] = {0, 0}, sm_pf_w13_32[2] = {0, 0}, sm_pf_w13_16[2] = {0, 0};
    uint32_t sm_pf_w2_64[2] = {0, 0}, sm_pf_w2_32[2] = {0, 0}, sm_pf_w2_16[2] = {0, 0};
    uint32_t sm_pf_gdn_wy = 0, sm_pf_gdn_carry = 0, sm_pf_qsa_fa2 = 0, sm_pf_qsa_fa2_sparse = 0;

    // Weight arena & PLE UVA
    CUdeviceptr d_arena = 0;
    uint64_t arena_bytes = 0;
    void* h_ple = nullptr;
    CUdeviceptr d_ple_ptrs = 0;
    CUdeviceptr d_w13_s2_pair_buf = 0; // only allocated if any layer's s2g/s2u are non-adjacent

    CUdeviceptr d_embed_w = 0, d_embed_s = 0, d_embed_s2 = 0;
    CUdeviceptr d_lm_hi4 = 0, d_lm_lo4 = 0, d_lm_s = 0, d_lm_rl2 = 0;
    CUdeviceptr d_fhc_norm = 0, d_fhc_dw = 0, d_fhc_ds = 0, d_fhc_uw = 0, d_fhc_us = 0;
    CUdeviceptr d_ple_kv_w = 0, d_ple_kv_s = 0, d_ple_nk = 0, d_ple_nq = 0, d_ple_nc = 0, d_ple_conv1d = 0;
    CUdeviceptr d_ple_mult = 0, d_ple_offs = 0, d_ple_sizes = 0;
    float ple_scale = 0.0f;
    uint32_t eos_id = EOS_TOK_0;
    LayerPtrs layers[40];
    MtpPtrs mtp;
    DFlashPtrs df;

    // State & Verify Scratchpad Arena
    CUdeviceptr d_state_arena = 0;
    int max_seq = 4096;
    int cur_pos = 0;
    int mtp_pos = 0;
    int32_t last_tok = 0;
    float last_prefill_ms = 0.0f;
    CUevent ev_pf_start = nullptr, ev_pf_end = nullptr;

    // Active GDN states (double-buffered; 2 MiB/layer when FP32-capable, else 1 MiB/layer BF16)
    CUdeviceptr d_gdn_conv[30] = {}, d_gdn_conv_end[30] = {};
    CUdeviceptr d_gdn_state[30] = {}, d_gdn_state_end[30] = {};
    CUdeviceptr d_sav_qkvz[30] = {};
    CUdeviceptr d_sav_q[30] = {}, d_sav_k[30] = {}, d_sav_v[30] = {}, d_sav_dec[30] = {}, d_sav_bet[30] = {};
    CUdeviceptr d_kv_k[10] = {}, d_kv_v[10] = {};
    CUdeviceptr d_mtp_kv_k = 0, d_mtp_kv_v = 0;

    // QSA sparse indexer state (10 QSA layers)
    CUdeviceptr d_idx_k_comp[10] = {};        // [ceil(max_seq/4), 128] f16
    CUdeviceptr d_idx_k_partial[10] = {};     // [4, 128] f32 committed partial raw K
    CUdeviceptr d_idx_k_partial_end[10] = {}; // [4, 128] f32 speculative partial raw K
    CUdeviceptr d_sav_idx_raw[10] = {};       // [MAX_M, 640] f32 saved raw indexer output (rollback & post-graph compress)
    CUdeviceptr d_b1_idx_raw[10] = {};        // [640] f32 for B=1 post-graph compress

    // PLE states (double-buffered + saved KV for partial commit)
    CUdeviceptr d_ple_conv_st = 0, d_ple_conv_end = 0, d_ple_hist = 0;
    CUdeviceptr d_ple_x4_snap = 0, d_ple_kv_sav = 0;

    CUdeviceptr d_pos = 0, d_tok = 0, d_cos = 0, d_sin = 0;

    // B=1 Scratchpad
    CUdeviceptr d_x4 = 0, d_xn = 0, d_hc_down = 0, d_inj = 0, d_hc_tmp = 0, d_hc_cnt = 0, d_mixed = 0, d_block_out = 0;
    CUdeviceptr d_qkvz = 0, d_ple_emb = 0;
    CUdeviceptr d_gdn_q = 0, d_gdn_k = 0, d_gdn_v = 0, d_gdn_dec = 0, d_gdn_bet = 0, d_gdn_core_o = 0;
    CUdeviceptr d_attn_f16 = 0, d_qsa_q = 0, d_qsa_gate = 0;
    CUdeviceptr d_router_logits = 0, d_sh_gate = 0, d_topk_ids = 0, d_topk_w = 0;
    CUdeviceptr d_moe_inter = 0, d_sh_inter = 0;
    CUdeviceptr d_lm_sumx = 0, d_lm_hnorm = 0, d_lm_approx = 0, d_lm_bestkey = 0, d_lm_tau = 0, d_lm_surv_ids = 0, d_lm_surv_cnt = 0;

    // Batched [MAX_M] Scratchpad
    CUdeviceptr db_toks = 0, db_out_toks = 0;
    CUdeviceptr db_x4 = 0, db_x4_post_l39 = 0, db_xn = 0;
    CUdeviceptr db_hc_raw = 0, db_hc_down = 0, db_inj = 0, db_up_raw = 0;
    CUdeviceptr db_mixed = 0, db_block_out = 0;
    CUdeviceptr db_qkvz = 0, db_ple_emb = 0;
    CUdeviceptr db_gdn_core_o = 0, db_attn_f16 = 0, db_qsa_q = 0, db_qsa_gate = 0;
    CUdeviceptr db_qsa_q_f16 = 0, db_idx_q = 0, db_qsa_topk_blocks = 0, db_qsa_num_blocks = 0;
    CUdeviceptr db_router_log = 0, db_sh_gate = 0, db_topk_ids = 0, db_topk_w = 0;
    CUdeviceptr db_chunk_eid = 0, db_chunk_off = 0, db_chunk_cnt = 0, db_sorted_ms = 0, db_num_chunks = 0;
    CUdeviceptr db_moe_inter = 0, db_sh_raw = 0, db_sh_inter = 0, db_moe_sh_out = 0;
    CUdeviceptr db_sk_partials = 0, db_sk_cnt = 0, db_moe_slots = 0; // deterministic verify scratch
    CUdeviceptr db_shift = 0, db_xshift = 0;
    CUdeviceptr db_pf_local_rank = 0, db_pf_counts = 0, db_pf_sorted_route = 0;
    CUdeviceptr db_pf_tiles64 = 0, db_pf_tiles32 = 0, db_pf_tiles16 = 0, db_pf_tile_counts = 0;
    CUdeviceptr db_lm_sumx = 0, db_lm_hnorm = 0, db_lm_approx = 0, db_lm_bestkey = 0, db_lm_tau = 0, db_lm_surv_ids = 0, db_lm_surv_cnt = 0, db_lm_surv_list = 0;

    // Separate Aliased Prefill Workspace (MAX_M_PREFILL = 2048 default, up to 4096)
    CUdeviceptr d_prefill_arena = 0;
    CUdeviceptr d_df_w4_arena = 0;
    CUdeviceptr d_dense_w4_arena = 0;
    CUdeviceptr d_fhc_dw4 = 0, d_fhc_ds4 = 0, d_fhc_uw4 = 0, d_fhc_us4 = 0, d_ple_kv_w4 = 0, d_ple_kv_s4 = 0;
    CUdeviceptr d_l2_hot = 0;
    uint64_t l2_hot_bytes = 0;
    CUdeviceptr d_lm_hi2_arena = 0, d_lm_hi2 = 0, d_lm_mid2 = 0, d_lm_rl2_6 = 0, d_lm_hi2_slist = 0;
    CUdeviceptr d_lm_short_arena = 0, d_lm_short_hi4 = 0, d_lm_short_s = 0, d_lm_short_ids = 0;
    uint32_t lm_short_k_alloc = 0, lm_short_nt_alloc = 0;
    CUdeviceptr d_gdn_state_tbl[2] = {}, d_gdn_conv_tbl[2] = {};
    CUdeviceptr d_sav_qkvz_tbl = 0, d_sav_q_tbl = 0, d_sav_k_tbl = 0, d_sav_v_tbl = 0, d_sav_dec_tbl = 0, d_sav_bet_tbl = 0;
    CUdeviceptr d_const_u32 = 0, d_hc_cnt_cn = 0, d_hc_cnt_dn = 0, d_router_cnt = 0;
    CUdeviceptr d_tree_seed_toks = 0, d_tree_ptail = 0, d_tree_egain = 0;
    PinnedHostStage* h_stage = nullptr;
    struct HotL2Ptrs {
        CUdeviceptr x4, xn, hc_raw, inj, mixed, block_out, attn_f16;
        CUdeviceptr router_log, sh_gate, topk_ids, topk_w;
        CUdeviceptr chunk_eid, chunk_off, chunk_cnt, sorted_ms, num_chunks;
        CUdeviceptr moe_inter, sh_inter, sk_partials, sk_cnt, moe_slots;
    } hot_l2{};
    int max_m_prefill = 0;
    PrefillLayout pfl{};
    CUdeviceptr pf_x4 = 0, pf_inj = 0, pf_toks = 0, pf_df_taps = 0;
    CUdeviceptr pf_mixed = 0, pf_xn = 0, pf_block_out = 0;
    CUdeviceptr pf_shift = 0, pf_tile_counts = 0;
    CUdeviceptr pf_hc_xshift = 0, pf_hc_bot = 0;
    CUdeviceptr pf_ple_emb = 0, pf_ple_xshift = 0, pf_ple_kv = 0, pf_ple_scratch = 0;
    CUdeviceptr pf_gdn_qkvz = 0, pf_gdn_qn = 0, pf_gdn_kn = 0, pf_gdn_gcum = 0;
    CUdeviceptr pf_gdn_w = 0, pf_gdn_u = 0, pf_gdn_a = 0;
    CUdeviceptr pf_gdn_v = 0, pf_gdn_beta = 0, pf_gdn_xshift = 0, pf_gdn_out = 0, pf_gdn_attn_f16 = 0;
    CUdeviceptr pf_qsa_qkv = 0, pf_qsa_xshift = 0, pf_qsa_gate = 0, pf_qsa_q_f16 = 0, pf_qsa_q_f32 = 0;
    CUdeviceptr pf_qsa_idx_raw = 0, pf_qsa_idx_q = 0, pf_qsa_topk_blocks = 0, pf_qsa_num_blocks = 0, pf_qsa_attn_f16 = 0;
    CUdeviceptr pf_moe_xshift = 0, pf_moe_sh_gate = 0, pf_moe_topk_w = 0, pf_moe_sorted_route = 0;
    CUdeviceptr pf_moe_tiles64 = 0, pf_moe_tiles32 = 0, pf_moe_tiles16 = 0;
    CUdeviceptr pf_moe_inter = 0, pf_moe_sh_out = 0, pf_moe_slots = 0;
    CUdeviceptr pf_moe_router_log = 0, pf_moe_topk_ids = 0, pf_moe_local_rank = 0, pf_moe_counts = 0;
    CUdeviceptr pf_moe_sh_raw = 0, pf_moe_sh_inter = 0;

    // MTP scratch
    CUdeviceptr dm_emb_x4 = 0, dm_emb_norm = 0, dm_hid_norm = 0;
    CUdeviceptr dm_fc_emb = 0, dm_fc_hid = 0, dm_last_hid = 0, dm_pos = 0, dm_pend_hid = 0;
    CUdeviceptr dm_draft_toks = 0; // [16] i32 for single-sync MTP draft loop
    std::vector<int32_t> mtp_pend_toks;
    int mtp_pend_pos0 = 0;

    // DFlash2 state & scratch
    CUdeviceptr df_kv_k[5] = {}, df_kv_v[5] = {};
    CUdeviceptr df_cos = 0, df_sin = 0;
    CUdeviceptr db_df_taps = 0, df_pend_taps = 0;
    int df_pend_cnt = 0, df_pend_pos0 = 0, df_ctx_len = 0;
    CUdeviceptr df_ctx_raw = 0, df_ctx_norm = 0, df_ctx_kv_raw = 0;
    CUdeviceptr df_hid = 0, df_normed = 0, df_conv_coeff = 0, df_conv_in = 0;
    CUdeviceptr df_qkv = 0, df_q = 0, df_blk_k = 0, df_blk_v = 0;
    CUdeviceptr df_attn_o = 0, df_sub_out = 0, df_mlp_gu = 0, df_mlp_inter = 0;
    CUdeviceptr df_out_f16 = 0, df_s1_vals = 0, df_s1_ids = 0;
    CUdeviceptr df_cand_vals = 0, df_cand_ids = 0;
    CUdeviceptr df_blk_toks = 0, df_pos = 0;
    CUdeviceptr df_gqa_part_o = 0, df_gqa_part_ml = 0, df_pos_append = 0;
    CUdeviceptr d_tree_meta = 0, d_tree_toks = 0, d_tree_parent = 0, d_tree_depth = 0;
    CUdeviceptr d_tree_ancmask = 0, d_tree_save_slot = 0, d_tree_load_slot = 0;
    CUdeviceptr d_tree_spine = 0, d_tree_out_m = 0, d_tree_win_path = 0;
    CUdeviceptr d_df_hp = 0, d_ple_gvn_scratch = 0;
    CUdeviceptr df_out_toks = 0; // [8] i32: 0..6 = drafted tokens, 7 = on-device trimmed k
    CUgraphExec df_draft_graph = nullptr;
    std::unordered_map<uint32_t, CUgraphExec> df_tree_draft_graphs;

    // CUDA Graph caches (B=1 cached per parity to avoid recapture after prefill swaps)
    CUgraph graph_p[2] = {nullptr, nullptr};
    CUgraphExec graph_exec_p[2] = {nullptr, nullptr};
    int state_parity = 0;
    std::unordered_map<uint32_t, CUgraphExec> batch_graphs;
    std::unordered_map<uint32_t, CUgraphExec> commit_graphs;
    std::unordered_map<uint32_t, CUgraphExec> tree_commit_graphs;
    std::unordered_map<uint32_t, CUgraphExec> df_append_graphs;
    std::unordered_map<uint64_t, CUgraphExec> prefill_graphs;
    CUgraphExec mtp_b1_graph = nullptr;
    uint32_t mtp_graph_vnt = 0;

    // Token history & spec-lookup-places state
    std::vector<int32_t> token_hist;
    int followed_pos = -1;       // expected next source index being followed
    int followed_streak = 0;     // consecutive accepted tokens in current followed run
    int steps_since_copy = 999;
    int cur_copy_k = 15;
    int consec_full_63 = 0;
    int run_len_sum = 0;
    int run_len_cnt = 0;

    // MTP adaptive-K state
    float q_ema[8] = {0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f};
    int consec_full_acc = 0;

    void launch(CUfunction fn, uint32_t gx, uint32_t bx, void** args,
                uint32_t gy = 1, uint32_t gz = 1, uint32_t smem_bytes = 0) {
        CU_CHECK(cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, smem_bytes, stream, args, nullptr));
    }

    void launch_coop(CUfunction fn, uint32_t gx, uint32_t bx, void** args, uint32_t smem_bytes = 0) {
        CU_CHECK(cuLaunchCooperativeKernel(fn, gx, 1, 1, bx, 1, 1, smem_bytes, stream, args));
    }

    void set_l2_pin(bool enable) {
        if (!d_l2_hot || l2_hot_bytes == 0) return;
        bool want = enable && ((opt9_mask & 0x400) != 0);
        if (want == l2_pin_active) return;
        if (want) {
            std::size_t prev = 0;
            if (aasm_pin_l2_window(stream, d_l2_hot, (std::size_t)l2_hot_bytes, (std::size_t)l2_hot_bytes, 1.0f,
                                   l2_limit_saved ? nullptr : &prev)) {
                if (!l2_limit_saved) { l2_prev_limit = prev; l2_limit_saved = true; }
                l2_pin_active = true;
            }
        } else {
            aasm_clear_l2_window(stream);
            l2_pin_active = false;
        }
    }

    void invalidate_graphs() {
        for (int p = 0; p < 2; ++p) {
            if (graph_exec_p[p]) { cuGraphExecDestroy(graph_exec_p[p]); graph_exec_p[p] = nullptr; }
            if (graph_p[p]) { cuGraphDestroy(graph_p[p]); graph_p[p] = nullptr; }
        }
        for (auto& kv : batch_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
        batch_graphs.clear();
        for (auto& kv : commit_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
        commit_graphs.clear();
        for (auto& kv : tree_commit_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
        tree_commit_graphs.clear();
        for (auto& kv : df_append_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
        df_append_graphs.clear();
        for (auto& kv : df_tree_draft_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
        df_tree_draft_graphs.clear();
        for (auto& kv : prefill_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
        prefill_graphs.clear();
    }

    void cast_f32_to_f16(CUdeviceptr src, CUdeviceptr dst, uint32_t n) {
        CUfunction fn = fn_pf_f32_to_f16 ? fn_pf_f32_to_f16 : u_f32_to_f16;
        if (!fn) {
            fprintf(stderr, "Missing f32_to_f16 utility kernel\n");
            exit(1);
        }
        void* a[] = {&src, &dst, &n};
        launch(fn, (n + 255u) / 256u, 256u, a);
    }

    // ================= DETERMINISTIC SPLIT-K HELPERS (ZERO FLOAT ATOMICS) =================
    void run_gemm_w8_sk_det(CUdeviceptr W, CUdeviceptr S, CUdeviceptr X, CUdeviceptr Out,
                            uint32_t M, uint32_t nt, uint32_t kt, uint32_t kps, uint32_t sk,
                            bool zero_if_legacy = true) {
        uint32_t m_blks = (M + 15u) / 16u;
        if (b_gemm_w8_sk_fused && db_sk_cnt && m_blks * ((nt + 3u) / 4u) <= 4096u) {
            void* a[] = {&W, &S, &X, &db_sk_partials, &Out, &db_sk_cnt, &M, &nt, &kt, &kps, &sk};
            launch(b_gemm_w8_sk_fused, (nt + 3u) / 4u, 128u, a, sk, m_blks);
        } else if (has_det_sk) {
            void* a[] = {&W, &S, &X, &db_sk_partials, &M, &nt, &kt, &kps, &sk};
            launch(b_gemm_w8_sk_part, (nt + 3u) / 4u, 128u, a, sk, m_blks);
            uint32_t total = M * nt * 8u;
            uint32_t no_silu = 0u;
            void* ar[] = {&db_sk_partials, &Out, &total, &sk, &no_silu};
            launch(b_reduce_sk_ord, (total + 255u) / 256u, 256u, ar);
        } else if (sk == 1u) {
            uint32_t u0 = 0u;
            void* a[] = {&W, &S, &X, &Out, &M, &nt, &kt, &u0};
            launch(b_gemm_w8, (nt + 3u) / 4u, 128u, a, m_blks);
        } else {
            if (!warned_legacy_atomics) {
                fprintf(stderr, "Warning: deterministic split-K kernels missing in batch cubin; falling back to legacy atomic SK\n");
                warned_legacy_atomics = true;
            }
            if (zero_if_legacy) {
                CU_CHECK(cuMemsetD8Async(Out, 0, (uint64_t)M * nt * 8ULL * 4ULL, stream));
            }
            void* a[] = {&W, &S, &X, &Out, &M, &nt, &kt, &kps};
            launch(b_gemm_w8_sk, (nt + 3u) / 4u, 128u, a, sk, m_blks);
        }
    }

    void run_gemm_w4_sk_det(CUdeviceptr W, CUdeviceptr S, CUdeviceptr X, CUdeviceptr Out,
                            uint32_t M, uint32_t nt, uint32_t kt, uint32_t kps, uint32_t sk,
                            bool zero_if_legacy = true) {
        uint32_t m_blks = (M + 15u) / 16u;
        if ((opt9_mask & 0x020) && o9_w4_sk_fused && db_sk_cnt && m_blks * ((nt + 3u) / 4u) <= 4096u) {
            void* a[] = {&W, &S, &X, &db_sk_partials, &Out, &db_sk_cnt, &M, &nt, &kt, &kps, &sk};
            launch(o9_w4_sk_fused, (nt + 3u) / 4u, 128u, a, sk, m_blks);
        } else if (has_det_sk) {
            void* a[] = {&W, &S, &X, &db_sk_partials, &M, &nt, &kt, &kps, &sk};
            launch(b_gemm_w4_sk_part, (nt + 3u) / 4u, 128u, a, sk, m_blks);
            uint32_t total = M * nt * 8u;
            uint32_t no_silu = 0u;
            void* ar[] = {&db_sk_partials, &Out, &total, &sk, &no_silu};
            launch(b_reduce_sk_ord, (total + 255u) / 256u, 256u, ar);
        } else if (sk == 1u) {
            void* a[] = {&W, &S, &X, &Out, &M, &nt, &kt};
            launch(b_gemm_w4, (nt + 3u) / 4u, 128u, a, m_blks);
        } else {
            if (!warned_legacy_atomics) {
                fprintf(stderr, "Warning: deterministic split-K kernels missing in batch cubin; falling back to legacy atomic SK\n");
                warned_legacy_atomics = true;
            }
            if (zero_if_legacy) {
                CU_CHECK(cuMemsetD8Async(Out, 0, (uint64_t)M * nt * 8ULL * 4ULL, stream));
            }
            void* a[] = {&W, &S, &X, &Out, &M, &nt, &kt, &kps};
            launch(b_gemm_w4_sk, (nt + 3u) / 4u, 128u, a, sk, m_blks);
        }
    }

    void run_gdn_recur_tree(CUdeviceptr s_in, CUdeviceptr s_out,
                            CUdeviceptr q, CUdeviceptr k, CUdeviceptr v,
                            CUdeviceptr dec, CUdeviceptr bet, CUdeviceptr core_o,
                            CUdeviceptr save_slot, CUdeviceptr load_slot,
                            CUdeviceptr win_path, uint32_t M) {
        CUfunction fn = nullptr;
        if (win_path != 0ULL) {
            fn = use_fp32_gdn_state ? (t_gdn_recur_cm_f32 ? t_gdn_recur_cm_f32 : t_gdn_recur_f32)
                                    : (t_gdn_recur_cm_bf16 ? t_gdn_recur_cm_bf16 : t_gdn_recur_bf16);
        } else if (tree_max_branches <= 2) {
            fn = use_fp32_gdn_state ? (t_gdn_recur2_f32 ? t_gdn_recur2_f32 : t_gdn_recur_f32)
                                    : (t_gdn_recur2_bf16 ? t_gdn_recur2_bf16 : t_gdn_recur_bf16);
        } else {
            fn = use_fp32_gdn_state ? t_gdn_recur_f32 : t_gdn_recur_bf16;
        }
        void* a[] = {&s_in, &s_out, &q, &k, &v, &dec, &bet, &core_o, &save_slot, &load_slot, &win_path, &M};
        launch(fn, 256u, 128u, a);
    }

    // ================= GDN RECURRENCE HELPER (FP32 OR BF16 STATE) =================
    void run_gdn_recur(CUdeviceptr s_in, CUdeviceptr s_out,
                       CUdeviceptr q, CUdeviceptr k, CUdeviceptr v,
                       CUdeviceptr dec, CUdeviceptr bet, CUdeviceptr core_o, uint32_t M) {
        if (!use_fp32_gdn_state) {
            void* a[] = {&s_in, &s_out, &q, &k, &v, &dec, &bet, &core_o, &M};
            launch(b_gdn_recur_multi, 256u, 128u, a);
            return;
        }
        if (b_gdn_recur_multi_f32) {
            void* a[] = {&s_in, &s_out, &q, &k, &v, &dec, &bet, &core_o, &M};
            launch(b_gdn_recur_multi_f32, 256u, 128u, a);
            return;
        }
        // Exact per-token FP32 recurrence fallback via gdn_delta_recur_f32_m1 (bit-identical to B=1)
        if (s_out != s_in) {
            CU_CHECK(cuMemcpyDtoDAsync(s_out, s_in, 32ULL * 128ULL * 128ULL * 4ULL, stream));
        }
        for (uint32_t m = 0; m < M; ++m) {
            CUdeviceptr qm = q + (uint64_t)m * 2048ULL * 4ULL;
            CUdeviceptr km = k + (uint64_t)m * 2048ULL * 4ULL;
            CUdeviceptr vm = v + (uint64_t)m * 4096ULL * 4ULL;
            CUdeviceptr dm = dec + (uint64_t)m * 32ULL * 4ULL;
            CUdeviceptr bm = bet + (uint64_t)m * 32ULL * 4ULL;
            CUdeviceptr om = core_o ? (core_o + (uint64_t)m * 4096ULL * 4ULL) : d_gdn_core_o;
            void* a[] = {&s_out, &qm, &km, &vm, &dm, &bm, &om};
            launch(fn_gdn_recur_f32, 256u, 128u, a);
        }
    }

    // ================= QSA INDEXER COMPRESSION HELPER =================
    void run_qsa_idx_compress(int layer_idx, CUdeviceptr idx_raw, CUdeviceptr idx_q_out,
                              CUdeviceptr partial_buf, uint32_t M, uint32_t start_pos, uint32_t commit_partial) {
        const LayerPtrs& L = layers[layer_idx];
        int qi = L.qsa_idx;
        uint32_t u_ms = (uint32_t)max_seq;
        CUdeviceptr kcomp = d_idx_k_comp[qi];
        void* a[] = {
            &idx_raw, const_cast<CUdeviceptr*>(&L.qsa_idx_qn), const_cast<CUdeviceptr*>(&L.qsa_idx_kn),
            &d_cos, &d_sin, &idx_q_out, &partial_buf, &kcomp,
            &M, &start_pos, &u_ms, &commit_partial
        };
        launch(fn_qsa_idx_prep, M, 128u, a);
    }

    void run_qsa_idx_compress_ptr(int layer_idx, CUdeviceptr idx_raw, CUdeviceptr idx_q_out,
                                  CUdeviceptr partial_buf, uint32_t M, CUdeviceptr start_pos_ptr, uint32_t commit_partial) {
        const LayerPtrs& L = layers[layer_idx];
        int qi = L.qsa_idx;
        uint32_t u_ms = (uint32_t)max_seq;
        CUdeviceptr kcomp = d_idx_k_comp[qi];
        void* a[] = {
            &idx_raw, const_cast<CUdeviceptr*>(&L.qsa_idx_qn), const_cast<CUdeviceptr*>(&L.qsa_idx_kn),
            &d_cos, &d_sin, &idx_q_out, &partial_buf, &kcomp,
            &M, &start_pos_ptr, &u_ms, &commit_partial
        };
        launch(fn_qsa_idx_prep_ptr, M, 128u, a);
    }

    // ================= EXACT B=1 LM-HEAD & OVERFLOW FALLBACK =================
    void enqueue_lm_head_m1(CUdeviceptr x_mixed_f16) {
        uint32_t nt_lm = VOCAB_NT, n_lm = VOCAB_SIZE;
        void* a_pr[] = {&x_mixed_f16, &d_lm_sumx, &d_lm_hnorm, &d_lm_bestkey, &d_lm_surv_cnt};
        launch(fn_lm_prep, 1u, 256u, a_pr);
        void* a_sc[] = {&d_lm_hi4, &d_lm_s, &x_mixed_f16, &d_lm_sumx, &d_lm_approx, &d_lm_bestkey, &nt_lm};
        launch(fn_lm_screen, 328u, 256u, a_sc);
        if (has_lm_multi) {
            void* a_tau[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &x_mixed_f16, &d_lm_bestkey, &d_lm_tau};
            launch(fn_lm_tau_multi, 1u, 32u, a_tau);
            void* a_s82[] = {&d_lm_approx, &d_lm_rl2, &d_lm_hnorm, &d_lm_tau, &d_lm_surv_ids, &d_lm_surv_cnt, &n_lm};
            launch(fn_lm_scan82_multi, 82u, 256u, a_s82);
            void* a_ex[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &x_mixed_f16, &d_lm_tau, &d_lm_surv_ids, &d_lm_surv_cnt, &d_lm_bestkey};
            launch(fn_lm_exact_multi, 164u, 256u, a_ex);
            uint32_t zero = 0u;
            void* a_up[] = {&d_lm_bestkey, &d_tok, &d_tok, &zero, &n_lm};
            launch(u_unpack_bk_tok, 1u, 1u, a_up);
        } else {
            void* a_tau[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &x_mixed_f16, &d_lm_bestkey, &d_lm_tau};
            launch(fn_lm_tau, 1u, 32u, a_tau);
            void* a_s82[] = {&d_lm_approx, &d_lm_rl2, &d_lm_hnorm, &d_lm_tau, &d_lm_surv_ids, &d_lm_surv_cnt, &n_lm};
            launch(fn_lm_scan82, 82u, 256u, a_s82);
            void* a_ex[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &x_mixed_f16, &d_lm_tau, &d_lm_surv_ids, &d_lm_surv_cnt, &d_tok};
            launch(fn_lm_exact, 1u, 256u, a_ex);
        }
    }

    void launch_lm_head_full_logits(CUdeviceptr x_f16, CUdeviceptr out_logits_f32, uint32_t M) {
        uint32_t n_lm = VOCAB_SIZE;
        void* a[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &x_f16, &out_logits_f32, &M, &n_lm};
        launch(fn_lm_full_logits, (n_lm + 127u) / 128u, 128u, a, M);
    }

    int32_t exact_argmax_m1_fallback(CUdeviceptr x_mixed_f16) {
        if (fn_lm_full_logits) {
            launch_lm_head_full_logits(x_mixed_f16, d_lm_approx, 1u);
            std::vector<float> h_log(VOCAB_SIZE);
            CU_CHECK(cuMemcpyDtoHAsync(h_log.data(), d_lm_approx, (uint64_t)VOCAB_SIZE * 4ULL, stream));
            CU_CHECK(cuStreamSynchronize(stream));
            float best_v = -INFINITY;
            uint32_t best_id = 0;
            for (uint32_t v = 0; v < VOCAB_SIZE; ++v) {
                float val = h_log[v];
                if (val > best_v || (val == best_v && v < best_id)) {
                    best_v = val;
                    best_id = v;
                }
            }
            return (int32_t)best_id;
        }
        // Batch tile-mask path has zero 4,096-survivor cap
        uint32_t M1 = 1u, nt_lm = VOCAB_NT, n_lm = VOCAB_SIZE;
        void* a1[] = {&x_mixed_f16, &db_lm_sumx, &db_lm_hnorm, &db_lm_bestkey, &db_lm_surv_ids};
        launch(b_lm_prep, 1u, 256u, a1);
        void* a2[] = {&d_lm_hi4, &d_lm_s, &x_mixed_f16, &db_lm_sumx, &db_lm_approx, &db_lm_bestkey, &M1, &nt_lm};
        launch(b_lm_screen, 656u, 128u, a2, 1u);
        void* a3[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &x_mixed_f16, &db_lm_bestkey, &db_lm_tau};
        launch(b_lm_tau, 1u, 32u, a3, 1u);
        void* a4[] = {&db_lm_approx, &d_lm_rl2, &db_lm_hnorm, &db_lm_tau, &db_lm_surv_ids, &n_lm};
        launch(b_lm_scan, 82u, 256u, a4, 1u);
        void* a5[] = {&d_lm_lo4, &d_lm_s, &x_mixed_f16, &db_lm_sumx, &db_lm_approx, &db_lm_surv_ids, &db_lm_bestkey, &M1, &nt_lm};
        launch(b_lm_exact, 656u, 128u, a5, 1u);
        uint64_t bk = 0;
        CU_CHECK(cuMemcpyDtoHAsync(&bk, db_lm_bestkey, 8, stream));
        CU_CHECK(cuStreamSynchronize(stream));
        return decode_bestkey_tok(bk);
    }

    int32_t read_b1_tok_checked(CUdeviceptr x_mixed_f16) {
        int32_t tok = 0;
        uint32_t scnt = 0;
        CU_CHECK(cuMemcpyDtoHAsync(&tok, d_tok, 4, stream));
        CU_CHECK(cuMemcpyDtoHAsync(&scnt, d_lm_surv_cnt, 4, stream));
        CU_CHECK(cuStreamSynchronize(stream));
        uint32_t surv_cap = has_lm_multi ? 65536u : 4096u;
        if (scnt > surv_cap) {
            if (legacy_lm_exact || has_lm_multi) {
                if (!warned_lm_overflow) {
                    fprintf(stderr, "Note: B=1 LM-head survivor overflow (%u > %u); using exact full rescore fallback\n", scnt, surv_cap);
                    warned_lm_overflow = true;
                }
                tok = exact_argmax_m1_fallback(x_mixed_f16);
                CU_CHECK(cuMemcpyHtoDAsync(d_tok, &tok, 4, stream));
                CU_CHECK(cuStreamSynchronize(stream));
            } else if (!warned_lm_overflow) {
                fprintf(stderr, "Note: B=1 LM-head survivor overflow (%u > %u); lm_head_rescore_exact_m1 rescanned full vocab\n", scnt, surv_cap);
                warned_lm_overflow = true;
            }
        }
        return tok;
    }

    // ================= B=1 DECODE STEP (CUDA GRAPH DENSE + SPARSE DIRECT) =================
    void enqueue_b1_step(bool run_lm_head = true, bool inc_pos = true, bool sparse_qsa_live = false, uint32_t live_pos = 0) {
        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &d_tok, &d_x4}; launch(fn_embed, 1u, 256u, a); }
        uint32_t u1 = 1u, nt33 = 33u, nt32 = 32u, nt80 = 80u, nt_qkvz = 1536u, nt_out = 256u, nt_qsa_qkv = 1152u, nt_ple = 1280u;
        CUfunction gdn_rec = (use_fp32_gdn_state && fn_gdn_recur_f32) ? fn_gdn_recur_f32 : fn_gdn_recur_bf16;
        bool proj_idx = has_qsa_idx && fn_qsa_idx_prep != nullptr;
        for (int l = 0; l < 40; ++l) {
            LayerPtrs& L = layers[l];
            if (l == 1) {
                void* a_cb[] = {&d_x4, &d_block_out, &d_inj, &L.ahc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4u, 256u, a_cb);
                void* a_pl[] = {&d_ple_ptrs, &d_tok, &d_ple_hist, &d_ple_mult, &d_ple_sizes, &d_ple_offs, &ple_scale, &eos_id, &d_ple_emb}; launch(fn_ple_lookup, 16u, 128u, a_pl);
                void* a_pkv[] = {&d_ple_kv_w, &d_ple_kv_s, &d_ple_emb, &d_qkvz, &nt_ple}; launch(fn_w8_2048_sk2, 320u, 256u, a_pkv);
                void* a_pg[] = {&d_x4, &d_qkvz, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_tok, &d_ple_hist}; launch(fn_ple_gate_conv, 4u, 256u, a_pg);
            }
            uint32_t dc = (l == 0 || l == 1) ? 0u : 1u;
            {
                void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &L.ahc_norm, &d_xn, &dc}; launch(fn_hc_cn, 4u, 256u, a_cn);
                void* a_dn[] = {&L.ahc_dw, &L.ahc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33}; launch(fn_hc_dn, 264u, 256u, a_dn);
                void* a_up[] = {&L.ahc_uw, &L.ahc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256u, 256u, a_up);
            }
            if (L.is_gdn) {
                void* a_qkvz[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &d_mixed, &d_qkvz, &nt_qkvz}; launch(fn_w4_2048_sk2, 384u, 256u, a_qkvz);
                CUdeviceptr gconv = d_gdn_conv[L.gdn_idx], gstate = d_gdn_state[L.gdn_idx];
                void* a_pre[] = {&d_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &d_qkvz, &L.gdn_conv1d, &gconv, &d_gdn_q, &d_gdn_k, &d_gdn_v, &d_gdn_dec, &d_gdn_bet}; launch(fn_gdn_pre, 96u, 128u, a_pre);
                void* a_rec[] = {&gstate, &d_gdn_q, &d_gdn_k, &d_gdn_v, &d_gdn_dec, &d_gdn_bet, &d_gdn_core_o}; launch(gdn_rec, 256u, 128u, a_rec);
                CUdeviceptr d_z = d_qkvz + 8192ULL * 4ULL;
                void* a_gn[] = {&d_gdn_core_o, &d_z, &L.gdn_norm, &d_attn_f16}; launch(fn_gdn_gnorm, 32u, 128u, a_gn);
                void* a_out[] = {&L.gdn_out_w, &L.gdn_out_s, &d_attn_f16, &d_block_out, &nt_out}; launch(fn_w4_4096_sk8, 256u, 256u, a_out);
            } else {
                int qi = L.qsa_idx;
                void* a_qkv[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &d_mixed, &d_qkvz, &nt_qsa_qkv}; launch(fn_w8_2048_sk2, 288u, 256u, a_qkv);
                if (proj_idx) {
                    CUdeviceptr iraw = d_b1_idx_raw[qi];
                    void* a_idx[] = {&L.qsa_idx_w, &L.qsa_idx_s, &d_mixed, &iraw, &nt80};
                    launch(fn_w8_2048_sk2, 20u, 256u, a_idx);
                }
                CUdeviceptr kc = d_kv_k[qi], vc = d_kv_v[qi];
                void* a_qp[] = {&d_qkvz, &L.qsa_qn, &L.qsa_kn, &d_cos, &d_sin, &d_pos, &d_qsa_q, &d_qsa_gate, &kc, &vc}; launch(fn_qsa_pre, 20u, 256u, a_qp);
                if (sparse_qsa_live) {
                    run_qsa_idx_compress(l, d_b1_idx_raw[qi], db_idx_q, d_idx_k_partial[qi], 1u, live_pos, 1u);
                    CUdeviceptr kcomp = d_idx_k_comp[qi];
                    CUfunction tk_fn = fn_qsa_idx_topk_fast ? fn_qsa_idx_topk_fast : fn_qsa_idx_topk;
                    void* a_tk[] = {&db_idx_q, &kcomp, &db_qsa_topk_blocks, &db_qsa_num_blocks, &u1, &live_pos};
                    launch(tk_fn, 1u, 256u, a_tk);
                    cast_f32_to_f16(d_qsa_q, db_qsa_q_f16, 4096u);
                    uint32_t u_ms = (uint32_t)max_seq;
                    void* a_fa[] = {&db_qsa_q_f16, &kc, &vc, &d_qsa_gate, &d_attn_f16, &db_qsa_topk_blocks, &db_qsa_num_blocks, &u1, &live_pos, &u_ms, &u1};
                    CUfunction fa_fn = fn_pf_qsa_fa2_sparse ? fn_pf_qsa_fa2_sparse : fn_pf_qsa_fa2;
                    uint32_t fa_sm = fn_pf_qsa_fa2_sparse ? sm_pf_qsa_fa2_sparse : sm_pf_qsa_fa2;
                    launch(fa_fn, 2u, 256u, a_fa, 1u, 1u, fa_sm);
                } else {
                    void* a_qa[] = {&d_qsa_q, &d_qsa_gate, &kc, &vc, &d_pos, &d_attn_f16}; launch(fn_qsa_attn, 16u, 256u, a_qa);
                }
                void* a_qo[] = {&L.qsa_o_w, &L.qsa_o_s, &d_attn_f16, &d_block_out, &nt_out}; launch(fn_w8_4096_sk8, 256u, 256u, a_qo);
            }
            {
                void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &L.mhc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4u, 256u, a_cn);
                void* a_dn[] = {&L.mhc_dw, &L.mhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33}; launch(fn_hc_dn, 264u, 256u, a_dn);
                void* a_up[] = {&L.mhc_uw, &L.mhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256u, 256u, a_up);
            }
            {
                void* a_rg[] = {&L.router_w, &L.sh_gate_w, &d_mixed, &d_router_logits, &d_sh_gate}; launch(fn_router_gemv, 257u, 128u, a_rg);
                void* a_rt[] = {&d_router_logits, &d_topk_ids, &d_topk_w}; launch(fn_router_topk, 1u, 256u, a_rt);
                void* a_w13[] = {&L.w13_w, &L.w13_s, &L.w13_s2g, &L.w13_s2u, &L.sh_gu_w, &L.sh_gu_s, &d_mixed, &d_topk_ids, &d_moe_inter, &d_sh_inter}; launch(fn_moe_w13, 288u, 256u, a_w13);
                void* a_w2[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &L.sh_d_w, &L.sh_d_s, &d_moe_inter, &d_sh_inter, &d_topk_ids, &d_topk_w, &d_sh_gate, &d_block_out}; launch(fn_moe_w2, 256u, 256u, a_w2);
            }
        }
        {
            void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &d_fhc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4u, 256u, a_cn);
            void* a_dn[] = {&d_fhc_dw, &d_fhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt32}; launch(fn_hc_dn, 256u, 256u, a_dn);
            void* a_up[] = {&d_fhc_uw, &d_fhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256u, 256u, a_up);
        }
        if (run_lm_head) enqueue_lm_head_m1(d_mixed);
        if (inc_pos) { void* a_ip[] = {&d_pos}; launch(fn_inc_pos, 1u, 1u, a_ip); }
    }

    void ensure_b1_graph(int parity) {
        if (graph_exec_p[parity]) return;
        CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
        enqueue_b1_step(true, true, false, 0u);
        CU_CHECK(cuStreamEndCapture(stream, &graph_p[parity]));
        CU_CHECK(cuGraphInstantiate(&graph_exec_p[parity], graph_p[parity], 0));
    }

    // ================= BATCHED PREFILL HELPER (pf_gemm_w8 / w4) =================
    void launch_pf_gemm_w8(CUdeviceptr W, CUdeviceptr S, CUdeviceptr X_f16, CUdeviceptr Out_f32,
                           CUdeviceptr Shift_i32, uint32_t M, uint32_t N, uint32_t K, uint32_t N_pad8, int fp32) {
        CUdeviceptr sh = fp32 ? 0ULL : Shift_i32;
        void* a[] = {&W, &S, &X_f16, &Out_f32, &sh, &M, &N, &K, &N_pad8};
        launch(fn_pf_gemm_w8[fp32], (N_pad8 + 127u) / 128u, 256u, a, (M + 63u) / 64u, 1u, sm_pf_w8[fp32]);
    }

    void launch_pf_gemm_w4(CUdeviceptr W, CUdeviceptr S, CUdeviceptr X_f16, CUdeviceptr Out_f32,
                           CUdeviceptr Shift_i32, uint32_t M, uint32_t N, uint32_t K, int fp32) {
        CUdeviceptr sh = fp32 ? 0ULL : Shift_i32;
        void* a[] = {&W, &S, &X_f16, &Out_f32, &sh, &M, &N, &K};
        launch(fn_pf_gemm_w4[fp32], (N + 127u) / 128u, 256u, a, (M + 63u) / 64u, 1u, sm_pf_w4[fp32]);
    }

    CUdeviceptr maybe_pow2_shift(CUdeviceptr x_in, CUdeviceptr x_out, CUdeviceptr shift_buf,
                                 uint32_t rows, uint32_t K, float thresh, int fp32, CUdeviceptr& out_shift) {
        if (fp32 || !fn_pf_pow2_shift) {
            out_shift = 0ULL;
            return x_in;
        }
        void* a[] = {&x_in, &x_out, &shift_buf, &rows, &K, &thresh};
        launch(fn_pf_pow2_shift, rows, 256u, a);
        out_shift = shift_buf;
        return x_out;
    }

    // ================= DETERMINISTIC BATCHED TARGET FORWARD (M = 1..128) =================
    // comb_mode: 0=skip combine, 1=flat bo, 2=split-K partials (bo_sk splits), 3=9-slot MoE (db_moe_slots)
    void run_hc_batch(uint32_t M, CUdeviceptr x4, CUdeviceptr bo, CUdeviceptr inj,
                      CUdeviceptr norm_w, CUdeviceptr dw, CUdeviceptr ds, CUdeviceptr uw, CUdeviceptr us,
                      CUdeviceptr mixed_out, uint32_t comb_mode, uint32_t nt_down, uint32_t bo_sk = 1u,
                      bool dw_is_w4 = false, bool uw_is_w4 = false) {
        uint32_t m_blks = (M + 15u) / 16u;
        uint32_t sk32 = (hc_sk == 8 || hc_sk == 16 || hc_sk == 32) ? (uint32_t)hc_sk : 32u;
        uint32_t kt64 = 64u, ks2 = kt64 / sk32, sn = nt_down * 8u;
        if (!dw_is_w4 && !uw_is_w4 && M <= 16u && (nt_down == 32u || nt_down == 33u) && (opt9_mask & 0x010) && can_coop_hc_all && o9_hc_all) {
            uint32_t fm = (comb_mode == 0u) ? 0u : ((comb_mode == 3u) ? 2u : 1u);
            uint32_t fsk = (comb_mode == 2u) ? bo_sk : ((comb_mode == 3u) ? 9u : 1u);
            uint32_t sk8 = 8u;
            void* a[] = {&x4, &bo, &inj, &norm_w, &db_xn, &dw, &ds, &db_sk_partials, &db_hc_raw, &db_sk_cnt, &d_hc_cnt_cn,
                         &fm, &fsk, &M, &nt_down, &sk8, &uw, &us, &mixed_out, &d_hc_cnt_dn, &sn};
            launch_coop(o9_hc_all, 82u, 128u, a);
            return;
        }
        if (!dw_is_w4 && !uw_is_w4 && M <= 16u && (nt_down == 32u || nt_down == 33u) && (opt9_mask & 0x008) && can_coop_hc_dn && o9_hc_cn_dn) {
            uint32_t fm = (comb_mode == 0u) ? 0u : ((comb_mode == 3u) ? 2u : 1u);
            uint32_t fsk = (comb_mode == 2u) ? bo_sk : ((comb_mode == 3u) ? 9u : 1u);
            CUdeviceptr out_p = (has_det_sk && b_hc_up_sk) ? 0ULL : db_hc_raw;
            void* ad[] = {&x4, &bo, &inj, &norm_w, &db_xn, &dw, &ds, &db_sk_partials, &out_p, &db_sk_cnt, &d_hc_cnt_cn,
                          &fm, &fsk, &M, &nt_down, &sk32};
            launch_coop(o9_hc_cn_dn, 72u, 128u, ad);
            if (has_det_sk && b_hc_up_sk) {
                void* au[] = {&uw, &us, &db_sk_partials, &db_xn, &mixed_out, &inj, &M, &sn, &sk32};
                launch(b_hc_up_sk, 256u, 128u, au, m_blks);
            } else {
                void* a[] = {&uw, &us, &db_hc_raw, &db_xn, &mixed_out, &inj, &M, &sn};
                launch(b_hc_up_wave ? b_hc_up_wave : b_hc_up_mix_mma, b_hc_up_wave ? (uint32_t)hc_up_gx : 256u, 128u, a, m_blks);
            }
            return;
        }
        if (b_hc_cn_fused) {
            uint32_t fm = (comb_mode == 0u) ? 0u : ((comb_mode == 3u) ? 2u : 1u);
            uint32_t fsk = (comb_mode == 2u) ? bo_sk : ((comb_mode == 3u) ? 9u : 1u);
            void* a[] = {&x4, &bo, &inj, &norm_w, &db_xn, &fm, &fsk, &M};
            launch(b_hc_cn_fused, 4u, 256u, a, M);
        } else {
            uint32_t do_comb = (comb_mode != 0u) ? 1u : 0u;
            void* a[] = {&x4, &bo, &inj, &norm_w, &db_xn, &do_comb, &db_hc_raw};
            launch(b_hc_cn, 4u, 256u, a, M);
        }
        if (!dw_is_w4 && !uw_is_w4 && has_det_sk && b_hc_up_sk) {
            void* ad[] = {&dw, &ds, &db_xn, &db_sk_partials, &M, &nt_down, &kt64, &ks2, &sk32};
            launch(b_gemm_w8_sk_part, (nt_down + 3u) / 4u, 128u, ad, sk32, m_blks);
            void* au[] = {&uw, &us, &db_sk_partials, &db_xn, &mixed_out, &inj, &M, &sn, &sk32};
            launch(b_hc_up_sk, 256u, 128u, au, m_blks);
        } else {
            if (dw_is_w4) run_gemm_w4_sk_det(dw, ds, db_xn, db_hc_raw, M, nt_down, kt64, ks2, sk32, /*zero_if_legacy=*/false);
            else run_gemm_w8_sk_det(dw, ds, db_xn, db_hc_raw, M, nt_down, kt64, ks2, sk32, /*zero_if_legacy=*/false);
            void* a[] = {&uw, &us, &db_hc_raw, &db_xn, &mixed_out, &inj, &M, &sn};
            if (uw_is_w4 && o9_hc_up_wave_w4) {
                launch(o9_hc_up_wave_w4, (uint32_t)hc_up_gx, 128u, a, m_blks);
            } else {
                launch(b_hc_up_wave ? b_hc_up_wave : b_hc_up_mix_mma, b_hc_up_wave ? (uint32_t)hc_up_gx : 256u, 128u, a, m_blks);
            }
        }
    }

    void run_moe_batch_det(uint32_t M, CUdeviceptr mixed_in, CUdeviceptr block_out,
                           CUdeviceptr rw, CUdeviceptr sgw, CUdeviceptr sh_gu_w, CUdeviceptr sh_gu_s,
                           CUdeviceptr sh_d_w, CUdeviceptr sh_d_s,
                           CUdeviceptr w13_w, CUdeviceptr w13_s, CUdeviceptr w13_s2g, CUdeviceptr w13_s2u,
                           CUdeviceptr w2_w, CUdeviceptr w2_s, CUdeviceptr w2_s2, bool skip_slot_reduce = false) {
        uint32_t m_blks = (M + 15u) / 16u;
        uint32_t m8_blks = (M + 7u) / 8u;
        uint32_t max_ch = std::min<uint32_t>(M * 8u, 256u + M);
        if (M <= 16u && (opt9_mask & 0x004) && o9_router_fused && d_router_cnt) {
            void* a[] = {&rw, &sgw, &mixed_in, &db_router_log, &db_sh_gate, &db_topk_ids, &db_topk_w,
                         &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks, &d_router_cnt, &M};
            launch(o9_router_fused, 65u, 128u, a);
        } else {
        if (M <= 16u && b_router_m16) {
            void* a[] = {&rw, &sgw, &mixed_in, &db_router_log, &db_sh_gate, &M};
            launch(b_router_m16, 65u, 128u, a);
        } else if (b_router_v2) {
            void* a[] = {&rw, &sgw, &mixed_in, &db_router_log, &db_sh_gate, &M};
            launch(b_router_v2, 257u, 32u, a, m8_blks);
        } else {
            void* a[] = {&rw, &sgw, &mixed_in, &db_router_log, &db_sh_gate, &M};
            launch(b_router_gemv, 257u, 32u, a);
        }
        if (M <= 16u && b_router_tk_grp) {
            void* a[] = {&db_router_log, &db_topk_ids, &db_topk_w, &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks, &M};
            launch(b_router_tk_grp, 1u, 256u, a);
        } else {
            { void* a[] = {&db_router_log, &db_topk_ids, &db_topk_w, &block_out}; launch(b_router_topk, M, 256u, a); }
            { void* a[] = {&db_topk_ids, &M, &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks}; launch(b_moe_group, 1u, 256u, a); }
        }
        }
        CUfunction fn_w13 = ((opt9_mask & 0x040) && o9_moe_w13_f16) ? o9_moe_w13_f16 : b_moe_w13;
        {
            void* a[] = {&w13_w, &w13_s, &w13_s2g, &w13_s2u, &mixed_in, &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks, &db_moe_inter, &sh_gu_w, &sh_gu_s, &db_sh_inter, &M, &max_ch};
            launch(fn_w13, 16u, 128u, a, max_ch + m_blks);
        }
        if (has_det_moe) {
            CUfunction fn_w2 = ((opt9_mask & 0x8000) && o9_moe_w2_f16) ? o9_moe_w2_f16 : b_moe_w2_slots;
            // Exact ABI arg order for moe_w2_dedup_mma_slots (qwen4-prefill-abi.md §2.4)
            void* a[] = {&w2_w, &w2_s, &w2_s2, &sh_d_w, &sh_d_s, &db_moe_inter, &db_sh_inter,
                         &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks,
                         &db_topk_w, &db_sh_gate, &db_moe_slots, &M, &max_ch};
            launch(fn_w2, 64u, 128u, a, max_ch + m_blks);
            if (!skip_slot_reduce) {
                void* ar[] = {&db_moe_slots, &block_out, &M};
                launch(b_moe_red_slots9, M * 8u, 256u, ar);
            }
        } else {
            if (!warned_legacy_atomics) {
                fprintf(stderr, "Warning: moe_w2_dedup_mma_slots missing in batch cubin; falling back to legacy atomic moe_w2\n");
                warned_legacy_atomics = true;
            }
            void* a[] = {&w2_w, &w2_s, &w2_s2, &db_moe_inter, &db_topk_w, &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks, &block_out, &sh_d_w, &sh_d_s, &db_sh_inter, &db_sh_gate, &M, &max_ch};
            launch(b_moe_w2, 64u, 128u, a, max_ch + m_blks);
        }
    }

    // High-speed HMMA.F16/F32 grouped MoE reused for M = 16..128 verify (writes directly into db_x4)
    void run_moe_batch_pf(uint32_t M, LayerPtrs& L, int fp32) {
        uint32_t m8_blks = (M + 7u) / 8u;
        uint32_t L_tot = M * 8u;
        uint32_t nch = (L_tot + 255u) / 256u;
        uint32_t max_t64 = (L_tot + 63u) / 64u + 256u;
        uint32_t max_t32 = 256u, max_t16 = 256u;
        if (b_router_v2) {
            void* a[] = {&L.router_w, &L.sh_gate_w, &db_mixed, &db_router_log, &db_sh_gate, &M};
            launch(b_router_v2, 257u, 32u, a, m8_blks);
        } else {
            void* a[] = {&L.router_w, &L.sh_gate_w, &db_mixed, &db_router_log, &db_sh_gate, &M};
            launch(b_router_gemv, 257u, 32u, a);
        }
        { void* a[] = {&db_router_log, &db_topk_ids, &db_topk_w, &db_block_out}; launch(b_router_topk, M, 256u, a); }
        { void* a[] = {&db_topk_ids, &db_pf_local_rank, &db_pf_counts, &L_tot, &nch}; launch(fn_pf_moe_hist, nch, 256u, a); }
        {
            void* a[] = {&db_topk_ids, &db_pf_local_rank, &db_pf_counts, &db_pf_sorted_route,
                         &db_pf_tiles64, &db_pf_tiles32, &db_pf_tiles16, &db_pf_tile_counts, &L_tot, &nch};
            launch(fn_pf_moe_scan_scatter, 1u, 256u, a);
        }
        CUdeviceptr sh_x = 0ULL;
        CUdeviceptr x_in = maybe_pow2_shift(db_mixed, db_xshift, db_shift, M, 2048u, 64.0f, fp32, sh_x);
        // Shared expert gate+up
        launch_pf_gemm_w8(L.sh_gu_w, L.sh_gu_s, x_in, db_sh_raw, sh_x, M, 1024u, 2048u, 1024u, fp32);
        { uint32_t inter512 = 512u; void* a[] = {&db_sh_raw, &db_sh_inter, &inter512}; launch(b_silu_mul, 2u, 256u, a, M); }
        // Routed W13 (dynamic bm64/32/16)
        CUdeviceptr tc64 = db_pf_tile_counts, tc32 = db_pf_tile_counts + 4ULL, tc16 = db_pf_tile_counts + 8ULL;
        if (M >= 5u) {
            void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2_pair, &x_in, &sh_x, &db_pf_sorted_route, &db_pf_tiles64, &tc64, &db_moe_inter, &max_t64};
            launch(fn_pf_moe_w13_64[fp32], 8u, 256u, a, max_t64, 1u, sm_pf_w13_64[fp32]);
        }
        {
            void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2_pair, &x_in, &sh_x, &db_pf_sorted_route, &db_pf_tiles32, &tc32, &db_moe_inter, &max_t32};
            launch(fn_pf_moe_w13_32[fp32], 8u, 256u, a, max_t32, 1u, sm_pf_w13_32[fp32]);
        }
        {
            void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2_pair, &x_in, &sh_x, &db_pf_sorted_route, &db_pf_tiles16, &tc16, &db_moe_inter, &max_t16};
            launch(fn_pf_moe_w13_16[fp32], 8u, 256u, a, max_t16, 1u, sm_pf_w13_16[fp32]);
        }
        // Shared expert down
        CUdeviceptr sh_si = 0ULL;
        CUdeviceptr si_in = maybe_pow2_shift(db_sh_inter, db_sh_inter, db_shift, M, 512u, 128.0f, fp32, sh_si);
        launch_pf_gemm_w8(L.sh_d_w, L.sh_d_s, si_in, db_moe_sh_out, sh_si, M, 2048u, 512u, 2048u, fp32);
        // Routed W2 (dynamic bm64/32/16 -> slot-indexed [M, 8, 2048] f32)
        CUdeviceptr sh_mi = 0ULL;
        CUdeviceptr mi_in = maybe_pow2_shift(db_moe_inter, db_moe_inter, db_shift, L_tot, 512u, 64.0f, fp32, sh_mi);
        if (M >= 5u) {
            void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &mi_in, &sh_mi, &db_pf_sorted_route, &db_topk_w, &db_pf_tiles64, &tc64, &db_moe_slots, &max_t64};
            launch(fn_pf_moe_w2_64[fp32], 16u, 256u, a, max_t64, 1u, sm_pf_w2_64[fp32]);
        }
        {
            void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &mi_in, &sh_mi, &db_pf_sorted_route, &db_topk_w, &db_pf_tiles32, &tc32, &db_moe_slots, &max_t32};
            launch(fn_pf_moe_w2_32[fp32], 16u, 256u, a, max_t32, 1u, sm_pf_w2_32[fp32]);
        }
        {
            void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &mi_in, &sh_mi, &db_pf_sorted_route, &db_topk_w, &db_pf_tiles16, &tc16, &db_moe_slots, &max_t16};
            launch(fn_pf_moe_w2_16[fp32], 16u, 256u, a, max_t16, 1u, sm_pf_w2_16[fp32]);
        }
        // Deterministic ordered reduce directly into db_x4 (no next_norm so HC combine is simply skipped next layer)
        uint32_t no_norm = 0u;
        void* ar[] = {&db_moe_slots, &db_moe_sh_out, &db_sh_gate, &db_x4, &db_inj, &L.mhc_norm, &db_xn, &M, &no_norm};
        launch(fn_pf_moe_reduce_hc_cn, M, 256u, ar, 1u);
    }

    void enqueue_target_batch_body(uint32_t M, bool run_lm_head, bool save_for_commit,
                                   bool capture_df_taps, bool need_mtp_x4,
                                   bool sparse_qsa_live, uint32_t live_pos0,
                                   bool is_tree = false) {
        uint32_t m_blks = (M + 15u) / 16u;
        uint32_t u0 = 0u, u1 = 1u, kt16 = 16u, kt32 = 32u, ks8 = 8u, sk4 = 4u;
        uint32_t nt_qkvz = 1536u, nt_out = 256u, nt_qsa_qkv = 1152u, nt_ple = 1280u, nt_idx = 80u, nt_lm = VOCAB_NT, n_lm = VOCAB_SIZE;
        int fp32 = prefill_fp32 ? 1 : 0;
        bool use_pf_wide = (!is_tree) && (M >= (uint32_t)verify_pf_min) && prefill_ready && (verify_use_pf != 0);
        bool use_pf_out = (!is_tree) && (M >= (uint32_t)verify_pf_min) && prefill_ready && (verify_use_pf != 0);
        bool use_pf_moe = (!is_tree) && (M >= (uint32_t)verify_pf_min) && prefill_ready && (verify_use_pf != 0);
        bool proj_idx = has_qsa_idx && (fn_qsa_idx_prep != nullptr) && !skip_qsa_idx;
        bool moe_combined = false;
        bool fuse_moe_red = has_det_moe && (b_hc_cn_fused != nullptr);
        bool fuse_out_sk = has_det_sk && (b_hc_cn_fused != nullptr);
        bool moe_in_slots = false;
        bool use_cs = (M <= 16u) && ((opt9_mask & 0x080) != 0);
        CUfunction fn_w4_cur = (use_cs && o9_w4_cs) ? o9_w4_cs : b_gemm_w4;
        CUfunction fn_w8_cur = (use_cs && o9_w8_cs) ? o9_w8_cs : b_gemm_w8;
        bool dw4_1 = (d_dense_w4_arena != 0) && (dense_w4 >= 1);
        bool dw4_2 = dw4_1 && (dense_w4 >= 2) && (o9_hc_up_wave_w4 != nullptr);

        struct ScopedHotL2 {
            Qwen4SpecEngine* E;
            bool active;
            ScopedHotL2(Qwen4SpecEngine* e, bool on) : E(e), active(on) { if (active) flip(); }
            ~ScopedHotL2() { if (active) flip(); }
            void flip() {
                std::swap(E->db_x4, E->hot_l2.x4); std::swap(E->db_xn, E->hot_l2.xn);
                std::swap(E->db_hc_raw, E->hot_l2.hc_raw); std::swap(E->db_inj, E->hot_l2.inj);
                std::swap(E->db_mixed, E->hot_l2.mixed); std::swap(E->db_block_out, E->hot_l2.block_out);
                std::swap(E->db_attn_f16, E->hot_l2.attn_f16);
                std::swap(E->db_router_log, E->hot_l2.router_log); std::swap(E->db_sh_gate, E->hot_l2.sh_gate);
                std::swap(E->db_topk_ids, E->hot_l2.topk_ids); std::swap(E->db_topk_w, E->hot_l2.topk_w);
                std::swap(E->db_chunk_eid, E->hot_l2.chunk_eid); std::swap(E->db_chunk_off, E->hot_l2.chunk_off);
                std::swap(E->db_chunk_cnt, E->hot_l2.chunk_cnt); std::swap(E->db_sorted_ms, E->hot_l2.sorted_ms);
                std::swap(E->db_num_chunks, E->hot_l2.num_chunks);
                std::swap(E->db_moe_inter, E->hot_l2.moe_inter); std::swap(E->db_sh_inter, E->hot_l2.sh_inter);
                std::swap(E->db_sk_partials, E->hot_l2.sk_partials); std::swap(E->db_sk_cnt, E->hot_l2.sk_cnt);
                std::swap(E->db_moe_slots, E->hot_l2.moe_slots);
            }
        } hot_guard(this, (M <= 16u) && run_lm_head && (d_l2_hot != 0) && ((opt9_mask & 0x400) != 0));

        { CUdeviceptr tok_ptr = is_tree ? d_tree_toks : db_toks; void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &tok_ptr, &db_x4}; launch(b_embed, M, 256u, a); }

        for (int l = 0; l < 40; ++l) {
            LayerPtrs& L = layers[l];
            if (l == 1) {
                if (!moe_combined) {
                    if (moe_in_slots && b_hc_cn_fused) {
                        uint32_t fm2 = 2u, fsk9 = 9u;
                        void* a_cb[] = {&db_x4, &db_moe_slots, &db_inj, &L.ahc_norm, &db_xn, &fm2, &fsk9, &M};
                        launch(b_hc_cn_fused, 4u, 256u, a_cb, M);
                    } else {
                        void* a_cb[] = {&db_x4, &db_block_out, &db_inj, &L.ahc_norm, &db_xn, &u1, &db_hc_raw};
                        launch(b_hc_cn, 4u, 256u, a_cb, M);
                    }
                }
                if (save_for_commit && !is_tree) {
                    CU_CHECK(cuMemcpyDtoDAsync(d_ple_x4_snap, db_x4, (uint64_t)M * 32768ULL, stream));
                }
                if (is_tree) {
                    void* a[] = {&d_ple_ptrs, &d_tree_toks, &d_ple_hist, &d_ple_mult, &d_ple_sizes, &d_ple_offs, &ple_scale, &eos_id, &db_ple_emb, &d_tree_parent};
                    launch(t_ple_lookup, 16u, 128u, a, M);
                } else {
                    void* a[] = {&d_ple_ptrs, &db_toks, &d_ple_hist, &d_ple_mult, &d_ple_sizes, &d_ple_offs, &ple_scale, &eos_id, &db_ple_emb};
                    launch(b_ple_lookup, 16u, 128u, a, M);
                }
                CUdeviceptr pkv_dst = (save_for_commit && !is_tree) ? d_ple_kv_sav : db_qkvz;
                if (use_pf_wide) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr px = maybe_pow2_shift(db_ple_emb, db_xshift, db_shift, M, 2048u, 128.0f, fp32, sh);
                    launch_pf_gemm_w8(d_ple_kv_w, d_ple_kv_s, px, pkv_dst, sh, M, 10240u, 2048u, 10240u, fp32);
                } else if (dw4_1) {
                    void* a[] = {&d_ple_kv_w4, &d_ple_kv_s4, &db_ple_emb, &pkv_dst, &M, &nt_ple, &kt16};
                    launch(fn_w4_cur, 320u, 128u, a, m_blks);
                } else {
                    void* a[] = {&d_ple_kv_w, &d_ple_kv_s, &db_ple_emb, &pkv_dst, &M, &nt_ple, &kt16, &u0};
                    launch(b_gemm_w8, 320u, 128u, a, m_blks);
                }
                if (is_tree) {
                    CUdeviceptr nullp = 0ULL;
                    void* a[] = {&db_x4, &pkv_dst, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_st, &d_ple_gvn_scratch, &d_tree_parent, &nullp, &M, &u0};
                    launch(t_ple_gate_conv, 4u, 256u, a);
                } else {
                    void* a[] = {&db_x4, &pkv_dst, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &M};
                    launch(b_ple_gate_conv, 4u, 256u, a);
                }
            }

            uint32_t dc = (l == 0 || l == 1 || moe_combined) ? 0u : (moe_in_slots ? 3u : 1u);
            CUdeviceptr attn_hc_bo = (dc == 3u) ? db_moe_slots : db_block_out;
            run_hc_batch(M, db_x4, attn_hc_bo, db_inj, L.ahc_norm,
                         dw4_1 ? L.ahc_dw4 : L.ahc_dw, dw4_1 ? L.ahc_ds4 : L.ahc_ds,
                         dw4_2 ? L.ahc_uw4 : L.ahc_uw, dw4_2 ? L.ahc_us4 : L.ahc_us,
                         db_mixed, dc, 33u, 1u, dw4_1, dw4_2);

            if (capture_df_taps && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36)) {
                uint32_t slot = (uint32_t)((l - 20) / 4);
                void* at[] = {&db_mixed, &db_df_taps, &slot};
                launch(df_tap_copy, 1u, 256u, at, M);
            }

            if (L.is_gdn) {
                int gi = L.gdn_idx;
                CUdeviceptr qkvz_buf = save_for_commit ? d_sav_qkvz[gi] : db_qkvz;
                CUdeviceptr q_buf = save_for_commit ? d_sav_q[gi] : d_sav_q[0];
                CUdeviceptr k_buf = save_for_commit ? d_sav_k[gi] : d_sav_k[0];
                CUdeviceptr v_buf = save_for_commit ? d_sav_v[gi] : d_sav_v[0];
                CUdeviceptr dec_buf = save_for_commit ? d_sav_dec[gi] : d_sav_dec[0];
                CUdeviceptr bet_buf = save_for_commit ? d_sav_bet[gi] : d_sav_bet[0];
                if (use_pf_wide) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr mx = maybe_pow2_shift(db_mixed, db_xshift, db_shift, M, 2048u, 128.0f, fp32, sh);
                    launch_pf_gemm_w4(L.gdn_qkvz_w, L.gdn_qkvz_s, mx, qkvz_buf, sh, M, 12288u, 2048u, fp32);
                } else {
                    void* a[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &db_mixed, &qkvz_buf, &M, &nt_qkvz, &kt16};
                    launch(fn_w4_cur, 384u, 128u, a, m_blks);
                }
                bool gdn_rg_fused = false;
                if (is_tree) {
                    void* a[] = {&db_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &qkvz_buf, &L.gdn_conv1d,
                                 &d_gdn_conv[gi], &d_gdn_conv_end[gi], &q_buf, &k_buf, &v_buf, &dec_buf, &bet_buf, &M, &d_tree_parent};
                    launch(t_gdn_pre, 96u, 128u, a);
                    CUfunction rg_fn = nullptr;
                    if (M <= 16u && (opt9_mask & 0x002)) {
                        if (tree_max_branches <= 2) rg_fn = use_fp32_gdn_state ? o9_gdn_rg2_f32 : o9_gdn_rg2_bf16;
                        if (!rg_fn) rg_fn = use_fp32_gdn_state ? o9_gdn_rg_f32 : o9_gdn_rg_bf16;
                    }
                    if (rg_fn) {
                        CUdeviceptr nullp = 0ULL;
                        CUdeviceptr zbo = fuse_out_sk ? 0ULL : db_block_out;
                        void* ar[] = {&d_gdn_state[gi], &nullp, &q_buf, &k_buf, &v_buf, &dec_buf, &bet_buf,
                                      &qkvz_buf, &L.gdn_norm, &db_attn_f16, &zbo, &d_tree_save_slot, &d_tree_load_slot, &nullp, &M};
                        launch(rg_fn, 32u, 512u, ar);
                        gdn_rg_fused = true;
                    } else {
                        run_gdn_recur_tree(d_gdn_state[gi], 0ULL, q_buf, k_buf, v_buf, dec_buf, bet_buf, db_gdn_core_o, d_tree_save_slot, d_tree_load_slot, 0ULL, M);
                    }
                } else {
                    void* a[] = {&db_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &qkvz_buf, &L.gdn_conv1d,
                                 &d_gdn_conv[gi], &d_gdn_conv_end[gi], &q_buf, &k_buf, &v_buf, &dec_buf, &bet_buf, &M};
                    launch(b_gdn_pre, 96u, 128u, a);
                    run_gdn_recur(d_gdn_state[gi], d_gdn_state_end[gi], q_buf, k_buf, v_buf, dec_buf, bet_buf, db_gdn_core_o, M);
                }
                if (!gdn_rg_fused) { void* a[] = {&db_gdn_core_o, &qkvz_buf, &L.gdn_norm, &db_attn_f16, &db_block_out}; launch(b_gdn_gnorm, 32u, 128u, a, M); }
                if (use_pf_out) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr ax = maybe_pow2_shift(db_attn_f16, db_attn_f16, db_shift, M, 4096u, 128.0f, fp32, sh);
                    launch_pf_gemm_w4(L.gdn_out_w, L.gdn_out_s, ax, db_block_out, sh, M, 2048u, 4096u, fp32);
                } else if (fuse_out_sk) {
                    void* a[] = {&L.gdn_out_w, &L.gdn_out_s, &db_attn_f16, &db_sk_partials, &M, &nt_out, &kt32, &ks8, &sk4};
                    launch(b_gemm_w4_sk_part, (nt_out + 3u) / 4u, 128u, a, sk4, m_blks);
                } else {
                    run_gemm_w4_sk_det(L.gdn_out_w, L.gdn_out_s, db_attn_f16, db_block_out, M, nt_out, kt32, ks8, sk4, /*zero_if_legacy=*/false);
                }
            } else {
                int qi = L.qsa_idx;
                if (use_pf_wide) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr mx = maybe_pow2_shift(db_mixed, db_xshift, db_shift, M, 2048u, 128.0f, fp32, sh);
                    launch_pf_gemm_w8(L.qsa_qkv_w, L.qsa_qkv_s, mx, db_qkvz, sh, M, 9216u, 2048u, 9216u, fp32);
                } else if (dw4_1) {
                    void* a[] = {&L.qsa_qkv_w4, &L.qsa_qkv_s4, &db_mixed, &db_qkvz, &M, &nt_qsa_qkv, &kt16};
                    launch(fn_w4_cur, 288u, 128u, a, m_blks);
                } else {
                    void* a[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &db_mixed, &db_qkvz, &M, &nt_qsa_qkv, &kt16, &u0};
                    launch(fn_w8_cur, 288u, 128u, a, m_blks);
                }
                if (proj_idx) {
                    CUdeviceptr iraw = d_sav_idx_raw[qi];
                    void* a[] = {&L.qsa_idx_w, &L.qsa_idx_s, &db_mixed, &iraw, &M, &nt_idx, &kt16, &u0};
                    launch(b_gemm_w8, 20u, 128u, a, m_blks);
                }
                if (is_tree) {
                    void* a[] = {&db_qkvz, &L.qsa_qn, &L.qsa_kn, &d_cos, &d_sin, &d_pos, &db_qsa_q, &db_qsa_gate, &d_kv_k[qi], &d_kv_v[qi], &d_tree_depth};
                    launch(t_qsa_pre, 20u, 256u, a, M);
                    CUdeviceptr zbo = fuse_out_sk ? 0ULL : db_block_out;
                    void* af[] = {&db_qsa_q, &db_qsa_gate, &d_kv_k[qi], &d_kv_v[qi], &d_pos, &db_attn_f16, &zbo, &d_tree_ancmask, &M};
                    launch(t_qsa_attn, 16u, 256u, af, M);
                } else {
                { void* a[] = {&db_qkvz, &L.qsa_qn, &L.qsa_kn, &d_cos, &d_sin, &d_pos, &db_qsa_q, &db_qsa_gate, &d_kv_k[qi], &d_kv_v[qi]}; launch(b_qsa_pre, 20u, 256u, a, M); }
                if (sparse_qsa_live) {
                    CU_CHECK(cuMemcpyDtoDAsync(d_idx_k_partial_end[qi], d_idx_k_partial[qi], 4ULL * 128ULL * 4ULL, stream));
                    run_qsa_idx_compress(l, d_sav_idx_raw[qi], db_idx_q, d_idx_k_partial_end[qi], M, live_pos0, 1u);
                    CUdeviceptr kcomp = d_idx_k_comp[qi];
                    CUfunction tk_fn = fn_qsa_idx_topk_fast ? fn_qsa_idx_topk_fast : fn_qsa_idx_topk;
                    void* a_tk[] = {&db_idx_q, &kcomp, &db_qsa_topk_blocks, &db_qsa_num_blocks, &M, &live_pos0};
                    launch(tk_fn, M, 256u, a_tk);
                    cast_f32_to_f16(db_qsa_q, db_qsa_q_f16, M * 4096u);
                    uint32_t u_ms = (uint32_t)max_seq;
                    void* a_fa[] = {&db_qsa_q_f16, &d_kv_k[qi], &d_kv_v[qi], &db_qsa_gate, &db_attn_f16, &db_qsa_topk_blocks, &db_qsa_num_blocks, &M, &live_pos0, &u_ms, &u1};
                    CUfunction fa_fn = fn_pf_qsa_fa2_sparse ? fn_pf_qsa_fa2_sparse : fn_pf_qsa_fa2;
                    uint32_t fa_sm = fn_pf_qsa_fa2_sparse ? sm_pf_qsa_fa2_sparse : sm_pf_qsa_fa2;
                    launch(fa_fn, 2u, 256u, a_fa, (M + 7u) / 8u, 1u, fa_sm);
                } else if (M >= 16u && b_qsa_attn_mma) {
                    uint32_t m2_blks = (M + 1u) / 2u;
                    void* a[] = {&db_qsa_q, &db_qsa_gate, &d_kv_k[qi], &d_kv_v[qi], &d_pos, &db_attn_f16, &db_block_out, &M};
                    launch(b_qsa_attn_mma, 2u, 128u, a, m2_blks);
                } else {
                    void* a[] = {&db_qsa_q, &db_qsa_gate, &d_kv_k[qi], &d_kv_v[qi], &d_pos, &db_attn_f16, &db_block_out};
                    launch(b_qsa_attn, 16u, 256u, a, M);
                }
                }
                if (use_pf_out) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr ax = maybe_pow2_shift(db_attn_f16, db_attn_f16, db_shift, M, 4096u, 128.0f, fp32, sh);
                    launch_pf_gemm_w8(L.qsa_o_w, L.qsa_o_s, ax, db_block_out, sh, M, 2048u, 4096u, 2048u, fp32);
                } else if (fuse_out_sk) {
                    if (dw4_1) {
                        void* a[] = {&L.qsa_o_w4, &L.qsa_o_s4, &db_attn_f16, &db_sk_partials, &M, &nt_out, &kt32, &ks8, &sk4};
                        launch(b_gemm_w4_sk_part, (nt_out + 3u) / 4u, 128u, a, sk4, m_blks);
                    } else {
                        void* a[] = {&L.qsa_o_w, &L.qsa_o_s, &db_attn_f16, &db_sk_partials, &M, &nt_out, &kt32, &ks8, &sk4};
                        launch(b_gemm_w8_sk_part, (nt_out + 3u) / 4u, 128u, a, sk4, m_blks);
                    }
                } else if (dw4_1) {
                    run_gemm_w4_sk_det(L.qsa_o_w4, L.qsa_o_s4, db_attn_f16, db_block_out, M, nt_out, kt32, ks8, sk4, /*zero_if_legacy=*/sparse_qsa_live);
                } else {
                    run_gemm_w8_sk_det(L.qsa_o_w, L.qsa_o_s, db_attn_f16, db_block_out, M, nt_out, kt32, ks8, sk4, /*zero_if_legacy=*/sparse_qsa_live);
                }
            }

            bool out_in_sk = (!use_pf_out) && fuse_out_sk;
            run_hc_batch(M, db_x4, out_in_sk ? db_sk_partials : db_block_out, db_inj, L.mhc_norm,
                         dw4_1 ? L.mhc_dw4 : L.mhc_dw, dw4_1 ? L.mhc_ds4 : L.mhc_ds,
                         dw4_2 ? L.mhc_uw4 : L.mhc_uw, dw4_2 ? L.mhc_us4 : L.mhc_us,
                         db_mixed, out_in_sk ? 2u : 1u, 33u, out_in_sk ? sk4 : 1u, dw4_1, dw4_2);
            if (use_pf_moe) {
                run_moe_batch_pf(M, L, fp32);
                moe_combined = true;
                moe_in_slots = false;
            } else {
                run_moe_batch_det(M, db_mixed, db_block_out, L.router_w, L.sh_gate_w, L.sh_gu_w, L.sh_gu_s, L.sh_d_w, L.sh_d_s,
                                  L.w13_w, L.w13_s, L.w13_s2g, L.w13_s2u, L.w2_w, L.w2_s, L.w2_s2, fuse_moe_red);
                moe_combined = false;
                moe_in_slots = fuse_moe_red;
            }
        }

        uint32_t fdc = moe_combined ? 0u : (moe_in_slots ? 3u : 1u);
        uint32_t nt32 = 32u, kt64 = 64u, sk32 = (hc_sk == 8 || hc_sk == 16 || hc_sk == 32) ? (uint32_t)hc_sk : 32u, ks2 = kt64 / sk32, sn256 = 256u;
        if (!need_mtp_x4 && (dw4_1 || (M <= 16u && (opt9_mask & 0x018) && ((can_coop_hc_all && o9_hc_all && (opt9_mask & 0x010)) || (can_coop_hc_dn && o9_hc_cn_dn && (opt9_mask & 0x008)))))) {
            CUdeviceptr fbo = (fdc == 3u) ? db_moe_slots : db_block_out;
            run_hc_batch(M, db_x4, fbo, db_inj, d_fhc_norm,
                         dw4_1 ? d_fhc_dw4 : d_fhc_dw, dw4_1 ? d_fhc_ds4 : d_fhc_ds,
                         dw4_2 ? d_fhc_uw4 : d_fhc_uw, dw4_2 ? d_fhc_us4 : d_fhc_us,
                         db_mixed, fdc, nt32, 1u, dw4_1, dw4_2);
        } else {
        if (b_hc_cn_fused) {
            uint32_t fm = (fdc == 0u) ? 0u : ((fdc == 3u) ? 2u : 1u);
            uint32_t fsk = (fdc == 3u) ? 9u : 1u;
            CUdeviceptr fbo = (fdc == 3u) ? db_moe_slots : db_block_out;
            void* a0[] = {&db_x4, &fbo, &db_inj, &d_fhc_norm, &db_xn, &fm, &fsk, &M};
            launch(b_hc_cn_fused, 4u, 256u, a0, M);
        } else {
            uint32_t d1 = (fdc != 0u) ? 1u : 0u;
            void* a0[] = {&db_x4, &db_block_out, &db_inj, &d_fhc_norm, &db_xn, &d1, &db_hc_raw};
            launch(b_hc_cn, 4u, 256u, a0, M);
        }
        if (need_mtp_x4) {
            CU_CHECK(cuMemcpyDtoDAsync(db_x4_post_l39, db_x4, (uint64_t)M * 32768ULL, stream));
        }
        if (has_det_sk && b_hc_up_sk) {
            void* ad[] = {&d_fhc_dw, &d_fhc_ds, &db_xn, &db_sk_partials, &M, &nt32, &kt64, &ks2, &sk32};
            launch(b_gemm_w8_sk_part, (nt32 + 3u) / 4u, 128u, ad, sk32, m_blks);
            void* a3[] = {&d_fhc_uw, &d_fhc_us, &db_sk_partials, &db_xn, &db_mixed, &db_inj, &M, &sn256, &sk32};
            launch(b_hc_up_sk, 256u, 128u, a3, m_blks);
        } else {
            run_gemm_w8_sk_det(d_fhc_dw, d_fhc_ds, db_xn, db_hc_raw, M, nt32, kt64, ks2, sk32, /*zero_if_legacy=*/false);
            void* a3[] = {&d_fhc_uw, &d_fhc_us, &db_hc_raw, &db_xn, &db_mixed, &db_inj, &M, &sn256};
            launch(b_hc_up_wave ? b_hc_up_wave : b_hc_up_mix_mma, b_hc_up_wave ? (uint32_t)hc_up_gx : 256u, 128u, a3, m_blks);
        }
        }

        if (run_lm_head) {
            if (has_lm_hi2 && M <= 16u && (opt9_mask & 0x200)) {
                uint32_t hi2_cap = (uint32_t)lm_hi2_cap;
                CUdeviceptr seed_p = (is_tree && d_tree_seed_toks) ? d_tree_seed_toks : 0ULL;
                CUdeviceptr approx_p = (lm_hi2_noapprox || !d_lm_mid2) ? 0ULL : db_lm_approx;
                CUdeviceptr mid2_p = approx_p ? d_lm_mid2 : 0ULL;
                { void* a1[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &db_mixed, &seed_p, &db_lm_sumx, &db_lm_hnorm, &db_lm_bestkey, &db_lm_tau, &db_lm_surv_cnt, &db_lm_surv_ids}; launch(o9_lm_seed, M, 256u, a1); }
                { void* a2[] = {&d_lm_hi2, &d_lm_s, &db_mixed, &db_lm_sumx, &d_lm_rl2_6, &db_lm_hnorm, &db_lm_tau, &approx_p, &d_lm_hi2_slist, &db_lm_surv_cnt, &db_lm_surv_ids, &M, &nt_lm, &hi2_cap}; launch(o9_lm_hi2_scan, 656u, 128u, a2, m_blks); }
                { void* a3[] = {&d_lm_hi4, &mid2_p, &d_lm_lo4, &d_lm_s, &db_mixed, &d_lm_rl2, &db_lm_hnorm, &db_lm_tau, &approx_p, &d_lm_hi2_slist, &db_lm_surv_cnt, &db_lm_bestkey, &M, &hi2_cap}; launch(o9_lm_hi2_ref, 164u, 256u, a3); }
                { void* a4[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &db_mixed, &db_lm_surv_cnt, &db_lm_surv_ids, &db_lm_bestkey, &M, &nt_lm, &hi2_cap}; launch(o9_lm_hi2_fb, 656u, 128u, a4, m_blks); }
            } else {
            CUfunction scr_fn = (M <= 8u && b_lm_screen_m8) ? b_lm_screen_m8
                              : ((M <= 16u && b_lm_screen_m16) ? b_lm_screen_m16 : b_lm_screen);
            bool use_list = (b_lm_prep_list && b_lm_scan_list && b_lm_refine_list && b_lm_refine_cond);
            if (use_list) {
                uint32_t lm_cap = 16384u;
                { void* a1[] = {&db_mixed, &db_lm_sumx, &db_lm_hnorm, &db_lm_bestkey, &db_lm_surv_ids, &db_lm_surv_cnt}; launch(b_lm_prep_list, M, 256u, a1); }
                { void* a2[] = {&d_lm_hi4, &d_lm_s, &db_mixed, &db_lm_sumx, &db_lm_approx, &db_lm_bestkey, &M, &nt_lm}; launch(scr_fn, 656u, 128u, a2, (scr_fn == b_lm_screen_m8) ? 1u : m_blks); }
                { void* a3[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &db_mixed, &db_lm_bestkey, &db_lm_tau}; launch(b_lm_tau, 1u, 32u, a3, M); }
                { void* a4[] = {&db_lm_approx, &d_lm_rl2, &db_lm_hnorm, &db_lm_tau, &db_lm_surv_ids, &db_lm_surv_list, &db_lm_surv_cnt, &lm_cap, &n_lm}; launch(b_lm_scan_list, 82u, 256u, a4, M); }
                { void* a5[] = {&d_lm_lo4, &d_lm_s, &db_mixed, &db_lm_sumx, &db_lm_approx, &db_lm_surv_list, &db_lm_surv_cnt, &lm_cap, &db_lm_bestkey, &M}; launch(b_lm_refine_list, 164u, 256u, a5); }
                { void* a6[] = {&d_lm_lo4, &d_lm_s, &db_mixed, &db_lm_sumx, &db_lm_approx, &db_lm_surv_ids, &db_lm_bestkey, &M, &nt_lm, &db_lm_surv_cnt, &lm_cap}; launch(b_lm_refine_cond, 656u, 128u, a6, m_blks); }
            } else {
                { void* a1[] = {&db_mixed, &db_lm_sumx, &db_lm_hnorm, &db_lm_bestkey, &db_lm_surv_ids}; launch(b_lm_prep, M, 256u, a1); }
                { void* a2[] = {&d_lm_hi4, &d_lm_s, &db_mixed, &db_lm_sumx, &db_lm_approx, &db_lm_bestkey, &M, &nt_lm}; launch(scr_fn, 656u, 128u, a2, (scr_fn == b_lm_screen_m8) ? 1u : m_blks); }
                { void* a3[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &db_mixed, &db_lm_bestkey, &db_lm_tau}; launch(b_lm_tau, 1u, 32u, a3, M); }
                { void* a4[] = {&db_lm_approx, &d_lm_rl2, &db_lm_hnorm, &db_lm_tau, &db_lm_surv_ids, &n_lm}; launch(b_lm_scan, 82u, 256u, a4, M); }
                { void* a5[] = {&d_lm_lo4, &d_lm_s, &db_mixed, &db_lm_sumx, &db_lm_approx, &db_lm_surv_ids, &db_lm_bestkey, &M, &nt_lm}; launch(b_lm_exact, 656u, 128u, a5, m_blks); }
            }
            }
        }
    }

    void run_target_batch(const int32_t* toks, uint32_t M, uint32_t pos0, bool run_lm_head, bool save_for_commit,
                          int32_t* out_toks = nullptr, bool capture_df_taps = false, bool need_mtp_x4 = true) {
        if (h_stage && (opt9_mask & 0x800) && M <= (uint32_t)MAX_M) {
            memcpy(h_stage->batch_toks, toks, (size_t)M * 4);
            h_stage->pos0_verify = pos0;
            CU_CHECK(cuMemcpyHtoDAsync(db_toks, h_stage->batch_toks, (uint64_t)M * 4ULL, stream));
            CU_CHECK(cuMemcpyHtoDAsync(d_pos, &h_stage->pos0_verify, 4, stream));
        } else {
            CU_CHECK(cuMemcpyHtoDAsync(db_toks, toks, (uint64_t)M * 4ULL, stream));
            CU_CHECK(cuMemcpyHtoDAsync(d_pos, &pos0, 4, stream));
        }

        bool run_idx = has_qsa_idx && (fn_qsa_idx_prep != nullptr) && !skip_qsa_idx;
        bool sparse_live = run_idx && (use_sparse_qsa != 0) && fn_qsa_idx_topk && fn_pf_qsa_fa2 && (pos0 + M >= QSA_SPARSE_CUTOFF);
        if ((pos0 + M >= QSA_SPARSE_CUTOFF) && (use_sparse_qsa != 0) && !sparse_live && !warned_missing_sparse) {
            fprintf(stderr, "Warning: sequence length %u >= %u but sparse QSA indexer/FA2 kernels or weights unavailable; running dense attention\n",
                    pos0 + M, QSA_SPARSE_CUTOFF);
            warned_missing_sparse = true;
        }

        bool is_bucket = (M <= 16u) || (M == 24u) || (M == 32u) || (M == 48u) || (M == 64u) || (M == 96u) || (M == 128u);
        bool use_graph = !sparse_live && is_bucket && ((save_for_commit && run_lm_head) || ((M == 64u || M == 128u) && !save_for_commit && !run_lm_head));
        if (use_graph) {
            uint32_t key = ((uint32_t)skip_qsa_idx << 18) | (M << 7) | ((uint32_t)(prefill_fp32 != 0) << 6) | ((uint32_t)(use_fp32_gdn_state != 0) << 5) |
                           ((uint32_t)need_mtp_x4 << 4) | ((uint32_t)capture_df_taps << 3) |
                           ((uint32_t)run_lm_head << 2) | ((uint32_t)save_for_commit << 1) | (uint32_t)state_parity;
            auto it = batch_graphs.find(key);
            if (it == batch_graphs.end()) {
                CUgraph g = nullptr; CUgraphExec ge = nullptr;
                CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
                enqueue_target_batch_body(M, run_lm_head, save_for_commit, capture_df_taps, need_mtp_x4, false, 0u);
                CU_CHECK(cuStreamEndCapture(stream, &g));
                CU_CHECK(cuGraphInstantiate(&ge, g, 0));
                cuGraphDestroy(g);
                batch_graphs[key] = ge;
                it = batch_graphs.find(key);
            }
            CU_CHECK(cuGraphLaunch(it->second, stream));
        } else {
            enqueue_target_batch_body(M, run_lm_head, save_for_commit, capture_df_taps, need_mtp_x4, sparse_live, pos0);
        }

        // In dense mode (pos0 + M < 2052), defer QSA index compression until commit_batch_state (only n_acc rows).
        idx_k_end_valid = run_idx && sparse_live;

        if (run_lm_head && out_toks) {
            uint64_t bks[MAX_M];
            CU_CHECK(cuMemcpyDtoHAsync(bks, db_lm_bestkey, (uint64_t)M * 8ULL, stream));
            CU_CHECK(cuStreamSynchronize(stream));
            for (uint32_t i = 0; i < M; ++i) out_toks[i] = decode_bestkey_tok(bks[i]);
        }
    }

    void run_target_tree(uint32_t M, uint32_t pos0, int32_t* out_toks) {
        if (h_stage && (opt9_mask & 0x800)) {
            h_stage->pos0_verify = pos0;
            CU_CHECK(cuMemcpyHtoDAsync(d_pos, &h_stage->pos0_verify, 4, stream));
        } else {
            CU_CHECK(cuMemcpyHtoDAsync(d_pos, &pos0, 4, stream));
        }
        uint32_t br2 = (tree_max_branches <= 2) ? 1u : 0u;
        uint32_t key = ((uint32_t)skip_qsa_idx << 18) | (br2 << 17) | (1u << 16) | (M << 7) | ((uint32_t)(use_fp32_gdn_state != 0) << 5) |
                       (1u << 3) | (1u << 2) | (1u << 1) | (uint32_t)state_parity;
        auto it = batch_graphs.find(key);
        if (it == batch_graphs.end()) {
            CUgraph g = nullptr; CUgraphExec ge = nullptr;
            CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
            enqueue_target_batch_body(M, /*run_lm_head=*/true, /*save_for_commit=*/true,
                                      /*capture_df_taps=*/true, /*need_mtp_x4=*/false,
                                      /*sparse_qsa_live=*/false, 0u, /*is_tree=*/true);
            CU_CHECK(cuStreamEndCapture(stream, &g));
            CU_CHECK(cuGraphInstantiate(&ge, g, 0));
            cuGraphDestroy(g);
            batch_graphs[key] = ge;
            it = batch_graphs.find(key);
        }
        CU_CHECK(cuGraphLaunch(it->second, stream));
        idx_k_end_valid = false;
        if (h_stage && (opt9_mask & 0x800)) {
            CU_CHECK(cuMemcpyDtoHAsync(h_stage->bks, db_lm_bestkey, (uint64_t)M * 8ULL, stream));
            CU_CHECK(cuStreamSynchronize(stream));
            for (uint32_t i = 0; i < M; ++i) out_toks[i] = decode_bestkey_tok(h_stage->bks[i]);
        } else {
            uint64_t bks[16];
            CU_CHECK(cuMemcpyDtoHAsync(bks, db_lm_bestkey, (uint64_t)M * 8ULL, stream));
            CU_CHECK(cuStreamSynchronize(stream));
            for (uint32_t i = 0; i < M; ++i) out_toks[i] = decode_bestkey_tok(bks[i]);
        }
    }

    // ================= HIGH-SPEED ALIASED PREFILL (M up to 2048/4096) =================
    void enqueue_target_prefill_body(uint32_t M, uint32_t start_pos,
                                     bool need_last_tok, bool need_df_taps,
                                     bool need_all_final_hc, double* prof12) {
        int fp32 = prefill_fp32 ? 1 : 0;
        uint32_t u0 = 0u, u1 = 1u;
        uint32_t m64 = (M + 63u) / 64u;
        uint32_t m8 = (M + 7u) / 8u;
        uint32_t L_tot = M * 8u;
        uint32_t nch = (L_tot + 255u) / 256u;
        uint32_t max_t64 = (L_tot + 63u) / 64u + 256u;
        uint32_t max_t32 = 256u, max_t16 = 256u;
        uint32_t state_is_bf16 = use_fp32_gdn_state ? 0u : 1u;
        uint32_t u_ms = (uint32_t)max_seq;
        bool run_idx = has_qsa_idx && fn_qsa_idx_prep != nullptr;
        bool sparse_en = run_idx && (use_sparse_qsa != 0) && fn_qsa_idx_topk != nullptr && (start_pos + M >= QSA_SPARSE_CUTOFF);

        CUevent pe0 = nullptr, pe1 = nullptr;
        if (prof12) {
            CU_CHECK(cuEventCreate(&pe0, 0));
            CU_CHECK(cuEventCreate(&pe1, 0));
        }
        auto T = [&](int id, auto&& fn) {
            if (!prof12) { fn(); return; }
            CU_CHECK(cuEventRecord(pe0, stream));
            fn();
            CU_CHECK(cuEventRecord(pe1, stream));
            CU_CHECK(cuEventSynchronize(pe1));
            float dt = 0.0f;
            CU_CHECK(cuEventElapsedTime(&dt, pe0, pe1));
            prof12[id] += (double)dt;
        };
        auto run_pf_hc = [&](CUdeviceptr x4, CUdeviceptr norm_w, CUdeviceptr dw, CUdeviceptr ds,
                             CUdeviceptr uw, CUdeviceptr us, bool need_cn, uint32_t do_comb, uint32_t has_inj) {
            if (need_cn) {
                CUdeviceptr zero_raw = 0ULL;
                void* a[] = {&x4, &pf_block_out, &pf_inj, &norm_w, &pf_xn, &do_comb, &zero_raw};
                launch(b_hc_cn, 4u, 256u, a, M);
            }
            CUdeviceptr sh_xn = 0ULL;
            CUdeviceptr xn_dn = maybe_pow2_shift(pf_xn, pf_hc_xshift, pf_shift, M, 8192u, 128.0f, fp32, sh_xn);
            {
                void* a[] = {&dw, &ds, &xn_dn, &pf_hc_bot, &pf_inj, &sh_xn, &M, &has_inj};
                launch(fn_pf_hc_down[fp32], 2u, 256u, a, (M + 31u) / 32u, 1u, sm_pf_hc_dn[fp32]);
            }
            CUdeviceptr sh_bot = 0ULL;
            CUdeviceptr bot_up = maybe_pow2_shift(pf_hc_bot, pf_hc_bot, pf_shift, M, 256u, 128.0f, fp32, sh_bot);
            {
                void* a[] = {&uw, &us, &bot_up, &pf_xn, &pf_mixed, &M, &sh_bot};
                launch(fn_pf_hc_up[fp32], 32u, 256u, a, m64, 1u, sm_pf_hc_up[fp32]);
            }
        };

        // 0: embed/PLE
        T(0, [&]() {
            void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &pf_toks, &pf_x4};
            launch(b_embed, M, 256u, a);
        });

        for (int l = 0; l < 40; ++l) {
            LayerPtrs& L = layers[l];
            if (l == 1) {
                // Layer 0's pf_moe_reduce_top8_hc_cn already combined layer 0 MoE into pf_x4 (with has_next_norm=0).
                T(0, [&]() {
                    {
                        void* a[] = {&d_ple_ptrs, &pf_toks, &d_ple_hist, &d_ple_mult, &d_ple_sizes, &d_ple_offs, &ple_scale, &eos_id, &pf_ple_emb};
                        launch(b_ple_lookup, 16u, 128u, a, M);
                    }
                    CUdeviceptr sh_p = 0ULL;
                    CUdeviceptr px = maybe_pow2_shift(pf_ple_emb, pf_ple_xshift, pf_shift, M, 2048u, 128.0f, fp32, sh_p);
                    launch_pf_gemm_w8(d_ple_kv_w, d_ple_kv_s, px, pf_ple_kv, sh_p, M, 10240u, 2048u, 10240u, fp32);
                    if (fn_pf_ple_gate_norm && fn_pf_ple_conv_par) {
                        void* ag[] = {&pf_ple_kv, &pf_x4, &d_ple_nk, &d_ple_nq, &d_ple_nc, &pf_ple_scratch, &M};
                        launch(fn_pf_ple_gate_norm, 4u, 256u, ag, M);
                        void* ac[] = {&pf_ple_scratch, &pf_x4, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &M};
                        launch(fn_pf_ple_conv_par, 64u, 128u, ac, (M + 31u) / 32u);
                    } else if (fn_pf_ple_gate_conv) {
                        // Exact ABI arg order: (PleKv, X4, NormK, NormQ, NormC, ConvW, ConvIn, ConvOut, ScratchNorm, M)
                        void* a[] = {&pf_ple_kv, &pf_x4, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &pf_ple_scratch, &M};
                        launch(fn_pf_ple_gate_conv, 4u, 256u, a, 1u);
                    } else {
                        void* a[] = {&pf_x4, &pf_ple_kv, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &M};
                        launch(b_ple_gate_conv, 4u, 256u, a);
                    }
                });
            }

            // 1: HC (for l >= 2, pf_moe_reduce_top8_hc_cn of layer l-1 already combined pf_x4 and wrote pf_xn!)
            bool need_attn_cn = (l == 0 || l == 1);
            T(1, [&]() {
                run_pf_hc(pf_x4, L.ahc_norm, L.ahc_dw, L.ahc_ds, L.ahc_uw, L.ahc_us, need_attn_cn, u0, u1);
            });

            if (need_df_taps && pf_df_taps && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36)) {
                uint32_t slot = (uint32_t)((l - 20) / 4);
                void* at[] = {&pf_mixed, &pf_df_taps, &slot};
                launch(df_tap_copy, 1u, 256u, at, M);
            }

            if (L.is_gdn) {
                int gi = L.gdn_idx;
                // 2: GDN proj (QKVZ)
                T(2, [&]() {
                    CUdeviceptr sh_m = 0ULL;
                    CUdeviceptr mx = maybe_pow2_shift(pf_mixed, pf_gdn_xshift, pf_shift, M, 2048u, 128.0f, fp32, sh_m);
                    launch_pf_gemm_w4(L.gdn_qkvz_w, L.gdn_qkvz_s, mx, pf_gdn_qkvz, sh_m, M, 12288u, 2048u, fp32);
                });
                // 3: GDN WY (conv/gate + intra C=64 + carry/out + gated norm)
                T(3, [&]() {
                    {
                        void* a[] = {&pf_mixed, &pf_gdn_qkvz, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &L.gdn_conv1d,
                                     &d_gdn_conv[gi], &d_gdn_conv_end[gi], &pf_gdn_qn, &pf_gdn_kn, &pf_gdn_v, &pf_gdn_gcum, &pf_gdn_beta, &M};
                        launch(fn_pf_gdn_pre, 96u, 128u, a, m64);
                    }
                    {
                        void* a[] = {&pf_gdn_qn, &pf_gdn_kn, &pf_gdn_v, &pf_gdn_gcum, &pf_gdn_beta, &pf_gdn_w, &pf_gdn_u, &pf_gdn_a, &M};
                        launch(fn_pf_gdn_wy, 32u, 128u, a, m64, 1u, sm_pf_gdn_wy);
                    }
                    {
                        void* a[] = {&d_gdn_state[gi], &d_gdn_state_end[gi], &pf_gdn_qn, &pf_gdn_kn, &pf_gdn_w, &pf_gdn_u, &pf_gdn_a, &pf_gdn_gcum, &pf_gdn_out, &M, &state_is_bf16};
                        launch(fn_pf_gdn_carry, 32u, 128u, a, 8u, 1u, sm_pf_gdn_carry);
                    }
                    {
                        void* a[] = {&pf_gdn_out, &pf_gdn_qkvz, &L.gdn_norm, &pf_gdn_attn_f16, &pf_block_out};
                        launch(b_gdn_gnorm, 32u, 128u, a, M);
                    }
                });
                // 2: GDN proj (O)
                T(2, [&]() {
                    CUdeviceptr sh_a = 0ULL;
                    CUdeviceptr ax = maybe_pow2_shift(pf_gdn_attn_f16, pf_gdn_attn_f16, pf_shift, M, 4096u, 128.0f, fp32, sh_a);
                    launch_pf_gemm_w4(L.gdn_out_w, L.gdn_out_s, ax, pf_block_out, sh_a, M, 2048u, 4096u, fp32);
                });
            } else {
                int qi = L.qsa_idx;
                // 4: QSA proj (QKV + norm/RoPE/KV append)
                CUdeviceptr sh_m = 0ULL;
                CUdeviceptr mx = pf_mixed;
                T(4, [&]() {
                    mx = maybe_pow2_shift(pf_mixed, pf_qsa_xshift, pf_shift, M, 2048u, 128.0f, fp32, sh_m);
                    launch_pf_gemm_w8(L.qsa_qkv_w, L.qsa_qkv_s, mx, pf_qsa_qkv, sh_m, M, 9216u, 2048u, 9216u, fp32);
                    if (fn_pf_qsa_norm_rope) {
                        void* a[] = {&pf_qsa_qkv, &L.qsa_qn, &L.qsa_kn, &d_cos, &d_sin, &d_pos, &pf_qsa_q_f16, &pf_qsa_gate, &d_kv_k[qi], &d_kv_v[qi]};
                        launch(fn_pf_qsa_norm_rope, 20u, 256u, a, M);
                    } else {
                        void* a[] = {&pf_qsa_qkv, &L.qsa_qn, &L.qsa_kn, &d_cos, &d_sin, &d_pos, &pf_qsa_q_f32, &pf_qsa_gate, &d_kv_k[qi], &d_kv_v[qi]};
                        launch(b_qsa_pre, 20u, 256u, a, M);
                        cast_f32_to_f16(pf_qsa_q_f32, pf_qsa_q_f16, M * 4096u);
                    }
                });
                // 5: QSA idx (always project & compress keys so subsequent decode works!)
                if (run_idx) {
                    T(5, [&]() {
                        launch_pf_gemm_w8(L.qsa_idx_w, L.qsa_idx_s, mx, pf_qsa_idx_raw, sh_m, M, 640u, 2048u, 640u, fp32);
                        CU_CHECK(cuMemcpyDtoDAsync(d_idx_k_partial_end[qi], d_idx_k_partial[qi], 4ULL * 128ULL * 4ULL, stream));
                        run_qsa_idx_compress(l, pf_qsa_idx_raw, pf_qsa_idx_q, d_idx_k_partial_end[qi], M, start_pos, 1u);
                        if (sparse_en) {
                            CUdeviceptr kcomp = d_idx_k_comp[qi];
                            CUfunction tk_fn = fn_qsa_idx_topk_fast ? fn_qsa_idx_topk_fast : fn_qsa_idx_topk;
                            void* a[] = {&pf_qsa_idx_q, &kcomp, &pf_qsa_topk_blocks, &pf_qsa_num_blocks, &M, &start_pos};
                            launch(tk_fn, M, 256u, a);
                        }
                    });
                }
                // 6: QSA FA2 (dense 73728 B / sparse HMMA 95232 B opt-in dynamic SMEM)
                T(6, [&]() {
                    uint32_t u_sp = sparse_en ? 1u : 0u;
                    bool use_sp_hmma = sparse_en && (fn_pf_qsa_fa2_sparse != nullptr);
                    void* a[] = {&pf_qsa_q_f16, &d_kv_k[qi], &d_kv_v[qi], &pf_qsa_gate, &pf_qsa_attn_f16,
                                 &pf_qsa_topk_blocks, &pf_qsa_num_blocks, &M, &start_pos, &u_ms, &u_sp};
                    launch(use_sp_hmma ? fn_pf_qsa_fa2_sparse : fn_pf_qsa_fa2, 2u, 256u, a, m8, 1u,
                           use_sp_hmma ? sm_pf_qsa_fa2_sparse : sm_pf_qsa_fa2);
                });
                // 4: QSA proj (O)
                T(4, [&]() {
                    CUdeviceptr sh_a = 0ULL;
                    CUdeviceptr ax = maybe_pow2_shift(pf_qsa_attn_f16, pf_qsa_attn_f16, pf_shift, M, 4096u, 128.0f, fp32, sh_a);
                    launch_pf_gemm_w8(L.qsa_o_w, L.qsa_o_s, ax, pf_block_out, sh_a, M, 2048u, 4096u, 2048u, fp32);
                });
            }

            // 1: HC (MLP)
            T(1, [&]() {
                run_pf_hc(pf_x4, L.mhc_norm, L.mhc_dw, L.mhc_ds, L.mhc_uw, L.mhc_us, true, u1, u1);
            });

            // 7: router + deterministic grouping
            T(7, [&]() {
                if (fn_pf_router_gemm) {
                    void* a[] = {&L.router_w, &L.sh_gate_w, &pf_mixed, &pf_moe_router_log, &pf_moe_sh_gate, &M};
                    launch(fn_pf_router_gemm, 5u, 128u, a, m64);
                } else if (b_router_v2) {
                    void* a[] = {&L.router_w, &L.sh_gate_w, &pf_mixed, &pf_moe_router_log, &pf_moe_sh_gate, &M};
                    launch(b_router_v2, 257u, 32u, a, m8);
                } else {
                    void* a[] = {&L.router_w, &L.sh_gate_w, &pf_mixed, &pf_moe_router_log, &pf_moe_sh_gate, &M};
                    launch(b_router_gemv, 257u, 32u, a);
                }
                { void* a[] = {&pf_moe_router_log, &pf_moe_topk_ids, &pf_moe_topk_w, &pf_block_out}; launch(b_router_topk, M, 256u, a); }
                { void* a[] = {&pf_moe_topk_ids, &pf_moe_local_rank, &pf_moe_counts, &L_tot, &nch}; launch(fn_pf_moe_hist, nch, 256u, a); }
                {
                    void* a[] = {&pf_moe_topk_ids, &pf_moe_local_rank, &pf_moe_counts, &pf_moe_sorted_route,
                                 &pf_moe_tiles64, &pf_moe_tiles32, &pf_moe_tiles16, &pf_tile_counts, &L_tot, &nch};
                    launch(fn_pf_moe_scan_scatter, 1u, 256u, a);
                }
            });

            CUdeviceptr sh_mx = 0ULL;
            CUdeviceptr mx_in = pf_mixed;
            // 10: shared expert (gate+up -> SiLU*mul; uses pf_moe_sh_raw/inter before W2 overwrites pf_moe_slots)
            T(10, [&]() {
                mx_in = maybe_pow2_shift(pf_mixed, pf_moe_xshift, pf_shift, M, 2048u, 64.0f, fp32, sh_mx);
                launch_pf_gemm_w8(L.sh_gu_w, L.sh_gu_s, mx_in, pf_moe_sh_raw, sh_mx, M, 1024u, 2048u, 1024u, fp32);
                uint32_t inter512 = 512u;
                void* a[] = {&pf_moe_sh_raw, &pf_moe_sh_inter, &inter512};
                launch(b_silu_mul, 2u, 256u, a, M);
            });

            // 8: MoE w13 (bm64/32/16; shares mx_in + sh_mx without re-shifting!)
            CUdeviceptr tc64 = pf_tile_counts, tc32 = pf_tile_counts + 4ULL, tc16 = pf_tile_counts + 8ULL;
            T(8, [&]() {
                {
                    void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2_pair, &mx_in, &sh_mx, &pf_moe_sorted_route, &pf_moe_tiles64, &tc64, &pf_moe_inter, &max_t64};
                    launch(fn_pf_moe_w13_64[fp32], 8u, 256u, a, max_t64, 1u, sm_pf_w13_64[fp32]);
                }
                {
                    void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2_pair, &mx_in, &sh_mx, &pf_moe_sorted_route, &pf_moe_tiles32, &tc32, &pf_moe_inter, &max_t32};
                    launch(fn_pf_moe_w13_32[fp32], 8u, 256u, a, max_t32, 1u, sm_pf_w13_32[fp32]);
                }
                {
                    void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2_pair, &mx_in, &sh_mx, &pf_moe_sorted_route, &pf_moe_tiles16, &tc16, &pf_moe_inter, &max_t16};
                    launch(fn_pf_moe_w13_16[fp32], 8u, 256u, a, max_t16, 1u, sm_pf_w13_16[fp32]);
                }
            });

            // 10: shared expert (down -> pf_moe_sh_out; completes before W2 overwrites pf_moe_slots)
            T(10, [&]() {
                CUdeviceptr sh_si = 0ULL;
                CUdeviceptr si_in = maybe_pow2_shift(pf_moe_sh_inter, pf_moe_sh_inter, pf_shift, M, 512u, 128.0f, fp32, sh_si);
                launch_pf_gemm_w8(L.sh_d_w, L.sh_d_s, si_in, pf_moe_sh_out, sh_si, M, 2048u, 512u, 2048u, fp32);
            });

            // 9: MoE w2 + fused ordered reduce + next layer HC combine/norm
            T(9, [&]() {
                CUdeviceptr sh_mi = 0ULL;
                CUdeviceptr mi_in = maybe_pow2_shift(pf_moe_inter, pf_moe_inter, pf_shift, L_tot, 512u, 64.0f, fp32, sh_mi);
                {
                    void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &mi_in, &sh_mi, &pf_moe_sorted_route, &pf_moe_topk_w, &pf_moe_tiles64, &tc64, &pf_moe_slots, &max_t64};
                    launch(fn_pf_moe_w2_64[fp32], 16u, 256u, a, max_t64, 1u, sm_pf_w2_64[fp32]);
                }
                {
                    void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &mi_in, &sh_mi, &pf_moe_sorted_route, &pf_moe_topk_w, &pf_moe_tiles32, &tc32, &pf_moe_slots, &max_t32};
                    launch(fn_pf_moe_w2_32[fp32], 16u, 256u, a, max_t32, 1u, sm_pf_w2_32[fp32]);
                }
                {
                    void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &mi_in, &sh_mi, &pf_moe_sorted_route, &pf_moe_topk_w, &pf_moe_tiles16, &tc16, &pf_moe_slots, &max_t16};
                    launch(fn_pf_moe_w2_16[fp32], 16u, 256u, a, max_t16, 1u, sm_pf_w2_16[fp32]);
                }
                uint32_t has_next = 0u;
                CUdeviceptr next_norm = d_fhc_norm;
                if (l == 0) {
                    has_next = 0u; // PLE runs before layer 1 attn_hc norm
                } else if (l < 39) {
                    has_next = 1u;
                    next_norm = layers[l + 1].ahc_norm;
                } else if (need_all_final_hc) {
                    has_next = 1u;
                    next_norm = d_fhc_norm;
                }
                void* ar[] = {&pf_moe_slots, &pf_moe_sh_out, &pf_moe_sh_gate, &pf_x4, &pf_inj, &next_norm, &pf_xn, &M, &has_next};
                launch(fn_pf_moe_reduce_hc_cn, M, 256u, ar, 1u);
            });
        }

        // 11: Final HC + LM head (single row M-1 for greedy prefill; all rows for NLL eval; skipped on interior chunks!)
        if (need_all_final_hc) {
            T(11, [&]() {
                // pf_xn already populated by layer 39's pf_moe_reduce_top8_hc_cn
                run_pf_hc(pf_x4, d_fhc_norm, d_fhc_dw, d_fhc_ds, d_fhc_uw, d_fhc_us, false, u0, u0);
            });
        } else if (need_last_tok) {
            T(11, [&]() {
                CUdeviceptr x4_last = pf_x4 + (uint64_t)(M - 1u) * 32768ULL;
                uint32_t nt32 = 32u;
                void* a_cn[] = {&x4_last, &d_block_out, &d_inj, &d_fhc_norm, &d_xn, &u0}; launch(fn_hc_cn, 4u, 256u, a_cn);
                void* a_dn[] = {&d_fhc_dw, &d_fhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt32}; launch(fn_hc_dn, 256u, 256u, a_dn);
                void* a_up[] = {&d_fhc_uw, &d_fhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256u, 256u, a_up);
                enqueue_lm_head_m1(d_mixed);
            });
        }

        if (prof12) {
            cuEventDestroy(pe0);
            cuEventDestroy(pe1);
        }
    }

    int32_t run_target_prefill(const int32_t* toks, uint32_t M, uint32_t start_pos,
                               bool need_last_tok, bool need_df_taps, bool need_mtp_x4,
                               bool need_all_final_hc = false) {
        (void)need_mtp_x4; // pf_x4 persists post-layer-39 across the whole chunk with zero DtoD copy
        CU_CHECK(cuMemcpyHtoDAsync(pf_toks, toks, (uint64_t)M * 4ULL, stream));
        CU_CHECK(cuMemcpyHtoDAsync(d_pos, &start_pos, 4, stream));

        bool use_graph = (!profile_phases) && (!need_all_final_hc) && is_prefill_graph_bucket(M);
        if (use_graph) {
            uint64_t key = ((uint64_t)start_pos << 32) | ((uint64_t)M << 8) |
                           ((uint64_t)need_all_final_hc << 5) | ((uint64_t)need_df_taps << 4) |
                           ((uint64_t)need_last_tok << 3) | ((uint64_t)(use_sparse_qsa != 0) << 2) |
                           ((uint64_t)(prefill_fp32 != 0) << 1) | (uint64_t)state_parity;
            auto it = prefill_graphs.find(key);
            if (it == prefill_graphs.end() && prefill_graphs.size() < MAX_PREFILL_GRAPHS) {
                CUgraph g = nullptr; CUgraphExec ge = nullptr;
                CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
                enqueue_target_prefill_body(M, start_pos, need_last_tok, need_df_taps, need_all_final_hc, nullptr);
                CU_CHECK(cuStreamEndCapture(stream, &g));
                CU_CHECK(cuGraphInstantiate(&ge, g, 0));
                cuGraphDestroy(g);
                prefill_graphs[key] = ge;
                it = prefill_graphs.find(key);
            }
            if (it != prefill_graphs.end()) {
                CU_CHECK(cuGraphLaunch(it->second, stream));
            } else {
                enqueue_target_prefill_body(M, start_pos, need_last_tok, need_df_taps, need_all_final_hc, nullptr);
            }
        } else if (profile_phases) {
            double prof[12] = {};
            enqueue_target_prefill_body(M, start_pos, need_last_tok, need_df_taps, need_all_final_hc, prof);
            static const char* kNames[12] = {
                "embed/PLE", "HC", "GDN proj", "GDN WY", "QSA proj", "QSA idx",
                "QSA FA2", "router+group", "MoE w13", "MoE w2+red", "shared", "LM head"
            };
            double tot = 0.0;
            for (int i = 0; i < 12; ++i) tot += prof[i];
            fprintf(stderr, "[prefill profile M=%u pos=%u fp32=%d] total=%.3f ms (%.0f tok/s)\n",
                    M, start_pos, prefill_fp32, tot, tot > 0.0 ? (1000.0 * M / tot) : 0.0);
            for (int i = 0; i < 12; ++i) {
                fprintf(stderr, "  %-13s: %7.3f ms (%4.1f%%)\n", kNames[i], prof[i], tot > 0.0 ? (100.0 * prof[i] / tot) : 0.0);
            }
        } else {
            enqueue_target_prefill_body(M, start_pos, need_last_tok, need_df_taps, need_all_final_hc, nullptr);
        }

        idx_k_end_valid = has_qsa_idx && (fn_qsa_idx_prep != nullptr);
        if (need_last_tok && !need_all_final_hc) {
            return read_b1_tok_checked(d_mixed);
        }
        return 0;
    }

    // ================= STATE COMMIT (FULL SWAP OR EXACT PARTIAL REPLAY) =================
    void commit_batch_state(const int32_t* toks, uint32_t M, uint32_t n_acc) {
        uint32_t pos0 = (uint32_t)cur_pos;
        if (n_acc == M) {
            for (int i = 0; i < 30; ++i) {
                std::swap(d_gdn_state[i], d_gdn_state_end[i]);
                std::swap(d_gdn_conv[i], d_gdn_conv_end[i]);
            }
            if (idx_k_end_valid) {
                for (int i = 0; i < 10; ++i) {
                    std::swap(d_idx_k_partial[i], d_idx_k_partial_end[i]);
                }
            } else if (has_qsa_idx && fn_qsa_idx_prep && !skip_qsa_idx) {
                for (int l = 3; l < 40; l += 4) {
                    int qi = layers[l].qsa_idx;
                    run_qsa_idx_compress(l, d_sav_idx_raw[qi], db_idx_q, d_idx_k_partial[qi], M, pos0, 1u);
                }
            }
            std::swap(d_ple_conv_st, d_ple_conv_end);
            state_parity ^= 1;
        } else if (n_acc <= 8u) {
            bool do_idx = has_qsa_idx && (fn_qsa_idx_prep != nullptr) && !skip_qsa_idx;
            bool graph_idx = do_idx && (df_fast != 0) && (fn_qsa_idx_prep_ptr != nullptr);
            if (graph_idx) {
                CU_CHECK(cuMemcpyHtoDAsync(df_pos_append, &pos0, 4, stream));
            }
            uint32_t ckey = (n_acc << 3) | ((uint32_t)graph_idx << 2) | ((uint32_t)(use_fp32_gdn_state != 0) << 1) | (uint32_t)state_parity;
            auto it = commit_graphs.find(ckey);
            if (it == commit_graphs.end()) {
                CUgraph g = nullptr; CUgraphExec ge = nullptr;
                CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
                for (int i = 0; i < 30; ++i) {
                    void* ac[] = {&d_sav_qkvz[i], &d_gdn_conv[i], &n_acc};
                    launch(b_gdn_conv_commit, 64u, 128u, ac);
                    run_gdn_recur(d_gdn_state[i], d_gdn_state[i], d_sav_q[i], d_sav_k[i], d_sav_v[i], d_sav_dec[i], d_sav_bet[i], 0ULL, n_acc);
                }
                void* ap[] = {&d_ple_x4_snap, &d_ple_kv_sav, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &n_acc};
                launch(b_ple_gate_conv, 4u, 256u, ap);
                CU_CHECK(cuMemcpyDtoDAsync(d_ple_conv_st, d_ple_conv_end, 8192ULL * 9ULL * 4ULL, stream));
                if (graph_idx) {
                    for (int l = 3; l < 40; l += 4) {
                        int qi = layers[l].qsa_idx;
                        run_qsa_idx_compress_ptr(l, d_sav_idx_raw[qi], db_idx_q, d_idx_k_partial[qi], n_acc, df_pos_append, 1u);
                    }
                }
                CU_CHECK(cuStreamEndCapture(stream, &g));
                CU_CHECK(cuGraphInstantiate(&ge, g, 0));
                cuGraphDestroy(g);
                commit_graphs[ckey] = ge;
                it = commit_graphs.find(ckey);
            }
            CU_CHECK(cuGraphLaunch(it->second, stream));
            if (!graph_idx && do_idx) {
                for (int l = 3; l < 40; l += 4) {
                    int qi = layers[l].qsa_idx;
                    run_qsa_idx_compress(l, d_sav_idx_raw[qi], db_idx_q, d_idx_k_partial[qi], n_acc, pos0, 1u);
                }
            }
        } else {
            for (int i = 0; i < 30; ++i) {
                void* ac[] = {&d_sav_qkvz[i], &d_gdn_conv[i], &n_acc};
                launch(b_gdn_conv_commit, 64u, 128u, ac);
                run_gdn_recur(d_gdn_state[i], d_gdn_state[i], d_sav_q[i], d_sav_k[i], d_sav_v[i], d_sav_dec[i], d_sav_bet[i], 0ULL, n_acc);
            }
            void* ap[] = {&d_ple_x4_snap, &d_ple_kv_sav, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &n_acc};
            launch(b_ple_gate_conv, 4u, 256u, ap);
            CU_CHECK(cuMemcpyDtoDAsync(d_ple_conv_st, d_ple_conv_end, 8192ULL * 9ULL * 4ULL, stream));
            if (has_qsa_idx && fn_qsa_idx_prep && !skip_qsa_idx) {
                for (int l = 3; l < 40; l += 4) {
                    int qi = layers[l].qsa_idx;
                    run_qsa_idx_compress(l, d_sav_idx_raw[qi], db_idx_q, d_idx_k_partial[qi], n_acc, pos0, 1u);
                }
            }
        }

        for (uint32_t i = 0; i < n_acc; ++i) token_hist.push_back(toks[i]);
        uint32_t h2[2];
        size_t sz = token_hist.size();
        h2[0] = (sz >= 2) ? (uint32_t)token_hist[sz - 2] : eos_id;
        h2[1] = (sz >= 1) ? (uint32_t)token_hist[sz - 1] : eos_id;
        CU_CHECK(cuMemcpyHtoDAsync(d_ple_hist, h2, 8, stream));
        cur_pos += (int)n_acc;
        uint32_t upos = (uint32_t)cur_pos;
        CU_CHECK(cuMemcpyHtoDAsync(d_pos, &upos, 4, stream));
    }

    void commit_tree_state(const uint32_t* h_tree_toks, const uint32_t* win_path, uint32_t n_acc, bool off_spine) {
        uint32_t pos0 = (uint32_t)cur_pos;
        if (h_stage && (opt9_mask & 0x800) && n_acc <= 16u) {
            memcpy(h_stage->win_path, win_path, (size_t)n_acc * 4);
            CU_CHECK(cuMemcpyHtoDAsync(d_tree_win_path, h_stage->win_path, (uint64_t)n_acc * 4ULL, stream));
        } else {
            CU_CHECK(cuMemcpyHtoDAsync(d_tree_win_path, win_path, (uint64_t)n_acc * 4ULL, stream));
        }
        bool do_idx = has_qsa_idx && (fn_qsa_idx_prep != nullptr) && !skip_qsa_idx;
        if (off_spine) {
            for (int qi = 0; qi < 10; ++qi) {
                void* ak[] = {&d_kv_k[qi], &d_kv_v[qi], &d_tree_win_path, &pos0, &n_acc};
                launch(t_qsa_kv_compact, 2u, 256u, ak);
            }
            if (do_idx && u_compact_rows_16b) {
                uint32_t rv_idx = 160u; // 640 f32 = 2560 B = 160 * 16 B
                for (int qi = 0; qi < 10; ++qi) {
                    void* ac[] = {&d_sav_idx_raw[qi], &d_tree_win_path, &n_acc, &rv_idx};
                    launch(u_compact_rows_16b, 1u, 256u, ac);
                }
            }
            if (u_compact_rows_16b) {
                uint32_t rv_tap = 1280u; // 10240 f16 = 20480 B = 1280 * 16 B
                void* at[] = {&db_df_taps, &d_tree_win_path, &n_acc, &rv_tap};
                launch(u_compact_rows_16b, 5u, 256u, at);
            }
        }
        bool graph_idx = do_idx && (df_fast != 0) && (fn_qsa_idx_prep_ptr != nullptr);
        if (graph_idx) {
            if (h_stage && (opt9_mask & 0x800)) {
                h_stage->pos0_commit = pos0;
                CU_CHECK(cuMemcpyHtoDAsync(df_pos_append, &h_stage->pos0_commit, 4, stream));
            } else {
                CU_CHECK(cuMemcpyHtoDAsync(df_pos_append, &pos0, 4, stream));
            }
        }
        uint32_t ckey = (n_acc << 3) | ((uint32_t)graph_idx << 2) | ((uint32_t)(use_fp32_gdn_state != 0) << 1) | (uint32_t)state_parity;
        auto it = tree_commit_graphs.find(ckey);
        if (it == tree_commit_graphs.end()) {
            CUgraph g = nullptr; CUgraphExec ge = nullptr;
            CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
            CUfunction cm_all = ((opt9_mask & 0x001) && d_gdn_state_tbl[state_parity] && d_const_u32 && n_acc <= 16u)
                              ? (use_fp32_gdn_state ? o9_gdn_commit_f32 : o9_gdn_commit_bf16) : nullptr;
            if (cm_all) {
                CUdeviceptr nacc_ptr = d_const_u32 + (uint64_t)n_acc * 4ULL;
                CUdeviceptr st_tbl = d_gdn_state_tbl[state_parity];
                CUdeviceptr cv_tbl = d_gdn_conv_tbl[state_parity];
                void* ac[] = {&st_tbl, &cv_tbl, &d_sav_qkvz_tbl, &d_sav_q_tbl, &d_sav_k_tbl, &d_sav_v_tbl,
                              &d_sav_dec_tbl, &d_sav_bet_tbl, &d_tree_win_path, &nacc_ptr};
                launch(cm_all, 960u, 512u, ac);
            } else {
                for (int i = 0; i < 30; ++i) {
                    void* ac[] = {&d_sav_qkvz[i], &d_gdn_conv[i], &d_tree_win_path, &n_acc};
                    launch(t_gdn_conv_commit, 64u, 128u, ac);
                    run_gdn_recur_tree(d_gdn_state[i], d_gdn_state[i], d_sav_q[i], d_sav_k[i], d_sav_v[i],
                                       d_sav_dec[i], d_sav_bet[i], 0ULL, 0ULL, 0ULL, d_tree_win_path, n_acc);
                }
            }
            {
                CUdeviceptr nullp = 0ULL;
                uint32_t mode1 = 1u;
                void* ap[] = {&nullp, &nullp, &nullp, &nullp, &nullp, &nullp,
                              &d_ple_conv_st, &d_ple_conv_st, &d_ple_gvn_scratch, &nullp, &d_tree_win_path, &n_acc, &mode1};
                launch(t_ple_gate_conv, 4u, 256u, ap);
            }
            if (graph_idx) {
                for (int l = 3; l < 40; l += 4) {
                    int qi = layers[l].qsa_idx;
                    run_qsa_idx_compress_ptr(l, d_sav_idx_raw[qi], db_idx_q, d_idx_k_partial[qi], n_acc, df_pos_append, 1u);
                }
            }
            CU_CHECK(cuStreamEndCapture(stream, &g));
            CU_CHECK(cuGraphInstantiate(&ge, g, 0));
            cuGraphDestroy(g);
            tree_commit_graphs[ckey] = ge;
            it = tree_commit_graphs.find(ckey);
        }
        CU_CHECK(cuGraphLaunch(it->second, stream));
        if (!graph_idx && do_idx) {
            for (int l = 3; l < 40; l += 4) {
                int qi = layers[l].qsa_idx;
                run_qsa_idx_compress(l, d_sav_idx_raw[qi], db_idx_q, d_idx_k_partial[qi], n_acc, pos0, 1u);
            }
        }
        for (uint32_t i = 0; i < n_acc; ++i) token_hist.push_back((int32_t)h_tree_toks[win_path[i]]);
        uint32_t h2[2];
        size_t sz = token_hist.size();
        h2[0] = (sz >= 2) ? (uint32_t)token_hist[sz - 2] : eos_id;
        h2[1] = (sz >= 1) ? (uint32_t)token_hist[sz - 1] : eos_id;
        cur_pos += (int)n_acc;
        uint32_t upos = (uint32_t)cur_pos;
        if (h_stage && (opt9_mask & 0x800)) {
            h_stage->h2[0] = h2[0]; h_stage->h2[1] = h2[1]; h_stage->upos = upos;
            CU_CHECK(cuMemcpyHtoDAsync(d_ple_hist, h_stage->h2, 8, stream));
            CU_CHECK(cuMemcpyHtoDAsync(d_pos, &h_stage->upos, 4, stream));
        } else {
            CU_CHECK(cuMemcpyHtoDAsync(d_ple_hist, h2, 8, stream));
            CU_CHECK(cuMemcpyHtoDAsync(d_pos, &upos, 4, stream));
        }
    }

    // ================= BARE-METAL PTX DFLASH2 DRAFTER (MODE == 3) =================
    void run_df_ctx_append(CUdeviceptr taps_ptr, uint32_t M, uint32_t pos0) {
        if (M == 0u) return;
        if ((uint64_t)pos0 + (uint64_t)M > (uint64_t)max_seq) return;
        if (taps_ptr == db_df_taps && M <= 16u && df_fast && df_ctx_kv_nr_ptr) {
            if (h_stage && (opt9_mask & 0x800)) {
                h_stage->df_pos_append = pos0;
                CU_CHECK(cuMemcpyHtoDAsync(df_pos_append, &h_stage->df_pos_append, 4, stream));
            } else {
                CU_CHECK(cuMemcpyHtoDAsync(df_pos_append, &pos0, 4, stream));
            }
            auto it = df_append_graphs.find(M);
            if (it == df_append_graphs.end()) {
                uint32_t m_blks = (M + 15u) / 16u;
                uint32_t u0 = 0u, nt256 = 256u, kt80 = 80u, ks20 = 20u, sk4 = 4u, nt64 = 64u, kt16 = 16u;
                CUgraph g = nullptr; CUgraphExec ge = nullptr;
                CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
                run_gemm_w8_sk_det(df.fc_w, df.fc_s, db_df_taps, df_ctx_raw, M, nt256, kt80, ks20, sk4, /*zero_if_legacy=*/true);
                { void* a[] = {&df_ctx_raw, &df.hidden_norm, &df_ctx_norm}; launch(df_rmsnorm, M, 256u, a); }
                for (int dl = 0; dl < 5; ++dl) {
                    CUdeviceptr kw = df.L[dl].qkv_w + 256ULL * 16ULL * 32ULL * 8ULL * 4ULL;
                    CUdeviceptr ks = df.L[dl].qkv_s + 256ULL * 16ULL * 8ULL * 2ULL;
                    { void* a[] = {&kw, &ks, &df_ctx_norm, &df_ctx_kv_raw, &M, &nt64, &kt16, &u0}; launch(b_gemm_w8, 16u, 128u, a, m_blks); }
                    { void* a[] = {&df_ctx_kv_raw, &df.L[dl].k_norm, &df_cos, &df_sin, &df_kv_k[dl], &df_kv_v[dl], &df_pos_append}; launch(df_ctx_kv_nr_ptr, 2u, 64u, a, M); }
                }
                CU_CHECK(cuStreamEndCapture(stream, &g));
                CU_CHECK(cuGraphInstantiate(&ge, g, 0));
                cuGraphDestroy(g);
                df_append_graphs[M] = ge;
                it = df_append_graphs.find(M);
            }
            CU_CHECK(cuGraphLaunch(it->second, stream));
            return;
        }
        uint32_t m_blks = (M + 15u) / 16u;
        uint32_t u0 = 0u, nt256 = 256u, kt80 = 80u, ks20 = 20u, sk4 = 4u, nt64 = 64u, kt16 = 16u;
        run_gemm_w8_sk_det(df.fc_w, df.fc_s, taps_ptr, df_ctx_raw, M, nt256, kt80, ks20, sk4, /*zero_if_legacy=*/true);
        { void* a[] = {&df_ctx_raw, &df.hidden_norm, &df_ctx_norm}; launch(df_rmsnorm, M, 256u, a); }
        for (int dl = 0; dl < 5; ++dl) {
            CUdeviceptr kw = df.L[dl].qkv_w + 256ULL * 16ULL * 32ULL * 8ULL * 4ULL;
            CUdeviceptr ks = df.L[dl].qkv_s + 256ULL * 16ULL * 8ULL * 2ULL;
            { void* a[] = {&kw, &ks, &df_ctx_norm, &df_ctx_kv_raw, &M, &nt64, &kt16, &u0}; launch(b_gemm_w8, 16u, 128u, a, m_blks); }
            { void* a[] = {&df_ctx_kv_raw, &df.L[dl].k_norm, &df_cos, &df_sin, &df_kv_k[dl], &df_kv_v[dl], &pos0}; launch(df_ctx_kv_nr, 2u, 64u, a, M); }
        }
    }

    void flush_df_pending() {
        if (df_pend_cnt <= 0) return;
        for (int off = 0; off < df_pend_cnt; off += MAX_M) {
            uint32_t ch = (uint32_t)std::min(MAX_M, df_pend_cnt - off);
            run_df_ctx_append(df_pend_taps + (uint64_t)off * 10240ULL * 2ULL, ch, (uint32_t)(df_pend_pos0 + off));
        }
        df_pend_cnt = 0;
    }

    void enqueue_df_draft_body(bool build_tree = false, uint32_t m_max = 16u, uint32_t max_br = 4u) {
        uint32_t M8 = 8u, M7 = 7u, m_blks = 1u, u0 = 0u, u1 = 1u;
        uint32_t nt64 = 64u, nt256 = 256u, nt320 = 320u, nt1536 = 1536u;
        uint32_t kt16 = 16u, kt48 = 48u, ks4 = 4u, ks12 = 12u, sk4 = 4u, inter6144 = 6144u, nt_lm = VOCAB_NT;

        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &df_blk_toks, &df_hid}; launch(df_embed, 8u, 256u, a); }
        { void* a[] = {&df_hid, &df.L[0].in_norm, &df_normed}; launch(df_rmsnorm, 8u, 256u, a); }

        bool use_cp_fast = (df_fast != 0) && (df_conv_prep_fast != nullptr);
        bool use_cf_fast = (df_fast != 0) && (df_conv_fin_fast != nullptr);
        bool use_gqa_mma = (df_fast != 0) && (df_gqa_attn_part != nullptr) && (df_gqa_attn_red != nullptr);
        bool use_w4_mlp = (df_w4 >= 1) && (d_df_w4_arena != 0);
        bool use_w4_attn = (df_w4 >= 2) && (d_df_w4_arena != 0);
        uint32_t gqa_ns = (uint32_t)std::max(1, std::min(32, df_gqa_splits));
        bool df_cs = ((opt9_mask & 0x080) != 0);
        CUfunction fn_df_w4 = (df_cs && o9_w4_cs) ? o9_w4_cs : b_gemm_w4;
        CUfunction fn_df_w8 = (df_cs && o9_w8_cs) ? o9_w8_cs : b_gemm_w8;

        // Deterministic split-K overwrites outputs directly (all 20 cuMemsetD8Async calls removed!)
        for (int dl = 0; dl < 5; ++dl) {
            DFlashLayerPtrs& DL = df.L[dl];
            run_gemm_w8_sk_det(DL.attn_conv_w, DL.attn_conv_s, df_normed, df_conv_coeff, M8, nt64, kt16, ks4, sk4, /*zero_if_legacy=*/true);
            { void* a[] = {&df_normed, &DL.attn_conv_base, &df_conv_coeff, &df_conv_in}; launch(use_cp_fast ? df_conv_prep_fast : df_conv_prep, use_cp_fast ? 4u : 8u, use_cp_fast ? 128u : 256u, a, 8u); }
            if (use_w4_attn) {
                void* a[] = {&DL.qkv_w4, &DL.qkv_s4, &df_conv_in, &df_qkv, &M8, &nt320, &kt16};
                launch(fn_df_w4, 80u, 128u, a, m_blks);
            } else {
                void* a[] = {&DL.qkv_w, &DL.qkv_s, &df_conv_in, &df_qkv, &M8, &nt320, &kt16, &u0};
                launch(fn_df_w8, 80u, 128u, a, m_blks);
            }
            { void* a[] = {&df_qkv, &DL.q_norm, &DL.k_norm, &df_cos, &df_sin, &df_pos, &df_q, &df_blk_k, &df_blk_v}; launch(df_qkv_nr_blk, 18u, 64u, a, 8u); }
            if (use_gqa_mma) {
                { void* ap[] = {&df_q, &df_kv_k[dl], &df_kv_v[dl], &df_blk_k, &df_blk_v, &df_pos, &df_gqa_part_o, &df_gqa_part_ml, &gqa_ns}; launch(df_gqa_attn_part, 2u, 128u, ap, gqa_ns); }
                { void* ar[] = {&df_gqa_part_o, &df_gqa_part_ml, &df_attn_o, &gqa_ns}; launch(df_gqa_attn_red, 16u, 128u, ar, 8u); }
            } else {
                { void* a[] = {&df_q, &df_kv_k[dl], &df_kv_v[dl], &df_blk_k, &df_blk_v, &df_pos, &df_attn_o}; launch(df_gqa_attn, 16u, 256u, a, 8u); }
            }
            if (use_w4_attn) {
                run_gemm_w4_sk_det(DL.o_w4, DL.o_s4, df_attn_o, df_sub_out, M8, nt256, kt16, ks4, sk4, /*zero_if_legacy=*/true);
            } else {
                run_gemm_w8_sk_det(DL.o_w, DL.o_s, df_attn_o, df_sub_out, M8, nt256, kt16, ks4, sk4, /*zero_if_legacy=*/true);
            }
            { void* a[] = {&df_sub_out, &DL.attn_conv_base, &df_conv_coeff, &df_hid, &DL.post_norm, &df_normed, &u1}; launch(use_cf_fast ? df_conv_fin_fast : df_conv_fin_res_norm, 8u, 256u, a); }

            run_gemm_w8_sk_det(DL.mlp_conv_w, DL.mlp_conv_s, df_normed, df_conv_coeff, M8, nt64, kt16, ks4, sk4, /*zero_if_legacy=*/true);
            { void* a[] = {&df_normed, &DL.mlp_conv_base, &df_conv_coeff, &df_conv_in}; launch(use_cp_fast ? df_conv_prep_fast : df_conv_prep, use_cp_fast ? 4u : 8u, use_cp_fast ? 128u : 256u, a, 8u); }
            if (use_w4_mlp) {
                void* a[] = {&DL.gu_w4, &DL.gu_s4, &df_conv_in, &df_mlp_gu, &M8, &nt1536, &kt16};
                launch(fn_df_w4, 384u, 128u, a, m_blks);
            } else {
                void* a[] = {&DL.gu_w, &DL.gu_s, &df_conv_in, &df_mlp_gu, &M8, &nt1536, &kt16, &u0};
                launch(fn_df_w8, 384u, 128u, a, m_blks);
            }
            { void* a[] = {&df_mlp_gu, &df_mlp_inter, &inter6144}; launch(b_silu_mul, 24u, 256u, a, 8u); }
            if (use_w4_mlp) {
                run_gemm_w4_sk_det(DL.d_w4, DL.d_s4, df_mlp_inter, df_sub_out, M8, nt256, kt48, ks12, sk4, /*zero_if_legacy=*/true);
            } else {
                run_gemm_w8_sk_det(DL.d_w, DL.d_s, df_mlp_inter, df_sub_out, M8, nt256, kt48, ks12, sk4, /*zero_if_legacy=*/true);
            }
            uint32_t do_next = (dl < 4) ? 1u : 0u;
            CUdeviceptr next_nw = (dl < 4) ? df.L[dl + 1].in_norm : df.norm;
            { void* a[] = {&df_sub_out, &DL.mlp_conv_base, &df_conv_coeff, &df_hid, &next_nw, &df_normed, &do_next}; launch(use_cf_fast ? df_conv_fin_fast : df_conv_fin_res_norm, 8u, 256u, a); }
        }

        CUdeviceptr hid_1_7 = df_hid + 8192ULL;
        { void* a[] = {&hid_1_7, &df.norm, &df_out_f16}; launch(df_rmsnorm, 7u, 256u, a); }
        { void* a[] = {&df_out_f16, &db_lm_sumx, &db_lm_hnorm, &db_lm_bestkey, &db_lm_surv_ids}; launch(b_lm_prep, 7u, 256u, a); }
        if ((opt9_mask & 0x100) && has_df_short && df_use_short_step && df_topk_merge_any && df_rescore_from_vals) {
            uint32_t G = (uint32_t)std::max(1, std::min(656, df_short_g));
            uint32_t ks = lm_short_k_alloc, nts = lm_short_nt_alloc;
            { void* a[] = {&d_lm_short_hi4, &d_lm_short_s, &d_lm_short_ids, &df_out_f16, &db_lm_sumx, &df_s1_vals, &df_s1_ids, &M7, &ks, &nts}; launch(o9_df_lm_short, G, 128u, a); }
            { void* a[] = {&df_s1_vals, &df_s1_ids, &df_cand_vals, &df_cand_ids, &G}; launch(df_topk_merge_any, 7u, 256u, a); }
            { void* a[] = {&d_lm_lo4, &d_lm_s, &df_out_f16, &db_lm_sumx, &df_cand_ids, &df_cand_vals, &M7}; launch(df_rescore_from_vals, M7, 256u, a); }
        } else if (df_lm_fused && df_lm_screen_topk && df_topk_merge_any && df_rescore_from_vals) {
            uint32_t G = (uint32_t)std::max(1, std::min(656, df_lm_g));
            { void* a[] = {&d_lm_hi4, &d_lm_s, &df_out_f16, &db_lm_sumx, &df_s1_vals, &df_s1_ids, &M7, &nt_lm}; launch(df_lm_screen_topk, G, 128u, a); }
            { void* a[] = {&df_s1_vals, &df_s1_ids, &df_cand_vals, &df_cand_ids, &G}; launch(df_topk_merge_any, 7u, 256u, a); }
            { void* a[] = {&d_lm_lo4, &d_lm_s, &df_out_f16, &db_lm_sumx, &df_cand_ids, &df_cand_vals, &M7}; launch(df_rescore_from_vals, M7, 256u, a); }
        } else {
            { void* a[] = {&d_lm_hi4, &d_lm_s, &df_out_f16, &db_lm_sumx, &db_lm_approx, &db_lm_bestkey, &M7, &nt_lm}; launch(b_lm_screen_m8 ? b_lm_screen_m8 : b_lm_screen, 656u, 128u, a, m_blks); }
            { void* a[] = {&db_lm_approx, &df_s1_vals, &df_s1_ids}; launch(df_topk16_s1, 64u, 256u, a, 7u); }
            { void* a[] = {&df_s1_vals, &df_s1_ids, &df_cand_vals, &df_cand_ids}; launch(df_topk16_s2, 7u, 256u, a); }
            if (df_rescore_topk16) {
                void* a[] = {&d_lm_lo4, &d_lm_s, &df_out_f16, &db_lm_sumx, &db_lm_approx, &df_cand_ids, &df_cand_vals, &M7};
                launch(df_rescore_topk16, M7, 256u, a);
            }
        }
        if (build_tree && has_tree_spec) {
            float tcb = tree_c_base, tct = tree_c_tok;
            { void* a[] = {&df_out_f16, &df.sel_proj, &d_df_hp}; launch(t_df_sel_proj, 32u, 256u, a); }
            if ((opt9_mask & 0x2000) && o9_df_lattice_cal) {
                float bl = tree_beta_log, bb = tree_beta_bilin, ctb = tree_c_tok_branch;
                void* a[] = {
                    &d_df_hp, &df.sel_pred, &df.sel_succ, &df_cand_vals, &df_cand_ids, &df_blk_toks,
                    &d_tree_toks, &d_tree_parent, &d_tree_depth, &d_tree_ancmask, &d_tree_save_slot, &d_tree_load_slot,
                    &d_tree_spine, &d_tree_out_m, &m_max, &max_br, &tcb, &tct,
                    &bl, &bb, &ctb, &d_tree_ptail, &d_tree_egain
                };
                launch(o9_df_lattice_cal, 1u, 256u, a);
            } else {
                void* a[] = {
                    &d_df_hp, &df.sel_pred, &df.sel_succ, &df_cand_vals, &df_cand_ids, &df_blk_toks,
                    &d_tree_toks, &d_tree_parent, &d_tree_depth, &d_tree_ancmask, &d_tree_save_slot, &d_tree_load_slot,
                    &d_tree_spine, &d_tree_out_m, &m_max, &max_br, &tcb, &tct
                };
                launch(t_df_lattice, 1u, 256u, a);
            }
            if ((opt9_mask & 0x200) && has_lm_hi2 && u_tree_seed_toks && d_tree_seed_toks) {
                void* as[] = {&d_tree_toks, &d_tree_parent, &d_tree_depth, &d_tree_out_m, &df_cand_ids, &d_tree_seed_toks};
                launch(u_tree_seed_toks, 1u, 16u, as);
            }
        } else {
        { void* a[] = {&df_out_f16, &df.sel_proj, &df.sel_pred, &df.sel_succ, &df_cand_vals, &df_cand_ids, &df_blk_toks, &df_out_toks}; launch(df_cand_sel, 1u, 256u, a); }
        if (u_df_trim_k) {
            CUdeviceptr out_k_ptr = df_out_toks + 28ULL;
            float c1 = df_trim_c[0], c3 = df_trim_c[1], c5 = df_trim_c[2], c7 = df_trim_c[3];
            void* a[] = {&df_cand_vals, &df_cand_ids, &df_out_toks, &out_k_ptr, &c1, &c3, &c5, &c7};
            launch(u_df_trim_k, 1u, 1u, a);
        }
        }
    }

    uint32_t run_df_draft_tree(int32_t anchor_tok, uint32_t ctx_len, uint32_t m_max, uint32_t max_br,
                               uint32_t* h_toks, uint32_t* h_parent, bool use_short = true) {
        if (h_stage && (opt9_mask & 0x800)) {
            h_stage->df_toks8[0] = anchor_tok;
            for (int i = 1; i < 8; ++i) h_stage->df_toks8[i] = (int32_t)DF_MASK_TOK;
            h_stage->df_pos = ctx_len;
            CU_CHECK(cuMemcpyHtoDAsync(df_blk_toks, h_stage->df_toks8, 32, stream));
            CU_CHECK(cuMemcpyHtoDAsync(df_pos, &h_stage->df_pos, 4, stream));
        } else {
            int32_t toks8[8] = {
                anchor_tok, (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK,
                (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK
            };
            CU_CHECK(cuMemcpyHtoDAsync(df_blk_toks, toks8, 32, stream));
            CU_CHECK(cuMemcpyHtoDAsync(df_pos, &ctx_len, 4, stream));
        }
        bool eff_short = use_short && has_df_short && ((opt9_mask & 0x100) != 0);
        uint32_t key = ((uint32_t)eff_short << 12) | (m_max << 4) | (max_br & 0xFu);
        auto it = df_tree_draft_graphs.find(key);
        if (it == df_tree_draft_graphs.end()) {
            df_use_short_step = eff_short;
            CUgraph g = nullptr; CUgraphExec ge = nullptr;
            CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
            enqueue_df_draft_body(/*build_tree=*/true, m_max, max_br);
            CU_CHECK(cuStreamEndCapture(stream, &g));
            CU_CHECK(cuGraphInstantiate(&ge, g, 0));
            cuGraphDestroy(g);
            df_use_short_step = false;
            df_tree_draft_graphs[key] = ge;
            it = df_tree_draft_graphs.find(key);
        }
        CU_CHECK(cuGraphLaunch(it->second, stream));
        uint32_t* meta_dst = (h_stage && (opt9_mask & 0x800)) ? h_stage->tree_meta : nullptr;
        uint32_t meta_stack[104];
        if (!meta_dst) meta_dst = meta_stack;
        CU_CHECK(cuMemcpyDtoHAsync(meta_dst, d_tree_meta, 104 * sizeof(uint32_t), stream));
        CU_CHECK(cuStreamSynchronize(stream));
        for (int i = 0; i < 16; ++i) { h_toks[i] = meta_dst[i]; h_parent[i] = meta_dst[16 + i]; }
        uint32_t out_m = meta_dst[103];
        if (out_m < 1u) out_m = 1u;
        if (out_m > m_max) out_m = m_max;
        return out_m;
    }

    int run_df_draft_7(int32_t anchor_tok, uint32_t ctx_len, int32_t* out7) {
        int32_t toks8[8] = {
            anchor_tok, (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK,
            (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK, (int32_t)DF_MASK_TOK
        };
        CU_CHECK(cuMemcpyHtoDAsync(df_blk_toks, toks8, 32, stream));
        CU_CHECK(cuMemcpyHtoDAsync(df_pos, &ctx_len, 4, stream));
        if (!df_draft_graph) {
            CUgraph g = nullptr;
            CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
            enqueue_df_draft_body();
            CU_CHECK(cuStreamEndCapture(stream, &g));
            CU_CHECK(cuGraphInstantiate(&df_draft_graph, g, 0));
            cuGraphDestroy(g);
        }
        CU_CHECK(cuGraphLaunch(df_draft_graph, stream));
        int32_t out8[8] = {0, 0, 0, 0, 0, 0, 0, 7};
        CU_CHECK(cuMemcpyDtoHAsync(out8, df_out_toks, 32, stream));
        CU_CHECK(cuStreamSynchronize(stream));
        for (int i = 0; i < 7; ++i) out7[i] = out8[i];
        int k_trim = out8[7];
        if (!df_trim_enabled || !u_df_trim_k || k_trim < 1 || k_trim > 7) k_trim = 7;
        return k_trim;
    }

    // ================= MTP DRAFTER (MODE == 1) =================
    int32_t run_mtp_step(const int32_t* toks, CUdeviceptr multi_hid_ptr, uint32_t M, uint32_t pos0,
                         bool predict_last, uint32_t draft_vocab_nt = VOCAB_NT) {
        uint32_t m_blks = (M + 15u) / 16u, m4 = M * 4u, m4_blks = (m4 + 15u) / 16u;
        uint32_t u0 = 0u, u1 = 1u, kt16 = 16u, kt32 = 32u, ks8 = 8u, sk4 = 4u, nt256 = 256u, nt_qsa_qkv = 1152u;

        CU_CHECK(cuMemcpyHtoDAsync(db_toks, toks, (uint64_t)M * 4ULL, stream));
        CU_CHECK(cuMemcpyHtoDAsync(dm_pos, &pos0, 4, stream));
        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &db_toks, &dm_emb_x4}; launch(b_embed, M, 256u, a); }
        { void* a[] = {&dm_emb_x4, &multi_hid_ptr, &mtp.pre_norm_emb, &mtp.pre_norm_hid, &dm_emb_norm, &dm_hid_norm}; launch(b_mtp_pre_norm, 5u, 256u, a, M); }
        { void* a[] = {&mtp.fc_emb_w, &mtp.fc_emb_s, &dm_emb_norm, &dm_fc_emb, &M, &nt256, &kt16, &u0}; launch(b_gemm_w8, 64u, 128u, a, m_blks); }
        { void* a[] = {&mtp.fc_hid_w, &mtp.fc_hid_s, &dm_hid_norm, &dm_fc_hid, &m4, &nt256, &kt16, &u0}; launch(b_gemm_w8, 64u, 128u, a, m4_blks); }
        { void* a[] = {&dm_fc_emb, &dm_fc_hid, &db_x4}; launch(b_mtp_combine, 4u, 256u, a, M); }

        run_hc_batch(M, db_x4, db_block_out, db_inj, mtp.ahc_norm, mtp.ahc_dw, mtp.ahc_ds, mtp.ahc_uw, mtp.ahc_us, db_mixed, 0u, 33u);
        { void* a[] = {&mtp.qsa_qkv_w, &mtp.qsa_qkv_s, &db_mixed, &db_qkvz, &M, &nt_qsa_qkv, &kt16, &u0}; launch(b_gemm_w8, 288u, 128u, a, m_blks); }
        { void* a[] = {&db_qkvz, &mtp.qsa_qn, &mtp.qsa_kn, &d_cos, &d_sin, &dm_pos, &db_qsa_q, &db_qsa_gate, &d_mtp_kv_k, &d_mtp_kv_v}; launch(b_qsa_pre, 20u, 256u, a, M); }
        if (!predict_last) return 0;
        { void* a[] = {&db_qsa_q, &db_qsa_gate, &d_mtp_kv_k, &d_mtp_kv_v, &dm_pos, &db_attn_f16, &db_block_out}; launch(b_qsa_attn, 16u, 256u, a, M); }
        run_gemm_w8_sk_det(mtp.qsa_o_w, mtp.qsa_o_s, db_attn_f16, db_block_out, M, nt256, kt32, ks8, sk4, /*zero_if_legacy=*/false);

        run_hc_batch(M, db_x4, db_block_out, db_inj, mtp.mhc_norm, mtp.mhc_dw, mtp.mhc_ds, mtp.mhc_uw, mtp.mhc_us, db_mixed, 1u, 33u);
        run_moe_batch_det(M, db_mixed, db_block_out, mtp.router_w, mtp.sh_gate_w, mtp.sh_gu_w, mtp.sh_gu_s, mtp.sh_d_w, mtp.sh_d_s,
                          mtp.w13_w, mtp.w13_s, mtp.w13_s2g, mtp.w13_s2u, mtp.w2_w, mtp.w2_s, mtp.w2_s2);
        { void* a[] = {&db_x4, &db_block_out, &db_inj, &mtp.fhc_norm, &db_xn, &u1, &db_hc_raw}; launch(b_hc_cn, 4u, 256u, a, M); }
        CU_CHECK(cuMemcpyDtoDAsync(dm_last_hid, db_x4 + (uint64_t)(M - 1u) * 32768ULL, 32768, stream));
        CUdeviceptr xn_last = db_xn + (uint64_t)(M - 1u) * 16384ULL;
        uint32_t nt32 = 32u;
        { void* a[] = {&mtp.fhc_dw, &mtp.fhc_ds, &xn_last, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt32}; launch(fn_hc_dn, 256u, 256u, a); }
        { void* a[] = {&mtp.fhc_uw, &mtp.fhc_us, &d_hc_down, &xn_last, &d_mixed}; launch(fn_hc_up, 256u, 256u, a); }
        { void* a[] = {&d_mixed, &d_lm_sumx, &d_lm_hnorm, &d_lm_bestkey, &d_lm_surv_cnt}; launch(fn_lm_prep, 1u, 256u, a); }
        { void* a[] = {&d_lm_hi4, &d_lm_s, &d_mixed, &d_lm_sumx, &d_lm_approx, &d_lm_bestkey, &draft_vocab_nt}; launch(fn_lm_screen, 328u, 256u, a); }
        uint64_t bk = 0;
        CU_CHECK(cuMemcpyDtoHAsync(&bk, d_lm_bestkey, 8, stream));
        CU_CHECK(cuStreamSynchronize(stream));
        return decode_bestkey_tok(bk);
    }

    void enqueue_mtp_b1_body(uint32_t draft_vocab_nt) {
        uint32_t u0 = 0u, u1 = 1u, nt33 = 33u, nt32 = 32u, nt_qsa_qkv = 1152u, nt256 = 256u, kt16 = 16u, m4 = 4u;
        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &d_tok, &dm_emb_x4}; launch(fn_embed, 1u, 256u, a); }
        { void* a[] = {&dm_emb_x4, &dm_last_hid, &mtp.pre_norm_emb, &mtp.pre_norm_hid, &dm_emb_norm, &dm_hid_norm}; launch(b_mtp_pre_norm, 5u, 256u, a, 1u); }
        { void* a[] = {&mtp.fc_emb_w, &mtp.fc_emb_s, &dm_emb_norm, &dm_fc_emb, &nt256}; launch(fn_w8_2048_sk4, 128u, 256u, a); }
        { void* a[] = {&mtp.fc_hid_w, &mtp.fc_hid_s, &dm_hid_norm, &dm_fc_hid, &m4, &nt256, &kt16, &u0}; launch(b_gemm_w8, 64u, 128u, a, 1u); }
        { void* a[] = {&dm_fc_emb, &dm_fc_hid, &d_x4}; launch(b_mtp_combine, 4u, 256u, a, 1u); }

        { void* a[] = {&d_x4, &d_block_out, &d_inj, &mtp.ahc_norm, &d_xn, &u0}; launch(fn_hc_cn, 4u, 256u, a); }
        { void* a[] = {&mtp.ahc_dw, &mtp.ahc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33}; launch(fn_hc_dn, 264u, 256u, a); }
        { void* a[] = {&mtp.ahc_uw, &mtp.ahc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256u, 256u, a); }

        { void* a[] = {&mtp.qsa_qkv_w, &mtp.qsa_qkv_s, &d_mixed, &d_qkvz, &nt_qsa_qkv}; launch(fn_w8_2048_sk2, 288u, 256u, a); }
        { void* a[] = {&d_qkvz, &mtp.qsa_qn, &mtp.qsa_kn, &d_cos, &d_sin, &dm_pos, &d_qsa_q, &d_qsa_gate, &d_mtp_kv_k, &d_mtp_kv_v}; launch(fn_qsa_pre, 20u, 256u, a); }
        { void* a[] = {&d_qsa_q, &d_qsa_gate, &d_mtp_kv_k, &d_mtp_kv_v, &dm_pos, &d_attn_f16}; launch(fn_qsa_attn, 16u, 256u, a); }
        { void* a[] = {&mtp.qsa_o_w, &mtp.qsa_o_s, &d_attn_f16, &d_block_out, &nt256}; launch(fn_w8_4096_sk8, 256u, 256u, a); }

        { void* a[] = {&d_x4, &d_block_out, &d_inj, &mtp.mhc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4u, 256u, a); }
        { void* a[] = {&mtp.mhc_dw, &mtp.mhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33}; launch(fn_hc_dn, 264u, 256u, a); }
        { void* a[] = {&mtp.mhc_uw, &mtp.mhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256u, 256u, a); }

        { void* a[] = {&mtp.router_w, &mtp.sh_gate_w, &d_mixed, &d_router_logits, &d_sh_gate}; launch(fn_router_gemv, 257u, 128u, a); }
        { void* a[] = {&d_router_logits, &d_topk_ids, &d_topk_w}; launch(fn_router_topk, 1u, 256u, a); }
        { void* a[] = {&mtp.w13_w, &mtp.w13_s, &mtp.w13_s2g, &mtp.w13_s2u, &mtp.sh_gu_w, &mtp.sh_gu_s, &d_mixed, &d_topk_ids, &d_moe_inter, &d_sh_inter}; launch(fn_moe_w13, 288u, 256u, a); }
        { void* a[] = {&mtp.w2_w, &mtp.w2_s, &mtp.w2_s2, &mtp.sh_d_w, &mtp.sh_d_s, &d_moe_inter, &d_sh_inter, &d_topk_ids, &d_topk_w, &d_sh_gate, &d_block_out}; launch(fn_moe_w2, 256u, 256u, a); }

        { void* a[] = {&d_x4, &d_block_out, &d_inj, &mtp.fhc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4u, 256u, a); }
        CU_CHECK(cuMemcpyDtoDAsync(dm_last_hid, d_x4, 32768, stream));
        { void* a[] = {&mtp.fhc_dw, &mtp.fhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt32}; launch(fn_hc_dn, 256u, 256u, a); }
        { void* a[] = {&mtp.fhc_uw, &mtp.fhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256u, 256u, a); }
        { void* a[] = {&d_mixed, &d_lm_sumx, &d_lm_hnorm, &d_lm_bestkey, &d_lm_surv_cnt}; launch(fn_lm_prep, 1u, 256u, a); }
        { void* a[] = {&d_lm_hi4, &d_lm_s, &d_mixed, &d_lm_sumx, &d_lm_approx, &d_lm_bestkey, &draft_vocab_nt}; launch(fn_lm_screen, 328u, 256u, a); }
    }

    void ensure_mtp_b1_graph(uint32_t draft_vocab_nt) {
        if (mtp_b1_graph && mtp_graph_vnt == draft_vocab_nt) return;
        if (mtp_b1_graph) { cuGraphExecDestroy(mtp_b1_graph); mtp_b1_graph = nullptr; }
        CUgraph g = nullptr;
        CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
        enqueue_mtp_b1_body(draft_vocab_nt);
        CU_CHECK(cuStreamEndCapture(stream, &g));
        CU_CHECK(cuGraphInstantiate(&mtp_b1_graph, g, 0));
        cuGraphDestroy(g);
        mtp_graph_vnt = draft_vocab_nt;
    }

    int32_t run_mtp_b1(int32_t tok, uint32_t pos, uint32_t draft_vocab_nt = VOCAB_NT) {
        ensure_mtp_b1_graph(draft_vocab_nt);
        CU_CHECK(cuMemcpyHtoDAsync(d_tok, &tok, 4, stream));
        CU_CHECK(cuMemcpyHtoDAsync(dm_pos, &pos, 4, stream));
        CU_CHECK(cuGraphLaunch(mtp_b1_graph, stream));
        uint64_t bk = 0;
        CU_CHECK(cuMemcpyDtoHAsync(&bk, d_lm_bestkey, 8, stream));
        CU_CHECK(cuStreamSynchronize(stream));
        return decode_bestkey_tok(bk);
    }

    // Single-sync multi-step MTP draft loop (chains d_tok + dm_pos on device, 1 DtoH at the end)
    void run_mtp_b1_multi(int32_t start_tok, uint32_t start_pos, int k_want,
                          uint32_t draft_vocab_nt, int32_t* out_toks) {
        if (k_want <= 0) return;
        if (k_want == 1 || !u_unpack_bk_tok) {
            int32_t t = start_tok;
            for (int d = 0; d < k_want; ++d) {
                t = run_mtp_b1(t, start_pos + (uint32_t)d, draft_vocab_nt);
                out_toks[d] = t;
                if (is_eos_tok(t)) break;
            }
            return;
        }
        ensure_mtp_b1_graph(draft_vocab_nt);
        CU_CHECK(cuMemcpyHtoDAsync(d_tok, &start_tok, 4, stream));
        CU_CHECK(cuMemcpyHtoDAsync(dm_pos, &start_pos, 4, stream));
        uint32_t vocab = VOCAB_SIZE;
        for (int d = 0; d < k_want; ++d) {
            CU_CHECK(cuGraphLaunch(mtp_b1_graph, stream));
            uint32_t ud = (uint32_t)d;
            void* au[] = {&d_lm_bestkey, &d_tok, &dm_draft_toks, &ud, &vocab};
            launch(u_unpack_bk_tok, 1u, 1u, au);
            if (d + 1 < k_want) {
                void* ai[] = {&dm_pos};
                launch(fn_inc_pos, 1u, 1u, ai);
            }
        }
        CU_CHECK(cuMemcpyDtoHAsync(out_toks, dm_draft_toks, (uint64_t)k_want * 4ULL, stream));
        CU_CHECK(cuStreamSynchronize(stream));
    }

    // ================= SPEC-LOOKUP-PLACES DRAFTER =================
    // Follows a source cursor; prefers a sustained 16-token followed match over farther duplicates,
    // a 4-token nearby match after an edit, and a longer global anchor when not following a cursor.
    int find_lookup_place(const std::vector<int32_t>& seq, int seq_len, int source_limit,
                          int min_nearby, int min_global, int* out_match_len, bool* out_from_followed) const {
        if (seq_len < 4 || source_limit < 4) return -1;
        int best_pos = -1, best_len = 0;
        bool from_fol = false;

        // 1. Followed cursor window (prefer exact continuation, then closest, then longest)
        if (followed_pos >= 0 && steps_since_copy <= 8) {
            int expect = followed_pos;
            int lo = std::max(1, expect - 8);
            int hi = std::min(source_limit - 1, expect + 64);
            int req = (followed_streak >= 16 && steps_since_copy <= 3) ? std::min(min_nearby, 2) : min_nearby;
            int best_dist = INT_MAX;
            for (int p = lo; p <= hi; ++p) {
                int l = 0;
                int lim = std::min({48, p + 1, seq_len});
                while (l < lim && seq[p - l] == seq[seq_len - 1 - l]) ++l;
                if (l >= req) {
                    int dist = std::abs(p - expect);
                    bool better = false;
                    if (best_pos < 0) better = true;
                    else if (dist == 0 && best_dist != 0) better = true;
                    else if (best_dist != 0 && l > best_len) better = true;
                    else if (l == best_len && dist < best_dist) better = true;
                    if (better) {
                        best_pos = p;
                        best_len = l;
                        best_dist = dist;
                        from_fol = true;
                    }
                }
            }
            // Sustained 16-token followed match always wins over any farther duplicate!
            if (best_pos >= 0 && (followed_streak >= 16 || best_len >= 4)) {
                if (out_match_len) *out_match_len = best_len;
                if (out_from_followed) *out_from_followed = true;
                return best_pos;
            }
        }

        // 2. Global scan (latest longest match >= min_global)
        if (seq_len >= min_global && source_limit >= min_global) {
            int32_t t0 = seq[seq_len - 1], t1 = seq[seq_len - 2], t2 = seq[seq_len - 3], t3 = seq[seq_len - 4];
            for (int p = source_limit - 1; p >= std::max(3, min_global - 1); --p) {
                if (seq[p] == t0 && seq[p - 1] == t1 && seq[p - 2] == t2 && seq[p - 3] == t3) {
                    int l = 4;
                    int lim = std::min({48, p + 1, seq_len});
                    while (l < lim && seq[p - l] == seq[seq_len - 1 - l]) ++l;
                    if (l >= min_global && l > best_len) {
                        best_len = l;
                        best_pos = p;
                        from_fol = false;
                        if (best_len >= 16) break;
                    }
                }
            }
        }
        if (best_pos >= 0) {
            if (out_match_len) *out_match_len = best_len;
            if (out_from_followed) *out_from_followed = from_fol;
        }
        return best_pos;
    }

    int recommended_copy_k(bool from_followed, int max_rem) const {
        int cap = from_followed ? cur_copy_k : 15; // Never launch wide >15 drafts for an unfollowed new source
        if (run_len_cnt >= 2 && followed_streak < 32) {
            int mean_run = run_len_sum / run_len_cnt;
            int guided = snap_copy_bucket(std::max(15, mean_run + 4), consec_full_63 >= 2);
            cap = std::min(cap, guided);
        }
        return std::min(cap, max_rem);
    }

    int suffix_lookup_draft(const std::vector<int32_t>& seq, int max_k, int32_t* drafts,
                            int* out_src_next = nullptr, bool* out_from_followed = nullptr) {
        int n = (int)seq.size();
        if (n < 6 || max_k <= 0) return 0;
        int mlen = 0;
        bool from_fol = false;
        int p = find_lookup_place(seq, n, n - 1, /*min_nearby=*/4, /*min_global=*/16, &mlen, &from_fol);
        if (p < 0) {
            // Allow an 8-token global match only for a compact unfollowed burst (avoids oversized M=64 on json:40)
            p = find_lookup_place(seq, n, n - 1, /*min_nearby=*/4, /*min_global=*/8, &mlen, &from_fol);
            if (p >= 0 && !from_fol) max_k = std::min(max_k, 15);
        }
        if (p < 0 || p + 1 >= n) return 0;
        int want = recommended_copy_k(from_fol, max_k);
        int avail = std::min(want, n - 1 - p);
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) drafts[i] = seq[p + 1 + i];
        if (out_src_next) *out_src_next = p + 1;
        if (out_from_followed) *out_from_followed = from_fol;
        return avail;
    }

    // Merge suffix lookup directly behind drafter's candidate tokens after an edit mismatch.
    int merge_lookup_behind_draft(const std::vector<int32_t>& seq, int32_t* cand, int k_draft,
                                  int rem, int* out_prefix_k, int* out_src_next, bool* out_from_followed) {
        if (k_draft <= 0 || k_draft >= rem || k_draft >= MAX_M - 1) return 0;
        int n = (int)seq.size();
        if (n < 6) return 0;
        std::vector<int32_t> probe = seq;
        probe.reserve((size_t)(n + k_draft));
        for (int d = 0; d < k_draft; ++d) probe.push_back(cand[1 + d]);

        int best_k_use = -1, best_p = -1, best_mlen = 0;
        bool best_fol = false;
        for (int k_use = k_draft; k_use >= 1; --k_use) {
            if (is_eos_tok(cand[k_use])) continue;
            int plen = n + k_use;
            int mlen = 0;
            bool from_fol = false;
            int p = find_lookup_place(probe, plen, n - 1, /*min_nearby=*/(k_use >= 3 ? 3 : 4), /*min_global=*/12, &mlen, &from_fol);
            if (p >= 0 && p + 1 < n) {
                if (from_fol || best_p < 0 || mlen > best_mlen) {
                    best_k_use = k_use;
                    best_p = p;
                    best_mlen = mlen;
                    best_fol = from_fol;
                    if (from_fol) break;
                }
            }
        }
        if (best_p < 0 || best_k_use <= 0) return 0;
        int max_tail = std::min(MAX_M - 1 - best_k_use, rem - best_k_use);
        if (max_tail <= 0) return 0;
        int want_total = recommended_copy_k(best_fol, best_k_use + max_tail);
        int k_merge = std::min({std::max(0, want_total - best_k_use), max_tail, n - 1 - best_p});
        // Snap total M = 1 + best_k_use + k_merge down to a cached verify bucket when M > 16
        int total_m = 1 + best_k_use + k_merge;
        if (total_m > 16) {
            static const int kBuckets[] = {16, 24, 32, 48, 64, 96, 128};
            int snapped = 16;
            for (int b : kBuckets) if (b <= total_m) snapped = b;
            k_merge = snapped - 1 - best_k_use;
        }
        if (k_merge <= 0) return 0;
        for (int i = 0; i < k_merge; ++i) cand[1 + best_k_use + i] = seq[best_p + 1 + i];
        if (out_prefix_k) *out_prefix_k = best_k_use;
        if (out_src_next) *out_src_next = best_p + 1;
        if (out_from_followed) *out_from_followed = best_fol;
        return k_merge;
    }

    int choose_adaptive_k(int k_max) const {
        if (k_max <= 1) return k_max;
        // Recalibrated 270 W RTX 3090 step costs (verify + MTP draft)
        static const float kCost[9] = {4.76f, 5.51f, 6.20f, 6.83f, 7.44f, 8.02f, 8.58f, 9.12f, 9.64f};
        int lim = std::min(k_max, 8);
        int best_k = 1;
        float best_rate = 1.0f / kCost[0];
        float prod = 1.0f, exp_toks = 1.0f;
        for (int k = 1; k <= lim; ++k) {
            prod *= q_ema[k - 1];
            exp_toks += prod;
            float rate = exp_toks / kCost[k];
            if (rate > best_rate) { best_rate = rate; best_k = k; }
        }
        if (consec_full_acc >= 2 && best_k < lim) best_k = std::min(lim, best_k + 1);
        return best_k;
    }
};

static bool load_file_to_gpu(const char* path, CUdeviceptr dst, uint64_t total_bytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open arena"); return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { perror("fstat arena"); close(fd); return false; }
    if ((uint64_t)st.st_size < total_bytes) {
        fprintf(stderr, "Arena file truncated: %llu < expected %llu bytes\n",
                (unsigned long long)st.st_size, (unsigned long long)total_bytes);
        close(fd);
        return false;
    }
    const size_t CHUNK = 128ULL * 1024ULL * 1024ULL;
    void* hbuf = nullptr;
    if (cuMemHostAlloc(&hbuf, CHUNK, 0) != CUDA_SUCCESS) {
        fprintf(stderr, "load_file_to_gpu: cuMemHostAlloc(%zu) failed\n", CHUNK);
        close(fd);
        return false;
    }
    uint64_t done = 0;
    bool ok = true;
    while (done < total_bytes) {
        size_t to_read = (total_bytes - done < CHUNK) ? (size_t)(total_bytes - done) : CHUNK;
        size_t got = 0;
        while (got < to_read) {
            ssize_t r = read(fd, (char*)hbuf + got, to_read - got);
            if (r < 0) {
                if (errno == EINTR) continue;
                perror("read arena"); ok = false; break;
            }
            if (r == 0) {
                fprintf(stderr, "read arena: unexpected EOF at %llu / %llu bytes\n",
                        (unsigned long long)(done + got), (unsigned long long)total_bytes);
                ok = false; break;
            }
            got += (size_t)r;
        }
        if (!ok) break;
        CUresult cr = cuMemcpyHtoD(dst + done, hbuf, got);
        if (cr != CUDA_SUCCESS) {
            const char* s = nullptr; cuGetErrorString(cr, &s);
            fprintf(stderr, "load_file_to_gpu: cuMemcpyHtoD failed at %llu: %s\n",
                    (unsigned long long)done, s ? s : "?");
            ok = false; break;
        }
        done += got;
    }
    cuMemFreeHost(hbuf);
    close(fd);
    return ok;
}

static bool configure_kernel_smem(CUfunction fn, const char* name, uint32_t target_dyn_smem, uint32_t& out_dyn_smem) {
    int static_smem = 0;
    CUresult gr = cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    if (gr != CUDA_SUCCESS) {
        const char* s = nullptr; cuGetErrorString(gr, &s);
        fprintf(stderr, "Warning: failed to query static SMEM on %s: %s\n", name, s ? s : "?");
        out_dyn_smem = 0u;
        return false;
    }
    out_dyn_smem = (static_smem >= (int)target_dyn_smem) ? 0u : target_dyn_smem;
    if ((uint32_t)static_smem + out_dyn_smem > 49152u && out_dyn_smem > 0u) {
        CUresult r = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)out_dyn_smem);
        if (r != CUDA_SUCCESS) {
            const char* s = nullptr; cuGetErrorString(r, &s);
            fprintf(stderr, "Warning: failed to set max dynamic SMEM=%u on %s (static=%d): %s\n",
                    out_dyn_smem, name, static_smem, s ? s : "?");
            out_dyn_smem = 0u;
            return false;
        }
    }
    return true;
}

extern "C" {

void q4s_destroy(Qwen4SpecEngine* E);
void q4s_reset(Qwen4SpecEngine* E);

Qwen4SpecEngine* q4s_create(
    const char* arena_bin, uint64_t arena_bytes,
    const char* core_cubin, const char* ops_cubin, const char* batch_cubin,
    const char* ple_safetensors, const uint64_t* ple_shard_file_offsets,
    const char** tensor_names, const uint64_t* tensor_offsets, int num_tensors,
    float ple_scale, int max_seq
) {
    if (!arena_bin || !core_cubin || !ops_cubin || !batch_cubin || !ple_safetensors ||
        !ple_shard_file_offsets || !tensor_names || !tensor_offsets ||
        arena_bytes == 0 || num_tensors <= 0 || max_seq < 2) {
        fprintf(stderr, "q4s_create: invalid arguments (arena_bytes=%llu, num_tensors=%d, max_seq=%d)\n",
                (unsigned long long)arena_bytes, num_tensors, max_seq);
        return nullptr;
    }

    // Validate tensor table (names, uniqueness, 256-byte alignment, non-overlapping spans,
    // and all required tensor names/sizes) before touching GPU memory or uploading the 21.3 GB arena.
    std::unordered_map<std::string, uint64_t> mp_off;
    std::unordered_map<std::string, uint64_t> mp_span;
    mp_off.reserve((size_t)num_tensors * 2);
    mp_span.reserve((size_t)num_tensors * 2);
    std::vector<std::pair<uint64_t, int>> sorted_offs;
    sorted_offs.reserve((size_t)num_tensors);
    for (int i = 0; i < num_tensors; ++i) {
        if (!tensor_names[i] || !tensor_names[i][0]) {
            fprintf(stderr, "q4s_create: null/empty tensor name at index %d\n", i);
            return nullptr;
        }
        if (tensor_offsets[i] >= arena_bytes) {
            fprintf(stderr, "q4s_create: tensor %s offset %llu >= arena_bytes %llu\n",
                    tensor_names[i], (unsigned long long)tensor_offsets[i], (unsigned long long)arena_bytes);
            return nullptr;
        }
        if ((tensor_offsets[i] & 255ULL) != 0ULL) {
            fprintf(stderr, "q4s_create: tensor %s offset %llu is not 256-byte aligned\n",
                    tensor_names[i], (unsigned long long)tensor_offsets[i]);
            return nullptr;
        }
        if (!mp_off.emplace(tensor_names[i], tensor_offsets[i]).second) {
            fprintf(stderr, "q4s_create: duplicate tensor name %s\n", tensor_names[i]);
            return nullptr;
        }
        sorted_offs.emplace_back(tensor_offsets[i], i);
    }
    std::sort(sorted_offs.begin(), sorted_offs.end(),
              [](const std::pair<uint64_t, int>& a, const std::pair<uint64_t, int>& b) {
                  return a.first < b.first;
              });
    for (int i = 0; i < num_tensors; ++i) {
        uint64_t off = sorted_offs[(size_t)i].first;
        uint64_t nxt = (i + 1 < num_tensors) ? sorted_offs[(size_t)(i + 1)].first : arena_bytes;
        if (nxt == off) {
            fprintf(stderr, "q4s_create: overlapping tensors %s and %s at offset %llu\n",
                    tensor_names[sorted_offs[(size_t)i].second],
                    tensor_names[sorted_offs[(size_t)(i + 1)].second],
                    (unsigned long long)off);
            return nullptr;
        }
        mp_span.emplace(tensor_names[sorted_offs[(size_t)i].second], nxt - off);
    }
    auto check_t = [&](const std::string& name, uint64_t min_bytes, bool required) -> bool {
        auto it = mp_off.find(name);
        if (it == mp_off.end()) {
            if (required) {
                fprintf(stderr, "q4s_create: missing required tensor %s\n", name.c_str());
                return false;
            }
            return true;
        }
        uint64_t span = mp_span[name];
        if (span < min_bytes) {
            fprintf(stderr, "q4s_create: tensor %s at offset %llu overlaps/exceeds arena (span=%llu < need=%llu)\n",
                    name.c_str(), (unsigned long long)it->second,
                    (unsigned long long)span, (unsigned long long)min_bytes);
            return false;
        }
        return true;
    };
    auto check_w8 = [&](const std::string& pref, uint64_t N, uint64_t K, bool req = true) -> bool {
        return check_t(pref + "_w", N * K, req) && check_t(pref + "_s", N * (K / 128ULL) * 2ULL, req);
    };
    auto check_w4 = [&](const std::string& pref, uint64_t N, uint64_t K) -> bool {
        return check_t(pref + "_w", N * K / 2ULL, true) && check_t(pref + "_s", N * (K / 32ULL) * 2ULL, true);
    };
    auto check_nvfp4 = [&](const std::string& pref, uint64_t NE, uint64_t N, uint64_t K) -> bool {
        return check_t(pref + "_w", NE * N * K / 2ULL, true) && check_t(pref + "_s", NE * N * (K / 16ULL), true);
    };
    auto check_hc = [&](const std::string& pref, bool comb) -> bool {
        return check_t(pref + ".norm", 8192ULL * 2ULL, true) &&
               check_w8(pref + ".down", comb ? 264ULL : 256ULL, 8192ULL) &&
               check_w8(pref + ".up", 8192ULL, 256ULL);
    };
    auto check_moe = [&](const std::string& pref) -> bool {
        return check_t(pref + ".router_w", 256ULL * 2048ULL * 2ULL, true) &&
               check_t(pref + ".sh_gate_w", 2048ULL * 2ULL, true) &&
               check_w8(pref + ".sh_gu", 1024ULL, 2048ULL) &&
               check_w8(pref + ".sh_d", 2048ULL, 512ULL) &&
               check_nvfp4(pref + ".w13", 256ULL, 1024ULL, 2048ULL) &&
               check_t(pref + ".w13_s2g", 256ULL * 4ULL, true) &&
               check_t(pref + ".w13_s2u", 256ULL * 4ULL, true) &&
               check_nvfp4(pref + ".w2", 256ULL, 2048ULL, 512ULL) &&
               check_t(pref + ".w2_s2", 256ULL * 4ULL, true);
    };
    const uint64_t V = (uint64_t)VOCAB_SIZE;
    bool tensors_ok =
        check_t("embed.w", V * 1024ULL, true) &&
        check_t("embed.s", V * 128ULL, true) &&
        check_t("embed.s2", 4ULL, true) &&
        check_t("lm_head.hi4", V * 1024ULL, true) &&
        check_t("lm_head.lo4", V * 1024ULL, true) &&
        check_t("lm_head.s", V * 16ULL * 2ULL, true) &&
        check_t("lm_head.rl2", V * 4ULL, true) &&
        check_hc("final_hc", false) &&
        check_w8("ple.kv", 10240ULL, 2048ULL) &&
        check_t("ple.norm_key", 8192ULL * 2ULL, true) &&
        check_t("ple.norm_query", 8192ULL * 2ULL, true) &&
        check_t("ple.norm_conv", 8192ULL * 2ULL, true) &&
        check_t("ple.conv1d", 8192ULL * 4ULL * 2ULL, true) &&
        check_t("ple.scale", 4ULL, false) &&
        check_t("ple.mult", 3ULL * 8ULL, true) &&
        check_t("ple.offs", 16ULL * 8ULL, true) &&
        check_t("ple.sizes", 16ULL * 8ULL, true);
    for (int l = 0; l < 40; ++l) {
        std::string op = "L" + std::to_string(l);
        tensors_ok &= check_hc(op + ".attn_hc", true);
        tensors_ok &= check_hc(op + ".mlp_hc", true);
        if (l % 4 != 3) {
            tensors_ok &= check_w4(op + ".gdn.qkvz", 12288ULL, 2048ULL);
            tensors_ok &= check_w4(op + ".gdn.out", 2048ULL, 4096ULL);
            tensors_ok &= check_t(op + ".gdn.ab_w", 64ULL * 2048ULL * 2ULL, true);
            tensors_ok &= check_t(op + ".gdn.conv1d", 8192ULL * 4ULL * 2ULL, true);
            tensors_ok &= check_t(op + ".gdn.A_log", 32ULL * 4ULL, true);
            tensors_ok &= check_t(op + ".gdn.dt_bias", 32ULL * 4ULL, true);
            tensors_ok &= check_t(op + ".gdn.norm", 128ULL * 2ULL, true);
        } else {
            tensors_ok &= check_w8(op + ".qsa.qkv", 9216ULL, 2048ULL);
            tensors_ok &= check_w8(op + ".qsa.o", 2048ULL, 4096ULL);
            tensors_ok &= check_t(op + ".qsa.q_norm", 256ULL * 2ULL, true);
            tensors_ok &= check_t(op + ".qsa.k_norm", 256ULL * 2ULL, true);
            tensors_ok &= check_w8(op + ".qsa.idx", 640ULL, 2048ULL, false);
            tensors_ok &= check_t(op + ".qsa.idx_qn", 128ULL * 2ULL, false);
            tensors_ok &= check_t(op + ".qsa.idx_kn", 128ULL * 2ULL, false);
        }
        tensors_ok &= check_moe(op + ".moe");
    }
    tensors_ok &= check_t("mtp.pre_fc_norm_emb", 2048ULL * 2ULL, true);
    tensors_ok &= check_t("mtp.pre_fc_norm_hid", 8192ULL * 2ULL, true);
    tensors_ok &= check_w8("mtp.fc_emb", 2048ULL, 2048ULL);
    tensors_ok &= check_w8("mtp.fc_hid", 2048ULL, 2048ULL);
    tensors_ok &= check_hc("mtp.attn_hc", true);
    tensors_ok &= check_hc("mtp.mlp_hc", true);
    tensors_ok &= check_hc("mtp.final_hc", false);
    tensors_ok &= check_w8("mtp.qsa.qkv", 9216ULL, 2048ULL);
    tensors_ok &= check_w8("mtp.qsa.o", 2048ULL, 4096ULL);
    tensors_ok &= check_t("mtp.qsa.q_norm", 256ULL * 2ULL, true);
    tensors_ok &= check_t("mtp.qsa.k_norm", 256ULL * 2ULL, true);
    tensors_ok &= check_moe("mtp.moe");
    if (!tensors_ok) return nullptr;

    CU_CHECK(cuInit(0));
    int dev_count = 0;
    CU_CHECK(cuDeviceGetCount(&dev_count));
    int dev_id = read_env_int("AASM_CUDA_DEVICE", read_env_int("CUDA_DEVICE", 0));
    if (dev_count <= 0 || dev_id < 0 || dev_id >= dev_count) {
        fprintf(stderr, "q4s_create: invalid CUDA device %d (available=%d)\n", dev_id, dev_count);
        return nullptr;
    }

    auto* E = new Qwen4SpecEngine();
    CU_CHECK(cuDeviceGet(&E->dev, dev_id));
    if (read_env_int("AASM_CTX_SPIN", 1) != 0) {
        unsigned int pflags = 0; int pactive = 0;
        if (cuDevicePrimaryCtxGetState(E->dev, &pflags, &pactive) == CUDA_SUCCESS && !pactive) {
            (void)cuDevicePrimaryCtxSetFlags(E->dev, (pflags & ~CU_CTX_SCHED_MASK) | CU_CTX_SCHED_SPIN);
        }
    }
    CU_CHECK(cuDevicePrimaryCtxRetain(&E->ctx, E->dev));
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamCreate(&E->stream, CU_STREAM_NON_BLOCKING));
    CU_CHECK(cuEventCreate(&E->ev_pf_start, 0));
    CU_CHECK(cuEventCreate(&E->ev_pf_end, 0));
    E->arena_bytes = arena_bytes;
    E->ple_scale = ple_scale;
    E->max_seq = max_seq;

    // Runtime options from env (overridable via q4s_set_options)
    E->prefill_fp32 = read_env_int("AASM_PREFILL_FP32", 0) != 0 ? 1 : 0;
    int want_gdn_fp32 = read_env_int("AASM_GDN_FP32", 1) != 0 ? 1 : 0;
    E->use_sparse_qsa = read_env_int("AASM_SPARSE_QSA", 1) != 0 ? 1 : 0;
    E->profile_phases = read_env_int("AASM_PROFILE", 0) != 0 ? 1 : 0;
    E->verify_use_pf = read_env_int("AASM_VERIFY_PF", 1) != 0 ? 1 : 0;
    E->verify_pf_min = read_env_int("AASM_VERIFY_PF_MIN", 96);
    E->df_trim_enabled = read_env_int("AASM_DF_TRIM", 1) != 0 ? 1 : 0;
    E->batch_fast = read_env_int("AASM_BATCH_FAST", 1) != 0 ? 1 : 0;
    E->batch_fast_mask = read_env_int("AASM_BF_MASK", E->batch_fast ? 0x2FF5F : 0);
    E->hc_sk = read_env_int("AASM_HC_SK", 16);
    E->hc_up_gx = std::max(1, std::min(256, read_env_int("AASM_HC_UP_GX", 256)));
    E->df_fast = read_env_int("AASM_DF_FAST", 1) != 0 ? 1 : 0;
    E->df_gqa_splits = read_env_int("AASM_DF_GQA_SPLITS", 8);
    E->df_lm_fused = read_env_int("AASM_DF_LM_FUSED", 1) != 0 ? 1 : 0;
    E->df_lm_g = std::max(1, std::min(656, read_env_int("AASM_DF_LM_G", 164)));
    E->df_w4 = std::max(0, std::min(2, read_env_int("AASM_DF_W4", 0)));
    E->tree_spec = read_env_int("AASM_TREE_SPEC", 1) != 0 ? 1 : 0;
    E->tree_m_max = std::max(2, std::min(16, read_env_int("AASM_TREE_M_MAX", 12)));
    E->tree_max_branches = std::max(0, std::min(4, read_env_int("AASM_TREE_MAX_BR", 2)));
    if (const char* s = getenv("AASM_TREE_C_TOK")) E->tree_c_tok = strtof(s, nullptr);
    E->tree_c_tok_branch = E->tree_c_tok;
    if (const char* s = getenv("AASM_TREE_C_BASE")) E->tree_c_base = strtof(s, nullptr);
    if (const char* s = getenv("AASM_TREE_BETA_LOG")) E->tree_beta_log = strtof(s, nullptr);
    if (const char* s = getenv("AASM_TREE_BETA_BILIN")) E->tree_beta_bilin = strtof(s, nullptr);
    if (const char* s = getenv("AASM_TREE_C_TOK_BR")) E->tree_c_tok_branch = strtof(s, nullptr);
    E->opt9_mask = read_env_int("AASM_OPT9_MASK", 0x7D25);
    E->dense_w4 = std::max(0, std::min(2, read_env_int("AASM_DENSE_W4", 0)));
    E->df_short_k = std::max(0, std::min((int)VOCAB_SIZE, read_env_int("AASM_DF_SHORT_K", 98304)));
    E->df_short_g = std::max(1, std::min(656, read_env_int("AASM_DF_SHORT_G", 164)));
    E->lm_hi2_noapprox = read_env_int("AASM_LM_HI2_NOAPPROX", 1) != 0 ? 1 : 0;
    E->lm_hi2_cap = std::max(4096, std::min(262144, read_env_int("AASM_LM_HI2_CAP", 65536)));

    auto gf = [](CUmodule m, const char* n) -> CUfunction {
        CUfunction f = nullptr;
        CU_CHECK(cuModuleGetFunction(&f, m, n));
        return f;
    };
    auto gf_opt = [](CUmodule m, const char* n) -> CUfunction {
        if (!m) return nullptr;
        CUfunction f = nullptr;
        if (cuModuleGetFunction(&f, m, n) == CUDA_SUCCESS) return f;
        return nullptr;
    };

    CU_CHECK(cuModuleLoad(&E->mod_core, core_cubin));
    CU_CHECK(cuModuleLoad(&E->mod_ops, ops_cubin));
    CU_CHECK(cuModuleLoad(&E->mod_batch, batch_cubin));
    if (cuModuleLoadData(&E->mod_util, kUtilPtxSrc) == CUDA_SUCCESS) {
        E->u_f32_to_f16 = gf_opt(E->mod_util, "q4s_f32_to_f16");
        E->u_unpack_bk_tok = gf_opt(E->mod_util, "q4s_unpack_bk_tok");
        E->u_df_trim_k = gf_opt(E->mod_util, "q4s_df_trim_k");
        E->u_compact_rows_16b = gf_opt(E->mod_util, "q4s_compact_rows_16b");
        E->u_tree_seed_toks = gf_opt(E->mod_util, "q4s_tree_seed_toks");
    } else {
        fprintf(stderr, "Warning: failed to load embedded utility PTX module\n");
    }

    E->fn_hc_cn = gf(E->mod_core, "hc_combine_norm_m1");
    E->fn_hc_dn = gf(E->mod_core, "hc_down_fast_m1");
    E->fn_hc_up = gf(E->mod_core, "hc_up_mix_w8_m1");
    E->fn_moe_w13 = gf(E->mod_core, "moe_w13_silu_fused_m1");
    E->fn_moe_w2 = gf(E->mod_core, "moe_w2_reduce_fused_m1");
    E->fn_lm_screen = gf(E->mod_core, "lm_head_screen_m1");

    E->fn_w4_2048_sk2 = gf(E->mod_ops, "gemv_w4_k2048_sk2_f32");
    E->fn_w4_4096_sk8 = gf(E->mod_ops, "gemv_w4_k4096_sk8_f32");
    E->fn_w8_2048_sk2 = gf(E->mod_ops, "gemv_w8_k2048_sk2_f32");
    E->fn_w8_2048_sk4 = gf(E->mod_ops, "gemv_w8_k2048_sk4_f32");
    E->fn_w8_4096_sk8 = gf(E->mod_ops, "gemv_w8_k4096_sk8_f32");
    E->fn_embed = gf(E->mod_ops, "embed_nvfp4_m1");
    E->fn_ple_lookup = gf(E->mod_ops, "ple_ngram_lookup_m1");
    E->fn_ple_gate_conv = gf(E->mod_ops, "ple_gate_conv_add_m1");
    E->fn_gdn_pre = gf(E->mod_ops, "gdn_pre_recur_m1");
    E->fn_gdn_recur_bf16 = gf(E->mod_ops, "gdn_delta_recur_bf16_m1");
    E->fn_gdn_recur_f32 = gf_opt(E->mod_ops, "gdn_delta_recur_f32_m1");
    if (!E->fn_gdn_recur_f32) E->fn_gdn_recur_f32 = gf_opt(E->mod_ops, "gdn_delta_recur_fp32_m1");
    E->fn_gdn_gnorm = gf(E->mod_ops, "gdn_gated_norm_m1");
    E->fn_qsa_pre = gf(E->mod_ops, "qsa_norm_rope_kv_m1");
    E->fn_qsa_attn = gf(E->mod_ops, "qsa_flash_decode_m1");
    E->fn_router_gemv = gf(E->mod_ops, "router_gemv_bf16_m1");
    E->fn_router_topk = gf(E->mod_ops, "router_softmax_topk8_m1");
    E->fn_lm_prep = gf(E->mod_ops, "lm_head_prep_m1");
    E->fn_lm_tau = gf(E->mod_ops, "lm_head_rescore_tau_m1");
    E->fn_lm_scan82 = gf(E->mod_ops, "lm_head_rescore_scan82_m1");
    E->fn_lm_exact = gf(E->mod_ops, "lm_head_rescore_exact_m1");
    E->fn_lm_tau_multi = gf_opt(E->mod_ops, "lm_head_rescore_tau_multi_m1");
    E->fn_lm_scan82_multi = gf_opt(E->mod_ops, "lm_head_rescore_scan82_multi_m1");
    E->fn_lm_exact_multi = gf_opt(E->mod_ops, "lm_head_rescore_exact_multi_m1");
    E->has_lm_multi = (E->fn_lm_tau_multi && E->fn_lm_scan82_multi && E->fn_lm_exact_multi && E->u_unpack_bk_tok);
    E->fn_inc_pos = gf(E->mod_ops, "inc_pos_m1");
    E->fn_lm_full_logits = gf_opt(E->mod_ops, "lm_head_full_logits_f32");
    E->legacy_lm_exact = (!E->fn_lm_full_logits) || (read_env_int("AASM_LEGACY_LM_EXACT", 0) != 0);

    E->b_gemm_w8 = gf(E->mod_batch, "gemm_w8_mma");
    E->b_gemm_w4 = gf(E->mod_batch, "gemm_w4_mma");
    E->b_gemm_w8_sk = gf_opt(E->mod_batch, "gemm_w8_mma_sk");
    E->b_gemm_w8_sk_scale = gf_opt(E->mod_batch, "gemm_w8_mma_sk_scale");
    E->b_gemm_w4_sk = gf_opt(E->mod_batch, "gemm_w4_mma_sk");
    E->b_gemm_w8_sk_part = gf_opt(E->mod_batch, "gemm_w8_mma_sk_part");
    E->b_gemm_w4_sk_part = gf_opt(E->mod_batch, "gemm_w4_mma_sk_part");
    E->b_reduce_sk_ord = gf_opt(E->mod_batch, "reduce_splitk_f32_ordered");
    E->b_moe_w2_slots = gf_opt(E->mod_batch, "moe_w2_dedup_mma_slots");
    E->b_moe_red_slots9 = gf_opt(E->mod_batch, "moe_reduce_slots9_f32");
    E->has_det_sk = (E->b_gemm_w8_sk_part && E->b_gemm_w4_sk_part && E->b_reduce_sk_ord);
    E->has_det_moe = (E->b_moe_w2_slots && E->b_moe_red_slots9);
    E->b_hc_up_mix_mma = gf(E->mod_batch, "hc_up_mix_mma");
    E->b_moe_group = gf(E->mod_batch, "moe_group_experts");
    E->b_moe_w13 = gf(E->mod_batch, "moe_w13_dedup_mma");
    E->b_moe_w2 = gf_opt(E->mod_batch, "moe_w2_dedup_mma");
    if (!E->has_det_sk && (!E->b_gemm_w8_sk || !E->b_gemm_w4_sk)) {
        fprintf(stderr, "q4s_create: batch cubin missing both deterministic and legacy split-K GEMMs\n");
        q4s_destroy(E); return nullptr;
    }
    if (!E->has_det_moe && !E->b_moe_w2) {
        fprintf(stderr, "q4s_create: batch cubin missing both moe_w2_dedup_mma_slots and moe_w2_dedup_mma\n");
        q4s_destroy(E); return nullptr;
    }
    E->b_lm_prep = gf(E->mod_batch, "lm_head_prep_batch");
    E->b_lm_screen = gf(E->mod_batch, "lm_head_screen_mma");
    E->b_lm_tau = gf(E->mod_batch, "lm_head_rescore_tau_b");
    E->b_lm_scan = gf(E->mod_batch, "lm_head_rescore_scan_b");
    E->b_lm_exact = gf(E->mod_batch, "lm_head_refine_mma");
    E->b_embed = gf(E->mod_batch, "embed_nvfp4_batch");
    E->b_ple_lookup = gf(E->mod_batch, "ple_ngram_lookup_batch");
    E->b_ple_gate_conv = gf(E->mod_batch, "ple_gate_conv_batch");
    E->b_hc_cn = gf(E->mod_batch, "hc_combine_norm_batch");
    E->b_hc_dn_act = gf(E->mod_batch, "hc_down_act_batch");
    E->b_hc_up_mix = gf(E->mod_batch, "hc_up_mix_batch");
    E->b_router_gemv = gf(E->mod_batch, "router_gemv_bf16_batch");
    E->b_router_topk = gf(E->mod_batch, "router_topk8_batch");
    E->b_silu_mul = gf(E->mod_batch, "silu_mul_f32_to_f16");
    E->b_scale_rows = gf(E->mod_batch, "scale_rows_f32");
    E->b_gdn_pre = gf(E->mod_batch, "gdn_pre_batch");
    E->b_gdn_conv_commit = gf(E->mod_batch, "gdn_conv_commit");
    E->b_gdn_recur_multi = gf(E->mod_batch, "gdn_delta_recur_multi_bf16");
    E->b_gdn_recur_multi_f32 = gf_opt(E->mod_batch, "gdn_delta_recur_multi_f32");
    if (!E->b_gdn_recur_multi_f32) E->b_gdn_recur_multi_f32 = gf_opt(E->mod_batch, "gdn_delta_recur_multi_fp32");
    E->b_gdn_gnorm = gf(E->mod_batch, "gdn_gnorm_batch");
    E->b_qsa_pre = gf(E->mod_batch, "qsa_norm_rope_kv_batch");
    E->b_qsa_attn = gf(E->mod_batch, "qsa_flash_causal_batch");
    E->t_df_sel_proj = gf_opt(E->mod_batch, "df_sel_proj_hp");
    E->t_df_lattice = gf_opt(E->mod_batch, "df_lattice_build_m16");
    E->t_ple_lookup = gf_opt(E->mod_batch, "ple_ngram_lookup_tree");
    E->t_ple_gate_conv = gf_opt(E->mod_batch, "ple_gate_conv_tree");
    E->t_gdn_pre = gf_opt(E->mod_batch, "gdn_pre_tree");
    E->t_gdn_conv_commit = gf_opt(E->mod_batch, "gdn_conv_commit_path");
    E->t_gdn_recur_bf16 = gf_opt(E->mod_batch, "gdn_delta_recur_tree_bf16");
    E->t_gdn_recur_f32 = gf_opt(E->mod_batch, "gdn_delta_recur_tree_f32");
    E->t_gdn_recur2_bf16 = gf_opt(E->mod_batch, "gdn_delta_recur_tree2_bf16");
    E->t_gdn_recur2_f32 = gf_opt(E->mod_batch, "gdn_delta_recur_tree2_f32");
    E->t_gdn_recur_cm_bf16 = gf_opt(E->mod_batch, "gdn_delta_recur_commit_bf16");
    E->t_gdn_recur_cm_f32 = gf_opt(E->mod_batch, "gdn_delta_recur_commit_f32");
    E->t_qsa_pre = gf_opt(E->mod_batch, "qsa_norm_rope_kv_tree");
    E->t_qsa_attn = gf_opt(E->mod_batch, "qsa_flash_causal_tree");
    E->t_qsa_kv_compact = gf_opt(E->mod_batch, "qsa_kv_compact_path");
    E->has_tree_spec = (E->t_df_sel_proj && E->t_df_lattice && E->t_ple_lookup && E->t_ple_gate_conv &&
                        E->t_gdn_pre && E->t_gdn_conv_commit && E->t_gdn_recur_bf16 && E->t_gdn_recur_f32 &&
                        E->t_qsa_pre && E->t_qsa_attn && E->t_qsa_kv_compact && E->u_compact_rows_16b);
    E->o9_gdn_commit_bf16 = gf_opt(E->mod_batch, "gdn_tree_commit_all30_bf16");
    E->o9_gdn_commit_f32 = gf_opt(E->mod_batch, "gdn_tree_commit_all30_f32");
    E->o9_gdn_rg2_bf16 = gf_opt(E->mod_batch, "gdn_delta_recur_gnorm_tree2_bf16");
    E->o9_gdn_rg2_f32 = gf_opt(E->mod_batch, "gdn_delta_recur_gnorm_tree2_f32");
    E->o9_gdn_rg_bf16 = gf_opt(E->mod_batch, "gdn_delta_recur_gnorm_tree_bf16");
    E->o9_gdn_rg_f32 = gf_opt(E->mod_batch, "gdn_delta_recur_gnorm_tree_f32");
    E->o9_router_fused = gf_opt(E->mod_batch, "router_gemv_topk_group_m16");
    E->o9_hc_cn_dn = gf_opt(E->mod_batch, "hc_cn_down_fused_m16");
    E->o9_hc_all = gf_opt(E->mod_batch, "hc_cn_down_up_fused_m16");
    E->o9_w4_sk_fused = gf_opt(E->mod_batch, "gemm_w4_mma_sk_det_fused");
    E->o9_w4_cs = gf_opt(E->mod_batch, "gemm_w4_mma_cs_m16");
    E->o9_w8_cs = gf_opt(E->mod_batch, "gemm_w8_mma_cs_m16");
    E->o9_hc_up_wave_w4 = gf_opt(E->mod_batch, "hc_up_mix_mma_wave_w4");
    E->o9_moe_w13_f16 = gf_opt(E->mod_batch, "moe_w13_dedup_mma_f16_cs");
    E->o9_moe_w2_f16 = gf_opt(E->mod_batch, "moe_w2_dedup_mma_slots_f16_cs");
    E->o9_pack_short = gf_opt(E->mod_batch, "pack_lm_shortlist_from_hi4");
    E->o9_df_lm_short = gf_opt(E->mod_batch, "df_lm_screen_m7_shortlist_topk16");
    E->o9_pack_hi2 = gf_opt(E->mod_batch, "pack_lm_hi2_mid2_from_hi4");
    E->o9_lm_seed = gf_opt(E->mod_batch, "lm_head_seed_exact_m16");
    E->o9_lm_hi2_scan = gf_opt(E->mod_batch, "lm_head_hi2_screen_scan_m16");
    E->o9_lm_hi2_ref = gf_opt(E->mod_batch, "lm_head_hi2_refine_list");
    E->o9_lm_hi2_fb = gf_opt(E->mod_batch, "lm_head_hi2_fallback_cond_m16");
    E->o9_df_lattice_cal = gf_opt(E->mod_batch, "df_lattice_build_m16_cal");
    {
        int coop = 0, sms = 0;
        if (cuDeviceGetAttribute(&coop, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, E->dev) == CUDA_SUCCESS && coop &&
            cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, E->dev) == CUDA_SUCCESS && sms > 0) {
            int bpm = 0;
            if (E->o9_hc_all && cuOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, E->o9_hc_all, 128, 0) == CUDA_SUCCESS) {
                E->can_coop_hc_all = ((int64_t)bpm * sms >= 82);
            }
            if (E->o9_hc_cn_dn && cuOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, E->o9_hc_cn_dn, 128, 0) == CUDA_SUCCESS) {
                E->can_coop_hc_dn = ((int64_t)bpm * sms >= 72);
            }
        }
    }
    E->b_mtp_pre_norm = gf(E->mod_batch, "mtp_pre_fc_norm_batch");
    E->b_mtp_combine = gf(E->mod_batch, "mtp_combine_x4_batch");
    auto apply_bf = [&](int mask) {
        auto opt = [&](const char* n) -> CUfunction {
            CUfunction f = nullptr;
            return (cuModuleGetFunction(&f, E->mod_batch, n) == CUDA_SUCCESS) ? f : nullptr;
        };
        E->b_gemm_w8 = ((mask & 0x001) && opt("gemm_w8_mma_db")) ? opt("gemm_w8_mma_db") : gf(E->mod_batch, "gemm_w8_mma");
        E->b_gemm_w4 = ((mask & 0x002) && opt("gemm_w4_mma_db")) ? opt("gemm_w4_mma_db") : gf(E->mod_batch, "gemm_w4_mma");
        E->b_gemm_w8_sk_part = ((mask & 0x004) && opt("gemm_w8_mma_sk_part_db")) ? opt("gemm_w8_mma_sk_part_db") : opt("gemm_w8_mma_sk_part");
        E->b_gemm_w4_sk_part = ((mask & 0x008) && opt("gemm_w4_mma_sk_part_db")) ? opt("gemm_w4_mma_sk_part_db") : opt("gemm_w4_mma_sk_part");
        E->b_moe_w13 = ((mask & 0x10000) && opt("moe_w13_dedup_mma_cs")) ? opt("moe_w13_dedup_mma_cs")
                     : (((mask & 0x010) && opt("moe_w13_dedup_mma_fast")) ? opt("moe_w13_dedup_mma_fast") : gf(E->mod_batch, "moe_w13_dedup_mma"));
        E->b_moe_w2_slots = ((mask & 0x20000) && opt("moe_w2_dedup_mma_slots_cs")) ? opt("moe_w2_dedup_mma_slots_cs")
                          : (((mask & 0x020) && opt("moe_w2_dedup_mma_slots_fast")) ? opt("moe_w2_dedup_mma_slots_fast") : opt("moe_w2_dedup_mma_slots"));
        if ((mask & 0x040) && opt("gdn_delta_recur_multi_fast_bf16")) E->b_gdn_recur_multi = opt("gdn_delta_recur_multi_fast_bf16");
        else E->b_gdn_recur_multi = gf(E->mod_batch, "gdn_delta_recur_multi_bf16");
        if ((mask & 0x040) && opt("gdn_delta_recur_multi_fast_f32")) E->b_gdn_recur_multi_f32 = opt("gdn_delta_recur_multi_fast_f32");
        else {
            E->b_gdn_recur_multi_f32 = opt("gdn_delta_recur_multi_f32");
            if (!E->b_gdn_recur_multi_f32) E->b_gdn_recur_multi_f32 = opt("gdn_delta_recur_multi_fp32");
        }
        E->b_hc_up_sk = (mask & 0x080) ? opt("hc_up_mix_mma_sk") : nullptr;
        E->b_hc_cn_fused = (mask & 0x100) ? opt("hc_combine_norm_fused_batch") : nullptr;
        E->b_router_m16 = (mask & 0x200) ? opt("router_gemv_bf16_m16") : nullptr;
        E->b_router_tk_grp = (mask & 0x400) ? opt("router_topk8_and_group_m16") : nullptr;
        E->b_lm_screen_m8 = (mask & 0x800) ? opt("lm_head_screen_mma_m8_fast") : nullptr;
        E->b_lm_prep_list = (mask & 0x1000) ? opt("lm_head_prep_list_batch") : nullptr;
        E->b_lm_scan_list = (mask & 0x1000) ? opt("lm_head_rescore_scan_list_b") : nullptr;
        E->b_lm_refine_list = (mask & 0x1000) ? opt("lm_head_refine_list_b") : nullptr;
        E->b_lm_refine_cond = (mask & 0x1000) ? opt("lm_head_refine_mma_cond") : nullptr;
        E->b_gemm_w8_sk_fused = (mask & 0x2000) ? opt("gemm_w8_mma_sk_det_fused") : nullptr;
        E->b_hc_up_wave = (mask & 0x4000) ? opt("hc_up_mix_mma_wave") : nullptr;
        E->b_lm_screen_m16 = (mask & 0x8000) ? opt("lm_head_screen_mma_m16_fast") : nullptr;
    };
    if (E->batch_fast_mask) apply_bf(E->batch_fast_mask);

    std::string bp(batch_cubin);
    size_t sl = bp.find_last_of('/');
    std::string cubin_dir = (sl == std::string::npos ? "" : bp.substr(0, sl + 1));

    // Load optional DFlash2 cubin
    {
        std::string df_path = cubin_dir + "kernels_dflash_sm86.cubin";
        if (access(df_path.c_str(), R_OK) == 0) {
            CU_CHECK(cuModuleLoad(&E->mod_df, df_path.c_str()));
            E->df_tap_copy = gf(E->mod_df, "df_tap_copy");
            E->df_embed = gf(E->mod_df, "df_embed_nvfp4");
            E->df_rmsnorm = gf(E->mod_df, "df_rmsnorm_f32_to_f16");
            E->df_conv_prep = gf(E->mod_df, "df_conv_prep_f16");
            E->df_conv_fin_res_norm = gf(E->mod_df, "df_conv_fin_res_norm");
            E->df_ctx_kv_nr = gf(E->mod_df, "df_ctx_kv_norm_rope");
            E->df_qkv_nr_blk = gf(E->mod_df, "df_qkv_norm_rope_block");
            E->df_gqa_attn = gf(E->mod_df, "df_gqa_attn");
            E->df_topk16_s1 = gf(E->mod_df, "df_topk16_stage1");
            E->df_topk16_s2 = gf(E->mod_df, "df_topk16_stage2");
            E->df_rescore_topk16 = gf_opt(E->mod_df, "df_rescore_topk16_exact");
            E->df_cand_sel = gf(E->mod_df, "df_candidate_select");
            E->b_qsa_attn_gqa8 = gf_opt(E->mod_df, "qsa_flash_gqa8_batch");
            E->b_qsa_attn_mma = gf_opt(E->mod_df, "qsa_flash_mma");
            E->b_router_v2 = gf_opt(E->mod_df, "router_gemv_bf16_v2");
            E->df_gqa_attn_part = gf_opt(E->mod_df, "df_gqa_attn_mma_part");
            E->df_gqa_attn_red = gf_opt(E->mod_df, "df_gqa_attn_mma_reduce");
            E->df_ctx_kv_nr_ptr = gf_opt(E->mod_df, "df_ctx_kv_norm_rope_ptr");
            E->fn_qsa_idx_prep_ptr = gf_opt(E->mod_df, "qsa_idx_prepare_compress_ptr");
            E->df_conv_prep_fast = gf_opt(E->mod_df, "df_conv_prep_f16_fast");
            E->df_conv_fin_fast = gf_opt(E->mod_df, "df_conv_fin_res_norm_fast");
            E->df_lm_screen_topk = gf_opt(E->mod_df, "df_lm_screen_m7_topk16");
            E->df_topk_merge_any = gf_opt(E->mod_df, "df_topk16_merge_any");
            E->df_rescore_from_vals = gf_opt(E->mod_df, "df_rescore_topk16_from_vals");
            E->df_requant_w4 = gf_opt(E->mod_df, "df_requant_w8_to_w4_g32");
        }
    }

    // Load kernels_prefill_sm86.cubin alongside batch_cubin (optional unless AASM_REQUIRE_PREFILL=1)
    {
        bool req_pf = read_env_int("AASM_REQUIRE_PREFILL", 0) != 0;
        const char* env_pf = getenv("AASM_PREFILL_CUBIN");
        std::string pf_path = (env_pf && env_pf[0]) ? std::string(env_pf) : (cubin_dir + "kernels_prefill_sm86.cubin");
        if (access(pf_path.c_str(), R_OK) == 0) {
            CUresult mr = cuModuleLoad(&E->mod_prefill, pf_path.c_str());
            if (mr != CUDA_SUCCESS) {
                const char* s = nullptr; cuGetErrorString(mr, &s);
                fprintf(stderr, "q4s_create: failed to load %s: %s\n", pf_path.c_str(), s ? s : "?");
                E->mod_prefill = nullptr;
                if (req_pf) { q4s_destroy(E); return nullptr; }
            } else {
                bool all_ok = true;
                auto load_req = [&](CUfunction& dst, const char* name) {
                    dst = gf_opt(E->mod_prefill, name);
                    if (!dst) {
                        fprintf(stderr, "Warning: prefill cubin missing symbol %s\n", name);
                        all_ok = false;
                    }
                };
                load_req(E->fn_pf_pow2_shift, "pf_row_pow2_shift_f16");
                load_req(E->fn_pf_gemm_w8[0], "pf_gemm_w8_f16");
                load_req(E->fn_pf_gemm_w8[1], "pf_gemm_w8_f32");
                load_req(E->fn_pf_gemm_w4[0], "pf_gemm_w4_f16");
                load_req(E->fn_pf_gemm_w4[1], "pf_gemm_w4_f32");
                load_req(E->fn_pf_hc_down[0], "pf_hc_down_silu_f16");
                load_req(E->fn_pf_hc_down[1], "pf_hc_down_silu_f32");
                load_req(E->fn_pf_hc_up[0], "pf_hc_up_mix_f16");
                load_req(E->fn_pf_hc_up[1], "pf_hc_up_mix_f32");
                load_req(E->fn_pf_moe_hist, "pf_moe_group_hist");
                load_req(E->fn_pf_moe_scan_scatter, "pf_moe_group_scan_scatter");
                load_req(E->fn_pf_moe_w13_64[0], "pf_moe_w13_bm64_f16");
                load_req(E->fn_pf_moe_w13_64[1], "pf_moe_w13_bm64_f32");
                load_req(E->fn_pf_moe_w13_32[0], "pf_moe_w13_bm32_f16");
                load_req(E->fn_pf_moe_w13_32[1], "pf_moe_w13_bm32_f32");
                load_req(E->fn_pf_moe_w13_16[0], "pf_moe_w13_bm16_f16");
                load_req(E->fn_pf_moe_w13_16[1], "pf_moe_w13_bm16_f32");
                load_req(E->fn_pf_moe_w2_64[0], "pf_moe_w2_bm64_f16");
                load_req(E->fn_pf_moe_w2_64[1], "pf_moe_w2_bm64_f32");
                load_req(E->fn_pf_moe_w2_32[0], "pf_moe_w2_bm32_f16");
                load_req(E->fn_pf_moe_w2_32[1], "pf_moe_w2_bm32_f32");
                load_req(E->fn_pf_moe_w2_16[0], "pf_moe_w2_bm16_f16");
                load_req(E->fn_pf_moe_w2_16[1], "pf_moe_w2_bm16_f32");
                load_req(E->fn_pf_moe_reduce_hc_cn, "pf_moe_reduce_top8_hc_cn");
                load_req(E->fn_pf_gdn_pre, "pf_gdn_conv_gate_pre");
                load_req(E->fn_pf_gdn_wy, "pf_gdn_wy_intra_c64");
                load_req(E->fn_pf_gdn_carry, "pf_gdn_carry_out_c64");
                load_req(E->fn_pf_qsa_fa2, "pf_qsa_fa2");
                E->fn_pf_ple_gate_conv = gf_opt(E->mod_prefill, "pf_ple_gate_conv_add");
                E->fn_pf_ple_gate_norm = gf_opt(E->mod_prefill, "pf_ple_gate_norm");
                E->fn_pf_ple_conv_par = gf_opt(E->mod_prefill, "pf_ple_conv_add_par");
                E->fn_pf_router_gemm = gf_opt(E->mod_prefill, "pf_router_gemm_bf16");
                E->fn_pf_qsa_fa2_sparse = gf_opt(E->mod_prefill, "pf_qsa_fa2_sparse");
                E->fn_pf_qsa_norm_rope = gf_opt(E->mod_prefill, "pf_qsa_norm_rope_kv");
                E->fn_pf_f32_to_f16 = gf_opt(E->mod_prefill, "pf_f32_to_f16");
                E->fn_qsa_idx_prep = gf_opt(E->mod_prefill, "qsa_idx_prepare_compress");
                E->fn_qsa_idx_topk = gf_opt(E->mod_prefill, "qsa_idx_topk512");
                E->fn_qsa_idx_topk_fast = gf_opt(E->mod_prefill, "qsa_idx_topk512_fast");
                bool gdn_multi_from_pf = false;
                if (!E->b_gdn_recur_multi_f32) {
                    E->b_gdn_recur_multi_f32 = gf_opt(E->mod_prefill, "pf_gdn_recur_fp32_ref");
                    gdn_multi_from_pf = (E->b_gdn_recur_multi_f32 != nullptr);
                }

                if (all_ok) {
                    for (int p = 0; p < 2; ++p) {
                        all_ok &= configure_kernel_smem(E->fn_pf_gemm_w8[p], "pf_gemm_w8", 16384u, E->sm_pf_w8[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_gemm_w4[p], "pf_gemm_w4", 32768u, E->sm_pf_w4[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_hc_down[p], "pf_hc_down_silu", 8192u, E->sm_pf_hc_dn[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_hc_up[p], "pf_hc_up_mix", 16384u, E->sm_pf_hc_up[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_moe_w13_64[p], "pf_moe_w13_bm64", 34816u, E->sm_pf_w13_64[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_moe_w13_32[p], "pf_moe_w13_bm32", 18432u, E->sm_pf_w13_32[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_moe_w13_16[p], "pf_moe_w13_bm16", 10240u, E->sm_pf_w13_16[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_moe_w2_64[p], "pf_moe_w2_bm64", 34816u, E->sm_pf_w2_64[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_moe_w2_32[p], "pf_moe_w2_bm32", 18432u, E->sm_pf_w2_32[p]);
                        all_ok &= configure_kernel_smem(E->fn_pf_moe_w2_16[p], "pf_moe_w2_bm16", 10240u, E->sm_pf_w2_16[p]);
                    }
                    all_ok &= configure_kernel_smem(E->fn_pf_gdn_wy, "pf_gdn_wy_intra_c64", 45056u, E->sm_pf_gdn_wy);
                    all_ok &= configure_kernel_smem(E->fn_pf_gdn_carry, "pf_gdn_carry_out_c64", 24576u, E->sm_pf_gdn_carry);
                    all_ok &= configure_kernel_smem(E->fn_pf_qsa_fa2, "pf_qsa_fa2", 73728u, E->sm_pf_qsa_fa2);
                    if (E->fn_pf_qsa_fa2_sparse &&
                        !configure_kernel_smem(E->fn_pf_qsa_fa2_sparse, "pf_qsa_fa2_sparse", 95232u, E->sm_pf_qsa_fa2_sparse)) {
                        E->fn_pf_qsa_fa2_sparse = nullptr;
                        E->sm_pf_qsa_fa2_sparse = 0u;
                    }
                }
                E->prefill_ready = all_ok;
                if (!all_ok) {
                    E->fn_pf_pow2_shift = nullptr;
                    for (int p = 0; p < 2; ++p) {
                        E->fn_pf_gemm_w8[p] = nullptr; E->sm_pf_w8[p] = 0u;
                        E->fn_pf_gemm_w4[p] = nullptr; E->sm_pf_w4[p] = 0u;
                        E->fn_pf_hc_down[p] = nullptr; E->sm_pf_hc_dn[p] = 0u;
                        E->fn_pf_hc_up[p] = nullptr; E->sm_pf_hc_up[p] = 0u;
                        E->fn_pf_moe_w13_64[p] = nullptr; E->sm_pf_w13_64[p] = 0u;
                        E->fn_pf_moe_w13_32[p] = nullptr; E->sm_pf_w13_32[p] = 0u;
                        E->fn_pf_moe_w13_16[p] = nullptr; E->sm_pf_w13_16[p] = 0u;
                        E->fn_pf_moe_w2_64[p] = nullptr; E->sm_pf_w2_64[p] = 0u;
                        E->fn_pf_moe_w2_32[p] = nullptr; E->sm_pf_w2_32[p] = 0u;
                        E->fn_pf_moe_w2_16[p] = nullptr; E->sm_pf_w2_16[p] = 0u;
                    }
                    E->fn_pf_moe_hist = nullptr;
                    E->fn_pf_moe_scan_scatter = nullptr;
                    E->fn_pf_moe_reduce_hc_cn = nullptr;
                    E->fn_pf_ple_gate_conv = nullptr;
                    E->fn_pf_ple_gate_norm = nullptr;
                    E->fn_pf_ple_conv_par = nullptr;
                    E->fn_pf_router_gemm = nullptr;
                    E->fn_pf_gdn_pre = nullptr;
                    E->fn_pf_gdn_wy = nullptr;
                    E->fn_pf_gdn_carry = nullptr;
                    E->fn_pf_qsa_fa2 = nullptr;
                    E->fn_pf_qsa_fa2_sparse = nullptr;
                    E->fn_pf_qsa_norm_rope = nullptr;
                    E->fn_pf_f32_to_f16 = nullptr;
                    E->fn_qsa_idx_prep = nullptr;
                    E->fn_qsa_idx_topk = nullptr;
                    E->fn_qsa_idx_topk_fast = nullptr;
                    E->sm_pf_gdn_wy = 0u;
                    E->sm_pf_gdn_carry = 0u;
                    E->sm_pf_qsa_fa2 = 0u;
                    E->sm_pf_qsa_fa2_sparse = 0u;
                    if (gdn_multi_from_pf) E->b_gdn_recur_multi_f32 = nullptr;
                    if (E->mod_prefill) {
                        cuModuleUnload(E->mod_prefill);
                        E->mod_prefill = nullptr;
                    }
                    if (req_pf) {
                        fprintf(stderr, "q4s_create: AASM_REQUIRE_PREFILL=1 but prefill cubin incomplete\n");
                        q4s_destroy(E); return nullptr;
                    }
                }
            }
        } else if (req_pf) {
            fprintf(stderr, "q4s_create: AASM_REQUIRE_PREFILL=1 but %s not found\n", pf_path.c_str());
            q4s_destroy(E); return nullptr;
        } else {
            fprintf(stderr, "Note: %s not found; using deterministic verify path (MAX_M=%d) for prefill\n",
                    pf_path.c_str(), MAX_M);
        }
    }

    // Resolve FP32 GDN state capability
    if (want_gdn_fp32 && !E->fn_gdn_recur_f32) {
        fprintf(stderr, "Warning: AASM_GDN_FP32=1 requested but gdn_delta_recur_f32_m1 missing; using BF16 GDN state\n");
        want_gdn_fp32 = 0;
    }
    E->gdn_state_alloc_fp32 = (E->fn_gdn_recur_f32 != nullptr);
    E->use_fp32_gdn_state = want_gdn_fp32;

    // Validate DFlash2 tensor names & spans before uploading the 21.3 GB arena
    if (E->mod_df && mp_off.count("df.fc_w")) {
        bool df_ok =
            check_w8("df.fc", 2048ULL, 10240ULL) &&
            check_t("df.hidden_norm", 2048ULL * 2ULL, true) &&
            check_t("df.norm", 2048ULL * 2ULL, true) &&
            check_t("df.sel_proj", 256ULL * 2048ULL * 2ULL, true) &&
            check_t("df.sel_pred", V * 256ULL * 2ULL, true) &&
            check_t("df.sel_succ", V * 256ULL * 2ULL, true);
        for (int dl = 0; dl < 5; ++dl) {
            std::string dp = "df.L" + std::to_string(dl);
            df_ok &= check_t(dp + ".in_norm", 2048ULL * 2ULL, true);
            df_ok &= check_t(dp + ".post_norm", 2048ULL * 2ULL, true);
            df_ok &= check_t(dp + ".q_norm", 128ULL * 2ULL, true);
            df_ok &= check_t(dp + ".k_norm", 128ULL * 2ULL, true);
            df_ok &= check_t(dp + ".attn_conv_base", 4ULL * 2048ULL * 2ULL, true);
            df_ok &= check_w8(dp + ".attn_conv", 512ULL, 2048ULL);
            df_ok &= check_t(dp + ".mlp_conv_base", 4ULL * 2048ULL * 2ULL, true);
            df_ok &= check_w8(dp + ".mlp_conv", 512ULL, 2048ULL);
            df_ok &= check_w8(dp + ".qkv", 2560ULL, 2048ULL);
            df_ok &= check_w8(dp + ".o", 2048ULL, 2048ULL);
            df_ok &= check_w8(dp + ".gu", 12288ULL, 2048ULL);
            df_ok &= check_w8(dp + ".d", 2048ULL, 6144ULL);
        }
        if (!df_ok) { q4s_destroy(E); return nullptr; }
    }

    if (cuMemAlloc(&E->d_arena, arena_bytes) != CUDA_SUCCESS) {
        fprintf(stderr, "q4s_create: cuMemAlloc(%llu) for arena failed\n", (unsigned long long)arena_bytes);
        q4s_destroy(E); return nullptr;
    }
    if (!load_file_to_gpu(arena_bin, E->d_arena, arena_bytes)) {
        q4s_destroy(E); return nullptr;
    }

    std::unordered_map<std::string, CUdeviceptr> mp;
    mp.reserve((size_t)num_tensors * 2);
    for (int i = 0; i < num_tensors; ++i) {
        mp[tensor_names[i]] = E->d_arena + tensor_offsets[i];
    }
    bool missing_tensor = false;
    auto P = [&](const std::string& k) -> CUdeviceptr {
        auto it = mp.find(k);
        if (it == mp.end()) {
            fprintf(stderr, "q4s_create: missing required tensor %s\n", k.c_str());
            missing_tensor = true;
            return 0;
        }
        return it->second;
    };

    // Read exact 4-byte FP32 ple.scale from GPU arena if present
    if (mp.count("ple.scale")) {
        if (mp_off["ple.scale"] + sizeof(float) > arena_bytes) {
            fprintf(stderr, "q4s_create: ple.scale exceeds arena bounds\n");
            q4s_destroy(E); return nullptr;
        }
        float arena_scale = 0.0f;
        CU_CHECK(cuMemcpyDtoH(&arena_scale, mp["ple.scale"], sizeof(float)));
        if (ple_scale != 0.0f && fabsf(ple_scale - arena_scale) > 1e-4f) {
            fprintf(stderr, "Warning: caller ple_scale=%.9f differs from arena ple.scale=%.9f; using arena value\n",
                    (double)ple_scale, (double)arena_scale);
        }
        E->ple_scale = arena_scale;
    } else {
        fprintf(stderr, "Warning: arena missing ple.scale; using caller ple_scale=%.9f\n", (double)ple_scale);
        E->ple_scale = ple_scale;
    }

    E->d_embed_w = P("embed.w"); E->d_embed_s = P("embed.s"); E->d_embed_s2 = P("embed.s2");
    E->d_lm_hi4 = P("lm_head.hi4"); E->d_lm_lo4 = P("lm_head.lo4"); E->d_lm_s = P("lm_head.s"); E->d_lm_rl2 = P("lm_head.rl2");
    E->d_fhc_norm = P("final_hc.norm"); E->d_fhc_dw = P("final_hc.down_w"); E->d_fhc_ds = P("final_hc.down_s");
    E->d_fhc_uw = P("final_hc.up_w"); E->d_fhc_us = P("final_hc.up_s");
    E->d_ple_kv_w = P("ple.kv_w"); E->d_ple_kv_s = P("ple.kv_s");
    E->d_ple_nk = P("ple.norm_key"); E->d_ple_nq = P("ple.norm_query"); E->d_ple_nc = P("ple.norm_conv");
    E->d_ple_conv1d = P("ple.conv1d"); E->d_ple_mult = P("ple.mult"); E->d_ple_offs = P("ple.offs"); E->d_ple_sizes = P("ple.sizes");

    int gi = 0, qi = 0;
    bool all_idx_present = true;
    bool need_s2_pair_copy = false;
    for (int l = 0; l < 40; ++l) {
        std::string op = "L" + std::to_string(l);
        LayerPtrs& L = E->layers[l]; L.is_gdn = (l % 4 != 3);
        L.ahc_norm = P(op+".attn_hc.norm"); L.ahc_dw = P(op+".attn_hc.down_w"); L.ahc_ds = P(op+".attn_hc.down_s");
        L.ahc_uw = P(op+".attn_hc.up_w"); L.ahc_us = P(op+".attn_hc.up_s");
        L.mhc_norm = P(op+".mlp_hc.norm"); L.mhc_dw = P(op+".mlp_hc.down_w"); L.mhc_ds = P(op+".mlp_hc.down_s");
        L.mhc_uw = P(op+".mlp_hc.up_w"); L.mhc_us = P(op+".mlp_hc.up_s");
        if (L.is_gdn) {
            L.gdn_idx = gi++; L.qsa_idx = -1;
            L.gdn_qkvz_w = P(op+".gdn.qkvz_w"); L.gdn_qkvz_s = P(op+".gdn.qkvz_s");
            L.gdn_out_w = P(op+".gdn.out_w"); L.gdn_out_s = P(op+".gdn.out_s");
            L.gdn_ab_w = P(op+".gdn.ab_w"); L.gdn_conv1d = P(op+".gdn.conv1d");
            L.gdn_A_log = P(op+".gdn.A_log"); L.gdn_dt_bias = P(op+".gdn.dt_bias"); L.gdn_norm = P(op+".gdn.norm");
        } else {
            L.qsa_idx = qi++; L.gdn_idx = -1;
            L.qsa_qkv_w = P(op+".qsa.qkv_w"); L.qsa_qkv_s = P(op+".qsa.qkv_s");
            L.qsa_o_w = P(op+".qsa.o_w"); L.qsa_o_s = P(op+".qsa.o_s");
            L.qsa_qn = P(op+".qsa.q_norm"); L.qsa_kn = P(op+".qsa.k_norm");
            if (mp.count(op+".qsa.idx_w") && mp.count(op+".qsa.idx_s") &&
                mp.count(op+".qsa.idx_qn") && mp.count(op+".qsa.idx_kn")) {
                L.qsa_idx_w = mp[op+".qsa.idx_w"];
                L.qsa_idx_s = mp[op+".qsa.idx_s"];
                L.qsa_idx_qn = mp[op+".qsa.idx_qn"];
                L.qsa_idx_kn = mp[op+".qsa.idx_kn"];
            } else {
                all_idx_present = false;
            }
        }
        L.router_w = P(op+".moe.router_w"); L.sh_gate_w = P(op+".moe.sh_gate_w");
        L.sh_gu_w = P(op+".moe.sh_gu_w"); L.sh_gu_s = P(op+".moe.sh_gu_s");
        L.sh_d_w = P(op+".moe.sh_d_w"); L.sh_d_s = P(op+".moe.sh_d_s");
        L.w13_w = P(op+".moe.w13_w"); L.w13_s = P(op+".moe.w13_s");
        L.w13_s2g = P(op+".moe.w13_s2g"); L.w13_s2u = P(op+".moe.w13_s2u");
        if (L.w13_s2u != L.w13_s2g + 1024ULL) need_s2_pair_copy = true;
        L.w13_s2_pair = L.w13_s2g;
        L.w2_w = P(op+".moe.w2_w"); L.w2_s = P(op+".moe.w2_s"); L.w2_s2 = P(op+".moe.w2_s2");
    }
    E->has_qsa_idx = all_idx_present;
    if (!all_idx_present) {
        fprintf(stderr, "Warning: arena missing some L{l}.qsa.idx_* tensors; sparse QSA disabled\n");
    }

    MtpPtrs& M = E->mtp;
    M.pre_norm_emb = P("mtp.pre_fc_norm_emb"); M.pre_norm_hid = P("mtp.pre_fc_norm_hid");
    M.fc_emb_w = P("mtp.fc_emb_w"); M.fc_emb_s = P("mtp.fc_emb_s"); M.fc_hid_w = P("mtp.fc_hid_w"); M.fc_hid_s = P("mtp.fc_hid_s");
    M.ahc_norm = P("mtp.attn_hc.norm"); M.ahc_dw = P("mtp.attn_hc.down_w"); M.ahc_ds = P("mtp.attn_hc.down_s"); M.ahc_uw = P("mtp.attn_hc.up_w"); M.ahc_us = P("mtp.attn_hc.up_s");
    M.mhc_norm = P("mtp.mlp_hc.norm"); M.mhc_dw = P("mtp.mlp_hc.down_w"); M.mhc_ds = P("mtp.mlp_hc.down_s"); M.mhc_uw = P("mtp.mlp_hc.up_w"); M.mhc_us = P("mtp.mlp_hc.up_s");
    M.fhc_norm = P("mtp.final_hc.norm"); M.fhc_dw = P("mtp.final_hc.down_w"); M.fhc_ds = P("mtp.final_hc.down_s"); M.fhc_uw = P("mtp.final_hc.up_w"); M.fhc_us = P("mtp.final_hc.up_s");
    M.qsa_qkv_w = P("mtp.qsa.qkv_w"); M.qsa_qkv_s = P("mtp.qsa.qkv_s"); M.qsa_o_w = P("mtp.qsa.o_w"); M.qsa_o_s = P("mtp.qsa.o_s");
    M.qsa_qn = P("mtp.qsa.q_norm"); M.qsa_kn = P("mtp.qsa.k_norm");
    M.router_w = P("mtp.moe.router_w"); M.sh_gate_w = P("mtp.moe.sh_gate_w");
    M.sh_gu_w = P("mtp.moe.sh_gu_w"); M.sh_gu_s = P("mtp.moe.sh_gu_s"); M.sh_d_w = P("mtp.moe.sh_d_w"); M.sh_d_s = P("mtp.moe.sh_d_s");
    M.w13_w = P("mtp.moe.w13_w"); M.w13_s = P("mtp.moe.w13_s"); M.w13_s2g = P("mtp.moe.w13_s2g"); M.w13_s2u = P("mtp.moe.w13_s2u");
    if (M.w13_s2u != M.w13_s2g + 1024ULL) need_s2_pair_copy = true;
    M.w13_s2_pair = M.w13_s2g;
    M.w2_w = P("mtp.moe.w2_w"); M.w2_s = P("mtp.moe.w2_s"); M.w2_s2 = P("mtp.moe.w2_s2");

    if (E->mod_df && mp.count("df.fc_w")) {
        DFlashPtrs& D = E->df;
        D.loaded = true;
        D.fc_w = P("df.fc_w"); D.fc_s = P("df.fc_s");
        D.hidden_norm = P("df.hidden_norm"); D.norm = P("df.norm");
        D.sel_proj = P("df.sel_proj"); D.sel_pred = P("df.sel_pred"); D.sel_succ = P("df.sel_succ");
        for (int dl = 0; dl < 5; ++dl) {
            std::string dp = "df.L" + std::to_string(dl);
            DFlashLayerPtrs& DL = D.L[dl];
            DL.in_norm = P(dp+".in_norm"); DL.post_norm = P(dp+".post_norm");
            DL.q_norm = P(dp+".q_norm"); DL.k_norm = P(dp+".k_norm");
            DL.attn_conv_base = P(dp+".attn_conv_base"); DL.attn_conv_w = P(dp+".attn_conv_w"); DL.attn_conv_s = P(dp+".attn_conv_s");
            DL.mlp_conv_base = P(dp+".mlp_conv_base"); DL.mlp_conv_w = P(dp+".mlp_conv_w"); DL.mlp_conv_s = P(dp+".mlp_conv_s");
            DL.qkv_w = P(dp+".qkv_w"); DL.qkv_s = P(dp+".qkv_s");
            DL.o_w = P(dp+".o_w"); DL.o_s = P(dp+".o_s");
            DL.gu_w = P(dp+".gu_w"); DL.gu_s = P(dp+".gu_s");
            DL.d_w = P(dp+".d_w"); DL.d_s = P(dp+".d_s");
        }
    }
    if (missing_tensor) { q4s_destroy(E); return nullptr; }

    if (need_s2_pair_copy) {
        CU_CHECK(cuMemAlloc(&E->d_w13_s2_pair_buf, 41ULL * 2048ULL));
        for (int l = 0; l < 40; ++l) {
            CUdeviceptr dst = E->d_w13_s2_pair_buf + (uint64_t)l * 2048ULL;
            CU_CHECK(cuMemcpyDtoD(dst, E->layers[l].w13_s2g, 1024));
            CU_CHECK(cuMemcpyDtoD(dst + 1024ULL, E->layers[l].w13_s2u, 1024));
            E->layers[l].w13_s2_pair = dst;
        }
        CUdeviceptr mdst = E->d_w13_s2_pair_buf + 40ULL * 2048ULL;
        CU_CHECK(cuMemcpyDtoD(mdst, M.w13_s2g, 1024));
        CU_CHECK(cuMemcpyDtoD(mdst + 1024ULL, M.w13_s2u, 1024));
        M.w13_s2_pair = mdst;
    }

    // Load 20.5 GB PLE ngram table into UVA pinned host memory (validating shard offsets)
    {
        int fd = open(ple_safetensors, O_RDONLY);
        if (fd < 0) { perror("open ple"); q4s_destroy(E); return nullptr; }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { perror("fstat ple"); close(fd); q4s_destroy(E); return nullptr; }
        uint64_t fsz = (uint64_t)st.st_size;
        for (int s = 0; s < 128; ++s) {
            if (ple_shard_file_offsets[s] >= fsz) {
                fprintf(stderr, "q4s_create: PLE shard %d offset %llu >= file size %llu\n",
                        s, (unsigned long long)ple_shard_file_offsets[s], (unsigned long long)fsz);
                close(fd); q4s_destroy(E); return nullptr;
            }
        }
        if (cuMemHostAlloc(&E->h_ple, fsz, CU_MEMHOSTALLOC_DEVICEMAP) != CUDA_SUCCESS) {
            fprintf(stderr, "q4s_create: cuMemHostAlloc(%llu) for PLE failed\n", (unsigned long long)fsz);
            close(fd); q4s_destroy(E); return nullptr;
        }
        const int NT = 16;
        std::vector<std::thread> ths;
        std::atomic<bool> io_err{false};
        uint64_t per = (fsz + NT - 1) / NT;
        for (int t = 0; t < NT; ++t) {
            uint64_t s = (uint64_t)t * per, e = std::min(fsz, s + per);
            if (s >= e) break;
            ths.emplace_back([fd, base = (char*)E->h_ple, s, e, &io_err]() {
                uint64_t c = s;
                while (c < e && !io_err.load(std::memory_order_relaxed)) {
                    ssize_t r = pread(fd, base + c, std::min<size_t>((size_t)(e - c), 1ULL << 26), (off_t)c);
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        perror("pread ple");
                        io_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (r == 0) {
                        fprintf(stderr, "pread ple: unexpected EOF at %llu\n", (unsigned long long)c);
                        io_err.store(true, std::memory_order_relaxed);
                        return;
                    }
                    c += (uint64_t)r;
                }
            });
        }
        for (auto& th : ths) th.join();
        close(fd);
        if (io_err.load(std::memory_order_relaxed)) {
            q4s_destroy(E); return nullptr;
        }
        CUdeviceptr pbase = 0; CU_CHECK(cuMemHostGetDevicePointer(&pbase, E->h_ple, 0));
        uint64_t ptrs[128];
        for (int s = 0; s < 128; ++s) ptrs[s] = (uint64_t)pbase + ple_shard_file_offsets[s];
        CU_CHECK(cuMemAlloc(&E->d_ple_ptrs, 128 * 8));
        CU_CHECK(cuMemcpyHtoD(E->d_ple_ptrs, ptrs, 128 * 8));
    }

    // Allocate unified state + verify scratchpad (MAX_M = 128 kept fixed!)
    uint64_t cur = 0;
    auto A = [&](uint64_t n) { cur = align256(cur); uint64_t o = cur; cur += n; return o; };
    uint64_t gdn_st_sz = E->gdn_state_alloc_fp32 ? (32ULL * 128ULL * 128ULL * 4ULL) : (32ULL * 128ULL * 128ULL * 2ULL);
    uint64_t kv_sz = (uint64_t)max_seq * 2ULL * 256ULL * 2ULL;
    uint64_t o_gc[30], o_gce[30], o_gs[30], o_gse[30], o_sqkvz[30], o_sq[30], o_sk[30], o_sv[30], o_sdec[30], o_sbet[30];
    for (int i = 0; i < 30; ++i) {
        o_gc[i] = A(8192ULL * 3ULL * 4ULL); o_gce[i] = A(8192ULL * 3ULL * 4ULL);
        o_gs[i] = A(gdn_st_sz); o_gse[i] = A(gdn_st_sz);
        o_sqkvz[i] = A((uint64_t)MAX_M * 12288ULL * 4ULL);
        o_sq[i] = A((uint64_t)MAX_M * 2048ULL * 4ULL); o_sk[i] = A((uint64_t)MAX_M * 2048ULL * 4ULL);
        o_sv[i] = A((uint64_t)MAX_M * 4096ULL * 4ULL); o_sdec[i] = A((uint64_t)MAX_M * 32ULL * 4ULL); o_sbet[i] = A((uint64_t)MAX_M * 32ULL * 4ULL);
    }
    uint64_t o_kk[10], o_kv[10];
    for (int i = 0; i < 10; ++i) { o_kk[i] = A(kv_sz); o_kv[i] = A(kv_sz); }
    uint64_t o_mkk = A(kv_sz), o_mkv = A(kv_sz);

    // QSA compressed index keys (10 layers * ceil(max_seq/4) * 128 f16 + double-buffered 4-tok partial f32 + rollback)
    uint64_t idx_blocks = ((uint64_t)max_seq + 3ULL) / 4ULL;
    uint64_t o_ikc[10], o_ikp[10], o_ikpe[10], o_sir[10], o_b1ir[10];
    for (int i = 0; i < 10; ++i) {
        o_ikc[i] = A(idx_blocks * 128ULL * 2ULL);
        o_ikp[i] = A(4ULL * 128ULL * 4ULL);
        o_ikpe[i] = A(4ULL * 128ULL * 4ULL);
        o_sir[i] = A((uint64_t)MAX_M * 640ULL * 4ULL);
        o_b1ir[i] = A(640ULL * 4ULL);
    }

    uint64_t o_pcs = A(8192ULL*9*4), o_pce = A(8192ULL*9*4), o_ph = A(8), o_pxs = A((uint64_t)MAX_M*32768ULL), o_pkvs = A((uint64_t)MAX_M*10240ULL*4);
    uint64_t o_pos = A(4), o_tok = A(4), o_cos = A((uint64_t)max_seq*32ULL*4), o_sin = A((uint64_t)max_seq*32ULL*4);

    // B=1 scratch
    uint64_t o_x4=A(8192*4), o_xn=A(8192*2), o_hcd=A(256*2), o_inj=A(16), o_hct=A(33*8*8*4), o_hcc=A(33*4), o_mix=A(2048*2), o_bo=A(2048*4);
    uint64_t o_qkvz=A(12288*4), o_pemb=A(2048*2), o_gq=A(2048*4), o_gk=A(2048*4), o_gv=A(4096*4), o_gdec=A(128), o_gbet=A(128), o_gco=A(4096*4);
    uint64_t o_af16=A(4096*2), o_qq=A(4096*4), o_qg=A(4096*4), o_rl=A(256*4), o_sg=A(4), o_ti=A(32), o_tw=A(32), o_mi=A(8*512*2), o_si=A(512*2);
    uint64_t o_lsx=A(64), o_lhn=A(4), o_lap=A(VOCAB_SIZE*4ULL), o_lbk=A(8), o_ltau=A(8), o_lsi=A((E->has_lm_multi ? 65536ULL : 4096ULL) * 4ULL), o_lsc=A(4);

    // Batched [MAX_M] scratch + deterministic split-K/MoE partials + M=16..128 grouped MoE scratch
    uint64_t ob_toks=A(MAX_M*4), ob_otoks=A(MAX_M*4), ob_x4=A((uint64_t)MAX_M*32768), ob_x4p=A((uint64_t)MAX_M*32768), ob_xn=A((uint64_t)MAX_M*16384);
    uint64_t ob_hcr=A((uint64_t)MAX_M*264*4), ob_hcd=A((uint64_t)MAX_M*256*2), ob_inj=A((uint64_t)MAX_M*16), ob_upr=A((uint64_t)MAX_M*8192*4);
    uint64_t ob_mix=A((uint64_t)MAX_M*4096), ob_bo=A((uint64_t)MAX_M*8192), ob_qkvz=A((uint64_t)MAX_M*12288*4), ob_pemb=A((uint64_t)MAX_M*4096);
    uint64_t ob_gco=A((uint64_t)MAX_M*4096*4), ob_af16=A((uint64_t)MAX_M*4096*2), ob_qq=A((uint64_t)MAX_M*4096*4), ob_qg=A((uint64_t)MAX_M*4096*4);
    uint64_t ob_qq16=A((uint64_t)MAX_M*4096*2), ob_idxq=A((uint64_t)MAX_M*512*2), ob_qtk=A((uint64_t)MAX_M*512*2), ob_qnb=A((uint64_t)MAX_M*2);
    uint64_t ob_rl=A((uint64_t)MAX_M*256*4), ob_sg=A(MAX_M*4), ob_ti=A(MAX_M*32), ob_tw=A(MAX_M*32);
    uint64_t ob_ce=A(MAX_CHUNKS*4), ob_co=A(MAX_CHUNKS*4), ob_cc=A(MAX_CHUNKS*4), ob_sms=A((uint64_t)MAX_M*8*4), ob_nc=A(4);
    uint64_t ob_mi=A((uint64_t)MAX_M*8*512*2), ob_shr=A((uint64_t)MAX_M*1024*4), ob_shi=A((uint64_t)MAX_M*512*2), ob_msho=A((uint64_t)MAX_M*2048*4);
    uint64_t ob_skp=A(MAX_SK_PARTIALS_B), ob_skc=A(4096ULL*4ULL), ob_mslots=A((uint64_t)MAX_M*9ULL*2048ULL*4ULL);
    uint64_t ob_shift=A((uint64_t)MAX_M*8ULL*4ULL), ob_xshift=A((uint64_t)MAX_M*8192ULL*2ULL);
    uint64_t ob_lmax = (uint64_t)MAX_M * 8ULL;
    uint64_t ob_nch = (ob_lmax + 255ULL) / 256ULL;
    uint64_t ob_pfr=A(ob_lmax*2ULL), ob_pfc=A((ob_nch+1ULL)*256ULL*4ULL), ob_pfsr=A(ob_lmax*4ULL);
    uint64_t ob_pft64=A(((ob_lmax+63ULL)/64ULL+256ULL)*8ULL), ob_pft32=A(256ULL*8ULL), ob_pft16=A(256ULL*8ULL), ob_pftc=A(256ULL);
    uint64_t ob_lsx=A(MAX_M*64), ob_lhn=A(MAX_M*4), ob_lap=A((uint64_t)MAX_M*VOCAB_SIZE*4ULL), ob_lbk=A(MAX_M*8), ob_ltau=A(MAX_M*8);
    uint64_t ob_lsi=A(32768), ob_lsc=A(MAX_M*4), ob_lsl=A(16384*4);

    // MTP scratch
    uint64_t om_ex4=A((uint64_t)MAX_M*32768), om_en=A((uint64_t)MAX_M*4096), om_hn=A((uint64_t)MAX_M*16384);
    uint64_t om_fe=A((uint64_t)MAX_M*8192), om_fh=A((uint64_t)MAX_M*32768), om_lh=A(32768), om_pos=A(4), om_ph=A(512ULL*32768);
    uint64_t om_dt=A(16*4);

    // DFlash2 KV cache & scratch
    uint64_t o_dfkk[5], o_dfkv[5];
    uint64_t df_kv_sz = (uint64_t)max_seq * 2ULL * 128ULL * 2ULL;
    for (int dl = 0; dl < 5; ++dl) { o_dfkk[dl] = A(df_kv_sz); o_dfkv[dl] = A(df_kv_sz); }
    uint64_t o_dfcos = A((uint64_t)max_seq * 64ULL * 4), o_dfsin = A((uint64_t)max_seq * 64ULL * 4);
    uint64_t o_dftaps = A((uint64_t)MAX_M * 10240ULL * 2), o_dfptaps = A(512ULL * 10240ULL * 2);
    uint64_t o_dfcr = A((uint64_t)MAX_M * 2048ULL * 4), o_dfcn = A((uint64_t)MAX_M * 2048ULL * 2), o_dfckv = A((uint64_t)MAX_M * 512ULL * 4);
    uint64_t o_dfhid = A(8 * 2048 * 4), o_dfnrm = A(8 * 2048 * 2), o_dfcc = A(8 * 512 * 4), o_dfci = A(8 * 2048 * 2);
    uint64_t o_dfqkv = A(8 * 2560 * 4), o_dfq = A(8 * 2048 * 4), o_dfbk = A(8 * 256 * 2), o_dfbv = A(8 * 256 * 2);
    uint64_t o_dfao = A(8 * 2048 * 2), o_dfso = A(8 * 2048 * 4), o_dfgu = A(8 * 12288 * 4), o_dfmi = A(8 * 6144 * 2);
    uint64_t o_dfof = A(7 * 2048 * 2), o_dfs1v = A(7 * 656 * 16 * 4), o_dfs1i = A(7 * 656 * 16 * 4);
    uint64_t o_dfcv = A(7 * 16 * 4), o_dfcid = A(7 * 16 * 4), o_dfbt = A(32), o_dfp = A(4), o_dfot = A(32);
    uint64_t o_dfpo = A(32ULL * 8ULL * 16ULL * 128ULL * 4ULL), o_dfpml = A(32ULL * 8ULL * 16ULL * 2ULL * 4ULL), o_dfpa = A(4ULL);
    uint64_t o_tmeta = A(104ULL * 4ULL), o_twp = A(16ULL * 4ULL), o_dfhp = A(7ULL * 256ULL * 4ULL), o_pgvn = A(16ULL * 4ULL * 2048ULL * 4ULL);
    uint64_t o_gst0 = A(30ULL * 8ULL), o_gst1 = A(30ULL * 8ULL), o_gct0 = A(30ULL * 8ULL), o_gct1 = A(30ULL * 8ULL);
    uint64_t o_sqt = A(30ULL * 8ULL), o_sqt_q = A(30ULL * 8ULL), o_skt = A(30ULL * 8ULL), o_svt = A(30ULL * 8ULL);
    uint64_t o_sdt = A(30ULL * 8ULL), o_sbt = A(30ULL * 8ULL);
    uint64_t o_cu32 = A(17ULL * 4ULL), o_hccn = A(4ULL), o_hcdn = A(4ULL), o_rcnt = A(4ULL);
    uint64_t o_tseed = A(16ULL * 4ULL), o_tpt = A(4ULL), o_teg = A(4ULL);

    fprintf(stderr, "State + Verify Scratch Arena = %.1f MiB (gdn_fp32=%d, det_sk=%d, det_moe=%d, tree=%d, ple_scale=%.12f)\n",
            cur / (1024.0 * 1024.0), E->use_fp32_gdn_state, (int)E->has_det_sk, (int)E->has_det_moe, (int)E->has_tree_spec, (double)E->ple_scale);
    CU_CHECK(cuMemAlloc(&E->d_state_arena, cur));
    CU_CHECK(cuMemsetD8(E->d_state_arena, 0, cur));
    CUdeviceptr B = E->d_state_arena;

    for (int i = 0; i < 30; ++i) {
        E->d_gdn_conv[i]=B+o_gc[i]; E->d_gdn_conv_end[i]=B+o_gce[i];
        E->d_gdn_state[i]=B+o_gs[i]; E->d_gdn_state_end[i]=B+o_gse[i];
        E->d_sav_qkvz[i]=B+o_sqkvz[i]; E->d_sav_q[i]=B+o_sq[i]; E->d_sav_k[i]=B+o_sk[i];
        E->d_sav_v[i]=B+o_sv[i]; E->d_sav_dec[i]=B+o_sdec[i]; E->d_sav_bet[i]=B+o_sbet[i];
    }
    for (int i = 0; i < 10; ++i) {
        E->d_kv_k[i]=B+o_kk[i]; E->d_kv_v[i]=B+o_kv[i];
        E->d_idx_k_comp[i]=B+o_ikc[i]; E->d_idx_k_partial[i]=B+o_ikp[i]; E->d_idx_k_partial_end[i]=B+o_ikpe[i];
        E->d_sav_idx_raw[i]=B+o_sir[i]; E->d_b1_idx_raw[i]=B+o_b1ir[i];
    }
    E->d_mtp_kv_k=B+o_mkk; E->d_mtp_kv_v=B+o_mkv;
    E->d_ple_conv_st=B+o_pcs; E->d_ple_conv_end=B+o_pce; E->d_ple_hist=B+o_ph; E->d_ple_x4_snap=B+o_pxs; E->d_ple_kv_sav=B+o_pkvs;
    E->d_pos=B+o_pos; E->d_tok=B+o_tok; E->d_cos=B+o_cos; E->d_sin=B+o_sin;

    E->d_x4=B+o_x4; E->d_xn=B+o_xn; E->d_hc_down=B+o_hcd; E->d_inj=B+o_inj; E->d_hc_tmp=B+o_hct; E->d_hc_cnt=B+o_hcc; E->d_mixed=B+o_mix; E->d_block_out=B+o_bo;
    E->d_qkvz=B+o_qkvz; E->d_ple_emb=B+o_pemb; E->d_gdn_q=B+o_gq; E->d_gdn_k=B+o_gk; E->d_gdn_v=B+o_gv; E->d_gdn_dec=B+o_gdec; E->d_gdn_bet=B+o_gbet; E->d_gdn_core_o=B+o_gco;
    E->d_attn_f16=B+o_af16; E->d_qsa_q=B+o_qq; E->d_qsa_gate=B+o_qg; E->d_router_logits=B+o_rl; E->d_sh_gate=B+o_sg; E->d_topk_ids=B+o_ti; E->d_topk_w=B+o_tw;
    E->d_moe_inter=B+o_mi; E->d_sh_inter=B+o_si;
    E->d_lm_sumx=B+o_lsx; E->d_lm_hnorm=B+o_lhn; E->d_lm_approx=B+o_lap; E->d_lm_bestkey=B+o_lbk; E->d_lm_tau=B+o_ltau; E->d_lm_surv_ids=B+o_lsi; E->d_lm_surv_cnt=B+o_lsc;

    E->db_toks=B+ob_toks; E->db_out_toks=B+ob_otoks; E->db_x4=B+ob_x4; E->db_x4_post_l39=B+ob_x4p; E->db_xn=B+ob_xn;
    E->db_hc_raw=B+ob_hcr; E->db_hc_down=B+ob_hcd; E->db_inj=B+ob_inj; E->db_up_raw=B+ob_upr; E->db_mixed=B+ob_mix; E->db_block_out=B+ob_bo;
    E->db_qkvz=B+ob_qkvz; E->db_ple_emb=B+ob_pemb; E->db_gdn_core_o=B+ob_gco; E->db_attn_f16=B+ob_af16; E->db_qsa_q=B+ob_qq; E->db_qsa_gate=B+ob_qg;
    E->db_qsa_q_f16=B+ob_qq16; E->db_idx_q=B+ob_idxq; E->db_qsa_topk_blocks=B+ob_qtk; E->db_qsa_num_blocks=B+ob_qnb;
    E->db_router_log=B+ob_rl; E->db_sh_gate=B+ob_sg; E->db_topk_ids=B+ob_ti; E->db_topk_w=B+ob_tw;
    E->db_chunk_eid=B+ob_ce; E->db_chunk_off=B+ob_co; E->db_chunk_cnt=B+ob_cc; E->db_sorted_ms=B+ob_sms; E->db_num_chunks=B+ob_nc;
    E->db_moe_inter=B+ob_mi; E->db_sh_raw=B+ob_shr; E->db_sh_inter=B+ob_shi; E->db_moe_sh_out=B+ob_msho;
    E->db_sk_partials=B+ob_skp; E->db_sk_cnt=B+ob_skc; E->db_moe_slots=B+ob_mslots;
    E->db_shift=B+ob_shift; E->db_xshift=B+ob_xshift;
    E->db_pf_local_rank=B+ob_pfr; E->db_pf_counts=B+ob_pfc; E->db_pf_sorted_route=B+ob_pfsr;
    E->db_pf_tiles64=B+ob_pft64; E->db_pf_tiles32=B+ob_pft32; E->db_pf_tiles16=B+ob_pft16; E->db_pf_tile_counts=B+ob_pftc;
    E->db_lm_sumx=B+ob_lsx; E->db_lm_hnorm=B+ob_lhn; E->db_lm_approx=B+ob_lap; E->db_lm_bestkey=B+ob_lbk; E->db_lm_tau=B+ob_ltau;
    E->db_lm_surv_ids=B+ob_lsi; E->db_lm_surv_cnt=B+ob_lsc; E->db_lm_surv_list=B+ob_lsl;

    E->dm_emb_x4=B+om_ex4; E->dm_emb_norm=B+om_en; E->dm_hid_norm=B+om_hn; E->dm_fc_emb=B+om_fe; E->dm_fc_hid=B+om_fh;
    E->dm_last_hid=B+om_lh; E->dm_pos=B+om_pos; E->dm_pend_hid=B+om_ph; E->dm_draft_toks=B+om_dt;

    for (int dl = 0; dl < 5; ++dl) { E->df_kv_k[dl]=B+o_dfkk[dl]; E->df_kv_v[dl]=B+o_dfkv[dl]; }
    E->df_cos=B+o_dfcos; E->df_sin=B+o_dfsin; E->db_df_taps=B+o_dftaps; E->df_pend_taps=B+o_dfptaps;
    E->df_ctx_raw=B+o_dfcr; E->df_ctx_norm=B+o_dfcn; E->df_ctx_kv_raw=B+o_dfckv;
    E->df_hid=B+o_dfhid; E->df_normed=B+o_dfnrm; E->df_conv_coeff=B+o_dfcc; E->df_conv_in=B+o_dfci;
    E->df_qkv=B+o_dfqkv; E->df_q=B+o_dfq; E->df_blk_k=B+o_dfbk; E->df_blk_v=B+o_dfbv;
    E->df_attn_o=B+o_dfao; E->df_sub_out=B+o_dfso; E->df_mlp_gu=B+o_dfgu; E->df_mlp_inter=B+o_dfmi;
    E->df_out_f16=B+o_dfof; E->df_s1_vals=B+o_dfs1v; E->df_s1_ids=B+o_dfs1i;
    E->df_cand_vals=B+o_dfcv; E->df_cand_ids=B+o_dfcid; E->df_blk_toks=B+o_dfbt; E->df_pos=B+o_dfp; E->df_out_toks=B+o_dfot;
    E->df_gqa_part_o=B+o_dfpo; E->df_gqa_part_ml=B+o_dfpml; E->df_pos_append=B+o_dfpa;

    // One-time load-time W4_G32 requantization of draft-only DFlash2 linear weights (zero target impact; allocated only when requested)
    if (E->df.loaded && E->df_requant_w4 && (E->df_w4 > 0 || read_env_int("AASM_DF_W4_PREALLOC", 0) != 0)) {
        size_t fb = 0, tb = 0;
        if (cuMemGetInfo(&fb, &tb) == CUDA_SUCCESS && fb > 768ULL * 1024ULL * 1024ULL) {
            uint64_t wc = 0;
            auto WA = [&](uint64_t n) { wc = (wc + 255ULL) & ~255ULL; uint64_t r = wc; wc += n; return r; };
            uint64_t oq_w[5], oq_s[5], oo_w[5], oo_s[5], og_w[5], og_s[5], od_w[5], od_s[5];
            for (int dl = 0; dl < 5; ++dl) {
                oq_w[dl] = WA(320ULL * 16ULL * 512ULL);  oq_s[dl] = WA(320ULL * 16ULL * 64ULL);
                oo_w[dl] = WA(256ULL * 16ULL * 512ULL);  oo_s[dl] = WA(256ULL * 16ULL * 64ULL);
                og_w[dl] = WA(1536ULL * 16ULL * 512ULL); og_s[dl] = WA(1536ULL * 16ULL * 64ULL);
                od_w[dl] = WA(256ULL * 48ULL * 512ULL);  od_s[dl] = WA(256ULL * 48ULL * 64ULL);
            }
            if (cuMemAlloc(&E->d_df_w4_arena, wc) == CUDA_SUCCESS) {
                CUdeviceptr WB = E->d_df_w4_arena;
                auto rq = [&](CUdeviceptr w8, CUdeviceptr s8, CUdeviceptr& w4, CUdeviceptr& s4, uint64_t ow, uint64_t os, uint32_t nt, uint32_t kt) {
                    w4 = WB + ow; s4 = WB + os;
                    void* a[] = {&w8, &s8, &w4, &s4, &nt, &kt};
                    E->launch(E->df_requant_w4, nt, 32u, a, kt);
                };
                for (int dl = 0; dl < 5; ++dl) {
                    DFlashLayerPtrs& DL = E->df.L[dl];
                    rq(DL.qkv_w, DL.qkv_s, DL.qkv_w4, DL.qkv_s4, oq_w[dl], oq_s[dl], 320u, 16u);
                    rq(DL.o_w, DL.o_s, DL.o_w4, DL.o_s4, oo_w[dl], oo_s[dl], 256u, 16u);
                    rq(DL.gu_w, DL.gu_s, DL.gu_w4, DL.gu_s4, og_w[dl], og_s[dl], 1536u, 16u);
                    rq(DL.d_w, DL.d_s, DL.d_w4, DL.d_s4, od_w[dl], od_s[dl], 256u, 48u);
                }
                CU_CHECK(cuStreamSynchronize(E->stream));
                fprintf(stderr, "DFlash2 W4_G32 draft cache = %.1f MiB (df_w4=%d)\n", wc / (1024.0 * 1024.0), E->df_w4);
            }
        }
    }
    E->d_tree_meta=B+o_tmeta; E->d_tree_toks=B+o_tmeta; E->d_tree_parent=B+o_tmeta+64ULL;
    E->d_tree_depth=B+o_tmeta+128ULL; E->d_tree_ancmask=B+o_tmeta+192ULL;
    E->d_tree_save_slot=B+o_tmeta+256ULL; E->d_tree_load_slot=B+o_tmeta+320ULL;
    E->d_tree_spine=B+o_tmeta+384ULL; E->d_tree_out_m=B+o_tmeta+412ULL;
    E->d_tree_win_path=B+o_twp; E->d_df_hp=B+o_dfhp; E->d_ple_gvn_scratch=B+o_pgvn;
    E->d_gdn_state_tbl[0]=B+o_gst0; E->d_gdn_state_tbl[1]=B+o_gst1;
    E->d_gdn_conv_tbl[0]=B+o_gct0; E->d_gdn_conv_tbl[1]=B+o_gct1;
    E->d_sav_qkvz_tbl=B+o_sqt; E->d_sav_q_tbl=B+o_sqt_q; E->d_sav_k_tbl=B+o_skt;
    E->d_sav_v_tbl=B+o_svt; E->d_sav_dec_tbl=B+o_sdt; E->d_sav_bet_tbl=B+o_sbt;
    E->d_const_u32=B+o_cu32; E->d_hc_cnt_cn=B+o_hccn; E->d_hc_cnt_dn=B+o_hcdn; E->d_router_cnt=B+o_rcnt;
    E->d_tree_seed_toks=B+o_tseed; E->d_tree_ptail=B+o_tpt; E->d_tree_egain=B+o_teg;
    {
        uint64_t t_st0[30], t_st1[30], t_cv0[30], t_cv1[30], t_qv[30], t_q[30], t_k[30], t_v[30], t_d[30], t_b[30];
        for (int i = 0; i < 30; ++i) {
            t_st0[i] = (uint64_t)E->d_gdn_state[i]; t_st1[i] = (uint64_t)E->d_gdn_state_end[i];
            t_cv0[i] = (uint64_t)E->d_gdn_conv[i];  t_cv1[i] = (uint64_t)E->d_gdn_conv_end[i];
            t_qv[i] = (uint64_t)E->d_sav_qkvz[i]; t_q[i] = (uint64_t)E->d_sav_q[i]; t_k[i] = (uint64_t)E->d_sav_k[i];
            t_v[i] = (uint64_t)E->d_sav_v[i]; t_d[i] = (uint64_t)E->d_sav_dec[i]; t_b[i] = (uint64_t)E->d_sav_bet[i];
        }
        CU_CHECK(cuMemcpyHtoD(E->d_gdn_state_tbl[0], t_st0, sizeof(t_st0)));
        CU_CHECK(cuMemcpyHtoD(E->d_gdn_state_tbl[1], t_st1, sizeof(t_st1)));
        CU_CHECK(cuMemcpyHtoD(E->d_gdn_conv_tbl[0], t_cv0, sizeof(t_cv0)));
        CU_CHECK(cuMemcpyHtoD(E->d_gdn_conv_tbl[1], t_cv1, sizeof(t_cv1)));
        CU_CHECK(cuMemcpyHtoD(E->d_sav_qkvz_tbl, t_qv, sizeof(t_qv)));
        CU_CHECK(cuMemcpyHtoD(E->d_sav_q_tbl, t_q, sizeof(t_q)));
        CU_CHECK(cuMemcpyHtoD(E->d_sav_k_tbl, t_k, sizeof(t_k)));
        CU_CHECK(cuMemcpyHtoD(E->d_sav_v_tbl, t_v, sizeof(t_v)));
        CU_CHECK(cuMemcpyHtoD(E->d_sav_dec_tbl, t_d, sizeof(t_d)));
        CU_CHECK(cuMemcpyHtoD(E->d_sav_bet_tbl, t_b, sizeof(t_b)));
        uint32_t c17[17];
        for (uint32_t i = 0; i <= 16u; ++i) c17[i] = i;
        CU_CHECK(cuMemcpyHtoD(E->d_const_u32, c17, sizeof(c17)));
    }

    // Allocate separate aliased prefill workspace after querying cuMemGetInfo
    if (E->prefill_ready) {
        size_t free_b = 0, total_b = 0;
        CU_CHECK(cuMemGetInfo(&free_b, &total_b));
        int req_chunk = read_env_int("AASM_PREFILL_CHUNK", 4096);
        req_chunk = std::max(64, std::min(4096, (req_chunk / 64) * 64));
        if (req_chunk < 64) req_chunk = 64;
        bool with_df = E->df.loaded;
        int chosen = 0;
        PrefillLayout chosen_layout{};
        for (int cand_m = req_chunk; cand_m >= 64; ) {
            PrefillLayout pl = compute_prefill_layout((uint64_t)cand_m, with_df);
            if ((uint64_t)free_b >= pl.total_bytes + PREFILL_VRAM_MARGIN_B) {
                chosen = cand_m;
                chosen_layout = pl;
                break;
            }
            int next_m = ((cand_m / 2) / 64) * 64;
            if (next_m >= cand_m) break;
            cand_m = next_m;
        }
        if (chosen >= 64) {
            CU_CHECK(cuMemAlloc(&E->d_prefill_arena, chosen_layout.total_bytes));
            CU_CHECK(cuMemsetD8(E->d_prefill_arena, 0, chosen_layout.total_bytes));
            E->max_m_prefill = chosen;
            E->pfl = chosen_layout;
            CUdeviceptr PB = E->d_prefill_arena;
            E->pf_x4 = PB + chosen_layout.o_x4;
            E->pf_inj = PB + chosen_layout.o_inj;
            E->pf_toks = PB + chosen_layout.o_toks;
            E->pf_df_taps = with_df ? (PB + chosen_layout.o_df_taps) : 0ULL;
            E->pf_mixed = PB + chosen_layout.o_mixed;
            E->pf_xn = PB + chosen_layout.o_xn;
            E->pf_block_out = PB + chosen_layout.o_block_out;
            E->pf_shift = PB + chosen_layout.o_shift;
            E->pf_tile_counts = PB + chosen_layout.o_tile_counts;
            E->pf_hc_xshift = PB + chosen_layout.o_hc_xshift;
            E->pf_hc_bot = PB + chosen_layout.o_hc_bot;
            E->pf_ple_emb = PB + chosen_layout.o_ple_emb;
            E->pf_ple_xshift = PB + chosen_layout.o_ple_xshift;
            E->pf_ple_kv = PB + chosen_layout.o_ple_kv;
            E->pf_ple_scratch = PB + chosen_layout.o_ple_scratch;
            E->pf_gdn_qkvz = PB + chosen_layout.o_gdn_qkvz;
            E->pf_gdn_qn = PB + chosen_layout.o_gdn_qn;
            E->pf_gdn_kn = PB + chosen_layout.o_gdn_kn;
            E->pf_gdn_gcum = PB + chosen_layout.o_gdn_gcum;
            E->pf_gdn_w = PB + chosen_layout.o_gdn_w;
            E->pf_gdn_u = PB + chosen_layout.o_gdn_u;
            E->pf_gdn_a = PB + chosen_layout.o_gdn_a;
            E->pf_gdn_v = PB + chosen_layout.o_gdn_v;
            E->pf_gdn_beta = PB + chosen_layout.o_gdn_beta;
            E->pf_gdn_xshift = PB + chosen_layout.o_gdn_xshift;
            E->pf_gdn_out = PB + chosen_layout.o_gdn_out;
            E->pf_gdn_attn_f16 = PB + chosen_layout.o_gdn_attn_f16;
            E->pf_qsa_qkv = PB + chosen_layout.o_qsa_qkv;
            E->pf_qsa_xshift = PB + chosen_layout.o_qsa_xshift;
            E->pf_qsa_gate = PB + chosen_layout.o_qsa_gate;
            E->pf_qsa_q_f16 = PB + chosen_layout.o_qsa_q_f16;
            E->pf_qsa_q_f32 = PB + chosen_layout.o_qsa_q_f32;
            E->pf_qsa_idx_raw = PB + chosen_layout.o_qsa_idx_raw;
            E->pf_qsa_idx_q = PB + chosen_layout.o_qsa_idx_q;
            E->pf_qsa_topk_blocks = PB + chosen_layout.o_qsa_topk_blocks;
            E->pf_qsa_num_blocks = PB + chosen_layout.o_qsa_num_blocks;
            E->pf_qsa_attn_f16 = PB + chosen_layout.o_qsa_attn_f16;
            E->pf_moe_xshift = PB + chosen_layout.o_moe_xshift;
            E->pf_moe_sh_gate = PB + chosen_layout.o_moe_sh_gate;
            E->pf_moe_topk_w = PB + chosen_layout.o_moe_topk_w;
            E->pf_moe_sorted_route = PB + chosen_layout.o_moe_sorted_route;
            E->pf_moe_tiles64 = PB + chosen_layout.o_moe_tiles64;
            E->pf_moe_tiles32 = PB + chosen_layout.o_moe_tiles32;
            E->pf_moe_tiles16 = PB + chosen_layout.o_moe_tiles16;
            E->pf_moe_inter = PB + chosen_layout.o_moe_inter;
            E->pf_moe_sh_out = PB + chosen_layout.o_moe_sh_out;
            E->pf_moe_slots = PB + chosen_layout.o_moe_slots;
            E->pf_moe_router_log = PB + chosen_layout.o_moe_router_log;
            E->pf_moe_topk_ids = PB + chosen_layout.o_moe_topk_ids;
            E->pf_moe_local_rank = PB + chosen_layout.o_moe_local_rank;
            E->pf_moe_counts = PB + chosen_layout.o_moe_counts;
            E->pf_moe_sh_raw = PB + chosen_layout.o_moe_sh_raw;
            E->pf_moe_sh_inter = PB + chosen_layout.o_moe_sh_inter;
            fprintf(stderr, "Prefill Aliased Arena = %.1f MiB (max_m_prefill=%d, free_before=%.1f MiB, df_taps=%d)\n",
                    chosen_layout.total_bytes / (1024.0 * 1024.0), chosen, free_b / (1024.0 * 1024.0), (int)with_df);
        } else {
            fprintf(stderr, "Warning: insufficient VRAM (%.1f MiB free) for aliased prefill arena; using MAX_M=%d fallback\n",
                    free_b / (1024.0 * 1024.0), MAX_M);
            E->prefill_ready = false;
        }
    }

    // Build RoPE tables (main QSA and QSA indexer share the exact same 64-dim partial RoPE: 32 cos + 32 sin, theta=1e7)
    {
        std::vector<float> hcos((size_t)max_seq * 32), hsin((size_t)max_seq * 32);
        double inv_f[32];
        for (int i = 0; i < 32; ++i) inv_f[i] = 1.0 / pow(1e7, (2.0 * i) / 64.0);
        for (int p = 0; p < max_seq; ++p) {
            for (int i = 0; i < 32; ++i) {
                double a = (double)p * inv_f[i];
                hcos[(size_t)p * 32 + i] = (float)cos(a);
                hsin[(size_t)p * 32 + i] = (float)sin(a);
            }
        }
        CU_CHECK(cuMemcpyHtoD(E->d_cos, hcos.data(), hcos.size() * 4));
        CU_CHECK(cuMemcpyHtoD(E->d_sin, hsin.data(), hsin.size() * 4));

        std::vector<float> dfc((size_t)max_seq * 64), dfs((size_t)max_seq * 64);
        double df_inv[64];
        for (int i = 0; i < 64; ++i) df_inv[i] = 1.0 / pow(1e7, (2.0 * i) / 128.0);
        for (int p = 0; p < max_seq; ++p) {
            for (int i = 0; i < 64; ++i) {
                double a = (double)p * df_inv[i];
                dfc[(size_t)p * 64 + i] = (float)cos(a);
                dfs[(size_t)p * 64 + i] = (float)sin(a);
            }
        }
        CU_CHECK(cuMemcpyHtoD(E->df_cos, dfc.data(), dfc.size() * 4));
        CU_CHECK(cuMemcpyHtoD(E->df_sin, dfs.data(), dfs.size() * 4));
    }

    // Pre-capture parity-0 B=1 CUDA graph
    // OPT-9 optional buffers (allocated AFTER prefill arena so max_m_prefill=4096 is preserved)
    {
        void* hs = nullptr;
        if (cuMemHostAlloc(&hs, sizeof(PinnedHostStage), CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS) {
            memset(hs, 0, sizeof(PinnedHostStage));
            E->h_stage = (PinnedHostStage*)hs;
        }
        size_t fb = 0, tb = 0;
        if (cuMemGetInfo(&fb, &tb) == CUDA_SUCCESS) {
            // 1. Contiguous M<=16 hot-L2 scratch (~3.2 MiB, fits in RTX 3090 4.5 MiB persisting L2)
            uint64_t hc = 0;
            auto HA = [&](uint64_t n) { hc = align256(hc); uint64_t r = hc; hc += n; return r; };
            uint64_t hx4 = HA(16ULL*32768), hxn = HA(16ULL*16384), hhcr = HA(16ULL*264*4), hinj = HA(16ULL*16);
            uint64_t hmix = HA(16ULL*4096), hbo = HA(16ULL*8192), haf = HA(16ULL*4096*2);
            uint64_t hrl = HA(16ULL*256*4), hsg = HA(16ULL*4), hti = HA(16ULL*32), htw = HA(16ULL*32);
            uint64_t hce = HA(256ULL*4), hco = HA(256ULL*4), hcc = HA(256ULL*4), hsms = HA(16ULL*8*4), hnc = HA(4);
            uint64_t hmi = HA(16ULL*8*512*2), hsi = HA(16ULL*512*2);
            uint64_t hskp = HA(16ULL*264*32*4), hskc = HA(4096ULL*4), hms = HA(16ULL*9*2048*4);
            hc = align256(hc);
            if (fb > hc + 512ULL * 1024ULL * 1024ULL && cuMemAlloc(&E->d_l2_hot, hc) == CUDA_SUCCESS) {
                CU_CHECK(cuMemsetD8(E->d_l2_hot, 0, hc));
                E->l2_hot_bytes = hc;
                CUdeviceptr HB = E->d_l2_hot;
                E->hot_l2 = {HB+hx4, HB+hxn, HB+hhcr, HB+hinj, HB+hmix, HB+hbo, HB+haf,
                             HB+hrl, HB+hsg, HB+hti, HB+htw, HB+hce, HB+hco, HB+hcc, HB+hsms, HB+hnc,
                             HB+hmi, HB+hsi, HB+hskp, HB+hskc, HB+hms};
                fb -= hc;
            }
            // 2. Hierarchical hi2+mid2+rl2_6 target LM head cache
            if (E->o9_pack_hi2 && E->o9_lm_seed && E->o9_lm_hi2_scan && E->o9_lm_hi2_ref && E->o9_lm_hi2_fb &&
                read_env_int("AASM_LM_HI2_PREALLOC", 0) != 0) {
                uint64_t sz_split = (uint64_t)VOCAB_NT * 16ULL * 32ULL * 2ULL * 4ULL; // 127,139,840 B
                uint64_t lc = 0;
                auto LA = [&](uint64_t n) { lc = align256(lc); uint64_t r = lc; lc += n; return r; };
                uint64_t o_h2 = LA(sz_split), o_m2 = LA(sz_split), o_r6 = LA((uint64_t)VOCAB_SIZE * 4ULL);
                uint64_t o_sl = LA((uint64_t)E->lm_hi2_cap * 4ULL);
                if (fb > lc + 512ULL * 1024ULL * 1024ULL && cuMemAlloc(&E->d_lm_hi2_arena, lc) == CUDA_SUCCESS) {
                    CUdeviceptr LB = E->d_lm_hi2_arena;
                    E->d_lm_hi2 = LB + o_h2; E->d_lm_mid2 = LB + o_m2; E->d_lm_rl2_6 = LB + o_r6; E->d_lm_hi2_slist = LB + o_sl;
                    uint32_t nt_lm = VOCAB_NT;
                    void* ap[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->d_lm_hi2, &E->d_lm_mid2, &E->d_lm_rl2_6, &nt_lm};
                    E->launch(E->o9_pack_hi2, 656u, 128u, ap);
                    CU_CHECK(cuStreamSynchronize(E->stream));
                    E->has_lm_hi2 = true;
                    fb -= lc;
                }
            }
            // 3. DFlash2 BPE-rank frequency shortlist (0..K-33 + 32 special tokens 248044..248075)
            if (E->df.loaded && E->df_short_k >= 1024 && E->o9_pack_short && E->o9_df_lm_short) {
                uint32_t ks = (uint32_t)((E->df_short_k / 8) * 8);
                uint32_t nts = (ks + 7u) / 8u;
                uint64_t sc = 0;
                auto SA = [&](uint64_t n) { sc = align256(sc); uint64_t r = sc; sc += n; return r; };
                uint64_t o_sh4 = SA((uint64_t)nts * 16ULL * 32ULL * 4ULL * 4ULL); // 8 rows * 1024 B = 8192 B/tile
                uint64_t o_ss = SA((uint64_t)nts * 16ULL * 8ULL * 2ULL);
                uint64_t o_sid = SA((uint64_t)ks * 4ULL);
                if (fb > sc + 512ULL * 1024ULL * 1024ULL && cuMemAlloc(&E->d_lm_short_arena, sc) == CUDA_SUCCESS) {
                    CUdeviceptr SB = E->d_lm_short_arena;
                    E->d_lm_short_hi4 = SB + o_sh4; E->d_lm_short_s = SB + o_ss; E->d_lm_short_ids = SB + o_sid;
                    std::vector<uint32_t> hids(ks);
                    uint32_t n_base = (ks > 32u) ? (ks - 32u) : ks;
                    for (uint32_t i = 0; i < n_base; ++i) hids[i] = i;
                    for (uint32_t i = 0; i < ks - n_base; ++i) hids[n_base + i] = EOS_TOK_0 + i;
                    CU_CHECK(cuMemcpyHtoD(E->d_lm_short_ids, hids.data(), (size_t)ks * 4));
                    void* ap[] = {&E->d_lm_hi4, &E->d_lm_s, &E->d_lm_short_ids, &E->d_lm_short_hi4, &E->d_lm_short_s, &ks, &nts};
                    E->launch(E->o9_pack_short, (nts + 3u) / 4u, 128u, ap);
                    CU_CHECK(cuStreamSynchronize(E->stream));
                    E->lm_short_k_alloc = ks; E->lm_short_nt_alloc = nts; E->has_df_short = true;
                    fb -= sc;
                }
            }
            // 4. Optional opt-in dense W4_G32 requantization cache (v0.7b; default OFF = 100% lossless W8)
            if (E->df_requant_w4 && (E->dense_w4 > 0 || read_env_int("AASM_DENSE_W4_PREALLOC", 0) != 0)) {
                struct RqItem { CUdeviceptr w8, s8; CUdeviceptr* w4; CUdeviceptr* s4; uint32_t nt, kt; uint64_t ow, os; };
                std::vector<RqItem> items;
                items.reserve(200);
                uint64_t dc = 0;
                auto DA = [&](uint64_t n) { dc = align256(dc); uint64_t r = dc; dc += n; return r; };
                auto add = [&](CUdeviceptr w8, CUdeviceptr s8, CUdeviceptr* w4, CUdeviceptr* s4, uint32_t nt, uint32_t kt) {
                    uint64_t ow = DA((uint64_t)nt * kt * 512ULL);
                    uint64_t os = DA((uint64_t)nt * kt * 64ULL);
                    items.push_back({w8, s8, w4, s4, nt, kt, ow, os});
                };
                for (int l = 0; l < 40; ++l) {
                    LayerPtrs& L = E->layers[l];
                    add(L.ahc_dw, L.ahc_ds, &L.ahc_dw4, &L.ahc_ds4, 33u, 64u);
                    add(L.ahc_uw, L.ahc_us, &L.ahc_uw4, &L.ahc_us4, 1024u, 2u);
                    add(L.mhc_dw, L.mhc_ds, &L.mhc_dw4, &L.mhc_ds4, 33u, 64u);
                    add(L.mhc_uw, L.mhc_us, &L.mhc_uw4, &L.mhc_us4, 1024u, 2u);
                    if (!L.is_gdn) {
                        add(L.qsa_qkv_w, L.qsa_qkv_s, &L.qsa_qkv_w4, &L.qsa_qkv_s4, 1152u, 16u);
                        add(L.qsa_o_w, L.qsa_o_s, &L.qsa_o_w4, &L.qsa_o_s4, 256u, 32u);
                    }
                }
                add(E->d_fhc_dw, E->d_fhc_ds, &E->d_fhc_dw4, &E->d_fhc_ds4, 32u, 64u);
                add(E->d_fhc_uw, E->d_fhc_us, &E->d_fhc_uw4, &E->d_fhc_us4, 1024u, 2u);
                add(E->d_ple_kv_w, E->d_ple_kv_s, &E->d_ple_kv_w4, &E->d_ple_kv_s4, 1280u, 16u);
                if (fb > dc + 512ULL * 1024ULL * 1024ULL && cuMemAlloc(&E->d_dense_w4_arena, dc) == CUDA_SUCCESS) {
                    CUdeviceptr DB = E->d_dense_w4_arena;
                    for (auto& it : items) {
                        *it.w4 = DB + it.ow; *it.s4 = DB + it.os;
                        void* a[] = {&it.w8, &it.s8, it.w4, it.s4, &it.nt, &it.kt};
                        E->launch(E->df_requant_w4, it.nt, 32u, a, it.kt);
                    }
                    CU_CHECK(cuStreamSynchronize(E->stream));
                    fprintf(stderr, "Dense W4_G32 opt-in cache = %.1f MiB (%zu matrices, dense_w4=%d)\n",
                            dc / (1024.0 * 1024.0), items.size(), E->dense_w4);
                }
            }
        }
        fprintf(stderr, "OPT-9 ready: mask=0x%X coop_hc=(%d,%d) l2_hot=%.2f MiB hi2=%d short=%u pinned=%d\n",
                E->opt9_mask, (int)E->can_coop_hc_all, (int)E->can_coop_hc_dn,
                E->l2_hot_bytes / (1024.0 * 1024.0), (int)E->has_lm_hi2, E->lm_short_k_alloc, (int)(E->h_stage != nullptr));
    }
    E->ensure_b1_graph(0);
    CU_CHECK(cuStreamSynchronize(E->stream));
    return E;
}

void q4s_set_options(Qwen4SpecEngine* E, int prefill_fp32, int use_fp32_gdn_state,
                     int use_sparse_qsa, int profile_phases) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    bool need_inval = false;
    bool need_reset = false;
    if (prefill_fp32 >= 0) {
        int v = (prefill_fp32 != 0) ? 1 : 0;
        if (v != E->prefill_fp32) { E->prefill_fp32 = v; need_inval = true; }
    }
    if (use_fp32_gdn_state >= 0) {
        int v = (use_fp32_gdn_state != 0) ? 1 : 0;
        if (v && !E->gdn_state_alloc_fp32) {
            fprintf(stderr, "Warning: q4s_set_options cannot enable FP32 GDN state without gdn_delta_recur_f32_m1\n");
            v = 0;
        }
        if (v != E->use_fp32_gdn_state) { E->use_fp32_gdn_state = v; need_inval = true; need_reset = true; }
    }
    if (use_sparse_qsa >= 0) {
        int v = (use_sparse_qsa != 0) ? 1 : 0;
        if (v != E->use_sparse_qsa) { E->use_sparse_qsa = v; need_inval = true; }
    }
    if (profile_phases >= 0) {
        E->profile_phases = (profile_phases != 0) ? 1 : 0;
    }
    if (need_inval) {
        CU_CHECK(cuStreamSynchronize(E->stream));
        E->invalidate_graphs();
    }
    if (need_reset) {
        q4s_reset(E);
    }
}

float q4s_get_ple_scale(Qwen4SpecEngine* E) {
    return E ? E->ple_scale : 0.0f;
}

float q4s_get_last_prefill_ms(Qwen4SpecEngine* E) {
    return E ? E->last_prefill_ms : -1.0f;
}

float q4s_check_vram_free_mb(Qwen4SpecEngine* E) {
    if (!E) return -1.0f;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    size_t free_b = 0, total_b = 0;
    CU_CHECK(cuMemGetInfo(&free_b, &total_b));
    return (float)((double)free_b / (1024.0 * 1024.0));
}

void q4s_reset(Qwen4SpecEngine* E) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    if (E->state_parity != 0) {
        for (int i = 0; i < 30; ++i) {
            std::swap(E->d_gdn_state[i], E->d_gdn_state_end[i]);
            std::swap(E->d_gdn_conv[i], E->d_gdn_conv_end[i]);
        }
        for (int i = 0; i < 10; ++i) {
            std::swap(E->d_idx_k_partial[i], E->d_idx_k_partial_end[i]);
        }
        std::swap(E->d_ple_conv_st, E->d_ple_conv_end);
        E->state_parity = 0;
    }
    CU_CHECK(cuMemsetD8Async(E->db_hc_raw, 0, (uint64_t)MAX_M * 264ULL * 4ULL, E->stream));
    CU_CHECK(cuMemsetD8Async(E->db_sh_raw, 0, (uint64_t)MAX_M * 1024ULL * 4ULL, E->stream));
    CU_CHECK(cuMemsetD8Async(E->db_block_out, 0, (uint64_t)MAX_M * 8192ULL, E->stream));
    uint64_t gdn_st_sz = E->gdn_state_alloc_fp32 ? (32ULL * 128ULL * 128ULL * 4ULL) : (32ULL * 128ULL * 128ULL * 2ULL);
    for (int i = 0; i < 30; ++i) {
        CU_CHECK(cuMemsetD8Async(E->d_gdn_conv[i], 0, 8192ULL * 3ULL * 4ULL, E->stream));
        CU_CHECK(cuMemsetD8Async(E->d_gdn_state[i], 0, gdn_st_sz, E->stream));
    }
    for (int i = 0; i < 10; ++i) {
        CU_CHECK(cuMemsetD8Async(E->d_idx_k_partial[i], 0, 4ULL * 128ULL * 4ULL, E->stream));
    }
    CU_CHECK(cuMemsetD8Async(E->d_ple_conv_st, 0, 8192ULL * 9ULL * 4ULL, E->stream));
    CU_CHECK(cuMemsetD8Async(E->d_hc_cnt, 0, 33ULL * 4ULL, E->stream));
    CU_CHECK(cuMemsetD8Async(E->d_block_out, 0, 2048ULL * 4ULL, E->stream));
    if (E->d_hc_cnt_cn) CU_CHECK(cuMemsetD8Async(E->d_hc_cnt_cn, 0, 4ULL, E->stream));
    if (E->d_hc_cnt_dn) CU_CHECK(cuMemsetD8Async(E->d_hc_cnt_dn, 0, 4ULL, E->stream));
    if (E->d_router_cnt) CU_CHECK(cuMemsetD8Async(E->d_router_cnt, 0, 4ULL, E->stream));
    if (E->db_sk_cnt) CU_CHECK(cuMemsetD8Async(E->db_sk_cnt, 0, 4096ULL * 4ULL, E->stream));
    if (E->d_l2_hot && E->l2_hot_bytes) CU_CHECK(cuMemsetD8Async(E->d_l2_hot, 0, E->l2_hot_bytes, E->stream));
    if (E->pf_qsa_num_blocks) {
        CU_CHECK(cuMemsetD8Async(E->pf_qsa_num_blocks, 0, (uint64_t)E->max_m_prefill * 2ULL, E->stream));
    }
    CU_CHECK(cuMemsetD8Async(E->db_qsa_num_blocks, 0, (uint64_t)MAX_M * 2ULL, E->stream));
    uint32_t zero = 0u;
    CU_CHECK(cuMemcpyHtoDAsync(E->d_pos, &zero, 4, E->stream));
    uint32_t eos2[2] = {E->eos_id, E->eos_id};
    CU_CHECK(cuMemcpyHtoDAsync(E->d_ple_hist, eos2, 8, E->stream));
    CU_CHECK(cuStreamSynchronize(E->stream));
    E->cur_pos = 0; E->mtp_pos = 0; E->df_ctx_len = 0; E->df_pend_cnt = 0; E->df_pend_pos0 = 0;
    E->last_tok = 0;
    E->token_hist.clear(); E->mtp_pend_toks.clear(); E->mtp_pend_pos0 = 0;
    E->followed_pos = -1; E->followed_streak = 0; E->steps_since_copy = 999;
    E->cur_copy_k = 15; E->consec_full_63 = 0; E->run_len_sum = 0; E->run_len_cnt = 0;
    for (int i = 0; i < 8; ++i) E->q_ema[i] = 0.65f;
    E->consec_full_acc = 0;
}

int32_t q4s_prefill_ex(Qwen4SpecEngine* E, const int32_t* prompt_ids, int prompt_len,
                       bool init_mtp, float* out_prefill_ms, bool init_df) {
    int reserve = (init_mtp || init_df) ? SPEC_RESERVE : 0;
    if (!E || !prompt_ids || prompt_len <= 0 || prompt_len >= E->max_seq ||
        (int64_t)prompt_len + (int64_t)reserve > (int64_t)E->max_seq) return -1;
    for (int i = 0; i < prompt_len; ++i) {
        if (!is_valid_tok(prompt_ids[i])) return -1;
    }
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    E->set_l2_pin(false);
    q4s_reset(E);
    bool use_df = init_df && E->df.loaded;
    auto t0 = std::chrono::high_resolution_clock::now();
    CU_CHECK(cuEventRecord(E->ev_pf_start, E->stream));

    int32_t next_tok = 0;
    int32_t tmp_out[MAX_M];
    bool has_prev = false;

    int p = 0;
    while (p < prompt_len) {
        int rem = prompt_len - p;
        bool use_pf = E->prefill_ready && E->d_prefill_arena && (rem >= 64);
        if (use_pf) {
            int chunk = std::min(E->max_m_prefill, rem);
            bool is_last = (p + chunk == prompt_len);
            int32_t tok_c = E->run_target_prefill(prompt_ids + p, (uint32_t)chunk, (uint32_t)p,
                                                  is_last, use_df, init_mtp, false);
            E->commit_batch_state(prompt_ids + p, (uint32_t)chunk, (uint32_t)chunk);
            if (use_df && E->pf_df_taps) {
                for (int off = 0; off < chunk; off += MAX_M) {
                    int ch = std::min(MAX_M, chunk - off);
                    E->run_df_ctx_append(E->pf_df_taps + (uint64_t)off * 10240ULL * 2ULL, (uint32_t)ch, (uint32_t)(p + off));
                }
                E->df_ctx_len = p + chunk;
            }
            if (init_mtp) {
                if (has_prev) {
                    E->run_mtp_step(prompt_ids + p, E->dm_last_hid, 1u, (uint32_t)(p - 1), false);
                }
                if (chunk > 1) {
                    for (int off = 0; off < chunk - 1; off += MAX_M) {
                        int ch = std::min(MAX_M, (chunk - 1) - off);
                        E->run_mtp_step(prompt_ids + p + 1 + off, E->pf_x4 + (uint64_t)off * 32768ULL,
                                        (uint32_t)ch, (uint32_t)(p + off), false);
                    }
                }
                CU_CHECK(cuMemcpyDtoDAsync(E->dm_last_hid, E->pf_x4 + (uint64_t)(chunk - 1) * 32768ULL, 32768, E->stream));
                has_prev = true;
                E->mtp_pos = p + chunk - 1;
            }
            if (is_last) next_tok = tok_c;
            p += chunk;
        } else {
            int chunk = std::min(MAX_M, rem);
            bool is_last = (p + chunk == prompt_len);
            if (is_last && chunk > 1) {
                // Run body without M-row LM head, then run exact B=1 LM head on final row chunk-1 only
                E->run_target_batch(prompt_ids + p, (uint32_t)chunk, (uint32_t)p, false, false, nullptr, use_df, init_mtp);
                CUdeviceptr x_last = E->db_mixed + (uint64_t)(chunk - 1) * 4096ULL;
                E->enqueue_lm_head_m1(x_last);
                next_tok = E->read_b1_tok_checked(x_last);
            } else {
                E->run_target_batch(prompt_ids + p, (uint32_t)chunk, (uint32_t)p, is_last, false,
                                    is_last ? tmp_out : nullptr, use_df, init_mtp);
                if (is_last) next_tok = tmp_out[chunk - 1];
            }
            E->commit_batch_state(prompt_ids + p, (uint32_t)chunk, (uint32_t)chunk);
            if (use_df) {
                E->run_df_ctx_append(E->db_df_taps, (uint32_t)chunk, (uint32_t)p);
                E->df_ctx_len = p + chunk;
            }
            if (init_mtp) {
                if (has_prev) {
                    E->run_mtp_step(prompt_ids + p, E->dm_last_hid, 1u, (uint32_t)(p - 1), false);
                }
                if (chunk > 1) {
                    E->run_mtp_step(prompt_ids + p + 1, E->db_x4_post_l39, (uint32_t)(chunk - 1), (uint32_t)p, false);
                }
                CU_CHECK(cuMemcpyDtoDAsync(E->dm_last_hid, E->db_x4_post_l39 + (uint64_t)(chunk - 1) * 32768ULL, 32768, E->stream));
                has_prev = true;
                E->mtp_pos = p + chunk - 1;
            }
            p += chunk;
        }
    }

    CU_CHECK(cuEventRecord(E->ev_pf_end, E->stream));
    CU_CHECK(cuStreamSynchronize(E->stream));
    CU_CHECK(cuEventElapsedTime(&E->last_prefill_ms, E->ev_pf_start, E->ev_pf_end));
    auto t1 = std::chrono::high_resolution_clock::now();
    if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    E->last_tok = next_tok;
    return next_tok;
}

int32_t q4s_prefill(Qwen4SpecEngine* E, const int32_t* toks, int prompt_len, int mode) {
    int reserve = (mode != 0) ? SPEC_RESERVE : 0;
    if (!E || !toks || prompt_len <= 0 || prompt_len >= E->max_seq ||
        (int64_t)prompt_len + (int64_t)reserve > (int64_t)E->max_seq) return -1;
    bool init_mtp = (mode == 1);
    bool init_df = (mode == 3) && E->df.loaded;
    return q4s_prefill_ex(E, toks, prompt_len, init_mtp, nullptr, init_df);
}

int q4s_prefill_eval_nll(Qwen4SpecEngine* E, const int32_t* toks, int len,
                         double* out_sum_nll, float* out_last_top5_vals, int32_t* out_last_top5_ids) {
    if (!E || !toks || len <= 0 || len >= E->max_seq) return -1;
    for (int i = 0; i < len; ++i) {
        if (!is_valid_tok(toks[i])) return -1;
    }
    if (!E->fn_lm_full_logits) {
        fprintf(stderr, "q4s_prefill_eval_nll: lm_head_full_logits_f32 missing in kernels_ops_sm86.cubin\n");
        return -1;
    }
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    E->set_l2_pin(false);
    q4s_reset(E);

    constexpr int ROW_CHUNK = 16;
    std::vector<float> h_logits((size_t)ROW_CHUNK * VOCAB_SIZE);
    double sum_nll = 0.0;
    float top5_v[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t top5_i[5] = {0, 0, 0, 0, 0};

    auto eval_hidden_block = [&](CUdeviceptr hid_f16, int start_global, int n_rows) {
        for (int r0 = 0; r0 < n_rows; r0 += ROW_CHUNK) {
            int B = std::min(ROW_CHUNK, n_rows - r0);
            CUdeviceptr xr = hid_f16 + (uint64_t)r0 * 4096ULL;
            E->launch_lm_head_full_logits(xr, E->db_lm_approx, (uint32_t)B);
            CU_CHECK(cuMemcpyDtoHAsync(h_logits.data(), E->db_lm_approx, (uint64_t)B * VOCAB_SIZE * 4ULL, E->stream));
            CU_CHECK(cuStreamSynchronize(E->stream));

            std::vector<double> row_nll((size_t)B, 0.0);
            int n_thr = std::min(B, 8);
            auto worker = [&](int tid) {
                for (int b = tid; b < B; b += n_thr) {
                    int gpos = start_global + r0 + b;
                    bool need_nll = (gpos + 1 < len);
                    bool need_top5 = (gpos == len - 1) && (out_last_top5_vals || out_last_top5_ids);
                    if (!need_nll && !need_top5) continue;
                    const float* row = h_logits.data() + (size_t)b * VOCAB_SIZE;
                    float mx = -INFINITY;
                    for (uint32_t v = 0; v < VOCAB_SIZE; ++v) {
                        if (row[v] > mx) mx = row[v];
                    }
                    double se = 0.0;
                    for (uint32_t v = 0; v < VOCAB_SIZE; ++v) {
                        se += exp((double)row[v] - (double)mx);
                    }
                    double lse = (double)mx + log(se);
                    if (need_nll) {
                        int32_t tgt = toks[gpos + 1];
                        row_nll[(size_t)b] = lse - (double)row[tgt];
                    }
                    if (need_top5) {
                        float bv[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
                        uint32_t bi[5] = {VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE, VOCAB_SIZE};
                        for (uint32_t v = 0; v < VOCAB_SIZE; ++v) {
                            float val = row[v];
                            if (val > bv[4] || (val == bv[4] && v < bi[4])) {
                                int ins = 4;
                                while (ins > 0 && (val > bv[ins - 1] || (val == bv[ins - 1] && v < bi[ins - 1]))) {
                                    bv[ins] = bv[ins - 1];
                                    bi[ins] = bi[ins - 1];
                                    --ins;
                                }
                                bv[ins] = val;
                                bi[ins] = v;
                            }
                        }
                        for (int k = 0; k < 5; ++k) {
                            top5_v[k] = (float)((double)bv[k] - lse);
                            top5_i[k] = (int32_t)bi[k];
                        }
                    }
                }
            };
            if (n_thr <= 1) {
                worker(0);
            } else {
                std::vector<std::thread> ths;
                ths.reserve((size_t)n_thr);
                for (int t = 0; t < n_thr; ++t) ths.emplace_back(worker, t);
                for (auto& th : ths) th.join();
            }
            // Strict ascending reduction order across rows for bitwise determinism
            for (int b = 0; b < B; ++b) sum_nll += row_nll[(size_t)b];
        }
    };

    int p = 0;
    while (p < len) {
        int rem = len - p;
        bool use_pf = E->prefill_ready && E->d_prefill_arena && (rem >= 64) && (E->dense_w4 == 0);
        if (use_pf) {
            int chunk = std::min(E->max_m_prefill, (rem / 64) * 64);
            E->run_target_prefill(toks + p, (uint32_t)chunk, (uint32_t)p, false, false, false, /*need_all_final_hc=*/true);
            eval_hidden_block(E->pf_mixed, p, chunk);
            E->commit_batch_state(toks + p, (uint32_t)chunk, (uint32_t)chunk);
            p += chunk;
        } else {
            int chunk = std::min(E->dense_w4 > 0 ? 16 : MAX_M, rem);
            E->run_target_batch(toks + p, (uint32_t)chunk, (uint32_t)p, false, false, nullptr, false, false);
            eval_hidden_block(E->db_mixed, p, chunk);
            E->commit_batch_state(toks + p, (uint32_t)chunk, (uint32_t)chunk);
            p += chunk;
        }
    }
    CU_CHECK(cuStreamSynchronize(E->stream));

    if (out_sum_nll) *out_sum_nll = sum_nll;
    if (out_last_top5_vals) for (int k = 0; k < 5; ++k) out_last_top5_vals[k] = top5_v[k];
    if (out_last_top5_ids) for (int k = 0; k < 5; ++k) out_last_top5_ids[k] = top5_i[k];
    return 0;
}

int q4s_generate(
    Qwen4SpecEngine* E, const int32_t* prompt_ids, int prompt_len, int max_new,
    int mode, int max_k, int enable_lookup, int mtp_vocab_nt,
    int32_t* out_ids, SpecStats* stats
) {
    if (!E || !prompt_ids || !out_ids || prompt_len <= 0 || max_new <= 0 || prompt_len >= E->max_seq) return -1;
    int reserve = (mode != 0) ? SPEC_RESERVE : 0;
    if ((int64_t)prompt_len + (int64_t)max_new + (int64_t)reserve > (int64_t)E->max_seq) return -1;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    SpecStats st{};
    bool use_mtp = (mode == 1);
    bool use_df = (mode == 3) && E->df.loaded;
    uint32_t vnt = (mtp_vocab_nt > 0 && (uint32_t)mtp_vocab_nt <= VOCAB_NT) ? (uint32_t)mtp_vocab_nt : VOCAB_NT;

    int32_t tok = q4s_prefill_ex(E, prompt_ids, prompt_len, use_mtp, &st.prefill_ms, use_df);
    if (tok < 0) return -1;
    out_ids[0] = tok;
    int n = 1;
    if (is_eos_tok(tok) || max_new <= 1) {
        st.total_tokens = n;
        if (stats) *stats = st;
        return n;
    }

    struct ScopedGenState {
        Qwen4SpecEngine* E;
        ScopedGenState(Qwen4SpecEngine* e, bool skip_idx) : E(e) {
            E->skip_qsa_idx = skip_idx;
            E->stat_full7 = 0; E->stat_off_spine = 0; E->stat_short_steps = 0; E->stat_full_steps = 0;
            E->set_l2_pin(true);
        }
        ~ScopedGenState() { E->skip_qsa_idx = false; }
    } gen_guard(E, ((E->opt9_mask & 0x1000) != 0) && (prompt_len + max_new + reserve < (int)QSA_SPARSE_CUTOFF));

    auto t_dec0 = std::chrono::high_resolution_clock::now();

    if (mode == 0) {
        // B=1 decode: cached CUDA graph per parity when dense (cur_pos + 1 < 2052), direct when sparse!
        E->ensure_b1_graph(E->state_parity);
        CU_CHECK(cuMemcpyHtoDAsync(E->d_tok, &tok, 4, E->stream));
        CU_CHECK(cuStreamSynchronize(E->stream));
        bool proj_idx = E->has_qsa_idx && E->fn_qsa_idx_prep != nullptr;
        bool can_sparse = proj_idx && (E->use_sparse_qsa != 0) && E->fn_qsa_idx_topk && E->fn_pf_qsa_fa2;

        t_dec0 = std::chrono::high_resolution_clock::now();
        for (int i = 1; i < max_new; ++i) {
            if (E->cur_pos + 1 >= E->max_seq) break;
            uint32_t step_pos = (uint32_t)E->cur_pos;
            bool sparse_now = can_sparse && (step_pos + 1u >= QSA_SPARSE_CUTOFF);
            if ((step_pos + 1u >= QSA_SPARSE_CUTOFF) && (E->use_sparse_qsa != 0) && !sparse_now && !E->warned_missing_sparse) {
                fprintf(stderr, "Warning: B=1 decode reached pos=%u >= %u without sparse QSA kernels; running dense\n",
                        step_pos + 1u, QSA_SPARSE_CUTOFF);
                E->warned_missing_sparse = true;
            }
            if (sparse_now) {
                E->enqueue_b1_step(true, true, true, step_pos);
            } else {
                CU_CHECK(cuGraphLaunch(E->graph_exec_p[E->state_parity], E->stream));
                if (proj_idx) {
                    for (int l = 3; l < 40; l += 4) {
                        int qi = E->layers[l].qsa_idx;
                        E->run_qsa_idx_compress(l, E->d_b1_idx_raw[qi], E->db_idx_q, E->d_idx_k_partial[qi], 1u, step_pos, 1u);
                    }
                }
            }
            tok = E->read_b1_tok_checked(E->d_mixed);
            E->cur_pos++;
            E->last_tok = tok;
            out_ids[n++] = tok;
            st.verify_steps++;
            if (is_eos_tok(tok)) break;
        }
    } else {
        std::vector<int32_t> cand(MAX_M), tgt(MAX_M);
        std::vector<int32_t> full_seq(prompt_ids, prompt_ids + prompt_len);
        full_seq.push_back(tok);

        while (n < max_new) {
            if (E->cur_pos + 1 >= E->max_seq) break;
            if (use_df && E->df_ctx_len >= E->max_seq) break;
            int max_seq_rem = E->max_seq - 1 - E->cur_pos;
            if (max_seq_rem <= 0) break;
            int rem = std::min(max_new - n, max_seq_rem);
            int k_draft = 0;
            bool used_standalone_lookup = false;
            bool used_merged_lookup = false;
            int draft_prefix_k = 0;
            int lk_src_next = -1;
            bool lk_from_followed = false;

            // 1. Standalone spec-lookup-places (followed cursor or strong global anchor)
            if (enable_lookup) {
                int max_lk = std::min(MAX_M - 1, rem);
                k_draft = E->suffix_lookup_draft(full_seq, max_lk, cand.data() + 1, &lk_src_next, &lk_from_followed);
                if (k_draft > 0) used_standalone_lookup = true;
            }

            // 2a. DFlash2 parallel 7-token drafter (tree or chain with on-device bucket trimming)
            bool use_tree_step = false;
            uint32_t tree_m = 0u;
            uint32_t h_tree_toks[16] = {}, h_tree_parent[16] = {};
            if (k_draft == 0 && use_df && max_k > 0) {
                E->flush_df_pending();
                uint32_t tm_cap = (uint32_t)std::max(2, std::min(16, E->tree_m_max));
                if (E->tree_spec && E->has_tree_spec && max_k >= 7 && rem >= 2 &&
                    (uint32_t)E->cur_pos + tm_cap < QSA_SPARSE_CUTOFF && E->cur_pos + (int)tm_cap <= E->max_seq) {
                    bool use_short = E->has_df_short && ((E->opt9_mask & 0x100) != 0);
                    if (use_short && E->lm_short_k_alloc > 32u) {
                        int32_t hi_lim = (int32_t)(E->lm_short_k_alloc - 32u);
                        int scan0 = std::max(0, (int)full_seq.size() - 16);
                        for (int si = scan0; si < (int)full_seq.size(); ++si) {
                            int32_t tv = full_seq[(size_t)si];
                            if (tv >= hi_lim && tv < (int32_t)EOS_TOK_0) { use_short = false; break; }
                        }
                    }
                    if (use_short) E->stat_short_steps++; else E->stat_full_steps++;
                    tree_m = E->run_df_draft_tree(tok, (uint32_t)E->df_ctx_len, tm_cap, (uint32_t)E->tree_max_branches,
                                                  h_tree_toks, h_tree_parent, use_short);
                    use_tree_step = (tree_m >= 2u);
                    if (use_tree_step && enable_lookup) {
                        // Check suffix lookup merge behind the tree's primary spine (DFS preorder: 1, 2, ..., spine_k)
                        cand[0] = tok;
                        int spine_k = 0;
                        while ((uint32_t)(spine_k + 1) < tree_m && h_tree_parent[spine_k + 1] == (uint32_t)spine_k && spine_k < rem) {
                            cand[1 + spine_k] = (int32_t)h_tree_toks[spine_k + 1];
                            spine_k++;
                            if (is_eos_tok(cand[spine_k])) break;
                        }
                        if (spine_k > 0 && !is_eos_tok(cand[spine_k])) {
                            int k_merge = E->merge_lookup_behind_draft(full_seq, cand.data(), spine_k, rem,
                                                                       &draft_prefix_k, &lk_src_next, &lk_from_followed);
                            bool guard_ok = ((E->opt9_mask & 0x4000) == 0) || lk_from_followed || (k_merge >= 4);
                            if (k_merge > 0 && guard_ok) {
                                k_draft = draft_prefix_k + k_merge;
                                used_merged_lookup = true;
                                use_tree_step = false;
                            }
                        }
                    }
                    if (!use_tree_step && k_draft == 0) {
                        k_draft = 0;
                    }
                } else if (E->cur_pos + 8 < E->max_seq) {
                    int32_t d7[7];
                    int k_trim = E->run_df_draft_7(tok, (uint32_t)E->df_ctx_len, d7);
                    int k_full = std::min({max_k, 7, rem});
                    int k_lim = (enable_lookup && E->followed_pos >= 0 && E->steps_since_copy <= 8)
                                    ? k_full
                                    : std::min(k_full, k_trim);
                    for (int d = 0; d < k_lim; ++d) {
                        cand[1 + d] = d7[d];
                        k_draft = d + 1;
                        if (is_eos_tok(d7[d])) break;
                    }
                    // Merge suffix lookup behind the drafter's tokens (spec-lookup-places)
                    if (enable_lookup && k_draft > 0 && !is_eos_tok(cand[k_draft])) {
                        int k_merge = E->merge_lookup_behind_draft(full_seq, cand.data(), k_draft, rem,
                                                                   &draft_prefix_k, &lk_src_next, &lk_from_followed);
                        if (k_merge > 0) {
                            k_draft = draft_prefix_k + k_merge;
                            used_merged_lookup = true;
                        }
                    }
                    if (!used_merged_lookup && k_draft > k_trim) {
                        k_draft = k_trim;
                    }
                }
            }

            // 2b. Native Qwen4 MTP drafter (single-sync multi-step loop)
            if (k_draft == 0 && use_mtp && max_k > 0) {
                if (!E->mtp_pend_toks.empty()) {
                    int pt = (int)E->mtp_pend_toks.size();
                    for (int off = 0; off < pt; off += MAX_M) {
                        int ch = std::min(MAX_M, pt - off);
                        E->run_mtp_step(E->mtp_pend_toks.data() + off, E->dm_pend_hid + (uint64_t)off * 32768ULL,
                                        (uint32_t)ch, (uint32_t)(E->mtp_pend_pos0 + off), false);
                    }
                    E->mtp_pend_toks.clear();
                }
                int mtp_room = std::max(0, E->max_seq - 1 - E->mtp_pos);
                int k_want = std::min({E->choose_adaptive_k(std::min(max_k, 8)), rem, mtp_room});
                if (k_want > 0) {
                    int32_t d_out[8] = {};
                    E->run_mtp_b1_multi(tok, (uint32_t)E->mtp_pos, k_want, vnt, d_out);
                    for (int d = 0; d < k_want; ++d) {
                        cand[1 + d] = d_out[d];
                        k_draft = d + 1;
                        if (is_eos_tok(d_out[d])) break;
                    }
                    // Merge suffix lookup behind MTP's tokens
                    if (enable_lookup && k_draft > 0 && !is_eos_tok(cand[k_draft])) {
                        int k_merge = E->merge_lookup_behind_draft(full_seq, cand.data(), k_draft, rem,
                                                                   &draft_prefix_k, &lk_src_next, &lk_from_followed);
                        if (k_merge > 0) {
                            k_draft = draft_prefix_k + k_merge;
                            used_merged_lookup = true;
                        }
                    }
                }
            }

            uint32_t pos0 = (uint32_t)E->cur_pos;
            int acc_drafts = 0;
            int n_acc = 1;
            if (use_tree_step) {
                uint32_t M = tree_m;
                if ((int64_t)pos0 + (int64_t)M > (int64_t)E->max_seq) break;
                int32_t tree_tgt[16];
                E->run_target_tree(M, pos0, tree_tgt);
                uint32_t win_path[16];
                int32_t win_toks[16];
                int wn = 0;
                uint32_t cur = 0u;
                bool off_spine = false;
                while (wn < 16) {
                    win_path[wn] = cur;
                    if (cur != (uint32_t)wn) off_spine = true;
                    int32_t pred = tree_tgt[cur];
                    win_toks[wn++] = pred;
                    if (n + wn >= max_new || is_eos_tok(pred)) break;
                    uint32_t nxt = 0xFFFFFFFFu;
                    for (uint32_t c = cur + 1u; c < M; ++c) {
                        if (h_tree_parent[c] == cur && (int32_t)h_tree_toks[c] == pred) { nxt = c; break; }
                    }
                    if (nxt == 0xFFFFFFFFu) break;
                    cur = nxt;
                }
                for (int i = 0; i < wn; ++i) tgt[i] = win_toks[i];
                n_acc = wn;
                acc_drafts = wn - 1;
                k_draft = (int)M - 1;
                if (off_spine) E->stat_off_spine++;
                if (acc_drafts >= 7) E->stat_full7++;
                E->commit_tree_state(h_tree_toks, win_path, (uint32_t)n_acc, off_spine);
            } else {
                cand[0] = tok;
                uint32_t M = (uint32_t)(1 + k_draft);
                if ((int64_t)pos0 + (int64_t)M > (int64_t)E->max_seq) break;

                // 3. Deterministic target verify on cand[0..M-1]
                E->run_target_batch(cand.data(), M, pos0, true, true, tgt.data(), use_df, use_mtp);

                // 4. Exact greedy verification
                while (acc_drafts < k_draft && tgt[acc_drafts] == cand[1 + acc_drafts]) {
                    acc_drafts++;
                }
                n_acc = acc_drafts + 1;
                E->commit_batch_state(cand.data(), M, (uint32_t)n_acc);
            }

            // Update stats & spec-lookup-places cursor
            st.verify_steps++;
            st.total_drafted += k_draft;
            st.total_accepted += acc_drafts;

            if (used_standalone_lookup || used_merged_lookup) {
                int lk_acc = used_standalone_lookup ? acc_drafts : std::max(0, acc_drafts - draft_prefix_k);
                int lk_tried = used_standalone_lookup ? k_draft : (k_draft - draft_prefix_k);
                if (used_standalone_lookup || lk_acc > 0) {
                    st.lookup_steps++;
                    st.lookup_accepted += lk_acc;
                }
                if (lk_acc >= 3) {
                    bool continued = lk_from_followed && (E->followed_pos >= 0);
                    E->followed_streak = continued ? (E->followed_streak + lk_acc) : lk_acc;
                    E->followed_pos = lk_src_next + lk_acc;
                    E->steps_since_copy = 0;
                    if (lk_acc == lk_tried && lk_tried >= 63) E->consec_full_63++;
                    else if (lk_acc < 60) E->consec_full_63 = 0;
                    bool allow127 = (E->consec_full_63 >= 2);
                    if (lk_acc == lk_tried && lk_tried >= 8) {
                        int nxt = (E->cur_copy_k == 63) ? 95 : (E->cur_copy_k * 2 + 1);
                        E->cur_copy_k = snap_copy_bucket(nxt, allow127);
                    } else {
                        // Record completed copy run length (mean guides future bucket sizing, fixing json:40!)
                        E->run_len_sum += E->followed_streak;
                        E->run_len_cnt++;
                        int mean_run = E->run_len_sum / E->run_len_cnt;
                        E->cur_copy_k = snap_copy_bucket(std::max(15, mean_run + 4), allow127);
                    }
                } else {
                    if (used_standalone_lookup && E->followed_streak > 0) {
                        E->run_len_sum += E->followed_streak;
                        E->run_len_cnt++;
                        E->followed_streak = 0;
                    }
                    E->cur_copy_k = 15;
                    E->consec_full_63 = 0;
                    E->steps_since_copy++;
                }
            } else {
                E->steps_since_copy++;
                if (E->steps_since_copy > 8) {
                    if (E->followed_streak > 0) {
                        E->run_len_sum += E->followed_streak;
                        E->run_len_cnt++;
                        E->followed_streak = 0;
                    }
                    E->followed_pos = -1;
                }
            }

            if (use_mtp && !used_standalone_lookup) {
                int mtp_k = used_merged_lookup ? draft_prefix_k : k_draft;
                int mtp_acc = std::min(acc_drafts, mtp_k);
                for (int d = 0; d < mtp_k && d < 8; ++d) {
                    if (d < mtp_acc) E->q_ema[d] = 0.8f * E->q_ema[d] + 0.2f * 1.0f;
                    else if (d == mtp_acc) E->q_ema[d] = 0.8f * E->q_ema[d] + 0.2f * 0.0f;
                }
                if (mtp_k > 0 && mtp_acc == mtp_k) E->consec_full_acc++;
                else E->consec_full_acc = 0;
            }

            bool hit_eos = false;
            for (int i = 0; i < n_acc && n < max_new; ++i) {
                int32_t emitted = tgt[i];
                out_ids[n++] = emitted;
                full_seq.push_back(emitted);
                tok = emitted;
                E->last_tok = tok;
                if (is_eos_tok(emitted)) { hit_eos = true; break; }
            }
            if (hit_eos || n >= max_new) break;

            // Sync DFlash2 context KV (lazy during standalone lookup; flush before next draft)
            if (use_df) {
                if (used_standalone_lookup && E->df_pend_cnt + n_acc <= 512) {
                    if (E->df_pend_cnt == 0) E->df_pend_pos0 = (int)pos0;
                    CU_CHECK(cuMemcpyDtoDAsync(E->df_pend_taps + (uint64_t)E->df_pend_cnt * 10240ULL * 2ULL,
                                               E->db_df_taps, (uint64_t)n_acc * 10240ULL * 2ULL, E->stream));
                    E->df_pend_cnt += n_acc;
                } else {
                    E->flush_df_pending();
                    E->run_df_ctx_append(E->db_df_taps, (uint32_t)n_acc, pos0);
                }
                E->df_ctx_len = (int)pos0 + n_acc;
            }

            // Sync MTP KV cache (lazy during standalone lookup; flush before next MTP draft)
            if (use_mtp) {
                if (used_standalone_lookup && (int)E->mtp_pend_toks.size() + n_acc <= 510) {
                    if (E->mtp_pend_toks.empty()) E->mtp_pend_pos0 = (int)pos0 - 1;
                    int idx0 = (int)E->mtp_pend_toks.size();
                    E->mtp_pend_toks.push_back(cand[0]);
                    CU_CHECK(cuMemcpyDtoDAsync(E->dm_pend_hid + (uint64_t)idx0 * 32768ULL, E->dm_last_hid, 32768, E->stream));
                    if (n_acc > 1) {
                        for (int j = 1; j < n_acc; ++j) E->mtp_pend_toks.push_back(cand[j]);
                        CU_CHECK(cuMemcpyDtoDAsync(E->dm_pend_hid + (uint64_t)(idx0 + 1) * 32768ULL,
                                                   E->db_x4_post_l39, (uint64_t)(n_acc - 1) * 32768ULL, E->stream));
                    }
                } else {
                    if (!E->mtp_pend_toks.empty()) {
                        int pt = (int)E->mtp_pend_toks.size();
                        for (int off = 0; off < pt; off += MAX_M) {
                            int ch = std::min(MAX_M, pt - off);
                            E->run_mtp_step(E->mtp_pend_toks.data() + off, E->dm_pend_hid + (uint64_t)off * 32768ULL,
                                            (uint32_t)ch, (uint32_t)(E->mtp_pend_pos0 + off), false);
                        }
                        E->mtp_pend_toks.clear();
                    }
                    if (used_standalone_lookup || k_draft == 0) {
                        E->run_mtp_step(cand.data(), E->dm_last_hid, 1u, pos0 - 1u, false);
                    }
                    if (n_acc > 1) {
                        E->run_mtp_step(cand.data() + 1, E->db_x4_post_l39, (uint32_t)(n_acc - 1), pos0, false);
                    }
                }
                CU_CHECK(cuMemcpyDtoDAsync(E->dm_last_hid, E->db_x4_post_l39 + (uint64_t)(n_acc - 1) * 32768ULL, 32768, E->stream));
                E->mtp_pos = (int)pos0 + n_acc - 1;
            }
        }
    }

    auto t_dec1 = std::chrono::high_resolution_clock::now();
    st.decode_ms = std::chrono::duration<float, std::milli>(t_dec1 - t_dec0).count();
    st.total_tokens = n;
    if (stats) *stats = st;
    return n;
}

void q4s_debug_batch(Qwen4SpecEngine* E, const int32_t* toks, int M,
                     float* out_l0_aout, float* out_l1_ain, float* out_l3_aout, float* out_hf, int32_t* out_toks,
                     float* out_prof_10) {
    if (!E || !toks || M <= 0 || M > MAX_M || M >= E->max_seq) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    uint32_t uM = (uint32_t)M, m_blks = (uM + 15u) / 16u, u0 = 0u, u1 = 1u, kt16 = 16u, kt32 = 32u, ks8 = 8u, sk4 = 4u;
    uint32_t nt_qkvz = 1536u, nt_out = 256u, nt_qsa_qkv = 1152u, nt_ple = 1280u, nt_idx = 80u, nt_lm = VOCAB_NT, n_lm = VOCAB_SIZE, pos0 = 0u;
    int fp32 = E->prefill_fp32 ? 1 : 0;
    bool use_pf_wide = (uM >= 96u) && E->prefill_ready && (E->verify_use_pf != 0);
    bool use_pf_out = (uM >= 96u) && E->prefill_ready && (E->verify_use_pf != 0);
    bool use_pf_moe = (uM >= 96u) && E->prefill_ready && (E->verify_use_pf != 0);
    bool proj_idx = E->has_qsa_idx && E->fn_qsa_idx_prep != nullptr;
    bool moe_combined = false;

    auto cp_f32 = [&](CUdeviceptr p, float* d, int row, int dim) {
        if (!d) return;
        CU_CHECK(cuStreamSynchronize(E->stream));
        CU_CHECK(cuMemcpyDtoH(d, p + (uint64_t)row * (uint64_t)dim * 4ULL, (uint64_t)dim * 4ULL));
    };
    auto cp_f16 = [&](CUdeviceptr p, float* d, int row, int dim) {
        if (!d) return;
        std::vector<uint16_t> h((size_t)dim);
        CU_CHECK(cuStreamSynchronize(E->stream));
        CU_CHECK(cuMemcpyDtoH(h.data(), p + (uint64_t)row * (uint64_t)dim * 2ULL, (uint64_t)dim * 2ULL));
        for (int i = 0; i < dim; ++i) {
            uint16_t x = h[(size_t)i]; uint32_t s = (x >> 15) & 1u, e = (x >> 10) & 31u, m = x & 1023u, f;
            if (e == 0) { if (m) { float v = ldexpf((float)m, -24); d[i] = s ? -v : v; continue; } f = (s << 31); }
            else if (e == 31) f = (s << 31) | 0x7f800000u | (m << 13);
            else f = (s << 31) | ((e + 112u) << 23) | (m << 13);
            memcpy(&d[i], &f, 4);
        }
    };
    CU_CHECK(cuMemcpyHtoDAsync(E->db_toks, toks, (uint64_t)uM * 4ULL, E->stream));
    CU_CHECK(cuMemcpyHtoDAsync(E->d_pos, &pos0, 4, E->stream));
    { void* a[] = {&E->d_embed_w, &E->d_embed_s, &E->d_embed_s2, &E->db_toks, &E->db_x4}; E->launch(E->b_embed, uM, 256u, a); }
    double pf[10] = {0};
    CUevent e0 = nullptr, e1 = nullptr; CU_CHECK(cuEventCreate(&e0, 0)); CU_CHECK(cuEventCreate(&e1, 0));
    auto T = [&](int id, auto&& fn) {
        CU_CHECK(cuEventRecord(e0, E->stream)); fn(); CU_CHECK(cuEventRecord(e1, E->stream)); CU_CHECK(cuEventSynchronize(e1));
        float dt = 0; CU_CHECK(cuEventElapsedTime(&dt, e0, e1)); pf[id] += dt;
    };
    for (int l = 0; l < 40; ++l) {
        LayerPtrs& L = E->layers[l];
        if (l == 1) {
            T(0, [&]() {
                if (!moe_combined) {
                    void* a_cb[] = {&E->db_x4, &E->db_block_out, &E->db_inj, &L.ahc_norm, &E->db_xn, &u1, &E->db_hc_raw};
                    E->launch(E->b_hc_cn, 4u, 256u, a_cb, uM);
                }
                void* a_pl[] = {&E->d_ple_ptrs, &E->db_toks, &E->d_ple_hist, &E->d_ple_mult, &E->d_ple_sizes, &E->d_ple_offs, &E->ple_scale, &E->eos_id, &E->db_ple_emb};
                E->launch(E->b_ple_lookup, 16u, 128u, a_pl, uM);
                if (use_pf_wide) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr px = E->maybe_pow2_shift(E->db_ple_emb, E->db_xshift, E->db_shift, uM, 2048u, 128.0f, fp32, sh);
                    E->launch_pf_gemm_w8(E->d_ple_kv_w, E->d_ple_kv_s, px, E->db_qkvz, sh, uM, 10240u, 2048u, 10240u, fp32);
                } else {
                    void* a_kv[] = {&E->d_ple_kv_w, &E->d_ple_kv_s, &E->db_ple_emb, &E->db_qkvz, &uM, &nt_ple, &kt16, &u0};
                    E->launch(E->b_gemm_w8, 320u, 128u, a_kv, m_blks);
                }
                void* a_pg[] = {&E->db_x4, &E->db_qkvz, &E->d_ple_nk, &E->d_ple_nq, &E->d_ple_nc, &E->d_ple_conv1d, &E->d_ple_conv_st, &E->d_ple_conv_end, &uM};
                E->launch(E->b_ple_gate_conv, 4u, 256u, a_pg);
            });
        }
        uint32_t dc = (l == 0 || l == 1 || moe_combined) ? 0u : 1u;
        T(1, [&]() { E->run_hc_batch(uM, E->db_x4, E->db_block_out, E->db_inj, L.ahc_norm, L.ahc_dw, L.ahc_ds, L.ahc_uw, L.ahc_us, E->db_mixed, dc, 33u); });
        if (l == 1) cp_f16(E->db_mixed, out_l1_ain, M - 1, 2048);
        if (L.is_gdn) {
            int gi = L.gdn_idx;
            T(2, [&]() {
                if (use_pf_wide) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr mx = E->maybe_pow2_shift(E->db_mixed, E->db_xshift, E->db_shift, uM, 2048u, 128.0f, fp32, sh);
                    E->launch_pf_gemm_w4(L.gdn_qkvz_w, L.gdn_qkvz_s, mx, E->db_qkvz, sh, uM, 12288u, 2048u, fp32);
                } else {
                    void* a[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &E->db_mixed, &E->db_qkvz, &uM, &nt_qkvz, &kt16};
                    E->launch(E->b_gemm_w4, 384u, 128u, a, m_blks);
                }
            });
            T(3, [&]() {
                void* a1[] = {&E->db_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &E->db_qkvz, &L.gdn_conv1d,
                              &E->d_gdn_conv[gi], &E->d_gdn_conv_end[gi], &E->d_sav_q[0], &E->d_sav_k[0], &E->d_sav_v[0], &E->d_sav_dec[0], &E->d_sav_bet[0], &uM};
                E->launch(E->b_gdn_pre, 96u, 128u, a1);
                E->run_gdn_recur(E->d_gdn_state[gi], E->d_gdn_state_end[gi], E->d_sav_q[0], E->d_sav_k[0], E->d_sav_v[0], E->d_sav_dec[0], E->d_sav_bet[0], E->db_gdn_core_o, uM);
                void* a3[] = {&E->db_gdn_core_o, &E->db_qkvz, &L.gdn_norm, &E->db_attn_f16, &E->db_block_out};
                E->launch(E->b_gdn_gnorm, 32u, 128u, a3, uM);
            });
            T(4, [&]() {
                if (use_pf_out) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr ax = E->maybe_pow2_shift(E->db_attn_f16, E->db_attn_f16, E->db_shift, uM, 4096u, 128.0f, fp32, sh);
                    E->launch_pf_gemm_w4(L.gdn_out_w, L.gdn_out_s, ax, E->db_block_out, sh, uM, 2048u, 4096u, fp32);
                } else {
                    E->run_gemm_w4_sk_det(L.gdn_out_w, L.gdn_out_s, E->db_attn_f16, E->db_block_out, uM, nt_out, kt32, ks8, sk4, false);
                }
            });
        } else {
            int qi = L.qsa_idx;
            T(5, [&]() {
                if (use_pf_wide) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr mx = E->maybe_pow2_shift(E->db_mixed, E->db_xshift, E->db_shift, uM, 2048u, 128.0f, fp32, sh);
                    E->launch_pf_gemm_w8(L.qsa_qkv_w, L.qsa_qkv_s, mx, E->db_qkvz, sh, uM, 9216u, 2048u, 9216u, fp32);
                } else {
                    void* a1[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &E->db_mixed, &E->db_qkvz, &uM, &nt_qsa_qkv, &kt16, &u0};
                    E->launch(E->b_gemm_w8, 288u, 128u, a1, m_blks);
                }
                if (proj_idx) {
                    CUdeviceptr iraw = E->d_sav_idx_raw[qi];
                    void* ai[] = {&L.qsa_idx_w, &L.qsa_idx_s, &E->db_mixed, &iraw, &uM, &nt_idx, &kt16, &u0};
                    E->launch(E->b_gemm_w8, 20u, 128u, ai, m_blks);
                }
                void* a2[] = {&E->db_qkvz, &L.qsa_qn, &L.qsa_kn, &E->d_cos, &E->d_sin, &E->d_pos, &E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[qi], &E->d_kv_v[qi]};
                E->launch(E->b_qsa_pre, 20u, 256u, a2, uM);
                if (uM >= 16u && E->b_qsa_attn_mma) {
                    void* a3[] = {&E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[qi], &E->d_kv_v[qi], &E->d_pos, &E->db_attn_f16, &E->db_block_out, &uM};
                    E->launch(E->b_qsa_attn_mma, 2u, 128u, a3, (uM + 1u) / 2u);
                } else {
                    void* a3[] = {&E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[qi], &E->d_kv_v[qi], &E->d_pos, &E->db_attn_f16, &E->db_block_out};
                    E->launch(E->b_qsa_attn, 16u, 256u, a3, uM);
                }
                if (use_pf_out) {
                    CUdeviceptr sh = 0ULL;
                    CUdeviceptr ax = E->maybe_pow2_shift(E->db_attn_f16, E->db_attn_f16, E->db_shift, uM, 4096u, 128.0f, fp32, sh);
                    E->launch_pf_gemm_w8(L.qsa_o_w, L.qsa_o_s, ax, E->db_block_out, sh, uM, 2048u, 4096u, 2048u, fp32);
                } else {
                    E->run_gemm_w8_sk_det(L.qsa_o_w, L.qsa_o_s, E->db_attn_f16, E->db_block_out, uM, nt_out, kt32, ks8, sk4, false);
                }
            });
        }
        if (l == 0) cp_f32(E->db_block_out, out_l0_aout, M - 1, 2048);
        if (l == 3) cp_f32(E->db_block_out, out_l3_aout, M - 1, 2048);
        T(1, [&]() { E->run_hc_batch(uM, E->db_x4, E->db_block_out, E->db_inj, L.mhc_norm, L.mhc_dw, L.mhc_ds, L.mhc_uw, L.mhc_us, E->db_mixed, 1u, 33u); });
        if (use_pf_moe) {
            T(7, [&]() { E->run_moe_batch_pf(uM, L, fp32); });
            moe_combined = true;
        } else {
            T(7, [&]() {
                E->run_moe_batch_det(uM, E->db_mixed, E->db_block_out, L.router_w, L.sh_gate_w, L.sh_gu_w, L.sh_gu_s, L.sh_d_w, L.sh_d_s,
                                     L.w13_w, L.w13_s, L.w13_s2g, L.w13_s2u, L.w2_w, L.w2_s, L.w2_s2);
            });
            moe_combined = false;
        }
    }
    T(1, [&]() {
        uint32_t fdc = moe_combined ? 0u : 1u, nt32 = 32u, kt64 = 64u, ks2 = 2u, sk32 = 32u, sn256 = 256u;
        void* a0[] = {&E->db_x4, &E->db_block_out, &E->db_inj, &E->d_fhc_norm, &E->db_xn, &fdc, &E->db_hc_raw};
        E->launch(E->b_hc_cn, 4u, 256u, a0, uM);
        E->run_gemm_w8_sk_det(E->d_fhc_dw, E->d_fhc_ds, E->db_xn, E->db_hc_raw, uM, nt32, kt64, ks2, sk32, false);
        void* a3[] = {&E->d_fhc_uw, &E->d_fhc_us, &E->db_hc_raw, &E->db_xn, &E->db_mixed, &E->db_inj, &uM, &sn256};
        E->launch(E->b_hc_up_mix_mma, 256u, 128u, a3, m_blks);
    });
    cp_f16(E->db_mixed, out_hf, M - 1, 2048);
    T(9, [&]() {
        void* a1[] = {&E->db_mixed, &E->db_lm_sumx, &E->db_lm_hnorm, &E->db_lm_bestkey, &E->db_lm_surv_ids}; E->launch(E->b_lm_prep, uM, 256u, a1);
        void* a2[] = {&E->d_lm_hi4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_bestkey, &uM, &nt_lm}; E->launch(E->b_lm_screen, 656u, 128u, a2, m_blks);
        void* a3[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_bestkey, &E->db_lm_tau}; E->launch(E->b_lm_tau, 1u, 32u, a3, uM);
        void* a4[] = {&E->db_lm_approx, &E->d_lm_rl2, &E->db_lm_hnorm, &E->db_lm_tau, &E->db_lm_surv_ids, &n_lm}; E->launch(E->b_lm_scan, 82u, 256u, a4, uM);
        void* a5[] = {&E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_surv_ids, &E->db_lm_bestkey, &uM, &nt_lm}; E->launch(E->b_lm_exact, 656u, 128u, a5, m_blks);
    });
    if (out_toks) {
        uint64_t bks[MAX_M];
        CU_CHECK(cuMemcpyDtoH(bks, E->db_lm_bestkey, (uint64_t)uM * 8ULL));
        for (uint32_t i = 0; i < uM; ++i) out_toks[i] = decode_bestkey_tok(bks[i]);
    }
    if (out_prof_10) for (int i = 0; i < 10; ++i) out_prof_10[i] = (float)pf[i];
    cuEventDestroy(e0); cuEventDestroy(e1);
}

float q4s_bench_verify_ms(Qwen4SpecEngine* E, const int32_t* toks, int M, int iters) {
    if (!E || !toks || M <= 0 || M > MAX_M || M >= E->max_seq || iters <= 0) return -1.0f;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    E->set_l2_pin(M <= 16);
    std::vector<int32_t> ot((size_t)M);
    E->run_target_batch(toks, (uint32_t)M, 0u, true, true, ot.data(), false, true);
    E->run_target_batch(toks, (uint32_t)M, 0u, true, true, ot.data(), false, true);
    CUevent e0 = nullptr, e1 = nullptr; CU_CHECK(cuEventCreate(&e0, 0)); CU_CHECK(cuEventCreate(&e1, 0));
    CU_CHECK(cuEventRecord(e0, E->stream));
    for (int i = 0; i < iters; ++i) {
        E->run_target_batch(toks, (uint32_t)M, 0u, true, true, nullptr, false, true);
    }
    CU_CHECK(cuEventRecord(e1, E->stream));
    CU_CHECK(cuEventSynchronize(e1));
    float ms = 0; CU_CHECK(cuEventElapsedTime(&ms, e0, e1));
    cuEventDestroy(e0); cuEventDestroy(e1);
    return ms / (float)iters;
}

float q4s_bench_dflash_ms(Qwen4SpecEngine* E, int ctx_len, int iters) {
    if (!E || !E->df.loaded || ctx_len < 0 || (int64_t)ctx_len + (int64_t)SPEC_RESERVE > (int64_t)E->max_seq || iters <= 0) return -1.0f;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    int32_t out7[7];
    E->run_df_draft_7(100, (uint32_t)ctx_len, out7);
    E->run_df_draft_7(100, (uint32_t)ctx_len, out7);
    CUevent e0 = nullptr, e1 = nullptr; CU_CHECK(cuEventCreate(&e0, 0)); CU_CHECK(cuEventCreate(&e1, 0));
    CU_CHECK(cuEventRecord(e0, E->stream));
    for (int i = 0; i < iters; ++i) {
        CU_CHECK(cuGraphLaunch(E->df_draft_graph, E->stream));
    }
    CU_CHECK(cuEventRecord(e1, E->stream));
    CU_CHECK(cuEventSynchronize(e1));
    float ms = 0; CU_CHECK(cuEventElapsedTime(&ms, e0, e1));
    cuEventDestroy(e0); cuEventDestroy(e1);
    return ms / (float)iters;
}

void q4s_set_bf_tune(Qwen4SpecEngine* E, int mask, int hc_sk, int df_trim, int verify_pf_min) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    if (mask >= 0) {
        auto opt = [&](const char* n) -> CUfunction {
            CUfunction f = nullptr;
            return (cuModuleGetFunction(&f, E->mod_batch, n) == CUDA_SUCCESS) ? f : nullptr;
        };
        auto req = [&](const char* n) -> CUfunction {
            CUfunction f = nullptr;
            CU_CHECK(cuModuleGetFunction(&f, E->mod_batch, n));
            return f;
        };
        E->batch_fast_mask = mask;
        E->b_gemm_w8 = ((mask & 0x001) && opt("gemm_w8_mma_db")) ? opt("gemm_w8_mma_db") : req("gemm_w8_mma");
        E->b_gemm_w4 = ((mask & 0x002) && opt("gemm_w4_mma_db")) ? opt("gemm_w4_mma_db") : req("gemm_w4_mma");
        E->b_gemm_w8_sk_part = ((mask & 0x004) && opt("gemm_w8_mma_sk_part_db")) ? opt("gemm_w8_mma_sk_part_db") : opt("gemm_w8_mma_sk_part");
        E->b_gemm_w4_sk_part = ((mask & 0x008) && opt("gemm_w4_mma_sk_part_db")) ? opt("gemm_w4_mma_sk_part_db") : opt("gemm_w4_mma_sk_part");
        E->b_moe_w13 = ((mask & 0x10000) && opt("moe_w13_dedup_mma_cs")) ? opt("moe_w13_dedup_mma_cs")
                     : (((mask & 0x010) && opt("moe_w13_dedup_mma_fast")) ? opt("moe_w13_dedup_mma_fast") : req("moe_w13_dedup_mma"));
        E->b_moe_w2_slots = ((mask & 0x20000) && opt("moe_w2_dedup_mma_slots_cs")) ? opt("moe_w2_dedup_mma_slots_cs")
                          : (((mask & 0x020) && opt("moe_w2_dedup_mma_slots_fast")) ? opt("moe_w2_dedup_mma_slots_fast") : opt("moe_w2_dedup_mma_slots"));
        E->b_gdn_recur_multi = ((mask & 0x040) && opt("gdn_delta_recur_multi_fast_bf16")) ? opt("gdn_delta_recur_multi_fast_bf16") : req("gdn_delta_recur_multi_bf16");
        if ((mask & 0x040) && opt("gdn_delta_recur_multi_fast_f32")) E->b_gdn_recur_multi_f32 = opt("gdn_delta_recur_multi_fast_f32");
        else {
            E->b_gdn_recur_multi_f32 = opt("gdn_delta_recur_multi_f32");
            if (!E->b_gdn_recur_multi_f32) E->b_gdn_recur_multi_f32 = opt("gdn_delta_recur_multi_fp32");
        }
        E->b_hc_up_sk = (mask & 0x080) ? opt("hc_up_mix_mma_sk") : nullptr;
        E->b_hc_cn_fused = (mask & 0x100) ? opt("hc_combine_norm_fused_batch") : nullptr;
        E->b_router_m16 = (mask & 0x200) ? opt("router_gemv_bf16_m16") : nullptr;
        E->b_router_tk_grp = (mask & 0x400) ? opt("router_topk8_and_group_m16") : nullptr;
        E->b_lm_screen_m8 = (mask & 0x800) ? opt("lm_head_screen_mma_m8_fast") : nullptr;
        E->b_lm_prep_list = (mask & 0x1000) ? opt("lm_head_prep_list_batch") : nullptr;
        E->b_lm_scan_list = (mask & 0x1000) ? opt("lm_head_rescore_scan_list_b") : nullptr;
        E->b_lm_refine_list = (mask & 0x1000) ? opt("lm_head_refine_list_b") : nullptr;
        E->b_lm_refine_cond = (mask & 0x1000) ? opt("lm_head_refine_mma_cond") : nullptr;
        E->b_gemm_w8_sk_fused = (mask & 0x2000) ? opt("gemm_w8_mma_sk_det_fused") : nullptr;
        E->b_hc_up_wave = (mask & 0x4000) ? opt("hc_up_mix_mma_wave") : nullptr;
        E->b_lm_screen_m16 = (mask & 0x8000) ? opt("lm_head_screen_mma_m16_fast") : nullptr;
    }
    if (hc_sk > 0) E->hc_sk = hc_sk;
    if (df_trim >= 0) E->df_trim_enabled = df_trim ? 1 : 0;
    if (verify_pf_min > 0) E->verify_pf_min = verify_pf_min;
    E->invalidate_graphs();
    if (E->df_draft_graph) { cuGraphExecDestroy(E->df_draft_graph); E->df_draft_graph = nullptr; }
}

void q4s_set_df_trim_costs(Qwen4SpecEngine* E, float c1, float c3, float c5, float c7) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    E->df_trim_c[0] = c1; E->df_trim_c[1] = c3; E->df_trim_c[2] = c5; E->df_trim_c[3] = c7;
    if (E->df_draft_graph) { cuGraphExecDestroy(E->df_draft_graph); E->df_draft_graph = nullptr; }
}

void q4s_set_hc_up_gx(Qwen4SpecEngine* E, int gx) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    E->hc_up_gx = std::max(1, std::min(256, gx));
    E->invalidate_graphs();
}

void q4s_set_df_fast(Qwen4SpecEngine* E, int df_fast, int gqa_splits) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    if (df_fast >= 0) E->df_fast = df_fast ? 1 : 0;
    if (gqa_splits > 0) E->df_gqa_splits = gqa_splits;
    E->invalidate_graphs();
    if (E->df_draft_graph) { cuGraphExecDestroy(E->df_draft_graph); E->df_draft_graph = nullptr; }
}

void q4s_set_df_opt8(Qwen4SpecEngine* E, int lm_fused, int lm_g, int df_w4) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    if (lm_fused >= 0) E->df_lm_fused = lm_fused ? 1 : 0;
    if (lm_g > 0) E->df_lm_g = std::max(1, std::min(656, lm_g));
    if (df_w4 >= 0) E->df_w4 = std::max(0, std::min(2, df_w4));
    for (auto& kv : E->df_tree_draft_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
    E->df_tree_draft_graphs.clear();
    if (E->df_draft_graph) { cuGraphExecDestroy(E->df_draft_graph); E->df_draft_graph = nullptr; }
}

void q4s_set_tree_spec(Qwen4SpecEngine* E, int enabled, int m_max, int max_branches) {
    if (!E) return;
    if (enabled >= 0) E->tree_spec = enabled ? 1 : 0;
    if (m_max >= 2) E->tree_m_max = std::min(16, m_max);
    if (max_branches >= 0) E->tree_max_branches = std::min(4, max_branches);
}

void q4s_set_tree_cost(Qwen4SpecEngine* E, float c_base, float c_tok) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    E->tree_c_base = c_base;
    E->tree_c_tok = c_tok;
    for (auto& kv : E->df_tree_draft_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
    E->df_tree_draft_graphs.clear();
}

void q4s_set_opt9(Qwen4SpecEngine* E, int opt9_mask, int df_short_g, int lm_hi2_noapprox) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    if (opt9_mask >= 0) E->opt9_mask = opt9_mask;
    if (df_short_g > 0) E->df_short_g = std::max(1, std::min(656, df_short_g));
    if (lm_hi2_noapprox >= 0) E->lm_hi2_noapprox = lm_hi2_noapprox ? 1 : 0;
    E->set_l2_pin((E->opt9_mask & 0x400) != 0);
    E->invalidate_graphs();
    if (E->df_draft_graph) { cuGraphExecDestroy(E->df_draft_graph); E->df_draft_graph = nullptr; }
}

void q4s_set_tree_cal(Qwen4SpecEngine* E, float beta_log, float beta_bilin, float c_tok_branch) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    E->tree_beta_log = beta_log;
    E->tree_beta_bilin = beta_bilin;
    E->tree_c_tok_branch = c_tok_branch;
    for (auto& kv : E->df_tree_draft_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
    E->df_tree_draft_graphs.clear();
}

void q4s_set_dense_w4(Qwen4SpecEngine* E, int mode) {
    if (!E) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    int v = std::max(0, std::min(2, mode));
    if (v > 0 && !E->d_dense_w4_arena) {
        fprintf(stderr, "Warning: q4s_set_dense_w4(%d) ignored; set AASM_DENSE_W4_PREALLOC=1 at create\n", v);
        return;
    }
    if (v != E->dense_w4) { E->dense_w4 = v; E->invalidate_graphs(); }
}

void q4s_get_last_opt9_stats(Qwen4SpecEngine* E, int* full7, int* off_spine, int* short_st, int* full_st) {
    if (!E) return;
    if (full7) *full7 = E->stat_full7;
    if (off_spine) *off_spine = E->stat_off_spine;
    if (short_st) *short_st = E->stat_short_steps;
    if (full_st) *full_st = E->stat_full_steps;
}

int q4s_reload_batch_cubin(Qwen4SpecEngine* E, const char* path) {
    if (!E || !path) return -1;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    E->invalidate_graphs();
    if (E->df_draft_graph) { cuGraphExecDestroy(E->df_draft_graph); E->df_draft_graph = nullptr; }
    if (E->mtp_b1_graph) { cuGraphExecDestroy(E->mtp_b1_graph); E->mtp_b1_graph = nullptr; }
    CUmodule nm = nullptr;
    if (cuModuleLoad(&nm, path) != CUDA_SUCCESS) return -2;
    if (E->mod_batch) cuModuleUnload(E->mod_batch);
    E->mod_batch = nm;
    auto opt = [&](const char* n) -> CUfunction {
        CUfunction f = nullptr;
        return (cuModuleGetFunction(&f, E->mod_batch, n) == CUDA_SUCCESS) ? f : nullptr;
    };
    E->b_gemm_w8_sk = opt("gemm_w8_mma_sk"); E->b_gemm_w8_sk_scale = opt("gemm_w8_mma_sk_scale");
    E->b_gemm_w4_sk = opt("gemm_w4_mma_sk"); E->b_reduce_sk_ord = opt("reduce_splitk_f32_ordered");
    E->b_moe_red_slots9 = opt("moe_reduce_slots9_f32"); E->b_hc_up_mix_mma = opt("hc_up_mix_mma");
    E->b_moe_group = opt("moe_group_experts"); E->b_moe_w2 = opt("moe_w2_dedup_mma");
    E->b_lm_prep = opt("lm_head_prep_batch"); E->b_lm_screen = opt("lm_head_screen_mma");
    E->b_lm_tau = opt("lm_head_rescore_tau_b"); E->b_lm_scan = opt("lm_head_rescore_scan_b");
    E->b_lm_exact = opt("lm_head_refine_mma"); E->b_embed = opt("embed_nvfp4_batch");
    E->b_ple_lookup = opt("ple_ngram_lookup_batch"); E->b_ple_gate_conv = opt("ple_gate_conv_batch");
    E->b_hc_cn = opt("hc_combine_norm_batch"); E->b_hc_dn_act = opt("hc_down_act_batch");
    E->b_hc_up_mix = opt("hc_up_mix_batch"); E->b_router_gemv = opt("router_gemv_bf16_batch");
    E->b_router_topk = opt("router_topk8_batch"); E->b_silu_mul = opt("silu_mul_f32_to_f16");
    E->b_scale_rows = opt("scale_rows_f32"); E->b_gdn_pre = opt("gdn_pre_batch");
    E->b_gdn_conv_commit = opt("gdn_conv_commit"); E->b_gdn_gnorm = opt("gdn_gnorm_batch");
    E->b_qsa_pre = opt("qsa_norm_rope_kv_batch"); E->b_qsa_attn = opt("qsa_flash_causal_batch");
    E->t_df_sel_proj = opt("df_sel_proj_hp"); E->t_df_lattice = opt("df_lattice_build_m16");
    E->t_ple_lookup = opt("ple_ngram_lookup_tree"); E->t_ple_gate_conv = opt("ple_gate_conv_tree");
    E->t_gdn_pre = opt("gdn_pre_tree"); E->t_gdn_conv_commit = opt("gdn_conv_commit_path");
    E->t_gdn_recur_bf16 = opt("gdn_delta_recur_tree_bf16"); E->t_gdn_recur_f32 = opt("gdn_delta_recur_tree_f32");
    E->t_gdn_recur2_bf16 = opt("gdn_delta_recur_tree2_bf16"); E->t_gdn_recur2_f32 = opt("gdn_delta_recur_tree2_f32");
    E->t_gdn_recur_cm_bf16 = opt("gdn_delta_recur_commit_bf16"); E->t_gdn_recur_cm_f32 = opt("gdn_delta_recur_commit_f32");
    E->t_qsa_pre = opt("qsa_norm_rope_kv_tree"); E->t_qsa_attn = opt("qsa_flash_causal_tree");
    E->t_qsa_kv_compact = opt("qsa_kv_compact_path");
    E->o9_gdn_commit_bf16 = opt("gdn_tree_commit_all30_bf16"); E->o9_gdn_commit_f32 = opt("gdn_tree_commit_all30_f32");
    E->o9_gdn_rg2_bf16 = opt("gdn_delta_recur_gnorm_tree2_bf16"); E->o9_gdn_rg2_f32 = opt("gdn_delta_recur_gnorm_tree2_f32");
    E->o9_gdn_rg_bf16 = opt("gdn_delta_recur_gnorm_tree_bf16"); E->o9_gdn_rg_f32 = opt("gdn_delta_recur_gnorm_tree_f32");
    E->o9_router_fused = opt("router_gemv_topk_group_m16");
    E->o9_hc_cn_dn = opt("hc_cn_down_fused_m16"); E->o9_hc_all = opt("hc_cn_down_up_fused_m16");
    E->o9_w4_sk_fused = opt("gemm_w4_mma_sk_det_fused"); E->o9_w4_cs = opt("gemm_w4_mma_cs_m16");
    E->o9_w8_cs = opt("gemm_w8_mma_cs_m16"); E->o9_hc_up_wave_w4 = opt("hc_up_mix_mma_wave_w4");
    E->o9_moe_w13_f16 = opt("moe_w13_dedup_mma_f16_cs"); E->o9_moe_w2_f16 = opt("moe_w2_dedup_mma_slots_f16_cs");
    E->o9_pack_short = opt("pack_lm_shortlist_from_hi4"); E->o9_df_lm_short = opt("df_lm_screen_m7_shortlist_topk16");
    E->o9_pack_hi2 = opt("pack_lm_hi2_mid2_from_hi4"); E->o9_lm_seed = opt("lm_head_seed_exact_m16");
    E->o9_lm_hi2_scan = opt("lm_head_hi2_screen_scan_m16"); E->o9_lm_hi2_ref = opt("lm_head_hi2_refine_list");
    E->o9_lm_hi2_fb = opt("lm_head_hi2_fallback_cond_m16"); E->o9_df_lattice_cal = opt("df_lattice_build_m16_cal");
    E->b_mtp_pre_norm = opt("mtp_pre_fc_norm_batch"); E->b_mtp_combine = opt("mtp_combine_x4_batch");
    q4s_set_bf_tune(E, E->batch_fast_mask, -1, -1, -1);
    return 0;
}

void q4s_cold_prof(Qwen4SpecEngine* E, const int32_t* toks, int M) {
    if (!E || !toks || M <= 0 || M > 16 || M >= E->max_seq) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    E->set_l2_pin(true);
    uint32_t uM = (uint32_t)M;
    CU_CHECK(cuMemcpyHtoDAsync(E->db_toks, toks, (uint64_t)uM * 4ULL, E->stream));
    uint32_t z0 = 0u;
    CU_CHECK(cuMemcpyHtoDAsync(E->d_pos, &z0, 4, E->stream));
    // Warm one full forward pass
    E->run_target_batch(toks, uM, 0u, true, true, nullptr, true, false);
    CU_CHECK(cuStreamSynchronize(E->stream));
    // Per-op cold-L2 breakdown across all 40 layers (no graph capture, measure GPU event deltas)
    CUevent e0 = nullptr, e1 = nullptr; CU_CHECK(cuEventCreate(&e0, 0)); CU_CHECK(cuEventCreate(&e1, 0));
    auto ms_of = [&](auto&& fn) {
        CU_CHECK(cuEventRecord(e0, E->stream));
        fn();
        CU_CHECK(cuEventRecord(e1, E->stream));
        CU_CHECK(cuEventSynchronize(e1));
        float ms = 0; CU_CHECK(cuEventElapsedTime(&ms, e0, e1));
        return (double)ms;
    };
    double t_hc = 0, t_gdn_q = 0, t_gdn_p = 0, t_gdn_r = 0, t_gdn_o = 0;
    double t_qsa_q = 0, t_qsa_p = 0, t_qsa_o = 0, t_rt = 0, t_w13 = 0, t_w2 = 0, t_lm = 0;
    uint32_t sum_u = 0, sum_u_gdn = 0;
    uint32_t m_blks = 1u, u0 = 0u, u1 = 1u, kt16 = 16u, kt32 = 32u, ks8 = 8u, sk4 = 4u;
    uint32_t nt_qkvz = 1536u, nt_out = 256u, nt_qsa = 1152u, nt_lm = VOCAB_NT, n_lm = VOCAB_SIZE;
    bool use_cs = (E->opt9_mask & 0x080) != 0;
    CUfunction fn_w4 = (use_cs && E->o9_w4_cs) ? E->o9_w4_cs : E->b_gemm_w4;
    CUfunction fn_w8 = (use_cs && E->o9_w8_cs) ? E->o9_w8_cs : E->b_gemm_w8;
    bool fuse_moe = E->has_det_moe && (E->b_hc_cn_fused != nullptr);
    bool fuse_out = E->has_det_sk && (E->b_hc_cn_fused != nullptr);
    bool moe_slots = false;
    { void* a[] = {&E->d_embed_w, &E->d_embed_s, &E->d_embed_s2, &E->db_toks, &E->db_x4}; E->launch(E->b_embed, uM, 256u, a); }
    for (int l = 0; l < 40; ++l) {
        LayerPtrs& L = E->layers[l];
        uint32_t dc = (l == 0) ? 0u : (moe_slots ? 3u : 1u);
        CUdeviceptr abo = (dc == 3u) ? E->db_moe_slots : E->db_block_out;
        t_hc += ms_of([&]() { E->run_hc_batch(uM, E->db_x4, abo, E->db_inj, L.ahc_norm, L.ahc_dw, L.ahc_ds, L.ahc_uw, L.ahc_us, E->db_mixed, dc, 33u); });
        if (L.is_gdn) {
            int gi = L.gdn_idx;
            t_gdn_q += ms_of([&]() { void* a[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &E->db_mixed, &E->d_sav_qkvz[gi], &uM, &nt_qkvz, &kt16}; E->launch(fn_w4, 384u, 128u, a, m_blks); });
            t_gdn_p += ms_of([&]() { void* a[] = {&E->db_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &E->d_sav_qkvz[gi], &L.gdn_conv1d, &E->d_gdn_conv[gi], &E->d_gdn_conv_end[gi], &E->d_sav_q[gi], &E->d_sav_k[gi], &E->d_sav_v[gi], &E->d_sav_dec[gi], &E->d_sav_bet[gi], &uM}; E->launch(E->b_gdn_pre, 96u, 128u, a); });
            t_gdn_r += ms_of([&]() {
                E->run_gdn_recur(E->d_gdn_state[gi], E->d_gdn_state_end[gi], E->d_sav_q[gi], E->d_sav_k[gi], E->d_sav_v[gi], E->d_sav_dec[gi], E->d_sav_bet[gi], E->db_gdn_core_o, uM);
                void* a[] = {&E->db_gdn_core_o, &E->d_sav_qkvz[gi], &L.gdn_norm, &E->db_attn_f16, &E->db_block_out}; E->launch(E->b_gdn_gnorm, 32u, 128u, a, uM);
            });
            t_gdn_o += ms_of([&]() {
                if (fuse_out) { void* a[] = {&L.gdn_out_w, &L.gdn_out_s, &E->db_attn_f16, &E->db_sk_partials, &uM, &nt_out, &kt32, &ks8, &sk4}; E->launch(E->b_gemm_w4_sk_part, 64u, 128u, a, sk4, m_blks); }
                else E->run_gemm_w4_sk_det(L.gdn_out_w, L.gdn_out_s, E->db_attn_f16, E->db_block_out, uM, nt_out, kt32, ks8, sk4, false);
            });
            sum_u_gdn++;
        } else {
            int qi = L.qsa_idx;
            t_qsa_q += ms_of([&]() { void* a[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &E->db_mixed, &E->db_qkvz, &uM, &nt_qsa, &kt16, &u0}; E->launch(fn_w8, 288u, 128u, a, m_blks); });
            t_qsa_p += ms_of([&]() {
                void* a[] = {&E->db_qkvz, &L.qsa_qn, &L.qsa_kn, &E->d_cos, &E->d_sin, &E->d_pos, &E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[qi], &E->d_kv_v[qi]}; E->launch(E->b_qsa_pre, 20u, 256u, a, uM);
                void* af[] = {&E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[qi], &E->d_kv_v[qi], &E->d_pos, &E->db_attn_f16, &E->db_block_out}; E->launch(E->b_qsa_attn, 16u, 256u, af, uM);
            });
            t_qsa_o += ms_of([&]() {
                if (fuse_out) { void* a[] = {&L.qsa_o_w, &L.qsa_o_s, &E->db_attn_f16, &E->db_sk_partials, &uM, &nt_out, &kt32, &ks8, &sk4}; E->launch(E->b_gemm_w8_sk_part, 64u, 128u, a, sk4, m_blks); }
                else E->run_gemm_w8_sk_det(L.qsa_o_w, L.qsa_o_s, E->db_attn_f16, E->db_block_out, uM, nt_out, kt32, ks8, sk4, false);
            });
        }
        t_hc += ms_of([&]() { E->run_hc_batch(uM, E->db_x4, fuse_out ? E->db_sk_partials : E->db_block_out, E->db_inj, L.mhc_norm, L.mhc_dw, L.mhc_ds, L.mhc_uw, L.mhc_us, E->db_mixed, fuse_out ? 2u : 1u, 33u, fuse_out ? sk4 : 1u); });
        uint32_t max_ch = std::min<uint32_t>(uM * 8u, 256u + uM);
        t_rt += ms_of([&]() {
            if ((E->opt9_mask & 0x004) && E->o9_router_fused) {
                void* a[] = {&L.router_w, &L.sh_gate_w, &E->db_mixed, &E->db_router_log, &E->db_sh_gate, &E->db_topk_ids, &E->db_topk_w, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks, &E->d_router_cnt, &uM};
                E->launch(E->o9_router_fused, 65u, 128u, a);
            } else {
                void* a1[] = {&L.router_w, &L.sh_gate_w, &E->db_mixed, &E->db_router_log, &E->db_sh_gate, &uM}; E->launch(E->b_router_m16, 65u, 128u, a1);
                void* a2[] = {&E->db_router_log, &E->db_topk_ids, &E->db_topk_w, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks, &uM}; E->launch(E->b_router_tk_grp, 1u, 256u, a2);
            }
        });
        uint32_t nc = 0u;
        CU_CHECK(cuMemcpyDtoH(&nc, E->db_num_chunks, 4));
        sum_u += nc;
        CUfunction fw13 = ((E->opt9_mask & 0x040) && E->o9_moe_w13_f16) ? E->o9_moe_w13_f16 : E->b_moe_w13;
        t_w13 += ms_of([&]() { void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2g, &L.w13_s2u, &E->db_mixed, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks, &E->db_moe_inter, &L.sh_gu_w, &L.sh_gu_s, &E->db_sh_inter, &uM, &max_ch}; E->launch(fw13, 16u, 128u, a, max_ch + m_blks); });
        CUfunction fw2 = ((E->opt9_mask & 0x8000) && E->o9_moe_w2_f16) ? E->o9_moe_w2_f16 : E->b_moe_w2_slots;
        t_w2 += ms_of([&]() { void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &L.sh_d_w, &L.sh_d_s, &E->db_moe_inter, &E->db_sh_inter, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks, &E->db_topk_w, &E->db_sh_gate, &E->db_moe_slots, &uM, &max_ch}; E->launch(fw2, 64u, 128u, a, max_ch + m_blks); });
        moe_slots = fuse_moe;
    }
    uint32_t nt32 = 32u;
    t_hc += ms_of([&]() { E->run_hc_batch(uM, E->db_x4, moe_slots ? E->db_moe_slots : E->db_block_out, E->db_inj, E->d_fhc_norm, E->d_fhc_dw, E->d_fhc_ds, E->d_fhc_uw, E->d_fhc_us, E->db_mixed, moe_slots ? 3u : 1u, nt32); });
    t_lm += ms_of([&]() {
        if (E->has_lm_hi2 && (E->opt9_mask & 0x200)) {
            uint32_t hc = (uint32_t)E->lm_hi2_cap; CUdeviceptr sp = 0ULL;
            CUdeviceptr ap = (E->lm_hi2_noapprox || !E->d_lm_mid2) ? 0ULL : E->db_lm_approx;
            CUdeviceptr mp = ap ? E->d_lm_mid2 : 0ULL;
            void* a1[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &sp, &E->db_lm_sumx, &E->db_lm_hnorm, &E->db_lm_bestkey, &E->db_lm_tau, &E->db_lm_surv_cnt, &E->db_lm_surv_ids}; E->launch(E->o9_lm_seed, uM, 256u, a1);
            void* a2[] = {&E->d_lm_hi2, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->d_lm_rl2_6, &E->db_lm_hnorm, &E->db_lm_tau, &ap, &E->d_lm_hi2_slist, &E->db_lm_surv_cnt, &E->db_lm_surv_ids, &uM, &nt_lm, &hc}; E->launch(E->o9_lm_hi2_scan, 656u, 128u, a2, m_blks);
            void* a3[] = {&E->d_lm_hi4, &mp, &E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->d_lm_rl2, &E->db_lm_hnorm, &E->db_lm_tau, &ap, &E->d_lm_hi2_slist, &E->db_lm_surv_cnt, &E->db_lm_bestkey, &uM, &hc}; E->launch(E->o9_lm_hi2_ref, 164u, 256u, a3);
            void* a4[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_surv_cnt, &E->db_lm_surv_ids, &E->db_lm_bestkey, &uM, &nt_lm, &hc}; E->launch(E->o9_lm_hi2_fb, 656u, 128u, a4, m_blks);
        } else {
            uint32_t lc = 16384u;
            CUfunction sf = (uM <= 8u && E->b_lm_screen_m8) ? E->b_lm_screen_m8 : E->b_lm_screen_m16;
            void* a1[] = {&E->db_mixed, &E->db_lm_sumx, &E->db_lm_hnorm, &E->db_lm_bestkey, &E->db_lm_surv_ids, &E->db_lm_surv_cnt}; E->launch(E->b_lm_prep_list, uM, 256u, a1);
            void* a2[] = {&E->d_lm_hi4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_bestkey, &uM, &nt_lm}; E->launch(sf, 656u, 128u, a2, m_blks);
            void* a3[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_bestkey, &E->db_lm_tau}; E->launch(E->b_lm_tau, 1u, 32u, a3, uM);
            void* a4[] = {&E->db_lm_approx, &E->d_lm_rl2, &E->db_lm_hnorm, &E->db_lm_tau, &E->db_lm_surv_ids, &E->db_lm_surv_list, &E->db_lm_surv_cnt, &lc, &n_lm}; E->launch(E->b_lm_scan_list, 82u, 256u, a4, uM);
            void* a5[] = {&E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_surv_list, &E->db_lm_surv_cnt, &lc, &E->db_lm_bestkey, &uM}; E->launch(E->b_lm_refine_list, 164u, 256u, a5);
            void* a6[] = {&E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_surv_ids, &E->db_lm_bestkey, &uM, &nt_lm, &E->db_lm_surv_cnt, &lc}; E->launch(E->b_lm_refine_cond, 656u, 128u, a6, m_blks);
        }
    });
    uint32_t sc = 0; CU_CHECK(cuMemcpyDtoH(&sc, E->db_lm_surv_cnt, 4));
    double tot = t_hc + t_gdn_q + t_gdn_p + t_gdn_r + t_gdn_o + t_qsa_q + t_qsa_p + t_qsa_o + t_rt + t_w13 + t_w2 + t_lm;
    printf("[COLD M=%d mask=0x%X u=%.2f lm_surv=%u] sum=%.3f ms | hc=%.3f gdn=(q=%.3f p=%.3f r=%.3f o=%.3f) qsa=(q=%.3f p=%.3f o=%.3f) rt=%.3f w13=%.3f w2=%.3f lm=%.3f\n",
           M, E->opt9_mask, (double)sum_u / 40.0, sc, tot, t_hc, t_gdn_q, t_gdn_p, t_gdn_r, t_gdn_o, t_qsa_q, t_qsa_p, t_qsa_o, t_rt, t_w13, t_w2, t_lm);
    (void)sum_u_gdn; (void)u1;
    cuEventDestroy(e0); cuEventDestroy(e1);
}

void q4s_bench_tree_parts(Qwen4SpecEngine* E, int iters) {
    if (!E || !E->has_tree_spec || iters <= 0) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    E->set_l2_pin(true);
    uint32_t ht[16], hp[16];
    E->run_df_draft_tree(100, 768u, 8u, 4u, ht, hp);
    uint32_t wp[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    int32_t ot[16];
    E->run_target_tree(8u, 0u, ot);
    E->commit_tree_state(ht, wp, 3u, false);
    E->run_df_ctx_append(E->db_df_taps, 3u, 0u);
    CU_CHECK(cuStreamSynchronize(E->stream));
    CUevent e0 = nullptr, e1 = nullptr; CU_CHECK(cuEventCreate(&e0, 0)); CU_CHECK(cuEventCreate(&e1, 0));
    auto T = [&](const char* nm, auto&& fn) {
        CU_CHECK(cuEventRecord(e0, E->stream));
        for (int i = 0; i < iters; ++i) fn();
        CU_CHECK(cuEventRecord(e1, E->stream)); CU_CHECK(cuEventSynchronize(e1));
        float ms = 0; CU_CHECK(cuEventElapsedTime(&ms, e0, e1));
        printf("  [T] %-24s: %6.3f ms\n", nm, ms / iters);
    };
    uint32_t eff_s = (E->has_df_short && ((E->opt9_mask & 0x100) != 0)) ? 1u : 0u;
    uint32_t k_df = (eff_s << 12) | (8u << 4) | 4u;
    T("df_tree_draft(ctx=768)", [&]() { CU_CHECK(cuGraphLaunch(E->df_tree_draft_graphs[k_df], E->stream)); });
    uint32_t ckey = (3u << 3) | ((uint32_t)(E->has_qsa_idx && E->df_fast && E->fn_qsa_idx_prep_ptr && !E->skip_qsa_idx) << 2) |
                    ((uint32_t)(E->use_fp32_gdn_state != 0) << 1) | (uint32_t)E->state_parity;
    T("tree_commit_graph(n=3)", [&]() { CU_CHECK(cuGraphLaunch(E->tree_commit_graphs[ckey], E->stream)); });
    T("df_append_graph(n=3)", [&]() { CU_CHECK(cuGraphLaunch(E->df_append_graphs[3u], E->stream)); });
    uint32_t br2 = (E->tree_max_branches <= 2) ? 1u : 0u;
    uint32_t k_v8 = ((uint32_t)E->skip_qsa_idx << 18) | (br2 << 17) | (1u << 16) | (8u << 7) | ((uint32_t)(E->use_fp32_gdn_state != 0) << 5) | 0xEu | (uint32_t)E->state_parity;
    T("tree_verify_graph(M=8)", [&]() { CU_CHECK(cuGraphLaunch(E->batch_graphs[k_v8], E->stream)); });
    cuEventDestroy(e0); cuEventDestroy(e1);
}

uint32_t q4s_get_last_lm_surv(Qwen4SpecEngine* E) {
    if (!E) return 0u;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamSynchronize(E->stream));
    uint32_t sc = 0u;
    CU_CHECK(cuMemcpyDtoH(&sc, E->db_lm_surv_cnt, 4));
    return sc;
}

void q4s_subprof(Qwen4SpecEngine* E, const int32_t* toks, int M) {
    if (!E || !toks || M <= 0 || M > MAX_M || M >= E->max_seq) return;
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    uint32_t uM = (uint32_t)M, m_blks = (uM + 15u) / 16u, u1 = 1u, kt16 = 16u, kt64 = 64u, ks4 = 4u, ks1 = 1u, ks2 = 2u, sk4 = 4u, sk32 = 32u;
    uint32_t nt33 = 33u, nt128 = 128u, nt256 = 256u, kt4 = 4u, inter512 = 512u, nt_lm = VOCAB_NT, n_lm = VOCAB_SIZE, sn264 = 264u;
    CU_CHECK(cuMemcpyHtoDAsync(E->db_toks, toks, (uint64_t)uM * 4ULL, E->stream));
    E->run_target_batch(toks, uM, 0u, true, false, nullptr, false, true);
    CU_CHECK(cuStreamSynchronize(E->stream));
    CUevent e0 = nullptr, e1 = nullptr; CU_CHECK(cuEventCreate(&e0, 0)); CU_CHECK(cuEventCreate(&e1, 0));
    auto B = [&](const char* name, int reps, auto&& f) {
        f(); CU_CHECK(cuStreamSynchronize(E->stream));
        CU_CHECK(cuEventRecord(e0, E->stream));
        for (int i = 0; i < reps; ++i) f();
        CU_CHECK(cuEventRecord(e1, E->stream)); CU_CHECK(cuEventSynchronize(e1));
        float ms = 0; CU_CHECK(cuEventElapsedTime(&ms, e0, e1));
        printf("  %-22s: %7.2f us/call (x%-2d = %6.3f ms)\n", name, 1000.0f * ms / (float)reps, reps, ms);
    };
    LayerPtrs& L = E->layers[0];
    {
        std::vector<uint8_t> tm(VOCAB_NT);
        CU_CHECK(cuMemcpyDtoH(tm.data(), E->db_lm_surv_ids, VOCAB_NT));
        int act = 0;
        for (auto v : tm) act += (v != 0);
        printf("active_lm_tiles: %d / %u (%.1f%%)\n", act, VOCAB_NT, 100.0 * act / (double)VOCAB_NT);
    }
    B("lm_prep", 20, [&]() { void* a[] = {&E->db_mixed, &E->db_lm_sumx, &E->db_lm_hnorm, &E->db_lm_bestkey, &E->db_lm_surv_ids}; E->launch(E->b_lm_prep, uM, 256u, a); });
    B("lm_screen_mma", 10, [&]() { void* a[] = {&E->d_lm_hi4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_bestkey, &uM, &nt_lm}; E->launch(E->b_lm_screen, 656u, 128u, a, m_blks); });
    B("lm_tau", 20, [&]() { void* a[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_bestkey, &E->db_lm_tau}; E->launch(E->b_lm_tau, 1u, 32u, a, uM); });
    B("lm_scan", 20, [&]() { void* a[] = {&E->db_lm_approx, &E->d_lm_rl2, &E->db_lm_hnorm, &E->db_lm_tau, &E->db_lm_surv_ids, &n_lm}; E->launch(E->b_lm_scan, 82u, 256u, a, uM); });
    B("lm_refine_mma", 10, [&]() { void* a[] = {&E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_surv_ids, &E->db_lm_bestkey, &uM, &nt_lm}; E->launch(E->b_lm_exact, 656u, 128u, a, m_blks); });
    B("hc_cn (x81)", 81, [&]() { void* a[] = {&E->db_x4, &E->db_block_out, &E->db_inj, &L.ahc_norm, &E->db_xn, &u1, &E->db_hc_raw}; E->launch(E->b_hc_cn, 4u, 256u, a, uM); });
    B("hc_down_det (x81)", 81, [&]() { E->run_gemm_w8_sk_det(L.ahc_dw, L.ahc_ds, E->db_xn, E->db_hc_raw, uM, nt33, kt64, ks2, sk32, true); });
    B("hc_up_super (x81)", 81, [&]() { void* a[] = {&L.ahc_uw, &L.ahc_us, &E->db_hc_raw, &E->db_xn, &E->db_mixed, &E->db_inj, &uM, &sn264}; E->launch(E->b_hc_up_mix_mma, 256u, 128u, a, m_blks); });
    B("router (x40)", 40, [&]() {
        if (E->b_router_v2) { void* a[] = {&L.router_w, &L.sh_gate_w, &E->db_mixed, &E->db_router_log, &E->db_sh_gate, &uM}; E->launch(E->b_router_v2, 257u, 32u, a, (uM + 7u) / 8u); }
        else { void* a[] = {&L.router_w, &L.sh_gate_w, &E->db_mixed, &E->db_router_log, &E->db_sh_gate, &uM}; E->launch(E->b_router_gemv, 257u, 32u, a); }
    });
    B("router_topk (x40)", 40, [&]() { void* a[] = {&E->db_router_log, &E->db_topk_ids, &E->db_topk_w, &E->db_block_out}; E->launch(E->b_router_topk, uM, 256u, a); });
    B("moe_group (x40)", 40, [&]() { void* a[] = {&E->db_topk_ids, &uM, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks}; E->launch(E->b_moe_group, 1u, 256u, a); });
    B("sh_gu_det (x40)", 40, [&]() { E->run_gemm_w8_sk_det(L.sh_gu_w, L.sh_gu_s, E->db_mixed, E->db_sh_raw, uM, nt128, kt16, ks4, sk4, true); });
    B("silu_mul (x40)", 40, [&]() { void* a[] = {&E->db_sh_raw, &E->db_sh_inter, &inter512}; E->launch(E->b_silu_mul, 2u, 256u, a, uM); });
    B("sh_d_det (x40)", 40, [&]() { E->run_gemm_w8_sk_det(L.sh_d_w, L.sh_d_s, E->db_sh_inter, E->db_block_out, uM, nt256, kt4, ks1, sk4, true); });
    B("gdn_pre (x30)", 30, [&]() { void* a[] = {&E->db_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &E->db_qkvz, &L.gdn_conv1d, &E->d_gdn_conv[0], &E->d_gdn_conv_end[0], &E->d_sav_q[0], &E->d_sav_k[0], &E->d_sav_v[0], &E->d_sav_dec[0], &E->d_sav_bet[0], &uM}; E->launch(E->b_gdn_pre, 96u, 128u, a); });
    B("gdn_recur (x30)", 30, [&]() { E->run_gdn_recur(E->d_gdn_state[0], E->d_gdn_state_end[0], E->d_sav_q[0], E->d_sav_k[0], E->d_sav_v[0], E->d_sav_dec[0], E->d_sav_bet[0], E->db_gdn_core_o, uM); });
    B("gdn_gnorm (x30)", 30, [&]() { void* a[] = {&E->db_gdn_core_o, &E->db_qkvz, &L.gdn_norm, &E->db_attn_f16, &E->db_block_out}; E->launch(E->b_gdn_gnorm, 32u, 128u, a, uM); });
    // Graph-captured x200 micro-timings (true GPU time without launch overhead)
    auto BG = [&](const char* name, int mult, auto&& f) {
        CUgraph g = nullptr; CUgraphExec ge = nullptr;
        CU_CHECK(cuStreamBeginCapture(E->stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
        for (int i = 0; i < 40; ++i) f();
        CU_CHECK(cuStreamEndCapture(E->stream, &g));
        CU_CHECK(cuGraphInstantiate(&ge, g, 0));
        cuGraphDestroy(g);
        CU_CHECK(cuGraphLaunch(ge, E->stream)); CU_CHECK(cuStreamSynchronize(E->stream));
        CU_CHECK(cuEventRecord(e0, E->stream));
        for (int r = 0; r < 5; ++r) CU_CHECK(cuGraphLaunch(ge, E->stream));
        CU_CHECK(cuEventRecord(e1, E->stream)); CU_CHECK(cuEventSynchronize(e1));
        float ms = 0; CU_CHECK(cuEventElapsedTime(&ms, e0, e1));
        cuGraphExecDestroy(ge);
        float us = 1000.0f * ms / 200.0f;
        printf("  [G] %-20s: %6.2f us/call (x%-2d = %5.3f ms)\n", name, us, mult, us * mult / 1000.0f);
    };
    uint32_t fm1 = 1u, fm2 = 2u, fsk9 = 9u, sk16 = 16u, ks4h = 4u, n264 = 264u, u0 = 0u, nt_qkvz = 1536u, nt_qsa = 1152u, kt32 = 32u, ks8 = 8u;
    if (E->b_hc_cn_fused) {
        BG("hc_cn_fused(bo)", 41, [&]() { void* a[] = {&E->db_x4, &E->db_block_out, &E->db_inj, &L.ahc_norm, &E->db_xn, &fm1, &u1, &uM}; E->launch(E->b_hc_cn_fused, 4u, 256u, a, uM); });
        BG("hc_cn_fused(moe9)", 40, [&]() { void* a[] = {&E->db_x4, &E->db_moe_slots, &E->db_inj, &L.ahc_norm, &E->db_xn, &fm2, &fsk9, &uM}; E->launch(E->b_hc_cn_fused, 4u, 256u, a, uM); });
    }
    BG("hc_down_sk16", 81, [&]() { void* a[] = {&L.ahc_dw, &L.ahc_ds, &E->db_xn, &E->db_sk_partials, &uM, &nt33, &kt64, &ks4h, &sk16}; E->launch(E->b_gemm_w8_sk_part, 9u, 128u, a, sk16, m_blks); });
    if (E->b_reduce_sk_ord) BG("reduce_sk16(264)", 81, [&]() { void* a[] = {&E->db_sk_partials, &E->db_hc_raw, &sk16, &uM, &n264}; E->launch(E->b_reduce_sk_ord, (n264 + 255u) / 256u, 256u, a, uM); });
    BG("hc_up_mma", 81, [&]() { void* a[] = {&L.ahc_uw, &L.ahc_us, &E->db_hc_raw, &E->db_xn, &E->db_mixed, &E->db_inj, &uM, &sn264}; E->launch(E->b_hc_up_mix_mma, 256u, 128u, a, m_blks); });
    BG("gdn_qkvz_w4", 30, [&]() { void* a[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &E->db_mixed, &E->db_qkvz, &uM, &nt_qkvz, &kt16}; E->launch(E->b_gemm_w4, 384u, 128u, a, m_blks); });
    BG("gdn_pre", 30, [&]() { void* a[] = {&E->db_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &E->db_qkvz, &L.gdn_conv1d, &E->d_gdn_conv[0], &E->d_gdn_conv_end[0], &E->d_sav_q[0], &E->d_sav_k[0], &E->d_sav_v[0], &E->d_sav_dec[0], &E->d_sav_bet[0], &uM}; E->launch(E->b_gdn_pre, 96u, 128u, a); });
    BG("gdn_recur", 30, [&]() { E->run_gdn_recur(E->d_gdn_state[0], E->d_gdn_state_end[0], E->d_sav_q[0], E->d_sav_k[0], E->d_sav_v[0], E->d_sav_dec[0], E->d_sav_bet[0], E->db_gdn_core_o, uM); });
    BG("gdn_gnorm", 30, [&]() { void* a[] = {&E->db_gdn_core_o, &E->db_qkvz, &L.gdn_norm, &E->db_attn_f16, &E->db_block_out}; E->launch(E->b_gdn_gnorm, 32u, 128u, a, uM); });
    BG("gdn_out_w4_sk4", 30, [&]() { void* a[] = {&L.gdn_out_w, &L.gdn_out_s, &E->db_attn_f16, &E->db_sk_partials, &uM, &nt256, &kt32, &ks8, &sk4}; E->launch(E->b_gemm_w4_sk_part, 64u, 128u, a, sk4, m_blks); });
    LayerPtrs& LQ = E->layers[3];
    BG("qsa_qkv_w8", 10, [&]() { void* a[] = {&LQ.qsa_qkv_w, &LQ.qsa_qkv_s, &E->db_mixed, &E->db_qkvz, &uM, &nt_qsa, &kt16, &u0}; E->launch(E->b_gemm_w8, 288u, 128u, a, m_blks); });
    BG("qsa_pre", 10, [&]() { void* a[] = {&E->db_qkvz, &LQ.qsa_qn, &LQ.qsa_kn, &E->d_cos, &E->d_sin, &E->d_pos, &E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[0], &E->d_kv_v[0]}; E->launch(E->b_qsa_pre, 20u, 256u, a, uM); });
    BG("qsa_attn(pos=0)", 10, [&]() { void* a[] = {&E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[0], &E->d_kv_v[0], &E->d_pos, &E->db_attn_f16, &E->db_block_out}; E->launch(E->b_qsa_attn, 16u, 256u, a, uM); });
    BG("qsa_o_w8_sk4", 10, [&]() { void* a[] = {&LQ.qsa_o_w, &LQ.qsa_o_s, &E->db_attn_f16, &E->db_sk_partials, &uM, &nt256, &kt32, &ks8, &sk4}; E->launch(E->b_gemm_w8_sk_part, 64u, 128u, a, sk4, m_blks); });
    if (E->b_router_m16) BG("router_m16", 40, [&]() { void* a[] = {&L.router_w, &L.sh_gate_w, &E->db_mixed, &E->db_router_log, &E->db_sh_gate, &uM}; E->launch(E->b_router_m16, 65u, 128u, a); });
    if (E->b_router_tk_grp) BG("router_tk_grp", 40, [&]() { void* a[] = {&E->db_router_log, &E->db_topk_ids, &E->db_topk_w, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks, &uM}; E->launch(E->b_router_tk_grp, 1u, 256u, a); });
    if (E->b_lm_screen_m8 && uM <= 8u) BG("lm_screen_m8", 1, [&]() { void* a[] = {&E->d_lm_hi4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_bestkey, &uM, &nt_lm}; E->launch(E->b_lm_screen_m8, 656u, 128u, a, 1u); });
    if (E->b_lm_refine_list) {
        uint32_t lm_cap = 16384u, sc = 0u;
        CU_CHECK(cuMemcpyDtoH(&sc, E->db_lm_surv_cnt, 4));
        printf("  db_lm_surv_cnt = %u\n", sc);
        BG("lm_refine_list", 1, [&]() { void* a[] = {&E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_surv_list, &E->db_lm_surv_cnt, &lm_cap, &E->db_lm_bestkey, &uM}; E->launch(E->b_lm_refine_list, 164u, 256u, a); });
        BG("lm_refine_cond", 1, [&]() { void* a[] = {&E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_surv_ids, &E->db_lm_bestkey, &uM, &nt_lm, &E->db_lm_surv_cnt, &lm_cap}; E->launch(E->b_lm_refine_cond, 656u, 128u, a, m_blks); });
        BG("lm_scan_list", 1, [&]() { void* a[] = {&E->db_lm_approx, &E->d_lm_rl2, &E->db_lm_hnorm, &E->db_lm_tau, &E->db_lm_surv_ids, &E->db_lm_surv_list, &E->db_lm_surv_cnt, &lm_cap, &n_lm}; E->launch(E->b_lm_scan_list, 82u, 256u, a, uM); });
    }
    cuEventDestroy(e0); cuEventDestroy(e1);
}

void q4s_destroy(Qwen4SpecEngine* E) {
    if (!E) return;
    if (E->ctx) cuCtxSetCurrent(E->ctx);
    E->invalidate_graphs();
    if (E->df_draft_graph) cuGraphExecDestroy(E->df_draft_graph);
    if (E->mtp_b1_graph) cuGraphExecDestroy(E->mtp_b1_graph);
    if (E->ev_pf_start) cuEventDestroy(E->ev_pf_start);
    if (E->ev_pf_end) cuEventDestroy(E->ev_pf_end);
    if (E->stream) E->set_l2_pin(false);
#if CUDA_VERSION >= 11000
    if (E->ctx && E->l2_limit_saved) (void)cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, E->l2_prev_limit);
#endif
    if (E->h_stage) cuMemFreeHost(E->h_stage);
    if (E->d_dense_w4_arena) cuMemFree(E->d_dense_w4_arena);
    if (E->d_lm_short_arena) cuMemFree(E->d_lm_short_arena);
    if (E->d_lm_hi2_arena) cuMemFree(E->d_lm_hi2_arena);
    if (E->d_l2_hot) cuMemFree(E->d_l2_hot);
    if (E->d_df_w4_arena) cuMemFree(E->d_df_w4_arena);
    if (E->d_prefill_arena) cuMemFree(E->d_prefill_arena);
    if (E->d_w13_s2_pair_buf) cuMemFree(E->d_w13_s2_pair_buf);
    if (E->d_state_arena) cuMemFree(E->d_state_arena);
    if (E->d_ple_ptrs) cuMemFree(E->d_ple_ptrs);
    if (E->h_ple) cuMemFreeHost(E->h_ple);
    if (E->d_arena) cuMemFree(E->d_arena);
    if (E->mod_util) cuModuleUnload(E->mod_util);
    if (E->mod_prefill) cuModuleUnload(E->mod_prefill);
    if (E->mod_df) cuModuleUnload(E->mod_df);
    if (E->mod_core) cuModuleUnload(E->mod_core);
    if (E->mod_ops) cuModuleUnload(E->mod_ops);
    if (E->mod_batch) cuModuleUnload(E->mod_batch);
    if (E->stream) cuStreamDestroy(E->stream);
    if (E->ctx) cuDevicePrimaryCtxRelease(E->dev);
    delete E;
}

} // extern "C"
