/*
 * Qwen4-35B-A3B Bare-Metal SM86 Engine (Base B=1 CUDA Graph + mma.sync Batched Verify + MTP + Suffix Lookup)
 * 100% hand-crafted SM86 PTX via CUDA Driver API. Zero PyTorch/vLLM/cuBLAS in the hot path!
 */
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fcntl.h>
#include <unistd.h>
#include <vector>
#include <string>
#include <unordered_map>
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

static constexpr int MAX_M = 128;      // Max verify/prefill chunk size (up to 128 tokens per pass!)
static constexpr int MAX_CHUNKS = 512; // Max expert chunks (min(M*8, 256+M) <= 384 <= 512)

struct LayerPtrs {
    bool is_gdn;
    int gdn_idx, qsa_idx;
    CUdeviceptr ahc_norm, ahc_dw, ahc_ds, ahc_uw, ahc_us;
    CUdeviceptr mhc_norm, mhc_dw, mhc_ds, mhc_uw, mhc_us;
    CUdeviceptr gdn_qkvz_w, gdn_qkvz_s, gdn_out_w, gdn_out_s;
    CUdeviceptr gdn_ab_w, gdn_conv1d, gdn_A_log, gdn_dt_bias, gdn_norm;
    CUdeviceptr qsa_qkv_w, qsa_qkv_s, qsa_o_w, qsa_o_s, qsa_qn, qsa_kn;
    CUdeviceptr router_w, sh_gate_w, sh_gu_w, sh_gu_s, sh_d_w, sh_d_s;
    CUdeviceptr w13_w, w13_s, w13_s2g, w13_s2u, w2_w, w2_s, w2_s2;
};

struct MtpPtrs {
    CUdeviceptr pre_norm_emb, pre_norm_hid;
    CUdeviceptr fc_emb_w, fc_emb_s, fc_hid_w, fc_hid_s;
    CUdeviceptr ahc_norm, ahc_dw, ahc_ds, ahc_uw, ahc_us;
    CUdeviceptr mhc_norm, mhc_dw, mhc_ds, mhc_uw, mhc_us;
    CUdeviceptr fhc_norm, fhc_dw, fhc_ds, fhc_uw, fhc_us;
    CUdeviceptr qsa_qkv_w, qsa_qkv_s, qsa_o_w, qsa_o_s, qsa_qn, qsa_kn;
    CUdeviceptr router_w, sh_gate_w, sh_gu_w, sh_gu_s, sh_d_w, sh_d_s;
    CUdeviceptr w13_w, w13_s, w13_s2g, w13_s2u, w2_w, w2_s, w2_s2;
};

struct DFlashLayerPtrs {
    CUdeviceptr in_norm, post_norm, q_norm, k_norm;
    CUdeviceptr attn_conv_base, attn_conv_w, attn_conv_s;
    CUdeviceptr mlp_conv_base, mlp_conv_w, mlp_conv_s;
    CUdeviceptr qkv_w, qkv_s, o_w, o_s, gu_w, gu_s, d_w, d_s;
};

struct DFlashPtrs {
    bool loaded = false;
    CUdeviceptr fc_w, fc_s, hidden_norm, norm;
    CUdeviceptr sel_proj, sel_pred, sel_succ;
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

struct Qwen4SpecEngine {
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUmodule mod_core = nullptr, mod_ops = nullptr, mod_batch = nullptr, mod_df = nullptr;

    // B=1 functions (CUDA Graph base decode + fast single-step MTP!)
    CUfunction fn_hc_cn, fn_hc_dn, fn_hc_up, fn_moe_w13, fn_moe_w2, fn_lm_screen;
    CUfunction fn_w4_2048_sk2, fn_w4_4096_sk8, fn_w8_2048_sk2, fn_w8_2048_sk4, fn_w8_4096_sk8;
    CUfunction fn_embed, fn_ple_lookup, fn_ple_gate_conv;
    CUfunction fn_gdn_pre, fn_gdn_recur_bf16, fn_gdn_gnorm;
    CUfunction fn_qsa_pre, fn_qsa_attn, fn_router_gemv, fn_router_topk;
    CUfunction fn_lm_prep, fn_lm_tau, fn_lm_scan82, fn_lm_exact, fn_inc_pos;

    // Batched mma.sync functions (M = 1..64!)
    CUfunction b_gemm_w8, b_gemm_w8_sk, b_gemm_w8_sk_scale, b_gemm_w4, b_gemm_w4_sk, b_hc_up_mix_mma, b_moe_group, b_moe_w13, b_moe_w2;
    CUfunction b_lm_prep, b_lm_screen, b_lm_tau, b_lm_scan, b_lm_exact;
    CUfunction b_embed, b_ple_lookup, b_ple_gate_conv;
    CUfunction b_hc_cn, b_hc_dn_act, b_hc_up_mix;
    CUfunction b_router_gemv, b_router_topk, b_silu_mul, b_scale_rows;
    CUfunction b_gdn_pre, b_gdn_conv_commit, b_gdn_recur_multi, b_gdn_gnorm;
    CUfunction b_qsa_pre, b_qsa_attn;
    CUfunction b_mtp_pre_norm, b_mtp_combine;

    // DFlash2 functions (MODE=dflash)
    CUfunction df_tap_copy, df_embed, df_rmsnorm, df_conv_prep, df_conv_fin_res_norm;
    CUfunction df_ctx_kv_nr, df_qkv_nr_blk, df_gqa_attn;
    CUfunction df_topk16_s1, df_topk16_s2, df_cand_sel;
    CUfunction b_qsa_attn_gqa8 = nullptr, b_qsa_attn_mma = nullptr, b_router_v2 = nullptr;

    // Weight arena & PLE UVA
    CUdeviceptr d_arena = 0;
    uint64_t arena_bytes = 0;
    void* h_ple = nullptr;
    CUdeviceptr d_ple_ptrs = 0;

    CUdeviceptr d_embed_w, d_embed_s, d_embed_s2;
    CUdeviceptr d_lm_hi4, d_lm_lo4, d_lm_s, d_lm_rl2;
    CUdeviceptr d_fhc_norm, d_fhc_dw, d_fhc_ds, d_fhc_uw, d_fhc_us;
    CUdeviceptr d_ple_kv_w, d_ple_kv_s, d_ple_nk, d_ple_nq, d_ple_nc, d_ple_conv1d;
    CUdeviceptr d_ple_mult, d_ple_offs, d_ple_sizes;
    float ple_scale = 0.0051f;
    uint32_t eos_id = 248044;
    LayerPtrs layers[40];
    MtpPtrs mtp;
    DFlashPtrs df;

    // State & Scratchpad Arena
    CUdeviceptr d_state_arena = 0;
    int max_seq = 4096;
    int cur_pos = 0;
    int mtp_pos = 0; // MTP KV cache synced up to mtp_pos

    // Active GDN states (double-buffered for 0.00ms full-accept pointer swap!)
    CUdeviceptr d_gdn_conv[30], d_gdn_conv_end[30];
    CUdeviceptr d_gdn_state[30], d_gdn_state_end[30];
    // Per-layer saved verify history for exact partial commit (when n_acc < M)!
    CUdeviceptr d_sav_qkvz[30]; // [MAX_M, 12288] f32? Better: save only Q,K,V,Dec,Bet + QKV[8192]!
    CUdeviceptr d_sav_q[30], d_sav_k[30], d_sav_v[30], d_sav_dec[30], d_sav_bet[30];
    CUdeviceptr d_kv_k[10], d_kv_v[10];
    CUdeviceptr d_mtp_kv_k, d_mtp_kv_v;

    // PLE states (double-buffered + saved KV for partial commit!)
    CUdeviceptr d_ple_conv_st, d_ple_conv_end, d_ple_hist;
    CUdeviceptr d_ple_x4_snap, d_ple_kv_sav; // save L1 pre-PLE x4[MAX_M,4,2048] + kv[MAX_M,10240] for exact partial commit!

    CUdeviceptr d_pos, d_tok, d_cos, d_sin;

    // B=1 Scratchpad (kept compact & separate so B=1 CUDA Graph is 100% untouched!)
    CUdeviceptr d_x4, d_xn, d_hc_down, d_inj, d_hc_tmp, d_hc_cnt, d_mixed, d_block_out;
    CUdeviceptr d_qkvz, d_ple_emb;
    CUdeviceptr d_gdn_q, d_gdn_k, d_gdn_v, d_gdn_dec, d_gdn_bet, d_gdn_core_o;
    CUdeviceptr d_attn_f16, d_qsa_q, d_qsa_gate;
    CUdeviceptr d_router_logits, d_sh_gate, d_topk_ids, d_topk_w;
    CUdeviceptr d_moe_inter, d_sh_inter;
    CUdeviceptr d_lm_sumx, d_lm_hnorm, d_lm_approx, d_lm_bestkey, d_lm_tau, d_lm_surv_ids, d_lm_surv_cnt;

    // Batched [MAX_M] Scratchpad!
    CUdeviceptr db_toks;          // [MAX_M] i32
    CUdeviceptr db_out_toks;      // [MAX_M] i32
    CUdeviceptr db_x4;            // [MAX_M, 4, 2048] f32
    CUdeviceptr db_x4_post_l39;   // [MAX_M, 4, 2048] f32 (target multi_hidden for MTP!)
    CUdeviceptr db_xn;            // [MAX_M, 4, 2048] f16
    CUdeviceptr db_hc_raw;        // [MAX_M, 264] f32 (33*8=264!)
    CUdeviceptr db_hc_down;       // [MAX_M, 256] f16
    CUdeviceptr db_inj;           // [MAX_M, 4] f32
    CUdeviceptr db_up_raw;        // [MAX_M, 8192] f32
    CUdeviceptr db_mixed;         // [MAX_M, 2048] f16
    CUdeviceptr db_block_out;     // [MAX_M, 2048] f32
    CUdeviceptr db_qkvz;          // [MAX_M, 12288] f32
    CUdeviceptr db_ple_emb;       // [MAX_M, 2048] f16
    CUdeviceptr db_gdn_core_o;    // [MAX_M, 4096] f32
    CUdeviceptr db_attn_f16;      // [MAX_M, 4096] f16
    CUdeviceptr db_qsa_q;         // [MAX_M, 4096] f32
    CUdeviceptr db_qsa_gate;      // [MAX_M, 4096] f32
    CUdeviceptr db_router_log;    // [MAX_M, 256] f32
    CUdeviceptr db_sh_gate;       // [MAX_M] f32
    CUdeviceptr db_topk_ids;      // [MAX_M, 8] i32
    CUdeviceptr db_topk_w;        // [MAX_M, 8] f32
    CUdeviceptr db_chunk_eid, db_chunk_off, db_chunk_cnt, db_sorted_ms, db_num_chunks;
    CUdeviceptr db_moe_inter;     // [MAX_M, 8, 512] f16
    CUdeviceptr db_sh_raw;        // [MAX_M, 1024] f32
    CUdeviceptr db_sh_inter;      // [MAX_M, 512] f16
    CUdeviceptr db_lm_sumx;       // [MAX_M, 16] f32
    CUdeviceptr db_lm_hnorm;      // [MAX_M] f32
    CUdeviceptr db_lm_approx;     // [MAX_M, 248320] f32 (63.5 MB at MAX_M=64!)
    CUdeviceptr db_lm_bestkey;    // [MAX_M] u64
    CUdeviceptr db_lm_tau;        // [MAX_M, 2] u32
    CUdeviceptr db_lm_surv_ids;   // [MAX_M, 4096] u32
    CUdeviceptr db_lm_surv_cnt;   // [MAX_M] u32

    // MTP scratch
    CUdeviceptr dm_emb_x4;        // [MAX_M, 4, 2048] f32
    CUdeviceptr dm_emb_norm;      // [MAX_M, 2048] f16
    CUdeviceptr dm_hid_norm;      // [MAX_M, 4, 2048] f16
    CUdeviceptr dm_fc_emb;        // [MAX_M, 2048] f32
    CUdeviceptr dm_fc_hid;        // [MAX_M, 4, 2048] f32
    CUdeviceptr dm_last_hid;      // [1, 4, 2048] f32 (multi_hidden for next MTP draft step!)
    CUdeviceptr dm_pos;           // [1] u32 for B=1 MTP step!
    CUdeviceptr dm_pend_hid;      // [512, 4, 2048] f32 (deferred MTP catch-up)
    std::vector<int32_t> mtp_pend_toks;
    int mtp_pend_pos0 = 0;

    // DFlash2 state & scratch
    CUdeviceptr df_kv_k[5], df_kv_v[5];   // [max_seq, 2, 128] f16 each (40 MiB total at 8192)
    CUdeviceptr df_cos, df_sin;           // [max_seq, 64] f32 (RoPE theta=1e7, dim=128)
    CUdeviceptr db_df_taps;               // [MAX_M, 10240] f16 (captured at L20,24,28,32,36)
    CUdeviceptr df_pend_taps;             // [512, 10240] f16 (deferred context append during lookup)
    int df_pend_cnt = 0;
    int df_pend_pos0 = 0;
    int df_ctx_len = 0;
    CUdeviceptr df_ctx_raw;               // [MAX_M, 2048] f32
    CUdeviceptr df_ctx_norm;              // [MAX_M, 2048] f16
    CUdeviceptr df_ctx_kv_raw;            // [MAX_M, 512] f32
    CUdeviceptr df_hid;                   // [8, 2048] f32
    CUdeviceptr df_normed;                // [8, 2048] f16
    CUdeviceptr df_conv_coeff;            // [8, 512] f32
    CUdeviceptr df_conv_in;               // [8, 2048] f16
    CUdeviceptr df_qkv;                   // [8, 2560] f32
    CUdeviceptr df_q;                     // [8, 2048] f32
    CUdeviceptr df_blk_k, df_blk_v;       // [8, 2, 128] f16
    CUdeviceptr df_attn_o;                // [8, 2048] f16
    CUdeviceptr df_sub_out;               // [8, 2048] f32
    CUdeviceptr df_mlp_gu;                // [8, 12288] f32
    CUdeviceptr df_mlp_inter;             // [8, 6144] f16
    CUdeviceptr df_out_f16;               // [7, 2048] f16
    CUdeviceptr df_s1_vals, df_s1_ids;    // [7, 64, 16] f32/u32
    CUdeviceptr df_cand_vals, df_cand_ids;// [7, 16] f32/u32
    CUdeviceptr df_blk_toks;              // [8] i32
    CUdeviceptr df_pos;                   // [1] u32
    CUdeviceptr df_out_toks;              // [7] i32
    CUgraphExec df_draft_graph = nullptr;

    // B=1 CUDA Graph
    CUgraph graph = nullptr;
    CUgraphExec graph_exec = nullptr;
    int state_parity = 0;
    std::unordered_map<uint32_t, CUgraphExec> batch_graphs;
    std::unordered_map<uint32_t, CUgraphExec> commit_graphs;
    CUgraphExec mtp_b1_graph = nullptr;
    uint32_t mtp_graph_vnt = 0;

    // Token history on host for PLE & Suffix Lookup!
    std::vector<int32_t> token_hist;
    int last_copy_pos = -1;
    int steps_since_copy = 999;
    int cur_copy_k = 15;
    int last_copy_acc = 0;
    int consec_full_63 = 0;

    // MTP adaptive-K state (conditional acceptance EMA per draft slot 0..7)
    float q_ema[8];
    int consec_full_acc = 0;

    void launch(CUfunction fn, uint32_t gx, uint32_t bx, void** args, uint32_t gy = 1, uint32_t gz = 1) {
        CU_CHECK(cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, stream, args, nullptr));
    }

    // ================= B=1 DECODE STEP (PROVEN 245.9 tok/s, 65/65 QA!) =================
    void enqueue_b1_step(bool run_lm_head = true, bool inc_pos = true) {
        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &d_tok, &d_x4}; launch(fn_embed, 1, 256, a); }
        uint32_t u1 = 1, nt33 = 33, nt32 = 32, nt_qkvz = 1536, nt_out = 256, nt_qsa_qkv = 1152, nt_ple = 1280;
        uint32_t nt_lm = 31040, n_lm = 248320;
        for (int l = 0; l < 40; ++l) {
            LayerPtrs& L = layers[l];
            if (l == 1) {
                void* a_cb[] = {&d_x4, &d_block_out, &d_inj, &L.ahc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4, 256, a_cb);
                void* a_pl[] = {&d_ple_ptrs, &d_tok, &d_ple_hist, &d_ple_mult, &d_ple_sizes, &d_ple_offs, &ple_scale, &eos_id, &d_ple_emb}; launch(fn_ple_lookup, 16, 128, a_pl);
                void* a_pkv[] = {&d_ple_kv_w, &d_ple_kv_s, &d_ple_emb, &d_qkvz, &nt_ple}; launch(fn_w8_2048_sk2, 320, 256, a_pkv);
                void* a_pg[] = {&d_x4, &d_qkvz, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_tok, &d_ple_hist}; launch(fn_ple_gate_conv, 4, 256, a_pg);
            }
            uint32_t dc = (l == 0 || l == 1) ? 0u : 1u;
            {
                void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &L.ahc_norm, &d_xn, &dc}; launch(fn_hc_cn, 4, 256, a_cn);
                void* a_dn[] = {&L.ahc_dw, &L.ahc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33}; launch(fn_hc_dn, 264, 256, a_dn);
                void* a_up[] = {&L.ahc_uw, &L.ahc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256, 256, a_up);
            }
            if (L.is_gdn) {
                void* a_qkvz[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &d_mixed, &d_qkvz, &nt_qkvz}; launch(fn_w4_2048_sk2, 384, 256, a_qkvz);
                CUdeviceptr gconv = d_gdn_conv[L.gdn_idx], gstate = d_gdn_state[L.gdn_idx];
                void* a_pre[] = {&d_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &d_qkvz, &L.gdn_conv1d, &gconv, &d_gdn_q, &d_gdn_k, &d_gdn_v, &d_gdn_dec, &d_gdn_bet}; launch(fn_gdn_pre, 96, 128, a_pre);
                void* a_rec[] = {&gstate, &d_gdn_q, &d_gdn_k, &d_gdn_v, &d_gdn_dec, &d_gdn_bet, &d_gdn_core_o}; launch(fn_gdn_recur_bf16, 256, 128, a_rec);
                CUdeviceptr d_z = d_qkvz + 8192 * 4;
                void* a_gn[] = {&d_gdn_core_o, &d_z, &L.gdn_norm, &d_attn_f16}; launch(fn_gdn_gnorm, 32, 128, a_gn);
                void* a_out[] = {&L.gdn_out_w, &L.gdn_out_s, &d_attn_f16, &d_block_out, &nt_out}; launch(fn_w4_4096_sk8, 256, 256, a_out);
            } else {
                void* a_qkv[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &d_mixed, &d_qkvz, &nt_qsa_qkv}; launch(fn_w8_2048_sk2, 288, 256, a_qkv);
                CUdeviceptr kc = d_kv_k[L.qsa_idx], vc = d_kv_v[L.qsa_idx];
                void* a_qp[] = {&d_qkvz, &L.qsa_qn, &L.qsa_kn, &d_cos, &d_sin, &d_pos, &d_qsa_q, &d_qsa_gate, &kc, &vc}; launch(fn_qsa_pre, 20, 256, a_qp);
                void* a_qa[] = {&d_qsa_q, &d_qsa_gate, &kc, &vc, &d_pos, &d_attn_f16}; launch(fn_qsa_attn, 16, 256, a_qa);
                void* a_qo[] = {&L.qsa_o_w, &L.qsa_o_s, &d_attn_f16, &d_block_out, &nt_out}; launch(fn_w8_4096_sk8, 256, 256, a_qo);
            }
            {
                void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &L.mhc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4, 256, a_cn);
                void* a_dn[] = {&L.mhc_dw, &L.mhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33}; launch(fn_hc_dn, 264, 256, a_dn);
                void* a_up[] = {&L.mhc_uw, &L.mhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256, 256, a_up);
            }
            {
                void* a_rg[] = {&L.router_w, &L.sh_gate_w, &d_mixed, &d_router_logits, &d_sh_gate}; launch(fn_router_gemv, 257, 128, a_rg);
                void* a_rt[] = {&d_router_logits, &d_topk_ids, &d_topk_w}; launch(fn_router_topk, 1, 256, a_rt);
                void* a_w13[] = {&L.w13_w, &L.w13_s, &L.w13_s2g, &L.w13_s2u, &L.sh_gu_w, &L.sh_gu_s, &d_mixed, &d_topk_ids, &d_moe_inter, &d_sh_inter}; launch(fn_moe_w13, 288, 256, a_w13);
                void* a_w2[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &L.sh_d_w, &L.sh_d_s, &d_moe_inter, &d_sh_inter, &d_topk_ids, &d_topk_w, &d_sh_gate, &d_block_out}; launch(fn_moe_w2, 256, 256, a_w2);
            }
        }
        {
            void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &d_fhc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4, 256, a_cn);
            void* a_dn[] = {&d_fhc_dw, &d_fhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt32}; launch(fn_hc_dn, 256, 256, a_dn);
            void* a_up[] = {&d_fhc_uw, &d_fhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256, 256, a_up);
        }
        if (run_lm_head) {
            void* a_pr[] = {&d_mixed, &d_lm_sumx, &d_lm_hnorm, &d_lm_bestkey, &d_lm_surv_cnt}; launch(fn_lm_prep, 1, 256, a_pr);
            void* a_sc[] = {&d_lm_hi4, &d_lm_s, &d_mixed, &d_lm_sumx, &d_lm_approx, &d_lm_bestkey, &nt_lm}; launch(fn_lm_screen, 328, 256, a_sc);
            void* a_tau[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &d_mixed, &d_lm_bestkey, &d_lm_tau}; launch(fn_lm_tau, 1, 32, a_tau);
            void* a_s82[] = {&d_lm_approx, &d_lm_rl2, &d_lm_hnorm, &d_lm_tau, &d_lm_surv_ids, &d_lm_surv_cnt, &n_lm}; launch(fn_lm_scan82, 82, 256, a_s82);
            void* a_ex[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &d_mixed, &d_lm_tau, &d_lm_surv_ids, &d_lm_surv_cnt, &d_tok}; launch(fn_lm_exact, 1, 256, a_ex);
        }
        if (inc_pos) { void* a_ip[] = {&d_pos}; launch(fn_inc_pos, 1, 1, a_ip); }
    }

    // ================= BATCHED mma.sync TARGET FORWARD (M = 1..64!) =================
    // Note: does NOT overwrite d_gdn_state/d_gdn_conv/d_ple_conv_st; writes end states to *_end!
    // Caller then calls commit_batch_state(M, n_acc) to commit exact accepted prefix!
    void run_hc_batch(uint32_t M, CUdeviceptr x4, CUdeviceptr bo, CUdeviceptr inj,
                      CUdeviceptr norm_w, CUdeviceptr dw, CUdeviceptr ds, CUdeviceptr uw, CUdeviceptr us,
                      CUdeviceptr mixed_out, uint32_t do_comb, uint32_t nt_down) {
        uint32_t m_blks = (M + 15) / 16;
        uint32_t kt64 = 64, ks2 = 2, sn = nt_down * 8;
        { void* a[] = {&x4, &bo, &inj, &norm_w, &db_xn, &do_comb, &db_hc_raw}; launch(b_hc_cn, 4, 256, a, M); }
        { void* a[] = {&dw, &ds, &db_xn, &db_hc_raw, &M, &nt_down, &kt64, &ks2}; launch(b_gemm_w8_sk, (nt_down + 3) / 4, 128, a, 32, m_blks); }
        { void* a[] = {&uw, &us, &db_hc_raw, &db_xn, &mixed_out, &inj, &M, &sn}; launch(b_hc_up_mix_mma, 256, 128, a, m_blks); }
    }

    void run_moe_batch(uint32_t M, CUdeviceptr mixed_in, CUdeviceptr block_out,
                       CUdeviceptr rw, CUdeviceptr sgw, CUdeviceptr sh_gu_w, CUdeviceptr sh_gu_s,
                       CUdeviceptr sh_d_w, CUdeviceptr sh_d_s,
                       CUdeviceptr w13_w, CUdeviceptr w13_s, CUdeviceptr w13_s2g, CUdeviceptr w13_s2u,
                       CUdeviceptr w2_w, CUdeviceptr w2_s, CUdeviceptr w2_s2) {
        uint32_t m_blks = (M + 15) / 16;
        uint32_t m8_blks = (M + 7) / 8;
        uint32_t max_ch = std::min<uint32_t>(M * 8, 256 + M);
        if (b_router_v2) {
            void* a[] = {&rw, &sgw, &mixed_in, &db_router_log, &db_sh_gate, &M}; launch(b_router_v2, 257, 32, a, m8_blks);
        } else {
            void* a[] = {&rw, &sgw, &mixed_in, &db_router_log, &db_sh_gate, &M}; launch(b_router_gemv, 257, 32, a);
        }
        { void* a[] = {&db_router_log, &db_topk_ids, &db_topk_w, &block_out}; launch(b_router_topk, M, 256, a); }
        { void* a[] = {&db_topk_ids, &M, &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks}; launch(b_moe_group, 1, 256, a); }
        { void* a[] = {&w13_w, &w13_s, &w13_s2g, &w13_s2u, &mixed_in, &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks, &db_moe_inter, &sh_gu_w, &sh_gu_s, &db_sh_inter, &M, &max_ch}; launch(b_moe_w13, 16, 128, a, max_ch + m_blks); }
        { void* a[] = {&w2_w, &w2_s, &w2_s2, &db_moe_inter, &db_topk_w, &db_chunk_eid, &db_chunk_off, &db_chunk_cnt, &db_sorted_ms, &db_num_chunks, &block_out, &sh_d_w, &sh_d_s, &db_sh_inter, &db_sh_gate, &M, &max_ch}; launch(b_moe_w2, 64, 128, a, max_ch + m_blks); }
    }

    void enqueue_target_batch_body(uint32_t M, bool run_lm_head, bool save_for_commit, bool capture_df_taps = false) {
        uint32_t m_blks = (M + 15) / 16;
        uint32_t u0 = 0, u1 = 1, kt16 = 16, kt32 = 32, ks8 = 8, ks4 = 4;
        uint32_t nt_qkvz = 1536, nt_out = 256, nt_qsa_qkv = 1152, nt_ple = 1280, nt_lm = 31040, n_lm = 248320;

        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &db_toks, &db_x4}; launch(b_embed, M, 256, a); }

        for (int l = 0; l < 40; ++l) {
            LayerPtrs& L = layers[l];
            if (l == 1) {
                { void* a[] = {&db_x4, &db_block_out, &db_inj, &L.ahc_norm, &db_xn, &u1, &db_hc_raw}; launch(b_hc_cn, 4, 256, a, M); }
                if (save_for_commit) {
                    CU_CHECK(cuMemcpyDtoDAsync(d_ple_x4_snap, db_x4, (uint64_t)M * 32768, stream));
                }
                { void* a[] = {&d_ple_ptrs, &db_toks, &d_ple_hist, &d_ple_mult, &d_ple_sizes, &d_ple_offs, &ple_scale, &eos_id, &db_ple_emb}; launch(b_ple_lookup, 16, 128, a, M); }
                CUdeviceptr pkv_dst = save_for_commit ? d_ple_kv_sav : db_qkvz;
                { void* a[] = {&d_ple_kv_w, &d_ple_kv_s, &db_ple_emb, &pkv_dst, &M, &nt_ple, &kt16, &u0}; launch(b_gemm_w8, 320, 128, a, m_blks); }
                { void* a[] = {&db_x4, &pkv_dst, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &M}; launch(b_ple_gate_conv, 4, 256, a); }
            }

            uint32_t dc = (l == 0 || l == 1) ? 0u : 1u;
            run_hc_batch(M, db_x4, db_block_out, db_inj, L.ahc_norm, L.ahc_dw, L.ahc_ds, L.ahc_uw, L.ahc_us, db_mixed, dc, 33);

            // DFlash2 target hidden-state taps: layers 20, 24, 28, 32, 36 attention input (db_mixed)
            if (capture_df_taps && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36)) {
                uint32_t slot = (uint32_t)((l - 20) / 4);
                void* at[] = {&db_mixed, &db_df_taps, &slot};
                launch(df_tap_copy, 1, 256, at, M);
            }

            if (L.is_gdn) {
                int gi = L.gdn_idx;
                CUdeviceptr qkvz_buf = save_for_commit ? d_sav_qkvz[gi] : db_qkvz;
                CUdeviceptr q_buf = save_for_commit ? d_sav_q[gi] : d_sav_q[0];
                CUdeviceptr k_buf = save_for_commit ? d_sav_k[gi] : d_sav_k[0];
                CUdeviceptr v_buf = save_for_commit ? d_sav_v[gi] : d_sav_v[0];
                CUdeviceptr dec_buf = save_for_commit ? d_sav_dec[gi] : d_sav_dec[0];
                CUdeviceptr bet_buf = save_for_commit ? d_sav_bet[gi] : d_sav_bet[0];
                { void* a[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &db_mixed, &qkvz_buf, &M, &nt_qkvz, &kt16}; launch(b_gemm_w4, 384, 128, a, m_blks); }
                { void* a[] = {&db_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &qkvz_buf, &L.gdn_conv1d,
                               &d_gdn_conv[gi], &d_gdn_conv_end[gi], &q_buf, &k_buf, &v_buf, &dec_buf, &bet_buf, &M}; launch(b_gdn_pre, 96, 128, a); }
                { void* a[] = {&d_gdn_state[gi], &d_gdn_state_end[gi], &q_buf, &k_buf, &v_buf, &dec_buf, &bet_buf, &db_gdn_core_o, &M}; launch(b_gdn_recur_multi, 256, 128, a); }
                { void* a[] = {&db_gdn_core_o, &qkvz_buf, &L.gdn_norm, &db_attn_f16, &db_block_out}; launch(b_gdn_gnorm, 32, 128, a, M); }
                { void* a[] = {&L.gdn_out_w, &L.gdn_out_s, &db_attn_f16, &db_block_out, &M, &nt_out, &kt32, &ks8}; launch(b_gemm_w4_sk, 64, 128, a, 4, m_blks); }
            } else {
                int qi = L.qsa_idx;
                { void* a[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &db_mixed, &db_qkvz, &M, &nt_qsa_qkv, &kt16, &u0}; launch(b_gemm_w8, 288, 128, a, m_blks); }
                { void* a[] = {&db_qkvz, &L.qsa_qn, &L.qsa_kn, &d_cos, &d_sin, &d_pos, &db_qsa_q, &db_qsa_gate, &d_kv_k[qi], &d_kv_v[qi]}; launch(b_qsa_pre, 20, 256, a, M); }
                if (M >= 16 && b_qsa_attn_mma) {
                    uint32_t m2_blks = (M + 1) / 2;
                    void* a[] = {&db_qsa_q, &db_qsa_gate, &d_kv_k[qi], &d_kv_v[qi], &d_pos, &db_attn_f16, &db_block_out, &M}; launch(b_qsa_attn_mma, 2, 128, a, m2_blks);
                } else {
                    void* a[] = {&db_qsa_q, &db_qsa_gate, &d_kv_k[qi], &d_kv_v[qi], &d_pos, &db_attn_f16, &db_block_out}; launch(b_qsa_attn, 16, 256, a, M);
                }
                { void* a[] = {&L.qsa_o_w, &L.qsa_o_s, &db_attn_f16, &db_block_out, &M, &nt_out, &kt32, &ks8}; launch(b_gemm_w8_sk, 64, 128, a, 4, m_blks); }
            }

            run_hc_batch(M, db_x4, db_block_out, db_inj, L.mhc_norm, L.mhc_dw, L.mhc_ds, L.mhc_uw, L.mhc_us, db_mixed, 1, 33);
            run_moe_batch(M, db_mixed, db_block_out, L.router_w, L.sh_gate_w, L.sh_gu_w, L.sh_gu_s, L.sh_d_w, L.sh_d_s,
                          L.w13_w, L.w13_s, L.w13_s2g, L.w13_s2u, L.w2_w, L.w2_s, L.w2_s2);
        }

        { void* a[] = {&db_x4, &db_block_out, &db_inj, &d_fhc_norm, &db_xn, &u1, &db_hc_raw}; launch(b_hc_cn, 4, 256, a, M); }
        CU_CHECK(cuMemcpyDtoDAsync(db_x4_post_l39, db_x4, (uint64_t)M * 32768, stream));
        uint32_t nt32 = 32, kt64 = 64, ks2 = 2, sn256 = 256;
        { void* a[] = {&d_fhc_dw, &d_fhc_ds, &db_xn, &db_hc_raw, &M, &nt32, &kt64, &ks2}; launch(b_gemm_w8_sk, 8, 128, a, 32, m_blks); }
        { void* a[] = {&d_fhc_uw, &d_fhc_us, &db_hc_raw, &db_xn, &db_mixed, &db_inj, &M, &sn256}; launch(b_hc_up_mix_mma, 256, 128, a, m_blks); }

        if (run_lm_head) {
            { void* a[] = {&db_mixed, &db_lm_sumx, &db_lm_hnorm, &db_lm_bestkey, &db_lm_surv_ids}; launch(b_lm_prep, M, 256, a); }
            { void* a[] = {&d_lm_hi4, &d_lm_s, &db_mixed, &db_lm_sumx, &db_lm_approx, &db_lm_bestkey, &M, &nt_lm}; launch(b_lm_screen, 656, 128, a, m_blks); }
            { void* a[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &db_mixed, &db_lm_bestkey, &db_lm_tau}; launch(b_lm_tau, 1, 32, a, M); }
            { void* a[] = {&db_lm_approx, &d_lm_rl2, &db_lm_hnorm, &db_lm_tau, &db_lm_surv_ids, &n_lm}; launch(b_lm_scan, 82, 256, a, M); }
            { void* a[] = {&d_lm_lo4, &d_lm_s, &db_mixed, &db_lm_sumx, &db_lm_approx, &db_lm_surv_ids, &db_lm_bestkey, &M, &nt_lm}; launch(b_lm_exact, 656, 128, a, m_blks); }
        }
    }

    void run_target_batch(const int32_t* toks, uint32_t M, uint32_t pos0, bool run_lm_head, bool save_for_commit,
                          int32_t* out_toks = nullptr, bool capture_df_taps = false) {
        CU_CHECK(cuMemcpyHtoDAsync(db_toks, toks, M * 4, stream));
        CU_CHECK(cuMemcpyHtoDAsync(d_pos, &pos0, 4, stream));

        bool is_bucket = (M <= 16) || (M == 24) || (M == 32) || (M == 48) || (M == 64) || (M == 96) || (M == 128);
        bool use_graph = is_bucket && ((save_for_commit && run_lm_head) || ((M == 64 || M == 128) && !save_for_commit && !run_lm_head));
        if (use_graph) {
            uint32_t key = (M << 4) | (capture_df_taps ? 8u : 0u) | (run_lm_head ? 4u : 0u) | (save_for_commit ? 2u : 0u) | (uint32_t)state_parity;
            auto it = batch_graphs.find(key);
            if (it == batch_graphs.end()) {
                CUgraph g = nullptr; CUgraphExec ge = nullptr;
                CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
                enqueue_target_batch_body(M, run_lm_head, save_for_commit, capture_df_taps);
                CU_CHECK(cuStreamEndCapture(stream, &g));
                CU_CHECK(cuGraphInstantiate(&ge, g, 0));
                cuGraphDestroy(g);
                batch_graphs[key] = ge;
                it = batch_graphs.find(key);
            }
            CU_CHECK(cuGraphLaunch(it->second, stream));
        } else {
            enqueue_target_batch_body(M, run_lm_head, save_for_commit, capture_df_taps);
        }

        if (run_lm_head && out_toks) {
            uint64_t bks[MAX_M];
            CU_CHECK(cuMemcpyDtoHAsync(bks, db_lm_bestkey, M * 8, stream));
            CU_CHECK(cuStreamSynchronize(stream));
            for (uint32_t i = 0; i < M; ++i) out_toks[i] = (int32_t)(bks[i] & 0xffffffffULL);
        }
    }

    void commit_batch_state(const int32_t* toks, uint32_t M, uint32_t n_acc) {
        if (n_acc == M) {
            for (int i = 0; i < 30; ++i) {
                std::swap(d_gdn_state[i], d_gdn_state_end[i]);
                std::swap(d_gdn_conv[i], d_gdn_conv_end[i]);
            }
            std::swap(d_ple_conv_st, d_ple_conv_end);
            state_parity ^= 1;
        } else if (n_acc <= 8) {
            uint32_t ckey = (n_acc << 1) | (uint32_t)state_parity;
            auto it = commit_graphs.find(ckey);
            if (it == commit_graphs.end()) {
                CUgraph g = nullptr; CUgraphExec ge = nullptr;
                CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
                CUdeviceptr null_ptr = 0;
                for (int i = 0; i < 30; ++i) {
                    void* ac[] = {&d_sav_qkvz[i], &d_gdn_conv[i], &n_acc};
                    launch(b_gdn_conv_commit, 64, 128, ac);
                    void* ar[] = {&d_gdn_state[i], &d_gdn_state[i], &d_sav_q[i], &d_sav_k[i], &d_sav_v[i], &d_sav_dec[i], &d_sav_bet[i], &null_ptr, &n_acc};
                    launch(b_gdn_recur_multi, 256, 128, ar);
                }
                void* ap[] = {&d_ple_x4_snap, &d_ple_kv_sav, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &n_acc};
                launch(b_ple_gate_conv, 4, 256, ap);
                CU_CHECK(cuMemcpyDtoDAsync(d_ple_conv_st, d_ple_conv_end, 8192 * 9 * 4, stream));
                CU_CHECK(cuStreamEndCapture(stream, &g));
                CU_CHECK(cuGraphInstantiate(&ge, g, 0));
                cuGraphDestroy(g);
                commit_graphs[ckey] = ge;
                it = commit_graphs.find(ckey);
            }
            CU_CHECK(cuGraphLaunch(it->second, stream));
        } else {
            // Direct launch for large partial lookup commits (avoids 4ms one-off CUDA graph capture stall!)
            CUdeviceptr null_ptr = 0;
            for (int i = 0; i < 30; ++i) {
                void* ac[] = {&d_sav_qkvz[i], &d_gdn_conv[i], &n_acc};
                launch(b_gdn_conv_commit, 64, 128, ac);
                void* ar[] = {&d_gdn_state[i], &d_gdn_state[i], &d_sav_q[i], &d_sav_k[i], &d_sav_v[i], &d_sav_dec[i], &d_sav_bet[i], &null_ptr, &n_acc};
                launch(b_gdn_recur_multi, 256, 128, ar);
            }
            void* ap[] = {&d_ple_x4_snap, &d_ple_kv_sav, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_ple_conv_end, &n_acc};
            launch(b_ple_gate_conv, 4, 256, ap);
            CU_CHECK(cuMemcpyDtoDAsync(d_ple_conv_st, d_ple_conv_end, 8192 * 9 * 4, stream));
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

    // ================= BARE-METAL PTX DFLASH2 DRAFTER (MODE=dflash) =================
    void run_df_ctx_append(CUdeviceptr taps_ptr, uint32_t M, uint32_t pos0) {
        uint32_t m_blks = (M + 15) / 16;
        uint32_t u0 = 0, nt256 = 256, kt80 = 80, ks20 = 20, nt64 = 64, kt16 = 16;
        CU_CHECK(cuMemsetD8Async(df_ctx_raw, 0, (uint64_t)M * 2048 * 4, stream));
        { void* a[] = {&df.fc_w, &df.fc_s, &taps_ptr, &df_ctx_raw, &M, &nt256, &kt80, &ks20}; launch(b_gemm_w8_sk, 64, 128, a, 4, m_blks); }
        { void* a[] = {&df_ctx_raw, &df.hidden_norm, &df_ctx_norm}; launch(df_rmsnorm, M, 256, a); }
        for (int dl = 0; dl < 5; ++dl) {
            CUdeviceptr kw = df.L[dl].qkv_w + 256ULL * 16 * 32 * 8 * 4; // rows [2048..2560) = K(256)+V(256)
            CUdeviceptr ks = df.L[dl].qkv_s + 256ULL * 16 * 8 * 2;
            { void* a[] = {&kw, &ks, &df_ctx_norm, &df_ctx_kv_raw, &M, &nt64, &kt16, &u0}; launch(b_gemm_w8, 16, 128, a, m_blks); }
            { void* a[] = {&df_ctx_kv_raw, &df.L[dl].k_norm, &df_cos, &df_sin, &df_kv_k[dl], &df_kv_v[dl], &pos0}; launch(df_ctx_kv_nr, 2, 64, a, M); }
        }
    }

    void flush_df_pending() {
        if (df_pend_cnt <= 0) return;
        for (int off = 0; off < df_pend_cnt; off += MAX_M) {
            uint32_t ch = (uint32_t)std::min(MAX_M, df_pend_cnt - off);
            run_df_ctx_append(df_pend_taps + (uint64_t)off * 10240 * 2, ch, (uint32_t)(df_pend_pos0 + off));
        }
        df_pend_cnt = 0;
    }

    void enqueue_df_draft_body() {
        uint32_t M8 = 8, M7 = 7, m_blks = 1, u0 = 0, u1 = 1;
        uint32_t nt64 = 64, nt256 = 256, nt320 = 320, nt1536 = 1536;
        uint32_t kt16 = 16, kt48 = 48, ks4 = 4, ks8 = 8, ks12 = 12, inter6144 = 6144, nt_lm = 31040;

        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &df_blk_toks, &df_hid}; launch(df_embed, 8, 256, a); }
        { void* a[] = {&df_hid, &df.L[0].in_norm, &df_normed}; launch(df_rmsnorm, 8, 256, a); }

        for (int dl = 0; dl < 5; ++dl) {
            DFlashLayerPtrs& DL = df.L[dl];
            // Attention conv.prepare
            CU_CHECK(cuMemsetD8Async(df_conv_coeff, 0, 8 * 512 * 4, stream));
            { void* a[] = {&DL.attn_conv_w, &DL.attn_conv_s, &df_normed, &df_conv_coeff, &M8, &nt64, &kt16, &ks4}; launch(b_gemm_w8_sk, 16, 128, a, 4, m_blks); }
            { void* a[] = {&df_normed, &DL.attn_conv_base, &df_conv_coeff, &df_conv_in}; launch(df_conv_prep, 8, 256, a, 8); }
            // QKV + norm/RoPE + GQA attn + O proj (use direct gemm_w8 for qkv_w: 80 CTAs, zero memset/atomics!)
            { void* a[] = {&DL.qkv_w, &DL.qkv_s, &df_conv_in, &df_qkv, &M8, &nt320, &kt16, &u0}; launch(b_gemm_w8, 80, 128, a, m_blks); }
            { void* a[] = {&df_qkv, &DL.q_norm, &DL.k_norm, &df_cos, &df_sin, &df_pos, &df_q, &df_blk_k, &df_blk_v}; launch(df_qkv_nr_blk, 18, 64, a, 8); }
            { void* a[] = {&df_q, &df_kv_k[dl], &df_kv_v[dl], &df_blk_k, &df_blk_v, &df_pos, &df_attn_o}; launch(df_gqa_attn, 16, 256, a, 8); }
            CU_CHECK(cuMemsetD8Async(df_sub_out, 0, 8 * 2048 * 4, stream));
            { void* a[] = {&DL.o_w, &DL.o_s, &df_attn_o, &df_sub_out, &M8, &nt256, &kt16, &ks4}; launch(b_gemm_w8_sk, 64, 128, a, 4, m_blks); }
            // Fused attention conv.finish + residual + post_attention_layernorm
            { void* a[] = {&df_sub_out, &DL.attn_conv_base, &df_conv_coeff, &df_hid, &DL.post_norm, &df_normed, &u1}; launch(df_conv_fin_res_norm, 8, 256, a); }

            // MLP conv.prepare
            CU_CHECK(cuMemsetD8Async(df_conv_coeff, 0, 8 * 512 * 4, stream));
            { void* a[] = {&DL.mlp_conv_w, &DL.mlp_conv_s, &df_normed, &df_conv_coeff, &M8, &nt64, &kt16, &ks4}; launch(b_gemm_w8_sk, 16, 128, a, 4, m_blks); }
            { void* a[] = {&df_normed, &DL.mlp_conv_base, &df_conv_coeff, &df_conv_in}; launch(df_conv_prep, 8, 256, a, 8); }
            // Gate+Up (direct gemm_w8: 384 CTAs, zero memset/atomics!) + SwiGLU + Down
            { void* a[] = {&DL.gu_w, &DL.gu_s, &df_conv_in, &df_mlp_gu, &M8, &nt1536, &kt16, &u0}; launch(b_gemm_w8, 384, 128, a, m_blks); }
            { void* a[] = {&df_mlp_gu, &df_mlp_inter, &inter6144}; launch(b_silu_mul, 24, 256, a, 8); }
            CU_CHECK(cuMemsetD8Async(df_sub_out, 0, 8 * 2048 * 4, stream));
            { void* a[] = {&DL.d_w, &DL.d_s, &df_mlp_inter, &df_sub_out, &M8, &nt256, &kt48, &ks12}; launch(b_gemm_w8_sk, 64, 128, a, 4, m_blks); }
            // Fused MLP conv.finish + residual + next layer in_norm (when dl < 4)
            uint32_t do_next = (dl < 4) ? 1u : 0u;
            CUdeviceptr next_nw = (dl < 4) ? df.L[dl + 1].in_norm : df.norm;
            { void* a[] = {&df_sub_out, &DL.mlp_conv_base, &df_conv_coeff, &df_hid, &next_nw, &df_normed, &do_next}; launch(df_conv_fin_res_norm, 8, 256, a); }
        }

        // Final norm on slots 1..7 (offset +8192 bytes = row 1 of df_hid)
        CUdeviceptr hid_1_7 = df_hid + 8192;
        { void* a[] = {&hid_1_7, &df.norm, &df_out_f16}; launch(df_rmsnorm, 7, 256, a); }
        // Target LM head screen (M=7, full 248K vocab hi4 screen -> db_lm_approx[7, 248320])
        { void* a[] = {&df_out_f16, &db_lm_sumx, &db_lm_hnorm, &db_lm_bestkey, &db_lm_surv_ids}; launch(b_lm_prep, 7, 256, a); }
        { void* a[] = {&d_lm_hi4, &d_lm_s, &df_out_f16, &db_lm_sumx, &db_lm_approx, &db_lm_bestkey, &M7, &nt_lm}; launch(b_lm_screen, 656, 128, a, m_blks); }
        // 2-stage top-16 + CandidateSelector greedy_path -> df_out_toks[0..6]
        { void* a[] = {&db_lm_approx, &df_s1_vals, &df_s1_ids}; launch(df_topk16_s1, 64, 256, a, 7); }
        { void* a[] = {&df_s1_vals, &df_s1_ids, &df_cand_vals, &df_cand_ids}; launch(df_topk16_s2, 7, 256, a); }
        { void* a[] = {&df_out_f16, &df.sel_proj, &df.sel_pred, &df.sel_succ, &df_cand_vals, &df_cand_ids, &df_blk_toks, &df_out_toks}; launch(df_cand_sel, 1, 256, a); }
    }

    void run_df_draft_7(int32_t anchor_tok, uint32_t ctx_len, int32_t* out7) {
        int32_t toks8[8] = {anchor_tok, 248077, 248077, 248077, 248077, 248077, 248077, 248077};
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
        CU_CHECK(cuMemcpyDtoHAsync(out7, df_out_toks, 28, stream));
        CU_CHECK(cuStreamSynchronize(stream));
    }

    int32_t run_mtp_step(const int32_t* toks, CUdeviceptr multi_hid_ptr, uint32_t M, uint32_t pos0,
                         bool predict_last, uint32_t draft_vocab_nt = 31040) {
        uint32_t m_blks = (M + 15) / 16, m4 = M * 4, m4_blks = (m4 + 15) / 16;
        uint32_t u0 = 0, u1 = 1, kt16 = 16, kt32 = 32, ks8 = 8, nt256 = 256, nt_qsa_qkv = 1152;

        CU_CHECK(cuMemcpyHtoDAsync(db_toks, toks, M * 4, stream));
        CU_CHECK(cuMemcpyHtoDAsync(dm_pos, &pos0, 4, stream));
        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &db_toks, &dm_emb_x4}; launch(b_embed, M, 256, a); }
        { void* a[] = {&dm_emb_x4, &multi_hid_ptr, &mtp.pre_norm_emb, &mtp.pre_norm_hid, &dm_emb_norm, &dm_hid_norm}; launch(b_mtp_pre_norm, 5, 256, a, M); }
        { void* a[] = {&mtp.fc_emb_w, &mtp.fc_emb_s, &dm_emb_norm, &dm_fc_emb, &M, &nt256, &kt16, &u0}; launch(b_gemm_w8, 64, 128, a, m_blks); }
        { void* a[] = {&mtp.fc_hid_w, &mtp.fc_hid_s, &dm_hid_norm, &dm_fc_hid, &m4, &nt256, &kt16, &u0}; launch(b_gemm_w8, 64, 128, a, m4_blks); }
        { void* a[] = {&dm_fc_emb, &dm_fc_hid, &db_x4}; launch(b_mtp_combine, 4, 256, a, M); }

        run_hc_batch(M, db_x4, db_block_out, db_inj, mtp.ahc_norm, mtp.ahc_dw, mtp.ahc_ds, mtp.ahc_uw, mtp.ahc_us, db_mixed, 0, 33);
        { void* a[] = {&mtp.qsa_qkv_w, &mtp.qsa_qkv_s, &db_mixed, &db_qkvz, &M, &nt_qsa_qkv, &kt16, &u0}; launch(b_gemm_w8, 288, 128, a, m_blks); }
        { void* a[] = {&db_qkvz, &mtp.qsa_qn, &mtp.qsa_kn, &d_cos, &d_sin, &dm_pos, &db_qsa_q, &db_qsa_gate, &d_mtp_kv_k, &d_mtp_kv_v}; launch(b_qsa_pre, 20, 256, a, M); }
        if (!predict_last) return 0;
        { void* a[] = {&db_qsa_q, &db_qsa_gate, &d_mtp_kv_k, &d_mtp_kv_v, &dm_pos, &db_attn_f16, &db_block_out}; launch(b_qsa_attn, 16, 256, a, M); }
        { void* a[] = {&mtp.qsa_o_w, &mtp.qsa_o_s, &db_attn_f16, &db_block_out, &M, &nt256, &kt32, &ks8}; launch(b_gemm_w8_sk, 64, 128, a, 4, m_blks); }

        run_hc_batch(M, db_x4, db_block_out, db_inj, mtp.mhc_norm, mtp.mhc_dw, mtp.mhc_ds, mtp.mhc_uw, mtp.mhc_us, db_mixed, 1, 33);
        run_moe_batch(M, db_mixed, db_block_out, mtp.router_w, mtp.sh_gate_w, mtp.sh_gu_w, mtp.sh_gu_s, mtp.sh_d_w, mtp.sh_d_s,
                      mtp.w13_w, mtp.w13_s, mtp.w13_s2g, mtp.w13_s2u, mtp.w2_w, mtp.w2_s, mtp.w2_s2);
        { void* a[] = {&db_x4, &db_block_out, &db_inj, &mtp.fhc_norm, &db_xn, &u1, &db_hc_raw}; launch(b_hc_cn, 4, 256, a, M); }
        CU_CHECK(cuMemcpyDtoDAsync(dm_last_hid, db_x4 + (uint64_t)(M - 1) * 32768, 32768, stream));
        CUdeviceptr xn_last = db_xn + (uint64_t)(M - 1) * 16384;
        uint32_t nt32 = 32;
        { void* a[] = {&mtp.fhc_dw, &mtp.fhc_ds, &xn_last, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt32}; launch(fn_hc_dn, 256, 256, a); }
        { void* a[] = {&mtp.fhc_uw, &mtp.fhc_us, &d_hc_down, &xn_last, &d_mixed}; launch(fn_hc_up, 256, 256, a); }
        { void* a[] = {&d_mixed, &d_lm_sumx, &d_lm_hnorm, &d_lm_bestkey, &d_lm_surv_cnt}; launch(fn_lm_prep, 1, 256, a); }
        { void* a[] = {&d_lm_hi4, &d_lm_s, &d_mixed, &d_lm_sumx, &d_lm_approx, &d_lm_bestkey, &draft_vocab_nt}; launch(fn_lm_screen, 328, 256, a); }
        uint64_t bk = 0;
        CU_CHECK(cuMemcpyDtoHAsync(&bk, d_lm_bestkey, 8, stream));
        CU_CHECK(cuStreamSynchronize(stream));
        return (int32_t)(bk & 0xffffffffULL);
    }

    void enqueue_mtp_b1_body(uint32_t draft_vocab_nt) {
        uint32_t u0 = 0, u1 = 1, nt33 = 33, nt32 = 32, nt_qsa_qkv = 1152, nt256 = 256, kt16 = 16, m4 = 4;
        { void* a[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &d_tok, &dm_emb_x4}; launch(fn_embed, 1, 256, a); }
        { void* a[] = {&dm_emb_x4, &dm_last_hid, &mtp.pre_norm_emb, &mtp.pre_norm_hid, &dm_emb_norm, &dm_hid_norm}; launch(b_mtp_pre_norm, 5, 256, a, 1); }
        { void* a[] = {&mtp.fc_emb_w, &mtp.fc_emb_s, &dm_emb_norm, &dm_fc_emb, &nt256}; launch(fn_w8_2048_sk4, 128, 256, a); }
        { void* a[] = {&mtp.fc_hid_w, &mtp.fc_hid_s, &dm_hid_norm, &dm_fc_hid, &m4, &nt256, &kt16, &u0}; launch(b_gemm_w8, 64, 128, a, 1); }
        { void* a[] = {&dm_fc_emb, &dm_fc_hid, &d_x4}; launch(b_mtp_combine, 4, 256, a, 1); }

        { void* a[] = {&d_x4, &d_block_out, &d_inj, &mtp.ahc_norm, &d_xn, &u0}; launch(fn_hc_cn, 4, 256, a); }
        { void* a[] = {&mtp.ahc_dw, &mtp.ahc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33}; launch(fn_hc_dn, 264, 256, a); }
        { void* a[] = {&mtp.ahc_uw, &mtp.ahc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256, 256, a); }

        { void* a[] = {&mtp.qsa_qkv_w, &mtp.qsa_qkv_s, &d_mixed, &d_qkvz, &nt_qsa_qkv}; launch(fn_w8_2048_sk2, 288, 256, a); }
        { void* a[] = {&d_qkvz, &mtp.qsa_qn, &mtp.qsa_kn, &d_cos, &d_sin, &dm_pos, &d_qsa_q, &d_qsa_gate, &d_mtp_kv_k, &d_mtp_kv_v}; launch(fn_qsa_pre, 20, 256, a); }
        { void* a[] = {&d_qsa_q, &d_qsa_gate, &d_mtp_kv_k, &d_mtp_kv_v, &dm_pos, &d_attn_f16}; launch(fn_qsa_attn, 16, 256, a); }
        { void* a[] = {&mtp.qsa_o_w, &mtp.qsa_o_s, &d_attn_f16, &d_block_out, &nt256}; launch(fn_w8_4096_sk8, 256, 256, a); }

        { void* a[] = {&d_x4, &d_block_out, &d_inj, &mtp.mhc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4, 256, a); }
        { void* a[] = {&mtp.mhc_dw, &mtp.mhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33}; launch(fn_hc_dn, 264, 256, a); }
        { void* a[] = {&mtp.mhc_uw, &mtp.mhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256, 256, a); }

        { void* a[] = {&mtp.router_w, &mtp.sh_gate_w, &d_mixed, &d_router_logits, &d_sh_gate}; launch(fn_router_gemv, 257, 128, a); }
        { void* a[] = {&d_router_logits, &d_topk_ids, &d_topk_w}; launch(fn_router_topk, 1, 256, a); }
        { void* a[] = {&mtp.w13_w, &mtp.w13_s, &mtp.w13_s2g, &mtp.w13_s2u, &mtp.sh_gu_w, &mtp.sh_gu_s, &d_mixed, &d_topk_ids, &d_moe_inter, &d_sh_inter}; launch(fn_moe_w13, 288, 256, a); }
        { void* a[] = {&mtp.w2_w, &mtp.w2_s, &mtp.w2_s2, &mtp.sh_d_w, &mtp.sh_d_s, &d_moe_inter, &d_sh_inter, &d_topk_ids, &d_topk_w, &d_sh_gate, &d_block_out}; launch(fn_moe_w2, 256, 256, a); }

        { void* a[] = {&d_x4, &d_block_out, &d_inj, &mtp.fhc_norm, &d_xn, &u1}; launch(fn_hc_cn, 4, 256, a); }
        CU_CHECK(cuMemcpyDtoDAsync(dm_last_hid, d_x4, 32768, stream));
        { void* a[] = {&mtp.fhc_dw, &mtp.fhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt32}; launch(fn_hc_dn, 256, 256, a); }
        { void* a[] = {&mtp.fhc_uw, &mtp.fhc_us, &d_hc_down, &d_xn, &d_mixed}; launch(fn_hc_up, 256, 256, a); }
        { void* a[] = {&d_mixed, &d_lm_sumx, &d_lm_hnorm, &d_lm_bestkey, &d_lm_surv_cnt}; launch(fn_lm_prep, 1, 256, a); }
        { void* a[] = {&d_lm_hi4, &d_lm_s, &d_mixed, &d_lm_sumx, &d_lm_approx, &d_lm_bestkey, &draft_vocab_nt}; launch(fn_lm_screen, 328, 256, a); }
    }

    int32_t run_mtp_b1(int32_t tok, CUdeviceptr /*multi_hid_ptr*/, uint32_t pos, uint32_t draft_vocab_nt = 31040) {
        if (!mtp_b1_graph || mtp_graph_vnt != draft_vocab_nt) {
            if (mtp_b1_graph) cuGraphExecDestroy(mtp_b1_graph);
            CUgraph g = nullptr;
            CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
            enqueue_mtp_b1_body(draft_vocab_nt);
            CU_CHECK(cuStreamEndCapture(stream, &g));
            CU_CHECK(cuGraphInstantiate(&mtp_b1_graph, g, 0));
            cuGraphDestroy(g);
            mtp_graph_vnt = draft_vocab_nt;
        }
        CU_CHECK(cuMemcpyHtoDAsync(d_tok, &tok, 4, stream));
        CU_CHECK(cuMemcpyHtoDAsync(dm_pos, &pos, 4, stream));
        CU_CHECK(cuGraphLaunch(mtp_b1_graph, stream));
        uint64_t bk = 0;
        CU_CHECK(cuMemcpyDtoHAsync(&bk, d_lm_bestkey, 8, stream));
        CU_CHECK(cuStreamSynchronize(stream));
        return (int32_t)(bk & 0xffffffffULL);
    }

    // ================= ZERO-LATENCY SUFFIX / PROMPT LOOKUP DRAFTER =================
    // Searches `hist` (all tokens so far, including current token `cur_tok` at the end!)
    // Returns number of suffix-drafted tokens written into `drafts` (0 if no confident match).
    int suffix_lookup_draft(const std::vector<int32_t>& seq, int max_k, int32_t* drafts, int min_match = 5) {
        int n = (int)seq.size();
        if (n < 6 || max_k <= 0) return 0;

        // First: if we were recently in a real copy streak (acc >= 6), allow instant 2-gram re-lock within [-8, +96] of last_copy_pos!
        int best_pos = -1, best_len = 0;
        if (last_copy_pos >= 0 && steps_since_copy <= 8 && last_copy_acc >= 6) {
            int lo = std::max(2, last_copy_pos - 8);
            int hi = std::min(n - 3, last_copy_pos + 96);
            for (int p = lo; p <= hi; ++p) {
                int l = 0;
                while (l < 24 && p - l >= 0 && seq[p - l] == seq[n - 1 - l]) ++l;
                if (l >= 2 && l > best_len) { best_len = l; best_pos = p; }
            }
            // Instant 1-token delimiter re-lock right after an in-place edit (e.g. renamed identifier -> next token matches!)
            if (best_pos < 0 && steps_since_copy <= 3 && last_copy_acc >= 6) {
                int lo1 = std::max(1, last_copy_pos);
                int hi1 = std::min(n - 3, last_copy_pos + 6);
                for (int p = lo1; p <= hi1; ++p) {
                    if (seq[p] == seq[n - 1]) { best_pos = p; best_len = 1; break; }
                }
            }
        }
        // Global scan: latest longest match >= min_match!
        if (best_pos < 0) {
            int32_t t_last = seq[n - 1], t_prev = seq[n - 2], t_prev2 = seq[n - 3];
            for (int p = n - 2; p >= min_match - 1; --p) {
                if (seq[p] == t_last && seq[p - 1] == t_prev && seq[p - 2] == t_prev2) {
                    int l = 3;
                    while (l < 32 && p - l >= 0 && seq[p - l] == seq[n - 1 - l]) ++l;
                    if (l >= min_match && l > best_len) {
                        best_len = l; best_pos = p;
                        if (best_len >= 12) break;
                    }
                }
            }
        }
        if (best_pos < 0 || best_pos + 1 >= n) return 0;
        int avail = std::min(max_k, n - 1 - best_pos);
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) drafts[i] = seq[best_pos + 1 + i];
        last_copy_pos = best_pos + 1;
        return avail;
    }

    int choose_adaptive_k(int k_max, float t_base_ms = 5.1f, float t_step_ms = 0.62f) {
        if (k_max <= 1) return k_max;
        int best_k = 1;
        float best_rate = 1.0f / t_base_ms;
        float prod = 1.0f, exp_toks = 1.0f;
        for (int k = 1; k <= k_max; ++k) {
            prod *= q_ema[k - 1];
            exp_toks += prod;
            float rate = exp_toks / (t_base_ms + k * t_step_ms);
            if (rate > best_rate) { best_rate = rate; best_k = k; }
        }
        if (consec_full_acc >= 2 && best_k < k_max) best_k = std::min(k_max, best_k + 1);
        return best_k;
    }
};

static void load_file_to_gpu(const char* path, CUdeviceptr dst, uint64_t total_bytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open arena"); exit(1); }
    const size_t CHUNK = 128 * 1024 * 1024;
    void* hbuf = nullptr; CU_CHECK(cuMemHostAlloc(&hbuf, CHUNK, 0));
    uint64_t done = 0;
    while (done < total_bytes) {
        size_t to_read = (total_bytes - done < CHUNK) ? (size_t)(total_bytes - done) : CHUNK;
        size_t got = 0;
        while (got < to_read) { ssize_t r = read(fd, (char*)hbuf + got, to_read - got); if (r <= 0) { perror("read arena"); exit(1); } got += r; }
        CU_CHECK(cuMemcpyHtoD(dst + done, hbuf, got));
        done += got;
    }
    CU_CHECK(cuMemFreeHost(hbuf)); close(fd);
}

extern "C" {

Qwen4SpecEngine* q4s_create(
    const char* arena_bin, uint64_t arena_bytes,
    const char* core_cubin, const char* ops_cubin, const char* batch_cubin,
    const char* ple_safetensors, const uint64_t* ple_shard_file_offsets,
    const char** tensor_names, const uint64_t* tensor_offsets, int num_tensors,
    float ple_scale, int max_seq
) {
    CU_CHECK(cuInit(0));
    CUdevice dev; CU_CHECK(cuDeviceGet(&dev, 0));
    auto* E = new Qwen4SpecEngine();
    CU_CHECK(cuDevicePrimaryCtxRetain(&E->ctx, dev));
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamCreate(&E->stream, CU_STREAM_NON_BLOCKING));
    E->arena_bytes = arena_bytes; E->ple_scale = ple_scale; E->max_seq = max_seq;

    CU_CHECK(cuModuleLoad(&E->mod_core, core_cubin));
    CU_CHECK(cuModuleLoad(&E->mod_ops, ops_cubin));
    CU_CHECK(cuModuleLoad(&E->mod_batch, batch_cubin));
    auto gf = [](CUmodule m, const char* n) { CUfunction f; CU_CHECK(cuModuleGetFunction(&f, m, n)); return f; };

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
    E->fn_gdn_gnorm = gf(E->mod_ops, "gdn_gated_norm_m1");
    E->fn_qsa_pre = gf(E->mod_ops, "qsa_norm_rope_kv_m1");
    E->fn_qsa_attn = gf(E->mod_ops, "qsa_flash_decode_m1");
    E->fn_router_gemv = gf(E->mod_ops, "router_gemv_bf16_m1");
    E->fn_router_topk = gf(E->mod_ops, "router_softmax_topk8_m1");
    E->fn_lm_prep = gf(E->mod_ops, "lm_head_prep_m1");
    E->fn_lm_tau = gf(E->mod_ops, "lm_head_rescore_tau_m1");
    E->fn_lm_scan82 = gf(E->mod_ops, "lm_head_rescore_scan82_m1");
    E->fn_lm_exact = gf(E->mod_ops, "lm_head_rescore_exact_m1");
    E->fn_inc_pos = gf(E->mod_ops, "inc_pos_m1");

    E->b_gemm_w8 = gf(E->mod_batch, "gemm_w8_mma"); E->b_gemm_w8_sk = gf(E->mod_batch, "gemm_w8_mma_sk"); E->b_gemm_w8_sk_scale = gf(E->mod_batch, "gemm_w8_mma_sk_scale"); E->b_gemm_w4_sk = gf(E->mod_batch, "gemm_w4_mma_sk"); E->b_hc_up_mix_mma = gf(E->mod_batch, "hc_up_mix_mma");
    E->b_gemm_w4 = gf(E->mod_batch, "gemm_w4_mma");
    E->b_moe_group = gf(E->mod_batch, "moe_group_experts");
    E->b_moe_w13 = gf(E->mod_batch, "moe_w13_dedup_mma");
    E->b_moe_w2 = gf(E->mod_batch, "moe_w2_dedup_mma");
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
    E->b_gdn_gnorm = gf(E->mod_batch, "gdn_gnorm_batch");
    E->b_qsa_pre = gf(E->mod_batch, "qsa_norm_rope_kv_batch");
    E->b_qsa_attn = gf(E->mod_batch, "qsa_flash_causal_batch");
    E->b_mtp_pre_norm = gf(E->mod_batch, "mtp_pre_fc_norm_batch");
    E->b_mtp_combine = gf(E->mod_batch, "mtp_combine_x4_batch");

    // Load optional DFlash2 PTX module alongside batch_cubin
    {
        std::string bp(batch_cubin);
        size_t sl = bp.find_last_of('/');
        std::string df_path = (sl == std::string::npos ? "" : bp.substr(0, sl + 1)) + "kernels_dflash_sm86.cubin";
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
            E->df_cand_sel = gf(E->mod_df, "df_candidate_select");
            E->b_qsa_attn_gqa8 = gf(E->mod_df, "qsa_flash_gqa8_batch");
            E->b_qsa_attn_mma = gf(E->mod_df, "qsa_flash_mma");
            E->b_router_v2 = gf(E->mod_df, "router_gemv_bf16_v2");
        }
    }

    CU_CHECK(cuMemAlloc(&E->d_arena, arena_bytes));
    load_file_to_gpu(arena_bin, E->d_arena, arena_bytes);

    std::unordered_map<std::string, CUdeviceptr> mp;
    for (int i = 0; i < num_tensors; ++i) mp[tensor_names[i]] = E->d_arena + tensor_offsets[i];
    auto P = [&](const std::string& k) -> CUdeviceptr {
        auto it = mp.find(k); if (it == mp.end()) { fprintf(stderr, "Missing: %s\n", k.c_str()); exit(1); } return it->second;
    };

    E->d_embed_w = P("embed.w"); E->d_embed_s = P("embed.s"); E->d_embed_s2 = P("embed.s2");
    E->d_lm_hi4 = P("lm_head.hi4"); E->d_lm_lo4 = P("lm_head.lo4"); E->d_lm_s = P("lm_head.s"); E->d_lm_rl2 = P("lm_head.rl2");
    E->d_fhc_norm = P("final_hc.norm"); E->d_fhc_dw = P("final_hc.down_w"); E->d_fhc_ds = P("final_hc.down_s");
    E->d_fhc_uw = P("final_hc.up_w"); E->d_fhc_us = P("final_hc.up_s");
    E->d_ple_kv_w = P("ple.kv_w"); E->d_ple_kv_s = P("ple.kv_s");
    E->d_ple_nk = P("ple.norm_key"); E->d_ple_nq = P("ple.norm_query"); E->d_ple_nc = P("ple.norm_conv");
    E->d_ple_conv1d = P("ple.conv1d"); E->d_ple_mult = P("ple.mult"); E->d_ple_offs = P("ple.offs"); E->d_ple_sizes = P("ple.sizes");

    int gi = 0, qi = 0;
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
        }
        L.router_w = P(op+".moe.router_w"); L.sh_gate_w = P(op+".moe.sh_gate_w");
        L.sh_gu_w = P(op+".moe.sh_gu_w"); L.sh_gu_s = P(op+".moe.sh_gu_s");
        L.sh_d_w = P(op+".moe.sh_d_w"); L.sh_d_s = P(op+".moe.sh_d_s");
        L.w13_w = P(op+".moe.w13_w"); L.w13_s = P(op+".moe.w13_s"); L.w13_s2g = P(op+".moe.w13_s2g"); L.w13_s2u = P(op+".moe.w13_s2u");
        L.w2_w = P(op+".moe.w2_w"); L.w2_s = P(op+".moe.w2_s"); L.w2_s2 = P(op+".moe.w2_s2");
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

    // Load 20.5 GB PLE ngram table into UVA pinned host memory
    {
        int fd = open(ple_safetensors, O_RDONLY);
        if (fd < 0) { perror("open ple"); exit(1); }
        uint64_t fsz = lseek(fd, 0, SEEK_END);
        CU_CHECK(cuMemHostAlloc(&E->h_ple, fsz, CU_MEMHOSTALLOC_DEVICEMAP));
        const int NT = 16; std::vector<std::thread> ths; uint64_t per = (fsz + NT - 1) / NT;
        for (int t = 0; t < NT; ++t) {
            uint64_t s = (uint64_t)t * per, e = std::min(fsz, s + per);
            if (s >= e) break;
            ths.emplace_back([fd, base=(char*)E->h_ple, s, e]() {
                uint64_t c = s;
                while (c < e) { ssize_t r = pread(fd, base + c, std::min<size_t>(e - c, 1ULL << 26), (off_t)c); if (r <= 0) { perror("pread ple"); exit(1); } c += r; }
            });
        }
        for (auto& th : ths) th.join();
        close(fd);
        CUdeviceptr pbase = 0; CU_CHECK(cuMemHostGetDevicePointer(&pbase, E->h_ple, 0));
        uint64_t ptrs[128]; for (int s = 0; s < 128; ++s) ptrs[s] = (uint64_t)pbase + ple_shard_file_offsets[s];
        CU_CHECK(cuMemAlloc(&E->d_ple_ptrs, 128 * 8)); CU_CHECK(cuMemcpyHtoD(E->d_ple_ptrs, ptrs, 128 * 8));
    }

    // Allocate unified state + batched scratchpad (~520 MB total — fits easily inside 3.68 GiB free VRAM!)
    uint64_t cur = 0;
    auto A = [&](uint64_t n) { cur = (cur + 255ULL) & ~255ULL; uint64_t o = cur; cur += n; return o; };
    uint64_t gdn_st_sz = 32ULL * 128 * 128 * 2; // BF16 state = 1 MB per layer? Wait: 32*128*128*2 = 1,048,576 B = 1.0 MB!!
    uint64_t kv_sz = (uint64_t)max_seq * 2 * 256 * 2;
    uint64_t o_gc[30], o_gce[30], o_gs[30], o_gse[30], o_sqkvz[30], o_sq[30], o_sk[30], o_sv[30], o_sdec[30], o_sbet[30];
    for (int i = 0; i < 30; ++i) {
        o_gc[i] = A(8192 * 3 * 4); o_gce[i] = A(8192 * 3 * 4);
        o_gs[i] = A(gdn_st_sz); o_gse[i] = A(gdn_st_sz);
        o_sqkvz[i] = A((uint64_t)MAX_M * 12288 * 4);
        o_sq[i] = A((uint64_t)MAX_M * 2048 * 4); o_sk[i] = A((uint64_t)MAX_M * 2048 * 4);
        o_sv[i] = A((uint64_t)MAX_M * 4096 * 4); o_sdec[i] = A((uint64_t)MAX_M * 32 * 4); o_sbet[i] = A((uint64_t)MAX_M * 32 * 4);
    }
    uint64_t o_kk[10], o_kv[10];
    for (int i = 0; i < 10; ++i) { o_kk[i] = A(kv_sz); o_kv[i] = A(kv_sz); }
    uint64_t o_mkk = A(kv_sz), o_mkv = A(kv_sz);

    uint64_t o_pcs = A(8192*9*4), o_pce = A(8192*9*4), o_ph = A(8), o_pxs = A((uint64_t)MAX_M*32768), o_pkvs = A((uint64_t)MAX_M*10240*4);
    uint64_t o_pos = A(4), o_tok = A(4), o_cos = A((uint64_t)max_seq*32*4), o_sin = A((uint64_t)max_seq*32*4);

    // B=1 scratch
    uint64_t o_x4=A(8192*4), o_xn=A(8192*2), o_hcd=A(256*2), o_inj=A(16), o_hct=A(33*8*8*4), o_hcc=A(33*4), o_mix=A(2048*2), o_bo=A(2048*4);
    uint64_t o_qkvz=A(12288*4), o_pemb=A(2048*2), o_gq=A(2048*4), o_gk=A(2048*4), o_gv=A(4096*4), o_gdec=A(128), o_gbet=A(128), o_gco=A(4096*4);
    uint64_t o_af16=A(4096*2), o_qq=A(4096*4), o_qg=A(4096*4), o_rl=A(256*4), o_sg=A(4), o_ti=A(32), o_tw=A(32), o_mi=A(8*512*2), o_si=A(512*2);
    uint64_t o_lsx=A(64), o_lhn=A(4), o_lap=A(248320*4), o_lbk=A(8), o_ltau=A(8), o_lsi=A(4096*4), o_lsc=A(4);

    // Batched scratch
    uint64_t ob_toks=A(MAX_M*4), ob_otoks=A(MAX_M*4), ob_x4=A((uint64_t)MAX_M*32768), ob_x4p=A((uint64_t)MAX_M*32768), ob_xn=A((uint64_t)MAX_M*16384);
    uint64_t ob_hcr=A((uint64_t)MAX_M*264*4), ob_hcd=A((uint64_t)MAX_M*256*2), ob_inj=A((uint64_t)MAX_M*16), ob_upr=A((uint64_t)MAX_M*8192*4);
    uint64_t ob_mix=A((uint64_t)MAX_M*4096), ob_bo=A((uint64_t)MAX_M*8192), ob_qkvz=A((uint64_t)MAX_M*12288*4), ob_pemb=A((uint64_t)MAX_M*4096);
    uint64_t ob_gco=A((uint64_t)MAX_M*4096*4), ob_af16=A((uint64_t)MAX_M*4096*2), ob_qq=A((uint64_t)MAX_M*4096*4), ob_qg=A((uint64_t)MAX_M*4096*4);
    uint64_t ob_rl=A((uint64_t)MAX_M*256*4), ob_sg=A(MAX_M*4), ob_ti=A(MAX_M*32), ob_tw=A(MAX_M*32);
    uint64_t ob_ce=A(MAX_CHUNKS*4), ob_co=A(MAX_CHUNKS*4), ob_cc=A(MAX_CHUNKS*4), ob_sms=A((uint64_t)MAX_M*8*4), ob_nc=A(4);
    uint64_t ob_mi=A((uint64_t)MAX_M*8*512*2), ob_shr=A((uint64_t)MAX_M*1024*4), ob_shi=A((uint64_t)MAX_M*512*2);
    uint64_t ob_lsx=A(MAX_M*64), ob_lhn=A(MAX_M*4), ob_lap=A((uint64_t)MAX_M*248320*4), ob_lbk=A(MAX_M*8), ob_ltau=A(MAX_M*8);
    uint64_t ob_lsi=A(32768), ob_lsc=A(MAX_M*4);

    uint64_t om_ex4=A((uint64_t)MAX_M*32768), om_en=A((uint64_t)MAX_M*4096), om_hn=A((uint64_t)MAX_M*16384);
    uint64_t om_fe=A((uint64_t)MAX_M*8192), om_fh=A((uint64_t)MAX_M*32768), om_lh=A(32768), om_pos=A(4), om_ph=A(512ULL*32768);

    // DFlash2 KV cache & scratch (~60 MiB)
    uint64_t o_dfkk[5], o_dfkv[5];
    uint64_t df_kv_sz = (uint64_t)max_seq * 2 * 128 * 2;
    for (int dl = 0; dl < 5; ++dl) { o_dfkk[dl] = A(df_kv_sz); o_dfkv[dl] = A(df_kv_sz); }
    uint64_t o_dfcos = A((uint64_t)max_seq * 64 * 4), o_dfsin = A((uint64_t)max_seq * 64 * 4);
    uint64_t o_dftaps = A((uint64_t)MAX_M * 10240 * 2), o_dfptaps = A(512ULL * 10240 * 2);
    uint64_t o_dfcr = A((uint64_t)MAX_M * 2048 * 4), o_dfcn = A((uint64_t)MAX_M * 2048 * 2), o_dfckv = A((uint64_t)MAX_M * 512 * 4);
    uint64_t o_dfhid = A(8 * 2048 * 4), o_dfnrm = A(8 * 2048 * 2), o_dfcc = A(8 * 512 * 4), o_dfci = A(8 * 2048 * 2);
    uint64_t o_dfqkv = A(8 * 2560 * 4), o_dfq = A(8 * 2048 * 4), o_dfbk = A(8 * 256 * 2), o_dfbv = A(8 * 256 * 2);
    uint64_t o_dfao = A(8 * 2048 * 2), o_dfso = A(8 * 2048 * 4), o_dfgu = A(8 * 12288 * 4), o_dfmi = A(8 * 6144 * 2);
    uint64_t o_dfof = A(7 * 2048 * 2), o_dfs1v = A(7 * 64 * 16 * 4), o_dfs1i = A(7 * 64 * 16 * 4);
    uint64_t o_dfcv = A(7 * 16 * 4), o_dfcid = A(7 * 16 * 4), o_dfbt = A(32), o_dfp = A(4), o_dfot = A(32);

    fprintf(stderr, "State + Batched Scratch Arena = %.1f MiB\n", cur / (1024.0 * 1024.0));
    CU_CHECK(cuMemAlloc(&E->d_state_arena, cur));
    CU_CHECK(cuMemsetD8(E->d_state_arena, 0, cur));
    CUdeviceptr B = E->d_state_arena;

    for (int i = 0; i < 30; ++i) {
        E->d_gdn_conv[i]=B+o_gc[i]; E->d_gdn_conv_end[i]=B+o_gce[i];
        E->d_gdn_state[i]=B+o_gs[i]; E->d_gdn_state_end[i]=B+o_gse[i];
        E->d_sav_qkvz[i]=B+o_sqkvz[i]; E->d_sav_q[i]=B+o_sq[i]; E->d_sav_k[i]=B+o_sk[i];
        E->d_sav_v[i]=B+o_sv[i]; E->d_sav_dec[i]=B+o_sdec[i]; E->d_sav_bet[i]=B+o_sbet[i];
    }
    for (int i = 0; i < 10; ++i) { E->d_kv_k[i]=B+o_kk[i]; E->d_kv_v[i]=B+o_kv[i]; }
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
    E->db_router_log=B+ob_rl; E->db_sh_gate=B+ob_sg; E->db_topk_ids=B+ob_ti; E->db_topk_w=B+ob_tw;
    E->db_chunk_eid=B+ob_ce; E->db_chunk_off=B+ob_co; E->db_chunk_cnt=B+ob_cc; E->db_sorted_ms=B+ob_sms; E->db_num_chunks=B+ob_nc;
    E->db_moe_inter=B+ob_mi; E->db_sh_raw=B+ob_shr; E->db_sh_inter=B+ob_shi;
    E->db_lm_sumx=B+ob_lsx; E->db_lm_hnorm=B+ob_lhn; E->db_lm_approx=B+ob_lap; E->db_lm_bestkey=B+ob_lbk; E->db_lm_tau=B+ob_ltau; E->db_lm_surv_ids=B+ob_lsi; E->db_lm_surv_cnt=B+ob_lsc;

    E->dm_emb_x4=B+om_ex4; E->dm_emb_norm=B+om_en; E->dm_hid_norm=B+om_hn; E->dm_fc_emb=B+om_fe; E->dm_fc_hid=B+om_fh; E->dm_last_hid=B+om_lh; E->dm_pos=B+om_pos; E->dm_pend_hid=B+om_ph;

    for (int dl = 0; dl < 5; ++dl) { E->df_kv_k[dl]=B+o_dfkk[dl]; E->df_kv_v[dl]=B+o_dfkv[dl]; }
    E->df_cos=B+o_dfcos; E->df_sin=B+o_dfsin; E->db_df_taps=B+o_dftaps; E->df_pend_taps=B+o_dfptaps;
    E->df_ctx_raw=B+o_dfcr; E->df_ctx_norm=B+o_dfcn; E->df_ctx_kv_raw=B+o_dfckv;
    E->df_hid=B+o_dfhid; E->df_normed=B+o_dfnrm; E->df_conv_coeff=B+o_dfcc; E->df_conv_in=B+o_dfci;
    E->df_qkv=B+o_dfqkv; E->df_q=B+o_dfq; E->df_blk_k=B+o_dfbk; E->df_blk_v=B+o_dfbv;
    E->df_attn_o=B+o_dfao; E->df_sub_out=B+o_dfso; E->df_mlp_gu=B+o_dfgu; E->df_mlp_inter=B+o_dfmi;
    E->df_out_f16=B+o_dfof; E->df_s1_vals=B+o_dfs1v; E->df_s1_ids=B+o_dfs1i;
    E->df_cand_vals=B+o_dfcv; E->df_cand_ids=B+o_dfcid; E->df_blk_toks=B+o_dfbt; E->df_pos=B+o_dfp; E->df_out_toks=B+o_dfot;

    {
        std::vector<float> hcos(max_seq * 32), hsin(max_seq * 32);
        double inv_f[32]; for (int i = 0; i < 32; ++i) inv_f[i] = 1.0 / pow(1e7, (2.0 * i) / 64.0);
        for (int p = 0; p < max_seq; ++p)
            for (int i = 0; i < 32; ++i) { double a = (double)p * inv_f[i]; hcos[p*32+i]=(float)cos(a); hsin[p*32+i]=(float)sin(a); }
        CU_CHECK(cuMemcpyHtoD(E->d_cos, hcos.data(), hcos.size() * 4));
        CU_CHECK(cuMemcpyHtoD(E->d_sin, hsin.data(), hsin.size() * 4));

        // DFlash2 RoPE (theta=1e7, head_dim=128, partial=1.0 -> 64 freqs)
        std::vector<float> dfc(max_seq * 64), dfs(max_seq * 64);
        double df_inv[64]; for (int i = 0; i < 64; ++i) df_inv[i] = 1.0 / pow(1e7, (2.0 * i) / 128.0);
        for (int p = 0; p < max_seq; ++p)
            for (int i = 0; i < 64; ++i) { double a = (double)p * df_inv[i]; dfc[p*64+i]=(float)cos(a); dfs[p*64+i]=(float)sin(a); }
        CU_CHECK(cuMemcpyHtoD(E->df_cos, dfc.data(), dfc.size() * 4));
        CU_CHECK(cuMemcpyHtoD(E->df_sin, dfs.data(), dfs.size() * 4));
    }

    // Capture B=1 CUDA Graph!
    CU_CHECK(cuStreamBeginCapture(E->stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    E->enqueue_b1_step(true, true);
    CU_CHECK(cuStreamEndCapture(E->stream, &E->graph));
    CU_CHECK(cuGraphInstantiate(&E->graph_exec, E->graph, 0));
    CU_CHECK(cuStreamSynchronize(E->stream));
    return E;
}

void q4s_reset(Qwen4SpecEngine* E) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    if (E->state_parity != 0) {
        for (int i = 0; i < 30; ++i) {
            std::swap(E->d_gdn_state[i], E->d_gdn_state_end[i]);
            std::swap(E->d_gdn_conv[i], E->d_gdn_conv_end[i]);
        }
        std::swap(E->d_ple_conv_st, E->d_ple_conv_end);
        E->state_parity = 0;
    }
    CU_CHECK(cuMemsetD8Async(E->db_hc_raw, 0, (uint64_t)MAX_M * 264 * 4, E->stream));
    CU_CHECK(cuMemsetD8Async(E->db_sh_raw, 0, (uint64_t)MAX_M * 1024 * 4, E->stream));
    CU_CHECK(cuMemsetD8Async(E->db_block_out, 0, (uint64_t)MAX_M * 8192, E->stream));
    uint64_t gdn_st_sz = 32ULL * 128 * 128 * 2;
    for (int i = 0; i < 30; ++i) {
        CU_CHECK(cuMemsetD8Async(E->d_gdn_conv[i], 0, 8192 * 3 * 4, E->stream));
        CU_CHECK(cuMemsetD8Async(E->d_gdn_state[i], 0, gdn_st_sz, E->stream));
    }
    CU_CHECK(cuMemsetD8Async(E->d_ple_conv_st, 0, 8192 * 9 * 4, E->stream));
    CU_CHECK(cuMemsetD8Async(E->d_hc_cnt, 0, 33 * 4, E->stream));
    CU_CHECK(cuMemsetD8Async(E->d_block_out, 0, 2048 * 4, E->stream));
    uint32_t zero = 0; CU_CHECK(cuMemcpyHtoDAsync(E->d_pos, &zero, 4, E->stream));
    uint32_t eos2[2] = {E->eos_id, E->eos_id}; CU_CHECK(cuMemcpyHtoDAsync(E->d_ple_hist, eos2, 8, E->stream));
    CU_CHECK(cuStreamSynchronize(E->stream));
    E->cur_pos = 0; E->mtp_pos = 0; E->df_ctx_len = 0; E->df_pend_cnt = 0; E->df_pend_pos0 = 0;
    E->token_hist.clear(); E->mtp_pend_toks.clear(); E->mtp_pend_pos0 = 0;
    E->last_copy_pos = -1; E->steps_since_copy = 999; E->cur_copy_k = 31; E->last_copy_acc = 0; E->consec_full_63 = 0;
    for (int i = 0; i < 8; ++i) E->q_ema[i] = 0.65f;
    E->consec_full_acc = 0;
}

// Fast batched prefill (chunks of MAX_M=64!) + optional MTP KV warm-fill!
// Returns first generated token + sets prefill_ms!
int32_t q4s_prefill(Qwen4SpecEngine* E, const int32_t* prompt_ids, int prompt_len, bool init_mtp, float* out_prefill_ms, bool init_df = false) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    auto t0 = std::chrono::high_resolution_clock::now();

    int32_t next_tok = 0;
    std::vector<int32_t> tmp_out(MAX_M);
    CUdeviceptr prev_hid_buf = E->dm_last_hid;
    bool has_prev = false;

    for (int p = 0; p < prompt_len; p += MAX_M) {
        int chunk = std::min(MAX_M, prompt_len - p);
        bool is_last = (p + chunk == prompt_len);
        E->run_target_batch(prompt_ids + p, (uint32_t)chunk, (uint32_t)p, is_last, false, is_last ? tmp_out.data() : nullptr, init_df);
        E->commit_batch_state(prompt_ids + p, (uint32_t)chunk, (uint32_t)chunk);

        if (init_df) {
            E->run_df_ctx_append(E->db_df_taps, (uint32_t)chunk, (uint32_t)p);
            E->df_ctx_len = p + chunk;
        }
        if (init_mtp) {
            if (has_prev) {
                E->run_mtp_step(prompt_ids + p, prev_hid_buf, 1, (uint32_t)(p - 1), false);
            }
            if (chunk > 1) {
                E->run_mtp_step(prompt_ids + p + 1, E->db_x4_post_l39, (uint32_t)(chunk - 1), (uint32_t)p, false);
            }
            CU_CHECK(cuMemcpyDtoDAsync(E->dm_last_hid, E->db_x4_post_l39 + (uint64_t)(chunk - 1) * 32768, 32768, E->stream));
            has_prev = true;
            E->mtp_pos = p + chunk - 1;
        }
        if (is_last) next_tok = tmp_out[chunk - 1];
    }
    CU_CHECK(cuStreamSynchronize(E->stream));
    auto t1 = std::chrono::high_resolution_clock::now();
    if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return next_tok;
}

// Unified generator supporting:
//   mode == 0 : Base no-drafter (B=1 CUDA Graph!)
//   mode == 1 : MTP + Adaptive-K (+ Suffix Lookup if enable_lookup != 0)
//   mode == 2 : Pure Suffix Lookup only (fallback to B=1 CUDA Graph when no suffix match!)
//   mode == 3 : DFlash2 (7 parallel drafts in 1 pass, + Suffix Lookup if enable_lookup != 0)
int q4s_generate(
    Qwen4SpecEngine* E, const int32_t* prompt_ids, int prompt_len, int max_new,
    int mode, int max_k, int enable_lookup, int mtp_vocab_nt,
    int32_t* out_ids, SpecStats* stats
) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    SpecStats st{};
    bool use_mtp = (mode == 1);
    bool use_df = (mode == 3) && E->df.loaded;
    int32_t tok = q4s_prefill(E, prompt_ids, prompt_len, use_mtp, &st.prefill_ms, use_df);
    out_ids[0] = tok;
    int n = 1;
    if (tok == 248044 || tok == 248046 || max_new <= 1) {
        st.total_tokens = n;
        if (stats) *stats = st;
        return n;
    }

    auto t_dec0 = std::chrono::high_resolution_clock::now();

    if (mode == 0) {
        // B=1 CUDA Graph (note: d_gdn_state pointers might have swapped during prefill! Rebuild graph if needed or launch directly!)
        // Wait: because commit_batch_state swaps d_gdn_state <-> d_gdn_state_end on full chunks, capture fresh graph on active ptrs if needed!
        // Even cleaner: ONLY swap when n_acc==M, or copy/re-instantiate? Re-instantiating graph takes 0.4ms — OR simpler:
        // After prefill, make sure B=1 graph uses current d_gdn_state! Wait: just re-capture graph once per mode=0 call (~0.4ms) OR don't swap in prefill when mode==0!
        // Let's re-capture graph right here (0.3ms, 100% safe against pointer swaps!):
        if (E->graph_exec) cuGraphExecDestroy(E->graph_exec);
        if (E->graph) cuGraphDestroy(E->graph);
        CU_CHECK(cuStreamBeginCapture(E->stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
        E->enqueue_b1_step(true, true);
        CU_CHECK(cuStreamEndCapture(E->stream, &E->graph));
        CU_CHECK(cuGraphInstantiate(&E->graph_exec, E->graph, 0));
        CU_CHECK(cuMemcpyHtoDAsync(E->d_tok, &tok, 4, E->stream));
        CU_CHECK(cuStreamSynchronize(E->stream));

        t_dec0 = std::chrono::high_resolution_clock::now();
        for (int i = 1; i < max_new; ++i) {
            CU_CHECK(cuGraphLaunch(E->graph_exec, E->stream));
            CU_CHECK(cuMemcpyDtoHAsync(&tok, E->d_tok, 4, E->stream));
            CU_CHECK(cuStreamSynchronize(E->stream));
            out_ids[n++] = tok;
            st.verify_steps++;
            if (tok == 248044 || tok == 248046) break;
        }
    } else {
        // Speculative decode loop (MODE 1: MTP + Lookup, MODE 2: Lookup + B=1)!
        std::vector<int32_t> cand(MAX_M), tgt(MAX_M);
        std::vector<int32_t> full_seq(prompt_ids, prompt_ids + prompt_len);
        full_seq.push_back(tok);

        while (n < max_new && E->cur_pos + 2 < E->max_seq) {
            int rem = std::min(max_new - n, E->max_seq - 2 - E->cur_pos);
            int k_draft = 0;
            bool used_lookup = false;

            // 1. Try zero-latency Suffix / Prompt Lookup first if enabled (min_match=6 eliminates false math steals!)
            if (enable_lookup) {
                int max_lk = std::min(std::min(E->cur_copy_k, MAX_M - 1), rem);
                k_draft = E->suffix_lookup_draft(full_seq, max_lk, cand.data() + 1, 6);
                if (k_draft > 0) used_lookup = true;
            }

            // 2a. DFlash2 parallel 7-token drafter (MODE 3)
            if (k_draft == 0 && use_df && max_k > 0) {
                E->flush_df_pending();
                int32_t d7[7];
                E->run_df_draft_7(tok, (uint32_t)E->df_ctx_len, d7);
                int k_lim = std::min(std::min(max_k, 7), rem);
                for (int d = 0; d < k_lim; ++d) {
                    cand[1 + d] = d7[d];
                    k_draft = d + 1;
                    if (d7[d] == 248044 || d7[d] == 248046) break;
                }
            }

            // 2b. Otherwise draft with Native Qwen4 MTP (flush any lazily buffered lookup tokens into MTP KV first!)
            if (k_draft == 0 && use_mtp && max_k > 0) {
                if (!E->mtp_pend_toks.empty()) {
                    int pt = (int)E->mtp_pend_toks.size();
                    for (int off = 0; off < pt; off += MAX_M) {
                        int ch = std::min(MAX_M, pt - off);
                        E->run_mtp_step(E->mtp_pend_toks.data() + off, E->dm_pend_hid + (uint64_t)off * 32768,
                                        (uint32_t)ch, (uint32_t)(E->mtp_pend_pos0 + off), false);
                    }
                    E->mtp_pend_toks.clear();
                }
                int k_want = std::min(E->choose_adaptive_k(std::min(max_k, 8)), rem);
                int32_t d_tok = tok;
                uint32_t mp = (uint32_t)E->mtp_pos;
                for (int d = 0; d < k_want; ++d) {
                    d_tok = E->run_mtp_b1(d_tok, E->dm_last_hid, mp + d, (uint32_t)mtp_vocab_nt);
                    cand[1 + d] = d_tok;
                    if (d_tok == 248044 || d_tok == 248046) { k_draft = d + 1; break; }
                    k_draft = d + 1;
                }
            }

            cand[0] = tok;
            uint32_t M = (uint32_t)(1 + k_draft);
            uint32_t pos0 = (uint32_t)E->cur_pos;

            // 3. Batched mma.sync Target Verify on cand[0..M-1]!
            E->run_target_batch(cand.data(), M, pos0, true, true, tgt.data(), use_df);

            // 4. Exact greedy speculative verification!
            int acc_drafts = 0;
            while (acc_drafts < k_draft && tgt[acc_drafts] == cand[1 + acc_drafts]) {
                acc_drafts++;
            }
            int n_acc = acc_drafts + 1; // Verified input tokens consumed: cand[0 .. n_acc-1], producing tgt[0 .. n_acc-1]!
            // Commit exact target state for cand[0 .. n_acc-1]!
            E->commit_batch_state(cand.data(), M, (uint32_t)n_acc);

            // Update stats
            st.verify_steps++;
            st.total_drafted += k_draft;
            st.total_accepted += acc_drafts;
            if (used_lookup) {
                st.lookup_steps++;
                st.lookup_accepted += acc_drafts;
                if (acc_drafts >= 4) {
                    E->last_copy_acc = acc_drafts;
                    E->last_copy_pos += acc_drafts;
                    E->steps_since_copy = 0;
                    // Strictly bucket cur_copy_k to {15, 23, 31, 47, 63, 95, 127} (M in {16, 24, 32, 48, 64, 96, 128})
                    auto snap_bucket = [](int v, bool allow127) -> int {
                        if (v <= 15) return 15;
                        if (v <= 23) return 23;
                        if (v <= 31) return 31;
                        if (v <= 47) return 47;
                        if (v <= 63) return 63;
                        if (v <= 95 || !allow127) return 95;
                        return 127;
                    };
                    if (acc_drafts == k_draft && k_draft >= 63) E->consec_full_63++;
                    else if (acc_drafts < 60) E->consec_full_63 = 0;
                    bool allow127 = (E->consec_full_63 >= 2);
                    if (acc_drafts == k_draft && k_draft >= 8) {
                        int nxt = (E->cur_copy_k == 63) ? 95 : (E->cur_copy_k * 2 + 1);
                        E->cur_copy_k = snap_bucket(nxt, allow127);
                    } else {
                        E->cur_copy_k = snap_bucket(std::max(23, acc_drafts + 12), allow127);
                    }
                } else {
                    E->cur_copy_k = 23;
                    E->consec_full_63 = 0;
                    E->steps_since_copy++;
                }
            } else {
                E->steps_since_copy++;
                if (use_mtp && k_draft > 0) {
                    for (int d = 0; d < k_draft; ++d) {
                        if (d < acc_drafts) E->q_ema[d] = 0.8f * E->q_ema[d] + 0.2f * 1.0f;
                        else if (d == acc_drafts) E->q_ema[d] = 0.8f * E->q_ema[d] + 0.2f * 0.0f;
                    }
                    if (acc_drafts == k_draft) E->consec_full_acc++;
                    else E->consec_full_acc = 0;
                }
            }

            // Emit accepted tokens tgt[0 .. n_acc-1]!
            bool hit_eos = false;
            for (int i = 0; i < n_acc && n < max_new; ++i) {
                int32_t emitted = tgt[i];
                out_ids[n++] = emitted;
                full_seq.push_back(emitted);
                tok = emitted;
                if (emitted == 248044 || emitted == 248046) { hit_eos = true; break; }
            }
            if (hit_eos || n >= max_new) break;

            // Sync DFlash2 context KV (LAZY during lookup so consecutive copy steps pay 0.000 ms drafter cost!)
            if (use_df) {
                if (used_lookup && E->df_pend_cnt + n_acc <= 512) {
                    if (E->df_pend_cnt == 0) E->df_pend_pos0 = (int)pos0;
                    CU_CHECK(cuMemcpyDtoDAsync(E->df_pend_taps + (uint64_t)E->df_pend_cnt * 10240 * 2,
                                               E->db_df_taps, (uint64_t)n_acc * 10240 * 2, E->stream));
                    E->df_pend_cnt += n_acc;
                } else {
                    E->flush_df_pending();
                    E->run_df_ctx_append(E->db_df_taps, (uint32_t)n_acc, pos0);
                }
                E->df_ctx_len = (int)pos0 + n_acc;
            }

            // Sync MTP KV cache (LAZY during lookup so consecutive copy steps pay 0.000 ms MTP cost!!)
            if (use_mtp) {
                if (used_lookup && (int)E->mtp_pend_toks.size() + n_acc <= 510) {
                    if (E->mtp_pend_toks.empty()) E->mtp_pend_pos0 = (int)pos0 - 1;
                    int idx0 = (int)E->mtp_pend_toks.size();
                    E->mtp_pend_toks.push_back(cand[0]);
                    CU_CHECK(cuMemcpyDtoDAsync(E->dm_pend_hid + (uint64_t)idx0 * 32768, E->dm_last_hid, 32768, E->stream));
                    if (n_acc > 1) {
                        for (int j = 1; j < n_acc; ++j) E->mtp_pend_toks.push_back(cand[j]);
                        CU_CHECK(cuMemcpyDtoDAsync(E->dm_pend_hid + (uint64_t)(idx0 + 1) * 32768, E->db_x4_post_l39, (uint64_t)(n_acc - 1) * 32768, E->stream));
                    }
                } else {
                    if (!E->mtp_pend_toks.empty()) {
                        int pt = (int)E->mtp_pend_toks.size();
                        for (int off = 0; off < pt; off += MAX_M) {
                            int ch = std::min(MAX_M, pt - off);
                            E->run_mtp_step(E->mtp_pend_toks.data() + off, E->dm_pend_hid + (uint64_t)off * 32768,
                                            (uint32_t)ch, (uint32_t)(E->mtp_pend_pos0 + off), false);
                        }
                        E->mtp_pend_toks.clear();
                    }
                    if (used_lookup || k_draft == 0) {
                        E->run_mtp_step(cand.data(), E->dm_last_hid, 1, pos0 - 1, false);
                    }
                    if (n_acc > 1) {
                        E->run_mtp_step(cand.data() + 1, E->db_x4_post_l39, (uint32_t)(n_acc - 1), pos0, false);
                    }
                }
                CU_CHECK(cuMemcpyDtoDAsync(E->dm_last_hid, E->db_x4_post_l39 + (uint64_t)(n_acc - 1) * 32768, 32768, E->stream));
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
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    uint32_t uM = (uint32_t)M, m_blks = (uM + 15) / 16, u0 = 0, u1 = 1, kt16 = 16, kt32 = 32, ks8 = 8, ks4 = 4, ks1 = 1;
    uint32_t nt_qkvz = 1536, nt_out = 256, nt_qsa_qkv = 1152, nt_ple = 1280, nt_lm = 31040, n_lm = 248320, pos0 = 0;
    auto cp_f32 = [&](CUdeviceptr p, float* d, int row, int dim) {
        CU_CHECK(cuStreamSynchronize(E->stream));
        CU_CHECK(cuMemcpyDtoH(d, p + (uint64_t)row * dim * 4, dim * 4));
    };
    auto cp_f16 = [&](CUdeviceptr p, float* d, int row, int dim) {
        std::vector<uint16_t> h(dim);
        CU_CHECK(cuStreamSynchronize(E->stream));
        CU_CHECK(cuMemcpyDtoH(h.data(), p + (uint64_t)row * dim * 2, dim * 2));
        for (int i = 0; i < dim; ++i) {
            uint16_t x = h[i]; uint32_t s = (x>>15)&1, e = (x>>10)&31, m = x&1023, f;
            if (e==0) { if (m) { float v=ldexpf((float)m,-24); d[i]=s?-v:v; continue; } f=(s<<31); }
            else if (e==31) f=(s<<31)|0x7f800000|(m<<13);
            else f=(s<<31)|((e+112)<<23)|(m<<13);
            memcpy(&d[i], &f, 4);
        }
    };
    CU_CHECK(cuMemcpyHtoDAsync(E->db_toks, toks, uM * 4, E->stream));
    CU_CHECK(cuMemcpyHtoDAsync(E->d_pos, &pos0, 4, E->stream));
    { void* a[] = {&E->d_embed_w, &E->d_embed_s, &E->d_embed_s2, &E->db_toks, &E->db_x4}; E->launch(E->b_embed, uM, 256, a); }
    double pf[10] = {0};
    CUevent e0, e1; CU_CHECK(cuEventCreate(&e0,0)); CU_CHECK(cuEventCreate(&e1,0));
    auto T = [&](int id, auto&& fn) {
        CU_CHECK(cuEventRecord(e0, E->stream)); fn(); CU_CHECK(cuEventRecord(e1, E->stream)); CU_CHECK(cuEventSynchronize(e1));
        float dt=0; CU_CHECK(cuEventElapsedTime(&dt, e0, e1)); pf[id] += dt;
    };
    for (int l = 0; l < 40; ++l) {
        LayerPtrs& L = E->layers[l];
        if (l == 1) {
            T(0, [&](){
                void* a_cb[] = {&E->db_x4, &E->db_block_out, &E->db_inj, &L.ahc_norm, &E->db_xn, &u1, &E->db_hc_raw}; E->launch(E->b_hc_cn, 4, 256, a_cb, uM);
                void* a_pl[] = {&E->d_ple_ptrs, &E->db_toks, &E->d_ple_hist, &E->d_ple_mult, &E->d_ple_sizes, &E->d_ple_offs, &E->ple_scale, &E->eos_id, &E->db_ple_emb}; E->launch(E->b_ple_lookup, 16, 128, a_pl, uM);
                void* a_kv[] = {&E->d_ple_kv_w, &E->d_ple_kv_s, &E->db_ple_emb, &E->db_qkvz, &uM, &nt_ple, &kt16, &u0}; E->launch(E->b_gemm_w8, 320, 128, a_kv, m_blks);
                void* a_pg[] = {&E->db_x4, &E->db_qkvz, &E->d_ple_nk, &E->d_ple_nq, &E->d_ple_nc, &E->d_ple_conv1d, &E->d_ple_conv_st, &E->d_ple_conv_end, &uM}; E->launch(E->b_ple_gate_conv, 4, 256, a_pg);
            });
        }
        uint32_t dc = (l==0||l==1)?0u:1u;
        T(1, [&](){ E->run_hc_batch(uM, E->db_x4, E->db_block_out, E->db_inj, L.ahc_norm, L.ahc_dw, L.ahc_ds, L.ahc_uw, L.ahc_us, E->db_mixed, dc, 33); });
        if (l == 1) cp_f16(E->db_mixed, out_l1_ain, M-1, 2048);
        if (L.is_gdn) {
            int gi = L.gdn_idx;
            T(2, [&](){ void* a[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &E->db_mixed, &E->db_qkvz, &uM, &nt_qkvz, &kt16}; E->launch(E->b_gemm_w4, 384, 128, a, m_blks); });
            T(3, [&](){
                void* a1[] = {&E->db_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &E->db_qkvz, &L.gdn_conv1d,
                              &E->d_gdn_conv[gi], &E->d_gdn_conv_end[gi], &E->d_sav_q[0], &E->d_sav_k[0], &E->d_sav_v[0], &E->d_sav_dec[0], &E->d_sav_bet[0], &uM}; E->launch(E->b_gdn_pre, 96, 128, a1);
                void* a2[] = {&E->d_gdn_state[gi], &E->d_gdn_state_end[gi], &E->d_sav_q[0], &E->d_sav_k[0], &E->d_sav_v[0], &E->d_sav_dec[0], &E->d_sav_bet[0], &E->db_gdn_core_o, &uM}; E->launch(E->b_gdn_recur_multi, 256, 128, a2);
                void* a3[] = {&E->db_gdn_core_o, &E->db_qkvz, &L.gdn_norm, &E->db_attn_f16, &E->db_block_out}; E->launch(E->b_gdn_gnorm, 32, 128, a3, uM);
            });
            T(4, [&](){ void* a[] = {&L.gdn_out_w, &L.gdn_out_s, &E->db_attn_f16, &E->db_block_out, &uM, &nt_out, &kt32, &ks8}; E->launch(E->b_gemm_w4_sk, 64, 128, a, 4, m_blks); });
        } else {
            int qi = L.qsa_idx;
            T(5, [&](){
                void* a1[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &E->db_mixed, &E->db_qkvz, &uM, &nt_qsa_qkv, &kt16, &u0}; E->launch(E->b_gemm_w8, 288, 128, a1, m_blks);
                void* a2[] = {&E->db_qkvz, &L.qsa_qn, &L.qsa_kn, &E->d_cos, &E->d_sin, &E->d_pos, &E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[qi], &E->d_kv_v[qi]}; E->launch(E->b_qsa_pre, 20, 256, a2, uM);
                void* a3[] = {&E->db_qsa_q, &E->db_qsa_gate, &E->d_kv_k[qi], &E->d_kv_v[qi], &E->d_pos, &E->db_attn_f16, &E->db_block_out}; E->launch(E->b_qsa_attn, 16, 256, a3, uM);
                void* a4[] = {&L.qsa_o_w, &L.qsa_o_s, &E->db_attn_f16, &E->db_block_out, &uM, &nt_out, &kt32, &ks8}; E->launch(E->b_gemm_w8_sk, 64, 128, a4, 4, m_blks);
            });
        }
        if (l == 0) cp_f32(E->db_block_out, out_l0_aout, M-1, 2048);
        if (l == 3) cp_f32(E->db_block_out, out_l3_aout, M-1, 2048);
        T(1, [&](){ E->run_hc_batch(uM, E->db_x4, E->db_block_out, E->db_inj, L.mhc_norm, L.mhc_dw, L.mhc_ds, L.mhc_uw, L.mhc_us, E->db_mixed, 1, 33); });
        uint32_t max_ch = std::min<uint32_t>(uM * 8, 256 + uM);
        T(6, [&](){
            void* a1[] = {&L.router_w, &L.sh_gate_w, &E->db_mixed, &E->db_router_log, &E->db_sh_gate, &uM}; E->launch(E->b_router_gemv, 257, 32, a1);
            void* a2[] = {&E->db_router_log, &E->db_topk_ids, &E->db_topk_w, &E->db_block_out}; E->launch(E->b_router_topk, uM, 256, a2);
            void* a3[] = {&E->db_topk_ids, &uM, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks}; E->launch(E->b_moe_group, 1, 256, a3);
        });
        T(7, [&](){ void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2g, &L.w13_s2u, &E->db_mixed, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks, &E->db_moe_inter, &L.sh_gu_w, &L.sh_gu_s, &E->db_sh_inter, &uM, &max_ch}; E->launch(E->b_moe_w13, 16, 128, a, max_ch + m_blks); });
        T(8, [&](){ void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &E->db_moe_inter, &E->db_topk_w, &E->db_chunk_eid, &E->db_chunk_off, &E->db_chunk_cnt, &E->db_sorted_ms, &E->db_num_chunks, &E->db_block_out, &L.sh_d_w, &L.sh_d_s, &E->db_sh_inter, &E->db_sh_gate, &uM, &max_ch}; E->launch(E->b_moe_w2, 64, 128, a, max_ch + m_blks); });
    }
    T(1, [&](){
        uint32_t nt32 = 32, kt64 = 64, ks2 = 2, sn256 = 256;
        void* a0[] = {&E->db_x4, &E->db_block_out, &E->db_inj, &E->d_fhc_norm, &E->db_xn, &u1, &E->db_hc_raw}; E->launch(E->b_hc_cn, 4, 256, a0, uM);
        void* a1[] = {&E->d_fhc_dw, &E->d_fhc_ds, &E->db_xn, &E->db_hc_raw, &uM, &nt32, &kt64, &ks2}; E->launch(E->b_gemm_w8_sk, 8, 128, a1, 32, m_blks);
        void* a3[] = {&E->d_fhc_uw, &E->d_fhc_us, &E->db_hc_raw, &E->db_xn, &E->db_mixed, &E->db_inj, &uM, &sn256}; E->launch(E->b_hc_up_mix_mma, 256, 128, a3, m_blks);
    });
    cp_f16(E->db_mixed, out_hf, M-1, 2048);
    T(9, [&](){
        void* a1[] = {&E->db_mixed, &E->db_lm_sumx, &E->db_lm_hnorm, &E->db_lm_bestkey, &E->db_lm_surv_ids}; E->launch(E->b_lm_prep, uM, 256, a1);
        void* a2[] = {&E->d_lm_hi4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_bestkey, &uM, &nt_lm}; E->launch(E->b_lm_screen, 656, 128, a2, m_blks);
        void* a3[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_bestkey, &E->db_lm_tau}; E->launch(E->b_lm_tau, 1, 32, a3, uM);
        void* a4[] = {&E->db_lm_approx, &E->d_lm_rl2, &E->db_lm_hnorm, &E->db_lm_tau, &E->db_lm_surv_ids, &n_lm}; E->launch(E->b_lm_scan, 82, 256, a4, uM);
        void* a5[] = {&E->d_lm_lo4, &E->d_lm_s, &E->db_mixed, &E->db_lm_sumx, &E->db_lm_approx, &E->db_lm_surv_ids, &E->db_lm_bestkey, &uM, &nt_lm}; E->launch(E->b_lm_exact, 656, 128, a5, m_blks);
    });
    { uint64_t bks[MAX_M]; CU_CHECK(cuMemcpyDtoH(bks, E->db_lm_bestkey, uM * 8)); for (uint32_t i=0;i<uM;++i) out_toks[i]=(int32_t)(bks[i]&0xffffffffULL); }
    for (int i = 0; i < 10; ++i) out_prof_10[i] = (float)pf[i];
    cuEventDestroy(e0); cuEventDestroy(e1);
}

float q4s_bench_verify_ms(Qwen4SpecEngine* E, const int32_t* toks, int M, int iters) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    std::vector<int32_t> ot(M);
    E->run_target_batch(toks, (uint32_t)M, 0, true, true, ot.data());
    E->run_target_batch(toks, (uint32_t)M, 0, true, true, ot.data());
    CUevent e0, e1; CU_CHECK(cuEventCreate(&e0, 0)); CU_CHECK(cuEventCreate(&e1, 0));
    CU_CHECK(cuEventRecord(e0, E->stream));
    for (int i = 0; i < iters; ++i) {
        E->run_target_batch(toks, (uint32_t)M, 0, true, true, nullptr);
    }
    CU_CHECK(cuEventRecord(e1, E->stream));
    CU_CHECK(cuEventSynchronize(e1));
    float ms = 0; CU_CHECK(cuEventElapsedTime(&ms, e0, e1));
    cuEventDestroy(e0); cuEventDestroy(e1);
    return ms / iters;
}


float q4s_bench_dflash_ms(Qwen4SpecEngine* E, int ctx_len, int iters) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    if (!E->df.loaded) return -1.0f;
    int32_t out7[7];
    E->run_df_draft_7(100, (uint32_t)ctx_len, out7);
    E->run_df_draft_7(100, (uint32_t)ctx_len, out7);
    CUevent e0, e1; CU_CHECK(cuEventCreate(&e0, 0)); CU_CHECK(cuEventCreate(&e1, 0));
    CU_CHECK(cuEventRecord(e0, E->stream));
    for (int i = 0; i < iters; ++i) {
        CU_CHECK(cuGraphLaunch(E->df_draft_graph, E->stream));
    }
    CU_CHECK(cuEventRecord(e1, E->stream));
    CU_CHECK(cuEventSynchronize(e1));
    float ms = 0; CU_CHECK(cuEventElapsedTime(&ms, e0, e1));
    cuEventDestroy(e0); cuEventDestroy(e1);
    return ms / iters;
}

void q4s_subprof(Qwen4SpecEngine* E, const int32_t* toks, int M) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4s_reset(E);
    uint32_t uM=(uint32_t)M, m_blks=(uM+15)/16, u0=0, u1=1, kt16=16, kt32=32, kt64=64, ks4=4, ks8=8, ks1=1;
    uint32_t nt33=33, nt128=128, nt256=256, kt4=4, inter512=512, nt_lm=31040, n_lm=248320, sn264=264;
    CU_CHECK(cuMemcpyHtoDAsync(E->db_toks, toks, uM*4, E->stream));
    E->run_target_batch(toks, uM, 0, true, false, nullptr);
    CU_CHECK(cuStreamSynchronize(E->stream));
    uint32_t sc[MAX_M]={0};
    CU_CHECK(cuMemcpyDtoH(sc, E->db_lm_surv_cnt, uM*4));
    printf("surv_cnt[0..%d]:", M-1);
    for (int i=0;i<M;++i) printf(" %u", sc[i]);
    printf("\n");
    CUevent e0, e1; cuEventCreate(&e0,0); cuEventCreate(&e1,0);
    auto B = [&](const char* name, int reps, auto&& f) {
        f(); cuStreamSynchronize(E->stream);
        cuEventRecord(e0, E->stream);
        for(int i=0;i<reps;++i) f();
        cuEventRecord(e1, E->stream); cuEventSynchronize(e1);
        float ms=0; cuEventElapsedTime(&ms, e0, e1);
        printf("  %-22s: %7.2f us/call (x%-2d = %6.3f ms)\n", name, 1000.0f*ms/reps, reps, ms);
    };
    LayerPtrs& L = E->layers[0];
    { std::vector<uint8_t> tm(31040); cuMemcpyDtoH(tm.data(), E->db_lm_surv_ids, 31040); int act=0; for(auto v:tm) act+=(v!=0); printf("active_lm_tiles: %d / 31040 (%.1f%%)\n", act, 100.0*act/31040); }
    B("lm_prep", 20, [&](){ void* a[]={&E->db_mixed,&E->db_lm_sumx,&E->db_lm_hnorm,&E->db_lm_bestkey,&E->db_lm_surv_ids}; E->launch(E->b_lm_prep,uM,256,a); });
    B("lm_screen_mma", 10, [&](){ void* a[]={&E->d_lm_hi4,&E->d_lm_s,&E->db_mixed,&E->db_lm_sumx,&E->db_lm_approx,&E->db_lm_bestkey,&uM,&nt_lm}; E->launch(E->b_lm_screen,656,128,a,m_blks); });
    B("lm_tau", 20, [&](){ void* a[]={&E->d_lm_hi4,&E->d_lm_lo4,&E->d_lm_s,&E->db_mixed,&E->db_lm_bestkey,&E->db_lm_tau}; E->launch(E->b_lm_tau,1,32,a,uM); });
    B("lm_scan", 20, [&](){ void* a[]={&E->db_lm_approx,&E->d_lm_rl2,&E->db_lm_hnorm,&E->db_lm_tau,&E->db_lm_surv_ids,&n_lm}; E->launch(E->b_lm_scan,82,256,a,uM); });
    B("lm_refine_mma", 10, [&](){ void* a[]={&E->d_lm_lo4,&E->d_lm_s,&E->db_mixed,&E->db_lm_sumx,&E->db_lm_approx,&E->db_lm_surv_ids,&E->db_lm_bestkey,&uM,&nt_lm}; E->launch(E->b_lm_exact,656,128,a,m_blks); });
    uint32_t ks2 = 2;
    B("hc_cn (x81)", 81, [&](){ void* a[]={&E->db_x4,&E->db_block_out,&E->db_inj,&L.ahc_norm,&E->db_xn,&u1,&E->db_hc_raw}; E->launch(E->b_hc_cn,4,256,a,uM); });
    B("hc_down_sk32 (x81)", 81, [&](){ void* a[]={&L.ahc_dw,&L.ahc_ds,&E->db_xn,&E->db_hc_raw,&uM,&nt33,&kt64,&ks2}; E->launch(E->b_gemm_w8_sk,9,128,a,32,m_blks); });
    B("hc_up_super (x81)", 81, [&](){ void* a[]={&L.ahc_uw,&L.ahc_us,&E->db_hc_raw,&E->db_xn,&E->db_mixed,&E->db_inj,&uM,&sn264}; E->launch(E->b_hc_up_mix_mma,256,128,a,m_blks); });
    B("router_1w (x40)", 40, [&](){ void* a[]={&L.router_w,&L.sh_gate_w,&E->db_mixed,&E->db_router_log,&E->db_sh_gate,&uM}; E->launch(E->b_router_gemv,257,32,a); });
    B("router_topk (x40)", 40, [&](){ void* a[]={&E->db_router_log,&E->db_topk_ids,&E->db_topk_w,&E->db_block_out}; E->launch(E->b_router_topk,uM,256,a); });
    B("moe_group (x40)", 40, [&](){ void* a[]={&E->db_topk_ids,&uM,&E->db_chunk_eid,&E->db_chunk_off,&E->db_chunk_cnt,&E->db_sorted_ms,&E->db_num_chunks}; E->launch(E->b_moe_group,1,256,a); });
    B("sh_gu_sk4 (x40)", 40, [&](){ void* a[]={&L.sh_gu_w,&L.sh_gu_s,&E->db_mixed,&E->db_sh_raw,&uM,&nt128,&kt16,&ks4}; E->launch(E->b_gemm_w8_sk,32,128,a,4,m_blks); });
    B("silu_mul (x40)", 40, [&](){ void* a[]={&E->db_sh_raw,&E->db_sh_inter,&inter512}; E->launch(E->b_silu_mul,2,256,a,uM); });
    B("sh_d_sk4 (x40)", 40, [&](){ void* a[]={&L.sh_d_w,&L.sh_d_s,&E->db_sh_inter,&E->db_block_out,&uM,&nt256,&kt4,&ks1}; E->launch(E->b_gemm_w8_sk,64,128,a,4,m_blks); });
    B("scale_rows (x40)", 40, [&](){ void* a[]={&E->db_block_out,&E->db_sh_gate}; E->launch(E->b_scale_rows,8,256,a,uM); });
    B("gdn_pre (x30)", 30, [&](){ void* a[]={&E->db_mixed,&L.gdn_ab_w,&L.gdn_A_log,&L.gdn_dt_bias,&E->db_qkvz,&L.gdn_conv1d,&E->d_gdn_conv[0],&E->d_gdn_conv_end[0],&E->d_sav_q[0],&E->d_sav_k[0],&E->d_sav_v[0],&E->d_sav_dec[0],&E->d_sav_bet[0],&uM}; E->launch(E->b_gdn_pre,96,128,a); });
    B("gdn_recur (x30)", 30, [&](){ void* a[]={&E->d_gdn_state[0],&E->d_gdn_state_end[0],&E->d_sav_q[0],&E->d_sav_k[0],&E->d_sav_v[0],&E->d_sav_dec[0],&E->d_sav_bet[0],&E->db_gdn_core_o,&uM}; E->launch(E->b_gdn_recur_multi,256,128,a); });
    B("gdn_gnorm (x30)", 30, [&](){ void* a[]={&E->db_gdn_core_o,&E->db_qkvz,&L.gdn_norm,&E->db_attn_f16,&E->db_block_out}; E->launch(E->b_gdn_gnorm,32,128,a,uM); });
    cuEventDestroy(e0); cuEventDestroy(e1);
}

void q4s_destroy(Qwen4SpecEngine* E) {
    if (!E) return;
    cuCtxSetCurrent(E->ctx);
    for (auto& kv : E->batch_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
    for (auto& kv : E->commit_graphs) if (kv.second) cuGraphExecDestroy(kv.second);
    if (E->df_draft_graph) cuGraphExecDestroy(E->df_draft_graph);
    if (E->mtp_b1_graph) cuGraphExecDestroy(E->mtp_b1_graph);
    if (E->graph_exec) cuGraphExecDestroy(E->graph_exec);
    if (E->graph) cuGraphDestroy(E->graph);
    if (E->d_state_arena) cuMemFree(E->d_state_arena);
    if (E->d_ple_ptrs) cuMemFree(E->d_ple_ptrs);
    if (E->h_ple) cuMemFreeHost(E->h_ple);
    if (E->d_arena) cuMemFree(E->d_arena);
    if (E->mod_df) cuModuleUnload(E->mod_df);
    if (E->mod_core) cuModuleUnload(E->mod_core);
    if (E->mod_ops) cuModuleUnload(E->mod_ops);
    if (E->mod_batch) cuModuleUnload(E->mod_batch);
    if (E->stream) cuStreamDestroy(E->stream);
    delete E;
}

} // extern "C"

