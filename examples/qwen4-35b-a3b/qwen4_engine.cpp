#include <thread>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <iostream>
#include <fcntl.h>
#include <unistd.h>

#define CU_CHECK(call) do { \
    CUresult _e = (call); \
    if (_e != CUDA_SUCCESS) { \
        const char* _s = nullptr; cuGetErrorString(_e, &_s); \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, _s ? _s : "?", __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

struct TensorLoc {
    uint64_t offset;
    uint64_t nbytes;
};

struct LayerPtrs {
    bool is_gdn;
    // HC attn & mlp
    CUdeviceptr ahc_norm, ahc_dw, ahc_ds, ahc_uw, ahc_us;
    CUdeviceptr mhc_norm, mhc_dw, mhc_ds, mhc_uw, mhc_us;
    // GDN
    CUdeviceptr gdn_qkvz_w, gdn_qkvz_s, gdn_out_w, gdn_out_s;
    CUdeviceptr gdn_ab_w, gdn_conv1d, gdn_A_log, gdn_dt_bias, gdn_norm;
    // QSA
    CUdeviceptr qsa_qkv_w, qsa_qkv_s, qsa_o_w, qsa_o_s, qsa_qn, qsa_kn;
    // MoE
    CUdeviceptr router_w, sh_gate_w, sh_gu_w, sh_gu_s, sh_d_w, sh_d_s;
    CUdeviceptr w13_w, w13_s, w13_s2g, w13_s2u;
    CUdeviceptr w2_w, w2_s, w2_s2;
    // Runtime state indices
    int gdn_idx; // 0..29
    int qsa_idx; // 0..9
};

struct Qwen4Engine {
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    CUmodule mod_core = nullptr;
    CUmodule mod_ops = nullptr;

    // Functions
    CUfunction fn_embed;
    CUfunction fn_ple_lookup, fn_ple_gate_conv;
    CUfunction fn_hc_cn, fn_hc_down, fn_hc_up;
    CUfunction fn_w4_2048_sk2, fn_w4_4096_sk8;
    CUfunction fn_w8_2048_sk2, fn_w8_2048_sk4, fn_w8_4096_sk8;
    CUfunction fn_gdn_pre, fn_gdn_recur_f32, fn_gdn_recur_bf16, fn_gdn_gnorm;
    CUfunction fn_qsa_pre, fn_qsa_attn;
    CUfunction fn_router_gemv, fn_router_topk;
    CUfunction fn_moe_w13, fn_moe_w2;
    CUfunction fn_lm_prep, fn_lm_screen, fn_lm_tau, fn_lm_scan82, fn_lm_exact;
    CUfunction fn_inc_pos;

    // Weight arena
    CUdeviceptr d_arena = 0;
    uint64_t arena_bytes = 0;

    // PLE UVA host memory (20.48 GB)
    void* h_ple = nullptr;
    uint64_t ple_file_bytes = 0;
    CUdeviceptr d_ple_ptrs = 0; // [128] u64
    float ple_scale = 0.0f;
    uint32_t eos_id = 248044;

    // Special pointers
    CUdeviceptr d_embed_w, d_embed_s, d_embed_s2;
    CUdeviceptr d_lm_hi4, d_lm_lo4, d_lm_s, d_lm_rl2;
    CUdeviceptr d_fhc_norm, d_fhc_dw, d_fhc_ds, d_fhc_uw, d_fhc_us;
    CUdeviceptr d_ple_kv_w, d_ple_kv_s, d_ple_nk, d_ple_nq, d_ple_nc, d_ple_conv1d;
    CUdeviceptr d_ple_mult, d_ple_offs, d_ple_sizes;

    LayerPtrs layers[40];

    // Runtime state & workspace
    int max_seq = 8192;
    bool use_bf16_gdn_state = false;

    CUdeviceptr d_state_arena = 0;
    uint64_t state_bytes = 0;

    // State buffers
    CUdeviceptr d_gdn_conv[30];   // [8192, 3] f32 = 98304 B
    CUdeviceptr d_gdn_state[30];  // [32, 128, 128] f32 (2 MB) or bf16 (1 MB)
    CUdeviceptr d_kv_k[10];       // [max_seq, 2, 256] f16
    CUdeviceptr d_kv_v[10];       // [max_seq, 2, 256] f16
    CUdeviceptr d_ple_conv_st;    // [8192, 9] f32 = 294912 B
    CUdeviceptr d_ple_hist;       // [2] i32
    CUdeviceptr d_pos;            // [1] i32
    CUdeviceptr d_tok;            // [1] i32 (input & next-token output!)

    // Precomputed RoPE cos/sin [max_seq, 32] f32
    CUdeviceptr d_cos, d_sin;

    // Scratchpad workspace
    CUdeviceptr d_x4;             // [4, 2048] f32
    CUdeviceptr d_xn;             // [4, 2048] f16
    CUdeviceptr d_hc_down;        // [256] f16
    CUdeviceptr d_inj;            // [4] f32
    CUdeviceptr d_hc_tmp;         // [33*8*8] f32
    CUdeviceptr d_hc_cnt;         // [33] u32
    CUdeviceptr d_mixed;          // [2048] f16
    CUdeviceptr d_block_out;      // [2048] f32
    CUdeviceptr d_qkvz;           // [12288] f32 (also used for QSA qkv[9216], PLE kv[10240])
    CUdeviceptr d_ple_emb;        // [2048] f16
    CUdeviceptr d_gdn_q;          // [16, 128] f32
    CUdeviceptr d_gdn_k;          // [16, 128] f32
    CUdeviceptr d_gdn_v;          // [32, 128] f32
    CUdeviceptr d_gdn_dec;        // [32] f32
    CUdeviceptr d_gdn_bet;        // [32] f32
    CUdeviceptr d_gdn_core_o;     // [32, 128] f32
    CUdeviceptr d_attn_f16;       // [4096] f16 (GDN gated norm / QSA flash decode out)
    CUdeviceptr d_qsa_q;          // [16, 256] f32
    CUdeviceptr d_qsa_gate;       // [16, 256] f32
    CUdeviceptr d_router_logits;  // [256] f32
    CUdeviceptr d_sh_gate;        // [1] f32
    CUdeviceptr d_topk_ids;       // [8] i32
    CUdeviceptr d_topk_w;         // [8] f32
    CUdeviceptr d_moe_inter;      // [8, 512] f16
    CUdeviceptr d_sh_inter;       // [512] f16
    CUdeviceptr d_lm_sumx;        // [16] f32
    CUdeviceptr d_lm_hnorm;       // [1] f32
    CUdeviceptr d_lm_approx;      // [248320] f32
    CUdeviceptr d_lm_bestkey;     // [1] u64
    CUdeviceptr d_lm_tau;         // [2] f32/u32
    CUdeviceptr d_lm_surv_ids;    // [4096] u32
    CUdeviceptr d_lm_surv_cnt;    // [1] u32

    // CUDA Graph for 1-token autoregressive decode step!
    CUgraph graph = nullptr;
    CUgraphExec graph_exec = nullptr;
    bool graph_ready = false;

    // Helpers to launch on stream
    void launch(CUfunction fn, uint32_t gx, uint32_t bx, void** args) {
        CU_CHECK(cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, stream, args, nullptr));
    }

    void enqueue_decode_step(bool run_lm_head = true, bool inc_pos = true) {
        // 1. Embed token -> x4[4, 2048] f32
        {
            void* args[] = {&d_embed_w, &d_embed_s, &d_embed_s2, &d_tok, &d_x4};
            launch(fn_embed, 1, 256, args);
        }

        uint32_t u0 = 0, u1 = 1;
        uint32_t nt33 = 33, nt32 = 32;
        uint32_t nt_qkvz = 1536, nt_out = 256, nt_qsa_qkv = 1152, nt_ple = 1280;
        uint32_t nt_lm = 31040, n_lm = 248320;

        for (int l = 0; l < 40; ++l) {
            LayerPtrs& L = layers[l];

            // Handle Layer 1 PLE (first combine Layer 0's mlp_out into x4!)
            if (l == 1) {
                // Combine L0 mlp_out into x4 (reuse L1 attn_hc norm temporarily — we'll re-norm after PLE!)
                void* a_cb[] = {&d_x4, &d_block_out, &d_inj, &L.ahc_norm, &d_xn, &u1};
                launch(fn_hc_cn, 4, 256, a_cb);

                // PLE n-gram lookup from UVA host memory
                void* a_pl[] = {&d_ple_ptrs, &d_tok, &d_ple_hist, &d_ple_mult, &d_ple_sizes, &d_ple_offs, &ple_scale, &eos_id, &d_ple_emb};
                launch(fn_ple_lookup, 16, 128, a_pl);

                // PLE key_proj + value_proj [10240, 2048] W8_G128 -> d_qkvz[10240] f32
                void* a_pkv[] = {&d_ple_kv_w, &d_ple_kv_s, &d_ple_emb, &d_qkvz, &nt_ple};
                launch(fn_w8_2048_sk2, 320, 256, a_pkv);

                // PLE gate + dilated conv1d + add into x4 + update ple_hist!
                void* a_pg[] = {&d_x4, &d_qkvz, &d_ple_nk, &d_ple_nq, &d_ple_nc, &d_ple_conv1d, &d_ple_conv_st, &d_tok, &d_ple_hist};
                launch(fn_ple_gate_conv, 4, 256, a_pg);
            }

            // Attention Hyper-Connection
            uint32_t do_comb_attn = (l == 0 || l == 1) ? 0u : 1u;
            {
                void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &L.ahc_norm, &d_xn, &do_comb_attn};
                launch(fn_hc_cn, 4, 256, a_cn);
                void* a_dn[] = {&L.ahc_dw, &L.ahc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33};
                launch(fn_hc_down, 264, 256, a_dn);
                void* a_up[] = {&L.ahc_uw, &L.ahc_us, &d_hc_down, &d_xn, &d_mixed};
                launch(fn_hc_up, 256, 256, a_up);
            }

            // Attention: GDN or QSA
            if (L.is_gdn) {
                // in_proj_qkvz [12288, 2048] W4 g=32 (NT=1536, sk=2 -> 384 CTAs!)
                void* a_qkvz[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &d_mixed, &d_qkvz, &nt_qkvz};
                launch(fn_w4_2048_sk2, 384, 256, a_qkvz);

                // GDN pre-recur (a,b + decay,beta + conv1d + silu + q/k L2 norm)
                CUdeviceptr gconv = d_gdn_conv[L.gdn_idx];
                void* a_pre[] = {&d_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &d_qkvz, &L.gdn_conv1d, &gconv,
                                 &d_gdn_q, &d_gdn_k, &d_gdn_v, &d_gdn_dec, &d_gdn_bet};
                launch(fn_gdn_pre, 96, 128, a_pre);

                // GDN single-pass delta recurrence across 256 CTAs!
                CUdeviceptr gstate = d_gdn_state[L.gdn_idx];
                void* a_rec[] = {&gstate, &d_gdn_q, &d_gdn_k, &d_gdn_v, &d_gdn_dec, &d_gdn_bet, &d_gdn_core_o};
                launch(use_bf16_gdn_state ? fn_gdn_recur_bf16 : fn_gdn_recur_f32, 256, 128, a_rec);

                // GDN gated RMSNorm (z is at d_qkvz + 8192 * 4!)
                CUdeviceptr d_z = d_qkvz + 8192 * 4;
                void* a_gn[] = {&d_gdn_core_o, &d_z, &L.gdn_norm, &d_attn_f16};
                launch(fn_gdn_gnorm, 32, 128, a_gn);

                // GDN out_proj [2048, 4096] W4 g=32 (NT=256, sk=8 -> 256 CTAs!)
                void* a_out[] = {&L.gdn_out_w, &L.gdn_out_s, &d_attn_f16, &d_block_out, &nt_out};
                launch(fn_w4_4096_sk8, 256, 256, a_out);
            } else {
                // QSA qkv_proj [9216, 2048] W8_G128 (NT=1152, sk=2 -> 288 CTAs!)
                void* a_qkv[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &d_mixed, &d_qkvz, &nt_qsa_qkv};
                launch(fn_w8_2048_sk2, 288, 256, a_qkv);

                // QSA norm + partial RoPE + KV cache append
                CUdeviceptr kc = d_kv_k[L.qsa_idx], vc = d_kv_v[L.qsa_idx];
                void* a_qp[] = {&d_qkvz, &L.qsa_qn, &L.qsa_kn, &d_cos, &d_sin, &d_pos, &d_qsa_q, &d_qsa_gate, &kc, &vc};
                launch(fn_qsa_pre, 20, 256, a_qp);

                // QSA FlashDecode + fused sigmoid gate
                void* a_qa[] = {&d_qsa_q, &d_qsa_gate, &kc, &vc, &d_pos, &d_attn_f16};
                launch(fn_qsa_attn, 16, 256, a_qa);

                // QSA o_proj [2048, 4096] W8_G128 (NT=256, sk=8 -> 256 CTAs!)
                void* a_o[] = {&L.qsa_o_w, &L.qsa_o_s, &d_attn_f16, &d_block_out, &nt_out};
                launch(fn_w8_4096_sk8, 256, 256, a_o);
            }

            // MLP Hyper-Connection (combines attn_out * attn_inj into x4!)
            {
                void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &L.mhc_norm, &d_xn, &u1};
                launch(fn_hc_cn, 4, 256, a_cn);
                void* a_dn[] = {&L.mhc_dw, &L.mhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt33};
                launch(fn_hc_down, 264, 256, a_dn);
                void* a_up[] = {&L.mhc_uw, &L.mhc_us, &d_hc_down, &d_xn, &d_mixed};
                launch(fn_hc_up, 256, 256, a_up);
            }

            // Router + Shared Gate + Softmax TopK(8)
            {
                void* a_rg[] = {&L.router_w, &L.sh_gate_w, &d_mixed, &d_router_logits, &d_sh_gate};
                launch(fn_router_gemv, 257, 128, a_rg);
                void* a_rt[] = {&d_router_logits, &d_topk_ids, &d_topk_w};
                launch(fn_router_topk, 1, 256, a_rt);
            }

            // Fused NVFP4 MoE W13+SiLU + Shared Expert GU -> 288 CTAs!
            {
                void* a_w13[] = {&L.w13_w, &L.w13_s, &L.w13_s2g, &L.w13_s2u,
                                 &L.sh_gu_w, &L.sh_gu_s, &d_mixed, &d_topk_ids, &d_moe_inter, &d_sh_inter};
                launch(fn_moe_w13, 288, 256, a_w13);
            }

            // Fused Load-Balanced NVFP4 MoE W2 + Shared Expert Down -> d_block_out!
            {
                void* a_w2[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &L.sh_d_w, &L.sh_d_s,
                                &d_moe_inter, &d_sh_inter, &d_topk_ids, &d_topk_w, &d_sh_gate, &d_block_out};
                launch(fn_moe_w2, 256, 256, a_w2);
            }
        }

        // Final HC mixer (combines Layer 39 mlp_out into x4, outputs d_mixed = h_final[2048] f16!)
        {
            void* a_cn[] = {&d_x4, &d_block_out, &d_inj, &d_fhc_norm, &d_xn, &u1};
            launch(fn_hc_cn, 4, 256, a_cn);
            void* a_dn[] = {&d_fhc_dw, &d_fhc_ds, &d_xn, &d_hc_down, &d_inj, &d_hc_tmp, &d_hc_cnt, &nt32};
            launch(fn_hc_down, 256, 256, a_dn);
            void* a_up[] = {&d_fhc_uw, &d_fhc_us, &d_hc_down, &d_xn, &d_mixed};
            launch(fn_hc_up, 256, 256, a_up);
        }

        if (run_lm_head) {
            // Exact Lossless 4+4 LM Head Screen (96.8% SOL!) + 82-CTA Parallel Exact Rescore!
            void* a_pr[] = {&d_mixed, &d_lm_sumx, &d_lm_hnorm, &d_lm_bestkey, &d_lm_surv_cnt};
            launch(fn_lm_prep, 1, 256, a_pr);
            void* a_sc[] = {&d_lm_hi4, &d_lm_s, &d_mixed, &d_lm_sumx, &d_lm_approx, &d_lm_bestkey, &nt_lm};
            launch(fn_lm_screen, 328, 256, a_sc);
            void* a_tau[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &d_mixed, &d_lm_bestkey, &d_lm_tau};
            launch(fn_lm_tau, 1, 32, a_tau);
            void* a_s82[] = {&d_lm_approx, &d_lm_rl2, &d_lm_hnorm, &d_lm_tau, &d_lm_surv_ids, &d_lm_surv_cnt, &n_lm};
            launch(fn_lm_scan82, 82, 256, a_s82);
            void* a_ex[] = {&d_lm_hi4, &d_lm_lo4, &d_lm_s, &d_mixed, &d_lm_tau, &d_lm_surv_ids, &d_lm_surv_cnt, &d_tok};
            launch(fn_lm_exact, 1, 256, a_ex);
        }

        if (inc_pos) {
            void* a_ip[] = {&d_pos};
            launch(fn_inc_pos, 1, 1, a_ip);
        }
    }
};

// Minimal helper to read full file into GPU memory in 256 MB chunks
static void load_file_to_gpu(const char* path, CUdeviceptr dst, uint64_t total_bytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open arena"); exit(1); }
    const size_t CHUNK = 128 * 1024 * 1024;
    void* hbuf = nullptr;
    CU_CHECK(cuMemHostAlloc(&hbuf, CHUNK, 0));
    uint64_t done = 0;
    while (done < total_bytes) {
        size_t to_read = (total_bytes - done < CHUNK) ? (size_t)(total_bytes - done) : CHUNK;
        size_t got = 0;
        while (got < to_read) {
            ssize_t r = read(fd, (char*)hbuf + got, to_read - got);
            if (r <= 0) { perror("read arena"); exit(1); }
            got += r;
        }
        CU_CHECK(cuMemcpyHtoD(dst + done, hbuf, got));
        done += got;
    }
    CU_CHECK(cuMemFreeHost(hbuf));
    close(fd);
}

extern "C" {

Qwen4Engine* q4_create(
    const char* arena_bin,
    uint64_t arena_bytes,
    const char* core_cubin,
    const char* ops_cubin,
    const char* ple_safetensors,
    const uint64_t* ple_shard_file_offsets, // 128 byte offsets from start of ple-ngram.safetensors
    const char** tensor_names,
    const uint64_t* tensor_offsets,
    int num_tensors,
    float ple_scale,
    int max_seq,
    int use_bf16_gdn_state
) {
    CU_CHECK(cuInit(0));
    CUdevice dev;
    CU_CHECK(cuDeviceGet(&dev, 0));
    auto* E = new Qwen4Engine();
    CU_CHECK(cuDevicePrimaryCtxRetain(&E->ctx, dev));
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CU_CHECK(cuStreamCreate(&E->stream, CU_STREAM_NON_BLOCKING));

    E->arena_bytes = arena_bytes;
    E->ple_scale = ple_scale;
    E->max_seq = max_seq;
    E->use_bf16_gdn_state = (use_bf16_gdn_state != 0);

    // Load cubins
    CU_CHECK(cuModuleLoad(&E->mod_core, core_cubin));
    CU_CHECK(cuModuleLoad(&E->mod_ops, ops_cubin));

    auto get_c = [&](const char* n) { CUfunction f; CU_CHECK(cuModuleGetFunction(&f, E->mod_core, n)); return f; };
    auto get_o = [&](const char* n) { CUfunction f; CU_CHECK(cuModuleGetFunction(&f, E->mod_ops, n)); return f; };

    E->fn_hc_cn = get_c("hc_combine_norm_m1");
    E->fn_hc_down = get_c("hc_down_fast_m1");
    E->fn_hc_up = get_c("hc_up_mix_w8_m1");
    E->fn_moe_w13 = get_c("moe_w13_silu_fused_m1");
    E->fn_moe_w2 = get_c("moe_w2_reduce_fused_m1");
    E->fn_lm_screen = get_c("lm_head_screen_m1");

    E->fn_w4_2048_sk2 = get_o("gemv_w4_k2048_sk2_f32");
    E->fn_w4_4096_sk8 = get_o("gemv_w4_k4096_sk8_f32");
    E->fn_w8_2048_sk2 = get_o("gemv_w8_k2048_sk2_f32");
    E->fn_w8_2048_sk4 = get_o("gemv_w8_k2048_sk4_f32");
    E->fn_w8_4096_sk8 = get_o("gemv_w8_k4096_sk8_f32");
    E->fn_embed = get_o("embed_nvfp4_m1");
    E->fn_ple_lookup = get_o("ple_ngram_lookup_m1");
    E->fn_ple_gate_conv = get_o("ple_gate_conv_add_m1");
    E->fn_gdn_pre = get_o("gdn_pre_recur_m1");
    E->fn_gdn_recur_f32 = get_o("gdn_delta_recur_f32_m1");
    E->fn_gdn_recur_bf16 = get_o("gdn_delta_recur_bf16_m1");
    E->fn_gdn_gnorm = get_o("gdn_gated_norm_m1");
    E->fn_qsa_pre = get_o("qsa_norm_rope_kv_m1");
    E->fn_qsa_attn = get_o("qsa_flash_decode_m1");
    E->fn_router_gemv = get_o("router_gemv_bf16_m1");
    E->fn_router_topk = get_o("router_softmax_topk8_m1");
    E->fn_lm_prep = get_o("lm_head_prep_m1");
    E->fn_lm_tau = get_o("lm_head_rescore_tau_m1");
    E->fn_lm_scan82 = get_o("lm_head_rescore_scan82_m1");
    E->fn_lm_exact = get_o("lm_head_rescore_exact_m1");
    E->fn_inc_pos = get_o("inc_pos_m1");

    // Allocate & load GPU weight arena
    CU_CHECK(cuMemAlloc(&E->d_arena, arena_bytes));
    load_file_to_gpu(arena_bin, E->d_arena, arena_bytes);

    std::unordered_map<std::string, CUdeviceptr> mp;
    for (int i = 0; i < num_tensors; ++i) {
        mp[tensor_names[i]] = E->d_arena + tensor_offsets[i];
    }
    auto P = [&](const std::string& k) -> CUdeviceptr {
        auto it = mp.find(k);
        if (it == mp.end()) { fprintf(stderr, "Missing tensor: %s\n", k.c_str()); exit(1); }
        return it->second;
    };

    E->d_embed_w = P("embed.w"); E->d_embed_s = P("embed.s"); E->d_embed_s2 = P("embed.s2");
    E->d_lm_hi4 = P("lm_head.hi4"); E->d_lm_lo4 = P("lm_head.lo4"); E->d_lm_s = P("lm_head.s"); E->d_lm_rl2 = P("lm_head.rl2");
    E->d_fhc_norm = P("final_hc.norm"); E->d_fhc_dw = P("final_hc.down_w"); E->d_fhc_ds = P("final_hc.down_s");
    E->d_fhc_uw = P("final_hc.up_w"); E->d_fhc_us = P("final_hc.up_s");
    E->d_ple_kv_w = P("ple.kv_w"); E->d_ple_kv_s = P("ple.kv_s");
    E->d_ple_nk = P("ple.norm_key"); E->d_ple_nq = P("ple.norm_query"); E->d_ple_nc = P("ple.norm_conv");
    E->d_ple_conv1d = P("ple.conv1d"); E->d_ple_mult = P("ple.mult"); E->d_ple_offs = P("ple.offs"); E->d_ple_sizes = P("ple.sizes");

    int g_i = 0, q_i = 0;
    for (int l = 0; l < 40; ++l) {
        std::string op = "L" + std::to_string(l);
        LayerPtrs& L = E->layers[l];
        L.is_gdn = (l % 4 != 3);
        L.ahc_norm = P(op + ".attn_hc.norm"); L.ahc_dw = P(op + ".attn_hc.down_w"); L.ahc_ds = P(op + ".attn_hc.down_s");
        L.ahc_uw = P(op + ".attn_hc.up_w"); L.ahc_us = P(op + ".attn_hc.up_s");
        L.mhc_norm = P(op + ".mlp_hc.norm"); L.mhc_dw = P(op + ".mlp_hc.down_w"); L.mhc_ds = P(op + ".mlp_hc.down_s");
        L.mhc_uw = P(op + ".mlp_hc.up_w"); L.mhc_us = P(op + ".mlp_hc.up_s");
        if (L.is_gdn) {
            L.gdn_idx = g_i++; L.qsa_idx = -1;
            L.gdn_qkvz_w = P(op + ".gdn.qkvz_w"); L.gdn_qkvz_s = P(op + ".gdn.qkvz_s");
            L.gdn_out_w = P(op + ".gdn.out_w"); L.gdn_out_s = P(op + ".gdn.out_s");
            L.gdn_ab_w = P(op + ".gdn.ab_w"); L.gdn_conv1d = P(op + ".gdn.conv1d");
            L.gdn_A_log = P(op + ".gdn.A_log"); L.gdn_dt_bias = P(op + ".gdn.dt_bias"); L.gdn_norm = P(op + ".gdn.norm");
        } else {
            L.qsa_idx = q_i++; L.gdn_idx = -1;
            L.qsa_qkv_w = P(op + ".qsa.qkv_w"); L.qsa_qkv_s = P(op + ".qsa.qkv_s");
            L.qsa_o_w = P(op + ".qsa.o_w"); L.qsa_o_s = P(op + ".qsa.o_s");
            L.qsa_qn = P(op + ".qsa.q_norm"); L.qsa_kn = P(op + ".qsa.k_norm");
        }
        L.router_w = P(op + ".moe.router_w"); L.sh_gate_w = P(op + ".moe.sh_gate_w");
        L.sh_gu_w = P(op + ".moe.sh_gu_w"); L.sh_gu_s = P(op + ".moe.sh_gu_s");
        L.sh_d_w = P(op + ".moe.sh_d_w"); L.sh_d_s = P(op + ".moe.sh_d_s");
        L.w13_w = P(op + ".moe.w13_w"); L.w13_s = P(op + ".moe.w13_s");
        L.w13_s2g = P(op + ".moe.w13_s2g"); L.w13_s2u = P(op + ".moe.w13_s2u");
        L.w2_w = P(op + ".moe.w2_w"); L.w2_s = P(op + ".moe.w2_s"); L.w2_s2 = P(op + ".moe.w2_s2");
    }

    // Load PLE ngram table into UVA device-mapped pinned host memory!
    {
        int fd = open(ple_safetensors, O_RDONLY);
        if (fd < 0) { perror("open ple"); exit(1); }
        uint64_t fsz = lseek(fd, 0, SEEK_END);
        lseek(fd, 0, SEEK_SET);
        E->ple_file_bytes = fsz;
        // Allocate pinned host RAM with DEVICEMAP so GPU reads directly over PCIe Gen4!
        CU_CHECK(cuMemHostAlloc(&E->h_ple, fsz, CU_MEMHOSTALLOC_DEVICEMAP));
        {
            const int NT = 16;
            std::vector<std::thread> ths;
            uint64_t per = (fsz + NT - 1) / NT;
            for (int t = 0; t < NT; ++t) {
                uint64_t s = (uint64_t)t * per;
                uint64_t e = std::min(fsz, s + per);
                if (s >= e) break;
                ths.emplace_back([fd, base=(char*)E->h_ple, s, e]() {
                    uint64_t cur = s;
                    while (cur < e) {
                        size_t ch = (e - cur > (1ULL << 26)) ? (1ULL << 26) : (size_t)(e - cur);
                        ssize_t r = pread(fd, base + cur, ch, (off_t)cur);
                        if (r <= 0) { perror("pread ple"); exit(1); }
                        cur += r;
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
        close(fd);
        CUdeviceptr ple_dev_base = 0;
        CU_CHECK(cuMemHostGetDevicePointer(&ple_dev_base, E->h_ple, 0));
        uint64_t ptrs[128];
        for (int s = 0; s < 128; ++s) ptrs[s] = (uint64_t)ple_dev_base + ple_shard_file_offsets[s];
        CU_CHECK(cuMemAlloc(&E->d_ple_ptrs, 128 * sizeof(uint64_t)));
        CU_CHECK(cuMemcpyHtoD(E->d_ple_ptrs, ptrs, 128 * sizeof(uint64_t)));
    }

    // Allocate runtime state & scratchpad in one contiguous GPU block!
    uint64_t cur = 0;
    auto alloc_sz = [&](uint64_t n) {
        cur = (cur + 255ULL) & ~255ULL;
        uint64_t off = cur;
        cur += n;
        return off;
    };
    uint64_t gdn_state_sz = E->use_bf16_gdn_state ? (32ULL * 128 * 128 * 2) : (32ULL * 128 * 128 * 4);
    uint64_t kv_sz = (uint64_t)max_seq * 2 * 256 * 2;
    uint64_t off_gdn_conv[30], off_gdn_state[30], off_kv_k[10], off_kv_v[10];
    for (int i = 0; i < 30; ++i) { off_gdn_conv[i] = alloc_sz(8192 * 3 * 4); off_gdn_state[i] = alloc_sz(gdn_state_sz); }
    for (int i = 0; i < 10; ++i) { off_kv_k[i] = alloc_sz(kv_sz); off_kv_v[i] = alloc_sz(kv_sz); }
    uint64_t o_ple_cs = alloc_sz(8192 * 9 * 4);
    uint64_t o_ple_h = alloc_sz(8);
    uint64_t o_pos = alloc_sz(4);
    uint64_t o_tok = alloc_sz(4);
    uint64_t o_cos = alloc_sz((uint64_t)max_seq * 32 * 4);
    uint64_t o_sin = alloc_sz((uint64_t)max_seq * 32 * 4);
    uint64_t o_x4 = alloc_sz(8192 * 4);
    uint64_t o_xn = alloc_sz(8192 * 2);
    uint64_t o_hcd = alloc_sz(256 * 2);
    uint64_t o_inj = alloc_sz(16);
    uint64_t o_hct = alloc_sz(33 * 8 * 8 * 4);
    uint64_t o_hcc = alloc_sz(33 * 4);
    uint64_t o_mix = alloc_sz(2048 * 2);
    uint64_t o_bo = alloc_sz(2048 * 4);
    uint64_t o_qkvz = alloc_sz(12288 * 4);
    uint64_t o_pemb = alloc_sz(2048 * 2);
    uint64_t o_gq = alloc_sz(2048 * 4), o_gk = alloc_sz(2048 * 4), o_gv = alloc_sz(4096 * 4);
    uint64_t o_gdec = alloc_sz(128), o_gbet = alloc_sz(128), o_gco = alloc_sz(4096 * 4);
    uint64_t o_af16 = alloc_sz(4096 * 2);
    uint64_t o_qq = alloc_sz(4096 * 4), o_qg = alloc_sz(4096 * 4);
    uint64_t o_rl = alloc_sz(256 * 4), o_sg = alloc_sz(4), o_ti = alloc_sz(32), o_tw = alloc_sz(32);
    uint64_t o_mi = alloc_sz(8 * 512 * 2), o_si = alloc_sz(512 * 2);
    uint64_t o_lsx = alloc_sz(64), o_lhn = alloc_sz(4), o_lap = alloc_sz(248320 * 4);
    uint64_t o_lbk = alloc_sz(8), o_ltau = alloc_sz(8), o_lsi = alloc_sz(4096 * 4), o_lsc = alloc_sz(4);

    E->state_bytes = cur;
    CU_CHECK(cuMemAlloc(&E->d_state_arena, cur));
    CU_CHECK(cuMemsetD8(E->d_state_arena, 0, cur));

    CUdeviceptr B = E->d_state_arena;
    for (int i = 0; i < 30; ++i) { E->d_gdn_conv[i] = B + off_gdn_conv[i]; E->d_gdn_state[i] = B + off_gdn_state[i]; }
    for (int i = 0; i < 10; ++i) { E->d_kv_k[i] = B + off_kv_k[i]; E->d_kv_v[i] = B + off_kv_v[i]; }
    E->d_ple_conv_st = B + o_ple_cs; E->d_ple_hist = B + o_ple_h; E->d_pos = B + o_pos; E->d_tok = B + o_tok;
    E->d_cos = B + o_cos; E->d_sin = B + o_sin;
    E->d_x4 = B + o_x4; E->d_xn = B + o_xn; E->d_hc_down = B + o_hcd; E->d_inj = B + o_inj;
    E->d_hc_tmp = B + o_hct; E->d_hc_cnt = B + o_hcc; E->d_mixed = B + o_mix; E->d_block_out = B + o_bo;
    E->d_qkvz = B + o_qkvz; E->d_ple_emb = B + o_pemb;
    E->d_gdn_q = B + o_gq; E->d_gdn_k = B + o_gk; E->d_gdn_v = B + o_gv;
    E->d_gdn_dec = B + o_gdec; E->d_gdn_bet = B + o_gbet; E->d_gdn_core_o = B + o_gco;
    E->d_attn_f16 = B + o_af16; E->d_qsa_q = B + o_qq; E->d_qsa_gate = B + o_qg;
    E->d_router_logits = B + o_rl; E->d_sh_gate = B + o_sg; E->d_topk_ids = B + o_ti; E->d_topk_w = B + o_tw;
    E->d_moe_inter = B + o_mi; E->d_sh_inter = B + o_si;
    E->d_lm_sumx = B + o_lsx; E->d_lm_hnorm = B + o_lhn; E->d_lm_approx = B + o_lap;
    E->d_lm_bestkey = B + o_lbk; E->d_lm_tau = B + o_ltau; E->d_lm_surv_ids = B + o_lsi; E->d_lm_surv_cnt = B + o_lsc;

    // Precompute partial RoPE cos/sin (rotary_dim=64 -> 32 freqs, theta=1e7)
    {
        std::vector<float> hcos(max_seq * 32), hsin(max_seq * 32);
        double inv_f[32];
        for (int i = 0; i < 32; ++i) inv_f[i] = 1.0 / pow(1e7, (2.0 * i) / 64.0);
        for (int p = 0; p < max_seq; ++p) {
            for (int i = 0; i < 32; ++i) {
                double ang = (double)p * inv_f[i];
                hcos[p * 32 + i] = (float)cos(ang);
                hsin[p * 32 + i] = (float)sin(ang);
            }
        }
        CU_CHECK(cuMemcpyHtoD(E->d_cos, hcos.data(), hcos.size() * 4));
        CU_CHECK(cuMemcpyHtoD(E->d_sin, hsin.data(), hsin.size() * 4));
    }

    // Capture CUDA Graph for 1 full autoregressive B=1 decode step!
    CU_CHECK(cuStreamBeginCapture(E->stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    E->enqueue_decode_step(true, true);
    CU_CHECK(cuStreamEndCapture(E->stream, &E->graph));
    CU_CHECK(cuGraphInstantiate(&E->graph_exec, E->graph, 0));
    E->graph_ready = true;
    CU_CHECK(cuStreamSynchronize(E->stream));

    return E;
}

void q4_reset(Qwen4Engine* E) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    // Zero only state (GDN conv/state, PLE conv state, pos, hc_cnt) — keep cos/sin intact!
    uint64_t gdn_state_sz = E->use_bf16_gdn_state ? (32ULL * 128 * 128 * 2) : (32ULL * 128 * 128 * 4);
    for (int i = 0; i < 30; ++i) {
        CU_CHECK(cuMemsetD8Async(E->d_gdn_conv[i], 0, 8192 * 3 * 4, E->stream));
        CU_CHECK(cuMemsetD8Async(E->d_gdn_state[i], 0, gdn_state_sz, E->stream));
    }
    CU_CHECK(cuMemsetD8Async(E->d_ple_conv_st, 0, 8192 * 9 * 4, E->stream));
    CU_CHECK(cuMemsetD8Async(E->d_hc_cnt, 0, 33 * 4, E->stream));
    uint32_t zero = 0;
    CU_CHECK(cuMemcpyHtoDAsync(E->d_pos, &zero, 4, E->stream));
    uint32_t eos2[2] = {E->eos_id, E->eos_id};
    CU_CHECK(cuMemcpyHtoDAsync(E->d_ple_hist, eos2, 8, E->stream));
    CU_CHECK(cuStreamSynchronize(E->stream));
}

// Prefill token-by-token (skipping LM head on prompt tokens 0..len-2, running full graph on last prompt token!)
int32_t q4_prefill(Qwen4Engine* E, const int32_t* prompt_ids, int prompt_len) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    for (int i = 0; i < prompt_len - 1; ++i) {
        int32_t tid = prompt_ids[i];
        CU_CHECK(cuMemcpyHtoDAsync(E->d_tok, &tid, 4, E->stream));
        E->enqueue_decode_step(false, true);
    }
    int32_t last_id = prompt_ids[prompt_len - 1];
    CU_CHECK(cuMemcpyHtoDAsync(E->d_tok, &last_id, 4, E->stream));
    CU_CHECK(cuGraphLaunch(E->graph_exec, E->stream));
    int32_t next_tok = 0;
    CU_CHECK(cuMemcpyDtoHAsync(&next_tok, E->d_tok, 4, E->stream));
    CU_CHECK(cuStreamSynchronize(E->stream));
    return next_tok;
}

int32_t q4_decode_one(Qwen4Engine* E) {
    CU_CHECK(cuGraphLaunch(E->graph_exec, E->stream));
    int32_t next_tok = 0;
    CU_CHECK(cuMemcpyDtoHAsync(&next_tok, E->d_tok, 4, E->stream));
    CU_CHECK(cuStreamSynchronize(E->stream));
    return next_tok;
}

// Generate up to max_new tokens via CUDA Graph, stopping on eos_ids, returning decode elapsed ms (CUDA events!)
int q4_generate(Qwen4Engine* E, const int32_t* prompt_ids, int prompt_len, int max_new,
                int32_t* out_ids, float* out_decode_ms) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4_reset(E);
    int32_t tok = q4_prefill(E, prompt_ids, prompt_len);
    out_ids[0] = tok;
    int n = 1;
    if (tok == 248044 || tok == 248046 || max_new <= 1) {
        *out_decode_ms = 0.0f;
        return n;
    }
    CUevent ev_s, ev_e;
    CU_CHECK(cuEventCreate(&ev_s, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventCreate(&ev_e, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventRecord(ev_s, E->stream));
    for (int i = 1; i < max_new; ++i) {
        CU_CHECK(cuGraphLaunch(E->graph_exec, E->stream));
        CU_CHECK(cuMemcpyDtoHAsync(&tok, E->d_tok, 4, E->stream));
        CU_CHECK(cuStreamSynchronize(E->stream));
        out_ids[n++] = tok;
        if (tok == 248044 || tok == 248046) break;
    }
    CU_CHECK(cuEventRecord(ev_e, E->stream));
    CU_CHECK(cuEventSynchronize(ev_e));
    CU_CHECK(cuEventElapsedTime(out_decode_ms, ev_s, ev_e));
    cuEventDestroy(ev_s); cuEventDestroy(ev_e);
    return n;
}

// Pure GPU CUDA-Event timing of N back-to-back CUDA-Graph decode steps (zero CPU-GPU sync inside!)
float q4_bench_steps(Qwen4Engine* E, int n_steps, int32_t* out_ids) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    CUevent ev_s, ev_e;
    CU_CHECK(cuEventCreate(&ev_s, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventCreate(&ev_e, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventRecord(ev_s, E->stream));
    for (int i = 0; i < n_steps; ++i) {
        CU_CHECK(cuGraphLaunch(E->graph_exec, E->stream));
        if (out_ids) CU_CHECK(cuMemcpyDtoHAsync(&out_ids[i], E->d_tok, 4, E->stream));
    }
    CU_CHECK(cuEventRecord(ev_e, E->stream));
    CU_CHECK(cuEventSynchronize(ev_e));
    float ms = 0.0f;
    CU_CHECK(cuEventElapsedTime(&ms, ev_s, ev_e));
    cuEventDestroy(ev_s); cuEventDestroy(ev_e);
    return ms;
}


void q4_debug_last_token(
    Qwen4Engine* E, const int32_t* prompt_ids, int prompt_len,
    float* out_embed, float* out_l0_ain, float* out_l0_aout, float* out_l0_mout,
    int32_t* out_l0_topk, float* out_l1_ain, float* out_l3_aout, float* out_h_final,
    int32_t* out_meta
) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4_reset(E);
    for (int i = 0; i < prompt_len - 1; ++i) {
        int32_t tid = prompt_ids[i];
        CU_CHECK(cuMemcpyHtoDAsync(E->d_tok, &tid, 4, E->stream));
        E->enqueue_decode_step(false, true);
    }
    int32_t last_id = prompt_ids[prompt_len - 1];
    CU_CHECK(cuMemcpyHtoDAsync(E->d_tok, &last_id, 4, E->stream));
    CU_CHECK(cuStreamSynchronize(E->stream));

    auto copy_f16_to_f32 = [&](CUdeviceptr dptr, float* dst, int n) {
        std::vector<uint16_t> h(n);
        CU_CHECK(cuStreamSynchronize(E->stream));
        CU_CHECK(cuMemcpyDtoH(h.data(), dptr, n * 2));
        for (int i = 0; i < n; ++i) {
            uint16_t x = h[i];
            uint32_t s = (x >> 15) & 1, e = (x >> 10) & 31, m = x & 1023;
            uint32_t f;
            if (e == 0) { if (m) { float v = ldexpf((float)m, -24); dst[i] = s ? -v : v; continue; } f = (s << 31); }
            else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
            else f = (s << 31) | ((e + 112) << 23) | (m << 13);
            memcpy(&dst[i], &f, 4);
        }
    };
    auto copy_f32 = [&](CUdeviceptr dptr, float* dst, int n) {
        CU_CHECK(cuStreamSynchronize(E->stream));
        CU_CHECK(cuMemcpyDtoH(dst, dptr, n * 4));
    };

    {
        void* args[] = {&E->d_embed_w, &E->d_embed_s, &E->d_embed_s2, &E->d_tok, &E->d_x4};
        E->launch(E->fn_embed, 1, 256, args);
    }
    copy_f32(E->d_x4, out_embed, 2048);

    uint32_t u0 = 0, u1 = 1, nt33 = 33, nt32 = 32;
    uint32_t nt_qkvz = 1536, nt_out = 256, nt_qsa_qkv = 1152, nt_ple = 1280;
    uint32_t nt_lm = 31040, n_lm = 248320;
    for (int l = 0; l < 40; ++l) {
        LayerPtrs& L = E->layers[l];
        if (l == 1) {
            void* a_cb[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.ahc_norm, &E->d_xn, &u1};
            E->launch(E->fn_hc_cn, 4, 256, a_cb);
            void* a_pl[] = {&E->d_ple_ptrs, &E->d_tok, &E->d_ple_hist, &E->d_ple_mult, &E->d_ple_sizes, &E->d_ple_offs, &E->ple_scale, &E->eos_id, &E->d_ple_emb};
            E->launch(E->fn_ple_lookup, 16, 128, a_pl);
            void* a_pkv[] = {&E->d_ple_kv_w, &E->d_ple_kv_s, &E->d_ple_emb, &E->d_qkvz, &nt_ple};
            E->launch(E->fn_w8_2048_sk2, 320, 256, a_pkv);
            void* a_pg[] = {&E->d_x4, &E->d_qkvz, &E->d_ple_nk, &E->d_ple_nq, &E->d_ple_nc, &E->d_ple_conv1d, &E->d_ple_conv_st, &E->d_tok, &E->d_ple_hist};
            E->launch(E->fn_ple_gate_conv, 4, 256, a_pg);
        }
        uint32_t do_comb_attn = (l == 0 || l == 1) ? 0u : 1u;
        {
            void* a_cn[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.ahc_norm, &E->d_xn, &do_comb_attn};
            E->launch(E->fn_hc_cn, 4, 256, a_cn);
            void* a_dn[] = {&L.ahc_dw, &L.ahc_ds, &E->d_xn, &E->d_hc_down, &E->d_inj, &E->d_hc_tmp, &E->d_hc_cnt, &nt33};
            E->launch(E->fn_hc_down, 264, 256, a_dn);
            void* a_up[] = {&L.ahc_uw, &L.ahc_us, &E->d_hc_down, &E->d_xn, &E->d_mixed};
            E->launch(E->fn_hc_up, 256, 256, a_up);
        }
        if (l == 0) copy_f16_to_f32(E->d_mixed, out_l0_ain, 2048);
        if (l == 1) copy_f16_to_f32(E->d_mixed, out_l1_ain, 2048);

        if (L.is_gdn) {
            void* a_qkvz[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &E->d_mixed, &E->d_qkvz, &nt_qkvz};
            E->launch(E->fn_w4_2048_sk2, 384, 256, a_qkvz);
            CUdeviceptr gconv = E->d_gdn_conv[L.gdn_idx];
            void* a_pre[] = {&E->d_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &E->d_qkvz, &L.gdn_conv1d, &gconv,
                             &E->d_gdn_q, &E->d_gdn_k, &E->d_gdn_v, &E->d_gdn_dec, &E->d_gdn_bet};
            E->launch(E->fn_gdn_pre, 96, 128, a_pre);
            CUdeviceptr gstate = E->d_gdn_state[L.gdn_idx];
            void* a_rec[] = {&gstate, &E->d_gdn_q, &E->d_gdn_k, &E->d_gdn_v, &E->d_gdn_dec, &E->d_gdn_bet, &E->d_gdn_core_o};
            E->launch(E->use_bf16_gdn_state ? E->fn_gdn_recur_bf16 : E->fn_gdn_recur_f32, 256, 128, a_rec);
            CUdeviceptr d_z = E->d_qkvz + 8192 * 4;
            void* a_gn[] = {&E->d_gdn_core_o, &d_z, &L.gdn_norm, &E->d_attn_f16};
            E->launch(E->fn_gdn_gnorm, 32, 128, a_gn);
            void* a_out[] = {&L.gdn_out_w, &L.gdn_out_s, &E->d_attn_f16, &E->d_block_out, &nt_out};
            E->launch(E->fn_w4_4096_sk8, 256, 256, a_out);
        } else {
            void* a_qkv[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &E->d_mixed, &E->d_qkvz, &nt_qsa_qkv};
            E->launch(E->fn_w8_2048_sk2, 288, 256, a_qkv);
            CUdeviceptr kc = E->d_kv_k[L.qsa_idx], vc = E->d_kv_v[L.qsa_idx];
            void* a_qp[] = {&E->d_qkvz, &L.qsa_qn, &L.qsa_kn, &E->d_cos, &E->d_sin, &E->d_pos,
                            &E->d_qsa_q, &E->d_qsa_gate, &kc, &vc};
            E->launch(E->fn_qsa_pre, 20, 256, a_qp);
            void* a_qa[] = {&E->d_qsa_q, &E->d_qsa_gate, &kc, &vc, &E->d_pos, &E->d_attn_f16};
            E->launch(E->fn_qsa_attn, 16, 256, a_qa);
            void* a_qo[] = {&L.qsa_o_w, &L.qsa_o_s, &E->d_attn_f16, &E->d_block_out, &nt_out};
            E->launch(E->fn_w8_4096_sk8, 256, 256, a_qo);
        }
        if (l == 0) copy_f32(E->d_block_out, out_l0_aout, 2048);
        {
            auto chk = [&](const char* tag, CUdeviceptr p, int n, bool f16) {
                std::vector<float> v(n);
                if (f16) copy_f16_to_f32(p, v.data(), n); else copy_f32(p, v.data(), n);
                int nn = 0; float mx = 0;
                for (float x : v) { if (std::isnan(x) || std::isinf(x)) nn++; else if (fabsf(x) > mx) mx = fabsf(x); }
                if (nn > 0 || l == 11) fprintf(stderr, "[L%02d] %-12s nan_inf=%d max=%.4f v[0..3]=%.3f %.3f %.3f %.3f\n", l, tag, nn, mx, v[0], v[1], v[2], v[3]);
                return nn;
            };
            if (chk("attn_out", E->d_block_out, 2048, false) > 0 || l == 11) {
                chk("mixed_in", E->d_mixed, 2048, true);
                chk("qkvz", E->d_qkvz, 9216, false);
                chk("qsa_q", E->d_qsa_q, 4096, false);
                chk("qsa_gate", E->d_qsa_gate, 4096, false);
                chk("attn_f16", E->d_attn_f16, 4096, true);
                chk("kv_k_p", E->d_kv_k[L.qsa_idx >= 0 ? L.qsa_idx : 0], 512, true);
                chk("kv_v_p", E->d_kv_v[L.qsa_idx >= 0 ? L.qsa_idx : 0], 512, true);
            }
        }
        if (l == 3) copy_f32(E->d_block_out, out_l3_aout, 2048);

        {
            void* a_cn[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.mhc_norm, &E->d_xn, &u1};
            E->launch(E->fn_hc_cn, 4, 256, a_cn);
            void* a_dn[] = {&L.mhc_dw, &L.mhc_ds, &E->d_xn, &E->d_hc_down, &E->d_inj, &E->d_hc_tmp, &E->d_hc_cnt, &nt33};
            E->launch(E->fn_hc_down, 264, 256, a_dn);
            void* a_up[] = {&L.mhc_uw, &L.mhc_us, &E->d_hc_down, &E->d_xn, &E->d_mixed};
            E->launch(E->fn_hc_up, 256, 256, a_up);
        }
        {
            void* a_rg[] = {&L.router_w, &L.sh_gate_w, &E->d_mixed, &E->d_router_logits, &E->d_sh_gate};
            E->launch(E->fn_router_gemv, 257, 128, a_rg);
            void* a_rt[] = {&E->d_router_logits, &E->d_topk_ids, &E->d_topk_w};
            E->launch(E->fn_router_topk, 1, 256, a_rt);
        }
        if (l == 0) {
            CU_CHECK(cuStreamSynchronize(E->stream));
            CU_CHECK(cuMemcpyDtoH(out_l0_topk, E->d_topk_ids, 32));
        }
        {
            void* a_w13[] = {&L.w13_w, &L.w13_s, &L.w13_s2g, &L.w13_s2u, &L.sh_gu_w, &L.sh_gu_s,
                             &E->d_mixed, &E->d_topk_ids, &E->d_moe_inter, &E->d_sh_inter};
            E->launch(E->fn_moe_w13, 288, 256, a_w13);
            void* a_w2[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &L.sh_d_w, &L.sh_d_s,
                            &E->d_moe_inter, &E->d_sh_inter, &E->d_topk_ids, &E->d_topk_w, &E->d_sh_gate, &E->d_block_out};
            E->launch(E->fn_moe_w2, 256, 256, a_w2);
        }
        if (l == 0) copy_f32(E->d_block_out, out_l0_mout, 2048);
        {
            std::vector<float> tmp(2048);
            copy_f32(E->d_block_out, tmp.data(), 2048);
            int nn = 0; float mx = 0;
            for (float v : tmp) { if (std::isnan(v) || std::isinf(v)) nn++; else if (fabsf(v) > mx) mx = fabsf(v); }
            if (nn > 0 || l == 19 || l == 39) fprintf(stderr, "[DBG] L%d mlp_out: nan_inf=%d max=%.3f\n", l, nn, mx);
            if (nn > 0) {
                copy_f32(E->d_x4, tmp.data(), 2048);
                int nx = 0; float mxx = 0;
                for (float v : tmp) { if (std::isnan(v) || std::isinf(v)) nx++; else if (fabsf(v) > mxx) mxx = fabsf(v); }
                fprintf(stderr, "[DBG] L%d x4[0]: nan_inf=%d max=%.3f\n", l, nx, mxx);
                break;
            }
        }
    }
    {
        void* a_cn[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &E->d_fhc_norm, &E->d_xn, &u1};
        E->launch(E->fn_hc_cn, 4, 256, a_cn);
        void* a_dn[] = {&E->d_fhc_dw, &E->d_fhc_ds, &E->d_xn, &E->d_hc_down, &E->d_inj, &E->d_hc_tmp, &E->d_hc_cnt, &nt32};
        E->launch(E->fn_hc_down, 256, 256, a_dn);
        void* a_up[] = {&E->d_fhc_uw, &E->d_fhc_us, &E->d_hc_down, &E->d_xn, &E->d_mixed};
        E->launch(E->fn_hc_up, 256, 256, a_up);
    }
    copy_f16_to_f32(E->d_mixed, out_h_final, 2048);
    {
        void* a_pr[] = {&E->d_mixed, &E->d_lm_sumx, &E->d_lm_hnorm, &E->d_lm_bestkey, &E->d_lm_surv_cnt};
        E->launch(E->fn_lm_prep, 1, 256, a_pr);
        void* a_sc[] = {&E->d_lm_hi4, &E->d_lm_s, &E->d_mixed, &E->d_lm_sumx, &E->d_lm_approx, &E->d_lm_bestkey, &nt_lm};
        E->launch(E->fn_lm_screen, 328, 256, a_sc);
        void* a_tau[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->d_mixed, &E->d_lm_bestkey, &E->d_lm_tau};
        E->launch(E->fn_lm_tau, 1, 32, a_tau);
        void* a_s82[] = {&E->d_lm_approx, &E->d_lm_rl2, &E->d_lm_hnorm, &E->d_lm_tau, &E->d_lm_surv_ids, &E->d_lm_surv_cnt, &n_lm};
        E->launch(E->fn_lm_scan82, 82, 256, a_s82);
        void* a_ex[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->d_mixed, &E->d_lm_tau, &E->d_lm_surv_ids, &E->d_lm_surv_cnt, &E->d_tok};
        E->launch(E->fn_lm_exact, 1, 256, a_ex);
    }
    CU_CHECK(cuStreamSynchronize(E->stream));
    int32_t tok = 0, sc = 0;
    uint64_t bk = 0;
    int32_t tau2[2] = {0, 0};
    CU_CHECK(cuMemcpyDtoH(&tok, E->d_tok, 4));
    CU_CHECK(cuMemcpyDtoH(&sc, E->d_lm_surv_cnt, 4));
    CU_CHECK(cuMemcpyDtoH(&bk, E->d_lm_bestkey, 8));
    CU_CHECK(cuMemcpyDtoH(tau2, E->d_lm_tau, 8));
    out_meta[0] = tok;
    out_meta[1] = sc;
    out_meta[2] = (int32_t)(bk & 0xffffffffULL);
    out_meta[3] = tau2[0];
}


void q4_find_first_nan(Qwen4Engine* E, const int32_t* prompt_ids, int prompt_len) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    q4_reset(E);
    auto has_nan = [&](CUdeviceptr p, int n, bool f16) -> int {
        CU_CHECK(cuStreamSynchronize(E->stream));
        int nn = 0;
        if (f16) {
            std::vector<uint16_t> v(n);
            CU_CHECK(cuMemcpyDtoH(v.data(), p, n * 2));
            for (auto x : v) if (((x >> 10) & 31) == 31) nn++;
        } else {
            std::vector<float> v(n);
            CU_CHECK(cuMemcpyDtoH(v.data(), p, n * 4));
            for (float x : v) if (std::isnan(x) || std::isinf(x)) nn++;
        }
        return nn;
    };
    uint32_t u1 = 1, nt33 = 33, nt_qkvz = 1536, nt_out = 256, nt_qsa_qkv = 1152, nt_ple = 1280;
    for (int t = 0; t < prompt_len; ++t) {
        int32_t tid = prompt_ids[t];
        CU_CHECK(cuMemcpyHtoDAsync(E->d_tok, &tid, 4, E->stream));
        { void* a[] = {&E->d_embed_w, &E->d_embed_s, &E->d_embed_s2, &E->d_tok, &E->d_x4}; E->launch(E->fn_embed, 1, 256, a); }
        for (int l = 0; l < 40; ++l) {
            LayerPtrs& L = E->layers[l];
            if (l == 1) {
                void* a_cb[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.ahc_norm, &E->d_xn, &u1}; E->launch(E->fn_hc_cn, 4, 256, a_cb);
                void* a_pl[] = {&E->d_ple_ptrs, &E->d_tok, &E->d_ple_hist, &E->d_ple_mult, &E->d_ple_sizes, &E->d_ple_offs, &E->ple_scale, &E->eos_id, &E->d_ple_emb}; E->launch(E->fn_ple_lookup, 16, 128, a_pl);
                void* a_pkv[] = {&E->d_ple_kv_w, &E->d_ple_kv_s, &E->d_ple_emb, &E->d_qkvz, &nt_ple}; E->launch(E->fn_w8_2048_sk2, 320, 256, a_pkv);
                void* a_pg[] = {&E->d_x4, &E->d_qkvz, &E->d_ple_nk, &E->d_ple_nq, &E->d_ple_nc, &E->d_ple_conv1d, &E->d_ple_conv_st, &E->d_tok, &E->d_ple_hist}; E->launch(E->fn_ple_gate_conv, 4, 256, a_pg);
            }
            uint32_t dc = (l == 0 || l == 1) ? 0u : 1u;
            {
                void* a_cn[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.ahc_norm, &E->d_xn, &dc}; E->launch(E->fn_hc_cn, 4, 256, a_cn);
                void* a_dn[] = {&L.ahc_dw, &L.ahc_ds, &E->d_xn, &E->d_hc_down, &E->d_inj, &E->d_hc_tmp, &E->d_hc_cnt, &nt33}; E->launch(E->fn_hc_down, 264, 256, a_dn);
                void* a_up[] = {&L.ahc_uw, &L.ahc_us, &E->d_hc_down, &E->d_xn, &E->d_mixed}; E->launch(E->fn_hc_up, 256, 256, a_up);
            }
            if (int nn = has_nan(E->d_mixed, 2048, true)) {
                fprintf(stderr, "FIRST NAN: tok=%d (id=%d) L%d attn_hc mixed=%d xn=%d hcd=%d inj=%d x4=%d\n",
                    t, tid, l, nn, has_nan(E->d_xn,8192,true), has_nan(E->d_hc_down,256,true), has_nan(E->d_inj,4,false), has_nan(E->d_x4,8192,false));
                return;
            }
            if (L.is_gdn) {
                void* a_qkvz[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &E->d_mixed, &E->d_qkvz, &nt_qkvz}; E->launch(E->fn_w4_2048_sk2, 384, 256, a_qkvz);
                CUdeviceptr gconv = E->d_gdn_conv[L.gdn_idx], gstate = E->d_gdn_state[L.gdn_idx];
                void* a_pre[] = {&E->d_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &E->d_qkvz, &L.gdn_conv1d, &gconv, &E->d_gdn_q, &E->d_gdn_k, &E->d_gdn_v, &E->d_gdn_dec, &E->d_gdn_bet}; E->launch(E->fn_gdn_pre, 96, 128, a_pre);
                void* a_rec[] = {&gstate, &E->d_gdn_q, &E->d_gdn_k, &E->d_gdn_v, &E->d_gdn_dec, &E->d_gdn_bet, &E->d_gdn_core_o}; E->launch(E->fn_gdn_recur_f32, 256, 128, a_rec);
                CUdeviceptr d_z = E->d_qkvz + 8192 * 4;
                void* a_gn[] = {&E->d_gdn_core_o, &d_z, &L.gdn_norm, &E->d_attn_f16}; E->launch(E->fn_gdn_gnorm, 32, 128, a_gn);
                void* a_out[] = {&L.gdn_out_w, &L.gdn_out_s, &E->d_attn_f16, &E->d_block_out, &nt_out}; E->launch(E->fn_w4_4096_sk8, 256, 256, a_out);
            } else {
                void* a_qkv[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &E->d_mixed, &E->d_qkvz, &nt_qsa_qkv}; E->launch(E->fn_w8_2048_sk2, 288, 256, a_qkv);
                CUdeviceptr kc = E->d_kv_k[L.qsa_idx], vc = E->d_kv_v[L.qsa_idx];
                void* a_qp[] = {&E->d_qkvz, &L.qsa_qn, &L.qsa_kn, &E->d_cos, &E->d_sin, &E->d_pos, &E->d_qsa_q, &E->d_qsa_gate, &kc, &vc}; E->launch(E->fn_qsa_pre, 20, 256, a_qp);
                void* a_qa[] = {&E->d_qsa_q, &E->d_qsa_gate, &kc, &vc, &E->d_pos, &E->d_attn_f16}; E->launch(E->fn_qsa_attn, 16, 256, a_qa);
                void* a_qo[] = {&L.qsa_o_w, &L.qsa_o_s, &E->d_attn_f16, &E->d_block_out, &nt_out}; E->launch(E->fn_w8_4096_sk8, 256, 256, a_qo);
            }
            if (int nn = has_nan(E->d_block_out, 2048, false)) {
                fprintf(stderr, "FIRST NAN: tok=%d (id=%d) L%d %s attn_out=%d attn_f16=%d qkvz=%d\n",
                    t, tid, l, L.is_gdn?"GDN":"QSA", nn, has_nan(E->d_attn_f16,4096,true), has_nan(E->d_qkvz,9216,false));
                return;
            }
            {
                void* a_cn[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.mhc_norm, &E->d_xn, &u1}; E->launch(E->fn_hc_cn, 4, 256, a_cn);
                void* a_dn[] = {&L.mhc_dw, &L.mhc_ds, &E->d_xn, &E->d_hc_down, &E->d_inj, &E->d_hc_tmp, &E->d_hc_cnt, &nt33}; E->launch(E->fn_hc_down, 264, 256, a_dn);
                void* a_up[] = {&L.mhc_uw, &L.mhc_us, &E->d_hc_down, &E->d_xn, &E->d_mixed}; E->launch(E->fn_hc_up, 256, 256, a_up);
            }
            if (int nn = has_nan(E->d_mixed, 2048, true)) {
                fprintf(stderr, "FIRST NAN: tok=%d (id=%d) L%d mlp_hc mixed=%d xn=%d hcd=%d inj=%d\n",
                    t, tid, l, nn, has_nan(E->d_xn,8192,true), has_nan(E->d_hc_down,256,true), has_nan(E->d_inj,4,false));
                return;
            }
            {
                void* a_rg[] = {&L.router_w, &L.sh_gate_w, &E->d_mixed, &E->d_router_logits, &E->d_sh_gate}; E->launch(E->fn_router_gemv, 257, 128, a_rg);
                void* a_rt[] = {&E->d_router_logits, &E->d_topk_ids, &E->d_topk_w}; E->launch(E->fn_router_topk, 1, 256, a_rt);
                void* a_w13[] = {&L.w13_w, &L.w13_s, &L.w13_s2g, &L.w13_s2u, &L.sh_gu_w, &L.sh_gu_s, &E->d_mixed, &E->d_topk_ids, &E->d_moe_inter, &E->d_sh_inter}; E->launch(E->fn_moe_w13, 288, 256, a_w13);
                void* a_w2[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &L.sh_d_w, &L.sh_d_s, &E->d_moe_inter, &E->d_sh_inter, &E->d_topk_ids, &E->d_topk_w, &E->d_sh_gate, &E->d_block_out}; E->launch(E->fn_moe_w2, 256, 256, a_w2);
            }
            if (int nn = has_nan(E->d_block_out, 2048, false)) {
                fprintf(stderr, "FIRST NAN: tok=%d (id=%d) L%d moe_out=%d moe_inter=%d sh_inter=%d\n",
                    t, tid, l, nn, has_nan(E->d_moe_inter,4096,true), has_nan(E->d_sh_inter,512,true));
                return;
            }
        }
        { void* a_ip[] = {&E->d_pos}; E->launch(E->fn_inc_pos, 1, 1, a_ip); }
    }
    fprintf(stderr, "NO NAN IN ALL %d TOKENS x 40 LAYERS!\n", prompt_len);
}


// Profile 1 decode step broken down by operator category across all 40 layers!
void q4_profile_step(Qwen4Engine* E, int iters, float* out_ms_16) {
    CU_CHECK(cuCtxSetCurrent(E->ctx));
    // 0:embed, 1:ple, 2:hc_cn, 3:hc_down, 4:hc_up, 5:gdn_qkvz, 6:gdn_pre, 7:gdn_recur,
    // 8:gdn_gnorm, 9:gdn_out, 10:qsa_qkv, 11:qsa_pre_attn, 12:qsa_out, 13:router,
    // 14:moe_w13, 15:moe_w2, 16:lm_screen, 17:lm_rescore, 18:total_graph
    double acc[19] = {0};
    CUevent ev0, ev1;
    CU_CHECK(cuEventCreate(&ev0, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventCreate(&ev1, CU_EVENT_DEFAULT));
    auto timed = [&](int idx, auto&& fn) {
        CU_CHECK(cuEventRecord(ev0, E->stream));
        fn();
        CU_CHECK(cuEventRecord(ev1, E->stream));
        CU_CHECK(cuEventSynchronize(ev1));
        float dt = 0; CU_CHECK(cuEventElapsedTime(&dt, ev0, ev1));
        acc[idx] += dt;
    };
    uint32_t u1 = 1, nt33 = 33, nt32 = 32, nt_qkvz = 1536, nt_out = 256, nt_qsa_qkv = 1152, nt_ple = 1280;
    uint32_t nt_lm = 31040, n_lm = 248320;
    for (int it = 0; it < iters; ++it) {
        timed(0, [&](){ void* a[] = {&E->d_embed_w, &E->d_embed_s, &E->d_embed_s2, &E->d_tok, &E->d_x4}; E->launch(E->fn_embed, 1, 256, a); });
        for (int l = 0; l < 40; ++l) {
            LayerPtrs& L = E->layers[l];
            if (l == 1) {
                timed(1, [&](){
                    void* a_cb[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.ahc_norm, &E->d_xn, &u1}; E->launch(E->fn_hc_cn, 4, 256, a_cb);
                    void* a_pl[] = {&E->d_ple_ptrs, &E->d_tok, &E->d_ple_hist, &E->d_ple_mult, &E->d_ple_sizes, &E->d_ple_offs, &E->ple_scale, &E->eos_id, &E->d_ple_emb}; E->launch(E->fn_ple_lookup, 16, 128, a_pl);
                    void* a_pkv[] = {&E->d_ple_kv_w, &E->d_ple_kv_s, &E->d_ple_emb, &E->d_qkvz, &nt_ple}; E->launch(E->fn_w8_2048_sk2, 320, 256, a_pkv);
                    void* a_pg[] = {&E->d_x4, &E->d_qkvz, &E->d_ple_nk, &E->d_ple_nq, &E->d_ple_nc, &E->d_ple_conv1d, &E->d_ple_conv_st, &E->d_tok, &E->d_ple_hist}; E->launch(E->fn_ple_gate_conv, 4, 256, a_pg);
                });
            }
            uint32_t dc = (l == 0 || l == 1) ? 0u : 1u;
            timed(2, [&](){ void* a[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.ahc_norm, &E->d_xn, &dc}; E->launch(E->fn_hc_cn, 4, 256, a); });
            timed(3, [&](){ void* a[] = {&L.ahc_dw, &L.ahc_ds, &E->d_xn, &E->d_hc_down, &E->d_inj, &E->d_hc_tmp, &E->d_hc_cnt, &nt33}; E->launch(E->fn_hc_down, 264, 256, a); });
            timed(4, [&](){ void* a[] = {&L.ahc_uw, &L.ahc_us, &E->d_hc_down, &E->d_xn, &E->d_mixed}; E->launch(E->fn_hc_up, 256, 256, a); });
            if (L.is_gdn) {
                timed(5, [&](){ void* a[] = {&L.gdn_qkvz_w, &L.gdn_qkvz_s, &E->d_mixed, &E->d_qkvz, &nt_qkvz}; E->launch(E->fn_w4_2048_sk2, 384, 256, a); });
                CUdeviceptr gconv = E->d_gdn_conv[L.gdn_idx], gstate = E->d_gdn_state[L.gdn_idx];
                timed(6, [&](){ void* a[] = {&E->d_mixed, &L.gdn_ab_w, &L.gdn_A_log, &L.gdn_dt_bias, &E->d_qkvz, &L.gdn_conv1d, &gconv, &E->d_gdn_q, &E->d_gdn_k, &E->d_gdn_v, &E->d_gdn_dec, &E->d_gdn_bet}; E->launch(E->fn_gdn_pre, 96, 128, a); });
                timed(7, [&](){ void* a[] = {&gstate, &E->d_gdn_q, &E->d_gdn_k, &E->d_gdn_v, &E->d_gdn_dec, &E->d_gdn_bet, &E->d_gdn_core_o}; E->launch(E->use_bf16_gdn_state ? E->fn_gdn_recur_bf16 : E->fn_gdn_recur_f32, 256, 128, a); });
                CUdeviceptr d_z = E->d_qkvz + 8192 * 4;
                timed(8, [&](){ void* a[] = {&E->d_gdn_core_o, &d_z, &L.gdn_norm, &E->d_attn_f16}; E->launch(E->fn_gdn_gnorm, 32, 128, a); });
                timed(9, [&](){ void* a[] = {&L.gdn_out_w, &L.gdn_out_s, &E->d_attn_f16, &E->d_block_out, &nt_out}; E->launch(E->fn_w4_4096_sk8, 256, 256, a); });
            } else {
                timed(10, [&](){ void* a[] = {&L.qsa_qkv_w, &L.qsa_qkv_s, &E->d_mixed, &E->d_qkvz, &nt_qsa_qkv}; E->launch(E->fn_w8_2048_sk2, 288, 256, a); });
                CUdeviceptr kc = E->d_kv_k[L.qsa_idx], vc = E->d_kv_v[L.qsa_idx];
                timed(11, [&](){
                    void* a_qp[] = {&E->d_qkvz, &L.qsa_qn, &L.qsa_kn, &E->d_cos, &E->d_sin, &E->d_pos, &E->d_qsa_q, &E->d_qsa_gate, &kc, &vc}; E->launch(E->fn_qsa_pre, 20, 256, a_qp);
                    void* a_qa[] = {&E->d_qsa_q, &E->d_qsa_gate, &kc, &vc, &E->d_pos, &E->d_attn_f16}; E->launch(E->fn_qsa_attn, 16, 256, a_qa);
                });
                timed(12, [&](){ void* a[] = {&L.qsa_o_w, &L.qsa_o_s, &E->d_attn_f16, &E->d_block_out, &nt_out}; E->launch(E->fn_w8_4096_sk8, 256, 256, a); });
            }
            timed(2, [&](){ void* a[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &L.mhc_norm, &E->d_xn, &u1}; E->launch(E->fn_hc_cn, 4, 256, a); });
            timed(3, [&](){ void* a[] = {&L.mhc_dw, &L.mhc_ds, &E->d_xn, &E->d_hc_down, &E->d_inj, &E->d_hc_tmp, &E->d_hc_cnt, &nt33}; E->launch(E->fn_hc_down, 264, 256, a); });
            timed(4, [&](){ void* a[] = {&L.mhc_uw, &L.mhc_us, &E->d_hc_down, &E->d_xn, &E->d_mixed}; E->launch(E->fn_hc_up, 256, 256, a); });
            timed(13, [&](){
                void* a_rg[] = {&L.router_w, &L.sh_gate_w, &E->d_mixed, &E->d_router_logits, &E->d_sh_gate}; E->launch(E->fn_router_gemv, 257, 128, a_rg);
                void* a_rt[] = {&E->d_router_logits, &E->d_topk_ids, &E->d_topk_w}; E->launch(E->fn_router_topk, 1, 256, a_rt);
            });
            timed(14, [&](){ void* a[] = {&L.w13_w, &L.w13_s, &L.w13_s2g, &L.w13_s2u, &L.sh_gu_w, &L.sh_gu_s, &E->d_mixed, &E->d_topk_ids, &E->d_moe_inter, &E->d_sh_inter}; E->launch(E->fn_moe_w13, 288, 256, a); });
            timed(15, [&](){ void* a[] = {&L.w2_w, &L.w2_s, &L.w2_s2, &L.sh_d_w, &L.sh_d_s, &E->d_moe_inter, &E->d_sh_inter, &E->d_topk_ids, &E->d_topk_w, &E->d_sh_gate, &E->d_block_out}; E->launch(E->fn_moe_w2, 256, 256, a); });
        }
        timed(2, [&](){ void* a[] = {&E->d_x4, &E->d_block_out, &E->d_inj, &E->d_fhc_norm, &E->d_xn, &u1}; E->launch(E->fn_hc_cn, 4, 256, a); });
        timed(3, [&](){ void* a[] = {&E->d_fhc_dw, &E->d_fhc_ds, &E->d_xn, &E->d_hc_down, &E->d_inj, &E->d_hc_tmp, &E->d_hc_cnt, &nt32}; E->launch(E->fn_hc_down, 256, 256, a); });
        timed(4, [&](){ void* a[] = {&E->d_fhc_uw, &E->d_fhc_us, &E->d_hc_down, &E->d_xn, &E->d_mixed}; E->launch(E->fn_hc_up, 256, 256, a); });
        timed(16, [&](){
            void* a_pr[] = {&E->d_mixed, &E->d_lm_sumx, &E->d_lm_hnorm, &E->d_lm_bestkey, &E->d_lm_surv_cnt}; E->launch(E->fn_lm_prep, 1, 256, a_pr);
            void* a_sc[] = {&E->d_lm_hi4, &E->d_lm_s, &E->d_mixed, &E->d_lm_sumx, &E->d_lm_approx, &E->d_lm_bestkey, &nt_lm}; E->launch(E->fn_lm_screen, 328, 256, a_sc);
        });
        timed(17, [&](){
            void* a_tau[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->d_mixed, &E->d_lm_bestkey, &E->d_lm_tau}; E->launch(E->fn_lm_tau, 1, 32, a_tau);
            void* a_s82[] = {&E->d_lm_approx, &E->d_lm_rl2, &E->d_lm_hnorm, &E->d_lm_tau, &E->d_lm_surv_ids, &E->d_lm_surv_cnt, &n_lm}; E->launch(E->fn_lm_scan82, 82, 256, a_s82);
            void* a_ex[] = {&E->d_lm_hi4, &E->d_lm_lo4, &E->d_lm_s, &E->d_mixed, &E->d_lm_tau, &E->d_lm_surv_ids, &E->d_lm_surv_cnt, &E->d_tok}; E->launch(E->fn_lm_exact, 1, 256, a_ex);
        });
    }
    // Also time 64 back-to-back CUDA Graph steps for true end-to-end!
    CU_CHECK(cuEventRecord(ev0, E->stream));
    for (int i = 0; i < 64; ++i) CU_CHECK(cuGraphLaunch(E->graph_exec, E->stream));
    CU_CHECK(cuEventRecord(ev1, E->stream));
    CU_CHECK(cuEventSynchronize(ev1));
    float gms = 0; CU_CHECK(cuEventElapsedTime(&gms, ev0, ev1));
    for (int i = 0; i < 18; ++i) out_ms_16[i] = (float)(acc[i] / iters);
    out_ms_16[18] = gms / 64.0f;
    cuEventDestroy(ev0); cuEventDestroy(ev1);
}

void q4_destroy(Qwen4Engine* E) {
    if (!E) return;
    cuCtxSetCurrent(E->ctx);
    if (E->graph_exec) cuGraphExecDestroy(E->graph_exec);
    if (E->graph) cuGraphDestroy(E->graph);
    if (E->d_state_arena) cuMemFree(E->d_state_arena);
    if (E->d_ple_ptrs) cuMemFree(E->d_ple_ptrs);
    if (E->h_ple) cuMemFreeHost(E->h_ple);
    if (E->d_arena) cuMemFree(E->d_arena);
    if (E->mod_core) cuModuleUnload(E->mod_core);
    if (E->mod_ops) cuModuleUnload(E->mod_ops);
    if (E->stream) cuStreamDestroy(E->stream);
    delete E;
}

} // extern "C"
