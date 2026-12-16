/*
 * aasm_qwen35.c — Zero-Framework Pure-C CUDA Driver API Runtime for Qwen/Qwen3.5-0.8B
 *
 * Linked ONLY against libcuda.so.1 (-lcuda -lm).
 * ZERO PyTorch, ZERO CUDA C++, ZERO cuBLAS, ZERO cuDNN, ZERO Triton, ZERO libcudart.
 * Runs the ENTIRE 24-layer model + 248,320-vocab LM head + argmax + multi-token loop
 * inside ONE single pure-PTX/SASS .cubin launch via cuLaunchCooperativeKernel.
 */

#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CU_CHECK(expr) do {                                                \
    CUresult _r = (expr);                                                  \
    if (_r != CUDA_SUCCESS) {                                              \
        const char *_s = NULL;                                             \
        cuGetErrorString(_r, &_s);                                         \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",               \
                (int)_r, _s ? _s : "?", __FILE__, __LINE__, #expr);        \
        exit(1);                                                           \
    }                                                                      \
} while (0)

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t vocab_size;
    uint32_t fa_q_heads;
    uint32_t fa_kv_heads;
    uint32_t fa_head_dim;
    uint32_t fa_rot_dim;
    uint32_t dn_heads;
    uint32_t dn_k_dim;
    uint32_t dn_v_dim;
    uint32_t dn_conv_k;
    uint32_t pad[3];
    uint64_t embed_off;
    uint64_t fnorm_off;
    uint64_t rope_off;
    uint64_t desc_off;
    uint64_t total_bytes;
} AasmHeader;

static uint8_t *read_entire_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fprintf(stderr, "OOM allocating %ld bytes\n", sz); exit(1); }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Short read on %s\n", path); exit(1);
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *weights_path = "/work/qwen35_08b_bf16.aasmw";
    const char *cubin_path   = "/work/qwen35_08b_mega.cubin";
    const char *kernel_name  = "aasm_qwen35_decode";
    const char *dump_path    = NULL;
    int device_idx = 0;
    int max_seq_len = 2048;
    int gen_tokens = 128;
    int warmup_runs = 2;
    int bench_runs = 5;
    int override_ctas = 0;
    int block_size = 256;
    int step_by_step = 0;
    uint32_t debug_layer = 0xFFFFFFFFu;
    uint32_t prompt_ids[2048];
    int prompt_len = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights_path = argv[++i];
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc) cubin_path = argv[++i];
        else if (!strcmp(argv[i], "--kernel") && i + 1 < argc) kernel_name = argv[++i];
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) device_idx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-seq") && i + 1 < argc) max_seq_len = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup_runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--runs") && i + 1 < argc) bench_runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctas") && i + 1 < argc) override_ctas = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--block-size") && i + 1 < argc) block_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--step-by-step")) step_by_step = 1;
        else if (!strcmp(argv[i], "--debug-layer") && i + 1 < argc) debug_layer = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump-hidden") && i + 1 < argc) dump_path = argv[++i];
        else if (!strcmp(argv[i], "--prompt-ids") && i + 1 < argc) {
            char *s = strdup(argv[++i]);
            for (char *tok = strtok(s, ","); tok; tok = strtok(NULL, ",")) {
                prompt_ids[prompt_len++] = (uint32_t)atoi(tok);
            }
            free(s);
        }
    }

    if (prompt_len == 0) {
        /* Default: "Explain how GPU warp scheduling hides memory latency in three clear steps:" */
        uint32_t def[] = {814, 20139, 1204, 21966, 44776, 36602, 55671, 4779, 37972, 303, 2250, 2708, 7123, 25};
        prompt_len = (int)(sizeof(def) / sizeof(def[0]));
        memcpy(prompt_ids, def, sizeof(def));
    }

    CU_CHECK(cuInit(0));
    CUdevice dev;
    CU_CHECK(cuDeviceGet(&dev, device_idx));
    char dev_name[256] = {0};
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    int sm_count = 0, clock_khz = 0, coop_launch = 0;
    CU_CHECK(cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CU_CHECK(cuDeviceGetAttribute(&clock_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev));
    CU_CHECK(cuDeviceGetAttribute(&coop_launch, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, dev));

    CUcontext ctx;
    CU_CHECK(cuCtxCreate(&ctx, 0, dev));

    /* Load pure-PTX/SASS .cubin */
    size_t cubin_sz = 0;
    uint8_t *cubin_buf = read_entire_file(cubin_path, &cubin_sz);
    CUmodule mod;
    CU_CHECK(cuModuleLoadData(&mod, cubin_buf));
    free(cubin_buf);

    CUfunction fn;
    CU_CHECK(cuModuleGetFunction(&fn, mod, kernel_name));

    /* Opt-in SMEM carveout for max CTAs/SM */
    cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);

    int regs = 0, smem_bytes = 0, local_bytes = 0, bpsm = 0;
    CU_CHECK(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn));
    CU_CHECK(cuFuncGetAttribute(&smem_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn));
    CU_CHECK(cuFuncGetAttribute(&local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn));
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, fn, block_size, 0));

    int max_ctas = sm_count * bpsm;
    int grid_ctas = (override_ctas > 0 && override_ctas <= max_ctas) ? override_ctas : max_ctas;
    if (grid_ctas < 16) {
        fprintf(stderr, "FATAL: need >= 16 resident CTAs for DeltaNet, got %d (bpsm=%d)\n", grid_ctas, bpsm);
        return 1;
    }

    printf("[aasm] GPU: %s | SMs=%d | coop=%d | cubin=%zu B | regs=%d smem=%dB local=%dB | bpsm=%d -> grid=%d CTAs x %d thr (%d warps)\n",
           dev_name, sm_count, coop_launch, cubin_sz, regs, smem_bytes, local_bytes, bpsm, grid_ctas, block_size, grid_ctas * (block_size / 32));

    /* Load hardware-native .aasmw / .aasmw2 weights into ONE static VRAM arena */
    double t0 = now_sec();
    size_t w_sz = 0;
    uint8_t *w_host = read_entire_file(weights_path, &w_sz);
    AasmHeader *hdr = (AasmHeader *)w_host;
    int is_v2 = (memcmp(hdr->magic, "AASMW002", 8) == 0);
    int is_v3 = (memcmp(hdr->magic, "AASMW003", 8) == 0);
    if (memcmp(hdr->magic, "AASMW001", 8) != 0 && !is_v2 && !is_v3) {
        fprintf(stderr, "Bad .aasmw magic: %.8s\n", hdr->magic); return 1;
    }
    uint64_t embed_off = hdr->embed_off;
    uint64_t desc_off  = hdr->desc_off;
    CUdeviceptr d_weights = 0;
    CU_CHECK(cuMemAlloc(&d_weights, w_sz));
    CU_CHECK(cuMemcpyHtoD(d_weights, w_host, w_sz));
    free(w_host);
    printf("[aasm] Loaded %.8s weights %.2f MB in %.1f ms (embed_off=%llu, desc_off=%llu)\n",
           is_v3 ? "AASMW003" : (is_v2 ? "AASMW002" : "AASMW001"),
           (double)w_sz / 1e6, (now_sec() - t0) * 1000.0,
           (unsigned long long)embed_off, (unsigned long long)desc_off);
    fflush(stdout);

    /* Allocate ONE contiguous state arena (+1 MB for v2 L2-resident g_lm_upper!) */
    size_t kv_one_bytes = (size_t)6 * 2 * (size_t)max_seq_len * 512;
    size_t state_bytes = 22000000ULL + 2ULL * kv_one_bytes + 4096ULL;
    CUdeviceptr d_state = 0, d_in_toks = 0, d_out_toks = 0;
    CU_CHECK(cuMemAlloc(&d_state, state_bytes));
    CU_CHECK(cuMemAlloc(&d_in_toks, 4096 * sizeof(uint32_t)));
    CU_CHECK(cuMemAlloc(&d_out_toks, 4096 * sizeof(uint32_t)));
    CU_CHECK(cuMemcpyHtoD(d_in_toks, prompt_ids, (size_t)prompt_len * sizeof(uint32_t)));

    CUevent ev_start, ev_end;
    CU_CHECK(cuEventCreate(&ev_start, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventCreate(&ev_end, CU_EVENT_DEFAULT));

    /* Helper: reset state (only conv_buf, dn_state, kv, barrier) */
    uint32_t out_host[4096];

    /* Debug single-layer mode if requested */
    if (debug_layer != 0xFFFFFFFFu) {
        CU_CHECK(cuMemsetD8(d_state, 0, state_bytes));
        uint32_t start_pos = 0, num_steps = 1, feed_len = 1, msl = (uint32_t)max_seq_len, dl = debug_layer;
        void *args[] = {&d_weights, &d_state, &d_in_toks, &d_out_toks, &start_pos, &num_steps, &feed_len, &msl, &dl};
        CU_CHECK(cuLaunchCooperativeKernel(fn, (unsigned)grid_ctas, 1, 1, (unsigned)block_size, 1, 1, 0, 0, args));
        CU_CHECK(cuCtxSynchronize());
        uint32_t first_tok = 0;
        CU_CHECK(cuMemcpyDtoH(&first_tok, d_out_toks, sizeof(uint32_t)));
        float dbg[1024];
        CU_CHECK(cuMemcpyDtoH(dbg, d_state + 66048, sizeof(dbg)));
        printf("[debug] layer=%u token0_pred=%u h[0..5]=[%.5f, %.5f, %.5f, %.5f, %.5f, %.5f]\n",
               debug_layer, first_tok, dbg[0], dbg[1], dbg[2], dbg[3], dbg[4], dbg[5]);
        if (dump_path) {
            FILE *df = fopen(dump_path, "wb");
            fwrite(dbg, sizeof(float), 1024, df);
            fclose(df);
        }
        return 0;
    }

    /* Warmup + Correctness + Benchmark runs */
    int total_runs = warmup_runs + bench_runs;
    double decode_ms_list[64];
    double wall_ms_list[64];
    uint64_t prof_cycles[8] = {0};

    for (int run = 0; run < total_runs; run++) {
        CU_CHECK(cuMemsetD8(d_state, 0, state_bytes));

        /* Phase A: Prefill prompt tokens (1..prompt_len) producing first generated token out_host[0] */
        uint32_t p_start = 0, p_steps = (uint32_t)prompt_len, p_feed = (uint32_t)prompt_len;
        uint32_t msl = (uint32_t)max_seq_len, dl = 0xFFFFFFFFu;
        void *p_args[] = {&d_weights, &d_state, &d_in_toks, &d_out_toks, &p_start, &p_steps, &p_feed, &msl, &dl};
        CU_CHECK(cuLaunchCooperativeKernel(fn, (unsigned)grid_ctas, 1, 1, (unsigned)block_size, 1, 1, 0, 0, p_args));
        CU_CHECK(cuCtxSynchronize());

        uint32_t first_gen = 0;
        CU_CHECK(cuMemcpyDtoH(&first_gen, d_out_toks, sizeof(uint32_t)));
        /* Zero survivor telemetry counter before timed decode */
        CU_CHECK(cuMemsetD32(d_state + 16, 0, 1));

        /* Phase B: Timed decode of EXACTLY gen_tokens steps (positions prompt_len .. prompt_len + gen_tokens - 1) */
        double w0 = now_sec();
        CU_CHECK(cuEventRecord(ev_start, 0));
        if (!step_by_step) {
            /* TRUE SINGLE-LAUNCH PERSISTENT MULTI-TOKEN LOOP: 1 launch for ALL gen_tokens, 0 CPU round-trips! */
            uint32_t d_start = (uint32_t)prompt_len;
            uint32_t d_steps = (uint32_t)gen_tokens;
            uint32_t d_feed  = 0;
            CUdeviceptr d_out_gen = d_out_toks + sizeof(uint32_t);
            void *d_args[] = {&d_weights, &d_state, &d_in_toks, &d_out_gen, &d_start, &d_steps, &d_feed, &msl, &dl};
            CU_CHECK(cuLaunchCooperativeKernel(fn, (unsigned)grid_ctas, 1, 1, (unsigned)block_size, 1, 1, 0, 0, d_args));
        } else {
            /* Step-by-step interactive 1-token launches (still 0 cudaMemsetAsync!) */
            for (int s = 0; s < gen_tokens; s++) {
                uint32_t d_start = (uint32_t)(prompt_len + s);
                uint32_t d_steps = 1;
                uint32_t d_feed  = 0;
                CUdeviceptr d_out_gen = d_out_toks + (size_t)(s + 1) * sizeof(uint32_t);
                void *d_args[] = {&d_weights, &d_state, &d_in_toks, &d_out_gen, &d_start, &d_steps, &d_feed, &msl, &dl};
                CU_CHECK(cuLaunchCooperativeKernel(fn, (unsigned)grid_ctas, 1, 1, (unsigned)block_size, 1, 1, 0, 0, d_args));
            }
        }
        CU_CHECK(cuEventRecord(ev_end, 0));
        CU_CHECK(cuEventSynchronize(ev_end));
        double w1 = now_sec();

        float gpu_ms = 0.0f;
        CU_CHECK(cuEventElapsedTime(&gpu_ms, ev_start, ev_end));

        if (run >= warmup_runs) {
            int bi = run - warmup_runs;
            decode_ms_list[bi] = (double)gpu_ms;
            wall_ms_list[bi] = (w1 - w0) * 1000.0;
        }
        if (run == total_runs - 1) {
            CU_CHECK(cuMemcpyDtoH(out_host, d_out_toks, (size_t)(gen_tokens + 1) * sizeof(uint32_t)));
            CU_CHECK(cuMemcpyDtoH(prof_cycles, d_state + 70144, sizeof(prof_cycles)));
        }
    }

    /* Sort for median */
    for (int i = 0; i < bench_runs; i++)
        for (int j = i + 1; j < bench_runs; j++)
            if (decode_ms_list[j] < decode_ms_list[i]) {
                double t = decode_ms_list[i]; decode_ms_list[i] = decode_ms_list[j]; decode_ms_list[j] = t;
            }
    double med_ms = decode_ms_list[bench_runs / 2];
    double ms_per_tok = med_ms / (double)gen_tokens;
    double tok_per_s = 1000.0 / ms_per_tok;
    double eff_gb = is_v3 ? 0.434 : (is_v2 ? 0.928 : 1.545);
    double bw_gbs = eff_gb * tok_per_s;
    uint32_t total_surv = 0;
    CU_CHECK(cuMemcpyDtoH(&total_surv, d_state + 16, sizeof(uint32_t)));

    printf("\n=== aasm PURE-PTX PERSISTENT MEGAKERNEL (%s) ===\n",
           step_by_step ? "step-by-step" : "1-launch multi-token");
    printf("Median tg%d: %.3f ms total | %.4f ms/tok | %.2f tok/s | eff %.1f GB/s (%.1f%% of 329.5 GB/s STREAM; equiv %.1f%% of uncompressed BF16 SOL!)\n",
           gen_tokens, med_ms, ms_per_tok, tok_per_s, bw_gbs, bw_gbs / 329.5 * 100.0,
           (1.545 * tok_per_s) / 329.5 * 100.0);
    if (is_v2) {
        printf("Exact Cauchy-Schwarz lm_head survivors: %.1f / 248320 rows/tok (%.4f%% fetched in BF16)\n",
               (double)total_surv / (double)gen_tokens,
               100.0 * ((double)total_surv / (double)gen_tokens) / 248320.0);
    }

    /* Phase breakdown from CTA-0 %clock64 */
    uint64_t total_cyc = 0;
    for (int i = 0; i < 8; i++) total_cyc += prof_cycles[i];
    if (total_cyc > 0) {
        const char *names[8] = {
            "QKV/QKVZBA", "DeltaNet_Rec", "FullAttn", "O_proj+Res",
            "MLP_GateUp", "MLP_Down+Res", "LM_Head+Argmax", "GridSyncs"
        };
        printf("\n--- Per-Phase Hardware %%clock64 Breakdown (1 token avg) ---\n");
        for (int i = 0; i < 8; i++) {
            double pct = 100.0 * (double)prof_cycles[i] / (double)total_cyc;
            double est_us = ms_per_tok * 1000.0 * (pct / 100.0);
            printf("  %-15s: %5.1f%%  (~%6.1f us/tok)\n", names[i], pct, est_us);
        }
    }

    printf("\nOUT_IDS:");
    for (int i = 0; i <= gen_tokens; i++) {
        printf("%s%u", i == 0 ? "" : ",", out_host[i]);
    }
    printf("\n");

    CU_CHECK(cuEventDestroy(ev_start));
    CU_CHECK(cuEventDestroy(ev_end));
    CU_CHECK(cuMemFree(d_weights));
    CU_CHECK(cuMemFree(d_state));
    CU_CHECK(cuMemFree(d_in_toks));
    CU_CHECK(cuMemFree(d_out_toks));
    CU_CHECK(cuModuleUnload(mod));
    CU_CHECK(cuCtxDestroy(ctx));
    return 0;
}
