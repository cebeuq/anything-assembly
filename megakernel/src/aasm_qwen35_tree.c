/*
 * anything-assembly (aasm) v10 — Single-GPU Zero-PCIe SM86 Tensor Core (mma.sync.m16n8k16)
 * 16-Node Speculative Tree Persistent Megakernel (Qwen/Qwen3.5-0.8B).
 *
 * ZERO PyTorch! ZERO CUDA C++! ZERO cuBLAS! ZERO cuDNN! ZERO Triton! ZERO PCIe!
 * Links ONLY against -lcuda -lm. Runs 100% on ONE RTX 3060!
 */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CU_CHECK(expr)                                                               \
    do {                                                                             \
        CUresult _r = (expr);                                                        \
        if (_r != CUDA_SUCCESS) {                                                    \
            const char *_n = "?", *_s = "?";                                         \
            cuGetErrorName(_r, &_n);                                                 \
            cuGetErrorString(_r, &_s);                                               \
            fprintf(stderr, "CUDA Driver error %d (%s): %s at %s:%d\n",              \
                    (int)_r, _n, _s, __FILE__, __LINE__);                            \
            exit(1);                                                                 \
        }                                                                            \
    } while (0)

static void *read_entire_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)sz);
    if (!buf) { fprintf(stderr, "OOM reading %s\n", path); exit(1); }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { perror("fread"); exit(1); }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

int main(int argc, char **argv) {
    const char *weights_path = NULL;
    const char *cubin_path = NULL;
    const char *tokens_csv = "814,20139,1204,21966,44776,36602,55671,4779,37972,303,2250,2708,7123,25";
    int gpu_id = 0;
    int gen_tokens = 128;
    int max_seq = 512;
    int grid_ctas = 0; /* 0 = auto (match GPU SM count, capped at min(coop_cap, 256)) */
    int warmup_runs = 1;
    int bench_runs = 5;
    int dyn_smem = 86016; /* 84 KB dynamic SMEM (SM86/89/120 max 99 KB, SM90/100 max 227 KB) */

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights_path = argv[++i];
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc) cubin_path = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens_csv = argv[++i];
        else if (!strcmp(argv[i], "--gpu") && i + 1 < argc) gpu_id = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-seq") && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctas") && i + 1 < argc) grid_ctas = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup_runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--runs") && i + 1 < argc) bench_runs = atoi(argv[++i]);
    }
    if (!weights_path || !cubin_path) {
        fprintf(stderr, "Usage: %s --weights <.aasmw4> --cubin <.cubin> [--tokens csv] [--gen 128] [--gpu 2]\n", argv[0]);
        return 1;
    }

    uint32_t prompt_toks[1024];
    int prompt_len = 0;
    char *csv_dup = strdup(tokens_csv);
    for (char *tok = strtok(csv_dup, ","); tok && prompt_len < 1024; tok = strtok(NULL, ","))
        prompt_toks[prompt_len++] = (uint32_t)strtoul(tok, NULL, 10);
    free(csv_dup);
    if (max_seq < prompt_len + gen_tokens + 32) max_seq = prompt_len + gen_tokens + 64;

    CU_CHECK(cuInit(0));
    CUdevice dev;
    CU_CHECK(cuDeviceGet(&dev, gpu_id));
    char dev_name[128] = {0};
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    int sm_count = 0;
    CU_CHECK(cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CUcontext ctx;
    CU_CHECK(cuCtxCreate(&ctx, 0, dev));

    size_t w_sz = 0;
    uint8_t *w_host = (uint8_t *)read_entire_file(weights_path, &w_sz);
    if (w_sz < 256 || (memcmp(w_host, "AASMW004", 8) != 0 && memcmp(w_host, "AASMW008", 8) != 0)) {
        fprintf(stderr, "Error: %s is not AASMW004/AASMW008\n", weights_path);
        return 1;
    }
    CUdeviceptr d_weights = 0;
    CU_CHECK(cuMemAlloc(&d_weights, w_sz));
    CU_CHECK(cuMemcpyHtoD(d_weights, w_host, w_sz));
    free(w_host);

    size_t c_sz = 0;
    void *c_buf = read_entire_file(cubin_path, &c_sz);
    CUmodule mod;
    CU_CHECK(cuModuleLoadData(&mod, c_buf));
    free(c_buf);
    CUfunction fn;
    CU_CHECK(cuModuleGetFunction(&fn, mod, "aasm_qwen35_tree_decode"));
    CU_CHECK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dyn_smem));

    int max_active = 0;
    CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_active, fn, 512, (size_t)dyn_smem));
    int coop_cap = sm_count * max_active;
    if (grid_ctas <= 0) grid_ctas = sm_count;
    if (grid_ctas > coop_cap) grid_ctas = coop_cap;
    if (grid_ctas > 256) grid_ctas = 256;
    printf("[aasm-tree] GPU %d: %s (%d SMs) | cubin=%zu B | grid=%d CTAs x 512 thr | dyn_smem=%d B | prompt=%d gen=%d\n",
           gpu_id, dev_name, sm_count, c_sz, grid_ctas, dyn_smem, prompt_len, gen_tokens);

    /* State arena layout (matches gen_qwen35_w4_mma_tree_ptx.py & lossless 256-CTA layout):
     *   0 .. 40,108,031: fixed scratch + 256-CTA LM buffers + tree buffers + ping-pong g_dn_commit + conv + dn_state
     *   40,108,032+:     fa_k_cache[6][2][max_seq][256] bf16 + fa_v_cache + mtp_k_cache[2][max_seq][256] + mtp_v_cache
     */
    size_t kv_bytes = (size_t)2 * (6 + 1) * 2 * (size_t)max_seq * 512;
    size_t state_bytes = 40108032ULL + kv_bytes + 4096ULL;
    CUdeviceptr d_state = 0, d_in_toks = 0, d_out_toks = 0;
    CU_CHECK(cuMemAlloc(&d_state, state_bytes));
    CU_CHECK(cuMemAlloc(&d_in_toks, (size_t)prompt_len * sizeof(uint32_t)));
    CU_CHECK(cuMemAlloc(&d_out_toks, (size_t)(gen_tokens + 32) * sizeof(uint32_t)));
    CU_CHECK(cuMemcpyHtoD(d_in_toks, prompt_toks, (size_t)prompt_len * sizeof(uint32_t)));

    CUevent ev_start, ev_end;
    CU_CHECK(cuEventCreate(&ev_start, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventCreate(&ev_end, CU_EVENT_DEFAULT));

    double decode_ms_list[64] = {0};
    uint32_t out_host[2048];
    uint64_t prof_cycles[8] = {0};
    uint32_t emitted_cnt = 0, spec_steps = 0;

    int total_runs = warmup_runs + bench_runs;
    for (int run = 0; run < total_runs; run++) {
        CU_CHECK(cuMemsetD8(d_state, 0, state_bytes));
        CU_CHECK(cuMemsetD8(d_out_toks, 0, (size_t)(gen_tokens + 32) * sizeof(uint32_t)));

        uint32_t plen = (uint32_t)prompt_len;
        uint32_t gtok = (uint32_t)gen_tokens;
        uint32_t msl = (uint32_t)max_seq;
        uint32_t mode0 = 0, mode1 = 1;

        void *args0[] = {&d_weights, &d_state, &d_in_toks, &d_out_toks, &plen, &gtok, &msl, &mode0};
        CU_CHECK(cuLaunchCooperativeKernel(fn, (unsigned)grid_ctas, 1, 1, 512, 1, 1, (unsigned)dyn_smem, 0, args0));
        CU_CHECK(cuCtxSynchronize());

        CU_CHECK(cuEventRecord(ev_start, 0));
        void *args1[] = {&d_weights, &d_state, &d_in_toks, &d_out_toks, &plen, &gtok, &msl, &mode1};
        CU_CHECK(cuLaunchCooperativeKernel(fn, (unsigned)grid_ctas, 1, 1, 512, 1, 1, (unsigned)dyn_smem, 0, args1));
        CU_CHECK(cuEventRecord(ev_end, 0));
        CU_CHECK(cuEventSynchronize(ev_end));

        float gpu_ms = 0.0f;
        CU_CHECK(cuEventElapsedTime(&gpu_ms, ev_start, ev_end));

        if (run >= warmup_runs) decode_ms_list[run - warmup_runs] = (double)gpu_ms;
        if (run == total_runs - 1) {
            CU_CHECK(cuMemcpyDtoH(out_host, d_out_toks, (size_t)(gen_tokens + 1) * sizeof(uint32_t)));
            CU_CHECK(cuMemcpyDtoH(&emitted_cnt, d_state + 12, sizeof(uint32_t)));
            CU_CHECK(cuMemcpyDtoH(&spec_steps, d_state + 16, sizeof(uint32_t)));
            CU_CHECK(cuMemcpyDtoH(prof_cycles, d_state + 2048, sizeof(prof_cycles)));
        }
    }

    for (int i = 0; i < bench_runs; i++)
        for (int j = i + 1; j < bench_runs; j++)
            if (decode_ms_list[j] < decode_ms_list[i]) {
                double t = decode_ms_list[i]; decode_ms_list[i] = decode_ms_list[j]; decode_ms_list[j] = t;
            }

    double med_ms = decode_ms_list[bench_runs / 2];
    double ms_per_tok = med_ms / (double)emitted_cnt;
    double tok_per_s = 1000.0 / ms_per_tok;
    double avg_acc = (spec_steps > 0) ? ((double)emitted_cnt / (double)spec_steps) : 0.0;
    double ms_per_step = (spec_steps > 0) ? (med_ms / (double)spec_steps) : 0.0;

    printf("\n=== aasm MULTI-ARCH SINGLE-GPU TENSOR-CORE SPECULATIVE TREE (%s, %d SMs) ===\n", dev_name, sm_count);
    printf("Median tg%u: %.3f ms total | %.4f ms/tok | %.2f tok/s\n",
           emitted_cnt, med_ms, ms_per_tok, tok_per_s);
    printf("Speculation: %u emitted in %u steps -> %.3f tok/step (%.4f ms/step)\n",
           emitted_cnt, spec_steps, avg_acc, ms_per_step);

    uint64_t total_cyc = 0;
    for (int i = 0; i < 8; i++) total_cyc += prof_cycles[i];
    if (total_cyc > 0) {
        const char *names[8] = {
            "QKV/QKVZBA(MMA16)", "DeltaNet(Tree16)", "MTP_BeamDraft+KV", "O_proj(SplitK4)",
            "MLP_GateUp(MMA16)", "MLP_Down(SplitK4)", "LM_Head248K(MMA16)", "GridSyncs"
        };
        printf("\n--- Per-Phase Hardware %%clock64 Breakdown (per verify step & per emitted token) ---\n");
        for (int i = 0; i < 8; i++) {
            double pct = 100.0 * (double)prof_cycles[i] / (double)total_cyc;
            printf("  %-18s: %5.1f%%  (~%6.1f us/step | ~%5.1f us/tok)\n",
                   names[i], pct, ms_per_step * 1000.0 * (pct / 100.0), ms_per_tok * 1000.0 * (pct / 100.0));
        }
    }

    printf("\nOUT_IDS:");
    for (uint32_t i = 0; i <= emitted_cnt; i++) printf("%s%u", i == 0 ? "" : ",", out_host[i]);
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
