/*
 * anything-assembly (aasm) v6 — ZERO-NCCL 2-GPU FEDERATION (TP=2) + FUSED NATIVE-MTP
 *
 * Launches ONE persistent raw-PTX megakernel on EACH of 2 GPUs sharing a single
 * 128 KB PCIe zero-copy pinned-host mailbox (CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE).
 *
 * ZERO NCCL! ZERO PyTorch! ZERO CUDA C++! ZERO cuBLAS! ZERO cuDNN! ZERO libcudart!
 * ZERO CPU round-trips during the entire multi-token speculative generation!
 * Links ONLY against -lcuda -lm.
 */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

typedef struct {
    int gpu_id;
    CUdevice dev;
    CUcontext ctx;
    CUstream stream;
    CUmodule mod;
    CUfunction fn;
    CUdeviceptr d_weights;
    CUdeviceptr d_state;
    CUdeviceptr d_mailbox;
    CUdeviceptr d_in_toks;
    CUdeviceptr d_out_toks;
    CUevent ev_start, ev_end;
    int grid_ctas;
    char name[128];
} RankCtx;

int main(int argc, char **argv) {
    const char *w0_path = NULL, *w1_path = NULL, *cubin_path = NULL;
    const char *tokens_csv = "814,20139,1204,21966,44776,36602,55671,4779,37972,303,2250,2708,7123,25";
    int gpu0 = 1, gpu1 = 2;
    int gen_tokens = 128, max_seq = 512, grid_ctas = 28;
    int warmup_runs = 1, bench_runs = 5;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--w0") && i + 1 < argc) w0_path = argv[++i];
        else if (!strcmp(argv[i], "--w1") && i + 1 < argc) w1_path = argv[++i];
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc) cubin_path = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens_csv = argv[++i];
        else if (!strcmp(argv[i], "--gpu0") && i + 1 < argc) gpu0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gpu1") && i + 1 < argc) gpu1 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-seq") && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctas") && i + 1 < argc) grid_ctas = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup_runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--runs") && i + 1 < argc) bench_runs = atoi(argv[++i]);
    }
    if (!w0_path || !w1_path || !cubin_path) {
        fprintf(stderr, "Usage: %s --w0 <r0.aasmw> --w1 <r1.aasmw> --cubin <tp2_mtp.cubin> [--gpu0 1 --gpu1 2]\n", argv[0]);
        return 1;
    }

    uint32_t prompt_toks[1024];
    int prompt_len = 0;
    char *csv_dup = strdup(tokens_csv);
    for (char *tok = strtok(csv_dup, ","); tok && prompt_len < 1024; tok = strtok(NULL, ","))
        prompt_toks[prompt_len++] = (uint32_t)strtoul(tok, NULL, 10);
    free(csv_dup);
    if (max_seq < prompt_len + gen_tokens + 16) max_seq = prompt_len + gen_tokens + 64;

    CU_CHECK(cuInit(0));
    size_t c_sz = 0;
    void *c_buf = read_entire_file(cubin_path, &c_sz);

    /* Allocate 128 KB zero-copy pinned-host mailbox mapped into BOTH GPUs (ZERO NCCL!)
     * Layout:
     *   [0 .. 65535]:     4 ping-pong AllReduce slots x 16 KB (rank0 +0..8191, rank1 +8192..16383)
     *   [65536 .. 65663]: rank0 flag (+0), rank1 flag (+64)
     *   [65792 .. 66303]: 4 ping-pong Argmax slots x 128 B (rank0 +0..63, rank1 +64..127)
     */
    const size_t mb_bytes = 131072;
    void *h_mailbox = NULL;
    size_t state_bytes = 12397056 + (size_t)(2 * 6 + 2 * 2) * (size_t)max_seq * 512 + 4096;

    RankCtx rk[2];
    const char *wpaths[2] = {w0_path, w1_path};
    int gpus[2] = {gpu0, gpu1};

    for (int r = 0; r < 2; r++) {
        rk[r].gpu_id = gpus[r];
        CU_CHECK(cuDeviceGet(&rk[r].dev, gpus[r]));
        CU_CHECK(cuDeviceGetName(rk[r].name, sizeof(rk[r].name), rk[r].dev));
        int sm_count = 0;
        CU_CHECK(cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, rk[r].dev));
        CU_CHECK(cuCtxCreate(&rk[r].ctx, CU_CTX_MAP_HOST, rk[r].dev));
        CU_CHECK(cuStreamCreate(&rk[r].stream, CU_STREAM_NON_BLOCKING));

        if (r == 0) {
            CU_CHECK(cuMemHostAlloc(&h_mailbox, mb_bytes, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE));
            memset(h_mailbox, 0, mb_bytes);
        }
        CU_CHECK(cuMemHostGetDevicePointer(&rk[r].d_mailbox, h_mailbox, 0));

        size_t w_sz = 0;
        uint8_t *w_host = (uint8_t *)read_entire_file(wpaths[r], &w_sz);
        if (w_sz < 256 || memcmp(w_host, "AASMWTP2", 8) != 0) {
            fprintf(stderr, "Error: %s is not AASMWTP2\n", wpaths[r]);
            return 1;
        }
        CU_CHECK(cuMemAlloc(&rk[r].d_weights, w_sz));
        CU_CHECK(cuMemcpyHtoD(rk[r].d_weights, w_host, w_sz));
        free(w_host);

        CU_CHECK(cuModuleLoadData(&rk[r].mod, c_buf));
        CU_CHECK(cuModuleGetFunction(&rk[r].fn, rk[r].mod, "aasm_qwen35_tp2_spec_decode"));
        int max_act = 0;
        CU_CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_act, rk[r].fn, 512, 0));
        rk[r].grid_ctas = (grid_ctas <= sm_count * max_act) ? grid_ctas : (sm_count * max_act);

        CU_CHECK(cuMemAlloc(&rk[r].d_state, state_bytes));
        CU_CHECK(cuMemAlloc(&rk[r].d_in_toks, (size_t)prompt_len * sizeof(uint32_t)));
        CU_CHECK(cuMemAlloc(&rk[r].d_out_toks, (size_t)(gen_tokens + 16) * sizeof(uint32_t)));
        CU_CHECK(cuMemcpyHtoD(rk[r].d_in_toks, prompt_toks, (size_t)prompt_len * sizeof(uint32_t)));
        CU_CHECK(cuEventCreate(&rk[r].ev_start, CU_EVENT_DEFAULT));
        CU_CHECK(cuEventCreate(&rk[r].ev_end, CU_EVENT_DEFAULT));
        printf("[aasm-v6] Rank %d -> GPU %d (%s, %d SMs) | cubin=%zu B | grid=%d CTAs x 512 thr | mailbox=%p\n",
               r, gpus[r], rk[r].name, sm_count, c_sz, rk[r].grid_ctas, (void *)(uintptr_t)rk[r].d_mailbox);
    }
    free(c_buf);

    double decode_ms_list[64];
    uint32_t out_host0[2048], out_host1[2048];
    uint64_t prof_cycles[8] = {0};
    uint32_t emitted_cnt = 0, spec_steps = 0;

    int total_runs = warmup_runs + bench_runs;
    for (int run = 0; run < total_runs; run++) {
        memset(h_mailbox, 0, mb_bytes);
        for (int r = 0; r < 2; r++) {
            CU_CHECK(cuCtxSetCurrent(rk[r].ctx));
            CU_CHECK(cuMemsetD8(rk[r].d_state, 0, state_bytes));
            CU_CHECK(cuMemsetD8(rk[r].d_out_toks, 0, (size_t)(gen_tokens + 16) * sizeof(uint32_t)));
            CU_CHECK(cuCtxSynchronize());
        }

        uint32_t r0 = 0, r1 = 1;
        uint32_t plen = (uint32_t)prompt_len, gtok = (uint32_t)gen_tokens, msl = (uint32_t)max_seq;
        uint32_t mode0 = 0, mode1 = 1;

        /* Phase A: Sharded TP=2 Prefill + Replicated MTP KV warm simultaneously on BOTH GPUs */
        void *pf_args0[] = {&rk[0].d_weights, &rk[0].d_state, &rk[0].d_mailbox, &rk[0].d_in_toks, &rk[0].d_out_toks, &r0, &plen, &gtok, &msl, &mode0};
        void *pf_args1[] = {&rk[1].d_weights, &rk[1].d_state, &rk[1].d_mailbox, &rk[1].d_in_toks, &rk[1].d_out_toks, &r1, &plen, &gtok, &msl, &mode0};
        CU_CHECK(cuCtxSetCurrent(rk[0].ctx));
        CU_CHECK(cuLaunchCooperativeKernel(rk[0].fn, (unsigned)rk[0].grid_ctas, 1, 1, 512, 1, 1, 0, rk[0].stream, pf_args0));
        CU_CHECK(cuCtxSetCurrent(rk[1].ctx));
        CU_CHECK(cuLaunchCooperativeKernel(rk[1].fn, (unsigned)rk[1].grid_ctas, 1, 1, 512, 1, 1, 0, rk[1].stream, pf_args1));
        for (int r = 0; r < 2; r++) {
            CU_CHECK(cuCtxSetCurrent(rk[r].ctx));
            CU_CHECK(cuStreamSynchronize(rk[r].stream));
        }

        /* Phase B: 1-launch ZERO-NCCL 2-GPU Federated Native-MTP Speculative Decode! */
        void *d_args0[] = {&rk[0].d_weights, &rk[0].d_state, &rk[0].d_mailbox, &rk[0].d_in_toks, &rk[0].d_out_toks, &r0, &plen, &gtok, &msl, &mode1};
        void *d_args1[] = {&rk[1].d_weights, &rk[1].d_state, &rk[1].d_mailbox, &rk[1].d_in_toks, &rk[1].d_out_toks, &r1, &plen, &gtok, &msl, &mode1};

        CU_CHECK(cuCtxSetCurrent(rk[0].ctx));
        CU_CHECK(cuEventRecord(rk[0].ev_start, rk[0].stream));
        CU_CHECK(cuLaunchCooperativeKernel(rk[0].fn, (unsigned)rk[0].grid_ctas, 1, 1, 512, 1, 1, 0, rk[0].stream, d_args0));
        CU_CHECK(cuEventRecord(rk[0].ev_end, rk[0].stream));

        CU_CHECK(cuCtxSetCurrent(rk[1].ctx));
        CU_CHECK(cuEventRecord(rk[1].ev_start, rk[1].stream));
        CU_CHECK(cuLaunchCooperativeKernel(rk[1].fn, (unsigned)rk[1].grid_ctas, 1, 1, 512, 1, 1, 0, rk[1].stream, d_args1));
        CU_CHECK(cuEventRecord(rk[1].ev_end, rk[1].stream));

        float ms0 = 0.0f, ms1 = 0.0f;
        CU_CHECK(cuCtxSetCurrent(rk[0].ctx));
        CU_CHECK(cuEventSynchronize(rk[0].ev_end));
        CU_CHECK(cuEventElapsedTime(&ms0, rk[0].ev_start, rk[0].ev_end));
        CU_CHECK(cuCtxSetCurrent(rk[1].ctx));
        CU_CHECK(cuEventSynchronize(rk[1].ev_end));
        CU_CHECK(cuEventElapsedTime(&ms1, rk[1].ev_start, rk[1].ev_end));
        float gpu_ms = (ms0 > ms1) ? ms0 : ms1;

        if (run >= warmup_runs) decode_ms_list[run - warmup_runs] = (double)gpu_ms;
        if (run == total_runs - 1) {
            CU_CHECK(cuCtxSetCurrent(rk[0].ctx));
            CU_CHECK(cuMemcpyDtoH(out_host0, rk[0].d_out_toks, (size_t)(gen_tokens + 1) * sizeof(uint32_t)));
            CU_CHECK(cuMemcpyDtoH(&emitted_cnt, rk[0].d_state + 12, sizeof(uint32_t)));
            CU_CHECK(cuMemcpyDtoH(&spec_steps, rk[0].d_state + 16, sizeof(uint32_t)));
            CU_CHECK(cuMemcpyDtoH(prof_cycles, rk[0].d_state + 250112, sizeof(prof_cycles)));
            CU_CHECK(cuCtxSetCurrent(rk[1].ctx));
            CU_CHECK(cuMemcpyDtoH(out_host1, rk[1].d_out_toks, (size_t)(gen_tokens + 1) * sizeof(uint32_t)));
        }
    }

    int rank_mismatch = 0;
    for (uint32_t i = 0; i <= emitted_cnt; i++) {
        if (out_host0[i] != out_host1[i]) rank_mismatch++;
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

    printf("\n=== aasm v6 ZERO-NCCL 2-GPU FEDERATION (TP=2) + FUSED NATIVE-MTP (2x RTX 3060) ===\n");
    printf("Median tg%u: %.3f ms total | %.4f ms/tok | %.2f tok/s (%.2fx vs llama.cpp Q4_K_M 349.92 | %.2fx vs llama.cpp BF16 155.05!)\n",
           emitted_cnt, med_ms, ms_per_tok, tok_per_s, tok_per_s / 349.92, tok_per_s / 155.05);
    printf("Speculation: %u emitted in %u steps -> %.3f tok/step (%.4f ms/step) | rank0==rank1 mismatches: %d\n",
           emitted_cnt, spec_steps, avg_acc, ms_per_step, rank_mismatch);
    printf("Equiv uncompressed BF16 throughput: %.1f%% of 1-GPU BF16 SOL!\n",
           (1.545 * tok_per_s) / 329.5 * 100.0);

    uint64_t total_cyc = 0;
    for (int i = 0; i < 8; i++) total_cyc += prof_cycles[i];
    if (total_cyc > 0) {
        const char *names[8] = {
            "QKV/QKVZBA(1/2)", "MTP_Draft+Fill", "ZeroNCCL_PCIe_AR", "O_proj(1/2)",
            "MLP_GateUp(1/2)", "MLP_Down(1/2)", "LM_Head124K(1/2)", "Local_GridSyncs"
        };
        printf("\n--- Per-Phase Hardware %%clock64 Breakdown (Rank 0, per step & per emitted tok) ---\n");
        for (int i = 0; i < 8; i++) {
            double pct = 100.0 * (double)prof_cycles[i] / (double)total_cyc;
            printf("  %-17s: %5.1f%%  (~%6.1f us/step | ~%5.1f us/tok)\n",
                   names[i], pct, ms_per_step * 1000.0 * (pct / 100.0), ms_per_tok * 1000.0 * (pct / 100.0));
        }
    }

    printf("\nOUT_IDS:");
    for (uint32_t i = 0; i <= emitted_cnt; i++) printf("%s%u", i == 0 ? "" : ",", out_host0[i]);
    printf("\n");

    for (int r = 0; r < 2; r++) {
        CU_CHECK(cuCtxSetCurrent(rk[r].ctx));
        CU_CHECK(cuEventDestroy(rk[r].ev_start));
        CU_CHECK(cuEventDestroy(rk[r].ev_end));
        CU_CHECK(cuMemFree(rk[r].d_weights));
        CU_CHECK(cuMemFree(rk[r].d_state));
        CU_CHECK(cuMemFree(rk[r].d_in_toks));
        CU_CHECK(cuMemFree(rk[r].d_out_toks));
        CU_CHECK(cuModuleUnload(rk[r].mod));
        CU_CHECK(cuStreamDestroy(rk[r].stream));
    }
    CU_CHECK(cuCtxSetCurrent(rk[0].ctx));
    CU_CHECK(cuMemFreeHost(h_mailbox));
    for (int r = 0; r < 2; r++) CU_CHECK(cuCtxDestroy(rk[r].ctx));
    return 0;
}
