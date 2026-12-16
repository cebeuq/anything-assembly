/*
 * anything-assembly (aasm-vit) v1 — Whole-Model Vision Transformer DINOv2-ViT-B/14 (86.6M params)
 * 100% Pure SM86 PTX (mma.sync.m16n8k16 + cp.async + FlashAttention-2) + CUDA Driver API Graph.
 *
 * ZERO PyTorch! ZERO CUDA C++! ZERO cuBLAS! ZERO cuDNN! ZERO Triton! ZERO PCIe!
 * Links ONLY against -lcuda -lm. Runs 100% on ONE RTX 3060!
 */
#include <cuda.h>
#include <math.h>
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

typedef struct {
    char magic[8];
    uint32_t u32[16];
    uint64_t u64[14];
} VitHeader;

typedef struct {
    uint32_t meta[4];
    uint64_t offs[30];
} BlockDesc;

static void *read_file(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)sz);
    if (!buf) { fprintf(stderr, "OOM %s\n", path); exit(1); }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { perror("fread"); exit(1); }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static void compare_ref(const char *label, const float *got, const float *ref, int n_real, int hidden) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0, sum_abs = 0.0;
    size_t count = (size_t)n_real * (size_t)hidden;
    for (size_t i = 0; i < count; i++) {
        double a = (double)got[i], b = (double)ref[i];
        dot += a * b; na += a * a; nb += b * b;
        double d = fabs(a - b);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    printf("  Verify vs %-10s: cos_sim=%.6f | mean_abs=%.5f | max_abs=%.5f\n",
           label, cos_sim, sum_abs / (double)count, max_abs);
}

int main(int argc, char **argv) {
    const char *weights_path = "/work/dinov2_vitb14_reg4.aasmvit1";
    const char *cubin_path = "/work/aasm_dinov2.cubin";
    const char *ref_dir = "/work/dinov2_ref";
    int gpu_id = 0, batch = 1, warmup = 15, runs = 50, per_op = 0, max_layers = 12, use_graph = 1;
    uint32_t bn_tile = 64;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights_path = argv[++i];
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc) cubin_path = argv[++i];
        else if (!strcmp(argv[i], "--ref-dir") && i + 1 < argc) ref_dir = argv[++i];
        else if (!strcmp(argv[i], "--gpu") && i + 1 < argc) gpu_id = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--runs") && i + 1 < argc) runs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) max_layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bn") && i + 1 < argc) bn_tile = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-graph")) use_graph = 0;
        else if (!strcmp(argv[i], "--per-op")) per_op = 1;
    }

    CU_CHECK(cuInit(0));
    CUdevice dev;
    CU_CHECK(cuDeviceGet(&dev, gpu_id));
    char dev_name[128] = {0};
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    CUcontext ctx;
    CU_CHECK(cuCtxCreate(&ctx, 0, dev));

    size_t w_sz = 0;
    uint8_t *w_host = (uint8_t *)read_file(weights_path, &w_sz);
    VitHeader hdr;
    memcpy(&hdr, w_host, sizeof(hdr));
    if (memcmp(hdr.magic, "AASMV001", 8) != 0) { fprintf(stderr, "Bad magic\n"); return 1; }
    uint32_t num_layers = hdr.u32[1];
    if (max_layers > 0 && (uint32_t)max_layers < num_layers) num_layers = (uint32_t)max_layers;
    uint32_t hidden = hdr.u32[2];
    uint32_t n_real = hdr.u32[10];
    uint32_t n_pad = hdr.u32[11];
    uint32_t k_pad = hdr.u32[13];
    BlockDesc descs[12];
    memcpy(descs, w_host + hdr.u64[6], num_layers * sizeof(BlockDesc));

    CUdeviceptr d_w = 0;
    CU_CHECK(cuMemAlloc(&d_w, w_sz));
    CU_CHECK(cuMemcpyHtoD(d_w, w_host, w_sz));
    free(w_host);

    size_t c_sz = 0;
    void *c_buf = read_file(cubin_path, &c_sz);
    CUmodule mod;
    CU_CHECK(cuModuleLoadData(&mod, c_buf));
    free(c_buf);

    CUfunction fn_plain, fn_qkv, fn_fc1, fn_lsres, fn_fa, fn_ln, fn_prep;
    CU_CHECK(cuModuleGetFunction(&fn_plain, mod, "aasm_vit_gemm_plain"));
    CU_CHECK(cuModuleGetFunction(&fn_qkv,   mod, "aasm_vit_gemm_qkv"));
    CU_CHECK(cuModuleGetFunction(&fn_fc1,   mod, "aasm_vit_gemm_fc1_gelu"));
    CU_CHECK(cuModuleGetFunction(&fn_lsres, mod, "aasm_vit_gemm_ls_res"));
    CU_CHECK(cuModuleGetFunction(&fn_fa,    mod, "aasm_vit_flash_attn_f16"));
    CU_CHECK(cuModuleGetFunction(&fn_ln,    mod, "aasm_vit_layernorm_f16"));
    CU_CHECK(cuModuleGetFunction(&fn_prep,  mod, "aasm_vit_prepend_pos"));

    /* Allocate activations for batch B */
    uint32_t M_tot = (uint32_t)batch * n_pad;
    CUdeviceptr d_patches, d_patch_out, d_x_res, d_x_norm, d_qkv, d_attn_out, d_mlp, d_out_f32;
    CU_CHECK(cuMemAlloc(&d_patches,   (size_t)M_tot * k_pad * 2));
    CU_CHECK(cuMemAlloc(&d_patch_out, (size_t)M_tot * hidden * 2));
    CU_CHECK(cuMemAlloc(&d_x_res,     (size_t)M_tot * hidden * 2));
    CU_CHECK(cuMemAlloc(&d_x_norm,    (size_t)M_tot * hidden * 2));
    CU_CHECK(cuMemAlloc(&d_qkv,       (size_t)M_tot * 2304 * 2));
    CU_CHECK(cuMemAlloc(&d_attn_out,  (size_t)M_tot * hidden * 2));
    CU_CHECK(cuMemAlloc(&d_mlp,       (size_t)M_tot * 3072 * 2));
    CU_CHECK(cuMemAlloc(&d_out_f32,   (size_t)M_tot * hidden * 4));
    CU_CHECK(cuMemsetD8(d_patches, 0, (size_t)M_tot * k_pad * 2));

    char path_buf[512];
    snprintf(path_buf, sizeof(path_buf), "%s/patches_1369x608.f16", ref_dir);
    size_t p_sz = 0;
    void *p_host = read_file(path_buf, &p_sz);
    for (int b = 0; b < batch; b++) {
        CU_CHECK(cuMemcpyHtoD(d_patches + (size_t)b * n_pad * k_pad * 2, p_host, p_sz));
    }
    free(p_host);
    CU_CHECK(cuCtxSynchronize()); /* Ensure default-stream HtoD/Memset finishes before non-blocking stream starts! */

    CUstream stream;
    CU_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

    /* Helper macro to enqueue entire DINOv2-ViT-B/14 forward pass onto `stream` */
    uint32_t N768 = 768, N2304 = 2304, N3072 = 3072, K608 = 608, K768 = 768, K3072 = 3072;
    uint32_t zero_u32 = 0, one_u32 = 1;
    uint32_t ln_grid = (M_tot + 7) / 8;

    #define ENQUEUE_MODEL(st) do { \
        CUdeviceptr _pw = d_w + hdr.u64[0], _pb = d_w + hdr.u64[1]; \
        void *a_pe[] = {&d_patches, &_pw, &_pb, &d_patch_out, &M_tot, &N768, &K608}; \
        CU_CHECK(cuLaunchKernel(fn_plain, N768/bn_tile, M_tot/128, 1, 256, 1, 1, 0, (st), a_pe, NULL)); \
        CUdeviceptr _cr = d_w + hdr.u64[2], _pos = d_w + hdr.u64[3]; \
        void *a_pp[] = {&d_patch_out, &_cr, &_pos, &d_x_res, &n_pad}; \
        CU_CHECK(cuLaunchKernel(fn_prep, n_pad, (unsigned)batch, 1, 256, 1, 1, 0, (st), a_pp, NULL)); \
        for (uint32_t _l = 0; _l < num_layers; _l++) { \
            CUdeviceptr n1w = d_w + descs[_l].offs[0], n1b = d_w + descs[_l].offs[1]; \
            CUdeviceptr qkvw = d_w + descs[_l].offs[2], qkvb = d_w + descs[_l].offs[3]; \
            CUdeviceptr pw2 = d_w + descs[_l].offs[4], pb2 = d_w + descs[_l].offs[5], ls1 = d_w + descs[_l].offs[6]; \
            CUdeviceptr n2w = d_w + descs[_l].offs[7], n2b = d_w + descs[_l].offs[8]; \
            CUdeviceptr f1w = d_w + descs[_l].offs[9], f1b = d_w + descs[_l].offs[10]; \
            CUdeviceptr f2w = d_w + descs[_l].offs[11], f2b = d_w + descs[_l].offs[12], ls2 = d_w + descs[_l].offs[13]; \
            void *a_ln1[] = {&d_x_res, &d_x_norm, &n1w, &n1b, &M_tot, &zero_u32}; \
            CU_CHECK(cuLaunchKernel(fn_ln, ln_grid, 1, 1, 256, 1, 1, 0, (st), a_ln1, NULL)); \
            void *a_qkv[] = {&d_x_norm, &qkvw, &qkvb, &d_qkv, &M_tot, &N2304, &K768, &n_pad}; \
            CU_CHECK(cuLaunchKernel(fn_qkv, N2304/bn_tile, M_tot/128, 1, 256, 1, 1, 0, (st), a_qkv, NULL)); \
            void *a_fa[] = {&d_qkv, &d_attn_out, &n_real, &n_pad}; \
            CU_CHECK(cuLaunchKernel(fn_fa, n_pad/64, 12, (unsigned)batch, 128, 1, 1, 0, (st), a_fa, NULL)); \
            void *a_op[] = {&d_attn_out, &pw2, &pb2, &d_x_res, &M_tot, &N768, &K768, &ls1}; \
            CU_CHECK(cuLaunchKernel(fn_lsres, N768/bn_tile, M_tot/128, 1, 256, 1, 1, 0, (st), a_op, NULL)); \
            void *a_ln2[] = {&d_x_res, &d_x_norm, &n2w, &n2b, &M_tot, &zero_u32}; \
            CU_CHECK(cuLaunchKernel(fn_ln, ln_grid, 1, 1, 256, 1, 1, 0, (st), a_ln2, NULL)); \
            void *a_f1[] = {&d_x_norm, &f1w, &f1b, &d_mlp, &M_tot, &N3072, &K768}; \
            CU_CHECK(cuLaunchKernel(fn_fc1, N3072/bn_tile, M_tot/128, 1, 256, 1, 1, 0, (st), a_f1, NULL)); \
            void *a_f2[] = {&d_mlp, &f2w, &f2b, &d_x_res, &M_tot, &N768, &K3072, &ls2}; \
            CU_CHECK(cuLaunchKernel(fn_lsres, N768/bn_tile, M_tot/128, 1, 256, 1, 1, 0, (st), a_f2, NULL)); \
        } \
        CUdeviceptr fnw = d_w + hdr.u64[4], fnb = d_w + hdr.u64[5]; \
        void *a_fn[] = {&d_x_res, &d_out_f32, &fnw, &fnb, &M_tot, &one_u32}; \
        CU_CHECK(cuLaunchKernel(fn_ln, ln_grid, 1, 1, 256, 1, 1, 0, (st), a_fn, NULL)); \
    } while (0)

    /* Run once directly + verify numerical accuracy against timm FP32 & FP16! */
    ENQUEUE_MODEL(stream);
    CU_CHECK(cuStreamSynchronize(stream));

    float *got = (float *)malloc((size_t)n_real * hidden * sizeof(float));
    CU_CHECK(cuMemcpyDtoH(got, d_out_f32, (size_t)n_real * hidden * sizeof(float)));

    printf("[aasm-vit] GPU %d: %s | DINOv2-ViT-B/14 (86.6M) | B=%d | 518x518 (N=%u, pad=%u) | cubin=%zu B\n",
           gpu_id, dev_name, batch, n_real, n_pad, c_sz);

    size_t r32_sz = 0, r16_sz = 0;
    snprintf(path_buf, sizeof(path_buf), "%s/ref_f32.bin", ref_dir);
    float *ref32 = (float *)read_file(path_buf, &r32_sz);
    snprintf(path_buf, sizeof(path_buf), "%s/ref_f16.bin", ref_dir);
    float *ref16 = (float *)read_file(path_buf, &r16_sz);
    compare_ref("timm FP32", got, ref32, (int)n_real, (int)hidden);
    compare_ref("timm FP16", got, ref16, (int)n_real, (int)hidden);
    free(got); free(ref32); free(ref16);

    /* Capture entire 12-layer forward pass into ONE CUDA Graph (zero host launch overhead!) */
    CUgraph graph;
    CUgraphExec graph_exec;
    CU_CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    ENQUEUE_MODEL(stream);
    CU_CHECK(cuStreamEndCapture(stream, &graph));
    CU_CHECK(cuGraphInstantiate(&graph_exec, graph, 0));

    for (int i = 0; i < warmup; i++) {
        if (use_graph) CU_CHECK(cuGraphLaunch(graph_exec, stream));
        else ENQUEUE_MODEL(stream);
    }
    CU_CHECK(cuStreamSynchronize(stream));

    CUevent ev0, ev1;
    CU_CHECK(cuEventCreate(&ev0, CU_EVENT_DEFAULT));
    CU_CHECK(cuEventCreate(&ev1, CU_EVENT_DEFAULT));
    double *ms_list = (double *)malloc((size_t)runs * sizeof(double));
    for (int i = 0; i < runs; i++) {
        CU_CHECK(cuEventRecord(ev0, stream));
        if (use_graph) CU_CHECK(cuGraphLaunch(graph_exec, stream));
        else ENQUEUE_MODEL(stream);
        CU_CHECK(cuEventRecord(ev1, stream));
        CU_CHECK(cuEventSynchronize(ev1));
        float dt = 0.0f;
        CU_CHECK(cuEventElapsedTime(&dt, ev0, ev1));
        ms_list[i] = (double)dt;
    }
    for (int i = 0; i < runs; i++)
        for (int j = i + 1; j < runs; j++)
            if (ms_list[j] < ms_list[i]) { double t = ms_list[i]; ms_list[i] = ms_list[j]; ms_list[j] = t; }

    double med_ms = ms_list[runs / 2];
    double img_s = (double)batch * 1000.0 / med_ms;
    /* Exact GFLOPs for DINOv2-ViT-B/14 518x518: patch(1.24) + 12*(qkv 4.86 + attn 5.80 + o 1.62 + fc1 6.48 + fc2 6.48) = 304.2 GFLOPs/img */
    double gflops_per_img = 304.2;
    double eff_tflops = (gflops_per_img * (double)batch) / med_ms; /* GFLOPs / ms == TFLOPS! */
    printf("  Median B=%d: %.3f ms/batch (%.3f ms/img) | %.2f img/s | %.2f TFLOPS (%s)\n",
           batch, med_ms, med_ms / (double)batch, img_s, eff_tflops, dev_name);

    if (per_op) {
        double t_pe = 0, t_ln = 0, t_qkv = 0, t_fa = 0, t_op = 0, t_f1 = 0, t_f2 = 0;
        float dt;
        #define TIME_OP(acc, call) do { \
            CU_CHECK(cuEventRecord(ev0, stream)); \
            call; \
            CU_CHECK(cuEventRecord(ev1, stream)); \
            CU_CHECK(cuEventSynchronize(ev1)); \
            CU_CHECK(cuEventElapsedTime(&dt, ev0, ev1)); \
            (acc) += (double)dt; \
        } while (0)
        CUdeviceptr _pw = d_w + hdr.u64[0], _pb = d_w + hdr.u64[1];
        void *a_pe[] = {&d_patches, &_pw, &_pb, &d_patch_out, &M_tot, &N768, &K608};
        TIME_OP(t_pe, CU_CHECK(cuLaunchKernel(fn_plain, N768/bn_tile, M_tot/128, 1, 256, 1, 1, 0, stream, a_pe, NULL)));
        for (uint32_t _l = 0; _l < num_layers; _l++) {
            CUdeviceptr n1w = d_w + descs[_l].offs[0], n1b = d_w + descs[_l].offs[1];
            CUdeviceptr qkvw = d_w + descs[_l].offs[2], qkvb = d_w + descs[_l].offs[3];
            CUdeviceptr pw2 = d_w + descs[_l].offs[4], pb2 = d_w + descs[_l].offs[5], ls1 = d_w + descs[_l].offs[6];
            CUdeviceptr n2w = d_w + descs[_l].offs[7], n2b = d_w + descs[_l].offs[8];
            CUdeviceptr f1w = d_w + descs[_l].offs[9], f1b = d_w + descs[_l].offs[10];
            CUdeviceptr f2w = d_w + descs[_l].offs[11], f2b = d_w + descs[_l].offs[12], ls2 = d_w + descs[_l].offs[13];
            void *a_ln1[] = {&d_x_res, &d_x_norm, &n1w, &n1b, &M_tot, &zero_u32};
            TIME_OP(t_ln, CU_CHECK(cuLaunchKernel(fn_ln, ln_grid, 1, 1, 256, 1, 1, 0, stream, a_ln1, NULL)));
            void *a_qkv[] = {&d_x_norm, &qkvw, &qkvb, &d_qkv, &M_tot, &N2304, &K768, &n_pad};
            TIME_OP(t_qkv, CU_CHECK(cuLaunchKernel(fn_qkv, N2304/bn_tile, M_tot/128, 1, 256, 1, 1, 0, stream, a_qkv, NULL)));
            void *a_fa[] = {&d_qkv, &d_attn_out, &n_real, &n_pad};
            TIME_OP(t_fa, CU_CHECK(cuLaunchKernel(fn_fa, n_pad/64, 12, (unsigned)batch, 128, 1, 1, 0, stream, a_fa, NULL)));
            void *a_op[] = {&d_attn_out, &pw2, &pb2, &d_x_res, &M_tot, &N768, &K768, &ls1};
            TIME_OP(t_op, CU_CHECK(cuLaunchKernel(fn_lsres, N768/bn_tile, M_tot/128, 1, 256, 1, 1, 0, stream, a_op, NULL)));
            void *a_ln2[] = {&d_x_res, &d_x_norm, &n2w, &n2b, &M_tot, &zero_u32};
            TIME_OP(t_ln, CU_CHECK(cuLaunchKernel(fn_ln, ln_grid, 1, 1, 256, 1, 1, 0, stream, a_ln2, NULL)));
            void *a_f1[] = {&d_x_norm, &f1w, &f1b, &d_mlp, &M_tot, &N3072, &K768};
            TIME_OP(t_f1, CU_CHECK(cuLaunchKernel(fn_fc1, N3072/bn_tile, M_tot/128, 1, 256, 1, 1, 0, stream, a_f1, NULL)));
            void *a_f2[] = {&d_mlp, &f2w, &f2b, &d_x_res, &M_tot, &N768, &K3072, &ls2};
            TIME_OP(t_f2, CU_CHECK(cuLaunchKernel(fn_lsres, N768/bn_tile, M_tot/128, 1, 256, 1, 1, 0, stream, a_f2, NULL)));
        }
        printf("  Per-Op (12L): Patch=%.3fms | LN=%.3fms | QKV=%.3fms | FlashAttn2=%.3fms | O+LS+Res=%.3fms | FC1+GELU=%.3fms | FC2+LS+Res=%.3fms\n",
               t_pe, t_ln, t_qkv, t_fa, t_op, t_f1, t_f2);
    }

    free(ms_list);
    CU_CHECK(cuGraphExecDestroy(graph_exec));
    CU_CHECK(cuGraphDestroy(graph));
    CU_CHECK(cuEventDestroy(ev0));
    CU_CHECK(cuEventDestroy(ev1));
    CU_CHECK(cuStreamDestroy(stream));
    CU_CHECK(cuMemFree(d_w)); CU_CHECK(cuMemFree(d_patches)); CU_CHECK(cuMemFree(d_patch_out));
    CU_CHECK(cuMemFree(d_x_res)); CU_CHECK(cuMemFree(d_x_norm)); CU_CHECK(cuMemFree(d_qkv));
    CU_CHECK(cuMemFree(d_attn_out)); CU_CHECK(cuMemFree(d_mlp)); CU_CHECK(cuMemFree(d_out_f32));
    CU_CHECK(cuModuleUnload(mod));
    CU_CHECK(cuCtxDestroy(ctx));
    return 0;
}
