/*
 * aasm_run.c — Zero-dependency CUDA Driver API runner & trusted referee engine.
 * Uses the exact same driver table and execution code as libaasm.so.
 *
 * Subcommands:
 *   exec <spec.json> --images-dir DIR --fixtures-dir DIR --out-dir DIR
 *        [--persist-l2 buffer,offset,bytes,budget]
 *   probe <dev> <probes.cubin> [--soak-ms N]
 *   canary <dev> <probes.cubin>
 *   ipc-serve <dev> <n_bytes> <seed>
 *   run|eval <dev> <probes.cubin> <cubin> <entry> <mode:verify|bench>
 *        <gx> <gy> <gz> <bx> <by> <bz> <smem>
 *        <l2_flush:0|1> <use_graph:0|1> <warmup> <iters>
 *        <out_bytes> <out_path>
 *        [--in-file PATH | --in-ipc HEX:BYTES | --u32 VAL | --u64 VAL | --f32 VAL]...
 *   bench-ab <dev> <probes.cubin> <cubin_a> <entry_a> <gxa> <bxa>
 *        <cubin_b> <entry_b> <gxb> <bxb> <smem>
 *        <l2_flush:0|1> <groups> <iters_per_group> <out_bytes>
 *        [--in-file PATH | --in-ipc HEX:BYTES | --u32 VAL | --u64 VAL | --f32 VAL]...
 */

#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include "aasm_exec_internal.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/random.h>
#endif
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CANARY_BYTES 4096
#define MIN_L2_FLUSH_BYTES (24ULL * 1024ULL * 1024ULL)
#define MAX_L2_FLUSH_BYTES (512ULL * 1024ULL * 1024ULL)
#define MAX_ARGS 32

static const aasm_cuda *cuda;

static volatile sig_atomic_t g_stop = 0;
static void handle_sig(int s) { (void)s; g_stop = 1; }

static _Noreturn void die(const char *stage, const char *code, const char *detail);

static double now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) die("clock", NULL, strerror(errno));
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static const char *boolean(int b) { return b ? "true" : "false"; }

static void json_string(const char *s) {
    if (!s) { fputs("null", stdout); return; }
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') printf("\\%c", *p);
        else if (*p < 32 || *p >= 127) printf("\\u%04x", *p);
        else putchar(*p);
    }
    putchar('"');
}

static _Noreturn void die(const char *stage, const char *code, const char *detail) {
    fputs("{\"ok\":false,\"verdict\":\"ERROR\",\"stage\":", stdout);
    json_string(stage);
    fputs(",\"cuda_error\":", stdout);
    json_string(code);
    fputs(",\"detail\":", stdout);
    json_string(detail);
    puts(",\"canary_ok\":false,\"input_immutability_ok\":false,\"inputs_immutable\":false,"
         "\"deterministic\":false,\"trial_ms\":[],\"median_ms\":null,\"output_hashes\":{}}");
    exit(2);
}

static void engine_check(int rc, const char *stage) {
    if (rc) die(stage, aasm_cuda_error(), aasm_last_error_v1());
}

static _Noreturn void die_cu(CUresult r, const char *ctx) {
    const char *name = NULL, *desc = NULL;
    cuda->cuGetErrorName(r, &name);
    cuda->cuGetErrorString(r, &desc);
    die(ctx, name ? name : "UNKNOWN", desc ? desc : "CUDA call failed");
}

#define CU_CHECK(call, ctx) do { CUresult _r = (call); if (_r != CUDA_SUCCESS) die_cu(_r, ctx); } while (0)

static uint64_t compute_l2_flush_bytes(CUdevice dev) {
    int l2_bytes = 0;
    CU_CHECK(cuda->cuDeviceGetAttribute(&l2_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev), "cache_size");
    uint64_t fb = (l2_bytes > 0) ? ((uint64_t)l2_bytes * 4ULL) : MIN_L2_FLUSH_BYTES;
    if (fb < MIN_L2_FLUSH_BYTES) fb = MIN_L2_FLUSH_BYTES;
    if (fb > MAX_L2_FLUSH_BYTES) fb = MAX_L2_FLUSH_BYTES;
    if (l2_bytes <= 0 || fb <= (uint64_t)l2_bytes) die("cache_size", NULL, "cannot displace device L2");
    return (fb + 15ULL) & ~15ULL;
}

static void *allocate(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size);
    if (!p) die("host_alloc", NULL, "out of host memory");
    return p;
}

static uint8_t *read_fd(int fd, const char *name, size_t *out_len, size_t limit) {
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_size > limit || (uint64_t)st.st_size >= SIZE_MAX)
        die("read_file", NULL, name);
    size_t n = (size_t)st.st_size;
    uint8_t *buf = allocate(n + 1, 1);
    size_t pos = 0;
    while (pos < n) {
        ssize_t got = read(fd, buf + pos, n - pos);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) die("read_file", NULL, name);
        pos += (size_t)got;
    }
    close(fd);
    *out_len = n;
    return buf;
}

static uint8_t *read_file_all(const char *path, size_t *out_len) {
    return read_fd(open(path, O_RDONLY), path, out_len, SIZE_MAX);
}

static void dump_file(int dir, const char *name, const void *data, size_t bytes) {
    int fd = openat(dir, name, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd < 0) die("write_output", NULL, name);
    size_t pos = 0;
    while (pos < bytes) {
        ssize_t wrote = write(fd, (const uint8_t *)data + pos, bytes - pos);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) die("write_output", NULL, name);
        pos += (size_t)wrote;
    }
    if (close(fd)) die("write_output", NULL, name);
}

static uint64_t fnv1a64(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int hex_to_bytes(const char *hex, uint8_t *out, size_t expected_len) {
    if (strlen(hex) != expected_len * 2) return -1;
    for (size_t i = 0; i < expected_len; i++) {
        if (!isxdigit((unsigned char)hex[2 * i]) || !isxdigit((unsigned char)hex[2 * i + 1])) return -1;
        unsigned int v = 0;
        if (sscanf(hex + 2 * i, "%02x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    return 0;
}

static void bytes_to_hex(const uint8_t *in, size_t len, char *out) {
    for (size_t i = 0; i < len; i++) sprintf(out + 2 * i, "%02x", in[i]);
    out[len * 2] = '\0';
}

static CUcontext init_device(int dev_idx, CUdevice *out_dev) {
    engine_check(aasm_load_driver(&cuda, 1), "driver");
    CU_CHECK(cuda->cuInit(0), "cuInit");
    CU_CHECK(cuda->cuDeviceGet(out_dev, dev_idx), "cuDeviceGet");
    CUcontext ctx;
    CU_CHECK(cuda->cuCtxCreate(&ctx, 0, *out_dev), "cuCtxCreate");
    return ctx;
}

static int cmd_canary(int dev_idx, const char *probes_cubin) {
    double t0 = now_ms();
    CUdevice dev;
    CUcontext ctx = init_device(dev_idx, &dev);
    size_t len = 0;
    uint8_t *img = read_file_all(probes_cubin, &len);
    CUmodule mod;
    CU_CHECK(cuda->cuModuleLoadData(&mod, img), "cuModuleLoadData");
    free(img);
    CUfunction fn;
    CU_CHECK(cuda->cuModuleGetFunction(&fn, mod, "probe_canary"), "cuModuleGetFunction");
    CUdeviceptr d_out;
    CU_CHECK(cuda->cuMemAlloc(&d_out, 16), "cuMemAlloc");
    uint32_t zero = 0;
    CU_CHECK(cuda->cuMemcpyHtoD(d_out, &zero, 4), "cuMemcpyHtoD");
    void *args[] = { &d_out };
    CU_CHECK(cuda->cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, 0, args, NULL), "cuLaunchKernel");
    CU_CHECK(cuda->cuCtxSynchronize(), "cuCtxSynchronize");
    uint32_t val = 0;
    CU_CHECK(cuda->cuMemcpyDtoH(&val, d_out, 4), "cuMemcpyDtoH");
    cuda->cuMemFree(d_out);
    cuda->cuModuleUnload(mod);
    cuda->cuCtxDestroy(ctx);
    double dt = now_ms() - t0;
    int ok = (val == 0x1337C0DEu);
    printf("{\"ok\":%s,\"device\":%d,\"canary_hex\":\"0x%08x\",\"elapsed_ms\":%.3f}\n",
           ok ? "true" : "false", dev_idx, val, dt);
    return ok ? 0 : 1;
}

typedef struct {
    CUstream stream;
    CUevent start, end;
    CUdeviceptr sink;
    unsigned grid, block, iters, soak_ms;
} tensor_probe;

static float elapsed_ms(CUevent start, CUevent end, const char *stage) {
    float ms;
    CU_CHECK(cuda->cuEventElapsedTime(&ms, start, end), stage);
    if (!isfinite(ms) || ms <= 0) die(stage, NULL, "invalid GPU elapsed time");
    return ms;
}

static CUfunction optional_probe(CUmodule mod, const char *name) {
    CUfunction fn;
    CUresult rc = cuda->cuModuleGetFunction(&fn, mod, name);
    if (rc == CUDA_ERROR_NOT_FOUND) return NULL;
    if (rc) die_cu(rc, name);
    return fn;
}

static void tensor_launch(tensor_probe *p, CUfunction fn, unsigned iters) {
    void *args[] = {&p->sink, &iters};
    CU_CHECK(cuda->cuLaunchKernel(fn, p->grid, 1, 1, p->block, 1, 1, 0, p->stream, args, NULL), "mma_launch");
}

static float tensor_batch(tensor_probe *p, CUfunction fn, unsigned runs) {
    CU_CHECK(cuda->cuEventRecord(p->start, p->stream), "mma_start");
    for (unsigned i = 0; i < runs; i++) tensor_launch(p, fn, p->iters);
    CU_CHECK(cuda->cuEventRecord(p->end, p->stream), "mma_end");
    CU_CHECK(cuda->cuEventSynchronize(p->end), "mma_wait");
    return elapsed_ms(p->start, p->end, "mma_elapsed");
}

static double measure_tensor(tensor_probe *p, CUfunction fn, unsigned ops, int full_sink) {
    if (!fn) return 0;
    /* Older FP16 images and the optional FP8 snippet write only word zero. */
    size_t words = full_sink ? (size_t)p->grid * p->block : 1;
    size_t bytes = words * sizeof(uint32_t);
    uint32_t *result = allocate(words, sizeof(*result)), *check = allocate(words, sizeof(*check));
    if (full_sink) {
        /* A constant or cancelling reduction can be perfectly reproducible. */
        tensor_launch(p, fn, 1);
        CU_CHECK(cuda->cuStreamSynchronize(p->stream), "mma_short_wait");
        CU_CHECK(cuda->cuMemcpyDtoH(result, p->sink, bytes), "mma_short_read");
        tensor_launch(p, fn, 2);
        CU_CHECK(cuda->cuStreamSynchronize(p->stream), "mma_short_wait");
        CU_CHECK(cuda->cuMemcpyDtoH(check, p->sink, bytes), "mma_short_read");
        if (!memcmp(result, check, bytes)) die("mma_checksum", NULL, "stationary Tensor Core checksum");
    }
    CU_CHECK(cuda->cuMemsetD32(p->sink, 0, words), "mma_clear");
    CU_CHECK(cuda->cuStreamSynchronize(NULL), "mma_clear_sync");
    double warm_ms = tensor_batch(p, fn, 3);
    for (unsigned batches = 0; warm_ms < p->soak_ms; batches++) {
        if (batches == (1u << 20)) die("mma_soak", NULL, "soak exceeds batch budget");
        warm_ms += tensor_batch(p, fn, 8);
    }
    const unsigned runs = 10;
    float ms = tensor_batch(p, fn, runs);

    /* Replay from a different fill to catch missing stores, even a single lane.
     * All transfers and verification stay outside the timed interval. */
    CU_CHECK(cuda->cuMemcpyDtoH(result, p->sink, bytes), "mma_read");
    CU_CHECK(cuda->cuMemsetD32(p->sink, UINT32_MAX, words), "mma_refill");
    CU_CHECK(cuda->cuStreamSynchronize(NULL), "mma_refill_sync");
    tensor_launch(p, fn, p->iters);
    CU_CHECK(cuda->cuStreamSynchronize(p->stream), "mma_check_wait");
    CU_CHECK(cuda->cuMemcpyDtoH(check, p->sink, bytes), "mma_check_read");
    if (memcmp(result, check, bytes)) die("mma_checksum", NULL, "missing or inconsistent Tensor Core output");
    free(result);
    free(check);
    return (double)runs * p->grid * (p->block / 32) * p->iters * ops / (ms * 1e9);
}

static void print_rate(const char *key, double value) {
    printf(",\"%s\":", key);
    if (value > 0 && isfinite(value)) printf("%.9g", value);
    else fputs("null", stdout);
}

static int cmd_probe(int dev_idx, const char *probes_cubin, unsigned soak_ms) {
    CUdevice dev;
    CUcontext ctx = init_device(dev_idx, &dev);

    char name[128] = {0};
    CUuuid uuid;
    char uuid_hex[33] = {0};
    size_t total_mem = 0;
    int sm_count = 0, max_threads_sm = 0, max_regs_sm = 0, max_smem_blk = 0;
    int max_smem_optin = 0, l2_bytes = 0, cc_maj = 0, cc_min = 0, max_blks_sm = 0;

    CU_CHECK(cuda->cuDeviceGetName(name, sizeof(name) - 1, dev), "cuDeviceGetName");
    CU_CHECK(cuda->cuDeviceGetUuid(&uuid, dev), "cuDeviceGetUuid");
    bytes_to_hex((const uint8_t *)uuid.bytes, 16, uuid_hex);
    CU_CHECK(cuda->cuDeviceTotalMem(&total_mem, dev), "cuDeviceTotalMem");
    CU_CHECK(cuda->cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev), "sm_count");
    CU_CHECK(cuda->cuDeviceGetAttribute(&max_threads_sm, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev), "max_threads_sm");
    CU_CHECK(cuda->cuDeviceGetAttribute(&max_regs_sm, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, dev), "max_regs_sm");
    CU_CHECK(cuda->cuDeviceGetAttribute(&max_smem_blk, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev), "max_smem_blk");
    CU_CHECK(cuda->cuDeviceGetAttribute(&max_smem_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev), "max_smem_optin");
    CU_CHECK(cuda->cuDeviceGetAttribute(&l2_bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev), "l2_bytes");
    CU_CHECK(cuda->cuDeviceGetAttribute(&cc_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "cc_maj");
    CU_CHECK(cuda->cuDeviceGetAttribute(&cc_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "cc_min");
    CU_CHECK(cuda->cuDeviceGetAttribute(&max_blks_sm, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, dev), "max_blks_sm");

    size_t len = 0;
    uint8_t *img = read_file_all(probes_cubin, &len);
    CUmodule mod;
    CU_CHECK(cuda->cuModuleLoadData(&mod, img), "cuModuleLoadData");
    free(img);

    CUfunction fn_empty, fn_bw, fn_fma, fn_mma32, fn_mma16;
    CU_CHECK(cuda->cuModuleGetFunction(&fn_empty, mod, "probe_empty"), "get_empty");
    CU_CHECK(cuda->cuModuleGetFunction(&fn_bw, mod, "probe_bw_copy"), "get_bw");
    CU_CHECK(cuda->cuModuleGetFunction(&fn_fma, mod, "probe_fma_fp32"), "get_fma");
    CU_CHECK(cuda->cuModuleGetFunction(&fn_mma32, mod, "probe_mma_f16_f32"), "get_mma32");
    CU_CHECK(cuda->cuModuleGetFunction(&fn_mma16, mod, "probe_mma_f16_f16"), "get_mma16");
    CUfunction fn_i8 = optional_probe(mod, "probe_mma_s8_s32");
    CUfunction fn_fp8 = optional_probe(mod, "probe_mma_fp8_f32");

    CUstream stream;
    CU_CHECK(cuda->cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    CUevent ev0, ev1;
    CU_CHECK(cuda->cuEventCreate(&ev0, CU_EVENT_DEFAULT), "cuEventCreate0");
    CU_CHECK(cuda->cuEventCreate(&ev1, CU_EVENT_DEFAULT), "cuEventCreate1");

    /* 1. STREAM copy, targeting four times L2 per buffer. */
    uint64_t stream_bytes = (l2_bytes > 0) ? ((uint64_t)l2_bytes * 4ULL) : (128ULL * 1024ULL * 1024ULL);
    if (stream_bytes < 128ULL * 1024ULL * 1024ULL) stream_bytes = 128ULL * 1024ULL * 1024ULL;
    if (stream_bytes > 512ULL * 1024ULL * 1024ULL) stream_bytes = 512ULL * 1024ULL * 1024ULL;
    uint64_t n_vec4 = stream_bytes / 16ULL;
    CUdeviceptr d_src, d_dst, d_sink;
    if (sm_count <= 0 || (unsigned)sm_count > UINT32_MAX / (4u * 256u))
        die("sm_count", NULL, "invalid probe grid size");
    unsigned comp_grid = (unsigned)sm_count * 4, comp_blk = 256;
    CU_CHECK(cuda->cuMemAlloc(&d_src, n_vec4 * 16ULL), "alloc_src");
    CU_CHECK(cuda->cuMemAlloc(&d_dst, n_vec4 * 16ULL), "alloc_dst");
    CU_CHECK(cuda->cuMemAlloc(&d_sink, sizeof(uint32_t) * comp_grid * comp_blk), "alloc_sink");
    CU_CHECK(cuda->cuMemsetD32(d_src, 0x3F800000u, n_vec4 * 4ULL), "memset_src");
    CU_CHECK(cuda->cuMemsetD32(d_dst, 0x00000000u, n_vec4 * 4ULL), "memset_dst");
    CU_CHECK(cuda->cuStreamSynchronize(NULL), "bw_fill_sync");
    void *bw_args[] = { &d_dst, &d_src, &n_vec4 };
    unsigned int bw_grid = (unsigned int)(sm_count * 16);
    for (int i = 0; i < 6; i++)
        CU_CHECK(cuda->cuLaunchKernel(fn_bw, bw_grid, 1, 1, 256, 1, 1, 0, stream, bw_args, NULL), "bw_warm");
    CU_CHECK(cuda->cuStreamSynchronize(stream), "bw_warm_sync");
    int bw_iters = (stream_bytes >= 256ULL * 1024ULL * 1024ULL) ? 20 : 40;
    CU_CHECK(cuda->cuEventRecord(ev0, stream), "bw_ev0");
    for (int i = 0; i < bw_iters; i++)
        CU_CHECK(cuda->cuLaunchKernel(fn_bw, bw_grid, 1, 1, 256, 1, 1, 0, stream, bw_args, NULL), "bw_run");
    CU_CHECK(cuda->cuEventRecord(ev1, stream), "bw_ev1");
    CU_CHECK(cuda->cuEventSynchronize(ev1), "bw_ev_sync");
    float bw_ms = elapsed_ms(ev0, ev1, "bw_elapsed");
    double dram_bw_gbs = ((double)bw_iters * (double)n_vec4 * 32.0) / ((double)bw_ms * 1e6);

    /* 2. FP32 SIMT TFLOPS */
    uint32_t fma_iters = (sm_count >= 100) ? 8192u : 4096u;
    void *fma_args[] = { &d_sink, &fma_iters };
    for (int i = 0; i < 3; i++)
        CU_CHECK(cuda->cuLaunchKernel(fn_fma, comp_grid, 1, 1, comp_blk, 1, 1, 0, stream, fma_args, NULL), "fma_warm");
    CU_CHECK(cuda->cuStreamSynchronize(stream), "fma_warm_sync");
    int comp_runs = 10;
    CU_CHECK(cuda->cuEventRecord(ev0, stream), "fma_ev0");
    for (int i = 0; i < comp_runs; i++)
        CU_CHECK(cuda->cuLaunchKernel(fn_fma, comp_grid, 1, 1, comp_blk, 1, 1, 0, stream, fma_args, NULL), "fma_run");
    CU_CHECK(cuda->cuEventRecord(ev1, stream), "fma_ev1");
    CU_CHECK(cuda->cuEventSynchronize(ev1), "fma_sync");
    float fma_ms = elapsed_ms(ev0, ev1, "fma_elapsed");
    double simt_f32_tflops = ((double)comp_runs * (double)comp_grid * (double)comp_blk * (double)fma_iters * 128.0)
                             / ((double)fma_ms * 1e9);

    /* 3. Tensor Cores. Leave an unbalanced tail after the alternating blocks. */
    tensor_probe probe = {stream, ev0, ev1, d_sink, comp_grid, comp_blk,
                          sm_count >= 100 ? 16385u : 4097u, soak_ms};
    double f32 = measure_tensor(&probe, fn_mma32, 65536, fn_i8 != NULL);
    double f16 = measure_tensor(&probe, fn_mma16, 65536, fn_i8 != NULL);
    double i8 = measure_tensor(&probe, fn_i8, 131072, 1);
    double fp8 = measure_tensor(&probe, fn_fp8, 131072, 0);

    /* 4. Direct launch vs CUDA Graph launch latency */
    int lat_n = 500;
    for (int i = 0; i < 50; i++)
        CU_CHECK(cuda->cuLaunchKernel(fn_empty, 1, 1, 1, 32, 1, 1, 0, stream, NULL, NULL), "empty_warm");
    CU_CHECK(cuda->cuStreamSynchronize(stream), "empty_warm_sync");
    CU_CHECK(cuda->cuEventRecord(ev0, stream), "empty_ev0");
    for (int i = 0; i < lat_n; i++)
        CU_CHECK(cuda->cuLaunchKernel(fn_empty, 1, 1, 1, 32, 1, 1, 0, stream, NULL, NULL), "empty_run");
    CU_CHECK(cuda->cuEventRecord(ev1, stream), "empty_ev1");
    CU_CHECK(cuda->cuEventSynchronize(ev1), "empty_sync");
    float direct_ms = elapsed_ms(ev0, ev1, "empty_elapsed");
    double launch_direct_us = ((double)direct_ms * 1000.0) / (double)lat_n;

    CUgraph graph;
    CUgraphExec gexec;
    CU_CHECK(cuda->cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL), "cap_begin");
    for (int i = 0; i < lat_n; i++)
        CU_CHECK(cuda->cuLaunchKernel(fn_empty, 1, 1, 1, 32, 1, 1, 0, stream, NULL, NULL), "empty_cap");
    CU_CHECK(cuda->cuStreamEndCapture(stream, &graph), "cap_end");
    CU_CHECK(cuda->cuGraphInstantiateWithFlags(&gexec, graph, 0), "graph_inst");
    CU_CHECK(cuda->cuGraphLaunch(gexec, stream), "graph_warm");
    CU_CHECK(cuda->cuStreamSynchronize(stream), "graph_warm_sync");
    CU_CHECK(cuda->cuEventRecord(ev0, stream), "graph_ev0");
    CU_CHECK(cuda->cuGraphLaunch(gexec, stream), "graph_run");
    CU_CHECK(cuda->cuEventRecord(ev1, stream), "graph_ev1");
    CU_CHECK(cuda->cuEventSynchronize(ev1), "graph_sync");
    float graph_ms = elapsed_ms(ev0, ev1, "graph_elapsed");
    double launch_graph_us = ((double)graph_ms * 1000.0) / (double)lat_n;

    CU_CHECK(cuda->cuGraphExecDestroy(gexec), "cuGraphExecDestroy");
    CU_CHECK(cuda->cuGraphDestroy(graph), "cuGraphDestroy");
    CU_CHECK(cuda->cuMemFree(d_src), "cuMemFree");
    CU_CHECK(cuda->cuMemFree(d_dst), "cuMemFree");
    CU_CHECK(cuda->cuMemFree(d_sink), "cuMemFree");
    CU_CHECK(cuda->cuEventDestroy(ev0), "cuEventDestroy");
    CU_CHECK(cuda->cuEventDestroy(ev1), "cuEventDestroy");
    CU_CHECK(cuda->cuStreamDestroy(stream), "cuStreamDestroy");
    CU_CHECK(cuda->cuModuleUnload(mod), "cuModuleUnload");
    CU_CHECK(cuda->cuCtxDestroy(ctx), "cuCtxDestroy");

    printf("{\"ok\":true,\"device\":%d,\"soak_ms\":%u,\"name\":", dev_idx, soak_ms);
    json_string(name);
    printf(",\"uuid\":\"%s\",\"compute_capability\":\"%d.%d\",\"sm_count\":%d,"
           "\"max_threads_per_sm\":%d,\"max_warps_per_sm\":%d,"
           "\"max_blocks_per_sm\":%d,\"max_regs_per_sm\":%d,"
           "\"max_smem_per_block\":%d,\"max_smem_per_block_optin\":%d,"
           "\"l2_bytes\":%d,\"stream_buf_bytes\":%llu,\"total_mem_bytes\":%zu,"
           "\"measured\":{\"dram_bw_gb_s\":%.2f,\"simt_f32_tflops\":%.2f,"
           "\"launch_direct_us\":%.3f,\"launch_graph_us\":%.3f",
           uuid_hex, cc_maj, cc_min, sm_count,
           max_threads_sm, max_threads_sm / 32, max_blks_sm, max_regs_sm,
           max_smem_blk, max_smem_optin, l2_bytes, (unsigned long long)stream_bytes, total_mem,
           dram_bw_gbs, simt_f32_tflops, launch_direct_us, launch_graph_us);
    print_rate("tensor_f16_f32_tflops", f32);
    print_rate("tensor_f16_f16_tflops", f16);
    print_rate("tensor_i8_i32_tops", i8);
    print_rate("tensor_fp8_f32_tflops", fp8);
    print_rate("fp32_to_fp16_ratio", f16 > 0 ? f32 / f16 : 0);
    puts("}}");
    return 0;
}

static int cmd_ipc_serve(int dev_idx, size_t n_bytes, uint32_t seed) {
    signal(SIGTERM, handle_sig);
    signal(SIGINT, handle_sig);
    CUdevice dev;
    CUcontext ctx = init_device(dev_idx, &dev);
    CUdeviceptr d_buf;
    CU_CHECK(cuda->cuMemAlloc(&d_buf, n_bytes), "ipc_alloc");
    /* Initialize deterministic fixture bytes once on GPU */
    if (n_bytes >= 4) CU_CHECK(cuda->cuMemsetD32(d_buf, seed, n_bytes / 4), "ipc_memset");
    if (n_bytes % 4) CU_CHECK(cuda->cuMemcpyHtoD(d_buf + n_bytes - n_bytes % 4, &seed, n_bytes % 4), "ipc_tail");
    CU_CHECK(cuda->cuCtxSynchronize(), "ipc_sync");
    CUipcMemHandle h;
    CU_CHECK(cuda->cuIpcGetMemHandle(&h, d_buf), "cuIpcGetMemHandle");
    char hex[sizeof(CUipcMemHandle) * 2 + 1];
    bytes_to_hex((const uint8_t *)&h, sizeof(CUipcMemHandle), hex);
    printf("{\"ok\":true,\"ready\":true,\"device\":%d,\"bytes\":%zu,\"ipc_handle\":\"%s\"}\n",
           dev_idx, n_bytes, hex);
    fflush(stdout);
    const struct timespec delay = {0, 50000000};
    while (!g_stop) nanosleep(&delay, NULL);
    cuda->cuMemFree(d_buf);
    cuda->cuCtxDestroy(ctx);
    return 0;
}

/* The runner alone owns the CUDA context and fixture storage. Legacy and
 * spec-based requests share the exact same reset, guard and timing path. */
typedef struct {
    aasm_buffer desc;
    CUdeviceptr raw, ptr;
    uint8_t guard[2][CANARY_BYTES];
    uint8_t *fixture, *reference[2];
    uint64_t hash, poison[2];
    CUdeviceptr pristine, shadow;  /* hot fixture or FP64 fills, and one sampled output */
} storage;

typedef struct {
    CUmodule module;
    CUfunction fn;
    uint32_t grid[3], block[3], smem;
    aasm_launch_info info;
    const char *entry;
} legacy_kernel;

typedef struct {
    CUcontext ctx;
    CUdevice dev;
    CUstream stream;
    CUevent start, end;
    CUgraph graph;
    CUgraphExec replay;
    CUmodule flush_module;
    CUfunction flush_fn;
    CUdeviceptr flush_ptr;
    uint64_t flush_vectors;
    unsigned flush_grid, seed;
    aasm_run_config cfg;
    aasm_plan_v1 *plan;
    aasm_binding_v1 *binding;
    storage *mem;
    uint32_t nbuf, nlaunch;
    aasm_launch_info *launches;
    uint8_t *readback;
    int out_dir;
    const char *legacy_out;
    legacy_kernel kernels[2];
    union { uint32_t u32; uint64_t u64; float f32; } scalar[MAX_ARGS];
    void *params[MAX_ARGS];
    int variant, guards_ok, inputs_ok, deterministic;
    int have_reference[2];
    unsigned resets;
    uint32_t *checked, nchecked;
    double *times;
} job;

static void random_bytes(void *dst, size_t n) {
#ifdef __linux__
    uint8_t *p = dst;
    while (n) {
        ssize_t got = getrandom(p, n, 0);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) die("random", NULL, "getrandom failed");
        p += got;
        n -= (size_t)got;
    }
#else
    arc4random_buf(dst, n);
#endif
}

/* Choose an independent pair for each allocation. Every byte differs
 * between passes. Floating formats get quiet NaNs, including FP8. */
static void poison_pair(storage *m) {
    uint64_t x;
    random_bytes(&x, sizeof(x));
    uint64_t bits = 0, mask = UINT64_MAX, flip = UINT64_MAX;
    unsigned width = 8;
    switch (m->desc.dtype) {
    case DT_F64:
        bits = UINT64_C(0x7ff8000000000000);
        mask = UINT64_C(0x0007ffffffffffff);
        flip = UINT64_C(0x8007ffffffffffff);
        break;
    case DT_F32: bits = 0x7fc00000; mask = 0x003fffff; flip = 0x803fffff; width = 4; break;
    case DT_F16: bits = 0x7e00; mask = 0x01ff; flip = 0x81ff; width = 2; break;
    case DT_BF16: bits = 0x7fc0; mask = 0x003f; flip = 0x803f; width = 2; break;
    case DT_E4M3FN: bits = 0x7f; mask = 0; flip = 0x80; width = 1; break;
    case DT_E5M2: bits = 0x7e; mask = 1; flip = 0x81; width = 1; break;
    default: width = 4; mask = flip = UINT32_MAX; break;
    }
    uint64_t a = bits | (x & mask), b = a ^ flip;
    for (unsigned i = 0; i < 8; i += width) {
        m->poison[0] |= a << (8 * i);
        m->poison[1] |= b << (8 * i);
    }
}

static void poison_buffer(storage *m, unsigned pass, uint8_t *work) {
    size_t n = m->desc.bytes;
    uint64_t value = m->poison[pass & 1];
    if (m->desc.dtype == DT_F64) {
        for (size_t i = 0; i < n; i += 8) memcpy(work + i, &value, 8);
        CU_CHECK(cuda->cuMemcpyHtoD(m->ptr, work, n), "poison_f64");
    } else {
        if (n >= 4) CU_CHECK(cuda->cuMemsetD32(m->ptr, (uint32_t)value, n / 4), "poison");
        if (n % 4) CU_CHECK(cuda->cuMemcpyHtoD(m->ptr + n - n % 4, &value, n % 4), "poison_tail");
    }
}

static int readonly(const storage *m) {
    return m->desc.role == BUF_IN || m->desc.role == BUF_WEIGHT;
}

static void allocate_storage(job *j) {
    size_t largest = 0;
    for (uint32_t i = 0; i < j->nbuf; i++) {
        storage *m = j->mem + i;
        size_t n = m->desc.bytes, alignment = m->desc.alignment;
        if (n > SIZE_MAX - 2 * CANARY_BYTES - alignment)
            die("allocation", NULL, "guarded allocation size overflow");
        CU_CHECK(cuda->cuMemAlloc(&m->raw, n + 2 * CANARY_BYTES + alignment - 1), "allocate_guarded");
        m->ptr = (m->raw + CANARY_BYTES + alignment - 1) & ~(CUdeviceptr)(alignment - 1);
        if (m->desc.role != BUF_SCRATCH && n > largest) largest = n;
        if (!m->fixture) poison_pair(m);
        if (readonly(m)) {
            m->hash = fnv1a64(m->fixture, n);
            if (n) CU_CHECK(cuda->cuMemcpyHtoD(m->ptr, m->fixture, n), "copy_private_input");
        }
    }
    j->readback = allocate(largest, 1);
    j->guards_ok = j->inputs_ok = j->deterministic = 1;
}

static void reset_storage(job *j) {
    for (uint32_t i = 0; i < j->nbuf; i++) {
        storage *m = j->mem + i;
        size_t n = m->desc.bytes;
        random_bytes(m->guard, sizeof(m->guard));
        CU_CHECK(cuda->cuMemcpyHtoD(m->ptr - CANARY_BYTES, m->guard[0], CANARY_BYTES), "prefix_guard");
        CU_CHECK(cuda->cuMemcpyHtoD(m->ptr + n, m->guard[1], CANARY_BYTES), "suffix_guard");
        if (readonly(m)) continue;
        if (m->fixture) {
            CU_CHECK(cuda->cuMemcpyHtoD(m->ptr, m->fixture, n), "restore_fixture");
        } else {
            poison_buffer(m, j->resets, j->readback);
        }
    }
    j->resets++;
    /* Pageable synchronous HtoD can return after staging. Finish all default
     * stream transfers before the nonblocking launch stream sees the data. */
    CU_CHECK(cuda->cuStreamSynchronize(NULL), "reset_sync");
}

static int passed(const job *j) { return j->guards_ok && j->inputs_ok && j->deterministic; }

/* Keep both sides of the first mismatch, including a sampled hot output. */
static void check_reference(job *j, storage *m) {
    size_t n = m->desc.bytes;
    const uint8_t *reference = m->reference[j->variant];
    if (!memcmp(reference, j->readback, n)) return;
    if (j->deterministic && j->out_dir >= 0) {
        char name[96];
        snprintf(name, sizeof(name), "%s.drift_a.bin", m->desc.name);
        dump_file(j->out_dir, name, reference, n);
        snprintf(name, sizeof(name), "%s.drift_b.bin", m->desc.name);
        dump_file(j->out_dir, name, j->readback, n);
    }
    j->deterministic = 0;
}

static void check_storage(job *j, int check_outputs, int dump, uint32_t trial) {
    uint8_t guard[CANARY_BYTES];
    for (uint32_t i = 0; i < j->nbuf; i++) {
        storage *m = j->mem + i;
        size_t n = m->desc.bytes;
        for (int side = 0; side < 2; side++) {
            CUdeviceptr addr = side ? m->ptr + n : m->ptr - CANARY_BYTES;
            CU_CHECK(cuda->cuMemcpyDtoH(guard, addr, sizeof(guard)), "check_guard");
            if (memcmp(guard, m->guard[side], sizeof(guard))) j->guards_ok = 0;
        }
        if (m->desc.role == BUF_SCRATCH || (!check_outputs && !readonly(m))) continue;
        if (n) CU_CHECK(cuda->cuMemcpyDtoH(j->readback, m->ptr, n), "readback");
        uint64_t hash = fnv1a64(j->readback, n);
        if (readonly(m)) {
            if (hash != m->hash) j->inputs_ok = 0;
            continue;
        }
        if (!j->have_reference[j->variant]) {
            m->reference[j->variant] = allocate(n, 1);
            memcpy(m->reference[j->variant], j->readback, n);
            m->hash = hash;
        } else check_reference(j, m);
        if (dump && j->out_dir >= 0) {
            char name[96];
            snprintf(name, sizeof(name), "%s.%u.bin", m->desc.name, trial);
            dump_file(j->out_dir, name, j->readback, n);
            if (!j->nchecked) {
                snprintf(name, sizeof(name), "%s.bin", m->desc.name);
                dump_file(j->out_dir, name, j->readback, n);
            }
        }
    }
    if (check_outputs) j->have_reference[j->variant] = 1;
    if (dump && j->checked) j->checked[j->nchecked++] = trial;
}

/* Standalone exec doesn't depend on a separately compiled probes module.
 * Touch every vector in a fresh displacement pass before recording start. */
static const char flush_ptx[] =
    ".version 7.0\n.target sm_70\n.address_size 64\n"
    ".visible .entry probe_l2_flush(.param .u64 buf, .param .u64 count, .param .u32 seed) {\n"
    ".reg .pred p; .reg .u32 r<6>; .reg .u64 d<5>;\n"
    "ld.param.u64 d0,[buf]; ld.param.u64 d1,[count]; ld.param.u32 r5,[seed];\n"
    "mov.u32 r0,%ctaid.x; mov.u32 r1,%ntid.x; mov.u32 r2,%tid.x;\n"
    "mad.lo.u32 r3,r0,r1,r2; mov.u32 r4,%nctaid.x; mul.lo.u32 r4,r4,r1;\n"
    "loop: cvt.u64.u32 d2,r3; setp.ge.u64 p,d2,d1; @p bra done;\n"
    "shl.b64 d3,d2,4; add.u64 d4,d3,d0; xor.b32 r0,r3,r5;\n"
    "st.global.cg.v4.u32 [d4],{r0,r3,r5,r2}; add.u32 r3,r3,r4; bra loop;\n"
    "done: ret; }\n";

static CUmodule load_module(const char *path) {
    size_t n;
    uint8_t *data = read_file_all(path, &n);
    CUmodule mod;
    CU_CHECK(cuda->cuModuleLoadData(&mod, data), "load_module");
    free(data);
    return mod;
}

static void prepare_job(job *j, const char *probes) {
    CU_CHECK(cuda->cuStreamCreate(&j->stream, CU_STREAM_NON_BLOCKING), "stream");
    CU_CHECK(cuda->cuEventCreate(&j->start, CU_EVENT_DEFAULT), "start_event");
    CU_CHECK(cuda->cuEventCreate(&j->end, CU_EVENT_DEFAULT), "end_event");
    if (j->cfg.displaced) {
        if (probes) j->flush_module = load_module(probes);
        else CU_CHECK(cuda->cuModuleLoadData(&j->flush_module, flush_ptx), "load_displacement_ptx");
        CU_CHECK(cuda->cuModuleGetFunction(&j->flush_fn, j->flush_module, "probe_l2_flush"), "get_flush");
        int sms;
        CU_CHECK(cuda->cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, j->dev), "sms");
        j->flush_grid = (unsigned)sms * 16;
        size_t bytes = compute_l2_flush_bytes(j->dev);
        j->flush_vectors = bytes / 16;
        CU_CHECK(cuda->cuMemAlloc(&j->flush_ptr, bytes), "flush_alloc");
        random_bytes(&j->seed, sizeof(j->seed));
    }
}

static void enqueue(job *j) {
    if (j->binding) {
        engine_check(aasm_enqueue_v1(j->binding, (uintptr_t)j->stream), "enqueue");
    } else {
        legacy_kernel *k = j->kernels + j->variant;
        CU_CHECK(cuda->cuLaunchKernel(k->fn, k->grid[0], k->grid[1], k->grid[2],
                  k->block[0], k->block[1], k->block[2], k->smem, j->stream, j->params, NULL), "launch");
    }
}

/* Only the standalone runner owns the stream and context. Keep enough state
 * to roll back on errors as well as before normal buffer destruction. */
static struct {
    const char *name;
    uint32_t index;
    size_t offset, bytes, budget, actual, prior_limit;
    CUstream stream;
    aasm_attr prior_attr, attr;
    int limit_changed, stream_changed;
} l2;

static CUresult restore_l2(void) {
    CUresult stream_rc = CUDA_SUCCESS, reset_rc = CUDA_SUCCESS, limit_rc = CUDA_SUCCESS;
    if (l2.stream_changed) {
        stream_rc = cuda->cuStreamSetAttribute(l2.stream, CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW, &l2.prior_attr);
        l2.stream_changed = stream_rc != CUDA_SUCCESS;
    }
    if (l2.limit_changed) {
        reset_rc = cuda->cuCtxResetPersistingL2Cache();
        limit_rc = cuda->cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, l2.prior_limit);
        l2.limit_changed = limit_rc != CUDA_SUCCESS;
    }
    return stream_rc ? stream_rc : reset_rc ? reset_rc : limit_rc;
}

static void rollback_l2(void) {
    if (l2.limit_changed || l2.stream_changed) {
        (void)cuda->cuStreamSynchronize(l2.stream);
        (void)restore_l2();
    }
}

static void enable_l2(job *j) {
    if (!cuda->cuCtxGetLimit || !cuda->cuCtxSetLimit || !cuda->cuCtxResetPersistingL2Cache ||
        !cuda->cuStreamGetAttribute || !cuda->cuStreamSetAttribute ||
        (j->cfg.graph && (!cuda->cuGraphGetNodes || !cuda->cuGraphNodeGetType ||
                          !cuda->cuGraphKernelNodeSetAttribute)))
        die("persist_l2", NULL, "driver lacks requested L2 access policy support");
    int capacity, max_window, cache;
    CU_CHECK(cuda->cuDeviceGetAttribute(&capacity, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                                         j->dev), "persist_capacity");
    CU_CHECK(cuda->cuDeviceGetAttribute(&max_window, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
                                         j->dev), "persist_window");
    CU_CHECK(cuda->cuDeviceGetAttribute(&cache, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, j->dev), "persist_cache");
    if (capacity <= 0 || cache <= 0 || max_window <= 0 || l2.bytes > (size_t)max_window)
        die("persist_l2", NULL, "unavailable cache or unsupported window length");
    size_t request = l2.budget < l2.bytes ? l2.budget : l2.bytes;
    if (request > (size_t)capacity) request = (size_t)capacity;
    if (request > (size_t)cache) request = (size_t)cache;
    l2.stream = j->stream;
    CU_CHECK(cuda->cuCtxGetLimit(&l2.prior_limit, CU_LIMIT_PERSISTING_L2_CACHE_SIZE), "persist_get_limit");
    CU_CHECK(cuda->cuStreamGetAttribute(l2.stream, CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                        &l2.prior_attr), "persist_get_stream");
    if (atexit(rollback_l2)) die("persist_l2", NULL, "could not register L2 cleanup");
    CU_CHECK(cuda->cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, request), "persist_set_limit");
    l2.limit_changed = 1;
    CU_CHECK(cuda->cuCtxGetLimit(&l2.actual, CU_LIMIT_PERSISTING_L2_CACHE_SIZE), "persist_actual");
    if (!l2.actual) die("persist_l2", NULL, "driver granted no persistent L2");
    l2.attr.accessPolicyWindow = (aasm_window){
        .base_ptr = (void *)(uintptr_t)(j->mem[l2.index].ptr + l2.offset),
        .num_bytes = l2.bytes,
        .hitRatio = l2.actual >= l2.bytes ? 1.0f : (float)l2.actual / (float)l2.bytes,
        .hitProp = CU_ACCESS_PROPERTY_PERSISTING, .missProp = CU_ACCESS_PROPERTY_NORMAL
    };
    CU_CHECK(cuda->cuStreamSetAttribute(l2.stream, CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                        &l2.attr), "persist_set_stream");
    l2.stream_changed = 1;
}

static void graph_l2(CUgraph graph) {
    size_t count = 0;
    CU_CHECK(cuda->cuGraphGetNodes(graph, NULL, &count), "persist_node_count");
    CUgraphNode *nodes = allocate(count, sizeof(*nodes));
    CU_CHECK(cuda->cuGraphGetNodes(graph, nodes, &count), "persist_nodes");
    size_t kernels = 0;
    for (size_t i = 0; i < count; i++) {
        int type;
        CU_CHECK(cuda->cuGraphNodeGetType(nodes[i], &type), "persist_node_type");
        if (type != CU_GRAPH_NODE_TYPE_KERNEL) continue;
        CU_CHECK(cuda->cuGraphKernelNodeSetAttribute(nodes[i], CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                                     &l2.attr), "persist_set_node");
        kernels++;
    }
    free(nodes);
    if (!kernels) die("persist_l2", NULL, "no captured kernels");
}

static void capture(job *j) {
    CU_CHECK(cuda->cuStreamBeginCapture(j->stream, CU_STREAM_CAPTURE_MODE_GLOBAL), "capture_begin");
    enqueue(j);
    CU_CHECK(cuda->cuStreamEndCapture(j->stream, &j->graph), "capture_end");
    if (l2.name) graph_l2(j->graph);
    CU_CHECK(cuda->cuGraphInstantiateWithFlags(&j->replay, j->graph, 0), "graph_instantiate");
}

static void displace_cache(job *j) {
    if (j->cfg.displaced) {
        j->seed++;
        void *args[] = {&j->flush_ptr, &j->flush_vectors, &j->seed};
        CU_CHECK(cuda->cuLaunchKernel(j->flush_fn, j->flush_grid, 1, 1, 256, 1, 1, 0, j->stream,
                                      args, NULL), "cache_displace");
    }
}

static double trial_run(job *j, int timed, int check, uint32_t trial) {
    reset_storage(j);
    displace_cache(j);
    if (timed) CU_CHECK(cuda->cuEventRecord(j->start, j->stream), "record_start");
    if (j->replay) CU_CHECK(cuda->cuGraphLaunch(j->replay, j->stream), "graph_launch");
    else enqueue(j);
    float ms = 0;
    if (timed) {
        CU_CHECK(cuda->cuEventRecord(j->end, j->stream), "record_end");
        CU_CHECK(cuda->cuEventSynchronize(j->end), "wait_end");
        ms = elapsed_ms(j->start, j->end, "elapsed");
    } else {
        CU_CHECK(cuda->cuStreamSynchronize(j->stream), "wait_kernel");
    }
    check_storage(j, check, timed && check, trial);
    return ms;
}

/* ---- hot window -----------------------------------------------------------------------
 * Queue HOT_RING calls ahead. Restores and cache displacement run on the same
 * stream outside the timed events. Duty and telemetry indicate saturation. */
#define HOT_RING 8
#define HOT_MAX_CALLS (1u << 20)

typedef struct {
    double *ms;               /* per-call GPU time inside the window */
    double soak_ms, wall_ms;  /* median of the last quarter of the soak; length of the window */
    double begin_unix, end_unix;
    uint32_t calls, soak_calls;
} hot_result;

static double unix_s(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts)) die("clock", NULL, strerror(errno));
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int double_cmp(const void *x, const void *y);

static double sorted_median(const double *x, uint32_t n) {
    return (x[(n - 1) / 2] + x[n / 2]) / 2;
}

/* Leaves no writable byte of the previous call behind: outputs and scratch get the other poison,
 * inout and state get their fixture back. */
static void scrub(job *j) {
    for (uint32_t i = 0; i < j->nbuf; i++) {
        storage *m = j->mem + i;
        size_t n = m->desc.bytes;
        if (readonly(m) || !n) continue;
        unsigned pass = j->resets & 1;
        if (m->pristine) {
            size_t offset = m->fixture ? 0 : pass * n;
            CU_CHECK(cuda->cuMemcpyDtoDAsync(m->ptr, m->pristine + offset, n, j->stream), "hot_restore");
        } else {
            uint32_t word = (uint32_t)m->poison[pass];
            if (n >= 4) CU_CHECK(cuda->cuMemsetD32Async(m->ptr, word, n / 4, j->stream), "hot_poison");
            for (size_t k = 0; k < n % 4; k++)
                CU_CHECK(cuda->cuMemsetD8Async(m->ptr + n - n % 4 + k, (uint8_t)(word >> (8*k)),
                                               1, j->stream), "hot_poison_tail");
        }
    }
    j->resets++;
}

static void hot_run(job *j, hot_result *r) {
    if (!cuda->cuMemcpyDtoDAsync || !cuda->cuMemsetD32Async || !cuda->cuMemsetD8Async)
        die("hot", NULL, "missing asynchronous copy or fill support");
    CUevent ev[HOT_RING][2];
    uint32_t head = 0, tail = 0, first_timed = UINT32_MAX, draw;
    double *soak = allocate(HOT_MAX_CALLS, sizeof(double)), start, window = 0;
    r->ms = allocate(HOT_MAX_CALLS, sizeof(double));
    random_bytes(&draw, sizeof(draw));
    draw %= 16;                /* which of the first 16 timed calls gets its outputs shadowed */
    for (uint32_t i = 0; i < HOT_RING; i++)
        for (int k = 0; k < 2; k++) CU_CHECK(cuda->cuEventCreate(&ev[i][k], CU_EVENT_DEFAULT), "hot_event");
    for (uint32_t i = 0; i < j->nbuf; i++) {
        storage *m = j->mem + i;
        if (readonly(m) || m->desc.role == BUF_SCRATCH || !m->desc.bytes) continue;
        CU_CHECK(cuda->cuMemAlloc(&m->shadow, m->desc.bytes), "hot_shadow");
        size_t n = m->desc.bytes;
        if (m->fixture) {
            CU_CHECK(cuda->cuMemAlloc(&m->pristine, n), "hot_pristine");
            CU_CHECK(cuda->cuMemcpyHtoD(m->pristine, m->fixture, n), "hot_pristine_fill");
        } else if (m->desc.dtype == DT_F64) {
            /* A repeating 32-bit fill cannot reproduce either 64-bit NaN. */
            if (n > SIZE_MAX / 2) die("hot", NULL, "poison allocation overflow");
            CU_CHECK(cuda->cuMemAlloc(&m->pristine, 2*n), "hot_poison_f64");
            for (unsigned pass = 0; pass < 2; pass++) {
                for (size_t k = 0; k < n; k += 8) memcpy(j->readback + k, &m->poison[pass], 8);
                CU_CHECK(cuda->cuMemcpyHtoD(m->pristine + pass*n, j->readback, n), "hot_poison_f64_fill");
            }
        }
    }
    reset_storage(j);
    start = now_ms();
    for (int running = 1; running || tail < head;) {
        while (running && head - tail < HOT_RING) {
            CUevent *e = ev[head % HOT_RING];
            scrub(j);
            displace_cache(j);
            CU_CHECK(cuda->cuEventRecord(e[0], j->stream), "hot_start");
            if (j->replay) CU_CHECK(cuda->cuGraphLaunch(j->replay, j->stream), "hot_graph");
            else enqueue(j);
            CU_CHECK(cuda->cuEventRecord(e[1], j->stream), "hot_end");
            if (head >= first_timed && head - first_timed == draw) {
                for (uint32_t i = 0; i < j->nbuf; i++)
                    if (j->mem[i].shadow)
                        CU_CHECK(cuda->cuMemcpyDtoDAsync(j->mem[i].shadow, j->mem[i].ptr, j->mem[i].desc.bytes, j->stream), "hot_shadow_copy");
            }
            head++;
        }
        CUevent *e = ev[tail++ % HOT_RING];
        CU_CHECK(cuda->cuEventSynchronize(e[1]), "hot_wait");
        float ms = elapsed_ms(e[0], e[1], "hot_elapsed");
        double now = now_ms();
        if (!running) continue;              /* draining: the queue is no longer full, so do not count these */
        if (tail <= first_timed) {
            if (r->soak_calls == HOT_MAX_CALLS) die("hot", NULL, "soak exceeds call budget");
            soak[r->soak_calls++] = ms;
            /* Calls already queued were submitted during soak. Mark the
             * boundary by submission index, then time it at completion. */
            if (first_timed == UINT32_MAX && now - start >= j->cfg.soak_ms) first_timed = head;
            if (tail == first_timed) { window = now; r->begin_unix = unix_s(); }
        } else {
            if (r->calls == HOT_MAX_CALLS) die("hot", NULL, "window exceeds call budget");
            r->ms[r->calls++] = ms;
            if (now - window >= j->cfg.window_ms && r->calls >= 16) {
                r->wall_ms = now - window;
                r->end_unix = unix_s();
                running = 0;
            }
        }
    }
    CU_CHECK(cuda->cuStreamSynchronize(j->stream), "hot_drain");
    check_storage(j, 1, 0, 0);               /* last call: outputs, guards and read-only inputs */
    for (uint32_t i = 0; i < j->nbuf; i++) {
        storage *m = j->mem + i;
        if (!m->shadow) continue;
        CU_CHECK(cuda->cuMemcpyDtoH(j->readback, m->shadow, m->desc.bytes), "hot_shadow_read");
        check_reference(j, m);
    }
    uint32_t q = r->soak_calls / 4 ? r->soak_calls / 4 : 1;
    qsort(soak + r->soak_calls - q, q, sizeof(double), double_cmp);
    r->soak_ms = sorted_median(soak + r->soak_calls - q, q);
    free(soak);
    for (uint32_t i = 0; i < HOT_RING; i++)
        for (int k = 0; k < 2; k++) CU_CHECK(cuda->cuEventDestroy(ev[i][k]), "hot_event_destroy");
}

static void print_hot(hot_result *r) {
    double busy = 0, half[2];
    uint32_t n = r->calls, h = n / 2;
    for (uint32_t i = 0; i < n; i++) busy += r->ms[i];
    qsort(r->ms, h, sizeof(double), double_cmp);
    qsort(r->ms + h, n - h, sizeof(double), double_cmp);
    half[0] = sorted_median(r->ms, h);
    half[1] = sorted_median(r->ms + h, n - h);
    qsort(r->ms, n, sizeof(double), double_cmp);
    printf(",\"hot\":{\"calls\":%u,\"median_ms\":%.9g,\"p10_ms\":%.9g,\"p90_ms\":%.9g,\"half_median_ms\":[%.9g,%.9g],"
           "\"soak_calls\":%u,\"soak_tail_ms\":%.9g,\"window_ms\":%.6f,\"duty\":%.6f,\"begin_unix\":%.6f,\"end_unix\":%.6f}",
           n, sorted_median(r->ms, n), r->ms[n / 10], r->ms[n - 1 - n / 10], half[0], half[1],
           r->soak_calls, r->soak_ms, r->wall_ms, busy / r->wall_ms, r->begin_unix, r->end_unix);
}

static void finish_job(job *j) {
    if (j->replay) CU_CHECK(cuda->cuGraphExecDestroy(j->replay), "destroy_replay");
    if (j->graph) CU_CHECK(cuda->cuGraphDestroy(j->graph), "destroy_graph");
    if (l2.name) CU_CHECK(restore_l2(), "persist_restore");
    aasm_binding_destroy_v1(j->binding);
    aasm_plan_destroy_v1(j->plan);
    for (int i = 0; i < 2; i++)
        if (j->kernels[i].module) CU_CHECK(cuda->cuModuleUnload(j->kernels[i].module), "unload_kernel");
    if (j->flush_ptr) CU_CHECK(cuda->cuMemFree(j->flush_ptr), "free_flush");
    if (j->flush_module) CU_CHECK(cuda->cuModuleUnload(j->flush_module), "unload_flush");
    for (uint32_t i = 0; i < j->nbuf; i++) {
        storage *m = j->mem + i;
        if (m->shadow) CU_CHECK(cuda->cuMemFree(m->shadow), "hot_free_shadow");
        if (m->pristine) CU_CHECK(cuda->cuMemFree(m->pristine), "hot_free_pristine");
        CU_CHECK(cuda->cuMemFree(m->raw), "free_buffer");
        free(m->fixture);
        free(m->reference[0]);
        free(m->reference[1]);
    }
    CU_CHECK(cuda->cuEventDestroy(j->start), "destroy_start");
    CU_CHECK(cuda->cuEventDestroy(j->end), "destroy_end");
    CU_CHECK(cuda->cuStreamDestroy(j->stream), "destroy_stream");
    CU_CHECK(cuda->cuCtxDestroy(j->ctx), "destroy_context");
    if (j->out_dir >= 0) close(j->out_dir);
    free(j->readback);
}

static void print_verdict(const job *j, const char *mode) {
    const char *stage = !j->guards_ok ? "canary" : !j->inputs_ok ? "input_immutability" :
                        !j->deterministic ? "determinism" : "complete";
    printf("{\"ok\":%s,\"verdict\":\"%s\",\"stage\":\"%s\",\"mode\":\"%s\",\"device\":%u,"
           "\"canary_ok\":%s,\"input_immutability_ok\":%s,\"inputs_immutable\":%s,"
           "\"deterministic\":%s,\"cuda_error\":null,\"l2_flush\":%s,\"use_graph\":%s",
           boolean(passed(j)), passed(j) ? "PASS" : "FAIL", stage, mode, j->cfg.device,
           boolean(j->guards_ok), boolean(j->inputs_ok), boolean(j->inputs_ok),
           boolean(j->deterministic), boolean(j->cfg.displaced), boolean(j->cfg.graph));
}

static int double_cmp(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

static void print_samples(const char *name, const double *samples, uint32_t n) {
    printf(",\"%s\":[", name);
    for (uint32_t i = 0; i < n; i++) printf("%s%.9g", i ? "," : "", samples[i]);
    putchar(']');
}

static int select_check(uint32_t remaining, uint32_t need) {
    if (remaining == need) return 1;
    if (!need) return 0;
    uint32_t draw;
    do { random_bytes(&draw, sizeof(draw)); } while (draw < (0u - remaining) % remaining);
    return draw % remaining < need;
}

static int execute(job *j) {
    aasm_run_config cfg = j->cfg;
    j->times = allocate(cfg.trials, sizeof(double));
    j->checked = allocate(cfg.checks, sizeof(uint32_t));
    /* Prime the module outside capture, then prove that both fills give
     * identical observable outputs (including final state). */
    trial_run(j, 0, 1, 0);
    if (passed(j) && cfg.graph) capture(j);
    if (passed(j)) trial_run(j, 0, 1, 0);
    for (uint32_t i = 0; i < cfg.warmup && passed(j); i++) trial_run(j, 0, 1, 0);
    uint32_t measured = 0;
    double wall = now_ms();
    while (measured < cfg.trials && passed(j)) {
        int check;
        if (j->out_dir < 0) {
            check = 1;
        } else if (cfg.checks >= 2) {
            /* Always verify the final measured trial (catches monotonic late-launch cheats)
             * while uniformly sampling the remaining checks across interior trials. */
            check = (measured == cfg.trials - 1) ||
                    select_check(cfg.trials - 1 - measured, cfg.checks - 1 - j->nchecked);
        } else {
            check = select_check(cfg.trials - measured, cfg.checks - j->nchecked);
        }
        j->times[measured] = trial_run(j, 1, check, measured);
        measured++;
    }
    wall = now_ms() - wall;
    hot_result hot = {0};
    if (passed(j) && cfg.window_ms) hot_run(j, &hot);
    if (passed(j) && j->nchecked != cfg.checks) die("checks", NULL, "missing checked trials");
    if (passed(j) && j->legacy_out && strcmp(j->legacy_out, "-"))
        dump_file(AT_FDCWD, j->legacy_out, j->mem[0].reference[0], j->mem[0].desc.bytes);

    finish_job(j);
    print_verdict(j, cfg.mode == RUN_VERIFY ? "verify" : cfg.mode == RUN_PUBLISH ? "publish" : "bench");
    printf(",\"wall_ms\":%.6f,\"output_hashes\":{", wall);
    int first = 1;
    for (uint32_t i = 0; i < j->nbuf; i++) {
        storage *m = j->mem + i;
        if (readonly(m) || m->desc.role == BUF_SCRATCH) continue;
        printf("%s\"%s\":\"%016llx\"", first ? "" : ",", m->desc.name, (unsigned long long)m->hash);
        first = 0;
    }
    printf("},\"checked_trials\":[");
    for (uint32_t i = 0; i < j->nchecked; i++) printf("%s%u", i ? "," : "", j->checked[i]);
    putchar(']');
    if (l2.name) {
        printf(",\"persist_l2\":{\"buffer\":\"%s\",\"offset\":%zu,\"bytes\":%zu,\"budget\":%zu,"
               "\"actual_bytes\":%zu,\"hit_ratio\":%.9g}", l2.name, l2.offset, l2.bytes, l2.budget,
               l2.actual, l2.attr.accessPolicyWindow.hitRatio);
    }
    if (j->launches) {
        fputs(",\"launches\":[", stdout);
        for (uint32_t i = 0; i < j->nlaunch; i++) {
            const aasm_launch_info *l = j->launches + i;
            printf("%s{\"entry\":\"%s\",\"block_threads\":%d,\"registers\":%d,\"static_bytes\":%d,"
                   "\"dynamic_bytes\":%u,\"local_bytes\":%d,\"active_blocks_per_sm\":",
                   i ? "," : "", l->entry, l->block_threads, l->registers, l->static_bytes,
                   l->dynamic_bytes, l->local_bytes);
            if (l->active_blocks_per_sm) printf("%d", l->active_blocks_per_sm);
            else fputs("null", stdout);
            putchar('}');
        }
        putchar(']');
        free(j->launches);
    }
    if (j->legacy_out) {
        const aasm_launch_info *l = &j->kernels[0].info;
        fputs(",\"entry\":", stdout);
        json_string(j->kernels[0].entry);
        printf(",\"regs_per_thread\":%d,\"static_smem_bytes\":%d,\"local_bytes\":%d,"
               "\"active_blocks_per_sm\":", l->registers, l->static_bytes, l->local_bytes);
        if (l->active_blocks_per_sm) printf("%d", l->active_blocks_per_sm);
        else fputs("null", stdout);
        printf(",\"out_hash\":\"%016llx\"", (unsigned long long)j->mem[0].hash);
        print_samples("samples_ms", j->times, measured);
    }
    print_samples("trial_ms", j->times, measured);
    if (hot.calls && passed(j)) print_hot(&hot);
    free(hot.ms);
    if (measured) {
        qsort(j->times, measured, sizeof(double), double_cmp);
        printf(",\"median_ms\":%.9g}\n", (j->times[measured / 2] + j->times[(measured - 1) / 2]) / 2);
    } else puts(",\"median_ms\":null}");
    free(j->checked);
    free(j->times);
    free(j->mem);
    return passed(j) ? 0 : 1;
}

static int open_dir(const char *path) {
    int fd = open(path, O_RDONLY | O_DIRECTORY);
    if (fd < 0) die("directory", NULL, path);
    return fd;
}

static uint64_t integer(const char *s, uint64_t min, uint64_t max, int base) {
    char *end;
    errno = 0;
    unsigned long long value = strtoull(s, &end, base);
    if (errno || *s < '0' || *s > '9' || *end || value < min || value > max)
        die("cli", NULL, "invalid integer");
    return value;
}

static void parse_l2(char *opt, const aasm_spec *s) {
    if (s->run.displaced) die("cli", NULL, "--persist-l2 conflicts with displaced cache");
    char *parts[4] = {opt};
    for (int i = 1; i < 4; i++) {
        char *comma = strchr(parts[i-1], ',');
        if (!comma) die("cli", NULL, "expected --persist-l2 buffer,offset,bytes,budget");
        *comma = 0;
        parts[i] = comma + 1;
    }
    l2.name = parts[0];
    l2.offset = integer(parts[1], 0, SIZE_MAX, 10);
    l2.bytes = integer(parts[2], 1, SIZE_MAX, 10);
    l2.budget = integer(parts[3], 1, SIZE_MAX, 10);
    for (uint32_t i = 0; i < s->buffer_count; i++) {
        const aasm_buffer *b = &s->buffers[i];
        if (strcmp(b->name, l2.name)) continue;
        if ((b->role != BUF_IN && b->role != BUF_WEIGHT) ||
            l2.offset >= b->bytes || l2.bytes > b->bytes - l2.offset)
            die("cli", NULL, "--persist-l2 requires a bounded read-only span");
        l2.index = i;
        return;
    }
    die("cli", NULL, "unknown --persist-l2 buffer");
}

static int cmd_exec(int argc, char **argv) {
    const char *images_dir = NULL, *fixtures_dir = NULL, *out_dir = NULL;
    char *persist = NULL;
    if (argc != 9 && argc != 11)
        die("cli", NULL, "exec SPEC --images-dir DIR --fixtures-dir DIR --out-dir DIR [--persist-l2 buffer,offset,bytes,budget]");
    for (int i = 3; i < argc; i += 2) {
        if (!images_dir && !strcmp(argv[i], "--images-dir")) images_dir = argv[i + 1];
        else if (!fixtures_dir && !strcmp(argv[i], "--fixtures-dir")) fixtures_dir = argv[i + 1];
        else if (!out_dir && !strcmp(argv[i], "--out-dir")) out_dir = argv[i + 1];
        else if (!persist && !strcmp(argv[i], "--persist-l2")) persist = argv[i + 1];
        else die("cli", NULL, "unknown or duplicate exec option");
    }
    if (!images_dir || !fixtures_dir || !out_dir) die("cli", NULL, "missing exec directory");
    size_t n;
    uint8_t *data = read_fd(open(argv[2], O_RDONLY), argv[2], &n, 16u << 20);
    aasm_spec *s;
    engine_check(aasm_parse_spec(data, n, 1, &s), "spec");
    free(data);

    if (persist) parse_l2(persist, s);
    int imdir = open_dir(images_dir), fxdir = open_dir(fixtures_dir);
    aasm_image_v1 *images = allocate(s->image_count, sizeof(*images));
    char name[96];
    for (uint32_t i = 0; i < s->image_count; i++) {
        snprintf(name, sizeof(name), "%s.cubin", s->images[i]);
        int fd = openat(imdir, name, O_RDONLY | O_NOFOLLOW);
        if (fd < 0 && errno == ENOENT) fd = openat(imdir, s->images[i], O_RDONLY | O_NOFOLLOW);
        images[i].data = read_fd(fd, name, &n, UINT32_MAX);
        images[i].size = n;
    }
    close(imdir);
    job j = {.cfg = s->run, .nbuf = s->buffer_count};
    j.mem = allocate(j.nbuf, sizeof(storage));
    for (uint32_t i = 0; i < j.nbuf; i++) {
        storage *m = j.mem + i;
        m->desc = s->buffers[i];
        if (m->desc.role == BUF_OUT || m->desc.role == BUF_SCRATCH) continue;
        snprintf(name, sizeof(name), "%s.bin", m->desc.name);
        int fd = openat(fxdir, name, O_RDONLY | O_NOFOLLOW);
        m->fixture = read_fd(fd, name, &n, m->desc.bytes);
        if (n != m->desc.bytes) die("fixture_size", NULL, name);
    }
    close(fxdir);
    if (mkdir(out_dir, 0700) && errno != EEXIST) die("output_directory", NULL, out_dir);
    j.out_dir = open_dir(out_dir);
    j.ctx = init_device((int)j.cfg.device, &j.dev);
    engine_check(aasm_create_parsed(s, images, s->image_count, &j.plan), "plan");
    for (uint32_t i = 0; i < s->image_count; i++) free((void *)images[i].data);
    free(images);
    j.nlaunch = s->launch_count;
    j.launches = allocate(j.nlaunch, sizeof(*j.launches));
    aasm_copy_launch_info(s, j.launches);
    allocate_storage(&j);
    aasm_span_v1 *spans = allocate(j.nbuf, sizeof(*spans));
    for (uint32_t i = 0; i < j.nbuf; i++)
        spans[i] = (aasm_span_v1){j.mem[i].ptr, j.mem[i].desc.bytes};
    engine_check(aasm_bind_v1(j.plan, spans, j.nbuf, &j.binding), "bind");
    free(spans);
    prepare_job(&j, NULL);
    if (persist) enable_l2(&j);
    return execute(&j);
}

static uint32_t dimension(const char *s) { return (uint32_t)integer(s, 1, INT_MAX, 10); }

/* IPC mappings are writable. Copy and close them before loading the kernel
 * arguments so a candidate never receives the shared fixture's pointer. */
static uint8_t *private_ipc(const char *spec, size_t *n) {
    char hex[2 * sizeof(CUipcMemHandle) + 1];
    const char *colon = strchr(spec, ':');
    if (!colon || (size_t)(colon - spec) != sizeof(hex) - 1) die("cli", NULL, "invalid IPC handle");
    memcpy(hex, spec, sizeof(hex) - 1);
    hex[sizeof(hex) - 1] = 0;
    CUipcMemHandle handle;
    if (hex_to_bytes(hex, (uint8_t *)&handle, sizeof(handle))) die("cli", NULL, "invalid IPC hex");
    *n = integer(colon + 1, 1, SIZE_MAX, 10);
    CUdeviceptr mapping, base;
    size_t capacity;
    CU_CHECK(cuda->cuIpcOpenMemHandle(&mapping, handle, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS), "ipc_open");
    CU_CHECK(cuda->cuMemGetAddressRange(&base, &capacity, mapping), "ipc_range");
    if (base != mapping || *n > capacity) die("ipc_size", NULL, "IPC fixture exceeds allocation");
    uint8_t *host = allocate(*n, 1);
    CU_CHECK(cuda->cuMemcpyDtoH(host, mapping, *n), "copy_ipc_fixture");
    CU_CHECK(cuda->cuIpcCloseMemHandle(mapping), "ipc_close");
    return host;
}

static void legacy_args(job *j, size_t bytes, int argc, char **argv, int start) {
    j->mem = allocate(MAX_ARGS, sizeof(storage));
    storage *out = j->mem;
    j->nbuf = 1;
    out->desc = (aasm_buffer){.name = "out", .role = BUF_OUT, .dtype = DT_F32,
                              .alignment = 256, .bytes = bytes};
    j->params[0] = &out->ptr;
    int idx = 1;
    for (int i = start; i < argc; i += 2, idx++) {
        if (idx == MAX_ARGS || i + 1 >= argc) die("cli", NULL, "invalid extra argument count");
        const char *opt = argv[i], *value = argv[i + 1];
        if (!strcmp(opt, "--in-file") || !strcmp(opt, "--in-ipc")) {
            storage *m = j->mem + j->nbuf++;
            m->desc.role = BUF_IN;
            m->desc.alignment = 256;
            m->fixture = !strcmp(opt, "--in-file") ? read_file_all(value, &m->desc.bytes) :
                                                    private_ipc(value, &m->desc.bytes);
            j->params[idx] = &m->ptr;
        } else {
            j->params[idx] = &j->scalar[idx];
            if (!strcmp(opt, "--u32")) j->scalar[idx].u32 = (uint32_t)integer(value, 0, UINT32_MAX, 0);
            else if (!strcmp(opt, "--u64")) j->scalar[idx].u64 = integer(value, 0, UINT64_MAX, 0);
            else if (!strcmp(opt, "--f32")) {
                char *end;
                j->scalar[idx].f32 = strtof(value, &end);
                if (end == value || *end) die("cli", NULL, "invalid float");
            } else die("cli", NULL, "unknown extra argument");
        }
    }
    allocate_storage(j);
}

static void legacy_load(CUdevice device, legacy_kernel *k, const char *path, const char *entry, unsigned smem) {
    if (k->grid[1] > 65535 || k->grid[2] > 65535 || k->block[0] > 1024 ||
        k->block[1] > 1024 || k->block[2] > 64 ||
        k->block[0] * k->block[1] * k->block[2] > 1024) die("cli", NULL, "invalid grid or block");
    k->module = load_module(path);
    k->entry = entry;
    k->smem = smem;
    CU_CHECK(cuda->cuModuleGetFunction(&k->fn, k->module, entry), "get_entry");
    engine_check(aasm_check_launch(device, k->fn, entry, k->block, smem, 1, &k->info), "resources");
}

static int cmd_eval(int argc, char **argv) {
    if (argc < 20) die("cli", NULL, "not enough arguments for run");
    job j = {.out_dir = -1, .legacy_out = argv[19]};
    j.cfg.device = (uint32_t)integer(argv[2], 0, INT_MAX, 10);
    if (!strcmp(argv[6], "verify")) j.cfg.mode = RUN_VERIFY;
    else if (!strcmp(argv[6], "bench")) j.cfg.mode = RUN_BENCH;
    else die("cli", NULL, "unknown run mode");
    legacy_kernel *k = j.kernels;
    for (int i = 0; i < 3; i++) {
        k->grid[i] = dimension(argv[7 + i]);
        k->block[i] = dimension(argv[10 + i]);
    }
    j.cfg.displaced = (int)integer(argv[14], 0, 1, 10);
    j.cfg.graph = (int)integer(argv[15], 0, 1, 10);
    j.cfg.warmup = (uint32_t)integer(argv[16], 0, INT_MAX, 10);
    j.cfg.trials = j.cfg.checks = dimension(argv[17]);
    size_t bytes = integer(argv[18], 0, SIZE_MAX - 2 * CANARY_BYTES - 256, 10);
    j.ctx = init_device((int)j.cfg.device, &j.dev);
    legacy_load(j.dev, k, argv[4], argv[5], (unsigned)integer(argv[13], 0, INT_MAX, 10));
    legacy_args(&j, bytes, argc, argv, 20);
    prepare_job(&j, argv[3]);
    return execute(&j);
}

static int cmd_bench_ab(int argc, char **argv) {
    if (argc < 17) die("cli", NULL, "not enough arguments for bench-ab");
    job j = {.out_dir = -1};
    j.cfg.device = (uint32_t)integer(argv[2], 0, INT_MAX, 10);
    j.cfg.displaced = (int)integer(argv[13], 0, 1, 10);
    uint32_t groups = dimension(argv[14]), iters = dimension(argv[15]);
    unsigned smem = (unsigned)integer(argv[12], 0, INT_MAX, 10);
    j.ctx = init_device((int)j.cfg.device, &j.dev);
    for (int i = 0; i < 2; i++) {
        legacy_kernel *k = j.kernels + i;
        int offset = 4 + 4 * i;
        k->grid[0] = dimension(argv[offset + 2]);
        k->block[0] = dimension(argv[offset + 3]);
        k->grid[1] = k->grid[2] = k->block[1] = k->block[2] = 1;
        legacy_load(j.dev, k, argv[offset], argv[offset + 1], smem);
    }
    legacy_args(&j, integer(argv[16], 0, SIZE_MAX - 2 * CANARY_BYTES - 256, 10), argc, argv, 17);
    prepare_job(&j, argv[3]);
    for (int v = 0; v < 2; v++) {
        j.variant = v;
        for (int i = 0; i < 8 && passed(&j); i++) trial_run(&j, 0, 1, 0);
    }
    double *samples[2] = {allocate(groups, sizeof(double)), allocate(groups, sizeof(double))};
    uint32_t done = 0;
    for (uint32_t g = 0; g < groups && passed(&j); g++) {
        for (int s = 0; s < 2 && passed(&j); s++) {
            j.variant = (int)(g & 1) ^ s;
            double sum = 0;
            for (uint32_t i = 0; i < iters && passed(&j); i++) sum += trial_run(&j, 1, 1, i);
            samples[j.variant][g] = sum / iters;
        }
        if (passed(&j)) done++;
    }
    finish_job(&j);
    print_verdict(&j, "bench_ab");
    printf(",\"groups\":%u", done);
    print_samples("a_ms", samples[0], done);
    print_samples("b_ms", samples[1], done);
    puts("}");
    free(samples[0]);
    free(samples[1]);
    free(j.mem);
    return passed(&j) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) die("cli", NULL, "usage: aasm_run <exec|probe|canary|ipc-serve|run|eval|bench-ab> ...");
    if (!strcmp(argv[1], "exec")) return cmd_exec(argc, argv);
    if (!strcmp(argv[1], "canary") && argc >= 4) return cmd_canary(atoi(argv[2]), argv[3]);
    if (!strcmp(argv[1], "probe")) {
        if (argc != 4 && !(argc == 6 && !strcmp(argv[4], "--soak-ms")))
            die("cli", NULL, "probe DEVICE CUBIN [--soak-ms N]");
        unsigned soak_ms = argc == 6 ? (unsigned)integer(argv[5], 0, 60000, 10) : 0;
        return cmd_probe((int)integer(argv[2], 0, INT_MAX, 10), argv[3], soak_ms);
    }
    if (!strcmp(argv[1], "ipc-serve") && argc >= 5)
        return cmd_ipc_serve(atoi(argv[2]), integer(argv[3], 1, SIZE_MAX, 10),
                             (uint32_t)integer(argv[4], 0, UINT32_MAX, 0));
    if (!strcmp(argv[1], "eval") || !strcmp(argv[1], "run")) return cmd_eval(argc, argv);
    if (!strcmp(argv[1], "bench-ab")) return cmd_bench_ab(argc, argv);
    die("cli", NULL, "unknown command or missing arguments");
}
