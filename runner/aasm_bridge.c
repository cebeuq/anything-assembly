/*
 * aasm_bridge.c — Ultra-thin zero-copy CUDA Driver API launcher for PyTorch/C++ drop-in.
 * Links ONLY against libcuda.so.1. Accepts PyTorch tensor.data_ptr() (CUdeviceptr) and
 * torch.cuda.current_stream().cuda_stream (CUstream) directly — CUDA Graph capturable!
 */
#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    CUmodule mod;
    CUfunction fn;
    int regs;
    int static_smem;
    int local_bytes;
} AasmKernel;

static int g_init = 0;
static void ensure_init(void) {
    if (!g_init) {
        cuInit(0);
        g_init = 1;
    }
}

void *aasm_load_cubin(const char *cubin_path, const char *entry_name, int *out_err) {
    ensure_init();
    FILE *f = fopen(cubin_path, "rb");
    if (!f) { if (out_err) *out_err = -1; return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f); free(buf); if (out_err) *out_err = -2; return NULL;
    }
    fclose(f);

    AasmKernel *k = (AasmKernel *)calloc(1, sizeof(AasmKernel));
    CUresult r = cuModuleLoadData(&k->mod, buf);
    free(buf);
    if (r != CUDA_SUCCESS) { free(k); if (out_err) *out_err = (int)r; return NULL; }
    r = cuModuleGetFunction(&k->fn, k->mod, entry_name);
    if (r != CUDA_SUCCESS) { cuModuleUnload(k->mod); free(k); if (out_err) *out_err = (int)r; return NULL; }

    cuFuncGetAttribute(&k->regs, CU_FUNC_ATTRIBUTE_NUM_REGS, k->fn);
    cuFuncGetAttribute(&k->static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, k->fn);
    cuFuncGetAttribute(&k->local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, k->fn);
    if (out_err) *out_err = 0;
    return (void *)k;
}

int aasm_set_optin_smem(void *handle, int smem_bytes) {
    AasmKernel *k = (AasmKernel *)handle;
    return (int)cuFuncSetAttribute(k->fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
}

void aasm_get_attrs(void *handle, int *regs, int *static_smem, int *local_bytes) {
    AasmKernel *k = (AasmKernel *)handle;
    if (regs) *regs = k->regs;
    if (static_smem) *static_smem = k->static_smem;
    if (local_bytes) *local_bytes = k->local_bytes;
}

int aasm_launch(
    void *handle,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem_bytes,
    uint64_t stream_handle,
    void **kernel_params
) {
    AasmKernel *k = (AasmKernel *)handle;
    CUstream st = (CUstream)(uintptr_t)stream_handle;
    return (int)cuLaunchKernel(k->fn, gx, gy, gz, bx, by, bz, smem_bytes, st, kernel_params, NULL);
}

void aasm_unload(void *handle) {
    if (!handle) return;
    AasmKernel *k = (AasmKernel *)handle;
    cuModuleUnload(k->mod);
    free(k);
}
