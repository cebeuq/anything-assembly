#ifndef AASM_EXEC_INTERNAL_H
#define AASM_EXEC_INTERNAL_H
#include "aasm_abi.h"
#include "cuda_min.h"

enum aasm_role { BUF_IN, BUF_OUT, BUF_INOUT, BUF_STATE, BUF_WEIGHT, BUF_SCRATCH };
enum aasm_dtype {
    DT_U8, DT_I8, DT_U16, DT_I16, DT_U32, DT_I32, DT_U64, DT_I64,
    DT_F16, DT_BF16, DT_F32, DT_F64, DT_E4M3FN, DT_E5M2, DT_BOOL
};
enum aasm_mode { RUN_VERIFY, RUN_BENCH, RUN_PUBLISH };
typedef struct {
    char name[65];
    enum aasm_role role;
    enum aasm_dtype dtype;
    uint32_t shape[8], rank, alignment;
    int per_step;
    size_t slice_bytes, bytes;
} aasm_buffer;

typedef struct {
    uint32_t device, warmup, trials, checks;
    enum aasm_mode mode;
    int graph, displaced;
    uint32_t soak_ms, window_ms;  /* 0 = no hot window */
} aasm_run_config;

typedef struct {
    char entry[65];
    int block_threads, registers, static_bytes, local_bytes, active_blocks_per_sm;
    uint32_t dynamic_bytes;
} aasm_launch_info;

typedef struct {
    uint32_t steps, buffer_count, image_count, launch_count;
    char oracle[65], policy[65], target[8];
    char (*images)[65];
    aasm_buffer *buffers;
    struct aasm_launch *launches;
    aasm_run_config run;
} aasm_spec;

/* Parsing and sizing have no CUDA dependency. Free a successful parse once.
 * create_parsed takes ownership of the spec on success only. */
#pragma GCC visibility push(hidden)
int aasm_parse_spec(const void *json, size_t bytes, int require_run, aasm_spec **out);
void aasm_spec_free(aasm_spec *spec);
int aasm_create_parsed(aasm_spec *spec, const aasm_image_v1 *images,
                       uint32_t count, aasm_plan_v1 **out);
int aasm_load_driver(const aasm_cuda **out, int runner);
int aasm_check_launch(CUdevice device, CUfunction fn, const char *entry,
                      const uint32_t block[3], uint32_t smem, int first, aasm_launch_info *info);
void aasm_copy_launch_info(const aasm_spec *spec, aasm_launch_info *dest);
const char *aasm_cuda_error(void);
#pragma GCC visibility pop
#endif
