#ifndef AASM_ABI_H
#define AASM_ABI_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AASM_ABI_VERSION 1
typedef struct aasm_plan_v1 aasm_plan_v1;
typedef struct aasm_binding_v1 aasm_binding_v1;
typedef struct {
    const void *data;
    uint64_t size;
} aasm_image_v1;
typedef struct {
    uint64_t device_ptr;
    uint64_t capacity_bytes;
} aasm_span_v1;

enum {
    AASM_OK = 0,
    AASM_E_ABI = -1,
    AASM_E_DRIVER = -2,
    AASM_E_CONTEXT = -3,
    AASM_E_SPEC = -4,
    AASM_E_TARGET = -5,
    AASM_E_BINDING = -6,
    AASM_E_CAPTURE = -7,
    AASM_E_CUDA = -8
};

uint32_t aasm_abi_version(void);
/* Pass aasm-exec/1 with optional run. Images follow plan.images in order.
 * The current CUDA context must stay alive for the lifetime of the plan. */
int32_t aasm_plan_create_v1(const void *program_json, size_t json_bytes,
                            const aasm_image_v1 *images, uint32_t image_count,
                            aasm_plan_v1 **out);
/* Caller-owned spans in lexical order, contract buffers first, then scratch.
 * A binding retains its plan. Use separate storage for concurrent sequences. */
int32_t aasm_bind_v1(aasm_plan_v1 *plan, const aasm_span_v1 *spans,
                     uint32_t count, aasm_binding_v1 **out);
/* Asynchronous. Keep the binding and spans alive through completion of all
 * outstanding work and destruction of all graphs which reference them. */
int32_t aasm_enqueue_v1(const aasm_binding_v1 *binding, uintptr_t stream);
void aasm_binding_destroy_v1(aasm_binding_v1 *binding);
void aasm_plan_destroy_v1(aasm_plan_v1 *plan);
const char *aasm_last_error_v1(void);

#ifdef __cplusplus
}
#endif
#endif
