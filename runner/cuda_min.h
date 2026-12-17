#ifndef AASM_CUDA_MIN_H
#define AASM_CUDA_MIN_H
#include <stddef.h>
#include <stdint.h>

/* Linux LP64 Driver API. Keep the version and dlsym spelling together:
 * newer versions of some symbols have different calling conventions. */
typedef int CUresult, CUdevice;
typedef uint64_t CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef struct CUgraph_st *CUgraph;
typedef struct CUgraphNode_st *CUgraphNode;
typedef struct CUgraphExec_st *CUgraphExec;
typedef struct { char bytes[16]; } CUuuid;
typedef struct { char reserved[64]; } CUipcMemHandle;
typedef struct { _Alignas(128) uint64_t opaque[16]; } CUtensorMap;
_Static_assert(sizeof(CUtensorMap) == 128 && _Alignof(CUtensorMap) == 128, "tensor map ABI");

/* CUaccessPolicyWindow_v1 and the common stream / kernel node attribute union. */
typedef struct {
    void *base_ptr;
    size_t num_bytes;
    float hitRatio;
    int hitProp, missProp;
} aasm_window;
typedef union { char pad[64]; aasm_window accessPolicyWindow; } aasm_attr;
_Static_assert(sizeof(aasm_window) == 32 && offsetof(aasm_window, num_bytes) == 8 &&
               offsetof(aasm_window, hitRatio) == 16 && offsetof(aasm_window, hitProp) == 20 &&
               offsetof(aasm_window, missProp) == 24, "LP64 access policy window ABI");
_Static_assert(sizeof(aasm_attr) == 64 && _Alignof(aasm_attr) == 8, "LP64 launch attribute ABI");

enum {
    CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_NOT_FOUND = 500,
    CU_STREAM_NON_BLOCKING = 1, CU_EVENT_DEFAULT = 0,
    CU_STREAM_CAPTURE_MODE_GLOBAL = 0, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR = 82,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 95,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR = 106,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108,
    CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109,
    CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 6,
    CU_ACCESS_PROPERTY_NORMAL = 0, CU_ACCESS_PROPERTY_PERSISTING = 2,
    CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1, CU_GRAPH_NODE_TYPE_KERNEL = 0,
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3,
    CU_FUNC_ATTRIBUTE_NUM_REGS = 4,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8,
    CU_POINTER_ATTRIBUTE_CONTEXT = 1,
    CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0, CU_TENSOR_MAP_DATA_TYPE_UINT16,
    CU_TENSOR_MAP_DATA_TYPE_UINT32, CU_TENSOR_MAP_DATA_TYPE_INT32,
    CU_TENSOR_MAP_DATA_TYPE_UINT64, CU_TENSOR_MAP_DATA_TYPE_INT64,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16, CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT64, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
};

typedef CUresult (*aasm_getproc)(const char *, void **, int, uint64_t);
typedef CUresult (*aasm_getproc_v2)(const char *, void **, int, uint64_t, int *);

#define AASM_CUDA_CORE(X) \
 X(cuInit, 2000, "", (unsigned)) \
 X(cuGetErrorName, 6000, "", (CUresult, const char **)) \
 X(cuGetErrorString, 6000, "", (CUresult, const char **)) \
 X(cuCtxGetCurrent, 4000, "", (CUcontext *)) \
 X(cuCtxGetDevice, 2000, "", (CUdevice *)) \
 X(cuCtxPushCurrent, 4000, "_v2", (CUcontext)) \
 X(cuCtxPopCurrent, 4000, "_v2", (CUcontext *)) \
 X(cuDeviceGetAttribute, 2000, "", (int *, int, CUdevice)) \
 X(cuPointerGetAttribute, 4000, "", (void *, int, CUdeviceptr)) \
 X(cuModuleLoadDataEx, 2010, "", (CUmodule *, const void *, unsigned, int *, void **)) \
 X(cuModuleUnload, 2000, "", (CUmodule)) \
 X(cuModuleGetFunction, 2000, "", (CUfunction *, CUmodule, const char *)) \
 X(cuFuncGetAttribute, 2020, "", (int *, int, CUfunction)) \
 X(cuFuncSetAttribute, 9000, "", (CUfunction, int, int)) \
 X(cuStreamGetCtx, 9020, "", (CUstream, CUcontext *)) \
 X(cuLaunchKernel, 4000, "", (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **))

#define AASM_CUDA_OPTIONAL(X) \
 X(cuOccupancyMaxActiveBlocksPerMultiprocessor, 6050, "", (int *, CUfunction, int, size_t)) \
 X(cuMemsetD8Async, 3020, "", (CUdeviceptr, unsigned char, size_t, CUstream)) \
 X(cuMemsetD32Async, 3020, "", (CUdeviceptr, unsigned, size_t, CUstream)) \
 X(cuMemcpyDtoDAsync, 3020, "_v2", (CUdeviceptr, CUdeviceptr, size_t, CUstream)) \
 X(cuCtxGetLimit, 3010, "", (size_t *, int)) \
 X(cuCtxSetLimit, 3010, "", (int, size_t)) \
 X(cuCtxResetPersistingL2Cache, 11000, "", (void)) \
 X(cuStreamGetAttribute, 11000, "", (CUstream, int, aasm_attr *)) \
 X(cuStreamSetAttribute, 11000, "", (CUstream, int, const aasm_attr *)) \
 X(cuGraphGetNodes, 10000, "", (CUgraph, CUgraphNode *, size_t *)) \
 X(cuGraphNodeGetType, 10000, "", (CUgraphNode, int *)) \
 X(cuGraphKernelNodeSetAttribute, 11000, "", (CUgraphNode, int, const aasm_attr *)) \
 X(cuFuncGetParamInfo, 12040, "", (CUfunction, size_t, size_t *, size_t *)) \
 X(cuFuncGetParamCount, 13020, "", (CUfunction, size_t *)) \
 X(cuFuncLoad, 12040, "", (CUfunction)) \
 X(cuLaunchCooperativeKernel, 9000, "", (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **)) \
 X(cuTensorMapEncodeTiled, 12000, "", (CUtensorMap *, int, uint32_t, void *, const uint64_t *, const uint64_t *, const uint32_t *, const uint32_t *, int, int, int, int))

#define AASM_CUDA_RUNNER(X) \
 X(cuDeviceGet, 2000, "", (CUdevice *, int)) \
 X(cuDeviceGetName, 2000, "", (char *, int, CUdevice)) \
 X(cuDeviceGetUuid, 11040, "_v2", (CUuuid *, CUdevice)) \
 X(cuDeviceTotalMem, 3020, "_v2", (size_t *, CUdevice)) \
 X(cuCtxCreate, 3020, "_v2", (CUcontext *, unsigned, CUdevice)) \
 X(cuCtxDestroy, 4000, "_v2", (CUcontext)) \
 X(cuCtxSynchronize, 2000, "", (void)) \
 X(cuModuleLoadData, 2000, "", (CUmodule *, const void *)) \
 X(cuMemAlloc, 3020, "_v2", (CUdeviceptr *, size_t)) \
 X(cuMemFree, 3020, "_v2", (CUdeviceptr)) \
 X(cuMemGetAddressRange, 3020, "_v2", (CUdeviceptr *, size_t *, CUdeviceptr)) \
 X(cuMemcpyHtoD, 3020, "_v2", (CUdeviceptr, const void *, size_t)) \
 X(cuMemcpyDtoH, 3020, "_v2", (void *, CUdeviceptr, size_t)) \
 X(cuMemsetD32, 3020, "_v2", (CUdeviceptr, unsigned, size_t)) \
 X(cuIpcGetMemHandle, 4010, "", (CUipcMemHandle *, CUdeviceptr)) \
 X(cuIpcOpenMemHandle, 11000, "_v2", (CUdeviceptr *, CUipcMemHandle, unsigned)) \
 X(cuIpcCloseMemHandle, 4010, "", (CUdeviceptr)) \
 X(cuStreamCreate, 2000, "", (CUstream *, unsigned)) \
 X(cuStreamDestroy, 4000, "_v2", (CUstream)) \
 X(cuStreamSynchronize, 2000, "", (CUstream)) \
 X(cuStreamBeginCapture, 10010, "_v2", (CUstream, int)) \
 X(cuStreamEndCapture, 10000, "", (CUstream, CUgraph *)) \
 X(cuGraphInstantiateWithFlags, 11040, "", (CUgraphExec *, CUgraph, unsigned long long)) \
 X(cuGraphLaunch, 10000, "", (CUgraphExec, CUstream)) \
 X(cuGraphExecDestroy, 10000, "", (CUgraphExec)) \
 X(cuGraphDestroy, 10000, "", (CUgraph)) \
 X(cuEventCreate, 2000, "", (CUevent *, unsigned)) \
 X(cuEventRecord, 2000, "", (CUevent, CUstream)) \
 X(cuEventSynchronize, 2000, "", (CUevent)) \
 X(cuEventElapsedTime, 2000, "", (float *, CUevent, CUevent)) \
 X(cuEventDestroy, 4000, "_v2", (CUevent))

typedef struct {
#define FIELD(name, version, suffix, params) CUresult (*name) params;
    AASM_CUDA_CORE(FIELD)
    AASM_CUDA_OPTIONAL(FIELD)
    AASM_CUDA_RUNNER(FIELD)
#undef FIELD
} aasm_cuda;
#endif
