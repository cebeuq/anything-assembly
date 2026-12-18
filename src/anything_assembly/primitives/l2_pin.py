"""Plan a persisting L2 access policy window without loading a CUDA driver."""

from __future__ import annotations

import ctypes
import re
from fractions import Fraction
from textwrap import dedent

CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
# CUaccessProperty, as used by the Driver API and the standalone runner.
CU_ACCESS_PROPERTY_NORMAL = 0
CU_ACCESS_PROPERTY_STREAMING = 1
CU_ACCESS_PROPERTY_PERSISTING = 2

_MIB = 1 << 20
_WINDOW_CAP = 128 * _MIB


class CUaccessPolicyWindow(ctypes.Structure):
    """LP64 accessPolicyWindow member of CUstreamAttrValue (not the entire union)."""

    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


def compute_l2_pin_plan(
    working_set_bytes: int, l2_bytes: int, *, max_persist_frac: float = 0.65, alignment: int = 128,
) -> dict:
    """Budget aligned cache space for a contiguous, possibly unaligned byte range.

    Round the cache budget down and the space needed for the range up. Never
    extend the window past the allocation. Cap one window at 128 MiB here and
    check the actual device limits in the C++ helper. The requested hit ratio
    always uses the full working set. A zero budget disables the policy.
    """
    for name, size in (("working_set_bytes", working_set_bytes), ("l2_bytes", l2_bytes)):
        if type(size) is not int or not 0 <= size < 1 << 64:
            raise ValueError(f"{name} must be a nonnegative 64-bit byte count")
    if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")
    if type(max_persist_frac) not in (float, int) or not 0 <= max_persist_frac <= 1:
        raise ValueError("max_persist_frac must be in [0, 1]")

    # Preserve decimal inputs such as 0.29 even at an exact alignment boundary.
    budget = (l2_bytes * Fraction(str(max_persist_frac))) // alignment * alignment
    window = min(working_set_bytes, _WINDOW_CAP) if budget else 0
    limit = min(budget, (window + alignment - 1) // alignment * alignment)
    ratio = min(1.0, limit / working_set_bytes) if working_set_bytes else 0.0
    if not limit:
        note = "Disabled. All accesses use normal eviction."
    elif window < working_set_bytes:
        note = "Only the window prefix gets a persistence hint. The tail uses normal eviction."
    elif ratio < 1.0:
        note = "A fraction of the window receives persistence priority. Misses use normal eviction."
    else:
        note = "The entire window receives persistence priority. Cache pressure can still evict lines."
    return {
        "persist_limit_bytes": limit,
        "window_bytes": window,
        "hit_ratio": ratio,
        "eviction_note": note,
    }


def emit_cpp_l2_pin_snippet(func_name: str = "aasm_pin_l2_window") -> str:
    """Return a C++17 helper. Call with a current context and an owned stream.

    Pass the plan's persist_limit_bytes, window_bytes and hit_ratio in that order.
    Success changes the context-wide limit and the stream's policy. The caller
    owns their lifetime and should restore both before freeing the allocation.
    """
    if not isinstance(func_name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", func_name):
        raise ValueError("expected a C++ function identifier")
    return dedent("""\
        #include <cuda.h>
        #include <cstddef>

        // On success the caller owns the context limit and stream policy.
        inline bool aasm_pin_l2_window(CUstream stream, CUdeviceptr base_ptr,
                                       std::size_t persist_limit_bytes, std::size_t window_bytes,
                                       float hit_ratio) {
        #if CUDA_VERSION >= 11000
            if (!base_ptr || !persist_limit_bytes || !window_bytes ||
                !(hit_ratio > 0.0f && hit_ratio <= 1.0f)) return false;
            int version = 0, capacity = 0, max_window = 0;
            CUdevice device;
            if (cuDriverGetVersion(&version) != CUDA_SUCCESS || version < 11000 ||
                cuCtxGetDevice(&device) != CUDA_SUCCESS ||
                cuDeviceGetAttribute(&capacity, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
                                     device) != CUDA_SUCCESS || capacity <= 0 ||
                cuDeviceGetAttribute(&max_window, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
                                     device) != CUDA_SUCCESS || max_window <= 0) return false;

            if (window_bytes > std::size_t(max_window)) window_bytes = std::size_t(max_window);
            if (persist_limit_bytes > std::size_t(capacity)) persist_limit_bytes = std::size_t(capacity);
            if (persist_limit_bytes > window_bytes) persist_limit_bytes = window_bytes;
            constexpr auto limit = CU_LIMIT_PERSISTING_L2_CACHE_SIZE;
            std::size_t previous = 0, granted = 0;
            if (cuCtxGetLimit(&previous, limit) != CUDA_SUCCESS ||
                cuCtxSetLimit(limit, persist_limit_bytes) != CUDA_SUCCESS) return false;

            if (cuCtxGetLimit(&granted, limit) == CUDA_SUCCESS && granted) {
                CUstreamAttrValue attr{};
                auto& w = attr.accessPolicyWindow;
                w.base_ptr = reinterpret_cast<void*>(base_ptr);
                w.num_bytes = window_bytes;
                const float available = float(granted) / float(window_bytes);
                w.hitRatio = available < hit_ratio ? available : hit_ratio;
                w.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
                w.missProp = CU_ACCESS_PROPERTY_NORMAL;
                if (cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                         &attr) == CUDA_SUCCESS) return true;
            }
            (void)cuCtxSetLimit(limit, previous);
        #else
            (void)stream; (void)base_ptr; (void)persist_limit_bytes;
            (void)window_bytes; (void)hit_ratio;
        #endif
            return false;
        }
        """).replace("aasm_pin_l2_window", func_name)


def verify_l2_pin_primitives() -> dict:
    """Check the 64-bit ABI, decimal alignment, oversubscription and code generation."""
    size = ctypes.sizeof(CUaccessPolicyWindow)
    offsets = [getattr(CUaccessPolicyWindow, name).offset for name, _ in CUaccessPolicyWindow._fields_]
    abi = size == 32 and offsets == [0, 8, 16, 20, 24] and ctypes.alignment(CUaccessPolicyWindow) == 8
    expected = {6: 4089344, 72: 49073280, 40: 27262976, 50: 34078720}
    plans = {}
    for mib, limit in expected.items():
        plan = compute_l2_pin_plan(2 * mib * _MIB, mib * _MIB)
        plans[mib] = (
            plan["persist_limit_bytes"] == limit and plan["window_bytes"] == min(2 * mib, 128) * _MIB
            and plan["hit_ratio"] == limit / (2 * mib * _MIB)
        )
    cpp = emit_cpp_l2_pin_snippet()
    snippet = all(token in cpp for token in (
        "cuCtxSetLimit(", "CUstreamAttrValue", "cuStreamSetAttribute(", "CU_ACCESS_PROPERTY_PERSISTING",
    ))
    return {"ok": abi and all(plans.values()) and snippet, "abi_bytes": size, "plans_mib": plans, "cpp": snippet}
