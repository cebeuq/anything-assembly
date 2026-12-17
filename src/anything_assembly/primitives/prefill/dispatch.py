"""Explicit targets. An accelerated image needs independent validation on its exact SM."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Capability:
    ptx: str
    shared: int
    fp8: bool = False
    accelerator: str | None = None


CAPABILITIES = MappingProxyType({
    "sm_80": Capability("8.0", 163 * 1024),
    "sm_86": Capability("8.0", 99 * 1024),
    "sm_89": Capability("8.4", 99 * 1024, True),
    "sm_90a": Capability("8.4", 227 * 1024, True, "wgmma"),
    "sm_100a": Capability("8.7", 227 * 1024, True, "tcgen05"),
    "sm_120a": Capability("8.7", 99 * 1024, True, "mxf4nvf4"),
})


def capability(target: str) -> Capability:
    if not isinstance(target, str) or target not in CAPABILITIES:
        raise ValueError(f"unsupported prefill target {target!r}")
    return CAPABILITIES[target]


def select_backend(target: str, op: str = "gemm", policy: str = "f32",
                   enabled=(), device_limits=None) -> str:
    """Return a backend name. enabled lists separately qualified native images."""
    cap = capability(target)
    policies = {"gemm": ("f32", "f16_promote", "s32", "fp8_f32", "a4b4_f32"),
                "moe": ("f32", "f16_promote", "s32", "fp8_f32"),
                "attention": ("f32",), "gdn": ("fp32", "tc", "tc_split")}
    if not isinstance(op, str) or op not in policies or policy not in policies[op]:
        raise ValueError(f"unsupported {op} policy {policy}")
    if policy == "fp8_f32" and not cap.fp8:
        raise ValueError("FP8 MMA requires sm_89 or later")
    if isinstance(enabled, Mapping):
        if any(type(v) is not bool for v in enabled.values()):
            raise ValueError("enabled must map backend names to booleans")
        requested = enabled
        enabled = {key for key, use in requested.items() if use}
    elif isinstance(enabled, (tuple, list, set, frozenset)):
        requested = enabled
    else:
        raise ValueError("expected a collection of enabled backend names")
    if any(key not in ("warp", "wgmma", "tcgen05", "mxf4nvf4") for key in requested):
        raise ValueError("unknown backend")
    limits = {} if device_limits is None else device_limits
    if (not isinstance(limits, Mapping) or set(limits) - {"shared", "threads"}
            or any(type(v) is not int or v <= 0 for v in limits.values())):
        raise ValueError("device limits require positive shared bytes and threads")
    threads, shared = limits.get("threads", 1024), min(cap.shared, limits.get("shared", cap.shared))
    if threads < 32:
        raise ValueError("a warp needs at least 32 threads")
    if policy == "a4b4_f32":
        if cap.accelerator != "mxf4nvf4" or "mxf4nvf4" not in enabled or shared < 41472 or threads < 256:
            raise ValueError("no qualified block-scaled A4/B4 image")
        return "mxf4nvf4"
    if op == "gemm" and policy in ("f32", "fp8_f32") and threads >= 128:
        for name, need in (("wgmma", 32784), ("tcgen05", 66560)):
            if cap.accelerator == name and name in enabled and shared >= need:
                return name
    return "warp"
