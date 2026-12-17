"""anything-assembly (aasm): Trusted GPU referee, drop-in .aasm-pack runtime, and assembly toolkit."""

from . import primitives
from .bare_metal import detect_capability_tier, run_bare_metal_worker
from .crypto import explain_verification, verify_claim
from .pack import build_pack, inspect_pack, load_pack, verify_pack_signatures
from .runtime import patch, patch_stats, unpatch
from .trace import analyze_traced_regions, trace_pytorch_model

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "analyze_traced_regions",
    "build_pack",
    "detect_capability_tier",
    "explain_verification",
    "inspect_pack",
    "load_pack",
    "patch",
    "patch_stats",
    "primitives",
    "run_bare_metal_worker",
    "trace_pytorch_model",
    "unpatch",
    "verify_claim",
    "verify_pack_signatures",
]
