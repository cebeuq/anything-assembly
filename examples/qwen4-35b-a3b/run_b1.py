"""Load the Qwen4-35B-A3B engine from Python and decode one token at a time (B=1, no drafter).

    python run_b1.py                     # three prompts and a 256-token benchmark on libqwen4_spec.so
    python run_b1.py --legacy [--bf16]   # the same on the older single-mode libqwen4_engine.so

Shared by test_spec.py, run_qa_eval.py and run_full_bench.py: file locations (QWEN4_* environment variables), the
tokenizer, format_prompt, and the two ctypes wrappers.
"""
import argparse
import ctypes
import importlib.util
import json
import math
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.environ.get("QWEN4_MODELS_DIR", os.path.expanduser("~/models"))
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.join(MODELS_ROOT, "qwen4-35b-a3b-hyperqwen"))
ARENA_BIN = os.environ.get("QWEN4_ARENA_BIN", os.path.join(MODELS_ROOT, "qwen4_sm86_arena.bin"))
MANIFEST = os.environ.get("QWEN4_MANIFEST", os.path.join(MODELS_ROOT, "qwen4_sm86_manifest.json"))
PLE_FILE = f"{MODEL_DIR}/ple-ngram.safetensors"
CORE_CUBIN = os.path.join(HERE, "kernels_core_sm86.cubin")
OPS_CUBIN = os.path.join(HERE, "kernels_ops_sm86.cubin")
BATCH_CUBIN = os.path.join(HERE, "kernels_batch_sm86.cubin")
LIB_PATH = os.path.join(HERE, "libqwen4_engine.so")
LIB_SPEC = os.path.join(HERE, "libqwen4_spec.so")

SPEC_RESERVE = 8             # q4s_generate reserves space for speculative verification
DEFAULT_MAX_SEQ = 8192 + 512 + SPEC_RESERVE
EOS_IDS = (248044, 248046)    # <|endoftext|>, <|im_end|>
VOCAB_SIZE = 248320


# ---------------------------------------------------------------- tokenizer and prompts

def load_tokenizer():
    import types
    pkg = types.ModuleType("qwen4_tok_pkg")
    pkg.__path__ = [MODEL_DIR]
    sys.modules["qwen4_tok_pkg"] = pkg
    spec = importlib.util.spec_from_file_location("qwen4_tok_pkg.tokenization_qwen4", f"{MODEL_DIR}/tokenization_qwen4.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qwen4_tok_pkg.tokenization_qwen4"] = mod
    spec.loader.exec_module(mod)
    return mod.Qwen4Tokenizer.from_pretrained(MODEL_DIR)


def flat_ids(ids):
    """Token ids as a plain list of int, from a list, a nested list of one row, a tensor or a BatchEncoding."""
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    ids = list(ids)
    if len(ids) == 1 and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    if not all(isinstance(i, int) for i in ids):
        raise TypeError(f"expected token ids, got {ids[:4]!r}")
    return ids


def format_prompt(tok, user_msg, thinking=False):
    """The chat prompt of one user message, from the model's own template.

    The template encodes the message as plain text, so a "</think>" or "<|im_end|>" inside it stays text and never
    becomes a control token (tok.encode of a hand-written prompt would turn it into one)."""
    return flat_ids(tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=thinking))


def encode_plain(tok, text):
    """Token ids of text in which nothing is a control token. add_special_tokens=False does not do this."""
    return flat_ids(tok.encode(text, allow_special_tokens=False))


# ---------------------------------------------------------------- arena and checkpoint

def load_manifest():
    with open(MANIFEST) as f:
        return json.load(f)


def read_ple_scale(manifest=None):
    """Scale of the n-gram embedding, as the packer stored it in the arena (one float32)."""
    e = (manifest or load_manifest())["entries"].get("ple.scale")
    if e is None:
        raise RuntimeError(f"{MANIFEST} has no ple.scale: pack the arena again with pack_weights.py")
    with open(ARENA_BIN, "rb") as f:
        f.seek(e["offset"])
        return check_ple_scale(struct.unpack("<f", f.read(4))[0], "the arena's ple.scale")


def check_ple_scale(v, what):
    if not (math.isfinite(v) and v > 0):
        raise RuntimeError(f"{what} is {v}, expected a finite positive number")
    return v


def get_ple_offsets():
    with open(PLE_FILE, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    base = 8 + hlen
    offs = []
    for i in range(128):
        k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        offs.append(base + hdr[k]["data_offsets"][0])
    return offs


def arena_args(manifest):
    """(names, offsets, count) of the arena's tensors as ctypes arrays."""
    names = [k.encode() for k in manifest["entries"]]
    offs = [e["offset"] for e in manifest["entries"].values()]
    return (ctypes.c_char_p * len(names))(*names), (ctypes.c_uint64 * len(offs))(*offs), len(names)


def check_room(prompt_len, max_new, max_seq, mode=0):
    """Check the same capacity bound as q4s_generate, including the speculative reserve."""
    reserve = SPEC_RESERVE if mode != 0 else 0
    if prompt_len < 1 or max_new < 1 or prompt_len + max_new + reserve > max_seq:
        raise ValueError(f"need a positive prompt and generation length with {prompt_len} prompt + "
                         f"{max_new} new + {reserve} reserved <= max_seq={max_seq}")


def int32s(ids):
    return (ctypes.c_int32 * len(ids))(*ids)


# ---------------------------------------------------------------- libqwen4_spec.so

class SpecStats(ctypes.Structure):
    _fields_ = [
        ("total_tokens", ctypes.c_int),
        ("verify_steps", ctypes.c_int),
        ("total_drafted", ctypes.c_int),
        ("total_accepted", ctypes.c_int),
        ("lookup_steps", ctypes.c_int),
        ("lookup_accepted", ctypes.c_int),
        ("prefill_ms", ctypes.c_float),
        ("decode_ms", ctypes.c_float),
        ("_reserved", ctypes.c_uint8 * 256),   # room for fields a newer library appends
    ]


_P, _I, _F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
_IDS = ctypes.POINTER(ctypes.c_int32)
# name: (result, arguments). REQUIRED is in every libqwen4_spec.so, OPTIONAL came with the prefill rewrite.
REQUIRED = {
    "q4s_create": (_P, [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                        ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_char_p),
                        ctypes.POINTER(ctypes.c_uint64), _I, _F, _I]),
    "q4s_generate": (_I, [_P, _IDS, _I, _I, _I, _I, _I, _I, _IDS, ctypes.POINTER(SpecStats)]),
    "q4s_destroy": (None, [_P]),
}
OPTIONAL = {
    "q4s_set_options": (None, [_P, _I, _I, _I, _I]),   # prefill_fp32, use_fp32_gdn_state, use_sparse_qsa, profile_phases
    "q4s_prefill_eval_nll": (_I, [_P, _IDS, _I, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(_F), _IDS]),
    "q4s_get_ple_scale": (_F, [_P]),
    "q4s_get_last_prefill_ms": (_F, [_P]),
    "q4s_check_vram_free_mb": (_F, [_P]),
    "q4s_bench_verify_ms": (_F, [_P, _IDS, _I, _I]),
    "q4s_bench_dflash_ms": (_F, [_P, _I, _I]),
}


class MissingExport(RuntimeError):
    """The loaded library is older than the call needs."""


def bind_exports(lib, path=LIB_SPEC):
    """Set the signatures on lib. Returns the names of the optional exports it has."""
    found = set()
    for name, (res, args) in {**REQUIRED, **OPTIONAL}.items():
        fn = getattr(lib, name, None)
        if fn is None:
            if name in REQUIRED:
                raise MissingExport(f"{path} does not export {name}: rebuild it with build.py")
            continue
        fn.restype, fn.argtypes = res, args
        found.add(name)
    return found - set(REQUIRED)


class SpecEngine:
    """libqwen4_spec.so: mode 0 = no drafter, 1 = MTP, 2 = text lookup only, 3 = DFlash2."""

    def __init__(self, max_seq=DEFAULT_MAX_SEQ, **options):
        if not os.path.exists(LIB_SPEC):
            raise FileNotFoundError(f"{LIB_SPEC} does not exist: run build.py first")
        self.ptr = None
        self.max_seq = max_seq
        self.lib = ctypes.CDLL(LIB_SPEC)
        self.exports = bind_exports(self.lib)
        m = load_manifest()
        self.ple_scale = read_ple_scale(m)
        t0 = time.perf_counter()
        self.ptr = self.lib.q4s_create(
            ARENA_BIN.encode(), m["total_bytes"], CORE_CUBIN.encode(), OPS_CUBIN.encode(), BATCH_CUBIN.encode(),
            PLE_FILE.encode(), (ctypes.c_uint64 * 128)(*get_ple_offsets()), *arena_args(m), self.ple_scale, max_seq)
        if not self.ptr:
            raise RuntimeError("q4s_create failed, see the message above")
        if self.has("q4s_get_ple_scale"):
            used = check_ple_scale(self.lib.q4s_get_ple_scale(self.ptr), "the engine's ple.scale")
            if used != self.ple_scale:
                raise RuntimeError(f"the engine uses ple.scale {used}, the arena has {self.ple_scale}")
        if options:
            self.set_options(**options)
        print(f"Engine loaded in {time.perf_counter()-t0:.2f}s (max_seq={max_seq}, ple.scale={self.ple_scale!r})", flush=True)

    def has(self, name):
        return name in self.exports

    def _need(self, name):
        if not self.has(name):
            raise MissingExport(f"{LIB_SPEC} does not export {name}: rebuild it from the current qwen4_spec_engine.cpp")
        return getattr(self.lib, name)

    def set_options(self, prefill_fp32=0, use_fp32_gdn_state=1, use_sparse_qsa=1, profile_phases=0):
        self._need("q4s_set_options")(self.ptr, int(prefill_fp32), int(use_fp32_gdn_state), int(use_sparse_qsa),
                                      int(profile_phases))

    def generate(self, prompt_ids, max_new=256, mode=0, max_k=6, enable_lookup=1, mtp_vocab_nt=31040):
        """Greedy. Returns (token ids, SpecStats); the first id comes from the prefill, not from a decode step."""
        check_room(len(prompt_ids), max_new, self.max_seq, mode)
        out, st = (ctypes.c_int32 * max_new)(), SpecStats()
        n = self.lib.q4s_generate(self.ptr, int32s(prompt_ids), len(prompt_ids), max_new, mode, max_k, enable_lookup,
                                  mtp_vocab_nt, out, ctypes.byref(st))
        if n < 1 or out[0] < 0:
            raise RuntimeError(f"q4s_generate returned {n} for a prompt of {len(prompt_ids)} tokens")
        return list(out[:n]), st

    def eval_nll(self, ids):
        """(sum of -log p(ids[i] | ids[:i]) for i = 1..len-1 in nats, the top 5 after the last token as [(id, logprob)])."""
        fn = self._need("q4s_prefill_eval_nll")
        if not 2 <= len(ids) < self.max_seq:
            raise ValueError(f"{len(ids)} tokens: the NLL needs 2 to {self.max_seq - 1}")
        total, vals, top = ctypes.c_double(), (_F * 5)(), (ctypes.c_int32 * 5)()
        rc = fn(self.ptr, int32s(ids), len(ids), ctypes.byref(total), vals, top)
        if rc != 0 or not math.isfinite(total.value):
            raise RuntimeError(f"q4s_prefill_eval_nll returned {rc}, sum {total.value}")
        return total.value, [(int(i), float(v)) for i, v in zip(top, vals)]

    def last_prefill_gpu_ms(self):
        """CUDA-event time of the last prefill."""
        return float(self._need("q4s_get_last_prefill_ms")(self.ptr))

    def vram_free_mb(self):
        """Free GPU memory in MiB."""
        return float(self._need("q4s_check_vram_free_mb")(self.ptr))

    def close(self):
        if self.ptr:
            self.lib.q4s_destroy(self.ptr)
            self.ptr = None


# ---------------------------------------------------------------- libqwen4_engine.so (older, one mode)

class Qwen4EnginePy:
    def __init__(self, max_seq=DEFAULT_MAX_SEQ, use_bf16_gdn_state=False):
        self.ptr = None
        self.max_seq = max_seq
        self.lib = ctypes.CDLL(LIB_PATH)
        self.lib.q4_create.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int
        ]
        self.lib.q4_create.restype = ctypes.c_void_p
        self.lib.q4_reset.argtypes = [ctypes.c_void_p]
        self.lib.q4_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        self.lib.q4_prefill.restype = ctypes.c_int32
        self.lib.q4_generate.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
        ]
        self.lib.q4_generate.restype = ctypes.c_int
        self.lib.q4_bench_steps.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)]
        self.lib.q4_bench_steps.restype = ctypes.c_float
        self.lib.q4_destroy.argtypes = [ctypes.c_void_p]

        m = load_manifest()
        t0 = time.perf_counter()
        self.ptr = self.lib.q4_create(
            ARENA_BIN.encode(), m["total_bytes"], CORE_CUBIN.encode(), OPS_CUBIN.encode(),
            PLE_FILE.encode(), (ctypes.c_uint64 * 128)(*get_ple_offsets()), *arena_args(m),
            read_ple_scale(m), max_seq, 1 if use_bf16_gdn_state else 0)
        print(f"Engine loaded & CUDA Graph captured in {time.perf_counter() - t0:.2f}s (bf16_gdn={use_bf16_gdn_state})", flush=True)

    def generate(self, prompt_ids, max_new=128):
        check_room(len(prompt_ids), max_new, self.max_seq)
        out_arr = (ctypes.c_int32 * max_new)()
        ms = ctypes.c_float(0.0)
        t0 = time.perf_counter()
        n = self.lib.q4_generate(self.ptr, int32s(prompt_ids), len(prompt_ids), max_new, out_arr, ctypes.byref(ms))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return [out_arr[i] for i in range(n)], ms.value, wall_ms

    def bench_steps(self, prompt_ids, n_steps=128):
        check_room(len(prompt_ids), n_steps, self.max_seq)
        self.lib.q4_reset(self.ptr)
        tok0 = self.lib.q4_prefill(self.ptr, int32s(prompt_ids), len(prompt_ids))
        out_arr = (ctypes.c_int32 * n_steps)()
        t0 = time.perf_counter()
        gpu_ms = self.lib.q4_bench_steps(self.ptr, n_steps, out_arr)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return [tok0] + [out_arr[i] for i in range(n_steps)], gpu_ms, wall_ms

    def close(self):
        if self.ptr:
            self.lib.q4_destroy(self.ptr)
            self.ptr = None


# ---------------------------------------------------------------- command line

def golden_check(run):
    """Compare with the answer ref_qwen4.py saved, if there is one."""
    path = os.path.join(HERE, "golden_ref.pt")
    if not os.path.exists(path):
        print("golden_ref.pt not found: run ref_qwen4.py to compare with the reference model")
        return
    import torch
    g = torch.load(path, map_location="cpu", weights_only=False)
    ids = flat_ids(g["prompt_ids"])
    want = flat_ids(g["gen_ids"])
    got = run(ids, max(len(want), 2))[0][:len(want)]
    same = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
    print(f"Reference answer: {same} of {len(want)} tokens equal" + ("" if same == len(want) else f"; ref={want} got={got}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ)
    ap.add_argument("--legacy", action="store_true", help="use libqwen4_engine.so")
    ap.add_argument("--bf16", action="store_true", help="with --legacy: keep the GDN state in BF16")
    args = ap.parse_args()
    if args.bf16 and not args.legacy:
        ap.error("--bf16 needs --legacy")
    tok = load_tokenizer()
    if args.legacy:
        eng = Qwen4EnginePy(max_seq=args.max_seq, use_bf16_gdn_state=args.bf16)

        def run(ids, max_new):
            out, ms, _ = eng.generate(ids, max_new=max_new)
            return out, ms
    else:
        eng = SpecEngine(max_seq=args.max_seq)

        def run(ids, max_new):
            out, st = eng.generate(ids, max_new=max_new, mode=0, max_k=1, enable_lookup=0)
            return out, st.decode_ms

    def rate(out, ms):
        n = len(out) - 1   # the first token comes from the prefill
        return f"{n} decode steps in {ms:.1f} ms = {ms / n:.3f} ms/token = {n / ms * 1000:.1f} tok/s" if n > 0 and ms > 0 else "no decode step"

    golden_check(run)
    out, ms = run(format_prompt(tok, "Explain what a mixture-of-experts layer does, in two sentences."), 128)
    print(f"\n{tok.decode([t for t in out if t not in EOS_IDS])}\n  {rate(out, ms)}")

    essay = format_prompt(tok, "Write a detailed essay on the history of GPUs and parallel computing.")
    run(essay, 32)   # warm up
    out, ms = run(essay, 256)
    print(f"\nEssay: {rate(out, ms)}\n  {tok.decode(out[:40])!r}")
    if args.legacy:
        _, gpu_ms, wall_ms = eng.bench_steps(essay, n_steps=256)
        print(f"Essay, steps launched back to back: {gpu_ms / 256:.3f} ms/token on the GPU = {256000 / gpu_ms:.1f} tok/s (wall {wall_ms:.1f} ms)")
    eng.close()


if __name__ == "__main__":
    main()
