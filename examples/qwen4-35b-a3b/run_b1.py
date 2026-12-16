import ctypes, json, os, struct, sys, time, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.environ.get("QWEN4_MODELS_DIR", os.path.expanduser("~/models"))
MODEL_DIR = os.environ.get("QWEN4_MODEL_DIR", os.path.join(MODELS_ROOT, "qwen4-35b-a3b-hyperqwen"))
ARENA_BIN = os.environ.get("QWEN4_ARENA_BIN", os.path.join(MODELS_ROOT, "qwen4_sm86_arena.bin"))
MANIFEST = os.environ.get("QWEN4_MANIFEST", os.path.join(MODELS_ROOT, "qwen4_sm86_manifest.json"))
PLE_FILE = f"{MODEL_DIR}/ple-ngram.safetensors"
CORE_CUBIN = os.path.join(HERE, "kernels_core_sm86.cubin")
OPS_CUBIN = os.path.join(HERE, "kernels_ops_sm86.cubin")
LIB_PATH = os.path.join(HERE, "libqwen4_engine.so")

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

class Qwen4EnginePy:
    def __init__(self, max_seq=4096, use_bf16_gdn_state=False):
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

        m = json.load(open(MANIFEST))
        entries = m["entries"]
        names_b = [k.encode() for k in entries.keys()]
        offs = [entries[k]["offset"] for k in entries.keys()]
        c_names = (ctypes.c_char_p * len(names_b))(*names_b)
        c_offs = (ctypes.c_uint64 * len(offs))(*offs)

        ple_offs = get_ple_offsets()
        c_ple_offs = (ctypes.c_uint64 * 128)(*ple_offs)

        t0 = time.perf_counter()
        self.ptr = self.lib.q4_create(
            ARENA_BIN.encode(), m["total_bytes"],
            CORE_CUBIN.encode(), OPS_CUBIN.encode(),
            PLE_FILE.encode(), c_ple_offs,
            c_names, c_offs, len(names_b),
            ctypes.c_float(0.0051), max_seq, 1 if use_bf16_gdn_state else 0
        )
        print(f"Engine loaded & CUDA Graph captured in {time.perf_counter() - t0:.2f}s (bf16_gdn={use_bf16_gdn_state})", flush=True)

    def generate(self, prompt_ids, max_new=128):
        p_arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
        out_arr = (ctypes.c_int32 * max_new)()
        ms = ctypes.c_float(0.0)
        t0 = time.perf_counter()
        n = self.lib.q4_generate(self.ptr, p_arr, len(prompt_ids), max_new, out_arr, ctypes.byref(ms))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return [out_arr[i] for i in range(n)], ms.value, wall_ms

    def bench_steps(self, prompt_ids, n_steps=128):
        self.lib.q4_reset(self.ptr)
        p_arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
        tok0 = self.lib.q4_prefill(self.ptr, p_arr, len(prompt_ids))
        out_arr = (ctypes.c_int32 * n_steps)()
        t0 = time.perf_counter()
        gpu_ms = self.lib.q4_bench_steps(self.ptr, n_steps, out_arr)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return [tok0] + [out_arr[i] for i in range(n_steps)], gpu_ms, wall_ms

    def close(self):
        if self.ptr:
            self.lib.q4_destroy(self.ptr)
            self.ptr = None

def format_prompt(tok, user_msg, thinking=False):
    # Matches HyperQwen / Qwen4 chat template
    if thinking:
        s = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    else:
        s = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(s)

if __name__ == "__main__":
    tok = load_tokenizer()
    golden = torch.load(os.path.join(HERE, "golden_ref.pt"), map_location="cpu", weights_only=False)
    print("Golden keys:", list(golden.keys()))
    use_bf16 = ("--bf16" in sys.argv)
    eng = Qwen4EnginePy(max_seq=4096, use_bf16_gdn_state=use_bf16)

    # Test 1: Golden prompt
    p1 = golden["prompt_ids"] if isinstance(golden["prompt_ids"], list) else golden["prompt_ids"].tolist()
    out1, ms1, w1 = eng.generate(p1, max_new=32)
    print(f"Prompt1 (golden): ref={golden['gen_ids'][:10]} got={out1[:10]}")
    print(f"Prompt1 decoded: {tok.decode(out1)!r}")

    # Test 2: MoE explanation (longer decode)
    p2 = format_prompt(tok, "Explain what a mixture-of-experts layer does, in two sentences.")
    out2, ms2, w2 = eng.generate(p2, max_new=128)
    n_dec = max(len(out2) - 1, 1)
    print(f"Prompt2 ({len(out2)} toks): gpu_ms={ms2:.2f} ({n_dec/(ms2/1000):.1f} tok/s), wall={w2:.2f}ms")
    print(f"Prompt2 text: {tok.decode(out2)}")

    # Test 3: Essay 256-token benchmark (warm)
    p3 = format_prompt(tok, "Write a detailed essay on the history of GPUs and parallel computing.")
    # warmup
    eng.generate(p3, max_new=32)
    out3, ms3, w3 = eng.generate(p3, max_new=256)
    n_dec3 = max(len(out3) - 1, 1)
    print(f"Essay sync-per-tok ({n_dec3} dec steps): gpu_ms={ms3:.2f}ms -> {ms3/n_dec3:.3f} ms/tok = {n_dec3/(ms3/1000):.2f} tok/s | wall={w3:.2f}ms")

    # Test 4: Back-to-back CUDA Graph steps (zero host sync per step, pure GPU time)
    toks4, gpu_ms4, wall_ms4 = eng.bench_steps(p3, n_steps=256)
    print(f"Essay async-graph (256 steps): gpu_ms={gpu_ms4:.2f}ms -> {gpu_ms4/256:.3f} ms/tok = {256/(gpu_ms4/1000):.2f} tok/s | wall={wall_ms4:.2f}ms")
    print(f"Essay preview: {tok.decode(toks4[:60])!r}")
    eng.close()
