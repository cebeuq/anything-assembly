# Architecture

`anything-assembly` (`aasm` `v0.5.0`) separates **agent control, PyTorch tracing, and drop-in runtime loading** (zero-dependency Python + `libaasm.so`) from **trusted hardware execution** (either a zero-Docker bare-metal worker via `aasm worker start` or an isolated Docker worker running the pure-C `aasm_run` CUDA Driver API engine).

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Agent / Developer Host or PyTorch Process                              │
│                                                                         │
│  CLI (`aasm`)    ──┐   Tracer (`trace.py`: torch.export -> FX -> hooks) │
│  MCP (17 tools)  ──┼─► Roofline Planner (`ingest.py`) & Playbooks       │
│  PyTorch Runtime ──┘   Drop-In Patcher (`runtime.py` -> `libaasm.so`)   │
│                        Ed25519 Verifier (`crypto.py`, `pack.py`)        │
│                        Evidence Store (`.aasm/runs/`) & Transport       │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ JSON over HTTP (+ Bearer Auth / SSH tunnel)
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Trusted GPU Worker (`aasm worker start` bare-metal OR Docker)          │
│                                                                         │
│  • Capability Tiers 0..3 (Linux & WSL2, auto-builds `aasm_run`/`libaasm`)│
│  • Shared Native C Engine (`runner/libaasm.c` + `runner/aasm_run.c`):   │
│      - `dlopen("libcuda.so.1")` (zero CUDA/PyTorch link deps)           │
│      - `aasm-exec/1` multi-buffer, multi-launch, stateful, TMA, Graph   │
│  • Bulletproof Referee (`worker/referee.py`, `contracts.py`, `sign.py`):│
│      - 7 explicit stage verdicts (`PASS`/`FAIL`/`SKIPPED`/`ERROR`)      │
│      - Byte-complete 2-fill poison + randomized 4 KiB guard canaries    │
│      - Single hashed launch plan + read-only input hashing              │
│      - Hidden adversarial sweep + `compute-sanitizer` + compute/BW SOL  │
│      - RFC 8032 Ed25519 signed claims (`aasm-claim/1`) & `.aasm-pack`   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 1. Control Plane & Transport (`client.py`, `cli.py`, `mcp_server.py`)

- **Zero runtime dependencies:** Every local module (`cli.py`, `client.py`, `setup_wizard.py`, `evidence.py`, `ingest.py`, `mcp_server.py`, `crypto.py`, `pack.py`, `contracts.py`, `runtime.py`, `trace.py`, `bare_metal.py`, and everything in `primitives/`, including `primitives/prefill/`) uses only the Python 3.11+ standard library. `trace.py` and `runtime.py` work on your PyTorch modules, and import PyTorch only when you call them.
- **Transport resolution order (`resolve_worker_connection`):**
  1. `AASM_WORKER_URL` — direct HTTP connection to an existing worker.
  2. `AASM_SSH_HOST` — ephemeral local SSH port forward (`AASM_TUNNEL_PORT` → `AASM_REMOTE_PORT`, defaults `17420 → 7420`).
  3. Local worker fallback — `http://127.0.0.1:7420`, with actionable setup hints if unreachable.
- **No hardcoded infrastructure:** GPUs are discovered dynamically via `nvidia-smi` (`detect_local_gpus()` locally and `devices="auto"` on the worker).

---

## 2. Roofline Planner (`ingest.py`)

Before emitting a single instruction, `aasm ingest` (or MCP `aasm_ingest_model`) ingests either a built-in preset (`qwen3.5-0.8b`, `dinov2-vit-b14`, `llama-3-8b`, `qwen3-1.7b`, `ergo-1.1t`, `qwen4-35b-a3b`), a Hugging Face `config.json`, or a custom architecture JSON and computes:

- Active vs. total parameters and active FLOPs per step (`tok` or `img`).
- Compulsory DRAM bytes across three lanes: **BF16**, **BF12 (100% lossless 12-bit)**, and **W4A16**.
- Arithmetic intensity vs. the selected GPU's FP32-acc, FP16-acc, FP8, and FP4 ridge points across **12 built-in GPU profiles**: `rtx3060`, `rtx3090`, `a100-40g`, `a100-80g`, `cmp170hx`, `rtx4090`, `l40s`, `h100-pcie`, `h100`, `h200`, `rtx5090`, `b200` (plus convenience aliases).
- Dominant bottleneck diagnosis (`memory-bound` vs. `compute-bound`) and the recommended **R0–R6** rung plus exact `anything_assembly.primitives` and `guidance` playbooks (`arch/sm80`, `arch/sm86`, `arch/sm89`, `arch/sm90`, `arch/sm100`, `arch/sm120`) to load next.

---

## 3. Retained Evidence Pages (`.aasm/runs/`)

Modeled on `rea` Evidence Pages, `evidence.py` persists structured run artifacts under `<root>/.aasm/runs/` (override root with `AASM_ROOT` or `--root`):

- `save_run(kind, payload)` records builds, evaluations, ingests, SASS profiles, and hardware probes with a deterministic `run_id`, section index, and compact summary.
- `list_runs()` lists recent runs newest-first (filterable by `kind`).
- `read_run(run_id, section=..., offset=..., limit=...)` returns a compact overview when `section=None`, or paginated slices (`total`, `returned`, `has_more`, `next_offset`) of large arrays (such as disassembled SASS instructions or shape sweeps) so coding agents inspect only what they need without blowing their context budget.

---

## 4. Trusted Referee & Anti-Cheat Isolation

The agent **never edits** the referee harness, timing loop, or tolerance contract. Inside the GPU worker:

1. **Pure-C Driver Runner (`runner/aasm_run.c`):** Links only `libc`, `libdl`, `libpthread` and `libm`, and opens `libcuda.so.1` with `dlopen` at run time. Eliminates Python overhead from timed loops using `cuEventElapsedTime` and optional CUDA Graph replay.
2. **CUDA IPC Fixture Custody:** Reference fixtures stay resident in GPU memory across disposable candidate subprocesses, allowing illegal-memory-access crashes to recover in `<250 ms` with zero PCIe reload.
3. **Output & Input Integrity:** Every byte of an output buffer is prefilled with a poison pattern, in two runs with two different patterns, so bytes the kernel never wrote are found. Output buffers are also bracketed by randomized 4 KiB canary guard zones; input buffers are hashed before and after launch to catch silent input corruption.
4. **Adversarial Verification:** Hidden non-power-of-2 shapes (`1, 7, 15, 17, 31, 33, 127, 129, 1025`), zeros, outliers, subnormals, two-run determinism checks, and `compute-sanitizer` (`memcheck` / `racecheck`).
5. **Physics Lie Detector:** Any timing implying DRAM bandwidth or Tensor Core throughput `> 1.05×` the empirically probed hardware ceiling (`aasm hw probe`) is automatically marked `physics_ok: false` and rejected.

---

## 5. Two Strict Math Lanes

| Lane | Contract | Examples | Verification Gate |
|---|---|---|---|
| **`same-math`** | Bit-exact or strict FP32-accumulation numerical equivalence to the reference model. | 12-bit MMA-native lossless BF16 (`0` bit diffs), strict FP32-acc `HMMA.F32` ViT GEMMs (`cos_sim = 0.999999`), dependency-preserving SASS control-code patching. | Exact bit match or strict `max_abs` / `cos_sim ≥ 0.99999` + exact greedy token match. |
| **`contract-fork`** | Explicitly opted-in change to weight precision, activation dtype, or accumulation precision. | `W4A16` (`Q4_g128`) decode megakernels, GeForce full-rate `HMMA.F16` accumulation, Hopper/Ada `FP8`. | Must pass end-to-end model quality gates (perplexity delta, cosine similarity, coherent generation). Degraded checkpoints are rejected. |

---

## 6. Reusable PTX & SASS Primitives (`src/anything_assembly/primitives/`)

| Module | Capability |
|---|---|
| `ptx_mma.py` | Multi-SM (`28..256` CTAs) `mma.sync.aligned.m16n8k16` W4A16 GEMMs (`lop3.b32` + `0x6400`), Split-K hardware L2 `red.global.add.f32`, Tree-Masked Full Attention, ping-pong Gated DeltaNet state commits, and 248K Tensor Core LM heads. |
| `lossless_bf16.py` | Proven 100.000% bit-exact 12-bit MMA-native BF16 packing (`FP16(16*w)/16` theorem across all 3,840 in-range states + CSR escapes) and 1-instruction `0x6400` `prmt.b32` Q8 unpack for Cauchy-Schwarz exact BF16 argmax. |
| `vit_mma.py` | Multi-arch (`sm_80`–`sm_120a`) `128×64×32` and `128×128×32` 3-stage `cp.async` XOR-swizzled `ldmatrix.x4` + `mma.sync` ViT GEMMs with fused epilogues (QKV scatter, exact `erf` GELU, LayerScale+Residual), pure-PTX FlashAttention-2, and 1-pass warp LayerNorm. |
| `arch_kernels.py` | Native generation-specific PTX emitters verified on live silicon: Ada/Hopper/Blackwell FP8 (`m16n8k32` probe & tiled GEMM), Hopper `sm_90a` `wgmma.mma_async` (FP16/FP8) + TMA `cp.async.bulk` + `mbarrier`, Blackwell consumer `sm_120a` block-scaled NVFP4 (`OMMA.SF`, `scale_vec::4X`), and Blackwell datacenter `sm_100a` 5th-gen `tcgen05` TMEM (`UTCATOMSWS`/`STTM`/`LDTM`) + `tcgen05.mma` (`UTCHMMA`/`UTCQMMA`). |
| `sass_hmma.py` | Zero-dependency ELF64 `.cubin` `.text.*` parser supporting both CUDA ELF ABI ≤7 (`sm_75`–`sm_90a`) and Blackwell Mercury/Capmerc ABI 8 (`sm_100a` / `sm_120a`), 23-bit Ampere/Ada control-word decoder/encoder (`stall`, `yield`, `wr_bar`, `rd_bar`, `wait`, `reuse`), `nvdisasm` HMMA profiler, and arch-guarded in-place binary schedule patcher (refuses unverified Hopper/Blackwell control words). |
