# Quickstart

`anything-assembly` (`aasm`) has **zero third-party runtime dependencies** on the client side (Python 3.11+ stdlib only). You can run roofline planning, PTX/SASS primitive verification, local `.cubin` ELF profiling, and Evidence Pages on any CPU-only laptop, then attach a local or remote NVIDIA GPU worker whenever you want to compile, sanitize, and benchmark live kernels.

---

## 1. Install

```bash
git clone https://github.com/cebeuq/anything-assembly.git
cd anything-assembly
uv sync
source .venv/bin/activate
aasm --help
```

---

## 2. Configure Your Coding Agent (MCP + Skill)

`aasm setup` detects installed coding-agent configs (`claude`, `cursor`, `codex`, `generic`) and safely merges the `anything-assembly-mcp` server entry without wiping existing servers or keys.

```bash
# Preview changes safely (default dry-run)
aasm setup --dry-run

# Apply MCP config to detected agents AND install the Agent Skill to ~/.agents/skills/anything-assembly/SKILL.md
aasm setup --apply --install-skill

# Target a single client or wire a remote GPU worker directly into the MCP env
aasm setup --apply --client claude --ssh-host user@gpu-box --install-skill
aasm setup --apply --client cursor --worker-url http://127.0.0.1:7420
```

Add `--uvx` if you want the generated MCP config to invoke `uvx --from anything-assembly anything-assembly-mcp`, and `--json` for machine-readable output.

---

## 3. CPU-Only Mode (Planning, Primitives, Playbooks & Local SASS)

No GPU or SSH access is required for planning and offline inspection:

```bash
# List built-in canonical neural network presets
aasm ingest --list-presets

# Compute exact DRAM/FLOP roofline ceilings, ridge ratio, and recommended R0-R6 rung
aasm ingest qwen3.5-0.8b --gpu rtx3060
aasm ingest llama-3-8b --gpu b200
aasm ingest /path/to/huggingface/config.json --gpu rtx5090 --save

# Plan prompt processing (prefill) instead of decode, at a 270 W power limit
aasm ingest qwen4-35b-a3b --gpu rtx3090 --mode prefill --seq-len 8192 --power-limit 270

# Verify built-in multi-arch PTX/SASS theorems & emitters (SM 8.0–12.0a)
aasm primitives --verify

# Browse & load compact microarchitecture/pattern playbooks
aasm guidance --list
aasm guidance arch/sm89
aasm guidance arch/sm100
aasm guidance arch/sm120
aasm guidance patterns/w4a16/marlin

# Profile a local ELF64 .cubin (HMMA/LDSM/LDGSTS counts, stalls, yields, spills)
aasm sass-profile path/to/kernel.cubin --save

# Inspect retained Evidence Pages in .aasm/runs/
aasm runs list
aasm runs show latest
```

---

## 4. GPU Execution Modes

The trusted referee and `ptxas`/`nvdisasm`/`compute-sanitizer` worker runs **directly bare-metal on Linux or WSL2 with zero Docker required**, or inside Docker for stronger process isolation.

### Mode A — Bare-Metal Local GPU Worker (Recommended, Zero Docker)

Check your host's capability tier (`1` driver-only, `2` authoring with `ptxas`, `3` full publish with `nvdisasm` + `compute-sanitizer`) and start the worker directly:

```bash
aasm worker check
aasm worker start --host 127.0.0.1 --port 7420
# Non-loopback bindings require bearer auth:
# aasm worker start --host 0.0.0.0 --port 7420 --token "$AASM_WORKER_TOKEN"

aasm doctor
aasm hw probe --devices auto
# Load the GPU for 350 ms before each compute probe, for the rates it sustains under a power limit
aasm hw probe --devices auto --soak-ms 350
```

`aasm worker start` automatically compiles `aasm_run` and `libaasm.so` into `~/.cache/aasm/bin/` from the bundled C sources (linking only `libc`, `libdl`, `libpthread`, `libm`, and dynamically opening `libcuda.so.1` at runtime).

### Mode B — Isolated Docker GPU Worker

Start the isolated worker container bound to `127.0.0.1:7420`:

```bash
export AASM_CUDA_ARCH=auto        # auto, or sm_80 / sm_86 / sm_89 (default) / sm_90a / sm_100a / sm_120a

docker compose -f docker/compose.worker.yaml up -d --build
aasm doctor
aasm hw probe --devices auto
```

This container sees every GPU on the host; choose GPUs per command with `--devices` or `--device`. To limit the
container itself, use `docker/compose.worker-sm86.yaml` (Ampere `sm_86` only), which reads `AASM_GPU_DEVICES`
(`all`, `0` or `0,1`).

### Mode C — Remote GPU Worker Over SSH Tunnel

Run the worker (bare-metal or Docker) on a remote GPU server bound to `127.0.0.1:7420`, then point your laptop/workstation at it:

```bash
export AASM_SSH_HOST=user@your-gpu-server
aasm doctor
aasm hw probe --devices auto
```

### Mode D — Direct HTTP Worker URL

If the worker is reachable over a private network (set `AASM_WORKER_TOKEN` when bearer auth is enabled):

```bash
export AASM_WORKER_URL=http://127.0.0.1:7420
export AASM_WORKER_TOKEN=your-secret-token
aasm doctor
```

---

## 5. Trace & Drop-In PyTorch Patching (`aasm trace` & `aasm.patch`)

```bash
# Trace any PyTorch model entrypoint, rank hotspots by (t_measured - t_SOL), and emit aasm-contract/1 drafts
# make_model returns (model, inputs) or (model, inputs, kwargs)
aasm trace path/to/model.py:make_model --gpu rtx4090 --save

# Trace prompt processing: make_model gets mode="prefill" if it accepts it, and attention counts as causal
aasm trace my_package.model:make_model --gpu rtx3090 --mode prefill

# Inspect and cryptographically verify a signed .aasm-pack bundle offline (no GPU needed)
aasm pack inspect dit_adaln_sm89.aasm-pack.tar.gz
aasm pack verify dit_adaln_sm89.aasm-pack.tar.gz --trusted-key <pubkey-hex>
```

```python
import anything_assembly as aasm

# Drop a verified .aasm-pack straight into an existing PyTorch nn.Module (safe inside torch.cuda.CUDAGraph)
aasm.patch(
    model,
    pack="dit_adaln_sm89.aasm-pack.tar.gz",
    require_trust="project-verified",
    trusted_pubkeys=["<builder-pubkey-hex>", "<worker-pubkey-hex>"],
)
y = model(x, scale, shift)   # runs native libaasm.so on torch.cuda.current_stream(); falls back cleanly on guard miss
print(aasm.patch_stats(model))
aasm.unpatch(model)          # 100% reversible
```

`pack` also takes a list. Packs for the same module are tried in order, and the first whose guards match the call
runs it, so you can ship one pack per prompt length. `module_path` may be a glob: `layers.*.mlp` patches that block
in every layer.

---

## 6. Verify the Hardware Referee & Build Your First Kernel

```bash
# Confirm byte-identical SASS round-trip and live patched cubin execution
aasm sass-qualify --device 0

# Confirm the anti-cheat referee rejects 100% of deliberately broken/cheating kernels
aasm referee-selftest --device 0

# Assemble a PTX file and inspect registers, spills, ELF arch, and SASS digest
aasm build my_kernel.ptx --arch auto

# Verify & benchmark against a built-in contract or custom Python oracle
aasm eval my_kernel.ptx --entry my_entry --contract fused_silu_mul_f32 --device 0
aasm eval my_kernel.ptx --entry my_entry --contract-file my_oracle.py --device 0

# Profile a kernel with Nsight Compute (falls back gracefully if perf counters are restricted)
aasm ncu my_kernel.ptx --entry my_entry --contract fused_silu_mul_f32 --device 0

# Read back the retained Claim Card cleanly
aasm runs show latest --section claim_card
```
