# MCP Tool Contract (`anything-assembly-mcp`)

`anything-assembly-mcp` is a zero-dependency stdio JSON-RPC 2.0 Model Context Protocol (MCP) server (`serverInfo.name = "anything-assembly-mcp"`, `version = "0.5.0"`, `protocolVersion = "2024-11-05"`).

## Transport & Protocol Lifecycle

- **Entrypoint:** `anything-assembly-mcp` (or `uvx --from anything-assembly anything-assembly-mcp`)
- **Framing:** Newline-delimited JSON-RPC 2.0 over `stdin` / `stdout`.
- **Supported methods:**
  - `initialize` → returns `protocolVersion`, `capabilities: {"tools": {}}`, and `serverInfo`.
  - `notifications/initialized` (and any `notifications/*` message) → accepted silently with no response.
  - `ping` → returns `{}`.
  - `tools/list` → returns all 17 tools below with full JSON Schemas.
  - `tools/call` → returns `{"content": [{"type": "text", "text": "<json>"}]}`.
- **Error handling:**
  - Unknown JSON-RPC methods return JSON-RPC error `-32601`; malformed JSON returns `-32700`.
  - Unknown tool names, missing arguments, missing files, or unreachable GPU workers **never crash the stdio loop** — they return a standard MCP tool error result (`result.isError = true`) with structured JSON `{"ok": false, "error": "...", "error_type": "...", "tool": "..."}`.
- **Evidence persistence:** Remote GPU tools (`aasm_hw_probe`, `aasm_build`, `aasm_eval`, `aasm_eval_batch`, `aasm_sass_qualify`, `aasm_ncu_profile`, `aasm_exec`) default to `save: true`, storing their outputs under `.aasm/runs/` and returning `evidence_run_id` so agents can paginate large sections later via `aasm_runs_read`.

---

## Tool Index (17 Tools)

| Tool | Execution | Purpose |
|---|---|---|
| `aasm_doctor` | GPU worker | Worker health, CUDA/SASS/`ncu` toolchain versions, profiling perms, disk, GPU canaries |
| `aasm_hw_probe` | GPU worker | Live speed-of-light hardware ceiling probes (DRAM BW, Tensor Core FP16/FP8 TFLOPS, SIMT, launch) |
| `aasm_build` | GPU worker | Assemble PTX via `ptxas` (auto-arch or explicit `sm_80`..`sm_120a`) and return resource, occupancy, and SASS digest |
| `aasm_eval` | GPU worker | Run isolated trusted referee (built-in contract or custom `contract_code` oracle) |
| `aasm_eval_batch` | GPU worker | Parallel multi-candidate PTX evaluation + interleaved ABAB promotion on judge GPU |
| `aasm_sass_qualify` | GPU worker | Verify SASS round-trip & live patched cubin execution (Ampere/Ada 23-bit patching, safe disassembly on Hopper/Blackwell) |
| `aasm_ncu_profile` | GPU worker | Run NVIDIA Nsight Compute (`ncu`) for hardware roofline (% SOL), L1/L2 hit rates, and warp stall breakdown (with Tier-0 fallback) |
| `aasm_exec` | GPU worker | Evaluate a multi-buffer, multi-launch `aasm-exec/1` program (AdaLN, GroupNorm+SiLU, GDN, DINOv2, etc.) and emit an Ed25519-signed Claim Card |
| `aasm_guidance` | Local (zero-dep) | Load compact architecture (`sm80`..`sm120`), ladder, referee, or pattern playbooks |
| `aasm_primitives_verify` | Local (zero-dep) | Run mathematical & multi-arch PTX/SASS codegen self-tests |
| `aasm_ingest_model` | Local (zero-dep) | Neural network roofline analysis & R0–R6 optimization plan across 12 GPUs (RTX 3060 → B200) |
| `aasm_runs_list` | Local (zero-dep) | List retained `.aasm/runs/` Evidence Pages (newest first) |
| `aasm_runs_read` | Local (zero-dep) | Read an Evidence Page overview or paginated section (`offset`/`limit`) |
| `aasm_sass_inspect` | Local (zero-dep) | Detect ELF64 SM arch, decode/patch 23-bit Ampere/Ada control word (`hi64`), or profile a local `.cubin` |
| `aasm_worker_capabilities` | Local (zero-dep) | Grade this host's bare-metal GPU capability tier (0..3), `libcuda.so.1`, `ptxas`/`nvdisasm`/`compute-sanitizer`, and native runner status |
| `aasm_pack_inspect` | Local (zero-dep) | Inspect a signed `.aasm-pack` bundle directory or `.tar.gz` offline and verify Ed25519 signatures |
| `aasm_claim_verify` | Local (zero-dep) | Cryptographically verify an Ed25519-signed referee Claim Card offline |

---

## Remote GPU Worker Tools

Built-in contract names are in the `contract` description that `tools/list` returns, and in `aasm eval --help`.

Connection resolution uses `AASM_WORKER_URL` → `AASM_SSH_HOST` → local `http://127.0.0.1:7420`.

### `aasm_doctor`

Check GPU worker health, CUDA/SASS tools, profiling permissions, disk space, and GPU canaries.

- **Arguments:** `{}` (none)

### `aasm_hw_probe`

Empirically probe GPU speed-of-light ceilings (DRAM BW, Tensor Core FP32-acc/FP16-acc TFLOPS, SIMT TFLOPS, launch latency).

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `devices` | `integer[]` | no | auto-discover | GPU indices to probe; omit or pass `[]` to auto-discover all visible GPUs |
| `soak_ms` | `integer` | no | `0` | Load the GPU this long (at most `60000` ms) before each compute probe, for sustained rates at the power limit |
| `save` | `boolean` | no | `true` | Persist result as an Evidence Page under `.aasm/runs/` |

### `aasm_build`

Assemble PTX to cubin via `ptxas` and return compact resource, occupancy, and SASS control-code digest.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `ptx` | `string` | **yes** | — | PTX assembly source code |
| `arch` | `string` | no | `"auto"` | Target SM architecture (`auto`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_90a`, `sm_100`, `sm_100a`, `sm_120`, `sm_120a`) |
| `flags` | `string[]` | no | — | Optional extra `ptxas` flags |
| `save` | `boolean` | no | `true` | Persist result as an Evidence Page under `.aasm/runs/` |

### `aasm_eval`

Run the isolated trusted referee (V1 hidden adversarial sweep + V2 `compute-sanitizer` + L2-flushed bench + physics lie detector) and emit a signed Claim Card. Supports built-in contracts or a custom Python reference oracle via `contract_code`.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `entry` | `string` | **yes** | — | Kernel entry symbol name in PTX |
| `ptx` | `string` | **yes** | — | PTX assembly source code |
| `contract` | `string` | no | — | Built-in contract or custom label when `contract_code` is supplied |
| `contract_code` | `string` | no | — | Python reference oracle defining `make_inputs(n, seed) -> (inputs, ref, meta)` or `reference(*inputs) -> ref` |
| `contract_spec` | `object` | no | — | Optional tolerance/shape overrides (`test_shapes`, `max_abs_tol`, `rel_tol`, `flops`, `scalars`) |
| `arch` | `string` | no | `"auto"` | Target SM architecture (`auto` uses the one of `device`) |
| `device` | `integer` | no | `0` | GPU index |
| `bench_n` | `integer` | no | `4194304` | Benchmark problem size |
| `block` | `integer[]` | no | `[256, 1, 1]` | Thread block dimensions `[bx, by, bz]` |
| `grid_x` | `integer` | no | auto | Optional grid X dimension override |
| `smem` | `integer` | no | `0` | Dynamic shared memory bytes |
| `sanitizer` | `boolean` | no | `true` | Run `compute-sanitizer` check |
| `bench` | `boolean` | no | `true` | Run timed benchmark loop |
| `l2_flush` | `boolean` | no | `true` | Flush L2 cache between timed iterations |
| `params` | `object` | no | — | Contract parameters (replaces `bench_n`) |
| `launches` | `object[]` | no | — | Full launch list (`entry`, `grid`, `block`, `smem`, `args`) |
| `mode` | `string` | no | `"publish"` | `verify`, `bench` or `publish` |
| `require_power_limit_w` | `number` | no | — | Refuse to measure unless the driver enforces a limit of at most this many watts |
| `set_power_limit_w` | `number` | no | — | Set this limit first (needs root on the worker), restore the old one afterwards |
| `hot` | `boolean` | no | `false` | Also time back-to-back calls after a soak, with power, energy and clocks |
| `soak_ms` | `integer` | no | `350` | Soak before the hot window; implies `hot` |
| `window_ms` | `integer` | no | `500` | Length of the hot window (`1500` if the driver only reports averaged power) |
| `repeat_checks` | `integer` | no | `8` | Runs compared bit for bit in the determinism stage (minimum 8) |
| `save` | `boolean` | no | `true` | Persist signed Claim Card under `.aasm/runs/` |

### `aasm_eval_batch`

Evaluate multiple PTX candidates in parallel across available GPUs and promote top candidates via interleaved ABAB measurement on a judge GPU.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `contract` | `string` | **yes** | — | Built-in contract name or custom label |
| `candidates` | `object[]` | **yes** | — | Candidate definitions (`name`, `entry`, `ptx`, optional `block`/`grid_x`) |
| `contract_code` | `string` | no | — | Optional custom Python reference oracle |
| `contract_spec` | `object` | no | — | Optional tolerance/shape overrides |
| `bench_n` | `integer` | no | `8388608` | Benchmark problem size |
| `gpus` | `integer[]` | no | auto-discover | GPU indices for parallel evaluation |
| `gold_gpu` | `integer` | no | auto | Judge GPU for interleaved ABAB promotion |
| `params` | `object` | no | — | Contract parameters (replaces `bench_n`) |
| `require_power_limit_w` | `number` | no | — | Refuse to measure unless the driver enforces a limit of at most this many watts |
| `set_power_limit_w` | `number` | no | — | Set this limit first (needs root on the worker), restore the old one afterwards |
| `hot` | `boolean` | no | `false` | Also time back-to-back calls after a soak, with power, energy and clocks |
| `soak_ms` | `integer` | no | `350` | Soak before the hot window; implies `hot` |
| `window_ms` | `integer` | no | `500` | Length of the hot window (`1500` if the driver only reports averaged power) |
| `repeat_checks` | `integer` | no | `8` | Runs compared bit for bit in the determinism stage (minimum 8) |
| `save` | `boolean` | no | `true` | Persist batch result under `.aasm/runs/` |

### `aasm_sass_qualify`

Verify SASS round-trip and live patched cubin execution on hardware (Ampere/Ada 23-bit patching; safe `nvdisasm` inspection on Hopper/Blackwell).

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `device` | `integer` | no | `0` | GPU index |
| `arch` | `string` | no | `"auto"` | Target SM architecture |
| `ptx` | `string` | no | built-in probe | Optional custom PTX kernel to qualify |
| `entry` | `string` | no | built-in probe | Optional entry symbol name |
| `save` | `boolean` | no | `true` | Persist qualification report under `.aasm/runs/` |

### `aasm_ncu_profile`

Profile a PTX kernel under NVIDIA Nsight Compute (`ncu --csv`) to collect hardware roofline (% compute / DRAM / tensor SOL), L1/L2 cache hit rates, achieved occupancy, and warp stall breakdown (`long_scoreboard`, `short_scoreboard`, `barrier`, `math_pipe_throttle`, `wait`, `mio_throttle`), with graceful fallback to Tier-0 if the host restricts PMU counters (`ERR_NVGPUCTRPERM`).

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `entry` | `string` | **yes** | — | Kernel entry symbol name in PTX |
| `ptx` | `string` | **yes** | — | PTX assembly source code |
| `contract` | `string` | no | — | Built-in contract or custom label |
| `contract_code` | `string` | no | — | Optional Python custom contract oracle |
| `contract_spec` | `object` | no | — | Optional tolerance/shape overrides |
| `arch` | `string` | no | `"auto"` | Target SM architecture |
| `device` | `integer` | no | `0` | GPU index |
| `bench_n` | `integer` | no | `1048576` | Problem size for hardware counter capture |
| `block` | `integer[]` | no | `[256, 1, 1]` | Thread block dimensions |
| `grid_x` | `integer` | no | auto | Optional grid X override |
| `smem` | `integer` | no | `0` | Dynamic shared memory bytes |
| `save` | `boolean` | no | `true` | Persist NCU profile under `.aasm/runs/` |

### `aasm_exec`

Evaluate a multi-buffer, multi-launch `aasm-exec/1` program (including stateful kernels and AdaLN, GroupNorm+SiLU, Gated DeltaNet, and DINOv2 contracts) on the GPU referee and emit an Ed25519-signed Claim Card.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `spec` | `object` | **yes** | — | `aasm-exec/1` specification containing `version`, `contract`, and `plan` |
| `images` | `object` | no | — | Map of `sha256 -> base64` ELF64 cubin bytes referenced by `plan.images` |
| `ptx_sources` | `object` | no | — | Optional map of `name -> PTX` compiled on the worker before execution |
| `contract` | `string` | no | — | Registered contract family name |
| `params` | `object` | no | — | Parameters for the registered contract family |
| `device` | `integer` | no | `0` | GPU index |
| `mode` | `string` | no | `"verify"` | Referee mode: `verify` or `publish` |
| `require_power_limit_w` | `number` | no | — | Refuse to measure unless the driver enforces a limit of at most this many watts |
| `set_power_limit_w` | `number` | no | — | Set this limit first (needs root on the worker), restore the old one afterwards |
| `hot` | `boolean` | no | `false` | Also time back-to-back calls after a soak, with power, energy and clocks |
| `soak_ms` | `integer` | no | `350` | Soak before the hot window; implies `hot` |
| `window_ms` | `integer` | no | `500` | Length of the hot window (`1500` if the driver only reports averaged power) |
| `repeat_checks` | `integer` | no | `8` | Runs compared bit for bit in the determinism stage (minimum 8) |
| `save` | `boolean` | no | `true` | Persist signed Claim Card under `.aasm/runs/` |

---

## Local Zero-Dependency Tools

These tools run completely offline on any host (no GPU, Docker, or SSH required).

### `aasm_guidance`

Load a compact architecture or pattern playbook (`arch/sm80`, `arch/sm86`, `arch/sm89`, `arch/sm90`, `arch/sm100`, `arch/sm120`, `ladder`, `referee`, `patterns/gated/deltanet`, `patterns/vision/image`, `patterns/w4a16/marlin`).

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `topic` | `string` | no | — | Playbook topic path; omit to list all available topics |

### `aasm_primitives_verify`

Run local zero-dependency mathematical and codegen verification of built-in PTX/SASS primitives (all 3,840 12-bit lossless BF16 states, all 256 `0x6400` Q8 states, 23-bit Ampere control word round-trip, and PTX generation for the ViT MMA, Ada/Hopper/Blackwell and prefill kernels). `ok` is `false` if any check fails. `aasm primitives --verify` runs the same checks.

- **Arguments:** `{}` (none)

### `aasm_ingest_model`

Zero-dependency neural network roofline and assembly planner.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `target` | `string` | no | — | Built-in preset (`qwen3.5-0.8b`, `dinov2-vit-b14`, `llama-3-8b`, `qwen3-1.7b`, `ergo-1.1t`, `qwen4-35b-a3b`), local HF `config.json` path, or custom JSON spec. Omit to list presets & GPUs |
| `gpu` | `string` | no | `"rtx3060"` | GPU profile (`rtx3060`, `rtx3090`, `a100-40g`, `a100-80g`, `cmp170hx`, `rtx4090`, `l40s`, `h100-pcie`, `h100`, `h200`, `rtx5090`, `b200`) |
| `batch_size` | `integer` | no | `1` | Decode tokens or vision images per batch |
| `seq_len` | `integer` | no | preset default | Optional sequence or token count override |
| `mode` | `string` | no | `"decode"` | `decode` or `prefill` (needs `seq_len`) |
| `chunk` | `integer` | no | whole prompt | Prompt tokens per prefill pass |
| `power_limit_w` | `number` | no | — | Also estimate the compute floor at this power limit |
| `list_presets` | `boolean` | no | `false` | Return available presets and GPU profiles |
| `save` | `boolean` | no | `false` | Save roofline plan to `.aasm/runs/` |
| `root` | `string` | no | CWD | Optional workspace root for Evidence Store |

### `aasm_runs_list`

List retained `.aasm/runs/` Evidence Pages (newest first) with compact summaries.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `kind` | `string` | no | — | Filter by run kind (`eval`, `build`, `hw_probe`, `ingest`, `sass_profile`) |
| `limit` | `integer` | no | `20` | Maximum runs to return |
| `offset` | `integer` | no | `0` | Zero-based pagination offset |
| `root` | `string` | no | CWD | Optional workspace root directory |

### `aasm_runs_read`

Read a retained Evidence Page by `run_id` (or `"latest"`), optionally sliced by section and paginated.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `run_id` | `string` | **yes** | — | Run ID from `aasm_runs_list`, or `"latest"` |
| `section` | `string` | no | overview | Section name (`summary`, `resources`, `sass`, `claim_card`, `raw`); omit for compact overview |
| `offset` | `integer` | no | `0` | Zero-based item/line offset |
| `limit` | `integer` | no | `50` | Maximum items/lines per page |
| `root` | `string` | no | CWD | Optional workspace root directory |

### `aasm_sass_inspect`

Local zero-dependency Ampere SM80/SM86 SASS inspector: decode/patch a 23-bit Ampere scheduling control word (`hi64`) **or** profile a local ELF64 `.cubin` file via `primitives.sass_hmma`.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `hi64` | `string \| integer` | no | — | Upper 64-bit SASS word (hex string e.g. `"0x000fe20000000000"` or integer) to decode |
| `patch_stall` | `integer` | no | — | New stall count (`0..15`) when encoding `hi64` |
| `patch_yield` | `integer` | no | — | New yield bit (`0` or `1`) when encoding `hi64` |
| `patch_reuse` | `integer` | no | — | New 4-bit reuse mask (`0..15`) when encoding `hi64` |
| `cubin_path` | `string` | no | — | Path to a local ELF64 `.cubin` file to profile |
| `entry` | `string` | no | — | Optional kernel entry name filter when profiling `cubin_path` |

### `aasm_worker_capabilities`

Inspect this host's bare-metal GPU capability tier (`0` none, `1` driver-only, `2` authoring, `3` publish), `libcuda.so.1`, `ptxas`/`nvdisasm`/`compute-sanitizer`/`ncu`, and native runner status.

- **Arguments:** `{}` (none)

### `aasm_pack_inspect`

Inspect a signed `.aasm-pack` bundle directory or `.tar.gz` archive offline and verify its Ed25519 manifest and claim signatures without executing any code.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `path` | `string` | **yes** | — | Path to `.aasm-pack` directory or `.tar.gz` archive |
| `verify_signatures` | `boolean` | no | `true` | Verify Ed25519 manifest/claim signatures and effective trust tier |
| `trusted_keys` | `string[]` | no | — | Optional trusted Ed25519 public keys (hex) for `project-verified` tier |

### `aasm_claim_verify`

Cryptographically verify an Ed25519-signed referee Claim Card offline.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `claim` | `object` | no | — | Signed claim JSON object to verify |
| `path` | `string` | no | — | Local path to a signed claim JSON file (or eval output containing `claim`) |
| `public_key` | `string` | no | — | Optional expected Ed25519 public key (hex) |
