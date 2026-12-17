# Pattern: W4A16 Marlin-Style, `0x6400` Q8 & Lossless BF12 `mma.sync` Dequantization

## Core Rule: Dequantize in Registers, Never in Shared Memory
At low batch sizes (`B=1..16`), LLM decode is 100% weight-bandwidth bound. Never unpack quantized weights to SMEM or DRAM. Stream packed integers directly from global memory into registers with `ld.global.L1::no_allocate.v4.u32` (preserving L1 for activations), unpack in registers directly into `mma.sync.aligned.m16n8k16` operand registers, and apply group scales once per group in FP32.

**This page is for 1–16 rows.** From about 64 rows a pass is compute- or power-bound: dequantise once per tile into shared memory and reuse it across rows. See `patterns/prefill/gemm`.

## 1. Offline Lane-Direct Weight Repacking (`m16n8k16`)
Pre-pack weights offline into exact `mma.sync.aligned.m16n8k16` warp-lane order (`gid = lane >> 2`, `tid4 = lane & 3`, K columns `2*tid4, 2*tid4+1, 2*tid4+8, 2*tid4+9`):
- **100% coalesced 128-byte global loads** per warp with zero cross-lane shuffles.
- **Zero SMEM staging** for weights (keep SMEM exclusively for activation tiles `A_pack`, group activation sums `xsum`, and recurrent state).

## 2. Register-Only W4A16 Dequant (`lop3.b32` + `0x6400` Trick)
In IEEE-754 FP16, `0x6400` equals `1024.0` (exponent `2^10`, ULP = `1.0`). Therefore `0x6400 | q` is **exact `FP16(1024 + q)`** for every integer `q ∈ [0..1023]`.

Using `lop3.b32` with truth table `0xEA = (a & b) | c`, unpack two 4-bit nibbles into `f16x2` in **2 instructions** with zero integer-to-float `cvt` stalls:

```ptx
// %r_w holds 8 interleaved 4-bit nibbles; %b_c6400 = 0x64006400
lop3.b32  %b_w0, %r_w, 0x000F000F, 0x64006400, 0xEA;
sub.f16x2 %b_w0, %b_w0, %b_c6400;           // exact FP16x2(q0, q4)
shr.u32   %r_u0, %r_w, 4;
lop3.b32  %b_w1, %r_u0, 0x000F000F, 0x64006400, 0xEA;
sub.f16x2 %b_w1, %b_w1, %b_c6400;           // exact FP16x2(q1, q5)
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
    {%f_g0, %f_g1, %f_g2, %f_g3},
    {%r_x0, %r_x1, %r_x2, %r_x3},
    {%b_w0, %b_w1},
    {%f_g0, %f_g1, %f_g2, %f_g3};
```

### Deferred Per-Group Scale & Zero (`g128`)
Run all 8 `mma.sync` ops for a 128-element group directly on integer `q ∈ [0..15]` into a scratch FP32 accumulator `%f_g`, then apply per-group `scale` and `min` **once per group** using the precomputed activation group sum `xsum = sum(x_k)`:

```ptx
fma.rn.f32 %f_d0, %f_g0, %f_scale, %f_d0;
fma.rn.f32 %f_d0, %f_xsum, %f_min, %f_d0;
```

## 3. 1-Instruction `0x6400` Q8_g128 Unpack (`prmt.b32`)
Because `0x6400 | q` is exact for all `q ∈ [0..255]`, unpack two `uint8` weights into `FP16(1024 + q)` in **one instruction**:

```ptx
prmt.b32  %b_w0, %r_q, 0x64006400, 0x5150;
sub.f16x2 %b_w0, %b_w0, %b_c6400;
```

Proven exact for all 256 `uint8` states by `anything_assembly.primitives.lossless_bf16.verify_0x6400_q8_unpack()`. Pairing Q8_g128 screening with a lock-free L2 monotonic `u32` lower bound and full-BF16 Cauchy-Schwarz survivor verification slashes 248K-vocab `lm_head` latency from ~19.6 ms to **~0.81 ms/step** on SM86 (and `<0.25 ms` on 4090/H100/5090/B200) with **0.000% exact BF16 argmax error**.

## 4. 100% Bit-Exact 12-Bit MMA-Native Lossless BF16 (`same-math`)
- **Theorem (`primitives.lossless_bf16`):** Every normal BF16 weight with biased exponent `e ∈ [109..123]` (~99.96% of LLM weights) satisfies `FP16(16 * w) / 16.0 == w` with **0 bit diffs** (`exp_f16 = e - 108 ∈ [1..15]`, `mant_f16 = mant_bf16 << 3`).
- Pack `{sign, mant}` (8b) + `{exp_code}` (4b) in lane-direct MMA order (`12.04 bpw`, 25% DRAM savings), unpack with `lop3.b32` (`0xF8`), execute `mma.sync.f32.f16.f16.f32`, multiply accumulator by exact `1/16.0`, and add the `~0.04%` out-of-range weights from a tiny CSR escape table.

## 5. Multi-SM Wave-Elimination & Speculative Amortization (`v10.4+`)
- **Zero-Tail 4-Warp Cooperative SMEM Split-K:** Whenever `N/8` is not an exact multiple of `N_SM * 16` (or `N/8 < N_SM * 16` on high-SM GPUs like RTX 4090 / H100 / RTX 5090 / B200!), split remainder/small-`N` tiles across 4-warp intra-CTA teams (`2` groups/warp instead of `8`) and reduce in SMEM with zero atomics and zero extra grid syncs.
- **Atomics are not repeatable:** FP32 atomics add in arrival order, so the last bit can change from run to run and flip a greedy token. Above 16 rows write partials and add them in split order (`deterministic_splitk_reduce_f32`).
- **Dynamic Multi-SM Split-K L2 Atomics (`O_proj`, `MLP_Down`):** Scale Split-K automatically with GPU SM count:
  - `28 SMs` (RTX 3060): `Split-K=4` (`O_proj`, 7 CTAs/slice + 4-warp tail) & `Split-K=7` (`MLP_Down`, 4 CTAs/slice).
  - `64–111 SMs` (RTX 3090 / A100): `Split-K=16` (`O_proj`, 5 CTAs/slice) & `Split-K=14` (`MLP_Down`, 5 CTAs/slice).
  - `≥128 SMs` (RTX 4090 / H100 / B200 / RTX 5090): `Split-K=16` × `8 CTAs/slice = 128 CTAs` (**1.000 wave, 1 single group per warp!**) & `Split-K=14` × `8 CTAs/slice = 112 CTAs` (**1.000 wave, 2 groups/warp!**).
- **Unified Hybrid Speculation + Asymmetric Draft Vocab:** Combine an in-kernel `0 us` longest-suffix drafter (instant `L=16` chains on repetitive/code spans) with a batched Tensor Core MTP beam tree (`tree8_d4` with asymmetric Round-0 vocab `32K` + deeper `16K` rounds and zero-`ex2` top-3 tracking), guaranteeing 100.000% bit-exact greedy equivalence to `B=1`.
- **Honesty Gate (`contract-fork`):** Always evaluate perplexity and greedy coherence before shipping aggressive quantization. Reject sub-4-bit checkpoints (e.g., `Q3_g64` on sub-1B models) if PPL degrades sharply or causes repetition collapse.
