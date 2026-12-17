# Pattern: Gated DeltaNet (Qwen3.5) Bare-Metal Assembly Strategy

## Why Stock Frameworks Lose Badly on Qwen3.5 Decode
In `Qwen/Qwen3.5-0.8B` (18 of 24 layers are Gated DeltaNet), each decode step executes per layer:
1. Input projection (`q, k, v, z, alpha, beta` — 8,224 rows)
2. Short causal Conv1D (`d_conv = 4`) + SiLU + L2 normalization of `q` and `k`
3. Recurrent state matrix update per head:
   $$S_t = \exp(g_t) S_{t-1} + \beta_t (v_t - S_{t-1}^\top k_t) k_t^\top, \qquad o_t = S_t^\top q_t$$
4. RMSNorm + SiLU gate (`o * silu(z)`) + output projection.

Stock PyTorch launches 8–12 separate kernels per GDN layer and streams the state matrix $S \in \mathbb{R}^{16 \times 128 \times 128}$ out to DRAM multiple times.

## Proven Bare-Metal PTX/SASS Megakernel Strategy (`aasm` v10.4+)
1. **Zero-Rollback Speculative Tree DeltaNet:** Hold speculative tree nodes (`N ≤ 16`) in ping-pong SMEM banks (or 100% in FP32 registers when tree width `≤ 2`, e.g. `tree8_d4` or linear chains `lin_k16`!). Commit only root node 0 to $S$, deferring accepted speculative tail commits (`k_prev`, `err_prev`, `decay_prev`) into the next step's single read+write pass — touching DRAM **exactly once read + once write per verify step** instead of once per token!
2. **Full-SM Stage-2 Pipelining (Scale Beyond 16 Heads!):** Naive 1-CTA-per-head leaves `(SMs - 16)` SMs idle (`43%` idle on RTX 3060, `88%` idle on RTX 4090/H100, `91%` idle on RTX 5090!). Instead split into 3 ultra-fast stages inside the persistent megakernel:
   - **Stage 1 (CTAs `0..15`):** Causal tree Conv1D + SiLU + decay/beta + L2-norm `Q, K`, flush compact `Q/K/V` (28 KB/head = 448 KB total) into L2.
   - **Stage 2 (ALL `min(N_SM, 128)` CTAs!):** Partition the `16 heads × 8 blocks = 128` 16-row state blocks across ALL SMs (`4–5` blocks/CTA on 28-SM RTX 3060; **`1` block/CTA = 0 loops** on 128+ SM RTX 4090 / H100 / B200 / RTX 5090!) with 1-block-ahead `ld.global.cs.v4.f32` prefetching, hoisted SMEM deferred-commit vectors, and interleaved 2-way `shfl.sync.bfly` reductions (`stk` + `sqv` simultaneously for 2× MIO ILP).
   - **Stage 3 (CTAs `0..15`):** Coalesced Gated RMSNorm (`o * silu(z)`) directly from L2 into `attn_out`.
3. **1-Pass In-Register RMSNorm + Fused Split-K Reduction:** Hold all 32 floats/lane (`1,024` dims/warp) in FP32 registers while summing Split-K partial buffers and writing lane-direct FP16 `A_pack` directly into SMEM — deleting entire global round-trips and grid barriers.
4. **Prefill in blocks, not token by token:** For `T` tokens, with $S_0$ the state before the block and $a_t$ the running decay:
   - Two GEMMs read the state once: $K S_0$ and $Q S_0$.
   - A small `T × T` lower-triangular solve gives the corrections $w_t = \beta_t (v_t - a_t k_t^\top S_0 - \sum_{j<t} \tfrac{a_t}{a_j} (k_t^\top k_j) w_j)$.
   - One GEMM writes the state: $S_T = a_T S_0 + \sum_j \tfrac{a_T}{a_j} k_j w_j^\top$.
   - This is exact algebra, so the state moves once per block instead of once per token. Keep the solve and $S$ in FP32; tensor cores with `f32` accumulation may do the three GEMMs. Contract: `gdn_chunk_prefill_f32`.
5. **Keep `same-math` FP32 State Accumulation:** Always keep $S$, `decay`, `beta`, and L2-norm in FP32 to guarantee 100% bit-exact greedy parity (`129/129`) across long contexts.
