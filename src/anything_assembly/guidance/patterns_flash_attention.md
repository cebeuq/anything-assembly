# Pattern: Causal Attention Prefill

Contract: `flash_attn_causal_prefill_f16` (grouped K/V heads, optional `past` keys, mask `j <= past + i`).

## Work that counts
- Pairs = `seq * past + seq (seq + 1) / 2`, FLOPs = `4 * heads * head_dim * pairs`. Masked pairs are not work: report against this number, not the full square.
- Stream K/V tiles through shared memory. Never write the score matrix to DRAM.

## Kernel shape
1. Skip tiles that are entirely masked. Apply the mask **inside** tiles that cross the diagonal; a tile-level mask alone leaks future tokens.
2. Keep running `max`, `sum` and output per query row in `f32`, and rescale the output when the max grows (online softmax).
3. Scale `q` by `1/sqrt(d)` **before** the score MMA. Unscaled `f16` scores pass 65,504 and turn into Inf, then NaN.
4. Grouped heads: load each K/V tile once and use it for every query head that shares it.
5. Balance by pairs, not rows: the last rows have the most keys. Give long rows more CTAs, or pair a long row with a short one.

## What the referee plants
| Planted input | Mistake it exposes |
|---|---|
| Each query is aligned with the first key it may **not** see | missing, off-by-one or tile-only mask |
| Row 3 has a visible score above 65,504 | `f16` score overflow, or NaN replaced by 0 |
| `past > 0` with odd `seq` | wrong K/V offset, unaligned tail rows |
| `seq = 1`, `past = 0` | softmax over one key must return `v[0]` |
