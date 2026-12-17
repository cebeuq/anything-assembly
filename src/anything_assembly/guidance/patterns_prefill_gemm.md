# Pattern: Prefill GEMMs (64–2048 rows)

## 1. Find the limit before choosing a kernel
One pass reads every weight once, however many rows `M` it carries, so `M` decides what binds:

$$t \ge \max\left(\frac{\text{weight bytes}}{BW},\ \frac{2MNK}{\text{TFLOPS}},\ \frac{e_f \cdot \text{FLOPs} + e_b \cdot \text{bytes}}{P_{cap} - P_{idle}}\right)$$

- Run `aasm ingest <model> --mode prefill --seq-len N --chunk M`. Add `--power-limit W` for an estimated range of the compute time at your cap. The third term is the physics behind that range; its energy costs `e_f` and `e_b` have to be measured on your card.
- **Raise the chunk size first.** A mixture-of-experts layer reads `E_active(M)` experts per chunk; with small chunks the same experts are read again for every chunk.
- Uniform routing gives `E_active(M) = E (1 - (1 - k/E)^M)`. Real routing is skewed and reads fewer. Measure it.

## 2. Accumulator
| Path | When |
|---|---|
| `f16 × f16 → f32` | Default. Half rate on GeForce SM86/SM89. |
| `f16 × f16 → f16` inside a 128-column scale group, then `f32` across groups | Within the `*_gemm_prefill_f16` tolerance. Up to 2× the MMA rate on GeForce. |
| `f16 → f16` across all of K | Error grows with K and fails the contract near K = 2048. |
| `i8 × i8 → i32` | Only for `w8a8_int8_gemm_prefill_f16`. Quantising activations inside a W8A16 or W4A16 contract is rejected. |

## 3. Kernel shape
- Dequantise weights **once per tile, then reuse them for all rows of the tile**. Shared memory is the right place here; the register-only rule in `patterns/w4a16/marlin` is for 1–16 rows.
- Apply scales per group on the accumulator when the group is at least 128 columns wide. NVFP4 scales change every 16 columns: fold them into the weight.
- Sweep tile width and pipeline stages **hot, at the cap**. The cold winner is often not the hot winner.
- Split-K only when M × N tiles do not fill the SMs. Write partials and add them in split order (`deterministic_splitk_reduce_f32`). Never use `f16` or `f32` atomics: arrival order changes the last bit.

## 4. Grouped experts
- Sort tokens by expert with a stable, total order `(expert, token)`. Give a large group several tiles and pack small groups together; one hot expert must not serialise the layer.
- Keep gate, up and down tensor scales separate. Sharing one is a silent quality bug.
- Contract: `moe_grouped_nvfp4_prefill_f16`. Only routed experts count as compulsory bytes.

## 5. Judge it
`aasm eval k.ptx --contract w8a16_gemm_prefill_f16 --params '{"m":512,"n":1024,"k":2048}' --hot --require-power-limit 270`
