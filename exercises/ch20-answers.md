# Chapter 20 — Memory-Efficient Training — answers

Check any configuration with
`python -m llmbook.distributed.memory --config configs/model/medium.yaml
--batch 4 --seq 4096 --ranks 8 --zero 3`.

**1. Saved tensors and the $37.3\,CLTB$ coefficient.**

Per pre-norm SwiGLU block, per token, the backward pass needs (in BF16, so
2 bytes per element, coefficients in units of $C$):

| tensor | size / $C$ | bytes / $C$ |
|---|---|---|
| block input (residual) | 1 | 2 |
| attention norm output | 1 | 2 |
| Q, K, V | 3 | 6 |
| attention output (pre-projection) | 1 | 2 |
| attention projection output | 1 | 2 |
| MLP norm output | 1 | 2 |
| gate and up projections | $2 \times \tfrac{8}{3}$ | ~10.7 |
| SwiGLU product | $\tfrac{8}{3}$ | ~5.3 |
| down-projection output | 1 | 2 |

That sums to roughly **34 bytes per $C$ per token**, and the remaining few
come from the norms' saved reciprocal-RMS vectors and the dropout masks where
enabled — landing near 37.3. Multiply by $C \cdot L \cdot T \cdot B$ for the
whole model.

The term **absent** because of tiled attention is the $T \times T$ **attention
probability matrix**, which a score-materializing implementation must save for
the backward pass. It would contribute $2 \cdot n_h T^2 B L$ bytes and scales
**quadratically in sequence length**, so at long context it would dominate
every other term combined. FlashAttention stores only the per-row softmax
statistics — one scalar per query row — and recomputes the probabilities in
the backward pass.

**2. Why ZeRO 1 and 2 are free and 3 costs 1.5×.**

Baseline DDP does one all-reduce per step: $2N$ bytes moved per rank.

**Stage 1** shards optimizer state. The gradient all-reduce is replaced by a
**reduce-scatter** ($N$ bytes) so each rank gets the gradient slice matching
its optimizer slice, then after the step an **all-gather** ($N$ bytes) to
restore full parameters. Total $2N$ — identical, because an all-reduce *is* a
reduce-scatter plus an all-gather. **Stage 2** additionally shards gradients,
which changes what is stored, not what is communicated: still $2N$.

**Stage 3** also shards parameters, so they are not resident. Each layer's
parameters must be all-gathered **in the forward pass** ($N$) and again **in
the backward pass** ($N$), plus the reduce-scatter of gradients ($N$) — $3N$
against the baseline's $2N$, a factor of **1.5**.

**3. OOM at 64 ranks under ZeRO 3.**

The single measurement: **the split of peak memory between sharded state and
activations.**

- If **activations dominate**, adding ranks will not help — activation memory
  is per-rank and proportional to the local batch, not to the shard count.
  Enable activation checkpointing.
- If **sharded state dominates**, adding ranks does help, because stage 3
  divides parameters, gradients, and optimizer state by the rank count. There
  is no higher stage to move to; stage 3 is the end of that axis.

That is why the ordering in the question is a trick: "moving to a higher
stage" is not an option from stage 3, and the measurement is what makes that
obvious rather than something you discover after a resubmission.

**4. Wrong ordering of activation checkpointing and FSDP2 wrapping.**

**Correct:** apply activation checkpointing *inside* the FSDP unit — wrap the
block with FSDP, and checkpoint the block's forward.

**Wrong:** checkpoint *outside* the FSDP wrap, so the recomputation in the
backward pass re-enters FSDP's forward hooks. The parameters were all-gathered
for the original forward, freed, and must now be **all-gathered a second time**
for the recomputation.

What it costs: **one extra parameter all-gather per checkpointed block per
step** — the forward's $N$ bytes paid twice, so total communication goes from
$3N$ to $4N$, a 33% increase, with no memory saving to show for it.

The observable that distinguishes it: **all-gather call count per step**, which
is why `tests/test_distributed_smoke.py` includes an all-gather counting
assertion. Memory and loss look identical; only the collective count and the
step time move. If that test goes red after a refactor, the wrapping order
moved.

**5. When CPU offload's transfers hide behind compute.**

For a layer with $N_\ell$ parameters: compute takes $\approx 6N_\ell B T / P$
seconds; transferring the parameters over PCIe takes $\approx 2N_\ell/\beta_{\text{pcie}}$.
Hiding requires

$$\frac{6 N_\ell B T}{P} > \frac{2 N_\ell}{\beta_{\text{pcie}}} \quad\Longrightarrow\quad BT > \frac{P}{3\beta_{\text{pcie}}}$$

**The parameter count cancels** because both sides are linear in $N_\ell$: a
bigger layer takes proportionally longer to compute *and* proportionally
longer to transfer. What remains is a condition on **tokens per step**, and
with $P \approx 10^{15}$ and $\beta_{\text{pcie}} \approx 6\times10^{10}$ it
demands on the order of $10^4$ tokens per micro-batch.

Why satisfying it is still not sufficient: the condition only says the
transfer *can* be hidden, not that it *is*. You also need enough prefetch
depth to start layer $\ell+1$'s transfer during layer $\ell$'s compute, and
enough pinned host memory to hold what is in flight. More fundamentally,
raising $BT$ to satisfy the inequality raises activation memory — the thing
you were short of — and offloading the optimizer step serializes a large
host-side computation that the GPU waits on. Offload usually makes a run
*possible* rather than *fast*, and the honest comparison is against not
running at all.
