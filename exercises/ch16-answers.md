# Chapter 16 — Scaling Laws and Compute Planning — answers

`notebooks/16_scaling_laws.ipynb` runs the sweep; `scripts/plan_compute.py`
does the arithmetic.

**1. The factor of 6.**

Consider one weight matrix $W$ and one token. Three matrix multiplications
happen over a full training step:

1. **Forward:** $y = Wx$ — belongs to the forward pass.
2. **Backward, input gradient:** $\bar{x} = W^\top \bar{y}$ — backward pass.
3. **Backward, weight gradient:** $\bar{W} = \bar{y}x^\top$ — backward pass.

Each is one multiply-accumulate per parameter per token, and a
multiply-accumulate is **2 FLOPs**. So $3 \times 2 = 6$ FLOPs per parameter
per token, giving $C \approx 6ND$.

Two things the estimate omits: the attention score computation, which is
quadratic in sequence length and not proportional to a parameter count
(`GPTConfig.flops_per_token()` adds it back as
$12 L C T$), and everything elementwise, which is a rounding error.

**2. Kaplan versus Chinchilla.**

**Kaplan et al. (2020):** given more compute, grow the model much faster than
the data — roughly $N \propto C^{0.73}$, $D \propto C^{0.27}$.

**Hoffmann et al. (2022, Chinchilla):** grow them at approximately equal rates
— $N \propto C^{0.50}$, $D \propto C^{0.50}$.

The methodological difference: **Kaplan used a single learning-rate schedule
tuned for the longest run and applied it to every shorter run.** A cosine
schedule that has not reached its decay phase leaves a model materially
under-trained, so every data-heavy point in Kaplan's sweep was penalized by
its schedule rather than by its allocation. Chinchilla tuned the schedule to
each run's length. The apparent disagreement was an artefact of holding fixed
something that should have varied — which is the same class of error the
comparability checklist in Chapter 25 exists to prevent.

**3. 41% MFU versus 78% on the same hardware and model.**

Two explanations where neither party is wrong:

- **Different sequence lengths.** MFU's denominator is usually computed as
  $6ND$, which omits attention's quadratic term. At long context that term is
  a large fraction of real work, so the run doing it is credited with fewer
  "useful" FLOPs and reports a lower MFU while being just as efficient. Two
  runs at 2k and 32k context can differ by tens of points from this alone.
- **Different peak-FLOP denominators.** One may be dividing by the datasheet
  sparse peak and the other by dense BF16, which differ by 2× on modern parts.
  Or one includes the optimizer step and data loading in the step time and the
  other times only the forward and backward.

A third, equally good: different global batch sizes, so one is
communication-bound in its all-reduce and the other is not.

`scripts/bench_hardware.py` exists so that the denominator is a measurement of
your machine rather than a number from a marketing page.

**4. 3B on 1.5T tokens versus 7B on 140B, equal in quality.**

Choose the **3B** when you will serve many requests: inference cost and memory
scale with parameters, so a smaller model that reached the same quality is
cheaper forever, quantizes into a smaller artifact, fits on cheaper hardware,
and leaves more KV-cache room per device.

Choose the **7B** when the model will be served rarely or not at all — a
research artifact, an internal one-off, a teacher for distillation — because
it cost roughly a quarter of the training compute to reach the same place.

The quantity that determines the answer is **expected lifetime inference
volume** relative to training cost. Below some number of requests, the
training saving dominates; above it, the per-request saving does. That
crossover is the calculation `scripts/plan_compute.py` sets up, and it is why
"train past compute-optimal" is the default for anything intended to ship.

**5. Double the GPUs, slightly more than half the time, slightly worse loss.**

You doubled the **global batch size**, not the throughput. The run finished in
slightly more than half the time because scaling is not perfectly linear (the
all-reduce grew), and the loss is marginally worse because the same number of
tokens was consumed in half as many optimizer steps at a learning rate tuned
for the old batch — fewer, larger, less well-tuned updates.

To confirm: check whether **steps** halved while **tokens** stayed constant.
If so, rerun with the learning rate scaled for the new batch (square-root rule
as a first attempt) and warmup lengthened proportionally, and see whether the
gap closes. If the loss is still worse, you have exceeded the critical batch
size for this model and data, at which point additional parallelism buys wall
clock and not quality — which is a real and reportable finding, and the reason
gradient accumulation exists as a knob independent of device count.
