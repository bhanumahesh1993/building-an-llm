# Chapter 17 — Training Stability and Debugging — answers

**1. Why a non-finite gradient reaching `optimizer.step()` is unrecoverable.**

Adam's update touches every parameter: $m \leftarrow \beta_1 m + (1-\beta_1)g$
and $v \leftarrow \beta_2 v + (1-\beta_2)g^2$. If any element of $g$ is `nan`
or `inf`, that element of $m$ and $v$ becomes non-finite, and the parameter it
updates becomes non-finite. On the next forward pass that parameter poisons
every activation downstream of it, so the whole model is `nan` within one
step — and the optimizer state is `nan` too, so reloading the weights alone
does not fix it.

The implication: the finiteness check belongs **after the backward pass and
after gradient unscaling, but before the optimizer step** — the last moment at
which skipping is still free. Checking after the step is checking a corpse.
`Trainer.train_step` places it there, and a failed check skips the step and
zeroes the gradients rather than raising, because a single bad micro-batch
should cost one step and not the run.

**2. Loss descending faster than any comparable run.**

Three checks, in order of cost:

1. **Compare against $\ln V$ at step 0 and against a known-good run at step
   100.** A leaking mask shows up immediately: the loss starts near $\ln V$
   correctly but drops far too fast in the first hundred steps, because
   copying is easy.
2. **Run the causality perturbation test.** Change token $t+1$ and assert the
   logits at $t$ are unchanged. This is `tests/test_attention.py` and it takes
   seconds; it is decisive rather than suggestive.
3. **Sample from the checkpoint.** A model with a leaking mask generates
   fluently while its loss says it should be superhuman, and the gap between
   the two is the tell. If the samples are as good as the loss implies, the
   run is genuinely good.

The order matters: the first is free and rules in the hypothesis, the second
is cheap and settles it, the third is the confirmation you would want before
telling anyone.

**3. Throughput down 40%, GPU utilization low.**

The single experiment: **replace the dataloader with a synthetic batch
generator that returns a preallocated tensor, and rerun.**

- If throughput **returns to normal**, the input pipeline is the cause — disk,
  network storage, decode, or worker starvation.
- If throughput **stays low**, the pipeline is exonerated and the cause is on
  the device side: thermal or power throttling, a driver or library change
  that altered kernel selection, a noisy neighbour on shared hardware, or ECC
  errors forcing retries.

It rules out half the search space in one run and needs no profiler. Follow it
with `nvidia-smi -q -d PERFORMANCE` for throttle reasons if the second branch
is taken, and with the loader's own timing counters if the first is.

**4. Attention logit magnitude versus gradient norm.**

**Attention logits** warn about **entropy collapse**, which is a *forward*
pathology. Logits climbing past roughly 50–100 mean the softmax is saturating
toward one-hot, the attention Jacobian is going to zero, and the layer is
about to stop learning what to attend to. This happens while the loss is still
descending and the gradient norm is entirely normal, so the gradient norm
cannot see it.

**Gradient norm** warns about **update magnitude**, which is a *backward*
pathology. A spike means this batch is about to move the parameters much
further than usual, from a bad batch, a numerical problem, or a genuine
distribution shift. Attention logits cannot see it because a healthy attention
pattern is compatible with an enormous gradient somewhere else in the model.

The two are near-independent, which is why `ActivationMonitor` reports both
and why a stability dashboard with only one of them is blind in one direction.

**5. A recipe that works at 50M and diverges at 1.5B.**

Three mechanisms, each with a diagnostic that would have predicted it:

- **Attention logit growth is depth- and width-dependent.** The pre-softmax
  logit scale grows with the norm of the queries and keys, which grows with
  depth. At 50M the logits stay in a safe range; at 1.5B they cross into
  saturation. *Diagnostic:* plot maximum attention logit against depth in the
  ablation and extrapolate. A rising trend at 50M predicts a crossing at 1.5B.
- **The learning rate was tuned at the wrong batch size.** Larger models are
  trained with larger global batches, and the stable learning rate does not
  transfer. *Diagnostic:* run the 50M ablation at two batch sizes and fit how
  the maximum stable learning rate moves; if it moves, the recipe is not a
  recipe, it is one point.
- **Numerical range.** Activations in the residual stream grow with depth
  (Chapter 3), and at 1.5B in BF16 the stream can approach the precision limit
  where the residual addition loses the small update entirely. *Diagnostic:*
  record activation RMS per layer in the ablation and extrapolate to the
  target depth; a linear trend in $\sqrt{L}$ tells you the value at 1.5B.

The general lesson is that an ablation gives you one point, and a point is not
a trend. `monitor_every` in the train configs exists so the ablation produces
the trends rather than only the endpoint. Run `make sanity` before any run you
intend to pay for.
