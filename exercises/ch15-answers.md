# Chapter 15 — Optimization Algorithms — answers

**1. L2 versus AdamW.** See Chapter 3, question 3, for the full derivation.
Briefly: L2 folds $\lambda w$ into the gradient, which Adam then divides by
$\sqrt{\hat v}$, so the realized decay is $\eta\lambda w/(\sqrt{\hat v} +
\epsilon)$ — inversely proportional to that parameter's own gradient scale.
Parameters with small gradients get decayed hardest. AdamW applies
$w \leftarrow w - \eta\lambda w$ outside the adaptive step, so every parameter
decays at the same relative rate. Under SGD there is no denominator and the
two are algebraically identical.

**2. Why $\beta_2 = 0.95$ rather than 0.999.**

**Batch size.** LLM pretraining uses global batches of hundreds of thousands
to millions of tokens. The gradient estimate from one such batch is already
low-variance, so the second-moment estimate does not need a long window to be
stable — and a long window is actively harmful, because it makes $\hat v$ lag
the true curvature. $\beta_2 = 0.999$ has an effective memory of about a
thousand steps; on a 50,000-step run that is 2% of the schedule spent adapting
to conditions that no longer hold.

**Data distribution.** Text is far more heterogeneous than a vision dataset:
a batch of code, a batch of prose, and a batch of tables produce genuinely
different gradient scales. A long second-moment window averages across those
regimes and under-scales the current one. A shorter window tracks the local
scale, which is also why $\beta_2 = 0.95$ makes the optimizer *more* reactive
to a loss spike — it notices the change in gradient scale within tens of steps
rather than hundreds.

**3. Bytes per parameter for BF16 AdamW.**

| component | bytes/param |
|---|---|
| BF16 weights (used in the forward/backward) | 2 |
| BF16 gradients | 2 |
| FP32 master weights | 4 |
| FP32 Adam first moment | 4 |
| FP32 Adam second moment | 4 |
| **total** | **16** |

ZeRO stage 1 shards the **optimizer state** across ranks — the FP32 master
weights and both moments, so **12 of the 16 bytes**, leaving 4 replicated per
rank. At 8 ranks that turns 16 bytes/param into $4 + 12/8 = 5.5$ bytes/param.
Stage 2 additionally shards the gradients (2 more bytes), stage 3 the
parameters themselves.

**4. Newton–Schulz orthogonalization.**

It drives all the singular values of the momentum matrix toward 1, producing
(approximately) the orthogonal factor of its polar decomposition — the
update direction is preserved, the *conditioning* is discarded.

The expectation that this helps: gradient matrices in a transformer are
typically dominated by a few large singular directions, so a raw momentum step
moves far along those and barely at all along the rest. Equalizing the
spectrum means every direction in the layer's subspace receives a comparable
update, which uses the whole capacity of the matrix rather than the top few
directions. It is also why Muon applies only to 2-D parameters: the argument
is about matrix conditioning and does not apply to a vector.

Label it as the book does: Muon has no paper. The primary source is
`kellerjordan.github.io/posts/muon/`, and `llmbook/train/optim.py` implements
it with `orthogonality_error()` beside it so you can measure the claim rather
than accept it.

**5. One run, publishable checkpoints at three token budgets.**

Choose **WSD** (warmup–stable–decay). Cosine cannot do this: its shape depends
on `total_steps`, so a checkpoint taken partway through a cosine schedule is at
a high learning rate and is not a finished model — its loss is well above what
the same compute would give a properly annealed run.

WSD holds a constant learning rate through a long stable phase, and the decay
is short (about 10% of the run). So: run the stable phase, and **at each of
the three budgets, branch** — copy the checkpoint, run a short decay to the
floor on the copy, and keep that as the publishable model. Then continue the
original from the un-decayed stable-phase checkpoint to the next budget.

You pay three short decay phases instead of two extra full runs. That is the
whole argument for WSD, and it is why `configs/train/research.yaml` uses it
while the shorter local and cloud configs use cosine.

Render any of these with `python scripts/plot_schedule.py --compare` before
spending a GPU-hour on them.
