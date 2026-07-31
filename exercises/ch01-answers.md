# Chapter 1 — What Is an LLM? — answers

**1. Two components that survived, two that were replaced.**

Survived: the **residual stream** with its additive connections, and
**multi-head attention** as the mechanism for mixing across positions. Both
are structurally identical in 2026 to the 2017 paper; what changed around
them is bookkeeping, not mechanism.

Replaced, with the problem each replacement solved:

- **Learned absolute position embeddings → RoPE.** Absolute embeddings have
  no defined value past the table's length, so a model cannot be evaluated at
  a context it was not trained at, and the table is one more thing to
  initialize and tie. RoPE encodes position as a rotation applied to queries
  and keys, which makes the attention score depend on the *relative* offset
  and lets the scheme be stretched (linear, NTK, YaRN) to extend context after
  training.
- **Post-norm LayerNorm → pre-norm RMSNorm.** Post-norm puts a normalization
  on the residual path itself, so the gradient to early layers passes through
  every norm in the stack and depth becomes a training-stability problem
  requiring careful warmup. Pre-norm leaves the residual path clean. RMSNorm
  additionally drops the mean subtraction, removing one reduction, one
  parameter vector, and one source of numerical fuss without measurable cost.

Also defensible: GELU/ReLU → SwiGLU (better quality per parameter), and MHA →
GQA (KV cache size at inference).

**2. What Chinchilla established.**

Hoffmann et al. (arXiv:2203.15556) established that, *for a fixed training
compute budget*, the loss-minimizing allocation grows parameters and training
tokens at approximately equal rates — so the models of the GPT-3 era were
substantially undertrained for their size. They fit this three ways over
roughly 400 models and got consistent exponents near 0.5.

"20 tokens per parameter" is a *ratio read off one point on that fit*, at the
scale and corpus they used. It is a summary of a curve, not a claim in the
paper. It does not hold across corpora of different quality, it moves with the
tokenizer's compression, and — crucially — it answers a question about
training compute alone, which is not the question most people asking it
actually have.

**3. When to train far past compute-optimal.**

When you intend to *serve* the model. Chinchilla optimizes training FLOPs;
inference cost scales with parameters and with the number of requests, not
with the tokens you trained on. If a model will answer a billion queries, a
smaller model trained on more tokens is cheaper over its lifetime even though
it cost more to train.

You are trading **training compute** (more, and spent once) against
**inference cost and memory footprint** (less, and spent forever), plus the
secondary benefits of a smaller model: it fits on cheaper hardware, quantizes
into a smaller artifact, and leaves more KV-cache room per device. The
crossover is a function of expected query volume; below some volume,
Chinchilla-optimal is genuinely the right answer.

**4. 2.78T total, 104.2B active.**

- **Training FLOPs are governed by the active count.** The $6ND$ estimate
  counts multiply-accumulates actually performed per token, and a
  mixture-of-experts model routes each token to only a few experts. Use
  104.2B.
- **Memory to hold the weights is governed by the total count.** Every expert
  must be resident somewhere, because any token might route to it. Use 2.78T.

They differ because MoE decouples capacity from per-token computation — that
is the entire point of the architecture. This is also why a single headline
"parameter count" for an MoE model is close to meaningless, and why
`configs/model/moe.yaml` and `moe_accounting()` report both.

**5. The no-loss-spikes optimizer claim.**

Before using it, you would want: the **baseline it was compared against**
(AdamW tuned how hard, by whom?); whether the comparison used **matched
compute or matched steps**; the **learning-rate sweep** for both arms, since
"no spikes" is trivially achievable by lowering the LR; **wall-clock cost per
step**, because a stable optimizer that is 30% slower is not a win; and
evidence it has been reproduced **at a scale you can reach**, since a result
demonstrated only at 1T parameters is untested at yours.

What you take regardless: the **failure descriptions**. Reports of this kind
are usually honest about *which* instabilities they saw — attention logit
growth, a particular layer's gradient norm, the step at which it happened —
and those observations are useful diagnostics whether or not you adopt the
optimizer. The mechanism claim may not transfer; the symptom catalogue does.

Muon is the live example. It has no paper, its primary source is
`kellerjordan.github.io/posts/muon/`, and the repository implements it in
`llmbook/train/optim.py` so you can measure it rather than believe it.
