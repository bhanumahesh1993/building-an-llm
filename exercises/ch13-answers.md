# Chapter 13 — The Language Modeling Objective — answers

Every question here is a cell in `notebooks/13_objective.ipynb`.

**1. Why the chain rule makes language modeling tractable.**

$P(x_1 \dots x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$ turns one
intractable distribution over $V^T$ sequences into $T$ tractable
distributions over $V$ tokens. Each factor is a softmax over the vocabulary —
a normalization you can actually compute — and the whole sequence likelihood
is their product, which in log space is a sum.

If the factorization did not hold you would need a model of the joint
directly, which means either an explicit normalizer over all $V^T$ sequences
(computationally impossible for any interesting $T$) or an energy-based model
with an intractable partition function, trained by MCMC or a contrastive
approximation. You would also lose generation-as-sampling: the chain rule is
what makes "sample one token, append, repeat" a correct sampler from the
joint.

**2. Loss 0.4 on a 50,257-token vocabulary after one epoch.**

$\ln 50257 = 10.8$; a loss of 0.4 corresponds to a perplexity of 1.5, which
would mean the model is choosing between about one and a half tokens at every
position. No language model is that good, and no model gets there in one
epoch.

Check the label shift first: assert `y[0, :-1] == x[0, 1:]` on one batch. The
overwhelmingly likely cause is that the model is being asked to predict the
token it was just shown, which it solves by copying. Second check: sample from
it. A copy model repeats its last input token forever, and the failure is
unmistakable in two lines of output and invisible in the loss curve.

Third, if both pass: check whether padding dominates the loss denominator with
a mask that assigns weight to pad tokens the model trivially predicts.

**3. Teacher forcing, and why RL is the structural answer.**

Teacher forcing conditions each prediction on the *ground-truth* prefix rather
than on the model's own previous outputs, which makes training parallel across
positions and stable.

The gap it creates is exposure bias: at generation time the model conditions
on its own outputs, which contain errors it never saw during training, and
those errors compound because each one shifts the context further off the
training distribution. Reinforcement learning is the structural answer because
it optimizes the model *on its own samples* — the trajectory distribution
being scored is the one the model will actually produce, so the states it
learns to handle are the states it will actually be in. That is precisely what
on-policy distillation (Chapter 39) and GRPO (Chapter 31) exploit, and it is
why both are "train on your own generations" methods.

**4. Perplexity 18 at $V = 32000$ versus 24 at $V = 128000$.**

You can conclude **nothing** about which model is better. Perplexity is per
token, and the two models tokenize the same text differently: the
128k-vocabulary model packs more text into each token, so each prediction is
harder and the per-token perplexity is higher for the same underlying quality.

To conclude anything you need a **tokenizer-independent metric on the same
text** — bits per byte:

$$\text{bpb} = \frac{\text{total nats}}{\ln 2 \cdot \text{total bytes}}$$

which requires knowing each model's total token count and the corpus's byte
count. `llmbook/eval/perplexity.py` reports both, and Chapter 23 argues that
only the second belongs in a comparison table.

**5. Packing improves validation loss, short-document task gets worse.**

Most likely cause: **the document boundary mask is off**. Packing concatenates
several documents into one sequence; without a mask, attention crosses the
boundaries and the model learns that the tokens after a document end are
predictable from the tokens before it. On a packed validation set that is a
genuine signal and the loss improves. On a short document evaluated alone,
the model has learned to expect preceding context that is not there, and it
underperforms.

The confirming experiment: evaluate the *same* checkpoint two ways — on packed
sequences and on one document per sequence with padding — and compare. If
packing is the cause, the packed number is much better than the unpacked one,
and the gap closes when you re-evaluate a model trained with the mask on.
Alternatively, inspect the attention mask directly:
`document_boundary_mask()` in `llmbook/data/loader.py` builds it, and
`tests/test_loss_sanity.py` asserts it reaches attention.
