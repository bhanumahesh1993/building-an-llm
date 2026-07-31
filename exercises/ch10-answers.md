# Chapter 10 — Self-Attention from First Principles — answers

**1. Variance of $q \cdot k$, and the softmax Jacobian.**

For independent components with mean 0 and variance 1,

$$\mathrm{Var}(q \cdot k) = \mathrm{Var}\!\left(\sum_{i=1}^{d} q_i k_i\right) = \sum_{i=1}^{d} \mathrm{Var}(q_i k_i) = d$$

so the standard deviation grows as $\sqrt{d}$, and dividing by $\sqrt{d}$
restores unit variance.

Without the rescaling, logits at $d = 128$ have standard deviation $\approx
11$, so the largest in a row is typically several units above the rest and the
softmax is nearly one-hot. The softmax Jacobian is
$\partial p_i/\partial x_j = p_i(\delta_{ij} - p_j)$. When $p$ is nearly
one-hot, every $p_i$ is near 0 or near 1, and $p_i(1 - p_i) \approx 0$ in both
cases — the Jacobian is nearly the zero matrix. The gradient through the
attention weights vanishes, and the layer stops learning *what to attend to*
while still passing values through. It is a saturation failure, and it appears
at initialization, before any training has happened.

**2. Why the mask is additive and pre-softmax.**

**Information leakage.** A multiplicative post-softmax mask zeroes the
disallowed entries *after* they have already participated in the normalizer.
The remaining probabilities no longer sum to 1, and the amount by which they
fall short is a function of the masked-out scores — so the future has changed
the present. Renormalizing afterwards does not fix it either: the renormalized
distribution still depends on the masked scores through the sum that was
divided out. Pre-softmax masking excludes them from the normalizer entirely.

**Numerics.** Adding $-\infty$ (or a large negative number) before the
exponential makes $e^{-\infty} = 0$ exactly, contributing nothing to the sum.
Multiplying by zero after the softmax means the exponentials were still
computed, so a large masked score can overflow the softmax *before* it is
zeroed — the row becomes `nan` and the mask never gets a chance to act.

**3. Twelve heads of 64 versus one head of 768.**

Both have $768 \times 768$ projections and identical FLOP counts. The
twelve-head version buys the ability to attend to **several different things
at once**: each head has its own softmax, so it can produce twelve distinct
attention distributions and mix twelve different weighted averages of
subspaces. A single head has one softmax and therefore one distribution — if
the token needs both the subject of the sentence and the opening bracket, one
head must split its mass and get a blend of both.

What it gives up: **per-head expressiveness**. Each head's score is an inner
product in a 64-dimensional subspace rather than a 768-dimensional one, so the
rank of $W_QW_K^\top$ per head is at most 64. Any single distinction requiring
a higher-rank query-key interaction cannot be represented in one head. In
practice the trade favours many heads heavily, which is why the parameter is
head *count* and the dimension is whatever falls out — but the trade is real,
and it is the reason GQA reduces KV heads rather than head dimension.

**4. When the attention core costs more than the projections.**

Per layer, per sequence of length $T$ and width $d$:

- four projections: $4 \cdot 2Td^2 = 8Td^2$ FLOPs
- attention core (scores + value multiply): $2 \cdot 2T^2d = 4T^2d$ FLOPs

Setting them equal: $4T^2 d = 8Td^2 \Rightarrow T = 2d$.

The threshold depends only on $d$ because both terms carry one factor of $T$
and one factor of $d$ that cancel; what remains is the ratio of the remaining
$T$ to the remaining $d$. For $d = 768$ that is $T = 1536$; for $d = 4096$,
$T = 8192$. This is also the answer to Chapter 45's first question, and it is
why a wider model tolerates a longer context before attention dominates.

**5. Thirty percent of mass on position 0.**

**Not a bug.** This is the attention-sink phenomenon, and it follows from what
a softmax row must satisfy: **its entries sum to exactly 1**. There is no
"attend to nothing" option. When a head has no relevant source for a given
query — which is most heads on most tokens — it still has to put its mass
somewhere, and the first position is the one every query can see under the
causal mask, at every layer, for every sequence. It becomes the default sink.

The diagnostic that distinguishes it from a real bug: a sink shows up as mass
on position 0 (or the BOS token) *with the rest of the row still varying
sensibly*. A bug shows up as mass on position 0 with the rest of the row
uniform or frozen. Removing the first token from a prompt and watching quality
collapse is the classic confirmation — and it is why streaming attention
implementations keep the first few tokens permanently in the cache.

Render your own with `python -m llmbook.model.attention --plot`.
