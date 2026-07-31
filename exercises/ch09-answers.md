# Chapter 9 — Embeddings and Position — answers

**1. Permutation equivariance, and why a causal decoder is not.**

Unmasked self-attention computes $\mathrm{softmax}(QK^\top/\sqrt{d})V$ where
$Q = XW_Q$, $K = XW_K$, $V = XW_V$ are applied row-wise. Permuting the rows of
$X$ by a permutation matrix $P$ gives $PQ$, $PK$, $PV$, so the score matrix
becomes $PQK^\top P^\top$; the softmax is row-wise and commutes with the
permutation, and the output is $P \cdot \mathrm{softmax}(QK^\top)V$. So
permuting the input permutes the output identically — equivariance.

A causal decoder is not equivariant because the mask is **not a function of
the input**: it is a fixed lower-triangular matrix indexed by absolute
position. Adding $M$ before the softmax gives $PQK^\top P^\top + M$, and $M$
does not transform with $P$. So the mask itself injects order information —
which is why a causal decoder without any positional encoding is not
completely position-blind, and why NoPE is even discussable.

**2. What RoPE does with the frequencies.**

Sinusoidal encoding *adds* $\sin/\cos$ features of the position to the
embedding and leaves it to the model to learn, from those features, that
attention should depend on the difference of positions. Nothing enforces it;
the model has to discover the trigonometric identity in its weights.

RoPE instead *rotates* the query and key vectors by an angle proportional to
position. Because a rotation is orthogonal, the inner product of a rotated
query at position $m$ and a rotated key at position $n$ depends only on
$m - n$:

$$\langle R_m q, R_n k \rangle = \langle q, R_{n-m} k \rangle$$

Relative dependence is built into the algebra rather than learned. That
changes extrapolation because at an unseen position $m > $ training length,
sinusoidal features are out of distribution and the learned mapping has no
defined behaviour, whereas RoPE's rotation is still well defined — what
degrades is only the *rotation count* on high-frequency dimensions, which is
the specific failure that interpolation and NTK scaling address.

**3. Why RoPE is applied to Q and K but never V.**

From the derivation above, the relative-position property comes from the inner
product $\langle R_m q, R_n k\rangle = \langle q, R_{n-m}k\rangle$ — the two
rotations combine because one is transposed against the other inside a dot
product. Values never appear inside that dot product; they are the thing being
*averaged*, weighted by the attention probabilities.

Rotating $V$ would therefore add no positional information to the score at
all, and would instead rotate the output of the layer by a
position-dependent amount, corrupting the residual stream with a
transformation that has nothing to do with attention and that the next layer
would have to undo. The asymmetry follows from where the rotations cancel, not
from convention.

**4. Position interpolation versus NTK-aware scaling.**

RoPE's frequencies are a geometric progression $\theta_i = b^{-2i/d}$: low
index means high frequency (fast rotation), high index means low frequency
(slow rotation).

- **Position interpolation** divides *every* position index by the extension
  factor $s$. It compresses all dimensions equally, so the high-frequency
  dimensions — which were doing fine-grained local discrimination — now rotate
  $s$ times more slowly and lose local resolution. That is a change to
  behaviour *inside* the original context window, which is why PI degrades
  short-context quality and needs fine-tuning to recover.
- **NTK-aware base scaling** increases the base $b$ instead. Because the
  frequencies are $b^{-2i/d}$, raising $b$ barely moves the high-frequency
  (small $i$) dimensions and moves the low-frequency (large $i$) ones a lot.
  The dimensions that were already resolving local structure are left alone,
  and only the ones responsible for long-range position get stretched.

That is what makes NTK safer without fine-tuning: it does not disturb the
behaviour the model already learned within its training length. YaRN
formalizes the split with an explicit wavelength criterion, interpolating only
the dimensions whose wavelength exceeds the training context.

**5. Kimi K3's million-token NoPE claim.**

Two reasons it does not license removing RoPE from your model:

- **It is a single-source, unreplicated result at a scale you cannot check.**
  The book labels it EXPERIMENTAL for exactly this reason. NoPE's ability to
  infer position from the causal mask alone is a real phenomenon, but the
  reported behaviour at a million tokens depends on the whole training recipe
  — data mixture, length curriculum, and the hybrid stack it sits inside — and
  none of that transfers by citation.
- **The claim is about a hybrid architecture, not a NoPE model.** K3 uses NoPE
  in its *global* attention layers, with other layer types carrying positional
  structure. Removing RoPE from a uniform stack is a different experiment, and
  the evidence does not cover it. Small NoPE models are known to have weaker
  length generalization, so at your scale the prior points the other way.

The right response is the one Chapter 49 prescribes for any frontier claim:
write it down with its date and its source, state what evidence would change
your mind, and run `make ablate-pos` on your own model — three tiny models at
`mode` in `{rope, nope, learned}`, with a perplexity table at 1×, 2×, and 4×
the training length. It takes minutes and it is evidence about *your* setup.
