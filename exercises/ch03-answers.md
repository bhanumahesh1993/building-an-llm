# Chapter 3 — Deep Learning Foundations — answers

`notebooks/03_dl_foundations.ipynb` measures questions 1, 2 and 5.

**1. Fan-in initialization, and what it misses.**

For $y = Wx$ with independent zero-mean components,
$\mathrm{Var}(y_i) = \sum_{j=1}^{n_{\text{in}}} \mathrm{Var}(W_{ij})\mathrm{Var}(x_j) = n_{\text{in}} \sigma_W^2 \sigma_x^2$.
Requiring $\mathrm{Var}(y) = \mathrm{Var}(x)$ gives
$\sigma_W = 1/\sqrt{n_{\text{in}}}$. ReLU zeroes half the distribution and
halves the variance, so Kaiming multiplies by $\sqrt{2}$.

What the rule does not provide: it keeps variance constant **through a
layer**, but a transformer's residual stream is not a chain of layers — it is
a *sum*. Each block adds its output to the stream, so with $L$ blocks the
stream's variance grows roughly linearly in $L$ even when every individual
layer is perfectly conditioned. The fan-in rule has nothing to say about that,
because it never sees the addition. The fix is the extra
$1/\sqrt{2L}$ factor on the projections that write into the stream.

**2. Why depth scaling applies only to residual writers.**

The factor exists to compensate for the *accumulation* of $2L$ additions into
one running sum. Only the matrices whose outputs are added to the residual
stream — the attention output projection and the MLP down-projection —
contribute to that sum, so only they need shrinking.

Apply it everywhere and you shrink the Q/K/V and up/gate projections too.
Those feed *into* a sublayer, not into the stream, so scaling them down
reduces the variance entering attention and the MLP by a factor of $2L$. In
attention that shrinks the pre-softmax logits toward zero, which makes every
attention row nearly uniform at initialization; in the MLP it pushes SwiGLU
into its near-linear region. The model still trains, but it starts from a
much worse point and the early loss curve is visibly slower — a defect that
looks like a bad learning rate and is not.

**3. L2 versus decoupled decay under Adam.**

L2 adds $\lambda w$ to the gradient *before* the optimizer sees it:
$g \leftarrow g + \lambda w$. Adam then divides by $\sqrt{\hat v}$, the
running second-moment estimate. So the effective decay applied to weight $w$
is $\eta \lambda w / (\sqrt{\hat v} + \epsilon)$ — **inversely proportional to
that parameter's own gradient magnitude**. Parameters with small gradients get
decayed hard; parameters with large gradients barely get decayed at all. That
is the opposite of what regularization is supposed to do.

AdamW applies the decay outside the adaptive step:
$w \leftarrow w - \eta \lambda w$, independent of $\hat v$. Every parameter is
pulled toward zero at the same relative rate.

Under plain SGD there is no per-parameter denominator, so
$w \leftarrow w - \eta(g + \lambda w)$ and $w \leftarrow w - \eta g - \eta\lambda w$
are the same update, and the distinction does not arise.

**4. Why batch norm is a poor fit; what layer norm changes.**

- **It couples examples in a batch.** BatchNorm's statistics are computed
  across the batch dimension, so one sequence's activations depend on the
  others in its batch. In a language model that breaks the causal contract at
  inference (batch composition changes the output) and makes distributed
  training require cross-rank statistics.
- **It has no sensible answer for variable-length sequences and
  autoregressive decoding.** At generation time the batch is one token wide
  and the running statistics were estimated on training-shaped batches; the
  train/inference mismatch is severe and grows with the length distribution.

(A third, equally acceptable: the statistics are unstable at the small
per-device batch sizes large-model training actually uses.)

LayerNorm normalizes **across the feature dimension of a single position**,
using no information from any other example or position. That makes it
batch-independent, length-independent, and identical in training and
inference.

**5. Gradient of a residual stack.**

For $x_{\ell+1} = x_\ell + F_\ell(x_\ell)$,

$$\frac{\partial x_{\ell+1}}{\partial x_\ell} = I + \frac{\partial F_\ell}{\partial x_\ell}, \qquad \frac{\partial x_L}{\partial x_0} = \prod_{\ell=0}^{L-1}\left(I + \frac{\partial F_\ell}{\partial x_\ell}\right)$$

Expanding the product gives $I$ plus a sum of terms each containing at least
one Jacobian factor. The **identity term $I$** is what prevents vanishing
gradients: it survives the product regardless of how small the $\partial F$
factors are, so the gradient reaching layer 0 is bounded below by the gradient
at layer $L$ rather than by a product of $L$ numbers each below 1.

The notebook measures exactly this: without the skip, the gradient at layer 0
falls about sixteen orders of magnitude between depth 2 and depth 32; with
it, it rises slightly.
