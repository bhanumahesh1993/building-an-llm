# Chapter 11 — Transformer Blocks — answers

**1. Pre-norm versus post-norm.**

$$\text{pre:}\quad x_{\ell+1} = x_\ell + F(\mathrm{Norm}(x_\ell)) \qquad
\text{post:}\quad x_{\ell+1} = \mathrm{Norm}\big(x_\ell + F(x_\ell)\big)$$

Differentiating with respect to the block input:

$$\frac{\partial x_{\ell+1}}{\partial x_\ell}\bigg|_{\text{pre}} = I + F' \cdot \mathrm{Norm}' \qquad
\frac{\partial x_{\ell+1}}{\partial x_\ell}\bigg|_{\text{post}} = \mathrm{Norm}' \cdot (I + F')$$

The term that explains the difference is the **leading $\mathrm{Norm}'$ in the
post-norm form**. In pre-norm the identity $I$ stands outside every
transformation, so the product over $L$ blocks contains a clean $I$ term and
the gradient to layer 0 is bounded below. In post-norm the whole sum,
identity included, is multiplied by the normalization Jacobian, so the product
over $L$ blocks is $\prod_\ell \mathrm{Norm}'_\ell (I + F'_\ell)$ — there is no
term free of a $\mathrm{Norm}'$ factor. Since $\mathrm{Norm}'$ has spectral
norm below 1 (it projects out the component along the input and rescales),
the product shrinks geometrically with depth. That is why post-norm needs
careful warmup and gets harder as $L$ grows, and pre-norm does not.

**2. RMSNorm versus LayerNorm.**

The argument: LayerNorm's stabilizing effect comes from the **rescaling** by
the standard deviation, which bounds the activation magnitude entering the
next layer. The **recentering** — subtracting the mean — was assumed to matter
because it appears in the definition, but ablations show it contributes
essentially nothing to training stability in a transformer, whose residual
stream does not have a systematic mean offset to remove.

Three costs deleting it removes:

- **A reduction.** The mean is a separate pass over the feature dimension
  before the variance can be computed against it; RMSNorm needs one pass for
  the sum of squares.
- **A parameter vector.** The learned bias $\beta$ goes away with the
  recentering it was compensating for, which also removes it from the
  optimizer's no-decay group.
- **A numerical subtraction.** Computing $x - \mu$ in reduced precision loses
  significance when $\mu$ is close in magnitude to $x$, and the subsequent
  variance is computed on the already-lossy difference.

**3. The 2/3 width adjustment for SwiGLU.**

A plain MLP at 4× expansion has two matrices: $d \times 4d$ up and
$4d \times d$ down, for $8d^2$ parameters.

SwiGLU has three: gate $d \times h$, up $d \times h$, and down $h \times d$,
for $3dh$ parameters. Setting them equal:

$$3dh = 8d^2 \quad\Longrightarrow\quad h = \tfrac{8}{3}d = \tfrac{2}{3} \cdot 4d$$

So the hidden width is two-thirds of what it would be under a two-matrix MLP
at the same expansion ratio. `GPTConfig.hidden_dim` applies exactly this and
then rounds up to a multiple of 256 (32 for narrow models) so the shapes stay
friendly to tensor cores.

**4. A pre-norm model missing its final norm.**

The test that fails is **untrained loss $\approx \ln V$**.

The pre-norm residual stream is never normalized on the residual path itself,
so its magnitude grows with depth — roughly as $\sqrt{L}$ at initialization,
and considerably more after training. The final norm before the language-model
head is what brings it back to unit scale. Without it, the head receives
inputs several times larger than expected and produces logits several times
larger, so the softmax is far more peaked than it should be at
initialization.

Numerically: the loss comes out **substantially above $\ln V$**, not below.
The model is confidently wrong on a uniformly random target, so the
cross-entropy of the true token under a peaked-but-arbitrary distribution
exceeds the uniform value. On the `small` config you would expect something in
the 12–20 range against $\ln 32000 = 10.37$, and the gap widens with depth —
which is the tell, since a mere initialization-scale error does not depend on
$L$.

**5. Weight tying: 38.6M on 124M, 3% on 6.6B.**

The tied embedding saves $V \cdot d$ parameters, once. The rest of the model
scales as roughly $12Ld^2$ (attention plus MLP per layer).

$$\text{fraction saved} \approx \frac{Vd}{12Ld^2 + Vd} = \frac{V}{12Ld + V}$$

At GPT-2 small ($V = 50257$, $d = 768$, $L = 12$): $Vd = 38.6$M against a total
near 124M — about 31%. At 6.6B, $d$ and $L$ have both grown by roughly an
order of magnitude while $V$ is unchanged, so the denominator grows as $Ld$
while the numerator is constant — the fraction falls to a few percent.

The rule it implies: **weight tying is a large win for small models and a
rounding error for large ones**. Below about a billion parameters, tie; above
it, the decision should be made on quality rather than on parameter count,
since the saving no longer matters and an untied head has slightly more
freedom. It also explains why vocabulary-size decisions (Chapter 7) are much
more consequential for small models.
