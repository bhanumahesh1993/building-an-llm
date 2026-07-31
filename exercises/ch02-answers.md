# Chapter 2 — Mathematical Foundations — answers

Run `notebooks/02_math_foundations.ipynb` alongside these; questions 2, 3 and
5 are all cells in it.

**1. Cross-entropy against one-hot, and the KL floor.**

Cross-entropy is $H(p, q) = -\sum_i p_i \log q_i$. When $p$ is one-hot at
index $t$, every term but one is zero and the sum collapses to
$-\log q_t$ — the negative log-likelihood of the observed token. There is no
approximation; the two are the same expression under a one-hot target.

The decomposition $H(p, q) = H(p) + D_{\mathrm{KL}}(p \parallel q)$ says your
loss is the sum of two parts: the **entropy of the data**, which no model can
reduce, and the **KL divergence from the data to your model**, which is the
only part training can touch. So the loss curve is descending toward $H(p)$,
not toward zero. That floor is the irreducible uncertainty of the next token
given the context, and it is why a perplexity of 7 on natural text is
excellent while a perplexity of 1 would mean the text was deterministic.

**2. Shift invariance of softmax.**

$$\frac{e^{x_i - c}}{\sum_j e^{x_j - c}} = \frac{e^{-c} e^{x_i}}{e^{-c}\sum_j e^{x_j}} = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

The constant factors out of numerator and denominator and cancels exactly.
Because the cancellation is algebraic rather than approximate, subtracting the
row maximum is an *identity*, not a numerical trick that trades accuracy for
range — the answer you compute after subtracting is the answer you would have
computed in exact arithmetic.

**3. First-batch loss of 4.1 on a 32,000-token vocabulary.**

$\ln 32000 = 10.37$, so 4.1 is far too low. Two distinct explanations:

- **The labels are not the next token.** The most common form is a shift bug:
  the model is being asked to predict the token it has just been shown, which
  it can solve by copying. Distinguish it by asserting
  `y[0, :-1] == x[0, 1:]` on one batch, or by sampling — a copy model repeats
  its last input character forever. Chapter 13's notebook walks this end to
  end.
- **The effective vocabulary is much smaller than 32,000.** If the corpus
  only ever uses a few hundred token IDs (a tiny corpus, a mis-loaded
  tokenizer, or padding dominating the batch), the model reaches a low loss by
  learning the marginal distribution. Distinguish it by counting distinct
  token IDs in a batch: $e^{4.1} \approx 60$, so if the batch contains about
  sixty distinct tokens this is the explanation.

The test that separates them: shuffle the labels within the batch. Under the
shift bug the loss jumps to $\ln V$; under a small effective vocabulary it
jumps only to the log of the effective size.

**4. Why reverse-mode, and what it costs.**

A neural network is a map $\mathbb{R}^n \to \mathbb{R}$ with $n$ in the
billions and one scalar output. Forward-mode differentiation costs one pass
per *input* dimension; reverse-mode costs one pass per *output* dimension.
With one output, reverse-mode gets the entire gradient in a single backward
pass — a factor of $n$ better.

The resource it costs is **memory**. Reverse mode has to evaluate the chain
rule from the output backward, which means the intermediate activations
computed on the forward pass must still be available when the backward pass
reaches them. Activation memory is the price of the gradient, and it is the
quantity Chapter 20's activation checkpointing trades back against compute.

**5. Why BF16 despite lower precision.**

FP16 splits its fifteen non-sign bits as 5 exponent + 10 mantissa. BF16 splits
them as 8 exponent + 7 mantissa — the same exponent field as FP32.

Consequently BF16 has FP32's **dynamic range** ($\approx 3.4 \times 10^{38}$)
with three fewer decimal digits of precision, while FP16 overflows at 65,504.
In training, the quantity that reaches the top of the range is the gradient,
and the quantity that reaches the bottom is a small gradient underflowing to
zero — both range problems, not precision problems. Precision loss, meanwhile,
is largely absorbed by the FP32 master weights inside the optimizer.

The mechanism BF16 lets you delete is **loss scaling** (and with it the
`GradScaler`, its dynamic scale, and its skipped steps). FP16 needs the loss
multiplied by a large constant to lift gradients out of the subnormal range
before the backward pass, and divided again before the optimizer step. BF16
needs none of it, which removes a whole class of "the run silently skipped
every step for an hour" failure.
