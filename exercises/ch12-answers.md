# Chapter 12 — Building a GPT-Style Model — answers

Check every formula here against `GPTConfig.param_breakdown()`, which counts
real matrices rather than using the $12Ld^2$ shorthand.

**1. Parameter count.**

With vocabulary $V$, width $C$ (the residual width), $L$ layers, feed-forward
inner width $d_{\text{ff}}$, and context length $T$:

$$N = \underbrace{VC}_{\text{embedding}} + \underbrace{VC}_{\text{head}} + \underbrace{TC}_{\text{pos. table}} + L\big(\underbrace{4C^2}_{\text{attention}} + \underbrace{n_{\text{mat}}\,C\,d_{\text{ff}}}_{\text{MLP}} + \underbrace{2C}_{\text{norms}}\big) + C$$

with $n_{\text{mat}} = 2$ for a plain MLP and 3 for SwiGLU.

- **Under weight tying**, the second $VC$ disappears.
- **Under RoPE**, the $TC$ positional table disappears — RoPE has no learned
  parameters at all, which is a second reason it is preferred and the reason
  extending context does not change the parameter count.

Under GQA the attention term is not $4C^2$ but
$C \cdot n_h h + 2 C \cdot n_{kv} h + n_h h \cdot C$, which is what the code
computes.

**2. Why untrained cross-entropy is $\ln V$, and what a high value means.**

At initialization the logits are near zero and roughly exchangeable across the
vocabulary, so the softmax is close to uniform: $q_i \approx 1/V$. The loss is
$-\log q_t \approx -\log(1/V) = \ln V$, independent of the target.

A value **substantially above** $\ln V$ means the distribution is not uniform
— it is peaked, and peaked in a direction uncorrelated with the target, so the
true token receives less than $1/V$ of the mass. That means the logits are
large, which means the input to the head is large, which points at the
initialization scale or a missing final norm (Chapter 11, question 4). A value
substantially *below* $\ln V$ means the model already has information about
the target, which at step zero means the labels are leaking — the shift bug of
Chapter 13.

**3. KV cache and the redundant-work ratio.**

Without a cache, generating token $t$ re-runs the forward pass over all $t$
previous tokens, so generating $n$ tokens costs $\sum_{t=1}^{n} O(t) = O(n^2)$
projection work. With a cache, each step projects only the new token, so the
total is $O(n)$. The asymptotic cost of generation drops from quadratic to
linear in the number of generated tokens.

For a 256-token generation, the uncached projection work is
$\sum_{t=1}^{256} t = 32{,}896$ token-projections against 256 with the cache —
a ratio of about **128:1**, i.e. $(n+1)/2$. Attention's score computation is
still $O(n^2)$ in total either way, since each new token must attend over all
previous ones; the cache eliminates the redundant *projection* work, not the
attention itself.

**4. The $1/\sqrt{2L}$ depth-scaled init.**

Each block writes into the residual stream twice: once from the attention
output projection and once from the MLP down-projection. Over $L$ blocks that
is $2L$ independent additions. For independent zero-mean contributions,
variances add, so the stream's variance after $2L$ writes is $2L$ times a
single write's variance. To hold the stream's variance constant, each write's
standard deviation must be divided by $\sqrt{2L}$.

It applies **only to the residual-writing matrices** — `o_proj` and
`down_proj` — because only those contribute to that sum. Q/K/V and the
up/gate projections feed into a sublayer's internal computation, and scaling
them would change what attention and the MLP compute rather than how much they
add. See Chapter 3, question 2, for what breaks if you scale everything.

**5. Why the KV-cache test uses a tolerance.**

Bitwise equality is not achievable because the two paths perform **different
reduction orders over floating-point numbers**. Full recomputation attends
over a length-$t$ sequence in one batched matmul; the cached path attends a
single query against $t$ cached keys. Even when the values are identical, the
kernels chosen, the tile sizes, and the accumulation order differ, and
floating-point addition is not associative. The cached path may also
concatenate a length-1 tensor onto the cache, producing different memory
layout and therefore a different kernel dispatch.

Appropriate tolerance in BF16: BF16 has 8 bits of mantissa, so
$\epsilon \approx 7.8\times 10^{-3}$, and errors accumulate over the reduction
length. A relative tolerance around $10^{-2}$ with an absolute tolerance
around $10^{-2}$ on the logits is right for BF16; in FP32 the same test should
hold to about $10^{-5}$. The repository's `test_kv_cache_matches_full_recompute`
runs in FP32 on CPU and uses the tighter bound, which is what makes it a
useful test — a mask bug produces a difference many orders of magnitude
larger than either tolerance, so the choice of constant is not delicate.
