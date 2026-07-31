# Chapter 8 — From RNNs to Transformers — answers

`notebooks/08_recurrence_vs_attention.ipynb` measures questions 1 and 3.

**1. Why more GPUs stop helping a recurrent forward pass.**

Because the model's *definition* contains a serial dependency:
$h_t = f(h_{t-1}, x_t)$. Computing $h_t$ requires $h_{t-1}$ to already exist.
That is a statement about the function, not about the hardware, so no amount
of parallel machinery can evaluate step $t$ before step $t-1$ has finished.

The critical path through a length-$T$ sequence is $T$ sequential applications
of $f$, and $T$ is a lower bound on the latency regardless of device count.
Extra devices can only parallelize *across the batch* and *within* each step's
matrix multiplies; once those are saturated, adding hardware buys nothing. A
transformer has no such dependency: every position's representation at layer
$\ell$ depends only on layer $\ell - 1$, so the critical path is the number of
layers, not the sequence length.

**2. What LSTMs left untouched.**

Recurrence has two costs: **gradient decay through time** and **serial
evaluation**. Gating addressed the first — the constant error carousel gives
the cell state an additive path analogous to a residual connection, so
gradients survive many steps.

It left the second completely untouched, and no gating scheme could address
it, because the serialization is not a numerical problem to be fixed but the
*shape of the recurrence itself*. Any function of the form
$h_t = f(h_{t-1}, x_t)$ is serial by construction; changing $f$ to include
gates changes what is computed at each step, not how many steps must happen in
order. Escaping it requires abandoning the form — which is what attention
does, and what linear attention's chunkwise-parallel form (Chapter 49) does in
a more limited way by exploiting associativity.

**3. When attention does less arithmetic than recurrence.**

Per layer, per sequence: a recurrent layer does $O(T d^2)$ work (a $d \times d$
matmul at each of $T$ steps). Self-attention does $O(T d^2)$ for the four
projections plus $O(T^2 d)$ for the scores and the value multiply. So
attention is cheaper when

$$T^2 d < T d^2 \quad\Longleftrightarrow\quad T < d$$

In 2017 the sequences were 512 tokens and $d$ was 512 — right at the boundary,
and comfortably below it for the wider variants. At a 32,768-token context and
$d = 4096$, $T \gg d$ and the relationship is **badly violated**: attention
performs about eight times the arithmetic of a recurrent layer of the same
width.

That attention is still preferred at that length is the whole point: the
comparison is not arithmetic-for-arithmetic. Attention's work is parallel and
recurrence's is serial, and on hardware with tens of thousands of multipliers
a larger amount of parallel work finishes sooner than a smaller amount of
serial work. The notebook measures the crossover directly, and on a CPU with
four threads it lands near 2,700 tokens.

**4. KV cache in a decoder, not in an encoder.**

The causal mask guarantees that position $t$'s representation depends only on
positions $\le t$. So when a new token arrives at position $t+1$, nothing about
positions $0 \dots t$ changes — their keys and values are still exactly what
they were, and can be reused.

In an encoder-only model with bidirectional attention, position $t$ attends to
positions after it. Appending a token at $t+1$ changes what every earlier
position attends over, so every earlier key and value would have to be
recomputed anyway. There is nothing stable to cache. The cache is not an
optimization that encoders happen to lack — it is a direct consequence of the
mask, and it is the reason generation is $O(T)$ per token in a decoder rather
than $O(T^2)$.

**5. Replacing every attention layer with a linear-recurrent one.**

The capability most at risk is **exact retrieval from long context** — pulling
a verbatim string, a specific number, or an arbitrary earlier fact out of the
sequence. Attention can address any earlier position by content, at full
fidelity, because it keeps every key and value. A linear-recurrent layer
compresses history into a fixed-size state, so what it can recall is bounded by
that state's capacity regardless of sequence length; anything not selected for
retention is gone.

The compromise the frontier currently uses is a **hybrid stack**: mostly
linear or sliding-window layers with a small fraction of full-attention layers
interleaved, commonly around one in four to one in seven, sometimes with a
global layer at the end. The linear layers carry the bulk of the sequence
mixing cheaply; the few global layers preserve the exact-retrieval capability
that the compressed state cannot. `llmbook/model/hybrid.py` builds such a
stack from a ratio specification, and Chapter 49 is where the book takes the
claims about these layers seriously — including which of them are
single-source and unreplicated.
