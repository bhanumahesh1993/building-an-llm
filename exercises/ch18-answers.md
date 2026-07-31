# Chapter 18 — GPU and Accelerator Fundamentals — answers

Measure all of this on your own machine with
`python scripts/bench_hardware.py`.

**1. The ridge point.**

An operation doing $F$ FLOPs and moving $B$ bytes takes
$\max(F/P,\; B/\beta)$ seconds, where $P$ is peak arithmetic throughput and
$\beta$ is memory bandwidth. The two are equal when

$$\frac{F}{P} = \frac{B}{\beta} \quad\Longrightarrow\quad \frac{F}{B} = \frac{P}{\beta}$$

So the ridge point is $P/\beta$, in FLOPs per byte. An H100 at 989 TFLOP/s
dense BF16 and 3.35 TB/s gives about **295 FLOP/byte**.

A kernel **below** the ridge point is memory-bound: it finishes its arithmetic
before its operands arrive, and the multipliers idle. Making it compute less
buys nothing; making it *move* less — fusion, better layout, lower precision,
recomputation instead of reloading — is the only thing that helps. That single
distinction decides which of Chapter 21's kernel rewrites are worth doing.

**2. Attention's intensity is bounded by the head dimension.**

Score-materializing attention, per head: the $QK^\top$ and $PV$ matmuls do
$\approx 4T^2 d_h$ FLOPs. The traffic is dominated by the $T \times T$ score
matrix, which is written by the first matmul, read by the softmax, written
back, and read by the second — $\approx 4 \cdot 2T^2$ bytes in BF16, plus
$O(Td_h)$ for $Q$, $K$, $V$, and the output.

$$\text{intensity} = \frac{4T^2 d_h}{8T^2 + O(Td_h)} \xrightarrow[T \to \infty]{} \frac{d_h}{2}$$

The $T^2$ cancels, so the intensity approaches a constant determined only by
the head dimension — 32 for $d_h = 64$, far below any modern ridge point.
Attention is memory-bound at every sequence length, and making the sequence
longer does not help.

FlashAttention changes the derivation by **never materializing the score
matrix**: it tiles the computation and keeps a running softmax, so the
$8T^2$ term disappears from the denominator entirely and the traffic becomes
$O(Td_h)$. The intensity then grows with $T$, which is why the speedup grows
with sequence length rather than being a constant factor.

**3. Which kernel to optimize.**

The one at **25% of step time running at 70% of roofline**, and the honest
answer is *neither, probably*.

By Amdahl: the 4%-of-step kernel at 20% of roofline could at best go 5× faster,
saving $4\% \times (1 - 1/5) = 3.2\%$ of the step. The 25% kernel at 70% could
at best go $1/0.7 = 1.43×$ faster, saving $25\% \times (1 - 0.7) = 7.5\%$.

So the second returns more than twice as much — but 7.5% is the *ceiling*, for
a kernel already at 70% of its roofline, which is where the remaining
headroom is hardest to get. The real conclusion is that both are poor
investments and the profile should be re-read for something larger. That is
the useful discipline: compute the ceiling before starting, not after.

**4. What BF16 and FP16 buy with fifteen bits.**

**FP16:** 5 exponent + 10 mantissa. It buys **precision** — about 3.3 decimal
digits, and a smallest normal of $6\times10^{-5}$ with a maximum of 65,504.

**BF16:** 8 exponent + 7 mantissa. It buys **range** — identical to FP32,
$\pm 3.4 \times 10^{38}$, at about 2.1 decimal digits.

LLM training chose BF16 because the failures it encounters are range failures.
Gradients underflow FP16's floor and activations overflow its ceiling; both are
exponent problems. Precision loss is largely absorbed by the FP32 master
weights inside the optimizer, and the elimination of loss scaling removes a
whole class of silent failure. The trade would go the other way for an
inference-only workload with bounded activations, which is why FP16 is still
common at serving time.

**5. Why per-tensor scales fail below eight bits.**

A per-tensor scale maps the whole tensor's range onto the available levels:
$s = \max|W| / (2^{b-1} - 1)$. At 8 bits there are 256 levels, so even a
tensor whose values span two orders of magnitude gets usable resolution
everywhere. At 4 bits there are 16, and one outlier a hundred times larger
than the typical weight consumes the entire range — every ordinary weight
collapses into the two levels nearest zero, and the tensor is destroyed.

Transformer weights and (much worse) activations have exactly that structure:
a small number of channels with outliers orders of magnitude above the rest.

A **microscaling** format attacks it by giving each small block — typically 32
elements — its own scale, stored alongside. An outlier then ruins the
resolution of its own 32-element block and no others. The overhead is one
small exponent per block, a few percent of the bit budget, and the format is
what makes 4-bit and lower usable at all. It is the same idea as the
`group_size` parameter in `configs/prune/default.yaml` and
`scripts/quantize.py --group-size`, which is why sweeping group size on your
own model is the one thing Chapter 38 says is worth doing beyond the defaults.
