# Chapter 19 — Distributed Training — answers

Measure the collective costs with
`torchrun --nproc-per-node 2 scripts/bench_hardware.py --collectives`.

**1. Ring all-reduce: bandwidth and latency terms.**

A ring all-reduce over $p$ ranks and $N$ bytes runs in two phases,
reduce-scatter and all-gather, each of $p - 1$ steps. In each step every rank
sends one chunk of $N/p$ bytes. So each rank sends

$$2(p-1)\frac{N}{p} \text{ bytes}, \qquad T \approx \underbrace{2(p-1)\alpha}_{\text{latency}} + \underbrace{\frac{2(p-1)}{p}\cdot\frac{N}{\beta}}_{\text{bandwidth}}$$

The bandwidth term's coefficient $2(p-1)/p \to 2$ as $p$ grows, so it becomes
**independent of the rank count** — each rank moves about $2N$ bytes no matter
how many ranks there are. That is what makes ring all-reduce scalable.

The latency term does not, because it counts *steps*, and there are $2(p-1)$
of them regardless of message size. Every step costs at least one link
traversal. So large messages are bandwidth-dominated and rank-count-insensitive,
and small messages are latency-dominated and grow linearly in $p$ — which is
why gradient bucketing exists, and why the collective sweep is interesting
mainly at its small end.

**2. Why a tensor-parallel MLP needs one all-reduce, not two.**

Split the MLP as column-parallel then row-parallel: $W_1$ is split by columns
so each rank computes a slice of the hidden activations, and $W_2$ is split by
rows so each rank's partial output is a partial sum of the final result.

After the first matmul each rank holds a distinct *slice* of the hidden vector
— no communication is needed, because rank $i$ has exactly the hidden units it
needs for its slice of $W_2$'s rows. After the second matmul each rank holds a
partial sum over its slice, and one all-reduce completes it.

The property this depends on is that the **activation function is elementwise**.
$\sigma$ applied to a slice of the hidden vector equals the corresponding slice
of $\sigma$ applied to the whole vector, so the nonlinearity commutes with the
split and no rank needs a hidden unit it does not own. An activation that mixed
across the hidden dimension — a softmax, a norm over the hidden width — would
break the argument and force a second collective between the matmuls.

**3. A four-stage pipeline with eight micro-batches.**

The bubble is $(p - 1)$ stage-times out of $(m + p - 1)$:

$$\text{bubble fraction} = \frac{p-1}{m+p-1} = \frac{3}{8+3} = \frac{3}{11} \approx 27\%$$

Two ways to halve it:

- **Double the micro-batch count** to 16: $3/19 \approx 16\%$. Costs
  activation memory, since more micro-batches are in flight, which is exactly
  what 1F1B scheduling bounds.
- **Halve the stage count** to 2 (making each stage twice as deep) and
  recover the parallelism elsewhere: $1/9 \approx 11\%$. Costs memory per
  stage.

A third: **interleaved (virtual) pipelining**, which gives each device several
non-contiguous stages so the bubble shrinks by the interleaving factor at the
cost of more point-to-point messages.

**4. Sequence parallelism.**

The identity is that **LayerNorm and dropout are independent across the
sequence dimension**. Tensor parallelism leaves those regions replicated —
every rank holds the full $(B, T, C)$ activation — because they do not
decompose along the hidden dimension. Sequence parallelism splits them along
$T$ instead, so each rank holds $(B, T/p, C)$.

The transitions between the two regimes are an all-gather entering the
tensor-parallel region and a reduce-scatter leaving it. Those two together
move exactly the same bytes as the single all-reduce they replace — an
all-reduce *is* a reduce-scatter followed by an all-gather. So the byte count
is unchanged and the activation memory in the norm/dropout regions falls by
$p$. It is free memory in exchange for nothing but implementation complexity,
which is why it is standard.

**5. A mesh for 64 GPUs in 8 nodes.**

Given: the model fits in 8 GPUs' memory, and the inter-node link is 16× slower
than the intra-node one.

**Mesh: dp = 8 (across nodes), tp = 8 (within a node), pp = 1.**

- **tp = 8, inside a node.** Tensor parallelism exchanges activations twice
  per layer — the highest-frequency, lowest-latency-tolerant traffic in the
  mesh. It must stay on the fast link. Eight is the largest degree that fits
  inside one node, and it is what makes the model fit at all.
- **dp = 8, across nodes.** Data parallelism communicates once per optimizer
  step, and its message (the gradient all-reduce) is large and latency-
  tolerant, so it is the traffic that can afford the slow link. Gradient
  bucketing overlaps most of it with the backward pass.
- **pp = 1.** Pipeline parallelism would buy nothing here: the model already
  fits in one node's memory, and a pipeline adds a bubble and a scheduling
  problem to solve a memory problem you do not have. Introduce it only when
  tp within a node is exhausted and the model still does not fit.

`scripts/train_fsdp.py` refuses to start when `dp × tp × pp ≠ world_size`
rather than deadlocking in the first collective, which is what disagreement
actually looks like.
