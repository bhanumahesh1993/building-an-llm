# Chapter 4 — PyTorch for LLM Development — answers

**1. VJP rather than the Jacobian, and the cost of the backward pass.**

The Jacobian of a layer with $n$ inputs and $m$ outputs is an $m \times n$
matrix. For a transformer layer both numbers are in the millions, so forming
it is out of the question — but nothing needs it. The chain rule only ever
uses the Jacobian multiplied by an incoming cotangent vector, and for every
primitive operation that product has a closed form cheaper than the matrix.
For $y = Wx$, the VJP is $\bar{x} = W^\top \bar{y}$: one matrix-vector
product, never an explicit Jacobian.

The implication: the backward pass costs roughly **twice** the forward pass,
not $n$ times it. Each linear layer needs two matmuls on the way back (one for
the input gradient, one for the weight gradient) against one on the way
forward. That 1:2 ratio is where the 6 in $C \approx 6ND$ comes from — two
FLOPs per multiply-accumulate, times three matmuls' worth of passes.

**2. What `nn.Module.__setattr__` does, and why a plain list breaks silently.**

`nn.Module` overrides `__setattr__`. When the assigned value is an
`nn.Parameter`, it is intercepted and put into the module's `_parameters`
dict; when it is an `nn.Module`, into `_modules`. Those dicts are what
`.parameters()`, `.state_dict()`, `.to(device)`, and `.train()/.eval()`
traverse.

A plain Python list is none of those types, so it is stored as an ordinary
attribute and the parameters inside it are invisible to every traversal. The
consequences are all silent: the optimizer never receives them so they are
never updated; `.to("cuda")` never moves them so you get a device mismatch or,
worse, a silent CPU fallback; and `state_dict()` omits them so the checkpoint
is incomplete and the reload "succeeds". Use `nn.ParameterList` or
`nn.ModuleList`.

**3. `pin_memory=True` is necessary but not sufficient.**

Pinned (page-locked) memory is a *precondition* for an asynchronous
host-to-device copy: the DMA engine cannot safely transfer pageable memory
because the OS may move it. But `tensor.to(device)` on the default stream is
still synchronous with respect to the host by default.

To actually overlap you need **`non_blocking=True`** on the copy, and the copy
must be issued on a stream that is not blocked by the compute you want it to
overlap with — in practice, a dedicated copy stream with an event to
synchronize before use, which is what a prefetching wrapper does. You also
need the *next* batch to be prepared while the current one computes; a loader
that only produces batch $n+1$ after step $n$ returns has nothing to overlap.

**4. When `GradScaler` changes results, and why BF16 does not need it.**

`GradScaler` multiplies the loss by a large factor before backward and divides
the gradients by it before the step, so that small FP16 gradients land above
the subnormal threshold. It changes your results in two ways: it **skips
optimizer steps** whose gradients contain inf or nan (so the effective number
of updates is fewer than the number of iterations), and its dynamic scale
changes over time, which interacts with gradient clipping — clipping must
happen *after* unscaling, and doing it before silently clips at the wrong
threshold.

BF16 has FP32's exponent range, so gradients that would be subnormal in FP16
are ordinary BF16 values. There is nothing to lift out of the floor and
nothing to scale.

**5. Three things that stay nondeterministic after seeding.**

- **Atomic floating-point accumulation in reduction kernels.** Operations like
  `scatter_add`, `index_add`, and some backward passes accumulate with atomics
  whose *order* depends on thread scheduling. Floating-point addition is not
  associative, so the result varies bit for bit even with identical inputs.
  `torch.use_deterministic_algorithms(True)` makes many of these raise rather
  than be nondeterministic — which is the point.
- **cuBLAS/cuDNN algorithm selection.** Library heuristics may pick different
  kernels for the same shapes depending on workspace availability and
  benchmarking noise. `CUBLAS_WORKSPACE_CONFIG` and disabling `benchmark` mode
  pin this; leaving it unpinned means different runs use different reduction
  orders.
- **Multi-process data loading order and any wall-clock or hardware-derived
  input.** Worker completion order, `hash()` randomization across processes,
  and anything derived from time, device count, or environment differs between
  runs and hosts. A seeded run is reproducible on the *same* configuration,
  not across configurations.

A fourth, worth knowing: **the number of ranks**. Changing world size changes
the reduction tree and therefore the summation order of the all-reduce, so a
run at 8 GPUs is not bitwise reproducible at 16 even with everything seeded.
