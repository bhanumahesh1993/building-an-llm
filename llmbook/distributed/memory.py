"""The training memory budget, computed before anything is allocated.

Chapter 20 (Memory-Efficient Training).

Five lines make up the budget, and only one of them is the one everybody
quotes:

  1. **Parameters** — 2 bytes each in BF16.
  2. **Gradients** — 2 bytes each, same dtype as the parameter.
  3. **Optimizer state** — 12 bytes each: an FP32 master weight plus AdamW's
     two FP32 moments (Loshchilov & Hutter, arXiv:1711.05101).
  4. **Activations** — everything autograd saved for the backward pass. This
     is the term that scales with batch, sequence length, and depth, and it
     is the one that decides whether a run fits.
  5. **Everything else** — CUDA context, cuBLAS workspace, NCCL buffers, and
     the caching allocator's fragmentation. No formula; 2-5 GiB is typical.

Lines 1-3 sum to the famous 16 bytes per parameter. They are a constant. The
chapter's point is that a constant is never the line that decides.

The activation coefficient is derived rather than quoted. A pre-norm SwiGLU
block saves ten tensors per token (block input, first norm output, Q, K, V,
attention output, post-attention residual, second norm output, and the four
SwiGLU inner-width tensors), which is ``8C + 4h`` elements. At the standard
``h = 8C/3`` that is ``18.67C``, giving the chapter's ``37.3 CLTB`` bytes.

The attention score matrix is deliberately absent: a tiled kernel
(FlashAttention, arXiv:2205.14135) never materializes it and stores one
log-sum-exp scalar per query row instead. Before that kernel this term was
``B * h * T^2`` and it dominated everything, which is the only reason the
formula here is linear in ``T``.

ZeRO stage arithmetic follows Rajbhandari et al. (arXiv:1910.02054).

Run it directly for the five-line budget on any configuration::

    python -m llmbook.distributed.memory --preset medium \\
        --batch 4 --seq 4096 --ranks 8 --zero 3
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from llmbook.model.config import GPTConfig, get_preset

CheckpointPolicy = Literal["none", "selective", "full"]

GIB = float(2**30)

# Bytes of model state per parameter, by ZeRO stage. Stage 0 is plain data
# parallelism: 2 (BF16 param) + 2 (BF16 grad) + 12 (FP32 master + two FP32
# moments). Stage 1 shards the optimizer's twelve, stage 2 also shards the
# gradient's two, stage 3 shards all sixteen.
ZERO_BYTES_PER_PARAM = {
    0: lambda p: 16.0,
    1: lambda p: 4.0 + 12.0 / p,
    2: lambda p: 2.0 + 14.0 / p,
    3: lambda p: 16.0 / p,
}

# What the chapter's tables quote for the 1.52B `medium` config, in elements
# of the model width per token per block. These are exactly what
# ``activation_elements_per_token`` returns for a SwiGLU block at the standard
# 8/3 inner width; they are kept here because the chapter prints them and a
# reader should be able to find them.
SWIGLU_SAVED_PER_TOKEN = 18.67  # no checkpointing
SWIGLU_SELECTIVE_PER_TOKEN = 11.33  # elementwise-recoverable tensors dropped
SWIGLU_FULL_PER_TOKEN = 1.0  # only the block input survives

# Logits are FP32 and their gradient is the same shape, so the (B, T, V)
# tensor is charged twice at four bytes.
LOGIT_BYTES_PER_ELEMENT = 8

# The fifth line. No formula exists; this is the middle of the usual range on
# a data-center card and is a parameter so you can put your own measurement in.
DEFAULT_OVERHEAD_GIB = 3.0


def param_count(cfg: GPTConfig) -> int:
    """Total parameters, counting real matrices rather than ``12 L d^2``."""
    return cfg.n_params()


def activation_elements_per_token(
    cfg: GPTConfig, ckpt: CheckpointPolicy = "none"
) -> float:
    """Saved activation elements per token per block, in units of one element.

    Returns the *element* count, not a multiple of ``n_embd``, so a caller
    multiplying by ``2 * n_layer * seq * batch`` gets bytes in BF16 directly.

    The three policies are the trade curve of Figure 20-2 reduced to points:

    ``none``
        Everything autograd saves: ``8C`` from the attention path and norms,
        plus one tensor per MLP intermediate.
    ``selective``
        Drop only what elementwise arithmetic can regenerate: the SiLU output
        and the gated product (recoverable from the gate and up projections),
        and both norm outputs (one reduction pass each). That is 39% of the
        budget for under 2% of the compute, which is why it is the first
        policy to reach for rather than the last.
    ``full``
        Keep only the block input and re-run the whole block's forward. An
        eleven-fold reduction for a third of your throughput.
    """
    c = float(cfg.n_embd)
    h = float(cfg.hidden_dim)
    # SwiGLU saves four inner-width tensors (gate pre-activation, up
    # projection, SiLU output, gated product); a two-matrix GELU MLP saves two
    # (pre-activation and activation output).
    n_inner = 4 if cfg.mlp_impl == "swiglu" else 2
    if ckpt == "none":
        return 8.0 * c + n_inner * h
    if ckpt == "selective":
        # -2C for the two norm outputs, and half the inner tensors go.
        return 6.0 * c + (n_inner / 2.0) * h
    if ckpt == "full":
        return c
    raise ValueError(f"unknown checkpoint policy {ckpt!r}")


def checkpoint_overhead(cfg: GPTConfig, ckpt: CheckpointPolicy) -> float:
    """Fractional extra compute from recomputation.

    A training step is one forward plus a backward worth two forwards, so
    re-running every block's forward once takes ``3F`` to ``4F``: a third
    more. Selective checkpointing recomputes only elementwise operations,
    which do not register on a step timer.
    """
    return {"none": 0.0, "selective": 0.02, "full": 1.0 / 3.0}[ckpt]


@dataclass(frozen=True)
class MemoryBudget:
    """Per-rank memory in GiB, by component, for one configuration.

    Attributes:
        params: BF16 parameter copy the forward pass reads.
        grads: Gradient buffer, same dtype as the parameters.
        optimizer: FP32 master weights and AdamW's two moments.
        activations: Everything autograd saved, including the recompute
            transient under full checkpointing.
        logits: The ``(B, T, V)`` tensor and its gradient, in FP32.
        overhead: CUDA context, workspaces, communication buffers,
            fragmentation. Not computed; assumed.
        n_params: Parameter count the budget was computed from.
        zero: ZeRO stage.
        ranks: Data-parallel degree the state was sharded over.
        ckpt: Activation checkpointing policy.
        compute_overhead: Fractional throughput cost of that policy.
    """

    params: float
    grads: float
    optimizer: float
    activations: float
    logits: float
    overhead: float
    n_params: int
    zero: int
    ranks: int
    ckpt: str
    compute_overhead: float

    @property
    def model_state(self) -> float:
        """The 16-bytes-per-parameter line, after sharding."""
        return self.params + self.grads + self.optimizer

    @property
    def total(self) -> float:
        return self.model_state + self.activations + self.logits + self.overhead

    def fits(self, capacity_gib: float, headroom: float = 0.10) -> bool:
        """Whether this budget fits with headroom left for the allocator.

        The default 10% is not conservatism for its own sake: a budget that
        exactly fills the card dies on fragmentation, which is the fifth line
        refusing to be a formula.
        """
        return self.total <= capacity_gib * (1.0 - headroom)

    def to_dict(self) -> dict[str, float | int | str]:
        d: dict[str, float | int | str] = dict(asdict(self))
        d["model_state"] = self.model_state
        d["total"] = self.total
        return d

    def table(self) -> str:
        """The five lines, as the chapter prints them."""
        rows = [
            ("parameters", self.params),
            ("gradients", self.grads),
            ("optimizer state", self.optimizer),
            ("activations", self.activations),
            ("logits (+grad)", self.logits),
            ("everything else", self.overhead),
        ]
        width = max(len(name) for name, _ in rows)
        lines = [
            f"per-rank memory budget: {self.n_params / 1e9:.2f}B params, "
            f"zero={self.zero} ranks={self.ranks} ckpt={self.ckpt}",
        ]
        lines.extend(f"  {name:<{width}}  {gib:>8.2f} GiB" for name, gib in rows)
        lines.append(f"  {'TOTAL':<{width}}  {self.total:>8.2f} GiB")
        if self.compute_overhead:
            lines.append(f"  recompute cost {self.compute_overhead:.0%} of a step")
        return "\n".join(lines)


def memory_budget(
    cfg: GPTConfig,
    batch: int,
    seq: int,
    ranks: int = 1,
    zero: int = 0,
    ckpt: CheckpointPolicy = "none",
    *,
    overhead_gib: float = DEFAULT_OVERHEAD_GIB,
    chunked_loss: bool = False,
) -> MemoryBudget:
    """Predict per-rank memory before allocating anything.

    Args:
        cfg: The model. Everything below is derived from it.
        batch: Micro-batch size per rank.
        seq: Sequence length in tokens.
        ranks: Data-parallel degree the model state is sharded over.
        zero: ZeRO stage, 0 through 3.
        ckpt: Activation checkpointing policy.
        overhead_gib: The fifth line. Measure it on your card and pass it.
        chunked_loss: Compute cross-entropy over slices of the sequence so
            the full ``(B, T, V)`` logits never materialize. On a single
            device this is the cheapest fix in the chapter and it is worth
            doing before anything else.

    Returns:
        A ``MemoryBudget`` whose ``total`` you can compare against the card.
    """
    if zero not in ZERO_BYTES_PER_PARAM:
        raise ValueError(f"zero must be 0-3, got {zero}")
    if ranks < 1:
        raise ValueError("ranks must be positive")

    n = param_count(cfg)
    p = float(ranks)
    # Stage 1 shards the twelve optimizer bytes; stage 2 also shards the
    # gradient's two; stage 3 shards all sixteen. Splitting the total back out
    # per line keeps the table honest about which line each stage moved.
    per_param = {
        0: (2.0, 2.0, 12.0),
        1: (2.0, 2.0, 12.0 / p),
        2: (2.0, 2.0 / p, 12.0 / p),
        3: (2.0 / p, 2.0 / p, 12.0 / p),
    }[zero]
    params, grads, optimizer = (n * b / GIB for b in per_param)

    per_tok = activation_elements_per_token(cfg, ckpt)
    acts = 2.0 * per_tok * cfg.n_layer * seq * batch  # bytes, BF16
    if ckpt == "full":
        # During the backward pass exactly one checkpointed block is
        # materialized at a time. That transient is a real allocation and it
        # is the term people forget when their "11x saving" does not appear.
        acts += 2.0 * activation_elements_per_token(cfg, "none") * seq * batch

    logits = 0.0
    if not chunked_loss:
        logits = float(LOGIT_BYTES_PER_ELEMENT * seq * batch * cfg.vocab_size)

    return MemoryBudget(
        params=params,
        grads=grads,
        optimizer=optimizer,
        activations=acts / GIB,
        logits=logits / GIB,
        overhead=overhead_gib,
        n_params=n,
        zero=zero,
        ranks=ranks,
        ckpt=ckpt,
        compute_overhead=checkpoint_overhead(cfg, ckpt),
    )


def budget_gib(
    cfg: GPTConfig,
    batch: int,
    seq: int,
    ranks: int = 1,
    zero: int = 0,
    ckpt: str = "none",
) -> dict[str, float]:
    """Per-rank memory, GiB, by component. See Chapter 20.

    The three headline keys the chapter prints — ``model``, ``acts``, and
    ``logits`` — plus the individual model-state lines and the total, because
    a reader deciding between ZeRO stages needs to see which line moved.
    """
    b = memory_budget(cfg, batch, seq, ranks=ranks, zero=zero, ckpt=ckpt)  # type: ignore[arg-type]
    return {
        "model": b.model_state,
        "acts": b.activations,
        "logits": b.logits,
        "params": b.params,
        "grads": b.grads,
        "optimizer": b.optimizer,
        "overhead": b.overhead,
        "total": b.total,
    }


def zero_stage_table(
    cfg: GPTConfig,
    batch: int,
    seq: int,
    ranks: int,
    ckpt: CheckpointPolicy = "none",
) -> str:
    """The stage-by-stage comparison behind Figure 20-1.

    The thing to read off it is not which stage is smallest. It is whether
    the model state is still the binding constraint at all: ZeRO shards model
    state and nothing else, so once activations dominate, a higher stage buys
    you 50% more communication for a term that was not binding.
    """
    lines = [
        f"{'stage':>5}  {'bytes/param':>12}  {'model':>8}  {'acts':>8}  "
        f"{'logits':>8}  {'total':>8}  {'comm':>6}",
    ]
    comm = {0: "1.0x", 1: "1.0x", 2: "1.0x", 3: "1.5x"}
    for stage in (0, 1, 2, 3):
        b = memory_budget(cfg, batch, seq, ranks=ranks, zero=stage, ckpt=ckpt)
        bpp = ZERO_BYTES_PER_PARAM[stage](float(ranks))
        lines.append(
            f"{stage:>5}  {bpp:>12.2f}  {b.model_state:>8.2f}  "
            f"{b.activations:>8.2f}  {b.logits:>8.2f}  {b.total:>8.2f}  "
            f"{comm[stage]:>6}"
        )
    return "\n".join(lines)


def checkpoint_trade_table(
    cfg: GPTConfig, batch: int, seq: int, ranks: int = 1, zero: int = 0
) -> str:
    """Memory against recompute cost for the three policies (Figure 20-2)."""
    lines = [f"{'policy':>10}  {'acts':>8}  {'total':>8}  {'compute':>8}"]
    for policy in ("none", "selective", "full"):
        b = memory_budget(cfg, batch, seq, ranks=ranks, zero=zero, ckpt=policy)
        lines.append(
            f"{policy:>10}  {b.activations:>8.2f}  {b.total:>8.2f}  "
            f"{b.compute_overhead:>7.0%}"
        )
    return "\n".join(lines)


def offload_hides(
    peak_tflops: float,
    mfu: float,
    ranks: int,
    host_gb_s: float,
) -> float:
    """Tokens per rank per step at which CPU offload's transfers hide.

    From the inequality in Chapter 20: moving ``4N/P`` bytes per step has to
    fit under ``6Nt`` FLOPs of compute, and **the parameter count cancels**,
    exactly as it does for DDP's all-reduce. The threshold is a property of
    the machine alone.

    Satisfying it is necessary and nowhere near sufficient. The bus is not
    the problem; the host-side AdamW step is, and it appears in no GPU
    metric. Pair offload with gradient accumulation or do not use it.
    """
    return (2.0 / 3.0) * (peak_tflops * 1e12 * mfu) / (ranks * host_gb_s * 1e9)


def _load_config(args: argparse.Namespace) -> GPTConfig:
    if args.config:
        return GPTConfig.from_yaml(Path(args.config))
    return get_preset(args.preset)


def main(argv: list[str] | None = None) -> int:
    """CLI: print the five-line budget for a configuration."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=str, default=None, help="configs/model/*.yaml")
    ap.add_argument("--preset", type=str, default="medium", help="tiny|small|medium|moe")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--ranks", type=int, default=1)
    ap.add_argument("--zero", type=int, default=0, choices=(0, 1, 2, 3))
    ap.add_argument(
        "--checkpoint", type=str, default="none", choices=("none", "selective", "full")
    )
    ap.add_argument("--overhead-gib", type=float, default=DEFAULT_OVERHEAD_GIB)
    ap.add_argument("--chunked-loss", action="store_true")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    cfg = _load_config(args)
    budget = memory_budget(
        cfg,
        batch=args.batch,
        seq=args.seq,
        ranks=args.ranks,
        zero=args.zero,
        ckpt=args.checkpoint,  # type: ignore[arg-type]
        overhead_gib=args.overhead_gib,
        chunked_loss=args.chunked_loss,
    )
    if args.json:
        print(json.dumps(budget.to_dict(), indent=2))
        return 0
    print(cfg.summary())
    print()
    print(budget.table())
    print()
    print(zero_stage_table(cfg, args.batch, args.seq, args.ranks, args.checkpoint))
    print()
    print(checkpoint_trade_table(cfg, args.batch, args.seq, args.ranks, args.zero))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
