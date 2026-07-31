"""Learning-rate schedules.

Chapter 15 (Optimizers and Learning-Rate Schedules).

Five schedules, one function. Every one of them is a multiplier on a base
learning rate, and every one of them starts with the same linear warmup,
because a transformer at step 0 has random attention patterns and a full-size
step on top of a random pattern is how you get a loss spike in the first two
hundred steps (Ch17).

The interesting choice is between ``cosine`` and ``wsd``.

``cosine``
    Decays smoothly from ``lr`` to ``min_lr`` over ``total_steps``. It bakes
    the horizon in. The shape of the curve at step 10,000 depends on whether
    you told it the run was 100,000 steps or 200,000 steps, so you cannot
    decide later to train for longer: stopping a cosine run early leaves the
    model at a high learning rate, and extending it means the schedule you
    already executed was the wrong one. Every checkpoint on the way is a
    checkpoint of a model mid-decay, not a model you would ship.

``wsd`` (warmup-stable-decay)
    Warms up, holds a constant learning rate for as long as you like, then
    decays only over the last ``decay_steps``. Because the stable phase is
    flat, any checkpoint taken during it is a legitimate branch point: you can
    fork the run at 40% and 70% and 100% of your token budget, give each fork
    its own short decay, and get three properly annealed models out of one
    training run. That is what makes WSD the default for anyone who does not
    know their final token count on day one, and it is why the data-mixture
    ablations in Ch16 are affordable. MiniCPM (arXiv:2404.06395) is the usual
    citation; DeepSeek-V3 and several others ship variants of it.

    The honest counterpoint, and the book prints it: the Kimi K3 report
    (arXiv:2607.24653) claims that when you run a *fair* scaling-law search --
    fitting the law separately per schedule instead of tuning cosine and then
    reusing those hyperparameters for WSD -- cosine comes out ahead. That is a
    single-source claim, attributed, and marked **EXPERIMENTAL**. It has not
    been independently reproduced at the time of writing. Take it as a reason
    to run the comparison yourself at your own scale, not as a settled result.

``inverse_sqrt``
    ``lr * sqrt(warmup_steps / step)``. Horizon-free like WSD but with no
    terminal anneal, which costs perhaps a few percent of final loss. It is
    the original Transformer schedule (arXiv:1706.03762) and still the right
    answer when you genuinely do not know when you will stop.

``constant`` and ``linear`` are here because they are the two baselines every
schedule comparison needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

KINDS = ("constant", "linear", "cosine", "wsd", "inverse_sqrt")


@dataclass
class ScheduleConfig:
    """Learning-rate schedule parameters.

    Attributes:
        kind: One of ``constant``, ``linear``, ``cosine``, ``wsd``,
            ``inverse_sqrt``.
        lr: Peak learning rate, reached at the end of warmup.
        min_lr_ratio: Floor as a fraction of ``lr``. 0.1 is the common
            choice; 0.0 anneals all the way to zero.
        warmup_steps: Linear ramp length. Rule of thumb: 1-2% of the run, or
            a few hundred steps, whichever is larger.
        total_steps: Length of the run. Cosine and linear need this; WSD and
            inverse_sqrt only use it to place the decay phase.
        decay_steps: WSD decay-phase length, in steps. ``None`` means 10% of
            ``total_steps``, which is what the MiniCPM paper recommends.
    """

    kind: str = "cosine"
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    total_steps: int = 1000
    decay_steps: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown schedule kind {self.kind!r}; have {KINDS}")
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must not be negative")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")

    @property
    def min_lr(self) -> float:
        return self.lr * self.min_lr_ratio

    @property
    def resolved_decay_steps(self) -> int:
        """WSD decay length, with the 10%-of-run default applied."""
        if self.decay_steps is not None:
            return max(int(self.decay_steps), 0)
        return max(int(0.1 * self.total_steps), 1)


def get_lr(step: int, cfg: ScheduleConfig) -> float:
    """Learning rate at ``step``.

    ``step`` is 0-based and counts *optimizer* steps, not micro-batches. The
    classic off-by-one here is warming up on micro-batches when gradient
    accumulation is on, which makes the real warmup ``grad_accum_steps`` times
    shorter than intended.

    Args:
        step: Current optimizer step, 0-based.
        cfg: The schedule.

    Returns:
        The learning rate to set on every parameter group this step.
    """
    step = max(int(step), 0)
    peak, floor = cfg.lr, cfg.min_lr

    # Warmup is shared by every schedule. Note the +1: at step 0 we take a
    # small step rather than a zero step, because an optimizer step of exactly
    # zero still advances Adam's bias correction and wastes a batch.
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return peak * (step + 1) / cfg.warmup_steps

    if cfg.kind == "constant":
        return peak

    if cfg.kind == "inverse_sqrt":
        # Horizon-free: the curve at step 10k does not know about step 100k.
        ref = max(cfg.warmup_steps, 1)
        return max(peak * math.sqrt(ref / max(step, ref)), floor)

    if cfg.kind == "wsd":
        decay = cfg.resolved_decay_steps
        decay_start = max(cfg.total_steps - decay, cfg.warmup_steps)
        if step < decay_start:
            return peak  # the stable phase: flat, and branchable
        # Linear-to-floor anneal. Some implementations use 1 - sqrt(t), which
        # spends longer at a high rate; the difference is small and the linear
        # version is easier to reason about when you fork a run.
        t = (step - decay_start) / max(cfg.total_steps - decay_start, 1)
        t = min(max(t, 0.0), 1.0)
        return floor + (peak - floor) * (1.0 - t)

    # Both remaining schedules measure progress through the post-warmup span.
    span = max(cfg.total_steps - cfg.warmup_steps, 1)
    t = min(max((step - cfg.warmup_steps) / span, 0.0), 1.0)

    if cfg.kind == "linear":
        return floor + (peak - floor) * (1.0 - t)

    # cosine: half a cosine period from peak to floor.
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * t))


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: ScheduleConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    """Wrap ``get_lr`` in a ``LambdaLR`` so it participates in checkpointing.

    ``LambdaLR`` multiplies each group's ``initial_lr``, so the lambda returns
    a *ratio* rather than an absolute rate. Groups that were given a different
    base learning rate -- the AdamW fallback group inside :class:`Muon`, for
    instance -- keep their own scale, which is the whole reason to go through
    the scheduler instead of assigning ``param_group["lr"]`` by hand.

    Args:
        optimizer: Any torch optimizer.
        cfg: The schedule.

    Returns:
        A ``LambdaLR`` whose ``state_dict`` the trainer stores.
    """
    if cfg.lr <= 0:
        raise ValueError("ScheduleConfig.lr must be positive to build a scheduler")

    def ratio(step: int) -> float:
        return get_lr(step, cfg) / cfg.lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=ratio)


def describe(cfg: ScheduleConfig, n_samples: int = 10) -> str:
    """A one-line-per-sample text plot, for the book's schedule figure."""
    rows = [f"{cfg.kind} lr={cfg.lr:g} warmup={cfg.warmup_steps} total={cfg.total_steps}"]
    for i in range(n_samples):
        step = round(i * (cfg.total_steps - 1) / max(n_samples - 1, 1))
        lr = get_lr(step, cfg)
        bar = "#" * round(40 * lr / max(cfg.lr, 1e-12))
        rows.append(f"  step {step:>7d}  lr {lr:.6e}  {bar}")
    return "\n".join(rows)


__all__ = ["KINDS", "ScheduleConfig", "build_scheduler", "describe", "get_lr"]
