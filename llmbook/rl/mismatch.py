"""Train/rollout logprob divergence: measure it, then correct for it.

Chapter 32 (Reinforcement Learning at Scale), problem two.

Your rollout engine and your training engine both compute logits for the same
model and the same tokens. They do not produce the same numbers. Not
approximately-the-same-with-a-different-random-seed; genuinely different
values, deterministically, every time. The two engines use different kernels
for the same mathematical operation, floating-point addition is not
associative, and the rollout engine batches dynamically, so the same sequence
computed in a batch of 64 and in a batch of 8 goes down different kernel paths
with different tile sizes and different reduction trees.

Why it matters: every policy-gradient method is built on a ratio between the
probability the current policy assigns to a token and the probability the
sampling policy assigned to it. In a colocated synchronous setup you believe
those are the same policy on the first inner epoch, so the ratio should be
exactly 1 and the clipped objective should reduce to the vanilla policy
gradient. Compute the numerator with the trainer and take the denominator from
the rollout engine's reported logprobs, and the ratio is 1 + eps_t instead,
with eps_t larger on exactly the low-probability tokens whose logprobs are
most sensitive to small logit perturbations.

The symptom is a run that trains fine at one rollout batch size and diverges
at another, with no change to any hyperparameter you know about.

This module does the measurement (``compare_logprobs``, which returns the full
distribution because the tail is where the damage is, not the mean) and the
statistical mitigation (``is_weights``). The engineering mitigation is
elsewhere: verl's ``vexact`` path uses batch-invariant kernels and a shared
model definition between rollout and FSDP training, and
``DeterministicBackend(batch_invariant=True)`` in ``rollout.py`` is what that
looks like from a test's point of view.

Sources:
    Schulman et al., "Proximal Policy Optimization Algorithms" — OpenAI, 2017.
    The clipped-ratio objective whose sensitivity is worked through here.
    Shao et al., "DeepSeekMath" (introduces GRPO) — arXiv:2402.03300.
    verl (HybridFlow) — github.com/verl-project/verl. The ``vexact``
    zero-mismatch rollout path.
    SemiAnalysis, "RL Systems: Mind the Gap — Matching Trainer and Generator
    Throughput" — semianalysis.com, June 2026 (secondary).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

DEFAULT_CLIP = 2.0
DEFAULT_LOG_RATIO_BOUND = 10.0


def is_weights(train_lp: Tensor, rollout_lp: Tensor, clip: float = 2.0) -> Tensor:
    """Per-token correction for train/rollout engine mismatch.

    train_lp, rollout_lp: (B, T) logprobs of the SAME sampled tokens.
    Returns (B, T) weights, clipped to bound gradient variance.
    """
    log_ratio = (train_lp - rollout_lp).clamp(-10.0, 10.0)
    return log_ratio.exp().clamp(max=clip)  # (B, T)


@dataclass(frozen=True)
class LogprobDelta:
    """The full distribution of per-token disagreement, not just its mean.

    Chapter 32's debugging checklist is explicit: read the 99th percentile,
    not the mean. A mean under threshold with a heavy tail is still a broken
    run, because the tokens in that tail are the low-probability ones, which
    are exactly the ones a clipped objective makes decisions about.
    """

    n_tokens: int
    mean_abs: float
    median_abs: float
    p95_abs: float
    p99_abs: float
    max_abs: float
    mean_signed: float
    sequence_bias: float

    def exceeds(self, threshold: float, *, statistic: str = "p99_abs") -> bool:
        """True when the named statistic is above ``threshold``."""
        value = getattr(self, statistic, None)
        if value is None:
            raise AttributeError(f"LogprobDelta has no statistic {statistic!r}")
        return bool(value > threshold)

    def as_row(self) -> dict[str, float]:
        """One flat row for the joined step record in ``observability.py``."""
        return {
            "logprob_delta_mean": self.mean_abs,
            "logprob_delta_p99": self.p99_abs,
            "logprob_delta_max": self.max_abs,
            "logprob_delta_signed": self.mean_signed,
            "sequence_bias": self.sequence_bias,
        }


def compare_logprobs(
    train_lp: Tensor,
    rollout_lp: Tensor,
    mask: Tensor | None = None,
) -> LogprobDelta:
    """Measure the disagreement between two engines on the same tokens.

    Args:
        train_lp: (B, T) logprobs computed by the training engine.
        rollout_lp: (B, T) logprobs reported by the rollout engine, for the
            same sampled tokens in the same positions.
        mask: (B, T) bool or float, 1 where a position is a real generated
            token. Padding included in this measurement makes the mean look
            wonderful, which is how a broken run passes its own regression
            guard.

    Returns:
        The distribution of ``|train - rollout|`` plus the signed mean, which
        is the number that actually compounds.
    """
    if train_lp.shape != rollout_lp.shape:
        raise ValueError(
            f"shape mismatch: train {tuple(train_lp.shape)} vs "
            f"rollout {tuple(rollout_lp.shape)}. These must be the logprobs "
            "of the same sampled tokens in the same positions."
        )
    diff = (train_lp - rollout_lp).to(torch.float64)  # (B, T)
    if mask is None:
        flat = diff.reshape(-1)  # (B*T,)
        per_seq = diff.sum(dim=-1)  # (B,)
        lengths = torch.full(
            (diff.shape[0],), diff.shape[-1], dtype=torch.float64
        )  # (B,)
    else:
        m = mask.to(torch.float64)  # (B, T)
        flat = diff[m.bool()].reshape(-1)  # (n_real,)
        per_seq = (diff * m).sum(dim=-1)  # (B,)
        lengths = m.sum(dim=-1).clamp(min=1.0)  # (B,)
    if flat.numel() == 0:
        raise ValueError("no unmasked tokens to compare")
    absdiff = flat.abs()  # (n,)
    quantiles = torch.tensor([0.5, 0.95, 0.99], dtype=torch.float64)
    q = torch.quantile(absdiff, quantiles)  # (3,)
    # The signed per-token mean is what compounds along a sequence. The
    # chapter's worked example: a systematic 0.002 nats per token becomes
    # e^2 ~= 7.4 across 1,000 tokens, at which point every clipping decision
    # is being made on the wrong side of the threshold.
    return LogprobDelta(
        n_tokens=int(absdiff.numel()),
        mean_abs=float(absdiff.mean()),
        median_abs=float(q[0]),
        p95_abs=float(q[1]),
        p99_abs=float(q[2]),
        max_abs=float(absdiff.max()),
        mean_signed=float(flat.mean()),
        sequence_bias=float((per_seq / lengths).mean() * lengths.mean()),
    )


def sequence_ratio(train_lp: Tensor, rollout_lp: Tensor, mask: Tensor | None = None) -> Tensor:
    """Sequence-level ratio, exp of the summed per-token log difference. (B,)

    Provided so you can see the compounding rather than read about it. A
    sequence-level ratio is the wrong estimator for a long completion and this
    function exists mostly to demonstrate why: the per-token discrepancies do
    not cancel, because they are not zero-mean.
    """
    diff = train_lp - rollout_lp  # (B, T)
    if mask is not None:
        diff = diff * mask.to(diff.dtype)  # (B, T)
    return diff.sum(dim=-1).exp()  # (B,)


def compounded_bias(per_token_nats: float, length: int) -> float:
    """The chapter's worked example as a function. exp(bias * length).

    ``compounded_bias(0.002, 1000)`` is about 7.4, which is the number that
    should stop anyone from computing a sequence-level ratio across a long
    reasoning completion.
    """
    return math.exp(per_token_nats * length)


def importance_weighted_mean(
    values: Tensor,
    weights: Tensor,
    *,
    self_normalized: bool = False,
) -> Tensor:
    """Estimate E_train[f] from samples drawn under the rollout policy.

    With ``w = pi_train / pi_rollout``, the estimator ``mean(w * f)`` is
    unbiased for the expectation under the training policy: this is the whole
    justification for correcting the mismatch statistically rather than
    engineering it away. ``tests/test_rollout_mismatch.py`` asserts the
    identity exactly by enumerating a small vocabulary rather than by
    sampling, because an exact assertion cannot flake.

    Args:
        values: Any per-sample quantity f.
        weights: Importance weights, **unclipped**. Clipping bounds variance
            and breaks unbiasedness; that is a deliberate trade you make in
            training, not one you should make while checking the estimator.
        self_normalized: Divide by the mean weight. Consistent but biased at
            finite sample size, and lower variance. Use it in training, not in
            a correctness test.
    """
    num = (weights * values).mean()
    if not self_normalized:
        return num
    return num / weights.mean().clamp(min=torch.finfo(weights.dtype).tiny)


def corrected_advantages(
    advantages: Tensor,
    train_lp: Tensor,
    rollout_lp: Tensor,
    *,
    clip: float = DEFAULT_CLIP,
    mask: Tensor | None = None,
) -> Tensor:
    """Apply the off-policy correction to a per-token advantage tensor.

    Args:
        advantages: (B, T) group-normalized advantages from GRPO.
        train_lp: (B, T) logprobs under the trainer.
        rollout_lp: (B, T) logprobs reported by the rollout engine.
        clip: Upper bound on the weight, to keep gradient variance finite.
        mask: (B, T) padding mask.

    Returns:
        (B, T) corrected advantages.
    """
    w = is_weights(train_lp, rollout_lp, clip=clip)  # (B, T)
    if mask is not None:
        w = w * mask.to(w.dtype)  # (B, T)
    return advantages * w  # (B, T)


@dataclass
class MismatchGuard:
    """A regression guard you can put in CI, with a threshold you chose.

    It will fire the day someone upgrades an inference engine and changes a
    default, which is the entire reason it exists. Set ``statistic`` to a tail
    quantile rather than the mean, and set the threshold by measuring your own
    stack rather than by copying a number out of this file.
    """

    threshold: float = 0.02
    statistic: str = "p99_abs"
    history: list[LogprobDelta] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = []

    def check(
        self,
        train_lp: Tensor,
        rollout_lp: Tensor,
        mask: Tensor | None = None,
    ) -> LogprobDelta:
        """Measure, record, and raise if the chosen statistic is over budget."""
        delta = compare_logprobs(train_lp, rollout_lp, mask)
        self.history.append(delta)
        if delta.exceeds(self.threshold, statistic=self.statistic):
            raise AssertionError(
                f"train/rollout logprob {self.statistic} is "
                f"{getattr(delta, self.statistic):.4f} nats, over the "
                f"{self.threshold} budget. Either an engine default moved, "
                "or the two sides stopped sharing a model definition."
            )
        return delta

    def trend(self) -> list[float]:
        """The chosen statistic over time. A step change dates the regression."""
        return [float(getattr(d, self.statistic)) for d in self.history]


def logprobs_from_distributions(
    probs: Sequence[Sequence[float]], tokens: Sequence[int]
) -> Tensor:
    """Helper: pick out the sampled tokens' logprobs from full distributions.

    Useful when you have the whole distribution, which you do in a test and
    never do in production.
    """
    rows = [math.log(max(probs[i][t], 1e-300)) for i, t in enumerate(tokens)]
    return torch.tensor(rows, dtype=torch.float64).unsqueeze(0)  # (1, T)


def measure(cfg: dict[str, object]) -> str:
    """CLI adapter for ``run_rl_scale.py --check-mismatch``.

    See ``llmbook.rl.entry.measure_mismatch``; imported inside the function
    because that module imports this one.
    """
    from llmbook.rl.entry import measure_mismatch

    return measure_mismatch(cfg)
