"""The two engines do not agree, and the correction for it is unbiased.

Chapter 32 (Reinforcement Learning at Scale), problem two.

Two properties:

  * the per-token logprob delta between the training and rollout paths stays
    under a threshold you chose deliberately -- a regression guard that will
    fire the day someone upgrades an inference engine and changes a default;
  * the importance-sampling correction is **unbiased** on a synthetic
    mismatch, which is the reason it is a correction rather than a fudge.

The unbiasedness assertion is exact rather than Monte Carlo. Over a small
vocabulary the identity ``E_q[w f] = E_p[f]`` with ``w = p/q`` can be checked
by enumeration, and an exact assertion cannot flake at 3 a.m. in CI.

The mismatch itself is produced without installing two inference engines:
``DeterministicBackend(batch_invariant=False)`` makes the logits depend on
what else was in the batch, which is what dynamic batching actually does when
it sends the same sequence down a different tile size with a different
reduction tree.

CPU, no GPU, no network.
"""

from __future__ import annotations

import math

import pytest
import torch

from llmbook.rl.mismatch import (
    MismatchGuard,
    compare_logprobs,
    compounded_bias,
    corrected_advantages,
    importance_weighted_mean,
    is_weights,
    sequence_ratio,
)
from llmbook.rl.rollout import DeterministicBackend

VOCAB = 16
THRESHOLD = 0.08  # chosen against the measurement below, not copied


def paired_logprobs(
    noise: float = 0.02, batch: int = 6, length: int = 12
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score the same tokens under a batch-invariant and a batch-dependent path."""
    trainer = DeterministicBackend(vocab_size=VOCAB, seed=5)
    rollout = DeterministicBackend(
        vocab_size=VOCAB, seed=5, batch_invariant=False, logit_noise=noise
    )
    prompts = [[(i * 3 + 1) % VOCAB, (i * 5 + 2) % VOCAB] for i in range(batch)]
    sequences = [
        p + [(i * 7 + j) % VOCAB for j in range(1, length + 1)]
        for i, p in enumerate(prompts)
    ]
    n_prompt = [len(p) for p in prompts]
    train = torch.tensor(trainer.score(sequences, n_prompt))  # (B, T)
    roll = torch.tensor(rollout.score(sequences, n_prompt))  # (B, T)
    return train, roll


# ---------------------------------------------------------------------------
# The regression guard
# ---------------------------------------------------------------------------


def test_engines_agree_exactly_when_batch_invariant() -> None:
    """The engineering fix, asserted as an invariant rather than described.

    Batch-invariant kernels and one shared model definition make the ratio
    exactly 1, which is what ``verl``'s ``vexact`` path buys.
    """
    train, roll = paired_logprobs(noise=0.0)
    assert torch.equal(train, roll)
    delta = compare_logprobs(train, roll)
    assert delta.max_abs == 0.0


def test_per_token_delta_stays_under_threshold() -> None:
    train, roll = paired_logprobs(noise=0.02)
    delta = compare_logprobs(train, roll)
    assert delta.n_tokens == 72
    assert delta.mean_abs < THRESHOLD
    assert delta.p99_abs < THRESHOLD
    assert delta.max_abs > 0.0  # the engines really do disagree


def test_guard_fires_when_a_default_moves() -> None:
    """A larger perturbation is the engine upgrade this guard exists to catch."""
    guard = MismatchGuard(threshold=THRESHOLD, statistic="p99_abs")
    guard.check(*paired_logprobs(noise=0.02))
    with pytest.raises(AssertionError, match="over the"):
        guard.check(*paired_logprobs(noise=0.5))
    assert len(guard.trend()) == 2
    assert guard.trend()[1] > guard.trend()[0]


def test_mean_can_pass_while_the_tail_fails() -> None:
    """Read the 99th percentile, not the mean. A heavy tail is still broken."""
    train = torch.zeros(1, 100, dtype=torch.float64)
    roll = torch.zeros(1, 100, dtype=torch.float64)
    roll[0, :2] = 1.0  # two badly wrong tokens in a hundred
    delta = compare_logprobs(train, roll)
    assert delta.mean_abs == pytest.approx(0.02)
    assert delta.p99_abs == pytest.approx(1.0)
    assert not delta.exceeds(0.05, statistic="mean_abs")
    assert delta.exceeds(0.05, statistic="p99_abs")


def test_padding_must_be_masked() -> None:
    """Padding in the measurement makes the mean look wonderful."""
    train = torch.zeros(2, 10, dtype=torch.float64)
    roll = torch.zeros(2, 10, dtype=torch.float64)
    roll[:, :2] = 0.5  # the two real tokens disagree; the rest is padding
    mask = torch.zeros(2, 10)
    mask[:, :2] = 1
    assert compare_logprobs(train, roll).mean_abs == pytest.approx(0.1)
    assert compare_logprobs(train, roll, mask).mean_abs == pytest.approx(0.5)


def test_shape_mismatch_is_named() -> None:
    with pytest.raises(ValueError, match="same sampled tokens"):
        compare_logprobs(torch.zeros(2, 5), torch.zeros(2, 6))


# ---------------------------------------------------------------------------
# The correction, and that it is unbiased
# ---------------------------------------------------------------------------


def test_is_weights_are_one_when_the_engines_agree() -> None:
    train, roll = paired_logprobs(noise=0.0)
    assert torch.allclose(is_weights(train, roll), torch.ones_like(train))


def test_importance_correction_is_unbiased_exactly() -> None:
    """``E_q[w f] = E_p[f]`` with ``w = p/q``, checked by enumeration.

    Sampling from the rollout policy q and weighting by the ratio recovers the
    expectation under the training policy p. That identity is the whole
    justification for correcting the mismatch statistically instead of
    engineering it away, so it is asserted exactly rather than approximately.
    """
    gen = torch.Generator().manual_seed(17)
    p = torch.softmax(torch.randn(VOCAB, generator=gen), dim=0).double()  # (V,)
    q = torch.softmax(torch.randn(VOCAB, generator=gen), dim=0).double()  # (V,)
    f = torch.randn(VOCAB, generator=gen).double()  # (V,)

    train_lp = p.log().unsqueeze(0)  # (1, V)
    roll_lp = q.log().unsqueeze(0)  # (1, V)
    w = is_weights(train_lp, roll_lp, clip=float("inf"))[0]  # (V,)

    under_p = float((p * f).sum())
    corrected = float((q * w * f).sum())  # E_q[w f], enumerated
    assert corrected == pytest.approx(under_p, rel=1e-9)

    uncorrected = float((q * f).sum())
    assert uncorrected != pytest.approx(under_p, rel=1e-6)


def test_clipping_trades_bias_for_variance_deliberately() -> None:
    """Clipping bounds gradient variance and breaks unbiasedness. Both are true."""
    train = torch.tensor([[0.0, 0.0]])
    roll = torch.tensor([[-4.0, 0.0]])  # one token the rollout thought unlikely
    unclipped = is_weights(train, roll, clip=float("inf"))
    clipped = is_weights(train, roll, clip=2.0)
    assert unclipped[0, 0] == pytest.approx(math.exp(4.0), rel=1e-5)
    assert clipped[0, 0] == pytest.approx(2.0)
    assert clipped[0, 1] == pytest.approx(1.0)


def test_log_ratio_is_bounded_before_exponentiating() -> None:
    """A pathological logprob must not become inf and poison the batch."""
    train = torch.tensor([[0.0]])
    roll = torch.tensor([[-1e6]])
    w = is_weights(train, roll, clip=float("inf"))
    assert torch.isfinite(w).all()
    assert w[0, 0] == pytest.approx(math.exp(10.0), rel=1e-5)


def test_importance_weighted_mean_matches_manual() -> None:
    values = torch.tensor([1.0, 2.0, 3.0])
    weights = torch.tensor([0.5, 1.0, 1.5])
    assert float(importance_weighted_mean(values, weights)) == pytest.approx(
        (0.5 + 2.0 + 4.5) / 3
    )
    self_norm = float(importance_weighted_mean(values, weights, self_normalized=True))
    assert self_norm == pytest.approx((0.5 + 2.0 + 4.5) / 3 / 1.0)


def test_corrected_advantages_respect_the_mask() -> None:
    advantages = torch.ones(1, 3)
    train = torch.zeros(1, 3)
    roll = torch.zeros(1, 3)
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    out = corrected_advantages(advantages, train, roll, mask=mask)
    assert out.tolist() == [[1.0, 1.0, 0.0]]


# ---------------------------------------------------------------------------
# The compounding the chapter works through
# ---------------------------------------------------------------------------


def test_sequence_bias_compounds() -> None:
    """0.002 nats per token over 1,000 tokens is a ratio of about 7.4."""
    assert compounded_bias(0.002, 1000) == pytest.approx(math.exp(2.0))
    assert compounded_bias(0.002, 1000) > 7.0


def test_sequence_ratio_diverges_where_per_token_does_not() -> None:
    """Per-token discrepancies do not cancel, because they are not zero-mean."""
    train = torch.full((1, 1000), 0.0)
    roll = torch.full((1, 1000), -0.002)
    per_token = compare_logprobs(train, roll)
    assert per_token.mean_abs == pytest.approx(0.002)
    assert float(sequence_ratio(train, roll)[0]) == pytest.approx(
        math.exp(2.0), rel=1e-4
    )
