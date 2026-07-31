"""GRPO's advantages and objective, pinned on their degenerate cases.

Chapter 31. Four properties:

  * group advantages sum to approximately zero within each group, which is the
    visible signature of a mean-subtracted baseline
  * a degenerate group with identical rewards yields exactly zero advantage,
    rather than a division by zero or a huge number
  * the loss reduces to the plain policy gradient when all ratios are one
  * the KL estimator is non-negative on every sample
"""

from __future__ import annotations

import pytest
import torch

from llmbook.posttrain.grpo import (
    GRPOConfig,
    RolloutGroup,
    dead_group_fraction,
    entropy_from_logprobs,
    filter_dead_groups,
    group_advantages,
    grpo_loss,
    pass_at_g,
    rollout,
    stack_rewards,
)
from llmbook.posttrain.reward_model import low_variance_kl


class StubPolicy:
    """Returns a fixed list of completions per prompt. No model, no GPU."""

    def __init__(self, outputs: dict[str, list[str]]) -> None:
        self.outputs = outputs
        self.calls = 0

    def sample(self, prompt: str, n: int, temperature: float) -> list[str]:
        self.calls += 1
        return self.outputs[prompt][:n]


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------


def test_advantages_sum_to_zero_within_a_group() -> None:
    torch.manual_seed(0)
    rewards = torch.rand(5, 8)
    adv = group_advantages(rewards)
    torch.testing.assert_close(
        adv.sum(dim=1), torch.zeros(5), rtol=0, atol=1e-5
    )


def test_worked_example_from_the_chapter() -> None:
    """Six completions scoring 1.0, 1.0, 0.1, 0.1, 0.0, 1.0.

    Mean 0.533, population standard deviation 0.468, advantages +1.00, +1.00,
    -0.93, -0.93, -1.14, +1.00. Worth checking digit by digit once, because
    seeing it removes all the mystery.
    """
    rewards = torch.tensor([[1.0, 1.0, 0.1, 0.1, 0.0, 1.0]])
    adv = group_advantages(rewards)
    assert rewards.mean().item() == pytest.approx(0.5333, abs=1e-3)
    assert rewards.std(unbiased=False).item() == pytest.approx(0.4681, abs=1e-3)
    expected = torch.tensor([[1.00, 1.00, -0.93, -0.93, -1.14, 1.00]])
    torch.testing.assert_close(adv, expected, rtol=0, atol=0.01)
    assert adv.sum().abs().item() < 1e-5


def test_degenerate_group_yields_exactly_zero() -> None:
    """A problem the model always solves, or never solves, is dead generation."""
    all_right = torch.ones(2, 4)
    all_wrong = torch.zeros(2, 4)
    torch.testing.assert_close(group_advantages(all_right), torch.zeros(2, 4))
    torch.testing.assert_close(group_advantages(all_wrong), torch.zeros(2, 4))
    assert torch.isfinite(group_advantages(all_right)).all()


def test_dead_group_fraction_is_the_dashboard_metric() -> None:
    rewards = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.5, 0.1]])
    assert dead_group_fraction(rewards) == pytest.approx(0.5)


def test_leave_one_out_is_the_plain_baseline_times_g_over_g_minus_one() -> None:
    """The whole correction is one constant factor, and it is worth knowing.

    ``r_i`` sits inside the baseline subtracted from ``r_i``, which shrinks
    every advantage by ``(G-1)/G``. Removing it multiplies them all back up by
    ``G/(G-1)`` and changes nothing else -- same direction, same zero sum. If
    you switch the flag and the run looks identical, that is why, not a bug.
    """
    torch.manual_seed(0)
    rewards = torch.rand(3, 8)
    plain = group_advantages(rewards)
    loo = group_advantages(rewards, leave_one_out=True)
    torch.testing.assert_close(loo, plain * (8 / 7))
    assert plain.sum().abs() < 1e-5
    assert loo.sum().abs() < 1e-5
    # It is still exactly zero on a degenerate group.
    torch.testing.assert_close(
        group_advantages(torch.ones(1, 4), leave_one_out=True), torch.zeros(1, 4)
    )


def test_leave_one_out_needs_a_real_group() -> None:
    with pytest.raises(ValueError, match="G >= 2"):
        group_advantages(torch.rand(2, 1), leave_one_out=True)


def test_group_advantages_rejects_the_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"must be \(P, G\)"):
        group_advantages(torch.rand(8))


def test_std_division_upweights_nearly_solved_prompts() -> None:
    """Not required by any variance argument, and not neutral.

    Seven of eight solved gives the single failure a large negative advantage;
    an even split gives modest advantages on everything. Know this before you
    debug the length dynamics it produces.
    """
    nearly = torch.tensor([[1.0] * 7 + [0.0]])
    even = torch.tensor([[1.0] * 4 + [0.0] * 4])
    assert group_advantages(nearly).abs().max() > group_advantages(even).abs().max()


# ---------------------------------------------------------------------------
# The objective
# ---------------------------------------------------------------------------


def test_loss_reduces_to_the_policy_gradient_at_ratio_one() -> None:
    torch.manual_seed(0)
    logp = torch.randn(4, 6)
    adv = torch.randn(4)
    mask = torch.ones(4, 6)
    loss, stats = grpo_loss(
        logp, logp.clone(), adv, mask, config=GRPOConfig(beta=0.0)
    )
    torch.testing.assert_close(loss, -adv.mean())
    assert stats["clip_frac"] == 0.0
    assert stats["ratio_mean"] == pytest.approx(1.0, abs=1e-6)


def test_advantage_is_broadcast_to_every_token() -> None:
    """One scalar per completion, applied identically at every position."""
    logp = torch.zeros(2, 5)
    adv = torch.tensor([2.0, -2.0])
    mask = torch.ones(2, 5)
    loss, _ = grpo_loss(logp, logp.clone(), adv, mask, config=GRPOConfig(beta=0.0))
    torch.testing.assert_close(loss, torch.tensor(0.0))
    # A single token's advantage cannot differ from its neighbours', so a
    # completion that is right for the wrong reasons reinforces every token.
    loss_one, _ = grpo_loss(
        logp[:1], logp[:1].clone(), adv[:1], mask[:1], config=GRPOConfig(beta=0.0)
    )
    torch.testing.assert_close(loss_one, torch.tensor(-2.0))


def test_kl_term_is_non_negative_and_penalizes_drift() -> None:
    torch.manual_seed(0)
    logp = torch.randn(3, 8) - 2.0
    ref = torch.randn(3, 8) - 2.0
    mask = torch.ones(3, 8)
    adv = torch.zeros(3)
    loss, stats = grpo_loss(
        logp, logp.clone(), adv, mask, ref_logp=ref, config=GRPOConfig(beta=1.0)
    )
    assert stats["kl"] > 0.0
    assert loss.item() > 0.0  # with zero advantage, only the KL is left
    assert (low_variance_kl(logp, ref) >= 0).all()


def test_no_reference_means_no_kl_term() -> None:
    logp = torch.zeros(2, 4)
    loss, stats = grpo_loss(
        logp, logp.clone(), torch.zeros(2), torch.ones(2, 4),
        config=GRPOConfig(beta=1.0),
    )
    assert stats["kl"] == 0.0
    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_the_two_normalizations_differ_on_ragged_lengths() -> None:
    """A real fork with a real consequence, invisible in the loss curve.

    ``per_sequence`` gives every completion equal weight regardless of length;
    ``per_token`` lets a long completion steer the update in proportion to its
    length. Neither is obviously right, so the config refuses to guess.
    """
    logp = torch.zeros(2, 8)
    adv = torch.tensor([1.0, -1.0])
    mask = torch.zeros(2, 8)
    mask[0, :2] = 1  # short completion, positive advantage
    mask[1, :8] = 1  # long completion, negative advantage
    per_seq, _ = grpo_loss(
        logp, logp.clone(), adv, mask,
        config=GRPOConfig(beta=0.0, normalization="per_sequence"),
    )
    per_tok, _ = grpo_loss(
        logp, logp.clone(), adv, mask,
        config=GRPOConfig(beta=0.0, normalization="per_token"),
    )
    assert per_seq.item() == pytest.approx(0.0, abs=1e-6)
    assert per_tok.item() == pytest.approx(0.6, abs=1e-6)


def test_normalization_must_be_named() -> None:
    with pytest.raises(ValueError, match="per_sequence"):
        GRPOConfig(normalization="whatever")  # type: ignore[arg-type]


def test_clipping_engages_once_the_policy_has_moved() -> None:
    import math

    old = torch.zeros(1, 1)
    logp = torch.full((1, 1), math.log(3.0))
    _, stats = grpo_loss(
        logp, old, torch.ones(1), torch.ones(1, 1), config=GRPOConfig(beta=0.0)
    )
    assert stats["clip_frac"] == 1.0


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------


def reward_by_prefix(completion: str, reference: str) -> float:
    return 1.0 if completion.startswith(reference) else 0.0


def test_pass_at_g_measures_the_starting_condition() -> None:
    """If this is near zero, stop: no hyperparameter reaches it."""
    policy = StubPolicy({"a": ["yes", "no", "no", "no"], "b": ["no"] * 4})
    got = pass_at_g(
        policy, ["a", "b"], ["yes", "yes"], g=4, reward_fn=reward_by_prefix
    )
    assert got == pytest.approx(0.5)

    hopeless = StubPolicy({"a": ["no"] * 4, "b": ["no"] * 4})
    assert pass_at_g(
        hopeless, ["a", "b"], ["yes", "yes"], g=4, reward_fn=reward_by_prefix
    ) == 0.0


def test_rollout_scores_every_completion() -> None:
    policy = StubPolicy({"a": ["yes", "no"], "b": ["yes", "yes"]})
    groups = rollout(
        policy, ["a", "b"], ["yes", "yes"], reward_by_prefix, group_size=2
    )
    assert [g.rewards for g in groups] == [[1.0, 0.0], [1.0, 1.0]]
    assert groups[0].solved and not groups[0].is_dead
    assert groups[1].is_dead  # every completion scored the same
    assert stack_rewards(groups).shape == (2, 2)


def test_filter_dead_groups_reports_the_wasted_budget() -> None:
    groups = [
        RolloutGroup("a", ["x", "y"], [1.0, 0.0]),
        RolloutGroup("b", ["x", "y"], [0.0, 0.0]),
        RolloutGroup("c", ["x", "y"], [1.0, 1.0]),
    ]
    kept, dead = filter_dead_groups(groups)
    assert len(kept) == 1
    assert dead == pytest.approx(2 / 3)


def test_stack_rewards_rejects_ragged_groups() -> None:
    groups = [
        RolloutGroup("a", ["x", "y"], [1.0, 0.0]),
        RolloutGroup("b", ["x"], [1.0]),
    ]
    with pytest.raises(ValueError, match="ragged groups"):
        stack_rewards(groups)


def test_entropy_proxy_falls_as_the_policy_sharpens() -> None:
    mask = torch.ones(1, 4)
    diffuse = torch.full((1, 4), -3.0)
    sharp = torch.full((1, 4), -0.01)
    assert entropy_from_logprobs(diffuse, mask) > entropy_from_logprobs(sharp, mask)


def test_group_mean_length_is_available_for_the_dashboard() -> None:
    group = RolloutGroup("a", ["abc", "de"], [1.0, 0.0])
    assert group.mean_length == pytest.approx(2.5)
