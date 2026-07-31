"""GRPO: group-relative advantages, verifiable rewards, no critic.

Chapter 31 (Reinforcement Learning for Reasoning).

The value of a prompt, in a setting with deterministic transitions and a single
terminal reward, is nothing more than the expected reward of completing it
under the current policy. That is an expectation over the policy's own output
distribution, and you have the policy, so you can sample it. A 24 GB trained
network with its own optimizer state, its own initialization pathology and its
own divergence modes is replaced by an average over samples you were generating
anyway.

Three things about the substitution are worth knowing before you debug it.

**The group standard deviation is a per-prompt rescaling, not a variance
requirement.** Dividing by it means the effective step size for a prompt
depends on how much its group's rewards varied, which implicitly upweights
prompts the model finds nearly-solved or nearly-hopeless relative to prompts in
the middle.

**Zero-variance groups contribute exactly nothing.** On a problem the model
always solves, or never solves, the whole group is wasted generation.
``dead_group_fraction`` belongs on the dashboard from step one; it is the
fraction of your generation budget that produced no gradient, and dynamic
filtering (Chapter 32) is the highest-value optimization in a GRPO run.

**One scalar advantage is broadcast to every token of its completion.** There
is no per-token credit assignment. GRPO is a sequence-level algorithm wearing
token-level clothing; it works because over many samples the tokens that
contribute to success appear more often in successful completions, and it is
why long completions and rare tokens behave strangely.

Using the same G samples for the baseline and the gradient introduces an
O(1/G) bias, because ``r_i`` appears in the baseline subtracted from ``r_i``.
:func:`group_advantages` offers the leave-one-out baseline that removes it
exactly, at the cost of the arithmetic and nothing else. GRPO as published uses
the plain group mean, which is the default here so the module matches the paper.

Primary source: Shao et al., DeepSeekMath, arXiv:2402.03300. The pure-RL result
and its reported readability problems: DeepSeek-AI, DeepSeek-R1,
arXiv:2501.12948. The clipped surrogate GRPO retains: Schulman et al., PPO,
2017.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import Tensor

from llmbook.posttrain.reward_model import low_variance_kl

Normalization = Literal["per_sequence", "per_token"]


class Policy(Protocol):
    """The slice of a rollout engine this module needs."""

    def sample(self, prompt: str, n: int, temperature: float) -> list[str]:
        ...


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------


def group_advantages(
    rewards: Tensor, eps: float = 1e-4, *, leave_one_out: bool = False
) -> Tensor:
    """Group-normalized advantages. rewards: (P, G) -> (P, G).

    ``unbiased=False`` matches the population standard deviation used in the
    chapter's worked example, and the explicit ``dead`` mask is not defensive
    coding, it is the diagnostic: ``dead.float().mean()`` is the fraction of
    your generation budget that produced no gradient.

    With ``leave_one_out=True`` each sample's baseline is the mean of the other
    ``G - 1`` rewards, which restores exact unbiasedness. The scale is still the
    full group's standard deviation, so a degenerate group is still exactly
    zero.

    Worth working out once, because the arithmetic is more interesting than it
    looks. Writing ``S`` for the group's sum, the leave-one-out advantage is
    ``r_i - (S - r_i)/(G-1) = (G/(G-1)) * (r_i - mean)``, so it is the plain
    advantage times a constant ``G/(G-1)``. The two therefore point in exactly
    the same direction and both sum to zero across a group; the entire
    correction is that scale factor, which is the shrinkage caused by ``r_i``
    sitting inside its own baseline. At ``G = 8`` it is 14%, and once you are
    dividing by the group standard deviation anyway, the choice amounts to a
    per-group step-size factor rather than a different estimator shape. Knowing
    that is what stops you looking for a bug when the two produce
    indistinguishable runs.
    """
    if rewards.dim() != 2:
        raise ValueError(f"rewards must be (P, G), got {tuple(rewards.shape)}")
    g = rewards.size(1)
    if leave_one_out:
        if g < 2:
            raise ValueError("leave-one-out needs G >= 2")
        total = rewards.sum(dim=1, keepdim=True)  # (P, 1)
        mean = (total - rewards) / (g - 1)  # (P, G) each sample's own baseline
    else:
        mean = rewards.mean(dim=1, keepdim=True)  # (P, 1)
    std = rewards.std(dim=1, unbiased=False, keepdim=True)
    dead = std.squeeze(1) < eps  # (P,) no signal
    adv = (rewards - mean) / std.clamp_min(eps)
    return adv.masked_fill(dead.unsqueeze(1), 0.0)


def dead_group_fraction(rewards: Tensor, eps: float = 1e-4) -> float:
    """Fraction of groups whose completions all scored the same.

    Expect it small early and rising as the model improves. A large value early
    means the problem set is mismatched to the policy, and no hyperparameter
    reaches that.
    """
    std = rewards.std(dim=1, unbiased=False)
    return float((std < eps).float().mean())


def pass_at_g(
    policy: Policy,
    prompts: list[str],
    refs: list[str],
    g: int = 8,
    *,
    reward_fn: object = None,
    temperature: float = 1.0,
) -> float:
    """Fraction of prompts solved at least once in g samples.

    Run this before you launch. RL elicits behaviour; it does not install it.
    If sampling G completions from your starting policy yields zero correct
    answers, every reward in the group is zero, the advantage is zero, and
    there is no gradient. The run does not fail loudly — it sits there.

    If this returns something very close to zero, stop. No configuration change
    will help; you need an easier problem set, a better starting checkpoint, or
    a supervised cold start.
    """
    if reward_fn is None:
        from llmbook.posttrain.rewards.math_answer import math_reward as reward_fn
    hit = 0
    for p, ref in zip(prompts, refs):
        outs = policy.sample(p, n=g, temperature=temperature)
        if any(reward_fn(o, ref) > 0.5 for o in outs):  # type: ignore[operator]
            hit += 1
    return hit / len(prompts)


# ---------------------------------------------------------------------------
# The objective
# ---------------------------------------------------------------------------


@dataclass
class GRPOConfig:
    """Group size, clip range, KL weight, and the normalization fork."""

    group_size: int = 8
    clip_low: float = 0.2
    #: DAPO's decoupled asymmetric clip. Under a symmetric range, raising a
    #: token from probability 0.001 is capped at a 20% relative increase, which
    #: is almost nothing in absolute terms, so the policy's low-probability
    #: tail is frozen and entropy collapses. ``None`` keeps it symmetric.
    clip_high: float | None = None
    beta: float = 0.04
    normalization: Normalization = "per_sequence"
    leave_one_out: bool = False
    adv_eps: float = 1e-4

    def __post_init__(self) -> None:
        if self.normalization not in ("per_sequence", "per_token"):
            raise ValueError(
                "normalization must be 'per_sequence' or 'per_token'; the two "
                "produce visibly different length dynamics and the difference "
                "is invisible in the loss curve, so it is not a default to "
                "leave unread"
            )


def _masked_reduce(
    per_token: Tensor, mask: Tensor, normalization: Normalization
) -> Tensor:
    """Reduce a per-token quantity under the chosen normalization.

    A real fork with a real consequence. ``per_sequence`` averages within a
    completion before averaging across completions, so every completion
    contributes equally regardless of length and each token of a long
    completion carries less weight than each token of a short one — which
    under-weights exactly the long derivations a reasoning run cares about.
    ``per_token`` pools all tokens into one average, so every token counts
    equally and long completions steer the update in proportion to their
    length. Neither is obviously right. Know which one you are running.
    """
    m = mask.to(per_token.dtype)
    if normalization == "per_token":
        return (per_token * m).sum() / m.sum().clamp_min(1.0)
    per_seq = (per_token * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)  # (N,)
    return per_seq.mean()


def grpo_loss(
    logp: Tensor,
    old_logp: Tensor,
    advantages: Tensor,
    mask: Tensor,
    *,
    ref_logp: Tensor | None = None,
    config: GRPOConfig | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """The clipped token-level objective with a per-token KL term.

    Args:
        logp: ``(N, T)`` log-probabilities of the sampled tokens under the
            current policy, where ``N = P * G`` completions.
        old_logp: ``(N, T)`` under the policy that generated them.
        advantages: ``(N,)`` one scalar per completion, broadcast to every one
            of its tokens. This is the step that is easy to miss and is the
            source of GRPO's characteristic behaviour.
        mask: ``(N, T)`` 1 on generated tokens, 0 on prompt and padding.
        ref_logp: ``(N, T)`` under the frozen reference. Omit to drop the KL
            term, which is what a run with no reference anchor looks like.

    Note where the KL enters: as a term in the loss, not as per-token reward
    shaping the way InstructGPT applied it. With a group-relative advantage
    there is no value function to propagate a shaped reward through, and
    shaping it into the reward would only change the group's mean, which the
    baseline then subtracts back out.

    Returns ``(loss, stats)``.
    """
    cfg = config or GRPOConfig()
    hi = cfg.clip_low if cfg.clip_high is None else cfg.clip_high
    adv = advantages.unsqueeze(-1)  # (N, 1) -> broadcast over tokens

    ratio = (logp - old_logp).exp()  # (N, T)
    unclipped = ratio * adv  # (N, T)
    clipped = ratio.clamp(1.0 - cfg.clip_low, 1.0 + hi) * adv  # (N, T)
    policy_term = -torch.min(unclipped, clipped)  # (N, T) minimize

    kl = torch.zeros_like(policy_term)
    if ref_logp is not None:
        kl = low_variance_kl(logp, ref_logp)  # (N, T) non-negative

    per_token = policy_term + cfg.beta * kl  # (N, T)
    loss = _masked_reduce(per_token, mask, cfg.normalization)

    m = mask.to(ratio.dtype)
    denom = m.sum().clamp_min(1.0)
    was_clipped = ((ratio < 1.0 - cfg.clip_low) | (ratio > 1.0 + hi)).to(ratio.dtype)
    stats = {
        "clip_frac": float((was_clipped * m).sum() / denom),
        "kl": float((kl.detach() * m).sum() / denom),
        "ratio_mean": float((ratio.detach() * m).sum() / denom),
        "adv_mean": float(advantages.detach().mean()),
        "adv_std": float(advantages.detach().std(unbiased=False))
        if advantages.numel() > 1
        else 0.0,
    }
    return loss, stats


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------


@dataclass
class RolloutGroup:
    """One prompt's G completions and their scores.

    Kept as a dataclass rather than a tuple because the dashboard reads five
    things off it — reward, dead-group fraction, mean completion length,
    entropy, and held-out accuracy — and a tuple loses the names by the time it
    reaches the logger.
    """

    prompt: str
    completions: list[str]
    rewards: list[float]
    reference: str | None = None

    @property
    def solved(self) -> bool:
        return any(r > 0.5 for r in self.rewards)

    @property
    def is_dead(self) -> bool:
        return len(set(self.rewards)) <= 1

    @property
    def mean_length(self) -> float:
        if not self.completions:
            return 0.0
        return sum(len(c) for c in self.completions) / len(self.completions)


def rollout(
    policy: Policy,
    prompts: Sequence[str],
    references: Sequence[str],
    reward_fn: object,
    *,
    group_size: int = 8,
    temperature: float = 1.0,
) -> list[RolloutGroup]:
    """Sample G completions per prompt and score every one.

    Temperature matters here in a way it does not in serving: the group's
    reward variance is the gradient, so a temperature low enough to make the
    completions near-identical produces dead groups and no learning. This is
    also the mechanism by which a heavily distilled, homogenized policy
    (Chapter 33) makes an RL run expensive before it starts.
    """
    groups: list[RolloutGroup] = []
    for prompt, ref in zip(prompts, references):
        outs = policy.sample(prompt, n=group_size, temperature=temperature)
        rewards = [float(reward_fn(o, ref)) for o in outs]  # type: ignore[operator]
        groups.append(RolloutGroup(prompt, list(outs), rewards, ref))
    return groups


def stack_rewards(groups: Sequence[RolloutGroup]) -> Tensor:
    """``(P, G)`` reward matrix from a list of groups."""
    if not groups:
        raise ValueError("no groups")
    width = len(groups[0].rewards)
    if any(len(g.rewards) != width for g in groups):
        raise ValueError("ragged groups; every prompt needs the same G")
    return torch.tensor([g.rewards for g in groups], dtype=torch.float32)


def filter_dead_groups(
    groups: Sequence[RolloutGroup],
) -> tuple[list[RolloutGroup], float]:
    """DAPO's dynamic sampling: drop zero-variance groups, report the rate.

    Returns ``(kept, dead_fraction)``. Keeping them costs nothing in gradient
    and everything in memory bandwidth, and the fraction is the number that
    tells you whether your problem set is graded correctly.
    """
    kept = [g for g in groups if not g.is_dead]
    dead = 1.0 - (len(kept) / len(groups)) if groups else 0.0
    return kept, dead


def entropy_from_logprobs(logp: Tensor, mask: Tensor) -> float:
    """Mean negative log-probability of the sampled tokens, as an entropy proxy.

    Watch it as a first-class metric next to KL. A policy can collapse onto a
    single high-reward mode while its KL to the reference stays moderate,
    because concentrating probability mass the reference also assigned is cheap
    in KL. The symptom is entropy falling while KL looks acceptable, and the
    result is a model that gives the same shape of answer to everything.
    """
    m = mask.to(logp.dtype)
    return float(-(logp.detach() * m).sum() / m.sum().clamp_min(1.0))
