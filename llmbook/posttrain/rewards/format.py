"""Structure rewards, and the gate that keeps them from taking over.

Chapter 31 (Reinforcement Learning for Reasoning).

A format reward pays for output that is parseable: reasoning inside one
delimiter, the final answer inside another, so extraction is deterministic. It
exists because the correctness reward cannot be computed at all if the answer
cannot be located, and because a model early in training produces free-form
text that no extractor handles.

The trap is in how it combines with correctness, and it is the most common
first mistake. Give format and correctness comparable weight in a sum and you
have told the model that half the reward is available for a behaviour that is
enormously easier to learn than the other half. Formatting is a surface pattern
learnable in a few dozen steps; correctness is hard. The optimizer takes the
cheap half immediately, and then — because the group standard deviation is now
dominated by format variation rather than correctness variation — the advantage
signal on correctness is squeezed. You get a model that produces beautifully
tagged empty reasoning.

So :func:`gated` is the shape this module pushes you toward. A weighted sum of
incommensurable terms requires an exchange rate you have no principled basis
for choosing; a gate requires a priority, and you usually do know the priority.
Prefer the structure that asks you the question you can answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence

RewardFn = Callable[[str, str], float]

THINK_ANSWER_RE = re.compile(
    r"(?s)^\s*<think>(?:(?!</?think>).)*</think>\s*"
    r"<answer>(?:(?!</?answer>).)*</answer>\s*$"
)


def think_answer_reward(completion: str, reference: str = "") -> float:
    """1.0 when the completion is exactly one think block and one answer block.

    Anchored at both ends, and both spans forbid a nested opening tag, so the
    "emit several tags and let the extractor pick" strategy scores zero rather
    than scoring the best of several attempts.
    """
    return 1.0 if THINK_ANSWER_RE.match(completion) else 0.0


def tag_balance_reward(
    completion: str, reference: str = "", *, tags: Sequence[str] = ("think", "answer")
) -> float:
    """Fraction of the named tags that appear exactly once, opened and closed.

    A partial-credit version of :func:`think_answer_reward`, useful early in a
    run when nothing is well-formed yet and a hard 0/1 gives the group no
    reward variance, which is the same dead-group problem in another costume.
    """
    if not tags:
        return 0.0
    good = 0
    for tag in tags:
        if completion.count(f"<{tag}>") == 1 and completion.count(f"</{tag}>") == 1:
            good += 1
    return good / len(tags)


def json_reward(completion: str, reference: str = "") -> float:
    """1.0 when the completion parses as JSON, 0.0 otherwise.

    The commonest structure reward in a production stack, and the one where the
    extraction bug is cheapest: parse it, do not pattern-match it.
    """
    try:
        json.loads(completion.strip())
    except (json.JSONDecodeError, ValueError):
        return 0.0
    return 1.0


def length_budget_reward(
    completion: str,
    reference: str = "",
    *,
    budget: int = 512,
    unit: str = "chars",
) -> float:
    """1.0 within budget, decaying linearly to 0 at twice the budget.

    Read the warning before using it. Reward finishing and the model produces
    short answers to hard problems. Reward reasoning and it pads. Penalize
    exceeding a budget with a cliff and it learns to stop exactly at the
    budget, mid-derivation, if a truncated attempt still sometimes scores. The
    linear decay is the least bad of the three, and it is still a term that
    touches length, which means it is a term the policy will optimize.
    """
    n = len(completion) if unit == "chars" else len(completion.split())
    if n <= budget:
        return 1.0
    if n >= 2 * budget:
        return 0.0
    return 1.0 - (n - budget) / budget


def gated(
    format_fn: RewardFn,
    correctness_fn: RewardFn,
    *,
    format_credit: float = 0.1,
    threshold: float = 1.0,
) -> RewardFn:
    """Score correctness only when the format holds; pay a crumb for format.

    The resulting reward is the shape in the chapter's worked example: 0.0 for
    an unparseable completion, ``format_credit`` for one that is well-formed
    and wrong, and the correctness score for one that is right. Sized so a
    formatted wrong answer scores clearly below an unformatted right one that
    the extractor can still find.
    """
    # A quarter is the ceiling rather than a style preference. Formatting is
    # learnable in a few dozen steps and correctness is not, so once the crumb
    # approaches the correctness reward the group's variance is dominated by
    # format variation, the advantage signal on correctness is squeezed, and
    # the run produces beautifully tagged empty reasoning.
    if not 0.0 < format_credit <= 0.25:
        raise ValueError(
            f"format_credit={format_credit} is a crumb, not a meal: keep it in "
            "(0, 0.25]"
        )

    def reward(completion: str, reference: str) -> float:
        if format_fn(completion, reference) < threshold:
            return 0.0
        score = correctness_fn(completion, reference)
        return max(score, format_credit)

    reward.__name__ = f"gated_{format_fn.__name__}_{correctness_fn.__name__}"
    reward.__doc__ = (
        f"Gate: {format_fn.__name__} must reach {threshold}, then "
        f"{correctness_fn.__name__} scores, with a floor of {format_credit}."
    )
    return reward


def weighted_sum(terms: Sequence[tuple[RewardFn, float]]) -> RewardFn:
    """A weighted sum, provided so the comparison in the tests can be run.

    Kept deliberately available and deliberately not the default. If you reach
    for this, write down the exchange rate you chose between the terms and the
    argument for it, because that is the thing you are being asked for and
    cannot usually supply.
    """

    def reward(completion: str, reference: str) -> float:
        return sum(w * fn(completion, reference) for fn, w in terms)

    reward.__name__ = "weighted_sum"
    return reward
