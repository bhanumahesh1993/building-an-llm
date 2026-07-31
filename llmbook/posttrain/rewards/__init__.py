"""Verifiable reward functions, and the registry that versions them.

Chapter 31 (Reinforcement Learning for Reasoning).

A reward function is a specification of what you want, written as a program,
handed to an optimizer that will run it several million times and has no
interest whatsoever in your intent. It is therefore code with a semantics that
determines your model's behaviour, and it gets what code gets: unit tests,
adversarial fixtures, a version hash in the run record, and a review before it
changes. A reward function edited mid-run without a version bump makes every
earlier step of the run uninterpretable, which is what :func:`reward_digest`
exists to prevent.

The registry is the indirection that lets a config name a reward. One module
per checker: :mod:`~llmbook.posttrain.rewards.math_answer` for extraction and
numeric comparison, :mod:`~llmbook.posttrain.rewards.code_exec` for sandboxed
execution, :mod:`~llmbook.posttrain.rewards.format` for structure and for the
gate that keeps structure from taking over.

One reward is deliberately included that measures nothing:
``random``. It is the randomized-reward control from the chapter's
spurious-rewards section — take your setup, swap the reward for one that
assigns random scores from the same distribution, run the same number of steps,
and evaluate both on the held-out set. If the control moves the number
materially, your reward is not what is producing your gain. Almost nobody runs
it; it is the single most informative ablation in Chapter 31.
"""

from __future__ import annotations

import hashlib
import inspect
import random as _random
from collections.abc import Callable

from llmbook.posttrain.rewards.code_exec import (
    DEFAULT_TIMEOUT,
    SandboxResult,
    clear_cache,
    code_reward,
    extract_code,
    run_tests,
)
from llmbook.posttrain.rewards.format import (
    THINK_ANSWER_RE,
    gated,
    json_reward,
    length_budget_reward,
    tag_balance_reward,
    think_answer_reward,
    weighted_sum,
)
from llmbook.posttrain.rewards.math_answer import (
    ANSWER_RE,
    GSM8K_RE,
    answers_match,
    boxed_reward,
    extract_answer,
    extract_answer_tag,
    extract_boxed,
    extract_gsm8k,
    gsm8k_reward,
    math_reward,
    normalize_number,
)

RewardFn = Callable[[str, str], float]

REWARDS: dict[str, RewardFn] = {}


def register(
    name: str, fn: RewardFn | None = None
) -> RewardFn | Callable[..., RewardFn]:
    """Register a reward under a name a config can use.

    Usable as a decorator or as a call. Re-registering the same name raises,
    because two rewards under one name in a config sweep is a run you cannot
    interpret afterwards.
    """

    def _register(f: RewardFn) -> RewardFn:
        if name in REWARDS:
            raise ValueError(f"reward {name!r} is already registered")
        REWARDS[name] = f
        return f

    return _register if fn is None else _register(fn)


def get_reward(name: str) -> RewardFn:
    if name not in REWARDS:
        raise KeyError(f"unknown reward {name!r}; have {sorted(REWARDS)}")
    return REWARDS[name]


def list_rewards() -> list[str]:
    return sorted(REWARDS)


def reward_digest(fn: RewardFn) -> str:
    """Stable hash of a reward function's source, for the run record.

    Hashing the source rather than the name is the point: renaming a reward
    does not change behaviour and editing one silently does. Falls back to the
    qualified name for a closure whose source cannot be recovered, which
    :func:`~llmbook.posttrain.rewards.format.gated` produces — hash its
    components instead when that matters.
    """
    try:
        body = inspect.getsource(fn)
    except (OSError, TypeError):
        body = f"{fn.__module__}.{getattr(fn, '__qualname__', fn)}"
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def random_reward(completion: str, reference: str, *, seed: int | None = None) -> float:
    """Scores nothing. The control experiment from the chapter, made runnable.

    Deterministic in the completion so it is idempotent like every other reward
    here, which matters: a control that is noisy between evaluations of the
    same string is not measuring the same thing your real reward is.
    """
    h = hashlib.sha256(f"{seed}\0{completion}".encode()).digest()
    return _random.Random(h).choice([0.0, 0.1, 1.0])


register("math", math_reward)
register("math_boxed", boxed_reward)
register("gsm8k", gsm8k_reward)
register("format_think_answer", think_answer_reward)
register("format_tag_balance", tag_balance_reward)
register("format_json", json_reward)
register("random", random_reward)

__all__ = [
    "ANSWER_RE",
    "DEFAULT_TIMEOUT",
    "GSM8K_RE",
    "REWARDS",
    "THINK_ANSWER_RE",
    "RewardFn",
    "SandboxResult",
    "answers_match",
    "boxed_reward",
    "clear_cache",
    "code_reward",
    "extract_answer",
    "extract_answer_tag",
    "extract_boxed",
    "extract_code",
    "extract_gsm8k",
    "gated",
    "get_reward",
    "gsm8k_reward",
    "json_reward",
    "length_budget_reward",
    "list_rewards",
    "math_reward",
    "normalize_number",
    "random_reward",
    "register",
    "reward_digest",
    "run_tests",
    "tag_balance_reward",
    "think_answer_reward",
    "weighted_sum",
]
