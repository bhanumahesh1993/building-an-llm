"""A resumed generation must equal an uninterrupted one.

Chapter 32 (Reinforcement Learning at Scale), problem one.

Partial rollouts stop treating a rollout step as an atomic unit: when the
step's budget is exhausted, unfinished generations are cached rather than
discarded or waited on, and they resume at the next step. That is only a
correct optimization if suspending and resuming is invisible to the output,
which is what this file asserts, token for token.

The second property is the subtle one. A resumed sequence spans a policy
update, so its early tokens came from one policy and its later tokens from
another. Importance-sampling ratios must be computed per token against the
policy that actually produced *that* token, so a rollout carries one policy
version per generated token — four bytes each, and the thing that makes a
straddling sequence correctable rather than poison.

CPU, no GPU, no network.
"""

from __future__ import annotations

import pytest

from llmbook.rl.partial import (
    OversampleFilter,
    PartialRollout,
    PartialRolloutCache,
    per_token_ratio_versions,
)
from llmbook.rl.rollout import DeterministicBackend, SamplingParams

PROMPT = [5, 6, 7, 8]


def backend(**kw: object) -> DeterministicBackend:
    base: dict[str, object] = {"vocab_size": 32, "seed": 11, "stop_bias": 1.4}
    base.update(kw)
    return DeterministicBackend(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The property the chapter names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [1, 3, 7, 12])
def test_resumed_generation_equals_uninterrupted(budget: int) -> None:
    """Suspend at an arbitrary point and the continuation is unchanged."""
    engine = backend()
    params = SamplingParams(n=4, max_tokens=24, seed=3)

    whole = {c.rollout_id: c.token_ids for c in engine.generate([PROMPT], params)}

    first = engine.generate([PROMPT], params, token_budget=budget)
    suspended = [c.to_partial() for c in first if not c.finished]
    finished = {c.rollout_id: c.token_ids for c in first if c.finished}
    resumed = engine.generate([], params, resume=suspended)

    got = {**finished, **{c.rollout_id: c.token_ids for c in resumed}}
    assert got == whole


def test_resume_is_stable_across_repeated_suspension() -> None:
    """Suspending twice must not drift; the third call still matches."""
    engine = backend()
    params = SamplingParams(n=2, max_tokens=20, seed=9)
    whole = {c.rollout_id: c.token_ids for c in engine.generate([PROMPT], params)}

    partials = [c.to_partial() for c in engine.generate([PROMPT], params, token_budget=2)
                if not c.finished]
    for _ in range(3):
        step = engine.generate([], params, resume=partials, token_budget=3)
        partials = [c.to_partial() for c in step if not c.finished]
        done = {c.rollout_id: c.token_ids for c in step if c.finished}
        for rid, ids in done.items():
            assert ids == whole[rid]
    final = engine.generate([], params, resume=partials)
    for c in final:
        assert c.token_ids == whole[c.rollout_id]


def test_group_members_differ() -> None:
    """A GRPO group with no spread has no advantage; the sampler must vary.

    Not a partial-rollout property, and it belongs here anyway: an earlier
    ``DeterministicBackend`` keyed its sampler on the prefix alone, so every
    completion in a group was identical, every group had zero reward variance,
    and the filter below dropped the whole batch. That failure looked like an
    algorithm bug and was a sampler bug.
    """
    engine = backend()
    completions = engine.generate([PROMPT], SamplingParams(n=6, max_tokens=16, seed=1))
    assert len({tuple(c.token_ids) for c in completions}) > 1


# ---------------------------------------------------------------------------
# Per-token policy versions
# ---------------------------------------------------------------------------


def test_policy_versions_are_per_token() -> None:
    rollout = PartialRollout(
        prompt_ids=[1, 2], generated_ids=[3, 4], policy_versions=[7, 7]
    )
    assert per_token_ratio_versions(rollout) == [7, 7]
    assert not rollout.straddles_update

    rollout.extend([5, 6, 7], policy_version=8)
    assert per_token_ratio_versions(rollout) == [7, 7, 8, 8, 8]
    assert rollout.straddles_update
    assert rollout.versions_span == 1


def test_per_sequence_version_is_rejected_at_construction() -> None:
    """One version for a whole sequence is the bug this class prevents."""
    with pytest.raises(ValueError, match="one entry per generated token"):
        PartialRollout(prompt_ids=[1], generated_ids=[2, 3, 4], policy_versions=[7])


def test_resume_prompt_is_prompt_plus_generated() -> None:
    rollout = PartialRollout(
        prompt_ids=[1, 2], generated_ids=[3, 4], policy_versions=[0, 0]
    )
    assert rollout.resume_prompt() == [1, 2, 3, 4]
    assert rollout.prefix_hint() == (1, 2, 3, 4)


def test_a_real_resume_records_two_versions() -> None:
    """End to end: suspend at v0, sync to v1, resume, check the version vector."""
    # stop_bias=0 so the completion cannot terminate inside the budget; the
    # property under test is the version vector, not the stop distribution.
    engine = backend(stop_bias=-6.0)
    params = SamplingParams(n=1, max_tokens=12, seed=4)
    partial = next(
        c.to_partial()
        for c in engine.generate([PROMPT], params, token_budget=3)
        if not c.finished
    )
    n_before = partial.n_generated
    engine.policy_version = 1
    resumed = engine.generate([], params, resume=[partial])[0]
    versions = resumed.policy_versions
    assert versions[:n_before] == [0] * n_before
    assert set(versions[n_before:]) == {1}


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------


def rollout(rid: str, n: int = 4) -> PartialRollout:
    return PartialRollout(
        prompt_ids=[1, 2],
        generated_ids=list(range(n)),
        policy_versions=[0] * n,
        rollout_id=rid,
    )


def test_cache_round_trips() -> None:
    cache = PartialRolloutCache()
    cache.suspend(rollout("a"))
    cache.suspend(rollout("b"))
    assert len(cache) == 2
    assert cache.resume("a").rollout_id == "a"
    assert cache.resume("a") is None
    assert cache.stats.suspended == 2
    assert cache.stats.resumed == 1


def test_cache_evicts_oldest_first() -> None:
    cache = PartialRolloutCache(max_rollouts=2)
    for name in ("a", "b", "c"):
        cache.suspend(rollout(name))
    assert len(cache) == 2
    assert cache.evicted_ids == ["a"]
    assert cache.resume("a") is None


def test_cache_enforces_a_token_budget() -> None:
    """Unbounded suspension turns a time problem into an OOM several steps in."""
    cache = PartialRolloutCache(max_rollouts=100, max_tokens=20)
    for i in range(5):
        cache.suspend(rollout(f"r{i}", n=8))
    assert cache.tokens_held <= 20
    assert cache.stats.evicted > 0


def test_cache_refuses_a_finished_rollout() -> None:
    done = rollout("done")
    done.finished = True
    with pytest.raises(ValueError, match="finished rollout"):
        PartialRolloutCache().suspend(done)


def test_resume_all_is_oldest_first() -> None:
    cache = PartialRolloutCache()
    for name in ("a", "b", "c"):
        cache.suspend(rollout(name))
    assert [r.rollout_id for r in cache.resume_all(limit=2)] == ["a", "b"]


# ---------------------------------------------------------------------------
# Oversampling and the length bias it introduces
# ---------------------------------------------------------------------------


def test_zero_variance_groups_are_dropped() -> None:
    """A group whose completions all score the same carries no gradient."""
    groups = [
        [([1, 2], 1.0), ([3, 4], 1.0)],  # solved: zero advantage
        [([1], 0.0), ([2], 0.0)],  # failed: zero advantage
        [([1, 2, 3], 1.0), ([4], 0.0)],  # real signal
    ]
    flt = OversampleFilter(train_batch=8, oversample=12)
    kept = flt.select(groups)
    assert len(kept) == 1
    assert flt.groups_filtered == 2


def test_length_bias_is_reported() -> None:
    """Selecting the first groups to finish selects on difficulty."""
    short = [([1], 1.0), ([2], 0.0)]
    long = [(list(range(40)), 1.0), (list(range(40)), 0.0)]
    flt = OversampleFilter(train_batch=1, oversample=2)
    flt.select([short, long])
    report = flt.report()
    assert report["trained_mean_len"] == pytest.approx(1.0)
    assert report["sampled_mean_len"] > report["trained_mean_len"]
    assert report["length_bias"] < 0
