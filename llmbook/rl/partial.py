"""The partial-rollout cache: suspend at a step boundary, resume at the next.

Chapter 32 (Reinforcement Learning at Scale), problem one.

The tail is the first thing you measure and the first thing you try to fix.
Completion lengths in a reasoning workload are heavily skewed, the batch
cannot close until the last sequence stops, and concurrency — along with
hardware efficiency — decays to nearly nothing while you wait. Partial
rollouts stop treating a rollout step as an atomic unit: when the step's
budget is exhausted, unfinished generations are cached rather than discarded
or waited on, and they resume at the next step. The tail is amortized across
steps instead of paid inside one.

**The subtlety that catches everyone.** A resumed sequence spans a policy
update, so its early tokens came from policy pi_k and its later tokens from
pi_{k+1}. Importance-sampling ratios must therefore be computed per token
against the policy that actually produced *that* token, not against a single
policy per sequence. ``PartialRollout`` stores one policy version per
generated token for exactly this reason: four bytes per token, and it is what
lets the loss compute the correct ratio for a sequence that straddles an
update. Getting it wrong is one of the quieter ways to poison an RL run.

Sources:
    "APRIL: Active Partial Rollouts in Reinforcement Learning" —
    arXiv:2509.18521 (accessed July 2026). The formalization of the technique.
    Kimi Team, "Kimi K2" — arXiv:2507.20534 (accessed July 2026). Reports
    using partial rollouts alongside GLM-4.5.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field


@dataclass
class PartialRollout:
    """One generation suspended at a step boundary."""

    prompt_ids: list[int]
    generated_ids: list[int]
    policy_versions: list[int]  # one per generated token
    finished: bool = False

    def resume_prompt(self) -> list[int]:
        """Tokens the engine must re-ingest to continue."""
        return self.prompt_ids + self.generated_ids

    # -- everything below is bookkeeping the printed core does not need ----

    rollout_id: str = ""
    stop_reason: str = ""

    def __post_init__(self) -> None:
        if len(self.policy_versions) != len(self.generated_ids):
            raise ValueError(
                "policy_versions must carry one entry per generated token: "
                f"{len(self.policy_versions)} versions for "
                f"{len(self.generated_ids)} tokens. A per-sequence version is "
                "the bug this class exists to prevent."
            )

    @property
    def n_generated(self) -> int:
        return len(self.generated_ids)

    @property
    def n_tokens(self) -> int:
        """Prompt plus generated, which is what the cache budgets on."""
        return len(self.prompt_ids) + len(self.generated_ids)

    @property
    def straddles_update(self) -> bool:
        """True when the sequence was produced by more than one policy.

        A sequence with this property is inherently off-policy in a structured
        way. It is not a defect; it is the price of amortizing the tail, and
        the per-token versions are what make it correctable.
        """
        return len(set(self.policy_versions)) > 1

    @property
    def versions_span(self) -> int:
        """How many policy updates this sequence lived through."""
        if not self.policy_versions:
            return 0
        return max(self.policy_versions) - min(self.policy_versions)

    def extend(self, new_ids: Sequence[int], policy_version: int) -> None:
        """Append tokens produced by ``policy_version``.

        Every appended token records the version that produced it. Appending
        without a version, or with the sequence's original version, is the
        mistake this class is shaped to make impossible.
        """
        if self.finished:
            raise RuntimeError("cannot extend a finished rollout")
        self.generated_ids.extend(int(t) for t in new_ids)
        self.policy_versions.extend([int(policy_version)] * len(new_ids))

    def prefix_hint(self) -> tuple[int, ...]:
        """Token prefix an engine's prefix cache can reuse on resume.

        vLLM's automatic prefix caching and SGLang's RadixAttention both key
        on a token prefix, so handing back the exact ids the engine has
        already prefilled turns a resume into a cache hit instead of a full
        re-prefill of a sequence that may be thousands of tokens long. This is
        the whole reason a partial rollout is cheaper than restarting one.
        """
        return tuple(self.resume_prompt())

    def to_record(self) -> dict[str, object]:
        """A flat dict for the trajectory log, versions included."""
        return {
            "rollout_id": self.rollout_id,
            "n_prompt": len(self.prompt_ids),
            "n_generated": self.n_generated,
            "finished": self.finished,
            "stop_reason": self.stop_reason,
            "policy_versions": list(self.policy_versions),
            "straddles_update": self.straddles_update,
        }


@dataclass
class CacheStats:
    """What the partial cache did during a step, for the joined timeline."""

    suspended: int = 0
    resumed: int = 0
    evicted: int = 0
    tokens_held: int = 0
    tokens_reused: int = 0

    def merge(self, other: CacheStats) -> CacheStats:
        return CacheStats(
            suspended=self.suspended + other.suspended,
            resumed=self.resumed + other.resumed,
            evicted=self.evicted + other.evicted,
            tokens_held=other.tokens_held,
            tokens_reused=self.tokens_reused + other.tokens_reused,
        )


class PartialRolloutCache:
    """Holds suspended generations between rollout steps.

    Eviction matters more than it looks. Suspended rollouts are not free: each
    one holds a token prefix that the engine will want to prefill again, and
    on a real fleet it may also be pinning KV-cache blocks. An unbounded cache
    turns the long tail from a time problem into a memory problem, which is
    worse, because the memory problem surfaces as an OOM several steps in
    rather than as a slow step you can see.

    Two budgets, both enforced: a maximum number of suspended rollouts and a
    maximum number of held tokens. Eviction is least-recently-suspended, and
    an evicted rollout is *dropped*, not truncated into the training batch —
    a half-finished sequence scored as if it had stopped naturally teaches the
    model that stopping early is fine.
    """

    def __init__(
        self,
        max_rollouts: int = 1024,
        max_tokens: int = 4_000_000,
    ) -> None:
        self.max_rollouts = max_rollouts
        self.max_tokens = max_tokens
        self._items: OrderedDict[str, PartialRollout] = OrderedDict()
        self.stats = CacheStats()
        self.evicted_ids: list[str] = []

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, rollout_id: object) -> bool:
        return rollout_id in self._items

    def __iter__(self) -> Iterator[PartialRollout]:
        return iter(list(self._items.values()))

    @property
    def tokens_held(self) -> int:
        return sum(p.n_tokens for p in self._items.values())

    def suspend(self, rollout: PartialRollout) -> None:
        """Cache an unfinished generation for the next step."""
        if rollout.finished:
            raise ValueError("a finished rollout does not belong in the cache")
        if not rollout.rollout_id:
            raise ValueError("a suspended rollout needs a stable id")
        self._items[rollout.rollout_id] = rollout
        self._items.move_to_end(rollout.rollout_id)
        self.stats.suspended += 1
        self._evict_to_budget()
        self.stats.tokens_held = self.tokens_held

    def resume(self, rollout_id: str) -> PartialRollout | None:
        """Take a suspended generation out of the cache, if it is still there."""
        item = self._items.pop(rollout_id, None)
        if item is not None:
            self.stats.resumed += 1
            self.stats.tokens_reused += len(item.prefix_hint())
            self.stats.tokens_held = self.tokens_held
        return item

    def resume_all(self, limit: int | None = None) -> list[PartialRollout]:
        """Drain up to ``limit`` suspended rollouts, oldest first.

        Oldest first is deliberate. The rollouts that have been waiting
        longest are the ones whose per-token version list is about to span the
        widest range of policies, and the wider that span the higher the
        variance of their importance weights.
        """
        ids = list(self._items.keys())
        if limit is not None:
            ids = ids[:limit]
        return [r for r in (self.resume(i) for i in ids) if r is not None]

    def _evict_to_budget(self) -> None:
        while self._items and (
            len(self._items) > self.max_rollouts or self.tokens_held > self.max_tokens
        ):
            rollout_id, _ = self._items.popitem(last=False)
            self.evicted_ids.append(rollout_id)
            self.stats.evicted += 1


@dataclass
class OversampleFilter:
    """Oversample, then keep the first groups that finish and carry signal.

    Two ideas from Chapter 32 in one object. Generate more groups than the
    train batch needs and close the step on the first ``train_batch`` usable
    ones. And *usable* is load-bearing: in GRPO a group whose completions all
    receive the same reward contributes exactly zero advantage and therefore
    zero gradient, so a fully-solved or fully-failed group is dead weight and
    is dropped.

    The length-bias warning is enforced rather than described. ``report``
    returns the mean completion length of the trained batch alongside the mean
    of the full sampled set, because a filter that selects on completion time
    is selecting on difficulty, and the reward curve will improve for reasons
    you did not intend.
    """

    train_batch: int
    oversample: int
    min_reward_std: float = 1e-6
    trained_mean_len: float = field(default=0.0, init=False)
    sampled_mean_len: float = field(default=0.0, init=False)
    groups_filtered: int = field(default=0, init=False)

    def select(
        self, groups: Sequence[Sequence[tuple[list[int], float]]]
    ) -> list[Sequence[tuple[list[int], float]]]:
        """Keep the first ``train_batch`` groups with non-zero reward spread.

        Args:
            groups: Completion groups in completion order, each a sequence of
                ``(token_ids, reward)`` pairs.

        Returns:
            The kept groups, in the order they finished.
        """
        all_lens = [len(ids) for g in groups for ids, _ in g]
        self.sampled_mean_len = sum(all_lens) / len(all_lens) if all_lens else 0.0
        kept: list[Sequence[tuple[list[int], float]]] = []
        self.groups_filtered = 0
        for group in groups:
            if len(kept) >= self.train_batch:
                break
            if _spread([r for _, r in group]) <= self.min_reward_std:
                self.groups_filtered += 1  # zero advantage, zero gradient
                continue
            kept.append(group)
        kept_lens = [len(ids) for g in kept for ids, _ in g]
        self.trained_mean_len = sum(kept_lens) / len(kept_lens) if kept_lens else 0.0
        return kept

    def report(self) -> dict[str, float]:
        """Length-bias telemetry. Track it every step, not at the end."""
        gap = self.trained_mean_len - self.sampled_mean_len
        return {
            "trained_mean_len": self.trained_mean_len,
            "sampled_mean_len": self.sampled_mean_len,
            "length_bias": gap,
            "groups_filtered": float(self.groups_filtered),
        }


def _spread(values: Sequence[float]) -> float:
    """Population standard deviation, without pulling in numpy for four items."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return var**0.5


def per_token_ratio_versions(rollout: PartialRollout) -> list[int]:
    """The version vector the loss must index its old-logprobs by.

    Written out as a named function because the alternative — reaching for
    ``rollout.policy_versions[0]`` because it is usually right — is the exact
    bug Chapter 32 warns about, and it is invisible until a run trained with
    partial rollouts diverges and one trained without it does not.
    """
    return list(rollout.policy_versions)
