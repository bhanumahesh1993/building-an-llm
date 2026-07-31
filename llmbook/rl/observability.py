"""Three telemetry domains, joined on one key.

Chapter 32 (Reinforcement Learning at Scale), the observability section.

Every previous chapter's debugging story fit in one telemetry domain.
Chapter 17's failure catalogue lives in training metrics. Chapter 36's serving
problems live in service dashboards. RL is the first workload where a single
failure is invisible in any one domain and obvious in the join.

The three domains are **training-side metrics** (loss, gradient norm, KL
against the reference, entropy, clip fraction, advantage statistics), **RL
state traces** (per-trajectory policy version, completion length, reward,
whether the group was filtered, whether the rollout was partial and resumed),
and **service dashboards** from the rollout fleet and the reward service
(queue depth, tokens per second, KV-cache occupancy, sandbox latency and error
rate).

**The shared key is the point.** Make it the policy version, and record it on
every trajectory, every metric sample, and every service event. This module
refuses to accept a sample without one, because a telemetry row you cannot
join is a row you will read once, during an incident, and discard.

Emit one ``StepRecord`` per step and most of this chapter's failures become
visible as a single ratio or trend:

* ``gen_seconds / (gen + train + sync)`` is the governing fact, measured on
  your hardware. If it is not above 0.9, either you have done something
  interesting or your instrumentation is wrong.
* ``mean_staleness`` climbing across the run means the trainer is outrunning
  the rollout fleet.
* ``mean_logprob_delta`` stepping up on a specific date means someone changed
  an engine default.
* ``groups_filtered`` climbing toward the batch size means the task has been
  solved and you are burning generation budget on zero-gradient samples.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

GEN_SHARE_FLOOR = 0.9


@dataclass(frozen=True)
class StepRecord:
    """One row joining all three telemetry domains."""

    policy_version: int
    gen_seconds: float  # rollout fleet wall clock
    train_seconds: float  # optimizer step wall clock
    sync_seconds: float  # weight synchronization
    mean_staleness: float  # versions behind, averaged over batch
    mean_logprob_delta: float  # train vs rollout engine, per token
    groups_filtered: int  # zero-variance groups dropped

    # -- fields beyond the printed core, all optional ---------------------
    reward_seconds: float = 0.0
    mean_reward: float = 0.0
    mean_completion_len: float = 0.0
    sampled_completion_len: float = 0.0
    partial_suspended: int = 0
    partial_resumed: int = 0
    sync_bytes: int = 0
    extra: Mapping[str, float] = field(default_factory=dict)

    @property
    def step_seconds(self) -> float:
        return (
            self.gen_seconds
            + self.train_seconds
            + self.sync_seconds
            + self.reward_seconds
        )

    @property
    def gen_share(self) -> float:
        """The governing fact, measured. Chapter 32's whole argument in one float."""
        total = self.step_seconds
        return self.gen_seconds / total if total else 0.0

    @property
    def length_bias(self) -> float:
        """Trained-batch mean length minus full-sample mean length.

        A gap means the oversampling filter is selecting on difficulty, and
        the reward curve is about to improve for a reason you did not intend.
        """
        return self.mean_completion_len - self.sampled_completion_len

    def warnings(self) -> list[str]:
        """Everything this row says is wrong, in the chapter's own terms."""
        out: list[str] = []
        if self.gen_share < GEN_SHARE_FLOOR:
            out.append(
                f"generation share is {self.gen_share:.2%}, below "
                f"{GEN_SHARE_FLOOR:.0%}: either the workload is unusual or "
                "the instrumentation is wrong. Find out which before tuning."
            )
        if self.mean_staleness > 1.0:
            out.append(
                f"mean staleness {self.mean_staleness:.2f} versions: the "
                "trainer is outrunning the rollout fleet"
            )
        if abs(self.length_bias) > 0.1 * max(self.sampled_completion_len, 1.0):
            out.append(
                "trained-batch mean length differs from the sampled set by "
                f"{self.length_bias:+.1f} tokens: the filter is selecting on "
                "difficulty"
            )
        return out

    def as_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


class Observer:
    """Times phases against one clock and emits a joined row per step.

    ``phase`` is a context manager rather than a decorator because the phases
    of an RL step are not functions — generation is a fleet call, the sync is
    a fleet operation, and the boundaries are where you say they are. Timing
    them against the same ``perf_counter`` is what makes the shares comparable
    at all.
    """

    def __init__(self, policy_version: int = 0) -> None:
        self.policy_version = policy_version
        self.phases: dict[str, float] = {}
        self.rows: list[StepRecord] = []
        self._trajectories: list[dict[str, float]] = []
        self._service: list[dict[str, float]] = []

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time one phase of the step, accumulating if it is entered twice."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self.phases[name] = self.phases.get(name, 0.0) + (
                time.perf_counter() - started
            )

    def record_trajectory(
        self,
        *,
        policy_version: int,
        completion_len: int,
        reward: float,
        filtered: bool = False,
        resumed: bool = False,
        staleness: float = 0.0,
    ) -> None:
        """One RL state trace. The policy version is not optional."""
        self._trajectories.append(
            {
                "policy_version": float(policy_version),
                "completion_len": float(completion_len),
                "reward": float(reward),
                "filtered": float(filtered),
                "resumed": float(resumed),
                "staleness": float(staleness),
            }
        )

    def record_service(self, **metrics: float) -> None:
        """One service-dashboard sample, stamped with the current version."""
        row = {k: float(v) for k, v in metrics.items()}
        row["policy_version"] = float(self.policy_version)
        self._service.append(row)

    def finish(
        self,
        stats: Mapping[str, float] | None = None,
        *,
        sampled_completion_len: float = 0.0,
        sync_bytes: int = 0,
        partial_suspended: int = 0,
        partial_resumed: int = 0,
    ) -> StepRecord:
        """Close the step, emit the joined row, and reset the phase timers."""
        stats = dict(stats or {})
        trained = [t for t in self._trajectories if not t["filtered"]]
        lengths = [t["completion_len"] for t in trained]
        rewards = [t["reward"] for t in trained]
        stale = [t["staleness"] for t in trained]
        record = StepRecord(
            policy_version=self.policy_version,
            gen_seconds=self.phases.get("gen", 0.0),
            train_seconds=self.phases.get("train", 0.0),
            sync_seconds=self.phases.get("sync", 0.0),
            reward_seconds=self.phases.get("reward", 0.0),
            mean_staleness=_mean(stale),
            mean_logprob_delta=float(stats.get("logprob_delta_mean", 0.0)),
            groups_filtered=int(sum(t["filtered"] for t in self._trajectories)),
            mean_reward=_mean(rewards),
            mean_completion_len=_mean(lengths),
            sampled_completion_len=sampled_completion_len
            or _mean([t["completion_len"] for t in self._trajectories]),
            partial_suspended=partial_suspended,
            partial_resumed=partial_resumed,
            sync_bytes=sync_bytes,
            extra={k: float(v) for k, v in stats.items()},
        )
        self.rows.append(record)
        self.phases.clear()
        self._trajectories.clear()
        self._service.clear()
        return record

    # -- reporting ---------------------------------------------------------

    def phase_table(self, last: int = 50) -> str:
        """The per-phase breakdown for the last N steps, as printable text.

        Chapter 32's debugging checklist starts here: print this, confirm
        generation is above 90%, and find out why before changing anything
        else if it is not.
        """
        rows = self.rows[-last:]
        if not rows:
            return "no steps recorded"
        head = (
            f"{'ver':>5} {'gen':>8} {'reward':>8} {'train':>8} "
            f"{'sync':>8} {'gen%':>7}"
        )
        lines = [head, "-" * len(head)]
        for r in rows:
            lines.append(
                f"{r.policy_version:>5} {r.gen_seconds:>8.3f} "
                f"{r.reward_seconds:>8.3f} {r.train_seconds:>8.3f} "
                f"{r.sync_seconds:>8.3f} {r.gen_share:>6.1%}"
            )
        share = _mean([r.gen_share for r in rows])
        lines.append("-" * len(head))
        lines.append(f"mean generation share over {len(rows)} steps: {share:.1%}")
        return "\n".join(lines)

    def write_jsonl(self, path: str | Path) -> Path:
        """One JSON row per step, which is what a dashboard should ingest."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for row in self.rows:
                fh.write(row.as_json() + "\n")
        return out


@dataclass
class JoinedTimeline:
    """The three domains in one table, keyed on policy version.

    A failure that is invisible in any one domain becomes obvious here. The
    canonical example from the chapter: metrics look healthy, reward is flat,
    and the join shows trajectories arriving one or more versions behind in a
    design you believed was synchronous — which means a worker is out of
    rotation and nothing in the training metrics was ever going to say so.
    """

    training: list[dict[str, float]] = field(default_factory=list)
    rl_state: list[dict[str, float]] = field(default_factory=list)
    service: list[dict[str, float]] = field(default_factory=list)

    def add(self, domain: str, sample: Mapping[str, float]) -> None:
        if "policy_version" not in sample:
            raise ValueError(
                "every telemetry sample needs a policy_version; a row you "
                "cannot join is a row you will read once and discard"
            )
        table = {
            "training": self.training,
            "rl_state": self.rl_state,
            "service": self.service,
        }
        if domain not in table:
            raise ValueError(f"unknown telemetry domain {domain!r}")
        table[domain].append({k: float(v) for k, v in sample.items()})

    def join(self) -> list[dict[str, float]]:
        """One row per policy version, with each domain's means merged in."""
        versions = sorted(
            {
                int(s["policy_version"])
                for group in (self.training, self.rl_state, self.service)
                for s in group
            }
        )
        out: list[dict[str, float]] = []
        for version in versions:
            row: dict[str, float] = {"policy_version": float(version)}
            for prefix, group in (
                ("train", self.training),
                ("rl", self.rl_state),
                ("svc", self.service),
            ):
                subset = [s for s in group if int(s["policy_version"]) == version]
                for key in sorted({k for s in subset for k in s}):
                    if key == "policy_version":
                        continue
                    row[f"{prefix}.{key}"] = _mean([s[key] for s in subset if key in s])
            out.append(row)
        return out


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


@runtime_checkable
class Policy(Protocol):
    """The four collaborators one colocated step touches, and nothing else.

    Structural rather than nominal on purpose: ``scripts/run_rl_scale.py``
    passes a real GRPO trainer with a vLLM rollout worker, and the tests pass
    a stub with the same four attributes. Neither has to inherit anything.
    """

    rollout: object
    reward: object
    trainer: object


def rl_step(policy: Policy, prompts: list[str], obs: Observer) -> StepRecord:
    """One colocated GRPO step, instrumented by phase."""
    with obs.phase("gen"):
        traj = policy.rollout.generate(prompts, group_size=8)
    with obs.phase("reward"):
        traj.rewards = policy.reward.score_batch(traj)
    with obs.phase("train"):
        stats = policy.trainer.grpo_update(traj)
    with obs.phase("sync"):
        policy.rollout.load_weights(policy.trainer.state_dict())
    return obs.finish(stats)


def profile_steps(cfg: Mapping[str, float], n_steps: int = 5) -> str:
    """CLI adapter for ``run_rl_scale.py --profile``.

    The per-phase breakdown for the last ``n_steps`` steps, which is where
    Chapter 32's debugging checklist starts and where its first common mistake
    is avoided.
    """
    from llmbook.rl.entry import profile_steps as _impl

    return _impl(cfg, n_steps=n_steps)
