"""The disaggregated asynchronous RL loop, and the staleness it introduces.

Chapter 32 (Reinforcement Learning at Scale), the architectural fork.

Colocated, synchronous is the default and the right starting point: every
sample in the batch comes from exactly the policy your gradient estimator
assumes, weight synchronization is a memory operation, and there is no queue
to reason about. Its cost is the tail — the whole batch waits for the slowest
completion, and during that wait both engines are effectively idle.

Disaggregated gives inference and training distinct resource pools. You size
them independently, you can run rollout on cheaper accelerators because it is
memory-bandwidth-bound and does not need the trainer's interconnect, and the
trajectory queue tolerates latency in a way an all-reduce never will.

The price is paid in two currencies. Weight-synchronization latency becomes a
network-scale problem (``weight_sync.py``), and **staleness** enters: while
the trainer is updating, the rollout fleet is still generating from the
previous policy, so trajectories arriving at the trainer were produced by a
policy one or more updates behind. Your on-policy algorithm is now running on
off-policy data, and if you do not account for that, the gradient estimator is
wrong in a way that does not announce itself.

So this module makes staleness a first-class, measured, *bounded* quantity.
``TrajectoryQueue`` refuses trajectories beyond ``max_staleness`` rather than
silently training on them, and every trajectory carries the policy version
that produced it. The correction itself is in ``mismatch.py``.

State the trade in one line and you will make the decision correctly most of
the time: colocation maximizes simplicity and GPU sharing; disaggregation
maximizes utilization and flexibility, at the cost of weight-sync latency and
staleness you must then manage. Start colocated. Move when you have measured a
tail that justifies it, because the debugging surface roughly doubles.

Sources:
    "StreamRL: Scalable, Heterogeneous and Elastic RL for LLMs with
    Disaggregated Stream Generation" — arXiv:2504.15930. Reports up to 2.66x
    over the authors' own baseline; an attributed claim, not a fact to expect.
    Tianyuan Wu et al., "Weave: Efficient Co-Scheduling for Disaggregated RL
    Post-Training" — USENIX OSDI '26. Co-scheduling across the disaggregated
    boundary.
    "RollArt: Disaggregated Multi-Task Agentic RL" — arXiv:2512.22560. Recent
    and single-source; cited for the observation that agentic tasks have
    genuinely different resource profiles.
    "APRIL: Active Partial Rollouts in RL" — arXiv:2509.18521.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from llmbook.rl.observability import Observer, StepRecord
from llmbook.rl.partial import PartialRollout, PartialRolloutCache
from llmbook.rl.rollout import Completion, RolloutWorker, SamplingParams


@dataclass
class Trajectory:
    """One completed rollout on its way to the trainer.

    ``policy_version`` is the version that produced it, not the version that
    will consume it. The difference between the two is the staleness, and
    keeping both makes it a subtraction rather than an assumption.
    """

    prompt_ids: list[int]
    token_ids: list[int]
    logprobs: list[float]
    policy_versions: list[int]
    reward: float = 0.0
    worker_id: str = ""
    rollout_id: str = ""
    enqueued_at: float = 0.0

    @property
    def policy_version(self) -> int:
        """The *oldest* version in the sequence, which is the honest one.

        A resumed partial rollout straddles an update, so it has no single
        version. Reporting the newest would understate the staleness of
        exactly the trajectories whose staleness matters most.
        """
        return min(self.policy_versions) if self.policy_versions else 0

    def staleness(self, current_version: int) -> float:
        return float(current_version - self.policy_version)

    @classmethod
    def from_completion(
        cls, completion: Completion, *, worker_id: str = "", reward: float = 0.0
    ) -> Trajectory:
        return cls(
            prompt_ids=list(completion.prompt_ids),
            token_ids=list(completion.token_ids),
            logprobs=list(completion.logprobs),
            policy_versions=list(completion.policy_versions),
            reward=reward,
            worker_id=worker_id,
            rollout_id=completion.rollout_id,
            enqueued_at=time.time(),
        )


@dataclass
class QueueStats:
    """What the queue did, for the service half of the joined timeline."""

    enqueued: int = 0
    dequeued: int = 0
    dropped_stale: int = 0
    dropped_full: int = 0
    max_depth: int = 0
    staleness_sum: float = 0.0

    @property
    def mean_staleness(self) -> float:
        return self.staleness_sum / self.dequeued if self.dequeued else 0.0


class TrajectoryQueue:
    """A bounded queue between the rollout fleet and the trainer.

    Bounded on purpose, in two ways.

    **Depth.** An unbounded queue converts a rollout fleet that is faster than
    the trainer into unbounded memory growth, and then into an OOM in the
    trainer process rather than in the fleet that caused it. When the queue is
    full the producer blocks, which is backpressure and is the behaviour you
    want: it makes the imbalance visible as a fleet utilization drop rather
    than as a crash.

    **Staleness.** A trajectory more than ``max_staleness`` versions behind is
    dropped rather than trained on. That is a policy decision with a cost —
    you paid to generate it — and it is still better than the alternative,
    because there is no importance weight that rescues a sample from a policy
    six updates old without a variance explosion.
    """

    def __init__(self, maxsize: int = 1024, max_staleness: int = 2) -> None:
        self._q: queue.Queue[Trajectory] = queue.Queue(maxsize=maxsize)
        self.max_staleness = max_staleness
        self.stats = QueueStats()

    def __len__(self) -> int:
        return self._q.qsize()

    def put(self, trajectory: Trajectory, timeout: float | None = 1.0) -> bool:
        try:
            self._q.put(trajectory, timeout=timeout)
        except queue.Full:
            self.stats.dropped_full += 1
            return False
        self.stats.enqueued += 1
        self.stats.max_depth = max(self.stats.max_depth, self._q.qsize())
        return True

    def get_batch(
        self, n: int, current_version: int, timeout: float = 1.0
    ) -> list[Trajectory]:
        """Drain up to ``n`` trajectories, dropping those that are too stale."""
        out: list[Trajectory] = []
        deadline = time.perf_counter() + timeout
        while len(out) < n and time.perf_counter() < deadline:
            try:
                item = self._q.get(timeout=max(0.0, deadline - time.perf_counter()))
            except queue.Empty:
                break
            stale = item.staleness(current_version)
            if stale > self.max_staleness:
                self.stats.dropped_stale += 1
                continue
            self.stats.dequeued += 1
            self.stats.staleness_sum += stale
            out.append(item)
        return out


@dataclass
class AsyncConfig:
    """Knobs of the disaggregated loop, all of which you find by sweeping.

    ``sync_every`` is the one people try to reason about. Don't: syncing every
    step minimizes staleness and maximizes overhead, syncing every k steps
    does the reverse, and the right value is the one where measured staleness
    stops hurting your reward curve.
    """

    train_batch: int = 8
    group_size: int = 4
    max_tokens: int = 32
    token_budget: int | None = None
    sync_every: int = 1
    max_staleness: int = 2
    queue_size: int = 256
    steps: int = 4
    producer_threads: int = 2


class AsyncRLLoop:
    """Rollout producers and a trainer consumer, joined by a queue.

    Threads rather than processes or Ray actors, because the point of this
    implementation is that the *control flow* is testable on a laptop with no
    cluster: the producers keep generating while the consumer updates, the
    queue is what decouples them, and staleness is what the decoupling costs.
    A real deployment replaces the producers with Ray actors holding vLLM or
    SGLang engines and changes nothing else about the shape.

    Partial rollouts are integrated rather than bolted on: a producer that
    exhausts its token budget suspends the unfinished generations into the
    cache and resumes them on its next pass, so the tail is amortized across
    producer iterations exactly as it is across steps in the colocated loop.
    """

    def __init__(
        self,
        workers: Sequence[RolloutWorker],
        prompts: Sequence[Sequence[int]],
        score: Callable[[Completion], float],
        update: Callable[[Sequence[Trajectory]], Mapping[str, float]],
        state_dict_fn: Callable[[], Mapping[str, object]],
        config: AsyncConfig | None = None,
    ) -> None:
        self.workers = list(workers)
        self.prompts = [list(p) for p in prompts]
        self.score = score
        self.update = update
        self.state_dict_fn = state_dict_fn
        self.config = config or AsyncConfig()
        self.queue = TrajectoryQueue(
            maxsize=self.config.queue_size, max_staleness=self.config.max_staleness
        )
        self.cache = PartialRolloutCache()
        self.observer = Observer()
        self.policy_version = 0
        self._stop = threading.Event()
        self._sync_lock = threading.Lock()

    # -- producer side -----------------------------------------------------

    def _produce(self, worker: RolloutWorker) -> None:
        params = SamplingParams(
            n=self.config.group_size,
            max_tokens=self.config.max_tokens,
            seed=abs(hash(worker.worker_id)) % (2**31),
        )
        cursor = 0
        while not self._stop.is_set():
            with self._sync_lock:
                if not worker.in_rotation:
                    continue
                resume = self.cache.resume_all(limit=self.config.group_size)
                batch = [self.prompts[cursor % len(self.prompts)]]
                cursor += 1
                completions = worker.generate(
                    batch,
                    params,
                    token_budget=self.config.token_budget,
                    resume=resume or None,
                )
            for completion in completions:
                if not completion.finished:
                    partial = completion.to_partial()
                    partial.rollout_id = (
                        partial.rollout_id or f"{worker.worker_id}-{cursor}"
                    )
                    self.cache.suspend(partial)
                    continue
                trajectory = Trajectory.from_completion(
                    completion,
                    worker_id=worker.worker_id,
                    reward=self.score(completion),
                )
                self.queue.put(trajectory)

    # -- consumer side -----------------------------------------------------

    def run(self) -> list[StepRecord]:
        """Run ``config.steps`` trainer steps against a live rollout fleet."""
        threads = [
            threading.Thread(target=self._produce, args=(w,), daemon=True)
            for w in self.workers[: self.config.producer_threads]
        ]
        for t in threads:
            t.start()
        try:
            for step in range(self.config.steps):
                self._train_step(step)
        finally:
            self._stop.set()
            for t in threads:
                t.join(timeout=2.0)
        return self.observer.rows

    def _train_step(self, step: int) -> StepRecord:
        self.observer.policy_version = self.policy_version
        with self.observer.phase("gen"):
            batch = self.queue.get_batch(
                self.config.train_batch, self.policy_version, timeout=5.0
            )
        with self.observer.phase("train"):
            stats = dict(self.update(batch)) if batch else {}
        for trajectory in batch:
            self.observer.record_trajectory(
                policy_version=trajectory.policy_version,
                completion_len=len(trajectory.token_ids),
                reward=trajectory.reward,
                resumed=len(set(trajectory.policy_versions)) > 1,
                staleness=trajectory.staleness(self.policy_version),
            )
        with self.observer.phase("sync"):
            if (step + 1) % self.config.sync_every == 0:
                self._sync()
        self.observer.record_service(
            queue_depth=float(len(self.queue)),
            dropped_stale=float(self.queue.stats.dropped_stale),
            partial_held=float(len(self.cache)),
        )
        return self.observer.finish(
            stats,
            partial_suspended=self.cache.stats.suspended,
            partial_resumed=self.cache.stats.resumed,
        )

    def _sync(self) -> None:
        """Take every worker out of rotation, sync it, put it back.

        Under the same lock the producers hold while generating, so a worker
        cannot serve half a batch from old weights and half from new. That is
        the atomicity requirement from Chapter 32 stated as a lock rather than
        as a comment, because it is the kind of requirement that survives a
        refactor only if the code enforces it.
        """
        state = self.state_dict_fn()
        with self._sync_lock:
            self.policy_version += 1
            for worker in self.workers:
                worker.sync(state, self.policy_version)

    # -- reporting ---------------------------------------------------------

    def staleness_report(self) -> dict[str, float]:
        """Everything you need to decide whether the disaggregation paid off."""
        return {
            "mean_staleness": self.queue.stats.mean_staleness,
            "enqueued": float(self.queue.stats.enqueued),
            "dequeued": float(self.queue.stats.dequeued),
            "dropped_stale": float(self.queue.stats.dropped_stale),
            "dropped_full": float(self.queue.stats.dropped_full),
            "max_queue_depth": float(self.queue.stats.max_depth),
            "partial_suspended": float(self.cache.stats.suspended),
            "partial_resumed": float(self.cache.stats.resumed),
        }


@dataclass
class ColocatedLoop:
    """The synchronous baseline, for the comparison the chapter asks for.

    Same interface as ``AsyncRLLoop`` so a script can switch between them with
    a config flag, which is what makes exercise two — measure per-step wall
    clock with and without partial rollouts, holding everything else fixed —
    a change to one line rather than to a script.
    """

    worker: RolloutWorker
    prompts: Sequence[Sequence[int]]
    score: Callable[[Completion], float]
    update: Callable[[Sequence[Trajectory]], Mapping[str, float]]
    state_dict_fn: Callable[[], Mapping[str, object]]
    config: AsyncConfig = field(default_factory=AsyncConfig)
    observer: Observer = field(default_factory=Observer)
    cache: PartialRolloutCache = field(default_factory=PartialRolloutCache)
    policy_version: int = 0

    def step(self) -> StepRecord:
        params = SamplingParams(
            n=self.config.group_size, max_tokens=self.config.max_tokens
        )
        with self.observer.phase("gen"):
            resume: list[PartialRollout] = self.cache.resume_all()
            completions = self.worker.generate(
                self.prompts,
                params,
                token_budget=self.config.token_budget,
                resume=resume or None,
            )
        finished = [c for c in completions if c.finished]
        for c in completions:
            if not c.finished:
                partial = c.to_partial()
                partial.rollout_id = partial.rollout_id or f"c{len(self.cache)}"
                self.cache.suspend(partial)
        with self.observer.phase("reward"):
            trajectories = [
                Trajectory.from_completion(
                    c, worker_id=self.worker.worker_id, reward=self.score(c)
                )
                for c in finished
            ]
        with self.observer.phase("train"):
            stats = dict(self.update(trajectories)) if trajectories else {}
        with self.observer.phase("sync"):
            self.policy_version += 1
            self.worker.sync(self.state_dict_fn(), self.policy_version)
        for t in trajectories:
            self.observer.record_trajectory(
                policy_version=t.policy_version,
                completion_len=len(t.token_ids),
                reward=t.reward,
                resumed=len(set(t.policy_versions)) > 1,
                staleness=0.0,  # colocated: on-policy by construction
            )
        self.observer.policy_version = self.policy_version
        return self.observer.finish(
            stats,
            partial_suspended=self.cache.stats.suspended,
            partial_resumed=self.cache.stats.resumed,
        )


def run(cfg: Mapping[str, object], dry_run: bool = False) -> str:
    """CLI adapter for ``run_rl_scale.py --async``.

    See ``llmbook.rl.entry.run_async``; imported inside the function because
    that module imports this one.
    """
    from llmbook.rl.entry import run_async

    return run_async(cfg, dry_run=dry_run)
