"""Weighted routing and a gated canary rollout with automatic rollback.

Chapter 36 (Production LLM Serving), the fleet section.

A new checkpoint is not a new binary. Its failure modes are statistical, they
appear at the tail, and some of them are invisible in operational metrics. So
the rollout is staged and gated, and both the stages and the gates are written
down before it starts: shadow, then 1%, 5%, 25%, 50%, 100%, with a bake period
at each.

The gates come in two classes with very different speeds. **Operational**
gates — error rate, TTFT, ITL, preemption rate, KV utilization — move within
minutes and are checked at every stage including the 1% one. They catch the
common failures, which are boring: the new checkpoint has a longer context
limit and a bigger cache so the same batch no longer fits; the tokenizer
changed and prompts are longer; the chat template changed and the model no
longer emits a stop token, so every response runs to ``max_tokens``.
**Quality** gates — win rate, task accuracy, refusal rate — are slow, need
real volume to reach significance, and are therefore checked only from 25%
upward. A 1% canary has told you nothing about quality.

The rollback rule is mechanical: *N consecutive evaluation windows in breach
of a named threshold returns traffic to zero.* One window is noise. Requiring
two costs one window of exposure and removes most false rollbacks. A human in
the loop here is a human who is asleep at 3 a.m., which is when the rollout
will breach.

One trap this module cannot fix and the caller must not fall into: **the
prefix cache makes the arms unequal**. The arm receiving 5% of traffic has a
colder cache than the arm receiving 95%, so its TTFT looks worse for a reason
that has nothing to do with the model. Warm both arms, or compare latency only
at equal shares, and never conclude a latency regression from a low-traffic
canary.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

# The staircase Chapter 36 prescribes. Zero is shadow: the candidate receives
# a copy of production traffic and its responses are discarded and compared
# offline, so it is exposed to zero real users.
DEFAULT_STAGES: tuple[float, ...] = (0.0, 0.01, 0.05, 0.25, 0.5, 1.0)

# Below this share, quality metrics cannot reach significance on any realistic
# traffic volume, so gating on them is theatre.
QUALITY_GATE_MIN_SHARE = 0.25


class RolloutState(StrEnum):
    SHADOW = "shadow"
    RAMPING = "ramping"
    BAKING = "baking"
    COMPLETE = "complete"
    ROLLED_BACK = "rolled_back"


class GateKind(StrEnum):
    OPERATIONAL = "operational"
    QUALITY = "quality"


@dataclass(frozen=True)
class Gate:
    """One named threshold on one named metric.

    Attributes:
        metric: The metric's name in the observation mapping.
        threshold: The value that must not be crossed.
        higher_is_worse: ``True`` for latency and error rate, ``False`` for
            win rate and accuracy.
        kind: Operational gates are checked at every stage; quality gates only
            from ``QUALITY_GATE_MIN_SHARE`` upward.
        windows: Consecutive breaching windows required to fire. One is noise.
    """

    metric: str
    threshold: float
    higher_is_worse: bool = True
    kind: GateKind = GateKind.OPERATIONAL
    windows: int = 2

    def breached(self, value: float) -> bool:
        return value > self.threshold if self.higher_is_worse else (
            value < self.threshold
        )

    def applies_at(self, share: float) -> bool:
        if self.kind is GateKind.QUALITY:
            return share >= QUALITY_GATE_MIN_SHARE
        return True


@dataclass(frozen=True)
class RegistryEntry:
    """The deployable unit. A rollout is a pointer change between two of these.

    Nothing should be deployed by pointing at a filesystem path or a Hub
    revision in a config file, because a deployment defined that way cannot be
    reproduced, audited, or reliably rolled back. Three things follow from
    making the entry the unit: a rollback is the same pointer change in
    reverse and takes seconds, a canary is reproducible because the exact pair
    being compared is recorded, and the release gate can be a real gate —
    an entry missing its evaluation report or its license does not deploy,
    which is a policy CI can enforce instead of a review meeting.

    Chapter 51 builds this artefact properly; most of these fields are also
    what a model card publishes.
    """

    name: str
    checkpoint_digest: str
    tokenizer: str
    chat_template: str
    engine: str
    engine_version: str
    precision: str
    context_length: int
    hardware: str
    eval_report_id: str | None = None
    license: str | None = None

    def deployable(self) -> tuple[bool, list[str]]:
        missing = [
            field_name
            for field_name in ("eval_report_id", "license")
            if not getattr(self, field_name)
        ]
        return (not missing), missing

    def diff(self, other: RegistryEntry) -> dict[str, tuple[Any, Any]]:
        """Fields that differ. A canary should show exactly one intended one."""
        return {
            k: (v, getattr(other, k))
            for k, v in self.__dict__.items()
            if getattr(other, k) != v
        }


class WeightedRouter:
    """Split traffic by weight, with session affinity.

    Routing has three inputs in priority order: residency constraints, which
    are absolute; health and capacity, so traffic drains from a region whose
    queue is growing; and latency, which decides the rest. This class is the
    last of those, plus the affinity that makes multi-turn conversations
    affordable.

    Affinity is not a nicety. Without it every turn re-prefills the whole
    history somewhere new, and prefill cost grows quadratically in the number
    of turns for no reason at all. The hash is of the session id, so the same
    conversation lands on the same variant across turns and across process
    restarts — a random draw per request would also be correct in expectation
    and would send alternating turns of one conversation to two different
    models, producing incoherent conversations and contaminating both arms.
    """

    def __init__(self, weights: Mapping[str, float]) -> None:
        self.set_weights(weights)

    def set_weights(self, weights: Mapping[str, float]) -> None:
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("routing weights must sum to something positive")
        self.weights = {k: v / total for k, v in weights.items()}

    def route(self, session_id: str) -> str:
        """Deterministic assignment of a session to a variant."""
        digest = hashlib.sha256(session_id.encode()).digest()
        # 53 bits is what a float64 mantissa holds exactly, so the ratio below
        # is uniform on [0, 1) without rounding artefacts at the seams.
        draw = int.from_bytes(digest[:7], "big") / float(1 << 56)
        acc = 0.0
        for name, weight in self.weights.items():
            acc += weight
            if draw < acc:
                return name
        return next(reversed(self.weights))

    def measured_shares(self, sessions: Sequence[str]) -> dict[str, float]:
        """What the split actually was. Assert on this, not on the weights."""
        counts: dict[str, int] = dict.fromkeys(self.weights, 0)
        for session in sessions:
            counts[self.route(session)] += 1
        n = max(len(sessions), 1)
        return {k: v / n for k, v in counts.items()}


@dataclass
class RolloutEvent:
    """One control-loop decision, for the rollout's own audit trail."""

    window: int
    share: float
    state: RolloutState
    action: str
    reason: str = ""
    exposure_requests: int = 0


class RolloutController:
    """Weighted rollout with staged ramp, bake periods, and auto-rollback.

    Args:
        incumbent: The entry currently serving.
        candidate: The entry being rolled out.
        gates: Thresholds that end the rollout when breached.
        stages: Traffic shares to step through.
        bake_windows: Windows to hold at each stage before advancing.
        router: The router whose weights this controller drives.
    """

    def __init__(
        self,
        incumbent: RegistryEntry,
        candidate: RegistryEntry,
        gates: Sequence[Gate],
        *,
        stages: Sequence[float] = DEFAULT_STAGES,
        bake_windows: int = 2,
        router: WeightedRouter | None = None,
    ) -> None:
        ok, missing = candidate.deployable()
        if not ok:
            raise ValueError(
                f"candidate {candidate.name!r} is not deployable: missing "
                f"{', '.join(missing)}"
            )
        self.incumbent = incumbent
        self.candidate = candidate
        self.gates = list(gates)
        self.stages = list(stages)
        self.bake_windows = bake_windows
        self.router = router or WeightedRouter({incumbent.name: 1.0})
        self.stage_idx = 0
        self.window = 0
        self.windows_at_stage = 0
        self.state = RolloutState.SHADOW
        self.breaches: dict[str, int] = dict.fromkeys(
            (g.metric for g in self.gates), 0
        )
        self.exposure_requests = 0
        self.events: list[RolloutEvent] = []
        self._apply_share()

    # ---------------------------------------------------------------- state

    @property
    def share(self) -> float:
        return self.stages[self.stage_idx]

    def _apply_share(self) -> None:
        share = self.share
        self.router.set_weights(
            {
                self.incumbent.name: max(1.0 - share, 0.0) or 1e-12,
                self.candidate.name: max(share, 0.0) or 1e-12,
            }
        )

    def _record(self, action: str, reason: str = "") -> RolloutEvent:
        event = RolloutEvent(
            window=self.window,
            share=self.share,
            state=self.state,
            action=action,
            reason=reason,
            exposure_requests=self.exposure_requests,
        )
        self.events.append(event)
        return event

    # ------------------------------------------------------------ the loop

    def observe(
        self, metrics: Mapping[str, float], requests_in_window: int = 0
    ) -> RolloutEvent:
        """One control-loop iteration. Returns what it decided and why.

        ``requests_in_window`` accumulates the exposure between a breach and
        the rollback, which is the number Chapter 36's exercise asks you to
        report and the only honest measure of what a slow gate costs.
        """
        self.window += 1
        if self.state in (RolloutState.COMPLETE, RolloutState.ROLLED_BACK):
            return self._record("noop", "rollout already finished")

        self.exposure_requests += int(requests_in_window * self.share)

        fired = self._check_gates(metrics)
        if fired is not None:
            return self.rollback(fired)

        self.windows_at_stage += 1
        if self.windows_at_stage < self.bake_windows:
            self.state = RolloutState.BAKING
            return self._record("bake", f"window {self.windows_at_stage}")
        return self._advance()

    def _check_gates(self, metrics: Mapping[str, float]) -> str | None:
        for gate in self.gates:
            if not gate.applies_at(self.share):
                continue
            value = metrics.get(gate.metric)
            if value is None:
                continue
            if gate.breached(value):
                self.breaches[gate.metric] += 1
                if self.breaches[gate.metric] >= gate.windows:
                    direction = "above" if gate.higher_is_worse else "below"
                    return (
                        f"{gate.metric}={value:g} {direction} threshold "
                        f"{gate.threshold:g} for {gate.windows} consecutive "
                        f"windows"
                    )
            else:
                # Consecutive, not cumulative. A single clean window resets
                # the counter, which is what makes "one window is noise" true
                # rather than a slogan.
                self.breaches[gate.metric] = 0
        return None

    def _advance(self) -> RolloutEvent:
        self.windows_at_stage = 0
        if self.stage_idx + 1 >= len(self.stages):
            self.state = RolloutState.COMPLETE
            return self._record("complete", "candidate at 100% through bake")
        self.stage_idx += 1
        self._apply_share()
        self.state = (
            RolloutState.SHADOW if self.share == 0.0 else RolloutState.RAMPING
        )
        return self._record("advance", f"share -> {self.share:g}")

    def rollback(self, reason: str) -> RolloutEvent:
        """Return the candidate to zero percent within one control loop.

        Rollback has to be cheap, which means the incumbent stays warm and
        loaded until the candidate has been at 100% through a full bake
        period. Reclaiming its GPUs the moment the candidate reaches 100%
        converts a thirty-second rollback into a ten-minute cold start, so
        ``incumbent_warm`` stays true until ``COMPLETE``.
        """
        self.stage_idx = 0
        self._apply_share()
        self.router.set_weights({self.incumbent.name: 1.0})
        self.state = RolloutState.ROLLED_BACK
        return self._record("rollback", reason)

    @property
    def incumbent_warm(self) -> bool:
        return self.state is not RolloutState.COMPLETE

    def report(self) -> dict[str, Any]:
        return {
            "incumbent": self.incumbent.name,
            "candidate": self.candidate.name,
            "state": self.state.value,
            "share": self.share,
            "windows": self.window,
            "exposure_requests": self.exposure_requests,
            "registry_diff": {
                k: list(v) for k, v in self.incumbent.diff(self.candidate).items()
            },
            "events": [e.__dict__ for e in self.events],
        }


@dataclass
class DegradationLadder:
    """What the service does when load exceeds capacity, in advance.

    The rungs are in order of increasing user-visible harm, and the fourth one
    carries an obligation that is often skipped: if the model is swapped, the
    response must say so. Populating the ``model`` field with the model that
    actually served the request is what makes that true, and echoing the
    requested name instead is a correctness bug rather than an operational
    shortcut. A user whose evaluation harness silently received a 4-bit
    variant for an hour has bad data and no way to know it.
    """

    reduce_max_tokens_at: float = 0.80
    disable_speculation_at: float = 0.85
    shed_batch_traffic_at: float = 0.90
    route_to_small_variant_at: float = 0.95
    refuse_at: float = 0.99
    small_variant: str | None = None

    def rung(self, kv_utilization: float) -> str:
        if kv_utilization >= self.refuse_at:
            return "refuse"
        if kv_utilization >= self.route_to_small_variant_at:
            return "route_to_small_variant"
        if kv_utilization >= self.shed_batch_traffic_at:
            return "shed_batch_traffic"
        if kv_utilization >= self.disable_speculation_at:
            return "disable_speculation"
        if kv_utilization >= self.reduce_max_tokens_at:
            return "reduce_max_tokens"
        return "normal"

    def served_model(self, requested: str, kv_utilization: float) -> str:
        """The name that must appear in the response body.

        Degradation is legitimate. Silent degradation is not.
        """
        if (
            self.rung(kv_utilization) == "route_to_small_variant"
            and self.small_variant
        ):
            return self.small_variant
        return requested


@dataclass
class ScalingSignals:
    """The four signals that replace GPU utilization, and what each answers.

    GPU utilization is the fraction of a sampling window during which any
    kernel was resident. A decode step at batch 1 keeps kernels resident
    continuously while achieving about one three-hundredth of the card's
    arithmetic throughput; a step at batch 200 also keeps them resident and
    does two hundred times the useful work. Both report high nineties. A
    control input that does not vary across the range you are trying to
    control cannot control it.
    """

    queue_depth: int = 0
    p95_queue_wait_s: float = 0.0
    kv_utilization: float = 0.0
    preemptions_per_minute: float = 0.0

    def scale_decision(
        self,
        *,
        ttft_budget_s: float,
        target_fraction: float = 0.4,
    ) -> str:
        """Scale on p95 queue wait against a fraction of the TTFT budget.

        That ties the autoscaler to a user-visible promise rather than to a
        hardware counter. It is still always late — a new replica has to
        schedule, pull an image, load tens of gigabytes of weights, warm up
        and capture CUDA graphs, which is minutes — so the bounded admission
        queue in front of everything is what actually responds to a spike.
        The autoscaler handles the trend; the queue handles the event.
        """
        target = ttft_budget_s * target_fraction
        if self.p95_queue_wait_s > target:
            return "up"
        if self.p95_queue_wait_s < target * 0.25 and self.kv_utilization < 0.5:
            return "down"
        return "hold"

    def alerts(self) -> list[str]:
        out = []
        if self.preemptions_per_minute > 0:
            out.append(
                "nonzero steady-state preemption rate: admission is "
                "overcommitting, which is a capacity problem and not a "
                "tuning opportunity"
            )
        if self.kv_utilization > 0.9:
            out.append("kv utilization above 0.9: preemption is imminent")
        return out


DEFAULT_GATES: tuple[Gate, ...] = (
    Gate("error_rate", 0.01, kind=GateKind.OPERATIONAL),
    Gate("ttft_p99_s", 0.5, kind=GateKind.OPERATIONAL),
    Gate("itl_p99_s", 0.025, kind=GateKind.OPERATIONAL),
    Gate("preemptions_per_minute", 0.0, kind=GateKind.OPERATIONAL),
    Gate("win_rate", 0.45, higher_is_worse=False, kind=GateKind.QUALITY),
)


# ------------------------------------------------------------- the CLI driver


def simulate(
    *,
    rps: float = 10.0,
    duration: float = 300.0,
    replicas: int = 4,
    max_batch: int = 32,
    prompt_tokens: int = 1200,
    output_tokens: int = 300,
    arrival: str = "poisson",
    canary: float = 0.05,
    error_rate: float = 0.0,
    error_budget: float = 0.01,
    latency_model: Any = None,
    seed: int = 1337,
    out: Any = None,
    plot: bool = False,
    degrade_after: float | None = None,
    window_s: float = 30.0,
    itl_fixed_s: float = 0.005,
    itl_per_seq_s: float = 0.0006,
) -> str:
    """Drive the controller against a synthetic fleet. No GPU, no network.

    This is Chapter 36's Exercise 5: ramp a candidate whose inter-token
    latency degrades at a chosen time and report the exposure, in requests,
    between the breach and the rollback. That number is the honest cost of a
    slow gate, and it is the argument for requiring two breached windows
    rather than five.

    The latency model is the chapter's affine one, ``ITL(B) = a + cB``, which
    is derived from the per-step byte count rather than fitted. Passing
    ``latency_model`` as a path to a two-column CSV of ``batch,itl_seconds``
    replaces it with your own measured frontier, which is the whole point of
    ``make bench-frontier``.

    Args:
        rps: Offered load, requests per second, fleet-wide.
        duration: Simulated seconds.
        replicas: Replicas behind the router.
        max_batch: Cap on concurrent sequences per replica.
        canary: Traffic share the candidate starts ramping toward.
        error_rate: The candidate's error rate once it degrades. Set it above
            ``error_budget`` to watch a rollback.
        error_budget: The gate threshold.
        degrade_after: When the candidate starts failing, in simulated
            seconds. Defaults to 30% of the run, which puts the breach in the
            middle of the ramp where the exposure question is interesting.
        out: Optional path for a per-window CSV.
        plot: Print an ASCII trace instead of writing a file.
    """
    import csv
    import random
    from pathlib import Path

    rng = random.Random(seed)
    curve: list[tuple[int, float]] = []
    if latency_model is not None:
        with Path(latency_model).open() as handle:
            curve = [
                (int(row[0]), float(row[1]))
                for row in csv.reader(handle)
                if row and not row[0].startswith("#")
            ]

    def itl(batch: int) -> float:
        if curve:
            # Nearest measured point. Interpolating between two measurements
            # of a curve with a knee is how a capacity plan ends up on the
            # wrong side of it.
            return min(curve, key=lambda kv: abs(kv[0] - batch))[1]
        return itl_fixed_s + itl_per_seq_s * batch

    incumbent = RegistryEntry(
        name="incumbent",
        checkpoint_digest="sha256:incumbent",
        tokenizer="bpe-32k",
        chat_template="v1",
        engine="llmbook",
        engine_version="1.0.0",
        precision="bf16",
        context_length=8192,
        hardware=f"{replicas}x",
        eval_report_id="eval-incumbent",
        license="apache-2.0",
    )
    candidate = RegistryEntry(
        **{**incumbent.__dict__, "name": "candidate",
           "checkpoint_digest": "sha256:candidate",
           "eval_report_id": "eval-candidate"}
    )
    router = WeightedRouter({incumbent.name: 1.0})
    controller = RolloutController(
        incumbent,
        candidate,
        [
            Gate("error_rate", error_budget, windows=2),
            Gate("itl_p99_s", 0.025, windows=2),
        ],
        stages=[s for s in DEFAULT_STAGES if s <= max(canary, 1.0)],
        bake_windows=2,
        router=router,
    )

    def poisson(mean: float) -> int:
        """Knuth's method. Bursty arrivals are the point.

        The queueing behaviour that makes headroom necessary only shows up
        under bursty arrivals, so a constant-rate simulation quietly hides the
        thing the simulation exists to show.
        """
        import math

        limit, k, product = math.exp(-mean), 0, 1.0
        while product > limit:
            k += 1
            product *= rng.random()
        return k - 1

    rows: list[dict[str, Any]] = []
    breach_at: int | None = None
    exposure_at_breach = 0
    onset = duration * 0.3 if degrade_after is None else degrade_after
    t = 0.0
    while t < duration:
        if arrival == "poisson":
            n = sum(poisson(rps) for _ in range(int(window_s)))
        else:
            n = int(rps * window_s)
        batch = min(max_batch, max(1, round(n / max(replicas, 1) / window_s * 4)))
        degraded = t >= onset
        observed_error = error_rate if degraded else 0.0
        metrics = {
            "error_rate": observed_error,
            "itl_p99_s": itl(batch) * (2.5 if degraded and error_rate else 1.0),
            "ttft_p99_s": 0.2,
            "win_rate": 0.5,
        }
        if observed_error > error_budget and breach_at is None:
            breach_at = len(rows)
            exposure_at_breach = controller.exposure_requests
        event = controller.observe(metrics, requests_in_window=n)
        rows.append(
            {
                "t": round(t, 1),
                "requests": n,
                "batch": batch,
                "share": controller.share,
                "state": controller.state.value,
                "action": event.action,
                "error_rate": round(metrics["error_rate"], 5),
                "itl_p99_s": round(metrics["itl_p99_s"], 5),
                "exposure": controller.exposure_requests,
            }
        )
        if controller.state in (RolloutState.COMPLETE, RolloutState.ROLLED_BACK):
            break
        t += window_s

    if out is not None:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        f"windows            {len(rows)}",
        f"final state        {controller.state.value}",
        f"final share        {controller.share:g}",
        f"exposure requests  {controller.exposure_requests}",
    ]
    if breach_at is not None:
        rolled = controller.exposure_requests - exposure_at_breach
        lines.append(f"exposure after breach  {rolled}")
        lines.append(f"windows breach -> action {len(rows) - 1 - breach_at}")
    if out is not None:
        lines.append(f"wrote              {out}")
    if plot:
        lines.append("")
        for row in rows:
            bar = "#" * int(row["share"] * 40)
            lines.append(f"{row['t']:>7.0f}s |{bar:<40}| {row['state']}")
    return "\n".join(lines)
