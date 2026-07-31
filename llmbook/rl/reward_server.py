"""Verifiable rewards as a service: retries, timeouts, and idempotency.

Chapter 32 (Reinforcement Learning at Scale), problem five.

In Chapter 31 the reward was a function. At scale it is a service, and
treating it otherwise is how RL runs acquire their least tractable bugs.
Three properties are non-negotiable, and each one is a lesson someone learned
expensively:

**Isolation.** The model will write code that deletes files, opens sockets,
forks endlessly, and reads environment variables. Not out of malice: it is
optimizing a reward and those are things that appear in its training data.
Execution goes through ``llmbook.rl.sandbox``, whose docstring is honest about
what a subprocess sandbox does and does not defend against.

**Timeouts, at two levels.** Per execution, because an infinite loop must not
hold a slot forever, and per batch, because a reward service that stalls
stalls the entire training step behind it. A timeout returns a defined reward,
usually zero, rather than an exception that propagates.

**Idempotency.** The same completion must produce the same reward every time.
If it does not, your advantage estimates carry a noise term that has nothing
to do with the policy, and no amount of tuning will fix a reward function that
flickers. The content-hash cache here is not an optimization first; it is the
mechanism that makes the reward function a function, which is what the
algorithm assumed all along.

At frontier scale this becomes infrastructure of its own: Chapter 32 records
Kimi K3's AgentENV, a Firecracker microVM fleet with a reported 133 ms
checkpoint and 49 ms resume, and a reported 51,219,741 sandboxes created
across 1,505,678 images during training and evaluation [EXPERIMENTAL]. Those
are the team's own single-source frontier claims, quoted for the order of
magnitude rather than as a target: the environment layer of a frontier agentic
RL run is a container platform with tens of millions of instantiations.

Sources:
    Shao et al., "DeepSeekMath" (verifiable rewards, GRPO) — arXiv:2402.03300.
    DeepSeek-AI, "DeepSeek-R1" — arXiv:2501.12948.
    Kimi Team, "Kimi K3: Open Frontier Intelligence" — arXiv:2607.24653,
    section 5 (AgentENV; single-source frontier claim).
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from llmbook.rl.sandbox import (
    SOLUTION_MODULE,
    IdempotentSandbox,
    SandboxCrash,
    SandboxLimits,
    SandboxTimeout,
    SubprocessSandbox,
    content_key,
    run_in_sandbox,
)

TIMEOUT_REWARD = 0.0
DEFAULT_RETRIES = 2


def score_once(
    code: str,
    tests: str,
    timeout_s: float = 5.0,
    cache: dict[str, float] | None = None,
) -> float:
    """Deterministic, isolated, timed code reward. 0.0 on any failure."""
    key = hashlib.sha256((code + tests).encode()).hexdigest()
    if cache is not None and key in cache:
        return cache[key]  # idempotency by construction
    try:
        reward = run_in_sandbox(code, tests, timeout_s=timeout_s)
    except (SandboxTimeout, SandboxCrash):
        reward = 0.0  # never raise into the trainer
    if cache is not None:
        cache[key] = reward
    return reward


@runtime_checkable
class Verifier(Protocol):
    """Something that turns a completion into a reward in [0, 1]."""

    name: str

    def __call__(self, completion: str, reference: str) -> float:
        ...


@dataclass
class RewardRequest:
    """One thing to score. ``key`` is what makes the cache correct."""

    completion: str
    reference: str = ""
    verifier: str = "default"
    request_id: str = ""

    @property
    def key(self) -> str:
        return content_key(self.verifier, self.completion, self.reference)


@dataclass(frozen=True)
class RewardResult:
    """One score, with enough context to debug a bimodal reward histogram."""

    request_id: str
    reward: float
    status: str  # "ok" | "timeout" | "error" | "cached"
    attempts: int = 1
    duration_s: float = 0.0
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "cached")


@dataclass
class ServiceMetrics:
    """What the reward service dashboard needs, joined on policy version.

    Chapter 32's debugging checklist asks for the error and timeout rates
    alongside the reward distribution, because a bimodal reward with a spike
    at exactly zero is usually timeouts rather than failures — and those two
    diagnoses have nothing in common.
    """

    requests: int = 0
    cache_hits: int = 0
    timeouts: int = 0
    errors: int = 0
    retries: int = 0
    total_seconds: float = 0.0

    @property
    def timeout_rate(self) -> float:
        return self.timeouts / self.requests if self.requests else 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.requests if self.requests else 0.0

    @property
    def cache_hit_rate(self) -> float:
        return self.cache_hits / self.requests if self.requests else 0.0

    @property
    def mean_latency_s(self) -> float:
        return self.total_seconds / self.requests if self.requests else 0.0

    def as_row(self) -> dict[str, float]:
        return {
            "reward_requests": float(self.requests),
            "reward_timeout_rate": self.timeout_rate,
            "reward_error_rate": self.error_rate,
            "reward_cache_hit_rate": self.cache_hit_rate,
            "reward_mean_latency_s": self.mean_latency_s,
        }


class RewardServer:
    """Scores completions with retries, a per-batch budget, and a content cache.

    The cache is keyed on ``(verifier, completion, reference)`` rather than on
    a request id, so a re-scored trajectory hits the cache and returns the
    identical float. Chapter 32's checklist item nine — re-score 100 stored
    completions and confirm the rewards are bitwise identical — is a test
    against this property, and ``tests/test_sandbox.py`` runs it.

    Retries exist for *transient* failures, which in practice means the
    sandbox could not start rather than the code was wrong. A crash inside the
    candidate program is a result, not a transient failure, and retrying it
    burns the budget confirming what you already know; ``retry_on`` is
    therefore an explicit list of statuses rather than "anything non-zero".
    """

    def __init__(
        self,
        verifiers: Mapping[str, Verifier] | None = None,
        *,
        sandbox: SubprocessSandbox | IdempotentSandbox | None = None,
        timeout_s: float = 5.0,
        batch_timeout_s: float = 120.0,
        retries: int = DEFAULT_RETRIES,
        retry_on: Sequence[str] = ("error",),
        backoff_s: float = 0.05,
    ) -> None:
        self.verifiers: dict[str, Verifier] = dict(verifiers or {})
        self.sandbox = sandbox or SubprocessSandbox(SandboxLimits(timeout_s=timeout_s))
        self.timeout_s = timeout_s
        self.batch_timeout_s = batch_timeout_s
        self.retries = retries
        self.retry_on = tuple(retry_on)
        self.backoff_s = backoff_s
        self.cache: dict[str, RewardResult] = {}
        self.metrics = ServiceMetrics()

    def register(self, verifier: Verifier) -> None:
        self.verifiers[verifier.name] = verifier

    def score(self, request: RewardRequest) -> RewardResult:
        """Score one request. Never raises; a failure is a defined reward."""
        self.metrics.requests += 1
        cached = self.cache.get(request.key)
        if cached is not None:
            self.metrics.cache_hits += 1
            return RewardResult(
                request_id=request.request_id,
                reward=cached.reward,
                status="cached",
                attempts=0,
                detail=cached.detail,
            )
        verifier = self.verifiers.get(request.verifier)
        if verifier is None:
            result = RewardResult(
                request_id=request.request_id,
                reward=TIMEOUT_REWARD,
                status="error",
                detail=f"no verifier named {request.verifier!r}",
            )
            self.metrics.errors += 1
            self.cache[request.key] = result
            return result

        started = time.perf_counter()
        result = self._attempt(request, verifier)
        result = RewardResult(
            request_id=result.request_id,
            reward=result.reward,
            status=result.status,
            attempts=result.attempts,
            duration_s=time.perf_counter() - started,
            detail=result.detail,
        )
        self.metrics.total_seconds += result.duration_s
        if result.status == "timeout":
            self.metrics.timeouts += 1
        elif result.status == "error":
            self.metrics.errors += 1
        self.cache[request.key] = result
        return result

    def _attempt(self, request: RewardRequest, verifier: Verifier) -> RewardResult:
        last = ""
        for attempt in range(1, self.retries + 2):
            try:
                reward = float(verifier(request.completion, request.reference))
            except SandboxTimeout as exc:
                # A timeout is a defined reward, never an exception into the
                # trainer, and never retried: an infinite loop is still an
                # infinite loop on the second attempt.
                return RewardResult(
                    request_id=request.request_id,
                    reward=TIMEOUT_REWARD,
                    status="timeout",
                    attempts=attempt,
                    detail=str(exc)[:200],
                )
            except (SandboxCrash, ValueError, RuntimeError) as exc:
                last = f"{type(exc).__name__}: {exc}"[:200]
                if "error" not in self.retry_on or attempt > self.retries:
                    return RewardResult(
                        request_id=request.request_id,
                        reward=TIMEOUT_REWARD,
                        status="error",
                        attempts=attempt,
                        detail=last,
                    )
                self.metrics.retries += 1
                time.sleep(self.backoff_s * attempt)
                continue
            return RewardResult(
                request_id=request.request_id,
                reward=reward,
                status="ok",
                attempts=attempt,
            )
        return RewardResult(  # pragma: no cover - loop always returns
            request_id=request.request_id,
            reward=TIMEOUT_REWARD,
            status="error",
            attempts=self.retries + 1,
            detail=last,
        )

    def score_batch(self, requests: Sequence[RewardRequest]) -> list[RewardResult]:
        """Score a batch under a wall-clock budget.

        When the batch budget is exhausted the remaining requests get the
        defined timeout reward rather than blocking the training step behind
        them. That is the second level of timeout from Chapter 32, and it is
        the one people forget: a per-execution timeout does not bound a batch
        of ten thousand executions.
        """
        deadline = time.perf_counter() + self.batch_timeout_s
        out: list[RewardResult] = []
        for request in requests:
            if time.perf_counter() >= deadline:
                self.metrics.requests += 1
                self.metrics.timeouts += 1
                out.append(
                    RewardResult(
                        request_id=request.request_id,
                        reward=TIMEOUT_REWARD,
                        status="timeout",
                        attempts=0,
                        detail="batch budget exhausted",
                    )
                )
                continue
            out.append(self.score(request))
        return out

    def rescore(self, requests: Sequence[RewardRequest]) -> list[RewardResult]:
        """Score a batch that has been scored before, for the idempotency check."""
        return [self.score(r) for r in requests]


# ---------------------------------------------------------------------------
# Verifiers
# ---------------------------------------------------------------------------


@dataclass
class CodeVerifier:
    """Run the completion against a test suite in the sandbox.

    ``reference`` is the test body and it is what actually runs; the
    completion is written beside it as ``solution.py``. See
    ``llmbook.rl.sandbox.run_in_sandbox`` for why that direction and not the
    other one.

    Both strings are hashed into the cache key, so changing the tests
    correctly invalidates every cached reward that used them — worth naming,
    because a cache keyed on the completion alone will happily serve rewards
    computed against last week's test suite.
    """

    sandbox: SubprocessSandbox | IdempotentSandbox
    name: str = "code"
    timeout_s: float = 5.0

    def __call__(self, completion: str, reference: str) -> float:
        program = _extract_code(completion)
        if reference:
            body, files = reference, {f"{SOLUTION_MODULE}.py": program}
        else:
            body, files = program, None
        result = self.sandbox.run(
            body, files=files, limits=SandboxLimits(timeout_s=self.timeout_s)
        )
        if result.timed_out:
            raise SandboxTimeout(f"code reward exceeded {self.timeout_s}s")
        return 1.0 if result.ok else 0.0


@dataclass
class MathVerifier:
    """Compare a final answer against a reference, after normalization.

    Deliberately narrow. A math reward at scale wants a symbolic checker that
    can decide whether two differently-written expressions are equal, and this
    is not that; it normalizes whitespace, strips LaTeX decoration, and
    compares. It is here because the *service* properties are what this module
    teaches, and a verifier you can read in thirty seconds keeps those
    properties visible.
    """

    name: str = "math"
    answer_pattern: str = r"####\s*(.+?)\s*$"

    def __call__(self, completion: str, reference: str) -> float:
        got = self.extract(completion)
        want = self.extract(reference) or _normalize_number(reference)
        if got is None or want is None:
            return 0.0
        return 1.0 if got == want else 0.0

    def extract(self, text: str) -> str | None:
        match = re.search(self.answer_pattern, text, flags=re.MULTILINE)
        if match is None:
            return None
        return _normalize_number(match.group(1))


@dataclass
class SchemaVerifier:
    """Validate that the completion parses as JSON matching a shape."""

    name: str = "schema"
    required: tuple[str, ...] = ()

    def __call__(self, completion: str, reference: str) -> float:
        import json

        try:
            obj = json.loads(completion)
        except json.JSONDecodeError:
            return 0.0
        if not isinstance(obj, dict):
            return 0.0
        return 1.0 if all(k in obj for k in self.required) else 0.0


@dataclass
class JudgeVerifier:
    """A generative reward model used as a judge, for non-verifiable tasks.

    Everything Chapter 24 established about LLM-as-judge applies here with the
    volume turned up, because in RL the judge is not measuring the policy, it
    is *defining the objective*. Position bias, verbosity bias, and
    self-preference become optimization targets the moment you put a policy
    gradient behind them.

    ``calibration`` is required rather than optional: it is the agreement rate
    against human labels, measured before training and re-measured during the
    run. A judge below ``min_calibration`` refuses to score rather than
    quietly defining a bad objective.
    """

    judge: Callable[[str, str], float]
    calibration: float
    name: str = "judge"
    min_calibration: float = 0.7

    def __call__(self, completion: str, reference: str) -> float:
        if self.calibration < self.min_calibration:
            raise RuntimeError(
                f"judge calibration {self.calibration:.2f} is below "
                f"{self.min_calibration:.2f}; calibrate against human labels "
                "before putting a policy gradient behind this objective"
            )
        return float(self.judge(completion, reference))


_CODE_FENCE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)


def _extract_code(completion: str) -> str:
    """Pull the last fenced block, or take the whole completion.

    The *last* block, not the first: a model that reasons before answering
    frequently writes a wrong draft, notices, and rewrites. Taking the first
    block scores the draft, and the resulting reward curve is a measurement of
    the extraction bug rather than of the policy.
    """
    blocks = _CODE_FENCE.findall(completion)
    return blocks[-1] if blocks else completion


def _normalize_number(text: str) -> str | None:
    """Strip LaTeX decoration, separators, and trailing zeros from an answer."""
    cleaned = text.strip().strip("$").replace(",", "").replace("\\!", "")
    cleaned = re.sub(r"\\(?:text|mathrm|boxed)\{([^}]*)\}", r"\1", cleaned)
    cleaned = cleaned.strip().rstrip(".")
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned.lower()
    if value == int(value):
        return str(int(value))
    return repr(value)


@dataclass
class RewardDistribution:
    """Summary of a batch's rewards, with the zero spike broken out."""

    n: int
    mean: float
    zeros: int
    ones: int
    timeouts: int
    errors: int

    @property
    def zero_share(self) -> float:
        return self.zeros / self.n if self.n else 0.0

    @property
    def timeout_share_of_zeros(self) -> float:
        """How much of the zero spike is timeouts rather than wrong answers."""
        return self.timeouts / self.zeros if self.zeros else 0.0


def summarize(results: Sequence[RewardResult]) -> RewardDistribution:
    """Reward histogram plus the two numbers that explain a spike at zero."""
    rewards = [r.reward for r in results]
    return RewardDistribution(
        n=len(results),
        mean=sum(rewards) / len(rewards) if rewards else 0.0,
        zeros=sum(1 for r in rewards if r == 0.0),
        ones=sum(1 for r in rewards if r == 1.0),
        timeouts=sum(1 for r in results if r.status == "timeout"),
        errors=sum(1 for r in results if r.status == "error"),
    )


def default_server(timeout_s: float = 5.0) -> RewardServer:
    """A server wired the way the book's scripts use it."""
    sandbox = IdempotentSandbox(SubprocessSandbox(SandboxLimits(timeout_s=timeout_s)))
    server = RewardServer(sandbox=sandbox, timeout_s=timeout_s)
    server.register(CodeVerifier(sandbox=sandbox, timeout_s=timeout_s))
    server.register(MathVerifier())
    server.register(SchemaVerifier())
    return server
