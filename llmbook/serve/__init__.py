"""Inference and serving (Chapters 34-37).

``sampler``
    How the next token is chosen (Ch34).

``engine``
    Continuous batching over a paged KV cache, with chunked prefill,
    admission, preemption, and one metric record per step (Ch36).

``api``
    The OpenAI-compatible HTTP surface: streaming, validation, auth, limits,
    usage accounting, metrics, and the three probes (Ch37).

``rollout``
    Weighted routing and the gated canary controller with automatic rollback
    (Ch36, the fleet section).

``api`` is imported lazily by name rather than eagerly here, because it is the
only module in the package that touches FastAPI and pydantic, and importing
``llmbook.serve`` must work with nothing but torch installed.
"""

from llmbook.serve.engine import (
    BatchedModel,
    BatchEntry,
    CapacityPlan,
    EngineConfig,
    InferenceEngine,
    PagedCacheView,
    PreemptionPolicy,
    Request,
    SeqState,
    Sequence,
    StepMetrics,
    StepOutput,
    itl_seconds,
    plan_capacity,
    request_cost,
    sample_batch,
    throughput_tokens_per_s,
)
from llmbook.serve.rollout import (
    DEFAULT_GATES,
    DEFAULT_STAGES,
    DegradationLadder,
    Gate,
    GateKind,
    RegistryEntry,
    RolloutController,
    RolloutEvent,
    RolloutState,
    ScalingSignals,
    WeightedRouter,
)
from llmbook.serve.sampler import (
    RegexConstraint,
    SamplingParams,
    StopChecker,
    entropy_from_logits,
    logprobs_from_logits,
    process_logits,
    sample_from_logits,
)

__all__ = [
    "DEFAULT_GATES",
    "DEFAULT_STAGES",
    "BatchEntry",
    "BatchedModel",
    "CapacityPlan",
    "DegradationLadder",
    "EngineConfig",
    "Gate",
    "GateKind",
    "InferenceEngine",
    "PagedCacheView",
    "PreemptionPolicy",
    "RegexConstraint",
    "RegistryEntry",
    "Request",
    "RolloutController",
    "RolloutEvent",
    "RolloutState",
    "SamplingParams",
    "ScalingSignals",
    "SeqState",
    "Sequence",
    "StepMetrics",
    "StepOutput",
    "StopChecker",
    "WeightedRouter",
    "entropy_from_logits",
    "itl_seconds",
    "logprobs_from_logits",
    "plan_capacity",
    "process_logits",
    "request_cost",
    "sample_batch",
    "sample_from_logits",
    "throughput_tokens_per_s",
]
