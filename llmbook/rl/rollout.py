"""Rollout workers: one interface over vLLM, SGLang, and a CPU stand-in.

Chapter 32 (Reinforcement Learning at Scale).

An RL framework is, structurally, an inference engine with a trainer attached.
Generation is over 90% of the wall clock, so the rollout fleet is the part of
the system that deserves an abstraction, and this module is it: a
``RolloutBackend`` protocol, two real implementations that import their heavy
dependency lazily, and a deterministic CPU backend that exists so the
correctness properties in ``tests/`` can be asserted on a laptop with no GPU.

**On the abstraction itself.** slime's maintainers argue, correctly, that a
multi-backend framework can only expose the common subset of the engines it
wraps, and so hides exactly the features that make each engine worth using.
That argument applies to this file. The interface here is deliberately narrow
— generate, score, load weights, report version — because the narrow part is
the part that is genuinely common. Reach past it for anything real:
``VLLMBackend.engine`` and ``SGLangBackend.engine`` are public for that
reason.

**On the CPU backend.** ``DeterministicBackend`` is not a model. It is a
seeded hash function shaped like one: the distribution at each position is a
pure function of the token prefix and the policy version, which gives the two
properties the tests need and no others. Resuming a generation from its own
prefix reproduces the uninterrupted continuation exactly
(``tests/test_partial_rollout.py``), and turning off batch invariance makes
the logits depend on what else was in the batch, which is the mismatch of
Chapter 32's problem two, reproduced without needing two inference engines
installed (``tests/test_rollout_mismatch.py``).

Sources:
    Kwon et al., "Efficient Memory Management for Large Language Model
    Serving with PagedAttention" (vLLM) — SOSP 2023, arXiv:2309.06180.
    Zheng et al., "SGLang: Efficient Execution of Structured Language Model
    Programs" (RadixAttention) — arXiv:2312.07104.
    verl (HybridFlow) — github.com/verl-project/verl. Source of the
    HybridEngine colocated design and the ``vexact`` zero-mismatch path.
    slime — github.com/THUDM/slime. Source of the single-backend argument
    above and of delta weight sync (see ``weight_sync.py``).
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from llmbook.rl.partial import PartialRollout

DEFAULT_EOS_ID = 0


class BackendUnavailable(RuntimeError):
    """A rollout backend was requested and its dependency is not installed."""


@dataclass(frozen=True)
class SamplingParams:
    """What the engine is asked to do. Deliberately small.

    Attributes:
        n: Completions per prompt. In GRPO this is the group size, and it sets
            the shape of a rollout batch (Chapter 31).
        temperature: 0.0 means greedy. RL rollouts are almost never greedy,
            because a group with no spread has no advantage.
        top_p: Nucleus cutoff, applied after temperature.
        max_tokens: Per-completion cap.
        stop_token_ids: Ids that end a completion.
        seed: Fixes the sampler. Required for the resume-equality property.
    """

    n: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 128
    stop_token_ids: tuple[int, ...] = (DEFAULT_EOS_ID,)
    seed: int = 0


@dataclass
class Completion:
    """One generated sequence and everything the trainer needs about it."""

    prompt_ids: list[int]
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str  # "stop" | "length" | "budget"
    policy_versions: list[int] = field(default_factory=list)
    rollout_id: str = ""

    def __post_init__(self) -> None:
        if self.logprobs and len(self.logprobs) != len(self.token_ids):
            raise ValueError("one logprob per generated token, or none at all")
        if not self.policy_versions:
            self.policy_versions = [0] * len(self.token_ids)

    @property
    def finished(self) -> bool:
        return self.finish_reason != "budget"

    def to_partial(self) -> PartialRollout:
        """View an unfinished completion as a suspendable rollout."""
        return PartialRollout(
            prompt_ids=list(self.prompt_ids),
            generated_ids=list(self.token_ids),
            policy_versions=list(self.policy_versions),
            finished=self.finished,
            rollout_id=self.rollout_id,
            stop_reason=self.finish_reason,
        )


@runtime_checkable
class RolloutBackend(Protocol):
    """The narrow common subset. Everything else is engine-specific."""

    name: str

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        params: SamplingParams,
        *,
        token_budget: int | None = None,
    ) -> list[Completion]:
        """Sample completions, stopping early if ``token_budget`` runs out."""
        ...

    def score(
        self, sequences: Sequence[Sequence[int]], n_prompt: Sequence[int]
    ) -> list[list[float]]:
        """Per-token logprobs of already-sampled tokens under this engine."""
        ...

    def load_weights(self, state_dict: Mapping[str, object]) -> None:
        """Replace the engine's parameters. Must be atomic per worker."""
        ...


class DeterministicBackend:
    """A CPU stand-in whose distribution is a pure function of the prefix.

    Two knobs model the two things Chapter 32 cares about.

    ``policy_version`` enters the hash, so a weight sync genuinely changes the
    distribution: a test that syncs weights and expects different samples gets
    them, and one that resumes at a fixed version gets bitwise-identical
    continuation.

    ``batch_invariant`` models the kernel behaviour behind problem two. With
    it set to ``False`` the logits pick up a perturbation derived from the
    batch size, which is what actually happens when dynamic batching sends the
    same sequence down a different tile size with a different reduction tree.
    Floating-point addition is not associative, so a different reduction order
    gives a different sum; this reproduces the *shape* of that effect
    cheaply. verl's ``vexact`` path is the engineering fix, and setting this
    flag to ``True`` is what that fix looks like from the outside.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        *,
        seed: int = 0,
        policy_version: int = 0,
        batch_invariant: bool = True,
        logit_noise: float = 0.0,
        stop_bias: float = 0.0,
    ) -> None:
        if vocab_size < 2:
            raise ValueError("vocab_size must leave room for a stop token")
        self.name = "deterministic"
        self.vocab_size = vocab_size
        self.seed = seed
        self.policy_version = policy_version
        self.batch_invariant = batch_invariant
        self.logit_noise = logit_noise
        self.stop_bias = stop_bias
        self.weight_fingerprint = 0

    # -- the "model" -------------------------------------------------------

    def _logits(self, context: Sequence[int], batch_size: int) -> np.ndarray:
        """Logits at the next position. Pure in (context, version, weights)."""
        h = hashlib.blake2b(digest_size=8)
        h.update(struct.pack("<qqq", self.seed, self.policy_version, 0))
        h.update(struct.pack("<q", self.weight_fingerprint))
        h.update(np.asarray(context, dtype=np.int64).tobytes())
        rng = np.random.default_rng(int.from_bytes(h.digest(), "little"))
        logits = rng.standard_normal(self.vocab_size)  # (V,)
        if self.stop_bias:
            # A logit bias on the stop token, which shapes the completion
            # length distribution. It is a bias and not a rate: the resulting
            # stop probability depends on the other V-1 logits too, so do not
            # read this as "stop with probability p". The tests need a
            # controllable tail, not a calibrated one.
            logits[DEFAULT_EOS_ID] += float(self.stop_bias)
        if not self.batch_invariant:
            j = hashlib.blake2b(digest_size=8)
            j.update(struct.pack("<q", batch_size))
            j.update(np.asarray(context, dtype=np.int64).tobytes())
            jitter = np.random.default_rng(
                int.from_bytes(j.digest(), "little")
            ).standard_normal(self.vocab_size)
            logits = logits + self.logit_noise * jitter  # (V,)
        return logits

    def _logprobs(self, context: Sequence[int], batch_size: int) -> np.ndarray:
        logits = self._logits(context, batch_size)  # (V,)
        shifted = logits - logits.max()  # (V,) stable softmax
        return shifted - np.log(np.exp(shifted).sum())  # (V,)

    def _sample(
        self,
        context: Sequence[int],
        params: SamplingParams,
        batch_size: int,
        stream: str,
    ) -> tuple[int, float]:
        logprobs = self._logprobs(context, batch_size)  # (V,)
        probs = np.exp(logprobs)  # (V,)
        if params.temperature != 1.0 and params.temperature > 0.0:
            probs = probs ** (1.0 / params.temperature)
            probs = probs / probs.sum()  # (V,)
        # The sampling draw is keyed on the prefix and the stream identity,
        # not on a stream *position*, which is what makes a resumed
        # generation reproduce an uninterrupted one. A stateful RNG advanced
        # per call would not. The stream id has to be in the key as well, or
        # every completion in a GRPO group is identical and the group has no
        # advantage spread at all -- which is a failure that looks like an
        # algorithm bug and is a sampler bug.
        h = hashlib.blake2b(digest_size=8)
        h.update(struct.pack("<qq", params.seed, self.policy_version))
        h.update(stream.encode("utf-8"))
        h.update(b"\xff")
        h.update(np.asarray(context, dtype=np.int64).tobytes())
        u = np.random.default_rng(int.from_bytes(h.digest(), "little")).random()
        token = int(np.searchsorted(np.cumsum(probs), u * probs.sum()))
        token = min(token, self.vocab_size - 1)
        return token, float(logprobs[token])

    # -- the backend interface --------------------------------------------

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        params: SamplingParams,
        *,
        token_budget: int | None = None,
        resume: Sequence[PartialRollout] | None = None,
    ) -> list[Completion]:
        """Sample completions, suspending when the token budget runs out.

        Resumed rollouts are passed through ``resume`` and continue from their
        own prefix; the returned completion carries the whole generated
        sequence, prior tokens included, with each token's originating policy
        version preserved.
        """
        work: list[tuple[list[int], list[int], list[float], list[int], str]] = []
        for r in resume or ():
            work.append(
                (
                    list(r.prompt_ids),
                    list(r.generated_ids),
                    [0.0] * len(r.generated_ids),
                    list(r.policy_versions),
                    r.rollout_id,
                )
            )
        for i, prompt in enumerate(prompts):
            for j in range(params.n):
                work.append((list(prompt), [], [], [], f"p{i}-g{j}"))

        batch_size = len(work)
        spent = 0
        stop = set(params.stop_token_ids)
        out: list[Completion] = []
        for prompt_ids, gen, lps, vers, rid in work:
            reason = "length"
            while len(gen) < params.max_tokens:
                if token_budget is not None and spent >= token_budget:
                    reason = "budget"
                    break
                token, lp = self._sample(prompt_ids + gen, params, batch_size, rid)
                gen.append(token)
                lps.append(lp)
                vers.append(self.policy_version)
                spent += 1
                if token in stop:
                    reason = "stop"
                    break
            out.append(
                Completion(
                    prompt_ids=prompt_ids,
                    token_ids=gen,
                    logprobs=lps,
                    finish_reason=reason,
                    policy_versions=vers,
                    rollout_id=rid,
                )
            )
        return out

    def score(
        self, sequences: Sequence[Sequence[int]], n_prompt: Sequence[int]
    ) -> list[list[float]]:
        """Logprobs of the already-sampled tokens, as the trainer would see.

        ``n_prompt[i]`` is the prompt length of sequence ``i``; the returned
        list holds one logprob per *generated* token, which is the alignment
        the ratio in the policy-gradient objective expects. Getting this
        off-by-one wrong shifts every ratio by one position and produces a run
        that trains, slowly, on noise.
        """
        batch_size = len(sequences)
        out: list[list[float]] = []
        for seq, start in zip(sequences, n_prompt):
            row: list[float] = []
            for t in range(start, len(seq)):
                lp = self._logprobs(seq[:t], batch_size)  # (V,)
                row.append(float(lp[seq[t]]))
            out.append(row)
        return out

    def load_weights(self, state_dict: Mapping[str, object]) -> None:
        """Adopt a new parameter set by fingerprinting its exact bytes.

        The fingerprint enters ``_logits``, so a sync genuinely changes the
        distribution. Two syncs of the same weights leave the backend
        sampling identically, which is what makes "did the sync take effect?"
        a testable question rather than a hopeful one.
        """
        h = hashlib.blake2b(digest_size=8)
        for key in sorted(state_dict):
            h.update(key.encode("utf-8"))
            h.update(_raw_bytes(state_dict[key]))
        self.weight_fingerprint = int.from_bytes(h.digest(), "little", signed=True)


def _raw_bytes(value: object) -> bytes:
    """The exact bytes of a tensor or array, without importing torch here.

    ``rollout.py`` is the one module in this package that does not need torch,
    and keeping it that way means a machine with numpy and no torch can still
    run the rollout fleet against a remote engine. Hence the duck typing.
    """
    detach = getattr(value, "detach", None)
    data = detach() if callable(detach) else value
    to_numpy = getattr(data, "numpy", None)
    array = to_numpy() if callable(to_numpy) else data
    return np.ascontiguousarray(array).tobytes()


class VLLMBackend:
    """vLLM behind the common interface. ``vllm`` is imported on first use.

    Nothing in the constructor touches vLLM, so importing this module on a
    laptop costs nothing and a test that needs a GPU engine can skip on
    ``BackendUnavailable`` rather than fail at import time.
    """

    def __init__(self, model: str, **engine_kwargs: object) -> None:
        self.name = "vllm"
        self.model = model
        self.engine_kwargs = engine_kwargs
        self._engine: object | None = None
        self.policy_version = 0

    @property
    def engine(self) -> object:
        """The underlying ``vllm.LLM``. Reach for it when the subset is too thin."""
        if self._engine is None:
            try:
                from vllm import LLM
            except ImportError as exc:  # pragma: no cover - needs a GPU host
                raise BackendUnavailable(
                    "vllm is not installed; pip install 'llmbook[rl]' on a "
                    "Linux host with a CUDA device, or use "
                    "DeterministicBackend for the CPU tests"
                ) from exc
            self._engine = LLM(model=self.model, **self.engine_kwargs)
        return self._engine

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        params: SamplingParams,
        *,
        token_budget: int | None = None,
    ) -> list[Completion]:  # pragma: no cover - needs a GPU host
        from vllm import SamplingParams as VLLMParams

        sp = VLLMParams(
            n=params.n,
            temperature=params.temperature,
            top_p=params.top_p,
            max_tokens=params.max_tokens,
            stop_token_ids=list(params.stop_token_ids),
            seed=params.seed,
            logprobs=0,  # the sampled token's own logprob, which is all we need
        )
        outputs = self.engine.generate(  # type: ignore[attr-defined]
            prompt_token_ids=[list(p) for p in prompts], sampling_params=sp
        )
        return [
            Completion(
                prompt_ids=list(out.prompt_token_ids),
                token_ids=list(comp.token_ids),
                logprobs=_vllm_logprobs(comp),
                finish_reason=comp.finish_reason or "stop",
                policy_versions=[self.policy_version] * len(comp.token_ids),
                rollout_id=f"{out.request_id}-{k}",
            )
            for out in outputs
            for k, comp in enumerate(out.outputs)
        ]

    def score(
        self, sequences: Sequence[Sequence[int]], n_prompt: Sequence[int]
    ) -> list[list[float]]:  # pragma: no cover - needs a GPU host
        raise BackendUnavailable(
            "scoring already-sampled tokens is what the trainer does; run "
            "llmbook.rl.mismatch against the trainer's forward pass rather "
            "than asking the rollout engine to re-score its own output"
        )

    def load_weights(self, state_dict: Mapping[str, object]) -> None:
        """Push new parameters into the running engine, in process.

        This is the fast path from Chapter 32's weight-sync section: in a
        colocated design the trainer and the engine share an address space, so
        the update is a device-to-device copy rather than a filesystem round
        trip. The worker must be out of rotation while it happens — see
        ``RolloutWorker.sync``.
        """
        # pragma: no cover - needs a GPU host
        runner = self.engine.llm_engine.model_executor.driver_worker  # type: ignore[attr-defined]
        runner.model_runner.model.load_weights(list(state_dict.items()))
        self.policy_version += 1


class SGLangBackend:
    """SGLang behind the same interface. ``sglang`` is imported on first use."""

    def __init__(self, model: str, **engine_kwargs: object) -> None:
        self.name = "sglang"
        self.model = model
        self.engine_kwargs = engine_kwargs
        self._engine: object | None = None
        self.policy_version = 0

    @property
    def engine(self) -> object:
        if self._engine is None:
            try:
                import sglang
            except ImportError as exc:  # pragma: no cover - needs a GPU host
                raise BackendUnavailable(
                    "sglang is not installed; see the RL extra in "
                    "pyproject.toml, or use DeterministicBackend on CPU"
                ) from exc
            self._engine = sglang.Engine(model_path=self.model, **self.engine_kwargs)
        return self._engine

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        params: SamplingParams,
        *,
        token_budget: int | None = None,
    ) -> list[Completion]:  # pragma: no cover - needs a GPU host
        sampling = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_new_tokens": params.max_tokens,
            "stop_token_ids": list(params.stop_token_ids),
            "n": params.n,
        }
        outputs = self.engine.generate(  # type: ignore[attr-defined]
            input_ids=[list(p) for p in prompts],
            sampling_params=sampling,
            return_logprob=True,
        )
        return [
            Completion(
                prompt_ids=list(prompts[i % len(prompts)]),
                token_ids=list(o["token_ids"]),
                logprobs=[float(lp) for lp in o.get("output_token_logprobs", [])],
                finish_reason=o.get("finish_reason", {}).get("type", "stop"),
                policy_versions=[self.policy_version] * len(o["token_ids"]),
                rollout_id=f"sg-{i}",
            )
            for i, o in enumerate(outputs)
        ]

    def score(
        self, sequences: Sequence[Sequence[int]], n_prompt: Sequence[int]
    ) -> list[list[float]]:  # pragma: no cover - needs a GPU host
        raise BackendUnavailable("score the batch with the trainer, not the engine")

    def load_weights(self, state_dict: Mapping[str, object]) -> None:
        # pragma: no cover - needs a GPU host
        self.engine.update_weights_from_tensor(  # type: ignore[attr-defined]
            list(state_dict.items())
        )
        self.policy_version += 1


def _vllm_logprobs(comp: object) -> list[float]:  # pragma: no cover - GPU host
    """Pull the sampled tokens' own logprobs out of a vLLM completion."""
    raw = getattr(comp, "logprobs", None)
    if not raw:
        return []
    return [float(step[tok].logprob) for step, tok in zip(raw, comp.token_ids)]


class RolloutWorker:
    """One backend plus the policy-version bookkeeping the trainer relies on.

    The rotation flag is the operational point from Chapter 32's weight-sync
    section, made into state you can assert on. A worker that serves half a
    batch from old weights and half from new has produced trajectories whose
    policy version is a lie, and every downstream correction assumes that
    version is honest. So: take the worker out of rotation, sync it, put it
    back — and refuse to generate while it is out.
    """

    def __init__(self, backend: RolloutBackend, worker_id: str = "w0") -> None:
        self.backend = backend
        self.worker_id = worker_id
        self.policy_version = 0
        self.in_rotation = True
        self.tokens_generated = 0

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        params: SamplingParams,
        *,
        token_budget: int | None = None,
        resume: Sequence[PartialRollout] | None = None,
    ) -> list[Completion]:
        if not self.in_rotation:
            raise RuntimeError(
                f"worker {self.worker_id} is out of rotation for a weight "
                "sync; generating now would attribute tokens to a policy "
                "version that did not produce them"
            )
        kwargs: dict[str, object] = {"token_budget": token_budget}
        if resume is not None:
            kwargs["resume"] = resume
        completions = self.backend.generate(prompts, params, **kwargs)  # type: ignore[arg-type]
        for c in completions:
            self.tokens_generated += len(c.token_ids)
            for i, v in enumerate(c.policy_versions):
                if v == 0 and self.policy_version:
                    c.policy_versions[i] = self.policy_version
        return completions

    def sync(self, state_dict: Mapping[str, object], version: int) -> None:
        """Atomically adopt ``state_dict`` and move to ``version``."""
        self.in_rotation = False
        try:
            self.backend.load_weights(state_dict)
            self.policy_version = version
            self.backend.policy_version = version
        finally:
            self.in_rotation = True


def build_backend(name: str, **kwargs: object) -> RolloutBackend:
    """Factory keyed on a config string, so the choice lives in YAML."""
    table = {
        "vllm": VLLMBackend,
        "sglang": SGLangBackend,
        "deterministic": DeterministicBackend,
    }
    if name not in table:
        raise ValueError(f"unknown rollout backend {name!r}; have {sorted(table)}")
    return table[name](**kwargs)  # type: ignore[arg-type, return-value]
