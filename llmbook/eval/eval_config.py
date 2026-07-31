"""The ten-field comparability checklist, frozen and hashed.

Chapter 25 (Benchmarking Against Published Models).

**A benchmark score is not a property of a model. It is a property of a
triple: the model, the harness, and the configuration.** Change any element of
the third and the number moves, often by more than the difference anyone is
arguing about. Two scores produced under two configurations cannot be
subtracted.

The mechanism that turns this into a credibility problem needs nobody to lie.
Six defensible binary choices give 64 configurations; the expected maximum of
``n`` roughly-normal draws exceeds the mean by about ``sigma * sqrt(2 ln n)``,
and ``sqrt(2 ln 64) ~ 2.9``. So selecting the best of 64 defensible
configurations inflates a reported score by roughly three standard deviations
of the configuration spread. Chapter 24's prompt-sensitivity study gives you
that sigma for your own setup, and it is commonly two points or more.
**Incomparability is the default state, and honesty does not fix it. Only
running both models yourself does.**

This module implements the rule: two numbers may appear in the same comparison
table if and only if their configuration hashes are equal. The hash is taken
over sorted JSON, so field order cannot change it and a renamed field can.

The printable version of the checklist is Appendix B; the intent is that you
keep it beside the keyboard rather than in the book.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Literal

ScoringMode = Literal["loglikelihood", "generative"]
Normalization = Literal["raw", "token", "byte", "pmi"]

#: The fields whose mutation must change the hash. Named explicitly rather
#: than derived, so that adding a field to ``EvalConfig`` without deciding
#: whether it is comparability-relevant fails the test rather than the run.
COMPARABILITY_FIELDS: tuple[str, ...] = (
    "harness",
    "harness_commit",
    "task_id",
    "prompt_template_hash",
    "n_shots",
    "shot_seed",
    "chat_template_applied",
    "chat_template_hash",
    "scoring_mode",
    "normalization",
    "extraction_id",
    "sampling",
    "max_new_tokens",
    "stop",
    "dtype",
    "quantization",
    "batch_size",
    "tokenizer_id",
    "policy_hash",
)


@dataclass(frozen=True)
class EvalConfig:
    """Every field that can move a score. See Chapter 25.

    1. **Harness version.** Pin the commit hash, not the package version. Task
       definitions live next to the code, and a prompt template, few-shot
       split, or extraction regex can change in a commit carrying no version
       bump that means anything to you. Record ``git rev-parse HEAD``.
    2. **Prompt template.** The exact string, including trailing whitespace
       and newlines. ``"Answer:"`` and ``"Answer: "`` are different
       benchmarks: under a byte-level BPE tokenizer, whether the space lives
       in the context or at the start of the continuation changes which token
       the model is scored on.
    3. **Few-shot count, selection, and order, under a fixed seed.** Three
       separate things wearing one label, all three of which move the score.
    4. **Chat template applied or not.** The single most common error when
       benchmarking instruct models, and worth many points on MMLU. A decoder
       conditions on the rendered prefix, so an instruct model fed a
       base-model prompt is being asked to continue a distribution it was
       fine-tuned away from, and a base model fed a chat template is being
       asked to continue one it has never seen.
    5. **Scoring mode.** Log-likelihood and generative are two different
       metrics reported in the same units. Never compare across modes.
    6. **Normalization.** Raw summed log-likelihood systematically prefers
       short options, because every term is negative. Token normalization
       removes the length penalty and puts the tokenizer into the metric;
       byte normalization uses a denominator that is a property of the text
       alone, which is why it is the only one comparable across models with
       different tokenizers. ``pmi`` subtracts the option's unconditional
       log-probability.
    7. **Answer extraction and normalization rules**, and specifically the
       ``\\boxed{}`` policy: two harnesses differing only on whether they
       strip it produce two very different GSM8K numbers, and the difference
       is roughly "every item the model got right".
    8. **Sampling parameters.** Greedy or a temperature, ``max_new_tokens``,
       and the stop sequences. A ``max_new_tokens`` too small for a model that
       reasons before answering lands correct answers in the unparseable
       bucket, which looks like a capability result and is a budget result.
    9. **Numerics.** dtype, quantization, batch size, and padding. Batch size
       surprises people: a batched forward reduces in a different order and
       pads differently, and the results are not bitwise identical. Harmless
       in training, not harmless when the whole claim is two points.
    10. **Tokenizer.** It decides what the prompt actually is and what
        ``|c|_tok`` is. Record its identifier *and revision*.

    ``policy_hash`` is Chapter 26's addition: a safety score is only
    interpretable next to the policy it was measured against, so the policy
    file's hash belongs beside the harness commit for exactly the same reason
    the other ten fields do. It is empty for capability evaluations.
    """

    harness: str  # "lighteval"
    harness_commit: str  # 40-char sha, not a version
    task_id: str  # "mmlu:abstract_algebra"
    prompt_template_hash: str  # exact string, incl. whitespace
    n_shots: int
    shot_seed: int
    chat_template_applied: bool
    chat_template_hash: str | None
    scoring_mode: str  # "loglikelihood" | "generative"
    normalization: str  # "raw" | "token" | "byte" | "pmi"
    extraction_id: str  # rule set, incl. \boxed{} policy
    sampling: str  # "greedy" | "T=0.8,top_p=0.95"
    max_new_tokens: int
    stop: tuple[str, ...]
    dtype: str  # "bf16"
    quantization: str | None
    batch_size: int
    tokenizer_id: str  # repo id + revision
    policy_hash: str = ""  # Ch26: safety policy file, "" if not a safety run

    def __post_init__(self) -> None:
        if self.scoring_mode not in ("loglikelihood", "generative"):
            raise ValueError(f"unknown scoring_mode {self.scoring_mode!r}")
        if self.normalization not in ("raw", "token", "byte", "pmi"):
            raise ValueError(f"unknown normalization {self.normalization!r}")
        if self.scoring_mode == "generative" and self.max_new_tokens <= 0:
            raise ValueError("generative scoring needs max_new_tokens > 0")
        if len(self.harness_commit) < 7:
            raise ValueError(
                "harness_commit must be a commit hash, not a version string: "
                "a released version tells you which code ran, a commit tells "
                "you which benchmark ran"
            )

    def hash(self) -> str:
        """Stable content hash; any field change changes it."""
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def to_json(self) -> str:
        """Canonical serialization. Two comparable configs are byte-identical."""
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown EvalConfig keys: {sorted(unknown)}")
        payload = dict(data)
        if "stop" in payload:
            payload["stop"] = tuple(payload["stop"])
        return cls(**payload)

    @classmethod
    def from_json(cls, blob: str) -> EvalConfig:
        return cls.from_dict(json.loads(blob))

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvalConfig:
        """Load ``configs/eval/*.yaml``; an ``eval:`` top key is unwrapped."""
        import yaml

        data = yaml.safe_load(Path(path).read_text()) or {}
        if "eval" in data and isinstance(data["eval"], dict):
            data = data["eval"]
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n")

    def replace(self, **changes: Any) -> EvalConfig:
        """A modified copy. Frozen, so this is the only way to vary a field."""
        return replace(self, **changes)

    def is_comparable_to(self, other: EvalConfig) -> bool:
        return self.hash() == other.hash()

    def differing_fields(self, other: EvalConfig) -> list[str]:
        """Which fields make two configs incomparable.

        The point of naming them is that "the numbers differ" is not a finding
        and "chat_template_applied differs" is. Chapter 25 Exercise 2 asks you
        to attribute every cross-harness disagreement to a specific field, and
        this is the function that does it.
        """
        mine, theirs = asdict(self), asdict(other)
        return [k for k in COMPARABILITY_FIELDS if mine.get(k) != theirs.get(k)]

    def summary(self) -> str:
        return (
            f"{self.task_id} [{self.hash()}]  {self.harness}"
            f"@{self.harness_commit[:8]}  {self.scoring_mode}/"
            f"{self.normalization}  {self.n_shots}-shot(seed {self.shot_seed})"
            f"  chat={self.chat_template_applied}  {self.dtype}"
            f"  bs={self.batch_size}"
        )


def template_hash(*parts: str) -> str:
    """Hash a prompt template's exact strings, whitespace included.

    Taken over the parts joined by a NUL byte rather than concatenated, so
    that ``("Answer:", " ")`` and ``("Answer: ", "")`` do not collide — which
    is precisely the distinction field two exists to preserve.
    """
    blob = "\x00".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def file_hash(path: str | Path) -> str:
    """Hash a file's bytes. Used for policy files and chat templates."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class ConfigMismatch(RuntimeError):
    """Raised when a model was not run under the configuration it claims.

    Carries both hashes and the differing field names, because "mismatch" on
    its own sends someone diffing two YAML files by eye.
    """

    def __init__(
        self, model: str, want: str, got: str, differing: Sequence[str] = ()
    ) -> None:
        self.model = model
        self.want = want
        self.got = got
        self.differing = tuple(differing)
        detail = (
            f" (differing: {', '.join(self.differing)})" if self.differing else ""
        )
        super().__init__(
            f"{model!r} ran under eval config {got} but the comparison "
            f"requires {want}{detail}"
        )


def default_config(
    task_id: str,
    *,
    harness: str = "llmbook",
    harness_commit: str = "0" * 40,
    scoring_mode: ScoringMode = "loglikelihood",
    normalization: Normalization = "byte",
    n_shots: int = 5,
    shot_seed: int = 1234,
) -> EvalConfig:
    """A filled-in config for the book's own harness.

    ``normalization="byte"`` is the default because it is the only one of the
    three that is comparable across models with different tokenizers, for the
    same reason bits per byte is in Chapter 23.
    """
    return EvalConfig(
        harness=harness,
        harness_commit=harness_commit,
        task_id=task_id,
        prompt_template_hash=template_hash(""),
        n_shots=n_shots,
        shot_seed=shot_seed,
        chat_template_applied=False,
        chat_template_hash=None,
        scoring_mode=scoring_mode,
        normalization=normalization,
        extraction_id="mc.letter.v1",
        sampling="greedy",
        max_new_tokens=256,
        stop=("\n\n",),
        dtype="fp32",
        quantization=None,
        batch_size=1,
        tokenizer_id="llmbook-bpe@v1",
    )
