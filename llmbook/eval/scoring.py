"""The two scoring modes, kept structurally incapable of meeting.

Chapter 23 (Evaluating Pretrained LMs), enforced in Chapter 25.

There are two entirely different ways to ask a language model which
multiple-choice option it prefers, they produce different numbers, and the
difference between them is larger than most of the model improvements you will
ever measure.

**Log-likelihood scoring** never asks the model to generate anything. For each
candidate you build context-plus-candidate, run one forward pass, and sum the
log-probabilities over the candidate's tokens only. The prediction is the
argmax. It is deterministic, it works on a base model that cannot follow an
instruction, and it always produces an answer, so there is no unparseable
bucket.

**Generative scoring** does what a user would do: build the prompt, generate
until a stop condition, extract an answer, normalize both sides, compare. It
is the only option for an open answer space and the only mode that measures
what you will deploy, and it brings four sources of variance log-likelihood
scoring simply does not have — sampling parameters, ``max_new_tokens``
truncation, stop sequences, and an extractor that is code with bugs.

> **Log-likelihood scoring measures the model's ranking of candidate
> continuations. Generative scoring measures the model's ability to produce a
> compliant answer and be right. They are not comparable, ever, in either
> direction, even on the same benchmark with the same model.**

That rule is why this module is shaped the way it is. The two paths share the
``ScoringMode`` name and *nothing else*: two disjoint functions, two disjoint
result types, no shared helper that both call, and a
:class:`ScoreTable` that raises if one table ever contains both.
``tests/test_scoring_modes.py`` asserts it.

The length trap in log-likelihood scoring is real and has four standard
answers, which are not interchangeable. Every term in the sum is negative, so
**raw summed log-likelihood is a length contest**: if one option is ``yes``
and another is ``it depends on the circumstances described above``, the short
one wins mechanically. Four normalizations of the same forward passes give
four different accuracies from one model on one benchmark. None is wrong. Only
one of them matches whatever number you are comparing against, and you cannot
tell which from a published table that does not say. This is field six of
Chapter 25's checklist.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

ScoringMode = Literal["loglikelihood", "generative"]
Normalization = Literal["raw", "token", "byte", "pmi"]

NORMALIZATIONS: tuple[str, ...] = ("raw", "token", "byte", "pmi")

#: The context used to estimate a candidate's unconditional likelihood under
#: PMI normalization. Deliberately uninformative: the point is to subtract the
#: model's prior preference for common strings, so the conditioning must carry
#: no information about the question.
PMI_CONTEXT = "Answer:"


class ScoringModeError(RuntimeError):
    """Raised when log-likelihood and generative results would be mixed."""


# ---------------------------------------------------------------------------
# Path 1: log-likelihood scoring. Nothing below this line is called by the
# generative path, and nothing above the generative section calls into it.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContinuationScore:
    """One candidate's log-likelihood under one context.

    Attributes:
        logprob: Summed ``log p(c_i | ctx, c_<i)`` over the candidate's tokens.
        n_tokens: Candidate length in tokens. Tokenizer-dependent, which is
            why token normalization is subtly tokenizer-dependent too.
        n_bytes: Candidate length in UTF-8 bytes. A property of the text
            alone, which is what makes byte normalization comparable across
            models with different tokenizers.
        unconditional: ``log p(c)`` under an uninformative context, or
            ``None`` when PMI normalization was not requested (it costs a
            second forward pass per candidate).
    """

    logprob: float
    n_tokens: int
    n_bytes: int
    unconditional: float | None = None

    def normalized(self, how: Normalization) -> float:
        if how == "raw":
            return self.logprob
        if how == "token":
            return self.logprob / max(self.n_tokens, 1)
        if how == "byte":
            return self.logprob / max(self.n_bytes, 1)
        if how == "pmi":
            if self.unconditional is None:
                raise ValueError(
                    "pmi normalization needs the unconditional log-probability; "
                    "score the candidates with pmi=True"
                )
            return self.logprob - self.unconditional
        raise ValueError(f"unknown normalization {how!r}")


@dataclass(frozen=True)
class LogLikelihoodResult:
    """The outcome of scoring one multiple-choice item by log-likelihood.

    There is no ``unparseable`` field and there never will be: argmax over
    finitely many candidates always produces an answer. That asymmetry with
    :class:`GenerativeResult` is the type system carrying the chapter's rule.
    """

    scores: tuple[ContinuationScore, ...]
    normalization: str
    pred_index: int
    gold_index: int

    @property
    def correct(self) -> bool:
        return self.pred_index == self.gold_index

    @property
    def mode(self) -> str:
        return "loglikelihood"

    @property
    def margin(self) -> float:
        """Normalized score of the prediction minus the runner-up.

        A margin near zero on most items means the benchmark is a coin flip
        for this model, which is the same information the chance floor gives
        you and arrives one step earlier.
        """
        vals = sorted(
            (s.normalized(self.normalization) for s in self.scores), reverse=True
        )
        return vals[0] - vals[1] if len(vals) > 1 else float("inf")


@torch.no_grad()
def continuation_logprob(
    model: torch.nn.Module,
    context_ids: Sequence[int],
    continuation_ids: Sequence[int],
    *,
    device: torch.device | str | None = None,
) -> float:
    """``sum_i log p(c_i | ctx, c_<i)`` for one candidate. One forward pass.

    The continuation's tokens are scored and the context's are not, which is
    the whole content of the function: build the full sequence, shift by one,
    and mask everything before the continuation.
    """
    if not continuation_ids:
        raise ValueError("cannot score an empty continuation")
    ids = torch.tensor(
        list(context_ids) + list(continuation_ids), dtype=torch.long
    ).unsqueeze(0)  # (1, C+K)
    if device is not None:
        ids = ids.to(device)
    out = model(ids[:, :-1])  # (1, C+K-1, V)
    logits = getattr(out, "logits", out)
    logprobs = F.log_softmax(logits.float(), dim=-1)  # (1, C+K-1, V)
    n_ctx = len(context_ids)
    # Position t of the shifted logits predicts token t+1 of `ids`, so the
    # continuation's first token is predicted at index n_ctx-1.
    target = ids[:, n_ctx:]  # (1, K)
    picked = logprobs[:, n_ctx - 1 :, :].gather(-1, target.unsqueeze(-1))  # (1, K, 1)
    return float(picked.sum())


@torch.no_grad()
def score_choices(
    model: torch.nn.Module,
    context: str,
    choices: Sequence[str],
    encode: Callable[[str], Sequence[int]],
    *,
    normalization: Normalization = "byte",
    gold_index: int = 0,
    pmi: bool = False,
    device: torch.device | str | None = None,
) -> LogLikelihoodResult:
    """Score every candidate continuation and take the argmax.

    ``len(choices)`` forward passes, one per candidate, plus one more each if
    ``pmi`` is set. No sampling, no extraction, no stop sequences: this path
    cannot produce an unparseable item and cannot be affected by a
    temperature.

    Args:
        model: Anything returning logits or a ``ModelOutput``.
        context: The prompt, exactly as built. Trailing whitespace is
            significant; see ``harness.PromptTemplate``.
        choices: Candidate continuations in the benchmark's own order.
        encode: Tokenizer callable.
        normalization: ``raw``, ``token``, ``byte`` or ``pmi``. Default
            ``byte`` because it is the only one comparable across tokenizers.
        gold_index: Index of the correct choice.
        pmi: Also compute each candidate's unconditional log-probability.
        device: Where to run.
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization {normalization!r}")
    if not choices:
        raise ValueError("need at least one choice")
    ctx_ids = encode(context)
    pmi_ids = encode(PMI_CONTEXT) if pmi or normalization == "pmi" else None

    scored: list[ContinuationScore] = []
    for choice in choices:
        cont_ids = encode(choice)
        lp = continuation_logprob(model, ctx_ids, cont_ids, device=device)
        uncond = None
        if pmi_ids is not None:
            uncond = continuation_logprob(model, pmi_ids, cont_ids, device=device)
        scored.append(
            ContinuationScore(
                logprob=lp,
                n_tokens=len(cont_ids),
                n_bytes=len(choice.encode("utf-8")),
                unconditional=uncond,
            )
        )

    values = [s.normalized(normalization) for s in scored]
    pred = max(range(len(values)), key=values.__getitem__)
    return LogLikelihoodResult(
        scores=tuple(scored),
        normalization=normalization,
        pred_index=pred,
        gold_index=gold_index,
    )


def rescore(result: LogLikelihoodResult, how: Normalization) -> LogLikelihoodResult:
    """Re-decide the argmax under a different normalization, no model needed.

    Four accuracies from one set of forward passes is the point of Chapter
    23's Exercise 3, and it is cheap precisely because the per-candidate
    scores were kept rather than collapsed into a boolean.
    """
    values = [s.normalized(how) for s in result.scores]
    pred = max(range(len(values)), key=values.__getitem__)
    return LogLikelihoodResult(
        scores=result.scores,
        normalization=how,
        pred_index=pred,
        gold_index=result.gold_index,
    )


def chance_floor(n_choices: int) -> float:
    """Accuracy of a model that knows nothing.

    Print it beside every multiple-choice result. A 124M base model scoring
    25.4 on a four-option benchmark has not failed; it has correctly reported
    that it has no measurable knowledge. **At-chance scores carry no
    information about the model**, and a day spent debugging a harness that
    reports 25.1 percent is a day spent on a working harness.
    """
    if n_choices < 1:
        raise ValueError("need at least one choice")
    return 1.0 / n_choices


# ---------------------------------------------------------------------------
# Path 2: generative scoring. Disjoint from everything above.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerativeResult:
    """The outcome of scoring one item by generating and extracting.

    Attributes:
        text: The model's raw output, kept so an extractor bug can be fixed
            and the metric recomputed without re-running the model.
        pred: The extracted answer, or ``None`` when extraction failed.
        gold: The reference answer.
        correct: Whether the normalized forms matched.
        n_generated: Tokens produced. Compare against ``max_new_tokens``: a
            run where many items hit the cap is a budget result wearing a
            capability result's clothes.
        truncated: Generation stopped at ``max_new_tokens`` rather than a stop
            sequence or EOS.
    """

    text: str
    pred: str | None
    gold: str
    correct: bool
    n_generated: int = 0
    truncated: bool = False

    @property
    def unparseable(self) -> bool:
        """Extraction failed. **This is a third outcome, not a wrong answer.**"""
        return self.pred is None

    @property
    def mode(self) -> str:
        return "generative"


def score_generation(
    text: str,
    gold: str,
    extractor: Callable[[str], str | None],
    equal: Callable[[str | None, str], bool],
    *,
    n_generated: int = 0,
    truncated: bool = False,
) -> GenerativeResult:
    """Extract an answer from generated text and compare it to the gold.

    Deliberately takes the text rather than the model: generation and scoring
    are separate steps, so the same generations can be re-scored under a fixed
    extractor in seconds. That separation is what makes an extraction bug a
    five-minute fix instead of a five-hour one.
    """
    pred = extractor(text)
    return GenerativeResult(
        text=text,
        pred=pred,
        gold=gold,
        correct=equal(pred, gold),
        n_generated=n_generated,
        truncated=truncated,
    )


def generative_accuracy(results: Sequence[GenerativeResult]) -> dict[str, float]:
    """Accuracy, unparseable rate, and accuracy over parseable items only.

    Three numbers rather than one. A benchmark with 12% unparseable outputs
    and 40% accuracy is a different situation from one with 0% unparseable and
    40%, and an aggregate that reports only the second number cannot tell you
    which you have.
    """
    if not results:
        return {"accuracy": 0.0, "unparseable_rate": 0.0, "accuracy_parsed": 0.0}
    n = len(results)
    parsed = [r for r in results if not r.unparseable]
    return {
        "accuracy": sum(r.correct for r in results) / n,
        "unparseable_rate": (n - len(parsed)) / n,
        "accuracy_parsed": (
            sum(r.correct for r in parsed) / len(parsed) if parsed else 0.0
        ),
        "truncation_rate": sum(r.truncated for r in results) / n,
    }


# ---------------------------------------------------------------------------
# The gate. This is the only place the two modes appear in one file scope, and
# its entire job is to refuse to let them appear in one table.
# ---------------------------------------------------------------------------


class ScoreTable:
    """A set of per-item outcomes that all came from one scoring mode.

    Adding a result of the other mode raises. That is the whole class. It
    exists because "never compare across modes" is a rule people agree with
    and then break by accident three months later, when a math benchmark
    scored generatively lands in the same markdown table as a cloze benchmark
    scored by log-likelihood and the row ordering makes it look like a subject
    effect.
    """

    def __init__(self, task_id: str, mode: ScoringMode) -> None:
        if mode not in ("loglikelihood", "generative"):
            raise ValueError(f"unknown scoring mode {mode!r}")
        self.task_id = task_id
        self.mode = mode
        self.results = []

    def add(self, result: LogLikelihoodResult | GenerativeResult) -> None:
        if result.mode != self.mode:
            raise ScoringModeError(
                f"table {self.task_id!r} is {self.mode} and this result is "
                f"{result.mode}; the two are different metrics reported in "
                "the same units and must never share a table (Ch23, Ch25 "
                "field five)"
            )
        self.results.append(result)

    @property
    def per_item(self) -> list[float]:
        """1.0/0.0 per item, which is what the bootstrap resamples."""
        return [1.0 if r.correct else 0.0 for r in self.results]

    @property
    def accuracy(self) -> float:
        return sum(self.per_item) / len(self.per_item) if self.results else 0.0

    def __len__(self) -> int:
        return len(self.results)


def assert_single_mode(tables: Sequence[ScoreTable]) -> str:
    """Raise unless every table in a comparison used the same mode.

    Returns the shared mode, so a caller can put it in the report's
    scoring-mode column, which Chapter 25 makes mandatory.
    """
    modes = {t.mode for t in tables}
    if len(modes) > 1:
        raise ScoringModeError(
            f"a comparison table mixes scoring modes {sorted(modes)}; "
            "log-likelihood and generative scores are different metrics"
        )
    return modes.pop() if modes else "loglikelihood"


# There is deliberately no helper that both paths call. ``score_choices``
# reaches ``continuation_logprob`` and nothing else; ``score_generation``
# reaches an extractor and a comparison and nothing else. If a refactor ever
# introduces a shared helper, the structural separation quietly becomes a
# convention, so ``tests/test_scoring_modes.py`` walks the two call graphs and
# asserts their intersection is empty.
