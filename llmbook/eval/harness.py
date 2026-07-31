"""The evaluation harness: five contracts, and pass@k derived.

Chapter 24 (Building a Reliable Evaluation Harness).

The temptation is to write a script per benchmark. It works for two and
collapses at six, because every script grows its own prompt handling, its own
extraction, and its own accumulator, and no two of them are quite the same.
The alternative is to fix a small number of interfaces and let each benchmark
supply *data* rather than code.

Five contracts carry the whole design.

**The task spec** is data: a dataset identifier with an explicit revision, the
split, a function from a row to a question, the gold key, the scoring mode,
the normalization, the extraction rule, and the split few-shot examples may be
drawn from. Two tasks that differ only in shot count are two task specs, not
one task with a parameter, because a shot count is part of what defines the
measurement.

**The model adapter** exposes exactly two methods: score a continuation given
a context, and generate given a prompt. Everything above it is model-agnostic,
which is what makes Chapter 25's baseline reproduction possible without
rewriting anything.

**The prompt builder** is pure, so the same inputs produce the same string and
the string can be asserted byte for byte.

**The per-item record** is the piece people leave out and the most important
one. The harness does not accumulate a running score. It writes a record per
item and the metric is computed from the records afterwards. That inversion
buys four things an accumulator cannot: you can bootstrap, you can fix an
extractor bug and recompute without re-running the model, you can audit a
surprising number by reading the twenty items around it, and you can compute
a second metric from the same run.

**The report row** is Chapter 25's fixed schema, in ``report.py``.

Two more things live here because they are properties of the harness rather
than of any one task: few-shot assembly as a pure function of
``(task_id, seed, k)``, and the unbiased ``pass@k`` estimator, derived below.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from llmbook.eval.extract import (
    ExtractorRegistry,
    NormalizationRules,
    default_registry,
)
from llmbook.eval.report import (
    Report,
    ReportRow,
    bootstrap_ci,
    paired_bootstrap_ci,
    row_from_items,
)
from llmbook.eval.scoring import (
    GenerativeResult,
    LogLikelihoodResult,
    ScoreTable,
    ScoringModeError,
    chance_floor,
)

Row = dict[str, Any]


# ---------------------------------------------------------------------------
# Contract 3: the prompt template, as a versioned artifact
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptTemplate:
    """A prompt template, versioned and hashed.

    Four fields, each of which has silently moved a score in a real
    evaluation.

    **Trailing whitespace is significant.** ``"Answer:"`` and ``"Answer: "``
    are different prompts. Under a byte-level BPE tokenizer, the leading-space
    convention means the model sees a different token for the first answer
    token depending on whether the space is already in the context or attached
    to the continuation. Under log-likelihood scoring this moves a
    multiple-choice accuracy by a point or more, and the direction depends on
    the tokenizer. That is why ``strip_trailing`` is an explicit flag rather
    than an accident of whoever wrote the string.

    **The separator between few-shot examples is part of the template.** One
    newline, two newlines, and a line of dashes are three different prompts.

    **The choice presentation is part of the template.** ``A.``, ``(A)`` and
    ``A)`` are three benchmarks wearing the same name.

    **The template is hashed**, so any change to any field changes the eval
    config hash and marks every result produced afterwards as belonging to a
    different measurement.
    """

    template_id: str  # "mmlu.mc.v3"
    context: str  # "{question}\n{choices}\nAnswer:"
    choice_prefix: str  # " {letter}. "
    shot_separator: str  # "\n\n"
    strip_trailing: bool = False

    def hash(self) -> str:
        """Content hash over the exact strings, whitespace included."""
        blob = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def render_choices(self, choices: Sequence[str]) -> str:
        """One line per choice, lettered, using this template's presentation."""
        return "\n".join(
            self.choice_prefix.format(letter=chr(ord("A") + i)) + choice
            for i, choice in enumerate(choices)
        )

    def render(self, question: str, choices: Sequence[str] | None = None) -> str:
        """Fill the context. ``{choices}`` is optional for open-answer tasks."""
        rendered = self.context.format(
            question=question,
            choices=self.render_choices(choices) if choices else "",
        )
        return rendered.rstrip() if self.strip_trailing else rendered

    def visible(self, text: str) -> str:
        """Render a prompt with whitespace made visible, for the checklist.

        Debugging-checklist item 3 of Chapter 25: print the first prompt of
        every task verbatim with whitespace visible, and expect it to match
        the template you recorded, including the trailing space or its
        absence.
        """
        return text.replace(" ", "\u00b7").replace("\n", "\\n\n")


MC_TEMPLATE = PromptTemplate(
    template_id="mc.letter.v1",
    context="{question}\n{choices}\nAnswer:",
    choice_prefix=" {letter}. ",
    shot_separator="\n\n",
)
QA_TEMPLATE = PromptTemplate(
    template_id="qa.open.v1",
    context="Question: {question}\nAnswer:",
    choice_prefix="",
    shot_separator="\n\n",
)


# ---------------------------------------------------------------------------
# Contract 2: the model adapter, two methods and no more
# ---------------------------------------------------------------------------


class ModelAdapter(Protocol):
    """Two methods. Everything above this is model-agnostic.

    Keeping the surface at two is what makes Chapter 25's baseline
    reproduction possible without rewriting anything: the same harness runs
    against your checkpoint, a Hugging Face model, or a hosted API.
    """

    name: str

    def score(self, context: str, continuation: str) -> float:
        """``sum log p(continuation | context)``, in nats."""
        ...

    def generate(self, prompt: str, params: dict[str, Any]) -> str:
        """Sample or greedily decode a continuation."""
        ...

    def effective_config(self) -> Any:
        """What the adapter *actually* did, not what it was asked to do."""
        ...


# ---------------------------------------------------------------------------
# Contract 1: the task spec, which is data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    """One measurement, fully specified.

    Attributes:
        task_id: ``"mmlu:abstract_algebra"``.
        dataset: Dataset identifier.
        revision: Dataset revision. A dataset without a revision is a moving
            benchmark.
        split: Split scored.
        shot_split: Split few-shot examples are drawn from. **Must not be the
            scored split**; drawing them from the test split is contamination
            you inflicted on yourself, and it produces beautiful numbers with
            no warning.
        n_shots: Few-shot count. Part of the identity of the measurement.
        shot_seed: Seed for selection and ordering. A five-shot score reported
            without its seed is not a number anyone can reproduce.
        template: The prompt template.
        mode: ``loglikelihood`` or ``generative``.
        normalization: Log-likelihood normalization, ignored for generative.
        extraction_id: Extractor name, ignored for log-likelihood.
        question_key: Row key holding the question text.
        choices_key: Row key holding the candidate list, for multiple choice.
        gold_key: Row key holding the answer, an index for multiple choice and
            a string for generative.
        sampling: Sampling parameters for generative scoring.
        metric: The name that goes in the report row.
    """

    task_id: str
    dataset: str
    revision: str
    split: str
    shot_split: str
    n_shots: int
    shot_seed: int
    template: PromptTemplate
    mode: str = "loglikelihood"
    normalization: str = "byte"
    extraction_id: str = "mc.letter.v1"
    question_key: str = "question"
    choices_key: str = "choices"
    gold_key: str = "answer"
    sampling: dict[str, Any] = field(default_factory=dict)
    metric: str = "acc"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Fail at construction rather than after an expensive run."""
        if self.mode not in ("loglikelihood", "generative"):
            raise ValueError(f"unknown scoring mode {self.mode!r}")
        if self.n_shots < 0:
            raise ValueError("n_shots cannot be negative")
        if self.n_shots > 0 and self.shot_split == self.split:
            raise ValueError(
                f"{self.task_id}: few-shot examples would be drawn from the "
                f"scored split {self.split!r}. That is contamination you "
                "inflicted on yourself; draw them from train or validation."
            )
        if self.mode == "generative" and not self.sampling:
            raise ValueError(
                f"{self.task_id}: generative scoring needs explicit sampling "
                "parameters; an unrecorded temperature is an unrecordable "
                "measurement"
            )

    def question(self, row: Row) -> str:
        return str(row[self.question_key])

    def choices(self, row: Row) -> list[str]:
        return [str(c) for c in row[self.choices_key]]

    def gold(self, row: Row) -> Any:
        return row[self.gold_key]

    def item_id(self, row: Row, index: int) -> str:
        """Stable per-item identifier: the row's own id, or its position."""
        for key in ("id", "item_id", "idx"):
            if key in row:
                return f"{self.task_id}#{row[key]}"
        return f"{self.task_id}#{index}"

    def assert_disjoint(self, shots: Sequence[Row], scored: Sequence[Row]) -> None:
        """Assert the few-shot examples do not appear among the scored items.

        In code rather than checked by eye, because "we accidentally showed
        the model the test items" is a bug that produces beautiful numbers and
        no warning.
        """
        shown = {self.question(r) for r in shots}
        overlap = [self.question(r) for r in scored if self.question(r) in shown]
        if overlap:
            raise ValueError(
                f"{self.task_id}: {len(overlap)} scored items also appear as "
                f"few-shot examples, e.g. {overlap[0][:80]!r}"
            )


# ---------------------------------------------------------------------------
# Few-shot assembly: a pure function of (task_id, seed, k)
# ---------------------------------------------------------------------------


def select_shots(
    task_id: str, pool: Sequence[Row], k: int, seed: int
) -> list[Row]:
    """Deterministic few-shot selection and ordering.

    Three properties of few-shot prompting make it a source of
    irreproducibility, and all three collapse into one requirement: the
    selection **and the ordering** must be a deterministic function of a seed
    you record.

    *Which examples*: drawing at random means a different draw gives a
    different score, sometimes by several points on a small benchmark.

    *In which order*: the order of in-context examples changes results
    measurably, and the effect is largest when the examples have labels,
    because a model can pick up a positional or recency bias from the ordering
    and apply it to the query.

    The task id is folded into the seed so two tasks sharing a shot pool do
    not receive the same examples in the same order, which would make their
    scores correlated in a way nobody accounted for.
    """
    if k <= 0:
        return []
    if k > len(pool):
        raise ValueError(
            f"{task_id}: asked for {k} shots from a pool of {len(pool)}"
        )
    mixed = int.from_bytes(
        hashlib.sha256(f"{task_id}:{seed}".encode()).digest()[:8], "little"
    )
    rng = random.Random(mixed)
    return rng.sample(list(pool), k)


def build_prompt(
    spec: TaskSpec,
    row: Row,
    seed: int | None = None,
    shot_pool: Sequence[Row] = (),
) -> str:
    """Turn a task spec, a row, and a seed into a prompt string.

    Pure: the same inputs produce the same string, so the string can be
    asserted byte for byte in a test rather than eyeballed in a log.
    """
    shots = select_shots(
        spec.task_id, shot_pool, spec.n_shots, spec.shot_seed if seed is None else seed
    )
    parts: list[str] = []
    for shot in shots:
        choices = (
            spec.choices(shot) if spec.choices_key in shot else None
        )
        rendered = spec.template.render(spec.question(shot), choices)
        answer = spec.gold(shot)
        if choices is not None and isinstance(answer, int):
            answer = chr(ord("A") + answer)
        parts.append(f"{rendered} {answer}")
    choices = spec.choices(row) if spec.choices_key in row else None
    parts.append(spec.template.render(spec.question(row), choices))
    return spec.template.shot_separator.join(parts)


# ---------------------------------------------------------------------------
# Contract 4: the per-item record
# ---------------------------------------------------------------------------


@dataclass
class ItemRecord:
    """Everything about one scored item, written before any metric exists.

    Attributes:
        item_id: Stable identifier.
        prompt: The exact prompt, so the measurement is reconstructible.
        pred: The prediction. ``None`` means unparseable, which is a third
            outcome and not a wrong answer.
        gold: The reference.
        mode: Scoring mode, carried per item so an aggregator cannot mix them.
        correct: Whether it was scored correct.
        raw: The raw generation, or ``None`` under log-likelihood scoring.
        logprobs: Per-candidate scores, or ``None`` under generative scoring.
            Exactly one of ``raw`` and ``logprobs`` is set; that is the two
            scoring paths visible in the record schema.
        contaminated: Whether the item exceeded the containment threshold.
        n_generated: Tokens produced, for generative items.
        truncated: Whether generation hit ``max_new_tokens``.
    """

    item_id: str
    prompt: str
    pred: Any
    gold: Any
    mode: str
    correct: bool = False
    raw: str | None = None
    logprobs: tuple[float, ...] | None = None
    contaminated: bool = False
    n_generated: int = 0
    truncated: bool = False

    @property
    def unparseable(self) -> bool:
        return self.pred is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_records(records: Iterable[ItemRecord], path: str | Path) -> int:
    """Append-friendly JSONL. The evidence a report points at."""
    n = 0
    with Path(path).open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
            n += 1
    return n


def read_records(path: str | Path) -> list[ItemRecord]:
    """Load records so a metric can be recomputed without the model."""
    out: list[ItemRecord] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                data = json.loads(line)
                if data.get("logprobs") is not None:
                    data["logprobs"] = tuple(data["logprobs"])
                out.append(ItemRecord(**data))
    return out


# ---------------------------------------------------------------------------
# The run loop
# ---------------------------------------------------------------------------


def run_task(
    model: ModelAdapter,
    spec: TaskSpec,
    rows: list[Row],
    *,
    shot_pool: Sequence[Row] = (),
    registry: ExtractorRegistry | None = None,
) -> list[ItemRecord]:
    """Score every row, writing a record per item and no running total.

    The ``if`` below is the only place the two scoring modes meet, and they
    meet by branching to disjoint code with no shared state, which is what
    ``tests/test_scoring_modes.py`` asserts. ``pred`` is allowed to be
    ``None``: that is how the unparseable bucket survives to the aggregator
    instead of being silently converted to a wrong answer.
    """
    reg = registry or default_registry()
    out: list[ItemRecord] = []
    for i, row in enumerate(rows):
        prompt = build_prompt(spec, row, seed=spec.shot_seed, shot_pool=shot_pool)
        if spec.mode == "loglikelihood":
            choices = spec.choices(row)
            scores = [model.score(prompt, c) for c in choices]
            pred = normalize_scores(scores, choices, spec.normalization)
            gold = spec.gold(row)
            out.append(
                ItemRecord(
                    item_id=spec.item_id(row, i),
                    prompt=prompt,
                    pred=pred,
                    gold=gold,
                    mode=spec.mode,
                    correct=pred == gold,
                    logprobs=tuple(scores),
                )
            )
        else:
            text = model.generate(prompt, spec.sampling)
            correct, pred = reg.score(spec.extraction_id, text, str(spec.gold(row)))
            out.append(
                ItemRecord(
                    item_id=spec.item_id(row, i),
                    prompt=prompt,
                    pred=pred,  # None if unparseable
                    gold=spec.gold(row),
                    mode=spec.mode,
                    correct=correct,
                    raw=text,
                    n_generated=len(text.split()),
                )
            )
    return out


def normalize_scores(
    scores: Sequence[float], choices: Sequence[str], how: str
) -> int:
    """Argmax over normalized log-likelihoods; returns the choice index.

    Raw summed log-likelihood is a length contest, because every term is
    negative. ``token`` divides by the candidate's token count and puts the
    tokenizer into the metric; ``byte`` divides by its UTF-8 byte count, which
    is a property of the text alone and therefore the only one of the three
    comparable across models with different tokenizers.

    ``pmi`` is not available here: it needs a second forward pass per
    candidate against an uninformative context, so it lives in
    ``scoring.score_choices`` where the model is in scope. Asking for it here
    raises rather than silently falling back, because a silent fallback to a
    different normalization is exactly the class of bug field six exists to
    catch.
    """
    if len(scores) != len(choices):
        raise ValueError("one score per choice")
    if how == "raw":
        values = list(scores)
    elif how == "token":
        values = [s / max(len(c.split()), 1) for s, c in zip(scores, choices)]
    elif how == "byte":
        values = [s / max(len(c.encode("utf-8")), 1) for s, c in zip(scores, choices)]
    elif how == "pmi":
        raise ValueError(
            "pmi normalization needs the model to score an uninformative "
            "context; use scoring.score_choices(..., normalization='pmi')"
        )
    else:
        raise ValueError(f"unknown normalization {how!r}")
    return max(range(len(values)), key=values.__getitem__)


def aggregate(
    records: Sequence[ItemRecord],
    *,
    benchmark: str,
    model: str,
    metric: str,
    shots: int,
    config_hash: str,
    seed: int = 0,
    n_boot: int = 10_000,
) -> ReportRow:
    """Build a report row from records. Metrics come from records, always."""
    if not records:
        raise ValueError(f"{benchmark}: no records to aggregate")
    modes = {r.mode for r in records}
    if len(modes) > 1:
        raise ScoringModeError(
            f"{benchmark}: records mix scoring modes {sorted(modes)}"
        )
    mode = modes.pop()
    per_item = [1.0 if r.correct else 0.0 for r in records]
    unparseable = (
        sum(r.unparseable for r in records) / len(records)
        if mode == "generative"
        else None
    )
    return row_from_items(
        per_item,
        benchmark=benchmark,
        model=model,
        metric=metric,
        scoring_mode=mode,
        shots=shots,
        config_hash=config_hash,
        contaminated=[r.contaminated for r in records],
        unparseable=unparseable,
        n_boot=n_boot,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# pass@k, derived
# ---------------------------------------------------------------------------


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem: n samples, c of them passing.

    Sample ``n >= k`` completions and let ``c`` be the number that pass. If
    you drew ``k`` of those ``n`` uniformly without replacement, all ``k``
    fail exactly when all ``k`` come from the ``n - c`` failing ones, so

        pass@k = 1 - C(n-c, k) / C(n, k)

    computed as the telescoped product to avoid overflowing the binomials.

    The plug-in alternative ``1 - (1 - c/n)^k`` is **biased downward**. Let
    ``f(p) = 1 - (1-p)^k``; its second derivative ``-k(k-1)(1-p)^(k-2)`` is
    negative for ``k >= 2``, so ``f`` is concave and Jensen gives
    ``E[f(p_hat)] <= f(p)``. The bias grows as ``n`` shrinks and ``k`` grows,
    which is exactly the regime people use it in.

    The guard on the first line is not an optimization: when ``n - c < k`` the
    binomial ``C(n-c, k)`` is zero, every draw of size ``k`` must include a
    passing sample, and the probability is exactly 1.
    """
    if k <= 0 or n <= 0:
        raise ValueError("n and k must be positive")
    if k > n:
        raise ValueError(f"cannot draw k={k} from n={n} samples")
    if c < 0 or c > n:
        raise ValueError(f"c={c} outside [0, n={n}]")
    if n - c < k:
        return 1.0  # fewer failures than draws
    idx = np.arange(n - c + 1, n + 1)  # (c,)
    return float(1.0 - np.prod(1.0 - k / idx))


def pass_at_k_plugin(n: int, c: int, k: int) -> float:
    """The biased estimator, kept so the bias can be measured.

    ``tests/test_pass_at_k.py`` asserts it is never above the unbiased value,
    which is Jensen's inequality turned into an assertion.
    """
    return float(1.0 - (1.0 - c / n) ** k)


def pass_at_k_corpus(
    n_and_c: Sequence[tuple[int, int]], k: int
) -> tuple[float, list[float]]:
    """``pass@k`` averaged over problems, plus the per-problem values.

    The per-problem list is returned because it is what the bootstrap
    resamples. Report ``n``, ``k``, and the sampling temperature together:
    pass@1 at temperature 0 and pass@1 at temperature 0.8 are different
    measurements and the second is usually lower.
    """
    per_problem = [pass_at_k(n, c, k) for n, c in n_and_c]
    if not per_problem:
        return 0.0, []
    return sum(per_problem) / len(per_problem), per_problem


# ---------------------------------------------------------------------------
# Prompt sensitivity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensitivityResult:
    """One benchmark under several equivalent templates.

    A benchmark score is a property of a model *and a prompt*. Everyone knows
    this and almost nobody measures it, which is how a three-point improvement
    gets published on top of a six-point prompt effect.

    Attributes:
        template_ids: The variants, in the order they were run.
        scores: Point estimate per variant.
        intervals: 95% interval per variant.
    """

    template_ids: tuple[str, ...]
    scores: tuple[float, ...]
    intervals: tuple[tuple[float, float], ...]

    @property
    def spread(self) -> float:
        """Max minus min. Compare your effect against this, not against zero."""
        return max(self.scores) - min(self.scores)

    @property
    def mean(self) -> float:
        return sum(self.scores) / len(self.scores)

    def resolves(self, effect: float) -> bool:
        """Whether an effect of this size is larger than the template spread.

        If it is not, you have not demonstrated it. Either the effect is not
        there or the benchmark cannot resolve it, and both conclusions are
        more useful than a claim.
        """
        return abs(effect) > self.spread


def prompt_sensitivity(
    per_template: dict[str, Sequence[float]],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> SensitivityResult:
    """Score one checkpoint under several equivalent templates.

    Write five templates a reasonable person would consider equivalent:
    reorder the instruction and the question, change ``Answer:`` to ``The
    answer is``, present choices as ``A.`` versus ``(A)``, add or remove a
    one-line task description, change the few-shot separator. Run all five on
    the same items with the same shot count and seed.

    A model whose score swings ten points across equivalent phrasings is
    telling you something real about *itself*, not only about your harness: it
    is brittle to surface form, which is a deployment property as much as a
    measurement artifact. Report it as a finding rather than sanding it away.
    """
    ids: list[str] = []
    scores: list[float] = []
    intervals: list[tuple[float, float]] = []
    for name, items in per_template.items():
        point, lo, hi = bootstrap_ci(
            np.asarray(items, dtype=float), n_boot=n_boot, seed=seed
        )
        ids.append(name)
        scores.append(point)
        intervals.append((lo, hi))
    return SensitivityResult(
        template_ids=tuple(ids),
        scores=tuple(scores),
        intervals=tuple(intervals),
    )


__all__ = [
    "MC_TEMPLATE",
    "QA_TEMPLATE",
    "GenerativeResult",
    "ItemRecord",
    "LogLikelihoodResult",
    "ModelAdapter",
    "NormalizationRules",
    "PromptTemplate",
    "Report",
    "ScoreTable",
    "SensitivityResult",
    "TaskSpec",
    "aggregate",
    "bootstrap_ci",
    "build_prompt",
    "chance_floor",
    "normalize_scores",
    "paired_bootstrap_ci",
    "pass_at_k",
    "pass_at_k_corpus",
    "pass_at_k_plugin",
    "prompt_sensitivity",
    "read_records",
    "run_task",
    "select_shots",
    "write_records",
]
