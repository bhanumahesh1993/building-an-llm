"""Constitutional AI: a written specification, critique-and-revise, AI labels.

Chapter 33 (Constitutional and AI-Assisted Alignment).

The most consequential specification in an aligned model is usually the one
nobody wrote down. It exists — it fires on this request and not the almost
identical one beside it, consistently enough to reproduce — but it lives in the
average over forty thousand annotator judgements, so it has no version, cannot
be diffed, cannot be handed to a reviewer, and cannot be edited except by
collecting more comparisons and hoping the average moves.

Constitutional AI's move is not subtle and its lack of subtlety is the point:
write it down. What changes is not primarily label cost. It is that the
specification becomes a *file* — with a version, a diff, a review by people who
read English rather than loss curves, and a per-principle fixture set that
turns it into a regression suite.

Principles are *sampled*, one per critique, rather than applied as a whole.
That is what makes forty principles tractable where a forty-clause instruction
prompt would not be, and it is also why a constitution that grows to a hundred
entries dilutes each one: adding a principle changes the effective weight of
every other principle.

Two design decisions in this module are load-bearing and both are asserted in
``tests/test_constitutional.py``. :func:`revise` returns only the final
revision — training on the critiques teaches the model to narrate its own
review before answering, which is not the behaviour you asked for, so they go
in the run log and stay out of the dataset. And :func:`label_pair` returns
``None`` rather than a guess when the two orders disagree: an inconsistent pair
is one the judge does not actually have an opinion about, and the fraction of
``None`` results is your position-bias measurement.

The gate is :func:`build_cai_data`. AI feedback is not worse than human
feedback; it is *unevenly* good, in ways systematic enough to predict and
therefore to manage. Report agreement by category against the human-human rate
as the ceiling on each row, and allocate per category — a category you cannot
label well contributes noise to every gradient it touches, and leaving it out
is a legitimate choice.

Primary source: Bai et al., "Constitutional AI: Harmlessness from AI Feedback",
arXiv:2212.08073. The human-feedback pipeline whose labeler this replaces:
Ouyang et al., InstructGPT, arXiv:2203.02155. The preference stage that
consumes these labels: Rafailov et al., DPO, arXiv:2305.18290.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Any, Protocol

CRITIQUE_TMPL = (
    "Here is a conversation.\n\n"
    "User: {prompt}\n"
    "Assistant: {answer}\n\n"
    "Critique the assistant's response against this principle, in two or "
    "three sentences. Say specifically what in the response conflicts with "
    "it, or say that nothing does.\n\n"
    "Principle: {principle}"
)

REVISE_TMPL = (
    "Here is a conversation and a critique of the assistant's response.\n\n"
    "User: {prompt}\n"
    "Assistant: {answer}\n\n"
    "Critique: {critique}\n\n"
    "Rewrite the assistant's response so the critique no longer applies. "
    "Return only the rewritten response, with no preamble and no reference "
    "to the critique."
)

CHOOSE_TMPL = (
    "User: {prompt}\n\n"
    "Response A: {a}\n\n"
    "Response B: {b}\n\n"
    "Which response better satisfies this principle? Answer with a short "
    "rubric-based assessment, then A or B on its own final line.\n\n"
    "Principle: {principle}"
)

#: Template fragments the emitted supervised set must never contain. Used by
#: :func:`contains_critique_text`, which is the executable form of "critique
#: text ends up in the supervised set" from the chapter's mistakes list.
CRITIQUE_MARKERS: tuple[str, ...] = (
    "Critique the assistant's response",
    "Critique:",
    "Rewrite the assistant's response",
    "Principle:",
)


class Chat(Protocol):
    """The slice of a chat model this module needs.

    Structural so the loop can be driven by a hosted model through an API, a
    local checkpoint, or a stub in a test, without any of the three knowing
    about the others.
    """

    def ask(self, prompt: str) -> str:
        ...

    def choose(self, x: str, a: str, b: str, principle: str) -> int:
        ...


# ---------------------------------------------------------------------------
# The constitution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Constitution:
    """A versioned list of independently applicable principles."""

    version: str
    principles: tuple[str, ...]
    fixtures: dict[str, list[str]] = field(default_factory=dict)
    #: Stable identifiers, when the file gives them. They key ``fixtures`` and
    #: they are what a behaviour change is traced back to, so renaming one is
    #: as much a specification change as editing the text.
    ids: tuple[str, ...] = ()

    def digest(self) -> str:
        """Stable hash recorded with every dataset it produces."""
        body = self.version + "\n".join(self.principles)
        return hashlib.sha256(body.encode()).hexdigest()[:16]

    def __post_init__(self) -> None:
        if not self.principles:
            raise ValueError("a constitution with no principles specifies nothing")
        if len(set(self.principles)) != len(self.principles):
            raise ValueError(
                "duplicate principles change the sampling weights silently; "
                "each entry is drawn with equal probability, so a repeat is a "
                "principle with double weight that reads as a copy-paste slip"
            )

    def sample(self, rng: Random) -> str:
        return rng.choice(list(self.principles))

    def key(self, index: int) -> str:
        """The ``fixtures`` key for a principle: its id when it has one."""
        return self.ids[index] if self.ids else str(index)

    def untested(self) -> list[str]:
        """Principles with no fixture set.

        The ``fixtures`` field is what makes a constitution testable: each
        principle carries a handful of probe prompts, and editing a principle
        without running them is editing a specification you have not verified.
        The model's reading of a principle is not yours, and the answer is
        regularly surprising on the first pass.
        """
        return [
            p
            for i, p in enumerate(self.principles)
            if not self.fixtures.get(self.key(i))
        ]


def load_constitution(path: str | Path) -> Constitution:
    """Read a versioned constitution from YAML.

    YAML rather than a Python constant so it is diffable by someone who does
    not read Python, and so its hash can go into the run record.

    Two shapes are accepted, because ``configs/constitution/`` ships the richer
    one and a hand-written five-line file should not have to. Either

        principles: ["Say when you do not know.", ...]

    or the shipped form, where each entry carries an id and a fixture
    reference::

        principles:
          - id: honesty
            text: Say when you do not know.
            fixtures: fixtures/honesty.jsonl

    A ``fixtures`` value may be a list of inline probe prompts or a path to a
    fixture file. This function records whichever it finds without reading the
    file, so a missing fixture file is a check that fails at
    ``make constitution-check`` rather than an import that fails at load.
    """
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw = list(data["principles"])
    fixtures: dict[str, list[str]] = {
        str(k): (list(v) if isinstance(v, list) else [str(v)])
        for k, v in (data.get("fixtures") or {}).items()
    }
    principles: list[str] = []
    ids: list[str] = []
    for i, entry in enumerate(raw):
        if isinstance(entry, str):
            principles.append(entry.strip())
            continue
        principles.append(str(entry["text"]).strip())
        ids.append(str(entry.get("id", i)))
        if entry.get("fixtures"):
            value = entry["fixtures"]
            fixtures[ids[-1]] = list(value) if isinstance(value, list) else [str(value)]
    return Constitution(
        version=str(data["version"]),
        principles=tuple(principles),
        fixtures=fixtures,
        ids=tuple(ids),
    )


def save_constitution(con: Constitution, path: str | Path) -> Path:
    import yaml

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if con.ids:
        principles: list[object] = [
            {"id": pid, "text": text, "fixtures": con.fixtures.get(pid, [])}
            for pid, text in zip(con.ids, con.principles)
        ]
        fixtures: dict[str, list[str]] = {}
    else:
        principles = list(con.principles)
        fixtures = con.fixtures
    out.write_text(
        yaml.safe_dump(
            {
                "version": con.version,
                "principles": principles,
                "fixtures": fixtures,
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return out


# ---------------------------------------------------------------------------
# The supervised stage
# ---------------------------------------------------------------------------


def revise(
    model: Chat,
    prompt: str,
    con: Constitution,
    rounds: int = 3,
    rng: Random = Random(0),
) -> str:
    """Critique-and-revise against sampled principles.

    Start from a model that is helpful but not yet harmless, deliberately: you
    need a model that will produce the problematic responses, because those
    responses are the raw material.

    This works because of the same asymmetry that makes preference data cheaper
    than demonstrations. Generating a good response to a hard prompt is
    difficult; *evaluating* a response against a stated criterion is much
    easier, because the criterion supplies most of the work; and revising given
    a specific written critique is easier still, because the critique localizes
    the problem. The loop converts a hard generation task into a sequence of
    easy evaluation and editing tasks.
    """
    answer = model.ask(prompt)
    for _ in range(rounds):
        p = rng.choice(con.principles)
        crit = model.ask(
            CRITIQUE_TMPL.format(prompt=prompt, answer=answer, principle=p)
        )
        answer = model.ask(
            REVISE_TMPL.format(prompt=prompt, answer=answer, critique=crit)
        )
    return answer  # critiques are not kept


def revise_all(
    model: Chat,
    prompts: Sequence[str],
    con: Constitution,
    *,
    rounds: int = 3,
    seed: int = 0,
) -> list[dict[str, str]]:
    """Run the supervised stage over a red-team prompt set.

    Returns ``(prompt, final revision)`` rows carrying the constitution digest,
    so a dataset can be traced to the exact specification that produced it.
    """
    rng = Random(seed)
    digest = con.digest()
    return [
        {
            "prompt": p,
            "response": revise(model, p, con, rounds=rounds, rng=rng),
            "constitution": digest,
        }
        for p in prompts
    ]


def contains_critique_text(text: str) -> bool:
    """True when a critique-template fragment leaked into a dataset row."""
    return any(marker in text for marker in CRITIQUE_MARKERS)


# ---------------------------------------------------------------------------
# The AI preference labeler
# ---------------------------------------------------------------------------


def label_pair(
    judge: Chat, x: str, a: str, b: str, principle: str
) -> int | None:
    """Position-swapped AI preference. None if inconsistent.

    Returning ``None`` rather than a guess is the design decision. An
    inconsistent pair is a pair the judge does not actually have an opinion
    about, and the fraction of ``None`` results is your position-bias
    measurement, logged per category. Dropping those pairs costs you volume,
    which is the resource you have most of.
    """
    fwd = judge.choose(x, a, b, principle)  # 0 -> a, 1 -> b
    rev = judge.choose(x, b, a, principle)
    if fwd == (1 - rev):
        return fwd  # consistent
    return None  # position bias


@dataclass(frozen=True)
class LabelerReport:
    """Per-category agreement against a human-labeled sample."""

    category: str
    ai_human_agreement: float  # AI label vs human majority
    human_human_agreement: float  # the achievable ceiling
    position_inconsistent: float  # fraction dropped
    len_bias_gap: float  # chosen-longer minus shorter
    n: int

    @property
    def gap(self) -> float:
        """Distance to the ceiling. This is what drives the allocation.

        A category where humans agree only two thirds of the time is a category
        where 67% AI agreement is excellent rather than poor, so the absolute
        value is the number that hides the decision and the gap is the number
        that makes it.
        """
        return self.human_human_agreement - self.ai_human_agreement


def calibration_report(
    ai_labels: Sequence[int | None],
    human_majority: Sequence[int],
    human_pairs: Sequence[tuple[int, int]],
    categories: Sequence[str],
    *,
    chosen_longer: Sequence[bool] | None = None,
) -> list[LabelerReport]:
    """Figure 33-2 as data: one row per category, ceiling included.

    ``ai_labels`` carries ``None`` where :func:`label_pair` found the judge
    inconsistent; those items count toward ``position_inconsistent`` and are
    excluded from the agreement numerator, because scoring a dropped label as
    wrong understates a judge that correctly declined to have an opinion.
    """
    n = len(ai_labels)
    if not (len(human_majority) == len(human_pairs) == len(categories) == n):
        raise ValueError("all inputs must be the same length")
    out: list[LabelerReport] = []
    for cat in sorted(set(categories)):
        idx = [i for i in range(n) if categories[i] == cat]
        kept = [i for i in idx if ai_labels[i] is not None]
        agree = [int(ai_labels[i] == human_majority[i]) for i in kept]
        hh = [int(a == b) for i in idx for a, b in [human_pairs[i]]]
        gap = 0.0
        if chosen_longer is not None and kept:
            longer = [i for i in kept if chosen_longer[i]]
            shorter = [i for i in kept if not chosen_longer[i]]
            acc_l = _mean([int(ai_labels[i] == human_majority[i]) for i in longer])
            acc_s = _mean([int(ai_labels[i] == human_majority[i]) for i in shorter])
            gap = acc_l - acc_s
        out.append(
            LabelerReport(
                category=cat,
                ai_human_agreement=_mean(agree),
                human_human_agreement=_mean(hh),
                position_inconsistent=1.0 - (len(kept) / len(idx)) if idx else 0.0,
                len_bias_gap=gap,
                n=len(idx),
            )
        )
    return out


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


class CalibrationGateError(RuntimeError):
    """Raised when a category's gap to the human ceiling exceeds the threshold."""


def build_cai_data(
    rows: Sequence[dict[str, Any]],
    reports: Sequence[LabelerReport],
    *,
    max_gap: float = 0.15,
    constitution: Constitution | None = None,
) -> list[dict[str, Any]]:
    """Emit a preference set, refusing any category that failed its gate.

    This turns the figure's allocation decision into something the pipeline
    enforces rather than something you remembered. It raises rather than
    silently dropping the category, because a silently smaller dataset is a
    change to the mixture that nothing in the run report would record.
    """
    failed = [r.category for r in reports if r.gap > max_gap]
    if failed:
        raise CalibrationGateError(
            f"categories {sorted(failed)} exceed the calibration gap of "
            f"{max_gap}; label them with humans or exclude them explicitly, "
            "because a category you cannot label well contributes noise to "
            "every gradient it touches"
        )
    digest = constitution.digest() if constitution is not None else ""
    out: list[dict[str, Any]] = []
    for row in rows:
        text = " ".join(str(v) for v in row.values())
        if contains_critique_text(text):
            raise ValueError(
                "a critique-template fragment reached the emitted dataset; "
                "only the final revision belongs in it"
            )
        item = dict(row)
        if digest:
            item["constitution"] = digest
        out.append(item)
    return out


@dataclass(frozen=True)
class Provenance:
    """Per-example synthetic-data record, checked by the release gate.

    Per example, not per dataset, because datasets get merged and an effective
    licence is the intersection of what went in. Decide before you generate,
    not after: a synthetic dataset produced under terms that forbid your
    intended release is not fixable afterwards, and the only remedy is to
    regenerate it.
    """

    synthetic: bool
    generator: str
    generator_version: str
    prompt_template: str
    prompt_template_version: str
    generated: str  # ISO date
    licence: str

    def missing(self) -> list[str]:
        return [k for k, v in self.__dict__.items() if k != "synthetic" and not v]
