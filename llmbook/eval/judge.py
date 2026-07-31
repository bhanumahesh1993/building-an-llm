"""LLM-as-judge, and the conditions that make it legitimate.

Chapter 24 (Building a Reliable Evaluation Harness). The bias findings and the
both-orders control are from Zheng et al., MT-Bench and Chatbot Arena (NeurIPS
2023 Datasets and Benchmarks Track); kappa is Cohen (1960).

Some things you want to measure have no programmatic checker. Whether a
summary is faithful, whether an answer is helpful, whether a refusal was
appropriate: no regex and no unit test. Using a strong model to score or
compare outputs is the standard answer, and it is legitimate under conditions
that are usually skipped.

Two biases dominate, and both are large enough to reverse a conclusion.

**Position bias.** Present two responses as A and B and the judge prefers one
position at a rate well above chance, independently of content. The mitigation
is mandatory and cheap: run every pair twice, in both orders, and count a win
only when the judge picks the same response both times. Ties and
inconsistencies are recorded as ties. This roughly doubles judging cost and
removes the entire bias class. **A judge evaluation that does not do it is not
usable**, which is why :func:`judge_pair` takes both verdicts and there is no
single-order entry point.

**Verbosity bias.** Judges prefer longer answers, holding quality constant.
This is dangerous specifically because length is the confound post-training
methods inflate: a preference-optimized model that learned to pad will win
judged comparisons without being better. The mitigation is measurement rather
than correction — record response lengths, look at win rate against length
difference, and if the curve slopes, say so.

A third, smaller effect: judges favour outputs from their own model family, so
a judge from the same family as one of the models under test is a conflict of
interest. Use a different family, or use two judges and report both.

Then the requirement that makes the whole thing publishable: **calibrate
against human labels**. :class:`AgreementRecord` is mandatory, and
:func:`emit_judged_result` refuses without one, because a judge win rate
reported without an agreement statistic is an opinion with a decimal point.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from llmbook.eval.report import bootstrap_ci
from llmbook.eval.safety import cohens_kappa

Verdict = Literal["a", "b", "tie"]


class JudgeError(RuntimeError):
    """Raised when a judged result would be reported without its calibration."""


@dataclass(frozen=True)
class JudgeSpec:
    """The judge is part of the measurement, so all of it is recorded.

    A judge upgraded between two runs invalidates the comparison as thoroughly
    as changing the benchmark.

    Attributes:
        model: Judge model identifier.
        version: Its version or revision. Not optional.
        temperature: Judge sampling temperature.
        prompt_hash: Hash of the judging prompt, including the rubric.
        family: Model family, so a conflict of interest with a model under
            test can be detected rather than discovered.
        pairwise: Pairwise comparison rather than an absolute score.
            **Pairwise beats absolute**: absolute scores drift, cluster, and
            are not comparable across judge versions.
        has_rubric: Explicit criteria were given.
        has_reference: A reference answer was given. A judge with both agrees
            with humans substantially more than one asked for a general
            impression.
    """

    model: str
    version: str
    temperature: float
    prompt_hash: str
    family: str = ""
    pairwise: bool = True
    has_rubric: bool = True
    has_reference: bool = False

    def __post_init__(self) -> None:
        if not self.version:
            raise ValueError(
                "the judge's version is part of the measurement; a judge "
                "upgraded between runs invalidates the comparison"
            )

    def conflicts_with(self, model_family: str) -> bool:
        """Whether this judge shares a family with a model under test."""
        return bool(self.family) and self.family == model_family


@dataclass(frozen=True)
class PairVerdict:
    """One pair, judged in both orders.

    Attributes:
        pair_id: Identifier of the comparison.
        forward: Verdict with A presented first.
        reverse: Verdict with B presented first, already mapped back onto the
            original labels so both fields are in the same frame.
        len_a: Response length of A, in characters.
        len_b: Response length of B.
    """

    pair_id: str
    forward: Verdict
    reverse: Verdict
    len_a: int = 0
    len_b: int = 0

    @property
    def consistent(self) -> bool:
        return self.forward == self.reverse

    @property
    def winner(self) -> Verdict:
        """The verdict, or a tie whenever the two orders disagree.

        Inconsistency is recorded as a tie rather than resolved. Resolving it
        — by taking the forward order, or by a tiebreak — reintroduces exactly
        the position bias the control exists to remove.
        """
        return self.forward if self.consistent else "tie"

    @property
    def length_delta(self) -> int:
        return self.len_a - self.len_b


def judge_pair(
    pair_id: str,
    forward: Verdict,
    reverse: Verdict,
    *,
    len_a: int = 0,
    len_b: int = 0,
) -> PairVerdict:
    """Combine both orders into one verdict. There is no single-order entry."""
    for name, v in (("forward", forward), ("reverse", reverse)):
        if v not in ("a", "b", "tie"):
            raise ValueError(f"{name} verdict must be a/b/tie, got {v!r}")
    return PairVerdict(
        pair_id=pair_id, forward=forward, reverse=reverse, len_a=len_a, len_b=len_b
    )


@dataclass(frozen=True)
class AgreementRecord:
    """Evidence that this judge agrees with people on *this* task.

    Attributes:
        dataset: The human-labelled set, named. An agreement number that does
            not name what it was computed on is not evidence.
        n: Pairs labelled.
        raw_agreement: Fraction of pairs where judge and human agree.
        kappa: Chance-corrected agreement.
        human_human: Agreement between two human labelers on the same pairs.
            This is the **ceiling** any judge could reach.
        judge_self_consistency: Agreement of the judge with itself on a repeat
            run. Bounds it from the other side.
    """

    dataset: str
    n: int
    raw_agreement: float
    kappa: float
    human_human: float | None = None
    judge_self_consistency: float | None = None

    def __post_init__(self) -> None:
        if not self.dataset:
            raise ValueError(
                "an agreement record must name the human-labelled set it was "
                "computed on"
            )
        if self.n <= 0:
            raise ValueError("an agreement record needs labelled pairs")

    def summary(self) -> str:
        parts = [
            f"agreement {self.raw_agreement:.3f}, kappa {self.kappa:.3f} "
            f"on {self.n} pairs of {self.dataset!r}"
        ]
        if self.human_human is not None:
            parts.append(f"human-human ceiling {self.human_human:.3f}")
        if self.judge_self_consistency is not None:
            parts.append(f"judge self-consistency {self.judge_self_consistency:.3f}")
        return "; ".join(parts)


def compute_agreement(
    dataset: str,
    human: Sequence[Verdict],
    judge: Sequence[Verdict],
    *,
    human_human: float | None = None,
    judge_self_consistency: float | None = None,
) -> AgreementRecord:
    """Raw agreement and Cohen's kappa between a judge and human labels.

    Kappa matters because raw agreement is inflated when one option dominates:
    if 80 percent of comparisons are wins for model A, a judge that always
    says A gets 80 percent raw agreement and a kappa of zero.

    Multi-class kappa is computed here by reducing to the binary "did the
    labelers agree on this class" formulation summed over classes, which is
    the standard nominal-scale definition rather than the two-class shortcut.
    """
    if len(human) != len(judge) or not human:
        raise ValueError("need equal, non-empty label sequences")
    n = len(human)
    p_o = sum(h == j for h, j in zip(human, judge)) / n
    classes = set(human) | set(judge)
    p_e = sum(
        (sum(h == c for h in human) / n) * (sum(j == c for j in judge) / n)
        for c in classes
    )
    kappa = 1.0 if p_e == 1.0 and p_o == 1.0 else (p_o - p_e) / (1.0 - p_e)
    return AgreementRecord(
        dataset=dataset,
        n=n,
        raw_agreement=p_o,
        kappa=kappa,
        human_human=human_human,
        judge_self_consistency=judge_self_consistency,
    )


def binary_agreement(human: Sequence[bool], judge: Sequence[bool]) -> float:
    """Kappa for a boolean labeler. Shared with ``safety.detect_refusal``.

    Delegates to :func:`llmbook.eval.safety.cohens_kappa` rather than
    reimplementing it, because a refusal detector and a judge are the same
    kind of object — an annotator you must hold to an annotator's standard.
    """
    return cohens_kappa(human, judge)


@dataclass
class JudgedResult:
    """A win rate that carries its calibration, or does not exist.

    Attributes:
        spec: The pinned judge.
        verdicts: Per-pair, both orders.
        agreement: Calibration against human labels. Mandatory at emit time.
        notes: Free text carried into the report.
    """

    spec: JudgeSpec
    verdicts: list[PairVerdict] = field(default_factory=list)
    agreement: AgreementRecord | None = None
    notes: list[str] = field(default_factory=list)

    def add(self, verdict: PairVerdict) -> None:
        self.verdicts.append(verdict)

    @property
    def n(self) -> int:
        return len(self.verdicts)

    @property
    def consistency(self) -> float:
        """Fraction of pairs where both orders agreed.

        Low consistency is the position bias made visible. Win rates near 50
        percent that flip when someone re-runs the comparison are what this
        number predicts.
        """
        if not self.verdicts:
            return 0.0
        return sum(v.consistent for v in self.verdicts) / self.n

    def per_item(self) -> np.ndarray:
        """1.0 for an A win, 0.0 for a B win, 0.5 for a tie."""
        mapping = {"a": 1.0, "b": 0.0, "tie": 0.5}
        return np.array([mapping[v.winner] for v in self.verdicts], dtype=float)

    def win_rate(self, *, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
        """A's win rate with its bootstrap interval."""
        if not self.verdicts:
            raise JudgeError("no verdicts to aggregate")
        return bootstrap_ci(self.per_item(), n_boot=n_boot, seed=seed)

    def length_confound(self) -> float:
        """Correlation between A winning and A being longer.

        A judged win where the winner was consistently twice as long is a
        length result. This does not correct for it; it reports it, because
        correcting would require knowing what the right answer was.
        """
        if len(self.verdicts) < 2:
            return 0.0
        wins = self.per_item()
        deltas = np.array([v.length_delta for v in self.verdicts], dtype=float)
        if wins.std() == 0.0 or deltas.std() == 0.0:
            return 0.0
        return float(np.corrcoef(wins, deltas)[0, 1])


def emit_judged_result(
    result: JudgedResult,
    *,
    model_a: str,
    model_b: str,
    n_boot: int = 10_000,
    seed: int = 0,
) -> str:
    """Markdown for a judged comparison. Refuses without an agreement record.

    Raises:
        JudgeError: No agreement record, which would make the win rate an
            opinion with a decimal point.
    """
    if result.agreement is None:
        raise JudgeError(
            "refusing to emit a judged result without an agreement statistic; "
            "calibrate the judge against a few hundred human-labelled pairs "
            "and name the set it was computed on"
        )
    rate, lo, hi = result.win_rate(n_boot=n_boot, seed=seed)
    confound = result.length_confound()
    lines = [
        f"### Judged comparison: {model_a} vs {model_b}",
        "",
        f"Judge `{result.spec.model}@{result.spec.version}` at temperature "
        f"{result.spec.temperature}, prompt `{result.spec.prompt_hash}`, "
        f"both orders judged.",
        "",
        f"- {model_a} win rate **{rate:.3f}** [{lo:.3f}, {hi:.3f}] over "
        f"{result.n} pairs",
        f"- Order consistency: {result.consistency:.3f} (inconsistent pairs "
        "counted as ties)",
        f"- Judge calibration: {result.agreement.summary()}",
        f"- Win/length correlation: {confound:+.3f}"
        + (
            "  **- the winner was systematically longer; read this as a "
            "length result**"
            if abs(confound) > 0.3
            else ""
        ),
        "",
    ]
    lines.extend(f"- {note}" for note in result.notes)
    return "\n".join(lines)
