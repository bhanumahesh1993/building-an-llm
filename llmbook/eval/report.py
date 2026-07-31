"""Intervals, paired comparisons, and the report row schema.

Chapters 24 and 25. The resampling method is Efron's
(Annals of Statistics 9(1), 1979).

Every number an evaluation produces is an estimate from a finite sample, and
reporting it without an interval is reporting an opinion.

Start with why the interval is bigger than intuition suggests. For a benchmark
of ``n`` items scored right or wrong, accuracy is a mean of Bernoulli outcomes
with standard error ``sqrt(p(1-p)/n)``. At ``n = 1000`` and ``p = 0.5`` that is
1.58 percentage points, so a 95% interval is roughly plus or minus 3.1 points.
**On a thousand-item benchmark, a one-point difference is noise.** This single
calculation, done once, prevents more false claims than anything else in the
chapter, and :func:`normal_approx_halfwidth` is it.

For anything more complicated than a mean the standard error has no closed
form worth deriving, and the general tool is the **bootstrap**: the empirical
distribution of your ``n`` per-item results is your best estimate of the
population, so resample from it and watch how much the statistic moves. It
works for accuracy, pass@k, F1, a judge win rate — any statistic computable
from per-item records, which is the reason the per-item records exist.

The part most reports get wrong is comparison. You do not want two independent
intervals; you want an interval on the **difference**, and you get a much
tighter one by resampling the item indices **once** and evaluating both models
on that same resample. Item difficulty then cancels out of the difference. In
practice the paired interval is often half the width of the unpaired one,
which means it detects real differences the naive approach calls noise.

The discipline that follows is enforced here rather than left to intention:
:func:`comparison_table` **refuses to emit an improvement claim whose paired
95% interval spans zero**, and :func:`emit_markdown` refuses a table whose
rows do not all share one eval-config hash and one scoring mode.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_N_BOOT = 10_000

#: The report row schema, fixed by Chapter 25 and short enough to memorize.
REPORT_COLUMNS: tuple[str, ...] = (
    "benchmark",
    "n",
    "metric",
    "scoring mode",
    "shots",
    "score",
    "95% CI",
    "contamination %",
)


class ReportingError(RuntimeError):
    """Raised when a table would make a claim its own numbers do not support."""


def bootstrap_ci(
    per_item: np.ndarray, n_boot: int = DEFAULT_N_BOOT, seed: int = 0
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile interval for a per-item mean.

    Ten thousand resamples of a thousand items is a hundred million lookups,
    which NumPy does in under a second, so there is no cost argument for
    skipping it.
    """
    rng = np.random.default_rng(seed)
    n = per_item.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))  # (B, n)
    means = per_item[idx].mean(axis=1)  # (B,)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(per_item.mean()), float(lo), float(hi)


def paired_bootstrap_ci(
    a_items: np.ndarray,
    b_items: np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Interval on the *difference* ``a - b``, resampling the items once.

    Both models face the same hard items in every resample, so item difficulty
    cancels out of the difference. Use it whenever both models were evaluated
    on the same items, which is always, if the harness was built correctly.
    """
    if a_items.shape != b_items.shape:
        raise ValueError(
            f"paired bootstrap needs matched items: {a_items.shape} vs "
            f"{b_items.shape}. Unmatched items means the two models were not "
            "run on the same benchmark, and the pairing would be a lie."
        )
    rng = np.random.default_rng(seed)
    n = a_items.shape[0]
    idx = rng.integers(0, n, size=(n_boot, n))  # (B, n)
    d = (a_items[idx] - b_items[idx]).mean(axis=1)  # (B,)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(a_items.mean() - b_items.mean()), float(lo), float(hi)


def unpaired_bootstrap_ci(
    a_items: np.ndarray,
    b_items: np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Interval on a difference from two *independent* resamples.

    Here so the two can be compared. It is wider, it declares real
    improvements undetectable, and it is what you get by differencing two
    separately-reported intervals — which is what most published comparisons
    actually do.
    """
    rng = np.random.default_rng(seed)
    na, nb = a_items.shape[0], b_items.shape[0]
    ia = rng.integers(0, na, size=(n_boot, na))
    ib = rng.integers(0, nb, size=(n_boot, nb))
    d = a_items[ia].mean(axis=1) - b_items[ib].mean(axis=1)  # (B,)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(a_items.mean() - b_items.mean()), float(lo), float(hi)


def normal_approx_halfwidth(p: float, n: int, z: float = 1.96) -> float:
    """``z * sqrt(p(1-p)/n)``: the back-of-envelope interval half-width.

    Worth having next to the bootstrap because it is the version you can do in
    your head before someone finishes describing their result.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    return z * math.sqrt(max(p * (1.0 - p), 0.0) / n)


def spread(values: Sequence[float]) -> float:
    """Max minus min. The statistic a prompt-sensitivity study reports.

    An effect smaller than the spread across equivalent templates has not been
    demonstrated. Report the spread as its own column: a results table with a
    ``prompt spread`` column is unusual and immediately credible, and it is
    the honest answer to "why does your number differ from theirs".
    """
    if not values:
        return 0.0
    return max(values) - min(values)


@dataclass(frozen=True)
class ReportRow:
    """One benchmark, one model, with everything a reader needs to judge it.

    Attributes:
        benchmark: Task identifier.
        model: Which model produced it. Every baseline row must name a model
            *you ran*, never a citation.
        n: Item count.
        metric: ``acc``, ``acc_norm``, ``pass@1``, ``bpb``, ...
        scoring_mode: ``loglikelihood`` or ``generative``. Mandatory, because
            the two are different metrics in the same units.
        shots: Few-shot count.
        score: Point estimate.
        ci_low: 95% interval lower bound.
        ci_high: 95% interval upper bound.
        contamination: Fraction of items above the containment threshold, or
            ``None`` meaning **unknown** — the honest entry for a baseline
            whose training data is not public, which is nearly all of them.
            The asymmetry is itself informative and belongs in the table.
        clean_score: The metric recomputed over unflagged items only. If it
            agrees with ``score`` you have positive evidence memorization is
            not driving the number, which is worth far more than an assertion.
        unparseable: Extraction-failure rate, for generative rows.
        prompt_spread: Max-minus-min across equivalent templates, if measured.
        config_hash: The eval config every number in a table must share.
        saturated: Mark rather than drop a benchmark whose scores no longer
            track capability. Dropping it looks exactly like dropping the one
            you did badly on.
    """

    benchmark: str
    model: str
    n: int
    metric: str
    scoring_mode: str
    shots: int
    score: float
    ci_low: float
    ci_high: float
    contamination: float | None = None
    clean_score: float | None = None
    unparseable: float | None = None
    prompt_spread: float | None = None
    config_hash: str = ""
    saturated: bool = False

    @property
    def ci_halfwidth(self) -> float:
        return (self.ci_high - self.ci_low) / 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def cells(self) -> list[str]:
        """The eight columns of the fixed schema, as strings."""
        contam = (
            "unknown" if self.contamination is None else f"{self.contamination:.1%}"
        )
        return [
            self.benchmark + (" (saturated)" if self.saturated else ""),
            str(self.n),
            self.metric,
            self.scoring_mode,
            str(self.shots),
            f"{self.score:.3f}",
            f"[{self.ci_low:.3f}, {self.ci_high:.3f}]",
            contam,
        ]


def row_from_items(
    per_item: Sequence[float],
    *,
    benchmark: str,
    model: str,
    metric: str,
    scoring_mode: str,
    shots: int,
    config_hash: str,
    contaminated: Sequence[bool] | None = None,
    unparseable: float | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
) -> ReportRow:
    """Build a report row from per-item outcomes, with its interval.

    Aggregation from records, never a running accumulator. That inversion is
    what makes it possible to bootstrap, to fix an extractor and recompute
    without re-running the model, and to audit a surprising number by reading
    the twenty items around it.
    """
    arr = np.asarray(per_item, dtype=float)
    if arr.size == 0:
        raise ValueError(f"{benchmark}: no items to aggregate")
    score, lo, hi = bootstrap_ci(arr, n_boot=n_boot, seed=seed)

    contamination: float | None = None
    clean: float | None = None
    if contaminated is not None:
        flags = np.asarray(contaminated, dtype=bool)
        if flags.shape != arr.shape:
            raise ValueError("contamination flags must be per item")
        contamination = float(flags.mean())
        kept = arr[~flags]
        clean = float(kept.mean()) if kept.size else None

    return ReportRow(
        benchmark=benchmark,
        model=model,
        n=int(arr.size),
        metric=metric,
        scoring_mode=scoring_mode,
        shots=shots,
        score=score,
        ci_low=lo,
        ci_high=hi,
        contamination=contamination,
        clean_score=clean,
        unparseable=unparseable,
        config_hash=config_hash,
    )


@dataclass(frozen=True)
class Comparison:
    """A paired difference between two models on one benchmark.

    ``significant`` is the only thing anyone should read off this object, and
    it is false whenever the interval spans zero. The correct sentence in that
    case is "we could not distinguish them at this sample size", not "ours is
    slightly better".
    """

    benchmark: str
    model_a: str
    model_b: str
    n: int
    diff: float
    ci_low: float
    ci_high: float

    @property
    def significant(self) -> bool:
        return not (self.ci_low <= 0.0 <= self.ci_high)

    @property
    def claim(self) -> str:
        if not self.significant:
            return (
                f"{self.model_a} and {self.model_b} are indistinguishable on "
                f"{self.benchmark} at n={self.n} "
                f"(diff {self.diff:+.3f}, 95% CI "
                f"[{self.ci_low:+.3f}, {self.ci_high:+.3f}])"
            )
        better, worse = (
            (self.model_a, self.model_b)
            if self.diff > 0
            else (self.model_b, self.model_a)
        )
        return (
            f"{better} beats {worse} on {self.benchmark} by "
            f"{abs(self.diff):.3f} (95% CI "
            f"[{self.ci_low:+.3f}, {self.ci_high:+.3f}], n={self.n})"
        )


def compare(
    benchmark: str,
    model_a: str,
    a_items: Sequence[float],
    model_b: str,
    b_items: Sequence[float],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
) -> Comparison:
    """Paired bootstrap comparison of two models on the same items."""
    a = np.asarray(a_items, dtype=float)
    b = np.asarray(b_items, dtype=float)
    diff, lo, hi = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    return Comparison(
        benchmark=benchmark,
        model_a=model_a,
        model_b=model_b,
        n=int(a.size),
        diff=diff,
        ci_low=lo,
        ci_high=hi,
    )


@dataclass
class Report:
    """A set of rows that all share one eval config and one scoring mode.

    Attributes:
        rows: One per benchmark per model.
        comparisons: Paired differences, each of which must clear its own
            interval before it is allowed into the markdown.
        config_hash: Printed in the caption. **Two hashes means the table is
            not a comparison.**
        notes: Free text carried into the emitted document.
    """

    rows: list[ReportRow] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    config_hash: str = ""
    notes: list[str] = field(default_factory=list)

    def add(self, row: ReportRow) -> None:
        if self.config_hash and row.config_hash != self.config_hash:
            raise ReportingError(
                f"row {row.benchmark!r}/{row.model!r} was produced under eval "
                f"config {row.config_hash} but this report is "
                f"{self.config_hash}; two configurations cannot share a table"
            )
        if not self.config_hash:
            self.config_hash = row.config_hash
        self.rows.append(row)

    def add_comparison(self, cmp: Comparison, *, allow_null: bool = True) -> None:
        """Record a comparison. Set ``allow_null=False`` to require a finding.

        A null result is worth recording and worth printing; what is refused
        further down is *claiming an improvement* from one.
        """
        if not allow_null and not cmp.significant:
            raise ReportingError(
                "refusing to record an improvement claim whose paired 95% "
                f"interval spans zero: {cmp.claim}"
            )
        self.comparisons.append(cmp)

    def validate(self) -> None:
        """Everything the chapters require, checked before anything is emitted."""
        if not self.rows:
            raise ReportingError("report has no rows")
        hashes = {r.config_hash for r in self.rows}
        if len(hashes) > 1:
            raise ReportingError(
                f"report mixes eval configs {sorted(hashes)}; one hash per "
                "comparison table, or it is not a comparison"
            )
        modes = {r.scoring_mode for r in self.rows}
        if len(modes) > 1:
            raise ReportingError(
                f"report mixes scoring modes {sorted(modes)}; log-likelihood "
                "and generative scores are different metrics and must never "
                "appear in one table (Ch23, Ch25 field five)"
            )

    def markdown(self) -> str:
        return emit_markdown(self)

    def to_json(self) -> str:
        self.validate()
        payload = {
            "config_hash": self.config_hash,
            "columns": list(REPORT_COLUMNS),
            "rows": [r.to_dict() for r in self.rows],
            "comparisons": [asdict(c) for c in self.comparisons],
            "notes": self.notes,
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    def write(self, markdown_path: str | Path, json_path: str | Path) -> None:
        """Emit both, stamped with the config hash."""
        Path(markdown_path).write_text(self.markdown())
        Path(json_path).write_text(self.to_json() + "\n")


def emit_markdown(report: Report) -> str:
    """The fixed table, plus every claim the numbers actually support.

    Refuses to print an improvement claim whose paired interval spans zero.
    That is not fastidiousness: the alternative is a sentence that will not
    survive a re-run with a different seed, and someone will quote it.
    """
    report.validate()
    header = "| " + " | ".join(REPORT_COLUMNS) + " |"
    sep = "|" + "|".join(["---"] * len(REPORT_COLUMNS)) + "|"
    lines = [
        f"### Evaluation results (eval config `{report.config_hash}`)",
        "",
        header,
        sep,
    ]
    lines.extend("| " + " | ".join(r.cells()) + " |" for r in report.rows)

    clean = [r for r in report.rows if r.clean_score is not None]
    if clean:
        lines.extend(["", "**Clean-subset scores** (items below the "
                      "contamination threshold only):", ""])
        lines.extend(
            f"- `{r.benchmark}` full {r.score:.3f} / clean "
            f"{r.clean_score:.3f} (contamination "
            f"{(r.contamination or 0.0):.1%})"
            for r in clean
        )

    unparseable = [r for r in report.rows if r.unparseable]
    if unparseable:
        lines.extend(["", "**Unparseable rates**:", ""])
        lines.extend(
            f"- `{r.benchmark}`: {r.unparseable:.1%}" for r in unparseable
        )

    if report.comparisons:
        lines.extend(["", "**Paired comparisons** (bootstrap over items):", ""])
        for cmp in report.comparisons:
            marker = "" if cmp.significant else " *(not distinguishable)*"
            lines.append(f"- {cmp.claim}{marker}")

    if report.notes:
        lines.extend(["", "**Notes**:", ""])
        lines.extend(f"- {note}" for note in report.notes)

    lines.extend(
        [
            "",
            "Contamination is computed against this project's own corpus. "
            "`unknown` is the honest entry for a baseline whose training data "
            "is not public.",
            "",
        ]
    )
    return "\n".join(lines)


def comparison_table(
    report: Report, *, require_significant: bool = True
) -> str:
    """Markdown for the comparisons alone, with the refusal enforced.

    Args:
        report: Rows and comparisons.
        require_significant: Raise on any comparison whose interval spans
            zero. This is the default because the function's whole purpose is
            to produce the sentence someone will quote.
    """
    report.validate()
    if require_significant:
        weak = [c for c in report.comparisons if not c.significant]
        if weak:
            raise ReportingError(
                "refusing to emit a comparison table containing claims inside "
                "their own confidence intervals:\n  "
                + "\n  ".join(c.claim for c in weak)
            )
    lines = [
        "| benchmark | A | B | n | diff | 95% CI | distinguishable |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {c.benchmark} | {c.model_a} | {c.model_b} | {c.n} | "
        f"{c.diff:+.3f} | [{c.ci_low:+.3f}, {c.ci_high:+.3f}] | "
        f"{'yes' if c.significant else 'no'} |"
        for c in report.comparisons
    )
    return "\n".join(lines)
