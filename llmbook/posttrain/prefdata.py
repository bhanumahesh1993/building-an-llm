"""Preference pairs: schema, agreement, length bias, and the shortcut report.

Chapter 28 (Preference Data).

Everything downstream of this file is an optimizer that will faithfully amplify
whatever is in here, so the diagnostics run *before* the data is used, not
after. Three of them decide how to read every number in Chapters 29 through 31.

**The label ceiling.** Two annotators who each report the true preference with
probability ``q`` agree with probability ``q^2 + (1-q)^2``. Invert that and you
have ``q``, which is exactly the accuracy an oracle would score against these
labels — a model that knew the truth on every pair would still be marked wrong
where the label is wrong. A reward-model accuracy without the ceiling printed
beside it is uninterpretable in both directions: 75% against ``q = 0.83`` is a
good model that looks mediocre, and 92% against the same labels is a shortcut.

**Length bias.** ``p_chosen_longer`` near 0.5 means length is not carrying the
labels. Above about 0.6 it is, and the gap from 0.5 is roughly how much of a
future reward model's accuracy a character counter could have supplied.

**The shortcut report.** Any feature that correlates with the label and is
cheaper to compute than the true target will be learned first and exploited
hardest. Preference data is the cheapest point in the pipeline to enumerate
those features, which is what :func:`shortcut_report` does.

Primary sources: Ouyang et al., InstructGPT, arXiv:2203.02155 (pairwise
comparison as the labeling primitive); Cohen, "A Coefficient of Agreement for
Nominal Scales", Educational and Psychological Measurement 20(1), 1960 (kappa);
Shannon, "A Mathematical Theory of Communication", BSTJ 1948 (the binary
symmetric channel that prices one label); Meng et al., SimPO, arXiv:2405.14734
(length-normalized objectives as the structural mitigation).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    """One preference pair, with the provenance diagnostics need.

    Four of these eleven fields exist only for auditing, and they are the four
    people drop. Without ``labeler`` you cannot compute per-annotator agreement
    or find the one labeler doing something different. Without ``labeler_kind``
    you cannot separate the human-labeled slice Chapter 29 needs as its
    held-out set. Without ``guideline_hash`` you cannot tell that the guideline
    changed on a Tuesday. And without ``order_swapped`` you cannot tell whether
    the position-bias control was ever run, which for model-labeled data is the
    difference between usable and not.
    """

    prompt: str
    chosen: str
    rejected: str
    source: str  # "on-policy" | dataset id
    chosen_model: str  # which model produced it
    rejected_model: str
    labeler: str  # annotator id or judge id
    labeler_kind: str  # "human" | "model"
    margin: float | None  # rating gap, if the labeler gave one
    guideline_hash: str  # which guideline version applied
    order_swapped: bool  # was the position-bias control run
    category: str = "general"  # per-category agreement needs this

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> Pair:
        data = json.loads(line)
        missing = {f for f in _PAIR_FIELDS if f not in data} - {"category"}
        if missing:
            raise ValueError(
                f"pair is missing provenance fields {sorted(missing)}; a null "
                "column means a preprocessing step dropped provenance"
            )
        return cls(**{k: data[k] for k in _PAIR_FIELDS if k in data})


_PAIR_FIELDS = tuple(Pair.__dataclass_fields__)


def write_pairs(pairs: Iterable[Pair], path: str | Path) -> int:
    """Write one JSON object per line. Returns the count written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(pair.to_json() + "\n")
            n += 1
    return n


def read_pairs(path: str | Path) -> list[Pair]:
    """Read a JSONL of pairs, raising on any that lost a provenance field."""
    return [
        Pair.from_json(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def guideline_hash(text: str) -> str:
    """Stable hash of an annotation guideline.

    The guideline is a versioned artifact, not a paragraph in a spreadsheet. A
    guideline changed midway through collection means two datasets stacked in
    one file, and this hash is what makes that visible.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Information content
# ---------------------------------------------------------------------------


def binary_entropy(q: float) -> float:
    """``H_2(q)`` in bits, with the endpoints defined to 0."""
    if q <= 0.0 or q >= 1.0:
        return 0.0
    return -q * math.log2(q) - (1 - q) * math.log2(1 - q)


def bits_per_pair(q: float) -> float:
    """Information carried by one label from a labeler of reliability ``q``.

    ``I = 1 - H_2(q)``: the label is the true preference passed through a
    binary symmetric channel. At ``q = 0.95`` that is 0.71 bits; at 0.7 it is
    0.12, so eight pairs at 70% reliability carry the information of one
    perfect pair. This is why quality dominates quantity quantitatively rather
    than as a slogan.
    """
    return 1.0 - binary_entropy(q)


# ---------------------------------------------------------------------------
# Agreement and the label ceiling
# ---------------------------------------------------------------------------


def raw_agreement(a: Sequence[int], b: Sequence[int]) -> float:
    """Fraction of doubly-labeled items where two annotators chose the same."""
    if len(a) != len(b):
        raise ValueError(f"label length mismatch: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("no doubly-labeled items")
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def cohens_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Cohen's kappa, correcting observed agreement for chance.

    For a balanced binary choice the chance rate is one half and kappa reduces
    to ``2 p_o - 1``, but the general form is computed here because real label
    sets are not balanced and using the shortcut on unbalanced data reports a
    kappa that is wrong in a direction you cannot predict.
    """
    x = np.asarray(a)
    y = np.asarray(b)
    if x.shape != y.shape:
        raise ValueError(f"label length mismatch: {x.shape} vs {y.shape}")
    labels = sorted(set(x.tolist()) | set(y.tolist()))
    p_o = float(np.mean(x == y))
    p_e = 0.0
    n = x.size
    for label in labels:
        p_e += (np.sum(x == label) / n) * (np.sum(y == label) / n)
    if math.isclose(p_e, 1.0):
        return 0.0
    return (p_o - p_e) / (1.0 - p_e)


def label_ceiling(p_o: float) -> float:
    """Per-annotator reliability ``q`` implied by observed agreement ``p_o``.

    Solves ``p_o = q^2 + (1-q)^2`` for the root in ``[0.5, 1]``:

        2q^2 - 2q + (1 - p_o) = 0   ->   q = (1 + sqrt(2 p_o - 1)) / 2

    ``q`` is the hard ceiling on any reward model's measurable accuracy against
    these labels.

    Raises:
        ValueError: at ``p_o <= 0.5``, where the ceiling is undefined. Two
            annotators agreeing at chance carry no information about a shared
            truth, and returning 0.5 there would be a number that looks like a
            measurement and is not one.
    """
    if not 0.0 <= p_o <= 1.0:
        raise ValueError(f"agreement must be in [0, 1], got {p_o}")
    if p_o <= 0.5:
        raise ValueError(
            f"agreement {p_o} is at or below chance; the implied reliability is "
            "undefined, which means these labels carry no usable signal"
        )
    return (1.0 + math.sqrt(2.0 * p_o - 1.0)) / 2.0


@dataclass(frozen=True)
class AgreementReport:
    """What travels with the dataset so Chapter 29's accuracy has a scale."""

    n: int
    raw: float
    kappa: float
    ceiling: float
    bits_per_pair: float
    per_labeler: dict[str, float] = field(default_factory=dict)
    per_category: dict[str, float] = field(default_factory=dict)


def agreement_report(
    a: Sequence[int],
    b: Sequence[int],
    *,
    labelers: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
) -> AgreementReport:
    """Raw agreement, kappa, the implied ceiling, and per-slice breakdowns.

    Per-category agreement is more useful than the aggregate: agreement on
    factual questions is usually far higher than on open-ended writing, which
    tells you which slices carry real bits and which are mostly noise.
    """
    raw = raw_agreement(a, b)
    ceiling = label_ceiling(raw) if raw > 0.5 else float("nan")
    per_labeler: dict[str, float] = {}
    if labelers is not None:
        for name in sorted(set(labelers)):
            idx = [i for i, ln in enumerate(labelers) if ln == name]
            per_labeler[name] = raw_agreement([a[i] for i in idx], [b[i] for i in idx])
    per_category: dict[str, float] = {}
    if categories is not None:
        for cat in sorted(set(categories)):
            idx = [i for i, c in enumerate(categories) if c == cat]
            per_category[cat] = raw_agreement([a[i] for i in idx], [b[i] for i in idx])
    return AgreementReport(
        n=len(a),
        raw=raw,
        kappa=cohens_kappa(a, b),
        ceiling=ceiling,
        bits_per_pair=bits_per_pair(ceiling) if raw > 0.5 else 0.0,
        per_labeler=per_labeler,
        per_category=per_category,
    )


# ---------------------------------------------------------------------------
# Length bias
# ---------------------------------------------------------------------------


def length_bias(pairs: Sequence[Pair], *, unit: str = "chars") -> dict[str, float]:
    """Three diagnostics on chosen-minus-rejected length.

    ``unit="tokens"`` puts your tokenizer into the metric, for the reasons
    Chapter 25 gives; characters are the default because they are comparable
    across tokenizers.

    On ``point_biserial_r``: the chapter prints this one-liner,

        r = float(np.corrcoef(d, y - 0.5 + (d > 0))[0, 1])

    with ``y`` a vector of ones, which reduces to ``corr(d, 1[d > 0])``. That
    is the correlation of a quantity with its own sign, so it is large and
    positive on *any* dataset, biased or not, and it is not a measurement of
    label bias. The correct point-biserial is computed against the label, using
    the symmetrised construction the chapter's own figure caption describes:
    each pair contributes ``(+d, chosen)`` and ``(-d, rejected)``, so a dataset
    free of length bias gives exactly zero. The defective form is kept in the
    output under ``point_biserial_r_printed`` so a reader comparing against the
    book can see both and see why they differ.
    """
    measure: Callable[[str], int]
    if unit == "chars":
        measure = len
    elif unit == "tokens":
        measure = lambda s: len(s.split())  # noqa: E731 - whitespace proxy
    else:
        raise ValueError(f"unit must be 'chars' or 'tokens', got {unit!r}")

    d = np.array(
        [measure(p.chosen) - measure(p.rejected) for p in pairs], dtype=np.float64
    )  # (n,)
    if d.size == 0:
        raise ValueError("no pairs")
    longer = float((d > 0).mean())  # P(chosen is longer)
    acc = float(max(longer, 1.0 - longer))  # length-only classifier

    # Symmetrised point-biserial: 2n points, half labeled chosen, half not.
    x = np.concatenate([d, -d])  # (2n,)
    y = np.concatenate([np.ones_like(d), np.zeros_like(d)])  # (2n,)
    r = 0.0 if x.std() == 0 else float(np.corrcoef(x, y)[0, 1])

    printed = 0.0
    if d.std() > 0 and 0.0 < longer < 1.0:
        printed = float(np.corrcoef(d, np.ones_like(d) - 0.5 + (d > 0))[0, 1])

    return {
        "p_chosen_longer": longer,
        "length_only_acc": acc,
        "point_biserial_r": r,
        "point_biserial_r_printed": printed,
        "mean_delta": float(d.mean()),
    }


def binned_win_rate(
    pairs: Sequence[Pair], *, bins: int = 9, unit: str = "chars"
) -> list[tuple[float, float, int]]:
    """Fraction labeled "chosen" against length difference, binned.

    The shape matters more than the summary numbers: a mild preference across
    the whole range and a threshold effect where very short responses are
    heavily penalized call for different mitigations. Returns
    ``(bin_center, win_rate, count)``, symmetrised so an unbiased dataset gives
    a flat line at 0.5.
    """
    measure = len if unit == "chars" else (lambda s: len(s.split()))
    d = np.array(
        [measure(p.chosen) - measure(p.rejected) for p in pairs], dtype=np.float64
    )
    x = np.concatenate([d, -d])
    y = np.concatenate([np.ones_like(d), np.zeros_like(d)])
    lo, hi = float(x.min()), float(x.max())
    if lo == hi:
        return [(lo, float(y.mean()), int(x.size))]
    edges = np.linspace(lo, hi, bins + 1)
    out: list[tuple[float, float, int]] = []
    for i in range(bins):
        upper = x <= edges[i + 1] if i == bins - 1 else x < edges[i + 1]
        sel = (x >= edges[i]) & upper
        n = int(sel.sum())
        if n == 0:
            continue
        out.append((float((edges[i] + edges[i + 1]) / 2), float(y[sel].mean()), n))
    return out


def balance_by_length(
    pairs: Sequence[Pair],
    *,
    seed: int = 0,
    strata: int = 4,
    unit: str = "chars",
) -> list[Pair]:
    """Resample so the chosen response is longer in about half the pairs.

    Stratified by ``|delta|`` so this is not simply dropping the long tail.
    After balancing, a length-only classifier scores 50% by construction, so
    any accuracy a reward model achieves is accuracy on something else. Expect
    to discard data; that cost is the point of reporting the count.
    """
    measure = len if unit == "chars" else (lambda s: len(s.split()))
    rng = np.random.default_rng(seed)
    d = np.array(
        [measure(p.chosen) - measure(p.rejected) for p in pairs], dtype=np.float64
    )
    mag = np.abs(d)
    if mag.max() == 0:
        return list(pairs)
    # Quantile strata, so each band holds a comparable number of pairs.
    edges = np.quantile(mag, np.linspace(0, 1, strata + 1))
    kept: list[int] = []
    for i in range(strata):
        lo, hi = edges[i], edges[i + 1]
        sel = (mag >= lo) & (mag <= hi if i == strata - 1 else mag < hi)
        pos = np.flatnonzero(sel & (d > 0))
        neg = np.flatnonzero(sel & (d < 0))
        k = min(pos.size, neg.size)
        if k == 0:
            continue
        kept.extend(rng.choice(pos, size=k, replace=False).tolist())
        kept.extend(rng.choice(neg, size=k, replace=False).tolist())
    kept.sort()
    return [pairs[i] for i in kept]


# ---------------------------------------------------------------------------
# The shortcut report
# ---------------------------------------------------------------------------

_MARKDOWN_RE = re.compile(r"^\s*([-*+]\s|\d+\.\s|#{1,6}\s)|\*\*|```", re.MULTILINE)
_HEDGE_RE = re.compile(
    r"\b(may|might|could|perhaps|possibly|generally|typically|it depends|"
    r"in some cases|however|although)\b",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(
    r"\b(i can'?t|i cannot|i'?m not able to|i won'?t|as an ai)\b", re.IGNORECASE
)


def _markdown_density(s: str) -> float:
    return len(_MARKDOWN_RE.findall(s)) / max(len(s.split()), 1)


def _hedging(s: str) -> float:
    return len(_HEDGE_RE.findall(s)) / max(len(s.split()), 1)


def _restatement(prompt: str, response: str) -> float:
    """Crude overlap between the response's opening and the prompt."""
    head = set(response.split()[:20])
    return len(head & set(prompt.split())) / max(len(head), 1)


def _refusal(s: str) -> float:
    return 1.0 if _REFUSAL_RE.search(s) else 0.0


#: Feature name -> ``(prompt, response) -> float``. Extend this rather than
#: writing a second report; the whole value is that every feature is scored the
#: same way and read against the same 0.5.
SHORTCUT_FEATURES: dict[str, Callable[[str, str], float]] = {
    "length": lambda _p, r: float(len(r)),
    "markdown": lambda _p, r: _markdown_density(r),
    "hedging": lambda _p, r: _hedging(r),
    "restatement": _restatement,
    "refusal": lambda _p, r: _refusal(r),
}


def shortcut_report(
    pairs: Sequence[Pair],
    features: dict[str, Callable[[str, str], float]] | None = None,
) -> dict[str, float]:
    """Fraction of pairs where the chosen response has more of each feature.

    Every value near 0.5 means the labels are not carried by that feature. A
    large deviation names something your reward model will learn in its first
    few hundred steps, and it is the list your policy will exploit in
    Chapters 29 and 31. Ties are counted as half, so a feature that is zero on
    both responses lands at exactly 0.5 rather than at 0.
    """
    feats = features or SHORTCUT_FEATURES
    out: dict[str, float] = {}
    for name, fn in feats.items():
        wins = 0.0
        for p in pairs:
            c, r = fn(p.prompt, p.chosen), fn(p.prompt, p.rejected)
            wins += 1.0 if c > r else (0.5 if c == r else 0.0)
        out[name] = wins / len(pairs) if pairs else 0.5
    return out


# ---------------------------------------------------------------------------
# Pair formation
# ---------------------------------------------------------------------------


def make_pairs(
    prompt: str,
    cands: list[str],
    scores: list[float],
    rng: np.random.Generator,
    min_margin: float = 0.5,
    *,
    max_pairs: int = 2,
) -> list[tuple[str, str, float]]:
    """Top candidate against a random non-top one; keep margins.

    Pairing best against worst gives the largest margin and the least
    informative gradient. Pairing adjacent ranks gives the hardest pairs and the
    noisiest labels. This is the usable compromise, and ``min_margin`` is the
    coin-flip guard: a pair the labeler could not separate carries no bit, and
    noise in a Bradley-Terry objective does not average out to nothing — it
    flattens a reward difference that should have existed.
    """
    if len(cands) != len(scores):
        raise ValueError(f"candidate/score mismatch: {len(cands)} vs {len(scores)}")
    if len(cands) < 2:
        return []
    order = np.argsort(scores)[::-1]  # (k,) best first
    best = int(order[0])
    out: list[tuple[str, str, float]] = []
    for j in rng.permutation(order[1:])[:max_pairs]:
        if int(j) == best:  # never pair a candidate with itself
            continue
        m = scores[best] - scores[int(j)]
        if m >= min_margin:  # drop coin flips
            out.append((cands[best], cands[int(j)], float(m)))
    return out


# ---------------------------------------------------------------------------
# The audit block
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefAudit:
    """The block that goes into the dataset card and the run report.

    Read the ceiling first. It is what tells you what Chapter 29's accuracy
    figure will mean.
    """

    n_pairs: int
    by_source: dict[str, int]
    by_labeler_kind: dict[str, int]
    guideline_hashes: list[str]
    order_swapped_frac: float
    agreement: AgreementReport | None
    length: dict[str, float]
    shortcuts: dict[str, float]
    contamination: float | None = None

    def render(self) -> str:
        lines = [
            f"pairs                 {self.n_pairs}",
            f"sources               {self.by_source}",
            f"labeler kinds         {self.by_labeler_kind}",
            f"guideline versions    {self.guideline_hashes}",
            f"order-swap control    {self.order_swapped_frac:.1%}",
        ]
        if self.agreement is not None:
            lines += [
                f"raw agreement         {self.agreement.raw:.3f}",
                f"cohen's kappa         {self.agreement.kappa:.3f}",
                f"label ceiling q       {self.agreement.ceiling:.3f}",
            ]
        lines += [
            f"p(chosen longer)      {self.length['p_chosen_longer']:.3f}",
            f"length-only accuracy  {self.length['length_only_acc']:.3f}",
            f"point-biserial r      {self.length['point_biserial_r']:.3f}",
            "shortcuts:",
        ]
        lines += [f"  {k:<18s}  {v:.3f}" for k, v in sorted(self.shortcuts.items())]
        if self.contamination is not None:
            lines.append(f"contamination         {self.contamination:.4f}")
        return "\n".join(lines)


def audit(
    pairs: Sequence[Pair],
    *,
    double_labels: tuple[Sequence[int], Sequence[int]] | None = None,
    contamination: float | None = None,
) -> PrefAudit:
    """The ten-second command that gates everything downstream."""
    by_source: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    for p in pairs:
        by_source[p.source] = by_source.get(p.source, 0) + 1
        by_kind[p.labeler_kind] = by_kind.get(p.labeler_kind, 0) + 1
    swapped = sum(1 for p in pairs if p.order_swapped) / len(pairs) if pairs else 0.0
    rep = None
    if double_labels is not None:
        cats = [p.category for p in pairs][: len(double_labels[0])]
        labs = [p.labeler for p in pairs][: len(double_labels[0])]
        rep = agreement_report(*double_labels, labelers=labs, categories=cats)
    return PrefAudit(
        n_pairs=len(pairs),
        by_source=by_source,
        by_labeler_kind=by_kind,
        guideline_hashes=sorted({p.guideline_hash for p in pairs}),
        order_swapped_frac=swapped,
        agreement=rep,
        length=length_bias(pairs),
        shortcuts=shortcut_report(pairs),
        contamination=contamination,
    )
