"""Contamination reporting: the same machinery, pointed the other way.

Chapters 24 and 25, over Part I, Chapter 6's dedup pipeline.

The corpus pipeline uses n-gram and MinHash overlap to *delete* documents. The
harness needs the same machinery for a different purpose: to annotate every
score with how much of the benchmark the model may have memorized. This module
is a thin adapter over ``llmbook/data/dedup.py`` and reimplements nothing.

**Reporting contamination beside every number is the highest-leverage
credibility move an independent author can make.** It costs an afternoon, it
cannot be faked, and almost nobody does it, which is precisely why doing it
distinguishes your table. Contamination is also why the Open LLM Leaderboard
reset at v2: six benchmarks had leaked so thoroughly that the models at the
top were approaching ceiling through memorization, and when harder ones
replaced them the rankings reshuffled completely.

Three outputs, answering different questions.

**The contamination rate** — fraction of items above the declared containment
threshold. "How much of this benchmark might my model have memorized?"

**The clean-subset score** — the metric over unflagged items only. "What is my
result if none of it did?" Report both. If they agree you have positive
evidence memorization is not driving the number, which is worth far more than
an assertion of good faith. If they differ materially, the clean score is your
real result and the gap is a finding.

**The unknown column** — you can compute contamination against your own corpus
because you have it, and you cannot for a published baseline whose training
data is undisclosed, which is nearly all of them. ``None`` renders as
``unknown``, and that asymmetry is itself part of the argument for taking your
table seriously.

Two rules from Part I, Chapter 6 carry forward unchanged and are easy to get
backwards under pressure. **Remove training documents, never evaluation
items** — shrinking a benchmark makes your number incomparable with everyone
else's, which is the exact failure Chapter 25 is about. And run the check
against every benchmark you intend to use *before* you build the corpus.

Two extensions people miss: contamination enters through the **instruction
mixture** as often as the pretraining corpus, because instruction data is
frequently derived from public benchmarks, and through **reinforcement-learning
prompts** for the same reason. :func:`scan_sources` runs the check per source
so the two can disagree visibly.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from llmbook.data.dedup import (
    MinHash,
    MinHashLSH,
    contamination_scan,
    n_gram_overlap,
    shingles,
)
from llmbook.data.extract import Document

#: GPT-3 used 13-gram overlap for exactly this (arXiv:2005.14165). Thirteen
#: words is long enough that an accidental match is vanishingly unlikely in
#: natural text and short enough to catch a paraphrase-free copy. The chapter
#: quotes a range of 8 to 13; the shorter widths catch more and cost more
#: false positives on formulaic text.
DEFAULT_NGRAM = 13
NGRAM_RANGE: tuple[int, ...] = (8, 13)

#: Fraction of an item's n-grams that must appear in the corpus before the
#: item is flagged. Declared rather than tuned: this number goes in the report
#: next to the rate it produced, or the rate means nothing.
DEFAULT_THRESHOLD = 0.5


@dataclass
class ItemContamination:
    """One evaluation item's overlap with the training corpus.

    Attributes:
        index: Position in the evaluation set.
        max_overlap: Largest containment against any single corpus document.
        flagged: Whether ``max_overlap`` exceeded the threshold.
        witness: The document id that produced the maximum, so a surprising
            flag can be read rather than trusted.
    """

    index: int
    max_overlap: float
    flagged: bool
    witness: str = ""


@dataclass
class ContaminationReport:
    """The three numbers that go in the results table.

    Attributes:
        n_items: Evaluation items checked.
        n_flagged: Items above the threshold.
        threshold: The declared containment threshold.
        ngram: N-gram width used.
        items: Per-item detail, so a re-analysis inherits the flags for free.
        source: Which corpus was checked — ``pretrain``, ``sft``, ``rl``.
    """

    n_items: int
    n_flagged: int
    threshold: float
    ngram: int
    items: list[ItemContamination] = field(default_factory=list)
    source: str = "pretrain"

    @property
    def rate(self) -> float:
        """Fraction of the benchmark that may have been memorized."""
        return self.n_flagged / self.n_items if self.n_items else 0.0

    @property
    def flags(self) -> list[bool]:
        """Per-item booleans, in item order, for the report row."""
        return [item.flagged for item in self.items]

    def clean_score(self, per_item: Sequence[float]) -> float | None:
        """The metric recomputed over unflagged items only.

        ``None`` when everything was flagged, because a clean subset of size
        zero is not a score and reporting 0.0 for it would be a lie in the
        unflattering direction.
        """
        if len(per_item) != self.n_items:
            raise ValueError(
                f"clean_score needs one value per item: {len(per_item)} "
                f"values against {self.n_items} items"
            )
        kept = [v for v, f in zip(per_item, self.flags) if not f]
        return sum(kept) / len(kept) if kept else None

    def summary(self) -> str:
        return (
            f"contamination[{self.source}]: {self.n_flagged}/{self.n_items} "
            f"= {self.rate:.1%} at containment >= {self.threshold} "
            f"on {self.ngram}-grams"
        )


def scan_eval_set(
    corpus: Iterable[Document | str],
    eval_texts: Sequence[str],
    *,
    n: int = DEFAULT_NGRAM,
    threshold: float = DEFAULT_THRESHOLD,
    source: str = "pretrain",
) -> ContaminationReport:
    """Check one evaluation set against a training corpus.

    Builds the n-gram index over the *evaluation* set, which is small, and
    streams the corpus past it. One pass over the corpus, memory proportional
    to the eval set, which is the only arrangement that works when the corpus
    is 10 TB and the eval set is 2 MB.

    Args:
        corpus: Training documents, as ``Document`` or plain strings. A
            generator is fine and is the point.
        eval_texts: The benchmark's items, one string each. For a
            multiple-choice item, concatenate the question and the gold
            answer: the question alone appears in far more places than the
            question-plus-answer pair, and it is the pair that constitutes
            memorization.
        n: N-gram width.
        threshold: Containment above which an item is flagged.
        source: Which mixture this corpus is, for the report.
    """
    raw: dict[str, Any] = contamination_scan(corpus, eval_texts, n=n)
    best: dict[int, tuple[float, str]] = {}
    for hit in raw["hits"]:
        idx = int(hit["eval_index"])
        overlap = float(hit["overlap"])
        if overlap > best.get(idx, (0.0, ""))[0]:
            best[idx] = (overlap, str(hit["doc_id"]))

    items = []
    for i in range(len(eval_texts)):
        overlap, witness = best.get(i, (0.0, ""))
        items.append(
            ItemContamination(
                index=i,
                max_overlap=overlap,
                flagged=overlap >= threshold,
                witness=witness,
            )
        )
    return ContaminationReport(
        n_items=len(eval_texts),
        n_flagged=sum(item.flagged for item in items),
        threshold=threshold,
        ngram=n,
        items=items,
        source=source,
    )


def scan_sources(
    sources: dict[str, Iterable[Document | str]],
    eval_texts: Sequence[str],
    *,
    n: int = DEFAULT_NGRAM,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, ContaminationReport]:
    """Run the check once per mixture: pretrain, SFT, RL prompts.

    They disagree, and the disagreement is the finding. Instruction data is
    frequently derived from public benchmarks, so a benchmark clean against
    the pretraining corpus and contaminated against the SFT mixture is the
    common case and the one people do not check.
    """
    return {
        name: scan_eval_set(
            corpus, eval_texts, n=n, threshold=threshold, source=name
        )
        for name, corpus in sources.items()
    }


def item_overlap(eval_text: str, doc_text: str, n: int = DEFAULT_NGRAM) -> float:
    """Containment of one item in one document. The asymmetric measure.

    "How much of this eval item appears in this document", not "how similar
    are these two strings" — the direction matters and is the reason
    ``n_gram_overlap`` is asymmetric.
    """
    return n_gram_overlap(eval_text, doc_text, n=n)


def build_minhash_index(
    eval_texts: Sequence[str],
    *,
    threshold: float = 0.8,
    num_perm: int = 128,
    shingle_size: int = 5,
    seed: int = 1,
) -> tuple[MinHashLSH, dict[int, MinHash]]:
    """A MinHash LSH index over the evaluation items, for near-duplicates.

    N-gram containment catches verbatim copies. MinHash catches the
    reformatted ones — a benchmark item that appears in a corpus with
    different whitespace, a renumbered list, or a wrapper sentence has a
    containment near zero and a Jaccard near one.

    Signatures must share ``num_perm`` **and** ``seed`` to be comparable;
    ``MinHash.jaccard`` raises rather than returning a plausible near-zero for
    identical documents, which is a genuinely hard bug to spot.
    """
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    sigs: dict[int, MinHash] = {}
    for i, text in enumerate(eval_texts):
        sig = MinHash.from_text(
            text, n=shingle_size, num_perm=num_perm, seed=seed
        )
        lsh.insert(i, sig)
        sigs[i] = sig
    return lsh, sigs


def query_minhash(
    lsh: MinHashLSH,
    sigs: dict[int, MinHash],
    doc_text: str,
    *,
    threshold: float = 0.8,
    num_perm: int = 128,
    shingle_size: int = 5,
    seed: int = 1,
) -> list[tuple[int, float]]:
    """Evaluation items this document is a near-duplicate of.

    The band query only says "probably similar", so every candidate is
    confirmed against the signature estimate before it is returned — the same
    two-stage arrangement ``deduplicate`` uses, and for the same reason.
    """
    sig = MinHash.from_text(
        doc_text, n=shingle_size, num_perm=num_perm, seed=seed
    )
    out: list[tuple[int, float]] = []
    for key in lsh.query(sig):
        est = sig.jaccard(sigs[key])
        if est >= threshold:
            out.append((int(key), est))
    return sorted(out, key=lambda kv: -kv[1])


def eval_item_text(question: str, answer: str) -> str:
    """The string to check for contamination: question plus gold answer.

    Checking the question alone over-flags, because questions are quoted far
    more widely than their answers; checking the answer alone under-flags,
    because short answers appear everywhere. The pair is what memorization
    would have to contain.
    """
    return f"{question.strip()} {answer.strip()}".strip()


def is_saturated(
    scores: Sequence[float],
    interval_halfwidth: float,
    contamination_rate: float,
    *,
    ceiling: float = 0.90,
    contamination_limit: float = 0.10,
) -> bool:
    """Whether a benchmark has stopped measuring, on all three symptoms.

    Scores cluster near the ceiling, so the headroom a measurement needs is
    gone. The spread across models collapses inside the confidence interval,
    so the benchmark stops ordering anything. And the contamination rate
    climbs, because a benchmark public and important for two years is in every
    crawl and in every instruction dataset derived from it.

    Any one symptom is ambiguous; all three together are conclusive. The
    response is **not** to drop the benchmark, which looks exactly like
    dropping the one you did badly on. Keep reporting it, mark it saturated,
    stop drawing conclusions from movement inside its noise band, and add a
    harder benchmark with the headroom the old one lost.
    """
    if not scores:
        return False
    at_ceiling = min(scores) >= ceiling
    collapsed = (max(scores) - min(scores)) <= 2.0 * interval_halfwidth
    leaked = contamination_rate >= contamination_limit
    return at_ceiling and collapsed and leaked


__all__ = [
    "DEFAULT_NGRAM",
    "DEFAULT_THRESHOLD",
    "NGRAM_RANGE",
    "ContaminationReport",
    "ItemContamination",
    "build_minhash_index",
    "eval_item_text",
    "is_saturated",
    "item_overlap",
    "query_minhash",
    "scan_eval_set",
    "scan_sources",
    "shingles",
]
