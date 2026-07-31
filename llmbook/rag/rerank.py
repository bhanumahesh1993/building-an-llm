"""Cross-encoder reranking, and the calibrated score you can refuse on.

Chapter 43 (Retrieval-Augmented Generation).

A bi-encoder must commit to a query vector before it has seen any document; a
cross-encoder takes the query and one candidate *together* as a single
sequence, so attention can model term-level interaction between them. That is
a structural difference, not a quality difference, and it is why a reranker
finds things a retriever cannot. The price is that nothing can be
precomputed, so scoring k candidates costs k forward passes at query time.

That cost fixes the architecture: retrieve broadly and cheaply, rerank
narrowly and expensively. Corpus to 100 with one embed and an ANN lookup, 100
to 10 with a hundred short forward passes, then generate with 10 chunks in
context.

The reranker also buys something the retrievers cannot: **a calibrated score
you can threshold**. "No chunk scored above 0.4, so answer that you do not
know" is only trustworthy if the score means something, and cross-encoder
scores mean considerably more than fused ranks do. ``calibrate_threshold``
sweeps that threshold against a labelled set that deliberately includes
unanswerable queries, and reports the refusal rate against the false-refusal
rate — because picking the threshold by feel is how a system ends up answering
everything.

The concrete reranker here, ``LexicalCrossEncoder``, is a term-overlap scorer
with a bounded output. It is not a cross-encoder and does not pretend to be
one; it exists so the *architecture* — the funnel, the threshold, the refusal
path — runs and is tested on a laptop with nothing downloaded. Implement the
``CrossEncoder`` protocol against a real model and nothing else changes.

Sources:
    R. Nogueira, K. Cho, "Passage Re-ranking with BERT" — 2019 preprint.
    Cross-encoder reranking over a retrieved candidate set.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from llmbook.rag.index import SearchHit
from llmbook.rag.retrieve import tokenize

DEFAULT_THRESHOLD = 0.4


@runtime_checkable
class CrossEncoder(Protocol):
    """Scores (query, passage) pairs jointly. One forward pass per pair."""

    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance in [0, 1], one per passage."""
        ...


@dataclass
class LexicalCrossEncoder:
    """A bounded term-overlap scorer standing in for a cross-encoder.

    Weighted Jaccard over query and passage terms, squashed into [0, 1]. It
    genuinely sees both sides at once, which is the property the funnel
    depends on, and it genuinely produces a comparable score, which is the
    property the refusal threshold depends on. It does not model paraphrase,
    which is the property a real cross-encoder is for.
    """

    name: str = "lexical-cross-encoder"
    temperature: float = 4.0

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(passages)
        out: list[float] = []
        for passage in passages:
            p = set(tokenize(passage))
            if not p:
                out.append(0.0)
                continue
            covered = len(q & p) / len(q)
            precision = len(q & p) / len(p)
            # Coverage of the query matters more than precision of the
            # passage: a long, correct section should not be punished for
            # containing material the query did not ask about.
            raw = 0.75 * covered + 0.25 * precision
            out.append(float(1.0 / (1.0 + math.exp(-self.temperature * (raw - 0.5)))))
        return out


@dataclass(frozen=True)
class RerankResult:
    """The reranked candidates plus what the threshold decided."""

    hits: list[SearchHit]
    top_score: float
    refused: bool
    threshold: float

    @property
    def refusal_message(self) -> str:
        return (
            f"The corpus does not contain an answer to this question. The "
            f"closest match scored {self.top_score:.3f}, below the "
            f"{self.threshold:.3f} threshold this system refuses at."
        )


def rerank(
    query: str,
    hits: Sequence[SearchHit],
    encoder: CrossEncoder,
    *,
    top_k: int = 10,
    threshold: float | None = DEFAULT_THRESHOLD,
) -> RerankResult:
    """Score every candidate jointly with the query, then cut.

    ``threshold=None`` disables the refusal path, which you should only do
    when something downstream implements one. A system that answers every
    question is a system that hallucinates on the queries its corpus cannot
    serve, and those queries are a large fraction of real traffic.
    """
    if not hits:
        return RerankResult(
            hits=[], top_score=0.0, refused=threshold is not None, threshold=threshold or 0.0
        )
    scores = encoder.score(query, [h.chunk.text for h in hits])
    order = sorted(zip(scores, range(len(hits))), key=lambda pair: (-pair[0], pair[1]))
    ranked = [
        SearchHit(chunk=hits[i].chunk, score=float(s), rank=r)
        for r, (s, i) in enumerate(order[:top_k], start=1)
    ]
    top = ranked[0].score if ranked else 0.0
    return RerankResult(
        hits=ranked,
        top_score=top,
        refused=threshold is not None and top < threshold,
        threshold=threshold if threshold is not None else 0.0,
    )


@dataclass(frozen=True)
class ThresholdPoint:
    """One point on the refusal calibration curve."""

    threshold: float
    refusal_rate: float
    false_refusal_rate: float
    false_answer_rate: float

    @property
    def total_error(self) -> float:
        return self.false_refusal_rate + self.false_answer_rate


@dataclass
class LabelledQuery:
    """A query and whether the corpus can answer it.

    ``answerable=False`` entries are the ones people leave out, and they are
    the ones that make the threshold mean anything. Build them deliberately:
    a labelled set of only answerable queries calibrates a threshold of zero.
    """

    query: str
    answerable: bool
    relevant_ids: tuple[str, ...] = ()


def calibrate_threshold(
    queries: Sequence[LabelledQuery],
    retrieve: object,
    encoder: CrossEncoder,
    *,
    grid: Sequence[float] = tuple(i / 20 for i in range(21)),
    top_k: int = 10,
) -> list[ThresholdPoint]:
    """Sweep the refusal threshold and report both error rates.

    Args:
        queries: A labelled set that **includes unanswerable queries**.
        retrieve: Anything with ``search(query, k)`` returning ``SearchHit``.
        encoder: The cross-encoder whose scores are being calibrated.
        grid: Thresholds to try.
        top_k: Candidates to rerank.

    Returns:
        One point per threshold. Plot ``refusal_rate`` against
        ``false_refusal_rate`` and choose deliberately; state both error rates
        when you write the number down.
    """
    top_scores: list[tuple[float, bool]] = []
    for item in queries:
        hits = retrieve.search(item.query, k=top_k)  # type: ignore[attr-defined]
        result = rerank(item.query, hits, encoder, top_k=top_k, threshold=None)
        top_scores.append((result.top_score, item.answerable))

    n_answerable = sum(1 for _, a in top_scores if a) or 1
    n_unanswerable = sum(1 for _, a in top_scores if not a) or 1
    points: list[ThresholdPoint] = []
    for threshold in grid:
        refused = sum(1 for s, _ in top_scores if s < threshold)
        false_refusals = sum(1 for s, a in top_scores if a and s < threshold)
        false_answers = sum(1 for s, a in top_scores if not a and s >= threshold)
        points.append(
            ThresholdPoint(
                threshold=float(threshold),
                refusal_rate=refused / len(top_scores),
                false_refusal_rate=false_refusals / n_answerable,
                false_answer_rate=false_answers / n_unanswerable,
            )
        )
    return points


def choose_threshold(points: Sequence[ThresholdPoint]) -> ThresholdPoint:
    """The point minimizing total error. A default, not an answer.

    The right threshold depends on which error costs more, and that is a
    product decision rather than a statistical one: a system that refuses too
    often is annoying, and one that answers unanswerable questions is
    dangerous. This picks the balanced point so there is something to argue
    against.
    """
    if not points:
        raise ValueError("calibrate first")
    return min(points, key=lambda p: (p.total_error, p.threshold))


@dataclass
class RerankFunnel:
    """Retrieve broadly, rerank narrowly, refuse below the threshold.

    The whole architecture in one object, so a script or a test can express
    the funnel as one call and the shape stays visible.
    """

    retriever: object
    encoder: CrossEncoder
    retrieve_k: int = 100
    rerank_k: int = 10
    threshold: float | None = DEFAULT_THRESHOLD
    calibration: list[ThresholdPoint] = field(default_factory=list)

    def __call__(
        self, query: str, *, labels: Sequence[str] | None = None
    ) -> RerankResult:
        hits = self.retriever.search(  # type: ignore[attr-defined]
            query, k=self.retrieve_k, labels=labels
        )
        return rerank(
            query,
            hits,
            self.encoder,
            top_k=self.rerank_k,
            threshold=self.threshold,
        )

    def calibrate(self, queries: Sequence[LabelledQuery]) -> ThresholdPoint:
        """Calibrate on a labelled set and adopt the balanced threshold."""
        self.calibration = calibrate_threshold(
            queries, self.retriever, self.encoder, top_k=self.rerank_k
        )
        point = choose_threshold(self.calibration)
        self.threshold = point.threshold
        return point
