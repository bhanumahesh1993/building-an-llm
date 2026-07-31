"""Sparse, dense, and the reason to run both.

Chapter 43 (Retrieval-Augmented Generation).

BM25 and a bi-encoder fail on opposite inputs, which is the whole argument for
hybrid retrieval.

**Sparse** scores by term overlap. It has no training, no embedding model, and
no domain assumptions, and it matches exact strings — which means it is
excellent at precisely the things dense retrieval is worst at: product SKUs,
error codes, function names, proper nouns, and any token the embedding model's
training data did not contain. It is also completely blind to paraphrase. A
query about "reimbursement" will not match a document that only ever says
"expense recovery".

**Dense** fixes the paraphrase problem by scoring in a learned space, and
fails in the mirror image: feed an embedding model in-domain jargon it never
saw and it maps distinct concepts to nearly the same vector. This is why "just
use embeddings" produces a demo that works and a deployment that does not.

**Fusion by rank, not by score.** The obvious merge is a weighted sum, and it
has a problem worth naming: BM25 scores are unbounded and corpus-dependent
while cosine similarities live in [-1, 1], so any fixed weighting is a scale
calibration that will drift as the corpus grows. Reciprocal rank fusion
discards the scores and uses only the ranks, so no calibration is required and
adding a third retriever needs no retuning. That invariance is asserted in
``tests/test_rag.py`` by multiplying one retriever's scores by a thousand and
checking the fused order is unchanged.

Sources:
    S. Robertson, H. Zaragoza, "The Probabilistic Relevance Framework: BM25
    and Beyond" — Foundations and Trends in IR, 2009. The scoring function
    reproduced here, including term saturation and length normalization.
    G. Cormack, C. Clarke, S. Büttcher, "Reciprocal Rank Fusion Outperforms
    Condorcet and Individual Rank Learning Methods" — SIGIR 2009. The RRF
    formula and the role of the smoothing constant.
    V. Karpukhin et al., "Dense Passage Retrieval" — EMNLP 2020.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from llmbook.rag.chunk import Chunk
from llmbook.rag.index import SearchHit, VectorIndex

BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60

_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercased alphanumeric tokens, underscores kept.

    Underscores are kept because ``max_new_tokens`` and ``max new tokens`` are
    different queries in a technical corpus, and splitting on the underscore
    turns an exact-identifier match — the thing BM25 is *for* — into three
    common words. This is the same class of mistake as the tokenizer's
    underscore-dropping split pattern in ``llmbook/tokenizer/bpe.py``, and it
    was found the same way: a query for a function name returned nothing.
    """
    return _TOKEN.findall(text.lower())


@dataclass
class BM25Index:
    """Sparse retrieval, written out because each part is a design decision.

    The idf factor weights rare terms above common ones, which is why a query
    containing a part number is dominated by that part number. The saturating
    term-frequency form means the tenth occurrence of a word adds much less
    than the second, which stops keyword stuffing from winning. And the length
    ratio normalizes by document length so long documents do not win by
    containing everything, with ``b`` controlling how aggressively.
    """

    k1: float = BM25_K1
    b: float = BM25_B
    chunks: list[Chunk] = field(default_factory=list)
    doc_freq: dict[str, int] = field(default_factory=dict)
    term_freq: list[dict[str, int]] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def avg_length(self) -> float:
        return sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

    def add(self, chunks: Iterable[Chunk]) -> int:
        added = 0
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            counts: dict[str, int] = defaultdict(int)
            for token in tokens:
                counts[token] += 1
            self.chunks.append(chunk)
            self.term_freq.append(dict(counts))
            self.lengths.append(len(tokens))
            for token in counts:
                self.doc_freq[token] = self.doc_freq.get(token, 0) + 1
            added += 1
        return added

    def idf(self, term: str) -> float:
        """Robertson-Sparck-Jones idf with the standard +0.5 smoothing.

        The ``max(..., 0)`` floor matters: without it a term appearing in more
        than half the corpus gets a negative idf, and a document *loses* score
        for containing a common query word. That produces rankings which look
        arbitrary and are in fact precisely wrong.
        """
        n = len(self.chunks)
        df = self.doc_freq.get(term, 0)
        return max(math.log(1.0 + (n - df + 0.5) / (df + 0.5)), 0.0)

    def score(self, query: str, doc_index: int) -> float:
        counts = self.term_freq[doc_index]
        length = self.lengths[doc_index]
        avg = self.avg_length or 1.0
        total = 0.0
        for term in tokenize(query):
            f = counts.get(term, 0)
            if not f:
                continue
            denom = f + self.k1 * (1.0 - self.b + self.b * length / avg)
            total += self.idf(term) * f * (self.k1 + 1.0) / denom
        return total

    def search(
        self, query: str, k: int = 10, *, labels: Sequence[str] | None = None
    ) -> list[SearchHit]:
        """Top ``k`` permitted chunks by BM25. The filter is in the candidate set."""
        principal = list(labels or [])
        scored = [
            (self.score(query, i), i)
            for i, chunk in enumerate(self.chunks)
            if chunk.visible_to(principal)
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            SearchHit(chunk=self.chunks[i], score=s, rank=r)
            for r, (s, i) in enumerate(scored[:k], start=1)
            if s > 0.0
        ]


@dataclass
class DenseRetriever:
    """A thin adapter so the dense side has the same shape as the sparse one."""

    index: VectorIndex

    def search(
        self, query: str, k: int = 10, *, labels: Sequence[str] | None = None
    ) -> list[SearchHit]:
        return self.index.search(query, k=k, labels=labels)


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion over per-retriever ID rankings."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


@dataclass
class HybridRetriever:
    """BM25 and dense, fused by rank.

    ``k`` is the RRF smoothing constant, conventionally around 60. It flattens
    the curve so that the difference between rank 1 and rank 2 does not
    dominate the difference between rank 20 and rank 40; without it, a single
    retriever's top hit would win every fusion regardless of what the others
    said.
    """

    sparse: BM25Index
    dense: DenseRetriever
    k: int = RRF_K
    candidates: int = 100

    def add(self, chunks: Sequence[Chunk]) -> int:
        self.sparse.add(chunks)
        return self.dense.index.add(chunks)

    def search(
        self, query: str, k: int = 10, *, labels: Sequence[str] | None = None
    ) -> list[SearchHit]:
        sparse_hits = self.sparse.search(query, k=self.candidates, labels=labels)
        dense_hits = self.dense.search(query, k=self.candidates, labels=labels)
        by_id: dict[str, Chunk] = {}
        rankings: list[list[str]] = []
        for hits in (sparse_hits, dense_hits):
            rankings.append([h.chunk.id for h in hits])
            for hit in hits:
                by_id.setdefault(hit.chunk.id, hit.chunk)
        fused = rrf(rankings, k=self.k)
        return [
            SearchHit(chunk=by_id[cid], score=score, rank=r)
            for r, (cid, score) in enumerate(fused[:k], start=1)
        ]

    def per_retriever(
        self, query: str, k: int = 10, *, labels: Sequence[str] | None = None
    ) -> dict[str, list[SearchHit]]:
        """Both retrievers' results, separately. The second debugging step.

        Expect them to disagree. If one is empty, that retriever is
        misconfigured rather than merely unhelpful — an empty BM25 result on a
        query with any content word means the index was never populated, and
        an empty dense result means the embedder returned zeros.
        """
        return {
            "sparse": self.sparse.search(query, k=k, labels=labels),
            "dense": self.dense.search(query, k=k, labels=labels),
        }


def fuse_hits(
    groups: Sequence[Sequence[SearchHit]], k: int = RRF_K
) -> list[SearchHit]:
    """``rrf`` over ``SearchHit`` lists, keeping the chunks attached."""
    by_id: dict[str, Chunk] = {}
    rankings: list[list[str]] = []
    for hits in groups:
        rankings.append([h.chunk.id for h in hits])
        for hit in hits:
            by_id.setdefault(hit.chunk.id, hit.chunk)
    return [
        SearchHit(chunk=by_id[cid], score=score, rank=r)
        for r, (cid, score) in enumerate(rrf(rankings, k=k), start=1)
    ]


def weighted_sum_fusion(
    groups: Sequence[Sequence[SearchHit]], weights: Sequence[float]
) -> list[SearchHit]:
    """The alternative to RRF, implemented so its failure is demonstrable.

    Sums raw scores with fixed weights. BM25 scores are unbounded and
    corpus-dependent while cosine similarities live in [-1, 1], so the weights
    encode a scale calibration that is correct for one corpus at one size.
    Grow the corpus and the calibration drifts; add a retriever and you retune
    everything. ``tests/test_rag.py`` multiplies one retriever's scores by a
    thousand and asserts that this reorders while ``rrf`` does not.
    """
    if len(groups) != len(weights):
        raise ValueError("one weight per retriever")
    totals: dict[str, float] = defaultdict(float)
    by_id: dict[str, Chunk] = {}
    for hits, weight in zip(groups, weights):
        for hit in hits:
            totals[hit.chunk.id] += weight * hit.score
            by_id.setdefault(hit.chunk.id, hit.chunk)
    ordered = sorted(totals.items(), key=lambda kv: -kv[1])
    return [
        SearchHit(chunk=by_id[cid], score=score, rank=r)
        for r, (cid, score) in enumerate(ordered, start=1)
    ]


def scale_scores(hits: Sequence[SearchHit], factor: float) -> list[SearchHit]:
    """Multiply every score by ``factor``, ranks untouched. A test helper."""
    return [
        SearchHit(chunk=h.chunk, score=h.score * factor, rank=h.rank) for h in hits
    ]
