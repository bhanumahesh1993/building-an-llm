"""Embedding and the vector index, with access control *inside* the search.

Chapter 43 (Retrieval-Augmented Generation).

Two things live here, and the second is a correctness property rather than a
feature.

**Embedding.** ``HashingEmbedder`` is a deterministic, CPU-only, no-network
bag-of-character-n-grams projection. It is not a good embedding model and it
does not pretend to be one. It exists so the pipeline, the index, the fusion,
and every test can run on a laptop with nothing downloaded, and so that
``tests/test_rag.py`` asserts properties of the *pipeline* rather than
properties of somebody's checkpoint. Swap in a real bi-encoder through the
``Embedder`` protocol when you have one; nothing else changes.

**Access control applied inside the nearest-neighbour search.** This is the
part that matters. A vector index is a derived copy of your corpus, and if it
contains a document a user may not read, the retrieval system can leak it —
not only by returning it, but by synthesizing an answer from it without ever
showing the source.

Two designs work and one common one does not:

* *Filter during search.* Attach access-control labels to every chunk as
  metadata and apply them as a filter inside the search, so the candidate set
  is drawn from the permitted subset. ``VectorIndex.search(..., labels=...)``
  does this.
* *Partition by tenant.* One index per tenant. Simplest thing that is
  obviously correct, at the cost of duplicating shared documents.
* *Filter after search, which is the bug.* Retrieve the global top 100, then
  drop what the user may not see. For a user with narrow permissions the
  survivors may be two chunks, or zero, and the system reports "no results"
  for a question its permitted corpus answers perfectly well. This presents as
  a quality problem, gets escalated as a quality problem, and is a correctness
  problem in the retrieval layer.

``search_then_filter`` is implemented anyway, marked as the bug it is, because
``tests/test_rag.py`` asserts the two produce different answers on a corpus
where the permitted evidence exists but ranks below the restricted evidence.

Three obligations follow from the vector store being a derived copy, and they
are enforced or noted here: embeddings are not anonymized text, so the index
inherits the classification of its source; deletion must propagate to chunks,
vectors, and cached results, which is what ``delete_document`` does as a
fan-out; and prefix caching must key on the assembled context, because two
users with the same question and different permissions must not share a cache
entry.

Sources:
    V. Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question
    Answering" — EMNLP 2020. The bi-encoder architecture, and why independent
    encoding is what makes indexing possible.
    N. Reimers, I. Gurevych, "Sentence-BERT" — EMNLP 2019.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from llmbook.rag.chunk import Chunk

DEFAULT_DIM = 256


@runtime_checkable
class Embedder(Protocol):
    """Anything that maps text to a fixed-width vector, independently."""

    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """(N, dim) float32, L2-normalized."""
        ...


class HashingEmbedder:
    """Deterministic character-n-gram hashing into a fixed-width vector.

    Not a learned model. It captures lexical overlap and nothing about
    meaning, which makes it a poor retriever and an honest test fixture: a
    test that passes with this embedder is testing the pipeline, and a test
    that needs a real embedding model to pass is testing the embedding model.

    It is also a compact demonstration of the pooling argument. Every n-gram
    contributes equally to the sum, so as a chunk grows the distinctive
    content of any one sentence is diluted by everything around it — a
    2,000-token chunk containing one relevant sentence and nineteen irrelevant
    ones gives that sentence roughly a twentieth of the vector. That is what
    pooling does, in any model, and it is why large chunks retrieve worse.
    """

    def __init__(self, dim: int = DEFAULT_DIM, ngram: int = 4, seed: int = 0) -> None:
        self.dim = dim
        self.ngram = ngram
        self.seed = seed

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)  # (N, D)
        for i, text in enumerate(texts):
            out[i] = self._one(text)  # (D,)
        return out

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)  # (D,)
        cleaned = " ".join(text.lower().split())
        if not cleaned:
            return vec
        for i in range(max(1, len(cleaned) - self.ngram + 1)):
            gram = cleaned[i : i + self.ngram]
            digest = hashlib.blake2b(
                gram.encode("utf-8") + struct.pack("<i", self.seed), digest_size=8
            ).digest()
            raw = int.from_bytes(digest, "little")
            # A signed contribution, so unrelated n-grams cancel rather than
            # accumulating into a constant direction that makes every vector
            # look similar to every other.
            vec[raw % self.dim] += 1.0 if (raw >> 63) & 1 else -1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec


@dataclass(frozen=True)
class SearchHit:
    """One candidate, with the score that produced it."""

    chunk: Chunk
    score: float
    rank: int = 0


@dataclass
class VectorIndex:
    """Exact nearest-neighbour search with a metadata filter in the query.

    Exact rather than approximate on purpose. Over N chunks it is O(Nd), which
    is fine to a few hundred thousand chunks on a laptop and is where you
    should start. Beyond that, approximate indexes trade recall for latency,
    and the parameter that governs the trade is one you must *measure* rather
    than accept: an approximate index configured for speed can silently drop
    the correct answer from the candidate set, and nothing downstream will
    report it. ``recall_against_exact`` exists so that measurement is one call.
    """

    embedder: Embedder
    chunks: list[Chunk] = field(default_factory=list)
    vectors: np.ndarray | None = None
    _by_id: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: Iterable[Chunk]) -> int:
        """Embed and index. Re-adding a chunk id replaces it in place.

        Replacement rather than duplication, because chunk ids are content
        hashes: the same id means the same text, and a corpus that indexes it
        twice returns it twice and wastes a context slot on a duplicate.
        """
        new = [c for c in chunks if c.id not in self._by_id]
        if not new:
            return 0
        vectors = self.embedder.encode([c.text for c in new])  # (n, D)
        for i, chunk in enumerate(new):
            self._by_id[chunk.id] = len(self.chunks)
            self.chunks.append(chunk)
            del i
        self.vectors = (
            vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        )  # (N, D)
        return len(new)

    def search(
        self,
        query: str,
        k: int = 10,
        *,
        labels: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        """Top ``k`` permitted chunks. The filter is applied to the candidates.

        ``labels`` are the principal's access-control labels. The permitted
        subset is selected *before* the top-k is taken, so a restricted user
        gets the best k chunks they are allowed to see rather than whatever
        survives of the global best k.
        """
        if self.vectors is None or not self.chunks:
            return []
        allowed = self._permitted(labels)  # (M,) indices into self.chunks
        if allowed.size == 0:
            return []
        q = self.embedder.encode([query])[0]  # (D,)
        scores = self.vectors[allowed] @ q  # (M,)
        order = np.argsort(-scores)[:k]  # (k,)
        return [
            SearchHit(chunk=self.chunks[int(allowed[j])], score=float(scores[j]), rank=r)
            for r, j in enumerate(order, start=1)
        ]

    def search_then_filter(
        self,
        query: str,
        k: int = 10,
        *,
        labels: Sequence[str] | None = None,
        candidates: int = 100,
    ) -> list[SearchHit]:
        """The bug, implemented so a test can prove it is one.

        Retrieve the global top ``candidates``, then drop what the principal
        may not see. On a corpus where restricted documents outrank permitted
        ones, this returns fewer results than the permitted corpus supports,
        and for a narrowly permitted user it returns none at all.
        """
        if self.vectors is None or not self.chunks:
            return []
        q = self.embedder.encode([query])[0]  # (D,)
        scores = self.vectors @ q  # (N,)
        order = np.argsort(-scores)[:candidates]  # (c,)
        principal = list(labels or [])
        survivors = [
            SearchHit(chunk=self.chunks[int(i)], score=float(scores[i]))
            for i in order
            if self.chunks[int(i)].visible_to(principal)
        ]
        return [
            SearchHit(chunk=h.chunk, score=h.score, rank=r)
            for r, h in enumerate(survivors[:k], start=1)
        ]

    def _permitted(self, labels: Sequence[str] | None) -> np.ndarray:
        principal = list(labels or [])
        return np.asarray(
            [i for i, c in enumerate(self.chunks) if c.visible_to(principal)],
            dtype=np.int64,
        )

    def get(self, chunk_id: str) -> Chunk | None:
        idx = self._by_id.get(chunk_id)
        return self.chunks[idx] if idx is not None else None

    def delete_document(self, doc_id: str) -> list[str]:
        """Remove every chunk of a document. Returns the ids removed.

        Deletion is a fan-out, and this is only one arm of it. An erasure
        request is honoured when the document store, the vector index, *and*
        any cached retrieval results have all forgotten it. Chapter 43's
        checklist item nine is a test that asserts absence from all three; the
        return value here is what the caller passes to the other two.
        """
        keep: list[Chunk] = []
        keep_rows: list[int] = []
        removed: list[str] = []
        for i, chunk in enumerate(self.chunks):
            if chunk.doc_id == doc_id:
                removed.append(chunk.id)
                continue
            keep.append(chunk)
            keep_rows.append(i)
        self.chunks = keep
        self.vectors = (
            self.vectors[np.asarray(keep_rows, dtype=np.int64)]
            if self.vectors is not None and keep_rows
            else None
        )
        self._by_id = {c.id: i for i, c in enumerate(self.chunks)}
        return removed


@dataclass
class ApproximateIndex:
    """A random-projection LSH index, for the recall-versus-latency trade.

    Included so ``recall_against_exact`` has something to measure, and because
    the shape of the trade is the point: ``n_bits`` buys speed and costs
    recall, and the cost is silent. A candidate the index never returned
    cannot be reranked, cannot be cited, and does not appear in any log.
    """

    embedder: Embedder
    n_bits: int = 12
    seed: int = 0
    chunks: list[Chunk] = field(default_factory=list)
    vectors: np.ndarray | None = None
    buckets: dict[int, list[int]] = field(default_factory=dict)
    _planes: np.ndarray | None = None

    def _hyperplanes(self) -> np.ndarray:
        if self._planes is None:
            rng = np.random.default_rng(self.seed)
            self._planes = rng.standard_normal(
                (self.n_bits, self.embedder.dim)
            ).astype(np.float32)  # (bits, D)
        return self._planes

    def _signature(self, vectors: np.ndarray) -> np.ndarray:
        bits = (vectors @ self._hyperplanes().T) > 0  # (N, bits)
        weights = (1 << np.arange(self.n_bits)).astype(np.int64)  # (bits,)
        return bits.astype(np.int64) @ weights  # (N,)

    def add(self, chunks: Iterable[Chunk]) -> int:
        new = list(chunks)
        if not new:
            return 0
        vectors = self.embedder.encode([c.text for c in new])  # (n, D)
        base = len(self.chunks)
        self.chunks.extend(new)
        self.vectors = (
            vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        )
        for offset, sig in enumerate(self._signature(vectors)):
            self.buckets.setdefault(int(sig), []).append(base + offset)
        return len(new)

    def search(
        self, query: str, k: int = 10, *, labels: Sequence[str] | None = None
    ) -> list[SearchHit]:
        if self.vectors is None:
            return []
        q = self.embedder.encode([query])  # (1, D)
        sig = int(self._signature(q)[0])
        principal = list(labels or [])
        pool = [
            i
            for i in self.buckets.get(sig, [])
            if self.chunks[i].visible_to(principal)
        ]
        if not pool:
            return []
        idx = np.asarray(pool, dtype=np.int64)
        scores = self.vectors[idx] @ q[0]  # (M,)
        order = np.argsort(-scores)[:k]
        return [
            SearchHit(chunk=self.chunks[int(idx[j])], score=float(scores[j]), rank=r)
            for r, j in enumerate(order, start=1)
        ]


def recall_against_exact(
    approximate: ApproximateIndex,
    exact: VectorIndex,
    queries: Sequence[str],
    k: int = 10,
) -> float:
    """What fraction of the exact top-k the approximate index also returns.

    Measure this before you ship an approximate index, and measure it again
    when you change its parameters. The failure it catches is invisible from
    every other signal: the correct chunk is simply absent from the candidate
    set, and the answer that follows is confidently wrong for a reason no log
    records.
    """
    if not queries:
        return 1.0
    total = 0.0
    for query in queries:
        gold = {h.chunk.id for h in exact.search(query, k=k)}
        got = {h.chunk.id for h in approximate.search(query, k=k)}
        total += len(gold & got) / len(gold) if gold else 1.0
    return total / len(queries)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors, guarded against a zero norm."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def context_cache_key(query: str, blocks: str, labels: Sequence[str]) -> str:
    """Prefix-cache key for an assembled context, principal labels included.

    Chapter 35's prefix caching makes an unchanged prefix nearly free to
    re-prefill, and that is exactly why the key has to include the principal's
    permissions: two users with the same question and different permissions
    assemble different contexts, and a cache keyed on the question alone
    serves one of them the other's evidence.
    """
    h = hashlib.sha256()
    h.update(query.encode("utf-8"))
    h.update(b"\x00")
    h.update(blocks.encode("utf-8"))
    h.update(b"\x00")
    h.update(",".join(sorted(labels)).encode("utf-8"))
    return h.hexdigest()


def embedding_bits(dim: int, dtype_bytes: int = 4) -> int:
    """Bytes per vector. Index size is ``len(corpus) * this``, and it is real.

    Worth computing before you enable overlap: 20% overlap means 1.25x the
    vectors, which is 1.25x this number for every chunk in the corpus.
    """
    return dim * dtype_bytes


def softmax_scores(scores: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Normalize raw scores into something that sums to one.

    Provided with a warning attached: this makes scores comparable *within one
    query* and does nothing to make them comparable *across* queries or across
    retrievers. That is the calibration problem reciprocal rank fusion avoids
    entirely by using ranks instead.
    """
    if not scores:
        return []
    top = max(scores)
    exps = [math.exp((s - top) / max(temperature, 1e-6)) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
