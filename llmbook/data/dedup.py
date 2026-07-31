"""Deduplication: exact, near-duplicate via MinHash LSH, and contamination.

Chapter 6 (Building the Data Pipeline), reused by Chapter 25 (Benchmarking
Against Published Results).

Web corpora are enormously redundant. Roughly a third of Common Crawl is
near-duplicate text: syndicated news, mirrored documentation, quoted forum
posts, and the same Wikipedia article on ten thousand scraper sites. Lee et
al. (arXiv:2107.06499) showed the consequences plainly. Deduplicated
training data gives you a model that memorizes less, needs fewer steps to
reach the same loss, and gives you an evaluation you can believe.

Three levels, in increasing cost:

**Exact.** SHA-256 of the normalized text. Catches byte-identical copies and
copies that differ only in smart quotes, because ``Document.content_hash``
normalizes first. Costs one hash per document.

**Near-duplicate.** MinHash plus locality-sensitive hashing. Estimates
Jaccard similarity over word shingles without ever comparing two documents
directly, then uses banding to only *look at* pairs likely to be similar.
This is the part everyone gets wrong by trying all pairs first and
discovering that all pairs of a billion documents is 5e17 comparisons.

**Contamination.** The same machinery pointed at your evaluation sets. If a
13-gram from GSM8K appears in your training data, your GSM8K number is
fiction. Ch25 builds on the functions at the bottom of this file.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from llmbook.data.extract import Document, normalize_unicode

# The largest Mersenne prime below 2^64. Universal hashing needs a prime
# modulus, and this one has a fast reduction, which is why every MinHash
# implementation in the wild uses it.
MERSENNE_PRIME = (1 << 61) - 1
# Hash values are folded to 32 bits. 2^32 buckets is far more than the
# resolution 128 permutations can resolve, so nothing is lost and the
# arithmetic stays inside uint64 without wrapping.
MAX_HASH = (1 << 32) - 1

_WORD_SPLIT = re.compile(r"\s+")


def _hash32(data: str) -> int:
    """A stable 32-bit hash of a shingle.

    ``hash()`` is deliberately not used: Python randomizes string hashing per
    process, so a dedup run would give different answers on every restart and
    a resumed job would disagree with itself.
    """
    return int.from_bytes(
        hashlib.sha1(data.encode("utf-8")).digest()[:4], "little"
    )


class ExactDeduper:
    """Exact duplicate detection by content hash.

    Memory is the only real constraint: 32 bytes of hex per document is
    32 GB at a billion documents, so production keeps the first 16 bytes of
    the digest, or a Bloom filter, and accepts an astronomically small false
    positive rate. The book keeps the full digest because the corpora it
    builds fit in a laptop.
    """

    def __init__(self) -> None:
        self.seen: set[str] = set()
        self.n_seen = 0
        self.n_duplicates = 0

    @staticmethod
    def hash_text(text: str) -> str:
        return hashlib.sha256(
            normalize_unicode(text).encode("utf-8")
        ).hexdigest()

    def is_duplicate(self, text: str) -> bool:
        """True if this exact text has been seen before. Records it either way."""
        digest = self.hash_text(text)
        self.n_seen += 1
        if digest in self.seen:
            self.n_duplicates += 1
            return True
        self.seen.add(digest)
        return False

    def __len__(self) -> int:
        return len(self.seen)


def shingles(text: str, n: int = 5) -> set[str]:
    """Word n-grams of a document, as a set.

    Args:
        text: Document text.
        n: Shingle width in words. 5 is the usual choice: short enough that
            two documents about the same thing share shingles, long enough
            that two unrelated documents almost never do.

    Returns:
        The set of space-joined n-grams. Documents shorter than ``n`` words
        yield a single shingle containing the whole text.
    """
    words = [w for w in _WORD_SPLIT.split(text.strip().lower()) if w]
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    """Exact Jaccard similarity: intersection size over union size."""
    if not a and not b:
        return 1.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


class MinHash:
    """Jaccard similarity estimate in fixed space (Broder, 1997).

    The idea in one sentence: under a random permutation of the universe of
    shingles, the probability that two sets share a minimum element is
    exactly their Jaccard similarity. So keep the minimum under ``num_perm``
    independent permutations, and the fraction of positions where two
    signatures agree is an unbiased estimate of Jaccard.

    Real permutations of a 2^32-element universe are not storable, so each
    one is simulated by a universal hash ``h_i(x) = (a_i * x + b_i) mod p``
    with ``p`` a large prime. ``a_i`` and ``b_i`` are kept below 2^31 so that
    ``a_i * x`` cannot overflow uint64 for 32-bit ``x`` — get that wrong and
    the arithmetic wraps silently and the estimator quietly degrades.

    The standard error of the estimate is about ``1 / sqrt(num_perm)``, so
    128 permutations give roughly +-0.09 and 256 give +-0.06. That is the
    only knob: more permutations, more accuracy, linearly more memory.
    """

    def __init__(self, num_perm: int = 128, seed: int = 1) -> None:
        if num_perm < 1:
            raise ValueError("num_perm must be positive")
        self.num_perm = num_perm
        self.seed = seed
        rng = np.random.default_rng(seed)
        self._a = rng.integers(1, 1 << 31, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, 1 << 31, size=num_perm, dtype=np.uint64)
        self.hashvalues = np.full(num_perm, MAX_HASH, dtype=np.uint64)

    def update(self, shingle: str) -> None:
        """Fold one shingle into the signature."""
        h = np.uint64(_hash32(shingle))
        perms = (self._a * h + self._b) % np.uint64(MERSENNE_PRIME)
        perms &= np.uint64(MAX_HASH)
        np.minimum(self.hashvalues, perms, out=self.hashvalues)

    def update_batch(self, items: Iterable[str]) -> None:
        for item in items:
            self.update(item)

    def digest(self) -> np.ndarray:
        """A copy of the signature. Safe to store; the object keeps mutating."""
        return self.hashvalues.copy()

    def jaccard(self, other: MinHash) -> float:
        """Estimated Jaccard similarity with another signature.

        Both signatures must come from the same permutation family, which
        means the same ``num_perm`` *and* the same ``seed``. Comparing across
        seeds gives a number near zero for identical documents, and it is a
        genuinely hard bug to spot, so it raises instead.
        """
        if self.num_perm != other.num_perm:
            raise ValueError("cannot compare MinHash with different num_perm")
        if self.seed != other.seed:
            raise ValueError("cannot compare MinHash built with different seeds")
        return float(np.count_nonzero(self.hashvalues == other.hashvalues)) / self.num_perm

    @classmethod
    def from_text(
        cls,
        text: str,
        n: int = 5,
        num_perm: int = 128,
        seed: int = 1,
    ) -> MinHash:
        """Build a signature straight from a document."""
        m = cls(num_perm=num_perm, seed=seed)
        m.update_batch(shingles(text, n=n))
        return m

    def __len__(self) -> int:
        return self.num_perm

    def __repr__(self) -> str:
        return f"MinHash(num_perm={self.num_perm}, seed={self.seed})"


def _integrate(f: Any, a: float, b: float, step: float = 0.001) -> float:
    """Rectangle-rule integral. Enough precision to pick (b, r); no scipy."""
    total = 0.0
    x = a
    while x < b:
        total += f(x) * step
        x += step
    return total


def _false_positive_probability(threshold: float, b: int, r: int) -> float:
    """Mass of the collision curve *below* the threshold (pairs we did not want)."""
    return _integrate(lambda s: 1.0 - (1.0 - s**r) ** b, 0.0, threshold)


def _false_negative_probability(threshold: float, b: int, r: int) -> float:
    """Mass *above* the threshold that the banding misses."""
    return _integrate(lambda s: (1.0 - s**r) ** b, threshold, 1.0)


def _optimal_param(
    threshold: float,
    num_perm: int,
    false_positive_weight: float = 0.5,
    false_negative_weight: float = 0.5,
) -> tuple[int, int]:
    """Choose the number of bands ``b`` and rows per band ``r``.

    The banding scheme splits a signature of ``num_perm`` values into ``b``
    bands of ``r`` values each (``b * r <= num_perm``). Two documents become
    candidates if *any* band matches exactly. For a true similarity ``s``:

        P(band matches)      = s^r
        P(no band matches)   = (1 - s^r)^b
        P(candidate pair)    = 1 - (1 - s^r)^b

    That is an S-curve with its steep part near ``(1/b)^(1/r)``. Choosing
    ``(b, r)`` means choosing where the curve turns on. This function does it
    by brute force: try every legal ``(b, r)``, integrate the error either
    side of the threshold, and take the weighted minimum. That is exactly how
    datasketch does it, and there is no closed form worth deriving.

    Args:
        threshold: The Jaccard similarity you want to call "duplicate".
        num_perm: Signature length.
        false_positive_weight: Cost of a candidate pair below threshold.
        false_negative_weight: Cost of missing a pair above threshold.

    Returns:
        ``(bands, rows)``.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    best = float("inf")
    best_param = (num_perm, 1)
    for b in range(1, num_perm + 1):
        max_r = num_perm // b
        for r in range(1, max_r + 1):
            fp = _false_positive_probability(threshold, b, r)
            fn = _false_negative_probability(threshold, b, r)
            error = fp * false_positive_weight + fn * false_negative_weight
            if error < best:
                best = error
                best_param = (b, r)
    return best_param


class MinHashLSH:
    """Banded locality-sensitive hashing over MinHash signatures.

    Insert every document; query with a signature and get back the keys that
    share at least one band. The point is that you never compare a pair that
    is obviously dissimilar: the index does the pruning, and the number of
    candidate pairs is proportional to the number of *actual* near-duplicates
    rather than to the square of the corpus size.

    The collision probability for a pair with true Jaccard ``s`` is

        1 - (1 - s^r)^b

    which is why ``threshold=0.8`` with ``num_perm=128`` picks ``b=9, r=13``:
    at s=0.8 the curve is already near 1, at s=0.5 it is near zero, and the
    transition is sharp enough to be useful. Lower the threshold to 0.7 and
    the same routine picks ``b=14, r=9`` -- more bands, fewer rows each,
    which turns the curve on earlier.
    """

    def __init__(
        self,
        threshold: float = 0.8,
        num_perm: int = 128,
        bands: int | None = None,
    ) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        if bands is None:
            self.bands, self.rows = _optimal_param(threshold, num_perm)
        else:
            if bands < 1 or bands > num_perm:
                raise ValueError("bands must be in [1, num_perm]")
            self.bands = bands
            self.rows = num_perm // bands
        # band index -> band signature -> keys
        self._tables: list[dict[bytes, list[Any]]] = [
            defaultdict(list) for _ in range(self.bands)
        ]
        self._keys: dict[Any, list[bytes]] = {}

    def _band_keys(self, minhash: MinHash) -> list[bytes]:
        if minhash.num_perm != self.num_perm:
            raise ValueError(
                f"MinHash has num_perm={minhash.num_perm}, index expects {self.num_perm}"
            )
        vals = minhash.hashvalues
        out: list[bytes] = []
        for i in range(self.bands):
            band = vals[i * self.rows : (i + 1) * self.rows]
            # The band's raw bytes are the bucket key. Hashing them again
            # would only cost time; exact equality is what banding needs.
            out.append(band.tobytes())
        return out

    def insert(self, key: Any, minhash: MinHash) -> None:
        """Index ``minhash`` under ``key``. Re-inserting a key replaces it."""
        if key in self._keys:
            self.remove(key)
        band_keys = self._band_keys(minhash)
        for table, bk in zip(self._tables, band_keys):
            table[bk].append(key)
        self._keys[key] = band_keys

    def query(self, minhash: MinHash) -> list[Any]:
        """Keys sharing at least one band with ``minhash``, in insertion order."""
        seen: dict[Any, None] = {}
        for table, bk in zip(self._tables, self._band_keys(minhash)):
            for key in table.get(bk, ()):
                seen.setdefault(key, None)
        return list(seen)

    def remove(self, key: Any) -> None:
        """Drop a key from every band it occupies."""
        band_keys = self._keys.pop(key, None)
        if band_keys is None:
            raise KeyError(key)
        for table, bk in zip(self._tables, band_keys):
            bucket = table.get(bk)
            if bucket and key in bucket:
                bucket.remove(key)
                if not bucket:
                    del table[bk]

    def __contains__(self, key: Any) -> bool:
        return key in self._keys

    def __len__(self) -> int:
        return len(self._keys)

    def __repr__(self) -> str:
        return (
            f"MinHashLSH(threshold={self.threshold}, num_perm={self.num_perm}, "
            f"bands={self.bands}, rows={self.rows}, keys={len(self._keys)})"
        )


@dataclass
class DedupStats:
    """Counters for one dedup pass."""

    n_in: int = 0
    n_exact: int = 0
    n_near: int = 0
    n_out: int = 0
    threshold: float = 0.8
    num_perm: int = 128
    bands: int = 0
    rows: int = 0
    examples: list[tuple[str, str, float]] = field(default_factory=list)


def deduplicate(
    docs: Iterable[Document],
    threshold: float = 0.8,
    num_perm: int = 128,
    *,
    shingle_size: int = 5,
    seed: int = 1,
    stats: DedupStats | None = None,
    keep_examples: int = 5,
) -> Iterator[Document]:
    """Stream documents, dropping exact and near duplicates.

    Single pass, first-writer-wins: the first copy of a cluster survives and
    the rest are dropped. That is what production pipelines do, and it means
    the output order depends on the input order. If you want the *best* copy
    of each cluster rather than the first, you need a second pass, and the
    chapter says why that is usually not worth it.

    Args:
        docs: Input documents.
        threshold: Jaccard similarity at which two documents are duplicates.
        num_perm: MinHash signature length.
        shingle_size: Words per shingle.
        seed: Permutation seed. Must be constant across a corpus.
        stats: Optional ``DedupStats`` to fill in.
        keep_examples: How many duplicate pairs to record for the report.

    Yields:
        The surviving documents.
    """
    exact = ExactDeduper()
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    signatures: dict[str, MinHash] = {}
    st = stats if stats is not None else DedupStats()
    st.threshold = threshold
    st.num_perm = num_perm
    st.bands, st.rows = lsh.bands, lsh.rows

    for doc in docs:
        st.n_in += 1
        if exact.is_duplicate(doc.text):
            st.n_exact += 1
            continue
        sig = MinHash.from_text(
            doc.text, n=shingle_size, num_perm=num_perm, seed=seed
        )
        hit: tuple[str, float] | None = None
        for key in lsh.query(sig):
            est = sig.jaccard(signatures[key])
            # The band query only says "probably similar". Confirming with
            # the signature estimate is cheap and removes the false
            # positives the S-curve leaves below the threshold.
            if est >= threshold:
                hit = (key, est)
                break
        if hit is not None:
            st.n_near += 1
            if len(st.examples) < keep_examples:
                st.examples.append((doc.doc_id, hit[0], hit[1]))
            continue
        lsh.insert(doc.doc_id, sig)
        signatures[doc.doc_id] = sig
        st.n_out += 1
        yield doc


def dedup_report(stats: DedupStats) -> str:
    """Human-readable summary of a dedup pass."""
    total = max(stats.n_in, 1)
    lines = [
        f"dedup: threshold={stats.threshold} num_perm={stats.num_perm} "
        f"bands={stats.bands} rows={stats.rows}",
        f"  in            {stats.n_in:>10}",
        f"  exact dupes   {stats.n_exact:>10}  ({stats.n_exact / total:.1%})",
        f"  near dupes    {stats.n_near:>10}  ({stats.n_near / total:.1%})",
        f"  kept          {stats.n_out:>10}  ({stats.n_out / total:.1%})",
    ]
    if stats.examples:
        lines.append("  sample duplicate pairs (doc_id, matched, jaccard):")
        for a, b, s in stats.examples:
            lines.append(f"    {a} ~ {b}  {s:.3f}")
    return "\n".join(lines)


def n_gram_overlap(a: str, b: str, n: int = 13) -> float:
    """Fraction of ``a``'s word n-grams that also occur in ``b``.

    The asymmetry is the point. For contamination you ask "how much of this
    eval item appears in the training corpus", not "how similar are these
    two strings". GPT-3 used 13-gram overlap for exactly this
    (arXiv:2005.14165); 13 words is long enough that an accidental match is
    vanishingly unlikely in natural text and short enough to catch a
    paraphrase-free copy.

    Args:
        a: The needle, usually an evaluation item.
        b: The haystack, usually a training document.
        n: N-gram width in words.

    Returns:
        Overlap in ``[0, 1]``. Returns 0.0 if ``a`` is shorter than ``n``
        words, because a short string cannot be evidence of contamination.
    """
    aw = [w for w in _WORD_SPLIT.split(a.strip().lower()) if w]
    bw = [w for w in _WORD_SPLIT.split(b.strip().lower()) if w]
    if len(aw) < n or len(bw) < n:
        return 0.0
    a_grams = [" ".join(aw[i : i + n]) for i in range(len(aw) - n + 1)]
    b_grams = {" ".join(bw[i : i + n]) for i in range(len(bw) - n + 1)}
    hits = sum(1 for g in a_grams if g in b_grams)
    return hits / len(a_grams)


def contamination_scan(
    corpus_iter: Iterable[Document | str],
    eval_texts: Iterable[str],
    n: int = 13,
) -> dict[str, Any]:
    """Check an evaluation set against a training corpus for n-gram overlap.

    Builds the n-gram set of every eval item once, then streams the corpus
    past it. One pass over the corpus, memory proportional to the eval set,
    which is the only arrangement that works when the corpus is 10 TB and the
    eval set is 2 MB.

    Ch25's rule: report the contaminated fraction next to every benchmark
    number, or the number means nothing. A model that has seen the test set
    scores well and has learned nothing.

    Args:
        corpus_iter: Training documents (``Document`` or plain strings).
        eval_texts: Evaluation items to check for.
        n: N-gram width in words.

    Returns:
        A dict with ``n``, ``n_eval``, ``n_docs``, ``n_contaminated``,
        ``contaminated_frac``, and ``hits`` (a list of
        ``{eval_index, doc_id, overlap}`` records).
    """
    items = list(eval_texts)
    eval_grams: list[set[str]] = []
    for text in items:
        words = [w for w in _WORD_SPLIT.split(text.strip().lower()) if w]
        if len(words) < n:
            eval_grams.append(set())
            continue
        eval_grams.append(
            {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}
        )

    # Invert: gram -> eval item indices. One dict lookup per corpus n-gram
    # instead of one pass per eval item.
    index: dict[str, set[int]] = defaultdict(set)
    for i, grams in enumerate(eval_grams):
        for g in grams:
            index[g].add(i)

    hits: list[dict[str, Any]] = []
    contaminated: set[int] = set()
    n_docs = 0
    for item in corpus_iter:
        n_docs += 1
        text = item.text if isinstance(item, Document) else str(item)
        doc_id = item.doc_id if isinstance(item, Document) else f"doc{n_docs - 1}"
        words = [w for w in _WORD_SPLIT.split(text.strip().lower()) if w]
        if len(words) < n:
            continue
        touched: dict[int, int] = defaultdict(int)
        for i in range(len(words) - n + 1):
            for idx in index.get(" ".join(words[i : i + n]), ()):
                touched[idx] += 1
        for idx, count in touched.items():
            total = max(len(eval_grams[idx]), 1)
            hits.append(
                {
                    "eval_index": idx,
                    "doc_id": doc_id,
                    "overlap": count / total,
                }
            )
            contaminated.add(idx)

    return {
        "n": n,
        "n_eval": len(items),
        "n_docs": n_docs,
        "n_contaminated": len(contaminated),
        "contaminated_frac": len(contaminated) / max(len(items), 1),
        "hits": hits,
    }
