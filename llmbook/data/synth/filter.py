"""Filtering synthetic data is a different problem, and needs different instruments.

Chapter 48 (Synthetic Data).

Chapter 6 built a filtering pipeline for web text, and its instincts are wrong
here in almost every particular. Web filtering removes garbage: the signal is
that bad documents *look* bad, and the filter's job is to find text that is
obviously not worth learning from.

**Synthetic data is never obviously bad.** It is fluent by construction,
well-formed by construction, and on-topic by construction, because it was
produced by a model optimized for exactly those properties. Every heuristic
from Chapter 6 passes it. A quality classifier trained to distinguish good web
text from bad web text will rate a confidently wrong synthetic answer very
highly, because it is well-written.

So the three things you are actually filtering for are different:

**Correctness.** Fluent and wrong is the dominant failure mode, and it is
invisible to every surface heuristic. There are exactly two instruments.
*Verification* executes something — run the code against tests, check the
maths against a solver, validate the JSON against the schema. It is cheap,
exact, and available only for checkable domains. *Judging* asks a model and
imports every bias from Chapter 24, self-preference most damagingly, because
the judge is frequently the same family as the generator.

**Diversity.** The filter with no web analogue, and the one that matters most.
A generator has a preferred sentence length, a preferred structure, a small
set of favourite openings. Ten thousand samples from it are ten thousand draws
from a narrow distribution. Three instruments, each with a budget you enforce:
the distinct n-gram ratio catches surface repetition with a floor *per round*;
embedding-space clustering catches topic and structure collapse with a cap per
cluster; and the length distribution catches the short-and-formulaic drift,
compared against the seed set.

**Semantic duplication.** Chapter 6 found near-duplicates with MinHash over
shingles, which finds documents that share wording. Synthetic near-duplicates
frequently share no wording at all: two answers to the same question, written
differently, teaching the same thing. Lexical dedup does not see them.
Embedding-space detection does, at the cost of a threshold you must calibrate.
Run both, in that order, and report how much each removed.

One consequence is operational and worth stating plainly. In a web pipeline,
deduplication is the highest-leverage cleaning step. In a synthetic pipeline,
the highest-leverage step is the verifier, and the second is the diversity
budget. **Spending your effort on the same stage that worked last time is the
most common way a synthetic corpus ends up large, clean, fluent, and useless.**

The lexical dedup path reuses ``llmbook.data.dedup`` from Chapter 6 unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from llmbook.data.synth.provenance import Example
from llmbook.data.synth.reject import distinct_ngrams

DEFAULT_MINHASH_THRESHOLD = 0.8
DEFAULT_COSINE_THRESHOLD = 0.95
DEFAULT_CLUSTER_CAP = 40


@dataclass(frozen=True)
class ProbeSet:
    """A fixed human-written reference that is never regenerated.

    The stationary reference the chapter argues for. Measure drift against
    this rather than against last round, because a corpus compared only to its
    own previous version cannot see a drift that compounds — every round looks
    like a small change from the one before it.
    """

    texts: tuple[str, ...]
    name: str = "probe"

    def kl_against(self, examples: Sequence[Example], n: int = 4) -> float:
        """Symmetric KL between the probe's and the round's n-gram distributions.

        Symmetric because neither side is the reference in the information-
        theoretic sense: the probe is fixed and human, the round is what you
        made, and a divergence in either direction is the same finding.
        """
        p = _ngram_distribution(self.texts, n)
        q = _ngram_distribution([e.text for e in examples], n)
        return _symmetric_kl(p, q)

    def length_ratio(self, examples: Sequence[Example]) -> float:
        """Round mean length over probe mean length. Below 1 is the drift."""
        probe = _mean_words(self.texts)
        got = _mean_words([e.text for e in examples])
        return got / probe if probe else 0.0


@dataclass
class FilterReport:
    """The four counts are the report. Read them as a ratio, not a total."""

    counts: list[int]
    distinct_4gram: float
    probe_kl: float
    kept: list[Example]
    length_ratio: float = 0.0
    largest_cluster_share: float = 0.0

    @property
    def stages(self) -> dict[str, int]:
        names = ("generated", "verified", "lexical_dedup", "semantic_dedup", "capped")
        return dict(zip(names, self.counts))

    def diagnosis(self) -> str:
        """What the shape of the counts says. This is the whole point of them.

        A pipeline where the verifier removes 60 percent is working. One where
        the verifier removes 2 percent and the semantic dedup removes 70
        percent is generating the same example over and over, and you should
        fix the prompts rather than the filter.
        """
        stages = self.stages
        total = max(stages["generated"], 1)
        verified_drop = 1 - stages["verified"] / total
        semantic_drop = (
            1 - stages["semantic_dedup"] / stages["lexical_dedup"]
            if stages["lexical_dedup"]
            else 0.0
        )
        if verified_drop < 0.05 and semantic_drop > 0.5:
            return (
                "the verifier removed almost nothing and semantic dedup "
                "removed most of it: the pipeline is generating the same "
                "example repeatedly. Fix the prompts, not the filter."
            )
        if verified_drop < 0.05:
            return (
                "the verifier removed almost nothing, which usually means it "
                "is not actually checking anything. Read thirty verified "
                "examples by hand before trusting this round."
            )
        if self.length_ratio and self.length_ratio < 0.75:
            return (
                f"kept completions are {self.length_ratio:.0%} of the probe "
                "set's length: short and formulaic drift, the earliest "
                "visible sign of concentration."
            )
        return "counts look healthy; read thirty examples anyway."

    def render(self) -> str:
        lines = ["stage counts:"]
        lines.extend(f"  {name:<16} {n:>8}" for name, n in self.stages.items())
        lines.append(f"  distinct 4-gram    {self.distinct_4gram:>8.3f}")
        lines.append(f"  probe KL           {self.probe_kl:>8.3f}")
        lines.append(f"  length ratio       {self.length_ratio:>8.3f}")
        lines.append(f"  largest cluster    {self.largest_cluster_share:>8.1%}")
        lines.append("")
        lines.append(self.diagnosis())
        return "\n".join(lines)


def minhash_dedup(
    examples: Sequence[Example], threshold: float = DEFAULT_MINHASH_THRESHOLD
) -> list[Example]:
    """Lexical near-duplicate removal, reusing Chapter 6's machinery.

    ``llmbook.data.dedup`` is imported lazily so this module stays importable
    in a checkout where Part I has not landed yet, and falls back to exact
    content dedup with a note rather than silently doing nothing.
    """
    try:
        from llmbook.data.dedup import MinHash, MinHashLSH
    except ImportError:  # pragma: no cover - depends on the checkout
        seen: set[str] = set()
        out: list[Example] = []
        for example in examples:
            key = " ".join(example.text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            out.append(example)
        return out

    lsh = MinHashLSH(threshold=threshold)
    kept: list[Example] = []
    for i, example in enumerate(examples):
        sig = MinHash.from_text(example.text)
        if lsh.query(sig):
            continue
        lsh.insert(str(i), sig)
        kept.append(example)
    return kept


def embed_dedup(
    examples: Sequence[Example],
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
    embedder: object | None = None,
) -> list[Example]:
    """Semantic near-duplicate removal. The case MinHash cannot see.

    Two answers to the same question written differently share no shingles and
    teach the same thing. This finds them, at the cost of a threshold you must
    calibrate and a false-positive rate that discards genuinely different
    examples. Report how much it removed alongside how much MinHash removed;
    if this stage is doing most of the work, the problem is upstream.
    """
    if len(examples) < 2:
        return list(examples)
    vectors = _embed([e.text for e in examples], embedder)  # (N, D)
    kept: list[Example] = []
    kept_rows: list[int] = []
    for i, example in enumerate(examples):
        if kept_rows:
            sims = vectors[kept_rows] @ vectors[i]  # (k,)
            if float(sims.max()) >= cosine_threshold:
                continue
        kept.append(example)
        kept_rows.append(i)
    return kept


def cap_per_cluster(
    examples: Sequence[Example],
    k: int = DEFAULT_CLUSTER_CAP,
    *,
    n_clusters: int = 8,
    embedder: object | None = None,
    seed: int = 0,
) -> list[Example]:
    """The diversity budget: at most ``k`` examples from any one cluster.

    A budget rather than a metric. Measuring topic collapse and then keeping
    the corpus anyway is how a pipeline produces a report nobody acts on;
    capping is what makes the measurement load-bearing.
    """
    if len(examples) <= k:
        return list(examples)
    labels = _cluster([e.text for e in examples], n_clusters, embedder, seed)
    counts: dict[int, int] = {}
    out: list[Example] = []
    for example, label in zip(examples, labels):
        if counts.get(label, 0) >= k:
            continue
        counts[label] = counts.get(label, 0) + 1
        out.append(
            type(example)(
                text=example.text,
                provenance=example.provenance,
                verified=example.verified,
                score=example.score,
                instruction=example.instruction,
                response=example.response,
                cluster=int(label),
            )
        )
    return out


def filter_round(
    exs: list[Example], probe: ProbeSet, cap: int = 40
) -> FilterReport:
    """Verify, lexically dedup, semantically dedup, cap clusters."""
    a = [e for e in exs if e.verified]  # correctness
    b = minhash_dedup(a, threshold=0.8)  # lexical (Ch 6)
    c = embed_dedup(b, cosine_threshold=0.95)  # semantic
    d = cap_per_cluster(c, k=cap)  # diversity budget
    return FilterReport(
        counts=[len(exs), len(a), len(b), len(c), len(d)],
        distinct_4gram=distinct_ngrams([e.text for e in d], n=4),
        probe_kl=probe.kl_against(d),  # drift vs fixed set
        kept=d,
        length_ratio=probe.length_ratio(d),
        largest_cluster_share=_largest_cluster_share(d),
    )


@dataclass
class DiversityBudget:
    """The three instruments and their budgets, checked together.

    Enforced per round rather than per corpus. A corpus-level average hides a
    collapse that started three rounds ago and is now most of what you are
    producing.
    """

    min_distinct_4gram: float = 0.35
    max_cluster_share: float = 0.15
    min_length_ratio: float = 0.75
    history: list[dict[str, float]] = field(default_factory=list)

    def check(self, report: FilterReport) -> list[str]:
        row = {
            "distinct_4gram": report.distinct_4gram,
            "largest_cluster_share": report.largest_cluster_share,
            "length_ratio": report.length_ratio,
            "probe_kl": report.probe_kl,
        }
        self.history.append(row)
        findings: list[str] = []
        if report.distinct_4gram < self.min_distinct_4gram:
            findings.append(
                f"distinct 4-gram ratio {report.distinct_4gram:.2f} is below "
                f"{self.min_distinct_4gram:.2f}: the generator's voice is "
                "taking over"
            )
        if report.largest_cluster_share > self.max_cluster_share:
            findings.append(
                f"largest cluster holds {report.largest_cluster_share:.0%} of "
                f"the round, above {self.max_cluster_share:.0%}: one prompt "
                "template is dominating"
            )
        if report.length_ratio and report.length_ratio < self.min_length_ratio:
            findings.append(
                f"length ratio against the probe set is "
                f"{report.length_ratio:.2f}, below {self.min_length_ratio:.2f}"
            )
        return findings


# ---------------------------------------------------------------------------
# Small local implementations, so the filter runs with no model downloaded.
# ---------------------------------------------------------------------------


def _embed(texts: Sequence[str], embedder: object | None = None) -> np.ndarray:
    """(N, D) L2-normalized vectors. Reuses the RAG hashing embedder.

    Not a semantic model. It captures lexical overlap, which means it catches
    *some* paraphrase — enough for the pipeline and the tests to run offline —
    and misses the case where two answers share no vocabulary. Swap a real
    sentence encoder in through ``embedder`` for production; the threshold you
    calibrate is a property of the encoder and does not transfer.
    """
    if embedder is not None:
        return np.asarray(embedder.encode(list(texts)))  # type: ignore[attr-defined]
    from llmbook.rag.index import HashingEmbedder

    return HashingEmbedder(dim=128, ngram=5).encode(list(texts))


def _cluster(
    texts: Sequence[str],
    n_clusters: int,
    embedder: object | None,
    seed: int,
) -> list[int]:
    """k-means over the embeddings, with a fixed seed and a fixed iteration count.

    Fixed rather than converged on purpose: a clustering that varies run to run
    makes the cluster cap non-deterministic, and then two identical corpora
    filter to different sizes.
    """
    vectors = _embed(texts, embedder)  # (N, D)
    n = min(n_clusters, len(texts))
    rng = np.random.default_rng(seed)
    centres = vectors[rng.choice(len(texts), size=n, replace=False)]  # (k, D)
    labels = np.zeros(len(texts), dtype=np.int64)
    for _ in range(10):
        sims = vectors @ centres.T  # (N, k)
        labels = np.argmax(sims, axis=1)  # (N,)
        for j in range(n):
            members = vectors[labels == j]
            if members.size:
                centre = members.mean(axis=0)
                norm = float(np.linalg.norm(centre))
                centres[j] = centre / norm if norm else centre
    return [int(x) for x in labels]


def _largest_cluster_share(examples: Sequence[Example]) -> float:
    if not examples:
        return 0.0
    labels = [e.cluster for e in examples if e.cluster >= 0]
    if not labels:
        labels = _cluster([e.text for e in examples], 8, None, 0)
    counts: dict[int, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return max(counts.values()) / len(labels)


def _ngram_distribution(texts: Sequence[str], n: int) -> dict[tuple[str, ...], float]:
    counts: dict[tuple[str, ...], float] = {}
    total = 0
    for text in texts:
        tokens = text.lower().split()
        for i in range(max(0, len(tokens) - n + 1)):
            gram = tuple(tokens[i : i + n])
            counts[gram] = counts.get(gram, 0.0) + 1.0
            total += 1
    return {k: v / total for k, v in counts.items()} if total else {}


def _symmetric_kl(
    p: dict[tuple[str, ...], float], q: dict[tuple[str, ...], float]
) -> float:
    """Jensen-Shannon-style symmetric divergence with additive smoothing.

    Smoothed because an n-gram present in one distribution and absent from the
    other is the common case, and an unsmoothed KL is infinite the moment that
    happens — which is every round.
    """
    keys = set(p) | set(q)
    if not keys:
        return 0.0
    eps = 1.0 / (len(keys) + 1)
    total = 0.0
    for key in keys:
        pv = p.get(key, 0.0) + eps
        qv = q.get(key, 0.0) + eps
        total += 0.5 * (pv * math.log(pv / qv) + qv * math.log(qv / pv))
    return total


def _mean_words(texts: Sequence[str]) -> float:
    counts = [len(t.split()) for t in texts]
    return sum(counts) / len(counts) if counts else 0.0
