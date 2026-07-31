"""Quality filters: heuristics first, then a learned classifier.

Chapter 6 (Building the Data Pipeline).

Filtering is where most of the win in a pretraining corpus comes from, and
almost none of the glamour. The ordering here is deliberate and it is the
ordering the chapter argues for:

1. Cheap heuristics that reject obvious garbage in microseconds.
2. A small learned classifier that scores what survived.
3. (Elsewhere) dedup, which is expensive and should only see the survivors.

The heuristic thresholds are the Gopher set (Rae et al., arXiv:2112.11446)
with the numbers written out and justified, because a threshold you cannot
justify is a threshold you cannot tune. Every filter is a class with its
thresholds as constructor arguments, so a config file can move them and the
book can show what moves.

The honest caveat: every one of these numbers is corpus-dependent. Applied to
a code corpus, ``EndsWithPunctuationFilter`` deletes almost everything, and
``MeanWordLengthFilter`` deletes the rest. Filters are not universal; they
are a contract between you and one corpus.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

from llmbook.data.extract import Document

# The English function words used by the Gopher stop-word check. A document
# of real prose contains several of these; a keyword-stuffed SEO page does
# not, because those pages are lists of nouns.
_STOP_WORD_TEXT = """
the be to of and that have with this from they will would there their
what about which when make can like time just him know take into your
some could them than then now look only come its over also back after
use two how our work first well way even new want because any these
give day most us is are was were a an in on for it at as by or not
"""
STOP_WORDS = frozenset(_STOP_WORD_TEXT.split())

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_TOKEN = re.compile(r"\S+")

# Straight and curly closers both count; scraped prose has plenty of each.
TERMINAL_PUNCT = (".", "!", "?", '"', "'", ")", ":", "\u201d", "\u2019")


@dataclass
class FilterResult:
    """Why a document was kept or dropped.

    Carrying the reason string is what makes ``FilterPipeline.report()``
    possible, and the report is the artifact you actually look at when a
    corpus comes out the wrong size.
    """

    keep: bool
    reason: str | None = None
    score: float | None = None

    def __bool__(self) -> bool:
        return self.keep


class Filter(Protocol):
    """Anything callable from ``Document`` to ``FilterResult``."""

    name: str

    def __call__(self, doc: Document) -> FilterResult: ...


class BaseFilter(ABC):
    """Convenience base: gives every filter a name and a repr."""

    name: str = "filter"

    @abstractmethod
    def __call__(self, doc: Document) -> FilterResult:
        """Judge one document."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class LengthFilter(BaseFilter):
    """Drop documents outside a word-count band.

    Lower bound 50 words: below that there is not enough context for
    next-token prediction to learn anything but unigram statistics, and short
    fragments are overwhelmingly navigation and error pages. Upper bound
    100k words: past that you are usually looking at a concatenated dump, a
    log file, or a dictionary, all of which have pathological statistics.
    """

    name = "length"

    def __init__(self, min_words: int = 50, max_words: int = 100_000) -> None:
        self.min_words = min_words
        self.max_words = max_words

    def __call__(self, doc: Document) -> FilterResult:
        n = len(doc.text.split())
        if n < self.min_words:
            return FilterResult(False, f"too_short({n})", float(n))
        if n > self.max_words:
            return FilterResult(False, f"too_long({n})", float(n))
        return FilterResult(True, None, float(n))


class MeanWordLengthFilter(BaseFilter):
    """Drop documents whose mean word length is implausible for prose.

    English prose sits at 4-5 characters per word. Below 3 you are looking at
    tokenized-and-respaced text, OCR noise, or a column of single letters.
    Above 10 you have base64, a minified script, or a chemical database. The
    Gopher band is [3, 10] and it survives contact with real data.
    """

    name = "mean_word_length"

    def __init__(self, min_len: float = 3.0, max_len: float = 10.0) -> None:
        self.min_len = min_len
        self.max_len = max_len

    def __call__(self, doc: Document) -> FilterResult:
        words = doc.text.split()
        if not words:
            return FilterResult(False, "empty", 0.0)
        mean = sum(len(w) for w in words) / len(words)
        if mean < self.min_len:
            return FilterResult(False, f"words_too_short({mean:.2f})", mean)
        if mean > self.max_len:
            return FilterResult(False, f"words_too_long({mean:.2f})", mean)
        return FilterResult(True, None, mean)


class SymbolRatioFilter(BaseFilter):
    """Gopher's symbol check: hashes and ellipses relative to words.

    A high ``#``-to-word ratio means the text is a heading dump or a
    hashtag wall. A high ``...``-to-word ratio means the text is a page of
    truncated previews ("Read the full story..."), which is the single most
    common shape of scraped index pages. Gopher's threshold is 0.1 for each;
    prose essentially never reaches it.
    """

    name = "symbol_ratio"

    def __init__(self, max_hash_ratio: float = 0.1, max_ellipsis_ratio: float = 0.1) -> None:
        self.max_hash_ratio = max_hash_ratio
        self.max_ellipsis_ratio = max_ellipsis_ratio

    def __call__(self, doc: Document) -> FilterResult:
        words = doc.text.split()
        n = max(len(words), 1)
        hashes = doc.text.count("#") / n
        ellipses = (doc.text.count("...") + doc.text.count("…")) / n
        worst = max(hashes, ellipses)
        if hashes > self.max_hash_ratio:
            return FilterResult(False, f"hash_ratio({hashes:.3f})", worst)
        if ellipses > self.max_ellipsis_ratio:
            return FilterResult(False, f"ellipsis_ratio({ellipses:.3f})", worst)
        return FilterResult(True, None, worst)


class RepetitionFilter(BaseFilter):
    """Drop documents that mostly repeat themselves.

    Two signals, both from Gopher. First, the fraction of duplicated lines
    and paragraphs: above 0.3 the document is a template, a changelog, or a
    forum page where every post has the same signature. Second, the fraction
    of the document occupied by its single most common n-gram: a healthy
    document's top bigram covers a few percent, while spam covers tens of
    percent.

    This matters more than it looks. Repeated text is the fastest known way
    to make a model memorize verbatim, and memorized training text is both a
    privacy problem (Ch26) and a benchmark-contamination problem (Ch25).
    """

    name = "repetition"

    def __init__(
        self,
        max_dup_line_frac: float = 0.30,
        max_dup_para_frac: float = 0.30,
        top_ngram: tuple[int, float] = (2, 0.20),
    ) -> None:
        self.max_dup_line_frac = max_dup_line_frac
        self.max_dup_para_frac = max_dup_para_frac
        self.top_ngram_n, self.top_ngram_frac = top_ngram

    @staticmethod
    def _dup_fraction(chunks: list[str]) -> float:
        """Fraction of *characters* sitting in a repeated chunk."""
        chunks = [c.strip() for c in chunks if c.strip()]
        if not chunks:
            return 0.0
        total = sum(len(c) for c in chunks)
        seen: set[str] = set()
        dup = 0
        for c in chunks:
            if c in seen:
                dup += len(c)
            else:
                seen.add(c)
        return dup / max(total, 1)

    def __call__(self, doc: Document) -> FilterResult:
        lines = doc.text.split("\n")
        paras = doc.text.split("\n\n")
        dup_lines = self._dup_fraction(lines)
        if dup_lines > self.max_dup_line_frac:
            return FilterResult(False, f"dup_lines({dup_lines:.2f})", dup_lines)
        dup_paras = self._dup_fraction(paras)
        if dup_paras > self.max_dup_para_frac:
            return FilterResult(False, f"dup_paras({dup_paras:.2f})", dup_paras)

        words = doc.text.split()
        n = self.top_ngram_n
        if len(words) >= n * 2:
            grams = Counter(
                " ".join(words[i : i + n]) for i in range(len(words) - n + 1)
            )
            gram, count = grams.most_common(1)[0]
            frac = count * len(gram.split()) / len(words)
            if frac > self.top_ngram_frac:
                return FilterResult(False, f"top_{n}gram({frac:.2f})", frac)
            return FilterResult(True, None, frac)
        return FilterResult(True, None, max(dup_lines, dup_paras))


class StopwordFilter(BaseFilter):
    """Require a minimum count of English function words.

    Gopher requires at least two of a small stop-word list to appear. The
    logic is that function words are what makes text *grammatical*: a page
    that is a list of product names has content words and nothing else. Only
    apply this to English; the ``LanguageFilter`` should run first.
    """

    name = "stopwords"

    def __init__(self, min_stopwords: int = 2, min_ratio: float = 0.0) -> None:
        self.min_stopwords = min_stopwords
        self.min_ratio = min_ratio

    def __call__(self, doc: Document) -> FilterResult:
        words = [w.lower() for w in _WORD.findall(doc.text)]
        if not words:
            return FilterResult(False, "no_words", 0.0)
        present = {w for w in words if w in STOP_WORDS}
        ratio = sum(1 for w in words if w in STOP_WORDS) / len(words)
        if len(present) < self.min_stopwords:
            return FilterResult(False, f"few_stopwords({len(present)})", ratio)
        if ratio < self.min_ratio:
            return FilterResult(False, f"stopword_ratio({ratio:.3f})", ratio)
        return FilterResult(True, None, ratio)


class EndsWithPunctuationFilter(BaseFilter):
    """Require most lines to end in terminal punctuation.

    A prose paragraph ends with a full stop. A navigation menu does not. The
    Gopher threshold is that at least 90% of lines must end in punctuation
    when the check is used at all; here the default is 0.6, because
    ``strip_html`` emits headings on their own lines and headings do not end
    in full stops. Set it to 0.9 on a clean text corpus, and turn the filter
    off entirely for code.
    """

    name = "ends_with_punct"

    def __init__(self, min_ratio: float = 0.6, min_line_words: int = 3) -> None:
        self.min_ratio = min_ratio
        self.min_line_words = min_line_words

    def __call__(self, doc: Document) -> FilterResult:
        lines = [
            ln.strip()
            for ln in doc.text.split("\n")
            if len(ln.split()) >= self.min_line_words
        ]
        if not lines:
            return FilterResult(False, "no_prose_lines", 0.0)
        good = sum(1 for ln in lines if ln.endswith(TERMINAL_PUNCT))
        ratio = good / len(lines)
        if ratio < self.min_ratio:
            return FilterResult(False, f"unpunctuated({ratio:.2f})", ratio)
        return FilterResult(True, None, ratio)


class LanguageFilter(BaseFilter):
    """Keep documents in an allowed language above a confidence floor.

    The confidence floor is the important half. Dropping everything the
    detector is unsure about costs a few percent of real data and removes a
    long tail of mixed-script junk, machine translation, and code that the
    detector guessed at. FineWeb uses 0.65 with fastText; 0.5 is reasonable
    for the heuristic detector in ``extract.py``, which is less confident by
    construction.
    """

    name = "language"

    def __init__(
        self,
        allowed: Iterable[str] = ("en",),
        min_confidence: float = 0.5,
    ) -> None:
        self.allowed = frozenset(allowed)
        self.min_confidence = min_confidence

    def __call__(self, doc: Document) -> FilterResult:
        if doc.lang not in self.allowed:
            return FilterResult(False, f"lang({doc.lang})", doc.lang_conf)
        if doc.lang_conf < self.min_confidence:
            return FilterResult(
                False, f"lang_conf({doc.lang_conf:.2f})", doc.lang_conf
            )
        return FilterResult(True, None, doc.lang_conf)


class PerplexityFilter(BaseFilter):
    """Drop documents a reference language model finds absurd.

    CCNet (arXiv:1911.00359) trains a small KenLM model on Wikipedia and
    keeps the low-perplexity third of Common Crawl. The subtlety, and the
    reason this filter is off by default in the book's configs: low
    perplexity under a Wikipedia model means "reads like Wikipedia", not
    "is good". Filter hard on it and your corpus loses conversational text,
    dialect, and anything stylistically far from the reference. That shows
    up much later as a model that cannot write like a person.

    Args:
        scorer: Callable from text to perplexity. Supply your own; a KenLM
            model, a small GPT, anything. If ``None``, the filter lazily
            builds a unigram scorer from the first ``warmup`` documents it
            sees, which is enough to catch character soup and nothing else.
        max_perplexity: Documents above this are dropped.
    """

    name = "perplexity"

    def __init__(
        self,
        scorer: Any = None,
        max_perplexity: float = 1000.0,
        warmup: int = 200,
    ) -> None:
        self.scorer = scorer
        self.max_perplexity = max_perplexity
        self.warmup = warmup
        self._counts: Counter[str] = Counter()
        self._total = 0
        self._seen = 0

    def _fallback_score(self, text: str) -> float:
        words = text.lower().split()
        if not words:
            return float("inf")
        if self._seen < self.warmup:
            self._counts.update(words)
            self._total += len(words)
            self._seen += 1
            return 1.0  # still warming up; keep everything
        vocab = max(len(self._counts), 1)
        logp = 0.0
        for w in words:
            # Add-one smoothing, so an unseen word is unlikely but not fatal.
            p = (self._counts[w] + 1) / (self._total + vocab)
            logp += math.log(p)
        return math.exp(-logp / len(words))

    def __call__(self, doc: Document) -> FilterResult:
        if self.scorer is not None:
            ppl = float(self.scorer(doc.text))
        else:
            ppl = self._fallback_score(doc.text)
        if ppl > self.max_perplexity:
            return FilterResult(False, f"perplexity({ppl:.1f})", ppl)
        return FilterResult(True, None, ppl)


class ClassifierQualityFilter(BaseFilter):
    """Logistic regression on hashed bigrams, in numpy, trained here.

    This is the shape of the classifier that made the GPT-3 WebText filter
    and every FineWeb-EDU-style "educational value" scorer work: take a small
    set of pages you consider good, a large set of random crawl as negatives,
    and learn to tell them apart. It is crude and it works, because the
    decision boundary you need is not subtle.

    The hashing trick keeps it dependency-free: instead of building a
    vocabulary, hash each unigram and bigram into one of ``n_features``
    buckets. Collisions are noise the model absorbs. No sklearn, no vocab
    file, no fitting step that has to be repeated when new words appear.

    Train it on a *few hundred* positives at minimum. Trained on ten
    examples it will memorize them, report 1.0 on everything it saw, and
    score real data at random. The book's demo does exactly that, at small
    scale, and says so.
    """

    name = "classifier"

    def __init__(
        self,
        threshold: float = 0.5,
        n_features: int = 2**16,
        lr: float = 0.5,
        epochs: int = 40,
        l2: float = 1e-4,
        seed: int = 1337,
    ) -> None:
        self.threshold = threshold
        self.n_features = n_features
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.weights: Any = None
        self.bias: float = 0.0

    # ------------------------------------------------------------ features

    def _hash(self, feature: str) -> int:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.n_features

    def featurize(self, text: str) -> Any:
        """L2-normalized sparse-in-spirit dense vector of hashed n-grams."""
        import numpy as np

        vec = np.zeros(self.n_features, dtype=np.float32)
        words = _TOKEN.findall(text.lower())[:2000]
        for w in words:
            vec[self._hash(w)] += 1.0
        for a, b in pairwise(words):
            vec[self._hash(a + "_" + b)] += 1.0
        norm = float((vec * vec).sum()) ** 0.5
        # Normalizing means a 5000-word document does not simply outvote a
        # 200-word one; the classifier judges style, not size.
        if norm > 0:
            vec /= norm
        return vec

    # ------------------------------------------------------------ training

    def fit(self, pos: list[str], neg: list[str]) -> ClassifierQualityFilter:
        """Train on positive and negative example texts.

        Args:
            pos: Texts you want more of.
            neg: Texts you want less of. Random crawl works well.

        Returns:
            ``self``, so ``.fit(...).save(...)`` reads naturally.
        """
        import numpy as np

        if not pos or not neg:
            raise ValueError("need at least one positive and one negative example")
        x = np.stack([self.featurize(t) for t in pos + neg])
        y = np.concatenate(
            [np.ones(len(pos), dtype=np.float32), np.zeros(len(neg), dtype=np.float32)]
        )
        rng = np.random.default_rng(self.seed)
        w = np.zeros(self.n_features, dtype=np.float32)
        b = 0.0
        n = x.shape[0]
        for _ in range(self.epochs):
            order = rng.permutation(n)
            xb, yb = x[order], y[order]
            logits = xb @ w + b
            # Stable sigmoid: exp of a large positive number overflows, and
            # the overflow shows up as a silent nan in the gradient.
            probs = np.where(
                logits >= 0,
                1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60))),
                np.exp(np.clip(logits, -60, 60)) / (1.0 + np.exp(np.clip(logits, -60, 60))),
            )
            err = probs - yb
            grad_w = xb.T @ err / n + self.l2 * w
            grad_b = float(err.mean())
            w -= self.lr * grad_w
            b -= self.lr * grad_b
        self.weights = w
        self.bias = b
        return self

    def score(self, text: str) -> float:
        """Probability in ``[0, 1]`` that ``text`` looks like a positive."""
        if self.weights is None:
            raise RuntimeError("ClassifierQualityFilter is not trained; call fit()")
        import numpy as np

        z = float(self.featurize(text) @ self.weights + self.bias)
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -60, 60))))

    def __call__(self, doc: Document) -> FilterResult:
        s = self.score(doc.text)
        if s < self.threshold:
            return FilterResult(False, f"quality({s:.3f})", s)
        return FilterResult(True, None, s)

    # ---------------------------------------------------------------- serde

    def save(self, path: str | Path) -> Path:
        """Write weights as JSON. Small enough; readable in a diff."""
        if self.weights is None:
            raise RuntimeError("nothing to save; call fit() first")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Only non-zero weights are stored. A hashed model trained on a few
        # thousand documents touches a small fraction of its buckets.
        nz = [
            [int(i), float(v)]
            for i, v in enumerate(self.weights.tolist())
            if v != 0.0
        ]
        p.write_text(
            json.dumps(
                {
                    "n_features": self.n_features,
                    "threshold": self.threshold,
                    "bias": self.bias,
                    "weights": nz,
                },
                indent=None,
            )
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> ClassifierQualityFilter:
        import numpy as np

        data = json.loads(Path(path).read_text())
        clf = cls(
            threshold=float(data.get("threshold", 0.5)),
            n_features=int(data["n_features"]),
        )
        w = np.zeros(clf.n_features, dtype=np.float32)
        for i, v in data["weights"]:
            w[int(i)] = float(v)
        clf.weights = w
        clf.bias = float(data.get("bias", 0.0))
        return clf


@dataclass
class _StageStats:
    seen: int = 0
    kept: int = 0
    reasons: Counter[str] = field(default_factory=Counter)


class FilterPipeline:
    """Run filters in order, short-circuiting on the first rejection.

    Order matters twice over. It matters for cost (put the cheap filters
    first, since each one shrinks the input to the next) and it matters for
    correctness (``LanguageFilter`` must precede ``StopwordFilter``, which
    only knows English). The per-stage survival counts in ``.stats`` are what
    figure fig-06-01 plots, and the shape of that plot is the whole lesson:
    the first two filters do most of the work.
    """

    def __init__(self, filters: Iterable[Any]) -> None:
        self.filters = list(filters)
        self.stats: dict[str, _StageStats] = {
            getattr(f, "name", type(f).__name__): _StageStats()
            for f in self.filters
        }
        self.n_in = 0
        self.n_out = 0

    def __call__(self, doc: Document) -> FilterResult:
        self.n_in += 1
        for f in self.filters:
            name = getattr(f, "name", type(f).__name__)
            stage = self.stats[name]
            stage.seen += 1
            result = f(doc)
            if not result.keep:
                stage.reasons[result.reason or "rejected"] += 1
                return result
            stage.kept += 1
        self.n_out += 1
        return FilterResult(True, None, None)

    def run(self, docs: Iterable[Document]) -> Iterator[Document]:
        """Yield only the documents that survive every filter."""
        for doc in docs:
            if self(doc).keep:
                yield doc

    def report(self) -> str:
        """The per-stage survival table (fig-06-01)."""
        width = max((len(k) for k in self.stats), default=6)
        lines = [
            f"{'stage'.ljust(width)}  {'in':>8}  {'kept':>8}  {'drop':>8}  "
            f"{'survive':>8}  top reason",
            "-" * (width + 52),
        ]
        for name, s in self.stats.items():
            drop = s.seen - s.kept
            rate = s.kept / s.seen if s.seen else 0.0
            top = s.reasons.most_common(1)
            reason = f"{top[0][0]} x{top[0][1]}" if top else "-"
            lines.append(
                f"{name.ljust(width)}  {s.seen:>8}  {s.kept:>8}  {drop:>8}  "
                f"{rate:>7.1%}  {reason}"
            )
        overall = self.n_out / self.n_in if self.n_in else 0.0
        lines.append("-" * (width + 52))
        lines.append(
            f"{'TOTAL'.ljust(width)}  {self.n_in:>8}  {self.n_out:>8}  "
            f"{self.n_in - self.n_out:>8}  {overall:>7.1%}"
        )
        return "\n".join(lines)


def default_pipeline(
    languages: Iterable[str] = ("en",),
    min_words: int = 50,
) -> FilterPipeline:
    """The Ch6 chain, cheapest filter first."""
    return FilterPipeline(
        [
            LengthFilter(min_words=min_words),
            MeanWordLengthFilter(),
            SymbolRatioFilter(),
            LanguageFilter(allowed=languages),
            StopwordFilter(),
            RepetitionFilter(),
        ]
    )
