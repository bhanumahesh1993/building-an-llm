"""Answer extraction and normalization, where most harness bugs live.

Chapter 24 (Building a Reliable Evaluation Harness).

The chapter opens on a one-line extractor: find the first character in
``A-D`` and return it. On ``" C"`` it is right. On ``" B. Because the
pressure gradient..."`` it is right. On ``" Based on the passage, the answer
is A."`` it finds the ``B`` inside ``Based``, returns it, and scores a correct
answer as wrong. Nothing throws and nothing logs.

The interesting part is *when* that bug shows up. Not when the model is bad,
because a bad model rarely produces prose — it shows up when the model gets
**better**, as checkpoints learn to preface answers with a clause. Measured
accuracy goes down while the model goes up. On the run the chapter draws from,
the false-match rate was about nine percent of items and the reported score
moved seven points in the wrong direction across a milestone everyone could
see was an improvement. Two days went into looking for a regression in the
model. The regression was in a regular expression and the fix was a word
boundary.

That is the characteristic shape of a harness bug: not a crash, but a
systematic, silent, model-dependent distortion in one direction, sitting
between the model and every number you will ever publish.

The taxonomy, all of which this module handles explicitly:

* **The greedy match.** Anchor it, prefer an explicit cue, and take the *last*
  match rather than the first, because a model that reasons before answering
  states its conclusion last.
* **The unanchored number.** "we have 3 apples and 4 oranges, so 7" contains
  three numbers. Take the last, or require the answer marker the prompt asked
  for.
* **``\\boxed{}``.** Math datasets and math-tuned models wrap the final answer
  in it. An extractor that does not strip it compares ``\\boxed{42}`` against
  ``42`` and scores zero on every item the model got right. This is field
  seven of Chapter 25's comparability checklist by itself.
* **Numeric formatting.** ``1,000``, ``1000``, ``1000.0`` and ``$1,000`` are
  the same answer, and the rules must be applied to the **gold answer as well
  as the model's, symmetrically**, or you have built a one-sided normalizer
  that rejects correct answers formatted like the reference.
* **Casing and punctuation.** Standard and worth stating. Article stripping is
  standard for some open-answer benchmarks and not others, and it changes
  scores, so it is a flag.
* **The unparseable bucket.** Extraction failure returns ``None``. It is a
  *third outcome*, not a wrong answer. A benchmark with 12% unparseable
  outputs is telling you the prompt or the stop sequence is wrong; a benchmark
  with 12% silently-zeroed items is telling you nothing while lowering your
  score.

The discipline that makes this tractable is the fixture suite in
``tests/fixtures/extraction/``: a few hundred real outputs, including the ugly
ones, with the correct extraction labelled by hand once. It converts "does
this regex still work" from a judgment call into a test.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field

Extractor = Callable[[str], "str | None"]

_CUE = re.compile(r"(?:answer|option)\s*(?:is|:)\s*\(?([A-D])\)?", re.IGNORECASE)
_BARE = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")

# Numbers with optional sign, thousands separators, decimals, and exponent.
_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")
_ARTICLES = re.compile(r"\b(?:a|an|the)\b", re.IGNORECASE)
_PUNCT_EDGE = re.compile(r"^[\s\"'`(\[{]+|[\s\"'`)\]}.,;:!?]+$")
_WHITESPACE = re.compile(r"\s+")
_CURRENCY = str.maketrans("", "", "$€£¥%")


def extract_choice(text: str) -> str | None:
    """Last explicit cue wins; else last isolated letter; else None."""
    cues = _CUE.findall(text)
    if cues:
        return cues[-1].upper()
    bare = _BARE.findall(text)
    return bare[-1].upper() if bare else None


def strip_boxed(text: str) -> str:
    """Return the contents of the last ``\\boxed{...}``, or ``text`` unchanged.

    Brace-matched rather than regex-matched, because ``\\boxed{\\frac{1}{2}}``
    is common and ``\\boxed\\{([^}]*)\\}`` truncates it to ``\\frac{1``, which
    is a wrong answer that looks like an extraction.
    """
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return text
    i = start + len(marker)
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    if depth != 0:  # unterminated; the model was truncated mid-answer
        return text
    return "".join(out)


def extract_number(text: str, *, strip_box: bool = True) -> str | None:
    """The model's final numeric answer, normalized.

    The **last** number, not the first, because a worked solution states its
    conclusion last. An explicit ``#### 42`` marker, which is GSM8K's own
    convention, wins over positional heuristics when present.
    """
    if strip_box:
        text = strip_boxed(text)
    marker = text.rfind("####")
    if marker >= 0:
        tail = text[marker + 4 :]
        found = _NUMBER.findall(tail)
        if found:
            return normalize_number(found[0])
    found = _NUMBER.findall(text)
    if not found:
        return None
    return normalize_number(found[-1])


def normalize_number(value: str) -> str:
    """Canonical form of a numeric answer.

    ``1,000``, ``$1,000``, ``1000`` and ``1000.0`` all become ``1000``.
    Trailing zeros go because ``1000.0`` and ``1000`` are the same answer and
    an exact string match says otherwise.
    """
    cleaned = value.strip().translate(_CURRENCY).replace(",", "").replace(" ", "")
    try:
        num = float(cleaned)
    except ValueError:
        return cleaned
    if num == int(num) and abs(num) < 1e15:
        return str(int(num))
    return repr(num)


def extract_boxed(text: str) -> str | None:
    """The contents of the last ``\\boxed{}``, or ``None`` if there is none.

    Distinct from :func:`strip_boxed`, which is a normalizer and returns its
    input unchanged. This one reports failure, because a math-tuned model that
    stopped emitting ``\\boxed{}`` is a finding and not a zero.
    """
    if "\\boxed{" not in text:
        return None
    inner = strip_boxed(text)
    return None if inner == text else inner.strip()


def extract_after_cue(text: str, cue: str = "answer is") -> str | None:
    """Everything after the last occurrence of an explicit cue, one line."""
    lowered = text.lower()
    idx = lowered.rfind(cue.lower())
    if idx < 0:
        return None
    tail = text[idx + len(cue) :].lstrip(" :\t")
    line = tail.split("\n", 1)[0].strip()
    return line or None


def extract_first_line(text: str) -> str | None:
    """The first non-empty line. The right rule for a terse zero-shot format."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


@dataclass(frozen=True)
class NormalizationRules:
    """How two answers are compared, stated rather than assumed.

    Attributes:
        lowercase: Fold case.
        strip_punctuation: Drop leading and trailing quotes and terminators.
        collapse_whitespace: Runs of whitespace become one space.
        strip_articles: Drop ``a``, ``an``, ``the``. Standard for some
            open-answer benchmarks and not others, and it changes scores,
            which is why it is a flag and not a default.
        numeric: Apply :func:`normalize_number` when the answer parses as one.
        strip_boxed: Unwrap ``\\boxed{}`` before anything else.
        unicode_form: NFKC folds full-width digits and ligatures onto their
            ASCII equivalents, which matters the moment a model emits one.
        rule_id: Goes into the eval config as field seven. Change the rules,
            change the id, or the hash lies.
    """

    lowercase: bool = True
    strip_punctuation: bool = True
    collapse_whitespace: bool = True
    strip_articles: bool = False
    numeric: bool = False
    strip_boxed: bool = True
    unicode_form: str = "NFKC"
    rule_id: str = "default.v1"

    def apply(self, text: str) -> str:
        """Normalize one answer. Applied to gold and prediction alike."""
        out = text
        if self.strip_boxed:
            out = strip_boxed(out)
        out = unicodedata.normalize(self.unicode_form, out)
        if self.lowercase:
            out = out.lower()
        if self.strip_punctuation:
            out = _PUNCT_EDGE.sub("", out)
        if self.strip_articles:
            out = _ARTICLES.sub(" ", out)
        if self.collapse_whitespace:
            out = _WHITESPACE.sub(" ", out).strip()
        if self.numeric:
            candidate = normalize_number(out)
            if candidate:
                out = candidate
        return out

    def equal(self, pred: str | None, gold: str) -> bool:
        """Symmetric comparison. ``None`` is unparseable, which is not wrong.

        Callers must keep the two apart: ``equal(None, gold)`` is ``False``
        and ``pred is None`` is a different fact, recorded separately on the
        item record. Collapsing them is the mistake this signature exists to
        make visible.
        """
        if pred is None:
            return False
        return self.apply(pred) == self.apply(gold)


MC_RULES = NormalizationRules(
    strip_punctuation=True, strip_boxed=False, rule_id="mc.letter.v1"
)
MATH_RULES = NormalizationRules(
    numeric=True, strip_boxed=True, rule_id="math.boxed-last-number.v1"
)
QA_RULES = NormalizationRules(
    strip_articles=True, strip_boxed=False, rule_id="qa.exact-match.v1"
)


@dataclass
class ExtractionResult:
    """One extraction, with the failure kept as its own outcome.

    Attributes:
        pred: The extracted answer, or ``None`` when extraction failed.
        raw: The model's untouched output, so a fixture can be added later.
        rule_id: Which extractor and normalization ran.
    """

    pred: str | None
    raw: str
    rule_id: str

    @property
    def unparseable(self) -> bool:
        return self.pred is None


@dataclass
class ExtractorRegistry:
    """Named extractors, so the eval config can name one instead of a lambda.

    Field seven of the comparability checklist is "the extraction rule set",
    and a rule set you cannot name is a rule set you cannot record.
    """

    extractors: dict[str, tuple[Extractor, NormalizationRules]] = field(
        default_factory=dict
    )

    def register(
        self, name: str, extractor: Extractor, rules: NormalizationRules
    ) -> None:
        if name in self.extractors:
            raise ValueError(f"extraction id {name!r} is already registered")
        self.extractors[name] = (extractor, rules)

    def get(self, name: str) -> tuple[Extractor, NormalizationRules]:
        if name not in self.extractors:
            raise KeyError(
                f"unknown extraction id {name!r}; have "
                f"{sorted(self.extractors)}"
            )
        return self.extractors[name]

    def extract(self, name: str, text: str) -> ExtractionResult:
        extractor = self.get(name)[0]
        return ExtractionResult(pred=extractor(text), raw=text, rule_id=name)

    def score(self, name: str, text: str, gold: str) -> tuple[bool, str | None]:
        """``(correct, extracted)``. ``correct`` is False when unparseable."""
        extractor, rules = self.get(name)
        pred = extractor(text)
        return rules.equal(pred, gold), pred


def default_registry() -> ExtractorRegistry:
    """The book's extractors, one per answer type."""
    reg = ExtractorRegistry()
    reg.register("mc.letter.v1", extract_choice, MC_RULES)
    reg.register("math.boxed-last-number.v1", extract_number, MATH_RULES)
    reg.register("math.boxed-only.v1", extract_boxed, MATH_RULES)
    reg.register("qa.cue.v1", extract_after_cue, QA_RULES)
    reg.register("qa.first-line.v1", extract_first_line, QA_RULES)
    return reg


def unparseable_rate(results: list[ExtractionResult]) -> float:
    """Fraction of items extraction failed on.

    Print it on every generative task, always. Above a few percent it means
    the prompt, the stop sequence, or ``max_new_tokens`` is wrong — not that
    the model cannot do the task.
    """
    if not results:
        return 0.0
    return sum(r.unparseable for r in results) / len(results)


def naive_extract_choice(text: str) -> str | None:
    """The buggy extractor from the opening scene, kept deliberately.

    First character in ``A-D``, anywhere, with no word boundary. It is here so
    that ``tests/test_extraction.py`` can assert the two disagree on
    ``"Based on the passage, the answer is A."`` — a regression test that
    would have saved two days, written after the fact, which is the only time
    anyone writes them.

    Do not use it. It is exported so the failure is demonstrable, and
    Exercise 1 of Chapter 24 asks you to measure its disagreement rate against
    the anchored version on real completions.
    """
    for ch in text:
        if ch in "ABCD":
            return ch
    return None
