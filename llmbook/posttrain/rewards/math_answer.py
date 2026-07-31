"""Verifiable reward for mathematics: extraction, normalization, gating.

Chapter 31 (Reinforcement Learning for Reasoning).

Chapter 24 established that answer extraction and normalization is where most
evaluation-harness bugs live. In RLVR the same code is not a measurement, it is
the objective, so its bugs are not noise — they are targets. Every defense in
this file exists because the corresponding attack is one a policy finds by
gradient descent, not by malice:

**Substring matching.** A reward that checks whether the reference appears
anywhere in the output pays a completion that lists twenty candidate numbers,
because one will be right. It also pays "1078" for a reference of "107". So the
extractors here are anchored, and :func:`math_reward` uses ``fullmatch``.

**Multiple answer tags.** If the extractor takes the last matching tag, the
model emits several and lets the last be its best guess, converting the reward
from "be right" into "be right on one of your attempts". If it takes the first,
the trick runs backwards. So every extractor here requires *exactly one*
occurrence and returns ``None`` otherwise.

**Loose numeric comparison.** A tolerance so that 107.0000001 matches 107 is
necessary. A tolerance so that "about 107" matches, or any number within ten
percent, teaches approximation. The comparison here is a floating-point
allowance, not a grading curve.

**Normalization that discards information.** Stripping punctuation and casing
is usually right. Stripping whitespace *inside* a numeric answer turns "1 07"
into a match, so :func:`normalize_number` never does that.

The suite in ``tests/test_reward_fn.py`` is the deliverable, not this file. When
the reward function changes, that file is what tells you what else changed.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

# One anchored answer tag, with the reasoning forbidden from containing
# another. Backtracking cannot rescue a second tag: the reasoning branch
# refuses `<answer>` and the answer branch refuses `</answer>`, so a completion
# with two tags matches nothing and scores zero.
ANSWER_RE = re.compile(
    r"(?s)(?P<reasoning>(?:(?!<answer>).)*)"
    r"<answer>(?P<answer>(?:(?!</answer>).)*)</answer>"
)

GSM8K_RE = re.compile(r"####\s*(?P<answer>[^\n]*)")

_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_POW_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*\^\s*\{?\s*(-?\d+)\s*\}?$")
_RATIO_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)$")
_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")

# Trailing units and currency. The number is what is being graded; "5 apples",
# "$5", "5 cm" and "5%" all normalize to 5. Percent is treated as a unit rather
# than a division because GSM8K-style references write "50" for fifty percent,
# and dividing here would mark every correct percentage answer wrong.
_UNIT_RE = re.compile(r"\s*[a-zA-Z°%$£€]+\.?$")

_LATEX_NOISE = (
    r"\left",
    r"\right",
    r"\!",
    r"\,",
    r"\;",
    r"\ ",
    r"\$",
    r"\%",
    r"\text{",
    r"\mathrm{",
    r"^{\circ}",
    "$",
    "\u2212",  # unicode minus, which copy-paste from rendered LaTeX produces
)


def extract_boxed(text: str, *, require_unique: bool = True) -> str | None:
    r"""Contents of ``\boxed{...}``, with brace matching.

    A regular expression cannot do this correctly: ``\boxed{\frac{1}{2}}`` has
    nested braces, and ``\\boxed\{(.*?)\}`` returns ``\frac{1`` on it, which
    then fails to parse and scores the completion zero for a right answer.

    With ``require_unique`` (the default) a completion containing two boxed
    expressions returns ``None`` rather than picking one, which is the
    multiple-tag defense from the module docstring.
    """
    spans: list[str] = []
    i = 0
    while True:
        start = text.find(r"\boxed{", i)
        if start < 0:
            break
        j = start + len(r"\boxed{")
        depth = 1
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth:  # unbalanced: treat as absent rather than guessing
            return None
        spans.append(text[start + len(r"\boxed{") : j - 1])
        i = j
    if not spans:
        return None
    if require_unique and len(spans) > 1:
        return None
    return spans[-1]


def extract_answer_tag(text: str) -> str | None:
    """Contents of the single ``<answer>...</answer>`` span, or ``None``."""
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return None
    m = ANSWER_RE.search(text)
    return m.group("answer") if m else None


def extract_gsm8k(text: str) -> str | None:
    """Contents after the single ``####`` marker, GSM8K's own convention."""
    matches = GSM8K_RE.findall(text)
    if len(matches) != 1:
        return None
    return matches[0]


def extract_answer(text: str) -> str | None:
    """Try the three conventions in order: answer tag, boxed, ``####``."""
    for fn in (extract_answer_tag, extract_boxed, extract_gsm8k):
        got = fn(text)
        if got is not None:
            return got
    return None


def normalize_number(text: str | None) -> float | None:
    r"""Parse an answer string to a float, or ``None`` if it is not one.

    Handles, because all of these appear in real references and completions:
    negatives, thousands separators, currency and unit suffixes, ``a/b``
    fractions, ``\frac{a}{b}`` and ``\dfrac``, integer powers like ``2^{-1}``,
    and the LaTeX noise a rendered answer picks up on its way to a string.

    Deliberately does *not* strip whitespace inside the number. "1 07" is not
    107; a normalizer that says it is has handed the policy a way to be graded
    correct for typing a space.
    """
    if text is None:
        return None
    s = text.strip()
    if not s:
        return None
    for noise in _LATEX_NOISE:
        s = s.replace(noise, "-" if noise == "\u2212" else "")
    s = s.replace("}", "").strip() if s.count("{") == 0 else s
    s = s.strip().rstrip(".").strip()
    if not s:
        return None

    frac = _FRAC_RE.fullmatch(s.replace(" ", ""))
    if frac:
        num, den = normalize_number(frac.group(1)), normalize_number(frac.group(2))
        if num is None or den is None or den == 0:
            return None
        return num / den

    s = _UNIT_RE.sub("", s).strip()
    if not s:
        return None
    # Thousands separators only; "1,07" also becomes 107, which is the standard
    # convention and is stated here because it is a real ambiguity.
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")

    pow_match = _POW_RE.fullmatch(s)
    if pow_match:
        base, exp = float(pow_match.group(1)), int(pow_match.group(2))
        if base == 0 and exp < 0:
            return None
        return float(base**exp)

    ratio = _RATIO_RE.fullmatch(s)
    if ratio:
        den = float(ratio.group(2))
        if den == 0:
            return None
        return float(ratio.group(1)) / den

    if _NUMBER_RE.fullmatch(s):
        return float(s)

    try:  # last resort: exact ratio and decimal strings the regexes missed
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return None


def answers_match(
    got: float | None, want: float | None, *, rel_tol: float = 1e-9
) -> bool:
    """Numeric equality with a floating-point allowance, not a grading curve."""
    if got is None or want is None:
        return False
    return math.isclose(got, want, rel_tol=rel_tol, abs_tol=1e-9)


def math_reward(completion: str, reference: str) -> float:
    """Gated format-then-correctness reward for GSM8K.

    0.0 unparseable, 0.1 well-formed but wrong, 1.0 correct.

    Three deliberate choices. ``fullmatch`` with an anchored pattern rather
    than ``search``, so a completion cannot smuggle a second answer past the
    extractor. Numeric comparison after normalization rather than string
    comparison, with a tolerance tight enough to be a floating-point allowance.
    And a gate rather than a sum, so the format crumb of 0.1 can never outrank
    a correct answer.

    The gate is the general principle, not a detail of this reward: a weighted
    sum of incommensurable terms requires an exchange rate you have no
    principled basis for choosing, while a gate requires a priority, and you
    usually do know the priority.
    """
    m = ANSWER_RE.fullmatch(completion.strip())  # one tag, anchored
    if m is None:
        return 0.0
    got = normalize_number(m.group("answer"))
    want = normalize_number(reference)
    if got is None or want is None:
        return 0.0
    return 1.0 if math.isclose(got, want, rel_tol=1e-9) else 0.1


def boxed_reward(completion: str, reference: str) -> float:
    r"""The same gate, reading ``\boxed{...}`` instead of an answer tag.

    This is the convention most mathematics benchmarks and most reasoning
    models actually use, so it is the one to reach for when the policy is an
    instruct checkpoint that already emits boxed answers rather than one you
    taught a tag format to.
    """
    span = extract_boxed(completion)
    if span is None:
        return 0.0
    got = normalize_number(span)
    want = normalize_number(reference)
    if got is None or want is None:
        return 0.0
    return 1.0 if answers_match(got, want) else 0.1


def gsm8k_reward(completion: str, reference: str) -> float:
    """The same gate, reading GSM8K's own ``#### answer`` marker."""
    span = extract_gsm8k(completion)
    if span is None:
        return 0.0
    got = normalize_number(span)
    want = normalize_number(reference)
    if got is None or want is None:
        return 0.0
    return 1.0 if answers_match(got, want) else 0.1
