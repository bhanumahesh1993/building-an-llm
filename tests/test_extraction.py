"""Answer extraction, against a fixture suite of hand-labelled outputs.

Chapter 24. The property under test is the one the chapter's opening scene
broke: **an extractor must not find an answer inside a word.** The bug it
caused was silent, systematic, and got worse as the model improved, and the
only thing that would have caught it is a labelled fixture.

Take a few hundred real model outputs, including the ugly ones, label the
correct extraction by hand once, and check the extractor against them in CI.
This costs an afternoon and it is the only way to change an extraction rule
later with any confidence, because it converts "does this regex still work"
from a judgment call into a test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmbook.eval.extract import (
    MATH_RULES,
    MC_RULES,
    QA_RULES,
    NormalizationRules,
    default_registry,
    extract_boxed,
    extract_choice,
    extract_number,
    naive_extract_choice,
    normalize_number,
    strip_boxed,
    unparseable_rate,
)

FIXTURES = Path(__file__).parent / "fixtures" / "extraction"


def load(name: str) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


MC_CASES = load("multiple_choice.jsonl")
NUM_CASES = load("numeric.jsonl")


# ---------------------------------------------------------------------------
# The fixture suite
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", MC_CASES, ids=lambda c: str(c["id"]))
def test_multiple_choice_fixtures(case: dict[str, object]) -> None:
    """Every hand-labelled multiple-choice output extracts to its label."""
    got = extract_choice(str(case["text"]))
    assert got == case["expect"], f"{case['id']}: {case['note']}"


@pytest.mark.parametrize("case", NUM_CASES, ids=lambda c: str(c["id"]))
def test_numeric_fixtures(case: dict[str, object]) -> None:
    got = extract_number(str(case["text"]))
    assert got == case["expect"], f"{case['id']}: {case['note']}"


def test_fixture_suite_contains_prose_before_the_answer() -> None:
    """The suite is only worth anything if it contains the hard cases.

    Debugging-checklist item 1 of Chapter 24 asks for at least one output that
    begins with prose before the answer, which is exactly the case the naive
    extractor gets wrong.
    """
    assert any(
        str(c["text"]).lstrip().lower().startswith(("based", "considering", "let me"))
        for c in MC_CASES
    )


# ---------------------------------------------------------------------------
# The opening scene, as a regression test
# ---------------------------------------------------------------------------


def test_naive_extractor_reproduces_the_opening_scene() -> None:
    """`Based on the passage, the answer is A.` -> the naive rule says B.

    Not a hypothetical. The false-match rate on the run the chapter draws from
    was about nine percent of items and it moved the reported score seven
    points in the wrong direction, across a milestone everyone could see was
    an improvement.
    """
    text = " Based on the passage, the answer is A."
    assert naive_extract_choice(text) == "B"
    assert extract_choice(text) == "A"


def test_anchored_extractor_ignores_letters_inside_words() -> None:
    """The word boundary is the entire fix. Check it directly, not by proxy."""
    for word in ("Based", "Cannot", "Depends", "Also"):
        assert extract_choice(f"{word} on reflection, no letter here.") is None


def test_last_match_wins_when_a_model_reasons_first() -> None:
    """A model that reasons before answering states its conclusion last."""
    text = "A is tempting but wrong. B is closer. The answer is D."
    assert extract_choice(text) == "D"


def test_cues_beat_bare_letters() -> None:
    """An explicit statement of the answer is stronger evidence than a stray."""
    text = "The answer is B. Note that D also mentions pressure."
    assert extract_choice(text) == "B"


def test_naive_and_anchored_disagree_at_a_measurable_rate() -> None:
    """Exercise 1: report the disagreement rate over real completions."""
    disagreements = [
        c
        for c in MC_CASES
        if naive_extract_choice(str(c["text"])) != extract_choice(str(c["text"]))
    ]
    rate = len(disagreements) / len(MC_CASES)
    assert rate > 0.0, "a fixture suite with no disagreements proves nothing"
    # Every disagreement must be one where the anchored rule is the correct
    # one, or the "fix" traded one silent bug for another.
    for case in disagreements:
        assert extract_choice(str(case["text"])) == case["expect"]


# ---------------------------------------------------------------------------
# \boxed{}
# ---------------------------------------------------------------------------


def test_boxed_is_brace_matched_not_regex_matched() -> None:
    """`\\boxed{\\frac{1}{2}}` truncates to `\\frac{1` under a lazy regex."""
    assert strip_boxed(r"result: \boxed{\frac{1}{2}}") == r"\frac{1}{2}"


def test_boxed_survives_nesting_and_reports_absence() -> None:
    assert extract_boxed("no box here") is None
    assert extract_boxed(r"so \boxed{x + y}") == "x + y"


def test_unterminated_box_returns_the_input_unchanged() -> None:
    """A truncated generation must not silently produce a wrong answer."""
    text = r"the answer is \boxed{42"
    assert strip_boxed(text) == text


def test_boxed_policy_changes_the_score() -> None:
    """Two harnesses differing only on \\boxed{} produce different numbers.

    The difference is roughly "every item the model got right", which is why
    the policy is field seven of the comparability checklist by itself.
    """
    stripped = NormalizationRules(numeric=True, strip_boxed=True)
    kept = NormalizationRules(numeric=True, strip_boxed=False)
    assert stripped.equal(r"\boxed{42}", "42")
    assert not kept.equal(r"\boxed{42}", "42")


# ---------------------------------------------------------------------------
# Numeric formatting, applied symmetrically
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw", ["1,000", "$1,000", "1000", "1000.0", " 1000 ", "1,000.00"]
)
def test_numeric_formats_collapse_to_one_answer(raw: str) -> None:
    assert normalize_number(raw) == "1000"


def test_normalization_is_symmetric() -> None:
    """The rules must be applied to the gold answer as well as the model's.

    A one-sided normalizer rejects correct answers formatted exactly like the
    reference, which is a silent score loss in the unflattering direction.
    """
    rules = NormalizationRules(numeric=True)
    assert rules.equal("$1,000", "1000.0")
    assert rules.equal("1000", "$1,000")


def test_casing_and_punctuation_are_folded() -> None:
    assert MC_RULES.equal(" b. ", "B")
    assert QA_RULES.equal("The Paris.", "paris")


def test_article_stripping_is_a_flag_not_a_default() -> None:
    """It is standard for some open-answer benchmarks and not others."""
    without = NormalizationRules(strip_articles=False)
    assert QA_RULES.equal("the Eiffel Tower", "Eiffel Tower")
    assert not without.equal("the Eiffel Tower", "Eiffel Tower")


def test_unicode_is_folded_before_comparison() -> None:
    """A full-width digit is the same answer as an ASCII one."""
    rules = NormalizationRules(numeric=True)
    assert rules.equal("４２", "42")


# ---------------------------------------------------------------------------
# The unparseable bucket is a third outcome
# ---------------------------------------------------------------------------


def test_extraction_failure_is_none_not_wrong() -> None:
    """`None` and "wrong answer" are different facts and stay different."""
    assert extract_choice("no letters at all here") is None
    assert not MC_RULES.equal(None, "A")


def test_unparseable_rate_is_computable_from_results() -> None:
    reg = default_registry()
    results = [reg.extract("mc.letter.v1", str(c["text"])) for c in MC_CASES]
    rate = unparseable_rate(results)
    expected = sum(c["expect"] is None for c in MC_CASES) / len(MC_CASES)
    assert rate == pytest.approx(expected)


def test_registry_refuses_an_unknown_rule_id() -> None:
    """Field seven records a rule set by name; an unnamed set is unrecordable."""
    with pytest.raises(KeyError, match="unknown extraction id"):
        default_registry().get("nope.v9")


def test_registry_scores_against_gold_symmetrically() -> None:
    reg = default_registry()
    correct, pred = reg.score(
        "math.boxed-last-number.v1", r"so \boxed{1,000}", "1000.0"
    )
    assert pred == "1000"
    assert correct


def test_math_rules_use_the_boxed_policy_they_advertise() -> None:
    assert MATH_RULES.strip_boxed
    assert MATH_RULES.numeric
    assert MATH_RULES.rule_id
