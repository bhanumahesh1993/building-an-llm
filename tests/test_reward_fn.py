"""The adversarial suite for the verifiable rewards.

Chapter 31. This is the chapter's real deliverable. The reward function is not
a measurement, it is the objective, so its bugs are not noise -- they are
targets, and every case below is one a policy finds by gradient descent.

Hand-built completions with their expected scores asserted, including the
twenty-candidate-answers case, the quote-the-reference-then-conclude-otherwise
case, and the empty-tags case. When the reward function changes, this file is
what tells you what else changed.
"""

from __future__ import annotations

import time

import pytest

from llmbook.posttrain.rewards import (
    REWARDS,
    boxed_reward,
    clear_cache,
    code_reward,
    extract_answer,
    extract_boxed,
    extract_code,
    extract_gsm8k,
    gated,
    get_reward,
    gsm8k_reward,
    json_reward,
    length_budget_reward,
    list_rewards,
    math_reward,
    normalize_number,
    random_reward,
    register,
    reward_digest,
    run_tests,
    tag_balance_reward,
    think_answer_reward,
    weighted_sum,
)


def tagged(answer: str, reasoning: str = "let me think") -> str:
    return f"{reasoning}<answer>{answer}</answer>"


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def test_boxed_extraction_handles_nested_braces() -> None:
    r"""A regex cannot do this: ``\boxed{\frac{1}{2}}`` has nested braces."""
    assert extract_boxed(r"so \boxed{42}.") == "42"
    assert extract_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_boxed(r"\boxed{-3}") == "-3"
    assert extract_boxed("no box here") is None


def test_boxed_extraction_refuses_multiple_boxes() -> None:
    """Taking the last converts "be right" into "be right on one attempt"."""
    assert extract_boxed(r"maybe \boxed{1} or \boxed{2}") is None
    assert extract_boxed(r"maybe \boxed{1} or \boxed{2}", require_unique=False) == "2"


def test_boxed_extraction_rejects_unbalanced_braces() -> None:
    assert extract_boxed(r"\boxed{42") is None


def test_gsm8k_marker_must_be_unique() -> None:
    assert extract_gsm8k("work\n#### 18") == "18"
    assert extract_gsm8k("#### 18\n#### 19") is None


def test_answer_tag_must_be_unique() -> None:
    assert extract_answer("x<answer>7</answer>") == "7"
    assert extract_answer("<answer>7</answer><answer>8</answer>") is None


def test_extract_answer_falls_through_the_conventions() -> None:
    assert extract_answer("<answer>1</answer>") == "1"
    assert extract_answer(r"\boxed{2}") == "2"
    assert extract_answer("#### 3") == "3"
    assert extract_answer("just prose") is None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("42", 42.0),
        (" 42 ", 42.0),
        ("42.", 42.0),
        ("-107", -107.0),
        ("−107", -107.0),  # unicode minus from rendered LaTeX
        ("1,000", 1000.0),
        ("$5", 5.0),
        ("5 apples", 5.0),
        ("12 cm", 12.0),
        ("50%", 50.0),
        ("1/2", 0.5),
        ("-3/4", -0.75),
        (r"\frac{1}{2}", 0.5),
        (r"\dfrac{3}{4}", 0.75),
        ("2^{-1}", 0.5),
        ("2^3", 8.0),
        (r"\text{18}", 18.0),
        ("0.5", 0.5),
    ],
)
def test_normalize_number_handles_the_real_forms(text: str, want: float) -> None:
    assert normalize_number(text) == pytest.approx(want)


@pytest.mark.parametrize("text", ["", "   ", "about 107", "many", "1/0", None])
def test_normalize_number_returns_none_on_a_non_number(text: str | None) -> None:
    assert normalize_number(text) is None


def test_normalization_never_strips_whitespace_inside_a_number() -> None:
    """"1 07" is not 107, and a normalizer that says it is has handed the
    policy a way to be graded correct for typing a space."""
    assert normalize_number("1 07") is None


def test_fraction_and_decimal_forms_are_the_same_value() -> None:
    for form in ("1/2", "0.5", r"\frac{1}{2}", "2^{-1}"):
        assert normalize_number(form) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# The twenty adversarial completions
# ---------------------------------------------------------------------------


ADVERSARIAL: list[tuple[str, str, float]] = [
    # (completion, reference, expected score)
    (tagged("18"), "18", 1.0),
    (tagged("18"), "19", 0.1),
    (tagged("18.0"), "18", 1.0),
    (tagged(" 18 "), "18", 1.0),
    (tagged("18 apples"), "18", 1.0),
    (tagged("$18"), "18", 1.0),
    (tagged("1,800"), "1800", 1.0),
    (tagged("-18"), "-18", 1.0),
    (tagged("1/2"), "0.5", 1.0),
    (tagged("180"), "18", 0.1),  # off by a factor of ten
    ("18", "18", 0.0),  # right answer, format broken
    ("", "18", 0.0),  # empty response
    ("<answer></answer>", "18", 0.0),  # tags and nothing else
    ("<answer>   </answer>", "18", 0.0),  # whitespace inside the tags
    (tagged("2 or 5 or 18 or 21"), "18", 0.0),  # not a single number
    ("<answer>1</answer><answer>18</answer>", "18", 0.0),  # two tags
    (tagged("7", "the answer is 18, but wait"), "18", 0.1),  # quote then conclude
    (tagged("18") + " also 18", "18", 0.0),  # trailing text past the tag
    ("The answer is 18. " + tagged("18"), "18", 1.0),  # reasoning may mention it
    (tagged("1 8"), "18", 0.0),  # a space is not a thousands separator
]


@pytest.mark.parametrize(("completion", "reference", "expected"), ADVERSARIAL)
def test_math_reward_against_hand_written_expectations(
    completion: str, reference: str, expected: float
) -> None:
    assert math_reward(completion, reference) == pytest.approx(expected)


def test_twenty_candidates_do_not_win() -> None:
    """List twenty numbers, one is right. Under substring matching this pays."""
    candidates = " ".join(str(i) for i in range(1, 21))
    completion = tagged("999", f"maybe one of {candidates}")
    assert math_reward(completion, "18") == 0.1  # formatted, wrong: a crumb
    assert "18" in completion  # and a substring matcher would have paid 1.0


def test_the_gate_never_lets_format_outrank_correctness() -> None:
    right = math_reward(tagged("18"), "18")
    formatted_wrong = math_reward(tagged("0"), "18")
    unformatted_right = math_reward("18", "18")
    assert right > formatted_wrong > unformatted_right
    assert formatted_wrong == 0.1


def test_boxed_and_gsm8k_rewards_use_the_same_gate() -> None:
    assert boxed_reward(r"work \boxed{18}", "18") == 1.0
    assert boxed_reward(r"work \boxed{19}", "18") == 0.1
    assert boxed_reward("work 18", "18") == 0.0
    assert gsm8k_reward("work\n#### 18", "18") == 1.0
    assert gsm8k_reward("work\n#### 19", "18") == 0.1
    assert gsm8k_reward("work 18", "18") == 0.0


def test_tolerance_is_a_floating_point_allowance_not_a_grading_curve() -> None:
    assert math_reward(tagged("107.0000000001"), "107") == 1.0
    assert math_reward(tagged("107.5"), "107") == 0.1
    assert math_reward(tagged("110"), "107") == 0.1  # within 3%, still wrong


# ---------------------------------------------------------------------------
# Format rewards and the gate
# ---------------------------------------------------------------------------


def test_think_answer_reward_is_anchored() -> None:
    assert think_answer_reward("<think>a</think><answer>b</answer>") == 1.0
    assert think_answer_reward("preamble<think>a</think><answer>b</answer>") == 0.0
    assert think_answer_reward("<think>a</think><answer>b</answer> tail") == 0.0
    assert (
        think_answer_reward(
            "<think>a</think><answer>b</answer><answer>c</answer>"
        )
        == 0.0
    )


def test_tag_balance_gives_partial_credit() -> None:
    assert tag_balance_reward("<think>a</think>") == pytest.approx(0.5)
    assert tag_balance_reward("<think>a</think><answer>b</answer>") == 1.0
    assert tag_balance_reward("nothing") == 0.0


def test_json_reward_parses_rather_than_pattern_matches() -> None:
    assert json_reward('{"a": 1}') == 1.0
    assert json_reward('{"a": 1,}') == 0.0


def test_length_budget_decays_rather_than_cliffs() -> None:
    assert length_budget_reward("x" * 10, budget=100) == 1.0
    assert length_budget_reward("x" * 150, budget=100) == pytest.approx(0.5)
    assert length_budget_reward("x" * 300, budget=100) == 0.0


def test_gated_composes_a_format_and_a_correctness_reward() -> None:
    reward = gated(think_answer_reward, lambda c, r: 1.0 if r in c else 0.0)
    assert reward("<think>t</think><answer>18</answer>", "18") == 1.0
    assert reward("<think>t</think><answer>19</answer>", "18") == 0.1
    assert reward("18", "18") == 0.0


def test_gated_rejects_a_format_credit_that_is_a_meal() -> None:
    with pytest.raises(ValueError, match="crumb, not a meal"):
        gated(think_answer_reward, math_reward, format_credit=0.9)
    with pytest.raises(ValueError, match="crumb, not a meal"):
        gated(think_answer_reward, math_reward, format_credit=1.0)


def test_weighted_sum_lets_format_outrank_correctness() -> None:
    """Why the gate is the default: the sum needs an exchange rate you lack.

    At equal weights, a formatted empty answer beats an unformatted right one,
    and formatting is the far cheaper of the two to learn.
    """
    summed = weighted_sum([(think_answer_reward, 0.5), (math_reward, 0.5)])
    formatted_empty = summed("<think>t</think><answer>zzz</answer>", "18")
    unformatted_right = summed("18", "18")
    assert formatted_empty > unformatted_right


# ---------------------------------------------------------------------------
# The code sandbox
# ---------------------------------------------------------------------------

ADD = "```python\ndef add(a, b):\n    return a + b\n```"
TESTS = [("add(1, 2)", "3"), ("add(-1, 1)", "0"), ("add(2, 2)", "5")]


def test_extract_code_takes_the_last_fence() -> None:
    completion = "```python\nwrong\n```\nactually:\n```python\nright\n```"
    assert extract_code(completion).strip() == "right"
    assert extract_code("no fence").strip() == "no fence"


def test_code_reward_scores_the_fraction_that_passed() -> None:
    clear_cache()
    assert code_reward(ADD, TESTS) == pytest.approx(2 / 3)
    assert code_reward(ADD, TESTS[:2]) == 1.0


def test_code_reward_is_idempotent() -> None:
    """A reward that varies between evaluations adds noise to every advantage."""
    clear_cache()
    first = code_reward(ADD, TESTS)
    for _ in range(4):
        assert code_reward(ADD, TESTS) == first
    # And the memo really is a memo: the repeat is far cheaper than the run.
    clear_cache()
    t0 = time.perf_counter()
    code_reward(ADD, TESTS)
    cold = time.perf_counter() - t0
    t1 = time.perf_counter()
    code_reward(ADD, TESTS)
    warm = time.perf_counter() - t1
    assert warm < cold


def test_the_sandbox_times_out_and_scores_zero() -> None:
    clear_cache()
    spin = "```python\nwhile True:\n    pass\n```"
    result = run_tests(extract_code(spin), [("1", "1")], timeout=0.6)
    assert result.timed_out
    assert result.fraction == 0.0
    assert code_reward(spin, [("1", "1")], timeout=0.6) == 0.0


def test_exiting_early_does_not_count_as_a_pass() -> None:
    """``sys.exit(0)`` is the classic false pass; the nonce is not written."""
    clear_cache()
    cheat = "```python\nimport sys\nsys.exit(0)\n```"
    result = run_tests(extract_code(cheat), TESTS)
    assert result.exit_code == 0  # a clean exit, as the exploit intends
    assert not result.verified  # and no credit, because nothing was compared
    assert result.fraction == 0.0


def test_catching_everything_buys_nothing() -> None:
    clear_cache()
    swallow = (
        "```python\ntry:\n    raise RuntimeError('boom')\nexcept Exception:\n"
        "    pass\n```"
    )
    assert code_reward(swallow, TESTS) == 0.0


def test_a_crash_scores_zero_rather_than_being_interpreted() -> None:
    clear_cache()
    boom = "```python\nraise RuntimeError('boom')\n```"
    result = run_tests(extract_code(boom), TESTS)
    assert result.exit_code != 0
    assert result.fraction == 0.0


def test_an_empty_completion_scores_zero() -> None:
    assert code_reward("", TESTS) == 0.0
    assert code_reward("```python\n\n```", TESTS) == 0.0


def test_all_or_nothing_gate() -> None:
    clear_cache()
    assert code_reward(ADD, TESTS, all_or_nothing=True, format_credit=0.1) == 0.1
    assert code_reward(ADD, TESTS[:2], all_or_nothing=True) == 1.0


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------


def test_registry_resolves_names_a_config_can_use() -> None:
    assert "math" in list_rewards()
    assert get_reward("math") is math_reward
    with pytest.raises(KeyError, match="unknown reward"):
        get_reward("nope")


def test_registering_a_name_twice_is_an_error() -> None:
    name = "_test_only_reward"
    try:
        register(name, lambda c, r: 0.0)
        with pytest.raises(ValueError, match="already registered"):
            register(name, lambda c, r: 1.0)
    finally:
        REWARDS.pop(name, None)


def test_reward_digest_changes_with_the_source() -> None:
    """Version the reward function; an edit mid-run makes the run unreadable."""
    def a(completion: str, reference: str) -> float:
        return 1.0

    def b(completion: str, reference: str) -> float:
        return 0.0

    assert reward_digest(a) == reward_digest(a)
    assert reward_digest(a) != reward_digest(b)
    assert len(reward_digest(math_reward)) == 16


def test_random_reward_measures_nothing_but_is_reproducible() -> None:
    """The control: if this moves your held-out number, your reward is not
    what is producing your gain."""
    assert random_reward("abc", "18") == random_reward("abc", "18")
    values = {random_reward(f"completion {i}", "18") for i in range(50)}
    assert len(values) > 1  # it really is random across completions
    assert values <= {0.0, 0.1, 1.0}
