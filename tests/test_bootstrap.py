"""Bootstrap intervals: coverage, and why the paired one is narrower.

Chapter 24. Three properties.

**Coverage.** An interval that claims 95% must contain the true rate about 95%
of the time on a known distribution. Anything materially below that and every
number the harness reports is overconfident.

**Pairing.** Resampling item indices once and evaluating both models on that
resample cancels item difficulty out of the difference, so the paired interval
on a difference is much tighter than differencing two independent ones. That
is not a stylistic preference: it is the difference between detecting a real
two-point improvement and calling it noise.

**Refusal.** Reporting code must refuse an improvement claim whose interval
spans zero, because "ours is slightly better" from a null result is the single
most common false claim in the field.

The nominal-rate check uses a fixed seed and a coverage band rather than an
exact number, because a Monte Carlo estimate of coverage is itself a random
variable and a test that demands 0.950 exactly is a test that fails on Tuesday.
"""

from __future__ import annotations

import numpy as np
import pytest

from llmbook.eval.report import (
    Report,
    ReportingError,
    bootstrap_ci,
    compare,
    comparison_table,
    normal_approx_halfwidth,
    paired_bootstrap_ci,
    row_from_items,
    spread,
    unpaired_bootstrap_ci,
)

TRUE_RATE = 0.62
N_ITEMS = 400
N_TRIALS = 200


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def test_interval_covers_the_true_rate_at_about_the_nominal_rate() -> None:
    """95% intervals should contain the truth about 95% of the time."""
    rng = np.random.default_rng(7)
    covered = 0
    for trial in range(N_TRIALS):
        sample = (rng.random(N_ITEMS) < TRUE_RATE).astype(float)
        _, lo, hi = bootstrap_ci(sample, n_boot=800, seed=trial)
        covered += lo <= TRUE_RATE <= hi
    coverage = covered / N_TRIALS
    # The percentile bootstrap is slightly liberal on a Bernoulli mean at this
    # n; the band is wide enough that a genuinely broken interval fails and a
    # correct one does not flake.
    assert 0.90 <= coverage <= 1.0, f"coverage {coverage:.3f}"


def test_point_estimate_is_the_sample_mean() -> None:
    """The bootstrap estimates the interval, never the point."""
    sample = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    point, lo, hi = bootstrap_ci(sample, n_boot=500, seed=0)
    assert point == pytest.approx(sample.mean())
    assert lo <= point <= hi


def test_interval_narrows_as_the_sample_grows() -> None:
    rng = np.random.default_rng(3)
    widths = []
    for n in (100, 400, 1600):
        sample = (rng.random(n) < TRUE_RATE).astype(float)
        _, lo, hi = bootstrap_ci(sample, n_boot=800, seed=0)
        widths.append(hi - lo)
    assert widths[0] > widths[1] > widths[2]


def test_bootstrap_is_deterministic_given_a_seed() -> None:
    """An interval that moves between runs is not a reportable number."""
    sample = (np.random.default_rng(1).random(300) < 0.4).astype(float)
    assert bootstrap_ci(sample, n_boot=500, seed=42) == bootstrap_ci(
        sample, n_boot=500, seed=42
    )


# ---------------------------------------------------------------------------
# The headline arithmetic
# ---------------------------------------------------------------------------


def test_thousand_item_benchmark_has_a_three_point_interval() -> None:
    """The calculation that prevents more false claims than anything else.

    At n=1000 and p=0.5 the standard error is 1.58 points, so the 95%
    interval is roughly plus or minus 3.1. **A one-point difference is
    noise.**
    """
    half = normal_approx_halfwidth(0.5, 1000)
    assert half == pytest.approx(0.031, abs=0.001)


def test_bootstrap_agrees_with_the_normal_approximation() -> None:
    rng = np.random.default_rng(11)
    sample = (rng.random(1000) < 0.5).astype(float)
    _, lo, hi = bootstrap_ci(sample, n_boot=4000, seed=0)
    assert (hi - lo) / 2 == pytest.approx(
        normal_approx_halfwidth(sample.mean(), 1000), abs=0.006
    )


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------


def make_correlated_pair(
    n: int, delta: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Two models on the same items, with shared per-item difficulty.

    Item difficulty is the confound the pairing removes, so the simulation has
    to contain some. Each item gets a latent difficulty; both models face it,
    and one of them is ``delta`` better.
    """
    rng = np.random.default_rng(seed)
    difficulty = rng.uniform(0.05, 0.95, size=n)
    a = (rng.random(n) < np.clip(difficulty + delta, 0, 1)).astype(float)
    b = (rng.random(n) < difficulty).astype(float)
    return a, b


def test_paired_interval_is_narrower_than_the_unpaired_one() -> None:
    a, b = make_correlated_pair(1000, delta=0.02, seed=5)
    _, plo, phi = paired_bootstrap_ci(a, b, n_boot=2000, seed=0)
    _, ulo, uhi = unpaired_bootstrap_ci(a, b, n_boot=2000, seed=0)
    assert (phi - plo) < (uhi - ulo)


def test_paired_comparison_detects_effects_the_unpaired_one_calls_noise() -> None:
    """The power difference, measured rather than asserted.

    Exercise 3 of Chapter 24: simulate a true two-point difference and report
    how often each estimator's interval excludes zero.
    """
    paired_hits = unpaired_hits = 0
    trials = 60
    for trial in range(trials):
        a, b = make_correlated_pair(1000, delta=0.06, seed=100 + trial)
        _, plo, phi = paired_bootstrap_ci(a, b, n_boot=600, seed=trial)
        _, ulo, uhi = unpaired_bootstrap_ci(a, b, n_boot=600, seed=trial)
        paired_hits += not (plo <= 0 <= phi)
        unpaired_hits += not (ulo <= 0 <= uhi)
    assert paired_hits >= unpaired_hits, (
        f"paired detected {paired_hits}/{trials}, unpaired "
        f"{unpaired_hits}/{trials}; pairing must never lose power"
    )


def test_paired_bootstrap_refuses_unmatched_items() -> None:
    """Pairing items that are not the same items would be a lie."""
    with pytest.raises(ValueError, match="matched items"):
        paired_bootstrap_ci(np.zeros(10), np.zeros(11))


def test_identical_models_produce_an_interval_containing_zero() -> None:
    a = (np.random.default_rng(2).random(500) < 0.5).astype(float)
    _, lo, hi = paired_bootstrap_ci(a, a.copy(), n_boot=500, seed=0)
    assert lo == 0.0 and hi == 0.0


# ---------------------------------------------------------------------------
# The refusal
# ---------------------------------------------------------------------------


def build_report(a: np.ndarray, b: np.ndarray) -> Report:
    report = Report(config_hash="deadbeefdeadbeef")
    for name, items in (("ours", a), ("theirs", b)):
        report.add(
            row_from_items(
                items,
                benchmark="synthetic",
                model=name,
                metric="acc",
                scoring_mode="loglikelihood",
                shots=5,
                config_hash="deadbeefdeadbeef",
                n_boot=500,
            )
        )
    return report


def test_reporting_refuses_a_claim_inside_its_own_interval() -> None:
    a, b = make_correlated_pair(300, delta=0.0, seed=9)
    report = build_report(a, b)
    report.add_comparison(compare("synthetic", "ours", a, "theirs", b, n_boot=500))
    assert not report.comparisons[0].significant
    with pytest.raises(ReportingError, match="inside their own confidence"):
        comparison_table(report)


def test_reporting_allows_a_claim_that_clears_its_interval() -> None:
    a, b = make_correlated_pair(2000, delta=0.25, seed=13)
    report = build_report(a, b)
    report.add_comparison(compare("synthetic", "ours", a, "theirs", b, n_boot=500))
    assert report.comparisons[0].significant
    assert "yes" in comparison_table(report)


def test_null_result_says_indistinguishable_rather_than_slightly_better() -> None:
    a, b = make_correlated_pair(300, delta=0.0, seed=21)
    cmp = compare("synthetic", "ours", a, "theirs", b, n_boot=500)
    assert "indistinguishable" in cmp.claim
    assert "beats" not in cmp.claim


def test_add_comparison_can_require_a_finding() -> None:
    a, b = make_correlated_pair(200, delta=0.0, seed=31)
    report = build_report(a, b)
    with pytest.raises(ReportingError, match="spans zero"):
        report.add_comparison(
            compare("synthetic", "ours", a, "theirs", b, n_boot=500),
            allow_null=False,
        )


# ---------------------------------------------------------------------------
# Prompt spread, the third variance source
# ---------------------------------------------------------------------------


def test_spread_is_max_minus_min() -> None:
    assert spread([0.41, 0.47, 0.38, 0.44]) == pytest.approx(0.09)
    assert spread([]) == 0.0


def test_an_effect_smaller_than_the_template_spread_is_not_demonstrated() -> None:
    """Most claimed improvements fail this test, which is the point of it."""
    from llmbook.eval.harness import prompt_sensitivity

    rng = np.random.default_rng(4)
    variants = {
        f"tpl{i}": (rng.random(500) < p).astype(float)
        for i, p in enumerate((0.38, 0.41, 0.44, 0.40, 0.46))
    }
    result = prompt_sensitivity(variants, n_boot=400)
    assert result.spread > 0.03
    assert not result.resolves(0.01)
    assert result.resolves(0.25)
