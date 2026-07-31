"""pass@k, checked against brute force and against Jensen's inequality.

Chapter 24. Two properties.

The telescoped product must equal the exact combinatorial probability, which
for small ``n`` can be computed by enumerating every ``C(n, k)`` subset, so
"unbiased" is verified rather than asserted.

And the plug-in estimator ``1 - (1 - c/n)^k`` must never exceed it. That is
Jensen's inequality turned into an assertion: ``f(p) = 1 - (1-p)^k`` has second
derivative ``-k(k-1)(1-p)^(k-2)``, negative for ``k >= 2``, so ``f`` is concave
and ``E[f(p_hat)] <= f(p)`` — the plug-in systematically understates, and the
bias grows as ``n`` shrinks and ``k`` grows, which is exactly the regime people
use it in.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import pytest

from llmbook.eval.harness import pass_at_k, pass_at_k_corpus, pass_at_k_plugin


def brute_force_pass_at_k(n: int, c: int, k: int) -> float:
    """Enumerate every k-subset of n samples and count those containing a pass.

    The definition, computed the slow way. ``c`` passing samples are indices
    ``0..c-1``; a draw succeeds when it contains any of them.
    """
    draws = list(combinations(range(n), k))
    passing = sum(any(i < c for i in draw) for draw in draws)
    return passing / len(draws)


@pytest.mark.parametrize("n", range(1, 13))
def test_matches_brute_force_enumeration(n: int) -> None:
    """For n <= 12 the combinatorics fit in memory. Check every (c, k)."""
    for c in range(n + 1):
        for k in range(1, n + 1):
            assert pass_at_k(n, c, k) == pytest.approx(
                brute_force_pass_at_k(n, c, k), abs=1e-12
            ), f"n={n} c={c} k={k}"


def test_telescoped_product_equals_the_binomial_ratio() -> None:
    """The product form exists to avoid overflowing the binomials.

    At n=1000 the coefficients are astronomically large and the ratio is an
    ordinary number, so the identity is worth checking at a size where both
    sides are still computable.
    """
    n, c, k = 40, 7, 5
    exact = 1.0 - comb(n - c, k) / comb(n, k)
    assert pass_at_k(n, c, k) == pytest.approx(exact, abs=1e-12)


def test_no_overflow_at_realistic_sample_counts() -> None:
    """n=1000, k=100 is a size where a naive binomial computation dies."""
    value = pass_at_k(1000, 3, 100)
    assert 0.0 < value < 1.0


# ---------------------------------------------------------------------------
# The guard, which is not an optimization
# ---------------------------------------------------------------------------


def test_fewer_failures_than_draws_is_exactly_one() -> None:
    """When n - c < k every draw of size k must include a passing sample."""
    assert pass_at_k(10, 8, 5) == 1.0
    assert pass_at_k(5, 5, 1) == 1.0
    assert brute_force_pass_at_k(10, 8, 5) == pytest.approx(1.0)


def test_no_passes_is_exactly_zero() -> None:
    assert pass_at_k(10, 0, 3) == 0.0


# ---------------------------------------------------------------------------
# The Jensen bias
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [2, 3, 5, 10])
def test_plugin_estimator_is_never_above_the_unbiased_one(k: int) -> None:
    for n in (10, 20, 50):
        for c in range(1, n):
            if n - c < k:
                continue
            assert pass_at_k_plugin(n, c, k) <= pass_at_k(n, c, k) + 1e-12


def test_plugin_bias_grows_with_k() -> None:
    """The bias is largest exactly where people reach for the plug-in."""
    n, c = 20, 4
    bias = [pass_at_k(n, c, k) - pass_at_k_plugin(n, c, k) for k in (2, 5, 10)]
    assert bias[0] < bias[1] < bias[2]
    assert all(b > 0 for b in bias)


def test_plugin_is_unbiased_at_k_equals_one() -> None:
    """f(p) = p is linear, so Jensen has nothing to say and the two agree."""
    for n, c in ((10, 3), (25, 11), (7, 0)):
        assert pass_at_k(n, c, 1) == pytest.approx(pass_at_k_plugin(n, c, 1))


# ---------------------------------------------------------------------------
# Corpus level
# ---------------------------------------------------------------------------


def test_corpus_average_and_per_problem_values() -> None:
    problems = [(10, 1), (10, 5), (10, 0)]
    mean, per_problem = pass_at_k_corpus(problems, k=3)
    assert len(per_problem) == 3
    assert mean == pytest.approx(sum(per_problem) / 3)
    assert per_problem[2] == 0.0
    assert per_problem[1] > per_problem[0]


def test_pass_at_k_is_monotone_in_k_and_in_c() -> None:
    """More draws cannot lower the chance; more passes cannot either."""
    assert pass_at_k(20, 3, 1) < pass_at_k(20, 3, 5)
    assert pass_at_k(20, 2, 5) < pass_at_k(20, 6, 5)


# ---------------------------------------------------------------------------
# Argument validation, because the failures are silent otherwise
# ---------------------------------------------------------------------------


def test_rejects_k_larger_than_n() -> None:
    with pytest.raises(ValueError, match="cannot draw"):
        pass_at_k(5, 2, 6)


def test_rejects_impossible_pass_counts() -> None:
    with pytest.raises(ValueError, match="outside"):
        pass_at_k(5, 6, 2)
