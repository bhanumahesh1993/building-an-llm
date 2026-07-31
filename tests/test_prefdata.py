"""Preference-data diagnostics, pinned against synthetic data with known answers.

Chapter 28. Four properties:

  * a dataset built with a known length bias is detected at the expected rate,
    and the balancer removes it -- the diagnostic and the fix pinned together
  * the agreement-to-ceiling solver inverts correctly against known q,
    including the boundary p_o = 0.5 where the ceiling is undefined and the
    function must raise rather than return a number
  * ``make_pairs`` never emits a pair below the margin and never pairs a
    candidate with itself
  * the schema round-trips through JSON with every provenance field intact
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from llmbook.posttrain.prefdata import (
    Pair,
    agreement_report,
    audit,
    balance_by_length,
    binned_win_rate,
    bits_per_pair,
    cohens_kappa,
    guideline_hash,
    label_ceiling,
    length_bias,
    make_pairs,
    raw_agreement,
    read_pairs,
    shortcut_report,
    write_pairs,
)


def make_pair(chosen: str, rejected: str, **kw: object) -> Pair:
    base = {
        "prompt": "why?",
        "chosen": chosen,
        "rejected": rejected,
        "source": "on-policy",
        "chosen_model": "sft-v1",
        "rejected_model": "sft-v1",
        "labeler": "ann-1",
        "labeler_kind": "human",
        "margin": 1.0,
        "guideline_hash": "abc123",
        "order_swapped": True,
        "category": "general",
    }
    base.update(kw)
    return Pair(**base)  # type: ignore[arg-type]


def biased_set(n: int = 400, p_longer: float = 0.85, seed: int = 0) -> list[Pair]:
    """A set where the chosen response is longer with a known probability."""
    rng = np.random.default_rng(seed)
    pairs = []
    for i in range(n):
        short, long = 40, 40 + int(rng.integers(20, 200))
        chosen_longer = rng.random() < p_longer
        c, r = (long, short) if chosen_longer else (short, long)
        pairs.append(make_pair("x" * c, "y" * r, labeler=f"ann-{i % 3}"))
    return pairs


# ---------------------------------------------------------------------------
# Length bias
# ---------------------------------------------------------------------------


def test_length_bias_is_detected_at_the_expected_rate() -> None:
    pairs = biased_set(n=600, p_longer=0.85)
    stats = length_bias(pairs)
    assert stats["p_chosen_longer"] == pytest.approx(0.85, abs=0.05)
    assert stats["length_only_acc"] == pytest.approx(0.85, abs=0.05)
    assert stats["point_biserial_r"] > 0.3


def test_unbiased_set_reports_no_length_bias() -> None:
    pairs = biased_set(n=600, p_longer=0.5, seed=3)
    stats = length_bias(pairs)
    assert stats["p_chosen_longer"] == pytest.approx(0.5, abs=0.05)
    assert abs(stats["point_biserial_r"]) < 0.1


def test_the_printed_diagnostic_fires_on_unbiased_data_too() -> None:
    """Why this module does not compute the chapter's one-liner.

    ``corr(d, 1[d > 0])`` is the correlation of a quantity with its own sign,
    so it is large and positive on a dataset with no label bias at all. The
    symmetrised point-biserial is near zero on the same data. Both are reported
    so a reader comparing against the book can see the difference.
    """
    stats = length_bias(biased_set(n=600, p_longer=0.5, seed=3))
    assert stats["point_biserial_r_printed"] > 0.6
    assert abs(stats["point_biserial_r"]) < 0.1


def test_balancer_removes_the_shortcut() -> None:
    pairs = biased_set(n=800, p_longer=0.85, seed=1)
    before = length_bias(pairs)["length_only_acc"]
    balanced = balance_by_length(pairs, seed=0)
    after = length_bias(balanced)
    assert before > 0.8
    assert after["p_chosen_longer"] == pytest.approx(0.5, abs=1e-9)
    assert after["length_only_acc"] == pytest.approx(0.5, abs=1e-9)
    # And the cost is real and reported: pairs are discarded, not reweighted.
    assert 0 < len(balanced) < len(pairs)


def test_binned_win_rate_is_flat_on_balanced_data() -> None:
    balanced = balance_by_length(biased_set(n=800, seed=2), seed=0)
    curve = binned_win_rate(balanced, bins=5)
    assert len(curve) >= 3
    # Symmetrised, so the overall rate is 0.5 by construction.
    total = sum(rate * n for _, rate, n in curve)
    count = sum(n for _, _, n in curve)
    assert total / count == pytest.approx(0.5, abs=1e-9)


# ---------------------------------------------------------------------------
# Agreement and the ceiling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [0.6, 0.7, 0.83, 0.95, 1.0])
def test_ceiling_solver_inverts_known_reliability(q: float) -> None:
    p_o = q**2 + (1 - q) ** 2
    assert label_ceiling(p_o) == pytest.approx(q, abs=1e-9)


def test_ceiling_recovers_q_by_simulation() -> None:
    """Exercise 2: generate from a known q, measure agreement, invert."""
    q = 0.8
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, size=40_000)
    a = np.where(rng.random(truth.size) < q, truth, 1 - truth)
    b = np.where(rng.random(truth.size) < q, truth, 1 - truth)
    recovered = label_ceiling(raw_agreement(a.tolist(), b.tolist()))
    assert recovered == pytest.approx(q, abs=0.01)


def test_ceiling_raises_at_chance() -> None:
    """Undefined at p_o <= 0.5; returning 0.5 would look like a measurement."""
    with pytest.raises(ValueError, match="at or below chance"):
        label_ceiling(0.5)
    with pytest.raises(ValueError, match="at or below chance"):
        label_ceiling(0.3)


def test_kappa_matches_the_binary_shortcut_on_balanced_labels() -> None:
    """For a balanced binary choice, kappa reduces to 2 p_o - 1."""
    rng = np.random.default_rng(7)
    a = rng.integers(0, 2, size=2000).tolist()
    b = [x if rng.random() < 0.72 else 1 - x for x in a]
    p_o = raw_agreement(a, b)
    assert cohens_kappa(a, b) == pytest.approx(2 * p_o - 1, abs=0.05)


def test_agreement_report_breaks_down_by_slice() -> None:
    a = [0, 0, 1, 1, 0, 1]
    b = [0, 1, 1, 1, 0, 1]
    rep = agreement_report(
        a,
        b,
        labelers=["x", "x", "x", "y", "y", "y"],
        categories=["fact", "fact", "fact", "open", "open", "open"],
    )
    assert rep.n == 6
    assert rep.raw == pytest.approx(5 / 6)
    assert rep.per_labeler["y"] == 1.0
    assert rep.per_category["fact"] == pytest.approx(2 / 3)
    assert 0.5 < rep.ceiling < 1.0


def test_bits_per_pair_prices_the_label() -> None:
    """The scale argument: eight noisy pairs carry one careful pair's bit."""
    assert bits_per_pair(1.0) == pytest.approx(1.0)
    assert bits_per_pair(0.5) == pytest.approx(0.0)
    assert bits_per_pair(0.95) == pytest.approx(0.7136, abs=1e-3)
    assert bits_per_pair(0.95) / bits_per_pair(0.7) > 5


# ---------------------------------------------------------------------------
# Pair formation
# ---------------------------------------------------------------------------


def test_make_pairs_respects_the_margin() -> None:
    rng = np.random.default_rng(0)
    cands = ["best", "close", "far"]
    scores = [3.0, 2.9, 0.5]
    out = make_pairs("q", cands, scores, rng, min_margin=0.5)
    assert all(m >= 0.5 for _, _, m in out)
    assert all(c != r for c, r, _ in out)
    assert all(c == "best" for c, _, _ in out)


def test_make_pairs_drops_everything_below_the_margin() -> None:
    rng = np.random.default_rng(0)
    out = make_pairs("q", ["a", "b", "c"], [1.0, 0.99, 0.98], rng, min_margin=0.5)
    assert out == []


def test_make_pairs_never_pairs_a_candidate_with_itself() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        out = make_pairs("q", ["a", "b"], [1.0, 0.0], rng, min_margin=0.1)
        assert all(c != r for c, r, _ in out)


def test_make_pairs_needs_two_candidates() -> None:
    rng = np.random.default_rng(0)
    assert make_pairs("q", ["only"], [1.0], rng) == []
    with pytest.raises(ValueError, match="candidate/score mismatch"):
        make_pairs("q", ["a", "b"], [1.0], rng)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_schema_round_trips_with_every_provenance_field(tmp_path) -> None:
    pairs = [make_pair("aaa", "b", labeler="ann-9", order_swapped=False)]
    path = tmp_path / "prefs.jsonl"
    assert write_pairs(pairs, path) == 1
    back = read_pairs(path)
    assert back == pairs
    assert back[0].labeler == "ann-9"
    assert back[0].order_swapped is False
    assert back[0].guideline_hash == "abc123"
    assert back[0].labeler_kind == "human"


def test_dropping_a_provenance_field_is_an_error() -> None:
    """The guard against a preprocessing step quietly losing the audit trail."""
    import json

    good = json.loads(make_pair("a", "b").to_json())
    del good["order_swapped"]
    with pytest.raises(ValueError, match="missing provenance fields"):
        Pair.from_json(json.dumps(good))


def test_guideline_hash_is_stable_and_sensitive() -> None:
    assert guideline_hash("correctness first") == guideline_hash("correctness first")
    assert guideline_hash("correctness first") != guideline_hash("clarity first")


# ---------------------------------------------------------------------------
# Shortcuts and the audit block
# ---------------------------------------------------------------------------


def test_shortcut_report_is_near_half_on_neutral_data() -> None:
    pairs = [make_pair("same text", "same text") for _ in range(20)]
    report = shortcut_report(pairs)
    assert all(v == pytest.approx(0.5) for v in report.values())


def test_shortcut_report_names_the_feature() -> None:
    pairs = [
        make_pair("- a\n- b\n- c", "plain prose here") for _ in range(20)
    ]
    report = shortcut_report(pairs)
    assert report["markdown"] == 1.0


def test_audit_block_reads_the_ceiling_first() -> None:
    pairs = biased_set(n=200, p_longer=0.9)
    a = [0] * 100 + [1] * 100
    b = [0] * 90 + [1] * 110
    block = audit(pairs, double_labels=(a, b), contamination=0.001)
    assert block.n_pairs == 200
    assert block.agreement is not None
    assert math.isfinite(block.agreement.ceiling)
    assert block.length["p_chosen_longer"] > 0.8
    assert block.order_swapped_frac == 1.0
    text = block.render()
    assert "label ceiling q" in text
    assert "p(chosen longer)" in text
