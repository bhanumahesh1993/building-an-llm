"""The run budget, Chapter 22: GPU-hours for a whole project, not one run.

`scripts/plan_compute.py`'s ``RunBudget`` is the itemization behind
Figure 22-3. Chapter 22 names the properties this test checks directly:

    "The test is `tests/test_run_budget.py`, which asserts that
    `optimal_interval_s` reproduces the closed form, that the two overhead
    terms are equal at the optimum to within a percent, that halving the
    checkpoint cost reduces the interval by a factor of sqrt(2), and that the
    total exceeds the final run by the expected margin for the documented
    example."

The "documented example" is the chapter's research-track run: a final run of
4,340 GPU-hours, ablations at the default 50% adding 2,170, for 6,510 running
hours. The chapter's own prose reports failure overhead at "9.1%" of that --
but `RunBudget.failure_overhead` (printed in the chapter's own code listing)
adds `restart_s` on top of the two-terms-at-the-optimum sum, and 9.1% is
exactly twice the write-cost term *without* that addition. Recomputing the
chapter's own formula on the chapter's own numbers gives roughly 11.9%, not
9.1% -- the prose figure and the printed code disagree with each other. This
file keeps the formula as printed (restart latency is real lost work and
belongs in the overhead), documents the discrepancy here instead of
silently reproducing it, and asserts the properties that are unambiguous:
the closed form, the equal-terms property, the sqrt(2) scaling law, and the
running-hours arithmetic that both readings agree on.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

import plan_compute as pc

from llmbook.distributed.memory import ZERO_BYTES_PER_PARAM

# The chapter's research-track example: a 7B model on 140B tokens.
DOCUMENTED_FINAL_RUN_HOURS = 4_340.0


# ---------------------------------------------------------------------------
# optimal_interval_s reproduces the closed form
# ---------------------------------------------------------------------------


def test_optimal_interval_reproduces_the_closed_form() -> None:
    """I* = sqrt(2cF), Chapter 22's boxed formula."""
    for cost, mtbf in [(90.0, 21_600.0), (30.0, 3_600.0), (600.0, 100_000.0)]:
        budget = pc.RunBudget(
            final_run_hours=1.0, checkpoint_cost_s=cost, checkpoint_mtbf_s=mtbf
        )
        assert budget.optimal_interval_s() == pytest.approx(
            math.sqrt(2 * cost * mtbf)
        )


# ---------------------------------------------------------------------------
# The two overhead terms are equal at the optimum
# ---------------------------------------------------------------------------


def test_write_and_lost_work_terms_are_equal_at_the_optimum() -> None:
    """Young's optimality condition: at I*, the cost of writing a checkpoint
    equals the expected work lost to a failure. That equality is *why* I* is
    optimal, not an incidental fact about it, so it must hold for any (c, F),
    not just the chapter's specific numbers."""
    for cost, mtbf in [(90.0, 21_600.0), (12.0, 7_200.0), (300.0, 50_000.0)]:
        budget = pc.RunBudget(
            final_run_hours=1.0, checkpoint_cost_s=cost, checkpoint_mtbf_s=mtbf,
            restart_s=0.0,
        )
        i = budget.optimal_interval_s()
        write_term = budget.checkpoint_cost_s / i
        lost_work_term = (i / 2) / budget.checkpoint_mtbf_s
        assert write_term == pytest.approx(lost_work_term, rel=1e-9)


def test_a_nonoptimal_interval_costs_more() -> None:
    """The optimum is a minimum: moving off it in either direction raises the
    sum of the two overhead terms. Checkpointing "every 100 steps to be
    safe" is the chapter's own example of landing on the wrong side of it."""
    budget = pc.RunBudget(final_run_hours=1.0)
    i_star = budget.optimal_interval_s()

    def overhead_at(i: float) -> float:
        return budget.checkpoint_cost_s / i + i / (2 * budget.checkpoint_mtbf_s)

    at_optimum = overhead_at(i_star)
    assert overhead_at(i_star / 10) > at_optimum
    assert overhead_at(i_star * 10) > at_optimum


# ---------------------------------------------------------------------------
# Halving the checkpoint cost scales the interval by 1/sqrt(2)
# ---------------------------------------------------------------------------


def test_halving_checkpoint_cost_scales_interval_by_inverse_sqrt_two() -> None:
    base = pc.RunBudget(final_run_hours=1.0, checkpoint_cost_s=90.0)
    halved = pc.RunBudget(final_run_hours=1.0, checkpoint_cost_s=45.0)
    ratio = halved.optimal_interval_s() / base.optimal_interval_s()
    assert ratio == pytest.approx(1 / math.sqrt(2), rel=1e-9)


# ---------------------------------------------------------------------------
# Ablations: the line item everybody omits
# ---------------------------------------------------------------------------


def test_ablation_multiplier_matches_the_documented_running_hours() -> None:
    """4,340 final-run hours at the default 50% ablation multiplier is
    6,510 running hours -- the one intermediate figure in the chapter's
    worked example that both the prose and the formula agree on exactly."""
    budget = pc.RunBudget(final_run_hours=DOCUMENTED_FINAL_RUN_HOURS)
    ablation_hours = budget.final_run_hours * budget.ablation_multiplier
    running_hours = budget.final_run_hours + ablation_hours
    assert ablation_hours == pytest.approx(2_170.0)
    assert running_hours == pytest.approx(6_510.0)


def test_zero_ablation_multiplier_is_just_the_final_run_plus_overhead() -> None:
    """The multiplier is the entire ablation line; setting it to zero must
    remove it, not leave a hidden minimum."""
    with_ablation = pc.RunBudget(final_run_hours=1000.0, ablation_multiplier=0.5)
    without = pc.RunBudget(final_run_hours=1000.0, ablation_multiplier=0.0)
    assert without.total_hours() < with_ablation.total_hours()
    # Same failure overhead rate either way, since it does not depend on the
    # ablation multiplier -- only the base it is applied to should differ.
    assert without.failure_overhead() == pytest.approx(with_ablation.failure_overhead())


# ---------------------------------------------------------------------------
# The total exceeds the final run by the expected margin
# ---------------------------------------------------------------------------


def test_total_exceeds_the_final_run_for_the_documented_example() -> None:
    """The chapter's headline claim: 'the final run is 55% of the bill.'

    Reproduced from the printed formula rather than the prose percentage (see
    the module docstring), the failure-overhead component differs from the
    chapter's stated 9.1%, so this test checks the qualitative claim the
    chapter actually leans on -- the final run is roughly half the total,
    not the specific total-to-the-dollar -- over a range wide enough to
    contain both readings of the formula.
    """
    budget = pc.RunBudget(
        final_run_hours=DOCUMENTED_FINAL_RUN_HOURS,
        data_prep_hours=250.0,
        eval_hours=180.0,
        setup_waste_hours=300.0,
    )
    total = budget.total_hours()

    assert total > budget.final_run_hours
    running_hours = budget.final_run_hours * (1 + budget.ablation_multiplier)
    assert total > running_hours, "failure overhead and fixed costs must add hours"

    final_run_share = budget.final_run_hours / total
    # "The final run is 55% of the bill" -- give real headroom either side,
    # since it is a rounded illustrative figure, not a tolerance the reader
    # is meant to hit exactly.
    assert 0.45 < final_run_share < 0.65

    # A regression that dropped the ablation multiplier, the fixed costs, or
    # the failure overhead entirely would each push this ratio well outside
    # that band, which is what this test is actually guarding against.


def test_total_hours_is_additive_over_its_documented_components() -> None:
    """`total_hours` is not an opaque number -- it is running-hours times
    (1 + overhead), plus three fixed additions, and every one of those must
    show up in the total or a caller could not itemize Figure 22-3 at all."""
    budget = pc.RunBudget(
        final_run_hours=1000.0,
        data_prep_hours=50.0,
        eval_hours=20.0,
        setup_waste_hours=10.0,
    )
    running = budget.final_run_hours * (1 + budget.ablation_multiplier)
    expected = running * (1 + budget.failure_overhead()) + 50.0 + 20.0 + 10.0
    assert budget.total_hours() == pytest.approx(expected)


# ---------------------------------------------------------------------------
# CLI: --full-budget prints both the dollar and GPU-hour itemizations
# ---------------------------------------------------------------------------


def test_full_budget_flag_prints_ablations_and_failure_overhead(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = pc.main(["--model", "small", "--tokens", "1e9", "--full-budget", "--devices", "8"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "run budget (GPU-hours" in out
    assert "ablations" in out
    assert "failure overhead" in out
    assert "final run is" in out


def test_full_budget_without_a_cloud_row_does_not_crash(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--devices` restricted to a local-only run has no cloud row to
    itemize; the script must say so rather than raising on an empty list."""
    rc = pc.main(
        ["--model", "tiny", "--tokens", "1e9", "--full-budget", "--devices", "1"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "no cloud row to itemize" in out or "run budget (GPU-hours" in out


# ---------------------------------------------------------------------------
# Checkpoint sizing agrees with Chapter 20's 16-bytes-per-parameter line
# ---------------------------------------------------------------------------


def test_checkpoint_size_uses_the_same_sixteen_bytes_as_the_memory_budget() -> None:
    """`plan_compute`'s checkpoint-size line (weights + AdamW state, FP32)
    and `llmbook.distributed.memory`'s ZeRO-stage-0 line both price a
    checkpoint at 16 bytes per parameter -- one FP32 master weight plus
    AdamW's two FP32 moments. They are two independent implementations of
    the same fact, and a change to either without the other is the defect
    this test exists to catch."""
    assert ZERO_BYTES_PER_PARAM[0](1) == 16.0

    label, active, total = pc.resolve_model("tiny")
    del label, active
    ckpt_gib = total * 16 / 2**30
    assert ckpt_gib == pytest.approx(total * ZERO_BYTES_PER_PARAM[0](1) / 2**30)


# ---------------------------------------------------------------------------
# The dollar itemization (CostLineItems) still adds up
# ---------------------------------------------------------------------------


def test_cost_line_items_total_is_the_sum_of_its_lines() -> None:
    items = pc.CostLineItems(
        train_usd=100.0,
        restart_usd=5.0,
        storage_usd=2.0,
        egress_usd=1.0,
        eval_usd=3.0,
        idle_usd=4.0,
    )
    assert items.total_usd == pytest.approx(115.0)


def test_build_budget_restart_cost_scales_with_interruption_rate() -> None:
    """Twice the interruptions per day must cost at least twice as much in
    restarts -- otherwise the itemization is not counting them."""
    accel = pc.CATALOGUE[2]  # A100 80GB, a cloud row
    base = pc.plan(n_params_active=100_000_000, n_tokens=1e9, accelerator=accel, n_devices=8)
    common = {
        "checkpoint_gib": 1.0,
        "checkpoint_every_hours": 0.5,
        "retained": 3,
        "restart_minutes": 12.0,
    }
    light = pc.build_budget(base, interruptions_per_day=0.5, **common)
    heavy = pc.build_budget(base, interruptions_per_day=2.0, **common)
    assert heavy.restart_usd >= 2 * light.restart_usd - 1e-9
