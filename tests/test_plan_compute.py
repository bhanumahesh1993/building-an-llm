"""The 6ND cost chain, checked against the book's own worked examples.

Chapter 16 (Scaling Laws and Compute Planning), extended by Chapter 22
(Infrastructure, Cost, and Failure Handling).

`scripts/plan_compute.py` turns a parameter count and a token budget into
wall clock, GPU-hours, and dollars: `C = 6ND`, wall clock = `C / (MFU x peak
x devices)`, cost = wall clock x hourly rate. Four properties, matching what
Chapter 16 asks `tests/test_plan_compute.py` to assert:

  * the planner reproduces the public nanochat anchor -- 32 GPU-hours at
    $3/GPU-hour lands within a few percent of $100 -- when run on the (N, D)
    the chapter back-derives from that anchor;
  * doubling either N or D doubles GPU-hours, because `C = 6ND` is linear in
    both;
  * GPU count leaves cost unchanged while halving wall clock, at
    `scaling_efficiency=1.0` (a single NVLink domain, the chapter's
    assumption for the worked examples below);
  * the two worked examples in the chapter -- the 1.5B/30B-token cloud track
    and the 7B/140B-token research track -- reproduce the chapter's own
    numbers to within 5%.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import plan_compute as pc

# All three worked examples in Chapter 16 use an H100 SXM node at $3/GPU-hour,
# the nanochat-anchor rate ($24/node-hour on an 8-GPU node), so every test
# below shares this accelerator and disables the inter-node discount
# (`scaling_efficiency=1.0`) that the single-node worked examples don't apply.
H100 = pc.Accelerator("H100 SXM", "cloud", 990.0, 80.0, 3.0, 0.42)


def _plan(n: float, d: float, devices: int, mfu: float) -> pc.Plan:
    return pc.plan(n, d, H100, n_devices=devices, mfu=mfu, scaling_efficiency=1.0)


# ---------------------------------------------------------------------------
# The public anchor
# ---------------------------------------------------------------------------


def test_reproduces_the_nanochat_anchor() -> None:
    """Four hours on 8xH100 at $3/GPU-hour is the field's $100 anchor.

    Chapter 16 runs the anchor backwards: at 990 TFLOP/s and 40% MFU, $100 of
    compute buys roughly 620M parameters on 12.4B tokens (a 20:1 ratio). Run
    forwards through the planner, that (N, D) must land back within a few
    percent of $100 and 32 GPU-hours.
    """
    plan = _plan(n=620_000_000, d=12.4e9, devices=8, mfu=0.40)
    assert plan.usd == pytest.approx(100.0, rel=0.05)
    assert plan.device_hours == pytest.approx(32.0, rel=0.05)


# ---------------------------------------------------------------------------
# Linearity in N and D
# ---------------------------------------------------------------------------


def test_doubling_active_params_doubles_gpu_hours() -> None:
    base = _plan(n=1e9, d=20e9, devices=8, mfu=0.40)
    doubled = _plan(n=2e9, d=20e9, devices=8, mfu=0.40)
    assert doubled.device_hours == pytest.approx(2 * base.device_hours)
    assert doubled.usd == pytest.approx(2 * base.usd)


def test_doubling_tokens_doubles_gpu_hours() -> None:
    base = _plan(n=1e9, d=20e9, devices=8, mfu=0.40)
    doubled = _plan(n=1e9, d=40e9, devices=8, mfu=0.40)
    assert doubled.device_hours == pytest.approx(2 * base.device_hours)
    assert doubled.usd == pytest.approx(2 * base.usd)


# ---------------------------------------------------------------------------
# GPU count buys wall clock, not a discount
# ---------------------------------------------------------------------------


def test_more_devices_leaves_cost_unchanged_but_halves_wall_clock() -> None:
    """`C = 6ND` does not know how many devices it runs on.

    At full scaling efficiency, doubling the device count halves wall clock
    and doubles device-hours in exact proportion, so the dollar cost --
    device-hours times the per-device rate -- is unchanged. GPU count cancels
    out of cost; it only ever buys time.
    """
    one_node = _plan(n=1e9, d=20e9, devices=8, mfu=0.40)
    two_nodes = _plan(n=1e9, d=20e9, devices=16, mfu=0.40)
    assert two_nodes.usd == pytest.approx(one_node.usd)
    assert one_node.wall_clock_hours == pytest.approx(2 * two_nodes.wall_clock_hours)


# ---------------------------------------------------------------------------
# The chapter's own worked examples
# ---------------------------------------------------------------------------


def test_cloud_track_worked_example() -> None:
    """1.5B params, 30B tokens, 8xH100 @ 40% MFU: ~24h, ~190 GPU-hours, ~$570."""
    plan = _plan(n=1.5e9, d=30e9, devices=8, mfu=0.40)
    assert plan.exaflops == pytest.approx(270.0, rel=0.02)
    assert plan.wall_clock_hours == pytest.approx(24.0, rel=0.05)
    assert plan.device_hours == pytest.approx(190.0, rel=0.05)
    assert plan.usd == pytest.approx(570.0, rel=0.05)


def test_research_track_worked_example() -> None:
    """7B params, 140B tokens, 32xH100 @ 38% MFU: ~5.7 days, ~4340 GPU-hours,
    ~$13,000."""
    plan = _plan(n=7e9, d=140e9, devices=32, mfu=0.38)
    assert plan.exaflops == pytest.approx(5900.0, rel=0.01)
    assert plan.wall_clock_hours / 24.0 == pytest.approx(5.7, rel=0.05)
    assert plan.device_hours == pytest.approx(4340.0, rel=0.02)
    assert plan.usd == pytest.approx(13_000.0, rel=0.05)


# ---------------------------------------------------------------------------
# Sparse models: active parameters, not total, drive compute
# ---------------------------------------------------------------------------


def test_moe_uses_active_params_for_flops_not_total() -> None:
    """Chapter 16's common mistake, made into an assertion: using total
    parameters for a sparse model overestimates compute by the sparsity
    factor. `flops_for_run` must scale with whatever `n_params` it is given,
    so an MoE config's `active` count -- not `total` -- is the one that
    belongs in the planner.
    """
    moe_cfg = pc._common.require("llmbook.model.config").get_preset("moe")
    breakdown = moe_cfg.param_breakdown()
    assert breakdown["active"] < breakdown["total"]

    flops_active = pc.flops_for_run(breakdown["active"], 1e9)
    flops_total = pc.flops_for_run(breakdown["total"], 1e9)
    assert flops_active < flops_total
    assert flops_active == pytest.approx(6.0 * breakdown["active"] * 1e9)
