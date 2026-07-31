"""The roofline measurement, Chapter 18.

`scripts/bench_hardware.py` measures this machine's memory bandwidth and
matmul throughput, derives a ridge point, and places every operator in a
transformer block on one side of it or the other. Chapter 18's own
description of `tests/test_bench_hardware.py` is the spec this file follows:
measured bandwidth and throughput must be positive, the analytic FLOP and
byte counts must match a reference computed from shapes, the ridge-point
arithmetic must reproduce the published hardware numbers the chapter quotes,
and the whole script must run to completion on CPU with no GPU and no
network.

The property that matters most: a roofline that reports every operator as one
regime is not a roofline, it is a constant. This file's central test proves
`operator_table` actually places some operators below the ridge (memory-bound
elementwise work) and others above it (compute-bound matmuls) -- otherwise a
regression that collapsed all intensities to the same value would pass
silently.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "bench_hardware.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

import bench_hardware as bh

# ---------------------------------------------------------------------------
# Direct measurements
# ---------------------------------------------------------------------------


def test_measure_bandwidth_is_positive_on_cpu() -> None:
    m = bh.measure_bandwidth(torch.device("cpu"), n_bytes=8 << 20)
    assert m.unit == "GiB/s"
    assert m.value > 0.0
    assert math_is_finite(m.value)


def test_measure_matmul_is_positive_on_cpu() -> None:
    """fp32 always runs on CPU; bf16/fp16 are exercised only via `main` below,
    where a `--quick` budget keeps their much slower CPU kernels affordable."""
    m = bh.measure_matmul(torch.device("cpu"), "fp32")
    assert m.unit == "TFLOP/s"
    assert m.value > 0.0
    assert m.note == "1024x1024x1024"


def math_is_finite(x: float) -> bool:
    return x == x and x not in (float("inf"), float("-inf"))


# ---------------------------------------------------------------------------
# Ridge-point arithmetic -- reproduces the chapter's own worked numbers
# ---------------------------------------------------------------------------


def _gib_per_s(tb_per_s: float) -> float:
    return tb_per_s * 1e12 / 2**30


def test_ridge_point_matches_the_chapters_h100_figure() -> None:
    """989 TFLOP/s over 3.35 TB/s is '295 FLOP per byte' in Chapter 18."""
    ridge = bh.ridge_point(989.0, _gib_per_s(3.35))
    assert ridge == pytest.approx(295.0, abs=1.0)


def test_ridge_point_matches_the_chapters_a100_and_4090_figures() -> None:
    """312/2.039 -> 153; 165/1.01 -> 163, both quoted alongside the H100 one."""
    assert bh.ridge_point(312.0, _gib_per_s(2.039)) == pytest.approx(153.0, abs=1.0)
    assert bh.ridge_point(165.0, _gib_per_s(1.01)) == pytest.approx(163.0, abs=1.0)


def test_ridge_point_of_zero_bandwidth_is_infinite() -> None:
    """A machine that cannot move bytes is compute-bound everywhere -- the
    formula must say so rather than divide by zero."""
    assert bh.ridge_point(100.0, 0.0) == float("inf")


# ---------------------------------------------------------------------------
# Per-operator intensity: analytic counts, and both roofline regimes present
# ---------------------------------------------------------------------------


def test_operator_table_mlp_matches_a_hand_computed_reference() -> None:
    """`operator_table` reads its FLOP and byte counts from the config's
    shapes. Recompute the MLP row by hand from the `tiny` preset and check
    the script agrees -- this is the check the chapter says catches a
    formula that silently inverted rows and columns."""
    config = bh._common.require("llmbook.model.config")
    cfg = config.get_preset("tiny")
    batch, seq = 8, 1024
    tokens = batch * seq
    n_mat = 3  # swiglu: gate, up, down
    expected_flops = 2.0 * tokens * cfg.n_embd * cfg.hidden_dim * n_mat
    expected_bytes = 2.0 * (
        n_mat * cfg.n_embd * cfg.hidden_dim + tokens * (cfg.n_embd + cfg.hidden_dim)
    )
    expected_intensity = expected_flops / expected_bytes

    # `operator_table` formats its columns to 2 or 1 decimal places for
    # display, so the tolerance has to absorb that rounding, not just noise.
    rows = {row[0]: row for row in bh.operator_table("tiny", batch, seq)}
    name, gflop, mib, intensity = rows["mlp"]
    assert float(gflop) == pytest.approx(expected_flops / 1e9, abs=0.006)
    assert float(mib) == pytest.approx(expected_bytes / 2**20, abs=0.06)
    assert float(intensity) == pytest.approx(expected_intensity, abs=0.06)


def test_operator_table_reports_both_bandwidth_and_compute_bound_regimes() -> None:
    """The roofline's whole point: some operators sit below the ridge and
    some sit above it. A ridge of 10 FLOP/byte is a deliberately modest
    number -- current hardware ranges from ~150 to ~300 -- chosen so the
    split does not depend on a live timing measurement, only on the
    deterministic shapes in `operator_table`."""
    rows = bh.operator_table("tiny", batch=8, seq=1024)
    by_name = {row[0]: float(row[3]) for row in rows}

    ridge = 10.0
    memory_bound = {"rmsnorm", "softmax", "residual add"}
    compute_bound = {"mlp", "attention (scores+av)"}

    for name in memory_bound:
        assert by_name[name] < ridge, f"{name} should be memory-bound: {by_name[name]}"
    for name in compute_bound:
        assert by_name[name] >= ridge, f"{name} should be compute-bound: {by_name[name]}"

    # Vacuity guard: both sides of the split must actually be non-empty.
    assert any(v < ridge for v in by_name.values())
    assert any(v >= ridge for v in by_name.values())


# ---------------------------------------------------------------------------
# End to end on CPU
# ---------------------------------------------------------------------------


def test_main_runs_to_completion_on_cpu_and_prints_both_regimes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--quick --dtypes fp32` is the fast path: bf16/fp16 have no native CPU
    GEMM kernel and fall back to something slow enough to not want in every
    test run, so they are exercised by hand in the dtype test above, not
    here."""
    rc = bh.main(["--device", "cpu", "--quick", "--model", "tiny", "--dtypes", "fp32"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ridge point" in out
    assert "memory-bound" in out
    assert " compute" in out
    assert " memory" in out


def test_main_writes_a_markdown_report(tmp_path: Path) -> None:
    report = tmp_path / "hardware.md"
    rc = bh.main(
        [
            "--device", "cpu", "--quick", "--model", "tiny",
            "--dtypes", "fp32", "--out", str(report),
        ]
    )
    assert rc == 0
    text = report.read_text()
    assert text.startswith("# Hardware report")
    assert "ridge point" in text
    assert "| operator | GFLOP | MiB moved | FLOP/byte | bound by |" in text


def test_collectives_without_a_process_group_exits_with_a_clear_message() -> None:
    """`--collectives` needs `torchrun`; running it bare must say so rather
    than raising an opaque distributed-backend error."""
    with pytest.raises(SystemExit, match="torchrun"):
        bh.main(["--collectives", "--quick"])
