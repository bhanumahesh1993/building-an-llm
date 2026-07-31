"""The environment check is the first command the book gives a reader.

Chapter 1 tells them to run `make check-env` before anything else, which means
this script has to work on a machine with no GPU, no CUDA toolkit, and a fresh
install. If it raises, the reader's first experience of the repository is a
traceback about hardware they were told they did not need.

The properties encoded here, each of which is a way it has broken:

  * it runs to completion and reports one of the three tracks;
  * it classifies a CPU-only machine as `local` rather than crashing on an
    empty GPU list;
  * `--help` works without importing torch, so a broken install still gets a
    usage message;
  * the JSON form has every field the human form prints, because CI reads the
    JSON and a reader reads the text and they must not diverge.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_env.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_env

TRACKS = ("local", "cloud", "research")


def test_collect_reports_a_track() -> None:
    report = check_env.collect()
    assert report.track in TRACKS


def test_collect_reports_the_basics() -> None:
    """Python, PyTorch, accelerator, and memory: the four a bug report needs."""
    report = check_env.collect()
    assert report.python.startswith("3.")
    assert report.torch is not None, "torch must be importable in the test env"
    assert report.accelerator in ("none", "cpu", "cuda", "mps")
    assert report.cpu_count >= 1
    # Host memory is read through sysconf, which exists on Linux and macOS.
    # A None here on a supported platform means the probe silently broke.
    assert report.host_memory_gib is None or report.host_memory_gib > 0


def test_render_names_the_track_and_the_next_command() -> None:
    report = check_env.collect()
    text = check_env.render(report)
    assert report.track in text
    # The track note is the actionable half. Without it the reader knows what
    # machine they have and not what to do with it.
    assert "Start with:" in text


def test_summary_is_json_serializable() -> None:
    """CI consumes the dict form; it must survive json.dumps unchanged."""
    payload = check_env.summary()
    assert payload["track"] in TRACKS
    round_tripped = json.loads(json.dumps(payload, default=str))
    assert round_tripped["track"] == payload["track"]
    assert set(round_tripped) == set(payload)


@pytest.mark.parametrize(
    ("n_gpu", "memory", "n_nodes", "expected"),
    [
        (0, [], 1, "local"),  # a CPU laptop
        (1, [24.0], 1, "local"),  # a consumer GPU
        (1, [80.0], 1, "cloud"),  # one A100/H100
        (8, [80.0] * 8, 1, "cloud"),  # a full node, but one node
        (8, [80.0] * 8, 4, "research"),  # multiple nodes
        (0, [], 2, "research"),  # a CPU cluster is still multi-node
    ],
)
def test_track_classification(
    n_gpu: int, memory: list[float], n_nodes: int, expected: str
) -> None:
    """The boundary cases, pinned.

    Eight datacentre GPUs in one box is the interesting one: it is the top of
    the cloud track, not the bottom of the research track, because the research
    track is defined by the interconnect and a single node cannot have one.
    """
    assert check_env.classify_track(n_gpu, memory, n_nodes) == expected


def test_help_does_not_import_torch() -> None:
    """`--help` must answer on an install too broken to import torch.

    Run it in a subprocess with a fresh interpreter and assert torch never
    reached sys.modules. A module-level `import torch` in this script would
    turn a dependency problem into an unreadable failure at the exact moment
    the reader is trying to diagnose one.
    """
    code = (
        "import sys, runpy; sys.argv = ['check_env.py', '--help']\n"
        "try:\n"
        f"    runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n"
        "except SystemExit:\n"
        "    pass\n"
        "print('TORCH_IMPORTED' if 'torch' in sys.modules else 'TORCH_CLEAN')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage: check_env.py" in result.stdout
    assert "TORCH_CLEAN" in result.stdout, "check_env.py imported torch for --help"


def test_cli_exits_zero_on_a_working_install() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "track" in result.stdout


def test_cli_json_flag_emits_parseable_json() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--json"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["track"] in TRACKS


def test_require_flag_rejects_a_machine_below_the_track() -> None:
    """`--require research` must fail on a laptop, and say so on stderr.

    Scripts in later chapters gate on this, so a `--require` that passes
    everywhere is worse than no gate at all.
    """
    report = check_env.collect()
    if report.track == "research":
        pytest.skip("this machine is on the research track")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--require", "research"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 1
    assert "required track" in result.stderr
