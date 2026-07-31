"""The minimum viable run record: what produced this checkpoint, six months on.

Chapter 4 (PyTorch for LLM Development).

Every run writes one JSON file before it starts. It has the git commit and
whether the tree was dirty, the resolved config (and a hash of it, so two
records can be compared without a diff), the library and CUDA versions, the
hardware, the seed, and the start time -- the minimum a person needs to
answer "what produced this checkpoint?" without guessing. Anything you could
not reconstruct from the repository goes in; anything you could is a
pointer, not a copy.

Chapter 14's ``llmbook/train/checkpoint.py`` extends this: the run record is
written once, at the top of a run, while a checkpoint's resume payload
carries the *moving* parts (step, RNG, dataloader position) that change every
few seconds. Read this module first; the checkpoint contract only makes
sense once this one does.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_sha(cwd: str | Path = _REPO_ROOT) -> str:
    """The current commit, or ``"unknown"`` outside a git checkout.

    The book's printed version calls ``subprocess.check_output`` directly
    and lets a non-repository raise. That is the right behavior for a script
    launched from a checked-out clone; it is the wrong one for a test suite
    that may run from a source tarball or a shallow CI checkout, so this
    wrapper degrades to ``"unknown"`` instead of failing the run record
    itself.
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _git_dirty(cwd: str | Path = _REPO_ROOT) -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            text=True,
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
        )
        return bool(out.strip())
    except (OSError, subprocess.CalledProcessError):
        return False


def config_hash(cfg: dict[str, Any]) -> str:
    """A short, stable hash of a resolved config.

    Sorted-key JSON makes the hash independent of dict insertion order, so
    the same logical config always hashes the same regardless of how it was
    assembled (CLI overrides applied in a different order, YAML key order
    changed by a formatter). Non-JSON-native values (tensors, paths) are
    stringified rather than raising, because a run record that crashes on an
    unusual config value is worse than one that hashes a slightly lossy
    representation of it.
    """
    payload = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class RunRecord:
    """Everything needed to answer "what produced this checkpoint?"

    The first eight fields are exactly what Chapter 4 prints. The rest are an
    accepted superset: ``config_hash`` makes two records comparable without a
    diff, and ``metrics``/``artifacts`` give :func:`update_run_record`
    somewhere to write the things that are only known once the run ends
    (final loss, checkpoint paths) without turning the record into a mutable
    dataclass.
    """

    run_id: str
    git_sha: str
    git_dirty: bool
    config: dict[str, Any]
    torch_version: str
    cuda_version: str | None
    device_name: str
    seed: int
    started_at: float
    config_hash: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)


def write_run_record(
    out: Path, cfg: dict[str, Any], seed: int, *, allow_dirty: bool = False
) -> RunRecord:
    """Fill the record from the environment and write ``run.json``.

    The writer fills every field from the environment rather than from
    arguments, because a field a human types is a field a human can get
    wrong.

    Args:
        out: Run directory. Created if missing.
        cfg: The fully resolved config (after CLI overrides), recorded
            verbatim so the record is self-contained.
        seed: The seed this run was launched with.
        allow_dirty: Refuse to start a run when the working tree is dirty
            unless this is set. It feels pedantic on day one and it is the
            difference between a checkpoint you can explain and one you
            cannot -- Chapter 4's own words for it.

    Returns:
        The record that was written.

    Raises:
        RuntimeError: The tree is dirty and ``allow_dirty`` was not passed.
    """
    out = Path(out)
    dirty = _git_dirty()
    if dirty and not allow_dirty:
        raise RuntimeError(
            "working tree is dirty; pass allow_dirty=True to start anyway. "
            "A checkpoint produced from an unrecorded diff is a checkpoint "
            "nobody can explain in six months."
        )
    rec = RunRecord(
        run_id=out.name,
        git_sha=_git_sha(),
        git_dirty=dirty,
        config=cfg,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        device_name=(
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else (platform.processor() or platform.machine())
        ),
        seed=seed,
        started_at=time.time(),
        config_hash=config_hash(cfg),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(asdict(rec), indent=2), encoding="utf-8")
    return rec


def load_run_record(out: str | Path) -> RunRecord:
    """Read a previously written ``run.json`` back into a :class:`RunRecord`."""
    data = json.loads((Path(out) / "run.json").read_text(encoding="utf-8"))
    return RunRecord(**data)


def update_run_record(
    out: str | Path,
    *,
    metrics: dict[str, float] | None = None,
    artifacts: dict[str, str] | None = None,
) -> RunRecord:
    """Merge final metrics and artifact paths into an existing ``run.json``.

    The record is written once at the top of a run (:func:`write_run_record`)
    because most of it -- git state, hardware, seed -- is only meaningful as
    a snapshot of what was true at launch. ``metrics`` and ``artifacts`` are
    the two fields that are only known at the end, so this is a separate,
    explicit merge rather than a mutable field on the frozen record.
    """
    out = Path(out)
    rec = load_run_record(out)
    merged = RunRecord(
        **{
            **asdict(rec),
            "metrics": {**rec.metrics, **(metrics or {})},
            "artifacts": {**rec.artifacts, **(artifacts or {})},
        }
    )
    (out / "run.json").write_text(json.dumps(asdict(merged), indent=2), encoding="utf-8")
    return merged


__all__ = [
    "RunRecord",
    "config_hash",
    "load_run_record",
    "update_run_record",
    "write_run_record",
]
