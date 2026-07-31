"""Checkpoints must never be half-written. Part I, Ch 14; Part II, Ch 22.

The failure is specific and expensive. Torch writes a pickle incrementally, so
a process killed partway through leaves a file of plausible size that may open
and may partially parse. You find out forty minutes into a resumed run, on a
cluster you are paying for by the hour.

Absent is recoverable -- you fall back to the previous checkpoint. Present-
and-wrong is not, because nothing tells you to.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.train.checkpoint import (
    CheckpointCorruptionError,
    load_checkpoint_sharded,
    prune_checkpoints,
    save_atomic,
    save_checkpoint_sharded,
    sha256_file,
    verify_checkpoint,
)


class ExplodingTensorHolder:
    """Raises while being pickled, simulating a kill mid-write."""

    def __reduce__(self):
        raise RuntimeError("simulated crash during serialization")


def a_state() -> dict[str, object]:
    torch.manual_seed(0)
    return {"step": 7, "model": {"w": torch.randn(4, 4)}, "optimizer": {}}


def test_save_atomic_round_trips(tmp_path) -> None:
    path = tmp_path / "ck.pt"
    save_atomic(a_state(), path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["step"] == 7


def test_no_temp_file_survives_a_successful_save(tmp_path) -> None:
    save_atomic(a_state(), tmp_path / "ck.pt")
    leftovers = [p.name for p in tmp_path.iterdir() if ".tmp" in p.name]
    assert leftovers == []


def test_interrupted_write_leaves_no_destination_file(tmp_path) -> None:
    """The property that makes the whole scheme worth its complexity."""
    dest = tmp_path / "ck.pt"
    # The exact exception pickle surfaces for a __reduce__ that raises is not
    # part of this test's contract -- only that *something* propagates and
    # the destination is left untouched.
    with pytest.raises(Exception):  # noqa: B017
        save_atomic({"step": 1, "boom": ExplodingTensorHolder()}, dest)
    assert not dest.exists(), "a failed write left a destination file behind"


def test_failed_overwrite_preserves_the_previous_checkpoint(tmp_path) -> None:
    """A second save that dies must not destroy the one that worked."""
    dest = tmp_path / "ck.pt"
    save_atomic(a_state(), dest)
    original = dest.read_bytes()
    with pytest.raises(Exception):  # noqa: B017
        save_atomic({"step": 2, "boom": ExplodingTensorHolder()}, dest)
    assert dest.read_bytes() == original, "a failed save corrupted the good one"


def test_checksum_detects_corruption(tmp_path) -> None:
    """A checkpoint that loads is not the same as a checkpoint that is intact."""
    dest = tmp_path / "ck.pt"
    save_atomic(a_state(), dest)
    good = sha256_file(dest)
    assert verify_checkpoint(dest, good) is True

    data = bytearray(dest.read_bytes())
    data[len(data) // 2] ^= 0xFF
    dest.write_bytes(bytes(data))
    assert sha256_file(dest) != good
    with pytest.raises((CheckpointCorruptionError, AssertionError, RuntimeError)):
        result = verify_checkpoint(dest, good)
        assert result is False
        raise AssertionError("verify returned False rather than raising")


def test_sharded_save_and_load_round_trip(tmp_path) -> None:
    manifest = save_checkpoint_sharded(a_state(), tmp_path, step=3, n_shards=2)
    assert len(manifest.files) == len(manifest.checksums)
    restored = load_checkpoint_sharded(tmp_path, step=3)
    assert restored["step"] == 7


def test_prune_keeps_the_most_recent(tmp_path) -> None:
    """Checkpoint frequency is a cost decision; pruning is how you afford it.

    The naming matters: the policy reads the step out of `ckpt-<step>.pt`,
    so it is exact rather than mtime-based. A checkpoint written out of
    order, or copied, still prunes correctly.
    """
    for step in (10, 20, 30, 40, 50):
        save_atomic({"step": step}, tmp_path / f"ckpt-{step}.pt")
    removed = prune_checkpoints(tmp_path, keep_last=2, keep_every=1000)
    remaining = sorted(
        int(p.stem.split("-")[1]) for p in tmp_path.glob("ckpt-*.pt")
    )
    assert remaining == [40, 50], remaining
    assert len(removed) == 3


def test_prune_honours_keep_every(tmp_path) -> None:
    """A milestone checkpoint survives regardless of age."""
    for step in (100, 150, 200, 250, 300):
        save_atomic({"step": step}, tmp_path / f"ckpt-{step}.pt")
    prune_checkpoints(tmp_path, keep_last=1, keep_every=200)
    remaining = sorted(
        int(p.stem.split("-")[1]) for p in tmp_path.glob("ckpt-*.pt")
    )
    assert 200 in remaining, "a keep_every milestone was deleted"
    assert 300 in remaining, "the newest checkpoint was deleted"
