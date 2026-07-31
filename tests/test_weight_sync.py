"""Post-sync rollout weights must be bitwise equal to the trainer's.

Chapter 32 (Reinforcement Learning at Scale), problem three.

Two properties, and the first one is why this file exists:

  * after a sync, ``torch.equal`` -- not ``torch.allclose`` -- holds for every
    parameter, on every transport and every encoding;
  * the delta path and the full path converge to the same state, bit for bit,
    so choosing one is a performance decision and never a correctness one.

A weight sync that is *nearly* right is a policy-version bug wearing a
disguise, and it will show up later as the engine-mismatch problem with no way
to distinguish it from ordinary kernel variance. This suite is what stops that
from being discovered in a reward curve.

CPU, no GPU, no network, under a second.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.rl.weight_sync import (
    DeltaSync,
    FileTransport,
    FullCheckpointSync,
    InMemoryTransport,
    SyncCoordinator,
    assert_synced,
    state_dict_bytes,
    tensor_digest,
)

DTYPES = [torch.float32, torch.bfloat16, torch.float16]


def make_states(seed: int = 0) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """An old state and a new one, with one tensor deliberately unchanged.

    The frozen tensor is what makes the delta path's saving observable: a run
    where every parameter moved is a run where "send only what changed" sends
    everything, which is true for full-parameter RL and is exactly why the
    LoRA-style case is the one worth testing.
    """
    gen = torch.Generator().manual_seed(seed)
    old = {
        "layer.0.weight": torch.randn(16, 24, generator=gen),
        "layer.0.bias": torch.randn(24, generator=gen),
        "frozen.embed": torch.randn(8, 8, generator=gen),
        "half.weight": torch.randn(4, 4, generator=gen).to(torch.bfloat16),
    }
    new = {k: v.clone() for k, v in old.items()}
    new["layer.0.weight"] = torch.randn(16, 24, generator=gen)
    new["layer.0.bias"] = old["layer.0.bias"] + 1e-4
    new["half.weight"] = (old["half.weight"].float() + 0.5).to(torch.bfloat16)
    return old, new


# ---------------------------------------------------------------------------
# The assertion itself
# ---------------------------------------------------------------------------


def test_assert_synced_accepts_identical() -> None:
    _, new = make_states()
    assert_synced(new, {k: v.clone() for k, v in new.items()})


def test_assert_synced_rejects_one_bit() -> None:
    """A single flipped bit must fail, which ``allclose`` would not notice."""
    _, new = make_states()
    corrupted = {k: v.clone() for k, v in new.items()}
    flat = corrupted["layer.0.weight"].view(-1)
    flat[0] = torch.nextafter(flat[0], torch.tensor(float("inf")))
    assert torch.allclose(new["layer.0.weight"], corrupted["layer.0.weight"])
    with pytest.raises(RuntimeError, match=r"weight desync at layer\.0\.weight"):
        assert_synced(new, corrupted)


def test_assert_synced_rejects_missing_key() -> None:
    _, new = make_states()
    partial = {k: v for k, v in new.items() if k != "frozen.embed"}
    with pytest.raises(AssertionError):
        assert_synced(new, partial)


# ---------------------------------------------------------------------------
# Full checkpoint, both transports
# ---------------------------------------------------------------------------


def test_full_sync_in_memory_is_bitwise() -> None:
    _, new = make_states()
    syncer = FullCheckpointSync(InMemoryTransport())
    stats = syncer.push(new)
    assert_synced(new, syncer.pull())
    assert stats.tensors_moved == stats.tensors_total == len(new)
    assert stats.bytes_moved == state_dict_bytes(new.values())


def test_full_sync_through_disk_is_bitwise(tmp_path) -> None:
    """The pass-through path: the only contract between halves is a directory."""
    _, new = make_states()
    syncer = FullCheckpointSync(FileTransport(tmp_path / "sync"))
    syncer.push(new)
    assert_synced(new, syncer.pull())


# ---------------------------------------------------------------------------
# Delta, both encodings, and convergence with the full path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encoding", ["changed", "xor"])
def test_delta_sync_is_bitwise(encoding: str) -> None:
    old, new = make_states()
    syncer = DeltaSync(InMemoryTransport(), encoding=encoding)
    syncer.push(new, base_sd=old)
    rebuilt = syncer.pull(old)
    assert_synced(new, rebuilt)
    syncer.verify(new, rebuilt)


@pytest.mark.parametrize("encoding", ["changed", "xor"])
def test_delta_and_full_converge_to_the_same_state(encoding: str) -> None:
    """The property the chapter's exercise four asks you to verify."""
    old, new = make_states()
    full = FullCheckpointSync(InMemoryTransport())
    full.push(new)
    delta = DeltaSync(InMemoryTransport(), encoding=encoding)
    delta.push(new, base_sd=old)

    from_full = full.pull()
    from_delta = delta.pull(old)
    assert from_full.keys() == from_delta.keys()
    for name in from_full:
        assert torch.equal(from_full[name], from_delta[name]), name


def test_delta_skips_unchanged_tensors() -> None:
    """Bytes moved is the reason to do this at all; assert the saving is real."""
    old, new = make_states()
    delta = DeltaSync(InMemoryTransport(), encoding="changed")
    stats = delta.push(new, base_sd=old)
    assert stats.tensors_moved == 3
    assert stats.tensors_total == 4
    assert stats.skipped_fraction == pytest.approx(0.25)
    assert stats.bytes_moved < state_dict_bytes(new.values())


def test_delta_carries_a_new_parameter_whole() -> None:
    """A key the far side has never seen must arrive, not be silently dropped.

    Dropping it is how a fine-tuned model gets served with a randomly
    initialized output layer.
    """
    old, new = make_states()
    new["head.weight"] = torch.ones(3, 3)
    delta = DeltaSync(InMemoryTransport())
    delta.push(new, base_sd=old)
    rebuilt = delta.pull(old)
    assert "head.weight" in rebuilt
    assert_synced(new, rebuilt)


# ---------------------------------------------------------------------------
# The defect the module's docstring records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_arithmetic_delta_is_not_bitwise(dtype: torch.dtype) -> None:
    """``old + (new - old)`` does not reproduce ``new``. Hence the two encodings.

    This is the bug the first version of ``weight_sync`` shipped: it passed
    ``allclose``, it passed a smoke test built from a uniform perturbation,
    and it fails here. Keeping the assertion means nobody re-introduces the
    arithmetic path believing it is exact.
    """
    gen = torch.Generator().manual_seed(3)
    a = torch.randn(4096, generator=gen).to(dtype)
    b = torch.randn(4096, generator=gen).to(dtype)
    assert not torch.equal(a + (b - a), b)


def test_uniform_perturbation_round_trips_which_is_why_the_bug_survives() -> None:
    """The smoke test that let the arithmetic delta through review."""
    gen = torch.Generator().manual_seed(3)
    a = torch.randn(4096, generator=gen)
    b = a + 0.01
    assert torch.equal(a + (b - a), b)


# ---------------------------------------------------------------------------
# Digests and the coordinator
# ---------------------------------------------------------------------------


def test_tensor_digest_separates_dtype_and_shape() -> None:
    """Same values, different dtype or shape, must not hash the same."""
    base = torch.arange(12, dtype=torch.float32)
    assert tensor_digest(base) != tensor_digest(base.to(torch.float64))
    assert tensor_digest(base) != tensor_digest(base.reshape(3, 4))
    assert tensor_digest(base) == tensor_digest(base.clone())


def test_coordinator_syncs_every_worker_atomically() -> None:
    """A worker is out of rotation while it syncs, and back in afterwards."""

    class Worker:
        def __init__(self) -> None:
            self.state: dict[str, torch.Tensor] = {}
            self.version = 0
            self.in_rotation = True
            self.rotation_during_sync: list[bool] = []

        def sync(self, state, version: int) -> None:
            self.in_rotation = False
            self.rotation_during_sync.append(self.in_rotation)
            self.state = {k: v.clone() for k, v in state.items()}
            self.version = version
            self.in_rotation = True

    _, new = make_states()
    workers = [Worker(), Worker()]
    coordinator = SyncCoordinator(workers=list(workers))
    coordinator.sync_all(new, FullCheckpointSync(InMemoryTransport()))

    for worker in workers:
        assert worker.version == 1
        assert worker.in_rotation
        assert worker.rotation_during_sync == [False]
        assert_synced(new, worker.state)


def test_coordinator_report_is_written(tmp_path) -> None:
    old, new = make_states()
    coordinator = SyncCoordinator()
    coordinator.sync_all(new, DeltaSync(InMemoryTransport()), base_sd=old)
    path = coordinator.write_report(tmp_path / "sync.json")
    assert path.exists()
    assert "bytes_moved" in path.read_text(encoding="utf-8")
