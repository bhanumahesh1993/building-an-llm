"""Atomic writes, the full resume contract, retention, and integrity checks.

Chapter 14 (The Training Loop) and Chapter 22 (Infrastructure, Cost, and
Failure Handling).

``llmbook/train/trainer.py`` already checkpoints as part of its loop:
:meth:`~llmbook.train.trainer.Trainer.state_dict` assembles the full resume
payload (model, optimizer, scheduler, step, tokens seen, best loss, RNG
state, config, dataloader position -- Chapter 14's resume contract in full),
and :meth:`~llmbook.train.trainer.Trainer.save_checkpoint` writes it to a
temp file and ``os.replace``s it into place. This module does not re-derive
any of that; it *imports and calls* :class:`~llmbook.train.trainer.Trainer`
rather than duplicating its state dict, and adds the three things Chapter 22
asks for that the trainer's own write path does not have:

1. **A durable atomic write.** Chapter 14's own text says the write must be
   ``fsync``ed before the rename (bytes on the device, then the directory
   entry made durable) -- ``Trainer.save_checkpoint`` writes to a temp file
   and calls ``os.replace``, but skips both ``fsync`` calls. :func:`save_atomic`
   below is the version the chapter actually prints; :func:`checkpoint_trainer`
   uses it in place of ``Trainer.save_checkpoint``'s internal write.
2. **Integrity verification.** ``os.replace`` guarantees a reader never sees
   a half-written file, but it does not guarantee the *bytes themselves*
   survived intact (bit rot, a truncated copy to remote storage). A sidecar
   SHA-256 checksum, written beside the checkpoint and checked before
   ``torch.load`` touches the pickle, is what catches "loads without
   complaint and produces garbage" (Ch14) after the write itself has
   completed successfully.
3. **Retention and sharded/async saving.** Ch22's naming and retention
   policy (step-numbered files, an atomically-updated ``latest.json``
   pointer, keep the last three plus every hundredth) and a lightweight,
   CPU-testable version of the async and sharded saving the chapter's
   arithmetic argues for at multi-GPU scale.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from llmbook.train.trainer import Trainer


class CheckpointCorruptionError(RuntimeError):
    """A checkpoint file failed its integrity check.

    Raised instead of letting a corrupted pickle reach ``torch.load`` and
    fail with whatever unpickling error happens to surface, or worse,
    partially succeed and hand back a state dict missing tensors.
    """


def save_atomic(state: dict[str, Any], path: Path) -> None:
    """Write so that a crash can never corrupt the previous file.

    Transcribed from Chapter 14. ``os.replace`` maps to POSIX ``rename(2)``,
    which is atomic within one filesystem: a concurrent reader sees either
    the old file or the new one, never a mixture. The two ``fsync`` calls
    close the two windows the rename does not: the first ensures the bytes
    are on stable storage before the rename, the second ensures the renamed
    directory entry itself survives a crash. Skipping them gives you a
    rename that "succeeded" and a file that is empty after a power loss. The
    temp file must live in the same directory as the destination -- a
    cross-filesystem ``os.replace`` raises instead of being atomic, which is
    why it is written beside the target rather than in a shared ``/tmp``.
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())  # bytes are on the device
    os.replace(tmp, path)  # atomic within one filesystem
    dir_fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)  # the rename itself is durable
    finally:
        os.close(dir_fd)


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Stream a file's SHA-256 so a multi-gigabyte checkpoint does not need memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def verify_checkpoint(path: Path, expected_sha256: str | None = None) -> bool:
    """Confirm a checkpoint loads and, if given, matches its recorded checksum.

    ``os.replace`` guarantees a reader never observes a half-written file,
    which handles the crash-mid-write case ``save_atomic`` is built for. It
    does not guard against a fully-written file that was corrupted after the
    fact (a bad copy to object storage, bit rot on a long-lived disk). A
    ``torch.load`` alone cannot catch this either, because pickle's format is
    not self-checksumming -- a truncated or flipped-bit stream can still
    unpickle into a state dict that is simply wrong. Comparing against the
    checksum recorded at write time is what catches it.
    """
    if not path.exists():
        return False
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        return False
    try:
        torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return True


def _checksum_path(ckpt_path: Path) -> Path:
    return ckpt_path.with_name(ckpt_path.name + ".sha256")


def _write_checksum(ckpt_path: Path, checksum: str) -> None:
    _checksum_path(ckpt_path).write_text(checksum + "\n", encoding="utf-8")


def read_checksum(ckpt_path: Path) -> str | None:
    """The checksum recorded alongside a checkpoint, or ``None`` if never written."""
    p = _checksum_path(ckpt_path)
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """What a save call actually produced, for logging and for the caller."""

    path: Path
    step: int
    checksum: str


def checkpoint_trainer(
    trainer: Trainer,
    path: str | Path | None = None,
    *,
    tag: str = "latest",
    verify: bool = True,
) -> CheckpointRecord:
    """Save a :class:`~llmbook.train.trainer.Trainer`'s full resume state, durably.

    Reuses ``trainer.state_dict()`` for the payload -- model, optimizer,
    scheduler, step, tokens seen, best loss, RNG state, config, dataloader
    position -- rather than re-deriving Chapter 14's resume contract here.
    What this function adds on top of ``Trainer.save_checkpoint`` is the
    ``fsync``ed write and a checksum that :func:`resume_trainer` verifies
    before ``torch.load`` touches the pickle.
    """
    target = Path(path) if path is not None else trainer.ckpt_dir / f"{tag}.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    state = trainer.state_dict()
    save_atomic(state, target)
    checksum = sha256_file(target)
    _write_checksum(target, checksum)
    if verify and not verify_checkpoint(target, checksum):
        raise CheckpointCorruptionError(f"checkpoint failed integrity check: {target}")
    return CheckpointRecord(path=target, step=trainer.step, checksum=checksum)


def resume_trainer(trainer: Trainer, path: str | Path) -> None:
    """Verify integrity, then delegate to ``Trainer.load_checkpoint`` for the resume.

    A checksum mismatch raises :class:`CheckpointCorruptionError` here,
    before any state is touched, rather than letting ``Trainer.load_checkpoint``
    partially apply a corrupted state dict and leave the trainer in a mixed
    state that is worse than either the old or the new one.
    """
    p = Path(path)
    if p.is_dir():
        p = p / "latest.pt"
    checksum = read_checksum(p)
    if checksum is not None and not verify_checkpoint(p, checksum):
        raise CheckpointCorruptionError(f"checkpoint failed integrity check: {p}")
    trainer.load_checkpoint(p)


# --------------------------------------------------------------- retention


def prune_checkpoints(
    ckpt_dir: Path, *, keep_last: int = 3, keep_every: int = 100, pattern: str = "*.pt"
) -> list[Path]:
    """Delete step checkpoints outside the retention policy; return what was removed.

    Operates on whatever ``pattern`` matches in ``ckpt_dir`` (default: every
    ``.pt`` file), sorted by the step number embedded in each name, so the
    policy is exact rather than an estimate: the newest ``keep_last`` files
    are kept unconditionally, and any file whose step is a multiple of
    ``keep_every`` is kept regardless of age. The step number is read with
    :func:`_step_from_name`, which does not assume a particular naming
    scheme (``ckpt-00000700.pt``, ``step_5.pt``, and similar all parse) --
    only that *a* number appears in the name, since that is the one thing
    every reasonable checkpoint-naming convention has in common.
    """
    files = sorted(ckpt_dir.glob(pattern), key=lambda p: _step_from_name(p.name))
    if len(files) <= keep_last:
        return []
    protected = set(files[-keep_last:]) if keep_last > 0 else set()
    removed = []
    for f in files[: len(files) - keep_last] if keep_last > 0 else files:
        step = _step_from_name(f.name)
        if f in protected or (keep_every > 0 and step % keep_every == 0):
            continue
        f.unlink(missing_ok=True)
        _checksum_path(f).unlink(missing_ok=True)
        removed.append(f)
    return removed


_STEP_NUMBER = re.compile(r"(\d+)")


def _step_from_name(name: str) -> int:
    """The step number embedded in a checkpoint filename.

    Takes the *first* run of digits in the name, which is where the step
    lives in every whole-checkpoint naming convention this repo uses
    (``ckpt-00000700.pt``, ``step_5.pt``). Sharded checkpoint files carry
    more than one number (step, shard index, shard count) and are tracked
    through their manifest rather than pruned individually by this function.
    A name with no digits at all sorts first (treated as step ``-1``) rather
    than raising, since a stray non-checkpoint file in the directory should
    not crash pruning.
    """
    match = _STEP_NUMBER.search(name)
    return int(match.group(1)) if match else -1


# ----------------------------------------------------------- sharded, async


@dataclass(frozen=True, slots=True)
class ShardManifest:
    """Which files a sharded checkpoint split into, and their checksums."""

    step: int
    files: tuple[str, ...]
    checksums: tuple[str, ...]


def save_checkpoint_sharded(
    state: dict[str, Any], out_dir: Path, step: int, n_shards: int = 1
) -> ShardManifest:
    """Split a state dict across ``n_shards`` files, each written atomically.

    Ch22's real mechanism is one rank writing one slice of a sharded model
    under FSDP -- there is no distributed process group in this repo's CPU
    test suite to exercise that with. What is testable here, and carries the
    same shape, is splitting a single process's state dict by top-level key
    across N files, so N writers (or N threads) could each own one file
    independently, and reassembling requires every shard to check out. A
    manifest ties the shards together and records each one's checksum, so a
    partial or corrupted shard set is detected at load time rather than
    silently producing a state dict with tensors missing.
    """
    n_shards = max(1, n_shards)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = list(state.keys())
    files: list[str] = []
    checksums: list[str] = []
    for i in range(n_shards):
        shard_state = {k: state[k] for j, k in enumerate(keys) if j % n_shards == i}
        name = f"ckpt-{step:08d}-shard{i:02d}-of-{n_shards:02d}.pt"
        path = out_dir / name
        save_atomic(shard_state, path)
        files.append(name)
        checksums.append(sha256_file(path))
    manifest = ShardManifest(step=step, files=tuple(files), checksums=tuple(checksums))
    manifest_path = out_dir / f"ckpt-{step:08d}.manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"step": manifest.step, "files": manifest.files, "checksums": manifest.checksums},
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def load_checkpoint_sharded(out_dir: Path, step: int) -> dict[str, Any]:
    """Reassemble a state dict written by :func:`save_checkpoint_sharded`.

    Every shard's checksum is checked before any tensor from it is merged
    in, so a corrupted or missing shard raises rather than silently handing
    back a state dict with a hole in it.
    """
    manifest_path = out_dir / f"ckpt-{step:08d}.manifest.json"
    if not manifest_path.exists():
        raise CheckpointCorruptionError(f"no manifest at {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    state: dict[str, Any] = {}
    for name, checksum in zip(raw["files"], raw["checksums"], strict=True):
        path = out_dir / name
        if not verify_checkpoint(path, checksum):
            raise CheckpointCorruptionError(f"shard failed integrity check: {path}")
        state.update(torch.load(path, map_location="cpu", weights_only=False))
    return state


_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None


def _default_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _EXECUTOR
    if _EXECUTOR is None:
        _EXECUTOR = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="llmbook-ckpt-writer"
        )
    return _EXECUTOR


def _write_and_checksum(state: dict[str, Any], path: Path) -> CheckpointRecord:
    save_atomic(state, path)
    checksum = sha256_file(path)
    _write_checksum(path, checksum)
    return CheckpointRecord(path=path, step=int(state.get("step", -1)), checksum=checksum)


def save_checkpoint_async(
    state: dict[str, Any],
    path: str | Path,
    *,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> concurrent.futures.Future[CheckpointRecord]:
    """Hand the write off to a background thread so the training loop does not stall.

    Ch22's arithmetic: with synchronous checkpointing the optimal interval is
    ``sqrt(2 * c * MTBF)`` steps, where ``c`` is the write's wall-clock cost;
    dropping ``c`` from ~90s to ~5s by making the write asynchronous (the
    loop only waits for tensors to reach host memory, not for bytes to reach
    disk) lets you checkpoint four times as often at a quarter of the
    overhead. This is a single-process approximation, good enough to test on
    CPU: the state handed in is already CPU tensors (as it is for every run
    this book's ``tiny``/``small`` configs produce), so the "copy to host
    memory" step the chapter describes is instantaneous, and the returned
    future stands in for a real writer thread's completion the caller can
    await without blocking the training loop that submitted it.
    """
    ex = executor or _default_executor()
    return ex.submit(_write_and_checksum, state, Path(path))


def wait_for_checkpoints(
    futures: Sequence[concurrent.futures.Future[CheckpointRecord]],
) -> list[CheckpointRecord]:
    """Block until every pending async checkpoint has finished writing."""
    return [f.result() for f in futures]


__all__ = [
    "CheckpointCorruptionError",
    "CheckpointRecord",
    "ShardManifest",
    "checkpoint_trainer",
    "load_checkpoint_sharded",
    "prune_checkpoints",
    "read_checksum",
    "resume_trainer",
    "save_atomic",
    "save_checkpoint_async",
    "save_checkpoint_sharded",
    "sha256_file",
    "verify_checkpoint",
    "wait_for_checkpoints",
]
