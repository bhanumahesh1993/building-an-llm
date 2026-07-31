"""Moving the weights: full checkpoint, delta, and the bitwise assertion.

Chapter 32 (Reinforcement Learning at Scale), problem three.

After every policy update, every rollout worker needs the new parameters. For
a model of any size this is one of the largest data movements in the system
and it is pure overhead: no tokens are generated and no gradients are computed
while it happens.

Four transports, in increasing order of engineering effort, are described in
the chapter. Three of them are here — ``FileTransport`` is the full checkpoint
through disk and also the pass-through path that lets the serving side run in
an entirely separate environment, ``InMemoryTransport`` is the in-process
handoff, and ``DeltaSync`` transmits only what changed. The fourth, RDMA, is a
transport implementation rather than a different design; write it against the
same ``WeightTransport`` protocol.

**The correctness requirement is absolute, and it is bitwise.** ``torch.equal``
rather than ``torch.allclose``. A weight sync that is *nearly* right is a
policy-version bug wearing a disguise, and it will show up later as the
engine-mismatch problem with no way to distinguish it from ordinary kernel
variance.

**Why the delta path here is not arithmetic.** The obvious delta encoding is
``d = new - old`` on the wire and ``new' = old + d`` on the far side. It is
also not bitwise-exact: floating-point addition is not exactly invertible, so
``old + (new - old)`` differs from ``new`` in the last bits. Measured on this
machine over 200,000 random float32 values, roughly 36% of elements come back
different, and the same fraction holds in bfloat16 and float16.

What makes the bug survive review is the case where it *does* work. Take a
tensor and add a uniform small constant to it, which is what a smoke test
looks like, and every float32 element round-trips exactly — zero mismatches.
The first version of this module did arithmetic deltas, passed exactly that
smoke test, passed ``allclose`` on real weights, and failed
``tests/test_weight_sync.py`` on the bitwise assertion. Two exact encodings are
offered instead: send whole tensors whose content hash changed, or send the
XOR of the byte patterns, which is invertible by construction. slime's
quantized deltas are the frontier variant and they are *not* bitwise-exact by
design; if you adopt one, you have accepted a numerically different rollout
policy and you owe the mismatch measurement in ``mismatch.py`` to go with it.

Sources:
    slime — github.com/THUDM/slime (accessed July 2026). Delta weight sync for
    training/inference disaggregation, and pass-through serving in an
    independent environment.
    verl (HybridFlow) — github.com/verl-project/verl (accessed July 2026). The
    colocated HybridEngine in-process handoff.
    Tianyuan Wu et al., "Weave: Efficient Co-Scheduling for Disaggregated RL
    Post-Training" — USENIX OSDI '26. Co-scheduling across the disaggregated
    boundary this transport crosses.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

StateDict = Mapping[str, Tensor]


def assert_synced(
    trainer_sd: dict[str, Tensor], rollout_sd: dict[str, Tensor]
) -> None:
    """Post-sync rollout weights must be bitwise equal."""
    assert trainer_sd.keys() == rollout_sd.keys()
    for name, ref in trainer_sd.items():
        got = rollout_sd[name].to(ref.device, ref.dtype)
        if not torch.equal(ref, got):  # bitwise, not allclose
            raise RuntimeError(f"weight desync at {name}")


@dataclass
class SyncStats:
    """What one synchronization cost, per worker.

    ``blocked_s`` is separated from ``elapsed_s`` on purpose. Chapter 32's
    exercise asks for bytes moved and rollout-fleet blocked time reported
    separately, because a transport that moves more bytes while the fleet
    keeps generating can beat one that moves fewer while it waits.
    """

    tensors_total: int = 0
    tensors_moved: int = 0
    bytes_moved: int = 0
    elapsed_s: float = 0.0
    blocked_s: float = 0.0
    transport: str = ""
    mode: str = ""

    @property
    def skipped_fraction(self) -> float:
        if not self.tensors_total:
            return 0.0
        return 1.0 - self.tensors_moved / self.tensors_total


@runtime_checkable
class WeightTransport(Protocol):
    """Somewhere to put bytes so the other side can pick them up."""

    name: str

    def put(self, key: str, tensor: Tensor) -> int:
        """Store one tensor; return the bytes written."""
        ...

    def get(self, key: str) -> Tensor:
        """Retrieve one tensor, dtype and shape preserved."""
        ...

    def keys(self) -> list[str]:
        ...

    def clear(self) -> None:
        ...


class InMemoryTransport:
    """The colocated path: trainer and engine share an address space.

    This is the fastest transport available and the main reason colocated
    setups stay competitive on wall clock despite the tail. Tensors are
    cloned rather than aliased, because handing the engine a live view of the
    trainer's parameters means the next optimizer step mutates the policy the
    engine is sampling from, mid-batch, which is a policy-version lie of the
    worst kind: it has no discrete moment you can point at.
    """

    name = "memory"

    def __init__(self) -> None:
        self._store: dict[str, Tensor] = {}

    def put(self, key: str, tensor: Tensor) -> int:
        self._store[key] = tensor.detach().clone()
        return tensor.numel() * tensor.element_size()

    def get(self, key: str) -> Tensor:
        return self._store[key]

    def keys(self) -> list[str]:
        return sorted(self._store)

    def clear(self) -> None:
        self._store.clear()


class FileTransport:
    """Full checkpoint through a filesystem, one file per tensor.

    Simple, debuggable, and it works across process and environment
    boundaries, which is what makes slime's pass-through design possible: the
    serving side can run under a different CUDA version, a different framework
    build, or a different vendor's accelerators, and the only contract between
    the two halves is a directory. That flexibility is a capacity strategy,
    not an operational nicety.

    One file per tensor rather than one file per checkpoint, so a partially
    written sync is detectable (the manifest lists tensors that are not there)
    rather than silently truncated.
    """

    name = "file"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # Parameter names contain dots and may contain slashes in exotic
        # models; hash them so the transport never has to reason about the
        # host filesystem's naming rules.
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.root / f"{digest}.pt"

    def put(self, key: str, tensor: Tensor) -> int:
        path = self._path(key)
        tmp = path.with_suffix(".pt.partial")
        torch.save({"key": key, "tensor": tensor.detach().cpu()}, tmp)
        tmp.replace(path)  # atomic within a filesystem: no half-read tensors
        return tensor.numel() * tensor.element_size()

    def get(self, key: str) -> Tensor:
        path = self._path(key)
        if not path.exists():
            raise KeyError(f"{key} was never written to {self.root}")
        blob = torch.load(path, map_location="cpu", weights_only=False)
        return blob["tensor"]

    def keys(self) -> list[str]:
        out = []
        for path in sorted(self.root.glob("*.pt")):
            blob = torch.load(path, map_location="cpu", weights_only=False)
            out.append(blob["key"])
        return sorted(out)

    def clear(self) -> None:
        for path in self.root.glob("*.pt"):
            path.unlink()


def tensor_digest(tensor: Tensor) -> str:
    """Content hash of a tensor's exact bytes, dtype and shape included.

    Hashing the bytes rather than the values is what makes the delta path
    exact: two tensors with the same digest are bitwise identical, so skipping
    one cannot introduce the near-miss that ``assert_synced`` exists to catch.
    """
    h = hashlib.sha256()
    h.update(str(tensor.dtype).encode("utf-8"))
    h.update(str(tuple(tensor.shape)).encode("utf-8"))
    h.update(_flat_bytes(tensor).numpy().tobytes())
    return h.hexdigest()


def _flat_bytes(tensor: Tensor) -> Tensor:
    """A flat uint8 view of a tensor's storage. (numel * itemsize,)"""
    return tensor.detach().cpu().contiguous().flatten().view(torch.uint8)


def _from_bytes(raw: Tensor, like: Tensor) -> Tensor:
    """Rebuild a tensor of ``like``'s dtype and shape from flat bytes."""
    return raw.view(like.dtype).reshape(like.shape).clone()


class FullCheckpointSync:
    """Move every parameter, every time. The baseline everything is measured against.

    Slow and completely predictable, which is the right default until you have
    measured that it is the problem. Chapter 32's exercise four asks you to
    compare this against the delta path on bytes moved and blocked time, and
    to verify bitwise equality after both — which is why both classes here
    return ``SyncStats`` in the same shape.
    """

    mode = "full"

    def __init__(self, transport: WeightTransport) -> None:
        self.transport = transport

    def push(self, trainer_sd: StateDict) -> SyncStats:
        started = time.perf_counter()
        moved = 0
        for name, tensor in trainer_sd.items():
            moved += self.transport.put(name, tensor)
        return SyncStats(
            tensors_total=len(trainer_sd),
            tensors_moved=len(trainer_sd),
            bytes_moved=moved,
            elapsed_s=time.perf_counter() - started,
            transport=self.transport.name,
            mode=self.mode,
        )

    def pull(self, rollout_sd: StateDict | None = None) -> dict[str, Tensor]:
        """Materialize the pushed state. ``rollout_sd`` is ignored for a full sync."""
        # `keys()` here is the transport protocol's method, not a mapping's.
        keys = self.transport.keys()
        return {key: self.transport.get(key) for key in keys}


class DeltaSync:
    """Transmit only what changed, exactly.

    Two exact encodings, selected by ``encoding``:

    ``"changed"`` (default) hashes every tensor and sends only those whose
    bytes differ from what the far side already holds. For full-parameter RL
    that is still every tensor after an optimizer step, and it is a large win
    for LoRA-style or partially-frozen RL, where an update touches a small
    fraction of the model — which is precisely the case Chapter 32 names.

    ``"xor"`` sends the byte-wise XOR of old and new. It is invertible by
    construction, so the reconstruction is bitwise-exact, and the payload is
    mostly zeros for parameters that barely moved, which any general-purpose
    compressor on the wire will collapse. It costs one pass over the old state
    on both sides.

    Neither encoding is lossy. If you want slime's quantized deltas, subclass
    and say so out loud in your run report, because you have changed the
    rollout policy, not just the transport.
    """

    mode = "delta"

    def __init__(
        self,
        transport: WeightTransport,
        *,
        encoding: str = "changed",
    ) -> None:
        if encoding not in ("changed", "xor"):
            raise ValueError(f"encoding must be 'changed' or 'xor', got {encoding!r}")
        self.transport = transport
        self.encoding = encoding
        self.manifest: dict[str, str] = {}

    def push(self, trainer_sd: StateDict, base_sd: StateDict | None = None) -> SyncStats:
        """Send the difference against ``base_sd`` (the far side's current state)."""
        started = time.perf_counter()
        moved_bytes = 0
        moved_tensors = 0
        manifest: dict[str, str] = {}
        for name, tensor in trainer_sd.items():
            digest = tensor_digest(tensor)
            manifest[name] = digest
            base = None if base_sd is None else base_sd.get(name)
            if base is not None and tensor_digest(base) == digest:
                continue  # unchanged: nothing to send, and provably so
            payload = tensor
            if self.encoding == "xor" and base is not None:
                payload = _xor_bytes(tensor, base)
            moved_bytes += self.transport.put(name, payload)
            moved_tensors += 1
        self.manifest = manifest
        return SyncStats(
            tensors_total=len(trainer_sd),
            tensors_moved=moved_tensors,
            bytes_moved=moved_bytes,
            elapsed_s=time.perf_counter() - started,
            transport=self.transport.name,
            mode=f"{self.mode}:{self.encoding}",
        )

    def pull(self, rollout_sd: StateDict) -> dict[str, Tensor]:
        """Apply the delta to the rollout side's current state.

        Args:
            rollout_sd: What the rollout worker holds right now. Tensors not
                present in the transport are kept as they are, which is the
                whole point of the delta path.

        Returns:
            The reconstructed state dict, bitwise equal to the trainer's.
        """
        sent = set(self.transport.keys())
        out: dict[str, Tensor] = {}
        for name, current in rollout_sd.items():
            if name not in sent:
                out[name] = current.detach().clone()
                continue
            payload = self.transport.get(name)
            if self.encoding == "xor":
                out[name] = _xor_bytes(payload, current)
            else:
                out[name] = payload.detach().clone()
        # A parameter the far side has never seen (a newly added head, say)
        # arrives whole, so it must be picked up even though it is absent from
        # rollout_sd. Dropping it silently is how a fine-tuned model gets
        # served with a randomly initialized output layer.
        for name in sent - set(rollout_sd):
            out[name] = self.transport.get(name).detach().clone()
        return out

    def verify(self, trainer_sd: StateDict, rebuilt: StateDict) -> None:
        """Bitwise check plus a manifest check, which catches a missing key."""
        assert_synced(dict(trainer_sd), dict(rebuilt))
        for name, digest in self.manifest.items():
            if tensor_digest(rebuilt[name]) != digest:  # pragma: no cover
                raise RuntimeError(f"delta manifest mismatch at {name}")


def _xor_bytes(a: Tensor, b: Tensor) -> Tensor:
    """Byte-wise XOR of two same-shaped tensors, returned in ``a``'s dtype."""
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(
            f"cannot XOR {tuple(a.shape)}/{a.dtype} against "
            f"{tuple(b.shape)}/{b.dtype}"
        )
    raw = _flat_bytes(a) ^ _flat_bytes(b)  # (numel * itemsize,)
    return _from_bytes(raw, a)


@dataclass
class SyncCoordinator:
    """Sync a fleet one worker at a time, keeping the batch honest.

    Atomicity is per worker, not per fleet: a worker that serves half a batch
    from old weights and half from new is the failure. Taking one worker out
    of rotation at a time keeps the fleet serving throughout, and every
    trajectory carries the version of the worker that produced it, which is
    what the staleness accounting in ``async_loop.py`` reads.
    """

    workers: list[object] = field(default_factory=list)
    version: int = 0
    history: list[SyncStats] = field(default_factory=list)

    def sync_all(
        self,
        trainer_sd: StateDict,
        syncer: FullCheckpointSync | DeltaSync,
        base_sd: StateDict | None = None,
    ) -> SyncStats:
        started = time.perf_counter()
        if isinstance(syncer, DeltaSync):
            stats = syncer.push(trainer_sd, base_sd)
        else:
            stats = syncer.push(trainer_sd)
        self.version += 1
        for worker in self.workers:
            sync = getattr(worker, "sync", None)
            if sync is not None:
                sync(trainer_sd, self.version)
        stats.blocked_s = time.perf_counter() - started
        self.history.append(stats)
        return stats

    def write_report(self, path: str | Path) -> Path:
        """Dump the sync history, so a sweep of the interval is readable later."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([_stats_row(s) for s in self.history], indent=2),
            encoding="utf-8",
        )
        return out


def _stats_row(stats: SyncStats) -> dict[str, object]:
    return {
        "mode": stats.mode,
        "transport": stats.transport,
        "tensors_total": stats.tensors_total,
        "tensors_moved": stats.tensors_moved,
        "bytes_moved": stats.bytes_moved,
        "elapsed_s": round(stats.elapsed_s, 6),
        "blocked_s": round(stats.blocked_s, 6),
        "skipped_fraction": round(stats.skipped_fraction, 4),
    }


def state_dict_bytes(state: Iterable[Tensor]) -> int:
    """Total bytes of a parameter set, for sizing a sync budget."""
    return sum(t.numel() * t.element_size() for t in state)


def check_bitwise(cfg: Mapping[str, object]) -> int:
    """CLI adapter for ``run_rl_scale.py --check-sync``. 0 when every path agrees.

    The implementation lives in ``llmbook.rl.entry``, imported inside the
    function because that module imports this one; a module-level import here
    would be a cycle. This is the only reason the indirection exists.
    """
    from llmbook.rl.entry import check_bitwise as _impl

    return _impl(cfg)
