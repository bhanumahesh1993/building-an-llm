"""Data loading: streaming, sharded, distributed, and exactly resumable.

Chapters 6 (Building the Data Pipeline), 13 (The Language Modelling
Objective), and 19 (Distributed Training).

A pretraining loader has four jobs, and the third and fourth are the ones
that get skipped and then cost a week.

1. **Feed the GPU.** Slice ``seq_len + 1`` tokens out of a memory-mapped
   shard, split into inputs and shifted targets, stack into a batch.
2. **Shard across ranks.** With ``world_size`` processes, each rank must see
   a *disjoint* slice of the data. Two ranks reading the same sequences is
   not an error anything reports; it is a silent reduction in your effective
   dataset size and an equally silent increase in memorization.
3. **Resume exactly.** A run that dies at step 40,000 must restart at step
   40,001 on the sequence it had not yet seen. Restarting the loader from
   the top means the model sees the first 40,000 steps of data twice, which
   is a real and measurable regression.
4. **Be reproducible.** The same seed gives the same order, on the same
   number of ranks. Otherwise no ablation you run means anything.

The state that satisfies (3) is small: which shard, how far into it, and
which epoch. ``state_dict()`` returns exactly that, and the trainer stores it
in the checkpoint under ``loader_state``.

One design note on batching. A batch is drawn from a single shard; the few
leftover sequences at each shard boundary are dropped rather than carried
across. A shard holds tens of thousands of sequences, so the loss is
negligible, and in exchange the resume state stays two integers instead of a
serialized buffer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from llmbook.data.shard import ShardReader, list_shards


@dataclass
class DataLoaderConfig:
    """Everything the loaders need to know.

    Attributes:
        batch_size: Sequences per batch, per rank. The global batch is
            ``batch_size * world_size * grad_accum_steps``.
        seq_len: Context length. The loader reads ``seq_len + 1`` tokens and
            shifts, so ``x`` and ``y`` are both ``seq_len`` long.
        shuffle: Permute shard order and sequence order within a shard.
        seed: Base seed. Combined with the epoch number, so epoch 2 is a
            different order from epoch 1 but a reproducible one.
        rank: This process's index in ``[0, world_size)``.
        world_size: Number of data-parallel processes.
        num_workers: Kept for interface parity with ``torch.utils.data``.
            The memmap path does not need worker processes; the kernel's
            readahead is already doing the prefetching.
        drop_last: Drop the trailing partial batch of each shard.
        infinite: Loop forever, incrementing the epoch counter.
    """

    batch_size: int = 8
    seq_len: int = 128
    shuffle: bool = True
    seed: int = 1337
    rank: int = 0
    world_size: int = 1
    num_workers: int = 0
    drop_last: bool = True
    infinite: bool = True


@dataclass
class PackedSequence:
    """One training window plus the document each token came from."""

    tokens: np.ndarray
    doc_ids: np.ndarray

    def __len__(self) -> int:
        return int(self.tokens.size)


class SequencePacker:
    """Fill every ``seq_len`` window completely, from several documents.

    Padding short documents out to ``seq_len`` wastes compute in direct
    proportion to how short they are; on a corpus of 300-token web pages with
    a 2048-token context, padding throws away 85% of every forward pass.
    Packing concatenates documents until the window is full instead.

    That creates the bug Ch13 is about. Once two documents share a window,
    plain causal attention lets the tokens of the second document attend to
    the first. The model learns to condition on text that has nothing to do
    with what it is predicting, which shows up as a model that is oddly bad
    at starting things. ``doc_ids`` records the provenance of every position
    so ``document_boundary_mask`` can forbid the cross-document edges.

    Args:
        seq_len: Window length. Windows are emitted with ``seq_len + 1``
            tokens so the loader can shift for targets.
        eos_id: Appended after each document. Even with a boundary mask, the
            model needs a token that means "this is where a document ends"
            or it can never decide to stop generating.
        drop_remainder: Discard the trailing partial window on ``flush()``.
    """

    def __init__(
        self,
        seq_len: int,
        eos_id: int | None = None,
        drop_remainder: bool = True,
    ) -> None:
        self.seq_len = seq_len
        self.eos_id = eos_id
        self.drop_remainder = drop_remainder
        self._tokens: list[int] = []
        self._docs: list[int] = []
        self._next_doc = 0

    def add(self, tokens: Sequence[int] | np.ndarray) -> list[PackedSequence]:
        """Add one document, returning any windows it completed."""
        ids = [int(t) for t in np.asarray(tokens).ravel()]
        if self.eos_id is not None:
            ids.append(int(self.eos_id))
        doc = self._next_doc
        self._next_doc += 1
        self._tokens.extend(ids)
        self._docs.extend([doc] * len(ids))
        return self._drain()

    def _drain(self) -> list[PackedSequence]:
        out: list[PackedSequence] = []
        width = self.seq_len + 1
        while len(self._tokens) >= width:
            out.append(
                PackedSequence(
                    tokens=np.asarray(self._tokens[:width], dtype=np.int64),
                    doc_ids=np.asarray(self._docs[:width], dtype=np.int64),
                )
            )
            # Step by seq_len, not by width: consecutive windows overlap by
            # exactly one token so that no target is ever skipped.
            del self._tokens[: self.seq_len]
            del self._docs[: self.seq_len]
        return out

    def flush(self) -> list[PackedSequence]:
        """Emit whatever is left, padding the tail if allowed."""
        out = self._drain()
        width = self.seq_len + 1
        if self._tokens and not self.drop_remainder:
            pad = width - len(self._tokens)
            tokens = np.asarray(
                self._tokens + [self.eos_id or 0] * pad, dtype=np.int64
            )
            docs = np.asarray(self._docs + [-1] * pad, dtype=np.int64)
            out.append(PackedSequence(tokens=tokens, doc_ids=docs))
        self._tokens.clear()
        self._docs.clear()
        return out


def document_boundary_mask(
    doc_ids: Tensor | np.ndarray | Sequence[int],
    seq_len: int | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Additive attention mask that stops attention crossing documents.

    Returns 0 where a query may attend to a key and ``finfo.min`` where it
    may not. The rule is the intersection of two conditions: the key must be
    at or before the query (causality) and it must belong to the same packed
    document.

    The diagonal is always allowed, so no row is entirely masked and the
    softmax cannot produce NaN — the failure mode of hand-rolled masks that
    forget a token can always attend to itself.

    Args:
        doc_ids: ``(T,)`` or ``(B, T)`` document index per position, as
            produced by ``SequencePacker``.
        seq_len: Optional truncation, e.g. to drop the shifted last token.
        dtype: Mask dtype. Match the attention dtype.

    Returns:
        ``(B, 1, T, T)`` additive mask, broadcastable over heads.
    """
    ids = torch.as_tensor(np.asarray(doc_ids), dtype=torch.long)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if seq_len is not None:
        ids = ids[:, :seq_len]
    b, t = ids.shape
    same_doc = ids[:, :, None] == ids[:, None, :]
    causal = torch.ones(t, t, dtype=torch.bool).tril()
    allowed = same_doc & causal
    mask = torch.zeros(b, 1, t, t, dtype=dtype)
    return mask.masked_fill(~allowed.unsqueeze(1), torch.finfo(dtype).min)


def collate_packed(
    samples: Iterable[Sequence[int] | np.ndarray | PackedSequence],
    seq_len: int,
) -> tuple[Tensor, Tensor]:
    """Stack packed windows into an ``(x, y)`` batch.

    Each sample must hold at least ``seq_len + 1`` tokens; longer samples are
    truncated. ``y`` is ``x`` shifted by one, which is the entire language
    modelling objective expressed as an array operation (Ch13).

    Args:
        samples: Token windows.
        seq_len: Context length.

    Returns:
        ``(x, y)``, both ``(B, seq_len)`` int64 tensors.
    """
    rows: list[np.ndarray] = []
    for s in samples:
        arr = s.tokens if isinstance(s, PackedSequence) else np.asarray(s)
        arr = np.asarray(arr).ravel()
        if arr.size < seq_len + 1:
            raise ValueError(
                f"sample has {arr.size} tokens, need at least {seq_len + 1}"
            )
        rows.append(arr[: seq_len + 1].astype(np.int64, copy=False))
    if not rows:
        raise ValueError("collate_packed got no samples")
    batch = torch.from_numpy(np.stack(rows))
    return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


class _BaseSequenceLoader(ABC):
    """Shared batching, sharding, shuffling, and resume logic."""

    def __init__(self, cfg: DataLoaderConfig) -> None:
        if cfg.world_size < 1 or not 0 <= cfg.rank < cfg.world_size:
            raise ValueError(f"bad rank/world_size: {cfg.rank}/{cfg.world_size}")
        self.cfg = cfg
        self.epoch = 0
        self.shard_pos = 0
        self.seq_pos = 0
        self.position = 0

    # -------------------------------------------------------- to implement

    @abstractmethod
    def _num_shards(self) -> int:
        """How many shards this loader draws from."""

    @abstractmethod
    def _shard_tokens(self, index: int) -> np.ndarray:
        """The flat token array of shard ``index``."""

    # ------------------------------------------------------------ ordering

    def _shard_order(self) -> list[int]:
        order = list(range(self._num_shards()))
        if self.cfg.shuffle:
            rng = np.random.default_rng(self.cfg.seed + self.epoch)
            rng.shuffle(order)
        return order

    def _sequence_order(self, shard_index: int, n_seq: int) -> np.ndarray:
        idx = np.arange(n_seq, dtype=np.int64)
        if self.cfg.shuffle:
            # Seed per (epoch, shard) so a resumed run reproduces the same
            # order inside the shard it stopped in.
            rng = np.random.default_rng(
                self.cfg.seed + 1_000_003 * self.epoch + shard_index
            )
            rng.shuffle(idx)
        # The disjoint stride. Rank r takes every world_size-th sequence.
        return idx[self.cfg.rank :: self.cfg.world_size]

    # ------------------------------------------------------------ iteration

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        cfg = self.cfg
        width = cfg.seq_len + 1
        while True:
            emitted = 0
            order = self._shard_order()
            while self.shard_pos < len(order):
                shard_index = order[self.shard_pos]
                tokens = self._shard_tokens(shard_index)
                n_seq = max((int(tokens.size) - 1) // cfg.seq_len, 0)
                starts = self._sequence_order(shard_index, n_seq)
                while self.seq_pos < len(starts):
                    take = starts[self.seq_pos : self.seq_pos + cfg.batch_size]
                    if len(take) < cfg.batch_size and cfg.drop_last:
                        break
                    rows = [
                        np.asarray(
                            tokens[int(s) * cfg.seq_len : int(s) * cfg.seq_len + width]
                        ).astype(np.int64, copy=False)
                        for s in take
                    ]
                    self.seq_pos += len(take)
                    self.position += len(take)
                    emitted += 1
                    batch = torch.from_numpy(np.stack(rows))
                    yield batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
                self.shard_pos += 1
                self.seq_pos = 0
            self.epoch += 1
            self.shard_pos = 0
            self.seq_pos = 0
            if not cfg.infinite:
                return
            if emitted == 0:
                # An infinite loader whose shards are all too small for one
                # batch would spin forever emitting nothing. Say so instead:
                # in practice it means seq_len or batch_size is too large for
                # the corpus, and a silent hang is the worst way to find out.
                raise RuntimeError(
                    f"no batches produced in a full epoch: batch_size="
                    f"{cfg.batch_size} x seq_len={cfg.seq_len} does not fit "
                    f"in any shard for rank {cfg.rank}/{cfg.world_size}"
                )

    # ---------------------------------------------------------------- state

    def state_dict(self) -> dict[str, Any]:
        """Everything needed to resume mid-epoch."""
        return {
            "epoch": self.epoch,
            "shard_pos": self.shard_pos,
            "seq_pos": self.seq_pos,
            "position": self.position,
            "seed": self.cfg.seed,
            "rank": self.cfg.rank,
            "world_size": self.cfg.world_size,
            "batch_size": self.cfg.batch_size,
            "seq_len": self.cfg.seq_len,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore position. Iterating again continues from there.

        The world size is checked because resuming a 64-GPU run on 8 GPUs
        with the same loader state silently changes which data each rank
        sees, and the run looks fine while training on the wrong subset.
        """
        if state.get("world_size", self.cfg.world_size) != self.cfg.world_size:
            raise ValueError(
                f"checkpoint was written with world_size="
                f"{state['world_size']}, this run has {self.cfg.world_size}"
            )
        if state.get("seq_len", self.cfg.seq_len) != self.cfg.seq_len:
            raise ValueError("cannot resume with a different seq_len")
        self.epoch = int(state.get("epoch", 0))
        self.shard_pos = int(state.get("shard_pos", 0))
        self.seq_pos = int(state.get("seq_pos", 0))
        self.position = int(state.get("position", 0))

    def reset(self) -> None:
        """Rewind to the start of epoch 0."""
        self.epoch = 0
        self.shard_pos = 0
        self.seq_pos = 0
        self.position = 0


class StreamingShardLoader(_BaseSequenceLoader):
    """Iterate batches over memory-mapped shards, one shard at a time.

    Readers are cached, so a shard is mapped once and then reused across
    epochs. The memmap itself costs nothing until pages are touched.
    """

    def __init__(
        self,
        shards: Sequence[str | Path] | str | Path,
        cfg: DataLoaderConfig | None = None,
    ) -> None:
        super().__init__(cfg or DataLoaderConfig())
        if isinstance(shards, (str, Path)) and Path(shards).is_dir():
            paths = list_shards(shards)
        elif isinstance(shards, (str, Path)):
            paths = [Path(shards)]
        else:
            paths = [Path(p) for p in shards]
        if not paths:
            raise ValueError("StreamingShardLoader got no shards")
        self.shards = paths
        self._readers: dict[int, ShardReader] = {}

    def _num_shards(self) -> int:
        return len(self.shards)

    def _shard_tokens(self, index: int) -> np.ndarray:
        reader = self._readers.get(index)
        if reader is None:
            reader = ShardReader(self.shards[index])
            self._readers[index] = reader
        return reader.tokens

    @property
    def n_tokens(self) -> int:
        return sum(ShardReader(p).n_tokens for p in self.shards)

    def __repr__(self) -> str:
        return (
            f"StreamingShardLoader(shards={len(self.shards)}, "
            f"batch_size={self.cfg.batch_size}, seq_len={self.cfg.seq_len}, "
            f"rank={self.cfg.rank}/{self.cfg.world_size})"
        )


class TokenBufferLoader(_BaseSequenceLoader):
    """The same loader over an in-memory token array.

    Used by tests and by the book's small examples. It behaves as a corpus of
    exactly one shard, which means the state dict contract and the resume
    behaviour are identical to the streaming loader and a test that passes
    here means something.
    """

    def __init__(
        self,
        tokens: np.ndarray | Tensor | Sequence[int],
        cfg: DataLoaderConfig | None = None,
    ) -> None:
        super().__init__(cfg or DataLoaderConfig())
        if isinstance(tokens, Tensor):
            arr = tokens.detach().cpu().numpy()
        else:
            arr = np.asarray(tokens)
        self.tokens = arr.ravel()
        if self.tokens.size < self.cfg.seq_len + 1:
            raise ValueError(
                f"need at least seq_len+1={self.cfg.seq_len + 1} tokens, "
                f"got {self.tokens.size}"
            )

    def _num_shards(self) -> int:
        return 1

    def _shard_tokens(self, index: int) -> np.ndarray:
        return self.tokens

    @property
    def n_tokens(self) -> int:
        return int(self.tokens.size)

    def __repr__(self) -> str:
        return (
            f"TokenBufferLoader(n_tokens={self.tokens.size}, "
            f"batch_size={self.cfg.batch_size}, seq_len={self.cfg.seq_len})"
        )


@dataclass
class ShardDataset:
    """Map-style view: sequence ``i`` is the ``i``-th non-overlapping window.

    Provided for ``torch.utils.data.DataLoader`` interop and for tests that
    want random access. Training uses ``StreamingShardLoader`` instead,
    because random access across a 200 GB corpus defeats readahead and turns
    a sequential read into a seek storm.
    """

    shards: Sequence[str | Path]
    seq_len: int = 128
    _readers: list[ShardReader] = field(default_factory=list, repr=False)
    _cumulative: list[int] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._readers = [ShardReader(p) for p in self.shards]
        total = 0
        self._cumulative = []
        for r in self._readers:
            total += max((r.n_tokens - 1) // self.seq_len, 0)
            self._cumulative.append(total)

    def __len__(self) -> int:
        return self._cumulative[-1] if self._cumulative else 0

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        shard_idx = int(np.searchsorted(self._cumulative, i, side="right"))
        prev = self._cumulative[shard_idx - 1] if shard_idx else 0
        local = i - prev
        start = local * self.seq_len
        window = np.asarray(
            self._readers[shard_idx].tokens[start : start + self.seq_len + 1]
        ).astype(np.int64, copy=False)
        t = torch.from_numpy(window)
        return t[:-1].contiguous(), t[1:].contiguous()


def build_loader(
    shards_or_tokens: Sequence[str | Path] | str | Path | np.ndarray | Tensor,
    cfg: DataLoaderConfig | None = None,
) -> _BaseSequenceLoader:
    """Pick the right loader for what you have.

    Arrays and tensors get a ``TokenBufferLoader``; paths and directories get
    a ``StreamingShardLoader``.
    """
    cfg = cfg or DataLoaderConfig()
    if isinstance(shards_or_tokens, (np.ndarray, Tensor)):
        return TokenBufferLoader(shards_or_tokens, cfg)
    if isinstance(shards_or_tokens, (str, Path)):
        return StreamingShardLoader(shards_or_tokens, cfg)
    items = list(shards_or_tokens)
    if items and isinstance(items[0], (int, np.integer)):
        return TokenBufferLoader(np.asarray(items), cfg)
    return StreamingShardLoader(items, cfg)  # type: ignore[arg-type]
