"""Key/value caches, dense and paged.

Chapter 35 (KV Caching and Attention at Inference).

Two implementations with the same interface:

``KVCache``
    One contiguous ``(B, H, T_max, D)`` tensor per layer. Simple, fast, and
    wasteful — every sequence in the batch reserves ``T_max`` slots whether it
    uses them or not.

``PagedKVCache``
    Fixed-size blocks drawn from a shared pool, addressed through a per-
    sequence block table (Kwon et al., arXiv:2309.06180). Internal
    fragmentation drops to at most one block per sequence, and sequences can
    share blocks for a common prefix.

The correctness contract, checked by ``tests/test_kv_cache.py``: incremental
decoding through either cache must produce the same logits as recomputing the
whole prefix without a cache.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class CacheStats:
    """What the serving layer needs to make admission decisions."""

    n_blocks_total: int
    n_blocks_free: int
    block_size: int
    n_sequences: int

    @property
    def utilization(self) -> float:
        if self.n_blocks_total == 0:
            return 0.0
        used = self.n_blocks_total - self.n_blocks_free
        return used / self.n_blocks_total


class KVCache:
    """Contiguous per-layer cache.

    Args:
        n_layer: Number of transformer layers.
        max_batch: Batch dimension to preallocate.
        max_seq_len: Sequence dimension to preallocate.
        n_kv_head: Number of key/value heads (after GQA reduction).
        head_dim: Per-head width.
        dtype: Storage dtype. bf16 halves the footprint against fp32.
        device: Where to allocate.
    """

    def __init__(
        self,
        n_layer: int,
        max_batch: int,
        max_seq_len: int,
        n_kv_head: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_layer = n_layer
        self.max_batch = max_batch
        self.max_seq_len = max_seq_len
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        shape = (max_batch, n_kv_head, max_seq_len, head_dim)
        self.k = [
            torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(n_layer)
        ]
        self.v = [
            torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(n_layer)
        ]
        self._seq_len = 0

    # ------------------------------------------------------------- interface

    @property
    def seq_len(self) -> int:
        """Tokens currently cached."""
        return self._seq_len

    def update(
        self, layer_idx: int, k: Tensor, v: Tensor, start_pos: int
    ) -> tuple[Tensor, Tensor]:
        """Write ``k``/``v`` at ``start_pos`` and return the full prefix.

        Args:
            layer_idx: Which layer's cache to write.
            k: ``(B, H_kv, T_new, D)``.
            v: ``(B, H_kv, T_new, D)``.
            start_pos: Absolute position of the first new token.

        Returns:
            ``(k_all, v_all)`` covering positions ``[0, start_pos + T_new)``.
        """
        b, h, t, d = k.shape
        end = start_pos + t
        if end > self.max_seq_len:
            raise ValueError(
                f"cache overflow: need {end} positions, have {self.max_seq_len}"
            )
        if b > self.max_batch:
            raise ValueError(f"batch {b} exceeds cache capacity {self.max_batch}")
        self.k[layer_idx][:b, :, start_pos:end] = k.to(self.dtype)
        self.v[layer_idx][:b, :, start_pos:end] = v.to(self.dtype)
        # Only the last layer's write advances the logical length, so that a
        # partially-completed forward pass never reports a bogus prefix.
        if layer_idx == self.n_layer - 1:
            self._seq_len = max(self._seq_len, end)
        return (
            self.k[layer_idx][:b, :, :end].to(k.dtype),
            self.v[layer_idx][:b, :, :end].to(v.dtype),
        )

    def reset(self) -> None:
        self._seq_len = 0
        for t in self.k:
            t.zero_()
        for t in self.v:
            t.zero_()

    def trim(self, length: int) -> None:
        """Drop everything past ``length`` (used when a draft is rejected)."""
        self._seq_len = min(self._seq_len, max(length, 0))

    def nbytes(self) -> int:
        per = self.k[0].numel() * self.k[0].element_size()
        return 2 * self.n_layer * per

    def stats(self) -> CacheStats:
        return CacheStats(
            n_blocks_total=self.max_seq_len,
            n_blocks_free=self.max_seq_len - self._seq_len,
            block_size=1,
            n_sequences=self.max_batch,
        )

    def __repr__(self) -> str:
        return (
            f"KVCache(layers={self.n_layer}, batch={self.max_batch}, "
            f"seq={self._seq_len}/{self.max_seq_len}, "
            f"{self.nbytes() / 2**20:.1f} MiB)"
        )


class BlockAllocator:
    """Free-list allocator over a fixed pool of KV blocks."""

    def __init__(self, n_blocks: int) -> None:
        self.n_blocks = n_blocks
        self._free: list[int] = list(range(n_blocks))
        self._refcount: dict[int, int] = {}

    @property
    def n_free(self) -> int:
        return len(self._free)

    def allocate(self, n: int = 1) -> list[int]:
        if n > len(self._free):
            raise MemoryError(f"out of KV blocks: want {n}, have {len(self._free)}")
        out = [self._free.pop() for _ in range(n)]
        for b in out:
            self._refcount[b] = 1
        return out

    def share(self, block: int) -> int:
        """Increment a block's refcount (prefix caching)."""
        self._refcount[block] = self._refcount.get(block, 0) + 1
        return block

    def free(self, blocks: list[int]) -> None:
        for b in blocks:
            rc = self._refcount.get(b, 0) - 1
            if rc <= 0:
                self._refcount.pop(b, None)
                self._free.append(b)
            else:
                self._refcount[b] = rc


class PagedKVCache:
    """Block-paged KV cache with a per-sequence block table.

    The pool is one tensor per layer of shape
    ``(n_blocks, block_size, n_kv_head, head_dim)``. A sequence owns a list of
    block ids; logical position ``p`` lives in block ``table[p // block_size]``
    at offset ``p % block_size``.
    """

    def __init__(
        self,
        n_layer: int,
        n_blocks: int,
        block_size: int,
        n_kv_head: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.n_layer = n_layer
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        shape = (n_blocks, block_size, n_kv_head, head_dim)
        self.k_pool = [
            torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(n_layer)
        ]
        self.v_pool = [
            torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(n_layer)
        ]
        self.allocator = BlockAllocator(n_blocks)
        self.block_tables: dict[int, list[int]] = {}
        self.lengths: dict[int, int] = {}
        # Prefix cache: chained block hash -> physical block, plus the tokens
        # that block actually holds so a hit can be verified before it is used.
        self.prefix_index: dict[int, int] = {}
        self.block_tokens: dict[int, tuple[int, ...]] = {}

    # ------------------------------------------------------ sequence control

    def add_sequence(self, seq_id: int, n_tokens: int = 0) -> None:
        if seq_id in self.block_tables:
            raise KeyError(f"sequence {seq_id} already present")
        self.block_tables[seq_id] = []
        self.lengths[seq_id] = 0
        if n_tokens:
            self._reserve(seq_id, n_tokens)

    def free_sequence(self, seq_id: int) -> None:
        blocks = self.block_tables.pop(seq_id, [])
        self.lengths.pop(seq_id, None)
        self.allocator.free(blocks)
        # A block that went back to the free list must leave the prefix index
        # with it, or the next prompt that hashes to it adopts a page the
        # allocator has already handed to somebody else.
        for block in blocks:
            if block in self.allocator._free:
                self.block_tokens.pop(block, None)
        stale = [k for k, v in self.prefix_index.items() if v not in self.block_tokens]
        for key in stale:
            del self.prefix_index[key]

    def fork_sequence(self, src_id: int, dst_id: int) -> None:
        """Share ``src``'s blocks with a new sequence (prefix caching).

        Copy-on-write is not implemented: the fork is read-only up to the
        source's current length, and the first ``append`` for ``dst`` gets a
        fresh block. Full CoW is left as an exercise in Ch35.
        """
        src_blocks = self.block_tables[src_id]
        self.block_tables[dst_id] = [self.allocator.share(b) for b in src_blocks]
        self.lengths[dst_id] = self.lengths[src_id]

    def match_prefix(self, ids: list[int]) -> tuple[list[int], int]:
        """Return shared physical blocks and the token count they cover.

        Prefix caching, the mechanism behind multi-turn TTFT (SGLang,
        arXiv:2312.07104). A conversation's second turn re-sends the whole
        first turn, so hashing each full block of the prompt against blocks
        already in the pool lets the shared prefix be adopted by reference
        instead of prefilled again. Without it, prefill cost grows
        quadratically in the number of turns.

        Two details are load-bearing. The hash chains the previous block's
        key, so two prompts that share a block in the middle but not the
        beginning do not match. And the stored token ids are *verified*
        against the chunk rather than trusted: a hash collision here does not
        produce a slow path, it produces another conversation's text in this
        user's answer, which is a data leak rather than a cache miss.

        Returns:
            ``(blocks, n_tokens)`` where ``blocks`` are already reference-
            counted for the caller and ``n_tokens`` is what they cover.
        """
        blocks, prev, n = [], 0, 0
        for start in range(0, len(ids) - self.block_size + 1, self.block_size):
            chunk = tuple(ids[start : start + self.block_size])
            key = hash((prev, chunk))
            hit = self.prefix_index.get(key)
            if hit is None or self.block_tokens.get(hit) != chunk:
                break                                 # verify, not trust
            blocks.append(self.allocator.share(hit))
            prev, n = key, n + self.block_size
        return blocks, n

    def register_prefix(self, seq_id: int, ids: list[int]) -> None:
        """Index a sequence's full blocks so later prompts can share them."""
        table = self.block_tables[seq_id]
        prev = 0
        for i in range(len(ids) // self.block_size):
            if i >= len(table):
                break
            chunk = tuple(ids[i * self.block_size : (i + 1) * self.block_size])
            key = hash((prev, chunk))
            self.prefix_index[key] = table[i]
            self.block_tokens[table[i]] = chunk
            prev = key

    def _reserve(self, seq_id: int, n_tokens: int) -> None:
        table = self.block_tables[seq_id]
        need = (n_tokens + self.block_size - 1) // self.block_size
        if need > len(table):
            table.extend(self.allocator.allocate(need - len(table)))

    def seq_len(self, seq_id: int) -> int:
        return self.lengths[seq_id]

    # --------------------------------------------------------------- kv path

    def append(
        self, layer_idx: int, seq_id: int, k: Tensor, v: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Append ``T`` tokens for one sequence and return its whole prefix.

        Args:
            layer_idx: Layer whose pool to touch.
            seq_id: Sequence id previously passed to ``add_sequence``.
            k: ``(1, H_kv, T, D)`` or ``(H_kv, T, D)``.
            v: Same shape as ``k``.

        Returns:
            ``(k_all, v_all)`` of shape ``(1, H_kv, L, D)`` where ``L`` is the
            sequence's new length.
        """
        if k.dim() == 3:
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)
        _, h, t, d = k.shape
        start = self.lengths[seq_id]
        self._reserve(seq_id, start + t)
        table = self.block_tables[seq_id]

        # Scatter token by token. A production kernel does this with a fused
        # gather/scatter; the loop is here because it is readable and the book
        # explains the fast version rather than hiding behind it.
        kk = k[0].transpose(0, 1).to(self.dtype)  # (T, H, D)
        vv = v[0].transpose(0, 1).to(self.dtype)
        for i in range(t):
            pos = start + i
            blk = table[pos // self.block_size]
            off = pos % self.block_size
            self.k_pool[layer_idx][blk, off] = kk[i]
            self.v_pool[layer_idx][blk, off] = vv[i]

        if layer_idx == self.n_layer - 1:
            self.lengths[seq_id] = start + t
        total = start + t
        k_all, v_all = self.gather(layer_idx, seq_id, total)
        return k_all.to(k.dtype), v_all.to(v.dtype)

    def gather(
        self, layer_idx: int, seq_id: int, length: int | None = None
    ) -> tuple[Tensor, Tensor]:
        """Materialize a sequence's contiguous ``(1, H, L, D)`` K and V."""
        length = self.lengths[seq_id] if length is None else length
        table = self.block_tables[seq_id]
        n_blocks = (length + self.block_size - 1) // self.block_size
        if n_blocks == 0:
            empty = torch.zeros(
                (1, self.n_kv_head, 0, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            return empty, empty.clone()
        idx = torch.tensor(table[:n_blocks], device=self.device, dtype=torch.long)
        k = self.k_pool[layer_idx][idx].reshape(-1, self.n_kv_head, self.head_dim)
        v = self.v_pool[layer_idx][idx].reshape(-1, self.n_kv_head, self.head_dim)
        k = k[:length].transpose(0, 1).unsqueeze(0)
        v = v[:length].transpose(0, 1).unsqueeze(0)
        return k, v

    def nbytes(self) -> int:
        per = self.k_pool[0].numel() * self.k_pool[0].element_size()
        return 2 * self.n_layer * per

    def stats(self) -> CacheStats:
        return CacheStats(
            n_blocks_total=self.n_blocks,
            n_blocks_free=self.allocator.n_free,
            block_size=self.block_size,
            n_sequences=len(self.block_tables),
        )

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"PagedKVCache(layers={self.n_layer}, blocks={s.n_blocks_free}"
            f"/{s.n_blocks_total} free, block_size={self.block_size}, "
            f"{self.nbytes() / 2**20:.1f} MiB)"
        )
