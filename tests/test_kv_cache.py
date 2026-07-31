"""The contract the whole serving path rests on.

Chapter 35 (KV Caching and Attention at Inference), Chapter 36 (the paged
allocator underneath the scheduler).

One property matters more than everything else in this file: **incremental
decoding through a cache must produce the same logits as recomputing the
prefix without one**, and that has to survive paging, eviction, and the
allocator handing the same physical blocks to a different sequence. If it does
not, every token the server emits after the first eviction is quietly wrong,
and nothing else in the stack will tell you.

All of it runs on CPU in seconds, with no GPU and no network.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.model import GPT, GPTConfig, PagedKVCache
from llmbook.model.kv_cache import BlockAllocator
from llmbook.serve.engine import PagedCacheView


def tiny_config(**kw: object) -> GPTConfig:
    base = {
        "vocab_size": 97,
        "block_size": 64,
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 32,
        "dropout": 0.0,
        "use_flash": False,
    }
    base.update(kw)
    return GPTConfig(**base)  # type: ignore[arg-type]


@pytest.fixture()
def model() -> GPT:
    torch.manual_seed(0)
    return GPT(tiny_config()).eval()


def paged_cache(model: GPT, n_blocks: int = 16, block_size: int = 4) -> PagedKVCache:
    cfg = model.config
    return PagedKVCache(
        n_layer=cfg.n_layer,
        n_blocks=n_blocks,
        block_size=block_size,
        n_kv_head=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        dtype=torch.float32,
    )


def decode_through(
    model: GPT, cache: PagedKVCache, seq_id: int, ids: list[int], chunk: int = 1
) -> torch.Tensor:
    """Feed ``ids`` through the paged cache and return the final logits."""
    cache.add_sequence(seq_id)
    view = PagedCacheView(cache, seq_id)
    logits = None
    pos = 0
    with torch.no_grad():
        while pos < len(ids):
            piece = ids[pos : pos + chunk]
            out = model(torch.tensor([piece]), cache=view, start_pos=pos)
            logits = out.logits[0, -1]
            pos += len(piece)
    assert logits is not None
    return logits


# ---------------------------------------------------------------------------
# The equivalence contract
# ---------------------------------------------------------------------------


def test_dense_cache_equals_full_recompute(model: GPT) -> None:
    ids = torch.randint(0, model.config.vocab_size, (1, 12))
    cache = model.make_cache(1, 64, dtype=torch.float32)
    with torch.no_grad():
        model(ids[:, :8], cache=cache, start_pos=0)
        cached = model(ids[:, 8:], cache=cache, start_pos=8).logits[0, -1]
        full = model(ids).logits[0, -1]
    torch.testing.assert_close(cached, full, rtol=0, atol=1e-5)


def test_paged_cache_equals_full_recompute(model: GPT) -> None:
    """Paged allocation preserves logits exactly against a full recompute."""
    ids = torch.randint(0, model.config.vocab_size, (1, 13)).tolist()[0]
    cache = paged_cache(model)
    got = decode_through(model, cache, 0, ids, chunk=1)
    with torch.no_grad():
        want = model(torch.tensor([ids])).logits[0, -1]
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 13])
def test_chunked_prefill_is_chunk_size_invariant(model: GPT, chunk: int) -> None:
    """Splitting the prefill differently must not change a single logit.

    This is what makes ``EngineConfig.max_tokens_per_step`` a free knob: it
    trades a little time to first token for a bounded inter-token latency and
    changes nothing about what the model says.
    """
    ids = torch.randint(0, model.config.vocab_size, (1, 13)).tolist()[0]
    got = decode_through(model, paged_cache(model), 0, ids, chunk=chunk)
    with torch.no_grad():
        want = model(torch.tensor([ids])).logits[0, -1]
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_eviction_and_reuse_preserve_logits(model: GPT) -> None:
    """Recycled physical blocks must carry no trace of their previous tenant.

    Free a sequence, allocate a new one that lands on the same blocks, and
    check its logits still match a full recompute. A gather that reads one
    stale slot past the sequence's length passes every other test in this file
    and fails this one.
    """
    cache = paged_cache(model, n_blocks=8, block_size=4)
    first = torch.randint(0, model.config.vocab_size, (1, 14)).tolist()[0]
    decode_through(model, cache, 0, first, chunk=2)
    assert cache.allocator.n_free < 8
    cache.free_sequence(0)
    assert cache.allocator.n_free == 8         # every block came back

    second = torch.randint(0, model.config.vocab_size, (1, 11)).tolist()[0]
    got = decode_through(model, cache, 1, second, chunk=3)
    with torch.no_grad():
        want = model(torch.tensor([second])).logits[0, -1]
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_interleaved_sequences_do_not_contaminate(model: GPT) -> None:
    """Two sequences decoding in the same step must not see each other.

    Continuous batching means the pool always holds several sequences at once,
    and the block table is the only thing keeping them apart.
    """
    cache = paged_cache(model, n_blocks=16, block_size=4)
    a = torch.randint(0, model.config.vocab_size, (1, 9)).tolist()[0]
    b = torch.randint(0, model.config.vocab_size, (1, 7)).tolist()[0]
    cache.add_sequence(0)
    cache.add_sequence(1)
    view_a, view_b = PagedCacheView(cache, 0), PagedCacheView(cache, 1)
    with torch.no_grad():
        for i in range(max(len(a), len(b))):
            if i < len(a):
                out_a = model(torch.tensor([[a[i]]]), cache=view_a, start_pos=i)
            if i < len(b):
                out_b = model(torch.tensor([[b[i]]]), cache=view_b, start_pos=i)
        want_a = model(torch.tensor([a])).logits[0, -1]
        want_b = model(torch.tensor([b])).logits[0, -1]
    torch.testing.assert_close(out_a.logits[0, -1], want_a, rtol=0, atol=1e-5)
    torch.testing.assert_close(out_b.logits[0, -1], want_b, rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# The allocator
# ---------------------------------------------------------------------------


def test_allocator_returns_every_block() -> None:
    alloc = BlockAllocator(6)
    blocks = alloc.allocate(4)
    assert alloc.n_free == 2
    alloc.free(blocks)
    assert alloc.n_free == 6


def test_allocator_refuses_to_overcommit() -> None:
    alloc = BlockAllocator(3)
    with pytest.raises(MemoryError, match="out of KV blocks"):
        alloc.allocate(4)


def test_shared_block_survives_one_free() -> None:
    """Refcounting is what makes prefix sharing safe.

    Freeing one holder of a shared block must not return it to the pool while
    another sequence is still reading it, which is the bug that shows up as a
    conversation whose earlier turns change under it.
    """
    alloc = BlockAllocator(4)
    (block,) = alloc.allocate(1)
    alloc.share(block)
    alloc.free([block])
    assert alloc.n_free == 3                   # still held by the sharer
    alloc.free([block])
    assert alloc.n_free == 4


def test_fork_shares_the_prefix(model: GPT) -> None:
    cache = paged_cache(model, n_blocks=16, block_size=4)
    ids = torch.randint(0, model.config.vocab_size, (1, 8)).tolist()[0]
    decode_through(model, cache, 0, ids, chunk=8)
    before = cache.allocator.n_free
    cache.fork_sequence(0, 1)
    assert cache.allocator.n_free == before    # no new blocks
    assert cache.block_tables[1] == cache.block_tables[0]
    assert cache.lengths[1] == cache.lengths[0]


def test_utilization_tracks_allocation(model: GPT) -> None:
    """KV utilization is the saturation signal the dashboard leads with."""
    cache = paged_cache(model, n_blocks=8, block_size=4)
    assert cache.stats().utilization == 0.0
    decode_through(model, cache, 0, list(range(8)), chunk=8)
    assert 0.0 < cache.stats().utilization <= 1.0
    cache.free_sequence(0)
    assert cache.stats().utilization == 0.0


def test_rollback_returns_blocks(model: GPT) -> None:
    """Rejecting a speculative draft is a block-table truncation, not a copy."""
    from llmbook.optimize.speculative import rollback

    cache = paged_cache(model, n_blocks=16, block_size=4)
    decode_through(model, cache, 0, list(range(12)), chunk=12)
    assert len(cache.block_tables[0]) == 3
    free_before = cache.allocator.n_free
    rollback(cache, 0, 4)
    assert cache.lengths[0] == 4
    assert len(cache.block_tables[0]) == 1
    assert cache.allocator.n_free == free_before + 2


# ---------------------------------------------------------------------------
# Prefix caching
# ---------------------------------------------------------------------------


def test_match_prefix_shares_whole_blocks_and_verifies_them(model: GPT) -> None:
    """The second turn of a conversation re-sends the first, so hash it.

    The verification against the stored tokens is the part that is not
    optional: a hash collision that is trusted does not produce a slow path,
    it produces another conversation's text in this user's answer.
    """
    cache = paged_cache(model, n_blocks=32, block_size=4)
    turn_one = list(range(1, 13))                 # exactly three blocks
    decode_through(model, cache, 0, turn_one, chunk=12)
    cache.register_prefix(0, turn_one)

    free_before = cache.allocator.n_free
    blocks, covered = cache.match_prefix([*turn_one, 90, 91])
    assert covered == 12
    assert blocks == cache.block_tables[0]
    assert cache.allocator.n_free == free_before   # shared, not allocated

    # A prompt that diverges in the second block shares only the first.
    _, partial = cache.match_prefix([1, 2, 3, 4, 99, 99, 99, 99])
    assert partial == 4

    # And one that shares no full block shares nothing.
    _, none = cache.match_prefix([99, 98, 97, 96])
    assert none == 0


def test_freeing_a_sequence_evicts_its_prefix_entries(model: GPT) -> None:
    """A recycled block must leave the index with the sequence that held it,
    or the next matching prompt adopts a page somebody else now owns."""
    cache = paged_cache(model, n_blocks=32, block_size=4)
    ids = list(range(1, 9))
    decode_through(model, cache, 0, ids, chunk=8)
    cache.register_prefix(0, ids)
    assert cache.match_prefix(ids)[1] == 8

    # match_prefix hands out references, so the caller owns them and must give
    # them back. Leaking those is how a "cached" block stays pinned forever
    # and the pool slowly fills with prefixes nobody is reading.
    shared, _ = cache.match_prefix(ids)
    cache.allocator.free(shared)
    cache.allocator.free(shared)                  # the first match's refs

    cache.free_sequence(0)
    assert cache.allocator.n_free == 32
    assert cache.match_prefix(ids)[1] == 0
    assert not cache.prefix_index
