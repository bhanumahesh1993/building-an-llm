"""A resumed loader must continue, not restart. Part I, Chapters 6 and 14.

The resume contract is only as good as its weakest element, and the
dataloader position is the one people forget. A run that restores weights and
optimizer state but replays the same first shard has not resumed; it has
started a different run that happens to share a checkpoint.
"""

from __future__ import annotations

from itertools import islice

import numpy as np

from llmbook.data.loader import DataLoaderConfig, TokenBufferLoader


def tokens(n: int = 4096) -> np.ndarray:
    return np.arange(n, dtype=np.uint16)


def first_x(batch: object) -> np.ndarray:
    """The loader yields (inputs, targets); this pulls the inputs out."""
    return batch[0] if isinstance(batch, tuple) else batch


def take(loader: object, n: int) -> list:
    # `zip(loader, range(n))` looks equivalent and is not: zip pulls from its
    # *first* argument before it checks whether the second is exhausted, so
    # it draws n+1 items from an infinite loader and only returns n of them
    # -- the loader's internal position silently ends up one batch ahead of
    # what this function returned. That is exactly the kind of off-by-one
    # this file exists to catch, just relocated into the test helper itself.
    # `islice` never over-pulls.
    return [first_x(b).clone() for b in islice(loader, n)]


def test_same_seed_gives_the_same_stream() -> None:
    cfg = DataLoaderConfig(batch_size=2, seq_len=16, seed=99)
    a = take(TokenBufferLoader(tokens(), cfg), 5)
    b = take(TokenBufferLoader(tokens(), cfg), 5)
    for x, y in zip(a, b):
        assert (x == y).all()


def test_different_seed_gives_a_different_stream() -> None:
    """Otherwise the seed is decorative."""
    a = next(iter(TokenBufferLoader(
        tokens(), DataLoaderConfig(batch_size=2, seq_len=16, seed=1))))
    b = next(iter(TokenBufferLoader(
        tokens(), DataLoaderConfig(batch_size=2, seq_len=16, seed=2))))
    xa = a[0] if isinstance(a, tuple) else a
    xb = b[0] if isinstance(b, tuple) else b
    assert not (xa == xb).all()


def test_ranks_see_disjoint_data() -> None:
    """Two ranks reading the same batch is a silently smaller dataset."""
    seen = []
    for rank in (0, 1):
        cfg = DataLoaderConfig(
            batch_size=2, seq_len=16, seed=7, rank=rank, world_size=2,
            shuffle=False,
        )
        batch = next(iter(TokenBufferLoader(tokens(), cfg)))
        x = batch[0] if isinstance(batch, tuple) else batch
        seen.append(x.clone())
    assert not (seen[0] == seen[1]).all(), "both ranks read identical data"


def test_shuffle_off_is_deterministic_order() -> None:
    cfg = DataLoaderConfig(batch_size=1, seq_len=8, shuffle=False, seed=5)
    first = next(iter(TokenBufferLoader(tokens(64), cfg)))
    x = first[0] if isinstance(first, tuple) else first
    assert int(x.flatten()[0]) == 0, "unshuffled loading must start at the top"


# ---------------------------------------------------------------------------
# The central contract Chapter 6 names this file for: resume at step 50 of
# 100 must yield exactly windows 50-99 of the uninterrupted run -- not a
# repeat of the first 50, not a gap, and not merely "different-looking" data.
# ---------------------------------------------------------------------------


def test_resume_at_step_fifty_matches_the_uninterrupted_run() -> None:
    """Iterate 100 windows, restart a fresh loader at step 50, and diff."""
    cfg = DataLoaderConfig(batch_size=2, seq_len=8, shuffle=True, seed=7, infinite=True)

    uninterrupted = take(TokenBufferLoader(tokens(4000), cfg), 100)

    first_half_loader = TokenBufferLoader(tokens(4000), cfg)
    first_half = take(first_half_loader, 50)
    state = first_half_loader.state_dict()

    # A brand new loader object, not the one that produced the first half:
    # resuming into a live iterator would mask state the checkpoint never
    # actually captured.
    resumed_loader = TokenBufferLoader(tokens(4000), cfg)
    resumed_loader.load_state_dict(state)
    second_half = take(resumed_loader, 50)

    for i, (a, b) in enumerate(zip(uninterrupted[:50], first_half, strict=True)):
        assert (a == b).all(), f"first half diverged at batch {i}"
    for i, (a, b) in enumerate(zip(uninterrupted[50:], second_half, strict=True)):
        assert (a == b).all(), f"resumed batch {i} (step {50 + i}) diverged"


def test_resume_yields_no_repeats_and_no_gaps() -> None:
    """Over one full, non-shuffled epoch split by a save/resume boundary,
    the window start positions drawn must be exactly the set of legal
    starts -- once each, none skipped.
    """
    seq_len = 8
    n = 400
    n_seq = (n - 1) // seq_len

    def make() -> TokenBufferLoader:
        cfg = DataLoaderConfig(
            batch_size=1, seq_len=seq_len, shuffle=True, seed=11,
            infinite=False, drop_last=True,
        )
        return TokenBufferLoader(tokens(n), cfg)

    first = make()
    it = iter(first)
    half = n_seq // 2
    starts_first = [int(first_x(next(it))[0, 0]) for _ in range(half)]
    state = first.state_dict()

    resumed = make()
    resumed.load_state_dict(state)
    starts_rest = [int(first_x(b)[0, 0]) for b in resumed]

    all_starts = starts_first + starts_rest
    assert len(all_starts) == n_seq
    assert sorted(all_starts) == sorted({i * seq_len for i in range(n_seq)})
    assert len(all_starts) == len(set(all_starts)), "resume produced a repeat"
