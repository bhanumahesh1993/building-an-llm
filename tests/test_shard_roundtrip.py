"""Binary shards. Part I, Chapter 6.

The shard format is the contract between the data pipeline and the training
loop. A writer and reader that disagree corrupt every run downstream, and the
corruption is silent: you still get tokens, just not the right ones.

The format is document-oriented -- a flat token stream plus a sidecar of
document start offsets -- because packing (Chapter 13) needs to know where
one document ends and the next begins.
"""

from __future__ import annotations

import pytest

from llmbook.data.shard import ShardReader, ShardWriter


def test_roundtrip_preserves_each_document(tmp_path) -> None:
    docs = [list(range(0, 50)), list(range(100, 130)), [7]]
    path = tmp_path / "a.bin"
    w = ShardWriter(path)
    for d in docs:
        w.add(d)
    w.close()

    r = ShardReader(path)
    assert r.n_docs == len(docs)
    assert r.n_tokens == sum(len(d) for d in docs)
    for i, expected in enumerate(docs):
        assert list(r.document(i)) == expected


def test_offsets_are_contiguous(tmp_path) -> None:
    """Document i must start exactly where document i-1 ended."""
    docs = [list(range(n, n + 10)) for n in (0, 10, 20, 30)]
    path = tmp_path / "b.bin"
    w = ShardWriter(path)
    starts = [w.add(d) for d in docs]
    w.close()
    assert starts == [0, 10, 20, 30]


def test_uint16_bound_is_enforced(tmp_path) -> None:
    """A vocabulary above 65535 wraps silently in uint16. It must not."""
    w = ShardWriter(tmp_path / "c.bin", dtype="uint16")
    with pytest.raises((ValueError, OverflowError)):
        w.add([70000])
    w.close()


def test_empty_documents_do_not_advance_the_stream(tmp_path) -> None:
    path = tmp_path / "d.bin"
    w = ShardWriter(path)
    w.add([1, 2, 3])
    w.add([])
    w.add([4, 5])
    w.close()
    r = ShardReader(path)
    assert r.n_tokens == 5


def test_writer_rejects_use_after_close(tmp_path) -> None:
    w = ShardWriter(tmp_path / "e.bin")
    w.add([1, 2])
    w.close()
    with pytest.raises(RuntimeError):
        w.add([3])
