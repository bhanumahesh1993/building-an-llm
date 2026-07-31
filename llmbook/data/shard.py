"""Binary token shards: a header, a flat token stream, and an offset sidecar.

Chapter 6 (Building the Data Pipeline).

Once text is tokenized it is just a very long list of small integers, and the
right way to store a very long list of small integers is a flat binary file
you can memory-map. Not JSONL, not Arrow, not a pickle of Python lists. The
loader's job during training is to hand the GPU a contiguous window of
``seq_len + 1`` tokens as fast as possible, and ``np.memmap`` plus the
operating system's page cache does that with no Python in the inner loop.

**Why uint16.** Two bytes holds any id below 65536, which covers every
vocabulary in this book (4k for TinyStories, 32k for the FineWeb config, and
50257 for GPT-2's). Against int64 — the default if you are careless and save
a Python list with ``np.array`` — it is a 4x saving on disk and, more
importantly, a 4x saving on page-cache pressure. A 100B-token corpus is
200 GB as uint16 and 800 GB as int64, and the difference decides whether the
hot part of your corpus stays in RAM.

**What breaks past 65535.** Nothing warns you. ``np.uint16`` wraps silently,
so token 65600 becomes token 64, and you train a model on a corpus with
mangled ids that still looks like valid data. ``write_shards`` takes
``vocab_size`` and refuses rather than let that happen; pass
``dtype="uint32"`` when your vocabulary really is that large.

**File layout.**

    bytes 0..1023     header (see ShardHeader), zero-padded
    bytes 1024..      raw little-endian token stream

The 1024-byte header keeps the token stream aligned and leaves room to add
fields later without a version bump. Document start offsets go in a sidecar
``.idx`` NumPy file rather than the header, because there are millions of
them and they are only needed by the packer, not by the training loader.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHARD_MAGIC = 0x4C4C4D42  # "LLMB" little-endian
SHARD_VERSION = 1
HEADER_BYTES = 1024
_HEADER_STRUCT = struct.Struct("<IIIQQ")

DTYPE_CODES: dict[int, str] = {1: "uint16", 2: "uint32"}
CODE_FOR_DTYPE: dict[str, int] = {v: k for k, v in DTYPE_CODES.items()}
MAX_UINT16_VOCAB = 65536
DEFAULT_SHARD_SIZE = 100_000_000


@dataclass
class ShardHeader:
    """The fixed-size preamble of a shard file."""

    magic: int = SHARD_MAGIC
    version: int = SHARD_VERSION
    dtype_code: int = 1
    n_tokens: int = 0
    n_docs: int = 0

    @property
    def dtype(self) -> str:
        return DTYPE_CODES[self.dtype_code]

    def pack(self) -> bytes:
        raw = _HEADER_STRUCT.pack(
            self.magic, self.version, self.dtype_code, self.n_tokens, self.n_docs
        )
        return raw.ljust(HEADER_BYTES, b"\x00")

    @classmethod
    def unpack(cls, raw: bytes) -> ShardHeader:
        if len(raw) < _HEADER_STRUCT.size:
            raise ValueError("truncated shard header")
        magic, version, dtype_code, n_tokens, n_docs = _HEADER_STRUCT.unpack(
            raw[: _HEADER_STRUCT.size]
        )
        if magic != SHARD_MAGIC:
            raise ValueError(
                f"not a shard file: magic 0x{magic:08X}, expected 0x{SHARD_MAGIC:08X}"
            )
        if version != SHARD_VERSION:
            raise ValueError(f"shard version {version} is not supported")
        if dtype_code not in DTYPE_CODES:
            raise ValueError(f"unknown dtype code {dtype_code}")
        return cls(magic, version, dtype_code, n_tokens, n_docs)


class ShardWriter:
    """Append tokens to one shard file, rewriting the header on close.

    The header is written twice: once as a placeholder so the token stream
    starts at the right offset, and once at close with the real counts. A
    process killed mid-write leaves a file whose header says zero tokens,
    which is exactly the behaviour you want — a partial shard should look
    empty rather than look valid and be truncated.
    """

    def __init__(self, path: str | Path, dtype: str = "uint16") -> None:
        if dtype not in CODE_FOR_DTYPE:
            raise ValueError(f"dtype must be one of {sorted(CODE_FOR_DTYPE)}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dtype = np.dtype(dtype)
        self.header = ShardHeader(dtype_code=CODE_FOR_DTYPE[dtype])
        self._fh = self.path.open("wb")
        self._fh.write(self.header.pack())
        self._doc_offsets: list[int] = []
        self._closed = False

    @property
    def n_tokens(self) -> int:
        return self.header.n_tokens

    @property
    def n_docs(self) -> int:
        return self.header.n_docs

    def add(self, tokens: Sequence[int] | np.ndarray) -> int:
        """Append one document's tokens and record its start offset.

        Returns:
            The token offset at which this document starts.
        """
        if self._closed:
            raise RuntimeError("writer is closed")
        arr = np.asarray(tokens)
        if arr.size == 0:
            return self.header.n_tokens
        limit = np.iinfo(self.dtype).max
        # One vectorized bounds check per document. Skipping it is how the
        # silent-wraparound bug in this module's docstring happens.
        if int(arr.max()) > limit or int(arr.min()) < 0:
            raise ValueError(
                f"token id out of range for {self.dtype}: "
                f"[{int(arr.min())}, {int(arr.max())}] exceeds [0, {limit}]"
            )
        start = self.header.n_tokens
        self._doc_offsets.append(start)
        self._fh.write(arr.astype(self.dtype, copy=False).tobytes())
        self.header.n_tokens += int(arr.size)
        self.header.n_docs += 1
        return start

    def add_document(
        self,
        tokens: Sequence[int] | np.ndarray,
        eos_id: int | None = None,
    ) -> int:
        """Append a document, optionally terminating it with an EOS token.

        The EOS is what tells the model where a document ends once everything
        is packed into one flat stream. Leave it out and the model learns
        that documents run into each other forever (Ch13).
        """
        if eos_id is None:
            return self.add(tokens)
        arr = np.asarray(tokens)
        return self.add(np.concatenate([arr, np.array([eos_id], dtype=arr.dtype)]))

    def close(self) -> Path:
        """Rewrite the header with final counts and write the ``.idx`` sidecar."""
        if self._closed:
            return self.path
        self._fh.seek(0)
        self._fh.write(self.header.pack())
        self._fh.close()
        self._closed = True
        np.save(
            self.path.with_suffix(".idx.npy"),
            np.asarray(self._doc_offsets, dtype=np.int64),
        )
        return self.path

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"ShardWriter({self.path.name}, dtype={self.dtype}, "
            f"n_tokens={self.header.n_tokens})"
        )


class ShardReader:
    """Read-only, memory-mapped view of a shard.

    Nothing is read at construction time beyond the 1024-byte header. The
    token array is an ``np.memmap``: slicing it faults in pages on demand and
    the kernel evicts them under pressure. That is why a training job can
    stream a corpus larger than RAM without any explicit caching code.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as fh:
            self.header = ShardHeader.unpack(fh.read(HEADER_BYTES))
        self.dtype = np.dtype(self.header.dtype)
        self.tokens: np.ndarray = np.memmap(
            self.path,
            dtype=self.dtype,
            mode="r",
            offset=HEADER_BYTES,
            shape=(self.header.n_tokens,),
        )
        idx_path = self.path.with_suffix(".idx.npy")
        if idx_path.exists():
            self.doc_offsets: np.ndarray = np.load(idx_path)
        else:
            self.doc_offsets = np.zeros(0, dtype=np.int64)

    @property
    def n_tokens(self) -> int:
        return int(self.header.n_tokens)

    @property
    def n_docs(self) -> int:
        return int(self.header.n_docs)

    def document(self, i: int) -> np.ndarray:
        """Tokens of document ``i``, using the sidecar offsets."""
        if self.doc_offsets.size == 0:
            raise RuntimeError(f"no .idx sidecar next to {self.path}")
        start = int(self.doc_offsets[i])
        end = (
            int(self.doc_offsets[i + 1])
            if i + 1 < self.doc_offsets.size
            else self.n_tokens
        )
        return np.asarray(self.tokens[start:end])

    def __len__(self) -> int:
        return self.n_tokens

    def __getitem__(self, key: int | slice) -> np.ndarray | int:
        if isinstance(key, slice):
            return np.asarray(self.tokens[key])
        return int(self.tokens[key])

    def __repr__(self) -> str:
        return (
            f"ShardReader({self.path.name}, n_tokens={self.n_tokens}, "
            f"n_docs={self.n_docs}, dtype={self.dtype})"
        )


def write_shards(
    token_iter: Iterable[Sequence[int]] | Iterable[int],
    out_dir: str | Path,
    shard_size: int = DEFAULT_SHARD_SIZE,
    prefix: str = "train",
    *,
    dtype: str = "uint16",
    vocab_size: int | None = None,
    eos_id: int | None = None,
) -> list[Path]:
    """Write a token stream into fixed-size shards.

    Args:
        token_iter: Either an iterable of documents (each a sequence of ids)
            or a flat iterable of ids. The first item decides.
        out_dir: Directory to write into. Created if missing.
        shard_size: Target tokens per shard. 100M uint16 tokens is 200 MB,
            which is small enough to copy around and large enough that
            per-file overhead disappears.
        prefix: File name prefix, usually ``"train"`` or ``"val"``.
        dtype: ``"uint16"`` or ``"uint32"``.
        vocab_size: If given, checked against the dtype up front.
        eos_id: Appended to every document when writing document-wise input.

    Returns:
        The shard paths written, in order.

    Raises:
        ValueError: If ``vocab_size`` cannot be represented by ``dtype``.
    """
    if vocab_size is not None and dtype == "uint16" and vocab_size > MAX_UINT16_VOCAB:
        raise ValueError(
            f"vocab_size={vocab_size} does not fit in uint16 (max id 65535). "
            "uint16 would wrap silently and corrupt every id above the limit. "
            'Pass dtype="uint32" to write 4-byte shards instead.'
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _documents() -> Iterator[Sequence[int]]:
        buf: list[int] = []
        for item in token_iter:
            if isinstance(item, (int, np.integer)):
                buf.append(int(item))
                if len(buf) >= 8192:
                    yield buf
                    buf = []
            else:
                yield item
        if buf:
            yield buf

    paths: list[Path] = []
    writer: ShardWriter | None = None
    try:
        for doc in _documents():
            if writer is None:
                path = out / f"{prefix}_{len(paths):05d}.bin"
                writer = ShardWriter(path, dtype=dtype)
            writer.add_document(doc, eos_id=eos_id)
            if writer.n_tokens >= shard_size:
                paths.append(writer.close())
                writer = None
    finally:
        if writer is not None:
            paths.append(writer.close())
    return paths


def list_shards(out_dir: str | Path, prefix: str = "train") -> list[Path]:
    """All shards for a prefix, sorted so the order is reproducible."""
    return sorted(Path(out_dir).glob(f"{prefix}_*.bin"))
