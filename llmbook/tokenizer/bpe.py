"""Byte-level byte-pair encoding, from scratch.

Chapter 7 (Tokenization from Scratch).

BPE (Sennrich et al., arXiv:1508.07909) starts from a vocabulary of single
symbols and repeatedly merges the most frequent adjacent pair into a new
symbol. Doing it over *bytes* rather than characters removes the ``<unk>``
token entirely: every possible input is representable, because every possible
input is bytes.

That gives the round-trip guarantee this file is built around, and which
``tests/test_tokenizer.py`` enforces over ASCII, CJK, emoji, code, and
adversarial whitespace:

    decode(encode(s)) == s   for every str s

The implementation is deliberately unoptimized — a readable ``O(merges x
corpus)`` training loop and a per-word merge application. It is roughly two
orders of magnitude slower than ``tiktoken``, and the chapter benchmarks it
against ``tiktoken`` to make exactly that point. What it is not is
mysterious: there is no Rust in the basement.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# GPT-2's pre-tokenization pattern. Splitting before merging is what stops
# merges from crossing word boundaries and producing " the cat"-shaped tokens
# that never generalize. Contractions, letters, numbers, punctuation, and
# whitespace runs each become their own pre-token.
GPT2_SPLIT_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

# `regex`-style \p{...} classes are not in the stdlib `re`. This is the
# equivalent using stdlib character classes; it is slightly coarser on exotic
# scripts and the chapter says so.
#
# Note the `|_` in the punctuation branch, which is load-bearing. Python's \w
# is [a-zA-Z0-9_] and therefore *includes* the underscore, while GPT-2's
# \p{L} and \p{N} do not. Without the alternation, an underscore matches no
# branch at all: it is excluded from the letter class by the explicit `_`, it
# is not a digit, and `[^\s\w]` rejects it because \w claims it. Characters
# that match no branch are not passed through -- findall simply never returns
# them -- so `snake_case` encoded and decoded back as `snakecase`, silently,
# with no error anywhere. tests/test_tokenizer.py::test_round_trip guards it.
STDLIB_SPLIT_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)"
    r"| ?[^\W\d_]+"
    r"| ?\d+"
    r"| ?(?:[^\s\w]|_)+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@dataclass
class SpecialToken:
    """A reserved token that never participates in merges.

    Specials are handled outside the byte pipeline entirely: the text is split
    on them first, each surrounding chunk is encoded normally, and the special
    id is spliced in. That is why a special token can contain characters the
    merge table would otherwise have eaten.
    """

    content: str
    id: int
    special: bool = True


@dataclass
class TokenizerConfig:
    """Everything needed to reconstruct a tokenizer bit-for-bit."""

    vocab_size: int = 512
    split_pattern: str = STDLIB_SPLIT_PATTERN
    special_tokens: list[str] = field(default_factory=list)
    version: str = "1.0"
    meta: dict[str, Any] = field(default_factory=dict)


def get_stats(ids: list[int], counts: dict[tuple[int, int], int] | None = None):
    """Count adjacent pairs in a token list, accumulating into ``counts``."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of ``pair`` in ``ids`` with ``new_id``."""
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Byte-level BPE with a special-token registry.

    Attributes:
        merges: ``(a, b) -> new_id``, in learned order. The order *is* the
            algorithm: applying merges out of order gives different tokens.
        vocab: ``id -> bytes``.
        special_tokens: ``str -> id``.
    """

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self._inv_special: dict[int, str] = {}
        self._pattern = re.compile(self.config.split_pattern)
        self._special_pattern: re.Pattern[str] | None = None
        for token in self.config.special_tokens:
            self.add_special_token(token)

    # ---------------------------------------------------------------- vocab

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    @property
    def n_merges(self) -> int:
        return len(self.merges)

    def add_special_token(self, token: str) -> int:
        """Register a special token, appending it after the merged vocab."""
        if token in self.special_tokens:
            return self.special_tokens[token]
        new_id = len(self.vocab) + len(self.special_tokens)
        self.special_tokens[token] = new_id
        self._inv_special[new_id] = token
        self._rebuild_special_pattern()
        return new_id

    def _rebuild_special_pattern(self) -> None:
        if not self.special_tokens:
            self._special_pattern = None
            return
        # Longest first, so "<|im_start|>" wins over a hypothetical "<|im".
        alts = sorted(self.special_tokens, key=len, reverse=True)
        self._special_pattern = re.compile(
            "(" + "|".join(re.escape(t) for t in alts) + ")"
        )

    def token_to_id(self, token: str) -> int | None:
        return self.special_tokens.get(token)

    def id_to_token(self, idx: int) -> str:
        if idx in self._inv_special:
            return self._inv_special[idx]
        return self.vocab[idx].decode("utf-8", errors="replace")

    def id_to_bytes(self, idx: int) -> bytes:
        """Raw bytes for one token, undecoded.

        This is what a streaming detokenizer needs and ``id_to_token`` is not:
        a byte-level token is frequently half of a multi-byte character, so
        decoding it alone with ``errors="replace"`` turns it into a permanent
        replacement character in the middle of a word. The streaming path must
        concatenate bytes and decode once it has whole characters, which is
        what ``llmbook/serve/api.py``'s ``IncrementalDetokenizer`` does with
        this (Ch37).
        """
        if idx in self._inv_special:
            return self._inv_special[idx].encode("utf-8")
        if idx not in self.vocab:
            raise KeyError(f"token id {idx} is not in the vocabulary")
        return self.vocab[idx]

    def get_vocab_strings(self) -> list[str]:
        """Human-readable vocabulary, index-aligned. For constrained decoding."""
        out = [""] * self.vocab_size
        for i, b in self.vocab.items():
            out[i] = b.decode("utf-8", errors="replace")
        for tok, i in self.special_tokens.items():
            out[i] = tok
        return out

    # -------------------------------------------------------------- training

    def train(
        self,
        text: str,
        vocab_size: int | None = None,
        verbose: bool = False,
    ) -> None:
        """Learn merges from a single string."""
        self.train_from_texts([text], vocab_size=vocab_size, verbose=verbose)

    def train_from_texts(
        self,
        texts: Iterable[str],
        vocab_size: int | None = None,
        verbose: bool = False,
        min_frequency: int = 1,
    ) -> None:
        """Learn merges from an iterable of documents.

        Words are counted first and merged as ``(word, count)`` pairs rather
        than as one flat stream. Same result, far less work: the corpus
        collapses to its type vocabulary before any merging starts.

        Args:
            texts: Training documents.
            vocab_size: Target size *including* the 256 byte tokens but
                excluding specials. Defaults to ``config.vocab_size``.
            verbose: Print each merge as it is learned.
            min_frequency: Stop early if the best pair is rarer than this.
        """
        target = vocab_size or self.config.vocab_size
        n_specials = len(self.special_tokens)
        if target <= 256:
            raise ValueError(
                f"vocab_size must exceed 256 byte tokens, got {target}"
            )
        n_merges = target - 256

        word_counts: Counter[str] = Counter()
        for text in texts:
            for chunk in self._pattern.findall(text):
                word_counts[chunk] += 1

        words: list[list[int]] = []
        counts: list[int] = []
        for word, count in word_counts.items():
            words.append(list(word.encode("utf-8")))
            counts.append(count)

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for i in range(n_merges):
            stats: dict[tuple[int, int], int] = {}
            for ids, count in zip(words, counts):
                for pair in zip(ids, ids[1:]):
                    stats[pair] = stats.get(pair, 0) + count
            if not stats:
                break
            # max() on (count, pair) makes ties break on the pair itself, so
            # training the same corpus twice gives the same merge table.
            best_count, best_pair = max((c, p) for p, c in stats.items())
            if best_count < min_frequency:
                break
            new_id = 256 + i
            words = [merge(ids, best_pair, new_id) for ids in words]
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            if verbose:
                piece = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"merge {i + 1}/{n_merges}: {best_pair} -> {new_id} "
                    f"({piece!r}) had {best_count} occurrences"
                )

        # Specials sit above the merged vocabulary, so their ids shift once
        # training decides the real vocab size.
        old = list(self.special_tokens)
        self.special_tokens.clear()
        self._inv_special.clear()
        for token in old:
            self.add_special_token(token)
        self.config.vocab_size = self.vocab_size
        if n_specials and verbose:
            print(f"reindexed {n_specials} special tokens above id {len(self.vocab)}")

    # -------------------------------------------------------------- encoding

    def _encode_chunk(self, data: bytes) -> list[int]:
        ids = list(data)
        while len(ids) >= 2:
            stats = get_stats(ids)
            # Apply the *earliest-learned* applicable merge. Picking the most
            # frequent one here instead would produce a different, wrong
            # segmentation.
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode with special tokens treated as ordinary text."""
        out: list[int] = []
        for chunk in self._pattern.findall(text):
            out.extend(self._encode_chunk(chunk.encode("utf-8")))
        return out

    def encode(
        self,
        text: str,
        allowed_special: str | set[str] = "all",
    ) -> list[int]:
        """Encode text to token ids.

        Args:
            text: Input string. Any string; there is no unrepresentable input.
            allowed_special: ``"all"`` recognizes every registered special
                token, ``"none"`` treats them as literal text, or pass a set
                of the specific tokens to recognize. Untrusted user text
                should be encoded with ``"none"`` so a user cannot inject
                ``<|im_start|>`` and forge a role (Ch27, Ch47).
        """
        if not self.special_tokens or self._special_pattern is None:
            return self.encode_ordinary(text)
        if allowed_special == "none":
            return self.encode_ordinary(text)
        if allowed_special == "all":
            allowed = set(self.special_tokens)
        else:
            allowed = set(allowed_special)

        out: list[int] = []
        for part in self._special_pattern.split(text):
            if not part:
                continue
            if part in allowed:
                out.append(self.special_tokens[part])
            else:
                out.extend(self.encode_ordinary(part))
        return out

    def encode_batch(self, texts: Iterable[str], **kwargs: Any) -> list[list[int]]:
        return [self.encode(t, **kwargs) for t in texts]

    def encode_iter(self, texts: Iterable[str], **kwargs: Any) -> Iterator[list[int]]:
        for t in texts:
            yield self.encode(t, **kwargs)

    # -------------------------------------------------------------- decoding

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        """Decode ids back to text.

        Bytes are concatenated and decoded once at the end, not per token. A
        multi-byte character is frequently split across tokens, so decoding
        token by token produces mojibake — the single most common bug in
        hand-written streaming detokenizers (Ch37).
        """
        parts: list[bytes] = []
        for idx in ids:
            if idx in self._inv_special:
                parts.append(self._inv_special[idx].encode("utf-8"))
            elif idx in self.vocab:
                parts.append(self.vocab[idx])
            else:
                raise KeyError(f"token id {idx} is not in the vocabulary")
        return b"".join(parts).decode("utf-8", errors=errors)

    def decode_batch(self, batches: Iterable[Iterable[int]]) -> list[str]:
        return [self.decode(b) for b in batches]

    # ------------------------------------------------------------- reporting

    def fertility(self, text: str) -> float:
        """Tokens per whitespace-separated word.

        The metric that predicts training cost: a tokenizer with fertility 2.0
        on your corpus needs twice the compute of one with 1.0 to see the same
        text (Ch7, Ch16).
        """
        words = len(text.split())
        if words == 0:
            return 0.0
        return len(self.encode_ordinary(text)) / words

    def bytes_per_token(self, text: str) -> float:
        ids = self.encode_ordinary(text)
        return len(text.encode("utf-8")) / max(len(ids), 1)

    def compression_report(self, samples: dict[str, str]) -> dict[str, dict[str, float]]:
        """Fertility and bytes/token per named sample. Used by Ch7's table."""
        return {
            name: {
                "fertility": self.fertility(text),
                "bytes_per_token": self.bytes_per_token(text),
                "n_tokens": float(len(self.encode_ordinary(text))),
            }
            for name, text in samples.items()
        }

    # ------------------------------------------------------------------ serde

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.config.version,
            "split_pattern": self.config.split_pattern,
            "vocab_size": self.vocab_size,
            # JSON has no tuple keys; store merges as ordered triples.
            "merges": [[a, b, i] for (a, b), i in self.merges.items()],
            "special_tokens": dict(self.special_tokens),
            "meta": self.config.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BPETokenizer:
        cfg = TokenizerConfig(
            vocab_size=int(data.get("vocab_size", 512)),
            split_pattern=data.get("split_pattern", STDLIB_SPLIT_PATTERN),
            version=data.get("version", "1.0"),
            meta=data.get("meta", {}),
        )
        tok = cls(cfg)
        tok.merges = {}
        tok.vocab = {i: bytes([i]) for i in range(256)}
        for a, b, new_id in data["merges"]:
            tok.merges[(int(a), int(b))] = int(new_id)
            tok.vocab[int(new_id)] = tok.vocab[int(a)] + tok.vocab[int(b)]
        tok.special_tokens = {k: int(v) for k, v in data.get("special_tokens", {}).items()}
        tok._inv_special = {v: k for k, v in tok.special_tokens.items()}
        tok._rebuild_special_pattern()
        return tok

    def save(self, path: str | Path) -> None:
        from llmbook.tokenizer.io import save_tokenizer

        save_tokenizer(self, path)

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        from llmbook.tokenizer.io import load_tokenizer

        return load_tokenizer(path)

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, specials={len(self.special_tokens)})"
        )


class ByteTokenizer:
    """The zero-merge baseline: one token per byte.

    Useful as a control. It has a perfect round trip and terrible fertility,
    which is exactly the trade BPE exists to improve on.
    """

    vocab_size = 256

    def encode(self, text: str, **_: Any) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        return bytes(ids).decode("utf-8", errors=errors)

    def id_to_bytes(self, token_id: int) -> bytes:
        return bytes([token_id])

    def get_vocab_strings(self) -> list[str]:
        return [bytes([i]).decode("utf-8", errors="replace") for i in range(256)]

    def __len__(self) -> int:
        return 256


class CharTokenizer:
    """Character-level tokenizer built from a corpus.

    What ``part1_bigram/bigram.py`` uses. Vocabulary is whatever characters
    appeared; anything else is unrepresentable, which is the failure mode
    Ch7 opens with.
    """

    def __init__(self, chars: Iterable[str]) -> None:
        self.chars = sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = dict(enumerate(self.chars))

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(text)

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str, **_: Any) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def id_to_bytes(self, token_id: int) -> bytes:
        return self.itos[token_id].encode("utf-8")

    def get_vocab_strings(self) -> list[str]:
        return list(self.chars)

    def __len__(self) -> int:
        return self.vocab_size
