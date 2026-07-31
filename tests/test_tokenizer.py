"""Round-trip and determinism for the from-scratch BPE tokenizer.

The tokenizer is the one component with a hard, testable contract: whatever
goes in must come out. A byte-level BPE has no `<unk>` and therefore no excuse
-- if `decode(encode(x)) != x` for any input at all, the implementation is
wrong, not the input.

These are the checks Chapter 7 asks for.
"""

from __future__ import annotations

import pytest

from llmbook.tokenizer import BPETokenizer

CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "the quiet queen quickly questioned the quaint quartet. "
    "def train(model, data): return model.fit(data)  # code too\n"
) * 40


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    t = BPETokenizer()
    t.train(CORPUS, vocab_size=350)
    return t


ROUND_TRIP_CASES = [
    "hello world",
    "the quick brown fox",
    "",
    " ",
    "\n\n\t  mixed   whitespace \n",
    "punctuation!? -- semicolons; colons: quotes 'single' \"double\"",
    "digits 0123456789 and 3.14159",
    "def f(x: int) -> int:\n    return x ** 2  # python",
    "CamelCase snake_case kebab-case SCREAMING_CASE",
    "accents: café, naïve, Łódź, façade",
    "cyrillic: Привет мир",
    "greek: αβγδε ΑΒΓΔΕ",
    "cjk: 你好世界 こんにちは 안녕하세요",
    "rtl: مرحبا بالعالم",
    "emoji: 🙂🚀🧠 and a family 👨‍👩‍👧‍👦",
    "combining: é vs é",
    "zero width: a​b",
    "math: ∀x∈ℝ, x² ≥ 0",
]


@pytest.mark.parametrize("text", ROUND_TRIP_CASES)
def test_round_trip(tok: BPETokenizer, text: str) -> None:
    """decode(encode(x)) == x, for every x. No exceptions."""
    assert tok.decode(tok.encode(text)) == text


def test_round_trip_on_training_corpus(tok: BPETokenizer) -> None:
    assert tok.decode(tok.encode(CORPUS)) == CORPUS


def test_encode_is_deterministic(tok: BPETokenizer) -> None:
    """The same string must always produce the same ids."""
    text = "the quick brown fox jumps"
    first = tok.encode(text)
    for _ in range(5):
        assert tok.encode(text) == first


def test_training_is_deterministic() -> None:
    """Two tokenizers trained on the same corpus must agree exactly.

    Merge selection breaks ties, and a tie broken by dictionary iteration
    order is a tokenizer that changes between runs -- which silently
    invalidates every checkpoint trained against it.
    """
    a, b = BPETokenizer(), BPETokenizer()
    a.train(CORPUS, vocab_size=320)
    b.train(CORPUS, vocab_size=320)
    probe = "the quick brown fox jumps over the lazy dog"
    assert a.encode(probe) == b.encode(probe)


def test_vocab_size_respected(tok: BPETokenizer) -> None:
    assert tok.vocab_size <= 350
    # Byte-level: the 256 single-byte tokens are always present.
    assert tok.vocab_size >= 256


def test_compression_beats_bytes(tok: BPETokenizer) -> None:
    """Training should buy something: fewer tokens than raw bytes."""
    text = "the quick brown fox jumps over the lazy dog. " * 5
    assert len(tok.encode(text)) < len(text.encode("utf-8"))


def test_unseen_characters_still_round_trip(tok: BPETokenizer) -> None:
    """Byte fallback means nothing is ever out of vocabulary."""
    unseen = "🜁🜂🜃🜄 ᚠᚢᚦᚨ ⿰⿱⿲"
    assert tok.decode(tok.encode(unseen)) == unseen
