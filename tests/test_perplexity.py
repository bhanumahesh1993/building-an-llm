"""Perplexity, bits per byte, and the comparison that must be refused.

Chapter 23. Three properties, the third of which is the chapter's opening
scene turned into a regression test.

**A uniform model has perplexity equal to the vocabulary size.** That is the
``ln V`` sanity check from Part I Chapter 12 in exponentiated form, and it
catches a sign error, a wrong reduction axis, and a label misalignment in one
assertion.

**Halving the stride never increases the reported perplexity.** Non-overlapping
windows score the first token of every block with no context; a smaller stride
gives every scored token more context, so the estimate can only improve. A
violation is an off-by-one in the window.

**The same model on the same text through two tokenizers gives different
perplexities and the same bits per byte.** The 124M model at 18.4 against
GPT-2 small at 29.4 was a tokenizer, not a model.
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest
import torch

from llmbook.eval.perplexity import (
    IGNORE_INDEX,
    PerplexityResult,
    SliceReport,
    assert_comparable,
    bpb_from_perplexity,
    evaluate_text,
    perplexity_from_bpb,
    window_nll,
)

TEXT = (
    "The committee reviewed the quarterly figures and adjourned without "
    "reaching a decision. Rainfall in the northern districts remained below "
    "the seasonal average for the third year running, and the reservoir "
    "authority issued its first advisory since the drought of the previous "
    "decade. Several proposals were tabled for discussion. "
) * 4


class UniformModel(torch.nn.Module):
    """Zero logits everywhere, so every token is equally likely.

    Real module, not a stub: the point is that ``window_nll`` sees an ordinary
    ``nn.Module`` and the arithmetic downstream of it is what is being tested.
    """

    def __init__(self, vocab: int) -> None:
        super().__init__()
        self.vocab = vocab

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        return torch.zeros(b, t, self.vocab)  # (B, T, V)


class ByteLM(torch.nn.Module):
    """A tiny learned model over ids, so a real number comes out."""

    def __init__(self, vocab: int, dim: int = 24) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(vocab, dim)
        self.head = torch.nn.Linear(dim, vocab, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(idx))  # (B, T, V)


def byte_encode(text: str) -> list[int]:
    """A 256-entry byte tokenizer: 1.00 bytes per token."""
    return list(text.encode("utf-8"))


def pair_encode(text: str) -> list[int]:
    """A coarser tokenizer: byte pairs, so about 2.0 bytes per token.

    Two tokenizers over the same text with different compression is exactly
    the setup of the chapter's opening scene, and it needs no trained BPE.
    """
    data = text.encode("utf-8")
    if len(data) % 2:
        data += b" "
    return [data[i] * 256 + data[i + 1] for i in range(0, len(data), 2)]


# ---------------------------------------------------------------------------
# Property 1: the ln V sanity check
# ---------------------------------------------------------------------------


def test_uniform_model_has_perplexity_equal_to_vocab_size() -> None:
    vocab = 256
    model = UniformModel(vocab).eval()
    result = evaluate_text(model, TEXT, byte_encode, ctx=64, stride=32)
    assert result.perplexity == pytest.approx(vocab, rel=1e-5)
    assert result.ce_per_token == pytest.approx(math.log(vocab), rel=1e-5)


def test_uniform_model_bits_per_byte_is_eight_at_one_byte_per_token() -> None:
    """A uniform model over 256 values needs exactly 8 bits per byte.

    The conversion checked end to end rather than by inspection, because the
    ln 2 and the byte count are two places to get a factor wrong.
    """
    model = UniformModel(256).eval()
    result = evaluate_text(model, TEXT, byte_encode, ctx=64, stride=32)
    # 8 * (T-1)/T: the first byte is never predicted, so the ratio is
    # slightly under 8 and it is the token count that explains the gap.
    assert result.bits_per_byte == pytest.approx(8.0, rel=2e-3)
    assert result.bytes_per_token == pytest.approx(1.0, rel=0.02)


# ---------------------------------------------------------------------------
# Property 2: the stride is part of the definition
# ---------------------------------------------------------------------------


class PeriodicModel(torch.nn.Module):
    """Predicts the token ``period`` positions back, and needs context to do it.

    A model whose logits ignore position — ``head(embed(x))`` — cannot show a
    stride effect at all, because every scored token is equally well predicted
    wherever it sits in the window. That makes it useless for this property,
    and it is worth saying so: a test of "more context is better" run against
    a context-free model measures floating-point noise.

    This one is context-dependent by construction. Position ``i`` predicts the
    token at ``i + 1``, which in a period-3 sequence is the token at ``i - 2``.
    The first two positions of any window cannot see it and fall back to
    uniform, which is exactly the penalty a non-overlapping stride pays on
    every block and an overlapping stride pays only once.
    """

    period = 3

    def __init__(self, vocab: int = 256, confidence: float = 12.0) -> None:
        super().__init__()
        self.vocab = vocab
        self.confidence = confidence

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        logits = torch.zeros(b, t, self.vocab)  # (B, T, V) uniform by default
        if t >= self.period:
            back = idx[:, : t - self.period + 1]  # (B, T-p+1) the answer
            cols = torch.arange(self.period - 1, t).unsqueeze(0).expand(b, -1)
            rows = torch.arange(b).unsqueeze(1).expand(-1, cols.size(1))
            logits[rows, cols, back] = self.confidence  # (B, T, V)
        return logits


PERIODIC_TEXT = "abc" * 400


@pytest.mark.parametrize("ctx", [32, 64])
def test_halving_the_stride_never_increases_perplexity(ctx: int) -> None:
    """Smaller strides cost more forward passes and give lower perplexity."""
    model = PeriodicModel().eval()
    coarse = evaluate_text(model, PERIODIC_TEXT, byte_encode, ctx=ctx, stride=ctx)
    fine = evaluate_text(
        model, PERIODIC_TEXT, byte_encode, ctx=ctx, stride=ctx // 2
    )
    finer = evaluate_text(
        model, PERIODIC_TEXT, byte_encode, ctx=ctx, stride=ctx // 4
    )
    # Falls, then stabilizes — which is exactly what debugging-checklist item
    # 3 of Chapter 23 says to expect. Once every scored token already has all
    # the context the model can use, a smaller stride buys nothing but forward
    # passes, so the second comparison is non-increasing rather than strict.
    assert fine.perplexity < coarse.perplexity
    assert finer.perplexity <= fine.perplexity


def test_a_coarse_stride_is_a_pessimistic_bound_not_a_wrong_number() -> None:
    """Both numbers are honest; only one of them is comparable to anyone else's.

    A stride equal to the context is the cheap pessimistic bound, a stride of
    half is the usual compromise, and a stride of 1 is exact and unaffordable.
    Reporting any of them is fine. Reporting one without saying which is not.
    """
    model = PeriodicModel().eval()
    cheap = evaluate_text(model, PERIODIC_TEXT, byte_encode, ctx=64, stride=64)
    exact = evaluate_text(model, PERIODIC_TEXT, byte_encode, ctx=64, stride=1)
    assert exact.perplexity < cheap.perplexity
    assert not cheap.comparable_to(exact)


def test_the_stride_and_context_are_carried_on_the_result() -> None:
    """A result object holding only the perplexity is a number with no meaning.

    This repository's position is that such a number should be difficult to
    produce, so the fields are on a frozen dataclass rather than in a log line.
    """
    model = ByteLM(256).eval()
    result = evaluate_text(
        model, TEXT, byte_encode, ctx=64, stride=16, tokenizer_id="bytes@v1"
    )
    assert result.ctx == 64
    assert result.stride == 16
    assert result.n_bytes == len(TEXT.encode("utf-8"))
    with pytest.raises(FrozenInstanceError):
        result.stride = 32  # type: ignore[misc]


def test_stride_defaults_to_half_the_context() -> None:
    """The usual compromise: ctx is the cheap bound, 1 is unaffordable."""
    model = ByteLM(256).eval()
    assert evaluate_text(model, TEXT, byte_encode, ctx=64).stride == 32


def test_stride_cannot_exceed_the_context() -> None:
    model = ByteLM(256).eval()
    with pytest.raises(ValueError, match="exceeds context"):
        evaluate_text(model, TEXT, byte_encode, ctx=32, stride=64)


def test_window_nll_scores_every_token_once() -> None:
    """The scored count must equal the number of predictable positions.

    Double-counting a window's overlap inflates the denominator and quietly
    lowers the reported perplexity, which is the failure mode that looks like
    a model improvement.
    """
    model = UniformModel(256).eval()
    ids = torch.tensor(byte_encode(TEXT), dtype=torch.long)
    for stride in (8, 16, 32):
        _, counted = window_nll(model, ids, ctx=64, stride=stride)
        assert counted == ids.numel() - 1, stride


def test_ignore_index_matches_the_training_loss_convention() -> None:
    """The evaluator and Part I Chapter 13's loss masking must agree."""
    assert IGNORE_INDEX == -100


# ---------------------------------------------------------------------------
# Property 3: the opening scene
# ---------------------------------------------------------------------------


def test_two_tokenizers_disagree_on_perplexity_and_agree_on_bits_per_byte() -> None:
    """The same model and text under two tokenizers. This is Chapter 23's lede.

    A uniform model is used because it is the only one whose per-token
    cross-entropy is analytically known under both vocabularies, which makes
    the bits-per-byte agreement an exact statement rather than an approximate
    one. The coarser tokenizer emits half as many tokens over a vocabulary
    that is 256 times larger, so its per-token uncertainty is exactly double
    and its bits per byte are identical.
    """
    byte_result = evaluate_text(
        UniformModel(256).eval(), TEXT, byte_encode, ctx=64, stride=32,
        tokenizer_id="bytes@v1",
    )
    pair_result = evaluate_text(
        UniformModel(65536).eval(), TEXT, pair_encode, ctx=64, stride=32,
        tokenizer_id="pairs@v1",
    )
    # The perplexity ranking is entirely an artifact of the tokenizer.
    assert byte_result.perplexity < pair_result.perplexity
    assert byte_result.perplexity == pytest.approx(256, rel=1e-4)
    assert pair_result.perplexity == pytest.approx(65536, rel=1e-4)
    # Bits per byte does not move.
    assert byte_result.bits_per_byte == pytest.approx(
        pair_result.bits_per_byte, rel=3e-3
    )


def test_comparing_across_tokenizers_is_refused() -> None:
    """The chapter's warning, as a function you call before publishing."""
    a = PerplexityResult(
        nll_nats=100.0, n_tokens=50, n_bytes=200, ctx=64, stride=32,
        tokenizer_id="bytes@v1",
    )
    b = PerplexityResult(
        nll_nats=90.0, n_tokens=60, n_bytes=200, ctx=64, stride=32,
        tokenizer_id="gpt2@main",
    )
    assert not a.comparable_to(b)
    with pytest.raises(ValueError, match="Compare bits_per_byte instead"):
        assert_comparable([a, b])


def test_comparing_across_strides_is_refused() -> None:
    """Same tokenizer, different stride: still not the same measurement."""
    a = PerplexityResult(100.0, 50, 200, ctx=64, stride=32, tokenizer_id="t")
    b = PerplexityResult(100.0, 50, 200, ctx=64, stride=64, tokenizer_id="t")
    with pytest.raises(ValueError, match="stride"):
        assert_comparable([a, b])


def test_same_definition_compares_cleanly() -> None:
    a = PerplexityResult(100.0, 50, 200, ctx=64, stride=32, tokenizer_id="t")
    b = PerplexityResult(90.0, 50, 200, ctx=64, stride=32, tokenizer_id="t")
    assert_comparable([a, b])
    assert b.perplexity < a.perplexity


def test_bpb_and_perplexity_convert_both_ways() -> None:
    """Handy when a baseline publishes only one and its compression is known."""
    ppl, bpt = 29.4, 4.30
    bpb = bpb_from_perplexity(ppl, bpt)
    assert bpb == pytest.approx(1.13, abs=0.01)
    assert perplexity_from_bpb(bpb, bpt) == pytest.approx(ppl, rel=1e-9)


def test_the_opening_scene_arithmetic() -> None:
    """18.4 beats 29.4 on perplexity and loses on bits per byte.

    244,000 tokens at ln 29.4 nats is 824,900 nats over 1,048,576 bytes: 1.13
    bits per byte. 291,000 tokens at ln 18.4 is 847,400 nats: 1.17. The
    smaller model is about 3% worse, and the headline was generated entirely
    by a tokenizer choice made eight months earlier.
    """
    n_bytes = 1_048_576
    gpt2 = PerplexityResult(
        nll_nats=244_000 * math.log(29.4), n_tokens=244_000, n_bytes=n_bytes,
        ctx=1024, stride=512, tokenizer_id="gpt2@main",
    )
    ours = PerplexityResult(
        nll_nats=291_000 * math.log(18.4), n_tokens=291_000, n_bytes=n_bytes,
        ctx=1024, stride=512, tokenizer_id="llmbook-bpe@v1",
    )
    assert ours.perplexity < gpt2.perplexity  # looks like a 37% win
    assert ours.bits_per_byte > gpt2.bits_per_byte  # is a ~3% loss
    assert gpt2.bits_per_byte == pytest.approx(1.13, abs=0.01)
    assert ours.bits_per_byte == pytest.approx(1.17, abs=0.01)
    assert gpt2.bytes_per_token == pytest.approx(4.30, abs=0.01)
    assert ours.bytes_per_token == pytest.approx(3.60, abs=0.01)


# ---------------------------------------------------------------------------
# Per-slice reporting
# ---------------------------------------------------------------------------


def test_slice_report_pools_totals_rather_than_averaging_perplexities() -> None:
    """A mean of exponentials of means is not a quantity anyone wants."""
    report = SliceReport()
    report.add("code", PerplexityResult(100.0, 100, 400, 64, 32, "t"))
    report.add("prose", PerplexityResult(300.0, 100, 400, 64, 32, "t"))
    agg = report.aggregate
    assert agg is not None
    assert agg.nll_nats == 400.0
    assert agg.n_tokens == 200
    assert agg.perplexity == pytest.approx(math.exp(2.0))
    # The naive average of the two perplexities is a different, wrong number.
    naive = (math.exp(1.0) + math.exp(3.0)) / 2
    assert agg.perplexity != pytest.approx(naive)


def test_slice_table_shows_where_the_mixture_is_weak() -> None:
    """A code slice at 9 and a Hindi slice at 60 is visible immediately."""
    report = SliceReport()
    report.add("code", PerplexityResult(220.0, 100, 400, 64, 32, "t"))
    report.add("hindi", PerplexityResult(410.0, 100, 400, 64, 32, "t"))
    table = report.table()
    assert "code" in table and "hindi" in table and "ALL" in table


def test_empty_slice_report_has_no_aggregate() -> None:
    assert SliceReport().aggregate is None
