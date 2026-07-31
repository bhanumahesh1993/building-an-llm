"""Perplexity, bits per byte, and the comparison perplexity cannot make.

Chapter 23 (Evaluating Pretrained LMs).

Perplexity is the exponential of the average cross-entropy **per token**, and
the token is not a property of the text: it is a property of your tokenizer.
The denominator in that average is set by a file of merge rules, so two models
with different merge tables are dividing the same total uncertainty by
different numbers.

The direction of the bias is counterintuitive and worth memorizing. A
tokenizer that compresses *worse*, emitting more tokens for the same text,
gets a *lower* perplexity for free, because each of its predictions is easier.
At the extreme, a pure byte-level model predicts one of 256 values at each
step and can post a perplexity in the low single digits while being a much
worse model of language than something posting 20.

Chapter 23 opens on exactly this: a 124M model at perplexity 18.4 against
GPT-2 small at 29.4 on the same text, which reads as a 37% win and is in fact
a 3% loss once both are converted to bits per byte. Nothing about the model
improved; the denominator grew.

So: **bits per byte is the tokenizer-independent comparison**, because a byte
exists before tokenization.

    BPB = T * H_tok / (B * ln 2) = H_tok / (bytes_per_token * ln 2)

Two further things are part of the measurement rather than decoration.

**The stride.** Chopping a document into non-overlapping windows scores the
first token of every window with no context at all. Sliding a window with
stride ``s < ctx`` and scoring only the last ``s`` tokens gives every scored
token at least ``ctx - s`` tokens of context. Smaller strides cost more
forward passes and give lower perplexity. **A perplexity quoted without a
stride is quoted without a definition**, which is why ``PerplexityResult`` is
frozen and carries ``ctx``, ``stride``, and ``n_bytes``: a result object that
holds only the perplexity is a number without a definition, and this
repository's position is that such a number should be difficult to produce.

**Document boundaries.** If the evaluator concatenates documents with a
separator and scores it, you are measuring the model's ability to predict
end-of-document, which is easy, and diluting the number. Either policy is
defensible; silence is not, so :func:`evaluate_file` records which one ran.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

IGNORE_INDEX = -100

Encoder = Callable[[str], Sequence[int]]


def _logits_of(out: Any) -> Tensor:
    """Accept either a raw logits tensor or this repo's ``ModelOutput``."""
    logits = getattr(out, "logits", None)
    return out if logits is None else logits


@torch.no_grad()
def window_nll(
    model: torch.nn.Module, ids: Tensor, ctx: int, stride: int
) -> tuple[float, int]:
    """Total NLL in nats and the number of tokens scored."""
    total, counted = 0.0, 0
    scored_to = 0  # last absolute position already scored
    for begin in range(0, ids.numel() - 1, stride):
        end = min(begin + ctx, ids.numel() - 1)
        x = ids[begin:end].unsqueeze(0)  # (1, W)
        y = ids[begin + 1 : end + 1].clone()  # (W,) shifted
        n_new = end - begin if begin == 0 else min(stride, end - begin)
        # The final window is clipped by `end`, so `stride` overshoots what
        # this window genuinely adds and the tail gets scored a second time.
        # Double-counting inflates the denominator and therefore *lowers* the
        # reported perplexity, which is a bug that presents as the model
        # improving. Clamp to what has not been scored yet.
        n_new = min(n_new, end - scored_to)
        if n_new <= 0:
            break
        scored_to = end
        y[:-n_new] = IGNORE_INDEX  # score only the tail
        logits = _logits_of(model(x))  # (1, W, V)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        total += float(loss)
        counted += n_new
    return total, counted


@dataclass(frozen=True)
class PerplexityResult:
    """A perplexity together with everything needed to reproduce it.

    Attributes:
        nll_nats: Total negative log-likelihood over the scored tokens.
        n_tokens: Tokens actually scored, which is not the token count of the
            document when the stride skips a tail.
        n_bytes: UTF-8 byte count of the source text. This is the denominator
            that does not depend on a merge table.
        ctx: Context length of the sliding window.
        stride: Tokens scored per window. Part of the definition.
        tokenizer_id: Which tokenizer produced ``n_tokens``. Two results with
            different values here may be compared on ``bits_per_byte`` and
            must not be compared on ``perplexity``.
        scored_separators: Whether document separators were scored.
    """

    nll_nats: float
    n_tokens: int
    n_bytes: int
    ctx: int
    stride: int
    tokenizer_id: str = ""
    scored_separators: bool = False

    @property
    def ce_per_token(self) -> float:
        return self.nll_nats / self.n_tokens

    @property
    def perplexity(self) -> float:
        return math.exp(self.ce_per_token)

    @property
    def bits_per_byte(self) -> float:
        return self.nll_nats / (self.n_bytes * math.log(2))

    @property
    def bytes_per_token(self) -> float:
        """The compression figure from Part I, Chapter 7, recomputed here.

        It is the entire bridge between the two units, so having it on the
        result object means the conversion can be checked rather than trusted.
        """
        return self.n_bytes / self.n_tokens

    def to_dict(self) -> dict[str, float | int | str | bool]:
        return {
            "nll_nats": self.nll_nats,
            "n_tokens": self.n_tokens,
            "n_bytes": self.n_bytes,
            "ctx": self.ctx,
            "stride": self.stride,
            "tokenizer_id": self.tokenizer_id,
            "scored_separators": self.scored_separators,
            "ce_per_token": self.ce_per_token,
            "perplexity": self.perplexity,
            "bits_per_byte": self.bits_per_byte,
            "bytes_per_token": self.bytes_per_token,
        }

    def comparable_to(self, other: PerplexityResult) -> bool:
        """Whether ``perplexity`` may be compared between these two results.

        Same tokenizer, same context, same stride. Anything else and the only
        legitimate comparison is :attr:`bits_per_byte`.
        """
        return (
            self.tokenizer_id == other.tokenizer_id
            and self.ctx == other.ctx
            and self.stride == other.stride
        )

    def __str__(self) -> str:
        return (
            f"ppl {self.perplexity:.3f}  bpb {self.bits_per_byte:.4f}  "
            f"ce {self.ce_per_token:.4f} nats/tok  "
            f"({self.n_tokens} tokens, {self.n_bytes} bytes, "
            f"ctx={self.ctx} stride={self.stride})"
        )


def perplexity_from_bpb(bpb: float, bytes_per_token: float) -> float:
    """Convert a published bits-per-byte figure into a perplexity.

    ``PPL = exp(BPB * ln 2 * bytes_per_token)``. Handy when a baseline
    publishes only one of the two and its tokenizer's compression is known.
    """
    return math.exp(bpb * math.log(2) * bytes_per_token)


def bpb_from_perplexity(ppl: float, bytes_per_token: float) -> float:
    """The inverse of :func:`perplexity_from_bpb`."""
    return math.log(ppl) / (math.log(2) * bytes_per_token)


def evaluate_text(
    model: torch.nn.Module,
    text: str,
    encode: Encoder,
    *,
    ctx: int,
    stride: int | None = None,
    tokenizer_id: str = "",
    device: torch.device | str | None = None,
) -> PerplexityResult:
    """Sliding-window perplexity and bits per byte over one body of text.

    Args:
        model: Anything returning logits, or this repo's ``ModelOutput``.
        text: The validation text, as a ``str``. Its UTF-8 length is the
            byte denominator, so pass the text rather than pre-tokenized ids.
        encode: Tokenizer callable. ``BPETokenizer.encode`` fits.
        ctx: Window length. Usually the model's ``block_size``.
        stride: Tokens scored per window. Defaults to ``ctx // 2``, which is
            the usual compromise: ``ctx`` is the cheap pessimistic bound and 1
            is exact and unaffordable.
        tokenizer_id: Recorded on the result so a later comparison can be
            refused rather than silently wrong.
        device: Where to run.

    Returns:
        A frozen ``PerplexityResult``.
    """
    if stride is None:
        stride = max(ctx // 2, 1)
    if stride > ctx:
        raise ValueError(f"stride {stride} exceeds context {ctx}")
    ids = torch.tensor(list(encode(text)), dtype=torch.long)  # (T,)
    if ids.numel() < 2:
        raise ValueError("need at least two tokens to score a next-token loss")
    if device is not None:
        ids = ids.to(device)
    nll, counted = window_nll(model, ids, ctx=ctx, stride=stride)
    return PerplexityResult(
        nll_nats=nll,
        n_tokens=counted,
        n_bytes=len(text.encode("utf-8")),
        ctx=ctx,
        stride=stride,
        tokenizer_id=tokenizer_id,
    )


def evaluate_file(
    model: torch.nn.Module,
    path: str | Path,
    encode: Encoder,
    *,
    ctx: int,
    stride: int | None = None,
    tokenizer_id: str = "",
    device: torch.device | str | None = None,
) -> PerplexityResult:
    """:func:`evaluate_text` on the contents of a UTF-8 file."""
    text = Path(path).read_text(encoding="utf-8")
    return evaluate_text(
        model,
        text,
        encode,
        ctx=ctx,
        stride=stride,
        tokenizer_id=tokenizer_id,
        device=device,
    )


@dataclass
class SliceReport:
    """Per-slice perplexity across a validation mixture.

    An aggregate number hides exactly the thing you want: a code slice at
    perplexity 9 next to a Hindi slice at perplexity 60 is a mixture problem,
    visible immediately and invisible in an average.
    """

    slices: dict[str, PerplexityResult] = field(default_factory=dict)

    def add(self, name: str, result: PerplexityResult) -> None:
        self.slices[name] = result

    @property
    def aggregate(self) -> PerplexityResult | None:
        """Pooled over slices: total nats over total tokens and total bytes.

        Pooling the totals, not averaging the per-slice perplexities. A mean
        of exponentials of means is not a quantity anyone wants, and it is the
        single easiest way to publish a number that no one can reproduce.
        """
        if not self.slices:
            return None
        first = next(iter(self.slices.values()))
        return PerplexityResult(
            nll_nats=sum(r.nll_nats for r in self.slices.values()),
            n_tokens=sum(r.n_tokens for r in self.slices.values()),
            n_bytes=sum(r.n_bytes for r in self.slices.values()),
            ctx=first.ctx,
            stride=first.stride,
            tokenizer_id=first.tokenizer_id,
        )

    def table(self) -> str:
        width = max((len(n) for n in self.slices), default=5)
        width = max(width, len("slice"))
        lines = [
            f"{'slice':<{width}}  {'ppl':>10}  {'bpb':>8}  {'tokens':>10}  "
            f"{'bytes/tok':>9}"
        ]
        for name, r in self.slices.items():
            lines.append(
                f"{name:<{width}}  {r.perplexity:>10.3f}  "
                f"{r.bits_per_byte:>8.4f}  {r.n_tokens:>10}  "
                f"{r.bytes_per_token:>9.2f}"
            )
        agg = self.aggregate
        if agg is not None and len(self.slices) > 1:
            lines.append(
                f"{'ALL':<{width}}  {agg.perplexity:>10.3f}  "
                f"{agg.bits_per_byte:>8.4f}  {agg.n_tokens:>10}  "
                f"{agg.bytes_per_token:>9.2f}"
            )
        return "\n".join(lines)


def assert_comparable(results: Iterable[PerplexityResult]) -> None:
    """Raise unless every result may be compared on ``perplexity``.

    The chapter's warning, as a function you can call before writing a number
    down: never put a perplexity next to another model's perplexity unless you
    computed both yourself, on the same text, with the same tokenizer and the
    same stride. If the tokenizers differ, publish bits per byte or publish
    nothing.
    """
    rs = list(results)
    for other in rs[1:]:
        if not rs[0].comparable_to(other):
            raise ValueError(
                "perplexities are not comparable: "
                f"tokenizer {rs[0].tokenizer_id!r} vs {other.tokenizer_id!r}, "
                f"ctx {rs[0].ctx} vs {other.ctx}, "
                f"stride {rs[0].stride} vs {other.stride}. "
                "Compare bits_per_byte instead."
            )
