"""Sampling: greedy, temperature, top-k, top-p, min-p, and constraints.

Chapter 34 (Autoregressive Generation).

Each filter reshapes the tail of the next-token distribution differently:

``temperature``
    Divides the logits. Below 1 sharpens, above 1 flattens. Exactly 0 is
    greedy, handled as a special case rather than a division by zero.

``top_k``
    Keep the k highest-probability tokens. Simple, but the right k depends on
    how peaked the distribution already is, and it does not adapt.

``top_p`` (nucleus)
    Keep the smallest prefix whose cumulative probability reaches p. Adapts to
    the shape of the distribution, which is why it became the default.

``min_p``
    Keep tokens whose probability is at least ``min_p * p_max``. Scales the
    cutoff with the model's confidence: strict when the model is sure, lenient
    when it is not.

The order matters and is fixed here: repetition penalty, then temperature,
then min_p, then top_k, then top_p. Applying temperature after the truncation
filters changes which tokens survive, and different libraries disagree about
this — which is one reason two "identical" sampling configs give different
text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch
from torch import Tensor

NEG_INF = float("-inf")


@dataclass
class SamplingParams:
    """A complete, hashable description of how to sample.

    Attributes:
        temperature: 0.0 means greedy.
        top_k: Keep the k most likely tokens. ``None`` or 0 disables.
        top_p: Nucleus threshold in (0, 1]. ``None`` or 1.0 disables.
        min_p: Relative floor in [0, 1). ``None`` or 0.0 disables.
        repetition_penalty: >1 discourages tokens already generated.
        presence_penalty: Flat subtraction for any token already present.
        frequency_penalty: Subtraction proportional to occurrence count.
        penalty_window: Apply the penalties over only the last ``k`` tokens.
            ``None`` means the whole generation, which is the default and is
            usually wrong for long outputs: a token seen once four thousand
            tokens ago is still being penalised, and the model starts avoiding
            common words it has every reason to reuse.
        max_tokens: Generation budget.
        stop: Stop strings, checked by the engine after detokenization.
        stop_token_ids: Stop tokens, checked per step.
        seed: Per-request seed for reproducible sampling.
        logit_bias: Additive per-token bias, as in the OpenAI API.
        allowed_token_ids: Hard constraint; everything else is masked out.
    """

    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    penalty_window: int | None = None
    max_tokens: int = 128
    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    seed: int | None = None
    logit_bias: dict[int, float] = field(default_factory=dict)
    allowed_token_ids: list[int] | None = None

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0

    def validate(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if self.min_p is not None and not (0.0 <= self.min_p < 1.0):
            raise ValueError("min_p must be in [0, 1)")
        if self.top_k is not None and self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")


# ------------------------------------------------------------------ filters


def apply_repetition_penalty(
    logits: Tensor, history: Tensor, penalty: float
) -> Tensor:
    """Divide positive logits of seen tokens, multiply negative ones.

    The asymmetry is the point: a plain subtraction would *promote* a token
    whose logit is already very negative.
    """
    if penalty == 1.0 or history.numel() == 0:
        return logits
    out = logits.clone()
    for b in range(logits.shape[0]):
        seen = torch.unique(history[b])
        seen = seen[(seen >= 0) & (seen < logits.shape[-1])]
        vals = out[b, seen]
        out[b, seen] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return out


def apply_presence_frequency_penalty(
    logits: Tensor, history: Tensor, presence: float, frequency: float
) -> Tensor:
    """OpenAI-style presence and frequency penalties."""
    if presence == 0.0 and frequency == 0.0:
        return logits
    out = logits.clone()
    for b in range(logits.shape[0]):
        ids, counts = torch.unique(history[b], return_counts=True)
        keep = (ids >= 0) & (ids < logits.shape[-1])
        ids, counts = ids[keep], counts[keep]
        out[b, ids] -= presence + frequency * counts.to(out.dtype)
    return out


def apply_top_k(logits: Tensor, k: int) -> Tensor:
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    threshold = torch.topk(logits, k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < threshold, NEG_INF)


def apply_top_p(logits: Tensor, p: float) -> Tensor:
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = probs.cumsum(dim=-1)
    # Drop everything strictly past the nucleus, but always keep the top
    # token, otherwise a single token with p > top_p empties the set.
    remove = cumulative - probs > p
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, NEG_INF)
    return torch.zeros_like(logits).scatter_(-1, sorted_idx, sorted_logits)


def apply_min_p(logits: Tensor, min_p: float) -> Tensor:
    if min_p <= 0.0:
        return logits
    probs = torch.softmax(logits, dim=-1)
    threshold = min_p * probs.max(dim=-1, keepdim=True).values
    return logits.masked_fill(probs < threshold, NEG_INF)


def apply_logit_bias(logits: Tensor, bias: dict[int, float]) -> Tensor:
    if not bias:
        return logits
    out = logits.clone()
    idx = torch.tensor(list(bias.keys()), device=logits.device, dtype=torch.long)
    vals = torch.tensor(
        list(bias.values()), device=logits.device, dtype=logits.dtype
    )
    out[:, idx] += vals
    return out


def apply_allowed_tokens(logits: Tensor, allowed: list[int] | None) -> Tensor:
    """Hard constraint used by grammar-constrained decoding."""
    if allowed is None:
        return logits
    mask = torch.full_like(logits, NEG_INF)
    idx = torch.tensor(allowed, device=logits.device, dtype=torch.long)
    mask[:, idx] = 0.0
    return logits + mask


# ------------------------------------------------------------------ sampling


def process_logits(
    logits: Tensor,
    params: SamplingParams,
    history: Tensor | None = None,
) -> Tensor:
    """Run the full filter chain in the documented order."""
    out = logits.float()
    if history is not None and params.penalty_window:
        history = history[:, -params.penalty_window :]
    if history is not None and history.numel() > 0:
        out = apply_repetition_penalty(out, history, params.repetition_penalty)
        out = apply_presence_frequency_penalty(
            out, history, params.presence_penalty, params.frequency_penalty
        )
    out = apply_logit_bias(out, params.logit_bias)
    out = apply_allowed_tokens(out, params.allowed_token_ids)
    if not params.greedy and params.temperature != 1.0:
        out = out / params.temperature
    if params.min_p:
        out = apply_min_p(out, params.min_p)
    if params.top_k:
        out = apply_top_k(out, params.top_k)
    if params.top_p is not None:
        out = apply_top_p(out, params.top_p)
    return out


def sample_from_logits(
    logits: Tensor,
    params: SamplingParams,
    history: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample one token per row. Returns ``(B, 1)`` of ids.

    At ``temperature == 0`` this is exactly ``argmax`` and therefore
    deterministic for a fixed logits tensor — the property
    ``tests/test_serve.py`` pins down. Note that it does *not* make an
    end-to-end request deterministic: batching changes the reduction order,
    which changes the logits themselves (Ch34).
    """
    params.validate()
    processed = process_logits(logits, params, history)
    if params.greedy:
        return processed.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(processed, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def logprobs_from_logits(
    logits: Tensor, token_ids: Tensor, temperature: float = 1.0
) -> Tensor:
    """Log-probability of specific tokens. Used by DPO, GRPO, and eval."""
    scaled = logits.float() / max(temperature, 1e-6)
    logp = torch.log_softmax(scaled, dim=-1)
    return logp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)


def entropy_from_logits(logits: Tensor) -> Tensor:
    """Per-position predictive entropy, in nats. An RL health metric (Ch32)."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(dim=-1)


# ---------------------------------------------------------- stop conditions


class StopChecker:
    """Detect stop strings across streaming chunk boundaries.

    A stop string can straddle two decode steps, so the checker keeps the
    tail of the text it has seen. ``max_stop_len - 1`` characters is exactly
    enough context to catch every split.
    """

    def __init__(self, stops: list[str]) -> None:
        self.stops = [s for s in stops if s]
        self.buffer = ""
        self.keep = max((len(s) for s in self.stops), default=1) - 1

    def feed(self, text: str) -> tuple[str, bool]:
        """Returns ``(emittable_text, hit_stop)``.

        ``emittable_text`` is truncated at the stop string, which is itself
        never emitted.
        """
        if not self.stops:
            return text, False
        combined = self.buffer + text
        for stop in self.stops:
            pos = combined.find(stop)
            if pos >= 0:
                emit = combined[:pos][len(self.buffer) :]
                self.buffer = ""
                return emit, True
        if self.keep > 0:
            hold = combined[-self.keep :] if len(combined) > self.keep else combined
            emit = combined[len(self.buffer) : len(combined) - len(hold)]
            self.buffer = hold
            return emit, False
        self.buffer = ""
        return text, False

    def flush(self) -> str:
        out, self.buffer = self.buffer, ""
        return out


class RegexConstraint:
    """Token-level constraint from a regex over the decoded prefix.

    A teaching implementation of constrained decoding: at each step it asks
    which single-token continuations keep the prefix capable of matching. Real
    systems compile the regex to an automaton and precompute the token mask
    per state; this brute-forces it over the vocabulary, which is fine for the
    small vocabularies the book trains and honest about the cost.
    """

    def __init__(self, pattern: str, vocab: list[str]) -> None:
        self.pattern = re.compile(pattern)
        self.vocab = vocab

    def allowed(self, prefix: str) -> list[int]:
        out = []
        for i, piece in enumerate(self.vocab):
            candidate = prefix + piece
            if self.pattern.fullmatch(candidate) or self.pattern.match(candidate):
                out.append(i)
        return out or list(range(len(self.vocab)))


# ------------------------------------------------------- grammar constraints


class GrammarDeadEnd(RuntimeError):
    """No token can continue the current prefix under the grammar.

    Raised rather than recovered from, because it is a compiler bug and not a
    model failure: the parser produced a state from which its own grammar
    admits nothing. Silently falling back to unconstrained sampling here is
    the wrong repair, since the caller asked for output that parses and would
    receive output that does not, with no signal that the constraint was
    dropped.
    """


def masked_logits(logits: Tensor, allowed: Tensor) -> Tensor:
    """logits: (B, V) float; allowed: (B, V) bool from the parser.

    Any row with no allowed token means the grammar reached a dead
    end, which is a compiler bug, not a model failure.
    """
    if not allowed.any(dim=-1).all():
        raise GrammarDeadEnd("no legal continuation")
    return logits.masked_fill(~allowed, float("-inf"))  # (B, V)
