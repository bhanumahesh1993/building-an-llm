"""Medusa-style extra decoding heads: a drafter with no second model.

Chapter 41 (Speculative and Accelerated Decoding).

Instead of running a smaller companion model as ``q``, attach ``K`` extra
output heads to the target's final hidden state, where head ``k`` predicts the
token at position ``t + k + 1``. Only the heads are trained; the backbone
stays frozen. Drafting becomes a single forward pass of the target that emits
its own next several tokens, so the draft cost ``c`` is near zero and there is
no second model to serve, quantize, or keep in sync.

The weakness is structural and instructive rather than a bug. Head ``k`` is
conditioned only on the hidden state at position ``t``. It has no access to
what heads 1 through ``k-1`` proposed, so the heads produce good *marginals*
and a poor *joint*: each token is individually plausible and the sequence they
form together is often incoherent. That directly lowers the acceptance rate at
larger ``k``, and the fix is not a better head. It is to stop drafting a
single sequence: take the top few candidates from each head, form a tree, and
verify the whole tree in one pass with ``speculative.TreeVerifier``'s
ancestor-only mask.

Source: Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with
Multiple Decoding Heads", arXiv:2401.10774. The residual-block head shape and
the top-k-per-head tree construction are the paper's; the code is original.

EAGLE (Li et al., arXiv:2401.15077) attacks the same conditioning problem from
the other side by drafting in feature space and feeding the drafter the token
sampled one step ahead, which collapses the sampling ambiguity that makes
naive feature autoregression predict an average. That is a different module
and this one does not pretend to be it.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmbook.optimize.speculative import TreeNode, build_tree


@dataclass
class MedusaConfig:
    """Shape of the extra heads.

    Attributes:
        n_heads: How many future positions to predict. Head ``k`` predicts
            ``t + k + 1``, so ``n_heads`` is the maximum draft length.
        n_embd: Width of the hidden state the heads read.
        vocab_size: Output width.
        n_layers: Residual blocks before each head's projection. The paper
            uses one; more capacity does not fix the conditioning problem,
            which is what limits acceptance.
        top_k: Candidates taken from each head when building a tree.
        tree_paths: Maximum candidate paths to verify. The roofline says you
            can afford a lot of positions at low batch, and this is the knob
            that spends them.
    """

    n_heads: int = 4
    n_embd: int = 128
    vocab_size: int = 256
    n_layers: int = 1
    top_k: int = 3
    tree_paths: int = 8


class ResBlock(nn.Module):
    """A SiLU residual block, initialized so the head starts as the identity.

    The zero-init on the projection matters: at step zero each Medusa head
    reproduces the frozen backbone's own next-token distribution, so training
    starts from the best available guess rather than from noise. Without it
    the first few hundred steps are spent relearning what the model already
    knew.
    """

    def __init__(self, n_embd: int) -> None:
        super().__init__()
        self.proj = nn.Linear(n_embd, n_embd)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + F.silu(self.proj(x))               # (..., n_embd)


class MedusaHeads(nn.Module):
    """``K`` extra output heads over a frozen backbone's final hidden state.

    Args:
        config: Head shape.
        lm_head: The backbone's output projection. Its weights initialize each
            Medusa head, for the same reason ``ResBlock`` is zero-initialized:
            head ``k`` should start as "predict the next token" and learn the
            offset from there. Passing it also lets the heads be tied to it.
    """

    def __init__(self, config: MedusaConfig, lm_head: nn.Linear | None = None) -> None:
        super().__init__()
        self.config = config
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    *[ResBlock(config.n_embd) for _ in range(config.n_layers)],
                    nn.Linear(config.n_embd, config.vocab_size, bias=False),
                )
                for _ in range(config.n_heads)
            ]
        )
        if lm_head is not None:
            with torch.no_grad():
                for head in self.heads:
                    head[-1].weight.copy_(lm_head.weight)

    def forward(self, hidden: Tensor) -> Tensor:
        """``(B, T, C)`` hidden states in, ``(B, K, T, V)`` logits out."""
        return torch.stack([head(hidden) for head in self.heads], dim=1)

    def draft(self, hidden: Tensor, temperature: float = 1.0) -> Tensor:
        """Probabilities for the next ``K`` positions from one hidden state.

        Args:
            hidden: ``(C,)`` or ``(1, 1, C)`` final hidden state at position t.
            temperature: 0 gives the argmax as a point mass, which is what the
                exact/greedy acceptance path expects.

        Returns:
            ``(K, V)`` probabilities, head ``k`` for position ``t + k + 1``.
        """
        h = hidden.reshape(1, 1, -1)                  # (1, 1, C)
        logits = self.forward(h)[0, :, 0]             # (K, V)
        if temperature <= 0.0:
            out = torch.zeros_like(logits)            # (K, V)
            out.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
            return out
        return torch.softmax(logits.float() / temperature, dim=-1)


def medusa_loss(
    head_logits: Tensor, targets: Tensor, weights: Sequence[float] | None = None
) -> Tensor:
    """Cross-entropy per head against its own future position.

    Head ``k`` is graded on the token ``k + 1`` steps ahead, so each head's
    targets are shifted by a different amount and the last ``k + 1`` positions
    of the batch have no label for it. Getting the shift wrong trains head 2
    on head 1's objective, which produces heads that all agree with each other
    and a drafter with an acceptance rate that collapses immediately.

    Args:
        head_logits: ``(B, K, T, V)``.
        targets: ``(B, T)`` next-token labels, already shifted by one — the
            same convention the rest of the repository uses, so ``targets[t]``
            is what head 0 should predict at position ``t``.
        weights: Per-head loss weights. The paper decays them with ``k``,
            because a later head is both harder and worth less.
    """
    _, k_heads, t, vocab = head_logits.shape
    if weights is None:
        weights = [0.8**k for k in range(k_heads)]
    total = head_logits.new_zeros(())
    for k in range(k_heads):
        span = t - k
        if span <= 0:
            continue
        logits = head_logits[:, k, :span]             # (B, span, V)
        label = targets[:, k:k + span]                # (B, span)
        total = total + weights[k] * F.cross_entropy(
            logits.reshape(-1, vocab).float(),
            label.reshape(-1),
            ignore_index=-100,
        )
    return total


def medusa_candidates(
    head_probs: Tensor, top_k: int = 3, max_paths: int = 8
) -> list[list[int]]:
    """Cartesian top-k across heads, truncated to the most likely paths.

    Ordering by the product of the per-head probabilities is not the joint —
    the heads do not condition on each other, which is exactly the weakness —
    but it is the best ranking available from marginals alone, and it is the
    ranking the tree budget should be spent along.

    Args:
        head_probs: ``(K, V)`` from ``MedusaHeads.draft``.
        top_k: Candidates per head.
        max_paths: Cap on returned paths.
    """
    k_heads = head_probs.shape[0]
    top = head_probs.topk(min(top_k, head_probs.shape[-1]), dim=-1)
    scored: list[tuple[float, list[int]]] = []
    for combo in itertools.product(range(top.indices.shape[-1]), repeat=k_heads):
        score = 1.0
        path = []
        for k, j in enumerate(combo):
            score *= float(top.values[k, j])
            path.append(int(top.indices[k, j]))
        scored.append((score, path))
    scored.sort(key=lambda kv: kv[0], reverse=True)
    return [path for _, path in scored[:max_paths]]


def medusa_tree(
    head_probs: Tensor, cfg: MedusaConfig
) -> tuple[list[TreeNode], list[list[int]], list[Tensor]]:
    """Build the packed tree and the per-node draft distribution.

    Returns ``(nodes, paths, draft_probs)`` ready for
    ``speculative.TreeVerifier.verify``. ``draft_probs[i]`` is the head
    distribution that proposed node ``i``, which is what the acceptance test
    needs as ``q``: node depth selects the head.
    """
    candidates = medusa_candidates(head_probs, cfg.top_k, cfg.tree_paths)
    nodes, paths = build_tree(candidates)
    draft_probs = [head_probs[node.depth] for node in nodes]
    return nodes, paths, draft_probs
