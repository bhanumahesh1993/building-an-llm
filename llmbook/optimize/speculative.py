"""Speculative decoding: draft, verify, and preserve the distribution exactly.

Chapter 41 (Speculative and Accelerated Decoding).

A batch-1 decode step runs at about one floating-point operation per byte
moved, against a machine balance of 295 on an H100 in BF16. Nearly all of the
arithmetic is idle. Asking the model for the distribution at five positions
instead of one reads the same weights and takes essentially the same
wall-clock time, so a transformer can score several candidate continuations
for almost exactly the price of scoring one.

The obstacle is that autoregression appears to forbid using that: token ``t+1``
needs token ``t``. The resolution is to guess the next few tokens cheaply and
check all the guesses with one nearly free target pass. What makes it a
technique rather than a trick is that the checking is not an approximation.

The acceptance test accepts a drafted ``x`` with probability
``min(1, p(x)/q(x))`` and, on rejection, samples from the normalized positive
part of ``p - q``. Adding the two paths:

    min(p, q) + max(0, p - q) = p

for every ``x``, so the emitted token is distributed exactly as the target's,
for **any** draft distribution whatsoever. A bad drafter costs speed. It
cannot cost correctness.

The same normalizer hands you the design objective: the per-position
acceptance probability is ``sum_x min(p, q) = 1 - TV(p, q)``. So the thing to
minimize when training a drafter is its total variation distance from the
model it drafts for — not its cross-entropy on text, and not its benchmark
score. A drafter that is worse at language but closer in distribution is the
better drafter.

Sources: Leviathan, Kalman and Matias, arXiv:2211.17192 for the test, the
proof, and the expected-tokens analysis; Medusa (Cai et al., arXiv:2401.10774)
for the extra-head drafter and tree candidates with an ancestor-only mask;
EAGLE (Li et al., arXiv:2401.15077) for feature-level drafting; PagedAttention
(Kwon et al., arXiv:2309.06180) for the block table that makes rollback cheap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from torch import Tensor

from llmbook.model.kv_cache import KVCache, PagedKVCache

# H100 machine balance in BF16: 989 TFLOP/s over 3.35 TB/s of HBM3, both from
# NVIDIA's architecture whitepaper and both spec-sheet peaks. Verification of
# B*(gamma+1) positions stays nearly free while that product is below this,
# which is why speculation is a low-batch technique and why the cutoff in
# SpeculativeConfig exists.
BF16_RIDGE_H100 = 295.0


def free_gamma_at_batch(batch: int, ridge: float = BF16_RIDGE_H100) -> int:
    """Largest draft length whose verification is still bandwidth-bound.

    ``B(gamma + 1) <= ridge``. At batch 1 this is nearly 300, which is far
    above anything the statistics allow — the binding constraint on draft
    length is the acceptance rate, not the hardware.
    """
    return max(int(ridge // max(batch, 1)) - 1, 0)


# ------------------------------------------------------------ the acceptance test


def accept_or_resample(
    p: Tensor, q: Tensor, x: int, *, exact: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[bool, int]:
    """Leviathan's test; preserves the target distribution exactly.

    ``exact`` swaps in argmax comparison for temperature 0. The ratio test
    with point masses is numerically awkward — ``q(x)`` is 1 for the drafted
    token and 0 everywhere else, so the ratio is either ``p(x)`` or a division
    by zero — and the degenerate case is worth writing explicitly. Under it
    the guarantee strengthens from distributional equality to exact token
    equality with greedy decoding.
    """
    if exact:
        best = int(p.argmax())
        return (best == x), best
    r = torch.rand((), device=p.device, generator=generator)
    if r <= p[x] / q[x].clamp_min(1e-10):
        return True, x
    resid = (p - q).clamp_min(0.0)                     # (V,)
    resid = resid / resid.sum().clamp_min(1e-10)
    return False, int(torch.multinomial(resid, 1, generator=generator))


def acceptance_probability(p: Tensor, q: Tensor) -> float:
    """``sum_x min(p, q) = 1 - TV(p, q)``. The drafter's whole score."""
    return float(torch.minimum(p, q).sum())


def total_variation(p: Tensor, q: Tensor) -> float:
    return float(0.5 * (p - q).abs().sum())


# ------------------------------------------------------------------ the round


class DraftModel(Protocol):
    """Anything that can produce ``q`` for the next position."""

    def step(self, ids: Tensor) -> Tensor:
        """``(B=1, T)`` ids in, ``(V,)`` probabilities out."""


class TargetModel(Protocol):
    """Anything that can score the last ``n`` positions in one pass."""

    def forward_positions(self, ids: Tensor, n: int) -> Tensor:
        """``(B=1, T)`` ids in, ``(n, V)`` probabilities for the last n."""


def speculative_round(
    target: TargetModel, draft: DraftModel, ids: Tensor, gamma: int
) -> list[int]:
    qs, drafted = [], []
    for _ in range(gamma):                        # gamma draft steps
        q = draft.step(ids)                       # (V,)
        x = int(torch.multinomial(q, 1))
        qs.append(q); drafted.append(x)  # noqa: E702 - as printed in Ch41
        ids = torch.cat([ids, ids.new_tensor([[x]])], dim=1)
    p = target.forward_positions(ids, gamma + 1)  # (gamma+1, V)
    out: list[int] = []
    for i, (x, q) in enumerate(zip(drafted, qs)):
        ok, tok = accept_or_resample(p[i], q, x)
        out.append(tok)
        if not ok:
            return out                            # rest is invalid
    out.append(int(torch.multinomial(p[gamma], 1)))   # bonus token
    return out


# ---------------------------------------------------------------- the arithmetic


def expected_tokens_per_round(alpha: float, gamma: int) -> float:
    """``sum_{i=0}^{gamma} alpha**i``, closed form.

    The sum starts at ``i = 0`` rather than 1 because exactly one further
    token is always emitted: the resampled token at the first rejection, or
    the bonus token when nothing was rejected. Half of all implementations
    omit the bonus, and the symptom is a fully accepted round producing
    ``gamma`` tokens instead of ``gamma + 1``.
    """
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def speedup(alpha: float, gamma: int, c: float) -> float:
    """``S(alpha, gamma, c)``, the chapter's design tool.

    ``c`` is the draft's cost as a fraction of one target forward pass, and it
    is usually larger than the parameter-count ratio suggests, because the
    draft's own decode steps are small, sequential, and launch-bound rather
    than bandwidth-bound. Measure it by timing draft-only and target-only
    steps; do not infer it from parameter counts.

    The ceiling is ``(gamma + 1) / (1 + gamma c)``. Any reported speed-up
    above that bound has changed something else as well.
    """
    return expected_tokens_per_round(alpha, gamma) / (1.0 + gamma * c)


def break_even_alpha(gamma: int, c: float, tol: float = 1e-6) -> float:
    """The acceptance rate at which ``S = 1``. Below it, speculation costs."""
    lo, hi = 0.0, 1.0 - 1e-9
    if speedup(hi, gamma, c) < 1.0:
        return float("nan")                       # never pays at this cost
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if speedup(mid, gamma, c) < 1.0:
            lo = mid
        else:
            hi = mid
    return hi


def optimal_gamma(alpha: float, c: float, max_gamma: int = 32) -> int:
    """The draft length maximizing ``S`` at a measured ``alpha`` and ``c``.

    The curves for different lengths cross, so ``gamma`` cannot be chosen
    before ``alpha`` is measured, and a fixed value taken from someone else's
    blog post is very likely wrong for your pair.
    """
    best, best_s = 1, 0.0
    for g in range(1, max_gamma + 1):
        s = speedup(alpha, g, c)
        if s > best_s:
            best, best_s = g, s
    return best


# ------------------------------------------------------------ instrumentation


@dataclass
class SpecStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0

    @property
    def alpha(self) -> float:
        return self.accepted / max(self.drafted, 1)

    @property
    def tokens_per_round(self) -> float:
        return self.emitted / max(self.rounds, 1)

    # Per-position acceptance, which the single average hides. A flat profile
    # means gamma is too small; one that collapses after k = 2 means it is
    # too large. This is what tells you the optimal gamma directly.
    per_position_drafted: list[int] = field(default_factory=list)
    per_position_accepted: list[int] = field(default_factory=list)

    def observe(self, k: int, accepted: bool) -> None:
        while len(self.per_position_drafted) <= k:
            self.per_position_drafted.append(0)
            self.per_position_accepted.append(0)
        self.per_position_drafted[k] += 1
        self.per_position_accepted[k] += int(accepted)

    def alpha_by_position(self) -> list[float]:
        return [
            a / max(d, 1)
            for a, d in zip(self.per_position_accepted, self.per_position_drafted)
        ]

    def as_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "emitted": self.emitted,
            "alpha": self.alpha,
            "tokens_per_round": self.tokens_per_round,
            "alpha_by_position": self.alpha_by_position(),
        }


# --------------------------------------------------------------- the decoder


@dataclass
class SpeculativeConfig:
    """Policy for the draft-and-verify loop.

    Attributes:
        gamma: Draft length. Tune it *after* measuring alpha, never before.
        temperature: 0 selects the exact greedy path.
        max_batch_size: Above this, speculation is disabled automatically,
            because ``B(gamma + 1)`` has crossed the machine's ridge point and
            verification has stopped being free. The threshold is a config
            value and this comment is the pointer back to Chapter 41's first
            section, which is where the number comes from.
        seed: Per-run seed, so the statistical test is reproducible.
    """

    gamma: int = 4
    temperature: float = 1.0
    max_batch_size: int = 8
    seed: int | None = None

    @property
    def exact(self) -> bool:
        return self.temperature <= 0.0

    def enabled_at(self, batch_size: int) -> bool:
        return batch_size <= self.max_batch_size


def rollback(cache: KVCache | PagedKVCache, seq_id: int, length: int) -> None:
    """Truncate a cache to the accepted prefix.

    The single most common source of correctness bugs in an implementation,
    and it has no symptom other than a slowly drifting acceptance rate,
    because the draft model keeps conditioning on tokens that were discarded.
    Against the paged cache this is a block-table operation: drop the trailing
    block references and reset the length, leaving the blocks to the
    allocator. Against a contiguous cache it is a length assignment.

    It must happen for **both** models. Forgetting the draft's cache is the
    bug Chapter 41's debugging checklist opens with.
    """
    if isinstance(cache, PagedKVCache):
        table = cache.block_tables[seq_id]
        needed = (length + cache.block_size - 1) // cache.block_size
        if needed < len(table):
            cache.allocator.free(table[needed:])
            del table[needed:]
        cache.lengths[seq_id] = length
    else:
        cache.trim(length)


class SpeculativeDecoder:
    """Two models, two caches, and the bookkeeping between them.

    The bookkeeping is the hard part and it is where the bugs live. After a
    round emits ``n`` tokens out of ``gamma`` drafted, both caches contain
    entries for all ``gamma`` drafted positions and must be truncated to the
    accepted prefix.
    """

    def __init__(
        self,
        target: TargetModel,
        draft: DraftModel,
        cfg: SpeculativeConfig | None = None,
        *,
        target_cache: KVCache | PagedKVCache | None = None,
        draft_cache: KVCache | PagedKVCache | None = None,
        seq_id: int = 0,
    ) -> None:
        self.target = target
        self.draft = draft
        self.cfg = cfg or SpeculativeConfig()
        self.target_cache = target_cache
        self.draft_cache = draft_cache
        self.seq_id = seq_id
        self.stats = SpecStats()
        self.generator: torch.Generator | None = None
        if self.cfg.seed is not None:
            self.generator = torch.Generator().manual_seed(self.cfg.seed)

    def _sample(self, probs: Tensor) -> int:
        if self.cfg.exact:
            return int(probs.argmax())
        return int(torch.multinomial(probs, 1, generator=self.generator))

    def round(self, ids: Tensor) -> list[int]:
        """One draft-and-verify round. Returns the emitted token ids.

        Mirrors ``speculative_round`` and adds the instrumentation and the
        cache rollback, which is everything that makes it usable.
        """
        gamma = self.cfg.gamma
        prefix_len = int(ids.shape[1])
        qs: list[Tensor] = []
        drafted: list[int] = []
        work = ids
        for _ in range(gamma):                        # gamma draft steps
            q = self.draft.step(work)                 # (V,)
            x = self._sample(q)
            qs.append(q)
            drafted.append(x)
            work = torch.cat([work, work.new_tensor([[x]])], dim=1)

        p = self.target.forward_positions(work, gamma + 1)   # (gamma+1, V)
        out: list[int] = []
        rejected = False
        for i, (x, q) in enumerate(zip(drafted, qs)):
            ok, tok = accept_or_resample(
                p[i], q, x, exact=self.cfg.exact, generator=self.generator
            )
            self.stats.observe(i, ok)
            out.append(tok)
            if not ok:
                rejected = True
                break
        if not rejected:
            out.append(self._sample(p[gamma]))        # bonus token

        self.stats.rounds += 1
        # Drafts *tested*, not drafts produced. A draft after the first
        # rejection was conditioned on a token that is now gone, so its test
        # never ran and counting it would report an acceptance rate that falls
        # with gamma for a pair that did not change.
        self.stats.drafted += len(out) if rejected else gamma
        self.stats.accepted += len(out) - 1
        self.stats.emitted += len(out)

        # Both caches now hold all gamma drafted positions. Truncate them to
        # the prefix plus what was actually emitted.
        accepted_len = prefix_len + len(out)
        for cache in (self.target_cache, self.draft_cache):
            if cache is not None:
                rollback(cache, self.seq_id, accepted_len)
        return out

    def generate(self, ids: Tensor, max_new_tokens: int) -> Tensor:
        """Run rounds until the budget is spent. ``ids`` is ``(1, T)``."""
        out = ids
        while out.shape[1] - ids.shape[1] < max_new_tokens:
            emitted = self.round(out)
            if not emitted:
                break
            new = out.new_tensor([emitted])           # (1, n)
            out = torch.cat([out, new], dim=1)        # (1, T + n)
        budget = ids.shape[1] + max_new_tokens
        return out[:, :budget]


# ------------------------------------------------------------ tree verification


@dataclass
class TreeNode:
    """One candidate continuation node. ``parent`` is an index into the pack."""

    token: int
    parent: int
    depth: int


def build_tree(
    candidates: Sequence[Sequence[int]],
) -> tuple[list[TreeNode], list[list[int]]]:
    """Pack a set of candidate continuations into a prefix tree.

    Returns ``(nodes, paths)`` where ``paths[i]`` is the node indices along
    candidate ``i``. Shared prefixes are packed once, which is where tree
    verification's saving comes from: ``gamma`` stops being a length and
    becomes a budget of positions.
    """
    nodes: list[TreeNode] = []
    paths: list[list[int]] = []
    children: dict[tuple[int, int], int] = {}
    for cand in candidates:
        parent = -1
        path: list[int] = []
        for depth, token in enumerate(cand):
            key = (parent, token)
            idx = children.get(key)
            if idx is None:
                idx = len(nodes)
                nodes.append(TreeNode(token=token, parent=parent, depth=depth))
                children[key] = idx
            path.append(idx)
            parent = idx
        paths.append(path)
    return nodes, paths


def ancestor_mask(
    nodes: Sequence[TreeNode], prefix_len: int, dtype: torch.dtype = torch.float32
) -> Tensor:
    """Additive attention mask letting each node see only its own ancestors.

    Shape ``(prefix_len + n, prefix_len + n)``. Every node attends to the
    whole shared prefix and to the chain of nodes above it, and to nothing
    else — which is what lets one target pass score every path in the tree at
    once without the branches contaminating each other.

    This is where the tensor shapes have to be right, and the test that guards
    it compares tree verification against sequential verification on the same
    candidates with the same seed: they must emit identical tokens.
    """
    n = len(nodes)
    total = prefix_len + n
    allowed = torch.zeros(total, total, dtype=torch.bool)
    # Causal over the shared prefix.
    allowed[:prefix_len, :prefix_len] = (
        torch.arange(prefix_len).unsqueeze(1) >= torch.arange(prefix_len)
    )
    for i, node in enumerate(nodes):
        row = prefix_len + i
        allowed[row, :prefix_len] = True
        allowed[row, row] = True
        parent = node.parent
        while parent >= 0:
            allowed[row, prefix_len + parent] = True
            parent = nodes[parent].parent
    mask = torch.zeros(total, total, dtype=dtype)
    return mask.masked_fill(~allowed, torch.finfo(dtype).min)


class TreeVerifier:
    """Verify a set of candidate continuations in one target pass.

    Medusa's heads produce good marginals and a poor joint, because head ``k``
    cannot see what heads 1 through ``k-1`` proposed. Verifying a tree rather
    than a single sequence gives the joint more than one chance: take the top
    few candidates from each head, form a tree, and walk the acceptance test
    along each path until one survives.
    """

    def __init__(
        self,
        cfg: SpeculativeConfig | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        self.cfg = cfg or SpeculativeConfig()
        self.generator = generator
        self.stats = SpecStats()

    def _draw(self, probs: Tensor) -> int:
        if self.cfg.exact:
            return int(probs.argmax())
        return int(torch.multinomial(probs, 1, generator=self.generator))

    def verify(
        self,
        nodes: Sequence[TreeNode],
        root_probs: Tensor,
        node_probs: Sequence[Tensor],
        draft_probs: Sequence[Tensor],
    ) -> list[int]:
        """Descend the tree, testing every sibling before giving up on a level.

        The single-path test accepts or resamples. With several candidates at
        one position the same argument extends: try them in order, and after
        each rejection subtract the rejected proposal from the target and
        renormalize, ``p <- normalize(max(0, p - q_j))``. The residual after
        the last sibling is exactly the distribution the sequential test would
        have sampled from, so the output is still distributed as ``p`` and a
        one-candidate-per-level tree reduces to ``accept_or_resample``
        consuming the identical random draws. That reduction is what
        ``tests/test_speculative.py`` pins under a fixed seed.

        **The exactness holds only when the siblings at one level are
        independent draws from ``q``.** Medusa's top-k candidates are not:
        they are the head's most likely tokens, deliberately chosen and so
        correlated with each other. Verifying those with this descent is a
        relaxation rather than the exact scheme, and saying so is better than
        claiming a guarantee the inputs do not satisfy. Sample the siblings if
        you need the guarantee; take the top-k if you want the acceptance rate
        and can live without it.

        Args:
            nodes: The packed tree from ``build_tree``.
            root_probs: Target ``p`` at the position the first drafted token
                occupies.
            node_probs: Target ``p`` at each node, i.e. the distribution for
                the token that would follow that node.
            draft_probs: Draft ``q`` used to propose each node's token.
        """
        children: dict[int, list[int]] = {}
        for i, node in enumerate(nodes):
            children.setdefault(node.parent, []).append(i)

        out: list[int] = []
        parent, p, depth = -1, root_probs, 0
        self.stats.rounds += 1
        while True:
            kids = children.get(parent, [])
            if not kids:
                # Every drafted position on this path was accepted, so the
                # target's distribution here is already computed and free.
                out.append(self._draw(p))
                self.stats.emitted += len(out)
                return out
            residual = p
            for node_idx in kids:
                q = draft_probs[node_idx]
                token = nodes[node_idx].token
                self.stats.drafted += 1
                if self.cfg.exact:
                    # Greedy: the test degenerates to argmax agreement, and no
                    # randomness is consumed, exactly as in accept_or_resample.
                    ok = token == int(p.argmax())
                else:
                    r = torch.rand((), device=p.device, generator=self.generator)
                    ok = bool(r <= residual[token] / q[token].clamp_min(1e-10))
                if ok:
                    self.stats.observe(depth, True)
                    self.stats.accepted += 1
                    out.append(token)
                    parent, p, depth = node_idx, node_probs[node_idx], depth + 1
                    break
                self.stats.observe(depth, False)
                if not self.cfg.exact:
                    residual = (residual - q).clamp_min(0.0)
                    residual = residual / residual.sum().clamp_min(1e-10)
            else:
                # Every sibling was rejected. The residual is what is left of
                # the target after removing all of them, and sampling it is
                # what keeps the output distributed as p.
                out.append(self._draw(residual))
                self.stats.emitted += len(out)
                return out
