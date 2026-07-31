"""Pruning: scoring, masking, and removal that actually shrinks tensors.

Chapter 40 (Pruning and Sparsity).

The chapter's own conclusion, stated first because it decides how to spend the
week: 2:4 semi-structured sparsity is a 1.78x byte reduction against 4-bit
quantization's 3.76x, on any hardware you can buy, before anyone measures an
accuracy number. If you have one model to ship, quantize it.

Pruning earns its place for four things quantization cannot do. It changes
*shapes*, so a kernel that demands eight heads or a latency budget that
demands twenty layers has exactly one instrument. It composes with
quantization, so the byte reductions multiply. It produces the draft model
Chapter 41 needs, because a depth-pruned copy of the target inherits the
target's idiom and agreement is what a drafter is graded on. And in a sparse
mixture of experts it removes bytes without changing per-token FLOPs, because
unselected experts cost memory and no arithmetic.

Organized as three independently useful stages, kept separate on purpose:

``scoring``
    ``magnitude_score`` is the isotropic-Hessian special case of the Optimal
    Brain Damage criterion, ``0.5 H_ii w_i**2``. ``activation_score`` weights
    magnitude by the input channel's norm, which is the same salience
    observation AWQ makes in Chapter 38 and it transfers unchanged.

``masking``
    ``unstructured_mask`` (global ranking with a per-layer floor),
    ``two_four_mask`` and the general ``n_m_mask``, and ``channel_scores``
    for whole-unit ranking.

``removal``
    The part people skip. ``prune_ffn_channels`` and ``prune_kv_heads``
    physically shrink the tensors, which is the only granularity that is
    faster unconditionally.

Sources: Optimal Brain Damage (LeCun et al., NIPS 1989), Optimal Brain Surgeon
(Hassibi and Stork, NIPS 1992), the salience observation from AWQ
(arXiv:2306.00978) and SmoothQuant (arXiv:2211.10438), and NVIDIA's A100
architecture whitepaper for the 2:4 pattern and its two-bit-per-value
metadata.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

# BF16 bytes. The 2:4 arithmetic in the chapter's hook is stated in these
# units and is worth being able to recompute from the code.
BF16_BITS = 16
NM_METADATA_BITS = 2


# ---------------------------------------------------------------- scoring


def magnitude_score(w: Tensor) -> Tensor:
    """``|w|``. One line, no data, no backward pass, no calibration set.

    The derivation is a second-order expansion of the loss around a converged
    minimum: the gradient term vanishes, leaving ``0.5 H_ii w_i**2``. Treat
    the Hessian as isotropic and the score collapses to ``w_i**2``, and
    ranking by that is ranking by magnitude.

    That derivation is also the critique. Isotropy is wrong in a specific,
    fixable way, which is what ``activation_score`` fixes.
    """
    return w.abs()                                    # (out, in)


def activation_score(w: Tensor, x: Tensor) -> Tensor:
    """``|W_ji| * ||x_i||_2``, the activation-aware criterion.

    The curvature along a weight's axis depends on how large the input it
    multiplies typically is. A modest weight multiplying a channel whose
    activations are consistently enormous does more work than a large weight
    multiplying a channel that is usually near zero.

    Args:
        w: ``(out, in)`` weights.
        x: ``(n, in)`` calibration activations.
    """
    norms = x.float().pow(2).sum(dim=0).sqrt()        # (in,)
    return w.abs() * norms.unsqueeze(0)               # (out, in)


# ---------------------------------------------------------------- masking


def unstructured_mask(
    scores: dict[str, Tensor], sparsity: float, floor: float = 0.5
) -> dict[str, Tensor]:
    """Global ranking with a per-layer floor. Returns ``name -> keep mask``.

    Global is more principled than a per-layer threshold and, applied naively,
    is a trap: weight magnitudes differ systematically between layers, so one
    cut across the pooled scores can empty one layer almost entirely while
    barely touching another. ``floor`` caps how sparse any single layer is
    allowed to become. Set it, or discover it the hard way when layer 3
    disappears.

    Args:
        scores: Per-layer saliency, each shaped like its weights.
        sparsity: Fraction of weights to remove overall.
        floor: Maximum sparsity any single layer may reach.
    """
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    pooled = torch.cat([s.reshape(-1) for s in scores.values()])
    k = int(sparsity * pooled.numel())
    if k == 0:
        return {name: torch.ones_like(s, dtype=torch.bool) for name, s in scores.items()}
    threshold = torch.kthvalue(pooled, k).values

    masks: dict[str, Tensor] = {}
    for name, s in scores.items():
        keep = s > threshold                          # same shape as w
        removed = float((~keep).float().mean())
        if removed > floor:
            # This layer hit the floor. Re-cut it locally at exactly `floor`
            # so a systematically small layer cannot be deleted by a global
            # threshold it never had a chance against.
            n_drop = int(floor * s.numel())
            local = torch.kthvalue(s.reshape(-1), max(n_drop, 1)).values
            keep = s > local
        masks[name] = keep
    return masks


def two_four_mask(w: Tensor, score: Tensor) -> Tensor:
    """Keep the 2 highest-scoring of every 4 along the input axis."""
    out, k = w.shape                            # (out, in)
    assert k % 4 == 0, "in-features must be a multiple of 4"
    s = score.reshape(out, k // 4, 4)           # (out, k/4, 4)
    keep = s.topk(2, dim=-1).indices            # (out, k/4, 2)
    mask = torch.zeros_like(s, dtype=torch.bool)
    mask.scatter_(-1, keep, True)
    return mask.reshape(out, k)                 # (out, in)


def n_m_mask(w: Tensor, score: Tensor, n: int = 2, m: int = 4) -> Tensor:
    """The general N:M pattern. ``two_four_mask`` is the case with silicon.

    The ``score`` argument is the separation that matters: the mask's *shape*
    is dictated by the hardware, and the mask's *content* by whatever saliency
    you believe in. Passing ``w.abs()`` gives magnitude pruning and passing
    the activation-aware score gives the better version, with no change to the
    pattern logic.
    """
    out, k = w.shape                                  # (out, in)
    if k % m:
        raise ValueError(f"in-features {k} is not a multiple of M={m}")
    if not 0 < n <= m:
        raise ValueError(f"N must satisfy 0 < N <= M, got {n}:{m}")
    s = score.reshape(out, k // m, m)                 # (out, k/M, M)
    keep = s.topk(n, dim=-1).indices                  # (out, k/M, N)
    mask = torch.zeros_like(s, dtype=torch.bool)
    mask.scatter_(-1, keep, True)
    return mask.reshape(out, k)                       # (out, in)


def nm_bytes_ratio(n: int = 2, m: int = 4, value_bits: int = BF16_BITS) -> float:
    """Storage of an N:M tensor against dense, metadata included.

    Four BF16 values are 64 bits. Two surviving values plus two bits of
    position metadata each are 36 bits. The ratio is 0.5625, so the bandwidth
    win is 1.78x, not 2x — which is the number that has to be set beside
    4-bit quantization's 3.76x before deciding what to try first.
    """
    dense = m * value_bits
    sparse = n * (value_bits + NM_METADATA_BITS)
    return sparse / dense


def channel_scores(score: Tensor, axis: int = 0) -> Tensor:
    """Reduce a weight score to one number per whole unit.

    ``axis=0`` ranks input channels (columns), ``axis=1`` ranks output
    channels (rows). The L2 reduction rather than a sum, because a channel
    with one enormous weight and the rest near zero is not as important as its
    total suggests.
    """
    return score.float().pow(2).sum(dim=axis).sqrt()  # (in,) or (out,)


def measure_sparsity(tensors: dict[str, Tensor]) -> dict[str, float]:
    """Measured sparsity per tensor. Never trust the ratio you asked for."""
    return {
        name: float((t == 0).float().mean()) for name, t in tensors.items()
    }


# ------------------------------------------------------ mask re-application


@dataclass
class MaskSet:
    """Masks plus the hook that keeps them true through an optimizer.

    If pruned weights are merely zeroed rather than removed, an optimizer with
    momentum or weight decay will happily make them nonzero again, and a run
    that ends at 43% sparsity instead of 50% has invalidated everything
    downstream. Re-apply after *every* step, and log the measured sparsity
    each epoch rather than assuming it.
    """

    masks: dict[str, Tensor] = field(default_factory=dict)

    def add(self, name: str, mask: Tensor) -> None:
        self.masks[name] = mask

    @torch.no_grad()
    def apply(self, model: nn.Module) -> None:
        params = dict(model.named_parameters())
        for name, mask in self.masks.items():
            param = params.get(name)
            if param is None:
                raise KeyError(f"no parameter named {name!r} to re-mask")
            param.mul_(mask.to(param.dtype))

    def sparsity(self, model: nn.Module) -> dict[str, float]:
        params = dict(model.named_parameters())
        return measure_sparsity(
            {name: params[name].data for name in self.masks if name in params}
        )

    def overall_sparsity(self, model: nn.Module) -> float:
        params = dict(model.named_parameters())
        zeros = total = 0
        for name in self.masks:
            p = params[name].data
            zeros += int((p == 0).sum())
            total += p.numel()
        return zeros / total if total else 0.0


# ------------------------------------------------------------ structured


def shrink_out(linear: nn.Linear, idx: Tensor) -> nn.Linear:
    """Keep only rows ``idx`` of a linear layer's output. Tensors get smaller."""
    kept = nn.Linear(linear.in_features, int(idx.numel()), bias=linear.bias is not None)
    kept.weight.data = linear.weight.data[idx].clone()          # (kept, in)
    if linear.bias is not None and kept.bias is not None:
        kept.bias.data = linear.bias.data[idx].clone()          # (kept,)
    return kept.to(linear.weight.device)


def shrink_in(linear: nn.Linear, idx: Tensor) -> nn.Linear:
    """Keep only columns ``idx`` of a linear layer's input."""
    kept = nn.Linear(int(idx.numel()), linear.out_features, bias=linear.bias is not None)
    kept.weight.data = linear.weight.data[:, idx].clone()       # (out, kept)
    if linear.bias is not None and kept.bias is not None:
        kept.bias.data = linear.bias.data.clone()               # (out,)
    return kept.to(linear.weight.device)


def prune_ffn_channels(block: nn.Module, keep: Tensor) -> None:
    """Physically shrink an MLP's hidden dimension in place.

    Three tensors have to move together: the gate and up projections lose
    output rows, the down projection loses the matching input columns, and the
    recorded hidden width has to be updated or the next checkpoint load fails
    with a shape mismatch that takes an hour to trace.

    Chapter 40 prints this against a model whose projections are named
    ``w_gate``/``w_up``/``w_down`` with a mutable ``cfg.ffn_hidden``. This
    repository's ``SwiGLU`` names them ``gate_proj``/``up_proj``/``down_proj``,
    and ``GPTConfig.hidden_dim`` is a derived property that cannot be
    assigned, so the truthful width is recorded on the module and mirrored
    into ``config.meta``, which is the provenance dict checkpoints already
    carry. A plain ``gelu`` MLP has no gate and is handled too.
    """
    idx = keep.nonzero(as_tuple=True)[0]              # (kept,)
    if idx.numel() == 0:
        raise ValueError("refusing to remove every hidden channel")
    mlp = block.mlp
    if hasattr(mlp, "gate_proj"):
        mlp.gate_proj = shrink_out(mlp.gate_proj, idx)
    mlp.up_proj = shrink_out(mlp.up_proj, idx)
    mlp.down_proj = shrink_in(mlp.down_proj, idx)
    mlp.hidden_dim = int(idx.numel())                 # keep the module truthful
    cfg = getattr(block, "config", None)
    if cfg is not None and hasattr(cfg, "meta"):
        pruned = cfg.meta.setdefault("pruned_ffn_hidden", {})
        pruned[str(getattr(block, "layer_idx", 0))] = int(idx.numel())


def prune_kv_heads(attn: nn.Module, keep_kv: Tensor) -> None:
    """Remove key-value heads, and the query heads grouped onto them.

    The one structured cut with a second payoff: removing a key-value head
    shrinks the KV cache proportionally, and Chapter 35 showed the cache, not
    the weights, is often the binding constraint at long context. A model with
    a third of its KV heads removed reads a third less cache per decode step
    forever after. That is a lever quantization does not offer.

    With grouped-query attention the index sets are coupled — dropping a KV
    head drops its whole group of query heads — so the two index tensors are
    derived from one another rather than chosen independently.
    """
    kv_idx = keep_kv.nonzero(as_tuple=True)[0]        # (kept_kv,)
    n_rep = attn.n_head // attn.n_kv_head
    hd = attn.head_dim
    if kv_idx.numel() == 0:
        raise ValueError("refusing to remove every key-value head")

    q_heads = torch.cat([kv_idx * n_rep + r for r in range(n_rep)]).sort().values
    q_rows = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in q_heads])
    kv_rows = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in kv_idx])

    attn.q_proj = shrink_out(attn.q_proj, q_rows)
    attn.k_proj = shrink_out(attn.k_proj, kv_rows)
    attn.v_proj = shrink_out(attn.v_proj, kv_rows)
    attn.o_proj = shrink_in(attn.o_proj, q_rows)

    attn.n_head = int(q_heads.numel())
    attn.n_kv_head = int(kv_idx.numel())
    attn.n_rep = attn.n_head // attn.n_kv_head
    # A head count that no longer divides is a crash at the first forward
    # pass, not a slow degradation, so assert it here where the cause is
    # still visible.
    if attn.n_head % attn.n_kv_head:
        raise ValueError(
            f"after pruning, n_head ({attn.n_head}) is not divisible by "
            f"n_kv_head ({attn.n_kv_head})"
        )


def drop_layers(blocks: nn.ModuleList, drop: Iterable[int]) -> nn.ModuleList:
    """Remove whole blocks. Maximum coarseness, largest quality risk.

    Removing width degrades a computation; removing depth deletes one and
    desynchronizes the rest, because every downstream block was trained
    conditioned on the deleted block's write to the residual stream. The
    payoff is proportionally fewer sequential kernel launches per decode step
    and a proportionally smaller KV cache, which is why depth is what you cut
    when latency rather than quality is the binding constraint.
    """
    drop_set = set(drop)
    kept = [b for i, b in enumerate(blocks) if i not in drop_set]
    for new_idx, block in enumerate(kept):
        if hasattr(block, "layer_idx"):
            block.layer_idx = new_idx
        if hasattr(block, "attn") and hasattr(block.attn, "layer_idx"):
            block.attn.layer_idx = new_idx
    return nn.ModuleList(kept)


def layer_importance(blocks: Sequence[nn.Module], x: Tensor, **kw: Any) -> Tensor:
    """Rank blocks by how much they change the residual stream.

    A block whose output is nearly orthogonal to nothing — that is, whose
    write is tiny relative to what it read — is the cheapest one to delete.
    Returns one score per block; low means droppable.
    """
    scores = []
    h = x
    with torch.no_grad():
        for block in blocks:
            out = block(h, **kw)
            nxt = out[0] if isinstance(out, tuple) else out
            delta = (nxt - h).float().pow(2).mean().sqrt()
            base = h.float().pow(2).mean().sqrt().clamp_min(1e-8)
            scores.append(delta / base)
            h = nxt
    return torch.stack(scores)                        # (n_blocks,)


# --------------------------------------------------------------- reporting


@dataclass
class PruneReport:
    """The three numbers a pruning result needs to be interpretable.

    A published post-recovery score on its own is not describing the pruning
    method; it is describing the method plus an unstated amount of training.
    Two such numbers are not comparable unless both recovery budgets are
    stated, so all three fields here are required rather than optional.
    """

    granularity: str
    sparsity: float
    post_prune_score: float
    recovery_tokens: int
    post_recovery_score: float
    measured_sparsity: dict[str, float] = field(default_factory=dict)
    eval_config_hash: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "granularity": self.granularity,
            "sparsity": self.sparsity,
            "post_prune_score": self.post_prune_score,
            "recovery_tokens": self.recovery_tokens,
            "post_recovery_score": self.post_recovery_score,
            "recovery_gain": self.post_recovery_score - self.post_prune_score,
            "measured_sparsity": self.measured_sparsity,
            "eval_config": self.eval_config_hash,
        }


# ------------------------------------------------------------- the CLI driver


def benchmark_pattern(pattern: str = "2:4", device: Any = None) -> str:
    """Microbenchmark one GEMM dense against the pattern, on this device.

    Run this on your own card *before* pruning a whole model, not after.
    Whether 2:4 helps you at all is a hardware question, and the honest answer
    on a CPU or a pre-Ampere GPU is that it does not: the zeros go through the
    same dense kernel and cost exactly what any other number costs. Seeing the
    ratio come back at 1.0 here is the chapter's point, not a broken
    benchmark.
    """
    import time as _time

    n, m = (2, 4) if pattern in ("2:4", "24") else (1, 4)
    dev = torch.device(device or "cpu")
    size = 1024
    torch.manual_seed(0)
    a = torch.randn(size, size, device=dev)
    b = torch.randn(size, size, device=dev)
    mask = n_m_mask(b, b.abs(), n, m)
    sparse = b * mask

    def timed(rhs: Tensor) -> float:
        for _ in range(3):
            a @ rhs
        t0 = _time.perf_counter()
        for _ in range(20):
            a @ rhs
        return (_time.perf_counter() - t0) / 20 * 1e3

    dense_ms, sparse_ms = timed(b), timed(sparse)
    accelerated = torch.cuda.is_available() and dev.type == "cuda"
    lines = [
        f"pattern          {n}:{m}",
        f"device           {dev}",
        f"shape            {size}x{size} @ {size}x{size}",
        f"dense            {dense_ms:.3f} ms",
        f"masked dense     {sparse_ms:.3f} ms",
        f"speed-up         {dense_ms / max(sparse_ms, 1e-9):.3f}x",
        f"byte ratio       {nm_bytes_ratio(n, m):.4f} "
        f"({1 / nm_bytes_ratio(n, m):.2f}x bandwidth, metadata included)",
    ]
    if not accelerated:
        lines.append(
            "NOTE             no sparse tensor cores in this path, so the "
            "speed-up is 1.0 by construction; the zeros are being multiplied"
        )
    lines.append(
        "COMPARE          4-bit weights at group 128 are 4.25/16 = 0.266, a "
        "3.76x byte reduction, which is why quantization comes first"
    )
    return "\n".join(lines)


def run(
    cfg: dict[str, Any], recover: bool = False, dry_run: bool = False
) -> str:
    """What ``scripts/prune.py`` calls. Writes ``prune_report.json``.

    Runs score, mask, remove, recover, and evaluate as one pipeline, and
    writes all three numbers from the reporting discipline. A post-recovery
    score on its own describes the pruning method plus an unstated amount of
    training, and two such numbers are not comparable.
    """
    import copy
    import json as _json
    from pathlib import Path

    from llmbook.optimize.recover import (
        RecoveryConfig,
        RecoveryRecord,
        teacher_state_hash,
    )
    from llmbook.optimize.recover import recover as run_recovery
    from llmbook.serve.engine import load_model

    model, _tokenizer = load_model(cfg.get("checkpoint"), cfg.get("config"))
    teacher = copy.deepcopy(model).eval()
    sparsity = float(cfg.get("sparsity", 0.5))
    pattern = str(cfg.get("pattern", "unstructured"))
    score_kind = str(cfg.get("score", "magnitude"))
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)

    targets = {
        name: param
        for name, param in model.named_parameters()
        if param.dim() == 2 and "embed" not in name and "lm_head" not in name
    }
    if not targets:
        return "nothing to prune: no eligible 2-D parameters"

    scores = {name: magnitude_score(p.data) for name, p in targets.items()}
    if score_kind == "activation":
        # The activation-aware score needs a forward pass; without a
        # calibration corpus wired in here it would be magnitude wearing a
        # different name, so say so rather than silently degrading.
        return (
            "activation scoring needs a calibration corpus; pass "
            "--calibration and see llmbook.optimize.prune.activation_score"
        )

    masks = MaskSet()
    if pattern in ("2:4", "24", "1:4", "14"):
        n = 2 if pattern.startswith("2") else 1
        for name, param in targets.items():
            masks.add(name, n_m_mask(param.data, scores[name], n, 4))
    else:
        for name, mask in unstructured_mask(
            scores, sparsity, float(cfg.get("floor", 0.7))
        ).items():
            masks.add(name, mask)

    if dry_run:
        planned = {
            name: 1.0 - float(mask.float().mean())
            for name, mask in masks.masks.items()
        }
        worst = max(planned.items(), key=lambda kv: kv[1])
        return "\n".join(
            [
                f"pattern          {pattern}",
                f"tensors          {len(planned)}",
                f"mean sparsity    {sum(planned.values()) / len(planned):.4f}",
                f"most sparse      {worst[0]} at {worst[1]:.4f}",
                "dry run: nothing written",
            ]
        )

    masks.apply(model)
    post_prune = _agreement(model, teacher, seed)

    record: RecoveryRecord | None = None
    post_recovery = post_prune
    tokens = 0
    if recover:
        steps = int(cfg.get("recover_steps", 50))
        batch = torch.randint(
            0, model.config.vocab_size, (2, min(32, model.config.block_size))
        )
        rec_cfg = RecoveryConfig(
            data_mixture=str(cfg.get("calibration") or "random-ids"),
            token_budget=int(cfg.get("recover_tokens", steps * batch.numel())),
            lr=float(cfg.get("recover_lr", 1e-4)),
            log_every=max(steps // 5, 1),
        )
        trace = run_recovery(
            model, teacher, [(batch, batch)] * steps, masks, rec_cfg
        )
        record = RecoveryRecord(rec_cfg, teacher_state_hash(teacher), trace)
        post_recovery = _agreement(model, teacher, seed)
        tokens = trace[-1].tokens if trace else 0

    report = PruneReport(
        granularity=pattern,
        sparsity=masks.overall_sparsity(model),
        post_prune_score=post_prune,
        recovery_tokens=tokens,
        post_recovery_score=post_recovery,
        measured_sparsity=masks.sparsity(model),
        eval_config_hash=str(cfg.get("eval_config_hash", "unset")),
    )
    payload = report.as_dict()
    if record is not None:
        payload |= record.as_dict()

    out = Path(cfg.get("out") or "out/pruned")
    out.mkdir(parents=True, exist_ok=True)
    (out / "prune_report.json").write_text(
        _json.dumps(payload, indent=2, default=str) + "\n"
    )
    model.save_pretrained(out)

    return "\n".join(
        [
            f"pattern          {pattern}",
            f"measured sparsity {report.sparsity:.4f}",
            f"post-prune       {post_prune:.6f}  (teacher disagreement, nats)",
            f"recovery tokens  {tokens}",
            f"post-recovery    {post_recovery:.6f}",
            f"recovery gain    {post_prune - post_recovery:+.6f}",
            f"wrote            {out / 'prune_report.json'}",
        ]
    )


def _agreement(student: nn.Module, teacher: nn.Module, seed: int) -> float:
    """Disagreement with the unpruned parent, in nats. Lower is better.

    Used instead of a downstream score because at the scales this pipeline
    runs on a laptop, a benchmark number would be noise, and reporting noise
    as a pruning result is exactly what the three-number discipline exists to
    stop.
    """
    from llmbook.optimize.recover import distillation_loss

    torch.manual_seed(seed)
    ids = torch.randint(
        0, student.config.vocab_size, (2, min(32, student.config.block_size))
    )
    with torch.no_grad():
        s = student(ids).logits.reshape(-1, student.config.vocab_size)
        t = teacher(ids).logits.reshape(-1, teacher.config.vocab_size)
    return float(distillation_loss(s, t, 2.0))
