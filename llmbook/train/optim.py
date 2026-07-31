"""Optimizers: AdamW, Muon, Adafactor, Lion, and MuonClip.

Chapter 15 (Optimizers and Learning-Rate Schedules).

AdamW is the default and will be for a while. The reason to read the rest of
this file is that AdamW's *state* is the memory driver of pretraining: two
fp32 moments per parameter, 8 bytes each on top of the 4-byte fp32 master
copy. A 7B model needs 14 GB for weights in bf16 and 56 GB for fp32 master
weights plus moments before a single activation is allocated. That number is
the entire motivation for ZeRO (Ch20), and
:func:`optimizer_state_bytes` prints it for whatever you actually built.

Muon
    **Muon has no arXiv paper.** The primary sources are Keller Jordan's
    write-up at ``kellerjordan.github.io/posts/muon/`` and the reference
    implementation at ``github.com/KellerJordan/Muon``. Cite those; anyone
    who hands you an arXiv ID for Muon has invented it.

    The idea in one line: momentum SGD, but before applying the update,
    replace the momentum *matrix* with its nearest orthogonal matrix. A
    weight matrix's update is a matrix, and plain SGD lets one or two singular
    directions dominate it; orthogonalizing spreads the update evenly over all
    directions, which empirically lets you train with a much larger effective
    step. The orthogonalization is done with a five-step Newton-Schulz
    iteration on quintic polynomials rather than an SVD, because an SVD per
    step per matrix is not affordable and Newton-Schulz is three matmuls.

    Muon only makes sense for 2D parameters. "The nearest orthogonal matrix to
    this bias vector" is not a meaningful object, so norms, biases, the token
    embedding, and the LM head fall back to AdamW. That hybrid is not a
    compromise bolted on afterwards -- it is how Muon is defined.

MuonClip
    Kimi K2 (arXiv:2507.20534) reports training 15.5T tokens with **no loss
    spike** using MuonClip, which rescales the query and key projections
    whenever attention logits grow too large. That is an attributed claim from
    a single lab's technical report. :func:`qk_clip` here implements the
    weight-norm surrogate: it bounds ``||W_q^h|| * ||W_k^h|| / sqrt(head_dim)``
    per head, which upper-bounds the attention logit that head can produce.
    The published version measures the realized max logit instead, which is
    tighter and more expensive; the docstring on :func:`qk_clip` spells out
    the difference so you know which one you are running.

Per-Head Muon
    The Kimi K3 report (arXiv:2607.24653) proposes orthogonalizing each
    attention head's slice separately rather than the fused QKV matrix.
    Single-source, not independently reproduced: **EXPERIMENTAL**. Enabled
    with ``Muon(..., per_head_heads=n)`` on the relevant parameters.

Adafactor (arXiv:1804.04235) and Lion (arXiv:2302.06675) are here because
they are the two credible ways to cut optimizer memory without sharding:
Adafactor factors the second moment into a row vector and a column vector,
Lion keeps one momentum buffer and a sign update.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

# The quintic coefficients from the Muon reference implementation. They are
# not the coefficients that make Newton-Schulz converge fastest to exactly
# orthogonal; they are tuned so that after five steps every singular value
# lands in a band around 1. Muon does not need exact orthogonality, and
# stopping short is what makes five steps enough.
NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


@dataclass
class OptimizerConfig:
    """Which optimizer, and with what.

    Attributes:
        kind: ``adamw``, ``muon``, ``sgd``, ``adafactor``, or ``lion``.
        lr: Base learning rate for the AdamW-style path.
        betas: Adam moment decays. 0.95 for beta2 rather than 0.999 is the
            LLM convention: shorter memory tracks a fast-moving loss surface.
        eps: Adam epsilon.
        weight_decay: Decoupled weight decay, applied to matrices only.
        muon_lr: Learning rate for the orthogonalized 2D parameters. It is a
            different scale from ``lr`` because the update is normalized.
        muon_momentum: Momentum for the Muon buffer.
        ns_steps: Newton-Schulz iterations.
        qk_clip: MuonClip threshold on per-head attention logits. ``None``
            disables it.
    """

    kind: str = "adamw"
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    ns_steps: int = 5
    qk_clip: float | None = None

    def __post_init__(self) -> None:
        known = ("adamw", "muon", "sgd", "adafactor", "lion")
        if self.kind not in known:
            raise ValueError(f"unknown optimizer {self.kind!r}; have {known}")
        self.betas = (float(self.betas[0]), float(self.betas[1]))


# --------------------------------------------------------------- orthogonalize


def zeropower_via_newtonschulz5(
    G: Tensor,
    steps: int = 5,
    *,
    dtype: torch.dtype | None = torch.bfloat16,
    eps: float = 1e-7,
) -> Tensor:
    """Approximate ``U V^T`` of ``G = U S V^T``, without an SVD.

    Newton-Schulz iterates ``X <- a X + b (X X^T) X + c (X X^T)^2 X``. Applied
    to a spectrally normalized matrix it drives every singular value toward 1
    while leaving the singular *vectors* alone, which is exactly the
    orthogonal polar factor. Three matmuls per step, no decomposition, and it
    runs in bf16.

    Two details that matter:

    1. **bf16 is deliberate.** The iteration is numerically forgiving because
       it is a contraction toward a fixed band, so the low precision costs
       accuracy you were not going to use. On hardware without bf16 matmul
       support this falls back to fp32 automatically and says nothing, because
       the result is the same to well within the tolerance Muon needs.
    2. **The transpose.** The iteration works on ``X X^T``, which is
       ``rows x rows``. For a tall matrix that is the expensive orientation,
       so tall inputs are transposed first and transposed back at the end.

    Args:
        G: A 2D matrix, normally a momentum buffer.
        steps: Newton-Schulz iterations. Five is the reference value.
        dtype: Working dtype. ``None`` keeps the input dtype.
        eps: Guard on the spectral normalization for a zero gradient.

    Returns:
        A matrix the same shape as ``G`` whose singular values all sit in a
        narrow band around 1. Not exactly orthogonal -- see ``NS_COEFFS``.
    """
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 needs a 2D matrix, got {G.shape}")
    a, b, c = NS_COEFFS

    work = dtype or G.dtype
    try:
        x = G.to(work)
        # Probe the working dtype with the actual op. Some CPU and MPS builds
        # accept a bf16 tensor and then fail inside the matmul.
        _ = x[:1, :1] @ x[:1, :1].T
    except RuntimeError:  # pragma: no cover - hardware dependent
        work = torch.float32
        x = G.to(work)

    # Spectral normalization. The Frobenius norm is an upper bound on the
    # largest singular value, so dividing by it guarantees sigma_max <= 1,
    # which is the convergence basin of the iteration.
    x = x / (x.norm() + eps)

    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(max(int(steps), 0)):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.T
    return x.to(G.dtype)


def orthogonality_error(x: Tensor) -> float:
    """``||X X^T - I||_F`` for the shorter dimension. For tests and figures."""
    m = x if x.shape[0] <= x.shape[1] else x.T
    m = m.float()
    ident = torch.eye(m.shape[0], device=m.device, dtype=m.dtype)
    return float((m @ m.T - ident).norm())


# ------------------------------------------------------------------ MuonClip


@torch.no_grad()
def qk_clip(model: nn.Module, tau: float = 100.0) -> float:
    """Bound per-head attention logits by rescaling Q and K projections.

    For head ``h``, ``|q . k| <= ||W_q^h||_2 ||W_k^h||_2 ||x||^2``, so the
    product of the two per-head spectral-ish norms divided by ``sqrt(d_head)``
    is a usable proxy for the largest logit that head can emit. When the proxy
    exceeds ``tau``, both projections are scaled by ``sqrt(tau / proxy)`` --
    split evenly so neither matrix is singled out.

    This is the *weight-norm* form of MuonClip. Kimi K2 (arXiv:2507.20534)
    clips on the realized maximum logit measured during the forward pass,
    which is tighter (it accounts for the actual activation norms) and costs a
    reduction over the score matrix. Their reported result -- 15.5T tokens
    with no loss spike -- is an attributed claim about that version, not this
    one. This version is cheaper, monotone, and never fires spuriously,
    because it bounds a quantity that is genuinely an upper bound.

    Args:
        model: Any module tree containing attention modules with ``q_proj``
            and ``k_proj`` linear layers.
        tau: Logit budget per head.

    Returns:
        The largest pre-clip proxy seen, so the trainer can log it. A value
        that keeps climbing toward ``tau`` is the early warning that Ch17 is
        about.
    """
    worst = 0.0
    for module in model.modules():
        q = getattr(module, "q_proj", None)
        k = getattr(module, "k_proj", None)
        if not isinstance(q, nn.Linear) or not isinstance(k, nn.Linear):
            continue
        n_head = int(getattr(module, "n_head", 0)) or 1
        n_kv = int(getattr(module, "n_kv_head", n_head)) or n_head
        head_dim = int(getattr(module, "head_dim", q.out_features // n_head))
        if q.out_features != n_head * head_dim or k.out_features != n_kv * head_dim:
            continue
        qw = q.weight.view(n_head, head_dim, -1)
        kw = k.weight.view(n_kv, head_dim, -1)
        n_rep = max(n_head // n_kv, 1)
        qn = qw.flatten(1).norm(dim=1)
        kn = kw.flatten(1).norm(dim=1).repeat_interleave(n_rep)[:n_head]
        proxy = qn * kn / math.sqrt(head_dim)
        worst = max(worst, float(proxy.max()))
        over = proxy > tau
        if not bool(over.any()):
            continue
        # sqrt because the scale is applied to both matrices.
        gamma = torch.where(over, (tau / proxy.clamp_min(1e-12)).sqrt(), torch.ones_like(proxy))
        qw.mul_(gamma.view(-1, 1, 1))
        kv_gamma = gamma.view(n_kv, n_rep).min(dim=1).values
        kw.mul_(kv_gamma.view(-1, 1, 1))
    return worst


# ---------------------------------------------------------------------- Muon


class Muon(torch.optim.Optimizer):
    """Momentum SGD with the update matrix orthogonalized (Keller Jordan).

    Sources: ``kellerjordan.github.io/posts/muon/`` and
    ``github.com/KellerJordan/Muon``. No arXiv paper exists.

    Two kinds of parameter group live in this optimizer:

    ``use_muon=True``
        2D weight matrices. Momentum buffer, Newton-Schulz orthogonalization,
        then a step scaled by ``sqrt(max(1, rows / cols))``. That scale exists
        because the orthogonalized update has unit singular values, so its RMS
        depends only on the shape; the factor puts a wide matrix and a tall
        matrix on the same effective step size.

    ``use_muon=False``
        Everything else -- norm gains, biases, embeddings, the LM head -- run
        through a plain AdamW inside this same optimizer, so there is one
        object to checkpoint and one scheduler to attach.

    Args:
        muon_params: Parameters to orthogonalize. Must be >= 2D.
        lr: Muon learning rate. Around 0.02 is typical, far larger than an
            AdamW rate, because the update is normalized.
        momentum: Heavy-ball momentum on the raw gradient.
        nesterov: Use the Nesterov form of the lookahead.
        ns_steps: Newton-Schulz iterations.
        weight_decay: Decoupled decay on the Muon parameters.
        adamw_params: The 1D fallback parameters.
        adamw_lr, adamw_betas, adamw_eps, adamw_wd: AdamW hyperparameters for
            that fallback group.
        per_head_heads: If set, treat each Muon parameter's first dimension as
            ``per_head_heads`` stacked head slices and orthogonalize each
            separately. **EXPERIMENTAL** (Kimi K3, arXiv:2607.24653).
    """

    def __init__(
        self,
        muon_params: Iterable[Tensor],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        adamw_params: Iterable[Tensor] | None = None,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        adamw_wd: float = 0.1,
        per_head_heads: int | None = None,
    ) -> None:
        muon_list = [p for p in muon_params if p is not None]
        adamw_list = [p for p in (adamw_params or []) if p is not None]
        bad = [tuple(p.shape) for p in muon_list if p.ndim < 2]
        if bad:
            raise ValueError(f"Muon needs >=2D parameters, got shapes {bad}")
        groups: list[dict[str, Any]] = []
        if muon_list:
            groups.append(
                {
                    "params": muon_list,
                    "use_muon": True,
                    "lr": lr,
                    "momentum": momentum,
                    "nesterov": nesterov,
                    "ns_steps": ns_steps,
                    "weight_decay": weight_decay,
                    "per_head_heads": per_head_heads,
                }
            )
        if adamw_list:
            groups.append(
                {
                    "params": adamw_list,
                    "use_muon": False,
                    "lr": adamw_lr,
                    "betas": adamw_betas,
                    "eps": adamw_eps,
                    "weight_decay": adamw_wd,
                }
            )
        if not groups:
            raise ValueError("Muon got no parameters")
        super().__init__(groups, defaults={})

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("use_muon", False):
                self._muon_group(group)
            else:
                self._adamw_group(group)
        return loss

    # ------------------------------------------------------------ the paths

    def _muon_group(self, group: dict[str, Any]) -> None:
        lr = group["lr"]
        momentum = group["momentum"]
        heads = group.get("per_head_heads")
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(g)
            update = g.add(buf, alpha=momentum) if group["nesterov"] else buf

            # Conv-style parameters are flattened to (out, rest). For the
            # transformer everything is already 2D.
            flat = update.reshape(update.shape[0], -1)
            if heads:
                if flat.shape[0] % heads != 0:
                    raise ValueError(
                        f"per_head_heads={heads} does not divide {flat.shape[0]}"
                    )
                slices = flat.reshape(heads, flat.shape[0] // heads, flat.shape[1])
                ortho = torch.stack(
                    [
                        zeropower_via_newtonschulz5(s, steps=group["ns_steps"])
                        for s in slices
                    ]
                ).reshape_as(flat)
            else:
                ortho = zeropower_via_newtonschulz5(flat, steps=group["ns_steps"])

            rows, cols = flat.shape
            scale = math.sqrt(max(1.0, rows / cols))
            if group["weight_decay"]:
                p.mul_(1.0 - lr * group["weight_decay"])
            p.add_(ortho.reshape_as(p), alpha=-lr * scale)

    def _adamw_group(self, group: dict[str, Any]) -> None:
        lr, (b1, b2), eps = group["lr"], group["betas"], group["eps"]
        wd = group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            t = state["step"]
            m, v = state["exp_avg"], state["exp_avg_sq"]
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = (v / (1 - b2**t)).sqrt_().add_(eps)
            if wd:
                p.mul_(1.0 - lr * wd)
            p.addcdiv_(m / (1 - b1**t), denom, value=-lr)


# --------------------------------------------------------- memory-light pair


class Adafactor(torch.optim.Optimizer):
    """Adam with the second moment factored into row and column vectors.

    arXiv:1804.04235. For an ``m x n`` matrix, Adam stores ``m * n`` second
    moments; Adafactor stores ``m + n`` and reconstructs the estimate as their
    outer product. On a 7B model that is the difference between 28 GB and
    about 40 MB of second-moment state. The first moment is dropped entirely
    by default (``beta1=None``), which halves it again.

    What you give up: the reconstruction is a rank-1 approximation, so
    parameters whose gradient variance is genuinely not separable get a worse
    preconditioner. In practice it costs a little final loss and buys a lot of
    memory, which is why T5 was trained with it.

    Args:
        params: Parameters.
        lr: Learning rate.
        eps: ``(regularizer on the squared grad, floor on the RMS)``.
        clip_threshold: Update-RMS clip. Adafactor's own stability mechanism.
        decay_rate: Exponent of the step-dependent second-moment decay.
        beta1: Optional first moment. ``None`` means none.
        weight_decay: Decoupled decay.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        eps: tuple[float, float] = (1e-30, 1e-3),
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        beta1: float | None = None,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(
            params,
            {
                "lr": lr,
                "eps": eps,
                "clip_threshold": clip_threshold,
                "decay_rate": decay_rate,
                "beta1": beta1,
                "weight_decay": weight_decay,
            },
        )

    @staticmethod
    def _approx_sq_grad(row: Tensor, col: Tensor) -> Tensor:
        """Rank-1 reconstruction of the second moment, already inverted."""
        r = (row / row.mean(dim=-1, keepdim=True).clamp_min(1e-30)).rsqrt_().unsqueeze(-1)
        c = col.rsqrt().unsqueeze(-2)
        return r * c

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                factored = g.ndim >= 2
                if "step" not in state:
                    state["step"] = 0
                    if factored:
                        state["row"] = torch.zeros(g.shape[:-1], device=g.device)
                        state["col"] = torch.zeros(
                            g.shape[:-2] + g.shape[-1:], device=g.device
                        )
                    else:
                        state["v"] = torch.zeros_like(g)
                    if group["beta1"] is not None:
                        state["m"] = torch.zeros_like(g)
                state["step"] += 1
                t = state["step"]
                beta2t = 1.0 - t ** group["decay_rate"]
                sq = g.square() + group["eps"][0]
                if factored:
                    state["row"].mul_(beta2t).add_(sq.mean(dim=-1), alpha=1 - beta2t)
                    state["col"].mul_(beta2t).add_(sq.mean(dim=-2), alpha=1 - beta2t)
                    update = self._approx_sq_grad(state["row"], state["col"]) * g
                else:
                    state["v"].mul_(beta2t).add_(sq, alpha=1 - beta2t)
                    update = state["v"].rsqrt() * g
                # Update clipping on the RMS, not the norm: scale-free, so it
                # behaves the same for a 768x768 matrix and a 4096x4096 one.
                rms = update.square().mean().sqrt()
                update.div_((rms / group["clip_threshold"]).clamp_min(1.0))
                update.mul_(group["lr"])
                if group["beta1"] is not None:
                    state["m"].mul_(group["beta1"]).add_(update, alpha=1 - group["beta1"])
                    update = state["m"]
                if group["weight_decay"]:
                    p.mul_(1.0 - group["lr"] * group["weight_decay"])
                p.add_(-update.to(p.dtype))
        return loss


class Lion(torch.optim.Optimizer):
    """Sign-of-momentum updates, one buffer (arXiv:2302.06675).

    ``update = sign(beta1 * m + (1 - beta1) * g)``, then ``m`` is updated with
    ``beta2``. Half of AdamW's state, and because every element of the update
    has magnitude exactly ``lr``, the learning rate must be roughly 3-10x
    smaller than the AdamW one and weight decay correspondingly larger.

    The sign is also the catch: it discards gradient magnitude entirely, so
    Lion is less forgiving of a bad learning rate than AdamW is.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                update = m.mul(b1).add_(g, alpha=1 - b1).sign_()
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)
                m.mul_(b2).add_(g, alpha=1 - b2)
        return loss


# ------------------------------------------------------------------ builders


def _split_decay_groups(
    model: nn.Module, weight_decay: float
) -> list[dict[str, Any]]:
    """Matrices decay; norms, biases, and embeddings do not (Ch15)."""
    decay: list[Tensor] = []
    no_decay: list[Tensor] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 and "embed" not in name else no_decay).append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def _split_muon_params(model: nn.Module) -> tuple[list[Tensor], list[Tensor]]:
    """Which parameters Muon may orthogonalize.

    Excluded on purpose: anything 1D (no matrix structure to orthogonalize),
    the token embedding (its rows are per-token, not a linear map between two
    activation spaces), and the LM head (same argument, and it is the layer
    whose scale the loss is most sensitive to).
    """
    muon: list[Tensor] = []
    other: list[Tensor] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = p.dim() >= 2
        is_embedding = "embed" in name or name.startswith("lm_head")
        (muon if is_matrix and not is_embedding else other).append(p)
    return muon, other


def build_optimizer(model: nn.Module, cfg: OptimizerConfig) -> torch.optim.Optimizer:
    """Construct the optimizer named by ``cfg`` for ``model``.

    When ``cfg.qk_clip`` is set, a post-step hook is registered that runs
    :func:`qk_clip` after every ``optimizer.step()``. Using the hook rather
    than calling it from the trainer means the clip survives being handed to
    somebody else's training loop.

    Args:
        model: The model whose parameters are optimized.
        cfg: Optimizer configuration.

    Returns:
        A ``torch.optim.Optimizer``.
    """
    kind = cfg.kind
    if kind == "adamw":
        opt: torch.optim.Optimizer = torch.optim.AdamW(
            _split_decay_groups(model, cfg.weight_decay),
            lr=cfg.lr,
            betas=cfg.betas,
            eps=cfg.eps,
        )
    elif kind == "sgd":
        opt = torch.optim.SGD(
            _split_decay_groups(model, cfg.weight_decay),
            lr=cfg.lr,
            momentum=0.9,
            nesterov=True,
        )
    elif kind == "muon":
        muon_params, rest = _split_muon_params(model)
        opt = Muon(
            muon_params,
            lr=cfg.muon_lr,
            momentum=cfg.muon_momentum,
            ns_steps=cfg.ns_steps,
            weight_decay=cfg.weight_decay,
            adamw_params=rest,
            adamw_lr=cfg.lr,
            adamw_betas=cfg.betas,
            adamw_eps=cfg.eps,
            adamw_wd=0.0,
        )
    elif kind == "adafactor":
        opt = Adafactor(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
    elif kind == "lion":
        opt = Lion(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.lr,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
        )
    else:  # pragma: no cover - OptimizerConfig validates first
        raise ValueError(f"unknown optimizer {kind!r}")

    if cfg.qk_clip is not None:
        tau = float(cfg.qk_clip)

        def _hook(
            optimizer: torch.optim.Optimizer,
            args: Sequence[Any],
            kwargs: dict[str, Any],
        ) -> None:
            qk_clip(model, tau)

        opt.register_step_post_hook(_hook)
    return opt


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    """Bytes held in optimizer state tensors.

    This is the number that motivates ZeRO (Ch20). AdamW keeps two fp32
    moments per parameter, so the state alone is 8 bytes per parameter --
    twice the size of the fp32 weights and four times the bf16 copy. Sharding
    it across ``N`` data-parallel ranks (ZeRO-1) is the cheapest large memory
    win available, because optimizer state is touched exactly once per step
    and needs no extra communication beyond the gather you already do.

    Args:
        optimizer: Any optimizer, after at least one ``step()``. Before the
            first step most optimizers have allocated nothing and this
            correctly returns 0.

    Returns:
        Total bytes across every tensor in ``optimizer.state``.
    """
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, Tensor):
                total += value.numel() * value.element_size()
    return total


__all__ = [
    "NS_COEFFS",
    "Adafactor",
    "Lion",
    "Muon",
    "OptimizerConfig",
    "build_optimizer",
    "optimizer_state_bytes",
    "orthogonality_error",
    "qk_clip",
    "zeropower_via_newtonschulz5",
]
