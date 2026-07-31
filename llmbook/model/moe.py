"""Sparse mixture of experts with top-k routing.

Chapter 44 (Mixture-of-Experts).

The bargain: add parameters without adding FLOPs by routing each token to
``top_k`` of ``n_expert`` feed-forward networks. The cost is that routing is a
discrete decision made by a linear layer trained only through the gate
weights, and it collapses onto a few popular experts unless something stops
it.

Two balancing strategies are implemented:

Auxiliary loss
    The classic Switch-Transformer term, ``n_expert * sum(f_i * P_i)``, where
    ``f_i`` is the fraction of tokens routed to expert ``i`` and ``P_i`` the
    mean router probability for it. It works, but it competes with the
    language-modelling loss for gradient.

Auxiliary-loss-free bias balancing  **[EMERGING]**
    DeepSeek-V3 (arXiv:2412.19437) adds a per-expert bias to the routing
    *scores used for selection only*, and updates it with a gradient-free
    sign step: overloaded experts get their bias pushed down, starved ones up.
    The gate value multiplying the expert output stays the unbiased one, so
    balancing never distorts the forward function. Kimi K3's Quantile
    Balancing is a refinement of the same idea and is **EXPERIMENTAL**.

``tests/test_moe.py`` checks that top-k selects exactly k experts, that every
token's contribution survives dispatch and combine, and that the bias update
drives a deliberately imbalanced router back toward uniform.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from llmbook.model.config import GPTConfig
from llmbook.model.mlp import build_mlp


@dataclass
class RouterOutput:
    """What the router decided, kept as data so tests can inspect it."""

    weights: Tensor  # (B*T, top_k) combine weights, sum to 1 per token
    indices: Tensor  # (B*T, top_k) expert ids
    probs: Tensor  # (B*T, n_expert) full softmax, for the aux loss
    aux_loss: Tensor  # scalar; zero when aux-free balancing is on
    load: Tensor  # (n_expert,) token count per expert this step


class TopKRouter(nn.Module):
    """Linear router with top-k selection and load balancing."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_expert = config.moe_n_expert
        self.top_k = config.moe_top_k
        self.aux_free = config.moe_aux_free
        self.aux_coef = config.moe_aux_loss_coef
        self.bias_rate = config.moe_bias_update_rate
        self.gate = nn.Linear(config.n_embd, self.n_expert, bias=False)
        # Selection-only bias. A buffer, not a parameter: it is updated by a
        # sign rule, never by the optimizer.
        self.register_buffer("expert_bias", torch.zeros(self.n_expert))

    def forward(self, x: Tensor) -> RouterOutput:
        """Route flat tokens ``(N, d)`` to experts."""
        logits = self.gate(x.float())
        probs = torch.softmax(logits, dim=-1)

        scores = probs + self.expert_bias if self.aux_free else probs
        _, indices = torch.topk(scores, self.top_k, dim=-1)
        # Combine weights always come from the *unbiased* probabilities.
        weights = probs.gather(-1, indices)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        load = torch.zeros(self.n_expert, device=x.device, dtype=probs.dtype)
        load.scatter_add_(
            0, indices.reshape(-1), torch.ones_like(indices.reshape(-1), dtype=probs.dtype)
        )

        if self.aux_free:
            aux = torch.zeros((), device=x.device, dtype=probs.dtype)
        else:
            n_tokens = x.shape[0]
            frac = load / (n_tokens * self.top_k)
            mean_prob = probs.mean(dim=0)
            aux = self.aux_coef * self.n_expert * (frac * mean_prob).sum()

        return RouterOutput(
            weights=weights.type_as(x),
            indices=indices,
            probs=probs,
            aux_loss=aux,
            load=load,
        )

    @torch.no_grad()
    def update_bias(self, load: Tensor) -> None:
        """Gradient-free balancing step (DeepSeek-V3).

        Experts above the mean load get pushed down by a fixed step, experts
        below get pushed up. The magnitude never depends on how far off they
        are, which is what keeps it from oscillating.
        """
        if not self.aux_free:
            return
        target = load.mean()
        err = target - load
        self.expert_bias += self.bias_rate * torch.sign(err).to(
            self.expert_bias.dtype
        )

    @torch.no_grad()
    def update_bias_quantile(self, load: Tensor, q: float = 0.5) -> None:
        """Quantile Balancing. **EXPERIMENTAL** (Kimi K3, arXiv:2607.24653).

        Sets the reference point from a quantile of the load distribution
        rather than its mean, which the report argues is more robust when a
        few experts are extreme outliers. Single-source; provided so readers
        can compare it against the mean rule on their own runs.
        """
        if not self.aux_free:
            return
        target = torch.quantile(load.float(), q)
        err = target - load
        self.expert_bias += self.bias_rate * torch.sign(err).to(
            self.expert_bias.dtype
        )


class MoE(nn.Module):
    """Sparse MoE layer: router, routed experts, and optional shared experts.

    Shared experts (DeepSeekMoE, arXiv:2401.06066) run for every token and
    absorb the knowledge that all tokens need, which frees the routed experts
    to specialize instead of each relearning the common case.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.n_expert = config.moe_n_expert
        self.n_shared = config.moe_n_shared
        self.top_k = config.moe_top_k
        self.router = TopKRouter(config)
        self.experts = nn.ModuleList(
            [build_mlp(config) for _ in range(self.n_expert)]
        )
        self.shared_experts = nn.ModuleList(
            [build_mlp(config) for _ in range(self.n_shared)]
        )
        self.last_router_output: RouterOutput | None = None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Returns ``(output, aux_loss)``. ``aux_loss`` is a scalar tensor."""
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        route = self.router(flat)
        self.last_router_output = route

        out = torch.zeros_like(flat)
        # Dispatch: gather the tokens for each expert, run it once on the
        # whole group, scatter the weighted result back. This is the shape of
        # the all-to-all in expert-parallel training (Ch19), done locally.
        for e, expert in enumerate(self.experts):
            hit = route.indices == e  # (N, top_k)
            if not hit.any():
                continue
            token_idx, slot_idx = hit.nonzero(as_tuple=True)
            tokens = flat.index_select(0, token_idx)
            w = route.weights[token_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, (expert(tokens) * w).to(out.dtype))

        for expert in self.shared_experts:
            out = out + expert(flat)

        return out.reshape(b, t, d), route.aux_loss

    @torch.no_grad()
    def balance_step(self) -> None:
        """Apply the aux-free bias update from the last forward pass."""
        if self.last_router_output is not None:
            self.router.update_bias(self.last_router_output.load)

    def expert_utilization(self) -> Tensor:
        """Fraction of routed slots each expert received, last forward."""
        if self.last_router_output is None:
            return torch.zeros(self.n_expert)
        load = self.last_router_output.load
        return load / load.sum().clamp_min(1.0)


def moe_layers(model: nn.Module) -> list[MoE]:
    """Every MoE layer in a model, for the trainer's balance step."""
    return [m for m in model.modules() if isinstance(m, MoE)]


def balance_all(model: nn.Module) -> None:
    """Run the aux-free bias update on every MoE layer.

    The trainer calls this once per optimizer step, after ``backward`` and
    before the next forward, so the bias reflects the load actually seen.
    """
    for layer in moe_layers(model):
        layer.balance_step()


def load_balance_cv(model: nn.Module) -> float:
    """Coefficient of variation of expert load, averaged over MoE layers.

    0.0 is perfectly uniform. Above ~0.5 and the router has collapsed; this is
    the single number worth putting on the training dashboard for an MoE run.
    """
    layers = moe_layers(model)
    if not layers:
        return 0.0
    cvs = []
    for layer in layers:
        if layer.last_router_output is None:
            continue
        load = layer.last_router_output.load.float()
        mean = load.mean()
        if mean > 0:
            cvs.append((load.std(unbiased=False) / mean).item())
    return sum(cvs) / len(cvs) if cvs else 0.0


__all__ = [
    "MoE",
    "RouterOutput",
    "TopKRouter",
    "balance_all",
    "load_balance_cv",
    "moe_layers",
]
