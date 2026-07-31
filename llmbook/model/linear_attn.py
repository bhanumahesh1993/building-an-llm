"""Gated linear attention with the delta rule, recurrent and chunkwise.

Chapter 49 (Emerging Architectures).

Softmax attention keeps every past key, so its state grows without bound.
Linear attention replaces the exponential similarity with one that factorizes,
``s(q, k) = phi(q) . phi(k)``, and associativity then collapses the whole
prefix into a single ``(d_k, d_v)`` matrix that is updated once per token. The
state stops growing; exact retrieval is what you pay for it.

Three refinements, all of which the frontier variants use together:

``decay``
    ``S_i = g_i * S_{i-1} + ...`` bounds how many items are in superposition.
    Channel-wise ``g`` gives each key dimension its own memory horizon, which
    is the change Kimi Delta Attention reports over scalar-gated variants
    (Kimi Team, "Kimi Linear", arXiv:2510.26692).

``gating``
    ``g`` is a function of the input, which is the selectivity insight Mamba
    applied to a state-space recurrence (Gu and Dao, arXiv:2312.00752).

``the delta rule``
    Additive writes never overwrite, so a repeated key accumulates instead of
    updating. One gradient step on ``0.5 * ||S^T k_i - v_i||^2`` per token
    gives ``S_i = (I - beta_i k_i k_i^T) Diag(g_i) S_{i-1} + beta_i k_i v_i^T``
    — remove what the key already retrieves, then write the new value.

Two implementations of that recurrence live here.
``gated_delta_recurrent`` is the definition: ``T`` sequential steps, slow,
obviously correct, and the reference. ``gated_delta_chunkwise`` computes the
same function with ``T / chunk`` sequential steps and dense matmuls in
between, which is FlashAttention's tiling idea applied to a recurrence.

``tests/test_linear_attn.py::test_chunkwise_equals_recurrent`` is the contract.
An optimized linear-attention path that does not match its own reference is
the most common failure in this area, and it breaks silently: the loss barely
moves, and the deployed model produces different text.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

DecayParam = Literal["softplus", "sigmoid"]

# Floor for log(g). Zero decay is representable as a gate output but not as a
# logarithm, and a single -inf poisons the whole cumulative sum for a channel.
LOG_G_FLOOR = 1e-20


# --------------------------------------------------------------- reference


def gated_delta_recurrent(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor
) -> Tensor:
    """Reference implementation. O(T) sequential steps, no tiling.

    q, k: (B, H, T, dk)  v: (B, H, T, dv)
    g: (B, H, T, dk) channel-wise decay in (0, 1]
    beta: (B, H, T, 1) write strength
    """
    b, h, t, dk = q.shape
    s = q.new_zeros(b, h, dk, v.shape[-1])          # (B,H,dk,dv)
    out = []
    for i in range(t):
        ki, vi = k[:, :, i], v[:, :, i]             # (B,H,dk),(B,H,dv)
        s = s * g[:, :, i].unsqueeze(-1)            # channel-wise decay
        err = vi - torch.einsum("bhd,bhdv->bhv", ki, s)
        s = s + beta[:, :, i].unsqueeze(-1) * torch.einsum(
            "bhd,bhv->bhdv", ki, err)               # delta-rule write
        out.append(torch.einsum("bhd,bhdv->bhv", q[:, :, i], s))
    return torch.stack(out, dim=2)                  # (B,H,T,dv)


# --------------------------------------------------------------- chunkwise


def init_state(q: Tensor, v: Tensor) -> Tensor:
    """The zero state a sequence starts from. ``(B, H, dk, dv)``."""
    b, h, _, dk = q.shape
    return q.new_zeros(b, h, dk, v.shape[-1])       # (B,H,dk,dv)


def chunks(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, chunk: int
) -> Iterator[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
    """Slice the five inputs along time into aligned chunks of ``chunk``.

    The last chunk is short rather than padded. Padding with a decay of 1 and
    a write strength of 0 would also be correct, and it is what a fused kernel
    does to keep the tile shape fixed; here the short chunk is clearer.
    """
    t = q.shape[2]
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        yield (
            q[:, :, start:end],                     # (B,H,C,dk)
            k[:, :, start:end],                     # (B,H,C,dk)
            v[:, :, start:end],                     # (B,H,C,dv)
            g[:, :, start:end],                     # (B,H,C,dk)
            beta[:, :, start:end],                  # (B,H,C,1)
        )


def _relative_decay(log_cum: Tensor) -> Tensor:
    """``rel[..., i, j, d] = prod_{t=j+1..i} g_t[d]`` for ``j <= i``, else 0.

    This is deliberately *not* computed as ``cum[i] / cum[j]``, which is what
    the chapter's sketch shows and what a production kernel does. Each factor
    of the quotient is a product of up to ``chunk`` decays, so at a bounded
    log-decay of -5 and a chunk of 64 the denominator reaches ``e**-320`` and
    underflows fp32 to zero, after which the tile is all infinities. The
    difference of the logs is the same number and always lands in ``[-320, 0]``
    before the exponential, so the result is bounded by 1 by construction.

    That underflow is exactly the dynamic-range argument Chapter 49 attributes
    to the K3 report: bounding the log-decay is what lets a real kernel keep
    the causal tile in a low-precision dense matmul instead of a masked
    high-precision fallback.
    """
    c = log_cum.shape[2]
    # (B,H,C,1,dk) - (B,H,1,C,dk) -> (B,H,C,C,dk), indexed [.., i, j, d].
    rel = log_cum.unsqueeze(3) - log_cum.unsqueeze(2)
    causal = torch.ones(c, c, dtype=torch.bool, device=log_cum.device).tril()
    rel = rel.masked_fill(~causal[:, :, None], float("-inf"))
    return rel.exp()                                # (B,H,C,C,dk)


def advance_state(
    s: Tensor, kc: Tensor, gc_log_cum: Tensor, bc: Tensor, e: Tensor
) -> Tensor:
    """The one recurrent step per chunk: carry the state past the chunk.

    ``e`` is the chunk's solved write residual, shape ``(B, H, C, dv)``.
    """
    end = gc_log_cum[:, :, -1:]                     # (B,H,1,dk)
    # g~_C / g~_j = prod_{t=j+1..C} g_t, bounded by 1 for the same reason as
    # in _relative_decay.
    tail = (end - gc_log_cum).exp()                 # (B,H,C,dk)
    carried = s * end.exp().squeeze(2).unsqueeze(-1)  # (B,H,dk,dv)
    written = torch.einsum("bhjd,bhjv->bhdv", kc * bc * tail, e)
    return carried + written                        # (B,H,dk,dv)


def gated_delta_chunkwise(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk: int = 64,
) -> Tensor:
    """Same function as ``gated_delta_recurrent``, T/chunk sequential steps.

    The derivation, because the code is opaque without it. Substituting
    ``T_i = Diag(g~_i)^-1 S_i`` removes the decay from the recurrence:

        T_i = T_{i-1} + beta_i a_i (v_i - T_{i-1}^T b_i)^T
        o_i = q^_i . T_i

    with ``q^_i = q_i * g~_i``, ``b_j = k_j * g~_j`` and ``a_j = k_j / g~_j``.
    Unrolling that inside one chunk gives a linear system in the write
    residuals ``e_j = v_j - T_{j-1}^T b_j``:

        (I + M) E = V - B T_0,   M[j, l] = beta_l (b_j . a_l) for l < j

    ``M`` is strictly lower triangular, so ``I + M`` is unit lower triangular
    and the solve is forward substitution — the UT transform. Everything else
    is two dense matmuls per chunk.
    """
    out, s = [], init_state(q, v)                   # (B,H,dk,dv)
    for qc, kc, vc, gc, bc in chunks(q, k, v, g, beta, chunk):
        c = qc.shape[2]
        cum = gc.clamp_min(LOG_G_FLOOR).log().cumsum(dim=2)  # (B,H,C,dk)
        rel = _relative_decay(cum)                  # (B,H,C,C,dk)
        decayed_q = qc * cum.exp()                  # (B,H,C,dk) = q^
        decayed_k = kc * cum.exp()                  # (B,H,C,dk) = b

        inter = torch.einsum("bhcd,bhdv->bhcv", decayed_q, s)
        # scores[i, j] = q^_i . a_j, formed without ever materializing a_j.
        scores = torch.einsum("bhid,bhjd,bhijd->bhij", qc, kc, rel)
        scores = scores * bc.transpose(-1, -2)      # (B,H,C,C) beta on j
        # m[j, l] = b_j . a_l, same tensor read with (j, l) in place of (i, j).
        m = torch.einsum("bhjd,bhld,bhjld->bhjl", kc, kc, rel)
        m = (m * bc.transpose(-1, -2)).tril(-1)     # strictly lower
        eye = torch.eye(c, dtype=q.dtype, device=q.device)
        rhs = vc - torch.einsum("bhjd,bhdv->bhjv", decayed_k, s)
        e = torch.linalg.solve_triangular(
            eye + m, rhs, upper=False, unitriangular=True
        )                                           # (B,H,C,dv)
        intra = torch.einsum("bhij,bhjv->bhiv", scores, e)
        out.append(inter + intra)                   # (B,H,C,dv)
        s = advance_state(s, kc, cum, bc, e)        # one recurrent step
    return torch.cat(out, dim=2)                    # (B,H,T,dv)


# ------------------------------------------------------------------ module


@dataclass
class LinearAttentionConfig:
    """Shape and parameterization of one gated delta-rule layer.

    Attributes:
        n_embd: Residual-stream width.
        n_head: Number of heads.
        head_dim: Per-head key width. The value width is the same here.
        chunk: Chunk length for the parallel form. Larger does more quadratic
            work inside a chunk and fewer sequential steps.
        decay_param: ``softplus`` is the unbounded log-decay Kimi Linear
            reports; ``sigmoid`` is K3's bounded replacement, ``g_min *
            sigmoid(.)``. Exercise 5 is a change to this field.
        g_min: Lower bound on the log-decay under ``sigmoid``. The report's
            value is -5, so the per-step factor lands in roughly (0.0067, 1).
        bias: Bias terms on the projections.
    """

    n_embd: int = 128
    n_head: int = 4
    head_dim: int = 32
    chunk: int = 64
    decay_param: DecayParam = "sigmoid"
    g_min: float = -5.0
    bias: bool = False


class GatedDeltaAttention(nn.Module):
    """A gated delta-rule linear-attention layer with a fixed-size state.

    The state is one ``(head_dim, head_dim)`` matrix per head per sequence,
    independent of sequence length, which is the whole reason this family
    exists. ``tests/test_linear_attn.py::test_state_is_constant_in_T`` pins it.
    """

    def __init__(self, config: LinearAttentionConfig) -> None:
        super().__init__()
        self.config = config
        d = config.n_embd
        h, hd = config.n_head, config.head_dim
        self.n_head, self.head_dim = h, hd
        self.q_proj = nn.Linear(d, h * hd, bias=config.bias)
        self.k_proj = nn.Linear(d, h * hd, bias=config.bias)
        self.v_proj = nn.Linear(d, h * hd, bias=config.bias)
        self.g_proj = nn.Linear(d, h * hd, bias=config.bias)
        self.beta_proj = nn.Linear(d, h, bias=config.bias)
        self.o_proj = nn.Linear(h * hd, d, bias=config.bias)

    def decay(self, x: Tensor) -> Tensor:
        """Per-channel decay in (0, 1]. ``(B, H, T, head_dim)``."""
        b, t, _ = x.shape
        raw = self.g_proj(x).view(b, t, self.n_head, self.head_dim)
        raw = raw.transpose(1, 2)                   # (B,H,T,hd)
        if self.config.decay_param == "softplus":
            # Unbounded below: log g in (-inf, 0). Kimi Linear's form.
            return torch.exp(-F.softplus(raw))
        # Bounded below at g_min, so the cumulative products inside a chunk
        # span a known number of orders of magnitude (Ch49, Exercise 5).
        return torch.exp(self.config.g_min * torch.sigmoid(raw))

    def forward(self, x: Tensor, *, use_chunkwise: bool = True) -> Tensor:
        b, t, _ = x.shape                           # (B, T, C)
        h, hd = self.n_head, self.head_dim

        def heads(proj: nn.Linear) -> Tensor:
            return proj(x).view(b, t, h, hd).transpose(1, 2)  # (B,H,T,hd)

        # L2-normalizing q and k is the feature map: it keeps the delta-rule
        # write strength interpretable, because beta * k k^T is then a
        # projection scaled by beta rather than by ||k||^2.
        q = F.normalize(heads(self.q_proj), dim=-1)  # (B,H,T,hd)
        k = F.normalize(heads(self.k_proj), dim=-1)  # (B,H,T,hd)
        v = heads(self.v_proj)                       # (B,H,T,hd)
        g = self.decay(x)                            # (B,H,T,hd)
        beta = torch.sigmoid(self.beta_proj(x))      # (B,T,H)
        beta = beta.transpose(1, 2).unsqueeze(-1)    # (B,H,T,1)

        fn = gated_delta_chunkwise if use_chunkwise else gated_delta_recurrent
        kwargs = {"chunk": self.config.chunk} if use_chunkwise else {}
        y = fn(q, k, v, g, beta, **kwargs)           # (B,H,T,hd)
        y = y.transpose(1, 2).reshape(b, t, h * hd)  # (B,T,H*hd)
        return self.o_proj(y)                        # (B,T,C)

    def state_bytes(self, batch: int = 1, dtype_bytes: int = 2) -> int:
        """State per sequence. Constant in T, which is the design claim."""
        hd = self.head_dim
        return batch * self.n_head * hd * hd * dtype_bytes

    def extra_repr(self) -> str:
        c = self.config
        return (
            f"n_head={c.n_head}, head_dim={c.head_dim}, chunk={c.chunk}, "
            f"decay_param={c.decay_param!r}"
        )
