"""A tiled, causal FlashAttention-style kernel, written by hand in Triton.

Chapter 21 (Efficient Attention and Kernels).

FlashAttention's contribution is an IO-complexity argument, not an
algorithmic one: HBM traffic drops from :math:`\\Theta(T^2 + Td)` to
:math:`\\Theta(T^2 d^2 / M)` by never materializing the full :math:`T \\times
T` score matrix (Dao et al., arXiv:2205.14135; the two-kernel backward split
used here follows FlashAttention-2, Dao, arXiv:2307.08691). The trick that
makes tiling legal is the **online softmax**: a running max, a running
normalizer, and a running weighted-value accumulator, corrected exactly
every time a new key/value tile is folded in, so the result matches the
full-materialization softmax to floating-point precision without ever
holding more than one tile of scores in memory.

``_flash_fwd`` below is transcribed from the chapter, unchanged. Two backward
kernels sit beside it, following the same two-pass structure FlashAttention-2
uses to avoid atomics: ``_flash_bwd_dkdv`` is parallelized over *key* tiles
(so ``dK``/``dV`` accumulate locally, one program per tile, over the query
tiles that can see it) and ``_flash_bwd_dq`` is parallelized over *query*
tiles, mirroring the forward pass's own loop structure. Neither kernel needs
an atomic add.

**Honesty about verification.** This module was written and reviewed without
access to a CUDA device or a Triton install -- both are GPU-only, and this
repository's CPU test suite (a book-wide policy: no GPU, no network) cannot
exercise them. ``tests/test_flash_triton.py`` therefore has two tiers: a
CPU-only test that checks the *fallback* path (below) against
``F.scaled_dot_product_attention``, which runs and is verified on every
commit; and a Triton-vs-reference test that is skipped, not faked, when
Triton or CUDA is unavailable. Run the second tier on a CUDA machine before
trusting the tiled kernel for anything real -- that is what the skip is for.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import torch
from torch import Tensor
from torch.autograd import Function

from llmbook.model.attention import scaled_dot_product_attention_reference

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORT_ERROR: Exception | None = None
except Exception as _exc:  # pragma: no cover - exercised only without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORT_ERROR = _exc


def triton_available() -> bool:
    """True when ``triton`` imported and a CUDA device is visible.

    Both conditions matter: Triton without CUDA to target cannot compile the
    kernels below, which assume a CUDA grid, and Triton is the thing that is
    conditionally installed, not CUDA.
    """
    return triton is not None and torch.cuda.is_available()


if triton is not None:

    @triton.jit
    def _flash_fwd(
        Q, K, V, O, L, scale, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr
    ) -> None:
        """Ch21's tiled causal forward kernel, transcribed unchanged.

        One program instance per query tile. ``m`` is the running row max,
        ``l`` the running softmax denominator, ``acc`` the running
        weighted-value sum -- all FP32 regardless of the input dtype, because
        the softmax denominator is a sum of up to ``T`` terms and a
        seven-bit BF16 mantissa loses that sum's accuracy fast. The upper
        bound on the key loop, ``(i + 1) * BQ``, is the causal mask: query
        tile ``i`` only ever needs key tiles up to and including its own.
        """
        i = tl.program_id(0)  # query-tile index
        qo = i * BQ + tl.arange(0, BQ)  # (BQ,)  row ids
        d = tl.arange(0, D)  # (D,)   channel ids
        q = tl.load(Q + qo[:, None] * D + d[None, :])  # (BQ, D)
        m = tl.full((BQ,), -float("inf"), tl.float32)  # running max
        l = tl.zeros((BQ,), tl.float32)  # running sum
        acc = tl.zeros((BQ, D), tl.float32)  # running output

        for start in range(0, (i + 1) * BQ, BK):
            ko = start + tl.arange(0, BK)  # (BK,)
            k = tl.load(K + ko[:, None] * D + d[None, :])  # (BK, D)
            v = tl.load(V + ko[:, None] * D + d[None, :])  # (BK, D)
            s = tl.dot(q, tl.trans(k)) * scale  # (BQ, BK)
            # -1e30 rather than -inf: a fully masked tile would otherwise
            # produce inf - inf -> NaN inside tl.exp. With a causal mask and
            # tiles aligned to the diagonal this specific tile is never fully
            # masked, but the finite constant costs nothing and removes the
            # failure mode the day someone adds a padding mask too.
            s = tl.where(qo[:, None] >= ko[None, :], s, -1e30)
            m_new = tl.maximum(m, tl.max(s, 1))  # (BQ,)
            alpha = tl.exp(m - m_new)  # (BQ,)
            p = tl.exp(s - m_new[:, None])  # (BQ, BK)
            l = l * alpha + tl.sum(p, 1)  # (BQ,)
            # Rescale acc BEFORE adding the new tile's contribution -- the
            # order the derivation demands, and the single most common place
            # to introduce a silent numerical bug in this kernel.
            acc = acc * alpha[:, None] + tl.dot(p, v)  # (BQ, D)
            m = m_new
        tl.store(O + qo[:, None] * D + d[None, :], acc / l[:, None])
        tl.store(L + qo, m + tl.log(l))  # logsumexp, what the backward needs

    @triton.jit
    def _flash_bwd_dkdv(
        Q, K, V, O, L, D_ROWSUM, dO, dK, dV, scale,
        D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
    ) -> None:
        """dK, dV for one key tile, looping over the query tiles that see it.

        Parallelized over *key* tiles (program id = key-tile index ``j``) so
        each program owns its output slice of dK/dV exclusively -- no atomic
        add needed. Because attention is causal, key tile ``j`` is only seen
        by query tiles ``i >= j``, so the loop starts at ``j`` rather than 0,
        the mirror image of the forward kernel's upper bound.
        """
        j = tl.program_id(0)  # key-tile index
        ko = j * BK + tl.arange(0, BK)  # (BK,)
        d = tl.arange(0, D)  # (D,)
        k = tl.load(K + ko[:, None] * D + d[None, :])  # (BK, D)
        v = tl.load(V + ko[:, None] * D + d[None, :])  # (BK, D)
        dk = tl.zeros((BK, D), tl.float32)
        dv = tl.zeros((BK, D), tl.float32)

        n_q_tiles = tl.num_programs(0)  # grid is sized to n_key_tiles == n_q_tiles
        for i in range(j, n_q_tiles):
            qo = i * BQ + tl.arange(0, BQ)  # (BQ,)
            q = tl.load(Q + qo[:, None] * D + d[None, :])  # (BQ, D)
            do = tl.load(dO + qo[:, None] * D + d[None, :])  # (BQ, D)
            lse = tl.load(L + qo)  # (BQ,)   m + log(l) from the forward pass
            rowsum = tl.load(D_ROWSUM + qo)  # (BQ,)   sum(dO * O), precomputed

            s = tl.dot(q, tl.trans(k)) * scale  # (BQ, BK)
            s = tl.where(qo[:, None] >= ko[None, :], s, -1e30)
            # P recovered exactly from the stored log-sum-exp, not
            # recomputed via a fresh softmax -- this is what makes the
            # recompute-based backward numerically consistent with the
            # forward pass that produced dO in the first place.
            p = tl.exp(s - lse[:, None])  # (BQ, BK)
            dv += tl.dot(tl.trans(p), do)  # (BK, D)
            dp = tl.dot(do, tl.trans(v))  # (BQ, BK)
            ds = p * (dp - rowsum[:, None]) * scale  # (BQ, BK)
            dk += tl.dot(tl.trans(ds), q)  # (BK, D)
        tl.store(dK + ko[:, None] * D + d[None, :], dk)
        tl.store(dV + ko[:, None] * D + d[None, :], dv)

    @triton.jit
    def _flash_bwd_dq(
        Q, K, V, O, L, D_ROWSUM, dO, dQ, scale,
        D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr,
    ) -> None:
        """dQ for one query tile, looping over the key tiles it can see.

        Parallelized over *query* tiles, exactly like the forward kernel, so
        each program owns its slice of dQ exclusively and no atomic add is
        needed here either. This is the second of the two backward kernels;
        together with ``_flash_bwd_dkdv`` they replace the single atomics-
        based kernel the naive backward would otherwise require.
        """
        i = tl.program_id(0)
        qo = i * BQ + tl.arange(0, BQ)
        d = tl.arange(0, D)
        q = tl.load(Q + qo[:, None] * D + d[None, :])  # (BQ, D)
        do = tl.load(dO + qo[:, None] * D + d[None, :])  # (BQ, D)
        lse = tl.load(L + qo)  # (BQ,)
        rowsum = tl.load(D_ROWSUM + qo)  # (BQ,)
        dq = tl.zeros((BQ, D), tl.float32)

        for start in range(0, (i + 1) * BQ, BK):
            ko = start + tl.arange(0, BK)
            k = tl.load(K + ko[:, None] * D + d[None, :])  # (BK, D)
            v = tl.load(V + ko[:, None] * D + d[None, :])  # (BK, D)
            s = tl.dot(q, tl.trans(k)) * scale  # (BQ, BK)
            s = tl.where(qo[:, None] >= ko[None, :], s, -1e30)
            p = tl.exp(s - lse[:, None])  # (BQ, BK)
            dp = tl.dot(do, tl.trans(v))  # (BQ, BK)
            ds = p * (dp - rowsum[:, None]) * scale  # (BQ, BK)
            dq += tl.dot(ds, k)  # (BQ, D)
        tl.store(dQ + qo[:, None] * D + d[None, :], dq)


def _launch_forward(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    """Flatten ``(B, H, T, D)`` to one grid over ``B * H`` and launch per-slice.

    The Triton kernels above are written for a single ``(T, D)`` attention
    problem; batching is handled here by looping over the batch and head
    axes in Python and pointing each launch at the right slice's data
    pointer, which keeps the kernels themselves at the complexity the
    chapter derives rather than folding batch/head indexing into every
    ``tl.load``.
    """
    b, h, t, d = q.shape
    bq = bk = 64
    n_tiles = (t + bq - 1) // bq
    if t % bq != 0:
        raise ValueError(
            f"flash_attn_triton requires seq_len ({t}) a multiple of the "
            f"tile size ({bq}); pad the sequence or use a smaller tile."
        )
    o = torch.empty_like(q)
    lse = torch.empty((b, h, t), device=q.device, dtype=torch.float32)
    for bi in range(b):
        for hi in range(h):
            _flash_fwd[(n_tiles,)](
                q[bi, hi], k[bi, hi], v[bi, hi], o[bi, hi], lse[bi, hi],
                scale, D=d, BQ=bq, BK=bk,
            )
    return o, lse


def _launch_backward(
    q: Tensor, k: Tensor, v: Tensor, o: Tensor, lse: Tensor, do: Tensor, scale: float
) -> tuple[Tensor, Tensor, Tensor]:
    """The two-kernel backward: dK/dV over key tiles, dQ over query tiles."""
    b, h, t, d = q.shape
    bq = bk = 64
    n_tiles = (t + bq - 1) // bq
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    # sum(dO * O) per row -- the D term the softmax-Jacobian backward needs,
    # computed once rather than inside every key-tile program.
    rowsum = (do.float() * o.float()).sum(-1)  # (B, H, T)
    for bi in range(b):
        for hi in range(h):
            _flash_bwd_dkdv[(n_tiles,)](
                q[bi, hi], k[bi, hi], v[bi, hi], o[bi, hi], lse[bi, hi],
                rowsum[bi, hi], do[bi, hi], dk[bi, hi], dv[bi, hi],
                scale, D=d, BQ=bq, BK=bk,
            )
            _flash_bwd_dq[(n_tiles,)](
                q[bi, hi], k[bi, hi], v[bi, hi], o[bi, hi], lse[bi, hi],
                rowsum[bi, hi], do[bi, hi], dq[bi, hi],
                scale, D=d, BQ=bq, BK=bk,
            )
    return dq, dk, dv


class _FlashAttnTriton(Function):
    """Autograd wiring around the Triton forward/backward kernel pair."""

    @staticmethod
    def forward(ctx: Any, q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
        o, lse = _launch_forward(q, k, v, scale)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, Tensor, Tensor, None]:
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = _launch_backward(q, k, v, o, lse, grad_out.contiguous(), ctx.scale)
        return dq, dk, dv, None


def flash_attn_triton(
    q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True, scale: float | None = None
) -> Tensor:
    """Tiled causal attention: the Triton kernel on CUDA, an exact fallback elsewhere.

    Args:
        q, k, v: ``(B, H, T, D)``, all the same shape (no GQA expansion or KV
            cache here -- this module is one kernel, not the whole attention
            stack; ``llmbook/model/attention.py`` is where a future
            ``attn_impl="triton"`` would wire this in for real use).
        causal: Only ``True`` is implemented. FlashAttention-2's bidirectional
            case needs a mask argument the tiled kernel above does not derive
            (Ch21 only covers the causal derivation), so this raises rather
            than silently ignoring the flag.
        scale: Defaults to ``1 / sqrt(D)``.

    Returns:
        ``(B, H, T, D)``, matching ``F.scaled_dot_product_attention`` to
        within BF16 tolerance on the Triton path and exactly (up to fp32
        rounding) on the fallback path.

    When Triton or CUDA is unavailable this falls back to
    :func:`~llmbook.model.attention.scaled_dot_product_attention_reference`
    -- the same explicit-matmul reference the rest of the model uses on
    CPU -- with a warning naming what was skipped, rather than raising. A
    CPU-only reader can still call this function and get a correct answer;
    what they cannot get without a CUDA machine is the memory-efficient
    kernel itself, which is the whole point of the chapter and is exactly
    what ``tests/test_flash_triton.py`` skips rather than fakes.
    """
    if not causal:
        raise ValueError(
            "flash_attn_triton only implements the causal path; Ch21 derives "
            "online softmax for the causal case and this repository does not "
            "extend the tiled kernel to bidirectional attention."
        )
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    if triton_available() and q.is_cuda and k.is_cuda and v.is_cuda:
        return _FlashAttnTriton.apply(q, k, v, scale)  # type: ignore[no-any-return]
    reason = (
        f"triton import failed ({_TRITON_IMPORT_ERROR!r})"
        if triton is None
        else "no CUDA device visible"
    )
    warnings.warn(
        f"flash_attn_triton: {reason}; falling back to "
        "scaled_dot_product_attention_reference. This is numerically exact "
        "but not the memory-efficient tiled kernel Ch21 derives -- install "
        "triton and run on a CUDA device to exercise the real kernel.",
        RuntimeWarning,
        stacklevel=2,
    )
    return scaled_dot_product_attention_reference(q, k, v, scale=scale, is_causal=True)


__all__ = ["flash_attn_triton", "triton_available"]
