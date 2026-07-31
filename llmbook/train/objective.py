"""The loss path: shifted labels, packing, and loss masking.

Chapter 13 (The Language Modeling Objective).

The chapter opens on a loss of 0.019 that looks like a triumph and is a bug:
the labels were never shifted, so the model predicts token *t* from a window
that already contains token *t*, which a causal mask lets it read directly.
Every function below exists to make that bug, and its relatives, hard to
write by accident.

Four functions and a dataclass, in the order the chapter derives them:

:func:`shifted_cross_entropy`
    The fix for the off-by-one itself. Position *t*'s logits are scored
    against the token at *t + 1*, never at *t*.

:func:`document_mask`
    The bug packing introduces in exchange for eliminating padding waste: a
    token in the second document of a packed window can attend into the
    first one unless attention is confined to same-document, causal pairs.

:func:`masked_cross_entropy`
    The general mechanism both padding and packing are instances of: not
    every position deserves equal weight in the loss, so weight by token and
    normalize by the weight sum rather than the position count.

:func:`batch_loss`
    Composes the three above into the one call the trainer (Chapter 14)
    makes per micro-batch, wired to this repository's actual
    :class:`~llmbook.model.gpt.GPT`.

:class:`Batch`
    The unit of exchange between the dataloader and the loss -- tokens,
    weight, and document ids, explicit at the boundary so a batch that does
    not carry its mask cannot silently lose it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from llmbook.data.loader import document_boundary_mask


def shifted_cross_entropy(logits: Tensor, tokens: Tensor) -> Tensor:
    """Score ``logits[:, t]`` against ``tokens[:, t + 1]``.

    This is the fix for the chapter's opening bug. The wrong version scores
    ``logits[:, t]`` against ``tokens[:, t]`` -- the token the causal mask
    already lets position *t* see -- which is answerable by copying and
    drives the loss to a meaningless near-zero. Dropping the last position's
    logits (nothing after the window predicts them) and the first token
    (nothing predicts it) is the whole fix.
    """
    pred = logits[:, :-1, :]  # (B, T-1, V)
    target = tokens[:, 1:]  # (B, T-1)
    return F.cross_entropy(
        pred.reshape(-1, pred.size(-1)),  # (B*(T-1), V)
        target.reshape(-1),  # (B*(T-1),)
    )


def document_mask(doc_ids: Tensor) -> Tensor:
    """Block-diagonal causal mask from per-token document IDs.

    Position *i* may attend to position *j* iff ``j <= i`` (causal) and both
    positions carry the same document id (packing). Returned as a boolean
    tensor, matching the chapter's derivation; :func:`batch_loss` gets the
    additive form this repo's attention path actually expects from
    :func:`llmbook.data.loader.document_boundary_mask`, which is the same
    block-diagonal-causal computation already wired for the dataloader
    (Chapter 6) and is reused rather than duplicated.
    """
    t = doc_ids.size(1)
    same = doc_ids[:, :, None] == doc_ids[:, None, :]  # (B, T, T)
    causal = torch.ones(t, t, dtype=torch.bool, device=doc_ids.device).tril()  # (T, T)
    return same & causal  # (B, T, T)


def masked_cross_entropy(
    logits: Tensor, tokens: Tensor, weight: Tensor
) -> tuple[Tensor, Tensor]:
    """Weighted mean NLL and the number of scored tokens.

    ``weight`` is sliced with ``[:, 1:]``, not ``[:, :-1]``. The weight
    belongs to the token being predicted, not to the position doing the
    predicting -- getting this backwards shifts the mask by one relative to
    the labels, which in supervised fine-tuning (Ch27) means training on the
    last token of the prompt instead of the first token of the response. It
    is a quiet bug, which is why it gets a comment here rather than trust.

    Returning the token count alongside the loss is not bookkeeping: it is
    what lets Chapter 14's gradient accumulation normalize by the token count
    over the whole accumulation window rather than per micro-batch, which
    matters the moment micro-batches carry unequal numbers of scored tokens.
    """
    pred = logits[:, :-1, :]  # (B, T-1, V)
    target = tokens[:, 1:]  # (B, T-1)
    w = weight[:, 1:].to(pred.dtype)  # (B, T-1)
    per_tok = F.cross_entropy(
        pred.reshape(-1, pred.size(-1)),  # (B*(T-1), V)
        target.reshape(-1),  # (B*(T-1),)
        reduction="none",
    ).view_as(target)  # (B, T-1)
    n = w.sum()  # scalar
    return (per_tok * w).sum() / n.clamp(min=1.0), n


@dataclass(slots=True)
class Batch:
    """One packed training batch and everything the loss needs.

    Attributes:
        tokens: ``(B, T)`` int64 token IDs, no padding -- packed end to end
            across document boundaries (Chapter 6's shard format).
        weight: ``(B, T)`` float, 1.0 = score this token. Zero at separator
            tokens during pretraining; zero over the prompt during SFT.
        doc_ids: ``(B, T)`` int, packed-document index per position, as
            produced by :class:`llmbook.data.loader.SequencePacker`.
        pos_ids: ``(B, T)`` int, position within its own document. Carried
            for a dataloader or model that restarts RoPE at each boundary;
            see the note on :func:`batch_loss` for what this repo's model
            actually does with it today.
    """

    tokens: Tensor
    weight: Tensor
    doc_ids: Tensor
    pos_ids: Tensor


def batch_loss(model: nn.Module, batch: Batch) -> tuple[Tensor, Tensor]:
    """Forward pass and masked shifted cross-entropy for one packed batch.

    The chapter's illustrative version calls the model with ``pos_ids`` and
    ``doc_ids`` keyword arguments directly. This repository's
    :class:`~llmbook.model.gpt.GPT` (``llmbook/model/gpt.py``) does not take
    a position override -- its RoPE only knows ``start_pos``, the absolute
    offset of the whole window -- so a packed batch here gets correct
    document *isolation* (through the attention mask below) but not position
    *reset* at each boundary. That is an accepted, documented gap: a
    production packer restarts ``pos_ids`` too (Ch13 says so explicitly), and
    doing so here would mean threading a per-token position override through
    every attention implementation in ``llmbook/model/``, which is a larger
    change than this chapter's module owns. ``pos_ids`` is still carried on
    ``Batch`` so a future loader/model pairing that does support it does not
    need a new type.

    Returns:
        ``(loss, n_scored_tokens)``, matching :func:`masked_cross_entropy`.
    """
    dtype = next(model.parameters()).dtype
    # document_boundary_mask does the same block-diagonal-causal computation
    # as document_mask above, already in the additive (B, 1, T, T) form the
    # attention path (llmbook/model/attention.py) expects -- reused here
    # rather than re-derived, per the file's own docstring.
    attn_mask = document_boundary_mask(batch.doc_ids, dtype=dtype)
    out = model(batch.tokens, attn_mask=attn_mask)  # logits only, no targets
    logits = out.logits if hasattr(out, "logits") else out  # (B, T, V)
    return masked_cross_entropy(logits, batch.tokens, batch.weight)


__all__ = [
    "Batch",
    "batch_loss",
    "document_mask",
    "masked_cross_entropy",
    "shifted_cross_entropy",
]
