"""The two loss checks that catch a broken run before it starts.

Part I, Chapters 12 and 17.

Both are cheap and both have saved real GPU-hours: a model whose initial loss
is not ln(V) has a bug in its initialization, its loss, or its label
alignment, and a model that cannot memorize one batch will not learn a corpus.
"""

from __future__ import annotations

import math

import pytest
import torch

from llmbook.model import GPT, GPTConfig
from llmbook.train.objective import shifted_cross_entropy


def tiny(**kw: object) -> GPTConfig:
    base = {
        "vocab_size": 97, "block_size": 32, "n_layer": 2,
        "n_head": 2, "n_embd": 32, "dropout": 0.0, "use_flash": False,
    }
    base.update(kw)
    return GPTConfig(**base)  # type: ignore[arg-type]


def test_untrained_loss_is_ln_vocab() -> None:
    """An untrained model knows nothing, so cross-entropy sits at ln(V)."""
    torch.manual_seed(0)
    model = GPT(tiny()).eval()
    v = model.config.vocab_size
    torch.manual_seed(7)
    idx = torch.randint(0, v, (8, 32))
    # Targets independent of inputs. With tied embeddings the logits are
    # embed(x) @ W_embed^T, so a token's own logit collects the self dot
    # product and an untrained model beats chance on targets=idx -- not
    # because it learned anything, but because of the tying.
    targets = torch.randint(0, v, (8, 32))
    out = model(idx, targets=targets)
    assert out.loss is not None
    assert out.loss.item() == pytest.approx(math.log(v), abs=0.35)


def test_can_overfit_single_batch() -> None:
    """The canonical drill: one batch must reach near-zero loss."""
    torch.manual_seed(0)
    model = GPT(tiny()).train()
    v = model.config.vocab_size
    idx = torch.randint(0, v, (2, 16))
    targets = torch.randint(0, v, (2, 16))

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        out = model(idx, targets=targets)
        assert out.loss is not None
        if first is None:
            first = out.loss.item()
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        opt.step()
    assert out.loss.item() < 0.1, f"{first:.3f} -> {out.loss.item():.3f}"


def test_shifted_loss_penalizes_the_off_by_one() -> None:
    """A model given the answer at the same position scores far too well.

    This is the shape of the shift bug: score position t against position t
    instead of t+1 and the task becomes transcription.
    """
    torch.manual_seed(11)
    v = 50
    logits = torch.zeros(1, 8, v)
    labels = torch.randint(0, v, (1, 8))
    # Make the model "perfect" at copying its own input position.
    logits[0, torch.arange(8), labels[0]] = 20.0

    shifted = shifted_cross_entropy(logits, labels)
    # Correct (shifted) scoring gets no credit for copying, so the loss stays
    # near chance. If someone removes the shift, this drops to ~0 and the
    # assertion fires.
    assert shifted.item() > 1.0
