"""Attention's structural contract. Part I, Chapter 10.

Causality is the property worth a test. A mask that is off by one produces a
model that scores beautifully in validation and generates nonsense, because
it has learned to copy a token it will not have at inference. Nothing in a
loss curve reveals that; this does.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.model import GPT, GPTConfig


def tiny(**kw: object) -> GPTConfig:
    base = {
        "vocab_size": 97, "block_size": 32, "n_layer": 2,
        "n_head": 2, "n_embd": 32, "dropout": 0.0, "use_flash": False,
    }
    base.update(kw)
    return GPTConfig(**base)  # type: ignore[arg-type]


@pytest.fixture()
def model() -> GPT:
    torch.manual_seed(0)
    return GPT(tiny()).eval()


def test_forward_shapes(model: GPT) -> None:
    idx = torch.randint(0, model.config.vocab_size, (3, 16))
    assert model(idx).logits.shape == (3, 16, model.config.vocab_size)


def test_attention_is_causal(model: GPT) -> None:
    """Perturbing token t+1 must not change the logits at token t."""
    v = model.config.vocab_size
    idx = torch.randint(0, v, (1, 16))
    with torch.no_grad():
        base = model(idx).logits.clone()

    cut = 8
    perturbed = idx.clone()
    perturbed[:, cut + 1 :] = (perturbed[:, cut + 1 :] + 1) % v
    with torch.no_grad():
        after = model(perturbed).logits

    torch.testing.assert_close(base[:, : cut + 1], after[:, : cut + 1])
    # Guard against a vacuous pass: the change must do *something* later, or
    # this test would also pass on a model that ignores its input.
    assert not torch.allclose(base[:, cut + 1 :], after[:, cut + 1 :])


def test_causality_holds_at_every_position(model: GPT) -> None:
    """Not just one cut point -- the property must hold everywhere."""
    v = model.config.vocab_size
    torch.manual_seed(3)
    idx = torch.randint(0, v, (1, 12))
    with torch.no_grad():
        base = model(idx).logits.clone()
    for cut in range(0, 11):
        p = idx.clone()
        p[:, cut + 1 :] = (p[:, cut + 1 :] + 7) % v
        with torch.no_grad():
            after = model(p).logits
        torch.testing.assert_close(
            base[:, : cut + 1], after[:, : cut + 1],
            msg=f"causality broken at cut={cut}",
        )


def test_gqa_with_one_group_equals_mha() -> None:
    """GQA with n_kv_head == n_head is MHA, and must behave identically."""
    torch.manual_seed(3)
    mha = GPT(tiny(attn_impl="mha")).eval()
    torch.manual_seed(3)
    gqa = GPT(tiny(attn_impl="gqa", n_kv_head=2)).eval()
    idx = torch.randint(0, 97, (1, 8))
    with torch.no_grad():
        torch.testing.assert_close(
            mha(idx).logits, gqa(idx).logits, rtol=1e-4, atol=1e-4
        )


def test_flash_and_eager_agree() -> None:
    """The fused path is an optimization; it must not change the answer."""
    torch.manual_seed(5)
    eager = GPT(tiny(use_flash=False)).eval()
    torch.manual_seed(5)
    flash = GPT(tiny(use_flash=True)).eval()
    idx = torch.randint(0, 97, (2, 16))
    with torch.no_grad():
        torch.testing.assert_close(
            eager(idx).logits, flash(idx).logits, rtol=1e-4, atol=1e-4
        )
