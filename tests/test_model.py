"""The model's correctness contract.

Four properties, each of which the book argues for and each of which has
silently broken a real training run:

  * an untrained model's cross-entropy is about ln(vocab_size) -- Chapter 12
  * attention is causal: the future cannot reach the past -- Chapter 10
  * the KV cache produces identical logits to full recomputation -- Chapter 35
  * a single batch can be overfit to near-zero loss -- Chapter 17

All of them run on CPU in seconds, with no GPU and no network. Run them before
you train anything; they are far cheaper than discovering the bug at hour 38.
"""

from __future__ import annotations

import math

import pytest
import torch

from llmbook.model import GPT, GPTConfig


def tiny_config(**kw: object) -> GPTConfig:
    base = {
        "vocab_size": 97,
        "block_size": 32,
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 32,
        "dropout": 0.0,
        "use_flash": False,
    }
    base.update(kw)
    return GPTConfig(**base)  # type: ignore[arg-type]


@pytest.fixture()
def model() -> GPT:
    torch.manual_seed(0)
    return GPT(tiny_config()).eval()


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


def test_forward_shapes(model: GPT) -> None:
    idx = torch.randint(0, model.config.vocab_size, (3, 16))
    out = model(idx)
    assert out.logits.shape == (3, 16, model.config.vocab_size)


def test_loss_is_scalar(model: GPT) -> None:
    idx = torch.randint(0, model.config.vocab_size, (2, 16))
    targets = torch.randint(0, model.config.vocab_size, (2, 16))
    out = model(idx, targets=targets)
    assert out.loss is not None
    assert out.loss.ndim == 0


# ---------------------------------------------------------------------------
# Untrained loss
# ---------------------------------------------------------------------------


def test_untrained_loss_is_ln_vocab(model: GPT) -> None:
    """An untrained model knows nothing, so every token is equally likely.

    Cross-entropy of a uniform distribution over V outcomes is ln(V). A model
    that starts far from this has a bug in its initialization, its loss, or its
    label alignment -- and the loss curve will not tell you which.
    """
    v = model.config.vocab_size
    torch.manual_seed(7)
    idx = torch.randint(0, v, (8, 32))
    # Targets must be independent of the inputs. With tied embeddings the
    # logits are embed(x) @ W_embed^T, so a token's own logit gets the self
    # dot product ||e||^2 and is systematically larger than the cross terms.
    # Score an untrained model against its own input and it beats chance --
    # not because it learned anything, but because of the tying. That is a
    # real property worth knowing, and it makes targets=idx the wrong probe.
    targets = torch.randint(0, v, (8, 32))
    out = model(idx, targets=targets)
    assert out.loss is not None
    assert out.loss.item() == pytest.approx(math.log(v), abs=0.35)


# ---------------------------------------------------------------------------
# Causality
# ---------------------------------------------------------------------------


def test_attention_is_causal(model: GPT) -> None:
    """Perturbing token t+1 must not change the logits at token t.

    This is the test that catches an off-by-one in the mask -- the bug that
    makes validation loss look wonderful because the model is copying the
    answer from the future, and makes generation produce garbage because at
    inference there is no future to copy.
    """
    v = model.config.vocab_size
    idx = torch.randint(0, v, (1, 16))
    with torch.no_grad():
        base = model(idx).logits.clone()

    cut = 8
    perturbed = idx.clone()
    # Change every token after `cut` to something different.
    perturbed[:, cut + 1 :] = (perturbed[:, cut + 1 :] + 1) % v
    with torch.no_grad():
        after = model(perturbed).logits

    # Positions up to and including `cut` must be bit-for-bit unaffected.
    torch.testing.assert_close(base[:, : cut + 1], after[:, : cut + 1])

    # And the change must actually have done something later, or the test is
    # vacuous and would pass on a model that ignores its input entirely.
    assert not torch.allclose(base[:, cut + 1 :], after[:, cut + 1 :])


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------


def test_kv_cache_matches_full_recompute(model: GPT) -> None:
    """Incremental decode with a cache == recomputing the whole prefix.

    The cache is an optimization, and an optimization that changes the answer
    is a bug. This test is the reason you can trust the serving path in
    Chapter 36 to produce what the training path evaluated.
    """
    v = model.config.vocab_size
    torch.manual_seed(1)
    idx = torch.randint(0, v, (1, 12))

    with torch.no_grad():
        full = model(idx).logits

    cache = model.make_cache(batch_size=1, max_seq_len=model.config.block_size)
    stepwise = []
    with torch.no_grad():
        for t in range(idx.size(1)):
            out = model(idx[:, t : t + 1], cache=cache, start_pos=t)
            stepwise.append(out.logits)
    cached = torch.cat(stepwise, dim=1)

    torch.testing.assert_close(full, cached, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Overfit
# ---------------------------------------------------------------------------


def test_can_overfit_single_batch() -> None:
    """The canonical debugging drill from Chapter 17.

    If the model, the loss and the optimizer are wired correctly, a few hundred
    steps on one batch must drive the loss to near zero. A model that cannot
    memorize sixteen tokens will not learn a corpus, and the failure is much
    cheaper to find here.
    """
    torch.manual_seed(0)
    model = GPT(tiny_config()).train()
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

    assert first is not None
    assert out.loss.item() < 0.1, f"{first:.3f} -> {out.loss.item():.3f}"


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------


def test_weight_tying_shares_storage() -> None:
    cfg = tiny_config(tie_embeddings=True)
    m = GPT(cfg)
    assert m.lm_head.weight.data_ptr() == m.embed_tokens.weight.data_ptr()


def test_num_params_excludes_embeddings_by_default() -> None:
    m = GPT(tiny_config())
    assert m.num_params(non_embedding=True) < m.num_params(non_embedding=False)


# ---------------------------------------------------------------------------
# Attention variants agree where they must
# ---------------------------------------------------------------------------


def test_gqa_with_one_group_equals_mha() -> None:
    """GQA with n_kv_head == n_head is MHA, and must behave identically."""
    torch.manual_seed(3)
    mha = GPT(tiny_config(attn_impl="mha")).eval()
    torch.manual_seed(3)
    gqa = GPT(tiny_config(attn_impl="gqa", n_kv_head=2)).eval()

    idx = torch.randint(0, 97, (1, 8))
    with torch.no_grad():
        a = mha(idx).logits
        b = gqa(idx).logits
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
