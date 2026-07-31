"""The model's remaining correctness checks.

Shape sanity, the KV cache, and parameter accounting -- the properties that
do not have a more specific home. The attention-shape, causality, and
GQA-equals-MHA properties moved to `tests/test_attention.py`, and the
untrained-loss and single-batch-overfit properties moved to
`tests/test_loss_sanity.py`, so that `pytest tests/test_attention.py` and
`pytest tests/test_loss_sanity.py` -- the commands the book actually tells a
reader to run -- carry the assertions they name.

  * the KV cache produces identical logits to full recomputation -- Chapter 35

Runs on CPU in seconds, with no GPU and no network.
"""

from __future__ import annotations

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


def test_loss_is_scalar(model: GPT) -> None:
    idx = torch.randint(0, model.config.vocab_size, (2, 16))
    targets = torch.randint(0, model.config.vocab_size, (2, 16))
    out = model(idx, targets=targets)
    assert out.loss is not None
    assert out.loss.ndim == 0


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
# Parameter counting
# ---------------------------------------------------------------------------


def test_weight_tying_shares_storage() -> None:
    cfg = tiny_config(tie_embeddings=True)
    m = GPT(cfg)
    assert m.lm_head.weight.data_ptr() == m.embed_tokens.weight.data_ptr()


def test_num_params_excludes_embeddings_by_default() -> None:
    m = GPT(tiny_config())
    assert m.num_params(non_embedding=True) < m.num_params(non_embedding=False)
