"""LoRA's correctness contract.

Chapter 42. Five properties, and the third one is the reason this file exists:

  * an adapter at initialization produces logits identical to the base model,
    which pins B = 0
  * exactly the intended parameters have ``requires_grad``, checked by name
    against the target list, which catches the silent full-fine-tune bug
  * merging is exact: a merged model's logits match the unmerged adapted
    model's to floating-point tolerance on random input
  * scaling is rank-invariant: at fixed alpha/r the initial update magnitude
    does not depend on r
  * saving and then loading against a base with a different fingerprint raises
    rather than loading, because version skew has no runtime symptom
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from llmbook.model import GPT, GPTConfig
from llmbook.posttrain.lora import (
    ATTENTION_TARGETS,
    AdapterBaseMismatch,
    LoRALinear,
    MultiAdapterLinear,
    NF4Linear,
    adapter_cache_key,
    adapter_report,
    apply_lora,
    apply_qlora,
    base_fingerprint,
    dequantize_base,
    dequantize_nf4,
    load_adapter,
    merge_lora,
    nf4_codebook,
    quantize_linears_,
    quantize_nf4,
    save_adapter,
    trainable_parameters,
)

VOCAB = 48


def tiny_gpt(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(
        GPTConfig(
            vocab_size=VOCAB, block_size=32, n_layer=2, n_head=2, n_embd=32,
            dropout=0.0, use_flash=False,
        )
    )


def batch(seed: int = 0, n: int = 2, t: int = 8) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randint(0, VOCAB, (n, t))


# ---------------------------------------------------------------------------
# B = 0
# ---------------------------------------------------------------------------


def test_adapter_at_initialization_is_the_base_model() -> None:
    """Bit-for-bit, so there is no warmup spent recovering from your own init."""
    model = tiny_gpt().eval()
    ids = batch()
    with torch.no_grad():
        before = model(ids).logits.clone()
    replaced = apply_lora(model, ATTENTION_TARGETS, r=8, alpha=16)
    assert replaced, "no modules matched; the loss curve would never move"
    with torch.no_grad():
        after = model(ids).logits
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_b_is_zero_and_a_is_not() -> None:
    """Exactly one of the two must be zero, or there is no gradient at all."""
    base = nn.Linear(8, 6)
    layer = LoRALinear(base, r=4, alpha=8)
    assert torch.count_nonzero(layer.b) == 0
    assert torch.count_nonzero(layer.a) > 0
    # Both zero would leave d(BA)/dA proportional to B = 0 forever.
    layer.b.data.fill_(0.0)
    x = torch.randn(2, 3, 8)
    layer(x).sum().backward()
    assert layer.b.grad is not None and torch.count_nonzero(layer.b.grad) > 0
    assert layer.a.grad is not None and torch.count_nonzero(layer.a.grad) == 0


# ---------------------------------------------------------------------------
# What is trainable
# ---------------------------------------------------------------------------


def test_only_adapter_parameters_are_trainable() -> None:
    model = tiny_gpt()
    replaced = apply_lora(model, ATTENTION_TARGETS, r=8, alpha=16)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "nothing trainable means an empty optimizer"
    assert all(n.endswith((".a", ".b")) for n in trainable)
    assert len(trainable) == 2 * len(replaced)


def test_trainable_count_matches_the_arithmetic() -> None:
    """``r(d + k)`` per adapted module. A mismatch of orders of magnitude means
    something on the base still has requires_grad."""
    model = tiny_gpt()
    r, d = 8, 32
    replaced = apply_lora(model, ATTENTION_TARGETS, r=r, alpha=2 * r)
    assert trainable_parameters(model) == r * (d + d) * len(replaced)


def test_no_matching_target_returns_an_empty_list() -> None:
    """The commonest LoRA bug: names that match nothing and a flat loss curve."""
    model = tiny_gpt()
    assert apply_lora(model, ("wq", "wv")) == []
    assert trainable_parameters(model) == 0


# ---------------------------------------------------------------------------
# Merging is exact -- the contract
# ---------------------------------------------------------------------------


def test_merged_logits_match_the_unmerged_forward_pass() -> None:
    """The correctness contract for LoRA.

    Correctly merged, the adapter has zero inference overhead, and that claim
    is only worth anything if the two paths agree. A disagreement means either
    the scale was applied twice -- once in the forward pass and once in the
    merge -- or the merge cast a delta into the wrong dtype.
    """
    model = tiny_gpt().eval()
    apply_lora(model, ATTENTION_TARGETS, r=8, alpha=16)
    # Train the adapter away from zero so the test is not vacuous.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1)
    ids = batch()
    for _ in range(5):
        out = model(ids, targets=ids)
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        opt.step()

    model.eval()
    probe = batch(seed=7, n=3, t=10)
    with torch.no_grad():
        unmerged = model(probe).logits.clone()
    assert not torch.allclose(unmerged, tiny_gpt().eval()(probe).logits)

    n = merge_lora(model)
    assert n == 8  # four projections x two layers
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    with torch.no_grad():
        merged = model(probe).logits
    torch.testing.assert_close(unmerged, merged, rtol=1e-5, atol=1e-5)


def test_merge_refuses_a_quantized_base() -> None:
    """Fail loudly rather than produce a model quietly worse than the unmerged one."""
    model = tiny_gpt()
    apply_qlora(model, ATTENTION_TARGETS, r=4, alpha=8)
    with pytest.raises(TypeError, match="quantized base"):
        merge_lora(model)
    # Dequantizing first is the explicit step it refuses to take for you.
    assert dequantize_base(model) > 0
    assert merge_lora(model) == 8


# ---------------------------------------------------------------------------
# alpha / r
# ---------------------------------------------------------------------------


def test_scaling_is_rank_invariant_at_fixed_alpha_over_r() -> None:
    """Changing r must not silently change the effective learning rate."""
    torch.manual_seed(0)
    x = torch.randn(4, 3, 32)
    magnitudes = []
    for r in (4, 8, 16, 32):
        base = nn.Linear(32, 32, bias=False)
        layer = LoRALinear(base, r=r, alpha=2 * r)
        # B is zero at init, so probe the magnitude the update *would* have by
        # filling B with a fixed-variance draw -- which is what training does.
        torch.manual_seed(1)
        layer.b.data.normal_(0.0, 1.0 / math.sqrt(r))
        delta = (layer.drop(x) @ layer.a.T @ layer.b.T) * layer.scale
        magnitudes.append(float(delta.pow(2).mean().sqrt()))
    assert max(magnitudes) / min(magnitudes) < 1.6


def test_alpha_over_r_is_the_only_scale() -> None:
    base = nn.Linear(8, 8)
    assert LoRALinear(base, r=8, alpha=16).scale == 2.0
    assert LoRALinear(nn.Linear(8, 8), r=16, alpha=32).scale == 2.0
    assert LoRALinear(nn.Linear(8, 8), r=16, alpha=16).scale == 1.0


def test_rank_must_be_positive() -> None:
    with pytest.raises(ValueError, match="rank must be at least 1"):
        LoRALinear(nn.Linear(4, 4), r=0)


def test_dropout_acts_on_the_adapter_input_only() -> None:
    """The base path is never dropped, so the frozen model stays deterministic."""
    base = nn.Linear(16, 16)
    layer = LoRALinear(base, r=4, alpha=8, dropout=0.9).train()
    layer.b.data.normal_(0.0, 0.5)
    x = torch.randn(4, 4, 16)
    torch.manual_seed(0)
    a = layer(x)
    torch.manual_seed(1)
    b = layer(x)
    assert not torch.allclose(a, b)  # the adapter path is stochastic
    layer.eval()
    torch.testing.assert_close(layer(x), layer(x))  # and deterministic in eval


# ---------------------------------------------------------------------------
# NF4 / QLoRA
# ---------------------------------------------------------------------------


def test_nf4_codebook_is_sixteen_levels_with_an_exact_zero() -> None:
    book = nf4_codebook()
    assert book.numel() == 16
    assert book.min() == -1.0 and book.max() == 1.0
    assert (book == 0.0).sum() == 1  # zero is represented exactly
    assert torch.all(book[1:] > book[:-1])  # monotone


def test_nf4_round_trip_is_close_and_exact_at_zero() -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 128) * 0.02
    w[0, :64] = 0.0  # padding and masked values are exactly zero
    q = quantize_nf4(w, block=64, double_quant=True)
    back = dequantize_nf4(q)
    assert back.shape == w.shape
    assert (back[0, :64] == 0.0).all()
    err = (back - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()
    assert err < 0.12  # four bits is four bits


def test_double_quantization_cuts_the_scale_overhead() -> None:
    """0.5 bits per parameter down to about 0.127, roughly 0.37 saved."""
    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.02
    plain = quantize_nf4(w, block=64, double_quant=False)
    doubled = quantize_nf4(w, block=64, double_quant=True)
    assert plain.bits_per_parameter == pytest.approx(4.5)
    assert doubled.bits_per_parameter == pytest.approx(4.127, abs=0.001)
    assert plain.bits_per_parameter - doubled.bits_per_parameter == pytest.approx(
        0.373, abs=0.001
    )


def test_blockwise_scales_contain_an_outlier() -> None:
    """One large value under a per-tensor scale compresses everything else."""
    w = torch.full((1, 128), 0.01)
    w[0, 0] = 100.0
    small_block = dequantize_nf4(quantize_nf4(w, block=64, double_quant=False))
    whole_tensor = dequantize_nf4(quantize_nf4(w, block=128, double_quant=False))
    ruined_small = (small_block[0, 64:] - w[0, 64:]).abs().mean()
    ruined_large = (whole_tensor[0, 64:] - w[0, 64:]).abs().mean()
    assert ruined_small < ruined_large


def test_qlora_wraps_the_quantized_layer_not_the_other_way_round() -> None:
    """Attach first and you quantize the adapter, which learns nothing."""
    model = tiny_gpt()
    replaced = apply_qlora(model, ATTENTION_TARGETS, r=4, alpha=8)
    assert replaced
    for path in replaced:
        module = model.get_submodule(path)
        assert isinstance(module, LoRALinear)
        assert isinstance(module.base, NF4Linear)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(n.endswith((".a", ".b")) for n in trainable)


def test_quantized_base_runs_and_stays_close_to_the_dense_one() -> None:
    dense = tiny_gpt(seed=3).eval()
    quant = tiny_gpt(seed=3).eval()
    quantize_linears_(quant)
    ids = batch(seed=2)
    with torch.no_grad():
        a = dense(ids).logits
        b = quant(ids).logits
    assert not torch.allclose(a, b)  # quantization is lossy
    assert (a - b).abs().max() < 1.0  # but not destructive at four bits


def test_quantization_skips_the_head_and_embedding() -> None:
    model = tiny_gpt()
    quantize_linears_(model)
    assert isinstance(model.lm_head, nn.Linear)
    assert not isinstance(model.lm_head, NF4Linear)


# ---------------------------------------------------------------------------
# Save, load, and the skew guard
# ---------------------------------------------------------------------------


def test_adapter_round_trips(tmp_path) -> None:
    model = tiny_gpt()
    apply_lora(model, ATTENTION_TARGETS, r=4, alpha=8)
    for p in model.parameters():
        if p.requires_grad:
            p.data.normal_(0.0, 0.02)
    fingerprint = base_fingerprint(model)
    save_adapter(model, tmp_path, fingerprint)

    fresh = tiny_gpt()
    apply_lora(fresh, ATTENTION_TARGETS, r=4, alpha=8)
    loaded = load_adapter(fresh, tmp_path)
    assert loaded
    fresh.eval()
    model.eval()
    ids = batch(seed=11)
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, fresh(ids).logits)


def test_loading_against_the_wrong_base_raises(tmp_path) -> None:
    """Version skew has no runtime symptom; this is the only thing that catches it."""
    model = tiny_gpt()
    apply_lora(model, ATTENTION_TARGETS, r=4, alpha=8)
    save_adapter(model, tmp_path, base_fingerprint(model))

    other = tiny_gpt()
    apply_lora(other, ATTENTION_TARGETS, r=4, alpha=8)
    with torch.no_grad():  # one step of continued pretraining, in effect
        other.embed_tokens.weight[0, 0] += 0.001
    with pytest.raises(AdapterBaseMismatch, match="no runtime symptom"):
        load_adapter(other, tmp_path)


def test_base_fingerprint_ignores_the_adapter(tmp_path) -> None:
    model = tiny_gpt()
    apply_lora(model, ATTENTION_TARGETS, r=4, alpha=8)
    before = base_fingerprint(model)
    for p in model.parameters():
        if p.requires_grad:
            p.data.normal_(0.0, 0.5)
    assert base_fingerprint(model) == before  # training the adapter is not skew


def test_save_refuses_a_model_with_no_adapter(tmp_path) -> None:
    with pytest.raises(ValueError, match="no adapter parameters"):
        save_adapter(tiny_gpt(), tmp_path, "deadbeef")


def test_adapter_report_is_the_preflight_check(tmp_path) -> None:
    model = tiny_gpt()
    apply_lora(model, ATTENTION_TARGETS, r=8, alpha=16)
    save_adapter(model, tmp_path, base_fingerprint(model))
    report = adapter_report(model, tmp_path)
    assert report["rank"] == 8
    assert set(report["targets"]) == set(ATTENTION_TARGETS)
    assert report["modules"] == 8
    assert report["trainable_params"] == report["adapter_params"]
    assert report["bytes_on_disk"] > 0
    assert len(report["base_sha256"]) == 64


# ---------------------------------------------------------------------------
# Multi-adapter serving
# ---------------------------------------------------------------------------


def test_batched_adapters_match_one_at_a_time() -> None:
    """One shared base GEMM, a per-request rank-r path, same answers."""
    torch.manual_seed(0)
    base = nn.Linear(16, 16, bias=False)
    server = MultiAdapterLinear(base)
    for i, name in enumerate(("tenant-a", "tenant-b")):
        server.add_adapter(
            name,
            torch.randn(4, 16) * 0.1,
            torch.randn(16, 4) * (0.1 * (i + 1)),
            scale=2.0,
        )
    x = torch.randn(4, 3, 16)
    ids = torch.tensor([0, 1, 0, -1])  # -1 serves the bare base in the same batch
    batched = server(x, ids)

    for row, adapter in enumerate([0, 1, 0, -1]):
        expected = base(x[row : row + 1])
        if adapter >= 0:
            holder = server.adapters[server.names[adapter]]
            expected = expected + holder.scale * (
                x[row : row + 1] @ holder.a.T @ holder.b.T
            )
        torch.testing.assert_close(batched[row : row + 1], expected)


def test_two_adapters_produce_different_output() -> None:
    torch.manual_seed(0)
    server = MultiAdapterLinear(nn.Linear(16, 16, bias=False))
    server.add_adapter("a", torch.randn(4, 16), torch.randn(16, 4), 1.0)
    server.add_adapter("b", torch.randn(4, 16), torch.randn(16, 4), 1.0)
    x = torch.randn(2, 2, 16)
    out = server(x, torch.tensor([0, 1]))
    assert not torch.allclose(out[0], out[1])


def test_duplicate_adapter_name_is_an_error() -> None:
    server = MultiAdapterLinear(nn.Linear(4, 4))
    server.add_adapter("a", torch.zeros(2, 4), torch.zeros(4, 2), 1.0)
    with pytest.raises(ValueError, match="already loaded"):
        server.add_adapter("a", torch.zeros(2, 4), torch.zeros(4, 2), 1.0)


def test_prefix_cache_key_includes_the_adapter() -> None:
    """Identical keys are the bug where one tenant produces another's style."""
    assert adapter_cache_key("hello", "a") != adapter_cache_key("hello", "b")
    assert adapter_cache_key("hello", None) != adapter_cache_key("hello", "a")
    assert adapter_cache_key("hello", "a") == adapter_cache_key("hello", "a")
