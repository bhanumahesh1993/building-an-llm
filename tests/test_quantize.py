"""Quantization: the map, the error theory, the formats, the algorithms.

Chapter 38 (Quantization).

Five properties the chapter argues for, each of which would silently produce a
worse model if it broke:

* quantize-then-dequantize error is bounded by the predicted ``Delta/sqrt(12)``,
  which checks the map and the error theory together;
* the symmetric INT8 path is *exact* for values already on the grid, so any
  loss measured on a real tensor is round-off and nothing else;
* a group of 128 beats a per-tensor scale on a tensor with an injected
  outlier, which is the granularity claim and the cheapest lever available;
* MXFP4 shares one power-of-two exponent per block of 32, so scaling a whole
  block by a power of two moves the exponent and leaves the codes alone;
* GPTQ and AWQ both beat round-to-nearest on *output* error at the same bit
  width, which is the only claim that justifies their extra complexity.
"""

from __future__ import annotations

import pytest
import torch

from llmbook.optimize.quantize import (
    E2M1_LEVELS,
    QuantConfig,
    apply_smoothing,
    dequantize,
    dequantize_mxfp4,
    dequantize_nf4,
    fake_quant,
    predicted_rms_error,
    quantize_affine,
    quantize_fp8,
    quantize_int,
    quantize_linear,
    quantize_mxfp4,
    quantize_nf4,
    rms_error,
    search_scale,
    smooth_scales,
)


@pytest.fixture()
def weights() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(64, 256)


@pytest.fixture()
def activations() -> torch.Tensor:
    """Calibration activations with the outlier structure SmoothQuant reports.

    A handful of input channels are large for nearly every token, which is a
    structural property of a trained network rather than noise, and it is what
    makes activation-aware methods worth anything at all. Without it, AWQ and
    GPTQ have nothing to exploit and the test would pass for the wrong reason.
    """
    torch.manual_seed(1)
    x = torch.randn(256, 256)
    x[:, :8] *= 30.0
    return x


# ---------------------------------------------------------------------------
# The map and its error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_round_trip_error_is_bounded(weights: torch.Tensor, bits: int) -> None:
    got = rms_error(dequantize(quantize_int(weights, bits, 128)), weights)
    predicted = predicted_rms_error(weights, bits, 128)
    # The uniform-residual model is an approximation, so the measurement is
    # allowed a margin either side. It visibly breaks below about 4 bits,
    # where the residual stops being small against the grid.
    assert got <= predicted * 1.35
    assert got >= predicted * 0.5


def test_symmetric_int8_is_exact_for_representable_values() -> None:
    """Values already on the grid must come back bit for bit.

    Constructed so each group's maximum is exactly ``qmax * scale``; otherwise
    the quantizer derives a different scale from the data and the round trip
    is lossy for a reason that has nothing to do with the map.
    """
    torch.manual_seed(0)
    group = 32
    scale = torch.rand(8, 4, 1) * 0.01 + 0.001
    codes = torch.randint(-127, 128, (8, 4, group)).float()
    codes[:, :, 0] = 127.0                       # pin the group maximum
    exact = (codes * scale).reshape(8, 4 * group)
    qt = quantize_int(exact, 8, group)
    assert torch.equal(dequantize(qt), exact)


def test_group_scale_beats_per_tensor_with_an_outlier(
    weights: torch.Tensor,
) -> None:
    """Granularity is the cheapest lever, and this is the measurement."""
    w = weights.clone()
    w[0, 0] = 50.0 * float(weights.abs().max())
    fine = rms_error(dequantize(quantize_int(w, 4, 128)), w)
    coarse = rms_error(dequantize(quantize_int(w, 4, w.shape[1])), w)
    assert fine < coarse


def test_quantization_is_idempotent(weights: torch.Tensor) -> None:
    """Quantizing an already-dequantized tensor returns the same integers.

    If it does not, the scale computation is not deterministic, and two runs
    of the same pipeline produce two different checkpoints.
    """
    first = quantize_int(weights, 4, 128)
    second = quantize_int(dequantize(first), 4, 128)
    assert torch.equal(first.q, second.q)


def test_affine_map_handles_asymmetry() -> None:
    """Post-SiLU activations are strongly asymmetric, which is where the zero
    point earns the cross term it costs the kernel."""
    torch.manual_seed(0)
    x = torch.rand(16, 64) * 4.0 + 1.0           # entirely positive
    affine = rms_error(dequantize(quantize_affine(x, 4, 64)), x)
    symmetric = rms_error(dequantize(quantize_int(x, 4, 64)), x)
    assert affine < symmetric


def test_bits_per_weight_accounts_for_metadata() -> None:
    """Group 128 at 4 bits is 4.125, not 4. Divide the file by the params."""
    torch.manual_seed(0)
    qt = quantize_int(torch.randn(8, 256), 4, 128)
    assert qt.bits_per_weight(scale_bits=16) == pytest.approx(4.125)
    assert quantize_int(torch.randn(8, 256), 4, 32).bits_per_weight() == pytest.approx(
        4.5
    )


# ---------------------------------------------------------------------------
# The formats
# ---------------------------------------------------------------------------


def test_mxfp4_shares_one_exponent_per_block(weights: torch.Tensor) -> None:
    """One 8-bit power-of-two exponent per 32 elements, and 4.25 bits total."""
    mx = quantize_mxfp4(weights, block=32)
    out, k = weights.shape
    assert mx.codes.shape == (out, k // 32, 32)
    assert mx.shared_exp.shape == (out, k // 32)
    assert mx.bits_per_weight() == pytest.approx(4.25)
    assert mx.shape == (out, k)


def test_mxfp4_block_exponent_absorbs_a_power_of_two(
    weights: torch.Tensor,
) -> None:
    """Scale one block by 8 and only its exponent moves.

    That is what "the block's scale *is* an exponent" means, and it is why
    applying it is an exponent addition rather than a multiply. If the codes
    changed too, the shared exponent is not being derived from the block
    maximum and the format's whole hardware argument is gone.
    """
    base = quantize_mxfp4(weights, block=32)
    scaled = weights.clone()
    scaled[:, :32] *= 8.0                        # 2**3, exactly representable
    shifted = quantize_mxfp4(scaled, block=32)
    assert torch.equal(shifted.codes[:, 0], base.codes[:, 0])
    torch.testing.assert_close(
        shifted.shared_exp[:, 0] - base.shared_exp[:, 0],
        torch.full((weights.shape[0],), 3.0),
    )
    # Every other block is untouched.
    assert torch.equal(shifted.codes[:, 1:], base.codes[:, 1:])


def test_mxfp4_round_trip_uses_only_e2m1_levels(weights: torch.Tensor) -> None:
    mx = quantize_mxfp4(weights, block=32)
    recon = dequantize_mxfp4(mx)
    assert recon.shape == weights.shape
    ratio = (recon / torch.exp2(mx.shared_exp).repeat_interleave(32, dim=1)).abs()
    levels = torch.tensor(E2M1_LEVELS)
    assert bool((ratio.unsqueeze(-1) - levels).abs().amin(dim=-1).max() < 1e-5)


def test_nf4_beats_uniform_int4_on_normal_weights(weights: torch.Tensor) -> None:
    """NF4 places its levels where a normal's mass actually is."""
    nf4 = rms_error(dequantize_nf4(quantize_nf4(weights, 64)), weights)
    int4 = rms_error(dequantize(quantize_int(weights, 4, 64)), weights)
    assert nf4 < int4


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_fp8_relative_error_is_scale_invariant(fmt: str) -> None:
    """FP8's levels are logarithmic, so relative error barely moves with
    magnitude. That is the property that makes it tolerate outliers better
    than INT8 at the same width."""
    torch.manual_seed(0)
    small = torch.randn(8, 128) * 1e-3
    large = small * 1e4
    q_small, _ = quantize_fp8(small, fmt)  # type: ignore[arg-type]
    q_large, _ = quantize_fp8(large, fmt)  # type: ignore[arg-type]
    rel_small = rms_error(q_small, small) / float(small.pow(2).mean().sqrt())
    rel_large = rms_error(q_large, large) / float(large.pow(2).mean().sqrt())
    assert rel_small == pytest.approx(rel_large, rel=1e-3)


# ---------------------------------------------------------------------------
# The algorithms
# ---------------------------------------------------------------------------


def test_search_scale_degenerates_to_ones_on_uniform_activations(
    weights: torch.Tensor,
) -> None:
    """No channel is salient, so there is nothing to protect."""
    x = torch.ones(64, weights.shape[1])
    s = search_scale(weights, x, 4, 128)
    torch.testing.assert_close(s, torch.ones_like(s), rtol=0, atol=1e-6)


def test_gptq_beats_round_to_nearest_on_output_error(
    weights: torch.Tensor, activations: torch.Tensor
) -> None:
    """The only claim that justifies GPTQ's extra complexity."""
    _, rtn = quantize_linear(weights, activations, QuantConfig("rtn", 4, 128))
    _, gptq = quantize_linear(weights, activations, QuantConfig("gptq", 4, 128))
    assert gptq["output_rel_error"] < rtn["output_rel_error"]


def test_awq_beats_round_to_nearest_on_output_error(
    weights: torch.Tensor, activations: torch.Tensor
) -> None:
    _, rtn = quantize_linear(weights, activations, QuantConfig("rtn", 4, 128))
    _, awq = quantize_linear(weights, activations, QuantConfig("awq", 4, 128))
    assert awq["output_rel_error"] < rtn["output_rel_error"]


def test_gptq_trades_weight_error_for_output_error(
    weights: torch.Tensor, activations: torch.Tensor
) -> None:
    """Round-to-nearest minimizes the wrong thing, and this is the proof.

    GPTQ's reconstruction is *worse* by weight error than plain rounding,
    because it deliberately moves the surviving weights off their nearest grid
    points to cancel the error already committed. The objective is
    ``||Wx - W_hat x||``, not ``||W - W_hat||``.
    """
    _, rtn = quantize_linear(weights, activations, QuantConfig("rtn", 4, 128))
    _, gptq = quantize_linear(weights, activations, QuantConfig("gptq", 4, 128))
    assert gptq["weight_rms_error"] > rtn["weight_rms_error"]
    assert gptq["output_rel_error"] < rtn["output_rel_error"]


def test_smoothing_preserves_the_product(
    weights: torch.Tensor, activations: torch.Tensor
) -> None:
    """``W x = (W S)(S^-1 x)`` exactly, which is the whole of SmoothQuant."""
    s = smooth_scales(weights, activations, alpha=0.5)
    w_s, x_s = apply_smoothing(weights, activations, s)
    torch.testing.assert_close(
        x_s @ w_s.t(), activations @ weights.t(), rtol=1e-5, atol=1e-3
    )


def test_smoothing_narrows_the_activation_range(
    weights: torch.Tensor, activations: torch.Tensor
) -> None:
    """Difficulty migrates from the operand that cannot absorb it."""
    s = smooth_scales(weights, activations, alpha=0.5)
    _, x_s = apply_smoothing(weights, activations, s)
    before = float(activations.abs().amax(dim=0).max() / activations.abs().mean())
    after = float(x_s.abs().amax(dim=0).max() / x_s.abs().mean())
    assert after < before


def test_missing_calibration_is_an_error_not_a_default(
    weights: torch.Tensor,
) -> None:
    """AWQ and GPTQ minimize an output error and cannot run without inputs."""
    with pytest.raises(ValueError, match="needs calibration activations"):
        quantize_linear(weights, None, QuantConfig("gptq", 4, 128))


# ---------------------------------------------------------------------------
# QAT
# ---------------------------------------------------------------------------


def test_straight_through_estimator_passes_the_gradient() -> None:
    """The backward is the derivative of the identity, substituted because the
    true one is zero almost everywhere and points nowhere."""
    torch.manual_seed(0)
    w = torch.randn(8, 64, requires_grad=True)
    out = fake_quant(w, 4, 32)
    out.sum().backward()
    assert w.grad is not None
    torch.testing.assert_close(w.grad, torch.ones_like(w))


def test_fake_quant_forward_is_the_deployed_function() -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 64)
    torch.testing.assert_close(
        fake_quant(w, 4, 32), dequantize(quantize_int(w, 4, 32))
    )


# ---------------------------------------------------------------------------
# The CLI driver
# ---------------------------------------------------------------------------


def test_run_writes_a_report_that_names_its_calibration(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The calibration set is part of the configuration, so it is in the file.

    Two quantization runs of the same checkpoint that sampled calibration data
    differently are not two runs of the same quantizer, and without this field
    the difference shows up as an unexplained accuracy gap months later.
    """
    import json

    from llmbook.optimize.quantize import render_report, run, sweep_group_size

    summary = run(
        {
            "config": "tiny",
            "method": "rtn",
            "bits": 4,
            "group_size": 32,
            "calibration_samples": 2,
            "seq_len": 16,
            "out": str(tmp_path / "q"),
        }
    )
    assert "bits/weight      4.500" in summary
    # The fallback calibration is random ids, and the report says so instead
    # of implying the scales mean something.
    assert "NOTE" in summary and "random" in summary

    payload = json.loads((tmp_path / "q" / "quant_report.json").read_text())
    assert payload["variants"][0]["calibration"]
    assert payload["calibration"]["name"] == "random"
    assert payload["calibration"]["seed"] == 0
    assert payload["config"]["group"] == 32
    assert payload["per_layer_error"]

    table = render_report(tmp_path / "q")
    assert "rtn-int4-g32" in table

    sweep = sweep_group_size({"config": "tiny", "bits": 4}, [8, 32, -1])
    assert "bits/weight" in sweep
