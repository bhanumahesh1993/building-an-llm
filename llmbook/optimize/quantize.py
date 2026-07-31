"""Quantization: the map, the formats, and the three algorithms.

Chapter 38 (Quantization).

A decode step reads every weight exactly once and uses it for a single token,
so at batch 1 the floor on step time is the time to move the weights. Store
each weight in 4 bits instead of 16 and the model is four times smaller, so
the floor drops by four and nothing else about the model changed. That is the
whole motivation, and it comes with a hard ceiling: **weight-only quantization
buys a decode speed-up equal to the compression ratio and not one percent
more.**

What is here, in the order Chapter 38 derives it:

* the affine and symmetric maps, ``quantize_int`` / ``dequantize``, plus the
  ``Delta / sqrt(12)`` error prediction the tests check against;
* the formats — INT8, INT4, FP8 (E4M3 and E5M2), NF4, and MXFP4 with its
  shared 8-bit power-of-two block exponent;
* the straight-through estimator, which is all of QAT;
* calibration, captured through forward hooks against the *partially
  quantized* model rather than the original;
* SmoothQuant, AWQ, and GPTQ, implemented rather than wrapped, because the
  chapter's argument is about what each one minimizes;
* a measurement harness that reports accuracy, size, and latency together
  with the configuration that produced them, since a number without its
  configuration is not a measurement of quantization loss.

Primary sources: GPTQ (Frantar et al., arXiv:2210.17323), AWQ (Lin et al.,
arXiv:2306.00978), SmoothQuant (Xiao et al., arXiv:2211.10438), NF4 and double
quantization from QLoRA (Dettmers et al., arXiv:2305.14314), and the MXFP4
block structure from the OCP Microscaling Formats specification. The
KV-cache accounting that competes with weights for bandwidth is PagedAttention
(Kwon et al., arXiv:2309.06180).

Nothing in this module imports bitsandbytes, Transformer Engine, or a CUDA
kernel. The CPU test suite is the point.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor, nn

QuantMethod = Literal["rtn", "awq", "gptq"]
FP8Format = Literal["e4m3", "e5m2"]

# NF4's sixteen levels: the quantiles of a standard normal, normalized so the
# outermost levels are +/-1. Reproduced from the QLoRA implementation
# (arXiv:2305.14314); they are not derivable in closed form because the
# construction splits the negative and positive halves to keep an exact zero.
NF4_LEVELS: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# E2M1: one sign bit, two exponent bits, one mantissa bit. Eight magnitudes,
# the largest of which is 6.0 = 1.5 * 2**2. That exponent of 2 is what the
# MXFP4 shared exponent is measured against.
E2M1_LEVELS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX_EXP = 2


@dataclass
class FloatFormat:
    """A minifloat's field widths and its largest finite magnitude."""

    exp_bits: int
    man_bits: int
    bias: int
    max_exp: int
    max_value: float

    @property
    def bits(self) -> int:
        return 1 + self.exp_bits + self.man_bits


# E4M3 and E5M2 as the deep-learning variants define them: E4M3 gives up the
# infinities to reach 448, E5M2 keeps IEEE's exponent semantics and reserves
# the top exponent, so its finite maximum is 57344.
FP8_FORMATS: dict[str, FloatFormat] = {
    "e4m3": FloatFormat(exp_bits=4, man_bits=3, bias=7, max_exp=8, max_value=448.0),
    "e5m2": FloatFormat(
        exp_bits=5, man_bits=2, bias=15, max_exp=15, max_value=57344.0
    ),
}


# ------------------------------------------------------------- the integer map


@dataclass
class QuantTensor:
    """Integer data plus the metadata needed to reconstruct it.

    Storing the configuration next to the data is not tidiness. The group size
    is not recoverable from the tensor shapes once the integers are packed,
    and a mismatch between the quantizer's group size and the kernel's is a
    silent wrong-answer bug rather than a crash.

    Attributes:
        q: ``(out, G, group)`` integer codes.
        scale: ``(out, G, 1)`` per-group scale.
        bits: Nominal bit width of ``q``.
        group: Weights sharing one scale.
        zero: ``(out, G, 1)`` zero point for the affine map, ``None`` when the
            map is symmetric.
    """

    q: Tensor
    scale: Tensor
    bits: int
    group: int
    zero: Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        out, groups, group = self.q.shape
        return out, groups * group

    def bits_per_weight(self, scale_bits: int = 16) -> float:
        """Effective width, metadata included. Divide file size by params."""
        per_group = self.bits * self.group + scale_bits
        if self.zero is not None:
            per_group += scale_bits
        return per_group / self.group

    def nbytes(self, scale_bits: int = 16) -> int:
        out, k = self.shape
        return int(out * k * self.bits_per_weight(scale_bits) / 8)


def quantize_int(w: Tensor, bits: int, group: int) -> QuantTensor:
    """Symmetric per-group round-to-nearest quantization."""
    out, k = w.shape                                  # (out, in)
    assert k % group == 0, "in-features must divide by group"
    wg = w.reshape(out, k // group, group)            # (out, G, group)
    qmax = 2 ** (bits - 1) - 1                        # 7 at bits=4
    scale = wg.abs().amax(dim=-1, keepdim=True) / qmax
    scale = scale.clamp(min=1e-8)                     # (out, G, 1)
    q = torch.round(wg / scale).clamp(-qmax - 1, qmax)
    return QuantTensor(q.to(torch.int8), scale, bits, group)


def dequantize(qt: QuantTensor) -> Tensor:
    out, groups, group = qt.q.shape                   # (out, G, group)
    w = qt.q.to(torch.float32) * qt.scale             # broadcast the scale
    if qt.zero is not None:
        w = (qt.q.to(torch.float32) - qt.zero) * qt.scale
    return w.reshape(out, groups * group)             # (out, in)


def quantize_affine(w: Tensor, bits: int, group: int) -> QuantTensor:
    """Affine (asymmetric) map: ``w_hat = s * (q - z)``.

    Costs a zero point and buys one extra level of range. Weight quantization
    is usually symmetric because ``z = 0`` lets the integer accumulation run
    first and the scale be applied once at the end; a zero point adds the
    cross term ``-s z sum_i x_i``, which is a reduction the kernel must carry.
    Post-SiLU activations are strongly asymmetric, which is where this earns
    its keep.
    """
    out, k = w.shape                                  # (out, in)
    assert k % group == 0, "in-features must divide by group"
    wg = w.reshape(out, k // group, group)            # (out, G, group)
    levels = 2**bits - 1
    lo = wg.amin(dim=-1, keepdim=True)                # (out, G, 1)
    hi = wg.amax(dim=-1, keepdim=True)                # (out, G, 1)
    scale = ((hi - lo) / levels).clamp(min=1e-8)      # (out, G, 1)
    zero = torch.round(-lo / scale)                   # (out, G, 1)
    q = torch.round(wg / scale + zero).clamp(0, levels)
    return QuantTensor(q.to(torch.int16), scale, bits, group, zero=zero)


def round_to_grid(w: Tensor, bits: int, scale: Tensor | None = None) -> Tensor:
    """Round onto the symmetric INT grid and return the *dequantized* value.

    With no ``scale`` the grid is set from ``w``'s own maximum, which is what
    a per-column caller wants. GPTQ passes the group's scale explicitly,
    because its whole method is that the grid must not move while the
    remaining columns are being compensated.
    """
    qmax = 2 ** (bits - 1) - 1
    if scale is None:
        scale = (w.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-8)
    q = torch.round(w / scale).clamp(-qmax - 1, qmax)
    return q * scale


def predicted_rms_error(w: Tensor, bits: int, group: int) -> float:
    """``Delta / sqrt(12)``, the uniform round-off model from Chapter 38.

    Round-to-nearest onto a grid of step ``Delta`` leaves a residual that is
    approximately uniform on ``[-Delta/2, Delta/2]``, whose variance is
    ``Delta**2 / 12``. The approximation visibly breaks at two or three bits,
    where the residual is no longer small against the grid.
    """
    out, k = w.shape
    wg = w.reshape(out, k // group, group)
    qmax = 2 ** (bits - 1) - 1
    step = 2.0 * wg.abs().amax(dim=-1).clamp(min=1e-8) / (2 * qmax)
    return float((step.pow(2) / 12.0).mean().sqrt())


def rms_error(a: Tensor, b: Tensor) -> float:
    return float((a - b).pow(2).mean().sqrt())


# ---------------------------------------------------------------- the formats


def quantize_nf4(w: Tensor, group: int = 64) -> QuantTensor:
    """4-bit NormalFloat: levels at the quantiles of a normal, not uniform.

    If the weights inside a block are approximately normal once divided by the
    block's maximum, placing the sixteen levels where the mass is beats
    spreading them evenly. QLoRA pairs this with double quantization, which
    quantizes the block scales themselves; ``quantize_double`` below does that
    and the paper reports it saving about 0.37 bits per parameter at block 64.
    """
    out, k = w.shape                                  # (out, in)
    assert k % group == 0, "in-features must divide by group"
    wg = w.reshape(out, k // group, group)            # (out, G, group)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    normed = wg / scale                               # (out, G, group) in [-1,1]
    levels = torch.tensor(NF4_LEVELS, dtype=w.dtype, device=w.device)
    # Nearest level by absolute difference. 16 levels is small enough that the
    # full (.., 16) comparison is cheaper than a searchsorted plus a fixup.
    idx = (normed.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    return QuantTensor(idx.to(torch.int8), scale, 4, group)


def dequantize_nf4(qt: QuantTensor) -> Tensor:
    out, groups, group = qt.q.shape                   # (out, G, group)
    levels = torch.tensor(NF4_LEVELS, dtype=qt.scale.dtype, device=qt.q.device)
    w = levels[qt.q.long()] * qt.scale                # (out, G, group)
    return w.reshape(out, groups * group)             # (out, in)


def quantize_double(scale: Tensor, bits: int = 8, group: int = 256) -> QuantTensor:
    """Quantize the block scales themselves (QLoRA's double quantization)."""
    flat = scale.reshape(1, -1)                       # (1, out*G)
    pad = (-flat.shape[1]) % group
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    return quantize_affine(flat, bits, group)


@dataclass
class MXTensor:
    """An MXFP4 tensor: E2M1 codes plus one shared exponent per block.

    Attributes:
        codes: ``(out, G, block)`` indices into ``E2M1_LEVELS``, sign-magnitude
            with the sign carried separately.
        signs: ``(out, G, block)`` in ``{-1, +1}``.
        shared_exp: ``(out, G)`` signed power-of-two exponent, one per block.
        block: Elements sharing an exponent. The specification fixes 32.
    """

    codes: Tensor
    signs: Tensor
    shared_exp: Tensor
    block: int = 32

    @property
    def shape(self) -> tuple[int, int]:
        out, groups, block = self.codes.shape
        return out, groups * block

    def bits_per_weight(self) -> float:
        """4 bits per element plus 8 for the block exponent: 4.25 at block 32."""
        return (4 * self.block + 8) / self.block


def quantize_mxfp4(w: Tensor, block: int = 32) -> MXTensor:
    """Microscaling FP4: 32 elements sharing one 8-bit power-of-two exponent.

    Structurally different from everything else in this module. There is no
    external FP16 scale; the block's scale *is* an exponent, so applying it is
    an exponent addition rather than a multiply, and the block size is part of
    the format rather than a convention layered on top. A tensor core can
    therefore be built to consume the blocks natively.

    The built-in inefficiency is the flip side of the same property: because
    the scale is itself a power of two, a block whose maximum falls just above
    a power of two wastes almost a full bit of range. That is the price of
    making the scale free to apply.
    """
    out, k = w.shape                                  # (out, in)
    assert k % block == 0, "in-features must divide by the MX block size"
    wg = w.reshape(out, k // block, block)            # (out, G, block)
    amax = wg.abs().amax(dim=-1)                      # (out, G)
    # Align the block maximum with E2M1's largest exponent. An all-zero block
    # has no logarithm; pin it at zero rather than letting -inf propagate.
    exp = torch.floor(torch.log2(amax.clamp(min=1e-30))) - E2M1_MAX_EXP
    exp = torch.where(amax > 0, exp, torch.zeros_like(exp))
    exp = exp.clamp(-127, 127)                        # (out, G) 8-bit signed
    scaled = wg / torch.exp2(exp).unsqueeze(-1)       # (out, G, block)
    levels = torch.tensor(E2M1_LEVELS, dtype=w.dtype, device=w.device)
    mag = scaled.abs().clamp(max=float(E2M1_LEVELS[-1]))
    codes = (mag.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    signs = torch.where(scaled < 0, -1.0, 1.0)        # (out, G, block)
    return MXTensor(codes.to(torch.uint8), signs.to(w.dtype), exp, block)


def dequantize_mxfp4(mx: MXTensor) -> Tensor:
    out, groups, block = mx.codes.shape               # (out, G, block)
    levels = torch.tensor(
        E2M1_LEVELS, dtype=mx.signs.dtype, device=mx.codes.device
    )
    mag = levels[mx.codes.long()]                     # (out, G, block)
    w = mag * mx.signs * torch.exp2(mx.shared_exp).unsqueeze(-1)
    return w.reshape(out, groups * block)             # (out, in)


def quantize_fp8(
    w: Tensor, fmt: FP8Format = "e4m3", group: int = 0
) -> tuple[Tensor, Tensor]:
    """Round onto an FP8 grid, returning ``(dequantized, scale)``.

    FP8's levels are spaced logarithmically, so its *relative* error is
    roughly constant across magnitudes rather than constant in absolute terms.
    That matches how network tensors are actually distributed, which is why
    FP8 tolerates outliers better than INT8 at the same width. E4M3 is the
    convention for forward-pass tensors, E5M2 where dynamic range matters more.

    ``group`` of 0 means one scale for the whole tensor.
    """
    spec = FP8_FORMATS[fmt]
    out, k = w.shape                                  # (out, in)
    g = group or k
    assert k % g == 0, "in-features must divide by group"
    wg = w.reshape(out, k // g, g)                    # (out, G, g)
    scale = (wg.abs().amax(dim=-1, keepdim=True) / spec.max_value).clamp(min=1e-12)
    x = wg / scale                                    # (out, G, g)
    # Decompose into exponent and mantissa by hand: pick the binade, then
    # round the mantissa to man_bits. Subnormals fall out of clamping the
    # exponent at its minimum instead of special-casing them.
    e = torch.floor(torch.log2(x.abs().clamp(min=1e-30)))
    e = e.clamp(min=float(1 - spec.bias), max=float(spec.max_exp))
    step = torch.exp2(e - spec.man_bits)              # (out, G, g)
    q = torch.round(x / step) * step
    q = q.clamp(-spec.max_value, spec.max_value)
    return (q * scale).reshape(out, k), scale


# ------------------------------------------------------------------ QAT (STE)


class FakeQuant(torch.autograd.Function):
    """Quantize in the forward pass, pass gradients straight through."""

    @staticmethod
    def forward(ctx, w: Tensor, bits: int, group: int) -> Tensor:
        return dequantize(quantize_int(w, bits, group))  # (out, in)

    @staticmethod
    def backward(ctx, g: Tensor) -> tuple[Tensor, None, None]:
        return g, None, None


def fake_quant(w: Tensor, bits: int = 4, group: int = 128) -> Tensor:
    """The straight-through estimator, as a function."""
    return FakeQuant.apply(w, bits, group)


class QATLinear(nn.Linear):
    """A linear layer that computes what the deployed model will compute.

    The forward pass quantizes and immediately dequantizes, so the loss is
    measured on the function that will actually be served, while the master
    weights accumulate updates in full precision. The backward pass is a lie:
    rounding has zero gradient almost everywhere, so ``FakeQuant`` substitutes
    the derivative of the identity, which points in a useful direction where
    the true one points nowhere.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        bits: int = 4,
        group: int = 128,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.bits = bits
        self.group = group

    def forward(self, x: Tensor) -> Tensor:
        w = fake_quant(self.weight, self.bits, self.group)  # (out, in)
        return torch.nn.functional.linear(x, w, self.bias)

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, bits: int = 4, group: int = 128
    ) -> QATLinear:
        out = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            bits=bits,
            group=group,
        )
        out.weight.data.copy_(linear.weight.data)
        if linear.bias is not None and out.bias is not None:
            out.bias.data.copy_(linear.bias.data)
        return out


# ----------------------------------------------------------------- calibration


@dataclass
class CalibrationSet:
    """The calibration corpus, as configuration rather than as an argument.

    A few hundred sequences of a thousand tokens is a normal size, because
    what is being estimated is a per-channel magnitude or a second-moment
    matrix and both converge quickly. The *distribution* matters far more than
    the count: a model calibrated on English web text and served on code has
    set its scales from the wrong channel statistics, and the loss lands on
    exactly the inputs you care about.

    The seed is part of the configuration. Two runs that sampled calibration
    data differently are not two runs of the same quantizer, and this field
    exists so that shows up in the report instead of as a mystery.
    """

    name: str
    seed: int
    n_sequences: int
    seq_len: int
    batches: list[Tensor] = field(default_factory=list)

    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "name": self.name,
                "seed": self.seed,
                "n_sequences": self.n_sequences,
                "seq_len": self.seq_len,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def capture_layer_inputs(
    model: nn.Module,
    layers: dict[str, nn.Linear],
    run: Callable[[], Any],
    max_rows: int = 4096,
) -> dict[str, Tensor]:
    """Record every named linear layer's input with forward hooks.

    Returns ``name -> (n, in_features)``. ``max_rows`` caps what is retained,
    because a few hundred sequences through a wide layer is gigabytes and the
    statistics converged long before that.

    The reason this exists rather than a manual forward pass is the ordering
    requirement in Chapter 38: layers must be quantized in sequence against
    the activations the *already quantized* prefix produces. Calibrating every
    layer against the original model's activations ignores the error
    accumulating through the stack, and the symptom is a model whose per-layer
    reconstruction errors all look fine and whose output does not.
    """
    captured: dict[str, list[Tensor]] = {name: [] for name in layers}
    handles = []

    def make_hook(name: str) -> Callable[..., None]:
        def hook(_mod: nn.Module, inputs: tuple[Any, ...], _out: Any) -> None:
            x = inputs[0].detach()
            captured[name].append(x.reshape(-1, x.shape[-1]).float())

        return hook

    for name, layer in layers.items():
        handles.append(layer.register_forward_hook(make_hook(name)))
    try:
        with torch.no_grad():
            run()
    finally:
        for handle in handles:
            handle.remove()

    out: dict[str, Tensor] = {}
    for name, rows in captured.items():
        if not rows:
            continue
        stacked = torch.cat(rows, dim=0)              # (n, in)
        out[name] = stacked[:max_rows]
    return out


def named_linears(module: nn.Module, skip: Sequence[str] = ()) -> dict[str, nn.Linear]:
    """Every ``nn.Linear`` under ``module``, minus the skipped name fragments.

    The defaults in ``scripts/quantize.py`` skip the embedding and the output
    head. The head is a single enormous matrix whose errors land directly on
    the logits, which is a different risk from a hidden layer's.
    """
    out: dict[str, nn.Linear] = {}
    for name, child in module.named_modules():
        if not isinstance(child, nn.Linear):
            continue
        if any(frag in name for frag in skip):
            continue
        out[name] = child
    return out


# ----------------------------------------------------------------- SmoothQuant


def smooth_scales(
    w: Tensor, x: Tensor, alpha: float = 0.5, eps: float = 1e-5
) -> Tensor:
    """SmoothQuant's per-input-channel migration factor.

    Activations are hard to quantize and weights are easy, so divide the
    activations by a per-channel factor and multiply the weights by the same
    one: for any diagonal ``S``, ``W x = (W S)(S^-1 x)`` exactly. The choice
    interpolates between the two extremes with a migration strength:

        s_i = max_t|x_t,i|**alpha / max_j|W_j,i|**(1 - alpha)

    At ``alpha = 0`` nothing moves; at 1 the weights absorb all of the
    activation range. The paper reports about 0.5 as a common working point.

    Args:
        w: ``(out, in)`` weights.
        x: ``(n, in)`` calibration activations.
        alpha: Migration strength.
    """
    act = x.abs().amax(dim=0).clamp(min=eps)          # (in,)
    wgt = w.abs().amax(dim=0).clamp(min=eps)          # (in,)
    return (act.pow(alpha) / wgt.pow(1.0 - alpha)).clamp(min=eps)  # (in,)


def apply_smoothing(w: Tensor, x: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(W * s, x / s)``, which computes the same product.

    In a real graph ``S`` is usually free, because the linear layer's input
    comes out of a normalization or a previous projection and the per-channel
    multiply folds into that layer's weights offline. Where it cannot be
    folded you pay one elementwise multiply, which is negligible at decode and
    not nothing at prefill.
    """
    return w * s.unsqueeze(0), x / s.unsqueeze(0)     # (out, in), (n, in)


# ------------------------------------------------------------------------ AWQ


def search_scale(w: Tensor, x: Tensor, bits: int, group: int) -> Tensor:
    """Per-input-channel scale minimising this layer's output error."""
    act = x.abs().mean(dim=0)                    # (in,) calibration
    ref = x @ w.t()                              # (n, out) reference
    best, best_err = torch.ones_like(act), float("inf")
    for alpha in torch.linspace(0.0, 1.0, 21):
        s = act.pow(alpha).clamp(min=1e-5)
        s = s / s.mean()                         # keep magnitudes sane
        wq = dequantize(quantize_int(w * s, bits, group)) / s
        err = (x @ wq.t() - ref).pow(2).mean().item()
        if err < best_err:
            best, best_err = s, err
    return best


def awq_quantize(
    w: Tensor, x: Tensor, bits: int = 4, group: int = 128
) -> tuple[QuantTensor, Tensor]:
    """Activation-aware weight quantization. Returns ``(qt, scale)``.

    The observation is that the error a quantized weight introduces into the
    output is weighted by the activation it multiplies, so salience should be
    measured on the activation side rather than the weight side. The naive
    protection is mixed precision, which is a nightmare in a kernel; AWQ's
    contribution is that scaling the salient channels up before quantizing and
    down after achieves the same thing with one dtype.

    Note the objective ``search_scale`` minimizes: the *output* error
    ``||Wx - W_hat x||`` on real activations, not the weight reconstruction
    error ``||W - W_hat||`` that round-to-nearest minimizes. That is why
    calibration data is needed at all.

    The returned scale must be applied to the layer's input, or folded into
    the preceding layer, for the dequantized weights to be correct.
    """
    s = search_scale(w, x, bits, group)               # (in,)
    qt = quantize_int(w * s.unsqueeze(0), bits, group)
    return qt, s


def awq_dequantize(qt: QuantTensor, s: Tensor) -> Tensor:
    """Undo the AWQ scaling, giving weights comparable to the original."""
    return dequantize(qt) / s.unsqueeze(0)            # (out, in)


# ----------------------------------------------------------------------- GPTQ


def inverse_hessian(
    x: Tensor, damping: float = 0.01
) -> Tensor:
    """Cholesky factor of ``H^-1`` for ``H = 2 X X^T``, GPTQ's stabilization.

    Expanding ``||WX - W_hat X||^2`` leaves ``H = 2 X X^T`` as the only
    data-dependent term, which plays the role of a Hessian. It is frequently
    singular, so a fraction of the mean diagonal is added before inverting;
    without the damping the first near-zero eigenvalue turns the compensation
    update into noise and the quantized layer is worse than round-to-nearest.

    Args:
        x: ``(n, in)`` calibration activations.
        damping: Fraction of the mean diagonal added to it.
    """
    k = x.shape[1]
    h = 2.0 * (x.t() @ x)                             # (in, in)
    diag = torch.arange(k, device=x.device)
    dead = h[diag, diag] == 0
    # A channel that is exactly zero across the whole calibration set carries
    # no information about its weights. Pin its diagonal so the factorization
    # succeeds and its column is quantized by plain rounding.
    h[diag[dead], diag[dead]] = 1.0
    h[diag, diag] += damping * torch.diagonal(h).mean()
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    return torch.linalg.cholesky(hinv, upper=True)    # (in, in) upper


def gptq_quantize(
    w: Tensor,
    x: Tensor,
    bits: int = 4,
    group: int = 128,
    damping: float = 0.01,
) -> QuantTensor:
    """Quantize one column at a time and let the rest compensate.

    Rounding column ``j`` incurs a known error, and the not-yet-quantized
    columns in the same row can be adjusted to cancel most of its effect on
    the layer's output. The optimal correction follows from the inverse
    Hessian:

        w_{j+1:} <- w_{j+1:} - (delta_j / [H^-1]_jj) [H^-1]_{j, j+1:}

    Rows are independent because each output channel has its own weights, so
    the whole thing is one loop over input dimensions with every row updated
    at once. Processing all rows in the same column order is what lets the
    Hessian work be shared, which is the paper's tractability contribution
    along with the Cholesky and the lazy batched updates.

    Args:
        w: ``(out, in)`` weights. Not modified; a copy is compensated.
        x: ``(n, in)`` calibration activations.
        bits: Grid width.
        group: Weights sharing one scale.
        damping: Passed to ``inverse_hessian``.
    """
    out_features, k = w.shape                         # (out, in)
    assert k % group == 0, "in-features must divide by group"
    hinv = inverse_hessian(x.float(), damping)        # (in, in)
    w = w.float().clone()                             # compensated in place
    out = torch.zeros_like(w)                         # (out, in) dequantized
    qmax = 2 ** (bits - 1) - 1
    # Scales come from the *original* weights, group by group, and do not move
    # while the group is being processed. Recomputing them from compensated
    # weights makes the grid chase its own error and the loop diverges.
    wg = w.reshape(out_features, k // group, group)
    scale = (wg.abs().amax(dim=-1) / qmax).clamp(min=1e-8)  # (out, G)

    for j in range(k):                                # one column at a time
        w_j = w[:, j].clone()                         # (out,)
        q_j = round_to_grid(w_j, bits, scale[:, j // group])  # onto the grid
        out[:, j] = q_j
        err = (w_j - q_j) / hinv[j, j]                # scaled residual
        w[:, j + 1:] -= err[:, None] * hinv[j, j + 1:][None, :]

    q = torch.round(
        out.reshape(out_features, k // group, group) / scale.unsqueeze(-1)
    ).clamp(-qmax - 1, qmax)
    return QuantTensor(q.to(torch.int8), scale.unsqueeze(-1), bits, group)


def rtn_quantize(w: Tensor, x: Tensor | None = None, **kw: Any) -> QuantTensor:
    """Round-to-nearest, the baseline. ``x`` is accepted and ignored."""
    return quantize_int(w, kw.get("bits", 4), kw.get("group", 128))


# --------------------------------------------------------------- layer driver


@dataclass
class QuantConfig:
    """What ``scripts/quantize.py`` reads from a config file.

    Attributes:
        method: ``rtn``, ``awq``, or ``gptq``.
        bits: Grid width.
        group: Weights sharing one scale. The cheapest lever there is: going
            from per-tensor to group-128 costs an eighth of a bit per weight
            and typically recovers more than an entire extra bit of precision
            would.
        skip: Name fragments never quantized. The embedding and the output
            head by default.
        smooth_alpha: SmoothQuant migration strength, or ``None`` to skip it.
        error_threshold: Report, rather than silently accept, any layer whose
            relative reconstruction error exceeds this.
    """

    method: QuantMethod = "rtn"
    bits: int = 4
    group: int = 128
    skip: tuple[str, ...] = ("embed", "lm_head")
    smooth_alpha: float | None = None
    error_threshold: float = 0.1

    def fingerprint(self) -> str:
        payload = json.dumps(self.__dict__, sort_keys=True, default=list)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def quantize_linear(
    w: Tensor, x: Tensor | None, cfg: QuantConfig
) -> tuple[Tensor, dict[str, float]]:
    """Quantize one layer's weights, returning ``(w_hat, diagnostics)``.

    ``x`` may be ``None`` only for ``rtn``: the other two methods minimize an
    output error and cannot be run without activations.
    """
    if cfg.method != "rtn" and x is None:
        raise ValueError(f"method {cfg.method!r} needs calibration activations")

    smoothed = w
    if cfg.smooth_alpha is not None and x is not None:
        s = smooth_scales(w, x, cfg.smooth_alpha)
        smoothed, x = apply_smoothing(w, x, s)

    if cfg.method == "rtn":
        w_hat = dequantize(quantize_int(smoothed, cfg.bits, cfg.group))
    elif cfg.method == "awq":
        assert x is not None
        qt, s = awq_quantize(smoothed, x, cfg.bits, cfg.group)
        w_hat = awq_dequantize(qt, s)
    elif cfg.method == "gptq":
        assert x is not None
        w_hat = dequantize(gptq_quantize(smoothed, x, cfg.bits, cfg.group))
    else:
        raise ValueError(f"unknown method {cfg.method!r}")

    diag = {"weight_rms_error": rms_error(w_hat, smoothed)}
    if x is not None:
        ref = x @ smoothed.t()                        # (n, out)
        got = x @ w_hat.t()                           # (n, out)
        denom = float(ref.pow(2).mean().sqrt()) or 1.0
        diag["output_rel_error"] = rms_error(got, ref) / denom
    return w_hat, diag


def quantize_model(
    model: nn.Module,
    activations: dict[str, Tensor],
    cfg: QuantConfig,
) -> dict[str, dict[str, float]]:
    """Quantize every eligible linear layer in place. Returns per-layer errors.

    Print the result sorted descending before shipping anything. The
    distribution should be smooth; a single layer an order of magnitude worse
    than the rest is the bug, and it is invisible in perplexity because
    perplexity is an average and is insensitive to occasional catastrophic
    tokens.
    """
    report: dict[str, dict[str, float]] = {}
    for name, layer in named_linears(model, cfg.skip).items():
        x = activations.get(name)
        with torch.no_grad():
            w_hat, diag = quantize_linear(layer.weight.data.float(), x, cfg)
            layer.weight.data.copy_(w_hat.to(layer.weight.dtype))
        report[name] = diag
    return report


def layers_over_threshold(
    report: dict[str, dict[str, float]], cfg: QuantConfig
) -> list[str]:
    return sorted(
        name
        for name, diag in report.items()
        if diag.get("output_rel_error", 0.0) > cfg.error_threshold
    )


# ------------------------------------------------------- accuracy/size/latency


@dataclass
class VariantReport:
    """One row of the accuracy-size-latency table, with its configuration.

    The column that is not printed but must exist is the evaluation
    configuration hash, identical across every row. If it is not identical the
    rows cannot be compared, and Chapter 51 makes that a release gate.
    """

    name: str
    bits_per_weight: float
    size_bytes: int
    score: float | None
    decode_ms: float | None
    eval_config_hash: str
    quant_config_hash: str
    calibration: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        return {
            "variant": self.name,
            "bits_per_weight": round(self.bits_per_weight, 3),
            "size_gib": round(self.size_bytes / 2**30, 4),
            "score": self.score,
            "decode_ms": self.decode_ms,
            "eval_config": self.eval_config_hash,
            "quant_config": self.quant_config_hash,
            "calibration": self.calibration,
            **self.notes,
        }


def model_bytes(model: nn.Module, bits_per_weight: float = 16.0) -> int:
    """Weight bytes at a stated width. Size is arithmetic, not a measurement."""
    n = sum(p.numel() for p in model.parameters())
    return int(n * bits_per_weight / 8)


def decode_ceiling_tokens_per_s(
    n_params: int, bits_per_weight: float, bandwidth_bytes_per_s: float
) -> float:
    """Bandwidth-derived ceiling on batch-1 decode, from Chapter 38.

    Make this prediction before running anything. Comparing it against the
    measurement is the fastest diagnosis available: far below it means the
    kernel is dequantizing into HBM, or the step is launch-bound, or the KV
    cache is dominating. At the ceiling, quantizing further is the only
    remaining lever.
    """
    weight_bytes = n_params * bits_per_weight / 8
    if weight_bytes <= 0 or bandwidth_bytes_per_s <= 0:
        return 0.0
    return bandwidth_bytes_per_s / weight_bytes


def time_decode(
    step: Callable[[], Any], n_steps: int = 20, warmup: int = 3
) -> float:
    """Median milliseconds per decode step. Median, because the first few
    steps carry allocator and cache warm-up that nobody will pay again."""
    for _ in range(warmup):
        step()
    times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        step()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


def measure_variants(
    variants: dict[str, nn.Module],
    *,
    quant_cfg: QuantConfig,
    eval_config_hash: str,
    score_fn: Callable[[nn.Module], float] | None = None,
    step_fn: Callable[[nn.Module], Callable[[], Any]] | None = None,
    bits: dict[str, float] | None = None,
    calibration: CalibrationSet | None = None,
) -> list[VariantReport]:
    """Run every variant through one frozen configuration, in one session.

    This function takes ``eval_config_hash`` rather than computing one,
    because the point is that the caller pins it once and every row carries
    the same value. A helper that generated a fresh hash per row would defeat
    the entire discipline it exists to enforce.
    """
    reports = []
    for name, model in variants.items():
        bpw = (bits or {}).get(name, 16.0)
        reports.append(
            VariantReport(
                name=name,
                bits_per_weight=bpw,
                size_bytes=model_bytes(model, bpw),
                score=score_fn(model) if score_fn else None,
                decode_ms=time_decode(step_fn(model)) if step_fn else None,
                eval_config_hash=eval_config_hash,
                quant_config_hash=quant_cfg.fingerprint(),
                calibration=calibration.fingerprint() if calibration else None,
            )
        )
    return reports


def quant_report(
    reports: Iterable[VariantReport], per_layer: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """The ``quant_report.json`` payload ``scripts/quantize.py`` writes."""
    rows = [r.as_row() for r in reports]
    worst = sorted(
        per_layer.items(),
        key=lambda kv: kv[1].get("output_rel_error", 0.0),
        reverse=True,
    )[:5]
    return {
        "variants": rows,
        "per_layer_error": per_layer,
        "worst_layers": [name for name, _ in worst],
    }


def bits_per_weight_from_file(size_bytes: int, n_params: int) -> float:
    """Divide the file by the parameter count. A GGUF's effective width is not
    the number in its name, because the mixed tensor assignment moves it."""
    if n_params <= 0:
        return math.nan
    return 8.0 * size_bytes / n_params


# ------------------------------------------------------------- the CLI driver


def _calibration_batches(
    model: nn.Module,
    tokenizer: Any,
    corpus: str | None,
    n_sequences: int,
    seq_len: int,
    seed: int,
) -> tuple[list[Tensor], CalibrationSet]:
    """Build calibration batches, and record honestly what they were.

    With no corpus this falls back to uniform random token ids, which is *not*
    a calibration set: it has none of the per-channel structure the three
    algorithms exist to exploit, so the scales it produces are close to
    round-to-nearest's. The fallback exists so the pipeline runs end to end on
    a laptop with nothing downloaded, and the returned ``CalibrationSet`` says
    ``random`` so the report cannot claim otherwise.
    """
    from pathlib import Path

    torch.manual_seed(seed)
    vocab = getattr(model, "config", None)
    vocab_size = getattr(vocab, "vocab_size", 256)
    name = "random"
    batches: list[Tensor] = []

    if corpus and Path(corpus).exists():
        name = Path(corpus).name
        text = Path(corpus).read_text(errors="replace")
        ids = tokenizer.encode(text)
        for i in range(n_sequences):
            start = (i * seq_len) % max(len(ids) - seq_len, 1)
            window = ids[start : start + seq_len]
            if len(window) < seq_len:
                break
            batches.append(torch.tensor([window], dtype=torch.long))
    if not batches:
        batches = [
            torch.randint(0, vocab_size, (1, seq_len)) for _ in range(n_sequences)
        ]
    return batches, CalibrationSet(
        name=name,
        seed=seed,
        n_sequences=len(batches),
        seq_len=seq_len,
    )


def run(cfg: dict[str, Any], evaluate: bool = False) -> str:
    """What ``scripts/quantize.py`` calls. Writes ``quant_report.json``.

    Layers are quantized in order against activations captured from the
    *already quantized* prefix, which is the detail that is easy to get wrong:
    calibrating every layer against the original model's activations ignores
    the error accumulating through the stack, and the symptom is a set of
    per-layer errors that all look fine and an output that does not.
    """
    import json as _json
    from pathlib import Path

    from llmbook.serve.engine import load_model

    model, tokenizer = load_model(cfg.get("checkpoint"), cfg.get("config"))
    quant_cfg = QuantConfig(
        method=cfg.get("method", "rtn"),
        bits=int(cfg.get("bits", 4)),
        group=int(cfg.get("group_size", 128)),
        skip=tuple(cfg.get("skip_layers") or ("embed", "lm_head")),
        smooth_alpha=cfg.get("smooth_alpha"),
    )
    batches, calib = _calibration_batches(
        model,
        tokenizer,
        cfg.get("calibration"),
        int(cfg.get("calibration_samples", 32)),
        int(cfg.get("seq_len", 64)),
        int(cfg.get("seed", 0)),
    )

    layers = named_linears(model, quant_cfg.skip)
    report: dict[str, dict[str, float]] = {}
    # Sequential, in module order, so each layer's inputs come from the
    # partially quantized model in front of it.
    for name, layer in layers.items():
        captured = capture_layer_inputs(
            model, {name: layer}, lambda: [model(b) for b in batches]
        )
        x = captured.get(name)
        with torch.no_grad():
            w_hat, diag = quantize_linear(layer.weight.data.float(), x, quant_cfg)
            layer.weight.data.copy_(w_hat.to(layer.weight.dtype))
        report[name] = diag

    n_params = sum(p.numel() for p in model.parameters())
    bpw = QuantTensor(
        torch.zeros(1, 1, quant_cfg.group, dtype=torch.int8),
        torch.zeros(1, 1, 1),
        quant_cfg.bits,
        quant_cfg.group,
    ).bits_per_weight()
    variant = VariantReport(
        name=f"{quant_cfg.method}-int{quant_cfg.bits}-g{quant_cfg.group}",
        bits_per_weight=bpw,
        size_bytes=int(n_params * bpw / 8),
        score=None,
        decode_ms=None,
        eval_config_hash=str(cfg.get("eval_config_hash", "unset")),
        quant_config_hash=quant_cfg.fingerprint(),
        calibration=calib.fingerprint(),
        notes={"calibration_name": calib.name, "evaluated": bool(evaluate)},
    )
    payload = quant_report([variant], report)
    payload["config"] = {**quant_cfg.__dict__, "skip": list(quant_cfg.skip)}
    payload["calibration"] = calib.__dict__ | {"batches": len(batches)}
    payload["calibration"].pop("batches_tensor", None)

    out = Path(cfg.get("out") or "out/quantized")
    out.mkdir(parents=True, exist_ok=True)
    (out / "quant_report.json").write_text(
        _json.dumps(payload, indent=2, default=str) + "\n"
    )
    model.save_pretrained(out)

    over = layers_over_threshold(report, quant_cfg)
    lines = [
        f"method           {quant_cfg.method}",
        f"bits/weight      {bpw:.3f} (nominal {quant_cfg.bits}, group "
        f"{quant_cfg.group})",
        f"layers           {len(report)}",
        f"calibration      {calib.name} ({len(batches)} sequences, "
        f"seed {calib.seed})",
        f"size             {variant.size_bytes / 2**20:.2f} MiB",
        f"worst layers     {', '.join(payload['worst_layers'][:3]) or 'none'}",
        f"over threshold   {len(over)}",
        f"wrote            {out / 'quant_report.json'}",
    ]
    if calib.name == "random":
        lines.append(
            "NOTE             calibration was random ids, not a corpus; the "
            "scales are not meaningful"
        )
    return "\n".join(lines)


def render_report(path: Any) -> str:
    """Format an existing ``quant_report.json`` as the chapter's table."""
    import json as _json
    from pathlib import Path

    p = Path(path)
    if p.is_dir():
        p = p / "quant_report.json"
    payload = _json.loads(p.read_text())
    rows = payload.get("variants", [])
    header = f"{'variant':<28}{'bits/w':>8}{'size GiB':>10}{'score':>10}  config"
    lines = [header, "-" * len(header)]
    for row in rows:
        score = "n/a" if row.get("score") is None else f"{row['score']:.4f}"
        lines.append(
            f"{row['variant']:<28}{row['bits_per_weight']:>8.3f}"
            f"{row['size_gib']:>10.4f}{score:>10}  {row['eval_config']}"
        )
    hashes = {row.get("eval_config") for row in rows}
    if len(hashes) > 1:
        lines.append(
            "WARNING: the evaluation config hash differs between rows, so "
            "these numbers are not comparable (Ch25, Ch38)."
        )
    return "\n".join(lines)


def sweep_group_size(cfg: dict[str, Any], sizes: list[int]) -> str:
    """Reconstruction error against group size, on one layer's weights.

    The right group size is model-specific and the sweep takes minutes, which
    makes it the one thing worth trying beyond the defaults.
    """
    from llmbook.serve.engine import load_model

    model, _ = load_model(cfg.get("checkpoint"), cfg.get("config"))
    layers = named_linears(model, tuple(cfg.get("skip_layers") or ()))
    if not layers:
        return "no linear layers to sweep"
    name, layer = next(iter(layers.items()))
    w = layer.weight.data.float()
    bits = int(cfg.get("bits", 4))
    lines = [f"layer {name}  shape {tuple(w.shape)}  bits {bits}", ""]
    lines.append(f"{'group':>8}{'rms err':>12}{'bits/weight':>14}")
    for size in sizes:
        group = w.shape[1] if size in (-1, 0) else size
        if w.shape[1] % group:
            lines.append(f"{group:>8}{'skipped (does not divide)':>26}")
            continue
        qt = quantize_int(w, bits, group)
        lines.append(
            f"{group:>8}{rms_error(dequantize(qt), w):>12.6f}"
            f"{qt.bits_per_weight():>14.3f}"
        )
    return "\n".join(lines)
