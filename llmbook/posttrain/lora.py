"""LoRA and QLoRA: low-rank adapters, NF4 bases, merging, multi-adapter serving.

Chapter 42 (Parameter-Efficient Fine-Tuning).

Constrain a weight update to rank ``r`` and by the definition of rank it
factors: ``dW = BA`` with ``B`` of shape ``(d, r)`` and ``A`` of shape
``(r, k)``. Train those, freeze ``W0``, and the forward pass becomes
``h = W0 x + (alpha/r) B A x``. Everything else in this module is consequences.

Three lines in :class:`LoRALinear` carry the whole argument.

``requires_grad_(False)`` on the base is what removes it from the optimizer's
view, and it is why the memory saving is real: the twelve bytes per parameter
of AdamW state and FP32 master weights now apply to the adapter, not to the
model. Note what does *not* move — activations. Backpropagation to ``A`` in
layer 3 still travels through layers 4 to 32, so LoRA does not make the
backward pass shorter, it makes it cheaper to remember what the backward pass
produced. That gap is exactly what QLoRA closes.

``torch.zeros`` for ``B`` makes the adapter a no-op at step zero, so the
adapted model *is* the base model bit for bit and the adapter is a strict,
detachable addition. Initialize both randomly and the first forward pass is
already damaged; initialize both to zero and the gradient is identically zero
forever, because ``d(BA)/dA ∝ B = 0`` and ``d(BA)/dB ∝ A = 0``. Exactly one of
the two must be zero.

``alpha / r`` is the decoupling. Each entry of ``BAx`` is a sum over ``r``
intermediate terms, so without the division, doubling ``r`` changes the
effective size of the update at a fixed learning rate and every hyperparameter
you tuned at ``r = 8`` is wrong at ``r = 16``. ``r`` buys capacity; ``alpha/r``
buys magnitude. Because ``alpha`` and the learning rate multiply the same
quantity they are not independent knobs — fix ``alpha = 2r`` and tune the
learning rate alone.

On NF4: Chapter 38's ``llmbook/optimize/quantize.py`` owns the tensor-level
codec, and this module owns the ``nn.Module`` that Chapter 42 needs —
:class:`NF4Linear`, a frozen layer that dequantizes on the fly. Writing the
quantization as a layer is what lets :class:`LoRALinear` wrap it without
knowing anything about quantization, because it only ever calls
``self.base(x)``. The codebook is taken from ``llmbook.optimize.quantize`` when
that module is importable so the two cannot drift apart, with a local copy of
the same sixteen published values as the fallback.

Primary sources: Hu et al., LoRA, ICLR 2022, arXiv:2106.09685 (the low-rank
hypothesis, the ``alpha/r`` scaling, the zero-initialization of ``B``, the
attention-projection target set); Dettmers et al., QLoRA, NeurIPS 2023,
arXiv:2305.14314 (NF4, double quantization, paged optimizers). Batched
heterogeneous adapter serving follows S-LoRA, MLSys 2024, and Punica,
MLSys 2024.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

#: The order to reach for, if you are unsure. Attention only, then attention
#: plus the FFN, then everything. The FFN holds roughly two thirds of a block's
#: parameters and Part I, Chapter 11 argued it is the model's memory, so a
#: fine-tune that needs to change *what the model produces* rather than *what
#: it attends to* is starved by an attention-only target set.
ATTENTION_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
FFN_TARGETS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
ALL_LINEAR_TARGETS: tuple[str, ...] = ATTENTION_TARGETS + FFN_TARGETS


# ---------------------------------------------------------------------------
# NF4
# ---------------------------------------------------------------------------


def nf4_codebook(dtype: torch.dtype = torch.float32) -> Tensor:
    r"""The sixteen 4-bit NormalFloat levels, in ``[-1, 1]``.

    Quantization maps a continuous weight to one of ``2^b`` levels, and where
    you put the levels is a design choice. INT4 spaces them uniformly, which is
    optimal if the values are uniformly distributed. The weights of a trained
    transformer are not: they are approximately zero-centered and roughly
    normal. For a known distribution the motivated choice is *quantile*
    quantization — place the levels so each bin receives equal probability mass,
    which maximizes the entropy of the code and therefore the information the
    four bits carry.

    One adjustment to the naive construction: the codebook is asymmetric so
    that zero is represented *exactly*. Padding and masked values are exactly
    zero, and quantizing them to a small nonzero number introduces a bias that
    is easy to trace and hard to explain.

    These are the published NF4 values rather than quantiles recomputed here,
    so a tensor quantized by this module and one quantized by ``bitsandbytes``
    land on the same codes. Chapter 38's table is preferred when that module is
    importable, because two copies of sixteen magic numbers is exactly the kind
    of duplication that drifts silently.
    """
    try:
        from llmbook.optimize.quantize import NF4_LEVELS

        return torch.tensor(list(NF4_LEVELS), dtype=dtype)
    except ImportError:
        pass
    values = [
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
    ]
    return torch.tensor(values, dtype=dtype)


@dataclass
class NF4Tensor:
    """A blockwise-quantized tensor: codes, block scales, and the shape.

    Blockwise is not an implementation convenience. One large value in a tensor
    of a hundred million would, under a per-tensor scale, compress every other
    weight toward zero; under a per-64 scale it ruins one block.

    ``scale_codes``/``scale_scales`` hold the double-quantized block scales.
    One FP32 scale per 64 weights is 0.5 bits per parameter, a 12.5% overhead
    on the thing you were shrinking. Quantizing the scales to 8 bits in groups
    of 256, with their own FP32 scale, brings it to ``8/64 + 32/(64*256)``,
    about 0.127 bits per parameter.
    """

    codes: Tensor  # (n/2,) uint8, two 4-bit codes per byte
    shape: tuple[int, ...]
    block: int
    scales: Tensor | None = None  # (n_blocks,) fp32 when not double-quantized
    scale_codes: Tensor | None = None  # (n_blocks,) uint8
    scale_scales: Tensor | None = None  # (n_groups,) fp32
    scale_group: int = 256

    @property
    def bits_per_parameter(self) -> float:
        overhead = (
            8.0 / self.block + 32.0 / (self.block * self.scale_group)
            if self.scale_codes is not None
            else 32.0 / self.block
        )
        return 4.0 + overhead


def quantize_nf4(
    w: Tensor, *, block: int = 64, double_quant: bool = True, scale_group: int = 256
) -> NF4Tensor:
    """Quantize a weight tensor to NF4 with blockwise absmax scales."""
    flat = w.detach().float().reshape(-1)
    n = flat.numel()
    pad = (-n) % block
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype)])
    blocks = flat.view(-1, block)  # (n_blocks, block)
    scales = blocks.abs().amax(dim=1).clamp_min(1e-12)  # (n_blocks,)
    normed = blocks / scales.unsqueeze(1)  # (n_blocks, block) in [-1, 1]

    book = nf4_codebook()
    codes = (normed.unsqueeze(-1) - book).abs().argmin(dim=-1).to(torch.uint8)
    codes = codes.reshape(-1)  # (n_padded,)
    packed = (codes[0::2] << 4) | codes[1::2]  # (n_padded/2,) two per byte

    out = NF4Tensor(codes=packed, shape=tuple(w.shape), block=block)
    if double_quant:
        s = scales
        gpad = (-s.numel()) % scale_group
        if gpad:
            s = torch.cat([s, torch.zeros(gpad, dtype=s.dtype)])
        groups = s.view(-1, scale_group)
        gscale = groups.abs().amax(dim=1).clamp_min(1e-12)  # (n_groups,)
        out.scale_codes = (
            (groups / gscale.unsqueeze(1) * 255.0).round().clamp(0, 255).to(torch.uint8)
        ).reshape(-1)[: scales.numel()]
        out.scale_scales = gscale
        out.scale_group = scale_group
    else:
        out.scales = scales
    return out


def dequantize_nf4(q: NF4Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """Reconstruct the BF16/FP32 weight. Storage is four bits; arithmetic is not.

    QLoRA is a memory technique, not a speed technique. On a
    memory-bandwidth-bound decode step it can be faster; on a compute-bound
    prefill it is usually slower, because of exactly this call.
    """
    hi = (q.codes >> 4).to(torch.long)
    lo = (q.codes & 0x0F).to(torch.long)
    codes = torch.stack([hi, lo], dim=1).reshape(-1)  # (n_padded,)
    book = nf4_codebook()
    normed = book[codes].view(-1, q.block)  # (n_blocks, block)

    if q.scale_codes is not None:
        assert q.scale_scales is not None
        n_blocks = normed.size(0)
        gpad = (-n_blocks) % q.scale_group
        sc = q.scale_codes.to(torch.float32)
        if gpad:
            sc = torch.cat([sc, torch.zeros(gpad, dtype=sc.dtype)])
        groups = sc.view(-1, q.scale_group) / 255.0
        scales = (groups * q.scale_scales.unsqueeze(1)).reshape(-1)[:n_blocks]
    else:
        assert q.scales is not None
        scales = q.scales

    flat = (normed * scales.unsqueeze(1)).reshape(-1)
    n = int(torch.tensor(q.shape).prod())
    return flat[:n].view(q.shape).to(dtype)


class NF4Linear(nn.Module):
    """A frozen linear layer stored in four bits, dequantized on the fly.

    Deliberately a *layer* rather than a script, which is what lets
    :class:`LoRALinear` wrap it without knowing anything about quantization —
    it only ever calls ``self.base(x)``.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        block: int = 64,
        double_quant: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.compute_dtype = base.weight.dtype
        q = quantize_nf4(base.weight, block=block, double_quant=double_quant)
        self.register_buffer("codes", q.codes)
        self.register_buffer(
            "scales", q.scales if q.scales is not None else torch.empty(0)
        )
        self.register_buffer(
            "scale_codes",
            q.scale_codes if q.scale_codes is not None else torch.empty(0),
        )
        self.register_buffer(
            "scale_scales",
            q.scale_scales if q.scale_scales is not None else torch.empty(0),
        )
        self.block = block
        self.scale_group = q.scale_group
        self.double_quant = double_quant
        self.shape = tuple(base.weight.shape)
        self.bias = base.bias

    def _tensor(self) -> NF4Tensor:
        return NF4Tensor(
            codes=self.codes,
            shape=self.shape,
            block=self.block,
            scales=self.scales if self.scales.numel() else None,
            scale_codes=self.scale_codes if self.scale_codes.numel() else None,
            scale_scales=self.scale_scales if self.scale_scales.numel() else None,
            scale_group=self.scale_group,
        )

    def dequantize(self) -> Tensor:
        return dequantize_nf4(self._tensor(), dtype=self.compute_dtype)

    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.linear(x, self.dequantize(), self.bias)

    def extra_repr(self) -> str:
        bits = self._tensor().bits_per_parameter
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"block={self.block}, double_quant={self.double_quant}, "
            f"bits_per_param={bits:.3f}"
        )


def quantize_linears_(
    model: nn.Module,
    *,
    block: int = 64,
    double_quant: bool = True,
    skip: Sequence[str] = ("lm_head", "embed_tokens"),
) -> list[str]:
    """Replace every ``nn.Linear`` leaf with an :class:`NF4Linear`, in place.

    The embedding and output head are skipped by default: they are large, and
    quantizing the head is the change most likely to show up as a quality drop
    you then blame on the adapter.
    """
    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, nn.Linear) or child_name in skip:
                continue
            setattr(
                module,
                child_name,
                NF4Linear(child, block=block, double_quant=double_quant),
            )
            replaced.append(f"{name}.{child_name}".lstrip("."))
    return replaced


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Frozen base linear plus a trainable rank-r update."""

    def __init__(
        self,
        base: nn.Module,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError("rank must be at least 1")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)  # frozen, no grad buffer
        d_out, d_in = _base_shape(base)  # (d, k)
        self.r = r
        self.alpha = alpha
        self.a = nn.Parameter(torch.empty(r, d_in))  # (r, k)
        self.b = nn.Parameter(torch.zeros(d_out, r))  # (d, r)
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, T, k) -> (B, T, d)."""
        out = self.base(x)  # (B, T, d)
        # Dropout acts on the adapter's *input*, not its output, so the base
        # path is never dropped: the frozen model stays deterministic and only
        # the thing being trained is regularized.
        lora = self.drop(x) @ self.a.T @ self.b.T  # (B, T, d)
        return out + self.scale * lora

    def delta(self) -> Tensor:
        """The update this adapter represents, ``(d, k)``."""
        return self.scale * (self.b @ self.a)

    def extra_repr(self) -> str:
        return f"r={self.r}, alpha={self.alpha}, scale={self.scale}"


def _base_shape(base: nn.Module) -> tuple[int, int]:
    if isinstance(base, nn.Linear):
        return base.weight.shape[0], base.weight.shape[1]
    if isinstance(base, NF4Linear):
        return base.out_features, base.in_features
    raise TypeError(f"cannot wrap {type(base).__name__} with a LoRA adapter")


def apply_lora(
    model: nn.Module,
    targets: Sequence[str],
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.0,
) -> list[str]:
    """Replace named nn.Linear leaves with LoRALinear. Returns paths.

    Print the returned list and read it. If it is empty because your model
    calls its projections ``wq`` instead of ``q_proj``, you will otherwise
    train nothing at all and watch a loss curve that never moves — and the
    optimizer will not complain, because an empty parameter list is legal.
    """
    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, (nn.Linear, NF4Linear)):
                continue
            if child_name not in targets:
                continue
            setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
            replaced.append(f"{name}.{child_name}".lstrip("."))
    # Belt-and-braces: freeze everything except adapter parameters by name. It
    # exists because the most common LoRA bug is silently training more than
    # you meant to, and a name-based sweep is easier to assert on than a tree
    # walk that has to be right about every wrapper.
    for p_name, p in model.named_parameters():
        p.requires_grad_(p_name.endswith(".a") or p_name.endswith(".b"))
    return replaced


def apply_qlora(
    model: nn.Module,
    targets: Sequence[str],
    r: int = 16,
    alpha: int = 32,
    block: int = 64,
    double_quant: bool = True,
) -> list[str]:
    """Quantize every Linear to NF4, then attach adapters to targets.

    Order matters and is not interchangeable. Quantize first, then attach, so
    the adapters wrap the quantized layers. Attach first and you quantize the
    adapter as well, which trains a four-bit parameter with a BF16 optimizer
    and produces a run that appears to work and learns nothing.

    A discrepancy this recipe does not address, worth knowing before accepting
    it: LoRA's ``B = 0`` guarantees the adapted model at step zero equals the
    base. Under QLoRA the base at step zero is ``Q(W0)``, not ``W0``, so the
    quantization error is present from the first step and the adapter spends
    capacity undoing it before it spends any on your task. At four bits that is
    usually tolerable; at lower bit widths it is not, and LoftQ (ICLR 2024)
    closes the gap by initializing the adapter to approximate the quantization
    error rather than to approximate nothing.
    """
    quantize_linears_(model, block=block, double_quant=double_quant)
    return apply_lora(model, targets, r=r, alpha=alpha)


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Fold every adapter into its base weight. Returns count merged.

    Correctly merged, LoRA has *zero* inference overhead, which is not true of
    prefix tuning or of any method that adds tokens or layers. Three cases
    where you should not merge: when serving many adapters from one base, since
    a merged model is a full model again; when the base is quantized, for the
    reason below; and when you may need to revert, since an unmerged adapter is
    a reversible change and a merged one is not.
    """
    n = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if not isinstance(child, LoRALinear):
                continue
            if isinstance(child.base, NF4Linear):
                # There is no BF16 weight to add into. The honest operation is
                # dequantize, add, and then either keep BF16 or requantize --
                # and requantizing loses information a second time, so the
                # delta you just added may not survive it. Fail loudly rather
                # than produce a model quietly worse than the unmerged one.
                raise TypeError(
                    f"{name}.{child_name} wraps a quantized base; dequantize it "
                    "first (dequantize_base) and decide explicitly whether to "
                    "requantize, because merging into NF4 is lossy"
                )
            delta = child.scale * (child.b @ child.a)  # (d, k)
            child.base.weight.add_(delta.to(child.base.weight.dtype))
            setattr(module, child_name, child.base)
            n += 1
    return n


@torch.no_grad()
def dequantize_base(model: nn.Module) -> int:
    """Turn every :class:`NF4Linear` back into an ``nn.Linear``, in place.

    The explicit step :func:`merge_lora` refuses to take for you.
    """
    n = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            target = child.base if isinstance(child, LoRALinear) else child
            if not isinstance(target, NF4Linear):
                continue
            dense = nn.Linear(
                target.in_features, target.out_features, bias=target.bias is not None
            )
            dense.weight.copy_(target.dequantize())
            if target.bias is not None:
                dense.bias.copy_(target.bias)
            dense.weight.requires_grad_(False)
            if isinstance(child, LoRALinear):
                child.base = dense
            else:
                setattr(module, child_name, dense)
            n += 1
    return n


# ---------------------------------------------------------------------------
# Multi-adapter serving
# ---------------------------------------------------------------------------


class MultiAdapterLinear(nn.Module):
    """One shared base, ``n`` adapters, one batch, a per-request adapter index.

    The shape observation that makes it work: in ``h_i = W0 x_i + s B_j A_j
    x_i`` the first term is identical for every request in the batch, because
    ``W0`` is shared. Only the second term is per-request. So the expensive
    ``d x k`` GEMM batches normally across every tenant, and the adapter
    contribution becomes a segmented pair of skinny GEMMs: gather the rows
    belonging to each adapter, apply that adapter, scatter the result back.

    The arithmetic overhead is ``r(d + k) / dk``, under one percent at ``r=16``
    and ``d=k=4096``. Do not quote that number as the throughput cost. Decode
    is memory-bandwidth-bound, not arithmetic-bound, and the adapter path costs
    two additional kernel launches and two additional passes over data per
    adapted layer, so the measured overhead lands well above the FLOP ratio and
    how far above depends entirely on kernel quality. This implementation is
    the readable segmented version, not a fused kernel; measure your stack.
    """

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.adapters = nn.ModuleDict()
        self.names: list[str] = []

    def add_adapter(self, name: str, a: Tensor, b: Tensor, scale: float) -> None:
        if name in self.adapters:
            raise ValueError(f"adapter {name!r} already loaded")
        holder = nn.Module()
        holder.a = nn.Parameter(a.clone(), requires_grad=False)  # (r, k)
        holder.b = nn.Parameter(b.clone(), requires_grad=False)  # (d, r)
        holder.scale = scale
        self.adapters[name] = holder
        self.names.append(name)

    def forward(self, x: Tensor, adapter_ids: Tensor) -> Tensor:
        """x: (B, T, k), adapter_ids: (B,) index into ``self.names``.

        ``-1`` means "no adapter", which is how the base model is served in the
        same batch as its tenants.
        """
        out = self.base(x)  # (B, T, d) shared, batched normally
        for i, name in enumerate(self.names):
            rows = (adapter_ids == i).nonzero(as_tuple=True)[0]  # gather
            if rows.numel() == 0:
                continue
            holder = self.adapters[name]
            xi = x.index_select(0, rows)  # (n_i, T, k)
            delta = (xi @ holder.a.T @ holder.b.T) * holder.scale  # (n_i, T, d)
            out = out.index_copy(0, rows, out.index_select(0, rows) + delta)  # scatter
        return out


def adapter_cache_key(prompt_key: str, adapter: str | None) -> str:
    """Prefix-cache key that includes the adapter identity.

    Two requests with an identical prompt prefix but different adapters must
    not share a cache entry, because their KV values differ. This is a
    correctness bug that presents as one tenant's model producing another
    tenant's style, and it is the kind of thing that ends up in an incident
    report rather than a bug tracker.
    """
    return f"{adapter or '-'}\0{prompt_key}"


# ---------------------------------------------------------------------------
# Save, load, report
# ---------------------------------------------------------------------------


class AdapterBaseMismatch(RuntimeError):
    """Raised when an adapter is loaded against a base it was not trained on."""


def base_fingerprint(model: nn.Module) -> str:
    """SHA-256 over the base (non-adapter) parameters, in name order.

    An adapter is only meaningful against the exact base it was trained on.
    Change the base by one step of continued pretraining and every adapter is
    silently wrong: no error, no shape mismatch, just degraded output. There is
    no runtime symptom that will tell you, which is why this is written into
    the adapter's metadata and checked at load.
    """
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        if name.endswith(".a") or name.endswith(".b"):
            continue
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().to(torch.float32).numpy().tobytes())
    for name, buf in sorted(model.named_buffers()):
        h.update(name.encode("utf-8"))
        h.update(buf.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _infer_rank(state: dict[str, Tensor]) -> int:
    for k, v in state.items():
        if k.endswith(".a"):
            return int(v.shape[0])
    return 0


def _infer_targets(state: dict[str, Tensor]) -> list[str]:
    return sorted({k.rsplit(".", 2)[-2] for k in state if k.endswith((".a", ".b"))})


def adapter_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {
        k: v for k, v in model.state_dict().items() if k.endswith((".a", ".b"))
    }


def save_adapter(model: nn.Module, path: Path | str, base_hash: str) -> Path:
    """Write adapter tensors plus the base fingerprint they assume.

    ``base_sha256`` costs nothing to write and converts a silent quality
    regression into a load-time error. safetensors when it is installed, for
    the reason Part III, Chapter 51 gives about pickle: an adapter is
    executable configuration, and loading one from an untrusted source into a
    process holding other tenants' traffic deserves the same scrutiny as
    loading a plugin.
    """
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    state = adapter_state_dict(model)
    if not state:
        raise ValueError("no adapter parameters found; did apply_lora match anything?")
    metadata = {
        "base_sha256": base_hash,
        "r": str(_infer_rank(state)),
        "targets": ",".join(_infer_targets(state)),
    }
    try:
        from safetensors.torch import save_file
    except ImportError:
        torch.save(
            {"state": state, "metadata": metadata}, out / "adapter.pt"
        )
        (out / "adapter_config.json").write_text(json.dumps(metadata, indent=2))
        return out / "adapter.pt"
    save_file(
        {k: v.contiguous() for k, v in state.items()},
        str(out / "adapter.safetensors"),
        metadata=metadata,
    )
    (out / "adapter_config.json").write_text(json.dumps(metadata, indent=2))
    return out / "adapter.safetensors"


def load_adapter_state(path: Path | str) -> tuple[dict[str, Tensor], dict[str, str]]:
    """Read an adapter written by :func:`save_adapter`."""
    p = Path(path)
    if p.is_dir():
        for name in ("adapter.safetensors", "adapter.pt"):
            if (p / name).exists():
                p = p / name
                break
        else:
            raise FileNotFoundError(f"no adapter file in {p}")
    if p.suffix == ".safetensors":
        from safetensors import safe_open

        state: dict[str, Tensor] = {}
        with safe_open(str(p), framework="pt") as fh:
            metadata = dict(fh.metadata() or {})
            # safe_open exposes `.keys()` and nothing iterable, so this is the
            # tensor list rather than a dict's keys view.
            names = list(fh.keys())
            for key in names:
                state[key] = fh.get_tensor(key)
        return state, metadata
    blob = torch.load(p, map_location="cpu", weights_only=True)
    return blob["state"], blob["metadata"]


def load_adapter(
    model: nn.Module, path: Path | str, *, base_hash: str | None = None
) -> list[str]:
    """Load adapter tensors into a model, refusing on base mismatch.

    Pass ``base_hash=None`` to compute it from the model, which is what you
    want; pass it explicitly only when the base is sharded and you recorded the
    fingerprint elsewhere.
    """
    state, metadata = load_adapter_state(path)
    expected = metadata.get("base_sha256", "")
    actual = base_hash if base_hash is not None else base_fingerprint(model)
    if expected and actual and expected != actual:
        raise AdapterBaseMismatch(
            f"adapter was trained against base {expected[:12]} but this model "
            f"is {actual[:12]}; loading it anyway degrades output with no "
            "runtime symptom"
        )
    missing = model.load_state_dict(state, strict=False)
    unexpected = list(missing.unexpected_keys)
    if unexpected:
        raise KeyError(f"adapter carries keys this model has no slot for: {unexpected}")
    return sorted(state)


def trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def adapter_report(model: nn.Module, path: Path | str | None = None) -> dict[str, Any]:
    """Rank, targets, trainable count, adapter size, base fingerprint.

    The one-command sanity check to run before shipping any adapter. Compare
    the trainable count against ``r(d + k)`` times your layer count; a mismatch
    of orders of magnitude tells you immediately that something on the base
    still has ``requires_grad=True``.
    """
    state = adapter_state_dict(model)
    report: dict[str, Any] = {
        "modules": len([m for m in model.modules() if isinstance(m, LoRALinear)]),
        "rank": _infer_rank(state),
        "targets": _infer_targets(state),
        "trainable_params": trainable_parameters(model),
        "adapter_params": sum(v.numel() for v in state.values()),
        "base_sha256": base_fingerprint(model),
    }
    if path is not None:
        p = Path(path)
        files = list(p.glob("adapter.*")) if p.is_dir() else [p]
        report["bytes_on_disk"] = sum(f.stat().st_size for f in files if f.exists())
    return report


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI
    parser = argparse.ArgumentParser(prog="python -m llmbook.posttrain.lora")
    parser.add_argument("--report", metavar="ADAPTER", required=True)
    args = parser.parse_args(argv)
    state, metadata = load_adapter_state(args.report)
    print(json.dumps({"metadata": metadata, "tensors": sorted(state)}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
