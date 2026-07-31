"""The splice, and the placeholder-aware collator that feeds it.

Chapter 46 (Multimodal Language Models).

The text is tokenized with a reserved placeholder token where the image
belongs, and the collator replaces each placeholder's embedding row with the
projected image vectors. That keeps the language model's forward pass
completely unchanged: it still reads and writes a ``(B, T, C)`` residual
stream, and it never asks where those vectors came from.

**The count check is the most valuable four lines in the module.** The
overwhelmingly common multimodal bug is a mismatch between how many
placeholder tokens the template emitted and how many tokens the vision stack
produced. Without the check it manifests as a silent shape broadcast or an
off-by-a-few misalignment that shifts every image token one position and
degrades quality in a way no metric localizes. With it, you get a hard failure
at the exact point where the two disagree.

Two more failures this module is shaped to prevent.

*The placeholder was tokenized as ordinary text.* The special token was never
registered in the tokenizer, so the splice mask matched nothing and the model
answered as if it had never seen the image. ``assert_placeholder_registered``
is the check, and it belongs in the same test that covers the tokenizer
contract.

*The multimodal path was not a no-op on text.* A batch with no images must
produce logits bitwise identical to the base language model's on the same
input. If it does not, you have introduced a regression into every text
capability you had, and ``tests/test_multimodal.py -k identity`` is the
assertion that catches it before evaluation does.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from llmbook.multimodal.projector import VisionConfig


def splice(
    embeds: Tensor, ids: Tensor, img: Tensor, placeholder_id: int
) -> Tensor:
    """Write projected image vectors over placeholder positions.

    embeds: (B, T, C) text embeddings. img: (K, C) image tokens,
    K equal to the total count of placeholder_id in ids.
    """
    mask = ids == placeholder_id  # (B, T)
    if int(mask.sum()) != img.shape[0]:
        raise ValueError("placeholder count != image token count")
    out = embeds.clone()
    out[mask] = img.to(out.dtype)  # (B, T, C)
    return out


def count_placeholders(ids: Tensor, placeholder_id: int) -> int:
    """How many image tokens this batch's template asked for."""
    return int((ids == placeholder_id).sum())


def expand_placeholders(
    ids: Sequence[int], placeholder_id: int, tokens_per_image: int
) -> list[int]:
    """Turn one placeholder per image into ``tokens_per_image`` of them.

    The chat template emits a single ``<image>`` token per image, because that
    is what a human writes and what a template can express. The number it
    expands to is a property of the vision configuration — patch size,
    resolution, pooling factor, tiling — and it is part of the model contract:
    a checkpoint shipped without a documented placeholder convention cannot be
    loaded by anyone.
    """
    out: list[int] = []
    for token in ids:
        if token == placeholder_id:
            out.extend([placeholder_id] * tokens_per_image)
        else:
            out.append(int(token))
    return out


@dataclass
class MultimodalBatch:
    """One collated batch: ids, the pixels they refer to, and the mask."""

    input_ids: Tensor  # (B, T)
    labels: Tensor | None = None  # (B, T)
    pixel_values: Tensor | None = None  # (B_img, 3, H, W)
    attention_mask: Tensor | None = None  # (B, T)
    n_images: int = 0

    @property
    def has_images(self) -> bool:
        return self.pixel_values is not None and self.pixel_values.numel() > 0

    def image_token_count(self, placeholder_id: int) -> int:
        return count_placeholders(self.input_ids, placeholder_id)


@dataclass
class MultimodalCollator:
    """Pad, expand placeholders, stack pixels, and check the counts.

    ``assistant_only_loss`` masks the prompt out of the loss, which is
    Chapter 27's chat-template contract with one addition: the image tokens
    are part of the prompt and must be masked too. Training a language model
    to predict its own image tokens teaches it to hallucinate image content
    from text, which is a failure mode with no obvious symptom.
    """

    config: VisionConfig
    pad_id: int = 0
    ignore_index: int = -100
    assistant_only_loss: bool = True
    seen_counts: list[tuple[int, int]] = field(default_factory=list)

    def __call__(
        self,
        examples: Sequence[dict[str, object]],
    ) -> MultimodalBatch:
        """Collate ``{"input_ids", "pixel_values", "prompt_len"}`` dicts."""
        expanded = [
            expand_placeholders(
                list(ex["input_ids"]),  # type: ignore[arg-type]
                self.config.placeholder_id,
                self.config.tokens_per_image,
            )
            for ex in examples
        ]
        width = max((len(row) for row in expanded), default=0)
        input_ids = torch.full((len(expanded), width), self.pad_id, dtype=torch.long)
        attention = torch.zeros((len(expanded), width), dtype=torch.long)
        labels = torch.full(
            (len(expanded), width), self.ignore_index, dtype=torch.long
        )
        for i, row in enumerate(expanded):
            input_ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)  # (T,)
            attention[i, : len(row)] = 1
            if self.assistant_only_loss:
                start = int(examples[i].get("prompt_len", 0))  # type: ignore[arg-type]
                # Shift the prompt boundary by the placeholder expansion, or
                # the mask lands in the middle of the image tokens and the
                # model is trained to predict half of them.
                original = list(examples[i]["input_ids"])  # type: ignore[arg-type]
                start = _expanded_offset(
                    original,
                    start,
                    self.config.placeholder_id,
                    self.config.tokens_per_image,
                )
                labels[i, start : len(row)] = input_ids[i, start : len(row)]
            else:
                labels[i, : len(row)] = input_ids[i, : len(row)]
            # Never train on the image tokens themselves.
            labels[i][input_ids[i] == self.config.placeholder_id] = self.ignore_index

        pixels = [
            ex["pixel_values"] for ex in examples if ex.get("pixel_values") is not None
        ]
        pixel_values = (
            torch.cat([torch.as_tensor(p) for p in pixels], dim=0) if pixels else None
        )
        n_images = 0 if pixel_values is None else int(pixel_values.shape[0])
        self.seen_counts.append(
            (count_placeholders(input_ids, self.config.placeholder_id), n_images)
        )
        return MultimodalBatch(
            input_ids=input_ids,
            labels=labels,
            pixel_values=pixel_values,
            attention_mask=attention,
            n_images=n_images,
        )

    def assert_consistent(self) -> None:
        """Placeholder count must equal images x tokens-per-image, every batch.

        Chapter 46's debugging checklist item three, as an assertion rather
        than a habit.
        """
        per_image = self.config.tokens_per_image
        for placeholders, n_images in self.seen_counts:
            if placeholders != n_images * per_image:
                raise ValueError(
                    f"batch has {placeholders} placeholder token(s) and "
                    f"{n_images} image(s) x {per_image} tokens each = "
                    f"{n_images * per_image}. These must be equal or the "
                    "splice will shift every image token."
                )


def _expanded_offset(
    original: Sequence[int], index: int, placeholder_id: int, per_image: int
) -> int:
    """Where ``index`` lands after placeholder expansion."""
    offset = 0
    for token in list(original)[:index]:
        offset += per_image if token == placeholder_id else 1
    return offset


class MultimodalModel(torch.nn.Module):
    """A language model that accepts images, with no change to its transformer.

    The forward pass is: embed the text, encode and project the pixels, write
    the image vectors over the placeholder positions, and hand the result to
    the language model as ``inputs_embeds``. Everything after the splice is
    the model you already had.

    Which is why the identity property is testable and must be tested: with no
    images, this class must produce logits bitwise identical to the wrapped
    model's. A multimodal build that changes text behaviour is broken before
    it is evaluated.
    """

    def __init__(self, language_model: torch.nn.Module, tower: torch.nn.Module) -> None:
        super().__init__()
        self.language_model = language_model
        self.tower = tower

    @property
    def placeholder_id(self) -> int:
        return int(self.tower.config.placeholder_id)  # type: ignore[union-attr]

    def embed_text(self, input_ids: Tensor) -> Tensor:
        """(B, T) -> (B, T, C), through whatever the base model calls it."""
        for attr in ("embed_tokens", "wte", "tok_emb", "embeddings"):
            module = _find(self.language_model, attr)
            if module is not None:
                return module(input_ids)  # (B, T, C)
        raise AttributeError(
            "cannot find the token embedding on the language model; pass one "
            "explicitly rather than letting this guess"
        )

    def forward(
        self,
        input_ids: Tensor,
        pixel_values: Tensor | None = None,
        **kwargs: object,
    ) -> object:
        if pixel_values is None or pixel_values.numel() == 0:
            # The text-only path does not touch the vision stack at all. Not
            # an optimization: it is what makes the identity assertion true
            # bitwise rather than approximately.
            return self.language_model(input_ids, **kwargs)  # type: ignore[operator]
        embeds = self.embed_text(input_ids)  # (B, T, C)
        img = self.tower.encode_images(pixel_values)  # (K, C)
        spliced = splice(embeds, input_ids, img, self.placeholder_id)  # (B, T, C)
        return self.language_model(inputs_embeds=spliced, **kwargs)  # type: ignore[operator]


def _find(module: torch.nn.Module, name: str) -> torch.nn.Module | None:
    """Depth-limited search for a submodule by attribute name."""
    if hasattr(module, name):
        found = getattr(module, name)
        if isinstance(found, torch.nn.Module):
            return found
    for child in module.children():
        if hasattr(child, name):
            found = getattr(child, name)
            if isinstance(found, torch.nn.Module):
                return found
    return None


def assert_placeholder_registered(tokenizer: object, placeholder: str) -> int:
    """The placeholder must round-trip through encode and decode.

    The failure this prevents: the special token was never registered, so it
    was tokenized as ordinary text, the splice mask matched nothing, and the
    model answered as if it had never seen the image. The symptom is a model
    that ignores images; the cause is one missing line in tokenizer setup.
    """
    encode = getattr(tokenizer, "encode", None)
    decode = getattr(tokenizer, "decode", None)
    if encode is None or decode is None:
        raise AttributeError("tokenizer needs encode and decode")
    ids = list(encode(placeholder))
    if len(ids) != 1:
        raise ValueError(
            f"{placeholder!r} encodes to {len(ids)} tokens, not 1. It was not "
            "registered as a special token, so the splice mask will match "
            "nothing and the model will never see the image."
        )
    if decode(ids) != placeholder:
        raise ValueError(
            f"{placeholder!r} does not round-trip: decode(encode(x)) gave "
            f"{decode(ids)!r}"
        )
    return ids[0]
