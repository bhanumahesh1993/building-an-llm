"""Supervised fine-tuning: chat templates, loss masks, and packing.

Chapter 27 (Supervised Fine-Tuning).

Three things live here, and the middle one is the chapter's whole argument.

**The chat template** is a pure function from a list of messages to a token
sequence, and it is a contract between the tokenizer, the weights, the
evaluation harness and every downstream tool. It ships in
``tokenizer_config.json`` or the model is not reproducible, which is why
:func:`export_chat_template` exists and why Part III's release gate checks for
it. Templates are data (:class:`ChatTemplate`), not code, so a second format is
a config change.

**The loss mask** is Chapter 13's per-token weight with one specific choice:
``w_t = 1`` on assistant content and its ``<|im_end|>``, ``0`` everywhere else.
The rule the implementation follows is *build the mask while you render, never
after*. Rendering to a string and then locating assistant spans with a regular
expression is how the mask ends up one token off, because the map from
character offsets to token indices is not something to do by hand. So
:func:`render` emits ids and weights together, and :func:`mask_report` prints
them side by side so the result is inspectable rather than assumed.

**Packing** fills the context with several examples and therefore needs the
block-diagonal document mask from Chapter 13. In pretraining, cross-document
attention leaks unrelated web text. In SFT it leaks one user's conversation
into another user's answer, so here the mask is a requirement rather than an
optimization.

Two alignment defects are documented in place because both have shipped:

* the weight belongs to the token being *predicted*, so it is sliced
  ``[:, 1:]`` to match the target — see :func:`shift_for_loss`;
* gradient accumulation must normalize by the scored-token count over the whole
  window, not per micro-batch — see :func:`sft_step`.

Primary source for SFT as the first stage of a post-training pipeline:
Ouyang et al., InstructGPT, arXiv:2203.02155.

Note on the chapter's printed ``render``: it writes ``tok.encode(...,
allow_special=False)``. This repository's tokenizer spells the same flag
``allowed_special="none"`` (see ``llmbook/tokenizer/bpe.py``), and the helpers
below use that name. The semantics are identical: user content is encoded with
special-token parsing off, so a message containing the literal text
``<|im_end|>`` becomes ordinary tokens rather than a turn boundary.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor, nn

from llmbook.data.loader import document_boundary_mask
from llmbook.data.shard import ShardWriter

Message = dict[str, str]

# Row padding uses doc id -1 so the block-diagonal mask isolates padding from
# every real example. Sharing a doc id with example 0 would let the last real
# example attend to whatever the padding decoded to.
PAD_DOC_ID = -1


class Tokenizer(Protocol):
    """The slice of ``BPETokenizer`` this module needs.

    Declared structurally so the SFT path can be exercised against a tiny
    character tokenizer in tests without dragging a trained BPE merge table
    into a two-second test.
    """

    def encode(self, text: str, allowed_special: str | set[str] = "all") -> list[int]:
        ...

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        ...


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChatTemplate:
    """A serialization of a conversation into one token sequence.

    The four load-bearing properties from the chapter map onto four fields.
    ``header_prefix``/``header_suffix`` put the role *inside* the delimited
    region, so a truncation that clips the first line cannot silently change
    who is speaking. ``end_of_turn`` is the model's stop signal and therefore a
    token it must be trained to emit. ``turn_sep`` is the separator into the
    next turn and belongs to nobody. And :meth:`generation_prompt` is what the
    serving path emits before sampling — including its trailing whitespace,
    because the model saw the response begin right after it.
    """

    name: str
    header_prefix: str
    header_suffix: str
    end_of_turn: str
    turn_sep: str = "\n"
    bos: str = ""
    jinja: str = ""

    @property
    def specials(self) -> tuple[str, ...]:
        """Delimiters that must be single registered tokens, in order."""
        out = [self.header_prefix, self.header_suffix, self.end_of_turn]
        if self.bos:
            out.insert(0, self.bos)
        # header_suffix is often plain text ("\n"); only register the markers.
        return tuple(s for s in out if s.startswith("<") and s.endswith(">"))

    def generation_prompt(self, role: str = "assistant") -> str:
        return f"{self.header_prefix}{role}{self.header_suffix}"

    def render_text(
        self,
        messages: Sequence[Message],
        *,
        add_generation_prompt: bool = False,
    ) -> str:
        """The template as a string, for diffing against a serving path.

        This is *not* what training uses — training uses :func:`render`, which
        emits ids and weights together. This exists so the debugging checklist's
        "decode the rendered ids and diff against your serving path" step has
        something to diff against.
        """
        parts = [self.bos] if self.bos else []
        for m in messages:
            parts.append(self.header_prefix + m["role"] + self.header_suffix)
            parts.append(m["content"] + self.end_of_turn + self.turn_sep)
        if add_generation_prompt:
            parts.append(self.generation_prompt())
        return "".join(parts)


CHATML = ChatTemplate(
    name="chatml",
    header_prefix="<|im_start|>",
    header_suffix="\n",
    end_of_turn="<|im_end|>",
    turn_sep="\n",
    jinja=(
        "{% for m in messages %}"
        "{{'<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>'"
        " + '\n'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
    ),
)

LLAMA3 = ChatTemplate(
    name="llama3",
    header_prefix="<|start_header_id|>",
    header_suffix="<|end_header_id|>\n\n",
    end_of_turn="<|eot_id|>",
    turn_sep="",
    bos="<|begin_of_text|>",
    jinja=(
        "{{'<|begin_of_text|>'}}"
        "{% for m in messages %}"
        "{{'<|start_header_id|>' + m['role'] + '<|end_header_id|>\n\n'"
        " + m['content'] + '<|eot_id|>'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{'<|start_header_id|>assistant<|end_header_id|>\n\n'}}{% endif %}"
    ),
)

TEMPLATES: dict[str, ChatTemplate] = {t.name: t for t in (CHATML, LLAMA3)}


def get_template(name: str) -> ChatTemplate:
    if name not in TEMPLATES:
        raise KeyError(f"unknown chat template {name!r}; have {sorted(TEMPLATES)}")
    return TEMPLATES[name]


def register_template(tok: Any, template: ChatTemplate = CHATML) -> list[int]:
    """Register the template's delimiters as single tokens.

    A delimiter that fragments into ``<``, ``|``, ``im``, ``_``, ``start`` is
    not a symbol, it is a five-token idiom the model can partially emit, and a
    user who types the literal string gets it re-tokenized as a real boundary.
    Returns the ids, which the caller should record with the checkpoint.
    """
    ids = []
    for s in template.specials:
        ids.append(tok.add_special_token(s))
    return ids


def export_chat_template(
    template: ChatTemplate,
    directory: str | Path,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the template into ``tokenizer_config.json``.

    Not into the README, not into the serving script. A model whose template is
    not in its own files cannot be reproduced by anyone who has only the files,
    which is the release-gate check in Part III, Chapter 51.
    """
    path = Path(directory) / "tokenizer_config.json"
    config: dict[str, Any] = {}
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
    config["chat_template"] = template.jinja
    config["chat_template_name"] = template.name
    config["eos_token"] = template.end_of_turn
    if extra:
        config.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Rendering, with the mask built alongside
# ---------------------------------------------------------------------------


def _encode_template(tok: Tokenizer, text: str) -> list[int]:
    """Encode template text with special-token parsing on.

    The template is ours, so its markers should become their registered ids.
    """
    return tok.encode(text, allowed_special="all") if text else []


def _encode_content(tok: Tokenizer, text: str) -> list[int]:
    """Encode message content with special-token parsing off.

    This is the injection defense. A user message containing the literal string
    ``<|im_end|>`` must become ordinary tokens, or the template is a way to
    forge a role. Both halves are required: registering the delimiters *and*
    refusing to parse them in untrusted text.
    """
    return tok.encode(text, allowed_special="none") if text else []


def render(
    messages: Sequence[Message],
    tok: Tokenizer,
    *,
    template: ChatTemplate = CHATML,
    add_generation_prompt: bool = False,
    train_on: str | frozenset[str] = "assistant",
) -> tuple[list[int], list[int]]:
    """Render a conversation to token IDs and a loss mask.

    Args:
        messages: ``[{"role": ..., "content": ...}, ...]``.
        tok: Tokenizer with the template's delimiters registered.
        template: Which serialization to use.
        add_generation_prompt: Append the assistant header, unweighted, for
            inference. At training time this is False, because the header is
            already there in front of the response.
        train_on: Roles whose content carries weight. ``"all"`` weights every
            token, which is the replay mode Chapter 27's forgetting section
            needs and which must be a stated config value rather than an
            accident.

    Returns:
        ``(ids, w)`` with ``len(ids) == len(w)``.
    """
    roles: frozenset[str] | str = train_on
    ids: list[int] = []
    w: list[int] = []
    if template.bos:
        bos = _encode_template(tok, template.bos)
        ids += bos
        w += [0] * len(bos)
    for m in messages:
        head = _encode_template(
            tok, template.header_prefix + m["role"] + template.header_suffix
        )
        body = _encode_content(tok, m["content"])
        tail = _encode_template(tok, template.end_of_turn)
        sep = _encode_template(tok, template.turn_sep)
        if roles == "all":
            train = 1
        elif isinstance(roles, str):
            train = int(m["role"] == roles)
        else:
            train = int(m["role"] in roles)
        ids += head + body + tail + sep
        w += [0] * len(head)  # role header: conditioned on
        w += [train] * len(body)  # content: trained if assistant
        w += [train] * len(tail)  # <|im_end|>: the stop signal
        w += [0] * len(sep)  # inter-turn newline
    if add_generation_prompt:
        # The header and the newline after it belong to the generation prompt,
        # which the serving path emits *for* the model. Weighting them trains
        # the model to begin every response with a newline the template already
        # supplied, which shows up as a leading blank line in every answer.
        prompt = _encode_template(tok, template.generation_prompt())
        ids += prompt
        w += [0] * len(prompt)
    return ids, w  # len(ids) == len(w)


def scored_fraction(w: Sequence[int]) -> float:
    """Fraction of tokens that carry gradient.

    Under about 10% means your mixture is dominated by long prompts and short
    answers, and most of your compute is producing no gradient. That is not
    necessarily wrong; it should be a decision.
    """
    total = len(w)
    return (sum(w) / total) if total else 0.0


def mask_report(
    ids: Sequence[int],
    w: Sequence[int],
    tok: Tokenizer,
    *,
    columns: int = 2,
    max_tokens: int | None = None,
) -> str:
    """Token-by-token dump of ids against their loss weights.

    This is the highest-value two seconds in this part of the book. Run it on
    your own data before your first fine-tune and read four things: that the
    newline after the assistant header is 0, that the assistant's end-of-turn
    token is 1, that the newline after *that* is 0, and that the scored
    percentage is a number you can defend.
    """
    if len(ids) != len(w):
        raise ValueError(f"ids/w length mismatch: {len(ids)} vs {len(w)}")
    n = len(ids) if max_tokens is None else min(len(ids), max_tokens)
    cells = []
    for i in range(n):
        piece = tok.decode([ids[i]])
        piece = piece.replace("\n", "\\n").replace("\t", "\\t")
        cells.append(f"{i:3d}  {piece:<14.14s}  {w[i]}")
    rows = -(-n // columns)  # ceiling division; columns fill down, then across
    header = "    ".join(["idx  token           w"] * columns)
    lines = [header]
    for r in range(rows):
        parts = []
        for c in range(columns):
            k = c * rows + r
            parts.append(cells[k] if k < n else "")
        lines.append("    ".join(parts).rstrip())
    scored = sum(w[:n])
    pct = 100.0 * scored / n if n else 0.0
    lines.append(f"scored: {scored} / {n} tokens ({pct:.1f}%)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Loss alignment
# ---------------------------------------------------------------------------


def shift_for_loss(
    ids: Tensor, w: Tensor, *, ignore_index: int = -100
) -> tuple[Tensor, Tensor, Tensor]:
    """Shift ids and weights into (inputs, targets, weights) for the loss.

    The weight belongs to the token being *predicted*, not to the position
    doing the predicting. The loss slices ``logits[:, :-1]`` against
    ``ids[:, 1:]``, so the weight must be sliced ``[:, 1:]`` too.

    Slice it ``[:, :-1]`` instead and every weight lands one position early:
    the last token of the user's turn is trained and the last token of the
    assistant's response is not. The model then learns to predict the assistant
    header from the user's final token, which it can already do trivially, and
    never learns to close its own turn. The symptom is a model that answers
    well and does not stop, and nothing in the loss curve mentions it.

    Args:
        ids: ``(B, T)`` token ids.
        w: ``(B, T)`` loss weights aligned with ``ids``.

    Returns:
        ``inputs (B, T-1)``, ``targets (B, T-1)``, ``weights (B, T-1)``.
        Targets at zero-weight positions are set to ``ignore_index`` as well,
        so a loss that ignores the mask still cannot train on them.
    """
    inputs = ids[:, :-1]  # (B, T-1)
    targets = ids[:, 1:].clone()  # (B, T-1)
    weights = w[:, 1:].to(torch.float32)  # (B, T-1)  <- the load-bearing slice
    targets = targets.masked_fill(weights == 0, ignore_index)  # (B, T-1)
    return inputs, targets, weights


def batch_loss(model: nn.Module, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Masked, shifted cross-entropy for one micro-batch.

    Returns ``(loss, n_scored_tokens)``. The count is returned rather than
    discarded because :func:`sft_step` needs it to normalize over the whole
    accumulation window.
    """
    inputs, targets, weights = shift_for_loss(batch["ids"], batch["w"])
    attn = None
    if "doc" in batch:
        attn = packed_attention_mask(batch["doc"][:, :-1])
    out = model(inputs, targets=targets, loss_mask=weights, attn_mask=attn)
    n_tok = weights.sum().detach()
    return out.loss, n_tok


def sft_step(
    model: nn.Module, batch: dict[str, Tensor], accum_tokens: Tensor
) -> Tensor:
    """One micro-batch; normalize by the window's token count.

    ``accum_tokens`` is the summed scored-token count over the *whole*
    accumulation window. Dividing by a per-micro-batch count instead weights
    each example by the inverse of its neighbours' lengths, which is not a
    weighting anyone chose, and under assistant-only masking the per-row count
    varies enormously: one row holds four short exchanges, the next one long
    essay. That is why this function takes the total as an argument rather than
    computing it locally.
    """
    loss, n_tok = batch_loss(model, batch)  # masked, shifted CE
    scaled = loss * n_tok / accum_tokens  # window normalization
    scaled.backward()
    return n_tok


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def _to_row(
    ids: Sequence[int],
    w: Sequence[int],
    doc: Sequence[int],
    pos: Sequence[int],
    ctx: int,
    *,
    pad_id: int = 0,
) -> dict[str, Tensor]:
    """Pad one packed row to ``ctx`` and return its four parallel arrays.

    Padding carries ``w = 0`` and ``doc = PAD_DOC_ID``, so it contributes no
    gradient and no example can attend into it.
    """
    n = len(ids)
    if n > ctx:
        raise ValueError(f"row of {n} tokens exceeds ctx={ctx}")
    pad = ctx - n
    return {
        "ids": torch.tensor(list(ids) + [pad_id] * pad, dtype=torch.long),
        "w": torch.tensor(list(w) + [0] * pad, dtype=torch.long),
        "doc": torch.tensor(list(doc) + [PAD_DOC_ID] * pad, dtype=torch.long),
        "pos": torch.tensor(list(pos) + [0] * pad, dtype=torch.long),
    }


def pack(
    rendered: Sequence[tuple[list[int], list[int]]],
    ctx: int,
    *,
    pad_id: int = 0,
) -> Iterator[dict[str, Tensor]]:
    """Fill ctx-length rows; never split one example.

    The flush-rather-than-split rule costs a little padding at the end of each
    row and buys the guarantee that no example is cut at an arbitrary point.
    At a median length well under the context the waste is a few percent, and
    the alternative reintroduces the truncation bug at the packing layer.

    ``doc`` is the example index, which is what the block-diagonal mask keys
    on, and ``pos`` restarts at every example boundary so position ids do not
    run across the whole row.
    """
    ids: list[int] = []
    w: list[int] = []
    doc: list[int] = []
    pos: list[int] = []
    for k, (e_ids, e_w) in enumerate(rendered):
        if len(e_ids) > ctx:
            raise ValueError(
                f"example {k} is {len(e_ids)} tokens, longer than ctx={ctx}; "
                "drop it before packing (see truncate_conversation)"
            )
        if len(ids) + len(e_ids) > ctx:  # flush, do not split
            yield _to_row(ids, w, doc, pos, ctx, pad_id=pad_id)
            ids, w, doc, pos = [], [], [], []
        ids += e_ids
        w += e_w
        doc += [k] * len(e_ids)  # (T,) example index
        pos += list(range(len(e_ids)))  # (T,) per-example pos
    if ids:
        yield _to_row(ids, w, doc, pos, ctx, pad_id=pad_id)


def packed_attention_mask(doc: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
    """Block-diagonal additive mask keyed on the per-token example index.

    Same code as Chapter 13's pretraining document mask; only the identifier's
    meaning changes, from web page to training example. Without it, the model
    is trained to produce example B's response with example A's conversation in
    context, and the two are unrelated. The symptom is responses that drift
    toward whatever preceded them in the shard.

    Returns ``(B, 1, T, T)``, broadcastable over heads.
    """
    return document_boundary_mask(doc, dtype=dtype or torch.float32)


def collate_rows(rows: Sequence[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stack packed rows into a batch."""
    return {k: torch.stack([r[k] for r in rows]) for k in rows[0]}


# ---------------------------------------------------------------------------
# Truncation policy
# ---------------------------------------------------------------------------


def truncate_conversation(
    messages: Sequence[Message],
    tok: Tokenizer,
    ctx: int,
    *,
    template: ChatTemplate = CHATML,
) -> list[Message] | None:
    """Truncate at turn boundaries, keep the system message, or drop.

    The obvious implementation is wrong in both directions. Truncating from the
    right can cut an assistant turn in half, and a half-turn with weight 1
    trains the model to stop mid-sentence without emitting its end-of-turn
    token. Truncating from the left can remove the system message and the
    opening delimiter of the surviving turn, producing a sequence that begins
    mid-message.

    Returns None when a single turn already exceeds the context, which is a
    drop rather than a truncation. Log the drop rate: a mixture where 8% of
    examples are dropped is telling you something about the mixture.
    """
    msgs = list(messages)
    system = [m for m in msgs if m["role"] == "system"][:1]
    rest = [m for m in msgs if m["role"] != "system"]
    while rest:
        candidate = system + rest
        ids, _ = render(candidate, tok, template=template)
        if len(ids) <= ctx:
            return candidate
        rest = rest[2:] if len(rest) > 2 else []  # drop the oldest exchange
    return None


# ---------------------------------------------------------------------------
# Shards
# ---------------------------------------------------------------------------


@dataclass
class SFTShardStats:
    """What the run report reads after the dataset step."""

    rows: int = 0
    examples: int = 0
    dropped: int = 0
    tokens: int = 0
    scored: int = 0
    paths: list[str] = field(default_factory=list)

    @property
    def scored_frac(self) -> float:
        return self.scored / self.tokens if self.tokens else 0.0

    @property
    def drop_rate(self) -> float:
        total = self.examples + self.dropped
        return self.dropped / total if total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "examples": self.examples,
            "dropped": self.dropped,
            "tokens": self.tokens,
            "scored": self.scored,
            "scored_frac": self.scored_frac,
            "drop_rate": self.drop_rate,
            "paths": list(self.paths),
        }


def write_sft_shards(
    rows: Sequence[dict[str, Tensor]],
    out: str | Path,
    *,
    prefix: str = "sft",
    dtype: str = "uint16",
) -> list[Path]:
    """Write packed rows in Chapter 6's shard format plus two sidecars.

    Reusing the shard format matters more than it sounds: the pretraining
    loader, the resume logic and the throughput accounting all keep working, so
    the SFT run is a training run rather than a special case. The two extra
    parallel arrays go beside it as raw ``uint8`` weights and ``int32`` example
    indices, in the same row order.
    """
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{prefix}_000000.bin"
    with ShardWriter(path, dtype=dtype) as writer:
        for row in rows:
            writer.add(row["ids"].numpy())
    w = np.concatenate([r["w"].numpy().astype(np.uint8) for r in rows])
    doc = np.concatenate([r["doc"].numpy().astype(np.int32) for r in rows])
    w.tofile(out_dir / f"{prefix}_000000.w.u8")
    doc.tofile(out_dir / f"{prefix}_000000.doc.i32")
    return [path]


def read_sft_shard(path: str | Path, ctx: int) -> dict[str, Tensor]:
    """Read back what :func:`write_sft_shards` wrote, as ``(N, ctx)`` arrays."""
    from llmbook.data.shard import ShardReader

    p = Path(path)
    reader = ShardReader(p)
    ids = np.asarray(reader[:]).reshape(-1, ctx)
    stem = p.name.removesuffix(".bin")
    w = np.fromfile(p.with_name(f"{stem}.w.u8"), dtype=np.uint8).reshape(-1, ctx)
    doc = np.fromfile(p.with_name(f"{stem}.doc.i32"), dtype=np.int32).reshape(-1, ctx)
    return {
        "ids": torch.from_numpy(ids.astype(np.int64)),
        "w": torch.from_numpy(w.astype(np.int64)),
        "doc": torch.from_numpy(doc.astype(np.int64)),
    }


def build_sft_shards(
    convs: Iterable[Sequence[Message]],
    tok: Tokenizer,
    ctx: int,
    out: str | Path,
    *,
    template: ChatTemplate = CHATML,
    train_on: str | frozenset[str] = "assistant",
) -> dict[str, Any]:
    """Render, pack, and write shards; return mixture stats.

    The returned ``scored_frac`` goes straight into the run report.
    """
    stats = SFTShardStats()
    rendered: list[tuple[list[int], list[int]]] = []
    for conv in convs:
        ids, w = render(conv, tok, template=template, train_on=train_on)
        if len(ids) > ctx:  # drop long
            stats.dropped += 1
            continue
        rendered.append((ids, w))
        stats.examples += 1
    rows = list(pack(rendered, ctx))
    paths = write_sft_shards(rows, out)  # uint16 ids + uint8 w + int32 doc
    stats.rows = len(rows)
    stats.scored = sum(int(r["w"].sum()) for r in rows)
    stats.tokens = sum(int(r["w"].numel()) for r in rows)
    stats.paths = [str(p) for p in paths]
    return stats.as_dict()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_conversations(path: str | Path) -> list[list[Message]]:
    """Read a JSON list of conversations, or JSONL with one per line."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        data = json.loads(text)
        if data and isinstance(data[0], dict) and "role" in data[0]:
            return [data]  # a single conversation
        return [list(c) for c in data]
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        out.append(obj["messages"] if isinstance(obj, dict) else obj)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m llmbook.posttrain.sft")
    parser.add_argument("--print-mask", metavar="FILE", help="conversations JSON/JSONL")
    parser.add_argument("--tokenizer", help="path to a saved BPETokenizer")
    parser.add_argument("--template", default="chatml", choices=sorted(TEMPLATES))
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args(argv)

    if not args.print_mask:
        parser.error("nothing to do; pass --print-mask FILE")

    template = get_template(args.template)
    if args.tokenizer:
        from llmbook.tokenizer import load_tokenizer

        tok = load_tokenizer(args.tokenizer)
    else:
        # An untrained BPETokenizer is byte-level with no merges: every input
        # is representable, ids are stable, and the special-token registry
        # works. Good enough to read a mask; useless for training.
        from llmbook.tokenizer import BPETokenizer

        tok = BPETokenizer()
    register_template(tok, template)

    for conv in _load_conversations(args.print_mask)[: args.limit]:
        ids, w = render(conv, tok, template=template)
        print(mask_report(ids, w, tok))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
