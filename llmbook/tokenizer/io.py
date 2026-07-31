"""Tokenizer serialization and the model contract.

Chapter 7 (Tokenization from Scratch).

The tokenizer is part of the model contract. Change a merge and every
checkpoint trained against it becomes garbage, silently — the ids still
decode, they just mean different things. So the on-disk format carries a
content hash, and loaders check it.

Two formats are written side by side:

``tokenizer.json``
    The canonical artifact: merges, specials, split pattern, hash.

``tokenizer.model.txt``
    A human-readable dump of the merge table, one merge per line. Not used by
    any loader; it exists so a reader can diff two tokenizers by eye and see
    what actually changed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llmbook.tokenizer.bpe import BPETokenizer


class TokenizerContractError(RuntimeError):
    """Raised when a tokenizer does not match the hash a checkpoint expects."""


def tokenizer_hash(data: dict[str, Any]) -> str:
    """Stable SHA-256 over the fields that change token meaning.

    ``meta`` is excluded on purpose: notes about who trained it and when must
    not invalidate a checkpoint.
    """
    payload = {
        "split_pattern": data["split_pattern"],
        "merges": data["merges"],
        "special_tokens": data["special_tokens"],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def save_tokenizer(
    tokenizer: BPETokenizer, path: str | Path, write_readable: bool = True
) -> Path:
    """Write ``tokenizer.json`` (and optionally the readable dump).

    Args:
        tokenizer: The trained tokenizer.
        path: A file ending in ``.json``, or a directory to write
            ``tokenizer.json`` into.
        write_readable: Also emit ``tokenizer.model.txt``.

    Returns:
        The path actually written.
    """
    p = Path(path)
    if p.suffix != ".json":
        p.mkdir(parents=True, exist_ok=True)
        p = p / "tokenizer.json"
    else:
        p.parent.mkdir(parents=True, exist_ok=True)

    data = tokenizer.to_dict()
    data["hash"] = tokenizer_hash(data)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    if write_readable:
        lines = [
            f"# split_pattern: {data['split_pattern']}",
            f"# vocab_size: {data['vocab_size']}",
            f"# hash: {data['hash']}",
        ]
        for a, b, new_id in data["merges"]:
            piece = tokenizer.vocab[new_id].decode("utf-8", errors="replace")
            lines.append(f"{a}\t{b}\t{new_id}\t{piece!r}")
        for tok, tid in sorted(data["special_tokens"].items(), key=lambda kv: kv[1]):
            lines.append(f"# special\t{tid}\t{tok}")
        p.with_suffix(".model.txt").write_text("\n".join(lines) + "\n")
    return p


def load_tokenizer(path: str | Path, expect_hash: str | None = None) -> BPETokenizer:
    """Load a tokenizer, optionally asserting the checkpoint's hash.

    Args:
        path: ``tokenizer.json`` or a directory containing it.
        expect_hash: The hash the checkpoint was trained with. Mismatch
            raises rather than warns; a warning here becomes a week of
            debugging a model that "got worse for no reason".
    """
    from llmbook.tokenizer.bpe import BPETokenizer

    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.json"
    if not p.exists():
        raise FileNotFoundError(f"no tokenizer at {p}")
    data = json.loads(p.read_text())
    actual = tokenizer_hash(data)
    stored = data.get("hash")
    if stored is not None and stored != actual:
        raise TokenizerContractError(
            f"{p} is corrupt: stored hash {stored[:12]} != computed {actual[:12]}"
        )
    if expect_hash is not None and actual != expect_hash:
        raise TokenizerContractError(
            f"tokenizer mismatch: checkpoint expects {expect_hash[:12]}, "
            f"{p} is {actual[:12]}. The ids mean different things; do not "
            f"run this model with this tokenizer."
        )
    return BPETokenizer.from_dict(data)


def get_tokenizer_hash(tokenizer: BPETokenizer) -> str:
    """Hash of a live tokenizer, for stamping into a checkpoint."""
    return tokenizer_hash(tokenizer.to_dict())


def export_hf_tokenizer_config(
    tokenizer: BPETokenizer,
    path: str | Path,
    chat_template: str | None = None,
    bos_token: str | None = None,
    eos_token: str | None = None,
    pad_token: str | None = None,
) -> Path:
    """Write a ``tokenizer_config.json`` for the Hub.

    Chapter 51 makes the point that the chat template ships *inside*
    ``tokenizer_config.json``. A release that omits it forces every consumer
    to guess the template, and they will guess wrong.
    """
    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer_config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": tokenizer.config.meta.get("model_max_length", 2048),
        "added_tokens_decoder": {
            str(tid): {
                "content": tok,
                "special": True,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
            }
            for tok, tid in tokenizer.special_tokens.items()
        },
        "clean_up_tokenization_spaces": False,
    }
    if bos_token:
        config["bos_token"] = bos_token
    if eos_token:
        config["eos_token"] = eos_token
    if pad_token:
        config["pad_token"] = pad_token
    if chat_template:
        config["chat_template"] = chat_template
    p.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    return p
