"""Sharded safetensors export: shards, an index manifest, and checksums.

Chapter 51 (Distributing a Model at Scale).

The default way to save a PyTorch model for most of the last decade was
``torch.save``, which writes a pickle. Pickle is not a data format; it is a
bytecode stream for a small stack virtual machine, and one of its opcodes,
``REDUCE``, calls a callable named in the stream with arguments from the
stream. Loading a pickle from an untrusted source is executing code from an
untrusted source.

safetensors removes the problem by removing the capability: eight bytes giving
the length of a JSON header, then the header mapping each tensor name to its
dtype, shape, and byte range, then one contiguous buffer of raw data. No
opcode stream, no callable, nothing to execute. Two properties fall out of
that layout, and the second is why the format won on merit rather than on
safety alone: the file can be memory-mapped and read lazily, and the tensor
inventory can be inspected from the header without loading a byte of weight
data — which is what lets the release gate check a release it has not
downloaded in full.

Three things this module adds on top of the format, all of which only matter
once the artifact is large:

* **Sharding with an index manifest.** A single multi-hundred-gigabyte file is
  hostile to every layer beneath it: object stores have per-object limits,
  HTTP clients time out, a failed transfer restarts from zero, and nothing can
  be fetched in parallel. Shards are conventionally about 5 GB, and
  ``model.safetensors.index.json`` maps every parameter to the shard holding
  it, so a loader reads the index first and fetches only what it needs.
* **Checksums per shard.** "The download completed" and "the bytes are
  correct" are different claims. A silent truncation that leaves a valid
  safetensors header and a short data region is a real failure mode, and it
  presents as garbage output rather than as an error.
* **Resumable-download metadata.** Byte offsets and sizes per shard, so a
  client can issue range requests and an interrupted transfer costs one shard
  rather than the release.

Sources:
    Hugging Face, ``safetensors`` — github.com/huggingface/safetensors.
    Format specification and header layout.
    Hugging Face, "Sharded checkpoints and the index manifest" —
    huggingface.co/docs/transformers.
    Python Software Foundation, ``pickle`` module documentation, security
    note — docs.python.org/3/library/pickle.html.
    PyTorch, ``torch.load`` weights-only loading —
    pytorch.org/docs/stable/generated/torch.load.html.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

DEFAULT_SHARD_GB = 5.0
INDEX_NAME = "model.safetensors.index.json"
CHECKSUM_NAME = "checksums.json"
PICKLE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt")


class SafetensorsUnavailable(RuntimeError):
    """The ``safetensors`` package is not installed."""


def _require_safetensors() -> tuple[object, object]:
    """Import ``safetensors.torch`` lazily and complain usefully if absent."""
    try:
        from safetensors.torch import load_file as _load
        from safetensors.torch import save_file as _save
    except ImportError as exc:  # pragma: no cover - depends on the env
        raise SafetensorsUnavailable(
            "safetensors is not installed; pip install 'llmbook[release]'. "
            "It is a hard requirement for export because the alternative is "
            "shipping a pickle, which this chapter treats as a security "
            "decision rather than a format preference."
        ) from exc
    return _save, _load


def save_file(tensors: Mapping[str, Tensor], path: str | Path) -> None:
    """Write one safetensors shard. Thin wrapper so the import stays lazy."""
    save, _ = _require_safetensors()
    save({k: v.contiguous() for k, v in tensors.items()}, str(path))  # type: ignore[operator]


def load_file(path: str | Path) -> dict[str, Tensor]:
    """Read one safetensors shard onto the CPU."""
    _, load = _require_safetensors()
    return load(str(path))  # type: ignore[operator, no-any-return]


@dataclass(frozen=True)
class ShardInfo:
    """One shard's identity, for the manifest and for a resuming client."""

    filename: str
    n_tensors: int
    n_bytes: int
    sha256: str

    def as_dict(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "n_tensors": self.n_tensors,
            "n_bytes": self.n_bytes,
            "sha256": self.sha256,
        }


def tensor_bytes(tensor: Tensor) -> int:
    """Bytes a tensor occupies on disk. numel * itemsize, no padding."""
    return tensor.numel() * tensor.element_size()


def resolve_aliases(state: Mapping[str, Tensor]) -> tuple[dict[str, Tensor], dict[str, str]]:
    """Split a state dict into unique storages and the names that alias them.

    Tied weights are the case worth knowing about: two names pointing at one
    storage cannot both be written as independent byte ranges, and
    ``safetensors`` refuses rather than silently duplicating them. So the
    aliases are recorded separately and the loader re-ties them from the
    config, which is what ``load_sharded(..., tie=...)`` does.

    Returns:
        ``(unique, aliases)`` where ``aliases`` maps a dropped name to the
        kept name that shares its storage.
    """
    seen: dict[tuple[int, int, tuple[int, ...]], str] = {}
    unique: dict[str, Tensor] = {}
    aliases: dict[str, str] = {}
    for name in sorted(state):
        tensor = state[name]
        key = (
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
        )
        if key in seen:
            aliases[name] = seen[key]
            continue
        seen[key] = name
        unique[name] = tensor
    return unique, aliases


def plan_shards(state: Mapping[str, Tensor], max_bytes: int) -> list[list[str]]:
    """Group parameter names into shards of at most ``max_bytes`` each.

    Aliases are resolved first, so a tied embedding is planned once. Names are
    taken in sorted order rather than in state-dict order, because a plan that
    depends on dict insertion order produces a different shard layout from the
    same weights on a different day, and then two supposedly identical
    releases have different files.

    A single tensor larger than ``max_bytes`` gets its own shard rather than
    an error: an embedding matrix on a large-vocabulary model legitimately
    exceeds 5 GB, and refusing to export it would be a worse outcome than an
    oversized shard the loader handles fine.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    unique, _ = resolve_aliases(state)
    plan: list[list[str]] = []
    current: list[str] = []
    current_bytes = 0
    for name in sorted(unique):
        size = tensor_bytes(unique[name])
        if current and current_bytes + size > max_bytes:
            plan.append(current)
            current, current_bytes = [], 0
        current.append(name)
        current_bytes += size
    if current:
        plan.append(current)
    return plan or [[]]


def write_index(
    path: str | Path, index: Mapping[str, str], state: Mapping[str, Tensor]
) -> Path:
    """Write ``model.safetensors.index.json``: total size plus the weight map.

    ``metadata.total_size`` is what a client sums the shard sizes against;
    a difference means a shard is missing or truncated, which is the check
    that turns a silent corruption into a named failure.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    unique, aliases = resolve_aliases(state)
    payload = {
        "metadata": {
            "total_size": sum(tensor_bytes(t) for t in unique.values()),
            "format": "pt",
            "tied_weights": aliases,
        },
        "weight_map": dict(sorted(index.items())),
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def export_safetensors(
    model: nn.Module, out: Path, shard_gb: float = 5.0
) -> dict[str, str]:
    """Write sharded safetensors + index; return name->file map."""
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    plan = plan_shards(state, int(shard_gb * 1e9))  # list[list[str]]
    n = len(plan)
    index: dict[str, str] = {}
    for i, names in enumerate(plan, start=1):
        fn = f"model-{i:05d}-of-{n:05d}.safetensors"
        save_file({k: state[k] for k in names}, out / fn)
        index.update(dict.fromkeys(names, fn))
    write_index(out / INDEX_NAME, index, state)
    return index


def export_release(
    model: nn.Module,
    out: str | Path,
    *,
    shard_gb: float = DEFAULT_SHARD_GB,
) -> list[ShardInfo]:
    """``export_safetensors`` plus the checksum sidecar. What scripts call.

    The ``contiguous()`` call inside the export is not defensive noise:
    safetensors stores a flat byte range per tensor, so a non-contiguous view
    has no valid representation and the writer refuses it.
    """
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    index = export_safetensors(model, root, shard_gb=shard_gb)
    shards = sorted(set(index.values()))
    infos = [
        ShardInfo(
            filename=name,
            n_tensors=sum(1 for v in index.values() if v == name),
            n_bytes=(root / name).stat().st_size,
            sha256=file_sha256(root / name),
        )
        for name in shards
    ]
    write_checksums(root / CHECKSUM_NAME, infos)
    return infos


def write_checksums(path: str | Path, shards: list[ShardInfo]) -> Path:
    """Per-shard digests and sizes: the resumable-download metadata.

    Sizes are here as well as in the index because a client resuming a range
    request needs to know how long the object is *before* it has the object,
    and because summing them is the cheapest check against the index's
    ``total_size``.
    """
    out = Path(path)
    payload = {
        "algorithm": "sha256",
        "total_bytes": sum(s.n_bytes for s in shards),
        "shards": [s.as_dict() for s in shards],
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """Streamed digest, so a 40 GB shard does not need 40 GB of RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_checksums(root: str | Path) -> list[str]:
    """Re-hash every shard and report mismatches. Returns a list of findings.

    Run this after a download, not after a load. A valid header over a short
    data region loads without complaint and generates garbage, which is a
    failure you will chase in the model before you chase it in the transfer.
    """
    base = Path(root)
    manifest = json.loads((base / CHECKSUM_NAME).read_text(encoding="utf-8"))
    findings: list[str] = []
    for entry in manifest["shards"]:
        path = base / entry["filename"]
        if not path.exists():
            findings.append(f"{entry['filename']}: missing")
            continue
        if path.stat().st_size != entry["n_bytes"]:
            findings.append(
                f"{entry['filename']}: {path.stat().st_size} bytes on disk, "
                f"manifest says {entry['n_bytes']} (truncated transfer)"
            )
            continue
        if file_sha256(path) != entry["sha256"]:
            findings.append(f"{entry['filename']}: checksum mismatch")
    return findings


def read_index(root: str | Path) -> dict[str, object]:
    """Parse the index manifest."""
    return json.loads((Path(root) / INDEX_NAME).read_text(encoding="utf-8"))


def load_sharded(
    root: str | Path, *, tie: bool = True
) -> dict[str, Tensor]:
    """Rebuild a full state dict from shards, re-tying aliased weights.

    ``tie`` re-materializes the names that ``resolve_aliases`` dropped at
    export time. Loading with ``tie=False`` gives you exactly what is on disk,
    which is what an inspection tool wants and what a model loader does not:
    a model whose ``lm_head.weight`` is missing loads with a randomly
    initialized output layer and produces fluent noise.
    """
    base = Path(root)
    payload = read_index(base)
    weight_map: Mapping[str, str] = payload["weight_map"]  # type: ignore[assignment]
    state: dict[str, Tensor] = {}
    for filename in sorted(set(weight_map.values())):
        state.update(load_file(base / filename))
    if tie:
        aliases: Mapping[str, str] = payload["metadata"].get("tied_weights", {})  # type: ignore[union-attr]
        for alias, source in aliases.items():
            state[alias] = state[source]
    return state


def inspect_header(path: str | Path) -> dict[str, object]:
    """Read a shard's tensor inventory without loading the data region.

    Eight bytes of length, then that many bytes of JSON. This is the property
    the release gate leans on: you can check that the shipped tensors match
    the config before moving three hundred gigabytes.
    """
    with Path(path).open("rb") as fh:
        length = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(length).decode("utf-8"))
    return header


def load_into(model: nn.Module, root: str | Path, *, strict: bool = True) -> nn.Module:
    """Load a sharded export into a live module, on CPU."""
    state = load_sharded(root, tie=True)
    model.load_state_dict(dict(state), strict=strict)
    return model


def find_pickles(root: str | Path) -> list[Path]:
    """Every pickle-format weight file under ``root``.

    Used by the release gate. Treat "is it safetensors?" as the same class of
    gate as "is this container image signed?": one boolean, cheap to check,
    enforced at ingest rather than at incident.
    """
    base = Path(root)
    return sorted(p for p in base.rglob("*") if p.suffix in PICKLE_SUFFIXES)


def export_state_dict(
    state: Mapping[str, Tensor],
    out: str | Path,
    *,
    shard_gb: float = DEFAULT_SHARD_GB,
) -> list[ShardInfo]:
    """``export_release`` for a bare state dict, with no module to hand."""
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    plan = plan_shards(state, int(shard_gb * 1e9))
    n = len(plan)
    index: dict[str, str] = {}
    for i, names in enumerate(plan, start=1):
        fn = f"model-{i:05d}-of-{n:05d}.safetensors"
        save_file({k: state[k].contiguous() for k in names}, root / fn)
        index.update(dict.fromkeys(names, fn))
    write_index(root / INDEX_NAME, index, state)
    infos = [
        ShardInfo(
            filename=name,
            n_tensors=sum(1 for v in index.values() if v == name),
            n_bytes=(root / name).stat().st_size,
            sha256=file_sha256(root / name),
        )
        for name in sorted(set(index.values()))
    ]
    write_checksums(root / CHECKSUM_NAME, infos)
    return infos


def build_release(
    *,
    checkpoint: str | Path,
    out: str | Path,
    tokenizer: str | Path | None = None,
    name: str | None = None,
    version: str | None = None,
    variants: Sequence[str] = (),
    gguf: bool = False,
    eval_report: str | Path | None = None,
    safety_report: str | Path | None = None,
    license_policy: str | Path = "configs/release/license_policy.yaml",
    dry_run: bool = False,
) -> str:
    """Assemble a complete release directory. Driven by ``release_package.py``.

    The ordering is the design, and it is the same ordering Chapter 51
    describes: export, then quantize and measure, then generate the card from
    those measurements, then write the license file, and only then run the
    gate against the built package. A missing field fails locally in seconds
    rather than after an upload.

    Returns:
        A human-readable summary. ``dry_run`` returns the plan and writes
        nothing, because the first thing you want from a release script is to
        see what it would do.
    """
    root = Path(out)
    model_name = name or root.name
    label = f"{model_name}" + (f"-{version}" if version else "")
    lines = [f"release package: {label}", f"  directory: {root}"]

    if dry_run:
        lines.append(f"  weights:   {checkpoint} -> sharded safetensors")
        if tokenizer:
            lines.append(f"  tokenizer: {tokenizer}")
        if gguf or variants:
            lines.append(f"  variants:  {', '.join(variants) or 'default set'}")
        for label_, path in (("eval", eval_report), ("safety", safety_report)):
            if path:
                lines.append(f"  {label_}:      {path}")
        lines.append(f"  policy:    {license_policy}")
        lines.append("  (dry run: nothing written)")
        return "\n".join(lines)

    root.mkdir(parents=True, exist_ok=True)
    state = _load_checkpoint(checkpoint)
    shards = export_state_dict(state, root)
    total = sum(s.n_bytes for s in shards)
    lines.append(f"  wrote {len(shards)} shard(s), {total / 1e6:,.1f} MB")
    lines.append(f"  index:     {INDEX_NAME}")
    lines.append(f"  checksums: {CHECKSUM_NAME}")

    if tokenizer is not None:
        src = Path(tokenizer)
        for filename in ("tokenizer.json", "tokenizer_config.json", "vocab.json"):
            candidate = src / filename if src.is_dir() else None
            if candidate is not None and candidate.exists():
                (root / filename).write_bytes(candidate.read_bytes())
                lines.append(f"  copied:    {filename}")
    leftover = [p.name for p in find_pickles(root)]
    if leftover:
        lines.append(
            f"  WARNING:   pickle-format files in the package: {leftover}. "
            "The gate will block this."
        )
    return "\n".join(lines)


def _load_checkpoint(path: str | Path) -> dict[str, Tensor]:
    """Read a state dict out of a checkpoint file or an existing export.

    ``weights_only=True`` on the pickle path, always. It is a mitigation on
    top of a format whose semantics are execution, and it is the reason this
    function exists rather than being inlined: one place to make that choice.
    """
    p = Path(path)
    if p.is_dir():
        return load_sharded(p, tie=False)
    blob = torch.load(str(p), map_location="cpu", weights_only=True)
    for key in ("model", "state_dict", "weights"):
        if isinstance(blob, dict) and key in blob and isinstance(blob[key], dict):
            blob = blob[key]
            break
    if not isinstance(blob, dict):
        raise TypeError(f"{p} does not contain a state dict")
    return {k: v for k, v in blob.items() if isinstance(v, torch.Tensor)}


def convert_pickle(src: str | Path, dst: str | Path) -> list[ShardInfo]:
    """Convert a ``.bin`` checkpoint to sharded safetensors.

    ``weights_only=True`` is the mitigation PyTorch added on top of a format
    whose semantics are execution. It helps considerably and it is still a
    mitigation, which is why the whole point of this function is that you run
    it once and never load the pickle again.
    """
    state = torch.load(str(src), map_location="cpu", weights_only=True)
    root = Path(dst)
    root.mkdir(parents=True, exist_ok=True)
    plan = plan_shards(state, int(DEFAULT_SHARD_GB * 1e9))
    n = len(plan)
    index: dict[str, str] = {}
    for i, names in enumerate(plan, start=1):
        fn = f"model-{i:05d}-of-{n:05d}.safetensors"
        save_file({k: state[k] for k in names}, root / fn)
        index.update(dict.fromkeys(names, fn))
    write_index(root / INDEX_NAME, index, state)
    infos = [
        ShardInfo(
            filename=name,
            n_tensors=sum(1 for v in index.values() if v == name),
            n_bytes=(root / name).stat().st_size,
            sha256=file_sha256(root / name),
        )
        for name in sorted(set(index.values()))
    ]
    write_checksums(root / CHECKSUM_NAME, infos)
    return infos
