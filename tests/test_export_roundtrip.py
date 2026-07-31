"""Sharded safetensors export, Chapter 51: the correctness contract.

`llmbook/release/export.py` replaces `torch.save`'s pickle with safetensors
because loading a pickle from an untrusted source executes code from an
untrusted source. None of that safety matters if the export is wrong, so
this file's central property is the one a release cannot skip: a model
exported to sharded safetensors and reloaded produces bit-identical logits
to the model that was exported, and the index manifest that makes sharding
possible survives the round trip along with it -- including the case
`export.py` calls out by name, tied weights, which cannot be written as two
independent byte ranges and must be reconstructed rather than duplicated.
"""

from __future__ import annotations

import builtins
import importlib
import sys

import pytest
import torch
from torch import nn

pytest.importorskip("safetensors", reason="the release extra is not installed")

from llmbook.model import GPT, GPTConfig
from llmbook.release.export import (
    ShardInfo,
    convert_pickle,
    export_release,
    export_state_dict,
    file_sha256,
    find_pickles,
    inspect_header,
    load_into,
    load_sharded,
    plan_shards,
    read_index,
    resolve_aliases,
    tensor_bytes,
    verify_checksums,
    write_checksums,
)


def tiny_config(**kw: object) -> GPTConfig:
    base = {
        "vocab_size": 97,
        "block_size": 32,
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 32,
        "dropout": 0.0,
        "use_flash": False,
        "tie_embeddings": True,
    }
    base.update(kw)
    return GPTConfig(**base)  # type: ignore[arg-type]


def tiny_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(tiny_config()).eval()


# ---------------------------------------------------------------------------
# The central property: export, reload, identical logits
# ---------------------------------------------------------------------------


def test_export_reload_produces_identical_logits(tmp_path: object) -> None:
    model = tiny_model()
    export_release(model, tmp_path)

    reloaded = GPT(tiny_config()).eval()
    load_into(reloaded, tmp_path, strict=True)

    idx = torch.randint(0, model.config.vocab_size, (2, 12))
    with torch.no_grad():
        original = model(idx).logits
        after = reloaded(idx).logits
    torch.testing.assert_close(original, after, rtol=0, atol=0)


def test_export_reload_survives_forced_sharding(tmp_path: object) -> None:
    """The property above, but with `shard_gb` small enough that a 21-tensor
    tiny model is split across several shards -- the round trip must not
    depend on everything fitting in one file."""
    model = tiny_model(seed=1)
    # Tiny in bytes: force a shard per few KB so a two-layer model spans
    # multiple shard files.
    shards = export_release(model, tmp_path, shard_gb=1e-6)
    assert len(shards) > 1, "the test is meaningless if nothing was split"

    reloaded = GPT(tiny_config()).eval()
    load_into(reloaded, tmp_path, strict=True)
    idx = torch.randint(0, model.config.vocab_size, (2, 12))
    with torch.no_grad():
        torch.testing.assert_close(
            model(idx).logits, reloaded(idx).logits, rtol=0, atol=0
        )


# ---------------------------------------------------------------------------
# Sharding preserves the index manifest
# ---------------------------------------------------------------------------


def test_index_manifest_covers_every_tensor_and_matches_total_size(
    tmp_path: object,
) -> None:
    model = tiny_model()
    export_release(model, tmp_path, shard_gb=1e-6)
    manifest = read_index(tmp_path)

    unique, aliases = resolve_aliases(model.state_dict())
    assert set(manifest["weight_map"]) == set(unique)
    assert manifest["metadata"]["total_size"] == sum(
        tensor_bytes(t) for t in unique.values()
    )
    # The tied embedding/lm_head pair must be recorded as an alias, not
    # written twice.
    assert manifest["metadata"]["tied_weights"] == aliases
    assert aliases, "tie_embeddings=True should have produced at least one alias"


def test_index_manifest_shard_files_all_exist_and_sum_correctly(
    tmp_path: object,
) -> None:
    model = tiny_model()
    export_release(model, tmp_path, shard_gb=1e-6)
    manifest = read_index(tmp_path)
    shard_names = sorted(set(manifest["weight_map"].values()))
    assert len(shard_names) > 1
    on_disk_total = sum((tmp_path / name).stat().st_size for name in shard_names)
    # The manifest's total_size is tensor payload only; the files on disk
    # also carry the safetensors header, so disk bytes must be >= manifest
    # bytes, never less (a `<` would mean data went missing).
    assert on_disk_total >= manifest["metadata"]["total_size"]


def test_load_sharded_without_tie_omits_the_aliased_name(tmp_path: object) -> None:
    """`tie=False` is the inspection path: it must return exactly what is on
    disk, not silently re-materialize the tied weight."""
    model = tiny_model()
    export_release(model, tmp_path)
    untied = load_sharded(tmp_path, tie=False)
    manifest = read_index(tmp_path)
    assert set(untied) == set(manifest["weight_map"])
    assert "lm_head.weight" not in untied or "lm_head.weight" in manifest["weight_map"]

    tied = load_sharded(tmp_path, tie=True)
    assert set(tied) == set(model.state_dict())
    torch.testing.assert_close(
        tied["lm_head.weight"], tied["embed_tokens.weight"], rtol=0, atol=0
    )


# ---------------------------------------------------------------------------
# resolve_aliases and plan_shards
# ---------------------------------------------------------------------------


def test_resolve_aliases_collapses_shared_storage() -> None:
    shared = torch.randn(4, 4)
    state = {"a.weight": shared, "b.weight": shared, "c.weight": torch.randn(2, 2)}
    unique, aliases = resolve_aliases(state)
    assert set(unique) | set(aliases) == set(state)
    assert len(unique) == 2  # one of {a, b} plus c
    assert aliases  # exactly one of a/b was dropped in favor of the other
    (dropped, kept), = aliases.items()
    assert dropped in ("a.weight", "b.weight")
    assert kept in ("a.weight", "b.weight")
    assert dropped != kept


def test_plan_shards_respects_the_byte_budget() -> None:
    state = {f"t{i}": torch.zeros(100) for i in range(10)}  # 400 bytes each
    plan = plan_shards(state, max_bytes=1000)
    for shard in plan:
        total = sum(tensor_bytes(state[name]) for name in shard)
        assert total <= 1000
    # Every tensor is planned exactly once.
    planned = [name for shard in plan for name in shard]
    assert sorted(planned) == sorted(state)


def test_plan_shards_gives_an_oversized_tensor_its_own_shard() -> None:
    """A tensor bigger than the budget is not an error; it gets its own
    shard rather than being refused, because refusing a legitimately large
    embedding matrix is worse than an oversized shard a loader handles fine."""
    state = {"huge": torch.zeros(10_000), "small": torch.zeros(10)}
    plan = plan_shards(state, max_bytes=100)
    assert any(shard == ["huge"] for shard in plan)


def test_plan_shards_is_order_independent_of_dict_insertion() -> None:
    """Sorted-name planning: the same weights produce the same shard layout
    regardless of state-dict iteration order, or two builds of an identical
    model ship different files."""
    a = {"z": torch.zeros(10), "a": torch.zeros(10), "m": torch.zeros(10)}
    b = {"a": torch.zeros(10), "m": torch.zeros(10), "z": torch.zeros(10)}
    assert plan_shards(a, max_bytes=15) == plan_shards(b, max_bytes=15)


def test_plan_shards_rejects_a_non_positive_budget() -> None:
    with pytest.raises(ValueError, match="max_bytes must be positive"):
        plan_shards({"a": torch.zeros(1)}, max_bytes=0)


# ---------------------------------------------------------------------------
# Checksums: the download-completed vs bytes-correct distinction
# ---------------------------------------------------------------------------


def test_verify_checksums_passes_on_an_untouched_export(tmp_path: object) -> None:
    model = tiny_model()
    export_release(model, tmp_path)
    assert verify_checksums(tmp_path) == []


def test_verify_checksums_catches_a_truncated_shard(tmp_path: object) -> None:
    """A valid header over a short data region loads without complaint and
    produces garbage; the checksum is what turns that into a named failure
    before a load is ever attempted."""
    model = tiny_model()
    export_release(model, tmp_path)
    manifest = read_index(tmp_path)
    shard = tmp_path / next(iter(sorted(set(manifest["weight_map"].values()))))
    original = shard.read_bytes()
    shard.write_bytes(original[: len(original) // 2])

    findings = verify_checksums(tmp_path)
    assert findings
    assert "truncated transfer" in findings[0]


def test_verify_checksums_catches_bitrot_at_the_same_size(tmp_path: object) -> None:
    """Same size, different bytes: the size check alone would miss this, so
    the digest has to run even when the length matches."""
    model = tiny_model()
    export_release(model, tmp_path)
    manifest = read_index(tmp_path)
    shard = tmp_path / next(iter(sorted(set(manifest["weight_map"].values()))))
    data = bytearray(shard.read_bytes())
    data[-1] ^= 0xFF  # flip the last byte, same length
    shard.write_bytes(bytes(data))

    findings = verify_checksums(tmp_path)
    assert any("checksum mismatch" in f for f in findings)


def test_verify_checksums_reports_a_missing_shard(tmp_path: object) -> None:
    model = tiny_model()
    export_release(model, tmp_path)
    manifest = read_index(tmp_path)
    shard = tmp_path / next(iter(sorted(set(manifest["weight_map"].values()))))
    shard.unlink()
    findings = verify_checksums(tmp_path)
    assert any("missing" in f for f in findings)


def test_write_checksums_total_bytes_is_the_sum_of_shards(tmp_path: object) -> None:
    infos = [
        ShardInfo(filename="a", n_tensors=1, n_bytes=10, sha256="x"),
        ShardInfo(filename="b", n_tensors=2, n_bytes=20, sha256="y"),
    ]
    path = write_checksums(tmp_path / "checksums.json", infos)
    import json

    payload = json.loads(path.read_text())
    assert payload["total_bytes"] == 30


def test_file_sha256_matches_hashlib_reference(tmp_path: object) -> None:
    import hashlib

    path = tmp_path / "blob.bin"
    path.write_bytes(b"the quick brown fox" * 1000)
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# inspect_header: tensor inventory without loading data
# ---------------------------------------------------------------------------


def test_inspect_header_lists_tensors_without_reading_the_data_region(
    tmp_path: object,
) -> None:
    model = tiny_model()
    export_release(model, tmp_path)
    manifest = read_index(tmp_path)
    shard_name = next(iter(sorted(set(manifest["weight_map"].values()))))
    header = inspect_header(tmp_path / shard_name)

    tensors_in_shard = {
        name for name, fn in manifest["weight_map"].items() if fn == shard_name
    }
    header_keys = {k for k in header if k != "__metadata__"}
    assert header_keys == tensors_in_shard


# ---------------------------------------------------------------------------
# Pickle detection, non-contiguous tensors, and state-dict-only export
# ---------------------------------------------------------------------------


def test_find_pickles_flags_pickle_suffixed_files(tmp_path: object) -> None:
    (tmp_path / "model.bin").write_bytes(b"not really a pickle")
    (tmp_path / "model.safetensors").write_bytes(b"not really safetensors either")
    (tmp_path / "readme.txt").write_text("hi")
    found = find_pickles(tmp_path)
    assert [p.name for p in found] == ["model.bin"]


def test_export_handles_a_non_contiguous_tensor(tmp_path: object) -> None:
    """safetensors stores a flat byte range per tensor, so a transposed view
    has no valid representation on its own; export must materialize it."""
    state = {"w": torch.randn(4, 6).t()}  # non-contiguous
    assert not state["w"].is_contiguous()
    export_state_dict(state, tmp_path)
    reloaded = load_sharded(tmp_path, tie=False)
    torch.testing.assert_close(reloaded["w"], state["w"], rtol=0, atol=0)


def test_export_state_dict_round_trips_a_bare_state_dict(tmp_path: object) -> None:
    linear = nn.Linear(8, 4, bias=True)
    state = linear.state_dict()
    export_state_dict(state, tmp_path)
    reloaded = load_sharded(tmp_path, tie=False)
    assert set(reloaded) == set(state)
    for name in state:
        torch.testing.assert_close(reloaded[name], state[name], rtol=0, atol=0)


def test_convert_pickle_produces_a_loadable_sharded_export(tmp_path: object) -> None:
    state = {"a": torch.randn(3, 3), "b": torch.randn(5)}
    pickle_path = tmp_path / "checkpoint.bin"
    torch.save(state, pickle_path)

    out_dir = tmp_path / "converted"
    convert_pickle(pickle_path, out_dir)
    reloaded = load_sharded(out_dir, tie=False)
    assert set(reloaded) == set(state)
    for name in state:
        torch.testing.assert_close(reloaded[name], state[name], rtol=0, atol=0)
    assert not find_pickles(out_dir)


# ---------------------------------------------------------------------------
# The dependency is hard, and the module says so rather than crashing deep
# ---------------------------------------------------------------------------


def test_safetensors_unavailable_message_names_the_extra() -> None:
    """Block `safetensors` at import time and confirm `save_file` raises the
    module's own exception with actionable text, rather than an ImportError
    three frames down inside a third-party package."""
    blocked = {"safetensors"}
    real_import = builtins.__import__

    def guard(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".")[0] in blocked:
            raise ImportError(f"blocked for the test: {name}")
        return real_import(name, *args, **kwargs)

    saved = {m: sys.modules[m] for m in list(sys.modules) if m.split(".")[0] in blocked}
    saved["llmbook.release.export"] = sys.modules["llmbook.release.export"]
    builtins.__import__ = guard
    try:
        for name in list(sys.modules):
            if name.split(".")[0] in blocked or name == "llmbook.release.export":
                del sys.modules[name]
        degraded = importlib.import_module("llmbook.release.export")
        with pytest.raises(degraded.SafetensorsUnavailable, match="pip install"):
            degraded.save_file({"a": torch.zeros(1)}, "/tmp/unused.safetensors")
    finally:
        builtins.__import__ = real_import
        for name in list(sys.modules):
            if name.split(".")[0] in blocked or name == "llmbook.release.export":
                del sys.modules[name]
        sys.modules.update(saved)
