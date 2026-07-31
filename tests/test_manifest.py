"""Provenance records. Part I, Chapter 5.

Provenance is cheap to record and impossible to reconstruct. The checks fail
closed on purpose: a record missing its licence looks like diligence while
carrying none, and Part III's release gate depends on that difference being
visible rather than assumed.
"""

from __future__ import annotations

from datetime import date

from llmbook.data.manifest import (
    SourceRecord,
    check_corpus,
    dump_manifest,
    load_manifest,
)


def a_record(**kw: object) -> SourceRecord:
    base = {
        "source_id": "fineweb-edu-sample",
        "uri": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "revision": "v1.0",
        "fetched_at": date(2026, 3, 1),
        "license": "CC-BY-4.0",
        "license_uri": "https://creativecommons.org/licenses/by/4.0/",
        "license_text_sha256": "0" * 64,
        "content_sha256": "1" * 64,
        "n_documents": 1000,
        "n_bytes": 5_000_000,
        "pii_policy": "scrubbed",
        "optout_applied": True,
    }
    base.update(kw)
    return SourceRecord(**base)  # type: ignore[arg-type]


def test_manifest_round_trips(tmp_path) -> None:
    records = [a_record(), a_record(source_id="second", license="MIT")]
    path = dump_manifest(records, tmp_path / "manifest.json")
    loaded = load_manifest(path)
    assert [r.source_id for r in loaded] == ["fineweb-edu-sample", "second"]
    assert loaded[1].license == "MIT"
    assert loaded[0].fetched_at == date(2026, 3, 1)
    assert loaded[0].n_documents == 1000


def test_clean_corpus_reports_no_problems() -> None:
    records = [a_record(), a_record(source_id="b")]
    assert check_corpus(records, allow_unknown=False) == []


def test_unknown_licence_is_reported_when_not_allowed() -> None:
    """UNKNOWN is a legitimate value and a release blocker, not a silence.

    Note the spelling. The sentinel is upper-case UNKNOWN; a lower-case
    "unknown" is treated as an ordinary licence string that simply is not on
    the allowlist, which is a different and less informative problem. That
    distinction is easy to get wrong from the outside, so it is pinned here.
    """
    assert check_corpus([a_record(license="UNKNOWN")], allow_unknown=False)


def test_unknown_licence_can_be_permitted_explicitly() -> None:
    """Allowing it must be a decision somebody made, not a default."""
    permitted = check_corpus([a_record(license="UNKNOWN")], allow_unknown=True)
    blocked = check_corpus([a_record(license="UNKNOWN")], allow_unknown=False)
    assert permitted == []
    assert len(blocked) == 1


def test_unlisted_licence_is_reported() -> None:
    """Anything off the allowlist is a problem, allow_unknown notwithstanding."""
    problems = check_corpus([a_record(license="GPL-3.0")], allow_unknown=True)
    assert any("not allowlisted" in p for p in problems)


def test_missing_licence_text_is_reported() -> None:
    """Recording the licence name without its text is not evidence."""
    problems = check_corpus(
        [a_record(license_text_sha256="")], allow_unknown=False
    )
    assert any("no license text" in p for p in problems)


def test_synthetic_source_needs_a_generator_licence() -> None:
    """Chapter 48: another model's outputs carry that model's terms."""
    problems = check_corpus(
        [a_record(generator_model="some-llm", generator_license="")],
        allow_unknown=False,
    )
    assert any("generator license missing" in p for p in problems)
