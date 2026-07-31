"""The release gate, Chapters 50-51: incomplete blocks, complete passes.

`llmbook/release/check.py` and `scripts/check_release.py` are what CI runs on
a release commit. The property this file exists to prove, stated in the
module's own docstring, is that "a release missing a card, licence, or eval
config is blocked; a complete one passes" -- and specifically that each of
those three failure modes is caught *individually*: a release missing only
its evaluation section, or only its license bookkeeping, or only its card
entirely, must each produce a finding named for what is actually missing,
not a generic failure.

The fixture below builds one release directory that passes every check, then
each blocking test removes or corrupts exactly one thing and asserts the
gate names it. That is the same "start from correct, break one property at a
time" shape as `test_model.py`'s causality test.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

import check_release as check_release_cli

from llmbook.release.check import (
    LICENSE_FACTS_NAME,
    MANIFEST_NAME,
    REQUIRED,
    check_ecosystem,
    check_licenses,
    check_release,
    explain,
    render_findings,
    run_gate,
    write_facts,
)
from llmbook.release.license_check import (
    Finding,
    LicenseFact,
    Policy,
    check,
    check_denied,
    check_obligations,
)

TODAY = "2026-07-31"


def make_policy(**overrides: object) -> Policy:
    base: dict[str, object] = {
        "allowed_spdx": ("MIT", "Apache-2.0"),
        "allow_custom": False,
        "max_age_days": 180,
        "today": TODAY,
        "denied_spdx": ("CC-BY-NC-4.0",),
        "obligations": {"CC-BY-SA-4.0": "share-alike on derived text"},
        "release_license": "MIT",
        "require_license_file": True,
        "require_card_matches_file": True,
    }
    base.update(overrides)
    return Policy(**base)  # type: ignore[arg-type]


CARD_BODY = """# llmbook-tiny

## Evaluation

| Task | Metric | Value |
| --- | --- | --- |
| perplexity | ppl | 12.0 |

## Limitations

- Not evaluated for anything beyond the book's exercises.

## Hardware

- **Minimum measured configuration:** 1 x consumer GPU with 8 GB, at `bf16`.
- **Loader:** `transformers` >= 4.44
"""


def _write_readme(root: Path, *, license_field: str = "MIT") -> None:
    front_matter = (
        f"---\nlicense: {license_field}\npipeline_tag: text-generation\n"
        "library_name: transformers\n---\n"
    )
    (root / "README.md").write_text(front_matter + CARD_BODY, encoding="utf-8")


def build_complete_release(root: Path) -> Policy:
    """A release directory with every required piece present and consistent."""
    root.mkdir(parents=True, exist_ok=True)
    _write_readme(root)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8"
    )
    (root / "LICENSE").write_text(
        "MIT License\n\nPermission is hereby granted, free of charge, ...",
        encoding="utf-8",
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": {}}),
        encoding="utf-8",
    )
    fact = LicenseFact(
        artifact="base_model",
        identifier="org/llmbook-tiny@abc1234",
        spdx="MIT",
        license_uri="https://example.invalid/license",
        text_sha256="a" * 64,
        read_on="2026-07-01",
        use_restrictions=False,
        outputs_restricted=False,
    )
    write_facts([fact], root / LICENSE_FACTS_NAME)
    return make_policy()


# ---------------------------------------------------------------------------
# A complete release passes
# ---------------------------------------------------------------------------


def test_a_complete_release_has_no_findings(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    assert run_gate(tmp_path, policy) == []


def test_render_findings_reports_zero_for_a_clean_gate(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    assert render_findings(run_gate(tmp_path, policy)) == "release gate: 0 findings"


# ---------------------------------------------------------------------------
# Missing the card, entirely or in part, blocks
# ---------------------------------------------------------------------------


def test_missing_readme_blocks_with_a_named_finding(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    (tmp_path / "README.md").unlink()
    findings = run_gate(tmp_path, policy)
    assert Finding("README.md", "missing") in findings


def test_card_missing_the_evaluation_section_blocks() -> None:
    """The 'eval config' the module's own words refer to: the card's
    Evaluation section, required so a consumer can decide before pulling the
    weights."""
    from llmbook.release.model_card import Card, card_findings

    card = Card(
        meta={"license": "MIT", "pipeline_tag": "text-generation", "library_name": "transformers"},
        body="# Model\n\n## Limitations\n\nnone\n\n## Hardware\n\n1 GPU\n",
    )
    findings = card_findings(card)
    assert ("README.md", "section:Evaluation") in findings
    assert not any(f[1].startswith("yaml:") for f in findings)


def test_card_missing_a_yaml_field_blocks(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    # Overwrite with a card that has no `license` in the front matter.
    (tmp_path / "README.md").write_text(
        "---\npipeline_tag: text-generation\nlibrary_name: transformers\n---\n"
        + CARD_BODY,
        encoding="utf-8",
    )
    findings = run_gate(tmp_path, policy)
    assert Finding("README.md", "yaml:license") in findings


@pytest.mark.parametrize("section", ["Evaluation", "Limitations", "Hardware"])
def test_card_missing_any_required_section_blocks(tmp_path: Path, section: str) -> None:
    policy = build_complete_release(tmp_path)
    front_matter = (
        "---\nlicense: MIT\npipeline_tag: text-generation\n"
        "library_name: transformers\n---\n"
    )
    # Drop the whole section, not just its heading line, or the table rows
    # below it look like body text under a different section.
    out_lines: list[str] = []
    skipping = False
    for line in CARD_BODY.splitlines():
        if line.startswith("## ") and section in line:
            skipping = True
            continue
        if line.startswith("## ") and skipping:
            skipping = False
        if not skipping:
            out_lines.append(line)
    (tmp_path / "README.md").write_text(
        front_matter + "\n".join(out_lines), encoding="utf-8"
    )
    findings = run_gate(tmp_path, policy)
    assert Finding("README.md", f"section:{section}") in findings


# ---------------------------------------------------------------------------
# Missing licence bookkeeping blocks
# ---------------------------------------------------------------------------


def test_missing_license_facts_file_fails_closed(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    (tmp_path / LICENSE_FACTS_NAME).unlink()
    findings = check_licenses(tmp_path, policy)
    assert findings == [Finding(LICENSE_FACTS_NAME, "missing")]


def test_missing_license_file_blocks(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    (tmp_path / "LICENSE").unlink()
    findings = run_gate(tmp_path, policy)
    assert Finding("LICENSE", "missing") in findings


def test_card_license_mismatch_blocks(tmp_path: Path) -> None:
    """The card declares MIT; the shipped file is something else entirely.
    Both individually-valid, jointly a lie a consumer would only discover
    after reading both files themselves."""
    policy = build_complete_release(tmp_path)
    (tmp_path / "LICENSE").write_text(
        "Apache License\nVersion 2.0, January 2004\n", encoding="utf-8"
    )
    findings = check_licenses(tmp_path, policy)
    assert any(f.rule == "card-license-mismatch" for f in findings)


def test_disallowed_spdx_on_the_base_model_blocks(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    fact = LicenseFact(
        artifact="base_model",
        identifier="org/model@rev",
        spdx="GPL-2.0",  # not in allowed_spdx
        license_uri="https://example.invalid",
        text_sha256="b" * 64,
        read_on="2026-07-01",
        use_restrictions=False,
        outputs_restricted=False,
    )
    write_facts([fact], tmp_path / LICENSE_FACTS_NAME)
    findings = run_gate(tmp_path, policy)
    assert Finding("base_model", "spdx:GPL-2.0") in findings


def test_custom_terms_block_unless_the_policy_allows_them() -> None:
    policy = make_policy(allow_custom=False)
    fact = LicenseFact(
        artifact="dataset:foo",
        identifier="foo-corpus",
        spdx=None,
        license_uri="",
        text_sha256="c" * 64,
        read_on=TODAY,
        use_restrictions=False,
        outputs_restricted=False,
    )
    assert Finding("dataset:foo", "custom-terms") in check([fact], policy)
    assert check([fact], make_policy(allow_custom=True)) == []


def test_stale_license_read_blocks() -> None:
    policy = make_policy(max_age_days=30)
    fact = LicenseFact(
        artifact="base_model",
        identifier="org/model@rev",
        spdx="MIT",
        license_uri="",
        text_sha256="d" * 64,
        read_on="2025-01-01",  # far older than 30 days before TODAY
        use_restrictions=False,
        outputs_restricted=False,
    )
    assert Finding("base_model", "stale-read") in check([fact], policy)


def test_missing_license_text_hash_blocks() -> None:
    """`text_sha256` is what turns a claim into evidence; an unread license
    is exactly as blocked as a missing one."""
    policy = make_policy()
    fact = LicenseFact(
        artifact="base_model",
        identifier="org/model@rev",
        spdx="MIT",
        license_uri="",
        text_sha256="",
        read_on=TODAY,
        use_restrictions=False,
        outputs_restricted=False,
    )
    assert Finding("base_model", "no-license-text") in check([fact], policy)


def test_denied_spdx_is_reported_by_name() -> None:
    policy = make_policy()
    fact = LicenseFact(
        artifact="dataset:x",
        identifier="x",
        spdx="CC-BY-NC-4.0",
        license_uri="",
        text_sha256="e" * 64,
        read_on=TODAY,
        use_restrictions=False,
        outputs_restricted=False,
    )
    findings = check_denied([fact], policy)
    assert findings == [Finding("dataset:x", "denied-spdx:CC-BY-NC-4.0", "x")]


def test_permitted_obligation_without_a_reviewer_blocks() -> None:
    """Share-alike and similar terms are permitted, but the gate requires the
    obligation was actually recorded by a person, not merely allowed."""
    policy = make_policy(obligations={"CC-BY-SA-4.0": "share-alike"})
    unreviewed = LicenseFact(
        artifact="dataset:y", identifier="y", spdx="CC-BY-SA-4.0", license_uri="",
        text_sha256="f" * 64, read_on=TODAY, use_restrictions=False,
        outputs_restricted=False, reviewer="",
    )
    reviewed = LicenseFact(
        **{**asdict(unreviewed), "reviewer": "a. reviewer"}
    )
    assert check_obligations([unreviewed], policy) == [
        Finding("dataset:y", "obligation-unrecorded:CC-BY-SA-4.0", "share-alike")
    ]
    assert check_obligations([reviewed], policy) == []


def test_restricted_generator_blocks(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    policy.restricted_generators = ("restricted-teacher",)
    (tmp_path / MANIFEST_NAME).write_text(
        json.dumps({"records": [{"generator": "restricted-teacher"}]}),
        encoding="utf-8",
    )
    findings = run_gate(tmp_path, policy)
    assert Finding(
        "synthetic-data", "restricted-generator", "restricted-teacher"
    ) in findings


# ---------------------------------------------------------------------------
# Ecosystem rules: can anything downstream actually load this
# ---------------------------------------------------------------------------


def test_tokenizer_config_without_a_chat_template_blocks(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    del policy
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({}), encoding="utf-8"
    )
    findings = check_ecosystem(tmp_path)
    assert any(f.rule == "no-chat-template" for f in findings)


def test_no_stated_minimum_library_version_blocks(tmp_path: Path) -> None:
    build_complete_release(tmp_path)
    _write_readme(tmp_path)
    stripped = "\n".join(
        line
        for line in CARD_BODY.splitlines()
        if "transformers" not in line.lower() and "minimum" not in line.lower()
    )
    (tmp_path / "README.md").write_text(
        "---\nlicense: MIT\npipeline_tag: text-generation\n"
        "library_name: transformers\n---\n" + stripped,
        encoding="utf-8",
    )
    findings = check_ecosystem(tmp_path)
    assert any(f.rule == "no-min-library-version" for f in findings)


def test_quantized_variant_without_a_base_model_edge_is_an_orphan(
    tmp_path: Path,
) -> None:
    build_complete_release(tmp_path)
    front_matter = (
        "---\nlicense: MIT\npipeline_tag: text-generation\n"
        "library_name: transformers\nbase_model_relation: quantized\n---\n"
    )
    (tmp_path / "README.md").write_text(front_matter + CARD_BODY, encoding="utf-8")
    findings = check_ecosystem(tmp_path)
    assert any(f.rule == "quantization-orphan" for f in findings)


# ---------------------------------------------------------------------------
# Pickle weights block, regardless of what else is present
# ---------------------------------------------------------------------------


def test_pickle_format_weights_block(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    (tmp_path / "model.bin").write_bytes(b"not really a pickle")
    findings = check_release(tmp_path, policy)
    assert any(f.rule == "pickle-format" for f in findings)


# ---------------------------------------------------------------------------
# skip suppresses named rules, and is meant to be visible when it does
# ---------------------------------------------------------------------------


def test_skip_suppresses_only_the_named_rule_prefix(tmp_path: Path) -> None:
    policy = build_complete_release(tmp_path)
    (tmp_path / LICENSE_FACTS_NAME).unlink()
    without_skip = run_gate(tmp_path, policy)
    assert any(f.rule == "missing" for f in without_skip)

    with_skip = run_gate(tmp_path, policy, skip=["missing"])
    assert not any(f.rule == "missing" for f in with_skip)


# ---------------------------------------------------------------------------
# explain() and the CLI
# ---------------------------------------------------------------------------


def test_explain_lists_every_rule_and_every_required_file() -> None:
    text = explain()
    for name in REQUIRED:
        assert name in text
    assert "card-license-mismatch" in text
    assert "quantization-orphan" in text


def test_cli_explain_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    rc = check_release_cli.main(["--explain"])
    assert rc == 0
    assert "release gate rules" in capsys.readouterr().out


def test_cli_blocks_an_incomplete_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "junk.txt").write_text("nothing here", encoding="utf-8")
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        "allow: [MIT]\nrelease_license: MIT\n", encoding="utf-8"
    )
    rc = check_release_cli.main(
        [str(tmp_path), "--license-policy", str(policy_path)]
    )
    assert rc == 1
    assert "finding(s)" in capsys.readouterr().out


def test_cli_passes_a_complete_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    build_complete_release(tmp_path)
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        "allow: [MIT]\nrelease_license: MIT\n"
        "gate:\n  require_license_file: true\n  require_card_matches_file: true\n",
        encoding="utf-8",
    )
    rc = check_release_cli.main([str(tmp_path), "--license-policy", str(policy_path)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "all checks passed" in out


def test_cli_warn_only_exits_zero_despite_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text("allow: [MIT]\nrelease_license: MIT\n", encoding="utf-8")
    rc = check_release_cli.main(
        [str(tmp_path), "--license-policy", str(policy_path), "--warn-only"]
    )
    assert rc == 0
    assert "finding(s)" in capsys.readouterr().out


def test_cli_json_output_is_a_list_of_strings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text("allow: [MIT]\nrelease_license: MIT\n", encoding="utf-8")
    rc = check_release_cli.main(
        [str(tmp_path), "--license-policy", str(policy_path), "--json"]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, list)
    assert all(isinstance(item, str) for item in payload)
    assert payload


def test_cli_errors_on_a_missing_directory() -> None:
    with pytest.raises(SystemExit, match="no such release directory"):
        check_release_cli.main(["/definitely/does/not/exist/anywhere"])
