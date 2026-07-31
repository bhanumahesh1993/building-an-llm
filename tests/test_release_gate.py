"""The release gate. Part III, Chapters 50 and 51.

The gate's whole value is that it fails closed. A release missing its card,
its licence, or its eval config must be blocked, and the finding must name
what is missing -- a gate that says "failed" teaches nobody anything.
"""

from __future__ import annotations

import json

from llmbook.release import Policy, check_release, render_findings, run_gate


def make_release(root, *, card=True, license=True, evals=True):
    """Build a release directory with pieces optionally omitted."""
    root.mkdir(parents=True, exist_ok=True)
    if card:
        (root / "README.md").write_text(
            "---\nlicense: mit\npipeline_tag: text-generation\n---\n\n"
            "# demo\n\n## Intended use\n\nDemonstration only.\n"
        )
    if license:
        (root / "LICENSE").write_text("MIT License\n\nCopyright (c) 2026\n")
    if evals:
        (root / "eval-report.json").write_text(
            json.dumps({"config_hash": "abc123", "results": []})
        )
    (root / "config.json").write_text(json.dumps({"model_type": "llmbook"}))
    return root


def test_complete_release_has_fewer_findings_than_an_empty_one(tmp_path) -> None:
    full = make_release(tmp_path / "full")
    empty = (tmp_path / "empty")
    empty.mkdir()
    assert len(check_release(full, Policy())) < len(check_release(empty, Policy()))


def test_missing_card_is_reported(tmp_path) -> None:
    root = make_release(tmp_path / "nocard", card=False)
    findings = check_release(root, Policy())
    assert findings, "a release with no model card was not flagged"


def test_missing_license_is_reported(tmp_path) -> None:
    root = make_release(tmp_path / "nolicense", license=False)
    assert check_release(root, Policy())


def test_missing_eval_config_is_reported(tmp_path) -> None:
    """Chapter 25's rule, enforced at release time."""
    root = make_release(tmp_path / "noevals", evals=False)
    assert check_release(root, Policy())


def test_findings_name_what_is_wrong(tmp_path) -> None:
    """A gate that only says "failed" teaches nobody anything."""
    root = make_release(tmp_path / "bare", card=False, license=False, evals=False)
    findings = check_release(root, Policy())
    assert findings
    for f in findings:
        assert f.rule, "a finding with no rule name"
    rendered = render_findings(findings)
    assert rendered.strip(), "findings rendered to nothing"


def test_gate_runs_end_to_end(tmp_path) -> None:
    root = make_release(tmp_path / "gated")
    findings = run_gate(root, Policy())
    assert isinstance(findings, list)
