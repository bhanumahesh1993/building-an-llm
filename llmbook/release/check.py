"""The release gate: five booleans, and a release that cannot ship without them.

Chapter 51 (Distributing a Model at Scale), the hands-on section; the license
half is Chapter 50.

Releasing a model is not an upload. It is a sequence with a gate at the end,
and every rule in the gate encodes a failure the chapters described. The
required-files list catches the release with no license text. The YAML fields
catch the release nobody can find or load. The required sections catch the
release a consumer cannot evaluate, and ``Hardware`` is there because of the
two-day download that opens Chapter 51. The suffix check enforces the
safetensors gate. And the license rules are delegated to Chapter 50, so one
command answers both the format question and the terms question.

The ordering is the design: the gate runs against the *built package*, not
against intentions, so a missing field fails locally in seconds rather than
after an upload.

``check_release`` is the rule set the book prints. ``run_gate`` adds the
ecosystem-enablement rules from the same chapter — the chat template inside
``tokenizer_config.json``, a stated minimum library version, and a
``base_model`` edge on a quantization repository — which are the checks that
decide whether anything downstream can load the release at all.

Sources:
    Hugging Face, "Model Release Checklist" —
    huggingface.co/docs/hub/model-release-checklist.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from llmbook.release.license_check import (
    POLICY_PATH,
    Finding,
    LicenseFact,
    Policy,
    check,
    check_denied,
    check_generators,
    check_obligations,
)
from llmbook.release.model_card import (
    Card,
    declared_license_matches,
    parse_card,
)

REQUIRED = (
    "README.md",
    "config.json",
    "tokenizer_config.json",
    "LICENSE",
    "model.safetensors.index.json",
)

LICENSE_FACTS_NAME = "license_facts.json"
MANIFEST_NAME = "corpus_manifest.json"


def check_release(root: Path, p: Policy) -> list[Finding]:
    """Block a release a consumer could not evaluate."""
    out = [Finding(n, "missing") for n in REQUIRED if not (root / n).exists()]
    card = parse_card(root / "README.md")  # YAML front matter
    for field in ("license", "pipeline_tag", "library_name"):
        if not card.meta.get(field):
            out.append(Finding("README.md", f"yaml:{field}"))
    for section in ("Evaluation", "Limitations", "Hardware"):
        if not card.has_section(section):
            out.append(Finding("README.md", f"section:{section}"))
    if any(q.suffix in (".bin", ".pt", ".pth") for q in root.rglob("*")):
        out.append(Finding("weights", "pickle-format"))
    return out + check_licenses(root, p)  # Chapter 50


def check_licenses(root: Path, p: Policy) -> list[Finding]:
    """Chapter 50's rules, applied to a built package.

    Two sources of facts: ``license_facts.json`` written by the collectors,
    and the shipped ``LICENSE`` file itself, which must agree with the license
    the card declares. A card declaring a license the repository does not
    contain is a release blocker, not a formatting issue.
    """
    out: list[Finding] = []
    facts_path = root / LICENSE_FACTS_NAME
    if not facts_path.exists():
        # Fail closed. A release with no license bookkeeping is not a release
        # with permissive terms; it is a release whose terms are unstated.
        return [Finding(LICENSE_FACTS_NAME, "missing")]
    facts = load_facts(facts_path)
    out.extend(check(facts, p))
    out.extend(check_denied(facts, p))
    out.extend(check_obligations(facts, p))
    out.extend(check_generators(_manifest_generators(root), p))
    card = parse_card(root / "README.md")
    if (
        p.require_card_matches_file
        and card.declared_license
        and not declared_license_matches(card, root / "LICENSE")
    ):
        out.append(
            Finding(
                "LICENSE",
                "card-license-mismatch",
                f"card declares {card.declared_license!r}",
            )
        )
    return out


def load_facts(path: str | Path) -> list[LicenseFact]:
    """Read the collectors' output back into records."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw.get("facts", raw) if isinstance(raw, dict) else raw
    return [LicenseFact(**row) for row in rows]


def write_facts(facts: Sequence[LicenseFact], path: str | Path) -> Path:
    """Write the collectors' output into the package the gate will read."""
    from dataclasses import asdict

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"facts": [asdict(f) for f in facts]}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out


def _manifest_generators(root: Path) -> list[str]:
    """Distinct generator names from the corpus manifest, if one shipped."""
    path = root / MANIFEST_NAME
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = raw.get("records", raw if isinstance(raw, list) else [])
    return sorted({str(r.get("generator", "")) for r in records if r.get("generator")})


def check_ecosystem(root: Path) -> list[Finding]:
    """The enablement rules: can anything downstream actually load this?

    Unglamorous, happens in other people's repositories, and skipping it is
    the single most common way a technically good release fails to get used.

    * The chat template belongs in the ``chat_template`` field of
      ``tokenizer_config.json``, not in the README and not in an example
      script, because that field is the one every loader reads. A model whose
      template lives only in prose will be used without it.
    * A stated minimum library version turns a two-day failure into a
      two-second decision not to start.
    * A quantization repository with no ``base_model`` edge is an orphan.
    """
    out: list[Finding] = []
    tok_path = root / "tokenizer_config.json"
    if tok_path.exists():
        tok = json.loads(tok_path.read_text(encoding="utf-8"))
        if not tok.get("chat_template"):
            out.append(
                Finding(
                    "tokenizer_config.json",
                    "no-chat-template",
                    "an instruct model without one behaves like a base model",
                )
            )
    card = parse_card(root / "README.md")
    if not _mentions_min_version(card):
        out.append(
            Finding("README.md", "no-min-library-version", "see the Hardware section")
        )
    relation = card.meta.get("base_model_relation")
    if relation == "quantized" and not card.meta.get("base_model"):
        out.append(Finding("README.md", "quantization-orphan"))
    for extra in (".ckpt",):
        if any(q.suffix == extra for q in root.rglob("*")):
            out.append(Finding("weights", "pickle-format", extra))
    return out


def _mentions_min_version(card: Card) -> bool:
    """A minimum version is stated somewhere a consumer will read it."""
    body = card.body.lower()
    return (">=" in body and "transformers" in body) or "minimum" in body


RULES: dict[str, str] = {
    "missing": "every file in REQUIRED is present",
    "yaml": "license, pipeline_tag and library_name are set in the card's "
    "front matter, so a consumer can decide before downloading",
    "section": "the card has Evaluation, Limitations and Hardware sections, "
    "because a release a consumer cannot evaluate is a release they will not "
    "use",
    "pickle-format": "no .bin, .pt, .pth or .ckpt weights: loading a pickle "
    "from an untrusted source is executing code from an untrusted source",
    "license": "every input's terms were read, dated, hashed, and are "
    "compatible with what this release intends to do (Chapter 50)",
    "card-license-mismatch": "the license the card declares is the license "
    "the repository actually contains",
    "no-chat-template": "the chat template is in tokenizer_config.json, the "
    "field every loader reads, not in the README",
    "no-min-library-version": "the card states a minimum library version, so "
    "a two-day download does not end in a KeyError on model_type",
    "quantization-orphan": "a quantization repository links back through "
    "base_model at a pinned revision",
}


def explain() -> str:
    """List every rule and what it enforces. ``check_release.py --explain``."""
    width = max(len(k) for k in RULES)
    lines = ["release gate rules:"]
    lines.extend(f"  {name:<{width}}  {why}" for name, why in sorted(RULES.items()))
    lines.append("")
    lines.append("required files: " + ", ".join(REQUIRED))
    return "\n".join(lines)


def run_gate(
    root: str | Path,
    policy: Policy | None = None,
    *,
    license_policy: str | Path = POLICY_PATH,
    skip: Sequence[str] = (),
) -> list[Finding]:
    """Everything: the printed rules plus the ecosystem rules.

    This is what ``scripts/check_release.py`` runs and what CI runs on a
    release commit. It exits non-zero on any finding, which is what makes it a
    gate rather than a report.

    Args:
        root: The built package directory.
        policy: An already-loaded policy. When omitted, ``license_policy`` is
            read from disk, and a missing policy file is an error rather than
            a permissive default.
        license_policy: Path to the policy YAML.
        skip: Rule prefixes to suppress. Every skip is echoed by the script
            that ran it, because a gate with silent exemptions is a report.
    """
    base = Path(root)
    resolved = policy if policy is not None else Policy.from_yaml(license_policy)
    findings = check_release(base, resolved) + check_ecosystem(base)
    if not skip:
        return findings
    prefixes = tuple(skip)
    return [f for f in findings if not f.rule.startswith(prefixes)]


def render_findings(findings: Sequence[Finding]) -> str:
    """Human-readable output that names the artifact and the rule."""
    if not findings:
        return "release gate: 0 findings"
    lines = [f"release gate: {len(findings)} finding(s)"]
    lines.extend(f"  {f}" for f in findings)
    return "\n".join(lines)
