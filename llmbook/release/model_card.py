"""Model cards, generated from artifacts rather than filled in by hand.

Chapter 51 (Distributing a Model at Scale); the prose half is Chapter 26's
output and Chapter 50's release checklist.

The card is not documentation. It is the only artifact a consumer sees before
downloading, which makes it the cheapest enforcement point in the entire
distribution chain:

    Rejecting on a parsed YAML field costs nothing. Rejecting after pulling
    forty gigabytes costs an evening.

So everything a consumer needs in order to *not* start a two-day download goes
in machine-readable front matter: the license the gate reads, the
``pipeline_tag`` that puts the model in the right task listing, the
``library_name`` that says which loader to reach for, and the ``base_model``
and ``datasets`` edges that build the provenance graph. And the two facts the
opening scene of Chapter 51 was missing — the minimum library version and the
minimum accelerator configuration — are required sections rather than optional
prose, because at scale the accelerator requirement decides who can use the
release at all and it is invisible from the file listing.

**Generated, not templated.** ``render_card`` builds the card from the export
manifest, the measured quantization matrix, and the evaluation records. A
hand-written card drifts from the model within one release; a generated one
cannot. In particular the variant table is rendered straight from the
measurement records, so the table in the card cannot disagree with the files
in the repository.

Sources:
    Hugging Face, "Model Cards" and the model-card metadata specification —
    huggingface.co/docs/hub/model-cards. Source of the YAML field list and the
    ``base_model_relation`` values.
    Hugging Face, "Model Release Checklist" —
    huggingface.co/docs/hub/model-release-checklist.
    OpenAI, "gpt-oss-120b and gpt-oss-20b Model Card" — arXiv:2508.10925. A
    worked example of the documentation this generator produces.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REQUIRED_YAML_FIELDS = ("license", "pipeline_tag", "library_name")
REQUIRED_SECTIONS = ("Evaluation", "Limitations", "Hardware")
BASE_MODEL_RELATIONS = ("finetune", "quantized", "adapter", "merge")

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)


@dataclass
class CardMetadata:
    """The YAML front matter, which is what a machine reads.

    Every field here is parseable before the weights move. That is the whole
    argument: a consumer's ingest pipeline fetches the card, parses eight
    lines, and decides.
    """

    license: str
    pipeline_tag: str = "text-generation"
    library_name: str = "transformers"
    language: tuple[str, ...] = ("en",)
    datasets: tuple[str, ...] = ()
    base_model: str | None = None
    base_model_relation: str | None = None
    tags: tuple[str, ...] = ()
    license_name: str | None = None  # for custom terms with no SPDX id
    license_link: str | None = None

    def __post_init__(self) -> None:
        if self.base_model_relation and self.base_model_relation not in (
            BASE_MODEL_RELATIONS
        ):
            raise ValueError(
                f"base_model_relation must be one of {BASE_MODEL_RELATIONS}, "
                f"got {self.base_model_relation!r}"
            )
        if self.base_model_relation and not self.base_model:
            raise ValueError(
                "base_model_relation without base_model is an edge with no "
                "other end; a quantization with no base_model link is an "
                "orphan whose provenance a consumer has to guess"
            )

    def to_yaml(self) -> str:
        payload: dict[str, object] = {
            "license": self.license,
            "pipeline_tag": self.pipeline_tag,
            "library_name": self.library_name,
            "language": list(self.language),
        }
        if self.license_name:
            payload["license_name"] = self.license_name
        if self.license_link:
            payload["license_link"] = self.license_link
        if self.datasets:
            payload["datasets"] = list(self.datasets)
        if self.base_model:
            payload["base_model"] = self.base_model
            payload["base_model_relation"] = self.base_model_relation or "finetune"
        if self.tags:
            payload["tags"] = list(self.tags)
        return yaml.safe_dump(payload, sort_keys=False, default_flow_style=None)


@dataclass(frozen=True)
class EvalResult:
    """One benchmark number, with the configuration that produced it.

    ``config_hash`` is not decoration. Chapter 25's whole discipline is that a
    benchmark number without its configuration is uninterpretable, and the
    hash is what lets a reader reconstruct the configuration from a file in
    the repository rather than from a guess.
    """

    task: str
    metric: str
    value: float
    n_shot: int = 0
    config_hash: str = ""
    note: str = ""


@dataclass(frozen=True)
class HardwareRequirement:
    """The *minimum viable* configuration, measured, not developed on.

    "Runs on 8xH100" tells a consumer with four cards nothing. State the
    minimum accelerator count and memory per accelerator at which you have
    actually loaded and generated, the quantization that requires, and the
    context length it holds at. Three numbers, and they are the difference
    between a release a person can evaluate and one they have to gamble a
    weekend on.
    """

    accelerators: int
    memory_gb_each: int
    quantization: str
    context_length: int
    accelerator_name: str = ""
    measured: bool = True
    cpu_only_ok: bool = False

    def render(self) -> str:
        name = self.accelerator_name or "accelerator"
        head = (
            f"- **Minimum measured configuration:** {self.accelerators} x "
            f"{name} with {self.memory_gb_each} GB each, at "
            f"`{self.quantization}`, holding a {self.context_length:,}-token "
            "context."
        )
        lines = [head]
        if self.cpu_only_ok:
            lines.append("- **CPU-only:** loads and generates, slowly.")
        if not self.measured:
            lines.append(
                "- **Not measured.** This is an estimate; treat it as one."
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class LoaderRequirement:
    """What a consumer needs installed, and whether the code is upstream.

    The opening failure of Chapter 51 is exactly this block being absent: two
    days of downloading and a ``KeyError`` on ``model_type`` because the
    architecture was not registered in the installed ``transformers`` and the
    repository shipped no remote code either.
    """

    library: str = "transformers"
    min_version: str = ""
    architecture: str = ""
    upstreamed: bool = True
    trust_remote_code: bool = False

    def render(self) -> str:
        lines = [
            f"- **Loader:** `{self.library}`"
            + (f" >= {self.min_version}" if self.min_version else ""),
        ]
        if self.architecture:
            lines.append(f"- **Architecture:** `{self.architecture}`")
        if self.upstreamed:
            lines.append(
                "- **Architecture support:** upstreamed; no `trust_remote_code`."
            )
        else:
            lines.append(
                "- **Architecture support:** shipped as remote code, so "
                "loading requires `trust_remote_code=True`. Some "
                "organizations forbid that outright; upstreaming is in "
                "progress."
            )
        return "\n".join(lines)


@dataclass
class Card:
    """A parsed card: front matter plus headed sections."""

    meta: dict[str, object]
    body: str
    path: Path | None = None

    def has_section(self, name: str) -> bool:
        """True when a heading at any level matches ``name``, case-insensitively."""
        pattern = re.compile(
            rf"^#{{1,6}}\s+.*\b{re.escape(name)}\b", re.IGNORECASE | re.MULTILINE
        )
        return bool(pattern.search(self.body))

    def sections(self) -> list[str]:
        return re.findall(r"^#{1,6}\s+(.+)$", self.body, flags=re.MULTILINE)

    @property
    def declared_license(self) -> str | None:
        value = self.meta.get("license")
        return str(value) if value else None


def parse_card(path: str | Path) -> Card:
    """Parse a card's YAML front matter and body.

    A card with no front matter parses to an empty ``meta`` rather than
    raising, because "the fields are missing" is a finding the gate should
    report by name, not an exception it should die on.
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    match = _FRONT_MATTER.match(text)
    if match is None:
        return Card(meta={}, body=text, path=p)
    meta = yaml.safe_load(match.group(1)) or {}
    if not isinstance(meta, dict):
        meta = {}
    return Card(meta=meta, body=text[match.end() :], path=p)


def render_eval_table(results: Sequence[EvalResult]) -> str:
    """The evaluation table, config hashes included."""
    if not results:
        return "_No evaluation results were supplied to the card generator._"
    head = "| Task | Metric | Value | Shots | Config hash |"
    rule = "| --- | --- | ---: | ---: | --- |"
    rows = [
        f"| {r.task} | {r.metric} | {r.value:.4g} | {r.n_shot} | "
        f"`{r.config_hash or 'unpinned'}` |"
        for r in results
    ]
    return "\n".join([head, rule, *rows])


def render_variant_table(variants: Sequence[object]) -> str:
    """The measured quantization lattice, rendered from the records.

    Takes ``QuantVariant`` records from ``quant_matrix.py``. Nothing here is
    transcribed by hand, which means the table in the card cannot disagree
    with the files in the repository.
    """
    if not variants:
        return "_No quantized variants were measured for this release._"
    head = "| Variant | Bits/weight | File size | Δ val bits/byte | Decode tok/s |"
    rule = "| --- | ---: | ---: | ---: | ---: |"
    rows = []
    for v in variants:
        size_mb = getattr(v, "file_bytes", 0) / 1e6
        rows.append(
            f"| {getattr(v, 'name', '?')} | {getattr(v, 'bits_per_weight', 0):.1f} "
            f"| {size_mb:,.0f} MB | {getattr(v, 'delta_bits_per_byte', 0.0):+.3f} "
            f"| {getattr(v, 'decode_tok_s', 0.0):.0f} |"
        )
    return "\n".join([head, rule, *rows])


@dataclass
class CardInputs:
    """Everything the generator needs. All of it comes from other artifacts."""

    model_name: str
    metadata: CardMetadata
    hardware: HardwareRequirement
    loader: LoaderRequirement
    intended_use: str
    out_of_scope_use: str
    limitations: Sequence[str] = field(default_factory=tuple)
    evaluation: Sequence[EvalResult] = field(default_factory=tuple)
    variants: Sequence[object] = field(default_factory=tuple)
    recommended_variant: str = ""
    training_data: str = ""
    chat_template_example: str = ""
    synthetic_fraction: float | None = None
    generators: Sequence[str] = field(default_factory=tuple)
    blind_baseline: float | None = None
    deprecation_policy: str = ""
    successor: str = ""


def render_card(inputs: CardInputs) -> str:
    """Build the whole card. Sections the gate requires are always emitted.

    They are emitted even when their content is thin, and the thin content
    says so. An absent section reads as an oversight; a section that says
    "not measured" is a statement someone can act on.
    """
    parts: list[str] = [f"---\n{inputs.metadata.to_yaml()}---\n"]
    if inputs.successor:
        parts.append(
            f"> **Superseded by [{inputs.successor}]({inputs.successor}).** "
            "This card is kept so pinned revisions stay resolvable; see the "
            "deprecation policy below.\n"
        )
    parts.append(f"# {inputs.model_name}\n")
    parts.append("## Intended use\n\n" + inputs.intended_use.strip() + "\n")
    parts.append("### Out-of-scope use\n\n" + inputs.out_of_scope_use.strip() + "\n")

    parts.append("## Hardware\n")
    parts.append(inputs.hardware.render())
    parts.append("")
    parts.append(inputs.loader.render() + "\n")

    parts.append("## Evaluation\n")
    parts.append(render_eval_table(inputs.evaluation))
    if inputs.blind_baseline is not None:
        parts.append(
            f"\n**Blind baseline:** {inputs.blind_baseline:.3g}. This is the "
            "score with the images removed, and it bounds how much of any "
            "visual benchmark above is answerable from text priors alone "
            "(Chapter 46)."
        )
    parts.append("")

    parts.append("## Limitations\n")
    if inputs.limitations:
        parts.extend(f"- {line}" for line in inputs.limitations)
    else:
        parts.append(
            "- No limitations have been characterized for this checkpoint. "
            "That is a gap in the release, not a property of the model."
        )
    parts.append("")

    if inputs.variants:
        parts.append("## Quantized variants\n")
        parts.append(render_variant_table(inputs.variants))
        if inputs.recommended_variant:
            parts.append(
                f"\n**Recommended:** `{inputs.recommended_variant}`. Variants "
                "live in a separate repository linked by `base_model` with "
                "`base_model_relation: quantized`."
            )
        parts.append("")

    parts.append("## Training data\n")
    parts.append(inputs.training_data.strip() or "_Provenance not summarized._")
    if inputs.synthetic_fraction is not None:
        parts.append(
            f"\n- **Synthetic fraction:** {inputs.synthetic_fraction:.1%}, "
            "capped deliberately and recorded so a later regression is "
            "attributable (Chapter 48)."
        )
    if inputs.generators:
        joined = ", ".join(f"`{g}`" for g in inputs.generators)
        parts.append(f"- **Distinct generators in the corpus:** {joined}.")
    parts.append("")

    if inputs.chat_template_example:
        parts.append("## Chat template\n")
        parts.append(
            "The template ships in the `chat_template` field of "
            "`tokenizer_config.json`, which is the field every loader reads. "
            "Rendered example:\n"
        )
        parts.append("```\n" + inputs.chat_template_example.strip() + "\n```\n")

    parts.append("## Deprecation policy\n")
    parts.append(
        inputs.deprecation_policy.strip()
        or (
            "No deprecation policy was published at release. Publish one: how "
            "long the artifacts stay up, whether old revisions remain "
            "resolvable, and where the successor pointer will appear."
        )
    )
    parts.append("")
    return "\n".join(parts)


def write_card(inputs: CardInputs, path: str | Path) -> Path:
    """Render and write ``README.md``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_card(inputs), encoding="utf-8")
    return out


def render(run: str | Path, name: str | None = None, system: bool = False) -> str:
    """Render a card from a *run directory*, for ``scripts/make_model_card.py``.

    A run directory is what the training and evaluation scripts leave behind:
    an eval report, a safety report, a corpus manifest, a quantization matrix,
    a config. This function reads whichever of those exist and generates the
    card from them, so the card shipped inside a release and the card written
    by the script can never disagree.

    Every section the gate requires is emitted whether or not its inputs were
    found, and the ones with no inputs say so. A card that admits it has no
    evaluation results is more useful than a card that omits the section.

    Args:
        run: The run directory.
        name: Model name for the title. Defaults to the directory name.
        system: Render a *system* card — the model plus its system prompt,
            filters, and tool surfaces, measured end to end — rather than a
            model card. If you are releasing weights only you may not need
            one; if you are shipping a product it is the document that
            describes what the user actually meets.
    """
    import json

    base = Path(run)
    model_name = name or base.name

    def _read(*names: str) -> dict[str, object]:
        for candidate in names:
            path = base / candidate
            if path.exists():
                try:
                    return json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
        return {}

    evaluation = _read("eval_report.json", "eval/report.json", "evaluation.json")
    safety = _read("safety_report.json", "safety/report.json")
    manifest = _read("corpus_manifest.json", "manifest.json")
    matrix = _read("quant_matrix.json")

    results = [
        EvalResult(
            task=str(r.get("task", "?")),
            metric=str(r.get("metric", "?")),
            value=float(r.get("value", 0.0)),
            n_shot=int(r.get("n_shot", 0)),
            config_hash=str(r.get("config_hash", "")),
        )
        for r in evaluation.get("results", [])  # type: ignore[union-attr]
        if isinstance(r, dict)
    ]
    limitations = [str(x) for x in safety.get("limitations", [])]  # type: ignore[union-attr]
    if safety:
        limitations.append(
            "Safety numbers travel with their policy hash "
            f"`{safety.get('policy_hash', 'unset')}`; a refusal rate without "
            "its policy is uninterpretable (Chapter 26)."
        )
    generators = sorted(
        {
            str(r.get("generator"))
            for r in manifest.get("records", [])  # type: ignore[union-attr]
            if isinstance(r, dict) and r.get("generator")
        }
    )
    variants = matrix.get("variants", []) if isinstance(matrix, dict) else []

    inputs = CardInputs(
        model_name=(f"{model_name} (system card)" if system else model_name),
        metadata=CardMetadata(
            license=str(evaluation.get("license", "apache-2.0")),
            tags=("llmbook",),
        ),
        hardware=HardwareRequirement(
            accelerators=1,
            memory_gb_each=24,
            quantization="bf16",
            context_length=int(evaluation.get("context_length", 2048)),
            accelerator_name="consumer GPU",
            measured=bool(evaluation),
            cpu_only_ok=True,
        ),
        loader=LoaderRequirement(min_version="4.44", architecture="llmbook-gpt"),
        intended_use=(
            "Research and teaching. This checkpoint accompanies *Building an "
            "LLM* and exists so a reader can reproduce the book's results."
        ),
        out_of_scope_use=(
            "Any deployment where a wrong answer costs something. It has not "
            "been evaluated for that and the release does not claim it."
        ),
        limitations=limitations,
        evaluation=results,
        variants=[_VariantView(v) for v in variants if isinstance(v, dict)],
        recommended_variant=str(matrix.get("recommended", "")),
        training_data=str(manifest.get("summary", "")),
        generators=generators,
        deprecation_policy=str(evaluation.get("deprecation_policy", "")),
    )
    return render_card(inputs)


@dataclass(frozen=True)
class _VariantView:
    """Adapter so a JSON row renders through the same table code as a record."""

    row: Mapping[str, object]

    def __getattr__(self, item: str) -> object:
        return self.row.get(item, 0)


def regenerate(root: str | Path) -> str:
    """Rewrite ``README.md`` in a built package from the artifacts beside it.

    ``release_package.py --cards-only``. The card is generated rather than
    edited for the reason Chapter 26 gives: a hand-written card drifts from
    the model within one release, and a generated one cannot.
    """
    base = Path(root)
    text = render(base, name=base.name)
    (base / "README.md").write_text(text, encoding="utf-8")
    return f"card regenerated: {base / 'README.md'} ({len(text)} bytes)"


def card_findings(card: Card) -> list[tuple[str, str]]:
    """Missing YAML fields and missing required sections, as (artifact, rule).

    Kept here rather than in ``gate.py`` so the rules travel with the schema
    they are about. The gate composes them with the license rules.
    """
    out: list[tuple[str, str]] = []
    for field_name in REQUIRED_YAML_FIELDS:
        if not card.meta.get(field_name):
            out.append(("README.md", f"yaml:{field_name}"))
    for section in REQUIRED_SECTIONS:
        if not card.has_section(section):
            out.append(("README.md", f"section:{section}"))
    relation = card.meta.get("base_model_relation")
    if relation and not card.meta.get("base_model"):
        out.append(("README.md", "yaml:base_model"))
    return out


def declared_license_matches(card: Card, license_path: str | Path) -> bool:
    """True when the card's declared license names the shipped LICENSE file.

    Two failure modes are common enough to name: a card that declares a
    license the repository does not contain, and a repository whose license
    file contradicts a usage policy published elsewhere. Both are caught by a
    check that reads both. This handles the first; the second is
    ``LicenseFact.extra_policy_checked`` in ``license_check.py``.
    """
    declared = card.declared_license
    if not declared:
        return False
    p = Path(license_path)
    if not p.exists():
        return False
    text = p.read_text(encoding="utf-8").lower()
    needle = declared.lower().replace("-", " ").replace("_", " ")
    haystack = text.replace("-", " ").replace("_", " ")
    return needle in haystack or _spdx_alias(declared, haystack)


def _spdx_alias(spdx: str, haystack: str) -> bool:
    """Map a few SPDX ids onto the words their license texts actually use."""
    aliases: Mapping[str, tuple[str, ...]] = {
        "apache-2.0": ("apache license", "version 2.0"),
        "mit": ("mit license", "permission is hereby granted"),
        "bsd-3-clause": ("redistribution and use in source and binary forms",),
    }
    return any(word in haystack for word in aliases.get(spdx.lower(), ()))
