"""The license gate: bookkeeping over models, datasets, and dependencies.

Chapter 50 (Open vs Closed: The Release Decision).

The opening ticket in that chapter sat for six weeks because the check lived
in a legal queue. The fix is not a better queue; it is to move the mechanical
part of the question into the same place every other mechanical constraint
lives, which is the build.

**This module does not interpret licenses.** It checks bookkeeping and fails
closed. Which artifact, which revision, which terms, read on what date, by
whom. A checker that fails closed on missing bookkeeping catches the
overwhelming majority of real problems without ever attempting to interpret a
clause, and the clauses that need interpretation are then few enough that a
person can read them.

Three collectors write into one record type — the dependency resolver for
packages, Chapter 5's source manifest for datasets, and a small fetcher for
the base model — which is what lets one policy cover code, data, and weights.

**This is not legal advice.** Licenses are jurisdictional, the regulatory
picture is actively changing, and the only durable instruction in the whole
chapter is: read the actual license file on the actual checkpoint, on the day
you use it, and keep a copy of what it said.

Two properties of the record carry most of the value. ``text_sha256`` is a
hash of the copy you read, inherited from Chapter 5's manifest, and it is what
turns a claim into evidence when terms change. ``identifier`` is repository
plus revision, never a family name, because one family has at various points
shipped under four distinct license types and the sentence "Qwen is Apache
2.0" is therefore not true or false, it is malformed.

Sources:
    Open Source Initiative, "The Open Source AI Definition, version 1.0" —
    opensource.org/ai (October 2024).
    European Union, "Regulation (EU) 2024/1689 (AI Act)" — eur-lex.europa.eu
    (interpretation actively evolving).
    Meta, "Llama 4 Community License Agreement" — llama.com.
    Google, "Gemma Terms of Use" and "Gemma Prohibited Use Policy" —
    ai.google.dev/gemma/terms.
    Hugging Face, "Licenses on the Hub" —
    huggingface.co/docs/hub/repositories-licenses.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

POLICY_PATH = "configs/release/license_policy.yaml"
DEFAULT_MAX_AGE_DAYS = 180


@dataclass(frozen=True, slots=True)
class LicenseFact:
    """One license, as read from one artifact, on one date."""

    artifact: str  # "base_model" | "dataset:.." | "dep:.."
    identifier: str  # repo id + revision, or pkg==version
    spdx: str | None  # "MIT"; None when the terms are custom
    license_uri: str
    text_sha256: str  # hash of the text you actually read
    read_on: str  # ISO-8601 date
    use_restrictions: bool  # limits on fields of use
    outputs_restricted: bool  # limits on training from outputs

    # -- fields beyond the printed core -----------------------------------
    extra_policy_uri: str | None = None  # a separate prohibited-use policy
    extra_policy_checked: bool = False
    reviewer: str = ""

    def __post_init__(self) -> None:
        if not self.identifier:
            raise ValueError(f"{self.artifact}: an identifier is not optional")
        _parse_date(self.read_on, field_name=f"{self.artifact}.read_on")


@dataclass(frozen=True)
class Finding:
    """One rule, one artifact. A gate is a list of these being empty."""

    artifact: str
    rule: str
    detail: str = ""

    def __str__(self) -> str:
        base = f"{self.artifact}: {self.rule}"
        return f"{base} ({self.detail})" if self.detail else base


@dataclass
class Policy:
    """What this release is allowed to consume and intends to claim.

    ``claims_oss_exemption`` and ``trains_on_outputs`` are declarations about
    intent, not facts about artifacts, and they are what turn a bookkeeping
    checker into a gate: the checker cannot decide whether an exemption
    applies, but it can refuse to let the question go unasked.
    """

    allowed_spdx: tuple[str, ...] = ("MIT", "Apache-2.0", "BSD-3-Clause")
    allow_custom: bool = False
    claims_oss_exemption: bool = False
    trains_on_outputs: bool = False
    max_age_days: int = DEFAULT_MAX_AGE_DAYS
    require_extra_policy_check: bool = True
    restricted_generators: tuple[str, ...] = ()
    today: str | None = None  # override for deterministic tests

    # -- fields the shipped policy file carries beyond the printed core ----
    denied_spdx: tuple[str, ...] = ()
    obligations: Mapping[str, str] = field(default_factory=dict)
    release_license: str = ""
    require_license_file: bool = True
    require_card_matches_file: bool = True
    decision_memo: str = "docs/release-decision-memo.md"

    @classmethod
    def from_yaml(cls, path: str | Path = POLICY_PATH) -> Policy:
        """Load the policy file. A missing file is an error, not a default.

        A gate that silently falls back to a permissive default when its
        policy is missing is not a gate. Fail closed here too.

        Two spellings are accepted, because the shipped
        ``configs/release/license_policy.yaml`` states the policy as
        ``allow`` / ``allow_with_obligation`` / ``deny`` lists — which is the
        right shape for a human to edit — while the printed ``check`` reads
        ``allowed_spdx`` and ``allow_custom``. One loader, two spellings, and
        the mapping is stated here rather than duplicated in two files:

        * ``allow`` and ``allow_with_obligation`` keys both become allowed
          SPDX identifiers, because an obligation is a thing you must record,
          not a thing that blocks the build.
        * ``deny`` becomes ``denied_spdx``. Its ``unknown`` and ``null``
          entries are what ``allow_custom: false`` means, so
          ``gate.fail_on_unknown`` maps onto ``allow_custom``.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"license policy not found at {p}. The gate fails closed: "
                "without a policy there is nothing to check against."
            )
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        gate = raw.get("gate", {}) or {}
        obligations = dict(raw.get("allow_with_obligation", {}) or {})
        allowed = list(raw.get("allowed_spdx") or raw.get("allow") or ())
        allowed.extend(k for k in obligations if k not in allowed)
        denied = [
            str(d)
            for d in (raw.get("denied_spdx") or raw.get("deny") or ())
            if d is not None and str(d).lower() not in ("unknown", "null", "none")
        ]
        fail_on_unknown = gate.get("fail_on_unknown", not raw.get("allow_custom", False))
        return cls(
            allowed_spdx=tuple(allowed),
            allow_custom=not bool(fail_on_unknown),
            claims_oss_exemption=bool(raw.get("claims_oss_exemption", False)),
            trains_on_outputs=bool(raw.get("trains_on_outputs", False)),
            max_age_days=int(raw.get("max_age_days", DEFAULT_MAX_AGE_DAYS)),
            require_extra_policy_check=bool(
                raw.get("require_extra_policy_check", True)
            ),
            restricted_generators=tuple(raw.get("restricted_generators", ()) or ()),
            denied_spdx=tuple(denied),
            obligations=obligations,
            release_license=str(raw.get("release_license", "") or ""),
            require_license_file=bool(gate.get("require_license_file", True)),
            require_card_matches_file=bool(gate.get("require_card_matches_file", True)),
            decision_memo=str(
                gate.get("decision_memo", "docs/release-decision-memo.md")
            ),
        )


def check(facts: list[LicenseFact], p: Policy) -> list[Finding]:
    """Fail closed: unread or unrecognized terms are findings."""
    out: list[Finding] = []
    for f in facts:
        if f.spdx is None and not p.allow_custom:
            out.append(Finding(f.artifact, "custom-terms"))
        elif f.spdx is not None and f.spdx not in p.allowed_spdx:
            out.append(Finding(f.artifact, f"spdx:{f.spdx}"))
        if f.use_restrictions and p.claims_oss_exemption:
            out.append(Finding(f.artifact, "restricted-use"))
        if f.outputs_restricted and p.trains_on_outputs:
            out.append(Finding(f.artifact, "output-use"))
        if _older_than(f.read_on, p.max_age_days, today=p.today):
            out.append(Finding(f.artifact, "stale-read"))
        # Beyond the printed five: a permissive SPDX identifier plus a
        # separate prohibited-use policy is not permissive. A checker that
        # reads the SPDX field and stops has read half the terms, so an
        # unchecked extra policy is treated as unread rather than as absent.
        if (
            p.require_extra_policy_check
            and f.extra_policy_uri
            and not f.extra_policy_checked
        ):
            out.append(
                Finding(f.artifact, "extra-policy-unread", f.extra_policy_uri)
            )
        if not f.text_sha256:
            out.append(Finding(f.artifact, "no-license-text"))
    return out


def _older_than(read_on: str, max_age_days: int, *, today: str | None = None) -> bool:
    """True when a license fact is outside the policy's staleness window.

    This is the rule people remove and then regret. A license fact read
    fourteen months ago is not a fact about today, and a family that flipped
    terms in April 2026 is the reason. Both directions of drift are real: a
    cached "custom-licensed" verdict now blocks a permissively licensed model,
    and a cached permissive verdict permits something it should not.
    """
    read = _parse_date(read_on, field_name="read_on")
    now = _parse_date(today, field_name="today") if today else dt.date.today()
    return (now - read).days > max_age_days


def _parse_date(value: str, *, field_name: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be an ISO-8601 date such as 2026-07-31, "
            f"got {value!r}. A record that stores a conclusion without a date "
            "is a memory, not evidence."
        ) from exc


# ---------------------------------------------------------------------------
# Collectors: three sources, one record type
# ---------------------------------------------------------------------------


def collect_base_model_fact(
    repo_id: str,
    revision: str,
    license_path: str | Path,
    *,
    spdx: str | None,
    read_on: str,
    license_uri: str = "",
    use_restrictions: bool = False,
    outputs_restricted: bool = False,
    extra_policy_uri: str | None = None,
    extra_policy_checked: bool = False,
    reviewer: str = "",
) -> LicenseFact:
    """Hash the license text you actually read at a *pinned* revision.

    ``repo_id`` plus ``revision``, never a family name. A floating pointer
    means the license you checked is not the license you will ship against.
    """
    if not revision or revision in ("main", "master", "HEAD"):
        raise ValueError(
            f"pin a revision for {repo_id}; {revision!r} is a moving pointer "
            "and the terms behind it can change between check and release"
        )
    text = Path(license_path).read_text(encoding="utf-8")
    return LicenseFact(
        artifact="base_model",
        identifier=f"{repo_id}@{revision}",
        spdx=spdx,
        license_uri=license_uri or f"{repo_id}/blob/{revision}/LICENSE",
        text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        read_on=read_on,
        use_restrictions=use_restrictions,
        outputs_restricted=outputs_restricted,
        extra_policy_uri=extra_policy_uri,
        extra_policy_checked=extra_policy_checked,
        reviewer=reviewer,
    )


def collect_dataset_facts(manifest_path: str | Path) -> list[LicenseFact]:
    """Read Chapter 5's source manifest and emit one fact per source.

    The manifest already carries ``license_text_sha256`` for exactly this
    purpose, which is why this collector is a projection rather than a fetch.
    """
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    sources = raw.get("sources", raw if isinstance(raw, list) else [])
    return [
        LicenseFact(
            artifact=f"dataset:{s['name']}",
            identifier=s.get("uri", s["name"]),
            spdx=s.get("spdx"),
            license_uri=s.get("license_uri", ""),
            text_sha256=s.get("license_text_sha256", ""),
            read_on=s.get("license_read_on", s.get("collected_on", "")),
            use_restrictions=bool(s.get("use_restrictions", False)),
            outputs_restricted=bool(s.get("outputs_restricted", False)),
            reviewer=s.get("reviewer", ""),
        )
        for s in sources
    ]


def collect_dependency_facts(
    resolved: Mapping[str, Mapping[str, str]],
    *,
    read_on: str,
) -> list[LicenseFact]:
    """Turn a resolved dependency set into facts.

    ``resolved`` maps ``package -> {"version": .., "spdx": .., "text": ..}``,
    which is the shape every dependency scanner already produces. Packages
    with no declared SPDX identifier come through with ``spdx=None`` and are
    caught by the fail-closed branch rather than by a special case here.
    """
    out: list[LicenseFact] = []
    for name in sorted(resolved):
        meta = resolved[name]
        text = meta.get("text", "")
        out.append(
            LicenseFact(
                artifact=f"dep:{name}",
                identifier=f"{name}=={meta.get('version', '?')}",
                spdx=meta.get("spdx") or None,
                license_uri=meta.get("license_uri", ""),
                text_sha256=(
                    hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""
                ),
                read_on=meta.get("read_on", read_on),
                use_restrictions=bool(meta.get("use_restrictions", False)),
                outputs_restricted=bool(meta.get("outputs_restricted", False)),
            )
        )
    return out


def check_denied(facts: Sequence[LicenseFact], p: Policy) -> list[Finding]:
    """Explicit deny list, reported by name rather than as "not allowed".

    The printed ``check`` already blocks anything outside ``allowed_spdx``, so
    this adds no coverage — it adds a *diagnosis*. "CC-BY-NC-4.0 is denied:
    non-commercial, the release cannot promise it" is a finding somebody can
    act on; "spdx:CC-BY-NC-4.0" is a finding somebody has to go look up.
    """
    denied = {d.lower() for d in p.denied_spdx}
    return [
        Finding(f.artifact, f"denied-spdx:{f.spdx}", f.identifier)
        for f in facts
        if f.spdx and f.spdx.lower() in denied
    ]


def check_obligations(facts: Sequence[LicenseFact], p: Policy) -> list[Finding]:
    """Licences that are permitted but attach something you must carry forward.

    Share-alike on derived text, a viral term for linked code, a use
    restriction that propagates to downstream users. The gate does not block
    these; it requires that the obligation was recorded, because an obligation
    nobody wrote down is one nobody will honour.
    """
    out: list[Finding] = []
    for f in facts:
        if not f.spdx:
            continue
        obligation = p.obligations.get(f.spdx)
        if obligation and not f.reviewer:
            out.append(
                Finding(f.artifact, f"obligation-unrecorded:{f.spdx}", obligation)
            )
    return out


def check_generators(generators: Iterable[str], p: Policy) -> list[Finding]:
    """Fail the build when a corpus was generated by a restricted teacher.

    Chapter 48's rule, enforced here because it is the same gate: the license
    of the model that generated your data propagates to what you may do with
    the model you train on it. A team that generates a million instruction
    pairs from a restricted teacher, trains on them, and then decides to
    open-weight the result has a problem no subsequent engineering fixes,
    because the data is already in the weights.
    """
    restricted = {g.lower() for g in p.restricted_generators}
    return [
        Finding("synthetic-data", "restricted-generator", g)
        for g in sorted({str(x) for x in generators})
        if g.lower() in restricted
    ]


@dataclass
class LicenseReport:
    """Facts plus findings, written next to the release so it is auditable."""

    facts: list[LicenseFact] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return bool(self.findings)

    def render(self) -> str:
        lines = [f"license facts: {len(self.facts)}"]
        for f in self.facts:
            lines.append(
                f"  {f.artifact:<28} {f.identifier:<40} "
                f"{f.spdx or 'CUSTOM':<14} read {f.read_on}"
            )
        if not self.findings:
            lines.append("findings: none")
            return "\n".join(lines)
        lines.append(f"findings: {len(self.findings)}")
        lines.extend(f"  {f}" for f in self.findings)
        return "\n".join(lines)

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "facts": [asdict(f) for f in self.facts],
                    "findings": [asdict(f) for f in self.findings],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return out


def run_license_check(
    facts: Sequence[LicenseFact],
    policy: Policy,
    *,
    generators: Iterable[str] = (),
) -> LicenseReport:
    """One command: every input's terms, read when, conflicting with what."""
    findings = check(list(facts), policy)
    findings.extend(check_denied(facts, policy))
    findings.extend(check_obligations(facts, policy))
    findings.extend(check_generators(generators, policy))
    return LicenseReport(facts=list(facts), findings=findings)


def compute_6nd(n_params: float, n_tokens: float) -> float:
    """Training compute, ``6ND``, for the threshold question.

    Chapter 50 asks you to run this once so the number stops being abstract.
    Obligations for general-purpose models attach above a training-compute
    threshold commonly cited at 1e25 FLOPs; the book's ``small`` model lands
    about seven million times below it. If you cannot state this number, you
    cannot answer a threshold question about your own checkpoint.
    """
    return 6.0 * n_params * n_tokens
