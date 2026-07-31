"""Provenance as a property of the record type, not a pipeline stage.

Chapter 48 (Synthetic Data).

This is the chapter's central engineering argument, and it is a design
decision rather than a discipline: **there is no code path that produces an
``Example`` without a ``SynthRecord``, which means there is no code path that
produces an unattributable token.** That constraint is worth more than any
filter downstream of it.

The reason it has to be a constructor argument rather than a stage is that a
synthetic example carries no forensic trace of its origin at all. A web
document has a URL. A generated one has nothing. Written at generation time or
never.

The minimum record is six fields, and any one of them missing makes the corpus
a liability. Two of them are the ones people skip and the two that decide
outcomes:

* ``generator_version`` — a provider can silently roll a checkpoint under a
  stable name, and without the version you cannot answer which model produced
  a given example.
* ``generated_at`` — licences change, and the terms that apply are the ones in
  force *when you generated*. Without the date you cannot establish which
  terms those were.

``seed_source`` carries the transitive problem. Rephrased data inherits the
licence of what it rephrased: a summary of a copyrighted document is derived
from that document, and the fact that a model wrote the summary does not
change the chain.

And the constraint that catches people is contractual rather than technical.
**The licence of the model that generated your data propagates to what you may
do with the model you train on it.** A team that generates a million
instruction pairs from a restricted teacher, trains on them, and then decides
to open-weight the result has a problem that no amount of subsequent
engineering fixes, because the data is already in the weights and cannot be
removed. So the check runs in CI, against the manifest, before generation —
``check_manifest_licences`` — and rejecting a corpus at generation time costs
an afternoon while discovering the problem at release costs the release.

> This is not legal advice, and licence terms move. Read the actual licence
> file on the actual checkpoint you generated from, on the date you generated,
> and keep a copy of the text rather than a link.

Sources:
    Ai2, "OLMo 3" and Dolma 3 — allenai.org/blog/olmo3. The fully open
    data-and-code standard against which any synthetic-corpus provenance claim
    should be judged.
    Hugging Face, Model Release Checklist —
    huggingface.co/docs/hub/model-release-checklist. Where this record is
    consumed, in Chapter 51.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

METHODS = ("self_instruct", "evolve", "reject", "rephrase")


class ProvenanceError(ValueError):
    """A record was constructed without something that cannot be recovered."""


class RestrictedGenerator(ProvenanceError, RuntimeError):
    """The manifest names a generator whose outputs may not be trained on.

    Inherits from both deliberately. This was a plain RuntimeError, which
    made it a *sibling* of ProvenanceError rather than a kind of it -- so a
    caller writing the obvious ``except ProvenanceError`` around a provenance
    API silently missed the licence violation, which is the most
    consequential failure in this module. Keeping RuntimeError in the bases
    preserves any existing ``except RuntimeError`` handler.
    """


def utcnow_iso() -> str:
    """Today, as an ISO-8601 date. The licence-as-of field."""
    return dt.datetime.now(dt.UTC).date().isoformat()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SynthRecord:
    """Written once, at generation. Never reconstructible later."""

    generator: str  # model identifier, exact
    generator_version: str  # checkpoint or API version string
    generated_at: str  # ISO-8601 date, for license-as-of
    method: str  # self_instruct | evolve | reject | rephrase
    prompt_hash: str  # sha256 of the exact generation prompt
    seed_source: str | None  # provenance of the seed, if any

    # -- fields beyond the printed six, all optional -----------------------
    licence_checked_on: str = ""
    licence_spdx: str = ""
    temperature: float = 0.0
    round_index: int = 0

    def __post_init__(self) -> None:
        # Every one of these is a field somebody has shipped empty, and every
        # one of them is unrecoverable afterwards. Failing at construction is
        # the whole design: an example that cannot be attributed cannot exist.
        for name in ("generator", "generator_version", "generated_at", "prompt_hash"):
            if not getattr(self, name):
                raise ProvenanceError(
                    f"{name} is required and cannot be reconstructed later. "
                    "A record written as an afterthought with the fields that "
                    "seemed interesting is the corpus you cannot publish."
                )
        if self.method not in METHODS:
            raise ProvenanceError(f"method must be one of {METHODS}, got {self.method!r}")
        try:
            dt.date.fromisoformat(self.generated_at)
        except ValueError as exc:
            raise ProvenanceError(
                f"generated_at must be an ISO-8601 date, got "
                f"{self.generated_at!r}. Licences change, and the terms that "
                "apply are the ones in force when you generated."
            ) from exc

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Example:
    """One synthetic example. It cannot be constructed without provenance.

    ``provenance`` has no default. That is the entire mechanism, and it is one
    line: a keyword with a default is a keyword somebody omits.
    """

    text: str
    provenance: SynthRecord
    verified: bool = False
    score: float = 0.0
    instruction: str = ""
    response: str = ""
    cluster: int = -1

    @property
    def generator(self) -> str:
        return self.provenance.generator

    def with_verification(self, verified: bool, score: float = 0.0) -> Example:
        from dataclasses import replace

        return replace(self, verified=verified, score=score)


@dataclass(frozen=True)
class Seed:
    """A seed instruction or document, and where it came from.

    ``uri`` becomes ``SynthRecord.seed_source``, which is what carries the
    transitive licence problem forward. A seed with no URI produces a record
    with ``seed_source=None``, which is honest and is also a finding.
    """

    text: str
    uri: str | None = None
    licence_spdx: str = ""
    tags: tuple[str, ...] = ()


@dataclass
class Manifest:
    """The corpus manifest: every record, and the distinct generators in it.

    This is what the licence check reads, what the model card summarizes, and
    what the release gate refuses to publish without. It is written
    incrementally rather than at the end, because a pipeline that crashes at
    round four should still leave an auditable record of rounds one to three.
    """

    records: list[SynthRecord] = field(default_factory=list)
    n_examples: int = 0
    synthetic_fraction: float | None = None

    def add(self, examples: Iterable[Example]) -> int:
        added = 0
        for example in examples:
            self.records.append(example.provenance)
            self.n_examples += 1
            added += 1
        return added

    def generators(self) -> list[str]:
        """The distinct ``generator`` values. What CI checks against a list."""
        return sorted({r.generator for r in self.records})

    def missing_fields(self) -> list[str]:
        """Records with a null version or date. Should always be empty.

        Chapter 48's debugging checklist item six. It is empty by
        construction here, and the check exists anyway because a manifest can
        be assembled from JSON written by another tool.
        """
        out: list[str] = []
        for i, record in enumerate(self.records):
            if not record.generator_version:
                out.append(f"record {i}: no generator_version")
            if not record.generated_at:
                out.append(f"record {i}: no generated_at")
        return out

    def summary(self) -> str:
        by_method: dict[str, int] = {}
        for record in self.records:
            by_method[record.method] = by_method.get(record.method, 0) + 1
        lines = [
            f"{self.n_examples} example(s) from "
            f"{len(self.generators())} generator(s): "
            f"{', '.join(self.generators()) or 'none'}"
        ]
        lines.extend(
            f"  {method:<14} {count:>7}" for method, count in sorted(by_method.items())
        )
        if self.synthetic_fraction is not None:
            lines.append(f"  synthetic fraction: {self.synthetic_fraction:.1%}")
        return "\n".join(lines)

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "n_examples": self.n_examples,
                    "synthetic_fraction": self.synthetic_fraction,
                    "generators": self.generators(),
                    "records": [r.as_dict() for r in self.records],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return out

    @classmethod
    def read(cls, path: str | Path) -> Manifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = raw.get("records", raw if isinstance(raw, list) else [])
        manifest = cls(
            records=[SynthRecord(**row) for row in rows],
            n_examples=int(raw.get("n_examples", len(rows))),
            synthetic_fraction=raw.get("synthetic_fraction"),
        )
        return manifest


def check_manifest_licences(
    manifest: Manifest | str | Path,
    restricted: Sequence[str],
) -> list[str]:
    """Fail the build on a restricted generator. Returns findings.

    Wire this into CI, exactly as Chapter 50 recommends for base models: a job
    that reads every distinct ``generator`` value in the corpus manifest and
    fails the build if any of them appears on a restricted list. Run it
    *before generating*, not before releasing.

    Matching is case-insensitive and matches on prefix, because a restricted
    entry of ``vendor-model`` should catch ``vendor-model-2026-07`` — a
    version suffix is not a different model for this purpose.
    """
    loaded = (
        manifest
        if isinstance(manifest, Manifest)
        else Manifest.read(manifest)
    )
    blocked = [r.lower() for r in restricted]
    findings: list[str] = []
    for generator in loaded.generators():
        lowered = generator.lower()
        for entry in blocked:
            if lowered == entry or lowered.startswith(entry):
                findings.append(
                    f"generator {generator!r} is on the restricted list "
                    f"(matched {entry!r}). Its licence restricts using its "
                    "outputs to train another model, and that restriction "
                    "propagates into any weights trained on this corpus."
                )
                break
    findings.extend(loaded.missing_fields())
    return findings


def enforce_manifest_licences(
    manifest: Manifest | str | Path, restricted: Sequence[str]
) -> None:
    """``check_manifest_licences``, but it raises. What the CI job calls."""
    findings = check_manifest_licences(manifest, restricted)
    if findings:
        raise RestrictedGenerator(
            "corpus manifest blocked:\n  " + "\n  ".join(findings)
        )


@dataclass
class Generator:
    """The interface a synthesis method calls, plus its identity.

    ``name`` and ``version`` are required and go straight into every record.
    A generator that cannot say which version it is cannot produce a
    publishable corpus, so this refuses to be built without one.
    """

    name: str
    version: str
    complete: object  # callable(prompt, n) -> list[str]
    temperature: float = 0.9
    licence_spdx: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.version:
            raise ProvenanceError(
                "a generator needs a name and an exact version. A provider "
                "can roll a checkpoint under a stable name, and without the "
                "version you cannot answer which model produced an example."
            )

    def __call__(self, prompt: str, n: int = 1) -> list[str]:
        return [str(x) for x in self.complete(prompt, n)]  # type: ignore[operator]


def make_record(
    gen: Generator,
    method: str,
    prompt: str,
    seed: Seed | None = None,
    *,
    round_index: int = 0,
) -> SynthRecord:
    """Build the record for one generation call. Called before generating."""
    return SynthRecord(
        generator=gen.name,
        generator_version=gen.version,
        generated_at=utcnow_iso(),
        method=method,
        prompt_hash=sha256(prompt),
        seed_source=seed.uri if seed is not None else None,
        licence_spdx=gen.licence_spdx,
        temperature=gen.temperature,
        round_index=round_index,
    )


@runtime_checkable
class Method(Protocol):
    """One generation pattern. All four share this shape.

    ``render`` turns a seed into the exact prompt that will be hashed into the
    record, which is why it is part of the interface rather than an internal
    detail: the hash has to be of the string that was actually sent.
    """

    name: str
    k: int

    def render(self, seed: Seed) -> str:
        ...


@runtime_checkable
class Verifier(Protocol):
    """Something outside the model that decides whether an output is correct."""

    def __call__(self, output: str) -> bool:
        ...


def generate(
    seed: Seed, method: Method, gen: Generator, verify: Verifier | None
) -> list[Example]:
    """Every returned example carries its provenance by construction."""
    rec = SynthRecord(
        generator=gen.name,
        generator_version=gen.version,
        generated_at=utcnow_iso(),
        method=method.name,
        prompt_hash=sha256(method.render(seed)),
        seed_source=seed.uri,
    )
    raw = gen.complete(method.render(seed), n=method.k)
    kept = raw if verify is None else [y for y in raw if verify(y)]
    return [Example(text=y, provenance=rec) for y in kept]


def attribution_report(examples: Sequence[Example]) -> Mapping[str, object]:
    """Every token attributable to a named model version on a named date.

    The claim the pipeline makes, restated as a check on its output. It should
    be trivially true, and running it is how you find out that somebody added
    a code path that constructs examples another way.
    """
    generators = sorted({e.provenance.generator for e in examples})
    dates = sorted({e.provenance.generated_at for e in examples})
    unattributed = [
        i for i, e in enumerate(examples) if not e.provenance.generator_version
    ]
    return {
        "n_examples": len(examples),
        "generators": generators,
        "dates": dates,
        "unattributed": unattributed,
        "fully_attributed": not unattributed,
    }
