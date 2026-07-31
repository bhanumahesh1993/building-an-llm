"""Synthetic data (Chapter 48).

Four generation patterns behind one ``Method`` interface, a filter whose
instruments have no web analogue, and a provenance record that is a property
of the example type rather than a pipeline stage — which is the chapter's
central argument, and the reason there is no code path here that produces an
unattributable token.

Synthetic data adds coverage, not knowledge. Anything that looks like added
knowledge is distillation from a stronger model, with the licensing exposure
that implies, and that exposure is checked in CI against the corpus manifest
before generation rather than before release.
"""

from llmbook.data.synth.evolve import (
    OPERATORS,
    Evolve,
    artificiality_signals,
    evolve_rounds,
)
from llmbook.data.synth.filter import (
    DEFAULT_CLUSTER_CAP,
    DEFAULT_COSINE_THRESHOLD,
    DEFAULT_MINHASH_THRESHOLD,
    DiversityBudget,
    FilterReport,
    ProbeSet,
    cap_per_cluster,
    embed_dedup,
    filter_round,
    minhash_dedup,
)
from llmbook.data.synth.provenance import (
    METHODS,
    Example,
    Generator,
    Manifest,
    Method,
    ProvenanceError,
    RestrictedGenerator,
    Seed,
    SynthRecord,
    Verifier,
    attribution_report,
    check_manifest_licences,
    enforce_manifest_licences,
    generate,
    make_record,
    sha256,
    utcnow_iso,
)
from llmbook.data.synth.reject import (
    DEFAULT_K,
    DEFAULT_STOP_PASS_RATE,
    Policy,
    Reject,
    RoundStats,
    YieldTracker,
    distinct_ngrams,
    exact_match_verifier,
    reject_sample,
    run_rounds,
)
from llmbook.data.synth.rephrase import (
    REGISTERS,
    Rephrase,
    RephrasePipeline,
    bounded_by_source,
)
from llmbook.data.synth.selfinstruct import (
    SEED_INSTRUCTIONS,
    SelfInstruct,
    default_seeds,
    seed_diversity,
)

__all__ = [
    "DEFAULT_CLUSTER_CAP",
    "DEFAULT_COSINE_THRESHOLD",
    "DEFAULT_K",
    "DEFAULT_MINHASH_THRESHOLD",
    "DEFAULT_STOP_PASS_RATE",
    "METHODS",
    "OPERATORS",
    "REGISTERS",
    "SEED_INSTRUCTIONS",
    "DiversityBudget",
    "Evolve",
    "Example",
    "FilterReport",
    "Generator",
    "Manifest",
    "Method",
    "Policy",
    "ProbeSet",
    "ProvenanceError",
    "Reject",
    "Rephrase",
    "RephrasePipeline",
    "RestrictedGenerator",
    "RoundStats",
    "Seed",
    "SelfInstruct",
    "SynthRecord",
    "Verifier",
    "YieldTracker",
    "artificiality_signals",
    "attribution_report",
    "bounded_by_source",
    "cap_per_cluster",
    "check_manifest_licences",
    "default_seeds",
    "distinct_ngrams",
    "embed_dedup",
    "enforce_manifest_licences",
    "evolve_rounds",
    "exact_match_verifier",
    "filter_round",
    "generate",
    "make_record",
    "minhash_dedup",
    "reject_sample",
    "run_rounds",
    "seed_diversity",
    "sha256",
    "utcnow_iso",
]
