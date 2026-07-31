"""Synthetic data provenance. Part III, Chapter 48.

The chapter's authorial choice is that provenance is a property of the
*record*, not a stage in the pipeline. A synthetic example that cannot say
which model produced it, from which seed, under which licence, is a liability
rather than data -- and the licence part is not theoretical, since many model
terms restrict using outputs to train competitors.
"""

from __future__ import annotations

import pytest

from llmbook.data.synth.provenance import (
    Generator,
    Manifest,
    ProvenanceError,
    RestrictedGenerator,
    Seed,
    check_manifest_licences,
    enforce_manifest_licences,
    make_record,
    sha256,
)


def a_generator(**kw: object) -> Generator:
    base = {
        "name": "demo-llm", "version": "1.0",
        "complete": lambda prompt: "generated text",
        "licence_spdx": "Apache-2.0",
    }
    base.update(kw)
    return Generator(**base)  # type: ignore[arg-type]


def test_record_carries_its_generator_and_seed() -> None:
    seed = Seed(text="write a summary", licence_spdx="CC-BY-4.0")
    rec = make_record(a_generator(), "self_instruct", "the prompt", seed)
    assert rec.generator == "demo-llm"
    assert rec.generator_version == "1.0"
    assert rec.method == "self_instruct"
    assert rec.prompt_hash == sha256("the prompt")
    assert rec.generated_at


def test_prompt_hash_is_stable_and_distinguishing() -> None:
    assert sha256("a") == sha256("a")
    assert sha256("a") != sha256("b")


def test_unknown_method_is_rejected() -> None:
    """The method vocabulary is closed, so a typo cannot become a category.

    A free-text method field degrades into "self-instruct", "selfinstruct"
    and "self_instruct " as three separate lineages, and the attribution
    report stops being able to answer what produced what.
    """
    with pytest.raises(ProvenanceError):
        make_record(a_generator(), "definitely-not-a-method", "prompt")


def test_restricted_generator_is_reported() -> None:
    """The licence question Chapter 48 forward-references to Chapter 50.

    Note what the restricted list contains: *generator names*, not licence
    identifiers. The restriction attaches to the model whose outputs you
    used, so that is the thing worth matching on.
    """
    rec = make_record(a_generator(name="restricted-llm"), "evolve", "prompt")
    manifest = Manifest(records=[rec], n_examples=1)
    problems = check_manifest_licences(manifest, restricted=["restricted-llm"])
    assert problems, "a restricted generator was not reported"


def test_version_suffix_does_not_evade_the_restriction() -> None:
    """A dated build of a restricted model is still that model."""
    rec = make_record(a_generator(name="restricted-llm-2026-07"),
                      "evolve", "prompt")
    manifest = Manifest(records=[rec], n_examples=1)
    assert check_manifest_licences(manifest, restricted=["restricted-llm"])


def test_permissive_generator_passes() -> None:
    rec = make_record(a_generator(name="demo-llm"), "evolve", "prompt")
    manifest = Manifest(records=[rec], n_examples=1)
    assert check_manifest_licences(manifest, restricted=["restricted-llm"]) == []


def test_enforcement_raises_rather_than_warning() -> None:
    """Fail closed: a licence problem must stop a build, not annotate it."""
    rec = make_record(a_generator(name="restricted-llm"), "evolve", "prompt")
    manifest = Manifest(records=[rec], n_examples=1)
    # RestrictedGenerator is the specific subclass, which is the right
    # design: a caller can catch the licence case without also swallowing
    # every other provenance problem.
    with pytest.raises(RestrictedGenerator):
        enforce_manifest_licences(manifest, restricted=["restricted-llm"])
    assert issubclass(RestrictedGenerator, ProvenanceError)
