"""Rephrasing: restate human-written documents in other registers.

Chapter 48 (Synthetic Data).

The chapter opens with 380 million tokens of a very good corpus and a plan
that called for eight billion. The proposal that was interesting was narrow
and specific: not "write new math", but take each existing document and have a
strong model restate it — once as a lecture explaining the same content, once
as a question-and-answer exchange, once as a worked example, once as a
compressed summary. Train on the original and all four restatements. The
corpus goes from 380 million tokens to roughly 1.9 billion, and every one of
those tokens is about something a human actually wrote down and checked.

It is worth being precise about what happened, because the precision is the
whole chapter. **No new information entered the corpus.** Every fact in the
1.9 billion tokens was already in the 380 million. What was added is surface
variety: the same content arriving through different phrasings, structures,
and registers, so that a model conditioned on any one of them can reach the
underlying fact. That is a real thing to add, and it is not nothing, and it is
also not more knowledge.

Rephrasing is the most conservative of the four methods and **the only one
whose factual content is bounded by something a person wrote**. Which is
exactly why it is applied to the domains where correctness is checkable and
data is scarce.

Two things this module enforces because the chapter's argument depends on
them. ``seed_source`` is never optional here: rephrased data inherits the
licence of what it rephrased, and a summary of a copyrighted document is
derived from that document regardless of who wrote the summary. And
``expansion_report`` states the multiplier explicitly, because "we grew the
corpus 5x" and "we added 5x the tokens about the same facts" are different
claims and only the second one is true.

Kimi K2 and K3 both report rephrasing knowledge and mathematics data as part
of a pretraining pipeline that also applies rule-based and classifier
filtering and deduplication. The K3 pipeline description is **[EXPERIMENTAL]**
— a single-source frontier-scale account from the team's own technical report
— and neither report publishes an ablation isolating rephrasing's
contribution. What transfers is the *position* rephrasing occupies: applied to
domains where correctness is checkable and data is scarce, which is exactly
where its bounded-factual-content property is worth the most.

Sources:
    Kimi Team, "Kimi K3: Open Frontier Intelligence" — arXiv:2607.24653,
    section 3. Rephrasing of knowledge and mathematics data [EXPERIMENTAL].
    Kimi Team, "Kimi K2" — arXiv:2507.20534. The practice K3 reports carrying
    forward.
    Hoffmann et al., "Training Compute-Optimal Large Language Models"
    (Chinchilla) — arXiv:2203.15556. The token-budget arithmetic that makes a
    scarce domain corpus a planning problem in the first place.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from llmbook.data.synth.provenance import (
    Example,
    Generator,
    ProvenanceError,
    Seed,
    Verifier,
    generate,
)

REGISTERS: Mapping[str, str] = {
    "lecture": (
        "Restate the passage below as a short lecture explaining the same "
        "content to a student who has the prerequisites. Introduce no facts "
        "that are not in the passage."
    ),
    "qa": (
        "Restate the passage below as a question-and-answer exchange covering "
        "the same content. Every answer must be supported by the passage."
    ),
    "worked_example": (
        "Restate the passage below as one worked example that applies the "
        "same content step by step. Invent no new results."
    ),
    "summary": (
        "Compress the passage below to about a quarter of its length, keeping "
        "every claim it makes and adding none."
    ),
}

PROMPT = """{instruction}

Passage:
{passage}

Restatement:"""


@dataclass
class Rephrase:
    """One register. Four instances over one corpus is the chapter's proposal.

    ``k`` defaults to 1 because a second sample in the same register is a
    second draw from a narrow distribution: it adds tokens and almost no
    surface variety, which is the opposite of the reason to rephrase at all.
    Add registers, not samples.
    """

    register: str = "lecture"
    name: str = "rephrase"
    k: int = 1
    require_seed_uri: bool = True

    def __post_init__(self) -> None:
        if self.register not in REGISTERS:
            raise ValueError(
                f"unknown register {self.register!r}; have {sorted(REGISTERS)}"
            )

    def render(self, seed: Seed) -> str:
        return PROMPT.format(
            instruction=REGISTERS[self.register], passage=seed.text
        )

    def run(
        self, seeds: Sequence[Seed], gen: Generator, verify: Verifier | None = None
    ) -> list[Example]:
        out: list[Example] = []
        for seed in seeds:
            if self.require_seed_uri and not seed.uri:
                # Refusing here rather than warning is the point. Rephrased
                # data inherits the licence of what it rephrased, and a
                # restatement whose source nobody recorded is a token you
                # cannot defend at release.
                raise ProvenanceError(
                    "rephrasing a seed with no uri produces an example whose "
                    "licence chain is broken at the first link. Record where "
                    "the passage came from before restating it."
                )
            out.extend(generate(seed, self, gen, verify))
        return out


@dataclass
class RephrasePipeline:
    """All four registers over one corpus, with the multiplier stated.

    ``expansion_report`` is not vanity metrics. It is the sentence you owe a
    reader of the model card: the corpus is N times larger and covers exactly
    the same facts.
    """

    registers: Sequence[str] = tuple(REGISTERS)
    keep_original: bool = True
    produced: list[Example] = field(default_factory=list)
    source_tokens: int = 0

    def run(self, seeds: Sequence[Seed], gen: Generator) -> list[Example]:
        self.source_tokens = sum(len(s.text.split()) for s in seeds)
        out: list[Example] = []
        for register in self.registers:
            out.extend(Rephrase(register=register).run(seeds, gen))
        self.produced = out
        return out

    def expansion_report(self) -> str:
        generated = sum(len(e.text.split()) for e in self.produced)
        total = generated + (self.source_tokens if self.keep_original else 0)
        factor = total / self.source_tokens if self.source_tokens else 0.0
        return "\n".join(
            [
                f"source corpus:      {self.source_tokens:,} tokens",
                f"restatements:       {generated:,} tokens across "
                f"{len(self.registers)} register(s)",
                f"training corpus:    {total:,} tokens ({factor:.1f}x)",
                "",
                "No new information entered the corpus. Every fact in the "
                "expanded set was already in the source. What was added is "
                "surface variety, which is a real thing to add and is not "
                "more knowledge.",
            ]
        )


def bounded_by_source(example: Example, source: str, n: int = 6) -> bool:
    """Rough check that a restatement introduces no unsupported n-gram nouns.

    Crude and stated as crude. It compares content-word n-grams against the
    source and reports whether the restatement stayed inside it. It will miss
    a fluent invention that reuses the source's vocabulary, which is exactly
    the failure worth worrying about, so use it as a smoke test and read
    thirty examples by hand — reading is the only instrument that catches a
    verifier passing trivial cases.
    """
    src = set(source.lower().split())
    tokens = [t for t in example.text.lower().split() if len(t) > 3]
    if not tokens:
        return True
    unseen = sum(1 for t in tokens if t not in src)
    return unseen / len(tokens) < 0.5 if len(tokens) >= n else True
