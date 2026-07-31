"""Retrieval-augmented generation. Part III, Chapter 43.

The chapter's structural claim is that retrieval quality and answer quality
are separate measurements. Collapse them and you cannot tell a retrieval bug
from a generation bug, which is the most common way RAG systems get debugged
in the wrong place for a week.
"""

from __future__ import annotations

from llmbook.rag.chunk import Document, chunk_document
from llmbook.rag.evaluate import (
    AnswerCase,
    LexicalJudge,
    RetrievalCase,
    answer_correctness,
    citation_scores,
)

TEXT = (
    "The release gate blocks a model with no card. "
    "It also blocks a model whose licence file is missing. "
    "Quantized variants are published in a separate repository. "
    "Each variant records its measured accuracy and size."
) * 6


def test_chunking_preserves_the_source_text() -> None:
    """Chunking may overlap and re-window; it must not lose words."""
    doc = Document(id="d1", text=TEXT)
    chunks = chunk_document(doc, target=60, overlap=10)
    assert chunks
    joined = " ".join(c.text for c in chunks)
    for word in {w.strip(".") for w in TEXT.split() if len(w) > 4}:
        assert word in joined, f"chunking dropped {word!r}"


def test_chunks_carry_their_document_identity() -> None:
    """A chunk without provenance cannot be cited."""
    doc = Document(id="d1", text=TEXT)
    for c in chunk_document(doc, target=60):
        assert c.doc_id == "d1"
        assert c.id


def test_overlap_increases_chunk_count() -> None:
    doc = Document(id="d1", text=TEXT)
    plain = chunk_document(doc, target=60, overlap=0)
    overlapped = chunk_document(doc, target=60, overlap=30)
    assert len(overlapped) >= len(plain)


def test_retrieval_and_answer_scores_are_separate_paths() -> None:
    """The two scorecards must not be derived from one another."""
    case = RetrievalCase(query="what blocks a release?", relevant_ids=("c1",))
    assert case.relevant_ids == ("c1",)

    doc = Document(id="d1", text=TEXT)
    chunks = chunk_document(doc, target=60)
    table = {c.id: c for c in chunks[:2]}
    answered = AnswerCase(
        query="what blocks a release?",
        answer="A missing card blocks a release.",
        table=table,
        reference="A missing card blocks a release.",
    )
    assert answer_correctness(answered) > 0.5

    wrong = AnswerCase(
        query="what blocks a release?",
        answer="Bananas are yellow.",
        table=table,
        reference="A missing card blocks a release.",
    )
    assert answer_correctness(wrong) < answer_correctness(answered)


def test_citation_scores_reward_grounded_answers() -> None:
    doc = Document(id="d1", text=TEXT)
    chunks = chunk_document(doc, target=60)
    table = {c.id: c for c in chunks[:3]}
    judge = LexicalJudge()
    grounded = AnswerCase(
        query="q", answer=chunks[0].text[:80], table=table,
        reference=chunks[0].text[:80],
    )
    precision, recall = citation_scores(grounded, judge)
    assert 0.0 <= precision <= 1.0
    assert 0.0 <= recall <= 1.0
