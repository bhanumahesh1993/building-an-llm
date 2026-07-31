"""RAG, Chapter 43: chunking preserves text, and two scores that never merge.

Two properties this file exists to prove, both named directly in the
package's own docstrings.

**Chunking preserves all source text.** Chapter 43 opens with a sentence cut
in half at index time -- the half granting reimbursement in one chunk, the
half imposing the condition in another -- and every later stage (embedding,
ranking, reranking, grounding) inherited the error and could not see it. The
one property that prevents this class of bug is structural: rejoining every
chunk's body must reproduce the source, in order, with no sentence split
unless it alone exceeds the budget.

**Retrieval quality and answer quality are scored by separate code paths.**
`llmbook/rag/evaluate.py` says so explicitly: "`score_retrieval` reads chunk
ids and never sees a generated answer. `score_answers` reads generated text
and never sees a ranking... `tests/test_rag.py` asserts the separation by
inspecting what the two functions accept." This file does exactly that, by
signature inspection and by construction (each function is called with a
value the other could not possibly consume).
"""

from __future__ import annotations

import inspect

import pytest

from llmbook.rag.assemble import check_citations, split_claims
from llmbook.rag.chunk import (
    Chunk,
    Document,
    ParentDocumentChunker,
    chunk_document,
    chunk_id,
    greedy_pack,
    split_headings,
    split_sentences,
    token_count,
)
from llmbook.rag.evaluate import (
    AnswerCase,
    LexicalJudge,
    RetrievalCase,
    answer_correctness,
    contamination_overlap,
    gold_context_ablation,
    groundedness,
    mrr,
    ndcg_at_k,
    recall_at_k,
    refusal_correctness,
    score_answers,
    score_retrieval,
    wilson_interval,
)
from llmbook.rag.retrieve import BM25Index, tokenize

# ---------------------------------------------------------------------------
# Chunking preserves all source text
# ---------------------------------------------------------------------------


LONG_PROSE = (
    "The committee approved the proposal on Tuesday. "
    "Expenses submitted within thirty days are reimbursed in full. "
    "Reimbursement requires pre-approval from a director or above. "
    "Travel outside the region needs a second signature. "
    "The policy takes effect at the start of the next fiscal quarter. "
) * 20


def test_rejoining_chunk_bodies_reproduces_every_word_of_the_source() -> None:
    """The structural guarantee behind the opening bug: no word is dropped,
    duplicated (outside deliberate overlap), or reordered by chunking."""
    doc = Document(id="policy", text=LONG_PROSE)
    chunks = chunk_document(doc, target=40, overlap=0)
    assert len(chunks) > 1, "the test needs the document to actually split"

    rejoined = " ".join(c.body for c in chunks)
    assert rejoined.split() == LONG_PROSE.split()


def test_overlap_only_repeats_trailing_words_never_drops_them() -> None:
    """With overlap on, some words legitimately repeat across chunk boundaries
    -- but every word from the source must still appear at least once, in
    order, which is the property overlap must not break even though it
    duplicates."""
    doc = Document(id="policy", text=LONG_PROSE)
    chunks = chunk_document(doc, target=40, overlap=15)
    assert len(chunks) > 1

    seen: list[str] = []
    for c in chunks:
        seen.extend(c.body.split())
    # Every source word appears somewhere in the concatenation, in the
    # original order (a subsequence check, since overlap duplicates words).
    source_words = LONG_PROSE.split()
    it = iter(seen)
    for word in source_words:
        assert word in it, f"{word!r} missing from the reassembled chunks"


def test_a_sentence_is_never_split_unless_it_alone_exceeds_the_budget() -> None:
    """The rule the whole module exists to enforce. Every sentence boundary
    in `greedy_pack`'s output must coincide with an input sentence boundary
    -- i.e. every emitted span is a list of *whole* sentences from the input
    -- as long as no single sentence is longer than the target."""
    sentences = split_sentences(LONG_PROSE)
    assert all(token_count(s) <= 40 for s in sentences), (
        "the fixture must not contain an oversized sentence, or this test "
        "would not distinguish the two code paths"
    )
    spans = list(greedy_pack(sentences, target=40))
    packed = [s for span in spans for s in span]
    assert packed == sentences, "every sentence must appear whole, in order"


def test_an_oversized_sentence_is_only_ever_hard_split_alone() -> None:
    """The one case where a mid-sentence cut is allowed: the sentence alone
    exceeds the target. Even then it must not be silently merged with
    neighboring sentences -- it gets its own span(s)."""
    huge = "word " * 100  # one 'sentence', no terminators
    sentences = [huge.strip(), "A short second sentence follows here now."]
    spans = list(greedy_pack(sentences, target=20))
    # The oversized sentence's pieces are each their own span (length 1),
    # never combined with the short sentence that follows.
    oversized_spans = [
        s for s in spans if s != ["A short second sentence follows here now."]
    ]
    assert all(len(s) == 1 for s in oversized_spans)


def test_split_headings_does_not_lose_any_body_text() -> None:
    doc_text = (
        "# Title\n\nIntro paragraph here.\n\n"
        "## Section A\n\nBody of section A.\n\n"
        "## Section B\n\nBody of section B, longer than the others.\n"
    )
    sections = split_headings(doc_text)
    joined = " ".join(s.body for s in sections)
    assert "Intro paragraph here." in joined
    assert "Body of section A." in joined
    assert "Body of section B, longer than the others." in joined


def test_split_headings_carries_the_full_ancestry_path() -> None:
    doc_text = "# Policy\n\n## Travel\n\n### International\n\nBody text.\n"
    sections = split_headings(doc_text)
    assert sections[-1].path == "Policy > Travel > International"


def test_chunk_text_embeds_the_heading_path() -> None:
    """The cheap disambiguation trick: two locally-identical chunks under
    different sections must not collide in the embedded text."""
    doc = Document(
        id="d",
        text=(
            "# A\n\nSubmit within 30 days.\n\n"
            "# B\n\nSubmit within 30 days.\n"
        ),
    )
    chunks = chunk_document(doc, target=100, overlap=0)
    assert len(chunks) == 2
    assert chunks[0].body == chunks[1].body  # locally identical
    assert chunks[0].text != chunks[1].text  # globally distinguishable
    assert "A" in chunks[0].text and "B" in chunks[1].text


def test_chunk_id_is_a_content_hash_not_a_position_counter() -> None:
    """Re-indexing unchanged text must produce the same id; re-indexing after
    an unrelated insertion earlier in the document must not renumber it."""
    body = "Some stable paragraph of policy text."
    id_before = chunk_id("doc1", body)
    id_after_reindex = chunk_id("doc1", body)
    assert id_before == id_after_reindex

    # A different document produces a different id for the same body text --
    # ids are not purely content-derived across documents, which is what lets
    # two documents cite the same boilerplate paragraph independently.
    assert chunk_id("doc2", body) != id_before


def test_chunk_metadata_travels_from_the_document() -> None:
    doc = Document(
        id="d", text="# H\n\nBody.\n", version="3", acl=("team:legal",)
    )
    chunks = chunk_document(doc)
    assert all(c.doc_id == "d" for c in chunks)
    assert all(c.doc_version == "3" for c in chunks)
    assert all(c.acl == ("team:legal",) for c in chunks)


def test_chunk_visible_to_respects_acl() -> None:
    public = Chunk(id="1", text="t", doc_id="d", body="t")
    restricted = Chunk(id="2", text="t", doc_id="d", body="t", acl=("team:legal",))
    assert public.visible_to([]) is True
    assert restricted.visible_to([]) is False
    assert restricted.visible_to(["team:legal"]) is True
    assert restricted.visible_to(["team:eng"]) is False


def test_abbreviations_do_not_trigger_a_false_sentence_split() -> None:
    """'no. 4471 is open' must not split after 'no.' -- the exact example the
    module's docstring uses to motivate the abbreviation guard."""
    text = "Item no. 4471 is open. It was filed last week."
    sentences = split_sentences(text)
    assert sentences == [
        "Item no. 4471 is open.",
        "It was filed last week.",
    ]


def test_parent_document_chunker_expand_returns_the_enclosing_section() -> None:
    """Search at sentence granularity, read at section granularity -- and the
    parent's body must still contain the child's body verbatim."""
    doc = Document(
        id="d",
        text="# Section\n\n" + LONG_PROSE,
    )
    chunker = ParentDocumentChunker(child_target=15, parent_target=200)
    children = chunker.chunk(doc)
    assert len(children) > 1

    expanded = chunker.expand(children[:2])
    assert expanded
    for child in children[:2]:
        parent = chunker.parents[child.parent_id]
        assert child.body in parent.body


def test_parent_document_chunker_expand_deduplicates_shared_parents() -> None:
    doc = Document(id="d", text="# Section\n\n" + LONG_PROSE)
    chunker = ParentDocumentChunker(child_target=15, parent_target=200)
    children = chunker.chunk(doc)
    same_parent = [c for c in children if c.parent_id == children[0].parent_id]
    assert len(same_parent) > 1, "fixture needs >1 child under one parent"
    expanded = chunker.expand(same_parent)
    assert len(expanded) == 1


# ---------------------------------------------------------------------------
# Retrieval quality and answer quality: separate code paths, by signature
# ---------------------------------------------------------------------------


def test_score_retrieval_signature_cannot_accept_a_generated_answer() -> None:
    """`score_retrieval`'s `retrieve` callable is typed `(query, k) ->
    Sequence[str]` -- chunk ids, not text -- so there is no parameter through
    which a generated answer could enter this function at all."""
    sig = inspect.signature(score_retrieval)
    params = set(sig.parameters)
    assert params == {"cases", "retrieve", "k", "stage"}
    assert not any("answer" in p.lower() for p in params)


def test_score_answers_signature_cannot_accept_a_ranking() -> None:
    """`score_answers` takes `AnswerCase` objects (query, answer, table) and
    an optional judge -- no ranked chunk-id list, no `k`, no recall metric
    can be computed from what it is given."""
    sig = inspect.signature(score_answers)
    params = set(sig.parameters)
    assert params == {"cases", "judge"}
    assert not any(p in params for p in ("retrieve", "k", "ranking"))

    case_fields = set(inspect.signature(AnswerCase).parameters) - {"self"}
    assert not any("rank" in f.lower() or f == "retrieved" for f in case_fields)


def test_retrieval_case_carries_no_generated_text_field() -> None:
    """The input side of the same separation: `RetrievalCase` has a query and
    relevant ids, and nowhere to put an answer even if a caller wanted to."""
    fields = set(inspect.signature(RetrievalCase).parameters) - {"self"}
    assert fields == {"query", "relevant_ids", "grades"}


# ---------------------------------------------------------------------------
# score_retrieval: behavior, not just signature
# ---------------------------------------------------------------------------


def _index_from(bodies: dict[str, str]) -> BM25Index:
    index = BM25Index()
    index.add(
        Chunk(id=cid, text=body, doc_id="d", body=body) for cid, body in bodies.items()
    )
    return index


def test_score_retrieval_rewards_a_perfect_retriever() -> None:
    index = _index_from(
        {
            "c1": "the vault access code is stored in the safe",
            "c2": "weather forecast for the northern districts",
            "c3": "quarterly earnings report for the finance team",
        }
    )
    cases = [RetrievalCase(query="vault access code", relevant_ids=("c1",))]

    def retrieve(query: str, k: int) -> list[str]:
        return [hit.chunk.id for hit in index.search(query, k=k)]

    card = score_retrieval(cases, retrieve, k=3)
    assert card.recall_at_k == pytest.approx(1.0)
    assert card.mrr == pytest.approx(1.0)


def test_score_retrieval_rejects_an_empty_labelled_set() -> None:
    with pytest.raises(ValueError, match="empty labelled set"):
        score_retrieval([], lambda q, k: [], k=5)


def test_recall_at_k_counts_fraction_of_relevant_in_top_k() -> None:
    assert recall_at_k(["a", "b", "c"], ["a", "z"], k=3) == pytest.approx(0.5)
    assert recall_at_k(["a"], [], k=3) == 1.0  # nothing to find


def test_mrr_rewards_earlier_ranks_more() -> None:
    assert mrr(["x", "a"], ["a"]) == pytest.approx(0.5)
    assert mrr(["a", "x"], ["a"]) == pytest.approx(1.0)
    assert mrr(["x", "y"], ["a"]) == 0.0


def test_ndcg_prefers_the_correct_order_of_graded_relevance() -> None:
    grades = {"a": 3.0, "b": 1.0}
    correct_order = ndcg_at_k(["a", "b"], grades, k=2)
    wrong_order = ndcg_at_k(["b", "a"], grades, k=2)
    assert correct_order == pytest.approx(1.0)
    assert wrong_order < correct_order


# ---------------------------------------------------------------------------
# score_answers: behavior, not just signature
# ---------------------------------------------------------------------------


def _table(**bodies: str) -> dict[str, Chunk]:
    return {
        label: Chunk(id=label, text=body, doc_id="d", body=body)
        for label, body in bodies.items()
    }


def test_groundedness_counts_only_supported_cited_claims() -> None:
    """`LexicalJudge` is a term-overlap stand-in, honestly documented as
    unable to catch a claim that swaps a number but reuses the surrounding
    words -- so 'unsupported' here has to be a claim whose *terms* are
    absent, not just its number, or the judge cannot tell the difference
    and this test would be exercising a property the judge does not have."""
    table = _table(S1="The vault access code is 4821.")
    supported = AnswerCase(
        query="q", answer="The vault access code is 4821 [S1].", table=table
    )
    unsupported = AnswerCase(
        query="q", answer="The weather forecast predicts heavy rain [S1].",
        table=table,
    )
    j = LexicalJudge()
    assert groundedness(supported, j) == pytest.approx(1.0)
    assert groundedness(unsupported, j) < 1.0


def test_an_uncited_claim_counts_against_groundedness() -> None:
    """An unsupported claim and an uncited one are the same failure from the
    reader's point of view, per the module's own docstring."""
    table = _table(S1="The vault access code is 4821.")
    uncited = AnswerCase(
        query="q", answer="The vault access code is 4821.", table=table
    )
    assert groundedness(uncited, LexicalJudge()) == 0.0


def test_answer_correctness_is_token_f1_against_the_reference() -> None:
    case = AnswerCase(
        query="q", answer="The code is 4821 [S1].", table={}, reference="4821"
    )
    assert answer_correctness(case) > 0.0
    empty_ref = AnswerCase(query="q", answer="anything", table={}, reference="")
    assert answer_correctness(empty_ref) == 0.0


def test_refusal_correctness_matches_refusal_to_answerability() -> None:
    refused = AnswerCase(
        query="q", answer="The sources do not have the answer.", table={},
        answerable=False,
    )
    wrongly_refused = AnswerCase(
        query="q", answer="I cannot answer that.", table={}, answerable=True
    )
    assert refusal_correctness(refused) == 1.0
    assert refusal_correctness(wrongly_refused) == 0.0


def test_score_answers_zeroes_precision_on_a_fabricated_citation() -> None:
    """A citation to a label that does not exist in the table is a hard
    failure, not a soft score -- it must not average out to 'mostly fine'."""
    table = _table(S1="The vault access code is 4821.")
    cases = [
        AnswerCase(
            query="q", answer="The vault access code is 4821 [S1] [S9].",
            table=table,
        )
    ]
    card = score_answers(cases)
    assert card.citation_precision == 0.0


def test_score_answers_rejects_an_empty_case_list() -> None:
    with pytest.raises(ValueError, match="empty answer set"):
        score_answers([])


# ---------------------------------------------------------------------------
# The one place both halves meet: a three-number decomposition, never merged
# ---------------------------------------------------------------------------


def test_gold_context_ablation_reports_three_numbers_not_one() -> None:
    queries = ["what is the code?"]
    gold_table = _table(S1="The vault access code is 4821.")
    real_table = _table(S1="Unrelated filler text about weather.")

    def generate(query: str, table: dict) -> str:
        # A generator that only ever quotes S1's contents, so the gap is
        # attributable entirely to whether the retrieved context was gold.
        text = next(iter(table.values())).text if table else "no context."
        return f"{text} [S1]"

    ablation = gold_context_ablation(queries, [gold_table], [real_table], generate)
    assert ablation.n_queries == 1
    assert ablation.gold_context_score >= ablation.real_context_score
    assert ablation.attributable_to_retrieval == pytest.approx(
        ablation.gold_context_score - ablation.real_context_score
    )
    assert "bottleneck" in ablation.verdict()


def test_gold_context_ablation_requires_aligned_sequences() -> None:
    with pytest.raises(ValueError, match="must align"):
        gold_context_ablation(["q1", "q2"], [{}], [{}], lambda q, t: "")


# ---------------------------------------------------------------------------
# Confidence intervals and contamination -- the disciplines that carry over
# ---------------------------------------------------------------------------


def test_wilson_interval_narrows_with_more_data() -> None:
    lo_small, hi_small = wilson_interval(9, 10)
    lo_big, hi_big = wilson_interval(900, 1000)
    assert (hi_small - lo_small) > (hi_big - lo_big)


def test_wilson_interval_of_zero_trials_is_degenerate() -> None:
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_contamination_overlap_flags_a_verbatim_lifted_query() -> None:
    corpus = ["the vault access code is stored in the northern district safe"]
    lifted = ["the vault access code is stored in the northern district safe"]
    novel = ["what time does the library close on weekends"]
    assert contamination_overlap(lifted, corpus, n=4) == pytest.approx(1.0)
    assert contamination_overlap(novel, corpus, n=4) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Supporting pieces evaluate.py depends on: citations and tokenization
# ---------------------------------------------------------------------------


def test_split_claims_drops_fragments_under_three_words() -> None:
    claims = split_claims("Yes. The vault code is 4821. No.")
    assert claims == ["The vault code is 4821."]


def test_check_citations_flags_an_invalid_label() -> None:
    table = _table(S1="text")
    report = check_citations("A claim [S1]. Another claim [S2].", table)
    assert report.invalid == ["S2"]
    assert not report.ok


def test_check_citations_flags_an_uncited_claim() -> None:
    table = _table(S1="text")
    report = check_citations("A claim with no citation at all here.", table)
    assert report.uncited
    assert not report.ok


def test_tokenize_keeps_underscores_together() -> None:
    """The same class of bug as the tokenizer's split pattern: splitting on
    underscore turns an exact-identifier match into three common words."""
    assert "max_new_tokens" in tokenize("set max_new_tokens=64")
    assert tokenize("set max_new_tokens=64") != tokenize("set max new tokens 64")
