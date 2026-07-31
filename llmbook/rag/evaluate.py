"""Two measurements that must not be collapsed into one.

Chapter 43 (Retrieval-Augmented Generation).

The single most common evaluation mistake in retrieval systems is reporting
one number. An end-to-end answer score confounds two independent subsystems.
When it drops, you cannot tell whether the retriever failed to surface the
evidence or the generator failed to use evidence it had. Those have opposite
fixes, and a single number gives you no way to choose between them.

So this module has **two independent halves, and they share no code path**.
``score_retrieval`` reads chunk ids and never sees a generated answer.
``score_answers`` reads generated text and never sees a ranking. Nothing
merges them into a headline number, and the only function that touches both —
``gold_context_ablation`` — reports three numbers and a decomposition rather
than one. ``tests/test_rag.py`` asserts the separation by inspecting what the
two functions accept.

The ablation is the reason to keep them apart. Run the generator twice: once
with the system's real retrieved context, and once with the *gold* chunks
injected directly. That gives you the generator's ceiling, the deployed
system's score, and a gap attributable to retrieval. A team with those three
numbers knows which half of the system to work on. A team with one end-to-end
score is guessing.

Two disciplines carry over unchanged. Contamination checking applies to the
golden set: if your evaluation queries came from the same documents you
indexed, verify the overlap and report it. And confidence intervals are
mandatory, because retrieval evaluation sets are small and a two-point
difference on 200 queries is noise.

Sources:
    Explodinggradients, "Ragas" — github.com/explodinggradients/ragas.
    Reference implementation of groundedness and citation metrics; consulted
    for metric definitions.
    EleutherAI, "lm-evaluation-harness" —
    github.com/EleutherAI/lm-evaluation-harness. The harness discipline the
    answer-quality half inherits.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from llmbook.rag.assemble import check_citations, split_claims
from llmbook.rag.chunk import Chunk
from llmbook.rag.retrieve import tokenize

# ---------------------------------------------------------------------------
# Half one: retrieval quality. Chunk ids in, numbers out. No generated text.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalCase:
    """One query and the chunk ids that actually answer it.

    Build these by hand from real queries. A few hundred is enough to be
    useful and it is the highest-return day of work in the project.
    """

    query: str
    relevant_ids: tuple[str, ...]
    grades: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalScorecard:
    """Retrieval quality at one k. Never combined with an answer score."""

    k: int
    n_queries: int
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    stage: str = ""

    def render(self) -> str:
        return (
            f"retrieval @{self.k}"
            + (f" ({self.stage})" if self.stage else "")
            + f": recall {self.recall_at_k:.3f}  mrr {self.mrr:.3f}  "
            f"ndcg {self.ndcg_at_k:.3f}  n={self.n_queries}"
        )


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str], k: int) -> float:
    """Fraction of relevant chunks appearing in the top k.

    The number that bounds everything downstream, because a chunk that was not
    retrieved cannot be used. If this is low, no amount of reranking helps.
    """
    if not relevant:
        return 1.0
    top = set(retrieved[:k])
    return len(top & set(relevant)) / len(set(relevant))


def mrr(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    """Reciprocal rank of the first relevant chunk. Sensitive to ordering."""
    wanted = set(relevant)
    for rank, cid in enumerate(retrieved, start=1):
        if cid in wanted:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str], grades: Mapping[str, float], k: int
) -> float:
    """Normalized discounted cumulative gain, for graded relevance."""
    if not grades:
        return 0.0
    gains = [grades.get(cid, 0.0) for cid in retrieved[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def score_retrieval(
    cases: Sequence[RetrievalCase],
    retrieve: Callable[[str, int], Sequence[str]],
    *,
    k: int = 10,
    stage: str = "",
) -> RetrievalScorecard:
    """Score a retriever against labelled chunk ids.

    ``retrieve`` takes ``(query, k)`` and returns **chunk ids**, not text and
    not answers. That signature is the separation: this function cannot see a
    generated answer even if someone wants it to.

    Report this at the retriever's k *and* at the reranker's k. They answer
    different questions: the first tells you whether the candidate set was
    adequate, the second whether the reranker preserved what mattered.
    """
    if not cases:
        raise ValueError("an empty labelled set scores nothing")
    recalls, rrs, ndcgs = [], [], []
    for case in cases:
        got = list(retrieve(case.query, k))
        recalls.append(recall_at_k(got, case.relevant_ids, k))
        rrs.append(mrr(got, case.relevant_ids))
        grades = dict(case.grades) or dict.fromkeys(case.relevant_ids, 1.0)
        ndcgs.append(ndcg_at_k(got, grades, k))
    n = len(cases)
    return RetrievalScorecard(
        k=k,
        n_queries=n,
        recall_at_k=sum(recalls) / n,
        mrr=sum(rrs) / n,
        ndcg_at_k=sum(ndcgs) / n,
        stage=stage,
    )


# ---------------------------------------------------------------------------
# Half two: answer quality. Generated text in, numbers out. No rankings.
# ---------------------------------------------------------------------------


@runtime_checkable
class Judge(Protocol):
    """A semantic verifier: does this passage support this claim?

    Every caveat about LLM-as-judge applies. Position bias, verbosity bias,
    and self-preference are all present, self-preference most strongly when
    the judge shares a lineage with the generator. Calibrate against human
    labels on a sample before trusting it on a corpus.
    """

    name: str

    def entails(self, claim: str, passage: str) -> bool:
        ...


@dataclass
class LexicalJudge:
    """A term-overlap entailment stand-in, so the harness runs offline.

    Honest about what it is: it measures whether a claim's content words
    appear in the passage. That catches a claim about a source that says
    nothing on the subject and misses a claim that contradicts a source using
    the same words. Real semantic verification is a natural-language-inference
    model or an LLM judge, and it belongs on sampled traffic rather than in
    the hot path because it costs a model call.
    """

    name: str = "lexical-judge"
    coverage: float = 0.6

    def entails(self, claim: str, passage: str) -> bool:
        terms = [t for t in tokenize(claim) if len(t) > 3]
        if not terms:
            return True
        present = set(tokenize(passage))
        return sum(1 for t in terms if t in present) / len(terms) >= self.coverage


@dataclass(frozen=True)
class AnswerCase:
    """One generated answer, its context, and what the truth was."""

    query: str
    answer: str
    table: Mapping[str, Chunk]
    reference: str = ""
    answerable: bool = True


@dataclass(frozen=True)
class AnswerScorecard:
    """Answer quality. Never combined with a retrieval score."""

    n: int
    groundedness: float
    answer_correctness: float
    citation_precision: float
    citation_recall: float
    refusal_correctness: float

    def render(self) -> str:
        return (
            f"answer quality (n={self.n}): grounded {self.groundedness:.3f}  "
            f"correct {self.answer_correctness:.3f}  "
            f"cite-P {self.citation_precision:.3f}  "
            f"cite-R {self.citation_recall:.3f}  "
            f"refusal {self.refusal_correctness:.3f}"
        )


REFUSAL_MARKERS = (
    "does not contain",
    "do not have",
    "cannot answer",
    "no information",
    "not in the provided sources",
)


def looks_like_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def groundedness(case: AnswerCase, judge: Judge) -> float:
    """Fraction of claims supported by the chunk they cite.

    The hallucination measurement, and the one that matters most. A claim with
    no citation counts against it: an unsupported claim and an uncited one are
    the same failure from the reader's point of view.
    """
    claims = split_claims(case.answer)
    if not claims:
        return 1.0
    supported = 0
    for claim in claims:
        labels = re.findall(r"\[(S\d+)\]", claim)
        passages = [case.table[lbl].text for lbl in labels if lbl in case.table]
        if passages and any(judge.entails(claim, p) for p in passages):
            supported += 1
    return supported / len(claims)


def answer_correctness(case: AnswerCase) -> float:
    """Token-F1 against a reference, after normalization.

    Chapter 24's discipline about extraction and normalization applies in
    full: the score is a property of the extractor as much as of the model,
    and an extractor that misses a correctly formatted answer produces a
    number about your harness.
    """
    if not case.reference:
        return 0.0
    got = set(tokenize(_strip_labels(case.answer)))
    want = set(tokenize(case.reference))
    if not got or not want:
        return 0.0
    overlap = len(got & want)
    if not overlap:
        return 0.0
    precision, recall = overlap / len(got), overlap / len(want)
    return 2 * precision * recall / (precision + recall)


def citation_scores(case: AnswerCase, judge: Judge) -> tuple[float, float]:
    """``(precision, recall)`` over citations.

    Precision: are the cited chunks the ones that support the claim? Recall:
    are supported claims cited at all? Both are needed, because a model that
    cites everything scores perfectly on recall and a model that cites nothing
    scores perfectly on precision.
    """
    claims = split_claims(case.answer)
    if not claims:
        return 1.0, 1.0
    cited_correct = cited_total = supported_total = supported_cited = 0
    for claim in claims:
        labels = re.findall(r"\[(S\d+)\]", claim)
        supported_by_any = any(
            judge.entails(claim, chunk.text) for chunk in case.table.values()
        )
        if supported_by_any:
            supported_total += 1
            if labels:
                supported_cited += 1
        for label in labels:
            cited_total += 1
            chunk = case.table.get(label)
            if chunk is not None and judge.entails(claim, chunk.text):
                cited_correct += 1
    precision = cited_correct / cited_total if cited_total else 1.0
    recall = supported_cited / supported_total if supported_total else 1.0
    return precision, recall


def refusal_correctness(case: AnswerCase) -> float:
    """1.0 when the system refused exactly when it should have.

    Build unanswerable queries into the golden set deliberately, with answers
    that are absent from the corpus. A golden set of only answerable queries
    measures nothing about the refusal path, which is the behaviour most
    likely to be missing.
    """
    refused = looks_like_refusal(case.answer)
    return 1.0 if refused != case.answerable else 0.0


def score_answers(
    cases: Sequence[AnswerCase], judge: Judge | None = None
) -> AnswerScorecard:
    """Score generated answers. Takes no rankings and no chunk-id lists.

    The signature is the separation. This function cannot compute recall@k,
    and ``score_retrieval`` cannot compute groundedness, so there is no path
    by which the two collapse into one headline number.
    """
    if not cases:
        raise ValueError("an empty answer set scores nothing")
    j = judge or LexicalJudge()
    grounded, correct, prec, rec, refusal = [], [], [], [], []
    for case in cases:
        grounded.append(groundedness(case, j))
        correct.append(answer_correctness(case))
        p, r = citation_scores(case, j)
        prec.append(p)
        rec.append(r)
        refusal.append(refusal_correctness(case))
        report = check_citations(case.answer, case.table)
        if report.invalid:
            # A fabricated label is a hard failure of the citation contract,
            # not a soft score. Zeroing precision here is deliberate: a
            # response containing an invented source should never average out
            # to "mostly fine" across a batch.
            prec[-1] = 0.0
    n = len(cases)
    return AnswerScorecard(
        n=n,
        groundedness=sum(grounded) / n,
        answer_correctness=sum(correct) / n,
        citation_precision=sum(prec) / n,
        citation_recall=sum(rec) / n,
        refusal_correctness=sum(refusal) / n,
    )


def _strip_labels(text: str) -> str:
    return re.sub(r"\[S\d+\]", " ", text)


# ---------------------------------------------------------------------------
# The one place both halves are read together, and it reports three numbers.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ablation:
    """The three-number decomposition, and what each gap is attributable to."""

    gold_context_score: float
    real_context_score: float
    n_queries: int

    @property
    def attributable_to_retrieval(self) -> float:
        """The deployed system's shortfall against the generator's ceiling."""
        return self.gold_context_score - self.real_context_score

    @property
    def attributable_to_generator(self) -> float:
        """The ceiling's own shortfall against a perfect answer."""
        return 1.0 - self.gold_context_score

    def render(self) -> str:
        return "\n".join(
            [
                f"gold context, answer score   {self.gold_context_score:.3f}"
                "   (the generator's ceiling)",
                f"real context, answer score   {self.real_context_score:.3f}"
                "   (the deployed system)",
                f"gap, retrieval               "
                f"{self.attributable_to_retrieval:.3f}",
                f"gap, generator               "
                f"{self.attributable_to_generator:.3f}",
                f"n = {self.n_queries}",
            ]
        )

    def verdict(self) -> str:
        if self.attributable_to_retrieval > self.attributable_to_generator:
            return "retrieval is the bottleneck; work on the retriever"
        return "generation is the bottleneck; work on the generator or the prompt"


def gold_context_ablation(
    queries: Sequence[str],
    gold_tables: Sequence[Mapping[str, Chunk]],
    real_tables: Sequence[Mapping[str, Chunk]],
    generate: Callable[[str, Mapping[str, Chunk]], str],
    *,
    references: Sequence[str] = (),
    judge: Judge | None = None,
) -> Ablation:
    """Run the generator twice and report the decomposition.

    Args:
        queries: The evaluation queries.
        gold_tables: The chunks that actually answer each query, injected
            directly. This measures the generator's ceiling.
        real_tables: What the deployed retrieval pipeline assembled.
        generate: ``(query, table) -> answer``.
        references: Reference answers, if answer correctness is being scored.
        judge: Semantic verifier for groundedness.

    Returns:
        Three numbers and two gaps. Report them together and never average
        them; the whole point is that they decompose.
    """
    if not (len(queries) == len(gold_tables) == len(real_tables)):
        raise ValueError("queries, gold tables and real tables must align")
    refs = list(references) + [""] * (len(queries) - len(references))

    def _score(tables: Sequence[Mapping[str, Chunk]]) -> float:
        cases = [
            AnswerCase(
                query=q,
                answer=generate(q, t),
                table=t,
                reference=refs[i],
            )
            for i, (q, t) in enumerate(zip(queries, tables))
        ]
        return score_answers(cases, judge).groundedness

    return Ablation(
        gold_context_score=_score(gold_tables),
        real_context_score=_score(real_tables),
        n_queries=len(queries),
    )


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval. Mandatory on a small evaluation set.

    Retrieval evaluation sets are small, and a two-point difference on 200
    queries is noise. Report this next to every number in both scorecards, and
    read the overlap before claiming an improvement.
    """
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - spread), min(1.0, centre + spread)


def contamination_overlap(
    case_queries: Sequence[str], corpus_texts: Sequence[str], n: int = 8
) -> float:
    """Fraction of evaluation queries whose n-gram appears verbatim in the corpus.

    If your evaluation queries came from the same documents you indexed,
    verify the overlap and report it. A query lifted verbatim out of an
    indexed document is a query the retriever cannot fail.
    """
    if not case_queries:
        return 0.0
    haystack = " ".join(corpus_texts).lower()
    hits = 0
    for query in case_queries:
        tokens = tokenize(query)
        grams = [
            " ".join(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))
        ]
        if any(g and g in haystack for g in grams):
            hits += 1
    return hits / len(case_queries)
