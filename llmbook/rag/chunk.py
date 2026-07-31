"""Chunking: the decision every later stage inherits as ground truth.

Chapter 43 (Retrieval-Augmented Generation).

The chapter opens with an answer that was well written, cited its source, and
was the opposite of true. A sentence in a travel policy was cut in half at
index time: the half that granted reimbursement went into one chunk, the half
that imposed the pre-approval condition went into another. The retrieved chunk
was coherent English about expense submission, the embedding for it was good,
the retriever ranked it correctly, a reranker would have ranked it first too,
and a grounding checker would have passed the answer — because the answer *is*
supported by the retrieved text.

Nothing downstream could have saved it. The failure happened once, at index
time, in a function that counted to 512 and cut.

So the argument this module implements: in a retrieval system the decisions
are not equally weighted. Chunking happens first, it happens once, it is
invisible in every log, and every later stage inherits its output as ground
truth. Choose the embedding model badly and you get worse rankings,
measurably. Choose the chunk boundaries badly and you get confident answers
about text that never existed as a unit.

Three rules are enforced here rather than recommended:

* **Never split a sentence unless it alone exceeds the budget.** Boundary-
  respecting splitting eliminates the opening failure for well-formed prose at
  essentially zero cost, and it is the minimum standard. If your chunker can
  split mid-sentence on ordinary text, fix that before you tune anything else.
* **Carry the heading path into the embedded text.** The highest-value cheap
  trick in the chapter: a few tokens per chunk, and it disambiguates the
  enormous number of chunks in any real corpus that are locally identical and
  globally different. Two sections both saying "submit within 30 days" become
  distinguishable.
* **Derive the chunk id from a content hash, never a position counter.** The
  citation contract depends on stable ids, and re-indexing must not silently
  renumber every reference in every cached answer.

Chunk metadata is not optional either. Source document, version, section path,
access-control labels, and ingestion date all travel with the chunk, because
every one of them is needed by a later stage and none of them can be recovered
from the text.

Run ``python -m llmbook.rag.chunk --inspect <file>`` to print the boundaries
with the heading path for each, which is the two-second check to run before
indexing anything you care about.

Sources:
    P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive
    NLP Tasks" — NeurIPS 2020.
    N. Reimers, I. Gurevych, "Sentence-BERT" — EMNLP 2019. Pooled sentence
    embeddings, and the dilution argument for chunk size.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

DEFAULT_TARGET_TOKENS = 400
DEFAULT_OVERLAP_TOKENS = 60

# Sentence boundary: a terminator, optional closing quote or bracket, then
# whitespace, then something that starts a sentence. The negative lookbehind
# list is short and deliberately incomplete -- abbreviation handling is a
# bottomless pit, and the failure mode of getting it wrong here is an
# over-split, which costs a few tokens, not a lost condition clause.
_ABBREVIATIONS = (
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "no",
    "fig",
    "approx",
)
_SENTENCE_END = re.compile(r'(?<=[.!?])["\')\]]*\s+(?=[A-Z0-9"\'(\[])')
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$", re.MULTILINE)
_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Document:
    """A source document, with everything a chunk will need to inherit."""

    id: str
    text: str
    version: str = "1"
    uri: str = ""
    acl: tuple[str, ...] = ()
    ingested_at: str = ""
    title: str = ""


@dataclass(frozen=True)
class Section:
    """One heading and its body. ``path`` is the full ancestry, joined."""

    path: str
    body: str
    level: int = 1
    start: int = 0


@dataclass(frozen=True)
class Chunk:
    """The retrieval unit.

    ``text`` is what gets embedded *and* what gets pasted into the prompt, and
    it deliberately includes the heading path. Those two jobs are in conflict
    — a chunk must be a precise retrieval target and a self-contained piece of
    evidence — and every chunking strategy is a way of resolving that
    conflict. Prefixing the path is the cheapest partial resolution there is.
    """

    id: str
    text: str
    doc_id: str
    doc_version: str = "1"
    section: str = ""
    acl: tuple[str, ...] = ()
    body: str = ""
    ordinal: int = 0
    parent_id: str = ""
    n_tokens: int = 0

    def visible_to(self, principal_labels: Sequence[str]) -> bool:
        """True when a principal holding these labels may see this chunk.

        An empty ACL means public. This is the predicate the index applies
        *inside* the nearest-neighbour search; applying it afterwards is the
        bug in Chapter 43's access-control section.
        """
        if not self.acl:
            return True
        return bool(set(self.acl) & set(principal_labels))


def token_count(text: str) -> int:
    """Whitespace tokens. A stand-in for the real tokenizer's count.

    Deliberately not the model's tokenizer. The chunker runs over a whole
    corpus at index time and a real tokenizer call per candidate span is the
    difference between an hour and a day; whitespace tokens are within about
    30% for English prose, and the target is a target rather than a limit.
    Pass a real ``len(tok.encode(...))`` through ``measure=`` when the budget
    has to be exact, which it does when you are packing a context window.
    """
    return len(_WORD.findall(text))


def chunk_id(doc_id: str, body: str) -> str:
    """Content hash, so re-indexing unchanged text produces the same id.

    Never a position counter. A counter renumbers everything downstream of an
    inserted paragraph, which silently invalidates every citation in every
    cached answer, and the invalidation is invisible: the ids still resolve,
    they just resolve to different text.
    """
    h = hashlib.sha256()
    h.update(doc_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(body.strip().encode("utf-8"))
    return f"{doc_id}:{h.hexdigest()[:16]}"


def split_headings(text: str) -> list[Section]:
    """Split on the document's own hierarchy, carrying the ancestry.

    Markdown headings only. A real ingestion pipeline reads structure out of
    whatever the source format is — HTML headings, PDF outline entries, DOCX
    styles — and produces the same ``Section`` list. Everything downstream
    depends only on that shape.
    """
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [Section(path="", body=text.strip(), level=0, start=0)]

    sections: list[Section] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(Section(path="", body=preamble, level=0, start=0))

    stack: list[tuple[int, str]] = []
    for i, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = " > ".join(t for _, t in stack)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if body:
            sections.append(
                Section(path=path, body=body, level=level, start=match.start())
            )
    return sections


def split_sentences(text: str) -> list[str]:
    """Sentence boundaries, with a short abbreviation guard.

    The guard exists because "approved by a director or above. Travel" and
    "no. 4471 is open" look identical to a naive terminator rule, and the
    second one splits a sentence that should not be split. That is the
    opening bug in miniature.
    """
    if not text.strip():
        return []
    raw = _SENTENCE_END.split(text.strip())
    out: list[str] = []
    for piece in raw:
        stripped = piece.strip()
        if not stripped:
            continue
        if out and _ends_with_abbreviation(out[-1]):
            out[-1] = f"{out[-1]} {stripped}"
        else:
            out.append(stripped)
    return out


def _ends_with_abbreviation(sentence: str) -> bool:
    tail = sentence.rstrip().rstrip('"\')]').lower()
    if not tail.endswith("."):
        return False
    word = re.split(r"[\s(]", tail[:-1])[-1]
    return word in _ABBREVIATIONS


def greedy_pack(
    sents: Sequence[str],
    target: int,
    overlap: int = 0,
    *,
    measure: object = token_count,
) -> Iterator[list[str]]:
    """Pack whole sentences up to ``target``, hard-splitting only if forced.

    This is the guarantee the opening failure violated. A sentence is never
    split unless it *alone* exceeds the budget, in which case it is cut on
    word boundaries and the fact is unavoidable rather than accidental.

    ``overlap`` re-emits trailing sentences at the head of the next span. Cost
    it before you enable it: the corpus is stored and embedded 1/(1-o) times
    over, so 20% overlap means 1.25x the vectors and 1.25x the index. And note
    what it buys — overlap reduces the *probability* that a given sentence is
    split without eliminating it. It is a probabilistic mitigation for the
    opening bug, not a fix. Boundary-respecting splitting is the fix.
    """
    count = measure  # type: ignore[assignment]
    span: list[str] = []
    used = 0
    for sentence in sents:
        size = count(sentence)  # type: ignore[operator]
        if size > target:
            if span:
                yield span
                span, used = [], 0
            yield from ([piece] for piece in _hard_split(sentence, target))
            continue
        if span and used + size > target:
            yield span
            span, used = _carry_overlap(span, overlap, count)
        span.append(sentence)
        used += size
    if span:
        yield span


def _carry_overlap(
    span: Sequence[str], overlap: int, count: object
) -> tuple[list[str], int]:
    """Trailing sentences from the previous span, up to ``overlap`` tokens."""
    if overlap <= 0:
        return [], 0
    carried: list[str] = []
    used = 0
    for sentence in reversed(span):
        size = count(sentence)  # type: ignore[operator]
        if used + size > overlap:
            break
        carried.insert(0, sentence)
        used += size
    return carried, used


def _hard_split(sentence: str, target: int) -> list[str]:
    """Cut a single oversized sentence on word boundaries.

    Reached only when one sentence exceeds the whole budget, which in a real
    corpus means a table rendered as prose, a base64 blob, or a legal
    definition with forty clauses. Cutting on words rather than characters at
    least keeps the pieces readable.
    """
    words = sentence.split()
    return [
        " ".join(words[i : i + target]) for i in range(0, len(words), max(target, 1))
    ]


def chunk_document(
    doc: Document,
    target: int = 400,
    overlap: int = 60,
) -> list[Chunk]:
    """Split into ~target-token chunks on structural boundaries."""
    out: list[Chunk] = []
    for section in split_headings(doc.text):  # (path, body)
        sents = split_sentences(section.body)
        for span in greedy_pack(sents, target, overlap):
            body = " ".join(span)
            out.append(
                Chunk(
                    id=chunk_id(doc.id, body),  # content hash
                    text=f"{section.path}\n\n{body}",  # path is embedded
                    doc_id=doc.id,
                    doc_version=doc.version,
                    section=section.path,
                    acl=doc.acl,  # travels with chunk
                    body=body,
                    ordinal=len(out),
                    n_tokens=token_count(body),
                )
            )
    return out


@dataclass
class ParentDocumentChunker:
    """Index small units, return the enclosing section on a hit.

    This resolves the two-jobs conflict rather than trading against it. Job
    one — be a precise retrieval target — is served by the smallest units you
    can make, because pooling over n tokens dilutes any single sentence's
    contribution by roughly 1/n. Job two — be a self-contained piece of
    evidence — is served by returning the parent.

    The index and the context window are decoupled: you search at sentence
    granularity and read at section granularity. The cost is that your prompt
    carries more tokens per result, which Chapter 45 teaches you to count.
    """

    child_target: int = 120
    parent_target: int = 800
    overlap: int = 0
    parents: dict[str, Chunk] = field(default_factory=dict)

    def chunk(self, doc: Document) -> list[Chunk]:
        """Return the *child* chunks; parents are kept for expansion."""
        children: list[Chunk] = []
        for section in split_headings(doc.text):
            sents = split_sentences(section.body)
            for parent_span in greedy_pack(sents, self.parent_target):
                parent_body = " ".join(parent_span)
                parent = Chunk(
                    id=chunk_id(doc.id, parent_body),
                    text=f"{section.path}\n\n{parent_body}",
                    doc_id=doc.id,
                    doc_version=doc.version,
                    section=section.path,
                    acl=doc.acl,
                    body=parent_body,
                    n_tokens=token_count(parent_body),
                )
                self.parents[parent.id] = parent
                for child_span in greedy_pack(
                    parent_span, self.child_target, self.overlap
                ):
                    child_body = " ".join(child_span)
                    children.append(
                        Chunk(
                            id=chunk_id(doc.id, child_body),
                            text=f"{section.path}\n\n{child_body}",
                            doc_id=doc.id,
                            doc_version=doc.version,
                            section=section.path,
                            acl=doc.acl,
                            body=child_body,
                            ordinal=len(children),
                            parent_id=parent.id,
                            n_tokens=token_count(child_body),
                        )
                    )
        return children

    def expand(self, hits: Sequence[Chunk]) -> list[Chunk]:
        """Replace each hit with its parent, deduplicating by parent id."""
        seen: set[str] = set()
        out: list[Chunk] = []
        for hit in hits:
            parent = self.parents.get(hit.parent_id)
            target = parent if parent is not None else hit
            if target.id in seen:
                continue
            seen.add(target.id)
            out.append(target)
        return out


def inspect(doc: Document, target: int = DEFAULT_TARGET_TOKENS) -> str:
    """Print chunk boundaries with the heading path for each.

    The two-second check to run before indexing anything you care about. Read
    the first and last few words of every chunk; a boundary that lands
    mid-clause is the opening failure about to happen to you.
    """
    chunks = chunk_document(doc, target=target, overlap=0)
    lines = [f"{doc.id}: {len(chunks)} chunk(s), target {target} tokens", ""]
    for chunk in chunks:
        head = " ".join(chunk.body.split()[:9])
        tail = " ".join(chunk.body.split()[-9:])
        lines.append(f"[{chunk.id}]  {chunk.section or '(no heading)'}")
        lines.append(f"    {chunk.n_tokens:>4} tok  {head} ... {tail}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - CLI
    """``python -m llmbook.rag.chunk --inspect <file>``."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inspect", required=True, help="a text or markdown file")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET_TOKENS)
    args = parser.parse_args(argv)
    path = Path(args.inspect)
    doc = Document(id=path.stem, text=path.read_text(encoding="utf-8"), uri=str(path))
    print(inspect(doc, target=args.target))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
