"""Text extraction, Unicode normalization, and provenance.

Chapters 5 (Training Data) and 6 (Building the Data Pipeline).

This is the front of the pipeline: raw crawled records go in, ``Document``
objects come out. Three things happen here, and all three are places where
real corpora go wrong.

**HTML to text.** A crawled page is mostly not prose. Navigation, cookie
banners, script blocks, and footers make up the bulk of the bytes on a
typical page. ``strip_html`` drops those subtrees rather than stripping tags
blindly, because a blind tag strip leaves you with a corpus of
"Skip to main content. Accept all cookies." repeated a billion times.

**Unicode normalization.** The same visible word can be several different
byte sequences: ``café`` is U+0063 U+0061 U+0066 U+00E9 in NFC and
U+0063 U+0061 U+0066 U+0065 U+0301 in NFD. To a byte-level BPE tokenizer
those are two unrelated token sequences that never share a gradient. Skip
normalization and you have silently split part of your vocabulary in half.
The same applies to non-breaking spaces, zero-width joiners, and the
"smart quote" family.

**Provenance.** Every document carries where it came from, when it was
collected, and under what licence. Ch5's argument is blunt: provenance you
record at ingest is the only provenance you will ever have. Nobody
reconstructs it six months later from a directory of shard files, and the
question ("can we ship this model?") always gets asked after training.

Nothing here needs a network or a third-party parser. ``html.parser`` is in
the standard library and is good enough to teach the shape of the problem.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

# Subtrees whose *contents* are never prose. Dropping the subtree is the
# point: `<script>` bodies are JavaScript, and a `<nav>` body is the same
# forty words on every page of the site, which is a dedup problem later.
SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside",
        "noscript",
        "form",
        "svg",
        "iframe",
        "template",
    }
)

# Tags that imply a line break in the rendered page. Without this the text of
# a list runs together into one unpunctuated sentence, which then fails the
# EndsWithPunctuationFilter for the wrong reason.
BLOCK_TAGS = frozenset(
    {
        "address", "article", "blockquote", "br", "dd", "div", "dl", "dt",
        "figcaption", "figure", "h1", "h2", "h3", "h4", "h5", "h6", "hr",
        "li", "main", "ol", "p", "pre", "section", "table", "td", "th",
        "tr", "ul",
    }
)

# Characters that are invisible but not whitespace. They survive naive
# cleaning, reach the tokenizer, and become their own tokens. Written as
# escapes on purpose: a literal zero-width space in source is unreviewable.
ZERO_WIDTH = (
    "\u200b"  # zero width space
    "\u200c"  # zero width non-joiner
    "\u200d"  # zero width joiner
    "\u2060"  # word joiner
    "\ufeff"  # byte order mark appearing mid-string
)
# Space-like characters that are not U+0020. NFKC folds most of these, but
# not U+00A0, which is the one that actually shows up in scraped HTML.
UNICODE_SPACES = (
    "\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
    "\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
)

_WS_RUN = re.compile(r"[ \t\r\f\v]+")
_NL_RUN = re.compile(r"\n{3,}")

# Script ranges, checked in order. Kana beats Han so that Japanese text (which
# is full of kanji) is not reported as Chinese.
_SCRIPT_RANGES: list[tuple[str, tuple[int, int]]] = [
    ("ja", (0x3040, 0x30FF)),
    ("ko", (0xAC00, 0xD7AF)),
    ("ko", (0x1100, 0x11FF)),
    ("zh", (0x4E00, 0x9FFF)),
    ("zh", (0x3400, 0x4DBF)),
    ("ru", (0x0400, 0x04FF)),
    ("ar", (0x0600, 0x06FF)),
    ("hi", (0x0900, 0x097F)),
]



def _wordset(words: str) -> frozenset[str]:
    """Whitespace-separated words as a set. Keeps the tables below readable."""
    return frozenset(words.split())


# Around fifteen of the commonest function words per language. Function words
# are the right signal because they are frequent, short, and largely
# untranslatable into each other, so a 200-character sample already votes
# clearly.
_STOPWORDS: dict[str, frozenset[str]] = {
    "en": _wordset("the of and to in is it that was for with as on you are"),
    "es": _wordset("el la de que y en los se del las por un para con no"),
    "fr": _wordset("le de et la les des en un une du que pour dans est"),
    "de": _wordset("der die und den von zu das mit sich des auf ist im"),
    "pt": _wordset("de que os as do da em um para com nao uma por se"),
    "it": _wordset("di che la il per una in con non si le del sono"),
}

# Lines this short are almost always UI chrome, not prose.
BOILERPLATE_MAX_WORDS = 5
# Phrases that mark a line as page furniture regardless of length.
BOILERPLATE_MARKERS = (
    "cookie",
    "sign in",
    "log in",
    "subscribe",
    "all rights reserved",
    "privacy policy",
    "terms of service",
    "skip to",
    "read more",
    "share this",
)


class _TextExtractor(HTMLParser):
    """Collects visible text, skipping whole non-prose subtrees.

    The skip stack, rather than a boolean, is what makes this survive real
    HTML: pages nest ``<nav>`` inside ``<header>``, and half of them never
    close either tag.
    """

    def __init__(self) -> None:
        # convert_charrefs=False so entity handling is explicit below. With it
        # on, calling unescape() afterwards would decode twice and turn
        # "&amp;lt;" into "<" instead of "&lt;".
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self._skip: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP_TAGS:
            self._skip.append(tag)
            return
        if self._skip:
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._skip and tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip:
            if tag in self._skip:
                # Unwind to the matching open tag; anything above it was
                # never closed and we forgive that.
                while self._skip and self._skip.pop() != tag:
                    pass
            return
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if not self._skip:
            self.parts.append(unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        if not self._skip:
            self.parts.append(unescape(f"&#{name};"))


def strip_html(html: str) -> str:
    """Extract readable text from an HTML fragment or document.

    Args:
        html: Raw markup. Malformed input is tolerated.

    Returns:
        Plain text with block-level structure preserved as newlines,
        entities decoded, and horizontal whitespace collapsed.
    """
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    text = "".join(parser.parts)
    # Collapse spaces and tabs but not newlines: the newlines are the only
    # structure that survived, and the repetition filters read them.
    text = _WS_RUN.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _NL_RUN.sub("\n\n", text).strip()


def normalize_unicode(
    text: str,
    form: str = "NFKC",
    *,
    fix_whitespace: bool = True,
    strip_control: bool = True,
) -> str:
    """Put text into one canonical form before it ever reaches a tokenizer.

    The failure mode this prevents is quiet and expensive. Suppose half your
    corpus writes ``café`` as NFC (one code point for the accented e) and half
    writes it as NFD (e plus a combining acute). A byte-level BPE tokenizer
    sees two different byte strings, learns two different merge paths, and
    assigns the same word two disjoint token sequences. The model has to
    learn the word twice, from half the data each time, and the embeddings
    never tie. The same happens with U+00A0 instead of a space, with smart
    quotes against straight quotes, and with full-width Latin in CJK corpora.

    NFKC is the default because it also folds compatibility variants:
    a full-width capital A becomes a plain ``A`` and the ``fi`` ligature
    becomes two letters. That is
    usually what a pretraining corpus wants. Use NFC when you must preserve
    the original glyphs exactly (a typography corpus, or anything you will
    round-trip back to the source).

    Args:
        text: Input string.
        form: ``"NFC"``, ``"NFD"``, ``"NFKC"``, or ``"NFKD"``.
        fix_whitespace: Map exotic space characters to U+0020, drop
            zero-width characters, and collapse horizontal runs.
        strip_control: Remove C0/C1 control characters other than newline
            and tab. These come from bad decoders and break shard readers.

    Returns:
        The normalized string.
    """
    if not text:
        return ""
    if form not in ("NFC", "NFD", "NFKC", "NFKD"):
        raise ValueError(f"unknown normalization form {form!r}")

    if fix_whitespace:
        # Do this before normalizing: NFKC already maps some of these, but
        # not U+00A0, and not the zero-width family at all.
        text = text.translate({ord(c): " " for c in UNICODE_SPACES})
        text = text.translate({ord(c): None for c in ZERO_WIDTH})

    text = unicodedata.normalize(form, text)

    if strip_control:
        text = "".join(
            ch
            for ch in text
            if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf", "Co", "Cs")
        )

    if fix_whitespace:
        text = _WS_RUN.sub(" ", text)
        text = "\n".join(line.strip() for line in text.split("\n"))
        text = _NL_RUN.sub("\n\n", text)
    return text.strip()


def detect_language(text: str) -> tuple[str, float]:
    """Guess the language of a document.

    This is the teaching version. Production pipelines use fastText's
    ``lid.176`` model or CLD3, both of which are trained classifiers over
    hundreds of languages and both of which are far better than this. What
    this function gets right is the *shape* of the answer: a code and a
    confidence, so a downstream filter can drop the low-confidence tail
    instead of pretending every guess is equally good.

    The method: a character-script vote first (Cyrillic, Arabic, Devanagari,
    kana, Hangul, Han are each nearly decisive), then a stopword vote among
    the Latin-script languages.

    Args:
        text: Document text, ideally at least a sentence.

    Returns:
        ``(lang_code, confidence)`` where confidence is in ``[0, 1]``.
        ``("unknown", 0.0)`` when there is nothing to go on.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 8:
        return ("unknown", 0.0)

    script_hits: dict[str, int] = {}
    for ch in letters:
        cp = ord(ch)
        for lang, (lo, hi) in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                script_hits[lang] = script_hits.get(lang, 0) + 1
                break

    if script_hits:
        # Kana is rare in Chinese text, so a small amount of it settles the
        # ja/zh question that raw Han counts cannot.
        if script_hits.get("ja", 0) >= max(4, len(letters) // 50):
            share = (script_hits.get("ja", 0) + script_hits.get("zh", 0)) / len(letters)
            return ("ja", min(1.0, share))
        best = max(script_hits, key=lambda k: script_hits[k])
        share = script_hits[best] / len(letters)
        if share >= 0.25:
            return (best, min(1.0, share / 0.6))

    words = re.findall(r"[a-zA-ZÀ-ÿ']+", text.lower())
    if not words:
        return ("unknown", 0.0)
    scores = {
        lang: sum(1 for w in words if w in stop) / len(words)
        for lang, stop in _STOPWORDS.items()
    }
    best = max(scores, key=lambda k: scores[k])
    top = scores[best]
    if top == 0.0:
        # Latin script, no recognized function words: probably code, a table,
        # or a language outside this list. Say so instead of guessing "en".
        return ("unknown", 0.0)
    runner_up = max(v for k, v in scores.items() if k != best)
    # Confidence rewards both a high hit rate and a clear margin over second
    # place. A page of English gets ~0.25 hit rate, which saturates this.
    margin = (top - runner_up) / top
    return (best, min(1.0, (top / 0.20) * 0.6 + margin * 0.4))


def boilerplate_ratio(text: str) -> float:
    """Fraction of lines that look like page furniture rather than prose.

    A high ratio survives ``strip_html`` when a site puts its navigation in
    plain ``<div>``s. Ch6 uses this as a cheap second opinion: above roughly
    0.5, the "document" is a menu.

    Args:
        text: Extracted plain text.

    Returns:
        Ratio in ``[0, 1]``. Empty input returns 1.0 (nothing usable).
    """
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if not lines:
        return 1.0
    bad = 0
    for line in lines:
        lowered = line.lower()
        if len(line.split()) <= BOILERPLATE_MAX_WORDS or any(
            marker in lowered for marker in BOILERPLATE_MARKERS
        ):
            bad += 1
    return bad / len(lines)


@dataclass
class Document:
    """One unit of training data, with everything needed to defend it.

    Attributes:
        text: The cleaned text. This is what gets tokenized.
        source: Corpus name, e.g. ``"fineweb-edu"``. Not the URL.
        url: Original location, when there was one.
        lang: ISO-639-1 code from ``detect_language``.
        lang_conf: Confidence for that code, in ``[0, 1]``.
        collected_at: ISO-8601 UTC timestamp of ingest.
        license: SPDX identifier or free text. ``None`` means unknown, which
            is a different and much worse thing than "permissive".
        doc_id: Stable identifier. Defaults to the content hash.
        meta: Anything else worth keeping.
    """

    text: str
    source: str = "unknown"
    url: str | None = None
    lang: str = "unknown"
    lang_conf: float = 0.0
    collected_at: str = ""
    license: str | None = None
    doc_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.collected_at:
            self.collected_at = datetime.now(UTC).isoformat(timespec="seconds")
        if not self.doc_id:
            self.doc_id = self.content_hash()[:16]

    def content_hash(self) -> str:
        """SHA-256 of the NFKC-normalized text.

        Hashing the normalized form and not the raw bytes is deliberate: two
        copies of the same article that differ only in smart quotes are the
        same document, and exact dedup should catch them.
        """
        norm = normalize_unicode(self.text)
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "source": self.source,
            "url": self.url,
            "lang": self.lang,
            "lang_conf": round(self.lang_conf, 4),
            "collected_at": self.collected_at,
            "license": self.license,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Document:
        return cls(
            text=data.get("text", ""),
            source=data.get("source", "unknown"),
            url=data.get("url"),
            lang=data.get("lang", "unknown"),
            lang_conf=float(data.get("lang_conf", 0.0)),
            collected_at=data.get("collected_at", ""),
            license=data.get("license"),
            doc_id=data.get("doc_id", ""),
            meta=data.get("meta", {}),
        )

    def __len__(self) -> int:
        return len(self.text)


def extract_text(
    record: dict[str, Any],
    *,
    html_key: str = "html",
    text_key: str = "text",
) -> Document:
    """Turn one raw crawl record into a ``Document``.

    Args:
        record: A mapping with either HTML or plain text, plus whatever
            provenance the crawler recorded.
        html_key: Key holding raw markup, if present.
        text_key: Key holding already-plain text.

    Returns:
        A ``Document`` with text extracted, normalized, and language-tagged.
    """
    raw = record.get(html_key)
    if raw:
        text = strip_html(str(raw))
    else:
        text = str(record.get(text_key, "") or "")
    text = normalize_unicode(text)
    lang, conf = detect_language(text)
    meta = dict(record.get("meta", {}) or {})
    meta.setdefault("boilerplate_ratio", round(boilerplate_ratio(text), 4))
    return Document(
        text=text,
        source=str(record.get("source", "unknown")),
        url=record.get("url"),
        lang=lang,
        lang_conf=conf,
        collected_at=str(record.get("collected_at", "") or ""),
        license=record.get("license"),
        doc_id=str(record.get("doc_id", "") or ""),
        meta=meta,
    )


@dataclass
class ProvenanceManifest:
    """The record you wish you had when legal asks.

    One of these is written next to every corpus directory. It is small,
    boring, and the only thing standing between you and a model you cannot
    describe. Ch5 makes the point that this must be produced at ingest: the
    URL list, the licence, and the collection date are all gone by the time
    the data is a directory of ``uint16`` shards.
    """

    source: str
    n_docs: int = 0
    n_chars: int = 0
    collected_at: str = ""
    created_by: str = "llmbook.data.extract"
    licenses: dict[str, int] = field(default_factory=dict)
    languages: dict[str, int] = field(default_factory=dict)
    domains: dict[str, int] = field(default_factory=dict)
    notes: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_documents(
        cls,
        docs: Iterable[Document],
        source: str = "unknown",
        notes: str = "",
    ) -> ProvenanceManifest:
        man = cls(
            source=source,
            collected_at=datetime.now(UTC).isoformat(timespec="seconds"),
            notes=notes,
        )
        for doc in docs:
            man.n_docs += 1
            man.n_chars += len(doc.text)
            key = doc.license or "UNKNOWN"
            man.licenses[key] = man.licenses.get(key, 0) + 1
            man.languages[doc.lang] = man.languages.get(doc.lang, 0) + 1
            if doc.url:
                domain = doc.url.split("//")[-1].split("/")[0].lower()
                man.domains[domain] = man.domains.get(domain, 0) + 1
        return man

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "n_docs": self.n_docs,
            "n_chars": self.n_chars,
            "collected_at": self.collected_at,
            "created_by": self.created_by,
            "licenses": self.licenses,
            "languages": self.languages,
            "domains": self.domains,
            "notes": self.notes,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceManifest:
        return cls(
            source=data.get("source", "unknown"),
            n_docs=int(data.get("n_docs", 0)),
            n_chars=int(data.get("n_chars", 0)),
            collected_at=data.get("collected_at", ""),
            created_by=data.get("created_by", "llmbook.data.extract"),
            licenses=data.get("licenses", {}),
            languages=data.get("languages", {}),
            domains=data.get("domains", {}),
            notes=data.get("notes", ""),
            meta=data.get("meta", {}),
        )

    def summary(self) -> str:
        langs = ", ".join(
            f"{k}={v}"
            for k, v in sorted(self.languages.items(), key=lambda kv: -kv[1])[:5]
        )
        return (
            f"{self.source}: {self.n_docs} docs, {self.n_chars} chars, "
            f"langs [{langs}], licenses {sorted(self.licenses)}"
        )


def write_manifest(
    docs_or_stats: ProvenanceManifest | dict[str, Any] | Iterable[Document],
    path: str | Path,
) -> Path:
    """Write a provenance manifest as JSON.

    Args:
        docs_or_stats: A ``ProvenanceManifest``, a plain stats dict, or an
            iterable of ``Document`` (from which a manifest is derived).
        path: Destination ``.json`` file. Parents are created.

    Returns:
        The path written.
    """
    if isinstance(docs_or_stats, ProvenanceManifest):
        payload = docs_or_stats.to_dict()
    elif isinstance(docs_or_stats, dict):
        payload = dict(docs_or_stats)
    else:
        payload = ProvenanceManifest.from_documents(docs_or_stats).to_dict()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return p


def read_manifest(path: str | Path) -> ProvenanceManifest:
    """Read a manifest written by :func:`write_manifest`."""
    data = json.loads(Path(path).read_text())
    return ProvenanceManifest.from_dict(data)


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream a JSONL file one record at a time.

    Streaming, not ``json.loads(f.read())``: corpus files are routinely
    larger than RAM, and a single malformed line should not lose the file.
    Bad lines are skipped with their line number kept in the exception-free
    path, because crawlers do emit truncated final lines.
    """
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def write_jsonl(
    records: Iterable[dict[str, Any] | Document],
    path: str | Path,
) -> Path:
    """Write dicts or ``Document`` objects as JSONL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            obj = rec.to_dict() if isinstance(rec, Document) else rec
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return p
