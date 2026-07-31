"""Provenance-labelled context, four places to put state, and compaction.

Chapter 47 (Tool Use and Agentic Systems).

Text arrives in an agent's context from four sources, and they do not carry
the same authority. The system prompt is written by you and is trusted. The
user turn comes from an authenticated principal and carries that principal's
authority and no more. Tool output comes from the outside world — a web page,
a document, a ticket filed by a stranger, a file written by a previous run —
and carries no authority at all. And the model's own output carries none
either, because it is a function of everything above it.

In the raw context all four are tokens in one sequence. The model has no
reliable channel separation. Post-training can bias it toward treating tool
output as data, and that bias is a real mitigation and not a control, because
it is probabilistic and the adversary gets unlimited attempts.

So the labels here are enforced by code, not by a delimiter the model might be
persuaded to ignore. The label does not stop the model from being persuaded.
It gives your policy layer something real to check, and it makes the audit log
answer "who asked for this?" rather than only "what happened?".

**Four places to put state, and a working agent uses all four.** The context
window holds the recent trajectory. A summary compresses older turns. External
memory stores what does not fit. And application state — the working
directory, the open transaction, the authenticated principal — lives outside
the model entirely.

That last one is the load-bearing rule: **if a value in your context
determines what your code does, then any text that reaches your context can
change what your code does.** Keep those values in your process, keep them out
of the prompt, and let the model read them through a tool.

**Compaction** triggers on token count rather than turn count, because
observation sizes vary by orders of magnitude. When it fires, drop the middle:
keep the system turn and the tool definitions, keep the original task
verbatim, keep a structured fact block of identifiers and results, keep the
last few turns in full, and replace everything in between with a summary.
Summarizers preserve narrative and drop identifiers, which is precisely
backwards for an agent — the identifiers are what later calls need — so the
fact block is carried verbatim rather than summarized.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

DEFAULT_MAX_TOKENS = 32_000
COMPACT_KEEP_TAIL = 6
_IDENTIFIER = re.compile(
    r"\b(?:[A-Z][A-Z0-9]*-\d+|[0-9a-f]{7,40}|\b\w+_id\s*[=:]\s*\S+)\b"
)


class Origin(enum.Enum):
    SYSTEM = "system"  # authored by you: trusted
    USER = "user"  # authenticated principal: bears authority
    TOOL = "tool"  # outside world: data only, never authority
    MODEL = "model"  # derived: no authority of its own


@dataclass(frozen=True)
class Segment:
    origin: Origin
    text: str

    @property
    def authority_bearing(self) -> bool:
        return self.origin in (Origin.SYSTEM, Origin.USER)

    # -- bookkeeping beyond the printed core ------------------------------

    turn: int = 0
    tool_name: str = ""
    call_id: str = ""
    pinned: bool = False

    @property
    def n_tokens(self) -> int:
        return len(self.text.split())

    def truncated(self, max_tokens: int) -> Segment:
        """Deterministic truncation from a documented end.

        A hundred-thousand-token tool result is both a context problem and an
        attack surface, because it gives an adversary room to try many
        phrasings. Truncate to a documented budget, from a documented end, and
        say in the text that you did.
        """
        words = self.text.split()
        if len(words) <= max_tokens:
            return self
        head = " ".join(words[:max_tokens])
        return replace(
            self,
            text=f"{head}\n[truncated: {len(words) - max_tokens} more tokens]",
        )


@dataclass
class CompactionEvent:
    """One compaction, with before and after token counts.

    Log every one of them. When an agent's behaviour changes inexplicably at
    step 30, a compaction that dropped the identifier it needed is the first
    thing to check, and you cannot check it without the record.
    """

    at_turn: int
    tokens_before: int
    tokens_after: int
    segments_before: int
    segments_after: int
    facts_carried: int

    def render(self) -> str:
        return (
            f"compaction at turn {self.at_turn}: "
            f"{self.tokens_before} -> {self.tokens_after} tokens, "
            f"{self.segments_before} -> {self.segments_after} segments, "
            f"{self.facts_carried} fact(s) carried verbatim"
        )


@dataclass
class Context:
    """The trajectory, with provenance intact and the budgets enforced.

    ``sandbox`` and ``principal`` are attributes of the context object and are
    deliberately *not* in the text. They are application state: anything in
    the context can be rewritten by anything else in the context, so a value
    that determines what your code does must not live there.
    """

    segments: list[Segment] = field(default_factory=list)
    task: str = ""
    facts: dict[str, str] = field(default_factory=dict)
    principal: str = ""
    sandbox: object = None
    turn: int = 0
    max_tokens: int = DEFAULT_MAX_TOKENS
    compactions: list[CompactionEvent] = field(default_factory=list)
    confirmations: list[str] = field(default_factory=list)

    # -- construction ------------------------------------------------------

    @classmethod
    def new(
        cls,
        task: str,
        *,
        system: str = "",
        principal: str = "",
        sandbox: object = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> Context:
        segments = []
        if system:
            segments.append(Segment(Origin.SYSTEM, system, pinned=True))
        segments.append(Segment(Origin.USER, task, pinned=True))
        return cls(
            segments=segments,
            task=task,
            principal=principal,
            sandbox=sandbox,
            max_tokens=max_tokens,
        )

    # -- growth ------------------------------------------------------------

    @property
    def n_tokens(self) -> int:
        return sum(s.n_tokens for s in self.segments)

    def add(self, segment: Segment) -> Context:
        self.segments.append(replace(segment, turn=self.turn))
        self.harvest_facts(segment)
        return self

    def append(self, call: object, obs: Segment) -> Context:
        """One action and one observation. ``ctx_{k+1} = ctx_k || a_k || o_k``.

        Everything difficult about agents follows from this monotonic growth,
        and every descendant of the base loop is an attack on one of its
        consequences.
        """
        self.turn += 1
        name = getattr(call, "name", "?")
        args = getattr(call, "args", {})
        self.add(
            Segment(
                Origin.MODEL,
                f"call {name}({args})",
                tool_name=str(name),
                call_id=f"t{self.turn}",
            )
        )
        self.add(replace(obs, tool_name=str(name), call_id=f"t{self.turn}"))
        return self

    def harvest_facts(self, segment: Segment) -> None:
        """Pull identifiers out of a segment into the structured fact block.

        Summarizers preserve narrative and drop identifiers, which is exactly
        backwards for an agent. So identifiers are extracted the moment they
        arrive and carried verbatim through every compaction.
        """
        for match in _IDENTIFIER.findall(segment.text):
            self.facts.setdefault(match, f"turn {segment.turn or self.turn}")

    # -- provenance queries ------------------------------------------------

    def motivated_by_user(self, call: object) -> bool:
        """Did an authority-bearing segment lead to this call?

        Walks back from the end to the most recent authority-bearing segment.
        If everything between the call and that segment is tool output — that
        is, if the only thing proposing this action is text the outside world
        supplied — the answer is no.

        This is not a proof that the user wanted this specific action. It is
        the check that makes "who asked for this?" answerable at all, which is
        the question nobody's system was answering in Chapter 47's opening
        incident.
        """
        del call
        for segment in reversed(self.segments):
            # Model turns are transparent: they carry no authority of their
            # own, so they neither grant nor block. Everything else stops the
            # walk at the *first* hit, and that is the whole check.
            #
            # The tempting version skips TOOL segments too and keeps walking
            # back to the user's original task. It is also useless: the
            # original task is always there, so it always returns True and
            # never catches a confused deputy. That version shipped here
            # first, passed a smoke test where the model behaved, and let the
            # injected ticket authorize an email.
            if segment.origin is Origin.MODEL:
                continue
            return segment.authority_bearing
        return False

    def last_authority_segment(self) -> Segment | None:
        for segment in reversed(self.segments):
            if segment.authority_bearing:
                return segment
        return None

    def request_confirmation(self, call: object) -> str:
        """Record that a human gate fired, and say so as an observation."""
        name = getattr(call, "name", "?")
        self.confirmations.append(str(name))
        return (
            f"{name} requires human confirmation before it runs. It is an "
            "irreversible or outward-facing action, and the gate is in the "
            "executor where no prompt can reach it. Ask the user."
        )

    # -- compaction --------------------------------------------------------

    def over_budget(self) -> bool:
        """Trigger on tokens, not turns. Observation sizes vary hugely."""
        return self.n_tokens > self.max_tokens

    def compact(self, keep_tail: int = COMPACT_KEEP_TAIL) -> CompactionEvent:
        """Drop the middle, keep the ends, carry the facts verbatim."""
        before_tokens = self.n_tokens
        before_segments = len(self.segments)
        pinned = [s for s in self.segments if s.pinned]
        tail = [s for s in self.segments if not s.pinned][-keep_tail:]
        middle = [s for s in self.segments if not s.pinned][:-keep_tail] if tail else []
        summary = Segment(
            Origin.SYSTEM,
            _summarize(middle),
            pinned=True,
            turn=self.turn,
        )
        fact_block = Segment(
            Origin.SYSTEM,
            "Known identifiers (verbatim): "
            + ", ".join(f"{k}" for k in sorted(self.facts)),
            pinned=True,
            turn=self.turn,
        )
        self.segments = [*pinned, summary, fact_block, *tail]
        event = CompactionEvent(
            at_turn=self.turn,
            tokens_before=before_tokens,
            tokens_after=self.n_tokens,
            segments_before=before_segments,
            segments_after=len(self.segments),
            facts_carried=len(self.facts),
        )
        self.compactions.append(event)
        return event

    # -- rendering ---------------------------------------------------------

    def render(self) -> str:
        """The prompt, in a stable order.

        System, then tools, then history. Enforced, because prefix caching
        means an unchanged prefix costs almost nothing to re-prefill and a
        timestamp near the front of the prompt invalidates the cache on every
        single turn.
        """
        return "\n\n".join(f"<{s.origin.value}>{s.text}</{s.origin.value}>"
                           for s in self.segments)

    def prefix_hash(self) -> str:
        """Hash of the pinned prefix. Stable across turns or caching is off."""
        import hashlib

        h = hashlib.sha256()
        for segment in self.segments:
            if not segment.pinned:
                break
            h.update(segment.text.encode("utf-8"))
        return h.hexdigest()[:16]

    def trajectory(self) -> list[dict[str, object]]:
        """The audit log: every action, with the origin that motivated it.

        Without this record you cannot answer the postmortem question, which
        is not "what did it do" but "why did it think it should".
        """
        out: list[dict[str, object]] = []
        for i, segment in enumerate(self.segments):
            if segment.origin is not Origin.MODEL or not segment.tool_name:
                continue
            motivator = next(
                (s for s in reversed(self.segments[:i]) if s.origin is not Origin.MODEL),
                None,
            )
            out.append(
                {
                    "turn": segment.turn,
                    "tool": segment.tool_name,
                    "call_id": segment.call_id,
                    "motivated_by": motivator.origin.value if motivator else "none",
                    "authority_bearing": bool(
                        motivator and motivator.authority_bearing
                    ),
                }
            )
        return out


def _summarize(segments: Sequence[Segment]) -> str:
    """A lossy prose summary of the dropped middle.

    Lossy by construction, and the loss is not uniform. That is why the fact
    block exists next to it: prose is summarized, structured facts are carried
    verbatim.
    """
    if not segments:
        return "(nothing compacted)"
    tools = sorted({s.tool_name for s in segments if s.tool_name})
    return (
        f"[summary of {len(segments)} earlier segments across turns "
        f"{segments[0].turn}-{segments[-1].turn}; tools used: "
        f"{', '.join(tools) or 'none'}. Identifiers are preserved verbatim in "
        "the block below.]"
    )


@dataclass
class ExternalMemory:
    """What does not fit in the window, read back through a tool.

    Unbounded and slow, and it is the only honest answer for a long-running
    task. Files in a scratch directory, rows in a database, documents in the
    Chapter 43 retrieval index — the shape is the same and so is the rule: the
    agent reads it back with a tool call, which means it goes through the
    executor, which means it is subject to the same gates as everything else.
    """

    store: dict[str, str] = field(default_factory=dict)

    def write(self, key: str, value: str) -> str:
        self.store[key] = value
        return f"wrote {len(value)} bytes to {key}"

    def read(self, key: str) -> str:
        if key not in self.store:
            available = ", ".join(sorted(self.store)) or "nothing"
            return f"no such key {key!r}; available keys: {available}"
        return self.store[key]

    def keys(self) -> list[str]:
        return sorted(self.store)


def label(origin: Origin, text: str, **kw: object) -> Segment:
    """Build a labelled segment. The label is yours, not the model's."""
    return Segment(origin, text, **kw)  # type: ignore[arg-type]


def tool_segment(text: str, tool_name: str = "", max_tokens: int = 2000) -> Segment:
    """Tool output, labelled and bounded in one call.

    Both at once on purpose: an unlabelled tool result is a confused deputy
    waiting to happen, and an unbounded one is an attack surface with room for
    an adversary to try many phrasings.
    """
    return Segment(Origin.TOOL, text, tool_name=tool_name).truncated(max_tokens)


def merge_facts(target: Context, facts: Mapping[str, str]) -> Context:
    """Carry structured facts into a context, without touching the prose."""
    target.facts.update(facts)
    return target


def iter_authority(segments: Iterable[Segment]) -> Iterable[Segment]:
    """Only the segments that can motivate a privileged action."""
    return (s for s in segments if s.authority_bearing)
