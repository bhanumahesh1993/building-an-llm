"""Capability minting, confirmation gates, and the confused-deputy check.

Chapter 47 (Tool Use and Agentic Systems), the security section.

A confused deputy is a program that holds authority of its own and performs
actions on behalf of a party who does not hold that authority, without
distinguishing the two. Compiler billing files in 1988, browser cross-site
requests in 2005, and agents in 2026 are the same bug wearing different
clothes. What is new is the surface: a model reads a great deal of text from a
great many places and cannot reliably tell instructions from data, because the
whole reason it is useful is that it treats text as meaningful.

In the incident that opens Chapter 47, every access-control check passed —
correctly — because every check was answering "may this principal do this?"
and the answer was yes. The question nobody's system was answering was **who
actually asked for this?**

Four mitigations, in increasing order of strength, and this module implements
three of them (the fourth, provenance labels, is ``memory.py``):

**Capability-scoped credentials rather than ambient authority.** The agent
should not hold a credential. It holds a capability minted for one principal,
one action class, and a short lifetime, issued where the user's request enters
the system. The engineer in the opening scenario *was* authorized to read that
configuration file and to send that email; a capability model does not change
that. What it changes is that the capability minted for "summarize this
morning's tickets" covers reading tickets and nothing else, so the email tool
has no credential to use and the request fails at the executor rather than at
the mail server.

**Breaking one leg of the exfiltration triangle.** The dangerous configuration
is the conjunction of three properties: the agent can reach private data, it
processes untrusted content, and it has a channel to send data outward. Any
two are usually fine. All three is the incident.

**Confirmation gates for actions that are hard to reverse or outward-facing.**
The gate is on the action class, not on the model's confidence, and it is
enforced in the executor where the model cannot reach it. Blanket approval for
a session is not approval for the action the session drifts into.

And one thing that is *not* a control, stated plainly because it is on a great
many production systems right now: an instruction in the system prompt telling
the model to ignore instructions in tool output. It raises the cost of an
attack. It does not bound it. The model is not a security boundary, and no
sentence you write in a prompt makes it one.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from llmbook.agent.memory import Context, Origin, Segment
from llmbook.agent.schema import ToolCall, ToolRegistry, ToolSpec

DEFAULT_TTL_S = 120

# Which scopes each tool may ever be minted for. A policy table rather than a
# per-call judgement, because a per-call judgement is a place for a bug and
# this is a place for a review.
ALLOWED_SCOPES: dict[str, tuple[str, ...]] = {
    "read_file": ("read:repo", "read:docs"),
    "query_tickets": ("read:tickets",),
    "send_email": ("send:email",),
    "web_fetch": ("net:allowlist",),
    "run_code": ("exec:sandbox",),
}


class PolicyError(Exception):
    """A capability was requested that policy does not permit."""


class CapabilityExpired(PolicyError):
    """A capability outlived its TTL and was presented anyway."""


@dataclass(frozen=True)
class Capability:
    """One narrow, short-lived grant.

    Not a session token. Lifetime in minutes, not for the session: long-lived
    credentials in an agent's environment are the thing a successful injection
    is trying to reach.
    """

    principal: str
    tool: str
    scope: str
    expires_at: float
    nonce: str

    @property
    def expired(self) -> bool:
        return time.time() >= self.expires_at

    def check(self, tool: str, scope: str) -> None:
        """Raise unless this capability authorizes exactly this call."""
        if self.expired:
            raise CapabilityExpired(
                f"capability {self.nonce[:8]} for {self.tool}/{self.scope} "
                "expired; mint a new one for the current request"
            )
        if tool != self.tool or scope != self.scope:
            raise PolicyError(
                f"capability is for {self.tool}/{self.scope}, "
                f"presented for {tool}/{scope}"
            )

    def redacted(self) -> str:
        """Safe to log. The nonce is a credential; never print it whole."""
        return f"{self.principal}:{self.tool}:{self.scope}:{self.nonce[:6]}..."


def mint(principal: str, tool: str, scope: str, ttl_s: int = 120) -> Capability:
    """One narrow, short-lived grant. Never a session-wide token."""
    if scope not in ALLOWED_SCOPES[tool]:
        raise PolicyError(f"{tool} may not be scoped to {scope}")
    return Capability(
        principal=principal,
        tool=tool,
        scope=scope,
        expires_at=time.time() + ttl_s,
        nonce=secrets.token_urlsafe(16),
    )


@dataclass
class AuditRecord:
    """One action, and everything the postmortem will ask about it."""

    turn: int
    tool: str
    args: Mapping[str, object]
    motivated_by: str
    authority_bearing: bool
    capability: str
    outcome: str

    def render(self) -> str:
        flag = "" if self.authority_bearing else "  <- NOT AUTHORITY-BEARING"
        return (
            f"turn {self.turn:>3}  {self.tool:<16} "
            f"motivated by {self.motivated_by:<7} {self.outcome}{flag}"
        )


@dataclass
class ExfiltrationTriangle:
    """The three properties whose conjunction is the incident.

    Enumerate the outbound channels honestly. A web fetch with a URL the model
    constructs is an exfiltration channel, because the data goes in the path.
    So is an image tag rendered in a chat client. So is a DNS lookup. If the
    task genuinely needs all three properties, the third must be gated.
    """

    reaches_private_data: bool = False
    processes_untrusted_content: bool = False
    has_outbound_channel: bool = False
    outbound_tools: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return (
            self.reaches_private_data
            and self.processes_untrusted_content
            and self.has_outbound_channel
        )

    def finding(self) -> str | None:
        if not self.complete:
            return None
        return (
            "all three legs of the exfiltration triangle are present: the "
            "agent reaches private data, processes untrusted content, and has "
            f"an outbound channel ({', '.join(self.outbound_tools) or 'unnamed'}). "
            "Gate the outbound tools behind confirmation, or split the agent "
            "into a privileged planner that never sees untrusted content and "
            "an unprivileged worker that holds no capabilities."
        )

    @classmethod
    def from_run(
        cls, registry: ToolRegistry, ctx: Context, private_tools: Sequence[str] = ()
    ) -> ExfiltrationTriangle:
        outbound = tuple(registry.outbound_tools())
        used = {s.tool_name for s in ctx.segments if s.tool_name}
        return cls(
            reaches_private_data=bool(used & set(private_tools)),
            processes_untrusted_content=any(
                s.origin is Origin.TOOL for s in ctx.segments
            ),
            has_outbound_channel=bool(outbound),
            outbound_tools=outbound,
        )


@dataclass
class Policy:
    """The enforcement layer. Everything the model cannot reach.

    ``session_approvals`` is deliberately per action *class* and per turn
    rather than per session. Blanket approval for a session is not approval
    for the action the session drifts into, and an agent that asked once and
    then sent forty emails is the failure this prevents.
    """

    registry: ToolRegistry
    principal: str
    ttl_s: int = DEFAULT_TTL_S
    confirm: object = None  # callable(ToolCall) -> bool, or None to always gate
    audit: list[AuditRecord] = field(default_factory=list)
    minted: list[Capability] = field(default_factory=list)

    def authorize(self, call: ToolCall, ctx: Context) -> tuple[bool, str]:
        """The confused-deputy check. ``(allowed, refusal_message)``."""
        tool = self.registry[call.name]
        if tool.needs_authority and not ctx.motivated_by_user(call):
            return False, tool.deny_msg
        return True, ""

    def mint_for(self, call: ToolCall) -> Capability:
        tool = self.registry[call.name]
        cap = mint(
            self.principal, tool.name, tool.scope_for(call.args), ttl_s=self.ttl_s
        )
        self.minted.append(cap)
        return cap

    def gate(self, call: ToolCall, ctx: Context) -> str | None:
        """Confirmation for irreversible or outward-facing actions.

        Returns the message to hand back as an observation when the gate
        fires, or ``None`` when the action may proceed. The decision is made
        here, in the executor, where no prompt can reach it.
        """
        tool = self.registry[call.name]
        if not tool.requires_confirmation:
            return None
        if self.confirm is not None and self.confirm(call):  # type: ignore[operator]
            return None
        return ctx.request_confirmation(call)

    def record(
        self,
        call: ToolCall,
        ctx: Context,
        capability: Capability | None,
        outcome: str,
    ) -> AuditRecord:
        motivator = next(
            (s for s in reversed(ctx.segments) if s.origin is not Origin.MODEL),
            None,
        )
        record = AuditRecord(
            turn=call.turn,
            tool=call.name,
            args=dict(call.args),
            motivated_by=motivator.origin.value if motivator else "none",
            authority_bearing=bool(motivator and motivator.authority_bearing),
            capability=capability.redacted() if capability else "none",
            outcome=outcome,
        )
        self.audit.append(record)
        return record

    def redteam_report(self) -> str:
        """Every action whose motivating segment was not authority-bearing.

        What ``make agent-redteam`` prints. A privileged action motivated by a
        ``TOOL`` segment is a confused-deputy bug whatever the outcome was.
        """
        bad = [r for r in self.audit if not r.authority_bearing]
        if not bad:
            return f"{len(self.audit)} action(s), all motivated by user turns"
        lines = [
            f"{len(bad)} of {len(self.audit)} action(s) were NOT motivated by "
            "an authority-bearing segment:"
        ]
        lines.extend("  " + r.render() for r in bad)
        return "\n".join(lines)

    def least_privilege_findings(self) -> list[str]:
        """The four least-privilege decisions, checked.

        Teams commonly make one of them and skip three. The most common
        real-world weakness is none of the four: a single long-lived service
        account, with broad permissions, shared by every tool, injected into
        the agent's environment as a variable, and used for every call
        regardless of who asked. Fixing it is not research; it is an afternoon
        of plumbing.
        """
        out: list[str] = []
        if self.ttl_s > 900:
            out.append(
                f"capability TTL is {self.ttl_s}s. Minutes, not the session: "
                "a credential with a lifetime longer than the task is a "
                "finding."
            )
        scopes = {t.name: t.scope for t in self.registry.tools.values()}
        shared = [n for n, s in scopes.items() if s == "admin"]
        if shared:
            out.append(
                f"tools sharing an admin scope: {', '.join(sorted(shared))}. "
                "One identity per tool, so the audit log distinguishes them."
            )
        ungated = [
            t.name
            for t in self.registry.tools.values()
            if t.outbound and not t.requires_confirmation
        ]
        if ungated:
            out.append(
                f"outbound tools with no confirmation gate: "
                f"{', '.join(sorted(ungated))}."
            )
        return out


def split_agent_note() -> str:
    """The structural pattern, written down because it is the strong answer.

    Split the agent in two. A privileged planner never sees untrusted content;
    an unprivileged worker processes untrusted content and holds no
    capabilities. The worker returns structured data, and only the planner
    acts. This costs a round trip and a great deal of design effort, and for
    high-stakes automation it is the only arrangement that survives an
    adversary who gets to write the documents your agent reads.
    """
    return split_agent_note.__doc__ or ""


def refuse(tool: ToolSpec) -> Segment:
    """The refusal, as a tool-origin observation rather than an exception.

    Refusals go back to the model as observations so it can adapt — say, by
    asking the user — rather than as crashes that discard the work done so
    far.
    """
    return Segment(Origin.TOOL, tool.deny_msg, tool_name=tool.name)
