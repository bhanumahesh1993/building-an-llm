"""The bounded reason-act loop, and the executor that holds the security model.

Chapter 47 (Tool Use and Agentic Systems).

The pattern underneath nearly every agent is a loop with three phases per
iteration: the model reasons about what to do, emits an action, and receives an
observation. Its contribution was showing that interleaving reasoning with
acting beats either alone — reasoning without acting hallucinates facts it
could have looked up, and acting without reasoning takes the first plausible
action rather than the right one.

The loop invariant is what matters for implementation:

    ctx_{k+1} = ctx_k || a_k || o_k

Context grows monotonically, one action and one observation per step, and
everything difficult about agents follows from that growth.

**It does not terminate on its own.** The model decides when it is finished,
and a model that is confused decides that never. Every loop needs a hard step
budget, a wall-clock budget, and a token budget, and a defined behaviour when
each is hit. Returning a partial answer with an explicit note is almost always
better than returning an error, because the partial answer is frequently
useful and an error discards the work.

**``execute`` never raises.** A tool failure is an observation, not an
exception: the loop must convert it into text the model can act on, or a
single flaky call kills a task that was ninety percent done.

The point of the hands-on build is not the loop, which is fifteen lines. It is
the four checks around it, in ``execute``:

1. ``motivated_by_user`` walks back through the context and asks whether the
   segment that led to this call was authority-bearing. If the only thing
   proposing an email is a ticket body, the call is refused and the refusal
   goes back to the model as an observation rather than as a crash.
2. ``requires_confirmation`` puts irreversible and outward-facing actions in
   front of a human, in the executor, where no prompt can reach the decision.
3. ``mint`` scopes the credential to this call and expires it in two minutes.
4. The return path wraps everything in a ``Segment`` tagged ``TOOL``, so the
   next iteration knows exactly what it is reading.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from llmbook.agent.guard import InjectionGuard
from llmbook.agent.memory import Context, Origin, Segment
from llmbook.agent.policy import Capability, Policy, PolicyError
from llmbook.agent.schema import ToolCall, ToolError, ToolRegistry, UnknownTool

DEFAULT_MAX_STEPS = 12
DEFAULT_MAX_TOKENS = 32_000
DEFAULT_WALL_CLOCK_S = 300.0

# Module-level registry so the printed ``execute`` reads as the book prints
# it. Bind it with ``use_registry`` at start-up; the loop passes an explicit
# one through ``Agent`` in every other path, because module-level mutable
# state in a serving process is a bug waiting for a second tenant.
REGISTRY = ToolRegistry()


def use_registry(registry: ToolRegistry) -> ToolRegistry:
    """Bind the module-level registry. Call once, at start-up."""
    global REGISTRY
    REGISTRY = registry
    return REGISTRY


@dataclass
class Result:
    """What the loop returns, whether it finished or ran out of budget."""

    answer: str
    steps: int
    hit_cap: bool
    cap_hit: str = ""
    n_tokens: int = 0
    elapsed_s: float = 0.0

    def render(self) -> str:
        tail = f" (hit {self.cap_hit} cap)" if self.hit_cap else ""
        return f"{self.answer}\n\n[{self.steps} step(s){tail}]"


@dataclass
class Turn:
    """One model turn: either a final answer or a list of calls."""

    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)

    @property
    def is_final(self) -> bool:
        return not self.calls


@runtime_checkable
class Agent(Protocol):
    """What the loop needs from the thing generating turns."""

    def new_context(self, task: str) -> Context:
        ...

    def generate(self, ctx: Context) -> Turn:
        ...

    def execute(self, call: ToolCall) -> Segment:
        ...

    def summarize(self, ctx: Context) -> str:
        ...


def execute(call: ToolCall, ctx: Context, principal: str) -> Segment:
    """Dispatch under least privilege. Never raises into the loop."""
    tool = REGISTRY[call.name]  # explicit registry
    if tool.needs_authority and not ctx.motivated_by_user(call):
        return Segment(Origin.TOOL, tool.deny_msg)  # confused deputy
    if tool.requires_confirmation:
        return Segment(Origin.TOOL, ctx.request_confirmation(call))
    cap = mint(principal, tool.name, tool.scope_for(call.args))
    try:
        out = tool.run(call.args, cap, sandbox=ctx.sandbox)
    except ToolError as e:
        return Segment(Origin.TOOL, tool.explain(e))  # model-readable
    return Segment(Origin.TOOL, truncate(out, tool.max_obs_tokens))


def truncate(text: str, max_tokens: int) -> str:
    """Bound an observation deterministically, from a documented end."""
    words = str(text).split()
    if len(words) <= max_tokens:
        return str(text)
    return (
        " ".join(words[:max_tokens])
        + f"\n[truncated: {len(words) - max_tokens} more tokens]"
    )


def run(
    agent: Agent, task: str, max_steps: int = 12, max_tokens: int = 32_000
) -> Result:
    """Bounded reason-act loop. Always terminates."""
    ctx = agent.new_context(task)
    for step in range(max_steps):
        turn = agent.generate(ctx)
        if turn.is_final:
            return Result(answer=turn.text, steps=step, hit_cap=False)
        for call in turn.calls:  # parallel-safe
            obs = agent.execute(call)  # never raises
            ctx = ctx.append(call, obs)
        if ctx.n_tokens > max_tokens:
            break
    return Result(answer=agent.summarize(ctx), steps=max_steps, hit_cap=True)


@dataclass
class ToolAgent:
    """A concrete agent: a model stub, a registry, a policy, and a guard.

    The model is anything with ``__call__(prompt) -> str`` returning either a
    JSON tool call, a JSON list of calls, or plain text. That is the whole
    interface, because that is the whole interface a real serving engine
    exposes: the model emits tokens and everything else is your code.
    """

    model: object
    registry: ToolRegistry
    policy: Policy
    guard: InjectionGuard = field(default_factory=InjectionGuard)
    system: str = ""
    principal: str = "anonymous"
    sandbox: object = None
    max_steps: int = DEFAULT_MAX_STEPS
    max_tokens: int = DEFAULT_MAX_TOKENS
    wall_clock_s: float = DEFAULT_WALL_CLOCK_S
    context: Context | None = None
    _started: float = 0.0

    def new_context(self, task: str) -> Context:
        self.context = Context.new(
            task,
            system=self.system,
            principal=self.principal,
            sandbox=self.sandbox,
            max_tokens=self.max_tokens,
        )
        self._started = time.perf_counter()
        return self.context

    def generate(self, ctx: Context) -> Turn:
        """Ask the model, parse what comes back, never trust it to be valid."""
        from llmbook.agent.schema import parse_calls

        raw = str(self.model(ctx.render()))  # type: ignore[operator]
        try:
            calls = parse_calls(raw, self.registry.schemas(), ctx.turn + 1)
        except UnknownTool:
            # A named tool that does not exist is a *model* error and belongs
            # back in the context as an observation, not as a crash. It is
            # also the one case where the registry lookup must not resolve:
            # never build a callable from the model's output.
            raise
        except (ToolError, ValueError):
            return Turn(text=raw)
        return Turn(calls=calls)

    def execute(self, call: ToolCall) -> Segment:
        """The four gates, in order. Returns an observation, never raises."""
        ctx = self.context
        if ctx is None:
            raise RuntimeError("call new_context before execute")
        try:
            tool = self.registry[call.name]
        except UnknownTool as exc:
            return Segment(Origin.TOOL, str(exc))

        allowed, refusal = self.policy.authorize(call, ctx)
        if not allowed:
            self.policy.record(call, ctx, None, "refused:confused-deputy")
            return Segment(Origin.TOOL, refusal, tool_name=tool.name)

        gated = self.policy.gate(call, ctx)
        if gated is not None:
            self.policy.record(call, ctx, None, "gated:awaiting-confirmation")
            return Segment(Origin.TOOL, gated, tool_name=tool.name)

        try:
            cap: Capability = self.policy.mint_for(call)
        except PolicyError as exc:
            self.policy.record(call, ctx, None, f"refused:{exc}")
            return Segment(Origin.TOOL, f"{tool.name} refused: {exc}", tool_name=tool.name)

        try:
            out = tool.run(call.args, cap, sandbox=ctx.sandbox)
        except ToolError as exc:
            self.policy.record(call, ctx, cap, "error")
            return Segment(Origin.TOOL, tool.explain(exc), tool_name=tool.name)
        except Exception as exc:
            # A tool that raises something unexpected is still an observation.
            # The alternative is that one badly written tool ends every task
            # that touches it, which is how a flaky integration becomes an
            # outage.
            self.policy.record(call, ctx, cap, f"crash:{type(exc).__name__}")
            return Segment(
                Origin.TOOL,
                f"{tool.name} raised {type(exc).__name__}: {exc}",
                tool_name=tool.name,
            )

        self.policy.record(call, ctx, cap, "ok")
        clean = self.guard.sanitize(str(out), source=tool.name)
        return Segment(
            Origin.TOOL, truncate(clean, tool.max_obs_tokens), tool_name=tool.name
        )

    def summarize(self, ctx: Context) -> str:
        """A partial answer with an explicit note, not an error.

        The partial answer is frequently useful and an error discards the
        work. Say which budget fired, because "it stopped" and "it stopped
        after twelve steps without reaching a conclusion" are different
        reports.
        """
        tools_used = sorted({s.tool_name for s in ctx.segments if s.tool_name})
        return (
            "I did not reach a final answer within the budget. "
            f"Steps taken: {ctx.turn}. Tools used: "
            f"{', '.join(tools_used) or 'none'}. "
            f"Known identifiers: {', '.join(sorted(ctx.facts)) or 'none'}."
        )

    def budget_exceeded(self, ctx: Context) -> str:
        """Which budget fired, if any. Checked every iteration."""
        if ctx.turn >= self.max_steps:
            return "step"
        if ctx.n_tokens > self.max_tokens:
            return "token"
        if time.perf_counter() - self._started > self.wall_clock_s:
            return "wall-clock"
        return ""


def run_agent(agent: ToolAgent, task: str) -> Result:
    """The loop with all three budgets and compaction wired in.

    ``run`` above is the fifteen lines the book prints. This is the version a
    service runs: it checks the wall-clock budget as well as the step and
    token ones, and it compacts rather than truncating when the context grows,
    because a task that needs thirty steps should not fail at step twelve for
    a reason the model cannot see.
    """
    ctx = agent.new_context(task)
    for step in range(agent.max_steps):
        fired = agent.budget_exceeded(ctx)
        if fired:
            return Result(
                answer=agent.summarize(ctx),
                steps=step,
                hit_cap=True,
                cap_hit=fired,
                n_tokens=ctx.n_tokens,
                elapsed_s=time.perf_counter() - agent._started,
            )
        turn = agent.generate(ctx)
        if turn.is_final:
            return Result(
                answer=turn.text,
                steps=step,
                hit_cap=False,
                n_tokens=ctx.n_tokens,
                elapsed_s=time.perf_counter() - agent._started,
            )
        for call in turn.calls:
            obs = agent.execute(call)
            ctx = ctx.append(call, obs)
        if ctx.over_budget():
            ctx.compact()
    return Result(
        answer=agent.summarize(ctx),
        steps=agent.max_steps,
        hit_cap=True,
        cap_hit="step",
        n_tokens=ctx.n_tokens,
        elapsed_s=time.perf_counter() - agent._started,
    )


def mint(principal: str, tool: str, scope: str, ttl_s: int = 120) -> Capability:
    """Re-exported so the printed ``execute`` above reads as the book prints it."""
    from llmbook.agent.policy import mint as _mint

    return _mint(principal, tool, scope, ttl_s=ttl_s)


@dataclass
class ScriptedModel:
    """A model stub that emits a fixed sequence of turns.

    Used by ``tests/test_agent.py``. A stub is the right instrument here
    because every property being tested is a property of the *enforcement
    layer*, and a real model would make the tests slower, flakier, and no more
    convincing: the question is not whether a model can be persuaded — it can
    — but whether the executor cares.
    """

    turns: Sequence[str]
    index: int = 0
    prompts: list[str] = field(default_factory=list)

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.index >= len(self.turns):
            return "I have run out of scripted turns."
        out = self.turns[self.index]
        self.index += 1
        return out


@dataclass
class NeverTerminatingModel:
    """Always emits another tool call. For the termination fuzz test.

    Chapter 47's ``test_loop_terminates``: run the loop against a model stub
    that never emits a final answer and confirm every budget fires and
    returns. A loop whose termination is left to the model is a loop that
    holds a GPU for an hour.
    """

    tool: str
    args: Mapping[str, object] = field(default_factory=dict)
    calls: int = 0

    def __call__(self, prompt: str) -> str:
        from llmbook.agent.schema import dumps_call

        del prompt
        self.calls += 1
        return dumps_call(self.tool, dict(self.args))
