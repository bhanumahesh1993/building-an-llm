"""The tool-calling loop. Part III, Chapter 47.

Two properties: a malformed call must be rejected before it reaches a tool,
and the loop must terminate. An agent that runs until it runs out of money is
not an agent, it is an outage.
"""

from __future__ import annotations

import pytest

from llmbook.agent.loop import (
    NeverTerminatingModel,
    Policy,
    ScriptedModel,
    ToolAgent,
    run_agent,
)
from llmbook.agent.tools import demo_registry, lint_descriptions


def build(model: object) -> ToolAgent:
    registry, _ = demo_registry()
    return ToolAgent(
        model=model,
        registry=registry,
        policy=Policy(registry=registry, principal="tester"),
    )


def test_loop_terminates_on_a_step_budget() -> None:
    """The property that separates an agent from an outage."""
    agent = build(NeverTerminatingModel(tool="query_tickets"))
    result = run_agent(agent, "loop forever please")
    assert result.hit_cap is True
    assert result.cap_hit, "the result must say which cap stopped it"
    assert result.steps < 1000


def test_a_scripted_answer_terminates_normally() -> None:
    agent = build(ScriptedModel(turns=["The ticket describes a crash."]))
    result = run_agent(agent, "summarize ticket 1")
    assert result.hit_cap is False
    assert result.answer


def test_registry_is_lintable() -> None:
    """A tool the model cannot understand is a tool it will misuse."""
    registry, _ = demo_registry()
    problems = lint_descriptions(registry)
    assert isinstance(problems, list)


def test_unknown_tool_is_rejected() -> None:
    """The model can ask for anything; the registry decides."""
    from llmbook.agent.loop import UnknownTool, use_registry

    registry, _ = demo_registry()
    assert "definitely_not_a_tool" not in registry.tools
    with pytest.raises((UnknownTool, KeyError)):
        use_registry(registry).tools["definitely_not_a_tool"]
