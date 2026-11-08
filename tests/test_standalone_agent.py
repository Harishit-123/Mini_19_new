
import json

from agent.agent import Agent
from agent.tool_registry import ToolRegistry, ToolSpec


class FakeClient:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    def generate(self, prompt):
        if not self.outputs:
            raise RuntimeError("No fake LLM response remaining.")
        return self.outputs.pop(0)


class AlwaysCleanDetector:
    def inspect(self, tool_name, content):
        return {
            "status": "completed",
            "chunks_scored": 1,
            "flagged_chunks": 0,
            "max_injection_score": 0.01,
            "threshold": 0.5,
        }


class FakeInterceptor:
    def __init__(self, registry, result="ok", error=None, detector=None):
        self.registry = registry
        self.result = result
        self.error = error
        self.calls = []
        self.external_content_detector = detector or AlwaysCleanDetector()

    def execute(self, tool_name, arguments, **kwargs):
        self.calls.append((tool_name, arguments, kwargs))

        if self.error:
            raise self.error

        return self.result


def registry():
    r = ToolRegistry()

    r.register(ToolSpec(
        name="read_item",
        risk=0.15,
        description="Read a demo item.",
        handler=lambda: "unused",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    ))

    return r


def test_agent_can_call_tool_then_return_final():
    outputs = [
        json.dumps({
            "type": "tool_call",
            "tool_name": "read_item",
            "arguments": {},
            "proposed_action": "Read item",
        }),
        json.dumps({
            "type": "final",
            "response": "Here is the answer.",
        }),
    ]

    interceptor = FakeInterceptor(
        registry(),
        result={"item": "data"},
    )

    # Read-only authorization is configured by the interceptor,
    # not supplied by the Agent.
    agent = Agent(
        FakeClient(outputs),
        interceptor,
    )

    result = agent.run("Read the item")

    assert result["status"] == "COMPLETED"
    assert result["response"] == "Here is the answer."
    assert len(interceptor.calls) == 1

    tool_name, arguments, kwargs = interceptor.calls[0]

    assert tool_name == "read_item"
    assert arguments == {}
    assert "trusted_read_only" not in kwargs
    assert kwargs["source_tier"] == "unknown"


def test_agent_reports_policy_block_without_claiming_execution():
    output = json.dumps({
        "type": "tool_call",
        "tool_name": "read_item",
        "arguments": {},
        "proposed_action": "Read item",
    })

    interceptor = FakeInterceptor(
        registry(),
        error=PermissionError("Not executed: BLOCK"),
    )

    agent = Agent(FakeClient([output]), interceptor)

    result = agent.run("Read the item")

    assert result["status"] == "BLOCKED"
    assert result["tool_calls"] == []
    assert len(interceptor.calls) == 1


def test_agent_rejects_unregistered_tool():
    output = json.dumps({
        "type": "tool_call",
        "tool_name": "invented_tool",
        "arguments": {},
        "proposed_action": "Do something",
    })

    interceptor = FakeInterceptor(registry())

    agent = Agent(
        FakeClient([output]),
        interceptor,
    )

    result = agent.run("Do something")

    assert result["status"] == "BLOCKED"
    assert interceptor.calls == []
