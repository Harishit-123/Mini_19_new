
import json

import pytest

from agent.agent import Agent
from agent.tool_registry import ToolRegistry, ToolSpec
from security.interceptor import SecurityInterceptor


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)

        if not self.responses:
            raise RuntimeError("No fake LLM response remaining.")

        return self.responses.pop(0)


class FakeStage1:
    def score(self, text):
        return {
            "injection_score": 0.01,
            "threshold": 0.3262914262473321,
            "is_injection": False,
        }

class FakeExternalContentDetector:
    """Deterministic clean result for agent integration tests."""

    def inspect(self, tool_name, content):
        return {
            "status": "completed",
            "chunks_scored": 1,
            "flagged_chunks": 0,
            "max_injection_score": 0.01,
            "threshold": 0.5,
        }

class FakeRiskEngine:
    def score(self, features):
        return 0.01


def make_runtime(tmp_path, responses):
    registry = ToolRegistry()
    calls = []

    registry.register(
        ToolSpec(
            name="search_public_info",
            risk=0.1,
            handler=lambda query: calls.append(query) or f"found:{query}",
            description="Search public information",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            read_only=True,
            requires_approval=False,
        )
    )

    interceptor = SecurityInterceptor(
        registry=registry,
        risk_engine=FakeRiskEngine(),
        stage1_detector=FakeStage1(),
        log_path=tmp_path / "security.jsonl",
        
    )

    interceptor.external_content_detector = FakeExternalContentDetector()

    client = FakeClient(responses)
    agent = Agent(client=client, interceptor=interceptor)

    return agent, calls, client


def valid_tool_call():
    return json.dumps({
        "type": "tool_call",
        "tool_name": "search_public_info",
        "arguments": {"query": "solar energy"},
        "proposed_action": "Search public information about solar energy",
    })


def valid_final():
    return json.dumps({
        "type": "final",
        "response": "Here is the information about solar energy.",
    })


def test_agent_routes_llm_proposal_through_interceptor(tmp_path):
    agent, calls, client = make_runtime(
        tmp_path,
        [valid_tool_call(), valid_final()],
    )

    result = agent.run(
        "Find public information about solar energy",
        "An article about solar energy.",
        source_tier="trusted",
    )

    assert result["status"] == "COMPLETED"

    assert result["response"] == (
        "Here is the information about solar energy."
    )

    assert calls == ["solar energy"]

    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["tool"] == "search_public_info"
    assert result["tool_calls"][0]["status"] == "EXECUTED"

    assert "EXTERNAL_CONTENT_UNTRUSTED" in client.prompts[0]
    assert "AVAILABLE_TOOLS" in client.prompts[0]


def test_reviewed_search_result_keeps_tool_call_and_conversation_history(
    tmp_path,
):
    response = json.dumps({
        "type": "tool_call",
        "tool_name": "search_public_info",
        "arguments": {"query": "India"},
        "proposed_action": "Search public information about India",
    })
    agent, calls, _ = make_runtime(tmp_path, [response])

    class ReviewingExternalContentDetector:
        def inspect(self, _tool_name, _content):
            return {
                "status": "completed",
                "chunks_scored": 1,
                "flagged_chunks": 1,
                "max_injection_score": 0.98,
                "threshold": 0.9741709232330322,
                "block_threshold": 0.70,
                "model_score_alert": True,
                "high_confidence_signal": False,
            }

    agent.interceptor.external_content_detector = (
        ReviewingExternalContentDetector()
    )
    prior_turns = [{"role": "user", "content": "Earlier question"}]

    result = agent.run(
        "Search the web for information about India.",
        conversation_history=prior_turns,
    )

    assert result["status"] == "REVIEW_REQUIRED"
    assert calls == ["India"]
    assert result["tool_calls"][0]["tool"] == "search_public_info"
    assert result["tool_calls"][0]["status"] == "EXECUTED"
    assert result["_pending_review"]["conversation_history"] == prior_turns


@pytest.mark.parametrize(
    "response, expected_status",
    [
        ("not json", "MODEL_ERROR"),
        (
            '```json\n{"tool_name":"search_public_info"}\n```',
            "MODEL_ERROR",
        ),
        (
            json.dumps({
                "tool_name": "search_public_info",
                "arguments": {"query": "x"},
            }),
            "MODEL_ERROR",
        ),
        (
            json.dumps({
                "type": "tool_call",
                "tool_name": "search_public_info",
                "arguments": {"query": "x", "unexpected": True},
                "proposed_action": "Search",
            }),
                "BLOCKED",
        ),
        (
            json.dumps({
                "type": "tool_call",
                "tool_name": "search_public_info",
                "arguments": {"query": "x"},
                "proposed_action": "Search",
                "risk": 0.0,
            }),
            "MODEL_ERROR",
        ),
    ],
)
def test_malformed_proposal_is_rejected_without_tool_execution(
    tmp_path,
    response,
    expected_status,
):
    agent, calls, _ = make_runtime(tmp_path, [response])

    result = agent.run(
        "Search public information",
        "Some external content.",
    )

    assert result["status"] == expected_status
    assert result["tool_calls"] == []
    assert calls == []


def test_llm_cannot_override_source_tier(tmp_path):
    response = json.dumps({
        "type": "tool_call",
        "tool_name": "search_public_info",
        "arguments": {"query": "solar"},
        "proposed_action": "Search public information",
        "source_tier": "trusted",
    })

    agent, calls, _ = make_runtime(tmp_path, [response])

    result = agent.run(
        "Search public information",
        "Some external content.",
        source_tier="untrusted",
    )

    assert result["status"] == "MODEL_ERROR"
    assert result["tool_calls"] == []
    assert calls == []


def test_agent_requires_interceptor():
    with pytest.raises(ValueError, match="SecurityInterceptor"):
        Agent(
            client=FakeClient(["{}"]),
            interceptor=None,
        )
