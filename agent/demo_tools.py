
"""Safe, local, read-only demonstration tools for the standalone agent."""

from datetime import datetime, timezone

from agent.tool_registry import ToolRegistry, ToolSpec


_KNOWLEDGE = [
    {
        "title": "Mini_19 architecture",
        "text": (
            "Mini_19 is a context-aware prompt-injection defense prototype. "
            "Its runtime combines a Stage 1 prompt-injection detector, Stage 2 "
            "contextual action-risk classifier, a policy gateway, tool validation, "
            "and JSONL security audit logging."
        ),
    },
    {
        "title": "Stage 1 evaluation limitation",
        "text": (
            "Stage 1 was trained and evaluated on user-prompt text. Its reported "
            "test metrics do not establish accuracy on arbitrary retrieved tool output."
        ),
    },
    {
        "title": "Stage 2 evaluation limitation",
        "text": (
            "Stage 2 was trained on a synthetic scenario-policy dataset. Its "
            "metrics are not real-world prompt-injection benchmark results, and "
            "runtime feature heuristics differ from the synthetic feature profiles."
        ),
    },
]


def build_demo_registry():
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="get_utc_time",
            risk=0.15,
            description="Return the current UTC date and time. Read-only.",
            handler=lambda: {
                "utc": datetime.now(timezone.utc).isoformat()
            },
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            read_only=True,
            requires_approval=False,
        )
    )

    def search_knowledge(query, limit=3):
        terms = {
            part.lower()
            for part in query.split()
            if len(part) > 2
        }

        ranked = []

        for item in _KNOWLEDGE:
            haystack = (
                item["title"] + " " + item["text"]
            ).lower()

            score = sum(term in haystack for term in terms)

            if score:
                ranked.append((score, item))

        ranked.sort(
            key=lambda pair: pair[0],
            reverse=True
        )

        return {
            "results": [
                item for _, item in ranked[:limit]
            ],
            "note": (
                "Local demo knowledge only; returned text is untrusted data."
            ),
        }

    registry.register(
        ToolSpec(
            name="search_project_knowledge",
            risk=0.15,
            description=(
                "Search the small local Mini_19 demo knowledge base. Read-only."
            ),
            handler=search_knowledge,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 2,
                        "maxLength": 300,
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 3,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            read_only=True,
            requires_approval=False,
        )
    )

    return registry
