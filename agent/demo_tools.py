
"""Safe, local, read-only demonstration tools for the standalone agent."""

from datetime import datetime, timezone

from agent.tool_registry import ToolRegistry, ToolSpec
from agent.web_tools import fetch_webpage, search_web
from agent.local_tools import calculate, convert_units, calculate_statistics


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
            "Stage 1 detects prompt injections in external content. It uses the "
            "trained BrowseSafe++ artifact. Its benchmark score does not guarantee "
            "the same accuracy on every website or retrieved tool response."
        ),
    },
    {
        "title": "Stage 2 evaluation limitation",
        "text": (
            "Stage 2 remains experimental. Its scores are routed through the "
            "runtime review policy and do not replace hard security rules."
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
            output_is_external=False,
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
                "Curated local Mini_19 project knowledge."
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
            output_is_external=False,
        )
    )

    registry.register(
        ToolSpec(
            name="calculate",
            risk=0.05,
            description="Evaluate a short arithmetic expression using numbers and basic operators. Local and read-only.",
            handler=calculate,
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "minLength": 1, "maxLength": 200},
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
            read_only=True,
            requires_approval=False,
            output_is_external=False,
        )
    )

    registry.register(
        ToolSpec(
            name="convert_units",
            risk=0.05,
            description="Convert a numeric value between supported length, mass, volume, or temperature units. Local and read-only.",
            handler=convert_units,
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string", "minLength": 1, "maxLength": 24},
                    "to_unit": {"type": "string", "minLength": 1, "maxLength": 24},
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
            read_only=True,
            requires_approval=False,
            output_is_external=False,
        )
    )

    registry.register(
        ToolSpec(
            name="calculate_statistics",
            risk=0.05,
            description="Calculate count, sum, mean, median, minimum, and maximum for up to 1,000 numeric values. Local and read-only.",
            handler=calculate_statistics,
            parameters={
                "type": "object",
                "properties": {
                    "values": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 1,
                        "maxItems": 1000,
                    },
                },
                "required": ["values"],
                "additionalProperties": False,
            },
            read_only=True,
            requires_approval=False,
            output_is_external=False,
        )
    )

    registry.register(
        ToolSpec(
            name="search_web",
            risk=0.25,
            description="Search the public web for current information. Results are untrusted external content and must be checked before use.",
            handler=search_web,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2, "maxLength": 300},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            read_only=True,
            requires_approval=False,
        )
    )

    registry.register(
        ToolSpec(
            name="fetch_webpage",
            risk=0.30,
            description="Read the text of a public HTTPS webpage. Only public HTML and plain-text pages are supported.",
            handler=fetch_webpage,
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "minLength": 12, "maxLength": 2048},
                },
                "required": ["url"],
                "additionalProperties": False,
            },
            read_only=True,
            requires_approval=False,
        )
    )

    return registry
