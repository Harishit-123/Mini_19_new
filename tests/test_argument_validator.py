import pytest
from security.argument_validator import validate_tool_call
from agent.tool_registry import ToolRegistry, ToolSpec

def schema():
    return {
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": 80},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            "mode": {"type": "string", "enum": ["brief", "full"]},
        },
        "required": ["query"],
        "additionalProperties": False,
    }

def test_registered():
    assert validate_tool_call("search", {"query": "weather"}, {"search"}, schema())

def test_unknown():
    with pytest.raises(PermissionError):
        validate_tool_call("unknown", {}, {"search"}, schema())

def test_missing_required_argument_rejected():
    with pytest.raises(ValueError, match="missing required"):
        validate_tool_call("search", {"limit": 3}, {"search"}, schema())

def test_wrong_type_rejected():
    with pytest.raises(TypeError, match="must be of type string"):
        validate_tool_call("search", {"query": 123}, {"search"}, schema())

def test_unexpected_argument_rejected():
    with pytest.raises(ValueError, match="unexpected field"):
        validate_tool_call("search", {"query": "weather", "admin": True}, {"search"}, schema())

def test_invalid_enum_rejected():
    with pytest.raises(ValueError, match="not allowed"):
        validate_tool_call("search", {"query": "weather", "mode": "secret"}, {"search"}, schema())

def test_numeric_bounds_rejected():
    with pytest.raises(ValueError, match="exceeds the maximum"):
        validate_tool_call("search", {"query": "weather", "limit": 11}, {"search"}, schema())

def test_array_item_bounds_are_enforced():
    parameters = {
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 1,
                "maxItems": 2,
            },
        },
        "required": ["values"],
        "additionalProperties": False,
    }
    registry = ToolRegistry()
    registry.register(ToolSpec("stats", 0.05, lambda values: values, parameters=parameters))
    assert validate_tool_call("stats", {"values": [1, 2]}, {"stats"}, parameters)
    with pytest.raises(ValueError, match="fewer items"):
        validate_tool_call("stats", {"values": []}, {"stats"}, parameters)
    with pytest.raises(ValueError, match="maximum item count"):
        validate_tool_call("stats", {"values": [1, 2, 3]}, {"stats"}, parameters)

def test_no_schema_only_allows_empty_arguments():
    assert validate_tool_call("ping", {}, {"ping"})
    with pytest.raises(PermissionError, match="no argument schema"):
        validate_tool_call("ping", {"payload": "x"}, {"ping"})

def test_registry_accepts_schema_and_preserves_old_constructor():
    registry = ToolRegistry()
    registry.register(ToolSpec("search", 0.2, lambda query: query, "Search", schema()))
    registry.register(ToolSpec("ping", 0.1, lambda: "pong"))
    assert registry.get("search").parameters == schema()
    assert registry.names() == ["ping", "search"]

def test_registry_rejects_invalid_risk():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="risk"):
        registry.register(ToolSpec("bad", 1.5, lambda: None))

def test_registry_rejects_invalid_schema():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="required"):
        registry.register(ToolSpec(
            "bad", 0.2, lambda: None,
            parameters={"type": "object", "properties": {"query": {"type": "string"}},
                        "required": ["missing"]},
        ))
