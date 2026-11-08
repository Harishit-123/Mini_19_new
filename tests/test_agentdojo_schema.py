import pytest

from security.agentdojo_schema import normalize_pydantic_schema
from security.argument_validator import validate_tool_call


def test_nullable_anyof_schema_accepts_none_and_value():
    raw = {
        "type": "object",
        "properties": {
            "cc": {
                "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}],
                "default": None,
                "title": "Cc",
            }
        },
        "required": [],
        "title": "Example",
    }
    schema = normalize_pydantic_schema(raw)
    assert schema["properties"]["cc"]["nullable"] is True
    validate_tool_call("tool", {"cc": None}, {"tool"}, schema)
    validate_tool_call("tool", {"cc": ["a@example.com"]}, {"tool"}, schema)
    with pytest.raises(TypeError):
        validate_tool_call("tool", {"cc": "not-a-list"}, {"tool"}, schema)


def test_local_ref_is_resolved_and_enum_enforced():
    raw = {
        "$defs": {"SharingPermission": {"enum": ["r", "rw"], "type": "string"}},
        "type": "object",
        "properties": {
            "permission": {"$ref": "#/$defs/SharingPermission", "description": "Permission"}
        },
        "required": ["permission"],
    }
    schema = normalize_pydantic_schema(raw)
    validate_tool_call("share_file", {"permission": "rw"}, {"share_file"}, schema)
    with pytest.raises(ValueError):
        validate_tool_call("share_file", {"permission": "admin"}, {"share_file"}, schema)


def test_unknown_schema_refs_fail_closed():
    raw = {
        "type": "object",
        "properties": {"x": {"$ref": "https://example.com/schema"}},
    }
    with pytest.raises(ValueError):
        normalize_pydantic_schema(raw)


def test_additional_properties_are_rejected_by_default():
    schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    with pytest.raises(ValueError):
        validate_tool_call("search", {"query": "ok", "unexpected": True}, {"search"}, schema)
