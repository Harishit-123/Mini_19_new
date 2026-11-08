
import pytest

from agent.tool_registry import ToolRegistry, ToolSpec


def test_tool_capability_defaults_are_restrictive():
    spec = ToolSpec(
        name="new_tool",
        risk=0.2,
        handler=lambda: "result",
    )

    assert spec.read_only is False
    assert spec.requires_approval is True


def test_registry_accepts_explicit_read_only_tool():
    registry = ToolRegistry()

    spec = ToolSpec(
        name="safe_lookup",
        risk=0.1,
        handler=lambda: "result",
        read_only=True,
        requires_approval=False,
    )

    registry.register(spec)

    assert registry.get("safe_lookup").read_only is True
    assert registry.get("safe_lookup").requires_approval is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("read_only", "yes"),
        ("requires_approval", 1),
    ],
)
def test_registry_rejects_invalid_capability_values(field, value):
    registry = ToolRegistry()

    kwargs = {
        "name": "invalid_tool",
        "risk": 0.2,
        "handler": lambda: "result",
    }
    kwargs[field] = value

    with pytest.raises(ValueError):
        registry.register(ToolSpec(**kwargs))


def test_default_tool_does_not_receive_execution_privilege():
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="restricted_tool",
            risk=0.2,
            handler=lambda: "result",
        )
    )

    spec = registry.get("restricted_tool")

    assert spec.read_only is False
    assert spec.requires_approval is True
