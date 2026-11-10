
"""Registry for explicitly declared and validated tool capabilities."""
from dataclasses import dataclass
import math
import re

_TOOL_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

_SCHEMA_KEYS = {
    "type", "properties", "required", "additionalProperties", "enum",
    "minLength", "maxLength", "minimum", "maximum", "pattern", "items",
    "minItems", "maxItems", "nullable",
}

_SCHEMA_TYPES = {
    "object", "string", "integer", "number", "boolean", "array", "null"
}


def _check_schema(schema, path="parameters"):
    if not isinstance(schema, dict):
        raise ValueError(f"{path} schema must be a dictionary")

    unknown = set(schema) - _SCHEMA_KEYS
    if unknown:
        raise ValueError(
            f"Unsupported schema keyword(s) in {path}: {sorted(unknown)}"
        )

    schema_type = schema.get("type")
    if schema_type not in _SCHEMA_TYPES:
        raise ValueError(f"{path} must declare a supported type")

    if "nullable" in schema and not isinstance(schema["nullable"], bool):
        raise ValueError(f"{path}.nullable must be boolean")

    if schema_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        if not isinstance(properties, dict):
            raise ValueError(f"{path}.properties must be a dictionary")

        if not isinstance(required, list) or not all(
            isinstance(item, str) for item in required
        ):
            raise ValueError(
                f"{path}.required must be a list of field names"
            )

        if not set(required).issubset(properties):
            raise ValueError(
                f"{path}.required contains an undeclared property"
            )

        additional = schema.get("additionalProperties", False)
        if not isinstance(additional, (bool, dict)):
            raise ValueError(
                f"{path}.additionalProperties must be boolean or a schema"
            )

        for key, child in properties.items():
            _check_schema(child, f"{path}.{key}")

        if isinstance(additional, dict):
            _check_schema(additional, f"{path}.additionalProperties")

    if schema_type == "array" and "items" in schema:
        _check_schema(schema["items"], f"{path}.items")

    if "enum" in schema:
        if not isinstance(schema["enum"], list) or not schema["enum"]:
            raise ValueError(f"{path}.enum must be a non-empty list")

    for key in ("minLength", "maxLength", "minItems", "maxItems"):
        if key in schema and (
            isinstance(schema[key], bool)
            or not isinstance(schema[key], int)
            or schema[key] < 0
        ):
            raise ValueError(
                f"{path}.{key} must be a non-negative integer"
            )

    for lower, upper in (("minLength", "maxLength"), ("minItems", "maxItems")):
        if lower in schema and upper in schema and schema[lower] > schema[upper]:
            raise ValueError(f"{path}.{lower} cannot exceed {upper}")

    if ("minItems" in schema or "maxItems" in schema) and schema_type != "array":
        raise ValueError(f"{path}.minItems/maxItems are only valid for arrays")

    for key in ("minimum", "maximum"):
        if key in schema and (
            isinstance(schema[key], bool)
            or not isinstance(schema[key], (int, float))
            or not math.isfinite(schema[key])
        ):
            raise ValueError(f"{path}.{key} must be a finite number")

    if "pattern" in schema:
        if not isinstance(schema["pattern"], str):
            raise ValueError(f"{path}.pattern must be a string")

        try:
            re.compile(schema["pattern"])
        except re.error as exc:
            raise ValueError(f"{path}.pattern is invalid") from exc


@dataclass
class ToolSpec:
    name: str
    risk: float
    handler: object
    description: str = ""
    parameters: dict | None = None

    # Tools receive no execution privilege by default.
    read_only: bool = False
    requires_approval: bool = True
    # External web/file/API outputs are screened before they enter the model.
    output_is_external: bool = True


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, spec):
        if not isinstance(spec, ToolSpec):
            raise TypeError("Only ToolSpec instances can be registered")

        if not isinstance(spec.name, str) or not _TOOL_NAME.fullmatch(
            spec.name
        ):
            raise ValueError("Tool name must be a valid identifier")

        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool: {spec.name}")

        if (
            isinstance(spec.risk, bool)
            or not isinstance(spec.risk, (int, float))
            or not math.isfinite(spec.risk)
            or not 0 <= spec.risk <= 1
        ):
            raise ValueError(
                "Tool risk must be a finite number between 0 and 1"
            )

        if not callable(spec.handler):
            raise ValueError("Tool handler must be callable")

        if not isinstance(spec.read_only, bool):
            raise ValueError("Tool read_only capability must be boolean")

        if not isinstance(spec.requires_approval, bool):
            raise ValueError(
                "Tool requires_approval must be boolean"
            )

        if not isinstance(spec.output_is_external, bool):
            raise ValueError("Tool output_is_external must be boolean")

        if spec.parameters is not None:
            _check_schema(spec.parameters)

            if spec.parameters.get("type") != "object":
                raise ValueError(
                    "Tool parameters schema must have type 'object'"
                )

        self._tools[spec.name] = spec

    def get(self, name):
        return self._tools.get(name)

    def names(self):
        return sorted(self._tools)
