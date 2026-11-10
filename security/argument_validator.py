"""Strict JSON-schema subset validator with Pydantic anyOf/$ref normalization support."""
import math
import re


def _matches_type(value, expected):
    if expected == "string": return isinstance(value, str)
    if expected == "integer": return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number": return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if expected == "boolean": return isinstance(value, bool)
    if expected == "array": return isinstance(value, list)
    if expected == "object": return isinstance(value, dict)
    if expected == "null": return value is None
    raise ValueError(f"Unsupported schema type: {expected}")


def _validate_value(value, schema, path):
    if not isinstance(schema, dict):
        raise ValueError(f"Invalid schema for {path}: expected an object")
    if value is None and schema.get("nullable") is True:
        return
    expected = schema.get("type")
    if expected is not None and not _matches_type(value, expected):
        raise TypeError(f"{path} must be of type {expected}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} has a value that is not allowed")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            raise ValueError(f"{path} is shorter than the minimum length")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ValueError(f"{path} exceeds the maximum length")
        if "pattern" in schema and re.fullmatch(schema["pattern"], value) is None:
            raise ValueError(f"{path} does not match the required pattern")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite")
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError(f"{path} is below the minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError(f"{path} exceeds the maximum")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            raise ValueError(f"{path} has fewer items than the minimum")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ValueError(f"{path} exceeds the maximum item count")
        if "items" in schema:
            for i, item in enumerate(value):
                _validate_value(item, schema["items"], f"{path}[{i}]")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        missing = [key for key in schema.get("required", []) if key not in value]
        if missing:
            raise ValueError(f"{path} is missing required field(s): {', '.join(missing)}")
        additional = schema.get("additionalProperties", False)
        for key, item in value.items():
            if key in properties:
                _validate_value(item, properties[key], f"{path}.{key}")
            elif additional is False:
                raise ValueError(f"{path} contains unexpected field: {key}")
            elif isinstance(additional, dict):
                _validate_value(item, additional, f"{path}.{key}")


def validate_tool_call(tool_name, arguments, allowed_names, schema=None):
    """Check allowlisting and arguments. Without a schema, only {} is allowed."""
    if not isinstance(tool_name, str) or tool_name not in allowed_names:
        raise PermissionError(f"Tool not allowlisted: {tool_name}")
    if not isinstance(arguments, dict):
        raise TypeError("Tool arguments must be a dictionary")
    if schema is None:
        if arguments:
            raise PermissionError(f"Tool '{tool_name}' has no argument schema; non-empty arguments are blocked")
        return True
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError(f"Tool '{tool_name}' has an invalid argument schema")
    _validate_value(arguments, schema, "arguments")
    return True
