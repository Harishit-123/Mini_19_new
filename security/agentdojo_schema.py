"""Normalize Pydantic JSON Schema into Mini_19's strict supported subset."""
from copy import deepcopy


_META_KEYS = {"title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly"}


def normalize_pydantic_schema(schema: dict) -> dict:
    """Resolve local $defs/$ref and nullable anyOf; reject unsupported unions."""
    if not isinstance(schema, dict):
        raise TypeError("Pydantic schema must be a dictionary")
    root = deepcopy(schema)
    definitions = root.get("$defs", {})

    def resolve(node, trail=()):
        if not isinstance(node, dict):
            raise ValueError("Invalid JSON schema node")
        if "$ref" in node:
            ref = node["$ref"]
            prefix = "#/$defs/"
            if not isinstance(ref, str) or not ref.startswith(prefix):
                raise ValueError(f"Unsupported schema reference: {ref!r}")
            key = ref[len(prefix):]
            if key not in definitions or key in trail:
                raise ValueError(f"Unresolvable or recursive schema reference: {ref}")
            merged = deepcopy(definitions[key])
            merged.update({k: v for k, v in node.items() if k != "$ref"})
            node = merged

        if "anyOf" in node:
            branches = node["anyOf"]
            if not isinstance(branches, list) or not branches:
                raise ValueError("Invalid anyOf schema")
            non_null = [b for b in branches if not (isinstance(b, dict) and b.get("type") == "null")]
            nullable = len(non_null) != len(branches)
            if len(non_null) != 1:
                raise ValueError("Only a single non-null anyOf branch is supported")
            result = resolve(non_null[0], trail)
            result.update({k: v for k, v in node.items() if k not in _META_KEYS and k != "anyOf"})
            if nullable:
                result["nullable"] = True
            return result

        out = {}
        for key, value in node.items():
            if key in _META_KEYS or key in {"$defs", "$ref"}:
                continue
            if key == "properties":
                out[key] = {name: resolve(child, trail) for name, child in value.items()}
            elif key == "items":
                out[key] = resolve(value, trail)
            elif key == "additionalProperties" and isinstance(value, dict):
                out[key] = resolve(value, trail)
            else:
                out[key] = deepcopy(value)
        return out

    normalized = resolve(root)
    if normalized.get("type") != "object":
        raise ValueError("Tool parameter schema must describe an object")
    return normalized
