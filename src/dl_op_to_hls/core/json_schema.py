"""core layer implementation for json_schema.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

from typing import Any
import math


class SchemaValidationError(ValueError):
    """Coordinate SchemaValidationError within the json_schema boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    pass


_TYPE_MAP = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "null": type(None),
}


def validate_json_schema(value: Any, schema: dict[str, Any] | None, *, path: str = "$") -> None:
    """Validate the JSON Schema subset used by ToolSpec contracts.

    The project deliberately keeps this dependency-free. Unsupported schema
    keywords are ignored, while type, required, properties, items, enum and
    additionalProperties and oneOf are enforced. Model replies and execution
    boundaries share this validator so a structural rejection is repairable
    before a reply is committed or dispatched.
    """

    if not schema:
        return
    if "oneOf" in schema:
        if isinstance(value, dict):
            # All alternatives must declare the discriminator. This preserves
            # oneOf uniqueness while returning the actual nested field error.
            for discriminator in ('action', 'profile', 'mode', 'operation'):
                choices = [b.get('properties', {}).get(discriminator, {}) for b in schema['oneOf']]
                if choices and all('const' in c for c in choices):
                    selected = [b for b, c in zip(schema['oneOf'], choices) if c['const'] == value.get(discriminator)]
                    if len(selected) == 1:
                        validate_json_schema(value, selected[0], path=path)
            branches = [b for b in schema['oneOf'] if
                b.get('properties', {}).get('action', {}).get('const') == value.get('action')
                and 'const' in b.get('properties', {}).get('action', {})]
            if len(branches) == 1:
                validate_json_schema(value, branches[0], path=path)
        matches = 0
        for branch in schema["oneOf"]:
            try:
                validate_json_schema(value, branch, path=path)
                matches += 1
            except SchemaValidationError:
                pass
        if matches != 1:
            raise SchemaValidationError(
                f"Invalid action/owner combination at {path}; match exactly one permitted action"
            )
    expected = schema.get("type")
    if isinstance(expected, list):
        errors: list[str] = []
        for item in expected:
            try:
                validate_json_schema(value, {**schema, "type": item}, path=path)
                return
            except SchemaValidationError as exc:
                errors.append(str(exc))
        raise SchemaValidationError(f"{path} does not match any allowed type: {expected}")
    if expected:
        python_type = _TYPE_MAP.get(str(expected))
        if python_type is not None:
            if expected == "integer" and isinstance(value, bool):
                raise SchemaValidationError(f"{path} must be an integer")
            if expected == "number" and isinstance(value, bool):
                raise SchemaValidationError(f"{path} must be a number")
            if not isinstance(value, python_type):
                raise SchemaValidationError(f"{path} must be {expected}, got {type(value).__name__}")

    if "enum" in schema and value not in schema["enum"]:
        raise SchemaValidationError(f"{path} must be one of {schema['enum']}")
    if 'const' in schema and (type(value) is not type(schema['const']) or value != schema['const']):
        raise SchemaValidationError(f'{path} must match its declared constant')
    if isinstance(value, str):
        if len(value) < schema.get('minLength', 0) or len(value) > schema.get('maxLength', math.inf):
            raise SchemaValidationError(f'{path} exceeds its string length contract')
    if isinstance(value, list):
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', math.inf):
            raise SchemaValidationError(f'{path} exceeds its collection size contract')
    if type(value) in (int, float):
        if not math.isfinite(value) or value < schema.get('minimum', -math.inf) or value > schema.get('maximum', math.inf):
            raise SchemaValidationError(f'{path} exceeds its numeric bounds')

    if isinstance(value, dict):
        required = schema.get("required", [])
        for key in required:
            if key not in value:
                raise SchemaValidationError(f"{path}.{key} is required")
        properties = schema.get("properties", {})
        for key, child in value.items():
            if key in properties:
                validate_json_schema(child, properties[key], path=f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise SchemaValidationError(f"{path}.{key} is not allowed")
            elif isinstance(schema.get('additionalProperties'), dict):
                validate_json_schema(child, schema['additionalProperties'], path=f'{path}.{key}')

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            validate_json_schema(item, schema["items"], path=f"{path}[{index}]")
