"""Schema generation and validation for structured outputs."""

import json
from typing import Literal, get_origin

from pydantic import AliasChoices, BaseModel, RootModel, TypeAdapter, ValidationError
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, JsonSchemaValue
from pydantic_core import CoreSchema

from celeste.types import JsonValue, OutputSchema, TextContent


class StrictJsonSchemaGenerator(GenerateJsonSchema):
    """Forces additionalProperties: false and all properties required on objects (OpenAI, Anthropic, xAI)."""

    def generate(
        self, schema: CoreSchema, mode: JsonSchemaMode = "validation"
    ) -> JsonSchemaValue:
        json_schema = super().generate(schema, mode=mode)
        self._add_strict_props(json_schema)
        return json_schema

    def _add_strict_props(self, schema: dict) -> None:
        if not isinstance(schema, dict):
            return
        # A model may accept extras on input. Strict output still has a fixed set
        # of fields, unlike a free-form mapping with an explicit value schema.
        if schema.get("type") == "object" and (
            "additionalProperties" not in schema
            or (schema.get("properties") and schema["additionalProperties"] is True)
        ):
            schema["additionalProperties"] = False
        if "properties" in schema:
            schema["required"] = list(schema["properties"])
        for key in ("properties", "$defs"):
            for child in schema.get(key, {}).values():
                self._add_strict_props(child)
        if "items" in schema:
            self._add_strict_props(schema["items"])
        for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
            for child in schema.get(key, []):
                self._add_strict_props(child)


def parse_json_output(content: TextContent, value: OutputSchema | None) -> TextContent:
    """Parse JSON text to the schema; a list schema unwraps {"items": [...]} or dict values."""
    if value is None or content == "":
        return content
    return validate_output(content, value, list_wrapper="values")


def apply_validation_aliases(value: object, data: JsonValue) -> JsonValue:
    """Use the validation schema's property names on normalized JSON values."""
    if isinstance(value, RootModel):
        return apply_validation_aliases(value.root, data)
    if (
        isinstance(data, list)
        and isinstance(value, (list, tuple))
        and len(data) == len(value)
    ):
        return [
            apply_validation_aliases(item, raw)
            for item, raw in zip(value, data, strict=True)
        ]
    if not isinstance(data, dict):
        return data
    if isinstance(value, dict) and len(value) == len(data):
        # JSON stringifies map keys while preserving insertion order.
        return {
            key: apply_validation_aliases(item, raw)
            for (key, raw), item in zip(data.items(), value.values(), strict=True)
        }
    if not isinstance(value, BaseModel):
        return data

    result: dict[str, JsonValue] = {}
    for key, raw in data.items():
        field = type(value).model_fields.get(key)
        if field is None:
            result[key] = raw
            continue
        alias = field.validation_alias
        name = alias if isinstance(alias, str) else key
        if isinstance(alias, AliasChoices):
            # Pydantic exposes the first single-key choice in the JSON schema.
            for path in alias.convert_to_aliases():
                if len(path) == 1 and isinstance(path[0], str):
                    name = path[0]
                    break
        result[name] = apply_validation_aliases(getattr(value, key), raw)
    return result


def dump_for_replay(model: BaseModel, *, exclude_unset: bool = False) -> JsonValue:
    """Serialize an assistant response or a tool call against its validation schema."""
    data = model.model_dump(
        mode="json", by_alias=False, round_trip=True, exclude_unset=exclude_unset
    )
    return apply_validation_aliases(model, data)


def validate_output(
    content: TextContent,
    value: OutputSchema,
    *,
    list_wrapper: Literal["items", "values"] | None = None,
) -> TextContent:
    """Keep JSON validation semantics for wire text, including wrapped lists."""
    if isinstance(content, BaseModel):
        return content
    if isinstance(content, list) and content and isinstance(content[0], BaseModel):
        return content

    adapter = TypeAdapter(value)
    wrapped = list_wrapper is not None and get_origin(value) is list
    if isinstance(content, str) and not (wrapped and content.lstrip().startswith("{")):
        try:
            return adapter.validate_json(content)
        except ValidationError:
            # Only retry malformed wire JSON, never a schema validation error.
            try:
                json.loads(content)
            except json.JSONDecodeError:
                pass
            else:
                raise

    parsed = json.loads(content, strict=False) if isinstance(content, str) else content
    if wrapped and isinstance(parsed, dict):
        if "items" in parsed:
            parsed = parsed["items"]
        elif list_wrapper == "values":
            parsed = list(parsed.values())

    if isinstance(content, str):
        return adapter.validate_json(json.dumps(parsed))
    return adapter.validate_python(parsed)


__all__ = [
    "StrictJsonSchemaGenerator",
    "dump_for_replay",
    "parse_json_output",
    "validate_output",
]
