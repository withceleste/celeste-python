"""Cohere Chat API parameter mappers."""

from typing import Any, get_args, get_origin

from pydantic import TypeAdapter

from celeste.models import Model
from celeste.parameters import FieldMapper, ParameterMapper
from celeste.structured_outputs import validate_output
from celeste.types import OutputSchema, TextContent


class TemperatureMapper(FieldMapper[TextContent]):
    """Map temperature to Cohere temperature field."""

    field = "temperature"


class MaxTokensMapper(FieldMapper[TextContent]):
    """Map max_tokens to Cohere max_tokens field."""

    field = "max_tokens"


class ThinkingMapper(ParameterMapper[TextContent]):
    """Map thinking to Cohere thinking field."""

    def map(
        self,
        request: dict[str, Any],
        value: object,
        model: Model,
    ) -> dict[str, Any]:
        """Transform thinking into provider request."""
        validated_value = self._validate_value(value, model)
        if validated_value is None:
            return request

        if validated_value == "enabled":
            request["thinking"] = {"type": "enabled"}
        elif validated_value == "disabled":
            request["thinking"] = {"type": "disabled"}
        else:
            request["thinking"] = {"type": "enabled", "token_budget": validated_value}
        return request


class ResponseFormatMapper(ParameterMapper[TextContent]):
    """Map output_schema to Cohere response_format field.

    Handles both single BaseModel and list[BaseModel] types.
    Cohere requires top-level object, so lists are wrapped in {items: []}.
    """

    def map(
        self,
        request: dict[str, Any],
        value: object,
        model: Model,
    ) -> dict[str, Any]:
        """Transform output_schema into provider request."""
        validated_value = self._validate_value(value, model)
        if validated_value is None:
            return request

        origin = get_origin(validated_value)
        if origin is list:
            # Cohere requires top-level object, wrap list in {items: [...]}
            inner_type = get_args(validated_value)[0]
            inner_schema = TypeAdapter(inner_type).json_schema(mode="validation")
            defs = inner_schema.pop("$defs", {})
            schema = {
                "type": "object",
                "properties": {"items": {"type": "array", "items": inner_schema}},
                "required": ["items"],
            }
            if defs:
                schema["$defs"] = defs
        else:
            schema = TypeAdapter(validated_value).json_schema(mode="validation")

        request["response_format"] = {
            "type": "json_object",
            "schema": schema,
        }
        return request

    def parse_output(
        self, content: TextContent, value: OutputSchema | None
    ) -> TextContent:
        """Parse JSON to BaseModel using Pydantic's TypeAdapter."""
        if value is None:
            return content

        return validate_output(content, value, list_wrapper="items")


__all__ = [
    "MaxTokensMapper",
    "ResponseFormatMapper",
    "TemperatureMapper",
    "ThinkingMapper",
]
