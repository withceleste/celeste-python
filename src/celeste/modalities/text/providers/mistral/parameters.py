"""Mistral parameter mappers for text."""

from typing import Any

from celeste.models import Model
from celeste.parameters import ParameterMapper
from celeste.providers.mistral.chat.parameters import (
    RandomSeedMapper as _RandomSeedMapper,
    ResponseFormatMapper as _ResponseFormatMapper,
)
from celeste.types import TextContent

from ...parameters import TextParameter
from ...protocols.chatcompletions.parameters import (
    MaxTokensMapper,
    PromptCacheKeyMapper,
    TemperatureMapper,
    ThinkingLevelMapper,
    ToolChoiceMapper as _ToolChoiceMapper,
    ToolsMapper,
)


class SeedMapper(_RandomSeedMapper):
    """Map seed to Mistral's random_seed parameter."""

    name = TextParameter.SEED


class OutputSchemaMapper(_ResponseFormatMapper):
    """Map output_schema to Mistral's response_format parameter."""

    name = TextParameter.OUTPUT_SCHEMA


class ToolChoiceMapper(_ToolChoiceMapper):
    """Map tool_choice to Mistral's tool_choice parameter.

    Mistral uses "any" instead of "required".
    """

    name = TextParameter.TOOL_CHOICE

    def map(
        self,
        request: dict[str, Any],
        value: object,
        model: Model,
    ) -> dict[str, Any]:
        """Transform tool_choice, translating 'required' to 'any'."""
        validated_value = self._validate_value(value, model)
        if validated_value is None:
            return request
        if validated_value == "required":
            request["tool_choice"] = "any"
            return request
        return super().map(request, validated_value, model)


MISTRAL_PARAMETER_MAPPERS: list[ParameterMapper[TextContent]] = [
    TemperatureMapper(),
    MaxTokensMapper(),
    SeedMapper(),
    ThinkingLevelMapper(),
    OutputSchemaMapper(),
    ToolsMapper(),
    ToolChoiceMapper(),
    PromptCacheKeyMapper(),
]

__all__ = ["MISTRAL_PARAMETER_MAPPERS"]
