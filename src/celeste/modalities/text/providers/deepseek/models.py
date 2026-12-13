"""DeepSeek models for text modality."""

from celeste.constraints import (
    Choice,
    ImagesConstraint,
    Range,
    Schema,
    ToolChoiceSupport,
    ToolSupport,
)
from celeste.core import Modality, Operation, Parameter, Provider
from celeste.models import Model

from ...parameters import TextParameter

MODELS: list[Model] = [
    Model(
        id="deepseek-flash",
        provider=Provider.DEEPSEEK,
        display_name="DeepSeek Flash",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.TEMPERATURE: Range(min=0.0, max=2.0, step=0.01),
            Parameter.MAX_TOKENS: Range(min=1, max=393_216, step=1),
            TextParameter.THINKING_LEVEL: Choice(
                options=["disabled", "low", "high", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(max_count=600),
            TextParameter.TOOLS: ToolSupport(tools=[]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
        },
    ),
    Model(
        id="deepseek-v4-pro",
        provider=Provider.DEEPSEEK,
        display_name="DeepSeek V4 Pro",
        operations={Modality.TEXT: {Operation.GENERATE}},
        streaming=True,
        parameter_constraints={
            Parameter.TEMPERATURE: Range(min=0.0, max=2.0, step=0.01),
            Parameter.MAX_TOKENS: Range(min=1, max=384_000, step=1),
            TextParameter.THINKING_LEVEL: Choice(options=["disabled", "high", "max"]),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
        },
    ),
]
