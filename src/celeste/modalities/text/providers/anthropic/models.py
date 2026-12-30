"""Anthropic models for text modality."""

from celeste.constraints import (
    Choice,
    DocumentsConstraint,
    ImagesConstraint,
    Range,
    Schema,
    ToolChoiceSupport,
    ToolSupport,
)
from celeste.core import Modality, Operation, Parameter, Provider
from celeste.models import Model
from celeste.tools import ToolChoice, WebSearch

from ...parameters import TextParameter

MODELS: list[Model] = [
    Model(
        id="claude-fable-5-2",
        provider=Provider.ANTHROPIC,
        display_name="Claude Fable 5.2",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: Choice(
                options=[ToolChoice.AUTO, ToolChoice.NONE]
            ),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-haiku-5-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Haiku 5.5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-sonnet-5-6",
        provider=Provider.ANTHROPIC,
        display_name="Claude Sonnet 5.6",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: Choice(
                options=[ToolChoice.AUTO, ToolChoice.NONE]
            ),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-sonnet-5-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Sonnet 5.5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: Choice(
                options=[ToolChoice.AUTO, ToolChoice.NONE]
            ),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-opus-5-6",
        provider=Provider.ANTHROPIC,
        display_name="Claude Opus 5.6",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: Choice(
                options=[ToolChoice.AUTO, ToolChoice.NONE]
            ),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-opus-5-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Opus 5.5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: Choice(
                options=[ToolChoice.AUTO, ToolChoice.NONE]
            ),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-fable-5-1",
        provider=Provider.ANTHROPIC,
        display_name="Claude Fable 5.1",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: Choice(
                options=[ToolChoice.AUTO, ToolChoice.NONE]
            ),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-mythos-5-1",
        provider=Provider.ANTHROPIC,
        display_name="Claude Mythos 5.1",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: Choice(
                options=[ToolChoice.AUTO, ToolChoice.NONE]
            ),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-fable-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Fable 5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-mythos-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Mythos 5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-opus-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Opus 5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-opus-4-8",
        provider=Provider.ANTHROPIC,
        display_name="Claude Opus 4.8",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-sonnet-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Sonnet 5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-haiku-4-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Haiku 4.5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=64000),
            TextParameter.THINKING_BUDGET: Range(min=1024, max=64000),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-opus-4-1",
        provider=Provider.ANTHROPIC,
        display_name="Claude Opus 4.1",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=1, max=32000),
            TextParameter.THINKING_BUDGET: Range(min=1024, max=32000),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-opus-4-5",
        provider=Provider.ANTHROPIC,
        display_name="Claude Opus 4.5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=64000),
            TextParameter.THINKING_BUDGET: Range(min=1024, max=64000),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-opus-4-6",
        provider=Provider.ANTHROPIC,
        display_name="Claude Opus 4.6",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_BUDGET: Range(min=1024, max=128000),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-opus-4-7",
        provider=Provider.ANTHROPIC,
        display_name="Claude Opus 4.7",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="claude-sonnet-4-6",
        provider=Provider.ANTHROPIC,
        display_name="Claude Sonnet 4.6",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=0, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "max"]
            ),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
]

# Models that support web_search dynamic filtering (web_search_20260209); others use basic.
DYNAMIC_FILTERING_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-haiku-5-5",
        "claude-sonnet-5-6",
        "claude-sonnet-5-5",
        "claude-opus-5-6",
        "claude-opus-5-5",
        "claude-fable-5-1",
        "claude-mythos-5-1",
        "claude-fable-5",
        "claude-mythos-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-sonnet-5",
        "claude-sonnet-4-6",
    }
)
