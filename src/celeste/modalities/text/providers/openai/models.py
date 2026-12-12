"""OpenAI models for text modality."""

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
from celeste.tools import WebSearch

from ...parameters import TextParameter

MODELS: list[Model] = [
    Model(
        id="gpt-6.3-astra",
        provider=Provider.OPENAI,
        display_name="GPT-6.3 Astra",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=False,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-6.2-astra",
        provider=Provider.OPENAI,
        display_name="GPT-6.2 Astra",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-6-astra",
        provider=Provider.OPENAI,
        display_name="GPT-6 Astra",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-6.2-sol",
        provider=Provider.OPENAI,
        display_name="GPT-6.2 Sol",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-6.1-sol",
        provider=Provider.OPENAI,
        display_name="GPT-6.1 Sol",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-6.1-terra",
        provider=Provider.OPENAI,
        display_name="GPT-6.1 Terra",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-6-sol",
        provider=Provider.OPENAI,
        display_name="GPT-6 Sol",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-6-luna",
        provider=Provider.OPENAI,
        display_name="GPT-6 Luna",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-4o",
        provider=Provider.OPENAI,
        display_name="GPT-4o",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.TEMPERATURE: Range(min=0.0, max=2.0),
            Parameter.MAX_TOKENS: Range(min=16, max=16384),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-4o-mini",
        provider=Provider.OPENAI,
        display_name="GPT-4o Mini",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.TEMPERATURE: Range(min=0.0, max=2.0),
            Parameter.MAX_TOKENS: Range(min=16, max=16384),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5",
        provider=Provider.OPENAI,
        display_name="GPT-5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["minimal", "low", "medium", "high"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.2",
        provider=Provider.OPENAI,
        display_name="GPT-5.2",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.2-pro",
        provider=Provider.OPENAI,
        display_name="GPT-5.2 Pro",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(options=["medium", "high", "xhigh"]),
            TextParameter.VERBOSITY: Choice(options=["low", "medium", "high"]),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.3-codex",
        provider=Provider.OPENAI,
        display_name="GPT-5.3 Codex",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["low", "medium", "high", "xhigh"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
        },
    ),
    Model(
        id="chat-latest",
        provider=Provider.OPENAI,
        display_name="Chat Latest",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.TEMPERATURE: Range(min=0.0, max=2.0),
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.1",
        provider=Provider.OPENAI,
        display_name="GPT-5.1",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high"]
            ),
            TextParameter.VERBOSITY: Choice(options=["low", "medium", "high"]),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5-mini",
        provider=Provider.OPENAI,
        display_name="GPT-5 Mini",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["minimal", "low", "medium", "high"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5-nano",
        provider=Provider.OPENAI,
        display_name="GPT-5 Nano",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["minimal", "low", "medium", "high"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.6",
        provider=Provider.OPENAI,
        display_name="GPT-5.6",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.6-sol",
        provider=Provider.OPENAI,
        display_name="GPT-5.6 Sol",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.6-terra",
        provider=Provider.OPENAI,
        display_name="GPT-5.6 Terra",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.6-luna",
        provider=Provider.OPENAI,
        display_name="GPT-5.6 Luna",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh", "max"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.5",
        provider=Provider.OPENAI,
        display_name="GPT-5.5",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh"]
            ),
            TextParameter.VERBOSITY: Choice(options=["low", "medium", "high"]),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.5-pro",
        provider=Provider.OPENAI,
        display_name="GPT-5.5 Pro",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=False,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(options=["medium", "high", "xhigh"]),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
        },
    ),
    Model(
        id="gpt-5.4-mini",
        provider=Provider.OPENAI,
        display_name="GPT-5.4 Mini",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.4-nano",
        provider=Provider.OPENAI,
        display_name="GPT-5.4 Nano",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh"]
            ),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.4",
        provider=Provider.OPENAI,
        display_name="GPT-5.4",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(
                options=["none", "low", "medium", "high", "xhigh"]
            ),
            TextParameter.VERBOSITY: Choice(options=["low", "medium", "high"]),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-5.4-pro",
        provider=Provider.OPENAI,
        display_name="GPT-5.4 Pro",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.MAX_TOKENS: Range(min=16, max=128000),
            TextParameter.THINKING_LEVEL: Choice(options=["medium", "high", "xhigh"]),
            TextParameter.VERBOSITY: Choice(options=["low", "medium", "high"]),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
    Model(
        id="gpt-4.1",
        provider=Provider.OPENAI,
        display_name="GPT-4.1",
        operations={Modality.TEXT: {Operation.GENERATE, Operation.ANALYZE}},
        streaming=True,
        parameter_constraints={
            Parameter.TEMPERATURE: Range(min=0.0, max=2.0),
            Parameter.MAX_TOKENS: Range(min=16, max=32768),
            TextParameter.TOOLS: ToolSupport(tools=[WebSearch]),
            TextParameter.TOOL_CHOICE: ToolChoiceSupport(),
            TextParameter.OUTPUT_SCHEMA: Schema(),
            TextParameter.IMAGE: ImagesConstraint(),
            TextParameter.DOCUMENT: DocumentsConstraint(),
        },
    ),
]
