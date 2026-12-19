"""IO types for text modality.

Text modality handles:
- Text generation (prompt → text)
- Analysis of any media type (text/image/video/audio + prompt → text)

Types are unified per-modality since generate and analyze produce identical outputs.
"""

from typing import Any

from pydantic import Field

from celeste.io import Chunk, FinishReason, Input, Output, Usage
from celeste.messages import content_to_text
from celeste.tools import ToolResult
from celeste.types import (
    AudioContent,
    DocumentContent,
    ImageContent,
    Message,
    Role,
    TextContent,
    ToolActivity,
    VideoContent,
)


class TextInput(Input):
    """Input for text operations."""

    prompt: str | None = None
    messages: list[Message | ToolResult] | None = None
    text: str | list[str] | None = None
    image: ImageContent | None = None
    video: VideoContent | None = None
    audio: AudioContent | None = None
    document: DocumentContent | None = None


class TextFinishReason(FinishReason):
    """Text finish reason."""

    reason: str | None = None
    message: str | None = None


class TextUsage(Usage):
    """Text usage metrics."""

    total_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    cached_tokens: int | None = None


class TextOutput(Output[TextContent]):
    """Output from text operations."""

    usage: TextUsage = Field(default_factory=TextUsage)
    finish_reason: TextFinishReason | None = None
    reasoning: str | None = None
    signature: list[dict[str, Any]] | None = None
    container: dict[str, Any] | None = None

    @property
    def message(self) -> Message:
        """The assistant message for multi-turn conversations."""
        has_native_state = bool(self.signature or self.container or self.reasoning)
        return Message(
            role=Role.ASSISTANT,
            content=content_to_text(self.content),
            tool_calls=self.tool_calls if self.tool_calls else None,
            reasoning=self.reasoning,
            signature=self.signature,
            container=self.container,
            provider=self.metadata.get("provider") if has_native_state else None,
            protocol=self.metadata.get("protocol") if has_native_state else None,
        )


class TextChunk(Chunk[str]):
    """Chunk for text streaming."""

    reasoning: str | None = None
    tool_activity: ToolActivity | None = None
    finish_reason: TextFinishReason | None = None
    usage: TextUsage | None = None


__all__ = [
    "TextChunk",
    "TextFinishReason",
    "TextInput",
    "TextOutput",
    "TextUsage",
]
