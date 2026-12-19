"""Moonshot text client (modality)."""

from typing import Any

from celeste.parameters import ParameterMapper
from celeste.providers.moonshot.chat.client import (
    MoonshotChatClient as MoonshotChatMixin,
)
from celeste.providers.moonshot.chat.streaming import (
    MoonshotChatStream as _MoonshotChatStream,
)
from celeste.tools import ToolResult
from celeste.types import Message, Role, TextContent

from ...protocols.chatcompletions.client import (
    ChatCompletionsTextClient,
    ChatCompletionsTextStream as _ChatCompletionsTextStream,
)
from ...streaming import TextStream
from .parameters import MOONSHOT_PARAMETER_MAPPERS


class MoonshotTextStream(_MoonshotChatStream, _ChatCompletionsTextStream):
    """Moonshot streaming for text modality."""


class MoonshotTextClient(MoonshotChatMixin, ChatCompletionsTextClient):
    """Moonshot text client."""

    def _serialize_message(self, message: Message | ToolResult) -> dict[str, Any]:
        """Include reasoning content and tool result names."""
        serialized = super()._serialize_message(message)
        if (
            isinstance(message, Message)
            and message.role == Role.ASSISTANT
            and message.reasoning is not None
        ):
            serialized["reasoning_content"] = message.reasoning
        elif isinstance(message, ToolResult) and message.name:
            serialized["name"] = message.name
        return serialized

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[TextContent]]:
        return MOONSHOT_PARAMETER_MAPPERS

    def _stream_class(self) -> type[TextStream]:
        """Return the Stream class for this provider."""
        return MoonshotTextStream


__all__ = ["MoonshotTextClient", "MoonshotTextStream"]
