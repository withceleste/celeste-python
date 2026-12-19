"""DeepSeek text client (modality)."""

from typing import Any

from celeste.parameters import ParameterMapper
from celeste.providers.deepseek.chat.client import (
    DeepSeekChatClient as DeepSeekChatMixin,
)
from celeste.providers.deepseek.chat.streaming import (
    DeepSeekChatStream as _DeepSeekChatStream,
)
from celeste.tools import ToolResult
from celeste.types import Message, Role, TextContent

from ...protocols.chatcompletions.client import (
    ChatCompletionsTextClient,
    ChatCompletionsTextStream as _ChatCompletionsTextStream,
)
from ...streaming import TextStream
from .parameters import DEEPSEEK_PARAMETER_MAPPERS


class DeepSeekTextStream(_DeepSeekChatStream, _ChatCompletionsTextStream):
    """DeepSeek streaming for text modality."""


class DeepSeekTextClient(DeepSeekChatMixin, ChatCompletionsTextClient):
    """DeepSeek text client."""

    def _serialize_message(self, message: Message | ToolResult) -> dict[str, Any]:
        """Include reasoning content on assistant turns."""
        serialized = super()._serialize_message(message)
        if (
            isinstance(message, Message)
            and message.role == Role.ASSISTANT
            and message.reasoning is not None
        ):
            serialized["reasoning_content"] = message.reasoning
        return serialized

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[TextContent]]:
        return DEEPSEEK_PARAMETER_MAPPERS

    def _stream_class(self) -> type[TextStream]:
        """Return the Stream class for this provider."""
        return DeepSeekTextStream


__all__ = ["DeepSeekTextClient", "DeepSeekTextStream"]
