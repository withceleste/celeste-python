"""DeepSeek Chat SSE parsing for streaming."""

from typing import Any

from celeste.protocols.chatcompletions import ChatCompletionsStream

from .client import DeepSeekChatClient


class DeepSeekChatStream(ChatCompletionsStream):
    """DeepSeek Chat Completions streaming."""

    def _parse_chunk_usage(
        self, event_data: dict[str, Any]
    ) -> dict[str, int | float | None] | None:
        """Map the terminal usage event using DeepSeek's native counters."""
        usage = event_data.get("usage")
        return (
            DeepSeekChatClient.map_usage_fields(usage)
            if isinstance(usage, dict)
            else None
        )


__all__ = ["DeepSeekChatStream"]
