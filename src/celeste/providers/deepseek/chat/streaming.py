"""DeepSeek Chat SSE parsing for streaming."""

from celeste.protocols.chatcompletions import ChatCompletionsStream


class DeepSeekChatStream(ChatCompletionsStream):
    """DeepSeek Chat Completions streaming."""


__all__ = ["DeepSeekChatStream"]
