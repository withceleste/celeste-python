"""Cohere Chat SSE parsing for streaming."""

from typing import Any

from celeste.io import FinishReason

from .client import CohereChatClient


class CohereChatStream:
    """Mixin for Chat API SSE parsing.

    Provides shared implementation for streaming parsing (provider API level):
    - _parse_chunk_content(event_data) - Extract content from SSE event
    - _parse_chunk_usage(event_data) - Extract and normalize usage from SSE event
    - _parse_chunk_finish_reason(event_data) - Extract finish reason from SSE event

    Modality streams call super() methods which resolve to this via MRO.
    """

    def _parse_chunk_content(self, event_data: dict[str, Any]) -> str | None:
        """Extract content from SSE event."""
        event_type = event_data.get("type")

        if event_type == "content-delta":
            delta = event_data.get("delta", {})
            message = delta.get("message", {})
            content = message.get("content", {})
            return content.get("text") or None

        return None

    def _parse_chunk_reasoning(self, event_data: dict[str, Any]) -> str | None:
        """Extract reasoning delta from SSE event."""
        event_type = event_data.get("type")

        if event_type == "content-delta":
            delta = event_data.get("delta", {})
            message = delta.get("message", {})
            content = message.get("content", {})
            return content.get("thinking") or None

        return None

    @staticmethod
    def _terminal_response(event: dict[str, Any]) -> dict[str, Any] | None:
        """Unwrap the final delta in a v2 Chat stream."""
        if event.get("type") == "message-end":
            return event.get("delta")
        return event if event.get("type") == "stream-end" else None

    def _parse_chunk_usage(
        self, event_data: dict[str, Any]
    ) -> dict[str, int | float | None] | None:
        """Map the terminal usage object."""
        response = self._terminal_response(event_data)
        if response and response.get("usage"):
            return CohereChatClient.map_usage_fields(response["usage"])
        return None

    def _parse_chunk_finish_reason(
        self, event_data: dict[str, Any]
    ) -> FinishReason | None:
        """Read the terminal finish reason."""
        response = self._terminal_response(event_data)
        if response and response.get("finish_reason"):
            return FinishReason(reason=response["finish_reason"])
        return None

    def _aggregate_raw_response(
        self, chunks: list[Any], raw_events: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Retain both billed units and token counts for streamed responses."""
        for event in reversed(raw_events):
            if response := self._terminal_response(event):
                return response
        return None

    def _build_stream_metadata(
        self, raw_events: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Filter content-only events for size efficiency (content is in Output.content)."""
        filtered_events = []
        for event in raw_events:
            event_type = event.get("type", "")
            if event_type in {"message-end", "stream-end"}:
                filtered_events.append(event)
        return super()._build_stream_metadata(filtered_events)  # type: ignore[misc]


__all__ = ["CohereChatStream"]
