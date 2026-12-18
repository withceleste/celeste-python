"""OpenResponses protocol SSE parsing for streaming."""

from typing import Any, ClassVar

from celeste.io import FinishReason
from celeste.types import ToolActivity, ToolActivityStatus

from .client import OpenResponsesClient


class OpenResponsesStream:
    """OpenResponses protocol SSE parsing mixin.

    Provides shared implementation for streaming parsing (protocol level):
    - _parse_chunk_content(event_data) - Extract content from SSE event
    - _parse_chunk_usage(event_data) - Extract and normalize usage from SSE event
    - _parse_chunk_finish_reason(event_data) - Extract finish reason from SSE event
    - _build_stream_metadata(raw_events) - Filter content-only events

    Provider streams inherit this and override methods for provider-specific behavior
    (e.g., thinking model content parsing, non-standard usage locations).

    Modality streams call super() methods which resolve to this via MRO.
    """

    _error_type_fields: ClassVar[tuple[str, ...]] = ("code",)
    _terminal_events: ClassVar[tuple[str, ...]] = (
        "response.completed",
        "response.incomplete",
    )

    def _is_terminal_event(self, event_data: dict[str, Any]) -> bool:
        """Stop once the provider has emitted the final response."""
        return event_data.get("type") in self._terminal_events

    def _parse_stream_error(self, event_data: dict[str, Any]) -> dict[str, Any] | None:
        """Normalize error events and failed terminal responses."""
        if event_data.get("type") == "error":
            return self._build_error_from_value(event_data)  # type: ignore[attr-defined, no-any-return]
        if event_data.get("type") == "response.failed":
            error = event_data.get("response", {}).get("error")
            return self._build_error_from_value(error)  # type: ignore[attr-defined, no-any-return]
        return None

    def _parse_chunk_content(self, event_data: dict[str, Any]) -> str | None:
        """Extract content from SSE event."""
        event_type = event_data.get("type")
        if event_type == "response.output_text.delta":
            return event_data.get("delta") or None
        return None

    def _parse_chunk_reasoning(self, event_data: dict[str, Any]) -> str | None:
        """Extract reasoning delta from SSE event."""
        event_type = event_data.get("type")
        if event_type in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        ):
            return event_data.get("delta") or None
        return None

    def _parse_chunk_tool_activity(
        self, event_data: dict[str, Any]
    ) -> ToolActivity | None:
        """Extract native web-search activity from SSE event."""
        event_type = event_data.get("type")
        if event_type == "response.web_search_call.in_progress":
            return ToolActivity(
                tool_name="web_search", status=ToolActivityStatus.STARTED
            )
        if event_type == "response.web_search_call.completed":
            return ToolActivity(
                tool_name="web_search", status=ToolActivityStatus.COMPLETED
            )
        return None

    def _parse_chunk_usage(
        self, event_data: dict[str, Any]
    ) -> dict[str, int | float | None] | None:
        """Extract and normalize usage from SSE event."""
        event_type = event_data.get("type")
        if event_type in self._terminal_events:
            response_data = event_data.get("response", {})
            usage_data = response_data.get("usage")
            if usage_data:
                return OpenResponsesClient.map_usage_fields(usage_data)
        return None

    def _aggregate_raw_response(
        self, chunks: list[Any], raw_events: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Unwrap the final Response object from a terminal event."""
        for event in reversed(raw_events):
            if event.get("type") in self._terminal_events:
                response = event.get("response")
                return response if isinstance(response, dict) else None
        return None

    def _parse_chunk_finish_reason(
        self, event_data: dict[str, Any]
    ) -> FinishReason | None:
        """Extract finish reason from SSE event."""
        event_type = event_data.get("type")
        if event_type in self._terminal_events:
            response_data = event_data.get("response", {})
            status = response_data.get("status")
            if status == "incomplete":
                details = response_data.get("incomplete_details") or {}
                return FinishReason(reason=details.get("reason") or "incomplete")
            if status == "completed":
                return FinishReason(reason="completed")
        return None

    def _build_stream_metadata(
        self, raw_events: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Filter content-only events for size efficiency."""
        filtered = [
            e
            for e in raw_events
            if "delta" not in e.get("type", "")
            and e.get("type") not in self._terminal_events
        ]
        return super()._build_stream_metadata(filtered)  # type: ignore[misc, no-any-return]


__all__ = ["OpenResponsesStream"]
