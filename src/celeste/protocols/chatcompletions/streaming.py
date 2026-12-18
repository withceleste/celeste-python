"""Chat Completions protocol SSE parsing for streaming."""

from typing import Any

from celeste.io import FinishReason
from celeste.tools import ToolCall, _parse_tool_arguments

from .client import ChatCompletionsClient


class ChatCompletionsStream:
    """Chat Completions protocol SSE parsing mixin.

    Provides shared implementation for streaming parsing (protocol level):
    - _parse_chunk_content(event_data) - Extract content from SSE event
    - _parse_chunk_usage(event_data) - Extract and normalize usage from SSE event
    - _parse_chunk_finish_reason(event_data) - Extract finish reason from SSE event
    - _parse_chunk(event_data) - Capture tool_call deltas before delegating
    - _aggregate_tool_calls(chunks, raw_events) - Reconstruct tool calls from deltas
    - _build_stream_metadata(raw_events) - Filter content-only events

    Provider streams inherit this and override methods for provider-specific behavior
    (e.g., thinking model content parsing, non-standard usage locations).

    Modality streams call super() methods which resolve to this via MRO.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(*args, **kwargs)
        self._tool_call_deltas: dict[int, dict[str, Any]] = {}
        self._refusals: list[str] = []
        self._annotations: list[dict[str, Any]] = []

    def _get_chunk_delta(self, event_data: dict[str, Any]) -> dict[str, Any] | None:
        """Extract delta dict from a chat.completion.chunk event."""
        if event_data.get("object") != "chat.completion.chunk":
            return None
        choices = event_data.get("choices", [])
        if not choices or not isinstance(choices[0], dict):
            return None
        delta = choices[0].get("delta", {})
        return delta if isinstance(delta, dict) else None

    def _parse_chunk_content(self, event_data: dict[str, Any]) -> str | None:
        """Extract content from SSE event."""
        delta = self._get_chunk_delta(event_data)
        if delta is None:
            return None
        return delta.get("content") or None

    def _parse_chunk_reasoning(self, event_data: dict[str, Any]) -> str | None:
        """Extract reasoning from an SSE event."""
        delta = self._get_chunk_delta(event_data)
        if delta is None:
            return None
        return delta.get("reasoning_content") or delta.get("reasoning") or None

    def _parse_chunk_usage(
        self, event_data: dict[str, Any]
    ) -> dict[str, int | float | None] | None:
        """Extract and normalize usage from SSE event."""
        usage_data = event_data.get("usage")
        if isinstance(usage_data, dict):
            return ChatCompletionsClient.map_usage_fields(usage_data)

        return None

    def _parse_chunk_finish_reason(
        self, event_data: dict[str, Any]
    ) -> FinishReason | None:
        """Extract finish reason from SSE event."""
        object_type = event_data.get("object")
        if object_type != "chat.completion.chunk":
            return None

        choices = event_data.get("choices", [])
        if not choices:
            return None

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            return None

        finish_reason = first_choice.get("finish_reason")
        if finish_reason:
            return FinishReason(reason=finish_reason)

        return None

    def _parse_chunk(self, event_data: dict[str, Any]) -> Any:  # noqa: ANN401
        """Capture native delta side data before delegating to base _parse_chunk."""
        choices = event_data.get("choices") or []
        if choices and (
            len(choices) > 1
            or not isinstance(choices[0], dict)
            or choices[0].get("index", 0) != 0
        ):
            choices = [
                choice
                for i, choice in enumerate(choices)
                if isinstance(choice, dict) and choice.get("index", i) == 0
            ]
            event_data = {**event_data, "choices": choices}
        delta = choices[0].get("delta") if choices else None
        if isinstance(delta, dict):
            if refusal := delta.get("refusal"):
                self._refusals.append(refusal)
            self._annotations.extend(
                item
                for item in delta.get("annotations") or []
                if isinstance(item, dict)
            )
            for fragment in delta.get("tool_calls") or []:
                index = fragment.get("index", 0)
                call = self._tool_call_deltas.setdefault(
                    index, {"id": "", "name": "", "arguments": ""}
                )
                if fragment.get("id"):
                    call["id"] = fragment["id"]
                function = fragment.get("function") or {}
                call["name"] += function.get("name") or ""
                call["arguments"] += function.get("arguments") or ""
        return super()._parse_chunk(event_data)  # type: ignore[misc]

    def _aggregate_tool_calls(
        self, chunks: list, raw_events: list[dict[str, Any]]
    ) -> list[ToolCall]:
        """Reconstruct tool calls from accumulated Chat Completions deltas."""
        result: list[ToolCall] = []
        for index in sorted(self._tool_call_deltas):
            tc = self._tool_call_deltas[index]
            arguments = _parse_tool_arguments(tc["arguments"], name=tc["name"])
            result.append(ToolCall(id=tc["id"], name=tc["name"], arguments=arguments))
        return result

    def _build_stream_metadata(
        self, raw_events: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Filter content-only events for size efficiency."""
        filtered = [event for event in raw_events if event.get("usage")]
        metadata: dict[str, Any] = super()._build_stream_metadata(filtered)  # type: ignore[misc]
        if self._refusals:
            metadata["refusal"] = "".join(self._refusals)
        for event in reversed(raw_events):
            model = event.get("model")
            if isinstance(model, str) and model.strip():
                metadata["response_model"] = model
                break
        return metadata


__all__ = ["ChatCompletionsStream"]
