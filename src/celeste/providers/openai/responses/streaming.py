"""OpenAI Responses SSE parsing for streaming."""

from typing import Any

from celeste.protocols.openresponses.streaming import OpenResponsesStream


class OpenAIResponsesStream(OpenResponsesStream):
    """OpenAI Responses SSE parsing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(*args, **kwargs)
        self._items: dict[int, dict[str, Any]] = {}

    def _parse_chunk(self, event_data: dict[str, Any]) -> Any:  # noqa: ANN401
        """Complete a sparse terminal response from its indexed output items."""
        event_type = event_data.get("type")
        if event_type == "response.output_item.done":
            self._items[event_data["output_index"]] = event_data["item"]
        elif event_type in self._terminal_events:
            response = event_data.get("response")
            if isinstance(response, dict) and not response.get("output"):
                output = [self._items[i] for i in sorted(self._items)]
                event_data = {**event_data, "response": {**response, "output": output}}
        return super()._parse_chunk(event_data)  # type: ignore[misc]


__all__ = ["OpenAIResponsesStream"]
