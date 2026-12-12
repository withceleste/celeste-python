"""OpenAI Responses SSE parsing for streaming."""

from typing import Any

from celeste.protocols.openresponses.streaming import OpenResponsesStream


class OpenAIResponsesStream(OpenResponsesStream):
    """OpenAI Responses SSE parsing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(*args, **kwargs)
        self._output_items: dict[int, dict[str, Any]] = {}

    def _normalize_event(self, event_data: dict[str, Any]) -> dict[str, Any]:
        """Collect completed items and fill missing output in the terminal response."""
        event_type = event_data.get("type")
        if event_type == "response.output_item.done":
            self._output_items[event_data["output_index"]] = event_data["item"]
        elif event_type in self._terminal_events:
            response = event_data.get("response")
            if isinstance(response, dict) and not response.get("output"):
                output = [self._output_items[i] for i in sorted(self._output_items)]
                return {**event_data, "response": {**response, "output": output}}
        return event_data


__all__ = ["OpenAIResponsesStream"]
