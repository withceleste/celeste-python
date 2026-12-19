"""OpenResponses text client."""

import json
from typing import Any

from celeste.artifacts import DocumentArtifact
from celeste.grounding import Grounding
from celeste.messages import (
    content_to_text,
    message_parts,
    request_messages,
    require_part,
)
from celeste.parameters import ParameterMapper
from celeste.protocols.openresponses.client import (
    OpenResponsesClient as OpenResponsesMixin,
)
from celeste.protocols.openresponses.streaming import (
    OpenResponsesStream as _OpenResponsesStream,
)
from celeste.protocols.openresponses.tools import (
    parse_annotations,
    parse_content,
    parse_reasoning,
    parse_tool_calls,
)
from celeste.tools import ToolCall, ToolResult
from celeste.types import DocumentPart, ImagePart, Message, Role, TextContent, TextPart
from celeste.utils import build_data_url

from ...client import TextClient
from ...grounding import map_url_citation_annotations
from ...io import (
    TextChunk,
    TextInput,
)
from ...streaming import TextStream
from .parameters import OPENRESPONSES_PARAMETER_MAPPERS


def _input_file(document: DocumentArtifact) -> dict[str, Any]:
    if document.url and not document.data and not document.path:
        return {"type": "input_file", "file_url": document.url}
    return {
        "type": "input_file",
        "filename": document.path.rsplit("/", 1)[-1] if document.path else "document",
        "file_data": build_data_url(document),
    }


def _serialize_content(content: Any, role: Role) -> Any:
    if isinstance(content, str):
        return content
    items: list[dict[str, Any]] = []
    for part in message_parts(content):
        require_part(
            "OpenResponses",
            part,
            (TextPart, ImagePart, DocumentPart),
        )
        if isinstance(part, TextPart):
            items.append(
                {
                    "type": "output_text" if role == Role.ASSISTANT else "input_text",
                    "text": part.text,
                }
            )
        elif isinstance(part, ImagePart):
            items.append(
                {"type": "input_image", "image_url": build_data_url(part.image)}
            )
        elif isinstance(part, DocumentPart):
            items.append(_input_file(part.document))
    return items


def parse_grounding(output: list[dict[str, Any]]) -> Grounding | None:
    """Collect search actions alongside citations in the joined text."""
    grounding = map_url_citation_annotations(parse_annotations(output)) or Grounding()
    for item in output:
        if item.get("type") == "web_search_call":
            action = item.get("action") or {}
            queries = action.get("queries") or [action.get("query")]
            grounding.queries.extend(
                query for query in queries if isinstance(query, str)
            )
    return grounding if grounding.queries or grounding.citations else None


def _serialize_messages(
    messages: list[Message | ToolResult],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, ToolResult):
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": content_to_text(msg.content),
                }
            )
        elif msg.role == Role.ASSISTANT and (msg.tool_calls or msg.signature):
            sig_blocks = msg.signature
            if sig_blocks and any(b.get("type") != "reasoning" for b in sig_blocks):
                # A signature beyond reasoning items is the full original turn.
                items.extend(sig_blocks)
                continue
            if sig_blocks:
                items.extend(sig_blocks)
            if msg.content:
                items.append(
                    {
                        "role": msg.role,
                        "content": _serialize_content(msg.content, msg.role),
                    }
                )
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                            "call_id": tc.id,
                        }
                    )
        else:
            msg_dict = msg.model_dump(
                exclude={"content", "tool_calls", "reasoning", "signature"},
                exclude_none=True,
                mode="json",
                serialize_as_any=True,
            )
            msg_dict["content"] = _serialize_content(msg.content, msg.role)
            items.append(msg_dict)
    return items


class OpenResponsesTextStream(_OpenResponsesStream, TextStream):
    """OpenResponses streaming for text modality."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._response_data: dict[str, Any] | None = None

    def _parse_chunk(self, event_data: dict[str, Any]) -> TextChunk | None:
        """Parse one SSE event into a typed chunk, retaining the terminal response."""
        event_type = event_data.get("type")
        if event_type in self._terminal_events:
            response = event_data.get("response")
            if isinstance(response, dict):
                self._response_data = response
        return super()._parse_chunk(event_data)

    def _aggregate_content(self, chunks: list[TextChunk]) -> str:
        """Prefer completed message items when deltas are absent or partial."""
        if self._response_data:
            content = parse_content(self._response_data.get("output", []))
            if content:
                return content
        return super()._aggregate_content(chunks)

    def _aggregate_reasoning(self, chunks: list[TextChunk]) -> str | None:
        """Preserve boundaries between reasoning parts in the final response."""
        if self._response_data:
            reasoning, _ = parse_reasoning(self._response_data.get("output", []))
            if reasoning:
                return reasoning
        return super()._aggregate_reasoning(chunks)

    def _aggregate_event_data(self, chunks: list[TextChunk]) -> list[dict[str, Any]]:
        """Prepend response_data, then delegate to base."""
        events: list[dict[str, Any]] = []
        if self._response_data is not None:
            events.append(self._response_data)
        events.extend(super()._aggregate_event_data(chunks))
        return events

    def _aggregate_tool_calls(
        self, chunks: list[TextChunk], raw_events: list[dict[str, Any]]
    ) -> list[ToolCall]:
        """Extract tool calls from response.completed data."""
        if self._response_data is None:
            return []
        return parse_tool_calls(self._response_data)

    def _aggregate_signature(
        self, chunks: list[TextChunk], raw_events: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Extract reasoning items from response.completed data."""
        if self._response_data is None:
            return []
        _, signature_blocks = parse_reasoning(self._response_data.get("output", []))
        return signature_blocks

    def _aggregate_grounding(
        self, chunks: list[TextChunk], raw_events: list[dict[str, Any]]
    ) -> Grounding | None:
        """Extract URL citations from response.completed data."""
        if self._response_data is None:
            return None
        return parse_grounding(self._response_data.get("output", []))


class OpenResponsesTextClient(OpenResponsesMixin, TextClient):
    """OpenResponses text client using Responses API."""

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[TextContent]]:
        return OPENRESPONSES_PARAMETER_MAPPERS

    def _init_request(self, inputs: TextInput) -> dict[str, Any]:
        """Initialize request with input content."""
        messages = request_messages(
            prompt=inputs.prompt,
            messages=inputs.messages,
            image=inputs.image,
            video=inputs.video,
            audio=inputs.audio,
            document=inputs.document,
        )
        return {"input": _serialize_messages(messages)}

    def _parse_content(
        self,
        response_data: dict[str, Any],
    ) -> TextContent:
        """Parse text content from response."""
        output = super()._parse_content(response_data)
        return parse_content(output)

    def _parse_reasoning(
        self, response_data: dict[str, Any]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Parse reasoning from Responses API output."""
        output = response_data.get("output", [])
        return parse_reasoning(output)

    def _parse_tool_calls(self, response_data: dict[str, Any]) -> list[ToolCall]:
        """Parse tool calls from OpenResponses response."""
        return parse_tool_calls(response_data)

    def _parse_grounding(self, response_data: dict[str, Any]) -> Grounding | None:
        """Parse URL citations from OpenResponses response."""
        return parse_grounding(response_data.get("output", []))

    def _stream_class(self) -> type[TextStream]:
        """Return the Stream class for this provider."""
        return OpenResponsesTextStream


__all__ = ["OpenResponsesTextClient", "OpenResponsesTextStream"]
