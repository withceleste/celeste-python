"""Google text client (GenerateContent API, used only for GoogleADC/Vertex auth)."""

from typing import Any

from celeste.grounding import Grounding
from celeste.messages import (
    message_parts,
    request_messages,
    tool_result_object,
)
from celeste.parameters import ParameterMapper
from celeste.providers.google.generate_content.client import (
    GoogleGenerateContentClient as GoogleGenerateContentMixin,
)
from celeste.providers.google.generate_content.grounding import (
    merge_grounding_metadata,
    parse_grounding_metadata,
)
from celeste.providers.google.generate_content.streaming import (
    GoogleGenerateContentStream as _GoogleGenerateContentStream,
)
from celeste.providers.google.generate_content.tools import (
    needs_native_replay,
    tool_calls_from_parts,
)
from celeste.providers.google.utils import build_media_part
from celeste.tools import ToolCall, ToolResult
from celeste.types import (
    AudioPart,
    DocumentPart,
    ImagePart,
    MessageContent,
    Role,
    TextContent,
    TextPart,
    VideoPart,
)

from ...io import TextInput
from ...streaming import TextStream
from .client import GoogleTextClient
from .grounding import map_grounding_vertex
from .parameters import GOOGLE_VERTEX_PARAMETER_MAPPERS


class GoogleVertexTextStream(_GoogleGenerateContentStream, TextStream):
    """Google streaming for text modality (Vertex / GenerateContent)."""

    def _aggregate_grounding(
        self, chunks: list, raw_events: list[dict[str, Any]]
    ) -> Grounding | None:
        """Aggregate Google grounding metadata into text grounding."""
        metadata = getattr(self, "_grounding_metadata", None)
        if not metadata:
            return None
        parts = []
        for fragments in self._grounding_part_fragments:
            part = fragments[0]
            if isinstance(part.get("text"), str):
                part = {
                    **part,
                    "text": "".join(fragment["text"] for fragment in fragments),
                }
            parts.append(part)
        return map_grounding_vertex(
            merge_grounding_metadata(metadata),
            parts,
        )

    def _aggregate_tool_calls(
        self, chunks: list, raw_events: list[dict[str, Any]]
    ) -> list[ToolCall]:
        """Extract tool calls from Google streaming events."""
        return tool_calls_from_parts(self._content_parts)

    def _aggregate_signature(
        self, chunks: list, raw_events: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Return exact native Parts or signed thought Parts."""
        parts = self._content_parts
        if needs_native_replay(parts):
            return parts
        return [
            part for part in parts if part.get("thought") and "thoughtSignature" in part
        ]


class GoogleVertexTextClient(GoogleGenerateContentMixin, GoogleTextClient):
    """Google text client (Vertex / GenerateContent)."""

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[TextContent]]:
        return GOOGLE_VERTEX_PARAMETER_MAPPERS

    def _init_request(self, inputs: TextInput) -> dict[str, Any]:
        """Initialize request from Google contents array format."""

        def content_to_parts(content: MessageContent) -> list[dict[str, Any]]:
            """Convert message content to Google parts array."""
            parts: list[dict[str, Any]] = []
            for part in message_parts(content):
                if isinstance(part, TextPart):
                    parts.append({"text": part.text})
                elif isinstance(part, ImagePart):
                    parts.append(build_media_part(part.image))
                elif isinstance(part, VideoPart):
                    parts.append(build_media_part(part.video))
                elif isinstance(part, AudioPart):
                    parts.append(build_media_part(part.audio))
                elif isinstance(part, DocumentPart):
                    parts.append(build_media_part(part.document))
            return parts

        system_parts: list[dict[str, Any]] = []
        contents: list[dict[str, Any]] = []

        for msg in request_messages(
            provider=self.provider,
            protocol=self.protocol,
            prompt=inputs.prompt,
            messages=inputs.messages,
            image=inputs.image,
            video=inputs.video,
            audio=inputs.audio,
            document=inputs.document,
        ):
            if msg.role in {Role.SYSTEM, Role.DEVELOPER}:
                system_parts.extend(content_to_parts(msg.content))
            elif isinstance(msg, ToolResult):
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    # id is optional; echo only one Google sent.
                                    **(
                                        {"id": msg.tool_call_id}
                                        if msg.tool_call_id
                                        else {}
                                    ),
                                    "name": msg.name,
                                    # A dict result is the response, keeping keys like
                                    # safety_acknowledgement top-level.
                                    "response": response
                                    if isinstance(
                                        response := tool_result_object(msg), dict
                                    )
                                    else {"result": response},
                                }
                            }
                        ],
                    }
                )
            else:
                role = "model" if msg.role == Role.ASSISTANT else msg.role
                sig_blocks = msg.signature
                if (
                    msg.role == Role.ASSISTANT
                    and sig_blocks
                    and needs_native_replay(sig_blocks)
                ):
                    contents.append({"role": role, "parts": sig_blocks})
                    continue
                msg_parts = list(sig_blocks) if sig_blocks else []
                msg_parts.extend(content_to_parts(msg.content))
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        msg_parts.append(
                            {
                                "functionCall": {
                                    **({"id": tc.id} if tc.id else {}),
                                    "name": tc.name,
                                    "args": tc.arguments,
                                }
                            }
                        )
                contents.append({"role": role, "parts": msg_parts})

        result: dict[str, Any] = {"contents": contents}
        if system_parts:
            result["system_instruction"] = {"parts": system_parts}
        return result

    def _parse_content(
        self,
        response_data: dict[str, Any],
    ) -> TextContent:
        """Join non-thought text from every Part of the first candidate."""
        candidates = super()._parse_content(response_data)
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(
            part["text"]
            for part in parts
            if not part.get("thought") and part.get("text") is not None
        )

    def _parse_reasoning(
        self, response_data: dict[str, Any]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Parse thought parts from Google response."""
        candidates = response_data.get("candidates", [])
        if not candidates:
            return None, []
        parts = candidates[0].get("content", {}).get("parts", [])
        reasoning_parts: list[str] = []
        thought_parts: list[dict[str, Any]] = []
        for p in parts:
            if p.get("thought"):
                text = p.get("text", "")
                if text:
                    reasoning_parts.append(text)
                thought_parts.append(p)
        signature_blocks = parts if needs_native_replay(parts) else thought_parts
        text = "\n".join(reasoning_parts) if reasoning_parts else None
        return text, signature_blocks

    def _parse_grounding(self, response_data: dict[str, Any]) -> Grounding | None:
        """Extract Google grounding with text character offsets."""
        meta = parse_grounding_metadata(response_data)
        if meta is None:
            return None
        parts = response_data["candidates"][0].get("content", {}).get("parts", [])
        return map_grounding_vertex(meta, parts)

    def _parse_tool_calls(self, response_data: dict[str, Any]) -> list[ToolCall]:
        """Parse tool calls from Google response."""
        candidates = response_data.get("candidates", [])
        if not candidates:
            return []
        parts = candidates[0].get("content", {}).get("parts", [])
        return tool_calls_from_parts(parts)

    def _stream_class(self) -> type[TextStream]:
        """Return the Stream class for this provider."""
        return GoogleVertexTextStream


__all__ = ["GoogleVertexTextClient", "GoogleVertexTextStream"]
