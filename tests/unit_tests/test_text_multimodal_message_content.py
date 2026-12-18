"""Unit tests for canonical multimodal message content."""

import json

import pytest
from pydantic import BaseModel

from celeste import (
    DocumentPart,
    ImagePart,
    Message,
    Role,
    TextPart,
)
from celeste.artifacts import DocumentArtifact, ImageArtifact
from celeste.mime_types import DocumentMimeType, ImageMimeType
from celeste.modalities.text import TextOutput
from celeste.tools import ToolOutput, ToolResult
from celeste.types import TextContent


class StructuredPayload(BaseModel):
    ok: bool


def test_message_content_accepts_ordered_text_and_image_parts() -> None:
    message = Message(
        role=Role.USER,
        content=[
            TextPart(text="describe"),
            ImagePart(image=ImageArtifact(data=b"abc", mime_type=ImageMimeType.PNG)),
        ],
    )

    dumped = message.model_dump(mode="json")

    assert dumped["content"][0] == {"type": "text", "text": "describe"}
    assert dumped["content"][1]["type"] == "image"
    assert dumped["content"][1]["image"]["data"] == "YWJj"
    assert dumped["content"][1]["image"]["mime_type"] == "image/png"


def test_message_content_round_trips_discriminated_document_part() -> None:
    message = Message(
        role=Role.USER,
        content=[
            TextPart(text="summarize"),
            DocumentPart(
                document=DocumentArtifact(
                    data=b"abc",
                    mime_type=DocumentMimeType.PDF,
                )
            ),
        ],
    )

    restored = Message.model_validate_json(message.model_dump_json())

    assert isinstance(restored.content, list)
    assert isinstance(restored.content[0], TextPart)
    assert isinstance(restored.content[1], DocumentPart)
    assert restored.content[1].document.data == b"abc"


def test_tool_result_content_remains_structured_payload() -> None:
    result = ToolResult(
        content=StructuredPayload(ok=True),
        tool_call_id="call_123",
        name="structured_tool",
    )

    assert result.content == StructuredPayload(ok=True)


def test_saved_tool_result_preserves_data_and_metadata() -> None:
    output = ToolOutput[StructuredPayload](
        content=StructuredPayload(ok=True), metadata={"source": "cache"}
    )
    result = ToolResult(tool_call_id="call_123", content=output)

    restored = ToolResult.model_validate_json(result.model_dump_json())

    assert restored.content == output.model_dump(mode="json")


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (StructuredPayload(ok=True), {"ok": True}),
        ([StructuredPayload(ok=False)], [{"ok": False}]),
    ],
)
def test_text_output_preserves_structured_fields(
    content: TextContent, expected: object
) -> None:
    output = TextOutput(content=content)

    assert output.model_dump(mode="json")["content"] == expected
    assert json.loads(output.model_dump_json())["content"] == expected
