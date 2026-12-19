"""Anthropic Messages request and response contracts."""

import pytest

from celeste.artifacts import DocumentArtifact
from celeste.mime_types import DocumentMimeType
from celeste.modalities.text.io import TextInput
from celeste.modalities.text.providers.anthropic.client import AnthropicTextStream
from tests.unit_tests.conftest import anthropic_test_client


def test_plain_text_document_uses_text_source() -> None:
    document = DocumentArtifact(data="Café".encode(), mime_type=DocumentMimeType.TXT)
    request = anthropic_test_client()._init_request(
        TextInput(document=document, prompt="Read")
    )

    block = request["messages"][0]["content"][0]
    assert block["source"] == {
        "type": "text",
        "media_type": "text/plain",
        "data": "Café",
    }


def test_web_search_upgrade_leaves_input_unchanged() -> None:
    tool = {"type": "web_search_20250305", "name": "web_search"}
    request = anthropic_test_client()._build_request(
        TextInput(prompt="Search"), tools=[tool]
    )

    assert request["tools"][0]["type"] == "web_search_20260209"
    assert tool["type"] == "web_search_20250305"


def test_empty_end_turn() -> None:
    client = anthropic_test_client()
    assert client._parse_content({"content": [], "stop_reason": "end_turn"}) == ""


def test_null_text_citations() -> None:
    client = anthropic_test_client()
    assert (
        client._parse_grounding(
            {"content": [{"type": "text", "text": "OK", "citations": None}]}
        )
        is None
    )


@pytest.mark.parametrize("thinking", [0, 39])
def test_thinking_is_part_of_output_tokens(thinking: int) -> None:
    usage = {
        "input_tokens": 5,
        "output_tokens": 42,
        "output_tokens_details": {"thinking_tokens": thinking},
    }
    stream = object.__new__(AnthropicTextStream)
    mapped = anthropic_test_client().map_usage_fields(usage)

    assert (
        stream._parse_chunk_usage({"type": "message_delta", "usage": usage}) == mapped
    )
    assert mapped["reasoning_tokens"] == thinking
    assert mapped["total_tokens"] == 47
