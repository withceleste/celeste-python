"""Regression coverage for Google native tool transcript replay."""

from typing import Any

import pytest
from pydantic import SecretStr

from celeste import Model
from celeste.auth import AuthHeader
from celeste.core import Provider
from celeste.modalities.text.io import TextInput
from celeste.modalities.text.providers.google.vertex import (
    GoogleVertexTextClient,
    GoogleVertexTextStream,
)
from celeste.tools import ToolResult
from tests.unit_tests.conftest import async_iter


async def test_vertex_retains_finish_message() -> None:
    candidate = {"finishReason": "MAX_TOKENS", "finishMessage": "Token limit reached"}
    event = {"candidates": [candidate]}
    client = object.__new__(GoogleVertexTextClient)
    finish = client._get_finish_reason(event)
    assert finish is not None
    assert finish.reason == "MAX_TOKENS"
    assert finish.message == "Token limit reached"

    stream = GoogleVertexTextStream(async_iter([event]))
    chunks = [chunk async for chunk in stream]
    assert chunks[0].finish_reason == stream.output.finish_reason == finish


async def test_google_stream_replays_native_tool_parts_verbatim() -> None:
    parts = [
        {
            "toolCall": {
                "toolType": "GOOGLE_SEARCH_WEB",
                "args": {"queries": ["today's news"]},
                "id": "search-1",
            },
            "thoughtSignature": "search-call-signature",
        },
        {
            "toolResponse": {
                "toolType": "GOOGLE_SEARCH_WEB",
                "response": {"search_suggestions": "<div>suggestions</div>"},
                "id": "search-1",
            },
            "thoughtSignature": "search-response-signature",
        },
        {
            "functionCall": {
                "name": "generate_audio",
                "args": {"text": "news"},
                "id": "audio-1",
            },
            "thoughtSignature": "audio-call-signature",
        },
    ]
    events: list[dict[str, Any]] = [
        {"candidates": [{"content": {"parts": [part]}}]} for part in parts
    ]
    events[-1]["candidates"][0]["finishReason"] = "STOP"
    events[-1]["usageMetadata"] = {"totalTokenCount": 3}

    stream = GoogleVertexTextStream(async_iter(events))
    async for _ in stream:
        pass

    output = stream.output
    assert output.signature == parts
    assert output.tool_calls[0].id == "audio-1"

    client = vertex_client()
    request = client._init_request(
        TextInput(
            messages=[
                output.message,
                ToolResult(
                    tool_call_id="audio-1",
                    name="generate_audio",
                    content="audio-artifact-1",
                ),
            ]
        )
    )

    assert request["contents"][0] == {"role": "model", "parts": parts}
    assert request["contents"][1]["parts"][0]["functionResponse"]["id"] == "audio-1"


@pytest.mark.parametrize("bundled", [False, True])
async def test_google_vertex_preserves_all_text_parts(bundled: bool) -> None:
    parts = [
        {"text": "private thought", "thought": True, "thoughtSignature": "sig"},
        {"text": "Let me calculate. "},
        {"executableCode": {"language": "PYTHON", "code": "print(2 + 2)"}},
        {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "4\n"}},
        {"text": "The answer is 4."},
    ]
    other_candidate = {"content": {"parts": [{"text": "ignore alternative"}]}}
    response = {
        "candidates": [{"content": {"parts": parts}}, other_candidate],
    }
    client = object.__new__(GoogleVertexTextClient)
    expected = "Let me calculate. The answer is 4."
    assert client._parse_content(response) == expected
    assert client._parse_reasoning(response) == ("private thought", parts)

    groups = [parts] if bundled else [[part] for part in parts]
    events: list[dict[str, Any]] = [
        {"candidates": [{"content": {"parts": group}}, other_candidate]}
        for group in groups
    ]
    events.append({"candidates": [{"finishReason": "STOP"}]})
    stream = GoogleVertexTextStream(async_iter(events))
    chunks = [chunk async for chunk in stream]
    assert "".join(chunk.content for chunk in chunks) == expected
    assert stream.output.content == expected
    assert stream.output.reasoning == "private thought"
    assert stream.output.signature == parts


def test_google_vertex_non_text_parts_do_not_emit_text() -> None:
    stream = object.__new__(GoogleVertexTextStream)
    for parts in ([], [{"thought": True, "text": "private"}], [{"text": None}]):
        response = {"candidates": [{"content": {"parts": parts}}]}
        assert object.__new__(GoogleVertexTextClient)._parse_content(response) == ""
        assert stream._parse_chunk_content(response) is None
    assert stream._parse_chunk_content({}) is None


async def test_google_stream_joins_thought_parts() -> None:
    parts = [{"text": text, "thought": True} for text in ("Thinking", " more")]
    response = {"candidates": [{"content": {"parts": parts}}]}
    stream = GoogleVertexTextStream(async_iter([response]))
    _ = [chunk async for chunk in stream]
    assert stream.output.reasoning == "Thinking more"


def vertex_client() -> GoogleVertexTextClient:
    return GoogleVertexTextClient(
        model=Model(
            id="test-model", provider=Provider.GOOGLE, display_name="Test Model"
        ),
        provider=Provider.GOOGLE,
        auth=AuthHeader(secret=SecretStr("test")),
    )


async def test_vertex_replays_signed_visible_text_once() -> None:
    parts = [{"text": "Hello", "thoughtSignature": "signed"}]
    event = {"candidates": [{"content": {"parts": parts}}]}
    client = vertex_client()
    assert client._parse_reasoning(event) == (None, parts)
    stream = GoogleVertexTextStream(async_iter([event]))
    _ = [chunk async for chunk in stream]
    request = client._init_request(TextInput(messages=[stream.output.message]))
    assert request["contents"] == [{"role": "model", "parts": parts}]


def test_vertex_groups_parallel_results_separately_from_user_input() -> None:
    client = vertex_client()
    results = [
        ToolResult(tool_call_id=city, name="weather", content={"temp": 5})
        for city in ("Lima", "Oslo")
    ]
    request = client._init_request(TextInput(messages=results, prompt="Compare"))
    replies, followup = request["contents"]
    assert [p["functionResponse"]["id"] for p in replies["parts"]] == ["Lima", "Oslo"]
    assert followup["parts"] == [{"text": "Compare"}]


async def test_vertex_citations_use_their_own_grounding_chunks() -> None:
    events: list[dict[str, Any]] = []
    for index, text in enumerate("AB"):
        metadata = {
            "groundingChunks": [{"web": {"uri": f"https://example.org/{text}"}}],
            "groundingSupports": [
                {
                    "segment": {
                        "startIndex": index,
                        "endIndex": index + 1,
                        "text": text,
                    },
                    "groundingChunkIndices": [0],
                }
            ],
        }
        candidate = {
            "content": {"parts": [{"text": text}]},
            "groundingMetadata": metadata,
        }
        events.append({"candidates": [candidate]})

    stream = GoogleVertexTextStream(async_iter(events))
    _ = [chunk async for chunk in stream]
    grounding = stream.output.grounding
    assert grounding is not None
    assert [citation.source_indices for citation in grounding.citations] == [[0], [1]]
