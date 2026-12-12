"""Unit tests for streaming metadata built from provider response_data."""

from typing import Any

import pytest

from celeste.core import Modality, Provider
from celeste.modalities.text.providers.google.interactions import (
    GoogleInteractionsTextStream,
)
from celeste.modalities.text.providers.google.vertex import GoogleVertexTextStream
from celeste.modalities.text.providers.openai.client import OpenAITextStream
from tests.unit_tests.conftest import async_iter


async def test_openai_stream_builds_metadata_from_inner_response_data() -> None:
    response_data = {
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "x"}]}
        ],
        "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
    }

    events: list[dict[str, Any]] = [
        {"type": "response.output_text.delta", "delta": "Hello"},
        {"type": "response.completed", "response": response_data},
    ]

    stream = OpenAITextStream(
        async_iter(events),
        transform_output=lambda x, **_: x,
        stream_metadata={
            "model": "gpt-4o-mini",
            "provider": Provider.OPENAI,
            "modality": Modality.TEXT,
        },
        **{},
    )

    async for _ in stream:
        pass

    metadata = stream.output.metadata
    raw_events = metadata.get("raw_events", [])
    assert len(raw_events) == 1  # Only response_data, deltas filtered
    assert raw_events[0].get("status") == "completed"


async def test_openai_stream_without_items_accepts_null_output() -> None:
    response = {"status": "incomplete", "output": None, "usage": {"input_tokens": 3}}
    stream = OpenAITextStream(
        async_iter([{"type": "response.incomplete", "response": response}])
    )
    async for _ in stream:
        pass

    assert stream.output.metadata["raw_response"]["output"] == []
    assert stream.output.usage.input_tokens == 3
    assert response["output"] is None


@pytest.mark.parametrize(
    ("status", "terminal"),
    [
        ("completed", {}),
        ("incomplete", {"output": []}),
        ("completed", {"output": [{"type": "reasoning", "id": "final"}]}),
    ],
)
async def test_openai_stream_uses_one_terminal_response(
    status: str,
    terminal: dict[str, Any],
) -> None:
    reasoning = {"type": "reasoning", "id": "first"}
    call = {
        "type": "function_call",
        "name": "lookup",
        "call_id": "c1",
        "arguments": "{}",
    }
    response = {"status": status, "usage": {"input_tokens": 4}, **terminal}
    items = terminal.get("output") or [reasoning, call]
    done = {"type": "response.output_item.done", "output_index": 1, "item": call}
    events = [
        {**done, "item": {**call, "call_id": "superseded"}},
        done,
        {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
        {"type": f"response.{status}", "response": response},
    ]
    stream = OpenAITextStream(async_iter(events))
    async for _ in stream:
        pass

    output = stream.output
    assert output.metadata["raw_response"] == {**response, "output": items}
    assert output.metadata["raw_events"][0] == output.metadata["raw_response"]
    assert output.signature == items
    assert [tool.id for tool in output.tool_calls] == (["c1"] if call in items else [])
    assert output.usage.input_tokens == 4
    assert response == {"status": status, "usage": {"input_tokens": 4}, **terminal}


async def test_google_stream_builds_metadata_from_event_response_data() -> None:
    """GoogleInteractionsTextStream (Interactions API, default for API-key auth)."""
    event = {
        "event_type": "interaction.completed",
        "interaction": {
            "status": "completed",
            "steps": [
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": "Hello"}],
                }
            ],
            "usage": {
                "total_input_tokens": 1,
                "total_output_tokens": 2,
                "total_tokens": 3,
            },
        },
    }

    stream = GoogleInteractionsTextStream(
        async_iter([event]),
        transform_output=lambda x, **_: x,
        stream_metadata={
            "model": "gemini-2.5-pro",
            "provider": Provider.GOOGLE,
            "modality": Modality.TEXT,
        },
        **{},
    )

    async for _ in stream:
        pass

    metadata = stream.output.metadata
    raw_events = metadata.get("raw_events", [])
    assert len(raw_events) == 1
    assert raw_events[0]["interaction"]["usage"]["total_tokens"] == 3


async def test_google_vertex_stream_builds_metadata_from_event_response_data() -> None:
    """GoogleVertexTextStream (GenerateContent API, used only for GoogleADC auth)."""
    event = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Hello"}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 1,
            "candidatesTokenCount": 2,
            "totalTokenCount": 3,
        },
    }

    stream = GoogleVertexTextStream(
        async_iter([event]),
        transform_output=lambda x, **_: x,
        stream_metadata={
            "model": "gemini-2.5-pro",
            "provider": Provider.GOOGLE,
            "modality": Modality.TEXT,
        },
        **{},
    )

    async for _ in stream:
        pass

    metadata = stream.output.metadata
    raw_events = metadata.get("raw_events", [])
    assert len(raw_events) == 1
    assert raw_events[0].get("usageMetadata", {}).get("totalTokenCount") == 3


@pytest.mark.parametrize("with_usage", [False, True])
async def test_vertex_model_version_is_independent_of_usage(with_usage: bool) -> None:
    usage = {"usageMetadata": {"promptTokenCount": 2}}
    version = {"modelVersion": "gemini-2.5-flash-001"}
    terminal = {
        **version,
        "candidates": [
            {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
        ],
    }
    events = [usage, terminal] if with_usage else [terminal]
    stream = GoogleVertexTextStream(async_iter(events))
    _ = [chunk async for chunk in stream]

    assert stream.output.content == "ok"
    assert stream.output.metadata["response_model"] == version["modelVersion"]
    assert stream.output.metadata["raw_response"] == (
        {**usage, **version} if with_usage else version
    )
