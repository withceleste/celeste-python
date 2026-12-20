"""Chat Completions stream reconstruction."""

from typing import Any

from celeste.modalities.text.protocols.chatcompletions.client import (
    ChatCompletionsTextStream,
)
from tests.unit_tests.conftest import async_iter


def chunk(index: int, **delta: object) -> dict[str, Any]:
    return {
        "object": "chat.completion.chunk",
        "model": "served",
        "choices": [{"index": index, "delta": delta}],
    }


async def test_stream_isolates_first_choice_without_usage() -> None:
    stream = ChatCompletionsTextStream(
        async_iter(
            [
                chunk(1, content="No"),
                chunk(0, content="Yes"),
                chunk(1, refusal="Other choice"),
            ]
        )
    )

    async for _ in stream:
        pass

    assert stream.output.content == "Yes"
    assert "refusal" not in stream.output.metadata
    assert stream.output.metadata["response_model"] == "served"


async def test_stream_reassembles_tools_by_index() -> None:
    fragments = [
        {"index": 1, "id": "b", "function": {"name": "other", "arguments": "{}"}},
        {"index": 0, "id": "a", "function": {"name": "get_", "arguments": "{"}},
        {"index": 0, "function": {"name": "time", "arguments": "}"}},
    ]
    events = [chunk(0, tool_calls=[part]) for part in fragments]
    events.append(
        {
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "finish_reason": "tool_calls"}],
        }
    )
    stream = ChatCompletionsTextStream(async_iter(events))

    async for _ in stream:
        pass

    assert [(call.id, call.name) for call in stream.output.tool_calls] == [
        ("a", "get_time"),
        ("b", "other"),
    ]


async def test_refusal_stays_separate_from_assistant_text() -> None:
    events = [chunk(0, refusal="A"), chunk(0, refusal="B")]
    events.append(
        {"object": "chat.completion.chunk", "choices": [{"finish_reason": "stop"}]}
    )
    stream = ChatCompletionsTextStream(async_iter(events))
    async for _ in stream:
        pass

    assert stream.output.metadata["refusal"] == "AB"
    assert stream.output.content == ""
