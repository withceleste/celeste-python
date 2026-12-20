"""Regression coverage for Google Interactions API step reconstruction."""

from __future__ import annotations

from typing import Any

import pytest

from celeste import Modality, create_client
from celeste.auth import NoAuth
from celeste.exceptions import ValidationError
from celeste.modalities.text.io import TextInput
from celeste.modalities.text.providers.google.interactions import (
    GoogleInteractionsTextStream,
)
from celeste.providers.google.interactions.streaming import reconstruct_steps
from celeste.providers.google.interactions.tools import tool_calls_from_steps
from celeste.types import Message, Role, ToolActivity, ToolActivityStatus
from tests.unit_tests.conftest import async_iter


def test_reconstructs_text_step_from_deltas() -> None:
    events = [
        {"index": 0, "step": {"type": "model_output"}, "event_type": "step.start"},
        {
            "index": 0,
            "delta": {"type": "text", "text": "1, 2, 3, "},
            "event_type": "step.delta",
        },
        {
            "index": 0,
            "delta": {"type": "text", "text": "4, 5, 6"},
            "event_type": "step.delta",
        },
        {"index": 0, "event_type": "step.stop"},
    ]

    steps = reconstruct_steps(events)

    assert steps == [
        {
            "type": "model_output",
            "content": [{"type": "text", "text": "1, 2, 3, 4, 5, 6"}],
        }
    ]


def test_reconstructs_function_call_with_accumulated_arguments() -> None:
    events = [
        {
            "index": 0,
            "step": {
                "type": "function_call",
                "id": "un6k8t18",
                "name": "get_weather",
                "arguments": {},
            },
            "event_type": "step.start",
        },
        {
            "index": 0,
            "delta": {"type": "arguments_delta", "arguments": '{"location":'},
            "event_type": "step.delta",
        },
        {
            "index": 0,
            "delta": {"type": "arguments_delta", "arguments": '"San Francisco, CA"}'},
            "event_type": "step.delta",
        },
        {"index": 0, "event_type": "step.stop"},
    ]

    steps = reconstruct_steps(events)
    tool_calls = tool_calls_from_steps(steps)

    assert len(tool_calls) == 1
    assert tool_calls[0].name == "get_weather"
    assert tool_calls[0].arguments == {"location": "San Francisco, CA"}


def test_reconstructs_thought_step_with_summary_and_signature() -> None:
    events = [
        {"index": 0, "step": {"type": "thought"}, "event_type": "step.start"},
        {
            "index": 0,
            "delta": {
                "type": "thought_summary",
                "content": {"type": "text", "text": "Implementing... "},
            },
            "event_type": "step.delta",
        },
        {
            "index": 0,
            "delta": {
                "type": "thought_summary",
                "content": {"type": "text", "text": "done."},
            },
            "event_type": "step.delta",
        },
        {
            "index": 0,
            "delta": {"type": "thought_signature", "signature": "sig-abc"},
            "event_type": "step.delta",
        },
        {"index": 0, "event_type": "step.stop"},
    ]

    steps = reconstruct_steps(events)

    assert steps == [
        {
            "type": "thought",
            "summary": [{"type": "text", "text": "Implementing... done."}],
            "signature": "sig-abc",
        }
    ]


def test_reconstructs_interleaved_steps_by_index() -> None:
    thought_events = [
        {"index": 0, "step": {"type": "thought"}, "event_type": "step.start"},
        {
            "index": 0,
            "delta": {
                "type": "thought_summary",
                "content": {"type": "text", "text": "thinking..."},
            },
            "event_type": "step.delta",
        },
        {"index": 0, "event_type": "step.stop"},
    ]
    call_events = [
        {
            "index": 1,
            "step": {
                "type": "function_call",
                "id": "call-1",
                "name": "get_weather",
                "arguments": {},
            },
            "event_type": "step.start",
        },
        {
            "index": 1,
            "delta": {"type": "arguments_delta", "arguments": '{"location": "Paris"}'},
            "event_type": "step.delta",
        },
        {"index": 1, "event_type": "step.stop"},
    ]

    steps = reconstruct_steps(thought_events + call_events)

    assert [step["type"] for step in steps] == ["thought", "function_call"]
    assert steps[1]["arguments"] == {"location": "Paris"}


def _search_events() -> list[dict[str, Any]]:
    return [
        {
            "index": 0,
            "step": {"type": "google_search_call", "id": "s1", "signature": "sig-"},
            "event_type": "step.start",
        },
        {
            "index": 0,
            "delta": {
                "type": "google_search_call",
                "arguments": {"queries": ["celeste sdk"]},
                "signature": "call",
            },
            "event_type": "step.delta",
        },
        {"index": 0, "event_type": "step.stop"},
        {
            "index": 1,
            "step": {"type": "google_search_result"},
            "event_type": "step.start",
        },
        {
            "index": 1,
            "delta": {
                "type": "google_search_result",
                "result": [{"search_suggestions": "<div/>"}],
            },
            "event_type": "step.delta",
        },
        {"index": 1, "event_type": "step.stop"},
        {"index": 2, "step": {"type": "model_output"}, "event_type": "step.start"},
        {
            "index": 2,
            "delta": {"type": "text", "text": "Celeste is a Python SDK."},
            "event_type": "step.delta",
        },
        {
            "index": 2,
            "delta": {
                "type": "text_annotation_delta",
                "annotations": [{"type": "url_citation", "url": "https://example.com"}],
            },
            "event_type": "step.delta",
        },
        {"index": 2, "event_type": "step.stop"},
    ]


def test_reconstructs_text_annotations_and_search_steps() -> None:
    steps = reconstruct_steps(_search_events())

    assert steps[0]["arguments"] == {"queries": ["celeste sdk"]}
    assert steps[0]["signature"] == "sig-call"
    assert steps[1]["result"] == [{"search_suggestions": "<div/>"}]
    annotations = steps[2]["content"][0]["annotations"]
    assert annotations[0]["type"] == "url_citation"
    assert annotations[0]["url"] == "https://example.com"


async def test_search_activity_streams_once_per_step_before_the_answer() -> None:
    stream = GoogleInteractionsTextStream(async_iter(_search_events()))
    started, completed, answer = [chunk async for chunk in stream]

    assert started.tool_activity == ToolActivity(
        tool_name="web_search", status=ToolActivityStatus.STARTED
    )
    assert completed.tool_activity == ToolActivity(
        tool_name="web_search", status=ToolActivityStatus.COMPLETED
    )
    for chunk in (started, completed):
        assert chunk.metadata["event_data"]["event_type"] == "step.start"
        assert chunk.content == ""
    assert answer.tool_activity is None
    assert answer.content == stream.output.content == "Celeste is a Python SDK."
    grounding = stream.output.grounding
    assert grounding is not None
    assert grounding.queries == ["celeste sdk"]
    assert grounding.search_entry_point == "<div/>"
    assert grounding.sources[0].url == "https://example.com"


def test_step_without_stop_is_dropped() -> None:
    events = [
        {"index": 0, "step": {"type": "model_output"}, "event_type": "step.start"},
        {
            "index": 0,
            "delta": {"type": "text", "text": "incomplete"},
            "event_type": "step.delta",
        },
    ]

    assert reconstruct_steps(events) == []


def test_reconstruction_is_repeatable_and_uses_index_order() -> None:
    events = [
        {
            "index": 0,
            "event_type": "step.start",
            "step": {"type": "thought", "summary": [{"type": "text", "text": "A"}]},
        },
        {
            "index": 1,
            "event_type": "step.start",
            "step": {"type": "model_output", "content": []},
        },
        {
            "index": 0,
            "event_type": "step.delta",
            "delta": {"type": "thought_summary", "content": {"text": "B"}},
        },
        {
            "index": 1,
            "event_type": "step.delta",
            "delta": {"type": "text", "text": "OK"},
        },
        {"index": 1, "event_type": "step.stop"},
        {"index": 0, "event_type": "step.stop"},
    ]
    for _ in range(2):
        thought, answer = reconstruct_steps(events)
        assert thought["summary"][0]["text"] == "AB"
        assert answer["content"][0]["text"] == "OK"


@pytest.mark.parametrize("partial", ["", "Pa"])
async def test_terminal_steps_complete_partial_text_and_reasoning(partial: str) -> None:
    steps = [
        {"type": "thought", "summary": [{"type": "text", "text": "Plan"}]},
        {"type": "model_output", "content": [{"type": "text", "text": "Paris"}]},
    ]
    final = {"status": "completed", "steps": steps}
    events: list[dict[str, Any]] = []
    if partial:
        events.append(
            {
                "event_type": "step.delta",
                "index": 1,
                "delta": {"type": "text", "text": partial},
            }
        )
    events.append({"event_type": "interaction.completed", "interaction": final})
    stream = GoogleInteractionsTextStream(async_iter(events))
    async for _ in stream:
        pass
    assert stream.output.content == "Paris"
    assert stream.output.reasoning == "Plan"
    assert stream.output.signature == steps


async def test_partial_last_step_keeps_visible_text_deltas() -> None:
    events = [
        {"event_type": "step.start", "index": 0, "step": {"type": "model_output"}},
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "text", "text": "Pa"},
        },
        {"event_type": "step.stop", "index": 0},
        {"event_type": "step.start", "index": 1, "step": {"type": "model_output"}},
        {
            "event_type": "step.delta",
            "index": 1,
            "delta": {"type": "text", "text": "ris"},
        },
    ]
    stream = GoogleInteractionsTextStream(async_iter(events))
    async for _ in stream:
        pass
    assert stream.output.content == "Paris"


async def test_terminal_interaction_retains_tool_calls_without_deltas() -> None:
    call = {"type": "function_call", "name": "lookup", "id": "a", "arguments": {}}
    final = {"status": "requires_action", "steps": [call]}
    stream = GoogleInteractionsTextStream(
        async_iter([{"event_type": "interaction.completed", "interaction": final}])
    )
    async for _ in stream:
        pass
    assert [tool.id for tool in stream.output.tool_calls] == ["a"]


def test_invalid_streamed_tool_arguments_use_celeste_validation_error() -> None:
    with pytest.raises(ValidationError):
        reconstruct_steps(
            [
                {
                    "index": 0,
                    "event_type": "step.start",
                    "step": {"type": "function_call", "name": "lookup"},
                },
                {
                    "index": 0,
                    "event_type": "step.delta",
                    "delta": {"type": "arguments_delta", "arguments": "{"},
                },
                {"index": 0, "event_type": "step.stop"},
            ]
        )


def test_native_replay_keeps_text_around_search_and_standalone_suggestions() -> None:
    steps = [
        {"type": "model_output", "content": [{"type": "text", "text": "Searching."}]},
        {"type": "google_search_call", "id": "search"},
        {
            "type": "google_search_result",
            "call_id": "search",
            "result": [{"search_suggestions": "<div/>"}],
        },
        {"type": "model_output", "content": [{"type": "text", "text": "Done."}]},
    ]
    client = create_client(Modality.TEXT, model="gemini-3.5-flash-lite", auth=NoAuth())
    grounding = client._parse_grounding({"steps": steps})
    assert grounding is not None
    assert grounding.search_entry_point == "<div/>"
    _, signature = client._parse_reasoning({"steps": steps})
    message = Message(
        role=Role.ASSISTANT, content="Searching.Done.", signature=signature
    )
    assert client._init_request(TextInput(messages=[message]))["input"] == steps
