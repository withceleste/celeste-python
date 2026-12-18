"""OpenResponses text, citations and finish reasons in unary and streaming mode."""

from collections.abc import AsyncIterator
from typing import Any

from celeste.modalities.text.protocols.openresponses.client import (
    OpenResponsesTextClient,
    OpenResponsesTextStream,
)
from celeste.modalities.text.providers.openai.client import OpenAITextStream

COMMENTARY = "I'll search. "
ANSWER = "Python 3.12 shipped on October 2, 2023."
CITATION = {
    "type": "url_citation",
    "url": "https://docs.python.org/3.12/whatsnew/3.12.html",
    "title": "What's New In Python 3.12",
    "start_index": 0,
    "end_index": 11,
}
OUTPUT: list[dict[str, Any]] = [
    {
        "type": "message",
        "phase": "commentary",
        "content": [{"type": "output_text", "text": COMMENTARY, "annotations": []}],
    },
    {"type": "web_search_call", "status": "completed"},
    {
        "type": "message",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": ANSWER, "annotations": [CITATION]}],
    },
]
RESPONSE: dict[str, Any] = {"status": "completed", "output": OUTPUT}


async def _events() -> AsyncIterator[dict[str, Any]]:
    for text in (COMMENTARY, ANSWER):
        yield {"type": "response.output_text.delta", "delta": text}
    yield {"type": "response.completed", "response": RESPONSE}


async def test_unary_and_stream_join_every_message_with_shifted_citations() -> None:
    client = object.__new__(OpenResponsesTextClient)
    stream = OpenResponsesTextStream(_events())
    _ = [chunk async for chunk in stream]

    content = client._parse_content(RESPONSE)
    grounding = client._parse_grounding(RESPONSE)
    assert stream.output.content == content == COMMENTARY + ANSWER
    assert stream.output.grounding == grounding
    assert grounding is not None
    citation = grounding.citations[0]
    assert content[citation.start : citation.end] == "Python 3.12"


def test_completed_function_call_without_a_message() -> None:
    response = {
        "status": "completed",
        "output": [
            {"type": "function_call", "status": "completed", "name": "get_time"}
        ],
    }
    client = object.__new__(OpenResponsesTextClient)
    stream = object.__new__(OpenResponsesTextStream)
    event = {"type": "response.completed", "response": response}

    streamed = stream._parse_chunk_finish_reason(event)
    assert streamed is not None
    assert (
        client._parse_finish_reason(response).reason == streamed.reason == "completed"
    )


async def _events_with_empty_output() -> AsyncIterator[dict[str, Any]]:
    for index, item in enumerate(OUTPUT):
        for part in item.get("content", []):
            yield {"type": "response.output_text.delta", "delta": part["text"]}
        yield {"type": "response.output_item.done", "output_index": index, "item": item}
    yield {
        "type": "response.completed",
        "response": {"status": "completed", "output": []},
    }


async def test_openai_stream_recovers_web_search_and_citations_from_items() -> None:
    stream = OpenAITextStream(_events_with_empty_output())
    async for _ in stream:
        pass

    output = stream.output
    assert output.metadata["raw_response"] == RESPONSE
    assert output.signature == OUTPUT
    assert output.grounding is not None
    citation = output.grounding.citations[0]
    source = output.grounding.sources[citation.source_indices[0]]
    assert source.url == CITATION["url"]
    assert isinstance(output.content, str)
    assert output.content[citation.start : citation.end] == "Python 3.12"
