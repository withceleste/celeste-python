"""Tests for opt-in GenAI content events (`gen_ai.input.messages` / `output.messages`)."""

import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import BaseModel

from celeste import Modality, Provider, telemetry
from celeste.artifacts import ImageArtifact
from celeste.mime_types import ImageMimeType
from celeste.modalities.audio.io import AudioInput
from celeste.modalities.embeddings.io import EmbeddingsInput
from celeste.modalities.text.io import TextInput, TextOutput, TextUsage
from celeste.models import Model
from celeste.tools import ToolCall
from celeste.types import Message, Role
from tests.unit_tests._telemetry_helpers import TelemetryStream
from tests.unit_tests.conftest import async_iter, start_test_span


@pytest.fixture
def capture_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enable content capture by patching the module-level flag."""
    monkeypatch.setattr(telemetry, "_CAPTURE_CONTENT", True)


@pytest.fixture
def capture_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force-disable content capture (default behavior)."""
    monkeypatch.setattr(telemetry, "_CAPTURE_CONTENT", False)


class TestInputMessagesEvent:
    def test_capture_disabled_returns_none(self, capture_disabled: None) -> None:
        """With the env flag off, the helper returns None — no event emitted."""
        assert telemetry._input_messages_event(TextInput(prompt="hello")) is None

    def test_text_prompt_only(self, capture_enabled: None) -> None:
        """Plain text prompt produces a single user message with one text part."""
        result = telemetry._input_messages_event(TextInput(prompt="hello"))

        assert result is not None
        assert json.loads(result["messages"]) == [
            {"role": "user", "parts": [{"type": "text", "content": "hello"}]}
        ]

    def test_messages_field_emitted(self, capture_enabled: None) -> None:
        """When `inputs.messages` is set, those messages are serialized verbatim."""
        result = telemetry._input_messages_event(
            TextInput(
                messages=[
                    Message(role=Role.SYSTEM, content="be helpful"),
                    Message(role=Role.USER, content="hi"),
                ]
            )
        )

        assert result is not None
        messages = json.loads(result["messages"])
        assert messages[0]["role"] == "system"
        assert messages[0]["parts"] == [{"type": "text", "content": "be helpful"}]
        assert messages[1]["role"] == "user"

    def test_image_input_emitted_as_reference(self, capture_enabled: None) -> None:
        """Images attached to a prompt are emitted as URL references, not bytes."""
        result = telemetry._input_messages_event(
            TextInput(
                prompt="describe this",
                image=ImageArtifact(
                    url="https://example.com/img.png", mime_type=ImageMimeType.PNG
                ),
            )
        )

        assert result is not None
        parts = json.loads(result["messages"])[0]["parts"]
        assert parts[0]["type"] == "image"
        assert parts[0]["uri"] == "https://example.com/img.png"
        assert parts[0]["mime_type"] == "image/png"
        assert parts[1]["type"] == "text"
        assert parts[1]["content"] == "describe this"

    def test_media_only_input_emitted_as_user_message(
        self, capture_enabled: None
    ) -> None:
        """Media without a prompt still produces a user message."""
        result = telemetry._input_messages_event(
            TextInput(
                image=ImageArtifact(
                    url="https://example.com/img.png", mime_type=ImageMimeType.PNG
                )
            )
        )

        assert result is not None
        messages = json.loads(result["messages"])
        assert messages == [
            {
                "role": "user",
                "parts": [
                    {
                        "type": "image",
                        "uri": "https://example.com/img.png",
                        "mime_type": "image/png",
                    }
                ],
            }
        ]


class TestOutputMessagesEvent:
    def test_capture_disabled_returns_none(self, capture_disabled: None) -> None:
        """With the env flag off, the helper returns None."""
        assert (
            telemetry._output_messages_event(
                TextOutput(content="reply", usage=TextUsage())
            )
            is None
        )

    def test_text_only(self, capture_enabled: None) -> None:
        """Plain text output produces a single assistant message with one text part."""
        result = telemetry._output_messages_event(
            TextOutput(content="reply", usage=TextUsage())
        )

        assert result is not None
        assert json.loads(result["messages"]) == [
            {"role": "assistant", "parts": [{"type": "text", "content": "reply"}]}
        ]

    def test_reasoning_appended(self, capture_enabled: None) -> None:
        """Reasoning content is appended as a `reasoning` part."""
        result = telemetry._output_messages_event(
            TextOutput(content="answer", usage=TextUsage(), reasoning="thinking...")
        )

        assert result is not None
        parts = json.loads(result["messages"])[0]["parts"]
        assert {p["type"] for p in parts} == {"text", "reasoning"}
        assert (
            next(p for p in parts if p["type"] == "reasoning")["content"]
            == "thinking..."
        )

    def test_tool_calls_emitted_as_tool_call_parts(self, capture_enabled: None) -> None:
        """Tool calls become semconv `tool_call` parts with id/name/arguments."""
        result = telemetry._output_messages_event(
            TextOutput(
                content="",
                usage=TextUsage(),
                tool_calls=[
                    ToolCall(
                        id="call_1", name="get_weather", arguments={"city": "Paris"}
                    )
                ],
            )
        )

        assert result is not None
        tool_parts = [
            p
            for p in json.loads(result["messages"])[0]["parts"]
            if p["type"] == "tool_call"
        ]
        assert len(tool_parts) == 1
        assert tool_parts[0]["id"] == "call_1"
        assert tool_parts[0]["name"] == "get_weather"
        assert json.loads(tool_parts[0]["arguments"]) == {"city": "Paris"}

    def test_image_artifact_output_by_reference(self, capture_enabled: None) -> None:
        """Image generation outputs emit URL references, never inline bytes."""
        result = telemetry._output_messages_event(
            TextOutput(
                content=ImageArtifact(
                    url="https://example.com/out.png", mime_type=ImageMimeType.PNG
                ),
                usage=TextUsage(),
            )
        )

        assert result is not None
        parts = json.loads(result["messages"])[0]["parts"]
        assert parts[0] == {
            "type": "image",
            "uri": "https://example.com/out.png",
            "mime_type": "image/png",
        }


class TestStreamingContentEvents:
    async def test_natural_exhaustion_emits_output_event(
        self,
        capture_enabled: None,
        exporter: tuple[InMemorySpanExporter, TracerProvider],
    ) -> None:
        """After exhaustion, the span carries the `gen_ai.output.messages` event."""
        in_memory, provider = exporter
        events = [
            {"delta": "Hello"},
            {"delta": " world", "usage": {"input_tokens": 1, "output_tokens": 2}},
        ]
        wrapped = telemetry.trace_stream(
            TelemetryStream(async_iter(events)), start_test_span(provider)
        )

        async for _ in wrapped:
            pass

        finished = in_memory.get_finished_spans()
        assert len(finished) == 1
        assert "gen_ai.output.messages" in [e.name for e in finished[0].events]

    async def test_aclose_before_output_skips_output_event(
        self,
        capture_enabled: None,
        exporter: tuple[InMemorySpanExporter, TracerProvider],
    ) -> None:
        """When _output is None at finalize, the output event is skipped."""
        in_memory, provider = exporter
        wrapped = telemetry.trace_stream(
            TelemetryStream(async_iter([{"delta": "Partial"}, {"delta": "..."}])),
            start_test_span(provider),
        )

        await wrapped.__anext__()
        await wrapped.aclose()

        finished = in_memory.get_finished_spans()
        assert len(finished) == 1
        assert "gen_ai.output.messages" not in [e.name for e in finished[0].events]


def test_capture_includes_speech_and_embedding_inputs(capture_enabled: None) -> None:
    speech = telemetry._input_messages_event(AudioInput(text="Blue sky"))
    assert speech is not None
    assert json.loads(speech["messages"])[0]["parts"][0]["content"] == "Blue sky"
    image = ImageArtifact(url="https://example.org/photo")
    event = telemetry._input_messages_event(EmbeddingsInput(text="cat", images=image))
    assert event is not None
    assert json.loads(event["messages"])[0]["parts"] == [
        {"type": "image", "uri": image.url},
        {"type": "text", "content": "cat"},
    ]


def test_capture_distinguishes_embedding_batches_from_a_single_turn(
    capture_enabled: None,
) -> None:
    images = [ImageArtifact(url=f"https://example.org/{name}") for name in ("a", "b")]
    batch = telemetry._input_messages_event(EmbeddingsInput(images=images))
    turn = telemetry._input_messages_event(TextInput(image=images))
    assert batch is not None
    assert turn is not None
    parts = [{"type": "image", "uri": image.url} for image in images]
    assert json.loads(batch["messages"]) == [
        {"role": "user", "parts": [part]} for part in parts
    ]
    assert json.loads(turn["messages"]) == [{"role": "user", "parts": parts}]


def test_capture_omits_inline_data_and_preserves_structured_json(
    capture_enabled: None,
) -> None:
    class City(BaseModel):
        name: str

    image = ImageArtifact(url="data:image/png;base64,YWJj")
    event = telemetry._input_messages_event(TextInput(prompt="Find", image=image))
    assert event is not None
    assert json.loads(event["messages"])[0]["parts"][0] == {"type": "image"}
    result = telemetry._output_messages_event(TextOutput(content=City(name="Lima")))
    assert result is not None
    assert json.loads(json.loads(result["messages"])[0]["parts"][0]["content"]) == {
        "name": "Lima"
    }


def test_provider_without_a_genai_mapping() -> None:
    attrs = telemetry.request_attributes(
        model=Model(id="speech", display_name="Speech"),
        provider=Provider.ELEVENLABS,
        protocol=None,
        modality=Modality.AUDIO,
    )
    assert attrs["celeste.provider"] == "elevenlabs"
    assert "gen_ai.provider.name" not in attrs
