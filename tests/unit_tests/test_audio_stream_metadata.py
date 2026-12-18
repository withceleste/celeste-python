"""Binary audio is serialized once while finish metadata remains available."""

from collections.abc import AsyncIterator
from typing import Any

import pytest

from celeste.modalities.audio.providers.elevenlabs.text_to_speech import (
    ElevenLabsTextToSpeechAudioStream,
)
from celeste.modalities.audio.providers.google.client import (
    GoogleAudioClient,
    GoogleAudioStream,
)
from celeste.modalities.audio.providers.gradium.client import GradiumAudioStream
from tests.unit_tests.conftest import async_iter


@pytest.mark.parametrize(
    "stream_class", [ElevenLabsTextToSpeechAudioStream, GradiumAudioStream]
)
async def test_audio_metadata_excludes_binary_chunks(stream_class: type) -> None:
    data = bytes([255, 254, 0, 1]) * 16384

    async def events() -> AsyncIterator[dict[str, Any]]:
        yield {"data": data}
        yield {"finish_reason": "stop"}

    stream = stream_class(events())
    _ = [chunk async for chunk in stream]
    output = stream.output
    assert output.content.data == data
    assert (
        len(output.model_dump_json())
        < len(output.model_dump_json(exclude={"metadata"})) + 1024
    )
    if stream_class is GradiumAudioStream:
        assert output.metadata["raw_events"] == [{"finish_reason": "stop"}]
        assert output.finish_reason.reason == "stop"
    else:
        assert output.metadata["raw_events"] == []


def test_google_audio_recovers_quoted_mime_rate() -> None:
    part = {"type": "audio", "data": "AAE=", "mime_type": 'audio/l16;Rate="24000"'}
    client = object.__new__(GoogleAudioClient)
    audio = client._parse_content(
        {"steps": [{"type": "model_output", "content": [part]}]}
    )
    assert audio.metadata["sample_rate"] == 24000


async def test_google_stream_collects_format_fields_independently() -> None:
    deltas: list[dict[str, Any]] = [
        {"data": "AQI="},
        {"data": "AwQ=", "mime_type": "audio/l16;rate=16000"},
        {"sample_rate": 24000, "channels": 1},
    ]
    stream = GoogleAudioStream(
        async_iter(
            [
                {"event_type": "step.delta", "delta": {"type": "audio", **delta}}
                for delta in deltas
            ]
        )
    )
    async for _ in stream:
        pass
    assert stream.output.content.data == bytes([1, 2, 3, 4])
    assert stream.output.content.metadata == {"sample_rate": 24000, "channels": 1}
