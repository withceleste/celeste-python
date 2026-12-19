"""ElevenLabs audio output follows the effective request format."""

from celeste.mime_types import AudioMimeType
from celeste.modalities.audio.providers.elevenlabs.text_to_speech import (
    ElevenLabsTextToSpeechAudioClient,
    ElevenLabsTextToSpeechAudioStream,
)
from tests.unit_tests.conftest import async_iter


def test_pcm_rate_is_available_without_a_container_header() -> None:
    client = object.__new__(ElevenLabsTextToSpeechAudioClient)
    audio = client._parse_content(
        {"audio_bytes": b"audio", "output_format": "pcm_24000"}
    )
    assert audio.mime_type == AudioMimeType.PCM
    assert audio.metadata["sample_rate"] == 24000


async def test_stream_uses_the_format_sent_to_elevenlabs() -> None:
    events = [{"data": b"audio", "output_format": "pcm_24000"}]
    stream = ElevenLabsTextToSpeechAudioStream(
        async_iter(events), output_format="mp3_44100_128"
    )
    async for _ in stream:
        pass
    audio = stream.output.content
    assert audio.data == b"audio"
    assert audio.mime_type == AudioMimeType.PCM
    assert audio.metadata["sample_rate"] == 24000
