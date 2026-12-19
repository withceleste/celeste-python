"""ElevenLabs text-to-speech audio backend."""

from typing import Any

from celeste.artifacts import AudioArtifact
from celeste.parameters import ParameterMapper
from celeste.providers.elevenlabs.text_to_speech import config
from celeste.providers.elevenlabs.text_to_speech.client import (
    ElevenLabsTextToSpeechClient as ElevenLabsTextToSpeechMixin,
)
from celeste.providers.elevenlabs.text_to_speech.streaming import (
    ElevenLabsTextToSpeechStream as _ElevenLabsTextToSpeechStream,
)
from celeste.types import AudioContent

from ...io import (
    AudioChunk,
    AudioInput,
)
from ...streaming import AudioStream
from .client import ElevenLabsAudioClient
from .parameters import ELEVENLABS_TEXT_TO_SPEECH_PARAMETER_MAPPERS


def build_audio_artifact(data: bytes, output_format: str | None) -> AudioArtifact:
    """Describe the actual audio format requested on the wire."""
    mime_type = ElevenLabsTextToSpeechMixin._map_output_format_to_mime_type(
        output_format
    )
    artifact = AudioArtifact(data=data, mime_type=mime_type)
    if output_format:
        parts = output_format.split("_")
        if len(parts) > 1 and parts[1].isdigit():
            artifact.metadata["sample_rate"] = int(parts[1])
    return artifact


class ElevenLabsTextToSpeechAudioStream(_ElevenLabsTextToSpeechStream, AudioStream):
    """ElevenLabs streaming for audio modality."""

    def _aggregate_content(self, chunks: list[AudioChunk]) -> AudioArtifact:
        """Aggregate audio content from chunks into AudioArtifact."""
        audio_bytes = b"".join(chunk.content for chunk in chunks if chunk.content)
        event = chunks[0].metadata["event_data"]
        return build_audio_artifact(audio_bytes, event.get("output_format"))


class ElevenLabsTextToSpeechAudioClient(
    ElevenLabsTextToSpeechMixin, ElevenLabsAudioClient
):
    """ElevenLabs audio client (TTS)."""

    _speak_endpoint = config.ElevenLabsTextToSpeechEndpoint.CREATE_SPEECH

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[AudioContent]]:
        return ELEVENLABS_TEXT_TO_SPEECH_PARAMETER_MAPPERS

    def _init_request(self, inputs: AudioInput) -> dict[str, Any]:
        """Initialize request with text input."""
        return {"text": inputs.text}

    def _parse_content(
        self,
        response_data: dict[str, Any],
    ) -> AudioArtifact:
        """Extract audio bytes from response."""
        audio_bytes = response_data.get("audio_bytes")
        if not audio_bytes:
            msg = "No audio data in response"
            raise ValueError(msg)

        return build_audio_artifact(audio_bytes, response_data.get("output_format"))

    def _stream_class(self) -> type[AudioStream]:
        """Return the Stream class for this provider."""
        return ElevenLabsTextToSpeechAudioStream


__all__ = ["ElevenLabsTextToSpeechAudioClient", "ElevenLabsTextToSpeechAudioStream"]
