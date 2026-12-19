"""Google audio client (Interactions API)."""

import base64
from typing import Any

from celeste.artifacts import AudioArtifact
from celeste.mime_types import AudioMimeType
from celeste.parameters import ParameterMapper
from celeste.providers.google.interactions import config
from celeste.providers.google.interactions.client import (
    GoogleInteractionsClient as GoogleInteractionsMixin,
)
from celeste.providers.google.interactions.streaming import (
    GoogleInteractionsStream as _GoogleInteractionsStream,
)
from celeste.types import AudioContent
from celeste.utils.mime import split_sample_rate

from ...client import AudioClient
from ...io import AudioChunk, AudioInput
from ...streaming import AudioStream
from .parameters import GOOGLE_PARAMETER_MAPPERS, OutputFormatMapper

# Interactions audio mime strings → celeste audio mime types
GOOGLE_AUDIO_MIME_TYPES: dict[str, AudioMimeType] = {
    wire: mime for mime, wire in OutputFormatMapper.mime_map.items()
} | {"audio/mpeg": AudioMimeType.MP3}


def build_audio_artifact(
    part: dict[str, Any], data: bytes | str | None
) -> AudioArtifact:
    """Build an audio artifact from inline data or a URI and format details."""
    mime_type, sample_rate = split_sample_rate(part.get("mime_type") or "")
    metadata = {key: part[key] for key in ("sample_rate", "channels") if part.get(key)}
    if sample_rate:
        metadata.setdefault("sample_rate", sample_rate)
    return AudioArtifact(
        data=data,
        url=None if data else part.get("uri"),
        mime_type=GOOGLE_AUDIO_MIME_TYPES.get(mime_type.lower(), AudioMimeType.PCM),
        metadata=metadata,
    )


class GoogleAudioStream(_GoogleInteractionsStream, AudioStream):
    """Google streaming for audio modality (Interactions API)."""

    _audio_meta: dict[str, Any]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._audio_meta = {}

    def _parse_chunk_content(self, event_data: dict[str, Any]) -> bytes | None:
        """Extract audio bytes from a step.delta event."""
        if event_data.get("event_type") != "step.delta":
            return None
        delta = event_data.get("delta", {})
        if delta.get("type") != "audio":
            return None
        for key in ("mime_type", "sample_rate", "channels"):
            if delta.get(key) is not None:
                self._audio_meta.setdefault(key, delta[key])
        return base64.b64decode(delta["data"]) if delta.get("data") else None

    def _aggregate_content(self, chunks: list[AudioChunk]) -> AudioArtifact:
        """Aggregate audio bytes from chunks into AudioArtifact."""
        audio_bytes = b"".join(chunk.content for chunk in chunks if chunk.content)
        return build_audio_artifact(self._audio_meta, audio_bytes)


class GoogleAudioClient(GoogleInteractionsMixin, AudioClient):
    """Google audio client (Interactions API TTS and music generation)."""

    _speak_endpoint = config.GoogleInteractionsEndpoint.CREATE_INTERACTION
    _generate_endpoint = config.GoogleInteractionsEndpoint.CREATE_INTERACTION

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[AudioContent]]:
        return GOOGLE_PARAMETER_MAPPERS

    def _init_request(self, inputs: AudioInput) -> dict[str, Any]:
        """Initialize request with text input."""
        return {
            "input": inputs.text,
            "response_format": {"type": "audio"},
        }

    def _parse_content(
        self,
        response_data: dict[str, Any],
    ) -> AudioArtifact:
        """Parse the final generated audio block from model_output steps."""
        steps = super()._parse_content(response_data)
        audio_part: dict[str, Any] | None = None
        for step in steps:
            if step.get("type") != "model_output":
                continue
            for part in step.get("content", []):
                if part.get("type") != "audio" or not (
                    part.get("data") or part.get("uri")
                ):
                    continue
                audio_part = part
        if audio_part is not None:
            return build_audio_artifact(audio_part, audio_part.get("data"))
        msg = "No audio content in response"
        raise ValueError(msg)

    def _build_metadata(self, response_data: dict[str, Any]) -> dict[str, Any]:
        """Retain ordered lyrics and structure without copying audio payloads."""
        metadata = super()._build_metadata(response_data)
        text_blocks = [
            part
            for step in response_data.get("steps", [])
            if step.get("type") == "model_output"
            for part in step.get("content", [])
            if part.get("type") == "text"
        ]
        if text_blocks:
            metadata["text_blocks"] = text_blocks
        return metadata

    def _stream_class(self) -> type[AudioStream]:
        """Return the Stream class for this provider."""
        return GoogleAudioStream


__all__ = ["GoogleAudioClient", "GoogleAudioStream"]
