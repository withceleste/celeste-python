"""Unit tests for audio transcription request building."""

import pytest

from celeste import Modality, Operation, Provider, create_client
from celeste.artifacts import AudioArtifact
from celeste.auth import NoAuth
from celeste.exceptions import ConstraintViolationError
from celeste.mime_types import AudioMimeType
from celeste.modalities.audio import AudioInput
from celeste.modalities.audio.providers.elevenlabs import ElevenLabsAudioClient
from celeste.modalities.audio.providers.elevenlabs.speech_to_text import (
    ElevenLabsSpeechToTextAudioClient,
)
from celeste.modalities.audio.providers.elevenlabs.text_to_speech import (
    ElevenLabsTextToSpeechAudioClient,
)
from celeste.modalities.audio.providers.groq import GroqAudioClient
from celeste.modalities.audio.providers.mistral import MistralAudioClient
from celeste.modalities.audio.providers.openai import OpenAIAudioClient

type _Transcriber = (
    ElevenLabsSpeechToTextAudioClient
    | GroqAudioClient
    | MistralAudioClient
    | OpenAIAudioClient
)

# Provider -> (transcriber, model id, request fields beyond the file).
_TRANSCRIBERS: dict[Provider, tuple[type[_Transcriber], str, dict[str, str]]] = {
    Provider.ELEVENLABS: (
        ElevenLabsSpeechToTextAudioClient,
        "scribe_v2",
        {"model_id": "scribe_v2", "language_code": "en"},
    ),
    Provider.GROQ: (
        GroqAudioClient,
        "whisper-large-v3-turbo",
        {
            "model": "whisper-large-v3-turbo",
            "response_format": "json",
            "language": "en",
        },
    ),
    Provider.MISTRAL: (
        MistralAudioClient,
        "voxtral-mini-latest",
        {"model": "voxtral-mini-latest", "language": "en"},
    ),
    Provider.OPENAI: (
        OpenAIAudioClient,
        "gpt-4o-mini-transcribe",
        {
            "model": "gpt-4o-mini-transcribe",
            "response_format": "json",
            "language": "en",
        },
    ),
}


def _client(provider: Provider) -> _Transcriber:
    backend, model, _ = _TRANSCRIBERS[provider]
    client = create_client(
        Modality.AUDIO,
        Operation.TRANSCRIBE,
        provider=provider,
        model=model,
        auth=NoAuth(),
    )
    assert isinstance(client, backend)
    return client


@pytest.mark.parametrize("provider", list(_TRANSCRIBERS))
def test_transcription_request_and_transcript_text(provider: Provider) -> None:
    audio = AudioArtifact(data=b"fake-audio", mime_type=AudioMimeType.WAV)
    client = _client(provider)

    assert client._init_request(AudioInput(audio=audio)) == {"file": audio}
    request = client._build_request(AudioInput(audio=audio), language="en")
    assert request["file"] is audio
    assert request == {"file": audio, **_TRANSCRIBERS[provider][2]}
    assert client._parse_content({"text": "hello world"}) == "hello world"


@pytest.mark.parametrize(
    ("model", "backend", "speak_endpoint", "transcribe_endpoint"),
    [
        (
            "eleven_v4",
            ElevenLabsTextToSpeechAudioClient,
            "/v1/text-to-speech/{voice_id}",
            None,
        ),
        ("scribe_v2", ElevenLabsSpeechToTextAudioClient, None, "/v1/speech-to-text"),
    ],
)
def test_elevenlabs_selects_backend_by_model(
    model: str,
    backend: type[ElevenLabsAudioClient],
    speak_endpoint: str | None,
    transcribe_endpoint: str | None,
) -> None:
    client = create_client(
        Modality.AUDIO, provider=Provider.ELEVENLABS, model=model, auth=NoAuth()
    )
    assert isinstance(client, ElevenLabsAudioClient)
    assert type(client) is backend
    assert client._speak_endpoint == speak_endpoint
    assert client._transcribe_endpoint == transcribe_endpoint


def test_elevenlabs_transcription_temperature_range() -> None:
    client = _client(Provider.ELEVENLABS)
    audio = AudioArtifact(data=b"fake-audio", mime_type=AudioMimeType.WAV)
    inputs = AudioInput(audio=audio)

    for temperature in (0.0, 1.25, 2.0):
        request = client._build_request(inputs, temperature=temperature)
        assert request["temperature"] == temperature
    for temperature in (-0.01, 2.01):
        with pytest.raises(ConstraintViolationError):
            client._build_request(inputs, temperature=temperature)


def test_elevenlabs_rejects_unknown_audio_model() -> None:
    with (
        pytest.warns(UserWarning, match="not registered"),
        pytest.raises(ValueError, match="Unknown ElevenLabs audio model"),
    ):
        create_client(
            Modality.AUDIO, provider=Provider.ELEVENLABS, model="unknown", auth=NoAuth()
        )


def test_openai_parse_usage_drops_duration_only_usage() -> None:
    usage = {"usage": {"type": "duration", "seconds": 2.5}}
    assert _client(Provider.OPENAI)._parse_usage(usage) == {}


def test_openai_parse_usage_maps_token_usage() -> None:
    tokens = {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}
    usage = {"usage": {"type": "tokens", **tokens}}
    assert _client(Provider.OPENAI)._parse_usage(usage) == tokens


def test_openai_build_metadata_promotes_duration_usage() -> None:
    metadata = _client(Provider.OPENAI)._build_metadata(
        {
            "text": "hello",
            "language": "en",
            "usage": {"type": "duration", "seconds": 2.5},
        }
    )
    assert metadata["language"] == "en"
    assert metadata["duration"] == 2.5
    assert "text" not in metadata["raw_response"]


@pytest.mark.parametrize("output_format", ["text", "verbose_json", "srt", "vtt"])
def test_openai_transcription_format_is_not_an_audio_codec(output_format: str) -> None:
    audio = AudioArtifact(data=b"audio", mime_type=AudioMimeType.WAV)
    body = _client(Provider.OPENAI)._build_request(
        AudioInput(audio=audio), output_format=output_format
    )
    assert body["response_format"] == output_format


def test_mistral_retains_requested_and_served_model() -> None:
    metadata = _client(Provider.MISTRAL)._build_metadata(
        {"model": "voxtral-mini-2602", "language": "en"}
    )
    assert metadata["model"] == "voxtral-mini-latest"
    assert metadata["response_model"] == "voxtral-mini-2602"
    assert metadata["language"] == "en"


async def test_whisper_rejects_declared_raw_pcm() -> None:
    client = create_client(Modality.AUDIO, model="whisper-1", auth=NoAuth())
    audio = AudioArtifact(data=b"audio", mime_type=AudioMimeType.PCM)
    with pytest.raises(ConstraintViolationError):
        await client.transcribe(audio)
