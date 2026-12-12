"""ElevenLabs audio client."""

from typing import ClassVar

from celeste.auth import Authentication
from celeste.models import Model
from celeste.providers.elevenlabs.text_to_speech.config import BASE_URL

from ...client import AudioClient
from .models import ELEVENLABS_STT_MODELS, ELEVENLABS_TTS_MODELS

_TTS_MODEL_IDS = frozenset(m.id for m in ELEVENLABS_TTS_MODELS)
_STT_MODEL_IDS = frozenset(m.id for m in ELEVENLABS_STT_MODELS)


class ElevenLabsAudioClient(AudioClient):
    """Base client for ElevenLabs audio backends."""

    _default_base_url: ClassVar[str] = BASE_URL

    @classmethod
    def _select_client(
        cls, model: Model, auth: Authentication
    ) -> type["ElevenLabsAudioClient"]:
        """Select text-to-speech or speech-to-text by model ID."""
        from .speech_to_text import ElevenLabsSpeechToTextAudioClient
        from .text_to_speech import ElevenLabsTextToSpeechAudioClient

        if model.id in _TTS_MODEL_IDS:
            return ElevenLabsTextToSpeechAudioClient
        if model.id in _STT_MODEL_IDS:
            return ElevenLabsSpeechToTextAudioClient
        msg = f"Unknown ElevenLabs audio model: {model.id}"
        raise ValueError(msg)


__all__ = ["ElevenLabsAudioClient"]
