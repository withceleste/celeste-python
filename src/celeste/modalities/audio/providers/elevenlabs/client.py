"""ElevenLabs audio backend selection."""

from typing import ClassVar

from celeste.auth import Authentication
from celeste.client import BackendSelector
from celeste.models import Model
from celeste.providers.elevenlabs.text_to_speech.config import BASE_URL

from ...client import AudioClient
from .models import ELEVENLABS_STT_MODELS, ELEVENLABS_TTS_MODELS
from .speech_to_text import ElevenLabsSpeechToTextAudioClient
from .text_to_speech import ElevenLabsTextToSpeechAudioClient

_TTS_MODEL_IDS = frozenset(m.id for m in ELEVENLABS_TTS_MODELS)
_STT_MODEL_IDS = frozenset(m.id for m in ELEVENLABS_STT_MODELS)


class ElevenLabsAudioBackendSelector(BackendSelector[AudioClient]):
    """Select text-to-speech or speech-to-text by model ID."""

    _default_base_url: ClassVar[str] = BASE_URL

    @staticmethod
    def select(model: Model, auth: Authentication) -> type[AudioClient]:
        if model.id in _TTS_MODEL_IDS:
            return ElevenLabsTextToSpeechAudioClient
        if model.id in _STT_MODEL_IDS:
            return ElevenLabsSpeechToTextAudioClient
        msg = f"Unknown ElevenLabs audio model: {model.id}"
        raise ValueError(msg)


__all__ = ["ElevenLabsAudioBackendSelector"]
