"""ElevenLabs provider for audio modality."""

from .client import ElevenLabsAudioBackendSelector
from .models import MODELS

__all__ = ["MODELS", "ElevenLabsAudioBackendSelector"]
