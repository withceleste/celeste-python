"""Audio providers."""

from celeste.client import ClientMapEntry
from celeste.core import Provider

from ..client import AudioClient
from .elevenlabs import ElevenLabsAudioBackendSelector
from .google import GoogleAudioClient
from .gradium import GradiumAudioClient
from .groq import GroqAudioClient
from .mistral import MistralAudioClient
from .openai import OpenAIAudioClient

PROVIDERS: dict[Provider, ClientMapEntry[AudioClient]] = {
    Provider.ELEVENLABS: ElevenLabsAudioBackendSelector,
    Provider.GOOGLE: GoogleAudioClient,
    Provider.GRADIUM: GradiumAudioClient,
    Provider.GROQ: GroqAudioClient,
    Provider.MISTRAL: MistralAudioClient,
    Provider.OPENAI: OpenAIAudioClient,
}
