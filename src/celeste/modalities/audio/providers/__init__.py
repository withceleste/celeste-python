"""Audio providers."""

from celeste.client import ClientSelector
from celeste.core import Provider

from ..client import AudioClient
from .elevenlabs import ElevenLabsAudioClient
from .google import GoogleAudioClient
from .gradium import GradiumAudioClient
from .groq import GroqAudioClient
from .mistral import MistralAudioClient
from .openai import OpenAIAudioClient

PROVIDERS: dict[Provider, ClientSelector[AudioClient]] = {
    Provider.ELEVENLABS: ElevenLabsAudioClient,
    Provider.GOOGLE: GoogleAudioClient,
    Provider.GRADIUM: GradiumAudioClient,
    Provider.GROQ: GroqAudioClient,
    Provider.MISTRAL: MistralAudioClient,
    Provider.OPENAI: OpenAIAudioClient,
}
