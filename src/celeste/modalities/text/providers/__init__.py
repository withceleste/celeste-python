"""Text providers."""

from celeste.client import ClientMapEntry
from celeste.core import Provider

from ..client import TextClient
from .anthropic import AnthropicTextClient
from .cohere import CohereTextClient
from .deepseek import DeepSeekTextClient
from .google import GoogleTextBackendSelector
from .groq import GroqTextClient
from .huggingface import HuggingFaceTextClient
from .meta import MetaTextClient
from .mistral import MistralTextClient
from .moonshot import MoonshotTextClient
from .ollama import OllamaTextClient
from .openai import OpenAITextClient
from .openrouter import OpenRouterTextClient
from .xai import XAITextClient

PROVIDERS: dict[Provider, ClientMapEntry[TextClient]] = {
    Provider.ANTHROPIC: AnthropicTextClient,
    Provider.COHERE: CohereTextClient,
    Provider.DEEPSEEK: DeepSeekTextClient,
    Provider.GOOGLE: GoogleTextBackendSelector,
    Provider.GROQ: GroqTextClient,
    Provider.HUGGINGFACE: HuggingFaceTextClient,
    Provider.META: MetaTextClient,
    Provider.OLLAMA: OllamaTextClient,
    Provider.MISTRAL: MistralTextClient,
    Provider.MOONSHOT: MoonshotTextClient,
    Provider.OPENAI: OpenAITextClient,
    Provider.OPENROUTER: OpenRouterTextClient,
    Provider.XAI: XAITextClient,
}
