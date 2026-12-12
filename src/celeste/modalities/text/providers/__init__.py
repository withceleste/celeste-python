"""Text providers."""

from celeste.client import ClientSelector
from celeste.core import Provider

from ..client import TextClient
from .anthropic import AnthropicTextClient
from .cohere import CohereTextClient
from .deepseek import DeepSeekTextClient
from .google import GoogleTextClient
from .groq import GroqTextClient
from .huggingface import HuggingFaceTextClient
from .meta import MetaTextClient
from .mistral import MistralTextClient
from .moonshot import MoonshotTextClient
from .ollama import OllamaTextClient
from .openai import OpenAITextClient
from .openrouter import OpenRouterTextClient
from .xai import XAITextClient

PROVIDERS: dict[Provider, ClientSelector[TextClient]] = {
    Provider.ANTHROPIC: AnthropicTextClient,
    Provider.COHERE: CohereTextClient,
    Provider.DEEPSEEK: DeepSeekTextClient,
    Provider.GOOGLE: GoogleTextClient,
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
