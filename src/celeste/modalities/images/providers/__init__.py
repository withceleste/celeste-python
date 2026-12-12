"""Images providers."""

from celeste.client import ClientMapEntry
from celeste.core import Provider

from ..client import ImagesClient
from .bfl import BFLImagesClient
from .byteplus import BytePlusImagesClient
from .google import GoogleImagesBackendSelector
from .ollama import OllamaImagesClient
from .openai import OpenAIImagesClient
from .topazlabs import TopazLabsImagesClient
from .xai import XAIImagesClient

PROVIDERS: dict[Provider, ClientMapEntry[ImagesClient]] = {
    Provider.BFL: BFLImagesClient,
    Provider.BYTEPLUS: BytePlusImagesClient,
    Provider.GOOGLE: GoogleImagesBackendSelector,
    Provider.OLLAMA: OllamaImagesClient,
    Provider.OPENAI: OpenAIImagesClient,
    Provider.TOPAZLABS: TopazLabsImagesClient,
    Provider.XAI: XAIImagesClient,
}
