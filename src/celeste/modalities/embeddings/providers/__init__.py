"""Embeddings providers."""

from celeste.client import ClientSelector
from celeste.core import Provider

from ..client import EmbeddingsClient
from .google import GoogleEmbeddingsClient

PROVIDERS: dict[Provider, ClientSelector[EmbeddingsClient]] = {
    Provider.GOOGLE: GoogleEmbeddingsClient,
}
