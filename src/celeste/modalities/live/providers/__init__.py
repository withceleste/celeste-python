"""Live providers."""

from celeste.client import ClientSelector
from celeste.core import Provider

from ..client import LiveClient
from .google import GoogleLiveClient
from .openai import OpenAILiveClient

PROVIDERS: dict[Provider, ClientSelector[LiveClient]] = {
    Provider.GOOGLE: GoogleLiveClient,
    Provider.OPENAI: OpenAILiveClient,
}
