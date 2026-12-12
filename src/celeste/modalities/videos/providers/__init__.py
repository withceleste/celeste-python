"""Videos providers."""

from celeste.client import ClientMapEntry
from celeste.core import Provider

from ..client import VideosClient
from .byteplus import BytePlusVideosClient
from .google import GoogleVideosBackendSelector
from .xai import XAIVideosClient

PROVIDERS: dict[Provider, ClientMapEntry[VideosClient]] = {
    Provider.BYTEPLUS: BytePlusVideosClient,
    Provider.GOOGLE: GoogleVideosBackendSelector,
    Provider.XAI: XAIVideosClient,
}
