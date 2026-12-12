"""Videos providers."""

from celeste.client import ClientSelector
from celeste.core import Provider

from ..client import VideosClient
from .byteplus import BytePlusVideosClient
from .google import GoogleVideosClient
from .xai import XAIVideosClient

PROVIDERS: dict[Provider, ClientSelector[VideosClient]] = {
    Provider.BYTEPLUS: BytePlusVideosClient,
    Provider.GOOGLE: GoogleVideosClient,
    Provider.XAI: XAIVideosClient,
}
