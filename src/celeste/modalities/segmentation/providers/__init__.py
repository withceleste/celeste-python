"""Segmentation providers."""

from celeste.client import ClientSelector
from celeste.core import Provider

from ..client import SegmentationClient
from .fal import FalSegmentationClient

PROVIDERS: dict[Provider, ClientSelector[SegmentationClient]] = {
    Provider.FAL: FalSegmentationClient,
}
