"""Google videos backend selection."""

from typing import ClassVar

from celeste.auth import Authentication
from celeste.client import BackendSelector
from celeste.models import Model
from celeste.providers.google.interactions.config import BASE_URL

from ...client import VideosClient
from .interactions import GoogleInteractionsVideosClient
from .models import GOOGLE_OMNI_MODELS, GOOGLE_VEO_MODELS
from .veo import GoogleVeoVideosClient

_VEO_MODEL_IDS = frozenset(m.id for m in GOOGLE_VEO_MODELS)
_OMNI_MODEL_IDS = frozenset(m.id for m in GOOGLE_OMNI_MODELS)


class GoogleVideosBackendSelector(BackendSelector[VideosClient]):
    """Use the Veo API for Veo models and Interactions for Omni models."""

    _default_base_url: ClassVar[str] = BASE_URL

    @staticmethod
    def select(model: Model, auth: Authentication) -> type[VideosClient]:
        if model.id in _VEO_MODEL_IDS:
            return GoogleVeoVideosClient
        if model.id in _OMNI_MODEL_IDS:
            return GoogleInteractionsVideosClient
        msg = f"Unknown Google videos model: {model.id}"
        raise ValueError(msg)


__all__ = ["GoogleVideosBackendSelector"]
