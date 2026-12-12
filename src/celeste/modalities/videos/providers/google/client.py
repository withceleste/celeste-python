"""Google videos client."""

from typing import ClassVar

from celeste.auth import Authentication
from celeste.models import Model
from celeste.providers.google.interactions.config import BASE_URL

from ...client import VideosClient
from .models import GOOGLE_OMNI_MODELS, GOOGLE_VEO_MODELS

_VEO_MODEL_IDS = frozenset(m.id for m in GOOGLE_VEO_MODELS)
_OMNI_MODEL_IDS = frozenset(m.id for m in GOOGLE_OMNI_MODELS)


class GoogleVideosClient(VideosClient):
    """Base client for Google videos backends."""

    _default_base_url: ClassVar[str] = BASE_URL

    @classmethod
    def _select_client(
        cls, model: Model, auth: Authentication
    ) -> type["GoogleVideosClient"]:
        """Select Veo or Interactions by model ID."""
        from .interactions import GoogleInteractionsVideosClient
        from .veo import GoogleVeoVideosClient

        if model.id in _VEO_MODEL_IDS:
            return GoogleVeoVideosClient
        if model.id in _OMNI_MODEL_IDS:
            return GoogleInteractionsVideosClient
        msg = f"Unknown Google videos model: {model.id}"
        raise ValueError(msg)


__all__ = ["GoogleVideosClient"]
