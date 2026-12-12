"""Google images client."""

from typing import ClassVar

from celeste.auth import Authentication
from celeste.models import Model
from celeste.providers.google.auth import GoogleADC
from celeste.providers.google.interactions.config import BASE_URL

from ...client import ImagesClient
from .models import MODELS

_MODEL_IDS = frozenset(m.id for m in MODELS)


class GoogleImagesClient(ImagesClient):
    """Base client for Google images backends."""

    _default_base_url: ClassVar[str] = BASE_URL

    @classmethod
    def _select_client(
        cls, model: Model, auth: Authentication
    ) -> type["GoogleImagesClient"]:
        """Use Vertex for GoogleADC and Interactions for API keys."""
        from .interactions import GoogleInteractionsImagesClient
        from .vertex import GoogleVertexImagesClient

        if model.id not in _MODEL_IDS:
            msg = f"Unknown Google images model: {model.id}"
            raise ValueError(msg)
        if isinstance(auth, GoogleADC):
            return GoogleVertexImagesClient
        return GoogleInteractionsImagesClient


__all__ = ["GoogleImagesClient"]
