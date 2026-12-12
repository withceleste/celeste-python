"""Google images backend selection."""

from typing import ClassVar

from celeste.auth import Authentication
from celeste.client import BackendSelector
from celeste.models import Model
from celeste.providers.google.auth import GoogleADC
from celeste.providers.google.interactions.config import BASE_URL

from ...client import ImagesClient
from .interactions import GoogleInteractionsImagesClient
from .models import MODELS
from .vertex import GoogleVertexImagesClient

_MODEL_IDS = frozenset(m.id for m in MODELS)


class GoogleImagesBackendSelector(BackendSelector[ImagesClient]):
    """Use Vertex for GoogleADC and Interactions for API keys."""

    _default_base_url: ClassVar[str] = BASE_URL

    @staticmethod
    def select(model: Model, auth: Authentication) -> type[ImagesClient]:
        if model.id not in _MODEL_IDS:
            msg = f"Unknown Google images model: {model.id}"
            raise ValueError(msg)
        if isinstance(auth, GoogleADC):
            return GoogleVertexImagesClient
        return GoogleInteractionsImagesClient


__all__ = ["GoogleImagesBackendSelector"]
