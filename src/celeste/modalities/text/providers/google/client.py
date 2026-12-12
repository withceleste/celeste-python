"""Google text backend selection."""

from typing import ClassVar

from celeste.auth import Authentication
from celeste.client import BackendSelector
from celeste.models import Model
from celeste.providers.google.auth import GoogleADC
from celeste.providers.google.interactions.config import BASE_URL

from ...client import TextClient
from .interactions import GoogleInteractionsTextClient
from .vertex import GoogleVertexTextClient


class GoogleTextBackendSelector(BackendSelector[TextClient]):
    """Use Vertex for GoogleADC and Interactions for API keys."""

    _default_base_url: ClassVar[str] = BASE_URL

    @staticmethod
    def select(model: Model, auth: Authentication) -> type[TextClient]:
        if isinstance(auth, GoogleADC):
            return GoogleVertexTextClient
        return GoogleInteractionsTextClient


__all__ = ["GoogleTextBackendSelector"]
