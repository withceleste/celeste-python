"""Google text client."""

from typing import ClassVar

from celeste.auth import Authentication
from celeste.models import Model
from celeste.providers.google.auth import GoogleADC
from celeste.providers.google.interactions.config import BASE_URL

from ...client import TextClient


class GoogleTextClient(TextClient):
    """Base client for Google text backends."""

    _default_base_url: ClassVar[str] = BASE_URL

    @classmethod
    def _select_client(
        cls, model: Model, auth: Authentication
    ) -> type["GoogleTextClient"]:
        """Use Vertex for GoogleADC and Interactions for API keys."""
        from .interactions import GoogleInteractionsTextClient
        from .vertex import GoogleVertexTextClient

        if isinstance(auth, GoogleADC):
            return GoogleVertexTextClient
        return GoogleInteractionsTextClient


__all__ = ["GoogleTextClient"]
