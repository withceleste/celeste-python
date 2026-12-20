"""Google images client."""

from typing import Any, ClassVar

from celeste.auth import Authentication
from celeste.core import Modality, UsageField
from celeste.models import Model, get_model
from celeste.providers.google.auth import GoogleADC
from celeste.providers.google.interactions.config import BASE_URL
from celeste.types import ImageContent

from ...client import ImagesClient
from ...io import ImageUsage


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

        registered = get_model(model.id, model.provider)
        if registered is None or Modality.IMAGES not in registered.operations:
            msg = f"Unknown Google images model: {model.id}"
            raise ValueError(msg)
        if isinstance(auth, GoogleADC):
            return GoogleVertexImagesClient
        return GoogleInteractionsImagesClient

    def _get_usage(
        self, response_data: dict[str, Any], content: ImageContent
    ) -> ImageUsage:
        """Count returned images after decoding, alongside Google's token usage."""
        usage = self._parse_usage(response_data)
        usage[UsageField.NUM_IMAGES] = len(content) if isinstance(content, list) else 1
        return self._usage_class.model_validate(usage)


__all__ = ["GoogleImagesClient"]
