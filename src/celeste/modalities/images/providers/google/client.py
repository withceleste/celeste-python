"""Google images client."""

from typing import Any, ClassVar

from celeste.auth import Authentication
from celeste.core import UsageField
from celeste.models import Model
from celeste.providers.google.auth import GoogleADC
from celeste.providers.google.interactions.config import BASE_URL
from celeste.types import ImageContent

from ...client import ImagesClient
from ...io import ImageUsage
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

    def _get_usage(
        self, response_data: dict[str, Any], content: ImageContent
    ) -> ImageUsage:
        """Count returned images after decoding, alongside Google's token usage."""
        artifacts = content if isinstance(content, list) else [content]
        usage = self._parse_usage(response_data)
        usage[UsageField.NUM_IMAGES] = sum(image.has_content for image in artifacts)
        return ImageUsage.model_validate(usage)


__all__ = ["GoogleImagesClient"]
