"""Google images client (Interactions API — default path)."""

from collections.abc import Iterator
from typing import Any

from celeste.artifacts import ImageArtifact
from celeste.core import UsageField
from celeste.mime_types import ImageMimeType
from celeste.parameters import ParameterMapper
from celeste.providers.google.interactions import config
from celeste.providers.google.interactions.client import (
    GoogleInteractionsClient as GoogleInteractionsMixin,
)
from celeste.providers.google.utils import build_content_part
from celeste.types import ImageContent, RawUsage

from ...io import ImageInput
from .client import GoogleImagesClient
from .parameters import GOOGLE_INTERACTIONS_PARAMETER_MAPPERS


def _image_parts(steps: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Yield generated image sources, preferring inline data over a URI."""
    for step in steps:
        if step.get("type") != "model_output":
            continue
        for part in step.get("content") or []:
            if part.get("type") != "image":
                continue
            mime_type = part.get("mime_type", ImageMimeType.PNG)
            if data := (part.get("data") or "").strip():
                yield {"data": data, "mime_type": mime_type}
            elif uri := (part.get("uri") or "").strip():
                yield {"url": uri, "mime_type": mime_type}


class GoogleInteractionsImagesClient(GoogleInteractionsMixin, GoogleImagesClient):
    """Google images client (Interactions API)."""

    _edit_endpoint = config.GoogleInteractionsEndpoint.CREATE_INTERACTION

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[ImageContent]]:
        return GOOGLE_INTERACTIONS_PARAMETER_MAPPERS

    def _init_request(self, inputs: ImageInput) -> dict[str, Any]:
        """Initialize request for Gemini image generation/edit."""
        parts: list[dict[str, Any]] = []

        # Edit uses an input image (generation omits it)
        if inputs.image is not None:
            parts.append(build_content_part(inputs.image, "image"))

        parts.append({"type": "text", "text": inputs.prompt})

        return {
            "input": [{"type": "user_input", "content": parts}],
            "response_format": {"type": "image"},
        }

    def _parse_usage(self, response_data: dict[str, Any]) -> RawUsage:
        """Parse usage from response."""
        usage = super()._parse_usage(response_data)
        num_images = sum(1 for _ in _image_parts(response_data.get("steps") or []))
        return {**usage, UsageField.NUM_IMAGES: num_images}

    def _parse_content(
        self,
        response_data: dict[str, Any],
    ) -> ImageContent:
        """Parse image artifacts from the model_output step."""
        steps = super()._parse_content(response_data)
        artifacts = [ImageArtifact(**part) for part in _image_parts(steps)]

        if not artifacts:
            return ImageArtifact()
        if len(artifacts) == 1:
            return artifacts[0]
        return artifacts


__all__ = ["GoogleInteractionsImagesClient"]
