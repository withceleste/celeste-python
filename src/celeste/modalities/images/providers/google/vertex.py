"""Google images client (Vertex / GenerateContent, GoogleADC auth only)."""

from typing import Any

from celeste.artifacts import ImageArtifact
from celeste.mime_types import ImageMimeType
from celeste.parameters import ParameterMapper
from celeste.providers.google.generate_content import config
from celeste.providers.google.generate_content.client import (
    GoogleGenerateContentClient as GoogleGenerateContentMixin,
)
from celeste.providers.google.utils import build_media_part
from celeste.types import ImageContent

from ...io import ImageFinishReason, ImageInput
from .client import GoogleImagesClient
from .parameters import GOOGLE_VERTEX_PARAMETER_MAPPERS


class GoogleVertexImagesClient(GoogleGenerateContentMixin, GoogleImagesClient):
    """Google images client (Vertex / GenerateContent)."""

    _edit_endpoint = config.GoogleGenerateContentEndpoint.GENERATE_CONTENT

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[ImageContent]]:
        return GOOGLE_VERTEX_PARAMETER_MAPPERS

    def _init_request(self, inputs: ImageInput) -> dict[str, Any]:
        """Initialize request for Gemini image generation/edit."""
        parts: list[dict[str, Any]] = []

        # Edit uses an input image (generation omits it)
        if inputs.image is not None:
            parts.append(build_media_part(inputs.image))

        parts.append({"text": inputs.prompt})

        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"],
                "imageConfig": {},
            },
        }

    def _parse_content(
        self,
        response_data: dict[str, Any],
    ) -> ImageContent:
        """Parse image artifacts from Gemini candidates."""
        candidates = super()._parse_content(response_data)
        artifacts: list[ImageArtifact] = []
        for candidate in candidates:
            content = candidate.get("content") or {}
            for part in content.get("parts") or []:
                if part.get("thought"):
                    continue
                inline_data = part.get("inlineData") or {}
                if data := (inline_data.get("data") or "").strip():
                    mime_type = inline_data.get("mimeType", ImageMimeType.PNG)
                    artifacts.append(ImageArtifact(data=data, mime_type=mime_type))

        if not artifacts:
            return ImageArtifact()
        if len(artifacts) == 1:
            return artifacts[0]
        return artifacts

    def _parse_finish_reason(self, response_data: dict[str, Any]) -> ImageFinishReason:
        """Parse finish reason from response."""
        finish_reason = super()._parse_finish_reason(response_data)
        candidates = response_data.get("candidates", [])
        finish_message = candidates[0].get("finishMessage") if candidates else None
        return ImageFinishReason(reason=finish_reason.reason, message=finish_message)


__all__ = ["GoogleVertexImagesClient"]
