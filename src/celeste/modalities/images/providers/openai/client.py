"""OpenAI images client."""

from typing import Any

from celeste.artifacts import ImageArtifact
from celeste.mime_types import ImageMimeType
from celeste.parameters import ParameterMapper
from celeste.providers.openai.images import config
from celeste.providers.openai.images.client import (
    OpenAIImagesClient as OpenAIImagesMixin,
)
from celeste.providers.openai.images.streaming import (
    OpenAIImagesStream as _OpenAIImagesStream,
)
from celeste.types import ImageContent
from celeste.utils import build_data_url

from ...client import ImagesClient
from ...io import (
    ImageChunk,
    ImageInput,
)
from ...streaming import ImagesStream
from .parameters import OPENAI_PARAMETER_MAPPERS

_OUTPUT_FORMAT_MIME_TYPES = {
    "jpeg": ImageMimeType.JPEG,
    "png": ImageMimeType.PNG,
    "webp": ImageMimeType.WEBP,
}


class OpenAIImagesStream(_OpenAIImagesStream, ImagesStream):
    """OpenAI streaming for images modality."""

    def _parse_chunk(self, event: dict[str, Any]) -> ImageChunk | None:
        """Attach the declared output format to previews and final images."""
        chunk = super()._parse_chunk(event)
        if chunk is not None and chunk.content.has_content:
            chunk.content.mime_type = _OUTPUT_FORMAT_MIME_TYPES.get(
                event.get("output_format", "")
            )
        return chunk

    def _aggregate_content(self, chunks: list[ImageChunk]) -> ImageArtifact:
        """Aggregate image content from chunks."""
        return chunks[-1].content


class OpenAIImagesClient(OpenAIImagesMixin, ImagesClient):
    """OpenAI images client."""

    _generate_endpoint = config.OpenAIImagesEndpoint.CREATE_IMAGE
    _edit_endpoint = config.OpenAIImagesEndpoint.CREATE_EDIT

    @classmethod
    def parameter_mappers(cls) -> list[ParameterMapper[ImageContent]]:
        return OPENAI_PARAMETER_MAPPERS

    def _init_request(self, inputs: ImageInput) -> dict[str, Any]:
        """Initialize request from inputs."""
        request: dict[str, Any] = {"prompt": inputs.prompt}
        if inputs.image is not None:
            request["images"] = [{"image_url": build_data_url(inputs.image)}]
        return request

    def _parse_content(
        self,
        response_data: dict[str, Any],
    ) -> ImageContent:
        """Parse content from response."""
        data = super()._parse_content(response_data)
        images: list[ImageArtifact] = []
        mime_type = _OUTPUT_FORMAT_MIME_TYPES.get(
            response_data.get("output_format", "")
        )

        for image_data in data:
            if b64_json := image_data.get("b64_json"):
                images.append(ImageArtifact(data=b64_json, mime_type=mime_type))
            elif url := image_data.get("url"):
                images.append(ImageArtifact(url=url, mime_type=mime_type))
            else:
                msg = "No image URL or base64 data in response"
                raise ValueError(msg)

        return images[0] if len(images) == 1 else images

    def _stream_class(self) -> type[ImagesStream]:
        """Return the Stream class for this provider."""
        return OpenAIImagesStream


__all__ = ["OpenAIImagesClient", "OpenAIImagesStream"]
