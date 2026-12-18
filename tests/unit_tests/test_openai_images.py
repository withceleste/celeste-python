"""OpenAI Images size, quality and format contracts."""

import pytest

from celeste import Modality, create_client
from celeste.auth import NoAuth
from celeste.mime_types import ImageMimeType
from celeste.modalities.images.io import ImageInput
from celeste.modalities.images.providers.openai.client import (
    OpenAIImagesClient,
    OpenAIImagesStream,
)
from tests.unit_tests.conftest import async_iter


@pytest.mark.parametrize(
    ("model", "size", "quality"),
    [
        ("gpt-image-2", "auto", "low"),
        ("gpt-image-2.6-flare", "1536x864", "xhigh"),
        ("gpt-image-2.6-sunburst", "832x800", "max"),
    ],
)
def test_openai_image_options(model: str, size: str, quality: str) -> None:
    client = create_client(Modality.IMAGES, model=model, auth=NoAuth())
    body = client._build_request(
        ImageInput(prompt="Hills"), aspect_ratio=size, quality=quality
    )
    assert body["size"] == size
    assert body["quality"] == quality


async def test_openai_preserves_declared_output_format() -> None:
    data = {"b64_json": "YQ=="}
    client = object.__new__(OpenAIImagesClient)
    image = client._parse_content({"data": [data], "output_format": "jpeg"})
    assert not isinstance(image, list)
    assert image.mime_type == ImageMimeType.JPEG
    event = {"type": "image_edit.completed", "output_format": "webp", **data}
    stream = OpenAIImagesStream(async_iter([event]))
    async for _ in stream:
        pass
    result = stream.output.content
    assert not isinstance(result, list)
    assert result.mime_type == ImageMimeType.WEBP
