import pytest

from celeste import Modality, create_client
from celeste.artifacts import ImageArtifact
from celeste.auth import NoAuth
from celeste.exceptions import ConstraintViolationError, StreamEventError
from celeste.mime_types import ImageMimeType
from celeste.modalities.images.io import ImageInput
from celeste.modalities.images.providers.byteplus.client import (
    BytePlusImagesClient,
    BytePlusImagesStream,
)
from tests.unit_tests.conftest import async_iter


def test_edit_image_precedes_reference_images() -> None:
    client = create_client(
        modality=Modality.IMAGES, model="seedream-4-0-250828", auth=NoAuth()
    )
    inputs = ImageInput(
        prompt="Add a blue circle",
        image=ImageArtifact(data=b"abc", mime_type=ImageMimeType.PNG),
    )
    primary = "data:image/png;base64,YWJj"
    assert client._init_request(inputs)["image"] == primary

    request = client._build_request(
        inputs,
        reference_images=[
            ImageArtifact(url="https://example.com/style.png"),
            ImageArtifact(data=b"ref", mime_type=ImageMimeType.JPEG),
        ],
    )
    assert request["image"] == [
        primary,
        "https://example.com/style.png",
        "data:image/jpeg;base64,cmVm",
    ]


def test_pro_exact_dimensions_need_no_sixteen_pixel_alignment() -> None:
    client = create_client(
        modality=Modality.IMAGES,
        model="dola-seedream-5-0-pro-260628",
        auth=NoAuth(),
    )
    inputs = ImageInput(prompt="A red circle")
    request = client._build_request(inputs, aspect_ratio="1500x1000")
    assert request["size"] == "1500x1000"
    for size in ("512x512", "4096x4096", "4096x240"):
        with pytest.raises(ConstraintViolationError):
            client._build_request(inputs, aspect_ratio=size)


async def test_seedream_series_keeps_successful_images_in_order() -> None:
    items: list[dict[str, object]] = [
        {"url": "https://example.org/first.png"},
        {"error": {"message": "unavailable"}},
        {"b64_json": "YQ==", "output_format": "png"},
    ]
    client = object.__new__(BytePlusImagesClient)
    images = client._parse_content({"data": items})
    assert isinstance(images, list)
    assert images[0].url == items[0]["url"]
    assert images[1].data == b"a"
    events = [
        {"type": "image_generation.partial_succeeded", **items[0]},
        {"type": "image_generation.partial_failed", **items[1]},
        {"type": "image_generation.partial_succeeded", **items[2]},
        {"type": "image_generation.completed"},
    ]
    stream = BytePlusImagesStream(async_iter(events))
    async for _ in stream:
        pass
    assert stream.output.content == images
    assert stream.output.finish_reason is not None
    assert stream.output.finish_reason.reason == "completed"


async def test_seedream_fatal_error_after_a_success() -> None:
    stream = BytePlusImagesStream(
        async_iter(
            [
                {"type": "image_generation.partial_succeeded", "b64_json": "YQ=="},
                {"type": "error", "error": {"message": "generation failed"}},
            ]
        )
    )
    with pytest.raises(StreamEventError, match="generation failed"):
        async for _ in stream:
            pass
