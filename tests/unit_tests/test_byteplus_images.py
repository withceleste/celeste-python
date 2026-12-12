import pytest

from celeste import Modality, create_client
from celeste.artifacts import ImageArtifact
from celeste.auth import NoAuth
from celeste.exceptions import ConstraintViolationError
from celeste.mime_types import ImageMimeType
from celeste.modalities.images.io import ImageInput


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
