"""Unit tests for Google images provider Interactions/Vertex dispatch and wire shape."""

from unittest.mock import patch

import pytest
from pydantic import SecretStr

from celeste import Model, create_client, models, register_models
from celeste.artifacts import ImageArtifact
from celeste.auth import AuthHeader
from celeste.core import Modality, Operation, Provider
from celeste.mime_types import ImageMimeType
from celeste.modalities.images.io import ImageInput
from celeste.modalities.images.providers.google import GoogleImagesClient
from celeste.modalities.images.providers.google.interactions import (
    GoogleInteractionsImagesClient,
)
from celeste.modalities.images.providers.google.vertex import GoogleVertexImagesClient
from celeste.providers.google.auth import GoogleADC
from celeste.providers.google.utils import build_media_part


def _model() -> Model:
    return Model(
        id="gemini-3.1-flash-image",
        provider=Provider.GOOGLE,
        display_name="Nano Banana 2",
        operations={Modality.IMAGES: {Operation.GENERATE, Operation.EDIT}},
    )


def _api_key_auth() -> AuthHeader:
    return AuthHeader(secret=SecretStr("test"), header="x-goog-api-key", prefix="")


def test_api_key_auth_dispatches_to_interactions_backend() -> None:
    client = create_client(
        modality=Modality.IMAGES,
        provider=Provider.GOOGLE,
        model=_model(),
        auth=_api_key_auth(),
    )
    assert isinstance(client, GoogleImagesClient)
    assert type(client) is GoogleInteractionsImagesClient


def test_google_adc_auth_dispatches_to_vertex_backend() -> None:
    client = create_client(
        modality=Modality.IMAGES,
        provider=Provider.GOOGLE,
        model=_model(),
        auth=GoogleADC(project_id="p"),
    )
    assert isinstance(client, GoogleImagesClient)
    assert type(client) is GoogleVertexImagesClient


@pytest.mark.parametrize("use_adc", [False, True], ids=["api-key", "adc"])
def test_create_client_rejects_unknown_google_images_model(use_adc: bool) -> None:
    model = Model(
        id="unknown-google-image-model",
        provider=Provider.GOOGLE,
        display_name="Unknown Google image model",
        operations={Modality.IMAGES: {Operation.GENERATE}},
    )
    auth = GoogleADC(project_id="p") if use_adc else _api_key_auth()

    with pytest.raises(ValueError, match="Unknown Google images model"):
        create_client(
            modality=Modality.IMAGES,
            provider=Provider.GOOGLE,
            model=model,
            auth=auth,
        )


def test_registered_google_image_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models, "_models", models._models.copy())
    custom = _model().model_copy(update={"id": "my-gemini-image"})
    register_models(custom)
    client = create_client(Modality.IMAGES, model=custom.id, auth=_api_key_auth())
    assert type(client) is GoogleInteractionsImagesClient


def test_interactions_init_request_generate_is_text_only() -> None:
    client = GoogleInteractionsImagesClient(
        model=_model(), provider=Provider.GOOGLE, auth=_api_key_auth()
    )

    request = client._init_request(ImageInput(prompt="a nano banana dish"))

    assert request == {
        "input": [
            {
                "type": "user_input",
                "content": [{"type": "text", "text": "a nano banana dish"}],
            }
        ],
        "response_format": {"type": "image"},
    }


def test_interactions_init_request_edit_prepends_image_part() -> None:
    client = GoogleInteractionsImagesClient(
        model=_model(), provider=Provider.GOOGLE, auth=_api_key_auth()
    )

    request = client._init_request(
        ImageInput(
            prompt="add a hat",
            image=ImageArtifact(data=b"abc", mime_type=ImageMimeType.PNG),
        )
    )

    content = request["input"][0]["content"]
    assert request["input"][0]["type"] == "user_input"
    assert content[0]["type"] == "image"
    assert content[0]["data"] == "YWJj"
    assert content[1] == {"type": "text", "text": "add a hat"}


def test_interactions_aspect_ratio_and_quality_map_to_response_format() -> None:
    client = GoogleInteractionsImagesClient(
        model=_model(), provider=Provider.GOOGLE, auth=_api_key_auth()
    )

    request = client._build_request(
        ImageInput(prompt="a nano banana dish"),
        aspect_ratio="16:9",
        quality="2K",
    )

    assert request["response_format"] == {
        "type": "image",
        "aspect_ratio": "16:9",
        "image_size": "2K",
    }


def test_interactions_reference_images_stay_inside_user_input_content() -> None:
    client = GoogleInteractionsImagesClient(
        model=_model(), provider=Provider.GOOGLE, auth=_api_key_auth()
    )

    request = client._build_request(
        ImageInput(prompt="combine these"),
        reference_images=[ImageArtifact(data=b"ref", mime_type=ImageMimeType.PNG)],
    )

    assert request["input"][0]["type"] == "user_input"
    content = request["input"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["data"] == "cmVm"
    assert content[1] == {"type": "text", "text": "combine these"}


async def test_interactions_returns_one_image_from_model_output() -> None:
    client = create_client(Modality.IMAGES, model=_model(), auth=_api_key_auth())

    response_data = {
        "id": "v1_abc",
        "status": "completed",
        "steps": [
            {
                "type": "model_output",
                "content": [
                    {"type": "image", "data": ""},
                    {"type": "image", "data": "YWJj", "mime_type": "image/png"},
                ],
            }
        ],
    }

    with patch.object(type(client), "_make_request", return_value=response_data):
        output = await client.generate("a tree")

    assert output.usage.num_images == 1
    assert output.content == ImageArtifact(data=b"abc", mime_type=ImageMimeType.PNG)


async def test_interactions_counts_only_images_with_data_or_a_uri() -> None:
    client = create_client(Modality.IMAGES, model=_model(), auth=_api_key_auth())
    uri = "https://example.com/image.jpg"
    response = {
        "steps": [
            {"type": "user_input", "content": [{"type": "image", "data": "YWJj"}]},
            {
                "type": "model_output",
                "content": [
                    {"type": "image"},
                    {"type": "image", "data": "", "uri": " "},
                    {"type": "image", "data": "===="},
                    {"type": "image", "data": "YWJj", "uri": uri},
                    {"type": "image", "uri": uri, "mime_type": "image/jpeg"},
                ],
            },
        ],
    }

    with patch.object(type(client), "_make_request", return_value=response):
        output = await client.generate("two images")

    assert output.usage.num_images == 2
    assert output.content == [
        ImageArtifact(data=b"abc", url=uri),
        ImageArtifact(url=uri, mime_type=ImageMimeType.JPEG),
    ]


async def test_vertex_image_other_reports_zero_images_and_keeps_usage() -> None:
    client = create_client(
        Modality.IMAGES, model=_model(), auth=GoogleADC(project_id="p")
    )
    response = {
        "usageMetadata": {"promptTokenCount": 15, "totalTokenCount": 15},
        "candidates": [{"finishReason": "IMAGE_OTHER"}],
    }

    with patch.object(type(client), "_make_request", return_value=response):
        output = await client.generate("a tree")

    assert output.usage.num_images == 0
    assert output.usage.total_tokens == 15
    assert output.finish_reason is not None
    assert output.finish_reason.reason == "IMAGE_OTHER"
    assert output.content == []


async def test_vertex_counts_only_output_images_in_a_candidate() -> None:
    client = create_client(
        Modality.IMAGES, model=_model(), auth=GoogleADC(project_id="p")
    )
    parts = [
        {"thought": True, "inlineData": {"data": "YWJj"}},
        {"inlineData": {"data": "YWJj", "mimeType": "image/jpeg"}},
        {"text": "Next image"},
        {"inlineData": {"data": ""}},
        {"inlineData": {"data": "  "}},
        {"inlineData": {"data": "===="}},
        {"inlineData": {"data": "cmVm"}},
    ]
    response = {"candidates": [{"content": {"parts": parts}}]}
    with patch.object(type(client), "_make_request", return_value=response):
        output = await client.generate("two images")

    assert output.usage.num_images == 2
    assert output.content == [
        ImageArtifact(data=b"abc", mime_type=ImageMimeType.JPEG),
        ImageArtifact(data=b"ref"),
    ]


def test_edit_source_precedes_references_and_uses_local_data() -> None:
    client = GoogleInteractionsImagesClient(
        model=_model(), provider=Provider.GOOGLE, auth=_api_key_auth()
    )
    source = ImageArtifact(
        data=b"abc", mime_type=ImageMimeType.PNG, url="https://example.org/stale.png"
    )
    ref = ImageArtifact(url="https://example.org/style.png")
    request = client._build_request(
        ImageInput(prompt="repaint", image=source), reference_images=[ref]
    )
    image, style, prompt = request["input"][0]["content"]
    assert image["data"] == source.get_base64()
    assert style["uri"] == ref.url
    assert prompt["text"] == "repaint"
    assert build_media_part(source)["inline_data"]["data"] == image["data"]
