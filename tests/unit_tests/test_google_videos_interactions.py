"""Unit tests for Google videos provider Veo/Interactions dispatch and wire shape."""

import pytest

from celeste import Model, create_client
from celeste.artifacts import ImageArtifact, VideoArtifact
from celeste.core import Modality, Operation, Provider
from celeste.exceptions import ValidationError
from celeste.mime_types import ImageMimeType, VideoMimeType
from celeste.modalities.videos.io import VideoInput
from celeste.modalities.videos.providers.google import GoogleVideosClient
from celeste.modalities.videos.providers.google.interactions import (
    GoogleInteractionsVideosClient,
)
from celeste.modalities.videos.providers.google.veo import GoogleVeoVideosClient
from celeste.providers.google.auth import GoogleADC

IMAGE = ImageArtifact(data=b"img", mime_type=ImageMimeType.PNG)


def _model(model_id: str) -> Model:
    return Model(
        id=model_id,
        provider=Provider.GOOGLE,
        display_name=model_id,
        operations={Modality.VIDEOS: {Operation.GENERATE, Operation.EDIT}},
    )


def _client(model: Model | None = None) -> GoogleVideosClient:
    client = create_client(
        modality=Modality.VIDEOS,
        model=model,
        provider=Provider.GOOGLE,
        api_key="test",
    )
    assert isinstance(client, GoogleVideosClient)
    return client


def test_veo_model_dispatches_to_veo_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "celeste.modalities.videos.providers.google.client._VEO_MODEL_IDS",
        frozenset({"veo-test"}),
    )
    client = _client(_model("veo-test"))
    assert type(client) is GoogleVeoVideosClient


@pytest.mark.parametrize(
    "video", [{"gcsUri": "gs://bucket/result.mp4"}, {"bytesBase64Encoded": "dmlk"}]
)
def test_vertex_veo_parses_video_without_mutating_response(video: dict) -> None:
    client = GoogleVeoVideosClient(
        model=_model("veo-test"),
        provider=Provider.GOOGLE,
        auth=GoogleADC(project_id="test"),
    )
    response = {"response": {"videos": [{**video, "mimeType": "video/mp4"}]}}
    artifact = client._parse_content(response)
    assert isinstance(artifact, VideoArtifact)
    assert artifact.url == video.get("gcsUri")
    assert artifact.data == (b"vid" if "bytesBase64Encoded" in video else None)
    assert response["response"]["videos"][0] == {**video, "mimeType": "video/mp4"}


def test_google_video_defaults_to_omni_on_interactions() -> None:
    client = _client()
    assert client.model.id == "gemini-omni-1.2-flash"
    assert type(client) is GoogleInteractionsVideosClient


def test_unknown_model_raises() -> None:
    with pytest.raises(ValueError, match="Unknown Google videos model"):
        _client(_model("veo-99-unknown"))


def test_interactions_init_request_generate_is_string_input() -> None:
    client = _client()

    request = client._init_request(VideoInput(prompt="a rolling marble"))

    assert request == {
        "input": "a rolling marble",
        "response_format": {"type": "video"},
    }


def test_interactions_init_request_edit_sends_video_part_and_task() -> None:
    client = _client()

    request = client._init_request(
        VideoInput(
            prompt="make the mirror ripple",
            video=VideoArtifact(data=b"vid", mime_type=VideoMimeType.MP4),
        )
    )

    assert request["input"] == [
        {"type": "video", "data": "dmlk", "mime_type": "video/mp4"},
        {"type": "text", "text": "make the mirror ripple"},
    ]
    assert request["generation_config"] == {"video_config": {"task": "edit"}}
    assert request["response_format"] == {"type": "video"}


def test_first_frame_cannot_replace_video_edit() -> None:
    video = VideoArtifact(data=b"vid", mime_type=VideoMimeType.MP4)
    with pytest.raises(ValidationError, match="first_frame"):
        _client()._build_request(
            VideoInput(prompt="edit", video=video), first_frame=IMAGE
        )


def test_interactions_build_request_first_and_last_frame() -> None:
    client = _client()

    request = client._build_request(
        VideoInput(prompt="animate this"),
        first_frame=IMAGE,
        last_frame=IMAGE,
        aspect_ratio="9:16",
    )

    parts = request["input"]
    assert [p["type"] for p in parts] == ["image", "image", "text"]
    assert parts[-1] == {"type": "text", "text": "animate this"}
    assert request["generation_config"]["video_config"]["task"] == "image_to_video"
    assert request["response_format"]["aspect_ratio"] == "9:16"


@pytest.mark.parametrize(
    ("video", "task", "part_types"),
    [
        (None, "reference_to_video", ["image", "image", "text"]),
        (
            VideoArtifact(data=b"vid", mime_type=VideoMimeType.MP4),
            "edit",
            ["video", "image", "image", "text"],
        ),
    ],
)
def test_interactions_build_request_reference_images(
    video: VideoArtifact | None, task: str, part_types: list[str]
) -> None:
    client = _client()

    request = client._build_request(
        VideoInput(prompt="a cat with yarn", video=video),
        reference_images=[IMAGE, IMAGE],
    )

    assert request["generation_config"]["video_config"]["task"] == task
    assert [part["type"] for part in request["input"]] == part_types


@pytest.mark.parametrize(
    ("part", "data", "url"),
    [
        ({"type": "video", "mime_type": "video/mp4", "data": "dmlk"}, b"vid", None),
        (
            {"type": "video", "mime_type": "video/mp4", "uri": "https://f/x"},
            None,
            "https://f/x",
        ),
    ],
)
def test_interactions_parse_content_video_variants(
    part: dict, data: bytes | None, url: str | None
) -> None:
    client = _client()

    artifact = client._parse_content(
        {"status": "completed", "steps": [{"type": "model_output", "content": [part]}]}
    )

    assert isinstance(artifact, VideoArtifact)
    assert artifact.data == data
    assert artifact.url == url
    assert artifact.mime_type == VideoMimeType.MP4
