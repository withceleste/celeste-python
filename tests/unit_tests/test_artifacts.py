import base64
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

import celeste
from celeste import Provider
from celeste.artifacts import (
    Artifact,
    AudioArtifact,
    DocumentArtifact,
    ImageArtifact,
    VideoArtifact,
)
from celeste.auth import NoAuth
from celeste.mime_types import (
    AudioMimeType,
    DocumentMimeType,
    ImageMimeType,
    VideoMimeType,
)
from celeste.providers.google.utils import build_content_part, build_media_part
from celeste.utils import build_data_url

from ._http_helpers import _mock_http


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"url": "https://example.com/file"}, True),
        ({"data": b"data"}, True),
        ({"path": "file.bin"}, True),
        ({"url": " ", "path": "\t", "data": b""}, False),
        ({}, False),
    ],
)
def test_has_content(fields: dict[str, Any], expected: bool) -> None:
    assert Artifact(**fields).has_content is expected


@pytest.mark.parametrize(
    ("artifact_type", "valid_mime", "invalid_mime"),
    [
        (ImageArtifact, ImageMimeType.PNG, VideoMimeType.MP4),
        (VideoArtifact, VideoMimeType.MP4, AudioMimeType.MP3),
        (AudioArtifact, AudioMimeType.MP3, ImageMimeType.PNG),
        (DocumentArtifact, DocumentMimeType.PDF, ImageMimeType.PNG),
    ],
)
def test_specialized_artifact_mime_boundary(
    artifact_type: type[Artifact], valid_mime: object, invalid_mime: object
) -> None:
    assert artifact_type(data=b"content", mime_type=valid_mime).mime_type == valid_mime
    with pytest.raises(ValidationError, match="mime_type"):
        artifact_type(data=b"content", mime_type=invalid_mime)


def test_get_bytes_prefers_data_then_reads_path(tmp_path: Path) -> None:
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"disk")

    assert Artifact(data=b"memory", path=str(path)).get_bytes() == b"memory"
    assert Artifact(path=str(path)).get_bytes() == b"disk"


async def test_download_prefers_local_sources_and_detaches_the_copy(
    tmp_path: Path,
) -> None:
    path = tmp_path / "sound.mp3"
    path.write_bytes(b"disk")
    source = AudioArtifact(
        data=b"memory",
        path=str(path),
        url="https://unused.test/file",
        mime_type=AudioMimeType.MP3,
        metadata={"sample_rate": 44100},
    )
    local = await source.download()
    assert local == AudioArtifact(
        data=b"memory", mime_type=AudioMimeType.MP3, metadata={"sample_rate": 44100}
    )
    local.metadata.clear()
    assert source.metadata == {"sample_rate": 44100}
    assert source.path == str(path) and source.url == "https://unused.test/file"
    on_disk = source.model_copy(update={"data": None})
    assert (await on_disk.download()).get_bytes() == b"disk"


def test_sync_download_preserves_document_type_and_content() -> None:
    source = DocumentArtifact(data=b"pdf", mime_type=DocumentMimeType.PDF)
    local = source.sync.download()
    assert isinstance(local, DocumentArtifact)
    assert local is not source and local == source


async def test_download_rejects_missing_content_and_conflicting_credentials(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="no data"):
        await Artifact(path=" ", url="\t").download()
    empty = tmp_path / "empty"
    empty.touch()
    with pytest.raises(ValueError, match="empty"):
        await Artifact(path=str(empty)).download()
    with pytest.raises(ValueError, match="api_key or auth"):
        await Artifact(data=b"inline").download(api_key="unused", auth=NoAuth())


@pytest.mark.parametrize("artifact", [Artifact(), Artifact(url="https://example.com")])
def test_get_bytes_requires_local_content(artifact: Artifact) -> None:
    with pytest.raises(ValueError, match="data or path"):
        artifact.get_bytes()


def test_build_data_url_requires_mime_type() -> None:
    with pytest.raises(ValueError, match="MIME type"):
        build_data_url(Artifact(data=b"unknown"))


def test_data_json_and_base64_round_trip() -> None:
    raw = b"binary content"
    encoded = Artifact(data=raw).model_dump(mode="json")["data"]

    assert encoded == base64.b64encode(raw).decode("ascii")
    assert (
        Artifact.model_validate_json(Artifact(data=raw).model_dump_json()).data == raw
    )
    assert Artifact(data=raw).get_base64() == encoded


async def test_xai_inline_image_does_not_fetch_its_url() -> None:
    image = {"url": "https://cdn.test/image", "b64_json": "YWJj"}

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        return httpx.Response(200, json={"data": [image]})

    async with _mock_http(handle):
        response = await celeste.images.generate(
            "tree", model="grok-imagine-image-2.0", api_key="xai"
        )
        assert isinstance(response.content, ImageArtifact)
        assert response.content.url == image["url"]
        assert await response.content.download() == ImageArtifact(data=b"abc")


async def test_bfl_download_supplies_bytes_for_topaz_upscale() -> None:
    png = b"\x89PNG\r\n\x1a\nimage"
    signed_url = "https://cdn.test/image?signature=a%2Fb"

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/flux-3.1-image"):
            return httpx.Response(200, json={"polling_url": "https://api.bfl.ai/poll"})
        if path == "/poll":
            return httpx.Response(
                200, json={"status": "Ready", "result": {"sample": signed_url}}
            )
        if str(request.url) == signed_url:
            assert "x-key" not in request.headers
            return httpx.Response(200, content=png)
        if path.endswith("/enhance/async"):
            assert png in request.content and b"image/png" in request.content
            return httpx.Response(200, json={"process_id": "1"})
        if path.endswith("/status/1"):
            return httpx.Response(200, json={"status": "Completed"})
        assert path.endswith("/download/1")
        return httpx.Response(200, json={"download_url": "https://cdn.test/upscaled"})

    async with _mock_http(handle):
        generated = await celeste.images.generate(
            "tree", model="flux-3.1-image", provider=Provider.BFL, api_key="bfl"
        )
        assert isinstance(generated.content, ImageArtifact)
        local = await generated.content.download()
        result = await celeste.images.upscale(
            image=local,
            model="Standard V2",
            provider=Provider.TOPAZLABS,
            api_key="topaz",
        )
        assert isinstance(result.content, ImageArtifact)
        assert result.content.url == "https://cdn.test/upscaled"


def test_artifact_restores_binary_data_and_mime_type() -> None:
    original = Artifact(data=b"\xff\x00", mime_type=ImageMimeType.PNG)
    restored = Artifact.model_validate_json(original.model_dump_json())
    assert restored.data == original.data
    assert restored.mime_type is ImageMimeType.PNG


def test_artifact_accepts_wrapped_base64() -> None:
    assert Artifact.model_validate({"data": "YWJj\r\nZA=="}).data == b"abcd"


def test_artifact_rejects_corrupt_base64() -> None:
    with pytest.raises(ValidationError):
        AudioArtifact.model_validate_json('{"data":"YWJj!!!!"}')


def test_blank_path_leaves_remote_url_usable() -> None:
    image = ImageArtifact(url="https://example.com/image.png", path="  ")
    assert build_data_url(image) == image.url


def test_local_image_takes_precedence_over_remote_url() -> None:
    image = ImageArtifact(
        data=b"abc", mime_type=ImageMimeType.PNG, url="https://example.org/stale.png"
    )
    assert build_data_url(image) == "data:image/png;base64,YWJj"
    assert build_media_part(image)["inline_data"]["data"] == "YWJj"
    assert build_content_part(image, "image")["data"] == "YWJj"
