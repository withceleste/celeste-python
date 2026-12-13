"""Google download credential isolation and asynchronous ADC."""

import asyncio
import json
import pickle  # nosec B403
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic import SecretStr

import celeste
from celeste import Modality, Model, Operation, Provider, create_client
from celeste.artifacts import VideoArtifact
from celeste.auth import AuthHeader
from celeste.credentials import credentials as sdk_credentials
from celeste.mime_types import VideoMimeType
from celeste.providers.google.auth import GoogleADC

from ._http_helpers import _mock_http, _sse

_GOOGLE_FILE = (
    "https://generativelanguage.googleapis.com/v1beta/files/123:download?alt=media"
)
_OMNI = "gemini-omni-1.2-flash"


def _media(*parts: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "status": "completed",
            "steps": [{"type": "model_output", "content": list(parts)}],
        },
    )


@pytest.mark.parametrize("adc", [False, True])
async def test_google_download_auth_is_scoped_to_each_hops_origin(
    adc: bool,
) -> None:
    credentials = (
        {"Authorization": "Bearer test", "x-goog-user-project": "test-project"}
        if adc
        else {"x-goog-api-key": "test"}
    )
    auth = (
        GoogleADC(project_id="test-project")
        if adc
        else AuthHeader(secret="test", header="x-goog-api-key", prefix="")  # nosec B106
    )
    host = "storage.googleapis.com" if adc else "generativelanguage.googleapis.com"
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/bucket/start":
            return httpx.Response(302, headers={"location": "/same-origin"})
        if request.url.path == "/same-origin":
            return httpx.Response(
                302, headers={"location": "https://external.test/final"}
            )
        if request.url.path == "/final":
            return httpx.Response(302, headers={"location": f"https://{host}/back"})
        return httpx.Response(200, content=b"video")

    async with _mock_http(handle):
        with patch.object(GoogleADC, "get_headers", return_value=credentials):
            for url in (
                f"http://{host}/file",
                f"https://{host}:8443/file",
                f"https://{host}.external.test/file",
                "https://external.test/file",
            ):
                result = await VideoArtifact(url=url).download(auth=auth)
                assert result.data == b"video"
                assert all(key not in seen[-1].headers for key in credentials)
            seen.clear()
            url = "gs://bucket/start" if adc else f"https://{host}/bucket/start"
            await VideoArtifact(url=url).download(auth=auth)
            assert len(seen) == 4
            for request in seen[:2]:
                assert all(
                    request.headers[key] == value for key, value in credentials.items()
                )
            for request in seen[2:]:
                assert all(key not in request.headers for key in credentials)


async def test_generated_video_uses_the_key_sent_for_each_request() -> None:
    client = create_client(Modality.VIDEOS, model=_OMNI, api_key="original")
    auth = client.auth
    assert isinstance(auth, AuthHeader)
    sent: list[str] = []
    downloaded: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        key = request.headers["x-goog-api-key"]
        if request.method == "POST":
            sent.append(key)
            auth.secret = SecretStr("rotated")
            return _media({"type": "video", "uri": _GOOGLE_FILE})
        assert "x-request-only" not in request.headers
        downloaded.append(key)
        return httpx.Response(200, content=b"video")

    async with _mock_http(handle):
        first, second, third = await asyncio.gather(
            client.generate("first"),
            client.generate(
                "second",
                extra_body={"response_format": None},
                extra_headers={"x-goog-api-key": "override", "x-request-only": "test"},
            ),
            celeste.videos.generate("third", model=_OMNI, api_key="namespace"),
        )
        assert first.content == second.content == third.content
        assert sent == ["original", "override", "namespace"]
        assert not downloaded
        del client
        await third.content.download()
        await first.model_copy(deep=True).content.download()
        await second.content.download()
        assert downloaded == ["namespace", "original", "override"]


async def test_copying_the_response_payload_keeps_download_access() -> None:
    client = create_client(Modality.VIDEOS, model=_OMNI, api_key="original")
    parse = client._parse_content

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return _media({"type": "video", "uri": _GOOGLE_FILE})
        if request.headers.get("x-goog-api-key") != "original":
            return httpx.Response(403)
        return httpx.Response(200, content=b"video")

    async with _mock_http(handle):
        with patch.object(
            type(client), "_parse_content", side_effect=lambda data: parse(dict(data))
        ):
            result = await client.generate("wave")
        assert (await result.content.download()).data == b"video"


async def test_private_artifact_only_reuses_auth_for_its_original_url() -> None:
    client = create_client(Modality.VIDEOS, model=_OMNI, api_key="generation-secret")
    keys: list[str | None] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return _media({"type": "video", "uri": _GOOGLE_FILE})
        keys.append(request.headers.get("x-goog-api-key"))
        return httpx.Response(200, content=b"video")

    async with _mock_http(handle):
        with patch.object(sdk_credentials, "google_api_key", SecretStr("unrelated")):
            response = await client.generate("wave")
            serialized = response.model_dump_json()
            pickled = pickle.dumps(response)
            assert "generation-secret" not in serialized
            assert b"generation-secret" not in pickled
            assert "generation-secret" not in repr(response)
            original = response.content
            restored = type(response).model_validate_json(serialized).content
            # Only deserialize the fixture created in memory by this test.
            unpickled = pickle.loads(pickled).content  # nosec B301
            assert original == restored == unpickled
            await restored.download()
            await unpickled.download()
            await original.model_copy(
                update={"url": _GOOGLE_FILE + "&other=1"}
            ).download()
            assert keys == [None, None, None]
            await restored.download(auth=client.auth)
            await restored.download(api_key="from-json")
            await original.download(api_key=SecretStr("override"))
            local = await original.download()
            assert keys[3:] == [
                "generation-secret",
                "from-json",
                "override",
                "generation-secret",
            ]
            assert original.url == _GOOGLE_FILE and local.url is None
            local.url, local.data = original.url, None
            await local.download()
            assert keys[-1] is None


@pytest.mark.parametrize(
    ("base_url", "extra_headers"),
    [
        ("https://gateway.test", None),
        ("http://generativelanguage.googleapis.com", None),
        (None, {"X-Goog-Api-Key": "second"}),
        (None, {"Authorization": "Bearer other"}),
    ],
)
async def test_untrusted_or_ambiguous_generation_never_binds_credentials(
    base_url: str | None, extra_headers: dict[str, str] | None
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return _media({"type": "video", "uri": _GOOGLE_FILE})
        assert (
            "x-goog-api-key" not in request.headers
            and "authorization" not in request.headers
        )
        return httpx.Response(200, content=b"video")

    client = create_client(
        Modality.VIDEOS,
        model=_OMNI,
        provider=Provider.GOOGLE,
        base_url=base_url,
        api_key="private",
    )
    async with _mock_http(handle):
        response = await client.generate("wave", extra_headers=extra_headers)
        await response.content.download()


async def test_sync_download_can_be_used_as_inline_video_for_edit() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "video"
        if request.method == "GET":
            return httpx.Response(200, content=b"mp4")
        body = json.loads(request.content)
        if isinstance(body["input"], list):
            part = body["input"][0]
            assert "uri" not in part and part["data"] == "bXA0"
            return _media({"type": "video", "data": "ZWRpdA=="})
        return _media({"type": "video", "uri": _GOOGLE_FILE})

    def generate_and_edit() -> None:
        output = celeste.videos.sync.generate("wave", model=_OMNI, api_key="video")
        local = output.content.sync.download()
        client = create_client(Modality.VIDEOS, model=_OMNI, api_key="video")
        assert client.sync.edit(local, "sunset").content.get_bytes() == b"edit"

    async with _mock_http(handle):
        await asyncio.to_thread(generate_and_edit)


async def test_interactions_downloads_individual_images_and_audio() -> None:
    signed = _GOOGLE_FILE + "&X-Goog-Signature=a%2Fb"

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            if json.loads(request.content)["response_format"]["type"] == "image":
                return _media(
                    {"type": "image", "uri": _GOOGLE_FILE},
                    {"type": "image", "data": "YWJj"},
                    {"type": "image", "uri": signed},
                )
            return _media({"type": "audio", "uri": _GOOGLE_FILE})
        if str(request.url) == signed:
            assert "x-goog-api-key" not in request.headers
            return httpx.Response(200, content=b"signed")
        if request.headers["x-goog-api-key"] == "audio":
            return httpx.Response(302, headers={"location": signed})
        assert request.headers["x-goog-api-key"] == "images"
        return httpx.Response(200, content=b"image")

    async with _mock_http(handle):
        images = await celeste.images.generate(
            "trees", model="gemini-2.5-flash-image", api_key="images"
        )
        assert isinstance(images.content, list)
        assert [(await item.download()).get_bytes() for item in images.content] == [
            b"image",
            b"abc",
            b"signed",
        ]
        audio = await celeste.audio.generate(
            "waves", model="lyria-3-clip-preview", api_key="audio"
        )
        assert (await audio.content.download()).get_bytes() == b"signed"


async def test_veo_download_refreshes_adc_for_the_returned_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "celeste.modalities.videos.providers.google.client._VEO_MODEL_IDS",
        frozenset({"veo-test"}),
    )
    monkeypatch.setattr("celeste.providers.google.veo.config.POLL_INTERVAL", 0)
    auth = GoogleADC(project_id="test-project")
    model = Model(
        id="veo-test",
        display_name="Veo",
        provider=Provider.GOOGLE,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
    )
    client = create_client(
        Modality.VIDEOS, provider=Provider.GOOGLE, model=model, auth=auth
    )

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(":predictLongRunning"):
            return httpx.Response(200, json={"name": "operations/123"})
        if request.url.path.endswith(":fetchPredictOperation"):
            video = {
                "gcsUri": "gs://bucket/clip%20name%2F1.mp4",
                "mimeType": "video/mp4",
            }
            return httpx.Response(
                200, json={"done": True, "response": {"videos": [video]}}
            )
        assert (
            str(request.url)
            == "https://storage.googleapis.com/bucket/clip%20name%2F1.mp4"
        )
        assert request.headers["authorization"] == "Bearer refreshed"
        return httpx.Response(200, content=b"mp4")

    async with _mock_http(handle):
        with patch.object(
            GoogleADC, "get_headers", return_value={"Authorization": "Bearer initial"}
        ):
            output = await client.generate("ocean")
        with patch.object(
            GoogleADC, "get_headers", return_value={"Authorization": "Bearer refreshed"}
        ):
            copied = output.content.model_copy(deep=True)
            local = await copied.download()
            assert local.data == b"mp4"
            assert local.mime_type == VideoMimeType.MP4
            restored = VideoArtifact.model_validate_json(copied.model_dump_json())
            with pytest.raises(ValueError, match="GoogleADC"):
                await restored.download()
            assert (await restored.download(auth=auth)).data == b"mp4"


async def test_overridden_adc_headers_do_not_grant_storage_access() -> None:
    headers = {"Authorization": "Bearer other"}

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.headers["authorization"] == "Bearer other"
        headers.clear()
        return _media({"type": "video", "uri": "gs://bucket/video"})

    client = create_client(Modality.VIDEOS, model=_OMNI, auth=GoogleADC())
    async with _mock_http(handle):
        with patch.object(
            GoogleADC, "get_headers", return_value={"Authorization": "Bearer initial"}
        ):
            output = await client.generate("wave", extra_headers=headers)
            with pytest.raises(ValueError, match="GoogleADC"):
                await output.content.download()


async def test_storage_download_can_use_separate_credentials_for_the_exact_object() -> (
    None
):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert request.headers["x-goog-api-key"] == "generation"
            return _media({"type": "video", "uri": "gs://bucket/%2F?generation=123"})
        assert request.url.raw_path == b"/bucket/%2F?generation=123"
        assert "x-goog-api-key" not in request.headers
        assert request.headers["authorization"] == "Bearer storage"
        return httpx.Response(200, content=b"video")

    async with _mock_http(handle):
        response = await celeste.videos.generate(
            "wave", model=_OMNI, api_key="generation"
        )
        with pytest.raises(ValueError, match="GoogleADC"):
            await response.content.download()
        with patch.object(
            GoogleADC, "get_headers", return_value={"Authorization": "Bearer storage"}
        ):
            assert (await response.content.download(auth=GoogleADC())).data == b"video"


@pytest.mark.parametrize(
    "url",
    [
        "gs:///file",
        "gs://bucket",
        "gs://bucket/?generation=123",
        "gs://user@bucket/file",
        "gs://bucket:8000/file",
    ],
)
async def test_invalid_gcs_urls_fail_before_credential_discovery(url: str) -> None:
    with (
        patch.object(GoogleADC, "get_headers", side_effect=AssertionError),
        pytest.raises(ValueError, match="bucket/object"),
    ):
        await VideoArtifact(url=url).download(auth=GoogleADC())


async def test_google_download_rejects_mismatched_credentials() -> None:
    with pytest.raises(ValueError, match="GoogleADC"):
        await VideoArtifact(url="gs://bucket/file").download(api_key="wrong")
    with pytest.raises(ValueError, match="Google API key"):
        await VideoArtifact(url=_GOOGLE_FILE).download(auth=GoogleADC())


async def test_adc_discovery_and_refresh_are_offloaded_and_shared() -> None:
    google_auth = pytest.importorskip("google.auth")
    auth = GoogleADC()
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    threads: list[int] = []
    credentials = SimpleNamespace(valid=False, token="test")  # nosec B106

    def refresh(_: object) -> None:
        threads.append(threading.get_ident())
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        credentials.valid = True

    credentials.refresh = refresh

    def discover(**_: object) -> tuple[Any, str]:
        threads.append(threading.get_ident())
        return credentials, "test-project"

    text = create_client(
        modality=Modality.TEXT,
        provider=Provider.GOOGLE,
        model="gemini-3.5-flash-lite",
        auth=auth,
    )
    embeddings = create_client(
        modality=Modality.EMBEDDINGS, provider=Provider.GOOGLE, auth=auth
    )
    payload = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    def handle(request: httpx.Request) -> httpx.Response:
        assert "/projects/test-project/" in request.url.path
        if "streamGenerateContent" in request.url.path:
            return _sse(payload)
        if "embedContent" in request.url.path:
            return httpx.Response(200, json={"embedding": {"values": [0.1]}})
        return httpx.Response(200, json=payload)

    async def consume() -> str:
        stream = text.stream.generate("hello")
        _ = [chunk async for chunk in stream]
        return stream.output.content

    async with _mock_http(handle):
        with patch.object(google_auth, "default", discover):
            tasks = [
                asyncio.create_task(text.generate("hello")),
                asyncio.create_task(consume()),
                asyncio.create_task(embeddings.embed(text=["a", "b"])),
            ]
            try:
                await asyncio.wait_for(entered.wait(), 2)
                assert all(thread != threading.get_ident() for thread in threads)
            finally:
                release.set()
            unary, streamed, vectors = await asyncio.gather(*tasks)
    assert unary.content == streamed == "ok"
    assert len(vectors.content) == 2
    assert len(threads) == 2  # One discovery and one refresh across concurrent calls.
