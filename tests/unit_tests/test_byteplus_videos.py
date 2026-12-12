"""BytePlus video generation task polling."""

from unittest.mock import AsyncMock

import httpx
import pytest

from celeste import Modality, create_client
from celeste.artifacts import VideoArtifact
from celeste.auth import NoAuth
from celeste.modalities.videos import VideosClient
from celeste.providers.byteplus.videos import config


def _client(
    monkeypatch: pytest.MonkeyPatch, *responses: dict[str, object]
) -> VideosClient:
    """Submit one task and allow exactly the supplied status responses."""
    client = create_client(
        modality=Modality.VIDEOS,
        model="dreamina-seedance-2-5-260628",
        auth=NoAuth(),
    )
    post = AsyncMock(return_value=httpx.Response(200, json={"id": "cgt-123"}))
    get = AsyncMock(side_effect=[httpx.Response(200, json=data) for data in responses])
    monkeypatch.setattr(config, "POLLING_INTERVAL", 0)
    monkeypatch.setattr(client.http_client, "post", post)
    monkeypatch.setattr(client.http_client, "get", get)
    return client


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ({"status": "cancelled"}, "cancelled"),
        ({"status": "expired", "error": None}, "expired"),
        ({"status": "unexpected"}, "unexpected"),
        ({}, "has no status"),
        (
            {"status": "failed", "error": {"message": "Invalid input"}},
            "failed: Invalid input",
        ),
    ],
)
async def test_polling_stops_on_unsuccessful_task(
    monkeypatch: pytest.MonkeyPatch, response: dict[str, object], message: str
) -> None:
    client = _client(monkeypatch, response)

    with pytest.raises(ValueError) as exc_info:
        await client.generate("A rolling wave")
    assert str(exc_info.value) == f"BytePlus task cgt-123 {message}"


async def test_polling_continues_until_success(monkeypatch: pytest.MonkeyPatch) -> None:
    result = {
        "status": "succeeded",
        "content": {"video_url": "https://example.com/v.mp4"},
    }
    client = _client(monkeypatch, {"status": "queued"}, {"status": "running"}, result)

    output = await client.generate("A rolling wave")
    assert isinstance(output.content, VideoArtifact)
    assert output.content.url == "https://example.com/v.mp4"
