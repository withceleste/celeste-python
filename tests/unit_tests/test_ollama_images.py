"""Ollama image stream aggregation."""

import pytest

from celeste.modalities.images.providers.ollama.client import OllamaImagesStream
from tests.unit_tests.conftest import async_iter


async def test_status_only_completion_preserves_last_image() -> None:
    events = [{"image": "YQ=="}, {"image": "Yg=="}, {"done": True}]
    stream = OllamaImagesStream(async_iter(events))
    async for _ in stream:
        pass
    image = stream.output.content
    assert not isinstance(image, list)
    assert image.data == b"b"
    assert stream.output.finish_reason is not None
    assert stream.output.finish_reason.reason == "completed"


async def test_status_without_an_image_is_not_a_result() -> None:
    stream = OllamaImagesStream(async_iter([{"done": True}]))
    with pytest.raises(ValueError, match="No image"):
        async for _ in stream:
            pass
        _ = stream.output
