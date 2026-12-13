"""Static checks for both public client entry points, run by make typecheck."""

from typing import assert_type

import celeste
from celeste import Modality, Operation, Provider
from celeste.artifacts import (
    AudioArtifact,
    DocumentArtifact,
    ImageArtifact,
    VideoArtifact,
)
from celeste.client import ModalityClient
from celeste.modalities.audio import AudioClient, AudioOutput, AudioStream
from celeste.modalities.decision import DecisionClient
from celeste.modalities.embeddings import EmbeddingsClient
from celeste.modalities.images import ImageOutput, ImagesClient
from celeste.modalities.live import LiveClient
from celeste.modalities.segmentation import SegmentationClient
from celeste.modalities.text import TextClient, TextOutput, TextStream
from celeste.modalities.videos import VideoOutput, VideosClient


async def check_create_client(modality: Modality) -> None:
    text = celeste.create_client(
        Modality.TEXT,
        Operation.GENERATE,
        provider=Provider.GOOGLE,
        model="gemini-3.5-flash-lite",
    )
    assert_type(text, TextClient)
    assert_type(await text.generate("hello"), TextOutput)
    assert_type(text.sync.generate("hello"), TextOutput)
    assert_type(text.stream.generate("hello"), TextStream)

    images = celeste.create_client(modality=Modality.IMAGES, provider=Provider.GOOGLE)
    assert_type(images, ImagesClient)
    assert_type(await images.generate("a tree"), ImageOutput)

    videos = celeste.create_client(Modality.VIDEOS, provider=Provider.GOOGLE)
    assert_type(videos, VideosClient)
    response = await videos.generate("a wave")
    assert_type(response, VideoOutput)
    assert_type(await response.content.download(auth=videos.auth), VideoArtifact)
    assert_type(response.content.sync.download(api_key="test"), VideoArtifact)
    assert_type((await response.content.download()).get_bytes(), bytes)

    audio = celeste.create_client(Modality.AUDIO, model="eleven_v4")
    assert_type(audio, AudioClient)
    assert_type(await audio.speak("hello"), AudioOutput)
    assert_type(audio.stream.speak("hello"), AudioStream)

    assert_type(celeste.create_client(Modality.EMBEDDINGS), EmbeddingsClient)
    assert_type(celeste.create_client(Modality.SEGMENTATION), SegmentationClient)
    assert_type(celeste.create_client(Modality.LIVE), LiveClient)
    assert_type(celeste.create_client(Modality.DECISION), DecisionClient)
    assert_type(celeste.create_client(modality), ModalityClient)


async def check_text_namespace() -> None:
    model = "gemini-3.5-flash-lite"
    assert_type(await celeste.text.generate("hello", model=model), TextOutput)
    assert_type(celeste.text.sync.generate("hello", model=model), TextOutput)
    assert_type(celeste.text.stream.generate("hello", model=model), TextStream)


async def check_transcription(audio: AudioArtifact) -> None:
    client = celeste.create_client(
        Modality.AUDIO, Operation.TRANSCRIBE, model="scribe_v2"
    )
    assert_type(await client.transcribe(audio), TextOutput)
    assert_type(await celeste.audio.transcribe(audio, model="scribe_v2"), TextOutput)


async def check_artifact_downloads(
    audio: AudioArtifact, image: ImageArtifact, document: DocumentArtifact
) -> None:
    video = await celeste.videos.generate("a wave", model="gemini-omni-1.2-flash")
    assert_type(await video.content.download(), VideoArtifact)
    assert_type(video.content.sync.download(), VideoArtifact)
    assert_type(await audio.download(), AudioArtifact)
    assert_type(audio.sync.download(), AudioArtifact)
    assert_type(await image.download(), ImageArtifact)
    assert_type(image.sync.download(), ImageArtifact)
    assert_type(await document.download(), DocumentArtifact)
    assert_type(document.sync.download(), DocumentArtifact)
