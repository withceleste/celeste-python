"""Unified artifact types for Celeste."""

import asyncio
import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Self

import httpx
from asgiref.sync import async_to_sync
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    SecretStr,
    field_serializer,
    field_validator,
)

from celeste.auth import Authentication
from celeste.http import download_bytes
from celeste.mime_types import (
    ArtifactMimeType,
    AudioMimeType,
    DocumentMimeType,
    ImageMimeType,
    VideoMimeType,
)
from celeste.providers import resolve_download


@dataclass(frozen=True, slots=True)
class _Download:
    """Keep the original URL and its reader out of artifact equality and serialization."""

    url: str | None = field(default=None, compare=False, repr=False)
    read: Callable[[], Awaitable[bytes]] | None = field(
        default=None, compare=False, repr=False
    )

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        # A reader may share a refreshable credential with a non-copyable lock.
        return self

    def __reduce__(self) -> tuple[type[Self], tuple[()]]:
        return type(self), ()


class Artifact(BaseModel):
    """Base class for all media artifacts.

    Artifacts can be represented in three ways:
    - url: Remote HTTP/HTTPS URL (may expire, e.g., DALL-E URLs last 1 hour)
    - data: In-memory bytes (for immediate use without download)
    - path: Local filesystem path (for local providers or saved files)

    Providers typically populate only one of these fields.
    """

    url: str | None = None
    data: bytes | None = None
    path: str | None = None
    mime_type: ArtifactMimeType | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    _download: _Download = PrivateAttr(default_factory=_Download)

    @field_validator("data", mode="before")
    @classmethod
    def decode_base64_data(cls, v: bytes | str | None) -> bytes | None:
        """Decode base64 string to bytes when constructing from JSON."""
        if isinstance(v, str):
            encoded = "".join(v.split())
            # Image placeholders can consist entirely of padding.
            if not encoded.strip("="):
                return b""
            return base64.b64decode(encoded, validate=True)
        return v

    @field_serializer("data", when_used="json")
    def serialize_data(self, value: bytes | None) -> str | None:
        """Serialize bytes as base64 string for JSON compatibility."""
        if value is None:
            return None
        return base64.b64encode(value).decode("ascii")

    @property
    def has_content(self) -> bool:
        """Check if artifact has any content."""
        return bool(
            self.data
            or (self.path and self.path.strip())
            or (self.url and self.url.strip())
        )

    @property
    def remote_url(self) -> str | None:
        """Use the URL only when no local content is available."""
        if self.data or (self.path and self.path.strip()):
            return None
        return self.url if self.url and self.url.strip() else None

    def get_bytes(self) -> bytes:
        """Get raw bytes, reading from path if needed.

        Raises:
            ValueError: If artifact has no data or path.
        """
        if self.data:
            return self.data
        if self.path and self.path.strip():
            with open(self.path, "rb") as f:
                return f.read()
        msg = "Artifact must have data or path to get bytes"
        raise ValueError(msg)

    def get_base64(self) -> str:
        """Get base64-encoded string of the content."""
        return base64.b64encode(self.get_bytes()).decode("utf-8")

    def _bind_download(self, auth: Authentication) -> None:
        """Bind the generation credentials only if this exact URL accepts them."""
        if not self.url:
            return
        try:
            target, access = resolve_download(self.url, auth=auth)
        except (ValueError, httpx.InvalidURL):
            # The caller can still supply different credentials at download time.
            return
        if access is not None:
            self._download = _Download(
                self.url, partial(download_bytes, target, auth=access)
            )

    async def _download_url(
        self, url: str, *, api_key: str | SecretStr | None, auth: Authentication | None
    ) -> bytes:
        """Use explicit credentials, an exact URL match, or anonymous HTTP."""
        if (
            api_key is None
            and auth is None
            and self._download.url == url
            and self._download.read
        ):
            return await self._download.read()
        target, auth = resolve_download(url, api_key=api_key, auth=auth)
        return await download_bytes(target, auth=auth)

    async def download(
        self,
        *,
        api_key: str | SecretStr | None = None,
        auth: Authentication | None = None,
    ) -> Self:
        """Return a copy with the content in memory, preferring local data and paths.

        Existing bytes take priority over a path, then a URL. The original
        artifact is unchanged. Generated media can reuse its original access
        while in memory. For a restored private URL, pass either api_key or
        auth for this call. Public and signed URLs need neither.
        """
        if api_key is not None and auth is not None:
            raise ValueError("Provide either api_key or auth, not both")

        if self.data:
            content = self.data
        elif self.path and self.path.strip():
            content = await asyncio.to_thread(self.get_bytes)
        elif self.url and self.url.strip():
            content = await self._download_url(self.url, api_key=api_key, auth=auth)
        else:
            raise ValueError("Artifact has no data, path or URL")

        if not content:
            raise ValueError("Artifact content is empty")
        local = self.model_copy(
            update={
                "data": content,
                "path": None,
                "url": None,
                "metadata": self.metadata.copy(),
            }
        )
        local._download = _Download()
        return local

    @property
    def sync(self) -> "ArtifactSyncNamespace[Self]":
        """Access synchronous artifact methods."""
        return ArtifactSyncNamespace(self)


class ArtifactSyncNamespace[A: Artifact]:
    """Synchronous access to artifact downloads."""

    def __init__(self, artifact: A) -> None:
        self.download = async_to_sync(artifact.download)


class ImageArtifact(Artifact):
    """Image artifact from generation/edit operations."""

    mime_type: ImageMimeType | None = None


class VideoArtifact(Artifact):
    """Video artifact from generation operations."""

    mime_type: VideoMimeType | None = None


class AudioArtifact(Artifact):
    """Audio artifact from TTS/transcription operations."""

    mime_type: AudioMimeType | None = None


class DocumentArtifact(Artifact):
    """Document artifact for analysis operations (PDF, DOCX, XLSX, etc.)."""

    mime_type: DocumentMimeType | None = None


__all__ = [
    "Artifact",
    "AudioArtifact",
    "DocumentArtifact",
    "ImageArtifact",
    "VideoArtifact",
]
