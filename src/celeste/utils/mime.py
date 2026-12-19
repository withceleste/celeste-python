"""MIME type detection utilities."""

import base64

import filetype

from celeste.artifacts import Artifact
from celeste.mime_types import (
    AudioMimeType,
    DocumentMimeType,
    ImageMimeType,
    MimeType,
    VideoMimeType,
)

FILETYPE_MIME_TYPES: dict[str, MimeType] = {
    mime.value: mime
    for mime in (*ImageMimeType, *VideoMimeType, *AudioMimeType, *DocumentMimeType)
} | {
    "audio/x-aiff": AudioMimeType.AIFF,
    "audio/x-flac": AudioMimeType.FLAC,
    "audio/x-wav": AudioMimeType.WAV,
}


def detect_mime_type(data: bytes) -> MimeType | None:
    """Detect MIME type from magic bytes.

    Args:
        data: Binary data to analyze.

    Returns:
        Detected MimeType or None if unknown.

    Example:
        >>> with open("image.png", "rb") as f:
        ...     mime = detect_mime_type(f.read())
        >>> print(mime)  # ImageMimeType.PNG
    """
    return FILETYPE_MIME_TYPES.get(filetype.guess_mime(data))


def detect_mime_type_from_path(path: str) -> MimeType | None:
    """Detect MIME type from a file path.

    Reads the file header and detects type from magic bytes.

    Args:
        path: Path to the file.

    Returns:
        Detected MimeType or None if unknown.
    """
    return FILETYPE_MIME_TYPES.get(filetype.guess_mime(path))


def build_data_url(artifact: Artifact) -> str:
    """Return a remote URL or encode local artifact content as a data URL."""
    if artifact.url and not artifact.data and not artifact.path:
        return artifact.url

    data = artifact.get_bytes()
    mime = artifact.mime_type or detect_mime_type(data)
    if mime is None:
        msg = "Artifact MIME type must be specified or detectable"
        raise ValueError(msg)
    encoded = base64.b64encode(data).decode("utf-8")
    return f"data:{mime.value};base64,{encoded}"


def split_sample_rate(mime_type: str) -> tuple[str, int | None]:
    """Split "audio/pcm;rate=24000" into the MIME type and its sample rate."""
    mime, *params = (part.strip() for part in mime_type.split(";"))
    for param in params:
        key, separator, value = param.partition("=")
        if separator and key.strip().lower() == "rate":
            return mime, int(value.strip().strip('"'))
    return mime, None


__all__ = [
    "build_data_url",
    "detect_mime_type",
    "detect_mime_type_from_path",
    "split_sample_rate",
]
