"""MIME type detection from media headers."""

from pathlib import Path

import pytest

from celeste.mime_types import AudioMimeType
from celeste.utils import detect_mime_type, detect_mime_type_from_path


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (b"FORM\x00\x00\x00\x2eAIFF", AudioMimeType.AIFF),
        (b"fLaC", AudioMimeType.FLAC),
        (b"RIFF\x24\x00\x00\x00WAVE", AudioMimeType.WAV),
    ],
)
def test_audio_mime_type(
    header: bytes, expected: AudioMimeType, tmp_path: Path
) -> None:
    path = tmp_path / "audio"
    path.write_bytes(header)

    assert detect_mime_type(header) is expected
    assert detect_mime_type_from_path(str(path)) is expected
