"""Shared utilities for Google/Gemini API providers."""

import base64
from typing import Any

import httpx

from celeste.artifacts import Artifact
from celeste.auth import Authentication
from celeste.client import MediaResponse
from celeste.core import Provider
from celeste.credentials import credentials
from celeste.utils import detect_mime_type

from .auth import API_KEY_HEADER, GEMINI_HOST, GoogleADC


def get_media_adc(
    auth: Authentication, extra_headers: dict[str, str] | None
) -> GoogleADC | None:
    """Keep the refreshable identity only when the request uses its own ADC headers."""
    if not isinstance(auth, GoogleADC):
        return None
    if any(
        key.lower() in {"authorization", "x-goog-user-project"}
        for key in extra_headers or {}
    ):
        return None
    return auth


def build_media_response(
    data: dict[str, Any],
    request: httpx.Request,
    adc: GoogleADC | None,
) -> dict[str, Any] | MediaResponse:
    """Capture a single effective Google identity from the outgoing request."""
    source = request.url
    if source.scheme != "https" or source.port is not None or source.userinfo:
        return data

    keys = request.headers.get_list(API_KEY_HEADER)
    if keys:
        if (
            source.host != GEMINI_HOST
            or len(keys) != 1
            or not keys[0].strip()
            or "authorization" in request.headers
        ):
            return data
        # Snapshot the sent key, including a per-call override, before the client changes.
        return MediaResponse(
            data, credentials.get_auth(Provider.GOOGLE, override_key=keys[0])
        )

    if (
        adc is not None
        and source.host in {GEMINI_HOST, httpx.URL(adc.get_vertex_base_url()).host}
        and "authorization" in request.headers
    ):
        return MediaResponse(data, adc)
    return data


def _use_remote_uri(artifact: Artifact) -> bool:
    """Use a remote reference only when there is no local content."""
    return bool(
        artifact.url
        and artifact.url.strip()
        and not artifact.data
        and not (artifact.path and artifact.path.strip())
    )


def build_media_part(artifact: Artifact) -> dict[str, Any]:
    """Convert any media artifact to a Gemini inline_data/file_data part."""
    if _use_remote_uri(artifact):
        part: dict[str, Any] = {"file_data": {"file_uri": artifact.url}}
        if artifact.mime_type:
            part["file_data"]["mime_type"] = artifact.mime_type.value
        return part
    media_bytes = artifact.get_bytes()
    b64 = base64.b64encode(media_bytes).decode("utf-8")
    mime = artifact.mime_type or detect_mime_type(media_bytes)
    mime_str = mime.value if mime else None
    return {"inline_data": {"mime_type": mime_str, "data": b64}}


# The Interactions API names MPEG-4 audio "audio/m4a" and hard-rejects "audio/mp4"
# (its own supported-values list; generateContent accepts both, so only this builder maps).
_INTERACTIONS_MIME_LITERALS = {"audio/mp4": "audio/m4a"}


def build_content_part(artifact: Artifact, part_type: str) -> dict[str, Any]:
    """Convert any media artifact to an Interactions API content part."""
    if _use_remote_uri(artifact):
        part: dict[str, Any] = {"type": part_type, "uri": artifact.url}
        if artifact.mime_type:
            part["mime_type"] = _interactions_mime(artifact.mime_type.value)
        return part
    media_bytes = artifact.get_bytes()
    b64 = base64.b64encode(media_bytes).decode("utf-8")
    mime = artifact.mime_type or detect_mime_type(media_bytes)
    part = {"type": part_type, "data": b64}
    if mime:
        part["mime_type"] = _interactions_mime(mime.value)
    return part


def _interactions_mime(literal: str) -> str:
    """Translate a celeste mime literal to the Interactions API's vocabulary."""
    return _INTERACTIONS_MIME_LITERALS.get(literal, literal)
