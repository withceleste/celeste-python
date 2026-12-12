"""Shared utilities for Google/Gemini API providers."""

import base64
from functools import partial
from typing import Any

import httpx
from pydantic import SecretStr

from celeste.artifacts import Artifact
from celeste.auth import Authentication, AuthHeader, NoAuth
from celeste.core import Provider
from celeste.credentials import credentials
from celeste.http import download_bytes, has_url_credentials
from celeste.utils import detect_mime_type

from .auth import GoogleADC

_GEMINI_HOST = "generativelanguage.googleapis.com"
_STORAGE_HOST = "storage.googleapis.com"
_API_KEY_HEADER = "x-goog-api-key"


class _MediaResponse(dict[str, Any]):
    """Carry request-local auth to the media parser outside the response payload."""

    def __init__(self, data: dict[str, Any], auth: Authentication) -> None:
        super().__init__(data)
        self._auth = auth

    def __reduce__(self) -> tuple[type[dict[str, Any]], tuple[dict[str, Any]]]:
        return dict, (dict(self),)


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
) -> dict[str, Any]:
    """Capture a single effective Google identity from the outgoing request."""
    source = request.url
    if source.scheme != "https" or source.port is not None or source.userinfo:
        return data

    keys = request.headers.get_list(_API_KEY_HEADER)
    if keys:
        if (
            source.host != _GEMINI_HOST
            or len(keys) != 1
            or not keys[0].strip()
            or "authorization" in request.headers
        ):
            return data
        # Snapshot the sent key, including a per-call override, before the client changes.
        return _MediaResponse(
            data, credentials.get_auth(Provider.GOOGLE, override_key=keys[0])
        )

    if (
        adc is not None
        and source.host in {_GEMINI_HOST, httpx.URL(adc.get_vertex_base_url()).host}
        and "authorization" in request.headers
    ):
        return _MediaResponse(data, adc)
    return data


def _storage_url(url: httpx.URL) -> httpx.URL:
    """Convert a bucket and object name without decoding the object path."""
    object_name = url.raw_path.partition(b"?")[0].removeprefix(b"/")
    if (
        url.userinfo
        or url.port is not None
        or not url.host
        or url.host in {".", ".."}
        or b"%" in url.raw_host
        or not object_name
    ):
        raise ValueError("Expected gs://bucket/object")
    return httpx.URL(
        scheme="https", host=_STORAGE_HOST, raw_path=b"/" + url.raw_host + url.raw_path
    )


def prepare_download(
    url: httpx.URL,
    *,
    api_key: str | SecretStr | None,
    auth: Authentication | None,
) -> tuple[httpx.URL, Authentication | None]:
    """Match explicit credentials to a Google origin without consulting ambient keys."""
    if url.scheme == "gs":
        url = _storage_url(url)
        if not isinstance(auth, GoogleADC):
            raise ValueError("A gs:// download requires GoogleADC")
    if (
        url.scheme != "https"
        or url.port is not None
        or url.userinfo
        or has_url_credentials(url)
        or isinstance(auth, NoAuth)
    ):
        return url, None
    if url.host == _STORAGE_HOST:
        if not isinstance(auth, GoogleADC):
            raise ValueError("Google Cloud Storage downloads require GoogleADC")
        return url, auth
    if url.host == _GEMINI_HOST:
        if api_key is not None:
            auth = credentials.get_auth(Provider.GOOGLE, override_key=api_key)
        if not isinstance(auth, AuthHeader) or auth.header.lower() != _API_KEY_HEADER:
            raise ValueError("Google media downloads require a Google API key")
        return url, auth
    return url, None


def bind_download[A: Artifact](artifact: A, response: dict[str, Any]) -> A:
    """Bind the original URL only when it accepts the generation credentials."""
    if not artifact.url or not isinstance(response, _MediaResponse):
        return artifact
    try:
        target, auth = prepare_download(
            httpx.URL(artifact.url), api_key=None, auth=response._auth
        )
    except (ValueError, httpx.InvalidURL):
        # A different identity may be supplied explicitly at download time.
        return artifact
    if auth is not None:
        artifact._bind_download(partial(download_bytes, target, auth=auth))
    return artifact


def build_media_part(artifact: Artifact) -> dict[str, Any]:
    """Convert any media artifact to a Gemini inline_data/file_data part."""
    if artifact.url:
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
    if artifact.url:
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
