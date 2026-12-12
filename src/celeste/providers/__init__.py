"""Celeste providers."""

import httpx
from pydantic import SecretStr

from celeste.auth import Authentication, NoAuth
from celeste.http import has_url_credentials
from celeste.providers import (
    anthropic,
    bfl,
    byteplus,
    cohere,
    deepseek,
    elevenlabs,
    fal,
    google,
    gradium,
    groq,
    huggingface,
    meta,
    mistral,
    moonshot,
    ollama,
    openai,
    openrouter,
    topazlabs,
    typesafe,
    xai,
)
from celeste.providers.google.auth import (
    resolve_media_download as resolve_google_download,
)


def resolve_download(
    url: str,
    *,
    api_key: str | SecretStr | None = None,
    auth: Authentication | None = None,
) -> tuple[httpx.URL, Authentication | None]:
    """Resolve provider media URLs and leave all other downloads anonymous."""
    target = httpx.URL(url)
    if target.scheme in {"http", "https"} and (
        (api_key is None and auth is None)
        or isinstance(auth, NoAuth)
        or has_url_credentials(target)
    ):
        return target, None
    resolved = resolve_google_download(target, api_key=api_key, auth=auth)
    return resolved or (target, None)


__all__ = [
    "anthropic",
    "bfl",
    "byteplus",
    "cohere",
    "deepseek",
    "elevenlabs",
    "fal",
    "google",
    "gradium",
    "groq",
    "huggingface",
    "meta",
    "mistral",
    "moonshot",
    "ollama",
    "openai",
    "openrouter",
    "topazlabs",
    "typesafe",
    "xai",
]
