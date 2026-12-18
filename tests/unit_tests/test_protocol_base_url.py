from unittest.mock import MagicMock

import pytest

from celeste import Modality, Model, Operation, Protocol, Provider, create_client
from celeste.artifacts import VideoArtifact
from celeste.auth import AuthHeader, NoAuth
from celeste.exceptions import ModelNotFoundError
from celeste.modalities.text.protocols.chatcompletions.client import (
    ChatCompletionsTextClient,
)
from celeste.modalities.text.protocols.openresponses.client import (
    OpenResponsesTextClient,
)
from celeste.protocols.chatcompletions.client import ChatCompletionsClient
from celeste.protocols.openresponses.client import OpenResponsesClient


@pytest.mark.parametrize(
    ("protocol", "client_type", "auth_type", "api_key"),
    [
        (Protocol.OPENRESPONSES, OpenResponsesTextClient, NoAuth, None),
        (Protocol.CHATCOMPLETIONS, ChatCompletionsTextClient, AuthHeader, "key"),
    ],
)
def test_protocol_resolves_client_and_auth(
    protocol: Protocol,
    client_type: type,
    auth_type: type,
    api_key: str | None,
) -> None:
    client = create_client(
        protocol=protocol,
        base_url="https://example.com",
        model="unregistered-model",
        modality=Modality.TEXT,
        operation=Operation.GENERATE,
        api_key=api_key,
    )

    assert isinstance(client, client_type)
    assert isinstance(client.auth, auth_type)
    assert client.protocol is protocol
    assert client.provider is None
    assert client.base_url == "https://example.com"


def test_explicit_protocol_takes_precedence_over_provider_selector() -> None:
    client = create_client(
        Modality.TEXT,
        provider=Provider.GOOGLE,
        model="gemini-3.5-flash-lite",
        protocol=Protocol.OPENRESPONSES,
        base_url="https://proxy.example.com",
        auth=NoAuth(),
    )
    assert type(client) is OpenResponsesTextClient
    assert client.provider is Provider.GOOGLE
    assert client.protocol is Protocol.OPENRESPONSES
    assert client.base_url == "https://proxy.example.com"


def test_base_url_defaults_to_openresponses_protocol() -> None:
    client = create_client(
        base_url="http://localhost:11434",
        model="unregistered-model",
        modality=Modality.TEXT,
        operation=Operation.GENERATE,
    )
    assert isinstance(client, OpenResponsesTextClient)
    assert client.protocol is Protocol.OPENRESPONSES


def test_provider_accepts_custom_model_and_base_url() -> None:
    with pytest.warns(UserWarning, match="not registered"):
        client = create_client(
            provider=Provider.OPENAI,
            base_url="https://proxy.example.com",
            model="unregistered-model",
            modality=Modality.TEXT,
            operation=Operation.GENERATE,
            api_key="key",
        )
    assert client.base_url == "https://proxy.example.com"


def test_missing_protocol_provider_and_base_url_is_rejected() -> None:
    with pytest.raises(ModelNotFoundError):
        create_client(
            model="unregistered-model",
            modality=Modality.TEXT,
            operation=Operation.GENERATE,
        )


@pytest.mark.parametrize(
    ("client_type", "base_url", "default", "expected"),
    [
        (
            OpenResponsesClient,
            "https://custom.example.com",
            "https://default.example.com",
            "https://custom.example.com/v1/responses",
        ),
        (
            OpenResponsesClient,
            None,
            "https://default.example.com",
            "https://default.example.com/v1/responses",
        ),
        (
            ChatCompletionsClient,
            "https://custom.example.com",
            "https://default.example.com",
            "https://custom.example.com/v1/chat/completions",
        ),
        (
            ChatCompletionsClient,
            None,
            "https://default.example.com",
            "https://default.example.com/v1/chat/completions",
        ),
    ],
)
def test_protocol_url_uses_override_then_default(
    client_type: type, base_url: str | None, default: str, expected: str
) -> None:
    client = MagicMock(spec=client_type)
    client.base_url = base_url
    client._default_base_url = default
    client._build_url = client_type._build_url.__get__(client)
    endpoint = (
        "/v1/responses"
        if client_type is OpenResponsesClient
        else "/v1/chat/completions"
    )
    assert client._build_url(endpoint) == expected


def test_standalone_model_uses_explicit_provider_without_mutation() -> None:
    model = Model(id="custom", display_name="Custom")
    client = create_client(
        Modality.TEXT, provider=Provider.OPENAI, model=model, auth=NoAuth()
    )
    assert client.model.provider is Provider.OPENAI
    assert model.provider is None


def test_proxy_preserves_registered_image_route() -> None:
    client = create_client(
        Modality.IMAGES,
        model="gpt-image-2",
        base_url="https://proxy.example/",
        auth=NoAuth(),
    )
    assert client.provider is Provider.OPENAI
    assert client.protocol is None
    assert (
        client._build_url("/v1/images/generations")
        == "https://proxy.example/v1/images/generations"
    )


async def test_registered_models_require_matching_capabilities() -> None:
    with pytest.raises(ModelNotFoundError):
        create_client(Modality.IMAGES, model="tts-1", auth=NoAuth())
    images = create_client(Modality.IMAGES, model="Standard V2", auth=NoAuth())
    with pytest.raises(NotImplementedError, match="generation"):
        await images.generate("Sunrise")
    videos = create_client(
        Modality.VIDEOS, model="grok-imagine-video-1.5", auth=NoAuth()
    )
    with pytest.raises(NotImplementedError, match="editing"):
        await videos.edit(VideoArtifact(data=b"video"), "Sunrise")
