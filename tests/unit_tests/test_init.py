"""Tests for public exports and client/model resolution."""

from unittest.mock import patch

import pytest

import celeste
from celeste import (
    Modality,
    Model,
    Operation,
    Protocol,
    Provider,
    create_client,
    get_base_url,
)
from celeste.auth import NoAuth
from celeste.exceptions import ClientNotFoundError, ModelNotFoundError
from celeste.modalities.text.providers.google import GoogleTextClient
from celeste.modalities.text.providers.google.interactions import (
    GoogleInteractionsTextClient,
)
from celeste.modalities.text.providers.google.vertex import GoogleVertexTextClient
from celeste.modalities.text.providers.openai import OpenAITextClient
from celeste.providers.google.auth import GoogleADC


def test_registered_models_round_trip_through_json() -> None:
    for model in celeste.list_models():
        assert Model.model_validate_json(model.model_dump_json()) == model


@pytest.fixture
def text_model() -> Model:
    return Model(
        id="text-model",
        provider=Provider.OPENAI,
        display_name="Text Model",
        operations={Modality.TEXT: {Operation.GENERATE}},
    )


def test_resolve_model_auto_selects_with_requested_filters(text_model: Model) -> None:
    with patch("celeste.list_models", return_value=[text_model]) as list_models:
        assert (
            celeste._resolve_model(
                modality=Modality.TEXT,
                operation=Operation.GENERATE,
                provider=Provider.OPENAI,
            )
            is text_model
        )
    list_models.assert_called_once_with(
        provider=Provider.OPENAI,
        modality=Modality.TEXT,
        operation=Operation.GENERATE,
    )


def test_resolve_model_reports_empty_selection() -> None:
    with (
        patch("celeste.list_models", return_value=[]),
        pytest.raises(
            ModelNotFoundError,
            match="No model found for modality 'text' with provider openai",
        ),
    ):
        celeste._resolve_model(modality=Modality.TEXT, provider=Provider.OPENAI)


def test_resolve_model_preserves_unregistered_provider_models() -> None:
    with (
        patch("celeste.get_model", return_value=None),
        pytest.warns(UserWarning, match="Parameter validation disabled"),
    ):
        resolved = celeste._resolve_model(
            modality=Modality.TEXT,
            operation=Operation.GENERATE,
            provider=Provider.HUGGINGFACE,
            model="org/unregistered-model",
        )

    assert resolved.provider is Provider.HUGGINGFACE
    assert resolved.operations == {Modality.TEXT: {Operation.GENERATE}}
    assert resolved.parameter_constraints == {}
    assert resolved.streaming is True


def test_resolve_model_allows_unregistered_protocol_models() -> None:
    with patch("celeste.get_model", return_value=None):
        resolved = celeste._resolve_model(
            modality=Modality.TEXT,
            operation=Operation.GENERATE,
            protocol=Protocol.OPENRESPONSES,
            model="remote-model",
        )

    assert resolved.provider is None
    assert resolved.streaming is True


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({}, ValueError, "Either 'modality' or 'model' must be provided"),
        (
            {"model": "unknown"},
            ModelNotFoundError,
            "Model 'unknown' not found",
        ),
        (
            {"model": "unknown", "provider": Provider.OPENAI},
            ValueError,
            "Specify 'modality' explicitly",
        ),
    ],
)
def test_resolve_model_rejects_insufficient_context(
    kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    with (
        patch("celeste.get_model", return_value=None),
        pytest.raises(error, match=message),
    ):
        celeste._resolve_model(**kwargs)  # type: ignore[arg-type]


def test_create_client_resolves_provider_client(text_model: Model) -> None:
    auth = NoAuth()
    client = create_client(
        Modality.TEXT, Operation.GENERATE, model=text_model, auth=auth
    )

    assert type(client) is OpenAITextClient
    assert client.modality is Modality.TEXT
    assert client.model is text_model
    assert client.provider is Provider.OPENAI
    assert client.auth is auth
    assert client.protocol is None
    assert client.base_url is None


@pytest.mark.parametrize(
    ("api_key", "auth", "backend"),
    [
        ("test", None, GoogleInteractionsTextClient),
        (None, GoogleADC(project_id="test"), GoogleVertexTextClient),
    ],
    ids=["api-key", "adc"],
)
def test_google_text_selects_backend_by_auth(
    api_key: str | None, auth: GoogleADC | None, backend: type[GoogleTextClient]
) -> None:
    client = create_client(
        Modality.TEXT,
        provider=Provider.GOOGLE,
        api_key=api_key,
        auth=auth,
        base_url="https://proxy.example.com",
    )
    assert isinstance(client, GoogleTextClient)
    assert type(client) is backend
    assert client.model.id == "gemini-3.5-flash-lite"
    assert client.base_url == "https://proxy.example.com"


def test_selected_client_validates_and_copies_with_a_new_base_url() -> None:
    client = create_client(
        Modality.TEXT,
        provider=Provider.GOOGLE,
        model="gemini-3.5-flash-lite",
        api_key="test",
    )
    validated = type(client).model_validate(
        {"model": client.model, "provider": client.provider, "auth": client.auth},
        strict=True,
    )
    assert validated == client

    proxy = client.model_copy(update={"base_url": "https://proxy.example.com"})
    assert (
        proxy._build_url("/v1beta/interactions")
        == "https://proxy.example.com/v1beta/interactions"
    )
    assert client.base_url is None
    assert {"auth", "base_url"}.isdisjoint(proxy.model_dump())


def test_create_client_reports_missing_route(text_model: Model) -> None:
    with (
        patch("celeste.get_model", return_value=text_model),
        patch.dict(celeste._CLIENT_MAP, {}, clear=True),
        pytest.raises(
            ClientNotFoundError,
            match="No client registered for modality 'text' with provider openai",
        ),
    ):
        create_client(modality=Modality.TEXT, model=text_model.id)


@pytest.mark.parametrize(
    ("provider", "modality", "base_url"),
    [
        (Provider.ANTHROPIC, Modality.TEXT, "https://api.anthropic.com"),
        (Provider.GOOGLE, Modality.TEXT, "https://generativelanguage.googleapis.com"),
        (Provider.ELEVENLABS, Modality.AUDIO, "https://api.elevenlabs.io"),
        (Provider.OPENAI, Modality.LIVE, "wss://api.openai.com"),
    ],
    ids=["wire mixin", "auth selector", "model selector", "live"],
)
def test_get_base_url_returns_the_provider_default(
    provider: Provider, modality: Modality, base_url: str
) -> None:
    assert get_base_url(provider, modality) == base_url


def test_get_base_url_reports_missing_route() -> None:
    with pytest.raises(ClientNotFoundError):
        get_base_url(Provider.ANTHROPIC, Modality.IMAGES)
