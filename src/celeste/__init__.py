"""Celeste - Open source, type-safe primitives for multi-modal AI."""

import warnings
from typing import Literal, TypedDict, Unpack, overload

from pydantic import SecretStr

from celeste import (
    client as _client,
    modalities as _modalities,
    providers as _providers,  # noqa: F401
)
from celeste.auth import Authentication, AuthHeader, NoAuth
from celeste.client import ModalityClient
from celeste.core import Modality, Operation, Protocol, Provider
from celeste.credentials import credentials
from celeste.exceptions import (
    ClientNotFoundError,
    Error,
    ModelNotFoundError,
)
from celeste.io import Input, Output, Usage
from celeste.modalities.audio.models import MODELS as _audio_models
from celeste.modalities.audio.providers import PROVIDERS as _audio_providers
from celeste.modalities.decision.models import MODELS as _decision_models
from celeste.modalities.decision.providers import PROVIDERS as _decision_providers
from celeste.modalities.embeddings.models import MODELS as _embeddings_models
from celeste.modalities.embeddings.providers import PROVIDERS as _embeddings_providers
from celeste.modalities.images.models import MODELS as _images_models
from celeste.modalities.images.providers import PROVIDERS as _images_providers
from celeste.modalities.live.models import MODELS as _live_models
from celeste.modalities.live.providers import PROVIDERS as _live_providers
from celeste.modalities.segmentation.models import MODELS as _segmentation_models
from celeste.modalities.segmentation.providers import (
    PROVIDERS as _segmentation_providers,
)
from celeste.modalities.text.models import MODELS as _text_models
from celeste.modalities.text.protocols.chatcompletions import ChatCompletionsTextClient
from celeste.modalities.text.protocols.openresponses import OpenResponsesTextClient
from celeste.modalities.text.providers import PROVIDERS as _text_providers
from celeste.modalities.videos.models import MODELS as _videos_models
from celeste.modalities.videos.providers import PROVIDERS as _videos_providers
from celeste.models import Model, _models, get_model, list_models, register_models
from celeste.tools import (
    CodeExecution,
    Tool,
    ToolCall,
    ToolChoice,
    ToolError,
    ToolOutput,
    ToolResult,
    WebSearch,
    XSearch,
)
from celeste.types import (
    AudioPart,
    DocumentPart,
    ImagePart,
    Message,
    MessageContent,
    MessagePart,
    Role,
    TextPart,
    ToolResultContent,
    VideoPart,
)

_CLIENT_MAP: dict[
    tuple[Modality, Provider | Protocol], _client.ClientSelector[ModalityClient]
] = {
    **{(Modality.TEXT, p): c for p, c in _text_providers.items()},
    **{(Modality.IMAGES, p): c for p, c in _images_providers.items()},
    **{(Modality.VIDEOS, p): c for p, c in _videos_providers.items()},
    **{(Modality.AUDIO, p): c for p, c in _audio_providers.items()},
    **{(Modality.EMBEDDINGS, p): c for p, c in _embeddings_providers.items()},
    **{(Modality.SEGMENTATION, p): c for p, c in _segmentation_providers.items()},
    **{(Modality.LIVE, p): c for p, c in _live_providers.items()},
    **{(Modality.DECISION, p): c for p, c in _decision_providers.items()},
    # Protocol entries (for compatible APIs via protocol= + base_url=)
    (Modality.TEXT, Protocol.OPENRESPONSES): OpenResponsesTextClient,
    (Modality.TEXT, Protocol.CHATCOMPLETIONS): ChatCompletionsTextClient,
}

for _model in [
    *_text_models,
    *_images_models,
    *_videos_models,
    *_audio_models,
    *_embeddings_models,
    *_segmentation_models,
    *_live_models,
    *_decision_models,
]:
    assert _model.provider is not None
    _models[(_model.id, _model.provider)] = _model


def _resolve_model(
    modality: Modality | None = None,
    operation: Operation | None = None,
    provider: Provider | None = None,
    model: Model | str | None = None,
    protocol: Protocol | None = None,
) -> Model:
    """Resolve model parameter to Model object (auto-select if None, lookup if string)."""
    if model is None:
        if modality is None:
            msg = "Either 'modality' or 'model' must be provided"
            raise ValueError(msg)
        models = list_models(
            provider=provider,
            modality=modality,
            operation=operation,
        )
        if not models:
            raise ModelNotFoundError(
                modality=modality,
                provider=provider if provider else None,
            )
        return models[0]

    if isinstance(model, str):
        found = get_model(model, provider)
        if not found:
            if protocol is None and provider is None:
                raise ModelNotFoundError(model_id=model)
            if modality is None:
                msg = f"Model '{model}' not registered. Specify 'modality' explicitly."
                raise ValueError(msg)
            if protocol is None:
                warnings.warn(
                    f"Model '{model}' not registered in Celeste for provider {provider}. "
                    "Parameter validation disabled.",
                    UserWarning,
                    stacklevel=3,
                )
            return Model(
                id=model,
                provider=provider,
                display_name=model,
                operations={modality: {operation} if operation else set()},
                streaming=True,
            )
        return found

    if model.provider is None and provider is not None:
        return model.model_copy(update={"provider": provider})
    return model


class _CreateClientOptions(TypedDict, total=False):
    provider: Provider | None
    model: Model | str | None
    api_key: str | SecretStr | None
    auth: Authentication | None
    protocol: Protocol | None
    base_url: str | None


@overload
def create_client(
    modality: Literal[Modality.TEXT],
    operation: Operation | None = None,
    **options: Unpack[_CreateClientOptions],
) -> _modalities.text.TextClient: ...


@overload
def create_client(
    modality: Literal[Modality.EMBEDDINGS],
    operation: Operation | None = None,
    **options: Unpack[_CreateClientOptions],
) -> _modalities.embeddings.EmbeddingsClient: ...


@overload
def create_client(
    modality: Literal[Modality.IMAGES],
    operation: Operation | None = None,
    **options: Unpack[_CreateClientOptions],
) -> _modalities.images.ImagesClient: ...


@overload
def create_client(
    modality: Literal[Modality.VIDEOS],
    operation: Operation | None = None,
    **options: Unpack[_CreateClientOptions],
) -> _modalities.videos.VideosClient: ...


@overload
def create_client(
    modality: Literal[Modality.AUDIO],
    operation: Operation | None = None,
    **options: Unpack[_CreateClientOptions],
) -> _modalities.audio.AudioClient: ...


@overload
def create_client(
    modality: Literal[Modality.SEGMENTATION],
    operation: Operation | None = None,
    **options: Unpack[_CreateClientOptions],
) -> _modalities.segmentation.SegmentationClient: ...


@overload
def create_client(
    modality: Literal[Modality.LIVE],
    operation: Operation | None = None,
    **options: Unpack[_CreateClientOptions],
) -> _modalities.live.LiveClient: ...


@overload
def create_client(
    modality: Literal[Modality.DECISION],
    operation: Operation | None = None,
    **options: Unpack[_CreateClientOptions],
) -> _modalities.decision.DecisionClient: ...


@overload
def create_client(
    modality: Modality | None = None,
    operation: Operation | None = None,
    provider: Provider | None = None,
    model: Model | str | None = None,
    api_key: str | SecretStr | None = None,
    auth: Authentication | None = None,
    protocol: Protocol | None = None,
    base_url: str | None = None,
) -> ModalityClient: ...


def create_client(
    modality: Modality | None = None,
    operation: Operation | None = None,
    provider: Provider | None = None,
    model: Model | str | None = None,
    api_key: str | SecretStr | None = None,
    auth: Authentication | None = None,
    protocol: Protocol | None = None,
    base_url: str | None = None,
) -> ModalityClient:
    """Create an async client for the specified modality.

    Args:
        modality: The modality to use (e.g., Modality.IMAGES, "images").
        operation: The operation to use (e.g., Operation.GENERATE, "generate").
        provider: Optional provider (e.g., Provider.OPENAI).
        model: Model object, string model ID, or None for auto-selection.
        api_key: Optional API key override (string or SecretStr).
        auth: Optional Authentication object for custom auth (e.g., GoogleADC).
        protocol: Wire format protocol for compatible APIs (e.g., "openresponses",
                  "chatcompletions"). Use with base_url for third-party compatible APIs.
        base_url: Custom base URL override. Use with protocol for compatible APIs,
                  or with provider to proxy through a custom endpoint.

    Returns:
        Configured client instance ready for generation operations.

    Raises:
        ModelNotFoundError: If no model is found for the specified modality/provider.
        ClientNotFoundError: If no client is registered for the modality/target.
        MissingCredentialsError: If required credentials are not configured.
        ValueError: If neither a modality nor enough model context is provided.
    """
    if modality is None:
        msg = "'modality' must be provided"
        raise ValueError(msg)

    if (
        base_url is not None
        and protocol is None
        and provider is None
        and (modality, Protocol.OPENRESPONSES) in _CLIENT_MAP
    ):
        protocol = Protocol.OPENRESPONSES

    resolved_model = _resolve_model(
        modality=modality,
        operation=operation,
        provider=provider,
        model=model,
        protocol=protocol,
    )

    if protocol is None and not resolved_model.supports(modality, operation):
        raise ModelNotFoundError(model_id=resolved_model.id, modality=modality)
    if provider is None and protocol is None:
        provider = resolved_model.provider

    # Client lookup: protocol takes precedence for compatible API path
    target = protocol if protocol is not None else resolved_model.provider
    if target is None:
        raise ClientNotFoundError(modality=modality)

    if (modality, target) not in _CLIENT_MAP:
        raise ClientNotFoundError(modality=modality, provider=target)
    registered_client = _CLIENT_MAP[(modality, target)]

    # Auth resolution: BYOA for protocol path, credentials for provider path
    if protocol is not None and provider is None:
        if auth is not None:
            resolved_auth = auth
        elif api_key is not None:
            resolved_auth = AuthHeader(secret=api_key)  # type: ignore[arg-type]  # validator converts str
        else:
            resolved_auth = NoAuth()
    else:
        resolved_auth = credentials.get_auth(
            resolved_model.provider,  # type: ignore[arg-type]  # always Provider in this branch
            override_auth=auth,
            override_key=api_key,
        )

    client_class = registered_client._select_client(resolved_model, resolved_auth)
    return client_class(
        modality=modality,
        model=resolved_model,
        provider=provider,
        protocol=protocol,
        auth=resolved_auth,
        base_url=base_url,
    )


def get_base_url(provider: Provider, modality: Modality) -> str:
    """Get the base URL a provider's API-key requests go to for a modality.

    The default a client uses when no base_url is passed, readable without
    credentials. It does not reflect a caller's base_url, nor auth that routes
    elsewhere (GoogleADC to Vertex AI).

    Args:
        provider: The AI provider.
        modality: The modality being used.

    Returns:
        The base URL with its scheme (wss:// for live clients); it may carry a path.

    Raises:
        ClientNotFoundError: If no client is registered for the modality/provider.
    """
    if (modality, provider) not in _CLIENT_MAP:
        raise ClientNotFoundError(modality=modality, provider=provider)
    return _CLIENT_MAP[(modality, provider)]._default_base_url


__all__ = [
    "AudioPart",
    "Authentication",
    "CodeExecution",
    "DocumentPart",
    "Error",
    "ImagePart",
    "Input",
    "Message",
    "MessageContent",
    "MessagePart",
    "Modality",
    "Model",
    "Operation",
    "Output",
    "Protocol",
    "Provider",
    "Role",
    "TextPart",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ToolError",
    "ToolOutput",
    "ToolResult",
    "ToolResultContent",
    "Usage",
    "VideoPart",
    "WebSearch",
    "XSearch",
    "audio",
    "create_client",
    "documents",
    "get_base_url",
    "get_model",
    "images",
    "list_models",
    "live",
    "register_models",
    "text",
    "videos",
]

# Domain namespace API (imported last to avoid circular imports)
from celeste.namespaces import (  # noqa: E402
    audio,
    documents,
    images,
    live,
    text,
    videos,
)
