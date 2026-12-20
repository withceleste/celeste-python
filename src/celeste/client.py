"""Base client for modality-specific AI operations."""

import typing
import warnings
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from functools import partial
from json import JSONDecodeError
from typing import Any, ClassVar, Self, Unpack

import httpx
from pydantic import BaseModel, ConfigDict, Field

from celeste import telemetry
from celeste.artifacts import Artifact
from celeste.auth import Authentication
from celeste.core import Modality, Protocol, Provider
from celeste.exceptions import (
    ClientNotFoundError,
    StreamingNotSupportedError,
    UnsupportedParameterWarning,
)
from celeste.grounding import Grounding
from celeste.http import HTTPClient, get_http_client
from celeste.io import Chunk as ChunkBase, FinishReason, Input, Output, Usage
from celeste.mime_types import ApplicationMimeType
from celeste.models import Model
from celeste.parameters import ParameterMapper, Parameters
from celeste.streaming import Stream, enrich_stream_errors
from celeste.tools import ToolCall, validate_tool_calls
from celeste.types import RawUsage


class MediaResponse:
    """Keep request-specific download access separate from the provider payload."""

    def __init__(self, data: dict[str, Any], download_auth: Authentication) -> None:
        self.data = data
        self.download_auth = download_auth


class APIMixin(ABC):
    """Abstract base for provider API mixins.

    Provider mixins inherit from this to gain type hints for ModalityClient attributes.
    The actual attributes are provided by ModalityClient through multiple inheritance.

    Layering:
        - HTTPClient: Low-level HTTP transport (requests, connection pooling)
        - APIMixin: High-level provider API logic (endpoints, request/response formats)
        - ModalityClient: Modality-specific client (text, images, audio, etc.)

    Example:
        class OpenAIResponsesMixin(APIMixin):
            async def _make_request(self, request_body, **parameters):
                request_body["model"] = self.model.id  # Type-safe!
                headers = {**(await self.auth.aget_headers()), ...}
                return await self.http_client.post(...)

        class OpenAITextClient(OpenAIResponsesMixin, TextClient):
            pass
    """

    model: Model
    auth: Authentication
    provider: Provider | None
    protocol: Protocol | None
    base_url: str | None
    _default_base_url: ClassVar[str]
    _content_fields: ClassVar[set[str]] = set()
    _usage_key: ClassVar[str] = "usage"
    _response_model_key: ClassVar[str] = "model"

    @property
    @abstractmethod
    def http_client(self) -> HTTPClient:
        """HTTP client with connection pooling for this provider."""
        ...

    def _build_url(self, endpoint: str, streaming: bool = False) -> str:
        """Build the request URL, honoring an explicit base_url override."""
        base = self.base_url if self.base_url is not None else self._default_base_url
        return f"{base.rstrip('/')}{endpoint}"

    def _build_queue_url(self, url: str) -> str:
        """Route queue links through an explicit base URL exactly once."""
        if self.base_url is None or url.startswith(self.base_url.rstrip("/") + "/"):
            return url
        return self._build_url(httpx.URL(url).raw_path.decode("ascii"))

    @staticmethod
    def map_usage_fields(usage_data: dict[str, Any]) -> RawUsage:
        """Map provider usage fields to unified names; none by default."""
        return {}

    def _parse_usage(self, response_data: dict[str, Any]) -> RawUsage:
        """Map the response's usage object to unified names."""
        return self.map_usage_fields(response_data.get(self._usage_key) or {})

    async def _json_headers(
        self, extra_headers: dict[str, str] | None = None
    ) -> dict[str, str]:
        """Build standard JSON request headers with auth."""
        # Media downloads rely on the transport seeing ambiguous identities.
        headers = self._merge_headers(
            {"Content-Type": ApplicationMimeType.JSON}, extra_headers
        )
        return {**(await self.auth.aget_headers()), **headers}

    @staticmethod
    def _merge_headers(
        headers: dict[str, str],
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Merge user-provided extra headers into provider headers.

        User-provided headers take precedence over provider defaults.
        """
        if not extra_headers:
            return headers
        merged = headers.copy()
        names = {name.lower(): name for name in headers}
        for name, value in extra_headers.items():
            key = names.setdefault(name.lower(), name)
            merged[key] = value
        return merged

    @staticmethod
    def _deep_merge(
        target: dict[str, Any],
        source: dict[str, Any],
    ) -> dict[str, Any]:
        """Deep merge source dictionary into target dictionary.

        Args:
            target: The dictionary to merge into.
            source: The dictionary to merge from.

        Returns:
            The merged dictionary (modified target).
        """
        for key, value in source.items():
            if (
                key in target
                and isinstance(target[key], dict)
                and isinstance(value, dict)
            ):
                APIMixin._deep_merge(target[key], value)
            else:
                target[key] = value
        return target

    def _build_request(
        self,
        inputs: Any,
        extra_body: dict[str, Any] | None = None,
        streaming: bool = False,
        **parameters: Any,
    ) -> dict[str, Any]:
        """Build request dict from inputs and parameters.

        Mixins override this and call super() to chain with ModalityClient._build_request().
        """
        return super()._build_request(  # type: ignore[misc,no-any-return]
            inputs, extra_body=extra_body, streaming=streaming, **parameters
        )

    def _build_metadata(self, response_data: dict[str, Any]) -> dict[str, Any]:
        """Build metadata dict from response data.

        Mixins override this and call super() to chain with ModalityClient._build_metadata().
        """
        return super()._build_metadata(response_data)  # type: ignore[misc,no-any-return]

    def _handle_error_response(self, response: httpx.Response) -> None:
        """Handle error responses from provider APIs.

        Stub that calls through to ModalityClient._handle_error_response via MRO.
        """
        super()._handle_error_response(response)  # type: ignore[misc]


class ModalityClient[
    In: Input,
    Out: Output,
    Params: Parameters,
    Content,
    Chunk: ChunkBase,
](APIMixin, BaseModel):
    """Base class for unified modality clients.

    Operation methods in subclasses delegate to _predict().

    Example:
        class ImagesClient(ModalityClient[ImagesInput, ImagesOutput, ImagesParameters, ImageContent, ImageChunk]):
            modality = Modality.IMAGES

            async def generate(self, prompt: str, **parameters) -> ImageGenerationOutput:
                inputs = ImageGenerationInput(prompt=prompt)
                return await self._predict(inputs, **parameters)

    Hook contract — everything _predict() / _stream() invoke on self:
    - unary: parameter_mappers, _validate_artifacts, _init_request,
      _build_request, _make_request, _parse_response, _parse_content, _transform_output,
      _parse_tool_calls, _parse_reasoning, _parse_grounding, _parse_container,
      _get_usage, _parse_usage, _parse_finish_reason, _build_metadata
    - streaming: parameter_mappers, _validate_artifacts, _init_request,
      _build_request, _make_stream_request, _handle_error_response,
      _transform_output, and _stream_class via the modality stream namespaces
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    _usage_class: ClassVar[type[Usage]] = Usage
    _finish_reason_class: ClassVar[type[FinishReason]] = FinishReason

    modality: Modality
    model: Model
    provider: Provider | None = None
    protocol: Protocol | None = None
    auth: Authentication = Field(exclude=True)
    base_url: str | None = Field(None, exclude=True)

    @classmethod
    def _select_client(cls, model: Model, auth: Authentication) -> type[Self]:
        """Return the client class to construct for the resolved model and auth."""
        return cls

    @property
    def http_client(self) -> HTTPClient:
        """Shared HTTP client with connection pooling."""
        if self.provider is not None:
            return get_http_client(self.provider, self.modality)
        if self.protocol is not None:
            return get_http_client(self.protocol, self.modality)
        raise ClientNotFoundError(modality=self.modality)

    # Namespace properties - implemented by modality clients
    @property
    def sync(self) -> Any:
        """Sync namespace for blocking operations."""
        ...

    @property
    def stream(self) -> Any:
        """Stream namespace for streaming operations."""
        ...

    async def _predict(
        self,
        inputs: In,
        *,
        endpoint: str | None = None,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        **parameters: Unpack[Params],  # type: ignore[misc]
    ) -> Out:
        """Generic prediction - called by operation methods.

        Args:
            inputs: Operation-specific input object.
            endpoint: Optional endpoint path (e.g., "/generations").
            extra_body: Additional parameters to merge into the request body.
            extra_headers: Additional headers to merge into the request headers.
            **parameters: Operation-specific keyword arguments.

        Returns:
            Output of the parameterized type.
        """
        with telemetry.gen_ai_span(
            model=self.model,
            provider=self.provider,
            protocol=self.protocol,
            modality=self.modality,
        ) as (span, metric_attrs):
            inputs, parameters = self._validate_artifacts(inputs, **parameters)
            telemetry.add_input_event(span, inputs)
            request_body = self._build_request(
                inputs, extra_body=extra_body, **parameters
            )
            response = await self._make_request(
                request_body,
                endpoint=endpoint,
                extra_headers=extra_headers,
                **parameters,
            )
            response_data, content = self._parse_response(response)
            content = self._transform_output(content, **parameters)
            tool_calls = validate_tool_calls(
                self._parse_tool_calls(response_data),
                parameters.get("tools"),
            )
            reasoning, signature = self._parse_reasoning(response_data)
            kwargs: dict[str, Any] = {}
            if reasoning is not None:
                kwargs["reasoning"] = reasoning
            if signature:
                kwargs["signature"] = signature
            grounding = self._parse_grounding(response_data)
            if grounding is not None:
                kwargs["grounding"] = grounding
            container = self._parse_container(response_data)
            if container is not None:
                kwargs["container"] = container
            output = self._output_class()(
                content=content,
                usage=self._get_usage(response_data, content),
                finish_reason=self._get_finish_reason(response_data),
                metadata=self._build_metadata(response_data),
                tool_calls=tool_calls,
                **kwargs,
            )
            telemetry.record_output(span, output, metric_attrs)
            return output

    def _parse_tool_calls(self, response_data: dict[str, Any]) -> list[ToolCall]:
        """Parse tool calls from response. Override in providers that support tools."""
        return []

    def _parse_reasoning(
        self, response_data: dict[str, Any]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Parse reasoning from response. Returns (text, signature_blocks)."""
        return None, []

    def _parse_container(self, response_data: dict[str, Any]) -> dict[str, Any] | None:
        """Parse provider container state. Override in providers that reuse containers."""
        return None

    def _parse_grounding(self, response_data: dict[str, Any]) -> Grounding | None:
        """Parse web-search grounding from response."""
        return None

    def _stream(
        self,
        inputs: In,
        stream_class: type[Stream[Out, Params, Chunk]],
        *,
        endpoint: str | None = None,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        **parameters: Unpack[Params],  # type: ignore[misc]
    ) -> Stream[Out, Params, Chunk]:
        """Generic streaming - called by operation methods.

        Transport-agnostic: provider implements _make_stream_request() with
        whatever transport is appropriate (HTTP SSE, WebSocket, etc.).

        Args:
            inputs: Operation-specific input object.
            stream_class: The Stream class to instantiate.
            extra_body: Additional parameters to merge into the request body.
            extra_headers: Additional headers to merge into the request headers.
            **parameters: Operation-specific keyword arguments.

        Returns:
            Stream yielding chunks and providing final Output.

        Raises:
            StreamingNotSupportedError: If model doesn't support streaming.
        """
        if not self.model.streaming:
            raise StreamingNotSupportedError(model_id=self.model.id)

        inputs, parameters = self._validate_artifacts(inputs, **parameters)
        request_body = self._build_request(
            inputs, extra_body=extra_body, streaming=True, **parameters
        )
        request_attrs = telemetry.request_attributes(
            model=self.model,
            provider=self.provider,
            protocol=self.protocol,
            modality=self.modality,
        )
        span = telemetry.tracer.start_span(
            telemetry.span_name(self.modality, self.model),
            attributes={**request_attrs, "gen_ai.request.stream": True},
        )
        telemetry.add_input_event(span, inputs)
        sse_iterator = enrich_stream_errors(
            partial(
                self._make_stream_request,
                request_body,
                endpoint=endpoint,
                extra_headers=extra_headers,
                **parameters,
            ),
            self._handle_error_response,
        )
        sse_iterator = telemetry.bind_first_pull_to_span(sse_iterator, span)
        stream = stream_class(
            sse_iterator,
            transform_output=self._transform_output,
            stream_metadata={
                "model": self.model.id,
                "provider": self.provider or self.protocol,
                "modality": self.modality,
            },
            **parameters,
        )
        return telemetry.trace_stream(stream, span, metric_attributes=request_attrs)  # type: ignore[return-value]

    @classmethod
    @abstractmethod
    def parameter_mappers(cls) -> list[ParameterMapper[Content]]:
        """Provider-specific parameter mappers."""
        ...

    def _parse_response(
        self, response: dict[str, Any] | MediaResponse
    ) -> tuple[dict[str, Any], Content]:
        """Parse plain response data and bind access to any returned media."""
        if not isinstance(response, MediaResponse):
            return response, self._parse_content(response)

        content = self._parse_content(response.data)
        items = content if isinstance(content, list) else [content]
        for item in items:
            if isinstance(item, Artifact):
                item._bind_download(response.download_auth)
        return response.data, content

    @abstractmethod
    def _parse_content(
        self,
        response_data: dict[str, Any],
    ) -> Content:
        """Parse content from provider response."""
        ...

    def _parse_finish_reason(
        self, response_data: dict[str, Any]
    ) -> FinishReason | None:
        """Parse finish reason from provider response."""
        return None

    def _get_usage(self, response_data: dict[str, Any], content: Content) -> Usage:
        """Build typed usage from provider metrics and, when needed, parsed content."""
        raw = self._parse_usage(response_data)
        return self._usage_class(**raw)

    def _get_finish_reason(self, response_data: dict[str, Any]) -> FinishReason | None:
        """Get modality-typed finish reason from response."""
        raw = self._parse_finish_reason(response_data)
        if raw is None:
            return None
        if isinstance(raw, self._finish_reason_class):
            return raw
        return self._finish_reason_class(reason=raw.reason, message=raw.message)

    @classmethod
    @abstractmethod
    def _output_class(cls) -> type[Out]:
        """Return the Output class for this modality."""
        ...

    @abstractmethod
    async def _make_request(
        self,
        request_body: dict[str, Any],
        *,
        endpoint: str | None = None,
        extra_headers: dict[str, str] | None = None,
        **parameters: Unpack[Params],  # type: ignore[misc]
    ) -> dict[str, Any] | MediaResponse:
        """Return provider data, optionally paired with media download access."""
        ...

    async def _make_stream_request(
        self,
        request_body: dict[str, Any],
        *,
        endpoint: str | None = None,
        extra_headers: dict[str, str] | None = None,
        **parameters: Unpack[Params],  # type: ignore[misc]
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Return an unstarted transport generator; the shared stream owns its lifetime."""
        raise StreamingNotSupportedError(model_id=self.model.id)

    def _stream_class(self) -> type[Stream[Out, Params, Chunk]]:
        """Return the Stream class for this client."""
        raise StreamingNotSupportedError(model_id=self.model.id)

    def _validate_artifacts(
        self,
        inputs: In,
        **parameters: Unpack[Params],  # type: ignore[misc]
    ) -> tuple[In, dict[str, Any]]:
        """Validate and prepare artifacts in inputs and parameters."""
        return inputs, parameters

    def _build_metadata(self, response_data: dict[str, Any]) -> dict[str, Any]:
        """Build metadata dictionary from response data."""
        if self._content_fields:
            response_data = {
                k: v for k, v in response_data.items() if k not in self._content_fields
            }
        metadata: dict[str, Any] = {
            "model": self.model.id,
            "modality": self.modality,
            "raw_response": response_data,
        }
        response_model = response_data.get(self._response_model_key)
        if isinstance(response_model, str) and response_model.strip():
            metadata["response_model"] = response_model
        if self.provider is not None:
            metadata["provider"] = self.provider
        if self.protocol is not None:
            metadata["protocol"] = self.protocol
        return metadata

    def _handle_error_response(self, response: httpx.Response) -> None:
        """Handle error responses from provider APIs."""
        if not response.is_success:
            try:
                error_msg = response.json()["error"]["message"]
            except (
                JSONDecodeError,
                KeyError,
                TypeError,
                IndexError,
                UnicodeDecodeError,
            ):
                error_msg = response.text or f"HTTP {response.status_code}"

            raise httpx.HTTPStatusError(
                f"{self.provider or self.protocol} API error: {error_msg}",
                request=response.request,
                response=response,
            )

    def _transform_output(
        self,
        content: Content,
        **parameters: Unpack[Params],  # type: ignore[misc]
    ) -> Content:
        """Transform content using parameter mapper output transformations."""
        for mapper in self.parameter_mappers():
            value = parameters.get(mapper.name)
            content = mapper.parse_output(content, value)
        return content

    @abstractmethod
    def _init_request(self, inputs: In) -> dict[str, Any]:
        """Initialize provider-specific request structure from inputs."""
        ...

    def _build_request(
        self,
        inputs: In,
        extra_body: dict[str, Any] | None = None,
        streaming: bool = False,
        **parameters: Unpack[Params],  # type: ignore[misc]
    ) -> dict[str, Any]:
        """Build complete request by combining base request with parameters."""
        _ = streaming  # Passed through to provider mixins
        request = self._init_request(inputs)

        for mapper in self.parameter_mappers():
            value = parameters.pop(mapper.name, None)
            request = mapper.map(request, value, self.model)

        for name, value in parameters.items():
            if value is not None:
                warnings.warn(
                    f"Parameter '{name}' is not supported by model "
                    f"'{self.model.id}' and will be ignored.",
                    UnsupportedParameterWarning,
                    stacklevel=4,
                )

        if extra_body:
            self._deep_merge(request, extra_body)

        return request


class ClientSelector[Client: ModalityClient](typing.Protocol):
    """Class-level interface shared by registered provider and protocol clients."""

    @property
    def _default_base_url(self) -> str: ...

    def _select_client(self, model: Model, auth: Authentication) -> type[Client]: ...


__all__ = [
    "APIMixin",
    "ClientSelector",
    "ModalityClient",
]
