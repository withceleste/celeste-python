"""Cohere Chat API client mixin."""

from collections.abc import AsyncGenerator
from typing import Any, ClassVar

from celeste.client import APIMixin
from celeste.core import UsageField
from celeste.io import FinishReason

from . import config


class CohereChatClient(APIMixin):
    """Mixin for Cohere Chat API capabilities.

    Provides shared implementation for all capabilities using the Chat API:
    - _make_request() - HTTP POST to /v2/chat
    - _make_stream_request() - HTTP streaming to /v2/chat
    - _parse_content() - Extract content array from response message
    - _parse_finish_reason() - Extract finish reason from response
    - _content_fields: ClassVar - Content field names to exclude from metadata

    Usage:
        class CohereTextClient(CohereChatMixin, TextClient):
            def _parse_content(self, response_data):
                content_array = super()._parse_content(response_data)
                text = content_array[0].get("text") or ""
                return text
    """

    _default_base_url: ClassVar[str] = config.BASE_URL
    _content_fields: ClassVar[set[str]] = {"message"}

    def _build_request(
        self,
        inputs: Any,
        extra_body: dict[str, Any] | None = None,
        streaming: bool = False,
        **parameters: Any,
    ) -> dict[str, Any]:
        """Build request with model ID and streaming flag."""
        request_body = super()._build_request(
            inputs, extra_body=extra_body, streaming=streaming, **parameters
        )
        request_body["model"] = self.model.id
        if streaming:
            request_body["stream"] = True
        return request_body

    async def _make_request(
        self,
        request_body: dict[str, Any],
        *,
        endpoint: str | None = None,
        extra_headers: dict[str, str] | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        """Make HTTP request to Cohere Chat API endpoint."""
        if endpoint is None:
            endpoint = config.CohereChatEndpoint.CREATE_CHAT

        headers = await self._json_headers(extra_headers)

        response = await self.http_client.post(
            self._build_url(endpoint),
            headers=headers,
            json_body=request_body,
        )
        self._handle_error_response(response)
        data: dict[str, Any] = response.json()
        return data

    async def _make_stream_request(
        self,
        request_body: dict[str, Any],
        *,
        endpoint: str | None = None,
        extra_headers: dict[str, str] | None = None,
        **parameters: Any,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Make streaming request to Cohere Chat API endpoint."""
        if endpoint is None:
            endpoint = config.CohereChatEndpoint.CREATE_CHAT

        headers = await self._json_headers(extra_headers)

        return self.http_client.stream_post(
            self._build_url(endpoint, streaming=True),
            headers=headers,
            json_body=request_body,
        )

    @staticmethod
    def map_usage_fields(usage_data: dict[str, Any]) -> dict[str, int | float | None]:
        """Map Cohere usage fields to unified names.

        Shared by client and streaming across all capabilities.
        """
        tokens = usage_data.get("tokens") or usage_data.get("billed_units") or {}
        inputs = tokens.get("input_tokens")
        outputs = tokens.get("output_tokens")
        total = tokens.get("total_tokens")
        if total is None and inputs is not None and outputs is not None:
            total = inputs + outputs
        return {
            UsageField.INPUT_TOKENS: inputs,
            UsageField.OUTPUT_TOKENS: outputs,
            UsageField.TOTAL_TOKENS: total,
            UsageField.CACHED_TOKENS: usage_data.get("cached_tokens"),
        }

    def _parse_content(self, response_data: dict[str, Any]) -> Any:
        """Parse content array from Chat API response message.

        Returns raw content array that modality clients extract from.
        """
        message = response_data.get("message", {})
        content_array = message.get("content", [])
        if not content_array:
            msg = "No content in response message"
            raise ValueError(msg)
        return content_array

    def _parse_finish_reason(self, response_data: dict[str, Any]) -> FinishReason:
        """Extract finish reason from Chat API response."""
        reason = response_data.get("finish_reason")
        return FinishReason(reason=reason)


__all__ = ["CohereChatClient"]
