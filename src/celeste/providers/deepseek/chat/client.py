"""DeepSeek Chat API client mixin."""

from typing import Any, ClassVar

from celeste.core import UsageField
from celeste.protocols.chatcompletions import ChatCompletionsClient
from celeste.providers.google.auth import GoogleADC

from . import config


class DeepSeekChatClient(ChatCompletionsClient):
    """DeepSeek Chat Completions with Vertex AI endpoint routing."""

    _default_base_url: ClassVar[str] = config.BASE_URL

    @staticmethod
    def map_usage_fields(usage_data: dict[str, Any]) -> dict[str, int | float | None]:
        """Use DeepSeek's cache hit count when the nested count is absent."""
        usage = ChatCompletionsClient.map_usage_fields(usage_data)
        if usage[UsageField.CACHED_TOKENS] is None:
            usage[UsageField.CACHED_TOKENS] = usage_data.get("prompt_cache_hit_tokens")
        return usage

    def _get_vertex_endpoint(self, deepseek_endpoint: str) -> str:
        """Map DeepSeek endpoint to Vertex AI endpoint."""
        mapping: dict[str, str] = {
            config.DeepSeekChatEndpoint.CREATE_CHAT: config.VertexChatEndpoint.CREATE_CHAT,
        }
        vertex_endpoint = mapping.get(deepseek_endpoint)
        if vertex_endpoint is None:
            raise ValueError(f"No Vertex AI endpoint mapping for: {deepseek_endpoint}")
        return vertex_endpoint

    def _build_url(self, endpoint: str, streaming: bool = False) -> str:
        """Build the request URL, honoring an explicit base_url override."""
        if isinstance(self.auth, GoogleADC):
            vertex_url = self.auth.build_url(self._get_vertex_endpoint(endpoint))
            if self.base_url is None:
                return vertex_url
            vertex_path = vertex_url.removeprefix(self.auth.get_vertex_base_url())
            return f"{self.base_url.rstrip('/')}{vertex_path}"
        return super()._build_url(endpoint, streaming)


__all__ = ["DeepSeekChatClient"]
