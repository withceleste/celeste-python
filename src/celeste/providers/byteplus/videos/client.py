"""BytePlus Videos API client mixin."""

import asyncio
import logging
import time
from typing import Any, ClassVar

from celeste.client import APIMixin
from celeste.core import UsageField
from celeste.io import FinishReason

from . import config

logger = logging.getLogger(__name__)


class BytePlusVideosClient(APIMixin):
    """Mixin for BytePlus ModelArk Videos API with async polling.

    Provides shared implementation:
    - _make_request() - HTTP POST with async polling pattern

    The BytePlus Videos API uses async polling:
    1. POST to /api/v3/contents/generations/tasks to submit job
    2. Poll GET /api/v3/contents/generations/tasks/{task_id} until a terminal status
    3. Return final response

    Usage:
        class BytePlusVideosClient(BytePlusVideosMixin, VideosClient):
            def _parse_content(self, response_data):
                content = response_data.get("content", {})
                # Extract video from content["video_url"]...
    """

    _default_base_url: ClassVar[str] = config.BASE_URL
    _content_fields: ClassVar[set[str]] = {"content"}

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
        """Submit a BytePlus video generation task and poll until it finishes."""
        headers = await self._json_headers(extra_headers)

        if endpoint is None:
            endpoint = config.BytePlusVideosEndpoint.CREATE_VIDEO

        # Phase 1: Submit job
        logger.debug("Submitting video generation task to BytePlus")
        submit_response = await self.http_client.post(
            self._build_url(endpoint),
            headers=headers,
            json_body=request_body,
        )

        self._handle_error_response(submit_response)
        submit_data = submit_response.json()
        task_id = submit_data["id"]
        logger.info(f"BytePlus task submitted: {task_id}")

        # Phase 2: Poll for completion
        start_time = time.monotonic()

        # Wait before first poll
        await asyncio.sleep(config.POLLING_INTERVAL)

        while True:
            elapsed = time.monotonic() - start_time
            if elapsed >= config.POLLING_TIMEOUT:
                msg = f"BytePlus task {task_id} timed out after {config.POLLING_TIMEOUT} seconds"
                raise TimeoutError(msg)

            status_url = self._build_url(
                config.BytePlusVideosEndpoint.GET_VIDEO_STATUS.format(task_id=task_id)
            )
            logger.debug(f"Polling BytePlus task status: {task_id}")

            status_response = await self.http_client.get(
                status_url,
                headers=headers,
            )

            self._handle_error_response(status_response)
            status_data: dict[str, Any] = status_response.json()
            status = status_data.get("status")
            if not status:
                msg = f"BytePlus task {task_id} has no status"
                raise ValueError(msg)
            logger.debug(f"BytePlus task {task_id} status: {status}")

            if status == config.STATUS_SUCCEEDED:
                logger.info(f"BytePlus task {task_id} completed in {elapsed:.0f}s")
                return status_data

            if status not in (config.STATUS_QUEUED, config.STATUS_RUNNING):
                msg = f"BytePlus task {task_id} {status}"
                error = status_data.get("error")
                if isinstance(error, dict) and (detail := error.get("message")):
                    msg += f": {detail}"
                raise ValueError(msg)

            await asyncio.sleep(config.POLLING_INTERVAL)

    @staticmethod
    def map_usage_fields(usage_data: dict[str, Any]) -> dict[str, int | float | None]:
        """Map BytePlus Videos usage fields to unified names.

        Shared by client and streaming across all capabilities.
        """
        return {
            UsageField.TOTAL_TOKENS: usage_data.get("total_tokens"),
        }

    def _parse_content(self, response_data: dict[str, Any]) -> Any:
        """Parse content from BytePlus video generation response."""
        content = response_data.get("content", {})
        if not content:
            msg = "No content in response"
            raise ValueError(msg)
        return content

    def _parse_finish_reason(self, response_data: dict[str, Any]) -> FinishReason:
        """BytePlus provides status but not structured finish reasons."""
        return FinishReason(reason=None)


__all__ = ["BytePlusVideosClient"]
