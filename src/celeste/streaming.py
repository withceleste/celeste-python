"""Streaming support for Celeste."""

import asyncio
import weakref
from abc import ABC, abstractmethod
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Iterator,
)
from contextlib import aclosing, suppress
from types import TracebackType
from typing import Any, ClassVar, Self, Unpack

import httpx
from anyio.from_thread import start_blocking_portal

from celeste.exceptions import StreamEventError, StreamNotExhaustedError
from celeste.grounding import Grounding
from celeste.io import Chunk as ChunkBase, FinishReason, Output, Usage
from celeste.parameters import Parameters
from celeste.tools import ToolCall, validate_tool_calls
from celeste.types import Message, RawUsage, ToolActivity


async def enrich_stream_errors(
    factory: Callable[[], Awaitable[AsyncGenerator[dict[str, Any], None]]],
    error_handler: Callable[[httpx.Response], None],
) -> AsyncIterator[dict[str, Any]]:
    """Lazily create and close the transport iterator, enriching HTTP errors."""
    try:
        async with aclosing(await factory()) as iterator:
            async for event in iterator:
                yield event
    except httpx.HTTPStatusError as e:
        error_handler(e.response)
        raise  # Unreachable — error_handler always raises for error responses


class PendingReadError(RuntimeError):
    """Another consumer already owns the next read on this stream."""


class Stream[Out: Output, Params: Parameters, Chunk: ChunkBase](ABC):
    """Async iterator wrapper providing final Output access after stream exhaustion.

    Supports both async iteration (`async for chunk in stream`) and sync iteration
    (`for chunk in stream`). Sync iteration uses anyio's blocking portal to maintain
    a persistent event loop in a dedicated thread.

    Note: For high-volume scenarios, async iteration is recommended. Sync iteration
    creates a background thread per stream.
    """

    _usage_class: ClassVar[type[Usage]] = Usage
    _finish_reason_class: ClassVar[type[FinishReason]] = FinishReason
    _chunk_class: ClassVar[type[ChunkBase]]
    _output_class: ClassVar[type[Output]]
    _empty_content: ClassVar[Any]
    _error_type_fields: ClassVar[tuple[str, ...]] = ("type", "code")
    _response_model_key: ClassVar[str] = "model"

    def __init__(
        self,
        sse_iterator: AsyncIterator[dict[str, Any]],
        transform_output: Callable[..., Any] | None = None,
        stream_metadata: dict[str, Any] | None = None,
        **parameters: Unpack[Params],  # type: ignore[misc]
    ) -> None:
        """Initialize stream with SSE iterator."""
        self._sse_iterator = sse_iterator
        self._chunks: list[Chunk] = []
        self._closed = False
        self._terminated = False
        self._pending: asyncio.Future[dict[str, Any]] | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._output: Out | None = None
        self._parameters = parameters
        self._transform_output = transform_output
        self._stream_metadata = stream_metadata or {}
        # Sync iteration state (portal lifecycle managed by _iter_chunks generator)
        self._sync_generator: weakref.ref[Generator[Chunk, None, None]] | None = None

    def _build_error_from_value(self, error: Any) -> dict[str, Any]:  # noqa: ANN401
        """Extract {type, message} from an error value using _error_type_fields."""
        if isinstance(error, dict):
            error_type = None
            for field in self._error_type_fields:
                val = error.get(field)
                if val is not None:
                    error_type = str(val)
                    break
            return {
                "type": error_type,
                "message": error.get("message", "Unknown error"),
            }
        # Non-dict error value (e.g., plain string from Cohere)
        return {"message": str(error) if error else "Unknown error"}

    def _parse_stream_error(self, event_data: dict[str, Any]) -> dict[str, Any] | None:
        """Detect error events in the SSE stream.

        Handles two generic SSE error patterns:
        1. Type-based: {"type": "error", "error": {"type": "...", "message": "..."}}
        2. Field-based: {"error": {"message": "...", "type": "..."}}

        Override in provider mixin for non-standard error shapes.
        """
        error = None

        # Pattern 1: Type-based — event has "type": "error" with nested error
        if event_data.get("type") == "error":
            error = event_data.get("error", {})
        # Pattern 2: Field-based — event has top-level "error" dict
        elif isinstance(event_data.get("error"), dict):
            error = event_data["error"]

        if error is None:
            return None

        return self._build_error_from_value(error)

    def _parse_chunk_content(self, event_data: dict[str, Any]) -> Any | None:  # noqa: ANN401
        """Parse content from chunk event. Override in provider mixin."""
        return None

    def _parse_chunk_reasoning(self, event_data: dict[str, Any]) -> str | None:
        """Parse reasoning delta from chunk event. Override in providers with reasoning."""
        return None

    def _parse_chunk_tool_activity(
        self, event_data: dict[str, Any]
    ) -> ToolActivity | None:
        """Parse native tool activity from chunk event. Override in providers that emit it."""
        return None

    def _parse_chunk_transcript(self, event_data: dict[str, Any]) -> Message | None:
        """Parse a speech transcript fragment from chunk event. Override in providers that emit it."""
        return None

    def _parse_chunk_tool_calls(self, event_data: dict[str, Any]) -> list[ToolCall]:
        """Parse completed tool calls from chunk event. Override in providers that emit them."""
        return []

    def _wrap_chunk_content(self, raw_content: Any) -> Any:  # noqa: ANN401
        """Wrap raw content into chunk content type. Override for type transformation."""
        return raw_content

    def _is_terminal_event(self, event_data: dict[str, Any]) -> bool:
        """Check if this event ends the stream. Override in provider mixin."""
        return False

    def _parse_chunk(self, event: dict[str, Any]) -> Chunk | None:
        """Parse SSE event into Chunk (returns None to filter lifecycle events)."""
        error = self._parse_stream_error(event)
        if error is not None:
            raise StreamEventError(
                message=error.get("message", "Unknown stream error"),
                error_type=error.get("type"),
                event_data=event,
                provider=self._stream_metadata.get("provider"),
            )
        content = self._parse_chunk_content(event)
        reasoning = self._parse_chunk_reasoning(event)
        tool_activity = self._parse_chunk_tool_activity(event)
        transcript = self._parse_chunk_transcript(event)
        tool_calls = self._parse_chunk_tool_calls(event)
        usage = self._get_chunk_usage(event)
        finish_reason = self._get_chunk_finish_reason(event)
        if (
            content is None
            and reasoning is None
            and tool_activity is None
            and transcript is None
            and not tool_calls
            and usage is None
            and finish_reason is None
        ):
            return None
        content = (
            self._wrap_chunk_content(content)
            if content is not None
            else self._empty_content
        )
        kwargs: dict[str, Any] = {}
        if reasoning is not None:
            kwargs["reasoning"] = reasoning
        if tool_activity is not None:
            kwargs["tool_activity"] = tool_activity
        if transcript is not None:
            kwargs["transcript"] = transcript
        if tool_calls:
            kwargs["tool_calls"] = validate_tool_calls(
                tool_calls, self._parameters.get("tools")
            )
        return self._chunk_class(  # type: ignore[return-value]
            content=content,
            finish_reason=finish_reason,
            usage=usage,
            metadata={"event_data": event},
            **kwargs,
        )

    @abstractmethod
    def _aggregate_content(self, chunks: list[Chunk]) -> Any:  # noqa: ANN401
        """Aggregate content from chunks into raw content (modality-specific)."""
        ...

    def _parse_output(self, chunks: list[Chunk], **parameters: Unpack[Params]) -> Out:  # type: ignore[misc]
        """Parse final Output from accumulated chunks."""
        raw_content = self._aggregate_content(chunks)
        content = (
            self._transform_output(raw_content, **parameters)
            if self._transform_output
            else raw_content
        )
        raw_events = self._aggregate_event_data(chunks)
        reasoning = self._aggregate_reasoning(chunks)
        signature = self._aggregate_signature(chunks, raw_events)
        kwargs: dict[str, Any] = {}
        if reasoning is not None:
            kwargs["reasoning"] = reasoning
        if signature:
            kwargs["signature"] = signature
        grounding = self._aggregate_grounding(chunks, raw_events)
        if grounding is not None:
            kwargs["grounding"] = grounding
        container = self._aggregate_container(chunks, raw_events)
        if container is not None:
            kwargs["container"] = container
        tool_calls = validate_tool_calls(
            self._aggregate_tool_calls(chunks, raw_events),
            parameters.get("tools"),
        )
        metadata = self._build_stream_metadata(raw_events)
        raw_response = self._aggregate_raw_response(chunks, raw_events)
        usage: Usage | None = None
        if raw_response is not None:
            metadata["raw_response"] = raw_response
            response_model = raw_response.get(self._response_model_key)
            if isinstance(response_model, str) and response_model.strip():
                metadata["response_model"] = response_model
            usage = self._usage_from_raw_response(raw_response)
        output = self._output_class(
            content=content,
            usage=usage or self._aggregate_usage(chunks),
            finish_reason=self._aggregate_finish_reason(chunks),
            metadata=metadata,
            tool_calls=tool_calls,
            **kwargs,
        )
        return output  # type: ignore[return-value]

    def _aggregate_tool_calls(
        self, chunks: list[Chunk], raw_events: list[dict[str, Any]]
    ) -> list[ToolCall]:
        """Aggregate tool calls from stream events. Override in providers that support tools."""
        return []

    def _aggregate_grounding(
        self, chunks: list[Chunk], raw_events: list[dict[str, Any]]
    ) -> Grounding | None:
        """Aggregate web-search grounding from stream events."""
        return None

    def _aggregate_container(
        self, chunks: list[Chunk], raw_events: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Aggregate provider container state. Override in provider streams."""
        return None

    def _aggregate_raw_response(
        self, chunks: list[Chunk], raw_events: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Reconstruct the final response dict; providers override for wrapped/split wires."""
        for event in reversed(raw_events):
            if isinstance(event.get("usage"), dict):
                return event
        return None

    def _usage_from_raw_response(self, raw_response: dict[str, Any]) -> Usage | None:
        """Typed usage from the assembled response. Providers with split usage override."""
        return None

    def _aggregate_reasoning(self, chunks: list[Chunk]) -> str | None:
        """Aggregate reasoning from chunks. Override in modality streams."""
        return None

    def _aggregate_signature(
        self, chunks: list[Chunk], raw_events: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Aggregate signature blocks from stream. Override in provider streams."""
        return []

    def _parse_chunk_usage(self, event_data: dict[str, Any]) -> RawUsage | None:
        """Parse usage from chunk event. Override in provider mixin."""
        return None

    def _parse_chunk_finish_reason(
        self, event_data: dict[str, Any]
    ) -> FinishReason | None:
        """Parse finish reason from chunk event. Override in provider mixin."""
        return None

    def _get_chunk_usage(self, event_data: dict[str, Any]) -> Usage | None:
        """Get modality-typed usage from chunk event."""
        raw = self._parse_chunk_usage(event_data)
        if raw is None:
            return None
        return self._usage_class(**raw)

    def _get_chunk_finish_reason(
        self, event_data: dict[str, Any]
    ) -> FinishReason | None:
        """Get modality-typed finish reason from chunk event."""
        raw = self._parse_chunk_finish_reason(event_data)
        if raw is None:
            return None
        if isinstance(raw, self._finish_reason_class):
            return raw
        return self._finish_reason_class(reason=raw.reason)

    def _build_stream_metadata(
        self, raw_events: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Build metadata for streaming. Providers override to filter content."""
        return {**self._stream_metadata, "raw_events": raw_events}

    def _aggregate_usage(self, chunks: list[Chunk]) -> Usage:
        """Aggregate usage across chunks (last chunk with usage wins)."""
        for chunk in reversed(chunks):
            if chunk.usage:
                return chunk.usage
        return self._usage_class()

    def _aggregate_finish_reason(self, chunks: list[Chunk]) -> FinishReason | None:
        """Aggregate finish reason across chunks (last chunk with finish_reason wins)."""
        for chunk in reversed(chunks):
            if chunk.finish_reason:
                return chunk.finish_reason
        return None

    def _aggregate_event_data(self, chunks: list[Chunk]) -> list[dict[str, Any]]:
        """Collect raw event_data from chunk metadata."""
        events: list[dict[str, Any]] = []
        for chunk in chunks:
            event_data = chunk.metadata.get("event_data")
            if isinstance(event_data, dict):
                events.append(event_data)
        return events

    def __repr__(self) -> str:
        """Developer-friendly representation showing stream state."""
        if self._output:
            state = "done"
        elif self._closed:
            state = "closed"
        elif self._chunks:
            state = "streaming"
        else:
            state = "idle"

        chunks = f", {len(self._chunks)} chunks" if self._chunks else ""
        return f"<{self.__class__.__name__}: {state}{chunks}>"

    # AsyncIterator protocol
    def __aiter__(self) -> Self:
        """Return self as async iterator."""
        return self

    async def __anext__(self) -> Chunk:
        """Yield next chunk from stream."""
        if self._closed:
            raise StopAsyncIteration
        if self._pending is not None:
            raise PendingReadError("Stream already has a pending next chunk")

        try:
            while not self._terminated:
                self._pending = asyncio.ensure_future(anext(self._sse_iterator))
                try:
                    event = await self._pending
                except StopAsyncIteration:
                    break
                finally:
                    self._pending = None
                if self._closed:
                    raise StopAsyncIteration
                chunk = self._parse_chunk(event)
                self._terminated = self._is_terminal_event(event)
                if chunk is not None:
                    self._chunks.append(chunk)
                    return chunk

            # Stream exhausted naturally or by its terminal event
            if self._chunks:
                self._output = self._parse_output(self._chunks, **self._parameters)
        except BaseException:
            await self.aclose()
            raise

        await self.aclose()
        raise StopAsyncIteration

    # Iterator protocol (sync)
    def __iter__(self) -> Iterator[Chunk]:
        """Return the sync chunk generator, weakly retained so context exit can close it."""
        if self._sync_generator is not None:
            active = self._sync_generator()
            if active is not None:
                return active
        generator = self._iter_chunks()
        self._sync_generator = weakref.ref(generator)
        return generator

    def _iter_chunks(self) -> Generator[Chunk, None, None]:
        """Yield chunks through a blocking portal whose finally closes it and the stream."""
        portal_cm = start_blocking_portal()
        portal = portal_cm.__enter__()
        try:
            while True:
                try:
                    yield portal.call(self.__anext__)
                except StopAsyncIteration:
                    return
        finally:
            if not self._closed:
                with suppress(RuntimeError):
                    portal.call(self.aclose)
            portal_cm.__exit__(None, None, None)

    # AsyncContextManager protocol
    async def __aenter__(self) -> Self:
        """Enter context - return self for iteration."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        """Exit context - ensure cleanup even on exception."""
        await self.aclose()
        return False  # Propagate exceptions

    # ContextManager protocol (sync)
    def __enter__(self) -> Self:
        """Enter sync context - return self for iteration."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit sync context, closing the retained chunk generator and its portal."""
        if self._sync_generator is not None:
            generator = self._sync_generator()
            if generator is not None:
                generator.close()

    @property
    def output(self) -> Out:
        """Access final Output after stream exhaustion (raises StreamNotExhaustedError if not ready)."""
        if self._output is None:
            raise StreamNotExhaustedError()
        return self._output

    async def aclose(self) -> None:
        """Explicitly close stream and cleanup resources."""
        task = self._close_task
        if task is None:
            if self._closed:
                return
            self._closed = True
            task = asyncio.create_task(self._close_iterator(self._pending))
            if not task.done():
                self._close_task = task
        await asyncio.shield(task)

    async def _close_iterator(
        self, pending: asyncio.Future[dict[str, Any]] | None
    ) -> None:
        """Stop a pending read before closing the iterator that owns the transport."""
        try:
            if pending is not None:
                pending.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await pending
            if hasattr(self._sse_iterator, "aclose"):
                await self._sse_iterator.aclose()
        finally:
            self._close_task = None


__all__ = ["Stream", "enrich_stream_errors"]
