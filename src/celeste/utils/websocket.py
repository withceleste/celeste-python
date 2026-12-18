"""Shared WebSocket sender lifetime."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress

from websockets.asyncio.client import ClientConnection


@asynccontextmanager
async def websocket_sender(
    ws: ClientConnection, send: Callable[[], Awaitable[None]]
) -> AsyncIterator[None]:
    """Close a blocked receiver on write failure and propagate the original error."""
    failure: Exception | None = None

    async def write() -> None:
        """Run the writer while the consumer reads server events."""
        nonlocal failure
        try:
            await send()
        except Exception as exc:
            failure = exc
            try:
                await ws.close()
            except Exception as close_error:
                exc.add_note(f"WebSocket close also failed: {close_error}")

    sender = asyncio.create_task(write())
    try:
        yield
    finally:
        sender.cancel()
        with suppress(asyncio.CancelledError):
            await sender
        if failure is not None:
            raise failure
