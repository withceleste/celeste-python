"""Shared WebSocket sender lifetime."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress

from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed


@asynccontextmanager
async def websocket_sender(
    ws: ClientConnection,
    outbound: asyncio.Queue[str | None],
    *,
    close_session: Callable[[ClientConnection], Awaitable[None]] | None = None,
) -> AsyncIterator[None]:
    """Close a blocked receiver on write failure and propagate the original error."""
    ended = False
    failure: Exception | None = None

    async def send_frames() -> None:
        """Drain queued frames and close the session on the end marker."""
        nonlocal ended, failure
        try:
            while (frame := await outbound.get()) is not None:
                await ws.send(frame)
            ended = True
            if close_session is not None:
                await close_session(ws)
            await ws.close()
        except Exception as exc:
            failure = exc
            try:
                await ws.close()
            except Exception as close_error:
                exc.add_note(f"WebSocket close also failed: {close_error}")

    sender = asyncio.create_task(send_frames())
    try:
        yield
    except ConnectionClosed:
        if not ended:
            raise
    finally:
        sender.cancel()
        with suppress(asyncio.CancelledError):
            await sender
        if failure is not None:
            raise failure


__all__ = ["websocket_sender"]
