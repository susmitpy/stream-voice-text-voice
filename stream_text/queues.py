from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ShutdownSignal:
    reason: str = "shutdown"


SHUTDOWN = ShutdownSignal()


async def close_queue(queue: asyncio.Queue[T | ShutdownSignal]) -> None:
    await queue.put(SHUTDOWN)


async def iter_queue(queue: asyncio.Queue[T | ShutdownSignal]) -> AsyncIterator[T]:
    while True:
        item = await queue.get()
        if item is SHUTDOWN:
            queue.task_done()
            break
        try:
            yield item
        finally:
            queue.task_done()
