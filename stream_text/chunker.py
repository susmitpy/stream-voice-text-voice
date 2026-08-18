from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable

STRONG_BOUNDARIES = ".!?\n"
SOFT_BOUNDARIES = ",;:"


class TextChunker:
    def __init__(
        self,
        *,
        min_chars: int = 24,
        max_chars: int = 220,
        hard_max_chars: int | None = None,
    ) -> None:
        if min_chars < 1:
            raise ValueError("min_chars must be positive.")
        if max_chars < min_chars:
            raise ValueError("max_chars must be greater than or equal to min_chars.")
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.hard_max_chars = hard_max_chars or max_chars * 2
        self._buffer = ""

    @property
    def buffered(self) -> str:
        return self._buffer

    def feed(self, text: str) -> list[str]:
        if not text:
            return []
        self._buffer += text
        return self._extract_ready_chunks()

    def flush(self) -> list[str]:
        chunk = self._buffer.strip()
        self._buffer = ""
        return [chunk] if chunk else []

    def _extract_ready_chunks(self) -> list[str]:
        chunks: list[str] = []
        while True:
            index = self._ready_boundary_index()
            if index is None:
                break
            raw_chunk = self._buffer[: index + 1]
            self._buffer = self._buffer[index + 1 :].lstrip()
            chunk = raw_chunk.strip()
            if chunk:
                chunks.append(chunk)
        return chunks

    def _ready_boundary_index(self) -> int | None:
        if not self._buffer.strip():
            return None

        strong = _last_index_of_any(self._buffer, STRONG_BOUNDARIES)
        if strong is not None and (strong + 1 >= self.min_chars or strong == len(self._buffer) - 1):
            return strong

        if len(self._buffer) < self.max_chars:
            return None

        soft = _last_index_of_any(self._buffer[: self.max_chars], SOFT_BOUNDARIES)
        if soft is not None and soft + 1 >= self.min_chars:
            return soft

        whitespace = self._buffer.rfind(" ", 0, self.max_chars)
        if whitespace >= self.min_chars:
            return whitespace

        if len(self._buffer) >= self.hard_max_chars:
            return self.max_chars - 1

        return None


async def chunk_text_stream(
    deltas: AsyncIterable[str],
    chunker: TextChunker,
    *,
    latency_seconds: float = 0.8,
) -> AsyncIterable[str]:
    """Chunk an async text stream, flushing partial text during quiet periods."""
    iterator = aiter(deltas)
    pending = asyncio.create_task(anext(iterator))

    while True:
        done, _ = await asyncio.wait({pending}, timeout=latency_seconds)
        if not done:
            for chunk in chunker.flush():
                yield chunk
            continue

        try:
            delta = pending.result()
        except StopAsyncIteration:
            break

        for chunk in chunker.feed(delta):
            yield chunk
        pending = asyncio.create_task(anext(iterator))

    for chunk in chunker.flush():
        yield chunk


def _last_index_of_any(text: str, chars: str) -> int | None:
    indexes = [text.rfind(char) for char in chars]
    index = max(indexes)
    return index if index >= 0 else None
