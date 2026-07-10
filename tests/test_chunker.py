import asyncio

from stream_text.chunker import TextChunker, chunk_text_stream


def test_chunker_flushes_on_sentence_boundary() -> None:
    chunker = TextChunker(min_chars=5, max_chars=80)

    chunks = chunker.feed("Hello world. Next")

    assert chunks == ["Hello world."]
    assert chunker.buffered == "Next"


def test_chunker_flushes_on_punctuation_near_max_chars() -> None:
    chunker = TextChunker(min_chars=10, max_chars=24)

    chunks = chunker.feed("First clause, second clause continues")

    assert chunks == ["First clause,"]
    assert chunker.buffered == "second clause continues"


def test_chunker_flushes_remaining_text() -> None:
    chunker = TextChunker(min_chars=10, max_chars=100)
    assert chunker.feed("partial text") == []

    assert chunker.flush() == ["partial text"]


def test_chunk_text_stream_flushes_after_latency_timeout() -> None:
    async def deltas():
        yield "partial"
        await asyncio.sleep(0.03)
        yield " end."

    async def collect():
        chunker = TextChunker(min_chars=20, max_chars=100)
        return [
            chunk
            async for chunk in chunk_text_stream(
                deltas(),
                chunker,
                latency_seconds=0.01,
            )
        ]

    assert asyncio.run(collect()) == ["partial", "end."]
