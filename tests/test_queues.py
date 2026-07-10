import asyncio

from stream_text.pipeline import finish_workers, playback_worker, tts_worker
from stream_text.queues import close_queue, iter_queue
from stream_text.tts import SynthesizedAudio


def test_iter_queue_drains_items_before_shutdown() -> None:
    async def collect() -> list[str]:
        queue: asyncio.Queue = asyncio.Queue()
        await queue.put("first")
        await queue.put("second")
        await close_queue(queue)

        items = [item async for item in iter_queue(queue)]
        await queue.join()
        return items

    assert asyncio.run(collect()) == ["first", "second"]


def test_tts_and_playback_workers_drain_before_shutdown() -> None:
    class FakeTts:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def synthesize(self, text: str) -> SynthesizedAudio:
            self.seen.append(text)
            return SynthesizedAudio(
                pcm=text.encode(),
                sample_rate=16_000,
                channels=1,
                sample_width=2,
            )

    class FakePlayer:
        def __init__(self) -> None:
            self.played: list[bytes] = []

        async def play(self, audio: SynthesizedAudio) -> None:
            self.played.append(audio.pcm)

    async def run_workers() -> tuple[list[str], list[bytes]]:
        text_queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        audio_queue: asyncio.Queue = asyncio.Queue(maxsize=4)
        tts = FakeTts()
        player = FakePlayer()
        tts_task = asyncio.create_task(tts_worker(text_queue, audio_queue, tts))
        playback_task = asyncio.create_task(playback_worker(audio_queue, player))

        await text_queue.put("first")
        await text_queue.put("second")
        await finish_workers(text_queue, audio_queue, tts_task, playback_task)
        return tts.seen, player.played

    seen, played = asyncio.run(run_workers())

    assert seen == ["first", "second"]
    assert played == [b"first", b"second"]


def test_tts_worker_speaks_sanitized_text_and_skips_formatting_only_chunks() -> None:
    class FakeTts:
        def __init__(self) -> None:
            self.seen: list[str] = []

        def synthesize(self, text: str) -> SynthesizedAudio:
            self.seen.append(text)
            return SynthesizedAudio(
                pcm=text.encode(),
                sample_rate=16_000,
                channels=1,
                sample_width=2,
            )

    async def run_worker() -> list[str]:
        text_queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        audio_queue: asyncio.Queue = asyncio.Queue(maxsize=4)
        tts = FakeTts()
        tts_task = asyncio.create_task(tts_worker(text_queue, audio_queue, tts))

        await text_queue.put("**Hello** [world](https://example.com).")
        await text_queue.put("---")
        await close_queue(text_queue)
        await text_queue.join()
        await tts_task
        return tts.seen

    assert asyncio.run(run_worker()) == ["Hello world."]
