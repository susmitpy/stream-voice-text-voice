from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import AsyncIterable, Iterable

from .audio_input import MicrophoneSource
from .chunker import TextChunker, chunk_text_stream
from .config import Settings
from .gemini import GeminiClient
from .playback import SoundDevicePlayer
from .queues import ShutdownSignal, close_queue, iter_queue
from .stt import FasterWhisperTranscriber, transcribe_microphone
from .terminator import normalize_transcript, strip_done_terminator
from .tts import PiperSynthesizer, SynthesizedAudio, sanitize_text_for_speech


async def run_pipeline(settings: Settings) -> None:
    settings.validate_runtime()

    transcriber = FasterWhisperTranscriber(
        model_size=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        language=settings.whisper_language,
    )
    tts = PiperSynthesizer(settings.piper_model, settings.piper_config)

    print("Loading models...", flush=True)
    await preload_models(transcriber, tts)

    prompt = await collect_prompt(settings, transcriber)
    if not prompt:
        print("No prompt captured; exiting.", file=sys.stderr)
        return

    print("\nFinal prompt:")
    print(prompt)
    print("\nGemini:")

    text_queue: asyncio.Queue[str | ShutdownSignal] = asyncio.Queue(maxsize=8)
    audio_queue: asyncio.Queue[SynthesizedAudio | ShutdownSignal] = asyncio.Queue(maxsize=4)
    player = SoundDevicePlayer()

    tts_task = asyncio.create_task(tts_worker(text_queue, audio_queue, tts))
    playback_task = asyncio.create_task(playback_worker(audio_queue, player))

    try:
        gemini = GeminiClient(settings.gemini_api_key, settings.gemini_model)
        chunker = TextChunker(
            min_chars=settings.tts_min_chars,
            max_chars=settings.tts_max_chars,
        )
        deltas = _printing_deltas(gemini.stream_text(prompt))
        async for chunk in chunk_text_stream(
            deltas,
            chunker,
            latency_seconds=settings.tts_latency_seconds,
        ):
            await _put_or_task_error(text_queue, chunk, [tts_task, playback_task])

        _raise_task_errors(tts_task, playback_task)
        await finish_workers(text_queue, audio_queue, tts_task, playback_task)
    except BaseException:
        await cancel_workers(tts_task, playback_task)
        raise


async def preload_models(
    transcriber: FasterWhisperTranscriber,
    tts: PiperSynthesizer,
) -> None:
    await asyncio.gather(
        asyncio.to_thread(transcriber.preload),
        asyncio.to_thread(tts.preload),
    )


async def collect_prompt(
    settings: Settings,
    transcriber: FasterWhisperTranscriber,
) -> str:
    source = MicrophoneSource(
        sample_rate=settings.sample_rate,
        frame_ms=settings.frame_ms,
    )
    enter_pressed = asyncio.Event()
    stop_enter_watcher = threading.Event()
    enter_task = asyncio.create_task(
        _watch_for_enter(enter_pressed, stop_enter_watcher)
    )
    transcript_parts: list[str] = []
    print(
        "Listening. Speak your prompt, then press Enter. "
        "You can also say Done as the final word."
    )

    try:
        async for text in transcribe_microphone(
            frames=_frames_until_enter(source.frames(), enter_pressed),
            sample_rate=settings.sample_rate,
            frame_ms=settings.frame_ms,
            vad_aggressiveness=settings.vad_aggressiveness,
            vad_start_frames=settings.vad_start_frames,
            vad_end_frames=settings.vad_end_frames,
            transcriber=transcriber,
        ):
            print(f"[stt] {text}")
            transcript_parts.append(text)
            transcript = normalize_transcript(" ".join(transcript_parts))
            prompt, done = strip_done_terminator(transcript)
            if done:
                return prompt

        if enter_pressed.is_set():
            transcript = normalize_transcript(" ".join(transcript_parts))
            prompt, done = strip_done_terminator(transcript)
            return prompt if done else transcript

        return ""
    finally:
        stop_enter_watcher.set()
        await enter_task


async def _watch_for_enter(
    enter_pressed: asyncio.Event,
    stop_watching: threading.Event,
) -> None:
    if await asyncio.to_thread(_read_enter_line, sys.stdin, stop_watching):
        enter_pressed.set()


def _read_enter_line(stdin, stop_watching: threading.Event) -> bool:
    try:
        stdin.fileno()
    except (AttributeError, OSError, ValueError):
        line = stdin.readline()
        return line != ""

    import select

    while not stop_watching.is_set():
        try:
            readable, _writable, _errored = select.select([stdin], [], [], 0.05)
        except (OSError, ValueError):
            return False
        if readable:
            line = stdin.readline()
            return line != ""

    return False


async def _frames_until_enter(
    frames: AsyncIterable[bytes],
    enter_pressed: asyncio.Event,
) -> AsyncIterable[bytes]:
    iterator = aiter(frames)
    try:
        while True:
            try:
                frame = await anext(iterator)
            except StopAsyncIteration:
                break

            if enter_pressed.is_set():
                break
            yield frame
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            await aclose()


async def tts_worker(
    text_queue: asyncio.Queue[str | ShutdownSignal],
    audio_queue: asyncio.Queue[SynthesizedAudio | ShutdownSignal],
    tts: PiperSynthesizer,
) -> None:
    async for text in iter_queue(text_queue):
        text = sanitize_text_for_speech(text)
        if not text:
            continue
        audio = await asyncio.to_thread(tts.synthesize, text)
        await audio_queue.put(audio)


async def playback_worker(
    audio_queue: asyncio.Queue[SynthesizedAudio | ShutdownSignal],
    player: SoundDevicePlayer,
) -> None:
    async for audio in iter_queue(audio_queue):
        await player.play(audio)


async def finish_workers(
    text_queue: asyncio.Queue[str | ShutdownSignal],
    audio_queue: asyncio.Queue[SynthesizedAudio | ShutdownSignal],
    tts_task: asyncio.Task[None],
    playback_task: asyncio.Task[None],
) -> None:
    await _close_or_task_error(text_queue, [tts_task, playback_task])
    await _join_or_task_error(text_queue, [tts_task, playback_task])
    await tts_task

    await _close_or_task_error(audio_queue, [playback_task])
    await _join_or_task_error(audio_queue, [playback_task])
    await playback_task


async def cancel_workers(*tasks: asyncio.Task[None]) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _join_or_task_error(
    queue: asyncio.Queue,
    tasks: Iterable[asyncio.Task[None]],
) -> None:
    join_task = asyncio.create_task(queue.join())
    await _wait_for_operation_or_task_error(join_task, tasks)


async def _close_or_task_error(
    queue: asyncio.Queue,
    tasks: Iterable[asyncio.Task[None]],
) -> None:
    close_task = asyncio.create_task(close_queue(queue))
    await _wait_for_operation_or_task_error(close_task, tasks)


async def _put_or_task_error(
    queue: asyncio.Queue,
    item,
    tasks: Iterable[asyncio.Task[None]],
) -> None:
    put_task = asyncio.create_task(queue.put(item))
    await _wait_for_operation_or_task_error(put_task, tasks)


async def _wait_for_operation_or_task_error(
    operation: asyncio.Task[None],
    tasks: Iterable[asyncio.Task[None]],
) -> None:
    watched = {operation, *tasks}
    try:
        while watched:
            done, _pending = await asyncio.wait(
                watched,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                if task is operation:
                    _raise_task_errors(operation)
                    return

                _raise_task_errors(task)
                watched.discard(task)
    except BaseException:
        if not operation.done():
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
        raise


def _raise_task_errors(*tasks: asyncio.Task[None]) -> None:
    for task in tasks:
        if task.done() and not task.cancelled():
            exception = task.exception()
            if exception is not None:
                raise exception


async def _printing_deltas(deltas):
    async for delta in deltas:
        print(delta, end="", flush=True)
        yield delta
