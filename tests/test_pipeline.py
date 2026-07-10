import asyncio

from stream_text import pipeline
from stream_text.config import Settings


def test_run_pipeline_preloads_models_before_listening(
    capsys,
    monkeypatch,
    tmp_path,
) -> None:
    events: list[str] = []
    transcriber_kwargs: dict[str, object] = {}

    class FakeTranscriber:
        def __init__(self, **kwargs) -> None:
            transcriber_kwargs.update(kwargs)

        def preload(self) -> None:
            events.append("stt_preload")

    class FakeTts:
        def __init__(self, *_args) -> None:
            pass

        def preload(self) -> None:
            events.append("tts_preload")

    async def fake_collect_prompt(_settings, _transcriber) -> str:
        events.append("collect_prompt")
        print(
            "Listening. Speak your prompt, then press Enter. "
            "You can also say Done as the final word."
        )
        return ""

    piper_model = tmp_path / "voice.onnx"
    piper_model.write_bytes(b"")
    monkeypatch.setattr(pipeline, "FasterWhisperTranscriber", FakeTranscriber)
    monkeypatch.setattr(pipeline, "PiperSynthesizer", FakeTts)
    monkeypatch.setattr(pipeline, "collect_prompt", fake_collect_prompt)

    settings = Settings(gemini_api_key="key", piper_model=piper_model)

    asyncio.run(pipeline.run_pipeline(settings))

    output = capsys.readouterr().out
    assert output.index("Loading models...") < output.index("Listening.")
    assert transcriber_kwargs["language"] == "en"
    assert set(events[:2]) == {"stt_preload", "tts_preload"}
    assert events[2] == "collect_prompt"


def test_collect_prompt_enter_waits_for_pending_transcription(monkeypatch) -> None:
    class FakeSource:
        def __init__(self, **_kwargs) -> None:
            pass

        async def frames(self):
            while True:
                yield b"frame"
                await asyncio.sleep(0)

    async def fake_watch_for_enter(enter_pressed, _stop_watching) -> None:
        await asyncio.sleep(0)
        enter_pressed.set()

    async def fake_transcribe_microphone(*, frames, **_kwargs):
        async for _frame in frames:
            pass
        await asyncio.sleep(0)
        yield "summarize the meeting"

    monkeypatch.setattr(pipeline, "MicrophoneSource", FakeSource)
    monkeypatch.setattr(pipeline, "_watch_for_enter", fake_watch_for_enter)
    monkeypatch.setattr(pipeline, "transcribe_microphone", fake_transcribe_microphone)

    prompt = asyncio.run(
        pipeline.collect_prompt(Settings(gemini_api_key="key"), object())
    )

    assert prompt == "summarize the meeting"


def test_collect_prompt_spoken_done_still_terminates_and_strips_done(
    monkeypatch,
) -> None:
    class FakeSource:
        def __init__(self, **_kwargs) -> None:
            pass

        async def frames(self):
            while True:
                yield b"frame"
                await asyncio.sleep(0)

    async def fake_watch_for_enter(_enter_pressed, stop_watching) -> None:
        while not stop_watching.is_set():
            await asyncio.sleep(0)

    async def fake_transcribe_microphone(**_kwargs):
        yield "write a haiku done"

    monkeypatch.setattr(pipeline, "MicrophoneSource", FakeSource)
    monkeypatch.setattr(pipeline, "_watch_for_enter", fake_watch_for_enter)
    monkeypatch.setattr(pipeline, "transcribe_microphone", fake_transcribe_microphone)

    prompt = asyncio.run(
        pipeline.collect_prompt(Settings(gemini_api_key="key"), object())
    )

    assert prompt == "write a haiku"
