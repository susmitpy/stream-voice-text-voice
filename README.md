Stream Text
===========

`stream-text` is a uv-managed Python 3.12 CLI that listens to your microphone,
transcribes local speech segments with faster-whisper, waits for Enter or a final
standalone spoken `Done`, streams the completed prompt to Gemini, converts
Gemini text chunks to local Piper speech, and plays the audio as it is produced.
Gemini is instructed to respond in plain text for speech, and the TTS path strips
Markdown markers before sending text to Piper.

The first version uses VAD-bounded Whisper chunks rather than true token-level
Whisper streaming. This keeps the implementation local and low-latency while
matching how standard Whisper models are normally exposed.

Setup
-----

```bash
uv sync
cp .env.example .env
```

Edit `.env`:

```bash
GEMINI_API_KEY=your_api_key
PIPER_MODEL=/absolute/path/to/en_US-voice.onnx
PIPER_CONFIG=/absolute/path/to/en_US-voice.onnx.json
```

Piper voice files are intentionally not downloaded at startup. Download a voice
from the Piper voice releases or your own model source, then point `PIPER_MODEL`
and `PIPER_CONFIG` at those files.

Run
---

```bash
uv run stream-text
```

Useful flags:

```bash
uv run stream-text \
  --whisper-model small \
  --whisper-device cpu \
  --whisper-language en \
  --gemini-model gemini-3-flash-preview \
  --piper-model /path/to/voice.onnx \
  --piper-config /path/to/voice.onnx.json \
  --sample-rate 16000
```

Speak naturally in short phrases, then press Enter in the terminal. You can also
end the prompt with `Done` as the final word. The terminator is removed before
the prompt is sent to Gemini.

Configuration
-------------

Required:

- `GEMINI_API_KEY`
- `PIPER_MODEL`

Defaults:

- `GEMINI_MODEL=gemini-3-flash-preview`
- `WHISPER_MODEL=small`
- `WHISPER_DEVICE=cpu`
- `WHISPER_COMPUTE_TYPE=int8`
- `WHISPER_LANGUAGE=en`
- `AUDIO_SAMPLE_RATE=16000`
- `AUDIO_FRAME_MS=30`
- `VAD_AGGRESSIVENESS=2`
- `TTS_MIN_CHARS=24`
- `TTS_MAX_CHARS=220`
- `TTS_LATENCY_SECONDS=0.8`

Set `WHISPER_LANGUAGE=auto` or pass `--whisper-language auto` to re-enable
Whisper language detection.

Tests
-----

```bash
uv run pytest
```

The automated tests cover Enter-key prompt submission, final-word `Done`
detection, Gemini SSE parsing, text chunking latency behavior, and queue
shutdown/draining.

Manual smoke test:

1. Run `uv run stream-text`.
2. Speak several short phrases.
3. Press Enter in the terminal, or say `Done` as the final word.
4. If using `Done`, confirm the final prompt is printed without `Done`.
5. Confirm Gemini text streams to the console.
6. Confirm Piper playback starts before the full Gemini response is complete.
7. Press `Ctrl-C` during listening or playback and confirm the process exits.