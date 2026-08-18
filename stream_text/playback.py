from __future__ import annotations

import asyncio

from .tts import SynthesizedAudio


class SoundDevicePlayer:
    async def play(self, audio: SynthesizedAudio) -> None:
        await asyncio.to_thread(self.play_sync, audio)

    def play_sync(self, audio: SynthesizedAudio) -> None:
        import sounddevice as sd

        dtype = _sounddevice_dtype(audio.sample_width)
        with sd.RawOutputStream(
            samplerate=audio.sample_rate,
            channels=audio.channels,
            dtype=dtype,
        ) as stream:
            stream.write(audio.pcm)


def _sounddevice_dtype(sample_width: int) -> str:
    match sample_width:
        case 1:
            return "uint8"
        case 2:
            return "int16"
        case 4:
            return "int32"
        case _:
            raise ValueError(f"Unsupported audio sample width: {sample_width}")
