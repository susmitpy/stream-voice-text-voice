from __future__ import annotations

from collections.abc import AsyncIterable


class MicrophoneSource:
    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        frame_ms: int = 30,
        device: int | str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.device = device

    async def frames(self) -> AsyncIterable[bytes]:
        import asyncio

        import sounddevice as sd

        frame_samples = int(self.sample_rate * self.frame_ms / 1000)
        with sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=frame_samples,
            channels=1,
            dtype="int16",
            device=self.device,
        ) as stream:
            while True:
                data, _overflowed = await asyncio.to_thread(stream.read, frame_samples)
                yield bytes(data)
