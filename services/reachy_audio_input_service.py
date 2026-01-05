import asyncio
import uuid
from typing import Optional

import numpy as np
from loguru import logger
from pipecat.frames.frames import AudioRawFrame, Frame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ai_service import AIService


class ReachyAudioInputService(AIService):
    def __init__(self, mini, chunk_ms: int = 20, **kwargs):
        super().__init__(**kwargs)
        self._mini = mini
        self._chunk_ms = chunk_ms
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._sample_rate = 16000
        self._samples_per_chunk = int(self._sample_rate * self._chunk_ms / 1000)
        self._buffer = np.array([], dtype=np.float32)
        self._FrameProcessor__started = True
        logger.info("✅ ReachyAudioInputService initialized")

    async def start(self, frame_processor=None):
        await super().start(frame_processor)
        self._sample_rate = self._mini.media.get_input_audio_samplerate()
        if self._sample_rate <= 0:
            self._sample_rate = 16000
        self._samples_per_chunk = max(1, int(self._sample_rate * self._chunk_ms / 1000))
        self._buffer = np.array([], dtype=np.float32)
        self._mini.media.start_recording()
        self._running = True
        self._task = asyncio.create_task(self._capture_loop())
        logger.info(f"🎤 Reachy mic started at {self._sample_rate}Hz")

    async def stop(self, frame_processor=None):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self._mini.media.stop_recording()
        logger.info("🎤 Reachy mic stopped")

    async def _capture_loop(self):
        while self._running:
            try:
                sample = await asyncio.to_thread(self._mini.media.get_audio_sample)
            except Exception as exc:
                logger.error(f"❌ Reachy mic read error: {exc}")
                await asyncio.sleep(0.05)
                continue

            if sample is None:
                await asyncio.sleep(0.01)
                continue

            if isinstance(sample, (bytes, bytearray)):
                audio = np.frombuffer(sample, dtype=np.float32)
            else:
                audio = np.asarray(sample, dtype=np.float32)

            if audio.size == 0:
                await asyncio.sleep(0)
                continue

            if audio.ndim == 2:
                if audio.shape[1] > 1:
                    audio = audio.mean(axis=1)
                else:
                    audio = audio[:, 0]
            else:
                audio = audio.reshape(-1)

            if self._buffer.size == 0:
                self._buffer = audio
            else:
                self._buffer = np.concatenate((self._buffer, audio))

            while self._buffer.size >= self._samples_per_chunk:
                chunk = self._buffer[:self._samples_per_chunk]
                self._buffer = self._buffer[self._samples_per_chunk:]

                chunk = np.clip(chunk, -1.0, 1.0)
                audio_int16 = (chunk * 32767).astype(np.int16)
                frame = AudioRawFrame(
                    audio=audio_int16.tobytes(),
                    sample_rate=self._sample_rate,
                    num_channels=1,
                )
                frame.id = str(uuid.uuid4())
                frame.pts = None
                frame.transport_destination = None
                frame.audio_source = "mic"
                await self.push_frame(frame, FrameDirection.DOWNSTREAM)

            await asyncio.sleep(0)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
