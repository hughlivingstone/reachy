import asyncio
import queue
import threading
import time

import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    AudioRawFrame,
    Frame,
    StartFrame,
    EndFrame,
    CancelFrame,
    StartInterruptionFrame,
    UserStartedSpeakingFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection

from services.audio_output_registry import set_output_service


def _resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio
    duration = len(audio) / src_rate
    target_len = int(duration * dst_rate)
    if target_len <= 0:
        return np.array([], dtype=np.float32)
    try:
        from scipy.signal import resample

        return resample(audio, target_len).astype(np.float32)
    except Exception:
        x_old = np.linspace(0, duration, num=len(audio), endpoint=False)
        x_new = np.linspace(0, duration, num=target_len, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


class ReachyAudioOutputService(FrameProcessor):
    def __init__(self, mini, output_sample_rate: int | None = None, gain: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self._mini = mini
        self._output_sample_rate = output_sample_rate or self._mini.media.get_output_audio_samplerate()
        self._gain = max(0.0, min(gain, 1.0))
        self._audio_queue = queue.Queue(maxsize=2000)
        self._audio_thread = None
        self._running = False
        self._drop_audio = False
        self._playback_lock = asyncio.Lock()

        self._is_speaking = False
        self._last_audio_time = 0.0
        self._speaking_lock = threading.Lock()

        set_output_service(self)
        self._FrameProcessor__started = True
        logger.info(f"✅ ReachyAudioOutputService initialized at {self._output_sample_rate}Hz (gain={self._gain})")

    @property
    def is_speaking(self) -> bool:
        with self._speaking_lock:
            return self._is_speaking or (time.time() - self._last_audio_time < 0.6)

    @property
    def last_audio_time(self) -> float:
        with self._speaking_lock:
            return self._last_audio_time

    def _clear_audio_queue(self):
        cleared = 0
        while True:
            try:
                self._audio_queue.get_nowait()
                cleared += 1
            except queue.Empty:
                break
        if cleared > 0:
            logger.debug(f"🗑️ Cleared {cleared} audio chunks from queue")

    def _audio_writer_thread(self):
        while self._running:
            try:
                audio = self._audio_queue.get(timeout=0.1)
                if audio is None:
                    with self._speaking_lock:
                        self._is_speaking = False
                    break

                self._mini.media.push_audio_sample(audio)

                from services.metrics_service import MetricsService

                metrics = MetricsService.get_instance()
                metrics.log_metric_once("audio_output_start")
                metrics.report()

                with self._speaking_lock:
                    self._is_speaking = True
                    self._last_audio_time = time.time()
            except queue.Empty:
                with self._speaking_lock:
                    self._is_speaking = False
                continue
            except Exception as exc:
                logger.error(f"❌ Reachy audio output error: {exc}")

    async def _start_playback(self):
        async with self._playback_lock:
            if self._running:
                return
            try:
                self._mini.media.start_playing()
            except Exception as exc:
                logger.error(f"❌ Failed to start Reachy audio output: {exc}")
                return

            self._running = True
            self._audio_thread = threading.Thread(target=self._audio_writer_thread, daemon=True)
            self._audio_thread.start()

    async def _stop_playback(self):
        async with self._playback_lock:
            self._running = False
            if self._audio_queue:
                try:
                    self._audio_queue.put_nowait(None)
                except Exception:
                    pass

            if self._audio_thread:
                self._audio_thread.join(timeout=1.0)
                self._audio_thread = None

            try:
                self._mini.media.stop_playing()
            except Exception as exc:
                logger.warning(f"⚠️ Failed to stop Reachy audio output: {exc}")

    async def _flush_playback(self):
        async with self._playback_lock:
            if not self._running:
                return

            self._running = False
            if self._audio_queue:
                try:
                    self._audio_queue.put_nowait(None)
                except Exception:
                    pass

            if self._audio_thread:
                self._audio_thread.join(timeout=1.0)
                self._audio_thread = None

            try:
                self._mini.media.stop_playing()
            except Exception as exc:
                logger.warning(f"⚠️ Failed to stop Reachy audio output: {exc}")
                return

            self._clear_audio_queue()

            try:
                self._mini.media.start_playing()
            except Exception as exc:
                logger.warning(f"⚠️ Failed to restart Reachy audio output: {exc}")
                return

            self._running = True
            self._audio_thread = threading.Thread(target=self._audio_writer_thread, daemon=True)
            self._audio_thread.start()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            if self._drop_audio:
                logger.info("🔊 Reachy output unmuted for new response")
            self._drop_audio = False
        if isinstance(frame, StartFrame):
            await self._start_playback()
        elif isinstance(frame, EndFrame):
            await self._stop_playback()
        elif isinstance(frame, (CancelFrame, StartInterruptionFrame, UserStartedSpeakingFrame)) or \
                type(frame).__name__ == "UserSpeakingFrame":
            self._drop_audio = True
            with self._speaking_lock:
                self._is_speaking = False
                self._last_audio_time = 0.0
            self._clear_audio_queue()
            await self._flush_playback()
            logger.warning(f"🛑 Interrupted ({type(frame).__name__})! Clearing audio queue.")
        elif isinstance(frame, AudioRawFrame):
            audio_source = getattr(frame, "audio_source", None)
            if audio_source is not None and audio_source != "tts":
                await self.push_frame(frame, direction)
                return
            if self._drop_audio:
                await self.push_frame(frame, direction)
                return

            audio = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) / 32768.0
            if frame.num_channels > 1:
                total_samples = audio.size // frame.num_channels
                if total_samples > 0:
                    audio = audio[: total_samples * frame.num_channels]
                    audio = audio.reshape(total_samples, frame.num_channels).mean(axis=1)
                else:
                    audio = np.array([], dtype=np.float32)

            if frame.sample_rate != self._output_sample_rate and audio.size > 0:
                audio = _resample_audio(audio, frame.sample_rate, self._output_sample_rate)

            if audio.size > 0:
                if self._gain != 1.0:
                    audio = np.clip(audio * self._gain, -1.0, 1.0)
                try:
                    self._audio_queue.put(audio.astype(np.float32), timeout=0.1)
                except queue.Full:
                    logger.warning("⚠️ Reachy audio queue full, dropping frame")

        await self.push_frame(frame, direction)
