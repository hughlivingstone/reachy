
import asyncio
import time
from typing import AsyncGenerator

from pipecat.frames.frames import (
    AudioRawFrame, 
    ErrorFrame, 
    TextFrame, 
    Frame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame
)
from pipecat.services.ai_service import AIService
from pipecat.processors.frame_processor import FrameDirection
import collections
import mlx_whisper
import numpy as np
from loguru import logger

# Global lock for Metal access
metal_lock = asyncio.Lock()

class MLXWhisperService(AIService):
    """
    MLX Whisper-based STT service that accumulates audio until user stops speaking.
    
    Unlike streaming STT services, Whisper works best with complete utterances,
    so we buffer audio during speech and transcribe when silence is detected.
    """
    
    def __init__(self, model: str = "mlx-community/whisper-small.en-mlx-q4", **kwargs):
        # Use whisper-small.en for faster transcription (vs large-v3-turbo)
        super().__init__(**kwargs)
        self._model = model
        self._audio_buffer = bytearray()
        # Pre-roll buffer to capture start of speech (0.5s @ ~30ms frames -> ~16 frames)
        self._preroll_buffer = collections.deque(maxlen=20)
        self._is_speaking = False
        self._sample_rate = 16000
        # Echo suppression tracking
        self._bot_was_speaking_at_start = False
        # Force started to avoid errors during initialization
        self._FrameProcessor__started = True
        logger.info(f"Initializing MLX Whisper with model: {self._model}")

    def _is_bot_speaking(self) -> bool:
        """Check if the bot is currently speaking (for echo suppression)."""
        try:
            from services.pyaudio_output_service import PyAudioOutputService
            output_service = PyAudioOutputService.get_instance()
            if output_service:
                return output_service.is_speaking
        except Exception:
            pass
        return False
    
    def _get_bot_speaking_duration(self) -> float:
        """Get how long the bot has been speaking (for interrupt detection)."""
        try:
            from services.pyaudio_output_service import PyAudioOutputService
            output_service = PyAudioOutputService.get_instance()
            if output_service and output_service._last_audio_time > 0:
                # Return how long ago audio started (approximation)
                return time.time() - output_service._last_audio_time
        except Exception:
            pass
        return float('inf')

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        
        if isinstance(frame, UserStartedSpeakingFrame):
            # User started speaking - clear buffer and start collecting
            self._audio_buffer.clear()
            # Prepend pre-roll audio to capture the start of the word
            if self._preroll_buffer:
                for chunk in self._preroll_buffer:
                    self._audio_buffer.extend(chunk)
                logger.debug(f"🔄 Prepended {len(self._preroll_buffer)} chunks of pre-roll audio")
            
            self._is_speaking = True
            logger.info("🎙️ Listening...")
            
        elif isinstance(frame, UserStoppedSpeakingFrame):
            # User stopped speaking - transcribe accumulated audio
            self._is_speaking = False
            if len(self._audio_buffer) > 0:
                await self._transcribe_buffer(direction)
            
        elif isinstance(frame, AudioRawFrame):
            # Always update pre-roll buffer
            self._preroll_buffer.append(frame.audio)
            
            # Accumulate audio while user is speaking
            if self._is_speaking:
                self._audio_buffer.extend(frame.audio)
            # Pass audio through for other processors
            await self.push_frame(frame, direction)
            
        else:
            # Pass other frames through
            await self.push_frame(frame, direction)

    async def _transcribe_buffer(self, direction: FrameDirection):
        """Transcribe the accumulated audio buffer."""
        audio_bytes = bytes(self._audio_buffer)
        self._audio_buffer.clear()
        
        if len(audio_bytes) < 3200:  # Less than 0.1s of audio - skip
            return
        
        # Calculate audio duration for logging
        audio_duration = len(audio_bytes) / (self._sample_rate * 2)  # 16-bit = 2 bytes per sample
        logger.info(f"🎤 Processing {audio_duration:.1f}s of speech...")

        try:
            # Convert bytes to float32 numpy array normalized to [-1, 1]
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

            # Use Metal GPU for faster transcription (smaller model should avoid crash)
            # Transcribe
            # Transcribe
            from services.metrics_service import MetricsService
            MetricsService.get_instance().log_metric("stt_start")
            
            async with metal_lock:
                result = await asyncio.to_thread(
                    mlx_whisper.transcribe,
                    audio_np,
                    path_or_hf_repo=self._model
                )
            
            MetricsService.get_instance().log_metric("stt_end")
            
            text = result.get("text", "").strip()
            if text:
                logger.info(f"📝 You said: \"{text}\"")
                await self.push_frame(TextFrame(text), direction)
                
        except Exception as e:
            logger.error(f"❌ STT Error: {e}")
            await self.push_frame(ErrorFrame(f"STT Error: {e}"), direction)
