import asyncio
from typing import Optional

from pipecat.frames.frames import (
    AudioRawFrame, 
    Frame, 
    UserStartedSpeakingFrame, 
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame
)
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADState
from loguru import logger

class VADService(FrameProcessor):
    """
    A standalone VAD service that wraps a VADAnalyzer.
    Features:
    - Runs after echo cancellation (AEC).
    - Hysteresis: Debounces 'stop speaking' events to handle small pauses.
    """
    
    def __init__(self, analyzer: VADAnalyzer, sample_rate: int = 16000, stop_debounce_ms: int = 500, start_debounce_ms: int = 200, **kwargs):
        super().__init__(**kwargs)
        self._analyzer = analyzer
        self._sample_rate = sample_rate
        self._state = VADState.QUIET
        
        # Hysteresis / Debounce settings
        self._stop_debounce_ms = stop_debounce_ms
        self._start_debounce_ms = start_debounce_ms
        
        self._silence_frames_count = 0
        self._start_frames_count = 0
        
        self._frames_per_stop_debounce = int(self._stop_debounce_ms / 20)
        self._frames_per_start_debounce = int(self._start_debounce_ms / 20)
        
        # Initialize analyzer with sample rate
        self._analyzer.set_sample_rate(sample_rate)
        
        # Force started
        self._FrameProcessor__started = True
        
        logger.info(f"✅ VADService initialized (Stop: {stop_debounce_ms}ms, Start Guard: {start_debounce_ms}ms)")

    def _is_bot_speaking(self):
        """Check if the bot is currently playing audio."""
        try:
            from services.pyaudio_output_service import PyAudioOutputService
            output_service = PyAudioOutputService.get_instance()
            if output_service:
                return output_service.is_speaking
        except Exception:
            pass
        return False

    async def _handle_state_change(self, new_state: VADState, direction: FrameDirection):
        if new_state == VADState.SPEAKING:
            logger.info("🎤 User started speaking (detected by standalone VAD)")
            await self.push_frame(VADUserStartedSpeakingFrame(), direction)
            await self.push_frame(UserStartedSpeakingFrame(), direction)
        elif new_state == VADState.QUIET:
            logger.info("🎤 User stopped speaking (detected by standalone VAD)")
            # Start profiling interaction
            try:
                from services.metrics_service import MetricsService
                MetricsService.get_instance().start_interaction()
            except Exception as e:
                logger.error(f"Failed to start metrics: {e}")

            await self.push_frame(VADUserStoppedSpeakingFrame(), direction)
            await self.push_frame(UserStoppedSpeakingFrame(), direction)
        self._state = new_state

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        
        if isinstance(frame, AudioRawFrame):
            # Run analyzer on the audio chunk
            raw_state = await self._analyzer.analyze_audio(frame.audio)
            
            if self._state == VADState.QUIET:
                if raw_state == VADState.SPEAKING:
                    # Adaptive Start Threshold
                    is_bot_speaking = self._is_bot_speaking()
                    
                    if is_bot_speaking:
                        # If bot is talking, require longer confirmation to filter echo spikes
                        self._start_frames_count += 1
                        if self._start_frames_count >= self._frames_per_start_debounce:
                            await self._handle_state_change(VADState.SPEAKING, direction)
                            self._start_frames_count = 0
                    else:
                        # If bot is silent, trigger immediately for low latency
                        await self._handle_state_change(VADState.SPEAKING, direction)
                        self._start_frames_count = 0
                else:
                    self._start_frames_count = 0
            else:
                # We are currently in SPEAKING state
                if raw_state == VADState.QUIET:
                    self._silence_frames_count += 1
                    if self._silence_frames_count >= self._frames_per_stop_debounce:
                        # Finally transition to quiet
                        await self._handle_state_change(VADState.QUIET, direction)
                        self._silence_frames_count = 0
                else:
                    # Reset silence counter if we hear voice again
                    self._silence_frames_count = 0
        
        await self.push_frame(frame, direction)
