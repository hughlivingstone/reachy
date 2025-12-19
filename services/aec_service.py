"""
Echo Prevention & Noise Suppression Service using WebRTC audio processing.

Uses webrtc-noise-gain for:
- Noise suppression (removes background noise)
- VAD (voice activity detection)

Plus timing-based echo rejection:
- If speech is detected very close to when bot audio started, it's likely echo
- Real user interrupts will have a delay
"""

import time
import numpy as np
from webrtc_noise_gain import AudioProcessor
from pipecat.frames.frames import AudioRawFrame, Frame, StartFrame, EndFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection


class AECService(FrameProcessor):
    """
    Audio processing service with noise suppression and echo rejection.
    
    Uses WebRTC noise suppression and timing-based echo detection
    to filter out bot's own audio from the mic input.
    """
    
    def __init__(self, sample_rate: int = 16000, **kwargs):
        super().__init__(**kwargs)
        self._sample_rate = sample_rate
        
        # WebRTC audio processor for noise suppression
        # arg0: auto_gain_dbfs - 0 = disable, 1-31 = enable with target dB
        # arg1: noise_suppression_level - 0 = disable, 1-4 = enable (4 = max)
        self._audio_processor = AudioProcessor(0, 3)  # No AGC, high noise suppression
        
        # Timing for echo detection
        self._bot_audio_start_time = 0
        self._bot_audio_end_time = 0
        self._is_likely_echo = False
        
        # Force started
        self._FrameProcessor__started = True
        
        print("✅ AECService initialized with WebRTC noise suppression")
    
    def _get_bot_speaking_info(self):
        """Get timing info about bot speaking for echo detection."""
        try:
            from services.pyaudio_output_service import PyAudioOutputService
            output_service = PyAudioOutputService.get_instance()
            if output_service:
                return output_service.is_speaking, output_service._last_audio_time
        except Exception:
            pass
        return False, 0
    
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        
        if isinstance(frame, UserStartedSpeakingFrame):
            # Check if this is likely echo
            is_speaking, last_audio_time = self._get_bot_speaking_info()
            time_since_bot_audio = time.time() - last_audio_time if last_audio_time > 0 else float('inf')
            
            # If bot is speaking or just stopped (within 0.3s), this is likely echo
            if is_speaking or time_since_bot_audio < 0.3:
                self._is_likely_echo = True
                print(f"🔇 Echo detected (bot speaking: {is_speaking}, time since: {time_since_bot_audio:.2f}s)")
                return  # Don't pass this frame
            else:
                self._is_likely_echo = False
        
        elif isinstance(frame, UserStoppedSpeakingFrame):
            if self._is_likely_echo:
                print("🔇 Echo segment ended")
                self._is_likely_echo = False
                return  # Don't pass this frame
        
        elif isinstance(frame, AudioRawFrame):
            # Process mic audio (16kHz) with noise suppression
            if frame.sample_rate == self._sample_rate:
                # Skip audio during echo
                if self._is_likely_echo:
                    return  # Don't pass this frame
                
                try:
                    audio_bytes = bytes(frame.audio)
                    processed_chunks = []
                    
                    # Process in 10ms chunks (160 samples = 320 bytes at 16kHz)
                    chunk_size = 320
                    for i in range(0, len(audio_bytes), chunk_size):
                        chunk = audio_bytes[i:i + chunk_size]
                        if len(chunk) == chunk_size:
                            result = self._audio_processor.Process10ms(chunk)
                            processed_chunks.append(result.audio)
                        else:
                            processed_chunks.append(chunk)
                    
                    # Create new frame with processed audio
                    clean_audio = b''.join(processed_chunks)
                    frame = AudioRawFrame(
                        audio=clean_audio,
                        sample_rate=frame.sample_rate,
                        num_channels=frame.num_channels
                    )
                except Exception as e:
                    print(f"⚠️ Audio processing error: {e}")
        
        # Push frame onward
        await self.push_frame(frame, direction)
