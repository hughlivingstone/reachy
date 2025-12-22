"""
Simple Muting Service.
Drops microphone frames if the bot is currently speaking.
"""

from pipecat.frames.frames import AudioRawFrame, Frame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from loguru import logger

class AECService(FrameProcessor):
    """
    "Hard Mute" Echo Prevention.
    
    Instead of complex signal processing, we simply mute the microphone
    input entirely whenever the bot is outputting audio.
    """
    
    _instance = None

    @classmethod
    def get_instance(cls):
        return cls._instance

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        AECService._instance = self
        self._FrameProcessor__started = True
        logger.info("✅ AECService initialized (Hard Mute Mode)")
    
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

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        
        if isinstance(frame, AudioRawFrame):
            # Check if bot is speaking
            if self._is_bot_speaking():
                # Replace with silence (zeros) to keep pipeline alive but kill echo
                silence = bytes(len(frame.audio))
                frame = AudioRawFrame(audio=silence, sample_rate=frame.sample_rate, num_channels=frame.num_channels)
                # print("🔇 Muting mic (Bot speaking) - Sending Silence") 
                
        # Push frame onward (original or silence)
        await self.push_frame(frame, direction)
