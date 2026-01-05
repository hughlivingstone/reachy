"""
Simple Muting Service.
Drops microphone frames if the bot is currently speaking.
"""

import uuid

from pipecat.frames.frames import AudioRawFrame, Frame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from loguru import logger
from services.audio_output_registry import get_output_service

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
        output_service = get_output_service()
        return bool(output_service and output_service.is_speaking)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        
        if isinstance(frame, AudioRawFrame):
            # Check if bot is speaking
            if self._is_bot_speaking():
                audio_source = getattr(frame, "audio_source", None)
                frame_id = getattr(frame, "id", None)
                frame_pts = getattr(frame, "pts", None)
                frame_transport_destination = getattr(frame, "transport_destination", None)
                # Replace with silence (zeros) to keep pipeline alive but kill echo
                silence = bytes(len(frame.audio))
                frame = AudioRawFrame(audio=silence, sample_rate=frame.sample_rate, num_channels=frame.num_channels)
                if frame_id is not None:
                    frame.id = frame_id
                else:
                    frame.id = str(uuid.uuid4())
                frame.pts = frame_pts
                frame.transport_destination = frame_transport_destination
                if audio_source is not None:
                    frame.audio_source = audio_source
                # print("🔇 Muting mic (Bot speaking) - Sending Silence") 
                
        # Push frame onward (original or silence)
        await self.push_frame(frame, direction)
