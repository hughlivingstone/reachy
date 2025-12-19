from pipecat.frames.frames import Frame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection

class PipelineDebugService(FrameProcessor):
    def __init__(self, name: str, **kwargs):
        super().__init__(**kwargs)
        self._name = name
        # Force started
        self._FrameProcessor__started = True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        print(f"🔍 [DEBUG:{self._name}] Received {type(frame).__name__} (Direction: {direction})")
        await self.push_frame(frame, direction)
