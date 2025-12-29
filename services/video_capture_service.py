import asyncio
import cv2
import time
from typing import Optional
from dataclasses import dataclass

from pipecat.services.ai_service import AIService
from pipecat.frames.frames import Frame
from pipecat.processors.frame_processor import FrameDirection
from loguru import logger
from PIL import Image

@dataclass
class ImageFrame(Frame):
    image: Image.Image
    size: tuple
    
    def __str__(self):
        return f"ImageFrame(size={self.size})"

class VideoCaptureService(AIService):
    """
    Captures video frames from the webcam and pushes them to the pipeline as ImageFrames.
    This works as a 'source' that periodically emits frames.
    """

    def __init__(self, device_index: int = 0, capture_interval: float = 2.0, **kwargs):
        super().__init__(**kwargs)
        self._device_index = device_index
        self._capture_interval = capture_interval
        self._running = False
        self._last_capture_time = 0
        self._camera = None

    async def start(self, frame_processor=None):
        # We start capturing when the pipeline starts
        self._running = True
        self._camera = cv2.VideoCapture(self._device_index)
        
        if not self._camera.isOpened():
             logger.error(f"❌ Could not open video device {self._device_index}")
             self._running = False
             return

        logger.info(f"📹 VideoCaptureService started on device {self._device_index}")
        asyncio.create_task(self._capture_loop())

    async def stop(self, frame_processor=None):
        self._running = False
        if self._camera:
            self._camera.release()
        logger.info("📹 VideoCaptureService stopped")

    async def _capture_loop(self):
        while self._running:
            current_time = time.time()
            if current_time - self._last_capture_time >= self._capture_interval:
                ret, frame = self._camera.read()
                if ret:
                    # Convert BGR (OpenCV) to RGB (Pipecat/PIL)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Convert to PIL Image
                    image = Image.fromarray(rgb_frame)
                    
                    # Resize for efficiency (SmolVLM doesn't need 4K)
                    # Keeping it reasonable, e.g., max 512px side
                    image.thumbnail((512, 512))
                    
                    self._last_capture_time = current_time
                    
                    # Push ImageFrame
                    # logger.debug("📸 Captured frame")
                    await self.push_frame(ImageFrame(image=image, size=image.size), FrameDirection.DOWNSTREAM)
                else:
                    logger.warning("⚠️ Failed to grab frame")
            
            await asyncio.sleep(0.1) # Check frequently but capture based on interval

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
