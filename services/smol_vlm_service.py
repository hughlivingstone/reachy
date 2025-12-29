
import asyncio
import json
import re
from typing import List, Optional
from loguru import logger
from PIL import Image

from pipecat.services.ai_service import AIService
from pipecat.frames.frames import (
    Frame, 
    TextFrame, 
    LLMFullResponseStartFrame, 
    LLMFullResponseEndFrame, 
    ErrorFrame,
    LLMSetToolsFrame
)
from pipecat.processors.frame_processor import FrameDirection

# Import the custom ImageFrame from video_capture_service (or define it here too/shared)
# To avoid circular imports if we separate them, good practice is a separate definitions file.
# For now, to keep it simple, checking if I can import it or just check instance attributes.
# Better yet, let's treat it dynamically or redefine/import if possible.
# But for cleaner code, I should probably put ImageFrame in a shared place or just import it from one to the other.
# importing from video_capture_service might be okay if it's not circular. Video service doesn't import smol.

from services.video_capture_service import ImageFrame

# MLX VLM Imports
from mlx_vlm import load, generate
from mlx_vlm.utils import load_config
import mlx.core as mx

class SmolVLMService(AIService):
    """
    A Service that uses SmolVLM to process Images and Text.
    It keeps track of the *latest* seen image.
    When a TextFrame comes in, we add it to context.
    When generation is triggered, we use the latest image + text conversation.
    """

    def __init__(self, model_path: str = "mlx-community/SmolVLM-Instruct-bf16", **kwargs):
        super().__init__(**kwargs)
        self._model_path = model_path
        logger.info(f"📥 Loading SmolVLM: {self._model_path}")
        
        # Load Model & Processor
        self._model, self._processor = load(self._model_path)
        self._config = load_config(self._model_path)
        
        logger.info("✅ SmolVLM Loaded.")
        
        self._latest_image: Optional[Image.Image] = None
        self._context = [] # List of {"role": "...", "content": "..."}
        
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, ImageFrame):
            # Update the latest image seen
            # We only store one image for 'now' context to keep it simple and 'smol'
            self._latest_image = frame.image
            # logger.debug("🖼️ SmolVLM received new image frame")
        
        elif isinstance(frame, TextFrame):
            logger.info(f"🤖 SmolVLM received text: \"{frame.text}\"")
            
            # Simple prompt construction
            # If we have an image, we can treat this as a VQA or Captioning request
            
            user_text = frame.text
            
            # Add to context
            # Note: SmolVLM chat templates might vary, checking basic structure
            # Ideally we want: User: <image>\n<text>
            
            await self.push_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
            
            try:
                # Prepare inputs
                # We construct a prompt. 
                # Multi-turn with images in mlx-vlm needs checking, but for now strict "One Image Context"
                
                if self._latest_image:
                     prompt = f"User: <image>\n{user_text}\nAssistant:"
                     images = [self._latest_image]
                else:
                     # Text only fallback? Or just complain? behavior depends on SmolVLM text-only capabilities.
                     # It's a VLM, but usually can do text. Let's try.
                     prompt = f"User: {user_text}\nAssistant:"
                     images = None
                
                # We need to run generation in a thread or separate process ideally to not block async loop?
                # MLX is fast but synchronous Python API. 
                # Let's wrap in to_thread.
                
                response_text = await asyncio.to_thread(
                    self._generate_response, 
                    prompt, 
                    images
                )
                
                logger.info(f"💬 SmolVLM Output: {response_text}")
                await self.push_frame(TextFrame(response_text), FrameDirection.DOWNSTREAM)
                await self.push_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)

            except Exception as e:
                logger.error(f"❌ SmolVLM Error: {e}")
                await self.push_frame(ErrorFrame(str(e)), FrameDirection.DOWNSTREAM)
    
    def _generate_response(self, prompt, images):
        # Synchronous MLX generation
        # generate() in mlx_vlm handles image processing if provided
        
        # NOTE: mlx_vlm.generate takes 'image' (single) or list? 
        # Looking at docs/examples, usually it handles processing.
        # But `generate` interface is: model, processor, prompt, image, verbose...
        
        # If images is a list, maybe we take the first one or pass as is?
        # Standard generate usually takes one image or a list depending on implementation.
        # We will assume single image for 'Smol' usage 
        
        img_input = images[0] if images and isinstance(images, list) else images
        
        output = generate(
            self._model, 
            self._processor, 
            prompt, 
            img_input, 
            verbose=False,
            max_tokens=100, # Keeping it short for voice
            temp=0.1
        )
        return output
