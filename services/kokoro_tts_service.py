import asyncio
import os
import uuid
import aiohttp
import numpy as np
import soundfile as sf
from scipy.signal import resample
from typing import AsyncGenerator

from pipecat.frames.frames import (
    AudioRawFrame, 
    ErrorFrame, 
    Frame, 
    LLMFullResponseEndFrame, 
    LLMFullResponseStartFrame,
    TextFrame,
    StartFrame,
    EndFrame
)
from pipecat.services.ai_service import AIService
from pipecat.processors.frame_processor import FrameDirection
import re

try:
    from kokoro_onnx import Kokoro
except ImportError:
    Kokoro = None

class KokoroTTSService(AIService):
    def __init__(self, model_path: str = "kokoro-v0_19.onnx", voices_path: str = "voices.bin", voice: str = "af_sarah", **kwargs):
        super().__init__(**kwargs)
        self._model_path = model_path
        self._voices_path = voices_path
        self._voice = voice
        self._kokoro = None
        self._buffer = ""
        # Force started to avoid errors in some versions
        self._FrameProcessor__started = True
        
        # Punctuation to split sentences
        self._split_pattern = re.compile(r'(?<=[.!?])\s+')

    async def _ensure_models(self):
        if not os.path.exists(self._model_path) or not os.path.exists(self._voices_path):
            print("Downloading Kokoro models...")
            async with aiohttp.ClientSession() as session:
                if not os.path.exists(self._model_path):
                    url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx"
                    async with session.get(url) as resp:
                        if resp.status == 200:
                            with open(self._model_path, "wb") as f:
                                f.write(await resp.read())
                if not os.path.exists(self._voices_path):
                    url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.bin"
                    async with session.get(url) as resp:
                        if resp.status == 200:
                            with open(self._voices_path, "wb") as f:
                                f.write(await resp.read())
            print("Download complete.")

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._ensure_models()
        if Kokoro:
            print(f"Initializing Kokoro TTS with {self._model_path}")
            # Try CoreML first for better Mac stability, fallback to Default (Metal)
            try:
                self._kokoro = Kokoro(
                    self._model_path, 
                    self._voices_path, 
                    provider="CoreMLExecutionProvider"
                )
                print("✅ Kokoro using CoreML")
            except Exception as e:
                print(f"⚠️ CoreML induction failed, using default: {e}")
                self._kokoro = Kokoro(self._model_path, self._voices_path)
        else:
            print("Error: kokoro-onnx not installed")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TextFrame):
            # Pass thought marks/debug if needed, but for now just log
            # print(f"🔊 TTS received: \"{frame.text}\"")
            self._buffer += frame.text
            sentences = re.split(self._split_pattern, self._buffer)
            if len(sentences) > 1:
                to_process = sentences[:-1]
                self._buffer = sentences[-1]
                for sentence in to_process:
                    if sentence.strip():
                        await self._synthesize_and_push(sentence, direction)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._buffer.strip():
                await self._synthesize_and_push(self._buffer, direction)
            self._buffer = ""
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _synthesize_and_push(self, text: str, direction: FrameDirection):
        if not self._kokoro:
            return

        try:
            print(f"Synthesizing: \"{text}\"")
            
            # Profile TTS
            from services.metrics_service import MetricsService
            metrics = MetricsService.get_instance()
            metrics.log_metric_once("tts_start")
            
            # Use asyncio.to_thread for blocking call
            audio, sample_rate = await asyncio.to_thread(
                self._kokoro.create,
                text,
                voice=self._voice,
                speed=1.0,
                lang="en-us"
            )
            
            target_sample_rate = 48000
            
            # Resample using numpy.interp (faster than scipy.signal.resample)
            if sample_rate != target_sample_rate:
                duration = len(audio) / sample_rate
                num_samples = int(duration * target_sample_rate)
                original_indices = np.linspace(0, duration, len(audio))
                new_indices = np.linspace(0, duration, num_samples)
                audio = np.interp(new_indices, original_indices, audio)
                sample_rate = target_sample_rate
            
            # Normalize and convert to int16
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val
            
            audio_int16 = (audio * 32767).astype(np.int16)
            audio_bytes = audio_int16.tobytes()

            # Chunk into 20ms frames
            # 20ms at 48kHz = 960 samples = 1920 bytes
            chunk_size_samples = int(target_sample_rate * 0.02)
            chunk_size_bytes = chunk_size_samples * 2
            
            print(f"🔊 Streaming {len(audio_int16)} samples in {chunk_size_samples} sample chunks...")
            
            for i in range(0, len(audio_bytes), chunk_size_bytes):
                # Log first audio ready
                if i == 0:
                    metrics.log_metric_once("tts_first_audio")

                chunk = audio_bytes[i:i + chunk_size_bytes]
                if not chunk: break
                
                frame = AudioRawFrame(
                    audio=chunk, 
                    sample_rate=target_sample_rate, 
                    num_channels=1
                )
                
                # Metadata required by some observers/transports
                frame.id = str(uuid.uuid4())
                frame.pts = None
                frame.transport_destination = None
                frame.audio_source = "tts"
                
                await self.push_frame(frame, direction)
                # Small sleep to yield to the loop for real-time behavior
                await asyncio.sleep(0)
            
        except Exception as e:
            print(f"TTS Error: {e}")
            await self.push_frame(ErrorFrame(f"TTS Error: {e}"), direction)
