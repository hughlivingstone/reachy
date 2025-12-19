
import mlx.core as mx
import onnxruntime as ort
import asyncio
from kokoro_onnx import Kokoro
import numpy as np

print(f"MLX Version: {mx.__version__}")
print(f"ORT Version: {ort.__version__}")

# Simulate load order in bot.py (Silero/Pipecat imports ORT first usually)
sess_options = ort.SessionOptions()
print("ORT Session Options created")

import mlx_whisper
from mlx_lm import load

print("Loading Whisper...")
# Just dry run or minimal load? mlx_whisper loads on demand mostly unless we call explicit load
# But let's transcribe something small
dummy_audio = np.zeros(16000, dtype=np.float32)
mlx_whisper.transcribe(dummy_audio, path_or_hf_repo="mlx-community/whisper-large-v3-turbo")
print("Whisper Loaded/Ran")

print("Loading LLM...")
load("mlx-community/Llama-3.2-3B-Instruct-4bit")
print("LLM Loaded")

# Init Kokoro
async def test():
    print("Init Kokoro...")
    k = Kokoro("kokoro-v0_19.onnx", "voices.bin")
    print("Kokoro Init Done")
    
    print("Synthesizing...")
    audio, sr = await asyncio.to_thread(
        k.create,
        "Hello test",
        voice="af_sarah", 
        speed=1.0, 
        lang="en-us"
    )
    print("Synthesis Done")

asyncio.run(test())
