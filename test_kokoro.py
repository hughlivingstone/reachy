
import asyncio
import os
import sys

# Try to import kokoro
try:
    from kokoro_onnx import Kokoro
except ImportError:
    print("Kokoro module not found")
    sys.exit(1)

async def test():
    print("Testing Kokoro init...")
    # Ensure files exist (assuming they were downloaded by bot.py or manually)
    if not os.path.exists("kokoro-v0_19.onnx"):
        print("Model file not found. Please run bot.py first to download or download manually.")
        return

    kokoro = Kokoro("kokoro-v0_19.onnx", "voices.bin")
    print("Kokoro initialized.")
    
    print("Testing synthesis...")
    audio, sample_rate = await asyncio.to_thread(
        kokoro.create,
        "Hello world. This is a test.",
        voice="af_sarah",
        speed=1.0,
        lang="en-us"
    )
    print(f"Synthesis complete. Sample rate: {sample_rate}, Audio shape: {audio.shape}")

if __name__ == "__main__":
    asyncio.run(test())
