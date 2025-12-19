import asyncio
import numpy as np
import soundfile as sf
from services.kokoro_tts_service import KokoroTTSService
from pipecat.frames.frames import StartFrame

async def run_test():
    # MacBook Pro Speakers prefer 48kHz
    SAMPLE_RATE = 48000
    print("Initializing TTS Service...")
    tts_service = KokoroTTSService()
    
    # Initialize models
    await tts_service._ensure_models()
    
    # Simulate start() to initialize Kokoro
    print("Calling tts_service.start()...")
    await tts_service.start(StartFrame())
    
    print("Synthesizing 'Hello World'...")
    # Directly call the synthesis method
    # Since _synthesize_and_push pushes to a pipeline, we'll monkey-patch it
    # or just use the internal kokoro instance.
    
    text = "Hello world, this is a direct test of the Kokoro synthesis."
    
    if tts_service._kokoro:
        print(f"DEBUG: Using kokoro.create directly...")
        audio, sample_rate = await asyncio.to_thread(
            tts_service._kokoro.create,
            text,
            voice=tts_service._voice,
            speed=1.0,
            lang="en-us"
        )
        
        # Resample to matches bot.py / hardware
        num_samples = int(len(audio) * SAMPLE_RATE / sample_rate)
        from scipy.signal import resample
        resampled_audio = resample(audio, num_samples)
        
        # Normalize
        max_val = np.max(np.abs(resampled_audio))
        if max_val > 0:
            resampled_audio = resampled_audio / max_val
            
        output_file = "test_output.wav"
        sf.write(output_file, resampled_audio, SAMPLE_RATE)
        print(f"✅ Success! Audio saved to {output_file} at {SAMPLE_RATE}Hz")
    else:
        print("❌ Error: Kokoro instance not initialized.")

if __name__ == "__main__":
    asyncio.run(run_test())
