
import asyncio
import numpy as np
from services.aec_service import AECService
from pipecat.frames.frames import AudioRawFrame

async def test_aec():
    print("🚀 Starting AEC Verification Test...")
    
    # Initialize AEC at 48kHz
    aec = AECService(sample_rate=48000)
    
    # Generate some dummy audio: 
    # Render audio: A simple 440Hz sine wave (simulating bot speaking)
    # Mic audio: The same 440Hz sine wave (echo) + some 880Hz sine wave (user speaking)
    
    duration = 1.0 # 1 second
    sample_rate = 48000
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # assistant_voice = sine at 440Hz
    assistant_voice = (np.sin(2 * np.pi * 440 * t) * 0.5 * 32767).astype(np.int16)
    
    # user_voice = sine at 880Hz
    user_voice = (np.sin(2 * np.pi * 880 * t) * 0.3 * 32767).astype(np.int16)
    
    # mic_input = assistant_voice (echo) + user_voice
    mic_input = assistant_voice + user_voice
    
    # Process in 10ms chunks (480 samples)
    chunk_size = 480
    
    print(f"Processing {len(assistant_voice)//chunk_size} chunks...")
    
    captured_output = []
    
    for i in range(0, len(assistant_voice), chunk_size):
        render_chunk = assistant_voice[i:i+chunk_size]
        mic_chunk = mic_input[i:i+chunk_size]
        
        if len(render_chunk) < chunk_size: break
        
        # 1. Register render audio
        aec.register_output_audio(render_chunk.tobytes(), sample_rate)
        
        # 2. Process mic audio
        # AEC expects a frame
        frame = AudioRawFrame(audio=mic_chunk.tobytes(), sample_rate=sample_rate, num_channels=1)
        
        # Mock push_frame to capture output
        async def mock_push_frame(f, direction):
            if isinstance(f, AudioRawFrame):
                captured_output.extend(np.frombuffer(f.audio, dtype=np.int16))
        
        aec.push_frame = mock_push_frame
        await aec.process_frame(frame, None)
        
    print("✅ AEC Processing complete.")
    
    if captured_output:
        # Check energy levels
        # Original mic energy vs output energy
        mic_energy = np.mean(np.abs(mic_input.astype(np.float32)))
        out_energy = np.mean(np.abs(np.array(captured_output).astype(np.float32)))
        
        print(f"Initial Mic Energy: {mic_energy:.2f}")
        print(f"AEC Output Energy: {out_energy:.2f}")
        
        if out_energy < mic_energy:
            print("✨ Success: Energy reduced (Echo likely suppressed)")
        else:
            print("⚠️ Warning: Energy not reduced. AEC might need more time to converge or parameters might be off.")
    else:
        print("❌ Error: No output captured.")

if __name__ == "__main__":
    asyncio.run(test_aec())
