import asyncio
import wave
import sys
import uuid
import numpy as np
from services.pyaudio_output_service import PyAudioOutputService
from pipecat.frames.frames import AudioRawFrame, StartFrame, EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask

async def main():
    # Matches what works on this hardware
    SAMPLE_RATE = 48000
    CHANNELS = 1
    
    print("Initializing Custom PyAudio Output Service...")
    output_service = PyAudioOutputService(
        sample_rate=SAMPLE_RATE,
        channels=CHANNELS,
        device_index=2 # MacBook Pro Speakers
    )

    pipeline = Pipeline([
        output_service
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=False,
        ),
    )

    runner = PipelineRunner()

    async def play_wav():
        try:
            # Wait for runner to be ready
            await asyncio.sleep(1)
            print("📤 Pushing StartFrame...")
            await task.queue_frame(StartFrame())
            
            print("📖 Reading test_output.wav...")
            with wave.open("test_output.wav", "rb") as wf:
                # Read in chunks of 20ms
                chunk_size = int(SAMPLE_RATE * 0.02)
                data = wf.readframes(chunk_size)
                
                print("🔊 Pushing audio frames to custom service...")
                while data:
                    frame = AudioRawFrame(data, SAMPLE_RATE, CHANNELS)
                    # Even for our custom service, it's good practice to keep these
                    frame.id = str(uuid.uuid4())
                    frame.pts = None
                    frame.transport_destination = None
                    
                    await task.queue_frame(frame)
                    data = wf.readframes(chunk_size)
                    # Throttle for real-time play
                    await asyncio.sleep(0.01)
            
            print("✅ Finished pushing audio.")
            await asyncio.sleep(1)
            await task.queue_frame(EndFrame())
        except Exception as e:
            print(f"❌ Error in playback: {e}")

    print("Starting Pipeline Test with PyAudioOutputService...")
    await asyncio.gather(
        runner.run(task),
        play_wav()
    )

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        sys.exit(0)
