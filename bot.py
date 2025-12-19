import asyncio
import sys
import signal
import mlx.core as mx

from services.webrtc_vad_analyzer import WebRTCVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.services.ai_service import AIService
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.frames.frames import (
    EndFrame,
    TextFrame,
    UserStoppedSpeakingFrame,
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
    AudioRawFrame,
    StartFrame
)
from services.mlx_whisper_service import MLXWhisperService
from services.mlx_llm_service import MLXLLMService
from services.kokoro_tts_service import KokoroTTSService
from services.pyaudio_output_service import PyAudioOutputService
from services.aec_service import AECService

async def main():
    # MacBook Pro Speakers prefer 48kHz
    SAMPLE_RATE = 48000 
    
    print("Initializing Services...")
    aec_service = AECService(sample_rate=16000, frame_size=160)  # Echo cancellation
    stt_service = MLXWhisperService()
    llm_service = MLXLLMService()
    tts_service = KokoroTTSService() 
    
    # Custom output service to fix silence on Mac
    output_service = PyAudioOutputService(
        sample_rate=SAMPLE_RATE,
        channels=1,
        device_index=2 # MacBook Pro Speakers
    )
    
    print("Initializing Transport...")
    transport = LocalAudioTransport(
        params=LocalAudioTransportParams(
            audio_out_sample_rate=SAMPLE_RATE, 
            audio_in_sample_rate=16000,
            audio_out_enabled=False, # Disable default output to avoid hardware conflict
            audio_in_enabled=True,
            vad_enabled=True,
            vad_audio_passthrough=True,
            vad_analyzer=WebRTCVADAnalyzer(mode=1, params=VADParams(min_volume=0.01))
        )
    )

    input_device = transport.input()

    # Pipeline with AEC for echo cancellation
    pipeline = Pipeline([
        input_device,              # Mic Input
        aec_service,               # Echo Cancellation (removes speaker audio from mic)
        stt_service,               # STT
        llm_service,               # LLM
        tts_service,               # TTS
        output_service,            # Speaker Output (feeds audio back to AEC)
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,  # User can interrupt the bot while it's speaking
        ),
    )

    runner = PipelineRunner()

    print("Starting Voice Bot... Press Ctrl+C to exit.")
    
    # Set up signal handler for graceful shutdown
    loop = asyncio.get_event_loop()
    
    def signal_handler():
        print("\n🛑 Shutting down...")
        asyncio.create_task(task.queue_frame(EndFrame()))
    
    try:
        loop.add_signal_handler(signal.SIGINT, signal_handler)
    except NotImplementedError:
        pass
    
    print("Bot started! Listening... (Say something)")
    
    try:
        await runner.run(task)
    except KeyboardInterrupt:
        print("\n🛑 Interrupted, shutting down...")
    finally:
        print("Cleanup complete.")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        sys.exit(0)
