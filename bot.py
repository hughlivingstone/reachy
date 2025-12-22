import asyncio
import sys
import signal

from services.webrtc_vad_analyzer import WebRTCVADAnalyzer
from services.vad_service import VADService
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.frames.frames import (
    EndFrame,
    LLMSetToolsFrame
)
from services.mlx_whisper_service import MLXWhisperService
from services.mlx_llm_service import MLXLLMService
from services.kokoro_tts_service import KokoroTTSService
from services.pyaudio_output_service import PyAudioOutputService
from services.aec_service import AECService

# Tool definitions
async def get_weather(function_name, tool_call_id, args, llm_service, context):
    location = args.get("location", "Unknown")
    print(f"🌡️ Tool execution: get_weather for {location}")
    return f"The weather in {location} is sunny and 72 degrees."

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA"
                    }
                },
                "required": ["location"]
            }
        }
    }
]

async def main():
    # MacBook Pro Speakers prefer 48kHz
    SAMPLE_RATE = 48000 
    
    print("Initializing Services...")
    # AEC Service now implements "Hard Mute"
    aec_service = AECService()  
    
    stt_service = MLXWhisperService()
    llm_service = MLXLLMService()
    
    # Register tools
    llm_service.register_function("get_weather", get_weather)
    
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
            vad_enabled=False,      # Disable VAD here, we move it after AEC/Mute
            vad_audio_passthrough=True
        )
    )
    
    # VAD Analyzer (after AEC)
    vad_analyzer = WebRTCVADAnalyzer(mode=3, params=VADParams(min_volume=0.1))
    # VAD Service handles detection
    vad_service = VADService(analyzer=vad_analyzer)

    input_device = transport.input()

    # Pipeline: Input -> Hard Mute -> VAD -> STT -> LLM -> TTS -> Output
    pipeline = Pipeline([
        input_device,              # Mic Input
        aec_service,               # "Hard Mute" (Drops frames if bot speaking)
        vad_service,               # VAD
        stt_service,               # STT
        llm_service,               # LLM
        tts_service,               # TTS
        output_service,            # Speaker Output
    ])

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True, 
        ),
    )

    runner = PipelineRunner()

    print("Starting Voice Bot... Press Ctrl+C to exit.")
    
    # Set up signal handler
    loop = asyncio.get_event_loop()
    def signal_handler():
        print("\n🛑 Shutting down...")
        asyncio.create_task(task.queue_frame(EndFrame()))
    
    try:
        loop.add_signal_handler(signal.SIGINT, signal_handler)
    except NotImplementedError:
        pass
        
    # Push tools to the LLM
    await task.queue_frame(LLMSetToolsFrame(tools=tools))
    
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
