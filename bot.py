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

import aiohttp
from geopy.geocoders import Nominatim
from loguru import logger

# Tool definitions
async def get_weather(function_name, tool_call_id, args, llm_service, context):
    location = args.get("location", "Unknown")
    logger.info(f"🌡️ Tool execution: get_weather for {location}")
    
    try:
        # 1. Geocoding
        # We need to run geopy in a thread because it's synchronous
        geolocator = Nominatim(user_agent="reachy_bot_1.0")
        location_data = await asyncio.to_thread(geolocator.geocode, location)
        
        if not location_data:
            return f"Sorry, I couldn't find the location {location}."
            
        lat = location_data.latitude
        lon = location_data.longitude
        
        # 2. Open-Meteo API Call
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,weather_code,wind_speed_10m"
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                if response.status != 200:
                    return f"Sorry, I couldn't get weather data (API Status: {response.status})."
                
                data = await response.json()
                current = data.get("current", {})
                temp = current.get("temperature_2m", "unknown")
                wind = current.get("wind_speed_10m", "unknown")
                code = current.get("weather_code", 0)
                
                # Simple weather code mapping (WMO code)
                weather_desc = "Clear sky"
                if code in [1, 2, 3]: weather_desc = "Partly cloudy"
                elif code in [45, 48]: weather_desc = "Foggy"
                elif code in [51, 53, 55, 61, 63, 65, 80, 81, 82]: weather_desc = "Rainy"
                elif code in [71, 73, 75, 77, 85, 86]: weather_desc = "Snowy"
                elif code in [95, 96, 99]: weather_desc = "Thunderstorm"
                
                return f"Current weather in {location}: {temp}°C, {weather_desc}, Wind {wind} km/h."
                
    except Exception as e:
        logger.error(f"❌ Weather Tool Error: {e}")
        return f"Error getting weather: {e}"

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
    # Configure Loguru
    logger.remove()
    logger.add(sys.stderr, format="<green>{time:HH:mm:ss.SSS}</green> | <level>{message}</level>")
    
    # MacBook Pro Speakers prefer 48kHz
    SAMPLE_RATE = 48000 
    
    logger.info("Initializing Services...")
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
    
    logger.info("Initializing Transport...")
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

    logger.info("Starting Voice Bot... Press Ctrl+C to exit.")
    
    # Set up signal handler
    loop = asyncio.get_event_loop()
    def signal_handler():
        logger.warning("🛑 Shutting down...")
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
        logger.warning("🛑 Interrupted, shutting down...")
    finally:
        logger.info("Cleanup complete.")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("👋 Goodbye!")
        sys.exit(0)
