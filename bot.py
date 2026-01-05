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
# from services.smol_vlm_service import SmolVLMService
# from services.video_capture_service import VideoCaptureService

import aiohttp
from geopy.geocoders import Nominatim
from loguru import logger
from ddgs import DDGS
import os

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

async def get_web_search(function_name, tool_call_id, args, llm_service, context):
    query = args.get("query", "")
    logger.info(f"🔍 Web Search Tool: '{query}'")
    
    try:
        # Run in thread to avoid blocking
        def perform_search():
            # Hybrid search: Get a mix of general text and news
            # This helps cover both "What is the capital of France?" and "Latest election results"
            results = []
            
            # 1. News Search (Prioritize for recent topics)
            try:
                news_res = list(DDGS().news(query, max_results=3))
                for r in news_res:
                    results.append(f"[NEWS] {r.get('title', '')}\nSnippet: {r.get('body', '') or r.get('url', '')}")
            except Exception as e:
                logger.warning(f"News search failed: {e}")

            # 2. Text Search (General knowledge)
            try:
                # Limit text results if we have news
                limit = 2 if results else 4
                text_res = list(DDGS().text(query, max_results=limit))
                for r in text_res:
                    results.append(f"[WEB] {r.get('title', '')}\nSnippet: {r.get('body', '')}")
            except Exception as e:
                 logger.warning(f"Text search failed: {e}")
                 
            return results

        results = await asyncio.to_thread(perform_search)
        
        if not results:
            return "No results found."
            
        return "\n\n".join(results)
        
    except Exception as e:
        logger.error(f"❌ Web Search Error: {e}")
        return f"Error searching web: {e}"

async def system_control(function_name, tool_call_id, args, llm_service, context):
    action = args.get("action")
    value = args.get("value")
    logger.info(f"⚙️ System Control: {action} -> {value}")
    
    try:
        if action == "set_volume":
            # osascript volume is 0-100
            try:
                vol = int(value)
                if vol < 0: vol = 0
                if vol > 100: vol = 100
            except:
                return "Invalid volume value. Use 0-100."
                
            cmd = f"set volume output volume {vol}"
            process = await asyncio.create_subprocess_shell(f'osascript -e "{cmd}"')
            await process.communicate()
            return f"Volume set to {vol}%"
            
        elif action == "mute":
            # value should be boolean or string "true"/"false"
            is_muted = str(value).lower() in ["true", "on", "yes", "1"]
            mute_state = "true" if is_muted else "false"
            cmd = f"set volume output muted {mute_state}"
            process = await asyncio.create_subprocess_shell(f'osascript -e "{cmd}"')
            await process.communicate()
            return f"System muted: {is_muted}"
            
        return f"Unknown action: {action}"
        
    except Exception as e:
        logger.error(f"❌ System Control Error: {e}")
        return f"Error controlling system: {e}"

async def timer_tool(function_name, tool_call_id, args, llm_service, context):
    try:
        seconds = int(args.get("seconds", 60))
        message = args.get("message", "Timer is up!")
        logger.info(f"⏲️ Setting timer for {seconds}s: {message}")
        
        async def timer_task():
            await asyncio.sleep(seconds)
            logger.info(f"⏰ Timer Fired: {message}")
            try:
                # Use 'say' for system-level notification
                cmd = f'say "{message}"'
                process = await asyncio.create_subprocess_shell(f'osascript -e \'{cmd}\'')
                await process.communicate()
            except Exception as e:
                logger.error(f"Timer notification failed: {e}")

        # Fire and forget
        asyncio.create_task(timer_task())
        return f"Timer set for {seconds} seconds."
    except Exception as e:
        logger.error(f"Timer Error: {e}")
        return f"Error setting timer: {e}"

async def memory_tool(function_name, tool_call_id, args, llm_service, context):
    action = args.get("action")
    content = args.get("content", "")
    
    file_path = "memories.txt"
    
    try:
        if action == "save":
            if not content: return "Content required to save."
            # using standard open for simplicity as text is small
            with open(file_path, "a") as f:
                f.write(f"{content}\n")
            logger.info(f"💾 Memory Saved: {content}")
            return "Memory saved."
            
        elif action == "read":
            if not os.path.exists(file_path):
                return "No memories found."
            with open(file_path, "r") as f:
                memories = f.read()
            return f"Current Memories:\n{memories}"
            
        return f"Unknown action: {action}"
        
    except Exception as e:
        logger.error(f"❌ Memory Tool Error: {e}")
        return f"Error accessing memory: {e}"

async def clipboard_tool(function_name, tool_call_id, args, llm_service, context):
    action = args.get("action")
    content = args.get("content", "")
    
    try:
        if action == "copy":
            if not content: return "Content required to copy."
            process = await asyncio.create_subprocess_shell(
                'pbcopy', 
                stdin=asyncio.subprocess.PIPE
            )
            await process.communicate(content.encode('utf-8'))
            logger.info(f"📋 Copied to Clipboard: {content[:20]}...")
            return "Copied to clipboard."
            
        elif action == "read":
            process = await asyncio.create_subprocess_shell(
                'pbpaste', 
                stdout=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            text = stdout.decode('utf-8').strip()
            if not text: return "Clipboard is empty."
            return f"Clipboard Content:\n{text}"
            
        return f"Unknown action: {action}"
        
    except Exception as e:
        logger.error(f"❌ Clipboard Tool Error: {e}")
        return f"Error accessing clipboard: {e}"

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_web_search",
            "description": "Search the web for real-time information. Use this tool ONLY for questions about current events, news, or specific facts you do not know. Do NOT use for general knowledge or coding questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "system_control",
            "description": "Control system settings like volume. Use 'set_volume' with 0-100, or 'mute' with true/false.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["set_volume", "mute"],
                        "description": "The action to perform"
                    },
                    "value": {
                        "type": "string",
                        "description": "The value for the action (e.g. '50' for volume, 'true' for mute)"
                    }
                },
                "required": ["action", "value"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "timer_tool",
            "description": "Set a timer/alarm that will notify the user after a duration.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {
                        "type": "integer",
                        "description": "Duration in seconds"
                    },
                    "message": {
                        "type": "string",
                        "description": "Message to speak when timer ends"
                    }
                },
                "required": ["seconds"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "clipboard_tool",
            "description": "Read from or write to the system clipboard.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["copy", "read"],
                        "description": "Action to perform"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to copy (required for 'copy')"
                    }
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "memory_tool",
            "description": "Save or read memories/notes to a local file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["save", "read"],
                        "description": "Action to perform"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to save (required for 'save')"
                    }
                },
                "required": ["action"]
            }
        }
    },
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

    logger.info("Initializing Services...")
    # AEC Service now implements "Hard Mute"
    aec_service = AECService()  
    
    stt_service = MLXWhisperService()
    llm_service = MLXLLMService()
    # Replacing Standard LLM with SmolVLM
    # llm_service = SmolVLMService()
    
    # video_service = VideoCaptureService()
    # await video_service.start()
    
    # Register tools
    llm_service.register_function("get_weather", get_weather)
    llm_service.register_function("get_web_search", get_web_search)
    llm_service.register_function("system_control", system_control)
    llm_service.register_function("timer_tool", timer_tool)
    llm_service.register_function("memory_tool", memory_tool)
    llm_service.register_function("clipboard_tool", clipboard_tool)
    
    tts_service = KokoroTTSService() 

    async def run_pipeline(input_device, output_service, vad_sample_rate: int):
        # VAD Analyzer (after AEC)
        vad_analyzer = WebRTCVADAnalyzer(mode=3, params=VADParams(min_volume=0.1))
        # VAD Service handles detection
        vad_service = VADService(analyzer=vad_analyzer, sample_rate=vad_sample_rate)

        # Pipeline: Input -> Hard Mute -> VAD -> STT -> LLM -> TTS -> Output
        pipeline = Pipeline([
            input_device,              # Mic Input
            aec_service,               # "Hard Mute" (Drops frames if bot speaking)
            # video_service,             # Captures frames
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

    audio_backend = os.getenv("AUDIO_BACKEND", "local").lower()
    if audio_backend not in ("local", "reachy", "reachy_mini"):
        logger.warning(f"⚠️ Unknown AUDIO_BACKEND '{audio_backend}', using 'local'")
        audio_backend = "local"
    if audio_backend in ("reachy", "reachy_mini"):
        try:
            from reachy_mini import ReachyMini
        except ImportError as exc:
            logger.error(f"❌ Reachy Mini SDK not installed: {exc}")
            return

        from services.reachy_audio_input_service import ReachyAudioInputService
        from services.reachy_audio_output_service import ReachyAudioOutputService

        connection_mode = os.getenv("REACHY_CONNECTION_MODE", "auto").lower()
        if connection_mode not in ("auto", "localhost_only", "network"):
            logger.warning(f"⚠️ Invalid REACHY_CONNECTION_MODE '{connection_mode}', using 'auto'")
            connection_mode = "auto"
        media_backend = os.getenv("REACHY_MEDIA_BACKEND", "default")
        reachy_log_level = os.getenv("REACHY_LOG_LEVEL", "INFO")
        reachy_output_gain = os.getenv("REACHY_OUTPUT_GAIN", "1.0")
        try:
            reachy_output_gain = float(reachy_output_gain)
        except ValueError:
            logger.warning(f"⚠️ Invalid REACHY_OUTPUT_GAIN '{reachy_output_gain}', using 1.0")
            reachy_output_gain = 1.0
        reachy_output_gain = max(0.0, min(reachy_output_gain, 1.0))

        logger.info("Initializing Reachy audio backend...")
        with ReachyMini(
            connection_mode=connection_mode,
            media_backend=media_backend,
            log_level=reachy_log_level,
        ) as mini:
            input_device = ReachyAudioInputService(mini)
            output_service = ReachyAudioOutputService(mini, gain=reachy_output_gain)
            vad_sample_rate = mini.media.get_input_audio_samplerate() or 16000
            await run_pipeline(input_device, output_service, vad_sample_rate)
    else:
        logger.info("Initializing local audio backend...")
        # MacBook Pro Speakers prefer 48kHz
        output_sample_rate = 48000
        output_device_index = os.getenv("AUDIO_OUTPUT_DEVICE_INDEX", "2")
        try:
            output_device_index = int(output_device_index)
        except ValueError:
            logger.warning(f"⚠️ Invalid AUDIO_OUTPUT_DEVICE_INDEX '{output_device_index}', using 2")
            output_device_index = 2

        # Custom output service to fix silence on Mac
        output_service = PyAudioOutputService(
            sample_rate=output_sample_rate,
            channels=1,
            device_index=output_device_index,
        )

        logger.info("Initializing Transport...")
        transport = LocalAudioTransport(
            params=LocalAudioTransportParams(
                audio_out_sample_rate=output_sample_rate,
                audio_in_sample_rate=16000,
                audio_out_enabled=False,  # Disable default output to avoid hardware conflict
                audio_in_enabled=True,
                vad_enabled=False,       # Disable VAD here, we move it after AEC/Mute
                vad_audio_passthrough=True,
            )
        )

        input_device = transport.input()
        await run_pipeline(input_device, output_service, vad_sample_rate=16000)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("👋 Goodbye!")
        sys.exit(0)
