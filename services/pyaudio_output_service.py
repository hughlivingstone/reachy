import asyncio
import pyaudio
import threading
import queue
import time
import numpy as np
from pipecat.frames.frames import AudioRawFrame, Frame, StartFrame, EndFrame, CancelFrame, StartInterruptionFrame, UserStartedSpeakingFrame, LLMFullResponseStartFrame
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from loguru import logger
from services.audio_output_registry import set_output_service

class PyAudioOutputService(FrameProcessor):
    # Class variable for echo suppression - accessible from other services
    _instance = None
    
    def __init__(self, sample_rate: int = 48000, channels: int = 1, device_index: int = None, **kwargs):
        super().__init__(**kwargs)
        self._sample_rate = sample_rate
        self._channels = channels
        self._device_index = device_index
        self._pyaudio = None
        self._stream = None
        self._frame_count = 0
        self._tts_frame_count = 0
        
        # Background thread for non-blocking audio playback
        self._audio_queue = queue.Queue(maxsize=2000)  # Large queue for long utterances
        self._audio_thread = None
        self._running = False
        
        # Echo suppression: track when we're actively playing audio
        self._is_speaking = False
        self._last_audio_time = 0
        self._speaking_lock = threading.Lock()
        self._drop_audio = False
        
        # Store singleton reference for echo check
        PyAudioOutputService._instance = self
        set_output_service(self)
        
        # Force started flag to True to bypass "not started" frame dropping
        self._FrameProcessor__started = True
        logger.info(f"✅ PyAudioOutputService initialized for device {self._device_index}")
    
    @property
    def is_speaking(self) -> bool:
        """Returns True if audio is currently being played (for echo suppression)."""
        with self._speaking_lock:
            # Consider speaking if we played audio in the last 0.6 seconds
            return self._is_speaking or (time.time() - self._last_audio_time < 0.6)

    @property
    def last_audio_time(self) -> float:
        with self._speaking_lock:
            return self._last_audio_time
    
    @classmethod
    def get_instance(cls):
        """Get the singleton instance for echo suppression checks."""
        return cls._instance

    def _clear_audio_queue(self):
        """Clear all pending audio from the queue (for interruptions)."""
        cleared = 0
        while True:
            try:
                self._audio_queue.get_nowait()
                cleared += 1
            except queue.Empty:
                break
        if cleared > 0:
            logger.debug(f"🗑️ Cleared {cleared} audio chunks from queue")

    def _audio_writer_thread(self):
        """Background thread that writes audio to PyAudio stream."""
        while self._running:
            try:
                audio_data = self._audio_queue.get(timeout=0.1)
                if audio_data is None:  # Poison pill
                    with self._speaking_lock:
                        self._is_speaking = False
                    break
                if self._stream:
                    with self._speaking_lock:
                        self._is_speaking = True
                    self._stream.write(audio_data)
                    
                    # Profile Output Latency
                    from services.metrics_service import MetricsService
                    metrics = MetricsService.get_instance()
                    metrics.log_metric_once("audio_output_start")
                    metrics.report() # Will print only once per interaction

                    with self._speaking_lock:
                        self._last_audio_time = time.time()
                    
                    # Register with AEC service for echo cancellation
                    try:
                        from services.aec_service import AECService
                        aec = AECService.get_instance()
                        if aec:
                            # Pass a copy of audio_data to avoid threading issues
                            aec.register_output_audio(audio_data, self._sample_rate)
                    except Exception as e:
                        # Log error but don't crash thread
                        # print(f"AEC registration error: {e}") 
                        pass
                        
            except queue.Empty:
                # No audio in queue - we're not actively speaking
                with self._speaking_lock:
                    self._is_speaking = False
                continue
            except Exception as e:
                logger.error(f"❌ Audio writer thread error: {e}")

    async def _start_stream(self):
        logger.info(f"🎬 Initializing PyAudio stream: {self._sample_rate}Hz, {self._channels} channels, device {self._device_index}")
        if self._stream:
            return  # Already open
        
        try:
            if not self._pyaudio:
                self._pyaudio = pyaudio.PyAudio()

            device_index = self._device_index
            device_info = None
            if device_index is not None:
                try:
                    device_info = self._pyaudio.get_device_info_by_index(device_index)
                    max_out_channels = int(device_info.get("maxOutputChannels", 0))
                    if max_out_channels < 1:
                        logger.warning(f"⚠️ Output device {device_index} has no output channels, using default device")
                        device_index = None
                        device_info = None
                except Exception as e:
                    logger.warning(f"⚠️ Failed to read device {device_index}: {e}, using default device")
                    device_index = None
                    device_info = None

            default_rate = None
            if device_info:
                try:
                    default_rate = int(device_info.get("defaultSampleRate", 0))
                except Exception:
                    default_rate = None

            candidates = [(self._sample_rate, self._channels, device_index)]
            if self._channels == 1:
                candidates.append((self._sample_rate, 2, device_index))
            if default_rate and default_rate != self._sample_rate:
                candidates.append((default_rate, self._channels, device_index))
                if self._channels == 1:
                    candidates.append((default_rate, 2, device_index))

            if device_index is not None:
                candidates.append((self._sample_rate, self._channels, None))
                if self._channels == 1:
                    candidates.append((self._sample_rate, 2, None))
                if default_rate and default_rate != self._sample_rate:
                    candidates.append((default_rate, self._channels, None))
                    if self._channels == 1:
                        candidates.append((default_rate, 2, None))

            last_error = None
            for rate, channels, idx in candidates:
                try:
                    stream = self._pyaudio.open(
                        format=pyaudio.paInt16,
                        channels=channels,
                        rate=rate,
                        output=True,
                        output_device_index=idx,
                        frames_per_buffer=2048,  # Larger buffer for smoother playback
                    )
                    self._stream = stream
                    self._sample_rate = rate
                    self._channels = channels
                    self._device_index = idx
                    if channels != candidates[0][1] or rate != candidates[0][0] or idx != candidates[0][2]:
                        logger.warning(f"⚠️ PyAudio stream opened with fallback: {rate}Hz, {channels} channels, device {idx}")
                    break
                except Exception as e:
                    last_error = e

            if not self._stream:
                raise last_error if last_error else RuntimeError("Failed to open PyAudio stream")
            
            # Start background audio thread
            self._running = True
            self._audio_thread = threading.Thread(target=self._audio_writer_thread, daemon=True)
            self._audio_thread.start()
            
            logger.info("✅ PyAudio stream opened successfully")
        except Exception as e:
            logger.error(f"❌ Failed to open PyAudio stream: {e}")
            self._stream = None

    async def _stop_stream(self):
        logger.info("🛑 Closing PyAudio stream")
        
        # Stop the background thread
        self._running = False
        if self._audio_queue:
            try:
                self._audio_queue.put_nowait(None)  # Poison pill
            except:
                pass
        
        if self._audio_thread:
            self._audio_thread.join(timeout=1.0)
            self._audio_thread = None
        
        if self._stream:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception as e:
                logger.warning(f"⚠️ Error closing stream: {e}")
            self._stream = None
        if self._pyaudio:
            try:
                self._pyaudio.terminate()
            except Exception as e:
                logger.warning(f"⚠️ Error terminating PyAudio: {e}")
            self._pyaudio = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # Log all frames except AudioRawFrame for debugging flow
        if not isinstance(frame, AudioRawFrame):
            logger.debug(f"DEBUG: PyAudioOutputService received {type(frame).__name__}")
        
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            if self._drop_audio:
                logger.info("🔊 PyAudio output unmuted for new response")
            self._drop_audio = False
        if isinstance(frame, StartFrame):
            await self._start_stream()
        elif isinstance(frame, EndFrame):
            await self._stop_stream()
        elif isinstance(frame, (CancelFrame, StartInterruptionFrame, UserStartedSpeakingFrame)) or \
             type(frame).__name__ == "UserSpeakingFrame":
            # User interrupted or pipeline canceled - clear the audio queue so bot stops speaking
            self._drop_audio = True
            with self._speaking_lock:
                self._is_speaking = False
                self._last_audio_time = 0
            self._clear_audio_queue()
            logger.warning(f"🛑 Interrupted ({type(frame).__name__})! Clearing audio queue.")
        elif isinstance(frame, AudioRawFrame):
            self._frame_count += 1
            
            audio_source = getattr(frame, "audio_source", None)
            if audio_source is not None and audio_source != "tts":
                await self.push_frame(frame, direction)
                return
            if self._drop_audio:
                await self.push_frame(frame, direction)
                return

            # IMPORTANT: Filter out mic input audio!
            # TTS outputs at 48kHz, mic input is at 16kHz
            # Only play audio that matches our expected sample rate
            if frame.sample_rate != self._sample_rate:
                # Skip mic passthrough audio (16kHz) or other non-TTS audio
                await self.push_frame(frame, direction)
                return
            
            if not self._stream:
                logger.warning("⚠️ PyAudioOutputService: StartFrame missed, auto-initializing stream...")
                await self._start_stream()
                
            if self._stream and self._running:
                try:
                    self._tts_frame_count += 1
                    if self._tts_frame_count % 50 == 0:
                        logger.debug(f"DEBUG: Writing TTS audio chunk (total: {self._tts_frame_count})")
                    
                    # Copy the audio bytes and queue for background thread
                    audio_data = bytes(frame.audio)
                    if self._channels != frame.num_channels:
                        audio_np = np.frombuffer(audio_data, dtype=np.int16)
                        if frame.num_channels > 1:
                            frames = audio_np.size // frame.num_channels
                            if frames > 0:
                                audio_np = audio_np[:frames * frame.num_channels]
                                audio_np = audio_np.reshape(frames, frame.num_channels).mean(axis=1).astype(np.int16)
                            else:
                                audio_np = np.array([], dtype=np.int16)
                        if self._channels > 1 and audio_np.size > 0:
                            audio_np = np.tile(audio_np[:, None], (1, self._channels)).reshape(-1)
                        audio_data = audio_np.tobytes()
                    
                    try:
                        self._audio_queue.put(audio_data, timeout=0.1)
                    except queue.Full:
                        logger.warning("⚠️ Audio queue full, dropping frame")
                    
                except Exception as e:
                    logger.error(f"❌ PyAudio playback error: {e}")
        
        # Always push downstream
        await self.push_frame(frame, direction)
