
import time
from loguru import logger
import threading

class MetricsService:
    """
    Singleton service to track pipeline latency metrics.
    Tracks timings for: VAD, STT, LLM, TTS, Audio Output.
    """
    _instance = None
    _lock = threading.Lock()
    
    def __init__(self):
        self._interaction_id = 0
        self._start_time = 0
        self._metrics = {}
        self._reset_metrics()
        logger.info("✅ MetricsService initialized")

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = MetricsService()
            return cls._instance

    def _reset_metrics(self):
        self._metrics = {
            "vad_stop": 0,
            "stt_start": 0,
            "stt_end": 0,
            "llm_start": 0,
            "llm_first_token": 0,
            "llm_end": 0,
            "tts_start": 0,
            "tts_first_audio": 0,
            "audio_output_start": 0
        }

    def start_interaction(self):
        """Called when user stops speaking (VAD)."""
        self._interaction_id += 1
        self._reset_metrics()
        self._reported = False
        self._metrics["vad_stop"] = time.time()
        # logger.debug(f"⏱️ Interaction {self._interaction_id} started (User stopped speaking)")

    def log_metric(self, key: str):
        """Log a timestamp for a specific event."""
        if self._metrics["vad_stop"] > 0: # Only log if in an active interaction
            self._metrics[key] = time.time()

    def log_metric_once(self, key: str):
        """Log a timestamp only if it hasn't been logged yet for this interacton."""
        if self._metrics["vad_stop"] > 0 and self._metrics[key] == 0:
            self._metrics[key] = time.time()

    def report(self):
        """Print a formatted report of the latency breakdown."""
        if getattr(self, "_reported", False):
            return

        m = self._metrics
        if m["vad_stop"] == 0 or m["audio_output_start"] == 0:
            return # Incomplete interaction

        self._reported = True

        t0 = m["vad_stop"]
        
        # Calculate durations
        stt_dur = (m["stt_end"] - m["stt_start"]) * 1000 if m["stt_end"] else 0
        llm_ttft = (m["llm_first_token"] - m["llm_start"]) * 1000 if m["llm_first_token"] else 0
        llm_gen = (m["llm_end"] - m["llm_start"]) * 1000 if m["llm_end"] else 0
        tts_first = (m["tts_first_audio"] - m["tts_start"]) * 1000 if m["tts_first_audio"] else 0
        
        # End-to-End Latency: VAD Stop -> Audio Output Start
        e2e_latency = (m["audio_output_start"] - t0) * 1000
        
        logger.info("\n" + "="*40)
        logger.info(f"⚡ Latency Report (Interaction #{self._interaction_id})")
        logger.info(f"----------------------------------------")
        logger.info(f"🎤 STT Duration      : {stt_dur:.0f} ms")
        logger.info(f"🤔 LLM TTFT          : {llm_ttft:.0f} ms")
        logger.info(f"🧠 LLM Total Gen     : {llm_gen:.0f} ms")
        logger.info(f"🗣️ TTS First Audio   : {tts_first:.0f} ms")
        logger.info(f"----------------------------------------")
        logger.info(f"🚀 TOTAL E2E LATENCY : {e2e_latency:.0f} ms")
        logger.info("="*40 + "\n")
