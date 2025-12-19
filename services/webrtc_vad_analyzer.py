
import webrtcvad
from pipecat.audio.vad.vad_analyzer import VADAnalyzer

class WebRTCVADAnalyzer(VADAnalyzer):
    def __init__(self, mode: int = 3, **kwargs):
        """
        WebRTC VAD Analyzer.
        mode: 0 (Normal) to 3 (Very Aggressive).
        """
        super().__init__(**kwargs)
        self._vad = webrtcvad.Vad(mode)
    
    def num_frames_required(self) -> int:
        # WebRTC VAD supports 10, 20, 30ms frames.
        # Incoming audio from LocalAudioTransport is 20ms chunks (320 samples at 16kHz)
        # At 16000Hz, 20ms = 320 samples.
        ms = 20
        return int(self.sample_rate * ms / 1000)

    def voice_confidence(self, buffer) -> float:
        try:
            # is_speech expects (buffer, sample_rate)
            # buffer should be bytes (int16)
            is_speech = self._vad.is_speech(buffer, self.sample_rate)
            return 1.0 if is_speech else 0.0
        except Exception as e:
            # Log VAD errors for debugging
            print(f"VAD Error: {e}, buffer_len={len(buffer)}, sample_rate={self.sample_rate}")
            return 0.0
