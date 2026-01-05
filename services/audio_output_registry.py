from __future__ import annotations

from typing import Optional, Protocol


class AudioOutputState(Protocol):
    @property
    def is_speaking(self) -> bool:
        ...

    @property
    def last_audio_time(self) -> float:
        ...


_output_service: Optional[AudioOutputState] = None


def set_output_service(service: Optional[AudioOutputState]) -> None:
    global _output_service
    _output_service = service


def get_output_service() -> Optional[AudioOutputState]:
    return _output_service
