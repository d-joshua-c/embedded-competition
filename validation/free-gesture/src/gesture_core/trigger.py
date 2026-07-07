"""Hardware-agnostic trigger interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class TriggerInterface(ABC):
    """Abstract trigger interface."""

    @abstractmethod
    def on_static_state(self, gesture: Optional[str], is_active: bool) -> None:
        """Called when the active static posture changes."""
        ...

    @abstractmethod
    def on_dynamic_pulse(self, gesture: str) -> None:
        """Called once when a dynamic gesture is recognized."""
        ...


class LoggingTrigger(TriggerInterface):
    """Default trigger that logs to stdout."""

    def __init__(self):
        self._last_static: Optional[str] = None

    def on_static_state(self, gesture: Optional[str], is_active: bool) -> None:
        if is_active and gesture != self._last_static:
            print(f"[STATIC] {gesture} active")
            self._last_static = gesture
        elif not is_active and self._last_static is not None:
            print(f"[STATIC] {self._last_static} inactive")
            self._last_static = None

    def on_dynamic_pulse(self, gesture: str) -> None:
        print(f"[DYNAMIC] pulse {gesture}")
