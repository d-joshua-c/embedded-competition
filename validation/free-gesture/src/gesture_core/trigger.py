"""Hardware-agnostic trigger interface."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional


class TriggerInterface(ABC):
    """Abstract trigger interface for static-state and dynamic-pulse events."""

    @abstractmethod
    def on_static_state(self, gesture: Optional[str], is_active: bool) -> None:
        """Called when the active static posture changes.

        Args:
            gesture: Name of the recognized posture, or None if no posture
                is active. Ignored when is_active is False.
            is_active: True when a posture becomes active; False when the
                previously active posture is no longer detected.
        """
        ...

    @abstractmethod
    def on_dynamic_pulse(self, gesture: str) -> None:
        """Called once when a dynamic gesture is recognized."""
        ...


class LoggingTrigger(TriggerInterface):
    """Default trigger that logs to the configured logger."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self._logger = logger or logging.getLogger(__name__)
        self._last_static: Optional[str] = None

    def on_static_state(self, gesture: Optional[str], is_active: bool) -> None:
        if is_active:
            if gesture == self._last_static:
                return  # already active, dedup
            if self._last_static is not None:
                self._logger.info("[STATIC] %s inactive", self._last_static)
            self._logger.info("[STATIC] %s active", gesture)
            self._last_static = gesture
        else:
            if self._last_static is not None:
                self._logger.info("[STATIC] %s inactive", self._last_static)
                self._last_static = None

    def on_dynamic_pulse(self, gesture: str) -> None:
        self._logger.info("[DYNAMIC] pulse %s", gesture)
