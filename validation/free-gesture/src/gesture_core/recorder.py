"""Recording state machine for gesture templates."""

from __future__ import annotations

from enum import Enum, auto
from typing import List, Optional

from gesture_core.landmarks import LandmarkFrame


class GestureMode(Enum):
    STATIC = "static"
    DYNAMIC = "dynamic"


class RecorderPhase(Enum):
    RECORD = "record"
    RECOGNIZE = "recognize"


class RecorderState(Enum):
    IDLE = "idle"
    RECORDING = "recording"


class GestureRecorder:
    """Handles mode, phase, and recording buffers.

    State transitions:
    - IDLE -> RECORDING: start_recording()
    - RECORDING -> IDLE: stop_recording() or clear()
    - start_recording() while RECORDING is a no-op
    """

    def __init__(self):
        self.mode = GestureMode.STATIC
        self.phase = RecorderPhase.RECORD
        self.state = RecorderState.IDLE
        self.buffer: List[LandmarkFrame] = []
        self.last_recorded: Optional[List[LandmarkFrame]] = None

    def toggle_mode(self) -> GestureMode:
        self.mode = (
            GestureMode.DYNAMIC
            if self.mode == GestureMode.STATIC
            else GestureMode.STATIC
        )
        return self.mode

    def toggle_phase(self) -> RecorderPhase:
        self.phase = (
            RecorderPhase.RECOGNIZE
            if self.phase == RecorderPhase.RECORD
            else RecorderPhase.RECORD
        )
        return self.phase

    def start_recording(self) -> None:
        if self.state == RecorderState.RECORDING:
            return
        self.state = RecorderState.RECORDING
        self.buffer = []

    def feed_frame(self, frame: LandmarkFrame) -> None:
        # Silently ignore frames when not recording; callers drive the state machine.
        if self.state == RecorderState.RECORDING:
            self.buffer.append(frame)

    def stop_recording(self) -> Optional[List[LandmarkFrame]]:
        if self.state != RecorderState.RECORDING:
            return None
        self.state = RecorderState.IDLE
        if self.mode == GestureMode.STATIC:
            if self.buffer:
                self.last_recorded = [self.buffer[-1][:]]
            else:
                self.last_recorded = []
        else:
            self.last_recorded = [frame[:] for frame in self.buffer]
        self.buffer = []
        return self.last_recorded

    def clear(self) -> None:
        self.buffer = []
        self.last_recorded = None
        self.state = RecorderState.IDLE
