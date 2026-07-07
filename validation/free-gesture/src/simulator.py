"""OpenCV visualization and keyboard controls for the validation pipeline."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from gesture_core.landmarks import LD_BINDINGS_IDX
from gesture_core.recorder import GestureMode, RecorderPhase


def draw_landmarks(
    frame: np.ndarray, landmarks: list, color: tuple = (0, 255, 0)
) -> np.ndarray:
    """Draw hand skeleton overlay on a frame.

    Args:
        frame: BGR image to draw on (modified in-place).
        landmarks: List of 21 (x, y, z) tuples (z is ignored for drawing).
        color: RGB colour for the skeleton lines and dots.

    Returns:
        The input frame with landmarks drawn on it.
    """
    h, w = frame.shape[:2]
    points = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
    for x, y in points:
        cv2.circle(frame, (x, y), 3, color, -1)
    for a, b in LD_BINDINGS_IDX:
        cv2.line(frame, points[a], points[b], color, 1)
    return frame


def draw_status(
    frame: np.ndarray,
    mode: GestureMode,
    phase: RecorderPhase,
    is_recording: bool,
    fps: float,
    message: Optional[str] = None,
) -> np.ndarray:
    """Draw a status bar above the camera frame with control hints.

    Returns a new frame with a 120-pixel tall overlay bar stacked on top.
    """
    h, w = frame.shape[:2]
    overlay = np.zeros((120, w, 3), dtype=np.uint8)
    text_color = (255, 255, 255)
    mode_text = f"Mode: {mode.value.upper()}"
    phase_text = f"Phase: {phase.value.upper()}"
    rec_text = "RECORDING" if is_recording else "READY"
    cv2.putText(
        overlay,
        f"{mode_text} | {phase_text} | {rec_text} | FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        text_color,
        1,
    )
    cv2.putText(
        overlay,
        "S: switch mode  T: toggle phase  SPACE: record  R: delete last  Q: quit",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        text_color,
        1,
    )
    if message:
        cv2.putText(
            overlay,
            message,
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
    return np.vstack([overlay, frame])


def prompt_name() -> Optional[str]:
    """Prompt the user to enter a gesture name from stdin.

    Returns the entered name, or None if the user entered an empty line
    (meaning auto-generate the name).
    """
    print("Enter gesture name (empty for auto): ", end="", flush=True)
    import sys

    line = sys.stdin.readline().strip()
    return line if line else None
