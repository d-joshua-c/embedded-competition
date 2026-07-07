"""OpenCV camera abstraction (replaces DCMIPP on MacBook)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class Camera:
    """Wraps an OpenCV VideoCapture device."""

    def __init__(self, device_index: int = 0, width: int = 800, height: int = 480):
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        """Open the camera device and set resolution."""
        if self._cap is not None:
            return True
        self._cap = cv2.VideoCapture(self.device_index)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return True

    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame from the camera."""
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        return frame

    def release(self) -> None:
        """Release the camera device."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Camera:
        if not self.open():
            raise RuntimeError(f"Failed to open camera device {self.device_index}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def create_camera(
    device_index: int = 0, width: int = 800, height: int = 480
) -> Camera:
    """Factory function for Camera."""
    return Camera(device_index, width, height)
