"""
Camera capture module for MacBook validation.

Abstracts OpenCV camera access behind a clean interface that matches
the STM32 DCMIPP pipeline's capture_frame() contract.
"""

import cv2
import numpy as np
from typing import Optional, Tuple


class Camera:
    """MacBook camera capture using OpenCV."""
    
    def __init__(self, camera_id: int = 0, width: int = 800, height: int = 480):
        """
        Initialize camera capture.
        
        Args:
            camera_id: OpenCV camera index (0 = default webcam)
            width: Target frame width
            height: Target frame height
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.cap: Optional[cv2.VideoCapture] = None
    
    def open(self) -> bool:
        """
        Open camera connection.
        
        Returns:
            True if camera opened successfully, False otherwise
        """
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            return False
        
        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        return True
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """
        Capture a single frame from camera.
        
        Returns:
            BGR frame as numpy array (height, width, 3), or None on failure
        """
        if self.cap is None or not self.cap.isOpened():
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        # Resize to target dimensions if needed
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        
        return frame
    
    def release(self):
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def __enter__(self):
        """Context manager entry."""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
        return False


def create_camera(camera_id: int = 0) -> Camera:
    """
    Factory function to create a camera instance.
    
    Args:
        camera_id: OpenCV camera index
        
    Returns:
        Camera instance
    """
    return Camera(camera_id=camera_id)
