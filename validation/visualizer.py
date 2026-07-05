"""
Visualization module for hand landmarks.

Draws hand skeleton overlay on camera frames using OpenCV.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional

from postprocess import LD_BINDINGS_IDX, LD_LANDMARKS_NB


# Color palette for visualization
COLORS = {
    'skeleton': (0, 255, 0),  # Green
    'landmark': (0, 0, 255),  # Red
    'text': (255, 255, 255),  # White
    'background': (0, 0, 0),  # Black
    'recording': (0, 0, 255), # Red
    'idle': (128, 128, 128),  # Gray
}


def draw_landmarks(frame: np.ndarray, landmarks: np.ndarray,
                   confidence: float, scale: bool = True) -> np.ndarray:
    """
    Draw hand landmarks and skeleton on frame.
    
    The hand landmarks model outputs coordinates relative to a cropped hand region.
    For visualization on the full frame, we center the landmarks in the frame
    and scale them to a reasonable size.
    
    Args:
        frame: Input BGR frame (H, W, 3)
        landmarks: (21, 2) array of normalized coordinates [0, 1]
        confidence: Detection confidence score
        scale: If True, scale landmarks to frame dimensions
        
    Returns:
        Frame with drawn landmarks
    """
    output = frame.copy()
    h, w = output.shape[:2]
    
    # The model outputs coordinates in a small range around (0, 0)
    # We need to center them in the frame and scale appropriately
    
    # Calculate bounding box of landmarks
    x_min, y_min = landmarks.min(axis=0)
    x_max, y_max = landmarks.max(axis=0)
    
    # Center of landmarks
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    
    # Scale factor to make landmarks visible (about 30% of frame)
    target_size = min(w, h) * 0.3
    landmark_range = max(x_max - x_min, y_max - y_min)
    if landmark_range > 0:
        scale_factor = target_size / landmark_range
    else:
        scale_factor = target_size * 10  # Default scale if no range
    
    # Transform landmarks to frame coordinates
    # 1. Center around (0, 0)
    # 2. Scale to desired size
    # 3. Move to frame center
    points = np.zeros_like(landmarks)
    points[:, 0] = (landmarks[:, 0] - center_x) * scale_factor + w / 2
    points[:, 1] = (landmarks[:, 1] - center_y) * scale_factor + h / 2
    
    points = points.astype(np.int32)
    
    # Draw bones (connections)
    for idx1, idx2 in LD_BINDINGS_IDX:
        pt1 = tuple(points[idx1])
        pt2 = tuple(points[idx2])
        cv2.line(output, pt1, pt2, COLORS['skeleton'], 2)
    
    # Draw landmarks (keypoints)
    for i in range(LD_LANDMARKS_NB):
        pt = tuple(points[i])
        cv2.circle(output, pt, 4, COLORS['landmark'], -1)
    
    # Draw confidence text
    text = f"Conf: {confidence:.2f}"
    cv2.putText(output, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, COLORS['text'], 2)
    
    return output


def draw_status_panel(frame: np.ndarray, session_id: Optional[str] = None,
                      is_recording: bool = False, duration_s: float = 0,
                      fps: float = 0, frame_count: int = 0) -> np.ndarray:
    """
    Draw status panel on frame.
    
    Args:
        frame: Input BGR frame (H, W, 3)
        session_id: Current session ID (e.g., "DC001")
        is_recording: Whether recording is active
        duration_s: Recording duration in seconds
        fps: Current FPS
        frame_count: Total frames recorded
        
    Returns:
        Frame with status panel
    """
    output = frame.copy()
    h, w = output.shape[:2]
    
    # Panel position (right side)
    panel_x = w - 200
    panel_y = 20
    
    # Background rectangle
    cv2.rectangle(output, (panel_x - 10, panel_y - 10),
                  (w - 10, panel_y + 120), COLORS['background'], -1)
    
    # Session info
    if session_id:
        cv2.putText(output, f"Session: {session_id}",
                    (panel_x, panel_y + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, COLORS['text'], 1)
    
    # Recording status
    status_color = COLORS['recording'] if is_recording else COLORS['idle']
    status_text = "REC" if is_recording else "IDLE"
    cv2.putText(output, status_text,
                (panel_x, panel_y + 45), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, status_color, 2)
    
    # Duration
    cv2.putText(output, f"Time: {duration_s:.1f}s",
                (panel_x, panel_y + 70), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, COLORS['text'], 1)
    
    # FPS
    cv2.putText(output, f"FPS: {fps:.1f}",
                (panel_x, panel_y + 90), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, COLORS['text'], 1)
    
    # Frame count
    cv2.putText(output, f"Frames: {frame_count}",
                (panel_x, panel_y + 110), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, COLORS['text'], 1)
    
    return output


def draw_controls_hint(frame: np.ndarray) -> np.ndarray:
    """
    Draw control hints at bottom of frame.
    
    Args:
        frame: Input BGR frame (H, W, 3)
        
    Returns:
        Frame with control hints
    """
    output = frame.copy()
    h, w = output.shape[:2]
    
    # Bottom bar
    cv2.rectangle(output, (0, h - 30), (w, h), COLORS['background'], -1)
    
    # Hints text
    hint = "Q: Quit | SPACE: Start/Stop | M: Mark"
    cv2.putText(output, hint, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, COLORS['text'], 1)
    
    return output
