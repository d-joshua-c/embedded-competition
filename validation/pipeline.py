"""
Full pipeline integration with proper two-stage hand tracking.

Matches the STM32 995 example architecture:
1. Palm detection on center-cropped region (192×192)
2. Hand landmarks on cropped hand ROI (224×224)  
3. Tracking mode: reuses previous frame landmarks to predict ROI
4. Only runs palm detection when tracking is lost
"""

import cv2
import numpy as np
import time
from typing import Optional, Tuple

from camera import Camera, create_camera
from models import PalmDetectionModel, HandLandmarksModel, load_models
from postprocess import (process_palm_detection, process_hand_landmarks,
                         LD_LANDMARKS_NB)
from serializer import serialize_landmarks_jsonl, serialize_imu_jsonl
from session import Session
from visualizer import draw_landmarks, draw_status_panel, draw_controls_hint


class HandMotionPipeline:
    """Complete hand motion recording pipeline with two-stage detection."""
    
    def __init__(self, models_dir: str = "models", output_dir: str = "output"):
        self.models_dir = models_dir
        self.output_dir = output_dir
        
        # Components
        self.camera: Optional[Camera] = None
        self.palm_model: Optional[PalmDetectionModel] = None
        self.hand_model: Optional[HandLandmarksModel] = None
        self.session: Optional[Session] = None
        
        # State
        self.is_recording = False
        self.frame_count = 0
        self.start_time = 0
        self.fps = 0
        
        # FPS calculation
        self._fps_frames = 0
        self._fps_start = time.time()
        
        # Tracking state
        self.tracking_roi: Optional[Tuple[int, int, int, int]] = None  # (y1, x1, y2, x2)
        self.tracking_lost_frames = 0
        self.max_lost_frames = 15  # Run palm detection every N frames when tracking lost
        self.last_landmarks: Optional[np.ndarray] = None
        self.last_confidence: float = 0.0
    
    def initialize(self) -> bool:
        """Initialize all pipeline components."""
        try:
            self.palm_model, self.hand_model = load_models(self.models_dir)
            print("Models loaded successfully")
        except Exception as e:
            print(f"Failed to load models: {e}")
            return False
        
        self.camera = create_camera()
        if not self.camera.open():
            print("Failed to open camera")
            return False
        print("Camera opened successfully")
        
        return True
    
    def _center_crop(self, image: np.ndarray, size: int) -> np.ndarray:
        """Center-crop a square from the image (matches DCMIPP center-crop)."""
        h, w = image.shape[:2]
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        return image[y1:y1+side, x1:x1+side]
    
    def _expand_roi(self, roi: Tuple[int, int, int, int], 
                     frame_shape: Tuple[int, int],
                     expand_factor: float = 0.5) -> Tuple[int, int, int, int]:
        """Expand ROI around its center, clamping to frame bounds and ensuring minimum size."""
        y1, x1, y2, x2 = roi
        h, w = frame_shape[:2]
        cy = (y1 + y2) / 2
        cx = (x1 + x2) / 2
        bw = max(x2 - x1, 150) * (1 + expand_factor)  # minimum 150px width
        bh = max(y2 - y1, 150) * (1 + expand_factor)  # minimum 150px height
        return (
            max(0, int(cy - bh / 2)),
            max(0, int(cx - bw / 2)),
            min(h, int(cy + bh / 2)),
            min(w, int(cx + bw / 2))
        )
    
    def _detect_hand_palm(self, rgb_frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Run palm detection to find hand ROI. Returns (y1, x1, y2, x2) pixel coords or None.
        
        Matches STM32 995 example: resize full frame to 192×192, run palm detection.
        The model outputs bbox in [0,1] range relative to full frame.
        """
        # Resize full frame to 192×192 (matches STM32 DCMIPP NN pipe)
        resized = cv2.resize(rgb_frame, (192, 192))
        
        scores, boxes = self.palm_model.infer(resized)
        detections = process_palm_detection(scores, boxes, confidence_threshold=0.3)
        
        if not detections:
            return None
        
        # Get best detection — bbox is in [0, 1] relative to full frame
        det = detections[0]
        y1, x1, y2, x2 = det['bbox']
        
        h, w = rgb_frame.shape[:2]
        full_y1 = int(y1 * h)
        full_x1 = int(x1 * w)
        full_y2 = int(y2 * h)
        full_x2 = int(x2 * w)
        
        return (full_y1, full_x1, full_y2, full_x2)
    
    def _run_landmarks_on_roi(self, rgb_frame: np.ndarray, 
                               roi: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """Run hand landmarks on a ROI. Returns (21, 2) normalized landmarks or None."""
        y1, x1, y2, x2 = roi
        h, w = rgb_frame.shape[:2]
        
        # Clamp ROI
        y1, x1 = max(0, y1), max(0, x1)
        y2, x2 = min(h, y2), min(w, x2)
        
        if y2 <= y1 or x2 <= x1:
            return None
        
        crop = rgb_frame[y1:y2, x1:x2]
        confidence, raw_landmarks, handedness = self.hand_model.infer(crop)
        landmarks = process_hand_landmarks(confidence, raw_landmarks)
        
        if landmarks is None:
            return None
        
        # Scale landmarks from crop coordinates to full frame
        crop_h = y2 - y1
        crop_w = x2 - x1
        scaled = landmarks.copy()
        scaled[:, 0] = (landmarks[:, 0] * crop_w + x1) / w  # normalize to [0, 1]
        scaled[:, 1] = (landmarks[:, 1] * crop_h + y1) / h
        
        self.last_landmarks = scaled
        self.last_confidence = confidence
        
        return scaled
    
    def _update_tracking_roi(self, landmarks: np.ndarray, 
                              frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Update tracking ROI from landmark positions."""
        h, w = frame_shape[:2]
        
        # Get bounding box of landmarks
        min_x = int(landmarks[:, 0].min() * w)
        min_y = int(landmarks[:, 1].min() * h)
        max_x = int(landmarks[:, 0].max() * w)
        max_y = int(landmarks[:, 1].max() * h)
        
        roi = (min_y, min_x, max_y, max_x)
        return self._expand_roi(roi, frame_shape, expand_factor=0.8)
    
    def detect_hand(self, rgb_frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect hand and return landmarks using two-stage pipeline.
        
        1. If tracking is active, run hand landmarks on tracking ROI
        2. If tracking failed, run palm detection to re-acquire
        3. Update tracking state
        
        Returns (21, 2) normalized landmarks or None
        """
        h, w = rgb_frame.shape[:2]
        
        # Try tracking first
        if self.tracking_roi is not None and self.tracking_lost_frames < self.max_lost_frames:
            landmarks = self._run_landmarks_on_roi(rgb_frame, self.tracking_roi)
            
            if landmarks is not None:
                # Update tracking ROI from new landmarks
                self.tracking_roi = self._update_tracking_roi(landmarks, (h, w))
                self.tracking_lost_frames = 0
                return landmarks
            
            self.tracking_lost_frames += 1
        
        # Tracking lost or never established - run palm detection
        palm_roi = self._detect_hand_palm(rgb_frame)
        
        if palm_roi is not None:
            # Run landmarks on palm-detected ROI
            landmarks = self._run_landmarks_on_roi(rgb_frame, palm_roi)
            
            if landmarks is not None:
                self.tracking_roi = self._update_tracking_roi(landmarks, (h, w))
                self.tracking_lost_frames = 0
                return landmarks
        
        self.tracking_lost_frames += 1
        return None
    
    def _update_fps(self):
        """Update FPS counter."""
        self._fps_frames += 1
        elapsed = time.time() - self._fps_start
        if elapsed >= 1.0:
            self.fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_start = time.time()
    
    def _generate_mock_imu(self) -> tuple:
        """Generate mock IMU data."""
        return (
            [np.random.randn() * 0.1, np.random.randn() * 0.1, 9.8 + np.random.randn() * 0.1],
            [np.random.randn() * 0.01, np.random.randn() * 0.01, np.random.randn() * 0.01]
        )
    
    def start_recording(self):
        if self.is_recording:
            return
        self.session = Session(base_dir=self.output_dir)
        self.session.create()
        self.is_recording = True
        self.start_time = time.time()
        self.frame_count = 0
        print(f"Recording started: {self.session.session_id}")
    
    def stop_recording(self):
        if not self.is_recording or not self.session:
            return
        self.session.close()
        print(f"Recording stopped: {self.session.session_id}")
        print(f"  Frames: {self.session.frame_count}")
        print(f"  IMU samples: {self.session.imu_sample_count}")
        print(f"  Marks: {self.session.mark_count}")
        self.is_recording = False
        self.session = None
    
    def add_mark(self):
        if self.is_recording and self.session:
            self.session.add_mark(self.frame_count)
            print(f"Bookmark added at frame {self.frame_count}")
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame through the two-stage pipeline."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect hand with tracking
        landmarks = self.detect_hand(rgb_frame)
        
        # Visualization
        output_frame = frame.copy()
        
        if landmarks is not None:
            output_frame = draw_landmarks(output_frame, landmarks, self.last_confidence)
            
            # Draw tracking ROI
            if self.tracking_roi is not None:
                y1, x1, y2, x2 = self.tracking_roi
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), (255, 255, 0), 1)
            
            if self.is_recording and self.session:
                landmarks_list = [[float(landmarks[i, 0]), float(landmarks[i, 1]), 0.0]
                                   for i in range(LD_LANDMARKS_NB)]
                self.session.write_landmarks(
                    serialize_landmarks_jsonl(self.frame_count, landmarks_list, self.last_confidence))
                accel, gyro = self._generate_mock_imu()
                self.session.write_imu(serialize_imu_jsonl(accel, gyro))
                self.frame_count += 1
        
        # Status panel
        duration = time.time() - self.start_time if self.is_recording else 0
        output_frame = draw_status_panel(
            output_frame,
            session_id=self.session.session_id if self.session else None,
            is_recording=self.is_recording,
            duration_s=duration,
            fps=self.fps,
            frame_count=self.frame_count
        )
        output_frame = draw_controls_hint(output_frame)
        self._update_fps()
        
        return output_frame
    
    def run(self):
        if not self.initialize():
            return
        
        print("\nPipeline running. Controls:")
        print("  SPACE: Start/Stop recording")
        print("  M: Add bookmark")
        print("  Q: Quit")
        print()
        
        try:
            while True:
                frame = self.camera.capture_frame()
                if frame is None:
                    print("Failed to capture frame")
                    break
                
                output_frame = self.process_frame(frame)
                cv2.imshow("HandMotion Recorder Validation", output_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord(' '):
                    if self.is_recording:
                        self.stop_recording()
                    else:
                        self.start_recording()
                elif key == ord('m') or key == ord('M'):
                    self.add_mark()
        
        finally:
            if self.is_recording:
                self.stop_recording()
            self.camera.release()
            cv2.destroyAllWindows()


def main():
    pipeline = HandMotionPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
