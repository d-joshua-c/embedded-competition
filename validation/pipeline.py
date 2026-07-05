"""
Full pipeline integration.

Integrates all modules into a complete validation pipeline:
1. Camera capture
2. Palm detection
3. Hand landmarks inference
4. Post-processing
5. Serialization
6. Session management
7. Visualization
"""

import cv2
import numpy as np
import time
from typing import Optional

from camera import Camera, create_camera
from models import HandLandmarksModel, load_models
from postprocess import (process_hand_landmarks, LD_LANDMARKS_NB)
from serializer import serialize_landmarks_jsonl, serialize_imu_jsonl
from session import Session
from visualizer import draw_landmarks, draw_status_panel, draw_controls_hint


class HandMotionPipeline:
    """Complete hand motion recording pipeline."""
    
    def __init__(self, models_dir: str = "models", output_dir: str = "output"):
        """
        Initialize pipeline.
        
        Args:
            models_dir: Directory containing TFLite models
            output_dir: Directory for session output
        """
        self.models_dir = models_dir
        self.output_dir = output_dir
        
        # Components
        self.camera: Optional[Camera] = None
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
    
    def initialize(self) -> bool:
        """
        Initialize all pipeline components.
        
        Returns:
            True if initialization successful, False otherwise
        """
        # Load models
        try:
            _, self.hand_model = load_models(self.models_dir)
            print("Hand landmarks model loaded successfully")
        except Exception as e:
            print(f"Failed to load models: {e}")
            return False
        
        # Open camera
        self.camera = create_camera()
        if not self.camera.open():
            print("Failed to open camera")
            return False
        print("Camera opened successfully")
        
        return True
    
    def _update_fps(self):
        """Update FPS counter."""
        self._fps_frames += 1
        elapsed = time.time() - self._fps_start
        if elapsed >= 1.0:
            self.fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_start = time.time()
    
    def _generate_mock_imu(self) -> tuple:
        """
        Generate mock IMU data for validation.
        
        Returns:
            Tuple of (accel, gyro) lists
        """
        # Simulate gravity + small noise
        accel = [0.0 + np.random.randn() * 0.1,
                 0.0 + np.random.randn() * 0.1,
                 9.8 + np.random.randn() * 0.1]
        
        # Simulate small rotations
        gyro = [np.random.randn() * 0.01,
                np.random.randn() * 0.01,
                np.random.randn() * 0.01]
        
        return accel, gyro
    
    def start_recording(self):
        """Start recording session."""
        if self.is_recording:
            return
        
        self.session = Session(base_dir=self.output_dir)
        self.session.create()
        self.is_recording = True
        self.start_time = time.time()
        self.frame_count = 0
        print(f"Recording started: {self.session.session_id}")
    
    def stop_recording(self):
        """Stop recording session."""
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
        """Add bookmark to current recording."""
        if self.is_recording and self.session:
            self.session.add_mark(self.frame_count)
            print(f"Bookmark added at frame {self.frame_count}")
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame through the pipeline.
        
        Two-stage approach:
        1. Crop center region where hand is likely to be
        2. Run hand landmarks on cropped region
        3. Scale landmarks back to full frame
        
        Args:
            frame: BGR frame from camera
            
        Returns:
            Processed frame with visualizations
        """
        h, w = frame.shape[:2]
        
        # Convert BGR to RGB for model inference
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Crop center region (60% of frame)
        crop_size = 0.6
        crop_w = int(w * crop_size)
        crop_h = int(h * crop_size)
        x1 = (w - crop_w) // 2
        y1 = (h - crop_h) // 2
        x2 = x1 + crop_w
        y2 = y1 + crop_h
        
        # Crop the center region
        crop_frame = rgb_frame[y1:y2, x1:x2]
        
        # Run hand landmarks on cropped region
        confidence, raw_landmarks, handedness = self.hand_model.infer(crop_frame)
        landmarks = process_hand_landmarks(confidence, raw_landmarks)
        
        # Scale landmarks back to full frame
        if landmarks is not None:
            # Scale from crop coordinates to full frame coordinates
            scaled_landmarks = landmarks.copy()
            scaled_landmarks[:, 0] = (landmarks[:, 0] * crop_w + x1) / w
            scaled_landmarks[:, 1] = (landmarks[:, 1] * crop_h + y1) / h
            landmarks = scaled_landmarks
        
        # Visualization
        output_frame = frame.copy()
        
        if landmarks is not None:
            output_frame = draw_landmarks(output_frame, landmarks, confidence)
            
            # Serialize if recording
            if self.is_recording and self.session:
                # Convert landmarks to list format
                landmarks_list = [[float(landmarks[i, 0]), float(landmarks[i, 1]), 0.0]
                                  for i in range(LD_LANDMARKS_NB)]
                
                # Serialize and write
                landmarks_jsonl = serialize_landmarks_jsonl(
                    frame_id=self.frame_count,
                    landmarks=landmarks_list,
                    confidence=confidence
                )
                self.session.write_landmarks(landmarks_jsonl)
                
                # Mock IMU data
                accel, gyro = self._generate_mock_imu()
                imu_jsonl = serialize_imu_jsonl(accel, gyro)
                self.session.write_imu(imu_jsonl)
            
            # Always increment frame count when landmarks detected
            self.frame_count += 1
        
        # Draw status panel
        duration = time.time() - self.start_time if self.is_recording else 0
        output_frame = draw_status_panel(
            output_frame,
            session_id=self.session.session_id if self.session else None,
            is_recording=self.is_recording,
            duration_s=duration,
            fps=self.fps,
            frame_count=self.frame_count
        )
        
        # Draw controls hint
        output_frame = draw_controls_hint(output_frame)
        
        # Update FPS
        self._update_fps()
        
        return output_frame
    
    def run(self):
        """Run the main pipeline loop."""
        if not self.initialize():
            return
        
        print("\nPipeline running. Controls:")
        print("  SPACE: Start/Stop recording")
        print("  M: Add bookmark")
        print("  Q: Quit")
        print()
        
        try:
            while True:
                # Capture frame
                frame = self.camera.capture_frame()
                if frame is None:
                    print("Failed to capture frame")
                    break
                
                # Process frame
                output_frame = self.process_frame(frame)
                
                # Display
                cv2.imshow("HandMotion Recorder Validation", output_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    break
                elif key == ord(' '):  # Space
                    if self.is_recording:
                        self.stop_recording()
                    else:
                        self.start_recording()
                elif key == ord('m') or key == ord('M'):
                    self.add_mark()
        
        finally:
            # Cleanup
            if self.is_recording:
                self.stop_recording()
            self.camera.release()
            cv2.destroyAllWindows()


def main():
    """Main entry point."""
    pipeline = HandMotionPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
