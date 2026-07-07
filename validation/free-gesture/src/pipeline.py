"""Full hand detection + gesture recognition pipeline.

Two-stage architecture:
1. Palm detection (192×192) finds the hand bounding box.
2. Hand landmarks (224×224 ROI crop) estimates 21 3D keypoints.

A tracking ROI remembers the hand position between frames, avoiding
re-running the expensive palm detector on every frame.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from gesture_core.landmarks import LandmarkFrame
from gesture_core.recognizer import DynamicRecognizer, StaticRecognizer
from gesture_core.recorder import (
    GestureMode,
    GestureRecorder,
    RecorderPhase,
    RecorderState,
)
from gesture_core.trigger import TriggerInterface
from hardware_layer.models import HandLandmarksModel, PalmDetectionModel
from hardware_layer.postprocess import decode_hand_landmarks, decode_palm_detections


class GesturePipeline:
    """Two-stage hand detection + gesture recognition.

    Orchestrates palm detection → ROI tracking → hand landmarks → static or
    dynamic gesture recognition, with recording and trigger callbacks.

    Parameters
    ----------
    palm_model : PalmDetectionModel
        192×192 palm detection TFLite model.
    hand_model : HandLandmarksModel
        224×224 hand landmarks TFLite model.
    static_recognizer : StaticRecognizer
        Recognizer for static (single-frame) postures.
    dynamic_recognizer : DynamicRecognizer
        Recognizer for dynamic (multi-frame) gestures.
    trigger : TriggerInterface
        Callback interface for static-state and dynamic-pulse events.
    recorder : GestureRecorder
        State machine for recording gesture sequences.
    """

    def __init__(
        self,
        palm_model: PalmDetectionModel,
        hand_model: HandLandmarksModel,
        static_recognizer: StaticRecognizer,
        dynamic_recognizer: DynamicRecognizer,
        trigger: TriggerInterface,
        recorder: GestureRecorder,
    ):
        self.palm_model = palm_model
        self.hand_model = hand_model
        self.static_recognizer = static_recognizer
        self.dynamic_recognizer = dynamic_recognizer
        self.trigger = trigger
        self.recorder = recorder

        # Tracking ROI in frame pixel coords (y1, x1, y2, x2).
        # When set, subsequent frames skip palm detection and run hand
        # landmarks on the tracked crop — much faster.
        self.tracking_roi: Optional[Tuple[int, int, int, int]] = None

        # Consecutive frames where tracking failed. After max_lost_frames
        # the pipeline falls back to full palm detection.
        self.tracking_lost_frames = 0
        self.max_lost_frames = 15

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _detect_hand_palm(
        self, rgb_frame: np.ndarray
    ) -> Optional[Tuple[int, int, int, int]]:
        """Run palm detection and return ROI in frame pixel coordinates.

        The palm detection model takes a 192×192 input and outputs SSD
        scores + boxes. We decode the highest-scoring detection (above
        a relaxed 0.3 threshold) and return the bounding box mapped back
        to the input frame dimensions.

        Returns
        -------
        (y1, x1, y2, x2) in frame pixel coords, or None if no hand found.
        """
        # cv2 is imported locally so only _detect_hand_palm depends on it;
        # the rest of the pipeline stays OpenCV-free for portability.
        import cv2

        resized = cv2.resize(rgb_frame, (192, 192))
        scores, boxes = self.palm_model.infer(resized)
        # Relaxed threshold to minimise false negatives; the hand landmark
        # stage will reject empty crops.
        detections = decode_palm_detections(scores, boxes, score_threshold=0.3)
        if len(detections) == 0:
            return None

        # detections are sorted by score descending; take the best
        det = detections[0]
        x_min, y_min, x_max, y_max = det[0], det[1], det[2], det[3]
        h, w = rgb_frame.shape[:2]
        return (
            int(y_min * h),
            int(x_min * w),
            int(y_max * h),
            int(x_max * w),
        )

    def _run_landmarks_on_roi(
        self, rgb_frame: np.ndarray, roi: Tuple[int, int, int, int]
    ) -> Optional[LandmarkFrame]:
        """Crop ROI, run hand landmarks, return normalized frame landmarks.

        The hand landmarks model outputs 21 (x, y, z) coordinates in the
        224×224 crop space. We map them back to frame-normalised [0, 1]
        coordinates so that downstream consumers (recorder, recognisers)
        work in a resolution-independent space.

        Returns None if the hand confidence is below 0.5 or no landmarks
        were decoded.
        """
        y1, x1, y2, x2 = roi
        h, w = rgb_frame.shape[:2]
        y1, x1 = max(0, y1), max(0, x1)
        y2, x2 = min(h, y2), min(w, x2)
        if y2 <= y1 or x2 <= x1:
            return None

        crop = rgb_frame[y1:y2, x1:x2]
        confidence, raw_landmarks, handedness = self.hand_model.infer(crop)

        # Reject low-confidence detections
        if confidence < 0.5:
            return None

        roi_box = np.array([x1, y1, x2, y2], dtype=np.float32)
        _, landmarks_roi, _ = decode_hand_landmarks(
            confidence, raw_landmarks, handedness, roi_box
        )
        if landmarks_roi is None or len(landmarks_roi) == 0:
            return None

        # Convert ROI pixel coordinates to normalized frame coordinates
        normalized: LandmarkFrame = []
        for lm in landmarks_roi:
            norm_x = float(lm[0]) / w
            norm_y = float(lm[1]) / h
            normalized.append((norm_x, norm_y, float(lm[2])))
        return normalized

    @staticmethod
    def _update_tracking_roi(
        landmarks: LandmarkFrame,
        frame_shape: Tuple[int, int],
    ) -> Tuple[int, int, int, int]:
        """Compute a tracking ROI around the landmarks with a 20% margin.

        Expands the bounding box of all 21 landmarks by 20 % of the
        larger frame dimension so the hand can move between frames without
        falling out of the crop.
        """
        h, w = frame_shape
        xs = [int(lm[0] * w) for lm in landmarks]
        ys = [int(lm[1] * h) for lm in landmarks]
        margin = int(max(w, h) * 0.2)
        y1 = max(0, min(ys) - margin)
        x1 = max(0, min(xs) - margin)
        y2 = min(h, max(ys) + margin)
        x2 = min(w, max(xs) + margin)
        return (y1, x1, y2, x2)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_landmarks(
        self, rgb_frame: np.ndarray
    ) -> Optional[LandmarkFrame]:
        """Detect hand landmarks, using tracking ROI when possible.

        Strategy
        --------
        1. If we have a valid tracking ROI and haven't lost tracking yet,
           try the fast path: run hand landmarks on the tracked crop.
        2. If the fast path fails (no hand found), fall back to full palm
           detection on the entire frame.
        3. If both fail, increment the lost-frame counter.

        Once tracking_lost_frames exceeds max_lost_frames, the pipeline
        will always run full palm detection until a new hand is found.
        """
        h, w = rgb_frame.shape[:2]

        # Fast path: use existing tracking ROI
        if (
            self.tracking_roi is not None
            and self.tracking_lost_frames < self.max_lost_frames
        ):
            landmarks = self._run_landmarks_on_roi(rgb_frame, self.tracking_roi)
            if landmarks is not None:
                self.tracking_roi = self._update_tracking_roi(landmarks, (h, w))
                self.tracking_lost_frames = 0
                return landmarks
            self.tracking_lost_frames += 1

        # Slow path: re-detect palm
        palm_roi = self._detect_hand_palm(rgb_frame)
        if palm_roi is not None:
            landmarks = self._run_landmarks_on_roi(rgb_frame, palm_roi)
            if landmarks is not None:
                self.tracking_roi = self._update_tracking_roi(landmarks, (h, w))
                self.tracking_lost_frames = 0
                return landmarks

        self.tracking_lost_frames += 1
        return None

    def process_frame(self, rgb_frame: np.ndarray) -> Optional[LandmarkFrame]:
        """Process one camera frame: detect landmarks, record or recognise.

        Call this from the main loop with each camera frame.

        1. Detect landmarks (tracking ROI or full palm detection).
        2. If the recorder is in RECORD phase and actively recording, feed
           the frame into the recorder buffer.
        3. If the recorder is in RECOGNISE phase:
           - For STATIC mode: run the static recogniser immediately and fire
             the trigger.
           - For DYNAMIC mode: feed frames into the recorder buffer (the
             actual recognition happens when the recording stops).

        Returns the landmark frame (or None if no hand was detected) so
        callers can e.g. overlay the skeleton on the display.
        """
        landmarks = self.detect_landmarks(rgb_frame)
        if landmarks is None:
            return None

        if (
            self.recorder.phase == RecorderPhase.RECORD
            and self.recorder.state == RecorderState.RECORDING
        ):
            self.recorder.feed_frame(landmarks)
        elif self.recorder.phase == RecorderPhase.RECOGNIZE:
            if self.recorder.mode == GestureMode.STATIC:
                result = self.static_recognizer.recognize(landmarks)
                self.trigger.on_static_state(result, result is not None)
            else:
                self.recorder.feed_frame(landmarks)

        return landmarks

    def start_recording(self) -> None:
        """Start recording frames into the recorder buffer."""
        self.recorder.start_recording()

    def stop_recording(self) -> Optional[List[LandmarkFrame]]:
        """Stop recording and, in dynamic recognise mode, trigger recognition.

        For DYNAMIC gesture mode: when recording stops, run the dynamic
        recogniser on the buffered frames. If a gesture is matched, fire
        the trigger pulse. Clear the recorder buffer afterwards.

        For STATIC mode (or when the recorder is not in RECOGNISE phase):
        simply return the recorded frames without triggering.
        """
        frames = self.recorder.stop_recording()
        if (
            self.recorder.phase == RecorderPhase.RECOGNIZE
            and self.recorder.mode == GestureMode.DYNAMIC
        ):
            if frames is not None and len(frames) > 1:
                result = self.dynamic_recognizer.recognize(frames)
                if result is not None:
                    self.trigger.on_dynamic_pulse(result)
            self.recorder.clear()
        return frames
