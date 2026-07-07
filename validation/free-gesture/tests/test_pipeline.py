"""Smoke tests for the gesture pipeline module.

These tests verify that the module can be imported and the public API
surface is correct. Full integration tests require model weights and
camera input and live in the integration test suite.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch, sentinel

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
from pipeline import GesturePipeline


def _make_pipeline(with_recorder: bool = True) -> GesturePipeline:
    """Create a GesturePipeline with mock models and components.

    Parameters
    ----------
    with_recorder : bool
        If True, use a real GestureRecorder (lightweight, no deps).
        If False, use a MagicMock for the recorder (for tests that need
        to override special attributes).
    """
    recorder: GestureRecorder | MagicMock
    if with_recorder:
        # GestureRecorder is lightweight — no heavy imports, no I/O.
        recorder = GestureRecorder()
    else:
        recorder = MagicMock(spec=GestureRecorder)

    return GesturePipeline(
        palm_model=MagicMock(spec=PalmDetectionModel),
        hand_model=MagicMock(spec=HandLandmarksModel),
        static_recognizer=MagicMock(spec=StaticRecognizer),
        dynamic_recognizer=MagicMock(spec=DynamicRecognizer),
        trigger=MagicMock(spec=TriggerInterface),
        recorder=recorder,
    )


def test_import() -> None:
    """Verify GesturePipeline is importable and has expected name."""
    assert GesturePipeline.__name__ == "GesturePipeline"


def test_init_defaults() -> None:
    """Default fields are set correctly after construction."""
    pipe = _make_pipeline()
    assert pipe.tracking_roi is None
    assert pipe.tracking_lost_frames == 0
    assert pipe.max_lost_frames == 15


def test_detect_landmarks_no_hand() -> None:
    """Returns None when no hand is detected."""
    pipe = _make_pipeline()
    pipe._detect_hand_palm = MagicMock(return_value=None)  # type: ignore[method-assign]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = pipe.detect_landmarks(frame)
    assert result is None
    assert pipe.tracking_lost_frames == 1  # incremented


def test_detect_landmarks_via_palm() -> None:
    """Falls back to palm detection when tracking ROI is None."""
    pipe = _make_pipeline()

    fake_landmarks: LandmarkFrame = [(0.1, 0.2, 0.0)] * 21
    pipe._detect_hand_palm = MagicMock(return_value=(0, 0, 100, 100))  # type: ignore[method-assign]
    pipe._run_landmarks_on_roi = MagicMock(return_value=fake_landmarks)  # type: ignore[method-assign]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = pipe.detect_landmarks(frame)
    assert result is not None
    assert len(result) == 21
    assert pipe.tracking_lost_frames == 0


def test_detect_landmarks_tracking_roi_fast_path() -> None:
    """Uses existing tracking ROI when available."""
    pipe = _make_pipeline()
    pipe.tracking_roi = (50, 50, 200, 200)

    fake_landmarks: LandmarkFrame = [(0.3, 0.4, 0.0)] * 21
    pipe._run_landmarks_on_roi = MagicMock(return_value=fake_landmarks)  # type: ignore[method-assign]
    pipe._detect_hand_palm = MagicMock()  # should NOT be called  # type: ignore[method-assign]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = pipe.detect_landmarks(frame)
    assert result is not None
    pipe._detect_hand_palm.assert_not_called()
    assert pipe.tracking_lost_frames == 0


def test_process_frame_returns_landmarks() -> None:
    """process_frame returns the detected landmark frame."""
    pipe = _make_pipeline()

    fake_landmarks: LandmarkFrame = [(0.5, 0.5, 0.0)] * 21
    pipe.detect_landmarks = MagicMock(return_value=fake_landmarks)  # type: ignore[method-assign]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = pipe.process_frame(frame)
    assert result is fake_landmarks


def test_process_frame_records_when_recording() -> None:
    """process_frame feeds landmarks to recorder when actively recording."""
    pipe = _make_pipeline()
    frame: LandmarkFrame = [(0.6, 0.7, 0.0)] * 21
    pipe.detect_landmarks = MagicMock(return_value=frame)  # type: ignore[method-assign]
    pipe.start_recording()
    raw = np.zeros((480, 640, 3), dtype=np.uint8)
    pipe.process_frame(raw)
    assert len(pipe.recorder.buffer) == 1
    assert pipe.recorder.buffer[0] is frame


def test_process_frame_no_hand() -> None:
    """Returns None when no hand is detected."""
    pipe = _make_pipeline()
    pipe.detect_landmarks = MagicMock(return_value=None)  # type: ignore[method-assign]

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = pipe.process_frame(frame)
    assert result is None


def test_start_stop_recording() -> None:
    """Start/stop recording with real recorder returns buffered frames."""
    pipe = _make_pipeline()

    pipe.start_recording()
    assert pipe.recorder.state == RecorderState.RECORDING

    # Feed a frame via process (won't buffer because detect_landmarks returns None)
    pipe.detect_landmarks = MagicMock(return_value=None)  # type: ignore[method-assign]
    raw = np.zeros((480, 640, 3), dtype=np.uint8)
    pipe.process_frame(raw)
    # No landmarks → nothing was buffered
    assert len(pipe.recorder.buffer) == 0

    # Now feed a valid frame
    frame: LandmarkFrame = [(0.8, 0.2, 0.0)] * 21
    pipe.detect_landmarks = MagicMock(return_value=frame)  # type: ignore[method-assign]
    pipe.process_frame(raw)
    assert len(pipe.recorder.buffer) == 1

    frames = pipe.stop_recording()
    assert frames is not None
    assert len(frames) == 1
    assert frames[0] == frame  # value equality (stop_recording copies the buffer)
    assert pipe.recorder.state == RecorderState.IDLE


def test_update_tracking_roi() -> None:
    """_update_tracking_roi adds margin around landmark bounding box."""
    landmarks: LandmarkFrame = [(0.5, 0.5, 0.0)] * 21  # all at center
    roi = GesturePipeline._update_tracking_roi(landmarks, (480, 640))
    y1, x1, y2, x2 = roi
    # Center is (320, 240); margin = max(640, 480) * 0.2 = 128
    # Expected: x1 = 320-128 = 192, x2 = 320+128 = 448, y1 = 240-128 = 112, y2 = 240+128 = 368
    assert x1 == 192
    assert x2 == 448
    assert y1 == 112
    assert y2 == 368
