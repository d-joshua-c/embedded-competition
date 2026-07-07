"""Tests for gesture_core.recorder."""

from __future__ import annotations

from gesture_core.recorder import (
    GestureMode,
    GestureRecorder,
    RecorderPhase,
    RecorderState,
)


def make_frame():
    return [(0.0, 0.0, 0.0)] * 21


def test_static_recording():
    rec = GestureRecorder()
    rec.start_recording()
    rec.feed_frame([(0.0, 0.0, 0.0)] * 21)
    rec.feed_frame([(1.0, 0.0, 0.0)] * 21)
    result = rec.stop_recording()
    assert result is not None
    assert len(result) == 1
    assert result[0] == [(1.0, 0.0, 0.0)] * 21


def test_dynamic_recording():
    rec = GestureRecorder()
    rec.toggle_mode()
    assert rec.mode == GestureMode.DYNAMIC
    rec.start_recording()
    frame0 = [(0.0, 0.0, 0.0)] * 21
    frame1 = [(1.0, 0.0, 0.0)] * 21
    frame2 = [(2.0, 0.0, 0.0)] * 21
    rec.feed_frame(frame0)
    rec.feed_frame(frame1)
    rec.feed_frame(frame2)
    result = rec.stop_recording()
    assert result is not None
    assert len(result) == 3
    assert result[0] == frame0
    assert result[1] == frame1
    assert result[2] == frame2


def test_toggle_phase():
    rec = GestureRecorder()
    assert rec.phase == RecorderPhase.RECORD
    rec.toggle_phase()
    assert rec.phase == RecorderPhase.RECOGNIZE


def test_stop_without_recording():
    rec = GestureRecorder()
    assert rec.stop_recording() is None


def test_clear():
    rec = GestureRecorder()
    rec.start_recording()
    rec.feed_frame(make_frame())
    rec.clear()
    assert rec.state == RecorderState.IDLE
    assert rec.buffer == []
    assert rec.last_recorded is None


def test_empty_buffer_stop():
    rec = GestureRecorder()
    rec.start_recording()
    result = rec.stop_recording()
    assert result == []
    assert rec.last_recorded == []


def test_start_recording_while_recording_no_op():
    rec = GestureRecorder()
    rec.toggle_mode()  # DYNAMIC — preserves all frames through stop
    rec.start_recording()
    rec.feed_frame(make_frame())
    rec.start_recording()  # must be a no-op
    rec.feed_frame(make_frame())
    result = rec.stop_recording()
    assert result is not None
    assert len(result) == 2  # both frames survive → guard worked
