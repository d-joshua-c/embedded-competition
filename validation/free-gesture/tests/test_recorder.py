"""Tests for gesture_core.recorder."""

from __future__ import annotations

from gesture_core.recorder import GestureMode, GestureRecorder, RecorderPhase


def make_frame():
    return [(0.0, 0.0, 0.0)] * 21


def test_static_recording():
    rec = GestureRecorder()
    rec.start_recording()
    rec.feed_frame(make_frame())
    rec.feed_frame(make_frame())
    result = rec.stop_recording()
    assert result is not None
    assert len(result) == 1


def test_dynamic_recording():
    rec = GestureRecorder()
    rec.toggle_mode()
    assert rec.mode == GestureMode.DYNAMIC
    rec.start_recording()
    rec.feed_frame(make_frame())
    rec.feed_frame(make_frame())
    rec.feed_frame(make_frame())
    result = rec.stop_recording()
    assert result is not None
    assert len(result) == 3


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
    assert rec.state == rec.state.IDLE
    assert rec.buffer == []
    assert rec.last_recorded is None
