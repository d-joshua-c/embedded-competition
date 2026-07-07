"""Tests for gesture_core.recognizer."""

from __future__ import annotations

import math

import pytest

from gesture_core.recognizer import (
    DynamicRecognizer,
    StaticRecognizer,
    _dot,
    euclidean_distance,
)

# Landmark 0 = wrist, landmark 9 = middle finger MCP.
# normalize_frame requires non-zero wrist-to-MCP distance, so we keep
# landmark 0 at (0,0,0) and set landmark 9 = (1+ox, oy, 0) so the
# reference scale is always >= 1.  All other landmarks stay at (0,0,0).


def make_frame(offset_x: float, offset_y: float) -> list:
    """Create a LandmarkFrame whose middle-MCP moves with the offset."""
    frame = [(0.0, 0.0, 0.0)] * 21
    frame[9] = (1.0 + offset_x, offset_y, 0.0)
    return frame


def make_motion_frame(wrist_x: float, wrist_y: float) -> list:
    """Create a LandmarkFrame whose wrist is at (wrist_x, wrist_y).

    The middle MCP is kept one unit to the right of the wrist so the hand
    scale is non-zero, which keeps the static recognizer happy if the frame
    is ever passed through normalize_frame.
    """
    frame = [(wrist_x, wrist_y, 0.0)] * 21
    frame[9] = (wrist_x + 1.0, wrist_y, 0.0)
    return frame


# ── StaticRecognizer ────────────────────────────────────────────────────


def test_static_recognizer_self_match():
    rec = StaticRecognizer(threshold=0.95)
    frame = make_frame(0.0, 0.0)
    rec.add_template("a", frame)
    assert rec.recognize(frame) == "a"


def test_static_recognizer_different_posture():
    rec = StaticRecognizer(threshold=0.95)
    rec.add_template("a", make_frame(0.0, 0.0))
    rec.add_template("b", make_frame(10.0, 10.0))
    assert rec.recognize(make_frame(0.0, 0.0)) == "a"
    assert rec.recognize(make_frame(10.0, 10.0)) == "b"


def test_static_recognizer_unknown_returns_none():
    rec = StaticRecognizer(threshold=0.99)
    rec.add_template("a", make_frame(0.0, 0.0))
    # A sufficiently different posture has cosine similarity below threshold
    assert rec.recognize(make_frame(10.0, 10.0)) is None


def test_static_recognizer_clear():
    rec = StaticRecognizer()
    rec.add_template("a", make_frame(0.0, 0.0))
    rec.clear()
    assert rec.recognize(make_frame(0.0, 0.0)) is None


# ── DynamicRecognizer ───────────────────────────────────────────────────


def make_wave(start_x: float, start_y: float, scale: float = 1.0) -> list:
    """Return a horizontal wave trajectory starting at (start_x, start_y)."""
    return [
        make_motion_frame(start_x, start_y),
        make_motion_frame(start_x + 0.1 * scale, start_y + 0.05 * scale),
        make_motion_frame(start_x + 0.3 * scale, start_y),
        make_motion_frame(start_x + 0.5 * scale, start_y - 0.05 * scale),
        make_motion_frame(start_x + 0.7 * scale, start_y),
        make_motion_frame(start_x + 0.5 * scale, start_y + 0.05 * scale),
        make_motion_frame(start_x + 0.3 * scale, start_y),
        make_motion_frame(start_x + 0.1 * scale, start_y - 0.05 * scale),
        make_motion_frame(start_x, start_y),
    ]


def make_circle(start_x: float, start_y: float, radius: float = 0.2) -> list:
    """Return a circular trajectory around (start_x, start_y)."""
    frames = []
    for t in [i * math.pi / 4 for i in range(9)]:
        x = start_x + radius * math.cos(t)
        y = start_y + radius * math.sin(t)
        frames.append(make_motion_frame(x, y))
    return frames


def make_static_sequence(start_x: float, start_y: float) -> list:
    """Return a sequence with no wrist motion."""
    return [make_motion_frame(start_x, start_y)] * 9


def test_dynamic_recognizer_self_match():
    rec = DynamicRecognizer(threshold=1.0)
    seq = make_wave(0.3, 0.5)
    rec.add_template("wave", seq)
    assert rec.recognize(seq) == "wave"


def test_dynamic_recognizer_different_trajectory_no_match():
    """A wave template should not match a circle or static sequence."""
    rec = DynamicRecognizer(threshold=0.5)
    rec.add_template("wave", make_wave(0.3, 0.5))
    assert rec.recognize(make_circle(0.3, 0.5)) is None
    assert rec.recognize(make_static_sequence(0.3, 0.5)) is None


def test_dynamic_recognizer_scale_invariant():
    """The same motion pattern should match at different scales/positions."""
    rec = DynamicRecognizer(threshold=1.0)
    rec.add_template("wave", make_wave(0.3, 0.5, scale=1.0))
    # Same wave but larger and in a different location
    assert rec.recognize(make_wave(0.6, 0.7, scale=2.0)) == "wave"


def test_dynamic_recognizer_selects_best_template():
    rec = DynamicRecognizer(threshold=1.0)
    wave = make_wave(0.3, 0.5)
    circle = make_circle(0.3, 0.5)
    rec.add_template("wave", wave)
    rec.add_template("circle", circle)
    assert rec.recognize(wave) == "wave"
    assert rec.recognize(circle) == "circle"


def test_dynamic_recognizer_short_sequence_returns_none():
    rec = DynamicRecognizer()
    rec.add_template("wave", make_wave(0.3, 0.5))
    assert rec.recognize([make_motion_frame(0.3, 0.5)]) is None


def test_dynamic_recognizer_clear():
    rec = DynamicRecognizer()
    seq = make_wave(0.3, 0.5)
    rec.add_template("wave", seq)
    rec.clear()
    assert rec.recognize(seq) is None


def test_dynamic_add_template_rejects_short_sequence():
    rec = DynamicRecognizer()
    with pytest.raises(ValueError):
        rec.add_template("wave", [make_motion_frame(0.0, 0.0)])


def test_dynamic_recognize_wrong_length_frame_returns_none():
    rec = DynamicRecognizer(threshold=10.0)
    seq = make_wave(0.3, 0.5)
    rec.add_template("wave", seq)
    # A frame with too few landmarks cannot be a valid wrist reading
    bad_seq = [(0.0, 0.0, 0.0)] * 15
    assert rec.recognize([bad_seq, bad_seq]) is None


# ── Shared helpers ───────────────────────────────────────────────────────


def test_static_recognize_degenerate_frame_returns_none():
    rec = StaticRecognizer(threshold=0.85)
    frame = [(0.0, 0.0, 0.0)] * 21
    rec.add_template("a", make_frame(0.0, 0.0))
    assert rec.recognize(frame) is None


def test_static_recognize_no_templates_returns_none():
    rec = StaticRecognizer(threshold=0.85)
    assert rec.recognize(make_frame(0.0, 0.0)) is None


def test_dot_and_euclidean_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        _dot([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        euclidean_distance([1.0, 2.0], [1.0])


def test_static_recognize_wrong_length_frame_returns_none():
    rec = StaticRecognizer(threshold=0.85)
    rec.add_template("a", make_frame(0.0, 0.0))
    short_frame = [(0.0, 0.0, 0.0)] * 15
    assert rec.recognize(short_frame) is None
