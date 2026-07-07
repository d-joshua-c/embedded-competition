"""Tests for gesture_core.recognizer."""

from __future__ import annotations

import pytest

from gesture_core.recognizer import DynamicRecognizer, StaticRecognizer, _dot, euclidean_distance

# Landmark 0 = wrist, landmark 9 = middle finger MCP.
# normalize_frame requires non-zero wrist-to-MCP distance, so we keep
# landmark 0 at (0,0,0) and set landmark 9 = (1+ox, oy, 0) so the
# reference scale is always >= 1.  All other landmarks stay at (0,0,0).


def make_frame(offset_x: float, offset_y: float) -> list:
    """Create a LandmarkFrame whose middle-MCP moves with the offset."""
    frame = [(0.0, 0.0, 0.0)] * 21
    frame[9] = (1.0 + offset_x, offset_y, 0.0)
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


def test_dynamic_recognizer_self_match():
    rec = DynamicRecognizer(threshold=10.0)
    seq = [make_frame(0.0, 0.0), make_frame(1.0, 1.0), make_frame(2.0, 2.0)]
    rec.add_template("wave", seq)
    assert rec.recognize(seq) == "wave"


def test_dynamic_recognizer_no_match():
    """A different trajectory should not match when distance exceeds threshold."""
    rec = DynamicRecognizer(threshold=0.5)
    template_seq = [
        make_frame(0.0, 0.0),
        make_frame(1.0, 1.0),
        make_frame(2.0, 2.0),
    ]
    # Offset by +10 so DTW distance exceeds the threshold of 0.5
    different_seq = [
        make_frame(10.0, 10.0),
        make_frame(11.0, 11.0),
        make_frame(12.0, 12.0),
    ]
    rec.add_template("wave", template_seq)
    assert rec.recognize(different_seq) is None


def test_dynamic_recognizer_short_sequence_returns_none():
    rec = DynamicRecognizer()
    rec.add_template("wave", [make_frame(0.0, 0.0), make_frame(1.0, 1.0)])
    assert rec.recognize([make_frame(0.0, 0.0)]) is None


def test_dynamic_recognizer_clear():
    rec = DynamicRecognizer()
    seq = [make_frame(0.0, 0.0), make_frame(1.0, 1.0)]
    rec.add_template("wave", seq)
    rec.clear()
    assert rec.recognize(seq) is None


def test_static_recognize_degenerate_frame_returns_none():
    rec = StaticRecognizer(threshold=0.85)
    frame = [(0.0, 0.0, 0.0)] * 21
    rec.add_template("a", make_frame(0.0, 0.0))
    assert rec.recognize(frame) is None


def test_dynamic_recognize_degenerate_sequence_returns_none():
    rec = DynamicRecognizer(threshold=10.0)
    rec.add_template("wave", [make_frame(0.0, 0.0), make_frame(1.0, 1.0)])
    # Query has wrist and MCP coincident => normalize_frame raises ValueError
    degenerate = [(0.0, 0.0, 0.0)] * 21
    assert rec.recognize([degenerate, degenerate]) is None


def test_dynamic_add_template_rejects_short_sequence():
    rec = DynamicRecognizer()
    with pytest.raises(ValueError):
        rec.add_template("wave", [make_frame(0.0, 0.0)])


def test_static_recognize_no_templates_returns_none():
    rec = StaticRecognizer(threshold=0.85)
    assert rec.recognize(make_frame(0.0, 0.0)) is None


def test_dynamic_recognize_selects_best_template():
    rec = DynamicRecognizer(threshold=10.0)
    wave = [make_frame(0.0, 0.0), make_frame(1.0, 1.0), make_frame(2.0, 2.0)]
    circle = [make_frame(0.0, 0.0), make_frame(0.0, 1.0), make_frame(0.0, 0.0)]
    rec.add_template("wave", wave)
    rec.add_template("circle", circle)
    assert rec.recognize(wave) == "wave"
    assert rec.recognize(circle) == "circle"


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


def test_dynamic_recognize_wrong_length_frame_returns_none():
    rec = DynamicRecognizer(threshold=10.0)
    seq = [make_frame(0.0, 0.0), make_frame(1.0, 1.0), make_frame(2.0, 2.0)]
    rec.add_template("wave", seq)
    bad_seq = [(0.0, 0.0, 0.0)] * 15
    assert rec.recognize([bad_seq, bad_seq]) is None

