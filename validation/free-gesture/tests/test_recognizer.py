"""Tests for gesture_core.recognizer."""

from __future__ import annotations

import math

import pytest

from gesture_core.recognizer import (
    DEFAULT_KEYPOINTS,
    DynamicRecognizer,
    StaticRecognizer,
    _cap_sequence,
    _dot,
    _extract_motion_vectors,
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


# ── Motion-sequence helpers for dynamic recognizer tests ────────────────


def make_motion_frame(keypoint_positions: dict) -> list:
    """Create a 21-landmark frame with specified keypoint positions.

    keypoint_positions: dict mapping landmark_index -> (x, y, z).
    All unspecified landmarks are at (0, 0, 0).
    """
    frame = [(0.0, 0.0, 0.0)] * 21
    for idx, (x, y, z) in keypoint_positions.items():
        frame[idx] = (x, y, z)
    return frame


def make_swipe_right_frame(i: int, n_frames: int, y_base: float = 0.5) -> list:
    """Create frame i of an n-frame rightward swipe at y_base.

    Wrist moves from x=0 to x=1. Fingertips trail slightly.
    """
    x = i / (n_frames - 1) if n_frames > 1 else 0.0
    return make_motion_frame({
        0:  (x,       y_base,       0.0),   # wrist
        4:  (x + 0.03, y_base - 0.12, 0.0),  # thumb tip
        8:  (x + 0.04, y_base - 0.18, 0.0),  # index tip
        12: (x + 0.04, y_base - 0.17, 0.0),  # middle tip
        16: (x + 0.03, y_base - 0.15, 0.0),  # ring tip
    })


def make_swipe_right(n_frames: int = 20, y_base: float = 0.5) -> list:
    """Full sequence of frames for a rightward swipe."""
    return [make_swipe_right_frame(i, n_frames, y_base) for i in range(n_frames)]


def make_swipe_up_frame(i: int, n_frames: int, x_base: float = 0.5) -> list:
    """Frame i of an n-frame upward swipe at x_base."""
    y = 1.0 - i / (n_frames - 1) if n_frames > 1 else 0.0
    return make_motion_frame({
        0:  (x_base,       y,       0.0),
        4:  (x_base + 0.03, y - 0.12, 0.0),
        8:  (x_base + 0.04, y - 0.18, 0.0),
        12: (x_base + 0.04, y - 0.17, 0.0),
        16: (x_base + 0.03, y - 0.15, 0.0),
    })


def make_swipe_up(n_frames: int = 20, x_base: float = 0.5) -> list:
    """Full sequence of frames for an upward swipe."""
    return [make_swipe_up_frame(i, n_frames, x_base) for i in range(n_frames)]


def make_circle_frame(i: int, n_frames: int, cx: float = 0.5, cy: float = 0.5,
                      radius: float = 0.2) -> list:
    """Frame i of an n-frame circular motion."""
    angle = 2 * math.pi * i / n_frames
    x = cx + radius * math.cos(angle)
    y = cy + radius * math.sin(angle)
    return make_motion_frame({
        0:  (x,        y,        0.0),
        4:  (x + 0.03, y - 0.12, 0.0),
        8:  (x + 0.04, y - 0.18, 0.0),
        12: (x + 0.04, y - 0.17, 0.0),
        16: (x + 0.03, y - 0.15, 0.0),
    })


def make_circle(n_frames: int = 30, cx: float = 0.5, cy: float = 0.5,
                radius: float = 0.2) -> list:
    """Full sequence of frames for a circular motion."""
    return [make_circle_frame(i, n_frames, cx, cy, radius)
            for i in range(n_frames)]


# ── DynamicRecognizer tests (motion-vector based) ───────────────────────


def test_dynamic_recognizer_self_match():
    """Self-match should always succeed with norm-dist ≈ 0."""
    rec = DynamicRecognizer(threshold=0.04)
    seq = make_swipe_right(20)
    rec.add_template("swipe_right", seq)
    assert rec.recognize(seq) == "swipe_right"


def test_dynamic_recognizer_no_match():
    """Different motions should not match."""
    rec = DynamicRecognizer(threshold=0.04)
    rec.add_template("swipe_right", make_swipe_right(20))
    assert rec.recognize(make_swipe_up(20)) is None


def test_dynamic_recognizer_speed_invariant():
    """Faster version of the same motion should DTW-align and match."""
    rec = DynamicRecognizer(threshold=0.04)
    rec.add_template("swipe_right", make_swipe_right(20))
    # 16 frames = roughly 25% faster (motion vectors still similar norm)
    assert rec.recognize(make_swipe_right(16)) == "swipe_right"


def test_dynamic_recognizer_position_invariant():
    """Same motion at different screen position should match (dx/dy unchanged)."""
    rec = DynamicRecognizer(threshold=0.04)
    rec.add_template("swipe_right", make_swipe_right(20, y_base=0.3))
    assert rec.recognize(make_swipe_right(20, y_base=0.8)) == "swipe_right"


def test_dynamic_recognizer_selects_best_template():
    """Multiple templates: should pick the closest, not any match."""
    rec = DynamicRecognizer(threshold=0.04)
    rec.add_template("swipe_right", make_swipe_right(20))
    rec.add_template("swipe_up", make_swipe_up(20))
    assert rec.recognize(make_swipe_right(20)) == "swipe_right"
    assert rec.recognize(make_swipe_up(20)) == "swipe_up"


def test_dynamic_recognizer_circle():
    """Circular motion should self-match."""
    rec = DynamicRecognizer(threshold=0.04)
    seq = make_circle(30)
    rec.add_template("circle", seq)
    assert rec.recognize(seq) == "circle"


def test_dynamic_recognizer_rejects_short_sequence():
    """Sequences shorter than 2 frames should return None."""
    rec = DynamicRecognizer()
    assert rec.recognize([make_motion_frame({0: (0.0, 0.0, 0.0)})]) is None


def test_dynamic_recognizer_add_template_rejects_short():
    """Templates shorter than 2 frames should raise."""
    rec = DynamicRecognizer()
    with pytest.raises(ValueError):
        rec.add_template("bad", [make_motion_frame({0: (0.0, 0.0, 0.0)})])


def test_dynamic_recognizer_clear():
    """Clear should remove all templates."""
    rec = DynamicRecognizer(threshold=0.04)
    seq = make_swipe_right(20)
    rec.add_template("swipe", seq)
    rec.clear()
    assert rec.recognize(seq) is None


def test_motion_vectors_shape():
    """Motion vectors should have the right shape: (N-1) × 2K."""
    seq = make_swipe_right(5)
    vectors = _extract_motion_vectors(seq, DEFAULT_KEYPOINTS)
    assert len(vectors) == 4  # 5 frames → 4 motion vectors
    assert len(vectors[0]) == 10  # 5 keypoints × 2
    # All motion-in-x should be positive (rightward swipe)
    for i in range(4):
        assert vectors[i][0] > 0  # wrist dx


def test_cap_sequence_noop():
    """When under max_frames, sequence is unchanged."""
    seq = [[float(i)] for i in range(10)]
    capped = _cap_sequence(seq, 60)
    assert len(capped) == 10
    assert capped == seq


def test_cap_sequence_drops():
    """When over max_frames, frames are dropped evenly."""
    seq = [[float(i)] for i in range(100)]
    capped = _cap_sequence(seq, 20)
    assert len(capped) == 20
    # First and last should be preserved
    assert capped[0][0] == 0.0
    # last is around 99 (depending on rounding)
    assert capped[-1][0] >= 95.0


def test_cap_sequence_no_interpolation():
    """Under-cap should never create new frames."""
    seq = [[float(i)] for i in range(5)]
    capped = _cap_sequence(seq, 60)
    assert len(capped) == 5
    # All values should be preserved exactly (not interpolated)
    for i, row in enumerate(capped):
        assert row[0] == float(i)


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
