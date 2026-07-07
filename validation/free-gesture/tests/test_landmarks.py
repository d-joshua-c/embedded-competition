"""Tests for gesture_core.landmarks."""

from __future__ import annotations

import pytest

from gesture_core.landmarks import (
    bounding_box,
    center,
    distance_between,
    distance_frames,
    frame_from_list,
    frame_to_list,
    normalize_frame,
    resample_frame,
    resample_sequence,
    scale,
)


def _frame():
    return [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)] + [
        (0.0, 0.0, 0.0) for _ in range(18)
    ]


def test_frame_to_list_and_back():
    frame = _frame()
    flat = frame_to_list(frame)
    assert len(flat) == 63
    assert frame_from_list(flat) == frame


def test_bounding_box():
    frame = _frame()
    x_min, y_min, x_max, y_max = bounding_box(frame)
    assert x_min == 0.0
    assert y_min == 0.0
    assert x_max == 1.0
    assert y_max == 1.0


def test_center():
    frame = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)] + [
        (0.0, 0.0, 0.0) for _ in range(18)
    ]
    cx, cy, cz = center(frame)
    # sum_x = 2 over 21 landmarks
    assert cx == pytest.approx(2.0 / 21.0)
    # sum_y = 2 over 21 landmarks
    assert cy == pytest.approx(2.0 / 21.0)
    assert cz == pytest.approx(0.0)


def test_scale():
    frame = [(0.0, 0.0, 0.0)] * 9 + [(3.0, 4.0, 0.0)] + [(0.0, 0.0, 0.0)] * 11
    assert scale(frame) == pytest.approx(5.0)


def test_normalize_frame():
    frame = [(0.0, 0.0, 0.0)] * 9 + [(3.0, 4.0, 0.0)] + [(0.0, 0.0, 0.0)] * 11
    norm = normalize_frame(frame)
    assert len(norm) == 21
    assert norm[0] == (0.0, 0.0, 0.0)
    # (3, 4) / scale=5 → (0.6, 0.8)
    assert norm[9] == pytest.approx((0.6, 0.8, 0.0))
    for x, y, z in norm:
        assert z == 0.0


def test_distance_between():
    assert distance_between((0.0, 0.0, 0.0), (3.0, 4.0, 0.0)) == pytest.approx(5.0)


def test_distance_frames():
    a = [(0.0, 0.0, 0.0)] * 21
    b = [(1.0, 0.0, 0.0)] * 21
    assert distance_frames(a, b) == pytest.approx(1.0)


def test_resample_frame():
    frame = [(0.0, 0.0, 0.0)] * 21
    resampled = resample_frame(frame, 5)
    assert len(resampled) == 5
    assert resampled[0] == frame
    assert resampled[-1] == frame


def test_resample_sequence_up():
    seq = [[(0.0, 0.0, 0.0)] * 21, [(1.0, 0.0, 0.0)] * 21]
    resampled = resample_sequence(seq, 3)
    assert len(resampled) == 3
    assert resampled[0] == [(0.0, 0.0, 0.0)] * 21
    assert resampled[2] == [(1.0, 0.0, 0.0)] * 21


def test_resample_sequence_down():
    seq = [[(float(i), 0.0, 0.0) for _ in range(21)] for i in range(4)]
    resampled = resample_sequence(seq, 2)
    assert len(resampled) == 2
    assert resampled[0] == [(0.0, 0.0, 0.0)] * 21
    assert resampled[1] == [(3.0, 0.0, 0.0)] * 21


def test_resample_sequence_no_change():
    seq = [[(float(i), 0.0, 0.0) for _ in range(21)] for i in range(3)]
    resampled = resample_sequence(seq, 3)
    assert len(resampled) == 3
    assert resampled == seq


def test_normalize_frame_zero_scale_raises():
    frame = [(0.0, 0.0, 0.0)] * 21
    with pytest.raises(ValueError):
        normalize_frame(frame)


def test_center_empty_raises():
    with pytest.raises(ValueError):
        center([])


def test_bounding_box_empty_raises():
    with pytest.raises(ValueError):
        bounding_box([])


def test_scale_empty_raises():
    with pytest.raises(ValueError):
        scale([])


def test_distance_frames_mismatched_lengths_raises():
    a = [(0.0, 0.0, 0.0)] * 21
    b = [(0.0, 0.0, 0.0)] * 10
    with pytest.raises(ValueError):
        distance_frames(a, b)


def test_distance_frames_empty_raises():
    with pytest.raises(ValueError):
        distance_frames([], [])


def test_resample_sequence_target_one_returns_first_frame():
    seq = [[(float(i), 0.0, 0.0) for _ in range(21)] for i in range(3)]
    resampled = resample_sequence(seq, 1)
    assert len(resampled) == 1
    assert resampled[0] == seq[0]


def test_resample_sequence_single_frame_upsample():
    seq = [[(0.0, 0.0, 0.0)] * 21]
    resampled = resample_sequence(seq, 3)
    assert len(resampled) == 3
    assert all(f == seq[0] for f in resampled)


def test_resample_sequence_no_change_is_independent():
    seq = [[(float(i), 0.0, 0.0) for _ in range(21)] for i in range(3)]
    resampled = resample_sequence(seq, 3)
    assert resampled == seq
    # Mutate resampled outer list, verify original unchanged
    resampled[0] = [(99.0, 99.0, 99.0)] * 21
    assert seq[0] != [(99.0, 99.0, 99.0)] * 21


def test_scale_too_short_raises():
    frame = [(0.0, 0.0, 0.0)] * 9
    with pytest.raises(ValueError):
        scale(frame)


def test_normalize_frame_wrong_length_raises():
    frame = [(0.0, 0.0, 0.0)] * 15
    with pytest.raises(ValueError):
        normalize_frame(frame)

