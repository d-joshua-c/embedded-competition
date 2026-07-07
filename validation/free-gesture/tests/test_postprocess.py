"""Tests for hardware_layer.postprocess — unit tests with mock tensors.

No camera, TFLite, or model files required. All tests use synthetic
numpy arrays to verify anchor decoding, NMS, and landmark remapping.
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware_layer.pd_anchors import ANCHOR_NUM, anchors
from hardware_layer.postprocess import (
    decode_hand_landmarks,
    decode_palm_detections,
    nms_palm_detections,
)


class TestAnchors:
    """pd_anchors module contract."""

    def test_anchors_count_and_shape(self):
        assert ANCHOR_NUM == 2016
        assert anchors.shape == (2016, 4)
        assert anchors.min() >= 0.0
        assert anchors.max() <= 1.0


class TestDecodePalmDetections:
    """decode_palm_detections behaviour."""

    def test_empty_when_all_scores_low(self):
        """All logits far below the sigmoid threshold → no detections."""
        scores = np.full((ANCHOR_NUM, 1), -1e6, dtype=np.float32)
        boxes = np.zeros((ANCHOR_NUM, 18), dtype=np.float32)
        detections = decode_palm_detections(scores, boxes, score_threshold=0.5)
        assert detections.shape == (0, 5)

    def test_finds_high_score(self):
        """A single high logit at anchor 0 produces one valid detection."""
        scores = np.full((ANCHOR_NUM, 1), -1e6, dtype=np.float32)
        scores[0, 0] = 10.0  # sigmoid ≈ 0.99995
        boxes = np.zeros((ANCHOR_NUM, 18), dtype=np.float32)
        # Small positive offsets from the anchor centre
        boxes[0, 0] = 0.1  # dx
        boxes[0, 1] = 0.1  # dy
        boxes[0, 2] = 0.5  # dw
        boxes[0, 3] = 0.5  # dh

        detections = decode_palm_detections(scores, boxes, score_threshold=0.5)

        assert detections.shape[0] >= 1
        assert detections[0, 4] > 0.99  # near-certain score
        # All bounding-box coordinates should be in [0, 1]
        assert np.all(detections[0, :4] >= 0.0) and np.all(
            detections[0, :4] <= 1.0
        )

    def test_scores_use_sigmoid(self):
        """Raw logit -1.0 should map to sigmoid ≈ 0.269, below threshold."""
        scores = np.full((ANCHOR_NUM, 1), -1.0, dtype=np.float32)
        boxes = np.zeros((ANCHOR_NUM, 18), dtype=np.float32)
        detections = decode_palm_detections(scores, boxes, score_threshold=0.5)
        assert detections.shape == (0, 5)

    def test_score_at_boundary(self):
        """Sigmoid(0) = 0.5 → exactly at threshold, should be kept."""
        scores = np.zeros((ANCHOR_NUM, 1), dtype=np.float32)
        boxes = np.zeros((ANCHOR_NUM, 18), dtype=np.float32)
        detections = decode_palm_detections(scores, boxes, score_threshold=0.5)
        assert detections.shape[0] == ANCHOR_NUM  # all kept (score == 0.5)

    def test_returns_sorted_by_score(self):
        """Returned detections must be in descending score order."""
        scores = np.full((ANCHOR_NUM, 1), -1e6, dtype=np.float32)
        scores[0, 0] = 5.0
        scores[1, 0] = 3.0
        scores[2, 0] = 4.0
        boxes = np.zeros((ANCHOR_NUM, 18), dtype=np.float32)
        detections = decode_palm_detections(scores, boxes, score_threshold=0.5)
        assert detections.shape[0] == 3
        # Scores should be descending
        assert detections[0, 4] > detections[1, 4] > detections[2, 4]

    def test_box_decoding_formula(self):
        """With dx=dy=dw=dh=0, decoded box equals anchor 0 (clamped)."""
        scores = np.full((ANCHOR_NUM, 1), -1e6, dtype=np.float32)
        scores[0, 0] = 10.0
        boxes = np.zeros((ANCHOR_NUM, 18), dtype=np.float32)

        detections = decode_palm_detections(scores, boxes, score_threshold=0.5)
        a = anchors[0]
        x_min = np.clip(a[0] - a[2] / 2.0, 0.0, 1.0)
        y_min = np.clip(a[1] - a[3] / 2.0, 0.0, 1.0)
        x_max = np.clip(a[0] + a[2] / 2.0, 0.0, 1.0)
        y_max = np.clip(a[1] + a[3] / 2.0, 0.0, 1.0)

        assert detections[0, 0] == pytest.approx(x_min, abs=1e-5)
        assert detections[0, 1] == pytest.approx(y_min, abs=1e-5)
        assert detections[0, 2] == pytest.approx(x_max, abs=1e-5)
        assert detections[0, 3] == pytest.approx(y_max, abs=1e-5)


class TestNMS:
    """Non-Maximum Suppression behaviour."""

    def test_keeps_best_of_overlapping(self):
        """Two identical boxes → NMS with max_num=1 keeps the higher score."""
        dets = np.array(
            [
                [0.0, 0.0, 0.5, 0.5, 0.9],
                [0.0, 0.0, 0.5, 0.5, 0.7],
            ],
            dtype=np.float32,
        )
        kept = nms_palm_detections(dets, iou_threshold=0.3, max_num=1)
        assert kept.shape[0] == 1
        assert kept[0, 4] == pytest.approx(0.9)

    def test_keeps_non_overlapping(self):
        """Two disjoint boxes → both kept despite max_num=2."""
        dets = np.array(
            [
                [0.0, 0.0, 0.2, 0.2, 0.9],
                [0.7, 0.7, 0.9, 0.9, 0.8],
            ],
            dtype=np.float32,
        )
        kept = nms_palm_detections(dets, iou_threshold=0.3, max_num=2)
        assert kept.shape[0] == 2
        assert kept[0, 4] == pytest.approx(0.9)
        assert kept[1, 4] == pytest.approx(0.8)
        assert not np.array_equal(kept[0], kept[1])

    def test_respects_max_num(self):
        """NMS returns at most max_num boxes even if all pass IoU."""
        # Three disjoint boxes — all pass IoU check, but max_num=2 caps output
        dets = np.array(
            [
                [0.0, 0.0, 0.2, 0.2, 0.9],
                [0.3, 0.3, 0.5, 0.5, 0.8],
                [0.6, 0.6, 0.8, 0.8, 0.7],
            ],
            dtype=np.float32,
        )
        kept = nms_palm_detections(dets, iou_threshold=0.3, max_num=2)
        assert kept.shape[0] == 2
        assert kept[0, 4] == pytest.approx(0.9)
        assert kept[1, 4] == pytest.approx(0.8)
        assert not np.array_equal(kept[0], kept[1])

    def test_max_num_three_returns_three_distinct(self):
        """Three non-overlapping boxes → all three kept with max_num=3."""
        dets = np.array(
            [
                [0.0, 0.0, 0.2, 0.2, 0.9],
                [0.7, 0.7, 0.9, 0.9, 0.8],
                [0.0, 0.7, 0.2, 0.9, 0.7],
            ],
            dtype=np.float32,
        )
        kept = nms_palm_detections(dets, iou_threshold=0.3, max_num=3)
        assert kept.shape[0] == 3
        assert kept[0, 4] == pytest.approx(0.9)
        assert kept[1, 4] == pytest.approx(0.8)
        assert kept[2, 4] == pytest.approx(0.7)
        for i in range(2):
            for j in range(i + 1, 3):
                assert not np.array_equal(kept[i], kept[j])

    def test_empty_input(self):
        """Empty array → empty output."""
        dets = np.empty((0, 5), dtype=np.float32)
        kept = nms_palm_detections(dets)
        assert kept.shape == (0, 5)


class TestDecodeHandLandmarks:
    """decode_hand_landmarks coordinate remapping."""

    def test_maps_to_roi(self):
        """Landmark (0,0) → top-left of ROI, (224,224) → bottom-right."""
        confidence = 0.95
        handedness = 0.8
        landmarks = np.zeros(63, dtype=np.float32)
        # Landmark 0 at top-left of 224×224 crop
        landmarks[0] = 0.0
        landmarks[1] = 0.0
        landmarks[2] = 0.5
        # Landmark 1 at bottom-right of 224×224 crop
        landmarks[3] = 224.0
        landmarks[4] = 224.0
        landmarks[5] = 0.5

        roi_box = np.array([10.0, 20.0, 110.0, 120.0], dtype=np.float32)

        conf, lms, hand = decode_hand_landmarks(
            confidence, landmarks, handedness, roi_box
        )

        assert conf == confidence
        assert hand == handedness
        assert lms.shape == (21, 3)

        # Landmark 0 → ROI top-left corner
        assert lms[0, 0] == pytest.approx(roi_box[0])
        assert lms[0, 1] == pytest.approx(roi_box[1])
        assert lms[0, 2] == pytest.approx(0.5)

        # Landmark 1 → ROI bottom-right corner
        assert lms[1, 0] == pytest.approx(roi_box[2])
        assert lms[1, 1] == pytest.approx(roi_box[3])
        assert lms[1, 2] == pytest.approx(0.5)

    def test_output_shape(self):
        """Output landmarks always (21, 3) regardless of input position."""
        landmarks = np.arange(63, dtype=np.float32)
        roi_box = np.array([0.0, 0.0, 100.0, 100.0], dtype=np.float32)
        _, lms, _ = decode_hand_landmarks(0.9, landmarks, 0.5, roi_box)
        assert lms.shape == (21, 3)
