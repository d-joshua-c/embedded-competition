"""Palm detection and hand landmark post-processing.

Decodes SSD raw network outputs into detection boxes and maps hand landmarks
from model input space back to the source ROI coordinates.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from hardware_layer.pd_anchors import ANCHOR_NUM, anchors


def decode_palm_detections(
    scores: np.ndarray,
    boxes: np.ndarray,
    score_threshold: float = 0.5,
    scale_factors: Tuple[float, float, float, float] = (
        5.0,
        5.0,
        5.0,
        5.0,
    ),
) -> np.ndarray:
    """Decode SSD raw outputs to detection boxes.

    The palm detection model outputs raw logits for scores (not yet sigmoid)
    and box encodings relative to the predefined SSD anchors. Each anchor
    has a corresponding box encoding: (dx, dy, dw, dh) paired with 14
    additional keypoint offsets (not decoded here).

    Args:
        scores: Raw classifier logits, shape (2016, 1) or (2016,).
        boxes: Box encodings, shape (2016, 18). First 4 values per row
            are (dx, dy, dw, dh); remaining 14 are keypoint offsets used
            for NMS but ignored by this decoder.
        score_threshold: Minimum sigmoid score to keep a candidate.
        scale_factors: Multipliers for (x, y, w, h) box regression terms.
            Defaults to 5.0 matching MediaPipe palm detection convention.

    Returns:
        Array of shape (N, 5) with columns
        [x_min, y_min, x_max, y_max, score] for detections above the
        threshold, sorted by descending score. N is the number of
        candidates passing the threshold.
    """
    # --- Apply sigmoid to raw logit scores ---
    scores = np.asarray(scores, dtype=np.float32)
    # Squeeze trailing dimension if present (2016, 1) → (2016,)
    if scores.ndim > 1 and scores.shape[1] == 1:
        scores = scores[:, 0]
    # Numerically stable sigmoid: clip argument to exp to avoid overflow.
    # exp(88) ≈ 1.65e38 ≅ float32 max, so we clip at 80 for safety.
    neg_scores = np.clip(-scores, None, 80.0)
    prob = 1.0 / (1.0 + np.exp(neg_scores))

    boxes = np.asarray(boxes, dtype=np.float32)

    # Extract box encodings from first 4 columns
    dx = boxes[:, 0]
    dy = boxes[:, 1]
    dw = boxes[:, 2]
    dh = boxes[:, 3]

    # Unpack scale factors
    sx, sy, sw, sh = scale_factors

    # Decode each anchor into a bounding box
    cx = anchors[:, 0] + (dx / sx) * anchors[:, 2]
    cy = anchors[:, 1] + (dy / sy) * anchors[:, 3]
    w = anchors[:, 2] * np.exp(dw / sw)
    h = anchors[:, 3] * np.exp(dh / sh)

    # Convert center-wh to corner format
    x_min = cx - w / 2.0
    y_min = cy - h / 2.0
    x_max = cx + w / 2.0
    y_max = cy + h / 2.0

    # Clamp to [0, 1] to keep coordinates in normalized image space
    x_min = np.clip(x_min, 0.0, 1.0)
    y_min = np.clip(y_min, 0.0, 1.0)
    x_max = np.clip(x_max, 0.0, 1.0)
    y_max = np.clip(y_max, 0.0, 1.0)

    # Threshold by score
    keep = prob >= score_threshold
    if not np.any(keep):
        return np.empty((0, 5), dtype=np.float32)

    # Stack results: [x_min, y_min, x_max, y_max, score]
    detections = np.column_stack(
        [x_min[keep], y_min[keep], x_max[keep], y_max[keep], prob[keep]]
    )

    # Sort descending by score
    order = np.argsort(-detections[:, 4])
    return detections[order]


def _intersection_over_union(
    boxes: np.ndarray, box: np.ndarray
) -> np.ndarray:
    """Compute IoU between *box* (1D, 4) and every row in *boxes* (N, 4).

    Both inputs use [x_min, y_min, x_max, y_max] format.
    Returns array of shape (N,) with IoU values in [0, 1].
    """
    # Intersection coordinates
    inter_xmin = np.maximum(boxes[:, 0], box[0])
    inter_ymin = np.maximum(boxes[:, 1], box[1])
    inter_xmax = np.minimum(boxes[:, 2], box[2])
    inter_ymax = np.minimum(boxes[:, 3], box[3])

    inter_w = np.maximum(0.0, inter_xmax - inter_xmin)
    inter_h = np.maximum(0.0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    # Areas of each box
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    area_box = (box[2] - box[0]) * (box[3] - box[1])

    union_area = area_boxes + area_box - inter_area
    # Guard against division by zero
    iou = np.where(union_area > 0.0, inter_area / union_area, 0.0)
    return iou


def nms_palm_detections(
    detections: np.ndarray,
    iou_threshold: float = 0.3,
    max_num: int = 1,
) -> np.ndarray:
    """Apply greedy Non-Maximum Suppression.

    Iteratively picks the highest-scoring remaining box and suppresses any
    overlapping boxes with IoU above *iou_threshold*. At most *max_num*
    boxes are returned.

    Args:
        detections: Array of shape (N, 5) with
            [x_min, y_min, x_max, y_max, score], pre-sorted or unsorted.
        iou_threshold: IoU threshold above which overlapping boxes are
            suppressed.
        max_num: Maximum number of boxes to return.

    Returns:
        Array of shape (M, 5) with M <= max_num, sorted by descending
        score.
    """
    if len(detections) == 0:
        return detections

    # Work on a copy sorted by score descending
    order = np.argsort(-detections[:, 4])
    dets = detections[order].copy()

    kept: List[int] = []
    while len(dets) > 0 and len(kept) < max_num:
        # Pick the current highest-scoring box
        best = dets[0]
        kept.append(0)

        # Compute IoU with all remaining boxes
        ious = _intersection_over_union(dets[1:], best[:4])
        # Keep boxes with IoU ≤ threshold
        remaining = np.where(ious <= iou_threshold)[0]
        # Shift indices: remaining is in [1:] space, convert to dets space
        dets = dets[1:][remaining]

    return detections[order[kept]]


def decode_hand_landmarks(
    confidence: float,
    landmarks: np.ndarray,
    handedness: float,
    roi_box: np.ndarray,
) -> Tuple[float, np.ndarray, float]:
    """Map hand landmarks from model input space back to the source ROI.

    The hand landmarks model outputs (x, y, z) coordinates in pixel units
    of the 224×224 cropped and resized ROI. This function rescales them
    back to the original image coordinates.

    Args:
        confidence: Hand detection confidence score.
        landmarks: Array of shape (63,) with 21 landmarks stored as
            [x0, y0, z0, x1, y1, z1, ...] in 224×224 pixel coordinates.
        handedness: Handedness score (e.g. 0.0 = left, 1.0 = right).
        roi_box: Source ROI in image coordinates, shape (4,) as
            [x_min, y_min, x_max, y_max].

    Returns:
        Tuple of (confidence, landmarks_in_roi, handedness) where
        landmarks_in_roi has shape (21, 3) with (x, y) mapped to the
        source ROI coordinate space and z copied unchanged.
    """
    landmarks = np.asarray(landmarks, dtype=np.float32)
    roi_box = np.asarray(roi_box, dtype=np.float32)

    # Reshape flat 63-value array into (21, 3)
    lms_21 = landmarks.reshape(21, 3)

    # Normalise 224×224 pixel coords → [0, 1] within the ROI
    norm_x = lms_21[:, 0] / 224.0
    norm_y = lms_21[:, 1] / 224.0

    roi_w = roi_box[2] - roi_box[0]
    roi_h = roi_box[3] - roi_box[1]

    # Scale back to source image coordinates
    roi_x = roi_box[0] + norm_x * roi_w
    roi_y = roi_box[1] + norm_y * roi_h

    # Build output array: z coordinate copied unchanged
    landmarks_in_roi = np.column_stack([roi_x, roi_y, lms_21[:, 2]])

    return float(confidence), landmarks_in_roi, float(handedness)
