"""Static and dynamic gesture recognizers (portable to C)."""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Sequence, Tuple

from gesture_core.landmarks import (
    LandmarkFrame,
    frame_to_list,
    normalize_frame,
    resample_sequence,
)

DEFAULT_TARGET_LEN = 32

logger = logging.getLogger(__name__)

Point2D = Tuple[float, float]


def _dot(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return sum(x * y for x, y in zip(a, b))


def _norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def cosine_similarity(a: List[float], b: List[float]) -> float:
    denom = _norm(a) * _norm(b)
    if denom < 1e-9:
        return 0.0
    return _dot(a, b) / denom


def euclidean_distance(a: List[float], b: List[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _normalize_sequence(sequence: Sequence[LandmarkFrame]) -> List[LandmarkFrame]:
    """Apply normalize_frame to each frame in a sequence."""
    return [normalize_frame(frame) for frame in sequence]


def _dtw_distance(seq_a: List[List[float]], seq_b: List[List[float]]) -> float:
    """Classic DTW with Euclidean distance."""
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 or m == 0:
        return float("inf")
    prev = [float("inf")] * m
    curr = [float("inf")] * m
    for i in range(n):
        for j in range(m):
            cost = euclidean_distance(seq_a[i], seq_b[j])
            if i == 0 and j == 0:
                curr[j] = cost
            elif i == 0:
                curr[j] = curr[j - 1] + cost
            elif j == 0:
                curr[j] = prev[j] + cost
            else:
                curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, [float("inf")] * m
    return prev[-1]


def _extract_trajectory(
    sequence: Sequence[LandmarkFrame],
) -> List[Point2D]:
    """Extract the wrist (landmark 0) trajectory from a sequence.

    The wrist is a stable anchor point that roughly tracks the hand's
    movement in the frame, making it a good motion signature for dynamic
    gestures.
    """
    from gesture_core.landmarks import NUM_LANDMARKS

    return [
        (frame[0][0], frame[0][1])
        for frame in sequence
        if len(frame) == NUM_LANDMARKS
    ]


def _normalize_trajectory(points: List[Point2D]) -> List[Point2D]:
    """Normalize a 2D trajectory to be translation and scale invariant.

    Steps:
    1. Translate the first point to the origin.
    2. Scale by the total path length so gestures of different sizes
       become comparable.

    If the trajectory has no length (the hand did not move), all points
    collapse to the origin.
    """
    n = len(points)
    if n < 2:
        return [(0.0, 0.0)] * n

    total_length = 0.0
    for i in range(1, n):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        total_length += math.sqrt(dx * dx + dy * dy)

    if total_length < 1e-9:
        return [(0.0, 0.0)] * n

    first_x, first_y = points[0]
    inv_scale = 1.0 / total_length
    return [
        ((x - first_x) * inv_scale, (y - first_y) * inv_scale)
        for x, y in points
    ]


def _resample_points(
    points: List[Point2D],
    target_count: int,
) -> List[Point2D]:
    """Linearly resample a 2D point sequence to *target_count* points."""
    if len(points) == target_count:
        return points[:]
    if target_count == 1:
        return [points[0]]
    if len(points) < 2:
        return [points[0]] * target_count

    result: List[Point2D] = []
    step = (len(points) - 1) / (target_count - 1)
    for i in range(target_count):
        pos = i * step
        idx = int(pos)
        frac = pos - idx
        if idx >= len(points) - 1:
            result.append(points[-1])
        else:
            x0, y0 = points[idx]
            x1, y1 = points[idx + 1]
            result.append((x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)))
    return result


def _points_to_list(points: List[Point2D]) -> List[float]:
    """Flatten a list of 2D points into [x0, y0, x1, y1, ...]."""
    return [coord for x, y in points for coord in (x, y)]


class StaticRecognizer:
    """Matches single-frame postures using cosine similarity."""

    def __init__(self, threshold: float = 0.85):
        self.templates: List[Tuple[str, List[float]]] = []
        self.threshold = threshold

    def add_template(self, name: str, frame: LandmarkFrame) -> None:
        normalized = normalize_frame(frame)
        self.templates.append((name, frame_to_list(normalized)))

    def recognize(self, frame: LandmarkFrame) -> Optional[str]:
        try:
            normalized = normalize_frame(frame)
            flat = frame_to_list(normalized)
        except ValueError:
            return None
        best_name = None
        best_score = self.threshold
        for name, template in self.templates:
            score = cosine_similarity(flat, template)
            if score > best_score:
                best_score = score
                best_name = name
        logger.debug(
            "Static best score: %.3f (threshold: %.3f)", best_score, self.threshold
        )
        return best_name

    def clear(self) -> None:
        self.templates = []


class DynamicRecognizer:
    """Matches dynamic sequences using the wrist trajectory.

    Unlike the static recognizer, which looks at hand pose, the dynamic
    recognizer captures the *motion pattern* of the hand over time. The
    wrist trajectory is extracted, normalized (translation + scale invariant),
    resampled to a fixed length, and compared with DTW.
    """

    def __init__(self, threshold: float = 5.0, target_len: int = DEFAULT_TARGET_LEN):
        self.templates: List[Tuple[str, List[float]]] = []
        self.threshold = threshold
        self.target_len = target_len

    def _extract_features(self, sequence: Sequence[LandmarkFrame]) -> List[float]:
        """Convert a sequence of frames into a flattened trajectory feature."""
        trajectory = _extract_trajectory(sequence)
        if len(trajectory) < 2:
            raise ValueError("sequence must contain at least 2 valid frames")
        normalized = _normalize_trajectory(trajectory)
        resampled = _resample_points(normalized, self.target_len)
        return _points_to_list(resampled)

    def add_template(self, name: str, sequence: Sequence[LandmarkFrame]) -> None:
        if len(sequence) < 2:
            raise ValueError("dynamic template must contain at least 2 frames")
        features = self._extract_features(sequence)
        self.templates.append((name, features))

    def recognize(self, sequence: Sequence[LandmarkFrame]) -> Optional[str]:
        if len(sequence) < 2:
            return None
        try:
            live = self._extract_features(sequence)
        except (ValueError, IndexError):
            return None

        # Reshape flat feature vectors into (target_len, 2) for DTW.
        live_points = [live[i : i + 2] for i in range(0, len(live), 2)]
        best_name = None
        best_distance = float("inf")
        for name, template in self.templates:
            template_points = [template[i : i + 2] for i in range(0, len(template), 2)]
            dist = _dtw_distance(live_points, template_points)
            if dist < best_distance:
                best_distance = dist
                best_name = name
        logger.debug(
            "Dynamic best distance: %.3f (threshold: %.3f)",
            best_distance,
            self.threshold,
        )
        if best_distance <= self.threshold:
            return best_name
        return None

    def clear(self) -> None:
        self.templates = []
