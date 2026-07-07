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
        logger.debug("Static best score: %.3f (threshold: %.3f)", best_score, self.threshold)
        return best_name

    def clear(self) -> None:
        self.templates = []


class DynamicRecognizer:
    """Matches dynamic sequences using DTW on resampled normalized frames."""

    def __init__(self, threshold: float = 0.25, target_len: int = DEFAULT_TARGET_LEN):
        self.templates: List[Tuple[str, List[List[float]]]] = []
        self.threshold = threshold
        self.target_len = target_len

    def add_template(self, name: str, sequence: Sequence[LandmarkFrame]) -> None:
        if len(sequence) < 2:
            raise ValueError("dynamic template must contain at least 2 frames")
        normalized = _normalize_sequence(sequence)
        resampled = resample_sequence(normalized, self.target_len)
        self.templates.append((name, [frame_to_list(f) for f in resampled]))

    def recognize(self, sequence: Sequence[LandmarkFrame]) -> Optional[str]:
        if len(sequence) < 2:
            return None
        try:
            normalized = _normalize_sequence(sequence)
            resampled = resample_sequence(normalized, self.target_len)
            live = [frame_to_list(f) for f in resampled]
        except ValueError:
            return None
        best_name = None
        best_distance = float("inf")
        for name, template in self.templates:
            dist = _dtw_distance(live, template)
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
