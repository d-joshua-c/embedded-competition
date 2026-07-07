"""Static and dynamic gesture recognizers (portable to C)."""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Sequence, Tuple

from gesture_core.landmarks import (
    LandmarkFrame,
    frame_to_list,
    normalize_frame,
)

DEFAULT_MAX_FRAMES = 60
DEFAULT_KEYPOINTS = [0, 4, 8, 12, 16]  # wrist + 4 fingertips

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


def _extract_motion_vectors(
    sequence: Sequence[LandmarkFrame],
    keypoints: List[int],
) -> List[List[float]]:
    """Extract frame-to-frame (dx, dy) motion vectors for keypoints.

    Each consecutive frame pair produces one vector of length 2*k
    (dx and dy for each keypoint).

    Returns empty list if sequence has fewer than 2 frames.
    """
    n = len(sequence)
    if n < 2:
        return []
    vectors: List[List[float]] = []
    for i in range(1, n):
        prev = sequence[i - 1]
        curr = sequence[i]
        vec: List[float] = []
        for k in keypoints:
            vec.append(float(curr[k][0]) - float(prev[k][0]))
            vec.append(float(curr[k][1]) - float(prev[k][1]))
        vectors.append(vec)
    return vectors


def _cap_sequence(
    sequence: List[List[float]],
    max_frames: int,
) -> List[List[float]]:
    """Downsample to max_frames by dropping evenly. Never interpolate.

    If the sequence is shorter than max_frames, return it unchanged.
    """
    n = len(sequence)
    if n <= max_frames:
        return sequence
    step = n / max_frames
    return [sequence[int(i * step)] for i in range(max_frames)]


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
    """Matches dynamic gesture sequences using motion-vector DTW.

    Frame-to-frame (dx, dy) motion vectors are extracted for a small set
    of keypoints (wrist + 4 fingertips by default). These are translation-
    invariant and encode movement direction. Sequences longer than
    max_frames are evenly downsampled (never interpolated). DTW distance
    is normalized by max(len(a), len(b)) so the threshold is independent
    of recording length.

    Parameters
    ----------
    threshold : float
        Maximum normalized DTW distance for a match.
        Default 0.04 works for 5-keypoint (10-D) motion vectors.
    max_frames : int
        Maximum number of motion-vector frames. Longer sequences are
        downsampled evenly.
    keypoints : list of int, optional
        Landmark indices to track. Default: [0, 4, 8, 12, 16].
    """

    def __init__(
        self,
        threshold: float = 0.04,
        max_frames: int = DEFAULT_MAX_FRAMES,
        keypoints: Optional[List[int]] = None,
    ):
        self.templates: List[Tuple[str, List[List[float]]]] = []
        self.threshold = threshold
        self.max_frames = max_frames
        if keypoints is not None:
            self.keypoints = list(keypoints)
        else:
            self.keypoints = list(DEFAULT_KEYPOINTS)
        self.dim = len(self.keypoints) * 2

    def _extract_features(
        self, sequence: Sequence[LandmarkFrame]
    ) -> List[List[float]]:
        """Convert landmark sequence to capped motion-vector sequence."""
        motion = _extract_motion_vectors(sequence, self.keypoints)
        if len(motion) == 0:
            raise ValueError(
                "sequence must contain at least 2 frames "
                "with valid keypoints"
            )
        return _cap_sequence(motion, self.max_frames)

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

        best_name: Optional[str] = None
        best_dist = float("inf")
        logger.debug(
            "Dynamic recognizing against %d template(s) — dim=%d, "
            "threshold=%.3f, live_frames=%d",
            len(self.templates),
            self.dim,
            self.threshold,
            len(live),
        )
        for name, template in self.templates:
            dist = _dtw_distance(live, template)
            norm = dist / max(len(live), len(template))
            logger.debug(
                "  vs %-12s  raw=%8.3f  norm=%7.4f", name, dist, norm
            )
            if norm < best_dist:
                best_dist = norm
                best_name = name

        logger.debug(
            "Dynamic best norm-dist: %.4f (threshold: %.3f) → %s",
            best_dist,
            self.threshold,
            best_name if best_dist <= self.threshold else None,
        )
        if best_dist <= self.threshold:
            return best_name
        return None

    def clear(self) -> None:
        self.templates = []
