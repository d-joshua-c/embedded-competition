"""Hand landmark normalization utilities.

All operations work on plain Python lists of floats so the same logic can be
ported directly to the STM32 C implementation. A "landmark frame" is a list
of 21 tuples: [(x, y, z), ...].
"""

from __future__ import annotations

import math
from typing import List, Tuple

Point3D = Tuple[float, float, float]
LandmarkFrame = List[Point3D]

# --- Constants -----------------------------------------------------------

WRIST_INDEX = 0        # MediaPipe landmark 0
MIDDLE_MCP_INDEX = 9   # MediaPipe landmark 9

NUM_LANDMARKS = 21

# --- Conversion ----------------------------------------------------------


def frame_to_list(frame: LandmarkFrame) -> List[float]:
    """Flatten a landmark frame into a 63-element list [x0,y0,z0,...]."""
    result: List[float] = []
    for pt in frame:
        result.append(pt[0])
        result.append(pt[1])
        result.append(pt[2])
    return result


def frame_from_list(values: List[float]) -> LandmarkFrame:
    """Reshape a 63-element list into a landmark frame."""
    assert len(values) == NUM_LANDMARKS * 3, (
        f"Expected {NUM_LANDMARKS * 3} values, got {len(values)}"
    )
    frame: LandmarkFrame = []
    for i in range(NUM_LANDMARKS):
        idx = i * 3
        frame.append((values[idx], values[idx + 1], values[idx + 2]))
    return frame


# --- Geometry helpers ----------------------------------------------------


def bounding_box(
    frame: LandmarkFrame,
) -> Tuple[float, float, float, float]:
    """Return axis-aligned bounding box [x_min, y_min, x_max, y_max] of frame."""
    x_vals = [pt[0] for pt in frame]
    y_vals = [pt[1] for pt in frame]
    return (min(x_vals), min(y_vals), max(x_vals), max(y_vals))


def center(frame: LandmarkFrame) -> Tuple[float, float, float]:
    """Return the centroid (x, y, z) of all landmarks in the frame."""
    n = len(frame)
    if n == 0:
        return (0.0, 0.0, 0.0)
    sx = sy = sz = 0.0
    for pt in frame:
        sx += pt[0]
        sy += pt[1]
        sz += pt[2]
    return (sx / n, sy / n, sz / n)


def scale(frame: LandmarkFrame) -> float:
    """Return a characteristic scale of the frame.

    Use the Euclidean distance from the wrist (landmark 0) to the middle
    finger MCP (landmark 9). This is a stable reference length for hand size.
    """
    return distance_between(frame[WRIST_INDEX], frame[MIDDLE_MCP_INDEX])


# --- Normalization -------------------------------------------------------


def normalize_frame(frame: LandmarkFrame) -> LandmarkFrame:
    """Normalize a frame to a canonical pose.

    Translate so the wrist is at the origin, scale so the wrist -> middle-MCP
    distance is 1.0, and discard z for the normalized 2D representation.

    Returns a list of 21 (x, y, 0.0) tuples. If the reference scale is zero,
    raise ValueError.
    """
    ref_scale = scale(frame)
    if ref_scale == 0.0:
        raise ValueError(
            "Cannot normalize frame: wrist-to-MCP distance is zero "
            "(landmarks 0 and 9 are coincident)"
        )

    wx, wy, _ = frame[WRIST_INDEX]
    inv_scale = 1.0 / ref_scale

    norm: LandmarkFrame = []
    for pt in frame:
        nx = (pt[0] - wx) * inv_scale
        ny = (pt[1] - wy) * inv_scale
        norm.append((nx, ny, 0.0))
    return norm


# --- Distance metrics ----------------------------------------------------


def distance_between(a: Point3D, b: Point3D) -> float:
    """Euclidean distance between two 3D points."""
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def distance_frames(a: LandmarkFrame, b: LandmarkFrame) -> float:
    """Root-mean-square distance between two normalized frames.

    Computes sqrt(mean(sum of squared Euclidean distances between corresponding
    landmarks)). Both frames are expected to be normalized already.
    """
    assert len(a) == len(b), "Frames must have the same number of landmarks"
    n = len(a)
    sum_sq = 0.0
    for pa, pb in zip(a, b):
        d = distance_between(pa, pb)
        sum_sq += d * d
    return math.sqrt(sum_sq / n)


# --- Resampling (static) -------------------------------------------------


def resample_frame(
    frame: LandmarkFrame,
    target_count: int,
) -> List[LandmarkFrame]:
    """Resample a single-frame static gesture to target_count landmarks.

    For a static gesture, this simply duplicates the frame target_count times.
    """
    return [frame[:] for _ in range(target_count)]


# --- Resampling (dynamic) ------------------------------------------------
# Note: this module keeps `resample_sequence` NumPy-free so it can be ported
# directly to C.  The algorithm picks *target_count* evenly-spaced positions
# along the original sequence and linearly interpolates between the two
# nearest original frames at each position.


def _lerp_frame(
    a: LandmarkFrame,
    b: LandmarkFrame,
    t: float,
) -> LandmarkFrame:
    """Linearly interpolate between two frames (t in [0, 1])."""
    result: LandmarkFrame = []
    for pa, pb in zip(a, b):
        result.append((
            pa[0] + t * (pb[0] - pa[0]),
            pa[1] + t * (pb[1] - pa[1]),
            pa[2] + t * (pb[2] - pa[2]),
        ))
    return result


def resample_sequence(
    sequence: List[LandmarkFrame],
    target_count: int,
) -> List[LandmarkFrame]:
    """Resample a dynamic gesture sequence to a fixed number of frames.

    Use simple linear interpolation along each landmark coordinate:
    - If the sequence has fewer than target_count frames, insert interpolated
      frames between existing ones to reach target_count.
    - If the sequence has more than target_count frames, drop frames evenly.
    - If the sequence has exactly target_count frames, return a copy.

    Do not use NumPy. Work with plain Python lists and floats.
    """
    n = len(sequence)
    if n == 0:
        return []
    if n == target_count:
        # Deep-copy each frame so callers can mutate freely.
        return [f[:] for f in sequence]

    # Pick target_count evenly-spaced positions in [0, n - 1].
    step = (n - 1) / (target_count - 1) if target_count > 1 else 0.0
    positions = [i * step for i in range(target_count)]

    result: List[LandmarkFrame] = []
    for pos in positions:
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        t = pos - lo
        if t < 1e-12:
            result.append(sequence[lo][:])  # exact original frame
        else:
            result.append(_lerp_frame(sequence[lo], sequence[hi], t))
    return result
