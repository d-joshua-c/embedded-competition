#!/usr/bin/env python3
"""Generate golden-reference values for C gesture_core tests.

Builds synthetic landmark frames identical to those constructed in the C
golden test (`test_golden.c`), runs them through the Python reference
implementation, and writes the numerical results to `golden.h` so the C
test can assert exact floating-point equality.
"""

from __future__ import annotations

import math
import sys
from typing import List, Tuple

sys.path.insert(0, "validation/free-gesture/src")

from gesture_core.landmarks import normalize_frame, frame_to_list
from gesture_core.recognizer import (
    StaticRecognizer,
    DynamicRecognizer,
    cosine_similarity,
    _dtw_distance,
    _extract_motion_vectors,
    _cap_sequence,
    DEFAULT_KEYPOINTS,
)


# ---------------------------------------------------------------------------
# Synthetic frame builders (must match C _build_frame / _build_sequence)
# ---------------------------------------------------------------------------

LandmarkFrame = List[Tuple[float, float, float]]


def _build_frame(offset_x: float = 0.0, offset_y: float = 0.0) -> LandmarkFrame:
    """21 landmark points — every landmark differs so normalization is non-trivial."""
    frame: LandmarkFrame = []
    for i in range(21):
        x = 0.1 + offset_x + i * 0.01
        y = 0.2 + offset_y + i * 0.005
        frame.append((x, y, 0.0))
    return frame


def _build_sequence(length: int = 10, dx: float = 0.01, dy: float = 0.0) -> List[LandmarkFrame]:
    """Sequence of frames with a constant per-frame offset."""
    return [_build_frame(i * dx, i * dy) for i in range(length)]


# ---------------------------------------------------------------------------
# Helpers to extract (x,y)-only flat vectors, matching C's layout
# ---------------------------------------------------------------------------


def _flatten_xy(frame: LandmarkFrame) -> List[float]:
    """Flatten a normalized frame to 42 floats: [x0, y0, x1, y1, ...]."""
    # Same layout as C: for i in 0..20, t->vector[i*2+0]=norm[i].x, t->vector[i*2+1]=norm[i].y
    flat: List[float] = []
    for pt in frame:
        flat.append(pt[0])
        flat.append(pt[1])
    return flat


def _template_vector_42(frame: LandmarkFrame) -> List[float]:
    """Return the normalized (x,y)-only template vector (42 elements) as C stores it.

    C's static_recognizer_add_template normalizes then stores only (x,y):
        GestureFrame norm;
        gesture_normalize_frame(frame, norm);
        for i in 0..20: t->vector[i*2+0] = norm[i].x; t->vector[i*2+1] = norm[i].y;
    """
    norm = normalize_frame(frame)
    return _flatten_xy(norm)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    # ---- Static golden ---------------------------------------------------
    static_frame = _build_frame()

    # Build a 42-element template vector (matching C layout)
    template_42 = _template_vector_42(static_frame)

    # "Query" vector from the same frame — also 42-element (x,y only)
    query_norm = normalize_frame(static_frame)
    query_42 = _flatten_xy(query_norm)

    static_score = cosine_similarity(template_42, query_42)

    # ---- Dynamic golden --------------------------------------------------
    dynamic_seq = _build_sequence(length=10, dx=0.01, dy=0.0)

    dr = DynamicRecognizer(threshold=10.0)
    dr.add_template("golden_dynamic", dynamic_seq)

    live_motion = _extract_motion_vectors(dynamic_seq, DEFAULT_KEYPOINTS)
    live_motion = _cap_sequence(live_motion, dr.max_frames)

    template_motion = dr.templates[0][1]  # type: ignore
    dist = _dtw_distance(live_motion, template_motion)
    norm_dist = dist / max(len(live_motion), len(template_motion))

    # ---- Write golden.h --------------------------------------------------
    golden_path = "validation/free-gesture-c/tests/golden.h"
    with open(golden_path, "w") as f:
        f.write("#ifndef GESTURE_GOLDEN_H\n")
        f.write("#define GESTURE_GOLDEN_H\n\n")
        f.write(f"#define GOLDEN_STATIC_SCORE {static_score:.8f}f\n")
        f.write(f"#define GOLDEN_DYNAMIC_NORM_DIST {norm_dist:.8f}f\n\n")
        f.write("#endif /* GESTURE_GOLDEN_H */\n")

    print(f"static_score={static_score:.8f}")
    print(f"dynamic_norm_dist={norm_dist:.8f}")
    print(f"Written {golden_path}")


if __name__ == "__main__":
    main()
