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
from pathlib import Path
from typing import List, Tuple

script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(script_dir.parent.parent / "free-gesture" / "src"))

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
    # ---- Static golden: template vs. different query --------------------
    # Use frames with genuinely different landmark layouts so normalization
    # doesn't collapse them to the same canonical form.  We perturb specific
    # finger groups (index, ring, pinky) by different amounts — this creates
    # structural variance that survives translation + scale normalization.
    template_frame = _build_frame(0.0, 0.0)

    query_frame: LandmarkFrame = []
    for i in range(21):
        x = 0.1 + i * 0.01
        y = 0.2 + i * 0.005
        if 5 <= i <= 8:     # index finger — bend up-left
            x += 0.012
            y += 0.010
        if 13 <= i <= 16:   # ring finger — bend down-right
            x += 0.006
            y -= 0.008
        if 17 <= i <= 20:   # pinky — spread more
            x += 0.008
            y -= 0.005
        query_frame.append((x, y, 0.0))

    sr = StaticRecognizer(threshold=0.0)
    sr.add_template("golden_static_template", template_frame)

    template_flat: List[float] = []
    query_flat: List[float] = []
    for pt in normalize_frame(template_frame):
        template_flat.extend([pt[0], pt[1]])
    for pt in normalize_frame(query_frame):
        query_flat.extend([pt[0], pt[1]])

    static_score = cosine_similarity(template_flat, query_flat)

    # ---- Dynamic golden: template vs. different query -------------------
    template_seq = _build_sequence(length=10, dx=0.01, dy=0.0)
    query_seq = _build_sequence(length=12, dx=0.01, dy=0.005)

    dr = DynamicRecognizer(threshold=10.0)
    dr.add_template("golden_dynamic_template", template_seq)

    template_motion = _extract_motion_vectors(template_seq, DEFAULT_KEYPOINTS)
    template_motion = _cap_sequence(template_motion, dr.max_frames)
    query_motion = _extract_motion_vectors(query_seq, DEFAULT_KEYPOINTS)
    query_motion = _cap_sequence(query_motion, dr.max_frames)

    dist = _dtw_distance(query_motion, template_motion)
    norm_dist = dist / max(len(query_motion), len(template_motion))

    # ---- Write golden.h --------------------------------------------------
    golden_path = str(script_dir.parent / "tests" / "golden.h")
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
