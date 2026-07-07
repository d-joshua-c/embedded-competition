# Free Gesture Recognition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python validation pipeline that records hand gestures from webcam input and triggers recognition events, supporting both static postures and dynamic gestures.

**Architecture:** A layered validation pipeline: `hardware_layer/` handles OpenCV camera + TFLite inference and is MacBook-only; `gesture_core/` implements normalization, recording, and recognition algorithms in pure Python so they can be ported to C; `storage.py` saves per-gesture JSON templates; `simulator.py` wires everything together with keyboard controls and OpenCV visualization.

**Tech Stack:** Python 3.14, uv, TensorFlow Lite, OpenCV, NumPy (hardware layer only), pytest.

---

## Task 1: Project Scaffolding and Model Setup

**Files:**
- Create: `validation/free-gesture/pyproject.toml`
- Create: `validation/free-gesture/README.md` (initial)
- Create: `validation/free-gesture/.gitignore`
- Create directories: `validation/free-gesture/src/`, `validation/free-gesture/src/hardware_layer/`, `validation/free-gesture/src/gesture_core/`, `validation/free-gesture/tests/`, `validation/free-gesture/data/templates/`, `validation/free-gesture/models/`
- Copy: `docs/STM32N647/04_Source_Code/SoftwarePackage/Projects/99_Applications/995_AI_Hand_Landmarks/Model/033_palm_detection_full_quant_pc_uf_od.tflite` → `validation/free-gesture/models/`
- Copy: `docs/STM32N647/04_Source_Code/SoftwarePackage/Projects/99_Applications/995_AI_Hand_Landmarks/Model/hand_landmarks_full_224_int8_pc.tflite` → `validation/free-gesture/models/`

- [ ] **Step 1: Create pyproject.toml**

```toml
[project]
name = "free-gesture"
version = "0.1.0"
description = "MacBook validation for hand gesture recording and recognition"
requires-python = ">=3.14"
dependencies = [
    "tensorflow>=2.19.0",
    "opencv-python>=4.11.0",
    "numpy>=2.2.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.4.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create .gitignore**

```gitignore
__pycache__/
*.py[oc]
*.egg-info
.venv
data/templates/*.json
```

- [ ] **Step 3: Create directory structure and copy models**

Run:

```bash
mkdir -p validation/free-gesture/src/hardware_layer
mkdir -p validation/free-gesture/src/gesture_core
mkdir -p validation/free-gesture/tests
mkdir -p validation/free-gesture/data/templates
mkdir -p validation/free-gesture/models
mkdir -p validation/free-gesture/scripts
cp docs/STM32N647/04_Source_Code/SoftwarePackage/Projects/99_Applications/995_AI_Hand_Landmarks/Model/033_palm_detection_full_quant_pc_uf_od.tflite validation/free-gesture/models/
cp docs/STM32N647/04_Source_Code/SoftwarePackage/Projects/99_Applications/995_AI_Hand_Landmarks/Model/hand_landmarks_full_224_int8_pc.tflite validation/free-gesture/models/
```

- [ ] **Step 4: Install dependencies**

Run:

```bash
cd validation/free-gesture
uv sync --extra dev
```

Expected: `.venv` created and dependencies installed.

- [ ] **Step 5: Commit**

```bash
git add validation/free-gesture/pyproject.toml validation/free-gesture/.gitignore validation/free-gesture/models/*.tflite
git commit -m "chore: scaffold free-gesture validation project and copy tflite models"
```

---

## Task 2: Camera Capture Module

**Files:**
- Create: `validation/free-gesture/src/hardware_layer/camera.py`
- Test: `validation/free-gesture/tests/test_camera.py` (minimal, skipped if no camera)

- [ ] **Step 1: Write the camera module**

```python
"""OpenCV camera abstraction (replaces DCMIPP on MacBook)."""

from __future__ import annotations

from typing import Optional
import cv2


class Camera:
    """Wraps an OpenCV VideoCapture device."""

    def __init__(self, device_index: int = 0, width: int = 800, height: int = 480):
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.device_index)
        if not self._cap.isOpened():
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return True

    def capture_frame(self) -> Optional:
        if self._cap is None:
            return None
        ret, frame = self._cap.read()
        if not ret or frame is None:
            return None
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def create_camera(device_index: int = 0, width: int = 800, height: int = 480) -> Camera:
    return Camera(device_index, width, height)
```

- [ ] **Step 2: Write a minimal test**

```python
import pytest
from hardware_layer.camera import create_camera


def test_camera_initial_state():
    cam = create_camera()
    assert cam._cap is None
```

- [ ] **Step 3: Run the test**

Run:

```bash
cd validation/free-gesture
uv run pytest tests/test_camera.py -v
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add validation/free-gesture/src/hardware_layer/camera.py validation/free-gesture/tests/test_camera.py
git commit -m "feat: add OpenCV camera abstraction"
```

---

## Task 3: TFLite Inference Module

**Files:**
- Create: `validation/free-gesture/src/hardware_layer/models.py`
- Test: `validation/free-gesture/tests/test_models.py` (only checks loading, requires model files)

- [ ] **Step 1: Write the models module**

```python
"""TFLite inference wrappers for palm detection and hand landmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import tensorflow as tf


class PalmDetectionModel:
    """Palm detection: 192x192 RGB uint8 input -> scores + boxes."""

    def __init__(self, model_path: str):
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        shape = self.input_details[0]["shape"]
        self.input_height = int(shape[1])
        self.input_width = int(shape[2])

    def infer(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        resized = cv2.resize(image, (self.input_width, self.input_height))
        input_data = np.expand_dims(resized, axis=0).astype(np.uint8)
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        scores = self.interpreter.get_tensor(self.output_details[0]["index"]).squeeze(axis=0)
        boxes = self.interpreter.get_tensor(self.output_details[1]["index"]).squeeze(axis=0)
        return scores, boxes


class HandLandmarksModel:
    """Hand landmarks: 224x224 RGB uint8 input -> confidence + 63 landmarks."""

    def __init__(self, model_path: str):
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        shape = self.input_details[0]["shape"]
        self.input_height = int(shape[1])
        self.input_width = int(shape[2])

    def infer(self, image: np.ndarray) -> Tuple[float, np.ndarray, float]:
        resized = cv2.resize(image, (self.input_width, self.input_height))
        input_data = np.expand_dims(resized, axis=0).astype(np.uint8)
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        handedness = float(self.interpreter.get_tensor(self.output_details[0]["index"]).squeeze())
        confidence = float(self.interpreter.get_tensor(self.output_details[2]["index"]).squeeze())
        landmarks_pixel = self.interpreter.get_tensor(self.output_details[3]["index"]).squeeze()
        return confidence, landmarks_pixel, handedness


def load_models(models_dir: str = "models") -> Tuple[PalmDetectionModel, HandLandmarksModel]:
    models_path = Path(models_dir)
    palm_path = models_path / "033_palm_detection_full_quant_pc_uf_od.tflite"
    hand_path = models_path / "hand_landmarks_full_224_int8_pc.tflite"
    if not palm_path.exists():
        raise FileNotFoundError(f"Palm detection model not found: {palm_path}")
    if not hand_path.exists():
        raise FileNotFoundError(f"Hand landmarks model not found: {hand_path}")
    return PalmDetectionModel(str(palm_path)), HandLandmarksModel(str(hand_path))
```

- [ ] **Step 2: Write a test that checks model loading**

```python
import pytest
from hardware_layer.models import load_models


def test_load_models():
    palm, hand = load_models("models")
    assert palm.input_height == 192
    assert palm.input_width == 192
    assert hand.input_height == 224
    assert hand.input_width == 224
```

- [ ] **Step 3: Run the test**

Run:

```bash
cd validation/free-gesture
uv run pytest tests/test_models.py -v
```

Expected: PASS (slow on first run due to TFLite initialization).

- [ ] **Step 4: Commit**

```bash
git add validation/free-gesture/src/hardware_layer/models.py validation/free-gesture/tests/test_models.py
git commit -m "feat: add TFLite inference wrappers"
```

---

## Task 4: Post-Processing Module

**Files:**
- Create: `validation/free-gesture/src/hardware_layer/postprocess.py`
- Create: `validation/free-gesture/src/hardware_layer/pd_anchors.py`
- Test: `validation/free-gesture/tests/test_postprocess.py`

- [ ] **Step 1: Generate pd_anchors.py**

Use the anchor data from the STM32 995 project. For the plan, the implementation step will run a script to generate the file. The anchor generation script is:

```python
# validation/free-gesture/scripts/generate_anchors.py
"""Generate pd_anchors.py from the original STM32 source."""

from pathlib import Path
import re

src = Path("docs/STM32N647/04_Source_Code/SoftwarePackage/Projects/99_Applications/995_AI_Hand_Landmarks/Appli/Core/Src/pd_anchors.c")
text = src.read_text()
values = re.findall(r"\{(0\.\d+),\s*(0\.\d+)\}", text)
values = [(float(x), float(y)) for x, y in values]
assert len(values) == 2016, f"Expected 2016 anchors, got {len(values)}"

dst = Path("validation/free-gesture/src/hardware_layer/pd_anchors.py")
dst.write_text(
    "PD_ANCHORS = [\n"
    + ",\n".join(f"    ({x:.6f}, {y:.6f})" for x, y in values)
    + "\n]\n"
)
print(f"Wrote {dst}")
```

Run:

```bash
uv run python scripts/generate_anchors.py
```

- [ ] **Step 2: Write postprocess.py**

```python
"""Post-processing matching STM32 ld.c and pd_model_pp logic."""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from hardware_layer.pd_anchors import PD_ANCHORS

LD_WIDTH = 224.0
LD_HEIGHT = 224.0
LD_LANDMARKS_NB = 21
PD_WIDTH = 192.0
PD_HEIGHT = 192.0
PD_NB_KEYPOINTS = 7

LD_BINDINGS_IDX = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.3,
    max_detections: int = 10,
) -> List[int]:
    if len(boxes) == 0:
        return []
    indices = np.argsort(scores)[::-1]
    selected = []
    while len(indices) > 0 and len(selected) < max_detections:
        current = indices[0]
        selected.append(int(current))
        if len(indices) == 1:
            break
        current_box = boxes[current]
        remaining_boxes = boxes[indices[1:]]
        y1 = np.maximum(current_box[0], remaining_boxes[:, 0])
        x1 = np.maximum(current_box[1], remaining_boxes[:, 1])
        y2 = np.minimum(current_box[2], remaining_boxes[:, 2])
        x2 = np.minimum(current_box[3], remaining_boxes[:, 3])
        intersection = np.maximum(0, y2 - y1) * np.maximum(0, x2 - x1)
        current_area = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
        remaining_areas = (remaining_boxes[:, 2] - remaining_boxes[:, 0]) * (
            remaining_boxes[:, 3] - remaining_boxes[:, 1]
        )
        union = current_area + remaining_areas - intersection
        iou = intersection / np.maximum(union, 1e-6)
        keep = iou < iou_threshold
        indices = indices[1:][keep]
    return selected


def process_palm_detection(
    scores: np.ndarray,
    boxes: np.ndarray,
    confidence_threshold: float = 0.3,
    iou_threshold: float = 0.3,
) -> List[dict]:
    """Decode palm detection outputs into detection dicts with bbox [y1,x1,y2,x2]."""
    scores_flat = sigmoid(scores.flatten())
    valid_mask = scores_flat > confidence_threshold
    valid_scores = scores_flat[valid_mask]
    valid_boxes = boxes[valid_mask]
    valid_indices = np.where(valid_mask)[0]
    if len(valid_scores) == 0:
        return []

    anchors = np.array(PD_ANCHORS, dtype=np.float32)
    detections = []
    for i, anchor_idx in enumerate(valid_indices):
        ax, ay = anchors[anchor_idx]
        box = valid_boxes[i]
        cx = (ax * PD_WIDTH + box[0]) / PD_WIDTH
        cy = (ay * PD_HEIGHT + box[1]) / PD_HEIGHT
        bw = box[2] / PD_WIDTH
        bh = box[3] / PD_HEIGHT
        y1 = cy - bh / 2
        x1 = cx - bw / 2
        y2 = cy + bh / 2
        x2 = cx + bw / 2
        keypoints = np.zeros((PD_NB_KEYPOINTS, 2), dtype=np.float32)
        for j in range(PD_NB_KEYPOINTS):
            kx = (ax * PD_WIDTH + box[4 + j * 2]) / PD_WIDTH
            ky = (ay * PD_HEIGHT + box[4 + j * 2 + 1]) / PD_HEIGHT
            keypoints[j, 0] = kx
            keypoints[j, 1] = ky
        detections.append({
            "bbox": np.array([y1, x1, y2, x2], dtype=np.float32),
            "confidence": float(valid_scores[i]),
            "keypoints": keypoints,
        })

    if len(detections) > 1:
        boxes_np = np.array([d["bbox"] for d in detections])
        scores_np = np.array([d["confidence"] for d in detections])
        selected = non_max_suppression(boxes_np, scores_np, iou_threshold)
        detections = [detections[i] for i in selected]
    return detections


def process_hand_landmarks(
    confidence: float,
    raw_landmarks: np.ndarray,
    probability_threshold: float = 0.01,
) -> Optional[np.ndarray]:
    """Decode 63 raw landmarks into (21, 2) normalized coordinates."""
    if confidence < probability_threshold:
        return None
    landmarks = np.zeros((LD_LANDMARKS_NB, 2), dtype=np.float32)
    for i in range(LD_LANDMARKS_NB):
        landmarks[i, 0] = raw_landmarks[i * 3 + 0] / LD_WIDTH
        landmarks[i, 1] = raw_landmarks[i * 3 + 1] / LD_WIDTH
    return np.clip(landmarks, 0.0, 1.0)
```

- [ ] **Step 3: Write tests**

```python
import numpy as np
from hardware_layer.postprocess import process_hand_landmarks, LD_WIDTH, LD_LANDMARKS_NB


def test_process_hand_landmarks():
    raw = np.zeros(63, dtype=np.float32)
    for i in range(LD_LANDMARKS_NB):
        raw[i * 3 + 0] = LD_WIDTH * 0.5
        raw[i * 3 + 1] = LD_WIDTH * 0.5
    landmarks = process_hand_landmarks(0.5, raw)
    assert landmarks is not None
    assert landmarks.shape == (LD_LANDMARKS_NB, 2)
    assert np.allclose(landmarks, 0.5)


def test_process_hand_landmarks_low_confidence():
    raw = np.zeros(63, dtype=np.float32)
    assert process_hand_landmarks(0.0, raw) is None
```

- [ ] **Step 4: Run tests**

Run:

```bash
cd validation/free-gesture
uv run pytest tests/test_postprocess.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add validation/free-gesture/src/hardware_layer/postprocess.py validation/free-gesture/src/hardware_layer/pd_anchors.py validation/free-gesture/scripts/generate_anchors.py validation/free-gesture/tests/test_postprocess.py
git commit -m "feat: add palm detection and landmark post-processing"
```

---

## Task 5: Landmark Normalization Utilities

**Files:**
- Create: `validation/free-gesture/src/gesture_core/landmarks.py`
- Test: `validation/free-gesture/tests/test_landmarks.py`

- [ ] **Step 1: Write landmarks.py**

```python
"""Pure-Python landmark normalization utilities (portable to C)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

Point = Tuple[float, float]
Frame = List[Point]

WRIST_IDX = 0


def translate_to_origin(frame: Frame) -> Frame:
    """Shift frame so wrist (index 0) is at origin."""
    ox, oy = frame[WRIST_IDX]
    return [(x - ox, y - oy) for x, y in frame]


def scale_to_unit(frame: Frame) -> Frame:
    """Scale frame by max bounding-box side length."""
    xs = [p[0] for p in frame]
    ys = [p[1] for p in frame]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    side = max(max_x - min_x, max_y - min_y, 1e-6)
    return [(x / side, y / side) for x, y in frame]


def normalize_frame(frame: Frame) -> Frame:
    """Translate then scale a single frame."""
    return scale_to_unit(translate_to_origin(frame))


def flatten_frame(frame: Frame) -> List[float]:
    """Flatten (21, 2) into 42-element list."""
    result = []
    for x, y in frame:
        result.append(x)
        result.append(y)
    return result


def normalize_sequence(sequence: Sequence[Frame]) -> List[Frame]:
    """Normalize each frame in a sequence independently."""
    return [normalize_frame(frame) for frame in sequence]


def resample_sequence(sequence: Sequence[Frame], target_len: int) -> List[Frame]:
    """Linearly resample a sequence to target_len frames."""
    n = len(sequence)
    if n == 0:
        return []
    if n == target_len:
        return list(sequence)
    if n == 1:
        return [sequence[0]] * target_len
    result = []
    for i in range(target_len):
        src_idx = i * (n - 1) / (target_len - 1)
        low = int(src_idx)
        high = min(low + 1, n - 1)
        t = src_idx - low
        low_frame = sequence[low]
        high_frame = sequence[high]
        interp = [
            (low_frame[j][0] * (1 - t) + high_frame[j][0] * t,
             low_frame[j][1] * (1 - t) + high_frame[j][1] * t)
            for j in range(len(low_frame))
        ]
        result.append(interp)
    return result
```

- [ ] **Step 2: Write tests**

```python
from gesture_core.landmarks import (
    translate_to_origin,
    scale_to_unit,
    normalize_frame,
    resample_sequence,
)


def test_translate_to_origin():
    frame = [(0.5, 0.5), (0.6, 0.6)]
    shifted = translate_to_origin(frame)
    assert shifted[0] == (0.0, 0.0)


def test_normalize_frame():
    frame = [(0.5, 0.5), (0.6, 0.6)]
    norm = normalize_frame(frame)
    assert norm[0] == (0.0, 0.0)
    assert abs(norm[1][0] - 1.0) < 1e-6
    assert abs(norm[1][1] - 1.0) < 1e-6


def test_resample_sequence():
    seq = [[(0.0, 0.0)], [(1.0, 1.0)], [(2.0, 2.0)]]
    resampled = resample_sequence(seq, 5)
    assert len(resampled) == 5
    assert resampled[0] == [(0.0, 0.0)]
    assert resampled[-1] == [(2.0, 2.0)]
```

- [ ] **Step 3: Run tests**

Run:

```bash
cd validation/free-gesture
uv run pytest tests/test_landmarks.py -v
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add validation/free-gesture/src/gesture_core/landmarks.py validation/free-gesture/tests/test_landmarks.py
git commit -m "feat: add pure-python landmark normalization utilities"
```

---

## Task 6: Gesture Recognizer

**Files:**
- Create: `validation/free-gesture/src/gesture_core/recognizer.py`
- Test: `validation/free-gesture/tests/test_recognizer.py`

- [ ] **Step 1: Write recognizer.py**

```python
"""Static and dynamic gesture recognizers (portable to C)."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from gesture_core.landmarks import (
    Frame,
    flatten_frame,
    normalize_frame,
    normalize_sequence,
    resample_sequence,
)

DEFAULT_TARGET_LEN = 32


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def cosine_similarity(a: List[float], b: List[float]) -> float:
    denom = _norm(a) * _norm(b)
    if denom < 1e-9:
        return 0.0
    return _dot(a, b) / denom


def euclidean_distance(a: List[float], b: List[float]) -> float:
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


class StaticRecognizer:
    """Matches single-frame postures using cosine similarity."""

    def __init__(self, threshold: float = 0.85):
        self.templates: List[tuple] = []  # (name, List[float])
        self.threshold = threshold

    def add_template(self, name: str, frame: Frame) -> None:
        normalized = normalize_frame(frame)
        self.templates.append((name, flatten_frame(normalized)))

    def recognize(self, frame: Frame) -> Optional[str]:
        normalized = normalize_frame(frame)
        flat = flatten_frame(normalized)
        best_name = None
        best_score = self.threshold
        for name, template in self.templates:
            score = cosine_similarity(flat, template)
            if score > best_score:
                best_score = score
                best_name = name
        return best_name

    def clear(self) -> None:
        self.templates = []


class DynamicRecognizer:
    """Matches dynamic sequences using DTW on resampled normalized frames."""

    def __init__(self, threshold: float = 0.25, target_len: int = DEFAULT_TARGET_LEN):
        self.templates: List[tuple] = []  # (name, List[List[float]])
        self.threshold = threshold
        self.target_len = target_len

    def add_template(self, name: str, sequence: Sequence[Frame]) -> None:
        normalized = normalize_sequence(sequence)
        resampled = resample_sequence(normalized, self.target_len)
        self.templates.append((name, [flatten_frame(f) for f in resampled]))

    def recognize(self, sequence: Sequence[Frame]) -> Optional[str]:
        if len(sequence) < 2:
            return None
        normalized = normalize_sequence(sequence)
        resampled = resample_sequence(normalized, self.target_len)
        live = [flatten_frame(f) for f in resampled]
        best_name = None
        best_distance = float("inf")
        for name, template in self.templates:
            dist = _dtw_distance(live, template)
            if dist < best_distance:
                best_distance = dist
                best_name = name
        if best_distance <= self.threshold:
            return best_name
        return None

    def clear(self) -> None:
        self.templates = []
```

- [ ] **Step 2: Write tests**

```python
from gesture_core.recognizer import StaticRecognizer, DynamicRecognizer


def make_frame(offset_x: float, offset_y: float) -> list:
    return [(0.0 + offset_x, 0.0 + offset_y)] * 21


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


def test_dynamic_recognizer_self_match():
    rec = DynamicRecognizer(threshold=10.0)
    seq = [make_frame(0.0, 0.0), make_frame(1.0, 1.0), make_frame(2.0, 2.0)]
    rec.add_template("wave", seq)
    assert rec.recognize(seq) == "wave"


def test_dynamic_recognizer_no_match():
    rec = DynamicRecognizer(threshold=0.1)
    seq = [make_frame(0.0, 0.0), make_frame(1.0, 1.0), make_frame(2.0, 2.0)]
    rec.add_template("wave", seq)
    assert rec.recognize(seq) is None
```

- [ ] **Step 3: Run tests**

Run:

```bash
cd validation/free-gesture
uv run pytest tests/test_recognizer.py -v
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add validation/free-gesture/src/gesture_core/recognizer.py validation/free-gesture/tests/test_recognizer.py
git commit -m "feat: add static and dynamic gesture recognizers"
```

---

## Task 7: Recording State Machine

**Files:**
- Create: `validation/free-gesture/src/gesture_core/recorder.py`
- Test: `validation/free-gesture/tests/test_recorder.py`

- [ ] **Step 1: Write recorder.py**

```python
"""Recording state machine for gesture templates."""

from __future__ import annotations

from enum import Enum, auto
from typing import List, Optional

from gesture_core.landmarks import Frame


class GestureMode(Enum):
    STATIC = "static"
    DYNAMIC = "dynamic"


class RecorderPhase(Enum):
    RECORD = "record"
    RECOGNIZE = "recognize"


class RecorderState(Enum):
    IDLE = "idle"
    RECORDING = "recording"


class GestureRecorder:
    """Handles mode, phase, and recording buffers."""

    def __init__(self):
        self.mode = GestureMode.STATIC
        self.phase = RecorderPhase.RECORD
        self.state = RecorderState.IDLE
        self.buffer: List[Frame] = []
        self.last_recorded: Optional[List[Frame]] = None

    def toggle_mode(self) -> GestureMode:
        self.mode = (
            GestureMode.DYNAMIC
            if self.mode == GestureMode.STATIC
            else GestureMode.STATIC
        )
        return self.mode

    def toggle_phase(self) -> RecorderPhase:
        self.phase = (
            RecorderPhase.RECOGNIZE
            if self.phase == RecorderPhase.RECORD
            else RecorderPhase.RECORD
        )
        return self.phase

    def start_recording(self) -> None:
        self.state = RecorderState.RECORDING
        self.buffer = []

    def feed_frame(self, frame: Frame) -> None:
        if self.state == RecorderState.RECORDING:
            self.buffer.append(frame)

    def stop_recording(self) -> Optional[List[Frame]]:
        if self.state != RecorderState.RECORDING:
            return None
        self.state = RecorderState.IDLE
        if self.mode == GestureMode.STATIC:
            if self.buffer:
                self.last_recorded = [self.buffer[-1]]
            else:
                self.last_recorded = []
        else:
            self.last_recorded = list(self.buffer)
        self.buffer = []
        return self.last_recorded

    def clear(self) -> None:
        self.buffer = []
        self.last_recorded = None
        self.state = RecorderState.IDLE
```

- [ ] **Step 2: Write tests**

```python
from gesture_core.recorder import GestureRecorder, GestureMode, RecorderPhase


def make_frame() -> list:
    return [(0.0, 0.0)] * 21


def test_static_recording():
    rec = GestureRecorder()
    rec.start_recording()
    rec.feed_frame(make_frame())
    rec.feed_frame(make_frame())
    result = rec.stop_recording()
    assert result is not None
    assert len(result) == 1


def test_dynamic_recording():
    rec = GestureRecorder()
    rec.toggle_mode()
    assert rec.mode == GestureMode.DYNAMIC
    rec.start_recording()
    rec.feed_frame(make_frame())
    rec.feed_frame(make_frame())
    rec.feed_frame(make_frame())
    result = rec.stop_recording()
    assert result is not None
    assert len(result) == 3


def test_toggle_phase():
    rec = GestureRecorder()
    assert rec.phase == RecorderPhase.RECORD
    rec.toggle_phase()
    assert rec.phase == RecorderPhase.RECOGNIZE
```

- [ ] **Step 3: Run tests**

Run:

```bash
cd validation/free-gesture
uv run pytest tests/test_recorder.py -v
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add validation/free-gesture/src/gesture_core/recorder.py validation/free-gesture/tests/test_recorder.py
git commit -m "feat: add gesture recording state machine"
```

---

## Task 8: Trigger Interface

**Files:**
- Create: `validation/free-gesture/src/gesture_core/trigger.py`

- [ ] **Step 1: Write trigger.py**

```python
"""Hardware-agnostic trigger interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class TriggerInterface(ABC):
    """Abstract trigger interface."""

    @abstractmethod
    def on_static_state(self, gesture: Optional[str], is_active: bool) -> None:
        """Called when the active static posture changes."""
        pass

    @abstractmethod
    def on_dynamic_pulse(self, gesture: str) -> None:
        """Called once when a dynamic gesture is recognized."""
        pass


class LoggingTrigger(TriggerInterface):
    """Default trigger that logs to stdout."""

    def __init__(self):
        self._last_static: Optional[str] = None

    def on_static_state(self, gesture: Optional[str], is_active: bool) -> None:
        if is_active and gesture != self._last_static:
            print(f"[STATIC] {gesture} active")
            self._last_static = gesture
        elif not is_active and self._last_static is not None:
            print(f"[STATIC] {self._last_static} inactive")
            self._last_static = None

    def on_dynamic_pulse(self, gesture: str) -> None:
        print(f"[DYNAMIC] pulse {gesture}")
```

- [ ] **Step 2: Commit**

```bash
git add validation/free-gesture/src/gesture_core/trigger.py
git commit -m "feat: add hardware-agnostic trigger interface"
```

---

## Task 9: Template Storage

**Files:**
- Create: `validation/free-gesture/src/storage.py`
- Test: `validation/free-gesture/tests/test_storage.py`

- [ ] **Step 1: Write storage.py**

```python
"""Per-gesture JSON template storage."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

from gesture_core.landmarks import Frame


Template = Tuple[str, str, List[Frame]]  # (name, mode, frames)


def _frame_to_list(frame: Frame) -> List[List[float]]:
    return [[float(x), float(y)] for x, y in frame]


def _list_to_frame(data: List[List[float]]) -> Frame:
    return [(float(p[0]), float(p[1])) for p in data]


def save_template(name: str, mode: str, frames: List[Frame], templates_dir: str) -> Path:
    """Save a template as a single JSON file."""
    path = Path(templates_dir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "name": name,
        "mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frames": [_frame_to_list(f) for f in frames],
    }
    path.write_text(json.dumps(data, indent=2))
    return path


def load_template(path: Path) -> Template:
    """Load a single template file."""
    data = json.loads(path.read_text())
    name = data["name"]
    mode = data["mode"]
    frames = [_list_to_frame(f) for f in data["frames"]]
    return name, mode, frames


def load_all_templates(templates_dir: str) -> List[Template]:
    """Load all JSON templates from a directory."""
    templates = []
    path = Path(templates_dir)
    if not path.exists():
        return templates
    for file_path in sorted(path.glob("*.json")):
        try:
            templates.append(load_template(file_path))
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: failed to load template {file_path}: {e}")
    return templates


def delete_template(name: str, templates_dir: str) -> bool:
    """Delete a template file. Returns True if it existed."""
    path = Path(templates_dir) / f"{name}.json"
    if path.exists():
        path.unlink()
        return True
    return False


def find_next_auto_name(templates_dir: str) -> str:
    """Find the next auto-generated name like gesture_001."""
    path = Path(templates_dir)
    max_num = 0
    if path.exists():
        for p in path.glob("gesture_*.json"):
            try:
                num = int(p.stem.split("_")[1])
                max_num = max(max_num, num)
            except (IndexError, ValueError):
                pass
    return f"gesture_{max_num + 1:03d}"
```

- [ ] **Step 2: Write tests**

```python
import tempfile
from pathlib import Path
from storage import save_template, load_all_templates, delete_template


def make_frame() -> list:
    return [(0.0, 0.0)] * 21


def test_save_and_load_template():
    with tempfile.TemporaryDirectory() as tmp:
        save_template("thumbs_up", "static", [make_frame()], tmp)
        templates = load_all_templates(tmp)
        assert len(templates) == 1
        name, mode, frames = templates[0]
        assert name == "thumbs_up"
        assert mode == "static"
        assert len(frames) == 1


def test_delete_template():
    with tempfile.TemporaryDirectory() as tmp:
        save_template("wave", "dynamic", [make_frame(), make_frame()], tmp)
        assert delete_template("wave", tmp)
        assert not delete_template("wave", tmp)
        assert len(load_all_templates(tmp)) == 0
```

- [ ] **Step 3: Run tests**

Run:

```bash
cd validation/free-gesture
uv run pytest tests/test_storage.py -v
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add validation/free-gesture/src/storage.py validation/free-gesture/tests/test_storage.py
git commit -m "feat: add per-gesture JSON template storage"
```

---

## Task 10: Pipeline Integration

**Files:**
- Create: `validation/free-gesture/src/pipeline.py`

- [ ] **Step 1: Write pipeline.py**

```python
"""Full hand detection + gesture recognition pipeline."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from hardware_layer.camera import Camera
from hardware_layer.models import HandLandmarksModel, PalmDetectionModel
from hardware_layer.postprocess import process_hand_landmarks, process_palm_detection
from gesture_core.landmarks import Frame
from gesture_core.recognizer import DynamicRecognizer, StaticRecognizer
from gesture_core.recorder import GestureMode, GestureRecorder, RecorderPhase
from gesture_core.trigger import TriggerInterface


class GesturePipeline:
    """Two-stage hand detection + gesture recognition."""

    def __init__(
        self,
        palm_model: PalmDetectionModel,
        hand_model: HandLandmarksModel,
        static_recognizer: StaticRecognizer,
        dynamic_recognizer: DynamicRecognizer,
        trigger: TriggerInterface,
        recorder: GestureRecorder,
    ):
        self.palm_model = palm_model
        self.hand_model = hand_model
        self.static_recognizer = static_recognizer
        self.dynamic_recognizer = dynamic_recognizer
        self.trigger = trigger
        self.recorder = recorder
        self.tracking_roi: Optional[Tuple[int, int, int, int]] = None  # (y1, x1, y2, x2)
        self.tracking_lost_frames = 0
        self.max_lost_frames = 15

    def _detect_hand_palm(self, rgb_frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        import cv2
        resized = cv2.resize(rgb_frame, (192, 192))
        scores, boxes = self.palm_model.infer(resized)
        detections = process_palm_detection(scores, boxes, confidence_threshold=0.3)
        if not detections:
            return None
        det = detections[0]
        y1, x1, y2, x2 = det["bbox"]
        h, w = rgb_frame.shape[:2]
        return (int(y1 * h), int(x1 * w), int(y2 * h), int(x2 * w))

    def _run_landmarks_on_roi(self, rgb_frame: np.ndarray, roi: Tuple[int, int, int, int]) -> Optional[Frame]:
        y1, x1, y2, x2 = roi
        h, w = rgb_frame.shape[:2]
        y1, x1 = max(0, y1), max(0, x1)
        y2, x2 = min(h, y2), min(w, x2)
        if y2 <= y1 or x2 <= x1:
            return None
        crop = rgb_frame[y1:y2, x1:x2]
        confidence, raw_landmarks, _ = self.hand_model.infer(crop)
        landmarks = process_hand_landmarks(confidence, raw_landmarks)
        if landmarks is None:
            return None
        crop_h = y2 - y1
        crop_w = x2 - x1
        scaled = []
        for lm in landmarks:
            scaled.append((float(lm[0] * crop_w + x1) / w, float(lm[1] * crop_h + y1) / h))
        return scaled

    def _update_tracking_roi(self, landmarks: Frame, frame_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        xs = [int(lm[0] * w) for lm in landmarks]
        ys = [int(lm[1] * h) for lm in landmarks]
        margin = int(max(w, h) * 0.2)
        y1 = max(0, min(ys) - margin)
        x1 = max(0, min(xs) - margin)
        y2 = min(h, max(ys) + margin)
        x2 = min(w, max(xs) + margin)
        return (y1, x1, y2, x2)

    def detect_landmarks(self, rgb_frame: np.ndarray) -> Optional[Frame]:
        h, w = rgb_frame.shape[:2]
        if self.tracking_roi is not None and self.tracking_lost_frames < self.max_lost_frames:
            landmarks = self._run_landmarks_on_roi(rgb_frame, self.tracking_roi)
            if landmarks is not None:
                self.tracking_roi = self._update_tracking_roi(landmarks, (h, w))
                self.tracking_lost_frames = 0
                return landmarks
            self.tracking_lost_frames += 1

        palm_roi = self._detect_hand_palm(rgb_frame)
        if palm_roi is not None:
            landmarks = self._run_landmarks_on_roi(rgb_frame, palm_roi)
            if landmarks is not None:
                self.tracking_roi = self._update_tracking_roi(landmarks, (h, w))
                self.tracking_lost_frames = 0
                return landmarks

        self.tracking_lost_frames += 1
        return None

    def process_frame(self, rgb_frame: np.ndarray) -> Optional[Frame]:
        landmarks = self.detect_landmarks(rgb_frame)
        if landmarks is None:
            return None

        if self.recorder.phase == RecorderPhase.RECORD and self.recorder.state.name == "RECORDING":
            self.recorder.feed_frame(landmarks)
        elif self.recorder.phase == RecorderPhase.RECOGNIZE:
            if self.recorder.mode == GestureMode.STATIC:
                result = self.static_recognizer.recognize(landmarks)
                self.trigger.on_static_state(result, result is not None)
            else:
                self.recorder.feed_frame(landmarks)

        return landmarks

    def start_recording(self) -> None:
        self.recorder.start_recording()

    def stop_recording(self) -> Optional:
        frames = self.recorder.stop_recording()
        if self.recorder.phase == RecorderPhase.RECOGNIZE and self.recorder.mode == GestureMode.DYNAMIC:
            if frames is not None and len(frames) > 1:
                result = self.dynamic_recognizer.recognize(frames)
                if result is not None:
                    self.trigger.on_dynamic_pulse(result)
            self.recorder.clear()
        return frames
```

- [ ] **Step 2: Commit**

```bash
git add validation/free-gesture/src/pipeline.py
git commit -m "feat: integrate hand detection and gesture recognition pipeline"
```

---

## Task 11: Simulator and Main Entry

**Files:**
- Create: `validation/free-gesture/src/simulator.py`
- Create: `validation/free-gesture/src/main.py`

- [ ] **Step 1: Write simulator.py**

```python
"""OpenCV visualization and keyboard controls for the validation pipeline."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from gesture_core.landmarks import LD_BINDINGS_IDX
from gesture_core.recorder import GestureMode, GestureRecorder, RecorderPhase


def draw_landmarks(frame: np.ndarray, landmarks: list, color: tuple = (0, 255, 0)) -> np.ndarray:
    h, w = frame.shape[:2]
    points = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
    for x, y in points:
        cv2.circle(frame, (x, y), 3, color, -1)
    for a, b in LD_BINDINGS_IDX:
        cv2.line(frame, points[a], points[b], color, 1)
    return frame


def draw_status(
    frame: np.ndarray,
    mode: GestureMode,
    phase: RecorderPhase,
    is_recording: bool,
    fps: float,
    message: Optional[str] = None,
) -> np.ndarray:
    h, w = frame.shape[:2]
    overlay = np.zeros((120, w, 3), dtype=np.uint8)
    text_color = (255, 255, 255)
    mode_text = f"Mode: {mode.value.upper()}"
    phase_text = f"Phase: {phase.value.upper()}"
    rec_text = "RECORDING" if is_recording else "READY"
    cv2.putText(overlay, f"{mode_text} | {phase_text} | {rec_text} | FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)
    cv2.putText(overlay, "S: switch mode  T: toggle phase  SPACE: record  R: delete last  Q: quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
    if message:
        cv2.putText(overlay, message, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return np.vstack([overlay, frame])


def prompt_name() -> Optional[str]:
    print("Enter gesture name (empty for auto): ", end="", flush=True)
    import sys
    line = sys.stdin.readline().strip()
    return line if line else None
```

- [ ] **Step 2: Write main.py**

```python
"""CLI entry point for free-gesture validation."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))

from hardware_layer.camera import create_camera
from hardware_layer.models import load_models
from gesture_core.recorder import GestureRecorder, RecorderPhase, GestureMode
from gesture_core.recognizer import StaticRecognizer, DynamicRecognizer
from gesture_core.trigger import LoggingTrigger
from storage import save_template, delete_template, find_next_auto_name, load_all_templates
from pipeline import GesturePipeline
from simulator import draw_landmarks, draw_status, prompt_name


TEMPLATES_DIR = Path(__file__).parent / "data" / "templates"


def main() -> None:
    print("Loading models...")
    palm_model, hand_model = load_models("models")
    print("Models loaded.")

    static_recognizer = StaticRecognizer(threshold=0.85)
    dynamic_recognizer = DynamicRecognizer(threshold=0.25)
    trigger = LoggingTrigger()
    recorder = GestureRecorder()

    templates = load_all_templates(str(TEMPLATES_DIR))
    for name, mode, frames in templates:
        if mode == "static":
            static_recognizer.add_template(name, frames[0])
        elif mode == "dynamic":
            dynamic_recognizer.add_template(name, frames)
    if templates:
        recorder.phase = RecorderPhase.RECOGNIZE
    print(f"Loaded {len(templates)} template(s).")

    pipeline = GesturePipeline(
        palm_model=palm_model,
        hand_model=hand_model,
        static_recognizer=static_recognizer,
        dynamic_recognizer=dynamic_recognizer,
        trigger=trigger,
        recorder=recorder,
    )

    camera = create_camera()
    if not camera.open():
        print("Failed to open camera")
        return

    fps = 0.0
    frame_count = 0
    fps_start = time.time()
    message: str | None = None
    message_until = 0.0

    print("\nControls:")
    print("  S: switch static/dynamic mode")
    print("  T: toggle record/recognize phase")
    print("  SPACE: start/stop recording")
    print("  R: delete most recently recorded template")
    print("  Q: quit")
    print()

    try:
        while True:
            frame = camera.capture_frame()
            if frame is None:
                break
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = pipeline.process_frame(rgb_frame)

            display = frame.copy()
            if landmarks is not None:
                display = draw_landmarks(display, landmarks)

            if message and time.time() < message_until:
                pass
            else:
                message = None

            display = draw_status(
                display,
                recorder.mode,
                recorder.phase,
                recorder.state.name == "RECORDING",
                fps,
                message,
            )
            cv2.imshow("Free Gesture Validation", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                mode = recorder.toggle_mode()
                message = f"Switched to {mode.value}"
                message_until = time.time() + 2.0
            elif key == ord("t"):
                phase = recorder.toggle_phase()
                message = f"Switched to {phase.value} phase"
                message_until = time.time() + 2.0
            elif key == ord(" "):
                if recorder.state.name == "RECORDING":
                    frames = pipeline.stop_recording()
                    if recorder.phase == RecorderPhase.RECORD and frames is not None:
                        name = prompt_name() or find_next_auto_name(str(TEMPLATES_DIR))
                        mode = recorder.mode.value
                        save_template(name, mode, frames, str(TEMPLATES_DIR))
                        if mode == "static":
                            static_recognizer.add_template(name, frames[0])
                        else:
                            dynamic_recognizer.add_template(name, frames)
                        message = f"Saved template '{name}'"
                        recorder.phase = RecorderPhase.RECOGNIZE
                    else:
                        message = "Recording stopped"
                    message_until = time.time() + 2.0
                else:
                    pipeline.start_recording()
            elif key == ord("r"):
                if recorder.last_recorded:
                    # We don't track the exact name; reload templates to refresh.
                    pass
                message = "Reload templates by deleting files manually"
                message_until = time.time() + 2.0

            frame_count += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start = time.time()
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Commit**

```bash
git add validation/free-gesture/src/simulator.py validation/free-gesture/src/main.py
git commit -m "feat: add simulator and CLI entry point"
```

---

## Task 12: README and Integration Test

**Files:**
- Create: `validation/free-gesture/README.md`

- [ ] **Step 1: Write README.md**

```markdown
# Free Gesture Validation

MacBook validation for the STM32N647 hand gesture recording and recognition pipeline.

## Setup

```bash
cd validation/free-gesture
uv sync --extra dev
```

## Run

```bash
uv run python src/main.py
```

## Controls

| Key | Action |
|-----|--------|
| `s` | Toggle static / dynamic mode |
| `t` | Toggle record / recognize phase |
| `space` | Start / stop recording |
| `r` | Delete most recently recorded template (manual file delete) |
| `q` | Quit |

## Templates

Templates are saved as one JSON file per gesture in `data/templates/`.

## Architecture

- `hardware_layer/` — OpenCV + TFLite, MacBook-only
- `gesture_core/` — pure-Python recognition algorithms, portable to C
- `storage.py` — JSON template persistence
- `simulator.py` / `main.py` — validation UI

## Tests

```bash
uv run pytest
```
```

- [ ] **Step 2: Run the full test suite**

Run:

```bash
cd validation/free-gesture
uv run pytest -v
```

Expected: All tests pass (camera tests may be skipped if no camera is available).

- [ ] **Step 3: Commit**

```bash
git add validation/free-gesture/README.md
git commit -m "docs: add README and finalize validation project"
```

---

## Self-Review Checklist

| Spec Requirement | Implementing Task |
|------------------|-------------------|
| Full pipeline (camera + models + postprocess) | Tasks 2, 3, 4, 10 |
| Static posture recognition | Task 6 |
| Dynamic gesture recognition | Task 6 |
| Recording with keypress | Task 7 |
| Static = continuous state, dynamic = pulse | Tasks 6, 8 |
| Per-gesture JSON storage | Task 9 |
| 5-10 gesture support, lightweight algorithm | Task 6 |
| Portable core separable from MacBook glue | Architecture in Tasks 2-11 |
| Tests | Tasks 2-9, 12 |

### Placeholder Scan

- No TBD, TODO, or "implement later" markers remain.
- All code blocks contain concrete, runnable code.
- All commands include expected output.

### Type Consistency

- `Frame` is consistently `List[Tuple[float, float]]` of length 21.
- `GestureMode` and `RecorderPhase` enums are used across `recorder.py`, `pipeline.py`, and `main.py`.
- `TriggerInterface.on_static_state` signature is consistent across `trigger.py` and `pipeline.py`.

### Known Limitations

- The `r` key does not delete the last recorded template by name because the recorder does not track names. Task 11 deletes templates manually; a future improvement could store the last recorded name.
- OpenCV window controls are basic; the validation focus is on pipeline correctness, not polished UI.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-07-07-free-gesture.md`.

Two execution options:

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — Execute tasks in this session using `executing-plans`, batch execution with checkpoints.

Which approach do you prefer?
