# Free Gesture Recognition — Design Specification

## 1. Overview

This document specifies the **Free Gesture** validation project under:

```
validation/free-gesture/
```

The goal is to validate a **gesture recording → recognition → trigger** pipeline on a MacBook before porting the algorithm core to the STM32N647 MCU. The project reconstructs the STM32 995_AI_Hand_Landmarks two-stage pipeline locally, then adds a lightweight gesture layer on top.

| Pipeline stage | Source on MacBook | STM32 equivalent |
|----------------|-------------------|------------------|
| Camera | OpenCV (`camera.py`) | DCMIPP + ISP |
| Palm detection | TFLite (`models.py`) | `LL_ATON_RT_Main` + palm detection network |
| Hand landmarks | TFLite (`models.py`) | `LL_ATON_RT_Main` + hand landmarks network |
| Post-processing | Python `postprocess.py` | `ld.c` |
| Gesture recognition | Python `gesture_core/` | Direct port to C |
| Trigger | Python `trigger.py` | GPIO / UART / event callback |

## 2. Goals and Non-Goals

### Goals

- Reproduce the STM32 995 hand landmark detection pipeline on MacBook.
- Support both **static posture** recognition and **dynamic gesture** recognition.
- Record gestures via a keypress and save them as reusable templates.
- Provide a clean trigger interface (`static state` / `dynamic pulse`).
- Keep the recognition algorithm lightweight enough to run on an MCU.
- Validate recognition accuracy and response latency before STM32 implementation.

### Non-Goals

- Do not optimize the full TFLite inference to match STM32 NPU latency; MacBook latency is only a sanity check.
- Do not implement persistent session recording beyond gesture templates.
- Do not build a training pipeline; templates are recorded by the user.

## 3. Data Format

### 3.1 Hand Landmarks

A hand is represented as 21 normalized `(x, y)` points, matching `ld.h` / `ld.c` from the STM32 995 project:

```python
landmarks: List[Tuple[float, float]]  # length 21, values in [0, 1]
```

The landmark indices are:

| Index | Joint |
|-------|-------|
| 0 | Wrist |
| 1-4 | Thumb |
| 5-8 | Index finger |
| 9-12 | Middle finger |
| 13-16 | Ring finger |
| 17-20 | Pinky |

Bone connections are defined in `ld.c` and must be preserved exactly for visualization.

### 3.2 Gesture Template

A template is stored as one JSON file per gesture:

```json
{
  "name": "wave",
  "mode": "dynamic",
  "created_at": "2026-07-07T10:00:00Z",
  "frames": [
    [
      [0.12, 0.34],
      [0.15, 0.32],
      ...
    ]
  ]
}
```

- `name`: user-defined gesture label.
- `mode`: `"static"` or `"dynamic"`.
- `frames`: list of frames. For static templates, `frames` contains exactly one frame.

Templates are stored in:

```
validation/free-gesture/data/templates/
```

## 4. Architecture

```text
validation/free-gesture/
├── models/                          # Copied from 995 project
│   ├── 033_palm_detection_full_quant_pc_uf_od.tflite
│   └── hand_landmarks_full_224_int8_pc.tflite
├── data/templates/                  # One JSON per gesture
├── src/
│   ├── hardware_layer/
│   │   ├── camera.py                # OpenCV camera abstraction
│   │   ├── models.py                # TFLite inference for palm + landmarks
│   │   └── postprocess.py           # Decode 21 landmarks, matches ld.c
│   ├── gesture_core/                # Portable algorithm core
│   │   ├── landmarks.py             # Normalize, rotate, scale utilities
│   │   ├── recognizer.py            # Static + dynamic matching
│   │   ├── recorder.py              # Keypress recording state machine
│   │   └── trigger.py               # Trigger interface
│   ├── storage.py                   # Per-gesture JSON load/save
│   ├── simulator.py                 # Main loop + visualization
│   └── main.py                      # CLI entry point
├── tests/
│   └── test_recognizer.py           # Unit tests for algorithm core
├── requirements.txt
└── README.md
```

### 4.1 Module Dependency Rules

- `hardware_layer/` modules may use OpenCV, TensorFlow, and NumPy. These are **MacBook-only** and will be replaced on STM32.
- `gesture_core/` modules should use only basic Python types and arithmetic. They are the **portable core** and should be translatable to C with minimal changes.
- `storage.py` may use `json` and the filesystem; on STM32 it will be replaced with Flash/SD storage.
- `simulator.py` and `main.py` are validation glue and have no MCU counterpart.

## 5. Pipeline Data Flow

```text
OpenCV camera frame
    │
    ▼
camera.py → RGB frame
    │
    ▼
models.py / postprocess.py
    ├── 192×192 palm detection → hand ROI
    └── 224×224 hand landmarks → 21 normalized landmarks
    │
    ▼
recorder.py
    ├── Mode switch: STATIC / DYNAMIC
    ├── Space key pressed → start recording
    │       ├── STATIC: store current frame
    │       └── DYNAMIC: buffer continuous frames
    └── Space key released → finalize template
    │
    ▼
recognizer.py
    ├── STATIC: cosine similarity against static templates
    └── DYNAMIC: DTW against dynamic templates
    │
    ▼
trigger.py
    ├── STATIC: continuous state callback
    └── DYNAMIC: single pulse callback
    │
    ▼
simulator.py: visualization + logging
```

## 6. Gesture Recognition Algorithm

### 6.1 Static Posture

Input: one frame of 21 landmarks.

Steps:

1. **Translate** so that wrist (index 0) becomes the origin.
2. **Scale** by the maximum bounding-box side length, making the shape scale-invariant.
3. **Flatten** the 21 points into a 42-element vector.
4. Compute **cosine similarity** against each static template.
5. If the maximum score exceeds threshold `T_static` (default `0.85`), return that gesture; otherwise return `None`.

Output semantics: **continuous state**. As long as the current frame matches a gesture, the system reports `on_static_state(name, True)`. When the match drops, it reports `on_static_state(name, False)`.

### 6.2 Dynamic Gesture

Input: a variable-length sequence of frames.

Steps:

1. **Resample** both the recorded template and the live sequence to a fixed length `N` (default `32` frames).
2. **Normalize** each frame independently using the same translation/scaling as static mode.
3. Compute **Dynamic Time Warping (DTW)** distance between the two sequences.
4. Apply a **pre-filter**: skip DTW if sequence length differs by more than 50% or starting posture differs by more than `T_start`.
5. If the minimum DTW distance is below `T_dynamic` (default `0.25`), return the best-matching gesture; otherwise return `None`.

Output semantics: **single pulse**. A successful recognition triggers `on_dynamic_pulse(name)` exactly once.

### 6.3 Performance Budget

With at most 10 templates and 32-frame sequences:

- Static: 10 × 42-element dot products ≈ 420 operations.
- Dynamic: 10 × DTW of 32×32 ≈ 10 × 1,024 ≈ 10k operations.

This is well within the STM32 Cortex-M55 / Helium budget for a sub-millisecond recognition loop.

## 7. Recording State Machine

### 7.1 Modes

| Mode | Behavior |
|------|----------|
| `STATIC` | Space press records the current frame as a template. |
| `DYNAMIC` | Space hold buffers frames; space release finalizes the sequence. |

### 7.1.1 Template Naming

When recording ends, the simulator prompts for a gesture name in the terminal. If the user enters an empty name, the system auto-generates one (`gesture_001`, `gesture_002`, etc.). The template is immediately saved to `data/templates/<name>.json` and loaded into the recognizer.

### 7.1.2 Dynamic Recording Buffer

During `DYNAMIC` recording, every frame is appended to a buffer. There is no hard upper limit for the validation prototype; sequences longer than the resampling target (`N = 32`) will be downsampled during matching. Very long recordings (> 5 seconds) may produce sluggish DTW and should be avoided by the user.


### 7.2 Key Map

| Key | Action |
|-----|--------|
| `s` | Toggle `STATIC` / `DYNAMIC` mode. |
| `space` (hold) | Start recording. |
| `space` (release) | Stop recording and save template. |
| `t` | Toggle between "record template" and "recognize" phases. |
| `r` | Remove the most recently recorded template. |
| `q` | Quit. |

### 7.3 States

```text
PHASE: RECORD (default when no templates exist)
 ├─ press space ──> RECORDING
 │       ├── STATIC: freeze current frame, save on release
 │       └── DYNAMIC: buffer frames while held, save on release
 └─ press t ──────> switch to RECOGNIZE phase

PHASE: RECOGNIZE
 ├─ live frames continuously fed to recognizer
 └─ press t ──────> switch to RECORD phase

RECORDING (any phase)
 └─ release space ──> prompt for name, save template, return to current phase
```

When the system starts with no templates, it defaults to the `RECORD` phase. Once at least one template exists, it defaults to the `RECOGNIZE` phase.

## 8. Trigger Interface

The trigger layer is intentionally decoupled from hardware.

```python
class TriggerInterface:
    def on_static_state(self, gesture: str, is_active: bool):
        """Called whenever the active static posture changes."""
        pass

    def on_dynamic_pulse(self, gesture: str):
        """Called once when a dynamic gesture is recognized."""
        pass
```

In the MacBook validation, the default implementation logs to stdout and updates the on-screen status. On STM32, the same interface can be implemented with GPIO, UART, LED, or event flags.

## 9. Storage

- Templates are saved as one JSON file per gesture in `data/templates/`.
- File names are derived from the gesture name, e.g., `thumbs_up.json`.
- On startup, all JSON files in `data/templates/` are loaded into memory.
- If no templates exist, the system starts in recording phase with an empty template set.

## 10. Testing and Validation

### 10.1 Unit Tests

`tests/test_recognizer.py` must cover:

1. Static posture matches itself with similarity ~1.0.
2. Different static postures score below the threshold.
3. Dynamic gesture matches its own template.
4. Speed test: recognition of 10 templates under 5 ms on MacBook.

### 10.2 Interactive Validation

1. Record a "thumbs up" static template and verify it triggers continuously while held.
2. Record a "wave" dynamic template and verify it triggers once per wave.
3. Perform a non-template gesture and verify no trigger.
4. Record the maximum intended number of templates (10) and verify latency remains acceptable.
5. Switch modes repeatedly and confirm no state corruption.

## 11. Dependencies

### 11.1 Runtime Dependencies

```
tensorflow
opencv-python
numpy
```

### 11.2 Development Dependencies

```
pytest
```

### 11.3 MCU Portability Notes

- `numpy` is only used in `hardware_layer/` and `simulator.py` for visualization and TFLite integration. The `gesture_core/` modules must not depend on NumPy.
- The recognizer should use only Python `list`, `float`, and `math` operations.
- JSON loading will be replaced by a binary or Flash-based format on STM32; the in-memory template structure remains identical.

## 12. Open Questions / Future Work

- Exact threshold values (`T_static`, `T_dynamic`, `T_start`) will be tuned during validation.
- Whether to add a "delete all templates" shortcut.
- Whether to support multiple hands simultaneously.
- Whether to add a confidence display per recognized gesture.
