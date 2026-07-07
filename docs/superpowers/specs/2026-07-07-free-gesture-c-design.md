# Free Gesture Recognition — STM32 C Port Design Specification

## 1. Overview

This document specifies the C port of the **Free Gesture** validation project for the STM32N647 MCU.

The C project lives at:

```
validation/free-gesture-c/
```

It is based on the existing `995_AI_Hand_Landmarks` STM32CubeIDE example and adds a gesture recognition layer on top of the existing hand detection pipeline. The goal is to run the full pipeline on the ATK-DNN647 board: camera input → palm detection → hand landmarks → static/dynamic gesture recognition → on-screen display and feedback.

## 2. Goals and Non-Goals

### Goals

- Port the `gesture_core` algorithms from Python to C.
- Run the full two-stage pipeline on STM32N647 using the existing 995 NPU models.
- Support real-time **static posture** recognition (continuous state).
- Support real-time **dynamic gesture** recognition via a sliding window.
- Allow on-device recording of static and dynamic gesture templates.
- Persist templates on the onboard SD NAND.
- Provide visual feedback on the LCD and audible feedback via the buzzer.
- Validate end-to-end behavior on the target board.

### Non-Goals

- Do not add new neural network models; reuse the existing palm detection and hand landmarks models from 995.
- Do not support multiple hands simultaneously; single-hand recognition only.
- Do not implement complex UI menus; only mode/phase indicators and recognition results.
- Do not train models; templates are recorded by the user.

## 3. Target Hardware

| Component | Usage |
|-----------|-------|
| ATK-DNN647 base board + ATK-CNN647B core | Development platform |
| IMX335 / OV5640 camera | Video input via DCMIPP |
| STM32N647 NPU | Palm detection + hand landmarks inference |
| RGB LCD | Camera preview + overlay text |
| SD NAND (MKDV16GIL) | Template storage via FatFS |
| KEY0 (PC6), KEY1 (PD1), KEY2 (PG11) | User input |
| LED0 (PG10) | Visual feedback |
| Buzzer (PD3) | Audible feedback |

## 4. Architecture

The project is created by copying the `995_AI_Hand_Landmarks` STM32CubeIDE project and adding a new `gesture_core` module plus application glue.

```text
validation/free-gesture-c/
├── Appli/
│   ├── Core/Src/
│   │   ├── app.c                    # 995 NN/DP/ISP threads, modified
│   │   ├── main.c                   # 995 ThreadX entry, unchanged
│   │   ├── app_camera.c             # 995 DCMIPP setup, unchanged
│   │   ├── app_lcd.c                # 995 LTDC setup, unchanged
│   │   ├── gesture_core/
│   │   │   ├── landmarks.c          # Landmark normalization
│   │   │   ├── recognizer.c         # Static + dynamic recognition
│   │   │   ├── recorder.c           # Recording state machine
│   │   │   └── trigger.c            # Trigger interface + LCD/buzzer implementation
│   │   ├── gesture_app.c            # Button polling, application state machine
│   │   ├── gesture_storage.c        # FatFS template load/save
│   │   └── gesture_ui.c             # LCD overlay, LED, buzzer
│   └── Core/Inc/
│       ├── gesture_*.h              # Corresponding headers
│       └── ...                      # 995 headers
├── Model/                           # 995 NPU model files
├── STM32CubeIDE/                    # 995 project files, updated
└── Binary/                          # Output hex files
```

### 4.1 Module Boundaries

- `gesture_core/`: pure algorithms, no RTOS or hardware dependencies. Uses only `float` arithmetic and fixed-size arrays.
- `gesture_app.c`: hardware abstraction glue. Polls buttons, drives mode/phase, connects recognizers to the 995 pipeline.
- `gesture_storage.c`: depends on FatFS and `gesture_core` types.
- `gesture_ui.c`: depends on LTDC utilities (`UTIL_LCD*`) and GPIO.

## 5. Data Format

### 5.1 In-Memory Landmark Frame

A single hand landmark frame is represented as an array of 21 points:

```c
#define GESTURE_LANDMARK_COUNT 21

typedef struct {
    float x;
    float y;
    float z;
} GesturePoint;

typedef GesturePoint GestureFrame[GESTURE_LANDMARK_COUNT];
```

All coordinates are normalized to `[0, 1]` in the camera frame. Mirroring is applied before the coordinates are used for recognition or display.

### 5.2 Template File Format

Templates are stored as binary files on SD NAND under `1:/gestures/*.gst`.

```text
[4 bytes]  magic = 'GEST'
[1 byte]   version = 1
[1 byte]   name_len
[name_len bytes] name (UTF-8, no null terminator)
[1 byte]   mode: 0 = static, 1 = dynamic
[4 bytes]  frame_count (uint32 little-endian)
[frame_count * 21 * 3 * 4 bytes] float32 landmarks
```

- Static templates have `frame_count = 1`.
- Dynamic templates have `frame_count >= 2` and `<= GESTURE_MAX_TEMPLATE_FRAMES` (60).
- Filenames are generated automatically as `gesture_001.gst`, `gesture_002.gst`, etc. The `name` field may differ from the filename.

## 6. Pipeline Data Flow

```text
DCMISP NN pipe
    │
    ▼
192×192 palm detection NPU
    │
    ▼
SSD decode + NMS (app_postprocess.c)
    │
    ▼
ROI in frame coordinates
    │
    ▼
IPL bilinear resize from LCD BG buffer → 224×224
    │
    ▼
224×224 hand landmarks NPU
    │
    ▼
ld_post_process() → 21 landmarks in frame coords
    │
    ▼
gesture_pipeline_process_frame()
    ├── STATIC mode → static_recognizer.recognize()
    │                    └── trigger.on_static_state()
    ├── DYNAMIC mode → push to sliding window
    │                    └── every 3 frames: dynamic_recognizer.recognize()
    │                           └── trigger.on_dynamic_pulse()
    └── RECORD phase + KEY2 recording → recorder.feed_frame()
                              └── on KEY2 release: save_template()
    │
    ▼
DP thread reads shared GestureState and updates LCD overlay
```

## 7. Interaction Design

### 7.1 Button Mapping

| Button | Action |
|--------|--------|
| KEY0 (PC6) | Short press: toggle STATIC ↔ DYNAMIC mode. |
| KEY1 (PD1) | Short press: toggle RECORD ↔ RECOGNIZE phase. |
| KEY2 (PG11) | In RECORD phase: start/stop recording. In RECOGNIZE phase: no action. |

### 7.2 Software Debounce

Each button is sampled every 10 ms. A press is registered when the pin is active for 3 consecutive samples (30 ms). A release is registered when the pin is inactive for 3 consecutive samples.

### 7.3 Startup State

On power-up:

1. Initialize HAL, DCMIPP, LTDC, NPU, SD NAND, FatFS.
2. Load all templates from `1:/gestures/*.gst`.
3. Enter `RECOGNIZE` phase and `STATIC` mode.
4. Display `READY` and the loaded template count.

### 7.4 Recording Flow

```text
RECOGNIZE phase (default)
    │
    ▼  KEY1 short press
RECORD phase
    │
    ▼  KEY2 short press
RECORDING (LED0 solid, screen shows RECORDING)
    │
    ▼  KEY2 short press
Stop recording → auto-save as gesture_xxx.gst → reload templates
    │
    ▼  KEY1 short press
Return to RECOGNIZE phase
```

- Recording has a maximum duration of 5 seconds. If the user does not press KEY2 again, recording stops automatically.
- In STATIC mode, the last frame before KEY2 release is stored.
- In DYNAMIC mode, all frames from KEY2 press to KEY2 release are stored.

### 7.5 Mode Switching

Switching from STATIC to DYNAMIC or vice versa:

- Clears the dynamic sliding window.
- Clears the last static match state (forces a fresh state change on next match).
- Does not change the current phase.

While recording:

- KEY2 stops recording and saves the template.
- KEY1 stops recording, saves the template, and switches to RECOGNIZE phase.
- KEY0 is ignored until recording stops.

## 8. Gesture Recognition Algorithm

### 8.1 Static Posture

Input: one `GestureFrame`.

Steps:

1. Validate that all 21 landmarks are present and finite.
2. **Normalize** the frame:
   - Translate so that the wrist (index 0) is at the origin.
   - Scale by the wrist-to-middle-MCP distance (index 0 to index 9), making the shape scale-invariant.
   - Discard `z` for the 2D representation used by the recognizer.
3. Flatten the 21 normalized points into a 42-element vector.
4. Compute **cosine similarity** against each static template.
5. If the maximum score exceeds `GESTURE_STATIC_THRESHOLD` (default `0.85`), return that gesture name; otherwise return `NULL`.

Output semantics: **continuous state**. The trigger callback is invoked whenever the active posture changes.

### 8.2 Dynamic Gesture

Input: a sliding window of the most recent `GESTURE_MAX_WINDOW_FRAMES` (60) frames.

Steps:

1. Extract **frame-to-frame motion vectors** for 5 keypoints: wrist (0) + 4 fingertips (4, 8, 12, 16).
   - Each consecutive frame pair produces a 10-dimensional vector: `[(dx, dy) for k in keypoints]`.
   - Motion vectors are naturally translation-invariant.
2. If the window has fewer than 2 frames, skip recognition.
3. **Cap** the motion-vector sequence to `GESTURE_MAX_TEMPLATE_FRAMES` (60) by evenly dropping frames. Never interpolate.
4. Every `GESTURE_DYNAMIC_STEP` frames (3), run **Dynamic Time Warping (DTW)** against each dynamic template:
   - Cost is Euclidean distance in 10-D space.
   - Normalize the total DTW distance by `max(len(live), len(template))`.
5. If the minimum normalized distance is `<= GESTURE_DYNAMIC_THRESHOLD` (default `0.04`), return the best-matching gesture name; otherwise return `NULL`.
6. After a successful recognition, enter a **cooldown** of `GESTURE_DYNAMIC_COOLDOWN_MS` (1000 ms) during which the same gesture cannot re-trigger.

Output semantics: **single pulse**. The trigger callback is invoked once per recognized gesture.

### 8.3 Performance Budget

- Static: 1 × normalize + `N` × 42-element dot products. Negligible.
- Dynamic: `N` templates × DTW of at most 60 × 60 × 10-D Euclidean distances. Running every 3 frames at 30 FPS is well within the M55 budget.

## 9. Camera Mirroring

Both the camera preview and the landmark coordinates are mirrored horizontally. This produces a "selfie mirror" effect so that left/right matches the user's intuition.

- Display: the LCD BG buffer is rendered with horizontal flip.
- Landmarks: for every landmark, `x' = 1.0 - x` before normalization and recognition.
- ROI computation in the hand landmarks stage must account for the mirrored coordinates.

The 995 example may not mirror by default. If the display already mirrors at the DCMIPP/LTDC level, only the landmark `x` coordinate needs to be adjusted. The exact mechanism will be determined during implementation by comparing the displayed preview with the recognized gesture direction.

## 10. Storage

### 10.1 FatFS Initialization

On startup:

1. Call `exfuns_init()` to allocate FatFS objects.
2. Call `f_mount(&fs, "1:", 1)` to mount the SD NAND volume.
3. If `FR_NO_FILESYSTEM` is returned, call `f_mkfs("1:", NULL, NULL, FF_MAX_SS)` and retry mount.

### 10.2 Template Loading

1. Open directory `1:/gestures/`.
2. Enumerate all `*.gst` files.
3. For each file, read header, validate magic/version, and load frames.
4. Static templates are added to the static recognizer; dynamic templates to the dynamic recognizer.
5. Invalid files are skipped with a warning on the LCD.

### 10.3 Template Saving

1. Find the next available filename `gesture_xxx.gst` by scanning existing files.
2. Open with `f_open(&file, path, FA_CREATE_ALWAYS | FA_WRITE)`.
3. Write header and frame data.
4. Close file.
5. Reload all templates into recognizers.

### 10.4 Host Conversion

A Python helper script will convert the existing JSON templates into the binary `.gst` format:

```bash
python scripts/templates_to_bin.py \
  validation/free-gesture/data/templates \
  validation/free-gesture-c/templates/gestures/
```

The generated files can be copied to the SD NAND `gestures/` folder.

## 11. Display and Feedback

### 11.1 LCD Overlay

The DP thread draws the following text on the ARGB4444 FG layer every frame:

| Line | Content |
|------|---------|
| 0 | `Mode: STATIC` or `Mode: DYNAMIC` |
| 1 | `Phase: RECORD` or `Phase: RECOGNIZE` |
| 2 | `Static: <name>` or `Static: none` |
| 3 | `Dynamic: <name>` or `Dynamic: none` |
| 4 | `FPS: <fps>  Templates: <n>` |
| banner (bottom) | `RECORDING` in red when recording |

Hand skeleton (landmarks + bone connections) continues to be drawn on the FG layer as in the 995 example.

### 11.2 LED Feedback

| State | LED0 behavior |
|-------|-------------|
| Power on / idle | Solid on |
| RECORD phase | Slow blink (1 Hz) |
| Recording | Fast blink (4 Hz) or solid on |
| Error | Fast blink (4 Hz) continuously |

### 11.3 Buzzer Feedback

| Event | Buzzer |
|-------|--------|
| Static posture becomes active | 100 ms beep |
| Dynamic gesture recognized | 100 ms beep |
| Template saved successfully | 200 ms beep |
| Error (SD NAND, save failure) | 500 ms beep |

## 12. Error Handling

| Scenario | Behavior |
|----------|----------|
| SD NAND not mountable | Display `SD NAND ERROR`, buzzer 500 ms, run with empty templates |
| No template files | Display `NO TEMPLATES`, allow recording |
| Invalid template file | Skip file, display warning line |
| Recording with no frames | Do not save, display `NO DATA` |
| Dynamic template < 2 frames | Skip, display `BAD TEMPLATE` |
| NPU inference lost | Increment lost counter, fall back to palm detection after 15 frames |
| Hand not detected | Clear static match, display `none` |

## 13. Testing Strategy

### 13.1 Host Algorithm Tests

Compile `gesture_core/` with `gcc` on MacBook and run unit tests:

- Cosine similarity matches Python output within `1e-5`.
- DTW normalized distance matches Python output within `1e-4`.
- Motion vector extraction matches Python output.
- Static and dynamic recognition produce the same results as Python for the same inputs.
- Sliding window logic correctly handles cooldown and window clear.

### 13.2 On-Target Tests

1. **Basic boot**: board boots, LCD shows camera preview, no crash.
2. **Static recognition**: load a static template, hold the pose, verify LCD shows the gesture name and buzzer beeps once.
3. **Dynamic recognition**: load a dynamic template, perform the gesture, verify LCD shows the name and buzzer beeps once.
4. **On-device recording**: enter RECORD phase, record a new static and dynamic template, switch back to RECOGNIZE, verify they trigger.
5. **Mode switching**: switch STATIC/DYNAMIC repeatedly, verify no state corruption.
6. **Error paths**: remove SD NAND, verify graceful degradation.

## 14. Memory and Performance

### 14.1 Memory Regions

| Region | Content |
|--------|---------|
| AXISRAM (`0x34000000`) | Code, stack, heap, NPU activation buffers |
| HyperRAM (`0x91000000`, `.EXTRAM`) | LCD frame buffers, NN input buffers, template storage |
| XSPI2 Flash (`0x70200000`, `0x70400000`) | NPU model weights |

### 14.2 Buffer Sizes

| Buffer | Size | Location |
|--------|------|----------|
| LCD BG buffers | 4 × 800 × 480 × 3 = 4.6 MB | `.EXTRAM` |
| LCD FG buffers | 2 × 800 × 480 × 2 = 1.5 MB | `.EXTRAM` |
| Palm detection input | 192 × 192 × 3 = 110 KB | `.EXTRAM` |
| Hand landmarks input | 224 × 224 × 3 = 150 KB | NPU-allocated |
| Sliding window (60 frames) | 60 × 21 × 3 × 4 = 15 KB | `.EXTRAM` or AXISRAM |
| Templates (20 static + 20 dynamic) | ~300 KB worst case | `.EXTRAM` |

### 14.3 Performance Targets

- No hard FPS target; maximize throughput.
- Dynamic recognition must run in under 10 ms per template at default settings.
- Expected end-to-end frame rate: 15–30 FPS depending on NPU and camera settings.

## 15. Open Questions

- Exact display mirroring mechanism (DCMIPP/LTDC hardware flip vs. software landmark flip) to be confirmed during implementation.
- Whether the 995 example's DP thread rate needs to be increased to show gesture updates smoothly.
- Final tuning of `GESTURE_DYNAMIC_THRESHOLD` and `GESTURE_DYNAMIC_STEP` on the target.
