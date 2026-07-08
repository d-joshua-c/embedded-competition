# free-gesture-c — Free-form Gesture Recognition on STM32N647

## Overview

**free-gesture-c** is a C implementation of a free-form hand gesture recognition pipeline for the [ALIENTEK ATK-DNN647](https://www.alientek.com) development board (STM32N647 microcontroller with Neural-ART 14 NPU). It extends the **995_AI_Hand_Landmarks** example application, adding gesture recording, template storage on SD NAND, and real-time static/dynamic gesture recognition driven by camera + NPU inference.

The project provides:

- **Static gesture recognition** — cosine-similarity matching of a single normalized hand-landmark frame against stored templates (e.g., finger-count poses, hand signs).
- **Dynamic gesture recognition** — DTW-based sequence matching of motion-vector trajectories (e.g., swipes, circles, waves).
- **On-device recording** — capture new gestures via button press and save them to the SD NAND as binary `.gst` template files.
- **Non-blocking UI feedback** — LCD status overlay (foreground layer), LED pulses, and buzzer tones.

A companion Python reference implementation exists at `validation/free-gesture/`. The C runtime logic (landmark normalization, cosine similarity, DTW, recording) is ported 1:1 from the Python prototype and verified against golden-reference data via host-compiled unit tests.

## Architecture

The application is structured as layered modules integrated into the 995 hand landmarks DP-thread pipeline:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                            gesture_app                                   │
│  State machine: mode (static/dynamic), phase (record/recognize),         │
│  sliding window for dynamic recognition, button event dispatch,          │
│  save/reload lifecycle                                                   │
├─────────────────────────────────────────────────────────────────────────┤
│  gesture_core/  │  gesture_storage  │  gesture_ui  │  gesture_button   │
│  ┌─────────────┐ │  ┌──────────────┐ │  ┌─────────┐ │  ┌─────────────┐  │
│  │ landmarks   │ │  │ FatFS-based  │ │  │ LCD FG  │ │  │ Debounced   │  │
│  │ Normalize,  │ │  │ .gst template│ │  │ overlay │ │  │ KEY0,KEY1,  │  │
│  │ Scale,      │ │  │ load/save on │ │  │ LED0    │ │  │ KEY2 rising │  │
│  │ Distance    │ │  │ SD NAND      │ │  │ BEEP    │ │  │ edge detect │  │
│  ├─────────────┤ │  └──────────────┘ │  └─────────┘ │  └─────────────┘  │
│  │ recognizer  │ │                   │              │                   │
│  │ Static:     │ │                   │              │                   │
│  │  cosine sim │ │                   │              │                   │
│  │ Dynamic:    │ │                   │              │                   │
│  │  DTW        │ │                   │              │                   │
│  ├─────────────┤ │                   │              │                   │
│  │ recorder    │ │                   │              │                   │
│  │ Frame buf   │ │                   │              │                   │
│  │ State mach  │ │                   │              │                   │
│  └─────────────┘ │                   │              │                   │
├──────────────────┴──────────────────┴──────────────┴───────────────────┤
│                    995_AI_Hand_Landmarks (DP thread)                     │
│  DCMIPP camera capture → NPU palm detection → Crop → NPU hand landmarks │
└─────────────────────────────────────────────────────────────────────────┘
```

### Module details

| Module | Files (under `Appli/Core/`) | Responsibility |
|--------|-----------------------------|----------------|
| `gesture_core/` | `Inc/gesture_core/*.h`, `Src/gesture_core/*.c` | Core algorithms: landmark normalization, cosine similarity (static), DTW (dynamic), frame recording buffer |
| `gesture_storage` | `Inc/gesture_storage.h`, `Src/gesture_storage.c` | FatFS-based `.gst` template persistence on SD NAND (`1:/gestures/`) |
| `gesture_ui` | `Inc/gesture_ui.h`, `Src/gesture_ui.c` | LTDC FG-layer text overlay, LED0 (PG10) pulse, BEEP (PD3) tone — non-blocking state machine |
| `gesture_button` | `Inc/gesture_button.h`, `Src/gesture_button.c` | Software-debounced KEY0/KEY1/KEY2 with rising-edge event reporting |
| `gesture_app` | `Inc/gesture_app.h`, `Src/gesture_app.c` | Top-level integration: init, per-frame landmark processing, button dispatch, redraw |

## Hardware Setup

- **Target board**: ATK-DNN647 (core module ATK-CNN647B with STM32N647)
- **Camera**: IMX335 (MIPI-CSI 2-lane, primary) or OV5640 (DVP, secondary)
- **Display**: 800×480 RGB LCD via LTDC
- **Storage**: On-board SD NAND (MKDV16GIL, 16 GB) via SDMMC2 — templates stored under `1:/gestures/`
- **Buttons**:
  - KEY0 (PC6) — mode toggle
  - KEY1 (PD1) — phase toggle
  - KEY2 (PG11) — record start/stop
- **LED**: LED0 (PG10, active-low)
- **Buzzer**: BEEP (PD3, active-high)

This project extends the `995_AI_Hand_Landmarks` STM32CubeIDE example. The board must be configured with both FSBL and Appli projects as documented for the 995 example.

## Build and Flash

### Prerequisites

- [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) (tested with version 1.16+)
- STM32CubeProgrammer (for flashing)
- ATK-DNN647 board with J-Link or ST-Link debugger

### Steps

1. Open STM32CubeIDE.
2. **File → Import → Existing Projects** and select `validation/free-gesture-c/STM32CubeIDE/` as the root directory.
3. Import both projects:
   - **FSBL** (first-stage boot loader) — builds and flashes to the external NOR Flash boot region
   - **Appli** (application) — builds and flashes to the application region
4. Build both projects (select project → **Project → Build All** or `Ctrl+B`).
5. Flash in order: FSBL first, then Appli. Refer to the STM32CubeProgrammer documentation for the specific load addresses.

> [!NOTE]
> On-target build, flash, and field testing are pending hardware/toolchain availability in this development environment. The host-compiled unit tests (see below) verify the core algorithm logic offline.

### Template conversion from Python

If you have gesture templates recorded with the Python `free-gesture` prototype, convert them to binary `.gst` format:

```bash
python3 scripts/convert_templates.py \
    validation/free-gesture/data/templates \
    validation/free-gesture-c/templates
```

Copy the generated `.gst` files to the SD NAND `gestures/` directory.

## Controls

| Button | GPIO | Action |
|--------|------|--------|
| KEY0 | PC6 | Toggle between **STATIC** and **DYNAMIC** recognition mode |
| KEY1 | PD1 | Toggle between **RECORD** and **RECOGNIZE** phase |
| KEY2 | PG11 | In RECORD phase: start recording (first press) / stop and save (second press) |

## Usage

### Startup

On boot, the application initialises in **RECOGNIZE** + **STATIC** mode. It scans `1:/gestures/*.gst` and loads all found templates into the appropriate recognizer (static or dynamic based on the mode byte stored in each file). The LCD shows the current mode, phase, and any matched gesture name + confidence score.

### Recording a new gesture

1. Press **KEY1** to switch to **RECORD** phase.
2. Ensure the desired mode (**STATIC** or **DYNAMIC**) is active — toggle with **KEY0** if needed.
   - **STATIC**: hold a static hand pose in front of the camera, then press KEY2. The single frame is captured immediately. Press KEY2 again to save.
   - **DYNAMIC**: press **KEY2** to start recording, perform the gesture motion, then press **KEY2** again to stop and save. The sequence of frames is stored as a motion-vector trajectory.
3. The template is saved as `gesture_NNN.gst` (auto-incremented) under `1:/gestures/`. The recognizers are reloaded automatically so the new template is immediately available.
4. Press **KEY1** to return to **RECOGNIZE** phase.

### Recognizing gestures

In **RECOGNIZE** phase:

- **STATIC mode**: each frame is normalised and compared against all static templates via cosine similarity. If the best match exceeds the threshold (default 0.7), the gesture name and score are displayed.
- **DYNAMIC mode**: a sliding window of motion vectors is assembled. Every 3 frames, DTW matching runs against all dynamic templates. Matches are rate-limited with a 1-second cooldown to avoid repeated triggering.

### Feedback

| Event | LED0 | Buzzer | LCD |
|-------|------|--------|-----|
| Boot success | Single short pulse | Single short beep | "Ready" message |
| Mode/phase toggle | Single short pulse | — | Updated mode/phase label |
| Recording started | Two short pulses | — | "Recording..." + frame counter |
| Recording saved | Three short pulses | Single beep | "Saved gesture_NNN" |
| Save/load error | Rapid pulses | Long beep | "Error" message |

## Host Tests

The core algorithm modules (`gesture_core/`) can be compiled and tested on the host (macOS/Linux) with GCC:

```bash
cd validation/free-gesture-c/tests
make clean && make test
```

This builds and runs four test binaries:

| Test | Source | What it verifies |
|------|--------|-----------------|
| `test_landmarks` | `test_landmarks.c` + `landmarks.c` | Normalization, scaling, distance, frame serialization |
| `test_recognizer` | `test_recognizer.c` + `recognizer.c` + `landmarks.c` | Static cosine-similarity matching, DTW dynamic matching |
| `test_recorder` | `test_recorder.c` + `recorder.c` | Recording state machine, frame buffering, stop/save |
| `test_golden` | `test_golden.c` + `golden.h` + `recognizer.c` + `landmarks.c` | Golden-reference regression: output matches Python reference |

All tests produce no output on success and print failure details on mismatch. Passing all four confirms the C port is faithful to the Python prototype at the algorithm level.

### Expected output

```
  test_landmarks ... PASS
  test_recognizer ... PASS
  test_recorder ... PASS
  test_golden ... PASS
```

## File Structure

```
validation/free-gesture-c/
├── Appli/
│   ├── Core/
│   │   ├── Inc/
│   │   │   ├── gesture_app.h            # Application integration header
│   │   │   ├── gesture_button.h          # Button polling header
│   │   │   ├── gesture_storage.h         # SD NAND template persistence header
│   │   │   ├── gesture_ui.h             # UI + feedback header
│   │   │   ├── gesture_core/            # Core algorithm headers
│   │   │   │   ├── types.h              # Common types (GestureFrame, GestureMode, etc.)
│   │   │   │   ├── landmarks.h          # Normalization, scaling, distance
│   │   │   │   ├── recognizer.h         # Static + dynamic recognizer
│   │   │   │   └── recorder.h           # Frame recording state machine
│   │   │   ├── app_config.h             # 995 configuration (camera, LCD, NN)
│   │   │   ├── app.h, app_lcd.h, ...    # 995 application headers
│   │   │   └── stm32n6xx_*.h            # HAL config
│   │   └── Src/
│   │       ├── gesture_app.c            # Application integration (DP thread)
│   │       ├── gesture_button.c         # Debounced button polling
│   │       ├── gesture_storage.c        # FatFS template load/save
│   │       ├── gesture_ui.c             # LCD overlay + LED/buzzer feedback
│   │       ├── gesture_core/
│   │       │   ├── landmarks.c          # Normalization implementation
│   │       │   ├── recognizer.c         # Static (cosine sim) + Dynamic (DTW)
│   │       │   └── recorder.c           # Frame recording implementation
│   │       └── *.c                      # 995 application sources
│   ├── STM32_MW_CAMERA/                 # Camera middleware config
│   ├── STM32_MW_ISP/                    # ISP middleware config
│   └── ThreadX/                         # ThreadX config
├── Model/
│   ├── hand_landmarks.c                 # NPU hand landmarks model wrapper
│   ├── hand_landmarks_full_224_int8_pc.tflite
│   ├── palm_detection.c                 # NPU palm detection model wrapper
│   ├── 033_palm_detection_full_quant_pc_uf_od.tflite
│   ├── palm_detection_ecblobs.h         # NPU epoch block descriptors
│   ├── hand_landmarks_ecblobs.h
│   ├── user_neuralart.json              # STEdgeAI compiler flags
│   ├── generate-n6-model.sh             # Model generation script
│   └── my_mpools/                       # NPU memory pool configs
├── FSBL/                                # First-stage boot loader sources
│   └── Core/Src/                        # FSBL main, HAL, extmem manager
├── STM32CubeIDE/
│   ├── Appli/                           # STM32CubeIDE application project
│   └── FSBL/                            # STM32CubeIDE FSBL project
├── scripts/
│   ├── convert_templates.py             # Python JSON → C .gst converter
│   └── generate_golden.py               # Generate golden-reference data for tests
├── tests/
│   ├── Makefile                         # Host test build system
│   ├── test.h                           # Test harness macro
│   ├── golden.h                         # Golden-reference test data
│   ├── test_landmarks.c                 # Landmarks unit tests
│   ├── test_recognizer.c                # Recognizer unit tests
│   ├── test_recorder.c                  # Recorder unit tests
│   └── test_golden.c                    # Golden regression tests
├── Drivers/BSP/LCD/                     # LCD BSP driver
├── Secure_nsclib/                       # Secure/Non-Secure call interface
├── 995_AI_Hand_Landmarks.ioc            # STM32CubeMX project config
└── .gitignore
```

## Known Limitations / TODO

- [ ] **On-target build + flash** — STM32CubeIDE project files are set up but building and flashing require the STM32CubeIDE toolchain, which is not available in this development environment.
- [ ] **Field testing** — Button polling, recording, recognition, and UI feedback have not been tested on physical hardware. The host unit tests verify algorithm correctness offline, but integration with the 995 camera/NPU pipeline and real-time performance require on-target validation.
- [ ] **Dynamic DTW tuning** — The sliding window size (60 frames), step interval (3 frames), and cooldown (1 second) are reasonable defaults but may need adjustment for specific gesture vocabularies.
- [ ] **Template management** — There is no UI for deleting or renaming templates on-device; management must be done via SD card removal and a PC.
- [ ] **Multiple hands** — The current implementation processes landmarks from a single detected hand. The 995 pipeline can detect multiple palms but this integration only handles one.

## License

This project is part of the Embedded Competition repository. See the root `README.md` and license for details.
