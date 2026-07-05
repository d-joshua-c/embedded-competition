# HandMotion Recorder MacBook Validation

Validation pipeline for the HandMotion Recorder project, testing the complete
hand landmark detection pipeline on MacBook before STM32 deployment.

## Overview

This Python-based pipeline replicates the STM32 pipeline logic:

1. **Camera Capture** - OpenCV webcam (replaces DCMIPP)
2. **Palm Detection** - TFLite model (192×192 INT8)
3. **Hand Landmarks** - TFLite model (224×224 INT8)
4. **Post-Processing** - Landmark decoding (matches `ld.c`)
5. **Serialization** - JSONL output (matches design spec)
6. **Session Management** - Directory/file creation (matches `app_session.c`)
7. **Visualization** - OpenCV display (replaces LTDC)

## Setup

```bash
cd validation
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Usage

```bash
python pipeline.py
```

### Controls

- **SPACE**: Start/Stop recording
- **M**: Add bookmark during recording
- **Q**: Quit

## Output Format

Recordings are saved to `output/DC001/`, `output/DC002/`, etc.

Each session contains:
- `landmarks.jsonl` - Hand landmarks (one line per frame)
- `imu.jsonl` - IMU data (mock, one line per frame)
- `marks.json` - Bookmarks
- `session.json` - Session metadata

### landmarks.jsonl Format

```json
{"t":1720170600.123,"frame_id":1,"hand":0,"landmarks":[[x0,y0,z0],...],"confidence":0.92}
```

### session.json Format

```json
{
  "session_id": "DC001",
  "start_time": "2026-07-05T14:30:00Z",
  "end_time": "2026-07-05T14:35:00Z",
  "video": {"codec": "JPEG", "width": 800, "height": 480},
  "nn": {"model": "hand_landmarks", "input_size": [224, 224], "landmarks_count": 21},
  "imu": {"sensor": "mock", "sample_rate_hz": 100},
  "frames": 300,
  "imu_samples": 300,
  "marks": 2
}
```

## Validation Criteria

1. **Model Loading** - Both TFLite models load successfully
2. **Camera Capture** - Webcam frames captured at target resolution
3. **Hand Detection** - Palm detection model identifies hands
4. **Landmark Accuracy** - 21 landmarks produced with reasonable coordinates
5. **Data Format** - JSONL output matches design spec
6. **Session Management** - Directories and files created correctly
7. **Performance** - FPS displayed (MacBook baseline, not STM32 target)

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  MacBook Validation Pipeline (Python)                           │
├─────────────────────────────────────────────────────────────────┤
│  camera.py → models.py → postprocess.py → serializer.py        │
│                    ↓                                            │
│              session.py ← pipeline.py → visualizer.py           │
└─────────────────────────────────────────────────────────────────┘
```

All modules are decoupled from STM32 hardware, using clean interfaces
that can be reimplemented for the target platform.

## Models

Located in `models/` directory:
- `033_palm_detection_full_quant_pc_uf_od.tflite` (1.4 MB)
- `hand_landmarks_full_224_int8_pc.tflite` (3.1 MB)

## Dependencies

- Python 3.11+
- tensorflow (includes TFLite runtime)
- opencv-python
- numpy

## File Structure

```
validation/
├── camera.py          # Camera capture abstraction (OpenCV)
├── models.py          # TFLite model loading and inference
├── postprocess.py     # Landmark decoding (matches ld.c logic)
├── serializer.py      # JSON/JSONL serialization (matches design spec)
├── session.py         # Session management (matches app_session.c)
├── visualizer.py      # OpenCV visualization (landmarks + status)
├── pipeline.py        # Full pipeline integration
├── requirements.txt   # Python dependencies
├── models/            # TFLite model files
│   ├── 033_palm_detection_full_quant_pc_uf_od.tflite
│   └── hand_landmarks_full_224_int8_pc.tflite
└── README.md          # This file
```
