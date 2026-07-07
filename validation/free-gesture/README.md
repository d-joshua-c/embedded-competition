# Free Gesture

MacBook validation pipeline for hand gesture recording and recognition, targeting
porting to STM32N647 (Neural-ART 14 NPU).

## Overview

This project captures hand landmarks via camera, records labeled gesture sequences,
trains a lightweight gesture classifier (LSTM or GRU), and exports recognition logic
for embedded deployment.

## Project Structure

```
validation/free-gesture/
├── src/
│   ├── hardware_layer/    # Camera, display, platform abstractions
│   └── gesture_core/      # Hand landmarks → gesture properties → classification
├── models/                # Pre-trained TFLite models (palm detection + hand landmarks)
├── data/templates/        # Recorded gesture templates
├── tests/                 # Test suite
└── scripts/               # Utility scripts
```

## Prerequisites

- Python >= 3.13
- `uv` (Python package manager)

## Setup

```bash
cd validation/free-gesture
uv sync --extra dev
```
