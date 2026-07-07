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
| `r` | Show reminder to delete templates manually in `data/templates/` |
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

The camera test is skipped when no camera is available.
