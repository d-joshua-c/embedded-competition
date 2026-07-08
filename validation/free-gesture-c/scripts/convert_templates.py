#!/usr/bin/env python3
"""Convert Python JSON gesture templates to the C binary .gst format.

Usage:
    python3 convert_templates.py <input_dir> <output_dir>

Example:
    python3 convert_templates.py \
        validation/free-gesture/data/templates \
        validation/free-gesture-c/templates

Input format (JSON):
    {
        "name": "s0",                # string
        "mode": "static"|"dynamic",  # string (also accepts 0|1 int)
        "created_at": "...",         # optional timestamp, ignored
        "frames": [
            [x0,y0,z0, x1,y1,z1, ...],  # 63 floats = 21 landmarks × 3 coords
            ...
        ]
    }

Output format (.gst):
    ┌─────────────┬──────────┬──────────────────────────────────────┐
    │ Field       │ Size     │ Value                                │
    ├─────────────┼──────────┼──────────────────────────────────────┤
    │ Magic       │ 4 bytes  │ b"GEST"                              │
    │ Version     │ 1 byte   │ 1                                    │
    │ Name length │ 1 byte   │ N (≤ 63)                             │
    │ Name        │ N bytes  │ UTF-8 name                           │
    │ Mode        │ 1 byte   │ 0=static, 1=dynamic                  │
    │ Frame count │ 4 bytes  │ uint32 LE (1 for static, ≤ 60)       │
    │ Frames      │ N×252 B  │ N × 21 landmarks × (x,y,z) float32 LE│
    └─────────────┴──────────┴──────────────────────────────────────┘
"""

import json
import struct
import sys
from pathlib import Path

# Binary format constants (must match C headers)
GESTURE_MAGIC = b"GEST"
GESTURE_VERSION = 1
GESTURE_LANDMARK_COUNT = 21
GESTURE_MAX_TEMPLATE_FRAMES = 60
GESTURE_MODE_STATIC = 0
GESTURE_MODE_DYNAMIC = 1


def convert_mode(mode_val):
    """Convert mode to byte value.
    Accepts: "static"/"dynamic" (str) or 0/1 (int).
    """
    if isinstance(mode_val, int):
        if mode_val not in (GESTURE_MODE_STATIC, GESTURE_MODE_DYNAMIC):
            raise ValueError(f"Invalid mode integer: {mode_val}")
        return mode_val
    if isinstance(mode_val, str):
        mode_lower = mode_val.lower().strip()
        if mode_lower in ("static", "0"):
            return GESTURE_MODE_STATIC
        if mode_lower in ("dynamic", "1"):
            return GESTURE_MODE_DYNAMIC
    raise ValueError(f"Invalid mode value: {mode_val!r} "
                     f"(expected 'static'/'dynamic' or 0/1)")


def build_gst(name, mode, frames):
    """Build a .gst binary blob from parsed template data.

    Args:
        name: Gesture name string (will be truncated to 63 chars).
        mode: 0=static or 1=dynamic.
        frames: List of frames, each a flat list of 63 floats
                (21 landmarks × x,y,z).

    Returns:
        bytes: Complete .gst file contents.
    """
    # Validate and cap the name
    name_bytes = name.encode("utf-8")
    if len(name_bytes) > 63:
        name_bytes = name_bytes[:63]

    # Determine frame count
    if mode == GESTURE_MODE_STATIC:
        # Static: only first frame matters
        frame_count = 1
        # Take first frame if available, else use empty landmarks
        if frames:
            frame_data = frames[0]
        else:
            frame_data = [0.0] * (GESTURE_LANDMARK_COUNT * 3)
    else:
        # Dynamic: all frames up to max
        if not frames:
            raise ValueError("Dynamic template must have at least 1 frame")
        frame_count = min(len(frames), GESTURE_MAX_TEMPLATE_FRAMES)
        frame_data = frames[:frame_count]

    # Build binary
    buf = bytearray()

    # Header
    buf.extend(GESTURE_MAGIC)                          # 4 bytes
    buf.append(GESTURE_VERSION)                        # 1 byte
    buf.append(len(name_bytes))                        # 1 byte
    buf.extend(name_bytes)                             # N bytes
    buf.append(mode)                                   # 1 byte
    buf.extend(struct.pack("<I", frame_count))         # 4 bytes, uint32 LE

    # Validate frame dimensions
    expected_floats = GESTURE_LANDMARK_COUNT * 3  # 63

    if mode == GESTURE_MODE_STATIC:
        # Write only the first frame
        if len(frame_data) != expected_floats:
            raise ValueError(
                f"Expected {expected_floats} float values per frame, "
                f"got {len(frame_data)}"
            )
        for val in frame_data:
            buf.extend(struct.pack("<f", val))

    else:
        # Write all frames
        for i in range(frame_count):
            frame = frames[i]
            if len(frame) != expected_floats:
                raise ValueError(
                    f"Frame {i}: expected {expected_floats} float values, "
                    f"got {len(frame)}"
                )
            for val in frame:
                buf.extend(struct.pack("<f", val))

    return bytes(buf)


def convert_file(json_path, output_dir):
    """Convert one JSON template file to .gst binary.

    Args:
        json_path: Path to the input .json file.
        output_dir: Directory to write the .gst file.

    Returns:
        tuple: (input_name, output_path, success_bool, error_msg_or_None)
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        name = data.get("name", json_path.stem)
        mode = convert_mode(data["mode"])
        frames = data.get("frames", [])

        # Allow empty frames for static (will write zeroed landmarks)
        if not frames and mode == GESTURE_MODE_DYNAMIC:
            return (json_path.name, None, False,
                    "Dynamic template has no frames")

        blob = build_gst(name, mode, frames)

        output_path = output_dir / f"{json_path.stem}.gst"
        with open(output_path, "wb") as f:
            f.write(blob)

        return (json_path.name, output_path, True, None)

    except Exception as e:
        return (json_path.name, None, False, str(e))


def main():
    if len(sys.argv) != 3:
        print(f"Usage: python3 {sys.argv[0]} <input_dir> <output_dir>")
        sys.exit(1)

    input_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])

    if not input_dir.is_dir():
        print(f"Error: input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all .json files
    json_files = sorted(input_dir.glob("*.json"))
    if not json_files:
        print(f"Warning: no *.json files found in {input_dir}", file=sys.stderr)
        sys.exit(0)

    ok_count = 0
    fail_count = 0

    print(f"Converting {len(json_files)} template(s)...")
    print()

    for json_path in json_files:
        src_name, out_path, ok, err = convert_file(json_path, output_dir)
        if ok:
            assert out_path is not None  # guaranteed when ok=True
            size = out_path.stat().st_size
            print(f"  ✓ {src_name} → {out_path.name}  ({size} bytes)")
            ok_count += 1
        else:
            print(f"  ✗ {src_name}  FAILED: {err}", file=sys.stderr)
            fail_count += 1

    print()
    print(f"Summary: {ok_count} converted, {fail_count} failed "
          f"({len(json_files)} total)")

    if fail_count:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
