"""CLI entry point for free-gesture validation."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))

from hardware_layer.camera import create_camera
from hardware_layer.models import load_models
from gesture_core.recorder import GestureRecorder, RecorderPhase, GestureMode, RecorderState
from gesture_core.recognizer import StaticRecognizer, DynamicRecognizer
from gesture_core.trigger import LoggingTrigger
from storage import save_template, delete_template, find_next_auto_name, load_all_templates
from pipeline import GesturePipeline
from simulator import draw_landmarks, draw_status, prompt_name


TEMPLATES_DIR = Path(__file__).parent.parent / "data" / "templates"
MODELS_DIR = Path(__file__).parent.parent / "models"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Free Gesture Validation")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print per-frame recognition scores and distances",
    )
    parser.add_argument(
        "--static-threshold",
        type=float,
        default=0.85,
        help="Cosine similarity threshold for static recognition (default: 0.85)",
    )
    parser.add_argument(
        "--dynamic-threshold",
        type=float,
        default=5.0,
        help="DTW distance threshold for dynamic recognition (default: 5.0)",
    )
    return parser.parse_args()


def main() -> None:
    """Main loop: open camera, load models, run the gesture pipeline."""
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(message)s",
    )

    print("Loading models...")
    palm_model, hand_model = load_models(str(MODELS_DIR))
    print("Models loaded.")

    static_recognizer = StaticRecognizer(threshold=args.static_threshold)
    dynamic_recognizer = DynamicRecognizer(threshold=args.dynamic_threshold)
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

            if not (message and time.time() < message_until):
                message = None

            display = draw_status(
                display,
                recorder.mode,
                recorder.phase,
                recorder.state == RecorderState.RECORDING,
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
                if recorder.state == RecorderState.RECORDING:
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
