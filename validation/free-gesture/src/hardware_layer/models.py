"""TFLite inference wrappers for palm detection and hand landmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import tensorflow as tf


class PalmDetectionModel:
    """Palm detection: 192×192 RGB uint8 input → scores + boxes."""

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
    """Hand landmarks: 224×224 RGB uint8 input → confidence + 63 landmarks."""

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
        # Output tensor layout for hand_landmarks_full_224_int8_pc.tflite:
        # [0] handedness score (0 = left, 1 = right)
        # [1] world-landmarks (unused in this pipeline)
        # [2] hand detection confidence
        # [3] 21 landmarks in 224x224 pixel coordinates (63 floats)
        handedness = float(self.interpreter.get_tensor(self.output_details[0]["index"]).squeeze())
        confidence = float(self.interpreter.get_tensor(self.output_details[2]["index"]).squeeze())
        landmarks_pixel = self.interpreter.get_tensor(self.output_details[3]["index"]).squeeze()
        return confidence, landmarks_pixel, handedness


def load_models(models_dir: str = "models") -> Tuple[PalmDetectionModel, HandLandmarksModel]:
    """Load both TFLite models from *models_dir*.

    Returns
    -------
    (PalmDetectionModel, HandLandmarksModel)

    Raises
    ------
    FileNotFoundError
        If either .tflite file is missing.
    """
    models_path = Path(models_dir)
    palm_path = models_path / "033_palm_detection_full_quant_pc_uf_od.tflite"
    hand_path = models_path / "hand_landmarks_full_224_int8_pc.tflite"
    if not palm_path.exists():
        raise FileNotFoundError(f"Palm detection model not found: {palm_path}")
    if not hand_path.exists():
        raise FileNotFoundError(f"Hand landmarks model not found: {hand_path}")
    palm_model = PalmDetectionModel(str(palm_path))
    hand_model = HandLandmarksModel(str(hand_path))
    return palm_model, hand_model
