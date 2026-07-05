"""
TFLite model loading and inference module.

Provides clean interface for palm detection and hand landmarks models,
abstracting away TFLite runtime details.

Model specifications (from STM32 995 example):
- Palm Detection: 192×192 INT8 input, outputs scores and boxes
- Hand Landmarks: 224×224 INT8 input, outputs confidence and 63 landmarks (21×3)
"""

import numpy as np
import tensorflow as tf
import cv2
from typing import Tuple, Optional, List
from pathlib import Path


class PalmDetectionModel:
    """Palm detection model (192×192 INT8)."""
    
    def __init__(self, model_path: str):
        """
        Load palm detection model.
        
        Args:
            model_path: Path to .tflite model file
        """
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        # Get input/output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Input shape: (1, 192, 192, 3)
        self.input_shape = self.input_details[0]['shape']
        self.input_height = self.input_shape[1]
        self.input_width = self.input_shape[2]
    
    def infer(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on input image.
        
        Args:
            image: RGB image as numpy array (H, W, 3), uint8
            
        Returns:
            Tuple of (scores, boxes) arrays
            - scores: (2016, 1) confidence scores
            - boxes: (2016, 18) bounding box coordinates
        """
        # Preprocess: resize to model input size
        resized = cv2.resize(image, (self.input_width, self.input_height))
        
        # Add batch dimension
        input_data = np.expand_dims(resized, axis=0).astype(np.uint8)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Get outputs
        # Output 0: scores (1, 2016, 1)
        # Output 1: boxes (1, 2016, 18)
        scores = self.interpreter.get_tensor(self.output_details[0]['index'])
        boxes = self.interpreter.get_tensor(self.output_details[1]['index'])
        
        # Remove batch dimension
        scores = scores.squeeze(axis=0)  # (2016, 1)
        boxes = boxes.squeeze(axis=0)    # (2016, 18)
        
        return scores, boxes


class HandLandmarksModel:
    """Hand landmarks model (224×224 INT8)."""
    
    def __init__(self, model_path: str):
        """
        Load hand landmarks model.
        
        Args:
            model_path: Path to .tflite model file
        """
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        # Get input/output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Input shape: (1, 224, 224, 3)
        self.input_shape = self.input_details[0]['shape']
        self.input_height = self.input_shape[1]
        self.input_width = self.input_shape[2]
    
    def infer(self, image: np.ndarray) -> Tuple[float, np.ndarray, float]:
        """
        Run inference on cropped hand image.
        
        Args:
            image: RGB image of hand region (H, W, 3), uint8
            
        Returns:
            Tuple of (confidence, landmarks, handedness)
            - confidence: Detection confidence score
            - landmarks: (63,) array of raw landmark coordinates in pixel space (0-224)
            - handedness: Handedness score (0=left, 1=right)
        """
        # Preprocess: resize to model input size
        resized = cv2.resize(image, (self.input_width, self.input_height))
        
        # Add batch dimension
        input_data = np.expand_dims(resized, axis=0).astype(np.uint8)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Get outputs
        # Output 0: handedness (1, 1) - 0=left, 1=right
        # Output 1: landmarks normalized (1, 63) - small range, not useful
        # Output 2: confidence (1, 1) - always 0?
        # Output 3: landmarks pixel (1, 63) - raw coordinates in 0-224 range
        handedness = self.interpreter.get_tensor(self.output_details[0]['index'])
        landmarks_pixel = self.interpreter.get_tensor(self.output_details[3]['index'])
        confidence = self.interpreter.get_tensor(self.output_details[2]['index'])
        
        # Remove batch dimension
        handedness_score = float(handedness.squeeze())
        landmarks_array = landmarks_pixel.squeeze()  # (63,) in pixel coordinates
        confidence_score = float(confidence.squeeze())
        
        return confidence_score, landmarks_array, handedness_score


def load_models(models_dir: str = "models") -> Tuple[PalmDetectionModel, HandLandmarksModel]:
    """
    Load both models from directory.
    
    Args:
        models_dir: Directory containing .tflite files
        
    Returns:
        Tuple of (palm_detection_model, hand_landmarks_model)
    """
    models_path = Path(models_dir)
    
    palm_model_path = models_path / "033_palm_detection_full_quant_pc_uf_od.tflite"
    hand_model_path = models_path / "hand_landmarks_full_224_int8_pc.tflite"
    
    if not palm_model_path.exists():
        raise FileNotFoundError(f"Palm detection model not found: {palm_model_path}")
    if not hand_model_path.exists():
        raise FileNotFoundError(f"Hand landmarks model not found: {hand_model_path}")
    
    palm_model = PalmDetectionModel(str(palm_model_path))
    hand_model = HandLandmarksModel(str(hand_model_path))
    
    return palm_model, hand_model
