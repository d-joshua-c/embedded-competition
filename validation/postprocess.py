"""
Post-processing module for hand landmark detection.

Replicates the logic from STM32's ld.c:
- Palm detection: Score thresholding + NMS
- Landmark decoding: Convert raw model output to normalized coordinates

Reference: docs/STM32N647/04_Source_Code/SoftwarePackage/Projects/99_Applications/
           995_AI_Hand_Landmarks/Appli/Core/Src/ld.c
"""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

# Constants matching ld.h
LD_WIDTH = 224.0
LD_HEIGHT = 224.0
LD_LANDMARKS_NB = 21
LD_BINDING_NB = 21
LD_PROB_THRESHOLD = 0.01  # Very low threshold for validation

# Bone connections matching ld.c
LD_BINDINGS_IDX = [
    [0, 1], [1, 2], [2, 3], [3, 4],  # Thumb
    [0, 5], [5, 6], [6, 7], [7, 8],  # Index
    [5, 9], [9, 10], [10, 11], [11, 12],  # Middle
    [9, 13], [13, 14], [14, 15], [15, 16],  # Ring
    [13, 17], [17, 18], [18, 19], [19, 20],  # Pinky
    [0, 17]  # Palm
]


@dataclass
class HandDetection:
    """Single hand detection result."""
    bbox: Optional[np.ndarray] = None  # [y1, x1, y2, x2] normalized
    confidence: float = 0.0
    landmarks: Optional[np.ndarray] = None  # (21, 2) normalized coordinates
    handedness: float = 0.0  # 0=left, 1=right


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, 
                        iou_threshold: float = 0.3,
                        max_detections: int = 10) -> List[int]:
    """
    Apply Non-Maximum Suppression to filter overlapping boxes.
    
    Args:
        boxes: (N, 4) array of [y1, x1, y2, x2]
        scores: (N,) array of confidence scores
        iou_threshold: IoU threshold for suppression
        max_detections: Maximum number of detections to return
        
    Returns:
        List of indices of selected boxes
    """
    if len(boxes) == 0:
        return []
    
    # Sort by score descending
    indices = np.argsort(scores)[::-1]
    
    selected = []
    while len(indices) > 0 and len(selected) < max_detections:
        # Pick the box with highest score
        current = indices[0]
        selected.append(current)
        
        if len(indices) == 1:
            break
        
        # Calculate IoU with remaining boxes
        current_box = boxes[current]
        remaining_boxes = boxes[indices[1:]]
        
        # Intersection coordinates
        y1 = np.maximum(current_box[0], remaining_boxes[:, 0])
        x1 = np.maximum(current_box[1], remaining_boxes[:, 1])
        y2 = np.minimum(current_box[2], remaining_boxes[:, 2])
        x2 = np.minimum(current_box[3], remaining_boxes[:, 3])
        
        # Intersection area
        intersection = np.maximum(0, y2 - y1) * np.maximum(0, x2 - x1)
        
        # Union area
        current_area = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
        remaining_areas = (remaining_boxes[:, 2] - remaining_boxes[:, 0]) * \
                         (remaining_boxes[:, 3] - remaining_boxes[:, 1])
        union = current_area + remaining_areas - intersection
        
        # IoU
        iou = intersection / np.maximum(union, 1e-6)
        
        # Keep boxes with IoU below threshold
        keep_mask = iou < iou_threshold
        indices = indices[1:][keep_mask]
    
    return selected


def decode_landmarks(raw_landmarks: np.ndarray) -> np.ndarray:
    """
    Decode raw model output to normalized coordinates.
    
    The model outputs normalized coordinates directly (0-1 range),
    so no division by LD_WIDTH is needed.
    
    Args:
        raw_landmarks: (63,) array of raw landmark coordinates [x0,y0,z0, x1,y1,z1, ...]
        
    Returns:
        (21, 2) array of normalized (x, y) coordinates
    """
    landmarks = np.zeros((LD_LANDMARKS_NB, 2), dtype=np.float32)
    
    for i in range(LD_LANDMARKS_NB):
        landmarks[i, 0] = raw_landmarks[i * 3 + 0]  # x (already normalized)
        landmarks[i, 1] = raw_landmarks[i * 3 + 1]  # y (already normalized)
    
    # Clamp to [0, 1] range
    landmarks = np.clip(landmarks, 0.0, 1.0)
    
    return landmarks


def process_hand_landmarks(confidence: float, raw_landmarks: np.ndarray,
                           probability_threshold: float = LD_PROB_THRESHOLD) -> Optional[np.ndarray]:
    """
    Process hand landmarks model output.
    
    Matches ld.c logic:
    - Check if confidence exceeds threshold
    - Decode raw landmarks to normalized coordinates
    
    Args:
        confidence: Detection confidence score
        raw_landmarks: (63,) array of raw landmark coordinates
        probability_threshold: Minimum confidence threshold
        
    Returns:
        (21, 2) array of normalized landmarks, or None if below threshold
    """
    if confidence < probability_threshold:
        return None
    
    landmarks = decode_landmarks(raw_landmarks)
    return landmarks


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Apply sigmoid function to convert logits to probabilities."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def process_palm_detection(scores: np.ndarray, boxes: np.ndarray,
                           confidence_threshold: float = 0.5,
                           iou_threshold: float = 0.3) -> List[dict]:
    """
    Process palm detection model output.
    
    The model outputs raw logits, so we apply sigmoid to get probabilities.
    Each box has 9 keypoints × 2 coordinates = 18 values.
    
    Args:
        scores: (2016, 1) raw logit scores
        boxes: (2016, 18) box coordinates (9 keypoints × 2)
        confidence_threshold: Minimum confidence to keep detection
        iou_threshold: IoU threshold for NMS
        
    Returns:
        List of detection dicts with 'bbox' and 'confidence'
    """
    # Apply sigmoid to convert logits to probabilities
    scores_flat = sigmoid(scores.flatten())
    
    # Filter by confidence
    valid_mask = scores_flat > confidence_threshold
    valid_scores = scores_flat[valid_mask]
    valid_boxes = boxes[valid_mask]
    
    if len(valid_scores) == 0:
        return []
    
    # Convert keypoints to bounding boxes
    # Each box has 9 keypoints × 2 coordinates = 18 values
    # Reshape to (N, 9, 2) and get min/max
    keypoints = valid_boxes.reshape(-1, 9, 2)
    
    bboxes = np.zeros((len(keypoints), 4))
    for i in range(len(keypoints)):
        x_min = keypoints[i, :, 0].min()
        y_min = keypoints[i, :, 1].min()
        x_max = keypoints[i, :, 0].max()
        y_max = keypoints[i, :, 1].max()
        bboxes[i] = [y_min, x_min, y_max, x_max]
    
    # Apply NMS
    selected_indices = non_max_suppression(bboxes, valid_scores, iou_threshold)
    
    # Create detections
    detections = []
    for idx in selected_indices:
        detection = {
            'bbox': bboxes[idx],
            'confidence': float(valid_scores[idx])
        }
        detections.append(detection)
    
    return detections
