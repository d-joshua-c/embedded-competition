"""
JSON/JSONL serialization module.

Produces output matching the design spec:
- landmarks.jsonl: One line per frame with hand landmarks
- imu.jsonl: One line per IMU sample
- session.json: Session metadata

Reference: docs/superpowers/specs/2026-07-05-handmotion-recorder-design.md
"""

import json
import time
from typing import List, Dict, Any, Optional
from pathlib import Path


def serialize_landmarks_jsonl(frame_id: int, landmarks: List[List[float]], 
                              confidence: float, timestamp: Optional[float] = None) -> str:
    """
    Serialize hand landmarks to JSONL format.
    
    Matches design spec:
    {"t": 1720170600.123, "frame_id": 1, "hand": 0, "landmarks": [[x0,y0,z0], ...], "confidence": 0.92}
    
    Args:
        frame_id: Frame sequence number
        landmarks: List of 21 [x, y, z] coordinates
        confidence: Detection confidence (0-1)
        timestamp: Unix timestamp (default: current time)
        
    Returns:
        JSONL line (without newline)
    """
    if timestamp is None:
        timestamp = time.time()
    
    data = {
        "t": timestamp,
        "frame_id": frame_id,
        "hand": 0,  # Single hand for now
        "landmarks": landmarks,
        "confidence": confidence
    }
    
    return json.dumps(data, separators=(',', ':'))


def serialize_imu_jsonl(accel: List[float], gyro: List[float],
                        timestamp: Optional[float] = None) -> str:
    """
    Serialize IMU data to JSONL format.
    
    Matches design spec:
    {"t": 1720170600.100, "accel": [0.1, -0.2, 9.8], "gyro": [0.01, -0.02, 0.001]}
    
    Args:
        accel: [x, y, z] acceleration in m/s²
        gyro: [x, y, z] angular velocity in °/s
        timestamp: Unix timestamp (default: current time)
        
    Returns:
        JSONL line (without newline)
    """
    if timestamp is None:
        timestamp = time.time()
    
    data = {
        "t": timestamp,
        "accel": accel,
        "gyro": gyro
    }
    
    return json.dumps(data, separators=(',', ':'))


def serialize_session_metadata(session_id: str, start_time: str,
                               end_time: Optional[str] = None,
                               frame_count: int = 0,
                               imu_sample_count: int = 0,
                               mark_count: int = 0) -> str:
    """
    Serialize session metadata to JSON format.
    
    Matches design spec:
    {
      "session_id": "DC001",
      "start_time": "2026-07-05T14:30:00Z",
      "end_time": "2026-07-05T14:35:00Z",
      "video": { "codec": "H.264", "width": 800, "height": 480, "fps": 30 },
      "nn": { "model": "hand_landmarks", "input_size": [224, 224], "landmarks_count": 21 },
      "imu": { "sensor": "QMI8658A", "sample_rate_hz": 100 }
    }
    
    Args:
        session_id: Session identifier (e.g., "DC001")
        start_time: ISO 8601 start time
        end_time: ISO 8601 end time (None if still recording)
        frame_count: Total frames recorded
        imu_sample_count: Total IMU samples recorded
        mark_count: Total bookmarks inserted
        
    Returns:
        Formatted JSON string
    """
    data = {
        "session_id": session_id,
        "start_time": start_time,
        "end_time": end_time,
        "video": {
            "codec": "JPEG",  # Using JPEG on MacBook (H.264 unavailable)
            "width": 800,
            "height": 480
        },
        "nn": {
            "model": "hand_landmarks",
            "input_size": [224, 224],
            "landmarks_count": 21
        },
        "imu": {
            "sensor": "mock",  # Mock IMU on MacBook
            "sample_rate_hz": 100
        },
        "frames": frame_count,
        "imu_samples": imu_sample_count,
        "marks": mark_count
    }
    
    return json.dumps(data, indent=2)


def serialize_mark_json(frame_id: int, timestamp: Optional[float] = None) -> str:
    """
    Serialize bookmark to JSON format.
    
    Matches design spec:
    {"frame_id": 123, "tick": 1720170600123}
    
    Args:
        frame_id: Frame number when bookmark was inserted
        timestamp: Unix timestamp (default: current time)
        
    Returns:
        JSON line (without newline)
    """
    if timestamp is None:
        timestamp = time.time()
    
    data = {
        "frame_id": frame_id,
        "tick": int(timestamp * 1000)  # Convert to milliseconds
    }
    
    return json.dumps(data, separators=(',', ':'))
