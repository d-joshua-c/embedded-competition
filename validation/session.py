"""
Session management module.

Replicates STM32's app_session.c logic:
- Session directory creation (DC001, DC002, ...)
- File management (landmarks.jsonl, imu.jsonl, session.json)
- Bookmark insertion

Reference: docs/superpowers/specs/2026-07-05-handmotion-recorder-design.md
"""

import os
import json
from typing import Optional
from pathlib import Path
from datetime import datetime, timezone

from serializer import (serialize_landmarks_jsonl, serialize_imu_jsonl,
                        serialize_session_metadata, serialize_mark_json)


class Session:
    """Recording session management."""
    
    def __init__(self, base_dir: str = "output"):
        """
        Initialize session manager.
        
        Args:
            base_dir: Base directory for session storage
        """
        self.base_dir = Path(base_dir)
        self.session_id: Optional[str] = None
        self.session_dir: Optional[Path] = None
        self.start_time: Optional[str] = None
        self.frame_count: int = 0
        self.imu_sample_count: int = 0
        self.mark_count: int = 0
        self.is_active: bool = False
        
        # File handles
        self._landmarks_file = None
        self._imu_file = None
        self._marks_file = None
    
    def _find_next_session_id(self) -> str:
        """
        Find next available session ID.
        
        Scans base_dir for existing DC* directories and returns next ID.
        
        Returns:
            Session ID string (e.g., "DC001")
        """
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        max_id = 0
        for item in self.base_dir.iterdir():
            if item.is_dir() and item.name.startswith("DC"):
                try:
                    num = int(item.name[2:])
                    max_id = max(max_id, num)
                except ValueError:
                    continue
        
        return f"DC{max_id + 1:03d}"
    
    def create(self) -> bool:
        """
        Create new recording session.
        
        Returns:
            True if session created successfully, False otherwise
        """
        self.session_id = self._find_next_session_id()
        self.session_dir = self.base_dir / self.session_id
        
        # Create session directory
        self.session_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize file paths
        self.landmarks_path = self.session_dir / "landmarks.jsonl"
        self.imu_path = self.session_dir / "imu.jsonl"
        self.marks_path = self.session_dir / "marks.json"
        self.meta_path = self.session_dir / "session.json"
        
        # Open files for writing
        self._landmarks_file = open(self.landmarks_path, 'w')
        self._imu_file = open(self.imu_path, 'w')
        self._marks_file = open(self.marks_path, 'w')
        
        # Initialize counters
        self.start_time = datetime.now(timezone.utc).isoformat()
        self.frame_count = 0
        self.imu_sample_count = 0
        self.mark_count = 0
        self.is_active = True
        
        return True
    
    def write_landmarks(self, landmarks_jsonl: str):
        """
        Write landmarks JSONL line to file.
        
        Args:
            landmarks_jsonl: Serialized JSONL line
        """
        if self._landmarks_file and self.is_active:
            self._landmarks_file.write(landmarks_jsonl + '\n')
            self.frame_count += 1
    
    def write_imu(self, imu_jsonl: str):
        """
        Write IMU JSONL line to file.
        
        Args:
            imu_jsonl: Serialized JSONL line
        """
        if self._imu_file and self.is_active:
            self._imu_file.write(imu_jsonl + '\n')
            self.imu_sample_count += 1
    
    def add_mark(self, frame_id: int):
        """
        Add bookmark to marks file.
        
        Args:
            frame_id: Current frame number
        """
        if self._marks_file and self.is_active:
            mark_json = serialize_mark_json(frame_id)
            self._marks_file.write(mark_json + '\n')
            self.mark_count += 1
    
    def close(self):
        """Close session and write metadata."""
        if not self.is_active:
            return
        
        # Close data files
        if self._landmarks_file:
            self._landmarks_file.close()
        if self._imu_file:
            self._imu_file.close()
        if self._marks_file:
            self._marks_file.close()
        
        # Write session metadata
        end_time = datetime.now(timezone.utc).isoformat()
        metadata = serialize_session_metadata(
            session_id=self.session_id,
            start_time=self.start_time,
            end_time=end_time,
            frame_count=self.frame_count,
            imu_sample_count=self.imu_sample_count,
            mark_count=self.mark_count
        )
        
        with open(self.meta_path, 'w') as f:
            f.write(metadata + '\n')
        
        self.is_active = False
    
    def sync(self):
        """Flush file buffers to disk."""
        if self._landmarks_file:
            self._landmarks_file.flush()
        if self._imu_file:
            self._imu_file.flush()
        if self._marks_file:
            self._marks_file.flush()
    
    def __enter__(self):
        """Context manager entry."""
        self.create()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False
