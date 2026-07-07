"""Tests for hardware_layer.camera — minimal, skipped if camera unavailable."""

import pytest
from hardware_layer.camera import create_camera


def test_camera_initial_state():
    """Camera should start with no capture device."""
    cam = create_camera()
    assert cam._cap is None


@pytest.mark.skip(reason="no camera device available on CI/headless")
def test_camera_open_and_release():
    """Open and release the default camera (requires real hardware)."""
    cam = create_camera()
    try:
        opened = cam.open()
        if not opened:
            pytest.skip("no camera device found")
        assert cam._cap is not None
        assert cam._cap.isOpened()
    finally:
        cam.release()
    assert cam._cap is None
