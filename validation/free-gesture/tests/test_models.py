"""Tests for hardware_layer.models — requires .tflite model files on disk."""

import pytest
from hardware_layer.models import load_models


def test_load_models():
    """Load both TFLite models and verify expected input dimensions."""
    palm, hand = load_models("models")
    assert palm.input_height == 192
    assert palm.input_width == 192
    assert hand.input_height == 224
    assert hand.input_width == 224
