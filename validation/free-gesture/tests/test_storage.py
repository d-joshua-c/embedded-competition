"""Tests for storage module."""

from __future__ import annotations

import tempfile
from pathlib import Path

from storage import (
    delete_template,
    find_next_auto_name,
    load_all_templates,
    save_template,
)


def make_frame():
    return [(0.0, 0.0, 0.0)] * 21


def test_save_and_load_template():
    with tempfile.TemporaryDirectory() as tmp:
        save_template("thumbs_up", "static", [make_frame()], tmp)
        templates = load_all_templates(tmp)
        assert len(templates) == 1
        name, mode, frames = templates[0]
        assert name == "thumbs_up"
        assert mode == "static"
        assert len(frames) == 1
        assert frames[0] == make_frame()


def test_delete_template():
    with tempfile.TemporaryDirectory() as tmp:
        save_template("wave", "dynamic", [make_frame(), make_frame()], tmp)
        assert delete_template("wave", tmp)
        assert not delete_template("wave", tmp)
        assert len(load_all_templates(tmp)) == 0


def test_find_next_auto_name():
    with tempfile.TemporaryDirectory() as tmp:
        save_template("gesture_001", "static", [make_frame()], tmp)
        save_template("gesture_005", "dynamic", [make_frame()], tmp)
        assert find_next_auto_name(tmp) == "gesture_006"


def test_find_next_auto_name_empty_dir():
    with tempfile.TemporaryDirectory() as tmp:
        assert find_next_auto_name(tmp) == "gesture_001"


def test_load_all_templates_skips_invalid():
    with tempfile.TemporaryDirectory() as tmp:
        save_template("valid", "static", [make_frame()], tmp)
        invalid = Path(tmp) / "invalid.json"
        invalid.write_text("not json")
        templates = load_all_templates(tmp)
        assert len(templates) == 1
        assert templates[0][0] == "valid"
