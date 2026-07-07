"""Tests for storage module."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from storage import (
    delete_template,
    find_next_auto_name,
    load_all_templates,
    load_template,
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


def test_save_template_rejects_invalid_name():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError):
            save_template("../evil", "static", [make_frame()], tmp)


def test_save_template_rejects_invalid_mode():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError):
            save_template("wave", "invalid", [make_frame()], tmp)


def test_load_all_templates_skips_type_error():
    with tempfile.TemporaryDirectory() as tmp:
        save_template("valid", "static", [make_frame()], tmp)
        invalid = Path(tmp) / "invalid.json"
        invalid.write_text('{"name": "x", "mode": "static", "frames": null}')
        templates = load_all_templates(tmp)
        assert len(templates) == 1
        assert templates[0][0] == "valid"


def test_delete_template_rejects_invalid_name():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError):
            delete_template("a/b", tmp)


def test_load_template_directly():
    with tempfile.TemporaryDirectory() as tmp:
        save_template("wave", "dynamic", [make_frame(), make_frame()], tmp)
        path = Path(tmp) / "wave.json"
        name, mode, frames = load_template(path)
        assert name == "wave"
        assert mode == "dynamic"
        assert len(frames) == 2
