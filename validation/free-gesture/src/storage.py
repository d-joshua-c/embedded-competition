"""Per-gesture JSON template storage."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)

from gesture_core.landmarks import LandmarkFrame, frame_from_list, frame_to_list


Template = Tuple[str, str, List[LandmarkFrame]]  # (name, mode, frames)

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(
            f"invalid template name: {name!r}; "
            "use 1-64 letters, digits, underscores, or hyphens"
        )


def save_template(
    name: str,
    mode: str,
    frames: List[LandmarkFrame],
    templates_dir: str,
) -> Path:
    """Save a template as a single JSON file.

    Args:
        name: Gesture name (used as filename stem).
        mode: "static" or "dynamic".
        frames: List of landmark frames to persist.
        templates_dir: Directory where templates are stored.

    Returns:
        Path to the written JSON file.
    """
    _validate_name(name)
    if mode not in {"static", "dynamic"}:
        raise ValueError(f"invalid mode: {mode!r}; must be 'static' or 'dynamic'")
    path = Path(templates_dir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "name": name,
        "mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frames": [frame_to_list(f) for f in frames],
    }
    path.write_text(json.dumps(data, indent=2))
    return path


def load_template(path: Path) -> Template:
    """Load a single template file."""
    data = json.loads(path.read_text())
    name = data["name"]
    mode = data["mode"]
    frames = [frame_from_list(f) for f in data["frames"]]
    return name, mode, frames


def load_all_templates(templates_dir: str) -> List[Template]:
    """Load all JSON templates from a directory.

    Invalid files are skipped with a warning.
    """
    templates: List[Template] = []
    path = Path(templates_dir)
    if not path.exists():
        return templates
    for file_path in sorted(path.glob("*.json")):
        try:
            templates.append(load_template(file_path))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.warning("Failed to load template %s: %s", file_path, e)
    return templates


def delete_template(name: str, templates_dir: str) -> bool:
    """Delete a template file. Returns True if it existed."""
    _validate_name(name)
    path = Path(templates_dir) / f"{name}.json"
    if path.is_file():
        path.unlink()
        return True
    return False


def find_next_auto_name(templates_dir: str) -> str:
    """Find the next auto-generated name like gesture_001."""
    path = Path(templates_dir)
    max_num = 0
    if path.exists():
        for p in path.glob("gesture_*.json"):
            try:
                num = int(p.stem.split("_")[1])
                max_num = max(max_num, num)
            except (IndexError, ValueError):
                pass
    return f"gesture_{max_num + 1:03d}"
