"""Tests for gesture_core.trigger."""

from __future__ import annotations

import logging

from gesture_core.trigger import LoggingTrigger, TriggerInterface


class CapturingTrigger(TriggerInterface):
    """Test trigger that records events."""

    def __init__(self):
        self.events: list = []
        self._last_static: str | None = None

    def on_static_state(self, gesture, is_active):
        if is_active:
            if gesture == self._last_static:
                return
            if self._last_static is not None:
                self.events.append(("static", self._last_static, False))
            self.events.append(("static", gesture, True))
            self._last_static = gesture
        else:
            if self._last_static is not None:
                self.events.append(("static", self._last_static, False))
                self._last_static = None

    def on_dynamic_pulse(self, gesture):
        self.events.append(("dynamic", gesture))


def test_capturing_trigger_static_active():
    trig = CapturingTrigger()
    trig.on_static_state("open", True)
    assert trig.events == [("static", "open", True)]


def test_capturing_trigger_static_dedup():
    trig = CapturingTrigger()
    trig.on_static_state("open", True)
    trig.on_static_state("open", True)
    assert trig.events == [("static", "open", True)]


def test_capturing_trigger_static_inactive():
    trig = CapturingTrigger()
    trig.on_static_state("open", True)
    trig.on_static_state("open", False)
    assert trig.events == [
        ("static", "open", True),
        ("static", "open", False),
    ]


def test_capturing_trigger_static_direct_transition():
    trig = CapturingTrigger()
    trig.on_static_state("open", True)
    trig.on_static_state("fist", True)
    assert trig.events == [
        ("static", "open", True),
        ("static", "open", False),
        ("static", "fist", True),
    ]


def test_capturing_trigger_spurious_inactive():
    trig = CapturingTrigger()
    trig.on_static_state(None, False)
    assert trig.events == []


def test_capturing_trigger_dynamic_pulse():
    trig = CapturingTrigger()
    trig.on_dynamic_pulse("wave")
    assert trig.events == [("dynamic", "wave")]


def test_logging_trigger_uses_logger(caplog):
    logger = logging.getLogger("test_trigger")
    trig = LoggingTrigger(logger=logger)
    with caplog.at_level(logging.INFO, logger="test_trigger"):
        trig.on_static_state("open", True)
    assert "[STATIC] open active" in caplog.text


def test_logging_trigger_direct_transition(caplog):
    trig = LoggingTrigger()
    with caplog.at_level(logging.INFO):
        trig.on_static_state("open", True)
        trig.on_static_state("fist", True)
    messages = [r.message for r in caplog.records]
    assert messages == [
        "[STATIC] open active",
        "[STATIC] open inactive",
        "[STATIC] fist active",
    ]
