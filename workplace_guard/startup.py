"""Small process-local startup timings; importing this module opens no devices.

The earliest frozen measurement is a Python runtime hook, not OS process
creation or the PyInstaller bootloader. A Qt paint event measures application
painting, not presentation by the desktop compositor. Reports state that scope.
"""
from __future__ import annotations

import math
import os
import re
import sys
import threading
import time
from contextlib import contextmanager


_MODULE_STARTED_AT = time.monotonic()
_NAME = re.compile(r"[a-z][a-z0-9_]{0,79}\Z")
_ORIGINS = {"source_entrypoint", "frozen_python_runtime_hook", "python_startup_module"}
_DURATION_MARKS = {
    "python_imports": ("python_entry", "python_imports_ready"),
    "qtcore_import": ("qtcore_import_started", "qtcore_import_ready"),
    "opencv_import": ("opencv_import_started", "opencv_import_ready"),
    "cv_components_import": ("cv_components_import_started", "cv_components_import_ready"),
    "gui_module_import": ("gui_module_import_started", "gui_module_import_ready"),
    "qapplication_creation": ("qapplication_started", "qapplication_ready"),
    "settings_load": ("settings_load_started", "settings_loaded"),
    "main_window_creation": ("main_window_creation_started", "main_window_created"),
    "gui_until_first_paint": ("gui_entry", "main_window_first_paint"),
    "native_window_show": ("main_window_show_requested", "main_window_show_returned"),
}


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError("Startup metric names must be short lowercase identifiers")
    return value


class StartupProfile:
    """First occurrence of each milestone, guarded for background model loaders."""

    def __init__(self, *, clock=time.monotonic, started_at=None, origin="python_startup_module"):
        now = clock()
        started_at = now if started_at is None else started_at
        if not _finite(now) or not _finite(started_at) or started_at > now or started_at < 0:
            raise ValueError("Startup clock must be finite and monotonic")
        if origin not in _ORIGINS:
            raise ValueError("Unknown startup measurement origin")
        self.origin = origin
        self._clock, self._started_at = clock, float(started_at)
        self._last_at = float(now)
        self._marks, self._durations = {}, {}
        self._lock = threading.RLock()

    def mark(self, name):
        name = _name(name)
        with self._lock:
            if name in self._marks:
                return self._marks[name]
            if len(self._marks) >= 128:
                return None
            now = self._clock()
            if not _finite(now) or now < self._last_at:
                return None
            self._last_at = float(now)
            self._marks[name] = float(now - self._started_at)
            return self._marks[name]

    def record_duration(self, name, seconds):
        name = _name(name)
        if not _finite(seconds) or seconds < 0:
            return None
        with self._lock:
            if name not in self._durations and len(self._durations) >= 128:
                return None
            return self._durations.setdefault(name, float(seconds))

    @contextmanager
    def measure(self, name):
        name = _name(name)
        started = self._clock()
        try:
            yield
        finally:
            ended = self._clock()
            if _finite(started) and _finite(ended) and ended >= started:
                self.record_duration(name, ended - started)

    def snapshot(self):
        with self._lock:
            now = self._clock()
            if _finite(now) and now >= self._last_at:
                self._last_at = float(now)
            marks, durations = dict(self._marks), dict(self._durations)
            for name, (start, end) in _DURATION_MARKS.items():
                if start in marks and end in marks and marks[end] >= marks[start]:
                    durations.setdefault(name, marks[end] - marks[start])
            return {
                "schema_version": 1,
                "origin": self.origin,
                "measurement_scope": (
                    "Process-relative Python monotonic timings from the indicated origin; "
                    "excludes OS process creation and PyInstaller bootloader startup. "
                    "First paint means a Qt paint event, not desktop compositor presentation."
                ),
                "elapsed_seconds": max(0., self._last_at - self._started_at),
                "milestones_seconds": marks,
                "durations_seconds": durations,
            }


_profile = None
_profile_lock = threading.RLock()


def initialize(*, origin="python_startup_module"):
    """Initialize once, using an earlier validated runtime-hook timestamp if any."""
    global _profile
    with _profile_lock:
        if _profile is None:
            record = getattr(sys, "_workplace_guard_startup_record", None)
            now = time.monotonic()
            if (isinstance(record, dict) and record.get("pid") == os.getpid()
                    and _finite(record.get("started_at")) and 0 <= record["started_at"] <= now):
                started_at = record["started_at"]
                origin = "frozen_python_runtime_hook"
            else:
                started_at = _MODULE_STARTED_AT
            _profile = StartupProfile(clock=time.monotonic, started_at=started_at, origin=origin)
        return _profile


def mark(name):
    return initialize().mark(name)


def record_duration(name, seconds):
    return initialize().record_duration(name, seconds)


def measure(name):
    return initialize().measure(name)


def snapshot():
    return initialize().snapshot()
