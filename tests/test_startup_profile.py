"""Honest Python startup boundaries, without a camera or model inference."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

from workplace_guard import startup


ROOT = Path(__file__).resolve().parents[1]


class Clock:
    now = 10.

    def __call__(self):
        return self.now


def test_marks_are_relative_and_first_occurrence_is_not_overwritten():
    clock = Clock()
    profile = startup.StartupProfile(clock=clock, origin="source_entrypoint")
    assert profile.mark("python_entry") == 0.
    clock.now = 12.
    assert profile.mark("qtcore_import_started") == 2.
    clock.now = 12.3
    profile.mark("qtcore_import_ready")
    clock.now = 13.
    assert profile.mark("qtcore_import_started") == 2.
    report = profile.snapshot()
    assert report["durations_seconds"]["qtcore_import"] == pytest.approx(.3)
    assert report["elapsed_seconds"] == 3.
    assert "excludes OS process creation" in report["measurement_scope"]
    assert "PyInstaller bootloader" in report["measurement_scope"]
    assert "not desktop compositor" in report["measurement_scope"]
    json.dumps(report, allow_nan=False)
    report["milestones_seconds"]["python_entry"] = 999
    assert profile.snapshot()["milestones_seconds"]["python_entry"] == 0.


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1., 9., True, None, 10**400])
def test_invalid_or_backward_clock_cannot_manufacture_a_milestone(bad):
    clock = Clock()
    profile = startup.StartupProfile(clock=clock)
    clock.now = bad
    assert profile.mark("not_finished") is None
    report = profile.snapshot()
    assert not report["milestones_seconds"]
    assert report["elapsed_seconds"] == 0.
    clock.now = 12.
    assert profile.mark("finished") == 2.


def test_measuring_failure_preserves_exception_and_records_real_elapsed_time():
    clock = Clock()
    profile = startup.StartupProfile(clock=clock)
    with pytest.raises(RuntimeError, match="real failure"):
        with profile.measure("settings_load"):
            clock.now = 10.4
            raise RuntimeError("real failure")
    assert profile.snapshot()["durations_seconds"]["settings_load"] == pytest.approx(.4)
    profile.record_duration("settings_load", .1)
    assert profile.snapshot()["durations_seconds"]["settings_load"] == pytest.approx(.4)


def test_concurrent_model_callbacks_share_one_first_milestone():
    profile = startup.StartupProfile()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: profile.mark("models_ready"), range(100)))
    assert len(set(results)) == 1
    assert list(profile.snapshot()["milestones_seconds"]) == ["models_ready"]


def test_accidental_dynamic_metric_names_are_bounded():
    profile = startup.StartupProfile()
    for index in range(200):
        profile.mark(f"phase_{index}")
        profile.record_duration(f"duration_{index}", .1)
    report = profile.snapshot()
    assert len(report["milestones_seconds"]) == len(report["durations_seconds"]) == 128


@pytest.mark.parametrize("name", ["", "PRIVATE PATH", "../secret", "photo.jpg", "x"*100, None])
def test_metric_names_are_internal_identifiers(name):
    with pytest.raises(ValueError):
        startup.StartupProfile().mark(name)


def test_runtime_hook_keeps_first_timestamp_in_one_process(monkeypatch):
    monkeypatch.setattr(sys, "_workplace_guard_startup_record", None, raising=False)
    runpy.run_path(str(ROOT / "scripts" / "runtime_startup.py"))
    record = sys._workplace_guard_startup_record
    runpy.run_path(str(ROOT / "scripts" / "runtime_startup.py"))
    assert sys._workplace_guard_startup_record is record
    assert record["pid"] == os.getpid()


def test_initialize_uses_only_current_process_valid_runtime_hook(monkeypatch):
    monkeypatch.setattr(startup, "_profile", None)
    monkeypatch.setattr(startup, "_MODULE_STARTED_AT", 80.)
    monkeypatch.setattr(startup.time, "monotonic", lambda: 100.)
    monkeypatch.setattr(sys, "_workplace_guard_startup_record", {"pid": os.getpid(), "started_at": 70.}, raising=False)
    profile = startup.initialize(origin="source_entrypoint")
    assert profile.origin == "frozen_python_runtime_hook"
    assert profile.mark("python_entry") == 30.
    assert startup.initialize(origin="python_startup_module") is profile


@pytest.mark.parametrize("record", [None, {}, {"pid": -1, "started_at": 70.},
    {"pid": os.getpid(), "started_at": float("nan")}, {"pid": os.getpid(), "started_at": 110.}])
def test_malformed_or_other_process_origin_cannot_fake_launch_duration(monkeypatch, record):
    monkeypatch.setattr(startup, "_profile", None)
    monkeypatch.setattr(startup, "_MODULE_STARTED_AT", 80.)
    monkeypatch.setattr(startup.time, "monotonic", lambda: 100.)
    monkeypatch.setattr(sys, "_workplace_guard_startup_record", record, raising=False)
    assert startup.initialize(origin="source_entrypoint").snapshot()["elapsed_seconds"] == 20.
    assert startup.snapshot()["origin"] == "source_entrypoint"


def test_importing_startup_does_not_import_camera_qt_or_neural_libraries():
    source = """
import importlib.abc
import sys
class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'cv2', 'numpy', 'torch', 'ultralytics', 'PySide6'}:
            raise AssertionError('Startup imported heavy library: ' + fullname)
sys.meta_path.insert(0, BlockHeavy())
from workplace_guard import startup
startup.initialize(origin='source_entrypoint')
startup.mark('python_entry')
assert 'workplace_guard.camera' not in sys.modules
assert 'workplace_guard.worker' not in sys.modules
assert startup.snapshot()['milestones_seconds']['python_entry'] >= 0
"""
    result = subprocess.run([sys.executable, "-c", source], cwd=ROOT, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_lazy_public_exports_preserve_existing_camera_detection_api():
    import workplace_guard
    from workplace_guard.camera import Camera
    from workplace_guard.detection import Detection
    assert workplace_guard.Camera is Camera
    assert workplace_guard.Detection is Detection
    assert "YOLOPersonDetector" in dir(workplace_guard)
    with pytest.raises(AttributeError):
        getattr(workplace_guard, "no_such_component")


def test_early_main_profile_preserves_qt_before_opencv_order():
    source = """
import importlib.abc
import sys
class CheckOrder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'cv2':
            assert 'PySide6.QtCore' in sys.modules, 'OpenCV loaded before QtCore'
sys.meta_path.insert(0, CheckOrder())
import main
from workplace_guard.gui import app
marks = main.startup.snapshot()['milestones_seconds']
assert marks['python_entry'] <= marks['qtcore_import_started'] <= marks['qtcore_import_ready'] <= marks['python_imports_ready']
assert not {'cv2', 'numpy', 'torch', 'ultralytics'}.intersection(sys.modules)
assert main.parse_args(['--detector=hog']).detector == 'hog'
assert 'cv2' not in sys.modules
main.create_tracker(main.parse_args(['--detector=hog']))
assert 'cv2' in sys.modules
assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", source], cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
