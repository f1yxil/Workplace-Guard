"""Startup timings must describe real milestones and preserve a responsive GUI."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.gui.app import MainWindow
from workplace_guard.identity import OwnerProfile
from workplace_guard.settings import SettingsStore, defaults
from workplace_guard.worker import VisionWorker


def test_first_unknown_result_is_not_reported_as_settled_security():
    worker = VisionWorker(defaults())
    worker._startup_stage = Mock()
    result = SimpleNamespace(tracks=[], identities=[], status={"state": "UNKNOWN",
        "protection_observation": {"confirmed": True}})
    worker._record_initial_analysis(result)
    worker._startup_stage.assert_called_once_with("first_analysis_result_seconds")


def test_real_person_owner_and_settled_result_have_distinct_milestones():
    worker = VisionWorker(defaults())
    worker._startup_stage = Mock()
    result = SimpleNamespace(tracks=[SimpleNamespace(visible=True, state="confirmed")],
        identities=[SimpleNamespace(status="owner", owner_basis="OWNER_FACE_CONFIRMED")],
        status={"state": "SAFE", "protection_observation": {"confirmed": True}})
    worker._record_initial_analysis(result)
    assert [call.args[0] for call in worker._startup_stage.call_args_list] == [
        "first_analysis_result_seconds", "first_confirmed_person_seconds",
        "first_owner_face_confirmation_seconds", "first_settled_security_decision_seconds"]
    worker._startup_stage.reset_mock()
    result.identities[0].owner_basis = "OWNER_TRACK_CONTINUITY"
    result.status["protection_observation"]["confirmed"] = False
    worker._record_initial_analysis(result)
    assert worker._startup_stage.call_count == 2


def test_optional_startup_work_waits_until_first_paint(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load() | {"monitor_on_start": True, "close_to_tray": False}
    window = MainWindow(settings, store, OwnerProfile(tmp_path / "owner"),
        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"))
    window._prefetch_metadata_after_paint = True
    monitor, metadata = Mock(), Mock()
    monkeypatch.setattr(window, "start_monitoring", monitor)
    monkeypatch.setattr("workplace_guard.camera_devices.prefetch_camera_devices", metadata)
    try:
        for _ in range(20):
            app.processEvents()
        monitor.assert_not_called()
        metadata.assert_not_called()
        window.show()
        for _ in range(20):
            app.processEvents()
        assert window._startup_painted
        monitor.assert_called_once()
        metadata.assert_called_once()
        window.repaint()
        app.processEvents()
        monitor.assert_called_once()
    finally:
        window._closing = True
        window.close()
        app.processEvents()


def test_launch_profiler_ignores_partial_or_unrelated_logs():
    spec = importlib.util.spec_from_file_location("launch_tool", Path(__file__).resolve().parents[1] /
                                             "scripts" / "profile_gui_launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.first_paint_profile("profile not ready") is None
    assert module.first_paint_profile("Startup first Qt main-window paint: {'unfinished'") is None
    report = {"milestones_seconds": {"main_window_first_paint": 1.2}}
    assert module.first_paint_profile("Startup first Qt main-window paint: " + repr(report)) == report
