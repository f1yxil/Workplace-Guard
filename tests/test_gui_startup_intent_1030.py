"""Cancelable cold startup using safe Qt workers, without camera/model access."""

import os
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.gui.app import MainWindow
from workplace_guard.identity import OwnerProfile
from workplace_guard.settings import SettingsStore

pytestmark = pytest.mark.usefixtures("authorized_camera_api")


class SafeDelayedWorker(QObject):
    result_ready = Signal(object)
    status = Signal(str)
    error = Signal(str)
    fatal_error = Signal(str)
    event_ready = Signal(object)
    sample_ready = Signal(object)
    metrics_ready = Signal(object)
    enrollment_ready = Signal()
    profile_saved = Signal()
    finished = Signal()

    def __init__(self, settings, mode="monitor"):
        super().__init__()
        self.mode = mode
        self.running = False
        self.request_stop = Mock()
        self.origins = []

    def set_startup_origin(self, requested_at):
        self.origins.append(requested_at)

    def start(self):
        self.running = True

    def isRunning(self):
        return self.running

    def wait(self, *args):
        raise AssertionError("GUI must not synchronously wait for workers")

    def take_frame(self):
        return None

    def complete(self):
        self.running = False
        self.finished.emit()


@pytest.fixture
def cold_window(tmp_path, monkeypatch):
    # Keep a strong QApplication reference through cleanup, including queued
    # deferred callbacks. This also makes this module safe in a larger suite.
    app = QApplication.instance() or QApplication([])
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load() | {
        "setup_complete": True, "close_to_tray": False, "monitor_on_start": False,
    }
    window = MainWindow(settings, store, OwnerProfile(tmp_path / "owner"),
                        EventStore(tmp_path / "events.sqlite3"),
                        SnapshotStore(tmp_path / "snapshots"))
    created = []
    imports = []

    def factory(settings, mode="monitor"):
        worker = SafeDelayedWorker(settings, mode)
        created.append(worker)
        return worker

    def ensure_safe_worker_class():
        if window.worker_factory is None:
            imports.append("deferred import")
            window.worker_factory = factory

    monkeypatch.setattr(window, "_ensure_worker_class", ensure_safe_worker_class)
    yield window, app, created, imports, factory
    window._closing = True
    if window.worker is not None:
        window.worker.complete()
    window.close()
    app.processEvents()


def test_cold_start_yields_to_gui_before_loading_worker(cold_window):
    window, app, created, imports, _ = cold_window
    window.start_monitoring()
    assert window._monitor_start_queued
    assert created == imports == []
    assert window.worker is None
    assert not window.start_button.isEnabled()
    assert window.stop_button.isEnabled()
    assert window.state_value.text() == "UNKNOWN"
    requested_at = window._monitor_requested_at
    app.processEvents()
    assert len(created) == len(imports) == 1
    assert window.worker is created[0]
    assert created[0].origins == [requested_at]
    assert not window._monitor_start_queued


def test_stop_before_cold_import_cancels_start(cold_window):
    window, app, created, imports, _ = cold_window
    window.start_monitoring()
    window.stop_monitoring()
    app.processEvents()
    assert created == imports == []
    assert window.worker is None
    assert window.state_value.text() == "OFFLINE"
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()


def test_explicit_exit_before_cold_import_cancels_start(cold_window):
    window, app, created, imports, _ = cold_window
    window.start_monitoring()
    window._quit_from_tray()
    app.processEvents()
    assert window._closing
    assert created == imports == []
    assert window.worker is None


def test_repeated_start_queues_only_one_cold_import(cold_window):
    window, app, created, imports, _ = cold_window
    window.start_monitoring()
    requested_at = window._monitor_requested_at
    for _ in range(9):
        window.start_monitoring()
    assert window._monitor_requested_at == requested_at
    app.processEvents()
    assert len(created) == len(imports) == 1


def test_obsolete_epoch_cannot_start_after_new_request(cold_window):
    window, app, created, imports, _ = cold_window
    window.start_monitoring()
    old_epoch = window._monitor_start_epoch
    window.stop_monitoring()
    window.start_monitoring()
    current_epoch = window._monitor_start_epoch
    window._start_monitoring_deferred(old_epoch)
    assert window._monitor_start_queued
    assert window._monitor_start_epoch == current_epoch
    assert created == imports == []
    app.processEvents()
    assert len(created) == len(imports) == 1


def test_ten_canceled_cold_starts_do_not_open_worker(cold_window):
    window, app, created, imports, _ = cold_window
    for _ in range(10):
        window.start_monitoring()
        window.stop_monitoring()
    app.processEvents()
    assert created == imports == []
    assert window.worker is None
    assert not window._monitor_start_queued


def test_ten_start_stop_cycles_reuse_loaded_factory(cold_window):
    window, app, created, imports, _ = cold_window
    for number in range(10):
        window.start_monitoring()
        app.processEvents()
        assert len(created) == number + 1
        current = window.worker
        assert current.isRunning()
        window.stop_monitoring()
        current.request_stop.assert_called_once()
        assert window.worker is current
        current.complete()
        app.processEvents()
        assert window.worker is None
        assert window.state_value.text() == "OFFLINE"
    assert len(imports) == 1


def test_injected_factory_keeps_immediate_start_contract(cold_window):
    window, _, created, imports, factory = cold_window
    window.worker_factory = factory
    window.start_monitoring()
    assert len(created) == 1
    assert window.worker is created[0]
    assert created[0].origins == [window._monitor_requested_at]
    assert not window._monitor_start_queued
    assert imports == []
