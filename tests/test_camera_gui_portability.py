import json
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.usefixtures("authorized_camera_api")
from PySide6.QtWidgets import QApplication

from workplace_guard.gui.camera_picker import CameraPicker
from workplace_guard.gui.diagnostics import diagnostic_report
from workplace_guard.gui.app import MainWindow
from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.identity import OwnerProfile
from workplace_guard.settings import SettingsStore, validate_settings
from test_gui import DelayedWorker


@pytest.fixture
def app():
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


DEVICES = [{"index": 1, "name": "USB Camera", "device_id": "abc", "source": "dshow"},
           {"index": 2, "name": "Laptop Camera", "device_id": "xyz", "source": "dshow"}]


def test_new_pc_invalid_camera_index_defaults_to_enumerated_camera_without_capture(app):
    picker = CameraPicker(8, "old-device")
    picker._loaded(DEVICES)
    assert picker.value() == 1 and picker.device_id() == "abc"
    assert picker.choice.currentText() == "USB Camera"
    picker.deleteLater()


def test_device_identity_survives_reordering_and_manual_selection(app):
    picker = CameraPicker(1, "xyz")
    picker._loaded(DEVICES)
    assert picker.value() == 2
    picker.choice.setCurrentIndex(0)
    picker.manual.setValue(7)
    picker._explicit_selection()
    picker._loaded(DEVICES)
    assert picker.value() == 7 and picker.device_id() == ""
    picker.deleteLater()


def test_metadata_only_devices_never_guess_opencv_index(app):
    picker = CameraPicker(3)
    picker._loaded([{"name": "Qt camera", "device_id": "opaque", "index": None}])
    assert picker.value() == 3 and picker.choice.count() == 1
    picker.deleteLater()


def test_settings_validate_device_identity_and_grace_period():
    assert validate_settings({"camera_device_id": "camera-hash", "security_unverified_grace_seconds": 5})["camera_device_id"] == "camera-hash"
    for values in ({"camera_device_id": 2}, {"security_unverified_grace_seconds": .1}):
        with pytest.raises(ValueError):
            validate_settings(values)


def test_report_contains_compatibility_fields_without_images_or_device_serial(tmp_path, monkeypatch):
    import workplace_guard.gui.diagnostics as module
    import workplace_guard.camera_devices as devices
    monkeypatch.setattr(module, "user_data_dir", lambda: tmp_path)
    monkeypatch.setattr(devices, "enumerate_camera_devices", lambda: DEVICES)
    settings = SettingsStore(tmp_path / "settings.json").load()
    metrics = {"camera_fps": 29.5, "startup_timings": {"first_frame": 1.1},
               "camera_mode": {"applied": {"fourcc": "MJPG"}, "embedding": [1,2]},
               "image": "secret-photo", "identity_debug": [{"embedding": [3,4]}]}
    text = diagnostic_report(settings, metrics, None)
    report = json.loads(text)
    assert report["windows"] and report["version"]
    assert report["camera_devices"][0]["name"] == "USB Camera"
    assert report["performance"]["camera_mode"]["applied"]["fourcc"] == "MJPG"
    assert "device_id" not in text and "embedding" not in text and "secret-photo" not in text


def test_manual_camera_retry_reuses_running_worker_and_honest_alert_notification(app, tmp_path):
    from datetime import datetime
    from workplace_guard.notifications import NotificationObservation

    store = SettingsStore(tmp_path / "settings.json")
    window = MainWindow(store.load(), store, OwnerProfile(tmp_path / "owner"),
                        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"),
                        worker_factory=DelayedWorker)
    window.start_monitoring()
    original = window.worker
    original.request_camera_retry = Mock()
    window.retry_camera()
    assert window.worker is original
    original.request_camera_retry.assert_called_once()
    window.tray.showMessage = Mock()
    original.notification_current = Mock(return_value=True)
    window._update_metrics({"camera_available": True, "camera_connection_state": "streaming"})
    now = [100.]
    window._notifications.clock = lambda: now[0]
    for sequence in (1, 2):
        observation = NotificationObservation("session", 1, sequence, now[0], "new", "ALERT",
                                             "UNVERIFIED_PERSON", ((1, 1),),
                                             "Присутствует неподтверждённый человек", datetime.now().astimezone())
        window._update_status({"state": "ALERT", "notification_observation": observation})
        now[0] += 1.
    assert "неподтверждённый" in window.tray.showMessage.call_args.args[1]
    window._closing = True
    original.complete()
    window.close()


def test_camera_access_wait_keeps_stop_and_honest_prompt_status(app, tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    window = MainWindow(store.load(), store, OwnerProfile(tmp_path / "owner"),
                        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"),
                        worker_factory=DelayedWorker)
    window.start_monitoring()
    worker = window.worker
    worker.metrics_ready.emit({"camera_available": False, "camera_connection_state": "waiting_access"})
    worker.status.emit("Загрузка модели…")
    assert "антивируса" in window.state_reason.text()
    assert window.retry_camera_button.isHidden() and window.stop_button.isEnabled()
    worker.metrics_ready.emit({"camera_available": False, "camera_connection_state": "retry_required",
                               "last_camera_error": {"message": "Проверьте разрешение и повторите подключение"}})
    assert not window.retry_camera_button.isHidden()
    assert "разрешение" in window.state_reason.text()
    worker.metrics_ready.emit({"camera_available": True, "camera_connection_state": "streaming"})
    assert window.retry_camera_button.isHidden()
    window._closing = True
    worker.complete()
    window.close()


def test_initializing_camera_is_not_reported_as_failure(app, tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    window = MainWindow(store.load(), store, OwnerProfile(tmp_path / "owner"),
                        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"),
                        worker_factory=DelayedWorker)
    window.start_monitoring()
    window._update_metrics({"camera_available": False, "captured_frames": 0,
                            "camera_generation": 0, "last_camera_error": None})
    assert window.camera_value.text() == "Подготовка…"
    assert window.retry_camera_button.isHidden()
    window._update_metrics({"camera_available": False, "camera_generation": 1,
                            "last_camera_error": {"code": "disconnected"}})
    assert window.camera_value.text() == "Недоступна"
    assert not window.retry_camera_button.isHidden()
    window._closing = True
    window.worker.complete()
    window.close()
