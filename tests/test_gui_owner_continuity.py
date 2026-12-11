"""Presentation/lifecycle regressions; camera and native lock are never used."""
import os
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.gui.app import MainWindow
from workplace_guard.gui.dialogs import EnrollmentDialog
from workplace_guard.identity import OwnerProfile
from workplace_guard.settings import SettingsStore

pytestmark = pytest.mark.usefixtures("authorized_camera_api")


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    lock = Mock(return_value=True)
    monkeypatch.setattr("workplace_guard.platforms.get_platform", lambda: SimpleNamespace(
        lock_session=lock, system_lock_supported=True))
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load() | {"close_to_tray": False, "monitor_on_start": False}
    result = MainWindow(settings, store, OwnerProfile(tmp_path / "owner"),
                        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"))
    result._camera_available = True
    yield result, app, lock
    result.worker = None
    result._closing = True
    result.close()
    app.processEvents()


@pytest.mark.parametrize("basis,text", [
    ("OWNER_FACE_CONFIRMED", "Владелец подтверждён"),
    ("OWNER_TRACK_CONTINUITY", "Владелец отслеживается"),
    ("OWNER_REVERIFICATION_REQUIRED", "Нужна повторная проверка"),
    ("UNKNOWN_PERSON", "Личность не определена"),
    ("CONFIRMED_NON_OWNER", "Посторонний подтверждён"),
])
def test_owner_card_distinguishes_face_from_continuity(window, basis, text):
    view, _, lock = window
    view._update_status({"state": "UNKNOWN", "owner_basis": basis, "owner_status": "legacy"})
    assert view.owner_value.text() == text
    assert view.owner_value.toolTip()
    lock.assert_not_called()


def test_legacy_owner_label_remains_compatible_and_clears_continuity_tooltip(window):
    view, _, _ = window
    view._update_status({"state": "SAFE", "owner_basis": "OWNER_TRACK_CONTINUITY"})
    assert "не новое распознавание" in view.owner_value.toolTip()
    view._update_status({"state": "SAFE", "owner_status": "Владелец присутствует"})
    assert view.owner_value.text() == "Владелец присутствует"
    assert view.owner_value.toolTip() == ""


def test_tracked_banner_is_distinct_from_safe_and_cannot_lock(window):
    view, _, lock = window
    view._update_status({"state": "OWNER_TRACKED", "owner_basis": "OWNER_TRACK_CONTINUITY",
                         "reason": "Лицо сейчас не подтверждено"})
    assert view.state_value.text() == "OWNER_TRACKED"
    assert view.owner_value.text() == "Владелец отслеживается"
    assert "не новое распознавание" in view.owner_value.toolTip()
    assert view.state_reason.text() == "Лицо сейчас не подтверждено"
    lock.assert_not_called()


@pytest.mark.parametrize("basis,allowed", [
    ("OWNER_FACE_CONFIRMED", False), ("OWNER_TRACK_CONTINUITY", False),
    ("OWNER_REVERIFICATION_REQUIRED", False), ("UNKNOWN_PERSON", False),
    ("future_unknown_basis", False), ("CONFIRMED_NON_OWNER", True),
])
def test_native_boundary_rejects_continuity_even_if_callback_was_requested(window, monkeypatch, basis, allowed):
    view, _, lock = window
    monkeypatch.setattr(view, "_protection_health_current", lambda: True)
    view._lock_identity_basis = basis
    assert view._request_session_lock() is allowed
    assert lock.call_count == int(allowed)


@pytest.mark.parametrize("message", [
    "Подготовка анализа…", "Подготовка распознавания владельца…",
    "Ожидание видеопотока…", "Анализ запускается…", "Загрузка моделей",
])
def test_analysis_startup_message_does_not_replace_camera_device_status(window, message):
    view, _, _ = window
    view.camera_value.setText("Камера используется")
    view._update_camera_status(message)
    assert view.camera_value.text() == "Камера используется"
    assert view.status_bar.text() == message
    assert view.state_reason.text() == message
    assert not view._analysis_ready


def test_hidden_preview_does_not_take_or_copy_frames_but_keeps_monitoring(window):
    view, app, _ = window
    capture = Mock(return_value=np.zeros((1080, 1920, 3), dtype=np.uint8))
    view.worker = SimpleNamespace(take_frame=capture)
    view.video.set_frame = Mock()
    assert not view.isVisible()
    for _ in range(10):
        view._poll_worker()
    capture.assert_not_called()
    view.video.set_frame.assert_not_called()
    assert view.worker is not None
    view.show()
    app.processEvents()
    view._poll_worker()
    capture.assert_called_once()
    view.video.set_frame.assert_called_once()


def test_enrollment_guides_five_views_and_rejection_never_advances(tmp_path):
    app = QApplication.instance() or QApplication([])
    profile = OwnerProfile(tmp_path / "owner")
    factory = Mock(side_effect=AssertionError("This presentation test must not start a camera worker"))
    dialog = EnrollmentDialog(SettingsStore(tmp_path / "settings.json").load(), profile,
                              worker_factory=factory)
    try:
        assert "1/5" in dialog.view_prompt.text() and "прямо" in dialog.view_prompt.text()
        for index, view_name in enumerate(dialog.OWNER_VIEWS):
            assert view_name in dialog.view_prompt.text()
            dialog._error("Не двигайтесь: изображение лица размыто.")
            assert len(dialog.samples) == index
            assert view_name in dialog.view_prompt.text()
            dialog._sample(np.eye(128, dtype=np.float32)[index])
        assert len(dialog.samples) == 5
        assert "Пять образцов приняты" in dialog.view_prompt.text()
    finally:
        dialog.reject()
        app.processEvents()
        factory.assert_not_called()


def test_optional_negative_examples_do_not_advance_owner_view(tmp_path):
    app = QApplication.instance() or QApplication([])
    dialog = EnrollmentDialog(SettingsStore(tmp_path / "settings.json").load(),
                              OwnerProfile(tmp_path / "owner"), worker_factory=Mock())
    try:
        dialog._sample(np.eye(128, dtype=np.float32)[0])
        assert "2/5" in dialog.view_prompt.text()
        dialog.negative_mode.setChecked(True)
        assert "не заменяют владельца" in dialog.view_prompt.text()
        dialog._sample(np.eye(128, dtype=np.float32)[1])
        assert len(dialog.samples) == 1 and len(dialog.negative_samples) == 1
        dialog.negative_mode.setChecked(False)
        assert "2/5" in dialog.view_prompt.text()
    finally:
        dialog.reject()
        app.processEvents()


class IdleSession:
    """Fake physical session; delayed close models an outstanding release."""
    def __init__(self, *, delayed=False):
        self.is_active, self.closed = True, False
        self.delayed, self.close_error = delayed, None
        self.close_requests = []
        self.release_count = 0

    def is_closed(self):
        return self.closed

    def request_close(self, reason="stop"):
        self.close_requests.append(reason)
        self.is_active = False
        if not self.release_count:
            self.release_count = 1
        if not self.delayed:
            self.closed = True


class HandoffWorker(QObject):
    result_ready = Signal(object)
    metrics_ready = Signal(object)
    status = Signal(str)
    error = Signal(str)
    fatal_error = Signal(str)
    event_ready = Signal(object)
    sample_ready = Signal(object)
    enrollment_ready = Signal()
    profile_saved = Signal()
    finished = Signal()
    instances = []

    def __init__(self, settings, mode="monitor"):
        super().__init__()
        self.mode, self.running, self.retained = mode, False, False
        self.camera_session = None
        self.stop_reasons = []
        self.instances.append(self)

    def start(self):
        assert not any(item.running for item in self.instances if item is not self)
        self.running = True

    def isRunning(self):
        return self.running

    def take_frame(self):
        return None

    def retain_camera_for_handoff(self):
        self.retained = bool(self.camera_session and self.camera_session.is_active)
        return self.retained

    def request_stop(self, reason="stop"):
        self.stop_reasons.append(reason)
        if not self.retained and self.camera_session is not None:
            self.camera_session.request_close(reason)

    def complete(self):
        self.running = False
        self.finished.emit()


@pytest.fixture
def handoff_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    HandoffWorker.instances = []
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load() | {"close_to_tray": False, "monitor_on_start": False}
    view = MainWindow(settings, store, OwnerProfile(tmp_path / "owner"),
                      EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"),
                      worker_factory=HandoffWorker)
    view._camera_session = IdleSession()
    yield view, app
    view._closing = True
    view.close()
    for item in HandoffWorker.instances:
        if item.running:
            item.complete()
    for _ in range(4):
        app.processEvents()
    view.close()


def pump(app):
    for _ in range(4):
        app.processEvents()


def test_monitor_registration_monitor_reuses_session_and_never_overlaps_workers(handoff_window):
    view, app = handoff_window
    session = view._camera_session
    view.start_monitoring()
    monitor = view.worker
    view.register_owner()
    assert monitor.retained and monitor.stop_reasons == ["owner_registration"]
    assert view._enrollment_dialog is None
    monitor.complete()
    assert "Передача" in view.camera_value.text()
    pump(app)
    dialog = view._enrollment_dialog
    assert dialog.worker.mode == "enroll"
    assert dialog.worker.camera_session is session and dialog.resume_monitoring
    assert session.is_active and not session.close_requests
    enrollment_worker = dialog.worker
    dialog.reject()
    assert enrollment_worker.retained and view.worker is None
    enrollment_worker.complete()
    pump(app)
    assert view._enrollment_dialog is None
    assert view.worker is not monitor and view.worker.mode == "monitor"
    assert view.worker.camera_session is session and session.is_active
    assert not session.close_requests
    assert len([item for item in HandoffWorker.instances if item.running]) == 1
    view.stop_monitoring()
    view.worker.complete()
    assert session.is_closed() and session.release_count == 1


def test_explicit_stop_cancels_already_queued_registration_handoff(handoff_window):
    view, app = handoff_window
    view.start_monitoring()
    view.register_owner()
    view.worker.complete()  # _open_enrollment is now queued for the next Qt turn.
    view.stop_monitoring()
    pump(app)
    assert view._enrollment_dialog is None and view.worker is None
    assert view._camera_session.is_closed()
    assert view.camera_value.text() == "Выключена"
    assert len(HandoffWorker.instances) == 1


def test_exit_between_handoff_consumers_releases_session_without_new_window(handoff_window):
    view, app = handoff_window
    view.show()
    view.start_monitoring()
    view.register_owner()
    view.worker.complete()
    view._quit_from_tray()
    pump(app)
    assert view._enrollment_dialog is None and view.worker is None
    assert view._camera_session.is_closed() and view._camera_session.release_count == 1
    assert not view.isVisible()


def test_explicit_exit_waits_asynchronously_for_idle_retained_camera_release(handoff_window):
    view, app = handoff_window
    session = view._camera_session = IdleSession(delayed=True)
    view.show()
    view._quit_from_tray()
    assert view.isVisible() and view._idle_session_closing
    assert not view.start_button.isEnabled()
    view.start_monitoring()
    assert view.worker is None
    pump(app)
    assert view.isVisible()  # Nothing lied about camera release while it is pending.
    session.closed = True
    view._idle_camera_session_closed()
    pump(app)
    assert not view.isVisible() and session.release_count == 1


def enter_enrollment(view, app):
    view.start_monitoring()
    view.register_owner()
    view.worker.complete()
    pump(app)
    return view._enrollment_dialog


def test_explicit_stop_during_registration_cancels_automatic_monitor_resume(handoff_window):
    view, app = handoff_window
    dialog = enter_enrollment(view, app)
    enrollment_worker = dialog.worker
    view.stop_monitoring()
    assert enrollment_worker.stop_reasons and not enrollment_worker.retained
    enrollment_worker.complete()
    pump(app)
    assert view._enrollment_dialog is None and view.worker is None
    assert not view._resume_monitor_after_enrollment
    assert view._camera_session.is_closed()


def test_exit_during_registration_does_not_honor_previous_retention(handoff_window):
    view, app = handoff_window
    view.show()
    dialog = enter_enrollment(view, app)
    enrollment_worker = dialog.worker
    dialog.reject()  # Its worker has already requested return to monitoring.
    assert enrollment_worker.retained
    view._quit_from_tray()
    assert not view._camera_session.is_active
    enrollment_worker.complete()
    pump(app)
    assert view.worker is None and not view.isVisible()
    assert view._camera_session.is_closed() and view._camera_session.release_count == 1


def test_registration_failure_does_not_resume_or_claim_camera_is_still_retained(handoff_window):
    view, app = handoff_window
    dialog = enter_enrollment(view, app)
    enrollment_worker = dialog.worker
    dialog._fatal_error("Камера недоступна")
    dialog.reject()
    assert not enrollment_worker.retained
    enrollment_worker.complete()
    pump(app)
    assert view.worker is None and view._enrollment_dialog is None
    assert view._camera_session.is_closed()
    assert view.camera_value.text() == "Выключена"


def test_denied_permission_on_resume_closes_idle_session(handoff_window, monkeypatch):
    view, app = handoff_window
    dialog = enter_enrollment(view, app)
    enrollment_worker = dialog.worker
    monkeypatch.setattr("workplace_guard.platforms.get_platform", lambda: SimpleNamespace(
        camera_guidance="Разрешите камеру в настройках системы."))
    monkeypatch.setattr("workplace_guard.gui.permissions.ensure_camera_permission",
                        lambda context, allow, deny: deny())
    dialog.reject()
    enrollment_worker.complete()
    pump(app)
    assert view.worker is None and not view._resume_monitor_after_enrollment
    assert view._camera_session.is_closed()
    assert "Разрешите камеру" in view.status_bar.text()


def test_already_completed_idle_shutdown_error_is_not_reported_as_camera_freed(handoff_window):
    view, _ = handoff_window
    session = view._camera_session
    session.closed, session.is_active = True, False
    session.close_error = "driver shutdown pending: technical detail"
    view.stop_monitoring()
    assert view._worker_fatal and view.camera_value.text() == "Остановлена"
    assert "Не удалось полностью освободить камеру" in view.status_bar.text()
    assert "technical detail" not in view.status_bar.text()
