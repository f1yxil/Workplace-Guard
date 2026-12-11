import os
from unittest.mock import Mock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication, QDialog

from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.gui.app import MainWindow
from workplace_guard.gui.dialogs import EnrollmentDialog, SetupDialog
from workplace_guard.identity import OwnerProfile
from workplace_guard.settings import SettingsStore

pytestmark = pytest.mark.usefixtures("authorized_camera_api")


def test_main_window_exposes_monitoring_controls(tmp_path):
    app = QApplication.instance() or QApplication([])
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load()
    settings["setup_complete"] = True
    window = MainWindow(settings, store, OwnerProfile(tmp_path / "owner"),
                        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"))
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    assert window.state_value.text() == "OFFLINE"
    assert window.video.objectName() == "videoPlaceholder"
    window._closing = True
    window.close()
    app.processEvents()


class DelayedWorker(QObject):
    """A worker which keeps running after stop/save until the test releases it."""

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
        self.frame = None
        self.request_stop = Mock()
        self.request_sample = Mock()
        self.request_save = Mock()

    def start(self):
        self.running = True

    def isRunning(self):
        return self.running

    def wait(self, *args):
        raise AssertionError("GUI must not wait for a worker")

    def take_frame(self):
        frame, self.frame = self.frame, None
        return frame

    def complete(self):
        self.running = False
        self.finished.emit()


@pytest.fixture
def gui_app():
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


@pytest.fixture
def window(tmp_path, gui_app):
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load()
    settings.update(setup_complete=True, close_to_tray=False, monitor_on_start=False)
    result = MainWindow(settings, store, OwnerProfile(tmp_path / "owner"),
                        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"),
                        worker_factory=DelayedWorker)
    yield result
    result._closing = True
    if result.worker is not None:
        result.worker.complete()
    result.close()


@pytest.fixture
def enrollment(tmp_path, gui_app):
    settings = SettingsStore(tmp_path / "settings.json").load()
    dialog = EnrollmentDialog(settings, OwnerProfile(tmp_path / "owner"), worker_factory=DelayedWorker)
    dialog._start()
    yield dialog
    dialog.reject()
    if dialog.worker is not None:
        dialog.worker.complete()


def ready_frame(dialog):
    dialog.worker.enrollment_ready.emit()
    dialog.worker.frame = np.zeros((48, 64, 3), dtype=np.uint8)
    dialog._poll()


def test_stop_keeps_worker_until_finished_and_event_loop_responsive(window, gui_app):
    window.start_monitoring()
    worker = window.worker
    pulse = []
    QTimer.singleShot(0, lambda: pulse.append(True))
    window.stop_monitoring()
    gui_app.processEvents()
    assert pulse == [True]
    assert window.worker is worker
    assert not window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    window.start_monitoring()
    assert window.worker is worker
    worker.request_stop.assert_called_once()
    worker.complete()
    assert window.worker is None
    assert window.start_button.isEnabled()


def test_explicit_exit_waits_asynchronously_for_camera_release(window, gui_app):
    window.show()
    window.start_monitoring()
    worker = window.worker
    window._quit_from_tray()
    assert window.isVisible()
    assert window.worker is worker
    worker.complete()
    gui_app.processEvents()
    assert not window.isVisible()
    assert window.worker is None


def test_registration_waits_for_monitor_worker_without_opening_second_camera(window, gui_app, monkeypatch):
    open_enrollment = Mock()
    monkeypatch.setattr(window, "_open_enrollment", open_enrollment)
    window.start_monitoring()
    worker = window.worker
    window.register_owner()
    open_enrollment.assert_not_called()
    assert window.worker is worker
    worker.complete()
    gui_app.processEvents()
    open_enrollment.assert_called_once()


def test_start_stop_ten_cycles_keep_one_worker_and_reuse_models(window, gui_app):
    cached_model = object()
    window._model_cache["test_face_model"] = cached_model
    for _ in range(10):
        window.start_monitoring()
        worker = window.worker
        assert worker.model_cache["test_face_model"] is cached_model
        window.start_monitoring()
        assert window.worker is worker
        window.stop_monitoring()
        window.start_monitoring()
        assert window.worker is worker
        assert not window.start_button.isEnabled()
        worker.complete()
        gui_app.processEvents()
        assert window.worker is None
        assert not window.timer.isActive()
        assert window.state_value.text() == "OFFLINE"


def test_monitor_enrollment_monitor_handoff_reuses_models_without_overlap(window, gui_app):
    cached_model = object()
    window._model_cache["test_face_model"] = cached_model
    for _ in range(3):
        window.start_monitoring()
        monitor = window.worker
        window.register_owner()
        assert window._enrollment_dialog is None
        monitor.complete()
        gui_app.processEvents()
        gui_app.processEvents()
        dialog = window._enrollment_dialog
        assert dialog.worker.mode == "enroll"
        assert window.worker is None
        assert dialog.worker.model_cache is monitor.model_cache
        assert dialog.worker.model_cache["test_face_model"] is cached_model
        window.start_monitoring()
        assert window.worker is None
        dialog.reject()
        window.start_monitoring()
        assert window.worker is None
        dialog.worker.complete()
        gui_app.processEvents()
        assert window._enrollment_dialog is None
        window.start_monitoring()
        assert window.worker.model_cache["test_face_model"] is cached_model
        window.stop_monitoring()
        window.worker.complete()
        gui_app.processEvents()


def test_first_run_registration_waits_for_preview_shutdown(tmp_path, gui_app, monkeypatch):
    store = SettingsStore(tmp_path / "settings.json")
    cache = {"face": object()}
    wizard = SetupDialog(store.load(), store, OwnerProfile(tmp_path / "owner"),
                         worker_factory=DelayedWorker, model_cache=cache)
    open_enrollment = Mock()
    monkeypatch.setattr(wizard, "_open_enrollment", open_enrollment)
    wizard.pages.setCurrentIndex(2)
    wizard._start_preview()
    worker = wizard.worker
    wizard._enroll()
    open_enrollment.assert_not_called()
    worker.request_stop.assert_called_once()
    worker.complete()
    gui_app.processEvents()
    open_enrollment.assert_called_once()
    assert wizard.model_cache is cache
    wizard.reject()


def test_closing_main_window_waits_for_enrollment_camera(window, gui_app):
    window.show()
    window.register_owner()
    gui_app.processEvents()
    dialog = window._enrollment_dialog
    worker = dialog.worker
    assert worker.isRunning()
    window._quit_from_tray()
    assert window.isVisible()
    assert window._enrollment_dialog is dialog
    worker.request_stop.assert_called_once()
    worker.complete()
    gui_app.processEvents()
    assert window._enrollment_dialog is None
    assert not window.isVisible()


def test_main_window_has_separate_capture_and_processing_rates(window):
    window._update_metrics({"camera_fps": 29.8, "inference_fps": 7.4})
    assert window.fps_value.text() == "29.8 / 7.4"


def test_enrollment_requires_models_and_first_frame(enrollment):
    assert not enrollment.capture_button.isEnabled()
    enrollment.worker.frame = np.zeros((48, 64, 3), dtype=np.uint8)
    enrollment._poll()
    assert not enrollment.capture_button.isEnabled()
    enrollment.worker.enrollment_ready.emit()
    assert enrollment.capture_button.isEnabled()


def test_enrollment_fatal_error_cannot_be_overwritten_by_preview(enrollment):
    ready_frame(enrollment)
    enrollment.worker.fatal_error.emit("Отсутствует файл модели лица")
    enrollment.worker.status.emit("Камера выключена")
    enrollment.worker.frame = np.zeros((48, 64, 3), dtype=np.uint8)
    enrollment._poll()
    enrollment.worker.enrollment_ready.emit()
    assert not enrollment.capture_button.isEnabled()
    assert enrollment.status.text() == "Отсутствует файл модели лица"


def test_failed_sample_allows_retry_only_after_model_readiness(enrollment):
    enrollment.worker.error.emit("Лицо не найдено")
    assert not enrollment.capture_button.isEnabled()
    ready_frame(enrollment)
    enrollment._capture()
    assert not enrollment.capture_button.isEnabled()
    enrollment.worker.request_sample.assert_called_once()
    enrollment.worker.error.emit("Лицо не найдено")
    assert enrollment.capture_button.isEnabled()


def test_enrollment_save_uses_worker_and_keeps_video_live(enrollment):
    ready_frame(enrollment)
    enrollment.profile.enroll = Mock(side_effect=AssertionError("No saving in GUI thread"))
    enrollment.samples[:] = ["sample1", "sample2", "sample3"]
    enrollment._update_buttons()
    enrollment._save()
    worker = enrollment.worker
    worker.request_save.assert_called_once()
    saved_samples, writer = worker.request_save.call_args.args
    assert saved_samples == ["sample1", "sample2", "sample3"]
    assert callable(writer.enroll)  # Worker records the quality-policy provenance.
    enrollment.profile.enroll.assert_not_called()
    assert not enrollment.capture_button.isEnabled()
    assert not enrollment.save_button.isEnabled()
    assert enrollment.timer.isActive()
    worker.frame = np.full((48, 64, 3), 127, dtype=np.uint8)
    enrollment._poll()
    assert enrollment.video._image.pixelColor(0, 0).red() == 127
    worker.profile_saved.emit()
    worker.request_stop.assert_called_once()
    assert enrollment.worker is worker
    worker.complete()
    assert enrollment.result() == QDialog.DialogCode.Accepted
    enrollment.profile.enroll.assert_not_called()


def test_enrollment_save_error_keeps_samples_for_retry(enrollment):
    ready_frame(enrollment)
    enrollment.samples[:] = ["sample1", "sample2", "sample3"]
    enrollment._update_buttons()
    enrollment._save()
    enrollment.worker.error.emit("Нет доступа к папке профиля")
    assert enrollment.save_button.isEnabled()
    assert len(enrollment.samples) == 3


def test_enrollment_camera_rate_is_displayed(enrollment):
    enrollment.worker.metrics_ready.emit({"camera_fps": 30.2, "inference_fps": 0.0})
    assert enrollment.camera_fps.text() == "FPS камеры: 30.2"


def test_main_window_notifies_for_current_confirmed_stranger_states(window):
    from datetime import datetime
    from workplace_guard.notifications import NotificationObservation

    now = [100.]
    window._notifications.clock = lambda: now[0]
    window.start_monitoring()
    window.worker.notification_current = Mock(return_value=True)
    window.tray.showMessage = Mock()

    def publish(sequence, state, episode, reason, elapsed):
        now[0] += elapsed
        notice = NotificationObservation("session", 1, sequence, now[0], episode, state,
                                         "ADDITIONAL_PERSON" if state == "WARNING" else "NON_OWNER",
                                         ((1, 1), (2, 2)), reason, datetime.now().astimezone())
        window._update_status({"state": state, "people_count": 2, "notification_observation": notice})

    publish(1, "WARNING", "first", "Обнаружен дополнительный человек", 0.)
    window.tray.showMessage.assert_not_called()
    publish(2, "WARNING", "first", "Обнаружен дополнительный человек", 1.)
    assert "дополнительный человек" in window.tray.showMessage.call_args.args[1]
    publish(3, "ALERT", "first", "Подтверждён посторонний", .1)
    publish(4, "ALERT", "first", "Подтверждён посторонний", 1.)
    assert window.tray.showMessage.call_count == 2
    publish(5, "ALERT", "first", "Подтверждён посторонний", 1.)
    window._update_status({"state": "UNKNOWN"})
    assert window.tray.showMessage.call_count == 2

    window.settings["notifications_enabled"] = False
    publish(6, "ALERT", "new", "Подтверждён посторонний", 11.)
    publish(7, "ALERT", "new", "Подтверждён посторонний", 1.)
    assert window.tray.showMessage.call_count == 2


def test_safe_and_newer_worker_decision_suppress_queued_warning(window):
    from datetime import datetime
    from dataclasses import replace
    from workplace_guard.notifications import NotificationObservation

    now = [100.]
    window._notifications.clock = lambda: now[0]
    window.start_monitoring()
    current = Mock(return_value=True)
    window.worker.notification_current = current
    window.tray.showMessage = Mock()
    observation = NotificationObservation("session", 1, 1, 100., "transient", "WARNING",
                                         "ADDITIONAL_PERSON", ((1, 1), (2, 2)), "Два человека",
                                         datetime.now().astimezone())
    window._update_status({"state": "WARNING", "notification_observation": observation})
    # The analysis worker has seen SAFE, but its queued GUI update comes last.
    current.return_value = False
    now[0] = 101.
    window._update_status({"state": "WARNING", "notification_observation":
                           replace(observation, sequence=2, captured_at=101.)})
    window._update_status({"state": "SAFE", "people_count": 1})
    window._event_received({"id": "transient", "state": "WARNING"})
    assert window.state_value.text() == "SAFE"
    window.tray.showMessage.assert_not_called()


def test_start_updates_camera_placeholder_before_first_worker_signal(window):
    window.start_monitoring()
    assert window.worker.isRunning()
    assert window.camera_value.text() == "Подготовка…"
    assert window.video.text() == "Подготовка камеры…"
    assert "выключена" not in window.video.text().lower()
    assert window.retry_camera_button.isHidden()


def test_unrequested_worker_finish_reports_failure_and_allows_fresh_retry(window):
    window.start_monitoring()
    original = window.worker
    original.status.emit("Камера выключена")
    original.complete()
    assert window.worker is None
    assert window.state_value.text() == "UNKNOWN"
    assert window.system_label.text() == "Мониторинг недоступен"
    assert "неожиданно" in window.status_bar.text()
    assert "из-за ошибки" in window.video.text()
    assert not window.retry_camera_button.isHidden()
    assert window.retry_camera_button.isEnabled()
    window.retry_camera()
    assert window.worker is not original
    assert window.worker.isRunning()
    assert window.video.text() == "Подготовка камеры…"


def test_terminal_metrics_preserve_fatal_reason_even_without_error_signal(window):
    window.start_monitoring()
    worker = window.worker
    worker.metrics = Mock(return_value={
        "terminal_reason": "fatal_error", "last_worker_error": "Не удалось освободить камеру",
        "stop_reason": "fatal_error", "worker_exit_at": "2026-10-13T12:00:00",
    })
    worker.complete()
    assert window.status_bar.text() == "Не удалось освободить камеру"
    assert window.state_reason.text() == "Не удалось освободить камеру"
    assert window.state_value.text() != "OFFLINE"
    assert window._metrics["worker_exit_at"] == "2026-10-13T12:00:00"


def test_fatal_error_is_not_cleared_by_cleanup_status_or_late_result(window):
    window.start_monitoring()
    worker = window.worker
    worker.fatal_error.emit("Модель отсутствует")
    worker.status.emit("Камера выключена")
    worker.result_ready.emit({"state": "SAFE", "reason": "Владелец", "people_count": 1})
    worker.metrics_ready.emit({"camera_available": True, "camera_generation": 1})
    assert window.state_reason.text() == "Модель отсутствует"
    worker.complete()
    assert window.state_value.text() == "UNKNOWN"
    assert window.status_bar.text() == "Модель отсутствует"
    assert window.retry_camera_button.isEnabled()


def test_nonfatal_warning_followed_by_user_stop_is_normal_stop(window):
    window.start_monitoring()
    worker = window.worker
    worker.error.emit("Не удалось записать журнал")
    window.stop_monitoring()
    worker.request_stop.assert_called_once_with(reason="user_stop")
    worker.complete()
    assert window.state_value.text() == "OFFLINE"
    assert window.status_bar.text() == "Мониторинг выключен. Камера освобождена."
    assert window.retry_camera_button.isHidden()


def test_old_session_signals_cannot_clear_new_camera_or_send_notifications(window):
    window.start_monitoring()
    old_worker = window.worker
    old_receiver = window._worker_signals
    window.stop_monitoring()
    old_worker.complete()
    window.start_monitoring()
    current = window.worker
    window.tray.showMessage = Mock()
    # Calling the old receiver models an already queued signal whose original
    # QObject sender may no longer be available to QObject.sender().
    old_receiver.status("Камера выключена")
    old_receiver.error("Ошибка предыдущей камеры")
    old_receiver.fatal_error("Ошибка предыдущей модели")
    old_receiver.metrics_ready({"camera_available": False, "camera_generation": 99})
    old_receiver.result_ready({"state": "ALERT", "reason": "Устаревшее решение"})
    old_receiver.event_ready({"id": "old", "state": "ALERT"})
    old_receiver.finished()
    assert window.worker is current
    assert window.camera_value.text() == "Подготовка…"
    assert window.state_reason.text() == "Подготовка камеры и загрузка модели…"
    assert window._worker_failure is None
    window.tray.showMessage.assert_not_called()


def test_stop_sources_are_distinguishable_in_worker_diagnostics(window):
    window.start_monitoring()
    worker = window.worker
    window._toggle_monitoring()
    worker.request_stop.assert_called_once_with(reason="tray_stop")
    # A second stop during shutdown must not replace the original initiator.
    window.stop_monitoring(reason="app_exit")
    worker.request_stop.assert_called_once()


def test_enrollment_initial_metrics_do_not_claim_camera_failure(enrollment):
    enrollment.worker.metrics_ready.emit({"camera_available": False, "camera_generation": 0,
                                          "captured_frames": 0, "last_camera_error": None})
    assert enrollment.video.text() == "Подготовка камеры…"
    assert enrollment.retry_button.isHidden()


def test_enrollment_unexpected_exit_keeps_samples_and_can_retry(enrollment):
    enrollment.samples[:] = ["existing_sample"]
    old_worker = enrollment.worker
    old_receiver = enrollment._worker_signals
    old_worker.complete()
    assert enrollment.worker is None
    assert enrollment._fatal
    assert "неожиданно" in enrollment.status.text()
    assert enrollment.retry_button.isEnabled()
    assert enrollment.samples == ["existing_sample"]
    enrollment._retry()
    current = enrollment.worker
    old_receiver.fatal_error("Ошибка прошлой регистрации")
    old_receiver.sample_ready("old_sample")
    old_receiver.profile_saved()
    old_receiver.finished()
    assert enrollment.worker is current
    assert not enrollment._fatal
    assert enrollment._pending_result is None
    assert enrollment.samples == ["existing_sample"]


def test_setup_fatal_error_survives_cleanup_and_old_signals_after_retry(tmp_path, gui_app):
    store = SettingsStore(tmp_path / "settings.json")
    wizard = SetupDialog(store.load(), store, OwnerProfile(tmp_path / "owner"),
                         worker_factory=DelayedWorker)
    wizard.pages.setCurrentIndex(2)
    wizard._start_preview()
    original = wizard.worker
    old_receiver = wizard._worker_signals
    original.fatal_error.emit("Камера отключена")
    original.status.emit("Камера выключена")
    original.complete()
    assert wizard.preview_status.text() == "Камера отключена"
    assert "Повторить" in wizard.video.text()
    wizard._start_preview()
    current = wizard.worker
    old_receiver.status("Камера выключена")
    old_receiver.error("Ошибка предыдущей проверки")
    old_receiver.finished()
    assert wizard.worker is current
    assert wizard.preview_status.text() == "Камера используется для проверки видеопотока."
    wizard.reject()
    current.request_stop.assert_called_once_with(reason="setup_closed")
    current.complete()


def test_clicking_stop_button_sends_user_stop_without_signal_argument_error(window):
    window.start_button.click()
    worker = window.worker
    worker.metrics_ready.emit({"camera_available": True, "camera_generation": 0})
    decision = {"state": "SAFE", "people_count": 1, "owner_basis": "OWNER_FACE_CONFIRMED"}
    worker.result_ready.emit(decision)
    window.video.set_frame(np.zeros((40, 60, 3), np.uint8))
    window.stop_button.click()
    worker.request_stop.assert_called_once_with(reason="user_stop")
    worker.result_ready.emit(decision)
    assert window.state_value.text() != "SAFE"
    assert window.owner_value.text() == "Не определён"
    assert window.video.pixmap().isNull()
    assert "Остановка" in window.system_label.text()
    assert window.camera_value.text() != "Выключена"
    worker.complete()
    assert window.state_value.text() == "OFFLINE"


def test_worker_start_failure_from_clicked_button_is_visible_and_retryable(window):
    worker = DelayedWorker(window.settings)
    worker.start = Mock(side_effect=RuntimeError("thread start failed"))
    window.worker_factory = Mock(return_value=worker)
    window.start_button.click()
    assert window.worker is None
    assert window.state_value.text() == "UNKNOWN"
    assert window.system_label.text() == "Мониторинг недоступен"
    assert "Не удалось запустить" in window.status_bar.text()
    assert window.retry_camera_button.isEnabled()


@pytest.mark.parametrize("late_status", ["Мониторинг активен", "Защита активна", "Запуск анализа…"])
def test_unavailable_camera_never_claims_active_protection_after_model_status(window, late_status):
    window.start_monitoring()
    worker = window.worker
    worker.metrics_ready.emit({
        "camera_available": False, "camera_generation": 0, "captured_frames": 0,
        "last_camera_error": {"code": "timeout", "message": "Камера не ответила"},
        "camera_fps": 0.0, "inference_fps": 0.0,
    })
    worker.status.emit(late_status)
    assert window.system_label.text() == "Мониторинг недоступен"
    assert "недоступна" in window.state_reason.text()
    assert "недоступна" in window.status_bar.text()
    assert not window.retry_camera_button.isHidden()
    assert "Камера недоступна" in window.video.text()


def test_protection_header_requires_camera_and_analysis_readiness(window):
    window.start_monitoring()
    worker = window.worker
    assert window.system_label.text() == "Подготовка камеры…"
    worker.metrics_ready.emit({"camera_available": False, "camera_generation": 0,
                               "captured_frames": 0, "last_camera_error": None})
    worker.status.emit("Мониторинг активен")
    assert window.system_label.text() == "Подготовка камеры…"
    worker.metrics_ready.emit({"camera_available": True, "camera_generation": 0,
                               "captured_frames": 1, "last_camera_error": None})
    assert window.system_label.text() == "Подготовка анализа…"
    worker.status.emit("Мониторинг активен")
    assert window.system_label.text() == "Мониторинг активен"


def test_camera_loss_and_recovery_update_header_without_false_active_interval(window):
    window.start_monitoring()
    worker = window.worker
    worker.metrics_ready.emit({"camera_available": True, "camera_generation": 0})
    worker.result_ready.emit({"state": "SAFE", "people_count": 1, "camera_generation": 0})
    assert window.system_label.text() == "Мониторинг активен"
    worker.metrics_ready.emit({"camera_available": False, "camera_generation": 1,
                               "last_camera_error": {"code": "timeout"}, "captured_frames": 10})
    assert window.system_label.text() == "Мониторинг недоступен"
    worker.status.emit("Мониторинг активен")
    assert window.system_label.text() == "Мониторинг недоступен"
    worker.metrics_ready.emit({"camera_available": True, "camera_generation": 1})
    assert window.system_label.text() == "Подготовка анализа…"
    assert window.camera_value.text() == "Используется"
    assert "Камера готова" in window.state_reason.text()
    assert window.status_bar.text() == window.state_reason.text()
    worker.result_ready.emit({"state": "SAFE", "people_count": 1, "camera_generation": 1})
    assert window.system_label.text() == "Мониторинг активен"
    window.stop_monitoring()
    worker.complete()
    assert window.state_value.text() == "OFFLINE"
    assert window.system_label.text() == "Мониторинг выключен"


@pytest.fixture
def native_permission_pending(monkeypatch, gui_app, authorized_camera_api):
    """Exercise the real coordinator with a native API substitute, no camera."""
    import sys
    from types import SimpleNamespace
    from workplace_guard.gui import permissions
    requests = []
    bridge = SimpleNamespace(AVMediaTypeVideo="video", AVAuthorizationStatusAuthorized=3,
        AVAuthorizationStatusDenied=2, AVAuthorizationStatusRestricted=1,
        AVAuthorizationStatusNotDetermined=0,
        AVCaptureDevice=SimpleNamespace(authorizationStatusForMediaType_=lambda _: 0,
            requestAccessForMediaType_completionHandler_=lambda media, callback: requests.append(callback)))
    monkeypatch.setitem(sys.modules, "AVFoundation", bridge)
    monkeypatch.setattr(permissions.sys, "platform", "darwin")
    yield requests
    broker = getattr(gui_app, "_camera_permission_broker", None)
    if broker is not None:
        broker._shutdown()
        broker.deleteLater()
        del gui_app._camera_permission_broker


@pytest.mark.parametrize("action", ["stop", "tray", "exit"])
def test_pending_permission_can_be_cancelled_in_main_window(window, gui_app, native_permission_pending, action):
    window.start_button.click()
    assert window.worker is None
    assert not window.start_button.isEnabled()
    assert window.stop_button.isEnabled()
    assert "разрешение" in window.status_bar.text()
    assert len(native_permission_pending) == 1
    if action == "stop":
        window.stop_button.click()
    elif action == "tray":
        window._toggle_monitoring()
    else:
        window._quit_from_tray()
    assert window._camera_permission_request is None
    native_permission_pending[0](True)
    gui_app._camera_permission_broker._poll()
    assert window.worker is None
    assert not window.timer.isActive()
    if action != "exit":
        assert window.start_button.isEnabled()
        assert not window.stop_button.isEnabled()


def test_native_permission_denial_restores_main_window_controls(window, gui_app, native_permission_pending):
    window.start_button.click()
    native_permission_pending[0](False)
    gui_app._camera_permission_broker._poll()
    assert window.worker is None
    assert window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    assert "Разрешите камеру" in window.status_bar.text()


def test_enrollment_closed_during_native_permission_does_not_start_worker(tmp_path, gui_app, native_permission_pending):
    dialog = EnrollmentDialog(SettingsStore(tmp_path / "settings.json").load(),
        OwnerProfile(tmp_path / "owner"), worker_factory=DelayedWorker)
    dialog._start()
    assert dialog.worker is None
    dialog.reject()
    native_permission_pending[0](True)
    gui_app._camera_permission_broker._poll()
    assert dialog.worker is None
    assert not dialog.timer.isActive()
