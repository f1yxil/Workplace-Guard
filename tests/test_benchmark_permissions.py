"""Real Qt event-loop tests with a fake worker; no camera or native TCC call."""
import json
import time
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication

from workplace_guard import benchmark
from workplace_guard.gui import permissions
from workplace_guard.gui.widgets import VideoView


APP = None


class FakeWorker(QObject):
    result_ready = Signal(dict)
    fatal_error = Signal(str)
    error = Signal(str)
    sample_ready = Signal(object)
    enrollment_ready = Signal()
    finished = Signal()
    instances = []
    finish_delay = 0

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.starts = self.stops = self.waits = 0
        self.instances.append(self)

    def start(self):
        self.starts += 1
        QTimer.singleShot(self.finish_delay, self.finished.emit)

    def request_stop(self):
        self.stops += 1
        self.finished.emit()

    def take_frame(self):
        return None

    def wait(self):
        self.waits += 1
        return True

    def metrics(self):
        capture = {"pid": 123, "exit_confirmed": True, "exit_code": 0, "forced": False,
                   "native_opened": True, "native_released": True}
        return {"captured_frames": 2 if self.starts else 0,
                "processed_frames": 2 if self.starts else 0,
                "camera_mode": {"lifecycle": {"state": "CLOSED", "capture_process": capture}}}


@pytest.fixture
def setup_benchmark(monkeypatch, tmp_path):
    global APP
    APP = QApplication.instance() or QApplication([])
    FakeWorker.instances = []
    FakeWorker.finish_delay = 0
    monkeypatch.setattr(benchmark, "VisionWorker", FakeWorker)
    monkeypatch.setattr(benchmark, "user_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("workplace_guard.gui.theme.apply_theme", lambda app: None)
    monkeypatch.setattr(VideoView, "show", lambda self: None)
    # The fixture supplies the permission outcome; macOS APIs are never called.
    return tmp_path / "camera-report.json"


def test_worker_does_not_start_until_permission_grant_on_event_loop(monkeypatch, setup_benchmark):
    checked = []
    def request(context, allow, deny):
        assert FakeWorker.instances[0].starts == 0
        checked.append(True)
        QTimer.singleShot(0, allow)
    monkeypatch.setattr(permissions, "ensure_camera_permission", request)
    assert benchmark.run_benchmark({}, seconds=.1, report_path=setup_benchmark) == 0
    worker = FakeWorker.instances[0]
    assert checked and worker.starts == 1 and worker.waits == 1
    assert json.loads(setup_benchmark.read_text(encoding="utf-8"))["camera_permission"] == "granted"


def test_permission_denial_quits_without_starting_worker_or_waiting_camera_timeout(monkeypatch, setup_benchmark):
    monkeypatch.setattr(permissions, "ensure_camera_permission", lambda context, allow, deny: deny())
    started = time.perf_counter()
    assert benchmark.run_benchmark({}, seconds=.1, report_path=setup_benchmark) == 1
    assert time.perf_counter() - started < 2.
    worker = FakeWorker.instances[0]
    assert worker.starts == worker.waits == worker.stops == 0
    report = json.loads(setup_benchmark.read_text(encoding="utf-8"))
    assert report["camera_permission"] == "denied" and report["errors"]


@pytest.mark.parametrize("state,process_update", [
    ("SHUTDOWN_FAILED", {"exit_confirmed": False, "exit_code": 65536}),
    ("CLOSED", {"forced": True, "exit_code": 65536}),
    ("CLOSED", {"native_released": False}),
    ("CLOSED", {"shutdown_timed_out": True}),
])
def test_benchmark_rejects_failed_capture_even_after_frames(
        monkeypatch, setup_benchmark, capsys, state, process_update):
    original = FakeWorker.metrics
    def metrics(worker):
        data = original(worker)
        lifecycle = data["camera_mode"]["lifecycle"]
        lifecycle["state"] = state
        lifecycle["capture_process"].update(process_update)
        return data
    monkeypatch.setattr(FakeWorker, "metrics", metrics)
    monkeypatch.setattr(permissions, "ensure_camera_permission", lambda context, allow, deny: allow())
    assert benchmark.run_benchmark({}, seconds=.1, report_path=setup_benchmark) == 1
    report = json.loads(setup_benchmark.read_text(encoding="utf-8"))
    assert report["captured_frames"] == 2 and not report["passed"]
    assert any("123" in error for error in report["errors"])
    assert "КАМЕРА ВЫКЛЮЧЕНА" not in capsys.readouterr().out


def test_model_cache_checks_final_os_outcome_after_session_handoff():
    runtime = Mock()
    runtime.process_status.return_value = {"pid": 111, "exit_confirmed": False, "exit_code": 65536}
    shutdown = {}
    with benchmark.benchmark_model_cache(shutdown_report=shutdown) as cache:
        cache["yolo_runtime"] = ("cache key", runtime)
    runtime.close.assert_called_once()
    assert "111" in shutdown["error"]
    assert shutdown["model_process"]["exit_confirmed"] is False


def test_closing_pending_permission_cancels_and_late_grant_cannot_revive_camera(monkeypatch, setup_benchmark):
    callbacks = []
    def request(context, allow, deny):
        callbacks.append(allow)
        QTimer.singleShot(0, lambda: context.closeEvent(QCloseEvent()))
    monkeypatch.setattr(permissions, "ensure_camera_permission", request)
    assert benchmark.run_benchmark({}, seconds=.1, report_path=setup_benchmark) == 1
    callbacks[0]()
    worker = FakeWorker.instances[0]
    assert worker.starts == worker.waits == worker.stops == 0
    assert json.loads(setup_benchmark.read_text(encoding="utf-8"))["camera_permission"] == "cancelled"


def test_time_spent_answering_permission_prompt_does_not_expire_camera_start_deadline(monkeypatch, setup_benchmark):
    clock = [0.]
    monkeypatch.setattr(benchmark.time, "monotonic", lambda: clock[0])
    FakeWorker.finish_delay = 50  # Allow the real 20ms Qt preview timer to tick.
    def request(context, allow, deny):
        clock[0] = 100.
        allow()
    monkeypatch.setattr(permissions, "ensure_camera_permission", request)
    assert benchmark.run_benchmark({}, seconds=.1, report_path=setup_benchmark) == 0
    worker = FakeWorker.instances[0]
    assert worker.starts == 1 and worker.stops == 0
    report = json.loads(setup_benchmark.read_text(encoding="utf-8"))
    assert report["camera_permission_wait_seconds"] == 100.


@pytest.fixture
def native_benchmark_api(monkeypatch, setup_benchmark):
    """Real permission broker/Qt loops, fake OS and worker; never activates TCC."""
    import sys
    from types import SimpleNamespace
    from shiboken6 import delete
    existing = getattr(APP, "_camera_permission_broker", None)
    if existing is not None:
        existing._shutdown()
        delete(existing)
        del APP._camera_permission_broker
    native = SimpleNamespace(authorizationStatusForMediaType_=Mock(return_value=3),
        requestAccessForMediaType_completionHandler_=Mock())
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=native, AVMediaTypeVideo="video",
        AVAuthorizationStatusAuthorized=3, AVAuthorizationStatusDenied=2,
        AVAuthorizationStatusRestricted=1, AVAuthorizationStatusNotDetermined=0))
    monkeypatch.setattr(permissions.sys, "platform", "darwin")
    expired = []
    watchdog = QTimer(APP)
    watchdog.setSingleShot(True)
    watchdog.setInterval(1500)
    watchdog.timeout.connect(lambda: (expired.append(True), APP.quit()))
    def run(path):
        watchdog.start()
        try:
            return benchmark.run_benchmark({}, seconds=.1, report_path=path)
        finally:
            watchdog.stop()
    yield native, run, expired
    watchdog.stop()
    delete(watchdog)
    broker = getattr(APP, "_camera_permission_broker", None)
    if broker is not None:
        broker._shutdown()
        delete(broker)
        del APP._camera_permission_broker
    APP.processEvents()


def test_native_benchmark_twice_rechecks_authorization_with_new_broker(native_benchmark_api, tmp_path):
    native, run, expired = native_benchmark_api
    assert run(tmp_path / "first.json") == 0
    first_broker = APP._camera_permission_broker
    assert first_broker._closed
    assert run(tmp_path / "second.json") == 0
    assert APP._camera_permission_broker is not first_broker
    assert [worker.starts for worker in FakeWorker.instances] == [1, 1]
    assert native.authorizationStatusForMediaType_.call_count == 2
    native.requestAccessForMediaType_completionHandler_.assert_not_called()
    assert not expired


@pytest.mark.parametrize("complete_between_sessions", [False, True])
def test_cancelled_benchmark_reuses_only_pending_native_result_in_next_session(
        native_benchmark_api, tmp_path, complete_between_sessions):
    native, run, expired = native_benchmark_api
    native.authorizationStatusForMediaType_.return_value = 0
    callbacks = []
    def request(media, callback):
        callbacks.append(callback)
        view = next(widget for widget in APP.topLevelWidgets()
                    if isinstance(widget, VideoView) and not getattr(widget, "_closed", False))
        QTimer.singleShot(0, lambda: view.closeEvent(QCloseEvent()))
    native.requestAccessForMediaType_completionHandler_.side_effect = request
    assert run(tmp_path / "cancelled.json") == 1
    first_worker = FakeWorker.instances[0]
    assert first_worker.starts == first_worker.waits == 0
    if complete_between_sessions:
        callbacks[0](True)
        APP.processEvents()
        assert first_worker.starts == 0
        native.authorizationStatusForMediaType_.return_value = 3
    else:
        # The OS prompt from the first loop remains in flight. An explicit new
        # Start may subscribe to its eventual reply without creating a prompt.
        QTimer.singleShot(0, lambda: callbacks[0](True))
    assert run(tmp_path / "next.json") == 0
    assert first_worker.starts == 0
    assert FakeWorker.instances[1].starts == 1
    assert native.requestAccessForMediaType_completionHandler_.call_count == 1
    assert native.authorizationStatusForMediaType_.call_count == (2 if complete_between_sessions else 1)
    assert not expired
