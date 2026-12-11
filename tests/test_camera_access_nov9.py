"""Exercise the camera-access boundary without opening any physical device."""

import queue
import threading
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard import camera as cameras, camera_devices, camera_modes
from workplace_guard.camera_lifecycle import CameraManager, CameraModeCache
from workplace_guard.camera_session import CameraSession
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker


def startup_exchange(monkeypatch, messages):
    clock = [0.]
    inbox = iter(messages)
    pending = next(inbox, None)

    def receive(timeout):
        nonlocal pending
        if pending is not None and pending[0] <= clock[0] + timeout:
            clock[0], message = pending
            pending = next(inbox, None)
            return message
        clock[0] += timeout
        raise queue.Empty

    monkeypatch.setattr(cameras.time, "monotonic", lambda: clock[0])
    capture = object.__new__(cameras._ProcessCapture)
    capture._label, capture.info = "Test camera", {}
    capture._messages = Mock(get=receive)
    capture._on_access_wait = Mock()
    budget = cameras._StartupBudget(0., 1., .5, interactive=True)
    return capture, budget


def test_approval_after_old_startup_deadline_accepts_existing_capture(monkeypatch):
    frame = np.zeros((6, 6, 3), dtype=np.uint8)
    capture, budget = startup_exchange(monkeypatch, [
        (.1, ("stage", "открытие устройства")),
        (.2, ("stage", "настройка формата, разрешения и FPS")),
        (4., ("stage", "получение первого кадра")),
        (4.1, ("ready", frame)),
    ])
    assert capture._wait_for_frame("ready", 1., 1., "spawn", startup_budget=budget) is frame
    capture._on_access_wait.assert_called_once()


@pytest.mark.parametrize("response, expected", [
    ([], "startup_access_timeout"),
    ([(4., ("error", "provider failed without a status code"))], "startup_access_unconfirmed"),
    ([(4., ("camera_error", {"code": "permission_denied", "detail": "E_ACCESSDENIED"}))],
     "permission_denied"),
])
def test_access_wait_distinguishes_ambiguous_and_explicit_outcomes(monkeypatch, response, expected):
    capture, budget = startup_exchange(monkeypatch, [(.1, ("stage", "открытие устройства")), *response])
    with pytest.raises(cameras.CameraError) as caught:
        capture._wait_for_frame("ready", 1., 1., "spawn", startup_budget=budget)
    assert caught.value.code == expected
    assert caught.value.stage == "открытие устройства"
    capture._on_access_wait.assert_called_once()


def test_stop_interrupts_access_wait(monkeypatch):
    capture, budget = startup_exchange(monkeypatch, [(.1, ("stage", "открытие устройства"))])
    stop = threading.Event()
    capture._cancelled = stop.is_set
    capture._on_access_wait.side_effect = stop.set
    with pytest.raises(cameras.CameraError) as caught:
        capture._wait_for_frame("ready", 1., 1., "spawn", startup_budget=budget)
    assert caught.value.code == "cancelled"
    capture._on_access_wait.assert_called_once()


def test_spawn_delay_does_not_claim_it_is_camera_access_wait(monkeypatch):
    capture, budget = startup_exchange(monkeypatch, [])
    with pytest.raises(cameras.CameraError) as caught:
        capture._wait_for_frame("ready", 1., 1., "spawn", startup_budget=budget)
    assert caught.value.code == "timeout"
    capture._on_access_wait.assert_not_called()


def test_native_explicit_denial_reaches_parent_as_typed_message(monkeypatch):
    monkeypatch.setattr(cameras.signal, "signal", Mock())
    monkeypatch.setattr(cameras.cv2, "VideoCapture", Mock(side_effect=PermissionError("test denial")))
    connection = Mock()
    cameras._capture_worker(connection, 0, cameras.cv2.CAP_DSHOW, 640, 480)
    assert ("camera_error", {"code": "permission_denied", "detail": "PermissionError: test denial"}) in [
        call.args[0] for call in connection.send.call_args_list]
    connection.close.assert_called_once()


@pytest.fixture
def windows_capture_modes(monkeypatch, tmp_path):
    device = {"index": 0, "name": "Test camera", "device_id": "test-device",
              "index_backend": "dshow", "backend_indices": {"dshow": 0, "msmf": 0}}
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    monkeypatch.setattr(camera_devices, "camera_privacy_denied", lambda: False)
    monkeypatch.setattr(camera_devices, "choose_camera_device", lambda *a, **kw: (device, [device]))
    monkeypatch.setattr(camera_devices, "machine_fingerprint", lambda: "test-machine")
    cache = CameraModeCache(tmp_path / "modes.json")
    monkeypatch.setattr(camera_modes, "CameraModeCache", lambda: cache)
    return cache


def open_test_mode(*, fps=0, on_access_wait=None):
    return camera_modes.open_camera_mode(index=0, width=1920, height=1080, backend="auto", fps=fps,
                                        open_timeout=1., read_timeout=1., on_access_wait=on_access_wait)


@pytest.mark.parametrize("code", ["permission_denied", "startup_access_timeout", "startup_access_unconfirmed"])
def test_access_failure_stops_fallback_until_explicit_retry(monkeypatch, windows_capture_modes, code):
    factory = Mock(side_effect=cameras.CameraError("test access failure", code=code))
    monkeypatch.setattr(camera_modes, "_ProcessCapture", factory)
    status = Mock()
    with pytest.raises(cameras.CameraError) as caught:
        open_test_mode(on_access_wait=status)
    assert caught.value.code == code
    factory.assert_called_once()
    assert factory.call_args.kwargs["on_access_wait"] is status


def test_auto_fps_reuses_legacy_geometry_without_forcing_rate(monkeypatch, windows_capture_modes):
    cache = windows_capture_modes
    key = cache.key(0, 1920, 1080, "auto", 30, None, "test-device")
    cache.save(key, {"backend": "dshow", "width": 1280, "height": 720, "fps": 30, "fourcc": "MJPG"})
    factory = Mock(return_value=Mock(info={}))
    monkeypatch.setattr(camera_modes, "_ProcessCapture", factory)
    open_test_mode()
    assert factory.call_args.kwargs["width"] == 1280
    assert factory.call_args.kwargs["fps"] == 0
    assert cache.get(cache.key(0, 1920, 1080, "auto", 0, None, "test-device"))["fps"] == 0


def test_auto_fps_does_not_touch_native_rate_setter():
    driver = Mock(get=Mock(return_value=0.0))
    cameras.configure_capture(driver, 1920, 1080, fps=0)
    assert all(call.args[0] != cameras.cv2.CAP_PROP_FPS for call in driver.set.call_args_list)


def test_timed_out_saved_mode_is_not_opened_twice(monkeypatch, windows_capture_modes):
    cache = windows_capture_modes
    key = cache.key(0, 1920, 1080, "auto", 0, None, "test-device")
    cache.save(key, {"backend": "dshow", "width": 1920, "height": 1080, "fps": 0, "fourcc": "MJPG"})
    factory = Mock(side_effect=[cameras.CameraError("driver stalled", code="timeout", stage="fps"), Mock(info={})])
    monkeypatch.setattr(camera_modes, "_ProcessCapture", factory)
    open_test_mode()
    assert [call.kwargs["reopen_reason"] for call in factory.call_args_list] == ["saved_mode", "backend_failed"]


def test_stopped_worker_cannot_clear_session_cancel_flag_and_open_camera():
    session = CameraSession()
    session.request_close()
    factory = Mock()
    with pytest.raises(cameras.CameraError) as caught:
        with session.camera(factory=factory, cancelled=lambda: True):
            pytest.fail("Cancelled session unexpectedly entered")
    assert caught.value.code == "cancelled"
    factory.assert_not_called()


def test_worker_reports_wait_for_access_with_camera_inactive():
    worker = VisionWorker(defaults(), mode="preview")
    worker._camera_access_wait()
    assert worker.metrics()["camera_connection_state"] == "waiting_access"
    assert worker.metrics()["camera_available"] is False
    assert worker.protection_health()["camera_ready"] is False


def test_native_open_and_release_evidence_is_distinct_from_lease_counts():
    manager = CameraManager()
    lease = manager.acquire(0, "monitor", "initial_start")
    assert manager.snapshot(0)["open_calls"] == 1
    assert manager.snapshot(0)["native_opened"] == 0
    manager.record_native_event(0, lease, "native_open_started")
    manager.record_native_event(0, "old token", "camera_opened")
    assert manager.snapshot(0)["native_opened"] == 0
    manager.record_native_event(0, lease, "camera_opened")
    manager.record_native_event(0, lease, "native_release_completed")
    manager.release(0, lease)
    counters = manager.snapshot(0)
    assert counters["native_open_attempts"] == counters["native_opened"] == counters["native_released"] == 1


def test_native_capture_timing_reports_completed_reads_only():
    frame = np.zeros((6, 6, 3), dtype=np.uint8)
    driver = Mock()
    reader = cameras._FreshFrames(driver, frame)

    def read():
        reader.stop.set()
        return True, frame

    driver.read.side_effect = read
    reader._run()
    _, stats = reader.latest(1)
    timing = stats["native_capture_timings"]["native_read_wait_and_decode"]
    assert timing["samples"] == 1
    assert timing["total_calls"] == 1
    assert 0 <= timing["p50_ms"] <= timing["p95_ms"]
