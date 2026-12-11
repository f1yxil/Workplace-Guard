"""Camera startup fixes that do not require opening any physical device."""
import threading
import time
import signal
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard import camera as cameras
from workplace_guard import camera_devices as devices
from workplace_guard.camera_lifecycle import CameraManager, CameraOwnershipError


class Driver:
    def __init__(self):
        self.values = {
            cv2.CAP_PROP_FRAME_WIDTH: 1280., cv2.CAP_PROP_FRAME_HEIGHT: 720.,
            cv2.CAP_PROP_FPS: 30., cv2.CAP_PROP_BUFFERSIZE: 0., cv2.CAP_PROP_FOURCC: 0.,
        }
        self.set_calls = []

    def get(self, prop):
        return self.values.get(prop, 0.)

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        self.values[prop] = value
        return True

    def getBackendName(self):
        return "DSHOW"


@pytest.mark.parametrize("property_id", [cv2.CAP_PROP_FPS, cv2.CAP_PROP_FOURCC])
def test_optional_mode_query_failure_does_not_discard_a_valid_stream(property_id):
    driver = Driver()
    original = driver.get

    def get(prop):
        if prop == property_id:
            raise cv2.error("property is not supported by the camera provider")
        return original(prop)

    driver.get = get
    mode = cameras.applied_capture_mode(driver, np.zeros((720, 1280, 3), dtype=np.uint8))
    assert (mode["frame_width"], mode["frame_height"]) == (1280, 720)
    assert mode["fps"] is None if property_id == cv2.CAP_PROP_FPS else mode["fourcc"] == "unknown"
    assert mode["unavailable_properties"]


@pytest.mark.parametrize("property_id", [cv2.CAP_PROP_FPS, cv2.CAP_PROP_BUFFERSIZE])
def test_unsupported_optional_setter_does_not_force_backend_reopen(property_id):
    driver = Driver()
    driver.values[cv2.CAP_PROP_FPS] = 0.
    original = driver.set

    def set_value(prop, value):
        if prop == property_id:
            raise cv2.error("this optional setter is unsupported")
        return original(prop, value)

    driver.set = set_value
    mode = cameras.configure_capture(driver, 1280, 720, fps=30, fourcc=None)
    name = "fps" if property_id == cv2.CAP_PROP_FPS else "buffer_size"
    assert mode["accepted"][name] is False
    assert name in mode["property_errors"]
    assert mode["requested"]["fps"] == 30


def test_unknown_fourcc_readback_does_not_reset_the_capture_graph_twice():
    driver = Driver()
    original = driver.get
    driver.get = lambda prop: 0. if prop == cv2.CAP_PROP_FOURCC else original(prop)
    result = cameras.configure_capture(driver, 1280, 720, fps=30, fourcc="MJPG")
    assert driver.set_calls.count((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))) == 1
    assert result["requested"]["fourcc_before_reapply"] == "unknown"
    assert "fourcc_reapplied" not in result["accepted"]


def test_native_worker_keeps_first_valid_stream_when_optional_metadata_is_unsupported(monkeypatch, caplog):
    class Provider(Driver):
        def isOpened(self):
            return True
        def get(self, prop):
            if prop in {cv2.CAP_PROP_FPS, cv2.CAP_PROP_FOURCC}:
                raise cv2.error("optional metadata unavailable")
            return super().get(prop)
        def read(self):
            time.sleep(.002)
            return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    provider = Provider()
    provider.release = Mock()
    factory = Mock(return_value=provider)
    monkeypatch.setattr(cameras.cv2, "VideoCapture", factory)
    messages = []
    connection = Mock()
    connection.send.side_effect = messages.append
    connection.recv.return_value = "stop"
    previous = signal.getsignal(signal.SIGINT)
    try:
        cameras._capture_worker(connection, 0, cv2.CAP_DSHOW, 1280, 720, 30, "MJPG", 1)
    finally:
        signal.signal(signal.SIGINT, previous)
    factory.assert_called_once_with(0, cv2.CAP_DSHOW)
    assert any(kind == "ready" for kind, payload in messages)
    assert not any(kind == "error" for kind, payload in messages)
    actual = next(payload["applied"] for kind, payload in messages if kind == "mode")
    assert actual["fps"] is None and actual["fourcc"] == "unknown"
    assert "metadata partly unavailable" in caplog.text
    provider.release.assert_called_once()


def test_failed_required_fourcc_setter_is_not_silently_hidden():
    driver = Driver()
    original = driver.set
    driver.set = lambda prop, value: (_ for _ in ()).throw(cv2.error("format failure")) if prop == cv2.CAP_PROP_FOURCC else original(prop, value)
    with pytest.raises(cv2.error, match="format failure"):
        cameras.configure_capture(driver, 1280, 720, fps=30, fourcc="MJPG")


def test_metadata_nested_backend_mapping_is_not_mutated_by_a_caller(monkeypatch):
    rows = [{"index": 0, "name": "USB", "device_id": "one", "source": "directshow",
             "index_backend": "dshow", "backend_indices": {"dshow": 0, "msmf": 1}}]
    monkeypatch.setattr(devices.sys, "platform", "win32")
    monkeypatch.setattr(devices, "_cached_at", float("-inf"))
    monkeypatch.setattr(devices, "_cached_devices", [])
    monkeypatch.setattr(devices, "_directshow_devices", Mock(return_value=rows))
    first = devices.enumerate_camera_devices()
    first[0]["backend_indices"]["msmf"] = 99
    assert devices.enumerate_camera_devices()[0]["backend_indices"]["msmf"] == 1


def test_camera_metadata_prefetch_is_nonblocking_deduplicated_and_never_opens_camera(monkeypatch):
    entered, unblock = threading.Event(), threading.Event()
    calls = []

    def inventory():
        calls.append(threading.get_ident())
        entered.set()
        assert unblock.wait(2)
        return []

    monkeypatch.setattr(devices.sys, "platform", "win32")
    monkeypatch.setattr(devices, "_cached_at", float("-inf"))
    monkeypatch.setattr(devices, "_cached_devices", [])
    monkeypatch.setattr(devices, "_directshow_devices", inventory)
    forbidden = Mock(side_effect=AssertionError("Metadata must not activate the camera"))
    monkeypatch.setattr(cameras.cv2, "VideoCapture", forbidden)
    started = time.perf_counter()
    reader = devices.prefetch_camera_devices()
    try:
        assert entered.wait(1)
        assert devices.prefetch_camera_devices() is reader
        assert time.perf_counter() - started < .5
        assert calls == [reader.ident]
    finally:
        unblock.set()
        reader.join(2)
    assert not reader.is_alive()
    assert devices.prefetch_camera_devices() is None
    forbidden.assert_not_called()


def test_inflight_metadata_invalidation_is_fast_and_old_indices_are_not_recached(monkeypatch):
    entered, unblock = threading.Event(), threading.Event()
    active = 0
    maximum_active = 0
    calls = 0
    results = []

    def inventory():
        nonlocal active, maximum_active, calls
        calls += 1
        active += 1
        maximum_active = max(maximum_active, active)
        try:
            if calls == 1:
                entered.set()
                assert unblock.wait(2)
                return [{"index": 0, "name": "Old USB", "device_id": "old"}]
            return [{"index": 1, "name": "New USB", "device_id": "new"}]
        finally:
            active -= 1

    monkeypatch.setattr(devices.sys, "platform", "win32")
    monkeypatch.setattr(devices, "_cached_at", float("-inf"))
    monkeypatch.setattr(devices, "_cached_devices", [])
    monkeypatch.setattr(devices, "_directshow_devices", inventory)
    prefetch = devices.prefetch_camera_devices()
    waiter = threading.Thread(target=lambda: results.append(devices.enumerate_camera_devices(refresh=True)))
    try:
        assert entered.wait(1)
        waiter.start()
        started = time.perf_counter()
        devices.invalidate_camera_devices()
        assert time.perf_counter() - started < .2
        assert calls == 1 and devices._cached_at == float("-inf")
    finally:
        unblock.set()
        prefetch.join(2)
        if waiter.ident is not None:
            waiter.join(2)
    assert not prefetch.is_alive() and not waiter.is_alive()
    assert maximum_active == 1 and calls == 2
    assert results[0][0]["device_id"] == "new"
    assert devices.enumerate_camera_devices()[0]["index"] == 1


def test_repeated_shutdown_failure_keeps_one_release_and_one_lease():
    manager = CameraManager()
    lease = manager.acquire(0, "monitor", "start")
    manager.release(0, lease, stopped=False, reason="OS_shutdown_failed", pending_pid=42)
    manager.release(0, lease, stopped=False, reason="duplicate_cleanup", pending_pid=42)
    assert manager.snapshot(0)["release_calls"] == 1
    assert manager.snapshot(0)["state"] == "SHUTDOWN_FAILED"
    with pytest.raises(CameraOwnershipError):
        manager.acquire(1, "registration", "start")


def test_lifecycle_mode_snapshot_cannot_change_its_recorded_actual_mode():
    manager = CameraManager()
    lease = manager.acquire(0, "monitor", "start")
    info = {"applied": {"fps": 30, "fourcc": "MJPG"}}
    manager.ready(0, lease, info)
    info["applied"]["fps"] = 5
    report = manager.snapshot(0)
    assert report["last_mode"]["applied"]["fps"] == 30
    report["last_mode"]["applied"]["fourcc"] = "YUY2"
    assert manager.snapshot(0)["last_mode"]["applied"]["fourcc"] == "MJPG"
    manager.release(0, lease)
