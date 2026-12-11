"""Normal startup, recovery and camera ownership regressions (no hardware)."""
import json
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard import camera as cameras
from workplace_guard import camera_modes as modes
from workplace_guard.camera_lifecycle import CameraManager, CameraModeCache, CameraOwnershipError


def test_camera_manager_rejects_concurrent_registration_and_monitoring():
    manager = CameraManager()
    lease = manager.acquire(0, "vision_monitor", "initial_start")
    try:
        with pytest.raises(CameraOwnershipError):
            manager.acquire(0, "vision_enroll", "initial_start")
        assert manager.snapshot(0)["open_calls"] == 1
        manager.ready(0, lease)
        manager.activate(0, "vision_monitor")
        assert manager.snapshot(0)["state"] == "STREAMING"
    finally:
        manager.release(0, lease)
    assert manager.snapshot(0)["state"] == "CLOSED"


def test_unknown_shutdown_keeps_camera_owned():
    manager = CameraManager()
    token = manager.acquire(0, "vision_monitor", "start")
    manager.release(0, token, stopped=False)
    with pytest.raises(CameraOwnershipError):
        manager.acquire(0, "vision_enroll", "start")
    assert manager.snapshot(0)["state"] == "SHUTDOWN_FAILED"


def test_competing_threads_never_obtain_two_leases():
    manager = CameraManager()
    barrier = threading.Barrier(9)
    acquired, failed = [], []
    def compete():
        barrier.wait()
        try:
            acquired.append(manager.acquire(0, "worker", "race"))
        except CameraOwnershipError:
            failed.append(True)
    threads = [threading.Thread(target=compete) for _ in range(8)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=2)
    assert len(acquired) == 1 and len(failed) == 7
    manager.release(0, acquired[0])


@pytest.fixture
def cache_environment(monkeypatch, tmp_path):
    from workplace_guard import camera_devices
    monkeypatch.setattr(camera_devices, "enumerate_camera_devices", lambda **kwargs: [])
    monkeypatch.setattr(camera_devices, "camera_privacy_denied", lambda: False)
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path))
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    return tmp_path


def test_normal_auto_start_opens_once_without_benchmark_and_restores_cache(monkeypatch, cache_environment):
    opened, active = [], []
    class Capture:
        def __init__(self, **kwargs):
            assert not active
            opened.append(kwargs)
            active.append(self)
            self.info = {"applied": {"frame_width": 1280, "frame_height": 720, "fourcc": "MJPG"}}
        def release(self):
            active.remove(self)
    monkeypatch.setattr(modes, "_ProcessCapture", Capture)
    forbidden = Mock(side_effect=AssertionError("ordinary start must not benchmark"))
    monkeypatch.setattr(modes, "measure_capture", forbidden)
    for owner in ["vision_monitor", "vision_enroll", "vision_monitor"]:
        with cameras.Camera(width=1920, height=1080, auto_mode=True, requester=owner) as camera:
            assert len(active) == 1
            assert camera.info["selection"]["source"] == ("requested_mode" if len(opened) == 1 else "saved_mode")
    assert len(opened) == 3
    assert opened[0]["width"] == 1920
    assert all(call["width"] == 1280 and call["fourcc"] == "MJPG" for call in opened[1:])
    assert not active
    forbidden.assert_not_called()


def test_settings_change_invalidates_saved_mode(monkeypatch, cache_environment):
    cache = CameraModeCache()
    cache.save(cache.key(0, 1920, 1080, "auto", 30, None),
               {"backend": "dshow", "width": 1280, "height": 720, "fps": 30, "fourcc": "MJPG"})
    assert cache.get(cache.key(0, 1920, 1080, "auto", 15, None)) is None
    assert cache.get(cache.key(1, 1920, 1080, "auto", 30, None)) is None
    assert cache.get(cache.key(0, 640, 480, "auto", 30, None)) is None


def test_failed_saved_mode_retries_once_then_falls_back_without_benchmark(monkeypatch, cache_environment):
    saved = {"backend": "dshow", "width": 1280, "height": 720, "fps": 30, "fourcc": "MJPG"}
    cache = CameraModeCache()
    cache.save(cache.key(0, 1920, 1080, "auto", 30, None), saved)
    replacement = Mock(info={"selection": {"backend": "msmf", "width": 1280, "height": 720,
                                           "fps": 30, "fourcc": None}, "applied": {}})
    factory = Mock(side_effect=[cameras.CameraError("busy"), cameras.CameraError("busy"), replacement])
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    fallback = Mock(side_effect=AssertionError("startup must not measure camera modes"))
    monkeypatch.setattr(modes, "select_camera_mode", fallback)
    with cameras.Camera(width=1920, height=1080, auto_mode=True):
        assert [call.kwargs["reopen_reason"] for call in factory.call_args_list] == ["saved_mode", "saved_mode_retry", "backend_failed"]
        assert [call.kwargs["backend"] for call in factory.call_args_list] == ["dshow", "dshow", "msmf"]
    fallback.assert_not_called()
    assert cache.get(cache.key(0, 1920, 1080, "auto", 30, None))["backend"] == "msmf"


def test_corrupt_camera_cache_does_not_block_startup(cache_environment):
    cache = CameraModeCache()
    cache.path.write_text("{broken", encoding="utf-8")
    assert cache.get("key") is None
    cache.path.write_text(json.dumps({"version": 1, "key": "key", "mode": []}), encoding="utf-8")
    assert cache.get("key") is None


def test_unwritable_camera_cache_does_not_block_preview(monkeypatch, tmp_path):
    cache = CameraModeCache(tmp_path / "cache.json")
    monkeypatch.setattr(type(tmp_path), "mkdir", Mock(side_effect=PermissionError()))
    cache.save("key", {})


def worker_frames(connection, index, backend_code, width, height, fps=30, fourcc=None, first_frame_timeout=3, *, stop_event=None):
    connection.send(("ready", np.zeros((8, 8, 3), dtype=np.uint8)))
    while connection.recv() == "read":
        connection.send(("frame", np.zeros((8, 8, 3), dtype=np.uint8)))
    connection.close()


def test_native_capture_lease_rejects_second_owner_and_survives_ten_start_stop_cycles(monkeypatch):
    manager = CameraManager()
    # Real spawn fake workers must retain the host platform. This test checks
    # ownership/release, not a Windows backend, and never opens a native device.
    backend = cameras.get_camera_backends()[0]
    monkeypatch.setattr(cameras, "CAMERA_MANAGER", manager)
    monkeypatch.setattr(cameras, "_capture_worker", worker_frames)
    for cycle in range(10):
        with cameras.Camera(backend=backend, requester="vision_monitor", open_timeout=5) as capture:
            assert capture.read().shape == (8, 8, 3)
            with pytest.raises(cameras.CameraError, match="другим режимом"):
                cameras.Camera(backend=backend, requester="vision_enroll", open_timeout=5)
            assert manager.snapshot(0)["open_calls"] == cycle + 1
            assert manager.snapshot(0)["release_calls"] == cycle
        assert manager.snapshot(0)["release_calls"] == cycle + 1
    assert manager.snapshot(0)["state"] == "CLOSED"


def test_ownership_conflict_never_probes_another_backend(monkeypatch):
    error = cameras.CameraError("another mode owns this device")
    error.__cause__ = CameraOwnershipError("busy")
    factory = Mock(side_effect=error)
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    monkeypatch.setattr(cameras, "_ProcessCapture", factory)
    with pytest.raises(cameras.CameraError):
        cameras.Camera(backend="auto")
    factory.assert_called_once()


def test_auto_ownership_conflict_never_starts_recovery(monkeypatch, cache_environment):
    error = cameras.CameraError("another mode owns this device")
    error.__cause__ = CameraOwnershipError("busy")
    monkeypatch.setattr(modes, "_ProcessCapture", Mock(side_effect=error))
    recovery = Mock(side_effect=AssertionError("must not attempt camera recovery"))
    monkeypatch.setattr(modes, "select_camera_mode", recovery)
    with pytest.raises(cameras.CameraError):
        cameras.Camera(backend="auto", auto_mode=True)
    recovery.assert_not_called()


def test_lease_release_is_idempotent_and_failed_shutdown_stays_owned():
    manager = CameraManager()
    first = manager.acquire(0, "monitor", "start")
    manager.release(0, first)
    manager.release(0, first)
    second = manager.acquire(0, "enroll", "mode_handoff")
    manager.release(0, first)  # A delayed old owner must not release a new lease.
    assert manager.snapshot(0)["state"] == "OPENING"
    assert manager.snapshot(0)["release_calls"] == 1
    manager.release(0, second)
    assert manager.snapshot(0)["open_calls"] == manager.snapshot(0)["release_calls"] == 2
