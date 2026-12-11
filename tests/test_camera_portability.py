"""Device portability, bounded failures and safe native-backend association."""
import json
import subprocess
import threading
import time
from unittest.mock import Mock

import pytest

from workplace_guard import camera as cameras
from workplace_guard import camera_devices as devices
from workplace_guard.camera_devices import enumerate_camera_devices as real_enumeration
from workplace_guard import camera_modes as modes
from workplace_guard.camera_lifecycle import CameraManager, CameraModeCache, CameraOwnershipError
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker
from test_worker import FakeCamera, wait_until


def native_devices():
    # Deliberately reversed backend order and identical display names.
    return [dict(index=0, name="USB Camera", device_id="a", source="directshow",
                 index_backend="dshow", backend_indices={"dshow": 0, "msmf": 1}),
            dict(index=1, name="USB Camera", device_id="b", source="directshow",
                 index_backend="dshow", backend_indices={"dshow": 1, "msmf": 0})]


@pytest.fixture
def environment(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path))
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    monkeypatch.setattr(devices, "camera_privacy_denied", lambda: False)
    monkeypatch.setattr(devices, "enumerate_camera_devices", lambda **kwargs: native_devices())
    return tmp_path


def open_mode(index=0, backend="auto", device_id=""):
    return modes.open_camera_mode(index=index, width=1920, height=1080, backend=backend,
                                  fps=30, open_timeout=5, read_timeout=3, device_id=device_id)


def test_metadata_merge_matches_device_interfaces_not_order_or_display_name():
    capture = "#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\\global"
    video = "#{e5323777-f976-4f5b-9b55-b94699c46e44}\\global"
    result = devices._merge_windows_devices({
        "DirectShow": [dict(Index=0, Name="USB Camera", Path="device-a" + capture),
                       dict(Index=1, Name="USB Camera", Path="device-b" + capture)],
        "MediaFoundation": [dict(Index=0, Name="USB Camera", Path="device-b" + video),
                            dict(Index=1, Name="USB Camera", Path="device-a" + video)]})
    assert len(result) == 2
    assert result[0]["backend_indices"] == {"dshow": 0, "msmf": 1}
    assert result[1]["backend_indices"] == {"dshow": 1, "msmf": 0}
    assert result[0]["device_id"] != result[1]["device_id"]
    assert all("Path" not in row and "device_path" not in row for row in result)


def test_metadata_does_not_merge_distinct_virtual_camera_paths_with_same_name():
    result = devices._merge_windows_devices({
        "DirectShow": [dict(Index=0, Name="Virtual Camera", Path="different-source-a")],
        "MediaFoundation": [dict(Index=0, Name="Virtual Camera", Path="different-source-b")]})
    assert len(result) == 2


def test_metadata_enumeration_uses_hidden_bounded_process_and_never_video_capture(monkeypatch):
    monkeypatch.setattr(cameras.cv2, "VideoCapture", Mock(side_effect=AssertionError("metadata must not open camera")))
    runner = Mock(return_value=Mock(stdout=json.dumps({"DirectShow": [], "MediaFoundation": []}).encode()))
    monkeypatch.setattr(devices.subprocess, "run", runner)
    assert devices._directshow_devices() == []
    assert 0 < runner.call_args.kwargs["timeout"] <= 5
    assert runner.call_args.kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert "ActivateObject(" not in devices._windows_metadata_script()


def test_metadata_is_cached_and_returned_as_copies(monkeypatch):
    monkeypatch.setattr(devices.sys, "platform", "win32")
    values = native_devices()
    runner = Mock(return_value=values)
    monkeypatch.setattr(devices, "_directshow_devices", runner)
    monkeypatch.setattr(devices, "_cached_at", float("-inf"))
    monkeypatch.setattr(devices, "_cached_devices", [])
    first = devices.enumerate_camera_devices()
    first[0]["name"] = "Changed by GUI"
    assert devices.enumerate_camera_devices()[0]["name"] == "USB Camera"
    runner.assert_called_once()


def test_saved_identity_repairs_index_without_opening_invalid_device(monkeypatch, environment):
    factory = Mock(return_value=Mock(info={"applied": {}}))
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    capture, backend, trials = open_mode(index=7, device_id="b")
    assert factory.call_args.kwargs["index"] == 1
    assert backend == "dshow" and not trials
    assert capture.info["selected_device"]["device_id"] == "b"


def test_new_machine_rejects_stale_camera_mode_and_repairs_invalid_index(monkeypatch, environment):
    old_mode = dict(backend="msmf", width=640, height=480, fps=15, fourcc=None)
    monkeypatch.setattr(devices, "machine_fingerprint", lambda: "old-computer")
    cache = CameraModeCache()
    cache.save(cache.key(7, 1920, 1080, "auto", 30, None), old_mode)
    monkeypatch.setattr(devices, "machine_fingerprint", lambda: "new-computer")
    factory = Mock(return_value=Mock(info={"applied": {}}))
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    open_mode(index=7)
    assert factory.call_count == 1
    assert factory.call_args.kwargs["index"] == 0
    assert factory.call_args.kwargs["backend"] == "dshow"
    assert factory.call_args.kwargs["width"] == 1920


def test_successful_primary_never_opens_fallback_or_another_camera(monkeypatch, environment):
    factory = Mock(return_value=Mock(info={"applied": {}}))
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    forbidden = Mock(side_effect=AssertionError("ordinary startup must not benchmark"))
    monkeypatch.setattr(modes, "measure_capture", forbidden)
    open_mode()
    factory.assert_called_once()
    forbidden.assert_not_called()


def test_failed_backend_uses_corresponding_native_index_and_saves_it_for_next_start(monkeypatch, environment):
    first = Mock(info={"applied": {}})
    second = Mock(info={"applied": {}})
    factory = Mock(side_effect=[cameras.CameraError("DSHOW failed"), first, second])
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    capture, backend, _ = open_mode(index=0, device_id="a")
    assert backend == "msmf"
    assert [(call.kwargs["index"], call.kwargs["backend"]) for call in factory.call_args_list] == [(0, "dshow"), (1, "msmf")]
    assert capture.info["selected_device"]["device_id"] == "a"
    open_mode(index=0, device_id="a")
    assert factory.call_args.kwargs["index"] == 1
    assert factory.call_args.kwargs["backend"] == "msmf"
    assert factory.call_args.kwargs["reopen_reason"] == "saved_mode"


def test_unmapped_multi_camera_fallback_is_skipped_instead_of_opening_wrong_device(monkeypatch, environment):
    rows = [{key: value for key, value in row.items() if key != "backend_indices"} for row in native_devices()]
    monkeypatch.setattr(devices, "enumerate_camera_devices", lambda **kwargs: rows)
    factory = Mock(side_effect=[cameras.CameraError("first unavailable"), Mock(info={"applied": {}})])
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    capture, backend, _ = open_mode()
    assert [(call.kwargs["index"], call.kwargs["backend"]) for call in factory.call_args_list] == [(0, "dshow"), (1, "dshow")]
    assert backend == "dshow" and capture.info["selected_device"]["device_id"] == "b"


def test_saved_failure_budget_is_four_and_then_manual_retry(monkeypatch, environment):
    cache = CameraModeCache()
    cache.save(cache.key(0, 1920, 1080, "auto", 30, None, "a"),
               dict(backend="dshow", width=1280, height=720, fps=30, fourcc="MJPG"))
    factory = Mock(side_effect=cameras.CameraError("driver busy", code="busy_or_unavailable"))
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    with pytest.raises(cameras.CameraError) as caught:
        open_mode()
    assert factory.call_count == 4
    assert caught.value.attempts_exhausted
    assert caught.value.code == "busy_or_unavailable"
    assert [call.kwargs["reopen_reason"] for call in factory.call_args_list] == ["saved_mode", "saved_mode_retry", "backend_failed", "alternative_device"]


def test_explicit_privacy_denial_does_not_probe_any_device(monkeypatch, environment):
    monkeypatch.setattr(devices, "camera_privacy_denied", lambda: True)
    factory = Mock(side_effect=AssertionError("privacy denied"))
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    with pytest.raises(cameras.CameraError) as caught:
        open_mode()
    assert caught.value.code == "permission_denied"
    factory.assert_not_called()


def test_application_camera_lease_also_excludes_a_different_index():
    manager = CameraManager()
    token = manager.acquire(0, "monitor", "start")
    try:
        with pytest.raises(CameraOwnershipError):
            manager.acquire(1, "registration", "start")
        assert manager.snapshot(1)["session_open_calls"] == 1
    finally:
        manager.release(0, token)
    assert manager.snapshot(1)["session_release_calls"] == 1


def test_null_driver_dimension_metadata_does_not_leak_open_capture(monkeypatch, environment):
    capture = Mock(info={"applied": {"frame_width": None, "frame_height": float("nan")}})
    monkeypatch.setattr(modes, "_ProcessCapture", Mock(return_value=capture))
    assert open_mode()[0] is capture
    cached = CameraModeCache().get(CameraModeCache.key(0, 1920, 1080, "auto", 30, None, "a"))
    assert cached["width"] == 1920 and cached["height"] == 1080


def test_benchmark_keeps_the_same_camera_across_reversed_backend_order(monkeypatch, environment):
    monkeypatch.setattr(modes.CAMERA_MANAGER, "snapshot", lambda index: {
        "state":"CLOSED", "capture_process":{"pid":21+index,"exit_confirmed":True,
        "exit_code":0,"native_released":True,"forced":False}})
    first = Mock(info={"applied": {}})
    second = Mock(info={"applied": {}})
    factory = Mock(side_effect=[first, second])
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    monkeypatch.setattr(modes, "camera_modes", lambda *args: [dict(backend="dshow", width=1280, height=720, fps=30, fourcc="MJPG"), dict(backend="msmf", width=1280, height=720, fps=30, fourcc=None)])
    monkeypatch.setattr(modes, "measure_capture", lambda *args: dict(measured_fps=30, frames=30, max_gap_ms=33))
    assert modes.benchmark_capture(index=0, report_path=environment / "report.json") == 0
    assert [(call.kwargs["index"], call.kwargs["backend"]) for call in factory.call_args_list] == [(0, "dshow"), (1, "msmf")]
    first.release.assert_called_once()
    second.release.assert_called_once()


def test_worker_automatic_disconnect_reconnect_preserves_one_reader():
    cameras_opened = []
    disconnected = threading.Event()
    class Disconnecting(FakeCamera):
        def __init__(self, *args, **kwargs):
            assert all(camera.closed for camera in cameras_opened)
            super().__init__()
            cameras_opened.append(self)
        def read(self):
            if len(cameras_opened) == 1 and disconnected.is_set():
                raise cameras.CameraError("unplugged", code="disconnected")
            return super().read()
    worker = VisionWorker(defaults() | {"camera_retry_delay": .01}, mode="preview", camera_factory=Disconnecting)
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["captured_frames"] >= 3)
        disconnected.set()
        wait_until(lambda: len(cameras_opened) == 2 and worker.metrics()["camera_available"])
        assert cameras_opened[0].closed and not cameras_opened[1].closed
        assert worker.metrics()["camera_generation"] == 1
        assert worker.metrics()["last_camera_error"]["code"] == "disconnected"
    finally:
        worker.request_stop()
        assert worker.wait(3000)
    assert all(camera.closed for camera in cameras_opened)


def test_worker_exhausted_start_waits_without_spinning_then_manual_retry_reuses_worker():
    calls = []
    def factory(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            error = cameras.CameraError("all attempts exhausted", code="busy_or_unavailable")
            error.attempts_exhausted = True
            raise error
        return FakeCamera()
    worker = VisionWorker(defaults(), mode="preview", camera_factory=factory)
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["last_camera_error"] is not None)
        time.sleep(.08)
        assert len(calls) == 1 and worker.isRunning()
        assert worker.metrics()["camera_fps"] == 0
        worker.request_camera_retry()
        wait_until(lambda: worker.metrics()["captured_frames"] >= 3)
        assert len(calls) == 2 and worker.metrics()["camera_available"]
    finally:
        worker.request_stop()
        assert worker.wait(3000)


def test_worker_waiting_for_manual_retry_stops_without_hanging():
    error = cameras.CameraError("privacy denied", code="permission_denied")
    worker = VisionWorker(defaults(), mode="preview", camera_factory=Mock(side_effect=error))
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["last_camera_error"] is not None)
    finally:
        worker.request_stop()
        assert worker.wait(1000)


def test_worker_reports_pending_driver_shutdown_and_never_retries():
    error = cameras._CameraShutdownError("driver remains unsignalled", code="shutdown_failed")
    error.camera_index, error.pending_pid = 1, 12345
    factory = Mock(side_effect=error)
    worker = VisionWorker(defaults(), mode="preview", camera_factory=factory)
    worker.start()
    assert worker.wait(3000)
    factory.assert_called_once()
    assert worker.metrics()["selected_camera_index"] == 1
    assert worker.metrics()["last_camera_error"]["code"] == "shutdown_failed"
    assert worker.metrics()["last_camera_error"]["pending_pid"] == 12345
    assert "USB" in worker.metrics()["last_camera_error"]["message"]


def test_metadata_invalidation_only_clears_cache_without_enumerating_or_capturing(monkeypatch):
    monkeypatch.setattr(devices, "_cached_at", time.monotonic())
    monkeypatch.setattr(devices, "_cached_devices", native_devices())
    inventory = Mock(side_effect=AssertionError("Invalidation must not enumerate"))
    capture = Mock(side_effect=AssertionError("Invalidation must not open"))
    monkeypatch.setattr(devices, "_directshow_devices", inventory)
    monkeypatch.setattr(cameras.cv2, "VideoCapture", capture)
    devices.invalidate_camera_devices()
    assert devices._cached_at == float("-inf") and devices._cached_devices == []
    inventory.assert_not_called()
    capture.assert_not_called()


def test_lkg_mode_survives_reindex_only_for_the_same_verified_device(environment):
    cache = CameraModeCache()
    mode = dict(backend="dshow", width=1280, height=720, fps=30, fourcc="MJPG")
    cache.save(cache.key(0, 1920, 1080, "auto", 30, None, "a"), mode)
    assert cache.get(cache.key(1, 1920, 1080, "auto", 30, None, "a")) == mode
    assert cache.get(cache.key(1, 1920, 1080, "auto", 30, None, "b")) is None
    assert cache.get(cache.key(1, 1920, 1080, "auto", 15, None, "a")) is None
    assert cache.get(cache.key(1, 1920, 1080, "msmf", 30, None, "a")) is None
    assert cache.get(cache.key(1, 640, 480, "auto", 30, None, "a")) is None
    assert cache.get(cache.key(1, 1920, 1080, "auto", 30, None, "")) is None


def test_disconnect_manual_retry_refreshes_reordered_devices_inside_sixty_seconds(monkeypatch, environment):
    import numpy as np
    original = native_devices()
    reordered = [dict(original[0], index=1, backend_indices={"dshow": 1, "msmf": 0}),
                 dict(original[1], index=0, backend_indices={"dshow": 0, "msmf": 1})]
    monkeypatch.setattr(devices, "enumerate_camera_devices", real_enumeration)
    monkeypatch.setattr(devices, "_cached_at", time.monotonic())
    monkeypatch.setattr(devices, "_cached_devices", original)
    enumeration_threads = []
    def inventory():
        enumeration_threads.append(threading.current_thread().name)
        return reordered
    monkeypatch.setattr(devices, "_directshow_devices", inventory)
    cache = CameraModeCache()
    saved = dict(backend="dshow", width=1280, height=720, fps=30, fourcc="MJPG")
    cache.save(cache.key(0, 1920, 1080, "auto", 30, None, "a"), saved,
               selected_device=original[0], request_key=cache.key(0, 1920, 1080, "auto", 30, None, ""))
    opened, live = [], []
    disconnect = threading.Event()
    class NativeCapture:
        def __init__(self, **kwargs):
            assert not live, "Reconnection must finish the previous owner"
            opened.append(kwargs)
            live.append(self)
            self.info = {"applied": {"frame_width": 1280, "frame_height": 720, "fourcc": "MJPG"}}
        def read(self):
            time.sleep(.01)
            if len(opened) == 1 and disconnect.is_set():
                raise cameras.CameraError("USB reconnected in another order", code="disconnected")
            return True, np.zeros((40, 40, 3), dtype=np.uint8)
        def release(self):
            if self in live:
                live.remove(self)
    monkeypatch.setattr(modes, "_ProcessCapture", NativeCapture)
    worker = VisionWorker(defaults() | {"camera_retry_attempts": 1, "width": 1920, "height": 1080}, mode="preview")
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["captured_frames"] >= 3)
        assert [(row["index"], row["width"]) for row in opened] == [(0, 1280)]
        assert not enumeration_threads, "Normal start reused valid cached metadata"
        disconnect.set()
        wait_until(lambda: worker.metrics()["last_camera_error"] is not None and devices._cached_at == float("-inf"))
        assert len(opened) == 1 and not live and not enumeration_threads
        worker.request_camera_retry()  # Event only; native work remains on the reader.
        wait_until(lambda: len(opened) == 2 and worker.metrics()["camera_available"])
        assert [(row["index"], row["width"]) for row in opened] == [(0, 1280), (1, 1280)]
        assert worker.metrics()["selected_camera_device"]["device_id"] == "a"
        assert worker.metrics()["selected_camera_index"] == 1
        assert enumeration_threads == ["camera-reader"]
    finally:
        worker.request_stop()
        assert worker.wait(3000)
    assert not live


def test_stop_guard_skips_metadata_invalidation_and_any_reconnect(monkeypatch):
    from workplace_guard import worker as workers
    invalidation = Mock()
    monkeypatch.setattr(workers, "invalidate_camera_devices", invalidation)
    worker = None
    def factory(*args, **kwargs):
        worker.request_stop()
        raise cameras.CameraError("Stop while opening")
    worker = VisionWorker(defaults(), mode="preview", camera_factory=factory)
    worker.start()
    assert worker.wait(3000)
    invalidation.assert_not_called()
