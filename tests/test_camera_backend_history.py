from workplace_guard.camera_lifecycle import CameraModeCache, camera_shutdown_error


def test_history_is_per_device_and_survives_restart(tmp_path):
    path = tmp_path / "camera_mode.json"
    cache = CameraModeCache(path)
    cache.record_backend("device-a", "msmf", True)
    cache.record_backend("device-a", "dshow", True)
    cache.record_backend("device-a", "dshow", False)
    cache.record_backend("device-b", "dshow", True)
    assert CameraModeCache(path).backend_history("device-a") == {"msmf": 1, "dshow": 0}
    assert cache.backend_history("device-b") == {"dshow": 1}
    assert not cache.backend_history("")


def test_cancelled_io_is_reported_even_if_process_exited_normally():
    state = {"state": "CLOSED", "capture_process": {"pid": 123, "native_released": True,
             "exit_confirmed": True, "exit_code": 0, "io_cancel_requested": True}}
    assert "123" in camera_shutdown_error(state)
