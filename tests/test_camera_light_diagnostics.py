"""Read-only light/FPS telemetry: fake drivers only, no physical webcam."""
import importlib.util
import json
from pathlib import Path
import threading
from unittest.mock import Mock

import numpy as np
import pytest

import workplace_guard.camera as camera_module
from workplace_guard.camera import Camera, CameraError, _FreshFrames, _ProcessCapture
from workplace_guard.camera_session import CameraSession
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker

FRAME = np.zeros((24, 32, 3), dtype=np.uint8)


def lighting_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_camera_lighting.py"
    spec = importlib.util.spec_from_file_location("camera_lighting_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Driver:
    def __init__(self, at, *, reads=120, step=1/30):
        self.at, self.remaining, self.step = at, reads, step
        self.get_calls, self.read_threads, self.get_threads = [], [], []
        self.reading = False
        self.reader = None

    def read(self):
        self.reading = True
        self.read_threads.append(threading.get_ident())
        self.at[0] += self.step
        self.remaining -= 1
        if self.remaining <= 0:
            self.reader.stop.set()
        self.reading = False
        return True, FRAME

    def get(self, prop):
        assert not self.reading, "No concurrent get/read is allowed"
        self.get_calls.append((prop, self.at[0]))
        self.get_threads.append(threading.get_ident())
        return -4.0


def test_rolling_native_fps_uses_arrivals_not_reported_property_and_does_not_poll_by_default(monkeypatch):
    at = [0.]
    monkeypatch.setattr(camera_module.time, "monotonic", lambda: at[0])
    driver = Driver(at)
    reader = _FreshFrames(driver, FRAME)
    driver.reader = reader
    reader._run()
    _, stats = reader.latest(0)
    assert stats["native_fps_window"] == pytest.approx(30.)
    assert 1.9 <= stats["native_fps_window_seconds"] <= 2.001
    assert stats["device_frames"] == 121
    assert driver.get_calls == []
    assert stats["runtime_image_controls"] is None
    assert stats["runtime_diagnostics"]["enabled"] is False
    json.dumps(stats)  # No frames/arrays in telemetry.


def test_control_polling_is_opt_in_limited_and_in_same_reader_thread(monkeypatch):
    at = [0.]
    monkeypatch.setattr(camera_module.time, "monotonic", lambda: at[0])
    driver = Driver(at, reads=10, step=.5)
    reader = _FreshFrames(driver, FRAME)
    driver.reader = reader
    reader.enable_diagnostics(True, 2.)
    reader.thread.start()
    reader.thread.join(1.)
    assert not reader.thread.is_alive()
    assert reader.error is None
    # Three snapshots: .5, 2.5 and 4.5; five controls per snapshot.
    assert len(driver.get_calls) == 15
    assert {stamp for _, stamp in driver.get_calls} == {.5, 2.5, 4.5}
    assert len(set(driver.read_threads + driver.get_threads)) == 1
    assert driver.read_threads[0] != threading.get_ident()
    controls = reader.latest(0)[1]["runtime_image_controls"]
    assert controls["read_only"] is True
    assert controls["image_controls"]["exposure"] == -4.
    assert set(controls["image_controls"]) == {"exposure", "auto_exposure", "gain", "focus", "autofocus"}


def test_rolling_native_fps_tracks_light_related_rate_change_not_lifetime_average(monkeypatch):
    at = [0.]
    monkeypatch.setattr(camera_module.time, "monotonic", lambda: at[0])
    driver = Driver(at)
    read = driver.read
    def variable_rate():
        driver.step = 1/15 if driver.remaining > 80 else 1/30
        return read()
    driver.read = variable_rate
    reader = _FreshFrames(driver, FRAME)
    driver.reader = reader
    reader._run()
    _, stats = reader.latest(0)
    assert stats["native_fps_window"] == pytest.approx(30.)
    assert (stats["device_frames"]-1)/stats["device_span"] == pytest.approx(22.5)


def test_property_errors_do_not_end_capture_or_invent_auto_exposure_status():
    driver = Mock()
    driver.get.side_effect = [float("nan"), -1, OSError("unsupported"), 0, float("inf")]
    result = camera_module._runtime_image_controls(driver)
    assert result["image_controls"] == {"exposure": None, "auto_exposure": -1., "gain": None,
                                          "focus": 0., "autofocus": None}
    assert result["unavailable_properties"]["gain"] == "OSError"
    driver.set.assert_not_called()
    driver.read.assert_not_called()


def test_slow_property_query_suspends_repeated_diagnostics_but_not_reader(monkeypatch):
    reader = _FreshFrames(Mock(), FRAME)
    snapshot = {"image_controls": {}, "query_latency_ms": 200., "read_only": True}
    query = Mock(return_value=snapshot)
    monkeypatch.setattr(camera_module, "_runtime_image_controls", query)
    reader.enable_diagnostics(True)
    reader._poll_controls(10.)
    reader._poll_controls(20.)
    assert query.call_count == 1
    assert reader._stats()["runtime_diagnostics"]["suspended_reason"] == "slow_driver_property_query"
    assert not reader.stop.is_set()


@pytest.mark.parametrize("enabled,interval", [(1, 3.), (True, 0), (True, 1.9), (True, 5.1), (True, float("nan"))])
def test_invalid_polling_requests_are_rejected_without_native_calls(enabled, interval):
    capture = object.__new__(_ProcessCapture)
    capture._closed, capture._connection = False, Mock()
    with pytest.raises(ValueError):
        capture.enable_diagnostics(enabled, interval)
    capture._connection.send.assert_not_called()


def test_opt_in_uses_existing_ipc_without_reading_or_opening_another_capture():
    capture = object.__new__(_ProcessCapture)
    capture._closed, capture._connection = False, Mock()
    assert capture.enable_diagnostics(True, 3.)
    capture._connection.send.assert_called_once_with(("diagnostics", True, 3.))
    capture._closed = True
    with pytest.raises(CameraError):
        capture.enable_diagnostics(True)


def test_real_capture_worker_accepts_diagnostic_command_without_reopening(monkeypatch):
    driver = Mock()
    driver.isOpened.return_value = True
    driver.read.return_value = True, FRAME
    driver.get.return_value = 0.
    driver.getBackendName.return_value = "DSHOW"
    factory = Mock(return_value=driver)
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", factory)
    monkeypatch.setattr(camera_module, "configure_capture", lambda *a, **k: {})
    reader = Mock()
    reader.latest.return_value = FRAME, {"device_frames": 2}
    reader.drain_events.return_value = []
    monkeypatch.setattr(camera_module, "_FreshFrames", lambda *a: reader)
    connection = Mock()
    connection.recv.side_effect = [("diagnostics", True, 3.), "read", "stop"]
    camera_module._capture_worker(connection, 0, camera_module.cv2.CAP_DSHOW, 32, 24)
    factory.assert_called_once()
    driver.release.assert_called_once()
    reader.enable_diagnostics.assert_called_once_with(True, 3.)
    assert any(call.args[0][0] == "capture_stats" for call in connection.send.call_args_list)


def test_injected_capture_does_not_gain_native_get_queries():
    capture = Mock()
    capture.isOpened.return_value = True
    with Camera(capture=capture) as camera:
        assert camera.enable_diagnostics() is False
    capture.get.assert_not_called()


def test_session_forwards_opt_in_to_same_underlying_camera():
    class Capture:
        def __init__(self, **kwargs):
            self.calls, self.closed = [], False
        def __enter__(self):
            return self
        def enable_diagnostics(self, enabled, interval):
            self.calls.append((enabled, interval))
            return True
        def release(self):
            self.closed = True
        def __exit__(self, *args):
            self.release()
    factory = Mock(side_effect=Capture)
    session = CameraSession()
    with session.camera(factory=factory, index=0) as consumer:
        assert consumer.enable_diagnostics(True)
        assert consumer._camera.calls == [(True, 3.)]
    assert factory.call_count == 1


def test_worker_metrics_include_native_window_and_cached_controls_without_driver_queries():
    worker = VisionWorker(defaults(), mode="preview")
    worker._camera_info = {"native_fps_window": 29.8, "native_fps_window_seconds": 1.95,
        "runtime_image_controls": {"image_controls": {"exposure": -6}},
        "runtime_diagnostics": {"enabled": True}}
    metrics = worker.metrics()
    assert metrics["native_camera_fps_window"] == 29.8
    assert metrics["camera_image_controls"]["image_controls"]["exposure"] == -6


class LightingCapture:
    def __init__(self, at, calls, **kwargs):
        calls.append(self)
        self.kwargs, self.at, self.count, self.releases = kwargs, at, 1, 0
    @property
    def info(self):
        return {"device_frames": self.count, "captured_at": self.at[0], "native_fps_window": 30.,
                "native_fps_window_seconds": 2., "runtime_image_controls": None,
                "applied": {"width": 32, "height": 24, "fps": 30., "fourcc": "MJPG", "backend": "DSHOW"}}
    def enable_diagnostics(self, enabled, interval):
        assert enabled is True and interval == 3.
    def read(self):
        self.at[0] += .25
        self.count += 1
        return FRAME
    def release(self):
        self.releases += 1


def test_lighting_ab_a_uses_one_fixed_capture_and_honest_labels_without_images():
    tool = lighting_module()
    at, cameras = [0.], []
    report = tool.run_check(camera_factory=lambda **kwargs: LightingCapture(at, cameras, **kwargs),
        clock=lambda: at[0], width=32, height=24, phase_seconds=5., settle_seconds=1., preview=False)
    assert report["passed"]
    assert report["operator_reports_light_changes"] is False
    assert report["lighting_lux_measured"] is False
    assert [p["phase"] for p in report["phases"]] == ["A_dim", "B_bright", "A_dim_repeat"]
    assert len(cameras) == 1 and cameras[0].releases == 1
    assert cameras[0].kwargs["auto_mode"] is False
    assert cameras[0].kwargs["backend"] == "dshow"
    assert len(report["samples"]) <= 3*5+3
    assert not any(isinstance(value, np.ndarray) for row in report["samples"] for value in row.values())
    json.dumps(report)


def test_driver_applied_different_resolution_is_not_claimed_a_comparable_success():
    tool = lighting_module()
    at, cameras = [0.], []
    report = tool.run_check(camera_factory=lambda **kwargs: LightingCapture(at, cameras, **kwargs),
        clock=lambda: at[0], width=1920, height=1080, phase_seconds=5., settle_seconds=1., preview=False)
    assert not report["passed"] and report["requested_mode_applied"] is False
    assert len(cameras) == 1 and cameras[0].releases == 1


def test_user_cancellation_still_closes_single_camera():
    tool = lighting_module()
    at, cameras = [0.], []
    report = tool.run_check(camera_factory=lambda **kwargs: LightingCapture(at, cameras, **kwargs),
        clock=lambda: at[0], phase_seconds=5., settle_seconds=1., show=lambda *args: False)
    assert not report["passed"] and report["interrupted"]
    assert len(cameras) == 1 and cameras[0].releases == 1


@pytest.mark.parametrize("kwargs", [{"backend": "auto"}, {"phase_seconds": 61},
                                     {"phase_seconds": float("nan")}, {"settle_seconds": 19.5}])
def test_unbounded_or_negotiated_light_experiment_rejected_before_open(kwargs):
    tool = lighting_module()
    factory = Mock()
    with pytest.raises(ValueError):
        tool.run_check(camera_factory=factory, **kwargs)
    factory.assert_not_called()
