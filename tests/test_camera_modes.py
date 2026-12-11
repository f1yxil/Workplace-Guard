"""Driver negotiation and measured rate regressions, without real devices."""
import threading
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard import camera as cameras
from workplace_guard import camera_modes as modes


def test_dshow_reasserts_compression_after_driver_resets_it_for_resolution():
    class Driver:
        codec = 0
        calls = []
        def set(self, prop, value):
            self.calls.append((prop, value))
            if prop == cv2.CAP_PROP_FOURCC:
                self.codec = value
            elif prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS):
                self.codec = cv2.VideoWriter_fourcc(*"YUY2")
            return prop != cv2.CAP_PROP_BUFFERSIZE
        def get(self, prop):
            return self.codec
    driver = Driver()
    result = cameras.configure_capture(driver, 1920, 1080, 30, "MJPG")
    assert driver.calls[0] == (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    assert driver.calls[-1] == driver.calls[0]
    assert cameras.decode_fourcc(driver.codec) == "MJPG"
    assert (cv2.CAP_PROP_FPS, 30) in driver.calls
    assert (cv2.CAP_PROP_BUFFERSIZE, 1) in driver.calls
    assert result["accepted"]["buffer_size"] is False
    assert result["requested"]["fourcc_before_reapply"] == "YUY2"


@pytest.mark.parametrize("rate", [5, 15, 30])
def test_benchmark_measures_frames_not_reported_driver_fps(rate):
    clock = Mock(return_value=0.)
    class Capture:
        info = {"applied": {"fps": 30}}
        def read(self):
            clock.return_value += 1/rate
            return True, np.zeros((4, 4, 3), dtype=np.uint8)
    result = modes.measure_capture(Capture(), 2, clock=clock)
    assert result["measured_fps"] == pytest.approx(rate)


def test_mode_list_is_bounded_and_prefers_requested_resolution(monkeypatch):
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    values = modes.camera_modes()
    assert len(values) == 5
    assert [(v["backend"], v["width"]) for v in values[:3]] == [("dshow", 1920), ("msmf", 1920), ("dshow", 1280)]
    assert all(v["fourcc"] == "MJPG" for v in values if v["backend"] == "dshow" and v["width"] > 640)
    assert values[-1]["fourcc"] is None


@pytest.mark.parametrize("fail_dshow", [False, True])
def test_auto_uses_measured_720p30_instead_of_1080p5_and_closes_old_device(monkeypatch, fail_dshow):
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    opened, active = [], []
    class Capture:
        def __init__(self, **kwargs):
            assert not active, "a second camera opened before release"
            if fail_dshow and kwargs["backend"] == "dshow":
                raise cameras.CameraError("busy DSHOW")
            self.mode = kwargs
            self.info = {"applied": {"frame_width": kwargs["width"], "frame_height": kwargs["height"], "fps": 30}}
            opened.append(self)
            active.append(self)
        def release(self):
            active.remove(self)
    monkeypatch.setattr(modes, "_ProcessCapture", Capture)
    def measure(capture, **kwargs):
        fps = 5 if capture.mode["width"] == 1920 else 30
        return {"measured_fps": fps, "frames": fps*2, "max_gap_ms": 1000/fps}
    monkeypatch.setattr(modes, "measure_capture", measure)
    selected, backend, trials = modes.select_camera_mode(index=0, width=1920, height=1080,
        backend="auto", fps=30, open_timeout=5, read_timeout=3)
    assert selected.mode["width"] == 1280
    assert backend == ("msmf" if fail_dshow else "dshow")
    assert active == [selected]
    assert selected.info["selection"]["measured_fps"] == 30
    selected.release()
    assert not active


def test_failed_native_shutdown_never_opens_next_backend(monkeypatch):
    factory = Mock(side_effect=cameras._CameraShutdownError("still alive"))
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    with pytest.raises(cameras._CameraShutdownError):
        modes.select_camera_mode(index=0, width=1920, height=1080, backend="auto",
                                 fps=30, open_timeout=5, read_timeout=3)
    factory.assert_called_once()


def test_native_reader_keeps_capturing_without_pipe_consumer():
    class Driver:
        count = 0
        def read(self):
            time.sleep(.005)
            self.count += 1
            return True, np.full((4, 4, 3), self.count, dtype=np.uint8)
    driver = Driver()
    frames = cameras._FreshFrames(driver, np.zeros((4, 4, 3), dtype=np.uint8))
    frames.thread.start()
    try:
        with frames.condition:
            assert frames.condition.wait_for(lambda: frames.sequence >= 15, timeout=2)
        image, stats = frames.latest(1)
        assert int(image[0, 0, 0]) >= 14
        assert stats["device_frames"] >= 15
        assert not hasattr(frames, "queue")
    finally:
        frames.stop.set()
        frames.thread.join(timeout=1)
        assert not frames.thread.is_alive()


def test_benchmark_writes_failure_report_when_release_cannot_stop_driver(monkeypatch, tmp_path):
    import json
    capture = Mock(info={"applied": {}})
    capture.release.side_effect = cameras._CameraShutdownError("driver still alive")
    factory = Mock(return_value=capture)
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    monkeypatch.setattr(modes, "measure_capture", lambda *args: {"frames": 30, "measured_fps": 30})
    output = tmp_path / "camera.json"
    assert modes.benchmark_capture(report_path=output) == 1
    factory.assert_called_once()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert not report["passed"]
    assert report["trials"][0]["error"] == "driver still alive"


def test_successful_trial_does_not_hide_later_shutdown_failure(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr(modes.CAMERA_MANAGER, "snapshot", lambda index: {
        "state":"CLOSED", "capture_process":{"pid":122,"exit_confirmed":True,
        "exit_code":0,"native_released":True,"forced":False}})
    first = Mock(info={"applied": {"frame_width": 1920, "frame_height": 1080}})
    second = Mock(info={"applied": {}})
    second.release.side_effect = cameras._CameraShutdownError("driver still alive")
    factory = Mock(side_effect=[first, second])
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    monkeypatch.setattr(modes, "_ProcessCapture", factory)
    monkeypatch.setattr(modes, "measure_capture", lambda *args: {"frames": 30, "measured_fps": 30, "max_gap_ms": 34})
    cache = Mock()
    monkeypatch.setattr(modes, "CameraModeCache", lambda: cache)
    output = tmp_path / "camera.json"
    assert modes.benchmark_capture(report_path=output) == 1
    assert factory.call_count == 2
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["shutdown_failed"] and not result["passed"]
    cache.save.assert_not_called()


def test_unexpected_measurement_failure_releases_open_capture(monkeypatch):
    capture = Mock()
    monkeypatch.setattr(modes, "_ProcessCapture", Mock(return_value=capture))
    monkeypatch.setattr(modes, "measure_capture", Mock(side_effect=ValueError("bad telemetry")))
    with pytest.raises(ValueError, match="bad telemetry"):
        modes.select_camera_mode(index=0, width=1920, height=1080, backend="auto",
                                 fps=30, open_timeout=5, read_timeout=3)
    capture.release.assert_called_once()
