"""Preparation pays cold inference once without authorizing synthetic frames."""
from unittest.mock import Mock
import cv2
import numpy as np
import pytest

from workplace_guard import camera as cameras
from workplace_guard.detection import DetectorError
from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.settings import defaults
from workplace_guard.yolo_detector import YOLOPersonDetector


def test_dshow_requests_fps_before_compression_and_checks_it_after_dimensions():
    class Driver:
        def __init__(self):
            self.values, self.calls = {}, []
        def get(self, prop):
            return self.values.get(prop, 0)
        def set(self, prop, value):
            self.calls.append((prop, value))
            self.values[prop] = value
            return True
    driver = Driver()
    result = cameras.configure_capture(driver, 1920, 1080, 30, "MJPG", fps_first=True)
    props = [prop for prop, _ in driver.calls]
    assert props[0] == cv2.CAP_PROP_FPS
    assert props.index(cv2.CAP_PROP_FOURCC) < props.index(cv2.CAP_PROP_FRAME_WIDTH)
    assert props.count(cv2.CAP_PROP_FPS) == 1
    assert "fps" in result["unchanged"]
    assert result["configuration_strategy"] == "fps_before_compression"


def test_dshow_retries_fps_if_changing_resolution_reset_it():
    class Driver:
        values, calls = {}, []
        def get(self, prop):
            return self.values.get(prop, 0)
        def set(self, prop, value):
            self.calls.append(prop)
            self.values[prop] = value
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                self.values[cv2.CAP_PROP_FPS] = 15
            return True
    driver = Driver()
    result = cameras.configure_capture(driver, 1920, 1080, 30, "MJPG", fps_first=True)
    assert driver.calls.count(cv2.CAP_PROP_FPS) == 2
    assert driver.values[cv2.CAP_PROP_FPS] == 30
    assert result["accepted"]["fps"]


def test_dshow_optional_initial_fps_failure_does_not_drop_working_camera():
    class Driver:
        def get(self, prop):
            return 0
        def set(self, prop, value):
            if prop == cv2.CAP_PROP_FPS:
                raise cv2.error("unsupported")
            return True
    result = cameras.configure_capture(Driver(), 1280, 720, 30, "MJPG", fps_first=True)
    assert not result["accepted"]["fps_initial"] and not result["accepted"]["fps"]


def test_yolo_preparation_is_cached_and_failed_warmup_does_not_mark_ready(monkeypatch):
    monkeypatch.setattr("workplace_guard.yolo_detector._load_model", Mock(return_value=Mock(task="detect", names={0: "person"})))
    detector = YOLOPersonDetector()
    detector.detect = Mock(side_effect=DetectorError("not ready"))
    with pytest.raises(DetectorError):
        detector.warmup()
    assert not detector._warmed
    detector.detect = Mock(return_value=[])
    detector.warmup()
    detector.warmup()
    detector.detect.assert_called_once()
    assert detector._warmed
    frame = detector.detect.call_args.args[0]
    assert frame.shape == (360, 640, 3) and frame.dtype == np.uint8


def test_pipeline_preparation_cannot_create_track_identity_vote_or_event(tmp_path, monkeypatch):
    monkeypatch.setattr("workplace_guard.yolo_detector._load_model", Mock(return_value=Mock(task="detect", names={0: "person"})))
    detector = YOLOPersonDetector()
    detector.detect = Mock(return_value=[])
    tracker, identity = Mock(), Mock()
    store = EventStore(tmp_path / "events.sqlite3")
    pipeline = MonitoringPipeline(defaults(), detector=detector, tracker=tracker, identity=identity,
        events=store, snapshots=SnapshotStore(tmp_path / "snapshots"))
    pipeline.prepare_analysis()
    pipeline.prepare_analysis()
    detector.detect.assert_called_once()
    tracker.update.assert_not_called()
    identity.update.assert_not_called()
    assert pipeline.startup_metrics["yolo_predictor_reused"] is True
    assert not store.query()
    pipeline.close()


def test_camera_continues_during_real_pipeline_preparation(tmp_path, monkeypatch):
    import threading
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=Mock(), get_num_threads=lambda: 2))
    from workplace_guard.worker import VisionWorker
    import time
    class FakeCamera:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self):
            time.sleep(.01)
            return np.zeros((40, 40, 3), dtype=np.uint8)
    def wait_until(predicate):
        deadline = time.monotonic() + 3
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(.005)
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    preparing, release = threading.Event(), threading.Event()
    monkeypatch.setattr("workplace_guard.yolo_detector._load_model", Mock(return_value=Mock(task="detect", names={0: "person"})))
    detector = YOLOPersonDetector()
    detector.detect = Mock(return_value=[])
    def warmup():
        preparing.set()
        release.wait(3)
    detector.warmup = warmup
    def factory(settings):
        identity, tracker = Mock(), Mock()
        identity.update.return_value = []
        tracker.update.return_value = []
        return MonitoringPipeline(settings, detector=detector, tracker=tracker, identity=identity,
            events=EventStore(tmp_path / "events.sqlite3"), snapshots=SnapshotStore(tmp_path / "snapshots"))
    worker = VisionWorker(defaults() | {"adaptive_performance": False}, camera_factory=FakeCamera, pipeline_factory=factory)
    worker.start()
    try:
        assert preparing.wait(3)
        before = worker.metrics()["captured_frames"]
        wait_until(lambda: worker.metrics()["captured_frames"] >= before + 5)
        assert worker.metrics()["processed_frames"] == 0
        assert worker.take_frame() is not None
        release.set()
        wait_until(lambda: worker.metrics()["processed_frames"] >= 1)
    finally:
        release.set()
        worker.request_stop()
        assert worker.wait(5000)
