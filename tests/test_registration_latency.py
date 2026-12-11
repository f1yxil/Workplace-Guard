"""A button click consumes the current camera mailbox, not a new read()."""
import threading
import time
from unittest.mock import Mock

import numpy as np

from workplace_guard.worker import VisionWorker
from workplace_guard.settings import defaults
from workplace_guard.identity import FaceIdentity, OwnerProfile
from workplace_guard.pipeline import MonitoringPipeline


def test_snapshot_uses_last_frame_even_when_no_new_frame_arrives():
    reading = threading.Event()
    unblock = threading.Event()
    opened = []
    image = np.full((80, 80, 3), 42, dtype=np.uint8)
    class Camera:
        def __init__(self, *args, **kwargs):
            opened.append(self)
            self.count = 0
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self):
            self.count += 1
            if self.count > 1:
                reading.set()
                unblock.wait(3)
            return image
    identity = Mock()
    identity.enrollment_sample.return_value = np.ones(128, dtype=np.float32)
    identity_factory = Mock(return_value=identity)
    forbidden = Mock(side_effect=AssertionError("No YOLO/tracking/security during enrollment"))
    worker = VisionWorker(defaults(), mode="enroll", camera_factory=Camera,
                          pipeline_factory=forbidden, identity_factory=identity_factory)
    worker.start()
    try:
        assert reading.wait(2)
        time.sleep(.05)  # first frame already consumed by the worker loop
        worker.request_sample()
        deadline = time.monotonic()+.5
        while worker.metrics()["processed_frames"] != 1 and time.monotonic() < deadline:
            time.sleep(.005)
        assert worker.metrics()["processed_frames"] == 1
        assert identity.enrollment_sample.call_args.args[0] is image
        assert len(opened) == 1 and opened[0].count == 2  # native second read still blocked
        assert worker.metrics()["sample_latency_ms"]["frame_pickup"] < 200
        identity_factory.assert_called_once()
        identity.validate_models.assert_called_once()
        forbidden.assert_not_called()
    finally:
        worker.request_stop()
        unblock.set()
        assert worker.wait(4000)


def test_identity_models_are_loaded_once_across_multiple_snapshots(monkeypatch, tmp_path):
    import workplace_guard.identity as module
    detector_path = tmp_path / "detector.onnx"
    recognizer_path = tmp_path / "recognizer.onnx"
    detector_path.write_bytes(b"test")
    recognizer_path.write_bytes(b"test")
    detector, recognizer = Mock(), Mock()
    recognizer.alignCrop.return_value = np.zeros((112, 112, 3), dtype=np.uint8)
    face = np.array([30, 30, 100, 100, 60, 60, 100, 60, 80, 85, 65, 110, 95, 110, .99], dtype=np.float32)
    detector.detect.return_value = (1, np.array([face]))
    recognizer.feature.return_value = np.ones((1, 128), dtype=np.float32)
    detector_create, recognizer_create = Mock(return_value=detector), Mock(return_value=recognizer)
    monkeypatch.setattr(module.cv2.FaceDetectorYN, "create", detector_create)
    monkeypatch.setattr(module.cv2.FaceRecognizerSF, "create", recognizer_create)
    engine = FaceIdentity(OwnerProfile(tmp_path / "owner"), face_model=detector_path, recognition_model=recognizer_path)
    frame = np.random.default_rng(19).integers(60, 190, (240, 320, 3), dtype=np.uint8)
    engine.validate_models()
    first_model_load = dict(engine.model_load_seconds)
    assert all(type(value) is float and value >= 0 for value in first_model_load.values())
    assert engine.models_reused is False
    for _ in range(4):
        engine.enrollment_sample(frame)
    detector_create.assert_called_once()
    recognizer_create.assert_called_once()
    assert detector.detect.call_count == recognizer.feature.call_count == 4
    assert len(engine.timings.samples["quality_checks"]) == 4  # no repeated full-frame quality pass
    assert engine.model_load_seconds == first_model_load


def test_monitor_restart_reuses_yolo_but_parameter_change_reloads(monkeypatch, tmp_path):
    import workplace_guard.pipeline as module
    path = tmp_path / "model.pt"
    path.write_bytes(b"model")
    monkeypatch.setattr(module, "resolve_model_path", lambda _: path)
    factory = Mock(side_effect=lambda *args: Mock())
    monkeypatch.setattr(module, "YOLOPersonDetector", factory)
    cache = {}
    values = defaults()
    def create():
        return MonitoringPipeline(values, model_cache=cache, tracker=Mock(), identity=Mock(), events=Mock(), snapshots=Mock())
    first, second = create(), create()
    assert first.detector is second.detector
    factory.assert_called_once()
    values["confidence"] += .05
    third = create()
    assert third.detector is not first.detector
    assert factory.call_count == 2


def test_identity_model_load_profile_distinguishes_cache_hit_from_zero_time(monkeypatch, tmp_path):
    import workplace_guard.identity as module
    detector_path, recognizer_path = tmp_path / "yunet.onnx", tmp_path / "sface.onnx"
    detector_path.write_bytes(b"detector")
    recognizer_path.write_bytes(b"recognizer")
    detector, recognizer = Mock(), Mock()
    detector.detect.return_value = (0, None)
    recognizer.feature.return_value = np.ones((1, 128), dtype=np.float32)
    detector_create, recognizer_create = Mock(return_value=detector), Mock(return_value=recognizer)
    monkeypatch.setattr(module.cv2.FaceDetectorYN, "create", detector_create)
    monkeypatch.setattr(module.cv2.FaceRecognizerSF, "create", recognizer_create)
    cache = {}
    first = FaceIdentity(OwnerProfile(tmp_path / "owner"), face_model=detector_path,
        recognition_model=recognizer_path, model_cache=cache)
    first.validate_models()
    loading = dict(first.model_load_seconds)
    first.warmup()
    assert first.model_load_seconds == loading
    assert all(type(value) is float and value >= 0 for value in loading.values())
    assert first.models_reused is False
    second = FaceIdentity(first.profile, face_model=detector_path,
        recognition_model=recognizer_path, model_cache=cache)
    second.warmup()
    assert second.models_reused is True
    assert second.model_load_seconds == {"yunet": None, "sface": None}
    assert second._detector is first._detector and second._recognizer is first._recognizer
    detector_create.assert_called_once()
    recognizer_create.assert_called_once()
