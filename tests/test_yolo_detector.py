"""Контракт YOLO без сети, загрузки весов и физической камеры."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import DetectorError
import workplace_guard.yolo_detector as yolo


def prediction(rows):
    data = np.asarray(rows, dtype=float).reshape(-1, 6)
    boxes = Mock()
    boxes.cpu.return_value.numpy.return_value = SimpleNamespace(
        xyxy=data[:, :4], conf=data[:, 4], cls=data[:, 5],
    )
    return [SimpleNamespace(boxes=boxes)]


@pytest.fixture
def fake_model(monkeypatch):
    model = Mock(task="detect", names={0: "person", 1: "bicycle"})
    model.predict.return_value = prediction([])
    loader = Mock(return_value=model)
    monkeypatch.setattr(yolo, "_load_model", loader)
    return model, loader


def test_yolo_loads_once_and_filters_person_in_original_frame_coordinates(fake_model):
    model, loader = fake_model
    model.predict.return_value = prediction([
        [-5.7, 4.2, 123.7, 170.2, 0.9, 0],  # Частично за границей исходного кадра.
        [10, 20, 50, 60, 0.99, 1],           # Другой класс не проходит.
        [10, 20, 50, 60, 0.2, 0],            # Низкий confidence не проходит.
        [15, 20, 55, 90, 0.3, 0],
        [70, 60, 50, 80, 0.8, 0],            # Нулевая/отрицательная ширина.
        [0, 0, float("nan"), 50, 0.8, 0],
    ])
    frame = np.zeros((160, 128, 3), dtype=np.uint8)
    original = frame.copy()
    detector = yolo.YOLOPersonDetector(confidence_threshold=0.3, imgsz=320)
    detections = detector.detect(frame)
    assert [item.box for item in detections] == [(0, 4, 124, 156), (15, 20, 40, 70)]
    assert [item.score for item in detections] == pytest.approx([0.9, 0.3])
    assert all(item.label == "person" for item in detections)
    detail = detector.last_diagnostics
    assert detail["stage"] == "ultralytics_post_nms_confidence_filtered"
    assert detail["returned_detections"] == 6
    assert detail["accepted_detections"] == 2
    assert [row["reason"] for row in detail["detections"]] == [
        "person_accepted", "other_class_or_confidence", "other_class_or_confidence",
        "person_accepted", "empty_box", "invalid_coordinates"]
    model.predict.assert_called_once_with(
        source=frame, classes=[0], conf=0.3, imgsz=320, device="cpu",
        verbose=False, save=False, save_txt=False, show=False,
    )
    np.testing.assert_array_equal(frame, original)
    detector.detect(frame)
    loader.assert_called_once_with(Path("models/yolo11n.pt"))


def test_custom_model_person_id_is_resolved_from_names(fake_model):
    model, _ = fake_model
    model.names = {0: "chair", 2: "person"}
    model.predict.return_value = prediction([[1, 2, 10, 20, 0.8, 2], [1, 2, 10, 20, 0.9, 0]])
    detector = yolo.YOLOPersonDetector()
    assert len(detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))) == 1
    assert model.predict.call_args.kwargs["classes"] == [2]


@pytest.mark.parametrize("results", [[], prediction([]), [SimpleNamespace(boxes=None)]])
def test_empty_prediction_returns_no_people(fake_model, results):
    model, _ = fake_model
    model.predict.return_value = results
    assert yolo.YOLOPersonDetector().detect(np.zeros((64, 64, 3), dtype=np.uint8)) == []


@pytest.mark.parametrize("options", [
    {"confidence_threshold": -0.1}, {"confidence_threshold": 1.1},
    {"confidence_threshold": float("nan")}, {"confidence_threshold": float("inf")},
    {"imgsz": 0}, {"imgsz": 333}, {"device": ""}, {"model_path": "model.yaml"},
])
def test_invalid_options_fail_before_loading_model(fake_model, options):
    _, loader = fake_model
    with pytest.raises(ValueError):
        yolo.YOLOPersonDetector(**options)
    loader.assert_not_called()


@pytest.mark.parametrize("task, names", [("classify", {0: "person"}), ("detect", {0: "car"})])
def test_incompatible_weights_report_a_clear_error(fake_model, task, names):
    model, _ = fake_model
    model.task, model.names = task, names
    with pytest.raises(DetectorError):
        yolo.YOLOPersonDetector()


@pytest.mark.parametrize("frame", [
    None, np.empty((0, 10, 3), dtype=np.uint8), np.zeros((32, 32), dtype=np.uint8),
    np.zeros((32, 32, 4), dtype=np.uint8), np.zeros((32, 32, 3), dtype=np.float32),
])
def test_invalid_frame_never_reaches_yolo(fake_model, frame):
    model, _ = fake_model
    detector = yolo.YOLOPersonDetector()
    with pytest.raises(ValueError):
        detector.detect(frame)
    model.predict.assert_not_called()


def test_prediction_failure_is_reported_as_detector_error(fake_model):
    model, _ = fake_model
    model.predict.side_effect = RuntimeError("device failed")
    with pytest.raises(DetectorError, match="device failed"):
        yolo.YOLOPersonDetector().detect(np.zeros((32, 32, 3), dtype=np.uint8))


def test_missing_ultralytics_explains_installation_and_hog(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    with pytest.raises(DetectorError, match="requirements.txt.*--detector hog"):
        yolo._load_model(Path("models/yolo11n.pt"))


def test_failed_weight_download_is_reported(monkeypatch):
    module = SimpleNamespace(YOLO=Mock(side_effect=OSError("offline")), settings=Mock())
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    with pytest.raises(DetectorError, match="offline"):
        yolo._load_model(Path("models/yolo11n.pt"))


def test_settings_directory_exists_before_ultralytics_is_loaded(monkeypatch, tmp_path):
    config_dir = tmp_path / "nested" / "settings"
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(config_dir))
    def load_model(path):
        assert config_dir.is_dir()
        return "loaded model"
    module = SimpleNamespace(YOLO=load_model, settings=Mock())
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    assert yolo._load_model(Path("models/yolo11n.pt")) == "loaded model"
    module.settings.update.assert_called_once_with({"sync": False})


def test_importing_camera_and_cli_does_not_import_torch_or_ultralytics():
    completed = subprocess.run(
        [sys.executable, "-c", "import sys, main, workplace_guard.camera; "
         "assert 'torch' not in sys.modules; assert 'ultralytics' not in sys.modules"],
        cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True, timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
