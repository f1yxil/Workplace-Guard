"""Проверка keypoints: крупный план, вырожденные позы и соседний человек."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection, DetectorError
from workplace_guard.pose_validator import PoseValidator
import workplace_guard.yolo_detector as yolo


FRAME = np.zeros((240, 320, 3), dtype=np.uint8)
DETECTION = Detection((0, 0, 200, 200), 0.47)


def prediction(points_by_index, box=(0, 0, 200, 200), offset=(0, 0), confidence=0.8):
    points = np.zeros((1, 17, 2), dtype=float)
    scores = np.zeros((1, 17), dtype=float)
    for index, point in points_by_index.items():
        points[0, index] = np.asarray(point) - offset
        scores[0, index] = confidence
    boxes = Mock()
    boxes.cpu.return_value.numpy.return_value = SimpleNamespace(
        xyxy=np.asarray([box], dtype=float) - (*offset, *offset), cls=np.asarray([0]),
    )
    keypoints = Mock()
    keypoints.cpu.return_value.numpy.return_value = SimpleNamespace(xy=points, conf=scores)
    return [SimpleNamespace(boxes=boxes, keypoints=keypoints)]


@pytest.fixture
def fake_model(monkeypatch):
    model = Mock(task="pose")
    model.predict.return_value = []
    loader = Mock(return_value=model)
    monkeypatch.setattr(yolo, "_load_model", loader)
    return model, loader


def test_pose_loads_only_on_first_validation_and_uses_small_cpu_crop(fake_model):
    model, loader = fake_model
    validator = PoseValidator()
    loader.assert_not_called()
    model.predict.return_value = prediction({0: (90, 60), 1: (75, 45), 2: (105, 45)})
    assert validator.validate(FRAME, DETECTION).accepted
    assert validator.validate(FRAME, DETECTION).accepted
    loader.assert_called_once()
    assert model.predict.call_args.kwargs["imgsz"] == 256
    assert model.predict.call_args.kwargs["device"] == "cpu"
    assert model.predict.call_args.kwargs["classes"] == [0]
    assert model.predict.call_args.kwargs["source"].shape == (210, 210, 3)
    assert not model.predict.call_args.kwargs["save"]


@pytest.mark.parametrize("points, expected", [
    ({0: (100, 55), 5: (50, 110), 6: (150, 110)}, "head and shoulders"),
    ({0: (100, 70), 1: (70, 45), 2: (130, 45)}, "face keypoints"),
    ({0: (100, 70), 1: (80, 55), 3: (50, 55)}, "face keypoints"),
    ({5: (50, 50), 6: (130, 50), 11: (65, 130), 7: (25, 100)}, "torso and limb"),
    ({5: (80, 45), 7: (50, 75), 9: (60, 120), 11: (100, 130)}, "arm and torso"),
])
def test_accepts_coherent_partial_human_without_legs(fake_model, points, expected):
    model, _ = fake_model
    model.predict.return_value = prediction(points)
    decision = PoseValidator().validate(FRAME, DETECTION)
    assert decision.accepted and expected in decision.reason


@pytest.mark.parametrize("points", [
    {}, {0: (100, 70)}, {0: (100, 70), 5: (50, 100)},
    {0: (100, 70), 1: (100, 70), 2: (100, 70)},
    {0: (90, 70), 1: (80, 70), 2: (100, 70)},
    {0: (100, 150), 5: (50, 50), 6: (150, 50)},
    {0: (float("nan"), 70), 1: (75, 45), 2: (105, 45)},
])
def test_rejects_missing_degenerate_or_incoherent_keypoints(fake_model, points):
    model, _ = fake_model
    model.predict.return_value = prediction(points)
    decision = PoseValidator().validate(FRAME, DETECTION)
    assert not decision.accepted
    assert decision.reason.isascii()


def test_low_confidence_keypoints_do_not_validate_a_chair(fake_model):
    model, _ = fake_model
    model.predict.return_value = prediction(
        {0: (100, 70), 1: (70, 45), 2: (130, 45)}, confidence=0.3,
    )
    assert not PoseValidator(keypoint_confidence=0.4).validate(FRAME, DETECTION).accepted


def test_neighbor_person_cannot_validate_chair_bbox(fake_model):
    model, _ = fake_model
    model.predict.return_value = prediction(
        {0: (140, 55), 5: (100, 110), 6: (180, 110)}, box=(85, 5, 195, 195),
    )
    chair = Detection((0, 0, 100, 200), 0.47)
    decision = PoseValidator().validate(FRAME, chair)
    assert not decision.accepted and "box mismatch" in decision.reason


def test_keypoints_in_padding_outside_original_box_do_not_validate_it(fake_model):
    model, _ = fake_model
    detection = Detection((20, 20, 100, 150), 0.47)
    model.predict.return_value = prediction(
        {0: (18, 50), 1: (16, 40), 2: (19, 40)},
        box=(20, 20, 120, 170), offset=(15, 12),
    )
    assert not PoseValidator().validate(FRAME, detection).accepted


def test_crop_coordinates_return_to_original_frame_and_frame_is_unchanged(fake_model):
    model, _ = fake_model
    detection = Detection((20, 20, 100, 150), 0.52)
    model.predict.return_value = prediction(
        {0: (70, 55), 5: (40, 100), 6: (100, 100)},
        box=(20, 20, 120, 170), offset=(15, 12),
    )
    original = FRAME.copy()
    assert PoseValidator().validate(FRAME, detection).accepted
    np.testing.assert_array_equal(FRAME, original)


@pytest.mark.parametrize("results", [[], [SimpleNamespace(boxes=None, keypoints=None)]])
def test_no_pose_is_a_rejection(fake_model, results):
    model, _ = fake_model
    model.predict.return_value = results
    assert not PoseValidator().validate(FRAME, DETECTION).accepted


def test_missing_keypoint_confidence_fails_closed(fake_model):
    model, _ = fake_model
    results = prediction({0: (100, 70), 1: (70, 45), 2: (130, 45)})
    results[0].keypoints.cpu.return_value.numpy.return_value.conf = None
    model.predict.return_value = results
    assert not PoseValidator().validate(FRAME, DETECTION).accepted


def test_wrong_task_raises_detector_error(fake_model):
    model, _ = fake_model
    model.task = "detect"
    validator = PoseValidator()
    with pytest.raises(DetectorError, match="pose-модель"):
        validator.validate(FRAME, DETECTION)
    assert validator._model is None
    model.predict.assert_not_called()


def test_model_failure_never_turns_into_positive_pose(fake_model):
    model, _ = fake_model
    model.predict.side_effect = RuntimeError("inference failed")
    with pytest.raises(DetectorError, match="inference failed"):
        PoseValidator().validate(FRAME, DETECTION)


@pytest.mark.parametrize("options", [
    {"imgsz": 0}, {"imgsz": 250}, {"keypoint_confidence": 0},
    {"keypoint_confidence": 1.1}, {"keypoint_confidence": float("nan")},
    {"device": ""}, {"model_path": "pose.yaml"},
])
def test_invalid_configuration_never_loads_model(fake_model, options):
    _, loader = fake_model
    with pytest.raises(ValueError):
        PoseValidator(**options)
    loader.assert_not_called()


@pytest.mark.parametrize("box", [(0, 0, 0, 20), (400, 20, 10, 10)])
def test_invalid_crop_does_not_load_pose(fake_model, box):
    _, loader = fake_model
    assert not PoseValidator().validate(FRAME, Detection(box, 0.5)).accepted
    loader.assert_not_called()
