from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection, HOGPersonDetector


@pytest.mark.parametrize("threshold", [-0.5, 0.5, 1.5])
def test_hog_detector_applies_svm_score_threshold(threshold: float) -> None:
    detector = HOGPersonDetector(score_threshold=threshold)
    detector._hog = Mock()
    detector._hog.detectMultiScale.return_value = (
        np.array([[1, 2, 30, 40], [5, 6, 70, 80], [7, 8, 40, 100]]),
        np.array([threshold - 0.1, threshold, threshold + 1]),
    )
    frame = np.zeros((160, 128, 3), dtype=np.uint8)
    original = frame.copy()

    assert detector.detect(frame) == [
        Detection((5, 6, 70, 80), threshold),
        Detection((7, 8, 40, 100), threshold + 1),
    ]
    detector._hog.detectMultiScale.assert_called_once_with(
        frame, hitThreshold=threshold, winStride=(8, 8), padding=(8, 8), scale=1.05
    )
    np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), float("-inf")])
def test_hog_detector_rejects_nonfinite_threshold(threshold: float) -> None:
    with pytest.raises(ValueError):
        HOGPersonDetector(score_threshold=threshold)


@pytest.mark.parametrize("shape", [(127, 64, 3), (128, 63, 3), (8, 8, 3)])
def test_hog_skips_frames_smaller_than_detection_window(shape: tuple) -> None:
    detector = HOGPersonDetector()
    detector._hog = Mock()

    assert detector.detect(np.zeros(shape, dtype=np.uint8)) == []
    detector._hog.detectMultiScale.assert_not_called()


@pytest.mark.parametrize(
    "frame",
    [
        None,
        np.empty((0, 128, 3), dtype=np.uint8),
        np.zeros((160, 128), dtype=np.uint8),
        np.zeros((160, 128, 4), dtype=np.uint8),
        np.zeros((160, 128, 3), dtype=np.float32),
    ],
    ids=["none", "empty", "grayscale", "bgra", "float"],
)
def test_hog_rejects_invalid_frame_before_native_call(frame: object) -> None:
    detector = HOGPersonDetector()
    detector._hog = Mock()

    with pytest.raises(ValueError):
        detector.detect(frame)

    detector._hog.detectMultiScale.assert_not_called()


def test_real_hog_handles_black_frame_without_modifying_it() -> None:
    frame = np.zeros((256, 128, 3), dtype=np.uint8)
    original = frame.copy()

    assert HOGPersonDetector().detect(frame) == []
    np.testing.assert_array_equal(frame, original)
