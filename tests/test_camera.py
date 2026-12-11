from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard.camera import Camera, CameraError


def test_camera_reads_frame_and_releases_capture_once() -> None:
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    capture = Mock()
    capture.isOpened.return_value = True
    capture.read.return_value = (True, frame)

    with Camera(capture=capture) as camera:
        assert camera.read() is frame

    camera.release()
    capture.release.assert_called_once()


def test_camera_releases_capture_when_open_fails() -> None:
    capture = Mock()
    capture.isOpened.return_value = False

    with pytest.raises(CameraError, match="Не удалось открыть камеру"):
        Camera(index=3, capture=capture)

    capture.release.assert_called_once()


def test_camera_releases_capture_when_configuration_raises() -> None:
    capture = Mock()
    capture.isOpened.return_value = True
    capture.set.side_effect = cv2.error("configuration failed")

    with pytest.raises((CameraError, cv2.error)):
        Camera(width=640, capture=capture)

    capture.release.assert_called_once()


@pytest.mark.parametrize(
    "read_result",
    [(False, None), (True, None), (True, np.empty((0, 8, 3), dtype=np.uint8))],
)
def test_camera_releases_capture_after_invalid_frame(read_result: tuple) -> None:
    capture = Mock()
    capture.isOpened.return_value = True
    capture.read.return_value = read_result

    with pytest.raises(CameraError, match="Не удалось получить кадр"):
        with Camera(capture=capture) as camera:
            camera.read()

    capture.release.assert_called_once()


@pytest.mark.parametrize("options", [{"index": -1}, {"width": 0}, {"height": -1}])
def test_camera_rejects_invalid_options(options: dict) -> None:
    with pytest.raises(ValueError):
        Camera(capture=Mock(), **options)
