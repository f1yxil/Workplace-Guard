"""Regression checks for backend selection without touching a real camera."""

from unittest.mock import Mock

import numpy as np
import pytest

import workplace_guard.camera as camera_module
from workplace_guard.camera import Camera, CameraError


@pytest.mark.parametrize(
    "platform, expected",
    [("win32", ("dshow", "msmf")), ("linux", ("auto",)), ("darwin", ("avfoundation",))],
)
def test_auto_selects_only_the_platform_native_backends(
    monkeypatch: pytest.MonkeyPatch, platform: str, expected: tuple[str, ...]
) -> None:
    monkeypatch.setattr(camera_module.sys, "platform", platform)
    assert camera_module.get_camera_backends() == expected


@pytest.mark.parametrize("backend", ["dshow", "msmf"])
def test_explicit_windows_backend_does_not_enable_fallback(
    monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    monkeypatch.setattr(camera_module.sys, "platform", "win32")
    assert camera_module.get_camera_backends(backend) == (backend,)


@pytest.mark.parametrize(
    "reason",
    [
        "DSHOW: устройство не открылось",
        "DSHOW: не удалось получить первый кадр",
        "DSHOW: истёк таймаут открытия",
    ],
)
def test_camera_falls_back_to_msmf_when_dshow_cannot_supply_first_frame(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, reason: str
) -> None:
    caplog.set_level("INFO")
    monkeypatch.setattr(camera_module.sys, "platform", "win32")
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    capture = Mock()
    capture.read.return_value = (True, frame)
    factory = Mock(side_effect=[CameraError(reason), capture])
    monkeypatch.setattr(camera_module, "_ProcessCapture", factory)

    with Camera(index=2, width=640, height=480, open_timeout=4, read_timeout=2) as camera:
        assert camera.backend == "msmf"
        assert camera.read() is frame

    assert [call.kwargs["backend"] for call in factory.call_args_list] == ["dshow", "msmf"]
    assert all(call.kwargs["index"] == 2 for call in factory.call_args_list)
    assert all(call.kwargs["open_timeout"] == 4 for call in factory.call_args_list)
    assert all(call.kwargs["read_timeout"] == 2 for call in factory.call_args_list)
    capture.release.assert_called_once()
    assert "dshow" in caplog.text.lower() and "msmf" in caplog.text.lower()


def test_camera_reports_every_failed_backend_for_the_requested_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(camera_module.sys, "platform", "win32")
    factory = Mock(side_effect=[CameraError("dshow failure"), CameraError("msmf timeout")])
    monkeypatch.setattr(camera_module, "_ProcessCapture", factory)

    with pytest.raises(CameraError) as error:
        Camera(index=3)

    details = str(error.value).lower()
    assert "3" in details and "dshow failure" in details and "msmf timeout" in details
    assert factory.call_count == 2


def test_explicit_backend_failure_does_not_try_another_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(camera_module.sys, "platform", "win32")
    factory = Mock(side_effect=CameraError("backend failed"))
    monkeypatch.setattr(camera_module, "_ProcessCapture", factory)

    with pytest.raises(CameraError):
        Camera(backend="dshow")

    assert factory.call_count == 1
    assert factory.call_args.kwargs["backend"] == "dshow"


@pytest.mark.parametrize("backend", ["dshow", "msmf"])
def test_macos_rejects_windows_backend_before_opening_any_capture(
    monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    monkeypatch.setattr(camera_module.sys, "platform", "darwin")
    factory = Mock()
    monkeypatch.setattr(camera_module, "_ProcessCapture", factory)
    with pytest.raises(ValueError, match="avfoundation"):
        Camera(backend=backend)
    factory.assert_not_called()


@pytest.mark.parametrize("backend", ["auto", "avfoundation"])
def test_macos_opens_avfoundation_once_without_windows_format_preferences(
    monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    monkeypatch.setattr(camera_module.sys, "platform", "darwin")
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    capture = Mock()
    capture.read.return_value = (True, frame)
    factory = Mock(return_value=capture)
    monkeypatch.setattr(camera_module, "_ProcessCapture", factory)
    with Camera(backend=backend, width=1920, height=1080) as camera:
        assert camera.backend == "avfoundation"
        assert camera.read() is frame
    factory.assert_called_once()
    assert factory.call_args.kwargs["backend"] == "avfoundation"
    assert factory.call_args.kwargs["fourcc"] is None
    capture.release.assert_called_once()


@pytest.mark.parametrize("backend", ["auto", "avfoundation"])
def test_macos_failure_never_falls_back_to_windows_backend(
    monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    monkeypatch.setattr(camera_module.sys, "platform", "darwin")
    factory = Mock(side_effect=CameraError("AVFoundation unavailable"))
    monkeypatch.setattr(camera_module, "_ProcessCapture", factory)
    with pytest.raises(CameraError, match="AVFoundation unavailable"):
        Camera(backend=backend)
    factory.assert_called_once()
    assert factory.call_args.kwargs["backend"] == "avfoundation"


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "missing"},
        {"open_timeout": 0},
        {"open_timeout": -1},
        {"open_timeout": float("nan")},
        {"read_timeout": 0},
        {"read_timeout": float("inf")},
    ],
)
def test_camera_rejects_invalid_timeout_and_backend_options(options: dict) -> None:
    with pytest.raises(ValueError):
        Camera(capture=Mock(), **options)
