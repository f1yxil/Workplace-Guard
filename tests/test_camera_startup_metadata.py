"""Startup I/O regression tests; no physical camera or native driver is used."""
import signal
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard import camera as cameras
from workplace_guard.camera_lifecycle import CameraManager


FRAME = np.zeros((12, 16, 3), dtype=np.uint8)
CONTROLS = {cv2.CAP_PROP_EXPOSURE, cv2.CAP_PROP_AUTO_EXPOSURE,
            cv2.CAP_PROP_GAIN, cv2.CAP_PROP_FOCUS, cv2.CAP_PROP_AUTOFOCUS}


class Driver:
    def __init__(self):
        self.values = {cv2.CAP_PROP_FRAME_WIDTH: 16., cv2.CAP_PROP_FRAME_HEIGHT: 12.,
                       cv2.CAP_PROP_FPS: 30., cv2.CAP_PROP_BUFFERSIZE: 1.,
                       cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*"MJPG")}
        self.queried = []
        self.release = Mock()

    def get(self, prop):
        self.queried.append(prop)
        if prop in CONTROLS:
            # A blocked exposure/focus query used to run before ready. Fail
            # deterministically rather than sleeping or hanging this test.
            raise AssertionError("Optional controls must not gate first preview")
        return self.values[prop]

    def set(self, prop, value):
        self.values[prop] = value
        return True

    def getBackendName(self):
        return "DSHOW"

    def isOpened(self):
        return True

    def read(self):
        return True, FRAME


def run_worker(monkeypatch, driver):
    factory = Mock(return_value=driver)
    monkeypatch.setattr(cameras.cv2, "VideoCapture", factory)
    # Streaming behavior has separate concurrent tests. Keep this test focused
    # on exactly which synchronous calls gate the first ready message.
    reader = Mock()
    monkeypatch.setattr(cameras, "_FreshFrames", Mock(return_value=reader))
    messages = []
    connection = Mock()
    connection.send.side_effect = messages.append
    connection.recv.return_value = "stop"
    previous = signal.getsignal(signal.SIGINT)
    try:
        cameras._capture_worker(connection, 0, cv2.CAP_DSHOW, 16, 12, 30, "MJPG", 1.)
    finally:
        signal.signal(signal.SIGINT, previous)
    return factory, messages


def test_optional_controls_never_gate_first_preview_but_actual_mode_is_preserved(monkeypatch):
    driver = Driver()
    factory, messages = run_worker(monkeypatch, driver)
    factory.assert_called_once_with(0, cv2.CAP_DSHOW)
    assert not any(prop in CONTROLS for prop in driver.queried)
    mode = next(payload for kind, payload in messages if kind == "mode")
    assert mode["applied"] == {
        "width": 16., "height": 12., "fps": 30., "fourcc": "MJPG",
        "frame_width": 16, "frame_height": 12, "image_controls": None,
        "image_controls_deferred": True, "backend": "DSHOW", "unavailable_properties": {},
    }
    assert any(kind == "ready" and payload is FRAME for kind, payload in messages)
    assert not any(kind == "error" for kind, payload in messages)
    driver.release.assert_called_once()


def test_first_read_latency_does_not_include_actual_mode_metadata(monkeypatch):
    driver = Driver()
    clock = [0.]
    monkeypatch.setattr(cameras.time, "monotonic", lambda: clock[0])
    original_read, original_get = driver.read, driver.get
    after_first_read = [False]

    def read():
        clock[0] += .2
        after_first_read[0] = True
        return original_read()

    def get(prop):
        if after_first_read[0]:
            clock[0] += .1  # Delayed required mode metadata, not frame I/O.
        return original_get(prop)

    driver.read, driver.get = read, get
    _, messages = run_worker(monkeypatch, driver)
    timings = next(payload["timings"] for kind, payload in messages if kind == "mode")
    assert timings["first_read_seconds"] == pytest.approx(.2)
    assert timings["native_first_frame_seconds"] == pytest.approx(.2)
    assert timings["first_frame_metadata_seconds"] == pytest.approx(.4)
    assert timings["native_mode_ready_seconds"] == pytest.approx(.6)


def test_native_getters_publish_their_own_stage_before_entering_driver():
    driver = Driver()
    stages = []
    original = driver.get
    property_names = {cv2.CAP_PROP_FRAME_WIDTH: "width", cv2.CAP_PROP_FRAME_HEIGHT: "height",
                      cv2.CAP_PROP_FPS: "fps", cv2.CAP_PROP_FOURCC: "fourcc",
                      cv2.CAP_PROP_BUFFERSIZE: "buffer_size"}

    def get(prop):
        assert stages and property_names[prop] in stages[-1]
        assert "запрос" in stages[-1] or "чтение" in stages[-1]
        return original(prop)

    def backend():
        assert stages[-1] == "чтение фактического backend"
        return "DSHOW"

    driver.get, driver.getBackendName = get, backend
    cameras.configure_capture(driver, 16, 12, 30, "MJPG", stage=stages.append)
    assert "запрос fourcc после настройки" in stages
    cameras.applied_capture_mode(driver, FRAME, include_controls=False, stage=stages.append)


def test_getter_stage_details_do_not_renew_startup_deadlines():
    budget = cameras._StartupBudget(0., 2., 1.)
    budget.advance("получение первого кадра", 1.)
    assert budget.deadline == 2.
    for stage in ("запрос fps", "запрос fourcc после настройки",
                  "чтение фактического width", "чтение фактического backend"):
        budget.advance(stage, 1.99)
        assert budget.deadline == 2.
    assert budget.hard_deadline == 7.


def process_options(cancelled):
    return dict(index=0, backend="msmf", width=16, height=12, fps=30, fourcc=None,
                open_timeout=2., read_timeout=1., cancelled=cancelled)


def test_cancelled_before_process_setup_never_creates_ipc_or_acquires_lease(monkeypatch):
    context, manager = Mock(), Mock()
    monkeypatch.setattr(cameras.mp, "get_context", context)
    monkeypatch.setattr(cameras, "CAMERA_MANAGER", manager)
    with pytest.raises(cameras.CameraError) as caught:
        cameras._ProcessCapture(**process_options(lambda: True))
    assert caught.value.code == "cancelled"
    context.assert_not_called()
    manager.acquire.assert_not_called()


def test_cancelled_during_process_preparation_releases_lease_without_native_start(monkeypatch):
    context, process, parent, child = Mock(), Mock(), Mock(), Mock()
    context.Pipe.return_value = parent, child
    context.Process.return_value = process
    manager = CameraManager()
    cancellation = iter([False, True])
    monkeypatch.setattr(cameras.mp, "get_context", Mock(return_value=context))
    monkeypatch.setattr(cameras, "CAMERA_MANAGER", manager)
    with pytest.raises(cameras.CameraError) as caught:
        cameras._ProcessCapture(**process_options(lambda: next(cancellation)))
    assert caught.value.code == "cancelled"
    process.start.assert_not_called()
    process.terminate.assert_not_called()
    process.kill.assert_not_called()
    process.close.assert_called_once()
    child.close.assert_called_once()
    parent.close.assert_called_once()
    assert manager.snapshot(0)["state"] == "CLOSED"


def test_cancelled_capture_never_tries_fallback_backend(monkeypatch):
    monkeypatch.setattr(cameras, "get_camera_backends", lambda backend: ("dshow", "msmf"))
    factory = Mock(side_effect=cameras.CameraError("stop", code="cancelled"))
    monkeypatch.setattr(cameras, "_ProcessCapture", factory)
    with pytest.raises(cameras.CameraError) as caught:
        cameras.Camera(backend="auto")
    assert caught.value.code == "cancelled"
    factory.assert_called_once()


@pytest.mark.parametrize("platform, backend, expected", [
    ("win32", "dshow", "MJPG"), ("win32", "msmf", None),
    ("darwin", "avfoundation", None), ("linux", "auto", None),
])
def test_only_directshow_receives_its_implicit_high_resolution_format_preference(
        monkeypatch, platform, backend, expected):
    monkeypatch.setattr(cameras.sys, "platform", platform)
    capture = Mock(info={})
    factory = Mock(return_value=capture)
    monkeypatch.setattr(cameras, "_ProcessCapture", factory)
    with cameras.Camera(backend=backend, width=1280, height=720):
        pass
    factory.assert_called_once()
    assert factory.call_args.kwargs["fourcc"] == expected
    capture.release.assert_called_once()


def test_msmf_fallback_does_not_inherit_directshow_mjpg_preference(monkeypatch):
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    capture = Mock(info={})
    factory = Mock(side_effect=[cameras.CameraError("DSHOW failed"), capture])
    monkeypatch.setattr(cameras, "_ProcessCapture", factory)
    with cameras.Camera(backend="auto", width=1280, height=720):
        pass
    assert [call.kwargs["fourcc"] for call in factory.call_args_list] == ["MJPG", None]


def test_explicit_fourcc_is_preserved_for_developer_backend_test(monkeypatch):
    monkeypatch.setattr(cameras.sys, "platform", "win32")
    factory = Mock(return_value=Mock(info={}))
    monkeypatch.setattr(cameras, "_ProcessCapture", factory)
    with cameras.Camera(backend="msmf", width=1280, height=720, fourcc="MJPG"):
        pass
    assert factory.call_args.kwargs["fourcc"] == "MJPG"
