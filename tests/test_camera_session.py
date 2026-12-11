"""A mode handoff transfers a consumer, never a second native capture."""
from unittest.mock import Mock
import threading
import time
import pytest

from workplace_guard.camera import CameraError
from workplace_guard.camera_session import CameraSession
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker


class Capture:
    def __init__(self, **values):
        self.values, self.releases = values, 0
        self.info = {}
    def __enter__(self):
        return self
    def __exit__(self, *args):
        self.release()
    def release(self):
        self.releases += 1
    def read(self):
        import numpy as np
        time.sleep(.01)
        return np.zeros((20, 20, 3), dtype=np.uint8)


def context(session, factory, mode="monitor", **updates):
    return session.camera(factory=factory, index=0, width=640, height=480,
                          requester="vision_" + mode, **updates)


def test_monitor_enrollment_monitor_reuses_one_capture_and_releases_on_stop():
    factory = Mock(side_effect=Capture)
    session = CameraSession()
    first = None
    for phase, mode in enumerate(("monitor", "enroll", "monitor")):
        with context(session, factory, mode) as capture:
            first = first or capture._camera
            assert capture._camera is first
            assert capture.info["session_reused"] is (phase > 0)
            capture.read()
            assert session.retain_for_handoff()
    assert factory.call_count == 1
    assert session.is_active
    session.request_close(reason="test_stop")
    deadline = time.monotonic() + 2
    while not session.is_closed():
        assert time.monotonic() < deadline
        time.sleep(.005)
    assert first.releases == 1


def test_two_consumers_cannot_read_one_capture_simultaneously():
    session = CameraSession()
    factory = Mock(side_effect=Capture)
    with context(session, factory):
        with pytest.raises(CameraError):
            with context(session, factory, "enroll"):
                pass
    assert factory.call_count == 1
    assert session.is_closed()


def test_camera_change_requires_release_and_exception_never_retains():
    session = CameraSession()
    factory = Mock(side_effect=Capture)
    with context(session, factory):
        assert session.retain_for_handoff()
    with pytest.raises(CameraError):
        with context(session, factory, backend="msmf"):
            pass
    with pytest.raises(RuntimeError):
        with context(session, factory):
            assert session.retain_for_handoff()
            raise RuntimeError("inference failed")
    assert session.is_closed()


def test_explicit_close_during_active_consumer_cancels_session_not_old_worker():
    session = CameraSession()
    factory = Mock(side_effect=Capture)
    with context(session, factory) as capture:
        assert not capture._camera.values["cancelled"]()
        assert session.retain_for_handoff()
        session.request_close(reason="exit")
        assert capture._camera.values["cancelled"]()
    assert session.is_closed()


def test_worker_mode_handoff_does_not_reopen_camera():
    session = CameraSession()
    factory = Mock(side_effect=Capture)
    for mode in ("preview", "enroll", "preview"):
        worker = VisionWorker(defaults(), mode=mode, camera_factory=factory,
            identity_factory=lambda _: Mock())
        worker.camera_session = session
        worker.start()
        deadline = time.monotonic() + 2
        while worker.metrics()["captured_frames"] < 3:
            assert time.monotonic() < deadline
            time.sleep(.005)
        assert worker.retain_camera_for_handoff()
        worker.request_stop(reason="mode_handoff")
        assert worker.wait(3000)
        assert session.is_active
    assert factory.call_count == 1
    session.request_close()
    deadline = time.monotonic() + 2
    while not session.is_closed():
        assert time.monotonic() < deadline
        time.sleep(.005)
