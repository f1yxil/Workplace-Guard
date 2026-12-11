"""Prove that slow inference and registration cannot stall camera delivery."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading
import time
from unittest.mock import Mock

import numpy as np
from PySide6.QtCore import QCoreApplication

from workplace_guard.pipeline import PipelineResult
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker
from workplace_guard.camera import CameraError


class FakeCamera:
    def __init__(self, *args, **kwargs):
        self.count = 0
        self.closed = False

    def __enter__(self):
        return self

    def read(self):
        time.sleep(.01)
        self.count += 1
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        frame[0, 0, 0] = self.count % 256
        frame[0, 0, 1] = self.count // 256
        return frame

    def __exit__(self, *args):
        self.closed = True


def wait_until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.005)
    raise AssertionError("Worker did not reach expected state")


def test_protection_health_does_not_wait_for_gui_delivery_and_rejects_stop():
    worker = VisionWorker(defaults(), mode="monitor")
    worker._camera_available = True
    worker._captured_at = 12.
    worker._generation = 3
    assert worker.protection_health() == {"camera_ready": True, "camera_generation": 3, "frame_at": 12.}
    worker._camera_available = False
    assert worker.protection_health()["camera_ready"] is False
    worker._camera_available = True
    worker.request_stop()
    assert worker.protection_health()["camera_ready"] is False


def test_real_diagnostic_pipeline_applies_same_cpu_budget_as_gui(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from workplace_guard.pipeline import MonitoringPipeline
    from workplace_guard.events import EventStore, SnapshotStore
    runtime = SimpleNamespace(set_num_threads=Mock(), get_num_threads=lambda: 2)
    monkeypatch.setitem(sys.modules, "torch", runtime)
    detector, tracker, identity = Mock(), Mock(), Mock()
    detector.detect.return_value = []
    tracker.update.return_value = []
    identity.update.return_value = []
    values = defaults() | {"adaptive_performance": False}
    def factory(settings):
        return MonitoringPipeline(settings, detector=detector, tracker=tracker, identity=identity,
            events=EventStore(tmp_path / "events.sqlite3"), snapshots=SnapshotStore(tmp_path / "snapshots"))
    worker = VisionWorker(values, camera_factory=FakeCamera, pipeline_factory=factory)
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["processed_frames"] >= 1)
        assert worker.metrics()["actual_torch_cpu_threads"] == 2
        runtime.set_num_threads.assert_called_with(2)
    finally:
        worker.request_stop()
        assert worker.wait(3000)
def test_capture_continues_while_inference_is_blocked():
    started, unblock = threading.Event(), threading.Event()
    frames = []

    class SlowPipeline:
        def process(self, frame, *, draw=True):
            frames.append(int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1]))
            started.set()
            assert unblock.wait(5)
            return PipelineResult(frame, {}, None, [])

    worker = VisionWorker(defaults(), camera_factory=FakeCamera,
                          pipeline_factory=lambda _: SlowPipeline())
    worker.start()
    try:
        assert started.wait(5)
        first = worker.take_frame().copy()
        count = worker.metrics()["captured_frames"]
        wait_until(lambda: worker.metrics()["captured_frames"] >= count + 10)
        latest = worker.take_frame()
        assert latest is not None
        assert worker.metrics()["processed_frames"] == 0
        assert worker.metrics()["camera_fps"] > 20
        assert len(frames) == 1  # no concurrent model calls or pending FIFO
        unblock.set()
        wait_until(lambda: len(frames) >= 2)
        assert frames[1] - frames[0] >= 8  # jump to fresh frame, skip queued ones
    finally:
        unblock.set()
        worker.request_stop()
        assert worker.wait(5000)


def test_enrollment_models_run_only_on_request_and_save_keeps_preview_live():
    started, unblock = threading.Event(), threading.Event()
    identity = Mock()
    identity.enrollment_sample.return_value = np.ones(128, dtype=np.float32)

    def slow_save(samples):
        started.set()
        assert unblock.wait(3)

    profile = Mock()
    profile.enroll.side_effect = slow_save
    forbidden = Mock(side_effect=AssertionError("YOLO must not load during enrollment"))
    worker = VisionWorker(defaults(), mode="enroll", camera_factory=FakeCamera,
                          pipeline_factory=forbidden, identity_factory=lambda _: identity)
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["captured_frames"] >= 5)
        identity.enrollment_sample.assert_not_called()
        worker.request_sample()
        wait_until(lambda: worker.metrics()["processed_frames"] == 1)
        identity.enrollment_sample.assert_called_once()
        worker.request_save([np.ones(128)] * 3, profile)
        assert started.wait(2)
        count = worker.metrics()["captured_frames"]
        wait_until(lambda: worker.metrics()["captured_frames"] > count + 5)
        assert worker.take_frame() is not None
        forbidden.assert_not_called()
        identity.validate_models.assert_called_once()
    finally:
        unblock.set()
        worker.request_stop()
        assert worker.wait(3000)


def test_preview_never_loads_identity_or_yolo():
    forbidden = Mock(side_effect=AssertionError("Preview must only open camera"))
    worker = VisionWorker(defaults(), mode="preview", camera_factory=FakeCamera,
                          pipeline_factory=forbidden, identity_factory=forbidden)
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["captured_frames"] >= 10)
        assert worker.metrics()["processed_frames"] == 0
        assert worker.take_frame() is not None
        assert worker.take_frame() is None
        forbidden.assert_not_called()
    finally:
        worker.request_stop()
        assert worker.wait(3000)


def test_camera_reader_retries_after_disconnect_without_restarting_worker():
    calls = []

    class FlakyCamera(FakeCamera):
        def __init__(self, *args, **kwargs):
            calls.append(len(calls))
            if len(calls) == 1:
                raise CameraError("camera temporarily busy")
            super().__init__(*args, **kwargs)

    values = defaults()
    values.update(camera_retry_attempts=3, camera_retry_delay=.01)
    worker = VisionWorker(values, mode="preview", camera_factory=FlakyCamera,
                          identity_factory=Mock(side_effect=AssertionError()),
                          pipeline_factory=Mock(side_effect=AssertionError()))
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["captured_frames"] >= 4)
        assert len(calls) >= 2
        assert worker.metrics()["camera_available"] is True
    finally:
        worker.request_stop()
        assert worker.wait(3000)


def test_multiple_modes_release_camera_before_next_worker():
    cameras = []
    def factory(*args, **kwargs):
        assert all(camera.closed for camera in cameras)
        camera = FakeCamera()
        cameras.append(camera)
        return camera
    for mode in ["preview", "enroll", "preview"] * 3:
        worker = VisionWorker(defaults(), mode=mode, camera_factory=factory,
                              identity_factory=lambda _: Mock())
        worker.start()
        try:
            wait_until(lambda: worker.metrics()["captured_frames"] >= 2)
        finally:
            worker.request_stop()
            assert worker.wait(3000)
        assert cameras[-1].closed


def test_disconnect_invalidates_frame_and_cancels_retry_delay():
    failing = threading.Event()
    class DisconnectCamera(FakeCamera):
        def read(self):
            if failing.is_set():
                raise CameraError("unplugged")
            return super().read()
    values = defaults() | {"camera_retry_delay": 10.0}
    worker = VisionWorker(values, mode="preview", camera_factory=DisconnectCamera)
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["captured_frames"] >= 2)
        failing.set()
        wait_until(lambda: worker.metrics()["camera_generation"] == 1)
        assert worker.take_frame() is None
        assert not worker.metrics()["camera_available"]
    finally:
        worker.request_stop()
        assert worker.wait(1000)


def test_monitor_enrollment_handoff_ten_cycles_leaves_no_camera_threads():
    baseline = {thread.ident for thread in threading.enumerate()}
    cameras, opened, closed = [], [], []
    class OwnedCamera(FakeCamera):
        def __init__(self, *args, **kwargs):
            assert all(camera.closed for camera in cameras)
            super().__init__(*args, **kwargs)
            cameras.append(self)
            opened.append(kwargs["requester"])
        def __exit__(self, *args):
            super().__exit__(*args)
            closed.append(self)
    class Pipeline:
        def process(self, frame, *, draw=False):
            return PipelineResult(frame, {}, None, [])
    for _ in range(10):
        for mode in ("monitor", "enroll"):
            worker = VisionWorker(defaults(), mode=mode, camera_factory=OwnedCamera,
                                  pipeline_factory=lambda _: Pipeline(), identity_factory=lambda _: Mock())
            worker.start()
            try:
                wait_until(lambda: worker.metrics()["captured_frames"] >= 2)
            finally:
                worker.request_stop()
                assert worker.wait(3000)
            assert cameras[-1].closed
    assert len(opened) == len(closed) == 20
    assert opened == ["vision_monitor", "vision_enroll"] * 10
    assert not [thread for thread in threading.enumerate()
                if thread.ident not in baseline and thread.name == "camera-reader"]


def test_event_cleanup_failure_still_joins_camera_reader():
    entered, unblock = threading.Event(), threading.Event()
    class SlowRelease(FakeCamera):
        def __exit__(self, *args):
            entered.set()
            assert unblock.wait(3)
            super().__exit__(*args)
    class BrokenCleanup:
        def process(self, frame, *, draw=False):
            return PipelineResult(frame, {}, None, [])
        def close(self):
            raise OSError("journal unavailable")
    worker = VisionWorker(defaults(), camera_factory=SlowRelease,
                          pipeline_factory=lambda _: BrokenCleanup())
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["captured_frames"] >= 2)
        worker.request_stop()
        assert entered.wait(2)
        assert worker.isRunning(), "a new GUI mode must not start before camera shutdown"
    finally:
        unblock.set()
        worker.request_stop()
        assert worker.wait(3000)


def test_ownership_conflict_does_not_retry_camera_factory():
    from workplace_guard.camera_lifecycle import CameraOwnershipError
    error = CameraError("already owned")
    error.__cause__ = CameraOwnershipError("already owned")
    camera_factory = Mock(side_effect=error)
    worker = VisionWorker(defaults(), mode="preview", camera_factory=camera_factory)
    worker.start()
    assert worker.wait(3000)
    camera_factory.assert_called_once()


def test_fixed_fps_camera_choices_also_reuse_working_mode_cache():
    for fps in (15, 30):
        calls = []
        def camera_factory(*args, **kwargs):
            calls.append(kwargs)
            return FakeCamera()
        worker = VisionWorker(defaults() | {"camera_fps": fps}, mode="preview", camera_factory=camera_factory)
        worker.start()
        try:
            wait_until(lambda: worker.metrics()["captured_frames"] >= 2)
            assert len(calls) == 1
            assert calls[0]["fps"] == fps and calls[0]["auto_mode"] is True
        finally:
            worker.request_stop()
            assert worker.wait(3000)
