"""Video-derived camera regressions with fake drivers; never access a webcam."""
import queue
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

import workplace_guard.camera as camera_module
from workplace_guard.camera import Camera, CameraError, _FreshFrames, _StartupBudget
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker


FRAME = np.zeros((8, 8, 3), dtype=np.uint8)


def test_healthy_staged_startup_accepts_frame_after_old_combined_deadline(monkeypatch):
    # Exercise real IPC message handling with deterministic arrival times.
    # A spawned Python import is unrelated to this stage-budget regression and
    # may itself take >1.2s on a loaded workstation. Process lifecycle is covered
    # separately by test_camera.py and test_camera_stage1_regressions.py.
    capture = object.__new__(camera_module._ProcessCapture)
    capture._label, capture.info = "fake", {}
    at = [0.]
    arrivals = iter([
        (.1, ("stage", "открытие устройства")),
        (.3, ("stage", "настройка формата, разрешения и FPS")),
        (1.4, ("stage", "получение первого кадра")),
        (1.5, ("ready", FRAME)),
    ])
    def receive(timeout):
        at[0], message = next(arrivals)
        return message
    capture._messages = Mock(get=Mock(side_effect=receive))
    monkeypatch.setattr(camera_module.time, "monotonic", lambda: at[0])
    frame = capture._wait_for_frame("ready", 1.2, 1.2, "spawn",
                                   startup_budget=_StartupBudget(0., 1.2, .5))
    assert frame is FRAME
    assert at[0] > 1.2
    assert capture.info["last_stage"] == "получение первого кадра"


def test_startup_stage_spam_and_backwards_progress_cannot_extend_deadline():
    budget = _StartupBudget(10., 5., 3.)
    budget.advance("открытие устройства", 11.)
    budget.advance("настройка формата, разрешения и FPS", 14.)
    assert budget.deadline == 19.
    for now in (15., 17., 18.9):
        budget.advance("настройка width=1920", now)
        budget.advance("настройка формата, разрешения и FPS", now)
        budget.advance("открытие устройства", now)
        assert budget.deadline == 19.
    budget.advance("получение первого кадра", 18.9)
    assert budget.deadline == 21.9
    budget.advance("получение первого кадра", 100.)
    assert budget.deadline == 21.9
    assert budget.hard_deadline == 28.


def test_startup_budget_is_capped_even_for_late_progress():
    budget = _StartupBudget(0., 5., 3.)
    budget.advance("открытие устройства", 4.9)
    budget.advance("настройка формата, разрешения и FPS", 9.8)
    budget.advance("получение первого кадра", 14.7)
    assert budget.deadline == 17.7
    assert budget.deadline <= budget.hard_deadline == 18.


def test_configuration_stage_spam_still_times_out(monkeypatch):
    capture = object.__new__(camera_module._ProcessCapture)
    capture._label, capture.info = "fake", {}
    capture._messages = queue.Queue()
    capture._messages.put(("stage", "настройка формата, разрешения и FPS"))
    capture._messages.put(("stage", "настройка width=1920"))
    times = iter([.1, .1, .9, 1.2])
    monkeypatch.setattr(camera_module.time, "monotonic", lambda: next(times, 1.2))
    with pytest.raises(CameraError, match="настройка width"):
        capture._wait_for_frame("ready", 1., 1., "spawn",
                                startup_budget=_StartupBudget(0., 1., .5))


@pytest.mark.parametrize("invalid_reads", [1, 3])
def test_transient_invalid_reads_do_not_end_capture_or_release_driver(invalid_reads):
    capture = Mock()
    calls = 0
    def read():
        nonlocal calls
        calls += 1
        time.sleep(.005)
        return (False, None) if calls <= invalid_reads else (True, FRAME)
    capture.read.side_effect = read
    reader = _FreshFrames(capture, FRAME, invalid_read_grace=.3)
    reader.thread.start()
    try:
        image, stats = reader.latest(1)
        assert image is FRAME and stats["device_frames"] >= 2
        assert reader.error is None
        events = reader.drain_events()
        assert [row["event"] for row in events] == ["read_failed", "read_recovered"]
        assert all(row["occurred_at"].endswith("+00:00") for row in events)
        assert all("embedding" not in row and "image" not in row for row in events)
        capture.release.assert_not_called()
    finally:
        reader.stop.set()
        reader.thread.join(1)
        assert not reader.thread.is_alive()


def test_sustained_invalid_reads_end_after_bounded_grace():
    capture = Mock()
    capture.read.return_value = (False, None)
    reader = _FreshFrames(capture, FRAME, invalid_read_grace=.05)
    reader.thread.start()
    reader.thread.join(1)
    assert not reader.thread.is_alive()
    with pytest.raises(CameraError, match="обрыв"):
        reader.latest(1)
    events = reader.drain_events()
    assert events[-1]["reason"] == "invalid_read_grace_exhausted"
    assert events[-1]["transient"] is False


def test_stop_wakes_pending_frame_request_even_when_last_read_is_empty(monkeypatch):
    stopped = threading.Event()
    waiting = threading.Event()
    finish_read = threading.Event()
    capture = Mock()

    def empty_read():
        finish_read.wait(timeout=3)
        return False, None

    capture.read.side_effect = empty_read
    reader = _FreshFrames(capture, FRAME, stop_event=stopped)
    original_wait = reader.condition.wait

    def enter_wait(timeout=None):
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(reader.condition, "wait", enter_wait)
    pending = threading.Thread(target=reader.latest, args=(1,), daemon=True)
    reader.thread.start()
    pending.start()
    try:
        assert waiting.wait(2)
        stopped.set()
        finish_read.set()
        pending.join(timeout=2)
        assert not pending.is_alive()
    finally:
        stopped.set()
        finish_read.set()
        with reader.condition:
            reader.condition.notify_all()
        pending.join(timeout=2)
        reader.thread.join(timeout=2)
    assert not reader.thread.is_alive()


def test_native_fatal_delivers_timestamped_read_events_before_error(monkeypatch):
    capture = Mock()
    capture.isOpened.return_value = True
    calls = 0
    def read():
        nonlocal calls
        calls += 1
        return (True, FRAME) if calls == 1 else (False, None)
    capture.read.side_effect = read
    connection = Mock()
    connection.recv.return_value = "read"
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", Mock(return_value=capture))
    monkeypatch.setattr(camera_module.signal, "signal", Mock())
    monkeypatch.setattr(camera_module, "configure_capture", Mock(return_value={}))
    monkeypatch.setattr(camera_module, "applied_capture_mode", Mock(return_value={}))
    camera_module._capture_worker(connection, 0, 0, 8, 8)
    messages = [call.args[0] for call in connection.send.call_args_list]
    events_index = next(i for i, row in enumerate(messages) if row[0] == "camera_events")
    error_index = next(i for i, row in enumerate(messages) if row[0] == "error")
    assert events_index < error_index
    assert messages[events_index][1][-1]["reason"] == "invalid_read_grace_exhausted"
    capture.release.assert_called_once()
    connection.close.assert_called_once()


def test_stop_reason_and_worker_exit_survive_cleanup(caplog):
    class FakeCamera:
        closed = False
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def read(self):
            time.sleep(.005)
            return FRAME
        def __exit__(self, *args): self.closed = True
    worker = VisionWorker(defaults(), mode="preview", camera_factory=FakeCamera)
    caplog.set_level("INFO")
    worker.start()
    deadline = time.monotonic() + 2
    while not worker.metrics()["captured_frames"] and time.monotonic() < deadline:
        time.sleep(.005)
    worker.request_stop(reason="user_stop")
    worker.request_stop(reason="cleanup")
    assert worker.wait(3000)
    result = worker.metrics()
    assert result["stop_reason"] == "user_stop"
    assert result["terminal_reason"] == "requested_stop"
    assert result["last_worker_error"] is None
    assert result["worker_exit_at"]
    assert "stop_requested" in caplog.text and "worker_exited" in caplog.text


def test_unexpected_camera_reader_failure_is_preserved_until_worker_finished():
    worker = VisionWorker(defaults(), mode="preview", camera_factory=Mock(side_effect=RuntimeError("reader crashed")))
    worker.start()
    assert worker.wait(3000)
    result = worker.metrics()
    assert result["terminal_reason"] == "fatal_error"
    assert result["stop_reason"] == "fatal_error"
    assert result["last_worker_error"]
    assert not result["camera_available"]


def worker_stuck_on_start(connection, *args, stop_event=None):
    time.sleep(60)


def test_cancel_during_startup_does_not_wait_for_full_phase_or_open_fallback(monkeypatch):
    monkeypatch.setattr(camera_module, "_capture_worker", worker_stuck_on_start)
    cancelled = threading.Event()
    timer = threading.Timer(.2, cancelled.set)
    before = camera_module.CAMERA_MANAGER.snapshot(0)
    started = time.monotonic()
    timer.start()
    try:
        with pytest.raises(CameraError):
            Camera(backend="auto", open_timeout=5, read_timeout=3, cancelled=cancelled.is_set)
        assert time.monotonic() - started < 2.5
        after = camera_module.CAMERA_MANAGER.snapshot(0)
        assert after["open_calls"] == before["open_calls"] + 1
        assert after["release_calls"] == before["release_calls"] + 1
    finally:
        timer.join()


def test_read_disconnect_reconnects_once_without_overlap_and_stop_joins_reader():
    cameras = []
    class ReconnectingCamera:
        def __init__(self, *args, **kwargs):
            assert all(camera.closed for camera in cameras)
            self.closed, self.reads = False, 0
            cameras.append(self)
        def __enter__(self): return self
        def read(self):
            time.sleep(.005)
            self.reads += 1
            if self is cameras[0] and self.reads == 4:
                raise CameraError("temporary unplug", code="disconnected")
            return FRAME
        def __exit__(self, *args): self.closed = True
    before = {thread.ident for thread in threading.enumerate()}
    worker = VisionWorker(defaults() | {"camera_retry_delay": .01}, mode="preview",
                          camera_factory=ReconnectingCamera)
    worker.start()
    try:
        deadline = time.monotonic() + 3
        while (worker.metrics()["captured_frames"] < 10 or not worker.metrics()["camera_available"]) and time.monotonic() < deadline:
            time.sleep(.005)
        assert len(cameras) == 2
        assert worker.metrics()["camera_available"]
        assert worker.metrics()["camera_generation"] == 1
        assert worker.take_frame() is not None
    finally:
        worker.request_stop(reason="user_stop")
        assert worker.wait(3000)
    assert all(camera.closed for camera in cameras)
    assert not [thread for thread in threading.enumerate()
                if thread.ident not in before and thread.name == "camera-reader"]


@pytest.mark.parametrize("recover", [True, False])
def test_initial_empty_frame_is_warmed_on_same_capture_or_times_out(monkeypatch, recover):
    capture = Mock()
    capture.isOpened.return_value = True
    calls = 0
    def read():
        nonlocal calls
        calls += 1
        time.sleep(.002)
        return (True, FRAME) if recover and calls > 1 else (False, None)
    capture.read.side_effect = read
    factory = Mock(return_value=capture)
    connection = Mock()
    connection.recv.return_value = "stop"
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", factory)
    monkeypatch.setattr(camera_module.signal, "signal", Mock())
    monkeypatch.setattr(camera_module, "configure_capture", Mock(return_value={}))
    monkeypatch.setattr(camera_module, "applied_capture_mode", Mock(return_value={}))
    started = time.monotonic()
    camera_module._capture_worker(connection, 0, 0, 8, 8, first_frame_timeout=.04)
    assert time.monotonic() - started < 1
    assert calls >= 2
    factory.assert_called_once()
    capture.release.assert_called_once()
    messages = [call.args[0] for call in connection.send.call_args_list]
    if recover:
        assert any(row[0] == "ready" for row in messages)
        assert not any(row[0] == "error" for row in messages)
        assert any(row[0] == "camera_event" and row[1]["event"] == "read_recovered" for row in messages)
    else:
        assert not any(row[0] == "ready" for row in messages)
        assert any(row[0] == "error" for row in messages)
        assert any(row[0] == "camera_event" and row[1]["reason"] == "first_frame_timeout" for row in messages)


def test_user_stop_during_read_does_not_log_fake_camera_failure(caplog):
    capture = object.__new__(camera_module._ProcessCapture)
    capture._closed, capture._first_frame, capture._label = False, None, "fake"
    capture._read_timeout, capture._connection = 3., Mock()
    capture._wait_for_frame = Mock(side_effect=CameraError("cancelled", code="cancelled"))
    capture.release = Mock()
    caplog.set_level("INFO")
    with pytest.raises(CameraError) as caught:
        capture.read()
    assert caught.value.code == "cancelled"
    capture.release.assert_called_once_with(reason="stop_requested")
    assert "capture_wait_cancelled" in caplog.text
    assert "read_failed" not in caplog.text
