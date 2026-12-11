"""Real spawn/IPC tests using fake workers; no webcam or GUI is accessed."""

import multiprocessing
import subprocess
import sys
import textwrap
import threading
import time
from unittest.mock import Mock, call

import numpy as np
import pytest

import workplace_guard.camera as camera_module
from workplace_guard.camera import Camera, CameraError


# These functions must be importable by Windows spawn, rather than closures.
def worker_never_opens(connection, index, backend_code, width, height, fps=30, fourcc=None, first_frame_timeout=3, *, stop_event=None):
    time.sleep(60)


def worker_never_finishes_read(connection, index, backend_code, width, height, fps=30, fourcc=None, first_frame_timeout=3, *, stop_event=None):
    connection.send(("ready", np.zeros((8, 8, 3), dtype=np.uint8)))
    if connection.recv() == "read":
        time.sleep(60)


def worker_never_releases(connection, index, backend_code, width, height, fps=30, fourcc=None, first_frame_timeout=3, *, stop_event=None):
    connection.send(("ready", np.zeros((8, 8, 3), dtype=np.uint8)))
    while True:
        if connection.recv() == "stop":
            time.sleep(60)
        connection.send(("frame", np.zeros((8, 8, 3), dtype=np.uint8)))


def worker_sends_frames(connection, index, backend_code, width, height, fps=30, fourcc=None, first_frame_timeout=3, *, stop_event=None):
    connection.send(("stage", "opening test camera"))
    connection.send(("ready", np.zeros((8, 8, 3), dtype=np.uint8)))
    while connection.recv() == "read":
        connection.send(("frame", np.full((8, 8, 3), 7, dtype=np.uint8)))
    connection.close()


def worker_fails_during_read(connection, index, backend_code, width, height, fps=30, fourcc=None, first_frame_timeout=3, *, stop_event=None):
    connection.send(("ready", np.zeros((8, 8, 3), dtype=np.uint8)))
    if connection.recv() == "read":
        connection.send(("error", "test camera disconnected"))
    connection.close()


def worker_finishes_after_release_ack(connection, *args, stop_event=None):
    connection.send(("ready", np.zeros((8, 8, 3), dtype=np.uint8)))
    assert connection.recv() == "stop"
    # The driver returned, but the OS handle for the child is still live.
    time.sleep(.30)
    connection.send(("camera_event", {"event": "native_release_completed"}))
    connection.close()
    time.sleep(.45)


@pytest.fixture
def no_leftover_children():
    original_pids = {process.pid for process in multiprocessing.active_children()}
    yield
    leftovers = [
        process
        for process in multiprocessing.active_children()
        if process.pid not in original_pids
    ]
    # A failing regression test should still clean up the children it created.
    for process in leftovers:
        process.terminate()
        process.join(timeout=1)
    assert not leftovers, f"Camera worker processes leaked: {leftovers}"


@pytest.fixture
def native_backend():
    # These tests exercise real spawn/IPC with fake workers, not DirectShow.
    # Keep sys.platform truthful so multiprocessing uses the host's real APIs.
    return camera_module.get_camera_backends()[0]


def test_camera_open_timeout_terminates_a_real_spawned_worker(
    monkeypatch: pytest.MonkeyPatch, no_leftover_children, native_backend
) -> None:
    monkeypatch.setattr(camera_module, "_capture_worker", worker_never_opens)
    started = time.monotonic()

    with pytest.raises(CameraError):
        Camera(backend=native_backend, open_timeout=1, read_timeout=0.2)

    assert time.monotonic() - started < 6


def test_camera_reads_frames_across_a_real_spawn_pipe(
    monkeypatch: pytest.MonkeyPatch, no_leftover_children, native_backend
) -> None:
    monkeypatch.setattr(camera_module, "_capture_worker", worker_sends_frames)
    with Camera(backend=native_backend, open_timeout=5, read_timeout=1) as camera:
        assert np.all(camera.read() == 0)
        assert np.all(camera.read() == 7)
    camera.release()
    with pytest.raises(CameraError):
        camera.read()


def test_camera_read_timeout_releases_worker_without_waiting_for_driver(
    monkeypatch: pytest.MonkeyPatch, no_leftover_children, native_backend
) -> None:
    monkeypatch.setattr(camera_module, "_capture_worker", worker_never_finishes_read)
    camera = Camera(backend=native_backend, open_timeout=5, read_timeout=0.2)
    try:
        camera.read()  # The first frame was received during initialization.
        started = time.monotonic()
        with pytest.raises(CameraError):
            camera.read()
        assert time.monotonic() - started < 4
    finally:
        camera.release()


def test_camera_release_is_bounded_when_worker_cannot_release_device(
    monkeypatch: pytest.MonkeyPatch, no_leftover_children, native_backend
) -> None:
    monkeypatch.setattr(camera_module, "_capture_worker", worker_never_releases)
    camera = Camera(backend=native_backend, open_timeout=5, read_timeout=1)
    started = time.monotonic()
    camera.release()
    camera.release()
    assert time.monotonic() - started < 4


def test_slow_cooperative_worker_exits_without_termination(monkeypatch, no_leftover_children, native_backend):
    from workplace_guard.camera_lifecycle import CameraManager

    manager = CameraManager()
    monkeypatch.setattr(camera_module, "CAMERA_MANAGER", manager)
    monkeypatch.setattr(camera_module, "_capture_worker", worker_finishes_after_release_ack)
    camera = Camera(backend=native_backend, open_timeout=5)
    process = camera._capture._process
    receiver = camera._capture._receiver
    terminate = Mock(wraps=process.terminate)
    monkeypatch.setattr(process, "terminate", terminate)

    camera.release()
    camera.release()

    terminate.assert_not_called()
    assert not receiver.is_alive()
    state = manager.snapshot(0)
    assert state["state"] == "CLOSED"
    assert state["native_released"] == state["release_calls"] == 1


@pytest.mark.parametrize("during_open", [False, True], ids=["before-native-open", "inside-native-open"])
def test_cancelled_child_skips_remaining_startup_and_releases_once(monkeypatch, during_open):
    stopped = threading.Event()
    capture = Mock()
    capture.isOpened.return_value = True
    if not during_open:
        stopped.set()

    def open_device(index, backend):
        stopped.set()
        return capture

    factory = Mock(side_effect=open_device)
    configure = Mock()
    connection = Mock()
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", factory)
    monkeypatch.setattr(camera_module, "configure_capture", configure)
    monkeypatch.setattr(camera_module.signal, "signal", Mock())
    camera_module._capture_worker(connection, 0, 0, 8, 8, stop_event=stopped)

    if during_open:
        factory.assert_called_once()
        capture.release.assert_called_once()
    else:
        factory.assert_not_called()
        capture.release.assert_not_called()
    configure.assert_not_called()
    capture.read.assert_not_called()
    assert not any(call.args[0][0] in {"ready", "error", "camera_error"} for call in connection.send.call_args_list)
    connection.close.assert_called_once()


def test_camera_reports_worker_read_error_without_hanging(
    monkeypatch: pytest.MonkeyPatch, no_leftover_children, native_backend
) -> None:
    monkeypatch.setattr(camera_module, "_capture_worker", worker_fails_during_read)
    with Camera(backend=native_backend, open_timeout=5, read_timeout=1) as camera:
        camera.read()
        with pytest.raises(CameraError, match="test camera disconnected"):
            camera.read()


def test_unconfirmed_os_shutdown_closes_ipc_keeps_lease_and_avoids_unbounded_exit_join(monkeypatch):
    from multiprocessing import process as mp_process
    from workplace_guard.camera_lifecycle import CameraManager, CameraOwnershipError
    manager = CameraManager()
    process = Mock(pid=12345, name="camera-0-dshow")
    process.is_alive.return_value = True  # Windows process handle never signals.
    process.exitcode = 65536  # A requested Windows termination may already report this.
    signalled = threading.Event()
    monkeypatch.setattr(camera_module, "wait_handles",
                        lambda handles, timeout: handles if signalled.is_set() else [])
    other_process = Mock(pid=54321)
    registered = {process, other_process}
    monkeypatch.setattr(mp_process, "_children", registered)
    pending = {}
    monkeypatch.setattr(camera_module, "_PENDING_DRIVER_PROCESSES", pending)
    monkeypatch.setattr(camera_module, "CAMERA_MANAGER", manager)
    capture = object.__new__(camera_module._ProcessCapture)
    capture._closed, capture._started = False, True
    capture._first_frame = None
    capture._index = 0
    capture._label = "test camera"
    capture._lease = manager.acquire(0, "monitor", "start")
    manager.process_started(0, capture._lease, process.pid)
    capture._process, capture._connection, capture._receiver = process, Mock(), Mock()
    capture._stop_event = threading.Event()
    capture._receiver.is_alive.return_value = True
    capture.info = {"last_stage": "setting FourCC"}

    with pytest.raises(camera_module._CameraShutdownError) as caught:
        capture.release()
    assert caught.value.code == "shutdown_failed"
    assert caught.value.pending_pid == 12345 and caught.value.camera_index == 0
    assert "setting FourCC" in str(caught.value)
    assert registered == {other_process}, "Only the failed camera child is excluded from atexit"
    assert set(pending) == {process}
    assert capture._stop_event.is_set()
    assert process.join.call_args_list == [call(timeout=camera_module._SHUTDOWN_WAIT)] * 2
    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    process.close.assert_not_called()  # Never mark an unsignalled process closed.
    capture._connection.close.assert_called_once()
    assert capture._receiver.join.call_args_list == [call(timeout=camera_module._NATIVE_STOP_WAIT), call(timeout=.1)]
    state = manager.snapshot(0)
    assert state["state"] == "SHUTDOWN_FAILED" and state["shutdown_pending_pid"] == 12345
    assert state["capture_process"]["shutdown_timed_out"] and not state["capture_process"]["exit_confirmed"]
    assert camera_module.pending_camera_pids() == (12345,)
    with pytest.raises(CameraOwnershipError):
        manager.acquire(1, "registration", "start")
    capture.release()  # Idempotent; no hidden retry or new release.
    assert manager.snapshot(0)["release_calls"] == 1
    camera_module._reap_stopped_camera_processes()
    assert manager.snapshot(0)["state"] == "SHUTDOWN_FAILED"
    process.close.assert_not_called()

    # A later explicit retry can proceed once the original OS handle signals.
    # It does not rely on a PID lookup (which might refer to a reused PID).
    signalled.set()
    camera_module._reap_stopped_camera_processes()
    assert not pending
    process.join.assert_called_with(timeout=0)
    process.close.assert_called_once()
    assert manager.snapshot(0)["state"] == "CLOSED"
    assert manager.snapshot(0)["shutdown_pending_pid"] is None
    exit_evidence = manager.snapshot(0)["capture_process"]
    assert exit_evidence["exit_code"] == 65536 and exit_evidence["exit_confirmed"]
    assert exit_evidence["forced"] and exit_evidence["shutdown_timed_out"]
    assert manager.snapshot(0)["release_calls"] == 1
    manager.acquire(0, "monitor", "manual_retry")


def test_native_graph_calls_share_one_thread_through_release(monkeypatch):
    native_threads = []
    capture = Mock()
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    def open_graph(*_):
        native_threads.append(threading.get_ident())
        return capture
    def read():
        native_threads.append(threading.get_ident())
        time.sleep(.005)
        return True, frame
    capture.read.side_effect = read
    capture.release.side_effect = lambda: native_threads.append(threading.get_ident())
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", open_graph)
    monkeypatch.setattr(camera_module, "configure_capture", Mock(return_value={}))
    monkeypatch.setattr(camera_module, "applied_capture_mode", Mock(return_value={}))
    monkeypatch.setattr(camera_module.signal, "signal", Mock())
    connection = Mock()
    connection.recv.side_effect = ["read", "stop"]
    camera_module._capture_worker(connection, 0, camera_module.cv2.CAP_DSHOW, 8, 8)
    assert capture.read.call_count >= 2
    capture.release.assert_called_once()
    assert len(set(native_threads)) == 1


def test_exit_detachment_is_for_termination_requested_camera_children_only(monkeypatch):
    from multiprocessing import process as mp_process
    child = Mock(pid=100)
    registered = {child}
    monkeypatch.setattr(mp_process, "_children", registered)
    with pytest.raises(ValueError):
        camera_module._exclude_pending_driver_from_exit_join(child, termination_requested=False)
    assert registered == {child}


def test_source_process_exits_even_if_terminated_camera_child_never_signals():
    # Isolate the real multiprocessing exit handler. No camera is accessed.
    # Without the exclusion its unbounded join sleeps for a minute and causes
    # this regression subprocess to exceed the hard timeout.
    script = textwrap.dedent("""
        import multiprocessing.process
        import time
        from workplace_guard.camera import _exclude_pending_driver_from_exit_join
        class Pending:
            pid = 12345
            daemon = True
            name = 'camera-test-unsignalled'
            @property
            def _popen(self): return self
            def poll(self): return None
            def terminate(self): pass
            def join(self, timeout=None): time.sleep(60)
        child = Pending()
        multiprocessing.process._children.add(child)
        _exclude_pending_driver_from_exit_join(child, termination_requested=True)
        print('bounded exit ready')
    """)
    result = subprocess.run([sys.executable, "-c", script], timeout=10, capture_output=True,
                            text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert result.returncode == 0
    assert "bounded exit ready" in result.stdout
