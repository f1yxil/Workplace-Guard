"""Fresh registration frames share the reader and cannot block its preview."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt

from workplace_guard.identity import IdentityError
from workplace_guard.performance import Timings
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker


def wait_until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.003)
    raise AssertionError("Registration did not reach its expected state")


def direct_signal(signal, callback):
    signal.connect(callback, Qt.ConnectionType.DirectConnection)


class BurstIdentity:
    def __init__(self, results):
        self.results = iter(results)
        self.frames = []
        self.call_threads = []
        self.timings = Timings()
        self.models_loaded = 0

    def validate_models(self):
        self.models_loaded += 1

    def warmup(self):
        pass

    def enrollment_candidate(self, frame):
        self.frames.append(int(frame[0, 0, 0]))
        self.call_threads.append(threading.get_ident())
        result = next(self.results)
        with self.timings.measure("quality_checks"):
            if isinstance(result, str):
                raise IdentityError(result)
        return np.array([len(self.frames)], dtype=np.float32), result


def prepared_worker(monkeypatch):
    monkeypatch.setattr("workplace_guard.worker.ENROLLMENT_BURST_SECONDS", .12)
    monkeypatch.setattr("workplace_guard.worker.ENROLLMENT_BURST_SPACING_SECONDS", .005)
    worker = VisionWorker(defaults(), mode="enroll")
    worker._camera_available = True
    worker._sequence = 1
    worker._frame = np.ones((20, 20, 3), dtype=np.uint8)
    worker._captured_at = time.monotonic()
    selected, errors = [], []
    direct_signal(worker.sample_ready, selected.append)
    direct_signal(worker.error, errors.append)
    return worker, selected, errors


def run_burst(worker, identity, *, producer=True):
    stopped = threading.Event()

    def publish_latest():
        while not stopped.wait(.007):
            with worker._condition:
                worker._sequence += 1
                worker._frame = np.full((20, 20, 3), worker._sequence % 256, dtype=np.uint8)
                worker._captured_at = time.monotonic()
                worker._condition.notify_all()

    capture = threading.Thread(target=publish_latest) if producer else None
    if capture:
        capture.start()
    try:
        worker._enrollment_burst(identity, worker._frame, worker._sequence,
                                 worker._captured_at, 0, time.perf_counter())
    finally:
        stopped.set()
        if capture:
            capture.join(1)


def test_burst_selects_best_of_three_distinct_fresh_frames(monkeypatch):
    worker, selected, errors = prepared_worker(monkeypatch)
    identity = BurstIdentity([.4, .9, .6])
    run_burst(worker, identity)
    assert len(selected) == 1 and selected[0].tolist() == [2]
    assert not errors
    assert len(identity.frames) == len(set(identity.frames)) == 3
    assert worker.metrics()["sample_burst"]["accepted_frames"] == 3
    assert worker.metrics()["sample_burst"]["best_quality_score"] == .9
    assert worker.metrics()["sample_latency_ms"]["total"] < 400


def test_bad_first_frame_does_not_hide_later_good_frame(monkeypatch):
    worker, selected, errors = prepared_worker(monkeypatch)
    identity = BurstIdentity(["Не двигайтесь: изображение лица размыто.", .8, .5])
    run_burst(worker, identity)
    assert len(selected) == 1 and selected[0].tolist() == [2]
    assert errors == []
    assert worker.metrics()["sample_burst"]["accepted_frames"] == 2


def test_all_bad_frames_produce_one_concrete_quality_reason(monkeypatch):
    worker, selected, errors = prepared_worker(monkeypatch)
    identity = BurstIdentity(["Лицо не найдено.", "Слишком темно.", "Посмотрите прямо в камеру."])
    run_burst(worker, identity)
    assert not selected
    assert errors == ["Посмотрите прямо в камеру."]
    assert worker.metrics()["sample_burst"]["attempted_frames"] == 3


def test_stalled_preview_does_not_repeat_same_image_or_wait_forever(monkeypatch):
    worker, selected, errors = prepared_worker(monkeypatch)
    identity = BurstIdentity([.8])
    run_burst(worker, identity, producer=False)
    assert len(identity.frames) == len(selected) == 1
    assert not errors
    assert worker.metrics()["sample_latency_ms"]["total"] < 400


def test_stale_image_is_not_accepted(monkeypatch):
    worker, selected, errors = prepared_worker(monkeypatch)
    worker._captured_at = time.monotonic() - 2
    identity = BurstIdentity([.8])
    run_burst(worker, identity, producer=False)
    assert not selected and not identity.frames
    assert len(errors) == 1 and "свежего кадра" in errors[0]


@pytest.mark.parametrize("disconnect", ["generation", "unavailable", "stop"])
def test_disconnect_or_stop_discards_pre_disconnect_candidate(monkeypatch, disconnect):
    worker, selected, errors = prepared_worker(monkeypatch)

    class DisconnectIdentity(BurstIdentity):
        def enrollment_candidate(self, frame):
            result = super().enrollment_candidate(frame)
            with worker._condition:
                if disconnect == "generation":
                    worker._generation += 1
                elif disconnect == "unavailable":
                    worker._camera_available = False
                else:
                    worker.request_stop()
                worker._condition.notify_all()
            return result

    run_burst(worker, DisconnectIdentity([.8]))
    assert not selected
    assert errors == [] if disconnect == "stop" else len(errors) == 1
    assert not worker._sample_in_progress


class SharedFakeCamera:
    opens = 0
    closes = 0

    def __init__(self, *args, **kwargs):
        type(self).opens += 1
        self.sequence = 0

    def __enter__(self):
        return self

    def read(self):
        time.sleep(.005)
        self.sequence += 1
        return np.full((20, 20, 3), self.sequence % 256, dtype=np.uint8)

    def __exit__(self, *args):
        type(self).closes += 1


def test_capture_keeps_running_during_burst_without_second_camera_or_models(monkeypatch):
    monkeypatch.setattr("workplace_guard.worker.ENROLLMENT_BURST_SPACING_SECONDS", .005)
    SharedFakeCamera.opens = SharedFakeCamera.closes = 0
    entered, unblock = threading.Event(), threading.Event()

    class SlowIdentity(BurstIdentity):
        def enrollment_candidate(self, frame):
            entered.set()
            assert unblock.wait(2)
            return super().enrollment_candidate(frame)

    identity = SlowIdentity([.4, .8, .6, .7, .9, .6])
    factories = []

    def identity_factory(_):
        factories.append(identity)
        return identity

    def forbidden_pipeline(_):
        raise AssertionError("Registration must not load YOLO or tracking")

    worker = VisionWorker(defaults(), mode="enroll", camera_factory=SharedFakeCamera,
                          identity_factory=identity_factory, pipeline_factory=forbidden_pipeline)
    selected = []
    direct_signal(worker.sample_ready, selected.append)
    worker.start()
    try:
        wait_until(lambda: worker.metrics()["captured_frames"] >= 4)
        worker.request_sample()
        assert entered.wait(2)
        count = worker.metrics()["captured_frames"]
        worker.request_sample()  # a double click cannot queue another burst
        wait_until(lambda: worker.metrics()["captured_frames"] > count + 10)
        assert worker.take_frame() is not None
        assert not selected and worker.metrics()["processed_frames"] == 0
        unblock.set()
        wait_until(lambda: worker.metrics()["processed_frames"] == 1)
        time.sleep(.03)
        assert len(selected) == 1
        worker.request_sample()
        wait_until(lambda: worker.metrics()["processed_frames"] == 2)
        assert len(selected) == 2
        assert len(factories) == identity.models_loaded == 1
        assert identity.call_threads and threading.get_ident() not in identity.call_threads
        assert SharedFakeCamera.opens == 1 and SharedFakeCamera.closes == 0
    finally:
        unblock.set()
        worker.request_stop()
        assert worker.wait(3000)
    assert SharedFakeCamera.closes == 1


def test_stop_interrupts_burst_wait_without_saving_a_sample(monkeypatch):
    worker, selected, errors = prepared_worker(monkeypatch)
    monkeypatch.setattr("workplace_guard.worker.ENROLLMENT_BURST_SECONDS", 5.)
    identity = BurstIdentity([.8])
    stop = threading.Timer(.025, worker.request_stop)
    stop.start()
    try:
        run_burst(worker, identity, producer=False)
    finally:
        stop.join(1)
    assert not selected and not errors
    assert worker.metrics()["sample_latency_ms"]["total"] < 500
