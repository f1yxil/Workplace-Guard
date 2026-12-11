"""Startup telemetry must describe measured work, not pending identity states."""

from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt

from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker
import workplace_guard.worker as worker_module


@pytest.fixture
def timed_worker(monkeypatch):
    clock = [100.]
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    worker = VisionWorker(defaults())
    worker._resources = SimpleNamespace(sample=lambda: {})
    return worker, clock


def test_startup_origin_includes_permission_and_handoff_wait(timed_worker):
    worker, clock = timed_worker
    clock[0] = 104.
    worker.set_startup_origin(98.)
    assert worker._startup_at == 98.
    assert worker._startup_timings == {"user_action_seconds": 0., "worker_constructed_seconds": 6.}
    clock[0] = 106.
    worker._startup_stage("first_preview_frame_seconds")
    report = worker.metrics()
    assert report["startup_timings"]["first_preview_frame_seconds"] == 8.
    assert report["startup_timing_scope"] == "explicit_gui_action_including_permission_and_handoff_wait"


@pytest.mark.parametrize("origin", [-1., 101., float("nan"), float("inf"),
                                    float("-inf"), True, False, "99", None])
def test_invalid_startup_origin_preserves_existing_clock(timed_worker, origin):
    worker, _ = timed_worker
    previous = (worker._startup_at, worker._startup_scope, dict(worker._startup_timings))
    with pytest.raises(ValueError, match="Startup origin"):
        worker.set_startup_origin(origin)
    assert (worker._startup_at, worker._startup_scope, worker._startup_timings) == previous


def test_running_worker_cannot_change_startup_origin(timed_worker, monkeypatch):
    worker, _ = timed_worker
    monkeypatch.setattr(worker, "isRunning", lambda: True)
    with pytest.raises(ValueError, match="before the worker starts"):
        worker.set_startup_origin(99.)


def analysis(*, identity=None, tracks=(), state="UNKNOWN", confirmed=False):
    return SimpleNamespace(identities=[] if identity is None else [identity], tracks=list(tracks),
                           status={"state": state, "protection_observation": {"confirmed": confirmed}})


@pytest.mark.parametrize("checks,checked_at", [(0, None), (0, 100.), (1, None)])
def test_pending_identity_does_not_claim_first_identity_check(timed_worker, checks, checked_at):
    worker, clock = timed_worker
    clock[0] = 101.
    worker._record_initial_analysis(analysis(identity=SimpleNamespace(
        identity_checks=checks, checked_at=checked_at, status="unknown")))
    assert worker._startup_timings["first_analysis_result_seconds"] == 1.
    assert "first_identity_check_seconds" not in worker._startup_timings
    assert "first_owner_face_confirmation_seconds" not in worker._startup_timings
    assert "first_settled_security_decision_seconds" not in worker._startup_timings


def test_real_failed_face_check_is_measured_without_owner_confirmation(timed_worker):
    worker, clock = timed_worker
    clock[0] = 102.
    worker._record_initial_analysis(analysis(identity=SimpleNamespace(
        identity_checks=1, checked_at=102., status="unknown", outcome="FACE_NOT_FOUND")))
    assert worker._startup_timings["first_identity_check_seconds"] == 2.
    assert "first_owner_face_confirmation_seconds" not in worker._startup_timings


def test_analysis_milestones_are_distinct_and_recorded_once(timed_worker):
    worker, clock = timed_worker
    clock[0] = 101.
    worker._record_initial_analysis(analysis())
    clock[0] = 102.
    worker._record_initial_analysis(analysis(
        identity=SimpleNamespace(identity_checks=1, checked_at=102., status="owner_tracked",
                                 owner_basis="OWNER_TRACK_CONTINUITY"),
        tracks=[SimpleNamespace(visible=True, state="confirmed")], state="OWNER_TRACKED"))
    assert "first_owner_face_confirmation_seconds" not in worker._startup_timings
    assert "first_settled_security_decision_seconds" not in worker._startup_timings
    clock[0] = 103.
    worker._record_initial_analysis(analysis(
        identity=SimpleNamespace(identity_checks=4, checked_at=103., status="owner",
                                 owner_basis="OWNER_FACE_CONFIRMED"), state="SAFE", confirmed=True))
    expected = {"first_analysis_result_seconds": 1., "first_identity_check_seconds": 2.,
                "first_confirmed_person_seconds": 2., "first_owner_face_confirmation_seconds": 3.,
                "first_settled_security_decision_seconds": 3.}
    assert worker._startup_timings == expected
    clock[0] = 110.
    worker._record_initial_analysis(analysis(state="SAFE", confirmed=True))
    assert worker._startup_timings == expected


@pytest.mark.parametrize("state,confirmed", [("UNKNOWN", True), ("SAFE", False),
                                             ("OWNER_TRACKED", True), ("ALERT", False)])
def test_provisional_result_is_not_settled_security(timed_worker, state, confirmed):
    worker, _ = timed_worker
    worker._record_initial_analysis(analysis(state=state, confirmed=confirmed))
    assert "first_settled_security_decision_seconds" not in worker._startup_timings


def test_first_raw_yolo_completion_precedes_identity_and_fires_once(tmp_path):
    order = []

    class Detector:
        def detect(self, frame):
            order.append("detector completed")
            return []

    class Tracker:
        def update(self, frame, detections):
            order.append("tracking")
            return []

    class Identity:
        def update(self, frame, tracks):
            order.append("identity")
            return []

    pipeline = MonitoringPipeline(defaults() | {"snapshots_enabled": False, "pose_enabled": False},
                                  detector=Detector(), tracker=Tracker(), identity=Identity(),
                                  events=EventStore(tmp_path / "events.sqlite3"),
                                  snapshots=SnapshotStore(tmp_path / "snapshots"))
    pipeline.stage_observer = order.append
    frame = np.zeros((32, 32, 3), np.uint8)
    try:
        pipeline.frame_is_current = lambda: False
        assert pipeline.process(frame, draw=False).status == {}
        assert order == []
        pipeline.frame_is_current = lambda: True
        pipeline.process(frame, draw=False)
        assert order == ["detector completed", "first_yolo_result", "tracking", "identity"]
        pipeline.process(frame, draw=False)
        assert order.count("first_yolo_result") == 1
        assert order.count("identity") == 2
    finally:
        pipeline.close()


@pytest.mark.parametrize("invalidation_site", ["during_service", "final_commit"])
def test_stale_generation_cannot_publish_or_count_analysis(monkeypatch, invalidation_site):
    """A delayed owner/event result must not cross a camera generation boundary."""
    entered, release_first, entered_again, release_second = (threading.Event() for _ in range(4))
    signals, events = [], []
    state = {"calls": 0, "first_result_returned": False, "post_result_checks": 0}

    class Camera:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            time.sleep(.005)
            return np.zeros((8, 8, 3), np.uint8)

    class Pipeline:
        def reset_observations(self):
            pass

        def process(self, frame, *, draw=False):
            state["calls"] += 1
            if state["calls"] == 1:
                entered.set()
                assert release_first.wait(3)
                state["first_result_returned"] = True
            else:
                state["first_result_returned"] = False
                entered_again.set()
                assert release_second.wait(3)
            return SimpleNamespace(
                frame=frame, warnings=[],
                status={"state": "SAFE", "protection_observation": {"confirmed": True}},
                event={"id": "stale-event"},
                tracks=[SimpleNamespace(visible=True, state="confirmed")],
                identities=[SimpleNamespace(identity_checks=4, checked_at=time.monotonic(),
                                             owner_basis="OWNER_FACE_CONFIRMED", status="owner")])

    worker = VisionWorker(defaults() | {"adaptive_performance": False},
                          camera_factory=lambda **kwargs: Camera(),
                          pipeline_factory=lambda settings: Pipeline())
    worker.result_ready.connect(signals.append, Qt.ConnectionType.DirectConnection)
    worker.event_ready.connect(events.append, Qt.ConnectionType.DirectConnection)
    if invalidation_site == "final_commit":
        original = worker._analysis_frame_current

        def invalidate_between_validation_and_commit(generation, captured_at):
            if state["first_result_returned"]:
                state["post_result_checks"] += 1
                if state["post_result_checks"] == 2:
                    with worker._condition:
                        worker._generation += 1
            return original(generation, captured_at)

        monkeypatch.setattr(worker, "_analysis_frame_current", invalidate_between_validation_and_commit)
    worker.start()
    try:
        assert entered.wait(3)
        if invalidation_site == "during_service":
            with worker._condition:
                worker._generation += 1
        release_first.set()
        # A second call proves the first returned and the worker advanced past
        # its publication path. Hold it so no fresh result affects assertions.
        assert entered_again.wait(3)
        report = worker.metrics()
        assert report["processed_frames"] == 0
        assert signals == events == []
        forbidden = {"first_analysis_result_seconds", "first_identity_check_seconds",
                     "first_owner_face_confirmation_seconds", "first_confirmed_person_seconds",
                     "first_security_decision_seconds", "first_settled_security_decision_seconds"}
        assert not forbidden.intersection(report["startup_timings"])
        if invalidation_site == "final_commit":
            assert state["post_result_checks"] == 2
    finally:
        worker.request_stop()
        release_first.set()
        release_second.set()
        assert worker.wait(3000)
def test_notification_current_requires_live_camera_generation_and_latest_decision():
    from datetime import datetime
    from dataclasses import replace
    import time
    from workplace_guard.notifications import NotificationObservation

    worker = VisionWorker(defaults())
    observed_at = time.monotonic()
    observation = NotificationObservation("session", 2, 7, observed_at, "episode", "WARNING",
                                         "ADDITIONAL_PERSON", ((1, 2), (2, 3)), "Два человека",
                                         datetime.now().astimezone())
    worker._camera_available = True
    worker._generation = 2
    worker._notification_observation = observation
    assert worker.notification_current(observation)
    assert not worker.notification_current(replace(observation, session="previous-session"))
    worker._generation = 3
    assert not worker.notification_current(observation)
    worker._generation = 2
    worker._notification_observation = None
    assert not worker.notification_current(observation)
