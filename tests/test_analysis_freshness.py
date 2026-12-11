"""A slow warmup must not feed an old person/face into authorization history."""
from unittest.mock import Mock
import numpy as np
import pytest

from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.settings import defaults
from workplace_guard.worker import VisionWorker


@pytest.mark.parametrize("stage", ["before_detection", "after_detection", "after_pose", "after_identity"])
def test_expired_frame_stops_at_stage_boundary_without_event(tmp_path, stage):
    detector, tracker, identity = Mock(), Mock(), Mock()
    detector.detect.return_value = []
    tracker.update.return_value = []
    identity.update.return_value = []
    store = EventStore(tmp_path / "events.sqlite3")
    pipeline = MonitoringPipeline(defaults(), detector=detector, tracker=tracker, identity=identity,
        events=store, snapshots=SnapshotStore(tmp_path / "snapshots"))
    boundaries = ["before_detection", "after_detection", "after_pose", "after_identity"]
    index = boundaries.index(stage)
    pipeline.frame_is_current = Mock(side_effect=[True] * index + [False])
    result = pipeline.process(np.zeros((40, 40, 3), dtype=np.uint8), draw=False)
    assert result.status == {} and result.event is None
    assert not store.query()
    assert detector.detect.call_count == int(index > 0)
    assert tracker.update.call_count == int(index > 1)
    assert identity.update.call_count == int(index > 2)
    if stage == "after_identity":
        identity.reset.assert_called_once()
        tracker.reset.assert_called_once()
    else:
        identity.reset.assert_not_called()
    pipeline.close()


@pytest.mark.parametrize("captured,generation,available,expected", [
    (99., 3, True, True), (98.49, 3, True, False),
    (100.1, 3, True, False), (99., 2, True, False), (99., 3, False, False),
])
def test_worker_freshness_includes_real_capture_age(monkeypatch, captured, generation, available, expected):
    monkeypatch.setattr("workplace_guard.worker.time.monotonic", lambda: 100.)
    worker = VisionWorker(defaults())
    worker._generation = 3
    worker._camera_available = available
    assert worker._analysis_frame_current(generation, captured) is expected
    worker.request_stop()
    assert not worker._analysis_frame_current(3, 99.)
