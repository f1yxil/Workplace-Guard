from unittest.mock import Mock
import numpy as np
from workplace_guard.detection import Detection
from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.identity import IdentityResult
from workplace_guard.pipeline import MonitoringPipeline
from workplace_guard.settings import defaults
from workplace_guard.tracking import TrackedDetection


def test_sustained_continuity_and_revalidation_are_deduplicated_metadata_events(tmp_path):
    clock = Mock(return_value=10.)
    detection = Detection((0, 0, 100, 150), .9)
    track = TrackedDetection(1, detection, "confirmed", "test", True)
    detector, tracker, identity = Mock(), Mock(), Mock()
    detector.detect.return_value = [detection]
    tracker.update.return_value = [track]
    identity.update.return_value = [IdentityResult(1, "owner", .8, "test", owner_basis="OWNER_TRACK_CONTINUITY")]
    store = EventStore(tmp_path / "events.sqlite3")
    pipeline = MonitoringPipeline(defaults() | {"security_confirm_frames": 1}, detector=detector,
        tracker=tracker, identity=identity, events=store, snapshots=SnapshotStore(tmp_path / "snapshots"), clock=clock)
    frame = np.zeros((180, 120, 3), dtype=np.uint8)
    try:
        for at in (10., 10.25, 10.5):
            clock.return_value = at
            pipeline.process(frame, draw=False)
        assert not store.query(event_type="identity_continuity")
        for at in (11., 11.1, 11.2, 11.3):
            clock.return_value = at
            pipeline.process(frame, draw=False)
        rows = store.query(event_type="identity_continuity")
        assert len(rows) == 1 and "нового подтверждения лица нет" in rows[0]["reason"]
        assert rows[0]["snapshot_path"] is None and rows[0]["confidence"] is None
        identity.update.return_value = [IdentityResult(1, "owner", .8, "test", owner_basis="OWNER_FACE_CONFIRMED")]
        clock.return_value = 12.
        pipeline.process(frame, draw=False)
        rows = store.query(event_type="identity_continuity")
        assert len(rows) == 2 and "повторно подтверждён" in rows[0]["reason"]
    finally:
        pipeline.close()
