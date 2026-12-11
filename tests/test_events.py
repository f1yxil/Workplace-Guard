from datetime import datetime, timedelta

import numpy as np

from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.security import SecurityDecision


def decision(state="ALERT", people=1, owner=False, confidence=.81):
    return SecurityDecision(state, "test event", people, owner, confidence, changed=True)


def test_event_store_roundtrip_filters_and_clear(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3")
    store.append("security_change", decision())
    store.append("security_change", decision("SAFE", 1, True, .92))
    rows = store.query(event_type="security_change", severity="ERROR")
    assert len(rows) == 1
    assert rows[0]["state"] == "ALERT"
    assert rows[0]["owner_present"] is False
    assert rows[0]["confidence"] == .81
    store.clear()
    assert store.query() == []


def test_event_store_rejects_reversed_date_range(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3")
    try:
        store.query(date_from="2026-02-02", date_to="2026-02-01")
    except ValueError as error:
        assert "позже" in str(error)
    else:
        raise AssertionError("reversed date range should fail")


def test_snapshot_store_writes_and_prunes_only_managed_files(tmp_path):
    snapshots = SnapshotStore(tmp_path / "snapshots")
    path = snapshots.save(np.zeros((32, 32, 3), dtype=np.uint8))
    assert path.endswith(".jpg")
    (tmp_path / "snapshots" / "keep.txt").write_text("keep", encoding="utf-8")
    # A malformed/foreign name is never touched by clear/prune.
    (tmp_path / "snapshots" / "foreign.jpg").write_bytes(b"x")
    assert snapshots.clear() == 1
    assert (tmp_path / "snapshots" / "keep.txt").exists()
    assert (tmp_path / "snapshots" / "foreign.jpg").exists()
