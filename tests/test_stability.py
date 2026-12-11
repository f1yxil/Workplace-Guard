import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workplace_guard.events import EventStore, IncidentRecorder
from workplace_guard.identity import FaceIdentity, FaceSample, IdentityError, OwnerProfile
from workplace_guard.performance import AdaptivePolicy, Timings
from workplace_guard.security import SecurityDecision
from workplace_guard.session import SessionGuard


def _decision(state, people=1, confidence=.8, changed=True):
    return SecurityDecision(state, "test", people, True if state in {"SAFE", "WARNING"} else False, confidence, changed)


def _vectors():
    base = np.zeros(128, dtype=np.float32)
    base[0] = 1
    return [base + np.eye(128, dtype=np.float32)[i + 1] * .1 for i in range(3)]


def test_incident_recorder_deduplicates_and_closes(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3")
    clock = iter([0., 1., 2., 3., 4., 5.])
    recorder = IncidentRecorder(store, lambda: next(clock))
    assert recorder.observe(_decision("ALERT"))["state"] == "ALERT"
    assert recorder.observe(_decision("ALERT", changed=False)) is None
    recorder.observe(_decision("NO_PERSON", people=0))
    rows = store.query(event_type="incident")
    assert len(rows) == 1
    assert rows[0]["ended_at"]
    assert rows[0]["duration_seconds"] is not None


def test_event_csv_excludes_snapshot_and_formula_safe(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3")
    store.append("=unsafe", _decision("UNKNOWN", confidence=None), snapshot_path="private.jpg")
    destination = tmp_path / "events.csv"
    assert store.export_csv(destination) == 1
    text = destination.read_text(encoding="utf-8-sig")
    assert "private.jpg" not in text
    assert "'=unsafe" in text


def test_interrupted_incidents_are_recovered(tmp_path):
    store = EventStore(tmp_path / "events.sqlite3")
    store.append("incident", _decision("ALERT"))
    store.recover_interrupted()
    row = store.query(event_type="incident")[0]
    assert row["ended_at"] and "некорректно" in row["resolution"]


def test_profile_calibration_metadata_and_sample_removal(tmp_path):
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll(_vectors())
    metadata = profile.metadata()
    assert .3 <= metadata["threshold"] <= .8
    assert metadata["sample_count"] == 3
    with pytest.raises(IdentityError, match="от 3 до 20"):
        profile.remove_sample(0)


@pytest.mark.parametrize("frame, box, message", [
    (np.full((100, 100, 3), 128, dtype=np.uint8), (0, 0, 20, 20), "слишком маленькое"),
    (np.full((100, 100, 3), 20, dtype=np.uint8), (0, 0, 50, 50), "Слишком темно"),
])
def test_enrollment_quality_rejects_bad_samples(frame, box, message):
    sample = FaceSample(box, np.ones(128, dtype=np.float32))
    with pytest.raises(IdentityError, match=message):
        FaceIdentity.check_enrollment_quality(frame, sample)


def test_adaptive_policy_increases_then_recovers():
    policy = AdaptivePolicy(base_stride=3, max_fps=10)
    for _ in range(25):
        policy.observe(.2)
    assert policy.level == 3 and policy.stride == 6
    for _ in range(100):
        policy.observe(.01)
    assert policy.level < 3


def test_timings_report_has_bounded_summary():
    timings = Timings()
    with timings.measure("camera"):
        time.sleep(.001)
    report = timings.report()
    assert report["camera"]["samples"] == 1
    assert report["camera"]["mean_ms"] > 0


def test_session_guard_releases_and_cleans_marker(tmp_path):
    first = SessionGuard(tmp_path)
    marker = tmp_path / "session.json"
    assert marker.exists() and first.session_id
    with pytest.raises(RuntimeError, match="уже запущен"):
        SessionGuard(tmp_path)
    first.close()
    assert not marker.exists()
    second = SessionGuard(tmp_path)
    second.close()


def test_session_guard_removes_only_known_temporary_files(tmp_path):
    (tmp_path / ".settings.json.a.tmp").write_text("x")
    (tmp_path / "keep.tmp").write_text("x")
    owner = tmp_path / "owner"
    owner.mkdir()
    (owner / ".profile-1.tmp").write_text("x")
    guard = SessionGuard(tmp_path)
    assert not (tmp_path / ".settings.json.a.tmp").exists()
    assert not (owner / ".profile-1.tmp").exists()
    assert (tmp_path / "keep.tmp").exists()
    guard.close()
