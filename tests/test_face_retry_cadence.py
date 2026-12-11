"""Bounded face-quality recovery cadence and fresh-frame authorization.

Faces are controlled classifier outputs. No camera, model inference, OS action
or measured biometric accuracy is involved in these sequence regressions.
"""
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.tracking import TrackedDetection
from workplace_guard.security import SecurityStateMachine


@pytest.fixture
def sequence(tmp_path):
    unit = np.eye(128, dtype=np.float32)
    profile = OwnerProfile(tmp_path / "owner")
    profile.enroll([unit[0]+.1*unit[i] for i in (1, 2, 3)])
    clock = Mock(return_value=10.)
    engine = FaceIdentity(profile, confirm_frames=4, interval_frames=1,
        interval_seconds=.3, hold_seconds=2., clock=clock,
        refine_faces=True, continuity_enabled=True, debug=True)
    owner = FaceSample((55, 20, 50, 65), unit[0], .99)
    engine.inspect = Mock(return_value=[])
    # Isolate check scheduling from ROI inference. ROI contracts have their
    # own suite, while this retains the production temporal/continuity logic.
    engine._refine_person_faces = Mock(side_effect=lambda frame, tracks, samples, *, single_person_scene: samples)
    frame = np.full((260, 320, 3), (190, 60, 20), dtype=np.uint8)
    body = TrackedDetection(1, Detection((20, 10, 160, 220), .9), "confirmed", "test", True)

    def step(at, faces=None, *, captured_at=None, track=None, generation=0):
        clock.return_value = at
        engine.inspect.return_value = [] if faces is None else faces
        return engine.update(frame, [track or body], captured_at=at if captured_at is None else captured_at,
                             camera_generation=generation)[0]

    return engine, step, owner, body


@pytest.mark.parametrize("outcome", ["missing", "blur", "occluded"])
def test_missing_poor_and_occluded_faces_retry_on_new_frame_at_quarter_second(sequence, outcome):
    engine, step, owner, _ = sequence
    faces = [] if outcome == "missing" else [replace(owner, embedding=None,
        quality_reason="face_blurred" if outcome == "blur" else "eye_region_not_visible",
        quality_outcome="LOW_QUALITY" if outcome == "blur" else "OCCLUDED")]
    step(10., faces)
    assert engine.inspect.call_count == 1
    for at in (10.1, 10.2, 10.249):
        step(at, faces)
        assert engine.inspect.call_count == 1
    retried = step(10.25, faces)
    assert engine.inspect.call_count == 2
    assert retried.debug["quality_retry"] is True
    assert retried.evidence["owner_votes"] == 0


def test_retry_never_checks_more_often_than_four_per_second_at_normal_cadence(sequence):
    engine, step, _, _ = sequence
    checked = []
    for index in range(101):
        at = 10.+index*.01
        previous = engine.inspect.call_count
        step(at)
        if engine.inspect.call_count != previous:
            checked.append(at)
    assert len(checked) == 5  # Initial check + four intervals over one second.
    assert all(b-a >= .25-1e-9 for a, b in zip(checked, checked[1:]))
    assert engine.threshold == .45 and engine.hold_seconds == 2.


def test_positive_starts_short_burst_then_confirmation_restores_normal_interval(sequence):
    engine, step, owner, _ = sequence
    step(10.)
    recovered = step(10.25, [owner])
    assert engine.inspect.call_count == 2 and recovered.debug["quality_retry"]
    for votes, at in enumerate((10.38, 10.51, 10.64), start=2):
        result = step(at, [owner])
        assert result.evidence["owner_votes"] == votes
        assert (result.status == "owner") == (votes == 4)
        assert result.debug["quality_retry"] is False
    assert engine.inspect.call_count == 5
    step(10.89, [owner])
    assert engine.inspect.call_count == 5
    ordinary = step(10.9401, [owner])
    assert engine.inspect.call_count == 6 and ordinary.status == "owner"


def test_disabled_refinement_preserves_old_cadence_after_missing_face(sequence):
    engine, step, _, _ = sequence
    engine.refine_faces = False
    step(10.)
    step(10.25)
    assert engine.inspect.call_count == 1
    step(10.3001)
    assert engine.inspect.call_count == 2
    engine._refine_person_faces.assert_not_called()


def test_valid_uncertain_similarity_is_not_treated_as_face_quality_failure(sequence):
    engine, step, owner, _ = sequence
    # A valid low score with no qualified negative permission is uncertainty,
    # not an excuse to repeatedly run recovery on the same appearance.
    unrelated = replace(owner, embedding=np.eye(128, dtype=np.float32)[100],
        negative_evidence_allowed=False)
    current = step(10., [unrelated])
    assert current.evidence["outcome"] == "uncertain_match"
    step(10.25, [unrelated])
    assert engine.inspect.call_count == 1
    step(10.3001, [unrelated])
    assert engine.inspect.call_count == 2


def test_quality_retry_does_not_add_votes_on_frames_before_check_is_due(sequence):
    engine, step, owner, _ = sequence
    step(10.)
    first = step(10.25, [owner])
    assert first.evidence["owner_votes"] == 1
    for at in (10.3, 10.35, 10.3699):
        result = step(at, [owner])
        assert result.evidence["owner_votes"] == 1
        assert result.status != "owner"
    assert engine.inspect.call_count == 2
    second = step(10.3701, [owner])
    assert second.evidence["owner_votes"] == 2 and second.status != "owner"
    assert engine.inspect.call_count == 3


def test_repeated_quality_retries_do_not_extend_confirmed_owner_deadline(sequence):
    engine, step, owner, _ = sequence
    for index in range(4):
        result = step(10.+index*.31, [owner])
    assert result.status == "owner"
    face_at = result.evidence["biometric_at"]
    for index in range(1, 10):
        at = 10.93+index*.2501
        result = step(at)
        if at-face_at >= 2.:
            assert result.status == "unknown"
        assert result.status != "stranger"
        assert not result.evidence["biometric_new"]
    assert result.ever_owner_confirmed
    assert result.evidence["owner_votes"] == 0
    assert engine.threshold == .45 and engine.hold_seconds == 2.


def test_new_track_during_recovery_cannot_inherit_old_owner_in_same_pixels(sequence):
    _, step, owner, body = sequence
    for index in range(4):
        old = step(10.+index*.31, [owner])
    assert old.status == "owner"
    new = step(11.24, track=replace(body, track_id=2))
    assert new.status == "unknown" and not new.ever_owner_confirmed
    assert new.identity_epoch != old.identity_epoch
    assert new.evidence["owner_votes"] == 0
    assert new.owner_basis != "OWNER_TRACK_CONTINUITY"
    for index in range(1, 6):
        new = step(11.24+index*.2501, track=replace(body, track_id=2))
        assert new.status != "owner"


def test_duplicate_old_camera_frames_cannot_supply_three_votes_before_one_fresh_face(sequence):
    engine, step, owner, _ = sequence
    for at in (10., 10.31, 10.62):
        result = step(at, [owner], captured_at=10.)
        assert result.status != "owner"
    # A new person must earn four independent observations, not use old votes
    # collected from repeated paints of one camera frame plus one fresh score.
    fresh = step(10.93, [owner])
    assert fresh.status != "owner"
    assert fresh.evidence["owner_votes"] <= 1


@pytest.mark.parametrize("disruption", ["duplicate", "stale", "association"])
def test_hard_veto_erases_candidate_votes_then_requires_four_new_fresh_checks(sequence, disruption):
    _, step, owner, _ = sequence
    for at in (10., 10.31, 10.62):
        before = step(at, [owner])
    assert before.evidence["owner_votes"] == 3 and before.status == "unknown"
    if disruption == "association":
        second = replace(owner, box=(95, 30, 45, 60))
        rejected = step(10.93, [owner, second])
    else:
        rejected = step(10.93, [owner], captured_at=10.62 if disruption == "duplicate" else 9.)
    assert rejected.status == "unknown"
    assert rejected.evidence["owner_votes"] == 0
    # A provisional fourth score on an invalid camera frame cannot give a
    # never-confirmed person the historical-owner security exemption either.
    assert not rejected.ever_owner_confirmed
    for index in range(4):
        current = step(11.24+index*.31, [owner])
        assert current.evidence["owner_votes"] == index+1
        assert (current.status == "owner") is (index == 3)


def test_hard_veto_retains_only_a_previously_valid_owners_provenance(sequence):
    _, step, owner, _ = sequence
    for index in range(4):
        original = step(10.+index*.31, [owner])
    assert original.status == "owner" and original.ever_owner_confirmed
    revoked = step(11.24, [owner], captured_at=10.93)
    assert revoked.status == "unknown" and revoked.ever_owner_confirmed
    assert revoked.evidence["owner_votes"] == 0
    for index in range(4):
        restored = step(11.55+index*.31, [owner])
        assert (restored.status == "owner") is (index == 3)


@pytest.mark.parametrize("generation", [0, 1])
@pytest.mark.parametrize("disruption", ["duplicate", "stale"])
def test_invalid_third_negative_frame_cannot_create_nonowner_epoch_or_alert(sequence, generation, disruption):
    engine, step, owner, body = sequence
    stranger = replace(owner, embedding=np.roll(owner.embedding, 64), negative_evidence_allowed=True)
    security = SecurityStateMachine(confirm_frames=1, clock=engine.clock)
    for at in (10., 10.31):
        previous = step(at, [stranger], generation=generation)
    assert previous.status != "stranger" and previous.evidence["consecutive_mismatches"] == 2
    calls = engine.inspect.call_count
    rejected = step(10.62, [stranger], generation=generation,
                    captured_at=10.31 if disruption == "duplicate" else 9.)
    assert engine.inspect.call_count == calls
    assert rejected.status == "unknown" and rejected.identity_epoch == previous.identity_epoch
    assert rejected.evidence["non_owner_votes"] == 0
    assert security.update([body], [rejected]).state != "ALERT"
    for index in range(3):
        current = step(10.93+index*.31, [stranger], generation=generation)
        assert (current.status == "stranger") is (index == 2)
    assert security.update([body], [current]).state == "ALERT"


def test_changed_camera_generation_needs_its_own_four_fresh_owner_checks(sequence):
    _, step, owner, _ = sequence
    for index in range(4):
        old = step(10.+index*.31, [owner])
    assert old.status == "owner"
    for index in range(4):
        new = step(11.24+index*.31, [owner], generation=1)
        assert new.identity_epoch != old.identity_epoch
        assert (new.status == "owner") is (index == 3)

