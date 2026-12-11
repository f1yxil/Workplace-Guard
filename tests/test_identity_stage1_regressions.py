"""Stage-one regressions for fresh identity evidence and bounded hysteresis.

No camera, OS lock, private face image or biometric profile is used here.
"""

from types import SimpleNamespace

import pytest

from workplace_guard.detection import Detection
from workplace_guard.identity_temporal import TemporalIdentity
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection


def _owner(machine):
    for index in range(5):
        state = machine.observe("owner_match", .65, now=index * .25)
    assert state["state"] == "CONFIRMED_OWNER"
    return 1.


def _non_owner(machine):
    for index in range(3):
        state = machine.observe("strong_non_owner_match", .1, now=index * .25)
    assert state["state"] == "CONFIRMED_NON_OWNER"
    return .5


def test_expired_mismatches_cannot_accumulate_into_a_non_owner_confirmation():
    machine = TemporalIdentity(max_history_age=3.)
    for now in (0., 2.9, 5.8, 8.7):
        result = machine.observe("strong_non_owner_match", .1, now=now)
        assert result["status"] == "unknown"
        assert result["consecutive_mismatches"] <= result["mismatch_count"] <= 2
    # A genuinely fresh sequence still confirms the non-owner promptly.
    for now in (8.9, 9.1):
        result = machine.observe("strong_non_owner_match", .1, now=now)
    assert result["state"] == "CONFIRMED_NON_OWNER"
    assert result["consecutive_mismatches"] == 3


@pytest.mark.parametrize("last_at, confirmed", [(3., True), (3.0001, False)])
def test_mismatch_window_boundary_requires_all_three_current_results(last_at, confirmed):
    machine = TemporalIdentity(max_history_age=3.)
    machine.observe("strong_non_owner_match", .1, now=0.)
    machine.observe("strong_non_owner_match", .1, now=1.5)
    state = machine.observe("strong_non_owner_match", .1, now=last_at)
    assert (state["state"] == "CONFIRMED_NON_OWNER") is confirmed
    assert state["consecutive_mismatches"] == (3 if confirmed else 2)


def test_snapshot_expires_mismatch_run_without_creating_another_face_vote():
    machine = TemporalIdentity(max_history_age=3.)
    machine.observe("strong_non_owner_match", .1, now=0.)
    machine.observe("strong_non_owner_match", .1, now=1.)
    state = machine.snapshot(3.01)
    assert state["consecutive_mismatches"] == state["mismatch_count"] == 1
    assert state["identity_checks"] == 2


def test_one_owner_outlier_does_not_erase_a_confirmed_non_owner():
    machine = TemporalIdentity()
    now = _non_owner(machine)
    result = machine.observe("owner_match", .65, now=now + .25)
    assert result["state"] == "CONFIRMED_NON_OWNER"
    assert result["owner_matches"] == 1
    assert result["ever_owner_confirmed"] is False
    assert result["last_confirmed_identity"] == "CONFIRMED_NON_OWNER"


def test_non_owner_changes_to_owner_only_after_four_fresh_owner_results():
    machine = TemporalIdentity()
    now = _non_owner(machine)
    states = [machine.observe("owner_match", .65, now=now + index * .25)["state"]
              for index in range(1, 5)]
    assert states == ["CONFIRMED_NON_OWNER"] * 3 + ["CONFIRMED_OWNER"]


def test_non_owner_hold_is_not_extended_by_owner_outlier_or_bad_quality():
    machine = TemporalIdentity()
    now = _non_owner(machine)
    machine.observe("owner_match", .65, now=now + .25)
    machine.observe("face_occluded", now=now + 1.5)
    assert machine.snapshot(now + 1.99)["state"] == "CONFIRMED_NON_OWNER"
    expired = machine.snapshot(now + 2.)
    assert expired["state"] == "UNKNOWN"
    assert expired["history_size"] == 0
    assert not expired["ever_owner_confirmed"]
    assert machine.observe("owner_match", .65, now=now + 2.01)["state"] == "CANDIDATE_OWNER"


@pytest.mark.parametrize("poor", ["face_not_found", "low_quality_face", "face_occluded", "association_uncertain"])
def test_owner_quality_failure_expires_to_unknown_never_to_non_owner(poor):
    machine = TemporalIdentity()
    now = _owner(machine)
    for index in range(1, 25):
        state = machine.observe(poor, .01, now=now + index * .25)
        assert state["status"] != "stranger"
        assert state["mismatch_count"] == state["consecutive_mismatches"] == 0
        assert state["ever_owner_confirmed"]
    assert state["state"] == "UNKNOWN"
    for index in range(1, 5):
        state = machine.observe("owner_match", .65, now=7 + index * .25)
    assert state["state"] == "CONFIRMED_OWNER"


def test_quality_failure_breaks_the_consecutive_non_owner_sequence():
    machine = TemporalIdentity()
    now = _owner(machine)
    for index in (1, 2):
        assert machine.observe("strong_non_owner_match", .1, now=now + index * .1)["status"] == "owner"
    assert machine.observe("low_quality_face", .01, now=now + .3)["consecutive_mismatches"] == 0
    for index in (4, 5):
        state = machine.observe("strong_non_owner_match", .1, now=now + index * .1)
        assert state["status"] == "owner"
    state = machine.observe("strong_non_owner_match", .1, now=now + .6)
    assert state["status"] == "stranger"
    assert not state["ever_owner_confirmed"]


def test_independent_new_track_cannot_inherit_any_owner_hold_or_votes():
    previous = TemporalIdentity()
    now = _owner(previous)
    newcomer = TemporalIdentity()
    state = newcomer.observe("face_not_found", now=now + .25)
    assert state["status"] == "unknown"
    assert not state["ever_owner_confirmed"]
    assert state["owner_matches"] == state["hold_remaining"] == 0
    assert previous.snapshot(now + .25)["status"] == "owner"


def test_confirmed_non_owner_and_single_owner_outlier_keep_security_alert_stable():
    machine = TemporalIdentity()
    now = _non_owner(machine)
    at = [.5]
    security = SecurityStateMachine(confirm_frames=1, clock=lambda: at[0])
    person = TrackedDetection(1, Detection((0, 0, 100, 160), .9), "confirmed", "test", True)
    def update(result):
        identity = SimpleNamespace(track_id=1, status=result["status"],
                                   ever_owner_confirmed=result["ever_owner_confirmed"])
        return security.update([person], [identity])
    assert update(machine.snapshot(at[0])).state == "ALERT"
    at[0] = now + .25
    state = machine.observe("owner_match", .65, now=at[0])
    assert update(state).state == "ALERT"
    at[0] = now + .5
    state = machine.observe("strong_non_owner_match", .1, now=at[0])
    assert update(state).state == "ALERT"
