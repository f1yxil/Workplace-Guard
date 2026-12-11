from types import SimpleNamespace

import pytest

from workplace_guard.detection import Detection
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection


def track(track_id=1, state="confirmed", visible=True, score=0.8):
    return TrackedDetection(track_id, Detection((20, 30, 100, 120), score), state, "test", visible)


def identity(track_id=1, status="owner"):
    return SimpleNamespace(track_id=track_id, status=status, confidence=0.8)


@pytest.mark.parametrize(("tracks", "identities", "state", "owner"), [
    ([track()], [identity()], "SAFE", True),
    ([track(), track(2)], [identity(), identity(2, "stranger")], "WARNING", True),
    ([track(), track(2)], [identity(), identity(2, "unknown")], "WARNING", True),
    ([track()], [identity(status="stranger")], "ALERT", False),
    ([track(), track(2)], [identity(status="stranger")], "ALERT", False),
    ([], [], "NO_PERSON", False),
    ([track(state="candidate")], [], "UNKNOWN", None),
    ([track(state="lost", visible=False)], [], "NO_PERSON", False),
    ([track()], [], "UNKNOWN", None),
    ([track()], [identity(status="unknown")], "UNKNOWN", None),
    ([track(visible=False)], [identity()], "UNKNOWN", None),
])
def test_security_classification(tracks, identities, state, owner):
    result = SecurityStateMachine(confirm_frames=1).update(tracks, identities)
    assert result.state == state
    assert result.owner_present is owner
    assert result.people_count == sum(t.state == "confirmed" and t.visible for t in tracks)
    assert result.reason


def test_initial_safe_requires_multiple_consecutive_frames():
    machine = SecurityStateMachine(3)
    first = machine.update([track()], [identity()])
    second = machine.update([track()], [identity()])
    third = machine.update([track()], [identity()])
    assert [first.state, second.state, third.state] == ["UNKNOWN", "UNKNOWN", "SAFE"]
    assert [first.changed, second.changed, third.changed] == [False, False, True]
    assert not machine.update([track()], [identity()]).changed


def test_invisible_retained_second_track_cannot_finish_warning_confirmation():
    machine = SecurityStateMachine(3)
    for _ in range(3):
        assert machine.update([track()], [identity()]).people_count == 1
    second = [identity(), identity(2, "unknown")]
    pending = machine.update([track(), track(2)], second)
    assert pending.state == "WARNING" and not pending.settled
    for _ in range(3):
        current = machine.update([track(), track(2, visible=False)], second)
        assert current.state == "SAFE" and current.people_count == 1 and not current.changed


def test_unrelated_second_track_cannot_finish_another_tracks_warning_confirmation():
    machine = SecurityStateMachine(3)
    for _ in range(3):
        machine.update([track()], [identity()])
    for identifier in (2, 2, 3):
        pending = machine.update([track(), track(identifier)], [identity(), identity(identifier, "unknown")])
        assert not pending.settled
    assert not machine.update([track(), track(3)], [identity(), identity(3, "unknown")]).settled
    final = machine.update([track(), track(3)], [identity(), identity(3, "unknown")])
    assert final.changed and final.settled and final.state == "WARNING"


def test_single_outlier_cannot_trigger_alert_or_keep_stale_safe():
    machine = SecurityStateMachine(2)
    machine.update([track()], [identity()])
    assert machine.update([track()], [identity()]).state == "SAFE"
    outlier = machine.update([track()], [identity(status="stranger")])
    assert outlier.state == "UNKNOWN"
    assert not outlier.changed
    returned = machine.update([track()], [identity()])
    assert returned.state == "SAFE"
    assert not returned.changed


def test_interrupted_confirmation_restarts_counter():
    machine = SecurityStateMachine(3)
    stranger = [identity(status="stranger")]
    machine.update([track()], stranger)
    machine.update([track()], stranger)
    machine.update([], [])
    assert machine.update([track()], stranger).state == "UNKNOWN"
    assert machine.update([track()], stranger).state == "UNKNOWN"
    final = machine.update([track()], stranger)
    assert final.state == "ALERT" and final.changed


def test_alert_clear_requires_confirmation_and_is_one_event():
    machine = SecurityStateMachine(2)
    stranger = [identity(status="stranger")]
    machine.update([track()], stranger)
    assert machine.update([track()], stranger).changed
    pending = machine.update([], [])
    assert pending.state == "ALERT" and not pending.changed
    final = machine.update([], [])
    assert final.state == "NO_PERSON" and final.changed
    assert not machine.update([], []).changed


def test_reset_discards_previous_safe_and_pending_state():
    machine = SecurityStateMachine(2)
    machine.update([track()], [identity()])
    machine.update([track()], [identity()])
    machine.reset()
    assert machine.update([track()], [identity()]).state == "UNKNOWN"


def test_identification_for_unrelated_track_does_not_authorize_person():
    result = SecurityStateMachine(1).update([track(2)], [identity(1)])
    assert result.state == "UNKNOWN"
    assert result.owner_present is None


@pytest.mark.parametrize("value", [0, -1, True, 1.2])
def test_invalid_confirmation_count_rejected(value):
    with pytest.raises(ValueError):
        SecurityStateMachine(value)


@pytest.mark.parametrize("cooldown", [-1, float("inf"), float("nan"), True, "1"])
def test_invalid_cooldown_rejected(cooldown):
    with pytest.raises(ValueError):
        SecurityStateMachine(cooldown=cooldown)


def test_alert_to_warning_is_deescalation_and_respects_cooldown():
    now = [0.0]
    machine = SecurityStateMachine(2, cooldown=1, clock=lambda: now[0])
    for _ in range(2):
        result = machine.update([track()], [identity(status="stranger")])
    assert result.state == "ALERT"
    now[0] = .1
    for _ in range(3):
        result = machine.update([track(), track(2)], [identity(), identity(2, "stranger")])
    assert result.state == "ALERT" and not result.changed
    now[0] = 1.1
    result = machine.update([track(), track(2)], [identity(), identity(2, "stranger")])
    assert result.state == "WARNING" and result.changed
    # Escalating again still requires two observations, but never waits for cooldown.
    machine.update([track()], [identity(status="stranger")])
    assert machine.update([track()], [identity(status="stranger")]).state == "ALERT"


def test_real_user_sequence_deduplicates_transitions_and_holds_brief_misses():
    machine = SecurityStateMachine(2)
    events = []

    def repeat(tracks, identities):
        for _ in range(3):
            result = machine.update(tracks, identities)
            if result.changed:
                events.append(result.state)
        return result

    assert repeat([], []).state == "NO_PERSON"
    assert repeat([track()], [identity()]).state == "SAFE"
    # A single missing detection cannot resolve/recreate an incident.
    assert not machine.update([track(visible=False)], []).changed
    assert not repeat([track()], [identity()]).changed
    assert repeat([track(), track(2)], [identity(), identity(2, "stranger")]).state == "WARNING"
    assert repeat([track()], [identity()]).state == "SAFE"
    assert repeat([track()], [identity(status="stranger")]).state == "ALERT"
    assert repeat([track()], [identity()]).state == "SAFE"
    assert repeat([track()], []).state == "UNKNOWN"
    assert repeat([track()], [identity(status="stranger")]).state == "ALERT"
    assert repeat([], []).state == "NO_PERSON"
    assert events == ["NO_PERSON", "SAFE", "WARNING", "SAFE", "ALERT", "SAFE", "UNKNOWN", "ALERT", "NO_PERSON"]
