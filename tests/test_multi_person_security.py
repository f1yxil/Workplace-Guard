from types import SimpleNamespace

from workplace_guard.detection import Detection
from workplace_guard.notifications import NotificationPolicy
from workplace_guard.security import SecurityStateMachine
from workplace_guard.tracking import TrackedDetection


def track(i, visible=True):
    return TrackedDetection(i, Detection((i*100, 0, 100, 200), .9), "confirmed", "ok", visible)


def identity(i, status):
    return SimpleNamespace(track_id=i, status=status)


def test_owner_and_second_person_enters_and_leaves_without_unknown_flash():
    clock = [0.0]
    machine = SecurityStateMachine(3, cooldown=.8, clock=lambda: clock[0])
    owner = identity(1, "owner")
    for _ in range(3):
        result = machine.update([track(1)], [owner])
    assert result.state == "SAFE"
    events = []
    def step(tracks, people):
        clock[0] += .2
        decision = machine.update(tracks, people)
        if decision.changed:
            events.append(decision.state)
        return decision.state
    assert [step([track(1), track(2)], [owner, identity(2, "unknown")]) for _ in range(4)] == ["WARNING"]*4
    assert [step([track(1), track(2)], [owner, identity(2, "stranger")]) for _ in range(4)] == ["WARNING"]*4
    # The tracker briefly holds the departed second person. It cannot cancel
    # the visible owner's identity or produce an unrelated UNKNOWN event.
    assert [step([track(1), track(2, False)], [owner]) for _ in range(4)] == ["WARNING"]*4
    states = [step([track(1)], [owner]) for _ in range(4)]
    assert states == ["WARNING", "WARNING", "SAFE", "SAFE"]
    assert events == ["WARNING", "SAFE"]


def test_invisible_owner_cannot_authorize_visible_stranger():
    result = SecurityStateMachine(1).update([track(1, False), track(2)],
        [identity(1, "owner"), identity(2, "stranger")])
    assert result.state == "ALERT" and result.owner_present is False


def test_unknown_and_unconfirmed_events_never_notify():
    policy = NotificationPolicy()
    for _ in range(20):
        assert not policy.accept({"id": "uncertain", "state": "UNKNOWN"})
        assert not policy.accept({"id": "candidate", "state": "ALERT", "confirmed": False})
        assert not policy.accept({"state": "ALERT"})
    event = {"id": "confirmed-incident", "state": "ALERT"}
    assert sum(policy.accept(event) for _ in range(20)) == 1


def test_notification_cooldown_cannot_replay_suppressed_events():
    now = [0.0]
    policy = NotificationPolicy(clock=lambda: now[0])
    assert policy.accept({"id": "first", "state": "ALERT"})
    now[0] = 1
    assert not policy.accept({"id": "second", "state": "ALERT"})
    now[0] = 15
    assert not policy.accept({"id": "second", "state": "ALERT"})
    assert policy.accept({"id": "third", "state": "ALERT"})
