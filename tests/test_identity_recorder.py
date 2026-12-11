import json
from types import SimpleNamespace

from workplace_guard.identity_recorder import IdentityRecorder


def sample(checked=1):
    return SimpleNamespace(track_id=3, debug={
        "checked_at": checked, "state": "CONFIRMED_OWNER", "face_found": True,
        "outcome": "owner_match", "similarity": .7, "threshold": .5,
        "owner_matches": 4, "mismatch_count": 0, "embedding": [1, 2, 3],
        "image": "private image", "reason": "user supplied sensitive string"})


DECISION = SimpleNamespace(state="SAFE", people_count=1)


def test_recorder_allowlist_no_biometrics_and_no_repeated_inference(tmp_path):
    path = tmp_path / "identity.jsonl"
    recorder = IdentityRecorder(path)
    for _ in range(10):
        recorder.record([sample()], DECISION)
    recorder.record([sample(2)], DECISION)
    recorder.close()
    text = path.read_text(encoding="utf-8")
    rows = [json.loads(row) for row in text.splitlines()]
    assert len(rows) == 2
    assert rows[0]["identity_state"] == "CONFIRMED_OWNER"
    assert rows[0]["track_id"] == 3
    assert not any(word in text for word in ("embedding", "image", "sensitive"))


def test_recorder_rotates_and_closes_resources(tmp_path):
    path = tmp_path / "identity.jsonl"
    recorder = IdentityRecorder(path, max_bytes=600, backups=2)
    for i in range(20):
        recorder.record([sample(i)], DECISION)
    recorder.close()
    assert len(list(tmp_path.iterdir())) <= 3
    for file in tmp_path.iterdir():
        file.unlink()  # On Windows this also checks that no handler holds it open.


def test_disk_failure_disables_only_recorder(tmp_path):
    parent = tmp_path / "not-a-directory"
    parent.write_text("file")
    recorder = IdentityRecorder(parent / "report.jsonl")
    recorder.record([sample()], DECISION)
    assert recorder._failed
    recorder.record([sample(2)], DECISION)
    assert recorder._handler is None
