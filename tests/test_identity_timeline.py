"""Diagnostic timelines retain state changes without pixels or embeddings."""
import json
from types import SimpleNamespace

import pytest

from workplace_guard.identity_recorder import IdentityRecorder, safe_camera_context


def identity(**updates):
    detail = dict(checked_at=10., identity_epoch=2, state="CONFIRMED_OWNER",
        identity_state="OWNER_CONFIRMED", person_state="confirmed", person_visible=True,
        face_found=True, face_confidence=.99, face_crop=[150, 180], face_quality="VALID",
        similarity=.62, similarity_median=.63, threshold=.45, non_owner_threshold=.37,
        owner_matches=4, mismatch_count=0, valid_samples=5, identity_checks=7,
        reason="owner revalidated", owner_basis="OWNER_FACE_CONFIRMED",
        continuity_state="OWNER_FACE_CONFIRMED", continuity_reason="fresh_temporal_face_confirmation",
        continuity_authorized=True, biometric_new=True, biometric_at=10.,
        continuity_remaining=2., last_owner_confirmation_age=0.,
        quality_metrics=dict(head_roll_degrees=2., head_yaw_proxy=.03, head_pitch_proxy=.1,
            brightness=120., normalized_sharpness=80.))
    detail.update(updates)
    return SimpleNamespace(track_id=4, debug=detail)


def decision(state="SAFE", count=1, kind="OWNER_ONLY"):
    return SimpleNamespace(state=state, people_count=count, kind=kind)


def context():
    return dict(frame_at=10., camera_generation=0, camera_fps=29.8, camera_native_fps=29.9,
        camera_mode=dict(width=1920, height=1080, fps=30., backend="DSHOW", fourcc="MJPG"),
        camera_controls=dict(image_controls=dict(exposure=-4., auto_exposure=.75,
            gain=215., focus=-1., autofocus=-1.), query_latency_ms=.2, read_only=True,
            timestamp="2026-10-24T23:29:00+03:00"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_tracking_only_memory_is_exported_without_renewed_biometry(tmp_path):
    path = tmp_path / "timeline.jsonl"
    recorder = IdentityRecorder(path)
    tracked = identity(owner_basis="OWNER_TRACK_CONTINUITY", continuity_state="OWNER_TRACK_CONTINUITY",
        continuity_reason="biometric_expired_tracking_only", continuity_authorized=False,
        biometric_new=False, tracking_retained=True, tracking_remaining=3.,
        last_owner_confirmation_age=5., state="UNKNOWN", embedding=[1, 2, 3])
    recorder.record([tracked], decision("OWNER_TRACKED", kind="OWNER_TRACKED"))
    recorder.close()
    row = rows(path)[0]
    assert row["security_state"] == row["security_kind"] == "OWNER_TRACKED"
    assert row["tracking_retained"] is True and row["tracking_remaining"] == 3.
    assert row["biometric_new"] is False and row["continuity_authorized"] is False
    assert row["last_owner_confirmation_age"] == 5.
    assert "embedding" not in row


def test_timeline_keeps_biometric_continuity_and_camera_context(tmp_path):
    path = tmp_path / "timeline.jsonl"
    recorder = IdentityRecorder(path)
    recorder.record([identity()], decision(), context=context())
    recorder.close()
    row, = rows(path)
    assert row["record_type"] == "identity_check"
    assert row["track_id"] == 4 and row["identity_epoch"] == 2
    assert row["face_detected"] and row["face_quality"] == "VALID"
    assert row["owner_basis"] == row["continuity_state"] == "OWNER_FACE_CONFIRMED"
    assert row["continuity_reason"] == "fresh_temporal_face_confirmation"
    assert row["biometric_at"] == 10. and row["last_owner_confirmation_age"] == 0.
    assert row["similarity"] == .62 and row["threshold"] == .45
    assert row["owner_votes"] == 4 and row["valid_samples"] == 5
    assert row["head_pose"]["roll_degrees"] == 2.
    assert row["head_pose"]["yaw_proxy"] == .03
    assert "proxy_not_3d_angles" in row["head_pose"]["method"]
    assert row["camera_native_fps"] == 29.9
    assert row["camera_mode"]["fps"] == 30.
    assert row["camera_controls"]["image_controls"]["exposure"] == -4.
    assert row["camera_controls"]["read_only"] is True


def test_expiry_and_candidate_transitions_between_identity_checks_are_not_lost(tmp_path):
    path = tmp_path / "timeline.jsonl"
    recorder = IdentityRecorder(path)
    recorder.record([identity()], decision())
    holding = identity(biometric_new=False, owner_basis="OWNER_TRACK_CONTINUITY",
        continuity_state="OWNER_TRACK_CONTINUITY", continuity_reason="same_visible_face_anchored_person",
        continuity_remaining=1., last_owner_confirmation_age=1.)
    recorder.record([holding], decision())
    candidate = identity(biometric_new=False, person_state="candidate",
        owner_basis="OWNER_REVERIFICATION_REQUIRED", continuity_state="OWNER_REVERIFICATION_REQUIRED",
        continuity_reason="person_confirmation_suspended", continuity_authorized=False)
    recorder.record([candidate], decision("UNKNOWN", kind="UNCERTAIN"))
    expired = identity(biometric_new=False, state="UNKNOWN", identity_state="FACE_NOT_FOUND",
        owner_basis="OWNER_REVERIFICATION_REQUIRED", continuity_state="OWNER_REVERIFICATION_REQUIRED",
        continuity_reason="biometric_reverification_deadline", continuity_authorized=False,
        continuity_remaining=0., last_owner_confirmation_age=2.1)
    recorder.record([expired], decision("UNKNOWN", kind="UNCERTAIN"))
    for _ in range(5):
        recorder.record([expired], decision("UNKNOWN", kind="UNCERTAIN"))
    recorder.close()
    actual = rows(path)
    assert len(actual) == 4
    assert [row["record_type"] for row in actual] == ["identity_check"]+["state_transition"]*3
    assert all(row["checked_at"] == 10. for row in actual)
    assert actual[-1]["last_owner_confirmation_age"] == 2.1
    assert actual[-1]["continuity_remaining"] == 0.
    assert actual[2]["continuity_reason"] == "person_confirmation_suspended"


def test_every_fresh_face_check_is_recorded_but_duplicate_paint_is_not(tmp_path):
    path = tmp_path / "timeline.jsonl"
    recorder = IdentityRecorder(path)
    for checked in (10., 10., 10.3, 10.3, 10.6):
        recorder.record([identity(checked_at=checked)], decision())
    recorder.close()
    actual = rows(path)
    assert len(actual) == 3
    assert all(row["record_type"] == "identity_check" for row in actual)


def test_no_person_is_recorded_and_deduplicated_with_camera_fps_and_exposure(tmp_path):
    path = tmp_path / "timeline.jsonl"
    recorder = IdentityRecorder(path)
    for _ in range(3):
        recorder.record([], decision("NO_PERSON", 0, "NO_PERSON"), context=context())
    recorder.record([identity()], decision(), context=context())
    recorder.record([], decision("NO_PERSON", 0, "NO_PERSON"), context=context())
    recorder.close()
    actual = rows(path)
    empty = [row for row in actual if row["record_type"] == "scene_state"]
    assert len(empty) == 2
    assert all(row["security_state"] == "NO_PERSON" and row["number_of_people"] == 0 for row in empty)
    assert empty[0]["camera_native_fps"] == 29.9
    assert empty[0]["camera_controls"]["image_controls"]["exposure"] == -4.
    assert all("track_id" not in row for row in empty)


def test_identity_epoch_reuse_never_deduplicates_a_new_person_as_old_owner(tmp_path):
    path = tmp_path / "timeline.jsonl"
    recorder = IdentityRecorder(path)
    recorder.record([identity()], decision())
    recorder.record([identity(identity_epoch=3, state="UNKNOWN", identity_state="IDENTITY_PENDING",
        owner_basis="UNKNOWN_PERSON", owner_matches=0)], decision("UNKNOWN", kind="UNCERTAIN"))
    recorder.close()
    assert [row["identity_epoch"] for row in rows(path)] == [2, 3]


def test_timeline_strict_privacy_even_with_adversarial_nested_model_and_camera_data(tmp_path):
    secret = "PRIVATE-BIOMETRY-PATH-AND-IMAGE"
    detail = identity(embedding=[secret], image=secret, landmarks=[[secret]],
        appearance_descriptor=[secret], reason=secret)
    detail.debug["quality_metrics"].update(image=secret, landmarks=[[secret]], embedding=[secret])
    detail.debug["calibration"] = {"embedding": [secret], "path": secret, "positive_median": .7}
    camera = context()
    camera.update(frame=secret, embedding=[secret], camera_devices=[secret], selected_camera_path=secret)
    camera["camera_mode"].update(path=secret, name=secret)
    camera["camera_controls"]["image_controls"]["embedding"] = [secret]
    path = tmp_path / "timeline.jsonl"
    recorder = IdentityRecorder(path)
    recorder.record([detail], decision(), context=camera)
    recorder.close()
    data = path.read_text(encoding="utf-8")
    for forbidden in (secret, "embedding", "landmarks", "appearance_descriptor", "selected_camera_path", "camera_devices"):
        assert forbidden not in data
    row, = rows(path)
    assert row["calibration"]["positive_median"] == .7
    assert row["head_pose"]["yaw_proxy"] == .03


@pytest.mark.parametrize("backend", ["DSHOW", "MSMF", "AVFOUNDATION", "V4L2"])
def test_camera_context_supports_platform_backend_without_windows_only_assumptions(backend):
    value = context()
    value["camera_mode"]["backend"] = backend
    assert safe_camera_context(value)["camera_mode"]["backend"] == backend


def test_camera_context_rejects_infinite_vectors_boolean_numbers_and_free_text():
    assert safe_camera_context(None) == {}
    value = context()
    value.update(camera_fps=float("inf"), camera_native_fps=[1, 2], frame_at=True)
    value["camera_mode"].update(backend="secret path", fourcc="arbitrary free text", width=[1, 2])
    value["camera_controls"]["image_controls"]["exposure"] = float("nan")
    safe = safe_camera_context(value)
    assert safe["camera_fps"] is safe["camera_native_fps"] is safe["frame_at"] is None
    assert safe["camera_mode"]["backend"] is safe["camera_mode"]["fourcc"] is None
    assert safe["camera_mode"]["width"] is None
    assert safe["camera_controls"]["image_controls"]["exposure"] is None

