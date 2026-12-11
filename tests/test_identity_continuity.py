"""Synthetic temporal/body regressions, not a claim of real recognition accuracy."""
import json

import cv2
import numpy as np
import pytest

from workplace_guard.identity_continuity import (
    ContinuityConfig, TrackContinuity, OWNER_FACE_CONFIRMED,
    OWNER_TRACK_CONTINUITY, OWNER_REVERIFICATION_REQUIRED, UNKNOWN_PERSON,
    CONFIRMED_NON_OWNER,
)


BOX = (100, 20, 200, 300)


def frame(color=(200, 60, 30), *, head=0, brightness=1.):
    image = np.zeros((360, 480, 3), dtype=np.uint8)
    image[20:320, 100:300] = color
    image[0:170, 100:300] = (head, head, head)
    for y in (195, 230, 280):
        cv2.line(image, (150, y), (230, y+5), (70, 100, 130), 3)
    return np.clip(image.astype(float)*brightness, 0, 255).astype(np.uint8)


def observe(controller, at, image=None, **kwargs):
    values = dict(now=at, track_id=1, identity_epoch=1)
    values.update(kwargs)
    return controller.observe(frame() if image is None else image, BOX, **values)


def owner(controller, at=10.):
    result = observe(controller, at, face_confirmed=True, face_checked_at=at, face_outcome="owner_match")
    assert result.state == OWNER_FACE_CONFIRMED and result.biometric_new
    return result


def test_appearance_without_prior_face_cannot_confirm_owner():
    controller = TrackContinuity(1, 1)
    results = [observe(controller, 10.+i*.2) for i in range(12)]
    assert all(result.state == UNKNOWN_PERSON and not result.owner_authorized for result in results)


@pytest.mark.parametrize("outcome", ["face_not_found", "face_occluded", "low_quality_face"])
def test_head_turn_down_up_and_hand_do_not_need_a_visible_face_within_budget(outcome):
    controller = TrackContinuity(1, 1)
    owner(controller)
    for index in range(1, 9):
        result = observe(controller, 10.+index*.2, frame(head=255 if index % 2 else 0), face_outcome=outcome)
        assert result.state == OWNER_TRACK_CONTINUITY and result.owner_authorized
        assert result.biometric_at == 10. and result.biometric_new is False
        assert result.appearance_similarity == pytest.approx(1., abs=.02)
    result = observe(controller, 12., face_outcome=outcome)
    assert result.state == OWNER_REVERIFICATION_REQUIRED and not result.owner_authorized


def test_diagnostic_longer_window_still_expires_from_biometry_not_appearance():
    controller = TrackContinuity(1, 1, config=ContinuityConfig(max_seconds=4.))
    owner(controller)
    for index in range(1, 20):
        result = observe(controller, 10.+index*.2)
        assert result.owner_authorized
        assert result.remaining_seconds == pytest.approx(4.-index*.2)
    result = observe(controller, 14.)
    assert not result.owner_authorized and result.reason == "biometric_reverification_deadline"
    # The same person/color after expiry cannot resurrect trust.
    assert not observe(controller, 14.2).owner_authorized


def test_new_real_face_check_reanchors_but_old_check_never_renews_deadline():
    controller = TrackContinuity(1, 1)
    owner(controller)
    for index in range(1, 10):
        result = observe(controller, 10.+index*.2, face_confirmed=True, face_checked_at=10., face_outcome="owner_match")
        assert result.owner_authorized and result.biometric_at == 10. and not result.biometric_new
    assert not observe(controller, 12., face_confirmed=True, face_checked_at=10., face_outcome="owner_match").owner_authorized
    result = observe(controller, 12.2, face_confirmed=True, face_checked_at=12.2, face_outcome="owner_match")
    assert result.state == OWNER_FACE_CONFIRMED and result.biometric_at == 12.2


def test_returning_owner_and_replacement_need_biometry_even_with_old_track_id():
    controller = TrackContinuity(1, 1)
    owner(controller)
    assert not observe(controller, 10.2, visible=False).owner_authorized
    for index in range(2, 8):
        result = observe(controller, 10.+index*.2)
        assert not result.owner_authorized
    # Caller must separately perform temporal face confirmation again.
    owner(controller, 11.6)


@pytest.mark.parametrize("changed", [{"track_id": 2}, {"identity_epoch": 2}, {"generation": 1}])
def test_new_person_epoch_or_camera_never_inherits_owner_in_identical_clothes(changed):
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = observe(controller, 10.2, **changed)
    assert result.state == UNKNOWN_PERSON and not result.owner_authorized
    assert result.reason == "track_epoch_or_camera_changed"
    assert not observe(controller, 10.4, **changed).owner_authorized


def test_clothing_change_is_veto_not_non_owner_proof_and_reference_cannot_drift():
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = observe(controller, 10.2, frame(color=(20, 50, 220)))
    assert not result.owner_authorized and result.reason == "appearance_discontinuity"
    assert result.state != CONFIRMED_NON_OWNER
    assert not observe(controller, 10.4, frame(color=(20, 50, 220))).owner_authorized
    assert not observe(controller, 10.6, frame()).owner_authorized


def test_brightness_change_does_not_by_itself_change_brightness_invariant_color_proof():
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = observe(controller, 10.2, frame(brightness=.65))
    assert result.owner_authorized and result.appearance_similarity > .95


def test_visible_disjoint_second_person_does_not_erase_owner_or_gain_owner():
    controller = TrackContinuity(1, 1)
    other = TrackContinuity(2, 1)
    owner(controller)
    result = observe(controller, 10.2, other_boxes=[(320, 20, 100, 300)])
    assert result.state == OWNER_TRACK_CONTINUITY and result.owner_authorized
    stranger = other.observe(frame(), (320, 20, 100, 300), now=10.2, track_id=2, identity_epoch=1)
    assert stranger.state == UNKNOWN_PERSON and not stranger.owner_authorized


def test_crossing_overlap_revokes_continuity_and_cannot_reacquire_by_appearance():
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = observe(controller, 10.2, other_boxes=[(200, 20, 200, 300)])
    assert result.reason == "person_crossing_or_occlusion" and not result.owner_authorized
    result = observe(controller, 10.4)
    assert result.state == OWNER_REVERIFICATION_REQUIRED and not result.owner_authorized


def test_new_reliable_face_confirmation_is_stronger_than_body_bbox_overlap():
    controller = TrackContinuity(1, 1)
    owner(controller)
    overlap = [(200, 20, 200, 300)]
    result = observe(controller, 10.2, other_boxes=overlap,
        face_confirmed=True, face_checked_at=10.2, face_outcome="owner_match")
    assert result.state == OWNER_FACE_CONFIRMED and result.biometric_new
    # The next body-only frame cannot recycle that face confirmation to pass a crossing.
    result = observe(controller, 10.3, other_boxes=overlap,
        face_confirmed=True, face_checked_at=10.2, face_outcome="owner_match")
    assert not result.owner_authorized and result.reason == "person_crossing_or_occlusion"
    result = observe(controller, 10.4, other_boxes=overlap, association_reliable=False,
        face_confirmed=True, face_checked_at=10.4, face_outcome="owner_match")
    assert not result.owner_authorized and result.reason == "face_person_association_ambiguous"


def test_face_association_ambiguity_and_person_candidate_are_not_sufficient_for_safe():
    for values in ({"association_reliable": False}, {"person_confirmed": False},
                   {"face_outcome": "association_uncertain"}):
        controller = TrackContinuity(1, 1)
        owner(controller)
        assert not observe(controller, 10.2, **values).owner_authorized


def test_one_qualified_negative_vetoes_only_continuity_never_accuses_non_owner():
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = observe(controller, 10.2, face_outcome="strong_non_owner_match")
    assert not result.owner_authorized and result.state == OWNER_REVERIFICATION_REQUIRED
    assert result.state != CONFIRMED_NON_OWNER
    result = observe(controller, 10.4, non_owner_confirmed=True, face_outcome="strong_non_owner_match")
    assert result.state == CONFIRMED_NON_OWNER and not result.owner_authorized


def test_mismatch_exception_requires_still_matching_body_not_replacement_clothes():
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = observe(controller, 10.2, frame(color=(20, 50, 220)), face_outcome="strong_non_owner_match")
    assert not result.owner_authorized and result.reason == "appearance_discontinuity"
    assert result.reason != "qualified_mismatch_requires_reverification"


def test_single_false_positive_cannot_replace_existing_appearance_anchor():
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = observe(controller, 10.2, frame(color=(20, 50, 220)),
        face_confirmed=True, face_checked_at=10.2, face_outcome="owner_match")
    assert result.state == OWNER_REVERIFICATION_REQUIRED and not result.owner_authorized
    assert result.reason == "appearance_discontinuity"


def test_after_same_body_mismatch_descriptor_only_supports_short_caller_hold_not_continuity():
    controller = TrackContinuity(1, 1, config=ContinuityConfig(max_seconds=8.))
    owner(controller)
    result = observe(controller, 10.2, face_outcome="strong_non_owner_match")
    assert result.reason == "qualified_mismatch_requires_reverification" and not result.owner_authorized
    for at in (10.4, 10.8, 11.2, 11.6):
        result = observe(controller, at, face_outcome="face_not_found")
        assert result.reason == "qualified_mismatch_requires_reverification" and not result.owner_authorized
        assert result.biometric_at == 10.
    result = observe(controller, 12.)
    assert result.reason == "biometric_reverification_deadline" and not result.owner_authorized


def test_new_qualified_face_revalidates_same_body_after_one_mismatch():
    controller = TrackContinuity(1, 1)
    owner(controller)
    observe(controller, 10.2, face_outcome="strong_non_owner_match")
    result = observe(controller, 10.4, face_confirmed=True,
        face_checked_at=10.4, face_outcome="owner_match")
    assert result.state == OWNER_FACE_CONFIRMED and result.owner_authorized


def test_body_change_after_same_body_mismatch_removes_short_hold_exception():
    controller = TrackContinuity(1, 1)
    owner(controller)
    observe(controller, 10.2, face_outcome="strong_non_owner_match")
    result = observe(controller, 10.4, frame(color=(20, 50, 220)))
    assert result.reason == "appearance_discontinuity" and not result.owner_authorized


def test_valid_but_uncertain_similarity_cannot_use_long_experimental_budget():
    controller = TrackContinuity(1, 1, config=ContinuityConfig(max_seconds=8.))
    owner(controller)
    for index in range(1, 10):
        assert observe(controller, 10.+index*.2, face_outcome="uncertain_match").owner_authorized
    assert not observe(controller, 12., face_outcome="uncertain_match").owner_authorized


def test_missing_face_after_uncertain_similarity_cannot_restore_long_budget():
    controller = TrackContinuity(1, 1, config=ContinuityConfig(max_seconds=8.))
    owner(controller)
    assert observe(controller, 10.4, face_outcome="uncertain_match").owner_authorized
    for at in (10.8, 11.2, 11.6):
        assert observe(controller, at, face_outcome="face_not_found").owner_authorized
    result = observe(controller, 12., face_outcome="face_not_found")
    assert not result.owner_authorized and result.reason == "biometric_reverification_deadline"


@pytest.mark.parametrize("values,reason", [
    ({"frame_at": 9.}, "stale_camera_frame"),
    ({"frame_at": 11.}, "stale_camera_frame"),
    ({"frame_at": 10.}, "duplicate_or_reordered_frame"),
    ({"now": 10.7}, "person_observation_gap"),
])
def test_camera_stale_gap_and_duplicate_frames_revoke_trust(values, reason):
    controller = TrackContinuity(1, 1)
    owner(controller)
    values = dict(values)
    at = values.pop("now", 10.2)
    result = observe(controller, at, **values)
    assert result.reason == reason and not result.owner_authorized


@pytest.mark.parametrize("veto", [{"visible": False}, {"generation": 1},
                                 {"association_reliable": False}])
def test_old_cached_positive_cannot_reanchor_after_a_context_veto(veto):
    controller = TrackContinuity(1, 1)
    owner(controller)
    assert not observe(controller, 10.1, **veto).owner_authorized
    values = {"generation": 1} if "generation" in veto else {}
    result = observe(controller, 10.2, face_confirmed=True,
                     face_checked_at=10., face_outcome="owner_match", **values)
    assert not result.owner_authorized
    result = observe(controller, 10.4, face_confirmed=True,
                     face_checked_at=10.4, face_outcome="owner_match", **values)
    assert result.state == OWNER_FACE_CONFIRMED and result.biometric_new


def test_bbox_jump_does_not_keep_owner_even_if_clothing_color_matches():
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = controller.observe(frame(), (260, 20, 200, 300), now=10.2, track_id=1, identity_epoch=1)
    assert result.reason == "body_geometry_discontinuity" and not result.owner_authorized


def test_no_invalid_frame_or_clock_can_anchor_biometric_owner():
    controller = TrackContinuity(1, 1)
    result = controller.observe(None, BOX, now=10., track_id=1, identity_epoch=1,
        face_confirmed=True, face_checked_at=10., face_outcome="owner_match")
    assert not result.owner_authorized and result.reason == "invalid_camera_frame"
    owner(controller, 10.2)
    assert not observe(controller, 10.).owner_authorized


def test_export_contains_no_pixels_or_descriptor_and_is_json_safe():
    controller = TrackContinuity(1, 1)
    owner(controller)
    result = observe(controller, 10.2)
    detail = result.diagnostics()
    assert set(detail) == {"continuity_state", "continuity_reason", "continuity_authorized",
        "biometric_at", "continuity_remaining", "appearance_similarity", "biometric_new",
        "tracking_retained", "tracking_remaining"}
    assert all(type(value) in (str, int, float, bool, type(None)) for value in detail.values())
    json.dumps(detail, allow_nan=False)
    assert "array" not in repr(result)


@pytest.mark.parametrize("values", [
    {"max_seconds": 11}, {"max_seconds": float("inf")}, {"min_iou": 0},
    {"min_appearance_similarity": 1.1}, {"max_observation_gap": True},
])
def test_unsafe_configuration_is_rejected(values):
    with pytest.raises(ValueError):
        ContinuityConfig(**values)
