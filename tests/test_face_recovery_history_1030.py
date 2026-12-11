"""Geometric recovery/history contracts; no camera or personal profile data."""
from unittest.mock import Mock

import numpy as np
import pytest

from workplace_guard import identity as module
from workplace_guard.detection import Detection
from workplace_guard.face_association import associate_faces
from workplace_guard.identity import FaceIdentity, FaceSample, OwnerProfile
from workplace_guard.tracking import TrackedDetection


UNIT = np.eye(128, dtype=np.float32)
FACE_POINTS = np.array([[240, 175], [310, 175], [275, 210],
                        [245, 250], [305, 250]], np.float32)


def engine(tmp_path):
    profile = OwnerProfile(tmp_path / 'synthetic-owner')
    profile.enroll([UNIT[0]+.1*UNIT[i] for i in (1, 2, 3)])
    return FaceIdentity(profile, interval_frames=1)


def person():
    return TrackedDetection(1, Detection((50, 10, 600, 600), .99), 'confirmed', 'test', True)


def test_coherent_roi_landmarks_do_not_invent_a_second_face(tmp_path):
    identity = engine(tmp_path)
    primary = FaceSample((200, 120, 150, 180), None, .88, FACE_POINTS,
                         'low_detection_confidence', 'LOW_QUALITY', False)
    # The retry region starts at (95,30). The refined detector expands the
    # bbox, while agreeing on all five observed landmark locations.
    recovered = FaceSample((10, 15, 340, 340), UNIT[0], .99,
                           FACE_POINTS+np.array([2, 3])-np.array([95, 30]))
    identity.inspect = Mock(return_value=[recovered])
    frame = np.zeros((640, 800, 3), np.uint8)
    samples = identity._refine_person_faces(frame, [person()], [primary])
    assert len(samples) == 1
    assert samples[0].embedding is not None
    assert not samples[0].negative_evidence_allowed
    assert associate_faces([person()], samples) == ({1: 0}, set())


@pytest.mark.parametrize('qualified_retry', [False, True])
def test_single_face_view_disagreement_does_not_reset_owner_track(tmp_path, qualified_retry):
    profile = engine(tmp_path).profile
    clock = Mock(return_value=10.)
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1, debug=True,
                            continuity_enabled=True, tracking_memory_seconds=8.,
                            refine_faces=True, clock=clock)
    frame = np.full((640, 800, 3), (170, 70, 30), np.uint8)
    body = person()
    face = FaceSample((200, 120, 150, 180), UNIT[0], .99, FACE_POINTS)
    identity.inspect = Mock(return_value=[face])
    for _ in range(4):
        clock.return_value += .31
        result = identity.update(frame, [body], captured_at=clock.return_value)[0]
    assert result.owner_basis == 'OWNER_FACE_CONFIRMED'
    confirmed_at = identity._states[1].last_owner_at

    primary = FaceSample((200, 120, 150, 180), None, .88, FACE_POINTS,
                         'low_detection_confidence', 'LOW_QUALITY', False)
    # As in the supplied bent-head images, two views yield one tight box
    # each, with detector landmarks drifting across the same face.
    points = FACE_POINTS + np.array([[21, 2], [16, -4], [27, 2], [12, 1], [13, 1]])
    retry = FaceSample((109, 96, 146, 174), UNIT[0] if qualified_retry else None,
                       .92 if qualified_retry else .89, points-np.array([95, 30]),
                       None if qualified_retry else 'low_detection_confidence',
                       'VALID' if qualified_retry else 'LOW_QUALITY', qualified_retry)
    identity.inspect.side_effect = [[primary], [retry]]
    clock.return_value += .31
    result = identity.update(frame, [body], captured_at=clock.return_value)[0]
    assert result.evidence['outcome'] == ('owner_match' if qualified_retry else 'low_quality_face')
    assert result.evidence['negative_evidence_allowed'] is False
    assert result.owner_basis == ('OWNER_FACE_CONFIRMED' if qualified_retry else 'OWNER_TRACK_CONTINUITY')
    if not qualified_retry:
        assert identity._states[1].last_owner_at == confirmed_at


def test_noisy_retry_cannot_hide_ambiguity_when_second_person_is_present(tmp_path):
    profile = engine(tmp_path).profile
    identity = FaceIdentity(profile, interval_frames=1, debug=True, refine_faces=True)
    primary = FaceSample((200, 120, 150, 180), None, .88, FACE_POINTS,
                         'low_detection_confidence', 'LOW_QUALITY', False)
    points = FACE_POINTS + np.array([[21, 2], [16, -4], [27, 2], [12, 1], [13, 1]])
    retry = FaceSample((109, 96, 146, 174), UNIT[0], .92, points-np.array([95, 30]))
    identity.inspect = Mock(side_effect=[[primary], [retry]])
    other = TrackedDetection(2, Detection((635, 10, 150, 300), .8), 'candidate', 'test', True)
    results = identity.update(np.zeros((640, 800, 3), np.uint8), [person(), other])
    assert results[0].status == 'unknown'
    assert results[0].evidence['outcome'] == 'ambiguous_face_association'
    assert results[0].evidence['face_association_conflict'] == 'multiple_person_tracks'


def test_different_landmarks_are_not_suppressed_as_a_retry_duplicate(tmp_path):
    identity = engine(tmp_path)
    primary = FaceSample((200, 120, 150, 180), None, .88, FACE_POINTS,
                         'low_detection_confidence', 'LOW_QUALITY', False)
    other = FaceSample((10, 15, 340, 340), UNIT[100], .99,
                       FACE_POINTS+np.array([65, 65])-np.array([95, 30]))
    identity.inspect = Mock(return_value=[other])
    samples = identity._refine_person_faces(np.zeros((640, 800, 3), np.uint8), [person()], [primary])
    assert len(samples) == 2
    assert associate_faces([person()], samples) == ({}, {1})


def test_two_global_faces_cannot_be_hidden_by_selectively_retrying_one(tmp_path):
    identity = engine(tmp_path)
    primary = FaceSample((200, 120, 150, 180), None, .88, FACE_POINTS,
                         'low_detection_confidence', 'LOW_QUALITY', False)
    other = FaceSample((390, 130, 100, 140), UNIT[100], .99, FACE_POINTS+np.array([150, 0]))
    identity.inspect = Mock()
    samples = identity._refine_person_faces(np.zeros((640, 800, 3), np.uint8), [person()], [primary, other])
    assert samples == [primary, other]
    identity.inspect.assert_not_called()
    assert associate_faces([person()], samples) == ({}, {1})


def test_overlapping_roi_faces_with_distinct_landmarks_remain_ambiguous(tmp_path):
    identity = engine(tmp_path)
    primary = FaceSample((200, 120, 150, 180), None, .88, FACE_POINTS,
                         'low_detection_confidence', 'LOW_QUALITY', False)
    offset = np.array([95, 30])
    recovered = FaceSample((105, 90, 150, 180), UNIT[0], .99, FACE_POINTS+np.array([2, 3])-offset)
    other = FaceSample((115, 95, 150, 180), UNIT[100], .99, FACE_POINTS+np.array([35, 5])-offset)
    identity.inspect = Mock(return_value=[recovered, other])
    samples = identity._refine_person_faces(np.zeros((640, 800, 3), np.uint8), [person()], [primary])
    assert len(samples) == 2
    assert associate_faces([person()], samples) == ({}, {1})


@pytest.mark.parametrize('outcome', ['missing', 'low_quality', 'occluded'])
def test_failed_checks_cannot_renew_old_face_position_history(tmp_path, monkeypatch, outcome):
    identity = engine(tmp_path)
    clock = Mock(return_value=10.)
    identity.clock = clock
    identity.inspect = Mock(return_value=[FaceSample((200, 120, 150, 180), UNIT[0], .99)])
    history = []
    original = module.associate_faces
    def spy(tracks, samples, previous_faces=None):
        history.append(dict(previous_faces or {}))
        return original(tracks, samples, previous_faces)
    monkeypatch.setattr(module, 'associate_faces', spy)
    frame = np.zeros((640, 800, 3), np.uint8)
    identity.update(frame, [person()])
    identity.inspect.return_value = [] if outcome == 'missing' else [FaceSample(
        (200, 120, 150, 180), None, .88, FACE_POINTS,
        'eye_region_not_visible' if outcome == 'occluded' else 'low_detection_confidence',
        'OCCLUDED' if outcome == 'occluded' else 'LOW_QUALITY', False)]
    clock.return_value = 11.
    identity.update(frame, [person()])
    assert history[-1] == {1: (200, 120, 150, 180)}
    clock.return_value = 12.1
    identity.update(frame, [person()])
    assert history[-1] == {}


def test_spatial_history_is_fresh_geometry_not_owner_authorization(tmp_path):
    identity = engine(tmp_path)
    identity.clock = Mock(return_value=10.)
    identity.inspect = Mock(return_value=[FaceSample((200, 120, 150, 180), UNIT[100], .99,
                                                     negative_evidence_allowed=False)])
    result = identity.update(np.zeros((640, 800, 3), np.uint8), [person()])[0]
    assert result.status == 'unknown'
    assert identity._states[1].face_box_at == 10.


@pytest.mark.parametrize('veto', ['appearance', 'geometry', 'observation_gap'])
def test_rejected_owner_match_cannot_renew_last_accepted_confirmation_age(tmp_path, veto):
    profile = engine(tmp_path).profile
    clock = Mock(return_value=10.)
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1, debug=True,
                            continuity_enabled=True, clock=clock)
    face = FaceSample((200, 120, 150, 180), UNIT[0], .99)
    identity.inspect = Mock(return_value=[face])
    frame = np.full((640, 800, 3), (170, 70, 30), np.uint8)
    body = person()
    for _ in range(5):
        clock.return_value += .31
        result = identity.update(frame, [body], captured_at=clock.return_value)[0]
    assert result.owner_basis == 'OWNER_FACE_CONFIRMED'
    accepted_at = identity._states[1].last_owner_at
    assert accepted_at == clock.return_value
    clock.return_value += .7 if veto == 'observation_gap' else .31
    if veto == 'appearance':
        image = np.full_like(frame, (20, 50, 220))
    else:
        image = frame
    if veto == 'geometry':
        body = TrackedDetection(1, Detection((250, 10, 600, 600), .99), 'confirmed', 'test', True)
        identity.inspect.return_value = [FaceSample((400, 120, 150, 180), UNIT[0], .99)]
    result = identity.update(image, [body], captured_at=clock.return_value)[0]
    assert result.status == 'unknown'
    assert result.debug['continuity_reason'] == {
        'appearance': 'appearance_discontinuity', 'geometry': 'body_geometry_discontinuity',
        'observation_gap': 'person_observation_gap'}[veto]
    assert result.evidence['biometric_new'] is False
    assert identity._states[1].last_owner_at == accepted_at
    assert result.debug['last_owner_confirmation_age'] == pytest.approx(clock.return_value-accepted_at)


def test_last_confirmation_age_updates_for_an_accepted_fresh_owner_window(tmp_path):
    profile = engine(tmp_path).profile
    clock = Mock(return_value=10.)
    identity = FaceIdentity(profile, confirm_frames=4, interval_frames=1, debug=True,
                            continuity_enabled=True, clock=clock)
    identity.inspect = Mock(return_value=[FaceSample((200, 120, 150, 180), UNIT[0], .99)])
    frame = np.full((640, 800, 3), (170, 70, 30), np.uint8)
    for _ in range(4):
        clock.return_value += .31
        result = identity.update(frame, [person()], captured_at=clock.return_value)[0]
    assert result.owner_basis == 'OWNER_FACE_CONFIRMED' and result.evidence['biometric_new']
    assert identity._states[1].last_owner_at == clock.return_value
    assert result.debug['last_owner_confirmation_age'] == 0.
