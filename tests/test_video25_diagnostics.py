"""Regression coverage for real-video metadata; no hardware or identity claims."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workplace_guard.identity_recorder import IdentityRecorder
from workplace_guard.screen_replay import camera_roi


def test_moving_screen_roi_does_not_reuse_previous_layout():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[200:280, 600:1340] = (49,32,14)
    frame[696:776, 600:1340] = (49,32,14)
    assert camera_roi(frame) == (600,280,740,416)
    frame[:] = 0
    frame[350:430, 400:1140] = (49,32,14)
    frame[846:926, 400:1140] = (49,32,14)
    assert camera_roi(frame) == (400,430,740,416)
    frame[846:926] = 0
    assert camera_roi(frame) is None


def test_detection_timeline_limits_rate_but_keeps_people_change_and_no_vectors(tmp_path):
    target = tmp_path/'timeline.jsonl'
    recorder = IdentityRecorder(target)
    decision = SimpleNamespace(state='SAFE', people_count=1)
    detector = {'confidence_threshold': .3, 'returned_detections': 1,
        'accepted_detections': 1, 'detections': [{'confidence': .69, 'class_id': 0,
        'accepted': True, 'reason': 'person_accepted', 'embedding': [42]*128}],
        'image': 'PRIVATE_IMAGE'}
    tracker = {'candidate_tracks': 0, 'confirmed_tracks': 1, 'tracks': [
        {'track_id': 1, 'state': 'confirmed', 'visible': True, 'pose_admitted': True,
         'pose_accepted': True, 'pose_reason': 'pose: head and shoulders', 'landmarks': [1]*15}]}
    recorder.record_detection(detector, tracker, decision, context={'frame_at': 1.})
    recorder.record_detection(detector, tracker, decision, context={'frame_at': 1.1})
    decision = SimpleNamespace(state='UNKNOWN', people_count=0)
    tracker['tracks'][0]['state'] = 'candidate'
    recorder.record_detection(detector, tracker, decision, context={'frame_at': 1.15})
    recorder.close()
    text = target.read_text(encoding='utf-8')
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 2
    assert rows[1]['tracking']['tracks'][0]['people_exclusion'] == 'awaiting_person_confirmation'
    assert all(row['record_type'] == 'detection_check' for row in rows)
    assert not any(key in text for key in ('PRIVATE_IMAGE', 'landmarks', 'embedding'))


def test_replay_new_variant_keeps_threshold_budget_and_explicit_old_pose_gate():
    from scripts.replay_identity import variant_options
    baseline, new = variant_options(['2-baseline', '2-lighting'])
    assert baseline['seconds'] == new['seconds'] == 2
    assert baseline['refine_faces'] == new['refine_faces'] is True
    assert not baseline['lighting_retry'] and new['lighting_retry']
    assert not baseline['preserve_confirmed_pose'] and new['preserve_confirmed_pose']


def test_long_resource_diagnostic_requires_explicit_bounded_limit():
    from workplace_guard.benchmark import _validate_duration
    with pytest.raises(ValueError):
        _validate_duration(1800)
    _validate_duration(1800, limit=1800)
    with pytest.raises(ValueError):
        _validate_duration(1801, limit=1800)
    with pytest.raises(ValueError):
        _validate_duration(60, limit=1000000)
