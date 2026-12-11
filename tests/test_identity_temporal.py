"""Regression sequences for identity flicker, evidence expiry and replacement."""

import math

import pytest

from workplace_guard.identity_temporal import TemporalIdentity


def confirm(machine, start=0.0, score=.65):
    for index in range(5):
        result = machine.observe("owner_match", score, now=start + index * .25)
    assert result["status"] == "owner"
    return start + 1.0


def test_five_owner_checks_then_bad_face_keep_confirmed_owner():
    machine = TemporalIdentity()
    now = confirm(machine)
    result = machine.observe("low_quality_face", .01, now=now + .25)
    assert result["state"] == "CONFIRMED_OWNER"
    assert result["holding"]
    assert result["similarity_median"] == .65
    assert result["unknown_count"] == 1


def test_missing_face_for_one_second_is_not_evidence_of_stranger():
    machine = TemporalIdentity()
    now = confirm(machine)
    for offset in (.25, .5, .75, 1.0):
        result = machine.observe("face_not_found", now=now + offset)
        assert result["status"] == "owner"
        assert result["mismatch_count"] == 0
    assert result["hold_remaining"] == pytest.approx(1)
    assert result["reason"] == "face temporarily unavailable"


def test_long_missing_face_expires_owner_even_without_new_check():
    machine = TemporalIdentity()
    now = confirm(machine)
    machine.observe("face_not_found", now=now + .25)
    assert machine.snapshot(now + 1.99)["status"] == "owner"
    result = machine.snapshot(now + 2)
    assert result["state"] == "UNKNOWN"
    assert result["history_size"] == 0
    assert result["hold_remaining"] == 0
    assert result["reason"] == "owner hold expired"


def test_threshold_oscillation_does_not_flicker_after_confirmation():
    machine = TemporalIdentity(threshold=.5)
    now = confirm(machine, score=.6)
    for index in range(32):
        score = .49 if index % 2 == 0 else .51
        result = machine.observe("owner_match" if score >= .5 else "uncertain_match",
                                 score, now=now + (index + 1) * .25)
        assert result["status"] == "owner"
    assert result["state"] == "CONFIRMED_OWNER"


def test_repeated_subthreshold_similarity_cannot_hold_owner_forever():
    machine = TemporalIdentity(threshold=.5)
    now = confirm(machine)
    for index in range(8):
        result = machine.observe("uncertain_match", .49, now=now + (index + 1) * .25)
    assert result["status"] == "unknown"
    assert result["mismatch_count"] == 0


def test_three_confident_mismatches_revoke_owner_before_hold_expires():
    machine = TemporalIdentity()
    now = confirm(machine)
    assert machine.observe("strong_non_owner_match", .1, now=now + .25)["status"] == "owner"
    assert machine.observe("strong_non_owner_match", .1, now=now + .5)["status"] == "owner"
    result = machine.observe("strong_non_owner_match", .1, now=now + .75)
    assert result["status"] == "stranger"
    assert result["state"] == "CONFIRMED_NON_OWNER"
    assert result["owner_matches"] == 0
    assert result["hold_remaining"] == 0


def test_one_outlier_similarity_cannot_revoke_confirmed_owner():
    machine = TemporalIdentity()
    now = confirm(machine)
    result = machine.observe("strong_non_owner_match", -.8, now=now + .25)
    assert result["status"] == "owner"
    assert result["similarity_median"] == .65
    result = machine.observe("owner_match", .65, now=now + .5)
    assert result["status"] == "owner"
    assert not result["holding"]
    assert result["consecutive_mismatches"] == 0


def test_new_person_track_gets_independent_state():
    tracks = {1: TemporalIdentity()}
    now = confirm(tracks[1])
    del tracks[1]
    tracks[2] = TemporalIdentity()
    result = tracks[2].observe("strong_non_owner_match", .15, now=now + .25)
    assert result["status"] == "unknown"
    assert result["state"] == "CANDIDATE_NON_OWNER"
    assert result["owner_matches"] == 0
    assert not result["holding"]


def test_first_good_score_after_owner_expiry_does_not_inherit_votes():
    machine = TemporalIdentity()
    now = confirm(machine)
    result = machine.observe("owner_match", .65, now=now + 2.01)
    assert result["status"] == "unknown"
    assert result["state"] == "CANDIDATE_OWNER"
    assert result["owner_matches"] == 1


def test_no_face_never_accumulates_non_owner_evidence():
    machine = TemporalIdentity()
    for index in range(20):
        result = machine.observe("face_not_found", now=index * .25)
        assert result["status"] == "unknown"
    assert result["unknown_count"] == 6
    assert result["mismatch_count"] == 0
    assert result["similarity_median"] is None


def test_four_of_six_fresh_owner_checks_are_required_for_entry():
    machine = TemporalIdentity()
    checks = [("owner_match", .65), ("low_quality_face", None),
              ("owner_match", .65), ("face_not_found", None),
              ("owner_match", .65), ("owner_match", .65)]
    for index, (outcome, score) in enumerate(checks):
        result = machine.observe(outcome, score, now=index * .25)
        assert result["status"] == ("owner" if index == 5 else "unknown")
    assert result["owner_matches"] == 4
    assert result["history_size"] == 6


def test_median_uses_five_latest_valid_scores_and_excludes_quality_failure():
    machine = TemporalIdentity(required_matches=6)
    for index, score in enumerate((.1, .4, .5, .6, .7, .8)):
        machine.observe("uncertain_match", score, now=index * .1)
    result = machine.observe("low_quality_face", -.9, now=.7)
    assert result["similarity_median"] == .6


def test_stale_candidate_scores_cannot_confirm_owner():
    machine = TemporalIdentity(max_history_age=1)
    for now in (0.0, .1, .2):
        machine.observe("owner_match", .65, now=now)
    result = machine.observe("owner_match", .65, now=2)
    assert result["status"] == "unknown"
    assert result["owner_matches"] == 1


def test_cached_snapshot_never_counts_as_new_identity_check():
    machine = TemporalIdentity()
    machine.observe("owner_match", .65, now=0)
    for _ in range(100):
        result = machine.snapshot(0)
        assert result["status"] == "unknown"
        assert result["owner_matches"] == 1


def test_distinct_observations_can_have_same_clock_value():
    machine = TemporalIdentity()
    for _ in range(4):
        result = machine.observe("owner_match", .65, now=0)
    assert result["status"] == "owner"
    assert machine.snapshot(2)["status"] == "unknown"


def test_mismatches_must_be_consecutive_and_fresh():
    machine = TemporalIdentity()
    for now in (0, .1):
        machine.observe("strong_non_owner_match", .1, now=now)
    result = machine.observe("strong_non_owner_match", .1, now=4)
    assert result["status"] == "unknown"
    assert result["consecutive_mismatches"] == 1
    machine.observe("face_not_found", now=4.1)
    result = machine.observe("strong_non_owner_match", .1, now=4.2)
    assert result["consecutive_mismatches"] == 1


def test_bad_outcome_labels_cannot_bypass_score_threshold():
    machine = TemporalIdentity()
    for _ in range(5):
        result = machine.observe("owner_match", .1, now=0)
    assert result["status"] == "unknown"
    assert result["owner_matches"] == 0
    for _ in range(5):
        result = machine.observe("strong_non_owner_match", .8, now=1)
    assert result["status"] == "unknown"
    assert result["mismatch_count"] == 0


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf, None, "0.9", True, 2.0])
def test_invalid_similarity_is_never_owner_evidence(score):
    machine = TemporalIdentity()
    for _ in range(5):
        result = machine.observe("owner_match", score, now=0)
    assert result["status"] == "unknown"
    assert result["owner_matches"] == 0
    assert result["similarity_median"] is None


@pytest.mark.parametrize("now", [math.nan, math.inf, "1", True])
def test_invalid_timestamp_fails_closed(now):
    machine = TemporalIdentity()
    confirm(machine)
    result = machine.snapshot(now)
    assert result["status"] == "unknown"
    assert result["history_size"] == 0


def test_backward_clock_fails_closed_and_does_not_extend_hold():
    machine = TemporalIdentity()
    confirm(machine)
    result = machine.snapshot(0)
    assert result["status"] == "unknown"
    assert result["reason"] == "identity clock moved backwards"


def test_reset_discards_owner_and_all_evidence():
    machine = TemporalIdentity()
    now = confirm(machine)
    machine.reset()
    result = machine.snapshot(now)
    assert result["status"] == "unknown"
    assert result["history_size"] == 0
    assert result["similarity_median"] is None


def test_brief_body_suspension_preserves_only_provenance_not_safe_votes():
    machine = TemporalIdentity()
    now = confirm(machine)
    machine.reset(preserve_owner_provenance=True)
    result = machine.snapshot(now)
    assert result["status"] == "unknown"
    assert result["ever_owner_confirmed"]
    assert result["last_confirmed_identity"] == "CONFIRMED_OWNER"
    assert result["history_size"] == 0 and result["hold_remaining"] == 0
    assert machine.observe("owner_match", .8, now=now+.1)["status"] == "unknown"


def test_qualified_non_owner_evidence_revokes_former_owner_provenance():
    machine = TemporalIdentity()
    now = confirm(machine)
    for offset in (.1, .2, .3):
        result = machine.observe("strong_non_owner_match", .1, now=now+offset)
    assert result["status"] == "stranger"
    assert not result["ever_owner_confirmed"]
    assert result["consecutive_mismatches"] == 3


@pytest.mark.parametrize("kwargs", [{"required_matches": 7}, {"window_size": 0},
                                    {"hold_seconds": 0}, {"threshold": math.nan},
                                    {"margin": -.1}, {"mismatch_limit": True}])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        TemporalIdentity(**kwargs)
