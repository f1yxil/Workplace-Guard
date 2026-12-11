"""Profile diagnostics must expose stale calibration without weakening it."""

import json

import numpy as np
import pytest

from workplace_guard.identity import OwnerProfile
from workplace_guard.identity_calibration import audit_calibration


def _clustered_with_diverse_view():
    values = np.zeros((4, 128), dtype=np.float32)
    values[:3, 0] = 1
    values[np.arange(3), np.arange(1, 4)] = .2
    # A legitimate, more distinct view: it agrees moderately with the rest.
    values[3, [0, 4]] = [.6, .8]
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def test_audit_excludes_self_match_and_detects_isolated_owner_view():
    templates = _clustered_with_diverse_view()
    audit = audit_calibration(templates, {"threshold": .7})
    assert audit["below_threshold_count"] == 1
    assert audit["coverage_fraction"] == .75
    assert audit["leave_one_out_min"] == pytest.approx(.6 / np.sqrt(1.04))
    assert audit["leave_one_out_median"] > .9
    assert audit["needs_review"]
    assert audit["warning_code"] == "insufficient_owner_view_coverage"
    assert audit["threshold"] == .7 and audit["threshold_changed"] is False


def test_audit_never_mutates_templates_metadata_or_existing_profile(tmp_path):
    profile = OwnerProfile(tmp_path / "Профиль владельца")
    templates = _clustered_with_diverse_view()
    profile.enroll(list(templates[:3]))
    original_threshold = profile.metadata()["threshold"]
    profile.add_samples([templates[3]])
    metadata = profile.metadata()
    original_metadata = dict(metadata)
    loaded = profile.load()
    before_templates = loaded.copy()
    before_bytes = profile.path.read_bytes()
    before_signature = profile.signature()
    audit = audit_calibration(loaded, metadata)
    assert audit["below_threshold_count"] == 1
    assert profile.path.read_bytes() == before_bytes
    assert profile.signature() == before_signature
    assert profile.metadata()["threshold"] == original_threshold
    assert metadata == original_metadata
    np.testing.assert_array_equal(loaded, before_templates)


def test_legacy_quality_is_unknown_not_invented_from_vectors():
    templates = _clustered_with_diverse_view()[:3]
    audit = audit_calibration(templates, {"threshold": .7})
    assert audit["legacy_quality_unknown"] is True
    assert audit["quality_policy_version"] is None
    assert audit["needs_review"] is False
    assert audit["warning_code"] == "legacy_sample_quality_unknown"
    known = audit_calibration(templates, {"threshold": .7, "quality_policy_version": 1})
    assert known["legacy_quality_unknown"] is False
    assert known["quality_policy_version"] == 1


def test_audit_is_scalar_only_json_without_embeddings_or_sample_indices():
    audit = audit_calibration(_clustered_with_diverse_view(), {"threshold": .7})
    assert all(value is None or type(value) in (str, bool, int, float) for value in audit.values())
    assert json.loads(json.dumps(audit, allow_nan=False)) == audit
    assert "embedding" not in audit and "templates" not in audit
    assert "not_false_accept_rate" in audit["scope"]


def test_near_duplicate_views_remain_a_review_reason():
    values = np.zeros((3, 128), dtype=np.float32)
    values[:, 0] = 1
    audit = audit_calibration(values, {"threshold": .7})
    assert audit["below_threshold_count"] == 0
    assert audit["near_duplicate_pairs"] == 3
    assert audit["needs_review"] is True
    assert audit["warning_code"] == "near_duplicate_samples"


@pytest.mark.parametrize("threshold", [True, float("nan"), float("inf"), .1, .81, "0.7"])
def test_invalid_threshold_does_not_produce_misleading_report(threshold):
    with pytest.raises(ValueError, match="порог"):
        audit_calibration(_clustered_with_diverse_view(), {"threshold": threshold})


@pytest.mark.parametrize("templates", [np.zeros((2, 128)), np.zeros((3, 128)),
    np.ones((3, 128)), np.full((3, 128), np.nan), np.ones(128)])
def test_malformed_or_unnormalized_templates_are_rejected(templates):
    with pytest.raises(ValueError, match="нормализованных"):
        audit_calibration(templates, {"threshold": .7})
