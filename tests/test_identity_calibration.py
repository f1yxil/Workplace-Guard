"""Calibration stays conservative and reports independent sample statistics."""

import json

import numpy as np
import pytest

from workplace_guard.identity_calibration import (
    assert_distinct,
    profile_statistics,
    recommend_threshold,
)


def _templates(variation):
    values = np.zeros((3, 128), dtype=np.float32)
    values[:, 0] = 1
    values[np.arange(3), np.arange(1, 4)] = variation
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def test_statistics_exclude_self_comparisons_and_are_plain_json():
    values = np.zeros((3, 128))
    values[0, 0] = 1
    values[1, :2] = [.6, .8]
    values[2, :2] = [.8, -.6]
    stats = profile_statistics(values)
    assert stats == pytest.approx({
        "sample_count": 3,
        "positive_min": 0,
        "positive_mean": 1.4 / 3,
        "positive_median": .6,
        "positive_p10": .12,
        "near_duplicate_pairs": 0,
    })
    assert json.loads(json.dumps(stats)) == stats


def test_almost_identical_samples_require_different_view():
    values = _templates(.01)
    assert profile_statistics(values)["near_duplicate_pairs"] == 3
    with pytest.raises(ValueError, match="поверните голову"):
        assert_distinct(values)


def test_useful_small_variations_are_not_duplicates():
    values = _templates(.1)
    assert profile_statistics(values)["positive_min"] == pytest.approx(.990099, abs=1e-6)
    assert_distinct(values)
    assert profile_statistics(values)["near_duplicate_pairs"] == 0


def test_duplicate_cutoff_can_be_overridden():
    values = _templates(.1)
    with pytest.raises(ValueError):
        assert_distinct(values, duplicate_similarity=.99)


@pytest.mark.parametrize("p10,expected", [(.1, .45), (.6, .45), (.8, .65), (1., .75)])
def test_recommendation_respects_bounds_and_existing_formula(p10, expected):
    assert recommend_threshold({"positive_p10": p10}) == pytest.approx(expected)


@pytest.mark.parametrize("previous", [.45, .6, .75, .8])
def test_adding_less_consistent_samples_never_lowers_previous_threshold(previous):
    assert recommend_threshold({"positive_p10": .6}, previous_threshold=previous) == previous


@pytest.mark.parametrize("previous", [float("nan"), float("inf"), .1, .81, True])
def test_invalid_previous_threshold_is_not_silently_accepted(previous):
    with pytest.raises(ValueError):
        recommend_threshold({"positive_p10": .7}, previous_threshold=previous)


def test_single_sample_has_no_independent_calibration():
    assert_distinct(_templates(.1)[:1])
    with pytest.raises(ValueError):
        profile_statistics(_templates(.1)[:1])
