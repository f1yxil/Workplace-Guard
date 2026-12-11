"""Adaptive service budgets, not measured model/camera FPS or face accuracy."""
import pytest

from workplace_guard.performance import AdaptivePolicy


@pytest.mark.parametrize("cost, expected", [(.09, 0), (.11, 1), (.12, 1), (.16, 2), (.22, 3)])
def test_constant_service_selects_sufficient_current_budget_without_ratchet(cost, expected):
    policy = AdaptivePolicy(base_stride=3, max_fps=10)
    for _ in range(150):
        policy.observe(cost)
    assert policy.level == expected
    assert policy.interval >= cost or expected == 3


@pytest.mark.parametrize("max_fps", [5, 10, 20])
def test_current_budget_rule_scales_with_requested_inference_rate(max_fps):
    policy = AdaptivePolicy(base_stride=3, max_fps=max_fps)
    for _ in range(150):
        policy.observe(1.1 / max_fps)
    assert policy.level == 1
    assert policy.interval == pytest.approx(1.35 / max_fps)


def test_transient_overload_recovers_to_fitting_intermediate_level_without_claiming_base_cap():
    policy = AdaptivePolicy(base_stride=3, max_fps=10)
    for _ in range(15):
        policy.observe(.22)
    assert policy.level == 3
    # Not enough headroom for 100ms base, but enough for 135ms level1.
    for _ in range(29):
        policy.observe(.11)
    assert policy.level == 3
    policy.observe(.11)
    assert policy.level == 2
    for _ in range(29):
        policy.observe(.11)
    assert policy.level == 2
    policy.observe(.11)
    assert policy.level == 1
    for _ in range(200):
        policy.observe(.11)
    assert policy.level == 1 and policy.interval == pytest.approx(.135)


def test_small_transient_overload_stops_shedding_once_current_service_fits():
    policy = AdaptivePolicy(base_stride=3, max_fps=10)
    for _ in range(15):
        policy.observe(.16)
    assert policy.level == 2
    for _ in range(30):
        policy.observe(.11)
    assert policy.level == 1


def test_qualified_timing_outlier_still_blocks_recovery_even_at_slow_level():
    policy = AdaptivePolicy(base_stride=3, max_fps=10, level=3)
    for _ in range(100):
        for _ in range(29):
            policy.observe(.01)
        # Candidate level2 permits .17s, but the absolute .2s stall ceiling
        # must not grow to .34s just because throughput was reduced earlier.
        policy.observe(.25)
    assert policy.level == 3
    for _ in range(30):
        policy.observe(.01)
    assert policy.level == 2
