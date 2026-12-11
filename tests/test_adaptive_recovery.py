"""Recover throughput after transient CPU load without hiding recurring stalls."""
import math

import pytest

from workplace_guard.performance import AdaptivePolicy


def overloaded_policy(max_fps=10):
    policy = AdaptivePolicy(base_stride=3, max_fps=max_fps)
    for _ in range(15):
        policy.observe(2/max_fps)
    assert policy.level == 3
    return policy


@pytest.mark.parametrize('max_fps', [5,10,20])
def test_periodic_face_checks_recover_when_complete_workload_fits_budget(max_fps):
    policy = overloaded_policy(max_fps)
    levels = []
    # Two inexpensive detector checks and a real heavier face check. Mean
    # workload is 0.733 frame budgets despite a regular 1.4-budget burst.
    for _ in range(30):
        for multiple in (.4,.4,1.4):
            policy.observe(multiple/max_fps)
            levels.append(policy.level)
    assert policy.level == 0 and policy.stride == 3
    assert all(a >= b for a,b in zip(levels,levels[1:]))
    assert levels[28] == 3 and levels[29] == 2
    assert levels[58] == 2 and levels[59] == 1
    assert levels[88] == 1 and levels[89] == 0
    # A healthy periodic face cost must not raise the level again.
    for _ in range(500):
        for multiple in (.4,.4,1.4):
            policy.observe(multiple/max_fps)
    assert policy.level == 0


def test_five_consecutive_slow_checks_still_shed_load_one_step_at_a_time():
    policy = AdaptivePolicy(max_fps=10)
    for expected in (1,2,3):
        cost = policy.interval * 1.2
        for _ in range(4):
            policy.observe(cost)
        assert policy.level == expected-1
        policy.observe(cost)
        assert policy.level == expected
    for _ in range(50):
        policy.observe(.22)
    assert policy.level == 3


def test_mean_over_base_budget_only_recovers_to_fitting_intermediate_level():
    policy = overloaded_policy()
    # Mean 110ms exceeds the requested 100ms budget. Not five consecutive
    # slow checks, so this checks recovery independently of upward streaks.
    for _ in range(100):
        for seconds in (.06,.16):
            policy.observe(seconds)
    assert policy.level == 1
    assert policy.interval == pytest.approx(.135)


def test_regular_face_roi_burst_with_average_headroom_is_not_mistaken_for_a_stall():
    policy = overloaded_policy()
    # 180ms may be a real face+ROI pass. Three 40ms checks between these
    # bursts bring mean cost to 75ms, with >20% throughput headroom. The
    # two-budget maximum admits this work without admitting 800ms stalls.
    for _ in range(100):
        for seconds in (.04,.04,.04,.18):
            policy.observe(seconds)
    assert policy.level == 0


def test_rare_long_stalls_are_not_averaged_away_by_cheap_frames():
    policy = overloaded_policy()
    for _ in range(100):
        for _ in range(29):
            policy.observe(.01)
        policy.observe(.8)
    # Mean 36.3ms is deceptively small; the recurring eight-budget stall
    # must block recovery throughout the last thirty checks.
    assert policy.level == 3
    for _ in range(30):
        policy.observe(.01)
    assert policy.level == 2, 'One old stall must not block recovery forever either'


def test_intermediate_load_margin_does_not_oscillate_between_levels():
    policy = overloaded_policy()
    # Around the base throughput budget, without recovery headroom for level0.
    # It does fit intermediate levels; recovery must stop at level1 instead of
    # staying needlessly at level3 or oscillating between level0 and level1.
    levels = []
    for _ in range(200):
        for seconds in (.09,.11):
            policy.observe(seconds)
            levels.append(policy.level)
    assert levels[-1] == 1
    assert all(a >= b for a,b in zip(levels, levels[1:]))
    assert set(levels) <= {1, 2, 3}
    for _ in range(100):
        for seconds in (.04,.04,.14):
            policy.observe(seconds)
    assert policy.level == 0


def test_each_recovery_step_requires_thirty_fresh_checks():
    policy = overloaded_policy()
    for remaining in (2,1,0):
        previous = policy.level
        for _ in range(29):
            policy.observe(.01)
        assert policy.level == previous
        policy.observe(.01)
        assert policy.level == remaining


@pytest.mark.parametrize('invalid', [float('nan'),float('inf'),float('-inf'),-1.,None,
                                     True,False,'0.01',[],{},10**1000])
def test_invalid_measurements_never_count_toward_recovery_or_join_slow_streaks(invalid):
    policy = overloaded_policy()
    for _ in range(29):
        policy.observe(.01)
    policy.observe(invalid)
    assert policy.level == 3
    for _ in range(29):
        policy.observe(.01)
    assert policy.level == 3
    policy.observe(.01)
    assert policy.level == 2
    for _ in range(4):
        policy.observe(.2)
    policy.observe(invalid)
    policy.observe(.2)
    assert policy.level == 2


def test_long_session_retains_only_a_bounded_recent_latency_window():
    policy = AdaptivePolicy(max_fps=10,level=3)
    for _ in range(10000):
        # Intermediate band recovers to level1, without entering level0.
        policy.observe(.09)
    assert len(policy._recovery_window) == 30
    assert policy._recovery_window.maxlen == 30
    assert policy.level == 1
    assert 0 <= policy._fast <= 30 and 0 <= policy._slow < 5
    assert math.isfinite(policy.interval)
