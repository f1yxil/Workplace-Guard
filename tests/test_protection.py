"""Protection safety scenarios. Native lock tests inject mocks, never user32."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from workplace_guard.platforms.base import RuntimePlatform
from workplace_guard.platforms.windows import WindowsPlatform
from workplace_guard.protection import (
    ProtectionConfig, ProtectionManager, ProtectionObservation, ProtectionPolicy, ProtectionTrack,
)


def config(**changes):
    return replace(ProtectionConfig(enabled=True, mode="windows_lock", delay_seconds=3), **changes)


def track(at, **changes):
    return replace(ProtectionTrack(
        track_id=1, identity_epoch=2, identity_state="NON_OWNER_CONFIRMED", checked_at=at,
        face_quality="VALID", non_owner_votes=5, consecutive_non_owner=5,
        visible=True, person_confirmed=True, outcome="strong_non_owner_match",
        negative_evidence_allowed=True, similarity=.1, non_owner_threshold=.37,
        valid_samples=5, face_confidence=.99,
    ), **changes)


def observation(at, **changes):
    return replace(ProtectionObservation(
        at, "ALERT", "NON_OWNER", "episode-1", (track(at),),
        camera_ready=True, models_ready=True, frame_at=at, confirmed=True), **changes)


def feed(policy, *, start=0, end=4, changes=None):
    return [policy.evaluate(observation(round(start + step * .25, 3), **(changes or {})))
            for step in range(int((end-start)/.25)+1)]


def test_default_policy_never_requests_actions_for_sustained_qualified_intruder():
    policy = ProtectionPolicy()
    assert {item.action for item in feed(policy, end=20)} == {"none"}
    assert not policy.config.enabled and policy.config.mode == "monitor"


@pytest.mark.parametrize("changes", [{"enabled": False}, {"mode": "monitor"}])
def test_either_opt_out_guard_prevents_lock(changes):
    assert {item.action for item in feed(ProtectionPolicy(config(**changes)))} == {"none"}


def test_qualified_intruder_requires_delay_and_independent_checks_then_one_lock():
    decisions = feed(ProtectionPolicy(config()), end=7)
    assert [item.action for item in decisions].count("warning") == 1
    assert [item.action for item in decisions].count("lock") == 1
    assert next(item for item in decisions if item.action == "warning").ready_at == 3
    assert decisions[12].action == "lock"
    assert all(item.action == "none" for item in decisions[13:])


def test_warning_before_lock_can_be_disabled_without_shortening_delay():
    decisions = feed(ProtectionPolicy(config(warning_before_lock=False)))
    assert not any(item.action == "warning" for item in decisions)
    assert next(i for i, item in enumerate(decisions) if item.action == "lock") == 12


def test_late_independent_proof_still_warns_for_two_seconds_before_lock():
    policy = ProtectionPolicy(config(min_confirmations=20))
    results = [(round(index*.3, 3), policy.evaluate(observation(round(index*.3, 3))))
               for index in range(35)]
    warnings = [(at, decision) for at, decision in results if decision.action == "warning"]
    locks = [(at, decision) for at, decision in results if decision.action == "lock"]
    assert len(warnings) == len(locks) == 1
    warning_at, warning = warnings[0]
    assert warning_at >= 6.0  # Twenty *additional* independent checks.
    assert warning.ready_at == warning_at + 2.0
    assert locks[0][0] >= warning.ready_at
    assert all(decision.action != "lock" for at, decision in results if at < warning.ready_at)


def test_late_prelock_warning_is_cancelled_by_health_failure_and_needs_fresh_proof():
    policy = ProtectionPolicy(config(min_confirmations=20))
    for index in range(21):
        decision = policy.evaluate(observation(round(index*.3, 3)))
    assert decision.action == "warning" and decision.ready_at == 8.0
    assert policy.evaluate(observation(6.3, camera_ready=False)).action == "none"
    results = [(round(6.6+index*.3, 3), policy.evaluate(observation(round(6.6+index*.3, 3))))
               for index in range(32)]
    warning_at, warning = next((at, item) for at, item in results if item.action == "warning")
    assert warning_at >= 12.6 and warning.ready_at >= warning_at+2
    assert next(at for at, item in results if item.action == "lock") >= warning.ready_at


@pytest.mark.parametrize("failure", ["quality", "new_epoch"])
def test_recovered_proof_cannot_use_a_previously_hidden_warning(failure):
    policy = ProtectionPolicy(config())
    assert feed(policy, end=.75)[-1].action == "warning"
    changes = ({"face_quality": "OCCLUDED"} if failure == "quality" else {"identity_epoch": 3})
    assert policy.evaluate(observation(1., tracks=(track(1., **changes),))).action == "none"
    # A new epoch remains changed; an occluded face becomes valid again.
    changes = {} if failure == "quality" else {"identity_epoch": 3}
    results = [(round(1.25+step*.25, 3), policy.evaluate(observation(round(1.25+step*.25, 3),
        tracks=(track(round(1.25+step*.25, 3), **changes),)))) for step in range(25)]
    warned_at, warning = next((at, item) for at, item in results if item.action == "warning")
    assert warning.ready_at >= warned_at+2
    assert next(at for at, item in results if item.action == "lock") >= warning.ready_at


@pytest.mark.parametrize("state,kind", [("UNKNOWN", "UNCERTAIN"), ("SAFE", "OWNER"), ("NO_PERSON", "NO_PERSON")])
def test_transient_unknown_or_owner_cannot_request_any_action(state, kind):
    assert {item.action for item in feed(ProtectionPolicy(config()), changes={"state": state, "kind": kind})} == {"none"}


@pytest.mark.parametrize("quality,outcome", [("LOW_QUALITY", "low_quality_face"), ("OCCLUDED", "face_occluded"),
    ("FACE_NOT_FOUND", "face_not_found"), ("UNCERTAIN", "uncertain_match")])
def test_poor_face_never_locks_even_when_old_non_owner_is_held(quality, outcome):
    policy = ProtectionPolicy(config())
    for step in range(40):
        at = step * .25
        assert policy.evaluate(observation(at, tracks=(track(at, face_quality=quality, outcome=outcome),))).action == "none"


@pytest.mark.parametrize("changes", [
    {"negative_evidence_allowed": False}, {"face_confidence": .9},
    {"similarity": .42}, {"non_owner_votes": 2}, {"consecutive_non_owner": 2},
    {"valid_samples": 2}, {"identity_state": "IDENTITY_UNCERTAIN"},
    {"identity_state": "OWNER_CONFIRMED"}, {"visible": False},
    {"person_confirmed": False}, {"owner_previously_confirmed": True},
    {"similarity": float("nan")}, {"face_confidence": None}, {"checked_at": None},
])
def test_missing_or_weak_biometric_proof_is_not_an_os_lock(changes):
    policy = ProtectionPolicy(config())
    for step in range(20):
        at = step * .25
        assert policy.evaluate(observation(at, tracks=(track(at, **changes),))).action == "none"


@pytest.mark.parametrize("changes", [{"camera_ready": False}, {"models_ready": False}, {"confirmed": False},
    {"frame_at": None}, {"frame_at": -50}, {"frame_at": float("nan")}])
def test_errors_and_stale_results_do_not_lock(changes):
    assert {item.action for item in feed(ProtectionPolicy(config()), changes=changes)} == {"none"}


def test_repainting_one_identity_check_cannot_accumulate_confirmations():
    policy = ProtectionPolicy(config())
    old = track(0)
    assert {policy.evaluate(observation(step*.02, tracks=(old,))).action for step in range(300)} == {"none"}


def test_submillisecond_checks_do_not_fake_independent_evidence():
    policy = ProtectionPolicy(config())
    for at in (0., .001, .002):
        assert policy.evaluate(observation(at)).action == "none"
    assert policy.evaluate(observation(3.1)).action == "none"


def test_delayed_stale_checks_before_episode_are_not_counted():
    policy = ProtectionPolicy(config())
    for at in (1., 1.1, 1.2, 1.3):
        assert policy.evaluate(observation(at, tracks=(track(.9),))).action == "none"


def test_initial_confirmation_is_not_recounted_as_additional_protection_evidence():
    policy = ProtectionPolicy(config(min_confirmations=3))
    assert policy.evaluate(observation(0)).action == "none"
    assert policy.evaluate(observation(.25)).action == "none"
    assert policy.evaluate(observation(.5)).action == "none"
    assert policy.evaluate(observation(.75)).action == "warning"


@pytest.mark.parametrize("counted", [False, True])
def test_silent_analysis_stall_cannot_reuse_old_countdown(counted):
    policy = ProtectionPolicy(config(warning_before_lock=False))
    policy.evaluate(observation(0))
    if counted:
        feed(policy, start=.25, end=2.75)
    for at in (20., 20.25, 20.5, 20.75):
        assert policy.evaluate(observation(at)).action == "none"
    assert all(item.action == "none" for item in feed(policy, start=21, end=22.75))
    assert policy.evaluate(observation(23.)).action == "lock"


@pytest.mark.parametrize("kind,state", [("UNVERIFIED_PERSON", "ALERT"), ("ADDITIONAL_PERSON", "WARNING")])
def test_unverified_presence_and_owner_with_second_person_can_only_warn(kind, state):
    policy = ProtectionPolicy(config())
    uncertain = track(0, identity_state="IDENTITY_UNCERTAIN", face_quality="FACE_NOT_FOUND")
    actions = [item.action for item in feed(policy, end=10,
        changes={"kind": kind, "state": state, "tracks": (uncertain,)})]
    assert actions.count("warning") == 1 and "lock" not in actions


def test_confirmed_owner_prohibits_lock_even_if_input_incorrectly_says_alert():
    policy = ProtectionPolicy(config())
    owner = track(0, track_id=2, identity_state="OWNER_CONFIRMED")
    for step in range(25):
        at = step*.25
        assert policy.evaluate(observation(at, tracks=(track(at), owner))).action == "none"


@pytest.mark.parametrize("quality", ["FACE_NOT_FOUND", "LOW_QUALITY", "OCCLUDED", "IDENTITY_UNCERTAIN"])
@pytest.mark.parametrize("person_confirmed", [True, False])
def test_temporarily_unrecognized_former_owner_and_non_owner_only_warn(quality, person_confirmed):
    policy = ProtectionPolicy(config())
    owner = track(0, track_id=2, identity_state=quality,
                  owner_previously_confirmed=True, person_confirmed=person_confirmed)
    results = [policy.evaluate(observation(step*.25, tracks=(track(step*.25), owner)))
               for step in range(40)]
    assert [item.action for item in results].count("warning") == 1
    assert not any(item.action == "lock" for item in results)
    assert next(item for item in results if item.action == "warning").reason == "former_owner_temporarily_unverified"


def test_warning_mode_never_invokes_lock():
    actions = [item.action for item in feed(ProtectionPolicy(config(mode="warning")))]
    assert actions.count("warning") == 1 and "lock" not in actions


def test_new_person_epoch_cannot_inherit_old_action_evidence():
    policy = ProtectionPolicy(config(warning_before_lock=False))
    feed(policy, end=2.75)
    assert policy.evaluate(observation(3, tracks=(track(3, identity_epoch=3),))).action == "none"
    for step in range(1, 12):
        at = 3 + step*.25
        assert policy.evaluate(observation(at, tracks=(track(at, identity_epoch=3),))).action == "none"
    assert policy.evaluate(observation(6, tracks=(track(6, identity_epoch=3),))).action == "lock"


@pytest.mark.parametrize("interruption", ["camera", "quality", "unknown"])
def test_interruption_cancels_countdown_and_requires_new_delay(interruption):
    policy = ProtectionPolicy(config(warning_before_lock=False))
    feed(policy, end=2.75)
    bad = ({"camera_ready": False} if interruption == "camera" else
           {"state": "UNKNOWN"} if interruption == "unknown" else
           {"tracks": (track(3, face_quality="OCCLUDED"),)})
    assert policy.evaluate(observation(3, **bad)).action == "none"
    assert policy.evaluate(observation(3.25)).action == "none"
    assert all(item.action == "none" for item in feed(policy, start=3.5, end=6))
    assert policy.evaluate(observation(6.25)).action == "lock"


def test_dismissing_warning_cancels_lock_for_entire_current_incident():
    policy = ProtectionPolicy(config())
    assert any(item.action == "warning" for item in feed(policy, end=.75))
    policy.dismiss("episode-1")
    assert {item.action for item in feed(policy, start=1, end=20)} == {"none"}


def test_reset_and_restart_ten_times_do_not_rearm_same_incident():
    policy = ProtectionPolicy(config(warning_before_lock=False))
    assert any(item.action == "lock" for item in feed(policy))
    for cycle in range(10):
        policy.reset()
        assert policy.evaluate(observation(5 + cycle)).action == "none"


def test_cooldown_does_not_relock_for_new_event_right_after_unlock():
    policy = ProtectionPolicy(config(warning_before_lock=False, cooldown_seconds=10))
    assert any(item.action == "lock" for item in feed(policy))
    assert policy.evaluate(observation(4.25, incident_id="episode-2")).reason == "protection_cooldown"
    assert policy.evaluate(observation(13.25, incident_id="episode-2")).action == "none"


@pytest.mark.parametrize("at", [float("nan"), float("inf"), True, None])
def test_invalid_clock_fails_closed(at):
    assert ProtectionPolicy(config()).evaluate(observation(at)).action == "none"


def test_backwards_clock_cancels_existing_proof():
    policy = ProtectionPolicy(config(warning_before_lock=False))
    feed(policy, end=2.75)
    assert policy.evaluate(observation(1)).reason == "invalid_or_reversed_clock"
    assert policy.evaluate(observation(3)).action == "none"


@pytest.mark.parametrize("values", [{}, {"at": 0, "tracks": None}, {"at": 0, "tracks": [{}]},
                                     {"at": 0, "tracks": [{"evidence": None}]}])
def test_malformed_observation_never_reaches_actions(values):
    assert ProtectionPolicy(config()).evaluate(values).action == "none"


@pytest.mark.parametrize("changes", [{"enabled": 1}, {"warning_before_lock": 1}, {"mode": "lock"},
    {"delay_seconds": 2.9}, {"delay_seconds": float("nan")}, {"min_confirmations": 2},
    {"min_confirmations": True}, {"cooldown_seconds": 0}])
def test_unsafe_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        config(**changes)


@pytest.mark.parametrize("source", [lambda **v: SimpleNamespace(**v), lambda **v: v])
def test_explicit_and_default_settings_are_supported(source):
    assert not ProtectionConfig.from_settings(source()).enabled
    settings = source(protection_enabled=True, protection_mode="warning", protection_delay_seconds=7)
    assert ProtectionConfig.from_settings(settings) == ProtectionConfig(enabled=True, mode="warning", delay_seconds=7)


def test_mapping_requires_explicit_quality_and_health():
    sample = track(1)
    evidence = {name: getattr(sample, name) for name in (
        "identity_epoch", "identity_state", "checked_at", "face_quality", "non_owner_votes", "outcome",
        "negative_evidence_allowed", "similarity", "non_owner_threshold", "valid_samples", "face_confidence")}
    evidence["consecutive_mismatches"] = sample.consecutive_non_owner
    mapped = ProtectionObservation.from_mapping({"at": 1., "state": "ALERT", "kind": "NON_OWNER",
        "incident_id": "episode-1", "camera_ready": True, "models_ready": True, "confirmed": True,
        "frame_at": 1., "tracks": [{"track_id": 1, "state": "confirmed", "visible": True, "evidence": evidence}]})
    assert mapped.tracks[0].qualified_negative(1)
    assert not ProtectionObservation.from_mapping({"at": 1, "tracks": [{"track_id": 1}]}).tracks[0].qualified_negative(1)


def test_manager_defaults_to_dry_run_even_with_injected_native_callback():
    lock = Mock()
    manager = ProtectionManager(config(warning_before_lock=False), lock_session=lock)
    results = [manager.apply(observation(step*.25)) for step in range(20)]
    assert any(item.action == "lock" for item in results)
    lock.assert_not_called()


def test_only_explicit_live_injected_action_is_requested_once():
    lock = Mock(return_value=True)
    manager = ProtectionManager(config(warning_before_lock=False), lock_session=lock, dry_run=False)
    results = [manager.apply(observation(step*.25)) for step in range(40)]
    lock.assert_called_once_with()
    assert sum(item.performed for item in results) == 1


@pytest.mark.parametrize("failure", [False, OSError("denied")])
def test_native_action_failure_does_not_loop(failure):
    lock = Mock(side_effect=failure) if isinstance(failure, Exception) else Mock(return_value=failure)
    manager = ProtectionManager(config(warning_before_lock=False), lock_session=lock, dry_run=False)
    results = [manager.apply(observation(step*.25)) for step in range(40)]
    lock.assert_called_once()
    assert any(item.error for item in results) and not any(item.performed for item in results)


def test_warning_callback_receives_decision_and_missing_backend_is_safe():
    warning = Mock()
    manager = ProtectionManager(config(mode="warning"), show_warning=warning, dry_run=False)
    for step in range(20):
        manager.apply(observation(step*.25))
    warning.assert_called_once()
    assert warning.call_args.args[0].action == "warning"
    unsupported = ProtectionManager(config(warning_before_lock=False), dry_run=False)
    assert any(unsupported.apply(observation(step*.25)).error for step in range(20))


@pytest.mark.parametrize("failure", ["missing", "refused", "exception"])
def test_failed_prelock_warning_vetoes_native_lock_for_the_entire_incident(failure):
    lock = Mock(return_value=True)
    callback = (None if failure == "missing" else Mock(return_value=False)
                if failure == "refused" else Mock(side_effect=RuntimeError("Qt display failed")))
    manager = ProtectionManager(config(), show_warning=callback, lock_session=lock, dry_run=False)
    results = [manager.apply(observation(step*.25)) for step in range(80)]
    assert any(item.error for item in results)
    assert not any(item.action == "lock" for item in results)
    lock.assert_not_called()


def test_generic_platform_cannot_fake_system_authentication():
    with pytest.raises(NotImplementedError):
        RuntimePlatform().lock_session()


def test_windows_native_api_is_lazy_and_mocked_success_only_means_initiated(monkeypatch):
    import ctypes
    import workplace_guard.platforms.windows as windows
    native = Mock()
    native.LockWorkStation.return_value = 1
    dll = Mock(return_value=native)
    monkeypatch.setattr(windows.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", dll, raising=False)
    platform = WindowsPlatform()
    assert platform.capabilities()["system_lock_supported"]
    assert not platform.capabilities()["system_lock_enabled"]
    dll.assert_not_called()
    assert platform.lock_session() is True  # Mock only: never loads user32.
    dll.assert_called_once_with("user32", use_last_error=True)
    native.LockWorkStation.assert_called_once_with()


def test_mock_native_failure_preserves_error_and_never_calls_real_user32(monkeypatch):
    import ctypes
    import workplace_guard.platforms.windows as windows
    native = Mock()
    native.LockWorkStation.return_value = 0
    monkeypatch.setattr(windows.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=native), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    with pytest.raises(OSError) as error:
        WindowsPlatform().lock_session()
    assert error.value.errno == 5


def test_windows_adapter_refuses_native_lock_on_another_os(monkeypatch):
    import workplace_guard.platforms.windows as windows
    monkeypatch.setattr(windows.sys, "platform", "darwin")
    with pytest.raises(NotImplementedError):
        WindowsPlatform().lock_session()


@pytest.mark.parametrize("name", ["darwin", "linux"])
def test_windows_lock_settings_migrate_to_monitor_only_on_another_os(name):
    from workplace_guard.platforms import get_platform
    original = {"camera_backend": "auto", "protection_enabled": True,
                "protection_mode": "windows_lock", "identity_threshold": .62}
    result = get_platform(name).normalize_camera_settings(original)
    assert result["protection_mode"] == "monitor" and result["protection_enabled"] is False
    assert result["identity_threshold"] == .62
    assert original["protection_enabled"] is True


def test_windows_lock_settings_are_preserved_only_on_windows():
    settings = {"protection_enabled": True, "protection_mode": "windows_lock"}
    assert WindowsPlatform().normalize_camera_settings(settings) == settings
