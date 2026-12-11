"""Data-only checks for the explicit real-camera evaluation protocol."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from workplace_guard.identity_evaluation import SCENARIOS, SCENARIO_INSTRUCTIONS, IdentityEvaluation, run_identity_check


class Clock:
    now = 0.

    def __call__(self):
        return self.now


def status(state="SAFE", *, checked=1., track=1, epoch=1, outcome="owner_match"):
    return {"state": state, "security_kind": "OWNER_ONLY", "people_count": 1,
            "identity_debug": [{"track_id": track, "identity_epoch": epoch,
                "checked_at": checked, "state": "CONFIRMED_OWNER", "outcome": outcome,
                "similarity": .65, "threshold": .45, "face_found": True}]}


def test_checks_are_deduplicated_per_track_epoch_and_actual_check():
    clock = Clock()
    observer = IdentityEvaluation("owner", clock=clock)
    observer.observe(status())
    clock.now = .2
    observer.observe(status())
    observer.observe(status(checked=.5))  # Out-of-order old result.
    observer.observe(status(track=2))
    observer.observe(status(epoch=2))  # A replacement identity epoch is distinct.
    observer.observe(status(epoch=2, checked=2.))
    report = observer.report()["identity_evaluation"]
    assert report["identity_checks"] == report["retained_rows"] == 4
    assert len(report["rows"]) == 4


def test_fractions_are_time_weighted_not_refresh_weighted_and_exclude_warmup():
    clock = Clock()
    observer = IdentityEvaluation("owner", clock=clock, warmup_seconds=2., max_result_gap_seconds=10.)
    clock.now = 10.
    observer.observe(status("UNKNOWN"))
    clock.now = 12.
    observer.observe(status("SAFE", checked=2.))
    for index in range(100):
        observer.observe(status("SAFE", checked=2.))
    clock.now = 15.
    observer.observe(status("UNKNOWN", checked=3.))
    clock.now = 16.
    observer.observe(status("UNKNOWN", checked=4.))
    report = observer.report()["identity_evaluation"]
    assert report["startup_to_first_result_seconds"] == 10.
    assert report["observed_seconds"] == 6.
    assert report["evaluated_seconds"] == 4.
    assert report["safe_fraction"] == .75
    assert report["evaluated_state_fractions"]["UNKNOWN"] == .25
    assert report["security_state_transitions"] == 2


def test_camera_or_inference_gap_is_unobserved_not_ten_seconds_of_stale_safe():
    clock = Clock()
    observer = IdentityEvaluation("owner", clock=clock, warmup_seconds=0.)
    observer.observe(status("SAFE"))
    clock.now = 10.
    observer.observe(status("SAFE", checked=2.))
    report = observer.report()["identity_evaluation"]
    assert report["result_gaps"] == 1
    assert report["evaluated_state_duration_seconds"]["UNOBSERVED"] == 8.
    assert report["safe_fraction"] == .2
    assert report["evaluated_state_fractions"]["UNOBSERVED"] == .8


@pytest.mark.parametrize("scenario", ["owner", "head_turn", "occlusion", "lighting"])
def test_operator_owner_scenarios_count_alert_episodes_without_claiming_far(scenario):
    clock = Clock()
    observer = IdentityEvaluation(scenario, clock=clock, warmup_seconds=0)
    for index, state in enumerate(["SAFE", "ALERT", "ALERT", "UNKNOWN", "ALERT", "SAFE"]):
        clock.now = float(index)
        observer.observe(status(state, checked=float(index)))
    report = observer.report()["identity_evaluation"]
    assert report["potential_false_alert_episodes"] == 2
    assert report["potential_false_safe_episodes"] is None
    assert "not_biometric_FAR_or_FRR" in report["scope"]
    assert "operator_supplied" in report["scenario_label_source"]
    assert "far" not in report and "frr" not in report


@pytest.mark.parametrize("scenario", ["visitor", "two_people"])
def test_other_person_scenarios_expose_potential_false_safe(scenario):
    clock = Clock()
    observer = IdentityEvaluation(scenario, clock=clock, warmup_seconds=0)
    observer.observe(status("UNKNOWN"))
    clock.now = 1.
    observer.observe(status("SAFE", checked=2.))
    clock.now = 2.
    observer.observe(status("SAFE", checked=3.))
    report = observer.report()["identity_evaluation"]
    assert report["potential_false_safe_episodes"] == 1
    assert report["potential_false_alert_episodes"] is None


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_report_is_bounded_and_does_not_keep_images_vectors_landmarks_or_free_text(scenario):
    clock = Clock()
    observer = IdentityEvaluation(scenario, clock=clock, max_rows=2)
    for index in range(4):
        value = status(checked=float(index))
        value["frame"] = b"PRIVATE_IMAGE"
        value["reason"] = "PRIVATE_FREE_TEXT"
        value["identity_debug"][0].update(embedding=["PRIVATE_VECTOR"], landmarks=["PRIVATE_LANDMARKS"],
            reason="PRIVATE_FREE_TEXT", image="PRIVATE_IMAGE", quality_metrics={"normalized_sharpness": 42., "secret": "PRIVATE_SECRET"})
        observer.observe(value)
        clock.now += 1.
    report = observer.report()["identity_evaluation"]
    assert report["identity_checks"] == 4
    assert report["retained_rows"] == report["discarded_rows"] == 2
    payload = json.dumps(report, allow_nan=False)
    assert "PRIVATE_" not in payload
    assert [row["checked_at"] for row in report["rows"]] == [2., 3.]
    assert report["rows"][0]["quality_metrics"] == {"normalized_sharpness": 42.}
    report["rows"][0]["similarity"] = 0  # Caller cannot mutate retained evidence.
    assert observer.report()["identity_evaluation"]["rows"][0]["similarity"] == .65


def test_duration_and_dedup_resources_are_bounded():
    clock = Clock()
    observer = IdentityEvaluation("owner", clock=clock, max_rows=2, max_seconds=3.)
    for index in range(300):
        observer.observe(status(track=index))
    assert len(observer._last_checked) <= 256
    clock.now = 3.1
    observer.observe(status(checked=4.))
    report = observer.report()["identity_evaluation"]
    assert report["duration_limit_reached"]
    assert report["identity_checks"] == 300
    assert report["retained_rows"] == 2


def test_no_data_means_no_measured_rate_and_all_fields_remain_json_safe():
    observer = IdentityEvaluation("owner", clock=Clock())
    report = observer.report()["identity_evaluation"]
    assert report["safe_fraction"] is None
    assert report["startup_to_first_result_seconds"] is None
    assert report["observed_seconds"] == report["identity_checks"] == 0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("value", [None, [], {}, {"state": []}, {"state": "BOGUS"}])
def test_invalid_status_does_not_crash_or_enter_statistics(value):
    observer = IdentityEvaluation("owner", clock=Clock())
    observer.observe(value)
    report = observer.report()["identity_evaluation"]
    assert report["invalid_statuses"] == 1
    assert report["state_sample_counts"] == {}


def test_backward_clock_result_is_ignored_without_negative_durations():
    clock = Clock()
    observer = IdentityEvaluation("owner", clock=clock)
    clock.now = 2.
    observer.observe(status())
    clock.now = 1.
    observer.observe(status("ALERT", checked=2.))
    report = observer.report()["identity_evaluation"]
    assert report["invalid_statuses"] == 1
    assert report["alert_episodes_after_warmup"] == 0


@pytest.mark.parametrize("kwargs", [{"scenario": "other"}, {"scenario": "owner", "max_rows": 0},
    {"scenario": "owner", "max_rows": True}, {"scenario": "owner", "max_seconds": 361},
    {"scenario": "owner", "warmup_seconds": float("nan")}, {"scenario": "owner", "warmup_seconds": -1}])
def test_invalid_protocol_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        IdentityEvaluation(**kwargs)


def test_runner_uses_real_monitor_observer_without_enrollment_or_alert_actions(monkeypatch):
    monkeypatch.setattr("workplace_guard.identity.OwnerProfile.load", Mock(return_value=object()))
    benchmark = Mock(return_value=0)
    monkeypatch.setitem(sys.modules, "workplace_guard.benchmark", SimpleNamespace(run_benchmark=benchmark))
    settings = {"debug_detections": False, "snapshots_enabled": True, "notifications_enabled": True,
                "protection_enabled": True, "protection_mode": "lock",
                "protection_notifications_enabled": True, "protection_events_enabled": True}
    assert run_identity_check(settings, scenario="occlusion", seconds=5., report_path="report.json") == 0
    args, values = benchmark.call_args
    assert args[0] == {"debug_detections": True, "snapshots_enabled": False, "notifications_enabled": False,
                       "protection_enabled": False, "protection_mode": "monitor",
                       "protection_notifications_enabled": False, "protection_events_enabled": False}
    assert settings["snapshots_enabled"] is True
    assert settings["protection_enabled"] is True and settings["protection_mode"] == "lock"
    assert values["mode"] == "monitor" and values["seconds"] == 5.
    assert isinstance(values["observer"], IdentityEvaluation)


@pytest.mark.parametrize("scenario", ["head_turn", "lighting"])
def test_new_owner_protocols_use_time_fractions_without_claiming_biometric_accuracy(scenario):
    clock = Clock()
    observer = IdentityEvaluation(scenario, clock=clock, warmup_seconds=0.)
    observer.observe(status("SAFE", checked=1.))
    clock.now = 2.
    observer.observe(status("UNKNOWN", checked=2., outcome="low_quality_face"))
    clock.now = 3.
    observer.observe(status("SAFE", checked=3.))
    report = observer.report()["identity_evaluation"]
    assert report["safe_fraction"] == pytest.approx(2 / 3)
    assert report["evaluated_state_fractions"]["UNKNOWN"] == pytest.approx(1 / 3)
    assert report["potential_false_alert_episodes"] == 0
    assert report["instructions"] == SCENARIO_INSTRUCTIONS[scenario]
    assert report["scope"] == "single_session_behavior_not_biometric_FAR_or_FRR"


def test_runner_requires_valid_existing_profile_before_opening_camera(monkeypatch):
    benchmark = Mock(side_effect=AssertionError("No camera without an enrolled owner"))
    monkeypatch.setitem(sys.modules, "workplace_guard.benchmark", SimpleNamespace(run_benchmark=benchmark))
    monkeypatch.setattr("workplace_guard.identity.OwnerProfile.load", Mock(return_value=None))
    with pytest.raises(ValueError, match="Профиль владельца не найден"):
        run_identity_check({}, scenario="owner", seconds=5)
    benchmark.assert_not_called()


def test_cli_explicit_directory_selects_existing_data_without_saving_profile(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "scripts" / "check_identity.py"
    spec = importlib.util.spec_from_file_location("check_identity_test", source)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    runner = Mock(return_value=0)
    monkeypatch.setattr("workplace_guard.identity_evaluation.run_identity_check", runner)
    monkeypatch.setattr("workplace_guard.logging_setup.configure_logging", Mock())
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path / "old"))
    directory = tmp_path / "Профиль владельца"
    directory.mkdir()
    assert script.main(["--scenario", "owner", "--seconds", "5", "--report", str(tmp_path / "out.json"),
                        "--data-dir", str(directory)]) == 0
    assert __import__("os").environ["WORKPLACE_GUARD_HOME"] == str(directory.resolve())
    assert list(directory.iterdir()) == []
    assert runner.call_args.kwargs["scenario"] == "owner"
