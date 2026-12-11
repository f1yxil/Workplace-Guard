"""Correct temporal reporting and explicit diagnostic-only trust overrides."""
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import argparse

from workplace_guard.identity_evaluation import IdentityEvaluation, OWNER_SCENARIOS


class Clock:
    now = 0.
    def __call__(self):
        return self.now


def observe(observer, clock, at, state, basis="UNKNOWN_PERSON"):
    clock.now = at
    observer.observe({"state": state, "people_count": 1, "owner_basis": basis,
        "identity_debug": [{"track_id": 1, "identity_epoch": 1, "checked_at": at,
            "owner_basis": basis, "outcome": "face_not_found", "embedding": "PRIVATE_VECTOR"}]})


def test_unknown_runs_recovery_and_basis_are_time_weighted_not_repaint_counts():
    clock = Clock()
    observer = IdentityEvaluation("head_down", clock=clock, warmup_seconds=0.)
    observe(observer, clock, 0., "SAFE", "OWNER_FACE_CONFIRMED")
    observe(observer, clock, 1., "SAFE", "OWNER_TRACK_CONTINUITY")
    observe(observer, clock, 2., "UNKNOWN", "OWNER_REVERIFICATION_REQUIRED")
    for _ in range(100):
        observe(observer, clock, 2., "UNKNOWN", "OWNER_REVERIFICATION_REQUIRED")
    observe(observer, clock, 3., "UNKNOWN", "OWNER_REVERIFICATION_REQUIRED")
    observe(observer, clock, 4., "SAFE", "OWNER_FACE_CONFIRMED")
    report = observer.report()["identity_evaluation"]
    assert report["unknown_episodes_after_warmup"] == report["potential_false_unknown_episodes"] == 1
    assert report["longest_observed_unknown_seconds"] == 2.
    assert report["completed_unknown_durations_seconds"] == [2.]
    assert report["unknown_to_safe_recovery_seconds"] == [2.]
    assert report["owner_basis_duration_seconds"] == {"OWNER_FACE_CONFIRMED": 1.,
        "OWNER_TRACK_CONTINUITY": 1., "OWNER_REVERIFICATION_REQUIRED": 2.}
    assert "PRIVATE_VECTOR" not in json.dumps(report)
    assert "not_face_reappearance" in report["unknown_to_safe_recovery_scope"]


def test_long_result_gap_splits_unknown_and_cannot_fake_reverification_latency():
    clock = Clock()
    observer = IdentityEvaluation("owner", clock=clock, warmup_seconds=0., max_result_gap_seconds=1.)
    observe(observer, clock, 0., "SAFE")
    observe(observer, clock, 1., "UNKNOWN")
    observe(observer, clock, 10., "UNKNOWN")
    observe(observer, clock, 11., "SAFE")
    report = observer.report()["identity_evaluation"]
    assert report["longest_observed_unknown_seconds"] == 1.
    assert report["evaluated_state_duration_seconds"]["UNOBSERVED"] == 8.
    assert report["unknown_to_safe_recovery_seconds"] == []
    assert report["unknown_episodes_after_warmup"] == 2


@pytest.mark.parametrize("scenario", ["return", "replacement", "crossing", "camera_loss"])
def test_mixed_scenarios_do_not_claim_false_acceptance_from_the_initial_owner_phase(scenario):
    clock = Clock()
    observer = IdentityEvaluation(scenario, clock=clock, warmup_seconds=0.)
    observe(observer, clock, 0., "SAFE")
    observe(observer, clock, 1., "ALERT")
    report = observer.report()["identity_evaluation"]
    assert report["potential_false_safe_episodes"] is None
    assert report["potential_false_alert_episodes"] is None
    assert report["potential_false_unknown_episodes"] is None


@pytest.mark.parametrize("scenario", ["head_up", "head_down", "head_away"])
def test_head_scenarios_keep_owner_only_operator_label(scenario):
    assert scenario in OWNER_SCENARIOS
    observer = IdentityEvaluation(scenario, clock=Clock(), warmup_seconds=0.)
    observer.observe({"state": "UNKNOWN"})
    assert observer.report()["identity_evaluation"]["potential_false_unknown_episodes"] == 1


def load_tool(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location("test_"+name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_budget_override_is_in_memory_only_and_preserves_saved_settings(monkeypatch, tmp_path):
    script = load_tool("check_identity")
    from workplace_guard.settings import SettingsStore, defaults
    store = SettingsStore(tmp_path / "settings.json")
    original = defaults()
    store.save(original)
    content = store.path.read_bytes()
    runner = Mock(return_value=0)
    monkeypatch.setattr("workplace_guard.identity_evaluation.run_identity_check", runner)
    monkeypatch.setattr("workplace_guard.logging_setup.configure_logging", Mock())
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path))
    assert script.main(["--scenario", "head_away", "--seconds", "5", "--continuity-seconds", "5",
                        "--report", str(tmp_path / "report.json")]) == 0
    values = runner.call_args.args[0]
    assert values["owner_continuity_seconds"] == 5.
    assert values["owner_continuity_enabled"] is True
    assert store.path.read_bytes() == content


@pytest.mark.parametrize("value", ["1.9", "10.1", "nan", "inf"])
def test_cli_rejects_unsafe_or_unbounded_diagnostic_budget_before_camera(monkeypatch, value, tmp_path):
    script = load_tool("check_identity")
    runner = Mock(side_effect=AssertionError("camera must not start"))
    monkeypatch.setattr("workplace_guard.identity_evaluation.run_identity_check", runner)
    with pytest.raises(SystemExit):
        script.main(["--scenario", "owner", "--continuity-seconds", value, "--report", str(tmp_path / "out.json")])
    runner.assert_not_called()


def test_replay_requires_video_file_not_webcam_index_and_refuses_overwrite(tmp_path):
    script = load_tool("replay_identity")
    with pytest.raises(FileNotFoundError):
        script.replay_video(tmp_path / "0", destination=tmp_path / "out.json", roi=(0, 0, 4, 4))
    assert script.parse_roi("634,355,735,413") == (634, 355, 735, 413)
    for bad in ("0,0,0,4", "-1,0,4,4", "x,0,1,2", "1,2,3"):
        with pytest.raises(argparse.ArgumentTypeError):
            script.parse_roi(bad)
    fake_video = tmp_path / "input.mp4"
    fake_video.write_bytes(b"not decoded: report destination must be checked first")
    destination = tmp_path / "report.json"
    destination.write_text("ORIGINAL", encoding="utf-8")
    with pytest.raises(FileExistsError):
        script.replay_video(fake_video, destination=destination, roi=(0, 0, 4, 4))
    assert destination.read_text() == "ORIGINAL"


@pytest.mark.parametrize("values", [["0"], ["nan"], ["11"], ["disabled", "disabled"], ["x"]])
def test_replay_variants_are_explicit_and_bounded(values):
    with pytest.raises(ValueError):
        load_tool("replay_identity").variant_options(values)


def test_file_replay_uses_actual_first_pts_single_decoder_and_read_only_profile(monkeypatch, tmp_path):
    """A seek rounded just below its target cannot silently lose observations."""
    import sys
    from types import SimpleNamespace
    import cv2
    import numpy as np
    import workplace_guard.identity as identity_module
    import workplace_guard.yolo_detector as yolo_module
    import workplace_guard.pose_validator as pose_module
    import workplace_guard.paths as paths
    from workplace_guard.detection import Detection
    from workplace_guard.settings import defaults
    script = load_tool("replay_identity")
    source, profile_path, weight = (tmp_path / name for name in ("source.mp4", "profile.npz", "weights.pt"))
    source.write_bytes(b"fake file decoder test")
    profile_path.write_bytes(b"private owner profile - never changed")
    weight.write_bytes(b"offline model stub")
    original = profile_path.read_bytes()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda value: None))
    monkeypatch.setattr(paths, "resolve_model_path", lambda path: weight)
    monkeypatch.setattr(identity_module, "OwnerProfile", lambda path: SimpleNamespace(path=profile_path, load=lambda: object()))
    monkeypatch.setattr("workplace_guard.settings.SettingsStore.load", lambda self: defaults())
    class Detector:
        def __init__(self, *args, **kwargs):
            pass
        def warmup(self):
            pass
        def detect(self, frame):
            return [Detection((0, 0, 64, 64), .9)]
    monkeypatch.setattr(yolo_module, "YOLOPersonDetector", Detector)
    monkeypatch.setattr(pose_module, "PoseValidator", lambda *args: None)
    class Identity:
        def __init__(self, profile, **kwargs):
            self.clock = kwargs["clock"]
        def validate_models(self):
            pass
        def warmup(self):
            pass
        def update(self, frame, tracks, **kwargs):
            return [identity_module.IdentityResult(track.track_id, "owner", .9, "test",
                {"track_id": track.track_id, "identity_epoch": 1, "checked_at": self.clock(),
                 "state": "CONFIRMED_OWNER", "identity_state": "OWNER_CONFIRMED"},
                owner_basis="OWNER_FACE_CONFIRMED") for track in tracks]
    monkeypatch.setattr(identity_module, "FaceIdentity", Identity)
    captures = []
    class Decoder:
        def __init__(self, filename):
            assert filename == str(source.resolve()), "the tool must not open a device index"
            self.pts, self.closed = 0., False
            captures.append(self)
        def isOpened(self):
            return True
        def get(self, prop):
            return self.pts if prop == cv2.CAP_PROP_POS_MSEC else 64
        def set(self, prop, value):
            self.pts = value-.065
        def read(self):
            return True, np.zeros((64, 64, 3), dtype=np.uint8)
        def release(self):
            self.closed = True
    monkeypatch.setattr(cv2, "VideoCapture", Decoder)
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path))
    report = script.replay_video(source, destination=tmp_path / "report.json", roi=(0, 0, 64, 64),
        start=12., end=14., variants=("disabled", "2"), data_directory=tmp_path)
    assert report["source"]["processed_samples"] == 8
    assert all(row["identity_evaluation"]["invalid_statuses"] == 0 for row in report["variants"])
    assert all(row["identity_evaluation"]["startup_to_first_result_seconds"] == 0 for row in report["variants"])
    assert len(captures) == 1 and captures[0].closed
    assert report["camera_opened"] is False and report["os_actions_available"] is False
    assert report["profile_unchanged"] and profile_path.read_bytes() == original
