"""Offline screen-layout replay contracts; no camera or real model inference."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def load_tool():
    path = Path(__file__).resolve().parents[1] / "scripts" / "replay_identity.py"
    spec = importlib.util.spec_from_file_location("replay_timeline_test_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_refinement_is_explicit_and_does_not_change_two_second_budget():
    script = load_tool()
    baseline, refined = script.variant_options(["2", "2-refined"])
    assert baseline["label"] == "continuity_2s"
    assert refined["label"] == "continuity_2s_refined"
    assert baseline["seconds"] == refined["seconds"] == 2.
    assert baseline["enabled"] is refined["enabled"] is True
    assert baseline["refine_faces"] is False
    assert refined["refine_faces"] is True
    assert [v["label"] for v in script.variant_options(["disabled", "2", "5"])] == [
        "face_only_legacy", "continuity_2s", "continuity_5s"]
    with pytest.raises(ValueError, match="Duplicate"):
        script.variant_options(["2-refined", "2-refined"])


def test_layout_change_and_normalization_keep_one_person_geometry():
    script = load_tool()
    change = script.parse_roi_change("27.2:254,249,1193,671")
    schedule, size = script._layout_schedule((634, 365, 740, 416), [change], 1280)
    assert size == (1280, 720)
    assert script._active_roi(schedule, 26.8) == (634, 365, 740, 416)
    assert script._active_roi(schedule, 27.2) == (254, 249, 1193, 671)
    assert script._active_roi(schedule, 115.) == (254, 249, 1193, 671)
    unchanged, size = script._layout_schedule((0, 0, 64, 64), [], None)
    assert unchanged == [(0., (0, 0, 64, 64))] and size is None


@pytest.mark.parametrize("value", ["nan:0,0,1,1", "inf:0,0,1,1", "-1:0,0,1,1", "1:0,0,0,1", "1,0,0,1,1"])
def test_bad_layout_cli_argument_is_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        load_tool().parse_roi_change(value)


@pytest.mark.parametrize("changes,width", [
    ([(1., (0, 0, 64, 64))]*9, None),
    ([(2., (0, 0, 64, 64)), (1., (0, 0, 64, 64))], None),
    ([(1., (0, 0, 64, 64)), (1., (0, 0, 64, 64))], None),
    ([(float("nan"), (0, 0, 64, 64))], None),
    ([(1., (0, 0, 0, 64))], None),
    ([], True), ([], 63), ([], 3841),
    ([(1., (0, 0, 128, 64))], 1280),
])
def test_layout_limits_reject_unsafe_dimensions_or_face_distortion(changes, width):
    with pytest.raises(ValueError):
        load_tool()._layout_schedule((0, 0, 64, 64), changes, width)


@pytest.fixture
def fake_replay(monkeypatch, tmp_path):
    import cv2
    import workplace_guard.identity as identity_module
    from workplace_guard.detection import Detection
    from workplace_guard.settings import defaults

    script = load_tool()
    source = tmp_path / "screen-recording.mp4"
    source.write_bytes(b"Fake offline decoder input, not a device")
    profile_path = tmp_path / "private-profile.npz"
    profile_path.write_bytes(b"PRIVATE_BIOMETRIC_PROFILE_MUST_NOT_CHANGE")
    weight = tmp_path / "offline.pt"
    weight.write_bytes(b"offline model stub")
    settings = defaults() | {"identity_threshold": .63, "identity_hold_seconds": 2.}
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda value: None))
    monkeypatch.setattr("workplace_guard.paths.resolve_model_path", lambda value: weight)
    monkeypatch.setattr("workplace_guard.settings.SettingsStore.load", lambda self: dict(settings))
    monkeypatch.setattr(identity_module, "OwnerProfile", lambda value: SimpleNamespace(
        path=profile_path, load=lambda: object()))
    captured_shapes, constructors, identity_shapes, decoders = [], [], [], []

    class Decoder:
        def __init__(self, filename):
            assert filename == str(source.resolve())
            self.pts = 0.
            self.closed = False
            decoders.append(self)
        def isOpened(self):
            return True
        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 320
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 240
            return self.pts
        def set(self, prop, value):
            assert prop == cv2.CAP_PROP_POS_MSEC
            self.pts = value
        def read(self):
            return True, np.full((240, 320, 3), 90, dtype=np.uint8)
        def release(self):
            self.closed = True

    class Detector:
        def __init__(self, *args, **kwargs):
            pass
        def warmup(self):
            pass
        def detect(self, frame):
            captured_shapes.append(frame.shape)
            return [Detection((0, 0, frame.shape[1], frame.shape[0]), .95)]

    class Identity:
        def __init__(self, profile, **kwargs):
            self.clock = kwargs["clock"]
            constructors.append(kwargs)
        def validate_models(self):
            pass
        def warmup(self):
            pass
        def update(self, frame, tracks, **kwargs):
            identity_shapes.append(frame.shape)
            return [identity_module.IdentityResult(track.track_id, "owner", .8, "test", {
                "track_id": track.track_id, "checked_at": self.clock(), "state": "CONFIRMED_OWNER",
                "identity_state": "OWNER_CONFIRMED", "threshold": .63, "similarity": .8,
                "negative_evidence_allowed": False,
                "quality_metrics": {"head_roll_degrees": 3., "head_yaw_proxy": .2,
                    "head_pitch_proxy": .1, "PRIVATE_QUALITY_VECTOR": np.arange(128)},
                "embedding": "PRIVATE_EMBEDDING", "landmarks": "PRIVATE_LANDMARKS",
                "image": "PRIVATE_IMAGE", "appearance": "PRIVATE_APPEARANCE"
            }, owner_basis="OWNER_FACE_CONFIRMED") for track in tracks]

    monkeypatch.setattr(cv2, "VideoCapture", Decoder)
    monkeypatch.setattr("workplace_guard.yolo_detector.YOLOPersonDetector", Detector)
    monkeypatch.setattr("workplace_guard.pose_validator.PoseValidator", lambda *args: None)
    monkeypatch.setattr(identity_module, "FaceIdentity", Identity)
    return SimpleNamespace(script=script, source=source, profile=profile_path, constructors=constructors,
        decoders=decoders, capture_shapes=captured_shapes, identity_shapes=identity_shapes,
        destination=tmp_path / "report.json", settings=settings, directory=tmp_path)


def test_same_decoder_two_layouts_refinement_pair_and_private_timeline(fake_replay):
    f = fake_replay
    original = f.profile.read_bytes()
    result = f.script.replay_video(f.source, destination=f.destination, roi=(0, 0, 80, 40),
        start=0., end=2., sample_fps=4., variants=("2", "2-refined"), data_directory=f.directory,
        roi_changes=[(1., (80, 40, 160, 80))], normalize_width=128)
    assert result["passed"] and result["profile_unchanged"]
    assert f.profile.read_bytes() == original
    assert len(f.decoders) == 1 and f.decoders[0].closed
    assert result["camera_opened"] is result["os_actions_available"] is False
    assert result["source"]["processed_samples"] == 8
    assert result["source"]["normalized_frame_size"] == [128, 64]
    assert result["source"]["roi_changes"] == [{"video_seconds": 1., "roi": [80, 40, 160, 80]}]
    assert len(f.capture_shapes) == 8 and set(f.capture_shapes) == {(64, 128, 3)}
    assert set(f.identity_shapes) == {(64, 128, 3)}
    assert [c["refine_faces"] for c in f.constructors] == [False, True]
    assert all(c["threshold"] == .63 and c["hold_seconds"] == 2.
               and c["continuity_seconds"] == 2. for c in f.constructors)
    assert [v["variant"] for v in result["variants"]] == ["continuity_2s", "continuity_2s_refined"]
    for variant in result["variants"]:
        assert variant["biometric_hold_seconds"] == 2.
        assert len(variant["frame_timeline"]) == 8
        for index, row in enumerate(variant["frame_timeline"]):
            assert row["video_seconds"] == index / 4
            assert row["security_state"] in {"UNKNOWN", "SAFE"}
            assert row["tracks"][0]["threshold"] == .63
            assert row["tracks"][0]["negative_evidence_allowed"] is False
            assert row["tracks"][0]["person_state"] in {"candidate", "confirmed"}
    serialized = f.destination.read_text(encoding="utf-8")
    assert "PRIVATE_" not in serialized
    assert any("negative_evidence_allowed=False" in value for value in result["limitations"])
    assert result["comparison"][0]["baseline_variant"] == "continuity_2s"


def test_outside_later_roi_closes_decoder_without_saving_report(fake_replay):
    f = fake_replay
    with pytest.raises(ValueError, match="Every complete ROI"):
        f.script.replay_video(f.source, destination=f.destination, roi=(0, 0, 80, 40),
            start=0., end=2., variants=("2",), data_directory=f.directory,
            roi_changes=[(1., (300, 0, 80, 40))])
    assert len(f.decoders) == 1 and f.decoders[0].closed
    assert not f.destination.exists()


def test_cli_passes_layout_checkpoints_and_normalization_without_running_camera(monkeypatch, tmp_path):
    script = load_tool()
    runner = Mock(return_value={"passed": True})
    monkeypatch.setattr(script, "replay_video", runner)
    assert script.main(["--video", str(tmp_path / "source.mp4"), "--report", str(tmp_path / "out.json"),
        "--roi", "634,365,740,416", "--roi-change", "27.2:254,249,1193,671",
        "--normalize-width", "1280", "--variants", "2", "2-refined"]) == 0
    assert runner.call_args.kwargs["roi_changes"] == [(27.2, (254, 249, 1193, 671))]
    assert runner.call_args.kwargs["normalize_width"] == 1280
    assert runner.call_args.kwargs["variants"] == ["2", "2-refined"]
