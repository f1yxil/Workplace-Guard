import json
from pathlib import Path
import sys

import pytest

from workplace_guard import config, paths


def write_config(tmp_path, values):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
    return path


def test_source_defaults_load_without_creating_user_config(monkeypatch, tmp_path):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    values = config.load_config()
    assert values["model"] == "models/yolo11n.pt"
    assert values["pose_model"] == "models/yolo11n-pose.pt"
    assert values["confirm_frames"] == 4
    assert values["debug_detections"] is False
    assert config.default_config_path() == paths.resource_path("config/defaults.json")
    assert not (tmp_path / "data").exists()


def test_explicit_partial_config_merges_with_defaults_relative_to_cwd(monkeypatch, tmp_path):
    write_config(tmp_path, {"confidence": 0.25, "confirm_frames": 5, "debug_detections": True})
    monkeypatch.chdir(tmp_path)
    values = config.load_config("settings.json")
    assert values["confidence"] == 0.25
    assert values["confirm_frames"] == 5
    assert values["debug_detections"] is True
    assert values["camera_backend"] == "auto"


def test_frozen_creates_writable_user_config_without_writing_install(monkeypatch, tmp_path):
    bundled_text = paths.resource_path("config/defaults.json").read_text(encoding="utf-8")
    install = tmp_path / "Program Files" / "WorkplaceGuard" / "_internal"
    bundled = install / "config" / "defaults.json"
    bundled.parent.mkdir(parents=True)
    bundled.write_text(bundled_text, encoding="utf-8")
    user = tmp_path / "LocalAppData" / "WorkplaceGuard"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(install), raising=False)
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(user))
    original_open = Path.open

    def read_only_install(path, mode="r", *args, **kwargs):
        if path.is_relative_to(install) and any(flag in mode for flag in "wax+"):
            raise PermissionError("Program Files is read-only")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", read_only_install)
    first = config.load_config()
    assert config.default_config_path() == user / "config.json"
    assert json.loads((user / "config.json").read_text(encoding="utf-8")) == first
    (user / "config.json").write_text('{"confirm_frames": 7}', encoding="utf-8")
    assert config.load_config()["confirm_frames"] == 7
    assert (user / "config.json").read_text(encoding="utf-8") == '{"confirm_frames": 7}'
    assert bundled.read_text(encoding="utf-8") == bundled_text
    assert list(install.rglob("*.json")) == [bundled]


def test_explicit_frozen_config_does_not_create_default(monkeypatch, tmp_path):
    # Emulate frozen behavior while retaining actual source bundled resources.
    monkeypatch.setattr(sys, "_MEIPASS", str(paths.resource_path("")), raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path / "data"))
    settings = write_config(tmp_path, {"detector": "hog"})
    assert config.load_config(settings)["detector"] == "hog"
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("values", [
    [], None, "camera", {"typo_confidence": 0.5},
    {"confirm_frames": True}, {"confirm_frames": 1.5}, {"confirm_frames": 0},
    {"camera_index": -1}, {"camera_index": False}, {"confidence": True},
    {"confidence": 1.1}, {"confidence": float("nan")},
    {"hog_threshold": float("inf")}, {"open_timeout": 0},
    {"lost_timeout": -1}, {"pose_cache_seconds": -0.1},
    {"imgsz": 300}, {"pose_imgsz": 0}, {"pose_threshold": "0.7"},
    {"match_iou": 0}, {"pose_keypoint_confidence": 0},
    {"debug_detections": 1}, {"detector": "unknown"}, {"camera_backend": "any"},
    {"model": None}, {"model": "model.onnx"}, {"pose_model": " "}, {"device": ""},
    {"hog_threshold": 10 ** 400},
])
def test_invalid_configuration_rejected(tmp_path, values):
    with pytest.raises(ValueError):
        config.load_config(write_config(tmp_path, values))


def test_missing_or_corrupt_config_has_actionable_error(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="missing.json"):
        config.load_config(missing)
    corrupt = tmp_path / "broken.json"
    corrupt.write_text('{"confidence":', encoding="utf-8")
    with pytest.raises(ValueError, match="broken.json"):
        config.load_config(corrupt)


def test_windows_utf8_bom_supported(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"confirm_frames": 5}', encoding="utf-8-sig")
    assert config.load_config(path)["confirm_frames"] == 5


def test_config_can_disable_pose_cache_and_use_finite_hog_score(tmp_path):
    values = config.load_config(write_config(tmp_path, {
        "pose_cache_seconds": 0, "hog_threshold": -0.5, "confidence": 0,
    }))
    assert values["pose_cache_seconds"] == 0
    assert values["hog_threshold"] == -0.5


def test_load_returns_independent_dictionary():
    first = config.load_config()
    first["confidence"] = 0.99
    assert config.load_config()["confidence"] == 0.3
