from pathlib import Path
import sys

from workplace_guard import paths


def test_source_resources_are_independent_of_working_directory(monkeypatch, tmp_path):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.chdir(tmp_path)
    expected = Path(paths.__file__).resolve().parent.parent
    assert paths.resource_path("config/defaults.json") == expected / "config/defaults.json"
    assert paths.resolve_model_path("models/yolo11n.pt") == expected / "models/yolo11n.pt"


def test_frozen_resources_use_meipass_not_executable_or_cwd(monkeypatch, tmp_path):
    bundle = tmp_path / "Program Files" / "WorkplaceGuard" / "_internal"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.resource_path("config/defaults.json") == bundle / "config/defaults.json"
    assert paths.resolve_model_path("models/yolo11n.pt") == bundle / "models/yolo11n.pt"
    assert not bundle.exists()


def test_absolute_model_path_preserved_in_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path / "bundle"), raising=False)
    custom = tmp_path / "my-models" / "person.pt"
    assert paths.resolve_model_path(custom) == custom


def test_windows_user_data_is_outside_install_and_not_created(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("WORKPLACE_GUARD_HOME", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "profile"))
    assert paths.user_data_dir() == tmp_path / "profile" / "WorkplaceGuard"
    assert not (tmp_path / "profile").exists()


def test_windows_missing_localappdata_falls_back_to_home(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("WORKPLACE_GUARD_HOME", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert paths.user_data_dir() == tmp_path / "AppData" / "Local" / "WorkplaceGuard"


def test_source_user_data_stays_in_project(monkeypatch, tmp_path):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delenv("WORKPLACE_GUARD_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.user_data_dir() == paths.resource_path(".cache/WorkplaceGuard")


def test_environment_override_applies_to_source_and_bundle(monkeypatch, tmp_path):
    override = tmp_path / "portable" / "data"
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(override))
    for frozen in (False, True):
        monkeypatch.setattr(sys, "frozen", frozen, raising=False)
        assert paths.user_data_dir() == override
        assert not override.exists()


def test_source_haar_uses_installed_opencv_data_not_cwd(monkeypatch, tmp_path):
    import cv2

    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.resolve_haar_cascade_path() == Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def test_frozen_haar_never_falls_back_to_developer_opencv(monkeypatch, tmp_path):
    import cv2

    bundle = tmp_path / "Рабочее место" / "_internal"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(cv2.data, "haarcascades", str(tmp_path / "developer-only"))
    assert paths.resolve_haar_cascade_path() == bundle / "cv2/data/haarcascade_frontalface_default.xml"
    assert not paths.resolve_haar_cascade_path().exists()
