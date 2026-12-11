"""Self-test must never erase or recover the user's existing data."""

from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from workplace_guard import self_test
from workplace_guard.detection import DetectorError
from workplace_guard.events import EventStore
from workplace_guard.identity import IdentityError, OwnerProfile
from workplace_guard.security import SecurityDecision


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    root = tmp_path / "профиль пользователя"
    root.mkdir()
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(root))
    return root


@pytest.fixture
def light_checks(monkeypatch):
    for name in ("_check_modules", "_check_yolo", "_check_pose", "_check_haar", "_check_face_models"):
        monkeypatch.setattr(self_test, name, lambda *args: "test substitute")


def file_contents(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_self_test_preserves_journal_owner_and_snapshots(data_root, light_checks):
    store = EventStore(data_root / "events.sqlite3")
    store.append("security_change", SecurityDecision("ALERT", "keep event", 1, False, .8))
    profile = OwnerProfile(data_root / "owner")
    samples = []
    for index in range(3):
        value = np.ones(128, dtype=np.float32)
        value[index] += 3
        samples.append(value)
    profile.enroll(samples)
    (data_root / "snapshots").mkdir()
    (data_root / "snapshots" / "event.jpg").write_bytes(b"keep snapshot")
    (data_root / "settings.json").write_text('{"identity_threshold": 0.51}', encoding="utf-8")
    before = file_contents(data_root)

    assert self_test.run_self_test("unused.pt", "unused-pose.pt")

    assert file_contents(data_root) == before
    rows = store.query()
    assert len(rows) == 1
    assert rows[0]["reason"] == "keep event"


def test_sqlite_check_uses_new_database_even_if_user_journal_is_corrupt(data_root):
    journal = data_root / "events.sqlite3"
    journal.write_bytes(b"corrupt but must not overwrite")
    assert "isolated" in self_test._check_sqlite()
    assert journal.read_bytes() == b"corrupt but must not overwrite"
    assert list(data_root.iterdir()) == [journal]


@pytest.mark.parametrize("contents", ["{broken", "[]", '{"identity_threshold": -1}', '{"unknown_field": true}'])
def test_corrupt_settings_fail_without_recovery_writes(data_root, light_checks, capsys, contents):
    path = data_root / "settings.json"
    path.write_text(contents, encoding="utf-8")
    assert not self_test.run_self_test("unused.pt", "unused-pose.pt")
    assert "FAIL: config and settings" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == contents
    assert not list(data_root.glob("*.bak"))


def test_corrupt_cli_config_is_detected_without_overwriting(data_root):
    path = data_root / "config.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="конфигурацию"):
        self_test._check_settings()
    assert path.read_text(encoding="utf-8") == "{broken"


def test_first_run_diagnostics_do_not_register_owner(data_root, light_checks):
    assert self_test.run_self_test("unused.pt", "unused-pose.pt")
    assert not (data_root / "owner").exists()
    assert not (data_root / "settings.json").exists()
    assert not (data_root / "events.sqlite3").exists()


def test_cleanup_retries_transient_windows_directory_lock(data_root, monkeypatch):
    cleanup = self_test.tempfile.TemporaryDirectory.cleanup
    attempts = []

    def temporarily_busy(directory):
        attempts.append(directory.name)
        if len(attempts) < 3:
            error = OSError("temporary Windows lock")
            error.winerror = 145
            raise error
        cleanup(directory)

    monkeypatch.setattr(self_test.tempfile.TemporaryDirectory, "cleanup", temporarily_busy)
    monkeypatch.setattr(self_test.time, "sleep", lambda _delay: None)
    with self_test._temporary_check_directory(data_root, "self-test-regression-") as directory:
        (Path(directory) / "temporary.txt").write_text("test", encoding="utf-8")
    assert len(attempts) == 3
    assert not Path(directory).exists()
    assert not list(data_root.iterdir())


def test_corrupt_profile_is_reported_without_reset(data_root, light_checks, capsys):
    directory = data_root / "owner"
    directory.mkdir()
    path = directory / "profile.npz"
    path.write_bytes(b"corrupt profile")
    assert not self_test.run_self_test("unused.pt", "unused-pose.pt")
    assert "FAIL: owner profile storage" in capsys.readouterr().out
    assert path.read_bytes() == b"corrupt profile"


def test_report_write_failure_returns_false_without_traceback(data_root, light_checks, capsys):
    report = data_root / "report-is-a-directory"
    report.mkdir()
    assert not self_test.run_self_test("unused.pt", "unused-pose.pt", report_path=report)
    output = capsys.readouterr().out
    assert "FAIL: self-test report" in output
    assert "Traceback" not in output


@pytest.mark.parametrize("relative", ["events.sqlite3", "settings.json", "config.json", "owner/profile.npz", "snapshots/event.jpg"])
def test_report_cannot_overwrite_managed_user_data(data_root, relative):
    destination = data_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"keep")
    with pytest.raises(ValueError, match="пользовательскими данными"):
        self_test._write_report(destination, ["PASS"])
    assert destination.read_bytes() == b"keep"


def test_report_contains_failures_and_never_claims_optional_missing_models_passed(data_root, light_checks, monkeypatch):
    def missing():
        raise IdentityError("required SFace model missing")

    monkeypatch.setattr(self_test, "_check_face_models", missing)
    report = data_root / "diagnostics" / "self-test.txt"
    assert not self_test.run_self_test("unused.pt", "unused-pose.pt", report)
    contents = report.read_text(encoding="utf-8")
    assert "FAIL: YuNet and SFace models" in contents
    assert "required SFace model missing" in contents


def test_missing_yolo_is_detected_before_constructing_detector(tmp_path, monkeypatch):
    def should_not_load(*args, **kwargs):
        pytest.fail("missing model must not initiate any model loader or download")

    monkeypatch.setattr(self_test, "YOLOPersonDetector", should_not_load)
    with pytest.raises(DetectorError, match="локальные веса отсутствуют"):
        self_test._check_yolo(str(tmp_path / "missing.pt"))


def test_frozen_checks_load_real_haar_from_unicode_bundle(tmp_path, monkeypatch):
    # OpenCV's native filename APIs can fail on Unicode Windows paths; this
    # exercises the deployed asset, not a mock CascadeClassifier constructor.
    bundle = tmp_path / "Программа" / "_internal"
    asset = bundle / "cv2" / "data" / "haarcascade_frontalface_default.xml"
    asset.parent.mkdir(parents=True)
    shutil.copyfile(Path(cv2.data.haarcascades) / asset.name, asset)
    config_dir = bundle / "config"
    config_dir.mkdir()
    source_defaults = Path(self_test.__file__).resolve().parent.parent / "config" / "defaults.json"
    shutil.copyfile(source_defaults, config_dir / "defaults.json")
    (bundle / "models").mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.chdir(tmp_path)
    assert "CPU inference passed" in self_test._check_haar()
    assert str(bundle / "models") in self_test._check_paths()


def _native_authorization_stub(monkeypatch):
    api = SimpleNamespace(authorizationStatusForMediaType_=Mock(),
                          requestAccessForMediaType_completionHandler_=Mock())
    bridge = SimpleNamespace(AVCaptureDevice=api, AVMediaTypeVideo="video",
        AVAuthorizationStatusAuthorized=3, AVAuthorizationStatusDenied=2,
        AVAuthorizationStatusRestricted=1, AVAuthorizationStatusNotDetermined=0)
    monkeypatch.setitem(sys.modules, "AVFoundation", bridge)
    return bridge


def test_macos_self_test_checks_native_bridge_without_requesting_permission(monkeypatch):
    bridge = _native_authorization_stub(monkeypatch)
    assert "no permission request" in self_test._check_macos_camera_authorization_bridge()
    bridge.AVCaptureDevice.authorizationStatusForMediaType_.assert_not_called()
    bridge.AVCaptureDevice.requestAccessForMediaType_completionHandler_.assert_not_called()


@pytest.mark.parametrize("name", ["authorizationStatusForMediaType_", "requestAccessForMediaType_completionHandler_"])
def test_macos_self_test_rejects_missing_native_authorization_api(monkeypatch, name):
    bridge = _native_authorization_stub(monkeypatch)
    setattr(bridge.AVCaptureDevice, name, None)
    with pytest.raises(RuntimeError, match=name):
        self_test._check_macos_camera_authorization_bridge()


def test_macos_self_test_rejects_missing_native_authorization_constants(monkeypatch):
    bridge = _native_authorization_stub(monkeypatch)
    del bridge.AVAuthorizationStatusNotDetermined
    with pytest.raises(RuntimeError, match="AVAuthorizationStatusNotDetermined"):
        self_test._check_macos_camera_authorization_bridge()


def test_core_self_test_only_loads_native_bridge_on_macos(monkeypatch):
    checked = Mock()
    operators = Mock()
    monkeypatch.setattr(self_test, "_check_macos_camera_authorization_bridge", checked)
    monkeypatch.setattr(self_test, "_check_torchvision_operators", operators)
    for target in ("win32", "linux"):
        monkeypatch.setattr(self_test.sys, "platform", target)
        self_test._check_modules()
    checked.assert_not_called()
    operators.assert_not_called()
    monkeypatch.setattr(self_test.sys, "platform", "darwin")
    self_test._check_modules()
    checked.assert_called_once()
    operators.assert_called_once()


def test_torchvision_self_test_loads_real_native_cpu_nms():
    assert "CPU NMS passed" in self_test._check_torchvision_operators()
