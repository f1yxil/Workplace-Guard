"""Platform adapter contracts tested on Windows with mocked OS metadata.

These tests do not assert that macOS capture/TCC/MPS work on a physical Mac.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication
from shiboken6 import delete

from workplace_guard.platforms import get_platform


def test_native_data_paths_do_not_write_to_application_binary_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Пользователь с пробелами"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    assert get_platform("win32").data_directory() == tmp_path / "Пользователь с пробелами" / "WorkplaceGuard"
    assert get_platform("darwin").data_directory() == tmp_path / "home/Library/Application Support/WorkplaceGuard"
    assert get_platform("darwin").logs_directory() == tmp_path / "home/Library/Logs/WorkplaceGuard"


@pytest.mark.parametrize("platform_name,foreign", [("darwin", "dshow"), ("darwin", "msmf"), ("win32", "avfoundation")])
def test_foreign_settings_reset_native_camera_choice_without_changing_identity(platform_name, foreign):
    source = {"camera_backend": foreign, "camera_device_id": "other-os", "camera_index": 7,
              "identity_threshold": .71}
    actual = get_platform(platform_name).normalize_camera_settings(source)
    assert actual == source | {"camera_backend": "auto", "camera_index": 0, "camera_device_id": ""}
    assert source["camera_device_id"] == "other-os"


def test_corrupted_settings_are_not_mistaken_for_a_foreign_empty_config():
    with pytest.raises(ValueError):
        get_platform("darwin").normalize_camera_settings([])


def test_frozen_macos_and_override_paths(monkeypatch, tmp_path):
    from workplace_guard.paths import user_data_dir, user_log_dir
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("WORKPLACE_GUARD_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert user_data_dir() == tmp_path / "Library/Application Support/WorkplaceGuard"
    assert user_log_dir() == tmp_path / "Library/Logs/WorkplaceGuard"
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path / "Изолированный профиль"))
    assert user_log_dir() == tmp_path / "Изолированный профиль/logs"


def test_macos_uses_only_avfoundation_and_never_windows_backends(monkeypatch):
    from workplace_guard.camera import get_camera_backends
    from workplace_guard.camera_modes import camera_modes
    monkeypatch.setattr(sys, "platform", "darwin")
    assert get_camera_backends() == ("avfoundation",)
    assert all(row["backend"] == "avfoundation" and row["fourcc"] is None for row in camera_modes())
    with pytest.raises(ValueError):
        get_camera_backends("dshow")


def test_native_macos_metadata_enumeration_never_activates_capture(monkeypatch):
    device = SimpleNamespace(localizedName=lambda: "Mac Camera", uniqueID=lambda: "private-device-id")
    api = SimpleNamespace(devicesWithMediaType_=Mock(side_effect=[[device], []]))
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=api, AVMediaTypeVideo="video", AVMediaTypeMuxed="muxed"))
    devices = get_platform("darwin").camera_devices()
    assert devices[0]["backend_indices"] == {"avfoundation": 0}
    assert devices[0]["name"] == "Mac Camera"
    assert "private-device-id" not in json.dumps(devices)
    assert api.devicesWithMediaType_.call_count == 2


@pytest.fixture
def native_permission(monkeypatch):
    from workplace_guard.gui import permissions
    app = QApplication.instance() or QApplication([])
    native = SimpleNamespace(authorizationStatusForMediaType_=Mock(return_value=0),
                             requestAccessForMediaType_completionHandler_=Mock())
    monkeypatch.setitem(sys.modules, "AVFoundation", SimpleNamespace(
        AVCaptureDevice=native, AVMediaTypeVideo="video",
        AVAuthorizationStatusAuthorized=3, AVAuthorizationStatusDenied=2,
        AVAuthorizationStatusRestricted=1, AVAuthorizationStatusNotDetermined=0))
    monkeypatch.setattr(sys, "platform", "darwin")
    yield app, native, permissions
    broker = getattr(app, "_camera_permission_broker", None)
    if broker is not None:
        broker._shutdown()
        delete(broker)
        del app._camera_permission_broker


@pytest.mark.parametrize("status", [3, 2])
def test_camera_permission_resolves_before_any_native_worker(native_permission, status):
    app, native, permissions = native_permission
    native.authorizationStatusForMediaType_.return_value = status
    allow, deny = Mock(), Mock()
    permissions.ensure_camera_permission(QObject(), allow, deny)
    assert allow.call_count == int(status == 3)
    assert deny.call_count == int(status == 2)
    native.requestAccessForMediaType_completionHandler_.assert_not_called()


def test_pending_macos_permission_does_not_start_or_duplicate_capture(native_permission):
    from PySide6.QtTest import QTest
    app, native, permissions = native_permission
    context, allow, deny = QObject(), Mock(), Mock()
    permissions.ensure_camera_permission(context, allow, deny)
    permissions.ensure_camera_permission(context, allow, deny)
    allow.assert_not_called()
    assert native.requestAccessForMediaType_completionHandler_.call_count == 1
    native.requestAccessForMediaType_completionHandler_.call_args.args[1](True)
    # Native completion must be delivered by the GUI loop, never inline.
    allow.assert_not_called()
    QTest.qWait(100)
    allow.assert_called_once()
    deny.assert_not_called()
    assert not context._camera_permission_pending


@pytest.mark.parametrize("name", ["win32", "darwin", "linux"])
def test_active_protection_remains_disabled_on_all_platforms(name):
    capabilities = get_platform(name).capabilities()
    assert capabilities["protection_mode"] == "observe_only"
    assert not capabilities["system_lock_enabled"]
    assert capabilities["system_lock_supported"] == (name == "win32")


def test_mps_benchmark_waits_for_completion_and_rejects_unavailable_device(monkeypatch):
    from workplace_guard.benchmark import _synchronize_device
    synchronize = Mock()
    torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
                            mps=SimpleNamespace(synchronize=synchronize))
    monkeypatch.setitem(sys.modules, "torch", torch)
    _synchronize_device("mps")
    synchronize.assert_called_once()
    torch.backends.mps.is_available = lambda: False
    with pytest.raises(ValueError, match="MPS недоступен"):
        _synchronize_device("mps")


def test_cpu_benchmark_never_initializes_an_accelerator(monkeypatch):
    from workplace_guard.benchmark import _synchronize_device
    monkeypatch.setitem(sys.modules, "torch", None)
    _synchronize_device("cpu")
