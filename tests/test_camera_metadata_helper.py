"""Optional metadata acceleration retains bounded and portable camera contracts."""
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import Mock

import pytest
import cv2
import numpy as np

from workplace_guard import camera_devices as devices
from workplace_guard.camera_lifecycle import CameraManager, CameraOwnershipError
from workplace_guard.camera import applied_capture_mode


def response():
    return Mock(stdout=json.dumps({
        "DirectShow": [{"Index": 0, "Name": "Камера", "Path": "camera-path-a"}],
        "MediaFoundation": [{"Index": 2, "Name": "Камера", "Path": "camera-path-a"}],
    }, ensure_ascii=False).encode("utf-8"))


def test_precompiled_metadata_avoids_powershell_and_preserves_native_mapping(monkeypatch):
    helper = Path("C:/runtime/helpers/WorkplaceGuardCameraProbe.exe")
    monkeypatch.setattr(devices, "_metadata_helper_path", lambda: helper)
    runner = Mock(return_value=response())
    monkeypatch.setattr(devices.subprocess, "run", runner)
    rows = devices._directshow_devices()
    runner.assert_called_once()
    assert runner.call_args.args == ([str(helper)],)
    assert runner.call_args.kwargs["timeout"] == 5
    assert runner.call_args.kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert rows[0]["backend_indices"] == {"dshow": 0, "msmf": 2}
    assert rows[0]["name"] == "Камера"
    assert "Path" not in rows[0] and rows[0]["device_id"] != "camera-path-a"


@pytest.mark.parametrize("error", [OSError("runtime unavailable"), subprocess.CalledProcessError(1, "probe"),
                                  ValueError("invalid metadata")])
def test_optional_helper_failure_retains_powershell_recovery_with_shared_deadline(monkeypatch, error):
    clock = [10.]
    monkeypatch.setattr(devices.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(devices, "_metadata_helper_path", lambda: Path("probe.exe"))
    calls = []
    def query(command, timeout):
        calls.append((command, timeout))
        if len(calls) == 1:
            clock[0] += 1.25
            raise error
        return []
    monkeypatch.setattr(devices, "_run_metadata_command", query)
    assert devices._directshow_devices() == []
    assert calls[0] == (["probe.exe"], 5.)
    assert calls[1][0][0] == "powershell.exe"
    assert calls[1][1] == 3.75


def test_exhausted_helper_deadline_never_starts_second_five_second_probe(monkeypatch):
    clock = [10.]
    monkeypatch.setattr(devices.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(devices, "_metadata_helper_path", lambda: Path("probe.exe"))
    def fail(command, timeout):
        clock[0] += 5
        raise subprocess.TimeoutExpired(command, timeout)
    query = Mock(side_effect=fail)
    monkeypatch.setattr(devices, "_run_metadata_command", query)
    with pytest.raises(subprocess.TimeoutExpired):
        devices._directshow_devices()
    query.assert_called_once()


def test_missing_helper_uses_existing_powershell_contract(monkeypatch):
    monkeypatch.setattr(devices, "_metadata_helper_path", lambda: None)
    runner = Mock(return_value=response())
    monkeypatch.setattr(devices.subprocess, "run", runner)
    devices._directshow_devices()
    assert runner.call_args.args[0][:3] == ["powershell.exe", "-NoProfile", "-NonInteractive"]
    assert 0 < runner.call_args.kwargs["timeout"] <= 5.


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_non_windows_never_looks_for_or_launches_dotnet_helper(monkeypatch, platform):
    monkeypatch.setattr(devices.sys, "platform", platform)
    query = Mock(side_effect=AssertionError("The Windows helper is not portable"))
    monkeypatch.setattr(devices.subprocess, "run", query)
    assert devices._metadata_helper_path() is None
    if platform == "darwin":
        monkeypatch.setattr("workplace_guard.platforms.get_platform", lambda: Mock(camera_devices=lambda: []))
    assert devices._discover_camera_devices() == []
    query.assert_not_called()


def test_frozen_helper_resolution_never_uses_development_build_directory(monkeypatch, tmp_path):
    from workplace_guard import paths
    helper = tmp_path / "helpers" / "WorkplaceGuardCameraProbe.exe"
    helper.parent.mkdir()
    helper.write_bytes(b"MZ")
    monkeypatch.setattr(devices.sys, "platform", "win32")
    monkeypatch.setattr(paths, "is_frozen", lambda: True)
    monkeypatch.setattr(paths, "resource_path", lambda relative: tmp_path / relative)
    assert devices._metadata_helper_path() == helper


def test_metadata_output_is_bounded_and_never_calls_opencv(monkeypatch):
    runner = Mock(return_value=Mock(stdout=b"x" * (256 * 1024 + 1)))
    monkeypatch.setattr(devices.subprocess, "run", runner)
    with pytest.raises(ValueError, match="bounded report limit"):
        devices._run_metadata_command(["probe.exe"], 5.)


def test_helper_and_fallback_use_the_same_metadata_only_source():
    source = devices._windows_metadata_script()
    assert "MFEnumDeviceSources" in source
    assert "CameraMetadataProgram" in source
    assert "ActivateObject(" not in source and "VideoCapture(" not in source
    assert "startRunning" not in source and "ReadSample(" not in source


def test_exposure_diagnostics_are_read_only_and_do_not_misreport_requested_fps_as_native():
    controls = {cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_EXPOSURE: -4,
                cv2.CAP_PROP_AUTO_EXPOSURE: .75, cv2.CAP_PROP_GAIN: 12,
                cv2.CAP_PROP_FOCUS: 30, cv2.CAP_PROP_AUTOFOCUS: 1}
    capture = Mock()
    capture.get.side_effect = lambda prop: controls.get(prop, 0)
    capture.getBackendName.return_value = "DSHOW"
    report = applied_capture_mode(capture, np.zeros((8, 8, 3), np.uint8))
    assert report["fps"] == 30
    assert report["image_controls"] == {"exposure": -4., "auto_exposure": .75,
                                         "gain": 12., "focus": 30., "autofocus": 1.}
    assert "native_camera_fps" not in report  # Physical arrival intervals are measured separately.
    capture.set.assert_not_called()


def test_unsupported_exposure_queries_do_not_drop_a_valid_frame():
    capture = Mock()
    def query(prop):
        if prop in {cv2.CAP_PROP_EXPOSURE, cv2.CAP_PROP_AUTO_EXPOSURE,
                    cv2.CAP_PROP_GAIN, cv2.CAP_PROP_FOCUS, cv2.CAP_PROP_AUTOFOCUS}:
            raise cv2.error("unsupported controls")
        return 0
    capture.get.side_effect = query
    report = applied_capture_mode(capture, np.zeros((8, 8, 3), np.uint8))
    assert report["frame_width"] == report["frame_height"] == 8
    assert all(value is None for value in report["image_controls"].values())
    assert report["unavailable_properties"]["exposure"] == "error"


@pytest.mark.parametrize("state", ["READY", "STREAMING"])
def test_camera_mode_handoff_keeps_single_native_lease_and_counters(state):
    manager = CameraManager()
    token = manager.acquire(0, "vision_monitor", "start")
    manager.ready(0, token)
    if state == "STREAMING":
        manager.activate(0, "vision_monitor")
    assert manager.handoff(0, "vision_enroll")
    snapshot = manager.snapshot(0)
    assert snapshot["requester"] == "vision_enroll" and snapshot["state"] == state
    assert snapshot["session_open_calls"] == 1 and snapshot["session_release_calls"] == 0
    with pytest.raises(CameraOwnershipError):
        manager.acquire(0, "second_capture", "not allowed")
    # The original capture's token still owns the final release.
    manager.release(0, token)
    assert manager.snapshot(0)["state"] == "CLOSED"
    assert manager.snapshot(0)["session_release_calls"] == 1


@pytest.mark.parametrize("state", ["CLOSED", "OPENING", "SHUTDOWN_FAILED"])
def test_handoff_never_bypasses_open_or_failed_shutdown(state):
    manager = CameraManager()
    if state != "CLOSED":
        token = manager.acquire(0, "vision_monitor", "start")
        if state == "SHUTDOWN_FAILED":
            manager.ready(0, token)
            manager.release(0, token, stopped=False, pending_pid=123)
    before = manager.snapshot(0)
    with pytest.raises(CameraOwnershipError):
        manager.handoff(0, "vision_enroll")
    after = manager.snapshot(0)
    assert after == before
