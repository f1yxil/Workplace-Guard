"""Shareable identity diagnostics are bounded, explicit and never biometric dumps."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog

from workplace_guard.gui import diagnostics
from workplace_guard.identity import OwnerProfile
from workplace_guard.identity_recorder import IdentityRecorder, safe_identity_detail, safe_profile_audit
from workplace_guard.settings import SettingsStore


@pytest.fixture
def report_home(tmp_path, monkeypatch):
    root = tmp_path / "данные пользователя с пробелами"
    root.mkdir()
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(root))
    import workplace_guard.camera_devices as devices
    monkeypatch.setattr(devices, "enumerate_camera_devices", lambda: [])
    return root


def debug_detail():
    return {"track_id": 3, "checked_at": 5.2, "state": "CONFIRMED_OWNER",
            "identity_state": "OWNER_CONFIRMED", "face_found": True, "face_confidence": .97,
            "face_crop": [210, 260], "similarity": .65, "threshold": .5,
            "owner_matches": 5, "mismatch_count": 0, "valid_samples": 5,
            "reason": "owner revalidated", "alignment": "ok",
            "quality_metrics": {"raw_sharpness": 8, "normalized_sharpness": 80,
                                "brightness": 130, "embedding": [1, 2, 3]},
            "template_similarities": [.65, .64, .62], "embedding": [1, 2, 3],
            "image": "PRIVATE PHOTO", "personal_name": "PRIVATE PERSON"}


def test_explicit_identity_allowlist_retains_explanations_not_vectors_or_free_text():
    detail = debug_detail()
    report = safe_identity_detail(detail)
    assert report["quality_metrics"]["normalized_sharpness"] == 80
    assert report["template_similarities"] == [.65, .64, .62]
    assert report["alignment"] == "ok" and report["reason"] == "owner revalidated"
    text = json.dumps(report)
    assert all(secret not in text for secret in ("embedding", "PRIVATE", "personal_name", "image"))
    detail["reason"] = "PRIVATE PERSON at C:/Users/private/profile"
    detail["quality_reason"] = "PRIVATE PHOTO"
    assert "reason" not in safe_identity_detail(detail)
    assert "quality_reason" not in safe_identity_detail(detail)


def test_nonfinite_invalid_and_oversize_scalar_diagnostics_are_bounded():
    detail = debug_detail() | {"similarity": float("nan"), "track_id": 10 ** 1000,
                               "template_similarities": [float("nan"), 4, .7] * 100,
                               "quality_history": ["owner_match", "PRIVATE PERSON"] * 100}
    report = safe_identity_detail(detail)
    assert report["similarity"] is None and report["track_id"] is None
    assert len(report["template_similarities"]) <= 20
    assert all(-1 <= value <= 1 for value in report["template_similarities"])
    assert len(report["quality_history"]) <= 32
    json.dumps(report, allow_nan=False)


def test_profile_audit_is_scalar_only_even_with_hostile_nested_metadata():
    audit = {"threshold": .51, "sample_count": 5, "templates": [[1, 2, 3]],
             "warning_code": ["PRIVATE PERSON"], "scope": "PRIVATE PERSON",
             "audit": {"needs_review": True, "coverage_fraction": .8, "embedding": [1, 2, 3]}}
    audit["audit"]["audit"] = audit
    safe = safe_profile_audit(audit)
    assert safe["audit"]["coverage_fraction"] == .8
    assert "audit" not in safe["audit"]
    assert "PRIVATE" not in json.dumps(safe) and "embedding" not in json.dumps(safe)


def test_debug_report_contains_latest_scalar_checks_and_local_profile_audit(report_home):
    base = np.eye(128, dtype=np.float32)
    OwnerProfile(report_home / "owner").enroll([base[0] + base[i] * .2 for i in (1, 2, 3)])
    settings = SettingsStore(report_home / "settings.json").load() | {"debug_detections": True}
    report = json.loads(diagnostics.diagnostic_report(settings, {"identity_debug": [debug_detail()]}, None))
    assert report["identity_diagnostics"]["latest_checks"][0]["owner_matches"] == 5
    assert report["owner_profile"]["sample_count"] == 3
    assert report["owner_profile"]["calibration"]["audit"]["threshold_changed"] is False
    assert "PRIVATE" not in json.dumps(report)
    assert "embedding" not in json.dumps(report)


def test_normal_mode_does_not_expose_similarities_or_read_opt_in_history(report_home, monkeypatch):
    settings = SettingsStore(report_home / "settings.json").load()
    monkeypatch.setattr(diagnostics, "_recent_identity_checks", lambda *args: pytest.fail("debug history read in normal mode"))
    report = json.loads(diagnostics.diagnostic_report(settings, {"identity_debug": [debug_detail()]}, None))
    assert report["identity_diagnostics"] == {"enabled": False, "latest_checks": [], "recorded_checks": []}
    assert "similarity" not in json.dumps(report)


def test_corrupted_profile_has_actionable_diagnostic_status_without_disclosing_data(report_home):
    profile = report_home / "owner"
    profile.mkdir()
    (profile / "profile.npz").write_bytes(b"PRIVATE PERSON malformed file")
    settings = SettingsStore(report_home / "settings.json").load() | {"debug_detections": True}
    report = json.loads(diagnostics.diagnostic_report(settings, {}, None))
    assert report["owner_profile"]["status"] == "unavailable_or_incompatible"
    assert "PRIVATE" not in json.dumps(report)


def test_recorder_and_gui_use_same_scalar_quality_fields(report_home):
    path = report_home / "logs" / "identity-diagnostics.jsonl"
    recorder = IdentityRecorder(path)
    recorder.record([SimpleNamespace(track_id=3, debug=debug_detail())],
                    SimpleNamespace(state="SAFE", people_count=1, kind="OWNER_ONLY"))
    recorder.close()
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["quality_metrics"]["normalized_sharpness"] == 80
    assert row["template_similarities"] == [.65, .64, .62]
    assert row["alignment"] == "ok"
    latest = diagnostics._recent_identity_checks(path)
    assert latest[0]["identity_state"] == "CONFIRMED_OWNER"
    assert latest[0]["identity_semantics"] == "OWNER_CONFIRMED"
    assert latest[0]["reason"] == "owner revalidated"
    assert "PRIVATE" not in json.dumps(latest) and "embedding" not in json.dumps(latest)


def test_history_reader_bounds_input_and_skips_malformed_or_partial_rows(report_home):
    path = report_home / "history.jsonl"
    rows = [json.dumps({"track_id": index, "timestamp": "2026-10-15T12:30:00+00:00", "image": "PRIVATE"})
            for index in range(20)]
    path.write_text("\n".join(rows) + "\n{incomplete", encoding="utf-8")
    result = diagnostics._recent_identity_checks(path, max_bytes=300, max_rows=2)
    assert len(result) <= 2 and result[-1]["track_id"] == 19
    assert "PRIVATE" not in json.dumps(result)


@pytest.mark.parametrize("name", ["settings.json", "camera_mode.json", "owner/profile.json"])
def test_report_export_cannot_overwrite_managed_data(report_home, name):
    destination = report_home / name
    destination.parent.mkdir(exist_ok=True)
    destination.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError):
        diagnostics.export_report_json('{"version": "test"}', destination)
    assert destination.read_text(encoding="utf-8") == "keep"


def test_json_export_is_unicode_safe_and_cleans_temporary_file_on_error(report_home, monkeypatch):
    destination = report_home / "отчёт диагностики.json"
    payload = {"status": "Готово", "identity_diagnostics": {"latest_checks": []}}
    diagnostics.export_report_json(json.dumps(payload, ensure_ascii=False), destination)
    assert json.loads(destination.read_text(encoding="utf-8")) == payload
    monkeypatch.setattr(diagnostics.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("disk failure")))
    with pytest.raises(OSError):
        diagnostics.export_report_json('{"status": "changed"}', destination)
    assert json.loads(destination.read_text(encoding="utf-8")) == payload
    assert not list(report_home.glob(".workplace-report-*.tmp"))


def test_dialog_export_runs_as_background_job_and_retains_dialog_until_finished(report_home, monkeypatch):
    app = QApplication.instance() or QApplication([])
    jobs = []
    monkeypatch.setattr(diagnostics, "run_task", lambda *args: jobs.append(args))
    settings = SettingsStore(report_home / "settings.json").load()
    dialog = diagnostics.DiagnosticsDialog(settings, {}, None)
    assert dialog._busy and not dialog.export_button.isEnabled()
    jobs[0][1]('{"version": "test"}')
    jobs[0][3]()
    assert dialog.export_button.isEnabled()
    destination = report_home / "diagnostics.json"
    monkeypatch.setattr(diagnostics.QFileDialog, "getSaveFileName", lambda *args: (str(destination), "JSON (*.json)"))
    dialog._export()
    assert len(jobs) == 2 and not destination.exists()
    assert not dialog.copy_button.isEnabled() and not dialog.export_button.isEnabled()
    dialog.done(QDialog.DialogCode.Rejected)
    assert dialog._pending_result == QDialog.DialogCode.Rejected
    assert dialog._busy
    result = jobs[1][0]()
    jobs[1][1](result)
    jobs[1][3]()
    assert not dialog._busy and destination.exists()
    dialog.deleteLater()
    app.processEvents()


def test_cancelled_file_picker_does_not_start_job(report_home, monkeypatch):
    app = QApplication.instance() or QApplication([])
    jobs = []
    monkeypatch.setattr(diagnostics, "run_task", lambda *args: jobs.append(args))
    dialog = diagnostics.DiagnosticsDialog(SettingsStore(report_home / "settings.json").load(), {}, None)
    jobs[0][1]('{"version": "test"}')
    jobs[0][3]()
    monkeypatch.setattr(diagnostics.QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    dialog._export()
    assert len(jobs) == 1 and not dialog._busy
    dialog.close()
    app.processEvents()
