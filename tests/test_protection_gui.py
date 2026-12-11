"""Safety tests exercise UI intent only; native locking is always mocked."""
import os
from dataclasses import replace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QTabWidget

from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.gui.app import MainWindow
from workplace_guard.gui.dialogs import SettingsDialog
from workplace_guard.gui.protection import ProtectionWarning, protection_label
from workplace_guard.identity import OwnerProfile
from workplace_guard.platforms.windows import WindowsPlatform
from workplace_guard.protection import ProtectionDecision
from workplace_guard.settings import SettingsStore, SettingsError


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    # Even an accidental action during a test must not reach the OS.
    monkeypatch.setattr(WindowsPlatform, "lock_session", Mock(return_value=True))
    store = SettingsStore(tmp_path / "settings.json")
    result = MainWindow(store.load(), store, OwnerProfile(tmp_path / "owner"),
                        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"))
    yield result
    result._closing = True
    result.close()
    app.processEvents()


def test_default_mode_cannot_lock_even_with_alert(window):
    assert protection_label(window.settings) == "Только мониторинг"
    window._camera_available = True
    window._apply_protection({"state": "ALERT", "protection_observation": {"state": "ALERT"}})
    WindowsPlatform.lock_session.assert_not_called()
    assert window._protection_warning is None


@pytest.mark.parametrize("blocked", ["demo", "closing", "paused", "camera"])
def test_gui_inhibits_actions_during_unsafe_lifecycle(window, blocked):
    window._camera_available = True
    window._protection.apply = Mock()
    if blocked == "demo":
        window._demo = object()
    elif blocked == "closing":
        window._closing = True
    elif blocked == "paused":
        window._protection_paused = True
    else:
        window._camera_available = False
    window._apply_protection({"state": "ALERT"})
    window._protection.apply.assert_not_called()
    window._demo = None


def test_gui_uses_actual_delivery_time_instead_of_worker_timestamp(window, monkeypatch):
    window._camera_available = True
    window._protection.apply = Mock(return_value=ProtectionDecision())
    monkeypatch.setattr(window, "_protection_health_current", lambda: True)
    monkeypatch.setattr("workplace_guard.gui.app.time.monotonic", lambda: 99.)
    source = {"at": 1., "frame_at": .9}
    window._apply_protection({"state": "ALERT", "protection_observation": source})
    passed = window._protection.apply.call_args.args[0]
    assert passed["at"] == 99.
    assert passed["frame_at"] == .9
    assert source["at"] == 1.  # Do not mutate worker evidence.


def test_warning_is_dismissible_and_vetoes_episode(window):
    window._protection.dismiss = Mock()
    window._show_protection_warning(ProtectionDecision("warning", "test", "episode-1"))
    warning = window._protection_warning
    assert isinstance(warning, ProtectionWarning)
    assert not warning.isModal()
    assert warning.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    warning.reject()
    window._protection.dismiss.assert_called_once_with("episode-1")
    assert window._protection_warning is None
    WindowsPlatform.lock_session.assert_not_called()


def test_recovery_closes_warning_without_rearming_or_performing_lock(window):
    window._camera_available = True
    window._show_protection_warning(ProtectionDecision("warning", "test", "episode"))
    window._apply_protection({"state": "SAFE"})
    assert window._protection_warning is None
    WindowsPlatform.lock_session.assert_not_called()


def test_queued_alert_cannot_lock_after_live_capture_disconnect(window, monkeypatch):
    from types import SimpleNamespace
    now = __import__("time").monotonic()
    window._camera_available = True  # Qt camera-error signal is still queued.
    window.worker = SimpleNamespace(isRunning=lambda: True, protection_health=lambda: {
        "camera_ready": False, "camera_generation": 1, "frame_at": now})
    window._protection.apply = Mock()
    window._apply_protection({"state": "ALERT", "camera_generation": 1,
                             "protection_observation": {"at": now, "frame_at": now}})
    window._protection.apply.assert_not_called()
    window.worker = None
    WindowsPlatform.lock_session.assert_not_called()


def test_camera_generation_rechecked_at_native_action_boundary(window):
    from types import SimpleNamespace
    now = __import__("time").monotonic()
    window._protection_generation = 1
    window.worker = SimpleNamespace(isRunning=lambda: True, protection_health=lambda: {
        "camera_ready": True, "camera_generation": 2, "frame_at": now})
    assert window._request_session_lock() is False
    window.worker = None
    WindowsPlatform.lock_session.assert_not_called()


def test_settings_reconfigure_preserves_incident_veto_and_cooldown(window):
    manager = window._protection
    manager.dismiss("dismissed-incident")
    manager.policy._last_action_at = 40.
    window.settings.update(protection_enabled=True, protection_mode="warning")
    window._configure_protection()
    assert window._protection is manager
    assert "dismissed-incident" in manager.policy._consumed
    assert manager.policy._last_action_at == 40.
    assert manager.policy.config.enabled is True


def test_full_gui_dispatch_of_strict_proof_uses_only_mocked_native_action(window, monkeypatch):
    from types import SimpleNamespace
    # This case exercises the Windows action on any test host. The fixture has
    # already replaced the native lock method, so it can never lock the machine.
    monkeypatch.setattr("workplace_guard.platforms.get_platform", lambda: WindowsPlatform())
    del window._protection
    at = [0.]
    monkeypatch.setattr("workplace_guard.gui.app.time.monotonic", lambda: at[0])
    window.settings.update(protection_enabled=True, protection_mode="windows_lock",
        protection_delay_seconds=3., protection_warning_before_lock=False, protection_events_enabled=False)
    window._configure_protection()
    window._camera_available = True
    window.worker = SimpleNamespace(isRunning=lambda: True, protection_health=lambda: {
        "camera_ready": True, "camera_generation": 1, "frame_at": at[0]})
    for index in range(30):
        at[0] = index * .3
        evidence = {"identity_epoch": 2, "identity_state": "NON_OWNER_CONFIRMED",
            "checked_at": at[0], "face_quality": "VALID", "face_confidence": .99,
            "outcome": "strong_non_owner_match", "negative_evidence_allowed": True,
            "similarity": .1, "non_owner_threshold": .37, "valid_samples": 5,
            "non_owner_votes": 5, "consecutive_mismatches": 5}
        proof = {"state": "ALERT", "kind": "NON_OWNER", "confirmed": True,
            "incident_id": "same-episode", "frame_at": at[0], "camera_ready": True, "models_ready": True,
            "tracks": [{"track_id": 7, "visible": True, "person_confirmed": True,
                        "owner_previously_confirmed": False, "evidence": evidence}]}
        window._apply_protection({"state": "ALERT", "camera_generation": 1, "protection_observation": proof})
    WindowsPlatform.lock_session.assert_called_once()
    window.worker = None


def test_camera_error_guidance_uses_native_platform_instead_of_windows_text(window, monkeypatch):
    from workplace_guard.platforms.macos import MacOSPlatform
    monkeypatch.setattr("workplace_guard.platforms.get_platform", lambda: MacOSPlatform())
    window._camera_available = False
    window._worker_error("Камера недоступна")
    assert "Системные настройки" in window.status_bar.text()
    assert "Параметры Windows" not in window.status_bar.text()


def test_settings_have_opt_in_tab_and_manual_lock_test_defaults_to_no(window, monkeypatch):
    dialog = SettingsDialog(window.settings, window.store, window.profile, window.snapshots, window)
    tabs = dialog.findChild(QTabWidget)
    assert "Активная защита" in [tabs.tabText(i) for i in range(tabs.count())]
    assert not dialog.controls["protection_enabled"].isChecked()
    from workplace_guard.gui.protection import test_session_lock as request_test_lock
    confirmation = Mock(return_value=QMessageBox.StandardButton.No)
    monkeypatch.setattr(QMessageBox, "question", confirmation)
    assert request_test_lock(dialog) is False
    assert confirmation.call_args.args[-1] == QMessageBox.StandardButton.No
    WindowsPlatform.lock_session.assert_not_called()
    dialog.reject()


@pytest.mark.parametrize("values", [
    {"protection_enabled": "true"}, {"protection_mode": "lock_everything"},
    {"protection_min_confirmations": 1}, {"protection_delay_seconds": 0},
    {"protection_delay_seconds": float("nan")}, {"protection_cooldown_seconds": 1},
])
def test_protection_settings_fail_closed_for_invalid_values(tmp_path, values):
    with pytest.raises(SettingsError):
        SettingsStore(tmp_path / "settings.json").save(values)
