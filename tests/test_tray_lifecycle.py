"""Real Qt lifecycle checks using a fake tray and a camera-free worker."""
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtGui import QSessionManager
from PySide6.QtWidgets import QApplication, QDialog, QSystemTrayIcon

from test_gui import DelayedWorker
from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.gui.app import MainWindow
from workplace_guard.owner_profile import OwnerProfile
from workplace_guard.settings import SettingsStore


@pytest.fixture
def tray_window(tmp_path, monkeypatch, authorized_camera_api):
    app = QApplication.instance() or QApplication([])
    store = SettingsStore(tmp_path / "settings.json")
    window = MainWindow(store.load() | {"setup_complete": True}, store,
                        OwnerProfile(tmp_path / "owner"), EventStore(tmp_path / "events.sqlite3"),
                        SnapshotStore(tmp_path / "snapshots"), worker_factory=DelayedWorker)
    tray = {"visible": False}
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", lambda: True)
    monkeypatch.setattr(window.tray, "show", lambda: tray.update(visible=True))
    monkeypatch.setattr(window.tray, "hide", lambda: tray.update(visible=False))
    monkeypatch.setattr(window.tray, "isVisible", lambda: tray["visible"])
    monkeypatch.setattr(window.tray, "showMessage", Mock())
    window.show()
    for _ in range(3):
        app.processEvents()
    try:
        yield window, app
    finally:
        window._closing = True
        if window.worker is not None:
            window.worker.complete()
        window.close()
        app.processEvents()


def test_hide_restore_keeps_worker_and_explains_tray_once(tray_window):
    window, app = tray_window
    window.start_monitoring()
    worker = window.worker
    window._update_metrics({"camera_available": True, "camera_generation": 0})
    window._update_camera_status("Мониторинг активен")
    assert window.system_label.text() == "Мониторинг активен"
    assert "Камера используется" in window.tray.toolTip()
    for _ in range(2):
        window.close()
        assert not window.isVisible() and window.tray.isVisible()
        assert window.worker is worker and worker.isRunning()
        worker.request_stop.assert_not_called()
        window.tray.activated.emit(QSystemTrayIcon.ActivationReason.DoubleClick)
        app.processEvents()
        assert window.isVisible() and window.worker is worker
    window.tray.showMessage.assert_called_once()


def test_explicit_tray_exit_waits_for_worker_before_final_exit(tray_window):
    window, app = tray_window
    window.start_monitoring()
    worker = window.worker
    window.close()
    exits = []
    window.exit_ready.connect(lambda: exits.append(True))
    next(a for a in window.tray.contextMenu().actions() if a.text() == "Полностью выйти").trigger()
    worker.request_stop.assert_called_once_with(reason="app_exit")
    assert not exits and window.tray.isVisible()
    window._show_from_tray()
    assert not window.isVisible()  # No reopen during teardown.
    worker.complete()
    for _ in range(3):
        app.processEvents()
    assert exits == [True] and window.worker is None and not window.tray.isVisible()
    window.close()
    assert exits == [True]


@pytest.mark.parametrize("reason", ["preference_disabled", "tray_unavailable", "os_session_end"])
def test_only_explicit_exit_or_session_end_stops_monitoring(tray_window, monkeypatch, reason):
    window, app = tray_window
    window.start_monitoring()
    worker = window.worker
    exits = []
    window.exit_ready.connect(lambda: exits.append(True))
    if reason == "os_session_end":
        manager = Mock()
        window._commit_session_shutdown(manager)
        manager.setRestartHint.assert_called_once_with(QSessionManager.RestartHint.RestartNever)
    else:
        if reason == "preference_disabled":
            window.settings["close_to_tray"] = False
        else:
            monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", lambda: False)
        window.close()
        app.processEvents()
        assert window.isMinimized() and window.isVisible() and not window._closing
        assert window.worker is worker and worker.isRunning()
        worker.request_stop.assert_not_called()
        window._show_from_tray()
        assert not window.isMinimized()
        window._quit_from_tray()
    worker.request_stop.assert_called_once_with(reason="app_exit")
    assert window._closing and not exits
    worker.complete()
    for _ in range(3):
        app.processEvents()
    assert exits == [True] and window.worker is None


def test_pending_icon_registration_survives_unavailable_shell(tray_window, monkeypatch):
    window, _ = tray_window
    window.tray.hide()
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", lambda: False)
    assert not window._show_tray()
    assert window.tray.isVisible()  # Qt retains the registration request.
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", lambda: True)
    assert window._show_tray()
    window.close()
    assert not window.isVisible() and window.tray.isVisible()


def test_changing_tray_preference_preserves_running_monitor(tray_window, monkeypatch):
    window, _ = tray_window
    window.start_monitoring()
    worker = window.worker
    dialog = Mock(settings=dict(window.settings, close_to_tray=False))
    dialog.exec.return_value = QDialog.DialogCode.Accepted
    monkeypatch.setattr("workplace_guard.gui.app.SettingsDialog", lambda *args: dialog)
    window.open_settings()
    assert window.settings["close_to_tray"] is False
    assert window.worker is worker and worker.isRunning()
    worker.request_stop.assert_not_called()


def test_fresh_settings_hide_to_tray_and_preserve_saved_opt_out(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load()
    assert settings["close_to_tray"] is True
    assert settings["monitor_on_start"] is False
    assert settings["protection_enabled"] is False
    store.save(settings | {"close_to_tray": False})
    assert store.load()["close_to_tray"] is False


def test_gui_loop_stays_alive_in_tray_and_quits_on_explicit_exit(tmp_path):
    """A clean process exercises actual exec(), rather than sharing prior Qt tests."""
    (tmp_path / "settings.json").write_text(json.dumps({"setup_complete": True}), encoding="utf-8")
    code = """
import sys
import main
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog
from workplace_guard.gui import app
checkpoints = []
class TestedWindow(app.MainWindow):
    def _show_tray(self):
        return True
    def _after_first_paint(self):
        checkpoints.append(not {'cv2', 'numpy', 'torch', 'ultralytics'}.intersection(sys.modules))
        checkpoints.append(not QApplication.instance().quitOnLastWindowClosed())
        self.close()
        checkpoints.append(not self.isVisible() and not self._closing)
        dialog = QDialog(self)
        dialog.show()
        dialog.close()
        QTimer.singleShot(0, self.exit_hidden_window)
    def exit_hidden_window(self):
        checkpoints.append(self.worker is None and not self._closing)
        self._quit_from_tray()
app.MainWindow = TestedWindow
assert main.entrypoint(['--gui']) == 0
assert checkpoints == [True, True, True, True], checkpoints
"""
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen", "WORKPLACE_GUARD_HOME": str(tmp_path)}
    result = subprocess.run([sys.executable, "-c", code], env=env,
                            cwd=Path(__file__).resolve().parents[1], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=20)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "session.json").exists()
