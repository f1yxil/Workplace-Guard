"""Qt paints are observed, rather than claimed from calling show()."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from workplace_guard import startup
from workplace_guard.events import EventStore, SnapshotStore
from workplace_guard.gui.app import MainWindow
from workplace_guard.identity import OwnerProfile
from workplace_guard.settings import SettingsStore


def test_main_window_profile_waits_for_a_real_paint_and_does_not_repeat(tmp_path, monkeypatch, caplog):
    app = QApplication.instance() or QApplication([])
    profile = startup.StartupProfile()
    monkeypatch.setattr(startup, "_profile", profile)
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load() | {"monitor_on_start": False, "close_to_tray": False}
    window = MainWindow(settings, store, OwnerProfile(tmp_path / "owner"),
        EventStore(tmp_path / "events.sqlite3"), SnapshotStore(tmp_path / "snapshots"))
    try:
        marks = profile.snapshot()["milestones_seconds"]
        assert "main_window_created" in marks
        assert "main_window_first_paint" not in marks
        assert window.worker is None
        with caplog.at_level("INFO"):
            window.show()
            for _ in range(10):
                app.processEvents()
                if window._startup_painted:
                    break
            assert window._startup_painted
            first = profile.snapshot()["milestones_seconds"]["main_window_first_paint"]
            window.repaint()
            app.processEvents()
        assert profile.snapshot()["milestones_seconds"]["main_window_first_paint"] == first
        messages = [row for row in caplog.messages if row.startswith("Startup first Qt main-window paint:")]
        assert len(messages) == 1
        assert window._metrics["startup_profile"]["milestones_seconds"]["main_window_first_paint"] == first
        assert window.worker is None  # First-paint instrumentation never starts a camera.
    finally:
        window._closing = True
        window.close()
        app.processEvents()
