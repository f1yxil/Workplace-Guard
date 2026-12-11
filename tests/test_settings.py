import json
from pathlib import Path
import sys

import pytest

from workplace_guard import settings


def test_defaults_include_cli_and_desktop_without_creating_files(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path / "local"))
    values = settings.SettingsStore().load()
    assert values["detector"] == "yolo"
    assert values["snapshots_enabled"] is False
    assert values["identity_confirm_frames"] == 4
    assert values["identity_hold_seconds"] == 2.0
    assert values["identity_interval_seconds"] == .3
    assert values["setup_complete"] is False
    assert not (tmp_path / "local").exists()
    values["confidence"] = 0.99
    assert settings.defaults()["confidence"] == 0.3


def test_partial_settings_persist_and_reset(tmp_path):
    store = settings.SettingsStore(tmp_path / "nested" / "settings.json")
    store.save({"camera_index": 2, "notifications_enabled": False, "identity_threshold": 0.65})
    loaded = store.load()
    assert loaded["camera_index"] == 2
    assert loaded["notifications_enabled"] is False
    assert loaded["identity_threshold"] == 0.65
    reset = store.reset()
    assert reset == store.load() == settings.defaults()


@pytest.mark.parametrize("values", [
    [], None, {"unexpected": 1}, {"identity_threshold": True},
    {"identity_threshold": 0}, {"identity_threshold": 1.1},
    {"identity_threshold": float("nan")}, {"identity_max_age": float("inf")},
    {"identity_max_age": 10 ** 400}, {"identity_confirm_frames": False},
    {"identity_interval_frames": 1.5}, {"security_confirm_frames": 0},
    {"snapshots_enabled": 1}, {"monitor_on_start": "false"},
    {"close_to_tray": 0}, {"snapshot_retention_days": -1},
    {"confidence": True}, {"camera_index": -1},
])
def test_invalid_settings_never_overwrite_saved_data(tmp_path, values):
    store = settings.SettingsStore(tmp_path / "settings.json")
    store.save({"camera_index": 3})
    original = store.path.read_bytes()
    with pytest.raises(ValueError):
        store.save(values)
    assert store.path.read_bytes() == original


@pytest.mark.parametrize("text", ["{broken", "[]", '{"unknown": 5}', '{"confidence": true}'])
def test_invalid_config_recovery_preserves_original_and_backup(tmp_path, text):
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    store = settings.SettingsStore(path)
    assert store.load() == settings.defaults()
    assert store.warning and "по умолчанию" in store.warning
    assert path.read_text(encoding="utf-8") == text
    backups = list(tmp_path.glob("settings.json.invalid-*.bak"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == text


def test_unwritable_recovery_still_returns_safe_defaults(monkeypatch, tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("broken", encoding="utf-8")
    monkeypatch.setattr(settings.shutil, "copy2", lambda *args: (_ for _ in ()).throw(PermissionError()))
    store = settings.SettingsStore(path)
    assert store.load() == settings.defaults()
    assert "копию не удалось" in store.warning


def test_failed_replace_keeps_previous_config_and_cleans_temp(monkeypatch, tmp_path):
    store = settings.SettingsStore(tmp_path / "settings.json")
    store.save({"camera_index": 1})
    original = store.path.read_bytes()
    monkeypatch.setattr(settings.os, "replace", lambda *args: (_ for _ in ()).throw(PermissionError()))
    with pytest.raises(settings.SettingsError, match="сохранить"):
        store.save({"camera_index": 2})
    assert store.path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_frozen_settings_go_to_writable_profile_and_ignore_legacy_user_config(monkeypatch, tmp_path):
    resource_root = settings.resource_path("")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(resource_root), raising=False)
    monkeypatch.setenv("WORKPLACE_GUARD_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text("{corrupt old config", encoding="utf-8")
    store = settings.SettingsStore()
    store.save({"setup_complete": True})
    assert store.path == tmp_path / "settings.json"
    assert store.load()["setup_complete"] is True
    assert store.warning is None


def test_bom_file_and_successful_save_clears_recovery_warning(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"identity_threshold": 0.7}), encoding="utf-8-sig")
    store = settings.SettingsStore(path)
    assert store.load()["identity_threshold"] == 0.7
    path.write_text("broken", encoding="utf-8")
    store.load()
    assert store.warning
    store.save({})
    assert store.warning is None
