"""Bounded Windows replace retries preserve the previous settings on failure."""
from unittest.mock import Mock

import pytest

from workplace_guard import settings


def denied():
    error = PermissionError("temporary destination handle")
    error.winerror = 5
    return error


def test_transient_windows_handle_does_not_lose_settings(tmp_path, monkeypatch):
    if settings.os.name != "nt":
        # Exercise just the platform predicate, never change sys.platform or
        # multiprocessing/Path implementations used by the real test host.
        monkeypatch.setattr(settings, "os", Mock(wraps=settings.os, name="nt"))
        settings.os.name = "nt"
    store = settings.SettingsStore(tmp_path / "settings.json")
    real_replace = settings.os.replace
    replace = Mock(side_effect=[denied(), denied(), None])
    def attempt(source, destination):
        outcome = replace(source, destination)
        return real_replace(source, destination)
    monkeypatch.setattr(settings.os, "replace", attempt)
    sleep = Mock()
    monkeypatch.setattr(settings.time, "sleep", sleep)
    store.save({"camera_index": 2})
    assert store.load()["camera_index"] == 2
    assert replace.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [.02, .05]


def test_permanent_replace_failure_keeps_old_settings(tmp_path, monkeypatch):
    store = settings.SettingsStore(tmp_path / "settings.json")
    store.save({"camera_index": 2})
    original = store.path.read_bytes()
    replace = Mock(side_effect=denied())
    monkeypatch.setattr(settings.os, "replace", replace)
    monkeypatch.setattr(settings.time, "sleep", Mock())
    with pytest.raises(settings.SettingsError):
        store.save({"camera_index": 3})
    assert replace.call_count <= 4
    assert store.path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
