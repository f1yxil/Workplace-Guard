"""Проверяемые настройки GUI в отдельном локальном JSON, без записи в установку."""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

from . import config
from .paths import resource_path, user_data_dir
from .platforms import get_platform


DEFAULTS: dict[str, Any] = {
    "camera_device_id": "",
    "inference_stride": 3,
    "inference_max_fps": 10.0,
    "cpu_threads": 2,
    "adaptive_performance": True,
    "camera_retry_attempts": 3,
    "camera_retry_delay": 1.0,
    "identity_use_calibration": True,
    "identity_policy_version": 2,
    "identity_hold_seconds": 2.0,
    "owner_continuity_enabled": True,
    "identity_interval_seconds": 0.3,
    "security_cooldown": 0.8,
    "security_unverified_grace_seconds": 5.0,
    "identity_threshold": 0.45,
    "identity_confirm_frames": 4,
    "identity_interval_frames": 5,
    "identity_max_age": 1.5,
    "security_confirm_frames": 3,
    "pose_enabled": True,
    "snapshots_enabled": False,
    "snapshot_retention_days": 7,
    "notifications_enabled": True,
    "monitor_on_start": False,
    "close_to_tray": True,
    "setup_complete": False,
    "protection_enabled": False,
    "protection_mode": "monitor",
    "protection_delay_seconds": 5.0,
    "protection_min_confirmations": 3,
    "protection_warning_before_lock": True,
    "protection_cooldown_seconds": 30.0,
    "protection_notifications_enabled": True,
    "protection_events_enabled": True,
}


class SettingsError(ValueError):
    """Настройки нельзя проверить или сохранить; текст пригоден для диалога GUI."""


def default_settings() -> dict[str, Any]:
    """Новая независимая копия CLI defaults и дополнений desktop-приложения."""
    return config.load_config(resource_path("config/defaults.json")) | DEFAULTS


def defaults() -> dict[str, Any]:
    """Значения для кнопки восстановления без немедленной записи на диск."""
    return default_settings()


def validate_settings(values: dict[str, Any]) -> dict[str, Any]:
    """Проверить частичные настройки и вернуть полный набор значений."""
    if not isinstance(values, dict):
        raise SettingsError("Настройки должны быть JSON-объектом.")
    defaults = default_settings()
    unknown = set(values) - set(defaults)
    if unknown:
        raise SettingsError(f"Неизвестные параметры: {', '.join(sorted(map(str, unknown)))}")
    config._validate({key: value for key, value in values.items() if key not in DEFAULTS})
    for key, value in values.items():
        if key not in DEFAULTS:
            continue
        default = DEFAULTS[key]
        if type(default) is str:
            valid = isinstance(value, str) and len(value) <= 1024
            description = "строка длиной до 1024 символов"
            if key == "protection_mode":
                valid = value in {"monitor", "warning", "windows_lock"} if isinstance(value, str) else False
                description = "monitor, warning или windows_lock"
        elif type(default) is bool:
            valid = type(value) is bool
            description = "true или false"
        elif type(default) is int:
            valid = type(value) is int and value > 0
            description = "положительное целое число"
            if key == "protection_min_confirmations":
                valid = type(value) is int and 3 <= value <= 20
                description = "целое число от 3 до 20"
        else:
            valid = type(value) in {float, int}
            try:
                valid = valid and math.isfinite(value)
            except OverflowError:
                valid = False
            if key == "identity_threshold":
                valid = valid and 0.3 <= value <= 0.8
                description = "число от 0.3 до 0.8"
            elif key == "identity_interval_seconds":
                valid = valid and .25 <= value <= .5
                description = "число от 0.25 до 0.5 секунды"
            elif key == "identity_hold_seconds":
                valid = valid and .5 <= value <= 2.5
                description = "число от 0.5 до 2.5 секунды"
            elif key == "security_unverified_grace_seconds":
                valid = valid and 3 <= value <= 15
                description = "число от 3 до 15 секунд"
            elif key == "protection_delay_seconds":
                valid = valid and 3 <= value <= 60
                description = "число от 3 до 60 секунд"
            elif key == "protection_cooldown_seconds":
                valid = valid and 10 <= value <= 300
                description = "число от 10 до 300 секунд"
            else:
                valid = valid and value > 0
                description = "конечное положительное число"
        if not valid:
            raise SettingsError(f"Параметр {key}: ожидалось {description}.")
    return defaults | values


class SettingsStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else user_data_dir() / "settings.json"
        self.warning: str | None = None

    def load(self) -> dict[str, Any]:
        self.warning = None
        defaults = default_settings()
        try:
            with self.path.open(encoding="utf-8-sig") as stream:
                values = json.load(stream)
            if isinstance(values, dict) and "identity_policy_version" not in values:
                # Upgrade only known legacy defaults, leaving the personal
                # recognition threshold/profile and explicit custom values alone.
                if values.get("identity_hold_seconds") == .8:
                    values["identity_hold_seconds"] = 2.0
                if values.get("identity_confirm_frames") == 3:
                    values["identity_confirm_frames"] = 4
            return validate_settings(get_platform().normalize_camera_settings(values))
        except FileNotFoundError:
            return defaults
        except (OSError, ValueError, TypeError):
            self.warning = "Не удалось прочитать настройки. Используются безопасные значения по умолчанию."
            # Не перезаписываем оригинал при восстановлении: он остаётся доступен
            # для ручного исправления, а копия защищает его при следующем save().
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            backup = self.path.with_name(f"{self.path.name}.invalid-{stamp}.bak")
            try:
                shutil.copy2(self.path, backup)
                self.warning += f" Резервная копия: {backup.name}."
            except OSError:
                self.warning += " Создать резервную копию не удалось; исходный файл сохранён."
            return defaults

    def save(self, settings: dict[str, Any]) -> None:
        values = validate_settings(settings)
        temporary: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Временный файл в том же каталоге: os.replace атомарен в пределах тома.
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=f".{self.path.name}.", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump(values, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            for attempt, delay in enumerate((.02, .05, .1, 0.)):
                try:
                    os.replace(temporary, self.path)
                    break
                except PermissionError as error:
                    # Windows indexing/cloud scanners can briefly hold the
                    # destination after load(). Never delete the old settings
                    # or retry permanent errors indefinitely.
                    if os.name != "nt" or getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 3:
                        raise
                    time.sleep(delay)
            self.warning = None
        except OSError as error:
            raise SettingsError("Не удалось сохранить настройки. Проверьте доступ к локальной папке данных.") from error
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def reset(self) -> dict[str, Any]:
        defaults = default_settings()
        self.save(defaults)
        return defaults
