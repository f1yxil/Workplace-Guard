"""Встроенные defaults → пользовательский JSON → переопределения CLI в main.

Исходники читают config/defaults.json. Сборка при первом запуске создаёт
config.json в user_data_dir(), затем читает его поверх встроенных defaults.
Явный путь --config читается относительно текущей папки; файл не создаётся.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .paths import is_frozen, resource_path, user_data_dir

_ENUMS = {
    "detector": {"yolo", "hog"},
    "camera_backend": {"auto", "dshow", "msmf", "avfoundation"},
}
_STRINGS = {"model", "pose_model", "device"}
_POSITIVE_INTS = {
    "width", "height", "confirm_frames", "pose_recheck_frames", "pose_max_per_frame",
}
_NONNEGATIVE_INTS = {"camera_index", "max_camera_index", "camera_fps"}
_IMAGE_SIZES = {"imgsz", "pose_imgsz"}
_PROBABILITIES = {"confidence", "match_iou", "pose_threshold", "pose_keypoint_confidence"}
_POSITIVE_FLOATS = {"open_timeout", "read_timeout", "lost_timeout"}
_NONNEGATIVE_FLOATS = {"pose_cache_seconds"}
_FINITE_FLOATS = {"hog_threshold"}
_BOOLEANS = {"debug_detections"}
_KNOWN_KEYS = (
    set(_ENUMS) | _STRINGS | _POSITIVE_INTS | _NONNEGATIVE_INTS | _IMAGE_SIZES
    | _PROBABILITIES | _POSITIVE_FLOATS | _NONNEGATIVE_FLOATS | _FINITE_FLOATS | _BOOLEANS
)


def default_config_path() -> Path:
    """Путь конфигурации по умолчанию; вызов сам не создаёт файл."""
    return user_data_dir() / "config.json" if is_frozen() else resource_path("config/defaults.json")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        # utf-8-sig принимает обычный UTF-8 и BOM от некоторых Windows-редакторов.
        with path.open(encoding="utf-8-sig") as stream:
            values = json.load(stream)
    except (OSError, ValueError) as error:
        raise ValueError(f"Не удалось прочитать конфигурацию {path}: {error}") from error
    if not isinstance(values, dict):
        raise ValueError(f"Конфигурация {path} должна быть JSON-объектом")
    return values


def _validate(values: dict[str, Any]) -> None:
    unknown = set(values) - _KNOWN_KEYS
    if unknown:
        raise ValueError(f"Неизвестные параметры конфигурации: {', '.join(sorted(unknown))}")
    for key, value in values.items():
        valid = True
        description = "недопустимое значение"
        if key in _ENUMS:
            valid = isinstance(value, str) and value in _ENUMS[key]
            description = f"ожидалось одно из {', '.join(sorted(_ENUMS[key]))}"
        elif key in _STRINGS:
            valid = isinstance(value, str) and bool(value.strip())
            description = "ожидалась непустая строка"
            if valid and key in {"model", "pose_model"}:
                valid = Path(value).suffix.lower() == ".pt"
                description = "ожидался путь к модели .pt"
        elif key in _BOOLEANS:
            valid = type(value) is bool
            description = "ожидалось true или false"
        elif key in _POSITIVE_INTS | _NONNEGATIVE_INTS | _IMAGE_SIZES:
            minimum = 0 if key in _NONNEGATIVE_INTS else 1
            valid = type(value) is int and value >= minimum
            description = f"ожидалось целое число >= {minimum}"
            if valid and key == "camera_fps":
                valid = value in (0, 15, 30)
                description = "ожидалось 0 (автоматически), 15 или 30"
            if valid and key in _IMAGE_SIZES:
                valid = value % 32 == 0
                description = "ожидалось положительное целое число, кратное 32"
        else:
            valid = type(value) in {int, float}
            if valid:
                try:
                    valid = math.isfinite(value)
                except OverflowError:
                    valid = False
            description = "ожидалось конечное число"
            if valid and key in _PROBABILITIES:
                valid = 0 <= value <= 1
                description = "ожидалось число от 0 до 1"
                if key in {"match_iou", "pose_keypoint_confidence"}:
                    valid = 0 < value <= 1
                    description = "ожидалось число больше 0 и не больше 1"
            elif valid and key in _POSITIVE_FLOATS:
                valid = value > 0
                description = "ожидалось положительное число"
            elif valid and key in _NONNEGATIVE_FLOATS:
                valid = value >= 0
                description = "ожидалось неотрицательное число"
        if not valid:
            raise ValueError(f"Параметр {key}: {description}; получено {value!r}")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Загрузить и проверить встроенные настройки и необязательный пользовательский JSON."""
    defaults = _read_json(resource_path("config/defaults.json"))
    _validate(defaults)
    missing = _KNOWN_KEYS - set(defaults)
    if missing:
        raise ValueError(f"Во встроенной конфигурации отсутствуют параметры: {', '.join(sorted(missing))}")
    if path is None and not is_frozen():
        return defaults
    config_path = Path(path).expanduser() if path is not None else default_config_path()
    if path is None:
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            # Режим x сохраняет существующий файл и исключает перезапись при двух запусках.
            with config_path.open("x", encoding="utf-8") as stream:
                json.dump(defaults, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        except FileExistsError:
            pass
        except OSError as error:
            raise ValueError(f"Не удалось создать конфигурацию {config_path}: {error}") from error
    overrides = _read_json(config_path)
    _validate(overrides)
    return defaults | overrides
