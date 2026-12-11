"""Пути к ресурсам установки и отдельно к изменяемым пользовательским данным.

PyInstaller onedir размещает ресурсы в ``sys._MEIPASS`` (обычно ``_internal``).
Рабочая папка процесса не влияет на модели и встроенную конфигурацию.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


DEFAULT_PERSON_MODEL = "models/yolo11n.pt"
DEFAULT_POSE_MODEL = "models/yolo11n-pose.pt"


def is_frozen() -> bool:
    """Приложение запущено из собранного PyInstaller executable."""
    return bool(getattr(sys, "frozen", False))


def resource_path(relative: str | Path) -> Path:
    """Найти ресурс относительно исходников или каталога ресурсов сборки."""
    path = Path(relative).expanduser()
    if path.is_absolute():
        return path
    if is_frozen():
        root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    else:
        root = Path(__file__).resolve().parent.parent
    return root / path


def resolve_model_path(path: str | Path) -> Path:
    """Абсолютный пользовательский путь сохранён; относительный — от ресурсов."""
    return resource_path(path)


def resolve_haar_cascade_path() -> Path:
    """Ресурс каскада без обращения к dev-окружению из frozen-сборки.

    В OpenCV wheel XML находится рядом с cv2, а в приложении spec явно
    включает его в _internal/cv2/data. Существование проверяет загрузчик.
    """
    if is_frozen():
        return resource_path("cv2/data/haarcascade_frontalface_default.xml")
    import cv2

    return Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def user_data_dir() -> Path:
    """Вернуть каталог настроек/кэша, не создавая его при импорте или вызове.

    В сборке Windows используются LOCALAPPDATA/WorkplaceGuard, в исходниках —
    .cache/WorkplaceGuard. WORKPLACE_GUARD_HOME позволяет явно задать каталог
    для portable-запуска или тестирования без записи в профиль пользователя.
    """
    override = os.environ.get("WORKPLACE_GUARD_HOME")
    if override:
        return Path(override).expanduser().resolve()
    if is_frozen():
        from .platforms import get_platform
        return get_platform().data_directory()
    return resource_path(".cache/WorkplaceGuard")


def user_log_dir() -> Path:
    if is_frozen() and not os.environ.get("WORKPLACE_GUARD_HOME"):
        from .platforms import get_platform
        return get_platform().logs_directory()
    return user_data_dir() / "logs"


def report_destination(value, suffix):
    """Resolve an explicit report path without overwriting managed data/assets."""
    destination = Path(value).expanduser().resolve()
    root = user_data_dir().resolve()
    protected_files = {root / name for name in (
        "settings.json", "config.json", "events.sqlite3", "events.sqlite3-wal", "events.sqlite3-shm",
        "application.lock", "session.json", "camera_mode.json",
    )}
    protected_dirs = [root / "owner", root / "snapshots", resource_path("config").resolve(), resource_path("models").resolve()]
    if destination in protected_files or any(destination.is_relative_to(path) for path in protected_dirs):
        raise ValueError("Путь отчёта совпадает с пользовательскими данными или ресурсами приложения.")
    if destination.suffix.lower() != suffix:
        raise ValueError(f"Для отчёта нужен отдельный файл {suffix}.")
    return destination
