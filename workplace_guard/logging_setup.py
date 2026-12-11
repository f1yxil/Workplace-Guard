"""Ротация технического журнала; кадры и биометрические признаки не логируются."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import os
import platform
from uuid import uuid4

from .paths import user_data_dir, user_log_dir
from .version import __version__

SESSION_ID = uuid4().hex[:12]


class PrivateFormatter(logging.Formatter):
    def format(self, record):
        text = super().format(record)
        # Redact both messages and formatted exception tracebacks in owned handlers.
        roots = {str(Path.home()), os.environ.get("USERPROFILE", "")}
        for root in sorted(roots, key=len, reverse=True):
            if root:
                text = text.replace(root, "<user>").replace(root.replace("\\", "/"), "<user>")
        return text


def configure_logging() -> Path | None:
    """Настроить свои handlers, сохранив чужие (например pytest), без накопления."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        if getattr(handler, "_workplace_guard", False):
            root.removeHandler(handler)
            handler.close()
    formatter = PrivateFormatter(f"%(asctime)s %(levelname)s session={SESSION_ID} %(name)s: %(message)s")
    if sys.stderr is not None:
        console = logging.StreamHandler(sys.stderr)
        console._workplace_guard = True
        console.setFormatter(formatter)
        root.addHandler(console)
    path = user_log_dir() / "workplace_guard.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=2 * 1024 * 1024, backupCount=3,
                                      encoding="utf-8", delay=False)
        handler._workplace_guard = True
        handler.setFormatter(formatter)
        root.addHandler(handler)
        root.info("Application version=%s frozen=%s OS=%s", __version__, bool(getattr(sys, "frozen", False)), platform.platform())
        return path
    except OSError:
        root.warning("Файл технического журнала недоступен; сообщения выводятся в консоль, если она открыта.")
        return None
