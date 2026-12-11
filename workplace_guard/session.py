"""Single local session, crash marker and narrowly scoped temporary cleanup."""
import json
import os
import logging
import tempfile
from pathlib import Path
from PySide6.QtCore import QLockFile

from .version import __version__
from .logging_setup import SESSION_ID

LOGGER = logging.getLogger(__name__)


class SessionGuard:
    def __init__(self, root):
        self.root = Path(root)
        self._closed = False
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = QLockFile(str(self.root / "application.lock"))
        # A crash leaves the marker and lock behind; Qt can reclaim it after
        # the short stale interval, while a live process remains protected.
        self.lock.setStaleLockTime(30000)
        if not self.lock.tryLock(0):
            raise RuntimeError("Workplace Guard уже запущен. Откройте его через значок в системном трее.")
        self.marker = self.root / "session.json"
        self.recovered = self.marker.exists()
        self.session_id = SESSION_ID
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.root,
                                             prefix=".session-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump({"id": self.session_id, "version": __version__, "pid": os.getpid()}, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.marker)
            temporary = None
            for directory, pattern in ((self.root, ".settings.json.*.tmp"), (self.root / "owner", ".profile-*.tmp")):
                if directory.is_symlink():
                    continue
                for path in directory.glob(pattern):
                    if path.is_file() and not path.is_symlink():
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:
                            LOGGER.warning("Не удалось очистить временный файл предыдущей сессии")
        except Exception:
            self.lock.unlock()
            raise
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    # A cloud-synchronised user-data directory can briefly
                    # hold a just-written file.  Cleanup is best-effort and
                    # must never hide the actionable startup error above.
                    LOGGER.warning("Не удалось удалить временный маркер сессии")

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.marker.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("Не удалось удалить маркер завершённой сессии")
        finally:
            self.lock.unlock()
