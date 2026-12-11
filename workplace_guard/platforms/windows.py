"""Windows integration; importing this module does not load winreg/user32."""
from pathlib import Path
import os
import sys

from .base import RuntimePlatform


class WindowsPlatform(RuntimePlatform):
    key = "win32"
    camera_backends = ("auto", "dshow", "msmf")
    system_lock_supported = True
    camera_guidance = "Проверьте «Параметры Windows → Конфиденциальность → Камера» и доступ для классических приложений. Закройте другие программы с камерой."

    def data_directory(self):
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "WorkplaceGuard"

    def lock_session(self):
        """Request the standard Windows lock; success means initiated, not verified.

        Loaded lazily only after an explicitly enabled protection action or a
        separately confirmed user test. Imports/capability checks never call it.
        https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-lockworkstation
        """
        if sys.platform != "win32":
            raise NotImplementedError("Блокировка Windows доступна только в Windows.")
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        request_lock = user32.LockWorkStation
        request_lock.argtypes = []
        request_lock.restype = wintypes.BOOL
        if not request_lock():
            raise OSError(ctypes.get_last_error(), "Windows отклонила запрос блокировки сеанса.")
        return True
