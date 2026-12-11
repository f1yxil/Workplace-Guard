"""Platform capabilities only; business rules never import native OS APIs."""
from pathlib import Path
import os


class RuntimePlatform:
    key = "generic"
    camera_backends = ("auto",)
    camera_guidance = "Проверьте подключение камеры и разрешения операционной системы."
    system_lock_supported = False

    def data_directory(self):
        return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "WorkplaceGuard"

    def logs_directory(self):
        return self.data_directory() / "logs"

    def capabilities(self):
        return {"platform": self.key, "camera_backends": list(self.camera_backends),
                "system_lock_enabled": False, "system_lock_supported": self.system_lock_supported,
                "protection_mode": "observe_only", "notifications": "Qt system tray; OS delivery not verified"}

    def lock_session(self):
        """Unsupported platforms cannot emulate a system authentication screen."""
        raise NotImplementedError("Штатная блокировка недоступна на этой системе.")

    def normalize_camera_settings(self, values):
        if not isinstance(values, dict):
            raise ValueError("Настройки должны быть JSON-объектом.")
        result = dict(values)
        backend = result.get("camera_backend", "auto")
        known = {"auto", "dshow", "msmf", "avfoundation"}
        if backend in known and backend not in self.camera_backends:
            result.update(camera_backend="auto", camera_index=0, camera_device_id="")
        # A settings file copied from Windows cannot opt another OS into an
        # unsupported native action or advertise protection it cannot provide.
        if result.get("protection_mode") == "windows_lock" and not self.system_lock_supported:
            result.update(protection_enabled=False, protection_mode="monitor")
        return result
