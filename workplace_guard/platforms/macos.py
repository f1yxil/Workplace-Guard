"""macOS integration. Native imports are lazy and never executed on Windows."""
from pathlib import Path
import hashlib
import logging

from .base import RuntimePlatform

LOGGER = logging.getLogger(__name__)

class MacOSPlatform(RuntimePlatform):
    key = "darwin"
    camera_backends = ("auto", "avfoundation")
    camera_guidance = "Разрешите камеру для Workplace Guard в «Системные настройки → Конфиденциальность и безопасность → Камера». После изменения разрешения перезапустите приложение."

    def data_directory(self):
        return Path.home() / "Library" / "Application Support" / "WorkplaceGuard"

    def logs_directory(self):
        return Path.home() / "Library" / "Logs" / "WorkplaceGuard"

    def camera_devices(self):
        # Mirror AVFoundation's video + muxed device list without creating an
        # AVCaptureSession. Native ordering must still be checked on a real Mac.
        from AVFoundation import AVCaptureDevice, AVMediaTypeVideo, AVMediaTypeMuxed
        devices = list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo) or ())
        devices += list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeMuxed) or ())
        result, seen = [], set()
        for native_index, item in enumerate(devices):
            try:
                identity = str(item.uniqueID() or "")
                name = str(item.localizedName() or f"Камера {native_index}")
            except Exception as error:
                # A USB device can disappear during metadata enumeration. Keep
                # other devices usable and never compact their native indices.
                LOGGER.warning("AVFoundation device metadata skipped (%s)", type(error).__name__)
                continue
            if identity and identity in seen:
                continue
            if identity:
                seen.add(identity)
            # Preserve the original native index after deduplication: compacting
            # the list can silently select another device in OpenCV's combined
            # video + muxed enumeration. Never create a capture to list devices.
            result.append({
                "index": native_index, "name": name,
                "device_id": hashlib.sha256(identity.encode()).hexdigest()[:24] if identity else "",
                "source": "avfoundation", "index_backend": "avfoundation",
                "backend_indices": {"avfoundation": native_index},
            })
        return result
