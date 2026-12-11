"""Camera metadata discovery without opening a capture device.

Native DirectShow and Media Foundation indices are recorded independently.
Matching symbolic device paths connect the two backend enumerations without
assuming their ordering is equal. Qt descriptions are display-only fallback.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import json
import logging
import platform
import subprocess
import sys
import threading
import time

LOGGER = logging.getLogger(__name__)
_lock = threading.Lock()
_condition = threading.Condition(_lock)
_cached_at = float("-inf")
_cached_devices = []
_cache_generation = 0
_enumeration_generation = None
_prefetch_lock = threading.Lock()
_prefetch_thread = None

# Metadata-only COM enumeration, isolated with a hard process timeout. Some
# third-party camera providers hang even during device enumeration.
_METADATA_TIMEOUT = 5.0


def _windows_metadata_script():
    """The optional EXE and PowerShell fallback compile the same C# source."""
    from .paths import resource_path
    source = resource_path("assets/camera_devices/metadata.cs").read_text(encoding="utf-8")
    return ("$ErrorActionPreference = 'Stop'\n"
            "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
            "Add-Type -ReferencedAssemblies System.Web.Extensions -TypeDefinition @'\n"
            + source + "\n'@\n"
            "$directShow = @(); $mediaFoundation = @()\n"
            "try { $directShow = @([CameraMetadata]::Get()) } catch {}\n"
            "try { $mediaFoundation = @([MediaFoundationMetadata]::Get()) } catch {}\n"
            "ConvertTo-Json -InputObject @{ DirectShow=$directShow; MediaFoundation=$mediaFoundation } -Depth 4 -Compress\n")


def _metadata_helper_path():
    if sys.platform != "win32":
        return None
    from .paths import resource_path, is_frozen
    relative = ("helpers/WorkplaceGuardCameraProbe.exe" if is_frozen() else
                "build/runtime/helpers/WorkplaceGuardCameraProbe.exe")
    path = resource_path(relative)
    return path if path.is_file() else None



def machine_fingerprint():
    """Opaque local cache discriminator, never a raw username or machine GUID."""
    value = platform.node() + "|" + sys.platform
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                value = str(winreg.QueryValueEx(key, "MachineGuid")[0])
        except OSError:
            pass
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def _directshow_devices():
    started = time.monotonic()
    helper = _metadata_helper_path()
    if helper is not None:
        try:
            rows = _run_metadata_command([str(helper)], _METADATA_TIMEOUT)
            LOGGER.info("Camera metadata query: implementation=compiled_helper elapsed_ms=%.1f physical_capture_opened=false",
                        (time.monotonic() - started) * 1000)
            return rows
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
            # An unavailable .NET runtime or broken optional helper must not
            # remove the existing PowerShell/manual-index recovery path.
            LOGGER.warning("Camera metadata helper unavailable: reason=%s", type(error).__name__)
    remaining = _METADATA_TIMEOUT - (time.monotonic() - started)
    if remaining <= 0:
        raise subprocess.TimeoutExpired("camera metadata discovery", _METADATA_TIMEOUT)
    encoded = base64.b64encode(_windows_metadata_script().encode("utf-16-le")).decode("ascii")
    rows = _run_metadata_command(["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded], remaining)
    LOGGER.info("Camera metadata query: implementation=powershell elapsed_ms=%.1f physical_capture_opened=false",
                (time.monotonic() - started) * 1000)
    return rows


def _run_metadata_command(command, timeout):
    result = subprocess.run(command, capture_output=True, timeout=timeout, check=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if len(result.stdout) > 256 * 1024:
        raise ValueError("Camera metadata output exceeds the bounded report limit")
    values = json.loads(result.stdout.decode("utf-8-sig"))
    return _merge_windows_devices(values)


def _merge_windows_devices(values):
    """Match backend indices by an opaque device path, never by a display name."""
    if not isinstance(values, dict):
        raise ValueError("Invalid Windows camera metadata")
    result, paths = [], {}
    for source, backend in (("DirectShow", "dshow"), ("MediaFoundation", "msmf")):
        rows = values.get(source, [])
        if not isinstance(rows, list):
            raise ValueError("Invalid Windows camera device list")
        for row in rows[:32]:
            if not isinstance(row, dict) or type(row.get("Index")) is not int or not 0 <= row["Index"] < 32:
                continue
            name = row.get("Name") or f"Камера {row['Index']}"
            path = (row.get("Path") or "").casefold()
            # Windows exposes the same capture interface under two known
            # category GUIDs. Keep its full device-instance prefix (including
            # USB interface number), and match only these capture categories.
            # Arbitrary virtual-device links remain opaque and exact-matched.
            matching_path = path
            for category in ("65e8773d-8f56-11d0-a3b9-00a0c9223196", "e5323777-f976-4f5b-9b55-b94699c46e44"):
                suffix = "#{" + category + "}\\global"
                if path.endswith(suffix):
                    matching_path = path[:-len(suffix)]
                    break
            if matching_path and matching_path in paths:
                paths[matching_path]["backend_indices"][backend] = row["Index"]
                continue
            key = path or f"{backend}:{row['Index']}:{name}"
            device = {"index": row["Index"], "name": name,
                      "device_id": hashlib.sha256(key.encode("utf-8")).hexdigest()[:24],
                      "source": "directshow" if backend == "dshow" else "mediafoundation",
                      "index_backend": backend, "backend_indices": {backend: row["Index"]}}
            result.append(device)
            if matching_path:
                paths[matching_path] = device
    return result


def enumerate_camera_devices(refresh=False):
    """Single-flight metadata discovery, outside capture and GUI cache locks.

    The native query has its own process deadline. Invalidation does not wait
    for that query and an old device list cannot repopulate the new generation.
    Concurrent warmup, picker and camera startup share one query/result.
    """
    global _cached_at, _cached_devices, _enumeration_generation
    force_refresh = refresh
    while True:
        with _condition:
            if not force_refresh and time.monotonic() - _cached_at < 60:
                return deepcopy(_cached_devices)
            if _enumeration_generation is not None:
                _condition.wait_for(lambda: _enumeration_generation is None)
                force_refresh = False  # Join, do not immediately repeat it.
                continue
            generation = _cache_generation
            _enumeration_generation = generation
        try:
            devices = _discover_camera_devices()
        except BaseException:
            with _condition:
                _enumeration_generation = None
                _condition.notify_all()
            raise
        with _condition:
            _enumeration_generation = None
            if generation == _cache_generation:
                _cached_at, _cached_devices = time.monotonic(), deepcopy(devices)
                _condition.notify_all()
                return deepcopy(devices)
            # A disconnect/device change occurred while discovery ran. Never
            # publish its stale native indices to a new capture owner.
            LOGGER.info("Camera metadata discarded: reason=devices_changed_during_enumeration")
            _condition.notify_all()
            force_refresh = False


def _discover_camera_devices():
    """Native metadata work only; callers coordinate and cache its result."""
    devices = []
    if sys.platform == "darwin":
        try:
            from .platforms import get_platform
            return get_platform().camera_devices()
        except (ImportError, RuntimeError, OSError, AttributeError):
            LOGGER.warning("AVFoundation camera metadata unavailable; use an explicit native camera index")
            return []
    if sys.platform == "win32":
        try:
            devices = _directshow_devices()
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            LOGGER.warning("Camera metadata enumeration unavailable; manual device index remains available")
            # Qt requires an existing application. Do not instantiate one
            # on a capture thread and do not equate its ordering with DSHOW.
            try:
                from PySide6.QtCore import QCoreApplication
                from PySide6.QtMultimedia import QMediaDevices
                if QCoreApplication.instance() is not None:
                    devices = [{"index": None, "name": item.description(),
                                "device_id": hashlib.sha256(bytes(item.id())).hexdigest()[:24],
                                "source": "qt", "index_backend": None}
                               for item in QMediaDevices.videoInputs()]
            except (ImportError, RuntimeError):
                pass
    return devices


def prefetch_camera_devices():
    """Warm metadata in the background without opening a capture device.

    Call after the GUI is visible. Starting a native metadata process can take
    seconds on a cold Windows session; it must not run on the GUI thread. A
    subsequent camera owner still uses verified enumeration, never an assumed
    saved/Qt index. Concurrent warmups share this one bounded enumeration.
    """
    global _prefetch_thread
    if sys.platform not in {"win32", "darwin"}:
        return None
    with _prefetch_lock:
        if _prefetch_thread is not None and _prefetch_thread.is_alive():
            return _prefetch_thread
        if time.monotonic() - _cached_at < 60:
            return None
        def warm_metadata():
            started = time.perf_counter()
            try:
                enumerate_camera_devices()
                LOGGER.info("Camera metadata ready: elapsed_ms=%.1f physical_capture_opened=false",
                            (time.perf_counter() - started) * 1000)
            except Exception:
                # Preloading is an optimization. An explicit connection or the
                # settings page can retry discovery and explain failures.
                LOGGER.exception("Camera metadata background warmup failed")
        _prefetch_thread = threading.Thread(target=warm_metadata, name="camera-device-metadata", daemon=True)
        _prefetch_thread.start()
        return _prefetch_thread


def invalidate_camera_devices():
    """Discard stale indices after device failure; never enumerate/open here.

    Called from the capture reader, outside the GUI thread. A subsequent
    ordinary connection refreshes metadata once, then reuses its cached mode.
    """
    global _cached_at, _cached_devices, _cache_generation
    with _condition:
        _cache_generation += 1
        _cached_at, _cached_devices = float("-inf"), []
        _condition.notify_all()


def choose_camera_device(index, device_id="", devices=None, backend="auto"):
    """Repair a stale index only when reliable metadata proves it is stale."""
    devices = enumerate_camera_devices() if devices is None else devices
    preferred = ("avfoundation" if sys.platform == "darwin" else
                 "msmf" if backend == "msmf" else "dshow")
    indexed = []
    for row in devices:
        indices = row.get("backend_indices", {})
        mapped_index = indices.get(preferred) if isinstance(indices, dict) else None
        if mapped_index is None and row.get("index_backend") == preferred:
            mapped_index = row.get("index")
        if type(mapped_index) is int and mapped_index >= 0:
            indexed.append(dict(row, index=mapped_index, index_backend=preferred))
    if not indexed and backend == "auto":
        indexed = [dict(row) for row in devices if type(row.get("index")) is int
                   and row.get("index_backend") == "msmf"]
    selected = next((row for row in indexed if device_id and row["device_id"] == device_id), None)
    selected = selected or next((row for row in indexed if row["index"] == index), None)
    selected = selected or (indexed[0] if indexed else {"index": index, "name": f"Камера {index}",
                                                       "device_id": "", "source": "manual", "index_backend": None})
    return dict(selected), [dict(row) for row in devices]


def capture_device_index(device, backend, devices):
    """Return a verified native index or None rather than open another device."""
    mappings = device.get("backend_indices", {})
    mapped = mappings.get(backend) if isinstance(mappings, dict) else None
    if type(mapped) is int and mapped >= 0:
        return mapped
    if device.get("index_backend") == backend or device.get("source") == "manual":
        return device["index"]
    # A single native camera at zero is unambiguous if mapping could not be
    # obtained. Never reuse DSHOW N as MSMF N on a multi-camera machine.
    indexed = [row for row in devices if type(row.get("index")) is int]
    return 0 if len(indexed) == 1 and device["index"] == 0 else None


def camera_privacy_denied():
    """Read explicit Windows webcam policy only; absence is not permission proof."""
    if sys.platform == "darwin":
        try:
            from AVFoundation import AVCaptureDevice, AVMediaTypeVideo
            return AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo) in (1, 2)
        except (ImportError, RuntimeError, AttributeError):
            return False
    if sys.platform != "win32":
        return False
    try:
        import winreg
        path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for suffix in ("", r"\NonPackaged"):
                try:
                    with winreg.OpenKey(hive, path + suffix) as key:
                        if str(winreg.QueryValueEx(key, "Value")[0]).lower() == "deny":
                            return True
                except OSError:
                    continue
    except ImportError:
        pass
    return False
