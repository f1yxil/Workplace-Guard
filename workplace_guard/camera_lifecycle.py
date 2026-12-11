"""Process-wide ownership and a small, non-biometric last-working-mode cache."""
from __future__ import annotations

from copy import deepcopy
import json
import hashlib
import logging
from pathlib import Path
import threading
import time
import uuid

from .paths import user_data_dir

LOGGER = logging.getLogger(__name__)
_NATIVE_EVENTS = {
    "native_open_started": "native_open_attempts",
    "camera_opened": "native_opened",
    "native_release_completed": "native_released",
}


class CameraOwnershipError(RuntimeError):
    def __init__(self, message, *, pending_index=None, pending_pid=None):
        super().__init__(message)
        self.pending_index = pending_index
        self.pending_pid = pending_pid


class CameraManager:
    """One native owner in the application, including diagnostics/registration.

    A failed OS shutdown deliberately keeps its lease. Another worker must not
    touch that device until the OS confirms that the previous process exited.
    This object owns lifecycle only. The existing capture process owns frames.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._owners = {}
        self._counts = {}
        self._last = {}

    def acquire(self, index, requester, reason):
        with self._lock:
            if self._owners:
                pending_index, owner = next(iter(self._owners.items()))
                if owner["state"] == "SHUTDOWN_FAILED":
                    raise CameraOwnershipError("Остановка процесса камеры ещё не подтверждена.",
                                               pending_index=pending_index,
                                               pending_pid=owner.get("shutdown_pending_pid"))
                raise CameraOwnershipError("Камера ещё используется другим режимом приложения. Дождитесь его остановки.")
            token = uuid.uuid4().hex
            counts = self._counts.setdefault(index, {"open_calls": 0, "release_calls": 0})
            counts["open_calls"] += 1
            self._owners[index] = {"token": token, "requester": requester, "state": "OPENING",
                                   "reason": reason, "started": time.monotonic()}
            LOGGER.info("Camera open requested: index=%s requester=%s reason=%s open=%s release=%s",
                         index, requester, reason, counts["open_calls"], counts["release_calls"])
            return token

    def ready(self, index, token, info=None):
        with self._lock:
            owner = self._owners.get(index)
            if owner and owner["token"] == token:
                owner["state"] = "READY"
                owner["open_seconds"] = time.monotonic() - owner["started"]
                owner["mode"] = deepcopy(info or {})
                LOGGER.info("Camera ready: index=%s requester=%s open_seconds=%.3f requested=%s actual=%s timings=%s",
                             index, owner["requester"], owner["open_seconds"],
                             owner["mode"].get("requested", {}), owner["mode"].get("applied", {}),
                             owner["mode"].get("timings", {}))

    def process_started(self, index, token, pid):
        with self._lock:
            owner = self._owners.get(index)
            if owner and owner["token"] == token:
                owner["capture_process"] = {"pid": pid, "exit_confirmed": False, "exit_code": None,
                    "forced": False, "shutdown_timed_out": False, "native_opened": False,
                    "native_released": False, "elapsed_ms": None}

    def record_native_event(self, index, token, event):
        counter = _NATIVE_EVENTS.get(event)
        if counter is None:
            return
        with self._lock:
            owner = self._owners.get(index)
            if owner and owner["token"] == token:
                counts = self._counts[index]
                counts[counter] = counts.get(counter, 0) + 1
                if counter in {"native_opened", "native_released"} and "capture_process" in owner:
                    owner["capture_process"][counter] = True

    def release(self, index, token, *, stopped=True, reason="stop", pending_pid=None,
                exit_code=None, forced=False, elapsed_ms=None, io_cancel_requested=False):
        with self._lock:
            owner = self._owners.get(index)
            if not owner or owner["token"] != token:
                return
            if not owner.get("release_requested"):
                self._counts[index]["release_calls"] += 1
                owner["release_requested"] = True
            elif not stopped:
                return  # Repeated cleanup does not release a failed OS lease.
            LOGGER.info("Camera release: index=%s requester=%s reason=%s stopped=%s open=%s release=%s",
                         index, owner["requester"], reason, stopped,
                         self._counts[index]["open_calls"], self._counts[index]["release_calls"])
            owner["release_reason"] = reason
            process = owner.get("capture_process")
            if process is not None:
                process.update(exit_confirmed=stopped, exit_code=exit_code if stopped else None,
                               forced=forced or process["forced"],
                               shutdown_timed_out=not stopped or process["shutdown_timed_out"])
                if elapsed_ms is not None:
                    process["elapsed_ms"] = elapsed_ms
                if io_cancel_requested:
                    process["io_cancel_requested"] = True
            if stopped:
                owner.pop("shutdown_pending_pid", None)
                self._last[index] = {**owner, "state": "CLOSED"}
                del self._owners[index]
            else:
                owner["state"] = "SHUTDOWN_FAILED"
                owner["shutdown_pending_pid"] = pending_pid

    def activate(self, index, requester):
        with self._lock:
            owner = self._owners.get(index)
            if owner and owner["requester"] == requester and owner["state"] == "READY":
                owner["state"] = "STREAMING"

    def handoff(self, index, requester, reason="mode_handoff"):
        """Rename the serialized consumer of an already open camera.

        The session wrapper must first detach/finish the previous consumer.
        Native ownership, its token, and open/release counters never change.
        An opening or shutdown-pending device cannot be handed to another mode.
        """
        with self._lock:
            owner = self._owners.get(index)
            if (owner is None or owner["state"] not in {"READY", "STREAMING"}
                    or owner.get("release_requested")):
                raise CameraOwnershipError("Передача камеры недоступна: дождитесь безопасного завершения текущей операции.")
            if not isinstance(requester, str) or not requester:
                raise ValueError("Camera consumer must be named")
            previous = owner["requester"]
            owner["requester"] = requester
            LOGGER.info("Camera consumer handoff: index=%s previous=%s requester=%s reason=%s open=%s release=%s",
                        index, previous, requester, reason,
                        self._counts[index]["open_calls"], self._counts[index]["release_calls"])
            return True

    def reconnecting(self, index, reason):
        with self._lock:
            if not self._owners:
                self._last[index] = {**self._last.get(index, {}), "state": "RECONNECTING", "reason": reason}

    def closed(self, index):
        with self._lock:
            if not self._owners:
                self._last[index] = {**self._last.get(index, {}), "state": "CLOSED"}

    def snapshot(self, index):
        with self._lock:
            owner = self._owners.get(index, self._last.get(index, {}))
            return {**self._counts.get(index, {"open_calls": 0, "release_calls": 0}),
                    **{counter: self._counts.get(index, {}).get(counter, 0)
                       for counter in _NATIVE_EVENTS.values()},
                    "session_open_calls": sum(row["open_calls"] for row in self._counts.values()),
                    "session_release_calls": sum(row["release_calls"] for row in self._counts.values()),
                    "state": owner.get("state", "CLOSED"), "requester": owner.get("requester"),
                    "open_seconds": owner.get("open_seconds"), "reason": owner.get("reason"),
                    "shutdown_pending_pid": owner.get("shutdown_pending_pid"),
                    "capture_process": deepcopy(owner.get("capture_process")),
                    "release_reason": owner.get("release_reason"), "last_mode": deepcopy(owner.get("mode", {})),
                    "reopen_calls": max(0, self._counts.get(index, {}).get("open_calls", 0) - 1)}


CAMERA_MANAGER = CameraManager()


def camera_shutdown_error(lifecycle, *, retained=False):
    """Validate the current lease's native device and process evidence."""
    process = lifecycle.get("capture_process") or {}
    pid = process.get("pid") or lifecycle.get("shutdown_pending_pid")
    if not pid:
        return "Не удалось подтвердить PID процесса камеры."
    if lifecycle.get("shutdown_pending_pid") or process.get("shutdown_timed_out"):
        return f"Истёк срок остановки процесса камеры (PID {pid})."
    if process.get("forced"):
        return f"Потребовалась принудительная остановка процесса камеры (PID {pid})."
    if process.get("io_cancel_requested"):
        return f"При остановке потребовалась аварийная отмена ввода-вывода камеры (PID {pid})."
    if retained:
        if (lifecycle.get("state") in {"READY", "STREAMING"} and process.get("native_opened") is True
                and process.get("exit_confirmed") is False and not process.get("native_released")):
            return None
        return f"Передача работающей камеры не подтверждена (PID {pid})."
    if lifecycle.get("state") != "CLOSED" or process.get("exit_confirmed") is not True:
        return f"ОС не подтвердила завершение процесса камеры (PID {pid})."
    if process.get("exit_code") != 0 or process.get("native_released") is not True:
        return f"Штатное освобождение устройства не подтверждено (PID {pid}, код {process.get('exit_code')})."
    return None


class CameraModeCache:
    """Persist only actual mode metadata; atomic writes never affect preview."""
    _lock = threading.Lock()

    def __init__(self, path: Path | None = None):
        self.path = path or user_data_dir() / "camera_mode.json"

    def _backend_file(self, device_id):
        from .camera_devices import machine_fingerprint
        digest = hashlib.sha256(f"{machine_fingerprint()}:{device_id}".encode()).hexdigest()
        return self.path.parent / f"camera-backends-{digest}.json"

    @staticmethod
    def _read_backends(path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {k: v for k, v in data.items()
                    if k in {"msmf", "dshow"} and type(v) is int and v >= 0}
        except (OSError, ValueError, AttributeError):
            return {}

    def backend_history(self, device_id):
        return self._read_backends(self._backend_file(device_id)) if device_id else {}

    def record_backend(self, device_id, backend, clean):
        if not device_id or backend not in {"msmf", "dshow"}:
            return
        path = self._backend_file(device_id)
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            with self._lock:
                history = self._read_backends(path)
                history[backend] = history.get(backend, 0) + 1 if clean else 0
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(json.dumps(history), encoding="utf-8")
                temporary.replace(path)
        except OSError:
            LOGGER.warning("Cannot save camera backend shutdown result", exc_info=True)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                LOGGER.debug("Cannot remove temporary camera backend record", exc_info=True)

    @staticmethod
    def key(index, width, height, backend, fps, fourcc, device_id=""):
        from .camera_devices import machine_fingerprint
        return json.dumps([machine_fingerprint(), device_id, index, width, height, backend, fps, fourcc], separators=(",", ":"))

    def get(self, key):
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("version") != 1:
                return None
            if payload.get("key") != key:
                # An enumerated device keeps its known mode after USB order
                # changes. Only a nonempty matching hash on the same machine
                # permits an index difference; every requested mode option
                # must still match. Manual indices never receive this trust.
                stored, requested = json.loads(payload.get("key", "null")), json.loads(key)
                if not (isinstance(stored, list) and isinstance(requested, list)
                        and len(stored) == len(requested) == 8
                        and isinstance(stored[1], str) and bool(stored[1])
                        and stored[:2] == requested[:2] and stored[3:] == requested[3:]
                        and type(stored[2]) is int and type(requested[2]) is int
                        and stored[2] >= 0 and requested[2] >= 0):
                    return None
            mode = payload["mode"]
            from .platforms import available_camera_backends
            if (mode["backend"] not in available_camera_backends()
                    or type(mode["width"]) is not int or type(mode["height"]) is not int
                    or not 0 < mode["width"] <= 16384 or not 0 < mode["height"] <= 16384
                    or mode["fps"] not in {0, 15, 30}
                    or (mode.get("fourcc") is not None and
                        (not isinstance(mode["fourcc"], str) or len(mode["fourcc"]) != 4 or not mode["fourcc"].isascii()))):
                return None
            return {name: mode[name] for name in ("backend", "width", "height", "fps", "fourcc")}
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            LOGGER.warning("Camera mode cache ignored: invalid or unreadable mode metadata")
            return None

    def selected_device(self, request_key):
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            value = payload.get("selected_device", {})
            if (payload.get("request_key") == request_key and isinstance(value, dict)
                    and type(value.get("index")) is int and value["index"] >= 0
                    and isinstance(value.get("device_id"), str)):
                return value
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return None

    def save(self, key, mode, *, selected_device=None, request_key=None):
        temporary = None
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.path.with_name(self.path.name + "." + uuid.uuid4().hex + ".tmp")
                temporary.write_text(json.dumps({"version": 1, "key": key, "mode": mode,
                                                 "selected_device": selected_device,
                                                 "request_key": request_key}, indent=2), encoding="utf-8")
                temporary.replace(self.path)
        except OSError:
            LOGGER.warning("Camera mode could not be cached; preview remains available")
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
