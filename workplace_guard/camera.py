"""Камера с выбором backend и таймаутами нативных вызовов OpenCV.

VideoCapture живёт в отдельном процессе: зависший драйвер нельзя безопасно
остановить обычным Python-потоком. Драйвер читается непрерывно; IPC передаёт
только последний свежий кадр, независимо от скорости потребителя.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import logging
import math
import multiprocessing as mp
from multiprocessing.connection import Connection, wait as wait_handles
import queue
import signal
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

from .camera_lifecycle import CAMERA_MANAGER, CameraOwnershipError
from .performance import Timings

LOGGER = logging.getLogger(__name__)
_BACKEND_CODES = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF,
                  "avfoundation": cv2.CAP_AVFOUNDATION}
_NATIVE_STOP_WAIT = 1.75  # Finish the current driver call and release the device.
_PROCESS_EXIT_WAIT = 1.0  # Allow runtime teardown after the child has closed IPC.
_SHUTDOWN_WAIT = 0.5  # Each escalation if a driver or child really is stuck.
_PENDING_DRIVER_PROCESSES = {}
_PENDING_DRIVER_LOCK = threading.Lock()
_INTERACTIVE_ACCESS_WAIT = 20.0
CAMERA_ACCESS_WAIT_STATUS = (
    "Камера ещё подключается. Если антивирус запрашивает доступ, ответьте в его окне."
)
_MANUAL_STARTUP_RETRY = frozenset({"permission_denied", "startup_access_timeout", "startup_access_unconfirmed"})
_INVALID_READ_GRACE = .5
_NATIVE_FPS_WINDOW_SECONDS = 2.0
_CONTROL_POLL_INTERVAL = 3.0


def _runtime_image_controls(capture):
    """Read-only, scalar controls; call only from the native reader thread.

    Driver values are backend-specific. In particular -1 is retained as a raw
    value, not interpreted as proof that auto exposure is enabled or disabled.
    A native get can itself block, so this opt-in diagnostic remains protected
    by the same capture-child timeout as read(), never by a competing thread.
    """
    values, errors, latencies = {}, {}, {}
    started = time.perf_counter()
    for name, prop in (("exposure", cv2.CAP_PROP_EXPOSURE),
                       ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE),
                       ("gain", cv2.CAP_PROP_GAIN),
                       ("focus", cv2.CAP_PROP_FOCUS),
                       ("autofocus", cv2.CAP_PROP_AUTOFOCUS)):
        queried = time.perf_counter()
        try:
            value = float(capture.get(prop))
            values[name] = value if math.isfinite(value) else None
            if values[name] is None:
                errors[name] = "non_finite"
        except (TypeError, ValueError, OverflowError, OSError, cv2.error) as error:
            values[name] = None
            errors[name] = type(error).__name__
        latencies[name] = (time.perf_counter() - queried) * 1000
    return {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "monotonic": time.monotonic(), "image_controls": values,
            "unavailable_properties": errors,
            "query_latency_ms": (time.perf_counter() - started) * 1000,
            "property_latency_ms": latencies,
            "read_only": True}


def _camera_event(event, reason, **details):
    """Metadata only; retain the native occurrence time across IPC delays."""
    return {"event": event, "reason": reason,
            "occurred_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **details}


class _StartupBudget:
    """Independent startup phases with one absolute, non-renewable ceiling."""
    def __init__(self, started, open_timeout, read_timeout, *, interactive=False):
        self.open_timeout, self.read_timeout = open_timeout, read_timeout
        self.hard_deadline = started + 3 * open_timeout + read_timeout
        self.deadline = started + open_timeout
        self.phase = 0
        self.interactive = interactive
        self.access_deadline = None
        self.wait_phase = None

    def advance(self, stage, now):
        phase = ({"открытие устройства": 1, "настройка формата, разрешения и FPS": 2,
                  "получение первого кадра": 3}).get(stage)
        if phase is not None and phase > self.phase:
            self.phase = phase
            if phase == 1 and self.interactive:
                self.access_deadline = now + _INTERACTIVE_ACCESS_WAIT
            self.deadline = min(self.hard_deadline,
                                now + (self.read_timeout if phase == 3 else self.open_timeout))

    def wait_for_access(self, now):
        """Give the same native operation one bounded chance to finish."""
        if self.wait_phase is not None or self.access_deadline is None or now >= self.access_deadline:
            return False
        self.wait_phase = self.phase
        self.deadline = self.access_deadline
        self.hard_deadline = max(self.hard_deadline, self.access_deadline + self.open_timeout + self.read_timeout)
        return True


def _exclude_pending_driver_from_exit_join(process, *, termination_requested, lease=None):
    """Keep a failed camera lease without Python's unbounded atexit join.

    Windows TerminateProcess may terminate user threads while its process
    handle remains unsignalled because a camera driver still owns pending I/O.
    multiprocessing's exit handler then calls join() without a timeout. There
    is no public API for excluding that child; narrowly remove this already
    termination-requested camera only from its registered-child set. Keep its
    Process/handle for diagnostics/finalization; never pretend it stopped or
    allow another capture. Tested against the supported Python runtime.
    """
    if not termination_requested or type(process.pid) is not int:
        raise ValueError("A camera child must have received termination before exit detachment")
    from multiprocessing import process as mp_process
    registry = getattr(mp_process, "_children", None)
    if not isinstance(registry, set):
        raise RuntimeError("Unsupported multiprocessing child registry; safe bounded exit unavailable")
    with _PENDING_DRIVER_LOCK:
        registry.discard(process)
        _PENDING_DRIVER_PROCESSES[process] = lease
    LOGGER.error("Camera driver shutdown pending: pid=%s; excluded this terminated child from unbounded exit join; lease remains held",
                 process.pid)


def _cancel_dshow_io(pid, thread_id):
    """Request cancellation only on the capture thread owned by this child."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenThread.restype = wintypes.HANDLE
    kernel.GetProcessIdOfThread.argtypes = [wintypes.HANDLE]
    kernel.GetProcessIdOfThread.restype = wintypes.DWORD
    kernel.CancelSynchronousIo.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenThread(0x0801, False, thread_id)  # QUERY_LIMITED_INFORMATION | TERMINATE
    if not handle:
        return False
    try:
        if kernel.GetProcessIdOfThread(handle) != pid:
            return False
        accepted = bool(kernel.CancelSynchronousIo(handle))
        LOGGER.info("DirectShow CancelSynchronousIo pid=%s accepted=%s winerror=%s",
                    pid, accepted, 0 if accepted else ctypes.get_last_error())
        return accepted
    finally:
        kernel.CloseHandle(handle)


def _process_exited(process):
    # A process with a pending Windows termination can already have an exit
    # code while its kernel object remains unsignalled. The sentinel is the
    # original process handle (an EOF pipe on POSIX), immune to PID reuse.
    return bool(wait_handles([process.sentinel], timeout=0))


def _reap_stopped_camera_processes():
    """On an explicit new attempt reclaim only leases whose OS handle has signalled."""
    with _PENDING_DRIVER_LOCK:
        for process, lease in tuple(_PENDING_DRIVER_PROCESSES.items()):
            if not _process_exited(process):
                continue
            pid = process.pid
            process.join(timeout=0)
            exit_code = process.exitcode
            process.close()
            if lease is not None:
                manager, index, token = lease
                manager.release(index, token, reason="OS_shutdown_confirmed", exit_code=exit_code)
            del _PENDING_DRIVER_PROCESSES[process]
            LOGGER.info("Camera driver shutdown confirmed: pid=%s; lease reclaimed", pid)


def pending_camera_pids():
    """Collect exited camera children and return PIDs still draining OS I/O."""
    _reap_stopped_camera_processes()
    with _PENDING_DRIVER_LOCK:
        return tuple(process.pid for process in _PENDING_DRIVER_PROCESSES)


class CameraError(RuntimeError):
    """Не удалось открыть камеру или получить кадр за отведённое время."""
    def __init__(self, message, *, code="backend_failure", user_message=None, stage=None):
        super().__init__(message)
        self.code = code
        self.stage = stage
        from .platforms import get_platform
        guidance = get_platform().camera_guidance
        self.user_message = user_message or {
            "timeout": "Камера не ответила вовремя. Проверьте подключение и закройте другие приложения с камерой.",
            "permission_denied": "Доступ к камере запрещён. Проверьте разрешения Windows или антивируса и повторите подключение."
                if sys.platform == "win32" else "Операционная система запрещает доступ к камере. " + guidance,
            "startup_access_timeout": "Камера не ответила. Если антивирус запрашивает доступ, ответьте в его окне, затем нажмите «Повторить подключение».",
            "startup_access_unconfirmed": "Доступ к камере не подтверждён. Проверьте запрос антивируса и нажмите «Повторить подключение».",
            "not_found": "Камера не найдена. Подключите её и выберите устройство в настройках.",
            "disconnected": "Видеопоток прервался. Проверьте подключение камеры.",
            "busy_or_unavailable": "Камера недоступна: возможно, она занята другим приложением или доступ запрещён системой. " + guidance,
            "backend_failure": "Камера не передаёт изображение. " + guidance,
            "shutdown_failed": "Драйвер камеры не завершил работу. Закройте Workplace Guard, отключите и снова подключите USB-камеру. Для встроенной камеры может потребоваться перезагрузка компьютера. Повторное открытие заблокировано для безопасности.",
        }.get(code, "Не удалось подключиться к камере. Откройте диагностику.")


class _CameraShutdownError(CameraError):
    """ОС не завершила процесс: запускать следующий backend нельзя."""


def get_camera_backends(backend: str = "auto") -> tuple[str, ...]:
    """Порядок попыток: DirectShow → Media Foundation на Windows."""
    if backend not in _BACKEND_CODES:
        raise ValueError("Неизвестный способ подключения камеры")
    if backend == "auto" and sys.platform == "win32":
        return ("dshow", "msmf")
    if sys.platform == "darwin":
        if backend not in {"auto", "avfoundation"}:
            raise ValueError("На macOS выберите auto или avfoundation")
        return ("avfoundation",)
    return (backend,)


def _check_timeout(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} должен быть положительным конечным числом")


def _valid_frame(success: bool, frame: Any) -> bool:
    return bool(success and isinstance(frame, np.ndarray) and frame.size > 0)


def _explicit_access_denial(error):
    return isinstance(error, PermissionError) or getattr(error, "winerror", None) in {
        5, -2147024891, 0x80070005,
    }


def decode_fourcc(value: float) -> str:
    if not math.isfinite(value) or value <= 0:
        return "unknown"
    number = int(value)
    return "".join(chr((number >> (8 * i)) & 255) for i in range(4)).rstrip("\x00")


def _resolve_configuration_order(backend_code, requested):
    """Negotiate format first; retain the old order for explicit diagnostics.

    DirectShow's early FPS setter repeatedly hung Brio 90 after reopening.
    Format-first passed ten measured reopen cycles and can avoid that setter
    entirely when the selected media type already supplies the requested FPS.
    Other backends already used this order. Overrides remain developer-only.
    """
    if requested is not None:
        if type(requested) is not str or requested not in {"fps-first", "format-first"}:
            raise ValueError("Camera configuration_order must be fps-first, format-first or None")
        if backend_code != cv2.CAP_DSHOW:
            raise ValueError("Camera configuration_order is a DirectShow-only developer option")
        return requested
    return "format-first"


def configure_capture(capture, width, height, fps=30, fourcc=None, stage=lambda text: None,
                      *, fps_first=False):
    """Set only different properties: DSHOW setters can restart a live graph.

    A resolution setter may change both dimensions (or codec/FPS), so query the
    current value immediately before each setter. Compression remains first
    and is reasserted once only if the driver changed it during negotiation.
    """
    requested = {"width": width, "height": height, "fps": fps, "fourcc": fourcc or "driver default"}
    # Keep FPS-first only for explicit developer comparisons. The production
    # order selects compression/resolution, then reads FPS before setting it:
    # the early DirectShow FPS setter hung a real Brio 90 on repeated opens.
    # If a necessary later FPS setter resets MJPG to YUY2, repair it once below.
    properties = [(cv2.CAP_PROP_FPS, fps, "fps_initial")] if fps_first and fps else []
    if fourcc:
        properties.append((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc), "fourcc"))
    properties += [(cv2.CAP_PROP_FRAME_WIDTH, width, "width"),
                   (cv2.CAP_PROP_FRAME_HEIGHT, height, "height")]
    if fps:
        properties.append((cv2.CAP_PROP_FPS, fps, "fps"))
    properties.append((cv2.CAP_PROP_BUFFERSIZE, 1, "buffer_size"))
    accepted, unchanged, errors, timings = {}, [], {}, {}
    for prop, value, name in properties:
        if value is not None:
            # A native getter can block just like a setter. Publish its own
            # stage before entering the driver so a timeout names the real I/O.
            stage(f"запрос {name}")
            query_started = time.perf_counter()
            try:
                current = float(capture.get(prop))
            except (TypeError, ValueError, OverflowError, OSError, cv2.error) as error:
                current = float("nan")
                errors[name + "_query"] = type(error).__name__
            finally:
                timings["query_" + name] = (time.perf_counter() - query_started) * 1000
            if math.isfinite(current) and abs(current - value) < .01:
                unchanged.append(name)
                continue
            stage(f"настройка {name}={value}")
            setting_started = time.perf_counter()
            try:
                accepted[name] = bool(capture.set(prop, value))
            except (TypeError, ValueError, OverflowError, OSError, cv2.error) as error:
                # Several valid providers do not implement optional FPS/buffer
                # setters. Keep their stream and report the actual mode instead
                # of closing it and trying a different physical capture.
                if _explicit_access_denial(error) or name not in {"fps", "fps_initial", "buffer_size"}:
                    raise
                accepted[name] = False
                errors[name] = type(error).__name__
                LOGGER.warning("Camera optional property unsupported: name=%s reason=%s", name, type(error).__name__)
            finally:
                timings["set_" + name] = (time.perf_counter() - setting_started) * 1000
    # DirectShow can select YUY2 again while changing dimensions/FPS, even
    # after accepting MJPG. Reassert once after negotiation, never in a loop.
    stage("запрос fourcc после настройки")
    query_started = time.perf_counter()
    try:
        before_retry = decode_fourcc(float(capture.get(cv2.CAP_PROP_FOURCC)))
    except (TypeError, ValueError, OverflowError, OSError, cv2.error) as error:
        before_retry = "unknown"
        errors["fourcc_query"] = type(error).__name__
    finally:
        timings["query_fourcc_after"] = (time.perf_counter() - query_started) * 1000
    if fourcc and before_retry not in {fourcc, "unknown"}:
        stage(f"повторное применение {fourcc} после {before_retry}")
        setting_started = time.perf_counter()
        accepted["fourcc_reapplied"] = bool(capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc)))
        timings["set_fourcc_reapplied"] = (time.perf_counter() - setting_started) * 1000
    requested["fourcc_before_reapply"] = before_retry
    return {"requested": requested, "accepted": accepted, "unchanged": unchanged,
            "configuration_strategy": "fps_before_compression" if fps_first else "standard",
            "configuration_set_calls": len(accepted), "property_errors": errors,
            "configuration_property_timings_ms": timings}


def applied_capture_mode(capture, frame, *, include_controls=True, stage=lambda text: None):
    """Read actual negotiated mode; optional controls are explicit diagnostics.

    Some otherwise working providers block on exposure/focus metadata. Native
    startup excludes those controls; opt-in runtime polling reads them on the
    same driver thread after preview is already available.
    """
    unavailable = {}
    def value(prop, name):
        stage(f"чтение фактического {name}")
        try:
            result = float(capture.get(prop))
            if math.isfinite(result):
                return result
            unavailable[name] = "non_finite"
        except (TypeError, ValueError, OverflowError, OSError, cv2.error) as error:
            unavailable[name] = type(error).__name__
        return None
    result = {"width": value(cv2.CAP_PROP_FRAME_WIDTH, "width"),
              "height": value(cv2.CAP_PROP_FRAME_HEIGHT, "height"),
              "fps": value(cv2.CAP_PROP_FPS, "fps"),
              "fourcc": decode_fourcc(value(cv2.CAP_PROP_FOURCC, "fourcc") or 0),
              "frame_width": frame.shape[1], "frame_height": frame.shape[0]}
    # Read-only diagnostics. A long exposure can
    # limit physical FPS even when a driver reports FPS=30 and MJPG was applied.
    # These raw backend-specific values are not normalized or changed here:
    # forcing a shorter exposure would affect face quality and lighting.
    result["image_controls"] = {
        name: value(prop, name) for name, prop in (
            ("exposure", cv2.CAP_PROP_EXPOSURE),
            ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE),
            ("gain", cv2.CAP_PROP_GAIN),
            ("focus", cv2.CAP_PROP_FOCUS),
            ("autofocus", cv2.CAP_PROP_AUTOFOCUS),
        )
    } if include_controls else None
    result["image_controls_deferred"] = not include_controls
    stage("чтение фактического backend")
    try:
        result["backend"] = capture.getBackendName()
    except (AttributeError, OSError, cv2.error) as error:
        result["backend"] = "unknown"
        unavailable["backend"] = type(error).__name__
    result["unavailable_properties"] = unavailable
    if unavailable:
        LOGGER.warning("Camera actual-mode metadata partly unavailable: %s; valid frame=%sx%s",
                       unavailable, frame.shape[1], frame.shape[0])
    return result


class _FreshFrames:
    """One slot, one driver reader. A slow pipe sender never stops capture."""
    def __init__(self, capture, first_frame, stop_event=None, *, invalid_read_grace=_INVALID_READ_GRACE):
        self.capture = capture
        self.condition = threading.Condition()
        self.stop = stop_event if stop_event is not None else threading.Event()
        self.frame = first_frame
        self.sequence = 1
        self.first_at = self.captured_at = time.monotonic()
        self._native_times = deque([self.captured_at], maxlen=240)
        self._read_timings = Timings()
        self._read_profile = {}
        self._read_profile_at = -math.inf
        self._diagnostics_enabled = False
        self._diagnostics_interval = _CONTROL_POLL_INTERVAL
        self._last_control_poll = None
        self._controls = None
        self._diagnostics_suspended = None
        self.error = None
        self.invalid_read_grace = invalid_read_grace
        self.events = deque(maxlen=16)
        self.thread = threading.Thread(target=self._run, name="native-camera-reader", daemon=True)

    def enable_diagnostics(self, enabled, interval=_CONTROL_POLL_INTERVAL):
        if type(enabled) is not bool or type(interval) not in (int, float) or not math.isfinite(interval) or not 2 <= interval <= 5:
            raise ValueError("Camera diagnostics require a boolean and interval in 2..5 seconds")
        with self.condition:
            self._diagnostics_enabled = enabled
            self._diagnostics_interval = interval
            if enabled:
                self._diagnostics_suspended = None

    def _poll_controls(self, now):
        # This method is called serially after read(), never by the IPC/GUI
        # thread. Ordinary capture performs no periodic property queries.
        with self.condition:
            due = (self._diagnostics_enabled and self._diagnostics_suspended is None
                   and (self._last_control_poll is None
                        or now - self._last_control_poll >= self._diagnostics_interval))
            if due:
                self._last_control_poll = now
        if not due:
            return
        snapshot = _runtime_image_controls(self.capture)
        with self.condition:
            self._controls = snapshot
            # Do not repeatedly disturb preview on drivers with slow get(). A
            # permanently blocked get is stopped by the existing child timeout.
            if snapshot["query_latency_ms"] > 150:
                self._diagnostics_suspended = "slow_driver_property_query"

    def _stats(self):
        times = self._native_times
        span = times[-1] - times[0] if len(times) > 1 else 0.
        if self.captured_at - self._read_profile_at >= .5:
            self._read_profile = self._read_timings.report()
            self._read_profile_at = self.captured_at
        return {"device_frames": self.sequence, "captured_at": self.captured_at,
                "device_span": self.captured_at - self.first_at,
                "native_fps_window": (len(times)-1)/span if span > 0 else None,
                "native_fps_window_seconds": span,
                "native_capture_timings": self._read_profile,
                "runtime_image_controls": dict(self._controls) if self._controls else None,
                "runtime_diagnostics": {"enabled": self._diagnostics_enabled,
                    "interval_seconds": self._diagnostics_interval,
                    "suspended_reason": self._diagnostics_suspended}}

    def _run(self):
        failed_since = None
        failures = 0
        try:
            while not self.stop.is_set():
                detail = "empty_frame"
                try:
                    # OpenCV combines waiting for a device frame with decode.
                    with self._read_timings.measure("native_read_wait_and_decode"):
                        ok, frame = self.capture.read()
                except (cv2.error, OSError) as error:
                    ok, frame, detail = False, None, f"{type(error).__name__}: {error}"
                if not _valid_frame(ok, frame):
                    now = time.monotonic()
                    failures += 1
                    if failed_since is None:
                        failed_since = now
                        with self.condition:
                            self.events.append(_camera_event("read_failed", detail, transient=True))
                    if now - failed_since >= self.invalid_read_grace:
                        with self.condition:
                            self.events.append(_camera_event("read_failed", "invalid_read_grace_exhausted",
                                                             transient=False, failures=failures))
                        raise CameraError("не удалось получить кадр с камеры: временный обрыв не восстановился",
                                          code="disconnected")
                    self.stop.wait(.01)
                    continue
                with self.condition:
                    if failed_since is not None:
                        self.events.append(_camera_event("read_recovered", "fresh_frame_received",
                                                         failures=failures,
                                                         gap_seconds=time.monotonic() - failed_since))
                    failed_since, failures = None, 0
                    self.frame, self.captured_at = frame, time.monotonic()
                    self.sequence += 1
                    self._native_times.append(self.captured_at)
                    while len(self._native_times) > 2 and self.captured_at - self._native_times[0] > _NATIVE_FPS_WINDOW_SECONDS:
                        self._native_times.popleft()
                    self.condition.notify_all()
                self._poll_controls(self.captured_at)
        except Exception as error:
            with self.condition:
                self.error = str(error)
        finally:
            with self.condition:
                self.condition.notify_all()

    def latest(self, after):
        with self.condition:
            self.condition.wait_for(lambda: self.sequence > after or self.error is not None or self.stop.is_set())
            if self.error:
                raise CameraError(self.error)
            return self.frame, self._stats()

    def drain_events(self):
        with self.condition:
            events = list(self.events)
            self.events.clear()
            return events


class _StopCapture(Exception):
    """Leave the native worker through its normal teardown after a stop request."""


def _serve_frames(connection, reader, check_stop, errors):
    """Handle IPC while the thread that opened VideoCapture services the graph."""
    sent = 1
    try:
        while True:
            command = connection.recv()
            if command == "stop":
                return
            if isinstance(command, tuple) and len(command) == 3 and command[0] == "diagnostics":
                reader.enable_diagnostics(command[1], command[2])
                continue
            if command != "read":
                raise ValueError("Неизвестная команда процесса камеры")
            frame, stats = reader.latest(sent)
            check_stop()
            sent = stats["device_frames"]
            events = reader.drain_events()
            if events:
                connection.send(("camera_events", events))
            connection.send(("capture_stats", stats))
            connection.send(("frame", frame))
    except (_StopCapture, EOFError, BrokenPipeError):
        pass
    except Exception as error:
        errors.append(error)
    finally:
        reader.stop.set()


def _capture_worker(
    connection: Connection, index: int, backend_code: int,
    width: int | None, height: int | None, fps: int = 30, fourcc: str | None = None,
    first_frame_timeout: float = 3.,
    configuration_order: str | None = None, *, stop_event=None,
) -> None:
    """Точка входа spawn-процесса; все вызовы драйвера изолированы здесь."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    capture = None
    device_opened = False
    reader = None

    def check_stop():
        if stop_event is not None and stop_event.is_set():
            raise _StopCapture

    def stage(text):
        check_stop()
        connection.send(("stage", text))

    try:
        selected_order = _resolve_configuration_order(backend_code, configuration_order)
        opening_at = time.monotonic()
        stage("открытие устройства")
        connection.send(("camera_event", _camera_event("native_open_started", "VideoCapture", index=index,
                                                       thread_id=threading.get_native_id())))
        capture = cv2.VideoCapture(index, backend_code)
        opened_at = time.monotonic()
        device_opened = capture.isOpened()
        if not device_opened:
            connection.send(("error", "устройство не открылось"))
            return
        connection.send(("camera_event", _camera_event("camera_opened", "native_device_opened", index=index)))
        stage("настройка формата, разрешения и FPS")
        mode = configure_capture(capture, width, height, fps, fourcc,
                                 stage=stage,
                                 fps_first=selected_order == "fps-first")
        mode["configuration_order_requested"] = configuration_order or "backend-default"
        mode["configuration_order_selected"] = selected_order
        configured_at = time.monotonic()
        stage("получение первого кадра")
        first_deadline, first_failures = time.monotonic() + first_frame_timeout, 0
        while True:
            check_stop()
            detail = "empty_first_frame"
            try:
                success, frame = capture.read()
            except (cv2.error, OSError) as error:
                if _explicit_access_denial(error):
                    raise
                success, frame, detail = False, None, f"{type(error).__name__}: {error}"
            if _valid_frame(success, frame):
                first_frame_at = time.monotonic()
                if first_failures:
                    connection.send(("camera_event", _camera_event("read_recovered", "valid_first_frame",
                                                                     failures=first_failures)))
                break
            first_failures += 1
            if first_failures == 1:
                connection.send(("camera_event", _camera_event("read_failed", detail,
                                                                 first_frame=True, transient=True)))
            if time.monotonic() >= first_deadline:
                connection.send(("camera_event", _camera_event("read_failed", "first_frame_timeout",
                                                                 first_frame=True, transient=False)))
                raise CameraError("устройство открылось, но первый кадр не получен за отведённое время", code="timeout")
            time.sleep(.01)
        connection.send(("camera_event", _camera_event("first_frame_received", "valid_native_frame", index=index)))
        metadata_started_at = time.monotonic()
        mode["applied"] = applied_capture_mode(
            capture, frame, include_controls=False,
            stage=stage,
        )
        metadata_ready_at = time.monotonic()
        mode["timings"] = {"native_open_seconds": opened_at - opening_at,
                           "configuration_seconds": configured_at - opened_at,
                           "first_read_seconds": first_frame_at - configured_at,
                           "native_first_frame_seconds": first_frame_at - opening_at,
                           "first_frame_metadata_seconds": metadata_ready_at - metadata_started_at,
                           "native_mode_ready_seconds": metadata_ready_at - opening_at}
        connection.send(("mode", mode))
        check_stop()
        reader = _FreshFrames(capture, frame, stop_event)
        connection.send(("ready", frame))
        errors = []
        sender = threading.Thread(target=_serve_frames, args=(connection, reader, check_stop, errors),
                                  name="camera-ipc", daemon=True)
        sender.start()
        try:
            # DirectShow opens, reads, queries and releases its graph on the
            # same native thread. A slow pipe consumer still gets fresh frames.
            reader._run()
        finally:
            sender.join()
        if errors:
            raise errors[0]
    except (_StopCapture, EOFError, BrokenPipeError):
        pass
    except Exception as error:
        try:
            if reader is not None:
                events = reader.drain_events()
                if events:
                    connection.send(("camera_events", events))
            detail = f"{type(error).__name__}: {error}"
            if _explicit_access_denial(error):
                connection.send(("camera_error", {"code": "permission_denied", "detail": detail}))
            else:
                connection.send(("error", detail))
        except (OSError, EOFError):
            pass
    finally:
        # release() тоже может зависнуть: родитель ограничивает ожидание процесса.
        try:
            if capture is not None:
                if device_opened:
                    try:
                        connection.send(("camera_event", _camera_event("native_release_started", "VideoCapture.release", index=index)))
                    except (EOFError, OSError):
                        pass
                capture.release()
                if device_opened:
                    try:
                        connection.send(("camera_event", _camera_event("native_release_completed", "VideoCapture.release", index=index)))
                    except (EOFError, OSError):
                        pass
        finally:
            connection.close()


def _receive_messages(connection: Connection, messages: queue.Queue) -> None:
    """Принимать полные сообщения вне главного потока, включая большие кадры.

    Pipe.poll(timeout) перед recv() недостаточен: доступна может быть только
    часть сообщения. Queue.get(timeout) в родителе ограничивает и этот случай.
    """
    try:
        while True:
            messages.put(connection.recv())
    except (EOFError, OSError) as error:
        messages.put(("error", f"процесс камеры завершился: {type(error).__name__}"))


class _ProcessCapture:
    """Одна изолированная попытка backend, затем чтение по запросу."""

    def __init__(
        self, *, index: int, backend: str, width: int | None, height: int | None,
        open_timeout: float, read_timeout: float, fps: int = 30, fourcc: str | None = None,
        requester: str = "camera", reopen_reason: str = "initial_start",
        cancelled=lambda: False,
        configuration_order: str | None = None,
        on_access_wait=None,
    ) -> None:
        selected_order = _resolve_configuration_order(_BACKEND_CODES[backend], configuration_order)
        if cancelled():
            raise CameraError("Открытие камеры отменено до запуска процесса", code="cancelled")
        self._index, self._lease = index, None
        self._label = f"Камера {index} / {backend.upper()}"
        self._read_timeout = read_timeout
        self._is_dshow = sys.platform == "win32" and backend == "dshow"
        self.on_backend_closed = None
        self._cancelled = cancelled
        self._on_access_wait = on_access_wait if sys.platform == "win32" else None
        self._first_frame = None
        self._closed = False
        self._started = False
        self._receiver = None
        self.info = {"configuration_order_requested": configuration_order or "backend-default",
                     "configuration_order_selected": selected_order}
        self._messages: queue.Queue = queue.Queue()
        context = mp.get_context("spawn")
        self._stop_event = context.Event()
        self._connection, child_connection = context.Pipe()
        first_frame_timeout = max(read_timeout, _INTERACTIVE_ACCESS_WAIT) if self._on_access_wait else read_timeout
        worker_arguments = (child_connection, index, _BACKEND_CODES[backend], width, height, fps, fourcc, first_frame_timeout)
        if configuration_order is not None:
            worker_arguments += (configuration_order,)
        self._process = context.Process(
            target=_capture_worker,
            args=worker_arguments,
            kwargs={"stop_event": self._stop_event},
            name=f"camera-{index}-{backend}", daemon=True,
        )
        started_at = time.monotonic()
        LOGGER.info("%s: startup phase timeout %.1fs; first frame %.1fs; hard limit %.1fs",
                    self._label, open_timeout, read_timeout, 3 * open_timeout + read_timeout)
        LOGGER.info("Camera configuration order: backend=%s requested=%s selected=%s developer_override=%s",
                    backend, configuration_order or "backend-default", selected_order, configuration_order is not None)
        try:
            _reap_stopped_camera_processes()
            try:
                self._lease = CAMERA_MANAGER.acquire(index, requester, reopen_reason)
            except CameraOwnershipError as error:
                if error.pending_pid is not None:
                    blocked = _CameraShutdownError(str(error), code="shutdown_failed")
                    blocked.camera_index, blocked.pending_pid = error.pending_index, error.pending_pid
                    raise blocked from error
                raise CameraError(str(error)) from error
            # Discovery or a competing lifecycle request may have been
            # cancelled while preparing IPC/acquiring the lease. Never start
            # a new native process after Stop/Close has already been observed.
            if cancelled():
                raise CameraError("Открытие камеры отменено до запуска процесса", code="cancelled")
            self._process.start()
            self._started = True
            CAMERA_MANAGER.process_started(index, self._lease, self._process.pid)
            LOGGER.info("Camera child started: pid=%s index=%s backend=%s", self._process.pid, index, backend)
            child_connection.close()
            self._receiver = threading.Thread(
                target=_receive_messages, args=(self._connection, self._messages),
                name=f"{self._process.name}-receiver", daemon=True,
            )
            self._receiver.start()
            self._first_frame = self._wait_for_frame(
                "ready", started_at + open_timeout, open_timeout, "запуск процесса",
                startup_budget=_StartupBudget(started_at, open_timeout, read_timeout,
                                              interactive=self._on_access_wait is not None),
            )
            height_actual, width_actual = self._first_frame.shape[:2]
            LOGGER.info("%s: первый кадр %dx%d получен за %.2f с",
                        self._label, width_actual, height_actual, time.monotonic() - started_at)
            self.info.setdefault("timings", {})["open_to_first_frame_seconds"] = time.monotonic() - started_at
            self.info["index"] = index
            self.info["selected_backend"] = backend
            CAMERA_MANAGER.ready(index, self._lease, self.info)
        except BaseException:
            child_connection.close()
            self.release(reason="open_failed")
            raise

    def _wait_for_frame(
        self, expected: str, deadline: float, timeout: float, stage: str,
        *, startup_budget=None,
    ) -> np.ndarray:
        while True:
            if getattr(self, "_cancelled", lambda: False)():
                raise CameraError(f"{self._label}: открытие/чтение отменено", code="cancelled")
            if startup_budget is not None:
                deadline = min(startup_budget.deadline, startup_budget.hard_deadline)
                timeout = startup_budget.read_timeout if startup_budget.phase == 3 else startup_budget.open_timeout
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                if startup_budget is not None and startup_budget.wait_for_access(now):
                    LOGGER.info("Camera startup delayed: %s stage=%s; keeping the same open attempt for %.1fs",
                                self._label, stage, startup_budget.deadline - now)
                    self._on_access_wait()
                    continue
                waited_here = (startup_budget is not None and startup_budget.wait_phase is not None
                               and startup_budget.wait_phase == startup_budget.phase)
                code = "startup_access_timeout" if waited_here else "timeout"
                timeout_description = "таймаут ожидания доступа" if waited_here else f"таймаут {timeout:g} с"
                raise CameraError(f"{self._label}: {timeout_description}; этап: {stage}", code=code, stage=stage)
            try:
                kind, payload = self._messages.get(timeout=min(remaining, .1))
            except queue.Empty:
                continue  # Poll cancellation without extending either deadline.
            if kind == "stage":
                stage = payload
                self.info["last_stage"] = payload
                LOGGER.info("%s: %s", self._label, stage)
                if startup_budget is not None:
                    startup_budget.advance(payload, time.monotonic())
            elif kind in {"camera_event", "camera_events"}:
                events = payload if kind == "camera_events" else [payload]
                for event in events:
                    self._record_native_event(event)
            elif kind == "warning":
                LOGGER.warning("%s: %s", self._label, payload)
            elif kind == "mode":
                self.info.update(payload)
                LOGGER.info("%s: negotiated mode %s", self._label, payload)
            elif kind == "capture_stats":
                self.info.update(payload)
            elif kind == "error":
                code = "busy_or_unavailable" if expected == "ready" else "disconnected"
                if startup_budget is not None and startup_budget.wait_phase == startup_budget.phase:
                    code = "startup_access_unconfirmed"
                raise CameraError(f"{self._label}: {payload}", code=code, stage=stage)
            elif kind == "camera_error" and isinstance(payload, dict) and payload.get("code") == "permission_denied":
                raise CameraError(f"{self._label}: {payload.get('detail', '')}",
                                  code="permission_denied", stage=stage)
            elif kind == expected and _valid_frame(True, payload):
                return payload
            else:
                raise CameraError(f"{self._label}: некорректный ответ процесса камеры")

    def _record_native_event(self, event):
        if isinstance(event, dict):
            if event.get("event") == "native_open_started":
                self._native_thread_id = event.get("thread_id")
            self.info["last_capture_event"] = dict(event)
            LOGGER.info("Camera lifecycle: %s %s", self._label, event)
            if getattr(self, "_lease", None) is not None:
                CAMERA_MANAGER.record_native_event(self._index, self._lease, event.get("event"))

    def _drain_release_events(self):
        # The IPC receiver can have queued native lifecycle evidence after
        # the last frame, including a real release instead of a forced exit.
        messages = getattr(self, "_messages", None)
        if messages is None:
            return
        while True:
            try:
                kind, payload = messages.get_nowait()
            except queue.Empty:
                return
            if kind == "camera_event":
                self._record_native_event(payload)

    def enable_diagnostics(self, enabled=True, interval=_CONTROL_POLL_INTERVAL):
        if type(enabled) is not bool or type(interval) not in (int, float) or not math.isfinite(interval) or not 2 <= interval <= 5:
            raise ValueError("Camera diagnostics require a boolean and interval in 2..5 seconds")
        if self._closed:
            raise CameraError("Камера уже закрыта")
        try:
            self._connection.send(("diagnostics", enabled, interval))
        except (OSError, EOFError) as error:
            raise CameraError("Не удалось включить диагностику камеры", code="disconnected") from error
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        if self._closed:
            raise CameraError("Камера уже закрыта")
        if self._first_frame is not None:
            frame, self._first_frame = self._first_frame, None
            return True, frame
        try:
            self._connection.send("read")
            frame = self._wait_for_frame(
                "frame", time.monotonic() + self._read_timeout,
                self._read_timeout, "получение очередного кадра",
            )
            return True, frame
        except (OSError, EOFError) as error:
            LOGGER.warning("Camera lifecycle: read_failed backend=%s reason=IPC_lost", self._label)
            self.release(reason="read_failed")
            raise CameraError(f"{self._label}: связь с процессом камеры потеряна") from error
        except CameraError as error:
            if error.code == "cancelled":
                LOGGER.info("Camera lifecycle: capture_wait_cancelled backend=%s reason=stop_requested", self._label)
                self.release(reason="stop_requested")
            else:
                LOGGER.warning("Camera lifecycle: read_failed backend=%s reason=%s", self._label, error.code)
                self.release(reason="read_failed")
            raise
        except BaseException:
            LOGGER.warning("Camera lifecycle: read_failed backend=%s reason=read_error_or_timeout", self._label)
            self.release(reason="read_failed")
            raise

    def release(self, reason="capture_stopped") -> None:
        if self._closed:
            return
        self._closed = True
        self._first_frame = None
        exit_code = elapsed_ms = None
        forced = False
        if self._started:
            started = time.monotonic()
            self._stop_event.set()
            try:
                self._connection.send("stop")
            except (OSError, EOFError):
                pass
            # The child closes its pipe after joining its native reader and
            # releasing VideoCapture. Python/OpenCV may still be unloading.
            # Give those two operations separate, bounded deadlines.
            phase = "native_capture"
            # A one-FPS exposure can already consume a full second inside
            # read(). Give the outstanding driver call its measured cadence,
            # then budget the graph release separately once the child enters it.
            first_read = self.info.get("timings", {}).get("first_read_seconds", 0.)
            native_wait = max(_NATIVE_STOP_WAIT, min(self._read_timeout, 2 * first_read)
                              if first_read else 0.)
            dshow = getattr(self, "_is_dshow", False)
            # Read timeout is configurable; it must not make emergency Stop
            # arbitrarily long. Only DirectShow uses the bounded escalation.
            if dshow:
                native_wait = min(native_wait, 2.)
            if self._receiver is None:
                self._process.join(timeout=native_wait)
            else:
                self._receiver.join(timeout=native_wait)
                self._drain_release_events()
                event = self.info.get("last_capture_event", {}).get("event")
                if event == "native_release_started" and self._receiver.is_alive():
                    phase = "native_release"
                    self._receiver.join(timeout=1. if dshow else max(native_wait, self._read_timeout))
                    self._drain_release_events()
                release_ack = self.info.get("last_capture_event", {}).get("event") == "native_release_completed"
                if not self._receiver.is_alive() or release_ack:
                    phase = "process_exit"
                    self._process.join(timeout=_PROCESS_EXIT_WAIT)
            tid = getattr(self, "_native_thread_id", None)
            if dshow and tid and not _process_exited(self._process):
                if _cancel_dshow_io(self._process.pid, tid):
                    self.info["io_cancel_requested"] = True
                    self._process.join(timeout=.4)
            if not _process_exited(self._process):
                LOGGER.warning("%s: процесс не ответил на остановку, завершаю принудительно; phase=%s",
                               self._label, phase)
                forced = True
                self._process.terminate()
                self._process.join(timeout=_SHUTDOWN_WAIT)
            if not _process_exited(self._process):
                self._process.kill()
                self._process.join(timeout=_SHUTDOWN_WAIT)
            if not _process_exited(self._process):
                pid = self._process.pid
                if getattr(self, "on_backend_closed", None):
                    self.on_backend_closed(False)
                CAMERA_MANAGER.release(self._index, self._lease, stopped=False, reason="OS_shutdown_failed",
                                       pending_pid=pid, forced=forced, elapsed_ms=(time.monotonic()-started)*1000,
                                       io_cancel_requested=self.info.get("io_cancel_requested", False))
                # IPC and its receiver also need bounded cleanup on this path.
                # Do not close the still-unsignalled Process object or release
                # its device lease. Only its atexit join must be avoided.
                self._connection.close()
                if self._receiver is not None:
                    self._receiver.join(timeout=.1)
                self._drain_release_events()
                _exclude_pending_driver_from_exit_join(
                    self._process, termination_requested=True,
                    lease=(CAMERA_MANAGER, self._index, self._lease),
                )
                stage = phase if phase != "native_capture" else self.info.get("last_stage", phase)
                error = _CameraShutdownError(f"{self._label}: ОС не завершила процесс камеры; pid={pid}; этап={stage}",
                                             code="shutdown_failed", stage=stage)
                error.camera_index = self._index
                error.pending_pid = pid
                raise error
            self._process.join(timeout=0)
            elapsed_ms = (time.monotonic() - started) * 1000
            exit_code = self._process.exitcode
            LOGGER.info("Camera process stopped: pid=%s elapsed_ms=%.1f forced=%s exitcode=%s",
                        self._process.pid, elapsed_ms, forced, exit_code)
        if self._receiver is not None:
            self._receiver.join(timeout=0.1)
        self._connection.close()
        self._drain_release_events()
        self._process.close()
        if getattr(self, "on_backend_closed", None):
            released = self.info.get("last_capture_event", {}).get("event") == "native_release_completed"
            if forced or self.info.get("io_cancel_requested") or not released or exit_code != 0:
                self.on_backend_closed(False)
            elif self.info.get("device_frames", 0) >= 2 and reason != "read_failed":
                self.on_backend_closed(True)
        if self._lease is not None:
            CAMERA_MANAGER.release(self._index, self._lease, reason=reason, exit_code=exit_code,
                                   forced=forced, elapsed_ms=elapsed_ms,
                                   io_cancel_requested=self.info.get("io_cancel_requested", False))
            LOGGER.info("Camera lifecycle: camera_released backend=%s reason=%s", self._label, reason)


class Camera:
    """Кадры с fallback и таймаутами. capture — подмена для unit-тестов.

    Для реального устройства используйте index: этот путь изолирует нативные
    вызовы в процессе. Вызовы переданного тестового capture синхронны.
    """

    def __init__(
        self, index: int = 0, width: int | None = None, height: int | None = None,
        capture: Any | None = None, *, backend: str = "auto",
        open_timeout: float = 5.0, read_timeout: float = 3.0,
        fps: int = 30, fourcc: str | None = None, auto_mode: bool = False,
        cancelled=lambda: False,
        requester: str = "camera", reopen_reason: str = "initial_start",
        device_id: str = "",
        configuration_order: str | None = None,
        on_access_wait=None,
    ) -> None:
        if index < 0:
            raise ValueError("Индекс камеры должен быть неотрицательным")
        if width is not None and width <= 0:
            raise ValueError("Ширина кадра должна быть положительной")
        if height is not None and height <= 0:
            raise ValueError("Высота кадра должна быть положительной")
        _check_timeout(open_timeout, "Таймаут открытия")
        _check_timeout(read_timeout, "Таймаут чтения")
        if type(fps) is bool or fps not in (0, 15, 30):
            raise ValueError("FPS камеры должен быть 0 (авто), 15 или 30")
        if fourcc is not None and (len(fourcc) != 4 or not fourcc.isascii()):
            raise ValueError("FourCC должен содержать четыре ASCII-символа")
        if configuration_order is not None:
            # Never let an experiment affect saved profiles, backend fallback,
            # another platform, or a synchronous test capture that ignores it.
            _resolve_configuration_order(_BACKEND_CODES.get(backend), configuration_order)
            if backend != "dshow" or auto_mode or capture is not None:
                raise ValueError("Explicit configuration_order requires backend='dshow', auto_mode=False and a native capture")
        backends = get_camera_backends(backend)
        self.index = index
        self.backend = backend
        self._capture = capture
        self._last_info = {}
        self.mode_trials = []
        if cancelled():
            raise CameraError("Открытие камеры отменено", code="cancelled")
        if capture is not None:
            try:
                if not capture.isOpened():
                    raise CameraError(f"Не удалось открыть камеру с индексом {index}")
                if width is not None:
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                if height is not None:
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            except BaseException:
                self.release()
                raise
            return

        if auto_mode:
            from .camera_modes import open_camera_mode
            selected = open_camera_mode(index=index, width=width or 640, height=height or 480,
                backend=backend, fps=fps, open_timeout=open_timeout, read_timeout=read_timeout,
                fourcc=fourcc, cancelled=cancelled, requester=requester, reopen_reason=reopen_reason,
                device_id=device_id, on_access_wait=on_access_wait)
            self._capture, self.backend, self.mode_trials = selected
            self.index = getattr(self._capture, "info", {}).get("index", index)
            return

        failures = []
        for candidate in backends:
            if cancelled():
                raise CameraError("Открытие камеры отменено", code="cancelled")
            try:
                override = ({"configuration_order": configuration_order}
                            if configuration_order is not None else {})
                self._capture = _ProcessCapture(
                    index=index, backend=candidate, width=width, height=height,
                    open_timeout=open_timeout, read_timeout=read_timeout,
                    fps=fps, fourcc=fourcc or ("MJPG" if sys.platform == "win32" and candidate == "dshow"
                                              and (width or 640) > 640 else None),
                    requester=requester, reopen_reason=reopen_reason if not failures else "backend_failed",
                    cancelled=cancelled,
                    **override,
                )
            except _CameraShutdownError:
                raise
            except (CameraError, OSError) as error:
                if getattr(error, "code", None) in _MANUAL_STARTUP_RETRY | {"cancelled"}:
                    raise
                if isinstance(error.__cause__, CameraOwnershipError):
                    raise  # A competing owner must stop; changing backend cannot fix this.
                failures.append(str(error))
                LOGGER.warning("Камера %d / %s: попытка не удалась: %s",
                               index, candidate.upper(), error)
                continue
            self.backend = candidate
            LOGGER.info("Камера %d: выбран backend %s", index, candidate.upper())
            return
        raise CameraError(
            f"Не удалось открыть камеру с индексом {index}. "
            + " | ".join(failures)
            + ". Закройте Windows «Камера» и другие приложения с камерой; "
            "запустите --diagnose-cameras."
        )

    @property
    def info(self):
        info = getattr(self._capture, "info", self._last_info)
        return (dict(info) if isinstance(info, dict) else {}) | {"lifecycle": CAMERA_MANAGER.snapshot(self.index)}

    def enable_diagnostics(self, enabled=True, interval=_CONTROL_POLL_INTERVAL):
        # Only explicit implementations, not arbitrary mock/native capture
        # attributes. Never query a passed synchronous capture from here.
        method = getattr(type(self._capture), "enable_diagnostics", None)
        return bool(method(self._capture, enabled, interval)) if callable(method) else False

    def read(self) -> np.ndarray:
        if self._capture is None:
            raise CameraError("Камера уже закрыта")
        try:
            success, frame = self._capture.read()
        except cv2.error as error:
            raise CameraError("Не удалось получить кадр с камеры") from error
        if not _valid_frame(success, frame):
            raise CameraError("Не удалось получить кадр с камеры")
        return frame

    def release(self) -> None:
        if self._capture is not None:
            capture, self._capture = self._capture, None
            info = getattr(capture, "info", {})
            self._last_info = dict(info) if isinstance(info, dict) else {}
            capture.release()

    def __enter__(self) -> Camera:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
