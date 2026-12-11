"""Independent camera reader and serialized CV worker with latest-frame mailboxes."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import logging
import math
import threading
import time
from uuid import uuid4

import cv2
from PySide6.QtCore import QThread, Signal

from .camera import CAMERA_ACCESS_WAIT_STATUS, _MANUAL_STARTUP_RETRY, Camera, CameraError, _CameraShutdownError
from .camera_lifecycle import CAMERA_MANAGER, CameraOwnershipError
from .camera_devices import invalidate_camera_devices
from .performance import AdaptivePolicy, Timings, ResourceSampler
from .detection import DetectorError
from .identity import IdentityError
from .notifications import NotificationObservation
from .pipeline import MonitoringPipeline, make_identity, render_overlay
from .paths import resolve_model_path
from .yolo_runtime import ModelStartupCancelled
from . import startup

LOGGER = logging.getLogger(__name__)
MAX_ANALYSIS_FRAME_AGE_SECONDS = 1.5

# This is a short, bounded quality selection, not a video/frame queue.  The
# camera reader remains the only producer and keeps publishing its latest image.
ENROLLMENT_BURST_FRAMES = 3
ENROLLMENT_BURST_SECONDS = .45
ENROLLMENT_BURST_SPACING_SECONDS = .06
ENROLLMENT_MAX_FRAME_AGE_SECONDS = .5


class VisionWorker(QThread):
    result_ready = Signal(object)
    metrics_ready = Signal(object)
    status = Signal(str)
    error = Signal(str)
    fatal_error = Signal(str)
    event_ready = Signal(object)
    sample_ready = Signal(object)
    enrollment_ready = Signal()
    profile_saved = Signal()

    def __init__(self, settings: dict, mode: str = "monitor", parent=None,
                 *, camera_factory=Camera, pipeline_factory=MonitoringPipeline,
                 identity_factory=make_identity, pipeline_options=None):
        super().__init__(parent)
        if mode not in {"monitor", "preview", "enroll"}:
            raise ValueError("Неизвестный режим камеры")
        self.settings, self.mode = dict(settings), mode
        self._camera_factory, self._pipeline_factory = camera_factory, pipeline_factory
        self._identity_factory = identity_factory
        self._pipeline_options = dict(pipeline_options or {})
        self._model_runtime = None
        self._model_process = {}
        self._runtime_key = None
        self.keep_warm_on_stop = False
        self._stop = threading.Event()
        self._retry_requested = threading.Event()
        self._condition = threading.Condition()
        self._frame = None
        self._sequence = self._displayed_sequence = 0
        self._captured_at = 0.0
        self._overlay = None
        self._notification_session = uuid4().hex
        self._notification_observation = None
        self._sample_requested = False
        self._sample_in_progress = False
        self._sample_requested_at = 0.0
        self._camera_info = {}
        self._sample_latency = {}
        self._sample_burst_info = {}
        self._sample_timings = Timings()
        self._delivery_timings = Timings()
        self._resources = ResourceSampler()
        self._save_request = None
        self._capture_times = deque(maxlen=120)
        self._inference_times = deque(maxlen=120)
        self._captured = self._processed = 0
        self._first_capture = self._last_capture = None
        self._first_processed = self._last_processed = None
        self._fatal_message = None
        self._generation = 0
        self._stage_metrics = {}
        self._model_states = {}
        self._model_startup = {}
        self._torch_cpu_threads = None
        self._camera_available = False
        self._camera_connection_state = "closed"
        self._policy = AdaptivePolicy(self.settings.get("inference_stride", 3), self.settings.get("inference_max_fps", 10.))
        self._effective_stride = self._policy.stride
        self.model_cache = {}
        self.camera_session = None
        self._retain_camera = False
        self._startup_at = time.monotonic()
        self._startup_scope = "worker_construction"
        self._startup_timings = {}
        self._selected_camera_index = self.settings["camera_index"]
        self._selected_camera_device = {}
        self._last_camera_error = None
        self._stop_reason = None
        self._terminal_reason = None
        self._worker_exit_at = None

    def set_startup_origin(self, requested_at):
        """Set the explicit GUI action origin before starting this QThread."""
        now = time.monotonic()
        if (self.isRunning() or type(requested_at) not in (int, float)
                or not math.isfinite(requested_at) or not 0 <= requested_at <= now):
            raise ValueError("Startup origin must be a prior GUI action, before the worker starts")
        with self._condition:
            self._startup_at = requested_at
            self._startup_scope = "explicit_gui_action_including_permission_and_handoff_wait"
            self._startup_timings = {"user_action_seconds": 0., "worker_constructed_seconds": now-requested_at}

    def request_stop(self, reason="external_request"):
        with self._condition:
            if not self._stop.is_set():
                self._stop_reason = reason
                LOGGER.info("Camera lifecycle: stop_requested mode=%s reason=%s", self.mode, reason)
            self._stop.set()
            self._retry_requested.set()
            self._condition.notify_all()
        runtime = self._model_runtime
        if reason == "app_exit" and runtime is not None:
            runtime.cancel()
        if self.camera_session is not None and not self._retain_camera:
            self.camera_session.request_close(reason=reason)

    def retain_camera_for_handoff(self):
        """Explicit mode transfer only; a normal Stop always releases capture."""
        with self._condition:
            if self.camera_session is None or not self._camera_available or self._fatal_message:
                return False
            self._retain_camera = self.camera_session.retain_for_handoff()
            return self._retain_camera

    def request_camera_retry(self):
        """Wake the existing capture owner; never create another reader/model."""
        LOGGER.info("Camera lifecycle: camera_reconnect_requested index=%s reason=manual_retry",
                    self._selected_camera_index)
        self._retry_requested.set()

    def protection_health(self):
        """Current health, independent of already queued GUI signals.

        Reading this small snapshot never waits for camera I/O or inference.
        A capture disconnect can invalidate an action before its Qt error signal
        arrives; this method closes that queue ordering race.
        """
        with self._condition:
            return {"camera_ready": self.mode == "monitor" and self._camera_available
                    and not self._stop.is_set() and not self._fatal_message,
                    "camera_generation": self._generation, "frame_at": self._captured_at}

    def _analysis_frame_current(self, generation, captured_at):
        with self._condition:
            age = time.monotonic() - captured_at
            return (not self._stop.is_set() and self._camera_available
                    and generation == self._generation
                    and 0 <= age <= MAX_ANALYSIS_FRAME_AGE_SECONDS)

    def notification_current(self, observation):
        """Reject queued toasts when a newer decision or camera invalidated them."""
        with self._condition:
            latest = self._notification_observation
            return (latest is not None and latest.key == observation.key
                    and self._analysis_frame_current(latest.generation, latest.captured_at))

    def _startup_stage(self, name):
        with self._condition:
            if name in self._startup_timings:
                return
            self._startup_timings[name] = time.monotonic() - self._startup_at
        startup.mark("vision_" + name)

    def _record_initial_analysis(self, result):
        """Keep provisional analysis distinct from a settled security result.

        The old first_security_decision metric remains for report compatibility;
        it includes UNKNOWN initialization and never proves owner recognition.
        """
        self._startup_stage("first_analysis_result_seconds")
        if any(getattr(item, "identity_checks", 0) > 0 and getattr(item, "checked_at", None) is not None
               for item in result.identities):
            self._startup_stage("first_identity_check_seconds")
        if any(track.visible and track.state == "confirmed" for track in result.tracks):
            self._startup_stage("first_confirmed_person_seconds")
        if any(getattr(item, "owner_basis", None) == "OWNER_FACE_CONFIRMED"
               and item.status == "owner" for item in result.identities):
            self._startup_stage("first_owner_face_confirmation_seconds")
        evidence = result.status.get("protection_observation", {})
        if evidence.get("confirmed") is True and result.status.get("state") in {
                "SAFE", "WARNING", "ALERT", "NO_PERSON"}:
            self._startup_stage("first_settled_security_decision_seconds")

    def request_sample(self):
        with self._condition:
            if self.mode != "enroll" or self._stop.is_set():
                return
            if not self._sample_requested and not self._sample_in_progress:
                self._sample_requested = True
                self._sample_requested_at = time.perf_counter()
            self._condition.notify_all()

    def request_save(self, samples, profile=None):
        with self._condition:
            if self._save_request is None:
                self._save_request = ([sample.copy() for sample in samples], profile)
            self._condition.notify_all()

    def take_frame(self):
        with self._condition:
            if self._sequence == self._displayed_sequence or self._frame is None:
                return None
            frame = self._frame
            self._displayed_sequence = self._sequence
            overlay = self._overlay
            captured_at = self._captured_at
        self._delivery_timings.record("capture_to_preview_pickup", max(0., time.monotonic()-captured_at))
        # Drawing is lightweight; never wait for inference or reuse its old image.
        if overlay and time.monotonic() - overlay[0] <= self.settings["lost_timeout"]:
            return render_overlay(frame, overlay[1], overlay[2], self.settings["debug_detections"])
        return frame

    @staticmethod
    def _rate(times, now):
        return (len(times) - 1) / max(now - times[0], .001) if len(times) > 1 else 0.0

    def metrics(self):
        now = time.monotonic()
        resources = self._resources.sample()
        if self.mode == "monitor" and self.settings["detector"] == "yolo" and self._pipeline_factory is MonitoringPipeline:
            resources["scope"] = "main process only; camera and YOLO processes excluded"
        with self._condition:
            camera_span = (self._last_capture or now) - (self._first_capture or now)
            inference_span = (self._last_processed or now) - (self._first_processed or now)
            delivery_fps = self._rate(self._capture_times, now) if self._camera_available else 0.0
            native_fps = self._camera_info.get("native_fps_window")
            return {
                "camera_fps": (native_fps if type(native_fps) in (int, float) and math.isfinite(native_fps)
                               and native_fps >= 0 else delivery_fps) if self._camera_available else 0.0,
                "camera_delivery_fps": delivery_fps,
                "inference_fps": self._rate(self._inference_times, now),
                "average_camera_fps": (self._captured - 1) / camera_span if camera_span > 0 else 0.0,
                "native_camera_fps": ((self._camera_info.get("device_frames", 1)-1) /
                                      self._camera_info["device_span"]
                                      if self._camera_info.get("device_span", 0) > 0 else None),
                "native_camera_fps_window": self._camera_info.get("native_fps_window"),
                "native_camera_fps_window_seconds": self._camera_info.get("native_fps_window_seconds"),
                "native_capture_timings": self._camera_info.get("native_capture_timings", {}),
                "camera_image_controls": self._camera_info.get("runtime_image_controls"),
                "camera_runtime_diagnostics": self._camera_info.get("runtime_diagnostics"),
                "average_inference_fps": (self._processed - 1) / inference_span if inference_span > 0 else 0.0,
                "captured_frames": self._captured, "processed_frames": self._processed,
                "capture_seconds": max(0.0, camera_span), "mode": self.mode,
                "camera_available": self._camera_available, "timings": dict(self._stage_metrics),
                "camera_connection_state": self._camera_connection_state,
                "camera_generation": self._generation,
                "configured_cpu_threads": self.settings.get("cpu_threads", 2),
                "actual_torch_cpu_threads": self._torch_cpu_threads,
                "camera_mode": dict(self._camera_info),
                "selected_camera_index": self._selected_camera_index,
                "selected_camera_device": dict(self._selected_camera_device),
                "last_camera_error": self._last_camera_error,
                "stop_reason": self._stop_reason, "terminal_reason": self._terminal_reason,
                "last_worker_error": self._fatal_message, "worker_exit_at": self._worker_exit_at,
                "startup_timings": dict(self._startup_timings),
                "startup_timing_scope": self._startup_scope,
                "model_startup": dict(self._model_startup),
                "model_process": dict(self._model_process) or None,
                "sample_latency_ms": dict(self._sample_latency),
                "sample_burst": dict(self._sample_burst_info),
                "enrollment_timings": self._sample_timings.report(),
                "model_states": dict(self._model_states),
                "adaptive_level": self._policy.level, "inference_stride": self._effective_stride,
                "configured_inference_stride": self._policy.base_stride,
                "delivery_timings": self._delivery_timings.report(),
                "process_resources": resources,
            }

    def _fatal(self, message, *, reason="fatal_error"):
        with self._condition:
            if self._fatal_message is not None:
                return
            self._fatal_message = message
            self._terminal_reason = reason
            self._retain_camera = False
        self.request_stop(reason=reason)
        self.fatal_error.emit(message)

    def _camera_access_wait(self):
        if self._stop.is_set():
            return
        with self._condition:
            self._camera_connection_state = "waiting_access"
        self._startup_stage("camera_access_wait_seconds")
        self.metrics_ready.emit(self.metrics())
        self.status.emit(CAMERA_ACCESS_WAIT_STATUS)

    def _capture_loop(self):
        failures = 0
        reason = "initial_start"
        try:
            while not self._stop.is_set():
                try:
                    with self._condition:
                        self._camera_connection_state = "opening"
                    self.metrics_ready.emit(self.metrics())
                    self.status.emit("Подготовка камеры…")
                    self._startup_stage("camera_open_requested_seconds")
                    values = dict(
                        index=self.settings["camera_index"], width=self.settings["width"], height=self.settings["height"],
                        backend=self.settings["camera_backend"], open_timeout=self.settings["open_timeout"],
                        read_timeout=self.settings["read_timeout"],
                        fps=self.settings.get("camera_fps", 0),
                        # All GUI FPS choices reuse the last working mode.
                        # This no longer benchmarks during an ordinary start.
                        auto_mode=True,
                        cancelled=self._stop.is_set,
                        requester=f"vision_{self.mode}",
                        reopen_reason=reason,
                        device_id=self.settings.get("camera_device_id", ""),
                    )
                    if (self._camera_factory is Camera and self._startup_scope != "worker_construction"
                            and reason in {"initial_start", "manual_retry"}):
                        values["on_access_wait"] = self._camera_access_wait
                    context = (self.camera_session.camera(factory=self._camera_factory, **values)
                               if self.camera_session is not None else self._camera_factory(**values))
                    with context as camera:
                        diagnostics = getattr(type(camera), "enable_diagnostics", None)
                        if callable(diagnostics):
                            diagnostics(camera, self.settings.get("debug_detections") is True)
                        self._startup_stage("camera_ready_seconds")
                        self.status.emit("Камера используется")
                        last_metrics = 0.0
                        healthy_frames = 0
                        while not self._stop.is_set():
                            with self._delivery_timings.measure("camera_read_wait_ipc"):
                                frame = camera.read()
                            if self._stop.is_set():
                                break
                            now = time.monotonic()
                            info = getattr(camera, "info", {})
                            info = dict(info) if isinstance(info, dict) else {}
                            with self._condition:
                                self._camera_available = True
                                self._camera_connection_state = "streaming"
                                self._frame, self._captured_at = frame, info.get("captured_at", now)
                                self._sequence += 1
                                self._captured += 1
                                self._first_capture = self._first_capture or now
                                self._last_capture = now
                                self._capture_times.append(now)
                                self._camera_info = info
                                self._selected_camera_index = info.get("index", self.settings["camera_index"])
                                self._selected_camera_device = info.get("selected_device", {})
                                self._condition.notify_all()
                            CAMERA_MANAGER.activate(self._selected_camera_index, f"vision_{self.mode}")
                            self._startup_stage("first_preview_frame_seconds")
                            healthy_frames += 1
                            if healthy_frames >= 30:
                                failures = 0
                            if now - last_metrics >= .5:
                                self.metrics_ready.emit(self.metrics())
                                last_metrics = now
                except _CameraShutdownError:
                    raise  # Never reopen while an old driver process might be alive.
                except (CameraError, OSError) as error:
                    if isinstance(error.__cause__, CameraOwnershipError):
                        raise  # Never turn a mode handoff race into reopen attempts.
                    if self._stop.is_set():
                        LOGGER.info("Camera lifecycle: capture_wait_cancelled reason=%s", self._stop_reason)
                        break
                    LOGGER.exception("Camera disconnected or unavailable")
                    failures += 1
                    code = getattr(error, "code", "backend_failure")
                    wait_for_retry = (failures >= self.settings.get("camera_retry_attempts", 3)
                                      or getattr(error, "attempts_exhausted", False)
                                      or code in _MANUAL_STARTUP_RETRY)
                    with self._condition:
                        self._frame = self._overlay = None
                        self._camera_available = False
                        self._camera_connection_state = "retry_required" if wait_for_retry else "reconnecting"
                        self._generation += 1
                        self._last_camera_error = {"code": code,
                                                   "message": getattr(error, "user_message", "Камера недоступна"),
                                                   "detail": str(error), "stage": getattr(error, "stage", None)}
                        self._camera_info["lifecycle"] = CAMERA_MANAGER.snapshot(self._selected_camera_index)
                    self.metrics_ready.emit(self.metrics())
                    if self._stop.is_set():
                        break
                    # USB removal/reconnection can reorder backend indices
                    # inside the metadata cache's normal 60-second lifetime.
                    # Only invalidate here; retry requests never enumerate or
                    # open a camera from the GUI thread.
                    invalidate_camera_devices()
                    LOGGER.info("Camera lifecycle: camera_reconnect_requested index=%s reason=%s failure=%s",
                                self._selected_camera_index, getattr(error, "code", "unavailable"), failures)
                    CAMERA_MANAGER.reconnecting(self._selected_camera_index, getattr(error, "code", "unavailable"))
                    if wait_for_retry:
                        self.error.emit(getattr(error, "user_message", "Проверьте подключение камеры и разрешения Windows."))
                        # Automatic attempts are bounded. Manual retry reuses
                        # models and this reader, and Stop always wakes it.
                        self._retry_requested.wait()
                        self._retry_requested.clear()
                        failures = 0
                        reason = "manual_retry"
                        continue
                    self.status.emit("Камера недоступна. Повторное подключение…")
                    delay = min(8.0, self.settings.get("camera_retry_delay", 1.0) * 2 ** (failures - 1))
                    self._retry_requested.wait(delay)
                    self._retry_requested.clear()
                    reason = "capture_disconnected"
        except _CameraShutdownError as error:
            LOGGER.exception("Camera driver shutdown remains pending; capture is blocked until hardware recovery")
            with self._condition:
                self._selected_camera_index = getattr(error, "camera_index", self._selected_camera_index)
                self._last_camera_error = {"code": "shutdown_failed", "message": error.user_message,
                                           "detail": str(error), "stage": error.stage,
                                           "pending_pid": getattr(error, "pending_pid", None)}
            self._fatal(f"{error.user_message} ({error})", reason="shutdown_failed")
        except Exception as error:
            LOGGER.exception("Camera reader stopped")
            if not self._stop.is_set():
                self._fatal("Камера недоступна. Проверьте подключение, закройте другие приложения с камерой и повторите запуск.")
        finally:
            with self._condition:
                self._camera_available = False
                self._camera_connection_state = ("shutdown_failed" if self._last_camera_error
                    and self._last_camera_error["code"] == "shutdown_failed" else "closed")
                self._frame = self._overlay = None
                session_pid = (self._camera_info.get("lifecycle", {}).get("capture_process") or {}).get("pid")
                CAMERA_MANAGER.closed(self._selected_camera_index)
                self._camera_info["lifecycle"] = CAMERA_MANAGER.snapshot(self._selected_camera_index)
            process = self._camera_info["lifecycle"].get("capture_process") or {}
            if session_pid and process.get("pid") == session_pid and (process.get("forced") or process.get("io_cancel_requested")):
                self._fatal(f"Камера остановлена аварийно (PID {process['pid']}).", reason="shutdown_failed")
            if not self._stop.is_set():
                self._fatal("Поток камеры неожиданно остановился. Откройте диагностику и повторите подключение.",
                            reason="unexpected_exit")
            self.status.emit(self._fatal_message or "Камера выключена")

    def _processed_frame(self):
        now = time.monotonic()
        with self._condition:
            self._processed += 1
            self._first_processed = self._first_processed or now
            self._last_processed = now
            self._inference_times.append(now)

    def _enrollment_burst(self, identity, frame, sequence, captured_at, generation, requested_at):
        """Check a few fresh mailbox frames on the CV worker, never the GUI.

        New identity backends return an embedding plus an accepted-face quality
        rank.  The compatibility path accepts the first valid sample, as before.
        Only one chosen embedding is emitted; rejected frames are never saved.
        """
        started = time.perf_counter()
        deadline = started + ENROLLMENT_BURST_SECONDS
        latency = {"frame_pickup": (started - requested_at) * 1000,
                   "frame_age": max(0., time.monotonic() - captured_at) * 1000}
        ranked = callable(getattr(type(identity), "enrollment_candidate", None))
        best, best_score = None, float("-inf")
        attempted = accepted = 0
        last_error = "Лицо не найдено. Посмотрите в камеру и повторите снимок."
        wait_seconds = 0.
        try:
            while attempted < ENROLLMENT_BURST_FRAMES and not self._stop.is_set():
                with self._condition:
                    if generation != self._generation or not self._camera_available:
                        raise IdentityError("Камера отключилась во время снимка. Повторите снимок после подключения.")
                if time.monotonic() - captured_at > ENROLLMENT_MAX_FRAME_AGE_SECONDS:
                    last_error = "Нет свежего кадра камеры. Дождитесь видеопотока и повторите снимок."
                else:
                    timings = getattr(identity, "timings", None)
                    before = timings.checkpoint() if isinstance(timings, Timings) else {}
                    attempted += 1
                    try:
                        if ranked:
                            embedding, score = identity.enrollment_candidate(frame)
                            score = float(score)
                        else:
                            embedding, score = identity.enrollment_sample(frame), 0.
                        accepted += 1
                        if best is None or score > best_score:
                            best, best_score = embedding, score
                        if not ranked:
                            break
                    except IdentityError as error:
                        last_error = str(error)
                    finally:
                        if isinstance(timings, Timings):
                            for name, elapsed in timings.elapsed_since(before).items():
                                latency[name] = latency.get(name, 0.) + elapsed * 1000
                if attempted >= ENROLLMENT_BURST_FRAMES:
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                waiting_at = time.perf_counter()
                with self._condition:
                    changed = self._condition.wait_for(
                        lambda: (self._stop.is_set() or generation != self._generation
                                 or not self._camera_available
                                 or (self._sequence > sequence and self._frame is not None
                                     and self._captured_at - captured_at >= ENROLLMENT_BURST_SPACING_SECONDS)),
                        timeout=remaining)
                    wait_seconds += time.perf_counter() - waiting_at
                    if not changed or self._stop.is_set():
                        break
                    if generation != self._generation or not self._camera_available:
                        raise IdentityError("Камера отключилась во время снимка. Повторите снимок после подключения.")
                    frame, sequence, captured_at = self._frame, self._sequence, self._captured_at
            with self._condition:
                current = (generation == self._generation and self._camera_available
                           and not self._stop.is_set())
            if not current:
                if not self._stop.is_set():
                    self.error.emit("Камера отключилась во время снимка. Повторите снимок после подключения.")
            elif best is None:
                self.error.emit(last_error)
            else:
                self.sample_ready.emit(best)
        except IdentityError as error:
            if not self._stop.is_set():
                self.error.emit(str(error))
        finally:
            latency["burst_wait"] = wait_seconds * 1000
            latency["total"] = (time.perf_counter() - requested_at) * 1000
            burst = {"attempted_frames": attempted, "accepted_frames": accepted,
                     "best_quality_score": best_score if best is not None else None,
                     "max_frames": ENROLLMENT_BURST_FRAMES,
                     "collection_budget_ms": ENROLLMENT_BURST_SECONDS * 1000}
            with self._condition:
                self._sample_in_progress = False
                self._sample_latency, self._sample_burst_info = latency, burst
                for name, milliseconds in latency.items():
                    self._sample_timings.record(name, milliseconds / 1000)
                self._stage_metrics = (identity.timings.report()
                                       if isinstance(getattr(identity, "timings", None), Timings) else {})
            if self.settings["debug_detections"]:
                LOGGER.info("Enrollment latency_ms: %s; burst: %s", latency, burst)
            self._processed_frame()

    def _check_model_stop(self):
        if self._stop.is_set():
            raise ModelStartupCancelled()

    def _open_model_runtime(self):
        from .yolo_runtime import ModelRuntime

        settings = self.settings

        def versioned_path(name):
            path = resolve_model_path(settings[name])
            if not path.is_file():
                raise DetectorError(f"Модель отсутствует: {path.name}")
            return str(path), path.stat().st_mtime_ns

        key = (versioned_path("model"), settings["imgsz"], settings["confidence"],
               settings["device"], settings["cpu_threads"],
               (versioned_path("pose_model"), settings["pose_imgsz"], settings["pose_keypoint_confidence"])
               if settings["pose_enabled"] else None)

        def stage(name):
            self._check_model_stop()
            LOGGER.info("YOLO runtime stage: %s", name)
            self._startup_stage(name + "_seconds")

        cached = self.model_cache.pop("yolo_runtime", None)
        if cached is not None:
            previous_key, previous = cached
            if previous_key == key and previous.is_alive():
                previous.bind(self._stop.is_set, stage)
                self._model_runtime = previous
                self._model_process = previous.process_status()
            else:
                previous.close()
        self._check_model_stop()
        if self._model_runtime is None:
            self._model_runtime = ModelRuntime(settings, self._stop.is_set, stage,
                                               process_record=self._model_process)
        self._runtime_key = key
        self._torch_cpu_threads = self._model_runtime.cpu_threads
        self._check_model_stop()
        return self._model_runtime

    def _release_model_runtime(self):
        runtime, self._model_runtime = self._model_runtime, None
        if runtime is None:
            return
        if (self.keep_warm_on_stop and self._stop_reason != "app_exit" and not self._fatal_message
                and runtime.is_alive() and runtime.detector._warmed):
            # A stopped window owns only the ready model, never the old worker
            # or any tracking/identity state. The next session rebinds it.
            runtime.bind(lambda: False, lambda _: None)
            self.model_cache["yolo_runtime"] = (self._runtime_key, runtime)
            self._model_process = dict(runtime.process_status(), state="retained")
        else:
            try:
                runtime.close()
            finally:
                self._model_process = runtime.process_status()

    def run(self):
        pipeline = identity = None
        LOGGER.info("Vision session start: mode=%s camera=%s backend=%s resolution=%sx%s CPU threads=%s stride=%s",
                    self.mode, self.settings.get("camera_index"), self.settings.get("camera_backend"),
                    self.settings.get("width"), self.settings.get("height"),
                    self.settings.get("cpu_threads"), self._policy.stride)
        reader = threading.Thread(target=self._capture_loop, name="camera-reader", daemon=True)
        try:
            self._check_model_stop()
            reader.start()
            self._startup_stage("model_loading_started_seconds")
            cv2.setNumThreads(self.settings.get("cpu_threads", 2))
            if self.mode == "monitor":
                self.status.emit("Загрузка модели…")
                if self._pipeline_factory is MonitoringPipeline:
                    detector_started = time.perf_counter()
                    runtime = self._open_model_runtime() if self.settings["detector"] == "yolo" else None
                    self._check_model_stop()
                    pipeline = self._pipeline_factory(self.settings, model_cache=self.model_cache,
                                                      model_runtime=runtime, **self._pipeline_options)
                    if runtime is not None:
                        pipeline.startup_metrics["detector_creation_seconds"] = time.perf_counter() - detector_started
                else:
                    pipeline = self._pipeline_factory(self.settings)
                self._check_model_stop()
                if isinstance(pipeline, MonitoringPipeline):
                    pipeline.stage_observer = lambda stage: self._startup_stage(stage + "_seconds")
                    if self._pipeline_factory is not MonitoringPipeline:
                        # An injected in-process model uses this process's CPU budget.
                        import torch
                        self._check_model_stop()
                        torch.set_num_threads(self.settings.get("cpu_threads", 2))
                        self._torch_cpu_threads = torch.get_num_threads()
                self._check_model_stop()
                self.status.emit("Запуск анализа…")
                self._startup_stage("detector_created_seconds")
                if isinstance(pipeline, MonitoringPipeline):
                    def progress(stage):
                        self._check_model_stop()
                        self._startup_stage(stage + "_seconds")
                        if stage == "yolo_prepared" and not self._stop.is_set():
                            self._startup_stage("yolo_ready_seconds")
                        if not self._stop.is_set():
                            self.status.emit("Подготовка анализа…" if stage == "yolo_preparing"
                                             else "Подготовка распознавания владельца…" if stage == "identity_preparing"
                                             else "Ожидание видеопотока…" if not self._camera_available
                                             else "Запуск анализа…")
                    pipeline.prepare_analysis(cancelled=self._stop.is_set, progress=progress)
                    self._check_model_stop()
                    with self._condition:
                        self._model_startup = dict(pipeline.startup_metrics)
                        self._model_states = pipeline.model_states()
                    if not self._stop.is_set():
                        self._startup_stage("models_ready_seconds")
                    self.metrics_ready.emit(self.metrics())
            elif self.mode == "enroll":
                self._check_model_stop()
                identity = (self._identity_factory(self.settings, model_cache=self.model_cache)
                            if self._identity_factory is make_identity else self._identity_factory(self.settings))
                self._check_model_stop()
                identity.validate_models()
                self._check_model_stop()
                if hasattr(type(identity), "warmup"):
                    identity.warmup()
                self._check_model_stop()
                if not self._stop.is_set():
                    self.enrollment_ready.emit()
                self._startup_stage("identity_ready_seconds")
                self._startup_stage("models_ready_seconds")
            # ``sequence`` is the newest frame already consumed by this loop;
            # ``last_inference_sequence`` tracks the last frame actually sent
            # through the detector.  Keeping these separate is important when
            # inference is throttled: otherwise a skipped frame remains
            # permanently newer than ``sequence`` and the worker busy-spins on
            # the same image until enough camera frames arrive.
            sequence, last_inference_sequence = 0, 0
            last_inference, generation = float("-inf"), 0
            monitoring_started = False
            while not self._stop.is_set():
                with self._condition:
                    self._condition.wait_for(lambda: self._stop.is_set() or self._sample_requested or self._save_request is not None or
                        (self._frame is not None and self._sequence > sequence), timeout=.1)
                    if self._stop.is_set():
                        break
                    save, self._save_request = self._save_request, None
                    frame, current, captured_at = self._frame, self._sequence, self._captured_at
                    current_generation = self._generation
                    sample = self._sample_requested
                    requested_at = self._sample_requested_at
                    if sample:
                        self._sample_requested = False
                        self._sample_in_progress = True
                if save is not None and identity is not None:
                    try:
                        samples, profile = save
                        save_at = time.perf_counter()
                        (profile if profile is not None else identity.profile).enroll(samples)
                        if self.settings["debug_detections"]:
                            LOGGER.info("Enrollment profile_save_ms=%.1f", (time.perf_counter()-save_at)*1000)
                        self.profile_saved.emit()
                    except IdentityError as error:
                        self.error.emit(str(error))
                    except Exception:
                        LOGGER.exception("Owner profile save failed")
                        self.error.emit("Не удалось сохранить профиль. Проверьте снимки и доступ к папке данных.")
                if sample and frame is None:
                    self.error.emit("Нет свежего кадра камеры. Дождитесь видеопотока и повторите снимок.")
                    with self._condition:
                        self._sample_in_progress = False
                    sample = False
                if frame is None or (current == sequence and not sample):
                    continue
                if generation != current_generation:
                    if pipeline is not None:
                        pipeline.reset_observations()
                    if identity is not None:
                        identity.reset()
                    generation = current_generation
                    monitoring_started = False
                if identity is not None and sample:
                    self._enrollment_burst(identity, frame, current, captured_at, generation, requested_at)
                if pipeline is not None:
                    now = time.monotonic()
                    with self._condition:
                        rate = self._rate(self._capture_times, now)
                    self._effective_stride = (self._policy.stride_for_capture(rate)
                        if self.settings.get("adaptive_performance", True) else self._policy.stride)
                    if (current - last_inference_sequence < self._effective_stride
                            or now - last_inference < self._policy.interval):
                        # Drop stale intermediate frames; the capture mailbox
                        # remains bounded and the next iteration waits for a
                        # genuinely newer frame.
                        sequence = current
                        self._stop.wait(.01)
                        continue
                    last_inference = now
                    last_inference_sequence = current
                    if isinstance(pipeline, MonitoringPipeline):
                        expected_generation = generation
                        pipeline.frame_is_current = lambda: self._analysis_frame_current(expected_generation, captured_at)
                        pipeline.frame_captured_at = captured_at
                        pipeline.camera_generation = generation
                        with self._condition:
                            camera_info = dict(self._camera_info)
                        applied = camera_info.get("applied", {})
                        pipeline.identity_context = {
                            "frame_at": captured_at, "camera_generation": generation,
                            "camera_fps": camera_info.get("native_fps_window", rate),
                            "camera_delivery_fps": rate, "camera_native_fps": camera_info.get("native_fps_window"),
                            "camera_mode": {key: applied.get(key) for key in ("backend", "width", "height", "fps", "fourcc")},
                            "camera_controls": camera_info.get("runtime_image_controls"),
                        }
                    self._startup_stage("first_inference_started_seconds")
                    result = pipeline.process(frame, draw=False)
                    if not self._analysis_frame_current(generation, captured_at):
                        if isinstance(pipeline, MonitoringPipeline):
                            pipeline.reset_observations()
                        sequence = current
                        continue
                    if self._stop.is_set():
                        break
                    if not result.status:
                        sequence = current
                        continue
                    if self._model_runtime is not None:
                        self._torch_cpu_threads = self._model_runtime.cpu_threads
                    if self.settings.get("adaptive_performance", True):
                        self._policy.observe(time.monotonic() - now)
                        if isinstance(pipeline, MonitoringPipeline):
                            # Identity cadence is wall-clock based, independent
                            # of YOLO stride/FPS: at most 0.45 s even under load.
                            pipeline.identity.interval_seconds = min(.5,
                                self.settings.get("identity_interval_seconds", .3) + self._policy.level * .05)
                            # Reduce pose work without extending the trust lifetime of cached poses.
                            from dataclasses import replace
                            pipeline.tracker.config = replace(pipeline.tracker.config,
                                pose_max_per_frame=max(1, self.settings["pose_max_per_frame"] - self._policy.level))
                    with self._condition:
                        if not self._analysis_frame_current(generation, captured_at):
                            sequence = current
                            continue
                        self._record_initial_analysis(result)
                        self._processed_frame()
                        if not monitoring_started:
                            self._startup_stage("first_security_decision_seconds")
                            self.status.emit("Мониторинг активен")
                            monitoring_started = True
                        self._overlay = (captured_at, result.tracks, result.identities)
                        self._stage_metrics = result.status.get("timings", {})
                        self._model_states = result.status.get("model_states", {})
                        incident = result.status.pop("notification_incident", None)
                        self._notification_observation = (
                            NotificationObservation(session=self._notification_session, generation=generation,
                                                    sequence=current, captured_at=captured_at,
                                                    observed_at=datetime.now().astimezone(), **incident)
                            if incident else None)
                        result.status["notification_observation"] = self._notification_observation
                    result.status.update(self.metrics())
                    if "protection_observation" in result.status:
                        result.status["protection_observation"].update(
                            frame_at=captured_at, at=time.monotonic(),
                            camera_ready=self._camera_available and generation == self._generation)
                    result.status["fps"] = result.status["inference_fps"]
                    self.result_ready.emit(result.status)
                    if result.event:
                        self.event_ready.emit(result.event)
                    for warning in result.warnings:
                        self.error.emit(warning)
                sequence = current
        except ModelStartupCancelled:
            if not self._stop.is_set():
                self._fatal("Подготовка модели неожиданно прервалась.")
        except IdentityError as error:
            LOGGER.exception("Vision worker stopped")
            self._fatal(str(error))
        except (CameraError, DetectorError):
            LOGGER.exception("Vision worker stopped")
            self._fatal("Обработка недоступна. Проверьте камеру и файлы моделей через «Диагностика».")
        except Exception:
            LOGGER.exception("Unexpected vision worker failure")
            self._fatal("Обработка остановлена из-за ошибки. Подробности в локальном логе.")
        finally:
            if not self._stop.is_set():
                self._fatal("Обработка неожиданно остановилась. Подробности в локальном логе.",
                            reason="unexpected_exit")
            self.request_stop(reason="worker_cleanup")
            if pipeline is not None and hasattr(pipeline, "close"):
                try:
                    pipeline.close()
                except Exception:
                    # Even a broken event store must not let QThread.finished
                    # announce a safe camera handoff before its reader stopped.
                    LOGGER.exception("Monitoring cleanup failed; waiting for camera shutdown")
            # Bounded camera open/read/release waits happen here, never in Qt GUI.
            try:
                self._release_model_runtime()
            except DetectorError as error:
                self._fatal(str(error), reason="shutdown_failed")
            finally:
                if reader.ident is not None:
                    reader.join()
            with self._condition:
                self._terminal_reason = self._terminal_reason or ("fatal_error" if self._fatal_message else "requested_stop")
                self._worker_exit_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            self.metrics_ready.emit(self.metrics())
            LOGGER.info("Camera lifecycle: worker_exited mode=%s reason=%s stop_reason=%s",
                        self.mode, self._terminal_reason, self._stop_reason)
            LOGGER.info("Session performance: %s", self.metrics())
            with self._condition:
                self._frame = self._overlay = None
                self._save_request = None
                self._sample_requested = self._sample_in_progress = False
                self._camera_available = False
