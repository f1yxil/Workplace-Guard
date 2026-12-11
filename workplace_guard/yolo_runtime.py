"""Own native YOLO objects in a process that can be stopped during a native call.

The vision worker is the sole RPC caller. A request has exactly one response.
Camera ownership, tracking, identity, the event store and security decisions all
stay in the application. The model process receives only the current inference
inputs and returns the existing detector/pose adapters' results.
"""
from __future__ import annotations

import logging
import multiprocessing
from multiprocessing.connection import wait
import os
import tempfile
import threading
import time

from .detection import DetectorError
from .paths import resolve_model_path
from .performance import Timings
from .pose_validator import PoseValidator
from .yolo_detector import YOLOPersonDetector

LOGGER = logging.getLogger(__name__)
_pending_lock = threading.Lock()
_pending_models = {}


def pending_model_pids():
    """Retain the original process handle across a timed-out shutdown."""
    with _pending_lock:
        for pid, runtime in tuple(_pending_models.items()):
            if wait([runtime._process.sentinel], timeout=0):
                runtime._finish_close()
                del _pending_models[pid]
        return tuple(_pending_models)


class ModelStartupCancelled(Exception):
    """The owning monitoring session stopped during model preparation or use."""


def _model_process(pipe, stop, settings):
    def stage(name):
        if stop.is_set():
            raise ModelStartupCancelled
        pipe.send(("stage", name))
        if pipe.recv() != ("continue", None) or stop.is_set():
            raise ModelStartupCancelled

    try:
        # Ultralytics writes preferences while importing/loading a model.
        # Cancellation must never interrupt a write to a user's settings.
        os.environ["YOLO_CONFIG_DIR"] = settings["_runtime_config"]
        os.environ["YOLO_AUTOINSTALL"] = "False"
        os.environ["YOLO_OFFLINE"] = "True"
        model_path = resolve_model_path(settings["model"])
        if not model_path.is_file():
            raise DetectorError("Модель YOLO не найдена. Восстановите файлы приложения.")
        pose = None
        if settings["pose_enabled"]:
            pose_path = resolve_model_path(settings["pose_model"])
            if not pose_path.is_file():
                raise DetectorError("Модель проверки позы не найдена. Восстановите файлы приложения.")
            pose = PoseValidator(pose_path, settings["pose_imgsz"], settings["device"],
                                 settings["pose_keypoint_confidence"])
        stage("torch_importing")
        import torch

        if stop.is_set():
            return
        torch.set_num_threads(settings["cpu_threads"])
        stage("yolo_loading")
        from ultralytics import YOLO  # noqa: F401 -- finish library import before authorizing weights
        stage("yolo_weights_loading")
        detector = YOLOPersonDetector(model_path, settings["confidence"], settings["imgsz"], settings["device"])
        if stop.is_set():
            return
        pipe.send(("ready", torch.get_num_threads()))
        while not stop.is_set():
            if not pipe.poll(.1):
                continue
            command, args = pipe.recv()
            if stop.is_set():
                break
            model = pose if command == "pose" else detector
            before = model.timings.checkpoint()
            if command == "warmup":
                stage("yolo_preparing")
                value = detector.warmup()
            elif command == "detect":
                value = detector.detect(*args)
            elif command == "pose" and pose is not None:
                if pose._model is None:
                    stage("pose_preparing")
                value = pose.validate(*args)
            else:
                raise DetectorError("Некорректный запрос к процессу YOLO.")
            if stop.is_set():
                break
            pipe.send(("result", (value, model.device, model.timings.elapsed_since(before),
                                  getattr(model, "last_diagnostics", {}), model._model is not None)))
            # Release the IPC request's reference to the input frame.
            del args
    except (EOFError, BrokenPipeError, ModelStartupCancelled):
        pass
    except Exception as exc:
        try:
            pipe.send(("error", str(exc)))
        except (EOFError, OSError):
            pass
    finally:
        pipe.close()


class RemoteDetector(YOLOPersonDetector):
    def __init__(self, runtime, device):
        self.runtime = runtime
        self.device = self.requested_device = device
        self._warmed = False
        self.last_diagnostics = {}
        self.timings = Timings()

    def warmup(self):
        if not self._warmed:
            self.runtime._request(self, "warmup", ())
            self._warmed = True

    def detect(self, frame):
        return self.runtime._request(self, "detect", (frame,))


class RemotePose(PoseValidator):
    def __init__(self, runtime, device):
        self.runtime = runtime
        self.device = self.requested_device = device
        self._model = None
        self.timings = Timings()

    def validate(self, frame, detection):
        return self.runtime._request(self, "pose", (frame, detection))


class ModelRuntime:
    def __init__(self, settings, cancelled, progress, *, process_record=None):
        self.bind(cancelled, progress)
        if cancelled():
            raise ModelStartupCancelled
        ctx = multiprocessing.get_context("spawn")
        self._stop = ctx.Event()
        self._pipe, child = ctx.Pipe()
        self._config_dir = tempfile.TemporaryDirectory(prefix="workplace-yolo-")
        child_settings = dict(settings, _runtime_config=self._config_dir.name)
        self._process = ctx.Process(target=_model_process, args=(child, self._stop, child_settings),
                                    name="workplace-yolo", daemon=True)
        self.detector = RemoteDetector(self, settings["device"])
        self.pose = RemotePose(self, settings["device"]) if settings["pose_enabled"] else None
        try:
            self._process.start()
        except BaseException:
            self._pipe.close()
            self._process.close()
            self._config_dir.cleanup()
            raise
        finally:
            child.close()
        self._status = {} if process_record is None else process_record
        self._status.update(pid=self._process.pid, state="running", exit_confirmed=False,
                            forced=False, exit_code=None)
        LOGGER.info("YOLO process started: pid=%s parent=%s", self._process.pid, os.getpid())
        try:
            self.cpu_threads = self._receive("ready")
        except BaseException:
            self.close()
            raise

    def bind(self, cancelled, progress):
        self._cancelled = cancelled
        self._progress = progress

    def is_alive(self):
        return self._process is not None and self._process.is_alive() and not self._stop.is_set()

    def process_status(self):
        return self._status.copy()

    def cancel(self):
        """Signal a terminal cancellation without waiting for the model process."""
        self._stop.set()

    def _receive(self, expected, *, drain=False):
        # A warmed inference normally returns quickly. Allow an ordinary Stop
        # to discard this result and reuse the loaded model on the next Start.
        deadline = None
        while True:
            if self._stop.is_set():
                raise ModelStartupCancelled
            if self._cancelled():
                if not drain:
                    raise ModelStartupCancelled
                if deadline is None:
                    deadline = time.monotonic() + .12
                if time.monotonic() >= deadline:
                    raise ModelStartupCancelled
            try:
                if not self._pipe.poll(.02):
                    if not self._process.is_alive():
                        raise DetectorError("Процесс YOLO неожиданно завершился.")
                    continue
                kind, data = self._pipe.recv()
                if kind == "stage":
                    if not self._cancelled():
                        self._progress(data)
                    if self._stop.is_set() or self._cancelled():
                        raise ModelStartupCancelled
                    self._pipe.send(("continue", None))
                    continue
            except (OSError, EOFError) as exc:
                if self._stop.is_set() or self._cancelled():
                    raise ModelStartupCancelled from exc
                raise DetectorError("Связь с процессом YOLO потеряна.") from exc
            if kind == "error":
                raise DetectorError(data)
            if kind != expected:
                raise DetectorError("Неожиданный ответ от процесса YOLO.")
            return data

    def _request(self, model, command, args):
        if self._cancelled() or self._stop.is_set():
            raise ModelStartupCancelled
        warmed = command == "detect" or (command == "pose" and model._model is not None)
        try:
            self._pipe.send((command, args))
            value, model.device, elapsed, diagnostics, loaded = self._receive("result", drain=warmed)
        except BaseException as exc:
            self.close(interrupt=not warmed)
            if isinstance(exc, (OSError, EOFError)):
                raise DetectorError("Связь с процессом YOLO потеряна.") from exc
            raise
        if isinstance(model, RemotePose):
            model._model = True if loaded else None
        else:
            model.last_diagnostics = diagnostics
        for name, seconds in elapsed.items():
            model.timings.record(name, seconds)
        if self._cancelled() or self._stop.is_set():
            raise ModelStartupCancelled
        return value

    def close(self, *, interrupt=False):
        process = self._process
        if process is None:
            return
        if self._status["state"] == "shutdown_failed":
            if process.pid in pending_model_pids():
                raise DetectorError(f"ОС ещё не завершила процесс YOLO, PID {process.pid}.")
            return
        self.cancel()
        self._pipe.close()
        # A fully initialized runtime may take longer to unload native
        # libraries. Allow a short grace period during an interrupted load.
        grace = .15 if interrupt or not self.detector._warmed else 3.0
        if not wait([process.sentinel], timeout=grace):
            self._status["forced"] = True
            LOGGER.info("Stopping isolated YOLO process pid=%s", process.pid)
            process.terminate()
            if not wait([process.sentinel], timeout=.5):
                process.kill()
                if not wait([process.sentinel], timeout=.5):
                    self._status["state"] = "shutdown_failed"
                    with _pending_lock:
                        _pending_models[process.pid] = self
                    raise DetectorError(f"ОС ещё не завершила процесс YOLO, PID {process.pid}.")
        self._finish_close()

    def _finish_close(self):
        process = self._process
        process.join(timeout=0)
        self._status.update(state="exited", exit_confirmed=True, exit_code=process.exitcode)
        LOGGER.info("YOLO process exit confirmed: %s", self._status)
        process.close()
        self._process = None
        self._config_dir.cleanup()
