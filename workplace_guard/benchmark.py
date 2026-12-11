"""Bounded, explicit real-camera diagnostics using the same GUI worker."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
import tempfile
import time
from statistics import mean
import math
import numpy as np

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from .identity import OwnerProfile
from .events import EventStore, SnapshotStore
from .paths import user_data_dir, report_destination, resolve_model_path
from .version import __version__
from .worker import VisionWorker
from .camera_lifecycle import camera_shutdown_error
from .detection import Detection
from .identity import FaceIdentity
from .pose_validator import PoseValidator
from .yolo_detector import YOLOPersonDetector
from . import startup
from .performance import ResourceSampler


def _model_shutdown_error(process, *, retained=False):
    if not process or not process.get("pid"):
        return "Не удалось подтвердить PID процесса YOLO."
    pid = process["pid"]
    if retained and process.get("state") == "retained" and process.get("exit_confirmed") is False:
        return None
    if process.get("exit_confirmed") is not True:
        return f"ОС не подтвердила завершение процесса YOLO (PID {pid})."
    if process.get("forced") or process.get("exit_code") != 0:
        return f"Процесс YOLO завершился нештатно (PID {pid}, код {process.get('exit_code')})."
    return None


@contextmanager
def benchmark_model_cache(*, shutdown_report=None):
    """Reuse prepared models across diagnostic sessions and reap the child on exit."""
    cache = {}
    try:
        yield cache
    finally:
        cached = cache.pop("yolo_runtime", None)
        if cached is not None:
            runtime = cached[1]
            try:
                runtime.close()
            except Exception as exc:
                if shutdown_report is None:
                    raise
                shutdown_report["error"] = str(exc)
            finally:
                if shutdown_report is not None:
                    process = runtime.process_status()
                    shutdown_report["model_process"] = process
                    error = _model_shutdown_error(process)
                    if error:
                        shutdown_report["error"] = error


def run_benchmark(settings, *, mode="preview", seconds=15.0, report_path=None, observer=None,
                  model_cache=None, camera_session=None, retain_session=False,
                  collect_enrollment_samples=True, duration_limit=300, progress_interval=None):
    """Measure delivered frames; enrollment checks never replace the real owner."""
    _validate_duration(seconds, limit=duration_limit)
    if progress_interval is not None and (type(progress_interval) not in (int,float)
            or not math.isfinite(progress_interval) or not 1 <= progress_interval <= 300):
        raise ValueError('Progress interval must be in 1..300 seconds')
    destination = report_destination(report_path, ".json") if report_path else None
    startup.mark("benchmark_qapplication_started")
    app = QApplication.instance() or QApplication([])
    from .gui.permissions import prepare_camera_permission_session
    prepare_camera_permission_session(app)
    startup.mark("benchmark_qapplication_ready")
    app.setQuitOnLastWindowClosed(False)
    from .gui.theme import apply_theme
    apply_theme(app)
    from .gui.widgets import VideoView
    from .gui.permissions import ensure_camera_permission, cancel_camera_permission
    class BenchmarkView(VideoView):
        def paintEvent(self, event):
            super().paintEvent(event)
            startup.mark("benchmark_first_paint")
        def closeEvent(self, event):
            self._closed = True
            cancel_camera_permission(self)
            timer.stop()
            if worker_started_at is not None:
                stop_worker()
            else:
                # No worker exists in native capture until permission is
                # granted; there will be no finished signal to end this loop.
                report["camera_permission"] = "cancelled"
                app.quit()
            event.accept()
    video = BenchmarkView()
    video.resize(640, 480)
    video.setWindowTitle("Workplace Guard — диагностика, КАМЕРА ВКЛЮЧЕНА")
    video.clear_frame("Проверка камеры…")
    # Diagnostic events/snapshots cannot alter the working journal. Identity
    # may read the owner's profile, but this check never registers over it.
    diagnostic_data = None
    pipeline_options = {}
    if mode == "monitor":
        data_root = user_data_dir()
        data_root.mkdir(parents=True, exist_ok=True)
        diagnostic_data = tempfile.TemporaryDirectory(prefix="camera-check-", dir=data_root)
        root = Path(diagnostic_data.name)
        pipeline_options = {"events": EventStore(root / "events.sqlite3"),
                            "snapshots": SnapshotStore(root / "snapshots")}
    worker = VisionWorker(settings, mode=mode, pipeline_options=pipeline_options)
    if model_cache is not None:
        worker.model_cache = model_cache
        worker.keep_warm_on_stop = True
    worker.camera_session = camera_session
    if observer is not None:
        worker.result_ready.connect(observer.observe)
    report = {"mode": mode, "main_pid": os.getpid(), "errors": [], "sample_errors": [], "enrollment_samples": 0,
              "profile_validated": False, "preview_frames": 0, "version": __version__}
    samples = []
    started = time.monotonic()
    resource_sampler = ResourceSampler()
    resource_samples = [{"elapsed_seconds": 0., **resource_sampler.sample()}]
    last_resource_sample = started
    last_progress = started
    worker_started_at = None
    loop_finished = False
    stop_requested = False
    first_frame = None
    last_sample = float("-inf")
    ready = False
    previous_paint = None
    paint_gaps = []
    render_times = []
    cpu_started = time.process_time()
    print(f"КАМЕРА ВКЛЮЧАЕТСЯ: диагностика {mode}, {seconds:g} секунд после первого кадра.", flush=True)
    if mode == "enroll":
        print("Смотрите в камеру и слегка меняйте положение головы. Снимки не сохраняются.", flush=True)

    def on_error(message):
        report["errors"].append(message)
        print(f"ERROR: {message}", flush=True)

    def on_sample_error(message):
        if len(report["sample_errors"]) < 5:
            report["sample_errors"].append(message)

    def on_sample(sample):
        if len(samples) < 5:
            samples.append(sample)
            report["enrollment_samples"] = len(samples)
        print(f"Снимок лица принят: {len(samples)}", flush=True)

    def on_ready():
        nonlocal ready
        ready = True

    def stop_worker():
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            worker.request_stop()

    def tick():
        nonlocal first_frame, last_sample, previous_paint, last_resource_sample, last_progress
        now = time.monotonic()
        if now-last_resource_sample >= 1. and len(resource_samples) < 1835:
            resource_samples.append({"elapsed_seconds": now-started, **resource_sampler.sample()})
            last_resource_sample = now
        if progress_interval is not None and now-last_progress >= progress_interval:
            metrics = worker.metrics()
            resources = resource_sampler.sample()
            print('RESOURCE_PROGRESS '+json.dumps({'elapsed_seconds':now-started,
                'preview_seconds':max(0.,now-first_frame) if first_frame else 0.,
                'native_camera_fps':metrics.get('native_camera_fps_window'),
                'inference_fps':metrics.get('inference_fps'),
                'adaptive_level':metrics.get('adaptive_level'),
                'inference_stride':metrics.get('inference_stride'),
                'rss_mib':resources.get('rss_mb'), 'threads':resources.get('threads')},
                allow_nan=False),flush=True)
            last_progress = now
        frame = worker.take_frame()
        if frame is not None:
            first_frame = first_frame or now
            report["preview_frames"] += 1
            paint_started = time.perf_counter()
            video.set_frame(frame)
            video.repaint()
            render_times.append(time.perf_counter() - paint_started)
            if previous_paint is not None:
                paint_gaps.append(now - previous_paint)
            previous_paint = now
        if (collect_enrollment_samples and mode == "enroll" and ready and first_frame is not None
                and len(samples) < 5 and now - last_sample >= 1.2):
            worker.request_sample()
            last_sample = now
        if ((first_frame is not None and now - first_frame >= seconds)
                or (worker_started_at is not None and now - worker_started_at >= seconds + 30)):
            if retain_session and camera_session is not None and not report["errors"]:
                worker.retain_camera_for_handoff()
            stop_worker()

    def camera_granted():
        nonlocal worker_started_at
        if getattr(video, "_closed", False) or worker_started_at is not None:
            return
        report["camera_permission"] = "granted"
        worker_started_at = time.monotonic()
        report["camera_permission_wait_seconds"] = worker_started_at - started
        timer.start()
        worker.start()

    def camera_denied():
        if getattr(video, "_closed", False):
            return
        from .platforms import get_platform
        report["camera_permission"] = "denied"
        on_error(get_platform().camera_guidance)
        video.clear_frame("Доступ к камере не разрешён.")
        app.quit()

    def request_permission():
        if getattr(video, "_closed", False):
            return
        report["camera_permission"] = "pending"
        ensure_camera_permission(video, camera_granted, camera_denied)

    def on_finished():
        nonlocal loop_finished
        if not loop_finished:
            loop_finished = True
            app.quit()

    worker.fatal_error.connect(on_error)
    worker.error.connect(on_sample_error)
    worker.sample_ready.connect(on_sample)
    worker.enrollment_ready.connect(on_ready)
    worker.finished.connect(on_finished)
    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(tick)
    video.show()
    # Enter the event loop before requesting TCC permission. A synchronous
    # denial must be able to quit; QApplication.quit() before exec() is a no-op.
    QTimer.singleShot(0, request_permission)
    try:
        app.exec()
    finally:
        video._closed = True
        cancel_camera_permission(video)
        timer.stop()
        if worker_started_at is not None:
            if not loop_finished:
                # A late finished signal must not quit the next diagnostic session.
                loop_finished = True
                stop_worker()
            worker.wait()
        if diagnostic_data is not None:
            diagnostic_data.cleanup()
        video.hide()
        video.deleteLater()
    report.update(worker.metrics())
    report['requested_preview_seconds'] = seconds
    report['actual_preview_seconds'] = time.monotonic()-first_frame if first_frame is not None else 0.
    report['duration_target_reached'] = report['actual_preview_seconds'] >= seconds
    report['resource_samples'] = resource_samples
    report['resource_scope'] = 'Main process RSS and interval CPU sampled once per second. Camera and YOLO child processes are excluded.'
    report["startup_profile"] = startup.snapshot()
    report["preview_delivery_fps"] = len(paint_gaps) / max(sum(paint_gaps), .001)
    report.update(video.metrics())
    report["paint_delivery_mean_ms"] = mean(render_times) * 1000 if render_times else None
    report["process_cpu_core_equivalents"] = (time.process_time() - cpu_started) / max(time.monotonic() - started, .001)
    report["cpu_measurement_scope"] = "main process only, excluding camera and YOLO child processes"
    report["startup_seconds"] = (first_frame - started) if first_frame is not None else None
    report["maximum_preview_gap_ms"] = max(paint_gaps, default=0) * 1000
    if observer is not None:
        report.update(observer.report())
    if mode == "enroll" and len(samples) >= 3:
        try:
            root = user_data_dir()
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="enrollment-check-", dir=root) as directory:
                profile = OwnerProfile(Path(directory))
                save_started = time.perf_counter()
                profile.enroll(samples)
                report["profile_save_ms"] = (time.perf_counter() - save_started) * 1000
                templates = profile.load()
                report["profile_validated"] = templates is not None and len(templates) == len(samples)
        except Exception as error:
            report["errors"].append(str(error))
    samples.clear()
    camera_message = "Доступ к камере не получен."
    if worker_started_at is not None:
        retained = bool(retain_session and camera_session is not None and camera_session.is_active)
        lifecycle = report.get("camera_mode", {}).get("lifecycle", {})
        error = camera_shutdown_error(lifecycle, retained=retained)
        if error:
            on_error(error)
            camera_message = error
        elif retained:
            camera_message = "КАМЕРА ОСТАЁТСЯ ВКЛЮЧЕННОЙ ДЛЯ ПЕРЕДАЧИ РЕЖИМА"
        else:
            camera_message = "КАМЕРА ВЫКЛЮЧЕНА"
        process = report.get("model_process")
        if process or (mode == "monitor" and settings.get("detector") == "yolo"):
            cached = model_cache.get("yolo_runtime") if model_cache is not None else None
            error = _model_shutdown_error(process, retained=bool(cached is not None and cached[1].is_alive()))
            if error:
                on_error(error)
        if report.get("last_worker_error") and report["last_worker_error"] not in report["errors"]:
            on_error(report["last_worker_error"])
    report["passed"] = (report["captured_frames"] > 1 and not report["errors"]
                        and (mode != "enroll" or not collect_enrollment_samples or report["profile_validated"])
                        and (mode != "monitor" or report["processed_frames"] > 1))
    print(camera_message, flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if destination:
        try:
            _write_report(destination, report)
        except (OSError, ValueError) as error:
            print(f"Не удалось сохранить отчёт: {error}", flush=True)
            return 1
    return 0 if report["passed"] else 1


def run_model_benchmark(settings, *, seconds=5.0, report_path=None):
    """Measure model stages on a synthetic frame without opening a camera.

    The frame is intentionally blank: this measures latency and loading, not
    accuracy. No profile, event database, image or network request is created.
    """
    _validate_duration(seconds)
    destination = report_destination(report_path, ".json") if report_path else None
    frame = np.zeros((480, 640, 3), dtype="uint8")
    device = str(settings.get("device", "cpu"))
    report = {"mode": "models", "version": __version__, "seconds_per_stage": seconds,
              "input": "synthetic blank BGR; accuracy not measured", "stages": {}, "passed": False,
              "requested_device": device, "face_device": "cpu"}

    def measure(name, callback):
        values = []
        callback()  # warmup
        _synchronize_device(device)
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            _synchronize_device(device)
            started = time.perf_counter()
            callback()
            _synchronize_device(device)
            values.append(time.perf_counter() - started)
        if not values:
            values.append(0.0)
        report["stages"][name] = {"samples": len(values), "mean_ms": mean(values) * 1000,
                                  "max_ms": max(values) * 1000,
                                  "service_fps": len(values) / max(sum(values), 1e-9)}

    try:
        # Check before Ultralytics: diagnostics must never initiate a download.
        for model in (settings["model"], settings["pose_model"]):
            if not resolve_model_path(model).is_file():
                raise ValueError("Локальная модель отсутствует: " + Path(model).name)
        import cv2
        import torch
        cpu_threads = settings.get("cpu_threads", 2)
        torch.set_num_threads(cpu_threads)
        cv2.setNumThreads(cpu_threads)
        report["cpu_threads"] = cpu_threads
        detector = YOLOPersonDetector(settings["model"], confidence_threshold=settings["confidence"],
                                      imgsz=settings["imgsz"], device=device, allow_mps_fallback=False)
        measure("yolo", lambda: detector.detect(frame))
        pose = PoseValidator(settings["pose_model"], settings["pose_imgsz"], device,
                             settings["pose_keypoint_confidence"], allow_mps_fallback=False)
        measure("pose", lambda: pose.validate(frame, Detection((0, 0, 320, 320), .5)))
        identity = FaceIdentity(OwnerProfile(user_data_dir() / "benchmark-owner"),
            threshold=settings["identity_threshold"], interval_frames=1)
        identity.validate_models()
        measure("yunet", lambda: identity.inspect(frame))
        # Plausible five-landmark geometry on a synthetic frame measures the
        # alignment operation separately without collecting a real face.
        synthetic_face = np.array([160, 80, 160, 200, 200, 140, 280, 140,
                                   240, 180, 210, 230, 270, 230, .99], dtype=np.float32)
        measure("alignment", lambda: identity._recognizer.alignCrop(frame, synthetic_face))
        measure("sface", lambda: identity._recognizer.feature(frame[:112, :112]))
        report["passed"] = True
    except Exception as error:
        report["error"] = str(error)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if destination:
        try:
            _write_report(destination, report)
        except OSError:
            print("Не удалось сохранить диагностический отчёт.")
            return 1
    return 0 if report["passed"] else 1


def _synchronize_device(device):
    """GPU wall timings include completion, not just asynchronous dispatch."""
    if device.lower() == "cpu":
        return
    import torch
    if device.lower() == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS недоступен в этом окружении. Используйте --device cpu.")
        torch.mps.synchronize()
    else:
        if not torch.cuda.is_available():
            raise ValueError("CUDA недоступна в этом окружении. Используйте --device cpu.")
        torch.cuda.synchronize(device if device.startswith("cuda") else int(device))


def _validate_duration(seconds, *, limit=300):
    if limit not in (300, 1800):
        raise ValueError('Only bounded short or explicit 30-minute diagnostics are supported')
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 0 < seconds <= limit:
        raise ValueError(f"Продолжительность диагностики должна быть от 0 до {limit} секунд.")


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
