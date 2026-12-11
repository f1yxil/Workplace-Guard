"""Bounded camera negotiation and capture-only profiling: no Qt or CV models."""
from __future__ import annotations

import json
import logging
import time

from .camera import _MANUAL_STARTUP_RETRY, _ProcessCapture, CameraError, _CameraShutdownError, get_camera_backends
from .paths import report_destination
from .camera_lifecycle import CAMERA_MANAGER, CameraModeCache, camera_shutdown_error

LOGGER = logging.getLogger(__name__)


def camera_modes(width=1920, height=1080, backend="auto", fps=30):
    sizes = [(width, height)]
    sizes += [(w, h) for w, h in ((1280, 720), (640, 480)) if w < width and h < height]
    result = []
    for w, h in sizes:
        for name in get_camera_backends(backend):
            # Five candidates at most on Windows (3 DSHOW + 2 MSMF).
            if name == "msmf" and len(sizes) > 2 and (w, h) == (640, 480):
                continue
            result.append(dict(backend=name, width=w, height=h, fps=fps,
                               fourcc="MJPG" if name == "dshow" and w > 640 else None))
    return result


def measure_capture(capture, seconds=1.2, *, cancelled=lambda: False, clock=time.monotonic):
    """Actual arrival intervals, never CAP_PROP_FPS; first-frame latency excluded."""
    times = []
    first_stats = None
    last_stats = {}
    # Discard cached first frame and the short exposure/driver startup transient.
    warmup = clock()
    while clock() - warmup < .3 and not cancelled():
        capture.read()
    started = clock()
    while clock() - started < seconds and not cancelled():
        ok, frame = capture.read()
        if not ok or frame is None or not frame.size:
            raise CameraError("Пустой кадр при проверке режима")
        times.append(clock())
        stats = getattr(capture, "info", {})
        if isinstance(stats, dict) and "device_frames" in stats:
            first_stats = first_stats or dict(stats)
            last_stats = dict(stats)
    elapsed = times[-1] - times[0] if len(times) > 1 else 0
    gaps = [b - a for a, b in zip(times, times[1:])]
    device_fps = None
    if first_stats and last_stats["captured_at"] > first_stats["captured_at"]:
        device_fps = ((last_stats["device_frames"] - first_stats["device_frames"])
                      / (last_stats["captured_at"] - first_stats["captured_at"]))
    return {"frames": len(times), "measured_fps": (len(times)-1) / elapsed if elapsed > 0 else 0,
            "device_fps": device_fps, "max_gap_ms": max(gaps, default=0) * 1000,
            "seconds": elapsed}


def mode_score(report, width, height, fps):
    applied = report.get("applied", {})
    actual = (applied.get("frame_width"), applied.get("frame_height"))
    rate = report["measured_fps"]
    stable = report["frames"] >= 8 and report["max_gap_ms"] <= 3500 / fps
    adequate = rate >= fps * .8 and stable
    # Prefer a usable lower resolution to 1080p/5. At usable rates keep the
    # requested resolution first, then closeness to the requested FPS/stability.
    area = (actual[0] or 0) * (actual[1] or 0)
    return (adequate, actual == (width, height) if adequate else False,
            area if adequate else 0, -abs(rate-fps), -report["max_gap_ms"])


def select_camera_mode(*, index, width, height, backend, fps, open_timeout, read_timeout,
                       cancelled=lambda: False, requester="camera_diagnostics", skip_modes=()):
    from .camera_devices import choose_camera_device, capture_device_index
    device, devices = choose_camera_device(index, backend=backend)
    trials, best = [], None
    for mode in camera_modes(width, height, backend, fps):
        if mode in skip_modes:
            continue
        if cancelled():
            raise CameraError("Выбор режима камеры отменён")
        attempt_index = capture_device_index(device, mode["backend"], devices)
        if attempt_index is None:
            trials.append(dict(mode, error="Не удалось сопоставить выбранное устройство с backend", measured_fps=0))
            continue
        capture = None
        try:
            capture = _ProcessCapture(index=attempt_index, **mode, open_timeout=open_timeout, read_timeout=read_timeout,
                                      requester=requester, reopen_reason="mode_recovery", cancelled=cancelled)
            report = dict(mode) | measure_capture(capture, cancelled=cancelled)
            report["applied"] = capture.info.get("applied", {})
            trials.append(report)
            LOGGER.info("Camera mode trial: %s", report)
            score = mode_score(report, width, height, fps)
            if best is None or score > best[0]:
                best = score, mode
            dimensions_match = (report["applied"].get("frame_width"), report["applied"].get("frame_height")) == (mode["width"], mode["height"])
            if score[0] and dimensions_match and mode == best[1] and not cancelled():
                capture.info["selection"] = report
                # Keep this open device; no second camera and no extra startup.
                return capture, mode["backend"], trials
        except _CameraShutdownError:
            raise
        except (CameraError, OSError) as error:
            trials.append(dict(mode) | {"error": str(error), "measured_fps": 0})
            LOGGER.warning("Camera mode unavailable: %s: %s", mode, error)
        except BaseException:
            if capture is not None:
                capture.release()
            raise
        if capture is not None:
            capture.release()
    if cancelled() or best is None:
        raise CameraError("Ни один режим камеры не дал стабильного видеопотока")
    mode = best[1]
    capture = _ProcessCapture(index=capture_device_index(device, mode["backend"], devices), **mode,
                              open_timeout=open_timeout, read_timeout=read_timeout,
                              requester=requester, reopen_reason="reopen_best_measured_mode", cancelled=cancelled)
    capture.info["selection"] = {"warning": "Ни один режим не достиг целевой частоты", **mode}
    LOGGER.warning("Camera using best available slow mode: %s", mode)
    return capture, mode["backend"], trials


def open_camera_mode(*, index, width, height, backend, fps, open_timeout, read_timeout,
                     fourcc=None, cancelled=lambda: False, requester="camera", reopen_reason="initial_start",
                     device_id="", on_access_wait=None):
    """One successful open; at most four failure-driven attempts, never a benchmark.

    A saved mode can get one retry after a nonblocking provider error. Access
    failures require explicit user retry, and a timeout is not retried in the
    same mode. Diagnostic mode search remains explicit.
    """
    import sys
    from .camera_devices import choose_camera_device, camera_privacy_denied, capture_device_index
    from .camera_lifecycle import CameraOwnershipError
    if camera_privacy_denied():
        raise CameraError("Windows webcam consent explicitly denied", code="permission_denied")
    cache = CameraModeCache()
    request_key = cache.key(index, width, height, backend, fps, fourcc, device_id)
    prior_device = cache.selected_device(request_key)
    if not prior_device and fps == 0:
        prior_device = cache.selected_device(cache.key(index, width, height, backend, 30, fourcc, device_id))
    preferred_id = (prior_device or {}).get("device_id") or device_id
    selection, devices = choose_camera_device(index, preferred_id, backend=backend)
    selected_index = selection["index"]
    if selected_index != index:
        LOGGER.info("Camera index repaired using device metadata: requested=%s selected=%s", index, selected_index)
    key = cache.key(selected_index, width, height, backend, fps, fourcc, selection.get("device_id", ""))
    saved = cache.get(key)
    if not saved and fps == 0:
        # Earlier builds encoded Auto as an explicit 30. Keep the proven
        # device/backend/geometry/codec, but let the driver choose the rate.
        saved = cache.get(cache.key(selected_index, width, height, backend, 30, fourcc, selection.get("device_id", "")))
    if saved and fps == 0:
        saved = dict(saved, fps=0)
    first = saved or camera_modes(width, height, backend, fps)[0]
    if not saved and selection.get("index_backend") == "msmf" and backend == "auto":
        first = dict(first, backend="msmf", fourcc=None)
    if not saved and fourcc:
        first = dict(first, fourcc=fourcc)
    if sys.platform == "win32" and backend == "auto":
        history = cache.backend_history(selection.get("device_id"))
        candidates = [name for name in (first["backend"], "msmf", "dshow")
                      if capture_device_index(selection, name, devices) is not None]
        if history and candidates:
            # A completed open/read/release outranks an untested backend.
            # A known forced shutdown ranks below an untested backend.
            preferred = max(candidates, key=lambda name: history.get(name, .5))
            if preferred != first["backend"]:
                saved = None
                first = dict(first, backend=preferred,
                             fourcc=fourcc or ("MJPG" if preferred == "dshow" and width > 640 else None))
    first_index = capture_device_index(selection, first["backend"], devices)
    if first_index is None:
        # Old cached metadata cannot select an unverified native backend.
        first = dict(first, backend=selection.get("index_backend") or "dshow")
        first_index = selection["index"]
        saved = None
    attempts = [(first_index, first, "saved_mode" if saved else "requested_mode", selection)]
    if saved:
        attempts.append((first_index, first, "saved_mode_retry", selection))
    if sys.platform == "win32":
        fallback_backend = "msmf" if first["backend"] == "dshow" else "dshow"
        fallback = dict(first, backend=fallback_backend,
                        fourcc="MJPG" if fallback_backend == "dshow" and width > 640 else None)
        fallback_index = capture_device_index(selection, fallback_backend, devices)
        if fallback_index is None:
            LOGGER.warning("Camera backend fallback skipped: device mapping to %s unavailable", fallback_backend)
        else:
            attempts.append((fallback_index, fallback, "backend_failed", selection))
    alternative = next((row for row in devices if row.get("index_backend") in {"dshow", "msmf"}
                        and type(row.get("index")) is int and row.get("device_id") != selection.get("device_id")), None)
    if alternative is not None:
        alternate_backend = alternative["index_backend"]
        alternate_mode = dict(first, backend=alternate_backend,
                              fourcc="MJPG" if alternate_backend == "dshow" and width > 640 else None)
        attempts.append((alternative["index"], alternate_mode, "alternative_device", alternative))
    trials = []
    last_error = None
    for attempt_index, mode, reason, selected in attempts[:4]:
        if cancelled():
            raise CameraError("Открытие камеры отменено", code="cancelled")
        if reason == "saved_mode_retry" and getattr(last_error, "code", "") == "timeout":
            LOGGER.info("Skipping identical saved mode after timeout: index=%s backend=%s stage=%s",
                        attempt_index, mode["backend"], last_error.stage)
            continue
        access = {"on_access_wait": on_access_wait} if on_access_wait is not None and not trials else {}
        try:
            capture = _ProcessCapture(index=attempt_index, **mode, open_timeout=open_timeout,
                                      read_timeout=read_timeout, requester=requester,
                                      reopen_reason=reason if reason != "requested_mode" else reopen_reason,
                                      cancelled=cancelled, **access)
        except _CameraShutdownError:
            raise
        except (CameraError, OSError) as error:
            if isinstance(error.__cause__, CameraOwnershipError):
                raise
            if getattr(error, "code", "") in _MANUAL_STARTUP_RETRY | {"cancelled"}:
                raise
            last_error = error
            trials.append(dict(mode, index=attempt_index, reason=reason, error=str(error)))
            LOGGER.warning("Camera attempt %s/%s failed: index=%s backend=%s reason=%s error=%s",
                           len(trials), len(attempts[:4]), attempt_index, mode["backend"], reason, error)
            continue
        reported_device = dict(selected, index=attempt_index, index_backend=mode["backend"])
        capture.info.update({"selection": {"source": reason, **mode}, "index": attempt_index,
                             "selected_device": reported_device, "devices": devices, "attempts": len(trials) + 1})
        applied = capture.info.get("applied", {})
        actual_fourcc = applied.get("fourcc", mode.get("fourcc"))
        actual_fourcc = actual_fourcc if isinstance(actual_fourcc, str) and len(actual_fourcc) == 4 else mode.get("fourcc")
        def dimension(name, default):
            value = applied.get(name)
            return int(value) if isinstance(value, (int, float)) and 0 < value <= 16384 else default
        actual_mode = {"backend": mode["backend"], "width": dimension("frame_width", mode["width"]),
                       "height": dimension("frame_height", mode["height"]), "fps": fps, "fourcc": actual_fourcc}
        # Cache with selected device and original request, including repaired index.
        logical_device, _ = choose_camera_device(selected["index"], selected.get("device_id", ""), devices, backend=backend)
        final_key = cache.key(logical_device["index"], width, height, backend, fps, fourcc, selected.get("device_id", ""))
        cache.save(final_key, actual_mode, selected_device=selected, request_key=request_key)
        if sys.platform == "win32" and selected.get("device_id"):
            from functools import partial
            capture.on_backend_closed = partial(cache.record_backend, selected["device_id"], mode["backend"])
        return capture, mode["backend"], trials
    error = CameraError("Camera connection attempts exhausted: " + " | ".join(row["error"] for row in trials),
                        code=getattr(last_error, "code", "busy_or_unavailable"),
                        user_message=getattr(last_error, "user_message", None),
                        stage=getattr(last_error, "stage", None))
    error.attempts_exhausted = True
    raise error


def benchmark_capture(*, index=0, width=1920, height=1080, backend="auto", fps=30,
                      seconds=3, open_timeout=5, read_timeout=3, report_path=None):
    if not 0 < seconds <= 60:
        raise ValueError("Длительность проверки режима должна быть от 0 до 60 секунд")
    destination = report_destination(report_path, ".json") if report_path else None
    reports = []
    shutdown_failed = False
    from .camera_devices import choose_camera_device, capture_device_index
    selected_device, devices = choose_camera_device(index, backend=backend)
    print("КАМЕРА ВКЛЮЧАЕТСЯ: проверка режимов без GUI и моделей; кадры не сохраняются.", flush=True)
    for mode in camera_modes(width, height, backend, fps):
        capture = None
        attempt_index = capture_device_index(selected_device, mode["backend"], devices)
        if attempt_index is None:
            reports.append(dict(mode, passed=False, error="Не удалось безопасно сопоставить выбранное устройство с backend"))
            print(json.dumps(reports[-1], ensure_ascii=False), flush=True)
            continue
        report = dict(mode, camera_index=attempt_index, passed=False)
        reports.append(report)
        try:
            capture = _ProcessCapture(index=attempt_index, **mode, open_timeout=open_timeout, read_timeout=read_timeout,
                                      requester="camera_benchmark", reopen_reason="explicit_diagnostics")
            report.update(measure_capture(capture, seconds))
            report.update({"applied": capture.info.get("applied", {}), "timings": capture.info.get("timings", {}),
                           "camera_index": attempt_index,
                           "configuration_set_calls": capture.info.get("configuration_set_calls"),
                           "passed": report["frames"] > 1})
        except _CameraShutdownError as error:
            report.update(passed=False, error=str(error))
            shutdown_failed = True
            break  # Never start another backend while a driver may still live.
        except (CameraError, OSError) as error:
            report.update(passed=False, error=str(error))
        finally:
            if capture is not None:
                try:
                    capture.release()
                except _CameraShutdownError as error:
                    report.update(passed=False, error=str(error))
                    shutdown_failed = True
            report["lifecycle"] = CAMERA_MANAGER.snapshot(attempt_index)
            process = report["lifecycle"].get("capture_process") or {}
            if (capture is not None or process.get("forced") or report["lifecycle"].get("shutdown_pending_pid")) and not shutdown_failed:
                error = camera_shutdown_error(report["lifecycle"])
                if error:
                    report.update(passed=False, error=error)
                    shutdown_failed = True
        print(json.dumps(reports[-1], ensure_ascii=False), flush=True)
        if shutdown_failed:
            break
    valid = [r for r in reports if r.get("passed")]
    selected = max(valid, key=lambda r: mode_score(r, width, height, fps)) if valid else None
    if selected and not shutdown_failed:
        applied = selected.get("applied", {})
        actual_fourcc = applied.get("fourcc")
        mode = {"backend": selected["backend"], "width": int(applied.get("frame_width", selected["width"])),
                "height": int(applied.get("frame_height", selected["height"])), "fps": fps,
                "fourcc": actual_fourcc if isinstance(actual_fourcc, str) and len(actual_fourcc) == 4 else selected["fourcc"]}
        cache = CameraModeCache()
        cache.save(cache.key(selected_device["index"], width, height, backend, fps, None, selected_device.get("device_id", "")), mode,
                   selected_device=selected_device, request_key=cache.key(index, width, height, backend, fps, None))
    target_met = bool(selected and mode_score(selected, width, height, fps)[0])
    result = {"mode": "capture_only", "trials": reports, "recommended": selected,
              "target_fps_met": target_met,
              "warning": "" if target_met else "Камера даёт кадры, но запрошенная частота не достигнута. Значение FPS от драйвера не равно измеренной частоте.",
              "passed": bool(valid) and not shutdown_failed, "camera_index": index,
              "shutdown_failed": shutdown_failed}
    if shutdown_failed:
        print("Штатная остановка камеры не подтверждена. Проверка остановлена.", flush=True)
    elif valid:
        print("КАМЕРА ВЫКЛЮЧЕНА", flush=True)
    else:
        print("Рабочий режим камеры не найден.", flush=True)
    if destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if result["passed"] else 1
