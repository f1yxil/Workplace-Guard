"""One fixed camera session: user-controlled dim -> bright -> dim comparison.

No YOLO, owner profile, image saving, automatic mode search, exposure setters,
notifications or session lock. Phase names are operator instructions, not lux
measurements or proof that the lighting was changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import multiprocessing
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PHASES = ("A_dim", "B_bright", "A_dim_repeat")


def _mode(info):
    applied = info.get("applied", {})
    return {key: applied.get(key) for key in ("width", "height", "fps", "fourcc", "backend")}


def _phase_summary(name, samples):
    if len(samples) >= 2:
        span = samples[-1]["captured_at"] - samples[0]["captured_at"]
        frames = samples[-1]["device_frames"] - samples[0]["device_frames"]
    else:
        span, frames = 0., 0
    rates = [row["native_fps_window"] for row in samples
             if type(row.get("native_fps_window")) in (int, float)]
    return {"phase": name, "samples": len(samples), "native_frames_delta": frames,
            "native_span_seconds": span, "native_fps": frames/span if span > 0 else None,
            "median_rolling_native_fps": statistics.median(rates) if rates else None}


def run_check(*, index=0, backend="dshow", width=1920, height=1080, fps=30,
              fourcc="MJPG", phase_seconds=20., settle_seconds=5., preview=True,
              operator_confirmed=False, camera_factory=None, clock=time.monotonic,
              show=None):
    """Bounded A/B/A with one camera context; injected dependencies are tests only."""
    if (type(phase_seconds) not in (int, float) or not math.isfinite(phase_seconds)
            or not 5 <= phase_seconds <= 60):
        raise ValueError("phase_seconds must be in 5..60")
    if (type(settle_seconds) not in (int, float) or not math.isfinite(settle_seconds)
            or not 0 <= settle_seconds < phase_seconds-1):
        raise ValueError("settle_seconds must leave at least one second for measurements")
    if backend not in {"dshow", "msmf", "avfoundation"}:
        raise ValueError("Choose one explicit native backend; fallback/mode search is disabled")
    from workplace_guard.camera import Camera, CameraError
    from workplace_guard.version import __version__
    factory = camera_factory or Camera
    started = clock()
    result = {"version": __version__, "started_at": datetime.now(timezone.utc).isoformat(),
              "requested": {"index": index, "backend": backend, "width": width,
                            "height": height, "fps": fps, "fourcc": fourcc},
              "phase_seconds": phase_seconds, "settle_seconds": settle_seconds,
              "operator_reports_light_changes": operator_confirmed,
              "lighting_lux_measured": False,
              "scope": "One fixed camera session, no inference or saved images. Phase labels are user instructions; "
                       "brightness/exposure correlation is not proof of automatic exposure causation.",
              "samples": [], "phases": [], "passed": False, "errors": [],
              "camera_opened_once": False, "camera_closed": False,
              "requested_mode_applied": False, "mode_stable": True}
    camera = None
    cv = None
    interrupted = False
    try:
        # No auto_mode: never benchmark/fallback another resolution/backend.
        camera = factory(index=index, backend=backend, width=width, height=height,
                         fps=fps, fourcc=fourcc, auto_mode=False,
                         requester="lighting_diagnostic", open_timeout=5., read_timeout=3.)
        result["camera_opened_once"] = True
        camera.enable_diagnostics(True, interval=3.)
        first = camera.read()
        result["applied"] = _mode(camera.info)
        actual = result["applied"]
        result["requested_mode_applied"] = (first.shape[1] == width and first.shape[0] == height
            and str(actual.get("backend", "")).lower() == backend
            and (fourcc is None or actual.get("fourcc") == fourcc))
        if not result["requested_mode_applied"]:
            print("WARNING: driver did not confirm the requested fixed mode; results will not be marked a comparable successful trial.", flush=True)
        result["first_frame_seconds"] = clock() - started
        if preview and show is None:
            import cv2
            cv = cv2

        def paint(frame, label, remaining):
            if show is not None:
                return show(frame, label, remaining)
            if cv is None:
                return True
            scale = min(960/frame.shape[1], 540/frame.shape[0], 1.)
            image = cv.resize(frame, (max(1, int(frame.shape[1]*scale)), max(1, int(frame.shape[0]*scale))))
            cv.rectangle(image, (0, 0), (image.shape[1], 66), (18, 26, 40), -1)
            cv.putText(image, f"{label}: {remaining:.0f}s - change room light as instructed", (12, 26),
                       cv.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv.LINE_AA)
            cv.putText(image, "No recording. Same camera/mode. Escape: stop.", (12, 52),
                       cv.FONT_HERSHEY_SIMPLEX, .5, (210, 220, 230), 1, cv.LINE_AA)
            cv.imshow("Workplace Guard - camera lighting A/B/A", image)
            return cv.waitKey(1) & 0xFF != 27

        frame = first
        for label in PHASES:
            print(f"LIGHT PHASE {label}: set {'BRIGHT' if label == 'B_bright' else 'DIM'} room lighting now. "
                  f"Duration {phase_seconds:g}s; first {settle_seconds:g}s excluded. No automatic lighting control.", flush=True)
            phase_started = clock()
            last_sample = None
            phase_rows = []
            while clock() - phase_started < phase_seconds:
                frame = camera.read()
                now = clock()
                elapsed = now - phase_started
                info = camera.info
                if frame.shape[:2] != first.shape[:2] or _mode(info) != result["applied"]:
                    result["mode_stable"] = False
                if not paint(frame, label, max(0., phase_seconds-elapsed)):
                    interrupted = True
                    break
                if last_sample is None or now-last_sample >= 1.:
                    controls = info.get("runtime_image_controls")
                    control_at = controls.get("monotonic") if isinstance(controls, dict) else None
                    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                           "elapsed_seconds": now-started, "phase": label, "phase_seconds": elapsed,
                           "settling": elapsed < settle_seconds, "device_frames": info.get("device_frames", 0),
                           "captured_at": info.get("captured_at", now),
                           "native_fps_window": info.get("native_fps_window"),
                           "native_fps_window_seconds": info.get("native_fps_window_seconds"),
                           "image_controls": controls,
                           "image_controls_age_seconds": max(0., now-control_at) if type(control_at) in (int, float) else None,
                           "runtime_diagnostics": info.get("runtime_diagnostics"),
                           "frame_width": frame.shape[1], "frame_height": frame.shape[0]}
                    result["samples"].append(row)
                    if not row["settling"]:
                        phase_rows.append(row)
                    last_sample = now
            result["phases"].append(_phase_summary(label, phase_rows))
            if interrupted:
                break
        result["passed"] = (not interrupted and result["mode_stable"] and result["requested_mode_applied"]
                            and len(result["phases"]) == 3
                            and all(type(p["native_fps"]) in (int, float) and p["native_fps"] > 0
                                    for p in result["phases"]))
    except KeyboardInterrupt:
        interrupted = True
    except (CameraError, OSError, ValueError) as error:
        result["errors"].append({"type": type(error).__name__,
                                  "message": getattr(error, "user_message", "Camera lighting check failed")})
    finally:
        if camera is not None:
            try:
                camera.release()
                result["camera_closed"] = True
                # Lifecycle only; never include physical device paths.
                result["camera_lifecycle"] = camera.info.get("lifecycle", {})
            except (CameraError, OSError) as error:
                result["passed"] = False
                result["errors"].append({"type": type(error).__name__, "message": "Camera release failed"})
        if cv is not None:
            try:
                cv.destroyWindow("Workplace Guard - camera lighting A/B/A")
            except cv.error:
                pass
    result["interrupted"] = interrupted
    result["elapsed_seconds"] = clock()-started
    result["causal_conclusion"] = "Not established automatically. Compare A/B/A native FPS with read-only control snapshots and confirm actual room light changes."
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-backend", choices=("dshow", "msmf", "avfoundation"),
                        default="avfoundation" if sys.platform == "darwin" else "dshow")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, choices=(15, 30), default=30)
    parser.add_argument("--fourcc", default=None)
    parser.add_argument("--phase-seconds", type=float, default=20.)
    parser.add_argument("--settle-seconds", type=float, default=5.)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--confirm-light-changes", action="store_true",
                        help="Operator confirms following dim -> bright -> dim instructions; not an automatic lux measurement")
    args = parser.parse_args(argv)
    from PySide6 import QtCore  # Preserve Windows Qt-before-OpenCV DLL loading.
    from workplace_guard.paths import report_destination
    destination = report_destination(args.report, ".json")
    if destination.exists():
        parser.error("Choose a new report path; existing reports are never overwritten")
    if args.camera_index < 0 or min(args.width, args.height) <= 0:
        parser.error("Camera index/resolution must be valid")
    fourcc = args.fourcc or ("MJPG" if args.camera_backend == "dshow" else None)
    try:
        report = run_check(index=args.camera_index, backend=args.camera_backend,
            width=args.width, height=args.height, fps=args.fps, fourcc=fourcc,
            phase_seconds=args.phase_seconds, settle_seconds=args.settle_seconds,
            preview=not args.no_preview, operator_confirmed=args.confirm_light_changes)
    except ValueError as error:
        parser.error(str(error))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
